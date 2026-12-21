"""K-Means, hiyerarşik kümeleme ve PCA ile müşteri segmentasyonu.

Kümeleme yalnızca müşteri davranışını (süre, ücret, hizmet sayısı) kullanır.
``Churn`` sütunu kümelemeye GİRMEZ; segmentler oluştuktan sonra profil
çıkarmak için kullanılır. Segmentler de tahmin modeline özellik olarak verilmez,
bu nedenle iki süreç arasında veri sızıntısı oluşmaz.
"""

from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.preprocessing import (
    MODEL_KLASORU,
    RASTGELE_TOHUM,
    OzellikUretici,
    VeriHatasi,
    veriyi_hazirla,
)

SEGMENT_DOSYASI = MODEL_KLASORU / "segmentasyon.joblib"
SEGMENT_SUTUNLARI = ("tenure", "MonthlyCharges", "HizmetSayisi")
KUME_SAYISI = 4

# (uzun süreli mi?, yüksek ücretli mi?) -> segment adı ve öneri
SEGMENT_TANIMLARI = {
    (False, True): (
        "Yeni - Yüksek Ücretli",
        "En riskli grup: ilk aylarda yakın iletişim ve yıllık sözleşmeye geçiş indirimi.",
    ),
    (False, False): (
        "Yeni - Düşük Ücretli",
        "Hoş geldin süreci ve ihtiyaca uygun ek hizmetlerle bağlılığı artırma.",
    ),
    (True, True): (
        "Sadık - Yüksek Ücretli",
        "En değerli grup: sadakat ödülleri ve sözleşme yenileme hatırlatmaları.",
    ),
    (True, False): (
        "Sadık - Düşük Ücretli",
        "Zaten bağlı grup: düşük maliyetli iletişim yeterli, gereksiz kampanyadan kaçınma.",
    ),
}


class MusteriSegmentasyonu:
    """Müşterileri davranışlarına göre gruplar ve segment profillerini çıkarır."""

    def __init__(self, kume_sayisi: int = KUME_SAYISI) -> None:
        self.kume_sayisi = kume_sayisi
        self.olcekleyici = StandardScaler()
        self.kmeans = KMeans(n_clusters=kume_sayisi, n_init=10, random_state=RASTGELE_TOHUM)
        self.pca = PCA(n_components=2)
        self.segment_adlari: dict[int, str] = {}

    @staticmethod
    def _ozellikler(df: pd.DataFrame) -> pd.DataFrame:
        return OzellikUretici().transform(df)[list(SEGMENT_SUTUNLARI)]

    def olceklenmis(self, df: pd.DataFrame) -> np.ndarray:
        """Kümeleme özelliklerini standartlaştırılmış olarak döndürür."""
        return self.olcekleyici.transform(self._ozellikler(df))

    def k_degerlendir(self, df: pd.DataFrame, aralik=range(2, 9)) -> pd.DataFrame:
        """Farklı k değerleri için dirsek (inertia) ve silhouette skorlarını hesaplar."""
        Z = StandardScaler().fit_transform(self._ozellikler(df))
        satirlar = []
        for k in aralik:
            model = KMeans(n_clusters=k, n_init=10, random_state=RASTGELE_TOHUM).fit(Z)
            satirlar.append(
                {
                    "k": k,
                    "Inertia": model.inertia_,
                    "Silhouette": silhouette_score(Z, model.labels_),
                }
            )
        return pd.DataFrame(satirlar).set_index("k")

    def egit(self, df: pd.DataFrame) -> "MusteriSegmentasyonu":
        """Ölçekleyici, K-Means ve PCA'yı eğitir, kümeleri isimlendirir."""
        Z = self.olcekleyici.fit_transform(self._ozellikler(df))
        self.kmeans.fit(Z)
        self.pca.fit(Z)
        self.segment_adlari = self._isimlendir()
        return self

    def _isimlendir(self) -> dict[int, str]:
        """Küme merkezini genel ortalamayla kıyaslayarak anlamlı ad verir.

        Veriler standartlaştırıldığı için 0, genel ortalamaya karşılık gelir.
        """
        adlar = {
            i: SEGMENT_TANIMLARI[(bool(m[0] > 0), bool(m[1] > 0))][0]
            for i, m in enumerate(self.kmeans.cluster_centers_)
        }
        if len(set(adlar.values())) < len(adlar):  # aynı adı alan kümeleri ayırt et
            adlar = {i: f"{ad} ({i + 1})" for i, ad in adlar.items()}
        return adlar

    def segment_bul(self, df: pd.DataFrame) -> pd.Series:
        """Her müşterinin segment adını döndürür."""
        etiketler = self.kmeans.predict(self.olceklenmis(df))
        return pd.Series(etiketler, index=df.index, name="Segment").map(self.segment_adlari)

    def profil(self, df: pd.DataFrame) -> pd.DataFrame:
        """Segmentlerin büyüklüğünü, ortalamalarını ve kayıp oranını özetler."""
        tablo = OzellikUretici().transform(df).assign(
            Segment=self.segment_bul(df),
            kayip=(df["Churn"] == "Yes"),
            aylik_sozlesme=(df["Contract"] == "Month-to-month"),
            fiber=(df["InternetService"] == "Fiber optic"),
        )
        ozet = tablo.groupby("Segment").agg(
            musteri=("kayip", "size"),
            sure=("tenure", "mean"),
            ucret=("MonthlyCharges", "mean"),
            hizmet=("HizmetSayisi", "mean"),
            aylik=("aylik_sozlesme", "mean"),
            fiber=("fiber", "mean"),
        )
        ozet.insert(1, "kayip", tablo.groupby("Segment")["kayip"].mean())
        ozet.insert(1, "pay", ozet["musteri"] / len(df))
        for sutun in ("pay", "aylik", "fiber", "kayip"):
            ozet[sutun] *= 100
        return (
            ozet.rename(
                columns={
                    "musteri": "Müşteri sayısı",
                    "pay": "Pay (%)",
                    "sure": "Ort. süre (ay)",
                    "ucret": "Ort. ücret ($)",
                    "hizmet": "Ort. ek hizmet",
                    "aylik": "Aydan aya (%)",
                    "fiber": "Fiber (%)",
                    "kayip": "Kayıp oranı (%)",
                }
            )
            .sort_values("Kayıp oranı (%)", ascending=False)
            .round(1)
        )

    def hiyerarsik(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, float]:
        """Ward yöntemiyle hiyerarşik kümeleme yapar ve K-Means ile uyumunu ölçer.

        Döndürür: bağlantı matrisi, küme etiketleri ve düzeltilmiş Rand indeksi
        (1 = iki yöntem aynı grupları buldu, 0 = benzerlik rastgele düzeyde).
        """
        Z = self.olceklenmis(df)
        baglanti = linkage(Z, method="ward")
        etiketler = fcluster(baglanti, t=self.kume_sayisi, criterion="maxclust")
        return baglanti, etiketler, float(adjusted_rand_score(self.kmeans.labels_, etiketler))

    def pca_koordinatlari(self, df: pd.DataFrame) -> pd.DataFrame:
        """Müşterileri iki boyutlu PCA düzlemine yansıtır."""
        noktalar = self.pca.transform(self.olceklenmis(df))
        return pd.DataFrame(noktalar, columns=["PC1", "PC2"], index=df.index)

    def kaydet(self, yol=SEGMENT_DOSYASI) -> None:
        """Eğitilmiş nesneleri diske yazar."""
        yol.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "olcekleyici": self.olcekleyici,
                "kmeans": self.kmeans,
                "pca": self.pca,
                "segment_adlari": self.segment_adlari,
            },
            yol,
            compress=3,
        )

    @classmethod
    def yukle(cls, yol=SEGMENT_DOSYASI) -> "MusteriSegmentasyonu":
        """Kaydedilmiş segmentasyon nesnesini geri yükler."""
        try:
            paket = joblib.load(yol)
        except FileNotFoundError as hata:
            raise FileNotFoundError(
                f"Segment modeli bulunamadı: {yol}. Önce 'python -m src' komutunu çalıştırın."
            ) from hata
        nesne = cls(paket["kmeans"].n_clusters)
        for ad, deger in paket.items():
            setattr(nesne, ad, deger)
        return nesne


def segment_onerisi(segment: str) -> str:
    """Segment adına karşılık gelen kısa iş önerisini döndürür."""
    for ad, oneri in SEGMENT_TANIMLARI.values():
        if segment.startswith(ad):
            return oneri
    return ""


def main() -> int:
    """Segmentasyonu eğitir, profili yazdırır ve kaydeder."""
    try:
        df = veriyi_hazirla()
        seg = MusteriSegmentasyonu()
        print(seg.k_degerlendir(df).round(3).to_string(), "\n")
        seg.egit(df)
        print(seg.profil(df).to_string(), "\n")
        print("PCA açıklanan varyans:", seg.pca.explained_variance_ratio_.round(3))
        print("PCA yükleri:\n", pd.DataFrame(
            seg.pca.components_, index=["PC1", "PC2"], columns=list(SEGMENT_SUTUNLARI)
        ).round(2).to_string())
        _, _, ari = seg.hiyerarsik(df)
        print(f"K-Means / Ward uyumu (düzeltilmiş Rand indeksi): {ari:.3f}")
        seg.kaydet()
        if not MusteriSegmentasyonu.yukle().segment_bul(df).equals(seg.segment_bul(df)):
            raise ValueError("Kaydedilen segment modeli aynı sonucu üretmedi.")
    except (VeriHatasi, ValueError, KeyError, OSError) as hata:
        print(f"Kümeleme hatası: {hata}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
