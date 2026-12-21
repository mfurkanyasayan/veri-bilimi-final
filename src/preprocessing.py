"""Veri indirme, temizleme, özellik üretme ve ön işleme hattı.

Veri sızıntısını (data leakage) önlemek için işlemler iki gruba ayrılmıştır:

* ``VeriTemizleyici`` yalnızca satır bazlı, sabit kurallar uygular. Veriden
  ortalama, medyan gibi bir istatistik ÖĞRENMEZ; bu yüzden ayrımdan önce
  çalışması güvenlidir.
* Veriden bilgi öğrenen her adım (eksik değer doldurma, ölçekleme, kodlama)
  scikit-learn ``Pipeline`` / ``ColumnTransformer`` içindedir ve yalnızca
  eğitim verisine ``fit`` edilir.
"""

from __future__ import annotations

import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------------------------------
# Proje sabitleri
# --------------------------------------------------------------------------
PROJE_KOKU = Path(__file__).resolve().parent.parent
VERI_YOLU = PROJE_KOKU / "data" / "telco_churn.csv"
MODEL_KLASORU = PROJE_KOKU / "models"
RASTGELE_TOHUM = 42
TEST_ORANI = 0.20

# IBM'in kendi GitHub deposundaki özgün veri seti
VERI_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)

HEDEF = "Churn"
KIMLIK = "customerID"

# Ham verideki sütunlar (demet: değiştirilmemesi gereken sabit listeler)
SAYISAL_SUTUNLAR = ("tenure", "MonthlyCharges", "TotalCharges")
EK_HIZMETLER = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)
KATEGORIK_SUTUNLAR = (
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    *EK_HIZMETLER,
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
)
GIRDI_SUTUNLARI = SAYISAL_SUTUNLAR + KATEGORIK_SUTUNLAR

# OzellikUretici tarafından eklenen sütunlar
URETILEN_SUTUNLAR = ("HizmetSayisi", "OrtalamaUcret", "UcretFarki", "LogToplamUcret")

# Grafiklerde ve arayüzde kullanılan Türkçe karşılıklar
SUTUN_ETIKETLERI = {
    "gender": "Cinsiyet",
    "SeniorCitizen": "65 yaş üstü",
    "Partner": "Eşi/partneri var",
    "Dependents": "Bakmakla yükümlü olduğu kişi var",
    "tenure": "Abonelik süresi (ay)",
    "PhoneService": "Telefon hizmeti",
    "MultipleLines": "Birden fazla hat",
    "InternetService": "İnternet hizmeti",
    "OnlineSecurity": "Çevrimiçi güvenlik",
    "OnlineBackup": "Çevrimiçi yedekleme",
    "DeviceProtection": "Cihaz koruması",
    "TechSupport": "Teknik destek",
    "StreamingTV": "TV yayını",
    "StreamingMovies": "Film yayını",
    "Contract": "Sözleşme türü",
    "PaperlessBilling": "Kâğıtsız fatura",
    "PaymentMethod": "Ödeme yöntemi",
    "MonthlyCharges": "Aylık ücret ($)",
    "TotalCharges": "Toplam ücret ($)",
    "Churn": "Müşteri kaybı",
    "HizmetSayisi": "Ek hizmet sayısı",
    "OrtalamaUcret": "Ortalama aylık ödeme ($)",
    "UcretFarki": "Güncel ücret - ortalama ödeme ($)",
    "LogToplamUcret": "Toplam ücret (log)",
}
DEGER_ETIKETLERI = {
    "Yes": "Evet",
    "No": "Hayır",
    "Male": "Erkek",
    "Female": "Kadın",
    "Month-to-month": "Aydan aya",
    "One year": "1 yıllık",
    "Two year": "2 yıllık",
    "Fiber optic": "Fiber optik",
    "DSL": "DSL",
    "Electronic check": "Elektronik çek",
    "Mailed check": "Posta çeki",
    "Bank transfer (automatic)": "Otomatik banka havalesi",
    "Credit card (automatic)": "Otomatik kredi kartı",
}


class VeriHatasi(Exception):
    """Veri indirilemediğinde ya da beklenen yapıda olmadığında fırlatılır."""


class VeriYukleyici:
    """Telco veri setini gerekirse indirir, doğrular ve DataFrame olarak okur."""

    def __init__(self, yol: Path | str = VERI_YOLU, url: str = VERI_URL) -> None:
        self.yol = Path(yol)
        self.url = url

    def indir(self) -> Path:
        """Dosya yoksa gerçek veri setini indirir; asla sentetik veri üretmez."""
        if self.yol.exists():
            return self.yol
        try:
            # macOS'ta python.org kurulumu sistem sertifikalarını görmeyebilir;
            # certifi güncel kök sertifikaları sağlar (doğrulama kapatılmaz).
            baglam = ssl.create_default_context(cafile=certifi.where())
            with urllib.request.urlopen(self.url, timeout=60, context=baglam) as yanit:
                icerik = yanit.read()
        except (urllib.error.URLError, TimeoutError, OSError) as hata:
            raise VeriHatasi(
                f"Veri seti indirilemedi: {hata}\n"
                f"İnternet bağlantınızı kontrol edin veya dosyayı elle indirip "
                f"'{self.yol}' konumuna kaydedin.\nAdres: {self.url}"
            ) from hata
        if not icerik.startswith(b"customerID,"):
            raise VeriHatasi("İndirilen dosya beklenen Telco CSV biçiminde değil.")
        self.yol.parent.mkdir(parents=True, exist_ok=True)
        self.yol.write_bytes(icerik)
        return self.yol

    def yukle(self) -> pd.DataFrame:
        """Ham veriyi hiçbir değişiklik yapmadan okur ve sütunlarını doğrular."""
        yol = self.indir()
        try:
            df = pd.read_csv(yol)
        except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as hata:
            raise VeriHatasi(f"'{yol}' okunamadı: {hata}") from hata

        # Küme farkı ile eksik sütunları bulma
        eksik = {KIMLIK, HEDEF, *GIRDI_SUTUNLARI} - set(df.columns)
        if eksik:
            raise VeriHatasi(f"Veri setinde eksik sütunlar var: {sorted(eksik)}")
        return df


class VeriTemizleyici:
    """Satır bazlı, sabit kurallarla temizlik yapar (veriden istatistik öğrenmez)."""

    def temizle(self, df: pd.DataFrame) -> pd.DataFrame:
        """Temizlenmiş bir kopya döndürür; girdi tablosu değişmez."""
        df = df.copy()

        # TotalCharges metin olarak gelir; boşluk içeren hücreler NaN'a döner.
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

        # Aboneliği yeni başlayan (tenure = 0) müşteriye henüz fatura kesilmemiştir.
        # Bu bir tahmin değil iş kuralıdır, bu yüzden gerçek değer 0'dır.
        yeni_musteri = df["TotalCharges"].isna() & (df["tenure"] == 0)
        df.loc[yeni_musteri, "TotalCharges"] = 0.0

        # "No internet service" bilgisi zaten InternetService sütununda vardır.
        # Tekrarı kaldırmak, birebir aynı kukla değişkenlerin oluşmasını önler.
        tekrarli = [*EK_HIZMETLER, "MultipleLines"]
        df[tekrarli] = df[tekrarli].replace(
            {"No internet service": "No", "No phone service": "No"}
        )

        # 0/1 kodlu yaş bilgisini diğer ikili sütunlarla aynı biçime getirme
        df["SeniorCitizen"] = df["SeniorCitizen"].replace({0: "No", 1: "Yes"}).astype(str)
        return df


class OzellikUretici(BaseEstimator, TransformerMixin):
    """Mevcut sütunlardan yeni özellikler üretir.

    Her hesap yalnızca ilgili satırı kullanır. Pipeline içinde yer aldığı için
    canlı tahminde de eğitimdekiyle birebir aynı dönüşüm uygulanır.
    """

    def fit(self, X: pd.DataFrame, y=None) -> "OzellikUretici":
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["HizmetSayisi"] = (X[list(EK_HIZMETLER)] == "Yes").sum(axis=1)
        # tenure = 0 ise bölme yapılmaz, güncel aylık ücret kullanılır
        ortalama = X["TotalCharges"] / X["tenure"].where(X["tenure"] > 0)
        X["OrtalamaUcret"] = ortalama.fillna(X["MonthlyCharges"])
        X["UcretFarki"] = X["MonthlyCharges"] - X["OrtalamaUcret"]
        # Sağa çarpık dağılımı yumuşatan logaritmik dönüşüm
        X["LogToplamUcret"] = np.log1p(X["TotalCharges"])
        return X


def on_isleyici_olustur() -> Pipeline:
    """Özellik üretme + doldurma + standardizasyon + one-hot kodlama hattını kurar."""
    sayisal_hat = Pipeline(
        [("doldur", SimpleImputer(strategy="median")), ("olcekle", StandardScaler())]
    )
    kategorik_hat = Pipeline(
        [
            ("doldur", SimpleImputer(strategy="most_frequent")),
            (
                "kodla",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    donusturucu = ColumnTransformer(
        [
            ("sayisal", sayisal_hat, list(SAYISAL_SUTUNLAR + URETILEN_SUTUNLAR)),
            ("kategorik", kategorik_hat, list(KATEGORIK_SUTUNLAR)),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("ozellik", OzellikUretici()), ("donustur", donusturucu)])


def egitim_test_ayir(df: pd.DataFrame) -> tuple:
    """Temiz veriyi hedef oranını koruyarak (stratify) eğitim ve teste ayırır.

    Döndürür: ``X_egitim, X_test, y_egitim, y_test``
    """
    X = df[list(GIRDI_SUTUNLARI)]
    y = (df[HEDEF] == "Yes").astype(int)
    return train_test_split(
        X, y, test_size=TEST_ORANI, stratify=y, random_state=RASTGELE_TOHUM
    )


def eksik_deger_ozeti(df: pd.DataFrame) -> pd.DataFrame:
    """NaN değerleri ve yalnızca boşluktan oluşan 'gizli' eksikleri birlikte sayar."""
    satirlar = []
    for sutun in df.columns:
        nan_sayisi = int(df[sutun].isna().sum())
        gizli = 0
        if not pd.api.types.is_numeric_dtype(df[sutun]):
            gizli = int((df[sutun].dropna().astype(str).str.strip() == "").sum())
        satirlar.append(
            {
                "Sütun": sutun,
                "NaN": nan_sayisi,
                "Gizli eksik (boşluk)": gizli,
                "Oran (%)": round(100 * (nan_sayisi + gizli) / len(df), 2),
            }
        )
    return pd.DataFrame(satirlar).set_index("Sütun")


def aykiri_deger_ozeti(df: pd.DataFrame, sutunlar=SAYISAL_SUTUNLAR) -> pd.DataFrame:
    """Sayısal sütunlarda 1.5 x IQR kuralıyla aykırı gözlemleri sayar."""
    satirlar = []
    for sutun in sutunlar:
        q1, q3 = df[sutun].quantile([0.25, 0.75])
        iqr = q3 - q1
        alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        satirlar.append(
            {
                "Sütun": sutun,
                "Q1": q1,
                "Q3": q3,
                "IQR": iqr,
                "Alt sınır": alt,
                "Üst sınır": ust,
                "En küçük": df[sutun].min(),
                "En büyük": df[sutun].max(),
                "Aykırı sayısı": int((~df[sutun].between(alt, ust)).sum()),
            }
        )
    return pd.DataFrame(satirlar).set_index("Sütun").round(2)


def veriyi_hazirla() -> pd.DataFrame:
    """Veriyi yükleyip temizleyen kısa yol."""
    return VeriTemizleyici().temizle(VeriYukleyici().yukle())


def main() -> int:
    """Ön işleme adımlarını çalıştırıp kısa bir rapor yazdırır."""
    try:
        ham = VeriYukleyici().yukle()
        temiz = VeriTemizleyici().temizle(ham)
        X_egitim, X_test, y_egitim, y_test = egitim_test_ayir(temiz)
        hat = on_isleyici_olustur().fit(X_egitim)
    except (VeriHatasi, ValueError, KeyError) as hata:
        print(f"Ön işleme hatası: {hata}", file=sys.stderr)
        return 1
    print(f"Ham veri: {ham.shape[0]} satır, {ham.shape[1]} sütun")
    print(f"Gizli eksik değer: {int(eksik_deger_ozeti(ham)['Gizli eksik (boşluk)'].sum())}")
    print(f"Temizlik sonrası eksik değer: {int(temiz.isna().sum().sum())}")
    print(f"Eğitim: {X_egitim.shape}, kayıp oranı %{100 * y_egitim.mean():.2f}")
    print(f"Test  : {X_test.shape}, kayıp oranı %{100 * y_test.mean():.2f}")
    print(f"Dönüşüm sonrası özellik sayısı: {hat.transform(X_test).shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
