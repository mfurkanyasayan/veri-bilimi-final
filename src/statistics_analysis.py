"""Betimsel istatistikler ve hipotez testleri.

Her test, sayısal sonucun yanında düz Türkçe bir yorum da döndürür.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from src.preprocessing import (
    DEGER_ETIKETLERI,
    SAYISAL_SUTUNLAR,
    SUTUN_ETIKETLERI,
    VeriHatasi,
    veriyi_hazirla,
)


def p_yaz(p: float) -> str:
    """Çok küçük p-değerlerini yanıltıcı '0.0000' yerine '< 0.001' olarak yazar."""
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


@dataclass
class TestSonucu:
    """Bir hipotez testinin sonucunu ve yorumunu taşıyan veri yapısı."""

    test: str
    h0: str
    istatistik: float
    p_degeri: float
    etki: str
    yorum: str
    ayrintilar: dict = field(default_factory=dict)

    # pytest'in bu sınıfı test sınıfı sanmasını engeller
    __test__ = False

    def __str__(self) -> str:
        satirlar = [
            self.test,
            f"  H0 hipotezi : {self.h0}",
            f"  İstatistik  : {self.istatistik:.3f}",
            f"  p-değeri    : {p_yaz(self.p_degeri)}",
            f"  Etki        : {self.etki}",
            *(f"  {ad}: {deger}" for ad, deger in self.ayrintilar.items()),
            f"  Yorum       : {self.yorum}",
        ]
        return "\n".join(satirlar)


class IstatistikAnalizi:
    """Temizlenmiş Telco verisi üzerinde istatistiksel analizleri yürütür."""

    def __init__(self, df: pd.DataFrame, alfa: float = 0.05) -> None:
        if df.empty:
            raise ValueError("Analiz için boş olmayan bir tablo gerekir.")
        self.df = df
        self.alfa = alfa

    # ------------------------------------------------------------------
    # Betimsel istatistikler
    # ------------------------------------------------------------------
    def betimsel_ozet(self, sutunlar=SAYISAL_SUTUNLAR) -> pd.DataFrame:
        """Merkezi eğilim ve dağılım ölçülerini tek tabloda toplar."""
        ozet = {}
        for sutun in sutunlar:
            seri = self.df[sutun].dropna()
            q1, q3 = np.percentile(seri, [25, 75])
            ozet[SUTUN_ETIKETLERI.get(sutun, sutun)] = {
                "Ortalama": seri.mean(),
                "Medyan": seri.median(),
                "Mod": seri.mode().iloc[0],
                "Standart sapma": seri.std(),
                "Varyans": seri.var(),
                "En küçük": seri.min(),
                "En büyük": seri.max(),
                "Değişim aralığı": seri.max() - seri.min(),
                "Çeyrekler arası açıklık": q3 - q1,
                "Değişim katsayısı (%)": 100 * seri.std() / seri.mean(),
                "Çarpıklık": seri.skew(),
                "Basıklık": seri.kurt(),
            }
        return pd.DataFrame(ozet).round(2)

    # ------------------------------------------------------------------
    # Hipotez testleri
    # ------------------------------------------------------------------
    def _karar(self, p: float) -> str:
        return (
            "H0 reddedilir; fark istatistiksel olarak anlamlıdır"
            if p < self.alfa
            else "H0 reddedilemez; anlamlı bir fark olduğuna dair yeterli kanıt yoktur"
        )

    def t_testi(self, sutun: str) -> TestSonucu:
        """Ayrılan ve kalan müşterilerin ortalamalarını bağımsız T testiyle kıyaslar.

        Önce Levene testiyle varyans eşitliği denetlenir; varyanslar farklıysa
        Welch düzeltmesi kullanılır.
        """
        ayrilan = self.df.loc[self.df["Churn"] == "Yes", sutun]
        kalan = self.df.loc[self.df["Churn"] == "No", sutun]
        levene_p = stats.levene(ayrilan, kalan).pvalue
        esit_varyans = levene_p >= self.alfa
        sonuc = stats.ttest_ind(ayrilan, kalan, equal_var=esit_varyans)
        ga = sonuc.confidence_interval(0.95)

        n1, n2 = len(ayrilan), len(kalan)
        ortak_ss = np.sqrt(
            ((n1 - 1) * ayrilan.var() + (n2 - 1) * kalan.var()) / (n1 + n2 - 2)
        )
        cohen_d = (ayrilan.mean() - kalan.mean()) / ortak_ss
        ad = SUTUN_ETIKETLERI.get(sutun, sutun)
        return TestSonucu(
            test=f"Bağımsız iki örneklem T testi ({'Student' if esit_varyans else 'Welch'}): {ad}",
            h0="Ayrılan ve kalan müşterilerin ortalamaları eşittir.",
            istatistik=float(sonuc.statistic),
            p_degeri=float(sonuc.pvalue),
            etki=f"Cohen d = {cohen_d:.2f}",
            yorum=(
                f"p {p_yaz(sonuc.pvalue)} olduğundan {self._karar(sonuc.pvalue)}. "
                f"Ortalama, ayrılanlarda {ayrilan.mean():.2f}, kalanlarda {kalan.mean():.2f}."
            ),
            ayrintilar={
                "Levene p-değeri": p_yaz(levene_p),
                "Farkın %95 güven aralığı": f"[{ga.low:.2f}, {ga.high:.2f}]",
            },
        )

    def oran_testi(self, sutun: str, grup1: str, grup2: str) -> TestSonucu:
        """İki müşteri grubunun kayıp oranlarını iki örneklem z testiyle kıyaslar."""
        kayiplar, adetler = [], []
        for grup in (grup1, grup2):
            secim = self.df.loc[self.df[sutun] == grup, "Churn"]
            if secim.empty:
                raise ValueError(f"'{sutun}' sütununda '{grup}' grubu bulunamadı.")
            kayiplar.append(int((secim == "Yes").sum()))
            adetler.append(len(secim))
        z, p = proportions_ztest(kayiplar, adetler)
        oran1, oran2 = (k / n for k, n in zip(kayiplar, adetler))
        alt, ust = confint_proportions_2indep(
            kayiplar[0], adetler[0], kayiplar[1], adetler[1], compare="diff"
        )
        ad1, ad2 = (DEGER_ETIKETLERI.get(g, g) for g in (grup1, grup2))
        return TestSonucu(
            test=f"İki örneklem oran testi: {SUTUN_ETIKETLERI.get(sutun, sutun)}",
            h0=f"'{ad1}' ve '{ad2}' gruplarının kayıp oranları eşittir.",
            istatistik=float(z),
            p_degeri=float(p),
            etki=f"Oran farkı = {100 * (oran1 - oran2):.1f} puan",
            yorum=(
                f"p {p_yaz(p)} olduğundan {self._karar(p)}. Kayıp oranı '{ad1}' grubunda "
                f"%{100 * oran1:.1f}, '{ad2}' grubunda %{100 * oran2:.1f}."
            ),
            ayrintilar={
                "Farkın %95 güven aralığı": f"[{100 * alt:.1f}, {100 * ust:.1f}] puan",
            },
        )

    def anova(self, sayisal: str, kategorik: str) -> TestSonucu:
        """İkiden fazla grubun ortalamasını tek yönlü ANOVA ile kıyaslar.

        ANOVA'nın eşit varyans ve normallik varsayımlarına duyarlılığı,
        parametrik olmayan Kruskal-Wallis testiyle ayrıca kontrol edilir.
        """
        gruplar = {ad: g[sayisal].to_numpy() for ad, g in self.df.groupby(kategorik)}
        f, p = stats.f_oneway(*gruplar.values())
        kruskal_p = stats.kruskal(*gruplar.values()).pvalue
        levene_p = stats.levene(*gruplar.values()).pvalue

        genel = self.df[sayisal].mean()
        gruplar_arasi = sum(len(g) * (g.mean() - genel) ** 2 for g in gruplar.values())
        toplam = ((self.df[sayisal] - genel) ** 2).sum()
        eta2 = gruplar_arasi / toplam
        ortalamalar = ", ".join(
            f"{DEGER_ETIKETLERI.get(ad, ad)}: {g.mean():.2f}" for ad, g in gruplar.items()
        )
        return TestSonucu(
            test=(
                f"Tek yönlü ANOVA: {SUTUN_ETIKETLERI.get(sayisal, sayisal)} ~ "
                f"{SUTUN_ETIKETLERI.get(kategorik, kategorik)}"
            ),
            h0="Tüm grupların ortalamaları eşittir.",
            istatistik=float(f),
            p_degeri=float(p),
            etki=f"Eta kare = {eta2:.3f} (gruplar değişkenliğin yüzde {100 * eta2:.1f} kadarını açıklıyor)",
            yorum=(
                f"p {p_yaz(p)} olduğundan {self._karar(p)}. "
                f"Grup ortalamaları: {ortalamalar}."
            ),
            ayrintilar={
                "Levene p-değeri": p_yaz(levene_p),
                "Kruskal-Wallis p-değeri (sağlama)": p_yaz(kruskal_p),
            },
        )

    def tukey(self, sayisal: str, kategorik: str) -> pd.DataFrame:
        """ANOVA sonrası hangi grup çiftlerinin farklı olduğunu Tukey HSD ile bulur."""
        sonuc = pairwise_tukeyhsd(self.df[sayisal], self.df[kategorik], alpha=self.alfa)
        adlar = [DEGER_ETIKETLERI.get(g, g) for g in sonuc.groupsunique]
        ilk, ikinci = np.triu_indices(len(adlar), 1)
        return pd.DataFrame(
            {
                "Grup 1": [adlar[i] for i in ilk],
                "Grup 2": [adlar[i] for i in ikinci],
                "Ortalama farkı": sonuc.meandiffs.round(2),
                "%95 alt": sonuc.confint[:, 0].round(2),
                "%95 üst": sonuc.confint[:, 1].round(2),
                "p-değeri": [p_yaz(p) for p in sonuc.pvalues],
                "Fark anlamlı mı?": np.where(sonuc.reject, "Evet", "Hayır"),
            }
        )

    def korelasyon(self, sutunlar=SAYISAL_SUTUNLAR) -> pd.DataFrame:
        """Sütun çiftleri için Pearson r, Spearman rho ve p-değerlerini hesaplar.

        Müşteri kaybı 0/1 olarak eklenir; onunla hesaplanan Pearson katsayısı
        'nokta çift serili korelasyon' ile aynıdır.
        """
        tablo = self.df[list(sutunlar)].copy()
        tablo["Churn"] = (self.df["Churn"] == "Yes").astype(int)
        satirlar = []
        for i, a in enumerate(tablo.columns):
            for b in tablo.columns[i + 1 :]:
                r, p = stats.pearsonr(tablo[a], tablo[b])
                rho = stats.spearmanr(tablo[a], tablo[b]).statistic
                buyukluk = abs(r)
                guc = (
                    "güçlü" if buyukluk >= 0.7 else "orta" if buyukluk >= 0.3 else "zayıf"
                )
                yon = "pozitif" if r > 0 else "negatif"
                satirlar.append(
                    {
                        "Değişken 1": SUTUN_ETIKETLERI[a],
                        "Değişken 2": SUTUN_ETIKETLERI[b],
                        "Pearson r": round(r, 3),
                        "Spearman rho": round(rho, 3),
                        "p-değeri": p_yaz(p),
                        "Yorum": f"{guc} {yon} ilişki"
                        + ("" if p < self.alfa else " (anlamlı değil)"),
                    }
                )
        return pd.DataFrame(satirlar)


def main() -> int:
    """Temel testleri çalıştırıp sonuçları yazdırır."""
    try:
        analiz = IstatistikAnalizi(veriyi_hazirla())
        print(analiz.betimsel_ozet().to_string(), "\n")
        testler = [
            analiz.t_testi("tenure"),
            analiz.t_testi("MonthlyCharges"),
            analiz.oran_testi("InternetService", "Fiber optic", "DSL"),
            analiz.oran_testi("gender", "Female", "Male"),
            analiz.anova("MonthlyCharges", "Contract"),
            analiz.anova("tenure", "PaymentMethod"),
        ]
        for sonuc in testler:
            print(sonuc, "\n")
        print(analiz.tukey("MonthlyCharges", "Contract").to_string(index=False), "\n")
        print(analiz.tukey("tenure", "PaymentMethod").to_string(index=False), "\n")
        print(analiz.korelasyon().to_string(index=False))
    except (VeriHatasi, ValueError, KeyError) as hata:
        print(f"İstatistik analizi hatası: {hata}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
