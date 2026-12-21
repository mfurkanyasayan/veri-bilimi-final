"""Telekom müşteri kaybı projesi için Streamlit web arayüzü.

Çalıştırmak için: ``streamlit run app.py``
"""

from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src.clustering import MusteriSegmentasyonu, segment_onerisi
from src.modeling import METRIK_DOSYASI, ChurnTahminci
from src.preprocessing import (
    DEGER_ETIKETLERI,
    EK_HIZMETLER,
    GIRDI_SUTUNLARI,
    SUTUN_ETIKETLERI,
    VeriHatasi,
    veriyi_hazirla,
)

# Renkler defterdekiyle aynıdır: mavi = kalan, turuncu = ayrılan
MAVI, TURUNCU = "#257de0", "#f47230"

st.set_page_config(page_title="Telekom Müşteri Kaybı", page_icon="📶", layout="wide")


# --------------------------------------------------------------------------
# Veri ve modellerin yüklenmesi (önbellek sayesinde yalnızca bir kez çalışır)
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Veri yükleniyor...")
def veri_getir() -> pd.DataFrame:
    """Temiz veriyi segment bilgisiyle birlikte döndürür."""
    df = veriyi_hazirla()
    df["Segment"] = modelleri_getir()[1].segment_bul(df)
    df["Durum"] = df["Churn"].map({"Yes": "Ayrılan", "No": "Kalan"})
    return df


@st.cache_resource(show_spinner="Modeller yükleniyor...")
def modelleri_getir() -> tuple[ChurnTahminci, MusteriSegmentasyonu]:
    """Kaydedilmiş tahmin ve segmentasyon modellerini yükler."""
    return ChurnTahminci(), MusteriSegmentasyonu.yukle()


def etiket(deger: str) -> str:
    """Veri setindeki İngilizce değeri Türkçe karşılığına çevirir."""
    return DEGER_ETIKETLERI.get(deger, deger)


def sayi(deger: float, basamak: int = 0) -> str:
    """Sayıyı Türkçe biçimde yazar (1.234,5)."""
    return f"{deger:,.{basamak}f}".translate(str.maketrans(",.", ".,"))


def oran_grafigi(tablo: pd.DataFrame, kategori: str, baslik: str) -> alt.LayerChart:
    """Gruplara göre kayıp oranını değer etiketli yatay sütunlarla gösterir."""
    ozet = (
        tablo.assign(kayip=(tablo["Churn"] == "Yes") * 100)
        .groupby(kategori)
        .agg(oran=("kayip", "mean"), musteri=("kayip", "size"))
        .reset_index()
    )
    ozet[kategori] = ozet[kategori].map(etiket)
    ozet["yazi"] = ozet["oran"].map(lambda o: f"%{sayi(o, 1)}")
    temel = alt.Chart(ozet).encode(
        y=alt.Y(f"{kategori}:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
        x=alt.X(
            "oran:Q",
            title="Kayıp oranı (%)",
            scale=alt.Scale(domainMax=float(ozet["oran"].max()) * 1.15),
        ),
        tooltip=[
            alt.Tooltip(f"{kategori}:N", title="Grup"),
            alt.Tooltip("yazi:N", title="Kayıp oranı"),
            alt.Tooltip("musteri:Q", title="Müşteri sayısı"),
        ],
    )
    return (
        temel.mark_bar(color=MAVI, cornerRadiusEnd=4, size=22)
        + temel.mark_text(align="left", dx=5, color="#191919").encode(text="yazi:N")
    ).properties(title=baslik, height=90 + 45 * len(ozet))


# --------------------------------------------------------------------------
# Sayfalar
# --------------------------------------------------------------------------
def sayfa_ozet(df: pd.DataFrame) -> None:
    """Filtrelenebilir veri özeti ve grafikler."""
    st.title("Telekom müşteri kaybına genel bakış")
    s1, s2 = st.columns(2)
    sozlesme = s1.multiselect(
        "Sözleşme türü", sorted(df["Contract"].unique()), format_func=etiket,
        placeholder="Tümü",
    )
    internet = s2.multiselect(
        "İnternet hizmeti", sorted(df["InternetService"].unique()),
        format_func=lambda d: "İnternet yok" if d == "No" else etiket(d),
        placeholder="Tümü",
    )
    secim = df
    if sozlesme:
        secim = secim[secim["Contract"].isin(sozlesme)]
    if internet:
        secim = secim[secim["InternetService"].isin(internet)]
    if secim.empty:
        st.info("Bu filtrelerle eşleşen müşteri yok. Filtrelerden birini kaldırın.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Müşteri sayısı", sayi(len(secim)))
    k2.metric("Kayıp oranı", f"%{sayi(100 * (secim['Churn'] == 'Yes').mean(), 1)}")
    k3.metric("Ortalama abonelik", f"{sayi(secim['tenure'].mean(), 1)} ay")
    k4.metric("Ortalama aylık ücret", f"{sayi(secim['MonthlyCharges'].mean(), 2)} $")

    sol, sag = st.columns(2)
    sol.altair_chart(
        oran_grafigi(secim, "Contract", "Sözleşme türüne göre kayıp"), width="stretch"
    )
    sag.altair_chart(
        oran_grafigi(secim, "PaymentMethod", "Ödeme yöntemine göre kayıp"), width="stretch"
    )

    secilen = st.segmented_control(
        "Dağılımı gösterilecek değişken",
        ["tenure", "MonthlyCharges", "TotalCharges"],
        default="tenure",
        format_func=SUTUN_ETIKETLERI.get,
    ) or "tenure"
    aralik = alt.Scale(domain=[0, float(df[secilen].max())], nice=True)
    for durum, renk in (("Ayrılan", TURUNCU), ("Kalan", MAVI)):
        st.altair_chart(
            alt.Chart(secim.loc[secim["Durum"] == durum, [secilen]])
            .mark_bar(color=renk)
            .encode(
                x=alt.X(f"{secilen}:Q", bin=alt.Bin(maxbins=30), scale=aralik,
                        title=SUTUN_ETIKETLERI[secilen]),
                y=alt.Y("count():Q", title="Müşteri sayısı"),
                tooltip=[alt.Tooltip("count():Q", title="Müşteri sayısı")],
            )
            .properties(height=210, title=f"{durum} müşteriler"),
            width="stretch",
        )

    with st.expander("Veri tablosu"):
        st.dataframe(
            secim.drop(columns=["Durum", "Churn"])
            .assign(**{"Müşteri kaybı": secim["Churn"].map(etiket)})
            .rename(columns=SUTUN_ETIKETLERI),
            hide_index=True,
        )


def musteri_formu(df: pd.DataFrame) -> pd.DataFrame:
    """Kullanıcıdan müşteri bilgilerini alır ve tek satırlık tablo döndürür."""
    evet_hayir = ["No", "Yes"]
    musteri: dict[str, object] = {}

    def secim(kutu, sutun: str, secenekler: list[str], **ek) -> str:
        return kutu.selectbox(
            SUTUN_ETIKETLERI[sutun], secenekler, format_func=ek.pop("bicim", etiket),
            key=sutun, **ek,
        )

    a, b, c = st.columns(3)
    a.subheader("Müşteri")
    for sutun, secenekler in {
        "gender": ["Female", "Male"],
        "SeniorCitizen": evet_hayir,
        "Partner": evet_hayir,
        "Dependents": evet_hayir,
    }.items():
        musteri[sutun] = secim(a, sutun, secenekler)

    b.subheader("Hizmetler")
    musteri["PhoneService"] = secim(b, "PhoneService", ["Yes", "No"])
    musteri["MultipleLines"] = (
        secim(b, "MultipleLines", evet_hayir) if musteri["PhoneService"] == "Yes" else "No"
    )
    musteri["InternetService"] = secim(
        b, "InternetService", ["Fiber optic", "DSL", "No"],
        bicim=lambda d: "İnternet yok" if d == "No" else etiket(d),
    )
    internet_var = musteri["InternetService"] != "No"
    secilenler = b.multiselect(
        "Ek internet hizmetleri", EK_HIZMETLER, format_func=SUTUN_ETIKETLERI.get,
        disabled=not internet_var, placeholder="Hizmet seçin",
    )
    for hizmet in EK_HIZMETLER:
        musteri[hizmet] = "Yes" if internet_var and hizmet in secilenler else "No"

    c.subheader("Sözleşme ve ücret")
    musteri["Contract"] = secim(c, "Contract", ["Month-to-month", "One year", "Two year"])
    musteri["PaymentMethod"] = secim(
        c, "PaymentMethod",
        ["Electronic check", "Mailed check", "Bank transfer (automatic)",
         "Credit card (automatic)"],
    )
    musteri["PaperlessBilling"] = secim(c, "PaperlessBilling", ["Yes", "No"])
    musteri["tenure"] = c.slider("Abonelik süresi (ay)", 0, 72, 6)
    musteri["MonthlyCharges"] = c.slider("Aylık ücret ($)", 18.0, 120.0, 80.0, 0.5)
    # Toplam ücret ayrıca sorulmaz; süre x aylık ücret olarak yaklaşık hesaplanır
    musteri["TotalCharges"] = musteri["tenure"] * musteri["MonthlyCharges"]
    c.caption(f"Yaklaşık toplam ücret: {sayi(musteri['TotalCharges'], 2)} $")

    # Model, veride hiç görülmemiş ücret-hizmet bileşimlerinde güvenilir değildir
    benzer = df.loc[
        (df["InternetService"] == musteri["InternetService"])
        & (df["PhoneService"] == musteri["PhoneService"]),
        "MonthlyCharges",
    ]
    if benzer.empty:
        c.caption("⚠️ Veri setinde bu hizmet bileşimine sahip müşteri yok; tahmin güvenilir değildir.")
    elif not benzer.min() <= musteri["MonthlyCharges"] <= benzer.max():
        c.caption(
            f"⚠️ Bu hizmetlerde gerçek ücretler {sayi(benzer.min(), 2)} - "
            f"{sayi(benzer.max(), 2)} $ arasındadır; bu aralığın dışındaki tahmin güvenilir değildir."
        )
    return pd.DataFrame([musteri])[list(GIRDI_SUTUNLARI)]


def sayfa_tahmin(df: pd.DataFrame) -> None:
    """Tek müşteri için canlı kayıp tahmini ve segment gösterimi."""
    st.title("Canlı müşteri kaybı tahmini")
    st.write("Bilgileri değiştirdikçe tahmin ve segment anında güncellenir.")
    tahminci, segmentasyon = modelleri_getir()
    sonuc_alani = st.container(border=True)
    musteri = musteri_formu(df)

    try:
        sonuc = tahminci.tahmin_et(musteri).iloc[0]
        segment = segmentasyon.segment_bul(musteri).iloc[0]
    except (ValueError, KeyError) as hata:
        st.error(f"Tahmin yapılamadı: {hata}")
        return

    olasilik = float(sonuc["olasilik"])
    segment_kaybi = 100 * (df.loc[df["Segment"] == segment, "Churn"] == "Yes").mean()
    with sonuc_alani:
        s1, s2, s3 = st.columns([1, 1.4, 1.4])
        s1.metric("Kayıp olasılığı", f"%{sayi(100 * olasilik, 1)}")
        s2.metric("Segment", segment)
        s3.metric("Segmentin gerçek kayıp oranı", f"%{sayi(segment_kaybi, 1)}")
        st.progress(olasilik)
        esik = f"%{sayi(100 * tahminci.esik, 1)}"
        if sonuc["kayip_bekleniyor"]:
            st.warning(f"Ayrılma riski var: olasılık, {esik} karar eşiğinin üzerinde.", icon="⚠️")
        else:
            st.success(f"Kalması bekleniyor: olasılık, {esik} karar eşiğinin altında.", icon="✅")
        st.write(f"**Segment önerisi:** {segment_onerisi(segment)}")


def sayfa_segment(df: pd.DataFrame) -> None:
    """Segment profilleri ve müşteri haritası."""
    st.title("Müşteri segmentleri")
    st.write("Segmentler abonelik süresi, aylık ücret ve ek hizmet sayısına göre K-Means ile oluşturuldu.")
    _, segmentasyon = modelleri_getir()
    profil = segmentasyon.profil(df)
    st.dataframe(
        profil.style.format(lambda d: sayi(d, 0 if float(d) > 200 else 1))
    )

    sol, sag = st.columns([1.4, 1])
    ornek = df.sample(min(1500, len(df)), random_state=42)
    secilen = sol.selectbox("Haritada vurgulanacak segment", list(profil.index))
    nokta = ornek.assign(Grup=ornek["Segment"].where(ornek["Segment"] == secilen, "Diğer"))
    harita = (
        alt.Chart(nokta[["tenure", "MonthlyCharges", "Segment", "Grup", "Durum"]])
        .mark_circle(size=45, opacity=0.65)
        .encode(
            x=alt.X("tenure:Q", title="Abonelik süresi (ay)"),
            y=alt.Y("MonthlyCharges:Q", title="Aylık ücret ($)"),
            color=alt.Color(
                "Grup:N", title=None,
                scale=alt.Scale(domain=[secilen, "Diğer"], range=[MAVI, "#d0d0d0"]),
                legend=alt.Legend(orient="top"),
            ),
            tooltip=[
                alt.Tooltip("Segment:N"), alt.Tooltip("Durum:N"),
                alt.Tooltip("tenure:Q", title="Süre (ay)"),
                alt.Tooltip("MonthlyCharges:Q", title="Aylık ücret ($)"),
            ],
        )
        .properties(height=380, title="Müşteri haritası (1.500 müşterilik rastgele örnek)")
    )
    sol.altair_chart(harita, width="stretch")
    sag.altair_chart(oran_grafigi(df, "Segment", "Segmentlere göre kayıp"), width="stretch")
    sag.markdown(f"**{secilen}:** {segment_onerisi(secilen)}")


def sayfa_model(_: pd.DataFrame) -> None:
    """Eğitim sırasında kaydedilen gerçek metrikler."""
    st.title("Model başarımı")
    rapor = json.loads(METRIK_DOSYASI.read_text(encoding="utf-8"))
    st.write(
        f"Seçilen model: **{rapor['en_iyi_model']}**. Sonuçlar, modelin eğitimde görmediği "
        f"{sayi(rapor['satir_sayisi']['test'])} müşteriyle ölçüldü."
    )
    for kutu, (ad, deger) in zip(st.columns(5), rapor["final_test"].items()):
        kutu.metric(ad, sayi(deger, 3))

    sol, sag = st.columns(2)
    sol.subheader("Karmaşıklık matrisi")
    m = rapor["karmasiklik_matrisi"]
    sol.table(
        pd.DataFrame(
            [[m["TN"], m["FP"]], [m["FN"], m["TP"]]],
            index=["Gerçekte kaldı", "Gerçekte ayrıldı"],
            columns=["Kalır tahmini", "Ayrılır tahmini"],
        )
    )
    sol.write(
        f"Model, ayrılan {m['TP'] + m['FN']} müşterinin {m['TP']} tanesini önceden yakaladı; "
        f"kalan {m['FP']} müşteri için gereksiz uyarı verdi."
    )
    onem = pd.DataFrame(rapor["ozellik_onemi"]).head(8)
    sag.altair_chart(
        alt.Chart(onem)
        .mark_bar(color=MAVI, cornerRadiusEnd=4, size=20)
        .encode(
            x=alt.X("Önem:Q", title="Karıştırıldığında ROC-AUC düşüşü"),
            y=alt.Y("Özellik:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
            tooltip=["Özellik", alt.Tooltip("Önem:Q", format=".4f")],
        )
        .properties(height=320, title="Tahmini en çok etkileyen özellikler"),
        width="stretch",
    )
    st.subheader("Aday modeller (5 katlı çapraz doğrulama, 0,50 eşiği)")
    st.dataframe(pd.DataFrame(rapor["capraz_dogrulama"]).T.style.format("{:.3f}", decimal=","))


SAYFALAR = {
    "Genel bakış": sayfa_ozet,
    "Kayıp tahmini": sayfa_tahmin,
    "Segmentler": sayfa_segment,
    "Model başarımı": sayfa_model,
}


def main() -> None:
    """Gezinme menüsünü kurar ve seçilen sayfayı çizer."""
    st.sidebar.header("📶 Müşteri kaybı analizi")
    secim = st.sidebar.radio("Sayfa", list(SAYFALAR), label_visibility="collapsed")
    st.sidebar.caption("Veri: IBM Telco Customer Churn")
    try:
        df = veri_getir()
        SAYFALAR[secim](df)
    except VeriHatasi as hata:
        st.error(str(hata))
    except FileNotFoundError as hata:
        st.error(f"Gerekli dosya eksik: {hata}. Önce `python -m src` komutunu çalıştırın.")


main()
