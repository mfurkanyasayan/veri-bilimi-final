# Telekom Müşteri Kaybı (Churn) Tahmini ve Segmentasyonu

- **Hazırlayan:** Muhammed Furkan Yaşayan
- **Öğrenci No:** 20251129047
- **Ders:** MBIL 211 – Sistem Analizi ve Tasarımı
- **Öğretim Elemanı:** Abdulkadir Kocer

Bu proje, bir telekom şirketinin ayrılma riski yüksek müşterilerini önceden tahmin eder ve müşterileri davranışlarına göre segmentlere ayırır. Sistem Analizi ve Tasarımı dersi final projesi olarak CRISP-DM yöntemiyle hazırlanmıştır.

**Öne çıkan sonuç:** En iyi model, daha önce görmediği 1.409 müşteride **0,848 ROC-AUC** değerine ulaştı ve ayrılan müşterilerin **%72,5**'ini önceden yakaladı.

![Kayıp tahmini ekranı](assets/app_2_tahmin.png)

## İçindekiler

- [Projenin amacı](#projenin-amacı)
- [Veri bilimi konularıyla ilişkisi](#veri-bilimi-konularıyla-ilişkisi)
- [Kurulum ve çalıştırma (macOS)](#kurulum-ve-çalıştırma-macos)
- [Proje yapısı](#proje-yapısı)
- [Veri seti](#veri-seti)
- [CRISP-DM özeti](#crisp-dm-özeti)
- [Model sonuçları](#model-sonuçları)
- [Öne çıkan bulgular](#öne-çıkan-bulgular)
- [Ekran görüntüleri](#ekran-görüntüleri)
- [PySpark ile ölçeklendirme](#pyspark-ile-ölçeklendirme)
- [Sınırlılıklar](#sınırlılıklar)

## Projenin amacı

Proje üç soruya yanıt arar:

1. Ayrılan müşterileri kalanlardan ayıran özellikler nelerdir?
2. Hangi müşterilerin ayrılma olasılığı yüksektir?
3. Hangi müşteri grubuna nasıl yaklaşılmalıdır?

## Veri bilimi konularıyla ilişkisi

Projede dersin Veri Bilimi başlığındaki konuların her biri uygulanmıştır:

| Konu | Projede nerede? |
|---|---|
| Veri Manipülasyonu | pandas ile gruplama, filtreleme ve özet tablolar (`src/statistics_analysis.py`, `src/clustering.py`, not defteri) |
| Veri Ön İşleme | Gizli eksik değerlerin düzeltilmesi, aykırı değer analizi, özellik üretme, ölçekleme ve kodlama (`src/preprocessing.py`) |
| Veri Okuryazarlığı | Her grafiğin ve testin altında düz Türkçe yorum; sınırlılıklar ve ilişki/neden-sonuç ayrımı |
| Veri Görselleştirme | 12 analiz grafiği (`assets/`) ve etkileşimli Streamlit arayüzü (`app.py`) |
| Veri Bilimi ve Yapay Zekâya Giriş | İş probleminin denetimli (sınıflandırma) ve denetimsiz (kümeleme) öğrenmeyle çözülmesi |
| Veri Bilimi Proje Döngüsü | CRISP-DM'in 6 adımı uçtan uca uygulandı ([özet](#crisp-dm-özeti)) |
| Veri Bilimi için İstatistik | Betimsel istatistikler, T testi, oran testi, ANOVA, Tukey HSD, korelasyon (`src/statistics_analysis.py`) |
| Python ile Büyük Veri | Aynı sürecin PySpark karşılığı (`pyspark_demo.py`) |
| Python | Sınıflara ayrılmış, hata yönetimli, modüler paket yapısı (`src/`) |
| Makine Öğrenmesi | 5 modelin karşılaştırılması, hiperparametre ayarı, eşik seçimi, K-Means ve hiyerarşik kümeleme (`src/modeling.py`, `src/clustering.py`) |

## Kurulum ve çalıştırma (macOS)

**Python 3.11 veya üstü gerekir** (pandas 3.x bu sürümü ister). Python 3.13 ve Apple Silicon üzerinde denenmiştir. Komutları proje klasöründe çalıştırın.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Web arayüzünü açma** (eğitilmiş modeller depoda hazırdır):

```bash
streamlit run app.py
```

**Modelleri yeniden eğitme** (veri yoksa otomatik indirilir):

```bash
python -m src
```

**Not defterini açma veya baştan çalıştırma:**

```bash
jupyter lab notebooks/analiz.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/analiz.ipynb
```

### XGBoost ve LightGBM (isteğe bağlı)

Bu kütüphaneler macOS'ta OpenMP (`libomp`) gerektirir. Aşağıdaki sonuçların alındığı bilgisayarda `libomp` bulunmadığından bu iki model karşılaştırmaya **dâhil edilmemiştir**. Eklemek için [Homebrew](https://brew.sh/tr/) kuruluyken:

```bash
brew install libomp
pip install -r requirements-opsiyonel.txt
python -m src
```

Kod, kütüphaneleri kendiliğinden algılar. Bu durumda sonuç tabloları ve seçilen model değişebilir.

## Proje yapısı

```text
├── data/telco_churn.csv          # Gerçek veri seti
├── src/
│   ├── __main__.py               # Tüm adımları sırayla çalıştırır (python -m src)
│   ├── preprocessing.py          # İndirme, temizleme, özellik üretme, ön işleme hattı
│   ├── statistics_analysis.py    # Betimsel istatistikler ve hipotez testleri
│   ├── modeling.py               # Model karşılaştırma, ayar, eşik seçimi, kayıt
│   └── clustering.py             # K-Means, hiyerarşik kümeleme, PCA
├── models/                       # Eğitilmiş model, ön işleyici, segmentasyon, metrikler
├── notebooks/analiz.ipynb        # Çıktılarıyla birlikte tüm analiz
├── assets/                       # Grafikler ve ekran görüntüleri
├── app.py                        # Streamlit arayüzü
├── pyspark_demo.py               # Büyük veri örneği
├── requirements.txt
└── requirements-opsiyonel.txt    # XGBoost ve LightGBM
```

## Veri seti

**Kaynak:** [IBM / telco-customer-churn-on-icp4d](https://github.com/IBM/telco-customer-churn-on-icp4d) (Apache 2.0 lisanslı depo). Veri setinde 7.043 müşteri ve 21 sütun vardır; müşterilerin %26,5'i ayrılmıştır. Projede sentetik veri kullanılmamıştır.

### Sütun sözlüğü

| Sütun | Açıklama | Değerler |
|---|---|---|
| `customerID` | Müşteri numarası (modelde kullanılmaz) | Metin |
| `gender` | Cinsiyet | Female, Male |
| `SeniorCitizen` | 65 yaş üstü mü? | 0, 1 |
| `Partner` | Eşi veya partneri var mı? | Yes, No |
| `Dependents` | Bakmakla yükümlü olduğu kişi var mı? | Yes, No |
| `tenure` | Abonelik süresi (ay) | 0-72 |
| `PhoneService` | Telefon hizmeti | Yes, No |
| `MultipleLines` | Birden fazla hat | Yes, No, No phone service |
| `InternetService` | İnternet hizmeti türü | DSL, Fiber optic, No |
| `OnlineSecurity` | Çevrimiçi güvenlik | Yes, No, No internet service |
| `OnlineBackup` | Çevrimiçi yedekleme | Yes, No, No internet service |
| `DeviceProtection` | Cihaz koruması | Yes, No, No internet service |
| `TechSupport` | Teknik destek | Yes, No, No internet service |
| `StreamingTV` | TV yayını | Yes, No, No internet service |
| `StreamingMovies` | Film yayını | Yes, No, No internet service |
| `Contract` | Sözleşme türü | Month-to-month, One year, Two year |
| `PaperlessBilling` | Kâğıtsız fatura | Yes, No |
| `PaymentMethod` | Ödeme yöntemi | Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic) |
| `MonthlyCharges` | Aylık ücret ($) | 18,25-118,75 |
| `TotalCharges` | Bugüne kadarki toplam ücret ($) | 11 kayıtta boş |
| `Churn` | **Hedef:** Müşteri ayrıldı mı? | Yes, No |

## CRISP-DM özeti

| Adım | Yapılanlar |
|---|---|
| **1. İş problemi** | Ayrılacak müşterileri önceden bulma hedefi ve ROC-AUC ana ölçütü belirlendi. |
| **2. Veriyi anlama** | Betimsel istatistikler, grafikler, T testi, oran testi, ANOVA ve korelasyon analizi yapıldı. |
| **3. Veri hazırlama** | 11 gizli eksik değer düzeltildi, 4 yeni özellik üretildi, ölçekleme ve kodlama Pipeline ile kuruldu. |
| **4. Modelleme** | 5 model 5 katlı çapraz doğrulamayla karşılaştırıldı, en iyisinin hiperparametreleri ayarlandı. |
| **5. Değerlendirme** | Son model, seçimlerde hiç kullanılmayan %20'lik test setiyle ölçüldü. |
| **6. Kullanıma alma** | Model kaydedildi ve Streamlit arayüzüne bağlandı. |

**Veri sızıntısı önlemi:** Ölçekleme, kodlama ve eksik değer doldurma yalnızca eğitim verisinden öğrenilir. Model, hiperparametre ve karar eşiği de yalnızca eğitim verisiyle seçilir.

## Model sonuçları

Tablolar `models/metrikler.json` dosyasındaki gerçek çalıştırma çıktılarından alınmıştır.

**5 katlı çapraz doğrulama (eğitim verisi, eşik 0,50).** Model seçimi bu tabloya göre yapıldı.

| Model | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| Lojistik Regresyon | 0,849 ± 0,013 | 0,597 | 0,670 | 0,540 | 0,807 |
| Gradient Boosting | 0,845 ± 0,013 | 0,569 | 0,661 | 0,500 | 0,799 |
| Random Forest | 0,843 ± 0,011 | 0,565 | 0,666 | 0,492 | 0,799 |
| Hist Gradient Boosting | 0,840 ± 0,010 | 0,580 | 0,654 | 0,521 | 0,799 |
| KNN | 0,836 ± 0,010 | 0,590 | 0,632 | 0,555 | 0,796 |

**Test seti.** Aday modellerin eşiği 0,50'dir.

| Model | ROC-AUC | F1 | Precision | Recall | Accuracy |
|---|---:|---:|---:|---:|---:|
| Lojistik Regresyon | 0,847 | 0,588 | 0,666 | 0,527 | 0,804 |
| Random Forest | 0,845 | 0,583 | 0,664 | 0,519 | 0,803 |
| Hist Gradient Boosting | 0,844 | 0,577 | 0,654 | 0,516 | 0,799 |
| Gradient Boosting | 0,842 | 0,578 | 0,671 | 0,508 | 0,803 |
| KNN | 0,836 | 0,599 | 0,629 | 0,572 | 0,797 |
| Ayarlanmış Lojistik Regresyon (eşik 0,50) | 0,848 | 0,588 | 0,666 | 0,527 | 0,804 |
| **Ayarlanmış Lojistik Regresyon (eşik 0,344)** | **0,848** | **0,635** | **0,565** | **0,725** | **0,779** |

- Modeller arasındaki farklar, çapraz doğrulama katlarındaki oynama kadar küçüktür. Lojistik Regresyon en yüksek ortalamayı almasının yanında en kolay açıklanan modeldir.
- Hiperparametre ayarı çapraz doğrulama ROC-AUC değerini yalnızca 0,8491 değerinden 0,8496 değerine çıkardı.
- Asıl kazanç eşik seçiminden geldi: Recall 0,527 değerinden 0,725 değerine yükseldi, Precision ise 0,666 değerinden 0,565 değerine indi.
- Test setinde ayrılan 374 müşterinin 271 tanesi yakalandı, 103 tanesi kaçırıldı; 209 müşteri için gereksiz uyarı verildi.

![Karmaşıklık matrisi ve ROC eğrisi](assets/07_degerlendirme.png)

## Öne çıkan bulgular

- **İlk yıl kritiktir.** Kayıp oranı ilk 12 ayda %47,4, dört yılı aşan müşterilerde %9,5'tir.
- **Sözleşme süresi uzadıkça kayıp düşer.** Aydan aya sözleşmede %42,7, 2 yıllık sözleşmede %2,8'dir.
- **Fiber optik müşterileri DSL müşterilerine göre daha çok ayrılır:** %41,9'a karşı %19,0 (p < 0,001).
- **En riskli bileşim:** Aydan aya sözleşmeli, fiber optik kullanan ve ilk yılındaki 916 müşterinin %70,2'si ayrılmıştır.
- **Cinsiyetin etkili olduğuna dair kanıt yoktur** (p = 0,470).

### Müşteri segmentleri

| Segment | Müşteri | Ort. süre (ay) | Ort. ücret ($) | Kayıp oranı | Öneri |
|---|---:|---:|---:|---:|---|
| Yeni - Yüksek Ücretli | 2.373 | 15,1 | 77,6 | %47,4 | En riskli grup: ilk aylarda yakın iletişim ve yıllık sözleşmeye geçiş indirimi. |
| Yeni - Düşük Ücretli | 1.521 | 10,2 | 29,6 | %24,2 | Hoş geldin süreci ve ihtiyaca uygun ek hizmetlerle bağlılığı artırma. |
| Sadık - Yüksek Ücretli | 2.158 | 56,9 | 90,6 | %15,4 | En değerli grup: sadakat ödülleri ve sözleşme yenileme hatırlatmaları. |
| Sadık - Düşük Ücretli | 991 | 54,5 | 31,8 | %4,4 | Zaten bağlı grup: düşük maliyetli iletişim yeterli, gereksiz kampanyadan kaçınma. |

Segmentler K-Means ile oluşturuldu (k = 4, silhouette = 0,404). Hiyerarşik kümelemeyle uyumu orta düzeydedir (düzeltilmiş Rand indeksi 0,471); yani segmentler kesin sınırlı gruplar değil, pazarlama için kullanışlı bir bölümlemedir.

## Ekran görüntüleri

### Web arayüzü

| Genel bakış | Kayıp tahmini |
|---|---|
| ![Genel bakış sayfası](assets/app_1_genel_bakis.png) | ![Kayıp tahmini sayfası](assets/app_2_tahmin.png) |
| **Segmentler** | **Model başarımı** |
| ![Segmentler sayfası](assets/app_3_segmentler.png) | ![Model başarımı sayfası](assets/app_4_model.png) |

### Analiz grafikleri

![Gruplara göre kayıp oranları](assets/01_kayip_oranlari.png)

![Süre ve ücret dağılımları](assets/02_dagilimlar.png)

![Tahmini en çok etkileyen özellikler](assets/08_ozellik_onemi.png)

![Segmentlerin PCA görünümü](assets/11_pca_segmentler.png)

Tüm grafikler ve yorumları [notebooks/analiz.ipynb](notebooks/analiz.ipynb) dosyasındadır.

## PySpark ile ölçeklendirme

7 bin satır için pandas ve scikit-learn yeterlidir. Veri tek bilgisayarın belleğine sığmadığında aynı süreç PySpark ile birden fazla makineye dağıtılabilir:

| Bu projede | PySpark karşılığı |
|---|---|
| `pandas.read_csv` | `spark.read.csv` veya `spark.read.parquet` |
| `DataFrame.groupby` | `DataFrame.groupBy` |
| `ColumnTransformer` | `StringIndexer` + `OneHotEncoder` + `VectorAssembler` |
| `RandomizedSearchCV` | `CrossValidator` |

[pyspark_demo.py](pyspark_demo.py) bu geçişi açıklamalarla gösterir. Çalıştırmak için Java 17+ ve `pip install pyspark` gerekir; ikisi de yoksa script bilgi verip kapanır. Geliştirme bilgisayarında Java bulunmadığından Spark bölümü **çalıştırılarak denenmemiştir**; örnek niteliğindedir.

## Sınırlılıklar

- Veri tek bir zaman kesitidir; müşterilerin zaman içindeki davranışını göstermez.
- Bulgular ilişki gösterir, neden-sonuç kanıtlamaz. Önerilerin etkisi A/B testiyle ölçülmelidir.
- Karar eşiği F1'e göre seçilmiştir; gerçek kampanya maliyetleriyle yeniden ayarlanmalıdır.
