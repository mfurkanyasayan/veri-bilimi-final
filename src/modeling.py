"""Model karşılaştırma, hiperparametre ayarı, eşik seçimi ve değerlendirme.

Veri sızıntısına karşı kurallar
-------------------------------
* Ön işleme her modelin Pipeline'ı içindedir; çapraz doğrulamanın her katında
  yalnızca o katın eğitim parçasına fit edilir.
* En iyi model, hiperparametreler ve karar eşiği yalnızca EĞİTİM verisiyle
  seçilir. Test seti bu kararların hiçbirinde kullanılmaz.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from src.preprocessing import (
    MODEL_KLASORU,
    RASTGELE_TOHUM,
    SUTUN_ETIKETLERI,
    VeriHatasi,
    egitim_test_ayir,
    on_isleyici_olustur,
    veriyi_hazirla,
)

MODEL_DOSYASI = MODEL_KLASORU / "churn_modeli.joblib"
ON_ISLEYICI_DOSYASI = MODEL_KLASORU / "on_isleyici.joblib"
METRIK_DOSYASI = MODEL_KLASORU / "metrikler.json"

# Bilgisayar kullanılabilir kalsın diye iki çekirdek boşta bırakılır
IS_PARCACIGI = max(1, (os.cpu_count() or 2) - 2)

# Çapraz doğrulamada hesaplanan metrikler ve Türkçe adları
METRIKLER = {
    "roc_auc": "ROC-AUC",
    "f1": "F1",
    "precision": "Precision",
    "recall": "Recall",
    "accuracy": "Accuracy",
}


def opsiyonel_modeller() -> tuple[dict, dict]:
    """XGBoost ve LightGBM'i yüklemeyi dener.

    macOS'ta OpenMP (libomp) yoksa bu kütüphaneler içe aktarılırken hata verir.
    Bu durumda proje durmaz; scikit-learn modelleriyle devam eder.

    Döndürür: ``(yüklenen modeller, yüklenemeyenlerin nedeni)``
    """
    modeller, sorunlar = {}, {}
    try:
        from xgboost import XGBClassifier

        modeller["XGBoost"] = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            random_state=RASTGELE_TOHUM, n_jobs=1,
        )
    except Exception as hata:  # ImportError dışında XGBoostError da gelebilir
        sorunlar["XGBoost"] = _yukleme_nedeni(hata)
    try:
        from lightgbm import LGBMClassifier

        modeller["LightGBM"] = LGBMClassifier(
            n_estimators=200, num_leaves=15, learning_rate=0.05,
            random_state=RASTGELE_TOHUM, n_jobs=1, verbose=-1,
        )
    except Exception as hata:  # libomp yoksa OSError gelir
        sorunlar["LightGBM"] = _yukleme_nedeni(hata)
    return modeller, sorunlar


def _yukleme_nedeni(hata: Exception) -> str:
    """Uzun kütüphane hatalarını anlaşılır tek bir cümleye indirger."""
    if "libomp" in str(hata):
        return "OpenMP (libomp) bulunamadı. Çözüm: brew install libomp"
    if isinstance(hata, ModuleNotFoundError):
        return "Paket kurulu değil. Çözüm: pip install -r requirements-opsiyonel.txt"
    return f"{type(hata).__name__}: {str(hata).splitlines()[0]}"


class ChurnModelleyici:
    """Aday modelleri karşılaştırır, en iyisini ayarlar ve diske kaydeder."""

    # Arama uzayları: yalnızca çapraz doğrulamada birinci olan modelinki kullanılır
    ARAMA_UZAYLARI = {
        "Lojistik Regresyon": {
            "model__alpha": np.logspace(-2, 3, 30),  # alpha = 1 / C (düzenlileştirme gücü)
            "model__l1_ratio": [0.0, 0.25, 0.5, 0.75, 1.0],
            "model__class_weight": [None, "balanced"],
        },
        "KNN": {
            "model__n_neighbors": list(range(15, 151, 5)),
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        },
        "Random Forest": {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [6, 8, 10, 12, None],
            "model__min_samples_leaf": [1, 3, 5, 10, 20],
            "model__max_features": ["sqrt", 0.3, 0.5],
            "model__class_weight": [None, "balanced"],
        },
        "Gradient Boosting": {
            "model__n_estimators": [100, 150, 200, 300, 400],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.08, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_leaf": [1, 10, 20, 50],
            "model__subsample": [0.7, 0.85, 1.0],
        },
        "Hist Gradient Boosting": {
            "model__max_iter": [100, 150, 200, 300],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.08],
            "model__max_leaf_nodes": [5, 7, 15, 31],
            "model__min_samples_leaf": [10, 20, 50, 100],
            "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
        },
        "XGBoost": {
            "model__n_estimators": [100, 200, 300, 400],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4, 5],
            "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0],
            "model__min_child_weight": [1, 5, 10],
        },
        "LightGBM": {
            "model__n_estimators": [100, 200, 300, 400],
            "model__learning_rate": [0.02, 0.03, 0.05, 0.1],
            "model__num_leaves": [5, 7, 15, 31],
            "model__min_child_samples": [10, 20, 50, 100],
            "model__reg_lambda": [0.0, 1.0, 10.0],
        },
    }

    def __init__(self, X_egitim, X_test, y_egitim, y_test) -> None:
        self.X_egitim, self.X_test = X_egitim, X_test
        self.y_egitim, self.y_test = y_egitim, y_test
        self.cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RASTGELE_TOHUM)
        self.modeller, self.yuklenemeyenler = self._aday_modeller()
        self.cv_tablosu: pd.DataFrame | None = None
        self.test_tablosu: pd.DataFrame | None = None
        self.egitilmisler: dict[str, Pipeline] = {}
        self.en_iyi_ad: str | None = None
        self.en_iyi_hat: Pipeline | None = None
        self.arama: RandomizedSearchCV | None = None
        self.esik = 0.5
        self.ayar_kullanildi = False

    @staticmethod
    def _aday_modeller() -> tuple[dict[str, Pipeline], dict[str, str]]:
        """Her aday modeli kendi ön işleme hattıyla birlikte paketler."""
        tohum = RASTGELE_TOHUM
        tahminciler = {
            "Lojistik Regresyon": LogisticRegression(
                solver="saga", max_iter=5000, random_state=tohum
            ),
            "KNN": KNeighborsClassifier(n_neighbors=25),
            "Random Forest": RandomForestClassifier(
                n_estimators=300, min_samples_leaf=5, random_state=tohum
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=tohum),
            "Hist Gradient Boosting": HistGradientBoostingClassifier(
                learning_rate=0.05, random_state=tohum
            ),
        }
        ek, sorunlar = opsiyonel_modeller()
        tahminciler.update(ek)
        hatlar = {
            ad: Pipeline([("on_isleme", on_isleyici_olustur()), ("model", t)])
            for ad, t in tahminciler.items()
        }
        return hatlar, sorunlar

    @staticmethod
    def metrik_hesapla(y, olasilik, esik: float = 0.5) -> dict[str, float]:
        """Verilen eşikle sınıflandırma metriklerini hesaplar."""
        tahmin = (np.asarray(olasilik) >= esik).astype(int)
        return {
            "ROC-AUC": float(roc_auc_score(y, olasilik)),
            "F1": float(f1_score(y, tahmin)),
            "Precision": float(precision_score(y, tahmin, zero_division=0)),
            "Recall": float(recall_score(y, tahmin)),
            "Accuracy": float(accuracy_score(y, tahmin)),
        }

    def capraz_dogrula(self) -> pd.DataFrame:
        """Tüm adayları 5 katlı çapraz doğrulamayla (yalnızca eğitim verisi) kıyaslar."""
        satirlar = {}
        for ad, hat in self.modeller.items():
            skor = cross_validate(
                hat, self.X_egitim, self.y_egitim, cv=self.cv,
                scoring=list(METRIKLER), n_jobs=IS_PARCACIGI,
            )
            satir = {etiket: skor[f"test_{m}"].mean() for m, etiket in METRIKLER.items()}
            satir["ROC-AUC std"] = skor["test_roc_auc"].std(ddof=1)
            satirlar[ad] = satir
        self.cv_tablosu = pd.DataFrame(satirlar).T.sort_values("ROC-AUC", ascending=False)
        self.en_iyi_ad = self.cv_tablosu.index[0]
        return self.cv_tablosu

    def testte_degerlendir(self) -> pd.DataFrame:
        """Adayları tüm eğitim verisiyle eğitip test metriklerini raporlar.

        Bu tablo yalnızca raporlama içindir; model seçimi ``capraz_dogrula``
        sonucuna göre yapılır.
        """
        satirlar = {}
        for ad, hat in self.modeller.items():
            egitilmis = clone(hat).fit(self.X_egitim, self.y_egitim)
            self.egitilmisler[ad] = egitilmis
            olasilik = egitilmis.predict_proba(self.X_test)[:, 1]
            satirlar[ad] = self.metrik_hesapla(self.y_test, olasilik)
        self.test_tablosu = pd.DataFrame(satirlar).T.sort_values("ROC-AUC", ascending=False)
        return self.test_tablosu

    def ayarla(self, deneme: int = 40) -> RandomizedSearchCV:
        """Çapraz doğrulama birincisinin hiperparametrelerini rastgele aramayla ayarlar."""
        if self.en_iyi_ad is None:
            raise RuntimeError("Önce capraz_dogrula() çalıştırılmalıdır.")
        self.arama = RandomizedSearchCV(
            self.modeller[self.en_iyi_ad],
            self.ARAMA_UZAYLARI[self.en_iyi_ad],
            n_iter=deneme, scoring="roc_auc", cv=self.cv,
            random_state=RASTGELE_TOHUM, n_jobs=IS_PARCACIGI,
        ).fit(self.X_egitim, self.y_egitim)

        # Arama varsayılan ayarları geçemezse varsayılan model korunur
        varsayilan = self.cv_tablosu.loc[self.en_iyi_ad, "ROC-AUC"]
        self.ayar_kullanildi = bool(self.arama.best_score_ >= varsayilan)
        if self.ayar_kullanildi:
            self.en_iyi_hat = self.arama.best_estimator_
        else:
            self.en_iyi_hat = clone(self.modeller[self.en_iyi_ad]).fit(
                self.X_egitim, self.y_egitim
            )
        return self.arama

    def esik_sec(self) -> float:
        """F1'i en yükselten karar eşiğini eğitim verisinde kat-dışı tahminlerle seçer."""
        if self.en_iyi_hat is None:
            raise RuntimeError("Önce ayarla() çalıştırılmalıdır.")
        kat_disi = cross_val_predict(
            clone(self.en_iyi_hat), self.X_egitim, self.y_egitim,
            cv=self.cv, method="predict_proba", n_jobs=IS_PARCACIGI,
        )[:, 1]
        kesinlik, duyarlilik, esikler = precision_recall_curve(self.y_egitim, kat_disi)
        f1 = 2 * kesinlik * duyarlilik / np.maximum(kesinlik + duyarlilik, 1e-12)
        self.esik = round(float(esikler[np.argmax(f1[:-1])]), 3)
        return self.esik

    def final_olasilik(self) -> np.ndarray:
        """Ayarlanmış modelin test setindeki kayıp olasılıkları."""
        return self.en_iyi_hat.predict_proba(self.X_test)[:, 1]

    def final_sonuclar(self) -> pd.DataFrame:
        """Ayarlanmış modeli varsayılan (0.50) ve seçilmiş eşikle test setinde ölçer."""
        olasilik = self.final_olasilik()
        return pd.DataFrame(
            {
                "Eşik 0.50": self.metrik_hesapla(self.y_test, olasilik, 0.5),
                f"Eşik {self.esik:.3f}": self.metrik_hesapla(self.y_test, olasilik, self.esik),
            }
        ).T

    def karmasiklik_matrisi(self) -> np.ndarray:
        """Seçilmiş eşikle test seti karmaşıklık matrisi (satır: gerçek, sütun: tahmin)."""
        return confusion_matrix(self.y_test, self.final_olasilik() >= self.esik)

    def ozellik_onemi(self, tekrar: int = 10) -> pd.DataFrame:
        """Bir sütun karıştırıldığında test ROC-AUC değerinin ne kadar düştüğünü ölçer."""
        sonuc = permutation_importance(
            self.en_iyi_hat, self.X_test, self.y_test, scoring="roc_auc",
            n_repeats=tekrar, random_state=RASTGELE_TOHUM, n_jobs=IS_PARCACIGI,
        )
        return pd.DataFrame(
            {
                "Özellik": [SUTUN_ETIKETLERI[s] for s in self.X_test.columns],
                "Önem": sonuc.importances_mean,
                "Std": sonuc.importances_std,
            }
        ).sort_values("Önem", ascending=False, ignore_index=True)

    def kaydet(self) -> dict:
        """Modeli, ön işleyiciyi ve metrikleri models/ klasörüne yazar."""
        MODEL_KLASORU.mkdir(parents=True, exist_ok=True)
        tn, fp, fn, tp = (int(x) for x in self.karmasiklik_matrisi().ravel())
        rapor = {
            "egitim_tarihi": date.today().isoformat(),
            "ortam": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
            "satir_sayisi": {"egitim": len(self.X_egitim), "test": len(self.X_test)},
            "en_iyi_model": self.en_iyi_ad,
            # Arama varsayılan ayarları geçemediyse kaydedilen model varsayılan modeldir
            "ayar_kullanildi": self.ayar_kullanildi,
            "en_iyi_parametreler": {
                k.removeprefix("model__"): v.item() if hasattr(v, "item") else v
                for k, v in self.arama.best_params_.items()
            } if self.ayar_kullanildi else "varsayılan ayarlar",
            "ayar_sonrasi_cv_roc_auc": float(self.arama.best_score_),
            "esik": self.esik,
            "capraz_dogrulama": self.cv_tablosu.round(6).to_dict("index"),
            "test": self.test_tablosu.round(6).to_dict("index"),
            "final_test_esik_050": self.final_sonuclar().iloc[0].round(6).to_dict(),
            "final_test": self.final_sonuclar().iloc[1].round(6).to_dict(),
            "karmasiklik_matrisi": {"TN": tn, "FP": fp, "FN": fn, "TP": tp},
            "ozellik_onemi": self.ozellik_onemi().round(6).to_dict("records"),
            "yuklenemeyen_kutuphaneler": self.yuklenemeyenler,
        }
        joblib.dump(
            {"hat": self.en_iyi_hat, "esik": self.esik, "model_adi": self.en_iyi_ad},
            MODEL_DOSYASI, compress=3,
        )
        joblib.dump(self.en_iyi_hat.named_steps["on_isleme"], ON_ISLEYICI_DOSYASI, compress=3)
        METRIK_DOSYASI.write_text(
            json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return rapor


class ChurnTahminci:
    """Kaydedilmiş modeli yükler ve yeni müşteriler için tahmin üretir."""

    def __init__(self, yol=MODEL_DOSYASI) -> None:
        try:
            paket = joblib.load(yol)
        except FileNotFoundError as hata:
            raise FileNotFoundError(
                f"Model bulunamadı: {yol}. Önce 'python -m src' komutunu çalıştırın."
            ) from hata
        self.hat = paket["hat"]
        self.esik = paket["esik"]
        self.model_adi = paket["model_adi"]

    def tahmin_et(self, musteriler: pd.DataFrame) -> pd.DataFrame:
        """Temiz biçimdeki müşteriler için kayıp olasılığı ve karar döndürür."""
        olasilik = self.hat.predict_proba(musteriler)[:, 1]
        return pd.DataFrame(
            {"olasilik": olasilik, "kayip_bekleniyor": olasilik >= self.esik},
            index=musteriler.index,
        )


def main() -> int:
    """Tüm modelleme sürecini çalıştırır ve çıktıları kaydeder."""
    try:
        modelleyici = ChurnModelleyici(*egitim_test_ayir(veriyi_hazirla()))
        for ad, neden in modelleyici.yuklenemeyenler.items():
            print(f"Bilgi: {ad} atlandı. {neden}")
        print("\nÇapraz doğrulama:\n", modelleyici.capraz_dogrula().round(4).to_string())
        print("\nTest seti:\n", modelleyici.testte_degerlendir().round(4).to_string())
        arama = modelleyici.ayarla()
        print(f"\nAyarlanan model: {modelleyici.en_iyi_ad}")
        print(f"En iyi parametreler: {arama.best_params_}")
        print(f"Ayar sonrası CV ROC-AUC: {arama.best_score_:.4f}")
        print(f"Seçilen eşik: {modelleyici.esik_sec()}")
        print(modelleyici.final_sonuclar().round(4).to_string())
        print("Karmaşıklık matrisi:\n", modelleyici.karmasiklik_matrisi())
        rapor = modelleyici.kaydet()
        print(pd.DataFrame(rapor["ozellik_onemi"]).head(8).to_string(index=False))
        # Kaydedilen dosya gerçekten yüklenip tahmin üretebiliyor mu?
        ornek = ChurnTahminci().tahmin_et(modelleyici.X_test.head(3))
        print(f"\nKaydedilen modelden örnek tahmin:\n{ornek}")
    except (VeriHatasi, ValueError, RuntimeError, OSError) as hata:
        print(f"Modelleme hatası: {hata}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
