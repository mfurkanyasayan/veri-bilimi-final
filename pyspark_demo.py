"""Projenin büyük veriye taşınmış hâli: PySpark ile churn tahmini (örnek script).

Neden PySpark?
--------------
Bu projedeki 7 bin satır pandas ve scikit-learn için çok küçüktür. Milyonlarca
abonenin günlük kayıtlarıyla çalışıldığında veri tek bilgisayarın belleğine
sığmaz. Spark veriyi parçalara (partition) böler ve işi birden fazla makineye
dağıtır. Aşağıdaki adımlar src/ modüllerinin Spark karşılığıdır:

    pandas.read_csv            ->  spark.read.csv
    DataFrame.groupby          ->  DataFrame.groupBy (dağıtık çalışır)
    ColumnTransformer          ->  StringIndexer + OneHotEncoder + VectorAssembler
    scikit-learn Pipeline      ->  pyspark.ml.Pipeline
    RandomizedSearchCV         ->  CrossValidator

Çalıştırmak için (projenin geri kalanı için GEREKLİ DEĞİLDİR)
-------------------------------------------------------------
    1. Java 17 veya üzerini kurun (ör. https://adoptium.net)
    2. pip install pyspark
    3. python pyspark_demo.py

Java veya PySpark yoksa script bilgi mesajı verip hatasız biçimde kapanır.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

VERI_YOLU = Path(__file__).resolve().parent / "data" / "telco_churn.csv"
TOHUM = 42

SAYISAL = ["tenure", "MonthlyCharges", "TotalCharges", "HizmetSayisi"]
EK_HIZMETLER = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
KATEGORIK = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", *EK_HIZMETLER,
    "Contract", "PaperlessBilling", "PaymentMethod",
]


def ortam_hazir_mi() -> bool:
    """PySpark paketinin ve çalışan bir Java kurulumunun varlığını denetler."""
    try:
        import pyspark  # noqa: F401
    except ImportError:
        print("Bilgi: PySpark kurulu değil. Denemek için: pip install pyspark")
        return False
    # macOS'ta Java kurulu olmasa da /usr/bin/java bulunur; bu yüzden gerçekten çalıştırılır
    java = shutil.which("java")
    if java is None or subprocess.run([java, "-version"], capture_output=True).returncode != 0:
        print("Bilgi: Çalışan bir Java bulunamadı. Java 17+ için: https://adoptium.net")
        return False
    return True


def veriyi_oku(spark):
    """CSV'yi dağıtık DataFrame olarak okur ve src/preprocessing.py kurallarını uygular.

    Gerçek büyük veri ortamında yerel CSV yerine sütun tabanlı ve sıkıştırılmış
    Parquet kullanılır: ``spark.read.parquet("s3a://kova/telco/")``
    """
    from pyspark.sql import functions as F

    df = spark.read.csv(str(VERI_YOLU), header=True, inferSchema=False)

    # Spark tembel (lazy) çalışır: bu dönüşümler yalnızca plan oluşturur,
    # hesaplama count() veya show() gibi bir eylem çağrılınca başlar.
    df = (
        df.withColumn("tenure", F.col("tenure").cast("int"))
        .withColumn("MonthlyCharges", F.col("MonthlyCharges").cast("double"))
        # Yeni müşterilerde boşluk olan TotalCharges değeri 0 kabul edilir
        .withColumn(
            "TotalCharges",
            F.when(F.trim("TotalCharges") == "", F.lit(0.0)).otherwise(
                F.expr("try_cast(TotalCharges AS double)")
            ),
        )
        .withColumn("label", (F.col("Churn") == "Yes").cast("double"))
    )
    for sutun in [*EK_HIZMETLER, "MultipleLines"]:
        df = df.withColumn(
            sutun, F.when(F.col(sutun).startswith("No"), "No").otherwise(F.col(sutun))
        )
    toplam = sum((F.col(s) == "Yes").cast("int") for s in EK_HIZMETLER)
    return df.withColumn("HizmetSayisi", toplam)


def hat_olustur():
    """scikit-learn ColumnTransformer'ın Spark ML karşılığını kurar."""
    from pyspark.ml import Pipeline
    from pyspark.ml.classification import LogisticRegression
    from pyspark.ml.feature import (
        OneHotEncoder,
        StandardScaler,
        StringIndexer,
        VectorAssembler,
    )

    indeksler = [f"{s}_idx" for s in KATEGORIK]
    kuklalar = [f"{s}_ohe" for s in KATEGORIK]
    lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)
    hat = Pipeline(
        stages=[
            StringIndexer(inputCols=KATEGORIK, outputCols=indeksler, handleInvalid="keep"),
            OneHotEncoder(inputCols=indeksler, outputCols=kuklalar),
            VectorAssembler(inputCols=SAYISAL, outputCol="sayisal_ham"),
            StandardScaler(inputCol="sayisal_ham", outputCol="sayisal", withMean=True),
            VectorAssembler(inputCols=["sayisal", *kuklalar], outputCol="features"),
            lr,
        ]
    )
    return hat, lr


def main() -> int:
    """Spark oturumunu açar; özetleme, eğitim ve değerlendirme adımlarını yürütür."""
    if not ortam_hazir_mi():
        print("Bu dosya örnek amaçlıdır; projenin diğer bölümleri Spark olmadan çalışır.")
        return 0
    if not VERI_YOLU.exists():
        print("Veri bulunamadı. Önce 'python -m src.preprocessing' çalıştırın.")
        return 1

    from pyspark.ml.evaluation import BinaryClassificationEvaluator
    from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as F

    # local[*]: yereldeki tüm çekirdekler. Gerçek kümede bu satır verilmez;
    # adres spark-submit ile belirtilir (YARN, Kubernetes, Databricks, EMR...).
    spark = (
        SparkSession.builder.appName("TelcoChurnPySpark")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    try:
        # cache(): tekrar tekrar kullanılacak veriyi küme belleğinde tutar
        df = veriyi_oku(spark).cache()
        print(f"Satır sayısı: {df.count()}, bölüm sayısı: {df.rdd.getNumPartitions()}")

        df.groupBy("Contract").agg(
            F.count("*").alias("musteri"),
            F.round(100 * F.avg("label"), 1).alias("kayip_orani"),
            F.round(F.avg("MonthlyCharges"), 2).alias("ort_aylik_ucret"),
        ).orderBy(F.desc("kayip_orani")).show()

        # Ön işleme hattı yalnızca eğitim verisine fit edilir (sızıntı önlemi)
        egitim, test = df.randomSplit([0.8, 0.2], seed=TOHUM)
        hat, lr = hat_olustur()
        izgara = (
            ParamGridBuilder()
            .addGrid(lr.regParam, [0.001, 0.01, 0.1])
            .addGrid(lr.elasticNetParam, [0.0, 0.5])
            .build()
        )
        olcut = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        # parallelism: kümedeki kaynağa göre aynı anda eğitilecek model sayısı
        cv = CrossValidator(
            estimator=hat, estimatorParamMaps=izgara, evaluator=olcut,
            numFolds=3, parallelism=2, seed=TOHUM,
        )
        model = cv.fit(egitim)
        print(f"Çapraz doğrulama ROC-AUC: {max(model.avgMetrics):.4f}")
        print(f"Test ROC-AUC: {olcut.evaluate(model.transform(test)):.4f}")
        # Üretimde model ortak depolamaya yazılır:
        # model.bestModel.write().overwrite().save("s3a://kova/modeller/churn")
    except Exception as hata:  # Spark hataları Java tarafından çok farklı türlerde gelir
        print(f"Spark işlemi başarısız oldu: {hata}", file=sys.stderr)
        return 1
    finally:
        spark.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
