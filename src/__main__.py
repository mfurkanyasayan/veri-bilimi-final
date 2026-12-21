"""Uçtan uca eğitim: ``python -m src`` komutuyla tüm modülleri sırayla çalıştırır."""

import sys

from src import clustering, modeling, preprocessing, statistics_analysis


def main() -> int:
    """Her adımı sırayla yürütür; bir adım başarısız olursa durur ve 1 döndürür."""
    adimlar = (
        ("1/4 Veri hazırlama", preprocessing.main),
        ("2/4 İstatistiksel testler", statistics_analysis.main),
        ("3/4 Modelleme", modeling.main),
        ("4/4 Segmentasyon", clustering.main),
    )
    for baslik, calistir in adimlar:
        print(f"\n{'=' * 70}\n{baslik}\n{'=' * 70}")
        if calistir() != 0:
            print(f"HATA: '{baslik}' adımı tamamlanamadı, süreç durduruldu.")
            return 1
    print("\nTüm adımlar başarıyla tamamlandı.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
