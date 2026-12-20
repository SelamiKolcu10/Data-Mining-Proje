# Veri Madenciliği Projesi – Oyuncu Piyasa Değeri Tahmininde Veri Ön İşlemenin Etkisi

Bandırma Onyedi Eylül Üniversitesi · Bilgisayar Mühendisliği · Veri Madenciliği (2026–2027 Güz)

| | |
|---|---|
| **Veri seti** | Transfermarkt Football Data (Kaggle: `davidcariboo/player-scores`) – `players`, `clubs`, `player_valuations` |
| **Problem türü** | Regression |
| **Algoritma** | Multiple Linear Regression (OLS) |
| **Hedef** | `market_value_in_eur` (oyuncunun piyasa değeri, €) |
| **Deneyler** | Deney I: ön işleme öncesi · Deney II: ön işleme sonrası (+ ablation ve ek deneyler) |

## Kurulum

```bash
# 1) Sanal ortam
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2) Kütüphaneler
pip install -r requirements.txt
```

VS Code'da bir `.ipynb` dosyasını açınca sağ üstten **Select Kernel → `.venv`** seçilmelidir.

## Veri

Kaggle'dan indirilen dosyalardan şu üçü `data/raw/` klasörüne konur (değiştirilmez):

```
data/raw/players.csv
data/raw/clubs.csv
data/raw/player_valuations.csv
```

Veri kaynağı: https://www.kaggle.com/datasets/davidcariboo/player-scores
(`appearances.csv` bu projede kullanılmaz.)

## Çalıştırma sırası

Notebook'lar `notebooks/` klasöründe, numara sırasıyla **baştan sona** (Restart & Run All) çalıştırılır.
Her notebook bir öncekinin çıktısını `data/` klasöründen okur.

| # | Notebook | Durum |
|---|---|---|
| 00 | Kurulum, birleştirme, eğitim/test ayrımı | ✅ |
| 01 | Veri tanıma ve istatistiksel analiz | ✅ |
| 02 | Görselleştirme | ✅ |
| 03 | Benzerlik ve uzaklık ölçümleri | ✅ |
| 04 | Veri problemleri denetimi | ✅ |
| 05 | Deney I (baseline) | ✅ |
| 06 | Temizleme ve bütünleştirme | ⏳ |
| 07 | Dönüşüm, normalizasyon, ayrıklaştırma | ⏳ |
| 08 | İndirgeme, özellik seçimi, PCA | ⏳ |
| 09 | Deney II (tam pipeline) | ⏳ |
| 10 | Ablation ve ek deneyler | ⏳ |
| 11 | Karşılaştırma ve sonuç | ⏳ |

## Klasör yapısı

```
data/raw         Orijinal veri (değiştirilmez)
data/interim     Birleştirilmiş ham tablo
data/splits      Eğitim/test oyuncu kimlikleri (iki deney de aynısını kullanır)
data/processed   Ön işlenmiş veri
notebooks/       Ana kod (sınıfta çalıştırılacak)
src/dm/          Yardımcı modüller (config, loader, elle yazılmış istatistik fonksiyonları, ...)
results/         Grafikler, tablolar, metrikler
presentation/    Sunum ve kod parçacıkları
docs/            Plan ve yöntem kararları
```

## Temel kurallar

- Eğitim/test ayrımı **en başta** yapılır (`notebooks/00`), kimlikler `data/splits/` altına kaydedilir.
- Veriden öğrenilen her işlem (doldurma, ölçekleme, eşikler, özellik seçimi, PCA) **yalnızca eğitim verisine** fit edilir (veri sızıntısı yok).
- Tüm hata metrikleri **euro ölçeğinde** hesaplanır (log dönüşümü kullanılsa bile).
- Tekrar üretilebilirlik: `SEED = 42`, referans tarih sabit (`src/dm/config.py`).
