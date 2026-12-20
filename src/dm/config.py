"""Proje genelindeki sabit ayarlar.

Tüm notebook'lar aynı ayarları buradan okur; böylece Deney I ve Deney II
aynı tohum (seed), aynı hedef ve aynı referans tarihle çalışır.
"""
from pathlib import Path

import pandas as pd

# --- Yollar -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "interim"
DATA_SPLITS = ROOT / "data" / "splits"
DATA_PROCESSED = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
TABLE_DIR = ROOT / "results" / "tables"
METRIC_DIR = ROOT / "results" / "metrics"

# --- Deney ayarları ---------------------------------------------------------
SEED = 42                 # Her yerde aynı rastgelelik tohumu
TEST_SIZE = 0.20          # %80 eğitim / %20 test
TARGET = "market_value_in_eur"   # Tahmin edilecek değişken (euro)

# Yaş ve sözleşme süresi gibi türetilen özellikler "bugün"e göre değil,
# veri anlık görüntüsünün tarihine göre hesaplanır (tekrar üretilebilirlik).
# Bu tarih player_valuations.date sütunundaki en son tarihtir.
REF_DATE = pd.Timestamp("2026-06-12")


def ensure_dirs() -> None:
    """Çıktı klasörleri yoksa oluşturur."""
    for d in (DATA_INTERIM, DATA_SPLITS, DATA_PROCESSED, FIG_DIR, TABLE_DIR, METRIC_DIR):
        d.mkdir(parents=True, exist_ok=True)
