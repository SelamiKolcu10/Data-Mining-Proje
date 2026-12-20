"""Veri yükleme ve kaydetme yardımcıları."""
import pandas as pd

from .config import DATA_INTERIM, DATA_RAW, DATA_SPLITS


def load_raw():
    """Orijinal üç tabloyu (değiştirmeden) yükler: players, clubs, valuations."""
    players = pd.read_csv(DATA_RAW / "players.csv")
    clubs = pd.read_csv(DATA_RAW / "clubs.csv")
    valuations = pd.read_csv(DATA_RAW / "player_valuations.csv")
    return players, clubs, valuations


def load_merged():
    """Birleştirilmiş (temizlenmemiş) players+clubs tablosunu yükler."""
    return pd.read_csv(DATA_INTERIM / "players_clubs_raw.csv")


def load_split():
    """Kaydedilmiş eğitim/test oyuncu kimliklerini yükler.

    Deney I ve Deney II aynı kimlikleri kullanır; böylece test gözlemleri aynıdır.
    """
    train_ids = pd.read_csv(DATA_SPLITS / "train_ids.csv")["player_id"]
    test_ids = pd.read_csv(DATA_SPLITS / "test_ids.csv")["player_id"]
    return train_ids, test_ids


def load_train_test():
    """Birleştirilmiş tabloyu eğitim ve test olarak ikiye ayırıp döndürür."""
    df = load_merged()
    train_ids, test_ids = load_split()
    train = df[df["player_id"].isin(train_ids)].copy()
    test = df[df["player_id"].isin(test_ids)].copy()
    return train, test
