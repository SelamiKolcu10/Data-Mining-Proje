"""Veri bütünleştirme: tabloları birleştirme."""
import pandas as pd


def merge_players_clubs(players: pd.DataFrame, clubs: pd.DataFrame) -> pd.DataFrame:
    """players tablosunu clubs tablosuyla birleştirir (left join).

    Anahtar: players.current_club_id == clubs.club_id
    Kulüp sütunlarına 'club_' öneki eklenir (isim çakışmasını önlemek için).
    'club_matched' sütunu kulübü tabloda bulunan oyuncuları işaretler.
    Hiçbir değer temizlenmez ya da değiştirilmez (ham birleştirme).
    """
    assert clubs["club_id"].is_unique, "clubs.club_id benzersiz olmalı"

    renamed = {c: (c if c.startswith("club_") else f"club_{c}") for c in clubs.columns}
    clubs_pref = clubs.rename(columns=renamed).rename(columns={"club_id": "current_club_id"})

    merged = players.merge(
        clubs_pref,
        on="current_club_id",
        how="left",
        validate="many_to_one",
        indicator="club_matched",
    )
    merged["club_matched"] = (merged["club_matched"] == "both").astype(int)
    assert len(merged) == len(players), "Left join satır sayısını değiştirmemeli"
    return merged
