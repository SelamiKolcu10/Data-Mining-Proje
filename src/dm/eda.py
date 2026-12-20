"""Keşifsel analiz (EDA) için türetilmiş sütunlar.

Bu sütunlar yalnızca analiz/görselleştirme içindir; modelin öğrendiği bir
parametre içermez (yaş sabit referans tarihe göre hesaplanır).
"""
import numpy as np
import pandas as pd

from .config import REF_DATE, TARGET


def add_basic_derived(df: pd.DataFrame, top_comp: int = 8) -> pd.DataFrame:
    """Analiz için temel türetilmiş sütunları ekler (kopya döndürür)."""
    d = df.copy()

    dob = pd.to_datetime(d["date_of_birth"], errors="coerce")
    d["age"] = (REF_DATE - dob).dt.days / 365.25
    d["age_group"] = pd.cut(d["age"], [0, 21, 25, 29, 33, 100],
                            labels=["≤21", "22-25", "26-29", "30-33", "34+"])

    d["position_clean"] = d["position"].replace("Missing", np.nan)

    if TARGET in d.columns and d[TARGET].notna().any():
        d["log_value"] = np.log1p(d[TARGET])
        d["value_quartile"] = pd.qcut(d[TARGET], 4, labels=["Q1 (ucuz)", "Q2", "Q3", "Q4 (pahalı)"])

    comp = d["current_club_domestic_competition_id"]
    top = comp.value_counts().head(top_comp).index
    d["lig_grubu"] = np.where(comp.isin(top), comp, "diğer")
    d.loc[comp.isna(), "lig_grubu"] = np.nan

    # İkili bayraklar (benzerlik analizinde kullanılır)
    d["has_agent"] = d["agent_name"].notna().astype(int)
    d["has_caps"] = d["international_caps"].notna().astype(int)
    d["has_contract"] = d["contract_expiration_date"].notna().astype(int)
    return d
