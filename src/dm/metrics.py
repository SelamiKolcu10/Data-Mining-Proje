"""Regresyon performans ölçütleri (elle yazılmış)."""
import numpy as np


def mae(y, yhat):
    """Ortalama mutlak hata: ortalama |y - ŷ|"""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return np.abs(y - yhat).mean()


def mse(y, yhat):
    """Ortalama kare hata: ortalama (y - ŷ)²"""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return ((y - yhat) ** 2).mean()


def rmse(y, yhat):
    """Kök ortalama kare hata: √MSE (hedefle aynı birimde, euro)"""
    return np.sqrt(mse(y, yhat))


def r2(y, yhat):
    """Belirlilik katsayısı: 1 - SS_res / SS_tot. Ortalamayı tahmin etmek R²=0 verir; negatif olabilir."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_res = ((y - yhat) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return 1 - ss_res / ss_tot


def report(y, yhat):
    """Dört metriği sözlük olarak döndürür."""
    return {"MAE": mae(y, yhat), "MSE": mse(y, yhat), "RMSE": rmse(y, yhat), "R2": r2(y, yhat)}
