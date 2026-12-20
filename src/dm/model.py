"""Multiple Linear Regression (OLS) – elle (kapalı form) ve scikit-learn sürümü."""
import time

import numpy as np
from sklearn.linear_model import LinearRegression

from . import metrics


def add_intercept(X):
    """X matrisinin soluna 1'lerden oluşan sütun ekler (kesim terimi β0 için)."""
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X])


def ols_fit_normal_equation(X, y):
    """OLS kapalı form çözümü (normal denklemler): β = (XᵀX)⁻¹ Xᵀ y

    Sayısal kararlılık için tersini almak yerine (XᵀX) β = Xᵀy doğrusal sistemi çözülür.
    """
    A = add_intercept(X)
    return np.linalg.solve(A.T @ A, A.T @ np.asarray(y, float))


def ols_predict(X, beta):
    """Tahmin: ŷ = X β"""
    return add_intercept(X) @ beta


def fit_sklearn(X, y):
    """scikit-learn LinearRegression ile eğitir; (model, eğitim süresi sn) döndürür."""
    model = LinearRegression()
    t0 = time.perf_counter()
    model.fit(X, y)
    return model, time.perf_counter() - t0


def evaluate(y_true, y_pred):
    """Euro ölçeğinde MAE, MSE, RMSE, R²."""
    return metrics.report(y_true, y_pred)
