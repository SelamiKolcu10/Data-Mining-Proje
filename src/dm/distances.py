"""Elle yazılmış uzaklık ve benzerlik ölçüleri (ödev 5.3).

Her ölçü için önce iki vektör için "tek çift" formülü, sonra tüm nesne çiftleri
için matris (numpy yayınlama / broadcasting) sürümü vardır.
Notebook'ta hepsi scipy/sklearn sonuçlarıyla doğrulanır.
"""
import numpy as np
import pandas as pd


# --- Sayısal veri: tek çift formülleri ---------------------------------------
def euclidean(a, b):
    """Öklid: karekök( Σ (a_k - b_k)² )"""
    return np.sqrt(((a - b) ** 2).sum())


def manhattan(a, b):
    """Manhattan: Σ |a_k - b_k|"""
    return np.abs(a - b).sum()


def minkowski(a, b, p):
    """Minkowski: ( Σ |a_k - b_k|^p )^(1/p). p=1 Manhattan, p=2 Öklid."""
    return (np.abs(a - b) ** p).sum() ** (1 / p)


def supremum(a, b):
    """Supremum (Chebyshev): max_k |a_k - b_k|"""
    return np.abs(a - b).max()


# --- Sayısal veri: matris sürümleri -----------------------------------------
def minkowski_matrix(X, p):
    """Tüm satır çiftleri için Minkowski uzaklık matrisi (n × n)."""
    diff = np.abs(X[:, None, :] - X[None, :, :])        # (n, n, d)
    return (diff ** p).sum(axis=2) ** (1 / p)


def euclidean_matrix(X):
    return minkowski_matrix(X, 2)


def manhattan_matrix(X):
    return minkowski_matrix(X, 1)


def supremum_matrix(X):
    return np.abs(X[:, None, :] - X[None, :, :]).max(axis=2)


def cosine_similarity_matrix(X):
    """Kosinüs benzerliği: (a·b) / (‖a‖ ‖b‖)"""
    norms = np.sqrt((X ** 2).sum(axis=1, keepdims=True))
    Xn = X / norms
    return Xn @ Xn.T


def dist_to_similarity(D):
    """Uzaklık matrisini [0,1] benzerliğe çevirir: s = 1 - d / d_max."""
    return 1 - D / D.max()


# --- Kategorik veri ----------------------------------------------------------
def hamming_matrix(C):
    """Hamming uzaklığı: farklı olan öznitelik oranı. C: (n × p) kategorik dizi."""
    C = np.asarray(C, dtype=object)
    return (C[:, None, :] != C[None, :, :]).mean(axis=2)


def simple_matching_matrix(C):
    """Basit eşleştirme benzerliği: eşleşen öznitelik oranı = 1 - Hamming."""
    return 1 - hamming_matrix(C)


# --- İkili (0/1) veri --------------------------------------------------------
def binary_counts(B):
    """İkili veri için çift sayıları: q (ikisi 1), r (a=1,b=0), s (a=0,b=1), t (ikisi 0)."""
    B = np.asarray(B, dtype=float)
    N = 1 - B
    return B @ B.T, B @ N.T, N @ B.T, N @ N.T


def symmetric_binary_distance(B):
    """Simetrik ikili uzaklık: (r + s) / (q + r + s + t)"""
    q, r, s, t = binary_counts(B)
    return (r + s) / (q + r + s + t)


def asymmetric_binary_distance(B):
    """Asimetrik ikili uzaklık: (r + s) / (q + r + s). Ortak 0'lar (t) sayılmaz."""
    q, r, s, t = binary_counts(B)
    denom = q + r + s
    out = np.zeros_like(denom)
    np.divide(r + s, denom, out=out, where=denom > 0)    # iki vektör de tamamen 0 ise uzaklık 0
    return out


def jaccard_similarity(B):
    """Jaccard benzerliği: q / (q + r + s) = 1 - asimetrik ikili uzaklık."""
    return 1 - asymmetric_binary_distance(B)


# --- Sıralı (ordinal) veri -----------------------------------------------------
def ordinal_to_unit(ranks, n_levels):
    """Sıra değerini [0,1] aralığına çevirir: z = (r - 1) / (M - 1). Sonra Manhattan/Öklid uygulanır."""
    return (np.asarray(ranks, dtype=float) - 1) / (n_levels - 1)


# --- Karma tür: Gower --------------------------------------------------------
def gower_matrix(df_num: pd.DataFrame, df_cat: pd.DataFrame, ranges=None):
    """Gower uzaklığı: karışık (sayısal + kategorik) ve eksik değerli veri için.

    Her öznitelik için çift benzerlik/uzaklık hesaplanır:
      sayısal   : |x_i - x_j| / aralık (max - min)
      kategorik : 0 (aynı) veya 1 (farklı)
    Bir öznitelikte iki gözlemden biri eksikse o öznitelik o çift için atlanır
    (ağırlık δ = 0). Sonuç: Σ δ·d / Σ δ  ∈ [0, 1].
    """
    n = len(df_num) if df_num is not None and df_num.shape[1] else len(df_cat)
    num_sum = np.zeros((n, n))
    weight = np.zeros((n, n))

    if df_num is not None and df_num.shape[1]:
        for col in df_num.columns:
            x = df_num[col].to_numpy(dtype=float)
            rng = (np.nanmax(x) - np.nanmin(x)) if ranges is None else ranges[col]
            ok = ~np.isnan(x)
            both = ok[:, None] & ok[None, :]                      # δ_ij
            d = np.abs(np.nan_to_num(x)[:, None] - np.nan_to_num(x)[None, :]) / rng
            num_sum += np.where(both, d, 0.0)
            weight += both

    if df_cat is not None and df_cat.shape[1]:
        for col in df_cat.columns:
            x = df_cat[col].astype(object).to_numpy()
            ok = ~pd.isna(x)
            both = ok[:, None] & ok[None, :]
            d = (x[:, None] != x[None, :]).astype(float)
            num_sum += np.where(both, d, 0.0)
            weight += both

    out = np.full((n, n), np.nan)
    np.divide(num_sum, weight, out=out, where=weight > 0)
    return out
