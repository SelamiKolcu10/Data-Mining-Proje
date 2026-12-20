"""Elle (numpy ile) yazılmış istatistik formülleri.

Amaç: Hoca "bunu kodda nasıl hesapladın?" dediğinde formülün açıkça görülebilmesi.
Her fonksiyon notebook'ta pandas/scipy sonucuyla karşılaştırılır.

Not: Tüm fonksiyonlar NaN içermeyen girdi bekler. NaN'lı sütunlar için önce
`clean(x)` kullanılır.
"""
import numpy as np
import pandas as pd


def clean(x):
    """Diziyi float numpy dizisine çevirir ve NaN değerleri atar."""
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


# --- Merkezi eğilim ---------------------------------------------------------
def mean(x):
    """Aritmetik ortalama: toplam / n."""
    x = np.asarray(x, dtype=float)
    return x.sum() / len(x)


def weighted_mean(x, w):
    """Ağırlıklı ortalama: Σ(w_i * x_i) / Σ(w_i)."""
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    return (w * x).sum() / w.sum()


def trimmed_mean(x, prop=0.1):
    """Kırpılmış ortalama: sıralı dizinin iki ucundan `prop` oranında değer atılır."""
    x = np.sort(np.asarray(x, dtype=float))
    k = int(np.floor(prop * len(x)))          # her uçtan atılacak gözlem sayısı
    return x[k: len(x) - k].sum() / (len(x) - 2 * k)


def median(x):
    """Medyan: sıralı dizinin ortadaki değeri (çift sayıda ise ortadaki ikisinin ortalaması)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    mid = n // 2
    return x[mid] if n % 2 == 1 else (x[mid - 1] + x[mid]) / 2


def mode(x):
    """Mod: en sık görülen değer (eşitlikte en küçüğü)."""
    values, counts = np.unique(np.asarray(x), return_counts=True)
    return values[np.argmax(counts)]


# --- Yayılım ----------------------------------------------------------------
def variance(x, ddof=1):
    """Varyans: Σ(x_i - ortalama)² / (n - ddof). ddof=1 örneklem varyansı."""
    x = np.asarray(x, dtype=float)
    return ((x - mean(x)) ** 2).sum() / (len(x) - ddof)


def std(x, ddof=1):
    """Standart sapma: varyansın karekökü."""
    return np.sqrt(variance(x, ddof))


def mean_abs_dev(x):
    """Ortalama mutlak sapma (ortalamadan): Σ|x_i - ortalama| / n."""
    x = np.asarray(x, dtype=float)
    return np.abs(x - mean(x)).sum() / len(x)


def quantile(x, p):
    """Çeyreklik/yüzdelik: sıralı dizide doğrusal enterpolasyon (numpy varsayılanı)."""
    x = np.sort(np.asarray(x, dtype=float))
    h = (len(x) - 1) * p                      # kesirli konum
    lo = int(np.floor(h))
    hi = min(lo + 1, len(x) - 1)
    return x[lo] + (h - lo) * (x[hi] - x[lo])


def iqr(x):
    """Çeyrekler açıklığı: Q3 - Q1."""
    return quantile(x, 0.75) - quantile(x, 0.25)


def five_number_summary(x):
    """Beş sayı özeti: min, Q1, medyan, Q3, max."""
    return {
        "min": float(np.min(x)),
        "Q1": quantile(x, 0.25),
        "median": quantile(x, 0.50),
        "Q3": quantile(x, 0.75),
        "max": float(np.max(x)),
    }


# --- Dağılım şekli ----------------------------------------------------------
def skewness(x):
    """Çarpıklık (Fisher-Pearson, g1): m3 / m2^1.5. >0 sağa çarpık."""
    x = np.asarray(x, dtype=float)
    d = x - mean(x)
    m2 = (d ** 2).mean()
    m3 = (d ** 3).mean()
    return m3 / m2 ** 1.5


def excess_kurtosis(x):
    """Fazla basıklık (g2): m4 / m2² - 3. Normal dağılımda 0."""
    x = np.asarray(x, dtype=float)
    d = x - mean(x)
    m2 = (d ** 2).mean()
    m4 = (d ** 4).mean()
    return m4 / m2 ** 2 - 3


# --- İki değişken arası ilişki ----------------------------------------------
def covariance(x, y, ddof=1):
    """Kovaryans: Σ(x_i - x̄)(y_i - ȳ) / (n - ddof)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return ((x - mean(x)) * (y - mean(y))).sum() / (len(x) - ddof)


def correlation(x, y):
    """Pearson korelasyonu: cov(x, y) / (std(x) * std(y))."""
    return covariance(x, y) / (std(x) * std(y))


def _pairwise(df: pd.DataFrame, func) -> pd.DataFrame:
    """Her sütun çifti için, iki sütunun da dolu olduğu satırlarla func hesaplar."""
    cols = list(df.columns)
    out = np.zeros((len(cols), len(cols)))
    for i, a in enumerate(cols):
        for j, b in enumerate(cols):
            ok = df[a].notna() & df[b].notna()          # çiftin ikisi de dolu olan satırlar
            out[i, j] = func(df.loc[ok, a].values, df.loc[ok, b].values)
    return pd.DataFrame(out, index=cols, columns=cols)


def cov_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Kovaryans matrisi (çiftler için eksiksiz satırlar kullanılır, pandas ile aynı)."""
    return _pairwise(df, covariance)


def corr_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson korelasyon matrisi (çiftler için eksiksiz satırlar kullanılır)."""
    return _pairwise(df, correlation)


# --- Kategorik ilişki -------------------------------------------------------
def chi_square(table):
    """Ki-kare istatistiği: Σ (gözlenen - beklenen)² / beklenen.

    table: gözlenen sıklıkları içeren çapraz tablo (satır × sütun).
    Beklenen = satır toplamı * sütun toplamı / genel toplam.
    Dönüş: (ki-kare, serbestlik derecesi)
    """
    obs = np.asarray(table, dtype=float)
    expected = obs.sum(axis=1, keepdims=True) * obs.sum(axis=0, keepdims=True) / obs.sum()
    chi2 = ((obs - expected) ** 2 / expected).sum()
    dof = (obs.shape[0] - 1) * (obs.shape[1] - 1)
    return chi2, dof


def cramers_v(table):
    """Cramér's V: sqrt(ki-kare / (n * min(satır-1, sütun-1))). 0 = ilişki yok, 1 = tam ilişki."""
    obs = np.asarray(table, dtype=float)
    chi2, _ = chi_square(obs)
    n = obs.sum()
    k = min(obs.shape) - 1
    return np.sqrt(chi2 / (n * k))
