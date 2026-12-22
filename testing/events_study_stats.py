"""
Moduł Ekonometrycznej Analizy Zdarzeń (Econometric Event Study — Campbell, Lo & MacKinlay, 1997):
Czysta implementacja NumPy/math (bez ciężkich zależności zewnętrznych), obejmująca:
1. Estymację modelu normalnej stopy zwrotu w oknie estymacyjnym (L1 dni przed zdarzeniem):
   - Model Rynkowy OLS: R_{i,t} = alpha + beta * R_{m,t} + eps_t (benchmark: BTC lub S&P 500),
   - Model Stałej Średniej (Constant-Mean Return Model) jako fallback lub dla samego benchmarku.
2. Pełną diagnostykę założeń PRZED interpretacją parametrycznego testu t-Studenta:
   - Warunki OLS (Gauss-Markov): średnia reszt ~ 0, test autokorelacji Durbina-Watsona (DW),
     autokorelacja lag-1 (rho_1), test liniowości Ramsey RESET (y_hat^2), istotność beta i R^2,
   - Heteroskedastyczność reszt OLS: test Breuscha-Pagana (LM, chi2_1) oraz test White'a (chi2_2),
     wraz z odpornymi błędami standardowymi HC3 (MacKinnon-White),
   - Normalność rozkładu (dla reszt OLS oraz próby CAR): test Shapiro-Francia (W') i Jarque-Bera (chi2_2),
   - Skośność (Skewness G1) i Kurtoza nadwyżkowa (Excess Kurtosis G2 — grube ogony krypto),
   - Obserwacje odstające (Outliers): reguła IQR Tukeya (1.5*IQR), |Z| > 3.0 oraz wpływowe obserwacje
     OLS wg dystansu Cooka (D_i > 4/n), wraz z analizą wrażliwości po wykluczeniu outlierów.
3. Wnioskowanie statystyczne dla średnich AAR i skumulowanych CAAR:
   - Parametryczny test t-Studenta (t, df, p-value dwustronne, 95% przedział ufności CI),
   - Test t-Studenta wrażliwości (po wykluczeniu obserwacji odstających IQR),
   - Test standaryzowany BMP (Boehmer, Musumeci & Poulsen, 1991) odporny na heteroskedastyczność zdarzeniową,
   - Nieparametryczny test znaków rangowych Wilcoxona (zalecany automatycznie przy odrzuceniu normalności).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np
import pandas as pd

from testing.events_study import EventMarker


# ==============================================================================
# 1. DOKŁADNE FUNKCJE ROZKŁADÓW STATYSTYCZNYCH (PURE PYTHON / MATH)
# ==============================================================================
def _betacf(a: float, b: float, x: float) -> float:
    """Ułamek łańcuchowy Lentza dla zregularyzowanej funkcji beta niekompletnej I_x(a, b)."""
    max_iter = 200
    eps = 3e-12
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Zregularyzowana funkcja beta niekompletna I_x(a, b) w [0, 1] z dokładnością ~1e-10."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return max(0.0, min(1.0, bt * _betacf(a, b, x) / a))
    return max(0.0, min(1.0, 1.0 - bt * _betacf(b, a, 1.0 - x) / b))


def student_t_two_sided_pvalue(t_stat: float, df: int) -> float:
    """Dokładne dwustronne p-value rozkładu t-Studenta o df stopniach swobody."""
    if df <= 0 or not math.isfinite(t_stat):
        return 1.0
    if abs(t_stat) < 1e-15:
        return 1.0
    x = df / (df + t_stat * t_stat)
    return float(max(0.0, min(1.0, regularized_incomplete_beta(x, 0.5 * df, 0.5))))


def student_t_critical(alpha_two_sided: float, df: int) -> float:
    """Wartość krytyczna t_{alpha/2, df} metodą bisekcji (dokładność ~1e-6)."""
    if df <= 0:
        return 1.96
    lo, hi = 0.0, 100.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if student_t_two_sided_pvalue(mid, df) > alpha_two_sided:
            lo = mid
        else:
            hi = mid
    return round(0.5 * (lo + hi), 5)


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def normal_ppf(p: float) -> float:
    """Odwrotna dystrybuanta rozkładu normalnego N(0, 1) (przybliżenie Acklama, błąd < 1.15e-9)."""
    p = max(1e-12, min(1.0 - 1e-12, float(p)))
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
         1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
         6.680131188771972e01, -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def chi2_sf(x: float, df: int) -> float:
    """Prawostronne p-value rozkładu chi-kwadrat dla df=1 i df=2 (wzory zamknięte) oraz ogólne."""
    if x <= 0.0 or not math.isfinite(x):
        return 1.0
    if df == 1:
        return float(max(0.0, min(1.0, math.erfc(math.sqrt(x / 2.0)))))
    if df == 2:
        return float(max(0.0, min(1.0, math.exp(-x / 2.0))))
    # Przybliżenie Wilsona-Hilferty'ego dla df >= 3
    z = ((x / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return float(max(0.0, min(1.0, 1.0 - normal_cdf(z))))


# ==============================================================================
# 2. TESTY DIAGNOSTYCZNE (NORMALNOŚĆ, SKOŚNOŚĆ, OLS, HETEROSKEDASTYCZNOŚĆ, OUTLIERY)
# ==============================================================================
def sample_skewness_kurtosis(arr: np.ndarray) -> tuple[float, float]:
    """Nieobciążone estymatory Fishera-Pearsona: (skośność G1, kurtoza nadwyżkowa G2)."""
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0, 0.0
    mean = float(np.mean(x))
    diff = x - mean
    m2 = float(np.mean(diff ** 2))
    if m2 <= 1e-18:
        return 0.0, 0.0
    m3 = float(np.mean(diff ** 3))
    m4 = float(np.mean(diff ** 4))
    g1_raw = m3 / (m2 ** 1.5)
    skew_g1 = (math.sqrt(n * (n - 1)) / (n - 2)) * g1_raw if n >= 3 else g1_raw
    if n >= 4:
        kurt_raw = (m4 / (m2 ** 2)) - 3.0
        kurt_g2 = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * kurt_raw + 6.0)
    else:
        kurt_g2 = (m4 / (m2 ** 2)) - 3.0
    return round(float(skew_g1), 4), round(float(kurt_g2), 4)


def jarque_bera_test(arr: np.ndarray) -> tuple[float, float]:
    """Test normalności Jarque-Bery (JB ~ chi2_2). Zwraca (statystyka_JB, p_value)."""
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 4:
        return 0.0, 1.0
    mean = float(np.mean(x))
    diff = x - mean
    m2 = float(np.mean(diff ** 2))
    if m2 <= 1e-18:
        return 0.0, 1.0
    s = float(np.mean(diff ** 3)) / (m2 ** 1.5)
    k = float(np.mean(diff ** 4)) / (m2 ** 2) - 3.0
    jb = (n / 6.0) * (s * s + (k * k) / 4.0)
    return round(float(jb), 4), round(chi2_sf(jb, df=2), 5)


def shapiro_francia_test(arr: np.ndarray) -> tuple[float, float]:
    """
    Test normalności Shapiro-Francia (W', Royston 1993) — odpowiednik Shapiro-Wilka
    działający stabilnie od n >= 5 do dużych prób bez tablic wag. Zwraca (W', p_value).
    """
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 5:
        return 1.0, 1.0
    xs = np.sort(x)
    if float(np.std(xs)) <= 1e-15:
        return 1.0, 1.0
    # Kwantyle normalne Bloma
    m = np.array([normal_ppf((i - 0.375) / (n + 0.25)) for i in range(1, n + 1)], dtype=float)
    num = float(np.dot(m, xs - np.mean(xs))) ** 2
    den = float(np.dot(m, m)) * float(np.sum((xs - np.mean(xs)) ** 2))
    w = max(0.0, min(1.0, num / max(den, 1e-18)))
    if w >= 1.0 - 1e-12:
        return 1.0, 1.0
    # Transformacja Roystona (1993) dla W'
    u = math.log(n)
    v = math.log(u) - u
    mu = -1.2725 + 1.0521 * v
    sigma = 1.0308 - 0.26758 * (math.log(u) + 2.0 / u)
    z = (math.log(max(1e-12, 1.0 - w)) - mu) / max(1e-6, sigma)
    pval = 1.0 - normal_cdf(z)
    return round(float(w), 4), round(float(max(0.0, min(1.0, pval))), 5)


def detect_outliers_iqr_z(arr: np.ndarray, z_thresh: float = 3.0) -> dict[str, Any]:
    """Wykrywa obserwacje odstające metodą IQR Tukeya (1.5*IQR) oraz |Z| > z_thresh."""
    x = np.asarray(arr, dtype=float)
    n = len(x)
    if n < 4:
        return {"iqr_indices": [], "z_indices": [], "q1": 0.0, "q3": 0.0, "iqr": 0.0, "lower_fence": 0.0, "upper_fence": 0.0}
    q1, q3 = float(np.percentile(x, 25)), float(np.percentile(x, 75))
    iqr = q3 - q1
    lo = q1 - 1.5 * iqr
    hi = q3 + 1.5 * iqr
    iqr_idx = [int(i) for i in range(n) if (x[i] < lo or x[i] > hi)]
    sd = float(np.std(x, ddof=1))
    mn = float(np.mean(x))
    z_idx = [int(i) for i in range(n) if sd > 1e-12 and abs((x[i] - mn) / sd) > z_thresh]
    return {
        "iqr_indices": iqr_idx,
        "z_indices": z_idx,
        "q1": round(q1, 4),
        "q3": round(q3, 4),
        "iqr": round(iqr, 4),
        "lower_fence": round(lo, 4),
        "upper_fence": round(hi, 4),
    }


def wilcoxon_signed_rank_test(arr: np.ndarray) -> tuple[float, float]:
    """
    Nieparametryczny dwustronny test znaków rangowych Wilcoxona (H0: mediana = 0).
    Dla n <= 12 oblicza dokładne p-value kombinatorycznie (2^n kombinacji znaków),
    dla n > 12 stosuje aproksymację normalną z poprawką na ciągłość i remisy.
    Zwraca (statystyka_W, p_value).
    """
    x = np.asarray(arr, dtype=float)
    x = x[np.isfinite(x)]
    nz = x[np.abs(x) > 1e-12]
    n = len(nz)
    if n == 0:
        return 0.0, 1.0

    abs_x = np.abs(nz)
    order = np.argsort(abs_x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    tie_corr = 0.0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_x[order[j + 1]] - abs_x[order[i]]) <= 1e-12:
            j += 1
        avg_r = 0.5 * (i + 1 + j + 1)
        for k in range(i, j + 1):
            ranks[order[k]] = avg_r
        t_cnt = j - i + 1
        if t_cnt > 1:
            tie_corr += t_cnt * (t_cnt * t_cnt - 1)
        i = j + 1

    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    w_stat = min(w_plus, w_minus)

    if n <= 12 and tie_corr == 0.0:
        # Dokładny rozkład permutacyjny dla małej próby (<= 4096 kombinacji)
        total = 1 << n
        extreme = 0
        for mask in range(total):
            s = 0.0
            for bit in range(n):
                if (mask >> bit) & 1:
                    s += ranks[bit]
            if min(s, n * (n + 1) / 2.0 - s) <= w_stat + 1e-9:
                extreme += 1
        return round(w_stat, 3), round(float(min(1.0, extreme / total)), 5)

    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 1e-12:
        return round(w_stat, 3), 1.0
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    pval = 2.0 * (1.0 - normal_cdf(max(0.0, z)))
    return round(w_stat, 3), round(float(max(0.0, min(1.0, pval))), 5)


def run_ols_with_diagnostics(y: np.ndarray, x: np.ndarray) -> dict[str, Any]:
    """
    Estymuje model rynkowy OLS: y_t = alpha + beta * x_t + eps_t
    oraz wylicza pełną diagnostykę Gauss-Markova:
    - parametry alpha, beta, R^2, SE klasyczne i odporne HC3 (MacKinnon-White),
    - Durbin-Watson (autokorelacja), autokorelacja lag-1 (rho_1),
    - Breusch-Pagan (LM, chi2_1) i White (W, chi2_2) na heteroskedastyczność,
    - Ramsey RESET (test liniowości na y_hat^2),
    - Jarque-Bera i Shapiro-Francia na normalność reszt, skośność i kurtozę,
    - dystans Cooka (obserwacje wpływowe D_i > 4/n) i outliery IQR / |Z|>3.
    """
    y_v = np.asarray(y, dtype=float)
    x_v = np.asarray(x, dtype=float)
    mask = np.isfinite(y_v) & np.isfinite(x_v)
    y_v, x_v = y_v[mask], x_v[mask]
    n = len(y_v)
    if n < 8 or float(np.var(x_v)) <= 1e-14:
        return {"valid": False, "n": n}

    X = np.column_stack([np.ones(n), x_v])
    xtx = X.T @ X
    try:
        xtx_inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return {"valid": False, "n": n}

    coef = xtx_inv @ (X.T @ y_v)
    alpha, beta = float(coef[0]), float(coef[1])
    fitted = X @ coef
    resid = y_v - fitted

    sse = float(np.sum(resid ** 2))
    sst = float(np.sum((y_v - np.mean(y_v)) ** 2))
    r2 = max(0.0, 1.0 - sse / sst) if sst > 1e-18 else 0.0
    df = max(1, n - 2)
    mse = sse / df
    sigma = math.sqrt(max(mse, 1e-18))

    cov_ols = mse * xtx_inv
    se_alpha = math.sqrt(max(float(cov_ols[0, 0]), 1e-18))
    se_beta = math.sqrt(max(float(cov_ols[1, 1]), 1e-18))
    t_beta = beta / se_beta
    p_beta = student_t_two_sided_pvalue(t_beta, df)

    # Leverage h_ii, odporne błędy HC3 (White / MacKinnon-White) oraz dystans Cooka
    h_diag = np.einsum("ij,jk,ik->i", X, xtx_inv, X)
    one_minus_h = np.maximum(1e-6, 1.0 - h_diag)
    hc3_weights = (resid ** 2) / (one_minus_h ** 2)
    cov_hc3 = xtx_inv @ (X.T @ (X * hc3_weights[:, None])) @ xtx_inv
    se_beta_hc3 = math.sqrt(max(float(cov_hc3[1, 1]), 1e-18))
    t_beta_hc3 = beta / se_beta_hc3
    p_beta_hc3 = student_t_two_sided_pvalue(t_beta_hc3, df)

    cooks_d = (resid ** 2 / max(2.0 * mse, 1e-18)) * (h_diag / (one_minus_h ** 2))
    cook_thresh = 4.0 / n
    cook_influential = [int(i) for i in range(n) if float(cooks_d[i]) > cook_thresh]

    # Durbin-Watson + autokorelacja lag-1
    dw = float(np.sum(np.diff(resid) ** 2) / max(sse, 1e-18)) if n >= 3 else 2.0
    if n >= 4 and float(np.std(resid[:-1])) > 1e-14 and float(np.std(resid[1:])) > 1e-14:
        rho1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    else:
        rho1 = 0.0

    # Test Breuscha-Pagana: regresja resid^2 na [1, x]
    e2 = resid ** 2
    e2_sst = float(np.sum((e2 - np.mean(e2)) ** 2))
    bp_lm, bp_p = 0.0, 1.0
    if e2_sst > 1e-20:
        b_bp = xtx_inv @ (X.T @ e2)
        e2_hat_bp = X @ b_bp
        r2_bp = max(0.0, min(1.0, 1.0 - float(np.sum((e2 - e2_hat_bp) ** 2)) / e2_sst))
        bp_lm = n * r2_bp
        bp_p = chi2_sf(bp_lm, df=1)

    # Test White'a: regresja resid^2 na [1, x, x^2]
    white_stat, white_p = 0.0, 1.0
    if e2_sst > 1e-20 and n >= 10:
        Xw = np.column_stack([np.ones(n), x_v, x_v ** 2])
        try:
            b_w, *_ = np.linalg.lstsq(Xw, e2, rcond=None)
            e2_hat_w = Xw @ b_w
            r2_w = max(0.0, min(1.0, 1.0 - float(np.sum((e2 - e2_hat_w) ** 2)) / e2_sst))
            white_stat = n * r2_w
            white_p = chi2_sf(white_stat, df=2)
        except Exception:
            pass

    # Test liniowości Ramsey RESET (dodanie fitted^2 do regresji)
    reset_t, reset_p = 0.0, 1.0
    if n >= 12 and float(np.var(fitted ** 2)) > 1e-18:
        Xr = np.column_stack([np.ones(n), x_v, fitted ** 2])
        try:
            xrx_inv = np.linalg.inv(Xr.T @ Xr)
            br = xrx_inv @ (Xr.T @ y_v)
            res_r = y_v - Xr @ br
            mse_r = float(np.sum(res_r ** 2)) / max(1, n - 3)
            se_f2 = math.sqrt(max(mse_r * float(xrx_inv[2, 2]), 1e-18))
            reset_t = float(br[2]) / se_f2
            reset_p = student_t_two_sided_pvalue(reset_t, n - 3)
        except Exception:
            pass

    skew_e, kurt_e = sample_skewness_kurtosis(resid)
    jb_stat, jb_p = jarque_bera_test(resid)
    sf_w, sf_p = shapiro_francia_test(resid)
    out_info = detect_outliers_iqr_z(resid)

    return {
        "valid": True,
        "n": n,
        "alpha": round(alpha, 6),
        "beta": round(beta, 4),
        "r_squared": round(r2, 4),
        "sigma": round(sigma, 6),
        "se_alpha": round(se_alpha, 6),
        "se_beta": round(se_beta, 4),
        "t_beta": round(t_beta, 3),
        "p_beta": round(p_beta, 5),
        "se_beta_hc3": round(se_beta_hc3, 4),
        "t_beta_hc3": round(t_beta_hc3, 3),
        "p_beta_hc3": round(p_beta_hc3, 5),
        "resid_mean": round(float(np.mean(resid)), 7),
        "durbin_watson": round(dw, 3),
        "autocorr_lag1": round(rho1, 3),
        "bp_lm": round(bp_lm, 3),
        "bp_pvalue": round(bp_p, 5),
        "white_stat": round(white_stat, 3),
        "white_pvalue": round(white_p, 5),
        "reset_t": round(reset_t, 3),
        "reset_pvalue": round(reset_p, 5),
        "skewness": skew_e,
        "excess_kurtosis": kurt_e,
        "jb_stat": jb_stat,
        "jb_pvalue": jb_p,
        "shapiro_w": sf_w,
        "shapiro_pvalue": sf_p,
        "cook_influential_count": len(cook_influential),
        "cook_threshold": round(cook_thresh, 4),
        "iqr_outlier_count": len(out_info["iqr_indices"]),
        "z_outlier_count": len(out_info["z_indices"]),
        "fitted": fitted,
        "residuals": resid,
        "cooks_d": cooks_d,
    }


# ==============================================================================
# 3. WYNIK EKONOMETRYCZNEJ ANALIZY EVENT STUDY (Z TESTEM T-STUDENTA I ZAŁOŻENIAMI)
# ==============================================================================
@dataclass
class AssumptionCheck:
    """Pojedynczy wiersz checklisty założeń przed testem t-Studenta."""
    name: str
    scope: str                   # "Reszty OLS" | "Próba CAR" | "Model OLS"
    statistic: str
    p_value: str
    status: str                  # "SPEŁNIONE" | "OSTROŻNIE" | "NARUSZONE"
    tone: str                    # "good" | "warn" | "bad"
    interpretation: str


@dataclass
class EconometricEventStudyResult:
    """Pełny wynik badania Event Study (MacKinlay, 1997) z testem t-Studenta i weryfikacją założeń."""
    asset_id: str
    symbol: str
    benchmark_name: str
    model_type: str              # "Model Rynkowy (OLS)" | "Model Stałej Średniej"
    event_window: tuple[int, int]
    estimation_window_days: int
    events_count: int
    valid: bool = False
    error_message: str = ""

    # Wyniki dla okna zdarzenia (AAR dzień 0 oraz skumulowane CAAR)
    aar_day0_pct: float = 0.0
    t_aar_day0: float = 0.0
    p_aar_day0: float = 1.0

    caar_pct: float = 0.0
    caar_std_pct: float = 0.0
    caar_median_pct: float = 0.0
    t_student_caar: float = 0.0
    df_student: int = 0
    p_student_caar: float = 1.0
    ci95_low_pct: float = 0.0
    ci95_high_pct: float = 0.0

    # Wrażliwość po wykluczeniu outlierów IQR
    caar_no_outliers_pct: float = 0.0
    t_no_outliers: float = 0.0
    p_no_outliers: float = 1.0
    n_outliers_car: int = 0

    # Testy odporne i nieparametryczne
    bmp_t_stat: float = 0.0
    bmp_p_value: float = 1.0
    wilcoxon_w: float = 0.0
    wilcoxon_p_value: float = 1.0

    # Statystyki kształtu próby CAR
    car_skewness: float = 0.0
    car_excess_kurtosis: float = 0.0
    car_jb_stat: float = 0.0
    car_jb_pvalue: float = 1.0
    car_shapiro_w: float = 1.0
    car_shapiro_pvalue: float = 1.0

    # Diagnostyka OLS na oknie estymacji (cały okres / uśredniona)
    ols_diagnostics: dict[str, Any] = field(default_factory=dict)

    # Checklista założeń i rekomendacja metodologiczna
    assumptions: list[AssumptionCheck] = field(default_factory=list)
    assumptions_passed: int = 0
    assumptions_total: int = 0
    t_test_fully_valid: bool = False
    recommended_test: str = "Test t-Studenta"
    verdict_summary: str = ""

    # Dane do wykresów i tabel
    event_table: list[dict[str, Any]] = field(default_factory=list)
    day_profile: list[dict[str, Any]] = field(default_factory=list)


def run_econometric_event_study(
    price_df: pd.DataFrame,
    markers: list[EventMarker],
    asset_id: str,
    symbol: str,
    benchmark_df: pd.DataFrame | None = None,
    benchmark_name: str = "BTC",
    event_window: tuple[int, int] = (-1, 1),
    estimation_days: int = 45,
    min_estimation_days: int = 15,
    alpha_sig: float = 0.05,
) -> EconometricEventStudyResult:
    """
    Przeprowadza pełne badanie Event Study:
    1. Estymuje Model Rynkowy OLS (lub Constant-Mean) na oknie estymacyjnym przed zdarzeniami,
    2. Weryfikuje założenia OLS (Gauss-Markov, DW, RESET), heteroskedastyczność (BP/White + HC3),
       normalność (Shapiro-Francia + Jarque-Bera), skośność/kurtozę oraz outliery (IQR, |Z|>3, Cook),
    3. Wylicza AR(t) i CAR([t1, t2]) dla każdego zdarzenia,
    4. Wykonuje test t-Studenta, test wrażliwości bez outlierów, test BMP (odporny na heteroskedastyczność)
       oraz nieparametryczny test Wilcoxona.
    """
    t1, t2 = int(event_window[0]), int(event_window[1])
    if t2 < t1:
        t1, t2 = t2, t1
    win_len = t2 - t1 + 1

    base_res = EconometricEventStudyResult(
        asset_id=asset_id,
        symbol=symbol,
        benchmark_name=benchmark_name,
        model_type="Model Stałej Średniej",
        event_window=(t1, t2),
        estimation_window_days=estimation_days,
        events_count=0,
    )

    if price_df is None or len(price_df) < 20:
        base_res.error_message = "Zbyt krótki szereg cenowy (wymagane min. 20 dni notowań)."
        return base_res

    df = price_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df = df.sort_values("timestamp").drop_duplicates(subset=["date_str"], keep="last").reset_index(drop=True)
    df["ret"] = df["price"].astype(float).pct_change()

    # Wyrównanie benchmarku rynkowego (jeśli inny niż badane aktywo)
    use_market_model = False
    if benchmark_df is not None and not benchmark_df.empty and benchmark_name != "Stała średnia":
        bdf = benchmark_df.copy()
        bdf["timestamp"] = pd.to_datetime(bdf["timestamp"], utc=True, format="mixed")
        bdf["date_str"] = bdf["timestamp"].dt.strftime("%Y-%m-%d")
        bdf = bdf.sort_values("timestamp").drop_duplicates(subset=["date_str"], keep="last")
        b_idx = pd.to_datetime(bdf["date_str"], utc=True)
        t_idx = pd.to_datetime(df["date_str"], utc=True)
        b_ser = pd.Series(bdf["price"].astype(float).values, index=b_idx).sort_index()
        b_aligned = b_ser.reindex(b_ser.index.union(t_idx)).sort_index().ffill().reindex(t_idx).bfill()
        b_ret = b_aligned.pct_change().values
        # Sprawdź, czy to nie jest identyczny szereg (np. BTC vs BTC)
        valid_pair = np.isfinite(df["ret"].values) & np.isfinite(b_ret)
        if int(np.sum(valid_pair)) >= 20:
            corr_val = float(np.corrcoef(df["ret"].values[valid_pair], b_ret[valid_pair])[0, 1]) if float(np.std(b_ret[valid_pair])) > 1e-12 else 0.0
            if corr_val < 0.999 and float(np.std(b_ret[valid_pair])) > 1e-10:
                df["mkt_ret"] = b_ret
                use_market_model = True

    base_res.model_type = f"Model Rynkowy OLS (vs {benchmark_name})" if use_market_model else "Model Stałej Średniej (Constant-Mean)"

    # Globalna diagnostyka OLS na pełnym szeregu stóp zwrotu (przejrzyste sprawdzenie założeń modelu rynkowego)
    ols_diag: dict[str, Any] = {"valid": False}
    if use_market_model:
        ols_diag = run_ols_with_diagnostics(df["ret"].iloc[1:].values, df["mkt_ret"].iloc[1:].values)
    else:
        r_valid = df["ret"].dropna().values
        sk_r, ku_r = sample_skewness_kurtosis(r_valid)
        jb_r, jbp_r = jarque_bera_test(r_valid)
        sf_r, sfp_r = shapiro_francia_test(r_valid)
        out_r = detect_outliers_iqr_z(r_valid)
        dw_r = float(np.sum(np.diff(r_valid - np.mean(r_valid)) ** 2) / max(float(np.sum((r_valid - np.mean(r_valid)) ** 2)), 1e-18)) if len(r_valid) >= 4 else 2.0
        ols_diag = {
            "valid": True,
            "constant_mean_only": True,
            "n": len(r_valid),
            "alpha": round(float(np.mean(r_valid)), 6),
            "beta": 0.0,
            "r_squared": 0.0,
            "sigma": round(float(np.std(r_valid, ddof=1)), 6),
            "resid_mean": 0.0,
            "durbin_watson": round(dw_r, 3),
            "autocorr_lag1": round(float(np.corrcoef(r_valid[:-1], r_valid[1:])[0, 1]), 3) if len(r_valid) >= 5 else 0.0,
            "bp_lm": 0.0,
            "bp_pvalue": 1.0,
            "white_stat": 0.0,
            "white_pvalue": 1.0,
            "reset_t": 0.0,
            "reset_pvalue": 1.0,
            "skewness": sk_r,
            "excess_kurtosis": ku_r,
            "jb_stat": jb_r,
            "jb_pvalue": jbp_r,
            "shapiro_w": sf_r,
            "shapiro_pvalue": sfp_r,
            "cook_influential_count": 0,
            "cook_threshold": 0.0,
            "iqr_outlier_count": len(out_r["iqr_indices"]),
            "z_outlier_count": len(out_r["z_indices"]),
            "fitted": np.full(len(r_valid), float(np.mean(r_valid))),
            "residuals": r_valid - float(np.mean(r_valid)),
            "cooks_d": np.zeros(len(r_valid)),
        }
    base_res.ols_diagnostics = ols_diag

    # Deduplikacja zdarzeń po dacie (1 najistotniejsze zdarzenie na dzień, aby uniknąć klastrowania tej samej sesji)
    date_to_idx = {str(df.loc[i, "date_str"]): i for i in range(len(df))}
    unique_events_by_date: dict[str, EventMarker] = {}
    for m in markers:
        d_s = m.timestamp.strftime("%Y-%m-%d")
        if d_s not in date_to_idx:
            continue
        prev = unique_events_by_date.get(d_s)
        if prev is None or abs(m.gpr_adjusted_score) + abs(m.daily_move_pct) * 0.1 > abs(prev.gpr_adjusted_score) + abs(prev.daily_move_pct) * 0.1:
            unique_events_by_date[d_s] = m

    # Wyliczenie AR(tau) oraz CAR([t1, t2]) i SCAR (BMP) dla każdego zdarzenia
    event_rows: list[dict[str, Any]] = []
    ar_matrix: list[list[float]] = []  # wiersze = zdarzenia, kolumny = tau w [t1..t2]

    for d_s, m in sorted(unique_events_by_date.items()):
        idx = date_to_idx[d_s]
        if idx + t1 < 2 or idx + t2 >= len(df):
            continue

        # Okno estymacyjne ściśle PRZED oknem zdarzenia (zero wycieku danych po zdarzeniu!)
        est_end = idx + t1 - 1
        est_start = max(1, est_end - estimation_days + 1)
        est_slice = df.iloc[est_start : est_end + 1].dropna(subset=["ret"])
        strict_min_pre = min(12, max(8, min_estimation_days))
        if len(est_slice) < strict_min_pre:
            continue

        ev_slice = df.iloc[idx + t1 : idx + t2 + 1]
        if len(ev_slice) != win_len or ev_slice["ret"].isna().any():
            continue

        l1 = len(est_slice)
        if use_market_model and "mkt_ret" in est_slice.columns and not est_slice["mkt_ret"].isna().any():
            xm = est_slice["mkt_ret"].values.astype(float)
            yi = est_slice["ret"].values.astype(float)
            var_m = float(np.var(xm, ddof=1))
            if var_m > 1e-14:
                beta_e = float(np.cov(yi, xm, ddof=1)[0, 1] / var_m)
                alpha_e = float(np.mean(yi) - beta_e * np.mean(xm))
                eps_e = yi - (alpha_e + beta_e * xm)
                sigma_e = math.sqrt(max(float(np.sum(eps_e ** 2)) / max(1, l1 - 2), 1e-12))
                xm_ev = ev_slice["mkt_ret"].values.astype(float)
                expected_ev = alpha_e + beta_e * xm_ev
                ar_ev = ev_slice["ret"].values.astype(float) - expected_ev
                # Dokładna wariancja prognozy wielodniowego CAR (Campbell, Lo & MacKinlay 1997, równ. 4.4.14;
                # Mikkelson & Partch 1988): Var(CAR_i) = sigma_e^2 * [L2 + L2^2/L1 + (sum(Rm_ev - Rm_bar))^2 / SSx]
                ssx = max(float(np.sum((xm - np.mean(xm)) ** 2)), 1e-12)
                c_factor = 1.0 + (win_len / l1) + (win_len * ((float(np.mean(xm_ev)) - float(np.mean(xm))) ** 2)) / ssx
            else:
                alpha_e, beta_e = float(np.mean(yi)), 0.0
                sigma_e = max(float(np.std(yi, ddof=1)), 1e-6)
                ar_ev = ev_slice["ret"].values.astype(float) - alpha_e
                c_factor = 1.0 + (win_len / l1)
        else:
            yi = est_slice["ret"].values.astype(float)
            alpha_e, beta_e = float(np.mean(yi)), 0.0
            sigma_e = max(float(np.std(yi, ddof=1)), 1e-6)
            ar_ev = ev_slice["ret"].values.astype(float) - alpha_e
            c_factor = 1.0 + (win_len / l1)

        car_val = float(np.sum(ar_ev))
        day0_pos = -t1 if (t1 <= 0 <= t2) else 0
        ar_day0 = float(ar_ev[day0_pos])
        se_car_i = sigma_e * math.sqrt(win_len * c_factor)
        scar_i = car_val / max(se_car_i, 1e-9)

        ar_matrix.append([float(v) * 100.0 for v in ar_ev])
        event_rows.append(
            {
                "date": d_s,
                "title": m.title[:95],
                "source": m.source,
                "reason_tag": m.reason_tag,
                "sentiment": round(float(m.gpr_adjusted_score), 3),
                "alpha_pct": round(alpha_e * 100.0, 3),
                "beta": round(beta_e, 3),
                "ar_day0_pct": round(ar_day0 * 100.0, 2),
                "car_pct": round(car_val * 100.0, 2),
                "scar": round(scar_i, 3),
                "is_outlier": False,
            }
        )

    n_ev = len(event_rows)
    base_res.events_count = n_ev
    if n_ev < 3:
        base_res.error_message = (
            f"Zbyt mało niezależnych zdarzeń w wybranym oknie ({n_ev}; wymagane min. 3 do testu t-Studenta). "
            "Zwiększ zakres dni lub wybierz szerszy filtr zdarzeń."
        )
        return base_res

    cars = np.array([r["car_pct"] for r in event_rows], dtype=float)
    ars0 = np.array([r["ar_day0_pct"] for r in event_rows], dtype=float)
    scars = np.array([r["scar"] for r in event_rows], dtype=float)

    # Detekcja obserwacji odstających wśród CAR
    car_out = detect_outliers_iqr_z(cars)
    out_set = set(car_out["iqr_indices"]) | set(car_out["z_indices"])
    for idx_r in out_set:
        event_rows[idx_r]["is_outlier"] = True

    # 1. Test t-Studenta dla AR(0) oraz CAAR([t1, t2])
    df_t = n_ev - 1
    aar0 = float(np.mean(ars0))
    sd_ar0 = float(np.std(ars0, ddof=1))
    t_ar0 = aar0 / (sd_ar0 / math.sqrt(n_ev)) if sd_ar0 > 1e-12 else 0.0
    p_ar0 = student_t_two_sided_pvalue(t_ar0, df_t)

    caar = float(np.mean(cars))
    sd_car = float(np.std(cars, ddof=1))
    se_caar = sd_car / math.sqrt(n_ev) if n_ev > 0 else 0.0
    t_caar = caar / se_caar if se_caar > 1e-12 else 0.0
    p_caar = student_t_two_sided_pvalue(t_caar, df_t)
    t_crit = student_t_critical(alpha_sig, df_t)
    ci_lo = caar - t_crit * se_caar
    ci_hi = caar + t_crit * se_caar

    # 2. Wrażliwość bez outlierów IQR
    clean_cars = np.array([cars[i] for i in range(n_ev) if i not in out_set], dtype=float)
    if len(clean_cars) >= 3:
        caar_no = float(np.mean(clean_cars))
        sd_no = float(np.std(clean_cars, ddof=1))
        t_no = caar_no / (sd_no / math.sqrt(len(clean_cars))) if sd_no > 1e-12 else 0.0
        p_no = student_t_two_sided_pvalue(t_no, len(clean_cars) - 1)
    else:
        caar_no, t_no, p_no = caar, t_caar, p_caar

    # 3. Test standaryzowany BMP (Boehmer, Musumeci & Poulsen, 1991)
    mean_scar = float(np.mean(scars))
    sd_scar = float(np.std(scars, ddof=1))
    t_bmp = mean_scar / (sd_scar / math.sqrt(n_ev)) if sd_scar > 1e-12 else 0.0
    p_bmp = student_t_two_sided_pvalue(t_bmp, df_t)

    # 4. Nieparametryczny test Wilcoxona
    w_stat, p_wilc = wilcoxon_signed_rank_test(cars)

    # 5. Kształt rozkładu próby CAR (normalność, skośność, kurtoza)
    car_skew, car_kurt = sample_skewness_kurtosis(cars)
    car_jb, car_jbp = jarque_bera_test(cars)
    car_sf, car_sfp = shapiro_francia_test(cars)

    # 6. Profil dzienny AAR(tau) i CAAR(tau) wokół zdarzenia
    ar_mat = np.array(ar_matrix, dtype=float)  # shape (n_ev, win_len)
    day_profile: list[dict[str, Any]] = []
    running_caar = 0.0
    for col_i, tau in enumerate(range(t1, t2 + 1)):
        col_vals = ar_mat[:, col_i]
        m_tau = float(np.mean(col_vals))
        se_tau = float(np.std(col_vals, ddof=1)) / math.sqrt(n_ev) if n_ev >= 2 else 0.0
        running_caar += m_tau
        # Kumulacja dla każdego zdarzenia do dnia tau -> dokładny błąd standardowy CAAR(tau)
        cum_ev = np.sum(ar_mat[:, : col_i + 1], axis=1)
        se_cum = float(np.std(cum_ev, ddof=1)) / math.sqrt(n_ev) if n_ev >= 2 else 0.0
        day_profile.append(
            {
                "tau": tau,
                "label": f"t{tau:+d}" if tau != 0 else "t=0 (Zdarzenie)",
                "aar_pct": round(m_tau, 3),
                "aar_ci95_pct": round(t_crit * se_tau, 3),
                "caar_pct": round(running_caar, 3),
                "caar_ci95_pct": round(t_crit * se_cum, 3),
            }
        )

    # 7. Checklista weryfikacji założeń PRZED interpretacją testu t-Studenta
    checks: list[AssumptionCheck] = []

    # Założenie A: Normalność rozkładu CAR (wymagana dla klasycznego t-Studenta, szczególnie przy małym N)
    norm_p_ref = min(car_sfp, car_jbp) if n_ev >= 5 else car_jbp
    if n_ev < 5:
        norm_ok = False
        checks.append(
            AssumptionCheck(
                name="Normalność rozkładu CAR",
                scope="Próba CAR",
                statistic=f"N={n_ev}, JB={car_jb:.2f}",
                p_value=f"p={car_jbp:.3f}",
                status="OSTROŻNIE",
                tone="warn",
                interpretation="Mała próba zdarzeń (N < 5) — formalne testy normalności mają niską moc; weryfikuj wynik testem Wilcoxona.",
            )
        )
    elif norm_p_ref >= alpha_sig:
        norm_ok = True
        checks.append(
            AssumptionCheck(
                name="Normalność rozkładu CAR",
                scope="Próba CAR",
                statistic=f"W'={car_sf:.3f} | JB={car_jb:.2f}",
                p_value=f"p_SF={car_sfp:.3f}, p_JB={car_jbp:.3f}",
                status="SPEŁNIONE",
                tone="good",
                interpretation="Brak podstaw do odrzucenia normalności (p ≥ 0.05) — rozkład CAR spełnia założenie testu t-Studenta.",
            )
        )
    else:
        norm_ok = False
        checks.append(
            AssumptionCheck(
                name="Normalność rozkładu CAR",
                scope="Próba CAR",
                statistic=f"W'={car_sf:.3f} | JB={car_jb:.2f}",
                p_value=f"p_SF={car_sfp:.4f}, p_JB={car_jbp:.4f}",
                status="NARUSZONE",
                tone="bad",
                interpretation="Odrzucono normalność rozkładu CAR (p < 0.05) — preferuj nieparametryczny test Wilcoxona obok t-Studenta.",
            )
        )

    # Założenie B: Skośność i kurtoza (asymetria i grube ogony)
    skew_ok = abs(car_skew) <= 1.0 and abs(car_kurt) <= 3.0
    skew_warn = abs(car_skew) <= 2.0 and abs(car_kurt) <= 6.0
    checks.append(
        AssumptionCheck(
            name="Skośność i kurtoza (CAR)",
            scope="Próba CAR",
            statistic=f"Skośność={car_skew:+.2f} | Kurtoza={car_kurt:+.2f}",
            p_value="norma: |S|≤1, |K|≤3",
            status="SPEŁNIONE" if skew_ok else ("OSTROŻNIE" if skew_warn else "NARUSZONE"),
            tone="good" if skew_ok else ("warn" if skew_warn else "bad"),
            interpretation=(
                "Rozkład umiarkowanie symetryczny bez skrajnych grubych ogonów."
                if skew_ok
                else f"Wyraźna asymetria ({'prawostronna' if car_skew > 0 else 'lewostronna'}) lub leptokurtoza (grube ogony typowe dla kryptowalut)."
            ),
        )
    )

    # Założenie C: Warunki OLS (Gauss-Markov: DW autokorelacja, średnia reszt, Ramsey RESET liniowość)
    dw_val = float(ols_diag.get("durbin_watson", 2.0))
    reset_p = float(ols_diag.get("reset_pvalue", 1.0))
    dw_ok = 1.50 <= dw_val <= 2.50
    reset_ok = (not use_market_model) or (reset_p >= alpha_sig)
    ols_ok = dw_ok and reset_ok
    if use_market_model:
        ols_stat = f"DW={dw_val:.2f} | R²={ols_diag.get('r_squared', 0.0):.2f} | β={ols_diag.get('beta', 0.0):.2f}"
        ols_pv = f"p(β)={ols_diag.get('p_beta', 1.0):.4f}, RESET p={reset_p:.3f}"
    else:
        ols_stat = f"DW={dw_val:.2f} | ρ₁={ols_diag.get('autocorr_lag1', 0.0):+.2f}"
        ols_pv = "Constant-Mean"
    checks.append(
        AssumptionCheck(
            name="Warunki OLS (autokorelacja i liniowość)",
            scope="Model OLS",
            statistic=ols_stat,
            p_value=ols_pv,
            status="SPEŁNIONE" if ols_ok else ("OSTROŻNIE" if dw_ok or reset_ok else "NARUSZONE"),
            tone="good" if ols_ok else ("warn" if dw_ok or reset_ok else "bad"),
            interpretation=(
                "Brak istotnej autokorelacji reszt (DW ∈ [1.5, 2.5]) i poprawna postać liniowa modelu."
                if ols_ok
                else (
                    "Wykryto autokorelację reszt (DW poza [1.5, 2.5]) — błędy standardowe OLS mogą być zaniżone."
                    if not dw_ok
                    else "Test Ramsey RESET (p < 0.05) sugeruje nieliniowość zależności między aktywem a benchmarkiem."
                )
            ),
        )
    )

    # Założenie D: Heteroskedastyczność (Breusch-Pagan & White)
    bp_p = float(ols_diag.get("bp_pvalue", 1.0))
    wh_p = float(ols_diag.get("white_pvalue", 1.0))
    het_ok = (bp_p >= alpha_sig) and (wh_p >= alpha_sig)
    if use_market_model:
        checks.append(
            AssumptionCheck(
                name="Homoskedastyczność (Breusch-Pagan / White)",
                scope="Reszty OLS",
                statistic=f"BP={ols_diag.get('bp_lm', 0.0):.2f} | White={ols_diag.get('white_stat', 0.0):.2f}",
                p_value=f"p_BP={bp_p:.4f}, p_W={wh_p:.4f}",
                status="SPEŁNIONE" if het_ok else "NARUSZONE",
                tone="good" if het_ok else "bad",
                interpretation=(
                    "Brak istotnej heteroskedastyczności reszt (stała wariancja błędu)."
                    if het_ok
                    else f"Wykryto heteroskedastyczność (p < 0.05) — zastosuj odporne błędy HC3 (SE_HC3(β)={ols_diag.get('se_beta_hc3', 0.0):.3f}) i test standaryzowany BMP."
                ),
            )
        )
    else:
        checks.append(
            AssumptionCheck(
                name="Jednorodność wariancji (BMP)",
                scope="Model / CAR",
                statistic=f"σ_CAR={sd_car:.2f}% | t_BMP={t_bmp:+.2f}",
                p_value=f"p_BMP={p_bmp:.4f}",
                status="OSTROŻNIE",
                tone="warn",
                interpretation="Dla modelu stałej średniej testy BP/White wymagają regresora rynkowego; weryfikuj zmienność zdarzeniową testem BMP.",
            )
        )

    # Założenie E: Obserwacje odstające (IQR Tukeya, |Z|>3, dystans Cooka)
    n_out_car = len(out_set)
    cook_cnt = int(ols_diag.get("cook_influential_count", 0))
    out_ok = (n_out_car == 0) and (cook_cnt <= max(2, int(0.05 * int(ols_diag.get("n", 30)))))
    checks.append(
        AssumptionCheck(
            name="Obserwacje odstające (IQR, |Z|>3, Cook)",
            scope="Próba CAR + OLS",
            statistic=f"Outliery CAR: {n_out_car}/{n_ev} | Cook OLS: {cook_cnt}",
            p_value=f"CAAR bez outl.: {caar_no:+.2f}% (p={p_no:.3f})",
            status="SPEŁNIONE" if out_ok else ("OSTROŻNIE" if n_out_car <= 2 else "NARUSZONE"),
            tone="good" if out_ok else ("warn" if n_out_car <= 2 else "bad"),
            interpretation=(
                "Brak skrajnych obserwacji odstających zaburzających średnią CAAR."
                if out_ok
                else f"Wykryto {n_out_car} obserwacji odstających wśród CAR — porównaj wynik testu t-Studenta z próbą oczyszczoną (bez outlierów: {caar_no:+.2f}%, p={p_no:.3f})."
            ),
        )
    )

    passed_cnt = sum(1 for c in checks if c.status == "SPEŁNIONE")
    t_fully_valid = norm_ok and het_ok and (n_out_car == 0) and ols_ok

    if not norm_ok or n_out_car >= 2:
        rec_test = "Test nieparametryczny Wilcoxona + BMP"
        rec_p = p_wilc
    elif not het_ok:
        rec_test = "Test standaryzowany BMP (odporny na heteroskedastyczność)"
        rec_p = p_bmp
    else:
        rec_test = "Parametryczny test t-Studenta"
        rec_p = p_caar

    sig_txt = "ISTOTNA STATYSTYCZNIE (p < 0.05)" if rec_p < alpha_sig else "nieistotna statystycznie (p ≥ 0.05)"
    verdict_summary = (
        f"Dla {symbol} (N={n_ev} zdarzeń, okno [{t1:+d}, {t2:+d}]) średnia skumulowana stopa zwrotu "
        f"CAAR wynosi {caar:+.2f}% (mediana {float(np.median(cars)):+.2f}%). "
        f"Klasyczny test t-Studenta daje t={t_caar:+.2f} (p={p_caar:.4f}), test BMP: t={t_bmp:+.2f} (p={p_bmp:.4f}), "
        f"a test Wilcoxona: p={p_wilc:.4f}. "
        f"Ze względu na wynik diagnostyki założeń ({passed_cnt}/{len(checks)} spełnionych) jako główny test "
        f"zalecany jest: {rec_test} — reakcja rynku jest {sig_txt}."
    )

    base_res.valid = True
    base_res.aar_day0_pct = round(aar0, 3)
    base_res.t_aar_day0 = round(t_ar0, 3)
    base_res.p_aar_day0 = round(p_ar0, 5)
    base_res.caar_pct = round(caar, 3)
    base_res.caar_std_pct = round(sd_car, 3)
    base_res.caar_median_pct = round(float(np.median(cars)), 3)
    base_res.t_student_caar = round(t_caar, 3)
    base_res.df_student = df_t
    base_res.p_student_caar = round(p_caar, 5)
    base_res.ci95_low_pct = round(ci_lo, 3)
    base_res.ci95_high_pct = round(ci_hi, 3)
    base_res.caar_no_outliers_pct = round(caar_no, 3)
    base_res.t_no_outliers = round(t_no, 3)
    base_res.p_no_outliers = round(p_no, 5)
    base_res.n_outliers_car = n_out_car
    base_res.bmp_t_stat = round(t_bmp, 3)
    base_res.bmp_p_value = round(p_bmp, 5)
    base_res.wilcoxon_w = w_stat
    base_res.wilcoxon_p_value = p_wilc
    base_res.car_skewness = car_skew
    base_res.car_excess_kurtosis = car_kurt
    base_res.car_jb_stat = car_jb
    base_res.car_jb_pvalue = car_jbp
    base_res.car_shapiro_w = car_sf
    base_res.car_shapiro_pvalue = car_sfp
    base_res.assumptions = checks
    base_res.assumptions_passed = passed_cnt
    base_res.assumptions_total = len(checks)
    base_res.t_test_fully_valid = t_fully_valid
    base_res.recommended_test = rec_test
    base_res.verdict_summary = verdict_summary
    base_res.event_table = event_rows
    base_res.day_profile = day_profile
    return base_res
