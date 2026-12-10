"""
Miary efektywności skorygowanej o ryzyko oraz metryki portfelowe (Rozdz. 1.3):
- Wskaźnik Sharpe'a (Sharpe, 1966): S = (Rp - Rf) / sigma_p
- Wskaźnik Sortino (Sortino & van der Meer, 1991): Sortino = (Rp - MAR) / sigma_d
- Stopa zwrotu całkowita i annualizowana (CAGR), Max Drawdown, VaR 95%, CVaR 95%,
  rotacja portfela (Turnover) oraz wpływ kosztów transakcyjnych.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from config import RISK_FREE_RATE_ANNUAL, TRADING_DAYS_CRYPTO


@dataclass
class PerformanceReport:
    """Zestawienie efektywności strategii inwestycyjnej do porównań w backtestingu."""
    strategy_name: str
    total_return_pct: float = 0.0
    annualized_return_pct: float = 0.0
    annualized_volatility_pct: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    information_ratio: float = 0.0
    max_drawdown_pct: float = 0.0
    var_95_daily_pct: float = 0.0
    cvar_95_daily_pct: float = 0.0
    trades_count: int = 0
    win_rate_pct: float = 0.0
    protective_overrides: int = 0
    total_fees_pct: float = 0.0
    exposure_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def calculate_sharpe_ratio(
    returns: pd.Series,
    risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
    periods_per_year: int = TRADING_DAYS_CRYPTO,
) -> float:
    """Wylicza annualizowany wskaźnik Sharpe'a: S = (Rp - Rf) / sigma_p."""
    clean = pd.to_numeric(returns, errors="coerce").dropna()
    if len(clean) < 2:
        return 0.0
    rf_period = (1.0 + risk_free_annual) ** (1.0 / periods_per_year) - 1.0
    excess = clean - rf_period
    std = float(clean.std(ddof=1))
    if std <= 1e-12:
        return 0.0
    return round(float(excess.mean()) / std * math.sqrt(periods_per_year), 4)


def calculate_sortino_ratio(
    returns: pd.Series,
    mar_annual: float = RISK_FREE_RATE_ANNUAL,
    periods_per_year: int = TRADING_DAYS_CRYPTO,
) -> float:
    """
    Wylicza annualizowany wskaźnik Sortino: Sortino = (Rp - MAR) / sigma_d,
    gdzie sigma_d uwzględnia wyłącznie odchylenia stóp zwrotu poniżej progu MAR.
    Dla portfela bez żadnej zmienności (np. 100% gotówki) zwraca 0.0 zamiast artefaktu -19.1.
    """
    clean = pd.to_numeric(returns, errors="coerce").dropna()
    if len(clean) < 2 or float(clean.std(ddof=1)) <= 1e-12:
        return 0.0
    mar_period = (1.0 + mar_annual) ** (1.0 / periods_per_year) - 1.0
    excess = clean - mar_period
    downside = np.minimum(0.0, excess.values)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    if downside_dev <= 1e-12:
        return 0.0 if float(excess.mean()) <= 0 else 10.0
    return round(float(excess.mean()) / downside_dev * math.sqrt(periods_per_year), 4)


def calculate_max_drawdown(equity_curve: pd.Series) -> float:
    """Wylicza maksymalne obsunięcie kapitału (Max Drawdown) w procentach (wartość ujemna lub 0)."""
    clean = pd.to_numeric(equity_curve, errors="coerce").dropna()
    if clean.empty:
        return 0.0
    running_max = clean.cummax()
    drawdown = (clean - running_max) / running_max.replace(0.0, np.nan)
    return round(float(drawdown.min() * 100.0), 2)


def calculate_calmar_ratio(annualized_return_pct: float, max_drawdown_pct: float) -> float:
    """Wylicza wskaźnik Calmara (Young, 1991): Calmar = CAGR / |Max Drawdown|."""
    abs_dd = abs(float(max_drawdown_pct))
    if abs_dd < 0.5:
        return 0.0
    val = float(annualized_return_pct) / abs_dd
    return round(float(np.clip(val, -50.0, 50.0)), 3)


def calculate_information_ratio(
    returns: pd.Series,
    benchmark_returns: pd.Series | None,
    periods_per_year: int = TRADING_DAYS_CRYPTO,
) -> float:
    """
    Wylicza annualizowany wskaźnik Information Ratio (IR):
    IR = E[Rp - Rb] / TrackingError(Rp - Rb) * sqrt(periods_per_year).
    Dla benchmarku względem samego siebie (TrackingError ≈ 0) zwraca 0.0.
    """
    if benchmark_returns is None or benchmark_returns.empty or returns is None or returns.empty:
        return 0.0
    r_clean = pd.to_numeric(returns, errors="coerce").reset_index(drop=True)
    b_clean = pd.to_numeric(benchmark_returns, errors="coerce").reset_index(drop=True)
    n = min(len(r_clean), len(b_clean))
    if n < 5:
        return 0.0
    active = (r_clean.iloc[:n] - b_clean.iloc[:n]).dropna()
    if len(active) < 5:
        return 0.0
    te = float(active.std(ddof=1))
    if te <= 1e-5:
        return 0.0
    return round(float(active.mean()) / te * math.sqrt(periods_per_year), 3)


def evaluate_strategy_performance(
    strategy_name: str,
    equity_curve: pd.Series,
    positions: pd.Series | None = None,
    trades_count: int = 0,
    win_rate_pct: float = 0.0,
    protective_overrides: int = 0,
    total_fees_pct: float = 0.0,
    risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
    periods_per_year: int = TRADING_DAYS_CRYPTO,
    benchmark_returns: pd.Series | None = None,
) -> PerformanceReport:
    """Oblicza kompletny zestaw wskaźników efektywności i ryzyka dla krzywej kapitału."""
    eq = pd.to_numeric(equity_curve, errors="coerce").dropna()
    if len(eq) < 2 or float(eq.iloc[0]) <= 0:
        return PerformanceReport(strategy_name=strategy_name)

    returns = eq.pct_change().dropna()
    total_ret = (float(eq.iloc[-1]) / float(eq.iloc[0])) - 1.0
    n_periods = len(returns)
    if total_ret > -1.0 and n_periods >= 7:
        try:
            ann_ret = float(np.clip((1.0 + total_ret) ** (periods_per_year / n_periods) - 1.0, -0.9999, 100.0))
        except OverflowError:
            ann_ret = 100.0
    elif n_periods > 0:
        ann_ret = float(np.clip(total_ret * (periods_per_year / n_periods), -1.0, 100.0))
    else:
        ann_ret = 0.0

    ann_vol = float(returns.std(ddof=1)) * math.sqrt(periods_per_year) if len(returns) >= 2 else 0.0
    sharpe = calculate_sharpe_ratio(returns, risk_free_annual, periods_per_year)
    sortino = calculate_sortino_ratio(returns, risk_free_annual, periods_per_year)
    max_dd = calculate_max_drawdown(eq)
    calmar = calculate_calmar_ratio(ann_ret * 100.0, max_dd)
    info_ratio = calculate_information_ratio(returns, benchmark_returns, periods_per_year)

    q05 = float(np.percentile(returns, 5)) if len(returns) >= 5 else 0.0
    tail = returns[returns <= q05]
    cvar = float(tail.mean()) if not tail.empty else q05
    exposure = float(positions.mean() * 100.0) if positions is not None and not positions.empty else 100.0

    return PerformanceReport(
        strategy_name=strategy_name,
        total_return_pct=round(total_ret * 100.0, 2),
        annualized_return_pct=round(ann_ret * 100.0, 2),
        annualized_volatility_pct=round(ann_vol * 100.0, 2),
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        information_ratio=info_ratio,
        max_drawdown_pct=max_dd,
        var_95_daily_pct=round(max(0.0, -q05 * 100.0), 2),
        cvar_95_daily_pct=round(max(0.0, -cvar * 100.0), 2),
        trades_count=int(trades_count),
        win_rate_pct=round(win_rate_pct, 1),
        protective_overrides=int(protective_overrides),
        total_fees_pct=round(total_fees_pct, 2),
        exposure_pct=round(exposure, 1),
    )
