"""
Moduł analityczny (Rozdz. 1.2, 1.3 i 2.2):
- Analiza techniczna podstawowa: SMA, EMA, RSI (14), MACD (12, 26, 9)
- Analiza techniczna rozszerzona na świecach OHLC (Bruni, 2017; Chen & Zhu, 2023):
  ATR (14), ADX (14), Williams %R (14), Stochastic %K/%D (14, 3)
- Miary ryzyka: Value at Risk (VaR 95%/99%), Conditional VaR (CVaR), zmienność roczna
- Analiza portfelowa (MPT + CAPM — Górka, 2025): wagi aktywów, HHI, macierz korelacji,
  Sharpe, Sortino, Beta względem BTC, wskaźnik Treynora, Alfa Jensena,
  oraz śledzenie niezrealizowanego PnL i ostrzeżenia przed efektem dyspozycji (Odean, 1998).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd

from config import (
    EMA_LONG_WINDOW,
    EMA_SHORT_WINDOW,
    MACD_FAST,
    MACD_SIGNAL,
    MACD_SLOW,
    RISK_FREE_RATE_ANNUAL,
    RSI_OVERBOUGHT,
    RSI_OVERSOLD,
    RSI_PERIOD,
    SMA_LONG_WINDOW,
    SMA_SHORT_WINDOW,
    TRADING_DAYS_CRYPTO,
)
from core.models import AssetHolding, DecisionConfig, PortfolioRiskSummary, TechnicalSignals


def _safe_float(value: object, default: Optional[float] = None) -> Optional[float]:
    if value is None:
        return default
    try:
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return default
        return val
    except Exception:
        return default


def compute_technical_dataframe(
    df: pd.DataFrame,
    sma_short: int = SMA_SHORT_WINDOW,
    sma_long: int = SMA_LONG_WINDOW,
    ema_short: int = EMA_SHORT_WINDOW,
    ema_long: int = EMA_LONG_WINDOW,
    rsi_period: int = RSI_PERIOD,
    macd_fast: int = MACD_FAST,
    macd_slow: int = MACD_SLOW,
    macd_signal: int = MACD_SIGNAL,
) -> pd.DataFrame:
    """
    Oblicza komplet wskaźników analizy technicznej:
    SMA, EMA, RSI(14), MACD(12,26,9) oraz ATR(14), ADX(14), Williams %R(14), Stochastic %K/%D.
    """
    if df is None or df.empty:
        return pd.DataFrame(
            columns=[
                "timestamp", "open", "high", "low", "price", "volume", "returns",
                "sma_short", "sma_long", "ema_short", "ema_long",
                "rsi", "macd_line", "macd_signal", "macd_hist",
                "atr_14", "adx_14", "williams_r", "stoch_k", "stoch_d",
            ]
        )

    out = df.copy()
    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, format="mixed")
        out = out.sort_values("timestamp").reset_index(drop=True)
    out["price"] = pd.to_numeric(out["price"], errors="coerce")
    out = out.dropna(subset=["price"]).reset_index(drop=True)

    # Przygotowanie OHLC (jeśli brak high/low, bezpieczne uzupełnienie z close i prev_close)
    prev_close = out["price"].shift(1).fillna(out["price"])
    if "open" in out.columns and out["open"].notna().any():
        out["open"] = pd.to_numeric(out["open"], errors="coerce").fillna(prev_close)
    else:
        out["open"] = prev_close

    if "high" in out.columns and out["high"].notna().any():
        out["high"] = pd.to_numeric(out["high"], errors="coerce").fillna(np.maximum(out["open"], out["price"]))
    else:
        out["high"] = np.maximum(out["open"], out["price"])

    if "low" in out.columns and out["low"].notna().any():
        out["low"] = pd.to_numeric(out["low"], errors="coerce").fillna(np.minimum(out["open"], out["price"]))
    else:
        out["low"] = np.minimum(out["open"], out["price"])

    # 1. Średnie kroczące (SMA i EMA)
    out["sma_short"] = out["price"].rolling(window=sma_short, min_periods=max(2, sma_short // 3)).mean()
    out["sma_long"] = out["price"].rolling(window=sma_long, min_periods=max(3, sma_long // 3)).mean()
    out["ema_short"] = out["price"].ewm(span=ema_short, adjust=False).mean()
    out["ema_long"] = out["price"].ewm(span=ema_long, adjust=False).mean()

    # 2. Oscylator RSI (wygładzanie Wildera)
    delta = out["price"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, min_periods=rsi_period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    out.loc[(avg_loss == 0.0) & (avg_gain > 0.0), "rsi"] = 100.0
    out.loc[(avg_gain == 0.0) & (avg_loss == 0.0), "rsi"] = 50.0

    # 3. Wskaźnik MACD (12, 26, 9)
    ema_fast = out["price"].ewm(span=macd_fast, adjust=False).mean()
    ema_slow = out["price"].ewm(span=macd_slow, adjust=False).mean()
    out["macd_line"] = ema_fast - ema_slow
    out["macd_signal"] = out["macd_line"].ewm(span=macd_signal, adjust=False).mean()
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]

    # 4. ATR (14) — Average True Range (Bruni, 2017)
    tr1 = out["high"] - out["low"]
    tr2 = (out["high"] - prev_close).abs()
    tr3 = (out["low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    out["atr_14"] = true_range.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean()

    # 5. ADX (14) — Average Directional Index (siła trendu 0-100, Bruni, 2017)
    up_move = out["high"].diff()
    down_move = -out["low"].diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    atr_safe = out["atr_14"].replace(0.0, np.nan)
    plus_di = 100.0 * pd.Series(plus_dm, index=out.index).ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean() / atr_safe
    minus_di = 100.0 * pd.Series(minus_dm, index=out.index).ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean() / atr_safe
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum
    out["adx_14"] = dx.ewm(alpha=1.0 / 14.0, min_periods=5, adjust=False).mean().clip(0.0, 100.0)

    # 6. Williams %R (14) w [-100, 0] (Bruni, 2017) oraz Stochastic %K (14) / %D (3) w [0, 100] (Chen & Zhu, 2023)
    hh14 = out["high"].rolling(window=14, min_periods=5).max()
    ll14 = out["low"].rolling(window=14, min_periods=5).min()
    hl_range = (hh14 - ll14).replace(0.0, np.nan)
    out["williams_r"] = (-100.0 * (hh14 - out["price"]) / hl_range).clip(-100.0, 0.0)
    out["stoch_k"] = (100.0 * (out["price"] - ll14) / hl_range).clip(0.0, 100.0)
    out["stoch_d"] = out["stoch_k"].rolling(window=3, min_periods=1).mean()

    # 7. Dzienne stopy zwrotu
    out["returns"] = out["price"].pct_change()
    return out


def compute_var_metrics(returns: pd.Series) -> dict[str, float]:
    """Wylicza historyczny Value at Risk (VaR 95%/99%) oraz CVaR 95% (Jorion, 2007)."""
    clean = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 5:
        return {
            "volatility_annual": 0.0,
            "var_95_daily_pct": 0.0,
            "var_99_daily_pct": 0.0,
            "cvar_95_daily_pct": 0.0,
        }

    daily_std = float(clean.std(ddof=1))
    vol_annual = daily_std * math.sqrt(TRADING_DAYS_CRYPTO) * 100.0

    q05 = float(np.percentile(clean, 5))
    q01 = float(np.percentile(clean, 1))
    tail_05 = clean[clean <= q05]
    cvar_05 = float(tail_05.mean()) if not tail_05.empty else q05

    return {
        "volatility_annual": round(vol_annual, 2),
        "var_95_daily_pct": round(max(0.0, -q05 * 100.0), 2),
        "var_99_daily_pct": round(max(0.0, -q01 * 100.0), 2),
        "cvar_95_daily_pct": round(max(0.0, -cvar_05 * 100.0), 2),
    }


def _to_daily_returns(df: pd.DataFrame) -> pd.Series:
    if df is None or df.empty or "price" not in df.columns:
        return pd.Series(dtype=float)
    tmp = df.copy()
    if "timestamp" in tmp.columns:
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, format="mixed")
        daily = tmp.set_index("timestamp")["price"].resample("1D").last().dropna()
        return daily.pct_change().dropna()
    return tmp["price"].pct_change().dropna()


class AnalyticalEngine:
    """Silnik analizy ilościowej, wskaźników technicznych (OHLC), ryzyka portfela oraz CAPM."""

    def __init__(
        self,
        sma_short: int = SMA_SHORT_WINDOW,
        sma_long: int = SMA_LONG_WINDOW,
        ema_short: int = EMA_SHORT_WINDOW,
        ema_long: int = EMA_LONG_WINDOW,
        rsi_period: int = RSI_PERIOD,
        rsi_overbought: float = RSI_OVERBOUGHT,
        rsi_oversold: float = RSI_OVERSOLD,
        macd_fast: int = MACD_FAST,
        macd_slow: int = MACD_SLOW,
        macd_signal: int = MACD_SIGNAL,
    ):
        self.sma_short = sma_short
        self.sma_long = sma_long
        self.ema_short = ema_short
        self.ema_long = ema_long
        self.rsi_period = rsi_period
        self.rsi_overbought = rsi_overbought
        self.rsi_oversold = rsi_oversold
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal

    def enrich_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        return compute_technical_dataframe(
            df,
            sma_short=self.sma_short,
            sma_long=self.sma_long,
            ema_short=self.ema_short,
            ema_long=self.ema_long,
            rsi_period=self.rsi_period,
            macd_fast=self.macd_fast,
            macd_slow=self.macd_slow,
            macd_signal=self.macd_signal,
        )

    def analyze_asset(self, coingecko_id: str, symbol: str, price_df: pd.DataFrame) -> TechnicalSignals:
        """Analizuje pojedyncze aktywo i zwraca znormalizowany wynik techniczny w [-1, +1]."""
        if price_df is None or price_df.empty:
            return TechnicalSignals(coingecko_id=coingecko_id, symbol=symbol, current_price=0.0)

        daily_df = self._normalize_to_daily(price_df)
        enriched = self.enrich_dataframe(daily_df)
        if enriched is None or enriched.empty:
            return TechnicalSignals(coingecko_id=coingecko_id, symbol=symbol, current_price=0.0)
        latest = enriched.iloc[-1]
        prev = enriched.iloc[-2] if len(enriched) >= 2 else latest

        price = float(latest["price"])
        sma_s = _safe_float(latest["sma_short"])
        sma_l = _safe_float(latest["sma_long"])
        ema_s = _safe_float(latest["ema_short"])
        ema_l = _safe_float(latest["ema_long"])
        rsi = _safe_float(latest["rsi"])
        prev_rsi = _safe_float(prev["rsi"])
        macd_l = _safe_float(latest["macd_line"])
        macd_s = _safe_float(latest["macd_signal"])
        macd_h = _safe_float(latest["macd_hist"])
        prev_macd_l = _safe_float(prev["macd_line"])
        prev_macd_s = _safe_float(prev["macd_signal"])

        atr_14 = _safe_float(latest.get("atr_14"))
        atr_pct = round((atr_14 / price) * 100.0, 2) if (atr_14 is not None and price > 0) else None
        adx_14 = _safe_float(latest.get("adx_14"))
        williams_r = _safe_float(latest.get("williams_r"))
        stoch_k = _safe_float(latest.get("stoch_k"))
        stoch_d = _safe_float(latest.get("stoch_d"))

        # 1. Ocena trendu i przecięć średnich kroczących (MA)
        ma_score = 0.0
        trend_direction = "NEUTRAL"
        ma_crossover = "NONE"

        if sma_s is not None and sma_l is not None:
            if sma_s > sma_l and price >= sma_s:
                trend_direction = "UPTREND"
                ma_score += 0.65
            elif sma_s > sma_l:
                trend_direction = "UPTREND"
                ma_score += 0.35
            elif sma_s < sma_l and price <= sma_s:
                trend_direction = "DOWNTREND"
                ma_score -= 0.65
            elif sma_s < sma_l:
                trend_direction = "DOWNTREND"
                ma_score -= 0.35

            lookback = enriched.tail(4)
            if len(lookback) >= 2:
                diff_series = (lookback["sma_short"] - lookback["sma_long"]).dropna()
                if len(diff_series) >= 2:
                    if diff_series.iloc[0] <= 0 < diff_series.iloc[-1]:
                        ma_crossover = "GOLDEN_CROSS"
                        ma_score += 0.35
                    elif diff_series.iloc[0] >= 0 > diff_series.iloc[-1]:
                        ma_crossover = "DEATH_CROSS"
                        ma_score -= 0.35

        if ema_s is not None and ema_l is not None:
            ma_score += 0.15 if ema_s > ema_l else -0.15
        ma_score = float(np.clip(ma_score, -1.0, 1.0))

        # 2. Ocena momentum (RSI — Kitkanasiri & Palahan, 2025)
        rsi_score = 0.0
        rsi_signal = "NEUTRAL"
        if rsi is not None:
            if prev_rsi is not None and prev_rsi <= self.rsi_oversold < rsi:
                rsi_signal = "OVERSOLD_REBOUND"
                rsi_score = 0.85
            elif prev_rsi is not None and prev_rsi >= self.rsi_overbought > rsi:
                rsi_signal = "OVERBOUGHT_REVERSAL"
                rsi_score = -0.85
            elif rsi < self.rsi_oversold:
                rsi_signal = "OVERSOLD"
                rsi_score = 0.55
            elif rsi > self.rsi_overbought:
                rsi_signal = "OVERBOUGHT"
                rsi_score = -0.55
            elif prev_rsi is not None and prev_rsi < 50.0 <= rsi:
                rsi_signal = "BULLISH_50"
                rsi_score = 0.40
            elif prev_rsi is not None and prev_rsi > 50.0 >= rsi:
                rsi_signal = "BEARISH_50"
                rsi_score = -0.40
            else:
                rsi_score = float(np.clip((rsi - 50.0) / 40.0, -0.35, 0.35))

        # 3. Ocena MACD (przecięcie linii sygnałowej i poziomu 0)
        macd_score = 0.0
        macd_signal_label = "NEUTRAL"
        if macd_l is not None and macd_s is not None:
            if prev_macd_l is not None and prev_macd_s is not None:
                if prev_macd_l <= prev_macd_s and macd_l > macd_s:
                    macd_signal_label = "BULLISH_CROSS"
                    macd_score = 0.80
                elif prev_macd_l >= prev_macd_s and macd_l < macd_s:
                    macd_signal_label = "BEARISH_CROSS"
                    macd_score = -0.80
                elif prev_macd_l <= 0 < macd_l:
                    macd_signal_label = "ABOVE_ZERO"
                    macd_score = 0.60
                elif prev_macd_l >= 0 > macd_l:
                    macd_signal_label = "BELOW_ZERO"
                    macd_score = -0.60

            if macd_signal_label == "NEUTRAL":
                if macd_l > macd_s and macd_l > 0:
                    macd_signal_label = "ABOVE_ZERO"
                    macd_score = 0.45
                elif macd_l < macd_s and macd_l < 0:
                    macd_signal_label = "BELOW_ZERO"
                    macd_score = -0.45
                elif macd_l > macd_s:
                    macd_score = 0.25
                else:
                    macd_score = -0.25

        # 4. Znormalizowany wynik ilościowy (wagi z Rozdz. 1.3: MA 40%, RSI 30%, MACD 30%)
        tech_score = float(np.clip(0.40 * ma_score + 0.30 * rsi_score + 0.30 * macd_score, -1.0, 1.0))

        var_metrics = compute_var_metrics(enriched["returns"])

        return TechnicalSignals(
            coingecko_id=coingecko_id,
            symbol=symbol,
            current_price=round(price, 6),
            sma_short=round(sma_s, 6) if sma_s is not None else None,
            sma_long=round(sma_l, 6) if sma_l is not None else None,
            ema_short=round(ema_s, 6) if ema_s is not None else None,
            ema_long=round(ema_l, 6) if ema_l is not None else None,
            trend_direction=trend_direction,
            ma_crossover=ma_crossover,
            rsi=round(rsi, 2) if rsi is not None else None,
            rsi_signal=rsi_signal,
            macd_line=round(macd_l, 6) if macd_l is not None else None,
            macd_signal_line=round(macd_s, 6) if macd_s is not None else None,
            macd_hist=round(macd_h, 6) if macd_h is not None else None,
            macd_signal=macd_signal_label,
            atr_14=round(atr_14, 6) if atr_14 is not None else None,
            atr_pct=atr_pct,
            adx_14=round(adx_14, 1) if adx_14 is not None else None,
            williams_r=round(williams_r, 1) if williams_r is not None else None,
            stoch_k=round(stoch_k, 1) if stoch_k is not None else None,
            stoch_d=round(stoch_d, 1) if stoch_d is not None else None,
            volatility_annual=var_metrics["volatility_annual"],
            var_95_daily_pct=var_metrics["var_95_daily_pct"],
            var_99_daily_pct=var_metrics["var_99_daily_pct"],
            cvar_95_daily_pct=var_metrics["cvar_95_daily_pct"],
            technical_score=round(tech_score, 4),
            component_scores={
                "ma_score": round(ma_score, 3),
                "rsi_score": round(rsi_score, 3),
                "macd_score": round(macd_score, 3),
            },
        )

    def analyze_portfolio_risk(
        self,
        holdings: list[AssetHolding],
        price_histories: dict[str, pd.DataFrame],
        decision_cfg: DecisionConfig | None = None,
        risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
        cost_basis_map: dict[str, float] | None = None,
    ) -> tuple[PortfolioRiskSummary, pd.DataFrame]:
        """
        Ocenia ryzyko i dywersyfikację całego portfela (MPT + VaR + CAPM Beta/Treynor/Alfa Jensena)
        oraz opcjonalny niezrealizowany PnL i behawioralne ostrzeżenie o efekcie dyspozycji.
        """
        cfg = decision_cfg or DecisionConfig()
        total_val = sum(h.value_usd for h in holdings)
        liquid_val = sum(h.value_usd for h in holdings if h.is_stablecoin)
        invested_val = max(0.0, total_val - liquid_val)

        if total_val <= 0:
            return PortfolioRiskSummary(), pd.DataFrame()

        # Obliczenie wag, PnL i sprawdzenie efektu dyspozycji (Odean, 1998)
        total_cost_usd = 0.0
        total_tracked_val = 0.0
        deep_losers: list[str] = []
        small_winners: list[str] = []

        for h in holdings:
            h.weight_pct = round((h.value_usd / total_val) * 100.0, 2)
            if cost_basis_map and not h.is_stablecoin:
                buy_p = cost_basis_map.get(h.coingecko_id) or cost_basis_map.get(h.symbol)
                if buy_p and float(buy_p) > 0 and h.price_usd > 0:
                    buy_p_f = float(buy_p)
                    cost_usd = h.balance * buy_p_f
                    pnl_usd = h.value_usd - cost_usd
                    pnl_pct = ((h.price_usd - buy_p_f) / buy_p_f) * 100.0
                    h.avg_buy_price = round(buy_p_f, 4)
                    h.unrealized_pnl_usd = round(pnl_usd, 2)
                    h.unrealized_pnl_pct = round(pnl_pct, 2)
                    total_cost_usd += cost_usd
                    total_tracked_val += h.value_usd
                    if pnl_pct <= -15.0:
                        deep_losers.append(f"{h.symbol} ({pnl_pct:+.1f}%)")
                    elif 2.0 <= pnl_pct <= 12.0:
                        small_winners.append(f"{h.symbol} ({pnl_pct:+.1f}%)")

        tot_pnl_usd = round(total_tracked_val - total_cost_usd, 2) if total_cost_usd > 0 else None
        tot_pnl_pct = round(((total_tracked_val - total_cost_usd) / total_cost_usd) * 100.0, 2) if total_cost_usd > 0 else None

        disp_warning = ""
        if deep_losers and small_winners:
            disp_warning = (
                f"Uwaga na klasyczny efekt dyspozycji (Odean, 1998): przetrzymujesz głęboko stratne pozycje "
                f"({', '.join(deep_losers)}) obok umiarkowanie zyskownych ({', '.join(small_winners)}). "
                "Unikaj przedwczesnej sprzedaży zyskownych aktywów tylko po to, by zrekompensować psychologicznie straty."
            )
        elif deep_losers:
            disp_warning = (
                f"Uwaga na efekt dyspozycji (Odean, 1998): przetrzymujesz głęboko stratne pozycje "
                f"({', '.join(deep_losers)}). Oceniaj je na podstawie bieżących perspektyw, a nie historycznej ceny zakupu."
            )

        weights = np.array([h.value_usd / total_val for h in holdings if h.value_usd > 0], dtype=float)
        hhi = float(np.sum(weights ** 2)) if len(weights) > 0 else 1.0

        if hhi < 0.25:
            div_label = "Dobra dywersyfikacja"
        elif hhi < cfg.hhi_alert_threshold:
            div_label = "Umiarkowana koncentracja"
        else:
            div_label = "Wysoka koncentracja (wymaga dywersyfikacji)"

        returns_map: dict[str, pd.Series] = {}
        weight_map: dict[str, float] = {}
        for h in holdings:
            if h.value_usd <= 0:
                continue
            w = h.value_usd / total_val
            if h.is_stablecoin:
                weight_map[h.symbol] = w
                continue
            hist = price_histories.get(h.coingecko_id)
            if hist is not None and not hist.empty:
                ret = _to_daily_returns(hist)
                if len(ret) >= 5:
                    returns_map[h.symbol] = ret
                    weight_map[h.symbol] = w

        corr_df = pd.DataFrame()
        avg_corr = 0.0
        var_metrics = {"volatility_annual": 0.0, "var_95_daily_pct": 0.0, "var_99_daily_pct": 0.0, "cvar_95_daily_pct": 0.0}
        sharpe_est = 0.0
        sortino_est = 0.0
        beta_btc = 0.0
        treynor = 0.0
        jensens_alpha = 0.0

        if returns_map:
            ret_df = pd.DataFrame(returns_map).dropna(how="any")
            if ret_df.empty:
                ret_df = pd.DataFrame(returns_map).dropna(how="all").fillna(0.0)

            if ret_df.shape[1] >= 2:
                corr_df = ret_df.corr().round(3)
                upper = corr_df.where(np.triu(np.ones(corr_df.shape), k=1).astype(bool))
                vals = upper.stack().dropna().values
                avg_corr = float(np.nanmean(vals)) if len(vals) > 0 else 0.0
                if math.isnan(avg_corr):
                    avg_corr = 0.0
            elif ret_df.shape[1] == 1:
                corr_df = ret_df.corr().round(3)
                avg_corr = 1.0

            port_returns = pd.Series(0.0, index=ret_df.index)
            for sym in ret_df.columns:
                port_returns = port_returns + ret_df[sym] * weight_map.get(sym, 0.0)

            var_metrics = compute_var_metrics(port_returns)

            if len(port_returns) >= 10:
                rf_daily = (1.0 + risk_free_annual) ** (1.0 / TRADING_DAYS_CRYPTO) - 1.0
                excess = port_returns - rf_daily
                std_total = float(port_returns.std(ddof=1))
                downside = np.minimum(0.0, excess.values)
                downside_dev = float(np.sqrt(np.mean(downside ** 2)))
                if std_total > 1e-9:
                    sharpe_est = round(float(excess.mean()) / std_total * math.sqrt(TRADING_DAYS_CRYPTO), 3)
                    if downside_dev > 1e-9:
                        sortino_est = round(float(excess.mean()) / downside_dev * math.sqrt(TRADING_DAYS_CRYPTO), 3)

                # Miary CAPM względem benchmarku rynkowego BTC (Górka, 2025)
                btc_hist = price_histories.get("bitcoin")
                if btc_hist is not None and not btc_hist.empty:
                    btc_ret = _to_daily_returns(btc_hist)
                    aligned = pd.concat([port_returns.rename("p"), btc_ret.rename("m")], axis=1).dropna()
                    if len(aligned) >= 10:
                        var_m = float(aligned["m"].var(ddof=1))
                        if var_m > 1e-12:
                            cov_pm = float(aligned["p"].cov(aligned["m"]))
                            beta_btc = round(cov_pm / var_m, 3)
                            rp_ann = float(aligned["p"].mean()) * TRADING_DAYS_CRYPTO
                            rm_ann = float(aligned["m"].mean()) * TRADING_DAYS_CRYPTO
                            if abs(beta_btc) > 0.05:
                                treynor = round((rp_ann - risk_free_annual) / beta_btc, 3)
                            jensens_alpha = round((rp_ann - (risk_free_annual + beta_btc * (rm_ann - risk_free_annual))) * 100.0, 2)

        alert_reasons = []
        if var_metrics["var_95_daily_pct"] >= cfg.var_alert_threshold_pct:
            alert_reasons.append(f"dzienny 95% VaR ({var_metrics['var_95_daily_pct']:.2f}%) przekracza próg {cfg.var_alert_threshold_pct:.1f}%")
        if hhi >= cfg.hhi_alert_threshold:
            alert_reasons.append(f"wysoki wskaźnik koncentracji HHI ({hhi:.2f} >= {cfg.hhi_alert_threshold:.2f})")
        if avg_corr >= 0.85 and len(returns_map) >= 2:
            alert_reasons.append(f"bardzo wysoka średnia korelacja aktywów ({avg_corr:.2f}) osłabiająca efekt dywersyfikacji")

        div_alert = bool(alert_reasons)
        div_msg = (
            "Zalecana dywersyfikacja / zwiększenie udziału aktywów defensywnych: " + "; ".join(alert_reasons) + "."
            if div_alert
            else "Struktura ryzyka i dywersyfikacji portfela mieści się w założonych granicach."
        )

        summary = PortfolioRiskSummary(
            total_value_usd=round(total_val, 2),
            invested_value_usd=round(invested_val, 2),
            liquid_capital_usd=round(liquid_val, 2),
            liquid_share_pct=round((liquid_val / total_val) * 100.0, 2),
            var_95_daily_usd=round(total_val * var_metrics["var_95_daily_pct"] / 100.0, 2),
            var_95_daily_pct=var_metrics["var_95_daily_pct"],
            var_99_daily_usd=round(total_val * var_metrics["var_99_daily_pct"] / 100.0, 2),
            var_99_daily_pct=var_metrics["var_99_daily_pct"],
            cvar_95_daily_pct=var_metrics["cvar_95_daily_pct"],
            hhi_concentration=round(hhi, 4),
            diversification_label=div_label,
            avg_pairwise_correlation=round(avg_corr, 3),
            diversification_alert=div_alert,
            diversification_message=div_msg,
            sharpe_estimate=sharpe_est,
            sortino_estimate=sortino_est,
            beta_vs_btc=beta_btc,
            treynor_ratio=treynor,
            jensens_alpha_pct=jensens_alpha,
            total_unrealized_pnl_usd=tot_pnl_usd,
            total_unrealized_pnl_pct=tot_pnl_pct,
            disposition_effect_warning=disp_warning,
        )
        return summary, corr_df

    @staticmethod
    def _normalize_to_daily(df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty or "timestamp" not in df.columns:
            return df
        tmp = df.copy()
        tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, format="mixed")
        tmp = tmp.sort_values("timestamp")
        if len(tmp) <= 1:
            return tmp
        median_step_hours = tmp["timestamp"].diff().dropna().dt.total_seconds().median() / 3600.0
        if median_step_hours < 18.0:
            agg_dict: dict[str, str] = {"price": "last"}
            if "volume" in tmp.columns:
                agg_dict["volume"] = "sum"
            if "open" in tmp.columns:
                agg_dict["open"] = "first"
            if "high" in tmp.columns:
                agg_dict["high"] = "max"
            if "low" in tmp.columns:
                agg_dict["low"] = "min"
            agg = tmp.set_index("timestamp").resample("1D").agg(agg_dict).dropna(subset=["price"])
            return agg.reset_index()
        return tmp.reset_index(drop=True)
