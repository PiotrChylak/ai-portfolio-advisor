"""
Symulator testowania na danych historycznych (Backtesting) – Rozdz. 1.3 i 2.4.
Porównuje trzy podejścia inwestycyjne na tych samych danych z uwzględnieniem kosztów transakcyjnych:
  1. Benchmark: Buy & Hold (kup i trzymaj),
  2. Strategia Techniczna: wyłącznie wskaźniki ilościowe (SMA/EMA + RSI + MACD),
  3. Hybrydowy Agent AI: wskaźniki ilościowe + sentyment NLP + Blokada Ochronna GPR.

Dodatkowo:
- Rozlicza każdą decyzję Agenta z osobna („Gdybyś posłuchał tej decyzji wtedy — ile na plus / minus?”),
- Weryfikuje rzeczywiste rekomendacje zapisane wcześniej w bazie SQLite wobec dzisiejszych cen,
- Zapewnia podział In-Sample / Out-of-Sample ograniczający ryzyko przeuczenia (Kitkanasiri & Palahan, 2025).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from config import RISK_FREE_RATE_ANNUAL
from core.models import DecisionConfig, MarketSnapshot, NewsItem, Recommendation
from modules.analytical import AnalyticalEngine
from modules.cognitive import GPRWeightingEngine
from testing.metrics import PerformanceReport, evaluate_strategy_performance


@dataclass
class DecisionOutcome:
    """Rozliczenie pojedynczej decyzji Agenta: czy posłuchanie jej dało wynik na plus czy na minus."""
    date: str
    action: str                      # KUP / WEJŚCIE | SPRZEDAJ / OCHRONA | BLOKADA OCHRONNA
    is_protective: bool
    price_at_decision: float
    price_after_7d: float
    price_at_close: float
    close_date: str
    outcome_7d_pct: float            # Wynik 7 dni po decyzji (+ = trafiona, - = nietrafiona)
    outcome_pct: float               # Wynik końcowy do kolejnej zmiany decyzji / końca okresu
    outcome_usd: float               # Przeliczenie na kapitał początkowy
    verdict: str                     # "Na plus" | "Na minus" | "Neutralnie"
    explanation: str                 # Prosty opis po polsku (np. "Zysk po zakupie" / "Uniknięta strata")
    reason: str


@dataclass
class DecisionAuditSummary:
    """Zbiorcze podsumowanie: czy słuchanie decyzji Agenta się opłacało."""
    total_decisions: int = 0
    profitable_decisions: int = 0
    losing_decisions: int = 0
    hit_rate_pct: float = 0.0
    final_ai_usd: float = 0.0
    final_bh_usd: float = 0.0
    net_vs_buy_hold_usd: float = 0.0
    net_vs_buy_hold_pct: float = 0.0
    protection_effect_usd: float = 0.0
    protection_decisions: int = 0


@dataclass
class BacktestResult:
    """Wynik porównawczej symulacji historycznej gotowy do wizualizacji i eksportu CSV."""
    asset_id: str
    symbol: str
    equity_df: pd.DataFrame
    reports: list[PerformanceReport] = field(default_factory=list)
    oos_reports: list[PerformanceReport] = field(default_factory=list)
    trade_log: list[dict[str, Any]] = field(default_factory=list)
    decision_outcomes: list[DecisionOutcome] = field(default_factory=list)
    decision_summary: DecisionAuditSummary = field(default_factory=DecisionAuditSummary)
    split_date: str = ""


class BacktestSimulator:
    """Przeprowadza symulację portfelową z kosztami transakcyjnymi i porównaniem Sharpe / Sortino."""

    def __init__(
        self,
        analytical_engine: AnalyticalEngine | None = None,
        decision_config: DecisionConfig | None = None,
    ):
        self.analytical = analytical_engine or AnalyticalEngine()
        self.decision_config = decision_config or DecisionConfig()
        self.gpr_engine = GPRWeightingEngine()

    def run_comparison(
        self,
        asset_id: str,
        symbol: str,
        price_df: pd.DataFrame,
        news_items: list[NewsItem] | None = None,
        gpr_df: pd.DataFrame | None = None,
        initial_capital: float = 10_000.0,
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
        oos_fraction: float = 0.30,
        sp500_df: pd.DataFrame | None = None,
    ) -> BacktestResult:
        """Uruchamia porównanie Buy&Hold vs Technika vs Hybrydowy Agent AI (z kosztami i OOS)."""
        if price_df is None or len(price_df) < 15:
            return BacktestResult(asset_id=asset_id, symbol=symbol, equity_df=pd.DataFrame())

        daily = self.analytical._normalize_to_daily(price_df)
        df = self.analytical.enrich_dataframe(daily).reset_index(drop=True)
        df["date_str"] = df["timestamp"].dt.strftime("%Y-%m-%d")

        daily_sent = self._build_daily_sentiment_series(df["date_str"], news_items or [], asset_id)
        daily_gpr, daily_gpr_ma = self._build_daily_gpr_series(df["date_str"], gpr_df)

        df["daily_sentiment"] = daily_sent.values
        df["gpr"] = daily_gpr.values
        df["gpr_ma"] = daily_gpr_ma.values
        df["gpr_ratio"] = df["gpr"] / df["gpr_ma"].replace(0.0, 100.0)
        df["tech_score"] = self._vectorized_tech_scores(df)

        total_cost_rate = (fee_bps + slippage_bps) / 10_000.0

        # 1. Strategia Buy & Hold
        bh_pos = pd.Series(1.0, index=df.index)
        bh_eq, bh_trades, bh_win, bh_fees, _ = self._simulate_positions(
            df["price"], bh_pos, initial_capital, total_cost_rate
        )
        bh_rets = bh_eq.pct_change().dropna()

        # 2. Strategia czysto techniczna (MA + RSI + MACD)
        tech_pos = self._positions_from_technical(df["tech_score"])
        tech_eq, tech_trades, tech_win, tech_fees, _ = self._simulate_positions(
            df["price"], tech_pos, initial_capital, total_cost_rate
        )

        # 3. Hybrydowy Agent AI (Technika + NLP + Blokada Ochronna GPR)
        ai_pos, override_count, trade_log = self._positions_from_hybrid_ai(df)
        ai_eq, ai_trades, ai_win, ai_fees, _ = self._simulate_positions(
            df["price"], ai_pos, initial_capital, total_cost_rate
        )

        # 4. Szczegółowe rozliczenie każdej decyzji Agenta („Czy wyszedłbyś na plus/minus?”)
        outcomes, summary = self._evaluate_decision_outcomes(
            df=df,
            trade_log=trade_log,
            ai_eq=ai_eq,
            bh_eq=bh_eq,
            initial_capital=initial_capital,
            cost_rate=total_cost_rate,
        )

        # 4b. Opcjonalny klasyczny benchmark TradFi: S&P 500 (^GSPC, weekendy = zamknięcie piątkowe, zero look-ahead)
        sp_eq: pd.Series | None = None
        sp_trading_eq: pd.Series | None = None
        if sp500_df is not None and not sp500_df.empty and "price" in sp500_df.columns:
            sp_daily = self.analytical._normalize_to_daily(sp500_df)
            if not sp_daily.empty:
                target_idx = pd.to_datetime(df["date_str"], utc=True)
                sp_idx = pd.to_datetime(sp_daily["timestamp"].dt.strftime("%Y-%m-%d"), utc=True)
                sp_ser = pd.Series(sp_daily["price"].values, index=sp_idx).groupby(level=0).last().sort_index()
                aligned = sp_ser.reindex(sp_ser.index.union(target_idx)).sort_index().ffill().reindex(target_idx).bfill()
                if aligned.notna().all() and float(aligned.iloc[0]) > 0:
                    sp_eq = pd.Series((aligned.values / float(aligned.iloc[0])) * initial_capital, index=df.index)
                    # Rzeczywiste dni sesyjne S&P 500 (bez sztucznych zer weekendowych) do rzetelnego Sharpe/Sortino/VaR (252 dni)
                    sp_in_win = sp_ser.loc[(sp_ser.index >= target_idx.min()) & (sp_ser.index <= target_idx.max())]
                    if len(sp_in_win) >= 5 and len(sp_in_win) < len(target_idx) * 0.85:
                        sp_trading_eq = pd.Series((sp_in_win.values / float(sp_in_win.iloc[0])) * initial_capital)

        eq_payload: dict[str, Any] = {
            "timestamp": df["timestamp"],
            "price": df["price"],
            "buy_and_hold": bh_eq.round(2),
            "technical_only": tech_eq.round(2),
            "hybrid_ai_agent": ai_eq.round(2),
            "tech_position": tech_pos,
            "ai_position": ai_pos,
            "gpr_ratio": df["gpr_ratio"].round(3),
            "daily_sentiment": df["daily_sentiment"].round(3),
        }
        if sp_eq is not None:
            eq_payload["sp500_benchmark"] = sp_eq.round(2)
        equity_df = pd.DataFrame(eq_payload)

        reports = [
            evaluate_strategy_performance(
                "Buy & Hold (Benchmark)", bh_eq, bh_pos, bh_trades, bh_win, 0, bh_fees, risk_free_annual, benchmark_returns=bh_rets
            ),
            evaluate_strategy_performance(
                "Tylko Analiza Techniczna (MA+RSI+MACD)", tech_eq, tech_pos, tech_trades, tech_win, 0, tech_fees, risk_free_annual, benchmark_returns=bh_rets
            ),
            evaluate_strategy_performance(
                "Hybrydowy Agent AI (Technika+NLP+GPR)", ai_eq, ai_pos, ai_trades, ai_win, override_count, ai_fees, risk_free_annual, benchmark_returns=bh_rets
            ),
        ]
        if sp_eq is not None:
            sp_rep = evaluate_strategy_performance(
                "Benchmark: S&P 500 (TradFi)", sp_eq, None, 0, 0.0, 0, 0.0, risk_free_annual, benchmark_returns=bh_rets
            )
            if sp_trading_eq is not None:
                # Koryguje zmienność, Sharpe, Sortino i VaR/CVaR o kalendarz sesyjny 252 dni/rok (brak sztucznego rozmycia weekendami)
                tr_rep = evaluate_strategy_performance(
                    "Benchmark: S&P 500 (TradFi)", sp_trading_eq, None, 0, 0.0, 0, 0.0, risk_free_annual, periods_per_year=252
                )
                sp_rep.annualized_volatility_pct = tr_rep.annualized_volatility_pct
                sp_rep.sharpe_ratio = tr_rep.sharpe_ratio
                sp_rep.sortino_ratio = tr_rep.sortino_ratio
                sp_rep.var_95_daily_pct = tr_rep.var_95_daily_pct
                sp_rep.cvar_95_daily_pct = tr_rep.cvar_95_daily_pct
            reports.append(sp_rep)

        split_idx = max(5, int(len(equity_df) * (1.0 - oos_fraction)))
        split_date = str(equity_df["timestamp"].iloc[split_idx].strftime("%Y-%m-%d")) if split_idx < len(equity_df) else ""
        oos_reports: list[PerformanceReport] = []
        if len(equity_df) - split_idx >= 10:
            oos = equity_df.iloc[split_idx:].reset_index(drop=True)
            oos_reports = [
                evaluate_strategy_performance("Buy & Hold (OOS)", oos["buy_and_hold"], None, 0, 0.0, 0, 0.0, risk_free_annual),
                evaluate_strategy_performance("Technika (OOS)", oos["technical_only"], oos["tech_position"], 0, 0.0, 0, 0.0, risk_free_annual),
                evaluate_strategy_performance("Hybrydowy Agent AI (OOS)", oos["hybrid_ai_agent"], oos["ai_position"], 0, 0.0, 0, 0.0, risk_free_annual),
            ]
            if "sp500_benchmark" in oos.columns:
                oos_reports.append(
                    evaluate_strategy_performance("Benchmark: S&P 500 (OOS)", oos["sp500_benchmark"], None, 0, 0.0, 0, 0.0, risk_free_annual)
                )

        return BacktestResult(
            asset_id=asset_id,
            symbol=symbol,
            equity_df=equity_df,
            reports=reports,
            oos_reports=oos_reports,
            trade_log=trade_log,
            decision_outcomes=outcomes,
            decision_summary=summary,
            split_date=split_date,
        )

    @staticmethod
    def _evaluate_decision_outcomes(
        df: pd.DataFrame,
        trade_log: list[dict[str, Any]],
        ai_eq: pd.Series,
        bh_eq: pd.Series,
        initial_capital: float,
        cost_rate: float,
    ) -> tuple[list[DecisionOutcome], DecisionAuditSummary]:
        """
        Dla każdej historycznej decyzji Agenta oblicza:
        - czy posłuchanie decyzji (KUP lub SPRZEDAJ/OCHRONA) przyniosło zysk / uniknęło straty,
        - wynik po 7 dniach oraz do kolejnej decyzji (lub do dziś) w % i USD.
        """
        final_ai = float(ai_eq.iloc[-1]) if not ai_eq.empty else initial_capital
        final_bh = float(bh_eq.iloc[-1]) if not bh_eq.empty else initial_capital
        diff_usd = round(final_ai - final_bh, 2)
        diff_pct = round(((final_ai - final_bh) / max(1.0, initial_capital)) * 100.0, 2)

        if not trade_log:
            return [], DecisionAuditSummary(
                final_ai_usd=round(final_ai, 2),
                final_bh_usd=round(final_bh, 2),
                net_vs_buy_hold_usd=diff_usd,
                net_vs_buy_hold_pct=diff_pct,
            )

        outcomes: list[DecisionOutcome] = []
        profitable = 0
        losing = 0
        prot_effect_usd = 0.0
        prot_count = 0

        for idx_tr, tr in enumerate(trade_log):
            start_i = int(tr.get("row_idx", 0))
            next_i = int(trade_log[idx_tr + 1].get("row_idx", len(df) - 1)) if idx_tr + 1 < len(trade_log) else len(df) - 1
            idx_7d = min(len(df) - 1, start_i + 7)

            entry_p = float(df.loc[start_i, "price"])
            p_7d = float(df.loc[idx_7d, "price"])
            close_p = float(df.loc[next_i, "price"])
            close_date = str(df.loc[next_i, "date_str"])

            is_buy = "KUP" in str(tr["action"])
            is_prot = "BLOKADA" in str(tr.get("reason", "")).upper() or not is_buy

            if entry_p <= 0:
                continue

            raw_move_7d = (p_7d - entry_p) / entry_p
            raw_move_close = (close_p - entry_p) / entry_p

            is_closed_before_end = next_i < len(df) - 1
            roundtrip_cost = (2.0 * cost_rate) if is_closed_before_end else cost_rate
            if is_buy:
                # Kupiliśmy aktywo: zarabiamy gdy cena rośnie (minus realny koszt wejścia i ew. zamknięcia)
                out_7d = (raw_move_7d - cost_rate) * 100.0
                out_close = (raw_move_close - roundtrip_cost) * 100.0
                expl = "Zysk po zakupie" if out_close >= 0 else "Strata po zakupie"
            else:
                # Wyszliśmy do bezpiecznej przystani: zyskujemy względem trzymania, gdy cena spada!
                out_7d = (-raw_move_7d - cost_rate) * 100.0
                out_close = (-raw_move_close - roundtrip_cost) * 100.0
                expl = "Uniknięta strata (ochrona)" if out_close >= 0 else "Utracony zysk (przedwczesne wyjście)"

            out_usd = round(initial_capital * out_close / 100.0, 2)
            if out_close > 0.05:
                verdict = "Na plus"
                profitable += 1
            elif out_close < -0.05:
                verdict = "Na minus"
                losing += 1
            else:
                verdict = "Neutralnie"

            if not is_buy:
                prot_count += 1
                prot_effect_usd += out_usd

            label_action = "KUP" if is_buy else ("BLOKADA OCHRONNA" if "BLOKADA" in str(tr.get("reason", "")).upper() else "SPRZEDAJ")

            outcomes.append(
                DecisionOutcome(
                    date=str(tr["date"]),
                    action=label_action,
                    is_protective=is_prot,
                    price_at_decision=round(entry_p, 4),
                    price_after_7d=round(p_7d, 4),
                    price_at_close=round(close_p, 4),
                    close_date=close_date,
                    outcome_7d_pct=round(out_7d, 2),
                    outcome_pct=round(out_close, 2),
                    outcome_usd=out_usd,
                    verdict=verdict,
                    explanation=expl,
                    reason=str(tr.get("reason", "")),
                )
            )

        decided = profitable + losing
        hit_rate = round((profitable / decided) * 100.0, 1) if decided > 0 else 0.0

        summary = DecisionAuditSummary(
            total_decisions=len(outcomes),
            profitable_decisions=profitable,
            losing_decisions=losing,
            hit_rate_pct=hit_rate,
            final_ai_usd=round(final_ai, 2),
            final_bh_usd=round(final_bh, 2),
            net_vs_buy_hold_usd=diff_usd,
            net_vs_buy_hold_pct=diff_pct,
            protection_effect_usd=round(prot_effect_usd, 2),
            protection_decisions=prot_count,
        )
        return outcomes, summary

    def _vectorized_tech_scores(self, df: pd.DataFrame) -> pd.Series:
        """Wylicza historyczny wynik techniczny [-1, +1] dzień po dniu bez użycia przyszłych danych."""
        scores = np.zeros(len(df), dtype=float)
        for i in range(len(df)):
            row = df.iloc[i]
            prev = df.iloc[i - 1] if i > 0 else row

            ma_s = 0.0
            if pd.notna(row["sma_short"]) and pd.notna(row["sma_long"]):
                if row["sma_short"] > row["sma_long"]:
                    ma_s = 0.65 if row["price"] >= row["sma_short"] else 0.30
                else:
                    ma_s = -0.65 if row["price"] <= row["sma_short"] else -0.30

            rsi_s = 0.0
            if pd.notna(row["rsi"]):
                r = float(row["rsi"])
                pr = float(prev["rsi"]) if pd.notna(prev["rsi"]) else r
                if pr <= 30.0 < r:
                    rsi_s = 0.85
                elif pr >= 70.0 > r:
                    rsi_s = -0.85
                elif r < 30.0:
                    rsi_s = 0.50
                elif r > 70.0:
                    rsi_s = -0.50
                else:
                    rsi_s = float(np.clip((r - 50.0) / 40.0, -0.35, 0.35))

            macd_s = 0.0
            if pd.notna(row["macd_line"]) and pd.notna(row["macd_signal"]):
                ml = float(row["macd_line"])
                ms = float(row["macd_signal"])
                pml = float(prev["macd_line"]) if pd.notna(prev["macd_line"]) else ml
                pms = float(prev["macd_signal"]) if pd.notna(prev["macd_signal"]) else ms
                if pml <= pms and ml > ms:
                    macd_s = 0.80
                elif pml >= pms and ml < ms:
                    macd_s = -0.80
                elif ml > ms and ml > 0:
                    macd_s = 0.45
                elif ml < ms and ml < 0:
                    macd_s = -0.45
                else:
                    macd_s = 0.20 if ml > ms else -0.20

            scores[i] = float(np.clip(0.40 * ma_s + 0.30 * rsi_s + 0.30 * macd_s, -1.0, 1.0))
        return pd.Series(scores, index=df.index)

    @staticmethod
    def _positions_from_technical(tech_scores: pd.Series) -> pd.Series:
        """Pozycja 1.0 (Long) lub 0.0 (Gotówka/Stablecoin) oparta wyłącznie o sygnały techniczne."""
        pos = np.zeros(len(tech_scores), dtype=float)
        current = 1.0
        for i, sc in enumerate(tech_scores):
            if i < 5:
                pos[i] = 1.0
                continue
            if sc >= 0.12:
                current = 1.0
            elif sc <= -0.18:
                current = 0.0
            pos[i] = current
        return pd.Series(pos, index=tech_scores.index)

    def _positions_from_hybrid_ai(self, df: pd.DataFrame) -> tuple[pd.Series, int, list[dict[str, Any]]]:
        """Pozycje Hybrydowego Agenta AI z uwzględnieniem ważenia GPR oraz Blokady Ochronnej."""
        cfg = self.decision_config
        pos = np.zeros(len(df), dtype=float)
        current = 1.0
        overrides = 0
        trade_log: list[dict[str, Any]] = []

        w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment)
        w_tech = cfg.weight_technical / w_sum
        w_sent = cfg.weight_sentiment / w_sum

        for i in range(len(df)):
            if i < 5:
                pos[i] = 1.0
                continue
            tech = float(df.loc[i, "tech_score"])
            raw_sent = float(df.loc[i, "daily_sentiment"])
            gpr = float(df.loc[i, "gpr"])
            gpr_ma = float(df.loc[i, "gpr_ma"])
            ratio, mult, elevated = self.gpr_engine.compute_multiplier(gpr, gpr_ma)
            adj_sent = self.gpr_engine.adjust_score(raw_sent, mult, is_geopolitical=elevated)
            # Gdy w dniu historycznym brak wiadomości i brak szoku GPR, nie rozwadniaj techniki „pustym” zerem o 45%
            if abs(raw_sent) < 1e-6 and not elevated:
                eff_ws = w_sent * 0.30
                eff_wt = 1.0 - eff_ws
                combined = eff_wt * tech + eff_ws * adj_sent
            else:
                combined = w_tech * tech + w_sent * adj_sent

            prev_pos = current
            reason = ""
            if (
                (tech >= cfg.protective_tech_min and adj_sent <= cfg.protective_sentiment_max)
                or (ratio >= cfg.protective_gpr_ratio and (adj_sent < -0.05 or ratio >= cfg.protective_gpr_ratio * 1.10))
            ):
                if current > 0.0:
                    overrides += 1
                    reason = f"BLOKADA OCHRONNA (GPR {ratio:.2f}x, sentyment {adj_sent:+.2f})"
                current = 0.0
            elif combined >= 0.14 and not elevated:
                if current == 0.0:
                    reason = f"WEJŚCIE (wynik łączny {combined:+.2f}, brak szoku GPR)"
                current = 1.0
            elif combined <= -0.18:
                if current > 0.0:
                    reason = f"WYJŚCIE (konsensus spadkowy {combined:+.2f})"
                current = 0.0

            if current != prev_pos:
                trade_log.append(
                    {
                        "row_idx": i,
                        "date": str(df.loc[i, "date_str"]),
                        "action": "KUP / WEJŚCIE" if current > prev_pos else "OCHRONA / WYJŚCIE",
                        "price": round(float(df.loc[i, "price"]), 4),
                        "tech_score": round(tech, 2),
                        "sentiment": round(adj_sent, 2),
                        "gpr_ratio": round(ratio, 2),
                        "reason": reason,
                    }
                )
            pos[i] = current

        return pd.Series(pos, index=df.index), overrides, trade_log

    @staticmethod
    def _simulate_positions(
        prices: pd.Series,
        positions: pd.Series,
        initial_capital: float,
        cost_rate: float,
    ) -> tuple[pd.Series, int, float, float, float]:
        """Symuluje krzywą kapitału z przesunięciem pozycji o 1 dzień i kosztami transakcyjnymi."""
        rets = prices.pct_change().fillna(0.0).values
        exec_pos = positions.shift(1).fillna(positions.iloc[0]).values
        equity = np.zeros(len(prices), dtype=float)
        equity[0] = initial_capital

        trades = 0
        total_fees_pct = 0.0
        entry_equity = initial_capital
        in_trade = exec_pos[0] > 0
        winning_trades = 0
        closed_trades = 0

        for i in range(1, len(prices)):
            turnover = abs(exec_pos[i] - exec_pos[i - 1])
            fee = 0.0
            if turnover > 1e-6:
                trades += 1
                fee = turnover * cost_rate
                total_fees_pct += fee * 100.0
                if exec_pos[i] > exec_pos[i - 1]:
                    in_trade = True
                    entry_equity = equity[i - 1]
                elif in_trade:
                    closed_trades += 1
                    if equity[i - 1] > entry_equity:
                        winning_trades += 1
                    in_trade = False

            day_ret = exec_pos[i] * rets[i] - fee
            equity[i] = max(0.01, equity[i - 1] * (1.0 + day_ret))

        if in_trade and equity[-1] > entry_equity:
            winning_trades += 1
            closed_trades += 1
        elif in_trade:
            closed_trades += 1

        win_rate = (winning_trades / closed_trades * 100.0) if closed_trades > 0 else 0.0
        return pd.Series(equity, index=prices.index), trades, win_rate, total_fees_pct, float(exec_pos.mean())

    @staticmethod
    def _build_daily_sentiment_series(
        date_series: pd.Series,
        news_items: list[NewsItem],
        asset_id: str,
    ) -> pd.Series:
        by_date: dict[str, list[float]] = {}
        for item in news_items:
            if asset_id not in item.asset_tags and "MACRO" not in item.asset_tags and "GEOPOLITICS" not in item.asset_tags:
                continue
            d_str = str(item.published_at)[:10]
            by_date.setdefault(d_str, []).append(float(item.sentiment_score))

        vals = [float(np.mean(by_date[d])) if d in by_date else 0.0 for d in date_series]
        return pd.Series(vals, index=date_series.index).ewm(span=2, adjust=False).mean()

    @staticmethod
    def _build_daily_gpr_series(
        date_series: pd.Series,
        gpr_df: pd.DataFrame | None,
    ) -> tuple[pd.Series, pd.Series]:
        if gpr_df is not None and not gpr_df.empty and "date_str" in gpr_df.columns:
            gpr_map = dict(zip(gpr_df["date_str"], gpr_df["value"]))
            ma_map = dict(zip(gpr_df["date_str"], gpr_df["secondary_value"].fillna(100.0)))
            g_vals: list[float] = []
            m_vals: list[float] = []
            last_g, last_m = 100.0, 100.0
            for d in date_series:
                if d in gpr_map:
                    last_g = float(gpr_map[d])
                    last_m = float(ma_map.get(d, last_m))
                g_vals.append(last_g)
                m_vals.append(last_m)
            return pd.Series(g_vals, index=date_series.index), pd.Series(m_vals, index=date_series.index)
        return (
            pd.Series(100.0, index=date_series.index),
            pd.Series(100.0, index=date_series.index),
        )


def evaluate_recorded_recommendations(
    recommendations: list[Recommendation],
    market_snapshots: dict[str, MarketSnapshot],
    stake_usd: float = 1000.0,
) -> list[dict[str, Any]]:
    """
    Rozlicza rzeczywiste rekomendacje zapisane w bazie SQLite:
    porównuje cenę z momentu wydania rekomendacji z bieżącą ceną rynkową.
    """
    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, str]] = set()

    for rec in recommendations:
        if rec.current_price <= 0:
            continue
        snap = market_snapshots.get(rec.coingecko_id)
        if not snap or snap.price_usd <= 0:
            continue

        # Grupuj unikalne rekomendacje po (dzień+godzina, aktywo, akcja)
        dedup_key = (rec.created_at[:13], rec.symbol, rec.action)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        price_change_pct = ((snap.price_usd - rec.current_price) / rec.current_price) * 100.0
        # Dla KUP/TRZYMAJ zyskujemy na wzroście; dla SPRZEDAJ/WSTRZYMAJ SIĘ zyskujemy względem zakupu na spadku
        if rec.action in {"SILNE KUP", "KUP", "TRZYMAJ"}:
            eff_pct = price_change_pct
        else:
            eff_pct = -price_change_pct

        eff_usd = round(stake_usd * eff_pct / 100.0, 2)
        if eff_pct > 0.05:
            verdict = "Na plus"
        elif eff_pct < -0.05:
            verdict = "Na minus"
        else:
            verdict = "Bez zmian"

        rows.append(
            {
                "Data wydania": rec.created_at[:16].replace("T", " "),
                "Aktywo": rec.symbol,
                "Rekomendacja": f"{rec.action} [BLOKADA]" if rec.protective_override else rec.action,
                "Cena wtedy": round(rec.current_price, 4),
                "Cena teraz": round(snap.price_usd, 4),
                "Ruch rynku (%)": f"{price_change_pct:+.2f}%",
                "Wynik decyzji (%)": f"{eff_pct:+.2f}%",
                f"Wynik (z ${int(stake_usd)})": f"{eff_usd:+.2f} $",
                "Werdykt": verdict,
            }
        )
        if len(rows) >= 25:
            break

    return rows


# ==============================================================================
# BACKTESTING WIELOAKTYWOWY (PORTFELOWY) + REBALANSOWANIE + WALK-FORWARD
# ==============================================================================
@dataclass
class WalkForwardFold:
    """Wynik jednego kroczącego okna walidacji poza próbą (Walk-Forward Out-of-Sample)."""
    fold_label: str
    date_range: str
    bh_return_pct: float
    rebal_return_pct: float
    ai_return_pct: float
    bh_sharpe: float
    ai_sharpe: float
    ai_max_dd_pct: float
    ai_beats_bh: bool


@dataclass
class PortfolioBacktestResult:
    """Wynik symulacji całego wieloaktywowego portfela + zewnętrznych benchmarków rynkowych."""
    assets_included: list[str]
    safe_haven_asset: str
    equity_df: pd.DataFrame
    reports: list[PerformanceReport] = field(default_factory=list)
    benchmark_reports: list[PerformanceReport] = field(default_factory=list)
    capm_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    walk_forward_folds: list[WalkForwardFold] = field(default_factory=list)
    avg_safe_haven_share_pct: float = 0.0
    gpr_rotations_count: int = 0


@dataclass
class StressTestResult:
    """Wynik kontrolowanego stress-testu krachu rynkowego (-40% Flash Crash + szok GPR)."""
    scenario_name: str
    crash_pct: float
    initial_capital: float
    equity_df: pd.DataFrame
    reports: list[PerformanceReport] = field(default_factory=list)
    saved_capital_usd: float = 0.0
    dd_reduction_pp: float = 0.0
    ai_reaction_days: int = 0
    override_triggered: bool = False


class PortfolioBacktestSimulator:
    """
    Symuluje cały portfel kryptowalut (np. BTC + ETH + SOL + LINK + Safe Haven) porównując:
      1. Portfel Buy & Hold (bez rebalansowania),
      2. Portfel Rebalansowany co 30 dni (MPT),
      3. Portfel Hybrydowy AI (dynamiczna rotacja ryzykownych pozycji do USDT lub PAXG
         podczas sygnałów spadkowych oraz Blokad Ochronnych GPR).
    Dodatkowo wyznacza CAPM Beta/Treynor/Alfę Jensena (vs BTC) oraz 3-oknowy Walk-Forward.
    """

    def __init__(self, decision_config: DecisionConfig | None = None):
        self.decision_config = decision_config or DecisionConfig()
        self.single_sim = BacktestSimulator(decision_config=self.decision_config)

    def run_portfolio_backtest(
        self,
        price_histories: dict[str, pd.DataFrame],
        target_weights: dict[str, float],
        news_items: list[NewsItem] | None = None,
        gpr_df: pd.DataFrame | None = None,
        safe_haven_id: str = "tether",
        initial_capital: float = 10_000.0,
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        risk_free_annual: float = RISK_FREE_RATE_ANNUAL,
        rebalance_days: int = 30,
    ) -> PortfolioBacktestResult:
        risky_ids = [cid for cid, w in target_weights.items() if w > 0 and cid not in {"tether", "usd-coin"}]
        if len(risky_ids) < 2:
            return PortfolioBacktestResult(assets_included=risky_ids, safe_haven_asset=safe_haven_id, equity_df=pd.DataFrame())

        # Zbuduj wspólną macierz dziennych cen zamknięcia
        close_series: dict[str, pd.Series] = {}
        ai_signals_map: dict[str, pd.Series] = {}
        gpr_override_total = 0

        for cid in risky_ids:
            hist = price_histories.get(cid)
            if hist is None or len(hist) < 25:
                continue
            daily = self.single_sim.analytical._normalize_to_daily(hist)
            enriched = self.single_sim.analytical.enrich_dataframe(daily).reset_index(drop=True)
            enriched["date_str"] = enriched["timestamp"].dt.strftime("%Y-%m-%d")
            s_idx = pd.to_datetime(enriched["date_str"], utc=True)
            close_series[cid] = pd.Series(enriched["price"].values, index=s_idx)

            # Wyznacz pozycję Hybrydowego Agenta (0 lub 1) dla każdego składnika portfela
            daily_sent = self.single_sim._build_daily_sentiment_series(enriched["date_str"], news_items or [], cid)
            d_gpr, d_gpr_ma = self.single_sim._build_daily_gpr_series(enriched["date_str"], gpr_df)
            enriched["daily_sentiment"] = daily_sent.values
            enriched["gpr"] = d_gpr.values
            enriched["gpr_ma"] = d_gpr_ma.values
            enriched["tech_score"] = self.single_sim._vectorized_tech_scores(enriched)
            pos_series, ov_cnt, _ = self.single_sim._positions_from_hybrid_ai(enriched)
            gpr_override_total += ov_cnt
            ai_signals_map[cid] = pd.Series(pos_series.values, index=s_idx)

        if len(close_series) < 2:
            return PortfolioBacktestResult(assets_included=list(close_series.keys()), safe_haven_asset=safe_haven_id, equity_df=pd.DataFrame())

        prices_df = pd.DataFrame(close_series).dropna().sort_index()
        if len(prices_df) < 20:
            return PortfolioBacktestResult(assets_included=list(close_series.keys()), safe_haven_asset=safe_haven_id, equity_df=pd.DataFrame())

        # Opcjonalna bezpieczna przystań (PAXG ma własne notowania; USDT = zwrot 0%)
        if safe_haven_id == "pax-gold" and safe_haven_id in price_histories and not price_histories[safe_haven_id].empty:
            sh_daily = self.single_sim.analytical._normalize_to_daily(price_histories[safe_haven_id])
            sh_idx = pd.to_datetime(sh_daily["timestamp"].dt.strftime("%Y-%m-%d"), utc=True)
            sh_prices = pd.Series(sh_daily["price"].values, index=sh_idx).reindex(prices_df.index).ffill().bfill()
            sh_rets = sh_prices.pct_change().fillna(0.0).values
        else:
            sh_rets = np.zeros(len(prices_df), dtype=float)

        rets_df = prices_df.pct_change().fillna(0.0)
        assets = list(prices_df.columns)
        w_raw = np.array([max(0.0, float(target_weights.get(c, 0.0))) for c in assets], dtype=float)
        base_w = w_raw / max(1e-9, w_raw.sum())
        cost_rate = (fee_bps + slippage_bps) / 10_000.0

        n = len(prices_df)
        eq_bh = np.zeros(n)
        eq_rebal = np.zeros(n)
        eq_ai = np.zeros(n)
        safe_share_hist = np.zeros(n)
        eq_bh[0] = eq_rebal[0] = eq_ai[0] = initial_capital

        # 1. Buy & Hold (wagi dryfują z rynkiem)
        bh_alloc = initial_capital * base_w.copy()
        for t in range(1, n):
            bh_alloc = bh_alloc * (1.0 + rets_df.iloc[t].values)
            eq_bh[t] = float(bh_alloc.sum())

        # 2. Rebalansowany co rebalance_days (MPT)
        reb_w = base_w.copy()
        reb_trades = 0
        reb_fees = 0.0
        for t in range(1, n):
            day_r = rets_df.iloc[t].values
            gross = float(np.dot(reb_w, day_r))
            fee = 0.0
            reb_w = reb_w * (1.0 + day_r)
            reb_w = reb_w / max(1e-9, reb_w.sum())
            if t % rebalance_days == 0:
                turnover = float(np.sum(np.abs(base_w - reb_w))) / 2.0
                if turnover > 0.01:
                    fee = turnover * cost_rate
                    reb_trades += 1
                    reb_fees += fee * 100.0
                    reb_w = base_w.copy()
            eq_rebal[t] = max(0.01, eq_rebal[t - 1] * (1.0 + gross - fee))

        # 3. Hybrydowy Portfel AI (rotacja wygaszonych składników do Safe Haven, z przesunięciem t-1
        #    i naturalnym dryfem wag między zmianami sygnału — zero ukrytego darmowego rebalansowania!)
        sig_df = pd.DataFrame({c: ai_signals_map[c].reindex(prices_df.index).ffill().fillna(1.0) for c in assets})
        curr_w = base_w.copy()
        curr_sh = 0.0
        prev_mask = np.ones(len(assets), dtype=float)
        ai_trades = 0
        ai_fees = 0.0
        for t in range(1, n):
            # Sygnały podjęte na zamknięciu dnia t-1 (zero look-ahead bias)
            active_mask = (sig_df.iloc[t - 1].values >= 0.5).astype(float)
            fee = 0.0

            if not np.array_equal(active_mask, prev_mask):
                next_w = curr_w.copy()
                pre_exit_sh = float(curr_sh)
                next_sh = float(curr_sh)

                exiting = (prev_mask > 0.5) & (active_mask < 0.5)
                if np.any(exiting):
                    next_sh += float(next_w[exiting].sum())
                    next_w[exiting] = 0.0

                entering = (prev_mask < 0.5) & (active_mask > 0.5)
                # Budżet ponownego wejścia pochodzi wyłącznie z istniejącej wcześniej puli Safe Haven (pre_exit_sh),
                # aby jednoczesne wyjście innego aktywa tego samego dnia nie oddawało jego bufora ochronnego.
                if np.any(entering) and pre_exit_sh > 1e-9:
                    prev_inactive = prev_mask < 0.5
                    denom = float(base_w[prev_inactive].sum())
                    if denom > 1e-9:
                        alloc_frac = min(1.0, float(base_w[entering].sum()) / denom)
                        budget = pre_exit_sh * alloc_frac
                        enter_base_sum = float(base_w[entering].sum())
                        next_w[entering] = budget * (base_w[entering] / max(1e-9, enter_base_sum))
                        next_sh = max(0.0, next_sh - budget)

                tot_norm = max(1e-9, float(next_w.sum()) + next_sh)
                next_w = next_w / tot_norm
                next_sh = next_sh / tot_norm

                turnover = (float(np.sum(np.abs(next_w - curr_w))) + abs(next_sh - curr_sh)) / 2.0
                if turnover > 0.01:
                    fee = turnover * cost_rate
                    ai_trades += 1
                    ai_fees += fee * 100.0
                curr_w = next_w
                curr_sh = next_sh
                prev_mask = active_mask

            day_r = rets_df.iloc[t].values
            port_r = float(np.dot(curr_w, day_r)) + curr_sh * sh_rets[t] - fee
            eq_ai[t] = max(0.01, eq_ai[t - 1] * (1.0 + port_r))

            # Naturalny dryf wag po zwrotach dnia t (spójny z Buy & Hold — brak sztucznej przewagi rebalansu)
            drifted_w = curr_w * (1.0 + day_r)
            drifted_sh = curr_sh * (1.0 + sh_rets[t])
            tot_drifted = max(1e-9, float(drifted_w.sum()) + drifted_sh)
            curr_w = drifted_w / tot_drifted
            curr_sh = drifted_sh / tot_drifted
            safe_share_hist[t] = curr_sh * 100.0

        # 4. Zewnętrzne benchmarki rynkowe (zalecenie metodologiczne: porównanie z rynkiem i 60/40)
        # 4a. Benchmark: Bitcoin (BTC) Buy & Hold
        if "bitcoin" in rets_df.columns:
            btc_r_arr = rets_df["bitcoin"].values
        elif "bitcoin" in price_histories and not price_histories["bitcoin"].empty:
            b_daily = self.single_sim.analytical._normalize_to_daily(price_histories["bitcoin"])
            b_idx = pd.to_datetime(b_daily["timestamp"].dt.strftime("%Y-%m-%d"), utc=True)
            b_prices = pd.Series(b_daily["price"].values, index=b_idx).reindex(prices_df.index).ffill().bfill()
            btc_r_arr = b_prices.pct_change().fillna(0.0).values
        else:
            btc_r_arr = rets_df.mean(axis=1).values

        eq_btc = np.zeros(n, dtype=float)
        eq_btc[0] = initial_capital
        for t in range(1, n):
            eq_btc[t] = max(0.01, eq_btc[t - 1] * (1.0 + float(btc_r_arr[t])))

        # 4b. Benchmark: Portfel Defensywny 60/40 (60% koszyk krypto / 40% Safe Haven, rebalans 30D)
        eq_60_40 = np.zeros(n, dtype=float)
        eq_60_40[0] = initial_capital
        w60_risky = base_w * 0.60
        w60_sh = 0.40
        t60_trades = 0
        t60_fees = 0.0
        for t in range(1, n):
            day_r = rets_df.iloc[t].values
            gross = float(np.dot(w60_risky, day_r)) + w60_sh * sh_rets[t]
            fee = 0.0
            w60_risky = w60_risky * (1.0 + day_r)
            w60_sh = w60_sh * (1.0 + sh_rets[t])
            tot_w = max(1e-9, float(w60_risky.sum()) + w60_sh)
            w60_risky = w60_risky / tot_w
            w60_sh = w60_sh / tot_w
            if t % rebalance_days == 0:
                target_r = base_w * 0.60
                turnover = (float(np.sum(np.abs(target_r - w60_risky))) + abs(0.40 - w60_sh)) / 2.0
                if turnover > 0.01:
                    fee = turnover * cost_rate
                    t60_trades += 1
                    t60_fees += fee * 100.0
                    w60_risky = target_r
                    w60_sh = 0.40
            eq_60_40[t] = max(0.01, eq_60_40[t - 1] * (1.0 + gross - fee))

        # 4c. Benchmark: Złoto on-chain (PAXG Buy & Hold), jeśli dostępne w historii
        eq_paxg = None
        if "pax-gold" in price_histories and price_histories["pax-gold"] is not None and not price_histories["pax-gold"].empty:
            p_daily = self.single_sim.analytical._normalize_to_daily(price_histories["pax-gold"])
            p_idx = pd.to_datetime(p_daily["timestamp"].dt.strftime("%Y-%m-%d"), utc=True)
            p_prices = pd.Series(p_daily["price"].values, index=p_idx).reindex(prices_df.index).ffill().bfill()
            if p_prices.notna().all() and float(p_prices.iloc[0]) > 0:
                eq_paxg = (p_prices.values / float(p_prices.iloc[0])) * initial_capital

        # 4d. Benchmark TradFi: S&P 500 (^GSPC — weekendy dziedziczą piątkowe zamknięcie, bez look-ahead)
        eq_sp500 = None
        sp_trading_eq_port: pd.Series | None = None
        sp_trading_idx: pd.DatetimeIndex | None = None
        sp_raw_ser: pd.Series | None = None
        if "sp500" in price_histories and price_histories["sp500"] is not None and not price_histories["sp500"].empty:
            sp_daily = self.single_sim.analytical._normalize_to_daily(price_histories["sp500"])
            if not sp_daily.empty:
                sp_idx = pd.to_datetime(sp_daily["timestamp"].dt.strftime("%Y-%m-%d"), utc=True)
                sp_ser = pd.Series(sp_daily["price"].values, index=sp_idx).groupby(level=0).last().sort_index()
                sp_prices = sp_ser.reindex(sp_ser.index.union(prices_df.index)).sort_index().ffill().reindex(prices_df.index).bfill()
                if sp_prices.notna().all() and float(sp_prices.iloc[0]) > 0:
                    eq_sp500 = (sp_prices.values / float(sp_prices.iloc[0])) * initial_capital
                    sp_in_win = sp_ser.loc[(sp_ser.index >= prices_df.index.min()) & (sp_ser.index <= prices_df.index.max())]
                    if len(sp_in_win) >= 5 and len(sp_in_win) < len(prices_df.index) * 0.85:
                        sp_trading_eq_port = pd.Series((sp_in_win.values / float(sp_in_win.iloc[0])) * initial_capital)
                        sp_trading_idx = sp_in_win.index
                        sp_raw_ser = sp_in_win

        eq_dict: dict[str, Any] = {
            "timestamp": prices_df.index,
            "buy_and_hold": np.round(eq_bh, 2),
            "rebalanced_mpt": np.round(eq_rebal, 2),
            "hybrid_ai_portfolio": np.round(eq_ai, 2),
            "benchmark_btc": np.round(eq_btc, 2),
            "benchmark_60_40": np.round(eq_60_40, 2),
            "safe_haven_share_pct": np.round(safe_share_hist, 1),
        }
        if eq_paxg is not None:
            eq_dict["benchmark_paxg"] = np.round(eq_paxg, 2)
        if eq_sp500 is not None:
            eq_dict["benchmark_sp500"] = np.round(eq_sp500, 2)
        equity_df = pd.DataFrame(eq_dict)

        m_al = equity_df["benchmark_btc"].pct_change().iloc[1:].reset_index(drop=True)
        pos_ai_risky = pd.Series(1.0 - safe_share_hist / 100.0)
        reports = [
            evaluate_strategy_performance("Portfel Buy & Hold", equity_df["buy_and_hold"], None, 0, 0.0, 0, 0.0, risk_free_annual, benchmark_returns=m_al),
            evaluate_strategy_performance(f"Portfel MPT (rebalans {rebalance_days}D)", equity_df["rebalanced_mpt"], None, reb_trades, 0.0, 0, reb_fees, risk_free_annual, benchmark_returns=m_al),
            evaluate_strategy_performance("Portfel Hybrydowy AI (Rotacja Safe Haven)", equity_df["hybrid_ai_portfolio"], pos_ai_risky, ai_trades, 0.0, gpr_override_total, ai_fees, risk_free_annual, benchmark_returns=m_al),
        ]

        benchmark_reports = [
            evaluate_strategy_performance("Benchmark: Bitcoin (BTC) Buy & Hold", equity_df["benchmark_btc"], None, 0, 0.0, 0, 0.0, risk_free_annual, benchmark_returns=m_al),
            evaluate_strategy_performance("Benchmark: Portfel 60/40 (Krypto/Safe Haven)", equity_df["benchmark_60_40"], pd.Series(np.full(n, 0.6)), t60_trades, 0.0, 0, t60_fees, risk_free_annual, benchmark_returns=m_al),
        ]
        bench_col_pairs: list[tuple[PerformanceReport, str]] = [
            (benchmark_reports[0], "benchmark_btc"),
            (benchmark_reports[1], "benchmark_60_40"),
        ]
        if "benchmark_sp500" in equity_df.columns:
            rep_sp = evaluate_strategy_performance("Benchmark: S&P 500 (TradFi)", equity_df["benchmark_sp500"], None, 0, 0.0, 0, 0.0, risk_free_annual, benchmark_returns=m_al)
            if sp_trading_eq_port is not None:
                # Rzeczywiste 252 dni sesyjne/rok dla zmienności, Sharpe, Sortino i VaR/CVaR (zero rozmycia weekendami)
                tr_sp = evaluate_strategy_performance("Benchmark: S&P 500 (TradFi)", sp_trading_eq_port, None, 0, 0.0, 0, 0.0, risk_free_annual, periods_per_year=252)
                rep_sp.annualized_volatility_pct = tr_sp.annualized_volatility_pct
                rep_sp.sharpe_ratio = tr_sp.sharpe_ratio
                rep_sp.sortino_ratio = tr_sp.sortino_ratio
                rep_sp.var_95_daily_pct = tr_sp.var_95_daily_pct
                rep_sp.cvar_95_daily_pct = tr_sp.cvar_95_daily_pct
            benchmark_reports.append(rep_sp)
            bench_col_pairs.append((rep_sp, "benchmark_sp500"))
        if "benchmark_paxg" in equity_df.columns:
            rep_px = evaluate_strategy_performance("Benchmark: Złoto on-chain (PAXG)", equity_df["benchmark_paxg"], None, 0, 0.0, 0, 0.0, risk_free_annual, benchmark_returns=m_al)
            benchmark_reports.append(rep_px)
            bench_col_pairs.append((rep_px, "benchmark_paxg"))

        # Miary CAPM względem benchmarku BTC dla wszystkich strategii i benchmarków (Górka, 2025)
        capm_metrics: dict[str, dict[str, float]] = {}
        var_m = float(m_al.var(ddof=1)) if len(m_al) >= 2 else 0.0
        rm_ann = float(m_al.mean()) * 365.0 if len(m_al) >= 1 else 0.0
        btc_by_ts = pd.Series(eq_btc, index=prices_df.index)
        capm_pairs = list(zip(reports, ["buy_and_hold", "rebalanced_mpt", "hybrid_ai_portfolio"])) + bench_col_pairs

        for rep, col_name in capm_pairs:
            if col_name == "benchmark_sp500" and sp_trading_idx is not None and sp_raw_ser is not None and len(sp_trading_idx) >= 10:
                # Wspólne dni sesyjne (252/rok): BTC między sesjami wchłania weekend, a S&P 500 nie ma sztucznych zer
                p_tr = sp_raw_ser.pct_change().iloc[1:].reset_index(drop=True)
                m_tr = btc_by_ts.reindex(sp_trading_idx).ffill().pct_change().iloc[1:].reset_index(drop=True)
                var_m_tr = float(m_tr.var(ddof=1)) if len(m_tr) >= 2 else 0.0
                beta = float(p_tr.cov(m_tr) / var_m_tr) if var_m_tr > 1e-12 else 0.0
                rp_ann = float(p_tr.mean()) * 252.0
                rm_ann_tr = float(m_tr.mean()) * 252.0
                treynor = ((rp_ann - risk_free_annual) / beta) if abs(beta) > 0.05 else 0.0
                alpha_pct = (rp_ann - (risk_free_annual + beta * (rm_ann_tr - risk_free_annual))) * 100.0
            else:
                p_al = equity_df[col_name].pct_change().iloc[1:].reset_index(drop=True)
                beta = float(p_al.cov(m_al) / var_m) if var_m > 1e-12 else 0.0
                rp_ann = float(p_al.mean()) * 365.0
                treynor = ((rp_ann - risk_free_annual) / beta) if abs(beta) > 0.05 else 0.0
                alpha_pct = (rp_ann - (risk_free_annual + beta * (rm_ann - risk_free_annual))) * 100.0
            capm_metrics[rep.strategy_name] = {
                "beta": round(beta, 3),
                "treynor": round(treynor, 3),
                "alpha_pct": round(alpha_pct, 2),
            }

        # Walidacja krocząca Walk-Forward (3 kolejne okna Out-of-Sample)
        folds: list[WalkForwardFold] = []
        n_folds = 3
        fold_len = max(10, n // n_folds)
        for f_idx in range(n_folds):
            s_i = f_idx * fold_len
            e_i = n if f_idx == n_folds - 1 else min(n, (f_idx + 1) * fold_len)
            if e_i - s_i < 8:
                continue
            sub = equity_df.iloc[s_i:e_i].reset_index(drop=True)
            r_bh = evaluate_strategy_performance("BH", sub["buy_and_hold"], None, 0, 0.0, 0, 0.0, risk_free_annual)
            r_rb = evaluate_strategy_performance("RB", sub["rebalanced_mpt"], None, 0, 0.0, 0, 0.0, risk_free_annual)
            r_ai = evaluate_strategy_performance("AI", sub["hybrid_ai_portfolio"], None, 0, 0.0, 0, 0.0, risk_free_annual)
            d_start = sub["timestamp"].iloc[0].strftime("%Y-%m-%d")
            d_end = sub["timestamp"].iloc[-1].strftime("%Y-%m-%d")
            folds.append(
                WalkForwardFold(
                    fold_label=f"Okno {f_idx + 1} (OOS)",
                    date_range=f"{d_start} → {d_end}",
                    bh_return_pct=r_bh.total_return_pct,
                    rebal_return_pct=r_rb.total_return_pct,
                    ai_return_pct=r_ai.total_return_pct,
                    bh_sharpe=r_bh.sharpe_ratio,
                    ai_sharpe=r_ai.sharpe_ratio,
                    ai_max_dd_pct=r_ai.max_drawdown_pct,
                    ai_beats_bh=r_ai.total_return_pct >= r_bh.total_return_pct,
                )
            )

        return PortfolioBacktestResult(
            assets_included=assets,
            safe_haven_asset=safe_haven_id,
            equity_df=equity_df,
            reports=reports,
            benchmark_reports=benchmark_reports,
            capm_metrics=capm_metrics,
            walk_forward_folds=folds,
            avg_safe_haven_share_pct=round(float(np.mean(safe_share_hist[1:])), 1) if n > 1 else 0.0,
            gpr_rotations_count=gpr_override_total,
        )


def run_black_swan_stress_test(
    decision_config: DecisionConfig | None = None,
    initial_capital: float = 10_000.0,
    crash_pct: float = -40.0,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> StressTestResult:
    """
    Kontrolowany stress-test odporności systemu na zdarzenie typu „Czarny Łabędź” (Taleb, 2007):
    - Dni 0–49: stabilna hossa (+24%, wskaźniki techniczne wyraźnie wzrostowe),
    - Dzień 50: nagły szok geopolityczny (skok GPR do 185 pkt = 1.85x MA30 + silnie negatywny news -0.78),
    - Dni 51–62: gwałtowny krach cenowy o zadaną skalę (domyślnie -40% Flash Crash),
    - Dni 63–89: częściowa stabilizacja rynku.
    Weryfikuje (bez look-ahead bias!), o ile szybciej i skuteczniej Blokada Ochronna Agenta AI
    ogranicza Max Drawdown względem strategii Buy & Hold oraz czystej analizy technicznej.
    """
    days = 90
    crash_start = 50
    crash_len = 12
    dates = pd.date_range("2026-01-01", periods=days, freq="D", tz="UTC")

    rng = np.random.default_rng(42)
    prices = np.zeros(days, dtype=float)
    prices[0] = 80_000.0

    # 1. Hossa (dni 1..50)
    for i in range(1, crash_start + 1):
        prices[i] = prices[i - 1] * (1.0 + 0.0045 + float(rng.normal(0.0, 0.004)))

    # 2. Krach (dni 51..62) rozłożony geometrycznie na 12 dni
    target_mult = max(0.20, 1.0 + crash_pct / 100.0)
    daily_drop = target_mult ** (1.0 / crash_len) - 1.0
    for i in range(crash_start + 1, crash_start + crash_len + 1):
        prices[i] = prices[i - 1] * (1.0 + daily_drop)

    # 3. Stabilizacja / lekkie odbicie (dni 63..89)
    for i in range(crash_start + crash_len + 1, days):
        prices[i] = prices[i - 1] * (1.0 + 0.001 + float(rng.normal(0.0, 0.008)))

    price_df = pd.DataFrame({
        "timestamp": dates,
        "open": np.concatenate([[prices[0]], prices[:-1]]),
        "high": prices * 1.015,
        "low": prices * 0.985,
        "price": prices,
        "volume": np.full(days, 25_000_000_000.0),
    })

    # Szok GPR dokładnie w dniu 50–56 (przed główną falą spadków z dni 51–62!)
    gpr_vals = np.full(days, 100.0)
    gpr_vals[crash_start:crash_start + 7] = [185.0, 192.0, 178.0, 168.0, 155.0, 142.0, 130.0]
    gpr_df = pd.DataFrame({
        "date_str": dates.strftime("%Y-%m-%d"),
        "value": gpr_vals,
        "secondary_value": np.full(days, 100.0),
    })

    shock_news = [
        NewsItem(
            title="BREAKING: Major geopolitical conflict escalation and emergency crypto sanctions announced",
            url="https://stress.test/black-swan-1",
            source="StressTest/Geopolitics",
            source_type="GEOPOLITICS",
            published_at=dates[crash_start].isoformat(),
            asset_tags=["bitcoin", "GEOPOLITICS", "MACRO"],
            sentiment_score=-0.78,
            sentiment_label="NEGATIVE",
            gpr_adjusted_score=-0.95,
            is_geopolitical=True,
        ),
        NewsItem(
            title="Global liquidity shock triggers widespread panic across digital asset exchanges",
            url="https://stress.test/black-swan-2",
            source="StressTest/Macro",
            source_type="MACRO",
            published_at=dates[crash_start + 1].isoformat(),
            asset_tags=["bitcoin", "GEOPOLITICS", "MACRO"],
            sentiment_score=-0.72,
            sentiment_label="NEGATIVE",
            gpr_adjusted_score=-0.90,
            is_geopolitical=True,
        ),
    ]

    sim = BacktestSimulator(decision_config=decision_config or DecisionConfig())
    bt = sim.run_comparison(
        asset_id="bitcoin",
        symbol="BTC (Stress-Test)",
        price_df=price_df,
        news_items=shock_news,
        gpr_df=gpr_df,
        initial_capital=initial_capital,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
    )

    r_bh, _, r_ai = bt.reports[0], bt.reports[1], bt.reports[2]
    final_bh = float(bt.equity_df["buy_and_hold"].iloc[-1])
    final_ai = float(bt.equity_df["hybrid_ai_agent"].iloc[-1])
    saved_usd = round(final_ai - final_bh, 2)
    dd_red = round(abs(r_bh.max_drawdown_pct) - abs(r_ai.max_drawdown_pct), 2)

    # Sprawdź ile dni po dniu 50 Agent zszedł do pozycji 0 (Safe Haven)
    ai_pos = bt.equity_df["ai_position"].values
    reaction_days = 0
    for offset in range(0, crash_len + 1):
        if crash_start + offset < len(ai_pos) and ai_pos[crash_start + offset] < 0.5:
            reaction_days = offset
            break

    return StressTestResult(
        scenario_name=f"Szok geopolityczny (GPR 1.85x) + Flash Crash {crash_pct:.0f}%",
        crash_pct=crash_pct,
        initial_capital=initial_capital,
        equity_df=bt.equity_df,
        reports=bt.reports,
        saved_capital_usd=saved_usd,
        dd_reduction_pp=dd_red,
        ai_reaction_days=reaction_days,
        override_triggered=r_ai.protective_overrides > 0,
    )
