"""
Silnik symulatora zakupów testowych (Paper Trading & Counterfactual Tracker):
Pozwala użytkownikowi zapisać wirtualny zakup dowolnej kwoty/ilości aktywa (na dziś lub na datę historyczną)
i śledzić równolegle dwa scenariusze po kosztach transakcyjnych (zero look-ahead bias):
  1. Bez stosowania rekomendacji Agenta (Buy & Hold),
  2. Z zastosowaniem rekomendacji Hybrydowego Agenta AI (wejścia/wyjścia + Blokada Ochronna GPR).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core.models import DecisionConfig, MarketSnapshot, NewsItem, Recommendation
from testing.simulator import BacktestSimulator


@dataclass
class PaperPositionEvaluation:
    """Rozliczenie pojedynczej testowej pozycji użytkownika: bez AI vs z rekomendacjami AI."""
    pos_id: int
    coingecko_id: str
    symbol: str
    name: str
    entry_date: str
    entry_price: float
    current_price: float
    amount_usd: float
    quantity: float
    days_held: int
    bh_value_usd: float
    bh_pnl_usd: float
    bh_pnl_pct: float
    ai_value_usd: float
    ai_pnl_usd: float
    ai_pnl_pct: float
    ai_vs_bh_usd: float
    ai_vs_bh_pct: float
    ai_trades_count: int
    ai_protections_count: int
    current_signal: str
    protective_override: bool
    notes: str = ""
    ai_actions_log: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PaperPortfolioEvaluation:
    """Zbiorcze rozliczenie całego portfela testowego (Paper Trading)."""
    positions: list[PaperPositionEvaluation] = field(default_factory=list)
    equity_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    total_invested_usd: float = 0.0
    total_bh_value_usd: float = 0.0
    total_bh_pnl_usd: float = 0.0
    total_bh_pnl_pct: float = 0.0
    total_ai_value_usd: float = 0.0
    total_ai_pnl_usd: float = 0.0
    total_ai_pnl_pct: float = 0.0
    net_ai_vs_bh_usd: float = 0.0
    net_ai_vs_bh_pct: float = 0.0


def lookup_price_on_date(
    price_df: pd.DataFrame | None,
    target_date: str,
    fallback_price: float = 0.0,
) -> tuple[float, str]:
    """Zwraca historyczną cenę zamknięcia z najbliższego dnia <= target_date (lub fallback_price)."""
    if price_df is None or price_df.empty or "price" not in price_df.columns:
        return float(fallback_price), str(target_date)[:10]

    tmp = price_df.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, format="mixed")
    tmp = tmp.sort_values("timestamp")
    tmp["date_str"] = tmp["timestamp"].dt.strftime("%Y-%m-%d")
    target = str(target_date)[:10]

    exact = tmp[tmp["date_str"] == target]
    if not exact.empty:
        return float(exact["price"].iloc[-1]), target

    before = tmp[tmp["date_str"] <= target]
    if not before.empty:
        return float(before["price"].iloc[-1]), str(before["date_str"].iloc[-1])

    return float(tmp["price"].iloc[0]), str(tmp["date_str"].iloc[0])


def evaluate_paper_portfolio(
    paper_positions: list[dict[str, Any]],
    price_histories: dict[str, pd.DataFrame],
    market_snapshots: dict[str, MarketSnapshot],
    latest_recs: dict[str, Recommendation],
    news_items: list[NewsItem] | None = None,
    gpr_df: pd.DataFrame | None = None,
    decision_cfg: DecisionConfig | None = None,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
) -> PaperPortfolioEvaluation:
    """
    Przelicza wszystkie testowe pozycje użytkownika:
    - rozgrzewa wskaźniki (SMA/EMA/RSI/MACD) na pełnej historii przed datą zakupu,
    - symuluje ściśle od entry_date w przód (przesunięcie t-1 -> t, zero look-ahead bias),
    - agreguje dzienną krzywą wartości całego koszyka testowego (Bez AI vs Z AI).
    """
    if not paper_positions:
        return PaperPortfolioEvaluation()

    sim = BacktestSimulator(decision_config=decision_cfg or DecisionConfig())
    cost_rate = (fee_bps + slippage_bps) / 10_000.0

    evals: list[PaperPositionEvaluation] = []
    daily_bh_series: list[pd.Series] = []
    daily_ai_series: list[pd.Series] = []
    daily_inv_series: list[pd.Series] = []

    for pos in paper_positions:
        pos_id = int(pos["id"])
        cid = str(pos["coingecko_id"])
        sym = str(pos["symbol"])
        name = str(pos["name"])
        amount_usd = float(pos["amount_usd"])
        entry_price = float(pos["entry_price"])
        quantity = float(pos["quantity"]) if float(pos["quantity"]) > 0 else (amount_usd / max(1e-9, entry_price))
        entry_date = str(pos["entry_date"])[:10]
        notes = str(pos.get("notes", ""))

        snap = market_snapshots.get(cid)
        rec = latest_recs.get(cid)
        hist = price_histories.get(cid)

        cur_price = (
            float(snap.price_usd)
            if (snap and snap.price_usd > 0)
            else (float(hist["price"].iloc[-1]) if (hist is not None and not hist.empty) else entry_price)
        )
        cur_sig = rec.action if rec else "Brak sygnału"
        cur_ov = bool(rec.protective_override) if rec else False

        bh_val = round(quantity * cur_price, 2)
        ai_val = bh_val
        days_held = 0
        ai_trades = 0
        ai_protections = 0
        actions_log: list[dict[str, Any]] = []

        if hist is not None and len(hist) >= 5:
            daily = sim.analytical._normalize_to_daily(hist)
            enriched = sim.analytical.enrich_dataframe(daily).reset_index(drop=True)
            enriched["date_str"] = enriched["timestamp"].dt.strftime("%Y-%m-%d")

            # Rozgrzane sygnały dzienne na pełnym szeregu historycznym
            d_sent = sim._build_daily_sentiment_series(enriched["date_str"], news_items or [], cid)
            d_gpr, d_gpr_ma = sim._build_daily_gpr_series(enriched["date_str"], gpr_df)
            enriched["daily_sentiment"] = d_sent.values
            enriched["gpr"] = d_gpr.values
            enriched["gpr_ma"] = d_gpr_ma.values
            enriched["tech_score"] = sim._vectorized_tech_scores(enriched)

            # Wytnij okres od daty zakupu użytkownika w przód
            sub = enriched[enriched["date_str"] >= entry_date].reset_index(drop=True)
            if len(sub) >= 2:
                days_held = len(sub) - 1
                pos_series, _, full_log = sim._positions_from_hybrid_ai(enriched)
                sub_pos = pos_series.iloc[len(enriched) - len(sub):].reset_index(drop=True)

                # W dniu zakupu inwestor kupuje pozycję (start w pozycji 1.0, wartość = amount_usd)
                prices = sub["price"].values.astype(float)
                prices[0] = entry_price if entry_price > 0 else prices[0]
                if cur_price > 0:
                    prices[-1] = cur_price

                dates_idx = pd.to_datetime(sub["date_str"], utc=True)
                n = len(prices)
                eq_bh = np.zeros(n, dtype=float)
                eq_ai = np.zeros(n, dtype=float)
                eq_bh[0] = eq_ai[0] = amount_usd

                # Rzeczywista ścieżka pozycji od dnia zakupu (przesunięcie sygnału t-1 -> t, zero look-ahead)
                held_flag = 1.0
                for t in range(1, n):
                    day_r = (prices[t] - prices[t - 1]) / max(1e-12, prices[t - 1])
                    eq_bh[t] = max(0.01, eq_bh[t - 1] * (1.0 + day_r))

                    desired = float(sub_pos.iloc[t - 1])
                    fee = 0.0
                    if abs(desired - held_flag) > 0.5:
                        fee = cost_rate
                        ai_trades += 1
                        act_lbl = "KUP / POWRÓT" if desired > 0.5 else "SPRZEDAJ / OCHRONA"
                        # Sprawdź powód w logu dla dnia t-1
                        d_prev = str(sub["date_str"].iloc[t - 1])
                        matched = next((x for x in full_log if x.get("date") == d_prev), None)
                        reason = matched["reason"] if matched else (
                            "Sygnał wzrostowy (Technika + NLP)" if desired > 0.5 else "Sygnał spadkowy / ochrona kapitału"
                        )
                        if desired < 0.5:
                            ai_protections += 1
                        actions_log.append(
                            {
                                "Aktywo": sym,
                                "Data": str(sub["date_str"].iloc[t]),
                                "Akcja Agenta": act_lbl,
                                "Cena": round(float(prices[t - 1]), 4),
                                "Powód": reason,
                            }
                        )
                        held_flag = desired

                    eq_ai[t] = max(0.01, eq_ai[t - 1] * (1.0 + held_flag * day_r - fee))

                bh_val = round(float(eq_bh[-1]), 2)
                ai_val = round(float(eq_ai[-1]), 2)
                daily_bh_series.append(pd.Series(eq_bh, index=dates_idx))
                daily_ai_series.append(pd.Series(eq_ai, index=dates_idx))
                daily_inv_series.append(pd.Series(np.full(n, amount_usd), index=dates_idx))

        bh_pnl_usd = round(bh_val - amount_usd, 2)
        bh_pnl_pct = round((bh_pnl_usd / max(1e-9, amount_usd)) * 100.0, 2)
        ai_pnl_usd = round(ai_val - amount_usd, 2)
        ai_pnl_pct = round((ai_pnl_usd / max(1e-9, amount_usd)) * 100.0, 2)
        diff_usd = round(ai_val - bh_val, 2)
        diff_pct = round(ai_pnl_pct - bh_pnl_pct, 2)

        evals.append(
            PaperPositionEvaluation(
                pos_id=pos_id,
                coingecko_id=cid,
                symbol=sym,
                name=name,
                entry_date=entry_date,
                entry_price=round(entry_price, 6),
                current_price=round(cur_price, 6),
                amount_usd=round(amount_usd, 2),
                quantity=round(quantity, 6),
                days_held=days_held,
                bh_value_usd=bh_val,
                bh_pnl_usd=bh_pnl_usd,
                bh_pnl_pct=bh_pnl_pct,
                ai_value_usd=ai_val,
                ai_pnl_usd=ai_pnl_usd,
                ai_pnl_pct=ai_pnl_pct,
                ai_vs_bh_usd=diff_usd,
                ai_vs_bh_pct=diff_pct,
                ai_trades_count=ai_trades,
                ai_protections_count=ai_protections,
                current_signal=cur_sig,
                protective_override=cur_ov,
                notes=notes,
                ai_actions_log=actions_log,
            )
        )

    # Zbuduj wspólną dzienną krzywą całego portfela testowego
    equity_df = pd.DataFrame()
    if daily_bh_series:
        all_dates = sorted(set().union(*(s.index for s in daily_bh_series)))
        idx = pd.DatetimeIndex(all_dates)
        tot_bh = pd.Series(0.0, index=idx)
        tot_ai = pd.Series(0.0, index=idx)
        tot_inv = pd.Series(0.0, index=idx)
        for s_bh, s_ai, s_inv in zip(daily_bh_series, daily_ai_series, daily_inv_series):
            # Przed dniem zakupu dana pozycja nie wchodzi jeszcze do kapitału (0.0); po zakupie ffill
            tot_bh = tot_bh + s_bh.reindex(idx).ffill().fillna(0.0)
            tot_ai = tot_ai + s_ai.reindex(idx).ffill().fillna(0.0)
            tot_inv = tot_inv + s_inv.reindex(idx).ffill().fillna(0.0)
        equity_df = pd.DataFrame(
            {
                "timestamp": idx,
                "invested_usd": tot_inv.round(2).values,
                "buy_and_hold_usd": tot_bh.round(2).values,
                "with_ai_agent_usd": tot_ai.round(2).values,
            }
        )

    tot_inv_val = round(sum(e.amount_usd for e in evals), 2)
    tot_bh_val = round(sum(e.bh_value_usd for e in evals), 2)
    tot_ai_val = round(sum(e.ai_value_usd for e in evals), 2)
    tot_bh_pnl = round(tot_bh_val - tot_inv_val, 2)
    tot_ai_pnl = round(tot_ai_val - tot_inv_val, 2)
    tot_bh_pct = round((tot_bh_pnl / max(1e-9, tot_inv_val)) * 100.0, 2)
    tot_ai_pct = round((tot_ai_pnl / max(1e-9, tot_inv_val)) * 100.0, 2)
    net_diff_usd = round(tot_ai_val - tot_bh_val, 2)
    net_diff_pct = round(tot_ai_pct - tot_bh_pct, 2)

    return PaperPortfolioEvaluation(
        positions=evals,
        equity_df=equity_df,
        total_invested_usd=tot_inv_val,
        total_bh_value_usd=tot_bh_val,
        total_bh_pnl_usd=tot_bh_pnl,
        total_bh_pnl_pct=tot_bh_pct,
        total_ai_value_usd=tot_ai_val,
        total_ai_pnl_usd=tot_ai_pnl,
        total_ai_pnl_pct=tot_ai_pct,
        net_ai_vs_bh_usd=net_diff_usd,
        net_ai_vs_bh_pct=net_diff_pct,
    )
