"""
Silnik symulatora zakupów testowych (Paper Trading & Counterfactual Tracker):
Pozwala użytkownikowi zapisać wirtualny zakup dowolnej kwoty/ilości aktywa (na dziś lub na datę historyczną)
i śledzić równolegle dwa scenariusze po kosztach transakcyjnych (zero look-ahead bias):
  1. Bez stosowania rekomendacji Agenta (pasywne Buy & Hold),
  2. Z zastosowaniem rekomendacji Hybrydowego Agenta AI w jednym z 3 przejrzystych trybów:
     - `reinvest_full`: po sprzedaży ochronnej 100% kapitału wraca w aktywo przy kolejnym sygnale KUP,
     - `reinvest_dca`: kontrolowany powrót w 2 transzach (50% przy głębokim wyprzedaniu z oznaką
       wyhamowania + 50% przy pełnym sygnale KUP; twardy hamulec GPR; nigdy >100% kapitału — zero Martingale),
     - `protect_only`: jednorazowe wyjście ochronne bez ponownego wejścia (punkt odniesienia).

Dodatkowo wspiera:
- opcjonalne parkowanie wolnej gotówki po sprzedaży w bezpiecznej przystani PAXG (Złoto on-chain) zamiast 0% USDT,
- automatyczne uśrednianie kosztu zakupu (Weighted-Average Cost Basis / DCA), gdy dla jednego aktywa
  użytkownik dodał kilka testowych zakupów po różnych cenach.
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
    ai_reentries_count: int = 0
    ai_exposure_pct: float = 100.0
    ai_state_label: str = "W aktywie (100%)"
    ai_effective_qty: float = 0.0


@dataclass
class PaperPortfolioEvaluation:
    """Zbiorcze rozliczenie całego portfela testowego (Paper Trading)."""
    positions: list[PaperPositionEvaluation] = field(default_factory=list)
    equity_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    asset_dca_summary: list[dict[str, Any]] = field(default_factory=list)
    total_invested_usd: float = 0.0
    total_bh_value_usd: float = 0.0
    total_bh_pnl_usd: float = 0.0
    total_bh_pnl_pct: float = 0.0
    total_ai_value_usd: float = 0.0
    total_ai_pnl_usd: float = 0.0
    total_ai_pnl_pct: float = 0.0
    net_ai_vs_bh_usd: float = 0.0
    net_ai_vs_bh_pct: float = 0.0
    total_reentries: int = 0
    total_protections: int = 0
    reinvestment_mode: str = "reinvest_full"
    park_in_safe_haven: bool = False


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


def _compute_tranched_dca_weights(
    sim: BacktestSimulator,
    enriched: pd.DataFrame,
    start_idx: int,
) -> tuple[list[float], list[str]]:
    """
    Wyznacza dzienną docelową wagę ekspozycji w przedziale [0.0, 0.5, 1.0] od `start_idx` w przód:
    - start w pozycji 1.0 (inwestor właśnie dokonał zakupu),
    - wyjście do 0.0 przy Blokadzie Ochronnej lub konsensusie spadkowym (combined <= -0.18),
    - kontrolowany powrót w 2 transzach (bez zwiększania budżetu > 100%):
        * Transza 1 (0.50): po wyprzedaniu RSI <= 32 z potwierdzoną poprawą histogramu MACD
          i bez szoku GPR / negatywnego sentymentu (adj_sent > -0.25),
        * Transza 2 (1.00): po pełnym sygnale KUP (combined >= 0.14 i brak szoku GPR)
          lub potwierdzeniu odbicia z dodatnim MACD (tech >= 0.05 i macd_hist > 0).
    """
    cfg = sim.decision_config
    w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment)
    w_tech = cfg.weight_technical / w_sum
    w_sent = cfg.weight_sentiment / w_sum

    n = len(enriched)
    weights: list[float] = [1.0] * n
    reasons: list[str] = [""] * n
    current = 1.0

    for i in range(start_idx, n):
        tech = float(enriched.loc[i, "tech_score"])
        raw_sent = float(enriched.loc[i, "daily_sentiment"])
        gpr = float(enriched.loc[i, "gpr"])
        gpr_ma = float(enriched.loc[i, "gpr_ma"])
        ratio, mult, elevated = sim.gpr_engine.compute_multiplier(gpr, gpr_ma)
        adj_sent = sim.gpr_engine.adjust_score(raw_sent, mult, is_geopolitical=elevated)
        if abs(raw_sent) < 1e-6 and not elevated:
            eff_ws = w_sent * 0.30
            eff_wt = 1.0 - eff_ws
            combined = eff_wt * tech + eff_ws * adj_sent
        else:
            combined = w_tech * tech + w_sent * adj_sent

        rsi = float(enriched.loc[i, "rsi"]) if ("rsi" in enriched.columns and pd.notna(enriched.loc[i, "rsi"])) else 50.0
        mh = float(enriched.loc[i, "macd_hist"]) if ("macd_hist" in enriched.columns and pd.notna(enriched.loc[i, "macd_hist"])) else 0.0
        mh_prev = (
            float(enriched.loc[i - 1, "macd_hist"])
            if (i > 0 and "macd_hist" in enriched.columns and pd.notna(enriched.loc[i - 1, "macd_hist"]))
            else mh
        )
        macd_improving = mh > mh_prev

        protective = (
            (tech >= cfg.protective_tech_min and adj_sent <= cfg.protective_sentiment_max)
            or (ratio >= cfg.protective_gpr_ratio and (adj_sent < -0.05 or ratio >= cfg.protective_gpr_ratio * 1.10))
        )

        prev = current
        reason = ""
        if protective:
            current = 0.0
            if prev > 0.0:
                reason = f"BLOKADA OCHRONNA (GPR {ratio:.2f}x, sentyment {adj_sent:+.2f})"
        elif current == 0.0:
            if combined >= 0.14 and not elevated:
                current = 1.0
                reason = f"REINWESTYCJA 100% — pełny sygnał KUP (wynik {combined:+.2f})"
            elif rsi <= 33.0 and macd_improving and adj_sent > -0.25 and not elevated:
                current = 0.5
                reason = f"TRANSZA DCA 1/2 (50%) — wyprzedanie RSI {rsi:.1f} + wyhamowanie MACD"
        elif 0.25 <= current <= 0.75:
            if (combined >= 0.14 or (tech >= 0.05 and mh > 0.0)) and not elevated:
                current = 1.0
                reason = f"TRANSZA DCA 2/2 (100%) — potwierdzenie trendu (wynik {combined:+.2f})"
            elif combined <= -0.26 and not macd_improving:
                current = 0.0
                reason = f"STOP TRANSZY DCA — powrót presji spadkowej (wynik {combined:+.2f})"
        else:  # current == 1.0
            if combined <= -0.18:
                current = 0.0
                reason = f"WYJŚCIE OCHRONNE (konsensus spadkowy {combined:+.2f})"

        weights[i] = current
        reasons[i] = reason

    return weights, reasons


def _build_safe_haven_return_map(safe_haven_df: pd.DataFrame | None) -> dict[str, float]:
    """Mapuje datę (YYYY-MM-DD) -> dzienną stopę zwrotu aktywa bezpiecznej przystani (np. PAXG)."""
    if safe_haven_df is None or len(safe_haven_df) < 2:
        return {}
    tmp = safe_haven_df.copy()
    tmp["timestamp"] = pd.to_datetime(tmp["timestamp"], utc=True, format="mixed")
    daily = (
        tmp.sort_values("timestamp")
        .set_index("timestamp")["price"]
        .astype(float)
        .resample("1D")
        .last()
        .dropna()
    )
    if len(daily) < 2:
        return {}
    rets = daily.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return {ts.strftime("%Y-%m-%d"): float(val) for ts, val in rets.items()}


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
    reinvestment_mode: str = "reinvest_full",
    park_in_safe_haven: bool = False,
    safe_haven_df: pd.DataFrame | None = None,
) -> PaperPortfolioEvaluation:
    """
    Przelicza wszystkie testowe pozycje użytkownika:
    - rozgrzewa wskaźniki (SMA/EMA/RSI/MACD) na pełnej historii przed datą zakupu,
    - symuluje ściśle od entry_date w przód (przesunięcie t-1 -> t, zero look-ahead bias),
    - wspiera tryby reinwestycji (`reinvest_full`, `reinvest_dca`, `protect_only`) oraz
      opcjonalne parkowanie wolnej gotówki w PAXG (Złoto on-chain),
    - agreguje dzienną krzywą wartości całego koszyka testowego oraz zbiorcze uśrednienie DCA per aktywo.
    """
    if not paper_positions:
        return PaperPortfolioEvaluation(
            reinvestment_mode=reinvestment_mode,
            park_in_safe_haven=park_in_safe_haven,
        )

    mode = reinvestment_mode if reinvestment_mode in {"reinvest_full", "reinvest_dca", "protect_only"} else "reinvest_full"
    sim = BacktestSimulator(decision_config=decision_cfg or DecisionConfig())
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    sh_ret_map = _build_safe_haven_return_map(safe_haven_df) if park_in_safe_haven else {}
    use_paxg_park = bool(park_in_safe_haven and sh_ret_map)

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
        ai_reentries = 0
        final_weight = 1.0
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
            sub_mask = enriched["date_str"] >= entry_date
            start_idx = int(np.argmax(sub_mask.values)) if sub_mask.any() else len(enriched)
            sub = enriched.iloc[start_idx:].reset_index(drop=True)

            if len(sub) >= 2:
                days_held = len(sub) - 1
                if mode == "reinvest_dca":
                    full_w, full_reasons = _compute_tranched_dca_weights(sim, enriched, start_idx=start_idx)
                    sub_target_w = full_w[start_idx:]
                    sub_reasons = full_reasons[start_idx:]
                    full_log: list[dict[str, Any]] = []
                else:
                    pos_series, _, full_log = sim._positions_from_hybrid_ai(enriched)
                    sub_target_w = [float(x) for x in pos_series.iloc[start_idx:].tolist()]
                    sub_reasons = [""] * len(sub_target_w)

                prices = sub["price"].values.astype(float)
                prices[0] = entry_price if entry_price > 0 else prices[0]
                if cur_price > 0:
                    prices[-1] = cur_price

                dates_idx = pd.to_datetime(sub["date_str"], utc=True)
                n = len(prices)
                eq_bh = np.zeros(n, dtype=float)
                eq_ai = np.zeros(n, dtype=float)
                eq_bh[0] = eq_ai[0] = amount_usd

                held_w = 1.0
                active_regime = 1.0
                has_exited_once = False

                for t in range(1, n):
                    day_r = (prices[t] - prices[t - 1]) / max(1e-12, prices[t - 1])
                    d_today = str(sub["date_str"].iloc[t])
                    d_prev = str(sub["date_str"].iloc[t - 1])
                    sh_r = sh_ret_map.get(d_today, 0.0) if use_paxg_park else 0.0

                    eq_bh[t] = max(0.01, eq_bh[t - 1] * (1.0 + day_r))

                    desired = float(sub_target_w[t - 1])
                    if mode == "protect_only" and has_exited_once:
                        desired = 0.0

                    fee = 0.0
                    if abs(desired - active_regime) > 0.05:
                        turnover = abs(desired - held_w)
                        fee = turnover * cost_rate * (1.35 if use_paxg_park else 1.0)
                        ai_trades += 1
                        exec_price = float(prices[t - 1])
                        cap_before = float(eq_ai[t - 1])

                        if desired > active_regime:
                            ai_reentries += 1
                            if desired >= 0.95 and active_regime > 0.1:
                                act_lbl = "DOKUP · TRANSZA 100%"
                            elif desired < 0.95:
                                act_lbl = "KUP · TRANSZA DCA 50%"
                            else:
                                act_lbl = "KUP / REINWESTYCJA"
                            reason = sub_reasons[t - 1] or next(
                                (x["reason"] for x in full_log if x.get("date") == d_prev),
                                "Sygnał wzrostowy (Technika + NLP) — reinwestycja kapitału",
                            )
                            bought_qty = round((cap_before * desired) / max(1e-9, exec_price), 5)
                            detail_qty = f"Łącznie {bought_qty:,.5f} {sym}"
                        else:
                            ai_protections += 1
                            has_exited_once = True
                            act_lbl = "SPRZEDAJ → PAXG" if use_paxg_park else "SPRZEDAJ / OCHRONA"
                            reason = sub_reasons[t - 1] or next(
                                (x["reason"] for x in full_log if x.get("date") == d_prev),
                                "Sygnał spadkowy / ochrona kapitału",
                            )
                            detail_qty = f"Zabezpieczono ${cap_before:,.2f}"

                        actions_log.append(
                            {
                                "Aktywo": sym,
                                "Data": d_today,
                                "Akcja Agenta": act_lbl,
                                "Cena": round(exec_price, 4),
                                "Ekspozycja": f"{int(round(desired * 100))}%",
                                "Kapitał / Ilość": detail_qty,
                                "Powód": reason,
                                "equity_at_action": round(cap_before, 2),
                            }
                        )
                        held_w = desired
                        active_regime = desired

                    port_r = held_w * day_r + (1.0 - held_w) * sh_r - fee
                    eq_ai[t] = max(0.01, eq_ai[t - 1] * (1.0 + port_r))

                    # Naturalny dryf częściowej ekspozycji (np. transza 50% DCA bez sztucznego dziennego rebalansowania)
                    if 0.0 < held_w < 1.0:
                        risky_after = held_w * (1.0 + day_r)
                        safe_after = (1.0 - held_w) * (1.0 + sh_r)
                        tot_after = max(1e-12, risky_after + safe_after)
                        held_w = risky_after / tot_after

                final_weight = held_w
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

        exp_pct = round(final_weight * 100.0, 0)
        if exp_pct >= 95:
            state_lbl = "W aktywie (100%)"
        elif exp_pct >= 40:
            state_lbl = f"Transza DCA ({int(exp_pct)}%)"
        else:
            if mode == "protect_only":
                state_lbl = "W PAXG (bez powrotu)" if use_paxg_park else "W gotówce (bez powrotu)"
            else:
                state_lbl = "W PAXG — czeka na KUP" if use_paxg_park else "W gotówce — czeka na KUP"

        eff_qty = round(ai_val / max(1e-9, cur_price), 6) if cur_price > 0 else quantity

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
                ai_reentries_count=ai_reentries,
                ai_exposure_pct=exp_pct,
                ai_state_label=state_lbl,
                ai_effective_qty=eff_qty,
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

    # Zbiorcze uśrednienie kosztu zakupu (Weighted-Average Cost Basis / DCA) per aktywo
    by_asset: dict[str, list[PaperPositionEvaluation]] = {}
    for e in evals:
        by_asset.setdefault(e.coingecko_id, []).append(e)

    dca_summary: list[dict[str, Any]] = []
    for cid, grp in by_asset.items():
        tot_inv_a = sum(x.amount_usd for x in grp)
        tot_qty_a = sum(x.quantity for x in grp)
        avg_buy_a = tot_inv_a / max(1e-9, tot_qty_a)
        cur_p_a = grp[-1].current_price
        bh_v_a = sum(x.bh_value_usd for x in grp)
        ai_v_a = sum(x.ai_value_usd for x in grp)
        ai_qty_a = sum(x.ai_effective_qty for x in grp)
        dca_summary.append(
            {
                "coingecko_id": cid,
                "symbol": grp[0].symbol,
                "name": grp[0].name,
                "tranches": len(grp),
                "total_invested_usd": round(tot_inv_a, 2),
                "weighted_avg_price": round(avg_buy_a, 6),
                "current_price": round(cur_p_a, 6),
                "bh_qty": round(tot_qty_a, 6),
                "ai_effective_qty": round(ai_qty_a, 6),
                "qty_gain_pct": round(((ai_qty_a / max(1e-9, tot_qty_a)) - 1.0) * 100.0, 2),
                "bh_pnl_pct": round(((bh_v_a - tot_inv_a) / max(1e-9, tot_inv_a)) * 100.0, 2),
                "ai_pnl_pct": round(((ai_v_a - tot_inv_a) / max(1e-9, tot_inv_a)) * 100.0, 2),
                "ai_vs_bh_usd": round(ai_v_a - bh_v_a, 2),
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
        asset_dca_summary=dca_summary,
        total_invested_usd=tot_inv_val,
        total_bh_value_usd=tot_bh_val,
        total_bh_pnl_usd=tot_bh_pnl,
        total_bh_pnl_pct=tot_bh_pct,
        total_ai_value_usd=tot_ai_val,
        total_ai_pnl_usd=tot_ai_pnl,
        total_ai_pnl_pct=tot_ai_pct,
        net_ai_vs_bh_usd=net_diff_usd,
        net_ai_vs_bh_pct=net_diff_pct,
        total_reentries=sum(e.ai_reentries_count for e in evals),
        total_protections=sum(e.ai_protections_count for e in evals),
        reinvestment_mode=mode,
        park_in_safe_haven=use_paxg_park,
    )
