"""
Widok 4: Centrum Badań i Backtestingu (Rozdz. 3–4 pracy magisterskiej):
  1. Pojedyncze aktywo: Buy&Hold vs Technika vs Hybrydowy Agent AI + rozliczenie „Na plus / Na minus”,
  2. Cały portfel (Multi-Asset + Walk-Forward): Buy&Hold vs MPT Rebalans vs Hybrydowy AI (rotacja do USDT/PAXG) + CAPM (Beta/Treynor/Alfa),
  3. Laboratorium Porównawcze NLP: Leksykon vs FinBERT (ProsusAI/finbert) vs Google Gemini 2.5 Flash z eksportem CSV.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.brain import AnalysisCycleResult
from config import ASSET_METADATA, MARKET_WATCHLIST, RISK_FREE_RATE_ANNUAL, get_gemini_api_key
from database.db_manager import DatabaseManager
from testing.nlp_benchmark import download_and_warm_finbert, is_finbert_cached, run_nlp_comparison
from testing.simulator import (
    BacktestSimulator,
    PortfolioBacktestSimulator,
    evaluate_recorded_recommendations,
    run_black_swan_stress_test,
)
from ui.styles import (
    apply_chart_theme,
    format_usd,
    get_help_text,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    style_signals_dataframe,
)


def render_backtesting_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None = None) -> None:
    mode = st.radio(
        "Tryb analizy badawczej",
        options=[
            "Pojedyncze aktywo",
            "Cały portfel (Multi-Asset + Walk-Forward)",
            "Porównanie modeli NLP (Leksykon vs FinBERT vs Gemini)",
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="bt_mode_selector",
    )
    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)

    if mode.startswith(""):
        _render_single_asset_backtest(db)
    elif mode.startswith(""):
        _render_portfolio_backtest(db, cycle)
    else:
        _render_nlp_lab(db)


def _render_single_asset_backtest(db: DatabaseManager) -> None:
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    c_asset, c_params, c_help = st.columns([1.4, 2.0, 1.0])
    with c_asset:
        asset_id = st.selectbox(
            "Aktywo do symulacji historycznej",
            options=active_wl,
            format_func=lambda cid: f"{catalog.get(cid, {}).get('symbol', cid.upper())} — {catalog.get(cid, {}).get('name', cid.title())}",
            key="bt_asset",
        )
    with c_params:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        with st.expander("Parametry symulacji (kapitał, prowizja, poślizg, Rf)", expanded=False, icon=":material/tune:"):
            p1, p2, p3, p4 = st.columns(4)
            initial_capital = p1.number_input("Kapitał ($)", min_value=1000.0, max_value=1_000_000.0, value=10_000.0, step=1000.0, key="bt_cap")
            fee_bps = p2.number_input("Prowizja (bps)", min_value=0.0, max_value=100.0, value=10.0, step=2.5, help="10 bps = 0.10% wartości transakcji.", key="bt_fee")
            slippage_bps = p3.number_input("Poślizg (bps)", min_value=0.0, max_value=100.0, value=5.0, step=2.5, help="Szacowana różnica między ceną sygnału a ceną realizacji.", key="bt_slip")
            rf_pct = p4.number_input("Rf / MAR (%)", min_value=0.0, max_value=15.0, value=RISK_FREE_RATE_ANNUAL * 100.0, step=0.5, help="Roczna stopa wolna od ryzyka do obliczeń Sharpe i Sortino.", key="bt_rf")
    with c_help:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["sharpe", "sortino", "max_drawdown", "cagr", "volatility", "var_95", "gpr_blocks", "decision_outcome", "win_rate", "bps", "oos"],
            button_label="Jak czytać wyniki?",
        )

    price_df = db.get_price_history(asset_id, limit_days=365)
    if price_df.empty or len(price_df) < 15:
        st.warning("Za mało danych historycznych. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    news_items = db.get_news_items(asset_id=asset_id, limit=180)
    gpr_df = db.get_macro_series("GPR", limit=365)
    decision_cfg = db.load_decision_config()

    sym = catalog.get(asset_id, {}).get("symbol", asset_id.upper())
    simulator = BacktestSimulator(decision_config=decision_cfg)
    bt = simulator.run_comparison(
        asset_id=asset_id,
        symbol=sym,
        price_df=price_df,
        news_items=news_items,
        gpr_df=gpr_df,
        initial_capital=initial_capital,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        risk_free_annual=rf_pct / 100.0,
    )

    if bt.equity_df.empty or len(bt.reports) < 3:
        st.error("Nie udało się przeprowadzić symulacji dla tego instrumentu.")
        return

    # 1. Trzy karty porównawcze strategii
    r_bh, r_tech, r_ai = bt.reports[0], bt.reports[1], bt.reports[2]
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card(
            "Hybrydowy Agent AI (NLP + GPR)",
            f"{r_ai.total_return_pct:+.2f}%",
            f"Sharpe: {r_ai.sharpe_ratio:.2f} • Sortino: {r_ai.sortino_ratio:.2f} • MaxDD: {r_ai.max_drawdown_pct:.1f}%",
            tone="good" if r_ai.total_return_pct >= r_bh.total_return_pct else "bad",
            help_text="Łączy analizę techniczną z sentymentem NLP i Blokadą Ochronną GPR, przechodząc do bezpiecznej przystani podczas szoków.",
        )
    with k2:
        render_kpi_card(
            "Tylko Analiza Techniczna",
            f"{r_tech.total_return_pct:+.2f}%",
            f"Sharpe: {r_tech.sharpe_ratio:.2f} • Sortino: {r_tech.sortino_ratio:.2f} • MaxDD: {r_tech.max_drawdown_pct:.1f}%",
            help_text="Decyzje oparte wyłącznie na wskaźnikach cenowych (SMA/EMA, RSI, MACD), bez modułu wiadomości i GPR.",
        )
    with k3:
        render_kpi_card(
            "Buy & Hold (Benchmark)",
            f"{r_bh.total_return_pct:+.2f}%",
            f"Sharpe: {r_bh.sharpe_ratio:.2f} • Sortino: {r_bh.sortino_ratio:.2f} • MaxDD: {r_bh.max_drawdown_pct:.1f}%",
            help_text="Strategia pasywna „kup i trzymaj” przez cały okres — punkt odniesienia do oceny skuteczności Agenta.",
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # 2. Wykres krzywych kapitału
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=bt.equity_df["timestamp"], y=bt.equity_df["buy_and_hold"],
            mode="lines", name="Buy & Hold (Benchmark)",
            line=dict(color="#52525B", width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt.equity_df["timestamp"], y=bt.equity_df["technical_only"],
            mode="lines", name="Tylko Technika (MA+RSI+MACD)",
            line=dict(color="#0E7490", width=2.0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=bt.equity_df["timestamp"], y=bt.equity_df["hybrid_ai_agent"],
            mode="lines", name="Hybrydowy Agent AI",
            line=dict(color="#D48806", width=2.9),
        )
    )
    if bt.split_date:
        split_ts = pd.to_datetime(bt.split_date, utc=True)
        fig.add_vline(x=split_ts, line_dash="dash", line_color="#111111", opacity=0.7)
        fig.add_annotation(
            x=split_ts, y=1.03, yref="paper",
            text="Out-of-Sample", showarrow=False, font=dict(color="#111111", size=11.5),
        )

    apply_chart_theme(fig, height=430, title=f"Krzywa kapitału ({sym}, {len(bt.equity_df)} dni) • start ${initial_capital:,.0f} • koszty {fee_bps + slippage_bps:.1f} bps")
    fig.update_layout(
        yaxis_title="Kapitał (USD)",
        hovermode="x unified",
        margin=dict(l=16, r=16, t=64, b=58),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    st.plotly_chart(fig, width="stretch")

    st.divider()

    # 3. Rozliczenie decyzji Agenta (Na plus / Na minus)
    ds = bt.decision_summary
    render_html_safe(
        f'<div class="section-title">Gdybyś posłuchał decyzji Agenta ({sym}) — bilans na plus / na minus</div>'
        '<div class="section-caption">Rozliczenie każdej decyzji z osobna od ceny w dniu jej ogłoszenia (po uwzględnieniu prowizji i poślizgu). '
        'Dla sygnałów SPRZEDAJ / BLOKADA OCHRONNA wynik „Na plus” oznacza unikniętą stratę względem trzymania aktywa.</div>'
    )

    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        diff_tone = "good" if ds.net_vs_buy_hold_usd >= 0 else "bad"
        verdict_txt = "Na plus względem Buy & Hold" if ds.net_vs_buy_hold_usd >= 0 else "Na minus względem Buy & Hold"
        render_kpi_card(
            "Bilans słuchania Agenta vs Buy & Hold",
            f"{ds.net_vs_buy_hold_usd:+,.2f} $ ({ds.net_vs_buy_hold_pct:+.2f}%)",
            f"Agent: ${ds.final_ai_usd:,.0f} vs B&H: ${ds.final_bh_usd:,.0f} • {verdict_txt}",
            tone=diff_tone,
            help_text="Różnica końcowego kapitału między ścisłym stosowaniem decyzji Agenta AI a pasywnym trzymaniem aktywa.",
        )
    with a2:
        hit_tone = "good" if ds.hit_rate_pct >= 55 else ("warn" if ds.hit_rate_pct >= 45 else "bad")
        render_kpi_card(
            "Trafność pojedynczych decyzji",
            f"{ds.hit_rate_pct:.1f}%" if ds.total_decisions else "Brak zmian",
            f"Na plus: {ds.profitable_decisions} • Na minus: {ds.losing_decisions} (łącznie {ds.total_decisions})",
            tone=hit_tone if ds.total_decisions else "neutral",
            help_text="Odsetek decyzji Agenta (wejść KUP oraz wyjść ochronnych), po których inwestor wyszedł na plus po kosztach.",
        )
    with a3:
        prot_tone = "good" if ds.protection_effect_usd >= 0 else "bad"
        prot_sub = (
            f"Uratowany kapitał w {ds.protection_decisions} wyjściach ochronnych"
            if ds.protection_effect_usd >= 0
            else f"Koszt przedwczesnych wyjść ({ds.protection_decisions} sygnały)"
        )
        render_kpi_card(
            "Efekt wyjść ochronnych / Blokad GPR",
            f"{ds.protection_effect_usd:+,.2f} $",
            prot_sub if ds.protection_decisions else "Brak wyjść ochronnych w tym okresie",
            tone=prot_tone if ds.protection_decisions else "neutral",
            help_text="Łączna kwota unikniętych strat (lub utraconych wzrostów) przy posłuchaniu rekomendacji SPRZEDAJ / BLOKADA OCHRONNA.",
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    sub_hist_dec, sub_metrics_tbl = st.tabs([
        f"Rozliczenie decyzji z symulacji ({len(bt.decision_outcomes)})",
        "Pełna tabela metryk i eksport CSV",
    ])

    with sub_hist_dec:
        if bt.decision_outcomes:
            dec_df = pd.DataFrame([
                {
                    "Data decyzji": o.date,
                    "Decyzja Agenta": f"{o.action}" if o.action == "BLOKADA OCHRONNA" else o.action,
                    "Cena wtedy": format_usd(o.price_at_decision),
                    "Cena po 7D": format_usd(o.price_after_7d),
                    "Zamknięcie / dziś": format_usd(o.price_at_close),
                    "Wynik 7D": f"{o.outcome_7d_pct:+.2f}%",
                    "Wynik końcowy": f"{o.outcome_pct:+.2f}%",
                    f"Efekt (z ${int(initial_capital)})": f"{o.outcome_usd:+,.2f} $",
                    "Werdykt": o.verdict,
                    "Interpretacja": o.explanation,
                }
                for o in reversed(bt.decision_outcomes)
            ])
            st.dataframe(
                style_signals_dataframe(
                    dec_df,
                    signal_cols=["Decyzja Agenta", "Werdykt"],
                    delta_cols=["Wynik 7D", "Wynik końcowy", f"Efekt (z ${int(initial_capital)})"],
                ),
                width="stretch",
                hide_index=True,
                column_config={
                    "Wynik 7D": st.column_config.TextColumn("Wynik 7D", help="Zysk (lub uniknięta strata dla wyjścia) 7 dni po ogłoszeniu decyzji."),
                    "Wynik końcowy": st.column_config.TextColumn("Wynik końcowy", help="Wynik decyzji do kolejnej zmiany sygnału lub końca badanego okresu, po prowizji."),
                },
            )
        else:
            st.info("W tym oknie czasowym Agent utrzymywał stałą pozycję bez zmian kierunku.")

    with sub_metrics_tbl:
        metrics_df = pd.DataFrame([
            {
                "Strategia": r.strategy_name,
                "Zwrot (%)": r.total_return_pct,
                "CAGR (%)": r.annualized_return_pct,
                "Zmienność (%)": r.annualized_volatility_pct,
                "Sharpe": r.sharpe_ratio,
                "Sortino": r.sortino_ratio,
                "Calmar": r.calmar_ratio,
                "IR (vs B&H)": r.information_ratio,
                "MaxDD (%)": r.max_drawdown_pct,
                "VaR 95% (%)": r.var_95_daily_pct,
                "Transakcje": r.trades_count,
                "Blokady GPR": r.protective_overrides,
                "Koszty (%)": r.total_fees_pct,
            }
            for r in bt.reports
        ])
        st.dataframe(
            style_signals_dataframe(
                metrics_df,
                delta_cols=["Zwrot (%)", "CAGR (%)", "Sharpe", "Sortino", "Calmar", "IR (vs B&H)"],
                bold_cols=["Strategia"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "CAGR (%)": st.column_config.NumberColumn("CAGR (%)", format="%.2f%%", help=get_help_text("cagr")),
                "Zmienność (%)": st.column_config.NumberColumn("Zmienność (%)", format="%.1f%%", help=get_help_text("volatility")),
                "Sharpe": st.column_config.NumberColumn("Sharpe", format="%.2f", help=get_help_text("sharpe")),
                "Sortino": st.column_config.NumberColumn("Sortino", format="%.2f", help=get_help_text("sortino")),
                "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f", help=get_help_text("calmar")),
                "IR (vs B&H)": st.column_config.NumberColumn("IR (vs B&H)", format="%.2f", help=get_help_text("information_ratio")),
                "MaxDD (%)": st.column_config.NumberColumn("MaxDD (%)", format="%.2f%%", help=get_help_text("max_drawdown")),
                "VaR 95% (%)": st.column_config.NumberColumn("VaR 95% (%)", format="%.2f%%", help=get_help_text("var_95")),
                "Blokady GPR": st.column_config.NumberColumn("Blokady GPR", format="%d", help=get_help_text("gpr_blocks")),
            },
        )
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Pobierz tabelę metryk (CSV)",
                data=metrics_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"backtest_metrics_{sym}.csv",
                mime="text/csv",
                width="stretch",
            )
        with d2:
            st.download_button(
                "Pobierz krzywe kapitału (CSV)",
                data=bt.equity_df.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"backtest_equity_{sym}.csv",
                mime="text/csv",
                width="stretch",
            )

        if bt.oos_reports:
            with st.expander(f"Weryfikacja Out-of-Sample (od {bt.split_date}) — test poza próbą", expanded=False):
                st.caption("Ostatnie 30% szeregu czasowego służy do sprawdzenia, czy przewaga strategii utrzymuje się poza okresem doboru parametrów.")
                oos_df = pd.DataFrame([
                    {
                        "Strategia": r.strategy_name,
                        "Zwrot OOS (%)": r.total_return_pct,
                        "Sharpe": r.sharpe_ratio,
                        "Sortino": r.sortino_ratio,
                        "MaxDD (%)": r.max_drawdown_pct,
                    }
                    for r in bt.oos_reports
                ])
                st.dataframe(
                    style_signals_dataframe(oos_df, delta_cols=["Zwrot OOS (%)", "Sharpe", "Sortino"]),
                    width="stretch",
                    hide_index=True,
                )


def _render_portfolio_backtest(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    """Symulacja całego portfela wieloaktywowego (Buy & Hold vs MPT Rebalans vs Hybrydowy AI + Walk-Forward)."""
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    default_assets = [
        h.coingecko_id for h in (cycle.holdings if cycle else [])
        if not h.is_stablecoin and h.coingecko_id in active_wl
    ]
    if len(default_assets) < 2:
        default_assets = active_wl[:4] if len(active_wl) >= 2 else ["bitcoin", "ethereum"]

    c1, c2, c3, c4 = st.columns([2.2, 1.1, 0.9, 1.0])
    with c1:
        selected_assets = st.multiselect(
            "Skład portfela (min. 2 aktywa)",
            options=active_wl,
            default=default_assets,
            format_func=lambda cid: catalog.get(cid, {}).get("symbol", cid.upper()),
            key="pbt_assets",
        )
    with c2:
        safe_haven = st.selectbox(
            "Bezpieczna przystań",
            options=["tether", "pax-gold"],
            format_func=lambda x: "USDT (Gotówka 0%)" if x == "tether" else "PAXG (Złoto on-chain)",
            key="pbt_sh",
        )
    with c3:
        rebal_days = st.selectbox("Rebalans MPT", options=[14, 30, 60], index=1, format_func=lambda d: f"co {d} dni", key="pbt_reb")
    with c4:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["sharpe", "sortino", "calmar", "information_ratio", "beta", "treynor", "jensens_alpha", "walk_forward", "stress_test", "safe_haven", "max_drawdown"],
            button_label="Jak czytać wyniki?",
        )

    if len(selected_assets) < 2:
        st.info("Wybierz co najmniej 2 aktywa, aby przeprowadzić symulację wieloaktywową.")
        return

    with st.expander("Parametry kosztów i kapitału portfela", expanded=False):
        p1, p2, p3, p4 = st.columns(4)
        init_cap = p1.number_input("Kapitał początkowy ($)", 1000.0, 1_000_000.0, 10_000.0, 1000.0, key="pbt_cap")
        fee_bps = p2.number_input("Prowizja (bps)", 0.0, 100.0, 10.0, 2.5, key="pbt_fee")
        slip_bps = p3.number_input("Poślizg (bps)", 0.0, 100.0, 5.0, 2.5, key="pbt_slip")
        rf_pct = p4.number_input("Rf / MAR (%)", 0.0, 15.0, RISK_FREE_RATE_ANNUAL * 100.0, 0.5, key="pbt_rf")

    # Zbuduj wagi (z portfela użytkownika jeśli pasują, inaczej równe wagi 1/N)
    target_weights: dict[str, float] = {}
    if cycle and cycle.holdings:
        held_map = {h.coingecko_id: h.weight_pct for h in cycle.holdings if h.coingecko_id in selected_assets}
        if len(held_map) == len(selected_assets) and sum(held_map.values()) > 0:
            total_w = sum(held_map.values())
            target_weights = {cid: w / total_w for cid, w in held_map.items()}
    if not target_weights:
        target_weights = {cid: 1.0 / len(selected_assets) for cid in selected_assets}

    histories = {cid: db.get_price_history(cid, limit_days=365) for cid in selected_assets}
    if "pax-gold" not in histories:
        histories["pax-gold"] = db.get_price_history("pax-gold", limit_days=365)
    if "bitcoin" not in histories:
        histories["bitcoin"] = db.get_price_history("bitcoin", limit_days=365)

    news_items = db.get_news_items(limit=200)
    gpr_df = db.get_macro_series("GPR", limit=365)

    sim = PortfolioBacktestSimulator(decision_config=db.load_decision_config())
    res = sim.run_portfolio_backtest(
        price_histories=histories,
        target_weights=target_weights,
        news_items=news_items,
        gpr_df=gpr_df,
        safe_haven_id=safe_haven,
        initial_capital=init_cap,
        fee_bps=fee_bps,
        slippage_bps=slip_bps,
        risk_free_annual=rf_pct / 100.0,
        rebalance_days=rebal_days,
    )

    if res.equity_df.empty or len(res.reports) < 3:
        st.warning("Za mało wspólnych dni notowań dla wybranych aktywów. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    r_bh, r_reb, r_ai = res.reports[0], res.reports[1], res.reports[2]
    capm_ai = res.capm_metrics.get(r_ai.strategy_name, {})

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card(
            "Portfel Hybrydowy AI (Rotacja)",
            f"{r_ai.total_return_pct:+.2f}%",
            f"Sharpe: {r_ai.sharpe_ratio:.2f} • MaxDD: {r_ai.max_drawdown_pct:.1f}% • Beta: {capm_ai.get('beta', 0):.2f} • Alfa: {capm_ai.get('alpha_pct', 0):+.1f}%",
            tone="good" if r_ai.total_return_pct >= r_bh.total_return_pct else "bad",
            help_text=f"Średni udział w bezpiecznej przystani ({safe_haven.upper()}): {res.avg_safe_haven_share_pct:.1f}%. Blokady GPR: {res.gpr_rotations_count}.",
        )
    with k2:
        render_kpi_card(
            f"Portfel MPT (Rebalans {rebal_days}D)",
            f"{r_reb.total_return_pct:+.2f}%",
            f"Sharpe: {r_reb.sharpe_ratio:.2f} • Sortino: {r_reb.sortino_ratio:.2f} • MaxDD: {r_reb.max_drawdown_pct:.1f}%",
            help_text="Klasyczne cykliczne przywracanie wag docelowych portfela co wybraną liczbę dni (z uwzględnieniem kosztów).",
        )
    with k3:
        render_kpi_card(
            "Portfel Buy & Hold",
            f"{r_bh.total_return_pct:+.2f}%",
            f"Sharpe: {r_bh.sharpe_ratio:.2f} • Sortino: {r_bh.sortino_ratio:.2f} • MaxDD: {r_bh.max_drawdown_pct:.1f}%",
            help_text="Pasywne trzymanie początkowej alokacji bez rebalansowania i bez ochrony GPR.",
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # Wykres krzywych portfela + zewnętrznych benchmarków rynkowych + dynamiczny udział Safe Haven
    show_ext_bench = st.checkbox(
        "Pokaż zewnętrzne benchmarki rynkowe na wykresie (BTC Buy & Hold, Portfel 60/40, Złoto PAXG)",
        value=True,
        key="pbt_show_ext_bench",
    )
    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["buy_and_hold"], mode="lines", name="Portfel Buy & Hold", line=dict(color="#52525B", width=1.8, dash="dot")))
    fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["rebalanced_mpt"], mode="lines", name=f"MPT Rebalans {rebal_days}D", line=dict(color="#0E7490", width=2.0)))
    fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["hybrid_ai_portfolio"], mode="lines", name="Portfel Hybrydowy AI", line=dict(color="#D48806", width=2.9)))
    if show_ext_bench:
        if "benchmark_btc" in res.equity_df.columns:
            fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["benchmark_btc"], mode="lines", name="Benchmark: BTC Buy & Hold", line=dict(color="#0A0A0A", width=1.8, dash="dash")))
        if "benchmark_60_40" in res.equity_df.columns:
            fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["benchmark_60_40"], mode="lines", name="Benchmark: Portfel 60/40", line=dict(color="#4F46E5", width=1.7, dash="dashdot")))
        if "benchmark_paxg" in res.equity_df.columns:
            fig_p.add_trace(go.Scatter(x=res.equity_df["timestamp"], y=res.equity_df["benchmark_paxg"], mode="lines", name="Benchmark: Złoto (PAXG)", line=dict(color="#0A7A3E", width=1.6, dash="dot")))

    syms_lbl = ", ".join(catalog.get(c, {}).get("symbol", c.upper()) for c in res.assets_included)
    apply_chart_theme(fig_p, height=410, title=f"Krzywa kapitału portfela ({syms_lbl}) vs Benchmarki • Safe Haven: {'USDT' if safe_haven == 'tether' else 'PAXG'}")
    fig_p.update_layout(
        yaxis_title="Kapitał (USD)",
        hovermode="x unified",
        margin=dict(l=16, r=16, t=60, b=64),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    st.plotly_chart(fig_p, width="stretch")

    fig_sh = go.Figure()
    fig_sh.add_trace(
        go.Scatter(
            x=res.equity_df["timestamp"],
            y=res.equity_df["safe_haven_share_pct"],
            mode="lines",
            name="Udział Safe Haven (%)",
            line=dict(color="#D48806", width=2.0),
            fill="tozeroy",
            fillcolor="rgba(212, 136, 6, 0.16)",
        )
    )
    apply_chart_theme(fig_sh, height=200, title=f"Dynamiczna alokacja ochronna do Safe Haven (średnio {res.avg_safe_haven_share_pct:.1f}% kapitału)")
    fig_sh.update_yaxes(range=[0, 105], title="%")
    fig_sh.update_layout(margin=dict(l=16, r=16, t=50, b=24), showlegend=False)
    st.plotly_chart(fig_sh, width="stretch")

    # Tabela metryk + Benchmarki + CAPM (Sharpe, Sortino, Calmar, Information Ratio, Beta, Treynor, Alfa)
    render_html_safe(
        '<div class="section-title">Tabela porównawcza portfeli i benchmarków (Sharpe, Sortino, Calmar, IR i CAPM)</div>'
        '<div class="section-caption">Pełne zestawienie efektywności z zewnętrznymi benchmarkami rynkowymi (BTC, Portfel 60/40, Złoto PAXG) gotowe do eksportu CSV.</div>'
    )
    p_rows = []
    for r in res.reports + res.benchmark_reports:
        cm = res.capm_metrics.get(r.strategy_name, {})
        p_rows.append(
            {
                "Strategia / Benchmark": r.strategy_name,
                "Zwrot (%)": r.total_return_pct,
                "CAGR (%)": r.annualized_return_pct,
                "Zmienność (%)": r.annualized_volatility_pct,
                "Sharpe": r.sharpe_ratio,
                "Sortino": r.sortino_ratio,
                "Calmar": r.calmar_ratio,
                "IR (vs BTC)": r.information_ratio,
                "MaxDD (%)": r.max_drawdown_pct,
                "Beta (vs BTC)": cm.get("beta", 0.0),
                "Treynor": cm.get("treynor", 0.0),
                "Alfa Jensena (%)": cm.get("alpha_pct", 0.0),
                "Blokady GPR": r.protective_overrides,
            }
        )
    p_df = pd.DataFrame(p_rows)
    st.dataframe(
        style_signals_dataframe(
            p_df,
            delta_cols=["Zwrot (%)", "CAGR (%)", "Sharpe", "Sortino", "Calmar", "IR (vs BTC)", "Alfa Jensena (%)"],
            bold_cols=["Strategia"],
        ),
        width="stretch",
        hide_index=True,
        column_config={
            "Calmar": st.column_config.NumberColumn("Calmar", format="%.2f", help=get_help_text("calmar")),
            "IR (vs BTC)": st.column_config.NumberColumn("IR (vs BTC)", format="%.2f", help=get_help_text("information_ratio")),
            "Beta (vs BTC)": st.column_config.NumberColumn("Beta (vs BTC)", format="%.2f", help=get_help_text("beta")),
            "Treynor": st.column_config.NumberColumn("Treynor", format="%.2f", help=get_help_text("treynor")),
            "Alfa Jensena (%)": st.column_config.NumberColumn("Alfa Jensena (%)", format="%+.2f%%", help=get_help_text("jensens_alpha")),
        },
    )

    # Walk-Forward OOS (3 kroczące okna)
    if res.walk_forward_folds:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        render_html_safe(
            '<div class="section-title">Walidacja krocząca Walk-Forward (3 kolejne okna Out-of-Sample)</div>'
            '<div class="section-caption">Sprawdza powtarzalność przewagi Portfela Hybrydowego AI w kolejnych podokresach (ochrona przed overfittingiem).</div>'
        )
        wf_df = pd.DataFrame([
            {
                "Okno": f.fold_label,
                "Zakres dat": f.date_range,
                "Buy & Hold (%)": f"{f.bh_return_pct:+.2f}%",
                "MPT Rebalans (%)": f"{f.rebal_return_pct:+.2f}%",
                "Hybrydowy AI (%)": f"{f.ai_return_pct:+.2f}%",
                "Sharpe B&H": round(f.bh_sharpe, 2),
                "Sharpe AI": round(f.ai_sharpe, 2),
                "MaxDD AI (%)": round(f.ai_max_dd_pct, 2),
                "Werdykt": "AI wygrywa" if f.ai_beats_bh else "B&H wygrywa",
            }
            for f in res.walk_forward_folds
        ])
        st.dataframe(
            style_signals_dataframe(
                wf_df,
                signal_cols=["Werdykt"],
                delta_cols=["Buy & Hold (%)", "MPT Rebalans (%)", "Hybrydowy AI (%)"],
            ),
            width="stretch",
            hide_index=True,
        )

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "Pobierz metryki portfelowe i benchmarki (CSV)",
            data=p_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="portfolio_backtest_benchmarks_capm.csv",
            mime="text/csv",
            width="stretch",
        )
    with c_dl2:
        st.download_button(
            "Pobierz krzywe kapitału portfela (CSV)",
            data=res.equity_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="portfolio_backtest_equity.csv",
            mime="text/csv",
            width="stretch",
        )

    # Kontrolowany Stress-Test odporności na krach „Czarny Łabędź” (Taleb, 2007)
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    with st.expander("Stress-test odporności systemu: Krach „Czarny Łabędź” (Flash Crash + szok GPR)", expanded=False, icon=":material/bolt:"):
        st.caption(
            "Kontrolowany test laboratoryjny weryfikujący mechanizm Blokady Ochronnej (bez look-ahead bias): "
            "po 50 dniach hossy pojawia się nagły szok geopolityczny (GPR = 1.85x MA30 + krytyczne newsy), "
            "a rynek w kolejnych 12 dniach traci zadaną wartość procentową."
        )
        crash_scale = st.slider("Skala gwałtownego krachu (%)", min_value=-60, max_value=-20, value=-40, step=5, key="stress_crash_pct")
        st_res = run_black_swan_stress_test(
            decision_config=db.load_decision_config(),
            initial_capital=init_cap,
            crash_pct=float(crash_scale),
            fee_bps=fee_bps,
            slippage_bps=slip_bps,
        )
        sk1, sk2, sk3 = st.columns(3, gap="medium")
        with sk1:
            render_kpi_card(
                "Uratowany kapitał (AI vs Buy & Hold)",
                f"{st_res.saved_capital_usd:+,.2f} $",
                f"Start: ${init_cap:,.0f} • Krach: {crash_scale}%",
                tone="good" if st_res.saved_capital_usd >= 0 else "bad",
                help_text=get_help_text("stress_test"),
            )
        with sk2:
            render_kpi_card(
                "Redukcja Max Drawdown",
                f"{st_res.dd_reduction_pp:+.1f} pp",
                f"AI MaxDD: {st_res.reports[2].max_drawdown_pct:.1f}% vs B&H: {st_res.reports[0].max_drawdown_pct:.1f}%",
                tone="good" if st_res.dd_reduction_pp > 0 else "neutral",
            )
        with sk3:
            render_kpi_card(
                "Reakcja Blokady Ochronnej",
                f"{st_res.ai_reaction_days} dni" if st_res.override_triggered else "Brak blokady",
                "Sygnał dnia 50 → wyjście do Safe Haven dnia 51" if st_res.override_triggered else "Dostosuj progi GPR w Regułach",
                tone="good" if st_res.override_triggered else "warn",
            )
        fig_st = go.Figure()
        fig_st.add_trace(go.Scatter(x=st_res.equity_df["timestamp"], y=st_res.equity_df["buy_and_hold"], mode="lines", name="Buy & Hold (Krach)", line=dict(color="#C41230", width=1.9, dash="dot")))
        fig_st.add_trace(go.Scatter(x=st_res.equity_df["timestamp"], y=st_res.equity_df["technical_only"], mode="lines", name="Tylko Technika (opóźniona)", line=dict(color="#0E7490", width=2.0)))
        fig_st.add_trace(go.Scatter(x=st_res.equity_df["timestamp"], y=st_res.equity_df["hybrid_ai_agent"], mode="lines", name="Hybrydowy Agent AI (Blokada GPR)", line=dict(color="#D48806", width=2.9)))
        apply_chart_theme(fig_st, height=310, title=st_res.scenario_name)
        fig_st.update_layout(
            yaxis_title="Kapitał (USD)",
            hovermode="x unified",
            margin=dict(l=16, r=16, t=54, b=52),
            legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
        )
        st.plotly_chart(fig_st, width="stretch")


def _render_nlp_lab(db: DatabaseManager) -> None:
    """Laboratorium porównawcze 3 modeli NLP: Leksykon vs FinBERT (ProsusAI/finbert) vs Gemini 2.5 Flash."""
    finbert_ready = is_finbert_cached()
    gemini_ready = bool(get_gemini_api_key())

    render_html_safe(
        '<div class="section-title">Laboratorium Porównawcze Modeli NLP (Rozdz. 2.3.2 & 3–4)</div>'
        '<div class="section-caption">Porównaj na tej samej próbie najnowszych nagłówków szybkość, rozkład klas oraz zgodność trzech silników sentymentu: '
        'deterministycznego Leksykonu, lokalnego modelu transformerowego FinBERT oraz kontekstowego Google Gemini.</div>'
    )

    s1, s2, s3 = st.columns(3, gap="medium")
    with s1:
        render_kpi_card("Leksykon PL/EN", "Gotowy ", "Szybki słownik finansowo-geopolityczny", tone="good")
    with s2:
        render_kpi_card(
            "FinBERT (ProsusAI)",
            "Gotowy " if finbert_ready else "Niepobrany",
            "Model lokalny w cache HuggingFace" if finbert_ready else "Wymaga jednorazowego pobrania (~440 MB)",
            tone="good" if finbert_ready else "warn",
        )
    with s3:
        render_kpi_card(
            "Google Gemini API",
            "Gotowy " if gemini_ready else "Brak klucza",
            "GEMINI_API_KEY wykryty w .env" if gemini_ready else "Ustaw GEMINI_API_KEY w pliku .env",
            tone="good" if gemini_ready else "neutral",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    c_ctrl1, c_ctrl2, c_ctrl3, c_ctrl4 = st.columns([1.2, 1.0, 1.0, 1.4])
    with c_ctrl1:
        sample_size = st.slider("Liczba nagłówków", min_value=6, max_value=24, value=12, step=2, key="nlp_sample")
    with c_ctrl2:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        use_fb = st.checkbox("Uwzględnij FinBERT", value=finbert_ready, disabled=not finbert_ready, key="nlp_use_fb")
    with c_ctrl3:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        use_gem = st.checkbox("Uwzględnij Gemini", value=gemini_ready, disabled=not gemini_ready, key="nlp_use_gem")
    with c_ctrl4:
        st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
        run_bench = st.button("Uruchom porównanie modeli NLP", icon=":material/play_arrow:", type="primary", width="stretch", key="run_nlp_bench")

    if not finbert_ready:
        if st.button("Pobierz jednorazowo lokalny model FinBERT (~440 MB)", icon=":material/download:", key="dl_finbert_btn"):
            with st.spinner("Pobieranie modelu ProsusAI/finbert z HuggingFace (może potrwać 1–2 min)..."):
                ok, msg = download_and_warm_finbert()
            if ok:
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)

    if run_bench:
        recent_news = db.get_news_items(limit=max(40, sample_size * 2))
        with st.spinner("Uruchamianie porównania silników NLP na próbie nagłówków..."):
            bench = run_nlp_comparison(
                news_items=recent_news,
                sample_size=sample_size,
                include_finbert=use_fb,
                include_gemini=use_gem,
            )
            st.session_state["nlp_benchmark_result"] = bench

    bench = st.session_state.get("nlp_benchmark_result")
    if bench is None:
        st.info("Kliknij **Uruchom porównanie modeli NLP**, aby wygenerować tabelę porównawczą i współczynniki zgodności do pracy magisterskiej.")
        return

    for note in bench.notes:
        st.warning(note)

    if bench.agreement_matrix:
        ag_cols = st.columns(len(bench.agreement_matrix))
        for col, (pair_lbl, pct) in zip(ag_cols, bench.agreement_matrix.items()):
            with col:
                render_kpi_card(
                    f"Zgodność: {pair_lbl}",
                    f"{pct:.1f}%",
                    "Identyczna klasyfikacja (POS/NEU/NEG)",
                    tone="good" if pct >= 70 else ("warn" if pct >= 50 else "bad"),
                )
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    if not bench.summary_df.empty:
        st.markdown("##### Podsumowanie wydajności i rozkładu sentymentu")
        st.dataframe(bench.summary_df, width="stretch", hide_index=True)

    if not bench.headlines_df.empty:
        st.markdown("##### Porównanie ocen dla poszczególnych nagłówków")
        cls_cols = [c for c in bench.headlines_df.columns if "(klasa)" in c]
        score_cols = [c for c in bench.headlines_df.columns if "(wynik)" in c]
        st.dataframe(
            style_signals_dataframe(bench.headlines_df, signal_cols=cls_cols, delta_cols=score_cols),
            width="stretch",
            hide_index=True,
        )

        dl1, dl2 = st.columns(2)
        with dl1:
            st.download_button(
                "Pobierz podsumowanie modeli NLP (CSV)",
                data=bench.summary_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="nlp_benchmark_summary.csv",
                mime="text/csv",
                width="stretch",
            )
        with dl2:
            st.download_button(
                "Pobierz oceny nagłówków (CSV)",
                data=bench.headlines_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="nlp_benchmark_headlines.csv",
                mime="text/csv",
                width="stretch",
            )
