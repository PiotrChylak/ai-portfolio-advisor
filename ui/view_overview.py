"""
Widok 1: Pulpit Portfela (Executive Summary + HITL).
- Dyskretny przycisk pływający „Jak czytać wskaźniki?” (st.popover) + natywne tooltipy,
- Delikatne kolorowanie rekomendacji KUP/TRZYMAJ/WSTRZYMAJ SIĘ/SPRZEDAJ i zmian 24h,
- Bezpieczne renderowanie HTML (st.html) bez szans na surowy kod.
"""

from __future__ import annotations

import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.brain import AnalysisCycleResult
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine
from modules.sell_simulator import (
    DESTINATION_LABELS,
    collect_active_alerts,
    dismiss_all_active_alerts,
    dismiss_position_alert,
    normalize_position_risk_rules,
    simulate_portfolio_sale,
)
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import get_crypto_icon_data_uri, render_crypto_icon_img
from ui.styles import (
    FEAR_GREED_LABELS_PL,
    HITL_LABELS,
    RULE_LABELS_PL,
    apply_chart_theme,
    format_expander_rec_title,
    format_usd,
    get_help_text,
    is_gemini_rationale,
    render_action_badge,
    render_alert_box,
    render_formatted_rationale,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    render_mini_stats_strip,
    style_quantitative_dataframe,
    style_signals_dataframe,
    svg_icon,
)


def render_overview_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    if cycle is None:
        st.info("Kliknij **Odśwież analizę rynku** w panelu bocznym, aby załadować stan portfela.")
        return

    risk = cycle.portfolio_risk
    macro = cycle.macro_snapshot
    alerts_bundle = collect_active_alerts(db, cycle)
    pos_risk_rules = alerts_bundle["pos_rules"]
    sl_tp_map = alerts_bundle["sl_tp_map"]
    live_pos_alerts = alerts_bundle["live_alerts"]
    dedup_db_alerts = alerts_bundle["db_alerts"]
    total_alerts_cnt = int(alerts_bundle["total_count"])
    crit_cnt = int(alerts_bundle["critical_count"])

    # Górny pasek: jedna zunifikowana sekcja „Aktywne alerty” (identyczny licznik jak w nagłówku + OK dla każdego alertu)
    top_l, top_r = st.columns([4.2, 1.3])
    with top_l:
        if total_alerts_cnt > 0:
            header_pills: list[str] = []
            for item in live_pos_alerts:
                if item["kind"] == "STOP_LOSS" and len(header_pills) < 3:
                    header_pills.append(f":red-badge[{item['symbol']} {item['pnl_pct']:+.1f}%]")
                elif item["kind"] == "TAKE_PROFIT" and len(header_pills) < 3:
                    header_pills.append(f":green-badge[{item['symbol']} {item['pnl_pct']:+.1f}%]")
                elif item["kind"] == "DISPOSITION" and len(header_pills) < 4:
                    header_pills.append(":orange-badge[Efekt dyspozycji]")
            if crit_cnt and not any(item["kind"] == "STOP_LOSS" for item in live_pos_alerts):
                header_pills.append(f":red-badge[{crit_cnt} kryt.]")

            pills_part = f"  ·  {'  ·  '.join(header_pills)}" if header_pills else ""
            label = f"**Aktywne alerty ({total_alerts_cnt})**{pills_part}"

            with st.expander(label, expanded=False, icon=":material/warning:" if crit_cnt else ":material/notifications:"):
                for idx_l, item in enumerate(live_pos_alerts):
                    col_a, col_ok = st.columns([6, 1])
                    with col_a:
                        render_alert_box(item["title"], item["message"], item["severity"])
                    with col_ok:
                        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                        if st.button("OK", icon=":material/check:", key=f"ack_live_{idx_l}_{item['kind']}_{item['asset_id']}", width="stretch"):
                            dismiss_position_alert(db, item["dismiss_key"], item["matching_db_ids"])
                            st.rerun()

                for entry in dedup_db_alerts:
                    alert = entry["alert"]
                    match_ids = entry["matching_db_ids"]
                    col_a, col_ok = st.columns([6, 1])
                    with col_a:
                        render_alert_box(alert.title, alert.message, alert.severity)
                    with col_ok:
                        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                        if alert.alert_id and st.button("OK", icon=":material/check:", key=f"ack_db_{alert.alert_id}", width="stretch"):
                            for aid in match_ids:
                                db.mark_alert_read(aid)
                            st.rerun()

                if total_alerts_cnt > 1:
                    _, c_btn = st.columns([4.6, 1.4])
                    with c_btn:
                        if st.button("Oznacz wszystkie", icon=":material/done_all:", key="ack_all_alerts", width="stretch"):
                            dismiss_all_active_alerts(db, alerts_bundle)
                            st.rerun()
        else:
            st.caption("Brak aktywnych alertów i ostrzeżeń pozycyjnych.")
    with top_r:
        render_help_popover(
            [
                "portfolio_value", "pnl_disposition", "var_95", "hhi", "correlation",
                "beta", "treynor", "jensens_alpha", "fear_greed", "gpr", "sharpe", "sortino",
            ],
            button_label="Jak czytać wskaźniki?",
        )

    # 2. Cztery przestronne karty KPI z natywnymi tooltipami (najedź na kartę lub ?)
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        pnl_part = ""
        k1_tone = "neutral"
        if risk.total_unrealized_pnl_usd is not None and risk.total_unrealized_pnl_pct is not None:
            pnl_part = f" • PnL: {risk.total_unrealized_pnl_usd:+,.0f}$ ({risk.total_unrealized_pnl_pct:+.1f}%)"
            k1_tone = "good" if risk.total_unrealized_pnl_usd >= 0 else "bad"
        render_kpi_card(
            "Wartość portfela",
            f"${risk.total_value_usd:,.2f}",
            f"Wolny kapitał: ${risk.liquid_capital_usd:,.0f} ({risk.liquid_share_pct:.1f}%){pnl_part}",
            tone=k1_tone,
            help_text=f"{get_help_text('portfolio_value')} {get_help_text('pnl_disposition')}",
        )
    with k2:
        var_tone = "bad" if risk.diversification_alert else "good"
        render_kpi_card(
            "Dzienny VaR 95%",
            f"{risk.var_95_daily_pct:.2f}%",
            f"Ryzyko ~${risk.var_95_daily_usd:,.0f}/dzień • HHI {risk.hhi_concentration:.2f} • Beta {risk.beta_vs_btc:.2f}",
            tone=var_tone,
            help_text=f"{get_help_text('var_95')} HHI: {get_help_text('hhi')} Beta: {get_help_text('beta')}",
        )
    with k3:
        fg_tone = "bad" if macro.fear_greed_value >= 75 else ("warn" if macro.fear_greed_value <= 25 else "neutral")
        fg_pl = FEAR_GREED_LABELS_PL.get(macro.fear_greed_label, macro.fear_greed_label)
        render_kpi_card(
            "Crypto Fear & Greed",
            f"{macro.fear_greed_value:.0f} / 100",
            f"Strefa: {fg_pl}",
            tone=fg_tone,
            help_text=get_help_text("fear_greed"),
        )
    with k4:
        gpr_tone = "bad" if macro.gpr_is_elevated else "good"
        gpr_sub = (
            f"Podwyższone · {macro.gpr_spike_ratio:.2f}× średniej"
            if macro.gpr_is_elevated
            else f"W normie · {macro.gpr_spike_ratio:.2f}× średniej"
        )
        render_kpi_card(
            "Ryzyko geopolityczne GPR",
            f"{macro.gpr_value:.1f} pkt",
            gpr_sub,
            tone=gpr_tone,
            help_text=get_help_text("gpr"),
        )

    latest_portfolio_recs = db.get_latest_recommendations(scope="PORTFOLIO", limit=15)
    rec_by_asset = {r.coingecko_id: r for r in latest_portfolio_recs}

    # Uniwersalne Streszczenie AI dla całego portfela (zawsze widoczne i gotowe na 1 kliknięcie)
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    ai_summary = getattr(cycle, "portfolio_ai_summary", "")
    port_ai_ctx = {
        "total_value_usd": risk.total_value_usd,
        "liquid_share_pct": risk.liquid_share_pct,
        "var_95_daily_pct": risk.var_95_daily_pct,
        "hhi": risk.hhi_concentration,
        "beta_vs_btc": risk.beta_vs_btc,
        "sharpe": risk.sharpe_estimate,
        "total_unrealized_pnl_pct": risk.total_unrealized_pnl_pct,
        "active_alerts_count": total_alerts_cnt,
        "fear_greed": f"{macro.fear_greed_value:.0f}/100 ({FEAR_GREED_LABELS_PL.get(macro.fear_greed_label, macro.fear_greed_label)})",
        "gpr_ratio": macro.gpr_spike_ratio,
        "holdings": [
            {
                "symbol": h.symbol,
                "weight_pct": h.weight_pct,
                "change_24h_pct": h.change_24h_pct,
                "pnl_pct": h.unrealized_pnl_pct,
                "action": rec_by_asset[h.coingecko_id].action if h.coingecko_id in rec_by_asset else "—",
            }
            for h in cycle.holdings[:8]
        ],
    }
    sell_syms = [r.symbol for r in latest_portfolio_recs if r.action in {"SPRZEDAJ", "WSTRZYMAJ SIĘ"} or r.protective_override]
    buy_syms = [r.symbol for r in latest_portfolio_recs if r.action in {"KUP", "SILNE KUP"}]
    port_fallback = [
        f"**Stan portfela:** łączna wartość **${risk.total_value_usd:,.2f}** (bufor płynny **{risk.liquid_share_pct:.1f}%**), dzienne ryzyko VaR 95% wynosi **{risk.var_95_daily_pct:.2f}%**, a koncentracja HHI **{risk.hhi_concentration:.2f}**.",
        f"**Otoczenie rynkowe:** Fear & Greed = **{macro.fear_greed_value:.0f}/100** ({FEAR_GREED_LABELS_PL.get(macro.fear_greed_label, macro.fear_greed_label)}), indeks GPR = **{macro.gpr_value:.1f} pkt** ({macro.gpr_spike_ratio:.2f}× średniej 30D).",
        f"**Priorytety działania:** {'pozycje wymagające uwagi lub ochrony: **' + ', '.join(sell_syms[:5]) + '**' if sell_syms else 'brak ostrych sygnałów sprzedaży'}{'; sygnały wzrostowe: **' + ', '.join(buy_syms[:4]) + '**' if buy_syms else ''}; aktywnych alertów: **{total_alerts_cnt}**.",
    ]
    render_ai_summary_panel(
        module_key="overview_portfolio",
        module_title="Portfel",
        focus_hint="Podsumuj kondycję portfela, poziom ryzyka i płynności, najważniejsze alerty oraz 1–2 konkretne priorytety na najbliższe dni.",
        context_data=port_ai_ctx,
        fallback_bullets=port_fallback,
        teaser="Krótkie podsumowanie kondycji portfela, ryzyka i priorytetów działania.",
        preloaded_text=ai_summary,
        preloaded_source="Gemini AI",
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 3. Struktura portfela na pełnej szerokości + szczegóły ilościowe CAPM z pogrubieniami i kolorowaniem

    render_html_safe(
        '<div class="section-title">Struktura portfela</div>'
        f'<div class="section-caption">{html.escape(risk.diversification_label)} · '
        f'<strong>Sharpe:</strong> {risk.sharpe_estimate:.2f} · '
        f'<strong>Beta vs BTC:</strong> {risk.beta_vs_btc:.2f}</div>'
    )

    if cycle.holdings:
        rows = []
        has_any_pnl = any(h.unrealized_pnl_pct is not None for h in cycle.holdings)
        for h in cycle.holdings:
            rec = rec_by_asset.get(h.coingecko_id)
            sig_txt = f"{rec.action} [BLOKADA]" if (rec and rec.protective_override) else (rec.action if rec else "—")
            avg_buy_txt = (
                format_usd(h.avg_buy_price)
                if (h.avg_buy_price is not None and h.avg_buy_price > 0 and not h.is_stablecoin)
                else "—"
            )
            row = {
                "Ikona": get_crypto_icon_data_uri(h.symbol),
                "Aktywo": h.symbol,
                "Cena": format_usd(h.price_usd),
                "Śr. zakup": avg_buy_txt,
                "Wartość": format_usd(h.value_usd),
                "Udział": h.weight_pct,
                "24h": f"{h.change_24h_pct:+.2f}%",
            }
            if has_any_pnl:
                row["PnL"] = f"{h.unrealized_pnl_pct:+.1f}%" if h.unrealized_pnl_pct is not None else "—"
            row["Rekomendacja"] = sig_txt
            rows.append(row)
        port_df = pd.DataFrame(rows)
        delta_cols = ["24h", "PnL"] if has_any_pnl else ["24h"]
        st.dataframe(
            style_signals_dataframe(
                port_df,
                signal_cols=["Rekomendacja"],
                delta_cols=delta_cols,
                bold_cols=["Aktywo", "Wartość"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Ikona": st.column_config.ImageColumn("", width="small"),
                "Cena": st.column_config.TextColumn("Cena", help="Bieżąca cena rynkowa aktywa (USD)."),
                "Śr. zakup": st.column_config.TextColumn(
                    "Śr. zakup",
                    help="Twoja uśredniona cena zakupu (USD) — ustawisz ją w kreatorze portfela demo lub w panelu „Ceny zakupu” poniżej.",
                ),
                "Udział": st.column_config.ProgressColumn(
                    "Udział", format="%.1f%%", min_value=0.0, max_value=100.0,
                    help="Procentowy udział danego aktywa w całkowitej wartości portfela.",
                ),
                "24h": st.column_config.TextColumn("24h", help="Zmiana ceny rynkowej w ciągu ostatnich 24 godzin."),
                "PnL": st.column_config.TextColumn("PnL", help=get_help_text("pnl_disposition")),
                "Rekomendacja": st.column_config.TextColumn(
                    "Rekomendacja",
                    help="Aktualny sygnał Agenta AI: zielony = KUP, szary = TRZYMAJ, bursztynowy = WSTRZYMAJ SIĘ, czerwony = SPRZEDAJ / Blokada.",
                ),
            },
        )

        # 3a. Symulator sprzedaży What-If (sprawdź wpływ redukcji/sprzedaży zanim podejmiesz decyzję)
        sellable_holdings = [h for h in cycle.holdings if not h.is_stablecoin and h.balance > 0 and h.price_usd > 0]
        if sellable_holdings:
            with st.expander(
                "Symulator sprzedaży · sprawdź wpływ na ryzyko i gotówkę",
                expanded=False,
                icon=":material/sell:",
            ):
                def _sell_opt_lbl(cid: str) -> str:
                    h_obj = next(x for x in sellable_holdings if x.coingecko_id == cid)
                    rec_obj = rec_by_asset.get(cid)
                    act_part = f" · {rec_obj.action}" if rec_obj else ""
                    return f"{h_obj.symbol} · {format_usd(h_obj.value_usd)} ({h_obj.weight_pct:.1f}%){act_part}"

                sc1, sc2, sc3 = st.columns([1.8, 1.2, 1.8])
                with sc1:
                    sell_cid = st.selectbox(
                        "Aktywo do sprzedaży",
                        options=[h.coingecko_id for h in sellable_holdings],
                        format_func=_sell_opt_lbl,
                        key="sell_sim_asset",
                    )
                with sc2:
                    sell_pct = st.slider(
                        "Część pozycji do sprzedaży (%)",
                        min_value=5,
                        max_value=100,
                        value=50,
                        step=5,
                        key="sell_sim_pct",
                    )
                with sc3:
                    sell_dest = st.selectbox(
                        "Przeznaczenie środków",
                        options=["usdt", "paxg", "fiat"],
                        format_func=lambda k: DESTINATION_LABELS[k],
                        key="sell_sim_dest",
                    )

                sim_histories = {
                    h.coingecko_id: db.get_price_history(h.coingecko_id, limit_days=180)
                    for h in cycle.holdings
                }
                for extra_id in ("bitcoin", "pax-gold"):
                    if extra_id not in sim_histories:
                        sim_histories[extra_id] = db.get_price_history(extra_id, limit_days=180)
                paxg_snap = db.get_market_snapshots().get("pax-gold")
                paxg_px = float(paxg_snap.price_usd) if (paxg_snap and paxg_snap.price_usd > 0) else 0.0
                saved_cb_sim = db.get_setting("portfolio_cost_basis", {})
                if not isinstance(saved_cb_sim, dict):
                    saved_cb_sim = {}

                sim_res = simulate_portfolio_sale(
                    holdings=cycle.holdings,
                    price_histories=sim_histories,
                    decision_cfg=db.load_decision_config(),
                    cost_basis_map=saved_cb_sim,
                    sell_asset_id=sell_cid,
                    sell_pct=float(sell_pct),
                    destination=sell_dest,
                    fee_pct=0.10,
                    paxg_price=paxg_px,
                )

                if sim_res is not None:
                    if sim_res.realized_pnl_usd is not None and sim_res.realized_pnl_pct is not None:
                        pnl_val_txt = f"{sim_res.realized_pnl_usd:+,.0f}$ ({sim_res.realized_pnl_pct:+.1f}%)"
                        pnl_tone = "good" if sim_res.realized_pnl_usd >= 0 else "bad"
                    else:
                        pnl_val_txt = "brak ceny zakupu"
                        pnl_tone = "neutral"

                    var_tone = (
                        "good" if sim_res.after_var_pct < sim_res.before_var_pct - 0.05
                        else ("bad" if sim_res.after_var_pct > sim_res.before_var_pct + 0.05 else "neutral")
                    )
                    hhi_tone = (
                        "good" if sim_res.after_hhi < sim_res.before_hhi - 0.01
                        else ("warn" if sim_res.after_hhi > sim_res.before_hhi + 0.01 else "neutral")
                    )
                    if sell_dest == "fiat":
                        last_lbl = "Netto po PIT-38"
                        last_val = format_usd(sim_res.net_proceeds_usd)
                        last_tone = "warn" if sim_res.estimated_tax_usd > 0 else "good"
                    else:
                        last_lbl = "Bufor gotówki"
                        last_val = f"{sim_res.before_cash_pct:.1f}% → {sim_res.after_cash_pct:.1f}%"
                        last_tone = "good" if sim_res.after_cash_pct >= sim_res.before_cash_pct else "neutral"

                    render_mini_stats_strip(
                        [
                            ("Kwota sprzedaży", format_usd(sim_res.sell_value_usd), "neutral"),
                            ("Zrealizowany PnL", pnl_val_txt, pnl_tone),
                            ("VaR 95% (1D)", f"{sim_res.before_var_pct:.2f}% → {sim_res.after_var_pct:.2f}%", var_tone),
                            ("Koncentracja HHI", f"{sim_res.before_hhi:.2f} → {sim_res.after_hhi:.2f}", hhi_tone),
                            (last_lbl, last_val, last_tone),
                        ]
                    )

                    qty_s = f"{sim_res.sell_qty:,.6f}".rstrip("0").rstrip(".")
                    rem_s = f"{sim_res.remaining_qty:,.6f}".rstrip("0").rstrip(".")
                    tax_part = (
                        f" · Szac. PIT-38 (19%): **{format_usd(sim_res.estimated_tax_usd)}**"
                        if sim_res.estimated_tax_usd > 0
                        else ""
                    )
                    st.markdown(f"**Wniosek symulacji:** {sim_res.summary_verdict}")
                    st.caption(
                        f"Sprzedajesz `{qty_s} {sim_res.symbol}` (zostaje `{rem_s} {sim_res.symbol}`, "
                        f"udział: **{sim_res.before_asset_weight_pct:.1f}% → {sim_res.after_asset_weight_pct:.1f}%**) · "
                        f"Beta vs BTC: **{sim_res.before_beta:.2f} → {sim_res.after_beta:.2f}** · "
                        f"Prowizja 0.10%: {format_usd(sim_res.fee_usd)}{tax_part}."
                    )

                    if cycle.wallet_mode == "DEMO":
                        if st.button(
                            f"Zastosuj sprzedaż {sim_res.sell_pct:.0f}% {sim_res.symbol} w portfelu demo",
                            icon=":material/check_circle:",
                            key="apply_sell_sim_demo_btn",
                            help="Zaktualizuje Twój portfel demo o wynik tej symulacji i natychmiast przeliczy wskaźniki.",
                        ):
                            db.save_setting("custom_demo_holdings", sim_res.after_holdings_dicts)
                            db.save_setting("use_demo_wallet", True)
                            st.session_state["force_run_cycle"] = True
                            st.rerun()
                    else:
                        st.caption("Tryb tylko do odczytu: symulacja ma wyłącznie charakter doradczy i nie wysyła żadnych transakcji.")

        with st.expander("Szczegóły ilościowe pozycji i model CAPM", expanded=False, icon=":material/analytics:"):
            render_mini_stats_strip(
                [
                    ("Sortino", f"{risk.sortino_estimate:.2f}", "good" if risk.sortino_estimate >= 1.0 else ("bad" if risk.sortino_estimate < 0 else "neutral")),
                    ("Beta vs BTC", f"{risk.beta_vs_btc:.2f}", "good" if risk.beta_vs_btc < 0.85 else ("warn" if risk.beta_vs_btc > 1.15 else "neutral")),
                    ("Treynor", f"{risk.treynor_ratio:.2f}", "good" if risk.treynor_ratio > 0 else ("bad" if risk.treynor_ratio < 0 else "neutral")),
                    ("Alfa Jensena", f"{risk.jensens_alpha_pct:+.2f}%", "good" if risk.jensens_alpha_pct > 0.5 else ("bad" if risk.jensens_alpha_pct < -0.5 else "neutral")),
                    ("CVaR 95% (1D)", f"{risk.cvar_95_daily_pct:.2f}%", "bad" if risk.cvar_95_daily_pct >= 7.0 else ("warn" if risk.cvar_95_daily_pct >= 4.0 else "good")),
                ]
            )
            detail_rows = []
            for h in cycle.holdings:
                tech = cycle.technical_signals.get(h.coingecko_id)
                cog = cycle.cognitive_signals.get(h.coingecko_id)
                detail_rows.append(
                    {
                        "Ikona": get_crypto_icon_data_uri(h.symbol),
                        "Symbol": h.symbol,
                        "Ilość": f"{h.balance:,.4f}".rstrip("0").rstrip("."),
                        "Cena": format_usd(h.price_usd),
                        "Śr. zakup": format_usd(h.avg_buy_price) if h.avg_buy_price else "—",
                        "RSI(14)": round(tech.rsi, 1) if (tech and tech.rsi is not None) else None,
                        "ATR (%)": round(tech.atr_pct, 2) if (tech and tech.atr_pct is not None) else None,
                        "ADX(14)": round(tech.adx_14, 1) if (tech and tech.adx_14 is not None) else None,
                        "VaR 95% (%)": round(tech.var_95_daily_pct, 2) if tech else 0.0,
                        "Sentyment NLP": round(cog.gpr_adjusted_sentiment, 2) if cog else 0.0,
                    }
                )
            st.dataframe(
                style_quantitative_dataframe(pd.DataFrame(detail_rows)),
                width="stretch",
                hide_index=True,
                column_config={
                    "Ikona": st.column_config.ImageColumn("", width="small"),
                    "RSI(14)": st.column_config.NumberColumn("RSI(14)", format="%.1f", help=get_help_text("rsi")),
                    "ATR (%)": st.column_config.NumberColumn("ATR (%)", format="%.2f%%", help=get_help_text("atr")),
                    "ADX(14)": st.column_config.NumberColumn("ADX(14)", format="%.1f", help=get_help_text("adx")),
                    "VaR 95% (%)": st.column_config.NumberColumn("VaR 95% (%)", format="%.2f%%", help=get_help_text("var_95")),
                    "Sentyment NLP": st.column_config.NumberColumn("Sentyment NLP", format="%+.2f", help=get_help_text("sentiment_nlp")),
                },
            )

        with st.expander(
            "Ceny zakupu, uśrednianie transz i progi Stop-Loss / Take-Profit",
            expanded=False,
            icon=":material/payments:",
        ):
            st.caption("Średnia cena zakupu służy do wyliczenia PnL i alertów SL/TP — nie zmienia obiektywnego sygnału rynkowego.")
            saved_cb = db.get_setting("portfolio_cost_basis", {})
            if not isinstance(saved_cb, dict):
                saved_cb = {}
            risky_holdings = [h for h in cycle.holdings if not h.is_stablecoin]
            if risky_holdings:
                with st.form("cost_basis_form"):
                    cb_inputs: dict[str, float] = {}
                    cols_cb = st.columns(min(3, len(risky_holdings)))
                    for idx, h in enumerate(risky_holdings):
                        default_val = float(saved_cb.get(h.coingecko_id) or saved_cb.get(h.symbol) or 0.0)
                        cb_inputs[h.coingecko_id] = cols_cb[idx % len(cols_cb)].number_input(
                            f"{h.symbol} (teraz {format_usd(h.price_usd)})",
                            min_value=0.0,
                            value=default_val,
                            step=max(0.01, round(h.price_usd * 0.01, 2)),
                            format="%.2f",
                            key=f"cb_{h.coingecko_id}",
                        )

                    st.markdown("---")
                    r_en, r_sl, r_tp = st.columns([1.4, 1.3, 1.3])
                    with r_en:
                        sl_tp_enabled = st.checkbox(
                            "Alerty Stop-Loss / Take-Profit",
                            value=bool(pos_risk_rules["enabled"]),
                            help="Wyświetla osobny alert i znacznik na pozycji po przekroczeniu progu straty lub zysku względem średniej ceny zakupu.",
                        )
                    with r_sl:
                        sl_val = st.number_input(
                            "Próg Stop-Loss (%)",
                            min_value=-90.0,
                            max_value=0.0,
                            value=float(pos_risk_rules["stop_loss_pct"]),
                            step=2.5,
                            format="%.1f",
                            help="Np. -15.0% oznacza alert obrony kapitału przy stracie ≥ 15% (0 = wyłączony).",
                        )
                    with r_tp:
                        tp_val = st.number_input(
                            "Cel Take-Profit (%)",
                            min_value=0.0,
                            max_value=500.0,
                            value=float(pos_risk_rules["take_profit_pct"]),
                            step=5.0,
                            format="%.1f",
                            help="Np. +35.0% oznacza przypomnienie o rozważeniu częściowej realizacji zysku (0 = wyłączony).",
                        )

                    c_cb1, c_cb2 = st.columns(2)
                    save_cb = c_cb1.form_submit_button("Zapisz ceny i progi SL/TP", icon=":material/save:", type="primary", width="stretch")
                    clear_cb = c_cb2.form_submit_button("Wyczyść ceny zakupu", icon=":material/delete:", width="stretch")

                    if save_cb or clear_cb:
                        new_map = {} if clear_cb else {k: v for k, v in cb_inputs.items() if v > 0}
                        db.save_setting("portfolio_cost_basis", new_map)
                        db.save_setting(
                            "position_risk_rules",
                            normalize_position_risk_rules(
                                {"enabled": sl_tp_enabled, "stop_loss_pct": sl_val, "take_profit_pct": tp_val}
                            ),
                        )
                        # Jeśli używamy własnego portfela demo, utrzymaj spójność cen zakupu
                        if cycle.wallet_mode == "DEMO":
                            cdemo = db.get_setting("custom_demo_holdings", None)
                            if isinstance(cdemo, list) and cdemo:
                                for item in cdemo:
                                    cid_i = str(item.get("coingecko_id", ""))
                                    if cid_i in new_map:
                                        item["avg_buy_price"] = new_map[cid_i]
                                    elif clear_cb:
                                        item["avg_buy_price"] = 0.0
                                db.save_setting("custom_demo_holdings", cdemo)
                        # Natychmiastowe przeliczenie PnL i efektu dyspozycji bez ponownego scrapowania
                        histories = {
                            h.coingecko_id: db.get_price_history(h.coingecko_id, limit_days=180)
                            for h in cycle.holdings
                        }
                        if "bitcoin" not in histories:
                            histories["bitcoin"] = db.get_price_history("bitcoin", limit_days=180)
                        updated_risk, updated_corr = AnalyticalEngine().analyze_portfolio_risk(
                            holdings=cycle.holdings,
                            price_histories=histories,
                            decision_cfg=db.load_decision_config(),
                            cost_basis_map=new_map,
                        )
                        cycle.portfolio_risk = updated_risk
                        cycle.correlation_matrix = updated_corr
                        st.rerun()

                # Szybki kalkulator dokupienia kolejnej transzy (uśrednianie ceny zakupu DCA)
                st.markdown("##### Szybkie uśrednienie kolejnej transzy")
                tc1, tc2, tc3, tc4 = st.columns([1.4, 1.1, 1.2, 1.3], vertical_alignment="bottom")
                with tc1:
                    tr_cid = st.selectbox(
                        "Aktywo",
                        options=[h.coingecko_id for h in risky_holdings],
                        format_func=lambda cid: next(h.symbol for h in risky_holdings if h.coingecko_id == cid),
                        key="tr_dca_asset",
                    )
                tr_h = next(h for h in risky_holdings if h.coingecko_id == tr_cid)
                cur_abp = float(saved_cb.get(tr_cid) or saved_cb.get(tr_h.symbol) or tr_h.avg_buy_price or 0.0)
                with tc2:
                    tr_qty = st.number_input(
                        f"Dokupiona ilość ({tr_h.symbol})",
                        min_value=0.0,
                        value=round(max(0.001, tr_h.balance * 0.25), 4),
                        step=round(max(0.001, tr_h.balance * 0.05), 4),
                        format="%.4f",
                        key=f"tr_dca_qty_{tr_cid}",
                    )
                with tc3:
                    tr_price = st.number_input(
                        "Cena transzy (USD)",
                        min_value=0.0,
                        value=round(tr_h.price_usd, 2),
                        step=max(0.01, round(tr_h.price_usd * 0.01, 2)),
                        format="%.2f",
                        key=f"tr_dca_px_{tr_cid}",
                    )
                new_total_qty = tr_h.balance + tr_qty
                if cur_abp > 0 and tr_qty > 0 and tr_price > 0 and new_total_qty > 0:
                    est_new_avg = (tr_h.balance * cur_abp + tr_qty * tr_price) / new_total_qty
                elif tr_price > 0:
                    est_new_avg = tr_price
                else:
                    est_new_avg = cur_abp

                with tc4:
                    apply_tr = st.button(
                        "Zapisz nową śr. cenę",
                        icon=":material/calculate:",
                        width="stretch",
                        key="tr_dca_apply_btn",
                        disabled=(tr_qty <= 0 or tr_price <= 0),
                    )
                if cur_abp > 0 and tr_qty > 0 and tr_price > 0:
                    st.caption(
                        f"Podgląd uśrednienia **{tr_h.symbol}**: obecnie `{tr_h.balance:,.4f}` szt. po **{format_usd(cur_abp)}** "
                        f"+ nowa transza `{tr_qty:,.4f}` szt. po **{format_usd(tr_price)}** "
                        f"→ nowa średnia: **{format_usd(est_new_avg)}** (łącznie `{new_total_qty:,.4f}` szt.)."
                    )
                elif tr_qty > 0 and tr_price > 0:
                    st.caption(f"Brak poprzedniej ceny zakupu dla **{tr_h.symbol}** — zapisze **{format_usd(est_new_avg)}** jako średnią cenę.")

                if apply_tr and est_new_avg > 0:
                    updated_cb = dict(saved_cb)
                    updated_cb[tr_cid] = round(est_new_avg, 6)
                    db.save_setting("portfolio_cost_basis", updated_cb)
                    if cycle.wallet_mode == "DEMO":
                        cdemo = db.get_setting("custom_demo_holdings", None)
                        if not isinstance(cdemo, list) or not cdemo:
                            cdemo = [
                                {
                                    "coingecko_id": h.coingecko_id,
                                    "symbol": h.symbol,
                                    "balance": h.balance,
                                    "avg_buy_price": updated_cb.get(h.coingecko_id, h.avg_buy_price or 0.0),
                                    "is_stablecoin": h.is_stablecoin,
                                }
                                for h in cycle.holdings
                            ]
                        for item in cdemo:
                            if str(item.get("coingecko_id", "")) == tr_cid:
                                item["balance"] = round(new_total_qty, 6)
                                item["avg_buy_price"] = round(est_new_avg, 6)
                        db.save_setting("custom_demo_holdings", cdemo)
                        st.session_state["force_run_cycle"] = True
                    else:
                        histories = {
                            h.coingecko_id: db.get_price_history(h.coingecko_id, limit_days=180)
                            for h in cycle.holdings
                        }
                        if "bitcoin" not in histories:
                            histories["bitcoin"] = db.get_price_history("bitcoin", limit_days=180)
                        updated_risk, updated_corr = AnalyticalEngine().analyze_portfolio_risk(
                            holdings=cycle.holdings,
                            price_histories=histories,
                            decision_cfg=db.load_decision_config(),
                            cost_basis_map=updated_cb,
                        )
                        cycle.portfolio_risk = updated_risk
                        cycle.correlation_matrix = updated_corr
                    st.rerun()

        # 3b. Oba wykresy portfela (Alokacja + Korelacje MPT) widoczne naraz w całości bez przełącznika i bez suwaków
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        c_alloc, c_corr = st.columns(2, gap="large")
        with c_alloc:
            render_html_safe(
                '<div class="section-title">Alokacja kapitału</div>'
                f'<div class="section-caption">Udział poszczególnych aktywów w portfelu ({len(cycle.holdings)} pozycji).</div>'
            )
            alloc_df = (
                pd.DataFrame([{"Aktywo": h.symbol, "Wartość": h.value_usd} for h in cycle.holdings])
                .sort_values("Wartość", ascending=False)
                .reset_index(drop=True)
            )
            glass_colors = [
                "rgba(194, 125, 14, 0.84)",   # Warm Ochre Gold (główne aktywo)
                "rgba(43, 48, 58, 0.82)",     # Charcoal Glass
                "rgba(21, 106, 130, 0.82)",   # Slate Petrol Glass
                "rgba(20, 108, 67, 0.80)",    # Emerald Sage Glass
                "rgba(130, 124, 113, 0.72)",  # Warm Stone Glass
                "rgba(166, 98, 38, 0.78)",    # Bronze Amber Glass
                "rgba(74, 88, 124, 0.78)",    # Muted Indigo Glass
            ]
            slice_colors = [glass_colors[i % len(glass_colors)] for i in range(len(alloc_df))]

            fig_pie = go.Figure()
            # Zewnętrzna świetlista poświata pierścienia szkła (subtelny obrys Liquid Glass)
            fig_pie.add_trace(
                go.Pie(
                    values=[1],
                    labels=[""],
                    hole=0.61,
                    domain=dict(x=[0.0, 1.0], y=[0.0, 1.0]),
                    marker=dict(
                        colors=["rgba(255, 255, 255, 0.42)"],
                        line=dict(color="rgba(194, 125, 14, 0.24)", width=1.6),
                    ),
                    textinfo="none",
                    hoverinfo="skip",
                    showlegend=False,
                    sort=False,
                )
            )
            # Wewnętrzna matowa soczewka szkła idealnie wpisana w środek pierścienia (stały okrąg przy każdej szerokości)
            fig_pie.add_trace(
                go.Pie(
                    values=[1],
                    labels=[""],
                    hole=0.0,
                    domain=dict(x=[0.20, 0.80], y=[0.20, 0.80]),
                    marker=dict(
                        colors=["rgba(255, 255, 255, 0.66)"],
                        line=dict(color="rgba(255, 255, 255, 0.96)", width=2.4),
                    ),
                    textinfo="none",
                    hoverinfo="skip",
                    showlegend=False,
                    sort=False,
                )
            )
            # Główny półprzezroczysty pierścień alokacji Liquid Glass z jasnymi świetlistymi fugami
            fig_pie.add_trace(
                go.Pie(
                    labels=alloc_df["Aktywo"],
                    values=alloc_df["Wartość"],
                    hole=0.64,
                    domain=dict(x=[0.02, 0.98], y=[0.02, 0.98]),
                    direction="clockwise",
                    rotation=90,
                    sort=False,
                    pull=[0.026] * len(alloc_df),
                    marker=dict(
                        colors=slice_colors,
                        line=dict(color="rgba(255, 255, 255, 0.92)", width=2.8),
                    ),
                    textposition="outside",
                    texttemplate="<b>%{label}</b><br><span style='color:#5B6068'>%{percent:.1%}</span>",
                    textfont=dict(
                        family="Inter, Segoe UI, Arial, sans-serif",
                        size=11.5,
                        color="#1D1F23",
                    ),
                    outsidetextfont=dict(color="#1D1F23"),
                    hovertemplate=(
                        "<b>%{label}</b><br>"
                        "Wartość: <b>$%{value:,.2f}</b><br>"
                        "Udział: <b>%{percent:.1%}</b><extra></extra>"
                    ),
                    showlegend=False,
                )
            )
            apply_chart_theme(fig_pie, height=370)
            pos_cnt = len(cycle.holdings)
            pos_word = "pozycja" if pos_cnt == 1 else ("pozycje" if 2 <= pos_cnt % 10 <= 4 and not (12 <= pos_cnt % 100 <= 14) else "pozycji")
            fig_pie.update_layout(
                autosize=True,
                showlegend=False,
                hoverlabel=dict(
                    bgcolor="rgba(246, 245, 239, 0.96)",
                    bordercolor="rgba(194, 125, 14, 0.65)",
                    font=dict(family="Inter, Segoe UI, sans-serif", color="#1D1F23", size=12),
                ),
                annotations=[
                    dict(
                        text=(
                            f"<span style='font-size:17px;color:#1D1F23'><b>${risk.total_value_usd:,.0f}</b></span>"
                            f"<br><span style='font-size:10.5px;color:#915906;letter-spacing:1px'><b>PORTFEL</b></span>"
                            f"<br><span style='font-size:10.5px;color:#5B6068'>{pos_cnt} {pos_word}</span>"
                        ),
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        align="center",
                    )
                ],
                margin=dict(l=48, r=48, t=38, b=42),
            )
            st.plotly_chart(fig_pie, width="stretch", config={"displayModeBar": False, "responsive": True})

        with c_corr:
            render_html_safe(
                '<div class="section-title">Macierz korelacji</div>'
                f'<div class="section-caption">Średnia korelacja par: <strong>{risk.avg_pairwise_correlation:+.2f}</strong> w skali od -1 do +1.</div>'
            )
            if not cycle.correlation_matrix.empty:
                fig_corr = go.Figure(
                    data=go.Heatmap(
                        z=cycle.correlation_matrix.values,
                        x=cycle.correlation_matrix.columns,
                        y=cycle.correlation_matrix.index,
                        zmin=-1.0,
                        zmax=1.0,
                        showscale=False,
                        colorscale=[
                            [0.0, "#C41230"],
                            [0.25, "#F2B8C1"],
                            [0.5, "#F8F8F5"],
                            [0.75, "#B7DEC8"],
                            [1.0, "#0A7A3E"],
                        ],
                        text=cycle.correlation_matrix.values.round(2),
                        texttemplate="<b>%{text}</b>",
                        textfont=dict(family="JetBrains Mono, Consolas, monospace", size=12, color="#0A0A0A"),
                    )
                )
                apply_chart_theme(fig_corr, height=370)
                fig_corr.update_layout(autosize=True, margin=dict(l=48, r=24, t=28, b=40))
                fig_corr.update_xaxes(fixedrange=True, showgrid=False)
                fig_corr.update_yaxes(fixedrange=True, autorange="reversed", showgrid=False)
                st.plotly_chart(fig_corr, width="stretch", config={"displayModeBar": False, "responsive": True})
            else:
                st.caption("Wymagane co najmniej 2 ryzykowne aktywa do wyznaczenia korelacji.")
    else:
        st.info("Brak wykrytych aktywów w portfelu.")

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    st.divider()

    # 4. Kolejka decyzji Human-in-the-Loop z kolorowymi, pogrubionymi nagłówkami przed rozwinięciem
    h_col, p_col = st.columns([3.8, 1.0])
    with h_col:
        render_html_safe('<div class="section-title">Rekomendacje do decyzji</div>')
    with p_col:
        render_help_popover(
            ["combined_score", "technical_score", "sentiment_nlp", "confidence"],
            button_label="Jak czytać oceny?",
        )

    rec_filter = st.radio(
        "Filtr rekomendacji",
        options=["Wszystkie", "Oczekujące", "Blokady Ochronne"],
        horizontal=True,
        label_visibility="collapsed",
        key="overview_rec_filter",
    )

    filtered = latest_portfolio_recs
    if rec_filter == "Oczekujące":
        filtered = [r for r in latest_portfolio_recs if r.hitl_status == "PENDING"]
    elif rec_filter == "Blokady Ochronne":
        filtered = [r for r in latest_portfolio_recs if r.protective_override]

    if not filtered:
        st.success("Brak rekomendacji spełniających wybrany filtr.")
    else:
        first_override_id = next((r.rec_id for r in filtered if r.protective_override and r.hitl_status == "PENDING"), None)

        holding_by_id = {h.coingecko_id: h for h in cycle.holdings}
        for rec in filtered:
            rule_pl = RULE_LABELS_PL.get(rec.rule_triggered, rec.rule_triggered)
            exp_title = format_expander_rec_title(
                symbol=rec.symbol,
                action=rec.action,
                confidence=rec.confidence,
                combined_score=rec.combined_score,
                hitl_status=rec.hitl_status,
                protective_override=rec.protective_override,
                is_gemini=is_gemini_rationale(rec.rationale),
                price_str=format_usd(rec.current_price),
            )
            trig = sl_tp_map.get(rec.coingecko_id)
            if trig:
                badge_clr = "red" if trig["status"] == "STOP_LOSS" else "green"
                exp_title = f"{exp_title}  ·  :{badge_clr}-badge[{trig['status'].replace('_', '-')}]"

            with st.expander(exp_title, expanded=(rec.rec_id == first_override_id)):
                sl_tp_pill = ""
                if trig:
                    if trig["status"] == "STOP_LOSS":
                        sl_tp_pill = f'<span class="pill pill-override">{html.escape(str(trig["badge"]))}</span>'
                    else:
                        sl_tp_pill = (
                            f'<span class="pill" style="color:var(--sw-green);border-color:var(--sw-green);background:rgba(16,185,129,0.14);margin-left:6px;">'
                            f'{html.escape(str(trig["badge"]))}</span>'
                        )
                render_html_safe(
                    f'<div class="crypto-inline-hdr" style="margin-bottom:8px;">'
                    f'{render_crypto_icon_img(rec.symbol, size=24)}'
                    f'<strong style="font-size:1.02rem;color:var(--sw-ink);">{html.escape(rec.symbol)}</strong>'
                    f'{render_action_badge(rec.action, rec.protective_override, rec.hitl_status, is_gemini=is_gemini_rationale(rec.rationale))}'
                    f'<span class="pill pill-soft">{html.escape(rule_pl)}</span>'
                    f'{sl_tp_pill}'
                    f'</div>'
                )

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Cena", format_usd(rec.current_price))
                s2.metric("Wynik łączny", f"{rec.combined_score:+.2f}", help=get_help_text("combined_score"))
                s3.metric("Analiza techniczna", f"{rec.technical_score:+.2f}", help=get_help_text("technical_score"))
                s4.metric("Sentyment NLP (GPR)", f"{rec.sentiment_score:+.2f}", help=get_help_text("sentiment_nlp"))

                h_info = holding_by_id.get(rec.coingecko_id)
                if h_info and h_info.avg_buy_price and h_info.avg_buy_price > 0 and h_info.unrealized_pnl_pct is not None and not h_info.is_stablecoin:
                    pnl_usd_s = f"{h_info.unrealized_pnl_usd:+,.2f}$" if h_info.unrealized_pnl_usd is not None else ""
                    st.caption(
                        f"Twoja pozycja: śr. cena zakupu **{format_usd(h_info.avg_buy_price)}** · "
                        f"niezrealizowany PnL: **{h_info.unrealized_pnl_pct:+.1f}%** ({pnl_usd_s}) "
                        f"— *kontekst zarządzania pozycją (sygnał rynkowy powyżej jest od niego niezależny).*"
                    )

                render_formatted_rationale(rec.rationale, rec.protective_override)

                if rec.rec_id is not None:
                    c_note, c_acc, c_rej, c_def = st.columns([3.4, 1, 1, 1])
                    with c_note:
                        note = st.text_input(
                            "Notatka",
                            value=rec.hitl_note,
                            key=f"hitl_note_{rec.rec_id}",
                            label_visibility="collapsed",
                            placeholder="Opcjonalna notatka do dziennika decyzji...",
                        )
                    with c_acc:
                        if st.button("Zatwierdź", icon=":material/check:", key=f"acc_{rec.rec_id}", width="stretch"):
                            db.update_hitl_decision(rec.rec_id, "ACCEPTED", note)
                            st.rerun()
                    with c_rej:
                        if st.button("Odrzuć", icon=":material/close:", key=f"rej_{rec.rec_id}", width="stretch"):
                            db.update_hitl_decision(rec.rec_id, "REJECTED", note)
                            st.rerun()
                    with c_def:
                        if st.button("Odłóż", icon=":material/schedule:", key=f"def_{rec.rec_id}", width="stretch"):
                            db.update_hitl_decision(rec.rec_id, "DEFERRED", note)
                            st.rerun()
