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

    # Górny pasek: alerty po lewej, dyskretny przycisk objaśnień po prawej
    top_l, top_r = st.columns([4.2, 1.3])
    with top_l:
        unread_alerts = db.get_alerts(unread_only=True, limit=10)
        if unread_alerts:
            crit_cnt = sum(1 for a in unread_alerts if a.severity == "CRITICAL")
            label = (
                f"Aktywne alerty ({len(unread_alerts)}, w tym {crit_cnt} krytyczne) — kliknij, aby rozwinąć"
                if crit_cnt
                else f"Aktywne powiadomienia ({len(unread_alerts)}) — kliknij, aby rozwinąć"
            )
            with st.expander(label, expanded=False, icon=":material/warning:" if crit_cnt else ":material/notifications:"):
                c_info, c_btn = st.columns([4, 1])
                with c_info:
                    st.caption("Alerty generowane asynchronicznie przez Agenta AI na podstawie ryzyka VaR, GPR i Blokad Ochronnych.")
                with c_btn:
                    if st.button("Oznacz wszystkie", icon=":material/check:", key="ack_all_alerts", width="stretch"):
                        db.mark_all_alerts_read()
                        st.rerun()

                for alert in unread_alerts:
                    col_a, col_ok = st.columns([6, 1])
                    with col_a:
                        render_alert_box(alert.title, alert.message, alert.severity)
                    with col_ok:
                        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                        if alert.alert_id and st.button("OK", icon=":material/check:", key=f"ack_{alert.alert_id}", width="stretch"):
                            db.mark_alert_read(alert.alert_id)
                            st.rerun()
        else:
            st.caption("Brak nieprzeczytanych alertów krytycznych.")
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
            "Dzienny VaR (95%)",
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
            f"Podwyższone ({macro.gpr_spike_ratio:.2f}x średniej)"
            if macro.gpr_is_elevated
            else f"W normie ({macro.gpr_spike_ratio:.2f}x średniej)"
        )
        render_kpi_card(
            "Ryzyko geopolityczne (GPR)",
            f"{macro.gpr_value:.1f} pkt",
            gpr_sub,
            tone=gpr_tone,
            help_text=get_help_text("gpr"),
        )

    # Ostrzeżenie behawioralne (efekt dyspozycji na bazie wpisanych cen zakupu)
    if risk.disposition_effect_warning:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        render_alert_box(
            "Ostrzeżenie behawioralne — efekt dyspozycji (PnL)",
            risk.disposition_effect_warning,
            severity="WARNING",
        )

    # Podsumowanie strategiczne Gemini AI (widoczne gdy opcja Gemini jest aktywna)
    ai_summary = getattr(cycle, "portfolio_ai_summary", "")
    if ai_summary:
        summary_html = (
            '<div class="gemini-summary-box">'
            f'<div class="gemini-summary-header">{svg_icon("ai", "#A66A00")}Komentarz strategiczny Gemini AI dla Twojego portfela</div>'
            f'<div>{html.escape(ai_summary)}</div>'
            '</div>'
        )
        render_html_safe(summary_html)

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    # 3. Struktura portfela na pełnej szerokości + szczegóły ilościowe CAPM z pogrubieniami i kolorowaniem
    latest_portfolio_recs = db.get_latest_recommendations(scope="PORTFOLIO", limit=15)
    rec_by_asset = {r.coingecko_id: r for r in latest_portfolio_recs}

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
            row = {
                "Ikona": get_crypto_icon_data_uri(h.symbol),
                "Aktywo": h.symbol,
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

        with st.expander("Szczegóły ilościowe pozycji i model CAPM (RSI, ATR, ADX, VaR, Treynor, Alfa)", expanded=False, icon=":material/analytics:"):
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

        with st.expander("Wpisz ceny zakupu (niezrealizowany PnL i efekt dyspozycji)", expanded=False, icon=":material/payments:"):
            st.caption(
                "Podaj średnią cenę zakupu (USD) dla posiadanych aktywów — system wyliczy niezrealizowany PnL "
                "oraz ostrzeże przed błędem behawioralnym (efektem dyspozycji). Pozostaw 0, aby pominąć."
            )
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
                    c_cb1, c_cb2 = st.columns(2)
                    save_cb = c_cb1.form_submit_button("Zapisz i przelicz PnL", icon=":material/save:", type="primary", width="stretch")
                    clear_cb = c_cb2.form_submit_button("Wyczyść ceny zakupu", icon=":material/delete:", width="stretch")

                    if save_cb or clear_cb:
                        new_map = {} if clear_cb else {k: v for k, v in cb_inputs.items() if v > 0}
                        db.save_setting("portfolio_cost_basis", new_map)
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

        # 3b. Oba wykresy portfela (Alokacja + Korelacje MPT) widoczne naraz w całości bez przełącznika i bez suwaków
        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        c_alloc, c_corr = st.columns(2, gap="large")
        with c_alloc:
            render_html_safe(
                '<div class="section-title">Alokacja kapitału</div>'
                f'<div class="section-caption">Udział poszczególnych aktywów w portfelu ({len(cycle.holdings)} pozycji).</div>'
            )
            alloc_df = pd.DataFrame([{"Aktywo": h.symbol, "Wartość": h.value_usd} for h in cycle.holdings])
            fig_pie = px.pie(
                alloc_df,
                values="Wartość",
                names="Aktywo",
                hole=0.60,
                color_discrete_sequence=["#D48806", "#111111", "#0E7490", "#0A7A3E", "#A1A1AA"],
            )
            fig_pie.update_traces(
                textposition="outside",
                textinfo="label+percent",
                textfont=dict(size=12, color="#0A0A0A"),
                pull=0.02,
                marker=dict(line=dict(color="#111111", width=1.2)),
            )
            apply_chart_theme(fig_pie, height=370)
            fig_pie.update_layout(
                autosize=True,
                showlegend=False,
                annotations=[
                    dict(
                        text=f"<b>${risk.total_value_usd:,.0f}</b><br><span style='font-size:11.5px;color:#3F3F46'>Portfel</span>",
                        x=0.5, y=0.5, font_size=15, showarrow=False, font_color="#0A0A0A",
                    )
                ],
                margin=dict(l=52, r=52, t=44, b=52),
            )
            st.plotly_chart(fig_pie, width="stretch", config={"displayModeBar": False, "responsive": True})

        with c_corr:
            render_html_safe(
                '<div class="section-title">Macierz korelacji (MPT)</div>'
                f'<div class="section-caption">Średnia korelacja par: <strong>{risk.avg_pairwise_correlation:+.2f}</strong> (od -1 do +1).</div>'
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
    h_col, f_col, p_col = st.columns([2.1, 1.5, 0.9])
    with h_col:
        render_html_safe(
            '<div class="section-title">Rekomendacje do decyzji (Human-in-the-Loop)</div>'
            '<div class="section-caption">Rozwiń pozycję, aby zobaczyć pełne uzasadnienie i zatwierdzić lub odrzucić sygnał.</div>'
        )
    with f_col:
        rec_filter = st.radio(
            "Filtr rekomendacji",
            options=["Wszystkie", "Oczekujące", "Blokady Ochronne"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with p_col:
        render_help_popover(
            ["combined_score", "technical_score", "sentiment_nlp", "confidence"],
            button_label="Jak czytać oceny?",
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

            with st.expander(exp_title, expanded=(rec.rec_id == first_override_id)):
                render_html_safe(
                    f'<div class="crypto-inline-hdr" style="margin-bottom:8px;">'
                    f'{render_crypto_icon_img(rec.symbol, size=24)}'
                    f'<strong style="font-size:1.02rem;color:#0A0A0A;">{html.escape(rec.symbol)}</strong>'
                    f'{render_action_badge(rec.action, rec.protective_override, rec.hitl_status, is_gemini=is_gemini_rationale(rec.rationale))}'
                    f'<span class="pill pill-soft">{html.escape(rule_pl)}</span>'
                    f'</div>'
                )

                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Cena", format_usd(rec.current_price))
                s2.metric("Wynik łączny", f"{rec.combined_score:+.2f}", help=get_help_text("combined_score"))
                s3.metric("Analiza techniczna", f"{rec.technical_score:+.2f}", help=get_help_text("technical_score"))
                s4.metric("Sentyment NLP (GPR)", f"{rec.sentiment_score:+.2f}", help=get_help_text("sentiment_nlp"))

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
