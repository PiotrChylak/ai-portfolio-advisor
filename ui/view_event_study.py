"""
Widok 2: Wykres Analityczny i Analiza Zdarzeń (Event Study).
Zawiera pływający przycisk „Jak czytać wskaźniki?”, natywne tooltipy i kolorowane wyniki AR/CAR.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agents.brain import AnalysisCycleResult
from config import ASSET_METADATA, MARKET_WATCHLIST, SAFE_HAVEN_ASSETS
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine
from testing.events_study import EventStudyAnalyzer
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import (
    MACD_LABELS_PL,
    RSI_LABELS_PL,
    apply_chart_theme,
    format_usd,
    get_help_text,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    style_signals_dataframe,
)


def render_event_study_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    available_ids = list(dict.fromkeys(
        ([h.coingecko_id for h in cycle.holdings] if cycle else []) + active_wl + SAFE_HAVEN_ASSETS
    ))

    c_asset, c_days, c_mode, c_opt, c_help = st.columns([1.5, 0.85, 1.35, 1.25, 1.05])
    with c_asset:
        selected_asset = st.selectbox(
            "Instrument",
            options=available_ids,
            format_func=lambda cid: f"{catalog.get(cid, {}).get('symbol', cid.upper())} — {catalog.get(cid, {}).get('name', cid.title())}",
        )
    with c_days:
        days_window = st.selectbox("Zakres", options=[30, 60, 90, 180, 365], index=2, format_func=lambda d: f"{d} dni", key="ev_days")
    with c_mode:
        chart_mode = st.radio(
            "Układ wykresu",
            options=["Czysty (Cena + Zdarzenia)", "Pełny (+ RSI i MACD)"],
            horizontal=True,
        )
    with c_opt:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        show_candles = st.checkbox("Świece OHLC", value=True, help=get_help_text("ohlc"))
        show_markers = st.checkbox("Znaczniki Social/RSS", value=True)
    with c_help:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["ohlc", "sma_ema", "rsi", "macd", "atr", "adx", "williams_r", "stochastic", "technical_score", "ar_1d", "car_3d", "var_95", "volatility"],
            button_label="Jak czytać wykres?",
        )

    raw_df = db.get_price_history(selected_asset, limit_days=days_window)
    if raw_df.empty:
        st.warning("Brak danych historycznych. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    engine = AnalyticalEngine()
    daily_df = engine._normalize_to_daily(raw_df)
    df = engine.enrich_dataframe(daily_df)
    sym = catalog.get(selected_asset, {}).get("symbol", selected_asset.upper())
    name_pl = catalog.get(selected_asset, {}).get("name", sym)
    tech = engine.analyze_asset(selected_asset, sym, daily_df)

    render_html_safe(
        f'<div class="crypto-inline-hdr" style="margin:2px 0 10px 0;">'
        f'{render_crypto_icon_img(sym, size=26)}'
        f'<span style="font-size:1.08rem;font-weight:900;color:#0A0A0A;">{sym}</span>'
        f'<span style="font-size:0.9rem;color:#3F3F46;font-weight:600;">{name_pl} · okno {days_window} dni</span>'
        f'</div>'
    )

    trend_pl = {"UPTREND": "Wzrostowy", "DOWNTREND": "Spadkowy", "NEUTRAL": "Boczny"}.get(tech.trend_direction, "Boczny")
    trend_tone = "good" if tech.trend_direction == "UPTREND" else ("bad" if tech.trend_direction == "DOWNTREND" else "neutral")
    rsi_val_str = f"{tech.rsi:.1f}" if tech.rsi is not None else "b/d"
    rsi_tone = "bad" if (tech.rsi and tech.rsi >= 70) else ("good" if (tech.rsi and tech.rsi <= 30) else "neutral")

    m1, m2, m3, m4 = st.columns(4, gap="medium")
    with m1:
        render_kpi_card(
            f"Kurs {sym}", format_usd(tech.current_price), f"Trend: {trend_pl}",
            tone=trend_tone, help_text=get_help_text("sma_ema"),
        )
    with m2:
        macd_pl = MACD_LABELS_PL.get(tech.macd_signal, tech.macd_signal)
        render_kpi_card(
            "Wynik techniczny", f"{tech.technical_score:+.2f}", f"MACD: {macd_pl}",
            tone=trend_tone, help_text=f"{get_help_text('technical_score')} {get_help_text('macd')}",
        )
    with m3:
        rsi_pl = RSI_LABELS_PL.get(tech.rsi_signal, tech.rsi_signal)
        render_kpi_card(
            "Oscylator RSI (14)", rsi_val_str, rsi_pl,
            tone=rsi_tone, help_text=get_help_text("rsi"),
        )
    with m4:
        render_kpi_card(
            "Ryzyko VaR 95% (1D)", f"{tech.var_95_daily_pct:.2f}%", f"Zmienność roczna: {tech.volatility_annual:.0f}%",
            help_text=f"{get_help_text('var_95')} {get_help_text('volatility')}",
        )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

    news_items = db.get_news_items(asset_id=selected_asset, limit=120)
    has_real_news = any("(Demo)" not in n.source for n in news_items)
    ev_analyzer = EventStudyAnalyzer()
    markers = (
        ev_analyzer.build_event_markers(
            df, news_items, asset_id=selected_asset, max_markers=14, include_demo=not has_real_news
        )
        if show_markers
        else []
    )

    full_mode = chart_mode.startswith("Pełny")
    if full_mode:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.56, 0.22, 0.22],
            subplot_titles=(f"{sym}/USD — Cena, Średnie i Zdarzenia", "RSI (14)", "MACD (12, 26, 9)"),
        )
    else:
        fig = make_subplots(rows=1, cols=1)

    has_ohlc_spread = (
        {"open", "high", "low", "price"}.issubset(df.columns)
        and (df["high"] > df["low"]).sum() >= max(3, len(df) // 4)
    )
    if show_candles and has_ohlc_spread:
        fig.add_trace(
            go.Candlestick(
                x=df["timestamp"],
                open=df["open"],
                high=df["high"],
                low=df["low"],
                close=df["price"],
                name=f"Świece OHLC {sym}",
                increasing_line_color="#0A7A3E",
                decreasing_line_color="#C41230",
                increasing_fillcolor="rgba(10, 122, 62, 0.55)",
                decreasing_fillcolor="rgba(196, 18, 48, 0.55)",
            ),
            row=1, col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df["timestamp"],
                y=df["price"],
                mode="lines",
                name=f"Cena {sym}",
                line=dict(color="#0A0A0A", width=2.4),
                fill="tozeroy",
                fillcolor="rgba(10, 10, 10, 0.06)",
            ),
            row=1, col=1,
        )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"], y=df["sma_short"],
            mode="lines", name="SMA 20",
            line=dict(color="#D48806", width=1.6, dash="dot"),
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp"], y=df["sma_long"],
            mode="lines", name="SMA 50",
            line=dict(color="#0E7490", width=1.6),
        ),
        row=1, col=1,
    )

    if markers:
        pos_m = [m for m in markers if m.sentiment_label == "POSITIVE"]
        neg_m = [m for m in markers if m.sentiment_label == "NEGATIVE"]
        neu_m = [m for m in markers if m.sentiment_label == "NEUTRAL"]

        def _hover(m) -> str:
            geo = " • GEOPOLITYKA" if m.is_geopolitical else ""
            return (
                f"<b>{m.source}{geo}</b><br>"
                f"{m.title[:90]}<br>"
                f"Sentyment (GPR): {m.gpr_adjusted_score:+.2f} | AR +1D: {m.abnormal_return_1d_pct:+.2f}% | CAR +3D: {m.car_3d_pct:+.2f}%"
            )

        if pos_m:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m in pos_m], y=[m.price for m in pos_m],
                    mode="markers", name="Impuls pozytywny",
                    marker=dict(symbol="triangle-up", size=12, color="#0A7A3E", line=dict(width=1.2, color="#0A0A0A")),
                    hovertext=[_hover(m) for m in pos_m], hoverinfo="text+x+y",
                ),
                row=1, col=1,
            )
        if neg_m:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m in neg_m], y=[m.price for m in neg_m],
                    mode="markers", name="Impuls negatywny / Szok",
                    marker=dict(symbol="triangle-down", size=13, color="#C41230", line=dict(width=1.2, color="#0A0A0A")),
                    hovertext=[_hover(m) for m in neg_m], hoverinfo="text+x+y",
                ),
                row=1, col=1,
            )
        if neu_m:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m in neu_m], y=[m.price for m in neu_m],
                    mode="markers", name="Wiadomość makro",
                    marker=dict(symbol="diamond", size=9, color="#D48806", line=dict(width=1, color="#0A0A0A")),
                    hovertext=[_hover(m) for m in neu_m], hoverinfo="text+x+y",
                ),
                row=1, col=1,
            )

    if full_mode:
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["rsi"], mode="lines", name="RSI(14)", line=dict(color="#111111", width=1.8)),
            row=2, col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="#C41230", opacity=0.65, row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#0A7A3E", opacity=0.65, row=2, col=1)

        hist_colors = ["#0A7A3E" if (v or 0) >= 0 else "#C41230" for v in df["macd_hist"].fillna(0)]
        fig.add_trace(
            go.Bar(x=df["timestamp"], y=df["macd_hist"], name="Histogram", marker_color=hist_colors, opacity=0.65),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["macd_line"], mode="lines", name="MACD", line=dict(color="#0A0A0A", width=1.5)),
            row=3, col=1,
        )
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["macd_signal"], mode="lines", name="Signal", line=dict(color="#D48806", width=1.6)),
            row=3, col=1,
        )
        fig.update_yaxes(range=[0, 100], row=2, col=1)

    apply_chart_theme(fig, height=700 if full_mode else 460)
    fig.update_layout(
        hovermode="x unified",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig, width="stretch")

    # Rozszerzony zestaw wskaźników OHLC z Rozdz. 1.3 pracy (zwinięty dla zachowania czystości widoku)
    with st.expander("Wskaźniki rozszerzone z Rozdz. 1.3 (ATR, ADX, Williams %R, Stochastic %K/%D)", expanded=False, icon=":material/analytics:"):
        adx_v = tech.adx_14
        adx_desc = (
            "Silny trend (>25)" if (adx_v is not None and adx_v >= 25)
            else ("Umiarkowany trend (20–25)" if (adx_v is not None and adx_v >= 20) else "Konsolidacja / słaby trend (<20)")
        )
        wr_v = tech.williams_r
        wr_desc = (
            "Wykupienie (>-20)" if (wr_v is not None and wr_v > -20)
            else ("Wyprzedanie (<-80)" if (wr_v is not None and wr_v < -80) else "Strefa neutralna")
        )
        sk_v, sd_v = tech.stoch_k, tech.stoch_d
        st_desc = (
            "Wykupienie (>80)" if (sk_v is not None and sk_v > 80)
            else ("Wyprzedanie (<20)" if (sk_v is not None and sk_v < 20) else "Strefa neutralna")
        )

        e1, e2, e3, e4 = st.columns(4, gap="medium")
        with e1:
            render_kpi_card(
                "ATR (14) — Zmienność",
                format_usd(tech.atr_14) if tech.atr_14 is not None else "b/d",
                f"{tech.atr_pct:.2f}% bieżącego kursu" if tech.atr_pct is not None else "Brak danych",
                help_text=get_help_text("atr"),
            )
        with e2:
            render_kpi_card(
                "ADX (14) — Siła trendu",
                f"{adx_v:.1f}" if adx_v is not None else "b/d",
                adx_desc,
                tone="good" if (adx_v is not None and adx_v >= 25) else "neutral",
                help_text=get_help_text("adx"),
            )
        with e3:
            render_kpi_card(
                "Williams %R (14)",
                f"{wr_v:.1f}" if wr_v is not None else "b/d",
                wr_desc,
                tone="bad" if (wr_v is not None and wr_v > -20) else ("good" if (wr_v is not None and wr_v < -80) else "neutral"),
                help_text=get_help_text("williams_r"),
            )
        with e4:
            render_kpi_card(
                "Stochastic (%K / %D)",
                f"{sk_v:.1f} / {sd_v:.1f}" if (sk_v is not None and sd_v is not None) else "b/d",
                st_desc,
                tone="bad" if (sk_v is not None and sk_v > 80) else ("good" if (sk_v is not None and sk_v < 20) else "neutral"),
                help_text=get_help_text("stochastic"),
            )

        if {"stoch_k", "stoch_d", "adx_14"}.issubset(df.columns) and df["stoch_k"].notna().any():
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            fig_ext = go.Figure()
            fig_ext.add_trace(go.Scatter(x=df["timestamp"], y=df["stoch_k"], mode="lines", name="Stoch %K", line=dict(color="#111111", width=1.8)))
            fig_ext.add_trace(go.Scatter(x=df["timestamp"], y=df["stoch_d"], mode="lines", name="Stoch %D", line=dict(color="#C27C0E", width=1.5, dash="dot")))
            fig_ext.add_trace(go.Scatter(x=df["timestamp"], y=df["adx_14"], mode="lines", name="ADX (14)", line=dict(color="#2F5BEA", width=1.8)))
            fig_ext.add_hline(y=80, line_dash="dash", line_color="#D7263D", opacity=0.45)
            fig_ext.add_hline(y=20, line_dash="dash", line_color="#00B806", opacity=0.45)
            apply_chart_theme(fig_ext, height=240, title=f"Oscylator Stochastyczny (%K/%D) i ADX(14) — {sym}")
            fig_ext.update_yaxes(range=[0, 100])
            fig_ext.update_layout(
                margin=dict(l=16, r=16, t=54, b=44),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
            )
            st.plotly_chart(fig_ext, width="stretch")

    if markers:
        render_html_safe(
            '<div class="section-title">Kluczowe zdarzenia informacyjne na wykresie (Event Study)</div>'
            '<div class="section-caption">Kolory AR +1D i CAR +3D pokazują ponadprzeciętną reakcję ceny po publikacji wiadomości.</div>'
        )
        ev_rows = [
            {
                "Data": m.timestamp.strftime("%Y-%m-%d"),
                "Źródło": m.source,
                "Wiadomość": m.title[:95],
                "Sentyment (GPR)": f"{m.gpr_adjusted_score:+.2f}",
                "AR +1D": f"{m.abnormal_return_1d_pct:+.2f}%",
                "CAR +3D": f"{m.car_3d_pct:+.2f}%",
                "Link": m.url,
            }
            for m in reversed(markers[:8])
        ]
        ev_df = pd.DataFrame(ev_rows)
        st.dataframe(
            style_signals_dataframe(ev_df, delta_cols=["Sentyment (GPR)", "AR +1D", "CAR +3D"]),
            width="stretch",
            hide_index=True,
            column_config={
                "Sentyment (GPR)": st.column_config.TextColumn("Sentyment (GPR)", help=get_help_text("sentiment_nlp")),
                "AR +1D": st.column_config.TextColumn("AR +1D", help=get_help_text("ar_1d")),
                "CAR +3D": st.column_config.TextColumn("CAR +3D", help=get_help_text("car_3d")),
                "Link": st.column_config.LinkColumn("Źródło", display_text="Otwórz ↗"),
            },
        )
