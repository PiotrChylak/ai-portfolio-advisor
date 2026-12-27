"""
Widok: Skaner Okazji Rynkowych (niezależny od stanu portfela użytkownika).
Ocenia szeroki rynek najpłynniejszych kryptowalut (Binance Live + fallback SQLite) pod kątem
wejścia świeżym kapitałem, łącząc matematykę (Z-Score 60D, Bollinger %B, RSI, Williams %R,
wybicia trendowe z wolumenem, filtr „spadającego noża”) z analizą sentymentu NLP/GPR.
"""

from __future__ import annotations

import html
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.brain import AnalysisCycleResult
from database.db_manager import DatabaseManager
from modules.opportunity_scanner import (
    MarketOpportunity,
    get_asset_description,
    scan_market_opportunities,
)
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import get_crypto_icon_data_uri, render_crypto_icon_img
from ui.styles import (
    apply_chart_theme,
    format_usd,
    get_help_text,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    render_mini_stats_strip,
    style_signals_dataframe,
)


@st.cache_data(ttl=600, show_spinner=False)
def _cached_market_scan(
    db_path: str,
    offline_mode: bool,
    portfolio_ids_key: tuple[str, ...],
    watchlist_ids_key: tuple[str, ...],
    fg_val: float,
    gpr_val: float,
    gpr_ma: float,
    scan_nonce: int,
) -> tuple[list[MarketOpportunity], str]:
    """Buforowany (10 min) skan szerokiego rynku współdzielony przez zakładkę Okazje i górny pasek."""
    _ = scan_nonce  # wymuszenie odświeżenia po kliknięciu przycisku „Skanuj ponownie”
    from core.models import BehavioralMacroSnapshot

    db = DatabaseManager(db_path=db_path)
    ratio = round(gpr_val / max(gpr_ma, 1.0), 3)
    macro = BehavioralMacroSnapshot(
        fear_greed_value=fg_val,
        gpr_value=gpr_val,
        gpr_ma_30=gpr_ma,
        gpr_spike_ratio=ratio,
        gpr_is_elevated=ratio >= 1.25,
    )
    return scan_market_opportunities(
        db=db,
        macro=macro,
        portfolio_ids=set(portfolio_ids_key),
        watchlist_ids=set(watchlist_ids_key),
        offline_mode=offline_mode,
        max_assets=32,
    )


def get_market_opportunities_cached(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
) -> tuple[list[MarketOpportunity], str]:
    """Pobiera buforowany wynik skanu szerokiego rynku dla bieżącej sesji."""
    port_ids = tuple(sorted({h.coingecko_id for h in (cycle.holdings if cycle else []) if not h.is_stablecoin}))
    wl_ids = tuple(sorted(db.get_active_watchlist()))
    if cycle and cycle.macro_snapshot:
        fg_val = round(float(cycle.macro_snapshot.fear_greed_value), 1)
        gpr_val = round(float(cycle.macro_snapshot.gpr_value), 1)
        gpr_ma = round(float(cycle.macro_snapshot.gpr_ma_30), 1)
    else:
        fg_val, gpr_val, gpr_ma = 50.0, 100.0, 100.0
    nonce = int(st.session_state.get("opp_scan_nonce", 0))
    return _cached_market_scan(
        db_path=db.db_path,
        offline_mode=offline_mode,
        portfolio_ids_key=port_ids,
        watchlist_ids_key=wl_ids,
        fg_val=fg_val,
        gpr_val=gpr_val,
        gpr_ma=gpr_ma,
        scan_nonce=nonce,
    )


def _format_opp_expander_title(o: MarketOpportunity) -> str:
    badge_color = {
        "good": "green",
        "gold": "orange",
        "warn": "orange",
        "bad": "red",
        "neutral": "gray",
    }.get(o.tone, "gray")
    chg_col = "green" if o.change_24h_pct >= 0 else "red"
    parts = [
        f"**{o.symbol}** ({o.name})",
        f":{badge_color}-badge[{o.verdict}]",
        f"·  Wynik **{o.opportunity_score:.0f}/100**",
        f"·  Cena **{format_usd(o.price_usd)}**",
        f"·  24h :{chg_col}[**{o.change_24h_pct:+.2f}%**]",
        f"·  Rabat 90D **{o.drawdown_90d_pct:+.1f}%**",
    ]
    if o.in_portfolio and o.portfolio_action in {"SPRZEDAJ", "WSTRZYMAJ SIĘ"}:
        parts.append(f"·  :red-badge[Portfel: {o.portfolio_action}]")
    elif not o.in_watchlist and not o.in_portfolio:
        parts.append("·  :gray-badge[Szeroki rynek]")
    return "  ".join(parts)


def render_opportunities_tab(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
) -> None:
    """Renderuje zakładkę „Okazje” — skaner szerokiego rynku w separacji od portfela."""
    h_left, h_btn, h_help = st.columns([3.5, 1.0, 1.0])
    with h_left:
        render_html_safe('<div class="section-title">Skaner okazji rynkowych</div>')
    with h_btn:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        if st.button("Skanuj rynek", icon=":material/refresh:", width="stretch", key="opp_rescan_btn"):
            st.session_state["opp_scan_nonce"] = int(st.session_state.get("opp_scan_nonce", 0)) + 1
            st.rerun()
    with h_help:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["z_score", "bollinger_b", "falling_knife", "rsi", "macd", "atr", "sentiment_nlp", "fear_greed"],
            button_label="Jak czytać skaner?",
        )

    with st.spinner("Skanowanie szerokiego rynku kryptowalut (OHLC + NLP)..."):
        opps, source_lbl = get_market_opportunities_cached(db, cycle, offline_mode=offline_mode)

    if not opps:
        st.warning("Brak wystarczających danych rynkowych do skanowania okazji. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    # 1. Cztery zwięzłe karty podsumowania
    confirmed_mr = [o for o in opps if o.setup_kind == "MEAN_REVERSION"]
    confirmed_bo = [o for o in opps if o.setup_kind == "BREAKOUT"]
    knives = [o for o in opps if o.setup_kind == "FALLING_KNIFE"]
    top_opp = opps[0]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Przeskanowany rynek",
            f"{len(opps)} aktywów",
            source_lbl,
            help_text="Płynne pary USDT z całego rynku (wolumen 24h ≥ $10M, bez stablecoinów) plus Twoje śledzone aktywa.",
        )
    with k2:
        total_conf = len(confirmed_mr) + len(confirmed_bo)
        render_kpi_card(
            "Potwierdzone okazje",
            str(total_conf),
            f"Wyprzedanie: {len(confirmed_mr)} • Wybicie: {len(confirmed_bo)}",
            tone="good" if total_conf > 0 else "neutral",
            help_keys=["z_score", "bollinger_b"],
        )
    with k3:
        render_kpi_card(
            "Uwaga: Spadający nóż",
            str(len(knives)),
            "Tanie statystycznie, ale spadek trwa",
            tone="warn" if knives else "neutral",
            help_keys=["falling_knife"],
        )
    with k4:
        render_kpi_card(
            f"Lider skanera: {top_opp.symbol}",
            f"{top_opp.opportunity_score:.0f} / 100",
            f"{top_opp.verdict} ({top_opp.change_24h_pct:+.1f}%)",
            tone="good" if top_opp.tone == "good" else ("warn" if top_opp.tone in {"gold", "warn"} else "neutral"),
            help_keys=["z_score", "sentiment_nlp"],
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Uniwersalne Streszczenie AI dla Skanera Okazji
    opp_ai_ctx = {
        "scanned_assets": len(opps),
        "confirmed_oversold_count": len(confirmed_mr),
        "confirmed_breakout_count": len(confirmed_bo),
        "falling_knives_count": len(knives),
        "top_candidates": [
            {
                "symbol": o.symbol,
                "verdict": o.verdict,
                "score": o.opportunity_score,
                "change_24h_pct": o.change_24h_pct,
                "z_score_60": o.z_score_60,
                "rsi_14": o.rsi_14,
                "nlp": o.nlp_score,
            }
            for o in opps[:5]
        ],
    }
    top3_str = ", ".join(f"**{o.symbol}** ({o.opportunity_score:.0f}/100, {o.verdict})" for o in opps[:3])
    opp_fallback = [
        f"**Obraz szerokiego rynku:** przeskanowano **{len(opps)}** płynnych kryptowalut — wykryto **{len(confirmed_mr)}** wyprzedań, **{len(confirmed_bo)}** wybić trendowych oraz **{len(knives)}** ostrzeżeń „Spadający nóż”.",
        f"**Najciekawsze kandydatury:** {top3_str}.",
        f"**Wskazówka bezpieczeństwa:** aktywa oznaczone jako „Spadający nóż” są tanie statystycznie, lecz ich spadek wciąż przyspiesza — lepiej poczekać na pierwsze oznaki wyhamowania.",
    ]
    render_ai_summary_panel(
        module_key="opportunities_scanner",
        module_title="Okazje rynkowe",
        focus_hint="Wskaż 2–3 najciekawsze okazje z całego rynku, ostrzeż przed spadającymi nożami i podaj krótką wskazówkę ostrożnego wejścia.",
        context_data=opp_ai_ctx,
        fallback_bullets=opp_fallback,
        teaser="Podsumuj najciekawsze okazje cenowe i pułapki z całego rynku.",
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 2. Filtry czytelności
    f1, f2 = st.columns([3.4, 1.2])
    with f1:
        cat_filter = st.radio(
            "Kategoria okazji",
            options=[
                "Najlepsze okazje",
                "Wyprzedanie",
                "Wybicia",
                "Spadający nóż",
                "Spoza portfela",
                "Cały rynek",
            ],
            horizontal=True,
            label_visibility="collapsed",
            key="opp_cat_filter",
        )
    with f2:
        search_q = st.text_input(
            "Szukaj symbolu",
            placeholder="Filtruj np. ETH, SOL, SUI, TAO...",
            label_visibility="collapsed",
            key="opp_search_q",
        ).strip().lower()

    if cat_filter == "Najlepsze okazje":
        filtered = [o for o in opps if o.setup_kind in {"MEAN_REVERSION", "BREAKOUT", "FALLING_KNIFE"}]
        if not filtered:
            filtered = opps[:8]
    elif cat_filter == "Wyprzedanie":
        filtered = [o for o in opps if o.setup_kind == "MEAN_REVERSION"]
    elif cat_filter == "Wybicia":
        filtered = [o for o in opps if o.setup_kind == "BREAKOUT"]
    elif cat_filter == "Spadający nóż":
        filtered = [o for o in opps if o.setup_kind == "FALLING_KNIFE"]
    elif cat_filter == "Spoza portfela":
        filtered = [o for o in opps if not o.in_portfolio and not o.in_watchlist]
    else:
        filtered = list(opps)

    if search_q:
        filtered = [
            o for o in filtered
            if (
                search_q in o.symbol.lower()
                or search_q in o.name.lower()
                or search_q in o.sector.lower()
                or search_q in (o.description or get_asset_description(o.symbol, o.name, o.sector)).lower()
            )
        ]

    if not filtered:
        st.info("Brak aktywów spełniających bieżący filtr. Przełącz kategorię na „Cały przeskanowany rynek”, aby zobaczyć pełny ranking.")
    else:
        # 3. Karty szczegółowe Top kandydatów (max 6 rozwijanych kart, reszta w zwięzłej tabeli)
        render_html_safe(
            f'<div class="section-title">Szczegółowa analiza kandydatów ({min(len(filtered), 6)} z {len(filtered)})</div>'
        )
        active_wl_set = set(db.get_active_watchlist())
        for idx, o in enumerate(filtered[:6]):
            with st.expander(_format_opp_expander_title(o), expanded=(idx == 0)):
                top_l, top_r = st.columns([3.8, 1.3])
                with top_l:
                    render_html_safe(
                        f'<div class="crypto-inline-hdr" style="margin-bottom:4px;">'
                        f'{render_crypto_icon_img(o.symbol, size=24)}'
                        f'<span style="font-size:1.0rem;font-weight:900;color:var(--sw-ink);">{html.escape(o.symbol)} — {html.escape(o.name)}</span>'
                        f'<span class="news-tag">{html.escape(o.sector)}</span>'
                        f'<span class="news-tag">Wol. 24h: ${o.volume_24h_usd / 1e6:,.1f}M</span>'
                        f'</div>'
                    )
                with top_r:
                    if o.coingecko_id in active_wl_set:
                        st.caption("Już na liście śledzonych")
                    else:
                        if st.button(
                            "Dodaj do śledzonych",
                            icon=":material/add:",
                            key=f"opp_add_wl_{o.symbol}_{idx}",
                            width="stretch",
                        ):
                            db.register_custom_asset(o.coingecko_id, o.symbol, o.name, activate=True)
                            st.success(f"Dodano **{o.symbol} ({o.name})** do zakładki Śledzone.")
                            st.rerun()

                asset_desc = o.description or get_asset_description(o.symbol, o.name, o.sector)
                render_html_safe(
                    f'<div style="margin:2px 0 10px 0;padding:7px 11px;background:var(--sw-surface-alt);'
                    f'border:1px solid var(--sw-hair);border-radius:9px;font-size:0.83rem;'
                    f'color:var(--sw-body);line-height:1.46;">'
                    f'<strong style="color:var(--sw-ink);">Czym jest projekt:</strong> {html.escape(asset_desc)}'
                    f'</div>'
                )

                z_tone = "good" if o.z_score_60 <= -1.3 else ("bad" if o.z_score_60 >= 1.5 else "neutral")
                bb_tone = "good" if o.bb_pct_b <= 0.18 else ("bad" if o.bb_pct_b >= 0.90 else "neutral")
                rsi_tone = "good" if o.rsi_14 <= 32 else ("bad" if o.rsi_14 >= 72 else "neutral")
                up_tone = "good" if o.upside_to_sma50_pct >= 8.0 else ("warn" if o.upside_to_sma50_pct <= -8.0 else "neutral")
                nlp_tone = "good" if o.nlp_score >= 0.12 else ("bad" if o.nlp_score <= -0.15 else "neutral")
                render_mini_stats_strip(
                    [
                        ("Wynik okazji", f"{o.opportunity_score:.0f} / 100", "good" if o.tone == "good" else ("warn" if o.tone in {"gold", "warn"} else "neutral")),
                        ("Z-Score (60D)", f"{o.z_score_60:+.2f}σ", z_tone),
                        ("Bollinger %B", f"{o.bb_pct_b:.2f}", bb_tone),
                        ("RSI (14)", f"{o.rsi_14:.1f}", rsi_tone),
                        ("Do SMA50", f"{o.upside_to_sma50_pct:+.1f}%", up_tone),
                        ("NLP (GPR)", f"{o.nlp_score:+.2f}", nlp_tone),
                    ]
                )

                for pt in o.rationale_points:
                    st.markdown(f"- {pt}")

                if o.top_headline and o.top_headline_url and o.top_headline_url.startswith(("http://", "https://")):
                    st.markdown(f"Źródłowy nagłówek ({o.top_headline_source}): [{o.top_headline[:110]} ↗]({o.top_headline_url})")

                if o.portfolio_contrast:
                    border_col = "var(--sw-gold)" if (o.in_portfolio and o.portfolio_action in {"SPRZEDAJ", "WSTRZYMAJ SIĘ"}) else "var(--sw-hair-strong)"
                    render_html_safe(
                        f'<div style="margin-top:8px;padding:8px 12px;background:var(--sw-surface-alt);border:1px solid var(--sw-hair);border-radius:10px;'
                        f'border-left:4px solid {border_col};font-size:0.84rem;color:var(--sw-body);line-height:1.45;">'
                        f'<strong style="color:var(--sw-ink);">Separacja od portfela:</strong> {html.escape(o.portfolio_contrast)}'
                        f'</div>'
                    )

        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        # 4. Pełna tabela rankingowa wszystkich kandydatów
        render_html_safe(
            f'<div class="section-title">Pełny ranking skanera ({len(filtered)} aktywów)</div>'
        )
        tbl_rows = []
        for o in filtered:
            status_port = (
                f"Portfel ({o.portfolio_action})"
                if o.in_portfolio
                else ("Śledzone" if o.in_watchlist else "Szeroki rynek")
            )
            desc_short = o.description or get_asset_description(o.symbol, o.name, o.sector)
            tbl_rows.append(
                {
                    "Ikona": get_crypto_icon_data_uri(o.symbol),
                    "Symbol": o.symbol,
                    "Nazwa": o.name,
                    "Sektor": o.sector,
                    "O projekcie": desc_short,
                    "Werdykt skanera": o.verdict,
                    "Wynik": o.opportunity_score,
                    "Cena": format_usd(o.price_usd),
                    "24h (%)": f"{o.change_24h_pct:+.2f}%",
                    "Rabat 90D": f"{o.drawdown_90d_pct:+.1f}%",
                    "Z-Score": f"{o.z_score_60:+.2f}σ",
                    "BB %B": round(o.bb_pct_b, 2),
                    "RSI(14)": o.rsi_14,
                    "NLP": f"{o.nlp_score:+.2f}",
                    "Zakres": status_port,
                }
            )
        tbl_df = pd.DataFrame(tbl_rows)
        st.dataframe(
            style_signals_dataframe(
                tbl_df,
                signal_cols=["Werdykt skanera"],
                delta_cols=["24h (%)", "Rabat 90D", "NLP"],
                bold_cols=["Symbol", "Wynik"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Ikona": st.column_config.ImageColumn("", width="small"),
                "O projekcie": st.column_config.TextColumn("O projekcie", width="large"),
                "Wynik": st.column_config.ProgressColumn("Wynik (0–100)", min_value=0, max_value=100, format="%.0f"),
                "Z-Score": st.column_config.TextColumn("Z-Score", help=get_help_text("z_score")),
                "BB %B": st.column_config.NumberColumn("BB %B", format="%.2f", help=get_help_text("bollinger_b")),
                "RSI(14)": st.column_config.NumberColumn("RSI(14)", format="%.1f", help=get_help_text("rsi")),
                "NLP": st.column_config.TextColumn("NLP", help=get_help_text("sentiment_nlp")),
            },
        )

        # 5. Zwinięta mapa wizualna okazji (Z-Score vs Wynik skanera) — bez nakładania etykiet i z czytelną legendą
        with st.expander("Mapa rynku · Z-Score vs Wynik okazji", expanded=False, icon=":material/scatter_plot:"):
            color_map = {
                "BREAKOUT": "#0A7A3E",
                "MEAN_REVERSION": "#D48806",
                "FALLING_KNIFE": "#C41230",
                "OVERBOUGHT": "#9A5200",
                "NEUTRAL": "#71717A",
            }
            lbl_map = {
                "BREAKOUT": "Wybicie",
                "MEAN_REVERSION": "Wyprzedanie",
                "FALLING_KNIFE": "Spadający nóż",
                "OVERBOUGHT": "Przegrzane",
                "NEUTRAL": "Neutralne",
            }
            fig = go.Figure()

            xs_all = [float(o.z_score_60) for o in opps]
            ys_all = [float(o.opportunity_score) for o in opps]
            x_min = min(-2.4, min(xs_all) - 0.35) if xs_all else -3.0
            x_max = max(1.6, max(xs_all) + 0.40) if xs_all else 2.5
            y_min = max(0.0, min(ys_all) - 10.0) if ys_all else 10.0
            y_max = min(104.0, max(92.0, max(ys_all) + 12.0)) if ys_all else 100.0

            # Subtelne strefy tła ułatwiające natychmiastowe odczytanie ćwiartek
            fig.add_shape(
                type="rect",
                x0=x_min, x1=-1.5, y0=60.0, y1=y_max,
                fillcolor="rgba(10, 122, 62, 0.055)",
                line=dict(width=0),
                layer="below",
            )
            fig.add_shape(
                type="rect",
                x0=0.0, x1=x_max, y0=60.0, y1=y_max,
                fillcolor="rgba(212, 136, 6, 0.04)",
                line=dict(width=0),
                layer="below",
            )

            for kind in ("MEAN_REVERSION", "BREAKOUT", "FALLING_KNIFE", "NEUTRAL", "OVERBOUGHT"):
                subset = [o for o in opps if o.setup_kind == kind]
                if not subset:
                    continue
                fig.add_trace(
                    go.Scatter(
                        x=[o.z_score_60 for o in subset],
                        y=[o.opportunity_score for o in subset],
                        mode="markers",
                        name=lbl_map[kind],
                        marker=dict(
                            size=[max(11, min(20, 9 + (o.volume_24h_usd ** 0.125))) for o in subset],
                            color=color_map[kind],
                            opacity=0.88,
                            line=dict(width=1.2, color="#111111"),
                        ),
                        hovertext=[
                            f"<b>{o.symbol} ({o.name})</b><br>{o.verdict} · <b>{o.opportunity_score:.0f}/100</b><br>"
                            f"Cena: {format_usd(o.price_usd)} ({o.change_24h_pct:+.2f}%)<br>"
                            f"Z-Score 60D: {o.z_score_60:+.2f}σ | RSI(14): {o.rsi_14:.1f}<br>"
                            f"Rabat 90D: {o.drawdown_90d_pct:+.1f}% | NLP: {o.nlp_score:+.2f}"
                            for o in subset
                        ],
                        hoverinfo="text",
                    )
                )

            # Deterministyczny algorytm rozsuwania etykiet (zero nakładania się napisów w klastrach!)
            plot_w, plot_h = 920.0, 360.0
            x_span = max(0.5, x_max - x_min)
            y_span = max(10.0, y_max - y_min)

            def _to_px(xv: float, yv: float) -> tuple[float, float]:
                return ((xv - x_min) / x_span) * plot_w, ((y_max - yv) / y_span) * plot_h

            # Zarezerwuj obszary samych markerów, żeby etykiety nie zasłaniały kropek
            marker_boxes: list[tuple[float, float, float, float]] = []
            for o in opps:
                mx, my = _to_px(float(o.z_score_60), float(o.opportunity_score))
                marker_boxes.append((mx - 10.0, my - 10.0, mx + 10.0, my + 10.0))

            placed_boxes: list[tuple[float, float, float, float]] = []
            # Kandydaci przesunięć (ax, ay) w pikselach — od najbliższych do szerszego wachlarza w gęstych klastrach
            candidate_offsets = [
                (0, -24), (0, 24), (34, -18), (-34, -18), (36, 18), (-36, 18),
                (52, 0), (-52, 0), (48, -32), (-48, -32), (48, 32), (-48, 32),
                (0, -44), (0, 44), (72, -22), (-72, -22), (72, 22), (-72, 22),
                (68, -44), (-68, -44), (68, 44), (-68, 44), (92, 0), (-92, 0),
                (92, -34), (-92, -34), (92, 34), (-92, 34), (36, -58), (-36, -58),
                (36, 58), (-36, 58), (110, -18), (-110, -18), (110, 18), (-110, 18),
                (112, -48), (-112, -48), (112, 48), (-112, 48),
            ]

            def _overlap_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
                dx = min(a[2], b[2]) - max(a[0], b[0])
                dy = min(a[3], b[3]) - max(a[1], b[1])
                return (dx * dy) if (dx > 0 and dy > 0) else 0.0

            prioritized = sorted(opps, key=lambda o: (o.opportunity_score, abs(o.z_score_60)), reverse=True)
            for o in prioritized:
                px, py = _to_px(float(o.z_score_60), float(o.opportunity_score))
                lbl_w = max(30.0, len(o.symbol) * 7.6 + 12.0)
                lbl_h = 18.0
                best_offset = (0, -24)
                best_penalty = float("inf")

                for ax, ay in candidate_offsets:
                    cx, cy = px + ax, py + ay
                    box = (cx - lbl_w / 2.0, cy - lbl_h / 2.0, cx + lbl_w / 2.0, cy + lbl_h / 2.0)
                    penalty = 0.0
                    # Kara za wyjście poza obszar wykresu
                    if box[0] < 4.0:
                        penalty += (4.0 - box[0]) * 40.0
                    if box[2] > plot_w - 4.0:
                        penalty += (box[2] - (plot_w - 4.0)) * 40.0
                    if box[1] < 4.0:
                        penalty += (4.0 - box[1]) * 40.0
                    if box[3] > plot_h - 4.0:
                        penalty += (box[3] - (plot_h - 4.0)) * 40.0
                    # Silna kara za kolizję z inną etykietą
                    for pb in placed_boxes:
                        ov = _overlap_area(box, pb)
                        if ov > 0:
                            penalty += 5000.0 + ov * 20.0
                    # Łagodniejsza kara za nachodzenie na kropkę innego aktywa
                    for mb in marker_boxes:
                        ov = _overlap_area(box, mb)
                        if ov > 0:
                            penalty += 600.0 + ov * 4.0
                    # Delikatna preferencja dla bliższego przesunięcia
                    penalty += ((ax * ax + ay * ay) ** 0.5) * 0.8
                    if penalty < best_penalty:
                        best_penalty = penalty
                        best_offset = (ax, ay)
                        if penalty < 45.0:
                            break

                ax_f, ay_f = best_offset
                cx_f, cy_f = px + ax_f, py + ay_f
                placed_boxes.append((cx_f - lbl_w / 2.0, cy_f - lbl_h / 2.0, cx_f + lbl_w / 2.0, cy_f + lbl_h / 2.0))
                dist = (ax_f * ax_f + ay_f * ay_f) ** 0.5
                fig.add_annotation(
                    x=o.z_score_60,
                    y=o.opportunity_score,
                    text=f"<b>{o.symbol}</b>",
                    showarrow=True,
                    arrowhead=0,
                    arrowwidth=1.0 if dist >= 28.0 else 0.7,
                    arrowcolor="#94A3B8" if dist >= 28.0 else "rgba(148,163,184,0.45)",
                    ax=ax_f,
                    ay=ay_f,
                    axref="pixel",
                    ayref="pixel",
                    font=dict(family="JetBrains Mono, Consolas, monospace", size=10.5, color="#0A0A0A"),
                    bgcolor="rgba(255,255,255,0.92)",
                    bordercolor="#D4D4CC",
                    borderwidth=1,
                    borderpad=2,
                )

            # Etykiety stref w narożnikach
            fig.add_annotation(
                x=0.01, y=0.98, xref="paper", yref="paper",
                xanchor="left", yanchor="top", showarrow=False,
                text="STREFA OKAZJI · WYPRZEDANIE (Z ≤ -1.5σ, Wynik ≥ 60)",
                font=dict(family="JetBrains Mono, Consolas, monospace", size=10, color="#075C2E"),
                bgcolor="rgba(232,245,238,0.85)", bordercolor="#0A7A3E", borderwidth=1, borderpad=3,
            )
            fig.add_annotation(
                x=0.99, y=0.98, xref="paper", yref="paper",
                xanchor="right", yanchor="top", showarrow=False,
                text="WYBICIE / MOMENTUM",
                font=dict(family="JetBrains Mono, Consolas, monospace", size=10, color="#7A4B00"),
                bgcolor="rgba(251,242,225,0.85)", bordercolor="#D48806", borderwidth=1, borderpad=3,
            )

            fig.add_vline(x=-1.5, line_dash="dash", line_color="#0A7A3E", opacity=0.6)
            fig.add_hline(y=60, line_dash="dash", line_color="#D48806", opacity=0.6)
            apply_chart_theme(fig, height=490, title="Mapa okazji: lewa górna ćwiartka = silne wyprzedanie o wysokim wyniku")
            fig.update_xaxes(range=[x_min, x_max], zeroline=True, zerolinecolor="#D4D4CC")
            fig.update_yaxes(range=[y_min, y_max])
            fig.update_layout(
                xaxis_title="Z-Score ceny (60D) — im bardziej na lewo, tym większy rabat statystyczny",
                yaxis_title="Wynik skanera okazji (0–100)",
                margin=dict(l=54, r=24, t=96, b=58),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="left",
                    x=0,
                    bgcolor="rgba(248,248,245,0.92)",
                    bordercolor="#D4D4CC",
                    borderwidth=1,
                ),
            )
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
