"""
Widok 2: Wykres Analityczny i Ekonometryczna Analiza Zdarzeń (Event Study).
Zawiera dwie podzakładki:
  1) Wykres OHLC i Zdarzenia (świece, SMA/EMA, RSI, MACD, wskaźniki rozszerzone z Rozdz. 1.3),
  2) Event Study (Model Rynkowy OLS vs BTC / S&P 500, pełna weryfikacja założeń przed testem t-Studenta:
     normalność, skośność/kurtoza, warunki OLS, heteroskedastyczność BP/White + HC3, obserwacje odstające
     IQR/|Z|>3/Cook oraz testy t-Studenta, BMP i nieparametryczny test Wilcoxona + eksport CSV).
"""

from __future__ import annotations

import html as html_lib
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from agents.brain import AnalysisCycleResult
from agents.scraper import fetch_sp500_history
from config import SAFE_HAVEN_ASSETS
from core.models import NewsItem
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine
from testing.events_study import (
    EventStudyAnalyzer,
    detect_major_move_dates,
    fetch_historical_rss_for_dates,
)
from testing.events_study_stats import run_econometric_event_study
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import (
    MACD_LABELS_PL,
    RSI_LABELS_PL,
    apply_chart_theme,
    format_usd,
    get_help_text,
    is_dark_theme,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    render_mini_stats_strip,
    style_signals_dataframe,
)


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_historical_rss(asset_id: str, asset_name: str, target_dates: tuple[str, ...]) -> list[dict]:
    """Buforowane dociąganie realnych historycznych nagłówków RSS dla dni dużych ruchów / luk."""
    items = fetch_historical_rss_for_dates(
        asset_id=asset_id,
        asset_name=asset_name,
        target_dates=list(target_dates),
        timeout=2.2,
        max_dates=6,
    )
    return [it.to_dict() for it in items]


def _is_social_marker(m) -> bool:
    return m.source_type in {"SOCIAL", "X_SOCIAL"} or (m.source or "").startswith(("Reddit/", "Bluesky/", "Mastodon/", "X/"))


def _render_assumptions_table_html(assumptions) -> str:
    """Buduje przejrzystą tabelę Swiss Soft z checklistą założeń przed testem t-Studenta (Light & Dark Glass)."""
    dark = is_dark_theme()
    badge_styles = (
        {
            "good": ("rgba(16, 185, 129, 0.18)", "#6EE7B7", "#34D399"),
            "warn": ("rgba(245, 158, 11, 0.20)", "#FDE68A", "#FBBF24"),
            "bad": ("rgba(244, 63, 94, 0.20)", "#FDA4AF", "#FB7185"),
        }
        if dark
        else {
            "good": ("rgba(10, 122, 62, 0.12)", "#075C2E", "#0A7A3E"),
            "warn": ("rgba(212, 136, 6, 0.16)", "#7A4B00", "#D48806"),
            "bad": ("rgba(196, 18, 48, 0.11)", "#9E0B24", "#C41230"),
        }
    )
    default_badge = ("rgba(255,255,255,0.08)", "#E2E8F0", "#94A3B8") if dark else ("#EFEFEA", "#18181B", "#3F3F46")
    rows_html: list[str] = []
    for idx, chk in enumerate(assumptions):
        bg, fg, bdr = badge_styles.get(chk.tone, default_badge)
        if dark:
            row_bg = "rgba(18, 23, 35, 0.72)" if idx % 2 == 0 else "rgba(255, 255, 255, 0.03)"
        else:
            row_bg = "#FFFFFF" if idx % 2 == 0 else "#F8F8F5"
        rows_html.append(
            f"<tr style='background:{row_bg};border-bottom:1px solid var(--sw-hair);'>"
            f"<td style='padding:10px 10px;font-weight:800;color:var(--sw-ink);vertical-align:top;width:21%;'>{html_lib.escape(chk.name)}</td>"
            f"<td style='padding:10px 8px;font-family:JetBrains Mono,Consolas,monospace;font-size:0.76rem;color:var(--sw-muted);vertical-align:top;white-space:nowrap;'>{html_lib.escape(chk.scope)}</td>"
            f"<td style='padding:10px 8px;font-family:JetBrains Mono,Consolas,monospace;font-size:0.78rem;font-weight:700;color:var(--sw-ink);vertical-align:top;'>{html_lib.escape(chk.statistic)}</td>"
            f"<td style='padding:10px 8px;font-family:JetBrains Mono,Consolas,monospace;font-size:0.76rem;color:var(--sw-body);vertical-align:top;'>{html_lib.escape(chk.p_value)}</td>"
            f"<td style='padding:10px 8px;vertical-align:top;white-space:nowrap;'>"
            f"<span style='display:inline-block;padding:2px 8px;border-radius:6px;background:{bg};color:{fg};border:1px solid {bdr};border-left:4px solid {bdr};font-family:JetBrains Mono,Consolas,monospace;font-size:0.72rem;font-weight:800;letter-spacing:0.04em;'>{html_lib.escape(chk.status)}</span>"
            f"</td>"
            f"<td style='padding:10px 10px;font-size:0.83rem;line-height:1.45;color:var(--sw-body);vertical-align:top;'>{html_lib.escape(chk.interpretation)}</td>"
            f"</tr>"
        )

    hdr_bg = "rgba(11, 15, 25, 0.94)" if dark else "#111111"
    hdr_fg = "#FDE68A" if dark else "#FFFFFF"
    return (
        "<div style='overflow-x:auto;border:1px solid var(--sw-hair);border-radius:13px;"
        "background:var(--sw-surface);backdrop-filter:blur(16px);box-shadow:var(--sw-glass-shadow);margin-bottom:14px;'>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.84rem;'>"
        f"<thead><tr style='background:{hdr_bg};color:{hdr_fg};'>"
        "<th style='padding:9px 10px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>Założenie przed testem t</th>"
        "<th style='padding:9px 8px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>Zakres</th>"
        "<th style='padding:9px 8px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>Statystyka</th>"
        "<th style='padding:9px 8px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>p-value / Norma</th>"
        "<th style='padding:9px 8px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>Status</th>"
        "<th style='padding:9px 10px;text-align:left;font-size:0.72rem;text-transform:uppercase;letter-spacing:0.07em;'>Interpretacja ekonometryczna</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )


def _collect_chart_news_pool(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    selected_asset: str,
    name_pl: str,
    df: pd.DataFrame,
) -> tuple[list[NewsItem], bool]:
    """Łączy bieżące wiadomości z archiwalnym RSS dla ostatnich 3 dni oraz dni dużych ruchów."""
    news_items = db.get_news_items(limit=600)
    has_real_news = any("(Demo)" not in n.source for n in news_items)
    combined_news = list(news_items)
    if not df.empty:
        is_offline = bool(cycle and cycle.market_source == "synthetic_offline")
        if not is_offline:
            last3_dates = [ts.strftime("%Y-%m-%d") for ts in df["timestamp"].tail(3)]
            major_dates = list(detect_major_move_dates(df).keys())
            existing_dates = {str(n.published_at)[:10] for n in news_items if "(Demo)" not in n.source}
            missing_dates = [d for d in dict.fromkeys(last3_dates + major_dates) if d not in existing_dates]
            if missing_dates:
                hist_dicts = _cached_historical_rss(selected_asset, name_pl, tuple(missing_dates[:6]))
                for d_item in hist_dicts:
                    combined_news.append(NewsItem(**d_item))
    return combined_news, has_real_news


def render_econometric_event_study_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    """Samodzielna zakładka główna: Ekonometryczne badanie Event Study (OLS, weryfikacja założeń, t-Student, BMP, Wilcoxon)."""
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    available_ids = list(dict.fromkeys(
        ([h.coingecko_id for h in cycle.holdings] if cycle else []) + active_wl + SAFE_HAVEN_ASSETS
    ))
    if not available_ids:
        st.warning("Brak dostępnych instrumentów. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    hdr_l, hdr_r = st.columns([3.5, 1.35])
    with hdr_l:
        render_html_safe(
            '<div class="section-title">Ekonometryczne badanie Event Study</div>'
            '<div class="section-caption">Estymacja normalnej stopy zwrotu metodą OLS, formalna kontrola 5 założeń przed testem t-Studenta '
            'oraz odporne testy statystyczne BMP i Wilcoxona dla ponadprzeciętnych zwrotów AR i CAAR.</div>'
        )
    with hdr_r:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["event_study_t", "normality_tests", "ols_assumptions", "heteroskedasticity", "outliers_skewness", "ar_1d", "car_3d"],
            button_label="Jak czytać Event Study?",
        )

    sel_a, sel_d, sel_badge = st.columns([1.8, 1.0, 2.2])
    with sel_a:
        selected_asset = st.selectbox(
            "Instrument badawczy",
            options=available_ids,
            format_func=lambda cid: f"{catalog.get(cid, {}).get('symbol', cid.upper())} — {catalog.get(cid, {}).get('name', cid.title())}",
            key="es_tab_asset",
        )
    with sel_d:
        days_window = st.selectbox(
            "Zakres historii",
            options=[90, 180, 365],
            index=1,
            format_func=lambda d: f"{d} dni",
            key="es_tab_days",
        )

    sym = catalog.get(selected_asset, {}).get("symbol", selected_asset.upper())
    name_pl = catalog.get(selected_asset, {}).get("name", sym)
    with sel_badge:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        render_html_safe(
            f'<div class="crypto-inline-hdr" style="margin:0;">'
            f'{render_crypto_icon_img(sym, size=24)}'
            f'<span style="font-size:1.02rem;font-weight:900;color:var(--sw-ink);">{html_lib.escape(sym)}</span>'
            f'<span style="font-size:0.86rem;color:var(--sw-muted);font-weight:600;">{html_lib.escape(name_pl)} · badanie statystyczne</span>'
            f'</div>'
        )

    c1, c2, c3, c4 = st.columns([1.5, 1.0, 0.9, 1.3])
    model_options = [
        "Model rynkowy OLS · vs BTC",
        "Model rynkowy OLS · vs S&P 500",
        "Model stałej średniej",
    ]
    default_model_idx = 1 if selected_asset == "bitcoin" else 0
    with c1:
        model_choice = st.selectbox(
            "Model normalnej stopy",
            options=model_options,
            index=default_model_idx,
            key=f"es_model_{selected_asset}",
            help=get_help_text("ols_assumptions"),
        )
    with c2:
        win_choice = st.selectbox(
            "Okno zdarzenia",
            options=["[-1, +1] · 3 dni", "[0, +1] · 2 dni", "[0, +3] · 4 dni", "[-2, +2] · 5 dni"],
            index=0,
            key="es_event_window",
        )
    with c3:
        est_days = st.selectbox(
            "Okno estymacji L₁",
            options=[30, 45, 60, 90],
            index=1,
            format_func=lambda d: f"{d} dni",
            key="es_est_days",
        )
    with c4:
        sample_filter = st.selectbox(
            "Próba zdarzeń",
            options=[
                "Wszystkie zdarzenia",
                "Tylko negatywne i spadki",
                "Tylko pozytywne i wzrosty",
                "Geopolityczne i duże ruchy",
            ],
            index=0,
            key="es_sample_filter",
        )

    win_map = {
        "[-1, +1] · 3 dni": (-1, 1),
        "[0, +1] · 2 dni": (0, 1),
        "[0, +3] · 4 dni": (0, 3),
        "[-2, +2] · 5 dni": (-2, 2),
    }
    ev_win = win_map[win_choice]

    es_fetch_days = max(int(days_window), int(est_days) + 90, 180)
    raw_es = db.get_price_history(selected_asset, limit_days=es_fetch_days)
    engine = AnalyticalEngine()
    es_daily_df = engine._normalize_to_daily(raw_es)
    if es_daily_df.empty or len(es_daily_df) < 25:
        st.warning("Za mało danych historycznych do wykonania badania Event Study — kliknij „Odśwież analizę rynku” w panelu bocznym.")
        return

    combined_news, has_real_news = _collect_chart_news_pool(db, cycle, selected_asset, name_pl, es_daily_df)

    ev_analyzer = EventStudyAnalyzer()
    # Metodologiczna czystość Event Study: gdy dostępne są prawdziwe wiadomości, badamy wyłącznie
    # egzogeniczne zdarzenia informacyjne (bez wstrzykiwania ruchów cenowych PRICE_MOVE -> brak błędu selekcji).
    pool_markers = ev_analyzer.build_event_markers(
        es_daily_df,
        combined_news,
        asset_id=selected_asset,
        max_markers=36,
        include_demo=not has_real_news,
        always_include_last_days=0 if has_real_news else 3,
        include_major_moves=not has_real_news,
        max_per_day=1,
    )

    if sample_filter == "Tylko negatywne i spadki":
        filtered_markers = [
            m for m in pool_markers
            if m.sentiment_label == "NEGATIVE" or m.gpr_adjusted_score <= -0.10
        ]
    elif sample_filter == "Tylko pozytywne i wzrosty":
        filtered_markers = [
            m for m in pool_markers
            if m.sentiment_label == "POSITIVE" or m.gpr_adjusted_score >= 0.10
        ]
    elif sample_filter == "Geopolityczne i duże ruchy":
        filtered_markers = [
            m for m in pool_markers
            if m.is_geopolitical or "GPR" in m.reason_tag.upper() or (not has_real_news and m.source_type == "PRICE_MOVE")
        ]
    else:
        filtered_markers = list(pool_markers)

    bench_df: pd.DataFrame | None = None
    bench_name = "Stała średnia"
    if "BTC" in model_choice:
        bench_name = "BTC"
        raw_btc = db.get_price_history("bitcoin", limit_days=max(es_fetch_days, 365))
        if not raw_btc.empty:
            bench_df = engine._normalize_to_daily(raw_btc)
    elif "S&P 500" in model_choice:
        bench_name = "S&P 500"
        bench_df = fetch_sp500_history(db=db, days=max(es_fetch_days, 365))

    res = run_econometric_event_study(
        price_df=es_daily_df,
        markers=filtered_markers,
        asset_id=selected_asset,
        symbol=sym,
        benchmark_df=bench_df,
        benchmark_name=bench_name,
        event_window=ev_win,
        estimation_days=int(est_days),
    )

    start_d = es_daily_df["timestamp"].min().strftime("%Y-%m-%d")
    end_d = es_daily_df["timestamp"].max().strftime("%Y-%m-%d")
    st.caption(
        f"Szereg badawczy: **{start_d} → {end_d}** · {len(es_daily_df)} sesji · "
        f"Model: **{res.model_type}** · Próba zdarzeń: **N = {res.events_count}** · Poziom istotności: **α = 0.05**."
    )

    if not res.valid:
        st.warning(res.error_message or "Nie udało się przeprowadzić estymacji Event Study dla wybranej konfiguracji.")
        return

    # 1. Cztery kluczowe karty KPI wyników testowania hipotez
    caar_tone = (
        ("good" if res.caar_pct > 0 else "bad")
        if min(res.p_student_caar, res.bmp_p_value, res.wilcoxon_p_value) < 0.05
        else "neutral"
    )
    t_tone = "good" if res.p_student_caar < 0.05 else "neutral"
    rob_tone = "good" if (res.bmp_p_value < 0.05 or res.wilcoxon_p_value < 0.05) else "neutral"
    assump_tone = "good" if res.assumptions_passed >= 4 else ("warn" if res.assumptions_passed >= 2 else "bad")
    short_rec = (
        "Test t-Studenta"
        if res.recommended_test.startswith("Parametryczny")
        else ("Test BMP" if "BMP" in res.recommended_test and "Wilcoxona" not in res.recommended_test else "Wilcoxon i BMP")
    )

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            f"Średni CAR · okno [{ev_win[0]:+d}, {ev_win[1]:+d}]",
            f"{res.caar_pct:+.2f}%",
            f"95% CI: [{res.ci95_low_pct:+.2f}%, {res.ci95_high_pct:+.2f}%] · Mediana: {res.caar_median_pct:+.2f}%",
            tone=caar_tone,
            help_text=get_help_text("event_study_t"),
        )
    with k2:
        sig_t = "istotne · p < 0.05" if res.p_student_caar < 0.05 else "nieistotne · p ≥ 0.05"
        render_kpi_card(
            "Test t-Studenta",
            f"t = {res.t_student_caar:+.2f}",
            f"df = {res.df_student} · p = {res.p_student_caar:.4f} · {sig_t}",
            tone=t_tone,
            help_text=get_help_text("event_study_t"),
        )
    with k3:
        render_kpi_card(
            "Testy odporne · BMP i Wilcoxon",
            f"p_Wilc = {res.wilcoxon_p_value:.4f}",
            f"BMP: t = {res.bmp_t_stat:+.2f} · p = {res.bmp_p_value:.4f}",
            tone=rob_tone,
            help_text=f"{get_help_text('normality_tests')} {get_help_text('heteroskedasticity')}",
        )
    with k4:
        render_kpi_card(
            "Założenia przed testem t",
            f"{res.assumptions_passed} / {res.assumptions_total} OK",
            f"Zalecany: {short_rec}",
            tone=assump_tone,
            help_text=get_help_text("ols_assumptions"),
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Uniwersalne Streszczenie AI dla Event Study
    es_ai_ctx = {
        "symbol": sym,
        "model": res.model_type,
        "window": f"[{ev_win[0]:+d}, {ev_win[1]:+d}]",
        "events_count": res.events_count,
        "caar_pct": res.caar_pct,
        "caar_median_pct": res.caar_median_pct,
        "aar_day0_pct": res.aar_day0_pct,
        "t_student": res.t_student_caar,
        "p_student": res.p_student_caar,
        "bmp_t": res.bmp_t_stat,
        "bmp_p": res.bmp_p_value,
        "wilcoxon_p": res.wilcoxon_p_value,
        "assumptions_passed": f"{res.assumptions_passed}/{res.assumptions_total}",
        "recommended_test": res.recommended_test,
        "failed_or_warn_checks": [f"{c.name}: {c.status} ({c.statistic})" for c in res.assumptions if c.tone != "good"],
    }
    es_fallback = [
        f"**Siła reakcji rynku dla {sym}:** średni skumulowany zwrot ponadprzeciętny CAAR wyniósł **{res.caar_pct:+.2f}%** (mediana **{res.caar_median_pct:+.2f}%**, dzień zdarzenia AR0: **{res.aar_day0_pct:+.2f}%**) na próbie **N = {res.events_count}** zdarzeń.",
        f"**Istotność statystyczna:** test t-Studenta dał **t = {res.t_student_caar:+.2f}** (p = **{res.p_student_caar:.4f}**), test odporny BMP **p = {res.bmp_p_value:.4f}**, a nieparametryczny Wilcoxon **p = {res.wilcoxon_p_value:.4f}**.",
        f"**Poprawność założeń:** spełniono **{res.assumptions_passed} z {res.assumptions_total}** warunków klasycznego testu t — do wnioskowania naukowego rekomendowany jest **{short_rec}**.",
    ]
    render_ai_summary_panel(
        module_key=f"event_study_{selected_asset}_{ev_win[0]}_{ev_win[1]}_{sample_filter}",
        module_title=f"Event Study · {sym}",
        focus_hint="Przełóż wyniki CAAR, testu t-Studenta, spełnienia 5 założeń oraz testów BMP/Wilcoxona na jasny wniosek zrozumiały dla czytelnika bez doktoratu z ekonometrii.",
        context_data=es_ai_ctx,
        fallback_bullets=es_fallback,
        teaser="Przetłumacz wynik testu t-Studenta, założeń OLS i CAAR na prosty wniosek.",
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 2. Podsumowanie metodologiczne i wniosek z testów
    v_border = "var(--sw-green)" if (res.t_test_fully_valid and res.p_student_caar < 0.05) else ("var(--sw-gold)" if not res.t_test_fully_valid else "var(--sw-ink)")
    render_html_safe(
        f"<div style='background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);"
        f"border-left:5px solid {v_border};border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:12px 16px;margin-bottom:14px;'>"
        f"<div style='display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px;'>"
        f"<span style='font-size:0.75rem;font-weight:900;text-transform:uppercase;letter-spacing:0.08em;color:var(--sw-ink);'>Wniosek metodologiczny · Hipoteza zerowa CAAR = 0</span>"
        f"<span style='font-family:JetBrains Mono,Consolas,monospace;font-size:0.74rem;font-weight:800;padding:2px 8px;border-radius:6px;background:var(--sw-surface-alt);border:1px solid var(--sw-hair);color:var(--sw-ink);'>AR dnia 0: {res.aar_day0_pct:+.2f}% · t={res.t_aar_day0:+.2f} · p={res.p_aar_day0:.4f}</span>"
        f"</div>"
        f"<div style='font-size:0.87rem;line-height:1.55;color:var(--sw-body);'>{html_lib.escape(res.verdict_summary)}</div>"
        f"</div>"
    )

    # 3. Formalna checklista weryfikacji założeń PRZED testem t-Studenta
    render_html_safe(
        '<div class="section-title">1. Weryfikacja założeń przed testem t-Studenta</div>'
        + _render_assumptions_table_html(res.assumptions)
    )

    # 4. Dwa wykresy obok siebie: Profil AAR/CAAR w oknie zdarzenia + Rozkład CAR vs rozkład normalny
    ch_l, ch_r = st.columns(2, gap="medium")
    with ch_l:
        prof_df = pd.DataFrame(res.day_profile)
        fig_prof = go.Figure()
        bar_cols = ["#0A7A3E" if v >= 0 else "#C41230" for v in prof_df["aar_pct"]]
        fig_prof.add_trace(
            go.Bar(
                x=prof_df["label"],
                y=prof_df["aar_pct"],
                name="Średni AR dzienny (AAR %)",
                marker_color=bar_cols,
                opacity=0.68,
                hovertemplate="%{x}<br>AAR: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_prof.add_trace(
            go.Scatter(
                x=prof_df["label"],
                y=prof_df["caar_pct"],
                name="Skumulowany CAAR % (±95% CI)",
                mode="lines+markers",
                line=dict(color="#111111", width=2.6),
                marker=dict(size=8, color="#D48806", line=dict(width=1.5, color="#111111")),
                error_y=dict(type="data", array=prof_df["caar_ci95_pct"], visible=True, color="#3F3F46", thickness=1.4),
                hovertemplate="%{x}<br>CAAR: %{y:+.2f}%<extra></extra>",
            )
        )
        fig_prof.add_hline(y=0, line_color="#111111", line_width=1, opacity=0.6)
        apply_chart_theme(fig_prof, height=375, title=f"Profil reakcji AAR i CAAR [{ev_win[0]:+d}, {ev_win[1]:+d}]")
        fig_prof.update_yaxes(title_text="Zwrot ponadprzeciętny (%)")
        fig_prof.update_layout(
            margin=dict(l=52, r=16, t=54, b=82),
            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0),
        )
        st.plotly_chart(fig_prof, width="stretch")

    with ch_r:
        cars_arr = np.array([r["car_pct"] for r in res.event_table], dtype=float)
        inliers = [r["car_pct"] for r in res.event_table if not r["is_outlier"]]
        outliers = [r["car_pct"] for r in res.event_table if r["is_outlier"]]

        fig_dist = go.Figure()
        nbins = max(6, min(14, int(round(math.sqrt(len(cars_arr)) * 2.2))))
        span_c = max(float(np.max(cars_arr) - np.min(cars_arr)), 1.0)
        bin_w = span_c / nbins

        fig_dist.add_trace(
            go.Histogram(
                x=inliers if inliers else cars_arr.tolist(),
                nbinsx=nbins,
                name="Zdarzenia CAR (typowa próba)",
                marker_color="rgba(212, 136, 6, 0.55)",
                marker_line_color="#111111",
                marker_line_width=1,
            )
        )
        if outliers:
            fig_dist.add_trace(
                go.Histogram(
                    x=outliers,
                    nbinsx=nbins,
                    name=f"Outliery IQR/{'|Z|>3'} ({len(outliers)})",
                    marker_color="rgba(196, 18, 48, 0.65)",
                    marker_line_color="#111111",
                    marker_line_width=1,
                )
            )
        # Krzywa teoretycznego rozkładu normalnego N(CAAR, SD) przeskalowana na liczebność słupków
        sd_c = float(np.std(cars_arr, ddof=1)) if len(cars_arr) >= 2 else 1.0
        if sd_c > 1e-6:
            x_grid = np.linspace(float(np.min(cars_arr)) - 0.5 * sd_c, float(np.max(cars_arr)) + 0.5 * sd_c, 80)
            pdf_y = (
                (1.0 / (sd_c * math.sqrt(2.0 * math.pi)))
                * np.exp(-0.5 * ((x_grid - float(np.mean(cars_arr))) / sd_c) ** 2)
                * len(cars_arr)
                * bin_w
            )
            fig_dist.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=pdf_y,
                    mode="lines",
                    name="Teoretyczny rozkład normalny",
                    line=dict(color="#111111", width=2.2, dash="dash"),
                )
            )
        fig_dist.add_vline(x=res.caar_pct, line_color="#0A7A3E" if res.caar_pct >= 0 else "#C41230", line_width=2)
        fig_dist.add_vline(x=0.0, line_color="#3F3F46", line_dash="dot", line_width=1.2)
        apply_chart_theme(
            fig_dist,
            height=375,
            title=f"Rozkład CAR (Skośn.={res.car_skewness:+.2f}, Kurt.={res.car_excess_kurtosis:+.2f})",
        )
        fig_dist.update_xaxes(title_text="Skumulowany zwrot CAR (%)")
        fig_dist.update_yaxes(title_text="Liczba zdarzeń")
        fig_dist.update_layout(
            barmode="stack",
            margin=dict(l=52, r=16, t=54, b=86),
            legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="left", x=0),
        )
        st.plotly_chart(fig_dist, width="stretch")

    # 5. Szczegółowa diagnostyka regresji OLS (Gauss-Markov, HC3, wykres reszt vs dopasowane)
    ols = res.ols_diagnostics or {}
    if ols.get("valid"):
        with st.expander("Diagnostyka regresji OLS i wykres reszt", expanded=False, icon=":material/analytics:"):
            is_cm = bool(ols.get("constant_mean_only"))
            if is_cm:
                render_mini_stats_strip([
                    ("Model", "Constant-Mean", "neutral"),
                    ("Średnia dzienna α", f"{ols.get('alpha', 0.0) * 100:+.3f}%", "neutral"),
                    ("Odch. std. σ", f"{ols.get('sigma', 0.0) * 100:.2f}%", "neutral"),
                    ("Durbin-Watson", f"{ols.get('durbin_watson', 2.0):.2f}", "good" if 1.5 <= ols.get("durbin_watson", 2.0) <= 2.5 else "bad"),
                    ("Jarque-Bera (p)", f"{ols.get('jb_pvalue', 1.0):.4f}", "good" if ols.get("jb_pvalue", 1.0) >= 0.05 else "bad"),
                    ("Outliery IQR", str(ols.get("iqr_outlier_count", 0)), "warn" if ols.get("iqr_outlier_count", 0) > 0 else "good"),
                ])
            else:
                render_mini_stats_strip([
                    ("Alpha (α dzienna)", f"{ols.get('alpha', 0.0) * 100:+.3f}%", "neutral"),
                    ("Beta (β) ± SE_OLS", f"{ols.get('beta', 0.0):.2f} ± {ols.get('se_beta', 0.0):.3f}", "neutral"),
                    ("Odporny SE_HC3 (β)", f"± {ols.get('se_beta_hc3', 0.0):.3f} (p={ols.get('p_beta_hc3', 1.0):.4f})", "neutral"),
                    ("Dopasowanie R²", f"{ols.get('r_squared', 0.0):.3f}", "good" if ols.get("r_squared", 0.0) >= 0.20 else "warn"),
                    ("Durbin-Watson / ρ₁", f"{ols.get('durbin_watson', 2.0):.2f} / {ols.get('autocorr_lag1', 0.0):+.2f}", "good" if 1.5 <= ols.get("durbin_watson", 2.0) <= 2.5 else "bad"),
                    ("Breusch-Pagan / White", f"p={ols.get('bp_pvalue', 1.0):.3f} / {ols.get('white_pvalue', 1.0):.3f}", "good" if min(ols.get("bp_pvalue", 1.0), ols.get("white_pvalue", 1.0)) >= 0.05 else "bad"),
                ])
                st.caption(
                    f"Test liniowości Ramsey RESET: t = {ols.get('reset_t', 0.0):+.2f} (p = {ols.get('reset_pvalue', 1.0):.4f}) · "
                    f"Normalność reszt OLS: Shapiro-Francia W' = {ols.get('shapiro_w', 1.0):.3f} (p = {ols.get('shapiro_pvalue', 1.0):.4f}), "
                    f"Jarque-Bera = {ols.get('jb_stat', 0.0):.2f} (p = {ols.get('jb_pvalue', 1.0):.4f}) · "
                    f"Skośność reszt = {ols.get('skewness', 0.0):+.2f}, Kurtoza nadwyżkowa = {ols.get('excess_kurtosis', 0.0):+.2f} · "
                    f"Obserwacje wpływowe wg dystansu Cooka (D > {ols.get('cook_threshold', 0.0):.3f}): **{ols.get('cook_influential_count', 0)}**."
                )

            fitted_arr = ols.get("fitted")
            resid_arr = ols.get("residuals")
            cooks_arr = ols.get("cooks_d")
            if fitted_arr is not None and resid_arr is not None and len(resid_arr) >= 8:
                f_pct = np.asarray(fitted_arr, dtype=float) * 100.0
                r_pct = np.asarray(resid_arr, dtype=float) * 100.0
                c_arr = np.asarray(cooks_arr, dtype=float) if cooks_arr is not None else np.zeros(len(r_pct))
                cook_th = float(ols.get("cook_threshold", 4.0 / max(1, len(r_pct))))
                is_inf = c_arr > cook_th if cook_th > 0 else np.zeros(len(r_pct), dtype=bool)

                fig_res = go.Figure()
                x_axis_vals = np.arange(1, len(r_pct) + 1) if is_cm else f_pct
                fig_res.add_trace(
                    go.Scatter(
                        x=x_axis_vals[~is_inf],
                        y=r_pct[~is_inf],
                        mode="markers",
                        name="Reszty OLS (typowe)",
                        marker=dict(size=7, color="#0E7490", opacity=0.72, line=dict(width=0.8, color="#111111")),
                    )
                )
                if np.any(is_inf):
                    fig_res.add_trace(
                        go.Scatter(
                            x=x_axis_vals[is_inf],
                            y=r_pct[is_inf],
                            mode="markers",
                            name=f"Wpływowe wg Cooka ({int(np.sum(is_inf))})",
                            marker=dict(symbol="diamond", size=9, color="#C41230", line=dict(width=1.1, color="#111111")),
                        )
                    )
                sig_pct = float(ols.get("sigma", 0.0)) * 100.0
                fig_res.add_hline(y=0, line_color="#111111", line_width=1.2)
                if sig_pct > 0:
                    fig_res.add_hline(y=2 * sig_pct, line_color="#D48806", line_dash="dash", opacity=0.75)
                    fig_res.add_hline(y=-2 * sig_pct, line_color="#D48806", line_dash="dash", opacity=0.75)
                apply_chart_theme(fig_res, height=280, title="Diagnostyka reszt OLS (ocena heteroskedastyczności i punktów wpływowych Cooka)")
                fig_res.update_xaxes(title_text="Numer sesji" if is_cm else "Wartość dopasowana przez model rynkowy (%)")
                fig_res.update_yaxes(title_text="Reszta ε_t (%)")
                fig_res.update_layout(
                    margin=dict(l=48, r=18, t=70, b=46),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                )
                st.plotly_chart(fig_res, width="stretch")

    # 6. Tabela zdarzeń + eksport CSV do pracy magisterskiej
    render_html_safe(
        f'<div class="section-title">2. Próba zdarzeń w badaniu · N = {res.events_count}</div>'
        '<div class="section-caption">Dla każdego zdarzenia model estymuje indywidualną parę α i β wyłącznie na sesjach sprzed zdarzenia, '
        'oblicza ponadprzeciętny zwrot AR dnia 0, skumulowany CAR oraz standaryzowany SCAR.</div>'
    )
    ev_stat_df = pd.DataFrame([
        {
            "Data": r["date"],
            "Zdarzenie / Nagłówek": r["title"],
            "Źródło": r["source"],
            "Kategoria": r["reason_tag"],
            "Beta OLS": f"{r['beta']:.2f}",
            "AR dnia 0": f"{r['ar_day0_pct']:+.2f}%",
            f"CAR [{ev_win[0]:+d},{ev_win[1]:+d}]": f"{r['car_pct']:+.2f}%",
            "SCAR BMP": f"{r['scar']:+.2f}",
            "Outlier?": "OUTLIER" if r["is_outlier"] else "OK",
        }
        for r in reversed(res.event_table)
    ])
    car_col = f"CAR [{ev_win[0]:+d},{ev_win[1]:+d}]"
    st.dataframe(
        style_signals_dataframe(
            ev_stat_df,
            signal_cols=["Outlier?"],
            delta_cols=["AR dnia 0", car_col, "SCAR BMP"],
            bold_cols=["Data", "Kategoria"],
        ),
        width="stretch",
        hide_index=True,
    )

    exp1, exp2 = st.columns(2)
    with exp1:
        st.download_button(
            "Eksport wyników Event Study · CSV",
            data=ev_stat_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"event_study_{sym.lower()}_{ev_win[0]}_{ev_win[1]}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            key="dl_es_events_csv",
        )
    with exp2:
        assump_df = pd.DataFrame([
            {
                "Założenie": c.name,
                "Zakres": c.scope,
                "Statystyka": c.statistic,
                "p-value / Norma": c.p_value,
                "Status": c.status,
                "Interpretacja": c.interpretation,
            }
            for c in res.assumptions
        ])
        st.download_button(
            "Eksport checklisty założeń · CSV",
            data=assump_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"event_study_zalozenia_{sym.lower()}.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
            key="dl_es_assump_csv",
        )


def render_chart_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    """Samodzielna zakładka główna: Wykres OHLC, wskaźniki techniczne i znaczniki zdarzeń."""
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    available_ids = list(dict.fromkeys(
        ([h.coingecko_id for h in cycle.holdings] if cycle else []) + active_wl + SAFE_HAVEN_ASSETS
    ))

    c_asset, c_days, c_spacer = st.columns([1.8, 1.0, 2.2])
    with c_asset:
        selected_asset = st.selectbox(
            "Instrument",
            options=available_ids,
            format_func=lambda cid: f"{catalog.get(cid, {}).get('symbol', cid.upper())} — {catalog.get(cid, {}).get('name', cid.title())}",
            key="chart_tab_asset",
        )
    with c_days:
        days_window = st.selectbox("Zakres wykresu", options=[30, 60, 90, 180, 365], index=2, format_func=lambda d: f"{d} dni", key="ev_days")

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

    with c_spacer:
        st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
        render_html_safe(
            f'<div class="crypto-inline-hdr" style="margin:0;">'
            f'{render_crypto_icon_img(sym, size=24)}'
            f'<span style="font-size:1.05rem;font-weight:900;color:var(--sw-ink);">{sym}</span>'
            f'<span style="font-size:0.88rem;color:var(--sw-muted);font-weight:600;">{name_pl} · okno {days_window} dni</span>'
            f'</div>'
        )

    combined_news, has_real_news = _collect_chart_news_pool(db, cycle, selected_asset, name_pl, df)

    c_mode, c_opt, c_help = st.columns([1.8, 1.8, 1.2])
    with c_mode:
        chart_mode = st.radio(
            "Układ wykresu",
            options=["Cena i zdarzenia", "Pełny z RSI i MACD"],
            horizontal=True,
            key="chart_layout_mode",
        )
    with c_opt:
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        o1, o2 = st.columns(2)
        with o1:
            show_candles = st.checkbox("Świece OHLC", value=True, help=get_help_text("ohlc"))
        with o2:
            show_markers = st.checkbox("Znaczniki wiadomości", value=True)
    with c_help:
        st.markdown("<div style='height:22px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["ohlc", "sma_ema", "rsi", "macd", "atr", "adx", "williams_r", "stochastic", "technical_score", "ar_1d", "car_3d", "var_95", "volatility"],
            button_label="Jak czytać wykres?",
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
            "Oscylator RSI 14", rsi_val_str, rsi_pl,
            tone=rsi_tone, help_text=get_help_text("rsi"),
        )
    with m4:
        render_kpi_card(
            "Dzienny VaR 95%", f"{tech.var_95_daily_pct:.2f}%", f"Zmienność roczna: {tech.volatility_annual:.0f}%",
            help_text=f"{get_help_text('var_95')} {get_help_text('volatility')}",
        )

    ev_analyzer = EventStudyAnalyzer()
    markers = (
        ev_analyzer.build_event_markers(
            df,
            combined_news,
            asset_id=selected_asset,
            max_markers=20,
            include_demo=not has_real_news,
            always_include_last_days=3,
            include_major_moves=True,
            max_per_day=2,
        )
        if show_markers
        else []
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    # Uniwersalne Streszczenie AI dla wykresu technicznego
    win_ret_pct = round(((float(df["price"].iloc[-1]) / max(1e-9, float(df["price"].iloc[0]))) - 1.0) * 100.0, 2) if len(df) >= 2 else 0.0
    chart_ai_ctx = {
        "symbol": sym,
        "window_days": days_window,
        "current_price_usd": tech.current_price,
        "window_return_pct": win_ret_pct,
        "trend": trend_pl,
        "technical_score": tech.technical_score,
        "rsi_14": tech.rsi,
        "macd_signal": MACD_LABELS_PL.get(tech.macd_signal, tech.macd_signal),
        "atr_pct": tech.atr_pct,
        "adx_14": tech.adx_14,
        "var_95_daily_pct": tech.var_95_daily_pct,
        "volatility_annual_pct": tech.volatility_annual,
        "recent_events": [
            {"date": m.timestamp.strftime("%Y-%m-%d"), "title": m.title[:90], "move_1d_pct": m.daily_move_pct, "car_3d_pct": m.car_3d_pct}
            for m in markers[-4:]
        ],
    }
    chart_fallback = [
        f"**Sytuacja na wykresie {sym}:** w ostatnich **{days_window} dniach** kurs zmienił się o **{win_ret_pct:+.2f}%** do **{format_usd(tech.current_price)}**, utrzymując trend **{trend_pl.lower()}** (wynik techniczny **{tech.technical_score:+.2f}**).",
        f"**Impet i ryzyko:** RSI 14 wynosi **{rsi_val_str}** ({RSI_LABELS_PL.get(tech.rsi_signal, tech.rsi_signal)}), MACD wskazuje **{MACD_LABELS_PL.get(tech.macd_signal, tech.macd_signal)}**, a dzienne ryzyko VaR 95% to **{tech.var_95_daily_pct:.2f}%**.",
        f"**Ostatnie bodźce rynkowe:** wykryto **{len(markers)}** istotnych znaczników na wykresie; szczegółowe testy statystyczne ich wpływu znajdziesz w osobnej zakładce **Event Study**.",
    ]
    render_ai_summary_panel(
        module_key=f"chart_{selected_asset}_{days_window}",
        module_title=f"Wykres · {sym}",
        focus_hint="Opisz prostym językiem obecny trend, siłę impetu (RSI/MACD/ADX), poziom ryzyka dziennego oraz najważniejsze ostatnie zdarzenia cenowe.",
        context_data=chart_ai_ctx,
        fallback_bullets=chart_fallback,
        teaser=f"Podsumuj sytuację techniczną i ostatnie impulsy na wykresie {sym}.",
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    full_mode = chart_mode.startswith("Pełny")
    if full_mode:
        fig = make_subplots(
            rows=3,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.56, 0.22, 0.22],
            subplot_titles=(f"{sym}/USD — Cena, Średnie i Zdarzenia", "RSI 14", "MACD 12, 26, 9"),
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
        candle_bounds: dict[str, tuple[float, float, float]] = {}
        for _, r in df.iterrows():
            d_key = r["timestamp"].strftime("%Y-%m-%d")
            hi = float(r["high"]) if ("high" in df.columns and pd.notna(r.get("high"))) else float(r["price"])
            lo = float(r["low"]) if ("low" in df.columns and pd.notna(r.get("low"))) else float(r["price"])
            candle_bounds[d_key] = (hi, lo, float(r["price"]))

        all_hi = float(df["high"].max()) if ("high" in df.columns and df["high"].notna().any()) else float(df["price"].max())
        all_lo = float(df["low"].min()) if ("low" in df.columns and df["low"].notna().any()) else float(df["price"].min())
        span = max(all_hi - all_lo, float(df["price"].iloc[-1]) * 0.05, 1e-6)
        step_y = span * 0.036

        day_slots_up: dict[str, int] = {}
        day_slots_dn: dict[str, int] = {}

        def _marker_y(m) -> float:
            d_key = m.timestamp.strftime("%Y-%m-%d")
            hi, lo, _cl = candle_bounds.get(d_key, (m.price, m.price, m.price))
            go_down = (m.sentiment_label == "NEGATIVE" and not _is_social_marker(m)) or (
                m.source_type == "PRICE_MOVE" and m.daily_move_pct < 0
            )
            if go_down:
                slot = day_slots_dn.get(d_key, 0)
                day_slots_dn[d_key] = slot + 1
                return max(0.0, lo - step_y * (0.85 + slot * 0.95))
            slot = day_slots_up.get(d_key, 0)
            day_slots_up[d_key] = slot + 1
            return hi + step_y * (0.85 + slot * 0.95)

        pos_pts: list[tuple] = []
        neg_pts: list[tuple] = []
        soc_pts: list[tuple] = []
        neu_pts: list[tuple] = []

        for m in markers:
            y_pos = _marker_y(m)
            if _is_social_marker(m):
                soc_pts.append((m, y_pos))
            elif m.sentiment_label == "POSITIVE":
                pos_pts.append((m, y_pos))
            elif m.sentiment_label == "NEGATIVE":
                neg_pts.append((m, y_pos))
            else:
                neu_pts.append((m, y_pos))

        def _hover(m) -> str:
            geo = " • GEOPOLITYKA" if m.is_geopolitical else ""
            sent_part = (
                f"Sentyment NLP: {m.gpr_adjusted_score:+.2f} | "
                if m.source_type != "PRICE_MOVE"
                else ""
            )
            return (
                f"<b>{m.source} · {m.reason_tag}{geo}</b><br>"
                f"{m.title[:95]}<br>"
                f"Cena: {format_usd(m.price)} · 1D: {m.daily_move_pct:+.2f}%<br>"
                f"{sent_part}AR +1D: {m.abnormal_return_1d_pct:+.2f}% | CAR +3D: {m.car_3d_pct:+.2f}%"
            )

        if pos_pts:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m, _ in pos_pts], y=[y for _, y in pos_pts],
                    mode="markers", name="Wzrost / Pozytywne",
                    marker=dict(symbol="triangle-up", size=12, color="#0A7A3E", line=dict(width=1.2, color="#0A0A0A")),
                    hovertext=[_hover(m) for m, _ in pos_pts], hoverinfo="text+x",
                ),
                row=1, col=1,
            )
        if neg_pts:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m, _ in neg_pts], y=[y for _, y in neg_pts],
                    mode="markers", name="Spadek / Negatywne",
                    marker=dict(symbol="triangle-down", size=12, color="#C41230", line=dict(width=1.2, color="#0A0A0A")),
                    hovertext=[_hover(m) for m, _ in neg_pts], hoverinfo="text+x",
                ),
                row=1, col=1,
            )
        if soc_pts:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m, _ in soc_pts], y=[y for _, y in soc_pts],
                    mode="markers", name="Media społecznościowe",
                    marker=dict(symbol="circle", size=10, color="#0E7490", line=dict(width=1.2, color="#0A0A0A")),
                    hovertext=[_hover(m) for m, _ in soc_pts], hoverinfo="text+x",
                ),
                row=1, col=1,
            )
        if neu_pts:
            fig.add_trace(
                go.Scatter(
                    x=[m.timestamp for m, _ in neu_pts], y=[y for _, y in neu_pts],
                    mode="markers", name="Wiadomość makro",
                    marker=dict(symbol="diamond", size=9, color="#D48806", line=dict(width=1.1, color="#0A0A0A")),
                    hovertext=[_hover(m) for m, _ in neu_pts], hoverinfo="text+x",
                ),
                row=1, col=1,
            )

    if full_mode:
        fig.add_trace(
            go.Scatter(x=df["timestamp"], y=df["rsi"], mode="lines", name="RSI 14", line=dict(color="#111111", width=1.8)),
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

    # Rozszerzony zestaw wskaźników technicznych OHLC
    with st.expander("Wskaźniki rozszerzone · ATR, ADX, Williams %R, Stochastic", expanded=False, icon=":material/analytics:"):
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
                "ATR 14 · Zmienność",
                format_usd(tech.atr_14) if tech.atr_14 is not None else "b/d",
                f"{tech.atr_pct:.2f}% bieżącego kursu" if tech.atr_pct is not None else "Brak danych",
                help_text=get_help_text("atr"),
            )
        with e2:
            render_kpi_card(
                "ADX 14 · Siła trendu",
                f"{adx_v:.1f}" if adx_v is not None else "b/d",
                adx_desc,
                tone="good" if (adx_v is not None and adx_v >= 25) else "neutral",
                help_text=get_help_text("adx"),
            )
        with e3:
            render_kpi_card(
                "Williams %R",
                f"{wr_v:.1f}" if wr_v is not None else "b/d",
                wr_desc,
                tone="bad" if (wr_v is not None and wr_v > -20) else ("good" if (wr_v is not None and wr_v < -80) else "neutral"),
                help_text=get_help_text("williams_r"),
            )
        with e4:
            render_kpi_card(
                "Stochastic %K / %D",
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
            fig_ext.add_trace(go.Scatter(x=df["timestamp"], y=df["adx_14"], mode="lines", name="ADX 14", line=dict(color="#2F5BEA", width=1.8)))
            fig_ext.add_hline(y=80, line_dash="dash", line_color="#D7263D", opacity=0.45)
            fig_ext.add_hline(y=20, line_dash="dash", line_color="#00B806", opacity=0.45)
            apply_chart_theme(fig_ext, height=240, title=f"Oscylator Stochastyczny %K/%D i ADX 14 — {sym}")
            fig_ext.update_yaxes(range=[0, 100])
            fig_ext.update_layout(
                margin=dict(l=16, r=16, t=54, b=44),
                legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="left", x=0),
            )
            st.plotly_chart(fig_ext, width="stretch")

    if markers:
        render_html_safe(
            f'<div class="section-title">Zdarzenia na wykresie · {len(markers)} znaczników</div>'
        )
        ev_rows = [
            {
                "Data": m.timestamp.strftime("%Y-%m-%d"),
                "Kategoria": m.reason_tag,
                "Źródło": m.source,
                "Wiadomość / Zdarzenie": m.title[:92],
                "Ruch 1D": f"{m.daily_move_pct:+.2f}%",
                "Sentyment NLP": "—" if m.source_type == "PRICE_MOVE" else f"{m.gpr_adjusted_score:+.2f}",
                "AR +1D": f"{m.abnormal_return_1d_pct:+.2f}%",
                "CAR +3D": f"{m.car_3d_pct:+.2f}%",
                "Link": m.url if (m.url and m.url.startswith(("http://", "https://"))) else None,
            }
            for m in reversed(markers)
        ]
        ev_df = pd.DataFrame(ev_rows)
        st.dataframe(
            style_signals_dataframe(
                ev_df,
                delta_cols=["Ruch 1D", "Sentyment NLP", "AR +1D", "CAR +3D"],
                bold_cols=["Data", "Kategoria"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Sentyment NLP": st.column_config.TextColumn("Sentyment NLP", help=get_help_text("sentiment_nlp")),
                "AR +1D": st.column_config.TextColumn("AR +1D", help=get_help_text("ar_1d")),
                "CAR +3D": st.column_config.TextColumn("CAR +3D", help=get_help_text("car_3d")),
                "Link": st.column_config.LinkColumn("Źródło", display_text="Otwórz ↗"),
            },
        )


# Alias zachowujący wsteczną kompatybilność ewentualnych zewnętrznych importów
render_event_study_tab = render_chart_tab
