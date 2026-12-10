"""
Główny punkt wejścia aplikacji webowej (Streamlit Dashboard) – Rozdz. 2.4.
Minimalistyczny, nieprzeładowany układ z globalnym czatem AI widocznym w każdej zakładce.
"""

from __future__ import annotations

import streamlit as st

from agents.brain import BrainAgent
from database.db_manager import DatabaseManager
from ui.chat_widget import open_ai_chat_dialog
from ui.sidebar import render_sidebar
from ui.styles import inject_custom_css, render_html_safe, svg_icon
from ui.top_tickers import render_top_tickers
from ui.view_backtesting import render_backtesting_tab
from ui.view_event_study import render_event_study_tab
from ui.view_market_radar import render_market_radar_tab
from ui.view_overview import render_overview_tab
from ui.view_paper_trading import render_paper_trading_tab
from ui.view_reports import render_reports_and_settings_tab
from ui.view_watchlist import render_watchlist_tab


st.set_page_config(
    page_title="Doradca Portfelowy AI — HITL",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _run_agent_cycle(db: DatabaseManager, params: dict) -> None:
    with st.spinner("Aktualizacja danych rynkowych, sentymentu NLP i rekomendacji..."):
        brain = BrainAgent(
            db=db,
            nlp_mode=params["nlp_mode"],
            use_llm_rationale=params["use_llm_rationale"],
            offline_mode=params["offline_mode"],
        )
        result = brain.run_full_cycle(
            wallet_address=params["wallet_address"],
            use_demo_wallet=params["use_demo_wallet"],
            historical_days=params["historical_days"],
            dispatch_external_alerts=False,
            network=params.get("network", "ethereum"),
        )
        st.session_state["last_cycle"] = result


def main() -> None:
    inject_custom_css()
    db = DatabaseManager()
    params = render_sidebar(db)

    if params["run_cycle_clicked"] or "last_cycle" not in st.session_state:
        _run_agent_cycle(db, params)

    cycle = st.session_state.get("last_cycle")

    # Górne samoprzewijalne paski informacyjne (Okazje & Ruchy + Top Newsy)
    render_top_tickers(db, cycle, offline_mode=bool(params.get("offline_mode", False)))

    # Spójny nagłówek na pełną szerokość (ciągła linia Swiss bez przerywania przez przycisk)
    mode_badge = "Portfel Demo" if (not cycle or cycle.wallet_mode == "DEMO") else f"{cycle.wallet_mode} Read-Only"
    unread_count = len(db.get_alerts(unread_only=True, limit=50))
    alert_chip = (
        f'<span class="status-chip alert">{svg_icon("alert", "#C41230")}Alerty: {unread_count}</span>'
        if unread_count
        else ""
    )

    render_html_safe(
        f'<div class="app-hero"><div>'
        f'<div class="app-hero-kicker">Wieloagentowy system doradczy · Human-in-the-Loop</div>'
        f'<div class="app-hero-title">Doradca Portfelowy AI<span class="accent-dot"></span></div>'
        f'<div class="app-hero-sub">Analiza ilościowa OHLC, sentyment NLP/GPR i wsparcie decyzji inwestora</div></div>'
        f'<div class="status-row"><span class="status-chip">{svg_icon("lock")}{mode_badge}</span>{alert_chip}</div></div>'
    )

    # Pływający przycisk Agenta AI w prawym dolnym rogu (widoczny na każdej zakładce, nigdy nie rozrywa nagłówka)
    if st.button(
        "Zapytaj Agenta AI",
        type="primary",
        icon=":material/smart_toy:",
        key="floating_ai_chat_btn",
        help="Otwórz okno czatu z Agentem Doradczym AI (dostępne na każdej zakładce, zawsze w prawym dolnym rogu).",
    ):
        open_ai_chat_dialog(db, cycle)

    tab_overview, tab_watchlist, tab_paper, tab_events, tab_news, tab_backtest, tab_reports = st.tabs([
        ":material/account_balance_wallet: Portfel",
        ":material/visibility: Śledzone",
        ":material/science: Testy (Paper)",
        ":material/candlestick_chart: Wykres",
        ":material/public: Newsy & Makro",
        ":material/query_stats: Backtest & NLP",
        ":material/mail: Raporty",
    ])

    with tab_overview:
        render_overview_tab(db, cycle)

    with tab_watchlist:
        render_watchlist_tab(db, cycle)

    with tab_paper:
        render_paper_trading_tab(db, cycle)

    with tab_events:
        render_event_study_tab(db, cycle)

    with tab_news:
        render_market_radar_tab(db, cycle)

    with tab_backtest:
        render_backtesting_tab(db, cycle)

    with tab_reports:
        render_reports_and_settings_tab(db, cycle)


if __name__ == "__main__":
    main()
