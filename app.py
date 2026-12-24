"""
Główny punkt wejścia aplikacji webowej (Streamlit Dashboard) – Rozdz. 2.4.
Minimalistyczny, nieprzeładowany układ z globalnym czatem AI widocznym w każdej zakładce.
"""

from __future__ import annotations

import html
import time

import streamlit as st
import streamlit.components.v1 as components

from agents.brain import BrainAgent
from config import GCS_BUCKET_NAME, IS_CLOUD_RUN, get_active_session_db_path
from database.db_manager import DatabaseManager
from modules.sell_simulator import collect_active_alerts
from ui.ai_summary_box import (
    clear_active_page_ai_summaries,
    ensure_fallback_page_summary,
    get_active_page_summary_meta,
    open_active_page_ai_summary_dialog,
)
from ui.chat_widget import open_ai_chat_dialog
from ui.sidebar import open_profile_dialog, render_sidebar
from ui.styles import APP_SEGMENTS, inject_custom_css, render_html_safe, svg_icon
from ui.top_tickers import render_top_tickers
from ui.view_architecture_flow import render_architecture_flow_tab
from ui.view_backtesting import render_backtesting_tab
from ui.view_decision_rules import render_decision_rules_tab
from ui.view_event_study import render_chart_tab, render_econometric_event_study_tab
from ui.view_market_radar import render_market_radar_tab
from ui.view_opportunities import render_opportunities_tab
from ui.view_overview import render_overview_tab
from ui.view_paper_trading import render_paper_trading_tab
from ui.view_reports import render_reports_and_settings_tab
from ui.view_watchlist import render_watchlist_tab


st.set_page_config(
    page_title="Doradca Portfelowy",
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
            network=params.get("network", "auto"),
            wallet_entries=params.get("wallet_entries"),
        )
        st.session_state["last_cycle"] = result


def _render_floating_glass_dock(active_page: str) -> str:
    """
    Stale widoczna, pływająca pionowa kapsuła Liquid Glass przy lewej krawędzi obszaru roboczego:
    - w spoczynku wąska (~58 px) wyspa z samymi idealnie wyśrodkowanymi ikonami,
    - po najechaniu płynnie wysuwa pełne nazwy modułów po prawej stronie ikon,
    - utrzymana w jasnej, spójnej kolorystyce aplikacji i oddzielona od panelu sterowania portfelem.
    """
    with st.container(key="floating_glass_dock"):
        for seg in APP_SEGMENTS:
            is_active = active_page == seg["key"]
            if st.button(
                seg["label"],
                icon=f":material/{seg['icon']}:",
                type="primary" if is_active else "secondary",
                width="stretch",
                key=f"nav_{seg['key']}",
            ):
                if active_page != seg["key"]:
                    st.session_state["active_page"] = seg["key"]
                    st.rerun()
    return str(st.session_state.get("active_page", active_page) or "overview")


def _scroll_page_to_top(active_page: str) -> None:
    """Resetuje przewinięcie głównego kontenera Streamlit na samą górę po przełączeniu modułu."""
    nonce = int(time.time() * 1000)
    components.html(
        f"""
        <script>
        (function() {{
            const page = {active_page!r};
            const ts = {nonce};
            function scrollTopNow() {{
                try {{
                    const doc = window.parent.document;
                    const targets = [
                        doc.querySelector('[data-testid="stMain"]'),
                        doc.querySelector('section.main'),
                        doc.querySelector('[data-testid="stAppViewContainer"]'),
                        doc.documentElement,
                        doc.body
                    ];
                    for (const el of targets) {{
                        if (el) {{
                            el.scrollTop = 0;
                            if (typeof el.scrollTo === 'function') {{
                                el.scrollTo({{ top: 0, left: 0, behavior: 'instant' }});
                            }}
                        }}
                    }}
                    window.parent.scrollTo(0, 0);
                }} catch (e) {{}}
            }}
            scrollTopNow();
            setTimeout(scrollTopNow, 80);
            setTimeout(scrollTopNow, 240);
        }})();
        </script>
        """,
        height=0,
    )


def main() -> None:
    db = DatabaseManager(db_path=get_active_session_db_path())
    st.session_state["ui_theme"] = "light"

    valid_keys = {seg["key"] for seg in APP_SEGMENTS}
    active_page = str(st.session_state.get("active_page", "overview") or "overview")
    if active_page not in valid_keys:
        active_page = "overview"
        st.session_state["active_page"] = active_page

    prev_page = st.session_state.get("_prev_active_page")
    page_just_changed = prev_page is not None and prev_page != active_page
    st.session_state["_prev_active_page"] = active_page

    inject_custom_css(active_segment=active_page, theme="light")
    params = render_sidebar(db)

    force_refresh = bool(st.session_state.pop("force_run_cycle", False))
    if params["run_cycle_clicked"] or force_refresh or "last_cycle" not in st.session_state:
        _run_agent_cycle(db, params)

    cycle = st.session_state.get("last_cycle")

    # Stale widoczna pływająca pionowa kapsuła Liquid Glass po lewej stronie (oddzielona od panelu bocznego)
    active_page = _render_floating_glass_dock(active_page)

    # Przypięty, zablurowany górny pasek szklany z minimalistycznym logo, tytułem i statusami
    mode_badge = "Portfel Demo" if (not cycle or cycle.wallet_mode == "DEMO") else f"{cycle.wallet_mode} · tylko odczyt"
    active_prof = st.session_state.get("active_profile")
    unread_count = int(collect_active_alerts(db, cycle)["total_count"])
    alert_chip = (
        f'<span class="tb-chip alert"><span class="tb-dot-red"></span>Alerty: {unread_count}</span>'
        if unread_count
        else ""
    )
    render_html_safe(
        '<div class="app-topbar">'
        '<div class="tb-left">'
        '<div class="tb-brand-mark" aria-hidden="true"><span class="tb-brand-ico"></span></div>'
        '<div class="tb-brand-text">'
        '<div class="tb-title-row">'
        '<span class="tb-title">Doradca Portfelowy<span class="tb-gold-dot"></span></span>'
        '</div>'
        '<div class="tb-sub">Wieloagentowy system doradczy</div>'
        '</div>'
        '</div>'
        '<div class="tb-right">'
        f'<span class="tb-chip" title="{html.escape(mode_badge)}">{svg_icon("lock")}<span class="tb-chip-txt">{html.escape(mode_badge)}</span></span>'
        f'{alert_chip}'
        '</div>'
        '</div>'
    )

    # Przycisk profilu (Zaloguj / Utwórz profil lub aktywne @konto) przypięty w prawym górnym rogu paska
    with st.container(key="topbar_profile_dock"):
        if isinstance(active_prof, dict) and active_prof.get("profile_id"):
            p_name = str(active_prof.get("display_name") or active_prof.get("username") or "Profil")
            p_store = "Google Cloud Storage" if active_prof.get("storage_backend") == "gcs" else "Zapis lokalny"
            if st.button(
                f"@{p_name}",
                icon=":material/manage_accounts:",
                type="secondary",
                key="topbar_profile_btn",
                help=f"Trwały profil @{p_name} ({p_store}). Kliknij, aby zsynchronizować, zmienić hasło, pobrać kopię bazy lub wylogować.",
            ):
                open_profile_dialog(db)
        else:
            prof_help = (
                "Tryb Gość (sesja tymczasowa). Zaloguj się lub utwórz trwały profil w Google Cloud Storage, aby zachować portfel, Symulator i historię HITL."
                if (IS_CLOUD_RUN or bool(GCS_BUCKET_NAME))
                else "Zaloguj się lub utwórz własny profil, aby rozdzielić portfele i zapisywać kopie bazy."
            )
            if st.button(
                "Zaloguj / Utwórz profil",
                icon=":material/account_circle:",
                type="primary",
                key="topbar_profile_btn",
                help=prof_help,
            ):
                open_profile_dialog(db)

    # Górne samoprzewijalne paski informacyjne (można je też ukryć w Ustawieniach zaawansowanych)
    if params.get("show_top_tickers", True):
        render_top_tickers(db, cycle, offline_mode=bool(params.get("offline_mode", False)))

    # Wyczyść rejestr kontekstów Streszczenia AI przed wyrenderowaniem aktywnej zakładki
    clear_active_page_ai_summaries()

    # Renderowanie wyłącznie aktywnego modułu wybranego z paska Liquid Glass
    if active_page == "overview":
        render_overview_tab(db, cycle)
    elif active_page == "opportunities":
        render_opportunities_tab(db, cycle, offline_mode=bool(params.get("offline_mode", False)))
    elif active_page == "watchlist":
        render_watchlist_tab(db, cycle)
    elif active_page == "paper":
        render_paper_trading_tab(db, cycle)
    elif active_page == "chart":
        render_chart_tab(db, cycle)
    elif active_page == "event_study":
        render_econometric_event_study_tab(db, cycle)
    elif active_page == "news":
        render_market_radar_tab(db, cycle)
    elif active_page == "backtest":
        render_backtesting_tab(db, cycle)
    elif active_page == "rules":
        render_decision_rules_tab(db, cycle)
    elif active_page == "reports":
        render_reports_and_settings_tab(db, cycle, offline_mode=bool(params.get("offline_mode", False)))
    elif active_page == "how_it_works":
        render_architecture_flow_tab(db, cycle)
    else:
        render_overview_tab(db, cycle)

    # Kontekstowe pływające przyciski AI w prawym dolnym rogu: Streszczenie AI (dla aktualnej strony) + Czat AI
    ensure_fallback_page_summary(active_page, db, cycle)
    ai_sum_meta = get_active_page_summary_meta(active_page)
    with st.container(key="floating_ai_dock"):
        if st.button(
            ai_sum_meta["button_label"],
            type="secondary",
            icon=":material/auto_awesome:",
            key="floating_ai_summary_btn",
            help=ai_sum_meta["help_text"],
        ):
            open_active_page_ai_summary_dialog(active_page)
        if st.button(
            "Zapytaj Agenta AI",
            type="primary",
            icon=":material/smart_toy:",
            key="floating_ai_chat_btn",
            help="Otwórz okno czatu z Agentem Doradczym AI z dowolnej zakładki.",
        ):
            open_ai_chat_dialog(db, cycle)

    if page_just_changed:
        _scroll_page_to_top(active_page)


if __name__ == "__main__":
    main()
