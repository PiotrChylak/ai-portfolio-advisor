"""Odchudzony, przejrzysty panel boczny (kluczowe akcje na górze, ustawienia zaawansowane zwinięte)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import DEFAULT_WALLET_ADDRESS, HISTORICAL_DAYS_DEFAULT, WEB3_NETWORKS, get_gemini_api_key
from database.db_manager import DatabaseManager
from ui.chat_widget import open_ai_chat_dialog
from ui.styles import open_full_glossary_dialog


def render_sidebar(db: DatabaseManager) -> dict[str, Any]:
    """Renderuje minimalny panel sterowania ze stałym dostępem do czatu AI oraz słowniczka pojęć."""
    with st.sidebar:
        st.markdown("### Doradca AI")
        st.caption("Tryb doradczy Human-in-the-Loop (Read-Only)")

        run_cycle_clicked = st.button(
            "Odśwież analizę rynku",
            type="primary",
            icon=":material/refresh:",
            width="stretch",
        )
        sb_c1, sb_c2 = st.columns(2)
        with sb_c1:
            if st.button("Agent AI", icon=":material/smart_toy:", width="stretch", help="Otwórz Czat z Agentem Doradczym AI z dowolnej zakładki"):
                open_ai_chat_dialog(db, st.session_state.get("last_cycle"))
        with sb_c2:
            if st.button("Słownik", icon=":material/menu_book:", width="stretch", help="Pełny słowniczek wskaźników i pojęć"):
                open_full_glossary_dialog()

        st.markdown("---")
        st.markdown("##### Portfel")
        saved_wallet = db.get_setting("wallet_address", DEFAULT_WALLET_ADDRESS)
        saved_network = str(db.get_setting("web3_network", "ethereum"))
        if saved_network not in WEB3_NETWORKS:
            saved_network = "ethereum"

        wallet_mode_choice = st.radio(
            "Źródło portfela",
            options=["Portfel demo", "Adres Web3 (Read-Only)"],
            index=0,
            label_visibility="collapsed",
        )
        use_demo_wallet = wallet_mode_choice == "Portfel demo"

        wallet_address = str(saved_wallet)
        network = saved_network
        if not use_demo_wallet:
            net_keys = list(WEB3_NETWORKS.keys())
            network = st.selectbox(
                "Sieć blockchain (Multi-chain)",
                options=net_keys,
                index=net_keys.index(saved_network),
                format_func=lambda k: WEB3_NETWORKS[k]["label"],
                help="Obsługa odczytu sald (read-only) w sieci Ethereum Mainnet oraz warstwach L2 (Arbitrum, Polygon).",
            )
            if network != saved_network:
                db.save_setting("web3_network", network)

            wallet_address = st.text_input(
                "Publiczny adres EVM (0x...)",
                value=str(saved_wallet),
                placeholder="0x...",
                help="Wyłącznie odczyt sald (bez kluczy prywatnych i bez podpisywania transakcji).",
            ).strip()
            if wallet_address and wallet_address != saved_wallet:
                db.save_setting("wallet_address", wallet_address)

        with st.expander("Ustawienia zaawansowane", expanded=False, icon=":material/tune:"):
            nlp_mode = st.selectbox(
                "Silnik NLP (ocena sentymentu newsów)",
                options=["auto", "lexicon", "finbert", "gemini"],
                index=0,
                format_func=lambda x: {
                    "auto": "Auto (FinBERT -> Leksykon)",
                    "lexicon": "Leksykon (szybki)",
                    "finbert": "FinBERT (transformers)",
                    "gemini": "Google Gemini API",
                }[x],
            )
            has_gemini_key = bool(get_gemini_api_key())
            saved_use_llm = db.get_setting("use_llm_rationale", has_gemini_key)
            default_llm = bool(saved_use_llm) if has_gemini_key else False
            use_llm_rationale = st.checkbox(
                "Uzasadnienia i podsumowanie przez Gemini AI",
                value=default_llm,
                disabled=not has_gemini_key,
                help=(
                    "Generuje spersonalizowane opisy rekomendacji (Gemini AI) "
                    "oraz strategiczne podsumowanie portfela przez Gemini 2.5 Flash."
                    if has_gemini_key
                    else "Ustaw GEMINI_API_KEY w pliku .env, aby odblokować."
                ),
            )
            if has_gemini_key and use_llm_rationale != bool(saved_use_llm):
                db.save_setting("use_llm_rationale", use_llm_rationale)
            offline_mode = st.checkbox(
                "Wymuś tryb offline (cache/demo)",
                value=False,
            )
            historical_days = st.slider(
                "Historia cen OHLC (dni)",
                min_value=45,
                max_value=365,
                value=min(365, max(HISTORICAL_DAYS_DEFAULT, 180)),
                step=15,
                help="Do 365 dni dziennych świec OHLC z darmowego API Binance (fallback: CoinGecko).",
            )

        cycle = st.session_state.get("last_cycle")
        if cycle is not None:
            # Przypomnienie, jeśli użytkownik właśnie zmienił przełącznik Gemini, ale jeszcze nie odświeżył cyklu
            if use_llm_rationale != getattr(cycle, "use_llm_rationale", False):
                st.info("Zmieniono tryb Gemini — kliknij **Odśwież analizę rynku**, aby wygenerować nowe opisy.")
            if getattr(cycle, "rationale_warning", ""):
                st.warning(f"Gemini: {cycle.rationale_warning[:140]}")

            st.markdown("---")
            st.caption(
                f"**Aktualizacja:** {cycle.completed_at[11:16]} UTC  \n"
                f"**Silnik NLP:** `{cycle.nlp_engine}`  \n"
                f"**Uzasadnienia:** `{getattr(cycle, 'rationale_engine', 'Szablon lokalny')}`  \n"
                f"**Dane cenowe:** `{cycle.market_source}`"
            )

    return {
        "wallet_address": wallet_address or DEFAULT_WALLET_ADDRESS,
        "use_demo_wallet": use_demo_wallet,
        "network": network,
        "nlp_mode": nlp_mode,
        "use_llm_rationale": use_llm_rationale,
        "offline_mode": offline_mode,
        "historical_days": historical_days,
        "run_cycle_clicked": run_cycle_clicked,
    }
