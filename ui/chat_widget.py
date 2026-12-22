"""
Globalny, nienachalny Asystent Czat AI (Gemini 2.5 Flash) dostępny z każdej zakładki aplikacji.
Otwierany jako lekkie okno dialogowe (@st.dialog), dzięki czemu nigdy nie zasłania wykresów ani tabel
podczas normalnego korzystania z aplikacji, a jednocześnie jest pod ręką w każdym momencie.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from agents.brain import AnalysisCycleResult
from database.db_manager import DatabaseManager
from modules.cognitive import PortfolioQAAssistant
from modules.sell_simulator import evaluate_position_sl_tp, normalize_position_risk_rules
from ui.styles import render_html_safe, svg_icon


def build_global_qa_context(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> dict[str, Any]:
    """Buduje zwięzły, oparty na twardych liczbach kontekst JSON (portfel + watchlist + paper + makro)."""
    ctx: dict[str, Any] = {
        "active_watchlist": db.get_active_watchlist(),
        "paper_positions": [
            {
                "symbol": p["symbol"],
                "amount_usd": p["amount_usd"],
                "entry_price": p["entry_price"],
                "entry_date": p["entry_date"],
            }
            for p in db.get_paper_positions()[:10]
        ],
    }

    if cycle is not None:
        risk = cycle.portfolio_risk
        macro = cycle.macro_snapshot
        latest_recs = db.get_latest_recommendations(limit=25)
        ctx["wallet_mode"] = cycle.wallet_mode
        ctx["portfolio_risk"] = {
            "total_value_usd": risk.total_value_usd,
            "liquid_capital_usd": risk.liquid_capital_usd,
            "liquid_share_pct": risk.liquid_share_pct,
            "var_95_daily_pct": risk.var_95_daily_pct,
            "cvar_95_daily_pct": risk.cvar_95_daily_pct,
            "hhi_concentration": risk.hhi_concentration,
            "avg_pairwise_correlation": risk.avg_pairwise_correlation,
            "sharpe_estimate": risk.sharpe_estimate,
            "sortino_estimate": risk.sortino_estimate,
            "beta_vs_btc": risk.beta_vs_btc,
            "treynor_ratio": risk.treynor_ratio,
            "jensens_alpha_pct": risk.jensens_alpha_pct,
            "total_unrealized_pnl_usd": risk.total_unrealized_pnl_usd,
            "total_unrealized_pnl_pct": risk.total_unrealized_pnl_pct,
            "disposition_effect_warning": risk.disposition_effect_warning,
        }
        pos_rules = normalize_position_risk_rules(db.get_setting("position_risk_rules", None))
        sl_tp_map = evaluate_position_sl_tp(cycle.holdings, rules=pos_rules)
        ctx["position_risk_rules"] = pos_rules
        ctx["holdings"] = [
            {
                "symbol": h.symbol,
                "balance": h.balance,
                "price_usd": h.price_usd,
                "value_usd": h.value_usd,
                "weight_pct": h.weight_pct,
                "change_24h_pct": h.change_24h_pct,
                "avg_buy_price": h.avg_buy_price,
                "unrealized_pnl_usd": h.unrealized_pnl_usd,
                "unrealized_pnl_pct": h.unrealized_pnl_pct,
                "sl_tp_status": sl_tp_map[h.coingecko_id]["status"] if h.coingecko_id in sl_tp_map else None,
            }
            for h in cycle.holdings
        ]
        ctx["macro"] = {
            "fear_greed_value": macro.fear_greed_value,
            "fear_greed_label": macro.fear_greed_label,
            "gpr_value": macro.gpr_value,
            "gpr_ma_30": macro.gpr_ma_30,
            "gpr_spike_ratio": macro.gpr_spike_ratio,
            "gpr_is_elevated": macro.gpr_is_elevated,
            "gpr_source": macro.gpr_source,
        }
        ctx["portfolio_recommendations"] = [
            {
                "symbol": r.symbol,
                "action": r.action,
                "protective_override": r.protective_override,
                "combined_score": r.combined_score,
                "technical_score": r.technical_score,
                "sentiment_score": r.sentiment_score,
                "confidence": r.confidence,
                "hitl_status": r.hitl_status,
            }
            for r in latest_recs
            if r.scope == "PORTFOLIO"
        ][:8]
        ctx["watchlist_top_signals"] = [
            {
                "symbol": r.symbol,
                "action": r.action,
                "combined_score": r.combined_score,
                "confidence": r.confidence,
            }
            for r in latest_recs
            if r.scope != "PORTFOLIO"
        ][:8]
    return ctx


def _render_messages_box(qa_history: list[dict[str, str]], pending_q: str = "") -> None:
    """Renderuje przewijany kontener historii rozmowy z minimalistycznymi awatarami Agenta i użytkownika."""
    with st.container(height=340, border=True):
        if not qa_history and not pending_q:
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(
                    "**Cześć! Jestem Twoim Agentem Doradczym AI.**  \n"
                    "Mam pełny podgląd na aktualny skład Twojego portfela, miary ryzyka (VaR, HHI, CAPM Beta), "
                    "indeks geopolityczny GPR, śledzone aktywa oraz testy Paper Trading.  \n"
                    "Kliknij jedną z szybkich podpowiedzi powyżej albo wpisz własne pytanie poniżej."
                )
            return
        for msg in qa_history:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(msg["q"])
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown(msg["a"])
                st.caption(f"Silnik odpowiedzi: `{msg['src']}`")
        if pending_q:
            with st.chat_message("user", avatar=":material/person:"):
                st.markdown(pending_q)
            with st.chat_message("assistant", avatar=":material/smart_toy:"):
                st.markdown("*Agent AI analizuje bieżące dane portfela i rynku...*")


def _render_chat_body(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    nav_hint = (
        f"Portfel: ${cycle.portfolio_risk.total_value_usd:,.0f} · VaR 95%: {cycle.portfolio_risk.var_95_daily_pct:.2f}% · GPR: {cycle.macro_snapshot.gpr_value:.0f} pkt"
        if cycle is not None
        else "Oczekiwanie na cykl danych"
    )
    render_html_safe(
        '<div class="chat-agent-banner">'
        f'<div class="chat-agent-avatar">{svg_icon("bot", "#FFFFFF")}</div>'
        '<div>'
        '<div class="chat-agent-name">Agent Doradczy AI'
        '<span class="chat-live-pill"><span class="chat-live-dot"></span>ONLINE · HITL</span>'
        '</div>'
        f'<div class="chat-agent-desc">Aktywny kontekst rozmowy: <strong>{nav_hint}</strong> · Watchlist i Paper Trading</div>'
        '</div>'
        '</div>'
    )

    qa_history: list[dict[str, str]] = st.session_state.setdefault("qa_history", [])

    # Szybkie pytania kontekstowe
    q1, q2, q3 = st.columns(3)
    quick_q = ""
    if q1.button("Skąd wynika VaR i Beta?", icon=":material/analytics:", key="dlg_qa_1", width="stretch"):
        quick_q = "Wyjaśnij prosto, z czego wynika obecny dzienny VaR 95%, HHI oraz Beta mojego portfela i czy poziom ryzyka jest bezpieczny."
    if q2.button("Czy rotować do Safe Haven?", icon=":material/shield:", key="dlg_qa_2", width="stretch"):
        quick_q = "Biorąc pod uwagę aktualny indeks GPR, Fear & Greed oraz skład mojego portfela, czy warto teraz zwiększyć udział USDT lub PAXG?"
    if q3.button("Najważniejsze okazje / HITL", icon=":material/trending_up:", key="dlg_qa_3", width="stretch"):
        quick_q = "Które decyzje HITL w portfelu lub aktywa z listy śledzonych są dziś najważniejsze i dlaczego?"

    # Miejsce na historię czatu (aktualizowane w miejscu bez przeładowywania całej aplikacji)
    chat_slot = st.empty()

    with st.form("global_qa_chat_form", clear_on_submit=True):
        in_col, btn_col = st.columns([4.2, 1.1])
        user_q = in_col.text_input(
            "Twoje pytanie",
            placeholder="Zadaj pytanie Agentowi (np. Jak oceniasz ryzyko ETH lub wpływ dzisiejszych newsów?)...",
            label_visibility="collapsed",
        )
        send_clicked = btn_col.form_submit_button("Wyślij", icon=":material/send:", type="primary", width="stretch")

    clear_clicked = st.button("Wyczyść historię czatu", icon=":material/delete:", key="dlg_clear_qa") if qa_history else False
    if clear_clicked:
        st.session_state["qa_history"] = []
        qa_history = []
        with chat_slot.container():
            _render_messages_box(qa_history)
        try:
            st.rerun(scope="fragment")
        except Exception:
            return

    active_q = quick_q or (user_q.strip() if send_clicked else "")
    if active_q:
        # Natychmiast pokaż pytanie użytkownika + status myślenia w otwartym oknie
        with chat_slot.container():
            _render_messages_box(qa_history, pending_q=active_q)

        ctx = build_global_qa_context(db, cycle)
        answer, engine_src = PortfolioQAAssistant().answer_question(active_q, ctx)
        qa_history.append({"q": active_q, "a": answer, "src": engine_src})
        st.session_state["qa_history"] = qa_history[-10:]

        # Odśwież wyłącznie zawartość okna czatu (okno dialogowe pozostaje cały czas otwarte!)
        with chat_slot.container():
            _render_messages_box(st.session_state["qa_history"])
    else:
        with chat_slot.container():
            _render_messages_box(qa_history)


if hasattr(st, "dialog"):
    @st.dialog("Czat z Agentem Doradczym AI", width="large")
    def _chat_modal(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
        _render_chat_body(db, cycle)
else:
    def _chat_modal(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
        _render_chat_body(db, cycle)


def open_ai_chat_dialog(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    """Otwiera globalne okno dialogowe czatu z Asystentem AI (dostępne z każdej zakładki)."""
    _chat_modal(db, cycle)
