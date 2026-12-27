"""
Kontekstowe „Streszczenie AI” przypięte obok czatu w prawym dolnym rogu ekranu.
Każdy aktywny widok rejestruje swój bieżący kontekst analityczny przez `render_ai_summary_panel(...)`
(albo `register_news_feed_summary(...)`), a globalny przycisk w prawym dolnym rogu otwiera
okno z wyraźnym wskazaniem, co dokładnie z aktualnie przeglądanej strony streszcza Agent AI.
"""

from __future__ import annotations

import hashlib
import html
import json
from typing import Any

import streamlit as st

from modules.cognitive import PortfolioQAAssistant
from ui.styles import get_segment_meta, render_html_safe

_REG_KEY = "_active_page_ai_summaries"


def _context_fingerprint(context_data: dict[str, Any]) -> str:
    try:
        raw = json.dumps(context_data, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        raw = str(context_data)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def clear_active_page_ai_summaries() -> None:
    """Czyści rejestr kontekstów przed wyrenderowaniem bieżącej zakładki."""
    st.session_state[_REG_KEY] = []


def _upsert_summary_entry(entry: dict[str, Any]) -> None:
    entries: list[dict[str, Any]] = list(st.session_state.get(_REG_KEY) or [])
    key = str(entry.get("module_key") or "")
    for idx, existing in enumerate(entries):
        if str(existing.get("module_key") or "") == key:
            entries[idx] = entry
            st.session_state[_REG_KEY] = entries
            return
    entries.append(entry)
    st.session_state[_REG_KEY] = entries


def render_ai_summary_panel(
    module_key: str,
    module_title: str,
    focus_hint: str,
    context_data: dict[str, Any],
    fallback_bullets: list[str],
    *,
    teaser: str = "Szybka synteza najważniejszych wniosków z tej zakładki po polsku.",
    preloaded_text: str = "",
    preloaded_source: str = "Gemini AI",
) -> None:
    """
    Rejestruje bieżący kontekst aktywnej zakładki dla pływającego przycisku „Streszczenie AI”
    w prawym dolnym rogu (zamiast osobnego paska na każdej stronie).
    """
    _upsert_summary_entry(
        {
            "kind": "module",
            "module_key": module_key,
            "module_title": module_title,
            "focus_hint": focus_hint,
            "context_data": context_data,
            "fallback_bullets": list(fallback_bullets or []),
            "teaser": teaser,
            "preloaded_text": preloaded_text or "",
            "preloaded_source": preloaded_source or "Gemini AI",
            "fp": _context_fingerprint(context_data),
        }
    )


def register_news_feed_summary(
    feed_key: str,
    feed_label: str,
    items: list[Any],
    *,
    teaser: str = "",
) -> None:
    """Rejestruje strumień wiadomości (Portale / Social) dla pływającego przycisku „Streszczenie AI”."""
    titles_sig = [
        (getattr(it, "title", ""), round(float(getattr(it, "gpr_adjusted_score", 0.0)), 2))
        for it in items[:25]
    ]
    desc = teaser or (
        f"Synteza {len(items)} bieżących wpisów i nagłówków z sekcji „{feed_label}” — "
        "najważniejsze tematy, wydźwięk NLP i potencjalny wpływ na rynek."
    )
    _upsert_summary_entry(
        {
            "kind": "news_feed",
            "module_key": f"news_feed_{feed_key}",
            "module_title": feed_label,
            "items": list(items),
            "feed_label": feed_label,
            "teaser": desc,
            "preloaded_text": "",
            "preloaded_source": "Gemini AI",
            "fp": _context_fingerprint({"k": feed_key, "n": len(items), "t": titles_sig}),
        }
    )


def ensure_fallback_page_summary(active_page: str, db: Any, cycle: Any) -> None:
    """
    Gwarantuje, że również zakładki bez własnych metryk ilościowych (np. Raporty, Jak działa AI?,
    pusta lista Śledzonych) mają adekwatny kontekst w pływającym przycisku „Streszczenie AI”.
    """
    if st.session_state.get(_REG_KEY):
        return

    seg = get_segment_meta(active_page)
    if active_page == "reports":
        logs = db.get_recommendation_history(limit=40) if db is not None else []
        pending_n = sum(1 for lg in logs if str(getattr(lg, "hitl_status", "PENDING")).upper() == "PENDING")
        accepted_n = sum(1 for lg in logs if str(getattr(lg, "hitl_status", "")).upper() == "ACCEPTED")
        rejected_n = sum(1 for lg in logs if str(getattr(lg, "hitl_status", "")).upper() == "REJECTED")
        recs_n = len(getattr(cycle, "recommendations", []) or []) if cycle else 0
        ctx = {
            "total_logged_decisions": len(logs),
            "pending": pending_n,
            "accepted": accepted_n,
            "rejected": rejected_n,
            "current_recommendations": recs_n,
            "wallet_mode": getattr(cycle, "wallet_mode", "DEMO") if cycle else "DEMO",
        }
        render_ai_summary_panel(
            module_key="reports_hitl",
            module_title="Raporty i dziennik decyzji",
            focus_hint="Streść krótko stan dziennika decyzji HITL (oczekujące, zaakceptowane, odrzucone) oraz gotowość raportu e-mail do wysyłki.",
            context_data=ctx,
            fallback_bullets=[
                f"**Dziennik decyzji HITL:** zapisano **{len(logs)}** pozycji (oczekujące: **{pending_n}**, zatwierdzone: **{accepted_n}**, odrzucone: **{rejected_n}**).",
                f"**Bieżący raport doradczy:** obejmuje **{recs_n}** aktywów z aktualnego cyklu analizy oraz zestaw top okazji rynkowych i kluczowych newsów.",
                "**Wskazówka:** przed wygenerowaniem lub wysyłką raportu e-mail rozważ zamknięcie oczekujących rekomendacji na karcie Portfel.",
            ],
            teaser="Podsumowanie dziennika decyzji Human-in-the-Loop oraz zawartości bieżącego raportu e-mail.",
        )
    elif active_page == "how_it_works":
        nlp_eng = getattr(cycle, "nlp_engine", "FinBERT + Gemini") if cycle else "FinBERT + Gemini"
        recs = getattr(cycle, "recommendations", []) or [] if cycle else []
        locks_n = sum(1 for r in recs if getattr(r, "protective_override", False))
        macro = getattr(cycle, "macro_snapshot", None) if cycle else None
        ctx = {
            "nlp_engine": nlp_eng,
            "rationale_engine": getattr(cycle, "rationale_engine", "Gemini AI") if cycle else "Gemini AI",
            "assets_analyzed": len(recs),
            "active_protective_overrides": locks_n,
            "gpr_elevated": bool(getattr(macro, "gpr_is_elevated", False)) if macro else False,
        }
        render_ai_summary_panel(
            module_key="how_it_works_flow",
            module_title="Działanie Systemu",
            focus_hint="Wyjaśnij w 3 prostych punktach, jak bieżąca konfiguracja modeli (dane cenowe, NLP, Matryca, Blokada Ochronna, Gemini) podejmuje decyzje dla obecnego cyklu.",
            context_data=ctx,
            fallback_bullets=[
                f"**Aktywny tor analizy:** dane cenowe OHLC + silnik sentymentu **{nlp_eng}** zasilają wspólnie Matrycę Decyzyjną.",
                f"**Bieżąca ochrona kapitału:** w obecnym cyklu przeanalizowano **{len(recs)}** pozycji, z czego dla **{locks_n}** zadziałała Blokada Ochronna.",
                "**Rola człowieka (HITL):** system działa wyłącznie w trybie odczytu (read-only) — każdy sygnał KUP/SPRZEDAJ wymaga świadomej decyzji inwestora.",
            ],
            teaser="Proste podsumowanie przepływu danych między modułem matematycznym, NLP, Matrycą i Blokadą Ochronną w bieżącym cyklu.",
        )
    else:
        render_ai_summary_panel(
            module_key=f"page_{active_page}",
            module_title=seg["label"],
            focus_hint=f"Krótko podsumuj rolę i stan aktualnej zakładki „{seg['label']}”.",
            context_data={"page": active_page, "label": seg["label"], "desc": seg["desc"]},
            fallback_bullets=[
                f"**Aktywna zakładka:** {seg['label']} — {seg['desc']}.",
                "**Wskazówka:** dodaj aktywa lub uruchom analizę w tej sekcji, aby Agent AI mógł streścić szczegółowe dane liczbowe.",
            ],
            teaser=seg["desc"],
        )


def get_active_page_summary_meta(active_page: str) -> dict[str, str]:
    """Zwraca zwięzłą etykietę i opis zakresu dla pływającego przycisku „Streszczenie AI”."""
    entries: list[dict[str, Any]] = list(st.session_state.get(_REG_KEY) or [])
    seg = get_segment_meta(active_page)
    if not entries:
        return {
            "button_label": f"Streszczenie AI · {seg['short_label']}",
            "scope_title": seg["label"],
            "help_text": f"Streść aktualnie przeglądaną stronę ({seg['label']}): {seg['desc']}.",
        }
    if len(entries) == 1:
        e = entries[0]
        title = str(e.get("module_title") or seg["label"])
        short_lbl = title if len(title) <= 20 else seg["short_label"]
        teaser = str(e.get("teaser") or seg["desc"])
        return {
            "button_label": f"Streszczenie AI · {short_lbl}",
            "scope_title": title,
            "help_text": f"Agent AI streści teraz aktualną stronę „{title}”: {teaser}",
        }
    sub_names = ", ".join(str(e.get("module_title", "")) for e in entries if e.get("module_title"))
    return {
        "button_label": f"Streszczenie AI · {seg['short_label']}",
        "scope_title": seg["label"],
        "help_text": f"Agent AI streści aktualną stronę „{seg['label']}” (do wyboru: {sub_names}).",
    }


def _generate_entry_summary(entry: dict[str, Any], *, bypass_cache: bool = False) -> tuple[str, str]:
    assistant = PortfolioQAAssistant()
    if entry.get("kind") == "news_feed":
        return assistant.summarize_news_feed(
            entry.get("items") or [],
            feed_label=str(entry.get("feed_label") or entry.get("module_title") or "Wiadomości"),
            bypass_cache=bypass_cache,
        )
    return assistant.summarize_module_context(
        module_name=str(entry.get("module_title") or "Moduł"),
        focus_hint=str(entry.get("focus_hint") or ""),
        context_data=entry.get("context_data") or {},
        fallback_bullets=entry.get("fallback_bullets") or [],
        bypass_cache=bypass_cache,
    )


@st.dialog("Streszczenie AI", width="large")
def open_active_page_ai_summary_dialog(active_page: str) -> None:
    """Otwiera kontekstowe okno streszczenia AI dla aktualnie przeglądanej strony."""
    entries: list[dict[str, Any]] = list(st.session_state.get(_REG_KEY) or [])
    seg = get_segment_meta(active_page)
    if not entries:
        st.info(f"Brak aktywnych danych do streszczenia w zakładce **{seg['label']}**.")
        return

    selected_idx = 0
    if len(entries) > 1:
        titles = [str(e.get("module_title") or f"Sekcja {i + 1}") for i, e in enumerate(entries)]
        pick_key = f"ai_dlg_subpick::{active_page}"
        chosen = st.radio(
            "Wybierz sekcję tej strony do streszczenia",
            options=titles,
            horizontal=True,
            key=pick_key,
        )
        selected_idx = titles.index(chosen) if chosen in titles else 0

    entry = entries[selected_idx]
    mod_key = str(entry.get("module_key") or active_page)
    mod_title = str(entry.get("module_title") or seg["label"])
    teaser = str(entry.get("teaser") or seg["desc"])
    fp = str(entry.get("fp") or "")
    preloaded_text = str(entry.get("preloaded_text") or "")
    preloaded_source = str(entry.get("preloaded_source") or "Gemini AI")

    # Wyraźna karta zakresu: co dokładnie teraz streszcza Agent AI
    render_html_safe(
        '<div class="ai-summary-scope-banner">'
        '<div class="ai-scope-kicker">'
        '<span class="ai-scope-dot"></span>'
        f'AKTUALNA STRONA: {html.escape(seg["label"].upper())} · CO DOKŁADNIE STRESZCZA AGENT'
        '</div>'
        f'<div class="ai-scope-title">{html.escape(mod_title)}</div>'
        f'<div class="ai-scope-desc">{html.escape(teaser)}</div>'
        '</div>'
    )

    state_key = f"ai_mod_summary::{mod_key}"
    saved = st.session_state.get(state_key)
    has_saved = isinstance(saved, dict) and saved.get("fp") == fp and bool(saved.get("text"))

    if has_saved and saved:
        active_text = str(saved["text"])
        active_source = str(saved["source"])
    elif preloaded_text:
        active_text = preloaded_text
        active_source = preloaded_source
    else:
        with st.spinner(f"Agent AI analizuje i streszcza widok „{mod_title}”..."):
            txt, src = _generate_entry_summary(entry)
            st.session_state[state_key] = {"fp": fp, "text": txt, "source": src}
            active_text = txt
            active_source = src

    st.markdown(active_text)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    c_meta, c_ref = st.columns([3.0, 1.35], vertical_alignment="center")
    with c_meta:
        st.caption(f"Źródło syntezy: **{active_source}** · zakres powiązany wyłącznie z widokiem **{mod_title}**.")
    with c_ref:
        if st.button(
            "Odśwież streszczenie",
            icon=":material/refresh:",
            type="secondary",
            width="stretch",
            key=f"ai_dlg_refresh::{mod_key}",
        ):
            with st.spinner(f"Ponowne streszczanie widoku „{mod_title}”..."):
                txt, src = _generate_entry_summary(entry, bypass_cache=True)
                st.session_state[state_key] = {"fp": fp, "text": txt, "source": src}
                try:
                    st.rerun(scope="fragment")
                except Exception:
                    return
