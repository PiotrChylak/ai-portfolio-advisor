"""
Uniwersalny, dyskretny komponent „Streszczenie AI” w stylistyce Swiss Soft.
Dostępny w każdej analitycznej zakładce aplikacji (Portfel, Okazje, Śledzone,
Symulator, Wykres, Event Study, Wskaźniki makro, Backtest).
Nie zajmuje miejsca na starcie (pojedynczy spokojny pasek z przyciskiem),
a po kliknięciu generuje 3–4 zrozumiałe punkty po polsku (Gemini AI lub lokalny fallback).
"""

from __future__ import annotations

import hashlib
import html
import json
from typing import Any

import streamlit as st

from modules.cognitive import PortfolioQAAssistant
from ui.styles import render_html_safe


def _context_fingerprint(context_data: dict[str, Any]) -> str:
    try:
        raw = json.dumps(context_data, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        raw = str(context_data)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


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
    Renderuje kompaktowy pasek „Streszczenie AI” z buforowaniem w `st.session_state`.
    Jeśli `preloaded_text` jest niepuste (np. automatyczny komentarz portfelowy z cyklu Gemini),
    wyświetla je od razu w zwijanym panelu z możliwością odświeżenia.
    """
    state_key = f"ai_mod_summary::{module_key}"
    fp = _context_fingerprint(context_data)
    saved = st.session_state.get(state_key)
    has_saved = isinstance(saved, dict) and saved.get("fp") == fp and bool(saved.get("text"))

    c_txt, c_btn = st.columns([4.2, 1.15], vertical_alignment="center")
    with c_txt:
        status_note = (
            f"Gotowe · {html.escape(str(saved['source']))}"
            if has_saved
            else (f"Gotowe · {html.escape(preloaded_source)}" if preloaded_text else teaser)
        )
        render_html_safe(
            '<div style="background:#FFFFFF;border:1px solid #D4D4CC;border-left:4px solid #D48806;'
            'padding:8px 12px;display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap;">'
            f'<div style="font-size:0.84rem;color:#18181B;line-height:1.4;">'
            f'<strong style="color:#0A0A0A;">Streszczenie AI · {html.escape(module_title)}</strong> '
            f'<span style="color:#52525B;">— {status_note}</span>'
            f'</div>'
            '</div>'
        )
    with c_btn:
        btn_lbl = "Odśwież AI" if (has_saved or preloaded_text) else "Streszczenie AI"
        if st.button(
            btn_lbl,
            icon=":material/auto_awesome:",
            type="secondary" if (has_saved or preloaded_text) else "primary",
            width="stretch",
            key=f"ai_sum_btn_{module_key}",
            help=f"Wygeneruj zwięzłe, 3–4 punktowe streszczenie sekcji „{module_title}” w prostym języku.",
        ):
            with st.spinner(f"Tworzenie streszczenia AI dla sekcji {module_title}..."):
                txt, src = PortfolioQAAssistant().summarize_module_context(
                    module_name=module_title,
                    focus_hint=focus_hint,
                    context_data=context_data,
                    fallback_bullets=fallback_bullets,
                )
                st.session_state[state_key] = {"fp": fp, "text": txt, "source": src}
                has_saved = True
                saved = st.session_state[state_key]

    if has_saved and saved:
        with st.expander(
            f"**Streszczenie AI · {module_title}**  ·  :orange-badge[{saved['source']}]",
            expanded=True,
            icon=":material/auto_awesome:",
        ):
            st.markdown(saved["text"])
    elif preloaded_text:
        with st.expander(
            f"**Streszczenie AI · {module_title}**  ·  :orange-badge[{preloaded_source}]",
            expanded=False,
            icon=":material/auto_awesome:",
        ):
            st.markdown(preloaded_text)
