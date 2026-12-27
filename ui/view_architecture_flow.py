"""
Widok edukacyjny / prezentacyjny: „Jak działa AI?” — interaktywna, animowana wizualizacja
komunikacji modeli wieloagentowych dla odbiorcy bez zaawansowanej wiedzy technicznej.

Oferuje DWA tryby do wyboru:
  1) Model ogólny (obrazkowy i animowany) — przystępna, bogato ilustrowana animacja całej
     architektury systemu (ilustracje świec, gazet/social, globusa GPR, skanera NLP, radaru makro,
     przechylającej się wagi decyzyjnej, tarczy Blokady Ochronnej, tłumacza Gemini i człowieka HITL)
     z przełącznikiem 2 żywych scenariuszy: „Zgodny wzrost (KUP)” vs „Szok z newsów (Blokada Ochronna!)”.
  2) Analiza na żywych danych (wybrana kryptowaluta) — krok po kroku na realnych liczbach
     z bieżącej sesji portfela/rynku dla wybranego aktywa.
"""

from __future__ import annotations

import html as html_lib
import json
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from agents.brain import AnalysisCycleResult
from core.models import DecisionConfig
from database.db_manager import DatabaseManager
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import ACTION_COLORS, RULE_LABELS_PL, format_usd, is_dark_theme, render_html_safe


def _apply_dark_mode_to_flow_html(html_doc: str) -> str:
    """Przełącza osadzony schemat HTML/SVG/JS (iframe) na spójny tryb ciemny Obsidian Swiss Glass & Gold."""
    out = html_doc
    # Najpierw zabezpiecz ciemne karty Read-Only / HITL oraz białe napisy na kolorowych badge'ach
    out = out.replace('fill="#FFFFFF"', '__KEEP_WHITE_FILL__')
    out = out.replace('<rect x="32" y="0" width="28" height="19" rx="2" __KEEP_WHITE_FILL__', '<rect x="32" y="0" width="28" height="19" rx="2" fill="#1E293B"')
    out = out.replace('fill="#111111" class="readonly-dark-box"', '__KEEP_DARK_BOX__')

    # Zamiana jasnych kolorów SVG/JS na ciemną, wysokokontrastową paletę Obsidian & Gold
    replacements = [
        ("#E8F5EE", "#0D3B2E"),
        ("#FCECEF", "#421524"),
        ("#075C2E", "#6EE7B7"),
        ("#9E0B24", "#FDA4AF"),
        ("#0A7A3E", "#10B981"),
        ("#C41230", "#F43F5E"),
        ("#0E7490", "#38BDF8"),
        ("#D48806", "#F59E0B"),
        ("#A66A00", "#FBBF24"),
        ("#F8F8F5", "#151D2F"),
        ("#F4F4EE", "#1B253A"),
        ("#EFEFEA", "#1E293B"),
        ("#DCDCD4", "#2B364E"),
        ("#C9C9C2", "#334155"),
        ("#D4D4CC", "#CBD5E1"),
        ("#52525B", "#94A3B8"),
        ("#3F3F46", "#94A3B8"),
        ("#0A0A0A", "#F8FAFC"),
        ('fill="#111111"', 'fill="#CBD5E1"'),
        ('stroke="#111111"', 'stroke="#94A3B8"'),
        ("'#111111'", "'#0B101D'"),
    ]
    for src, dst in replacements:
        out = out.replace(src, dst)

    out = out.replace("__KEEP_WHITE_FILL__", 'fill="#FFFFFF"')
    out = out.replace("__KEEP_DARK_BOX__", 'fill="#090D18" stroke="rgba(245,158,11,0.42)" stroke-width="1"')

    dark_css = """
<style id="obsidian-dark-flow">
  body { background: transparent !important; color: #E2E8F0 !important; }
  .pic-shell, .flow-shell {
    background: #111726 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-top: 4px solid #F59E0B !important;
    border-radius: 14px !important;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.45) !important;
  }
  .top-bar, .flow-toolbar { border-bottom-color: rgba(255, 255, 255, 0.11) !important; }
  .p-btn, .f-btn {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.18) !important;
    border-radius: 8px !important;
    color: #F8FAFC !important;
    box-shadow: 0 3px 10px rgba(0, 0, 0, 0.28) !important;
  }
  .p-btn:hover, .f-btn:hover { background: rgba(255, 255, 255, 0.14) !important; border-color: rgba(251, 191, 36, 0.60) !important; }
  .p-btn.primary, .f-btn.primary {
    background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
    color: #090C14 !important;
    border-color: rgba(253, 230, 138, 0.55) !important;
  }
  .p-btn.sc-harmony.active-sc { background: #059669 !important; color: #FFFFFF !important; border-color: #34D399 !important; }
  .p-btn.sc-shock.active-sc { background: #E11D48 !important; color: #FFFFFF !important; border-color: #FB7185 !important; }
  .f-btn.step-active { background: #F59E0B !important; color: #090C14 !important; border-color: #FDE68A !important; }
  .canvas-box, .svg-wrap {
    background: #0B101D !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    border-radius: 12px !important;
  }
  .card-bg, .node-box {
    fill: #151E31 !important;
    stroke: rgba(255, 255, 255, 0.18) !important;
    rx: 6;
  }
  .stage-g:hover .card-bg, .stage-g.selected .card-bg, .stage-group.active .node-box {
    stroke: #F59E0B !important;
  }
  .col-hdr, .stage-hdr { fill: #94A3B8 !important; }
  .col-hdr.selected-hdr, .stage-hdr.active-hdr { fill: #FBBF24 !important; }
  .ttl, .n-title { fill: #F8FAFC !important; }
  .sub, .n-sub { fill: #94A3B8 !important; }
  .flow-hint { color: #94A3B8 !important; }
  .pipe { stroke: #475569 !important; }
  .explain-card, .story-panel {
    background: #151E31 !important;
    border: 1px solid rgba(255, 255, 255, 0.14) !important;
    border-left-width: 5px !important;
    border-radius: 12px !important;
  }
  .explain-title, .story-title { color: #F8FAFC !important; }
  .explain-body, .story-body { color: #CBD5E1 !important; }
  .explain-kicker, .story-kicker { color: #FBBF24 !important; }
  .explain-takeaway, .story-takeaway { color: #6EE7B7 !important; border-top-color: rgba(255, 255, 255, 0.14) !important; }
  .story-badge { background: rgba(255, 255, 255, 0.08) !important; border-color: rgba(255, 255, 255, 0.20) !important; color: #F8FAFC !important; border-radius: 6px !important; }
  .explain-pill { border-color: rgba(255, 255, 255, 0.20) !important; border-radius: 6px !important; }
  .reset-link { background: rgba(255, 255, 255, 0.08) !important; border-color: rgba(255, 255, 255, 0.20) !important; color: #E2E8F0 !important; border-radius: 6px !important; }
  .progress-bar-bg { background: rgba(255, 255, 255, 0.10) !important; border-radius: 4px !important; }
</style>
"""
    return out.replace("</head>", dark_css + "</head>", 1)


# ==============================================================================
# TRYB 1: MODEL OGÓLNY (OBRAZKOWY I MOCNO ANIMOWANY — DLA KAŻDEGO ODBIORCY)
# ==============================================================================
def build_general_pictorial_flow_html(dark_mode: bool = False) -> str:
    """
    Generuje samodzielny, obrazkowy i bogato animowany schemat ogólnego działania systemu AI
    z pełnym przebiegiem widocznym jednocześnie od razu (wszystkie 5 etapów i strumienie
    aktywne jednocześnie + 2 przełączane scenariusze: Zgodny wzrost vs Blokada Ochronna).
    Czysta funkcja — łatwa do testowania jednostkowego.
    """
    scenarios_data = {
        "harmony": {
            "badge": "SYNERGIA → KUP",
            "badge_color": "#0A7A3E",
            "overview_kicker": "PEŁNY PRZEBIEG · SCENARIUSZ A: ZGODNY WZROST (SILNE POTWIERDZENIE)",
            "overview_title": "Wszystkie 3 modele mówią jednym głosem — Tarcza przepuszcza zielony sygnał KUP",
            "overview_body": (
                "System jednocześnie pobiera ceny giełdowe, wiadomości i globalne barometry makro. "
                "Matematyk widzi trend wzrostowy, Czytelnik NLP (FinBERT + Gemini) ocenia newsy pozytywnie, "
                "a Strażnik Makro potwierdza spokojne otoczenie. Waga przechyla się w stronę wzrostu, "
                "Tarcza Bezpieczeństwa daje zielone światło, Gemini AI tłumaczy liczby na 4 proste punkty, "
                "a Ty (w trybie tylko do odczytu) decydujesz, czy zatwierdzić rekomendację."
            ),
            "overview_takeaway": "Wskazówka: kliknij dowolny z 5 bloków na schemacie, aby wyświetlić szczegółowy opis wybranego etapu, albo przełącz scenariusz na „Blokadę Ochronną”.",
            "stages": [
                {
                    "kicker": "ETAP 1 · ŚWIAT I DANE",
                    "title": "System obserwuje rynek jak 3 pary oczu naraz",
                    "body": "Jednocześnie pobierane są: świeże świece cenowe z giełd i stan portfela (Read-Only), artykuły z portali + wpisy social oraz wskaźniki napięć geopolitycznych (GPR) i emocji inwestorów (Fear & Greed).",
                    "takeaway": "Obraz rynku powstaje z twardych cen, newsów i klimatu makro — nigdy z jednego źródła.",
                },
                {
                    "kicker": "ETAP 2 · 3 EKSPERTÓW AI",
                    "title": "Trzy niezależne modele oceniają każdy wymiar osobno",
                    "body": "Matematyk wylicza trend, RSI, MACD i ryzyko VaR; Czytelnik NLP (FinBERT + Gemini) skanuje wydźwięk wiadomości; Strażnik Makro kontroluje skoki ryzyka geopolitycznego i emocje tłumu.",
                    "takeaway": "W tym scenariuszu cała trójka potwierdza korzystne, spokojne warunki rynkowe.",
                },
                {
                    "kicker": "ETAP 3 · WAGA DECYZYJNA I TARCZA",
                    "title": "Głosowanie według jawnych wag + kontrola bezpieczeństwa",
                    "body": "Matryca łączy oceny trzech ekspertów na szalkowej wadze (przechylenie w stronę WZROST). Tarcza Blokady Ochronnej sprawdza brak szoku informacyjnego i przepuszcza sygnał.",
                    "takeaway": "Pełna zgodność wykresu i wiadomości to „Silne Potwierdzenie” — najwyższa jakość sygnału.",
                },
                {
                    "kicker": "ETAP 4 · TŁUMACZ GEMINI AI",
                    "title": "Zamiana surowych cyfr w 4 zrozumiałe punkty po polsku",
                    "body": "Gemini AI otrzymuje gotowe obliczenia (nie wymyśla liczb!) i tłumaczy je na krótki raport: wniosek z planem działania HITL, ryzyko techniczne, tło wiadomości oraz warunek zmiany decyzji.",
                    "takeaway": "Szybkie zrozumienie decyzji w 10 sekund zamiast przekopywania się przez tabele wskaźników.",
                },
                {
                    "kicker": "ETAP 5 · CZŁOWIEK DECYDUJE (HITL)",
                    "title": "Aplikacja doradza w trybie Read-Only — ster zawsze należy do Ciebie",
                    "body": "Otrzymujesz gotową rekomendację w aplikacji oraz opcjonalny raport e-mail. System nie ma dostępu do Twoich środków — to Ty klikasz „Zatwierdź”, „Odrzuć” lub „Odłóż”.",
                    "takeaway": "Szybkość analizy AI połączona z pełną kontrolą i bezpieczeństwem decyzji człowieka.",
                },
            ],
        },
        "shock": {
            "badge": "BLOKADA → OCHRONA",
            "badge_color": "#C41230",
            "overview_kicker": "PEŁNY PRZEBIEG · SCENARIUSZ B: NAGŁY SZOK Z NEWSÓW (BLOKADA OCHRONNA!)",
            "overview_title": "Wykres jest jeszcze zielony, ale alarm z newsów i GPR zatrzaskuje Czerwoną Tarczę!",
            "overview_body": (
                "Gdy wybucha nagły kryzys (cła, sankcje, atak hakerski), sam wykres cenowy reaguje z opóźnieniem i nadal pokazuje wzrost. "
                "W tym samym momencie Czytelnik NLP wykrywa silnie negatywne wiadomości, a Strażnik Makro melduje skok ryzyka GPR. "
                "Waga przechyla się na stronę RYZYKA, Czerwona Tarcza Blokady Ochronnej zatrzymuje zakup i zamienia go na „WSTRZYMAJ / CHROŃ”, "
                "Gemini AI natychmiast tłumaczy powód alarmu, a Ty otrzymujesz jasny alert bez panicznej, automatycznej wyprzedaży."
            ),
            "overview_takeaway": "Wskazówka: to kluczowy wyróżnik hybrydowego systemu AI — chroni portfel zanim opóźnione średnie kroczące pokażą spadek.",
            "stages": [
                {
                    "kicker": "ETAP 1 · NAGŁE ZDARZENIE NA ŚWIECIE",
                    "title": "Na wykresie wciąż zielono, ale w wiadomościach wybucha alarm",
                    "body": "Cena na giełdzie nie zdążyła jeszcze zareagować, lecz portale informacyjne i media społecznościowe już raportują nagły szok, a wskaźnik napięć geopolitycznych GPR rośnie.",
                    "takeaway": "System oparty tylko na wykresie byłby ślepy — tutaj zagrożenie widać natychmiast.",
                },
                {
                    "kicker": "ETAP 2 · ROZBIEŻNOŚĆ EKSPERTÓW",
                    "title": "Matematyk mówi „wzrost”, ale NLP i Strażnik biją na alarm",
                    "body": "Opóźnione średnie techniczne nadal wysyłają zielony sygnał, jednak skaner FinBERT + Gemini wykrywa falę negatywnych informacji, a radar GPR emituje czerwony sygnał ostrzegawczy.",
                    "takeaway": "Konflikt między wykresem a informacjami jest natychmiast wykrywany przez architekturę wieloagentową.",
                },
                {
                    "kicker": "ETAP 3 · AKTYWACJA TARCZY BLOKADY OCHRONNEJ",
                    "title": "Czerwona Tarcza zatrzaskuje się i nadpisuje sygnał KUP!",
                    "body": "Waga przechyla się w stronę obrony, a mechanizm Protective Override (Blokada Ochronna) blokuje ryzykowny zakup i przełącza rekomendację na „WSTRZYMAJ SIĘ” lub „OCHRONA / SPRZEDAJ”.",
                    "takeaway": "Bezpiecznik działa zanim cena runie, ograniczając ryzyko głębokiego obsunięcia kapitału.",
                },
                {
                    "kicker": "ETAP 4 · TŁUMACZ GEMINI AI",
                    "title": "Jasne wyjaśnienie powodu blokady i plan obronny",
                    "body": "Gemini AI wyróżnia czerwony pasek Blokady Ochronnej, przytacza najważniejszy nagłówek wywołujący alarm oraz podpowiada bezpieczny wariant (np. wstrzymanie wejścia lub bufor USDT/PAXG).",
                    "takeaway": "Od razu wiesz, co wywołało alarm i jaki warunek musi zostać spełniony, aby blokada zniknęła.",
                },
                {
                    "kicker": "ETAP 5 · ALERT DLA CZŁOWIEKA (HITL)",
                    "title": "Spokojny alert bez automatycznej wyprzedaży za plecami",
                    "body": "System wysyła alert w aplikacji i e-mail, pozwalając sprawdzić efekt ewentualnej sprzedaży w Symulatorze What-If. Nigdy nie wykonuje transakcji bez Ciebie.",
                    "takeaway": "AI gasi emocje w stresującym momencie, a ostateczna decyzja pozostaje w Twoich rękach.",
                },
            ],
        },
    }
    scenarios_json = json.dumps(scenarios_data, ensure_ascii=False).replace("</", "<\\/")

    html_doc = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 4px 2px 10px 2px;
    background: #ECEAE2;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    color: #1D1F23;
  }}
  .pic-shell {{
    background: #F5F4EE;
    border: 1px solid rgba(29, 31, 35, 0.16);
    border-top: 4px solid #C27D0E;
    border-radius: 14px;
    padding: 14px 16px 16px 16px;
    box-shadow: 0 6px 20px rgba(29, 31, 35, 0.05);
  }}
  .top-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding-bottom: 10px;
    margin-bottom: 10px;
    border-bottom: 1px solid rgba(29, 31, 35, 0.12);
  }}
  .stage-nav-bar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    margin-bottom: 10px;
  }}
  .stage-pill {{
    appearance: none;
    border: 1px solid rgba(29, 31, 35, 0.18);
    border-radius: 999px;
    background: #EAE7DE;
    color: #30333A;
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 750;
    padding: 4px 10px;
    cursor: pointer;
    transition: all 0.15s ease;
  }}
  .stage-pill:hover {{ background: #DFDBD0; border-color: #23262B; color: #1D1F23; }}
  .stage-pill.active-pill {{
    background: #C27D0E;
    color: #FFFFFF;
    border-color: #915906;
    box-shadow: 0 0 0 3px rgba(194, 125, 14, 0.24);
  }}
  .btn-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 7px;
  }}
  .p-btn {{
    appearance: none;
    border: 1px solid rgba(29, 31, 35, 0.22);
    border-radius: 9px;
    background: #F5F4EE;
    color: #1D1F23;
    font-family: inherit;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 12px;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(29, 31, 35, 0.08);
    transition: transform 0.08s ease, background 0.14s ease, box-shadow 0.14s ease;
  }}
  .p-btn:hover {{ background: #EAE7DE; transform: translateY(-1px); }}
  .p-btn.primary {{ background: #23262B; color: #F5F4EE; border-left: 4px solid #C27D0E; }}
  .p-btn.sc-harmony.active-sc {{ background: #146C43; color: #FFFFFF; border-color: #0E4F31; box-shadow: 0 0 0 3px rgba(20, 108, 67, 0.22); }}
  .p-btn.sc-shock.active-sc {{ background: #B4233C; color: #FFFFFF; border-color: #87182B; box-shadow: 0 0 0 3px rgba(180, 35, 60, 0.22); }}
  .canvas-box {{
    width: 100%;
    overflow-x: auto;
    background: #ECEAE1;
    border: 1px solid rgba(29, 31, 35, 0.14);
    border-radius: 12px;
    padding: 10px 6px;
  }}
  svg#pic-svg {{
    width: 100%;
    min-width: 900px;
    height: auto;
    display: block;
    user-select: none;
  }}
  .col-hdr {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 10.5px;
    font-weight: 800;
    fill: #4A4F57;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    transition: fill 0.2s ease;
  }}
  .col-hdr.selected-hdr {{ fill: #FFFFFF !important; }}
  .hdr-pill-bg {{
    opacity: 0;
    fill: #C27D0E;
    transition: opacity 0.22s ease;
  }}
  .hdr-pill-bg.active {{ opacity: 1; }}
  .card-bg {{
    fill: #F8F7F2;
    stroke: rgba(29, 31, 35, 0.34);
    stroke-width: 1.4;
    rx: 6;
    transition: stroke 0.2s ease, stroke-width 0.2s ease, fill 0.2s ease;
  }}
  @keyframes activeCardPulse {{
    0%, 100% {{ filter: drop-shadow(0 5px 14px rgba(194, 125, 14, 0.32)); }}
    50%      {{ filter: drop-shadow(0 8px 22px rgba(194, 125, 14, 0.54)); }}
  }}
  .stage-g {{ cursor: pointer; transition: opacity 0.22s ease, filter 0.22s ease; }}
  svg#pic-svg.has-selection .stage-g:not(.selected) {{
    opacity: 0.38;
    filter: saturate(0.55);
  }}
  .stage-g:hover .card-bg {{
    stroke: #C27D0E;
    stroke-width: 2.3;
    fill: #FCF9F0;
  }}
  .stage-g.selected .card-bg {{
    fill: #FFF7E0 !important;
    stroke: #C27D0E !important;
    stroke-width: 3.6 !important;
    animation: activeCardPulse 2.0s ease-in-out infinite;
  }}
  .ttl {{ font-size: 12.5px; font-weight: 800; fill: #1D1F23; }}
  .sub {{ font-size: 10.4px; fill: #4E535B; }}
  .mono {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 10.2px; font-weight: 800; }}
  .stream-path {{
    fill: none;
    stroke-width: 2.8;
    transition: stroke 0.25s ease;
  }}
  .stream-path.active-green {{ stroke: #0A7A3E; }}
  .stream-path.active-teal {{ stroke: #0E7490; }}
  .stream-path.active-gold {{ stroke: #D48806; }}
  .stream-path.active-red {{ stroke: #C41230; stroke-width: 3.1; }}

  /* Płynne, ciągłe animacje obrazkowe CSS wewnątrz scenek */
  @keyframes scanMove {{
    0%   {{ transform: translateY(0px); opacity: 0.9; }}
    50%  {{ transform: translateY(28px); opacity: 1; }}
    100% {{ transform: translateY(0px); opacity: 0.9; }}
  }}
  @keyframes spinSlow {{
    from {{ transform: rotate(0deg); }}
    to   {{ transform: rotate(360deg); }}
  }}
  @keyframes radarPulse {{
    0%   {{ transform: scale(0.55); opacity: 0.9; }}
    100% {{ transform: scale(1.65); opacity: 0; }}
  }}
  @keyframes candleBounce {{
    0%, 100% {{ transform: translateY(0px); }}
    50%      {{ transform: translateY(-3px); }}
  }}
  @keyframes sparkle {{
    0%, 100% {{ transform: scale(0.92); opacity: 0.78; }}
    50%      {{ transform: scale(1.15); opacity: 1; }}
  }}
  @keyframes shieldAlarm {{
    0%, 100% {{ opacity: 0.92; transform: scale(1); }}
    50%      {{ opacity: 1; transform: scale(1.06); }}
  }}
  @keyframes typingBar {{
    0%, 100% {{ opacity: 0.45; }}
    50%      {{ opacity: 1; }}
  }}

  .anim-scan {{ animation: scanMove 2.2s ease-in-out infinite; }}
  .anim-spin {{ transform-box: fill-box; transform-origin: center; animation: spinSlow 6s linear infinite; }}
  .anim-radar {{ transform-box: fill-box; transform-origin: center; animation: radarPulse 2.1s ease-out infinite; }}
  .anim-radar-2 {{ transform-box: fill-box; transform-origin: center; animation: radarPulse 2.1s ease-out 1.05s infinite; }}
  .anim-candle {{ animation: candleBounce 2.0s ease-in-out infinite; }}
  .anim-sparkle {{ transform-box: fill-box; transform-origin: center; animation: sparkle 1.8s ease-in-out infinite; }}
  .anim-shield-pulse {{ transform-box: fill-box; transform-origin: center; animation: shieldAlarm 1.1s ease-in-out infinite; }}
  .anim-line-1 {{ animation: typingBar 1.8s ease-in-out infinite; }}
  .anim-line-2 {{ animation: typingBar 1.8s ease-in-out 0.35s infinite; }}
  .anim-line-3 {{ animation: typingBar 1.8s ease-in-out 0.7s infinite; }}

  .paused-anim .anim-scan,
  .paused-anim .anim-spin,
  .paused-anim .anim-radar,
  .paused-anim .anim-radar-2,
  .paused-anim .anim-candle,
  .paused-anim .anim-sparkle,
  .paused-anim .anim-shield-pulse,
  .paused-anim .anim-line-1,
  .paused-anim .anim-line-2,
  .paused-anim .anim-line-3 {{
    animation-play-state: paused !important;
  }}

  /* Karta prostego opisu pod całym przebiegiem */
  .explain-card {{
    margin-top: 12px;
    background: #F8F7F2;
    border: 1px solid rgba(29, 31, 35, 0.16);
    border-left: 6px solid #146C43;
    border-radius: 12px;
    padding: 13px 16px;
    transition: border-left-color 0.25s ease;
  }}
  .explain-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 5px;
  }}
  .explain-kicker {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 800;
    color: #A66A00;
    letter-spacing: 0.07em;
    text-transform: uppercase;
  }}
  .explain-actions {{
    display: flex;
    align-items: center;
    gap: 7px;
  }}
  .explain-pill {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 800;
    padding: 2px 9px;
    color: #FFFFFF;
    border: 1px solid #111111;
  }}
  .reset-link {{
    appearance: none;
    border: 1px solid #C9C9C2;
    background: #F4F4EE;
    color: #18181B;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    cursor: pointer;
    display: none;
  }}
  .reset-link:hover {{ border-color: #111111; background: #EFEFEA; }}
  .explain-title {{ font-size: 15.5px; font-weight: 850; color: #0A0A0A; margin: 0 0 6px 0; }}
  .explain-body {{ font-size: 13.3px; line-height: 1.58; color: #18181B; margin: 0 0 8px 0; }}
  .explain-takeaway {{
    padding-top: 7px;
    border-top: 1px dashed #C9C9C2;
    font-size: 12.2px;
    font-weight: 700;
    color: #075C2E;
  }}
</style>
</head>
<body>
<div id="pic-shell" class="pic-shell">
  <!-- Pasek wyboru scenariusza (cały przepływ działa od razu jednocześnie!) -->
  <div class="top-bar">
    <div class="btn-row">
      <span style="font-size:11.5px;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:#4E535B;margin-right:4px;">Scenariusz działania:</span>
      <button id="sc-harmony" class="p-btn sc-harmony active-sc" type="button">▲ Zgodny wzrost (Silne Potwierdzenie)</button>
      <button id="sc-shock" class="p-btn sc-shock" type="button">🛡 Nagły szok z newsów (Blokada Ochronna!)</button>
    </div>
    <button id="btn-play" class="p-btn primary" type="button">⏸ Zatrzymaj ruch</button>
  </div>
  <div class="stage-nav-bar">
    <span style="font-size:10.5px;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:#5B6068;margin-right:2px;">Podświetl etap:</span>
    <button class="stage-pill active-pill" data-pick="0" type="button">Wszystkie</button>
    <button class="stage-pill" data-pick="1" type="button">1 · Dane</button>
    <button class="stage-pill" data-pick="2" type="button">2 · 3 Ekspertów</button>
    <button class="stage-pill" data-pick="3" type="button">3 · Waga + Tarcza</button>
    <button class="stage-pill" data-pick="4" type="button">4 · Gemini AI</button>
    <button class="stage-pill" data-pick="5" type="button">5 · Człowiek HITL</button>
  </div>

  <div class="canvas-box">
    <svg id="pic-svg" viewBox="0 0 1152 432" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="ma-green" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0A7A3E"/>
        </marker>
        <marker id="ma-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0E7490"/>
        </marker>
        <marker id="ma-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#D48806"/>
        </marker>
        <marker id="ma-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#C41230"/>
        </marker>
      </defs>

      <!-- Nagłówki 5 kolumn z podświetlanym tłem dla aktualnie zaznaczonego etapu -->
      <rect id="ch-bg-1" class="hdr-pill-bg" x="10" y="7" width="186" height="22" rx="11"/>
      <rect id="ch-bg-2" class="hdr-pill-bg" x="228" y="7" width="202" height="22" rx="11"/>
      <rect id="ch-bg-3" class="hdr-pill-bg" x="460" y="7" width="218" height="22" rx="11"/>
      <rect id="ch-bg-4" class="hdr-pill-bg" x="710" y="7" width="172" height="22" rx="11"/>
      <rect id="ch-bg-5" class="hdr-pill-bg" x="914" y="7" width="228" height="22" rx="11"/>
      <text id="ch-1" class="col-hdr" x="103" y="22" text-anchor="middle">1 · ŚWIAT I DANE</text>
      <text id="ch-2" class="col-hdr" x="329" y="22" text-anchor="middle">2 · 3 EKSPERTÓW AI</text>
      <text id="ch-3" class="col-hdr" x="569" y="22" text-anchor="middle">3 · WAGA + TARCZA</text>
      <text id="ch-4" class="col-hdr" x="796" y="22" text-anchor="middle">4 · TŁUMACZ GEMINI</text>
      <text id="ch-5" class="col-hdr" x="1028" y="22" text-anchor="middle">5 · CZŁOWIEK (HITL)</text>

      <!-- Wszystkie strumienie są stale podświetlone i animowane naraz -->
      <path id="sp-1a-2a" class="stream-path" data-kind="chart" d="M 190 98 C 212 98, 212 98, 232 98"/>
      <path id="sp-1b-2b" class="stream-path" data-kind="news" d="M 190 222 C 212 222, 212 222, 232 222"/>
      <path id="sp-1c-2c" class="stream-path" data-kind="macro" d="M 190 346 C 212 346, 212 346, 232 346"/>
      <path id="sp-1c-2b" class="stream-path" data-kind="macro" d="M 190 326 C 214 310, 214 252, 232 242"/>

      <path id="sp-2a-3" class="stream-path" data-kind="chart" d="M 424 98 C 446 98, 444 168, 464 168"/>
      <path id="sp-2b-3" class="stream-path" data-kind="news" d="M 424 222 C 444 222, 444 222, 464 222"/>
      <path id="sp-2c-3" class="stream-path" data-kind="macro" d="M 424 346 C 446 346, 444 276, 464 276"/>

      <path id="sp-3-4" class="stream-path" data-kind="decision" d="M 672 222 C 694 222, 694 222, 714 222"/>
      <path id="sp-4-5" class="stream-path" data-kind="decision" d="M 876 222 C 897 222, 897 222, 918 222"/>

      <!-- Warstwa lecących pakietów danych -->
      <g id="particles-layer"></g>

      <!-- ==================== ETAP 1: ŚWIAT I DANE ==================== -->
      <g id="stg-1" class="stage-g" data-stage="1">
        <rect class="card-bg" x="16" y="42" width="174" height="110"/>
        <rect x="16" y="42" width="174" height="4" fill="#0A7A3E"/>
        <g transform="translate(26, 56)">
          <rect x="0" y="0" width="60" height="44" fill="#F8F8F5" stroke="#D4D4CC" stroke-width="1"/>
          <line x1="10" y1="36" x2="10" y2="20" stroke="#C41230" stroke-width="1.4"/>
          <rect x="7" y="24" width="6" height="9" fill="#C41230"/>
          <line x1="22" y1="30" x2="22" y2="14" stroke="#0A7A3E" stroke-width="1.4"/>
          <rect x="19" y="18" width="6" height="10" fill="#0A7A3E"/>
          <line x1="34" y1="24" x2="34" y2="10" stroke="#0A7A3E" stroke-width="1.4"/>
          <rect x="31" y="13" width="6" height="9" fill="#0A7A3E"/>
          <g class="anim-candle">
            <line x1="48" y1="20" x2="48" y2="5" stroke="#0A7A3E" stroke-width="1.6"/>
            <rect x="44" y="8" width="8" height="10" fill="#0A7A3E" stroke="#111111" stroke-width="0.8"/>
          </g>
        </g>
        <text class="ttl" x="95" y="72">Ceny</text>
        <text class="ttl" x="95" y="88">i Portfel</text>
        <text class="sub" x="26" y="119">Świece z giełd 24/7</text>
        <text class="mono" x="26" y="138" fill="#0A7A3E">● Podgląd Read-Only</text>

        <rect class="card-bg" x="16" y="166" width="174" height="110"/>
        <rect id="bar-1b" x="16" y="166" width="174" height="4" fill="#0E7490"/>
        <g transform="translate(26, 180)">
          <rect x="0" y="4" width="38" height="38" fill="#F8F8F5" stroke="#111111" stroke-width="1.2"/>
          <rect id="news-head-box" x="5" y="9" width="28" height="7" fill="#0E7490"/>
          <line x1="5" y1="22" x2="33" y2="22" stroke="#52525B" stroke-width="2"/>
          <line x1="5" y1="28" x2="29" y2="28" stroke="#52525B" stroke-width="2"/>
          <line x1="5" y1="34" x2="23" y2="34" stroke="#52525B" stroke-width="2"/>
          <rect x="32" y="0" width="28" height="19" rx="2" fill="#FFFFFF" stroke="#111111" stroke-width="1.2"/>
          <text id="social-icon-txt" x="46" y="13" text-anchor="middle" style="font-size:10px;font-weight:900;" fill="#0E7490">@X</text>
        </g>
        <text class="ttl" x="95" y="196">Newsy</text>
        <text class="ttl" x="95" y="212">i Social</text>
        <text class="sub" x="26" y="243">Portale + wpisy z sieci</text>
        <text id="lbl-1b-status" class="mono" x="26" y="262" fill="#0E7490">● Dobre wiadomości</text>

        <rect class="card-bg" x="16" y="290" width="174" height="110"/>
        <rect id="bar-1c" x="16" y="290" width="174" height="4" fill="#D48806"/>
        <g transform="translate(26, 304)">
          <circle cx="22" cy="22" r="18" fill="#F8F8F5" stroke="#111111" stroke-width="1.3"/>
          <ellipse cx="22" cy="22" rx="9" ry="18" fill="none" stroke="#52525B" stroke-width="1"/>
          <line x1="4" y1="22" x2="40" y2="22" stroke="#52525B" stroke-width="1"/>
          <circle id="globe-pulse" class="anim-radar" cx="22" cy="22" r="13" fill="none" stroke="#0A7A3E" stroke-width="1.8"/>
          <path d="M 45 36 A 13 13 0 0 1 71 36" fill="none" stroke="#C9C9C2" stroke-width="4"/>
          <line id="fg-needle" x1="58" y1="36" x2="66" y2="26" stroke="#0A7A3E" stroke-width="2.2" stroke-linecap="round"/>
          <circle cx="58" cy="36" r="2.2" fill="#111111"/>
        </g>
        <text class="ttl" x="103" y="320">Świat</text>
        <text class="ttl" x="103" y="336">i Emocje</text>
        <text class="sub" x="26" y="367">Geopolityka + Nastroje</text>
        <text id="lbl-1c-status" class="mono" x="26" y="386" fill="#0A7A3E">● Spokojne otoczenie</text>
      </g>

      <!-- ==================== ETAP 2: 3 EKSPERTÓW AI ==================== -->
      <g id="stg-2" class="stage-g" data-stage="2">
        <rect class="card-bg" x="234" y="42" width="190" height="110"/>
        <rect x="234" y="42" width="190" height="4" fill="#111111"/>
        <g transform="translate(245, 57)">
          <g class="anim-spin">
            <circle cx="20" cy="20" r="12" fill="none" stroke="#111111" stroke-width="3" stroke-dasharray="4 3"/>
            <circle cx="20" cy="20" r="5" fill="#D48806"/>
          </g>
          <polyline points="42,32 52,26 60,29 74,10" fill="none" stroke="#0A7A3E" stroke-width="2.4"/>
          <circle cx="74" cy="10" r="3" fill="#0A7A3E"/>
        </g>
        <text class="ttl" x="330" y="72">Matematyk</text>
        <text class="sub" x="330" y="88">Trend i ryzyko</text>
        <text class="sub" x="245" y="116">Liczy średnie, RSI i VaR</text>
        <rect x="245" y="124" width="168" height="20" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1"/>
        <text class="mono" x="329" y="138" text-anchor="middle" fill="#075C2E">▲ WYKRES: WZROST</text>

        <rect class="card-bg" x="234" y="166" width="190" height="110"/>
        <rect id="bar-2b" x="234" y="166" width="190" height="4" fill="#0E7490"/>
        <g transform="translate(245, 180)">
          <rect x="2" y="2" width="54" height="38" fill="#F8F8F5" stroke="#111111" stroke-width="1.2"/>
          <line x1="8" y1="11" x2="48" y2="11" stroke="#A1A1AA" stroke-width="2"/>
          <line x1="8" y1="19" x2="44" y2="19" stroke="#A1A1AA" stroke-width="2"/>
          <line x1="8" y1="27" x2="50" y2="27" stroke="#A1A1AA" stroke-width="2"/>
          <line x1="8" y1="34" x2="36" y2="34" stroke="#A1A1AA" stroke-width="2"/>
          <rect id="nlp-scanner" class="anim-scan" x="0" y="5" width="58" height="4" fill="#0E7490" opacity="0.85"/>
        </g>
        <text class="ttl" x="312" y="196">Czytelnik NLP</text>
        <text class="sub" x="312" y="212">FinBERT + Gemini</text>
        <text class="sub" x="245" y="240">Ocenia emocje w tekstach</text>
        <rect id="box-2b-verdict" x="245" y="248" width="168" height="20" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1"/>
        <text id="txt-2b-verdict" class="mono" x="329" y="262" text-anchor="middle" fill="#075C2E">▲ NEWSY: POZYTYWNE</text>

        <rect class="card-bg" x="234" y="290" width="190" height="110"/>
        <rect id="bar-2c" x="234" y="290" width="190" height="4" fill="#D48806"/>
        <g transform="translate(245, 304)">
          <circle cx="26" cy="21" r="18" fill="#F8F8F5" stroke="#111111" stroke-width="1.2"/>
          <circle id="radar-ring-1" class="anim-radar" cx="26" cy="21" r="10" fill="none" stroke="#0A7A3E" stroke-width="1.8"/>
          <circle id="radar-ring-2" class="anim-radar-2" cx="26" cy="21" r="10" fill="none" stroke="#0A7A3E" stroke-width="1.6"/>
          <circle id="radar-core" cx="26" cy="21" r="4" fill="#0A7A3E"/>
        </g>
        <text class="ttl" x="304" y="320">Strażnik Makro</text>
        <text class="sub" x="304" y="336">Radar GPR i F&amp;G</text>
        <text class="sub" x="245" y="364">Wykrywa krachy i panikę</text>
        <rect id="box-2c-verdict" x="245" y="372" width="168" height="20" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1"/>
        <text id="txt-2c-verdict" class="mono" x="329" y="386" text-anchor="middle" fill="#075C2E">● RYZYKO: W NORMIE</text>
      </g>

      <!-- ==================== ETAP 3: WAGA DECYZYJNA + TARCZA BLOKADY ==================== -->
      <g id="stg-3" class="stage-g" data-stage="3">
        <rect class="card-bg" x="466" y="66" width="206" height="312"/>
        <rect id="bar-3" x="466" y="66" width="206" height="6" fill="#D48806"/>
        <text class="ttl" x="569" y="94" text-anchor="middle">Matryca Decyzyjna</text>
        <text class="sub" x="569" y="110" text-anchor="middle">Waży głosy 3 ekspertów</text>

        <g transform="translate(495, 126)">
          <polygon points="74,66 58,82 90,82" fill="#111111"/>
          <rect x="72" y="18" width="4" height="50" fill="#111111"/>
          <g id="scale-beam" transform="rotate(10 74 22)" style="transition: transform 0.6s ease;">
            <rect x="14" y="20" width="120" height="4" fill="#111111"/>
            <line x1="22" y1="24" x2="22" y2="48" stroke="#52525B" stroke-width="1.4"/>
            <path d="M 4 48 Q 22 60 40 48 Z" fill="#FCECEF" stroke="#C41230" stroke-width="1.4"/>
            <text x="22" y="45" text-anchor="middle" style="font-size:8.5px;font-weight:800;" fill="#9E0B24">RYZYKO</text>
            <line x1="126" y1="24" x2="126" y2="48" stroke="#52525B" stroke-width="1.4"/>
            <path d="M 108 48 Q 126 60 144 48 Z" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1.4"/>
            <text x="126" y="45" text-anchor="middle" style="font-size:8.5px;font-weight:800;" fill="#075C2E">WZROST</text>
          </g>
          <circle cx="74" cy="22" r="5" fill="#D48806" stroke="#111111" stroke-width="1.2"/>
        </g>

        <line x1="482" y1="226" x2="656" y2="226" stroke="#DCDCD4" stroke-width="1"/>

        <rect id="shield-card" x="480" y="240" width="178" height="122" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1.6"/>
        <g transform="translate(543, 250)">
          <g id="shield-emblem">
            <path id="shield-shape" d="M 26 2 L 48 11 L 48 27 C 48 41 38 51 26 56 C 14 51 4 41 4 27 L 4 11 Z" fill="#0A7A3E" stroke="#111111" stroke-width="1.6"/>
            <text id="shield-symbol" x="26" y="36" text-anchor="middle" fill="#FFFFFF" style="font-size:21px;font-weight:900;">✓</text>
          </g>
        </g>
        <text id="shield-title" class="mono" x="569" y="328" text-anchor="middle" fill="#075C2E">TARCZA: DROGA WOLNA</text>
        <text id="shield-sub" class="sub" x="569" y="346" text-anchor="middle">Brak szoku — sygnał przechodzi</text>
      </g>

      <!-- ==================== ETAP 4: TŁUMACZ GEMINI AI ==================== -->
      <g id="stg-4" class="stage-g" data-stage="4">
        <rect class="card-bg" x="716" y="106" width="160" height="232"/>
        <rect x="716" y="106" width="160" height="6" fill="#111111"/>
        <rect x="716" y="106" width="52" height="6" fill="#D48806"/>
        <text class="ttl" x="796" y="134" text-anchor="middle">Tłumacz Gemini</text>
        <text class="sub" x="796" y="150" text-anchor="middle">Liczby → Prosty język</text>

        <g transform="translate(760, 162)">
          <g class="anim-sparkle">
            <path d="M 36 0 L 43 20 L 63 27 L 43 34 L 36 54 L 29 34 L 9 27 L 29 20 Z" fill="#D48806" stroke="#111111" stroke-width="1.3"/>
          </g>
        </g>

        <g transform="translate(735, 228)">
          <rect x="0" y="0" width="122" height="72" fill="#F8F8F5" stroke="#111111" stroke-width="1.2"/>
          <rect id="rep-top-stripe" x="0" y="0" width="5" height="72" fill="#D48806"/>
          <rect class="anim-line-1" x="12" y="11" width="96" height="6" fill="#111111"/>
          <rect class="anim-line-2" x="12" y="25" width="82" height="5" fill="#71717A"/>
          <rect class="anim-line-3" x="12" y="37" width="92" height="5" fill="#71717A"/>
          <rect class="anim-line-1" x="12" y="51" width="66" height="5" fill="#0E7490"/>
        </g>
        <text class="mono" x="796" y="322" text-anchor="middle" fill="#A66A00">4 krótkie punkty PL</text>
      </g>

      <!-- ==================== ETAP 5: INWESTOR / CZŁOWIEK (HITL) — SZEROKI BOKS Z LUZEM ==================== -->
      <g id="stg-5" class="stage-g" data-stage="5">
        <rect class="card-bg" x="920" y="72" width="216" height="300"/>
        <rect id="bar-5" x="920" y="72" width="216" height="6" fill="#0A7A3E"/>

        <g transform="translate(1002, 90)">
          <circle cx="26" cy="18" r="12" fill="#F8F8F5" stroke="#111111" stroke-width="1.6"/>
          <path d="M 6 50 C 6 36, 46 36, 46 50" fill="#111111"/>
          <circle cx="42" cy="10" r="6" fill="#D48806" stroke="#111111" stroke-width="1.1"/>
          <text x="42" y="13" text-anchor="middle" fill="#FFFFFF" style="font-size:8px;font-weight:900;">✓</text>
        </g>
        <text class="ttl" x="1028" y="160" text-anchor="middle">Ty (Inwestor)</text>
        <text class="sub" x="1028" y="175" text-anchor="middle">Ostateczna decyzja</text>

        <!-- Wielki badge sygnału -->
        <rect id="final-badge-bg" x="934" y="187" width="188" height="38" fill="#0A7A3E"/>
        <text id="final-badge-txt" x="1028" y="211" text-anchor="middle" fill="#FFFFFF" style="font-family:JetBrains Mono,Consolas,monospace;font-size:13px;font-weight:900;letter-spacing:0.04em;">▲ SYGNAŁ: KUP</text>

        <!-- Przyciski HITL -->
        <rect x="934" y="237" width="90" height="25" fill="#E8F5EE" stroke="#0A7A3E" stroke-width="1.2"/>
        <text x="979" y="253" text-anchor="middle" class="mono" fill="#075C2E">✓ Zatwierdź</text>
        <rect x="1032" y="237" width="90" height="25" fill="#FCECEF" stroke="#C41230" stroke-width="1.2"/>
        <text x="1077" y="253" text-anchor="middle" class="mono" fill="#9E0B24">✕ Odrzuć</text>

        <!-- Kłódka Read-Only + Raport e-mail (wyśrodkowane z dużym zapasem marginesu!) -->
        <rect x="934" y="276" width="188" height="82" fill="#111111" class="readonly-dark-box"/>
        <rect x="934" y="276" width="5" height="82" fill="#D48806"/>
        <g transform="translate(949, 289)">
          <path d="M 4 8 V 5 A 4 4 0 0 1 12 5 V 8" fill="none" stroke="#D48806" stroke-width="1.8"/>
          <rect x="2" y="8" width="12" height="10" fill="#D48806"/>
        </g>
        <text x="971" y="302" fill="#D48806" style="font-family:JetBrains Mono,Consolas,monospace;font-size:10.5px;font-weight:800;letter-spacing:0.04em;">TYLKO DO ODCZYTU</text>
        <text x="949" y="324" fill="#FFFFFF" style="font-size:10.5px;font-weight:700;">Brak dostępu do środków</text>
        <line x1="949" y1="333" x2="1108" y2="333" stroke="#2F2F35" stroke-width="1"/>
        <text x="949" y="348" fill="#D4D4CC" style="font-size:10px;">✉ Raport e-mail · Dziennik HITL</text>
      </g>
    </svg>
  </div>

  <!-- Zwięzły opis całego przebiegu (lub klikniętego etapu) -->
  <div id="explain-card" class="explain-card">
    <div class="explain-top">
      <span id="ex-kicker" class="explain-kicker"></span>
      <div class="explain-actions">
        <button id="btn-reset-overview" class="reset-link" type="button">← Pokaż opis całego przebiegu</button>
        <span id="ex-pill" class="explain-pill"></span>
      </div>
    </div>
    <h3 id="ex-title" class="explain-title"></h3>
    <p id="ex-body" class="explain-body"></p>
    <div id="ex-takeaway" class="explain-takeaway"></div>
  </div>
</div>

<script>
(function() {{
  const scenarios = {scenarios_json};
  let scKey = 'harmony';
  let selectedStage = null; // null = opis całego przebiegu od razu
  let playing = true;
  let animClock = 0;
  let lastTs = performance.now();

  const shell = document.getElementById('pic-shell');
  const btnPlay = document.getElementById('btn-play');
  const btnHarmony = document.getElementById('sc-harmony');
  const btnShock = document.getElementById('sc-shock');
  const btnResetOverview = document.getElementById('btn-reset-overview');
  const stages = [1, 2, 3, 4, 5].map(n => document.getElementById('stg-' + n));
  const hdrs = [1, 2, 3, 4, 5].map(n => document.getElementById('ch-' + n));
  const hdrBgs = [1, 2, 3, 4, 5].map(n => document.getElementById('ch-bg-' + n));
  const svgEl = document.getElementById('pic-svg');
  const stagePills = Array.from(document.querySelectorAll('.stage-pill'));
  const paths = Array.from(document.querySelectorAll('.stream-path'));
  const pLayer = document.getElementById('particles-layer');

  // 2 płynące cząsteczki z lekką aureolą na KAŻDEJ ścieżce jednocześnie!
  const particles = [];
  paths.forEach((pEl, i) => {{
    const len = pEl.getTotalLength();
    for (let copy = 0; copy < 2; copy++) {{
      const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
      const halo = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      halo.setAttribute('r', '8.2');
      halo.setAttribute('opacity', '0.24');
      const core = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      core.setAttribute('r', '4.2');
      core.setAttribute('stroke', '#111111');
      core.setAttribute('stroke-width', '1.1');
      g.appendChild(halo);
      g.appendChild(core);
      pLayer.appendChild(g);
      particles.push({{
        g, halo, core,
        path: pEl,
        len,
        kind: pEl.dataset.kind,
        phase: (copy * 0.5 + (i * 0.19)) % 1.0
      }});
    }}
  }});

  function colorForKind(kind) {{
    if (scKey === 'shock') {{
      if (kind === 'chart') return '#0A7A3E';
      return '#C41230';
    }}
    if (kind === 'chart' || kind === 'decision') return '#0A7A3E';
    if (kind === 'news') return '#0E7490';
    return '#D48806';
  }}

  function markerForColor(hex) {{
    if (hex === '#0A7A3E') return 'url(#ma-green)';
    if (hex === '#0E7490') return 'url(#ma-teal)';
    if (hex === '#C41230') return 'url(#ma-red)';
    return 'url(#ma-gold)';
  }}

  function renderExplainPanel() {{
    const sc = scenarios[scKey];
    const pill = document.getElementById('ex-pill');
    pill.textContent = sc.badge;
    pill.style.background = sc.badge_color;

    svgEl.classList.toggle('has-selection', selectedStage !== null);
    stages.forEach((g, idx) => g.classList.toggle('selected', selectedStage === (idx + 1)));
    hdrs.forEach((h, idx) => h.classList.toggle('selected-hdr', selectedStage === (idx + 1)));
    hdrBgs.forEach((b, idx) => b && b.classList.toggle('active', selectedStage === (idx + 1)));
    stagePills.forEach(p => {{
      const v = Number(p.dataset.pick);
      p.classList.toggle('active-pill', (selectedStage === null && v === 0) || (selectedStage === v));
    }});

    if (selectedStage === null) {{
      document.getElementById('ex-kicker').textContent = sc.overview_kicker;
      document.getElementById('ex-title').textContent = sc.overview_title;
      document.getElementById('ex-body').textContent = sc.overview_body;
      document.getElementById('ex-takeaway').textContent = sc.overview_takeaway;
      btnResetOverview.style.display = 'none';
    }} else {{
      const st = sc.stages[selectedStage - 1];
      document.getElementById('ex-kicker').textContent = st.kicker;
      document.getElementById('ex-title').textContent = st.title;
      document.getElementById('ex-body').textContent = st.body;
      document.getElementById('ex-takeaway').textContent = st.takeaway;
      btnResetOverview.style.display = 'inline-block';
    }}
  }}

  function applyScenarioVisuals() {{
    const isShock = scKey === 'shock';
    btnHarmony.classList.toggle('active-sc', !isShock);
    btnShock.classList.toggle('active-sc', isShock);

    // 1B Newsy & 1C Makro
    document.getElementById('bar-1b').setAttribute('fill', isShock ? '#C41230' : '#0E7490');
    document.getElementById('news-head-box').setAttribute('fill', isShock ? '#C41230' : '#0E7490');
    document.getElementById('social-icon-txt').setAttribute('fill', isShock ? '#C41230' : '#0E7490');
    const lbl1b = document.getElementById('lbl-1b-status');
    lbl1b.textContent = isShock ? '● ALARM: Złe wiadomości!' : '● Dobre wiadomości';
    lbl1b.setAttribute('fill', isShock ? '#C41230' : '#0E7490');

    document.getElementById('bar-1c').setAttribute('fill', isShock ? '#C41230' : '#D48806');
    document.getElementById('globe-pulse').setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E');
    const needle = document.getElementById('fg-needle');
    needle.setAttribute('x2', isShock ? '48' : '67');
    needle.setAttribute('y2', '27');
    needle.setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E');
    const lbl1c = document.getElementById('lbl-1c-status');
    lbl1c.textContent = isShock ? '● SZOK GPR / Strach!' : '● Spokojne otoczenie';
    lbl1c.setAttribute('fill', isShock ? '#C41230' : '#0A7A3E');

    // 2B Czytelnik NLP & 2C Strażnik Makro
    document.getElementById('bar-2b').setAttribute('fill', isShock ? '#C41230' : '#0E7490');
    document.getElementById('nlp-scanner').setAttribute('fill', isShock ? '#C41230' : '#0E7490');
    document.getElementById('box-2b-verdict').setAttribute('fill', isShock ? '#FCECEF' : '#E8F5EE');
    document.getElementById('box-2b-verdict').setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E');
    const txt2b = document.getElementById('txt-2b-verdict');
    txt2b.textContent = isShock ? '▼ NEWSY: SILNY ALARM' : '▲ NEWSY: POZYTYWNE';
    txt2b.setAttribute('fill', isShock ? '#9E0B24' : '#075C2E');

    document.getElementById('bar-2c').setAttribute('fill', isShock ? '#C41230' : '#D48806');
    ['radar-ring-1', 'radar-ring-2'].forEach(id => document.getElementById(id).setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E'));
    document.getElementById('radar-core').setAttribute('fill', isShock ? '#C41230' : '#0A7A3E');
    document.getElementById('box-2c-verdict').setAttribute('fill', isShock ? '#FCECEF' : '#E8F5EE');
    document.getElementById('box-2c-verdict').setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E');
    const txt2c = document.getElementById('txt-2c-verdict');
    txt2c.textContent = isShock ? '⚠ SKOK RYZYKA GPR!' : '● RYZYKO: W NORMIE';
    txt2c.setAttribute('fill', isShock ? '#9E0B24' : '#075C2E');

    // 3 Waga szalkowa i Tarcza Blokady
    document.getElementById('bar-3').setAttribute('fill', isShock ? '#C41230' : '#D48806');
    document.getElementById('scale-beam').setAttribute('transform', isShock ? 'rotate(-14 74 22)' : 'rotate(12 74 22)');
    document.getElementById('shield-card').setAttribute('fill', isShock ? '#FCECEF' : '#E8F5EE');
    document.getElementById('shield-card').setAttribute('stroke', isShock ? '#C41230' : '#0A7A3E');
    document.getElementById('shield-shape').setAttribute('fill', isShock ? '#C41230' : '#0A7A3E');
    document.getElementById('shield-symbol').textContent = isShock ? '!' : '✓';
    document.getElementById('shield-emblem').classList.toggle('anim-shield-pulse', isShock);
    const shT = document.getElementById('shield-title');
    shT.textContent = isShock ? 'STOP! BLOKADA OCHRONNA' : 'TARCZA: DROGA WOLNA';
    shT.setAttribute('fill', isShock ? '#9E0B24' : '#075C2E');
    document.getElementById('shield-sub').textContent = isShock ? 'Zablokowano zakup przed spadkiem!' : 'Brak szoku — sygnał przechodzi';

    // 4 Gemini & 5 Człowiek HITL
    document.getElementById('rep-top-stripe').setAttribute('fill', isShock ? '#C41230' : '#D48806');
    document.getElementById('bar-5').setAttribute('fill', isShock ? '#C41230' : '#0A7A3E');
    document.getElementById('final-badge-bg').setAttribute('fill', isShock ? '#C41230' : '#0A7A3E');
    document.getElementById('final-badge-txt').textContent = isShock ? '🛡 WSTRZYMAJ / CHROŃ' : '▲ SYGNAŁ: KUP';
    document.getElementById('explain-card').style.borderLeftColor = isShock ? '#C41230' : '#0A7A3E';

    // Kolorowanie wszystkich 9 strumieni jednocześnie
    paths.forEach(p => {{
      p.classList.remove('active-green', 'active-teal', 'active-gold', 'active-red');
      const c = colorForKind(p.dataset.kind);
      if (c === '#0A7A3E') p.classList.add('active-green');
      else if (c === '#0E7490') p.classList.add('active-teal');
      else if (c === '#C41230') p.classList.add('active-red');
      else p.classList.add('active-gold');
      p.setAttribute('marker-end', markerForColor(c));
    }});

    renderExplainPanel();
  }}

  btnHarmony.addEventListener('click', () => {{ scKey = 'harmony'; applyScenarioVisuals(); }});
  btnShock.addEventListener('click', () => {{ scKey = 'shock'; applyScenarioVisuals(); }});
  btnResetOverview.addEventListener('click', () => {{ selectedStage = null; renderExplainPanel(); }});
  btnPlay.addEventListener('click', () => {{
    playing = !playing;
    btnPlay.textContent = playing ? '⏸ Zatrzymaj ruch' : '▶ Wznów ruch';
    shell.classList.toggle('paused-anim', !playing);
    lastTs = performance.now();
  }});
  stages.forEach((g, idx) => g.addEventListener('click', () => {{
    selectedStage = (selectedStage === idx + 1) ? null : (idx + 1);
    renderExplainPanel();
  }}));
  stagePills.forEach(p => p.addEventListener('click', () => {{
    const v = Number(p.dataset.pick);
    selectedStage = v === 0 ? null : v;
    renderExplainPanel();
  }}));

  function tick(now) {{
    const dt = now - lastTs;
    lastTs = now;
    if (playing) {{
      animClock += dt;
    }}
    const spd = 0.00046;
    particles.forEach(pk => {{
      const pr = ((animClock * spd) + pk.phase) % 1.0;
      const pt = pk.path.getPointAtLength(pr * pk.len);
      const col = colorForKind(pk.kind);
      pk.halo.setAttribute('cx', pt.x.toFixed(1));
      pk.halo.setAttribute('cy', pt.y.toFixed(1));
      pk.halo.setAttribute('fill', col);
      pk.core.setAttribute('cx', pt.x.toFixed(1));
      pk.core.setAttribute('cy', pt.y.toFixed(1));
      pk.core.setAttribute('fill', col);
    }});
    requestAnimationFrame(tick);
  }}

  applyScenarioVisuals();
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>"""
    return _apply_dark_mode_to_flow_html(html_doc) if dark_mode else html_doc


# ==============================================================================
# TRYB 2: ANALIZA NA ŻYWYCH DANYCH (WYBRANA KRYPTOWALUTA Z PORTFELA / RYNKU)
# ==============================================================================
def _trend_human_pl(trend: str) -> str:
    return {
        "UPTREND": "wzrostowy (ceny idą w górę)",
        "DOWNTREND": "spadkowy (ceny słabną)",
        "NEUTRAL": "boczny (brak wyraźnego kierunku)",
    }.get(trend, "neutralny")


def _nlp_human_pl(score: float) -> str:
    if score >= 0.15:
        return "optymistyczne (pozytywny nastrój)"
    if score <= -0.15:
        return "ostrzegawcze / niepokojące (negatywny nastrój)"
    return "zrównoważone / mieszane"


def _fg_human_pl(val: float) -> str:
    if val <= 24:
        return "ekstremalny strach na rynku"
    if val <= 44:
        return "ostrożność i strach inwestorów"
    if val <= 55:
        return "równowaga emocji"
    if val <= 75:
        return "chciwość i optymizm"
    return "ekstremalna chciwość (ryzyko przegrzania)"


def _engine_human_label(nlp_engine: str) -> str:
    low = (nlp_engine or "").lower()
    if "finbert+gemini" in low:
        return "FinBERT + Gemini AI (55/45)"
    if "finbert" in low and "fallback" not in low:
        return "FinBERT (model finansowy)"
    if "gemini" in low and "brak" not in low and "fallback" not in low:
        return "Google Gemini AI (NLP)"
    return "Leksykon finansowo-geopolityczny"


def _rationale_short_badge(rationale_engine: str) -> str:
    """Zwięzła etykieta mieszcząca się czysto w ramce etapu 4 (bez ucinania w połowie nazwy)."""
    low = (rationale_engine or "").lower()
    if "gemini" in low:
        if "flash-lite" in low:
            return "Gemini Flash-Lite"
        if "2.5-flash" in low:
            return "Gemini 2.5 Flash"
        return "Google Gemini AI"
    return "Szablon lokalny"


def _why_decision_human_pl(data: dict[str, Any]) -> str:
    sym = data["symbol"]
    action = data["action"]
    tech = float(data["technical_score"])
    nlp = float(data["sentiment_score"])
    comb = float(data["combined_score"])
    fg = float(data["fear_greed"])
    gpr_ratio = float(data["gpr_spike_ratio"])
    override = bool(data["protective_override"])
    rule = str(data.get("rule_triggered", ""))

    if override:
        return (
            f"Dla {sym} uruchomiła się Blokada Ochronna: wykres cenowy wygląda jeszcze dobrze ({tech:+.2f}), "
            f"ale wiadomości z rynku ({nlp:+.2f}) i napięcie geopolityczne (GPR {gpr_ratio:.2f}× normy) ostrzegają przed szokiem. "
            f"System celowo zablokował zakup i zmienił zalecenie na „{action}”, aby chronić Twój kapitał."
        )
    if rule == "STRONG_CONFIRMATION":
        return (
            f"Dla {sym} wszystkie kluczowe modele mówią jednym głosem: wykres rośnie ({tech:+.2f}), "
            f"wiadomości są pozytywne ({nlp:+.2f}), a ryzyko geopolityczne jest spokojne. "
            f"Dlatego Matryca Decyzyjna wydała silną rekomendację „{action}” (wynik łączny {comb:+.2f})."
        )
    if rule == "SAFE_HAVEN_ROTATION":
        return (
            f"{sym} pełni rolę bezpiecznej przystani (Safe Haven). Ponieważ otoczenie rynkowe lub ryzyko portfela jest podwyższone, "
            f"system rekomenduje „{action}” jako tarczę stabilizującą Twój kapitał."
        )
    if rule == "SAFE_HAVEN_BUFFER":
        return (
            f"{sym} to Twoja rezerwa płynności (bezpieczna przystań). Rekomendacja „{action}” oznacza, że warto zachować ten bufor "
            f"na spokojne przetrwanie wahań i wykorzystanie przyszłych okazji."
        )
    if action == "SPRZEDAJ":
        return (
            f"Dla {sym} zarówno model matematyczny ({tech:+.2f}), jak i ocena wiadomości ({nlp:+.2f}) pokazują przewagę ryzyka "
            f"(wynik łączny {comb:+.2f}). System proponuje „SPRZEDAJ”, czyli rozważenie zmniejszenia pozycji lub zabezpieczenia części kapitału."
        )
    if action in {"KUP", "SILNE KUP"}:
        return (
            f"Dla {sym} przewaga czynników wzrostowych (wykres {tech:+.2f}, wiadomości {nlp:+.2f}, Fear & Greed {fg:.0f}/100) "
            f"przekroczyła próg wejścia (wynik {comb:+.2f}). Stąd zalecenie „{action}” — najlepiej realizowane stopniowo i świadomie."
        )
    if action == "WSTRZYMAJ SIĘ":
        return (
            f"Dla {sym} brakuje dziś bezpiecznego potwierdzenia wejścia (wykres {tech:+.2f}, wiadomości {nlp:+.2f}, wynik {comb:+.2f}). "
            f"System radzi „WSTRZYMAJ SIĘ” — czasem najlepszą decyzją inwestycyjną jest cierpliwe poczekanie na lepszy moment."
        )
    return (
        f"Dla {sym} sygnały z wykresu ({tech:+.2f}) oraz wiadomości ({nlp:+.2f}) wzajemnie się równoważą (wynik {comb:+.2f}). "
        f"System proponuje „TRZYMAJ” — brak nagłego powodu do panicznej sprzedaży ani do agresywnego dokupowania."
    )


def build_architecture_flow_html(flow_data: dict[str, Any], dark_mode: bool = False) -> str:
    """
    Generuje samodzielny, responsywny dokument HTML + SVG + JS z płynną animacją przepływu danych
    między 5 etapami systemu wieloagentowego na żywych danych dla wybranego aktywa.
    """
    sym = str(flow_data.get("symbol", "BTC"))
    name = str(flow_data.get("name", "Bitcoin"))
    price_str = str(flow_data.get("price_str", "$0.00"))
    action = str(flow_data.get("action", "TRZYMAJ"))
    action_color = ACTION_COLORS.get(action, "#3F3F46")
    confidence_pct = int(round(float(flow_data.get("confidence", 0.5)) * 100))
    tech_score = float(flow_data.get("technical_score", 0.0))
    nlp_score = float(flow_data.get("sentiment_score", 0.0))
    fg_val = float(flow_data.get("fear_greed", 50.0))
    fg_score = float(flow_data.get("fg_modifier", 0.0))
    combined = float(flow_data.get("combined_score", 0.0))
    gpr_val = float(flow_data.get("gpr_value", 100.0))
    gpr_ratio = float(flow_data.get("gpr_spike_ratio", 1.0))
    gpr_elev = bool(flow_data.get("gpr_is_elevated", False))
    override = bool(flow_data.get("protective_override", False))
    rsi = flow_data.get("rsi")
    rsi_str = f"{float(rsi):.1f}" if rsi is not None else "b/d"
    trend = str(flow_data.get("trend", "NEUTRAL"))
    var95 = float(flow_data.get("var95", 0.0))
    nlp_engine_raw = str(flow_data.get("nlp_engine", "lexicon"))
    nlp_engine_human = _engine_human_label(nlp_engine_raw)
    news_count = int(flow_data.get("news_count", 0))
    top_headline = str(flow_data.get("top_headline", "") or "Brak dominującego nagłówka w tym cyklu.")[:95]
    rationale_engine = str(flow_data.get("rationale_engine", "Szablon lokalny"))
    rule_label = RULE_LABELS_PL.get(str(flow_data.get("rule_triggered", "NEUTRAL")), "Standardowa reguła")
    w_tech = int(round(float(flow_data.get("weight_technical", 0.50)) * 100))
    w_sent = int(round(float(flow_data.get("weight_sentiment", 0.35)) * 100))
    w_fg = max(0, 100 - w_tech - w_sent)
    avg_buy = flow_data.get("avg_buy_price")
    pnl_pct = flow_data.get("unrealized_pnl_pct")
    pnl_chip = (
        f"Twój zakup: {format_usd(float(avg_buy))} (PnL {float(pnl_pct):+.1f}%)"
        if (avg_buy and pnl_pct is not None)
        else "Kontekst portfelowy: tryb obserwacji"
    )

    why_decision = _why_decision_human_pl(flow_data)

    step_stories = [
        {
            "step": 1,
            "kicker": "KROK 1 Z 5 · ZBIERANIE FAKTÓW ZE ŚWIATA",
            "title": f"System najpierw zbiera świeże dane dla {sym} z trzech niezależnych źródeł",
            "body": (
                f"Zamiast zgadywać z jednego wykresu, Agent Ekstrakcji jednocześnie pobiera: "
                f"(1) historię cen giełdowych i stan portfela (bieżący kurs {sym}: {price_str}), "
                f"(2) {news_count} najnowszych wiadomości z portali finansowych oraz wpisów społeczności (m.in. „{top_headline}”), "
                f"oraz (3) barometry globalnego nastroju: Indeks Ryzyka Geopolitycznego GPR ({gpr_val:.1f} pkt) i emocje inwestorów Fear & Greed ({fg_val:.0f}/100)."
            ),
            "takeaway": "Wniosek z etapu: jeden obraz rynku powstaje z twardych cen, newsów i klimatu makro — nigdy z jednego źródła.",
        },
        {
            "step": 2,
            "kicker": "KROK 2 Z 5 · TRZEJ NIEZALEŻNI EKSPERCI (MODELE)",
            "title": "Trzy różne modele oceniają te dane niezależnie — każdy zna się na czymś innym",
            "body": (
                f"① Model Matematyczny liczy trend ({_trend_human_pl(trend)}), tempo zmian RSI ({rsi_str}) i dzienne ryzyko VaR ({var95:.2f}%), "
                f"wystawiając ocenę {tech_score:+.2f}. "
                f"② Silnik NLP ({nlp_engine_human}) „czyta” nagłówki jak analityk i ocenia, że wiadomości są {_nlp_human_pl(nlp_score)} ({nlp_score:+.2f}). "
                f"③ Strażnik Makro sprawdza nastroje tłumu ({_fg_human_pl(fg_val)}) oraz czy nie ma skoku napięć geopolitycznych (GPR: {gpr_ratio:.2f}× średniej)."
            ),
            "takeaway": "Wniosek z etapu: matematyka nie czyta wiadomości, a model językowy nie liczy ryzyka — dopiero razem widzą pełny obraz.",
        },
        {
            "step": 3,
            "kicker": "KROK 3 Z 5 · MATRYCA DECYZYJNA I BLOKADA OCHRONNA",
            "title": "Głosowanie modeli według wag + bezpiecznik przed krachem (Blokada Ochronna)",
            "body": (
                f"Matryca Decyzyjna łączy oceny trzech ekspertów według przejrzystych wag "
                f"({w_tech}% matematyka + {w_sent}% wiadomości NLP/GPR + {w_fg}% emocje Fear & Greed), co daje wynik łączny {combined:+.2f} "
                f"(reguła: {rule_label}). Następnie wynik przechodzi przez bramkę bezpieczeństwa: "
                + (
                    "TU ZADZIAŁAŁA BLOKADA OCHRONNA — mimo dobrego wykresu złe wiadomości/geopolityka zablokowały ryzykowny zakup!"
                    if override
                    else "bramka sprawdziła, czy nie ma nagłego szoku geopolitycznego — w tym cyklu nie musiała nadpisywać sygnału."
                )
            ),
            "takeaway": "Wniosek z etapu: decyzja nie jest «czarną skrzynką» — każda waga i próg bezpieczeństwa są jawne i kontrolowane.",
        },
        {
            "step": 4,
            "kicker": "KROK 4 Z 5 · GEMINI AI JAKO TŁUMACZ NA LUDZKI JĘZYK",
            "title": "Zamiana surowych cyfr w krótkie, zrozumiałe uzasadnienie po polsku",
            "body": (
                f"Surowe liczby typu „Tech {tech_score:+.2f}, NLP {nlp_score:+.2f}, VaR {var95:.2f}%” trudno szybko zinterpretować. "
                f"Dlatego na tym etapie {rationale_engine} dostaje gotowe, policzone fakty (nie wymyśla liczb!) i układa z nich "
                f"4 zwięzłe punkty: wniosek i plan działania, ocenę ryzyka, kontekst newsów oraz warunek zmiany decyzji. "
                f"Uwzględnia też Twój kontekst ({pnl_chip}), aby ostrzec np. przed emocjonalnym trzymaniem straty."
            ),
            "takeaway": "Wniosek z etapu: Gemini AI tłumaczy decyzję na prosty język, ale nie zmienia twardych obliczeń Matrycy.",
        },
        {
            "step": 5,
            "kicker": f"KROK 5 Z 5 · FINALNA REKOMENDACJA I NADZÓR CZŁOWIEKA (HITL)",
            "title": f"Dlaczego dla {sym} pojawiła się rekomendacja „{action}” (pewność {confidence_pct}%)?",
            "body": why_decision,
            "takeaway": "Najważniejsza zasada bezpieczeństwa (Human-in-the-Loop): aplikacja działa w trybie tylko do odczytu (Read-Only) — AI doradza, ale to ZAWSZE człowiek podejmuje ostateczną decyzję.",
        },
    ]

    stories_json = json.dumps(step_stories, ensure_ascii=False).replace("</", "<\\/")

    def _sgn_col(val: float) -> str:
        if val >= 0.12:
            return "#0A7A3E"
        if val <= -0.12:
            return "#C41230"
        return "#3F3F46"

    tech_col = _sgn_col(tech_score)
    nlp_col = _sgn_col(nlp_score)
    comb_col = _sgn_col(combined)
    gpr_col = "#C41230" if gpr_elev else "#0A7A3E"
    gate_bg = "#FCECEF" if override else "#E8F5EE"
    gate_fg = "#9E0B24" if override else "#075C2E"
    gate_txt = "BLOKADA AKTYWNA!" if override else "BEZPIECZNIK: OK"

    bar_tech_w = max(18, int(round(1.62 * w_tech)))
    bar_sent_w = max(18, int(round(1.62 * w_sent)))
    bar_fg_w = max(12, int(round(1.62 * w_fg)))

    html_doc = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 4px 2px 10px 2px;
    background: #ECEAE2;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    color: #1D1F23;
  }}
  .flow-shell {{
    background: #F5F4EE;
    border: 1px solid rgba(29, 31, 35, 0.16);
    border-top: 4px solid #C27D0E;
    border-radius: 14px;
    padding: 14px 16px 16px 16px;
    box-shadow: 0 6px 20px rgba(29, 31, 35, 0.05);
  }}
  .flow-toolbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding-bottom: 12px;
    margin-bottom: 12px;
    border-bottom: 1px solid rgba(29, 31, 35, 0.12);
  }}
  .flow-btn-group {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }}
  .f-btn {{
    appearance: none;
    border: 1px solid rgba(29, 31, 35, 0.20);
    border-radius: 9px;
    background: #F5F4EE;
    color: #1D1F23;
    font-family: inherit;
    font-size: 12px;
    font-weight: 700;
    padding: 6px 11px;
    cursor: pointer;
    box-shadow: 0 2px 6px rgba(29, 31, 35, 0.07);
    transition: transform 0.08s ease, background 0.14s ease, box-shadow 0.14s ease;
  }}
  .f-btn:hover {{ background: #EAE7DE; transform: translateY(-1px); }}
  .f-btn.primary {{ background: #23262B; color: #F5F4EE; border-left: 4px solid #C27D0E; }}
  .f-btn.primary:hover {{ background: #353941; }}
  .f-btn.step-active {{
    background: #C27D0E;
    color: #FFFFFF;
    border-color: #915906;
    box-shadow: 0 0 0 3px rgba(194, 125, 14, 0.28), 0 4px 12px rgba(194, 125, 14, 0.25);
    transform: translateY(-1px);
  }}
  .flow-hint {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    color: #5B6068;
    font-weight: 600;
  }}
  .svg-wrap {{
    width: 100%;
    overflow-x: auto;
    background: #ECEAE1;
    border: 1px solid rgba(29, 31, 35, 0.14);
    border-radius: 12px;
    padding: 8px 6px;
  }}
  svg#arch-svg {{
    width: 100%;
    min-width: 860px;
    height: auto;
    display: block;
    user-select: none;
  }}
  @keyframes liveStepPulse {{
    0%, 100% {{ filter: drop-shadow(0 5px 14px rgba(194, 125, 14, 0.34)); }}
    50%      {{ filter: drop-shadow(0 8px 24px rgba(194, 125, 14, 0.56)); }}
  }}
  .stage-group {{ cursor: pointer; transition: opacity 0.25s ease, filter 0.25s ease; }}
  .stage-group.dim {{ opacity: 0.34; filter: saturate(0.50); }}
  .stage-group.past {{ opacity: 0.58; filter: saturate(0.75); }}
  .stage-group.active {{ opacity: 1 !important; filter: none !important; }}
  .stage-group.active .node-box {{
    fill: #FFF7E0 !important;
    stroke: #C27D0E !important;
    stroke-width: 3.6 !important;
    animation: liveStepPulse 2.0s ease-in-out infinite;
  }}
  .node-box {{
    fill: #F8F7F2;
    stroke: rgba(29, 31, 35, 0.34);
    stroke-width: 1.4;
    rx: 6;
    transition: stroke 0.2s ease, stroke-width 0.2s ease, fill 0.2s ease;
  }}
  .stage-hdr {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 10.5px;
    font-weight: 800;
    fill: #4E535B;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    transition: fill 0.2s ease;
  }}
  .stage-hdr.active-hdr {{ fill: #FFFFFF !important; }}
  .stage-hdr-bg {{ opacity: 0; fill: #C27D0E; transition: opacity 0.22s ease; }}
  .stage-hdr-bg.active {{ opacity: 1; }}
  .n-title {{ font-size: 12.5px; font-weight: 800; fill: #1D1F23; }}
  .n-sub {{ font-size: 10.5px; fill: #4E535B; }}
  .n-mono {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 11px; font-weight: 800; }}
  .pipe {{
    fill: none;
    stroke: #B8B8AE;
    stroke-width: 2;
    stroke-dasharray: 5 4;
    transition: stroke 0.25s ease, stroke-width 0.25s ease;
  }}
  .pipe.lit {{ stroke: #D48806; stroke-width: 2.8; stroke-dasharray: none; }}
  .pipe.lit-red {{ stroke: #C41230; stroke-width: 2.8; stroke-dasharray: none; }}
  .story-panel {{
    margin-top: 13px;
    background: #F8F7F2;
    border: 1px solid rgba(29, 31, 35, 0.16);
    border-left: 6px solid #C27D0E;
    border-radius: 12px;
    padding: 13px 16px;
  }}
  .story-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .story-kicker {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 800;
    color: #A66A00;
    letter-spacing: 0.07em;
    text-transform: uppercase;
  }}
  .story-badge {{
    font-family: "JetBrains Mono", Consolas, monospace;
    font-size: 11px;
    font-weight: 800;
    padding: 2px 8px;
    border: 1px solid #111111;
    background: #F4F4EE;
    color: #0A0A0A;
  }}
  .story-title {{ font-size: 15.5px; font-weight: 850; color: #0A0A0A; margin: 0 0 6px 0; line-height: 1.3; }}
  .story-body {{ font-size: 13.5px; line-height: 1.58; color: #18181B; margin: 0 0 9px 0; }}
  .story-takeaway {{
    padding-top: 8px;
    border-top: 1px dashed #C9C9C2;
    font-size: 12.5px;
    font-weight: 700;
    color: #075C2E;
  }}
  .progress-bar-bg {{ height: 4px; background: #EFEFEA; margin-top: 10px; overflow: hidden; }}
  .progress-bar-fill {{ height: 100%; background: #D48806; width: 20%; transition: width 0.25s ease; }}
</style>
</head>
<body>
<div class="flow-shell">
  <div class="flow-toolbar">
    <div class="flow-btn-group">
      <button id="btn-play" class="f-btn primary" type="button">⏸ Pauza animacji</button>
      <button class="f-btn step-btn step-active" data-step="1" type="button">1. Źródła danych</button>
      <button class="f-btn step-btn" data-step="2" type="button">2. 3 Modele AI</button>
      <button class="f-btn step-btn" data-step="3" type="button">3. Matryca i Blokada</button>
      <button class="f-btn step-btn" data-step="4" type="button">4. Gemini AI</button>
      <button class="f-btn step-btn" data-step="5" type="button">5. Decyzja HITL</button>
    </div>
    <div class="flow-hint">Kliknij dowolny blok na schemacie, aby zatrzymać i zobaczyć wyjaśnienie</div>
  </div>

  <div class="svg-wrap">
    <svg id="arch-svg" viewBox="0 0 1152 400" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <marker id="arr-gray" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#8C8C82"/>
        </marker>
        <marker id="arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#D48806"/>
        </marker>
      </defs>

      <rect id="hdr-bg-1" class="stage-hdr-bg active" x="12" y="9" width="186" height="22" rx="11"/>
      <rect id="hdr-bg-2" class="stage-hdr-bg" x="230" y="9" width="200" height="22" rx="11"/>
      <rect id="hdr-bg-3" class="stage-hdr-bg" x="464" y="9" width="206" height="22" rx="11"/>
      <rect id="hdr-bg-4" class="stage-hdr-bg" x="706" y="9" width="170" height="22" rx="11"/>
      <rect id="hdr-bg-5" class="stage-hdr-bg" x="908" y="9" width="230" height="22" rx="11"/>
      <text id="hdr-1" class="stage-hdr active-hdr" x="105" y="24" text-anchor="middle">1 · ŹRÓDŁA DANYCH</text>
      <text id="hdr-2" class="stage-hdr" x="330" y="24" text-anchor="middle">2 · 3 MODELE OCENY</text>
      <text id="hdr-3" class="stage-hdr" x="567" y="24" text-anchor="middle">3 · MATRYCA + BLOKADA</text>
      <text id="hdr-4" class="stage-hdr" x="791" y="24" text-anchor="middle">4 · TŁUMACZ AI</text>
      <text id="hdr-5" class="stage-hdr" x="1023" y="24" text-anchor="middle">5 · DECYZJA HITL</text>

      <path id="p-1a-2a" class="pipe" data-from="1" data-to="2" d="M 192 92 C 214 92, 214 92, 234 92" marker-end="url(#arr-gray)"/>
      <path id="p-1b-2b" class="pipe" data-from="1" data-to="2" d="M 192 204 C 214 204, 214 204, 234 204" marker-end="url(#arr-gray)"/>
      <path id="p-1c-2c" class="pipe" data-from="1" data-to="2" d="M 192 316 C 214 316, 214 316, 234 316" marker-end="url(#arr-gray)"/>
      <path id="p-1c-2b" class="pipe" data-from="1" data-to="2" d="M 192 300 C 216 286, 216 232, 234 222" marker-end="url(#arr-gray)"/>
      <path id="p-2a-3" class="pipe" data-from="2" data-to="3" d="M 424 92 C 450 92, 444 155, 468 155" marker-end="url(#arr-gray)"/>
      <path id="p-2b-3" class="pipe" data-from="2" data-to="3" d="M 424 204 C 446 204, 446 204, 468 204" marker-end="url(#arr-gray)"/>
      <path id="p-2c-3" class="pipe" data-from="2" data-to="3" d="M 424 316 C 450 316, 444 256, 468 256" marker-end="url(#arr-gray)"/>
      <path id="p-3-4" class="pipe" data-from="3" data-to="4" d="M 664 204 C 688 204, 688 204, 710 204" marker-end="url(#arr-gray)"/>
      <path id="p-4-5" class="pipe" data-from="4" data-to="5" d="M 870 204 C 892 204, 892 204, 912 204" marker-end="url(#arr-gray)"/>

      <g id="packets-layer"></g>

      <g id="stage-1" class="stage-group active" data-stage="1">
        <rect class="node-box" x="18" y="46" width="174" height="92"/>
        <rect x="18" y="46" width="5" height="92" fill="#111111"/>
        <text class="n-title" x="32" y="69">Giełdy i Portfel</text>
        <text class="n-sub" x="32" y="87">Binance / CoinGecko OHLC</text>
        <text class="n-sub" x="32" y="103">Portfel (tryb Read-Only)</text>
        <text class="n-mono" x="32" y="125" fill="#0A0A0A">{html_lib.escape(sym)}: {html_lib.escape(price_str)}</text>

        <rect class="node-box" x="18" y="158" width="174" height="92"/>
        <rect x="18" y="158" width="5" height="92" fill="#0E7490"/>
        <text class="n-title" x="32" y="181">Newsy i Social</text>
        <text class="n-sub" x="32" y="199">CoinDesk, Reuters, CNBC</text>
        <text class="n-sub" x="32" y="215">Bluesky, Reddit, X</text>
        <text class="n-mono" x="32" y="237" fill="#0E7490">Przeanalizowano: {news_count}</text>

        <rect class="node-box" x="18" y="270" width="174" height="92"/>
        <rect x="18" y="270" width="5" height="92" fill="#D48806"/>
        <text class="n-title" x="32" y="293">Makro i Emocje</text>
        <text class="n-sub" x="32" y="311">Geopolityka (Indeks GPR)</text>
        <text class="n-sub" x="32" y="327">Strach i Chciwość (0–100)</text>
        <text class="n-mono" x="32" y="349" fill="{gpr_col}">GPR {gpr_val:.0f} · F&amp;G {fg_val:.0f}</text>
      </g>

      <g id="stage-2" class="stage-group" data-stage="2">
        <rect class="node-box" x="236" y="46" width="188" height="92"/>
        <rect x="236" y="46" width="188" height="4" fill="#111111"/>
        <text class="n-title" x="248" y="70">Model Matematyczny</text>
        <text class="n-sub" x="248" y="88">Trend SMA, RSI ({html_lib.escape(rsi_str)}), MACD</text>
        <text class="n-sub" x="248" y="104">Dzienne ryzyko VaR: {var95:.2f}%</text>
        <rect x="248" y="113" width="164" height="19" fill="#F4F4EE" stroke="#C9C9C2" stroke-width="1"/>
        <text class="n-mono" x="255" y="126" fill="{tech_col}">Ocena wykresu: {tech_score:+.2f}</text>

        <rect class="node-box" x="236" y="158" width="188" height="92"/>
        <rect x="236" y="158" width="188" height="4" fill="#0E7490"/>
        <text class="n-title" x="248" y="182">Silnik NLP (Tekst)</text>
        <text class="n-sub" x="248" y="200">{html_lib.escape(nlp_engine_human[:29])}</text>
        <text class="n-sub" x="248" y="216">Czyta ton newsów + korekta GPR</text>
        <rect x="248" y="225" width="164" height="19" fill="#F4F4EE" stroke="#C9C9C2" stroke-width="1"/>
        <text class="n-mono" x="255" y="238" fill="{nlp_col}">Ocena newsów: {nlp_score:+.2f}</text>

        <rect class="node-box" x="236" y="270" width="188" height="92"/>
        <rect x="236" y="270" width="188" height="4" fill="#D48806"/>
        <text class="n-title" x="248" y="294">Strażnik Makro</text>
        <text class="n-sub" x="248" y="312">Skok GPR: {gpr_ratio:.2f}× średniej 30D</text>
        <text class="n-sub" x="248" y="328">Korekta emocji F&amp;G: {fg_score:+.2f}</text>
        <rect x="248" y="337" width="164" height="19" fill="#F4F4EE" stroke="#C9C9C2" stroke-width="1"/>
        <text class="n-mono" x="255" y="350" fill="{gpr_col}">{'SZOK GEOPOLITYCZNY' if gpr_elev else 'OTOCZENIE SPOKOJNE'}</text>
      </g>

      <g id="stage-3" class="stage-group" data-stage="3">
        <rect class="node-box" x="470" y="76" width="194" height="256"/>
        <rect x="470" y="76" width="194" height="6" fill="#D48806"/>
        <text class="n-title" x="484" y="103">Matryca Decyzyjna</text>
        <text class="n-sub" x="484" y="120">Łączy 3 modele według wag:</text>

        <text class="n-sub" x="484" y="143">Matematyka ({w_tech}%)</text>
        <rect x="484" y="148" width="162" height="7" fill="#EFEFEA"/>
        <rect x="484" y="148" width="{bar_tech_w}" height="7" fill="#111111"/>

        <text class="n-sub" x="484" y="172">Newsy NLP+GPR ({w_sent}%)</text>
        <rect x="484" y="177" width="162" height="7" fill="#EFEFEA"/>
        <rect x="484" y="177" width="{bar_sent_w}" height="7" fill="#0E7490"/>

        <text class="n-sub" x="484" y="201">Emocje F&amp;G ({w_fg}%)</text>
        <rect x="484" y="206" width="162" height="7" fill="#EFEFEA"/>
        <rect x="484" y="206" width="{bar_fg_w}" height="7" fill="#D48806"/>

        <rect x="484" y="226" width="166" height="36" fill="#F8F8F5" stroke="#111111" stroke-width="1"/>
        <text class="n-sub" x="492" y="240">Wynik łączny (-1 do +1):</text>
        <text class="n-mono" x="492" y="256" fill="{comb_col}">SCORE = {combined:+.2f}</text>

        <rect x="484" y="274" width="166" height="44" fill="{gate_bg}" stroke="{gate_fg}" stroke-width="1.4"/>
        <rect x="484" y="274" width="4" height="44" fill="{gate_fg}"/>
        <text class="n-mono" x="496" y="293" fill="{gate_fg}">{gate_txt}</text>
        <text class="n-sub" x="496" y="309">{'Nadpisano sygnał techniczny' if override else 'Brak szoku blokującego'}</text>
      </g>

      <g id="stage-4" class="stage-group" data-stage="4">
        <rect class="node-box" x="712" y="114" width="158" height="180"/>
        <rect x="712" y="114" width="158" height="6" fill="#111111"/>
        <rect x="712" y="114" width="44" height="6" fill="#D48806"/>
        <text class="n-title" x="724" y="142">Gemini AI</text>
        <text class="n-sub" x="724" y="159">Tłumacz na prosty język</text>
        <line x1="724" y1="168" x2="858" y2="168" stroke="#DCDCD4" stroke-width="1"/>
        <text class="n-sub" x="724" y="187">• 4 krótkie punkty PL</text>
        <text class="n-sub" x="724" y="204">• Plan działania HITL</text>
        <text class="n-sub" x="724" y="221">• Co zmieni decyzję?</text>
        <text class="n-sub" x="724" y="238">• Kontekst Twojego PnL</text>
        <rect x="724" y="252" width="134" height="28" fill="#F4F4EE" stroke="#C9C9C2" stroke-width="1"/>
        <text class="n-mono" x="791" y="270" text-anchor="middle" fill="#A66A00">{html_lib.escape(_rationale_short_badge(rationale_engine))}</text>
      </g>

      <g id="stage-5" class="stage-group" data-stage="5">
        <rect class="node-box" x="914" y="84" width="218" height="240"/>
        <rect x="914" y="84" width="218" height="6" fill="{action_color}"/>
        <text class="n-title" x="928" y="112">Rekomendacja ({html_lib.escape(sym)})</text>
        <text class="n-sub" x="928" y="129">{html_lib.escape(name[:26])}</text>

        <rect x="928" y="141" width="190" height="44" fill="{action_color}"/>
        <text x="1023" y="169" text-anchor="middle" fill="#FFFFFF" style="font-family:JetBrains Mono,Consolas,monospace;font-size:15px;font-weight:900;letter-spacing:0.05em;">{html_lib.escape(action)}</text>

        <text class="n-mono" x="928" y="207" fill="#0A0A0A">Pewność: {confidence_pct}%</text>
        <rect x="928" y="215" width="190" height="8" fill="#EFEFEA" stroke="#C9C9C2" stroke-width="1"/>
        <rect x="928" y="215" width="{max(12, int(round(1.9 * confidence_pct)))}" height="8" fill="{action_color}"/>

        <rect x="928" y="239" width="190" height="70" fill="#111111" class="readonly-dark-box"/>
        <rect x="928" y="239" width="5" height="70" fill="#D48806"/>
        <text x="943" y="259" fill="#D48806" style="font-family:JetBrains Mono,Consolas,monospace;font-size:10px;font-weight:800;letter-spacing:0.06em;">HUMAN-IN-THE-LOOP</text>
        <text x="943" y="279" fill="#FFFFFF" style="font-size:11px;font-weight:700;">AI doradza — Ty decydujesz</text>
        <text x="943" y="297" fill="#D4D4CC" style="font-size:10px;">Zatwierdź · Odrzuć · Odłóż</text>
      </g>
    </svg>
  </div>

  <div class="story-panel">
    <div class="story-top">
      <span id="story-kicker" class="story-kicker"></span>
      <span class="story-badge">{html_lib.escape(sym)} · {html_lib.escape(action)} · Pewność {confidence_pct}%</span>
    </div>
    <h3 id="story-title" class="story-title"></h3>
    <p id="story-body" class="story-body"></p>
    <div id="story-takeaway" class="story-takeaway"></div>
    <div class="progress-bar-bg"><div id="progress-fill" class="progress-bar-fill"></div></div>
  </div>
</div>

<script>
(function() {{
  const stories = {stories_json};
  const overrideActive = {'true' if override else 'false'};
  let currentStep = 1;
  let playing = true;
  let lastStepSwitch = performance.now();
  const STEP_DURATION_MS = 4600;

  const btnPlay = document.getElementById('btn-play');
  const stepButtons = Array.from(document.querySelectorAll('.step-btn'));
  const stageGroups = [1, 2, 3, 4, 5].map(n => document.getElementById('stage-' + n));
  const stageHdrs = [1, 2, 3, 4, 5].map(n => document.getElementById('hdr-' + n));
  const pipes = Array.from(document.querySelectorAll('.pipe'));
  const packetsLayer = document.getElementById('packets-layer');

  const packetSpecs = pipes.map((pathEl, idx) => {{
    const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
    c.setAttribute('r', '4.6');
    c.setAttribute('fill', '#D48806');
    c.setAttribute('stroke', '#111111');
    c.setAttribute('stroke-width', '1.2');
    c.style.opacity = '0';
    packetsLayer.appendChild(c);
    return {{
      el: c,
      path: pathEl,
      from: Number(pathEl.dataset.from),
      to: Number(pathEl.dataset.to),
      len: pathEl.getTotalLength(),
      phase: (idx * 0.27) % 1.0
    }};
  }});

  function applyStep(stepNum) {{
    currentStep = stepNum;
    lastStepSwitch = performance.now();

    stepButtons.forEach(b => b.classList.toggle('step-active', Number(b.dataset.step) === stepNum));
    stageGroups.forEach((g, idx) => {{
      const s = idx + 1;
      g.classList.toggle('active', s === stepNum);
      g.classList.toggle('past', s < stepNum);
      g.classList.toggle('dim', s > stepNum);
    }});
    stageHdrs.forEach((h, idx) => h.classList.toggle('active-hdr', (idx + 1) === stepNum));
    [1, 2, 3, 4, 5].forEach(n => {{
      const bg = document.getElementById('hdr-bg-' + n);
      if (bg) bg.classList.toggle('active', n === stepNum);
    }});
    pipes.forEach(p => {{
      const f = Number(p.dataset.from);
      const t = Number(p.dataset.to);
      const isLit = (t <= stepNum) || (f === stepNum && stepNum < 5);
      p.classList.remove('lit', 'lit-red');
      if (isLit) {{
        p.classList.add(overrideActive && f === 3 ? 'lit-red' : 'lit');
        p.setAttribute('marker-end', 'url(#arr-gold)');
      }} else {{
        p.setAttribute('marker-end', 'url(#arr-gray)');
      }}
    }});

    const st = stories[stepNum - 1] || stories[0];
    document.getElementById('story-kicker').textContent = st.kicker;
    document.getElementById('story-title').textContent = st.title;
    document.getElementById('story-body').textContent = st.body;
    document.getElementById('story-takeaway').textContent = st.takeaway;
    document.getElementById('progress-fill').style.width = (stepNum * 20) + '%';
    syncFrameHeight();
  }}

  function syncFrameHeight() {{
    try {{
      if (window.frameElement) {{
        const h = Math.max(700, Math.ceil(document.documentElement.scrollHeight + 14));
        window.frameElement.style.height = h + 'px';
      }}
    }} catch (e) {{}}
  }}
  window.addEventListener('resize', syncFrameHeight);

  btnPlay.addEventListener('click', () => {{
    playing = !playing;
    btnPlay.textContent = playing ? '⏸ Pauza animacji' : '▶ Wznów animację';
    if (playing) lastStepSwitch = performance.now();
  }});

  stepButtons.forEach(b => b.addEventListener('click', () => {{
    playing = false;
    btnPlay.textContent = '▶ Wznów animację';
    applyStep(Number(b.dataset.step));
  }}));

  stageGroups.forEach((g, idx) => g.addEventListener('click', () => {{
    playing = false;
    btnPlay.textContent = '▶ Wznów animację';
    applyStep(idx + 1);
  }}));

  function tick(now) {{
    if (playing && (now - lastStepSwitch) >= STEP_DURATION_MS) {{
      applyStep(currentStep >= 5 ? 1 : currentStep + 1);
    }}
    const speed = 0.00055;
    packetSpecs.forEach(pk => {{
      const activeFlow = (pk.to === currentStep) || (pk.from === currentStep && currentStep < 5);
      if (activeFlow) {{
        const prog = ((now * speed) + pk.phase) % 1.0;
        const pt = pk.path.getPointAtLength(prog * pk.len);
        pk.el.setAttribute('cx', pt.x.toFixed(1));
        pk.el.setAttribute('cy', pt.y.toFixed(1));
        pk.el.setAttribute('fill', (overrideActive && pk.from === 3) ? '#C41230' : '#D48806');
        pk.el.style.opacity = '1';
      }} else {{
        pk.el.style.opacity = '0';
      }}
    }});
    requestAnimationFrame(tick);
  }}

  applyStep(1);
  requestAnimationFrame(tick);
}})();
</script>
</body>
</html>"""
    return _apply_dark_mode_to_flow_html(html_doc) if dark_mode else html_doc


def render_architecture_flow_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    """Zakładka edukacyjno-wizualizacyjna: wybór między obrazkowym Modelem Ogólnym a podglądem na żywych danych."""
    render_html_safe('<div class="section-title">Działanie Systemu — jak modele AI podejmują decyzję?</div>')

    view_mode = st.radio(
        "Tryb wizualizacji",
        options=[
            "Model ogólny",
            "Analiza na żywych danych",
        ],
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="arch_flow_view_mode",
    )

    if view_mode.startswith("Model ogólny"):
        components.html(build_general_pictorial_flow_html(dark_mode=False), height=780, scrolling=False)
    else:
        if cycle is None or not cycle.recommendations:
            st.info("Uruchom analizę rynku w panelu bocznym, aby zasilić podgląd bieżącymi danymi z portfela.")
            return

        catalog = db.get_asset_catalog()
        cfg: DecisionConfig = db.load_decision_config()

        rec_by_id = {r.coingecko_id: r for r in cycle.recommendations}
        port_ids = [r.coingecko_id for r in cycle.recommendations if r.scope == "PORTFOLIO"]
        mkt_ids = [r.coingecko_id for r in cycle.recommendations if r.scope != "PORTFOLIO"]
        ordered_ids = list(dict.fromkeys(port_ids + mkt_ids))

        default_idx = 0
        for i, cid in enumerate(ordered_ids):
            if rec_by_id[cid].protective_override:
                default_idx = i
                break
        else:
            for i, cid in enumerate(ordered_ids):
                if cid not in {"tether", "usd-coin"}:
                    default_idx = i
                    break

        sel_col, info_col = st.columns([1.8, 3.2])
        with sel_col:
            chosen_id = st.selectbox(
                "Wybierz kryptowalutę do prześledzenia decyzji",
                options=ordered_ids,
                index=default_idx,
                format_func=lambda cid: (
                    f"{rec_by_id[cid].symbol} — {catalog.get(cid, {}).get('name', cid.title())} "
                    f"({rec_by_id[cid].action})"
                ),
                key="arch_flow_asset_select",
            )

        rec = rec_by_id[chosen_id]
        tech = cycle.technical_signals.get(chosen_id)
        cog = cycle.cognitive_signals.get(chosen_id)
        holding = next((h for h in cycle.holdings if h.coingecko_id == chosen_id), None)
        macro = cycle.macro_snapshot

        with info_col:
            st.markdown("<div style='height:25px;'></div>", unsafe_allow_html=True)
            scope_lbl = "W Twoim portfelu" if rec.scope == "PORTFOLIO" else "Obserwowane na rynku"
            render_html_safe(
                f'<div class="crypto-inline-hdr" style="margin:0;">'
                f'{render_crypto_icon_img(rec.symbol, size=24)}'
                f'<span style="font-size:1.0rem;font-weight:900;color:var(--sw-ink);">{html_lib.escape(rec.symbol)}</span>'
                f'<span style="font-size:0.86rem;color:var(--sw-muted);font-weight:600;">{scope_lbl} · Aktywny silnik NLP: '
                f'<strong style="color:var(--sw-ink);">{html_lib.escape(_engine_human_label(cycle.nlp_engine))}</strong></span>'
                f'</div>'
            )

        w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
        fg_v = float(macro.fear_greed_value)
        if fg_v >= cfg.fear_greed_extreme_greed:
            fg_mod = -0.50
        elif fg_v <= cfg.fear_greed_extreme_fear:
            fg_mod = 0.40
        else:
            fg_mod = round((50.0 - fg_v) / 100.0, 3)

        top_hl = ""
        if cog and cog.top_headlines:
            top_hl = str(cog.top_headlines[0].get("title", ""))

        flow_data = {
            "coingecko_id": chosen_id,
            "symbol": rec.symbol,
            "name": catalog.get(chosen_id, {}).get("name", rec.symbol),
            "price_str": format_usd(rec.current_price),
            "action": rec.action,
            "confidence": rec.confidence,
            "technical_score": rec.technical_score,
            "sentiment_score": rec.sentiment_score,
            "combined_score": rec.combined_score,
            "fear_greed": fg_v,
            "fg_modifier": fg_mod,
            "gpr_value": macro.gpr_value,
            "gpr_spike_ratio": macro.gpr_spike_ratio,
            "gpr_is_elevated": macro.gpr_is_elevated,
            "protective_override": rec.protective_override,
            "rule_triggered": rec.rule_triggered,
            "rsi": tech.rsi if tech else None,
            "trend": tech.trend_direction if tech else "NEUTRAL",
            "var95": tech.var_95_daily_pct if tech else 0.0,
            "nlp_engine": (cog.nlp_engine if cog else cycle.nlp_engine) or cycle.nlp_engine,
            "news_count": cog.news_count if cog else cycle.news_count,
            "top_headline": top_hl,
            "rationale_engine": cycle.rationale_engine,
            "weight_technical": cfg.weight_technical / w_sum,
            "weight_sentiment": cfg.weight_sentiment / w_sum,
            "weight_fear_greed": cfg.weight_fear_greed / w_sum,
            "avg_buy_price": holding.avg_buy_price if holding else None,
            "unrealized_pnl_pct": holding.unrealized_pnl_pct if holding else None,
        }

        components.html(build_architecture_flow_html(flow_data, dark_mode=is_dark_theme()), height=770, scrolling=False)

    # 3 zwięzłe karty podsumowujące dla nietechnicznego odbiorcy
    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    e1, e2, e3 = st.columns(3, gap="medium")
    with e1:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);border-top:3px solid var(--sw-ink);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-muted);margin-bottom:5px;">1. Dlaczego aż 3 modele?</div>'
            '<div style="font-size:0.86rem;line-height:1.52;color:var(--sw-body);">'
            'Sam wykres reaguje dopiero wtedy, gdy cena już spadła. Same wiadomości bywają pełne szumu i paniki. '
            'Połączenie <strong>matematyki (OHLC)</strong>, <strong>czytania newsów (FinBERT / Gemini)</strong> '
            'i <strong>indeksu geopolityki (GPR)</strong> ogranicza fałszywe sygnały.'
            '</div></div>'
        )
    with e2:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);border-top:3px solid var(--sw-red);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-red);margin-bottom:5px;">2. Czym jest Blokada Ochronna?</div>'
            '<div style="font-size:0.86rem;line-height:1.52;color:var(--sw-body);">'
            'To automatyczny hamulec bezpieczeństwa. Jeśli wykres wygląda jeszcze na wzrostowy, ale nagle wybucha kryzys '
            'lub fala bardzo złych informacji, system <strong>zatrzymuje sygnał KUP</strong> i ostrzega przed stratą, '
            'zanim zareagują powolne średnie kroczące.'
            '</div></div>'
        )
    with e3:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);border-top:3px solid var(--sw-gold);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-gold-ink);margin-bottom:5px;">3. Dlaczego decyduje człowiek?</div>'
            '<div style="font-size:0.86rem;line-height:1.52;color:var(--sw-body);">'
            'Aplikacja nie ma dostępu do Twoich kluczy prywatnych ani giełdy (tryb <strong>Read-Only</strong>). '
            'AI wykonuje ciężką pracę analityczną i przedstawia przejrzyste argumenty, ale ostateczne '
            '<em>Zatwierdź / Odrzuć</em> zawsze należy do Ciebie (<strong>Human-in-the-Loop</strong>).'
            '</div></div>'
        )
