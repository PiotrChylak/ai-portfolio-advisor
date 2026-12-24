"""
Spójny system wizualny aplikacji (Design System) — motyw „Swiss Soft · Liquid Glass & Gold”:
- Ciepła, jasna baza z poprzedniej wersji (#F7F6F2 / #FFFFFF) i głęboka czarna typografia o wysokim kontraście,
- Subtelne, półprzezroczyste powierzchnie „glass” (backdrop-filter blur, miękkie zaokrąglenia i świetliste krawędzie),
- Akcent matowego złota Bitcoina (#D48806) oraz klasyczne kolory finansowe (#0A7A3E = zysk/KUP, #C41230 = strata/SPRZEDAJ, #0E7490 = analityka),
- Stale widoczny, pływający u dołu ekranu pasek nawigacyjny Liquid Glass (w spoczynku same ikony -> po najechaniu rozwijane nazwy modułów pod ikonami).
"""

from __future__ import annotations

import base64
import html
import re
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# Jedno źródło prawdy dla wszystkich 11 modułów w pływającym pasku Liquid Glass
# Kolejność od najistotniejszych (codzienny monitoring i decyzje) po konfigurację Matrycy i raportowanie
APP_SEGMENTS: list[dict[str, str]] = [
    {"key": "overview", "label": "Portfel", "short_label": "Portfel", "desc": "Wycena, ryzyko i decyzje", "icon": "account_balance_wallet"},
    {"key": "opportunities", "label": "Okazje", "short_label": "Okazje", "desc": "Skaner okazji z całego rynku", "icon": "bolt"},
    {"key": "news", "label": "Newsy i Makro", "short_label": "Newsy", "desc": "Portale, social, GPR i F&G", "icon": "public"},
    {"key": "chart", "label": "Wykres", "short_label": "Wykres", "desc": "Świece OHLC, RSI i MACD", "icon": "candlestick_chart"},
    {"key": "watchlist", "label": "Śledzone", "short_label": "Śledzone", "desc": "Własna lista obserwowanych", "icon": "visibility"},
    {"key": "backtest", "label": "Backtest", "short_label": "Backtest", "desc": "Strategie, S&P 500 i NLP", "icon": "query_stats"},
    {"key": "paper", "label": "Symulator", "short_label": "Symulator", "desc": "Zakupy testowe i reinwestycja", "icon": "science"},
    {"key": "event_study", "label": "Event Study", "short_label": "Event Study", "desc": "Test t-Studenta, OLS i założenia", "icon": "functions"},
    {"key": "how_it_works", "label": "Działanie Systemu", "short_label": "Działanie", "desc": "Animacja współpracy modeli", "icon": "hub"},
    {"key": "rules", "label": "Reguły decyzji", "short_label": "Reguły", "desc": "Wagi Matrycy, progi i Blokada Ochronna", "icon": "tune"},
    {"key": "reports", "label": "Raporty", "short_label": "Raporty", "desc": "Wysyłka e-mail i dziennik HITL", "icon": "mail"},
]
APP_SEGMENTS_BY_KEY: dict[str, dict[str, str]] = {s["key"]: s for s in APP_SEGMENTS}


def get_segment_meta(key: str) -> dict[str, str]:
    """Zwraca metadane wybranego modułu aplikacji."""
    return APP_SEGMENTS_BY_KEY.get(key, APP_SEGMENTS[0])


def get_ui_theme() -> str:
    """Zwraca aktywny motyw interfejsu (stonowany jasny Warm Stone Swiss Glass)."""
    return "light"


def is_dark_theme() -> bool:
    """Tryb ciemny tymczasowo wyłączony — aplikacja działa na stonowanej palecie Warm Stone."""
    return False


PALETTE = {
    "bg": "#F8F8F5",
    "surface": "#FFFFFF",
    "surface_alt": "#EFEFEA",
    "border": "#111111",
    "hairline": "#C9C9C2",
    "text": "#0A0A0A",
    "muted": "#3F3F46",
    "accent": "#111111",       # główny kolor UI (przyciski primary, aktywna zakładka)
    "accent_hover": "#27272A",
    "gold": "#D48806",         # matowe złoto Bitcoina/PAXG (kropki, pasek AI, linia portfela AI)
    "gold_ink": "#A66A00",     # ciemniejsze złoto do drobnych ikon i tekstu na białym tle
    "green": "#0A7A3E",        # zysk / KUP (wysoki kontrast na bieli)
    "amber": "#9A5200",        # ostrzeżenie / WSTRZYMAJ SIĘ
    "red": "#C41230",          # strata / SPRZEDAJ / BLOKADA
    "blue": "#0E7490",
}

# Spójne kolory serii na wykresach (Plotly)
CHART = {
    "ai": "#D48806",
    "btc": "#0A0A0A",
    "mpt": "#0E7490",
    "bh": "#52525B",
    "alt": "#4F46E5",
    "gold": "#0A7A3E",
    "pos": "#0A7A3E",
    "neg": "#C41230",
    "muted": "#52525B",
    "grid": "#E2E2DA",
}
CHART_SEQUENCE = ["#D48806", "#111111", "#0E7490", "#0A7A3E", "#A1A1AA", "#C41230", "#4F46E5"]

ACTION_COLORS: dict[str, str] = {
    "SILNE KUP": "#075C2E",
    "KUP": "#0A7A3E",
    "TRZYMAJ": "#3F3F46",
    "WSTRZYMAJ SIĘ": "#9A5200",
    "SPRZEDAJ": "#C41230",
}

HITL_LABELS: dict[str, str] = {
    "PENDING": "Oczekuje",
    "ACCEPTED": "Zatwierdzona",
    "REJECTED": "Odrzucona",
    "DEFERRED": "Odłożona",
}

HITL_BADGE_COLORS: dict[str, str] = {
    "PENDING": "#3F3F46",
    "ACCEPTED": "#0A7A3E",
    "REJECTED": "#C41230",
    "DEFERRED": "#9A5200",
}

# Minimalistyczne 14px ikony liniowe SVG (renderowane przez CSS mask-image, 100% odporne na DOMPurify w st.html())
SVG_ICONS: dict[str, str] = {
    "shield": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><path d="M12 3l8 3.5v5.5c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6.5L12 3z"/></svg>',
    "target": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>',
    "chart": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><path d="M4 19h16M7 16v-5M12 16V7M17 16v-8"/></svg>',
    "globe": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a13 13 0 0 1 0 18M12 3a13 13 0 0 0 0 18"/></svg>',
    "news": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><rect x="3" y="4" width="18" height="16"/><path d="M7 9h10M7 13h10M7 17h6"/></svg>',
    "ai": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><path d="M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2L12 3z"/></svg>',
    "lock": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><rect x="5" y="11" width="14" height="10"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>',
    "alert": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><path d="M12 3L2 20h20L12 3zM12 9v5M12 17h.01"/></svg>',
    "bot": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><rect x="4" y="7" width="16" height="12"/><path d="M12 3v4M9 12h.01M15 12h.01M9 16h6M2 12h2M20 12h2"/></svg>',
    "user": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="#000" stroke-width="2" stroke-linecap="square"><circle cx="12" cy="8" r="4"/><path d="M4 20c0-4 3.6-6.5 8-6.5s8 2.5 8 6.5"/></svg>',
    "dot": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#000"><rect x="8" y="8" width="8" height="8"/></svg>',
}

_BRAND_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none">'
    '<path d="M3.5 19.5H20.5" stroke="#F5F4EE" stroke-opacity="0.34" stroke-width="1.6" stroke-linecap="round"/>'
    '<path d="M4.2 15.6L9.4 10.6L13.3 14L19.6 7" stroke="#F5F4EE" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M15 7H19.6V11.6" stroke="#F2B53D" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="9.4" cy="10.6" r="2.2" fill="#F2B53D"/>'
    '</svg>'
)


def _svg_data_uri(svg_markup: str) -> str:
    b64 = base64.b64encode(svg_markup.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _build_svg_icon_css() -> str:
    rules = [
        f'.tb-brand-ico {{ background-image: url("{_svg_data_uri(_BRAND_LOGO_SVG)}"); }}'
    ]
    for ico_name, ico_svg in SVG_ICONS.items():
        uri = _svg_data_uri(ico_svg)
        rules.append(
            f'.sw-ico-{ico_name} {{ -webkit-mask-image: url("{uri}"); mask-image: url("{uri}"); }}'
        )
    return "\n        ".join(rules)


_SVG_ICON_CSS = _build_svg_icon_css()


def svg_icon(name: str, color: str = "currentColor") -> str:
    """Zwraca minimalistyczną ikonę wektorową opartą na CSS mask-image (bezpieczną dla st.html())."""
    safe_name = name if name in SVG_ICONS else "dot"
    return f'<span class="sw-ico-wrap" style="color:{color};"><span class="sw-ico sw-ico-{safe_name}" aria-hidden="true"></span></span>'

RULE_LABELS_PL: dict[str, str] = {
    "STRONG_CONFIRMATION": "Silne Potwierdzenie (Technika + NLP)",
    "PROTECTIVE_OVERRIDE": "Blokada Behawioralna / Ochronna",
    "BEARISH_CONSENSUS": "Konsensus Spadkowy",
    "SAFE_HAVEN_ROTATION": "Rotacja do Bezpiecznej Przystani",
    "SAFE_HAVEN_BUFFER": "Bufor Kapitałowy",
    "EXTREME_GREED_CAUTION": "Ostrzeżenie: Ekstremalna Chciwość",
    "STRONG_SIGNAL": "Silny Sygnał Wzrostowy",
    "BULLISH_SIGNAL": "Sygnał Wzrostowy",
    "NEUTRAL": "Sygnał Neutralny",
}

MACD_LABELS_PL: dict[str, str] = {
    "BULLISH_CROSS": "Przecięcie wzrostowe",
    "BEARISH_CROSS": "Przecięcie spadkowe",
    "ABOVE_ZERO": "Powyżej zera (wzrostowy)",
    "BELOW_ZERO": "Poniżej zera (spadkowy)",
    "NEUTRAL": "Neutralny",
}

RSI_LABELS_PL: dict[str, str] = {
    "OVERSOLD_REBOUND": "Odbicie z wyprzedania",
    "OVERBOUGHT_REVERSAL": "Powrót z wykupienia",
    "OVERSOLD": "Wyprzedanie (<30)",
    "OVERBOUGHT": "Wykupienie (>70)",
    "BULLISH_50": "Przebicie 50 w górę",
    "BEARISH_50": "Przebicie 50 w dół",
    "NEUTRAL": "Strefa neutralna",
}

FEAR_GREED_LABELS_PL: dict[str, str] = {
    "Extreme Fear": "Ekstremalny strach",
    "Fear": "Strach",
    "Neutral": "Neutralny",
    "Greed": "Chciwość",
    "Extreme Greed": "Ekstremalna chciwość",
}

# Centralny słownik ustrukturyzowanych objaśnień wszystkich miar i wskaźników
# (pole "short" służy natywnym tooltipom, a "tag" / "summary" / "ranges" / "tip" budują czytelne karty słowniczka)
INDICATOR_HELP: dict[str, dict[str, object]] = {
    "portfolio_value": {
        "tag": "NAV / CASH",
        "title": "Wartość portfela i wolny kapitał",
        "summary": "Łączna wycena posiadanych aktywów w USD wraz z udziałem płynnego bufora (stablecoiny USDT/USDC).",
        "ranges": [
            ("good", "15–30% gotówki", "Zdrowy bufor na korekty i okazje"),
            ("warn", "< 10% gotówki", "Niska poduszka ochronna przy spadkach"),
        ],
        "tip": "Wolny kapitał pozwala reagować na sygnały KUP bez konieczności sprzedawania pozycji ze stratą.",
        "short": "Łączna wycena posiadanych aktywów w USD. Wolny kapitał (stablecoiny jak USDT/USDC) to bezpieczny bufor gotówkowy na okazje lub ochronę podczas spadków.",
    },
    "var_95": {
        "tag": "VaR 95%",
        "title": "Dzienny VaR 95% (Value at Risk)",
        "summary": "Maksymalna szacowana strata portfela w ciągu 1 dnia z 95% pewnością w normalnych warunkach rynkowych.",
        "ranges": [
            ("good", "< 3.0%", "Niskie dzienne ryzyko"),
            ("warn", "3.0% – 5.0%", "Umiarkowana zmienność"),
            ("bad", "> 5.0%", "Wysokie ryzyko obsunięcia"),
        ],
        "tip": "Przykład: VaR 4% oznacza, że statystycznie w 19 na 20 dni strata nie powinna przekroczyć 4%.",
        "short": "Maksymalna szacowana strata portfela w ciągu 1 dnia z 95% pewnością w normalnych warunkach. Przykład: 4% oznacza, że w 19 na 20 dni strata nie powinna przekroczyć 4% (im niższy, tym bezpieczniej).",
    },
    "var_99": {
        "tag": "VaR 99%",
        "title": "Dzienny VaR 99%",
        "summary": "Bardziej restrykcyjny wariant Value at Risk — próg dziennej straty nieprzekraczany w 99 na 100 sesji.",
        "ranges": [
            ("neutral", "99 / 100 dni", "Ukazuje głębsze wahania niż VaR 95%"),
            ("bad", "Wysoki skok", "Ostrzega przed grubymi ogonami rozkładu"),
        ],
        "tip": "Stosowany do oceny odporności portfela w scenariuszach podwyższonego stresu rynkowego.",
        "short": "Bardziej restrykcyjna miara Value at Risk — szacowana maksymalna strata dzienna, która w normalnych warunkach nie powinna zostać przekroczona w 99 na 100 dni.",
    },
    "cvar_95": {
        "tag": "CVaR 95%",
        "title": "CVaR 95% (Expected Shortfall)",
        "summary": "Średnia strata w najgorszych 5% dni rynkowych — mierzy tzw. ryzyko ogonowe (tail risk).",
        "ranges": [
            ("good", "< 4.0%", "Dobra ochrona przed krachami"),
            ("warn", "4.0% – 7.0%", "Typowe dla portfela krypto"),
            ("bad", "> 7.0%", "Głęboka wrażliwość na załamania"),
        ],
        "tip": "Lepiej niż sam VaR pokazuje, ile faktycznie można stracić w dniu nagłego krachu.",
        "short": "Średnia strata w najgorszych 5% dni rynkowych (tzw. ryzyko ogonowe). Pokazuje, ile portfel może stracić w ekstremalnych załamaniach.",
    },
    "hhi": {
        "tag": "HHI",
        "title": "Koncentracja HHI (Herfindahla-Hirschmana)",
        "summary": "Mierzy stopień skupienia kapitału w pojedynczych aktywach w skali od 0 (rozproszenie) do 1 (jedno aktywo).",
        "ranges": [
            ("good", "< 0.25", "Dobra dywersyfikacja"),
            ("warn", "0.25 – 0.45", "Umiarkowana koncentracja"),
            ("bad", "> 0.45", "Zbyt duże skupienie w 1–2 aktywach"),
        ],
        "tip": "Obliczany jako suma kwadratów wag portfela — spada wraz z równoważeniem udziałów.",
        "short": "Mierzy stopień dywersyfikacji portfela w skali 0–1. Poniżej 0.25 = dobra dywersyfikacja; 0.25–0.45 = umiarkowana; powyżej 0.45 = portfel jest zbyt mocno skupiony w jednym aktywie.",
    },
    "correlation": {
        "tag": "MPT ρ",
        "title": "Macierz korelacji (MPT Markowitza)",
        "summary": "Pokazuje w skali od -1 do +1, na ile podobnie poruszają się ceny poszczególnych par aktywów.",
        "ranges": [
            ("good", "≤ 0.30", "Silna dywersyfikacja i ochrona"),
            ("warn", "0.30 – 0.70", "Umiarkowana współzależność"),
            ("bad", "> 0.75", "Słaba dywersyfikacja — spadają naraz"),
        ],
        "tip": "Dodanie stablecoinów (USDT) lub złota (PAXG) obniża średnią korelację całego portfela.",
        "short": "Pokazuje od -1 do +1, jak podobnie poruszają się ceny aktywów. Wartości bliskie +1 oznaczają słabszą dywersyfikację (wszystko spada naraz); bliżej 0 lub poniżej 0 = lepsza ochrona.",
    },
    "fear_greed": {
        "tag": "F&G 0–100",
        "title": "Crypto Fear & Greed Index",
        "summary": "Barometr zbiorowych emocji inwestorów na rynku kryptowalut w skali od 0 (panika) do 100 (euforia).",
        "ranges": [
            ("good", "0 – 25", "Ekstremalny strach (możliwe wyprzedanie)"),
            ("neutral", "45 – 55", "Równowaga nastrojów"),
            ("bad", "75 – 100", "Ekstremalna chciwość (ryzyko korekty)"),
        ],
        "tip": "W matrycy decyzyjnej skrajna chciwość (>75) uruchamia ostrzeżenie przed przegrzaniem rynku.",
        "short": "Barometr emocji inwestorów. 0–25: ekstremalny strach (możliwe wyprzedanie/okazja), 45–55: równowaga, 75–100: ekstremalna chciwość (ryzyko przegrzania i korekty).",
    },
    "gpr": {
        "tag": "GPR",
        "title": "Indeks Ryzyka Geopolitycznego (GPR)",
        "summary": "Wskaźnik Caldary i Iacoviello mierzący globalne napięcia polityczne, wojny handlowe i konflikty (baza ≈ 100 pkt).",
        "ranges": [
            ("good", "< 1.10× MA30", "Spokojne otoczenie makro"),
            ("warn", "1.10 – 1.25× MA30", "Podwyższone napięcie"),
            ("bad", "> 1.25× MA30", "Szok GPR — aktywacja wzmocnionej ochrony"),
        ],
        "tip": "Powyżej progu 1.25× średniej 30-dniowej Agent wzmacnia wagę negatywnych newsów i może włączyć Blokadę Ochronną.",
        "short": "Wskaźnik Caldary i Iacoviello mierzący napięcia polityczne, wojny handlowe i konflikty (baza ok. 100 pkt). Gdy przekracza 1.25x średniej 30-dniowej, Agent wzmacnia wagę negatywnych newsów i może włączyć Blokadę Ochronną.",
    },
    "technical_score": {
        "tag": "TECH -1..+1",
        "title": "Wynik analizy technicznej",
        "summary": "Złożony sygnał łączący średnie kroczące SMA/EMA (40%), oscylator RSI (30%) oraz MACD (30%).",
        "ranges": [
            ("good", "> +0.20", "Przewaga trendu wzrostowego"),
            ("neutral", "-0.20 .. +0.20", "Brak wyraźnego kierunku"),
            ("bad", "< -0.20", "Przewaga trendu spadkowego"),
        ],
        "tip": "Generowany wyłącznie z historycznych cen OHLC (bez dostępu do przyszłych sesji).",
        "short": "Złożony sygnał z SMA/EMA (40%), RSI (30%) i MACD (30%). Wartości dodatnie (> +0.20) oznaczają przewagę trendu wzrostowego, ujemne (< -0.20) spadkowego, a okolice 0 brak wyraźnego kierunku.",
    },
    "sentiment_nlp": {
        "tag": "NLP -1..+1",
        "title": "Sentyment NLP skorygowany o GPR",
        "summary": "Średni ważony wydźwięk artykułów z portali informacyjnych oraz wpisów z mediów społecznościowych.",
        "ranges": [
            ("good", "> +0.15", "Nastrój pozytywny (byczy)"),
            ("neutral", "-0.15 .. +0.15", "Nastrój neutralny"),
            ("bad", "< -0.15", "Nastrój negatywny (ostrzegawczy)"),
        ],
        "tip": "Przy skoku indeksu GPR waga wiadomości negatywnych jest automatycznie wzmacniana.",
        "short": "Średni ważony wydźwięk wiadomości z portali i mediów społecznościowych. Powyżej +0.15 = nastrój pozytywny (byczy), poniżej -0.15 = negatywny (niedźwiedzi). Przy wysokim GPR negatywne sygnały są wzmacniane.",
    },
    "combined_score": {
        "tag": "SCORE -1..+1",
        "title": "Wynik łączny matrycy decyzyjnej",
        "summary": "Ważona suma analizy technicznej, sentymentu NLP/GPR oraz korekty behawioralnej Fear & Greed.",
        "ranges": [
            ("good", "Wysoki (+)", "KUP / SILNE KUP"),
            ("neutral", "Bliski 0", "TRZYMAJ"),
            ("bad", "Niski (-)", "SPRZEDAJ lub WSTRZYMAJ SIĘ"),
        ],
        "tip": "Wagi i progi sygnałów możesz samodzielnie stroić w osobnym module Reguły decyzji.",
        "short": "Ważona suma analizy technicznej, sentymentu NLP/GPR oraz korekty Fear & Greed. Przekłada się bezpośrednio na akcję KUP / TRZYMAJ / WSTRZYMAJ SIĘ / SPRZEDAJ.",
    },
    "confidence": {
        "tag": "PEWNOŚĆ %",
        "title": "Pewność sygnału (%)",
        "summary": "Mierzy zgodność między analizą techniczną a sentymentem wiadomości oraz liczbę przeanalizowanych źródeł.",
        "ranges": [
            ("good", "≥ 70%", "Mocne potwierdzenie wieloźródłowe"),
            ("warn", "45% – 69%", "Umiarkowana spójność sygnałów"),
            ("neutral", "< 45%", "Słaby lub sprzeczny sygnał"),
        ],
        "tip": "Wyższa pewność oznacza, że wykres i napływające informacje wskazują ten sam kierunek.",
        "short": "Określa spójność analizy technicznej z sentymentem wiadomości oraz liczbę przeanalizowanych źródeł. Wyższa wartość oznacza mocniejsze potwierdzenie sygnału z wielu stron.",
    },
    "rsi": {
        "tag": "RSI 14",
        "title": "Oscylator RSI (14 dni, skala 0–100)",
        "summary": "Mierzy impet i tempo ostatnich wzrostów względem spadków w 14-dniowym oknie czasowym.",
        "ranges": [
            ("good", "< 30", "Wyprzedanie (szansa na odbicie)"),
            ("neutral", "30 – 70", "Strefa równowagi (środek: 50)"),
            ("bad", "> 70", "Wykupienie (ryzyko korekty)"),
        ],
        "tip": "Skrajne wartości RSI pomagają unikać kupowania na szczycie euforii i panicznej sprzedaży w dołku.",
        "short": "Mierzy tempo ostatnich wzrostów i spadków. Powyżej 70 = rynek wykupiony (ryzyko korekty); poniżej 30 = rynek wyprzedany (szansa na odbicie); okolice 50 = równowaga.",
    },
    "macd": {
        "tag": "MACD",
        "title": "Wskaźnik MACD (12, 26, 9)",
        "summary": "Porównuje krótką (12D) i długą (26D) średnią wykładniczą wraz z 9-dniową linią sygnałową.",
        "ranges": [
            ("good", "Przecięcie w górę / > 0", "Sygnał popytu i impetu wzrostowego"),
            ("bad", "Przecięcie w dół / < 0", "Ostrzeżenie przed słabnięciem trendu"),
        ],
        "tip": "Zielone słupki histogramu potwierdzają rosnący impet wzrostowy, czerwone — przewagę podaży.",
        "short": "Porównuje krótką i długą średnią wykładniczą. Przecięcie linii sygnałowej od dołu lub wartość powyżej 0 to sygnał popytu; przecięcie od góry lub wartość poniżej 0 ostrzega przed spadkiem.",
    },
    "sma_ema": {
        "tag": "SMA / EMA",
        "title": "Średnie kroczące SMA 20/50 i EMA 20",
        "summary": "Wygładzają dzienny szum cenowy i wyznaczają dominujący kierunek trendu średnioterminowego.",
        "ranges": [
            ("good", "SMA 20 > SMA 50", "Trend wzrostowy (przewaga kupujących)"),
            ("bad", "SMA 20 < SMA 50", "Trend spadkowy (przewaga sprzedających)"),
        ],
        "tip": "EMA 20 reaguje szybciej na najnowsze zmiany cen niż prosta średnia SMA 20.",
        "short": "Wygładzają szum cenowy i wskazują kierunek trendu. Gdy krótka średnia (20D) jest nad długą (50D), panuje trend wzrostowy; przecięcie w górę to tzw. Złoty Krzyż, w dół – Krzyż Śmierci.",
    },
    "volatility": {
        "tag": "VOL %",
        "title": "Zmienność roczna (%)",
        "summary": "Zannualizowane odchylenie standardowe dziennych stóp zwrotu — określa skalę wahań ceny w roku.",
        "ranges": [
            ("good", "15% – 35%", "Niska / typowa dla rynków tradycyjnych"),
            ("warn", "40% – 85%", "Typowa dla dużych kryptowalut"),
            ("bad", "> 90%", "Ekstremalne wahania kursu"),
        ],
        "tip": "Wyższa zmienność zwiększa potencjał zysku, ale proporcjonalnie podnosi ryzyko obsunięcia kapitału.",
        "short": "Miara wahań ceny w skali roku. Dla kryptowalut typowo wynosi 40–90% (dla akcji ok. 15–25%). Im wyższa zmienność, tym większe możliwe zyski i straty.",
    },
    "ar_1d": {
        "tag": "AR +1D",
        "title": "AR +1D (Abnormal Return — ponadprzeciętny zwrot)",
        "summary": "Różnica między reakcją kursu dzień po publikacji wiadomości a typowym dziennym zwrotem aktywa.",
        "ranges": [
            ("good", "> +2.0%", "Silna pozytywna reakcja na zdarzenie"),
            ("neutral", "-2% .. +2%", "Ruch w granicach zwykłego szumu"),
            ("bad", "< -2.0%", "Silna negatywna reakcja na szok"),
        ],
        "tip": "Podstawowa miara w metodyce Event Study pozwalająca oddzielić wpływ newsa od tła rynkowego.",
        "short": "Różnica między reakcją kursu dzień po publikacji wiadomości a typowym dziennym ruchem aktywa. Duża wartość (np. poniżej -2% lub powyżej +2%) potwierdza silny wpływ zdarzenia na cenę.",
    },
    "car_3d": {
        "tag": "CAR +3D",
        "title": "CAR +3D (Skumulowany ponadprzeciętny zwrot)",
        "summary": "Suma ponadprzeciętnych zwrotów (AR) w oknie 3 dni od publikacji istotnej wiadomości lub zdarzenia.",
        "ranges": [
            ("good", "Trwały (+)", "Rynek potwierdził impuls w 3-dniowym oknie"),
            ("bad", "Trwały (-)", "Pogłębiająca się wyprzedaż po negatywnym newsie"),
        ],
        "tip": "Odróżnia trwałą zmianę wyceny od chwilowego, jednodniowego szumu informacyjnego.",
        "short": "Łączna ponadprzeciętna reakcja ceny w oknie 3 dni od publikacji wiadomości. Pozwala ocenić, czy reakcja rynku była trwała, czy tylko chwilowym szumem.",
    },
    "sharpe": {
        "tag": "SHARPE",
        "title": "Wskaźnik Sharpe'a",
        "summary": "Relacja nadwyżkowego zysku strategii (ponad stopę wolną od ryzyka Rf) do jej całkowitej zmienności.",
        "ranges": [
            ("bad", "< 0.0", "Gorszy wynik niż bezpieczna stopa Rf"),
            ("warn", "0.0 – 1.0", "Przeciętna relacja zysku do ryzyka"),
            ("good", "> 1.0 (> 2.0 wybitny)", "Efektywne wynagradzanie ryzyka"),
        ],
        "tip": "Pozwala sprawiedliwie porównać strategię defensywną i agresywną na jednej skali.",
        "short": "Relacja zysku (ponad stopę wolną od ryzyka Rf) do całkowitej zmienności strategii. Powyżej 1.0 = dobry wynik, powyżej 2.0 = bardzo dobry, poniżej 0 = strategia zarobiła mniej niż bezpieczna lokata.",
    },
    "sortino": {
        "tag": "SORTINO",
        "title": "Wskaźnik Sortino",
        "summary": "Ulepszony odpowiednik Sharpe'a, który karze strategię wyłącznie za zmienność spadkową (poniżej MAR).",
        "ranges": [
            ("bad", "< 0.0", "Zysk nie rekompensuje ryzyka spadków"),
            ("warn", "0.0 – 1.0", "Umiarkowana jakość ochrony"),
            ("good", "> 1.0", "Silna ochrona przed zmiennością w dół"),
        ],
        "tip": "W krypto szczególnie cenny, bo nie „karze” portfela za gwałtowne wzrosty ceny w górę.",
        "short": "Podobny do Sharpe'a, ale karze strategię wyłącznie za zmienność spadkową (poniżej progu MAR), nie karząc za gwałtowne wzrosty. Im wyższy, tym lepsza ochrona kapitału przed stratami.",
    },
    "max_drawdown": {
        "tag": "MAX DD",
        "title": "Max Drawdown (Maksymalne obsunięcie)",
        "summary": "Największy procentowy spadek wartości portfela od lokalnego szczytu do kolejnego dołka w badanym okresie.",
        "ranges": [
            ("good", "Bliżej 0%", "Płytkie obsunięcia, łatwiejsze do udźwignięcia"),
            ("bad", "Głęboki (-)", "Duży stres psychiczny i trudniejsze odrabianie strat"),
        ],
        "tip": "Po spadku o -50% potrzeba aż +100% wzrostu, aby wrócić do punktu wyjścia.",
        "short": "Największy procentowy spadek wartości portfela od szczytu do kolejnego dołka w badanym okresie. Pokazuje, na jak głęboką stratę „na papierze” musiałby być gotowy inwestor.",
    },
    "cagr": {
        "tag": "CAGR",
        "title": "CAGR (Średnioroczna stopa zwrotu)",
        "summary": "Zannualizowane tempo wzrostu kapitału przy założeniu składania zwrotów w skali pełnego roku.",
        "ranges": [
            ("good", "> 0%", "Średnioroczny przyrost kapitału"),
            ("bad", "< 0%", "Średnioroczna utrata wartości"),
        ],
        "tip": "Umożliwia porównywanie backtestów o różnej długości (np. 90 dni vs 365 dni) w jednej skali.",
        "short": "Zannualizowane tempo wzrostu kapitału, pozwalające porównywać wyniki z różnych okresów w jednej rocznej skali.",
    },
    "gpr_blocks": {
        "tag": "BLOKADY",
        "title": "Liczba Blokad Ochronnych GPR",
        "summary": "Ile razy Hybrydowy Agent AI nadpisał sygnał techniczny i wycofał kapitał do Safe Haven w reakcji na szok.",
        "ranges": [
            ("gold", "Interwencje AI", "Każda blokada ogranicza ekspozycję przy skoku GPR/NLP"),
        ],
        "tip": "Kluczowy wyróżnik strategii Hybrydowej AI względem czystej analizy technicznej i Buy & Hold.",
        "short": "Ile razy w trakcie symulacji Hybrydowy Agent AI nadpisał sygnał techniczny i wycofał kapitał do bezpiecznej przystani z powodu szoku geopolitycznego lub negatywnych wiadomości.",
    },
    "ma_crossover": {
        "tag": "CROSS",
        "title": "Przecięcie średnich (Golden / Death Cross)",
        "summary": "Sygnał zmiany reżimu trendu powstający przy przecięciu krótkiej średniej (SMA 20) przez długą (SMA 50).",
        "ranges": [
            ("good", "Golden Cross (↑)", "SMA 20 przebija SMA 50 od dołu — sygnał hossy"),
            ("bad", "Death Cross (↓)", "SMA 20 przebija SMA 50 od góry — ostrzeżenie spadkowe"),
        ],
        "tip": "Średnie działają z opóźnieniem — dlatego Agent łączy je z szybszym modułem NLP i GPR.",
        "short": "Golden Cross (Złoty Krzyż) zachodzi, gdy krótka średnia (SMA 20) przebija długą (SMA 50) od dołu — sygnał hossy. Death Cross (przebicie od góry) ostrzega przed trendem spadkowym.",
    },
    "protective_override": {
        "tag": "OVERRIDE",
        "title": "Blokada Behawioralna / Ochronna",
        "summary": "Mechanizm nadpisania: gdy wykres wygląda dobrze, ale NLP lub skok GPR wykrywa szok, Agent blokuje zakup.",
        "ranges": [
            ("bad", "KUP → WSTRZYMAJ / SPRZEDAJ", "Automatyczne przejście w tryb obronny"),
        ],
        "tip": "Chroni portfel przed opóźnieniem wskaźników technicznych podczas nagłych kryzysów makro/geopolitycznych.",
        "short": "Kluczowy mechanizm z Rozdz. 2.4 pracy: gdy wykresy techniczne wciąż wyglądają dobrze, ale moduł NLP lub skok GPR wykrywa silny szok makro/geopolityczny, Agent nadpisuje sygnał KUP ochronnym WSTRZYMAJ SIĘ lub SPRZEDAJ.",
    },
    "strong_confirmation": {
        "tag": "SYNERGIA",
        "title": "Silne Potwierdzenie (Strong Confirmation)",
        "summary": "Pełna zgodność wszystkich filarów: trend techniczny jest wzrostowy, sentyment NLP pozytywny, a GPR spokojny.",
        "ranges": [
            ("good", "Technika (+) + NLP (+)", "Najwyższa jakość i pewność sygnału SILNE KUP"),
        ],
        "tip": "Ogranicza liczbę fałszywych wejść, wymagając potwierdzenia zarówno z ceny, jak i z informacji.",
        "short": "Sytuacja pełnej synergii: zarówno wskaźniki techniczne wskazują trend wzrostowy, jak i wydźwięk wiadomości (NLP) jest pozytywny przy spokojnym indeksie GPR.",
    },
    "hitl": {
        "tag": "HITL",
        "title": "Paradygmat Human-in-the-Loop (HITL)",
        "summary": "Architektura nadzoru człowieka: AI analizuje dane i argumentuje rekomendacje, ale nigdy sama nie zawiera transakcji.",
        "ranges": [
            ("good", "Zatwierdź", "Akceptacja rekomendacji w dzienniku"),
            ("bad", "Odrzuć", "Świadome odrzucenie sygnału"),
            ("warn", "Odłóż", "Wstrzymanie decyzji na później"),
        ],
        "tip": "System działa wyłącznie w trybie Read-Only (bez kluczy prywatnych), spełniając wymogi nadzoru AI Act.",
        "short": "Model nadzoru człowieka nad AI: Agent agreguje dane i podaje uargumentowane rekomendacje, ale nigdy sam nie zawiera transakcji — ostateczna decyzja (Zatwierdź / Odrzuć / Odłóż) zawsze należy do inwestora.",
    },
    "safe_haven": {
        "tag": "SAFE HAVEN",
        "title": "Bezpieczna przystań (Safe Haven)",
        "summary": "Aktywa defensywne o bardzo niskiej lub ujemnej korelacji z kryptowalutami chroniące kapitał w turbulencjach.",
        "ranges": [
            ("neutral", "USDT / USDC", "Płynny bufor dolarowy (brak zmienności rynkowej)"),
            ("gold", "PAXG", "Stokenizowane złoto fizyczne on-chain"),
        ],
        "tip": "Podczas Blokady Ochronnej Agent sugeruje rotację części portfela właśnie do aktywów Safe Haven.",
        "short": "Aktywa defensywne o bardzo niskiej lub ujemnej korelacji z kryptowalutami (stablecoiny USDT, USDC oraz stokenizowane złoto PAXG), służące do ochrony kapitału podczas turbulencji rynkowych.",
    },
    "bps": {
        "tag": "BPS",
        "title": "Punkty bazowe (bps) — prowizja i poślizg",
        "summary": "Jednostka kosztów transakcyjnych: 1 punkt bazowy (1 bp) = 0,01% wartości zlecenia.",
        "ranges": [
            ("neutral", "10 bps = 0.10%", "Typowa prowizja giełdowa (spot)"),
            ("warn", "5 bps = 0.05%", "Szacowany poślizg cenowy (slippage)"),
        ],
        "tip": "Uwzględnienie realnych kosztów w backtestingu zapobiega zawyżaniu wyników aktywnych strategii.",
        "short": "1 punkt bazowy (1 bp) to 0,01%. Przykładowo 10 bps prowizji = 0,10% wartości transakcji, a 5 bps poślizgu (slippage) = 0,05% różnicy między ceną sygnału a ceną realizacji.",
    },
    "oos": {
        "tag": "OOS 30%",
        "title": "Weryfikacja Out-of-Sample (OOS)",
        "summary": "Testowanie strategii na wydzielonym, najnowszym odcinku historii (ostatnie 30%), nieużywanym do doboru reguł.",
        "ranges": [
            ("good", "Spójny wynik OOS", "Strategia generalizuje bez przeuczenia"),
            ("bad", "Spadek w OOS", "Sygnał możliwego przeuczenia (overfitting)"),
        ],
        "tip": "Chroni badania empiryczne przed błędem dopasowania parametrów wyłącznie do danych historycznych.",
        "short": "Testowanie strategii na wydzielonym, najnowszym fragmencie danych (ostatnie 30%), który nie służył do dobierania parametrów. Chroni przed błędem nadmiernego dopasowania (overfitting).",
    },
    "decision_outcome": {
        "tag": "WERDYKT",
        "title": "Rozliczenie decyzji Agenta (Na plus / Na minus)",
        "summary": "Weryfikacja ex-post, czy zastosowanie się do rekomendacji Agenta przyniosło korzyść po kosztach.",
        "ranges": [
            ("good", "Na plus", "KUP zarobiło, albo SPRZEDAJ/BLOKADA uchroniło przed spadkiem"),
            ("bad", "Na minus", "KUP przyniosło stratę, albo SPRZEDAJ ominęło wzrost"),
        ],
        "tip": "Pozwala obiektywnie ocenić zarówno zysk z wejść, jak i wartość ochronną wyjść przed spadkami.",
        "short": "Dla sygnału KUP pokazuje realny zysk/stratę po zakupie. Dla SPRZEDAJ / BLOKADA OCHRONNA pokazuje wynik względny wobec trzymania: jeśli cena spadła, uniknąłeś straty (Na plus); jeśli wzrosła, to utracony potencjalny zysk (Na minus).",
    },
    "win_rate": {
        "tag": "WIN RATE",
        "title": "Trafność decyzji (Hit Rate / Win Rate)",
        "summary": "Odsetek zrealizowanych sygnałów Agenta, które po uwzględnieniu prowizji i poślizgu zakończyły się na plus.",
        "ranges": [
            ("good", "≥ 55%", "Wysoka skuteczność (szczególnie przy dobrym R/R)"),
            ("neutral", "45% – 54%", "Wynik zależy od relacji średniego zysku do straty"),
        ],
        "tip": "Strategia może być bardzo zyskowna nawet przy ~50% trafności, jeśli ucina straty szybciej niż zyski.",
        "short": "Procent decyzji Agenta, które po uwzględnieniu kosztów transakcyjnych zakończyły się wynikiem na plus. Nawet przy trafności ~50–60% strategia może być wysoce zyskowna, jeśli zyski przewyższają straty.",
    },
    "ohlc": {
        "tag": "OHLC",
        "title": "Świece OHLC (Open, High, Low, Close)",
        "summary": "Pełny zapis dziennej sesji: cena otwarcia, maksimum, minimum oraz zamknięcia (API Binance, do 365 dni).",
        "ranges": [
            ("good", "Zielona świeca", "Zamknięcie powyżej otwarcia (popyt)"),
            ("bad", "Czerwona świeca", "Zamknięcie poniżej otwarcia (podaż)"),
        ],
        "tip": "Niezbędne do precyzyjnego wyznaczania wskaźników zakresu: ATR, ADX, Williams %R i Stochastic.",
        "short": "Pełny zapis dziennej sesji: cena otwarcia, maksimum, minimum oraz zamknięcia (pobierany z darmowego API Binance). Niezbędny do precyzyjnego liczenia wskaźników ATR, ADX, Williams %R i Stochastic.",
    },
    "atr": {
        "tag": "ATR 14",
        "title": "ATR (14) — Average True Range",
        "summary": "Średni rzeczywisty zakres dziennych wahań ceny (w USD oraz % kursu) — mierzy skalę zmienności, nie kierunek.",
        "ranges": [
            ("good", "< 3.0%", "Spokojna zmienność sesyjna"),
            ("warn", "3.0% – 5.0%", "Podwyższona dynamika ruchu"),
            ("bad", "> 5.0%", "Gwałtowne wahania / wysoka nerwowość"),
        ],
        "tip": "Wysoki ATR ostrzega, że warto używać szerszych marginesów bezpieczeństwa i mniejszej pozycji.",
        "short": "Średni rzeczywisty zakres dziennych wahań ceny w USD i % kursu (Bruni, 2017). Nie wskazuje kierunku, lecz skalę zmienności — wysoki ATR ostrzega przed gwałtownymi ruchami rynku.",
    },
    "adx": {
        "tag": "ADX 14",
        "title": "ADX (14) — Average Directional Index",
        "summary": "Mierzy siłę (a nie kierunek) trendu w skali od 0 do 100 — odróżnia trend od rynku bocznego.",
        "ranges": [
            ("neutral", "< 20", "Konsolidacja / brak wyraźnego trendu"),
            ("warn", "20 – 25", "Rodzący się trend"),
            ("gold", "> 25", "Wyraźny, silny trend (wzrostowy lub spadkowy)"),
        ],
        "tip": "Przy niskim ADX (<20) sygnały ze średnich kroczących dają częstsze fałszywe wybicia.",
        "short": "Mierzy siłę (a nie kierunek) trendu w skali 0–100. Poniżej 20 = konsolidacja / rynek boczny; 20–25 = rodzący się trend; powyżej 25 = wyraźny, silny trend (wzrostowy lub spadkowy).",
    },
    "williams_r": {
        "tag": "%R 14",
        "title": "Williams %R (14, skala od -100 do 0)",
        "summary": "Oscylator impetu porównujący bieżącą cenę zamknięcia z zakresem 14-dniowego minimum i maksimum.",
        "ranges": [
            ("bad", "> -20", "Strefa wykupienia (ryzyko cofnięcia)"),
            ("neutral", "-80 .. -20", "Strefa neutralna"),
            ("good", "< -80", "Strefa wyprzedania (szansa odbicia)"),
        ],
        "tip": "Działa szybciej niż RSI — dobrze sygnalizuje krótkoterminowe punkty zwrotne.",
        "short": "Oscylator impetu porównujący cenę zamknięcia z zakresem 14-dniowym (Bruni, 2017). Powyżej -20 oznacza wykupienie (ryzyko korekty), a poniżej -80 wyprzedanie (szansa na odbicie).",
    },
    "stochastic": {
        "tag": "STOCH",
        "title": "Oscylator Stochastyczny (%K / %D, 0–100)",
        "summary": "Wskazuje położenie kursu w obrębie 14-dniowego kanału cenowego (linia szybka %K i wolna %D).",
        "ranges": [
            ("good", "< 20", "Wyprzedanie — szukaj przecięcia %K nad %D"),
            ("neutral", "20 – 80", "Strefa środkowa"),
            ("bad", "> 80", "Wykupienie — uwaga na przecięcie w dół"),
        ],
        "tip": "Najlepiej sprawdza się w okresach konsolidacji jako uzupełnienie wskaźników trendowych.",
        "short": "Wskaźnik położenia kursu względem 14-dniowego minimum i maksimum (Chen & Zhu, 2023). Powyżej 80 = strefa wykupienia, poniżej 20 = wyprzedanie; przecięcie %K przez %D sygnalizuje zmianę impetu.",
    },
    "beta": {
        "tag": "CAPM β",
        "title": "Beta (CAPM względem Bitcoina)",
        "summary": "Mierzy wrażliwość stóp zwrotu portfela na ruchy głównego benchmarku rynkowego (BTC).",
        "ranges": [
            ("good", "< 0.85", "Portfel defensywny (łagodniejsze spadki)"),
            ("neutral", "≈ 1.00", "Ruch zbliżony do Bitcoina"),
            ("warn", "> 1.15", "Portfel agresywny (wyższa amplituda wahań)"),
        ],
        "tip": "Bufor gotówkowy (USDT) lub złoto (PAXG) obniżają Betę portfela poniżej 1.0.",
        "short": "Wrażliwość portfela na ruchy benchmarku rynkowego BTC (Górka, 2025). Beta = 1.0 oznacza ruch zgodny z BTC; < 1.0 to portfel bardziej defensywny (np. z buforem USDT/PAXG); > 1.0 to wyższa agresywność.",
    },
    "treynor": {
        "tag": "TREYNOR",
        "title": "Wskaźnik Treynora (CAPM)",
        "summary": "Nadwyżkowa roczna stopa zwrotu (ponad Rf) przypadająca na jednostkę ryzyka rynkowego (Bety).",
        "ranges": [
            ("good", "> 0 (im wyższy)", "Ryzyko systematyczne jest dobrze wynagradzane"),
            ("bad", "< 0", "Wynik poniżej stopy wolnej od ryzyka"),
        ],
        "tip": "W odróżnieniu od Sharpe'a odnosi zysk wyłącznie do ryzyka systematycznego (rynkowego).",
        "short": "Nadwyżkowa roczna stopa zwrotu (ponad stopę wolną od ryzyka Rf) przypadająca na jednostkę ryzyka rynkowego (Bety). Im wyższy, tym lepiej wynagradzane jest podejmowane ryzyko systematyczne.",
    },
    "jensens_alpha": {
        "tag": "ALFA α",
        "title": "Alfa Jensena (CAPM, % rocznie)",
        "summary": "Ponadprzeciętny zwrot portfela ponad wynik oczekiwany z modelu CAPM dla danej Bety.",
        "ranges": [
            ("good", "> 0%", "Aktywne zarządzanie tworzy wartość dodaną"),
            ("neutral", "≈ 0%", "Wynik zgodny z pasywną ekspozycją na BTC"),
            ("bad", "< 0%", "Wynik poniżej oczekiwań modelu CAPM"),
        ],
        "tip": "Dodatnia Alfa potwierdza, że blokady GPR i rotacja kapitału realnie poprawiają wynik względem BTC.",
        "short": "Ponadprzeciętny zwrot portfela ponad wynik oczekiwany z modelu CAPM przy danej Becie. Dodatnia Alfa oznacza, że aktywne decyzje (np. blokady GPR i rotacja) generują wartość dodaną.",
    },
    "walk_forward": {
        "tag": "WALK-FWD",
        "title": "Walidacja krocząca Walk-Forward (3 okna)",
        "summary": "Dzieli historię na 3 kolejne rozłączne okna OOS i sprawdza powtarzalność strategii w różnych fazach rynku.",
        "ranges": [
            ("good", "Przewaga w 2–3 oknach", "Stabilność strategii w różnych reżimach"),
            ("warn", "Tylko 1 okno", "Wynik silnie zależny od jednej fazy rynku"),
        ],
        "tip": "Złoty standard walidacji empirycznej eliminujący przypadkowość pojedynczego okresu testowego.",
        "short": "Dzieli historię na 3 kolejne, rozłączne okna czasowe poza próbą (Out-of-Sample) i sprawdza, czy przewaga strategii Hybrydowej AI jest powtarzalna w różnych reżimach rynkowych (hossa/bessa).",
    },
    "pnl_disposition": {
        "tag": "PnL / BEH",
        "title": "Niezrealizowany PnL i efekt dyspozycji",
        "summary": "PnL to bieżący zysk lub strata wobec średniej ceny zakupu; efekt dyspozycji to błąd zbyt szybkiej sprzedaży zysków i trzymania strat.",
        "ranges": [
            ("good", "PnL > 0%", "Pozycja na zysku wobec ceny wejścia"),
            ("bad", "PnL < -20%", "Ryzyko pułapki „przetrzymywania straty”"),
        ],
        "tip": "Wpisz średnie ceny zakupu w zakładce Portfel, aby system monitorował ten błąd behawioralny.",
        "short": "PnL to bieżący zysk lub strata względem Twojej średniej ceny zakupu. Efekt dyspozycji to błąd behawioralny polegający na zbyt wczesnym sprzedawaniu zyskownych pozycji i przetrzymywaniu głębokich strat.",
    },
    "calmar": {
        "tag": "CALMAR",
        "title": "Wskaźnik Calmara (Calmar Ratio)",
        "summary": "Relacja średniorocznej stopy zwrotu (CAGR) do maksymalnego obsunięcia kapitału (|Max Drawdown|).",
        "ranges": [
            ("good", "> 1.0", "Zysk roczny przewyższa najgłębszy spadek"),
            ("warn", "0.3 – 1.0", "Umiarkowana efektywność po uwzględnieniu spadków"),
            ("bad", "< 0.3", "Niski zysk względem ryzyka głębokiego obsunięcia"),
        ],
        "tip": "Bezpośrednio premiuje strategie, które potrafią mocno ograniczyć Max Drawdown podczas bessy.",
        "short": "Relacja średniorocznej stopy zwrotu (CAGR) do maksymalnego obsunięcia kapitału (|Max Drawdown|). Pokazuje, ile zysku strategia generuje w zamian za każdą jednostkę najgłębszego spadku.",
    },
    "information_ratio": {
        "tag": "IR vs BTC",
        "title": "Information Ratio (IR względem BTC)",
        "summary": "Mierzy powtarzalność nadwyżkowego zwrotu ponad benchmark (BTC) w relacji do zmienności tej różnicy (Tracking Error).",
        "ranges": [
            ("good", "> +0.50", "Konsekwentna przewaga aktywnego zarządzania"),
            ("neutral", "-0.20 .. +0.50", "Wynik zbliżony do benchmarku"),
            ("bad", "< -0.20", "Regularnie słabszy wynik od benchmarku"),
        ],
        "tip": "Dla samego benchmarku BTC względem BTC wskaźnik wynosi dokładnie 0.00.",
        "short": "Mierzy regularność osiągania nadwyżkowego zwrotu ponad benchmark rynkowy (Bitcoin) w relacji do zmienności tej różnicy (Tracking Error). Wartości dodatnie (np. > 0.5) potwierdzają powtarzalną przewagę aktywnego zarządzania.",
    },
    "stress_test": {
        "tag": "STRESS",
        "title": "Stress-test krachu (Black Swan -40%)",
        "summary": "Kontrolowana symulacja nagłego załamania -40% połączonego ze skokiem GPR i negatywnym sentymentem NLP.",
        "ranges": [
            ("good", "Reakcja w 1 dzień", "Blokada GPR chroni kapitał przed głębokim krachem"),
            ("bad", "Brak blokady", "Pełna ekspozycja na załamanie jak w Buy & Hold"),
        ],
        "tip": "Weryfikuje szybkość reakcji systemu bez dostępu do przyszłych cen (zero look-ahead bias).",
        "short": "Kontrolowana symulacja gwałtownego krachu (-40%) wywołanego szokiem geopolitycznym (skok GPR + negatywne wiadomości), sprawdzająca szybkość reakcji Blokady Ochronnej Agenta bez dostępu do przyszłych danych.",
    },
    "z_score": {
        "tag": "Z-SCORE 60D",
        "title": "Z-Score ceny (60 dni)",
        "summary": "Mierzy, o ile odchyleń standardowych (σ) bieżąca cena odchyliła się od swojej 60-dniowej średniej.",
        "ranges": [
            ("good", "≤ -1.5σ", "Głębokie statystyczne niedowartościowanie / rabat"),
            ("neutral", "-1.0σ .. +1.0σ", "Cena w typowym pasmie wahań"),
            ("bad", "≥ +1.5σ", "Rozciągnięcie w górę — ryzyko realizacji zysków"),
        ],
        "tip": "Sama niska cena (np. $1400) nic nie mówi — Z-Score obiektywnie pokazuje, czy kurs jest skrajnie nisko względem własnej historii.",
        "short": "Odchylenie bieżącej ceny od średniej 60-dniowej w jednostkach odchylenia standardowego (σ). Poniżej -1.5σ oznacza silne statystyczne wyprzedanie.",
    },
    "bollinger_b": {
        "tag": "BB %B",
        "title": "Bollinger %B (20D, 2σ)",
        "summary": "Pozycja kursu wewnątrz wstęg Bollingera: 0.0 oznacza dolną wstęgę (wyprzedanie), 1.0 górną wstęgę (wykupienie).",
        "ranges": [
            ("good", "≤ 0.15", "Blisko lub poniżej dolnej wstęgi (strefa okazji)"),
            ("neutral", "0.20 – 0.80", "Wnętrze kanału zmienności"),
            ("bad", "≥ 0.90", "Przegrzanie przy górnej wstędze"),
        ],
        "tip": "Połączenie BB %B < 0.15 z poprawiającym się histogramem MACD pomaga wyłapać moment wyhamowania spadku.",
        "short": "Pozycja ceny między dolną (0.0) a górną (1.0) wstęgą Bollingera. Wartości poniżej 0.15 wskazują na techniczne wyprzedanie.",
    },
    "falling_knife": {
        "tag": "FILTR RYZYKA",
        "title": "Filtr „Spadającego Noża” (Falling Knife)",
        "summary": "Odróżnia dojrzałą okazję powrotu do średniej od aktywa, które mimo niskiej ceny wciąż przyspiesza spadek.",
        "ranges": [
            ("good", "Wyhamowanie", "Rosnący histogram MACD lub odbicie RSI — wyższa jakość wejścia"),
            ("warn", "Spadający nóż", "Cena poniżej SMA20 i pogłębiający się ujemny MACD — ryzyko dalszej przeceny"),
        ],
        "tip": "Chroni przed kupowaniem za wcześnie wyłącznie dlatego, że cena spadła o 30–40%. W takiej fazie lepiej czekać na potwierdzenie lub dzielić zakupy (DCA).",
        "short": "Ostrzega, gdy mimo dużego rabatu i niskiego RSI trend spadkowy nadal przyspiesza (pogłębiający się ujemny MACD lub szok NLP).",
    },
    "event_study_t": {
        "tag": "EVENT STUDY",
        "title": "Test t-Studenta (CAAR) i metodyka Event Study",
        "summary": "Weryfikuje statystycznie (H₀: CAAR = 0), czy ponadprzeciętne stopy zwrotu wokół zdarzeń są istotne, czy przypadkowe.",
        "ranges": [
            ("good", "p < 0.05", "Reakcja rynku jest statystycznie istotna (odrzucamy H₀)"),
            ("neutral", "p ≥ 0.05", "Brak dowodów na istotny efekt zdarzeń (szum rynkowy)"),
            ("gold", "BMP / Wilcoxon", "Testy odporne zalecane przy naruszeniu założeń t-Studenta"),
        ],
        "tip": "Zawsze sprawdź najpierw checklistę założeń (normalność, heteroskedastyczność, outliery) przed interpretacją klasycznego t-Studenta.",
        "short": "Parametryczny test istotności średniego skumulowanego zwrotu ponadprzeciętnego CAAR (MacKinlay, 1997). Wartość p < 0.05 potwierdza statystycznie istotny wpływ zdarzeń.",
    },
    "normality_tests": {
        "tag": "SHAPIRO / JB",
        "title": "Testy normalności (Shapiro-Francia i Jarque-Bera)",
        "summary": "Sprawdzają przed testem t-Studenta, czy rozkład CAR / reszt OLS jest zbliżony do rozkładu normalnego Gaussa.",
        "ranges": [
            ("good", "p ≥ 0.05", "Brak podstaw do odrzucenia normalności (t-Student poprawny)"),
            ("bad", "p < 0.05", "Naruszenie normalności — interpretuj test Wilcoxona"),
        ],
        "tip": "Rynki kryptowalut często mają tzw. grube ogony — wtedy nieparametryczny test znaków rangowych Wilcoxona jest bardziej wiarygodny.",
        "short": "Test Shapiro-Francia (W') i Jarque-Bera (chi2) weryfikują założenie normalności rozkładu. Przy p < 0.05 preferuj nieparametryczny test Wilcoxona.",
    },
    "ols_assumptions": {
        "tag": "OLS / DW",
        "title": "Warunki OLS (Gauss-Markov: DW i Ramsey RESET)",
        "summary": "Oceniają poprawność Modelu Rynkowego (R_i = α + β·R_m + ε): brak autokorelacji reszt (Durbin-Watson) i liniowość (RESET).",
        "ranges": [
            ("good", "DW 1.50 – 2.50", "Brak istotnej autokorelacji reszt (założenie spełnione)"),
            ("good", "RESET p ≥ 0.05", "Poprawna postać liniowa zależności względem benchmarku"),
            ("bad", "Poza normą", "Ryzyko zaniżonych błędów standardowych OLS"),
        ],
        "tip": "Dla Bitcoina jako benchmark wybieraj S&P 500 (BTC vs BTC redukuje się do modelu stałej średniej).",
        "short": "Durbin-Watson bliski 2.0 potwierdza brak autokorelacji reszt, a Ramsey RESET (p ≥ 0.05) potwierdza poprawność postaci liniowej modelu rynkowego OLS.",
    },
    "heteroskedasticity": {
        "tag": "BP / WHITE / HC3",
        "title": "Heteroskedastyczność (Breusch-Pagan, White, HC3 i BMP)",
        "summary": "Bada, czy wariancja błędu modelu jest stała w czasie. Zmienna zmienność (heteroskedastyczność) zniekształca klasyczne t-statystyki.",
        "ranges": [
            ("good", "p_BP i p_White ≥ 0.05", "Homoskedastyczność (stała wariancja reszt)"),
            ("bad", "p < 0.05", "Heteroskedastyczność — używaj błędów HC3 i testu BMP"),
        ],
        "tip": "Test BMP (Boehmer-Musumeci-Poulsen, 1991) standaryzuje CAR przez zmienność, dzięki czemu pozostaje odporny na skoki wariancji.",
        "short": "Testy Breuscha-Pagana i White'a wykrywają niestałość wariancji reszt OLS. Przy p < 0.05 system automatycznie wylicza odporne błędy HC3 i wskazuje test BMP.",
    },
    "outliers_skewness": {
        "tag": "SKOŚNOŚĆ / IQR",
        "title": "Skośność, kurtoza i obserwacje odstające (IQR, |Z|>3, Cook)",
        "summary": "Wykrywa asymetrię rozkładu, grube ogony (leptokurtozę) oraz skrajne sesje mogące sztucznie przesunąć średnią CAAR.",
        "ranges": [
            ("good", "|S| ≤ 1, |K| ≤ 3, 0 outl.", "Rozkład symetryczny bez zaburzeń średniej"),
            ("warn", "Outliery / |K| > 3", "Porównaj wynik z CAAR bez outlierów i medianą"),
        ],
        "tip": "Dystans Cooka (D > 4/n) identyfikuje pojedyncze dni sesyjne o nieproporcjonalnie dużym wpływie na nachylenie β w OLS.",
        "short": "Skośność mierzy asymetrię, kurtoza nadwyżkowa — grube ogony, a reguły 1.5*IQR, |Z|>3 i dystans Cooka wykrywają skrajne obserwacje odstające.",
    },
}

GLOSSARY_CATEGORIES: dict[str, list[str]] = {
    ":material/account_balance_wallet: Portfel, Ryzyko i CAPM": ["portfolio_value", "pnl_disposition", "var_95", "var_99", "cvar_95", "hhi", "correlation", "beta", "treynor", "jensens_alpha", "safe_haven"],
    ":material/candlestick_chart: Analiza Techniczna (OHLC)": ["ohlc", "sma_ema", "ma_crossover", "rsi", "macd", "atr", "adx", "williams_r", "stochastic", "z_score", "bollinger_b", "technical_score", "volatility"],
    ":material/public: NLP, Makro i GPR": ["sentiment_nlp", "gpr", "fear_greed", "ar_1d", "car_3d"],
    ":material/shield: Decyzje, Okazje i HITL": ["combined_score", "confidence", "strong_confirmation", "protective_override", "falling_knife", "hitl"],
    ":material/query_stats: Backtesting, Event Study i Benchmarki": ["event_study_t", "normality_tests", "ols_assumptions", "heteroskedasticity", "outliers_skewness", "sharpe", "sortino", "calmar", "information_ratio", "max_drawdown", "cagr", "walk_forward", "stress_test", "decision_outcome", "win_rate", "bps", "oos", "gpr_blocks"],
}


def inject_custom_css(active_segment: str = "overview", theme: str | None = None) -> None:
    _ = active_segment
    dark_mode = (theme == "dark") if theme is not None else is_dark_theme()
    theme_toggle_css = (
        """
        /* Animowany przełącznik motywu: TRYB CIEMNY (Nocne niebo + gwiazdki + idealnie okrągły Księżyc) */
        @keyframes slideToMoon {
            0%   { left: 4px; transform: rotate(-140deg) scale(0.90); }
            100% { left: 34px; transform: rotate(0deg) scale(1); }
        }
        @keyframes starTwinkle {
            0%, 100% { opacity: 0.50; transform: translateY(-50%) scale(0.92); }
            50%      { opacity: 1; transform: translateY(-50%) scale(1.12); }
        }
        div.st-key-theme_toggle_btn {
            position: fixed !important;
            top: 15px !important;
            right: 122px !important;
            z-index: 999995 !important;
            width: 64px !important;
            height: 32px !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div.st-key-theme_toggle_btn .stButton,
        div.st-key-theme_toggle_btn [data-testid="stTooltipHoverTarget"] {
            width: 64px !important;
            height: 32px !important;
            margin: 0 !important;
            padding: 0 !important;
            display: block !important;
        }
        div.st-key-theme_toggle_btn button {
            position: relative !important;
            width: 64px !important;
            min-width: 64px !important;
            max-width: 64px !important;
            height: 32px !important;
            min-height: 32px !important;
            max-height: 32px !important;
            padding: 0 !important;
            border-radius: 999px !important;
            background: linear-gradient(135deg, #090E1E 0%, #172554 58%, #1E1B4B 100%) !important;
            border: 1px solid rgba(251, 191, 36, 0.52) !important;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.42), inset 0 1px 2px rgba(255, 255, 255, 0.16) !important;
            display: block !important;
            overflow: hidden !important;
            transform: none !important;
            box-sizing: border-box !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        div.st-key-theme_toggle_btn button::before {
            content: "✦ ·";
            position: absolute;
            left: 9px;
            top: 50%;
            transform: translateY(-50%);
            font-size: 0.66rem;
            line-height: 1;
            letter-spacing: 1px;
            color: #FDE68A;
            pointer-events: none;
            animation: starTwinkle 2.4s ease-in-out infinite;
        }
        div.st-key-theme_toggle_btn button:hover {
            border-color: #FBBF24 !important;
            box-shadow: 0 4px 18px rgba(251, 191, 36, 0.34), inset 0 1px 2px rgba(255, 255, 255, 0.26) !important;
            transform: none !important;
        }
        div.st-key-theme_toggle_btn button [data-testid="stMarkdownContainer"] { display: none !important; }
        div.st-key-theme_toggle_btn button > div,
        div.st-key-theme_toggle_btn button > span,
        div.st-key-theme_toggle_btn button span:has(> [data-testid="stIconMaterial"]) {
            position: static !important;
            margin: 0 !important;
            padding: 0 !important;
            width: auto !important;
            height: auto !important;
        }
        div.st-key-theme_toggle_btn button [data-testid="stIconMaterial"] {
            position: absolute !important;
            top: 3px !important;
            left: 34px !important;
            width: 24px !important;
            min-width: 24px !important;
            max-width: 24px !important;
            height: 24px !important;
            min-height: 24px !important;
            max-height: 24px !important;
            aspect-ratio: 1 / 1 !important;
            border-radius: 50% !important;
            background: linear-gradient(145deg, #FEF3C7 0%, #F59E0B 100%) !important;
            color: #0B1020 !important;
            font-size: 15px !important;
            line-height: 1 !important;
            padding: 0 !important;
            margin: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            box-shadow: 0 0 11px rgba(251, 191, 36, 0.65), inset 0 1px 1px rgba(255, 255, 255, 0.88) !important;
            animation: slideToMoon 0.38s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
            transition: box-shadow 0.2s ease !important;
        }
        div.st-key-theme_toggle_btn button:hover [data-testid="stIconMaterial"] {
            box-shadow: 0 0 15px rgba(251, 191, 36, 0.88), inset 0 1px 1px rgba(255, 255, 255, 0.96) !important;
        }
        """
        if dark_mode
        else """
        /* Animowany przełącznik motywu: TRYB JASNY (Dzienne niebo + chmurka + idealnie okrągłe Słońce) */
        @keyframes slideToSun {
            0%   { left: 34px; transform: rotate(140deg) scale(0.90); }
            100% { left: 4px; transform: rotate(0deg) scale(1); }
        }
        @keyframes cloudFloat {
            0%, 100% { transform: translate(0px, -50%); opacity: 0.82; }
            50%      { transform: translate(-2px, -50%); opacity: 1; }
        }
        div.st-key-theme_toggle_btn {
            position: fixed !important;
            top: 15px !important;
            right: 122px !important;
            z-index: 999995 !important;
            width: 64px !important;
            height: 32px !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div.st-key-theme_toggle_btn .stButton,
        div.st-key-theme_toggle_btn [data-testid="stTooltipHoverTarget"] {
            width: 64px !important;
            height: 32px !important;
            margin: 0 !important;
            padding: 0 !important;
            display: block !important;
        }
        div.st-key-theme_toggle_btn button {
            position: relative !important;
            width: 64px !important;
            min-width: 64px !important;
            max-width: 64px !important;
            height: 32px !important;
            min-height: 32px !important;
            max-height: 32px !important;
            padding: 0 !important;
            border-radius: 999px !important;
            background: linear-gradient(135deg, #FEF3C7 0%, #FDE68A 45%, #BAE6FD 100%) !important;
            border: 1px solid rgba(212, 136, 6, 0.48) !important;
            box-shadow: 0 4px 12px rgba(17, 17, 17, 0.10), inset 0 1px 2px rgba(255, 255, 255, 0.92) !important;
            display: block !important;
            overflow: hidden !important;
            transform: none !important;
            box-sizing: border-box !important;
            transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
        }
        div.st-key-theme_toggle_btn button::before {
            content: "☁";
            position: absolute;
            right: 9px;
            top: 50%;
            transform: translateY(-50%);
            font-size: 0.78rem;
            line-height: 1;
            color: rgba(255, 255, 255, 0.95);
            text-shadow: 0 1px 3px rgba(14, 116, 144, 0.28);
            pointer-events: none;
            animation: cloudFloat 3.0s ease-in-out infinite;
        }
        div.st-key-theme_toggle_btn button:hover {
            border-color: #D48806 !important;
            box-shadow: 0 5px 16px rgba(212, 136, 6, 0.26), inset 0 1px 2px rgba(255, 255, 255, 0.95) !important;
            transform: none !important;
        }
        div.st-key-theme_toggle_btn button [data-testid="stMarkdownContainer"] { display: none !important; }
        div.st-key-theme_toggle_btn button > div,
        div.st-key-theme_toggle_btn button > span,
        div.st-key-theme_toggle_btn button span:has(> [data-testid="stIconMaterial"]) {
            position: static !important;
            margin: 0 !important;
            padding: 0 !important;
            width: auto !important;
            height: auto !important;
        }
        div.st-key-theme_toggle_btn button [data-testid="stIconMaterial"] {
            position: absolute !important;
            top: 3px !important;
            left: 4px !important;
            width: 24px !important;
            min-width: 24px !important;
            max-width: 24px !important;
            height: 24px !important;
            min-height: 24px !important;
            max-height: 24px !important;
            aspect-ratio: 1 / 1 !important;
            border-radius: 50% !important;
            background: linear-gradient(145deg, #FBBF24 0%, #D97706 100%) !important;
            color: #FFFFFF !important;
            font-size: 15px !important;
            line-height: 1 !important;
            padding: 0 !important;
            margin: 0 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            box-sizing: border-box !important;
            box-shadow: 0 0 11px rgba(245, 158, 11, 0.58), inset 0 1px 1px rgba(255, 255, 255, 0.78) !important;
            animation: slideToSun 0.38s cubic-bezier(0.34, 1.56, 0.64, 1) forwards;
            transition: box-shadow 0.2s ease !important;
        }
        div.st-key-theme_toggle_btn button:hover [data-testid="stIconMaterial"] {
            box-shadow: 0 0 15px rgba(245, 158, 11, 0.82), inset 0 1px 1px rgba(255, 255, 255, 0.92) !important;
        }
        """
    )

    dark_theme_css = (
        """
        /* =====================================================================
           TRYB CIEMNY: OBSIDIAN SWISS GLASS & GOLD (SPÓJNY BLIŹNIAK MOTYWU JASNEGO)
           ===================================================================== */
        :root {
            color-scheme: dark;
            --sw-bg: #090C14;
            --sw-surface: rgba(18, 23, 35, 0.78);
            --sw-surface-solid: #121723;
            --sw-surface-alt: rgba(255, 255, 255, 0.07);
            --sw-ink: #F8FAFC;
            --sw-body: #E2E8F0;
            --sw-muted: #94A3B8;
            --sw-hair: rgba(255, 255, 255, 0.12);
            --sw-hair-strong: rgba(255, 255, 255, 0.22);
            --sw-accent: #F59E0B;
            --sw-accent-hover: #FBBF24;
            --sw-accent-fg: #090C14;
            --sw-gold: #F59E0B;
            --sw-gold-ink: #FDE68A;
            --sw-green: #34D399;
            --sw-amber: #FBBF24;
            --sw-red: #FB7185;
            --sw-glass-shadow: 0 10px 30px rgba(0, 0, 0, 0.46), 0 1px 3px rgba(0, 0, 0, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.12);
            --sw-shadow: 0 4px 14px rgba(0, 0, 0, 0.34);
        }
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background-color: #090C14 !important;
            background-image:
                radial-gradient(ellipse 62% 44% at 12% 4%, rgba(245, 158, 11, 0.11), transparent 62%),
                radial-gradient(ellipse 52% 42% at 88% 10%, rgba(56, 189, 248, 0.09), transparent 58%),
                radial-gradient(ellipse 46% 38% at 50% 96%, rgba(245, 158, 11, 0.07), transparent 64%),
                linear-gradient(180deg, #070A11 0%, #0D1220 100%) !important;
            color: #E2E8F0 !important;
        }
        p, li, span { color: inherit; }
        h1, h2, h3, h4, h5 { color: #F8FAFC !important; }
        code {
            background: rgba(255, 255, 255, 0.09) !important;
            color: #F8FAFC !important;
            border-color: rgba(255, 255, 255, 0.16) !important;
        }
        a { color: #F8FAFC; text-decoration-color: #F59E0B; }
        [data-testid="stToolbar"] { color: rgba(248, 250, 252, 0.78) !important; }
        header[data-testid="stHeader"] button { color: #E2E8F0 !important; }

        /* Górny zablurowany pasek w trybie ciemnym */
        .app-topbar {
            background: linear-gradient(180deg, rgba(13, 17, 28, 0.88) 0%, rgba(10, 14, 24, 0.78) 100%) !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.11) !important;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45), inset 0 -1px 0 rgba(255, 255, 255, 0.06) !important;
        }
        .app-topbar::before {
            background: linear-gradient(90deg, rgba(255, 255, 255, 0.35) 0%, #F59E0B 48%, rgba(245, 158, 11, 0.15) 100%) !important;
        }
        .tb-brand-mark {
            background: linear-gradient(140deg, #F59E0B 0%, #D97706 100%) !important;
            color: #090C14 !important;
            border-color: rgba(255, 255, 255, 0.36) !important;
            box-shadow: 0 4px 14px rgba(245, 158, 11, 0.30) !important;
        }
        .tb-title { color: #FFFFFF !important; }
        .tb-gold-dot { background: #FBBF24 !important; border-color: rgba(255, 255, 255, 0.45) !important; }
        .tb-divider { background: rgba(255, 255, 255, 0.18) !important; }
        .tb-seg-pill {
            background: rgba(245, 158, 11, 0.18) !important;
            color: #FDE68A !important;
            border-color: rgba(251, 191, 36, 0.50) !important;
        }
        .tb-sub { color: #94A3B8 !important; }
        .tb-chip {
            background: rgba(255, 255, 255, 0.07) !important;
            border-color: rgba(255, 255, 255, 0.15) !important;
            color: #F8FAFC !important;
            box-shadow: none !important;
        }
        .tb-chip.alert {
            background: rgba(244, 63, 94, 0.18) !important;
            border-color: rgba(251, 113, 133, 0.45) !important;
            color: #FDA4AF !important;
        }
        .tb-dot-red { background: #FB7185 !important; }

        /* Lewa pływająca pionowa kapsuła Liquid Glass w trybie ciemnym */
        div.st-key-floating_glass_dock {
            background: linear-gradient(168deg, rgba(24, 30, 44, 0.84) 0%, rgba(12, 16, 26, 0.78) 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            box-shadow:
                0 16px 42px rgba(0, 0, 0, 0.55),
                0 0 0 1px rgba(255, 255, 255, 0.06),
                inset 0 1.5px 1px rgba(255, 255, 255, 0.18),
                inset 0 -1px 1px rgba(245, 158, 11, 0.18) !important;
        }
        div.st-key-floating_glass_dock button {
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            color: #CBD5E1 !important;
        }
        div.st-key-floating_glass_dock button [data-testid="stIconMaterial"] { color: #CBD5E1 !important; }
        div.st-key-floating_glass_dock button [data-testid="stMarkdownContainer"] p { color: #E2E8F0 !important; }
        div.st-key-floating_glass_dock button[kind="primary"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.28) 0%, rgba(255, 255, 255, 0.14) 100%) !important;
            border: 1px solid rgba(251, 191, 36, 0.65) !important;
            color: #FFFFFF !important;
            box-shadow: 0 6px 18px rgba(245, 158, 11, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.28) !important;
        }
        div.st-key-floating_glass_dock button[kind="primary"] [data-testid="stIconMaterial"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
            color: #FDE68A !important;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(255, 255, 255, 0.09) !important;
            border-color: rgba(251, 191, 36, 0.42) !important;
            color: #FFFFFF !important;
            box-shadow: none !important;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover [data-testid="stIconMaterial"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
            color: #FBBF24 !important;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover [data-testid="stMarkdownContainer"] p,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover [data-testid="stMarkdownContainer"] p {
            color: #FFFFFF !important;
        }

        /* Panel boczny w trybie ciemnym + wyraźne ikony zwijania/rozwijania (<< / >>) */
        section[data-testid="stSidebar"] {
            background: rgba(12, 16, 26, 0.90) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.12) !important;
            box-shadow: 6px 0 28px rgba(0, 0, 0, 0.45) !important;
        }
        [data-testid="stSidebarCollapseButton"] button,
        [data-testid="stExpandSidebarButton"] button,
        [data-testid="collapsedControl"] button {
            background: rgba(255, 255, 255, 0.09) !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            border-radius: 9px !important;
            color: #F8FAFC !important;
        }
        [data-testid="stSidebarCollapseButton"] button:hover,
        [data-testid="stExpandSidebarButton"] button:hover,
        [data-testid="collapsedControl"] button:hover {
            background: rgba(245, 158, 11, 0.22) !important;
            border-color: rgba(251, 191, 36, 0.55) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSidebarCollapseButton"] button *,
        [data-testid="stExpandSidebarButton"] button *,
        [data-testid="collapsedControl"] button * {
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
        }
        .sb-panel-kicker { color: #94A3B8 !important; border-bottom-color: rgba(255, 255, 255, 0.10) !important; }

        /* Karty KPI, expandery, tabele, newsy, alerty, modale w trybie ciemnym */
        .kpi-card {
            background: linear-gradient(155deg, rgba(24, 30, 46, 0.82) 0%, rgba(15, 19, 30, 0.72) 100%) !important;
            border: 1px solid rgba(255, 255, 255, 0.12) !important;
            border-top: 3px solid #F59E0B !important;
            box-shadow: var(--sw-glass-shadow) !important;
        }
        .kpi-card:has(.kpi-sub.good) { border-top-color: #34D399 !important; }
        .kpi-card:has(.kpi-sub.warn) { border-top-color: #FBBF24 !important; }
        .kpi-card:has(.kpi-sub.bad) { border-top-color: #FB7185 !important; }
        .kpi-card:hover {
            border-color: rgba(255, 255, 255, 0.24) !important;
            box-shadow: 0 14px 36px rgba(0, 0, 0, 0.58), inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
        }
        .kpi-help {
            background: rgba(255, 255, 255, 0.08) !important;
            border-color: rgba(255, 255, 255, 0.24) !important;
            color: #F8FAFC !important;
        }
        .kpi-help .kpi-tip,
        div[data-testid="stTooltipContent"],
        div[data-baseweb="tooltip"] > div {
            background: rgba(13, 18, 30, 0.96) !important;
            border-color: rgba(255, 255, 255, 0.20) !important;
            color: #E2E8F0 !important;
            box-shadow: 0 16px 40px rgba(0, 0, 0, 0.65) !important;
        }
        .kpi-tip-tag, .gloss-tag { background: #F59E0B !important; color: #090C14 !important; border-left-color: #FFFFFF !important; }
        .kpi-tip-rng.good .kpi-tip-rng-val, .gloss-chip.good { color: #6EE7B7 !important; background: rgba(16, 185, 129, 0.16) !important; border-color: rgba(52, 211, 153, 0.45) !important; }
        .kpi-tip-rng.bad .kpi-tip-rng-val, .gloss-chip.bad { color: #FDA4AF !important; background: rgba(244, 63, 94, 0.16) !important; border-color: rgba(251, 113, 133, 0.45) !important; }
        .kpi-tip-rng.warn .kpi-tip-rng-val, .kpi-tip-rng.gold .kpi-tip-rng-val, .gloss-chip.warn, .gloss-chip.gold { color: #FDE68A !important; background: rgba(245, 158, 11, 0.18) !important; border-color: rgba(251, 191, 36, 0.48) !important; }
        .kpi-tip-rng.neutral .kpi-tip-rng-val, .gloss-chip.neutral { color: #E2E8F0 !important; background: rgba(255, 255, 255, 0.09) !important; border-color: rgba(255, 255, 255, 0.18) !important; }

        div[data-testid="stExpander"] {
            background: rgba(18, 23, 35, 0.78) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
            border-left-color: rgba(255, 255, 255, 0.34) !important;
        }
        div[data-testid="stExpander"]:hover,
        div[data-testid="stExpander"]:has(details[open]) {
            border-color: rgba(255, 255, 255, 0.24) !important;
            border-left-color: #F59E0B !important;
        }
        div[data-testid="stExpander"] summary {
            background: rgba(255, 255, 255, 0.04) !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpander"] details[open] > summary {
            background: rgba(255, 255, 255, 0.08) !important;
            border-bottom-color: rgba(255, 255, 255, 0.10) !important;
        }
        div[data-testid="stExpander"] summary svg { color: #F8FAFC !important; }

        .stTabs [data-baseweb="tab-list"],
        div[data-testid="stTabs"] [data-baseweb="tab-list"],
        div[data-testid="stTabs"] [role="tablist"] {
            background: rgba(18, 23, 35, 0.86) !important;
            border: 1px solid rgba(255, 255, 255, 0.13) !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.13) !important;
            border-radius: 12px !important;
            padding: 5px !important;
            gap: 6px !important;
            width: fit-content !important;
            max-width: 100% !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.08) !important;
        }
        .stTabs [data-baseweb="tab"],
        div[data-testid="stTabs"] [data-baseweb="tab"],
        div[data-testid="stTabs"] [data-testid="stTab"],
        div[data-testid="stTabs"] [role="tab"] {
            color: #CBD5E1 !important;
            background: transparent !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 7px 14px !important;
        }
        .stTabs [data-baseweb="tab"] *,
        div[data-testid="stTabs"] [data-baseweb="tab"] *,
        div[data-testid="stTabs"] [data-testid="stTab"] *,
        div[data-testid="stTabs"] [role="tab"] * {
            color: #CBD5E1 !important;
        }
        .stTabs [data-baseweb="tab"]:hover,
        div[data-testid="stTabs"] [data-baseweb="tab"]:hover,
        div[data-testid="stTabs"] [data-testid="stTab"]:hover,
        div[data-testid="stTabs"] [role="tab"]:hover {
            color: #FFFFFF !important;
            background: rgba(255, 255, 255, 0.10) !important;
        }
        .stTabs [data-baseweb="tab"]:hover *,
        div[data-testid="stTabs"] [data-baseweb="tab"]:hover *,
        div[data-testid="stTabs"] [data-testid="stTab"]:hover *,
        div[data-testid="stTabs"] [role="tab"]:hover * {
            color: #FFFFFF !important;
        }
        .stTabs [aria-selected="true"],
        div[data-testid="stTabs"] [aria-selected="true"],
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
            color: #090C14 !important;
            border-radius: 8px !important;
            box-shadow: 0 3px 12px rgba(245, 158, 11, 0.28) !important;
        }
        .stTabs [aria-selected="true"] *,
        div[data-testid="stTabs"] [aria-selected="true"] *,
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] *,
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * {
            color: #090C14 !important;
        }
        .stTabs [data-baseweb="tab-border"],
        .stTabs [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-baseweb="tab-border"],
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] [data-testid="stTab"] > div:last-child:empty,
        div[data-testid="stTabs"] [role="tablist"]::after {
            display: none !important;
            height: 0 !important;
            background: transparent !important;
            border: none !important;
        }

        .pill { background: rgba(255, 255, 255, 0.07) !important; }
        .pill-override { background: rgba(244, 63, 94, 0.18) !important; color: #FDA4AF !important; border-color: rgba(251, 113, 133, 0.5) !important; }
        .pill-gemini { background: rgba(245, 158, 11, 0.20) !important; color: #FDE68A !important; border-color: rgba(251, 191, 36, 0.5) !important; }
        .status-chip { background: rgba(255, 255, 255, 0.07) !important; border-color: rgba(255, 255, 255, 0.16) !important; color: #F8FAFC !important; }
        .status-chip.alert { background: rgba(244, 63, 94, 0.18) !important; border-color: rgba(251, 113, 133, 0.45) !important; color: #FDA4AF !important; }
        .gemini-summary-box,
        .alert-strip,
        .rationale-box,
        .news-card,
        .news-brief,
        .gloss-card {
            background: rgba(18, 23, 35, 0.78) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
            box-shadow: var(--sw-glass-shadow) !important;
            color: #E2E8F0 !important;
        }
        .gloss-card { border-left-color: #F59E0B !important; }
        .alert-strip { border-left-color: #FB7185 !important; }
        .alert-strip.warning { border-left-color: #FBBF24 !important; }
        .alert-strip.opportunity { border-left-color: #34D399 !important; }
        .rationale-row,
        .news-head,
        .news-brief-top,
        .news-details-metrics,
        .glossary-item,
        .kpi-tip-sec { border-color: rgba(255, 255, 255, 0.09) !important; }
        .news-details,
        .gloss-tip { border-top-color: rgba(255, 255, 255, 0.16) !important; }
        .rationale-box.override { background: rgba(244, 63, 94, 0.11) !important; border-color: rgba(251, 113, 133, 0.45) !important; }
        .news-details-body { background: rgba(9, 12, 20, 0.68) !important; border-color: rgba(255, 255, 255, 0.11) !important; color: #E2E8F0 !important; }
        .news-tag, .gloss-cat { background: rgba(255, 255, 255, 0.08) !important; border-color: rgba(255, 255, 255, 0.14) !important; color: #E2E8F0 !important; }
        .chat-agent-banner { background: rgba(24, 30, 46, 0.82) !important; border-color: rgba(255, 255, 255, 0.14) !important; }
        .chat-agent-avatar { background: #F59E0B !important; color: #090C14 !important; border-color: rgba(255, 255, 255, 0.35) !important; }
        .chat-live-pill { color: #6EE7B7 !important; border-color: rgba(52, 211, 153, 0.48) !important; background: rgba(16, 185, 129, 0.16) !important; }
        .mini-stat { background: rgba(255, 255, 255, 0.05) !important; border-color: rgba(255, 255, 255, 0.12) !important; border-top-color: #F59E0B !important; }
        .section-title::before { border-color: rgba(255, 255, 255, 0.35) !important; }
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] p { color: #94A3B8 !important; }
        label[data-testid="stWidgetLabel"] p { color: #CBD5E1 !important; }
        hr { border-color: rgba(255, 255, 255, 0.10) !important; }

        div[data-testid="stPlotlyChart"] {
            background: rgba(16, 21, 33, 0.80) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(18, 23, 35, 0.72) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
        }
        div[data-testid="stDataFrame"] {
            background: #121723 !important;
            border: 1px solid rgba(255, 255, 255, 0.15) !important;
        }
        div[data-testid="stDataFrame"] [data-testid="stDataFrameGlideDataEditor"] {
            position: relative !important;
            background: #121723 !important;
        }
        /* Przełączenie jasnego paska nagłówków canvas glide-data-grid na ciemny obsydian */
        div[data-testid="stDataFrame"] [data-testid="stDataFrameGlideDataEditor"]::after {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 36px;
            background: #E3DDCC;
            mix-blend-mode: difference;
            pointer-events: none;
            z-index: 6;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }
        div[data-testid="stElementToolbar"] {
            background: rgba(15, 20, 32, 0.94) !important;
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stElementToolbar"] button,
        div[data-testid="stElementToolbar"] button * {
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
        }
        div[role="dialog"],
        div[data-testid="stPopoverBody"] {
            background: rgba(13, 18, 30, 0.95) !important;
            border-color: rgba(255, 255, 255, 0.18) !important;
            color: #E2E8F0 !important;
        }
        div[data-testid="stChatMessage"] {
            background: rgba(24, 30, 46, 0.78) !important;
            border-color: rgba(255, 255, 255, 0.12) !important;
            color: #E2E8F0 !important;
        }
        div[data-testid="stAlert"] {
            background: rgba(24, 30, 46, 0.82) !important;
            border-color: rgba(255, 255, 255, 0.15) !important;
            color: #F8FAFC !important;
        }

        /* Przyciski i kontrolki formularzy w trybie ciemnym (również z tooltipem help= wewnątrz stTooltipHoverTarget!) */
        .stButton button,
        .stFormSubmitButton button,
        .stDownloadButton button,
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="stBaseButton-secondaryFormSubmit"],
        div[data-testid="stPopover"] button {
            background: rgba(255, 255, 255, 0.08) !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            color: #F8FAFC !important;
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.28) !important;
        }
        .stButton button:hover,
        .stFormSubmitButton button:hover,
        .stDownloadButton button:hover,
        button[data-testid="stBaseButton-secondary"]:hover,
        button[data-testid="stBaseButton-secondaryFormSubmit"]:hover,
        div[data-testid="stPopover"] button:hover {
            background: rgba(255, 255, 255, 0.15) !important;
            border-color: rgba(251, 191, 36, 0.65) !important;
            color: #FFFFFF !important;
        }
        .stButton button *,
        .stFormSubmitButton button *,
        .stDownloadButton button *,
        button[data-testid="stBaseButton-secondary"] *,
        div[data-testid="stPopover"] button * {
            color: inherit !important;
        }
        .stButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"],
        button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton button[kind="primaryFormSubmit"],
        .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"],
        button[data-testid="stBaseButton-primaryFormSubmit"],
        .stDownloadButton button[kind="primary"],
        .stDownloadButton button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
            border: 1px solid rgba(253, 230, 138, 0.55) !important;
            color: #090C14 !important;
        }
        .stButton button[kind="primary"]:hover,
        .stButton button[data-testid="stBaseButton-primary"]:hover,
        button[data-testid="stBaseButton-primary"]:hover,
        .stFormSubmitButton button[kind="primaryFormSubmit"]:hover,
        .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
        button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background: linear-gradient(135deg, #FBBF24 0%, #F59E0B 100%) !important;
            color: #090C14 !important;
        }
        /* Pływający przycisk Agenta AI w trybie ciemnym */
        div.st-key-floating_ai_chat_btn button {
            background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
            color: #090C14 !important;
            border-color: rgba(253, 230, 138, 0.65) !important;
            box-shadow: 0 10px 28px rgba(245, 158, 11, 0.30) !important;
        }
        div.st-key-floating_ai_chat_btn button:hover {
            background: linear-gradient(135deg, #FBBF24 0%, #F59E0B 100%) !important;
            color: #090C14 !important;
        }

        /* Pola formularzy: Streamlit 1.67 React Aria + BaseWeb fallback (zero białych pól w trybie ciemnym!) */
        div[data-testid="stSelectbox"] > div > div,
        div[data-testid="stSelectbox"] div:has(> input),
        div[data-testid="stMultiSelect"] > div > div,
        div[data-testid="stMultiSelect"] div:has(> input),
        div[data-testid="stMultiSelectTagsContainer"],
        div[data-testid="stTextInputRootElement"],
        div[data-testid="stNumberInputContainer"],
        div[data-testid="stTextAreaRootElement"],
        div[data-testid="stDateInputField"],
        div[data-testid="stDateInput"] [role="group"],
        div[data-testid="stChatInput"],
        div[data-testid="stChatInput"] > div,
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="textarea"] > div,
        div[data-baseweb="select"] > div {
            background: #101624 !important;
            background-color: #101624 !important;
            border-color: rgba(255, 255, 255, 0.18) !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stSelectbox"] div:has(> input):focus-within,
        div[data-testid="stMultiSelect"] div:has(> input):focus-within,
        div[data-testid="stTextInputRootElement"]:focus-within,
        div[data-testid="stNumberInputContainer"]:focus-within,
        div[data-testid="stTextAreaRootElement"]:focus-within,
        div[data-testid="stDateInput"] [role="group"]:focus-within,
        div[data-testid="stChatInput"]:focus-within {
            border-color: #F59E0B !important;
            box-shadow: 0 0 0 2px rgba(245, 158, 11, 0.24) !important;
        }
        div[data-testid="stSelectbox"] input,
        div[data-testid="stMultiSelect"] input,
        input[data-testid="stTextInputField"],
        input[data-testid="stNumberInputField"],
        div[data-testid="stTextArea"] textarea,
        textarea[data-testid="stChatInputTextArea"],
        div[data-testid="stDateInput"] [role="spinbutton"],
        div[data-baseweb="input"] input,
        div[data-baseweb="textarea"] textarea,
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] input {
            background: transparent !important;
            background-color: transparent !important;
            color: #F8FAFC !important;
            -webkit-text-fill-color: #F8FAFC !important;
            caret-color: #F59E0B !important;
        }
        div[data-testid="stSelectbox"] input::placeholder,
        div[data-testid="stMultiSelect"] input::placeholder,
        input[data-testid="stTextInputField"]::placeholder,
        input[data-testid="stNumberInputField"]::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder,
        textarea[data-testid="stChatInputTextArea"]::placeholder,
        div[data-baseweb="input"] input::placeholder,
        div[data-baseweb="textarea"] textarea::placeholder {
            color: #64748B !important;
            -webkit-text-fill-color: #64748B !important;
        }
        div[data-testid="stSelectbox"] svg,
        div[data-testid="stMultiSelect"] svg,
        div[data-testid="stTextInput"] svg,
        div[data-testid="stNumberInput"] svg,
        div[data-testid="stDateInput"] svg,
        div[data-testid="stChatInput"] svg {
            color: #CBD5E1 !important;
            fill: #CBD5E1 !important;
        }
        div[data-testid="stSelectbox"] button,
        div[data-testid="stMultiSelect"] button,
        button[data-testid="stTextInputClearButton"],
        button[data-testid="stNumberInputClearButton"],
        button[data-testid="stDateInputClearButton"],
        button[data-testid="stDateInputCalendarButton"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            color: #CBD5E1 !important;
        }
        button[data-testid="stNumberInputStepUp"],
        button[data-testid="stNumberInputStepDown"] {
            background: rgba(255, 255, 255, 0.06) !important;
            border-color: rgba(255, 255, 255, 0.14) !important;
            color: #F8FAFC !important;
        }
        button[data-testid="stNumberInputStepUp"]:hover,
        button[data-testid="stNumberInputStepDown"]:hover {
            background: rgba(245, 158, 11, 0.22) !important;
            color: #FFFFFF !important;
        }
        button[data-testid="stChatInputSubmitButton"] {
            background: rgba(245, 158, 11, 0.22) !important;
            border: 1px solid rgba(251, 191, 36, 0.45) !important;
            color: #FDE68A !important;
        }
        /* Tagi wybrane w Multiselect */
        div[data-testid="stMultiSelectTagsContainer"] [role="row"],
        div[data-testid="stMultiSelectTagsContainer"] [role="gridcell"] > span,
        div[data-testid="stMultiSelect"] span[data-baseweb="tag"] {
            background: rgba(245, 158, 11, 0.20) !important;
            border: 1px solid rgba(251, 191, 36, 0.44) !important;
            color: #FDE68A !important;
            border-radius: 7px !important;
        }
        /* Rozwijane listy opcji, kalendarz, menu i floating portale (React Aria + BaseWeb) */
        div[data-testid="stSelectboxVirtualDropdown"],
        div[data-testid="stMultiSelectDropdown"],
        div[data-testid="stDateInputCalendar"],
        div[data-testid="stDateInputQuickSelectPopover"],
        div[data-testid="stMainMenuPopover"],
        ul[data-testid="stMainMenuList"],
        div[data-testid="stFloatingOverlayPortal"] [role="listbox"],
        div[data-testid="stFloatingOverlayPortal"] [role="dialog"],
        div[data-testid="stFloatingOverlayPortal"] .react-aria-Popover,
        [role="listbox"],
        ul[data-baseweb="menu"],
        div[data-baseweb="popover"] ul[role="listbox"] {
            background: #101624 !important;
            background-color: #101624 !important;
            border: 1px solid rgba(255, 255, 255, 0.18) !important;
            color: #E2E8F0 !important;
            box-shadow: 0 18px 44px rgba(0, 0, 0, 0.68) !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"],
        div[data-testid="stMultiSelectDropdown"] [role="option"],
        [role="listbox"] [role="option"],
        ul[data-baseweb="menu"] li,
        div[data-baseweb="popover"] li[role="option"] {
            color: #E2E8F0 !important;
            background: transparent !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-focused="true"],
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-hovered="true"],
        div[data-testid="stMultiSelectDropdown"] [role="option"]:hover,
        div[data-testid="stMultiSelectDropdown"] [role="option"][data-focused="true"],
        [role="listbox"] [role="option"]:hover,
        [role="listbox"] [role="option"][data-focused="true"],
        ul[data-baseweb="menu"] li:hover,
        div[data-baseweb="popover"] li[role="option"]:hover {
            background: rgba(245, 158, 11, 0.22) !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"],
        div[data-testid="stSelectboxVirtualDropdown"] [role="option"][data-selected="true"],
        [role="listbox"] [role="option"][aria-selected="true"],
        div[data-baseweb="popover"] li[aria-selected="true"] {
            background: rgba(245, 158, 11, 0.28) !important;
            color: #FDE68A !important;
            font-weight: 700 !important;
        }
        /* Kalendarz DateInput w trybie ciemnym */
        div[data-testid="stDateInputCalendar"] *,
        div[data-testid="stDateInputQuickSelectPopover"] * {
            color: #E2E8F0 !important;
        }
        div[data-testid="stDateInputCalendar"] [aria-selected="true"],
        div[data-testid="stDateInputCalendar"] [data-selected="true"] {
            background: #F59E0B !important;
            color: #090C14 !important;
            font-weight: 800 !important;
        }
        /* Formularze, checkboxy, suwaki, kod, modale, alerty i badge'e w trybie ciemnym */
        div[data-testid="stForm"] {
            background: rgba(16, 21, 34, 0.72) !important;
            border: 1px solid rgba(255, 255, 255, 0.13) !important;
            border-radius: 14px !important;
        }
        div[data-testid="stCheckbox"] label,
        div[data-testid="stCheckbox"] p,
        div[data-testid="stCheckbox"] span,
        label[data-testid="stCheckbox"] p {
            color: #E2E8F0 !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderTickBar"],
        div[data-testid="stSlider"] [data-testid="stSliderTickBar"] * {
            color: #94A3B8 !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
            color: #FDE68A !important;
        }
        div[data-testid="stCode"],
        div[data-testid="stCodeBlock"],
        pre {
            background: #0B101D !important;
            border: 1px solid rgba(255, 255, 255, 0.14) !important;
            color: #E2E8F0 !important;
        }
        div[data-testid="stAlert"] *,
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] li {
            color: #F1F5F9 !important;
        }
        div[role="dialog"] button[aria-label="Close"],
        div[role="dialog"] button[aria-label="Close"] * {
            color: #F8FAFC !important;
            fill: #F8FAFC !important;
        }
        div[data-testid="stToast"] {
            background: #141B2D !important;
            border: 1px solid rgba(255, 255, 255, 0.16) !important;
            color: #F8FAFC !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        div[role="radiogroup"] label[data-baseweb="radio"] {
            background: rgba(255, 255, 255, 0.06) !important;
            border-color: rgba(255, 255, 255, 0.16) !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:hover,
        div[role="radiogroup"] label[data-baseweb="radio"]:hover {
            background: rgba(255, 255, 255, 0.11) !important;
            border-color: rgba(251, 191, 36, 0.55) !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] p,
        div[role="radiogroup"] label[data-baseweb="radio"] p { color: #E2E8F0 !important; }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div:first-child,
        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
            background: rgba(9, 12, 20, 0.85) !important;
            border-color: rgba(255, 255, 255, 0.36) !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"],
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked),
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
            background: rgba(245, 158, 11, 0.22) !important;
            border-color: rgba(251, 191, 36, 0.65) !important;
            border-left-color: #F59E0B !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) p,
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) p { color: #FFFFFF !important; }
        label[data-baseweb="checkbox"] > span:first-child {
            border-color: rgba(255, 255, 255, 0.36) !important;
            background: rgba(9, 12, 20, 0.72) !important;
        }
        div[data-testid="stNumberInput"] button {
            background: rgba(255, 255, 255, 0.08) !important;
            color: #F8FAFC !important;
        }
        """
        if dark_mode
        else ""
    )

    css_core = """
        <style>
        :root {
            --sw-bg: #ECEAE2;
            --sw-surface: rgba(246, 245, 239, 0.86);
            --sw-surface-solid: #F5F4EE;
            --sw-surface-alt: rgba(232, 229, 220, 0.84);
            --sw-ink: #1D1F23;
            --sw-body: #30333A;
            --sw-muted: #5B6068;
            --sw-hair: rgba(29, 31, 35, 0.11);
            --sw-hair-strong: rgba(29, 31, 35, 0.21);
            --sw-accent: #23262B;
            --sw-accent-hover: #353941;
            --sw-accent-fg: #F5F4EE;
            --sw-gold: #C27D0E;
            --sw-gold-ink: #915906;
            --sw-green: #146C43;
            --sw-amber: #915906;
            --sw-red: #B4233C;
            --sw-radius: 14px;
            --sw-radius-sm: 10px;
            --sw-glass-shadow: 0 7px 22px rgba(29, 31, 35, 0.055), 0 1px 3px rgba(29, 31, 35, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.65);
            --sw-shadow: 0 3px 9px rgba(29, 31, 35, 0.075);
            --sw-mono: "JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
        }

        /* Stonowane, niemęczące wzroku tło Warm Stone — zero ostrej bieli, subtelny klimat szkła i matowego złota */
        html, body, .stApp, [data-testid="stAppViewContainer"] {
            background-color: #EAE8DF !important;
            background-image:
                radial-gradient(ellipse 62% 44% at 10% 4%, rgba(194, 125, 14, 0.065), transparent 62%),
                radial-gradient(ellipse 50% 40% at 90% 8%, rgba(21, 106, 130, 0.05), transparent 58%),
                radial-gradient(ellipse 46% 36% at 50% 96%, rgba(194, 125, 14, 0.04), transparent 64%),
                linear-gradient(180deg, #ECEAE2 0%, #E3E0D6 100%) !important;
            background-attachment: fixed !important;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            pointer-events: none !important;
            height: 62px !important;
            z-index: 999990 !important;
        }
        header[data-testid="stHeader"] [data-testid="stToolbar"] {
            pointer-events: none !important;
        }
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] a,
        [data-testid="stExpandSidebarButton"] {
            pointer-events: auto !important;
        }
        /* Ukrycie wyłącznie prawych narzędzi deweloperskich Streamlit (Deploy + menu ⋮) — przycisk wysuwania paska bocznego po lewej pozostaje widoczny */
        [data-testid="stToolbarActions"],
        [data-testid="stAppDeployButton"],
        .stAppDeployButton,
        [data-testid="stMainMenu"],
        #MainMenu,
        div[data-testid="stDecoration"] {
            display: none !important;
            visibility: hidden !important;
            pointer-events: none !important;
        }
        button[data-testid="stExpandSidebarButton"],
        [data-testid="stExpandSidebarButton"] button {
            width: 34px !important;
            height: 34px !important;
            min-width: 34px !important;
            min-height: 34px !important;
            padding: 0 !important;
            border-radius: 9px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(29, 31, 35, 0.05) !important;
            border: 1px solid rgba(29, 31, 35, 0.10) !important;
            color: #3D414A !important;
            transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease !important;
        }
        button[data-testid="stExpandSidebarButton"]:hover,
        [data-testid="stExpandSidebarButton"] button:hover {
            background: rgba(29, 31, 35, 0.11) !important;
            border-color: rgba(194, 125, 14, 0.55) !important;
            color: #1D1F23 !important;
        }

        .block-container {
            max-width: 1320px;
            padding-top: 4.75rem;
            padding-bottom: 4.8rem;
            padding-left: 5.5rem !important;
            padding-right: 1.9rem !important;
        }
        @media (max-width: 960px) {
            .block-container {
                padding-left: 5.1rem !important;
                padding-right: 1.15rem !important;
            }
        }
        h1, h2, h3, h4, h5 { letter-spacing: -0.02em; font-weight: 800 !important; color: var(--sw-ink); }
        hr { border-color: var(--sw-hair) !important; }
        code {
            background: rgba(230, 227, 218, 0.88) !important;
            color: var(--sw-ink) !important;
            border-radius: 6px !important;
            border: 1px solid rgba(29, 31, 35, 0.12);
            padding: 1px 5px !important;
        }
        a { color: var(--sw-ink); text-decoration-color: var(--sw-gold); text-decoration-thickness: 2px; }

        /* Podniesiony kontrast natywnych małych tekstów Streamlit */
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        .stCaption,
        small {
            color: var(--sw-muted) !important;
            opacity: 1 !important;
            font-size: 0.84rem !important;
            line-height: 1.48 !important;
        }
        label[data-testid="stWidgetLabel"] p {
            color: var(--sw-body) !important;
            font-weight: 600 !important;
            font-size: 0.87rem !important;
        }

        /* Minimalistyczne ikony wektorowe (CSS mask-image — odporne na DOMPurify) */
        .sw-ico-wrap {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            vertical-align: -2px;
            flex-shrink: 0;
        }
        .sw-ico {
            width: 14px;
            height: 14px;
            display: inline-block;
            background-color: currentColor;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
            -webkit-mask-size: contain;
            mask-size: contain;
        }
        .pill .sw-ico { width: 12px; height: 12px; margin-right: 4px; }
        .status-chip .sw-ico { width: 12px; height: 12px; margin-right: 5px; }
        .tb-brand-ico {
            display: block;
            width: 21px;
            height: 21px;
            background-repeat: no-repeat;
            background-position: center;
            background-size: contain;
        }

        /* Zintegrowany 62px nagłówek panelu bocznego (wyrównany co do piksela z górnym paskiem, strzałka << po prawej) */
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding-left: 0 !important;
            padding-right: 0 !important;
            scrollbar-gutter: auto !important;
            overflow-x: hidden !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"],
        div[data-testid="stSidebarHeader"] {
            position: relative !important;
            height: 62px !important;
            min-height: 62px !important;
            max-height: 62px !important;
            display: flex !important;
            align-items: center !important;
            justify-content: space-between !important;
            padding: 0 12px 0 16px !important;
            margin: 0 !important;
            background: linear-gradient(180deg, rgba(242, 240, 233, 0.94) 0%, rgba(235, 232, 223, 0.88) 100%) !important;
            border-bottom: 1px solid rgba(29, 31, 35, 0.11) !important;
            box-shadow: inset 0 -1px 0 rgba(255, 255, 255, 0.48) !important;
            box-sizing: border-box !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"]::before,
        div[data-testid="stSidebarHeader"]::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2.5px;
            background: #23262B;
        }
        section[data-testid="stSidebar"] [data-testid="stLogoSpacer"] {
            display: inline-flex !important;
            align-items: center !important;
            gap: 8px !important;
            height: auto !important;
            flex: 1 1 auto !important;
            min-width: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stLogoSpacer"]::before {
            content: "";
            width: 7px;
            height: 7px;
            border-radius: 2px;
            background: #C27D0E;
            flex-shrink: 0;
        }
        section[data-testid="stSidebar"] [data-testid="stLogoSpacer"]::after {
            content: "PANEL STEROWANIA";
            font-family: var(--sw-mono);
            font-size: 0.70rem;
            font-weight: 800;
            letter-spacing: 0.10em;
            color: #3D414A;
            white-space: nowrap;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            visibility: visible !important;
            opacity: 1 !important;
            margin: 0 0 0 8px !important;
            flex-shrink: 0 !important;
            transition: none !important;
            transition-delay: 0s !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
            width: 32px !important;
            height: 32px !important;
            min-width: 32px !important;
            min-height: 32px !important;
            padding: 0 !important;
            border-radius: 9px !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background: rgba(29, 31, 35, 0.05) !important;
            border: 1px solid rgba(29, 31, 35, 0.10) !important;
            color: #3D414A !important;
            transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
            background: rgba(29, 31, 35, 0.11) !important;
            border-color: rgba(194, 125, 14, 0.55) !important;
            color: #1D1F23 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
        div[data-testid="stSidebarUserContent"] {
            padding: 14px 14px 20px 14px !important;
            margin-top: 0 !important;
        }
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child {
            padding-top: 0 !important;
            margin-top: 0 !important;
        }

        /* =====================================================================
           PRZYPIĘTY, ZABLUROWANY GÓRNY PASEK SZKLANY (ZINTEGROWANY NAGŁÓWEK)
           ===================================================================== */
        div[data-testid="stHtml"]:has(.app-topbar) {
            height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: visible !important;
        }
        .app-topbar {
            position: fixed;
            top: 0;
            left: 0;
            right: 0;
            height: 62px;
            z-index: 999980;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 14px;
            padding: 0 226px 0 60px;
            background: linear-gradient(180deg, rgba(242, 240, 233, 0.92) 0%, rgba(235, 232, 223, 0.85) 100%);
            backdrop-filter: blur(14px) saturate(145%);
            -webkit-backdrop-filter: blur(14px) saturate(145%);
            border-bottom: 1px solid rgba(29, 31, 35, 0.11);
            box-shadow: 0 6px 22px rgba(29, 31, 35, 0.055), inset 0 -1px 0 rgba(255, 255, 255, 0.55);
            box-sizing: border-box;
            will-change: left;
            transition: left 280ms cubic-bezier(0.22, 1, 0.36, 1),
                        padding-left 280ms cubic-bezier(0.22, 1, 0.36, 1) !important;
        }
        .app-topbar::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 2.5px;
            background: linear-gradient(90deg, #23262B 0%, #C27D0E 52%, rgba(194, 125, 14, 0.18) 100%);
        }
        /* Streamlit 1.67 używa data-collapsed="false" na otwartym sidebarze — przesuwa CAŁY górny pasek w prawo! */
        @media (min-width: 960px) {
            .stApp:has(section[data-testid="stSidebar"][data-collapsed="false"]) .app-topbar,
            [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][data-collapsed="false"]) .app-topbar,
            .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) .app-topbar,
            [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"]) .app-topbar {
                left: 268px !important;
                padding-left: 22px !important;
            }
        }
        .tb-left {
            display: flex;
            align-items: center;
            gap: 11px;
            min-width: 0;
            flex: 1 1 auto;
        }
        .tb-brand-mark {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            background: linear-gradient(140deg, #23262B 0%, #343840 100%);
            border: 1px solid rgba(194, 125, 14, 0.72);
            box-shadow: 0 4px 12px rgba(29, 31, 35, 0.13), inset 0 1px 0 rgba(255, 255, 255, 0.16);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            color: #F5F4EE;
            font-family: var(--sw-mono);
            font-size: 0.78rem;
            font-weight: 900;
            letter-spacing: -0.02em;
            flex-shrink: 0;
        }
        .tb-brand-text {
            display: flex;
            flex-direction: column;
            min-width: 0;
        }
        .tb-title-row {
            display: flex;
            align-items: center;
            gap: 9px;
            min-width: 0;
            flex-wrap: nowrap;
        }
        .tb-title {
            font-size: 1.06rem;
            font-weight: 900;
            letter-spacing: -0.03em;
            color: #1D1F23;
            text-transform: uppercase;
            white-space: nowrap;
            line-height: 1.1;
        }
        .tb-gold-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            margin-left: 4px;
            border-radius: 2px;
            background: #C27D0E;
            border: 1px solid #23262B;
            vertical-align: 1px;
        }
        .tb-divider {
            width: 1px;
            height: 16px;
            background: rgba(29, 31, 35, 0.18);
            flex-shrink: 0;
        }
        .tb-seg-pill {
            display: inline-flex;
            align-items: center;
            padding: 2px 10px;
            border-radius: 999px;
            background: rgba(35, 38, 43, 0.92);
            color: #F5F4EE;
            border: 1px solid rgba(194, 125, 14, 0.70);
            font-family: var(--sw-mono);
            font-size: 0.66rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            white-space: nowrap;
            flex-shrink: 0;
        }
        .tb-sub {
            font-size: 0.75rem;
            color: #5B6068;
            font-weight: 500;
            margin-top: 2px;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .tb-right {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-shrink: 0;
        }
        .tb-chip {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 4px 11px;
            border-radius: 999px;
            background: rgba(246, 245, 239, 0.85);
            border: 1px solid rgba(29, 31, 35, 0.14);
            box-shadow: 0 2px 8px rgba(29, 31, 35, 0.04), inset 0 1px 0 rgba(255, 255, 255, 0.70);
            color: #1D1F23;
            font-family: var(--sw-mono);
            font-size: 0.70rem;
            font-weight: 750;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }
        .tb-chip-txt {
            max-width: 220px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            display: inline-block;
        }
        .tb-chip .sw-ico { width: 11px; height: 11px; }
        .tb-chip.alert {
            background: rgba(248, 234, 236, 0.92);
            border-color: rgba(180, 35, 60, 0.34);
            color: #9C1C32;
        }
        .tb-dot-red {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            background: #B4233C;
            box-shadow: 0 0 6px rgba(180, 35, 60, 0.45);
            flex-shrink: 0;
        }
        @media (max-width: 820px) {
            .app-topbar { padding: 0 184px 0 54px; }
            .tb-sub, .tb-divider { display: none; }
            .tb-title { font-size: 0.92rem; }
            .tb-chip { padding: 3px 8px; font-size: 0.64rem; }
            .tb-chip-txt { max-width: 110px; }
        }
        /* Przycisk profilu (Zaloguj / Utwórz profil lub @login) osadzony w prawym górnym rogu paska */
        div.st-key-topbar_profile_dock {
            position: fixed !important;
            top: 15px !important;
            right: 16px !important;
            z-index: 999995 !important;
            width: auto !important;
            margin: 0 !important;
            padding: 0 !important;
            pointer-events: auto !important;
        }
        div.st-key-topbar_profile_dock > div[data-testid="stVerticalBlock"],
        div.st-key-topbar_profile_dock [data-testid="stElementContainer"],
        div.st-key-topbar_profile_dock .stButton,
        div.st-key-topbar_profile_dock [data-testid="stTooltipHoverTarget"] {
            width: auto !important;
            min-width: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            gap: 0 !important;
        }
        div.st-key-topbar_profile_dock button {
            height: 32px !important;
            min-height: 32px !important;
            padding: 0 13px !important;
            border-radius: 999px !important;
            font-family: var(--sw-mono) !important;
            font-size: 0.70rem !important;
            font-weight: 750 !important;
            letter-spacing: 0.03em !important;
            text-transform: uppercase !important;
            white-space: nowrap !important;
            max-width: 202px !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            transition: transform 140ms ease, box-shadow 160ms ease, border-color 160ms ease !important;
        }
        div.st-key-topbar_profile_dock button[kind="primary"] {
            background: linear-gradient(140deg, #23262B 0%, #343840 100%) !important;
            color: #F5F4EE !important;
            border: 1px solid rgba(194, 125, 14, 0.72) !important;
            box-shadow: 0 3px 10px rgba(29, 31, 35, 0.14), inset 0 1px 0 rgba(255, 255, 255, 0.14) !important;
        }
        div.st-key-topbar_profile_dock button[kind="primary"]:hover {
            background: linear-gradient(140deg, #181A1E 0%, #2C3038 100%) !important;
            border-color: #D48806 !important;
            box-shadow: 0 5px 14px rgba(194, 125, 14, 0.24) !important;
            transform: translateY(-1px) !important;
        }
        div.st-key-topbar_profile_dock button[kind="secondary"] {
            background: rgba(249, 248, 242, 0.94) !important;
            color: #1D1F23 !important;
            border: 1px solid rgba(194, 125, 14, 0.55) !important;
            box-shadow: 0 2px 8px rgba(29, 31, 35, 0.06), inset 0 1px 0 rgba(255, 255, 255, 0.80) !important;
        }
        div.st-key-topbar_profile_dock button[kind="secondary"]:hover {
            background: #FFFFFF !important;
            border-color: #C27D0E !important;
            box-shadow: 0 4px 12px rgba(194, 125, 14, 0.18) !important;
            transform: translateY(-1px) !important;
        }
        div.st-key-topbar_profile_dock button p {
            font-size: 0.70rem !important;
            font-weight: 750 !important;
            line-height: 1 !important;
            margin: 0 !important;
        }
        @media (max-width: 820px) {
            div.st-key-topbar_profile_dock { top: 16px !important; right: 10px !important; }
            div.st-key-topbar_profile_dock button {
                height: 30px !important;
                min-height: 30px !important;
                padding: 0 10px !important;
                font-size: 0.64rem !important;
                max-width: 166px !important;
            }
            div.st-key-topbar_profile_dock button p { font-size: 0.64rem !important; }
        }
    """
    st.markdown(css_core + "\n" + """

        /* =====================================================================
           WARIANT 2: PŁYWAJĄCA PIONOWA KAPSUŁA LIQUID GLASS PO LEWEJ STRONIE
           W spoczynku: wąska (~58 px) wyspa z samymi wyśrodkowanymi ikonami
           Po najechaniu: płynnie wysuwa pełne nazwy modułów po prawej stronie ikon
           (w jasnej kolorystyce aplikacji, wyraźnie oddzielona od panelu sterowania)
           ===================================================================== */
        @keyframes dockLabelReveal {
            from { opacity: 0; transform: translateX(-5px); }
            to   { opacity: 1; transform: translateX(0); }
        }
        div.st-key-floating_glass_dock {
            position: fixed !important;
            left: 14px !important;
            top: calc(50% + 28px) !important;
            transform: translateY(-50%) !important;
            z-index: 100001 !important;
            width: 58px !important;
            min-width: 58px !important;
            max-width: 58px !important;
            max-height: calc(100vh - 96px) !important;
            padding: 8px 6px !important;
            border-radius: 28px !important;
            background: linear-gradient(168deg, rgba(246, 245, 239, 0.90) 0%, rgba(235, 233, 225, 0.80) 100%) !important;
            backdrop-filter: blur(24px) saturate(160%) !important;
            -webkit-backdrop-filter: blur(24px) saturate(160%) !important;
            border: 1px solid rgba(255, 255, 255, 0.74) !important;
            box-shadow:
                0 12px 32px rgba(29, 31, 35, 0.10),
                0 3px 10px rgba(29, 31, 35, 0.055),
                0 0 0 1px rgba(29, 31, 35, 0.10),
                inset 0 1.5px 1px rgba(255, 255, 255, 0.78),
                inset 0 -1px 1px rgba(194, 125, 14, 0.12) !important;
            overflow-x: hidden !important;
            overflow-y: auto !important;
            scrollbar-width: none !important;
            transition: width 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        min-width 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        max-width 0.24s cubic-bezier(0.22, 1, 0.36, 1),
                        left 280ms cubic-bezier(0.22, 1, 0.36, 1),
                        padding 0.22s ease,
                        box-shadow 0.22s ease !important;
        }
        div.st-key-floating_glass_dock::-webkit-scrollbar { display: none !important; }
        /* Gdy lewy panel sterowania portfelem jest otwarty (desktop >= 960px), wyspa przesuwa się obok niego (Streamlit 1.67 data-collapsed="false") */
        @media (min-width: 960px) {
            .stApp:has(section[data-testid="stSidebar"][data-collapsed="false"]) div.st-key-floating_glass_dock,
            [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][data-collapsed="false"]) div.st-key-floating_glass_dock,
            .stApp:has(section[data-testid="stSidebar"][aria-expanded="true"]) div.st-key-floating_glass_dock,
            [data-testid="stAppViewContainer"]:has(section[data-testid="stSidebar"][aria-expanded="true"]) div.st-key-floating_glass_dock {
                left: 280px !important;
            }
        }
        div.st-key-floating_glass_dock:hover,
        div.st-key-floating_glass_dock:has(button:focus-visible) {
            width: 214px !important;
            min-width: 214px !important;
            max-width: 214px !important;
            padding: 9px 8px !important;
            box-shadow:
                0 20px 48px rgba(17, 17, 17, 0.16),
                0 4px 14px rgba(17, 17, 17, 0.08),
                0 0 0 1px rgba(17, 17, 17, 0.12),
                inset 0 1.5px 1px rgba(255, 255, 255, 0.98) !important;
        }
        div.st-key-floating_glass_dock [data-testid="stVerticalBlock"] {
            display: flex !important;
            flex-direction: column !important;
            gap: 4px !important;
            width: 100% !important;
        }
        div.st-key-floating_glass_dock [data-testid="stElementContainer"],
        div.st-key-floating_glass_dock div[class*="st-key-nav_"],
        div.st-key-floating_glass_dock .stButton {
            width: 100% !important;
            margin: 0 !important;
        }

        /* Przyciski w pionowej wyspie Liquid Glass — w spoczynku idealnie wyśrodkowana ikona 44x38 */
        div.st-key-floating_glass_dock button {
            position: relative !important;
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 0 !important;
            width: 44px !important;
            min-width: 44px !important;
            height: 38px !important;
            min-height: 38px !important;
            margin: 0 auto !important;
            padding: 0 !important;
            border-radius: 19px !important;
            background: transparent !important;
            border: 1px solid transparent !important;
            box-shadow: none !important;
            color: #3F3F46 !important;
            transition: background 0.16s ease, border-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease, padding 0.2s ease, width 0.2s ease !important;
            transform: none !important;
        }
        /* Wewnętrzny kontener przycisku Streamlit — zawsze idealna linia pozioma bez krzywienia ikon */
        div.st-key-floating_glass_dock button > div:not([data-testid="stMarkdownContainer"]),
        div.st-key-floating_glass_dock button > span:has([data-testid="stMarkdownContainer"]) {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: center !important;
            gap: 0 !important;
            width: 100% !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        /* Kontener samej ikony: stałe 22x22 px, zero nadmiarowych marginesów */
        div.st-key-floating_glass_dock button span:has(> [data-testid="stIconMaterial"]),
        div.st-key-floating_glass_dock button [data-testid="stIconMaterial"] {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            width: 22px !important;
            min-width: 22px !important;
            height: 22px !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1 !important;
            flex-shrink: 0 !important;
        }
        div.st-key-floating_glass_dock button [data-testid="stIconMaterial"] {
            font-size: 1.22rem !important;
            color: #3F3F46 !important;
            transition: color 0.16s ease !important;
        }
        /* W spoczynku całkowicie wyłączamy etykietę (0 px wpływu na wycentrowanie ikony!) */
        div.st-key-floating_glass_dock button [data-testid="stMarkdownContainer"] {
            display: none !important;
            margin: 0 !important;
            padding: 0 !important;
        }
        div.st-key-floating_glass_dock button [data-testid="stMarkdownContainer"] p {
            font-size: 0.84rem !important;
            font-weight: 700 !important;
            line-height: 1.35 !important;
            white-space: nowrap !important;
            margin: 0 !important;
            padding: 0 !important;
            color: #18181B !important;
            text-align: left !important;
        }

        /* Aktywny moduł: podniesiona kapsuła w klimacie Swiss Soft (#111111 + złota krawędź #D48806 + czysta biel) */
        div.st-key-floating_glass_dock button[kind="primary"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"] {
            background: linear-gradient(135deg, rgba(17, 17, 20, 0.93) 0%, rgba(36, 36, 42, 0.88) 100%) !important;
            border: 1px solid rgba(212, 136, 6, 0.78) !important;
            color: #FFFFFF !important;
            box-shadow:
                0 6px 16px rgba(17, 17, 17, 0.22),
                0 0 12px rgba(212, 136, 6, 0.18),
                inset 0 1px 0 rgba(255, 255, 255, 0.20) !important;
        }
        div.st-key-floating_glass_dock button[kind="primary"] [data-testid="stIconMaterial"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"],
        div.st-key-floating_glass_dock button[kind="primary"] [data-testid="stMarkdownContainer"] p,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"] [data-testid="stMarkdownContainer"] p {
            color: #FFFFFF !important;
            font-weight: 800 !important;
        }

        /* Po najechaniu na pionową wyspę: równa kolumna ikon po lewej + pełne nazwy po prawej bez ucinania */
        div.st-key-floating_glass_dock:hover button,
        div.st-key-floating_glass_dock:has(button:focus-visible) button {
            width: 100% !important;
            min-width: 0 !important;
            height: 40px !important;
            min-height: 40px !important;
            padding: 0 12px !important;
            justify-content: flex-start !important;
            gap: 11px !important;
        }
        div.st-key-floating_glass_dock:hover button > div:not([data-testid="stMarkdownContainer"]),
        div.st-key-floating_glass_dock:hover button > span:has([data-testid="stMarkdownContainer"]),
        div.st-key-floating_glass_dock:has(button:focus-visible) button > div:not([data-testid="stMarkdownContainer"]) {
            justify-content: flex-start !important;
            gap: 11px !important;
        }
        div.st-key-floating_glass_dock:hover button [data-testid="stMarkdownContainer"],
        div.st-key-floating_glass_dock:has(button:focus-visible) button [data-testid="stMarkdownContainer"] {
            display: block !important;
            overflow: visible !important;
            animation: dockLabelReveal 0.20s ease forwards;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover {
            background: rgba(212, 136, 6, 0.12) !important;
            border-color: rgba(212, 136, 6, 0.38) !important;
            color: #0A0A0A !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.72) !important;
            transform: none !important;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover [data-testid="stIconMaterial"],
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover [data-testid="stIconMaterial"] {
            color: #A66A00 !important;
        }
        div.st-key-floating_glass_dock button[kind="secondary"]:hover [data-testid="stMarkdownContainer"] p,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-secondary"]:hover [data-testid="stMarkdownContainer"] p {
            color: #0A0A0A !important;
        }
        div.st-key-floating_glass_dock button[kind="primary"]:hover,
        div.st-key-floating_glass_dock button[data-testid="stBaseButton-primary"]:hover {
            background: linear-gradient(135deg, #18181B 0%, #2B2B30 100%) !important;
            border-color: #D48806 !important;
            transform: none !important;
        }

        /* =====================================================================
           SZKLANY NAGŁÓWEK APLIKACJI (JASNA KOLORYSTYKA SWISS SOFT + GLASS)
           ===================================================================== */
        .app-hero {
            position: relative;
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 12px;
            padding: 15px 20px;
            margin-bottom: 1.05rem;
            background: linear-gradient(145deg, rgba(255, 255, 255, 0.86) 0%, rgba(255, 255, 255, 0.68) 100%);
            backdrop-filter: blur(20px) saturate(165%);
            -webkit-backdrop-filter: blur(20px) saturate(165%);
            border: 1px solid rgba(255, 255, 255, 0.90);
            border-radius: 16px;
            box-shadow: 0 10px 28px rgba(17, 17, 17, 0.06), 0 0 0 1px rgba(17, 17, 17, 0.09), inset 0 1px 0 rgba(255, 255, 255, 0.96);
            overflow: hidden;
        }
        .app-hero::before {
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #111111 0%, #D48806 55%, rgba(212, 136, 6, 0.25) 100%);
        }
        .app-hero-kicker {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 700;
            color: var(--sw-muted);
            margin-bottom: 5px;
        }
        .seg-pill {
            display: inline-flex;
            align-items: center;
            padding: 2px 9px;
            border-radius: 999px;
            background: #111111;
            color: #FFFFFF;
            border: 1px solid rgba(212, 136, 6, 0.65);
            font-family: var(--sw-mono);
            font-size: 0.67rem;
            font-weight: 800;
            letter-spacing: 0.06em;
            text-transform: uppercase;
        }
        .app-hero-title {
            font-size: 1.82rem;
            font-weight: 900;
            letter-spacing: -0.035em;
            line-height: 1.04;
            color: var(--sw-ink);
            margin: 0;
            text-transform: uppercase;
        }
        .accent-dot {
            display: inline-block;
            width: 0.40em;
            height: 0.40em;
            margin-left: 0.14em;
            border-radius: 4px;
            background: var(--sw-gold);
            border: 1px solid var(--sw-ink);
            vertical-align: baseline;
        }
        .app-hero-sub {
            font-size: 0.89rem;
            color: var(--sw-body);
            margin-top: 5px;
        }
        .status-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
        .status-chip {
            display: inline-flex;
            align-items: center;
            padding: 5px 11px;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(17, 17, 17, 0.16);
            color: var(--sw-ink);
            font-family: var(--sw-mono);
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .status-chip.alert { border-color: rgba(196, 18, 48, 0.42); color: var(--sw-red); background: rgba(255, 241, 243, 0.85); }

        /* Karty KPI — jasne mleczne szkło + wyraźna górna listwa semantyczna */
        .kpi-card {
            position: relative;
            background: linear-gradient(155deg, rgba(255, 255, 255, 0.88) 0%, rgba(255, 255, 255, 0.68) 100%);
            backdrop-filter: blur(18px) saturate(160%);
            -webkit-backdrop-filter: blur(18px) saturate(160%);
            border: 1px solid rgba(255, 255, 255, 0.88);
            border-top: 3px solid var(--sw-ink);
            border-radius: var(--sw-radius);
            padding: 15px 17px;
            height: 100%;
            box-shadow: var(--sw-glass-shadow), 0 0 0 1px rgba(17, 17, 17, 0.08);
            transition: border-color 0.16s ease, box-shadow 0.16s ease, transform 0.16s ease;
        }
        .kpi-card:has(.kpi-sub.good) { border-top-color: var(--sw-green); }
        .kpi-card:has(.kpi-sub.warn) { border-top-color: var(--sw-gold); }
        .kpi-card:has(.kpi-sub.bad) { border-top-color: var(--sw-red); }
        .kpi-card:hover {
            box-shadow: 0 12px 30px rgba(17, 17, 17, 0.10), 0 0 0 1px rgba(17, 17, 17, 0.18), inset 0 1px 0 rgba(255, 255, 255, 0.98);
            transform: translateY(-2px);
            z-index: 600;
        }
        div[data-testid="stColumn"]:has(.kpi-card:hover),
        div[data-testid="column"]:has(.kpi-card:hover),
        div[data-testid="stElementContainer"]:has(.kpi-card:hover),
        div[data-testid="stHtml"]:has(.kpi-card:hover) {
            z-index: 600 !important;
            overflow: visible !important;
        }
        .kpi-header {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 8px;
        }
        .kpi-label {
            font-size: 0.71rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            line-height: 1.3;
            color: var(--sw-muted);
            font-weight: 700;
            min-width: 0;
        }
        .kpi-help {
            position: relative;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 20px;
            height: 20px;
            border-radius: 50%;
            border: 1px solid rgba(17, 17, 17, 0.26);
            background: rgba(255, 255, 255, 0.85);
            color: var(--sw-ink);
            font-size: 0.72rem;
            font-weight: 800;
            cursor: help;
            flex-shrink: 0;
            outline: none;
            transition: background 0.14s ease, color 0.14s ease;
        }
        .kpi-help:hover, .kpi-help:focus {
            background: var(--sw-accent);
            border-color: var(--sw-ink);
            color: var(--sw-accent-fg);
        }
        .kpi-help .kpi-tip {
            visibility: hidden;
            opacity: 0;
            position: absolute;
            top: 27px;
            right: -4px;
            width: 305px;
            max-width: 82vw;
            z-index: 99999;
            background: rgba(255, 255, 255, 0.94);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(17, 17, 17, 0.18);
            border-left: 4px solid var(--sw-gold);
            border-radius: 12px;
            padding: 11px 13px;
            color: var(--sw-body);
            font-family: Inter, "Segoe UI", Arial, sans-serif;
            font-size: 0.81rem;
            font-weight: 400;
            text-transform: none;
            letter-spacing: 0;
            line-height: 1.48;
            text-align: left;
            box-shadow: 0 14px 36px rgba(17, 17, 17, 0.16);
            transition: opacity 0.12s ease;
            pointer-events: none;
        }
        .kpi-help:hover .kpi-tip,
        .kpi-help:focus .kpi-tip {
            visibility: visible;
            opacity: 1;
        }
        .kpi-tip-sec { padding: 6px 0; border-bottom: 1px solid rgba(17, 17, 17, 0.08); }
        .kpi-tip-sec:first-child { padding-top: 0; }
        .kpi-tip-sec:last-child { border-bottom: none; padding-bottom: 0; }
        .kpi-tip-head { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 4px; }
        .kpi-tip-tag {
            background: var(--sw-ink);
            color: #FFFFFF;
            border-left: 3px solid var(--sw-gold);
            border-radius: 5px;
            font-family: var(--sw-mono);
            font-size: 0.65rem;
            font-weight: 800;
            padding: 1px 6px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-tip-title { font-size: 0.83rem; font-weight: 800; color: var(--sw-ink); }
        .kpi-tip-desc { font-size: 0.79rem; color: var(--sw-body); margin-bottom: 5px; }
        .kpi-tip-ranges { display: flex; flex-direction: column; gap: 3px; }
        .kpi-tip-rng { display: flex; align-items: baseline; gap: 6px; font-size: 0.75rem; line-height: 1.35; }
        .kpi-tip-rng-val {
            font-family: var(--sw-mono);
            font-weight: 800;
            padding: 1px 6px;
            border-radius: 5px;
            border-left: 3px solid currentColor;
            background: var(--sw-surface-alt);
            white-space: nowrap;
        }
        .kpi-tip-rng.good .kpi-tip-rng-val { color: #075C2E; background: rgba(10, 122, 62, 0.11); }
        .kpi-tip-rng.bad .kpi-tip-rng-val { color: #9E0B24; background: rgba(196, 18, 48, 0.10); }
        .kpi-tip-rng.warn .kpi-tip-rng-val,
        .kpi-tip-rng.gold .kpi-tip-rng-val { color: #7A4B00; background: rgba(212, 136, 6, 0.14); }
        .kpi-tip-rng.neutral .kpi-tip-rng-val { color: #18181B; background: #EFEFEA; }

        /* Natywne dymki (?) Streamlit w estetyce jasnego szkła */
        div[data-testid="stTooltipContent"],
        div[data-baseweb="tooltip"] > div {
            background: rgba(255, 255, 255, 0.94) !important;
            backdrop-filter: blur(18px) !important;
            color: var(--sw-body) !important;
            border: 1px solid rgba(17, 17, 17, 0.18) !important;
            border-left: 4px solid var(--sw-gold) !important;
            border-radius: 12px !important;
            box-shadow: 0 12px 30px rgba(17, 17, 17, 0.14) !important;
            max-width: 350px !important;
            padding: 10px 12px !important;
            font-size: 0.82rem !important;
            line-height: 1.5 !important;
        }
        div[data-testid="stTooltipContent"] strong { color: var(--sw-ink) !important; }
        div[data-testid="stTooltipContent"] ul { margin: 6px 0 2px 0 !important; padding-left: 16px !important; }
        div[data-testid="stTooltipContent"] li { margin: 2px 0 !important; }

        /* Pływający pasek akcji AI w prawym dolnym rogu: Streszczenie AI (aktualny ekran) + Zapytaj Agenta AI */
        div.st-key-floating_ai_dock {
            position: fixed !important;
            right: 20px !important;
            bottom: 18px !important;
            z-index: 100000 !important;
            width: auto !important;
            max-width: calc(100vw - 96px) !important;
            pointer-events: auto !important;
        }
        div.st-key-floating_ai_dock > div[data-testid="stVerticalBlock"] {
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            justify-content: flex-end !important;
            flex-wrap: nowrap !important;
            gap: 10px !important;
            width: auto !important;
        }
        div.st-key-floating_ai_dock [data-testid="stElementContainer"],
        div.st-key-floating_ai_dock div.st-key-floating_ai_summary_btn,
        div.st-key-floating_ai_dock div.st-key-floating_ai_chat_btn,
        div.st-key-floating_ai_dock .stButton,
        div.st-key-floating_ai_dock [data-testid="stTooltipHoverTarget"] {
            position: static !important;
            width: auto !important;
            min-width: 0 !important;
            margin: 0 !important;
            flex: 0 0 auto !important;
        }
        div.st-key-floating_ai_summary_btn button {
            background: linear-gradient(135deg, rgba(249, 248, 242, 0.94) 0%, rgba(235, 232, 222, 0.90) 100%) !important;
            backdrop-filter: blur(18px) saturate(150%) !important;
            -webkit-backdrop-filter: blur(18px) saturate(150%) !important;
            color: #1D1F23 !important;
            border: 1px solid rgba(194, 125, 14, 0.72) !important;
            border-radius: 999px !important;
            box-shadow: 0 10px 26px rgba(29, 31, 35, 0.13), inset 0 1px 0 rgba(255, 255, 255, 0.88) !important;
            padding: 0.54rem 1.08rem !important;
            font-size: 0.82rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.01em !important;
            white-space: nowrap !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease, background 0.18s ease !important;
        }
        div.st-key-floating_ai_summary_btn button [data-testid="stIconMaterial"] {
            color: #B5730A !important;
        }
        div.st-key-floating_ai_summary_btn button:hover {
            background: linear-gradient(135deg, rgba(255, 252, 242, 0.98) 0%, rgba(244, 238, 222, 0.96) 100%) !important;
            border-color: #C27D0E !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 14px 30px rgba(29, 31, 35, 0.17), 0 0 14px rgba(194, 125, 14, 0.24) !important;
        }
        div.st-key-floating_ai_chat_btn button {
            background: linear-gradient(135deg, rgba(29, 31, 35, 0.93) 0%, rgba(46, 50, 58, 0.91) 100%) !important;
            backdrop-filter: blur(18px) !important;
            -webkit-backdrop-filter: blur(18px) !important;
            color: #F5F4EE !important;
            border: 1px solid rgba(194, 125, 14, 0.72) !important;
            border-radius: 999px !important;
            box-shadow: 0 10px 28px rgba(29, 31, 35, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.18) !important;
            padding: 0.54rem 1.12rem !important;
            font-size: 0.83rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.015em !important;
            white-space: nowrap !important;
            transition: transform 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease, background 0.18s ease !important;
        }
        div.st-key-floating_ai_chat_btn button:hover {
            background: #1D1F23 !important;
            border-color: #E5A93B !important;
            transform: translateY(-2px) !important;
            box-shadow: 0 14px 32px rgba(29, 31, 35, 0.30), 0 0 16px rgba(194, 125, 14, 0.28) !important;
        }
        @media (max-width: 720px) {
            div.st-key-floating_ai_dock { right: 12px !important; bottom: 12px !important; }
            div.st-key-floating_ai_dock > div[data-testid="stVerticalBlock"] { gap: 6px !important; }
            div.st-key-floating_ai_summary_btn button,
            div.st-key-floating_ai_chat_btn button {
                padding: 0.46rem 0.82rem !important;
                font-size: 0.76rem !important;
            }
        }

        /* Karta zakresu w oknie „Streszczenie AI” — jasno pokazuje, co dokładnie streszcza teraz Agent */
        .ai-summary-scope-banner {
            background: linear-gradient(155deg, rgba(250, 249, 244, 0.92) 0%, rgba(238, 235, 226, 0.86) 100%);
            border: 1px solid rgba(29, 31, 35, 0.12);
            border-left: 4px solid #C27D0E;
            border-radius: 12px;
            padding: 12px 15px;
            margin-bottom: 14px;
            box-shadow: 0 4px 14px rgba(29, 31, 35, 0.05);
        }
        .ai-scope-kicker {
            display: flex;
            align-items: center;
            gap: 7px;
            font-family: var(--sw-mono);
            font-size: 0.68rem;
            font-weight: 800;
            letter-spacing: 0.09em;
            color: #915906;
            margin-bottom: 4px;
        }
        .ai-scope-dot {
            width: 7px;
            height: 7px;
            border-radius: 2px;
            background: #C27D0E;
            flex-shrink: 0;
        }
        .ai-scope-title {
            font-size: 1.02rem;
            font-weight: 800;
            color: #1D1F23;
            margin-bottom: 3px;
        }
        .ai-scope-desc {
            font-size: 0.86rem;
            color: #464B54;
            line-height: 1.46;
        }

        /* Karta tożsamości Agenta w oknie czatu */
        .chat-agent-banner {
            display: flex;
            align-items: center;
            gap: 12px;
            background: rgba(255, 255, 255, 0.80);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(17, 17, 17, 0.14);
            border-left: 5px solid var(--sw-gold);
            border-radius: 12px;
            padding: 11px 14px;
            margin-bottom: 12px;
        }
        .chat-agent-avatar {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: var(--sw-ink);
            color: #FFFFFF;
            border: 1px solid rgba(212, 136, 6, 0.65);
            flex-shrink: 0;
        }
        .chat-agent-avatar .sw-ico { width: 20px; height: 20px; }
        .chat-agent-name {
            font-size: 0.92rem;
            font-weight: 900;
            color: var(--sw-ink);
            letter-spacing: -0.01em;
            text-transform: uppercase;
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .chat-live-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            border-radius: 999px;
            background: rgba(10, 122, 62, 0.12);
            color: #075C2E;
            border: 1px solid rgba(10, 122, 62, 0.45);
            font-family: var(--sw-mono);
            font-size: 0.66rem;
            font-weight: 800;
            padding: 1px 8px;
            letter-spacing: 0.05em;
        }
        .chat-live-dot { width: 6px; height: 6px; background: #0A7A3E; border-radius: 50%; display: inline-block; }
        .chat-agent-desc { font-size: 0.81rem; color: var(--sw-muted); margin-top: 3px; line-height: 1.4; }
        .kpi-value {
            font-family: var(--sw-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.42rem;
            font-weight: 800;
            color: var(--sw-ink);
            line-height: 1.18;
            letter-spacing: -0.02em;
            overflow-wrap: anywhere;
        }
        .kpi-sub {
            font-family: var(--sw-mono);
            font-size: 0.81rem;
            font-weight: 600;
            color: var(--sw-muted);
            margin-top: 6px;
        }
        .kpi-sub.good { color: var(--sw-green); }
        .kpi-sub.warn { color: var(--sw-amber); }
        .kpi-sub.bad { color: var(--sw-red); }

        /* Nagłówki sekcji */
        .section-title {
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 1.06rem;
            font-weight: 800;
            letter-spacing: -0.015em;
            color: var(--sw-ink);
            margin: 0.75rem 0 0.28rem 0;
        }
        .section-title::before {
            content: "";
            width: 10px;
            height: 10px;
            border-radius: 3px;
            background: var(--sw-gold);
            border: 1px solid var(--sw-ink);
            flex-shrink: 0;
        }
        .section-caption { font-size: 0.87rem; color: var(--sw-muted); margin-bottom: 1.0rem; line-height: 1.5; }

        /* Etykiety (rekomendacje, statusy) */
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 2px 9px;
            border: 1px solid currentColor;
            border-left-width: 4px;
            border-radius: 7px;
            background: rgba(255, 255, 255, 0.82);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            vertical-align: middle;
        }
        .pill-override { color: var(--sw-red); background: rgba(255, 241, 243, 0.90); margin-left: 6px; }
        .pill-gemini {
            background: var(--sw-accent);
            color: var(--sw-accent-fg);
            border: 1px solid var(--sw-ink);
            border-left: 4px solid var(--sw-gold);
            margin-left: 6px;
        }
        .pill-soft { color: var(--sw-body); border: 1px solid var(--sw-hair-strong); font-weight: 650; margin-left: 6px; }

        /* Komentarz Gemini */
        .gemini-summary-box {
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-left: 5px solid var(--sw-gold);
            border-radius: 13px;
            box-shadow: var(--sw-glass-shadow);
            padding: 14px 18px;
            margin: 14px 0 6px 0;
            line-height: 1.6;
            color: var(--sw-ink);
            font-size: 0.92rem;
        }
        .gemini-summary-header {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 0.74rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: var(--sw-ink);
            margin-bottom: 6px;
        }

        /* Alerty — szklane karty z kolorową listwą */
        .alert-strip {
            padding: 12px 16px;
            border: 1px solid rgba(17, 17, 17, 0.13);
            border-left: 5px solid var(--sw-red);
            border-radius: 12px;
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(14px);
            box-shadow: var(--sw-glass-shadow);
            margin-bottom: 10px;
            line-height: 1.5;
        }
        .alert-strip.warning { border-left-color: var(--sw-gold); }
        .alert-strip.opportunity { border-left-color: var(--sw-green); }
        .alert-title {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 0.82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--sw-ink);
            margin-bottom: 6px;
        }
        .alert-line { font-size: 0.88rem; color: var(--sw-body); margin: 3px 0; }

        /* Uzasadnienie rekomendacji */
        .rationale-box {
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(17, 17, 17, 0.11);
            border-radius: 12px;
            padding: 13px 16px;
            margin: 10px 0 12px 0;
        }
        .rationale-box.override {
            border-color: rgba(196, 18, 48, 0.42);
            border-left-width: 4px;
            background: rgba(255, 248, 249, 0.86);
        }
        .rationale-row {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 7px 0;
            border-bottom: 1px solid rgba(17, 17, 17, 0.08);
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--sw-body);
        }
        .rationale-row:last-child { border-bottom: none; padding-bottom: 0; }
        .rationale-row:first-child { padding-top: 0; }
        .rationale-ico { flex-shrink: 0; margin-top: 3px; display: inline-flex; }
        .rationale-label { font-weight: 800; color: var(--sw-ink); margin-right: 4px; }

        /* Mini-kafelki metryk */
        .mini-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
            gap: 8px;
            margin: 6px 0 12px 0;
        }
        .mini-stat {
            background: rgba(255, 255, 255, 0.72);
            backdrop-filter: blur(12px);
            border: 1px solid rgba(17, 17, 17, 0.11);
            border-top: 2px solid var(--sw-ink);
            border-radius: 10px;
            padding: 8px 11px;
        }
        .mini-stat-lbl { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 700; color: var(--sw-muted); }
        .mini-stat-val { font-family: var(--sw-mono); font-variant-numeric: tabular-nums; font-size: 1.05rem; font-weight: 800; color: var(--sw-ink); margin-top: 3px; }
        .mini-stat-val.good { color: var(--sw-green); }
        .mini-stat-val.warn { color: var(--sw-amber); }
        .mini-stat-val.bad { color: var(--sw-red); }

        /* Wiadomości i Social — szklane karty */
        .news-card {
            background: rgba(255, 255, 255, 0.78);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(17, 17, 17, 0.11);
            border-radius: 13px;
            box-shadow: var(--sw-glass-shadow);
            padding: 13px 16px;
            margin-bottom: 11px;
        }
        .news-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
            padding-bottom: 6px;
            border-bottom: 1px solid rgba(17, 17, 17, 0.08);
        }
        .news-source-wrap { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .news-source { font-size: 0.8rem; font-weight: 800; color: var(--sw-ink); letter-spacing: 0.01em; }
        .news-date { font-family: var(--sw-mono); font-size: 0.75rem; font-weight: 600; color: var(--sw-muted); }
        .news-badges { display: inline-flex; align-items: center; gap: 6px; flex-wrap: wrap; }
        .news-meta { font-size: 0.79rem; color: var(--sw-muted); margin-bottom: 6px; line-height: 1.55; }
        .news-title { display: block; font-size: 0.97rem; font-weight: 800; color: var(--sw-ink) !important; text-decoration: none; line-height: 1.4; }
        .news-title:hover { text-decoration: underline; text-decoration-color: var(--sw-gold); text-decoration-thickness: 3px; }
        .news-summary { font-size: 0.87rem; color: var(--sw-body); margin-top: 7px; line-height: 1.52; }
        .news-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 9px; }
        .news-tag {
            font-family: var(--sw-mono);
            font-size: 0.7rem;
            font-weight: 700;
            color: var(--sw-ink);
            background: rgba(240, 239, 233, 0.85);
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-radius: 6px;
            padding: 1px 7px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Karty słowniczka */
        .gloss-list { display: flex; flex-direction: column; gap: 10px; margin-top: 6px; }
        .gloss-list.compact { gap: 8px; }
        .gloss-card {
            background: rgba(255, 255, 255, 0.82);
            backdrop-filter: blur(14px);
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-left: 4px solid var(--sw-ink);
            border-radius: 12px;
            padding: 12px 14px;
        }
        .gloss-card.compact { padding: 9px 11px; border-left-width: 3px; }
        .gloss-head { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }
        .gloss-head-left { display: inline-flex; align-items: center; gap: 8px; flex-wrap: wrap; }
        .gloss-tag {
            display: inline-block;
            background: var(--sw-ink);
            color: #FFFFFF;
            border-left: 3px solid var(--sw-gold);
            border-radius: 5px;
            font-family: var(--sw-mono);
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            padding: 2px 7px;
            text-transform: uppercase;
        }
        .gloss-title { font-size: 0.94rem; font-weight: 800; color: var(--sw-ink); line-height: 1.3; }
        .gloss-card.compact .gloss-title { font-size: 0.87rem; }
        .gloss-cat {
            font-family: var(--sw-mono);
            font-size: 0.69rem;
            font-weight: 700;
            color: var(--sw-muted);
            background: rgba(240, 239, 233, 0.85);
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-radius: 6px;
            padding: 1px 7px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .gloss-summary { font-size: 0.88rem; line-height: 1.52; color: var(--sw-body); margin-bottom: 8px; }
        .gloss-card.compact .gloss-summary { font-size: 0.82rem; margin-bottom: 6px; }
        .gloss-ranges { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 7px; }
        .gloss-chip {
            display: inline-flex;
            align-items: baseline;
            gap: 6px;
            padding: 3px 8px;
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-left-width: 3px;
            border-radius: 7px;
            background: rgba(255, 255, 255, 0.85);
            font-size: 0.77rem;
            line-height: 1.35;
            color: var(--sw-body);
        }
        .gloss-chip-val { font-family: var(--sw-mono); font-weight: 800; white-space: nowrap; }
        .gloss-chip.good { background: rgba(10, 122, 62, 0.10); border-color: #0A7A3E; color: #075C2E; }
        .gloss-chip.bad { background: rgba(196, 18, 48, 0.09); border-color: #C41230; color: #9E0B24; }
        .gloss-chip.warn { background: rgba(212, 136, 6, 0.13); border-color: #9A5200; color: #7A4B00; }
        .gloss-chip.gold { background: rgba(212, 136, 6, 0.15); border-color: #D48806; color: #7A4B00; }
        .gloss-chip.neutral { background: #EFEFEA; border-color: #71717A; color: #18181B; }
        .gloss-tip { font-size: 0.8rem; line-height: 1.48; color: var(--sw-muted); padding-top: 6px; border-top: 1px dashed rgba(17, 17, 17, 0.16); }
        .gloss-tip strong { color: var(--sw-ink); }
        .glossary-item { padding: 8px 0; border-bottom: 1px solid rgba(17, 17, 17, 0.08); font-size: 0.88rem; line-height: 1.55; color: var(--sw-body); }
        .glossary-item strong { color: var(--sw-ink); }
        .glossary-item:last-child { border-bottom: none; }

        /* Wewnętrzne podzakładki (Streamlit 1.67 React Aria + BaseWeb) — szklana kapsuła */
        .stTabs [data-baseweb="tab-list"],
        div[data-testid="stTabs"] [role="tablist"] {
            gap: 6px !important;
            background: rgba(255, 255, 255, 0.70) !important;
            backdrop-filter: blur(14px);
            padding: 5px !important;
            border-radius: 12px !important;
            border: 1px solid rgba(17, 17, 17, 0.11) !important;
            box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.90) !important;
            margin-bottom: 1.2rem;
            width: fit-content !important;
            max-width: 100% !important;
        }
        .stTabs [data-baseweb="tab"],
        div[data-testid="stTabs"] [data-testid="stTab"],
        div[data-testid="stTabs"] [role="tab"] {
            border-radius: 8px !important;
            padding: 7px 14px !important;
            font-size: 0.855rem;
            font-weight: 650;
            color: var(--sw-muted);
            background: transparent;
            white-space: nowrap;
        }
        .stTabs [data-baseweb="tab"]:hover,
        div[data-testid="stTabs"] [data-testid="stTab"]:hover,
        div[data-testid="stTabs"] [role="tab"]:hover { color: var(--sw-ink); background: rgba(17, 17, 17, 0.06); }
        .stTabs [aria-selected="true"],
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"],
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] {
            color: var(--sw-accent-fg) !important;
            font-weight: 800;
            background: var(--sw-accent) !important;
            box-shadow: 0 3px 10px rgba(17, 17, 17, 0.18);
        }
        .stTabs [aria-selected="true"] *,
        div[data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] *,
        div[data-testid="stTabs"] [role="tab"][aria-selected="true"] * { color: var(--sw-accent-fg) !important; }
        .stTabs [data-baseweb="tab-highlight"],
        .stTabs [data-baseweb="tab-border"],
        div[data-testid="stTabs"] [data-testid="stTab"] > div:last-child:empty,
        div[data-testid="stTabs"] [role="tablist"]::after { display: none !important; }

        /* Expandery — mleczne szkło z lewą listwą i miękkim zaokrągleniem */
        div[data-testid="stExpander"] {
            border: 1px solid rgba(17, 17, 17, 0.12);
            border-left: 4px solid #3F3F46;
            border-radius: 13px;
            background: rgba(255, 255, 255, 0.76);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            margin-bottom: 0.68rem;
            box-shadow: var(--sw-glass-shadow);
            overflow: hidden;
            transition: border-color 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stExpander"]:hover {
            border-color: rgba(17, 17, 17, 0.24);
            border-left-color: var(--sw-gold);
            box-shadow: 0 10px 26px rgba(17, 17, 17, 0.09);
        }
        div[data-testid="stExpander"]:has(details[open]) {
            border-color: rgba(17, 17, 17, 0.24);
            border-left-color: var(--sw-gold);
        }
        div[data-testid="stExpander"] details { border: none !important; }
        div[data-testid="stExpander"] summary {
            color: var(--sw-ink) !important;
            background: rgba(244, 243, 238, 0.65);
            font-weight: 650;
            padding: 0.72rem 1rem !important;
            line-height: 1.5;
            transition: background 0.14s ease;
        }
        div[data-testid="stExpander"] summary:hover { background: rgba(238, 237, 230, 0.85); }
        div[data-testid="stExpander"] details[open] > summary {
            background: rgba(240, 239, 232, 0.85);
            border-bottom: 1px solid rgba(17, 17, 17, 0.09);
        }
        div[data-testid="stExpander"] summary svg { color: var(--sw-ink); opacity: 0.85; }

        /* Zaokrąglone badge'e Markdown */
        span.stMarkdownBadge,
        [data-testid="stMarkdownContainer"] span[style*="border-radius"] {
            border-radius: 7px !important;
            font-weight: 750 !important;
            letter-spacing: 0.03em;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(17, 17, 17, 0.13);
            border-radius: 12px;
            overflow: hidden;
            box-shadow: var(--sw-glass-shadow);
        }
        div[data-testid="stPlotlyChart"],
        div[data-testid="stPlotlyChart"] > div { overflow: hidden !important; }

        /* Mini-podsumowanie i rozwijane szczegóły newsów */
        .news-brief {
            background: rgba(255, 255, 255, 0.80);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(17, 17, 17, 0.13);
            border-left: 5px solid var(--sw-gold);
            border-radius: 13px;
            box-shadow: var(--sw-glass-shadow);
            padding: 12px 15px;
            margin-bottom: 12px;
        }
        .news-brief-top {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            padding-bottom: 8px;
            border-bottom: 1px solid rgba(17, 17, 17, 0.08);
        }
        .news-brief-title { font-size: 0.75rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.08em; color: var(--sw-ink); }
        .news-brief-stats { display: flex; flex-wrap: wrap; gap: 10px; font-family: var(--sw-mono); font-size: 0.78rem; font-weight: 700; }
        .news-brief-highlights { margin-top: 8px; font-size: 0.85rem; line-height: 1.5; color: var(--sw-body); }
        .news-brief-highlights div { margin: 3px 0; }
        .news-details { margin-top: 8px; border-top: 1px dashed rgba(17, 17, 17, 0.16); padding-top: 7px; }
        .news-details summary {
            cursor: pointer;
            font-size: 0.78rem;
            font-weight: 750;
            color: var(--sw-ink);
            text-transform: uppercase;
            letter-spacing: 0.05em;
            list-style: none;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            user-select: none;
        }
        .news-details summary::-webkit-details-marker { display: none; }
        .news-details summary::before { content: "▸"; color: var(--sw-gold); font-size: 0.85rem; transition: transform 0.12s ease; }
        .news-details[open] summary::before { content: "▾"; }
        .news-details summary:hover { text-decoration: underline; text-decoration-color: var(--sw-gold); }
        .news-details-body {
            margin-top: 8px;
            padding: 10px 12px;
            background: rgba(247, 246, 242, 0.85);
            border: 1px solid rgba(17, 17, 17, 0.10);
            border-radius: 10px;
            font-size: 0.86rem;
            line-height: 1.58;
            color: var(--sw-body);
        }
        .news-details-metrics {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 8px;
            padding-top: 7px;
            border-top: 1px solid rgba(17, 17, 17, 0.08);
            font-family: var(--sw-mono);
            font-size: 0.75rem;
            color: var(--sw-muted);
        }
        .news-details-link {
            display: inline-block;
            margin-top: 8px;
            font-size: 0.78rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--sw-ink) !important;
            text-decoration: underline;
            text-decoration-color: var(--sw-gold);
            text-decoration-thickness: 2px;
        }
        .crypto-inline-hdr { display: inline-flex; align-items: center; gap: 8px; vertical-align: middle; }
        .crypto-ico { display: inline-block; vertical-align: middle; flex-shrink: 0; }

        /* Szklane okna dialogowe i popovery */
        div[role="dialog"] {
            background: rgba(252, 251, 248, 0.94) !important;
            backdrop-filter: blur(24px) saturate(165%) !important;
            border: 1px solid rgba(17, 17, 17, 0.16) !important;
            border-radius: 18px !important;
            box-shadow: 0 24px 64px rgba(17, 17, 17, 0.22) !important;
        }
        div[data-testid="stPopoverBody"] {
            background: rgba(255, 255, 255, 0.92) !important;
            backdrop-filter: blur(20px) !important;
            border: 1px solid rgba(17, 17, 17, 0.16) !important;
            border-radius: 14px !important;
            box-shadow: 0 16px 40px rgba(17, 17, 17, 0.16) !important;
        }
        div[data-testid="stMetricValue"] {
            font-family: var(--sw-mono);
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            color: var(--sw-ink) !important;
        }
        div[data-testid="stMetricLabel"] p {
            font-size: 0.76rem !important;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            font-weight: 700;
            color: var(--sw-muted) !important;
        }

        /* Przyciski: jasne szkło z miękkim zaokrągleniem i kontrastowym primary #111111 (także dla przycisków z help=) */
        .stButton button,
        .stFormSubmitButton button,
        .stDownloadButton button,
        div[data-testid="stPopover"] button {
            border-radius: 10px !important;
            border: 1px solid rgba(17, 17, 17, 0.20) !important;
            box-shadow: var(--sw-shadow);
            background: rgba(255, 255, 255, 0.84);
            backdrop-filter: blur(12px);
            color: var(--sw-ink) !important;
            font-weight: 650;
            transition: transform 0.12s ease, box-shadow 0.12s ease, background 0.14s ease, border-color 0.14s ease;
        }
        .stButton button:hover,
        .stFormSubmitButton button:hover,
        .stDownloadButton button:hover,
        div[data-testid="stPopover"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 16px rgba(17, 17, 17, 0.12);
            border-color: var(--sw-ink) !important;
            color: var(--sw-ink) !important;
            background: #FFFFFF;
        }
        .stButton button:active,
        .stFormSubmitButton button:active,
        .stDownloadButton button:active {
            transform: translateY(0);
            box-shadow: none;
        }
        .stButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton button[kind="primaryFormSubmit"],
        .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"],
        .stDownloadButton button[kind="primary"],
        .stDownloadButton button[data-testid="stBaseButton-primary"] {
            background: var(--sw-accent) !important;
            border-color: var(--sw-ink) !important;
            color: var(--sw-accent-fg) !important;
            font-weight: 800 !important;
        }
        .stButton button[kind="primary"]:hover,
        .stButton button[data-testid="stBaseButton-primary"]:hover,
        .stFormSubmitButton button[kind="primaryFormSubmit"]:hover,
        .stFormSubmitButton button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background: var(--sw-accent-hover) !important;
            color: var(--sw-accent-fg) !important;
        }
        .stButton button p,
        .stButton button span,
        .stFormSubmitButton button p,
        .stFormSubmitButton button span,
        .stDownloadButton button p,
        .stDownloadButton button span { color: inherit !important; }

        /* Ramka wykresów Plotly — mleczne szkło bez zmiany geometrii boxa */
        div[data-testid="stPlotlyChart"] {
            background: rgba(255, 255, 255, 0.82);
            backdrop-filter: blur(16px);
            border: 1px solid rgba(17, 17, 17, 0.12) !important;
            border-radius: 14px !important;
            box-shadow: var(--sw-glass-shadow);
            padding: 2px !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }

        /* Kontenery z obramowaniem (st.container(border=True)) w stylu szkła */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(255, 255, 255, 0.72) !important;
            backdrop-filter: blur(16px) !important;
            border-radius: 14px !important;
            border-color: rgba(17, 17, 17, 0.12) !important;
            box-shadow: var(--sw-glass-shadow);
        }

        /* Kontrolki formularzy */
        label[data-baseweb="checkbox"] > span:first-child {
            border-radius: 5px !important;
            border: 1px solid rgba(17, 17, 17, 0.38) !important;
        }
        label[data-baseweb="checkbox"] > span:first-child svg {
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
        }
        /* Listy wyboru (st.radio) — szklane kafelki z wysokim kontrastem */
        div[data-testid="stRadio"] div[role="radiogroup"],
        div[role="radiogroup"] { gap: 8px !important; row-gap: 7px !important; flex-wrap: wrap !important; }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        div[role="radiogroup"] label[data-baseweb="radio"] {
            background: rgba(255, 255, 255, 0.80) !important;
            backdrop-filter: blur(12px) !important;
            border: 1px solid rgba(17, 17, 17, 0.18) !important;
            border-radius: 10px !important;
            padding: 6px 12px !important;
            margin: 0 !important;
            align-items: center !important;
            cursor: pointer !important;
            transition: border-color 0.14s ease, background 0.14s ease, box-shadow 0.14s ease;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:hover,
        div[role="radiogroup"] label[data-baseweb="radio"]:hover {
            border-color: var(--sw-ink) !important;
            background: #FFFFFF !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] p,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] [data-testid="stMarkdownContainer"],
        div[role="radiogroup"] label[data-baseweb="radio"] p {
            color: var(--sw-body) !important;
            font-weight: 650 !important;
            font-size: 0.85rem !important;
            line-height: 1.32 !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div:first-child,
        div[role="radiogroup"] label[data-baseweb="radio"] > div:first-child {
            border: 1.5px solid #3F3F46 !important;
            background: #FFFFFF !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"],
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked),
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) {
            background: var(--sw-accent) !important;
            border: 1px solid var(--sw-ink) !important;
            border-left: 4px solid var(--sw-gold) !important;
            box-shadow: 0 4px 14px rgba(17, 17, 17, 0.18) !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] p,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] span,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] [data-testid="stMarkdownContainer"],
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) p,
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 750 !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div:first-child,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:has(input:checked) > div:first-child,
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-child {
            border-color: var(--sw-gold) !important;
            background: var(--sw-gold) !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div:first-child > div,
        div[role="radiogroup"] label[data-baseweb="radio"]:has(input:checked) > div:first-child > div {
            background: #111111 !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"],
        section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 5px !important; }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] { width: 100% !important; padding: 6px 10px !important; }

        div[data-testid="stSlider"] div[role="slider"] {
            background: var(--sw-gold) !important;
            border: 1.5px solid var(--sw-ink) !important;
            border-radius: 50% !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
            color: var(--sw-ink) !important;
            font-family: var(--sw-mono) !important;
            font-weight: 700 !important;
        }
        div[data-testid="stAlert"] {
            border-radius: 12px !important;
            border: 1px solid rgba(17, 17, 17, 0.14) !important;
            backdrop-filter: blur(12px) !important;
            color: var(--sw-ink) !important;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 12px !important;
            border: 1px solid rgba(17, 17, 17, 0.11);
            background: rgba(255, 255, 255, 0.84);
        }

        /* Panel boczny — płynnie wysuwana szuflada (margin-left 280ms w 100% zsynchronizowana z .app-topbar i dockiem, zero reflow tekstu i zero lagów blur) */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #E9E6DD 0%, #E1DED4 100%) !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
            border-right: 1px solid rgba(29, 31, 35, 0.12) !important;
            box-shadow: 4px 0 20px rgba(29, 31, 35, 0.05) !important;
            z-index: 999985 !important;
        }
        @media (min-width: 960px) {
            section[data-testid="stSidebar"] {
                width: 268px !important;
                min-width: 268px !important;
                max-width: 268px !important;
                flex: 0 0 268px !important;
                top: 0 !important;
                height: 100vh !important;
                transform: none !important;
                will-change: margin-left;
                transition: margin-left 280ms cubic-bezier(0.22, 1, 0.36, 1),
                            box-shadow 280ms cubic-bezier(0.22, 1, 0.36, 1),
                            border-color 280ms cubic-bezier(0.22, 1, 0.36, 1) !important;
            }
            section[data-testid="stSidebar"][data-collapsed="false"],
            section[data-testid="stSidebar"][aria-expanded="true"] {
                margin-left: 0px !important;
                pointer-events: auto !important;
            }
            section[data-testid="stSidebar"][data-collapsed="true"],
            section[data-testid="stSidebar"][aria-expanded="false"] {
                margin-left: -268px !important;
                box-shadow: none !important;
                border-right-color: transparent !important;
                pointer-events: none !important;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
                width: 268px !important;
                min-width: 268px !important;
                box-sizing: border-box !important;
            }
            section[data-testid="stSidebar"] [data-testid="stSidebarResizeHandle"] {
                display: none !important;
            }
        }
        section[data-testid="stSidebar"] > div:first-child { background: transparent !important; }
        section[data-testid="stSidebar"] h3 {
            text-transform: uppercase;
            letter-spacing: -0.02em;
            font-weight: 900 !important;
        }

        /* Stonowanie powierzchni kart, wykresów, expanderów i kontrolek — Z ZACHOWANIEM kolorowych listew semantycznych */
        div[data-testid="stExpander"],
        div[data-testid="stPlotlyChart"],
        div[data-testid="stVerticalBlockBorderWrapper"],
        div[data-testid="stForm"],
        div[data-testid="stChatMessage"] {
            background: rgba(246, 245, 239, 0.88) !important;
            border-color: rgba(29, 31, 35, 0.12) !important;
        }
        .kpi-card,
        .news-card,
        .news-brief,
        .gloss-card,
        .alert-strip,
        .rationale-box,
        .gemini-summary-box,
        .chat-agent-banner {
            background: rgba(246, 245, 239, 0.90);
        }
        /* Wyraźne, natychmiast czytelne kolory semantyczne na kartach KPI (pozytywne / ostrzeżenie / ryzyko) */
        .kpi-card {
            border: 1px solid rgba(29, 31, 35, 0.12);
            border-top: 3.5px solid var(--sw-gold);
        }
        .kpi-card:has(.kpi-sub.good) {
            border-top: 3.5px solid #146C43 !important;
            background: linear-gradient(180deg, rgba(20, 108, 67, 0.065) 0%, rgba(246, 245, 239, 0.92) 48%) !important;
        }
        .kpi-card:has(.kpi-sub.warn) {
            border-top: 3.5px solid #C27D0E !important;
            background: linear-gradient(180deg, rgba(194, 125, 14, 0.075) 0%, rgba(246, 245, 239, 0.92) 48%) !important;
        }
        .kpi-card:has(.kpi-sub.bad) {
            border-top: 3.5px solid #B4233C !important;
            background: linear-gradient(180deg, rgba(180, 35, 60, 0.065) 0%, rgba(246, 245, 239, 0.92) 48%) !important;
        }
        /* Wyraźne listwy i subtelna poświata na alertach (krytyczne / ostrzegawcze / okazja) */
        .alert-strip {
            border: 1px solid rgba(29, 31, 35, 0.12);
            border-left: 5px solid #B4233C !important;
            background: linear-gradient(90deg, rgba(180, 35, 60, 0.065) 0%, rgba(246, 245, 239, 0.93) 34%) !important;
        }
        .alert-strip.warning {
            border-left: 5px solid #C27D0E !important;
            background: linear-gradient(90deg, rgba(194, 125, 14, 0.08) 0%, rgba(246, 245, 239, 0.93) 34%) !important;
        }
        .alert-strip.opportunity {
            border-left: 5px solid #146C43 !important;
            background: linear-gradient(90deg, rgba(20, 108, 67, 0.065) 0%, rgba(246, 245, 239, 0.93) 34%) !important;
        }
        .news-brief,
        .gloss-card,
        .rationale-box,
        .gemini-summary-box,
        .chat-agent-banner {
            border: 1px solid rgba(29, 31, 35, 0.12);
            border-left: 4px solid var(--sw-gold);
        }
        div[data-testid="stExpander"] summary {
            background: rgba(235, 232, 223, 0.72) !important;
        }
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpander"] details[open] > summary {
            background: rgba(229, 226, 216, 0.88) !important;
        }
        .stButton button,
        .stFormSubmitButton button,
        .stDownloadButton button,
        div[data-testid="stPopover"] button,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        div[role="radiogroup"] label[data-baseweb="radio"] {
            background: rgba(246, 245, 239, 0.88) !important;
        }
        .stButton button:hover,
        .stFormSubmitButton button:hover,
        .stDownloadButton button:hover,
        div[data-testid="stPopover"] button:hover,
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:not([data-selected="true"]):not(:has(input:checked)):hover {
            background: #F9F8F3 !important;
        }
        div[data-testid="stSelectbox"] div:has(> input),
        div[data-testid="stMultiSelect"] div:has(> input),
        div[data-testid="stTextInputRootElement"],
        div[data-testid="stNumberInputContainer"],
        div[data-testid="stTextAreaRootElement"],
        div[data-testid="stDateInputField"] {
            background: #F5F4EE !important;
            border-color: rgba(29, 31, 35, 0.18) !important;
        }
        div[role="dialog"],
        div[data-testid="stPopoverBody"] {
            background: rgba(244, 242, 235, 0.96) !important;
        }
        .stTabs [data-baseweb="tab-list"],
        div[data-testid="stTabs"] [role="tablist"] {
            background: rgba(236, 234, 226, 0.85) !important;
        }
        /* Ukryty pomocniczy iframe (np. reset przewinięcia po przełączeniu zakładki) — 0 px odstępu */
        div[data-testid="stElementContainer"]:has(iframe[height="0"]) {
            height: 0 !important;
            min-height: 0 !important;
            margin: 0 !important;
            padding: 0 !important;
            overflow: hidden !important;
        }
        """ + "\n" + _SVG_ICON_CSS + "\n</style>",
        unsafe_allow_html=True,
    )


def get_help_text(key: str) -> str:
    """
    Zwraca przejrzyście sformatowany opis Markdown dla natywnych tooltipów (?) Streamlit
    (st.metric, column_config, st.checkbox) — z tytułem, krótką definicją i progami.
    """
    item = INDICATOR_HELP.get(key)
    if not item:
        return ""
    title = str(item.get("title") or key)
    summary = str(item.get("summary") or item.get("short") or "")
    ranges = item.get("ranges") or []
    lines = [f"**{title}**", summary]
    if isinstance(ranges, list) and ranges:
        lines.append("")
        for _tone, rng_val, meaning in ranges:
            lines.append(f"- **{rng_val}** — {meaning}")
    tip = str(item.get("tip") or "")
    if tip:
        lines.append("")
        lines.append(f"*W praktyce:* {tip}")
    return "\n".join(lines)


def get_help_short(key: str) -> str:
    """Zwraca zwięzłe 1-zdaniowe objaśnienie wskaźnika (np. pod wykresy)."""
    item = INDICATOR_HELP.get(key)
    if not item:
        return ""
    return str(item.get("summary") or item.get("short") or "")


def render_html_safe(markup: str) -> None:
    """
    Renderuje czysty HTML bez przepuszczania przez parser Markdown CommonMark
    (gwarantuje brak surowych tagów <div>/<a> nawet przy dowolnej treści).
    """
    if hasattr(st, "html"):
        st.html(markup)
    else:
        st.markdown(markup, unsafe_allow_html=True)


def _match_indicator_keys(help_text: str) -> list[str]:
    """Rozpoznaje klucze ze słownika INDICATOR_HELP zawarte w przekazanym tekście pomocy."""
    if not help_text:
        return []
    found: list[str] = []
    for k, info in INDICATOR_HELP.items():
        title = str(info.get("title") or "")
        short = str(info.get("short") or "")
        summary = str(info.get("summary") or "")
        if (title and f"**{title}**" in help_text) or (short and short in help_text) or (summary and summary in help_text):
            found.append(k)
    return found


def _build_kpi_tooltip_html(help_text: str, help_keys: list[str] | None = None) -> str:
    """Buduje ustrukturyzowany, czytelny dymek HTML Swiss Soft dla ikonki (?) na karcie KPI."""
    keys = list(help_keys or []) or _match_indicator_keys(help_text)
    if keys:
        secs: list[str] = []
        for k in keys[:3]:
            info = INDICATOR_HELP.get(k)
            if not info:
                continue
            tag = str(info.get("tag") or k.upper())
            title = str(info.get("title") or k)
            summary = str(info.get("summary") or info.get("short") or "")
            ranges = info.get("ranges") or []
            rng_html = ""
            if isinstance(ranges, list) and ranges:
                r_items = []
                for tone, rng_val, meaning in ranges[:3]:
                    t_cls = tone if tone in {"good", "warn", "bad", "gold", "neutral"} else "neutral"
                    r_items.append(
                        f'<div class="kpi-tip-rng {t_cls}">'
                        f'<span class="kpi-tip-rng-val">{html.escape(str(rng_val))}</span>'
                        f'<span>{html.escape(str(meaning))}</span>'
                        f'</div>'
                    )
                rng_html = f'<div class="kpi-tip-ranges">{"".join(r_items)}</div>'
            secs.append(
                f'<div class="kpi-tip-sec">'
                f'<div class="kpi-tip-head"><span class="kpi-tip-tag">{html.escape(tag)}</span>'
                f'<span class="kpi-tip-title">{html.escape(title)}</span></div>'
                f'<div class="kpi-tip-desc">{html.escape(summary)}</div>'
                f'{rng_html}'
                f'</div>'
            )
        return f'<div class="kpi-tip">{"".join(secs)}</div>'

    # Własny tekst pomocy spoza słownika
    safe = html.escape(help_text).replace("\n", "<br>")
    return f'<div class="kpi-tip"><div class="kpi-tip-desc" style="margin:0;">{safe}</div></div>'


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    tone: str = "neutral",
    help_text: str = "",
    help_keys: list[str] | None = None,
) -> None:
    """Renderuje kartę KPI z natychmiastowym, czytelnie sformatowanym dymkiem (?) Swiss Soft."""
    tone_cls = f" {tone}" if tone in {"good", "warn", "bad"} else ""
    help_html = ""
    if help_text or help_keys:
        tip_html = _build_kpi_tooltip_html(help_text, help_keys=help_keys)
        help_html = f'<span class="kpi-help" tabindex="0">?{tip_html}</span>'
    card_html = (
        f'<div class="kpi-card">'
        f'<div class="kpi-header"><span class="kpi-label">{html.escape(label)}</span>{help_html}</div>'
        f'<div class="kpi-value">{html.escape(value)}</div>'
        f'<div class="kpi-sub{tone_cls}">{html.escape(subtitle)}</div>'
        f'</div>'
    )
    render_html_safe(card_html)


def _category_of_key(key: str) -> str:
    """Zwraca czytelną nazwę kategorii słowniczka (bez prefiksu :material/...:) dla danego klucza."""
    for cat_raw, keys in GLOSSARY_CATEGORIES.items():
        if key in keys:
            return re.sub(r":material/[a-z0-9_]+:\s*", "", cat_raw).strip()
    return ""


def _build_glossary_cards_html(
    keys: list[str],
    show_category: bool = False,
    compact: bool = False,
) -> str:
    """Renderuje ustrukturyzowane karty pojęć z chipem kodu, kolorowymi progami i wskazówką."""
    cards: list[str] = []
    c_cls = " compact" if compact else ""
    for k in keys:
        info = INDICATOR_HELP.get(k)
        if not info:
            continue
        tag = str(info.get("tag") or k.upper())
        title = str(info.get("title") or k)
        summary = str(info.get("summary") or info.get("short") or "")
        ranges = info.get("ranges") or []
        tip = str(info.get("tip") or "")

        cat_html = ""
        if show_category:
            cat_lbl = _category_of_key(k)
            if cat_lbl:
                cat_html = f'<span class="gloss-cat">{html.escape(cat_lbl)}</span>'

        ranges_html = ""
        if isinstance(ranges, list) and ranges:
            chips = []
            for tone, rng_val, meaning in ranges:
                t_cls = tone if tone in {"good", "warn", "bad", "gold", "neutral"} else "neutral"
                chips.append(
                    f'<span class="gloss-chip {t_cls}">'
                    f'<span class="gloss-chip-val">{html.escape(str(rng_val))}</span>'
                    f'<span>{html.escape(str(meaning))}</span>'
                    f'</span>'
                )
            ranges_html = f'<div class="gloss-ranges">{"".join(chips)}</div>'

        tip_html = (
            f'<div class="gloss-tip"><strong>W praktyce:</strong> {html.escape(tip)}</div>'
            if (tip and not compact)
            else ""
        )

        cards.append(
            f'<div class="gloss-card{c_cls}">'
            f'<div class="gloss-head">'
            f'<div class="gloss-head-left">'
            f'<span class="gloss-tag">{html.escape(tag)}</span>'
            f'<span class="gloss-title">{html.escape(title)}</span>'
            f'</div>'
            f'{cat_html}'
            f'</div>'
            f'<div class="gloss-summary">{html.escape(summary)}</div>'
            f'{ranges_html}'
            f'{tip_html}'
            f'</div>'
        )
    return f'<div class="gloss-list{c_cls}">{"".join(cards)}</div>' if cards else ""


def render_help_popover(keys: list[str], button_label: str = "Jak czytać te wskaźniki?") -> None:
    """
    Widoczny, ale dyskretny pływający przycisk objaśnień (st.popover) z ustrukturyzowanymi kartami progów.
    """
    with st.popover(button_label, icon=":material/help:"):
        markup = _build_glossary_cards_html(keys, show_category=False, compact=True)
        if markup:
            render_html_safe(markup)


def render_glossary_expander(keys: list[str], title: str = "Jak czytać wskaźniki na tej stronie?") -> None:
    """Zwinięta, niezaśmiecająca ściągawka z ustrukturyzowanymi kartami wskaźników dla danej zakładki."""
    with st.expander(title, expanded=False, icon=":material/menu_book:"):
        markup = _build_glossary_cards_html(keys, show_category=False, compact=False)
        if markup:
            render_html_safe(markup)


def style_signals_dataframe(
    df: pd.DataFrame,
    signal_cols: list[str] | None = None,
    delta_cols: list[str] | None = None,
    bold_cols: list[str] | None = None,
    score_cols: list[str] | None = None,
):
    """
    Koloruje i pogrubia komórki z rekomendacjami (KUP / TRZYMAJ / WSTRZYMAJ SIĘ / SPRZEDAJ),
    statusami HITL, alertami, kluczowymi liczbami, wynikami (-1..+1) oraz zmianami (+/- %).
    Automatycznie dopasowuje kontrast do motywu jasnego i ciemnego.
    """
    if df is None or df.empty:
        return df

    dark = is_dark_theme()

    def _signal_style(val: object) -> str:
        s = str(val or "").upper().strip()
        if s == "OK" or any(k in s for k in ("SILNE KUP", "KUP", "WEJŚCIE", "NA PLUS", "AI WYGRYWA", "POSITIVE", "ZATWIERDZONA", "OPPORTUNITY", "AKTYWNE", "WYBICIE", "SILNA OKAZJA", "SPEŁNIONE")):
            return (
                "background-color: #0D3B2E; color: #6EE7B7; font-weight: 800;"
                if dark
                else "background-color: rgba(10, 122, 62, 0.13); color: #075C2E; font-weight: 800;"
            )
        if any(k in s for k in ("SPRZEDAJ", "BLOKADA", "NA MINUS", "NEGATIVE", "ODRZUCONA", "CRITICAL", "OUTLIER", "NARUSZONE")):
            return (
                "background-color: #421524; color: #FDA4AF; font-weight: 800;"
                if dark
                else "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
            )
        if any(k in s for k in ("WSTRZYMAJ", "OCHRONA", "B&H WYGRYWA", "ODŁOŻONA", "WARNING", "WYPRZEDANIE", "SPADAJĄCY NÓŻ", "PRZEGRZANE", "OSTROŻNIE")):
            return (
                "background-color: #3D290D; color: #FDE68A; font-weight: 800;"
                if dark
                else "background-color: rgba(212, 136, 6, 0.16); color: #7A4B00; font-weight: 800;"
            )
        if any(k in s for k in ("TRZYMAJ", "NEUTRAL", "OCZEKUJE", "WYŁĄCZONE", "NIEAKTYWNE", "OBSERWUJ", "BRAK WYRAŹNEJ")):
            return (
                "background-color: #1E293B; color: #E2E8F0; font-weight: 700;"
                if dark
                else "background-color: #EFEFEA; color: #18181B; font-weight: 700;"
            )
        return ""

    def _delta_style(val: object) -> str:
        s = str(val or "").strip()
        muted_col = "#94A3B8" if dark else "#3F3F46"
        if not s or s == "—":
            return f"color: {muted_col};"
        try:
            num = float(s.replace("%", "").replace("$", "").replace(",", "").replace(" ", ""))
        except Exception:
            return f"color: {muted_col};"
        if num > 0.001:
            return "color: #34D399; font-weight: 800;" if dark else "color: #075C2E; font-weight: 800;"
        if num < -0.001:
            return "color: #FB7185; font-weight: 800;" if dark else "color: #C41230; font-weight: 800;"
        return f"color: {muted_col}; font-weight: 600;"

    def _score_style(val: object) -> str:
        s = str(val or "").strip()
        muted_col = "#94A3B8" if dark else "#3F3F46"
        if not s or s == "—":
            return f"color: {muted_col};"
        try:
            num = float(s.replace("%", "").replace(",", "").replace(" ", ""))
        except Exception:
            return f"color: {muted_col};"
        if num >= 0.12:
            return (
                "background-color: #0D3B2E; color: #6EE7B7; font-weight: 800;"
                if dark
                else "background-color: rgba(10, 122, 62, 0.10); color: #075C2E; font-weight: 800;"
            )
        if num <= -0.12:
            return (
                "background-color: #421524; color: #FDA4AF; font-weight: 800;"
                if dark
                else "background-color: rgba(196, 18, 48, 0.09); color: #9E0B24; font-weight: 800;"
            )
        return "color: #E2E8F0; font-weight: 650;" if dark else "color: #18181B; font-weight: 650;"

    def _bold_style(val: object) -> str:
        return "color: #FFFFFF; font-weight: 800;" if dark else "color: #0A0A0A; font-weight: 800;"

    styler = df.style
    if dark:
        styler = styler.set_properties(**{"background-color": "#121723", "color": "#E2E8F0"})
    valid_sig = [c for c in (signal_cols or []) if c in df.columns]
    valid_delta = [c for c in (delta_cols or []) if c in df.columns]
    valid_bold = [c for c in (bold_cols or []) if c in df.columns]
    valid_score = [c for c in (score_cols or []) if c in df.columns]
    if valid_bold:
        styler = styler.map(_bold_style, subset=valid_bold)
    if valid_sig:
        styler = styler.map(_signal_style, subset=valid_sig)
    if valid_delta:
        styler = styler.map(_delta_style, subset=valid_delta)
    if valid_score:
        styler = styler.map(_score_style, subset=valid_score)
    return styler


def style_quantitative_dataframe(df: pd.DataFrame):
    """
    Nadaje wyraźną hierarchię typograficzną i subtelne kolorowanie progowe tabeli
    „Szczegóły ilościowe pozycji” (RSI, ATR, ADX, VaR 95%, Sentyment NLP)
    z obsługą motywu jasnego i ciemnego.
    """
    if df is None or df.empty:
        return df

    dark = is_dark_theme()
    muted_col = "#94A3B8" if dark else "#3F3F46"

    def _bold_ink(_val: object) -> str:
        return "color: #FFFFFF; font-weight: 800;" if dark else "color: #0A0A0A; font-weight: 800;"

    def _num_strong(_val: object) -> str:
        return "color: #E2E8F0; font-weight: 650;" if dark else "color: #18181B; font-weight: 650;"

    def _rsi_style(val: object) -> str:
        if val is None or pd.isna(val):
            return f"color: {muted_col};"
        v = float(val)
        if v >= 70:
            return (
                "background-color: #421524; color: #FDA4AF; font-weight: 800;"
                if dark
                else "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
            )
        if v <= 30:
            return (
                "background-color: #0D3B2E; color: #6EE7B7; font-weight: 800;"
                if dark
                else "background-color: rgba(10, 122, 62, 0.13); color: #075C2E; font-weight: 800;"
            )
        return "color: #F8FAFC; font-weight: 700;" if dark else "color: #0A0A0A; font-weight: 700;"

    def _atr_style(val: object) -> str:
        if val is None or pd.isna(val):
            return f"color: {muted_col};"
        v = float(val)
        if v >= 5.0:
            return (
                "background-color: #3D290D; color: #FDE68A; font-weight: 800;"
                if dark
                else "background-color: rgba(212, 136, 6, 0.14); color: #7A4B00; font-weight: 800;"
            )
        return "color: #E2E8F0; font-weight: 650;" if dark else "color: #18181B; font-weight: 650;"

    def _adx_style(val: object) -> str:
        if val is None or pd.isna(val):
            return f"color: {muted_col};"
        v = float(val)
        if v >= 25.0:
            return (
                "background-color: #3D290D; color: #FDE68A; font-weight: 800;"
                if dark
                else "background-color: rgba(212, 136, 6, 0.15); color: #7A4B00; font-weight: 800;"
            )
        return f"color: {muted_col}; font-weight: 650;"

    def _var_style(val: object) -> str:
        if val is None or pd.isna(val):
            return f"color: {muted_col};"
        v = float(val)
        if v >= 5.0:
            return (
                "background-color: #421524; color: #FDA4AF; font-weight: 800;"
                if dark
                else "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
            )
        if v >= 3.0:
            return (
                "background-color: #3D290D; color: #FDE68A; font-weight: 800;"
                if dark
                else "background-color: rgba(212, 136, 6, 0.14); color: #7A4B00; font-weight: 800;"
            )
        if v > 0.0:
            return "color: #34D399; font-weight: 750;" if dark else "color: #075C2E; font-weight: 750;"
        return f"color: {muted_col};"

    def _nlp_style(val: object) -> str:
        if val is None or pd.isna(val):
            return f"color: {muted_col};"
        v = float(val)
        if v >= 0.12:
            return (
                "background-color: #0D3B2E; color: #6EE7B7; font-weight: 800;"
                if dark
                else "background-color: rgba(10, 122, 62, 0.12); color: #075C2E; font-weight: 800;"
            )
        if v <= -0.12:
            return (
                "background-color: #421524; color: #FDA4AF; font-weight: 800;"
                if dark
                else "background-color: rgba(196, 18, 48, 0.10); color: #9E0B24; font-weight: 800;"
            )
        return "color: #E2E8F0; font-weight: 650;" if dark else "color: #18181B; font-weight: 650;"

    styler = df.style
    if dark:
        styler = styler.set_properties(**{"background-color": "#121723", "color": "#E2E8F0"})
    if "Symbol" in df.columns:
        styler = styler.map(_bold_ink, subset=["Symbol"])
    for col in ("Cena", "Śr. zakup", "Ilość"):
        if col in df.columns:
            styler = styler.map(_num_strong, subset=[col])
    if "RSI(14)" in df.columns:
        styler = styler.map(_rsi_style, subset=["RSI(14)"])
    if "ATR (%)" in df.columns:
        styler = styler.map(_atr_style, subset=["ATR (%)"])
    if "ADX(14)" in df.columns:
        styler = styler.map(_adx_style, subset=["ADX(14)"])
    if "VaR 95% (%)" in df.columns:
        styler = styler.map(_var_style, subset=["VaR 95% (%)"])
    if "Sentyment NLP" in df.columns:
        styler = styler.map(_nlp_style, subset=["Sentyment NLP"])
    return styler


def render_mini_stats_strip(items: list[tuple[str, str, str]]) -> None:
    """Renderuje zwarty rząd czytelnych mini-kafelków (etykieta, wartość, ton: neutral/good/warn/bad)."""
    cards = []
    for lbl, val, tone in items:
        t_cls = f" {tone}" if tone in {"good", "warn", "bad"} else ""
        cards.append(
            f'<div class="mini-stat">'
            f'<div class="mini-stat-lbl">{html.escape(lbl)}</div>'
            f'<div class="mini-stat-val{t_cls}">{html.escape(val)}</div>'
            f'</div>'
        )
    render_html_safe(f'<div class="mini-stat-grid">{"".join(cards)}</div>')


def format_expander_rec_title(
    symbol: str,
    action: str,
    confidence: float,
    combined_score: float,
    hitl_status: str,
    protective_override: bool = False,
    is_gemini: bool = False,
    price_str: str = "",
) -> str:
    """Buduje wysoce czytelny, kolorowany nagłówek zwiniętej karty rekomendacji HITL (Markdown + badge'e Streamlit)."""
    act_color = {
        "SILNE KUP": "green",
        "KUP": "green",
        "TRZYMAJ": "gray",
        "WSTRZYMAJ SIĘ": "orange",
        "SPRZEDAJ": "red",
    }.get(action, "gray")
    hitl_color = {
        "ACCEPTED": "green",
        "REJECTED": "red",
        "DEFERRED": "orange",
        "PENDING": "gray",
    }.get(hitl_status, "gray")
    hitl_lbl = HITL_LABELS.get(hitl_status, hitl_status)
    dot = action_dot(action)

    score_col = "green" if combined_score >= 0.15 else ("red" if combined_score <= -0.15 else "gray")
    parts = [f"**{symbol}**", f":{act_color}-badge[{dot} {action}]"]
    if protective_override:
        parts.append(":red-badge[BLOKADA]")
    if is_gemini:
        parts.append(":orange-badge[Gemini AI]")
    if price_str:
        parts.append(f"·  Cena **{price_str}**")
    parts.append(f"·  Pewność **{int(confidence * 100)}%**")
    parts.append(f"·  Wynik :{score_col}[**{combined_score:+.2f}**]")
    parts.append(f"·  :{hitl_color}-badge[{hitl_lbl}]")
    return "  ".join(parts)


def action_dot(action: str) -> str:
    """Geometryczny, surowy symbol kierunku do nagłówków zwijanych kart rekomendacji."""
    return {
        "SILNE KUP": "▲",
        "KUP": "▲",
        "TRZYMAJ": "■",
        "WSTRZYMAJ SIĘ": "◆",
        "SPRZEDAJ": "▼",
    }.get(action, "•")


def render_action_badge(
    action: str,
    protective_override: bool = False,
    hitl_status: str | None = None,
    is_gemini: bool = False,
) -> str:
    dark = is_dark_theme()
    dark_action_colors = {
        "SILNE KUP": "#34D399",
        "KUP": "#34D399",
        "TRZYMAJ": "#CBD5E1",
        "WSTRZYMAJ SIĘ": "#FBBF24",
        "SPRZEDAJ": "#FB7185",
    }
    dark_hitl_colors = {
        "ACCEPTED": "#34D399",
        "REJECTED": "#FB7185",
        "DEFERRED": "#FBBF24",
        "PENDING": "#CBD5E1",
    }
    color = dark_action_colors.get(action, "#CBD5E1") if dark else ACTION_COLORS.get(action, "#3F3F46")
    out = f'<span class="pill" style="color:{color};border-color:{color};">{html.escape(action)}</span>'
    if protective_override:
        out += f'<span class="pill pill-override">{SVG_ICONS["shield"]}BLOKADA OCHRONNA</span>'
    if is_gemini:
        out += f'<span class="pill pill-gemini">{SVG_ICONS["ai"]}Gemini AI</span>'
    if hitl_status:
        h_col = dark_hitl_colors.get(hitl_status, "#CBD5E1") if dark else HITL_BADGE_COLORS.get(hitl_status, "#3F3F46")
        h_lbl = HITL_LABELS.get(hitl_status, hitl_status)
        out += f'<span class="pill" style="color:{h_col};border-color:{h_col};margin-left:6px;">{html.escape(h_lbl)}</span>'
    return out


def is_gemini_rationale(rationale: str) -> bool:
    """Sprawdza, czy uzasadnienie zostało wygenerowane przez Gemini AI."""
    return "[GEMINI]" in (rationale or "") or "Gemini AI" in (rationale or "")


def _split_rationale_into_sections(text: str) -> list[tuple[str, str, str]]:
    """Rozbija tekst uzasadnienia na czytelne sekcje (klasa ikony SVG, etykieta, treść)."""
    if not text or not text.strip():
        return [("dot", "Informacja", "Brak szczegółowego uzasadnienia.")]

    cleaned = text.replace("[GEMINI]", "").strip()
    for raw_code, pl_label in MACD_LABELS_PL.items():
        cleaned = cleaned.replace(f"MACD={raw_code}", f"MACD: {pl_label.lower()}")
    for raw_fg, pl_fg in FEAR_GREED_LABELS_PL.items():
        cleaned = cleaned.replace(f"({raw_fg})", f"({pl_fg.lower()})")

    if "\n" not in cleaned:
        cleaned = re.sub(r"\s+(Obraz techniczny:)", r"\n\1", cleaned)
        cleaned = re.sub(r"\s+(Kluczowy bodziec[^:]*:)", r"\n\1", cleaned)
        cleaned = re.sub(r"\s+Paradygmat HITL:.*$", "", cleaned).strip()

    sections: list[tuple[str, str, str]] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip().lstrip("-•* ").strip()
        if not line or line.lower().startswith("paradygmat hitl"):
            continue

        m_md = re.match(r"^\*\*(.+?):\*\*\s*(.+)$", line)
        m_plain = re.match(r"^([A-ZŁŚŻŹĆŃÓ][^:]{2,42}):\s*(.+)$", line)
        if m_md:
            lbl, body = m_md.group(1).strip(), m_md.group(2).strip()
        elif m_plain:
            lbl, body = m_plain.group(1).strip(), m_plain.group(2).strip()
        else:
            lbl, body = "Analiza", line

        body = body.replace("**", "")

        low_lbl = lbl.lower()
        if "blokad" in low_lbl:
            mark = "shield"
        elif any(w in low_lbl for w in ("plan", "potwierdzen", "powód", "ocena", "konsensus", "ochron", "bufor", "wniosek", "rekomend")):
            mark = "target"
        elif "zmieni" in low_lbl or "warunek" in low_lbl:
            mark = "alert"
        elif "technik" in low_lbl or "obraz" in low_lbl or "ryzyk" in low_lbl:
            mark = "chart"
        elif "sentyment" in low_lbl or "makro" in low_lbl or "geopolit" in low_lbl or "kontekst" in low_lbl:
            mark = "globe"
        elif "bodziec" in low_lbl or "wiadomoś" in low_lbl:
            mark = "news"
        elif "gemini" in low_lbl or "źródło" in low_lbl:
            mark = "ai"
        else:
            mark = "dot"

        sections.append((mark, lbl, body))

    return sections or [("dot", "Podsumowanie", cleaned)]


def render_formatted_rationale(rationale: str, protective_override: bool = False) -> None:
    """Renderuje przejrzystą kartę uzasadnienia z minimalistycznymi ikonami wektorowymi SVG."""
    dark = is_dark_theme()
    ico_colors = (
        {
            "shield": "#FB7185",
            "target": "#FBBF24",
            "chart": "#F8FAFC",
            "globe": "#38BDF8",
            "news": "#F59E0B",
            "ai": "#FDE68A",
            "alert": "#FB7185",
            "dot": "#94A3B8",
        }
        if dark
        else {
            "shield": "#C41230",
            "target": "#A66A00",
            "chart": "#0A0A0A",
            "globe": "#0E7490",
            "news": "#9A5200",
            "ai": "#A66A00",
            "alert": "#C41230",
            "dot": "#3F3F46",
        }
    )
    fallback_col = "#F8FAFC" if dark else "#0A0A0A"
    sections = _split_rationale_into_sections(rationale)
    rows = [
        (
            f'<div class="rationale-row">'
            f'<span class="rationale-ico" style="color:{ico_colors.get(mark, fallback_col)};">{SVG_ICONS.get(mark, SVG_ICONS["dot"])}</span>'
            f'<div><span class="rationale-label">{html.escape(lbl)}:</span> {html.escape(body)}</div>'
            f'</div>'
        )
        for mark, lbl, body in sections
    ]
    box_cls = "rationale-box override" if protective_override else "rationale-box"
    render_html_safe(f'<div class="{box_cls}">{"".join(rows)}</div>')


def render_alert_box(title: str, message: str, severity: str = "CRITICAL") -> None:
    """Renderuje czytelny, sformatowany blok alertu z minimalistyczną ikoną SVG."""
    dark = is_dark_theme()
    cls = "alert-strip"
    ico_name, ico_col = "alert", ("#FB7185" if dark else "#C41230")
    if severity == "WARNING":
        cls += " warning"
        ico_name, ico_col = "alert", ("#FBBF24" if dark else "#CC6D00")
    elif severity == "OPPORTUNITY":
        cls += " opportunity"
        ico_name, ico_col = "target", ("#34D399" if dark else "#0A7A3E")

    sections = _split_rationale_into_sections(message)
    parts = [f'<div class="alert-title">{svg_icon(ico_name, ico_col)}{html.escape(title)}</div>']
    for _, lbl, body in sections[:3]:
        if lbl in {"Podsumowanie", "Informacja", "Analiza"}:
            parts.append(f'<div class="alert-line">{html.escape(body)}</div>')
        else:
            parts.append(
                f'<div class="alert-line"><strong>{html.escape(lbl)}:</strong> {html.escape(body)}</div>'
            )

    render_html_safe(f'<div class="{cls}">{"".join(parts)}</div>')


def _render_glossary_body() -> None:
    query = st.text_input(
        "Szukaj pojęcia",
        placeholder="Szukaj np. VaR, GPR, RSI, Sharpe, Sortino, bps, Blokada, CAPM...",
        label_visibility="collapsed",
    ).strip().lower()

    if query:
        matched_keys: list[str] = []
        for key, info in INDICATOR_HELP.items():
            haystack = " ".join(
                [
                    key,
                    str(info.get("tag", "")),
                    str(info.get("title", "")),
                    str(info.get("summary", "")),
                    str(info.get("short", "")),
                    str(info.get("tip", "")),
                    _category_of_key(key),
                ]
            ).lower()
            if query in haystack:
                matched_keys.append(key)

        if not matched_keys:
            st.info(f"Brak pasujących pojęć dla frazy „{query}”.")
        else:
            st.caption(f"Znaleziono **{len(matched_keys)}** pojęć pasujących do „{query}”.")
            render_html_safe(_build_glossary_cards_html(matched_keys, show_category=True, compact=False))
    else:
        tabs = st.tabs(list(GLOSSARY_CATEGORIES.keys()))
        for tab, (_, keys) in zip(tabs, GLOSSARY_CATEGORIES.items()):
            with tab:
                markup = _build_glossary_cards_html(keys, show_category=False, compact=False)
                if markup:
                    render_html_safe(markup)


if hasattr(st, "dialog"):
    @st.dialog("Słownik pojęć, wskaźników i liczb", width="large")
    def _glossary_modal() -> None:
        _render_glossary_body()
else:
    def _glossary_modal() -> None:
        _render_glossary_body()


def open_full_glossary_dialog() -> None:
    """Otwiera przejrzyste, przeszukiwalne okno modalne ze słowniczkiem wszystkich pojęć ze strony."""
    _glossary_modal()


_DARK_CHART_COLOR_MAP: dict[str, str] = {
    "#0A0A0A": "#F8FAFC",
    "#111111": "#F8FAFC",
    "#18181B": "#E2E8F0",
    "#27272A": "#CBD5E1",
    "#3F3F46": "#94A3B8",
    "#52525B": "#94A3B8",
    "#71717A": "#94A3B8",
    "#0A7A3E": "#34D399",
    "#075C2E": "#34D399",
    "#00B806": "#34D399",
    "#C41230": "#FB7185",
    "#9E0B24": "#FB7185",
    "#D7263D": "#FB7185",
    "#D48806": "#FBBF24",
    "#C27C0E": "#FBBF24",
    "#A66A00": "#FBBF24",
    "#9A5200": "#FBBF24",
    "#7A4B00": "#FDE68A",
    "#0E7490": "#38BDF8",
    "#2F5BEA": "#60A5FA",
    "#1D4ED8": "#60A5FA",
}


def _remap_dark_color(val: object, *, border_mode: bool = False) -> object:
    if isinstance(val, str):
        key = val.strip().upper()
        if border_mode and key in {"#0A0A0A", "#111111", "#18181B"}:
            return "rgba(255, 255, 255, 0.30)"
        if key in _DARK_CHART_COLOR_MAP:
            return _DARK_CHART_COLOR_MAP[key]
        low = val.strip().lower().replace(" ", "")
        if low.startswith("rgba(10,10,10,") or low.startswith("rgba(17,17,17,"):
            return "rgba(248, 250, 252, 0.08)"
        return val
    if isinstance(val, (list, tuple)):
        return [_remap_dark_color(item, border_mode=border_mode) for item in val]
    return val


def _adapt_figure_traces_for_dark(fig: go.Figure) -> None:
    """Delikatnie przemapowuje zakodowane jasne kolory serii/adnotacji/linii na tryb ciemny Obsidian Glass."""
    for trace in fig.data:
        t_type = (getattr(trace, "type", "") or "").lower()
        try:
            if t_type == "candlestick":
                trace.increasing.line.color = "#34D399"
                trace.decreasing.line.color = "#FB7185"
                trace.increasing.fillcolor = "rgba(52, 211, 153, 0.55)"
                trace.decreasing.fillcolor = "rgba(251, 113, 133, 0.55)"
                continue
            if t_type == "pie":
                pie_map = {
                    "#D48806": "#F59E0B",
                    "#111111": "#334155",
                    "#0E7490": "#38BDF8",
                    "#0A7A3E": "#34D399",
                    "#A1A1AA": "#94A3B8",
                }
                if getattr(trace, "marker", None) is not None:
                    cols = getattr(trace.marker, "colors", None)
                    if cols:
                        trace.marker.colors = [pie_map.get(str(c).upper(), c) for c in cols]
                    trace.marker.line = dict(color="#0D1220", width=1.4)
                trace.textfont = dict(size=12, color="#F8FAFC")
                continue
            if t_type == "heatmap":
                trace.colorscale = [
                    [0.0, "#E11D48"],
                    [0.25, "#7F1D3A"],
                    [0.5, "#182032"],
                    [0.75, "#0F5132"],
                    [1.0, "#10B981"],
                ]
                if getattr(trace, "textfont", None) is not None:
                    trace.textfont.color = "#F8FAFC"
                continue
            if getattr(trace, "line", None) is not None and getattr(trace.line, "color", None):
                trace.line.color = _remap_dark_color(trace.line.color)
            if getattr(trace, "fillcolor", None):
                trace.fillcolor = _remap_dark_color(trace.fillcolor)
            if getattr(trace, "marker", None) is not None:
                if getattr(trace.marker, "color", None) is not None:
                    trace.marker.color = _remap_dark_color(trace.marker.color)
                if getattr(trace.marker, "line", None) is not None and getattr(trace.marker.line, "color", None):
                    trace.marker.line.color = _remap_dark_color(trace.marker.line.color, border_mode=True)
            if getattr(trace, "error_y", None) is not None and getattr(trace.error_y, "color", None):
                trace.error_y.color = _remap_dark_color(trace.error_y.color)
            if getattr(trace, "textfont", None) is not None and getattr(trace.textfont, "color", None):
                trace.textfont.color = _remap_dark_color(trace.textfont.color)
        except Exception:
            continue

    for shape in (fig.layout.shapes or ()):
        try:
            if getattr(shape, "line", None) is not None and getattr(shape.line, "color", None):
                col_u = str(shape.line.color).strip().upper()
                if col_u in {"#0A0A0A", "#111111"}:
                    shape.line.color = "rgba(248, 250, 252, 0.48)"
                else:
                    shape.line.color = _remap_dark_color(shape.line.color)
        except Exception:
            continue

    for ann in (fig.layout.annotations or ()):
        try:
            if getattr(ann, "font", None) is not None and getattr(ann.font, "color", None):
                ann.font.color = _remap_dark_color(ann.font.color)
            if getattr(ann, "bgcolor", None):
                bg_u = str(ann.bgcolor).strip().upper().replace(" ", "")
                if bg_u in {"#FFFFFF", "#F8F8F5", "#EFEFEA"} or bg_u.startswith("RGBA(255,"):
                    ann.bgcolor = "rgba(15, 20, 32, 0.90)"
                elif bg_u.startswith("RGBA(232,245,238"):
                    ann.bgcolor = "rgba(13, 59, 46, 0.92)"
                elif bg_u.startswith("RGBA(251,242,225"):
                    ann.bgcolor = "rgba(61, 41, 13, 0.92)"
            if getattr(ann, "bordercolor", None):
                ann.bordercolor = _remap_dark_color(ann.bordercolor, border_mode=True)
            if getattr(ann, "text", None) and isinstance(ann.text, str):
                ann.text = (
                    ann.text.replace("color:#3F3F46", "color:#94A3B8")
                    .replace("color:#0A0A0A", "color:#F8FAFC")
                    .replace("color:#111111", "color:#F8FAFC")
                )
        except Exception:
            continue


def apply_chart_theme(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    """Nakłada spójny motyw Swiss Soft (jasny lub ciemny Obsidian Glass) na każdy wykres Plotly."""
    if is_dark_theme():
        _adapt_figure_traces_for_dark(fig)
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(11, 15, 25, 0.56)",
            font=dict(family="Inter, Helvetica Neue, Segoe UI, Arial, sans-serif", color="#E2E8F0", size=12),
            title=dict(
                text=title,
                x=0.015,
                xanchor="left",
                y=0.96,
                yanchor="top",
                font=dict(size=13.5, color="#F8FAFC"),
            ) if title else None,
            height=height,
            margin=dict(l=18, r=18, t=58 if title else 22, b=24),
            hoverlabel=dict(bgcolor="#0F1524", bordercolor="#F59E0B", font=dict(color="#F8FAFC", size=12)),
            legend=dict(
                bgcolor="rgba(13, 18, 30, 0.88)",
                bordercolor="rgba(255, 255, 255, 0.16)",
                borderwidth=1,
                font=dict(size=11.5, color="#E2E8F0"),
            ),
        )
        fig.update_xaxes(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.08)",
            showline=True,
            linecolor="rgba(255, 255, 255, 0.24)",
            linewidth=1,
            zeroline=False,
            tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#CBD5E1", size=11.5),
            title_font=dict(color="#CBD5E1"),
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(255, 255, 255, 0.08)",
            showline=True,
            linecolor="rgba(255, 255, 255, 0.24)",
            linewidth=1,
            zeroline=False,
            tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#CBD5E1", size=11.5),
            title_font=dict(color="#CBD5E1"),
        )
        return fig

    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#F5F4EE",
        plot_bgcolor="#F5F4EE",
        font=dict(family="Inter, Helvetica Neue, Segoe UI, Arial, sans-serif", color="#1D1F23", size=12),
        title=dict(
            text=title,
            x=0.015,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=13.5, color="#1D1F23"),
        ) if title else None,
        height=height,
        margin=dict(l=18, r=18, t=58 if title else 22, b=24),
        hoverlabel=dict(bgcolor="#F7F6F0", bordercolor="#23262B", font=dict(color="#1D1F23", size=12)),
        legend=dict(
            bgcolor="rgba(245,244,238,0.92)",
            bordercolor="#C9C5B9",
            borderwidth=1,
            font=dict(size=11.5, color="#1D1F23"),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#DFDDD3",
        showline=True,
        linecolor="#2D3138",
        linewidth=1,
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#3A3E46", size=11.5),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#DFDDD3",
        showline=True,
        linecolor="#2D3138",
        linewidth=1,
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#3A3E46", size=11.5),
    )
    return fig


def format_usd(value: float) -> str:
    if abs(value) >= 1000:
        return f"${value:,.2f}"
    if abs(value) >= 1:
        return f"${value:,.4f}"
    return f"${value:,.6f}"
