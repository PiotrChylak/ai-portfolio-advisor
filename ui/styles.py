"""
Spójny system wizualny aplikacji (Design System) — motyw „Swiss Soft · Satoshi Monochrome & Gold”:
- Jasne tło, głęboka czarna typografia o wysokim kontraście (także w małych tekstach),
- Cienkie czarne ramki, twarde cienie wyłącznie na przyciskach (lekki brutalizm),
- Surowa monochromatyczna baza (#111111 z białym tekstem na przyciskach i aktywnej zakładce — kontrast 18.8:1),
- Precyzyjny akcent matowego złota Bitcoina (#D48806) dla wskaźników AI, kropek sekcji i głównej serii wykresów,
- Klasyczne kolory sygnałów finansowych (zieleń #0A7A3E = zysk/KUP, czerwień #C41230 = strata/SPRZEDAJ, bursztyn #9A5200 = WSTRZYMAJ SIĘ),
- Minimalistyczne wektorowe ikony (Material Symbols + 14px line-art SVG) zamiast ciężkich emoji.
"""

from __future__ import annotations

import html
import re
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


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

# Minimalistyczne 14px ikony liniowe SVG (1.8px stroke, dziedziczą currentColor)
SVG_ICONS: dict[str, str] = {
    "shield": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square" stroke-linejoin="miter"><path d="M12 3l8 3.5v5.5c0 5-3.4 8.7-8 10-4.6-1.3-8-5-8-10V6.5L12 3z"/></svg>',
    "target": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/></svg>',
    "chart": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><path d="M4 19h16M7 16v-5M12 16V7M17 16v-8"/></svg>',
    "globe": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="9"/><path d="M3 12h18M12 3a13 13 0 0 1 0 18M12 3a13 13 0 0 0 0 18"/></svg>',
    "news": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><rect x="3" y="4" width="18" height="16"/><path d="M7 9h10M7 13h10M7 17h6"/></svg>',
    "ai": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><path d="M12 3l2.2 6.8L21 12l-6.8 2.2L12 21l-2.2-6.8L3 12l6.8-2.2L12 3z"/></svg>',
    "lock": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><rect x="5" y="11" width="14" height="10"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>',
    "alert": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><path d="M12 3L2 20h20L12 3zM12 9v5M12 17h.01"/></svg>',
    "bot": '<svg class="sw-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="square"><rect x="4" y="7" width="16" height="12"/><path d="M12 3v4M9 12h.01M15 12h.01M9 16h6M2 12h2M20 12h2"/></svg>',
    "dot": '<svg class="sw-ico" viewBox="0 0 24 24" fill="currentColor"><rect x="8" y="8" width="8" height="8"/></svg>',
}


def svg_icon(name: str, color: str = "currentColor") -> str:
    """Zwraca minimalistyczną ikonę SVG inline z opcjonalnym kolorem."""
    raw = SVG_ICONS.get(name, SVG_ICONS["dot"])
    return f'<span class="sw-ico-wrap" style="color:{color};">{raw}</span>'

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
        "tip": "Wagi i progi sygnałów możesz samodzielnie stroić w zakładce Raporty → Reguły Matrycy Decyzyjnej.",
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


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        :root {
            --sw-bg: #F8F8F5;
            --sw-surface: #FFFFFF;
            --sw-surface-alt: #EFEFEA;
            --sw-ink: #0A0A0A;
            --sw-body: #18181B;
            --sw-muted: #3F3F46;
            --sw-hair: #C9C9C2;
            --sw-accent: #111111;
            --sw-accent-hover: #27272A;
            --sw-accent-fg: #FFFFFF;
            --sw-gold: #D48806;
            --sw-gold-ink: #A66A00;
            --sw-green: #0A7A3E;
            --sw-amber: #9A5200;
            --sw-red: #C41230;
            --sw-shadow: 2px 2px 0 #111111;
            --sw-mono: "JetBrains Mono", ui-monospace, "Cascadia Mono", Consolas, monospace;
        }

        .block-container {
            max-width: 1280px;
            padding-top: 2.45rem;
            padding-bottom: 4.5rem;
            padding-left: 2.2rem;
            padding-right: 2.2rem;
        }
        h1, h2, h3, h4, h5 { letter-spacing: -0.02em; font-weight: 800 !important; color: var(--sw-ink); }
        hr { border-color: var(--sw-hair) !important; }
        code { background: var(--sw-surface-alt) !important; color: var(--sw-ink) !important; border-radius: 0 !important; border: 1px solid #D8D8D0; padding: 1px 4px !important; }
        a { color: var(--sw-ink); text-decoration-color: var(--sw-gold); text-decoration-thickness: 2px; }

        /* Podniesiony kontrast natywnych małych tekstów Streamlit (caption, etykiety kontrolek) */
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

        /* Minimalistyczne ikony wektorowe SVG */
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
            display: block;
        }
        .pill .sw-ico { width: 12px; height: 12px; margin-right: 4px; }
        .status-chip .sw-ico { width: 12px; height: 12px; margin-right: 5px; }

        /* Nagłówek aplikacji */
        .app-hero {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
            padding-bottom: 0.72rem;
            margin-bottom: 0.85rem;
            border-bottom: 2px solid var(--sw-ink);
        }
        .app-hero-kicker {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            font-weight: 700;
            color: var(--sw-muted);
            margin-bottom: 4px;
        }
        .app-hero-title {
            font-size: 1.95rem;
            font-weight: 900;
            letter-spacing: -0.035em;
            line-height: 1.0;
            color: var(--sw-ink);
            margin: 0;
            text-transform: uppercase;
        }
        .accent-dot {
            display: inline-block;
            width: 0.42em;
            height: 0.42em;
            margin-left: 0.14em;
            background: var(--sw-gold);
            border: 1px solid var(--sw-ink);
            vertical-align: baseline;
        }
        .app-hero-sub {
            font-size: 0.9rem;
            color: var(--sw-body);
            margin-top: 6px;
        }
        .status-row { display: flex; gap: 8px; align-items: center; }
        .status-chip {
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            background: var(--sw-surface);
            border: 1px solid var(--sw-ink);
            color: var(--sw-ink);
            font-family: var(--sw-mono);
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .status-chip.alert { border-color: var(--sw-red); color: var(--sw-red); background: #FFF5F6; }

        /* Karty KPI — lżejsze ramki boczne, wyraźny górny akcent kolorystyczny */
        .kpi-card {
            position: relative;
            background: var(--sw-surface);
            border: 1px solid #D0D0C8;
            border-top: 3px solid var(--sw-ink);
            border-radius: 0;
            padding: 15px 17px;
            height: 100%;
            transition: border-color 0.14s ease, box-shadow 0.14s ease, transform 0.14s ease;
        }
        .kpi-card:has(.kpi-sub.good) { border-top-color: var(--sw-green); }
        .kpi-card:has(.kpi-sub.warn) { border-top-color: var(--sw-gold); }
        .kpi-card:has(.kpi-sub.bad) { border-top-color: var(--sw-red); }
        .kpi-card:hover {
            border-color: var(--sw-ink);
            box-shadow: 3px 3px 0 var(--sw-ink);
            transform: translate(-1px, -1px);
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
            width: 19px;
            height: 19px;
            border: 1px solid var(--sw-ink);
            background: var(--sw-surface);
            color: var(--sw-ink);
            font-size: 0.72rem;
            font-weight: 800;
            cursor: help;
            flex-shrink: 0;
            outline: none;
        }
        .kpi-help:hover, .kpi-help:focus {
            background: var(--sw-accent);
            color: var(--sw-accent-fg);
        }
        .kpi-help .kpi-tip {
            visibility: hidden;
            opacity: 0;
            position: absolute;
            top: 26px;
            right: -4px;
            width: 305px;
            max-width: 82vw;
            z-index: 99999;
            background: var(--sw-surface);
            border: 1px solid var(--sw-ink);
            border-left: 4px solid var(--sw-gold);
            padding: 11px 13px;
            color: var(--sw-body);
            font-family: Inter, "Segoe UI", Arial, sans-serif;
            font-size: 0.81rem;
            font-weight: 400;
            text-transform: none;
            letter-spacing: 0;
            line-height: 1.48;
            text-align: left;
            box-shadow: 4px 4px 0 var(--sw-ink);
            transition: opacity 0.12s ease;
            pointer-events: none;
        }
        .kpi-help:hover .kpi-tip,
        .kpi-help:focus .kpi-tip {
            visibility: visible;
            opacity: 1;
        }
        .kpi-tip-sec { padding: 6px 0; border-bottom: 1px solid #E5E5DF; }
        .kpi-tip-sec:first-child { padding-top: 0; }
        .kpi-tip-sec:last-child { border-bottom: none; padding-bottom: 0; }
        .kpi-tip-head {
            display: flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
            margin-bottom: 4px;
        }
        .kpi-tip-tag {
            background: var(--sw-ink);
            color: #FFFFFF;
            border-left: 3px solid var(--sw-gold);
            font-family: var(--sw-mono);
            font-size: 0.65rem;
            font-weight: 800;
            padding: 1px 6px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-tip-title {
            font-size: 0.83rem;
            font-weight: 800;
            color: var(--sw-ink);
        }
        .kpi-tip-desc {
            font-size: 0.79rem;
            color: var(--sw-body);
            margin-bottom: 5px;
        }
        .kpi-tip-ranges {
            display: flex;
            flex-direction: column;
            gap: 3px;
        }
        .kpi-tip-rng {
            display: flex;
            align-items: baseline;
            gap: 6px;
            font-size: 0.75rem;
            line-height: 1.35;
        }
        .kpi-tip-rng-val {
            font-family: var(--sw-mono);
            font-weight: 800;
            padding: 0 5px;
            border-left: 3px solid currentColor;
            background: var(--sw-surface-alt);
            white-space: nowrap;
        }
        .kpi-tip-rng.good .kpi-tip-rng-val { color: #075C2E; background: rgba(10, 122, 62, 0.11); }
        .kpi-tip-rng.bad .kpi-tip-rng-val { color: #9E0B24; background: rgba(196, 18, 48, 0.10); }
        .kpi-tip-rng.warn .kpi-tip-rng-val,
        .kpi-tip-rng.gold .kpi-tip-rng-val { color: #7A4B00; background: rgba(212, 136, 6, 0.14); }
        .kpi-tip-rng.neutral .kpi-tip-rng-val { color: #18181B; background: #EFEFEA; }

        /* Natywne dymki (?) Streamlit (st.metric, column_config, checkbox) w stylu Swiss Soft */
        div[data-testid="stTooltipContent"],
        div[data-baseweb="tooltip"] > div {
            background: var(--sw-surface) !important;
            color: var(--sw-body) !important;
            border: 1px solid var(--sw-ink) !important;
            border-left: 4px solid var(--sw-gold) !important;
            border-radius: 0 !important;
            box-shadow: 4px 4px 0 var(--sw-ink) !important;
            max-width: 350px !important;
            padding: 10px 12px !important;
            font-size: 0.82rem !important;
            line-height: 1.5 !important;
        }
        div[data-testid="stTooltipContent"] strong { color: var(--sw-ink) !important; }
        div[data-testid="stTooltipContent"] ul {
            margin: 6px 0 2px 0 !important;
            padding-left: 16px !important;
        }
        div[data-testid="stTooltipContent"] li { margin: 2px 0 !important; }

        /* Pływający przycisk Agenta AI w prawym dolnym rogu — zawsze pod ręką bez psucia nagłówka */
        div.st-key-floating_ai_chat_btn {
            position: fixed !important;
            right: 26px !important;
            bottom: 24px !important;
            z-index: 9990 !important;
            width: auto !important;
            min-width: 178px !important;
        }
        div.st-key-floating_ai_chat_btn button {
            background: #111111 !important;
            color: #FFFFFF !important;
            border: 1px solid #111111 !important;
            border-left: 5px solid #D48806 !important;
            box-shadow: 4px 4px 0 #D48806 !important;
            padding: 0.62rem 1.15rem !important;
            font-size: 0.88rem !important;
            font-weight: 800 !important;
            letter-spacing: 0.02em !important;
        }
        div.st-key-floating_ai_chat_btn button:hover {
            background: #27272A !important;
            transform: translate(-1px, -1px) !important;
            box-shadow: 5px 5px 0 #D48806 !important;
        }

        /* Karta tożsamości Agenta w oknie czatu */
        .chat-agent-banner {
            display: flex;
            align-items: center;
            gap: 12px;
            background: var(--sw-bg);
            border: 1px solid var(--sw-ink);
            border-left: 5px solid var(--sw-gold);
            padding: 11px 14px;
            margin-bottom: 12px;
        }
        .chat-agent-avatar {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 38px;
            height: 38px;
            background: var(--sw-ink);
            color: #FFFFFF;
            border: 1px solid var(--sw-ink);
            box-shadow: 2px 2px 0 var(--sw-gold);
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
            background: rgba(10, 122, 62, 0.12);
            color: #075C2E;
            border: 1px solid #0A7A3E;
            font-family: var(--sw-mono);
            font-size: 0.66rem;
            font-weight: 800;
            padding: 1px 6px;
            letter-spacing: 0.05em;
        }
        .chat-live-dot {
            width: 6px;
            height: 6px;
            background: #0A7A3E;
            border-radius: 50%;
            display: inline-block;
        }
        .chat-agent-desc {
            font-size: 0.81rem;
            color: var(--sw-muted);
            margin-top: 3px;
            line-height: 1.4;
        }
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
            background: var(--sw-gold);
            border: 1px solid var(--sw-ink);
            flex-shrink: 0;
        }
        .section-caption {
            font-size: 0.87rem;
            color: var(--sw-muted);
            margin-bottom: 1.0rem;
            line-height: 1.5;
        }

        /* Etykiety (rekomendacje, statusy) */
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 2px 8px;
            border: 1px solid currentColor;
            border-left-width: 4px;
            border-radius: 0;
            background: var(--sw-surface);
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            vertical-align: middle;
        }
        .pill-override { color: var(--sw-red); background: #FFF4F5; margin-left: 6px; }
        .pill-gemini {
            background: var(--sw-accent);
            color: var(--sw-accent-fg);
            border: 1px solid var(--sw-ink);
            border-left: 4px solid var(--sw-gold);
            margin-left: 6px;
        }
        .pill-soft {
            color: var(--sw-body);
            border: 1px solid var(--sw-hair);
            font-weight: 650;
            margin-left: 6px;
        }

        /* Komentarz Gemini */
        .gemini-summary-box {
            background: var(--sw-surface);
            border: 1px solid var(--sw-ink);
            border-left: 6px solid var(--sw-gold);
            border-radius: 0;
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

        /* Alerty */
        .alert-strip {
            padding: 12px 16px;
            border: 1px solid var(--sw-ink);
            border-left: 6px solid var(--sw-red);
            background: var(--sw-surface);
            margin-bottom: 10px;
            line-height: 1.5;
        }
        .alert-strip.warning { border-left-color: var(--sw-amber); }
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
        .alert-line {
            font-size: 0.88rem;
            color: var(--sw-body);
            margin: 3px 0;
        }

        /* Uzasadnienie rekomendacji */
        .rationale-box {
            background: var(--sw-surface);
            border: 1px solid var(--sw-hair);
            border-radius: 0;
            padding: 12px 16px;
            margin: 10px 0 12px 0;
        }
        .rationale-box.override {
            border-color: var(--sw-red);
            border-left-width: 4px;
            background: #FFFAFA;
        }
        .rationale-row {
            display: flex;
            align-items: flex-start;
            gap: 10px;
            padding: 7px 0;
            border-bottom: 1px solid #E5E5DF;
            font-size: 0.9rem;
            line-height: 1.55;
            color: var(--sw-body);
        }
        .rationale-row:last-child { border-bottom: none; padding-bottom: 0; }
        .rationale-row:first-child { padding-top: 0; }
        .rationale-ico {
            flex-shrink: 0;
            margin-top: 3px;
            display: inline-flex;
        }
        .rationale-label {
            font-weight: 800;
            color: var(--sw-ink);
            margin-right: 4px;
        }

        /* Mini-kafelki metryk CAPM / podsumowań (zamiast zlepku tekstu w caption) */
        .mini-stat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(135px, 1fr));
            gap: 8px;
            margin: 6px 0 12px 0;
        }
        .mini-stat {
            background: var(--sw-bg);
            border: 1px solid var(--sw-hair);
            border-top: 2px solid var(--sw-ink);
            padding: 8px 11px;
        }
        .mini-stat-lbl {
            font-size: 0.69rem;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            font-weight: 700;
            color: var(--sw-muted);
        }
        .mini-stat-val {
            font-family: var(--sw-mono);
            font-variant-numeric: tabular-nums;
            font-size: 1.05rem;
            font-weight: 800;
            color: var(--sw-ink);
            margin-top: 3px;
        }
        .mini-stat-val.good { color: var(--sw-green); }
        .mini-stat-val.warn { color: var(--sw-amber); }
        .mini-stat-val.bad { color: var(--sw-red); }

        /* Wiadomości i Social — wyraźna 3-strefowa hierarchia */
        .news-card {
            background: var(--sw-surface);
            border: 1px solid var(--sw-hair);
            border-radius: 0;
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
            border-bottom: 1px solid #ECECE6;
        }
        .news-source-wrap {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .news-source {
            font-size: 0.8rem;
            font-weight: 800;
            color: var(--sw-ink);
            letter-spacing: 0.01em;
        }
        .news-date {
            font-family: var(--sw-mono);
            font-size: 0.75rem;
            font-weight: 600;
            color: var(--sw-muted);
        }
        .news-badges {
            display: inline-flex;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
        }
        .news-meta {
            font-size: 0.79rem;
            color: var(--sw-muted);
            margin-bottom: 6px;
            line-height: 1.55;
        }
        .news-title {
            display: block;
            font-size: 0.97rem;
            font-weight: 800;
            color: var(--sw-ink) !important;
            text-decoration: none;
            line-height: 1.4;
        }
        .news-title:hover {
            text-decoration: underline;
            text-decoration-color: var(--sw-gold);
            text-decoration-thickness: 3px;
        }
        .news-summary {
            font-size: 0.87rem;
            color: var(--sw-body);
            margin-top: 7px;
            line-height: 1.52;
        }
        .news-tags {
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            margin-top: 9px;
        }
        .news-tag {
            font-family: var(--sw-mono);
            font-size: 0.7rem;
            font-weight: 700;
            color: var(--sw-ink);
            background: var(--sw-surface-alt);
            border: 1px solid var(--sw-hair);
            padding: 1px 7px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }

        /* Karty słowniczka (modal, popover, expander) — wyraźna hierarchia i kolorowe progi */
        .gloss-list {
            display: flex;
            flex-direction: column;
            gap: 10px;
            margin-top: 6px;
        }
        .gloss-list.compact { gap: 8px; }
        .gloss-card {
            background: var(--sw-surface);
            border: 1px solid var(--sw-hair);
            border-left: 4px solid var(--sw-ink);
            padding: 12px 14px;
        }
        .gloss-card.compact {
            padding: 9px 11px;
            border-left-width: 3px;
        }
        .gloss-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 6px;
        }
        .gloss-head-left {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }
        .gloss-tag {
            display: inline-block;
            background: var(--sw-ink);
            color: #FFFFFF;
            border-left: 3px solid var(--sw-gold);
            font-family: var(--sw-mono);
            font-size: 0.7rem;
            font-weight: 800;
            letter-spacing: 0.05em;
            padding: 2px 7px;
            text-transform: uppercase;
        }
        .gloss-title {
            font-size: 0.94rem;
            font-weight: 800;
            color: var(--sw-ink);
            line-height: 1.3;
        }
        .gloss-card.compact .gloss-title { font-size: 0.87rem; }
        .gloss-cat {
            font-family: var(--sw-mono);
            font-size: 0.69rem;
            font-weight: 700;
            color: var(--sw-muted);
            background: var(--sw-surface-alt);
            border: 1px solid var(--sw-hair);
            padding: 1px 7px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .gloss-summary {
            font-size: 0.88rem;
            line-height: 1.52;
            color: var(--sw-body);
            margin-bottom: 8px;
        }
        .gloss-card.compact .gloss-summary { font-size: 0.82rem; margin-bottom: 6px; }
        .gloss-ranges {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 7px;
        }
        .gloss-chip {
            display: inline-flex;
            align-items: baseline;
            gap: 6px;
            padding: 3px 8px;
            border: 1px solid var(--sw-hair);
            border-left-width: 3px;
            background: var(--sw-bg);
            font-size: 0.77rem;
            line-height: 1.35;
            color: var(--sw-body);
        }
        .gloss-chip-val {
            font-family: var(--sw-mono);
            font-weight: 800;
            white-space: nowrap;
        }
        .gloss-chip.good {
            background: rgba(10, 122, 62, 0.10);
            border-color: #0A7A3E;
            color: #075C2E;
        }
        .gloss-chip.bad {
            background: rgba(196, 18, 48, 0.09);
            border-color: #C41230;
            color: #9E0B24;
        }
        .gloss-chip.warn {
            background: rgba(212, 136, 6, 0.13);
            border-color: #9A5200;
            color: #7A4B00;
        }
        .gloss-chip.gold {
            background: rgba(212, 136, 6, 0.15);
            border-color: #D48806;
            color: #7A4B00;
        }
        .gloss-chip.neutral {
            background: #EFEFEA;
            border-color: #71717A;
            color: #18181B;
        }
        .gloss-tip {
            font-size: 0.8rem;
            line-height: 1.48;
            color: var(--sw-muted);
            padding-top: 6px;
            border-top: 1px dashed #D4D4CC;
        }
        .gloss-tip strong { color: var(--sw-ink); }

        .glossary-item {
            padding: 8px 0;
            border-bottom: 1px solid #E5E5DF;
            font-size: 0.88rem;
            line-height: 1.55;
            color: var(--sw-body);
        }
        .glossary-item strong { color: var(--sw-ink); }
        .glossary-item:last-child { border-bottom: none; }

        /* Zakładki — równe, czytelne rozmieszczenie wszystkich 10 zakładek w jednym wierszu */
        .stTabs [data-baseweb="tab-list"] {
            gap: 2px;
            background: transparent;
            padding: 0;
            border-radius: 0;
            border-bottom: 2px solid var(--sw-ink);
            margin-bottom: 1.35rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 0;
            padding: 8px 11px !important;
            font-size: 0.855rem;
            font-weight: 650;
            color: var(--sw-muted);
            background: transparent;
            white-space: nowrap;
        }
        .stTabs [data-baseweb="tab"]:hover { color: var(--sw-ink); background: var(--sw-surface-alt); }
        .stTabs [aria-selected="true"] {
            color: var(--sw-accent-fg) !important;
            font-weight: 800;
            background: var(--sw-accent) !important;
        }
        .stTabs [aria-selected="true"] p,
        .stTabs [aria-selected="true"] span {
            color: var(--sw-accent-fg) !important;
        }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--sw-gold) !important; height: 3px; }
        .stTabs [data-baseweb="tab-border"] { display: none; }
        /* Wyróżniona, odsunięta na prawą krawędź zakładka edukacyjna „Jak działa AI?” (10. zakładka główna) */
        .stTabs [data-baseweb="tab-list"] > button[data-baseweb="tab"]:nth-of-type(10) {
            margin-left: auto;
            background: rgba(212, 136, 6, 0.11);
            border: 1px solid var(--sw-gold);
            border-bottom: none;
            border-left: 4px solid var(--sw-gold);
            color: var(--sw-ink);
            font-weight: 800;
        }
        .stTabs [data-baseweb="tab-list"] > button[data-baseweb="tab"]:nth-of-type(10):hover {
            background: rgba(212, 136, 6, 0.22);
        }
        .stTabs [data-baseweb="tab-list"] > button[data-baseweb="tab"]:nth-of-type(10)[aria-selected="true"] {
            background: var(--sw-accent) !important;
            border-color: var(--sw-ink);
            border-left: 4px solid var(--sw-gold);
            color: var(--sw-accent-fg) !important;
        }

        /* Expandery, kontenery, dialogi — wyraźne, ale stonowane panele rozwijane (lewa listwa + ciepły pasek nagłówka) */
        div[data-testid="stExpander"] {
            border: 1px solid #C6C6BE;
            border-left: 4px solid #3F3F46;
            border-radius: 0;
            background: var(--sw-surface);
            margin-bottom: 0.65rem;
            box-shadow: 0 1px 2px rgba(10, 10, 10, 0.04);
            transition: border-color 0.14s ease, box-shadow 0.14s ease;
        }
        div[data-testid="stExpander"]:hover {
            border-color: var(--sw-ink);
            border-left-color: var(--sw-gold);
            box-shadow: 2px 2px 0 rgba(17, 17, 17, 0.16);
        }
        div[data-testid="stExpander"]:has(details[open]) {
            border-color: var(--sw-ink);
            border-left-color: var(--sw-gold);
            box-shadow: 2px 2px 0 rgba(17, 17, 17, 0.10);
        }
        div[data-testid="stExpander"] details { border: none !important; border-radius: 0 !important; }
        div[data-testid="stExpander"] summary {
            color: var(--sw-ink) !important;
            background: #F4F4EE;
            font-weight: 650;
            padding: 0.7rem 1rem !important;
            line-height: 1.5;
            transition: background 0.14s ease;
        }
        div[data-testid="stExpander"] summary:hover {
            background: #ECECE3;
        }
        div[data-testid="stExpander"] details[open] > summary {
            background: #EFEFE6;
            border-bottom: 1px solid #DCDCD4;
        }
        div[data-testid="stExpander"] summary svg {
            color: var(--sw-ink);
            opacity: 0.85;
        }
        /* Ostre szwajcarskie rogi dla natywnych badge'y Markdown w expanderach */
        span.stMarkdownBadge,
        [data-testid="stMarkdownContainer"] span[style*="border-radius"] {
            border-radius: 0 !important;
            font-weight: 750 !important;
            letter-spacing: 0.03em;
        }
        div[data-testid="stDataFrame"] { border: 1px solid #C8C8C0; }
        div[data-testid="stPlotlyChart"],
        div[data-testid="stPlotlyChart"] > div {
            overflow: hidden !important;
        }
        /* Rozwijany podgląd newsa (bez przeładowania strony) */
        .news-brief {
            background: var(--sw-surface);
            border: 1px solid var(--sw-ink);
            border-left: 5px solid var(--sw-gold);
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
            border-bottom: 1px solid #E5E5DF;
        }
        .news-brief-title {
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--sw-ink);
        }
        .news-brief-stats {
            display: flex;
            flex-wrap: wrap;
            gap: 10px;
            font-family: var(--sw-mono);
            font-size: 0.78rem;
            font-weight: 700;
        }
        .news-brief-highlights {
            margin-top: 8px;
            font-size: 0.85rem;
            line-height: 1.5;
            color: var(--sw-body);
        }
        .news-brief-highlights div { margin: 3px 0; }
        .news-details {
            margin-top: 8px;
            border-top: 1px dashed #D4D4CC;
            padding-top: 7px;
        }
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
        .news-details summary::before {
            content: "▸";
            color: var(--sw-gold);
            font-size: 0.85rem;
            transition: transform 0.12s ease;
        }
        .news-details[open] summary::before { content: "▾"; }
        .news-details summary:hover { text-decoration: underline; text-decoration-color: var(--sw-gold); }
        .news-details-body {
            margin-top: 8px;
            padding: 10px 12px;
            background: var(--sw-bg);
            border: 1px solid var(--sw-hair);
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
            border-top: 1px solid #E5E5DF;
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
        .crypto-inline-hdr {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            vertical-align: middle;
        }
        .crypto-ico {
            display: inline-block;
            vertical-align: middle;
            flex-shrink: 0;
        }
        div[role="dialog"] {
            border: 1px solid var(--sw-ink) !important;
            border-radius: 0 !important;
            box-shadow: 6px 6px 0 var(--sw-ink) !important;
        }
        div[data-testid="stPopoverBody"] {
            border: 1px solid var(--sw-ink) !important;
            border-radius: 0 !important;
            box-shadow: 4px 4px 0 var(--sw-ink) !important;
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

        /* Przyciski: cienka ramka + twardy cień (lekki brutalizm) */
        .stButton > button,
        .stFormSubmitButton > button,
        .stDownloadButton > button,
        div[data-testid="stPopover"] > div > button,
        div[data-testid="stPopover"] button {
            border-radius: 0 !important;
            border: 1px solid var(--sw-ink) !important;
            box-shadow: var(--sw-shadow);
            background: var(--sw-surface);
            color: var(--sw-ink) !important;
            font-weight: 650;
            transition: transform 0.08s ease, box-shadow 0.08s ease;
        }
        .stButton > button:hover,
        .stFormSubmitButton > button:hover,
        .stDownloadButton > button:hover,
        div[data-testid="stPopover"] button:hover {
            transform: translate(-1px, -1px);
            box-shadow: 3px 3px 0 var(--sw-ink);
            border-color: var(--sw-ink) !important;
            color: var(--sw-ink) !important;
            background: var(--sw-surface);
        }
        .stButton > button:active,
        .stFormSubmitButton > button:active,
        .stDownloadButton > button:active {
            transform: translate(2px, 2px);
            box-shadow: none;
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="stBaseButton-primary"],
        .stFormSubmitButton > button[kind="primaryFormSubmit"],
        .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"],
        .stDownloadButton > button[kind="primary"],
        .stDownloadButton > button[data-testid="stBaseButton-primary"] {
            background: var(--sw-accent) !important;
            color: var(--sw-accent-fg) !important;
            font-weight: 800 !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[data-testid="stBaseButton-primary"]:hover,
        .stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
        .stFormSubmitButton > button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
            background: var(--sw-accent-hover) !important;
            color: var(--sw-accent-fg) !important;
        }
        .stButton > button p,
        .stButton > button span,
        .stFormSubmitButton > button p,
        .stFormSubmitButton > button span,
        .stDownloadButton > button p,
        .stDownloadButton > button span { color: inherit !important; }

        /* Ramka wykresów Plotly — outline nie zmienia wymiarów boxa (zero scrollbarów i drgania ResizeObservera) */
        div[data-testid="stPlotlyChart"] {
            background: var(--sw-surface);
            border: none !important;
            outline: 1px solid var(--sw-ink);
            outline-offset: -1px;
            padding: 0 !important;
            overflow: hidden !important;
            box-sizing: border-box !important;
        }

        /* Kontrolki formularzy: wysoki kontrast z bazą #111111 i złotem #D48806 */
        label[data-baseweb="checkbox"] > span:first-child {
            border-radius: 0 !important;
            border: 1px solid var(--sw-ink) !important;
        }
        label[data-baseweb="checkbox"] > span:first-child svg {
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
            stroke: #FFFFFF !important;
        }
        /* Listy wyboru (st.radio) w całej aplikacji — obsługa React Aria (stRadioOption) i BaseWeb */
        div[data-testid="stRadio"] div[role="radiogroup"],
        div[role="radiogroup"] {
            gap: 8px !important;
            row-gap: 7px !important;
            flex-wrap: wrap !important;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        div[role="radiogroup"] label[data-baseweb="radio"] {
            background: var(--sw-surface) !important;
            border: 1px solid #AEAEA4 !important;
            border-radius: 0 !important;
            padding: 6px 12px !important;
            margin: 0 !important;
            align-items: center !important;
            cursor: pointer !important;
            transition: border-color 0.12s ease, background 0.12s ease, box-shadow 0.12s ease;
        }
        div[data-testid="stRadio"] label[data-testid="stRadioOption"]:hover,
        div[role="radiogroup"] label[data-baseweb="radio"]:hover {
            border-color: var(--sw-ink) !important;
            background: #F4F4EE !important;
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
            box-shadow: 2px 2px 0 rgba(212, 136, 6, 0.50) !important;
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
        section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 5px !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-testid="stRadioOption"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-baseweb="radio"] {
            width: 100% !important;
            padding: 6px 10px !important;
        }
        div[data-testid="stSlider"] div[role="slider"] {
            background: var(--sw-gold) !important;
            border: 1px solid var(--sw-ink) !important;
            border-radius: 0 !important;
        }
        div[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
            color: var(--sw-ink) !important;
            font-family: var(--sw-mono) !important;
            font-weight: 700 !important;
        }
        div[data-testid="stAlert"] {
            border-radius: 0 !important;
            border: 1px solid var(--sw-ink) !important;
            color: var(--sw-ink) !important;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 0 !important;
            border: 1px solid var(--sw-hair);
            background: var(--sw-surface);
        }

        section[data-testid="stSidebar"] {
            background: var(--sw-surface);
            border-right: 1px solid var(--sw-ink);
        }
        section[data-testid="stSidebar"] h3 {
            text-transform: uppercase;
            letter-spacing: -0.02em;
            font-weight: 900 !important;
        }
        </style>
        """,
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
    """
    if df is None or df.empty:
        return df

    def _signal_style(val: object) -> str:
        s = str(val or "").upper().strip()
        if s == "OK" or any(k in s for k in ("SILNE KUP", "KUP", "WEJŚCIE", "NA PLUS", "AI WYGRYWA", "POSITIVE", "ZATWIERDZONA", "OPPORTUNITY", "AKTYWNE", "WYBICIE", "SILNA OKAZJA", "SPEŁNIONE")):
            return "background-color: rgba(10, 122, 62, 0.13); color: #075C2E; font-weight: 800;"
        if any(k in s for k in ("SPRZEDAJ", "BLOKADA", "NA MINUS", "NEGATIVE", "ODRZUCONA", "CRITICAL", "OUTLIER", "NARUSZONE")):
            return "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
        if any(k in s for k in ("WSTRZYMAJ", "OCHRONA", "B&H WYGRYWA", "ODŁOŻONA", "WARNING", "WYPRZEDANIE", "SPADAJĄCY NÓŻ", "PRZEGRZANE", "OSTROŻNIE")):
            return "background-color: rgba(212, 136, 6, 0.16); color: #7A4B00; font-weight: 800;"
        if any(k in s for k in ("TRZYMAJ", "NEUTRAL", "OCZEKUJE", "WYŁĄCZONE", "NIEAKTYWNE", "OBSERWUJ", "BRAK WYRAŹNEJ")):
            return "background-color: #EFEFEA; color: #18181B; font-weight: 700;"
        return ""

    def _delta_style(val: object) -> str:
        s = str(val or "").strip()
        if not s or s == "—":
            return "color: #3F3F46;"
        try:
            num = float(s.replace("%", "").replace("$", "").replace(",", "").replace(" ", ""))
        except Exception:
            return "color: #3F3F46;"
        if num > 0.001:
            return "color: #075C2E; font-weight: 800;"
        if num < -0.001:
            return "color: #C41230; font-weight: 800;"
        return "color: #3F3F46; font-weight: 600;"

    def _score_style(val: object) -> str:
        s = str(val or "").strip()
        if not s or s == "—":
            return "color: #3F3F46;"
        try:
            num = float(s.replace("%", "").replace(",", "").replace(" ", ""))
        except Exception:
            return "color: #3F3F46;"
        if num >= 0.12:
            return "background-color: rgba(10, 122, 62, 0.10); color: #075C2E; font-weight: 800;"
        if num <= -0.12:
            return "background-color: rgba(196, 18, 48, 0.09); color: #9E0B24; font-weight: 800;"
        return "color: #18181B; font-weight: 650;"

    def _bold_style(val: object) -> str:
        return "color: #0A0A0A; font-weight: 800;"

    styler = df.style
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
    „Szczegóły ilościowe pozycji” (RSI, ATR, ADX, VaR 95%, Sentyment NLP).
    """
    if df is None or df.empty:
        return df

    def _bold_ink(_val: object) -> str:
        return "color: #0A0A0A; font-weight: 800;"

    def _num_strong(_val: object) -> str:
        return "color: #18181B; font-weight: 650;"

    def _rsi_style(val: object) -> str:
        if val is None or pd.isna(val):
            return "color: #3F3F46;"
        v = float(val)
        if v >= 70:
            return "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
        if v <= 30:
            return "background-color: rgba(10, 122, 62, 0.13); color: #075C2E; font-weight: 800;"
        return "color: #0A0A0A; font-weight: 700;"

    def _atr_style(val: object) -> str:
        if val is None or pd.isna(val):
            return "color: #3F3F46;"
        v = float(val)
        if v >= 5.0:
            return "background-color: rgba(212, 136, 6, 0.14); color: #7A4B00; font-weight: 800;"
        return "color: #18181B; font-weight: 650;"

    def _adx_style(val: object) -> str:
        if val is None or pd.isna(val):
            return "color: #3F3F46;"
        v = float(val)
        if v >= 25.0:
            return "background-color: rgba(212, 136, 6, 0.15); color: #7A4B00; font-weight: 800;"
        return "color: #3F3F46; font-weight: 650;"

    def _var_style(val: object) -> str:
        if val is None or pd.isna(val):
            return "color: #3F3F46;"
        v = float(val)
        if v >= 5.0:
            return "background-color: rgba(196, 18, 48, 0.11); color: #9E0B24; font-weight: 800;"
        if v >= 3.0:
            return "background-color: rgba(212, 136, 6, 0.14); color: #7A4B00; font-weight: 800;"
        if v > 0.0:
            return "color: #075C2E; font-weight: 750;"
        return "color: #3F3F46;"

    def _nlp_style(val: object) -> str:
        if val is None or pd.isna(val):
            return "color: #3F3F46;"
        v = float(val)
        if v >= 0.12:
            return "background-color: rgba(10, 122, 62, 0.12); color: #075C2E; font-weight: 800;"
        if v <= -0.12:
            return "background-color: rgba(196, 18, 48, 0.10); color: #9E0B24; font-weight: 800;"
        return "color: #18181B; font-weight: 650;"

    styler = df.style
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
    color = ACTION_COLORS.get(action, "#3F3F46")
    out = f'<span class="pill" style="color:{color};border-color:{color};">{html.escape(action)}</span>'
    if protective_override:
        out += f'<span class="pill pill-override">{SVG_ICONS["shield"]}BLOKADA OCHRONNA</span>'
    if is_gemini:
        out += f'<span class="pill pill-gemini">{SVG_ICONS["ai"]}Gemini AI</span>'
    if hitl_status:
        h_col = HITL_BADGE_COLORS.get(hitl_status, "#3F3F46")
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
    ico_colors = {
        "shield": "#C41230",
        "target": "#A66A00",
        "chart": "#0A0A0A",
        "globe": "#0E7490",
        "news": "#9A5200",
        "ai": "#A66A00",
        "dot": "#3F3F46",
    }
    sections = _split_rationale_into_sections(rationale)
    rows = [
        (
            f'<div class="rationale-row">'
            f'<span class="rationale-ico" style="color:{ico_colors.get(mark, "#0A0A0A")};">{SVG_ICONS.get(mark, SVG_ICONS["dot"])}</span>'
            f'<div><span class="rationale-label">{html.escape(lbl)}:</span> {html.escape(body)}</div>'
            f'</div>'
        )
        for mark, lbl, body in sections
    ]
    box_cls = "rationale-box override" if protective_override else "rationale-box"
    render_html_safe(f'<div class="{box_cls}">{"".join(rows)}</div>')


def render_alert_box(title: str, message: str, severity: str = "CRITICAL") -> None:
    """Renderuje czytelny, sformatowany blok alertu z minimalistyczną ikoną SVG."""
    cls = "alert-strip"
    ico_name, ico_col = "alert", "#C41230"
    if severity == "WARNING":
        cls += " warning"
        ico_name, ico_col = "alert", "#CC6D00"
    elif severity == "OPPORTUNITY":
        cls += " opportunity"
        ico_name, ico_col = "target", "#0A7A3E"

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


def apply_chart_theme(fig: go.Figure, height: int = 340, title: str = "") -> go.Figure:
    """Nakłada spójny, wysokokontrastowy jasny motyw Swiss Soft na każdy wykres Plotly."""
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, Helvetica Neue, Segoe UI, Arial, sans-serif", color="#0A0A0A", size=12),
        title=dict(
            text=title,
            x=0.015,
            xanchor="left",
            y=0.96,
            yanchor="top",
            font=dict(size=13.5, color="#0A0A0A"),
        ) if title else None,
        height=height,
        margin=dict(l=18, r=18, t=58 if title else 22, b=24),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#111111", font=dict(color="#0A0A0A", size=12)),
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor="#C9C9C2",
            borderwidth=1,
            font=dict(size=11.5, color="#0A0A0A"),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#E2E2DA",
        showline=True,
        linecolor="#111111",
        linewidth=1,
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#27272A", size=11.5),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#E2E2DA",
        showline=True,
        linecolor="#111111",
        linewidth=1,
        zeroline=False,
        tickfont=dict(family="JetBrains Mono, Consolas, monospace", color="#27272A", size=11.5),
    )
    return fig


def format_usd(value: float) -> str:
    if abs(value) >= 1000:
        return f"${value:,.2f}"
    if abs(value) >= 1:
        return f"${value:,.4f}"
    return f"${value:,.6f}"
