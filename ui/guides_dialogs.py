"""
Ustrukturyzowane okna instruktażowe i konfiguracyjne dostępne bezpośrednio z panelu bocznego (sidebar):
  1) Ogólna instrukcja korzystania z aplikacji (krok po kroku, mapa zakładek, podpięcie AI/E-mail i hostingu, HITL),
  2) Przewodnik metodologiczny do pisania pracy magisterskiej (część teoretyczna, architektura,
     badania ilościowe i ekonometryczne, badania UX/XAI/HITL oraz ograniczenia),
  3) Bezpieczna konfiguracja AI (Gemini) i Poczty E-mail (SMTP) — wspierająca tryb Zero-Config
     poprzez sekrety po stronie serwera (.env / st.secrets / zmienne środowiskowe hostingu).
"""

from __future__ import annotations

import html as html_lib
import re
from typing import Any

import streamlit as st

from config import (
    get_gemini_api_key,
    get_smtp_server_config,
    is_gemini_server_managed,
)
from database.db_manager import DatabaseManager
from modules.notifier import EmailSMTPChannel
from ui.styles import render_html_safe, render_kpi_card


HOSTING_SECRETS_TOML_EXAMPLE = """# Wklej w Streamlit Community Cloud → Settings → Secrets
# (lub ustaw jako zmienne środowiskowe w Cloud Run / Render / lokalnym pliku Agent/.env)
# NIGDY nie wpisuj kluczy ani haseł bezpośrednio w kodzie w repozytorium GitHub!

GEMINI_API_KEY = "AIzaSy...twoj_klucz_gemini..."

# Wysyłka raportów e-mail (np. dedykowane konto Gmail + 16-znakowe Hasło Aplikacji Google)
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = "587"
SMTP_USER = "twoj.doradca.ai@gmail.com"
SMTP_PASSWORD = "xxxx xxxx xxxx xxxx"
SMTP_FROM = "twoj.doradca.ai@gmail.com"
"""


def _format_inline_html(text: str) -> str:
    """Bezpiecznie escapuje tekst i zamienia **pogrubienie** oraz `kod` na czysty HTML Swiss Soft."""
    escaped = html_lib.escape(str(text))
    escaped = re.sub(
        r"`([^`]+)`",
        r"<code style='background:var(--sw-surface-alt);color:var(--sw-ink);border:1px solid var(--sw-hair);padding:0 4px;border-radius:4px;font-family:JetBrains Mono,Consolas,monospace;font-size:0.82em;'>\1</code>",
        escaped,
    )
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong style='color:var(--sw-ink);'>\1</strong>", escaped)
    return escaped


def _render_guide_cards_html(cards: list[dict[str, Any]]) -> str:
    """Renderuje listę czytelnych kart w stylistyce Swiss Soft (Light & Dark Glass)."""
    blocks: list[str] = []
    accent_map = {
        "dark": "var(--sw-ink)",
        "gold": "var(--sw-gold)",
        "green": "var(--sw-green)",
        "red": "var(--sw-red)",
        "blue": "#0E7490",
    }
    for c in cards:
        accent = accent_map.get(str(c.get("accent", "dark")), "var(--sw-ink)")
        tag = html_lib.escape(str(c.get("tag", "")))
        title = html_lib.escape(str(c.get("title", "")))
        intro = _format_inline_html(str(c.get("intro", ""))) if c.get("intro") else ""
        bullets = c.get("bullets") or []
        tip = str(c.get("tip", "") or "")

        bullets_html = ""
        if bullets:
            lis = []
            for item in bullets:
                if isinstance(item, tuple) and len(item) == 2:
                    k_lbl, desc = item
                    lis.append(
                        f"<li style='margin:4px 0;line-height:1.5;color:var(--sw-body);'>"
                        f"<strong style='color:var(--sw-ink);'>{html_lib.escape(str(k_lbl))}:</strong> "
                        f"{_format_inline_html(str(desc))}</li>"
                    )
                else:
                    lis.append(
                        f"<li style='margin:4px 0;line-height:1.5;color:var(--sw-body);'>{_format_inline_html(str(item))}</li>"
                    )
            bullets_html = f"<ul style='margin:7px 0 4px 0;padding-left:18px;font-size:0.86rem;'>{''.join(lis)}</ul>"

        tip_html = (
            f"<div style='margin-top:8px;padding-top:7px;border-top:1px dashed var(--sw-hair-strong);font-size:0.81rem;color:var(--sw-muted);line-height:1.48;'>"
            f"<strong style='color:var(--sw-ink);'>Wskazówka:</strong> {_format_inline_html(tip)}</div>"
            if tip
            else ""
        )

        blocks.append(
            f"<div style='background:var(--sw-surface);backdrop-filter:blur(14px);border:1px solid var(--sw-hair);border-left:5px solid {accent};border-radius:12px;"
            f"box-shadow:var(--sw-glass-shadow);padding:12px 15px;margin-bottom:10px;'>"
            f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:5px;'>"
            f"<span class='gloss-tag'>{tag}</span>"
            f"<span style='font-size:0.95rem;font-weight:850;color:var(--sw-ink);'>{title}</span>"
            f"</div>"
            f"{f'<div style=\"font-size:0.87rem;line-height:1.52;color:var(--sw-body);\">{intro}</div>' if intro else ''}"
            f"{bullets_html}"
            f"{tip_html}"
            f"</div>"
        )
    return "".join(blocks)


def get_user_guide_content() -> dict[str, list[dict[str, Any]]]:
    """Zwraca czystą, praktyczną instrukcję obsługi aplikacji (bez zagadnień hostingu ani konfiguracji technicznej)."""
    return {
        "Szybki start": [
            {
                "tag": "KROK 1",
                "accent": "gold",
                "title": "Wybierz portfel w panelu bocznym",
                "intro": "Aplikacja uruchamia się na gotowym Portfelu Demo, ale w każdej chwili możesz pracować na własnych danych:",
                "bullets": [
                    ("Profil użytkownika lub szybki podgląd", "Możesz testować aplikację natychmiast bez logowania albo kliknąć „Zaloguj / Utwórz profil” w prawym górnym rogu ekranu, aby zapisać swój portfel, Symulator, decyzje HITL i raporty na koncie (z opcją automatycznego przeniesienia dotychczasowych zmian z bieżącej sesji)."),
                    ("Własny portfel demo", "W panelu bocznym (wysuwanym ikoną » w lewym górnym rogu) w sekcji „Portfele” kliknij „Stwórz / edytuj portfel demo” — dodaj posiadane aktywa, ich ilości oraz średnie ceny zakupu. Kolejne transze tego samego aktywa zostaną automatycznie uśrednione."),
                    ("Własne portfele publiczne", "Przełącz źródło na „Własne portfele” i wklej publiczne adresy Ethereum, Arbitrum, Polygon, Solana lub klucze publiczne Bitcoin xpub/ypub/zpub. System sam rozpozna sieci i zsumuje salda."),
                ],
                "tip": "Nigdy nie podawaj kluczy prywatnych ani fraz seed — aplikacja działa wyłącznie w trybie odczytu.",
            },
            {
                "tag": "KROK 2",
                "accent": "dark",
                "title": "Nawiguj paskiem modułów i korzystaj ze Streszczenia AI",
                "intro": "Po lewej stronie ekranu znajduje się pływający pasek modułów (po najechaniu rozwija pełne nazwy od najważniejszych narzędzi dziennych po konfigurację i raporty), a w prawym dolnym rogu — dwa stałe przyciski AI:",
                "bullets": [
                    ("Streszczenie AI (prawy dolny róg)", "Zawsze powiązane z aktualnie przeglądaną zakładką — jedno kliknięcie wyświetla zakres analizowanych danych i tłumaczy bieżące tabele lub wykresy na 3–4 krótkie punkty po polsku."),
                    ("Zapytaj Agenta AI", "Globalny czat otwierany w lekkim oknie nad dowolną stroną, mający dostęp do bieżących danych portfela, ryzyka i rekomendacji."),
                    ("Odświeżanie i wybór silnika NLP", "Przycisk „Odśwież analizę rynku” w panelu bocznym pobiera najnowsze notowania i newsy; domyślnym silnikiem jest hybryda FinBERT + Gemini (55/45), a w „Ustawieniach zaawansowanych” możesz przełączyć go także na Automatyczny, FinBERT, Gemini lub Leksykon."),
                ],
            },
            {
                "tag": "KROK 3",
                "accent": "green",
                "title": "Przejrzyj stan portfela, alerty i podejmij decyzje",
                "intro": "Zakładka „Portfel” to główne centrum dowodzenia Twoimi pozycjami:",
                "bullets": [
                    ("Karty KPI i Alerty", "Sprawdź wartość portfela, dzienne ryzyko VaR 95%, koncentrację HHI oraz panel aktywnych alertów, w tym progi Stop-Loss / Take-Profit i ostrzeżenie przed efektem dyspozycji. Każdy alert zamkniesz przyciskiem OK."),
                    ("Spersonalizowane rekomendacje do decyzji", "Rozwiń wybraną pozycję, przeczytaj 4 zwięzłe punkty — wniosek i konkretny plan działania dopasowany do udziału pozycji, kwoty redukcji/transzy w USD, płynności i progów SL/TP, technikę i ryzyko, sentyment i makro oraz mierzalny warunek zmiany decyzji (z poziomami cenowymi SMA20/SMA50) — a następnie zapisz swój wybór: Zatwierdź, Odrzuć lub Odłóż."),
                    ("Symulator sprzedaży", "Zanim zmniejszysz pozycję, zasymuluj częściową lub pełną sprzedaż do USDT, złota PAXG lub gotówki Fiat z szacunkiem 19% PIT-38 i zobacz natychmiastowy wpływ na ryzyko portfela."),
                ],
            },
            {
                "tag": "KROK 4",
                "accent": "blue",
                "title": "Szukaj okazji na rynku i testuj pomysły w Symulatorze",
                "intro": "Chcesz ocenić zakup nowym kapitałem niezależnie od posiadanych już aktywów?",
                "bullets": [
                    ("Zakładka Okazje", "Skanuje najpłynniejsze kryptowaluty z całego rynku w separacji od Twojego portfela — przy każdej walucie wyświetla krótkie wyjaśnienie czym jest projekt i czego dotyczy oraz oddziela potwierdzone wyprzedania i wybicia od ryzykownych spadających noży."),
                    ("Śledzone i Symulator", "Dodawaj dowolne projekty przez wyszukiwarkę w „Śledzonych” oraz sprawdzaj wirtualne zakupy w „Symulatorze”, porównując prowadzenie pozycji przez AI z pasywnym trzymaniem."),
                ],
            },
            {
                "tag": "KROK 5",
                "accent": "gold",
                "title": "Dopasuj strategię i włącz automatyczne raporty e-mail (08:00 / 20:00)",
                "intro": "W zakładce „Reguły decyzji” wybierz jeden z 5 gotowych profili strategii (Defensywny, Zbalansowany, Techniczny, Kontrariański, Agresywny) lub dostrój progi ręcznie, a w zakładce „Raporty” ustaw wysyłkę Executive Digest od „Prywatny Doradca Portfelowy”:",
                "bullets": [
                    ("Wysyłka ręczna lub automatyczna (08:00 / 20:00)", "Po zalogowaniu na własny profil wpisz swój adres e-mail, wysyłaj raporty na żądanie lub włącz cykliczną wysyłkę automatyczną rano (08:00), wieczorem (20:00) albo dwa razy dziennie (czas polski). Każdy raport otwiera ludzki, 4-sekcyjny komentarz doradczy łączący nastroje z newsów, wskaźniki, szanse i wnioski oraz Top 5 okazji z opisami projektów. Bez logowania dostępny jest lokalny podgląd oraz pobieranie plików HTML i TXT."),
                    ("Czat z Agentem AI i Streszczenie AI", "Oba pływające przyciski w prawym dolnym rogu działają w każdej zakładce — jednym kliknięciem streścisz bieżący ekran albo dopytasz Agenta o konkretny wskaźnik, ryzyko lub pozycję."),
                    ("Działanie Systemu i Słownik pojęć", "W zakładce „Działanie Systemu” obejrzysz prosty, animowany schemat współpracy modeli na przykładzie Zgodnego wzrostu i Blokady Ochronnej, a pod znakiem zapytania (?) oraz w „Słowniku” sprawdzisz definicję każdej miary."),
                ],
            },
        ],
        "Mapa zakładek": [
            {
                "tag": "PORTFEL · OKAZJE",
                "accent": "dark",
                "title": "1–2. Portfel oraz Okazje — codzienne centrum decyzji",
                "intro": "„Portfel” prezentuje wycenę, średnie ceny zakupu i PnL, ryzyko VaR/CVaR/HHI, alokację, korelacje, Symulator sprzedaży oraz spersonalizowane rekomendacje HITL (z udziałem %, kwotami w USD i poziomami SMA20/SMA50). „Okazje” skanują płynne kryptowaluty z całego rynku w separacji od portfela (wyprzedania, wybicia, filtr Spadającego Noża).",
            },
            {
                "tag": "NEWSY · WYKRES · ŚLEDZONE",
                "accent": "green",
                "title": "3–5. Newsy i Makro, Wykres oraz Śledzone",
                "intro": "„Newsy i Makro” rozdziela portale informacyjne, media społecznościowe (Bluesky, Mastodon, Reddit, X) oraz barometry GPR i Fear & Greed. „Wykres” pokazuje świece OHLC, SMA/EMA, RSI, MACD i znaczniki newsów. „Śledzone” pozwala wyszukiwać i dodawać dowolne aktywa do monitoringu.",
            },
            {
                "tag": "BACKTEST · SYMULATOR · EVENT STUDY",
                "accent": "blue",
                "title": "6–8. Backtest, Symulator oraz Event Study",
                "intro": "„Backtest” porównuje skuteczność Agenta AI z Buy & Hold, samą techniką, portfelem MPT i indeksem S&P 500 oraz zestawia modele NLP. „Symulator” testuje wirtualne zakupy z opcją reinwestycji. „Event Study” przeprowadza estymację OLS, weryfikację 5 założeń przed testem t-Studenta oraz testy odporne BMP i Wilcoxona.",
            },
            {
                "tag": "DZIAŁANIE · REGUŁY · RAPORTY",
                "accent": "gold",
                "title": "9–11. Działanie Systemu, Reguły decyzji oraz Raporty",
                "intro": "„Działanie Systemu” obrazowo (animowany schemat + podgląd na żywych danych) tłumaczy współpracę modeli. „Reguły decyzji” oferują 5 gotowych profili strategii, wskaźnik apetytu na ryzyko (0–100) oraz precyzyjne strojenie wag Matrycy, Blokady Ochronnej i alertów. „Raporty” obsługują wysyłkę ręczną i cykliczną (08:00 / 20:00) oraz audyt decyzji HITL.",
            },
        ],
        "Bezpieczeństwo i nadzór": [
            {
                "tag": "TYLKO ODCZYT",
                "accent": "green",
                "title": "Brak dostępu do środków, prywatność sesji i pełna kontrola",
                "intro": "Aplikacja pełni wyłącznie funkcję doradczą — nigdy nie składa automatycznych zleceń kupna ani sprzedaży.",
                "bullets": [
                    ("Wyłącznie adresy publiczne", "Odczyt portfela korzysta jedynie z adresów publicznych i kluczy rozszerzonych watch-only. Klucze prywatne (xprv/yprv/zprv) są automatycznie blokowane."),
                    ("Własny profil i prywatność danych", "Możesz korzystać od razu w tymczasowej sesji Gościa albo w 15 sekund utworzyć własny profil przyciskiem „Zaloguj / Utwórz profil” w prawym górnym rogu (z przeniesieniem bieżącego portfela). Dane każdego konta są w pełni odizolowane od pozostałych użytkowników, hasła są bezpiecznie hashowane, a po kliknięciu swojego loginu w prawym górnym rogu możesz zmienić hasło lub pobrać kopię zapasową bazy (.db)."),
                    ("Obiektywny sygnał rynkowy", "Średnia cena zakupu służy wyłącznie do liczenia PnL, alertów Stop-Loss / Take-Profit i ostrzeżeń przed efektem dyspozycji — nigdy nie zniekształca obiektywnej oceny rynku."),
                ],
            },
        ],
    }


def get_thesis_guide_content() -> dict[str, list[dict[str, Any]]]:
    """
    Zwraca rozbudowany przewodnik metodologiczny pod pisanie pracy magisterskiej:
    jakie zagadnienia teoretyczne, architektoniczne, ilościowe, badania UX/XAI/HITL
    oraz ograniczenia warto sprawdzić i opisać na podstawie aplikacji (w pełni ogólnie).
    """
    return {
        "1. Teoria (Rozdz. 1–2)": [
            {
                "tag": "ROZDZ. 1 · RYNEK KRYPTO",
                "accent": "gold",
                "title": "Specyfika rynku kryptowalut względem finansów tradycyjnych",
                "intro": "W części teoretycznej warto wyraźnie osadzić, dlaczego klasyczne modele finansowe wymagają adaptacji na rynku aktywów cyfrowych:",
                "bullets": [
                    ("Ciągłość notowań i rozkłady zwrotów", "Handel 24/7, wyższa zmienność roczna, częste grube ogony rozkładu (leptokurtoza) oraz asymetria (skośność) — kluczowe uzasadnienie dla sprawdzania założeń przed testem t-Studenta."),
                    ("Korelacje w okresach stresu", "W czasie krachów korelacje między kryptowalutami rosną w stronę +1, co ogranicza dywersyfikację wewnątrz krypto i uzasadnia rolę bezpiecznych przystani (stablecoiny, stokenizowane złoto)."),
                    ("Fundament klasycznych finansów", "Teoria portfelowa MPT Markowitza, model CAPM (Beta, Treynor, Alfa Jensena) oraz miary Sharpe, Sortino, Calmar i Information Ratio jako punkty odniesienia."),
                ],
            },
            {
                "tag": "ROZDZ. 1 · ANALIZA ILOŚCIOWA",
                "accent": "dark",
                "title": "Wskaźniki techniczne OHLC i miary ryzyka portfelowego",
                "intro": "Opisz formalne definicje i ekonomiczny sens miar zaimplementowanych w systemie:",
                "bullets": [
                    ("Analiza trendu, impetu i odchyleń", "Średnie kroczące SMA/EMA (Golden/Death Cross), oscylatory RSI, MACD, Williams %R i Stochastic, siła trendu ADX, zmienność ATR oraz Z-Score i wstęgi Bollingera %B."),
                    ("Zarządzanie ryzykiem portfela", "Historyczny Value at Risk (VaR 95%/99%), Expected Shortfall (CVaR 95% — ryzyko ogonowe), koncentracja Herfindahla-Hirschmana (HHI) oraz macierz korelacji."),
                ],
            },
            {
                "tag": "ROZDZ. 1–2 · BEHAWIORALNE I GPR",
                "accent": "red",
                "title": "Finanse behawioralne, nastroje, GPR i metodyka Event Study",
                "intro": "Kluczowy most teoretyczny uzasadniający budowę systemu hybrydowego zamiast czysto technicznego:",
                "bullets": [
                    ("Błędy poznawcze inwestorów", "Efekt dyspozycji (Odean, 1998 — przedwczesna sprzedaż zysków i przetrzymywanie strat), koszt utopiony oraz emocje stadne (Crypto Fear & Greed Index)."),
                    ("Ryzyko geopolityczne (GPR)", "Indeks Caldary i Iacoviello (2022) jako bodziec szokowy wyprzedzający reakcję opóźnionych wskaźników cenowych."),
                    ("Metodyka Event Study", "Ramy Campbella, Lo i MacKinlaya (1997): model normalnej stopy zwrotu (Model Rynkowy OLS vs Constant-Mean), stopy ponadprzeciętne AR/CAR/CAAR oraz dobór testów parametrycznych vs odpornych/nieparametrycznych."),
                ],
            },
            {
                "tag": "ROZDZ. 2 · MAS, NLP, XAI I HITL",
                "accent": "blue",
                "title": "Systemy wieloagentowe, NLP/LLM, wyjaśnialna AI (XAI) i nadzór człowieka",
                "intro": "Przedstaw ramy koncepcyjne inteligentnych systemów wspomagania decyzji finansowych:",
                "bullets": [
                    ("Ewolucja metod NLP w finansach", "Porównaj podejście słownikowe (leksykon), domenowy model transformatorowy (FinBERT — Araci, 2019), modele LLM (Gemini) oraz korzyści z łączenia ich w zespół hybrydowy (ensemble)."),
                    ("Architektura MAS, XAI i HITL", "Podział ról agentów, zasada wyjaśnialności (Explainable AI — przeciwdziałanie „czarnej skrzynce”) oraz paradygmat Human-in-the-Loop zgodny z założeniami regulacyjnymi (np. AI Act)."),
                ],
            },
        ],
        "2. System (Rozdz. 3)": [
            {
                "tag": "ROZDZ. 3 · ARCHITEKTURA",
                "accent": "gold",
                "title": "Jakie mechanizmy aplikacji warto szczegółowo opisać",
                "intro": "Powiąż każdy komponent implementacji z teorią z rozdziałów 1–2:",
                "bullets": [
                    ("Przepływ informacji między modelami", "5 etapów (zrzut/schemat z zakładki „Działanie Systemu”): źródła danych → 3 niezależne modele → Matryca Decyzyjna i Blokada Ochronna → warstwa wyjaśniająca Gemini AI → nadzór człowieka HITL."),
                    ("Matryca Decyzyjna, 5 profili strategii i Blokada Ochronna", "Formalny zapis wzoru na wynik łączny oraz reguł: Silne Potwierdzenie, Blokada Ochronna (Protective Override) i Rotacja do Safe Haven — z 5 profilami strategii (Defensywny, Zbalansowany, Techniczny, Kontrariański, Agresywny) i wskaźnikiem apetytu na ryzyko 0–100 w module „Reguły decyzji”."),
                    ("Spersonalizowane uzasadnienia XAI i separacja Okazji", "Wyjaśnij, jak generator 4-punktowych rekomendacji łączy obiektywny sygnał rynkowy z realnym kontekstem portfela (udział %, sugerowana kwota redukcji/transzy w USD, dostępna płynność, progi SL/TP i mierzalne poziomy cenowe SMA20/SMA50) oraz dlaczego „Portfel” jest oddzielony od skanera „Okazje”."),
                    ("Bezpieczeństwo, chmura, raporty 08:00/20:00 i FinOps", "Tryb Read-Only (blokada kluczy prywatnych HD), domyślna hybryda FinBERT + Gemini (55/45) wbudowana w kontener (PyTorch CPU-only + `safetensors`), trwałe profile w Google Cloud Storage (`PBKDF2-HMAC-SHA256`, atomowe snapshoty WAL-safe `sqlite3.backup()`), bezkosztowe cykliczne raporty `08:00/20:00` (Cloud Run Job + Cloud Scheduler z 1× współdzieloną ekstrakcją rynku i idempotentnością 4 h) oraz współdzielony cache AI/SMTP z budżetem FinOps."),
                ],
            },
            {
                "tag": "ROZDZ. 3 · PERSPEKTYWA BIZNESOWA",
                "accent": "green",
                "title": "Wartość biznesowa i użyteczność decyzyjna",
                "intro": "Warto dodać podrozdział biznesowy odpowiadający na pytanie „po co i dla kogo powstał system”:",
                "bullets": [
                    ("Redukcja przeciążenia informacyjnego", "Rynek 24/7 generuje setki bodźców dziennie — automatyczne raporty Executive Digest o 08:00 (po zamknięciu świecy dobowej UTC i sesji azjatyckiej) oraz 20:00 (w trakcie sesji USA), spersonalizowane 4-punktowe karty z planem działania i alerty znacząco skracają czas analizy."),
                    ("Koszty i skalowalność operacyjna", "Porównanie darmowych źródeł i lokalnego FinBERTa z API LLM (wspólny cache SQLite, batching i 1× ekstrakcja rynku w Cloud Run Job dla wszystkich subskrybentów) oraz rola symulatora sprzedaży What-If."),
                ],
            },
        ],
        "3. Badania ilościowe (Rozdz. 4)": [
            {
                "tag": "BADANIE 1 · BACKTESTING",
                "accent": "dark",
                "title": "Porównanie z benchmarkami, badanie ablacyjne i analiza wrażliwości profili",
                "intro": "Zbadaj nie tylko sam zwrot, lecz także odporność strategii i wpływ różnych ustawień Matrycy Decyzyjnej:",
                "bullets": [
                    ("Benchmarki i badanie ablacyjne", "Zestaw Hybrydowego Agenta AI (Technika + NLP + GPR) z: (1) pasywnym Buy & Hold, (2) samą Analizą Techniczną (izoluje wpływ modułu NLP+GPR), (3) portfelem MPT oraz (4) benchmarkiem tradycyjnym S&P 500."),
                    ("Koszty i miary skorygowane o ryzyko", "Uwzględnij prowizje i poślizg (bps) oraz raportuj łącznie: zwrot całkowity, CAGR, Max Drawdown, Sharpe, Sortino, Calmar, Information Ratio i CAPM (Beta, Treynor, Alfa)."),
                    ("Walidacja OOS, Walk-Forward i Stress-Test", "Sprawdź powtarzalność w oknie Out-of-Sample, w walidacji kroczącej Walk-Forward (różne fazy rynku) oraz szybkość reakcji Blokady Ochronnej w Stress-Teście krachu."),
                    ("Analiza wrażliwości 5 profili Matrycy Decyzyjnej", "W zakładce „Reguły decyzji” kolejno aktywuj i zapisuj 5 profili strategii (Defensywny, Zbalansowany, Techniczny, Kontrariański, Agresywny), a następnie w „Backtest” porównaj ich wyniki w tabeli (zwrot, Max Drawdown, Sharpe, Sortino, liczba transakcji, średni udział Safe Haven) — wykażesz, jak apetyt na ryzyko i wagi Technika/NLP/F&G wpływają na relację zysku do obsunięcia."),
                ],
            },
            {
                "tag": "BADANIE 2 · EVENT STUDY",
                "accent": "blue",
                "title": "Ekonometryczny Event Study — weryfikacja 5 założeń przed testem t-Studenta",
                "intro": "Kluczowy standard metodologiczny w dedykowanej zakładce „Event Study”:",
                "bullets": [
                    ("Dobór modelu i okien", "Porównaj Model Rynkowy OLS (z dobranym benchmarkiem, np. BTC dla altcoinów lub S&P 500 dla BTC) z Modelem Stałej Średniej oraz zbadaj wrażliwość wyników na szerokość okna zdarzenia [t₁, t₂] i estymacji L₁."),
                    ("Obowiązkowa checklista 5 założeń", "Sprawdź i opisz przed testem t: (1) normalność CAR (Shapiro-Francia, Jarque-Bera), (2) skośność i kurtozę nadwyżkową, (3) warunki OLS Gauss-Markova (Durbin-Watson, Ramsey RESET, R²), (4) heteroskedastyczność (Breusch-Pagan, White + odporne błędy HC3) oraz (5) obserwacje odstające (IQR, |Z|>3, dystans Cooka + wrażliwość CAAR bez outlierów)."),
                    ("Właściwy test wnioskowania", "Uzasadnij wybór między klasycznym testem t-Studenta, testem standaryzowanym BMP (odpornym na heteroskedastyczność zdarzeniową) a nieparametrycznym testem Wilcoxona (przy odrzuceniu normalności)."),
                ],
                "tip": "Skorzystaj z przycisków eksportu CSV w zakładce Event Study — tabele wyników i checklisty założeń trafią wprost do Rozdziału 4.",
            },
            {
                "tag": "BADANIE 3 · NLP I PAPER TRADING",
                "accent": "green",
                "title": "Benchmark silników NLP oraz symulacja na żywo (Paper Trading)",
                "intro": "Połącz analizę historyczną z weryfikacją jakościową modeli językowych i testem w czasie rzeczywistym:",
                "bullets": [
                    ("Porównanie silników NLP", "Oceń stopień zgodności klasyfikacji i korelację wyników Leksykonu, FinBERTa oraz Gemini (eksport CSV) wraz z analizą przypadków brzegowych (nagłówki regulacyjne, geopolityczne, sarkazm)."),
                    ("Testy Paper Trading i trafność decyzji", "Porównaj rozliczenie decyzji „Na plus / Na minus” (w tym uniknięte spadki) oraz wynik portfela w wariancie z reinwestycją wg AI wobec pasywnego trzymania."),
                ],
            },
            {
                "tag": "HIPOTEZY I PROTOKÓŁ",
                "accent": "gold",
                "title": "Proponowane hipotezy badawcze (H1–H4) i zamrożenie próby danych",
                "intro": "Sformułuj mierzalne hipotezy weryfikowalne wprost tabelami z aplikacji:",
                "bullets": [
                    ("H1 (Ablacja i ochrona kapitału)", "Włączenie modułu NLP+GPR oraz Blokady Ochronnej ogranicza Max Drawdown i poprawia relację zysku do ryzyka (Sharpe / Sortino / Calmar) względem samej analizy technicznej oraz pasywnego Buy & Hold."),
                    ("H2 (Ekonometryczna reakcja informacyjna)", "Zdarzenia o silnym egzogenicznym sentymencie NLP wywołują istotną ponadprzeciętną stopę zwrotu CAAR w krótkim oknie zdarzenia, przy czym dobór testu (t-Student vs BMP/Wilcoxon) wynika z formalnej weryfikacji 5 założeń."),
                    ("H3 (Użyteczność i XAI)", "Interfejs z 4-punktowymi wyjaśnieniami, kontekstowym Streszczeniem AI i wizualizacją Działania Systemu osiąga akceptowalny wynik użyteczności (SUS ≥ 68 pkt) i obniża subiektywne obciążenie poznawcze (NASA-TLX)."),
                    ("Zamrożenie spójnego pakietu CSV", "Ponieważ aplikacja działa na żywych notowaniach, wyeksportuj w jednym dniu komplet plików CSV (Backtest, Event Study, Benchmark NLP) oraz zrzuty ekranu, aby wszystkie tabele w Rozdziale 4 miały identyczny horyzont czasowy."),
                ],
            },
        ],
        "4. Badania UX, XAI i HITL": [
            {
                "tag": "UX · KWESTIONARIUSZ SUS",
                "accent": "gold",
                "title": "Ocena użyteczności interfejsu skalą SUS (System Usability Scale)",
                "intro": "Badanie UX świetnie wzmacnia pracę magisterską, pokazując nie tylko „czy model liczy”, ale czy realny użytkownik potrafi z niego skorzystać:",
                "bullets": [
                    ("Standard SUS (Brooke, 1996)", "10 krótkich stwierdzeń w skali Likerta 1–5 dających syntetyczny wynik 0–100 pkt (próg akceptowalności: ≥ 68 pkt; wynik > 80 pkt oznacza bardzo wysoką użyteczność)."),
                    ("Wielkość próby", "Według reguły Nielsena już 5–8 uczestników w badaniu jakościowym pozwala wykryć ok. 85% głównych barier UX, a ankieta SUS na grupie 15–30 osób daje czytelny rozkład statystyczny (średnia, mediana, porównanie początkujących vs zaawansowanych)."),
                ],
            },
            {
                "tag": "UX · TESTY SCENARIUSZOWE",
                "accent": "blue",
                "title": "Testy zadaniowe (Task-Based Usability) i obciążenie poznawcze (NASA-TLX)",
                "intro": "Zamiast pytać ogólnie „czy strona się podoba”, zmierz mierzalne wykonanie typowych zadań decyzyjnych:",
                "bullets": [
                    ("Przykładowe zadania testowe", "Poproś badanych bez podpowiedzi o: (1) wskazanie najbardziej ryzykownej pozycji w portfelu, (2) wyjaśnienie własnymi słowami dlaczego pojawiła się konkretna rekomendacja, (3) zasymulowanie częściowej sprzedaży i odczyt wpływu na VaR, (4) znalezienie okazji rynkowej poza portfelem oraz (5) wygenerowanie raportu."),
                    ("Miary ilościowe UX", "Wskaźnik ukończenia zadania (Task Success Rate %), czas wykonania (Time-on-Task), liczba błędów/kliknięć oraz protokół głośnego myślenia (Think-Aloud Protocol) do identyfikacji niejasnych etykiet."),
                    ("Obciążenie poznawcze (NASA-TLX)", "Krótka ankieta porównująca subiektywny wysiłek umysłowy i stres decyzyjny podczas samodzielnej analizy wykresu + portali newsowych wobec korzystania z 4-punktowych kart i raportu Executive Digest."),
                ],
            },
            {
                "tag": "XAI · ZAUFANIE I HITL",
                "accent": "green",
                "title": "Ewaluacja wyjaśnialności (XAI), zaufania i odporności na automation bias",
                "intro": "System działa w modelu Human-in-the-Loop — warto zbadać, jak użytkownik reaguje na wyjaśnienia AI:",
                "bullets": [
                    ("Test porównawczy A/B wyjaśnień", "Sprawdź, czy użytkownicy lepiej rozumieją decyzję i oceniają ją jako bardziej wiarygodną, gdy widzą 4-punktowe uzasadnienie, kontekstowe „Streszczenie AI” i animację „Działanie Systemu”, w porównaniu do samej etykiety „KUP / SPRZEDAJ”."),
                    ("Wskaźnik zgodności HITL i badanie podłużne (longitudinalne)", "Dzięki trwałym profilom użytkowników w Google Cloud Storage możesz przeprowadzić 2–4-tygodniowy pilotaż na grupie ~10 testerów i przeanalizować (za ich zgodą, anonimowo) realne logi decyzji HITL (odsetek zatwierdzeń vs odrzuceń, reakcje na Blokadę Ochronną, ochronę przed automation bias) oraz wyniki Paper Tradingu."),
                    ("Ocena czytelności raportu mobilnego", "Poproś uczestników o przeczytanie raportu e-mail na telefonie w 30 sekund i sprawdź, ile kluczowych informacji (decyzja, ryzyko, główny news, plan działania) potrafią odtworzyć."),
                ],
                "tip": "Wdrożenie na Google Cloud Run + Cloud Storage w trybie Zero-Config (z Twoimi kluczami w Secret Manager i trwałymi profilami) pozwala rozesłać jeden link ~10 testerom oraz promotorowi bez żadnej konfiguracji po ich stronie.",
            },
        ],
        "5. Ograniczenia i dyskusja": [
            {
                "tag": "KRYTYCZNA ANALIZA",
                "accent": "red",
                "title": "Jakie ograniczenia warto uczciwie omówić w zakończeniu pracy",
                "intro": "Świadome omówienie granic badania wzmacnia wiarygodność naukową pracy i przygotowuje na pytania z obrony:",
                "bullets": [
                    ("Asymetria długości danych", "Historyczne dane cenowe OHLC sięgają daleko wstecz, podczas gdy archiwa wiadomości RSS i wpisów z mediów społecznościowych mają krótsze pokrycie i wyższy poziom szumu."),
                    ("Wrażliwość parametrów i ryzyko przeuczenia", "Dobór wag Matrycy Decyzyjnej może zachowywać się odmiennie w różnych fazach cyklu rynkowego — dlatego kluczowa jest walidacja OOS, Walk-Forward i analiza wrażliwości."),
                    ("Zależność od zewnętrznych dostawców API", "Limity zapytań i zmiany polityk API (giełdy, social media, LLM) uzasadniają architekturę buforowania (SQLite) oraz deterministyczne mechanizmy fallback."),
                    ("Granice badań empirycznych i UX", "W backtestingu nie da się w 100% odwzorować płynności dużych zleceń ani stresu realnych pieniędzy, a w badaniu UX mała próba badanych ma charakter pilotażowy — warto podkreślić rolę HITL jako systemu wsparcia, nie gwarancji zysku."),
                ],
            },
            {
                "tag": "OBRONA PRACY",
                "accent": "gold",
                "title": "Typowe pytania komisji na obronie i gotowe linie argumentacji",
                "intro": "Warto przygotować krótkie, konkretne odpowiedzi oparte na architekturze naszego systemu:",
                "bullets": [
                    ("Dlaczego Matryca Decyzyjna zamiast sieci neuronowej typu black-box?", "W finansach kluczowa jest przejrzystość (XAI), odporność na przeuczenie na krótkich szeregach krypto oraz kontrola ryzyka — deterministyczna matryca z testowalnymi progami + Blokada Ochronna pozwala dokładnie wyjaśnić każdą decyzję."),
                    ("Jak zapobiegano look-ahead bias i błędowi selekcji?", "W backteście decyzja z końca dnia t jest realizowana od dnia t+1 przy realnym dryfie wag, a w Event Study wykluczono endogeniczne zdarzenia cenowe na rzecz egzogenicznego sentymentu NLP (potwierdzone 36 testami automatycznymi)."),
                    ("Dlaczego tryb Read-Only i HITL zamiast bota transakcyjnego?", "Eliminuje ryzyko utraty kluczy prywatnych, błędów egzekucji i odpowiedzialności regulacyjnej (AI Act / MiCA) — człowiek zatwierdza każdą rekomendację z pełnym uzasadnieniem i warunkiem zmiany decyzji."),
                    ("Dlaczego Cloud Run + Cloud Run Job + Cloud Storage zamiast Cloud SQL?", "W badaniu pilotażowym i fazie MVP minimalizuje koszty stałe (~1–30 zł/3 mies., a potem ~0–3 zł/mies. zamiast ~50–60 zł/mies. za Cloud SQL) przy pełnej izolacji baz SQLite per profil, atomowych backupach WAL-safe i bezkosztowych raportach 08:00/20:00."),
                ],
            },
        ],
    }


def _render_tabbed_guide(
    sections: dict[str, list[dict[str, Any]]],
    lead_caption: str,
    extra_code_by_tab: dict[str, str] | None = None,
) -> None:
    st.caption(lead_caption)
    tab_names = list(sections.keys())
    tabs = st.tabs(tab_names)
    for tab, name in zip(tabs, tab_names):
        with tab:
            render_html_safe(_render_guide_cards_html(sections[name]))
            if extra_code_by_tab and name in extra_code_by_tab:
                st.markdown("##### Gotowy szablon `Secrets` na hosting (Streamlit Cloud / Cloud Run / `.env`)")
                st.code(extra_code_by_tab[name], language="toml")


def _render_integrations_config_body(db: DatabaseManager) -> None:
    """Treść bezpiecznego okna konfiguracji AI (Gemini) oraz Poczty E-mail (SMTP)."""
    saved_email_cfg = db.get_setting("email_config", {})
    if not isinstance(saved_email_cfg, dict):
        saved_email_cfg = {}

    gemini_srv = is_gemini_server_managed()
    gemini_any = bool(get_gemini_api_key())
    srv_smtp = get_smtp_server_config()
    smtp_srv = bool(srv_smtp.get("managed_by_server"))
    smtp_ch = EmailSMTPChannel.from_db_or_env(db)
    smtp_ready = bool(smtp_ch.host and smtp_ch.user and smtp_ch.password)

    st.caption(
        "Bezpieczna konfiguracja integracji zewnętrznych. Na hostingu (np. Streamlit Cloud / Cloud Run) "
        "wklej swoje klucze raz w **Secrets** — wtedy każdy użytkownik ma od razu działające AI i wysyłkę e-mail, "
        "a żadne hasła nie pojawiają się w kodzie ani w interfejsie."
    )

    k1, k2 = st.columns(2, gap="medium")
    with k1:
        render_kpi_card(
            "Google Gemini AI",
            "Aktywne (serwer)" if gemini_srv else ("Aktywne (sesja)" if gemini_any else "Nieaktywne"),
            "Klucz pobrany bezpiecznie z .env / Secrets" if gemini_srv else ("Tymczasowy klucz sesji" if gemini_any else "Ustaw GEMINI_API_KEY w .env lub Secrets"),
            tone="good" if gemini_any else "warn",
        )
    with k2:
        render_kpi_card(
            "Serwer E-mail (SMTP)",
            "Gotowy (serwer)" if smtp_srv else ("Gotowy (lokalnie)" if smtp_ready else "Nieskonfigurowany"),
            "Działa dla każdego gościa bez podawania haseł" if smtp_srv else ("Zapisany lokalnie w SQLite" if smtp_ready else "Skonfiguruj poniżej lub w Secrets hostingu"),
            tone="good" if smtp_ready else "neutral",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    tab_smtp, tab_ai, tab_host = st.tabs([
        ":material/mail: Poczta E-mail SMTP",
        ":material/auto_awesome: Klucz Gemini AI",
        ":material/cloud_upload: Szablon Secrets",
    ])

    with tab_smtp:
        if smtp_srv:
            st.success(
                "Serwer wysyłkowy SMTP jest skonfigurowany bezpiecznie po stronie serwera (`.env` / `Secrets`). "
                "Każdy użytkownik aplikacji może od razu wpisać swój adres odbiorcy w zakładce **Raporty** i otrzymać e-mail — "
                "dane logowania nadawcy pozostają ukryte."
            )
        else:
            st.info(
                "Tryb lokalny (brak sekretów SMTP na serwerze). Dla Gmaila użyj `smtp.gmail.com`, port `587` oraz "
                "**16-znakowego Hasła Aplikacji Google** (Konto Google → Bezpieczeństwo → Weryfikacja dwuetapowa → Hasła do aplikacji)."
            )
            with st.form("sidebar_smtp_settings_form"):
                s1, s2 = st.columns([2.2, 1.0])
                s_host = s1.text_input("Serwer SMTP", value=str(saved_email_cfg.get("smtp_host") or "smtp.gmail.com"))
                s_port = s2.number_input("Port (STARTTLS)", min_value=1, max_value=65535, value=int(saved_email_cfg.get("smtp_port") or 587))
                s3, s4 = st.columns(2)
                s_user = s3.text_input("Login / adres nadawcy SMTP", value=str(saved_email_cfg.get("smtp_user") or ""))
                s_pass = s4.text_input("Hasło aplikacji SMTP", value="", type="password", placeholder="Wpisz 16-znakowe hasło aplikacji")
                c_ok, c_clr = st.columns([2.0, 1.0])
                save_smtp = c_ok.form_submit_button("Zapisz lokalną konfigurację SMTP", icon=":material/save:", type="primary", width="stretch")
                clear_smtp = c_clr.form_submit_button("Wyczyść SMTP", icon=":material/delete:", width="stretch")
                if save_smtp:
                    updated = dict(saved_email_cfg)
                    updated["smtp_host"] = s_host.strip()
                    updated["smtp_port"] = int(s_port)
                    updated["smtp_user"] = s_user.strip()
                    updated["smtp_from"] = s_user.strip()
                    if s_pass.strip():
                        updated["smtp_password"] = s_pass.strip()
                    db.save_setting("email_config", updated)
                    st.success("Zapisano lokalną konfigurację SMTP.")
                    st.rerun()
                elif clear_smtp:
                    updated = {"recipient": saved_email_cfg.get("recipient", "")}
                    db.save_setting("email_config", updated)
                    st.info("Wyczyszczono lokalne ustawienia SMTP.")
                    st.rerun()

    with tab_ai:
        if gemini_srv:
            st.success(
                "Klucz `GEMINI_API_KEY` jest aktywny po stronie serwera (`.env` / `Secrets`). "
                "Uzasadnienia AI, Czat z Agentem, mini-podsumowania newsów i hybryda `FinBERT + Gemini` działają od razu dla każdego użytkownika."
            )
        else:
            st.info(
                "Brak klucza serwerowego `GEMINI_API_KEY`. Możesz dodać go trwale do pliku `Agent/.env` lub `Secrets` na hostingu, "
                "albo wpisać poniżej klucz **tymczasowy (tylko dla bieżącej sesji przeglądarki — nie jest zapisywany na dysku)**."
            )
            with st.form("sidebar_gemini_session_form"):
                gk_in = st.text_input(
                    "Tymczasowy klucz GEMINI_API_KEY (tylko dla tej sesji)",
                    value="",
                    type="password",
                    placeholder="AIzaSy...",
                ).strip()
                g1, g2 = st.columns([2.0, 1.0])
                save_gk = g1.form_submit_button("Aktywuj klucz dla tej sesji", icon=":material/key:", type="primary", width="stretch")
                clr_gk = g2.form_submit_button("Usuń z sesji", icon=":material/delete:", width="stretch")
                if save_gk:
                    if gk_in:
                        st.session_state["session_gemini_api_key"] = gk_in
                        st.success("Aktywowano klucz Gemini AI na czas bieżącej sesji. Kliknij „Odśwież analizę rynku”.")
                        st.rerun()
                    else:
                        st.warning("Wklej klucz API przed zapisaniem.")
                elif clr_gk:
                    st.session_state.pop("session_gemini_api_key", None)
                    st.info("Usunięto klucz z bieżącej sesji.")
                    st.rerun()

    with tab_host:
        st.markdown(
            "Aby aplikacja po wrzuceniu na darmowy hosting (np. **Streamlit Community Cloud**) działała od razu "
            "dla każdego bez żadnej konfiguracji i **bez ryzyka wycieku haseł w kodzie GitHub**:\n"
            "1. Upewnij się, że plik `.env` pozostaje w `.gitignore` (nigdy nie commituj kluczy).\n"
            "2. W panelu hostingu otwórz **Settings → Secrets** i wklej poniższe wartości z własnymi kluczami.\n"
            "3. Aplikacja automatycznie wykryje sekrety serwerowe i udostępni działające AI oraz wysyłkę e-mail każdemu odwiedzającemu."
        )
        st.code(HOSTING_SECRETS_TOML_EXAMPLE, language="toml")


if hasattr(st, "dialog"):
    @st.dialog("Instrukcja obsługi aplikacji", width="large")
    def _user_guide_modal() -> None:
        _render_tabbed_guide(
            get_user_guide_content(),
            "Praktyczny przewodnik krok po kroku: jak poruszać się po aplikacji i podejmować decyzje z pomocą AI.",
        )

    @st.dialog("Przewodnik do pracy magisterskiej", width="large")
    def _thesis_guide_modal() -> None:
        _render_tabbed_guide(
            get_thesis_guide_content(),
            "Kompletna mapa metodologiczna: część teoretyczna, opis systemu, badania ilościowe i Event Study, testy UX/XAI/HITL oraz dyskusja ograniczeń.",
        )

    @st.dialog("Konfiguracja AI i poczty e-mail", width="large")
    def _integrations_config_modal(db: DatabaseManager) -> None:
        _render_integrations_config_body(db)
else:
    def _user_guide_modal() -> None:
        _render_tabbed_guide(get_user_guide_content(), "Instrukcja obsługi aplikacji.")

    def _thesis_guide_modal() -> None:
        _render_tabbed_guide(get_thesis_guide_content(), "Przewodnik metodologiczny do pracy magisterskiej.")

    def _integrations_config_modal(db: DatabaseManager) -> None:
        _render_integrations_config_body(db)


def open_user_guide_dialog() -> None:
    """Otwiera okno z ogólną instrukcją korzystania z aplikacji."""
    _user_guide_modal()


def open_thesis_guide_dialog() -> None:
    """Otwiera okno z przewodnikiem metodologicznym pod pisanie pracy magisterskiej."""
    _thesis_guide_modal()


def open_integrations_config_dialog(db: DatabaseManager) -> None:
    """Otwiera bezpieczne okno konfiguracji Gemini AI, SMTP i szablonu Secrets na hosting."""
    _integrations_config_modal(db)
