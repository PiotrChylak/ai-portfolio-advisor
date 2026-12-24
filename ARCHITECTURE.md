# Architektura i Plan Rozwoju — System Wieloagentowy AI (Zarządzanie Portfelem)

> Pełna, aktualna dokumentacja techniczna wszystkich 40+ plików, tabel bazy danych, profili Google Cloud Storage i zmiennych środowiskowych znajduje się w pliku **[`DOCUMENTATION.md`](DOCUMENTATION.md)**.

Aplikacja implementuje system opisany w Rozdziałach 1 i 2 pracy magisterskiej jako modułowy **Multi-Agent System (MAS)** w języku Python, zaprojektowany specjalnie z myślą o **stopniowym rozwijaniu i łatwej podmianie pojedynczych komponentów** (bez naruszania reszty aplikacji).

---

## 1. Mapa Modułów (Separacja Odpowiedzialności)

```text
Agent/
├── app.py                     # Lekki punkt wejścia Dashboardu Streamlit (~100 linii)
├── worker.py                  # Proces 24/7 (harmonogram 08:00/20:00 + alerty w tle)
├── config.py                  # Centralna konfiguracja domyślna + zmienne z .env
├── .env.example               # Szablon opcjonalnych kluczy API (RPC, CoinGecko, Gemini, X, SMTP)
│
├── core/                      # Kontrakty danych i abstrakcyjne interfejsy (klucz do rozszerzalności)
│   ├── models.py              # Silnie typowane dataclasses (Holding, TechnicalSignals, NewsItem, Recommendation...)
│   └── interfaces.py          # ABC: MarketDataProvider, NewsSourceProvider, GPRProvider, SentimentProvider, NotificationChannel
│
├── wallet/                    # Warstwa Web3 (wyłącznie tryb read-only, Multi-chain)
│   ├── connector.py           # Skaner sald Ethereum / Arbitrum / Polygon (ERC-20 + natywne) z failoverem RPC i demo
│   └── token_mapper.py        # Słownik kontraktów Multi-chain ERC-20 -> CoinGecko ID + minimalne ABI
│
├── database/                  # Warstwa trwałości (Repository Pattern)
│   ├── schema.sql             # Znormalizowany schemat SQLite (10 tabel, migracja OHLC, ciągłość decyzji HITL)
│   └── db_manager.py          # Thread-safe CRUD w trybie WAL (współbieżność app.py + worker.py)
│
├── modules/                   # Niezależne silniki obliczeniowe i komunikacyjne
│   ├── analytical.py          # SMA/EMA, RSI(14), MACD, ATR(14), ADX(14), Williams %R, Stochastic, VaR/CVaR, CAPM, PnL
│   ├── cognitive.py           # Pluggable NLP (Lexicon / FinBERT / Gemini) + GPRWeightingEngine + Gemini Q&A Assistant
│   ├── decision_matrix.py     # Matryca wag: Silne Potwierdzenie, Blokada Behawioralna/Ochronna, Safe-Haven
│   └── notifier.py            # Raporty mobilne HTML/TXT (e-mail SMTP konfigurowany w UI + archiwum SQLite) + alerty
│
├── agents/                    # System Wieloagentowy (MAS)
│   ├── scraper.py             # Agent 1: Binance OHLC (365D) + CoinGecko, Fear&Greed, oficjalny GPR .xls/.csv, RSS, Bluesky/Mastodon/Reddit/X
│   └── brain.py               # Agent 2: Orkiestracja Toru A (Portfel Multi-chain) i Toru B (Rynek + Safe Haven)
│
├── testing/                   # Laboratorium badawcze pod Rozdz. 3–4 pracy magisterskiej
│   ├── metrics.py             # Sharpe, Sortino, Max Drawdown, VaR/CVaR, koszty transakcyjne
│   ├── events_study.py        # Analiza Zdarzeń (AR +1D, CAR +3D) i znaczniki wiadomości na wykresie cenowym
│   ├── simulator.py           # Backtesting 1 aktywa oraz całego portfela (Buy&Hold vs MPT vs AI + CAPM + 3-oknowy Walk-Forward)
│   ├── paper_tracker.py       # Symulator zakupów testowych (Paper Trading): porównanie Z rekomendacjami AI vs Bez AI
│   └── nlp_benchmark.py       # Laboratorium porównawcze NLP: Leksykon vs FinBERT vs Gemini (zgodność, czas, eksport CSV)
│
├── ui/                        # Modułowe widoki Dashboardu Streamlit
│   ├── styles.py              # Design system, centralny słowniczek pojęć, st.html, pastelowe kolorowanie sygnałów
│   ├── chat_widget.py         # Globalny czat AI (Gemini 2.5 Flash) w oknie dialogowym dostępny w każdej zakładce
│   ├── sidebar.py             # Logowanie portfela Multi-chain read-only, wybór silnika NLP, czat AI, słownik pojęć
│   ├── view_overview.py       # Pulpit portfela, CAPM, PnL i efekt dyspozycji, alerty, akceptacja HITL
│   ├── view_watchlist.py      # Zarządzanie śledzonymi aktywami (Propozycje vs Własne + wyszukiwarka live CoinGecko)
│   ├── view_paper_trading.py  # Zakładka Testy (Paper): wirtualne zakupy i porównanie AI vs Buy & Hold
│   ├── view_event_study.py    # Wykres świecowy OHLC + RSI/MACD + panel ATR/ADX/Williams %R/Stochastic + Event Study
│   ├── view_market_radar.py   # Wiadomości RSS, live Social (Bluesky/Mastodon/Reddit/X), oficjalny GPR .xls/.csv
│   ├── view_backtesting.py    # Symulacja 1 aktywa, portfela Multi-Asset (Walk-Forward + CAPM) i Laboratorium NLP
│   └── view_reports.py        # Zwięzłe raporty mobilne e-mail SMTP, strojenie wag matrycy oraz audyt zgodności HITL
│
└── tests/                     # Automatyczne testy jednostkowe i integracyjne (unittest)
    └── test_system.py
```

---

## 2. Jak uruchomić aplikację i workera

Z katalogu `Agent/` (z użyciem istniejącego środowiska `.venv`):

```powershell
# 1. Uruchomienie aplikacji webowej (Dashboard)
.\.venv\Scripts\streamlit.exe run app.py

# 2. Pojedynczy cykl w tle + wygenerowanie raportu
.\.venv\Scripts\python.exe worker.py --once --report

# 3. Tryb ciągły 24/7 (raporty o 08:00 i 20:00 + alerty asynchroniczne co 30 min)
.\.venv\Scripts\python.exe worker.py --daemon

# 4. Uruchomienie testów automatycznych
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## 3. Plan stopniowego rozwoju (jak łatwo podmieniać elementy później)

Dzięki interfejsom w `core/interfaces.py` każdy etap rozbudowy wymaga zmiany **tylko w jednym miejscu**:

1. **Włączenie lokalnego modelu FinBERT (bez zmian w kodzie):**
   - Ustaw w `.env`: `NLP_PROVIDER=finbert` oraz `FINBERT_ALLOW_DOWNLOAD=true` (przy pierwszym cyklu pobierze `ProsusAI/finbert` ~440 MB z HuggingFace i zapisze w lokalnym cache).
2. **Włączenie uzasadnień lub analizy NLP przez Google Gemini:**
   - Ustaw w `.env`: `GEMINI_API_KEY=...` i zaznacz opcję w panelu bocznym lub wybierz `NLP_PROVIDER=gemini`.
3. **Podmiana CoinGecko na Binance / Kraken / giełdę akcji (yfinance):**
   - Utwórz nową klasę dziedziczącą po `MarketDataProvider` (`core/interfaces.py`) z metodami `fetch_current_markets()` i `fetch_historical_series()`, a następnie przekaż ją do `ScraperAgent(db, market_provider=TwojDostawca())`.
4. **Podpięcie płatnego X API v2 lub nowych portali RSS:**
   - Wpisz `X_BEARER_TOKEN` w `.env` (automatycznie przełączy `XSocialProvider` z wpisów demo na live API v2) lub dopisz nowe adresy do `RSS_NEWS_FEEDS` w `config.py`.
5. **Podpięcie oficjalnego pliku GPR Caldary-Iacoviello (.csv/.xls):**
   - Rozszerz `GeopoliticalRiskProvider.fetch_gpr_series()` w `agents/scraper.py` (np. o `pd.read_csv()` / `pd.read_excel()`), zachowując kolumny `['date', 'gpr', 'gpr_ma_30', 'source']`.
6. **Dodanie nowych wskaźników technicznych (np. ATR, ADX, Williams %R, Stochastic z Rozdz. 1.3):**
   - Dopisz kolumnę w `compute_technical_dataframe()` w `modules/analytical.py` oraz składnik wagi w `AnalyticalEngine.analyze_asset()`.
7. **Migracja na serwer dedykowany 24/7 (Docker / Linux / PostgreSQL):**
   - Zamień połączenie w `database/db_manager.py` na PostgreSQL (schemat w `schema.sql` jest w pełni relacyjny) i uruchom `app.py` oraz `worker.py --daemon` jako dwie niezależne usługi.
