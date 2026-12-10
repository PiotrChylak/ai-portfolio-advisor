# Doradca Portfelowy AI — System Wieloagentowy (HITL)

Modułowa aplikacja webowa (Streamlit + Python) wspomagająca zarządzanie portfelem kryptowalutowym w paradygmacie **Human-in-the-Loop (HITL)**, łącząca analizę ilościową OHLC, ryzyko portfelowe (VaR/CVaR, MPT, CAPM), analizę sentymentu NLP korygowaną o indeks ryzyka geopolitycznego **GPR** (Caldara & Iacoviello) oraz komentarze strategiczne i czat **Google Gemini AI**.

Szczegółowa mapa modułów znajduje się w pliku [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Główne funkcje

- **Pulpit portfela i ryzyka:** podgląd portfela demo lub Web3 read-only (Ethereum / Arbitrum / Polygon), VaR/CVaR 95%/99%, HHI, macierz korelacji MPT, miary CAPM ($\beta$, Treynor, Jensen's $\alpha$) oraz wykrywanie efektu dyspozycji.
- **Górne paski rynkowe:** samoprzewijalny pasek okazji i największych ruchów 24h oraz pasek zdeduplikowanych najważniejszych wiadomości.
- **Matryca decyzyjna HITL:** łączenie sygnałów technicznych (SMA/EMA, RSI, MACD, ATR, ADX, Williams %R, Stochastic) z sentymentem NLP/GPR i blokadą ochronną (Protective Override), z pełną akceptacją/odrzuceniem przez użytkownika.
- **Śledzone aktywa i Paper Trading:** wyszukiwarka live CoinGecko oraz symulator testowych zakupów porównujący wyniki z rekomendacjami AI vs Buy & Hold.
- **Wykresy OHLC i Event Study:** świece OHLC + analiza zdarzeń (`AR +1D`, `CAR +3D`) nałożona na kurs.
- **Radar Wiadomości & Makro:** strumień RSS, media społecznościowe (Bluesky / Mastodon / Reddit / X), wskaźniki GPR i Crypto Fear & Greed oraz streszczenia Gemini AI.
- **Backtesting i Laboratorium NLP:** symulacja pojedynczych aktywów i portfela (Buy & Hold vs MPT vs AI, 3-oknowy Walk-Forward, testy szokowe) oraz porównanie Leksykon / FinBERT / Gemini.
- **Raporty i powiadomienia:** responsywne raporty HTML/TXT (e-mail SMTP) oraz worker w tle (`worker.py`).

## Szybki start

### 1. Instalacja zależności

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Konfiguracja zmiennych środowiskowych (opcjonalna)

Skopiuj szablon `.env.example` do `.env` i uzupełnij opcjonalne klucze (np. `GEMINI_API_KEY`, SMTP):

```powershell
Copy-Item .env.example .env
```

Aplikacja działa także bez żadnych kluczy API (tryb offline/demo + darmowy leksykon NLP i publiczne dane Binance/CoinGecko/RSS). Lokalna baza SQLite (`database/agent_data.db`) tworzy się automatycznie przy pierwszym uruchomieniu na podstawie `database/schema.sql`.

### 3. Uruchomienie aplikacji

```powershell
# Dashboard webowy (Streamlit)
.\.venv\Scripts\streamlit.exe run app.py

# Pojedynczy cykl workera w tle
.\.venv\Scripts\python.exe worker.py --once --report

# Testy automatyczne
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
