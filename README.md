# Doradca Portfelowy AI — System Wieloagentowy (HITL)

Modułowa aplikacja webowa (Streamlit + Python) wspomagająca zarządzanie portfelem kryptowalutowym w paradygmacie **Human-in-the-Loop (HITL)**, łącząca analizę ilościową OHLC, ryzyko portfelowe (VaR/CVaR, MPT, CAPM), analizę sentymentu NLP korygowaną o indeks ryzyka geopolitycznego **GPR** (Caldara & Iacoviello) oraz komentarze strategiczne i czat **Google Gemini AI**.

Szczegółowa dokumentacja techniczna całego kodu znajduje się w pliku [`DOCUMENTATION.md`](DOCUMENTATION.md), a skrótowa mapa rozwoju w [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Główne funkcje

- **Trwałe profile użytkowników i tryb Gość:** błyskawiczny start bez logowania (Tryb Gość) lub trwałe profile `Login + Hasło` (`PBKDF2-HMAC-SHA256`) z atomową synchronizacją SQLite (WAL-safe `sqlite3.backup()`) do **Google Cloud Storage** — pełna ciągłość portfela, Paper Tradingu, decyzji HITL i raportów przez tygodnie/miesiące.
- **Pulpit portfela i ryzyka:** podgląd własnego portfela demo (kreator z uśrednianiem DCA) lub portfeli Multi-Chain read-only (Ethereum / L2 / BSC, Bitcoin HD `xpub/ypub/zpub`, Solana, Tron, LTC, XRP, ADA, DOGE), VaR/CVaR 95%/99%, HHI, macierz korelacji, miary CAPM ($\beta$, Treynor, Jensen's $\alpha$), Symulator sprzedaży (19% PIT-38) oraz wykrywanie efektu dyspozycji.
- **Niezależny skaner Okazje i górne paski:** ocena najpłynniejszych kryptowalut z całego rynku w separacji od składu portfela (wyprzedania, wybicia, filtr Spadającego Noża) + samoprzewijalne paski okazji, ruchów 24h i newsów.
- **Matryca decyzyjna HITL i Działanie Systemu:** łączenie sygnałów technicznych (SMA/EMA, RSI, MACD, ATR, ADX, Williams %R, Stochastic, Z-Score, Bollinger %B) z sentymentem NLP/GPR (Leksykon / FinBERT / Gemini / Hybryda) i monotoniczną Blokadą Ochronną, interaktywny schemat działania modeli oraz osobny moduł strojenia reguł.
- **Śledzone aktywa, Wykres OHLC i Symulator (Paper Trading):** wyszukiwarka live CoinGecko, świece OHLC ze znacznikami newsów oraz wirtualne zakupy z opcją reinwestycji (AI vs Buy & Hold).
- **Ekonometryczne Event Study i Backtesting:** estymacja OLS, weryfikacja 5 założeń przed testem t-Studenta + testy odporne BMP i Wilcoxona; backtesting 1 aktywa i całego portfela (Buy & Hold vs Tylko Technika vs MPT vs AI vs **S&P 500**, 3-oknowy Walk-Forward, Stress-Test) oraz Laboratorium NLP.
- **Raporty Zero-Config i optymalizacja FinOps AI:** responsywne raporty mobilne HTML/TXT (e-mail SMTP z limitem dziennym), kontekstowe **Streszczenie AI** i globalny **Czat AI** z pamięcią cache SQLite (utrwalaną w GCS) i strażnikiem budżetu darmowego planu Google AI Studio.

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
