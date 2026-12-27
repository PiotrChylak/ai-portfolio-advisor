# Dokumentacja techniczna kodu — Doradca Portfelowy (System Wieloagentowy AI)

> **Wersja dokumentacji:** aktualna dla wdrożenia produkcyjnego na Google Cloud Run + Google Cloud Storage (trwałe profile użytkowników), po pełnym audycie matematyczno-ekonometrycznym i wdrożeniu optymalizacji FinOps dla Google Gemini API.
> **Repozytorium:** `https://github.com/PiotrChylak/ai-portfolio-advisor`

---

## 1. Przegląd systemu i filozofia architektury

**Doradca Portfelowy** to wieloagentowy system wspomagania decyzji inwestycyjnych (**Multi-Agent System, MAS**) dla rynku kryptowalut, zaprojektowany w paradygmacie **Human-in-the-Loop (HITL)** oraz **Explainable AI (XAI)** w trybie **wyłącznie do odczytu (Read-Only)**.

Aplikacja łączy cztery komplementarne warstwy analityczne:
1. **Warstwa danych i portfela Multi-Chain (`agents/scraper.py`, `wallet/`)** — pobiera dzienne świece OHLC (365 dni), wskaźniki behawioralne (Crypto Fear & Greed), indeks ryzyka geopolitycznego **GPR** (Caldara & Iacoviello, 2022), kanały RSS oraz media społecznościowe (Bluesky, Mastodon, Reddit OAuth2, X API v2), a także skanuje salda portfeli publicznych (EVM L1/L2, Bitcoin HD `xpub/ypub/zpub`, Solana, Tron, Litecoin, XRP, Cardano, Dogecoin).
2. **Warstwa ilościowa i ryzyka (`modules/analytical.py`, `modules/opportunity_scanner.py`, `modules/sell_simulator.py`)** — oblicza wskaźniki techniczne OHLC, miary ryzyka portfelowego (VaR/CVaR, HHI, macierz korelacji), CAPM, efekt dyspozycji (Odean, 1998), symulator sprzedaży z szacunkiem 19% PIT-38 oraz niezależny skaner okazji rynkowych.
3. **Warstwa kognitywna NLP + LLM (`modules/cognitive.py`)** — wymienne silniki analizy sentymentu (**Leksykon EN/PL**, lokalny **ProsusAI/finbert**, **Google Gemini Flash/Flash-Lite**, oraz hybryda **FinBERT 55% + Gemini 45%**), ważenie szoków geopolitycznych **GPR**, wsadowy generator 4-punktowych uzasadnień XAI, kontekstowe streszczenia AI oraz globalny czat doradczy z pamięcią cache SQLite i strażnikiem budżetu FinOps.
4. **Warstwa decyzyjna i badawcza (`modules/decision_matrix.py`, `testing/`)** — Matryca Decyzyjna z **Blokadą Ochronną (Protective Override)**, laboratorium backtestingu (Single-Asset, Multi-Asset z dryfem wag, benchmark **S&P 500**, 3-oknowy **Walk-Forward OOS**, Stress-Test krachu), **Symulator zakupów (Paper Trading)** z reinwestycją, benchmark modeli NLP oraz formalny moduł **ekonometrycznego Event Study** (OLS, weryfikacja 5 założeń, t-Student, BMP, Wilcoxon).

---

## 2. Diagram przepływu danych i trwałości w chmurze

```mermaid
flowchart TD
    U["Użytkownik (Przeglądarka)"] -->|"HTTPS + WebSocket (--session-affinity)"| APP["app.py (Streamlit Dashboard)"]
    APP --> PROF["database/cloud_profiles.py<br/>Login + Hasło (PBKDF2-SHA256) lub Tryb Gość"]
    PROF -->|"sqlite3.backup() WAL-safe sync"| GCS[("Google Cloud Storage<br/>profiles/_registry.json<br/>profiles/user_&lt;id&gt;.db<br/>shared/shared_cache.db")]
    APP --> DB["database/db_manager.py<br/>SQLite WAL (per profil / lokalna)"]
    APP --> BRAIN["agents/brain.py (BrainAgent)"]

    BRAIN --> WALLET["wallet/connector.py + btc_hd.py<br/>Read-Only Multi-Chain & HD BTC"]
    BRAIN --> SCRAPER["agents/scraper.py (ScraperAgent)<br/>Binance Vision, CoinGecko, GPR, F&amp;G, RSS, Social"]
    BRAIN --> ANALYT["modules/analytical.py<br/>OHLC, RSI/MACD/ATR/ADX/BB, VaR/CVaR, HHI, CAPM"]
    BRAIN --> COG["modules/cognitive.py<br/>Lexicon / FinBERT / Gemini + GPR Weighting + FinOps Cache"]
    BRAIN --> DEC["modules/decision_matrix.py<br/>Matryca Wag + Blokada Ochronna"]
    BRAIN --> NOTIF["modules/notifier.py<br/>Raporty HTML/TXT + Email SMTP (limit dzienny)"]

    COG <-->|"L1 RAM + L2 SQLite Cache + Budżet RPM/Dzień"| GCS
    APP --> TEST["testing/<br/>simulator.py · paper_tracker.py · events_study_stats.py · nlp_benchmark.py"]
```

---

## 3. Mapa wszystkich plików projektu (`Agent/`)

### Pliki główne i wdrożeniowe
| Plik | Rola i kluczowe funkcje |
|---|---|
| `app.py` | Punkt wejścia Streamlit: inicjalizacja aktywnej bazy (`get_active_session_db_path()`), obsługa pływającego paska Liquid Glass (11 modułów), górny pasek statusów z klikalnym przyciskiem **Zaloguj / Utwórz profil** (lub `@login`) w prawym górnym rogu (przy ukrytym pasku deweloperskim Streamlit `Deploy`), pływające przyciski **Streszczenie AI** i **Zapytaj Agenta AI**, automatyczne przewijanie na górę przy zmianie widoku (`_scroll_page_to_top`). |
| `config.py` | Centralna konfiguracja: priorytet sekretów (`os.getenv` / Secret Manager → `.env` z `override=False` → `st.secrets`), budżety FinOps Gemini (`GEMINI_DAILY_REQUEST_LIMIT=180`, `GEMINI_RPM_LIMIT=10`, TTL cache), limit SMTP (`SMTP_DAILY_LIMIT=40`), detekcja chmury (`IS_CLOUD_RUN`), ścieżki baz sesji i profili (`get_active_session_db_path()`), katalog aktywów `ASSET_METADATA`, źródła RSS/RPC. |
| `worker.py` | Opcjonalny lokalny daemon 24/7 (CLI `--once`, `--report`, `--daemon`) do cyklicznego odświeżania rynku, generowania raportów harmonogramowych (08:00 / 20:00) i alertów w tle poza przeglądarką. |
| `cloud_report_job.py` | Zadanie wsadowe pod **Google Cloud Run Job** (wyzwalane przez **Cloud Scheduler** o `08:00` i `20:00` `Europe/Warsaw`). Filtruje profile z włączonym harmonogramem (0 wywołań API, jeśli brak subskrybentów), wykonuje **jedną wspólną ekstrakcję** rynku/newsów/Okazji, a następnie przelicza indywidualnie `BrainAgent` na portfelu i regułach każdego subskrybenta, wysyła e-mail SMTP, chroni przed duplikatami (idempotentność 4 h) i synchronizuje bazę z powrotem do Cloud Storage. |
| `Dockerfile` | Obraz produkcyjny `python:3.12-slim` (~1,1–1,25 GB) bez roota (`appuser`): instaluje `tzdata` (strefa `Europe/Warsaw`), lekkiego `torch` CPU-only (~200 MB bez sterowników CUDA) + `requirements-cloud.txt`, zaszywa zoptymalizowane wagi `ProsusAI/finbert` (`safetensors`) w `/app/models/finbert`, ustawia domyślny `NLP_PROVIDER=finbert_gemini` oraz dynamiczny `${PORT:-8080}`. Ten sam obraz zasila zarówno usługę webową Cloud Run, jak i zadanie wsadowe `cloud_report_job.py`. |
| `requirements-cloud.txt` | Zależności pod Cloud Run (`gen2`, `4 GiB RAM / 4 vCPU`): `google-cloud-storage`, `transformers`, `safetensors` (lekki `torch` CPU-only instalowany z `download.pytorch.org/whl/cpu` w `Dockerfile`). |
| `requirements.txt` | Pełny zestaw lokalny (w tym `torch`, `transformers`, `schedule` dla lokalnych badań z `ProsusAI/finbert` i workera). |
| `.streamlit/config.toml` | Konfiguracja UI Streamlit: jasna paleta Swiss Soft, `[browser] gatherUsageStats = false` oraz `[client] toolbarMode = "minimal"` ukrywający deweloperski pasek `Deploy` na produkcji. |
| `.dockerignore` / `.gitignore` | Blokują pakowanie i wypychanie `.env`, `.venv/`, baz `database/*.db*`, `database/profiles/`, `.pdf` i `.docx`. |

### `core/` — Kontrakty danych i interfejsy rozszerzalności
| Plik | Rola |
|---|---|
| `core/models.py` | Silnie typowane `dataclass`: `AssetHolding`, `MarketSnapshot`, `TechnicalSignals`, `NewsItem`, `BehavioralMacroSnapshot`, `CognitiveSignals`, `DecisionConfig`, `Recommendation`, `AlertItem`, `PortfolioRiskSummary`. |
| `core/interfaces.py` | Abstrakcyjne klasy bazowe (ABC): `MarketDataProvider`, `NewsSourceProvider`, `GPRProvider`, `SentimentProvider`, `NotificationChannel` — umożliwiają podmianę dowolnego dostawcy danych lub modelu NLP bez ingerencji w resztę systemu. |

### `database/` — Trwałość, SQLite WAL i trwałe profile w Google Cloud Storage
| Plik | Rola |
|---|---|
| `database/schema.sql` | Relacyjny schemat 12 tabel SQLite (`wallet_snapshots`, `wallet_holdings`, `market_snapshots`, `price_history`, `macro_indicators`, `news_events`, `recommendations`, `alerts`, `reports`, `app_settings`, `paper_positions`) + indeksy. |
| `database/db_manager.py` | `DatabaseManager` (Repository Pattern, `PRAGMA journal_mode=WAL`, `foreign_keys=ON`). Śledzi realne zapisy (`conn.total_changes > changes_before`), obsługuje grupowanie `with db.batch_sync():` i automatycznie wywołuje `flush_cloud_sync()` po mutacjach zalogowanego profilu. |
| `database/cloud_profiles.py` | `CloudProfileManager` + abstrakcja `_ObjectStore` (`_GCSObjectStore` przez ADC na Cloud Run oraz `_LocalDirObjectStore` lokalnie i w testach). Realizuje: rejestrację i logowanie (`PBKDF2-HMAC-SHA256`, 200 000 iteracji, 16 B soli, `hmac.compare_digest`), ochronę brute-force (blokada po 5 błędach), optymistyczne blokowanie rejestru (`if_generation_match`), bezpieczne snapshoty WAL przez `sqlite3.backup()`, przeniesienie sesji Gościa przy rejestracji, zmianę hasła, eksport `.db` oraz trwałą synchronizację współdzielonego cache AI/SMTP (`shared/shared_cache.db`). |
| `database/gpr_daily.csv` | Lokalny zapasowy szereg historyczny dziennego indeksu ryzyka geopolitycznego GPR (Caldara & Iacoviello). |

### `wallet/` — Obsługa portfeli Multi-Chain (wyłącznie Read-Only)
| Plik | Rola |
|---|---|
| `wallet/connector.py` | Auto-detekcja sieci (`detect_wallet_chain`) i wieloportfelowe sumowanie sald (`fetch_multi_wallet_holdings`): sieci EVM (Ethereum, Arbitrum, Polygon, Base, Optimism, BSC przez Web3 RPC z failoverem), Bitcoin (pojedyncze adresy oraz HD `xpub/ypub/zpub` z wykrywaniem typu skryptu), Solana, Tron, Litecoin, XRP, Cardano, Dogecoin. Zawiera twardą blokadę kluczy prywatnych (`xprv/yprv/zprv`). |
| `wallet/btc_hd.py` | Bezpieczna derywacja publiczna BIP-32/44/49/84 (`derive_btc_addresses`) bez zewnętrznych zależności C. Zawiera czysto pythonową implementację **ISO/IEC 10118-3 RIPEMD-160** (`_ripemd160_pure`) jako automatyczny fallback w kontenerach Linux z OpenSSL 3.0. |
| `wallet/token_mapper.py` | Słownik kontraktów ERC-20 dla głównych sieci EVM mapujący tokeny na identyfikatory CoinGecko oraz minimalne ABI (`balanceOf`, `decimals`). |

### `agents/` — Warstwa agentowa MAS
| Plik | Rola |
|---|---|
| `agents/scraper.py` | **Agent 1 (Akwizycji):** `BinanceOHLCProvider` (domyślnie globalny mirror `https://data-api.binance.vision` z fallbackiem na `api.binance.com` — odporność na HTTP 451 w chmurze), `CoinGeckoMarketProvider`, `FearGreedProvider` (sortowany chronologicznie rosnąco, aby `rows[-1]` był zawsze dzisiejszym odczytem), `GeopoliticalRiskProvider` (automatyczne pobieranie oficjalnego `.xls` Caldary & Iacoviello co 6 h z buforowaniem w `/tmp` na Cloud Run, limitem 15 MB i bez niebezpiecznego uploadu plików od użytkowników), `RSSNewsProvider`, `BlueskySocialProvider`, `MastodonSocialProvider`, `RedditSocialProvider` (OAuth2), `XSocialProvider` (API v2). |
| `agents/brain.py` | **Agent 2 (Orkiestrator):** `BrainAgent.run_full_cycle()` (opakowany w `with self.db.batch_sync():`, z opcjonalnym `prefetched_extraction` dla współdzielonego odczytu rynku w Cloud Run Job) koordynuje Tor A (portfel użytkownika: wycena, VaR/CVaR, HHI, korelacje, CAPM, reguły SL/TP, efekt dyspozycji) oraz Tor B (aktywa śledzone i bezpieczne przystanie PAXG/USDT), wywołuje analizę NLP+GPR, Matrycę Decyzyjną, spersonalizowany generator uzasadnień (udział %, kwoty USD transz/redukcji, płynność, poziomy SMA20/50, profil strategii) oraz alerty. |

### `modules/` — Silniki obliczeniowe, NLP, decyzyjne i raportowe
| Plik | Rola |
|---|---|
| `modules/analytical.py` | `compute_technical_dataframe()` i `AnalyticalEngine`: SMA 20/50, EMA 12/26, MACD, RSI(14) z wygładzaniem Wildera, ATR(14), ADX(14), Williams %R, Stochastic %K/%D, wstęgi Bollingera %B, Z-Score 60D. Oblicza też portfelowe VaR/CVaR (95%/99%, historyczne z filtrowaniem `±inf`), zmienność roczną (365 dni dla krypto), koncentrację HHI, macierz korelacji oraz wskaźniki CAPM ($\beta$, Treynor, Jensen's $\alpha$, Sharpe). |
| `modules/cognitive.py` | Wymienne providery NLP (`LexiconSentimentAnalyzer`, `FinBERTSentimentAnalyzer`, `GeminiSentimentAnalyzer`, `FinBERTGeminiEnsembleAnalyzer` 55%/45%), `GPRWeightingEngine` (korekta negatywnego sentymentu przy skoku GPR), `GeminiRationaleProvider` (wsadowy generator 4-punktowych uzasadnień XAI), `GeminiPortfolioQA` (czat AI) oraz `_GeminiCacheAndBudget` (L1 RAM + L2 SQLite cache + throttling RPM/dzień + licznik SMTP + synchronizacja z GCS). |
| `modules/decision_matrix.py` | `DecisionEngine`: fuzja ważona sygnałów (domyślnie Technika 50%, Sentyment NLP 35%, Kontrariański Fear & Greed 15%), reguły **Silnego Potwierdzenia**, **Blokady Behawioralnej**, monotonicznej **Blokady Ochronnej (Protective Override)** podczas szoku geopolitycznego GPR oraz rekomendacji rotacji do Safe Haven (USDT / PAXG). Zapewnia sanityzację `NaN`/`Inf` przed zapisem. |
| `modules/opportunity_scanner.py` | Niezależny skaner okazji rynkowych w separacji od składu portfela: oddziela potwierdzone okazje wyprzedania (`MEAN_REVERSION`) i wybicia (`BREAKOUT`) od pułapek `FALLING_KNIFE` (wzajemnie wykluczające się z `is_stabilizing`) oraz aktywów przegrzanych (`OVERBOUGHT`), wraz ze zwięzłymi polskimi opisami projektów (93 najpłynniejsze kryptowaluty + fallback sektorowy). |
| `modules/sell_simulator.py` | Symulator częściowej/pełnej sprzedaży (do USDT, PAXG lub gotówki Fiat) z szacunkiem polskiego podatku 19% PIT-38, przeliczeniem wpływu na VaR/HHI, oceną reguł Stop-Loss / Take-Profit i wykrywaniem efektu dyspozycji (deterministyczne klucze alertów SHA-1). |
| `modules/notifier.py` | `EmailSMTPChannel` (STARTTLS, RFC 5322 nazwa wyświetlana nadawcy domyślnie `Prywatny Doradca Portfelowy <SMTP_USER>` z czystą kopertą `envelope_from`, walidacja regex odbiorcy, ochrona CRLF, twardy dzienny limit wysyłki serwera) oraz `NotificationManager` budujący responsywne raporty mobilne HTML + TXT (Executive Digest z ludzkim 4-sekcyjnym komentarzem doradczym łączącym newsy, wskaźniki, szanse i wnioski, kartami portfela, najważniejszymi wiadomościami oraz Top 5 okazjami z opisami projektów). |

### `testing/` — Laboratorium badawcze i ekonometryczne (Rozdz. 3–4 pracy mgr)
| Plik | Rola |
|---|---|
| `testing/metrics.py` | Miary efektywności strategii: całkowita stopa zwrotu, CAGR, zmienność roczna, Sharpe, Sortino, Calmar, Max Drawdown, Information Ratio, Win Rate, Profit Factor, koszty transakcyjne (bps). |
| `testing/simulator.py` | Backtester bez *look-ahead bias* (decyzja z końca dnia $t$ realizowana od dnia $t+1$): pojedyncze aktywo, portfel Multi-Asset z uczciwym dryfem wag i pulą Safe Haven (poprawna księgowość jednoczesnych wyjść i reinwestycji), benchmark **Buy & Hold**, **Tylko Technika** (ablacja), **MPT**, **S&P 500** (`^GSPC`), 3-oknowy **Walk-Forward OOS**, Stress-Test krachu oraz analiza wrażliwości wag. |
| `testing/paper_tracker.py` | Symulator wirtualnych zakupów (**Paper Trading**): porównuje ścieżkę pasywnego trzymania vs realizację sygnałów Agenta AI (z opcjonalną reinwestycją po sygnale KUP i dziennym resamplingiem PAXG). |
| `testing/events_study.py` | Wykrywanie zdarzeń informacyjnych na osi czasu ceny, budowa znaczników RSS/Social oraz obliczanie ponadprzeciętnych stóp zwrotu (`AR +1D`, `CAR +3D`). |
| `testing/events_study_stats.py` | Formalny silnik ekonometryczny (Campbell, Lo & MacKinlay, 1997): estymacja Modelu Rynkowego OLS (z wariantem Constant-Mean), weryfikacja **5 założeń przed testem t-Studenta** (normalność Jarque-Bera / Shapiro-Wilk, skośność/kurtoza, heteroskedastyczność Breuscha-Pagana + korekta White HC3, autokorelacja Durbina-Watsona, detekcja obserwacji odstających IQR/Z-Score) oraz testy **t-Studenta**, odporny **Boehmer-Musumeci-Poulsen (BMP)** i nieparametryczny **Wilcoxon signed-rank**. |
| `testing/nlp_benchmark.py` | Laboratorium porównawcze silników NLP (Leksykon vs FinBERT vs Gemini vs Hybryda) na wspólnej próbie nagłówków (zgodność kierunku, korelacja, czas wykonania, eksport CSV). |

### `ui/` — 11 modułów interfejsu użytkownika (Streamlit + Liquid Glass)
| Plik | Moduł w aplikacji / odpowiedzialność |
|---|---|
| `ui/styles.py` | System wizualny (jasna paleta + akcenty złota/zieleni/czerwieni, pływająca kapsuła Liquid Glass, karty KPI, responsywne tabele, centralny słownik pojęć, `SVG_ICONS` odporne na DOMPurify). |
| `ui/sidebar.py` | Panel sterowania (wysuwany przyciskiem `»` w lewym górnym rogu): odświeżanie rynku, kreator portfela demo z automatycznym uśrednianiem DCA, menedżer portfeli Multi-Chain, ustawienia zaawansowane NLP/LLM i licznik zużycia API Gemini. Definiuje także okno dialogowe `open_profile_dialog()` (logowanie, rejestracja z migracją Gościa, ręczna synchronizacja, kopia `.db`, zmiana hasła, wylogowanie) otwierane z prawego górnego rogu górnego paska. |
| `ui/top_tickers.py` | Górne samoprzewijalne paski: **Okazje Rynkowe**, **Śledzone · Ruchy 24h** oraz zdeduplikowane **Top Newsy**. |
| `ui/ai_summary_box.py` | Rejestr kontekstów i pływające okno dialogowe **Streszczenie AI** przypisane dynamicznie do aktualnie oglądanej zakładki. |
| `ui/chat_widget.py` | Globalne okno dialogowe **Zapytaj Agenta AI** z pełnym kontekstem portfela, ryzyka i rekomendacji. |
| `ui/crypto_icons.py` | Generatory czystych ikon kryptowalut (SVG/CSS) dla dashboardu oraz e-maili HTML. |
| `ui/guides_dialogs.py` | Dwa okna przewodników w sidebarze: **Instrukcja obsługi** oraz **Przewodnik metodologiczny do pracy magisterskiej**. |
| `ui/view_overview.py` | **1. Portfel** — wycena, KPI, ujednolicone Centrum Alertów, struktura portfela (ze średnią ceną zakupu i PnL), alokacja, macierz korelacji, Symulator sprzedaży oraz Rekomendacje do decyzji HITL. |
| `ui/view_opportunities.py` | **2. Okazje** — niezależny skaner całego rynku z kartą szczegółowej matematyki wejścia i porównaniem z decyzją portfelową. |
| `ui/view_market_radar.py` | **3. Newsy i Makro** — portale RSS, media społecznościowe, wykresy i barometry GPR oraz Fear & Greed. |
| `ui/view_event_study.py` | **4. Wykres** (świece OHLC + RSI/MACD/ATR/ADX + znaczniki newsów) oraz **8. Event Study** (OLS, 5 założeń, testy t-Studenta / BMP / Wilcoxon z wyeliminowanym błędem selekcji endogenicznej). |
| `ui/view_watchlist.py` | **5. Śledzone** — propozycje vs aktywa własne + wyszukiwarka live CoinGecko. |
| `ui/view_backtesting.py` | **6. Backtest** — symulacje pojedynczych aktywów, całego portfela (z S&P 500 i Walk-Forward) oraz benchmark modeli NLP. |
| `ui/view_paper_trading.py` | **7. Symulator** — wirtualne zakupy z porównaniem prowadzenia pozycji przez AI (z reinwestycją) vs pasywnym trzymaniem. |
| `ui/view_architecture_flow.py` | **9. Działanie Systemu** — animowany schemat współpracy modeli (Zgodny wzrost vs Blokada Ochronna) oraz podgląd przepływu na żywych danych wybranej kryptowaluty. |
| `ui/view_decision_rules.py` | **10. Reguły decyzji** — 5 gotowych profili strategii (Defensywny / Zbalansowany / Techniczny / Kontrariański / Agresywny), dynamiczny wskaźnik apetytu na ryzyko `0–100`, proporcje filarów oraz interaktywne strojenie wag Matrycy, progów KUP/SPRZEDAJ, Blokady Ochronnej i alertów VaR/HHI/SL/TP. |
| `ui/view_reports.py` | **11. Raporty** — dla zalogowanych profili: konfiguracja adresu odbiorcy, wysyłka ręczna oraz opt-in harmonogram cykliczny (`08:00`, `20:00`, `08:00 i 20:00` czasu polskiego); dla niezalogowanych gości: wyłącznie lokalny podgląd/pobieranie HTML i TXT (ochrona limitu SMTP przed nadużyciem) oraz tabela audytu decyzji HITL. |

---

## 4. Schemat bazy danych i synchronizacja z Google Cloud Storage

### 4.1. Tabele w bazie profilu (`database/schema.sql`)
- **Portfel:** `wallet_snapshots`, `wallet_holdings` (powiązane kluczem obcym `ON DELETE CASCADE`).
- **Rynek i makro:** `market_snapshots`, `price_history` (OHLCV + priorytet realnych świec Binance nad danymi syntetycznymi), `macro_indicators` (`FEAR_GREED`, `GPR`).
- **Wiadomości i decyzje:** `news_events` (deduplikacja po `content_hash`), `recommendations` (pełny ślad audytowy HITL: `PENDING`/`ACCEPTED`/`REJECTED`/`DEFERRED` + `protective_override`), `alerts`, `reports`.
- **Konfiguracja i symulacje:** `app_settings` (JSON: `custom_demo_holdings`, `portfolio_cost_basis`, `wallet_entries`, `active_watchlist`, `decision_config`, `position_risk_rules`, `email_config`), `paper_positions`.

### 4.2. Mechanizm trwałych profili (`database/cloud_profiles.py`)
1. **Struktura obiektów w buckecie GCS (`GCS_BUCKET_NAME`):**
   - `ai_advisor/profiles/_registry.json` — metadane profili (wyłącznie `salt_hex`, `password_hash_hex`, `iterations=200000`, `profile_id`, znaczniki czasu). Chronione przed wyścigiem przez `if_generation_match`.
   - `ai_advisor/profiles/user_<profile_id>.db` — spójny pojedynczy plik SQLite każdego użytkownika.
   - `ai_advisor/shared/shared_cache.db` — współdzielony cache Gemini (`gemini_response_cache`) oraz dzienne liczniki (`gemini_usage_daily`, `smtp_usage_daily`), odtwarzany po starcie kontenera i odkładany asynchronicznie (co min. 30 s).
2. **Spójność w trybie WAL:** przed wysłaniem do GCS tworzony jest atomowy zrzut przez `sqlite3.Connection.backup()` do pliku bez dziennika WAL (`journal_mode=DELETE`). Przy pobieraniu usuwane są ewentualne lokalne pliki `-wal`/`-shm`, co całkowicie eliminuje ryzyko uszkodzenia bazy.
3. **Wydajność:** podczas cyklu `BrainAgent.run_full_cycle()` wszystkie zapisy grupowane są w `with self.db.batch_sync():` (1 upload na końcu cyklu), natomiast akcje użytkownika (HITL, Paper Trading, zapis portfela) synchronizują się natychmiast po zatwierdzeniu transakcji.

---

## 5. Zmienne środowiskowe i sekrety

| Zmienna | Domyślna wartość | Zastosowanie |
|---|---|---|
| `GEMINI_API_KEY` | *(brak)* | Klucz Google AI Studio (na Cloud Run przechowywany w **Secret Manager**). |
| `GEMINI_MODEL_NAME` / `GEMINI_LITE_MODEL_NAME` | `gemini-2.5-flash` / `gemini-3.5-flash-lite` | Modele główne (uzasadnienia/czat) oraz lekkie (streszczenia/NLP) z kaskadowym fallbackiem. |
| `GEMINI_DAILY_REQUEST_LIMIT` / `GEMINI_RPM_LIMIT` | `180` / `10` | Twarde bezpieczniki chroniące darmowy plan Google AI Studio. |
| `NLP_PROVIDER` / `FINBERT_ALLOW_DOWNLOAD` / `FINBERT_LOCAL_DIR` | `finbert_gemini` / `false` / `/app/models/finbert` | Domyślna hybryda **FinBERT 55% + Gemini 45%** (kaskadowy fallback `FinBERT+Gemini → FinBERT → Gemini → Leksykon`); wbudowane wagi `safetensors` ładują się z dysku w ~2 s bez sieci. |
| `GCS_BUCKET_NAME` / `GCS_PREFIX` / `MAX_CLOUD_PROFILES` | `""` / `ai_advisor` / `50` | Aktywuje trwałe profile i trwały cache w Google Cloud Storage + limit rejestracji kont. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_FROM`, `SMTP_FROM_NAME`, `SMTP_DAILY_LIMIT` | `587`, `Prywatny Doradca Portfelowy`, limit `40` | Serwerowy kanał wysyłki raportów e-mail Zero-Config (`SMTP_PASSWORD` w Secret Manager; `SMTP_FROM_NAME` ustawia nazwę wyświetlaną nadawcy). |
| `COINGECKO_API_KEY`, `ETH_RPC_URL`, `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, `X_BEARER_TOKEN` | *(opcjonalne)* | Rozszerzenie limitów danych rynkowych i społecznościowych (aplikacja działa bez nich). |

---

## 6. Uruchamianie, testy i utrzymanie jakości

```powershell
# 1. Uruchomienie lokalne aplikacji webowej
.\Agent\.venv\Scripts\streamlit.exe run .\Agent\app.py --server.port 8501

# 2. Weryfikacja kompilacji wszystkich modułów Python
.\Agent\.venv\Scripts\python.exe -m compileall -q .\Agent

# 3. Pełny zestaw testów jednostkowych i regresyjnych (36 testów)
.\Agent\.venv\Scripts\python.exe -m unittest discover -s .\Agent\tests -t .\Agent -p "test_*.py" -v
```

### Zakres pokrycia testami (`tests/test_system.py`)
Testy automatyczne weryfikują m.in.: deterministyczne obliczenia wskaźników OHLC i VaR/CVaR/CAPM, monotoniczną Blokadę Ochronną i sanityzację `NaN`/`Inf`, spersonalizowane uzasadnienia rekomendacji (kwoty USD transz/redukcji, wagi portfelowe, poziomy SMA20/SMA50, progi SL/TP), brak *look-ahead bias* i uczciwy dryf wag w backtesterze (w tym jednoczesne wyjście i reinwestycję), derywację adresów Bitcoin HD (`xpub/ypub/zpub`) i czysto pythonowy `RIPEMD-160`, poprawność sortowania `FearGreedProvider`, testy ekonometryczne Event Study (OLS, 5 założeń, t-Student/BMP/Wilcoxon), walidację i budżety FinOps Gemini/SMTP, pełny cykl życia trwałych profili użytkowników (PBKDF2, WAL-safe snapshot, migracja Gościa, symulacja restartu kontenera i izolacja profili) oraz działanie zadania wsadowego `cloud_report_job.py` (filtrowanie harmonogramu, 1× współdzielona ekstrakcja, idempotentność 4 h i zapis do magazynu profili).
