import os
from dotenv import load_dotenv

ENV_PATH = os.path.join(os.path.dirname(__file__), ".env")
load_dotenv(ENV_PATH)


def _read_streamlit_secret(key: str) -> str:
    """
    Bezpiecznie odczytuje sekret z `st.secrets` (np. Streamlit Community Cloud Secrets),
    zarówno z poziomu głównego (`KEY`), jak i opcjonalnych sekcji (`[ai]`, `[smtp]`, `[social]`).
    Nigdy nie rzuca wyjątku poza środowiskiem Streamlit ani przy braku pliku secrets.toml.
    """
    try:
        import streamlit as st

        secrets = getattr(st, "secrets", None)
        if secrets is None:
            return ""
        if key in secrets:
            val = secrets[key]
            return str(val).strip() if val is not None else ""
        for section in ("ai", "smtp", "social", "email", "general"):
            if section in secrets:
                sub = secrets[section]
                if hasattr(sub, "get") and sub.get(key) is not None:
                    return str(sub.get(key)).strip()
    except Exception:
        pass
    return ""


def get_secret_value(key: str, default: str = "") -> str:
    """
    Jednolity, bezpieczny odczyt konfiguracji po stronie serwera:
    1) lokalny plik `.env` / zmienne środowiskowe systemu (Cloud Run, Render, Docker),
    2) szyfrowany magazyn `st.secrets` (Streamlit Community Cloud),
    3) wartość domyślna.
    """
    load_dotenv(ENV_PATH, override=False)
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    sec_val = _read_streamlit_secret(key)
    if sec_val:
        return sec_val
    return default


def is_gemini_server_managed() -> bool:
    """Zwraca True, jeśli GEMINI_API_KEY pochodzi z bezpiecznych sekretów serwera (.env / st.secrets / env)."""
    return bool(get_secret_value("GEMINI_API_KEY", ""))


def get_gemini_api_key() -> str:
    """
    Dynamicznie odczytuje GEMINI_API_KEY:
    1) z zmiennych środowiskowych hostingu (Cloud Run / Secret Manager) lub `.env` / `st.secrets`,
    2) opcjonalnie z tymczasowego klucza sesji (`st.session_state`), jeśli brak klucza serwerowego.
    """
    load_dotenv(ENV_PATH, override=False)
    server_key = get_secret_value("GEMINI_API_KEY", "")
    if server_key:
        return server_key
    try:
        import streamlit as st

        sess_key = str(st.session_state.get("session_gemini_api_key", "") or "").strip()
        if sess_key:
            return sess_key
    except Exception:
        pass
    return ""


def get_smtp_server_config() -> dict[str, object]:
    """
    Odczytuje konfigurację serwera wysyłkowego SMTP ze zmiennych środowiskowych / `.env` / `st.secrets`.
    Gdy host + user + password są ustawione po stronie serwera, aplikacja wysyła raporty każdemu
    użytkownikowi bez pokazywania haseł i bez konieczności ręcznej konfiguracji SMTP.
    """
    load_dotenv(ENV_PATH, override=False)
    host = get_secret_value("SMTP_HOST", "")
    port_raw = get_secret_value("SMTP_PORT", "587")
    try:
        port = int(port_raw)
    except Exception:
        port = 587
    user = get_secret_value("SMTP_USER", "")
    password = get_secret_value("SMTP_PASSWORD", "")
    sender = get_secret_value("SMTP_FROM", "") or user
    sender_name = get_secret_value("SMTP_FROM_NAME", "Prywatny Doradca Portfelowy")
    default_recipient = get_secret_value("ALERT_RECIPIENT_EMAIL", "")
    return {
        "host": host,
        "port": port,
        "user": user,
        "password": password,
        "sender": sender,
        "sender_name": sender_name,
        "default_recipient": default_recipient,
        "managed_by_server": bool(host and user and password),
    }


def get_x_bearer_token() -> str:
    """Dynamicznie odczytuje X_BEARER_TOKEN z zmiennych środowiskowych / .env / st.secrets."""
    load_dotenv(ENV_PATH, override=False)
    return get_secret_value("X_BEARER_TOKEN", "")


def get_reddit_credentials() -> tuple[str, str]:
    """Dynamicznie odczytuje opcjonalne klucze Reddit OAuth2 (REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET)."""
    load_dotenv(ENV_PATH, override=False)
    client_id = get_secret_value("REDDIT_CLIENT_ID", "")
    client_secret = get_secret_value("REDDIT_CLIENT_SECRET", "")
    return client_id, client_secret

# ==========================================
# 1. USTAWIENIA WEB3 I PORTFELA (READ-ONLY)
# ==========================================
# Darmowy publiczny węzeł RPC Ethereum (można podmienić w .env na własny z Alchemy/Infura)
ETH_RPC_URL = os.getenv("ETH_RPC_URL", "https://eth.llamarpc.com")
ETH_FALLBACK_RPC_URLS = [
    ETH_RPC_URL,
    "https://ethereum-rpc.publicnode.com",
    "https://rpc.ankr.com/eth",
]

# Obsługiwane sieci EVM (Multi-chain read-only: Ethereum Mainnet + L2 + BSC)
WEB3_NETWORKS = {
    "ethereum": {
        "label": "Ethereum Mainnet",
        "short": "ETH",
        "native_symbol": "ETH",
        "native_coingecko_id": "ethereum",
        "rpcs": ETH_FALLBACK_RPC_URLS,
    },
    "arbitrum": {
        "label": "Arbitrum One (L2)",
        "short": "ARB",
        "native_symbol": "ETH",
        "native_coingecko_id": "ethereum",
        "rpcs": [
            os.getenv("ARBITRUM_RPC_URL", "https://arb1.arbitrum.io/rpc"),
            "https://arbitrum-one-rpc.publicnode.com",
        ],
    },
    "polygon": {
        "label": "Polygon PoS (L2)",
        "short": "POL",
        "native_symbol": "POL",
        "native_coingecko_id": "polygon-ecosystem-token",
        "rpcs": [
            os.getenv("POLYGON_RPC_URL", "https://polygon-bor-rpc.publicnode.com"),
            "https://polygon-rpc.com",
        ],
    },
    "base": {
        "label": "Base (L2)",
        "short": "BASE",
        "native_symbol": "ETH",
        "native_coingecko_id": "ethereum",
        "rpcs": [
            os.getenv("BASE_RPC_URL", "https://mainnet.base.org"),
            "https://base-rpc.publicnode.com",
        ],
    },
    "optimism": {
        "label": "Optimism (L2)",
        "short": "OP",
        "native_symbol": "ETH",
        "native_coingecko_id": "ethereum",
        "rpcs": [
            os.getenv("OPTIMISM_RPC_URL", "https://mainnet.optimism.io"),
            "https://optimism-rpc.publicnode.com",
        ],
    },
    "bsc": {
        "label": "BNB Smart Chain",
        "short": "BSC",
        "native_symbol": "BNB",
        "native_coingecko_id": "binancecoin",
        "rpcs": [
            os.getenv("BSC_RPC_URL", "https://bsc-dataseed.binance.org"),
            "https://bsc-rpc.publicnode.com",
        ],
    },
}

# Mapowanie par Binance USDT do darmowych świec OHLC (do 365 dni bez klucza API)
BINANCE_SYMBOLS = {
    "bitcoin": "BTCUSDT",
    "wrapped-bitcoin": "BTCUSDT",
    "ethereum": "ETHUSDT",
    "solana": "SOLUSDT",
    "binancecoin": "BNBUSDT",
    "ripple": "XRPUSDT",
    "cardano": "ADAUSDT",
    "chainlink": "LINKUSDT",
    "avalanche-2": "AVAXUSDT",
    "polkadot": "DOTUSDT",
    "uniswap": "UNIUSDT",
    "aave": "AAVEUSDT",
    "pax-gold": "PAXGUSDT",
    "tron": "TRXUSDT",
    "litecoin": "LTCUSDT",
    "dogecoin": "DOGEUSDT",
    "polygon-ecosystem-token": "POLUSDT",
    "matic-network": "POLUSDT",
}

# Darmowe źródła społecznościowe (Bluesky AT Protocol, Mastodon public hashtags, Reddit)
REDDIT_SUBREDDITS = ["CryptoCurrency", "Bitcoin", "ethereum"]
BLUESKY_HANDLES = [
    "decrypt.co",
    "protos.com",
    "bloomberg.com",
    "reuters.com",
    "cnbc.com",
    "wsj.com",
    "economist.com",
]
MASTODON_HASHTAGS = ["bitcoin", "ethereum", "crypto"]

# Domyślny adres portfela do testów (np. publiczny adres Vitalika Buterina lub własny adres MetaMask)
DEFAULT_WALLET_ADDRESS = os.getenv(
    "DEFAULT_WALLET_ADDRESS",
    "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045",
)

# ==========================================
# 2. PULA MONITOROWANYCH AKTYWÓW RYNKOWYCH
# ==========================================
# Szeroka lista aktywów śledzonych przez Agenta niezależnie od zawartości portfela (pod dywersyfikację)
MARKET_WATCHLIST = [
    "bitcoin",
    "ethereum",
    "solana",
    "binancecoin",
    "ripple",
    "cardano",
    "chainlink",
    "avalanche-2",
    "polkadot",
    "uniswap",
]

# Aktywa defensywne / bezpieczna przystań na blockchainie (stablecoiny + stokenizowane złoto)
SAFE_HAVEN_ASSETS = ["tether", "usd-coin", "pax-gold"]

# Metadane i słowa kluczowe aktywów (do mapowania wiadomości i UI)
ASSET_METADATA = {
    "bitcoin": {"symbol": "BTC", "name": "Bitcoin", "keywords": ["bitcoin", "btc", "satoshi", "halving", "spot btc"]},
    "wrapped-bitcoin": {"symbol": "WBTC", "name": "Wrapped Bitcoin", "keywords": ["wbtc", "wrapped bitcoin", "bitcoin"]},
    "ethereum": {"symbol": "ETH", "name": "Ethereum", "keywords": ["ethereum", "eth", "vitalik", "erc-20", "layer 2", "l2"]},
    "solana": {"symbol": "SOL", "name": "Solana", "keywords": ["solana", "sol", "phantom"]},
    "binancecoin": {"symbol": "BNB", "name": "BNB", "keywords": ["binance", "bnb", "bsc"]},
    "ripple": {"symbol": "XRP", "name": "XRP", "keywords": ["ripple", "xrp", "sec ripple"]},
    "cardano": {"symbol": "ADA", "name": "Cardano", "keywords": ["cardano", "ada"]},
    "chainlink": {"symbol": "LINK", "name": "Chainlink", "keywords": ["chainlink", "link", "oracle", "ccip"]},
    "avalanche-2": {"symbol": "AVAX", "name": "Avalanche", "keywords": ["avalanche", "avax"]},
    "polkadot": {"symbol": "DOT", "name": "Polkadot", "keywords": ["polkadot", "dot", "parachain"]},
    "uniswap": {"symbol": "UNI", "name": "Uniswap", "keywords": ["uniswap", "uni", "dex"]},
    "aave": {"symbol": "AAVE", "name": "Aave", "keywords": ["aave", "defi lending"]},
    "tether": {"symbol": "USDT", "name": "Tether USD", "keywords": ["tether", "usdt", "stablecoin"]},
    "usd-coin": {"symbol": "USDC", "name": "USD Coin", "keywords": ["usdc", "circle", "stablecoin"]},
    "pax-gold": {"symbol": "PAXG", "name": "PAX Gold", "keywords": ["paxg", "pax gold", "gold", "złoto"]},
    "tron": {"symbol": "TRX", "name": "TRON", "keywords": ["tron", "trx"]},
    "litecoin": {"symbol": "LTC", "name": "Litecoin", "keywords": ["litecoin", "ltc"]},
    "dogecoin": {"symbol": "DOGE", "name": "Dogecoin", "keywords": ["dogecoin", "doge"]},
    "polygon-ecosystem-token": {"symbol": "POL", "name": "Polygon", "keywords": ["polygon", "matic", "pol"]},
    "matic-network": {"symbol": "POL", "name": "Polygon", "keywords": ["polygon", "matic", "pol"]},
}

# ==========================================
# 3. PARAMETRY MODUŁU ANALITYCZNEGO (Rozdz. 1.3 i 2.2)
# ==========================================
HISTORICAL_DAYS_DEFAULT = 90

# Średnie kroczące (MA)
SMA_SHORT_WINDOW = 20
SMA_LONG_WINDOW = 50
EMA_SHORT_WINDOW = 20
EMA_LONG_WINDOW = 50

# Wskaźnik siły względnej (RSI)
RSI_PERIOD = 14
RSI_OVERBOUGHT = 70.0
RSI_OVERSOLD = 30.0

# Wskaźnik MACD
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

# Ryzyko (Value at Risk) i efektywność (Sharpe / Sortino)
VAR_CONFIDENCE_LEVEL = 0.95   # 95% poziom ufności
RISK_FREE_RATE_ANNUAL = 0.04  # 4% w skali roku (próg odniesienia Rf / MAR)
TRADING_DAYS_CRYPTO = 365     # Rynek kryptowalut działa 24/7 (365 dni w roku)

# ==========================================
# 4. DOSTAWCY DANYCH RYNKOWYCH I KOGNITYWNYCH (Rozdz. 2.2 i 2.3)
# ==========================================
COINGECKO_API_BASE = os.getenv("COINGECKO_API_BASE", "https://api.coingecko.com/api/v3")
COINGECKO_API_KEY = os.getenv("COINGECKO_API_KEY", "")
COINGECKO_CACHE_TTL_MINUTES = int(os.getenv("COINGECKO_CACHE_TTL_MINUTES", "15"))

FEAR_GREED_API_URL = "https://api.alternative.me/fng/?limit=30&format=json"

# Oficjalne źródło dziennego Indeksu Ryzyka Geopolitycznego (Caldara & Iacoviello)
GPR_DATA_URL = os.getenv(
    "GPR_DATA_URL",
    "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
)
GPR_ROLLING_WINDOW = 30
GPR_SPIKE_THRESHOLD = 1.25  # +25% względem 30-dniowej średniej kroczącej

# Rzetelne kanały RSS (finanse, kryptowaluty, makroekonomia, geopolityka)
RSS_NEWS_FEEDS = [
    {"name": "CoinDesk", "url": "https://www.coindesk.com/arc/outboundfeeds/rss/", "type": "NEWS", "reliability": 1.15},
    {"name": "Cointelegraph", "url": "https://cointelegraph.com/rss", "type": "NEWS", "reliability": 1.05},
    {"name": "Decrypt", "url": "https://decrypt.co/feed", "type": "NEWS", "reliability": 1.00},
    {"name": "CNBC Economy", "url": "https://www.cnbc.com/id/20910258/device/rss/rss.html", "type": "MACRO", "reliability": 1.20},
    {"name": "BBC World News", "url": "https://feeds.bbci.co.uk/news/world/rss.xml", "type": "GEOPOLITICS", "reliability": 1.15},
    {"name": "BBC Business", "url": "https://feeds.bbci.co.uk/news/business/rss.xml", "type": "MACRO", "reliability": 1.15},
]

# Platforma X (dawniej Twitter) – wyselekcjonowani liderzy opinii i tematy
X_BEARER_TOKEN = os.getenv("X_BEARER_TOKEN", "")
X_INSIDER_ACCOUNTS = [
    "VitalikButerin",
    "cz_binance",
    "saylor",
    "WatcherGuru",
    "WuBlockchain",
    "DeItaone",
    "federalreserve",
]
X_TRENDING_QUERIES = [
    "(Bitcoin OR Ethereum OR crypto) (tariff OR sanctions OR SEC OR Fed OR rate)",
    "(crypto OR BTC) (hack OR exploit OR ETF OR regulation)",
]

# ==========================================
# 5. KONFIGURACJA MODUŁU NLP / AI (Rozdz. 2.3.2)
# ==========================================
# Dostępne tryby: "finbert_gemini" (domyślna hybryda 55/45 z automatycznym fallbackiem), "auto", "finbert", "gemini", "lexicon"
NLP_PROVIDER = os.getenv("NLP_PROVIDER", "finbert_gemini").lower()
FINBERT_MODEL_NAME = os.getenv("FINBERT_MODEL_NAME", "ProsusAI/finbert")
FINBERT_ALLOW_DOWNLOAD = os.getenv("FINBERT_ALLOW_DOWNLOAD", "false").lower() == "true"

# Opcjonalny klucz Google Gemini do generowania zaawansowanych uzasadnień i/lub analizy NLP
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")
GEMINI_LITE_MODEL_NAME = os.getenv("GEMINI_LITE_MODEL_NAME", "gemini-3.5-flash-lite")
# Ochrona limitów darmowego planu Google AI Studio (budżet zapytań + cache współdzielony między użytkownikami)
GEMINI_DAILY_REQUEST_LIMIT = int(os.getenv("GEMINI_DAILY_REQUEST_LIMIT", "180"))
GEMINI_RPM_LIMIT = int(os.getenv("GEMINI_RPM_LIMIT", "10"))
GEMINI_CACHE_TTL_RATIONALES_SEC = int(os.getenv("GEMINI_CACHE_TTL_RATIONALES_SEC", "2700"))  # 45 min
GEMINI_CACHE_TTL_SUMMARY_SEC = int(os.getenv("GEMINI_CACHE_TTL_SUMMARY_SEC", "1800"))        # 30 min
GEMINI_CACHE_TTL_QA_SEC = int(os.getenv("GEMINI_CACHE_TTL_QA_SEC", "900"))                   # 15 min
GEMINI_CACHE_TTL_SENTIMENT_SEC = int(os.getenv("GEMINI_CACHE_TTL_SENTIMENT_SEC", "604800"))  # 7 dni

# ==========================================
# 6. HARMONOGRAM RAPORTÓW, POWIADOMIENIA I BAZA DANYCH (Rozdz. 2.4)
# ==========================================
DB_PATH = os.getenv("DB_PATH", os.path.join(os.path.dirname(__file__), "database", "agent_data.db"))
GCS_BUCKET_NAME = get_secret_value("GCS_BUCKET_NAME", "")
GCS_PREFIX = get_secret_value("GCS_PREFIX", "ai_advisor")
LOCAL_PROFILES_DIR = os.getenv("LOCAL_PROFILES_DIR", os.path.join(os.path.dirname(__file__), "database", "profiles"))
MAX_CLOUD_PROFILES = int(os.getenv("MAX_CLOUD_PROFILES", "50"))
IS_CLOUD_RUN = (
    bool(os.getenv("K_SERVICE", "").strip())
    or bool(GCS_BUCKET_NAME)
    or os.getenv("MULTI_USER_ISOLATION", "false").lower() == "true"
)
SHARED_CACHE_DB_PATH = os.getenv(
    "SHARED_CACHE_DB_PATH",
    os.path.join("/tmp", "ai_advisor_shared_cache.db") if IS_CLOUD_RUN else DB_PATH,
)
SMTP_DAILY_LIMIT = int(os.getenv("SMTP_DAILY_LIMIT", "40"))
REPORT_TIMES = ["08:00", "20:00"]
SCRAPER_INTERVAL_MINUTES = int(os.getenv("SCRAPER_INTERVAL_MINUTES", "30"))


def get_active_session_db_path() -> str:
    """
    Zwraca ścieżkę do bazy SQLite dla bieżącej sesji:
    1) Jeśli użytkownik jest zalogowany na trwały profil (`active_profile` w `st.session_state`):
       zwraca ścieżkę do jego prywatnej bazy profilu (synchronizowanej z Google Cloud Storage
       lub lokalnym katalogiem `database/profiles/`).
    2) Lokalnie bez zalogowanego profilu: współdzielony trwały plik `DB_PATH`.
    3) Na Google Cloud Run (`K_SERVICE` / `GCS_BUCKET_NAME` / `MULTI_USER_ISOLATION=true`) w trybie Gość:
       odizolowana prywatna baza tymczasowa w `/tmp/ai_advisor_sessions/` (użytkownicy Gość nie widzą
       nawzajem swoich danych, a jednym kliknięciem mogą utworzyć trwały profil w Cloud Storage).
    """
    try:
        import streamlit as st

        active_prof = st.session_state.get("active_profile")
        if isinstance(active_prof, dict) and active_prof.get("local_db_path") and active_prof.get("profile_id"):
            prof_path = str(active_prof["local_db_path"])
            try:
                from database.cloud_profiles import get_profile_manager

                get_profile_manager().bind_db_path(prof_path, str(active_prof["profile_id"]))
            except Exception:
                pass
            return prof_path
    except Exception:
        pass

    if not IS_CLOUD_RUN:
        return DB_PATH
    try:
        import time
        import uuid
        import streamlit as st

        existing = st.session_state.get("_isolated_session_db_path")
        if isinstance(existing, str) and existing:
            return existing
        sess_dir = os.path.join("/tmp", "ai_advisor_sessions")
        os.makedirs(sess_dir, exist_ok=True)
        # Lekkie czyszczenie nieaktywnych tymczasowych baz Gościa starszych niż 3 godziny (ochrona RAM /tmp)
        now = time.time()
        try:
            for fname in os.listdir(sess_dir):
                fpath = os.path.join(sess_dir, fname)
                if os.path.isfile(fpath) and (now - os.path.getmtime(fpath)) > 10800:
                    try:
                        os.remove(fpath)
                    except OSError:
                        pass
        except OSError:
            pass
        new_path = os.path.join(sess_dir, f"guest_{uuid.uuid4().hex[:16]}.db")
        st.session_state["_isolated_session_db_path"] = new_path
        return new_path
    except Exception:
        return DB_PATH

# Konfiguracja SMTP (opcjonalna – brak danych przełącza raporty w tryb podglądu i archiwizacji w bazie)
SMTP_HOST = os.getenv("SMTP_HOST", "")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USER = os.getenv("SMTP_USER", "")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "")
SMTP_FROM = os.getenv("SMTP_FROM", SMTP_USER)
SMTP_FROM_NAME = os.getenv("SMTP_FROM_NAME", "Prywatny Doradca Portfelowy")
ALERT_RECIPIENT_EMAIL = os.getenv("ALERT_RECIPIENT_EMAIL", "")

# Opcjonalny kanał komunikatora (Telegram Bot API)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
