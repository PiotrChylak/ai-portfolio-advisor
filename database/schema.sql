-- Schemat bazy danych SQLite dla Systemu Wieloagentowego AI (Zarządzanie Portfelem)
-- Zaprojektowany w sposób umożliwiający bezproblemową migrację do PostgreSQL na serwerze dedykowanym.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS wallet_snapshots (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wallet_address TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'DEMO',
    total_value_usd REAL NOT NULL DEFAULT 0.0,
    liquid_capital_usd REAL NOT NULL DEFAULT 0.0,
    var_95_pct REAL NOT NULL DEFAULT 0.0,
    hhi_concentration REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS wallet_holdings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER NOT NULL,
    symbol TEXT NOT NULL,
    coingecko_id TEXT NOT NULL,
    balance REAL NOT NULL,
    is_stablecoin INTEGER NOT NULL DEFAULT 0,
    price_usd REAL NOT NULL DEFAULT 0.0,
    value_usd REAL NOT NULL DEFAULT 0.0,
    change_24h_pct REAL NOT NULL DEFAULT 0.0,
    weight_pct REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (snapshot_id) REFERENCES wallet_snapshots(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS market_snapshots (
    coingecko_id TEXT PRIMARY KEY,
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    price_usd REAL NOT NULL,
    volume_24h REAL NOT NULL DEFAULT 0.0,
    market_cap REAL NOT NULL DEFAULT 0.0,
    change_24h_pct REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'coingecko',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS price_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coingecko_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    price REAL NOT NULL,
    volume REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'coingecko',
    UNIQUE(coingecko_id, timestamp)
);

CREATE INDEX IF NOT EXISTS idx_price_history_asset_ts
    ON price_history (coingecko_id, timestamp);

CREATE TABLE IF NOT EXISTS macro_indicators (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    indicator_type TEXT NOT NULL,      -- 'FEAR_GREED' lub 'GPR'
    date_str TEXT NOT NULL,            -- YYYY-MM-DD
    value REAL NOT NULL,
    secondary_value REAL DEFAULT NULL, -- np. gpr_ma_30
    label TEXT DEFAULT '',
    source TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(indicator_type, date_str)
);

CREATE INDEX IF NOT EXISTS idx_macro_type_date
    ON macro_indicators (indicator_type, date_str);

CREATE TABLE IF NOT EXISTS news_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    content_hash TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    url TEXT NOT NULL,
    source TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'NEWS',
    summary TEXT DEFAULT '',
    published_at TEXT NOT NULL,
    asset_tags_json TEXT NOT NULL DEFAULT '["MACRO"]',
    source_reliability REAL NOT NULL DEFAULT 1.0,
    sentiment_score REAL NOT NULL DEFAULT 0.0,
    sentiment_label TEXT NOT NULL DEFAULT 'NEUTRAL',
    gpr_adjusted_score REAL NOT NULL DEFAULT 0.0,
    nlp_engine TEXT NOT NULL DEFAULT 'lexicon',
    is_geopolitical INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_news_published
    ON news_events (published_at DESC);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coingecko_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'MARKET',
    action TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.5,
    combined_score REAL NOT NULL DEFAULT 0.0,
    technical_score REAL NOT NULL DEFAULT 0.0,
    sentiment_score REAL NOT NULL DEFAULT 0.0,
    fear_greed_value REAL NOT NULL DEFAULT 50.0,
    gpr_value REAL NOT NULL DEFAULT 100.0,
    gpr_spike_ratio REAL NOT NULL DEFAULT 1.0,
    protective_override INTEGER NOT NULL DEFAULT 0,
    rule_triggered TEXT NOT NULL DEFAULT 'STANDARD',
    rationale TEXT NOT NULL DEFAULT '',
    current_price REAL NOT NULL DEFAULT 0.0,
    hitl_status TEXT NOT NULL DEFAULT 'PENDING',
    hitl_note TEXT NOT NULL DEFAULT '',
    hitl_decided_at TEXT DEFAULT NULL,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_recommendations_created
    ON recommendations (created_at DESC);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    severity TEXT NOT NULL DEFAULT 'WARNING',
    category TEXT NOT NULL DEFAULT 'GENERAL',
    title TEXT NOT NULL,
    message TEXT NOT NULL,
    asset_id TEXT NOT NULL DEFAULT 'PORTFOLIO',
    is_read INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_alerts_created
    ON alerts (created_at DESC);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_type TEXT NOT NULL DEFAULT 'SCHEDULED',
    subject TEXT NOT NULL,
    html_body TEXT NOT NULL,
    text_body TEXT NOT NULL,
    delivery_status TEXT NOT NULL DEFAULT 'ARCHIVED',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paper_positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    coingecko_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    amount_usd REAL NOT NULL,
    quantity REAL NOT NULL,
    entry_price REAL NOT NULL,
    entry_date TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_paper_positions_asset
    ON paper_positions (coingecko_id, entry_date);
