"""
Wspólne modele domenowe (dataclasses) dla systemu wieloagentowego.
Zapewniają spójny kontrakt danych między Agentem Ekstrakcji, Modułem Analitycznym,
Modułem Kognitywnym, Silnikiem Decyzyjnym, Bazą Danych oraz Interfejsem Webowym.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional


def utc_now_iso() -> str:
    """Zwraca bieżący znacznik czasu UTC w formacie ISO-8601."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class AssetHolding:
    """Pojedyncza pozycja odczytana z portfela Web3 (tryb read-only) lub portfela demo."""
    symbol: str
    coingecko_id: str
    balance: float
    is_stablecoin: bool = False
    price_usd: float = 0.0
    value_usd: float = 0.0
    change_24h_pct: float = 0.0
    weight_pct: float = 0.0
    avg_buy_price: Optional[float] = None
    unrealized_pnl_usd: Optional[float] = None
    unrealized_pnl_pct: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MarketSnapshot:
    """Bieżąca migawka rynkowa pojedynczego aktywa."""
    coingecko_id: str
    symbol: str
    name: str
    price_usd: float
    volume_24h: float = 0.0
    market_cap: float = 0.0
    change_24h_pct: float = 0.0
    source: str = "coingecko"
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BehavioralMacroSnapshot:
    """Zagregowane wskaźniki behawioralne i geopolityczne (Fear & Greed + GPR)."""
    fear_greed_value: float = 50.0
    fear_greed_label: str = "Neutral"
    gpr_value: float = 100.0
    gpr_ma_30: float = 100.0
    gpr_spike_ratio: float = 1.0
    gpr_is_elevated: bool = False
    gpr_source: str = "proxy"
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TechnicalSignals:
    """Wynik analizy ilościowej (SMA/EMA, RSI, MACD, VaR) dla pojedynczego aktywa."""
    coingecko_id: str
    symbol: str
    current_price: float
    sma_short: Optional[float] = None
    sma_long: Optional[float] = None
    ema_short: Optional[float] = None
    ema_long: Optional[float] = None
    trend_direction: str = "NEUTRAL"        # UPTREND / DOWNTREND / NEUTRAL
    ma_crossover: str = "NONE"              # GOLDEN_CROSS / DEATH_CROSS / NONE
    rsi: Optional[float] = None
    rsi_signal: str = "NEUTRAL"             # OVERSOLD_REBOUND / OVERBOUGHT_REVERSAL / OVERSOLD / OVERBOUGHT / BULLISH_50 / BEARISH_50 / NEUTRAL
    macd_line: Optional[float] = None
    macd_signal_line: Optional[float] = None
    macd_hist: Optional[float] = None
    macd_signal: str = "NEUTRAL"            # BULLISH_CROSS / BEARISH_CROSS / ABOVE_ZERO / BELOW_ZERO / NEUTRAL
    # Rozszerzone wskaźniki z Rozdz. 1.3 (Bruni, 2017; Chen & Zhu, 2023)
    atr_14: Optional[float] = None
    atr_pct: Optional[float] = None
    adx_14: Optional[float] = None
    williams_r: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None
    volatility_annual: float = 0.0
    var_95_daily_pct: float = 0.0
    var_99_daily_pct: float = 0.0
    cvar_95_daily_pct: float = 0.0
    technical_score: float = 0.0            # [-1.0, +1.0]
    component_scores: dict[str, float] = field(default_factory=dict)
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PortfolioRiskSummary:
    """Podsumowanie ryzyka i dywersyfikacji całego portfela (MPT + VaR + CAPM)."""
    total_value_usd: float = 0.0
    invested_value_usd: float = 0.0
    liquid_capital_usd: float = 0.0         # Stablecoiny / wolny kapitał
    liquid_share_pct: float = 0.0
    var_95_daily_usd: float = 0.0
    var_95_daily_pct: float = 0.0
    var_99_daily_usd: float = 0.0
    var_99_daily_pct: float = 0.0
    cvar_95_daily_pct: float = 0.0
    hhi_concentration: float = 0.0          # 0..1 (im wyższe, tym gorsza dywersyfikacja)
    diversification_label: str = "Brak danych"
    avg_pairwise_correlation: float = 0.0
    diversification_alert: bool = False
    diversification_message: str = ""
    sharpe_estimate: float = 0.0
    sortino_estimate: float = 0.0
    # Miary CAPM względem benchmarku BTC (Górka, 2025)
    beta_vs_btc: float = 0.0
    treynor_ratio: float = 0.0
    jensens_alpha_pct: float = 0.0
    total_unrealized_pnl_usd: Optional[float] = None
    total_unrealized_pnl_pct: Optional[float] = None
    disposition_effect_warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NewsItem:
    """Pojedyncza wiadomość z portalu finansowego, makroekonomicznego lub platformy X."""
    title: str
    url: str
    source: str
    source_type: str = "NEWS"               # NEWS | X_SOCIAL | MACRO | GEOPOLITICS
    summary: str = ""
    published_at: str = field(default_factory=utc_now_iso)
    asset_tags: list[str] = field(default_factory=lambda: ["MACRO"])
    source_reliability: float = 1.0         # Waga rzetelności źródła (0.5 - 1.2)
    sentiment_score: float = 0.0            # Surowy wynik NLP [-1.0, +1.0]
    sentiment_label: str = "NEUTRAL"        # POSITIVE | NEGATIVE | NEUTRAL
    gpr_adjusted_score: float = 0.0         # Wynik po korekcie o dzienny indeks GPR
    nlp_engine: str = "lexicon"
    is_geopolitical: bool = False
    event_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CognitiveSignals:
    """Zagregowany obraz kognitywny (NLP + GPR) dla pojedynczego aktywa."""
    coingecko_id: str
    symbol: str
    raw_sentiment: float = 0.0              # [-1.0, +1.0]
    gpr_adjusted_sentiment: float = 0.0     # [-1.0, +1.0]
    gpr_multiplier: float = 1.0
    news_count: int = 0
    negative_ratio: float = 0.0
    geopolitical_shock: bool = False
    top_headlines: list[dict[str, Any]] = field(default_factory=list)
    nlp_engine: str = "lexicon"
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DecisionConfig:
    """Konfigurowalne parametry matrycy decyzyjnej (łatwe do strojenia i eksperymentów)."""
    weight_technical: float = 0.50
    weight_sentiment: float = 0.40
    weight_fear_greed: float = 0.10
    buy_threshold: float = 0.28
    strong_buy_threshold: float = 0.55
    sell_threshold: float = -0.25
    # Progi Blokady Behawioralnej / Ochronnej (Rozdz. 2.4)
    protective_tech_min: float = 0.15       # Wskaźniki techniczne wskazują wzrosty
    protective_sentiment_max: float = -0.28 # Moduł NLP wykrywa silnie negatywny wydźwięk
    protective_gpr_ratio: float = 1.25      # Skok dziennego GPR powyżej 125% średniej
    # Progi alertów ryzyka portfela
    var_alert_threshold_pct: float = 5.5    # Dzienny 95% VaR > 5.5% wywołuje alert
    hhi_alert_threshold: float = 0.45       # Nadmierna koncentracja portfela
    fear_greed_extreme_greed: float = 78.0
    fear_greed_extreme_fear: float = 22.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DecisionConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class Recommendation:
    """Rekomendacja inwestycyjna generowana przez Agenta w paradygmacie Human-in-the-Loop."""
    coingecko_id: str
    symbol: str
    scope: str                              # PORTFOLIO | MARKET | SAFE_HAVEN
    action: str                             # SILNE KUP | KUP | TRZYMAJ | WSTRZYMAJ SIĘ | SPRZEDAJ
    confidence: float                       # 0.0 - 1.0
    combined_score: float                   # [-1.0, +1.0]
    technical_score: float
    sentiment_score: float
    fear_greed_value: float
    gpr_value: float
    gpr_spike_ratio: float
    protective_override: bool = False
    rule_triggered: str = "STANDARD"        # STRONG_CONFIRMATION | PROTECTIVE_OVERRIDE | BEARISH_CONSENSUS | DIVERSIFICATION | NEUTRAL
    rationale: str = ""
    current_price: float = 0.0
    hitl_status: str = "PENDING"            # PENDING | ACCEPTED | REJECTED | DEFERRED
    hitl_note: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    rec_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AlertItem:
    """Asynchroniczny alert krytyczny czasu rzeczywistego (Rozdz. 2.4)."""
    severity: str                           # CRITICAL | WARNING | OPPORTUNITY
    category: str                           # PROTECTIVE_OVERRIDE | GPR_SHOCK | VAR_BREACH | DIVERSIFICATION | OPPORTUNITY
    title: str
    message: str
    asset_id: str = "PORTFOLIO"
    is_read: bool = False
    created_at: str = field(default_factory=utc_now_iso)
    alert_id: Optional[int] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
