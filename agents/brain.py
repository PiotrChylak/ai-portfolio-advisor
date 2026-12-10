"""
Agent 2: Agent Kognitywno-Analityczny („Mózg systemu”) – Rozdz. 2.1 i 2.4.
Orkiestruje dwutorowy proces decyzyjny:
  - Tor A (Portfel użytkownika): skanuje portfel Web3 read-only, szacuje VaR/HHI/korelacje,
    generuje rekomendacje ochrony kapitału i dywersyfikacji.
  - Tor B (Szeroki rynek): analizuje MARKET_WATCHLIST oraz SAFE_HAVEN_ASSETS,
    szukając okazji inwestycyjnych i bezpiecznych przystani.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from agents.scraper import ScraperAgent
from config import (
    ASSET_METADATA,
    DEFAULT_WALLET_ADDRESS,
    HISTORICAL_DAYS_DEFAULT,
    MARKET_WATCHLIST,
    SAFE_HAVEN_ASSETS,
)
from core.models import (
    AlertItem,
    AssetHolding,
    BehavioralMacroSnapshot,
    CognitiveSignals,
    DecisionConfig,
    PortfolioRiskSummary,
    Recommendation,
    TechnicalSignals,
    utc_now_iso,
)
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine
from modules.cognitive import CognitiveAnalyzer, GeminiRationaleProvider, build_sentiment_provider
from modules.decision_matrix import DecisionEngine
from modules.notifier import NotificationManager
from wallet.connector import WalletConnector


@dataclass
class AnalysisCycleResult:
    """Pełny wynik pojedynczego cyklu systemu wieloagentowego."""
    wallet_address: str
    wallet_mode: str
    wallet_status: str
    market_source: str
    nlp_engine: str
    holdings: list[AssetHolding] = field(default_factory=list)
    portfolio_risk: PortfolioRiskSummary = field(default_factory=PortfolioRiskSummary)
    correlation_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    macro_snapshot: BehavioralMacroSnapshot = field(default_factory=BehavioralMacroSnapshot)
    technical_signals: dict[str, TechnicalSignals] = field(default_factory=dict)
    cognitive_signals: dict[str, CognitiveSignals] = field(default_factory=dict)
    recommendations: list[Recommendation] = field(default_factory=list)
    new_alerts: list[AlertItem] = field(default_factory=list)
    news_count: int = 0
    use_llm_rationale: bool = False
    rationale_engine: str = "Szablon lokalny"
    rationale_warning: str = ""
    portfolio_ai_summary: str = ""
    completed_at: str = field(default_factory=utc_now_iso)


class BrainAgent:
    """Główny silnik koordynujący pracę ScraperAgent, AnalyticalEngine, CognitiveAnalyzer i DecisionEngine."""

    def __init__(
        self,
        db: DatabaseManager | None = None,
        nlp_mode: str = "auto",
        use_llm_rationale: bool = False,
        offline_mode: bool = False,
        decision_config: DecisionConfig | None = None,
    ):
        self.db = db or DatabaseManager()
        self.offline_mode = offline_mode
        self.use_llm_rationale = use_llm_rationale
        self.wallet_connector = WalletConnector()
        self.scraper = ScraperAgent(db=self.db, offline_mode=offline_mode)
        self.analytical = AnalyticalEngine()
        sentiment_provider = build_sentiment_provider(mode=nlp_mode)
        self.cognitive = CognitiveAnalyzer(sentiment_provider=sentiment_provider)
        cfg = decision_config or self.db.load_decision_config()
        # Przy trybie Gemini generujemy opisy jednym zbiorczym zapytaniem (batch) po wyliczeniu matrycy
        self.decision_engine = DecisionEngine(config=cfg, use_llm_rationale=False)
        self.gemini_rationale = GeminiRationaleProvider() if use_llm_rationale else None
        self.notifier = NotificationManager(db=self.db)

    def run_full_cycle(
        self,
        wallet_address: str = DEFAULT_WALLET_ADDRESS,
        use_demo_wallet: bool = True,
        historical_days: int = HISTORICAL_DAYS_DEFAULT,
        dispatch_external_alerts: bool = False,
        network: str = "ethereum",
    ) -> AnalysisCycleResult:
        """Uruchamia pełny cykl MAS: Portfel (Multi-chain) -> Scraper -> NLP+GPR -> Technika+VaR+CAPM -> Decyzje -> Alerty."""
        raw_holdings = self.wallet_connector.fetch_wallet_holdings(
            wallet_address=wallet_address,
            use_demo_fallback=use_demo_wallet or self.offline_mode,
            network=network,
        )
        wallet_mode = (
            "DEMO"
            if (use_demo_wallet or self.offline_mode or "demonstracyjny" in self.wallet_connector.last_status_message.lower())
            else f"WEB3 ({network.upper()})"
        )
        portfolio_ids = [h["coingecko_id"] for h in raw_holdings]

        # 2. Agent 1 (Scraper): pobranie danych ilościowych, Fear&Greed, GPR i wiadomości/Social
        paper_ids_pre = [p["coingecko_id"] for p in self.db.get_paper_positions()]
        extracted = self.scraper.run_extraction(
            extra_asset_ids=list(dict.fromkeys(portfolio_ids + paper_ids_pre)),
            historical_days=historical_days,
            fetch_history_for_all=True,
        )
        market_snapshots = extracted["market_snapshots"]
        macro: BehavioralMacroSnapshot = extracted["macro_snapshot"]
        raw_news = extracted["raw_news"]

        # 3. Moduł Kognitywny (NLP + ważenie GPR)
        scored_news = self.cognitive.score_news_batch(raw_news, macro)
        self.db.save_news_items(scored_news)
        all_recent_news = self.db.get_news_items(limit=120)

        # 4. Wycena pozycji w portfelu
        holdings: list[AssetHolding] = []
        for item in raw_holdings:
            cid = item["coingecko_id"]
            snap = market_snapshots.get(cid)
            price = snap.price_usd if snap else (1.0 if item.get("is_stablecoin") else 0.0)
            chg = snap.change_24h_pct if snap else 0.0
            bal = float(item["balance"])
            holdings.append(
                AssetHolding(
                    symbol=item["symbol"],
                    coingecko_id=cid,
                    balance=bal,
                    is_stablecoin=bool(item.get("is_stablecoin", False)),
                    price_usd=round(price, 6),
                    value_usd=round(bal * price, 2),
                    change_24h_pct=round(chg, 2),
                )
            )

        # 5. Moduł Analityczny: szeregi historyczne, wskaźniki techniczne i ryzyko portfela
        active_watchlist = self.db.get_active_watchlist()
        catalog = self.db.get_asset_catalog()
        paper_ids = [p["coingecko_id"] for p in self.db.get_paper_positions()]
        all_target_ids = list(dict.fromkeys(portfolio_ids + active_watchlist + paper_ids + SAFE_HAVEN_ASSETS))
        price_histories: dict[str, pd.DataFrame] = {}
        tech_signals: dict[str, TechnicalSignals] = {}
        cog_signals: dict[str, CognitiveSignals] = {}

        for cid in all_target_ids:
            df = self.db.get_price_history(cid, limit_days=historical_days)
            price_histories[cid] = df
            sym = catalog.get(cid, {}).get("symbol", cid[:5].upper())
            tech_signals[cid] = self.analytical.analyze_asset(cid, sym, df)
            cog_signals[cid] = self.cognitive.aggregate_for_asset(cid, sym, all_recent_news, macro)

        cost_basis_map = self.db.get_setting("portfolio_cost_basis", {})
        if not isinstance(cost_basis_map, dict):
            cost_basis_map = {}

        portfolio_risk, corr_matrix = self.analytical.analyze_portfolio_risk(
            holdings=holdings,
            price_histories=price_histories,
            decision_cfg=self.decision_engine.config,
            cost_basis_map=cost_basis_map,
        )

        # Zapis migawki portfela
        self.db.save_wallet_snapshot(
            wallet_address=wallet_address,
            mode=wallet_mode,
            holdings=holdings,
            total_value_usd=portfolio_risk.total_value_usd,
            liquid_capital_usd=portfolio_risk.liquid_capital_usd,
            var_95_pct=portfolio_risk.var_95_daily_pct,
            hhi_concentration=portfolio_risk.hhi_concentration,
        )

        # 6. Matryca Decyzyjna: Tor A (Portfel) + Tor B (Rynek & Safe Havens)
        recommendations: list[Recommendation] = []
        portfolio_id_set = set(portfolio_ids)

        for cid in all_target_ids:
            if cid in portfolio_id_set:
                scope = "PORTFOLIO"
            elif cid in SAFE_HAVEN_ASSETS:
                scope = "SAFE_HAVEN"
            else:
                scope = "MARKET"

            rec = self.decision_engine.evaluate_asset(
                tech=tech_signals[cid],
                cog=cog_signals[cid],
                macro=macro,
                scope=scope,
                portfolio_risk=portfolio_risk,
            )
            recommendations.append(rec)

        # 6b. Opcjonalne wzbogacenie uzasadnień i podsumowania portfela jednym zapytaniem Gemini AI
        rationale_engine = "Szablon lokalny"
        rationale_warning = ""
        portfolio_ai_summary = ""

        if self.use_llm_rationale and self.gemini_rationale is not None and not self.offline_mode:
            batch_payload = []
            for rec in recommendations:
                t = tech_signals[rec.coingecko_id]
                c = cog_signals[rec.coingecko_id]
                batch_payload.append(
                    {
                        "coingecko_id": rec.coingecko_id,
                        "symbol": rec.symbol,
                        "scope": rec.scope,
                        "action": rec.action,
                        "protective_override": rec.protective_override,
                        "rule_triggered": rec.rule_triggered,
                        "technical_score": rec.technical_score,
                        "rsi": t.rsi,
                        "trend": t.trend_direction,
                        "var95": t.var_95_daily_pct,
                        "sentiment_score": rec.sentiment_score,
                        "top_headline": c.top_headlines[0]["title"] if c.top_headlines else "",
                    }
                )
            port_data = {
                "total_value_usd": portfolio_risk.total_value_usd,
                "liquid_share_pct": portfolio_risk.liquid_share_pct,
                "var_95_daily_pct": portfolio_risk.var_95_daily_pct,
                "hhi": portfolio_risk.hhi_concentration,
                "diversification_alert": portfolio_risk.diversification_alert,
                "holdings": [{"symbol": h.symbol, "weight_pct": h.weight_pct} for h in holdings],
            }
            gem_map, portfolio_ai_summary = self.gemini_rationale.generate_batch_rationales(
                items=batch_payload,
                macro_snapshot=macro,
                portfolio_summary_data=port_data,
            )
            if gem_map:
                for rec in recommendations:
                    if rec.coingecko_id in gem_map:
                        rec.rationale = gem_map[rec.coingecko_id]
                rationale_engine = f"Gemini AI ({self.gemini_rationale.model_name})"
            else:
                rationale_warning = self.gemini_rationale.last_error or "Gemini nie zwróciło odpowiedzi — użyto szablonu lokalnego."
        elif self.use_llm_rationale and self.offline_mode:
            rationale_warning = "Tryb offline jest włączony — Gemini AI wymaga połączenia z internetem."

        self.db.save_recommendations(recommendations)

        # 7. Alerty asynchroniczne
        new_alerts = self.notifier.evaluate_and_emit_alerts(
            recommendations=recommendations,
            portfolio_risk=portfolio_risk,
            macro=macro,
            dispatch_external=dispatch_external_alerts,
        )

        return AnalysisCycleResult(
            wallet_address=wallet_address,
            wallet_mode=wallet_mode,
            wallet_status=self.wallet_connector.last_status_message,
            market_source=extracted["market_source"],
            nlp_engine=self.cognitive.sentiment_provider.engine_name,
            holdings=holdings,
            portfolio_risk=portfolio_risk,
            correlation_matrix=corr_matrix,
            macro_snapshot=macro,
            technical_signals=tech_signals,
            cognitive_signals=cog_signals,
            recommendations=recommendations,
            new_alerts=new_alerts,
            news_count=len(all_recent_news),
            use_llm_rationale=self.use_llm_rationale,
            rationale_engine=rationale_engine,
            rationale_warning=rationale_warning,
            portfolio_ai_summary=portfolio_ai_summary,
        )
