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
from modules.sell_simulator import evaluate_position_sl_tp, normalize_position_risk_rules
from wallet.connector import WalletConnector


@dataclass
class AnalysisCycleResult:
    """Pełny wynik pojedynczego cyklu systemu wieloagentowego."""
    wallet_address: str
    wallet_mode: str
    wallet_status: str
    market_source: str
    nlp_engine: str
    nlp_mode: str = "auto"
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
    wallet_scan_reports: list[dict[str, Any]] = field(default_factory=list)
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
        self.nlp_mode = nlp_mode
        self.use_llm_rationale = use_llm_rationale
        self.wallet_connector = WalletConnector()
        self.scraper = ScraperAgent(db=self.db, offline_mode=offline_mode)
        self.analytical = AnalyticalEngine()
        sentiment_provider = build_sentiment_provider(mode=nlp_mode, offline_mode=offline_mode)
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
        network: str = "auto",
        wallet_entries: list[dict[str, Any]] | None = None,
        prefetched_extraction: dict[str, Any] | None = None,
    ) -> AnalysisCycleResult:
        """Uruchamia pełny cykl MAS (z jednym atomowym zapisem profilu do Cloud Storage na końcu)."""
        with self.db.batch_sync():
            return self._run_full_cycle_impl(
                wallet_address=wallet_address,
                use_demo_wallet=use_demo_wallet,
                historical_days=historical_days,
                dispatch_external_alerts=dispatch_external_alerts,
                network=network,
                wallet_entries=wallet_entries,
                prefetched_extraction=prefetched_extraction,
            )

    def _run_full_cycle_impl(
        self,
        wallet_address: str = DEFAULT_WALLET_ADDRESS,
        use_demo_wallet: bool = True,
        historical_days: int = HISTORICAL_DAYS_DEFAULT,
        dispatch_external_alerts: bool = False,
        network: str = "auto",
        wallet_entries: list[dict[str, Any]] | None = None,
        prefetched_extraction: dict[str, Any] | None = None,
    ) -> AnalysisCycleResult:
        """Właściwa realizacja pełnego cyklu MAS: Portfel(e) Multi-chain -> Scraper -> NLP+GPR -> Technika+VaR+CAPM -> Decyzje -> Alerty."""
        fallback_demo = use_demo_wallet or self.offline_mode
        custom_demo = self.db.get_setting("custom_demo_holdings", None)
        if not isinstance(custom_demo, list) or not custom_demo:
            custom_demo = None

        if wallet_entries is not None:
            raw_holdings = self.wallet_connector.fetch_multi_wallet_holdings(
                wallet_entries=wallet_entries,
                use_demo_fallback=fallback_demo,
                custom_demo_holdings=custom_demo,
            )
            active_addrs = [str(e.get("address", "")).strip() for e in wallet_entries if e.get("enabled", True) and e.get("address")]
            if active_addrs:
                wallet_address = active_addrs[0] if len(active_addrs) == 1 else f"MULTI ({len(active_addrs)} portf.)"
        else:
            raw_holdings = self.wallet_connector.fetch_wallet_holdings(
                wallet_address=wallet_address,
                use_demo_fallback=fallback_demo,
                network=network,
                custom_demo_holdings=custom_demo,
            )

        chains_tag = ", ".join(self.wallet_connector.last_active_chains[:4]) or (network.upper() if network else "MULTI")
        status_low = self.wallet_connector.last_status_message.lower()
        wallet_mode = (
            "DEMO"
            if (fallback_demo or "demonstracyjny" in status_low or "portfel demo" in status_low)
            else f"WEB3 ({chains_tag})"
        )
        portfolio_ids = [h["coingecko_id"] for h in raw_holdings]

        # 2. Agent 1 (Scraper): pobranie danych ilościowych, Fear&Greed, GPR i wiadomości/Social
        paper_ids_pre = [p["coingecko_id"] for p in self.db.get_paper_positions()]
        if prefetched_extraction is not None:
            market_snapshots = dict(prefetched_extraction.get("market_snapshots") or {})
            macro = prefetched_extraction["macro_snapshot"]
            raw_news = list(prefetched_extraction.get("raw_news") or [])
            extracted = {
                "market_snapshots": market_snapshots,
                "macro_snapshot": macro,
                "raw_news": raw_news,
                "market_source": str(prefetched_extraction.get("market_source") or "prefetched"),
            }
            self.db.upsert_market_snapshots(market_snapshots)
            fg_rows = prefetched_extraction.get("fg_rows")
            if isinstance(fg_rows, list) and fg_rows:
                self.db.upsert_macro_indicators("FEAR_GREED", fg_rows)
            gpr_rows = prefetched_extraction.get("gpr_rows")
            if isinstance(gpr_rows, list) and gpr_rows:
                self.db.upsert_macro_indicators("GPR", gpr_rows)

            active_wl_pre = self.db.get_active_watchlist()
            needed_ids = list(dict.fromkeys(portfolio_ids + paper_ids_pre + active_wl_pre + SAFE_HAVEN_ASSETS))
            prefetched_histories = prefetched_extraction.get("price_histories") or {}
            missing_hist_ids: list[str] = []
            for cid in needed_ids:
                df_h = prefetched_histories.get(cid)
                if df_h is not None and not df_h.empty:
                    src_h = (
                        str(df_h["source"].dropna().iloc[-1])
                        if ("source" in df_h.columns and not df_h["source"].dropna().empty)
                        else "coingecko"
                    )
                    self.db.save_price_history(cid, df_h, source=src_h)
                else:
                    missing_hist_ids.append(cid)

            missing_snap_ids = [cid for cid in needed_ids if cid not in market_snapshots]
            if missing_snap_ids:
                extra_snaps = self.scraper.market_provider.fetch_current_markets(missing_snap_ids)
                market_snapshots.update(extra_snaps)
                self.db.upsert_market_snapshots(extra_snaps)
            for cid in missing_hist_ids:
                self.scraper.market_provider.fetch_historical_series(cid, days=historical_days)
        else:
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
        else:
            cost_basis_map = dict(cost_basis_map)
        if wallet_mode == "DEMO" and custom_demo:
            for item in custom_demo:
                cid_c = str(item.get("coingecko_id", "")).strip()
                try:
                    abp = float(item.get("avg_buy_price") or 0.0)
                except Exception:
                    abp = 0.0
                if cid_c and abp > 0 and cid_c not in cost_basis_map:
                    cost_basis_map[cid_c] = abp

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
        pos_risk_rules = normalize_position_risk_rules(self.db.get_setting("position_risk_rules", None))
        sl_tp_triggers = evaluate_position_sl_tp(holdings, rules=pos_risk_rules)
        holding_by_id = {h.coingecko_id: h for h in holdings}
        from modules.cognitive import TemplateRationaleProvider

        template_rat = TemplateRationaleProvider()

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
            # Spersonalizowany szablon lokalny (uwzględnia wagę, kwotę pozycji, płynność, PnL, SL/TP oraz poziomy SMA20/50)
            t_sig = tech_signals[cid]
            c_sig = cog_signals[cid]
            h_obj = holding_by_id.get(cid)
            trig_obj = sl_tp_triggers.get(cid)
            personal_ctx = {
                "weight_pct": h_obj.weight_pct if h_obj is not None else 0.0,
                "value_usd": h_obj.value_usd if h_obj is not None else 0.0,
                "liquid_capital_usd": portfolio_risk.liquid_capital_usd,
                "liquid_share_pct": portfolio_risk.liquid_share_pct,
                "avg_buy_price": h_obj.avg_buy_price if (h_obj is not None and not h_obj.is_stablecoin) else None,
                "unrealized_pnl_pct": h_obj.unrealized_pnl_pct if (h_obj is not None and not h_obj.is_stablecoin) else None,
                "sl_tp_trigger": trig_obj["status"] if trig_obj else "",
                "sl_tp_threshold_pct": trig_obj["threshold_pct"] if trig_obj else None,
            }
            rec.rationale = template_rat.generate_rationale(
                recommendation=rec,
                technical_details={
                    "rsi": t_sig.rsi,
                    "trend_direction": t_sig.trend_direction,
                    "macd_signal": t_sig.macd_signal,
                    "var_95_daily_pct": t_sig.var_95_daily_pct,
                    "sma_20": t_sig.sma_short,
                    "sma_50": t_sig.sma_long,
                    "atr_pct": t_sig.atr_pct,
                    "personal_context": personal_ctx,
                },
                cognitive_details={"top_headlines": c_sig.top_headlines},
                macro_snapshot=macro,
            )
            recommendations.append(rec)

        # 6b. Opcjonalne wzbogacenie uzasadnień i podsumowania portfela jednym zapytaniem Gemini AI
        rationale_engine = "Szablon lokalny"
        rationale_warning = ""
        portfolio_ai_summary = ""

        if self.use_llm_rationale and self.gemini_rationale is not None and not self.offline_mode:
            # Optymalizacja tokenów: Gemini generuje opisy dla 100% pozycji portfelowych oraz maks. 4 najbardziej
            # istotnych sygnałów spoza portfela (KUP / SILNE KUP / SPRZEDAJ / Blokada Ochronna).
            # Neutralne aktywa obserwowane (TRZYMAJ/WSTRZYMAJ SIĘ) korzystają z bezkosztowego szablonu PL.
            portfolio_recs = [r for r in recommendations if r.scope == "PORTFOLIO"]
            actionable_other = sorted(
                [
                    r for r in recommendations
                    if r.scope != "PORTFOLIO"
                    and (r.action in {"SILNE KUP", "KUP", "SPRZEDAJ"} or r.protective_override)
                ],
                key=lambda r: (1 if r.protective_override else 0, abs(r.combined_score)),
                reverse=True,
            )[:4]
            selected_for_llm = (portfolio_recs + actionable_other)[:10]

            batch_payload = []
            for rec in selected_for_llm:
                t = tech_signals[rec.coingecko_id]
                c = cog_signals[rec.coingecko_id]
                h_obj = holding_by_id.get(rec.coingecko_id)
                trig_obj = sl_tp_triggers.get(rec.coingecko_id)
                item_payload: dict[str, Any] = {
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
                    "sma_20": t.sma_short,
                    "sma_50": t.sma_long,
                    "atr_pct": t.atr_pct,
                    "sentiment_score": rec.sentiment_score,
                    "top_headline": c.top_headlines[0]["title"] if c.top_headlines else "",
                }
                if h_obj is not None:
                    item_payload["weight_pct"] = h_obj.weight_pct
                    item_payload["value_usd"] = round(float(h_obj.value_usd), 2)
                if h_obj is not None and h_obj.avg_buy_price and h_obj.avg_buy_price > 0 and not h_obj.is_stablecoin:
                    item_payload["current_price"] = h_obj.price_usd
                    item_payload["avg_buy_price"] = h_obj.avg_buy_price
                    item_payload["unrealized_pnl_pct"] = h_obj.unrealized_pnl_pct
                    item_payload["unrealized_pnl_usd"] = h_obj.unrealized_pnl_usd
                    if trig_obj:
                        item_payload["sl_tp_trigger"] = trig_obj["status"]
                        item_payload["sl_tp_threshold_pct"] = trig_obj["threshold_pct"]
                batch_payload.append(item_payload)

            d_cfg = self.decision_engine.config
            d_w_sum = max(1e-6, d_cfg.weight_technical + d_cfg.weight_sentiment + d_cfg.weight_fear_greed)
            strategy_profile = (
                "Defensywny"
                if (d_cfg.buy_threshold >= 0.29 or d_cfg.protective_gpr_ratio <= 1.18)
                else ("Agresywny" if d_cfg.buy_threshold <= 0.18 else "Zbalansowany")
            )
            # Najważniejsze newsy i rozkład nastrojów dla ludzkiej syntezy rynkowej w raporcie (0 dodatkowych zapytań API)
            seen_news_t: set[str] = set()
            ranked_news = sorted(
                all_recent_news,
                key=lambda it: abs(it.gpr_adjusted_score) + (0.25 if it.is_geopolitical else 0.0),
                reverse=True,
            )
            top_market_news: list[dict[str, Any]] = []
            for it in ranked_news:
                tk = (it.title or "").strip().lower()[:68]
                if not tk or tk in seen_news_t:
                    continue
                seen_news_t.add(tk)
                top_market_news.append(
                    {
                        "title": (it.title or "")[:105],
                        "source": (it.source or "")[:24],
                        "tone": it.sentiment_label,
                        "score": round(float(it.gpr_adjusted_score), 2),
                        "geo": bool(it.is_geopolitical),
                    }
                )
                if len(top_market_news) >= 6:
                    break
            pos_n = sum(1 for n in all_recent_news if n.sentiment_label == "POSITIVE")
            neg_n = sum(1 for n in all_recent_news if n.sentiment_label == "NEGATIVE")
            neu_n = max(0, len(all_recent_news) - pos_n - neg_n)
            avg_nlp_all = round(
                sum(float(n.gpr_adjusted_score) for n in all_recent_news) / max(1, len(all_recent_news)),
                2,
            )
            port_data = {
                "strategy_profile": f"{strategy_profile} (Tech {int(round(d_cfg.weight_technical/d_w_sum*100))}%/NLP {int(round(d_cfg.weight_sentiment/d_w_sum*100))}%)",
                "total_value_usd": portfolio_risk.total_value_usd,
                "liquid_capital_usd": portfolio_risk.liquid_capital_usd,
                "liquid_share_pct": portfolio_risk.liquid_share_pct,
                "var_95_daily_pct": portfolio_risk.var_95_daily_pct,
                "hhi": portfolio_risk.hhi_concentration,
                "diversification_alert": portfolio_risk.diversification_alert,
                "total_unrealized_pnl_usd": portfolio_risk.total_unrealized_pnl_usd,
                "total_unrealized_pnl_pct": portfolio_risk.total_unrealized_pnl_pct,
                "disposition_effect_warning": portfolio_risk.disposition_effect_warning,
                "news_mood": {"pos": pos_n, "neu": neu_n, "neg": neg_n, "avg_nlp": avg_nlp_all},
                "top_market_news": top_market_news,
                "sl_tp_triggers": [
                    {"symbol": v["symbol"], "status": v["status"], "pnl_pct": v["pnl_pct"], "threshold_pct": v["threshold_pct"]}
                    for v in sl_tp_triggers.values()
                ],
                "holdings": [
                    {
                        "symbol": h.symbol,
                        "weight_pct": h.weight_pct,
                        "value_usd": round(float(h.value_usd), 2),
                        **({"avg_buy_price": h.avg_buy_price, "unrealized_pnl_pct": h.unrealized_pnl_pct} if h.avg_buy_price else {}),
                    }
                    for h in holdings
                ],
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

        # 7. Alerty asynchroniczne (w tym opcjonalne progi Stop-Loss / Take-Profit dla pozycji z wpisaną ceną zakupu)
        new_alerts = self.notifier.evaluate_and_emit_alerts(
            recommendations=recommendations,
            portfolio_risk=portfolio_risk,
            macro=macro,
            dispatch_external=dispatch_external_alerts,
            holdings=holdings,
            position_risk_rules=pos_risk_rules,
        )

        return AnalysisCycleResult(
            wallet_address=wallet_address,
            wallet_mode=wallet_mode,
            wallet_status=self.wallet_connector.last_status_message,
            market_source=extracted["market_source"],
            nlp_engine=self.cognitive.sentiment_provider.engine_name,
            nlp_mode=self.nlp_mode,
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
            wallet_scan_reports=list(self.wallet_connector.last_wallet_reports),
        )
