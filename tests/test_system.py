"""
Kompleksowy zestaw testów jednostkowych i integracyjnych (unittest)
weryfikujący wszystkie kluczowe wymagania z Rozdziału 1 i 2 pracy magisterskiej.
"""

from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd

from agents.brain import BrainAgent
from agents.scraper import GeopoliticalRiskProvider, _generate_synthetic_history
from core.models import (
    AssetHolding,
    BehavioralMacroSnapshot,
    CognitiveSignals,
    DecisionConfig,
    NewsItem,
    Recommendation,
    TechnicalSignals,
)
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine
from modules.cognitive import (
    CognitiveAnalyzer,
    GPRWeightingEngine,
    LexiconSentimentAnalyzer,
    PortfolioQAAssistant,
)
from modules.decision_matrix import DecisionEngine
from testing.events_study import EventStudyAnalyzer
from testing.metrics import (
    calculate_calmar_ratio,
    calculate_information_ratio,
    calculate_sharpe_ratio,
    calculate_sortino_ratio,
)
from testing.nlp_benchmark import run_nlp_comparison
from testing.paper_tracker import evaluate_paper_portfolio, lookup_price_on_date
from testing.simulator import (
    BacktestSimulator,
    PortfolioBacktestSimulator,
    run_black_swan_stress_test,
)
from wallet.connector import WalletConnector


class TestMultiAgentPortfolioSystem(unittest.TestCase):

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_agent.db")
        self.db = DatabaseManager(db_path=self.db_path)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_analytical_indicators_and_portfolio_risk(self) -> None:
        engine = AnalyticalEngine()
        btc_df = _generate_synthetic_history("bitcoin", days=90)
        eth_df = _generate_synthetic_history("ethereum", days=90)

        sig = engine.analyze_asset("bitcoin", "BTC", btc_df)
        self.assertGreater(sig.current_price, 0.0)
        self.assertIsNotNone(sig.sma_short)
        self.assertIsNotNone(sig.sma_long)
        self.assertIsNotNone(sig.rsi)
        self.assertGreaterEqual(sig.rsi, 0.0)
        self.assertLessEqual(sig.rsi, 100.0)
        self.assertIsNotNone(sig.macd_line)
        self.assertGreaterEqual(sig.technical_score, -1.0)
        self.assertLessEqual(sig.technical_score, 1.0)
        self.assertGreaterEqual(sig.var_99_daily_pct, sig.var_95_daily_pct)

        holdings = [
            AssetHolding(symbol="BTC", coingecko_id="bitcoin", balance=0.2, price_usd=90000.0, value_usd=18000.0),
            AssetHolding(symbol="ETH", coingecko_id="ethereum", balance=3.0, price_usd=3000.0, value_usd=9000.0),
            AssetHolding(symbol="USDT", coingecko_id="tether", balance=3000.0, is_stablecoin=True, price_usd=1.0, value_usd=3000.0),
        ]
        risk, corr = engine.analyze_portfolio_risk(
            holdings=holdings,
            price_histories={"bitcoin": btc_df, "ethereum": eth_df},
        )
        self.assertAlmostEqual(risk.total_value_usd, 30000.0, places=1)
        self.assertAlmostEqual(risk.liquid_capital_usd, 3000.0, places=1)
        self.assertGreater(risk.hhi_concentration, 0.0)
        self.assertEqual(corr.shape, (2, 2))

    def test_cognitive_lexicon_and_gpr_weighting(self) -> None:
        lex = LexiconSentimentAnalyzer()
        pos_score, pos_label = lex.score_text("Spot Bitcoin ETF approval drives massive institutional rally")
        neg_score, neg_label = lex.score_text("Emergency trade war tariffs and sanctions trigger crypto market crash")
        self.assertGreater(pos_score, 0.25)
        self.assertEqual(pos_label, "POSITIVE")
        self.assertLess(neg_score, -0.25)
        self.assertEqual(neg_label, "NEGATIVE")

        # Regresja: dopasowanie całych wyrazów (nie myli 'ban' z 'Bank', ani 'war' z 'warns'/'Warsh')
        boj_score, _ = lex.score_text("Bank of Japan Explores Bringing Stablecoins Into Traditional Banking")
        self.assertGreaterEqual(boj_score, 0.0)
        warsh_score, _ = lex.score_text("Warsh speaks as agency boss warns about winter demand")
        self.assertGreater(warsh_score, -0.5)

        # Weryfikacja mechanizmu zaostrzania negatywnego sentymentu przy skoku GPR (Rozdz. 2.3.2)
        gpr_engine = GPRWeightingEngine(spike_threshold=1.25)
        ratio, mult, elevated = gpr_engine.compute_multiplier(gpr_value=155.0, gpr_ma_30=100.0)
        self.assertTrue(elevated)
        self.assertGreater(mult, 1.3)
        adjusted_neg = gpr_engine.adjust_score(-0.40, mult, is_geopolitical=True)
        self.assertLess(adjusted_neg, -0.55)

    def test_decision_matrix_rules(self) -> None:
        engine = DecisionEngine(config=DecisionConfig())
        bullish_tech = TechnicalSignals(
            coingecko_id="bitcoin", symbol="BTC", current_price=95000.0,
            trend_direction="UPTREND", rsi=58.0, macd_signal="BULLISH_CROSS",
            technical_score=0.62, var_95_daily_pct=3.5,
        )

        # 1. Silne Potwierdzenie (pozytywna technika + pozytywny NLP + spokojny GPR)
        bullish_cog = CognitiveSignals(
            coingecko_id="bitcoin", symbol="BTC",
            raw_sentiment=0.45, gpr_adjusted_sentiment=0.45, news_count=6,
        )
        calm_macro = BehavioralMacroSnapshot(
            fear_greed_value=52.0, fear_greed_label="Neutral",
            gpr_value=102.0, gpr_ma_30=100.0, gpr_spike_ratio=1.02, gpr_is_elevated=False,
        )
        rec_buy = engine.evaluate_asset(bullish_tech, bullish_cog, calm_macro, scope="MARKET")
        self.assertIn(rec_buy.action, {"KUP", "SILNE KUP"})
        self.assertFalse(rec_buy.protective_override)
        self.assertEqual(rec_buy.rule_triggered, "STRONG_CONFIRMATION")

        # 2. Blokada Behawioralna / Ochronna (technika wzrostowa, ale szok geopolityczny/NLP!)
        shock_cog = CognitiveSignals(
            coingecko_id="bitcoin", symbol="BTC",
            raw_sentiment=-0.42, gpr_adjusted_sentiment=-0.65, gpr_multiplier=1.55,
            news_count=8, geopolitical_shock=True,
        )
        shock_macro = BehavioralMacroSnapshot(
            fear_greed_value=32.0, fear_greed_label="Fear",
            gpr_value=165.0, gpr_ma_30=100.0, gpr_spike_ratio=1.65, gpr_is_elevated=True,
        )
        rec_block = engine.evaluate_asset(bullish_tech, shock_cog, shock_macro, scope="PORTFOLIO")
        self.assertTrue(rec_block.protective_override)
        self.assertEqual(rec_block.rule_triggered, "PROTECTIVE_OVERRIDE")
        self.assertIn(rec_block.action, {"SPRZEDAJ", "WSTRZYMAJ SIĘ"})

    def test_metrics_event_study_and_backtesting(self) -> None:
        # Weryfikacja Sharpe & Sortino (w tym przypadek brzegowy 100% gotówki -> 0.0 zamiast -19.1)
        rets = pd.Series([0.01, 0.02, -0.005, 0.015, 0.008, -0.002, 0.012, 0.018, -0.004, 0.01])
        sharpe = calculate_sharpe_ratio(rets, risk_free_annual=0.04)
        sortino = calculate_sortino_ratio(rets, mar_annual=0.04)
        self.assertGreater(sharpe, 0.0)
        self.assertGreater(sortino, sharpe)
        self.assertEqual(calculate_sortino_ratio(pd.Series([0.0] * 30), mar_annual=0.04), 0.0)

        # Backtesting 3 strategii i Event Study
        btc_df = _generate_synthetic_history("bitcoin", days=90)
        ev_date = btc_df["timestamp"].iloc[-12].isoformat()
        sample_news = [
            NewsItem(
                title="Additional tariffs spark sharp crypto sell-off",
                url="https://example.com/tariffs",
                source="X/@DeItaone",
                source_type="X_SOCIAL",
                published_at=ev_date,
                asset_tags=["bitcoin", "GEOPOLITICS"],
                sentiment_score=-0.75,
                sentiment_label="NEGATIVE",
                gpr_adjusted_score=-0.90,
                is_geopolitical=True,
            )
        ]

        ev_analyzer = EventStudyAnalyzer()
        markers = ev_analyzer.build_event_markers(btc_df, sample_news, asset_id="bitcoin")
        self.assertEqual(len(markers), 1)
        self.assertTrue(markers[0].is_geopolitical)

        sim = BacktestSimulator()
        bt = sim.run_comparison(
            asset_id="bitcoin",
            symbol="BTC",
            price_df=btc_df,
            news_items=sample_news,
            initial_capital=10_000.0,
            fee_bps=10.0,
            slippage_bps=5.0,
        )
        self.assertEqual(len(bt.reports), 3)
        self.assertFalse(bt.equity_df.empty)
        self.assertGreater(len(bt.oos_reports), 0)

    def test_full_brain_agent_cycle_and_hitl_persistence(self) -> None:
        brain = BrainAgent(db=self.db, nlp_mode="lexicon", offline_mode=True)
        res = brain.run_full_cycle(use_demo_wallet=True, historical_days=75)

        self.assertGreater(len(res.holdings), 0)
        self.assertGreater(res.portfolio_risk.total_value_usd, 0.0)
        self.assertGreater(len(res.recommendations), 5)
        self.assertGreater(res.news_count, 0)

        # Weryfikacja decyzji Human-in-the-Loop w SQLite
        first_rec = res.recommendations[0]
        self.assertIsNotNone(first_rec.rec_id)
        self.db.update_hitl_decision(first_rec.rec_id, "ACCEPTED", "Zatwierdzone przez inwestora w teście.")
        hist = self.db.get_recommendation_history(limit=50)
        updated = [r for r in hist if r.rec_id == first_rec.rec_id][0]
        self.assertEqual(updated.hitl_status, "ACCEPTED")
        self.assertIn("Zatwierdzone", updated.hitl_note)

        # Weryfikacja generowania i archiwizacji raportu
        rep = brain.notifier.generate_and_dispatch_report(
            portfolio_risk=res.portfolio_risk,
            macro=res.macro_snapshot,
            recommendations=res.recommendations,
            alerts=res.new_alerts,
            report_type="MANUAL",
            send_external=False,
        )
        self.assertGreater(rep["report_id"], 0)
        self.assertIn("Raport Doradcy AI", rep["subject"])

    def test_extended_ohlc_indicators_capm_pnl_and_disposition(self) -> None:
        engine = AnalyticalEngine()
        btc_df = _generate_synthetic_history("bitcoin", days=120)
        eth_df = _generate_synthetic_history("ethereum", days=120)
        # Dodaj realistyczne pasma OHLC
        for df in (btc_df, eth_df):
            df["open"] = df["price"].shift(1).fillna(df["price"])
            df["high"] = np.maximum(df["open"], df["price"]) * 1.02
            df["low"] = np.minimum(df["open"], df["price"]) * 0.98

        sig = engine.analyze_asset("bitcoin", "BTC", btc_df)
        self.assertIsNotNone(sig.atr_14)
        self.assertGreater(sig.atr_14, 0.0)
        self.assertIsNotNone(sig.adx_14)
        self.assertGreaterEqual(sig.adx_14, 0.0)
        self.assertLessEqual(sig.adx_14, 100.0)
        self.assertIsNotNone(sig.williams_r)
        self.assertGreaterEqual(sig.williams_r, -100.0)
        self.assertLessEqual(sig.williams_r, 0.0)
        self.assertIsNotNone(sig.stoch_k)
        self.assertIsNotNone(sig.stoch_d)

        # CAPM + niezrealizowany PnL + ostrzeżenie efektu dyspozycji (ETH -25%, BTC +30%)
        holdings = [
            AssetHolding(symbol="BTC", coingecko_id="bitcoin", balance=0.2, price_usd=91000.0, value_usd=18200.0),
            AssetHolding(symbol="ETH", coingecko_id="ethereum", balance=3.0, price_usd=2250.0, value_usd=6750.0),
            AssetHolding(symbol="USDT", coingecko_id="tether", balance=3000.0, is_stablecoin=True, price_usd=1.0, value_usd=3000.0),
        ]
        risk, _ = engine.analyze_portfolio_risk(
            holdings=holdings,
            price_histories={"bitcoin": btc_df, "ethereum": eth_df},
            cost_basis_map={"bitcoin": 70000.0, "ethereum": 3000.0},
        )
        self.assertGreater(risk.beta_vs_btc, 0.0)
        self.assertIsNotNone(risk.total_unrealized_pnl_usd)
        self.assertIsNotNone(risk.total_unrealized_pnl_pct)
        self.assertIn("efekt", risk.disposition_effect_warning.lower())

    def test_hitl_decision_continuity_on_refresh(self) -> None:
        r1 = Recommendation(
            coingecko_id="bitcoin", symbol="BTC", scope="PORTFOLIO",
            action="TRZYMAJ", confidence=0.72, combined_score=0.05,
            technical_score=0.10, sentiment_score=0.0, fear_greed_value=50.0,
            gpr_value=100.0, gpr_spike_ratio=1.0, current_price=90000.0,
            protective_override=False, rule_triggered="NEUTRAL", rationale="Test 1",
        )
        self.db.save_recommendations([r1])
        self.db.update_hitl_decision(r1.rec_id, "ACCEPTED", "Zachować decyzję przy odświeżeniu")

        # 1. Ten sam sygnał (TRZYMAJ, bez override) -> decyzja ACCEPTED i notatka zostają zachowane
        r2 = Recommendation(
            coingecko_id="bitcoin", symbol="BTC", scope="PORTFOLIO",
            action="TRZYMAJ", confidence=0.75, combined_score=0.08,
            technical_score=0.12, sentiment_score=0.02, fear_greed_value=52.0,
            gpr_value=101.0, gpr_spike_ratio=1.01, current_price=90500.0,
            protective_override=False, rule_triggered="NEUTRAL", rationale="Test 2",
        )
        self.db.save_recommendations([r2])
        self.assertEqual(r2.hitl_status, "ACCEPTED")
        self.assertIn("Zachować", r2.hitl_note)

        # 2. Zmiana sygnału na SPRZEDAJ -> reset do PENDING
        r3 = Recommendation(
            coingecko_id="bitcoin", symbol="BTC", scope="PORTFOLIO",
            action="SPRZEDAJ", confidence=0.80, combined_score=-0.55,
            technical_score=-0.50, sentiment_score=-0.60, fear_greed_value=28.0,
            gpr_value=160.0, gpr_spike_ratio=1.6, current_price=85000.0,
            protective_override=True, rule_triggered="PROTECTIVE_OVERRIDE", rationale="Test 3",
        )
        self.db.save_recommendations([r3])
        self.assertEqual(r3.hitl_status, "PENDING")

    def test_portfolio_backtest_walk_forward_nlp_lab_gpr_and_qa(self) -> None:
        # 1. Multi-Asset Portfolio Backtesting + CAPM + 3-fold Walk-Forward
        histories = {
            "bitcoin": _generate_synthetic_history("bitcoin", days=150),
            "ethereum": _generate_synthetic_history("ethereum", days=150),
            "solana": _generate_synthetic_history("solana", days=150),
            "pax-gold": _generate_synthetic_history("pax-gold", days=150),
        }
        psim = PortfolioBacktestSimulator()
        pres = psim.run_portfolio_backtest(
            price_histories=histories,
            target_weights={"bitcoin": 0.45, "ethereum": 0.35, "solana": 0.20},
            safe_haven_id="pax-gold",
            initial_capital=10_000.0,
        )
        self.assertEqual(len(pres.reports), 3)
        self.assertFalse(pres.equity_df.empty)
        self.assertEqual(len(pres.walk_forward_folds), 3)
        self.assertGreaterEqual(len(pres.capm_metrics), 5)

        # 2. NLP Comparison Lab (Leksykon offline)
        sample_news = [
            NewsItem(title="Bitcoin ETF approval fuels institutional rally", url="https://a.test/1", source="Test"),
            NewsItem(title="Trade war tariffs and sanctions trigger severe crypto crash", url="https://a.test/2", source="Test"),
            NewsItem(title="Ethereum network processes daily transactions steadily", url="https://a.test/3", source="Test"),
        ]
        bench = run_nlp_comparison(sample_news, sample_size=3, include_finbert=False, include_gemini=False)
        self.assertEqual(len(bench.headlines_df), 3)
        self.assertEqual(len(bench.summary_df), 1)
        self.assertIn("Leksykon", bench.engines_active)

        # 3. Oficjalny GPR ingest z CSV
        dates = pd.date_range("2026-01-01", periods=35, freq="D")
        csv_bytes = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "GPRD": np.linspace(95.0, 145.0, 35)}).to_csv(index=False).encode("utf-8")
        gpr_prov = GeopoliticalRiskProvider(offline_mode=True)
        gpr_prov.local_csv_path = os.path.join(self.tmpdir.name, "gpr_daily.csv")
        ok, msg, parsed_gpr = gpr_prov.ingest_gpr_bytes(csv_bytes, "gpr_test.csv", db=self.db)
        self.assertTrue(ok, msg)
        self.assertIsNotNone(parsed_gpr)
        self.assertEqual(len(parsed_gpr), 35)

        # 4. Portfolio Q&A Assistant fallback offline (bez klucza API)
        qa = PortfolioQAAssistant(api_key="")
        ans, src = qa.answer_question(
            "Jaki mam VaR?",
            {"portfolio_risk": {"total_value_usd": 25000, "var_95_daily_pct": 4.2}, "macro": {"gpr_value": 105}},
        )
        self.assertIn("25,000", ans)
        self.assertIn("Lokalny", src)

    def test_custom_watchlist_paper_trading_and_capm_identity(self) -> None:
        # 1. Dynamiczna lista śledzonych aktywów (dodawanie / usuwanie / katalog)
        self.db.register_custom_asset("sui", "SUI", "Sui", activate=True)
        wl = self.db.get_active_watchlist()
        cat = self.db.get_asset_catalog()
        self.assertIn("sui", wl)
        self.assertIn("sui", cat)
        self.assertFalse(cat["sui"]["is_suggested"])
        self.assertTrue(cat["bitcoin"]["is_suggested"])

        self.db.remove_custom_asset("sui")
        self.assertNotIn("sui", self.db.get_active_watchlist())

        # 2. Weryfikacja tożsamości matematycznej CAPM: 100% BTC Buy&Hold -> Beta == 1.000, Alfa == 0.00%
        btc_df = _generate_synthetic_history("bitcoin", days=120)
        eth_df = _generate_synthetic_history("ethereum", days=120)
        psim = PortfolioBacktestSimulator()
        pres = psim.run_portfolio_backtest(
            price_histories={"bitcoin": btc_df, "ethereum": eth_df},
            target_weights={"bitcoin": 1.0, "ethereum": 1e-9},
            initial_capital=10_000.0,
        )
        bh_capm = pres.capm_metrics["Portfel Buy & Hold"]
        self.assertAlmostEqual(bh_capm["beta"], 1.0, places=2)
        self.assertAlmostEqual(bh_capm["alpha_pct"], 0.0, places=1)

        # 3. Symulator zakupów testowych (Paper Trading): zapis w SQLite + porównanie Z AI vs Bez AI
        entry_date = btc_df["timestamp"].iloc[-35].strftime("%Y-%m-%d")
        entry_p, _ = lookup_price_on_date(btc_df, entry_date)
        pid = self.db.add_paper_position(
            coingecko_id="bitcoin", symbol="BTC", name="Bitcoin",
            amount_usd=2000.0, quantity=2000.0 / entry_p,
            entry_price=entry_p, entry_date=entry_date, notes="Test zakupu",
        )
        self.assertGreater(pid, 0)
        ev = evaluate_paper_portfolio(
            paper_positions=self.db.get_paper_positions(),
            price_histories={"bitcoin": btc_df},
            market_snapshots={},
            latest_recs={},
        )
        self.assertEqual(len(ev.positions), 1)
        self.assertAlmostEqual(ev.total_invested_usd, 2000.0, places=1)
        self.assertGreater(ev.positions[0].days_held, 20)
        self.assertFalse(ev.equity_df.empty)
        self.db.delete_paper_position(pid)
        self.assertEqual(len(self.db.get_paper_positions()), 0)

    def test_calmar_and_information_ratio_math(self) -> None:
        # Calmar = CAGR / |MaxDD|
        self.assertAlmostEqual(calculate_calmar_ratio(30.0, -15.0), 2.0, places=3)
        self.assertEqual(calculate_calmar_ratio(10.0, -0.1), 0.0)  # Brak istotnego obsunięcia

        # Information Ratio względem samego siebie = 0.0; strategia regularnie lepsza -> IR > 0
        bench = pd.Series([0.01, -0.02, 0.015, -0.005, 0.008, -0.01, 0.012, -0.004, 0.009, -0.006])
        self.assertEqual(calculate_information_ratio(bench, bench), 0.0)
        better = bench + pd.Series([0.003, 0.004, 0.002, 0.005, 0.003, 0.004, 0.002, 0.003, 0.004, 0.002])
        self.assertGreater(calculate_information_ratio(better, bench), 1.0)

    def test_expanded_portfolio_benchmarks_and_zero_lookahead(self) -> None:
        histories = {
            "bitcoin": _generate_synthetic_history("bitcoin", days=150),
            "ethereum": _generate_synthetic_history("ethereum", days=150),
            "solana": _generate_synthetic_history("solana", days=150),
            "pax-gold": _generate_synthetic_history("pax-gold", days=150),
        }
        psim = PortfolioBacktestSimulator()
        pres = psim.run_portfolio_backtest(
            price_histories=histories,
            target_weights={"bitcoin": 0.45, "ethereum": 0.35, "solana": 0.20},
            safe_haven_id="tether",
            initial_capital=10_000.0,
        )
        # 3 strategie portfelowe + 3 benchmarki zewnętrzne (BTC B&H, 60/40, PAXG)
        self.assertEqual(len(pres.reports), 3)
        self.assertEqual(len(pres.benchmark_reports), 3)
        self.assertIn("benchmark_btc", pres.equity_df.columns)
        self.assertIn("benchmark_60_40", pres.equity_df.columns)
        self.assertIn("benchmark_paxg", pres.equity_df.columns)
        self.assertEqual(pres.benchmark_reports[0].information_ratio, 0.0)  # BTC vs BTC

        # Ścisły test braku obciążenia przyszłymi danymi (Zero Look-Ahead Bias):
        # Modyfikacja cen PO dniu 90 nie może zmienić ŻADNEJ pozycji Agenta w dniach 0..90!
        btc_orig = histories["bitcoin"].copy()
        btc_mut = histories["bitcoin"].copy()
        btc_mut.loc[btc_mut.index > 90, "price"] *= 0.35
        sim = BacktestSimulator()
        bt1 = sim.run_comparison("bitcoin", "BTC", btc_orig, initial_capital=10_000.0)
        bt2 = sim.run_comparison("bitcoin", "BTC", btc_mut, initial_capital=10_000.0)
        pd.testing.assert_series_equal(
            bt1.equity_df["ai_position"].iloc[:90].reset_index(drop=True),
            bt2.equity_df["ai_position"].iloc[:90].reset_index(drop=True),
        )

    def test_black_swan_crash_stress_protection(self) -> None:
        st_res = run_black_swan_stress_test(initial_capital=10_000.0, crash_pct=-40.0)
        self.assertTrue(st_res.override_triggered)
        self.assertGreater(st_res.saved_capital_usd, 1500.0)
        self.assertGreater(st_res.dd_reduction_pp, 15.0)
        self.assertLessEqual(st_res.ai_reaction_days, 2)

    def test_api_outage_resilience_and_multi_chain_validation(self) -> None:
        # 1. Sprawdzenie bezpieczeństwa Multi-chain Web3 (read-only + fallback demo przy nieprawidłowym adresie/offline)
        wc = WalletConnector()
        for net in ("ethereum", "arbitrum", "polygon"):
            holdings = wc.fetch_wallet_holdings("0xINVALID", use_demo_fallback=True, network=net)
            self.assertGreater(len(holdings), 0)
            self.assertTrue(all("symbol" in h and "balance" in h for h in holdings))

        # 2. Odporność pełnego cyklu na całkowity brak sieci (offline_mode=True)
        brain = BrainAgent(db=self.db, nlp_mode="lexicon", use_llm_rationale=True, offline_mode=True)
        res = brain.run_full_cycle(use_demo_wallet=True, historical_days=60, network="arbitrum")
        self.assertGreater(res.portfolio_risk.total_value_usd, 0.0)
        self.assertIn("offline", res.rationale_warning.lower())


if __name__ == "__main__":
    unittest.main()
