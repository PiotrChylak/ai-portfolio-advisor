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
        import modules.cognitive as cog_mod

        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_agent.db")
        self.db = DatabaseManager(db_path=self.db_path)
        self._orig_gemini_store = cog_mod._GEMINI_STORE
        cog_mod._GEMINI_STORE = cog_mod._GeminiCacheAndBudget(db_path=self.db_path)

    def tearDown(self) -> None:
        import modules.cognitive as cog_mod

        cog_mod._GEMINI_STORE = self._orig_gemini_store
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

    def test_event_study_last_days_major_moves_and_cap_per_day(self) -> None:
        btc_df = _generate_synthetic_history("bitcoin", days=60).copy()
        # Wstrzyknij wyraźny jednodniowy skok i spadek w środku szeregu
        btc_df.loc[20, "price"] = float(btc_df.loc[19, "price"]) * 1.09
        btc_df.loc[35, "price"] = float(btc_df.loc[34, "price"]) * 0.90

        # Wiele wiadomości jednego dnia (sprawdzamy brak nakładania > max_per_day) + 1 news z ostatniego dnia
        d_mid = btc_df.loc[35, "timestamp"].isoformat()
        d_last = btc_df.loc[len(btc_df) - 1, "timestamp"].isoformat()
        sample_news = [
            NewsItem(
                title=f"Breaking shock headline #{i} for Bitcoin",
                url=f"https://example.com/{i}",
                source=f"Portal{i}",
                source_type="NEWS",
                published_at=d_mid,
                asset_tags=["bitcoin"],
                sentiment_score=-0.7,
                sentiment_label="NEGATIVE",
                gpr_adjusted_score=-0.8,
                is_geopolitical=True,
            )
            for i in range(6)
        ] + [
            NewsItem(
                title="Latest Bitcoin session commentary",
                url="https://example.com/latest",
                source="CoinDesk",
                source_type="NEWS",
                published_at=d_last,
                asset_tags=["bitcoin"],
                sentiment_score=0.05,
                sentiment_label="NEUTRAL",
                gpr_adjusted_score=0.05,
            )
        ]

        ev = EventStudyAnalyzer()
        markers = ev.build_event_markers(
            btc_df,
            sample_news,
            asset_id="bitcoin",
            max_markers=18,
            always_include_last_days=3,
            include_major_moves=True,
            max_per_day=2,
        )
        marker_dates = [m.timestamp.strftime("%Y-%m-%d") for m in markers]
        last3 = [btc_df.loc[i, "timestamp"].strftime("%Y-%m-%d") for i in range(len(btc_df) - 3, len(btc_df))]
        for d in last3:
            self.assertIn(d, marker_dates)
        # Duży wzrost (dzień 20) i duży spadek (dzień 35) również muszą być zaznaczone
        self.assertIn(btc_df.loc[20, "timestamp"].strftime("%Y-%m-%d"), marker_dates)
        self.assertIn(btc_df.loc[35, "timestamp"].strftime("%Y-%m-%d"), marker_dates)
        # Maksymalnie 2 znaczniki na jedną świecę (zero sklejania 6 kropek w 1 punkcie)
        from collections import Counter
        self.assertLessEqual(max(Counter(marker_dates).values()), 2)

    def test_portfolio_agnostic_opportunity_scanner_math_and_separation(self) -> None:
        from modules.opportunity_scanner import evaluate_opportunity, scan_market_opportunities

        # 1. Aktywo silnie wyprzedane z oznaką stabilizacji (powinno dostać MEAN_REVERSION + wysoki wynik),
        #    mimo że w portfelu ma obronną rekomendację SPRZEDAJ
        df = _generate_synthetic_history("ethereum", days=80).copy()
        # Wyraźna przecena przez kilka tygodni, a potem pierwsze odbicie
        df.loc[df.index[-18:-2], "price"] *= 0.68
        df.loc[df.index[-2], "price"] = float(df.loc[df.index[-3], "price"]) * 0.99
        df.loc[df.index[-1], "price"] = float(df.loc[df.index[-2], "price"]) * 1.028
        df["high"] = df[["open", "price", "high"]].max(axis=1)
        df["low"] = df[["open", "price", "low"]].min(axis=1)

        macro = BehavioralMacroSnapshot(fear_greed_value=22.0, gpr_value=102.0, gpr_ma_30=100.0)
        dummy_rec = Recommendation(
            coingecko_id="ethereum",
            symbol="ETH",
            scope="PORTFOLIO",
            action="SPRZEDAJ",
            confidence=0.72,
            combined_score=-0.30,
            technical_score=-0.45,
            sentiment_score=-0.10,
            fear_greed_value=22.0,
            gpr_value=102.0,
            gpr_spike_ratio=1.02,
            current_price=float(df["price"].iloc[-1]),
        )
        opp = evaluate_opportunity(
            symbol="ETH",
            price_df=df,
            price_usd=float(df["price"].iloc[-1]),
            change_24h_pct=2.8,
            volume_24h_usd=800_000_000.0,
            news_items=[],
            macro=macro,
            portfolio_ids={"ethereum"},
            watchlist_ids={"ethereum"},
            rec_by_id={"ethereum": dummy_rec},
        )
        self.assertIsNotNone(opp)
        assert opp is not None
        self.assertLess(opp.z_score_60, -1.0)
        self.assertGreaterEqual(opp.opportunity_score, 58.0)
        self.assertIn(opp.setup_kind, {"MEAN_REVERSION", "FALLING_KNIFE"})
        self.assertEqual(opp.portfolio_action, "SPRZEDAJ")
        self.assertIn("SPRZEDAJ", opp.portfolio_contrast)

        # 2. Tryb offline skanera działa bez błędów na bazie SQLite
        self.db.save_price_history("ethereum", df, source="binance_ohlc")
        opps, src = scan_market_opportunities(self.db, macro=macro, offline_mode=True)
        self.assertGreaterEqual(len(opps), 1)
        self.assertIn("SQLite", src)

    def test_multichain_wallet_auto_detection_and_aggregation(self) -> None:
        from wallet.connector import detect_wallet_chain, parse_wallet_input_lines

        # 1. Kryptograficzna auto-detekcja sieci dla najpopularniejszych blockchainów
        self.assertEqual(detect_wallet_chain("0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045")["chain"], "evm_auto")
        self.assertEqual(detect_wallet_chain("bc1qgdjqv0av3q56jvd82tkdjpy7gdp9ut8tlqmgrpmv24sq90ecnvqqjwvw97")["chain"], "bitcoin")
        self.assertEqual(detect_wallet_chain("1A1zP1eP5QGefi2DMPTfTL5SLmv7DivfNa")["chain"], "bitcoin")
        self.assertEqual(detect_wallet_chain("34xp4vRoCGJym3xR7yCVPFHoCNxv4Twseo")["chain"], "bitcoin")
        self.assertEqual(detect_wallet_chain("So11111111111111111111111111111111111111112")["chain"], "solana")
        self.assertEqual(detect_wallet_chain("TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t")["chain"], "tron")
        self.assertEqual(detect_wallet_chain("ltc1q3240f3g70n0045k960l7n8z62r7u3a4p7y4088")["chain"], "litecoin")
        self.assertEqual(detect_wallet_chain("rEb8TK3gBgk5auZkwc6sHnwrGVJH8DuaLh")["chain"], "xrp")
        self.assertFalse(detect_wallet_chain("not_a_real_wallet")["valid"])

        # 2. Parsowanie wieloliniowej listy adresów z deduplikacją
        raw = (
            "0xd8dA6BF26964aF9D7eEd9e03E53415D37aA96045\n"
            "bc1qgdjqv0av3q56jvd82tkdjpy7gdp9ut8tlqmgrpmv24sq90ecnvqqjwvw97, "
            "0xd8da6bf26964af9d7eed9e03e53415d37aa96045\n"
            "So11111111111111111111111111111111111111112"
        )
        parsed = parse_wallet_input_lines(raw)
        self.assertEqual(len(parsed), 3)

        # 3. Agregacja wspólnych aktywów z wielu portfeli i sieci (np. ETH z Ethereum + Arbitrum, USDT z ETH + Tron)
        agg = WalletConnector._aggregate_holdings([
            {"symbol": "ETH", "balance": 1.25, "coingecko_id": "ethereum", "is_stablecoin": False},
            {"symbol": "ETH", "balance": 0.75, "coingecko_id": "ethereum", "is_stablecoin": False},
            {"symbol": "USDT", "balance": 1000.0, "coingecko_id": "tether", "is_stablecoin": True},
            {"symbol": "USDT", "balance": 500.5, "coingecko_id": "tether", "is_stablecoin": True},
            {"symbol": "BTC", "balance": 0.25, "coingecko_id": "bitcoin", "is_stablecoin": False},
        ])
        by_id = {x["coingecko_id"]: x["balance"] for x in agg}
        self.assertAlmostEqual(by_id["ethereum"], 2.0, places=6)
        self.assertAlmostEqual(by_id["tether"], 1500.5, places=4)
        self.assertAlmostEqual(by_id["bitcoin"], 0.25, places=6)

    def test_paper_trading_reinvestment_dca_tranches_and_weighted_avg(self) -> None:
        # Scenariusz V-shaped: pełna rozgrzewka SMA50 (55D) -> spadek (25D) -> silne odbicie (55D)
        dates = pd.date_range("2026-04-01", periods=135, freq="D", tz="UTC")
        prices = (
            [100.0 + i * 0.35 for i in range(55)]           # 0..54: trend wzrostowy do ~118.9
            + [118.9 * (0.968 ** k) for k in range(1, 26)]  # 55..79: wyraźny krach do ~52.7
            + [52.7 * (1.028 ** k) for k in range(1, 56)]   # 80..134: silne odbicie powyżej bariery (~240)
        )
        df = pd.DataFrame({
            "timestamp": dates,
            "open": prices,
            "high": [p * 1.015 for p in prices],
            "low": [p * 0.985 for p in prices],
            "price": prices,
            "volume": [10_000_000.0] * len(prices),
        })
        paxg_df = pd.DataFrame({
            "timestamp": dates,
            "price": [2500.0 + i * 3.0 for i in range(135)],
        })
        entry_date = dates[55].strftime("%Y-%m-%d")
        entry_p = float(prices[55])
        second_date = dates[78].strftime("%Y-%m-%d")
        second_p = float(prices[78])

        positions = [
            {
                "id": 1,
                "coingecko_id": "ethereum",
                "symbol": "ETH",
                "name": "Ethereum",
                "amount_usd": 1000.0,
                "quantity": 1000.0 / entry_p,
                "entry_price": entry_p,
                "entry_date": entry_date,
                "notes": "Transza 1",
            },
            {
                "id": 2,
                "coingecko_id": "ethereum",
                "symbol": "ETH",
                "name": "Ethereum",
                "amount_usd": 1000.0,
                "quantity": 1000.0 / second_p,
                "entry_price": second_p,
                "entry_date": second_date,
                "notes": "Transza 2",
            },
        ]

        ev_reinv = evaluate_paper_portfolio(
            paper_positions=positions,
            price_histories={"ethereum": df},
            market_snapshots={},
            latest_recs={},
            reinvestment_mode="reinvest_full",
        )
        ev_protect = evaluate_paper_portfolio(
            paper_positions=positions,
            price_histories={"ethereum": df},
            market_snapshots={},
            latest_recs={},
            reinvestment_mode="protect_only",
        )
        ev_dca = evaluate_paper_portfolio(
            paper_positions=positions,
            price_histories={"ethereum": df},
            market_snapshots={},
            latest_recs={},
            reinvestment_mode="reinvest_dca",
            park_in_safe_haven=True,
            safe_haven_df=paxg_df,
        )

        # 1. W trybie reinwestycji po sprzedaży na spadku Agent wraca przy sygnale KUP i przebija barierę wyjścia!
        self.assertGreater(ev_reinv.total_protections, 0)
        self.assertGreater(ev_reinv.total_reentries, 0)
        self.assertGreater(ev_reinv.total_ai_value_usd, ev_protect.total_ai_value_usd)
        self.assertGreater(ev_reinv.total_ai_value_usd, 2000.0)

        # 2. Tryb kontrolowanych transz DCA + PAXG także działa bez przekraczania 100% ekspozycji
        self.assertTrue(ev_dca.park_in_safe_haven)
        self.assertGreater(ev_dca.total_ai_value_usd, ev_protect.total_ai_value_usd)
        self.assertLessEqual(max(p.ai_exposure_pct for p in ev_dca.positions), 100.0)

        # 3. Poprawna średnia ważona ceny zakupu (DCA) dla 2 transz po $1000
        self.assertEqual(len(ev_reinv.asset_dca_summary), 1)
        dca_row = ev_reinv.asset_dca_summary[0]
        self.assertEqual(dca_row["tranches"], 2)
        expected_wavg = 2000.0 / ((1000.0 / entry_p) + (1000.0 / second_p))
        self.assertAlmostEqual(dca_row["weighted_avg_price"], expected_wavg, places=3)

    def test_bitcoin_hd_xpub_zpub_derivation_and_private_key_block(self) -> None:
        from wallet.btc_hd import derive_btc_addresses, is_private_extended_key, parse_extended_pubkey
        from wallet.connector import detect_wallet_chain

        # 1. Oficjalny wektor testowy BIP-84 (m/84'/0'/0')
        bip84_zpub = (
            "zpub6rFR7y4Q2AijBEqTUquhVz398htDFrtymD9xYYfG1m4wAcvPhXNfE3EfH1r1ADqtfSdVCToUG868RvUUkgDKf31mGDtKsAYz2oz2AGutZYs"
        )
        parsed = parse_extended_pubkey(bip84_zpub)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed["kind"], "zpub")
        recv = derive_btc_addresses(bip84_zpub, change=0, start_index=0, count=2)
        chg = derive_btc_addresses(bip84_zpub, change=1, start_index=0, count=1)
        self.assertEqual(recv[0], "bc1qcr8te4kr609gcawutmrza0j4xv80jy8z306fyu")
        self.assertEqual(recv[1], "bc1qnjg0jd8228aq7egyzacy8cys3knf9xvrerkf9g")
        self.assertEqual(chg[0], "bc1q8c6fshw2dlwun7ekn9qwf37cu2rn755upcp6el")

        # 2. Alternatywne typy skryptów (Ledger xpub -> Native SegWit / Nested SegWit / Legacy)
        self.assertTrue(derive_btc_addresses(bip84_zpub, change=0, start_index=0, count=1, addr_type_override="xpub")[0].startswith("1"))
        self.assertTrue(derive_btc_addresses(bip84_zpub, change=0, start_index=0, count=1, addr_type_override="ypub")[0].startswith("3"))

        # 3. Auto-detekcja w konektorze portfela
        det = detect_wallet_chain(bip84_zpub)
        self.assertTrue(det["valid"])
        self.assertEqual(det["chain"], "bitcoin_hd")
        self.assertEqual(det["badge"], "BTC ZPUB")

        # 4. Rygorystyczna blokada kluczy prywatnych (xprv/yprv/zprv)
        fake_zprv = "zprv" + bip84_zpub[4:]
        self.assertTrue(is_private_extended_key(fake_zprv))
        det_priv = detect_wallet_chain(fake_zprv)
        self.assertFalse(det_priv["valid"])
        self.assertEqual(det_priv["badge"], "STOP")

    def test_reddit_oauth2_and_http_403_handling(self) -> None:
        from unittest.mock import MagicMock, patch
        from agents.scraper import RedditSocialProvider

        # 1. Oficjalny przepływ OAuth2 (client_credentials -> oauth.reddit.com)
        mock_token_resp = MagicMock(status_code=200)
        mock_token_resp.json.return_value = {"access_token": "tok_test_123"}
        mock_feed_resp = MagicMock(status_code=200)
        mock_feed_resp.json.return_value = {
            "data": {
                "children": [
                    {
                        "data": {
                            "stickied": False,
                            "title": "Bitcoin spot ETF sees strong inflows",
                            "permalink": "/r/Bitcoin/comments/abc123/btc_etf/",
                            "selftext": "Institutional demand rising.",
                            "score": 420,
                            "num_comments": 55,
                            "created_utc": 1760000000.0,
                        }
                    }
                ]
            }
        }
        with patch("agents.scraper.requests.post", return_value=mock_token_resp) as m_post, \
             patch("agents.scraper.requests.get", return_value=mock_feed_resp) as m_get:
            prov = RedditSocialProvider(
                subreddits=["Bitcoin"],
                client_id="cid_demo",
                client_secret="csec_demo",
            )
            items = prov.fetch_items(limit=6)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].source, "Reddit/r/Bitcoin")
            self.assertEqual(items[0].source_type, "SOCIAL")
            self.assertIn("OAuth2 aktywny", prov.last_status)
            m_post.assert_called_once()
            self.assertIn("oauth.reddit.com", m_get.call_args[0][0])

        # 2. Brak kluczy OAuth2 + blokada HTTP 403 -> wczesne przerwanie po 1 subreddicie i czytelny status
        mock_403 = MagicMock(status_code=403)
        with patch("agents.scraper.requests.get", return_value=mock_403) as m_get403:
            prov_anon = RedditSocialProvider(
                subreddits=["CryptoCurrency", "Bitcoin", "ethereum"],
                client_id="",
                client_secret="",
            )
            items_anon = prov_anon.fetch_items(limit=10)
            self.assertEqual(items_anon, [])
            self.assertEqual(m_get403.call_count, 1)
            self.assertIn("HTTP 403", prov_anon.last_status)

    def test_digest_report_includes_top_5_opportunities_with_explanations(self) -> None:
        from core.models import PortfolioRiskSummary
        from modules.notifier import NotificationManager
        from modules.opportunity_scanner import MarketOpportunity

        sample_opps = [
            MarketOpportunity(
                symbol="HOT", coingecko_id="hot", name="OverboughtCoin", sector="Meme",
                price_usd=2.5, change_24h_pct=19.0, volume_24h_usd=90_000_000,
                opportunity_score=45.0, value_score=10.0, momentum_score=80.0, nlp_score=0.2,
                verdict="PRZEGRZANE · CZEKAJ", short_badge="PRZEGRZANE", tone="warn",
                setup_kind="OVERBOUGHT", z_score_60=2.8, bb_pct_b=0.98, rsi_14=81.0,
                williams_r=-5.0, adx_14=32.0, atr_pct=6.1, var_95_pct=8.2,
                drawdown_90d_pct=-1.0, upside_to_sma50_pct=-22.0, vol_ratio_20d=2.1,
                is_falling_knife=False, is_stabilizing=False, direct_news_count=0,
            ),
        ]
        for i, (sym, kind, verdict, tone, score) in enumerate([
            ("ETH", "MEAN_REVERSION", "SILNA OKAZJA · WYPRZEDANIE", "good", 82.0),
            ("SOL", "BREAKOUT", "SILNA OKAZJA · WYBICIE", "good", 79.0),
            ("LINK", "MEAN_REVERSION", "OKAZJA · WYPRZEDANIE", "gold", 71.0),
            ("AAVE", "FALLING_KNIFE", "OBSERWUJ · SPADAJĄCY NÓŻ", "warn", 66.0),
            ("SUI", "BREAKOUT", "OKAZJA · WYBICIE", "good", 64.0),
            ("DOT", "NEUTRAL", "KANDYDAT · OBSERWUJ", "neutral", 55.0),
        ]):
            sample_opps.append(
                MarketOpportunity(
                    symbol=sym, coingecko_id=sym.lower(), name=sym, sector="Layer 1",
                    price_usd=100.0 + i * 10, change_24h_pct=2.5 - i, volume_24h_usd=500_000_000,
                    opportunity_score=score, value_score=score, momentum_score=score, nlp_score=0.12,
                    verdict=verdict, short_badge=verdict, tone=tone,
                    setup_kind=kind, z_score_60=-1.85, bb_pct_b=0.12, rsi_14=31.0,
                    williams_r=-84.0, adx_14=24.0, atr_pct=3.5, var_95_pct=4.8,
                    drawdown_90d_pct=-28.5, upside_to_sma50_pct=16.2, vol_ratio_20d=1.65,
                    is_falling_knife=(kind == "FALLING_KNIFE"), is_stabilizing=(kind != "FALLING_KNIFE"),
                    direct_news_count=1 if sym == "ETH" else 0,
                    top_headline="Ethereum institutional staking rises" if sym == "ETH" else "",
                    top_headline_source="CoinDesk" if sym == "ETH" else "",
                    in_portfolio=(sym == "ETH"), portfolio_action="SPRZEDAJ" if sym == "ETH" else "",
                )
            )

        notifier = NotificationManager(db=self.db, channels=[])
        risk = PortfolioRiskSummary(total_value_usd=10000.0, liquid_capital_usd=2000.0, liquid_share_pct=20.0)
        macro = BehavioralMacroSnapshot(fear_greed_value=24.0, fear_greed_label="Extreme Fear", gpr_value=104.0, gpr_ma_30=100.0, gpr_spike_ratio=1.04)
        _, html_body, text_body = notifier.build_digest_report(
            portfolio_risk=risk,
            macro=macro,
            recommendations=[],
            alerts=[],
            opportunities=sample_opps,
            max_opportunities=5,
        )

        # Top 5 okazji jest obecnych, przegrzany HOT i 6-ty DOT są pominięte
        self.assertIn("Potencjalne okazje rynkowe (Top 5)", html_body)
        self.assertIn("POTENCJALNE OKAZJE RYNKOWE (TOP 5", text_body)
        for sym in ("ETH", "SOL", "LINK", "AAVE", "SUI"):
            self.assertIn(sym, html_body)
            self.assertIn(sym, text_body)
        self.assertNotIn("OverboughtCoin", html_body)
        self.assertNotIn("#6 DOT", text_body)
        self.assertIn("Dlaczego okazja:", html_body)
        self.assertIn("Separacja od portfela", html_body)
        self.assertIn("wyroczni", html_body)  # krótki opis projektu LINK
        self.assertIn("O projekcie:", text_body)
        self.assertNotIn("**", html_body)

        from modules.opportunity_scanner import get_asset_description

        self.assertIn("smart kontraktów", get_asset_description("ETH"))
        self.assertIn("NieznanyCoin", get_asset_description("XYZ999", "NieznanyCoin", "DeFi"))

    def test_finbert_gemini_hybrid_ensemble_and_fallbacks(self) -> None:
        from unittest.mock import MagicMock, patch
        from modules.cognitive import (
            CognitiveAnalyzer,
            FinBERTGeminiEnsembleAnalyzer,
            GeminiSentimentAnalyzer,
            _GEMINI_SENTIMENT_CACHE,
            build_sentiment_provider,
        )

        # 1. Fabryka rozpoznaje tryb finbert_gemini
        prov = build_sentiment_provider("finbert_gemini", offline_mode=True)
        self.assertIsInstance(prov, FinBERTGeminiEnsembleAnalyzer)

        # 2. Poprawne ważenie 55% FinBERT + 45% Gemini + batching + cache w GeminiSentimentAnalyzer
        _GEMINI_SENTIMENT_CACHE.clear()
        fake_fb = MagicMock()
        fake_fb._ensure_loaded.return_value = True
        fake_fb.score_text.side_effect = lambda t: (0.80, "POSITIVE") if "rally" in t else (-0.60, "NEGATIVE")

        gem = GeminiSentimentAnalyzer(api_key="test_key_demo", offline_mode=False)
        mock_json = '[{"id": 0, "score": 0.20, "label": "POSITIVE"}, {"id": 1, "score": -0.80, "label": "NEGATIVE"}]'
        with patch("modules.cognitive.call_gemini_generate_content", return_value=(mock_json, "gemini-2.5-flash", "")) as m_gem:
            ens = FinBERTGeminiEnsembleAnalyzer(
                weight_finbert=0.55,
                weight_gemini=0.45,
                finbert_provider=fake_fb,
                gemini_provider=gem,
            )
            cog = CognitiveAnalyzer(sentiment_provider=ens)
            macro = BehavioralMacroSnapshot(gpr_value=100.0, gpr_ma_30=100.0, gpr_spike_ratio=1.0)
            items = [
                NewsItem(title="Bitcoin rally breaks resistance", url="https://a", source="Test", source_type="NEWS"),
                NewsItem(title="Crypto exchange hack panic", url="https://b", source="Test", source_type="NEWS"),
            ]
            scored = cog.score_news_batch(items, macro)
            self.assertEqual(m_gem.call_count, 1)  # jedna paczka zamiast 2 osobnych zapytań!
            self.assertAlmostEqual(scored[0].sentiment_score, round(0.55 * 0.80 + 0.45 * 0.20, 4), places=4)
            self.assertEqual(scored[0].sentiment_label, "POSITIVE")
            self.assertAlmostEqual(scored[1].sentiment_score, round(0.55 * -0.60 + 0.45 * -0.80, 4), places=4)
            self.assertEqual(scored[1].sentiment_label, "NEGATIVE")
            self.assertEqual(scored[0].nlp_engine, "finbert+gemini (55/45)")

            # Powtórne wywołanie na tych samych nagłówkach korzysta w 100% z cache (0 nowych wywołań API)
            cog.score_news_batch(items, macro)
            self.assertEqual(m_gem.call_count, 1)

        # 3. Bezpieczna degradacja do samego FinBERTa w trybie offline / bez klucza Gemini
        gem_offline = GeminiSentimentAnalyzer(api_key="", offline_mode=True)
        ens_fb_only = FinBERTGeminiEnsembleAnalyzer(finbert_provider=fake_fb, gemini_provider=gem_offline)
        res_fb = ens_fb_only.score_batch(["Bitcoin rally continues"])
        self.assertAlmostEqual(res_fb[0][0], 0.80, places=4)
        self.assertEqual(ens_fb_only.engine_name, "finbert (gemini-fallback)")

        # 4. Tryb 'auto' wybiera najlepszą dostępną kaskadę: FinBERT+Gemini -> FinBERT -> Gemini -> Leksykon
        from modules.cognitive import FinBERTSentimentAnalyzer, LexiconSentimentAnalyzer

        with patch.object(FinBERTSentimentAnalyzer, "_ensure_loaded", return_value=True), \
             patch.object(GeminiSentimentAnalyzer, "is_available", return_value=True):
            self.assertIsInstance(build_sentiment_provider("auto", offline_mode=False), FinBERTGeminiEnsembleAnalyzer)
        with patch.object(FinBERTSentimentAnalyzer, "_ensure_loaded", return_value=False), \
             patch.object(GeminiSentimentAnalyzer, "is_available", return_value=True):
            self.assertIsInstance(build_sentiment_provider("auto", offline_mode=False), GeminiSentimentAnalyzer)
        with patch.object(FinBERTSentimentAnalyzer, "_ensure_loaded", return_value=False), \
             patch.object(GeminiSentimentAnalyzer, "is_available", return_value=False):
            self.assertIsInstance(build_sentiment_provider("auto", offline_mode=True), LexiconSentimentAnalyzer)

        # 5. Wsadowe ocenianie z cache L1 w FinBERTSentimentAnalyzer.score_batch
        from modules.cognitive import _FINBERT_SENTIMENT_CACHE

        _FINBERT_SENTIMENT_CACHE.clear()
        mock_pipe = MagicMock(return_value=[
            [{"label": "positive", "score": 0.90}, {"label": "negative", "score": 0.05}, {"label": "neutral", "score": 0.05}],
            [{"label": "positive", "score": 0.10}, {"label": "negative", "score": 0.80}, {"label": "neutral", "score": 0.10}],
        ])
        fb_batch = FinBERTSentimentAnalyzer(allow_download=False)
        with patch.object(FinBERTSentimentAnalyzer, "_ensure_loaded", return_value=True), \
             patch.object(FinBERTSentimentAnalyzer, "_cached_pipeline", mock_pipe):
            b1 = fb_batch.score_batch(["ETF inflows surge", "Major exchange hack"])
            self.assertAlmostEqual(b1[0][0], 0.85, places=4)
            self.assertEqual(b1[0][1], "POSITIVE")
            self.assertAlmostEqual(b1[1][0], -0.70, places=4)
            self.assertEqual(b1[1][1], "NEGATIVE")
            # Ponowne wywołanie na tych samych tekstach trafia w 100% w cache L1 (bez wywołania pipeline)
            b2 = fb_batch.score_batch(["ETF inflows surge", "Major exchange hack"])
            self.assertEqual(b1, b2)
            self.assertEqual(mock_pipe.call_count, 1)

        # 6. Profile strategii w Regułach decyzji (Defensywny < Zbalansowany < Agresywny)
        from ui.view_decision_rules import _PRESETS, _compute_risk_appetite_score, _matches_preset

        self.assertEqual(len(_PRESETS), 5)
        self.assertIn("aggressive", _PRESETS)
        self.assertIn("contrarian", _PRESETS)
        s_def = _compute_risk_appetite_score(_PRESETS["defensive"]["cfg"])
        s_bal = _compute_risk_appetite_score(_PRESETS["balanced"]["cfg"])
        s_agg = _compute_risk_appetite_score(_PRESETS["aggressive"]["cfg"])
        self.assertLess(s_def, s_bal)
        self.assertLess(s_bal, s_agg)
        self.assertTrue(_matches_preset(_PRESETS["aggressive"]["cfg"], _PRESETS["aggressive"]["cfg"]))

    def test_custom_demo_portfolio_and_sell_simulator(self) -> None:
        from core.models import AssetHolding
        from modules.sell_simulator import simulate_portfolio_sale
        from ui.sidebar import merge_demo_position

        # 1. Budowanie własnego portfela demo po kolei z automatycznym uśrednianiem ceny zakupu (DCA)
        draft: list[dict] = []
        draft = merge_demo_position(draft, "bitcoin", "BTC", 0.1, 60000.0, is_stablecoin=False, average_existing=True)
        draft = merge_demo_position(draft, "bitcoin", "BTC", 0.1, 80000.0, is_stablecoin=False, average_existing=True)
        draft = merge_demo_position(draft, "tether", "USDT", 2000.0, 1.0, is_stablecoin=True, average_existing=True)
        self.assertEqual(len(draft), 2)
        btc_row = next(p for p in draft if p["coingecko_id"] == "bitcoin")
        self.assertAlmostEqual(btc_row["balance"], 0.2, places=6)
        self.assertAlmostEqual(btc_row["avg_buy_price"], 70000.0, places=2)

        # 2. WalletConnector wczytuje własny portfel demo
        conn = WalletConnector()
        custom_loaded = conn.fetch_wallet_holdings(use_demo_fallback=True, custom_demo_holdings=draft)
        self.assertEqual({x["symbol"] for x in custom_loaded}, {"BTC", "USDT"})
        self.assertIn("Własny portfel demo", conn.last_status_message)

        # 3. Symulator sprzedaży What-If (USDT vs Fiat 19% PIT-38 vs PAXG)
        btc_df = _generate_synthetic_history("bitcoin", days=90)
        eth_df = _generate_synthetic_history("ethereum", days=90)
        paxg_df = _generate_synthetic_history("pax-gold", days=90)
        btc_p = 90000.0
        eth_p = 3000.0
        holdings = [
            AssetHolding(symbol="BTC", coingecko_id="bitcoin", balance=0.2, is_stablecoin=False, price_usd=btc_p, value_usd=18000.0, avg_buy_price=70000.0),
            AssetHolding(symbol="ETH", coingecko_id="ethereum", balance=2.0, is_stablecoin=False, price_usd=eth_p, value_usd=6000.0, avg_buy_price=2500.0),
            AssetHolding(symbol="USDT", coingecko_id="tether", balance=2000.0, is_stablecoin=True, price_usd=1.0, value_usd=2000.0),
        ]
        histories = {"bitcoin": btc_df, "ethereum": eth_df, "pax-gold": paxg_df}
        cb_map = {"bitcoin": 70000.0, "ethereum": 2500.0}

        sim_usdt = simulate_portfolio_sale(
            holdings=holdings,
            price_histories=histories,
            decision_cfg=DecisionConfig(),
            cost_basis_map=cb_map,
            sell_asset_id="bitcoin",
            sell_pct=50.0,
            destination="usdt",
            fee_pct=0.10,
        )
        self.assertIsNotNone(sim_usdt)
        assert sim_usdt is not None
        self.assertAlmostEqual(sim_usdt.sell_qty, 0.1, places=6)
        self.assertAlmostEqual(sim_usdt.sell_value_usd, 9000.0, places=2)
        self.assertEqual(sim_usdt.estimated_tax_usd, 0.0)
        self.assertIsNotNone(sim_usdt.realized_pnl_usd)
        self.assertGreater(sim_usdt.realized_pnl_usd or 0.0, 1900.0)
        self.assertGreater(sim_usdt.after_cash_pct, sim_usdt.before_cash_pct)
        self.assertLess(sim_usdt.after_var_pct, sim_usdt.before_var_pct)
        self.assertEqual({x["symbol"] for x in sim_usdt.after_holdings_dicts}, {"BTC", "ETH", "USDT"})

        sim_fiat = simulate_portfolio_sale(
            holdings=holdings,
            price_histories=histories,
            decision_cfg=DecisionConfig(),
            cost_basis_map=cb_map,
            sell_asset_id="bitcoin",
            sell_pct=50.0,
            destination="fiat",
            fee_pct=0.10,
        )
        self.assertIsNotNone(sim_fiat)
        assert sim_fiat is not None
        self.assertAlmostEqual(sim_fiat.estimated_tax_usd, round((sim_fiat.realized_pnl_usd or 0.0) * 0.19, 2), places=2)
        self.assertLess(sim_fiat.after_total_usd, sim_fiat.before_total_usd)

        sim_paxg = simulate_portfolio_sale(
            holdings=holdings,
            price_histories=histories,
            decision_cfg=DecisionConfig(),
            cost_basis_map=cb_map,
            sell_asset_id="bitcoin",
            sell_pct=50.0,
            destination="paxg",
            paxg_price=2700.0,
        )
        self.assertIsNotNone(sim_paxg)
        assert sim_paxg is not None
        self.assertEqual(sim_paxg.estimated_tax_usd, 0.0)
        self.assertIn("PAXG", {x["symbol"] for x in sim_paxg.after_holdings_dicts})

    def test_position_sl_tp_alerts_and_gemini_pnl_context(self) -> None:
        from unittest.mock import patch
        from core.models import AssetHolding, PortfolioRiskSummary
        from modules.cognitive import GeminiRationaleProvider
        from modules.notifier import NotificationManager
        from modules.sell_simulator import evaluate_position_sl_tp

        holdings = [
            AssetHolding(
                symbol="BTC", coingecko_id="bitcoin", balance=0.1, is_stablecoin=False,
                price_usd=78000.0, value_usd=7800.0, avg_buy_price=100000.0,
                unrealized_pnl_usd=-2200.0, unrealized_pnl_pct=-22.0,
            ),
            AssetHolding(
                symbol="SOL", coingecko_id="solana", balance=10.0, is_stablecoin=False,
                price_usd=210.0, value_usd=2100.0, avg_buy_price=140.0,
                unrealized_pnl_usd=700.0, unrealized_pnl_pct=50.0,
            ),
            AssetHolding(
                symbol="ETH", coingecko_id="ethereum", balance=1.0, is_stablecoin=False,
                price_usd=3100.0, value_usd=3100.0, avg_buy_price=3000.0,
                unrealized_pnl_usd=100.0, unrealized_pnl_pct=3.3,
            ),
        ]
        rules = {"enabled": True, "stop_loss_pct": -15.0, "take_profit_pct": 35.0}
        trigs = evaluate_position_sl_tp(holdings, rules=rules)
        self.assertEqual(set(trigs.keys()), {"bitcoin", "solana"})
        self.assertEqual(trigs["bitcoin"]["status"], "STOP_LOSS")
        self.assertEqual(trigs["solana"]["status"], "TAKE_PROFIT")
        self.assertEqual(evaluate_position_sl_tp(holdings, rules={"enabled": False}), {})

        # Emisja alertów SL/TP przez NotificationManager
        nm = NotificationManager(db=self.db, channels=[])
        emitted = nm.evaluate_and_emit_alerts(
            recommendations=[],
            portfolio_risk=PortfolioRiskSummary(total_value_usd=13000.0),
            macro=BehavioralMacroSnapshot(),
            dispatch_external=False,
            holdings=holdings,
            position_risk_rules=rules,
        )
        cats = {a.category for a in emitted}
        self.assertIn("STOP_LOSS", cats)
        self.assertIn("TAKE_PROFIT", cats)

        # Jednolite źródło prawdy collect_active_alerts (deduplikacja + przycisk OK dla SL/TP i efektu dyspozycji)
        from types import SimpleNamespace
        from modules.sell_simulator import collect_active_alerts, dismiss_all_active_alerts, dismiss_position_alert

        self.db.save_setting("position_risk_rules", rules)
        fake_cycle = SimpleNamespace(
            holdings=holdings,
            portfolio_risk=PortfolioRiskSummary(
                total_value_usd=13000.0,
                disposition_effect_warning="Uwaga na efekt dyspozycji: BTC (-22%).",
            ),
        )
        bundle = collect_active_alerts(self.db, fake_cycle)
        # 2 live SL/TP + 1 efekt dyspozycji = 3 (duplikaty SL/TP z bazy zostały scalone!)
        self.assertEqual(bundle["total_count"], 3)
        first_live = bundle["live_alerts"][0]
        dismiss_position_alert(self.db, first_live["dismiss_key"], first_live["matching_db_ids"])
        bundle_after_one = collect_active_alerts(self.db, fake_cycle)
        self.assertEqual(bundle_after_one["total_count"], 2)
        dismiss_all_active_alerts(self.db, bundle_after_one)
        self.assertEqual(collect_active_alerts(self.db, fake_cycle)["total_count"], 0)

        # Kontekst avg_buy_price / unrealized_pnl_pct / sl_tp_trigger trafia do promptu Gemini AI
        captured_prompts: list[str] = []
        def _fake_gem(prompt: str, **kwargs):
            captured_prompts.append(prompt)
            return ('{"portfolio_summary": "OK", "rationales": {"bitcoin": "**Wniosek Gemini:** Test"}}', "gemini-2.5-flash", "")

        gem = GeminiRationaleProvider(api_key="demo_key")
        with patch("modules.cognitive.call_gemini_generate_content", side_effect=_fake_gem):
            rats, summary = gem.generate_batch_rationales(
                items=[
                    {
                        "coingecko_id": "bitcoin",
                        "symbol": "BTC",
                        "scope": "PORTFOLIO",
                        "action": "SPRZEDAJ",
                        "protective_override": False,
                        "rule_triggered": "BEARISH_CONSENSUS",
                        "technical_score": -0.45,
                        "sentiment_score": -0.20,
                        "avg_buy_price": 100000.0,
                        "current_price": 78000.0,
                        "unrealized_pnl_pct": -22.0,
                        "unrealized_pnl_usd": -2200.0,
                        "sl_tp_trigger": "STOP_LOSS",
                        "sl_tp_threshold_pct": -15.0,
                    }
                ],
                macro_snapshot=BehavioralMacroSnapshot(),
                portfolio_summary_data={"total_value_usd": 13000.0, "total_unrealized_pnl_pct": -10.8},
            )
            self.assertEqual(summary, "OK")
            self.assertIn("bitcoin", rats)
            self.assertTrue(captured_prompts)
            self.assertIn('"avg_buy_price":100000.0', captured_prompts[0])
            self.assertIn('"unrealized_pnl_pct":-22.0', captured_prompts[0])
            self.assertIn('"sl_tp_trigger":"STOP_LOSS"', captured_prompts[0])

    def test_sp500_benchmark_in_single_and_portfolio_backtest(self) -> None:
        from testing.simulator import BacktestSimulator, PortfolioBacktestSimulator

        btc_df = _generate_synthetic_history("bitcoin", days=90)
        eth_df = _generate_synthetic_history("ethereum", days=90)
        # Symulujemy sesje giełdowe S&P 500 (tylko dni robocze pon–pt, wzrost z 5000 do 5500 -> +10%)
        all_days = pd.to_datetime(btc_df["timestamp"], utc=True)
        wk_days = [d for d in all_days if d.weekday() < 5]
        sp_prices = np.linspace(5000.0, 5500.0, len(wk_days))
        sp500_df = pd.DataFrame({
            "timestamp": wk_days,
            "open": sp_prices,
            "high": sp_prices * 1.005,
            "low": sp_prices * 0.995,
            "price": sp_prices,
            "volume": [1_000_000.0] * len(wk_days),
        })

        # 1. Backtest pojedynczego aktywa z S&P 500
        sim = BacktestSimulator()
        bt = sim.run_comparison(
            asset_id="bitcoin",
            symbol="BTC",
            price_df=btc_df,
            initial_capital=10_000.0,
            sp500_df=sp500_df,
        )
        self.assertIn("sp500_benchmark", bt.equity_df.columns)
        self.assertEqual(len(bt.reports), 4)
        self.assertIn("S&P 500", bt.reports[3].strategy_name)
        self.assertAlmostEqual(bt.reports[3].total_return_pct, 10.0, delta=0.5)
        self.assertTrue(any("S&P 500" in r.strategy_name for r in bt.oos_reports))

        # 2. Backtest wieloaktywowy portfela z S&P 500 + CAPM
        psim = PortfolioBacktestSimulator()
        pbt = psim.run_portfolio_backtest(
            price_histories={"bitcoin": btc_df, "ethereum": eth_df, "sp500": sp500_df},
            target_weights={"bitcoin": 0.6, "ethereum": 0.4},
            initial_capital=10_000.0,
        )
        self.assertIn("benchmark_sp500", pbt.equity_df.columns)
        sp_reps = [r for r in pbt.benchmark_reports if "S&P 500" in r.strategy_name]
        self.assertEqual(len(sp_reps), 1)
        self.assertIn(sp_reps[0].strategy_name, pbt.capm_metrics)
        self.assertAlmostEqual(sp_reps[0].total_return_pct, 10.0, delta=0.5)

    def test_econometric_event_study_ols_assumptions_and_t_test(self) -> None:
        from testing.events_study import EventMarker
        from testing.events_study_stats import (
            jarque_bera_test,
            run_econometric_event_study,
            run_ols_with_diagnostics,
            student_t_two_sided_pvalue,
        )

        # 1. Dokładność rozkładu t-Studenta (t=2.26216 dla df=9 daje p≈0.05)
        self.assertAlmostEqual(student_t_two_sided_pvalue(2.26216, 9), 0.05, delta=0.001)
        self.assertAlmostEqual(student_t_two_sided_pvalue(0.0, 15), 1.0, delta=1e-6)

        # 2. OLS odzyskuje prawdziwą Betę ≈ 1.2 i wykrywa celowo wstrzykniętą heteroskedastyczność (BP/White)
        rng = np.random.default_rng(42)
        n_obs = 140
        xm = rng.normal(0.0005, 0.02, size=n_obs)
        # Wariancja błędu rośnie wyraźnie z |xm| -> silna heteroskedastyczność
        eps_het = rng.normal(0.0, 0.004 + 0.45 * np.abs(xm))
        yi = 0.001 + 1.2 * xm + eps_het
        ols = run_ols_with_diagnostics(yi, xm)
        self.assertTrue(ols["valid"])
        self.assertAlmostEqual(ols["beta"], 1.2, delta=0.18)
        self.assertGreater(ols["r_squared"], 0.45)
        self.assertLess(min(ols["bp_pvalue"], ols["white_pvalue"]), 0.05)
        self.assertGreater(ols["se_beta_hc3"], 0.0)

        # Jarque-Bera odrzuca silnie skośną/grubogonową próbkę
        _, jb_p_heavy = jarque_bera_test(np.concatenate([rng.normal(0, 1, 80), np.array([12.0, 14.0, -11.0])]))
        self.assertLess(jb_p_heavy, 0.05)

        # 3. Pełne Event Study z celowym dodatnim szokiem +6% w dniach zdarzeń -> istotny t-Student i Wilcoxon
        dates = pd.date_range("2025-01-01", periods=150, freq="D", tz="UTC")
        rng2 = np.random.default_rng(123)
        mkt_ret = rng2.normal(0.0003, 0.012, size=150)
        asset_ret = 0.0002 + 1.15 * mkt_ret + rng2.normal(0.0, 0.006, size=150)
        event_indices = [55, 68, 80, 92, 105, 118, 130, 140]
        for idx in event_indices:
            asset_ret[idx] += 0.06  # +6% abnormal return w dniu t=0

        mkt_prices = 100.0 * np.cumprod(1.0 + mkt_ret)
        asset_prices = 100.0 * np.cumprod(1.0 + asset_ret)
        bench_df = pd.DataFrame({"timestamp": dates, "price": mkt_prices})
        price_df = pd.DataFrame({"timestamp": dates, "price": asset_prices})

        markers = [
            EventMarker(
                timestamp=dates[idx],
                price=float(asset_prices[idx]),
                title=f"Positive ETF shock #{k}",
                url="https://example.com",
                source="CoinDesk",
                source_type="NEWS",
                sentiment_score=0.6,
                gpr_adjusted_score=0.6,
                sentiment_label="POSITIVE",
                is_geopolitical=False,
                return_1d_pct=6.0,
                abnormal_return_1d_pct=6.0,
                car_3d_pct=6.0,
                is_anomaly=True,
                reason_tag="Zdarzenie NLP",
                daily_move_pct=6.0,
            )
            for k, idx in enumerate(event_indices)
        ]

        res = run_econometric_event_study(
            price_df=price_df,
            markers=markers,
            asset_id="ethereum",
            symbol="ETH",
            benchmark_df=bench_df,
            benchmark_name="BTC",
            event_window=(-1, 1),
            estimation_days=40,
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.events_count, len(event_indices))
        self.assertIn("Model Rynkowy OLS", res.model_type)
        self.assertGreater(res.caar_pct, 4.0)
        self.assertLess(res.p_student_caar, 0.05)
        self.assertLess(res.wilcoxon_p_value, 0.05)
        self.assertLess(res.bmp_p_value, 0.05)
        self.assertEqual(len(res.assumptions), 5)
        self.assertEqual(len(res.day_profile), 3)

    def test_architecture_flow_animation_html_builder(self) -> None:
        from ui.view_architecture_flow import build_architecture_flow_html, build_general_pictorial_flow_html

        # 1. Obrazkowy model ogólny (2 scenariusze: Zgodny wzrost + Blokada Ochronna)
        pic_html = build_general_pictorial_flow_html()
        self.assertIn("<!DOCTYPE html>", pic_html)
        self.assertIn("pic-svg", pic_html)
        self.assertIn("sc-harmony", pic_html)
        self.assertIn("sc-shock", pic_html)
        self.assertIn("scale-beam", pic_html)
        self.assertIn("shield-card", pic_html)
        self.assertIn("nlp-scanner", pic_html)
        self.assertIn("TYLKO DO ODCZYTU", pic_html)
        self.assertIn("requestAnimationFrame", pic_html)

        # 2. Tryb na żywych danych dla konkretnego aktywa
        html_doc = build_architecture_flow_html(
            {
                "symbol": "BTC",
                "name": "Bitcoin",
                "price_str": "$47,397.65",
                "action": "WSTRZYMAJ SIĘ",
                "confidence": 0.82,
                "technical_score": 0.34,
                "sentiment_score": -0.48,
                "combined_score": -0.15,
                "fear_greed": 22.0,
                "fg_modifier": 0.40,
                "gpr_value": 145.0,
                "gpr_spike_ratio": 1.45,
                "gpr_is_elevated": True,
                "protective_override": True,
                "rule_triggered": "PROTECTIVE_OVERRIDE",
                "rsi": 58.2,
                "trend": "UPTREND",
                "var95": 3.4,
                "nlp_engine": "finbert+gemini (55/45)",
                "news_count": 14,
                "top_headline": "Tariff escalation rattles crypto markets",
                "rationale_engine": "Gemini AI (gemini-2.5-flash)",
                "weight_technical": 0.50,
                "weight_sentiment": 0.35,
                "weight_fear_greed": 0.15,
            }
        )
        self.assertIn("<!DOCTYPE html>", html_doc)
        self.assertIn("arch-svg", html_doc)
        self.assertIn("BTC", html_doc)
        self.assertIn("WSTRZYMAJ SIĘ", html_doc)
        self.assertIn("FinBERT + Gemini AI (55/45)", html_doc)
        self.assertIn(">Gemini 2.5 Flash<", html_doc)
        self.assertNotIn(">Gemini AI (gemini-<", html_doc)
        self.assertIn("syncFrameHeight", html_doc)
        self.assertIn("BLOKADA AKTYWNA!", html_doc)
        self.assertIn("HUMAN-IN-THE-LOOP", html_doc)
        self.assertIn("requestAnimationFrame", html_doc)

    def test_sidebar_user_and_thesis_guides_content(self) -> None:
        from unittest.mock import patch
        from modules.notifier import EmailSMTPChannel
        from ui.guides_dialogs import (
            HOSTING_SECRETS_TOML_EXAMPLE,
            _render_guide_cards_html,
            get_thesis_guide_content,
            get_user_guide_content,
        )

        user_g = get_user_guide_content()
        self.assertIn("Szybki start", user_g)
        self.assertIn("Mapa zakładek", user_g)
        self.assertIn("Bezpieczeństwo i nadzór", user_g)
        # Sekcja hostingu/konfiguracji usunięta z Instrukcji obsługi (trafiła wyłącznie do Konfiguracji AI / E-mail)
        self.assertNotIn("Podpięcie AI, E-mail i Hosting", user_g)
        full_user_html = "".join(_render_guide_cards_html(v) for v in user_g.values())
        self.assertNotIn("Streamlit Community Cloud", full_user_html)
        self.assertNotIn("SMTP_PASSWORD", full_user_html)
        self.assertIn("Event Study", full_user_html)
        self.assertIn("GEMINI_API_KEY", HOSTING_SECRETS_TOML_EXAMPLE)
        self.assertIn("SMTP_PASSWORD", HOSTING_SECRETS_TOML_EXAMPLE)
        for sec_cards in user_g.values():
            rendered = _render_guide_cards_html(sec_cards)
            self.assertIn("<div", rendered)
            self.assertNotIn("**", rendered)

        thesis_g = get_thesis_guide_content()
        self.assertEqual(len(thesis_g), 5)
        self.assertIn("4. Badania UX, XAI i HITL", thesis_g)
        full_thesis_html = "".join(_render_guide_cards_html(v) for v in thesis_g.values())
        for kw in (
            "MPT", "CAPM", "Event Study", "heteroskedastyczność", "Wilcoxona",
            "Blokada Ochronna", "Human-in-the-Loop", "System Usability Scale",
            "NASA-TLX", "automation bias", "Analiza wrażliwości",
        ):
            self.assertIn(kw, full_thesis_html)
        self.assertNotIn("**", full_thesis_html)

        # Priorytet bezpiecznych sekretów po stronie serwera dla SMTP (Zero-Config na hostingu)
        mock_srv = {
            "host": "smtp.gmail.com",
            "port": 587,
            "user": "owner@gmail.com",
            "password": "app-password-16ch",
            "sender": "owner@gmail.com",
            "default_recipient": "",
            "managed_by_server": True,
        }
        with patch("modules.notifier.get_smtp_server_config", return_value=mock_srv):
            ch = EmailSMTPChannel.from_db_or_env(self.db, recipient_override="promotor@uczelnia.pl")
            self.assertTrue(ch.server_managed)
            self.assertTrue(ch.is_configured())
            self.assertEqual(ch.recipient, "promotor@uczelnia.pl")
            self.assertEqual(ch.host, "smtp.gmail.com")

    def test_enriched_recommendations_and_digest_report_cards(self) -> None:
        from core.models import AssetHolding, PortfolioRiskSummary, Recommendation, TechnicalSignals
        from modules.cognitive import TemplateRationaleProvider
        from modules.notifier import NotificationManager

        rec = Recommendation(
            coingecko_id="solana",
            symbol="SOL",
            scope="PORTFOLIO",
            action="SPRZEDAJ",
            confidence=0.76,
            combined_score=-0.38,
            technical_score=-0.52,
            sentiment_score=-0.22,
            fear_greed_value=24.0,
            gpr_value=112.0,
            gpr_spike_ratio=1.10,
            rule_triggered="BEARISH_CONSENSUS",
            current_price=58.18,
        )
        tech = TechnicalSignals(
            coingecko_id="solana",
            symbol="SOL",
            current_price=58.18,
            rsi=29.4,
            rsi_signal="OVERSOLD",
            macd_signal="BELOW_ZERO",
            trend_direction="DOWNTREND",
            var_95_daily_pct=4.8,
            technical_score=-0.52,
        )
        macro = BehavioralMacroSnapshot(
            fear_greed_value=24.0,
            fear_greed_label="Extreme Fear",
            gpr_value=112.0,
            gpr_ma_30=102.0,
            gpr_spike_ratio=1.10,
            gpr_is_elevated=False,
        )
        provider = TemplateRationaleProvider()
        rec.rationale = provider.generate_rationale(
            recommendation=rec,
            technical_details=tech.to_dict(),
            cognitive_details={"top_headlines": [{"source": "CoinDesk", "title": "Solana outflows accelerate", "gpr_adjusted": -0.35}]},
            macro_snapshot=macro,
        )
        self.assertIn("**Wniosek i plan działania:**", rec.rationale)
        self.assertIn("**Technika i ryzyko:**", rec.rationale)
        self.assertIn("**Sentyment i makro:**", rec.rationale)
        self.assertIn("**Co zmieni decyzję:**", rec.rationale)
        self.assertIn("Plan HITL:", rec.rationale)

        holding = AssetHolding(
            symbol="SOL",
            coingecko_id="solana",
            balance=18.0,
            is_stablecoin=False,
            price_usd=58.18,
            value_usd=1047.24,
            avg_buy_price=77.0,
            unrealized_pnl_usd=-338.76,
            unrealized_pnl_pct=-24.4,
        )
        nm = NotificationManager(db=self.db, channels=[])
        _, html_body, text_body = nm.build_digest_report(
            portfolio_risk=PortfolioRiskSummary(total_value_usd=10000.0, liquid_share_pct=20.0, var_95_daily_pct=3.4),
            macro=macro,
            recommendations=[rec],
            alerts=[],
            opportunities=[],
            holdings=[holding],
            technical_signals={"solana": tech},
            position_risk_rules={"enabled": True, "stop_loss_pct": -15.0, "take_profit_pct": 40.0},
        )
        self.assertIn("RSI / VaR 1D", html_body)
        self.assertIn("Twoja pozycja:", html_body)
        self.assertIn("STOP-LOSS", html_body)
        self.assertIn("Wniosek i plan działania", html_body)
        self.assertIn("Co zmieni decyzję", html_body)
        self.assertNotIn("**", html_body)
        self.assertIn("Twoja pozycja:", text_body)
        self.assertIn("Co zmieni decyzję:", text_body)
        # Holistyczny, ludzki komentarz doradczy w raporcie nawet bez zewnętrznego Gemini (fallback)
        self.assertIn("Komentarz doradczy — nastroje, wskaźniki i szanse", html_body)
        self.assertIn("Nastroje i długofalowy wpływ wiadomości", html_body)
        self.assertIn("Szanse i główne ryzyka", html_body)
        self.assertIn("Wniosek doradczy dla Ciebie na dziś", html_body)
        self.assertIn("KOMENTARZ DORADCZY", text_body)

        # Strukturalny 4-blokowy komentarz z Gemini również renderuje się bez surowych gwiazdek Markdown
        gem_summary = (
            "**Nastroje i długofalowy wpływ wiadomości:** Rynek reaguje nerwowo na nagłówki regulacyjne, ale fundamenty sieci pozostają nienaruszone.\n"
            "**Jak czytać to razem ze wskaźnikami:** Strach w połączeniu z wyprzedaniem RSI tworzy fazę wyczekiwania.\n"
            "**Szanse i główne ryzyka:** Stopniowe wejście po stabilizacji może dać przewagę, lecz pilnuj ryzyka koncentracji.\n"
            "**Wniosek doradczy dla Ciebie na dziś:** Zachowaj spokój i trzymaj bufor płynności na potwierdzenie zwrotu."
        )
        _, html_gem, text_gem = nm.build_digest_report(
            portfolio_risk=PortfolioRiskSummary(total_value_usd=10000.0, liquid_share_pct=20.0, var_95_daily_pct=3.4),
            macro=macro,
            recommendations=[rec],
            alerts=[],
            ai_summary=gem_summary,
            opportunities=[],
            holdings=[holding],
            technical_signals={"solana": tech},
        )
        self.assertIn("Gemini AI", html_gem)
        self.assertIn("fundamenty sieci pozostają nienaruszone", html_gem)
        self.assertNotIn("**", html_gem)
        self.assertIn("KOMENTARZ DORADCZY AI", text_gem)
        self.assertNotIn("**", text_gem)

    def test_rigorous_scientific_math_audit(self) -> None:
        """
        Rygorystyczny audyt matematyczny i ekonometryczny (weryfikacja wobec niezależnych wzorów zamkniętych):
        1) Sharpe, Sortino (semi-odchylenie po wszystkich N), Max Drawdown i CAGR,
        2) Historyczny VaR 95%, CVaR 95%, HHI oraz redukcja ryzyka przez bufor gotówki (USDT),
        3) Ścisły brak look-ahead bias w BacktestSimulator (zmiana przyszłości nie zmienia przeszłych sygnałów),
        4) Uczciwy dryf wag w PortfolioBacktestSimulator (bez ukrytego darmowego dziennego rebalansowania),
        5) Dokładna wariancja prognozy wielodniowego CAR (Campbell-Lo-MacKinlay 1997) + brak przecieku post-event,
        6) Prawidłowa annualizacja sesyjna (252 dni) benchmarku S&P 500 bez rozmywania weekendowymi zerami.
        """
        import math
        from core.models import AssetHolding
        from modules.analytical import AnalyticalEngine
        from testing.events_study import EventMarker
        from testing.events_study_stats import run_econometric_event_study
        from testing.metrics import evaluate_strategy_performance
        from testing.simulator import BacktestSimulator, PortfolioBacktestSimulator

        # 1. Zamknięte wzory: Max Drawdown, Sharpe, Sortino (Sortino & Price, 1994)
        eq = pd.Series([100.0, 110.0, 99.0, 108.9, 119.79, 113.8005, 125.18055])
        rep = evaluate_strategy_performance("Audit", eq, risk_free_annual=0.0, periods_per_year=365)
        rets = eq.pct_change().dropna().values
        expected_tot = (eq.iloc[-1] / eq.iloc[0] - 1.0) * 100.0
        expected_dd = ((99.0 - 110.0) / 110.0) * 100.0  # -10.0%
        expected_sharpe = (np.mean(rets) / np.std(rets, ddof=1)) * math.sqrt(365)
        downside = np.minimum(0.0, rets)
        expected_sortino = (np.mean(rets) / math.sqrt(np.mean(downside ** 2))) * math.sqrt(365)
        self.assertAlmostEqual(rep.total_return_pct, expected_tot, places=2)
        self.assertAlmostEqual(rep.max_drawdown_pct, expected_dd, places=2)
        self.assertAlmostEqual(rep.sharpe_ratio, expected_sharpe, places=2)
        self.assertAlmostEqual(rep.sortino_ratio, expected_sortino, places=2)

        # 2. HHI i proporcjonalne obniżenie VaR/Bety przez bufor gotówkowy (50% BTC + 50% USDT)
        btc_df = _generate_synthetic_history("bitcoin", days=100)
        eng = AnalyticalEngine()
        holdings_100 = [
            AssetHolding(symbol="BTC", coingecko_id="bitcoin", balance=1.0, is_stablecoin=False, price_usd=10000.0, value_usd=10000.0),
        ]
        holdings_50_50 = [
            AssetHolding(symbol="BTC", coingecko_id="bitcoin", balance=0.5, is_stablecoin=False, price_usd=10000.0, value_usd=5000.0),
            AssetHolding(symbol="USDT", coingecko_id="tether", balance=5000.0, is_stablecoin=True, price_usd=1.0, value_usd=5000.0),
        ]
        r_full, _ = eng.analyze_portfolio_risk(holdings_100, {"bitcoin": btc_df})
        r_half, _ = eng.analyze_portfolio_risk(holdings_50_50, {"bitcoin": btc_df})
        self.assertAlmostEqual(r_full.hhi_concentration, 1.0, places=3)
        self.assertAlmostEqual(r_half.hhi_concentration, 0.5, places=3)  # 0.5^2 + 0.5^2
        self.assertAlmostEqual(r_full.beta_vs_btc, 1.0, places=2)
        self.assertAlmostEqual(r_half.beta_vs_btc, 0.5, places=2)
        self.assertAlmostEqual(r_half.var_95_daily_pct, r_full.var_95_daily_pct * 0.5, delta=0.05)

        # 3. Ścisły dowód braku look-ahead bias (zmiana cen w dniach 65..99 NIE zmienia sygnałów w dniach 0..64)
        sim = BacktestSimulator()
        bt_orig = sim.run_comparison("bitcoin", "BTC", btc_df, initial_capital=10_000.0)
        btc_mut = btc_df.copy()
        btc_mut.loc[btc_mut.index >= 65, "price"] = btc_mut.loc[btc_mut.index >= 65, "price"] * 0.25
        btc_mut.loc[btc_mut.index >= 65, "high"] = btc_mut.loc[btc_mut.index >= 65, "high"] * 0.25
        btc_mut.loc[btc_mut.index >= 65, "low"] = btc_mut.loc[btc_mut.index >= 65, "low"] * 0.25
        btc_mut.loc[btc_mut.index >= 65, "open"] = btc_mut.loc[btc_mut.index >= 65, "open"] * 0.25
        bt_mut = sim.run_comparison("bitcoin", "BTC", btc_mut, initial_capital=10_000.0)
        self.assertEqual(
            bt_orig.equity_df["ai_position"].iloc[:65].tolist(),
            bt_mut.equity_df["ai_position"].iloc[:65].tolist(),
        )
        self.assertEqual(
            bt_orig.equity_df["tech_position"].iloc[:65].tolist(),
            bt_mut.equity_df["tech_position"].iloc[:65].tolist(),
        )

        # 4. Uczciwy dryf wag w PortfolioBacktestSimulator (przy ciągłym 100% zainwestowaniu AI == Buy & Hold!)
        dates_bull = pd.date_range("2025-01-01", periods=70, freq="D", tz="UTC")
        p_fast = 100.0 * np.cumprod(np.full(70, 1.015))   # +1.5%/dzień -> silna hossa bez wyjść
        p_slow = 100.0 * np.cumprod(np.full(70, 1.003))   # +0.3%/dzień -> różny dryf wag niż p_fast
        df_fast = pd.DataFrame({"timestamp": dates_bull, "open": p_fast, "high": p_fast * 1.005, "low": p_fast * 0.995, "price": p_fast, "volume": 1e6})
        df_slow = pd.DataFrame({"timestamp": dates_bull, "open": p_slow, "high": p_slow * 1.005, "low": p_slow * 0.995, "price": p_slow, "volume": 1e6})
        psim = PortfolioBacktestSimulator()
        pbt_bull = psim.run_portfolio_backtest(
            price_histories={"bitcoin": df_fast, "ethereum": df_slow},
            target_weights={"bitcoin": 0.5, "ethereum": 0.5},
            initial_capital=10_000.0,
        )
        if pbt_bull.avg_safe_haven_share_pct == 0.0:
            self.assertAlmostEqual(
                float(pbt_bull.equity_df["hybrid_ai_portfolio"].iloc[-1]),
                float(pbt_bull.equity_df["buy_and_hold"].iloc[-1]),
                delta=0.5,
            )

        # 5. Dokładna wariancja wielodniowego CAR (Campbell-Lo-MacKinlay 1997) + brak przecieku post-event
        rng = np.random.default_rng(77)
        n_es = 100
        dates_es = pd.date_range("2025-01-01", periods=n_es, freq="D", tz="UTC")
        r_es = rng.normal(0.0005, 0.01, size=n_es)
        r_es[40] += 0.05
        r_es[60] += 0.05
        r_es[80] += 0.05
        px_es = 100.0 * np.cumprod(1.0 + r_es)
        es_df = pd.DataFrame({"timestamp": dates_es, "price": px_es})
        mk_es = [
            EventMarker(
                timestamp=dates_es[idx],
                price=float(px_es[idx]),
                title=f"Event #{idx}",
                url="",
                source="CoinDesk",
                source_type="NEWS",
                sentiment_score=0.5,
                gpr_adjusted_score=0.5,
                sentiment_label="POSITIVE",
                is_geopolitical=False,
                return_1d_pct=5.0,
                abnormal_return_1d_pct=5.0,
                car_3d_pct=5.0,
                is_anomaly=True,
                reason_tag="NLP",
                daily_move_pct=5.0,
            )
            for idx in (5, 40, 60, 80)  # idx=5 ma tylko 3 sesje pre-event -> musi zostać pominięte (zero wycieku post-event!)
        ]
        es_res = run_econometric_event_study(
            price_df=es_df,
            markers=mk_es,
            asset_id="bitcoin",
            symbol="BTC",
            benchmark_df=None,
            event_window=(-1, 1),
            estimation_days=30,
        )
        self.assertTrue(es_res.valid)
        self.assertEqual(es_res.events_count, 3)  # idx=5 ściśle pominięte!
        # Niezależna weryfikacja SCAR dla zdarzenia idx=40 (okno estymacji [9..38], L1=30, L2=3):
        df_chk = es_df.copy()
        df_chk["ret"] = df_chk["price"].pct_change()
        est_y = df_chk.iloc[9:39]["ret"].values  # 30 sesji ściśle przed t1=39
        ev_y = df_chk.iloc[39:42]["ret"].values   # 3 sesje okna [-1, +1]
        mu_e = float(np.mean(est_y))
        sd_e = float(np.std(est_y, ddof=1))
        car_40 = float(np.sum(ev_y - mu_e))
        # Campbell-Lo-MacKinlay: Var(CAR) = sigma^2 * L2 * (1 + L2 / L1) = sd_e^2 * 3 * (1 + 3/30)
        se_car_40 = sd_e * math.sqrt(3.0 * (1.0 + 3.0 / 30.0))
        expected_scar_40 = round(car_40 / se_car_40, 3)
        self.assertAlmostEqual(es_res.event_table[0]["scar"], expected_scar_40, delta=0.002)

        # 6. Sesyjna (252 dni) annualizacja zmienności S&P 500 bez zaniżania weekendami
        all_d = pd.to_datetime(btc_df["timestamp"], utc=True)
        wk_d = [d for d in all_d if d.weekday() < 5]
        alt_r = np.array([0.012 if i % 2 == 0 else -0.006 for i in range(len(wk_d))])
        sp_px = 5000.0 * np.cumprod(1.0 + alt_r)
        sp_df = pd.DataFrame({"timestamp": wk_d, "open": sp_px, "high": sp_px, "low": sp_px, "price": sp_px, "volume": 1e6})
        bt_sp = sim.run_comparison("bitcoin", "BTC", btc_df, initial_capital=10_000.0, sp500_df=sp_df)
        sp_rep = bt_sp.reports[3]
        expected_sp_vol = float(pd.Series(sp_px).pct_change().dropna().std(ddof=1)) * math.sqrt(252) * 100.0
        self.assertAlmostEqual(sp_rep.annualized_volatility_pct, expected_sp_vol, delta=0.15)

    def test_universal_ai_module_summary_and_separate_event_study_exports(self) -> None:
        from unittest.mock import patch
        from modules.cognitive import PortfolioQAAssistant
        from ui.view_event_study import render_chart_tab, render_econometric_event_study_tab

        self.assertTrue(callable(render_chart_tab))
        self.assertTrue(callable(render_econometric_event_study_tab))
        self.assertIsNot(render_chart_tab, render_econometric_event_study_tab)

        # Fallback offline bez klucza API
        qa_off = PortfolioQAAssistant(api_key="")
        txt_off, src_off = qa_off.summarize_module_context(
            module_name="Event Study · ETH",
            focus_hint="Streść wynik testu t-Studenta",
            context_data={"caar_pct": 4.2, "p_student": 0.012},
            fallback_bullets=["**Wniosek:** CAAR = +4.20% jest statystycznie istotny."],
        )
        self.assertIn("CAAR = +4.20%", txt_off)
        self.assertEqual(src_off, "Lokalny syntezator danych")

        # Ścieżka Gemini AI z zamockowanym klientem HTTP
        qa_on = PortfolioQAAssistant(api_key="test_key")
        with patch(
            "modules.cognitive.call_gemini_generate_content",
            return_value=("- **Wniosek:** Test t-Studenta potwierdza istotną reakcję.", "gemini-2.5-flash", ""),
        ):
            txt_on, src_on = qa_on.summarize_module_context(
                module_name="Event Study · ETH",
                focus_hint="Streść wynik testu t-Studenta",
                context_data={"caar_pct": 4.2, "p_student": 0.012},
                fallback_bullets=["fallback"],
            )
            self.assertIn("Test t-Studenta", txt_on)
            self.assertIn("Gemini AI", src_on)

    def test_gemini_cache_max_tokens_and_429_cooldown(self) -> None:
        from unittest.mock import MagicMock, patch
        import modules.cognitive as cog_mod

        tmp_store = cog_mod._GeminiCacheAndBudget(db_path=os.path.join(self.tmpdir.name, "gem_opt.db"))
        captured_payloads: list[dict] = []

        def fake_post(url, headers=None, json=None, timeout=None):
            captured_payloads.append({"url": url, "json": json})
            resp = MagicMock()
            if "primary-test" in url:
                resp.status_code = 429
                resp.headers = {"Retry-After": "90"}
                return resp
            resp.status_code = 200
            resp.json.return_value = {
                "candidates": [{"content": {"parts": [{"text": "Zwięzła odpowiedź testowa."}]}}],
                "usageMetadata": {"promptTokenCount": 42, "candidatesTokenCount": 18},
            }
            return resp

        with patch.object(cog_mod, "_GEMINI_STORE", tmp_store), patch("requests.post", side_effect=fake_post):
            txt1, mdl1, err1 = cog_mod.call_gemini_generate_content(
                prompt="Test prompt",
                api_key="dummy-key",
                model_name="primary-test",
                fallback_models=("fallback-lite",),
                max_output_tokens=360,
                cache_key="unit_cache_key_1",
                cache_ttl_sec=600,
                task_type="unit_test",
            )
            self.assertEqual(err1, "")
            self.assertEqual(txt1, "Zwięzła odpowiedź testowa.")
            self.assertEqual(mdl1, "fallback-lite")
            self.assertTrue(tmp_store.is_model_in_cooldown("primary-test"))
            self.assertEqual(captured_payloads[-1]["json"]["generationConfig"]["maxOutputTokens"], 360)

            # Drugie wywołanie z tym samym kluczem musi trafić w cache SQLite bez żadnego nowego zapytania HTTP
            calls_before = len(captured_payloads)
            txt2, mdl2, err2 = cog_mod.call_gemini_generate_content(
                prompt="Test prompt",
                api_key="dummy-key",
                model_name="primary-test",
                fallback_models=("fallback-lite",),
                max_output_tokens=360,
                cache_key="unit_cache_key_1",
                cache_ttl_sec=600,
                task_type="unit_test",
            )
            self.assertEqual(err2, "")
            self.assertEqual(txt2, "Zwięzła odpowiedź testowa.")
            self.assertIn("cache", mdl2)
            self.assertEqual(len(captured_payloads), calls_before)
            stats = tmp_store.get_usage_stats()
            self.assertEqual(stats["requests_today"], 1)
            self.assertEqual(stats["cache_hits_today"], 1)
            self.assertEqual(stats["prompt_tokens_today"], 42)
            self.assertEqual(stats["output_tokens_today"], 18)

    def test_reports_fallback_summary_and_smtp_validation(self) -> None:
        from unittest.mock import patch
        import streamlit as st
        import modules.cognitive as cog_mod
        from modules.notifier import EmailSMTPChannel
        from ui.ai_summary_box import clear_active_page_ai_summaries, ensure_fallback_page_summary

        # Regresja: otwarcie zakładki Raporty nie może rzucić AttributeError (get_decision_logs)
        clear_active_page_ai_summaries()
        ensure_fallback_page_summary("reports", self.db, None)
        reg = st.session_state.get("_active_page_ai_summaries") or []
        self.assertEqual(len(reg), 1)
        self.assertEqual(reg[0]["module_key"], "reports_hitl")

        # Walidacja formatu adresu e-mail (ochrona przed CRLF / błędnym odbiorcą na Cloud Run)
        bad_ch = EmailSMTPChannel(
            host="smtp.gmail.com", port=587, user="sender@example.com", password="secret",
            sender="sender@example.com", recipient="zly-adres\r\nBcc:evil@x.com",
        )
        ok_bad, msg_bad = bad_ch.send_report("Test", "<b>Hi</b>", "Hi")
        self.assertFalse(ok_bad)
        self.assertIn("Nieprawidłowy format", msg_bad)

        # Poprawne formatowanie nazwy wyświetlanej nadawcy (RFC 5322) + czysta koperta Gmail SMTP
        ch_default_name = EmailSMTPChannel(
            host="smtp.gmail.com", port=587, user="fcpracamagisterska@gmail.com", password="secret",
            sender="fcpracamagisterska@gmail.com", recipient="odbiorca@example.com",
        )
        hdr1, env1 = ch_default_name.build_from_headers()
        self.assertEqual(hdr1, "Prywatny Doradca Portfelowy <fcpracamagisterska@gmail.com>")
        self.assertEqual(env1, "fcpracamagisterska@gmail.com")

        ch_name_only = EmailSMTPChannel(
            host="smtp.gmail.com", port=587, user="fcpracamagisterska@gmail.com", password="secret",
            sender="Prywatny Doradca Portfelowy", recipient="odbiorca@example.com",
        )
        hdr2, env2 = ch_name_only.build_from_headers()
        self.assertEqual(hdr2, "Prywatny Doradca Portfelowy <fcpracamagisterska@gmail.com>")
        self.assertEqual(env2, "fcpracamagisterska@gmail.com")

        # Dzienny limit wysyłek SMTP po stronie serwera
        tmp_store = cog_mod._GeminiCacheAndBudget(db_path=os.path.join(self.tmpdir.name, "smtp_lim.db"))
        with patch.object(cog_mod, "_GEMINI_STORE", tmp_store):
            ok1, _ = tmp_store.check_and_record_smtp_send(limit_per_day=1)
            ok2, err2 = tmp_store.check_and_record_smtp_send(limit_per_day=1)
            self.assertTrue(ok1)
            self.assertFalse(ok2)
            self.assertIn("dzienny limit", err2)

    def test_audit_critical_fixes_ripemd160_fg_order_and_nan_safety(self) -> None:
        from unittest.mock import MagicMock, patch
        from agents.scraper import FearGreedProvider
        from core.models import CognitiveSignals, TechnicalSignals
        from modules.analytical import AnalyticalEngine, compute_var_metrics
        from modules.decision_matrix import DecisionEngine
        from wallet.btc_hd import _ripemd160_pure

        # 1. Czysto pythonowy RIPEMD-160 (Cloud Run / OpenSSL 3.0) zgodny z wektorami ISO/RFC
        self.assertEqual(_ripemd160_pure(b"").hex(), "9c1185a5c5e9fc54612808977ee8f548b2258d31")
        self.assertEqual(_ripemd160_pure(b"abc").hex(), "8eb208f7e05d987a9b044a8e98c6b087f15a0bfc")

        # 2. FearGreedProvider sortuje dane chronologicznie (rows[-1] = najnowszy odczyt, nie sprzed 30 dni)
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "data": [
                {"timestamp": "1766448000", "value": "10", "value_classification": "Extreme Fear"},  # nowszy
                {"timestamp": "1763856000", "value": "75", "value_classification": "Greed"},         # starszy
            ]
        }
        with patch("agents.scraper.requests.get", return_value=fake_resp):
            fg_rows = FearGreedProvider(offline_mode=False).fetch_series(days=30)
            self.assertEqual(fg_rows[-1]["value"], 10.0)
            self.assertLess(fg_rows[0]["date_str"], fg_rows[-1]["date_str"])

        # 3. Odporność na all-NaN DataFrame, brak kolumny volume oraz +/-inf w VaR
        eng = AnalyticalEngine()
        all_nan_df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=5, tz="UTC"), "price": [np.nan] * 5})
        sig_nan = eng.analyze_asset("bitcoin", "BTC", all_nan_df)
        self.assertEqual(sig_nan.current_price, 0.0)
        intraday_no_vol = pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=24, freq="1h", tz="UTC"),
            "price": np.linspace(100.0, 105.0, 24),
        })
        self.assertGreater(eng.analyze_asset("bitcoin", "BTC", intraday_no_vol).current_price, 0.0)
        var_inf = compute_var_metrics(pd.Series([0.01, -0.02, np.inf, -np.inf, 0.03, -0.01, 0.02]))
        self.assertTrue(np.isfinite(var_inf["volatility_annual"]))

        # 4. Monotoniczna Blokada Ochronna podczas szoku GPR (brak martwej strefy dla tech=+0.05) + odporność na NaN
        dec = DecisionEngine()
        shock_macro = BehavioralMacroSnapshot(gpr_value=185.0, gpr_ma_30=100.0, gpr_spike_ratio=1.85, gpr_is_elevated=True)
        neg_cog = CognitiveSignals(coingecko_id="bitcoin", symbol="BTC", raw_sentiment=-0.45, gpr_adjusted_sentiment=-0.45)
        rec_mid = dec.evaluate_asset(
            tech=TechnicalSignals(coingecko_id="bitcoin", symbol="BTC", current_price=80000.0, technical_score=0.05),
            cog=neg_cog,
            macro=shock_macro,
            scope="PORTFOLIO",
        )
        self.assertTrue(rec_mid.protective_override)
        self.assertEqual(rec_mid.action, "SPRZEDAJ")

        rec_nan = dec.evaluate_asset(
            tech=TechnicalSignals(coingecko_id="bitcoin", symbol="BTC", current_price=80000.0, technical_score=float("nan")),
            cog=CognitiveSignals(coingecko_id="bitcoin", symbol="BTC", raw_sentiment=0.0, gpr_adjusted_sentiment=float("nan")),
            macro=BehavioralMacroSnapshot(),
            scope="PORTFOLIO",
        )
        self.assertTrue(np.isfinite(rec_nan.combined_score))
        self.assertTrue(np.isfinite(rec_nan.confidence))

    def test_persistent_cloud_profiles_lifecycle_wal_sync_and_isolation(self) -> None:
        from database.cloud_profiles import (
            CloudProfileManager,
            _LocalDirObjectStore,
            reset_profile_manager_for_tests,
        )

        store_dir = os.path.join(self.tmpdir.name, "gcs_sim_bucket")
        work_dir_1 = os.path.join(self.tmpdir.name, "container_1_tmp")
        work_dir_2 = os.path.join(self.tmpdir.name, "container_2_tmp")

        store = _LocalDirObjectStore(root_dir=store_dir)
        mgr1 = CloudProfileManager(store=store, work_dir=work_dir_1, max_profiles=2)
        reset_profile_manager_for_tests(mgr1)
        try:
            # 1. Walidacja loginu/hasła
            ok_bad_u, _, _ = mgr1.register_profile("ab", "sekret123")
            self.assertFalse(ok_bad_u)
            ok_bad_p, _, _ = mgr1.register_profile("piotr.test", "123")
            self.assertFalse(ok_bad_p)

            # 2. Stan w tymczasowej bazie Gościa przed rejestracją (portfel demo + Paper Trading)
            guest_db_path = os.path.join(self.tmpdir.name, "guest_session.db")
            guest_db = DatabaseManager(db_path=guest_db_path)
            guest_db.save_setting(
                "custom_demo_holdings",
                [{"coingecko_id": "bitcoin", "symbol": "BTC", "balance": 0.25, "avg_buy_price": 62000.0, "is_stablecoin": False}],
            )
            guest_db.add_paper_position(
                coingecko_id="ethereum", symbol="ETH", name="Ethereum",
                amount_usd=1500.0, quantity=0.5, entry_price=3000.0, entry_date="2026-01-10",
            )

            # 3. Rejestracja Profilu A z przeniesieniem sesji Gościa (WAL-safe snapshot -> bucket)
            ok_reg, _, info_a = mgr1.register_profile("Piotr_Test", "SilneHaslo1!", migrate_from_db_path=guest_db_path)
            self.assertTrue(ok_reg)
            self.assertIsNotNone(info_a)
            assert info_a is not None

            # Duplikat loginu (case-insensitive) jest blokowany
            ok_dup, _, _ = mgr1.register_profile("piotr_test", "InneHaslo99")
            self.assertFalse(ok_dup)

            # 4. Zapis dodatkowych danych przez DatabaseManager (auto-sync + batch_sync)
            db_a = DatabaseManager(db_path=info_a.local_db_path)
            with db_a.batch_sync():
                db_a.save_setting("active_watchlist", ["bitcoin", "ethereum", "solana"])
                db_a.add_paper_position(
                    coingecko_id="solana", symbol="SOL", name="Solana",
                    amount_usd=800.0, quantity=5.0, entry_price=160.0, entry_date="2026-02-01",
                )

            # 5. Profil B — pełna izolacja od Profilu A oraz limit max_profiles=2
            ok_b, _, info_b = mgr1.register_profile("anna.inv", "HasloAnny22")
            self.assertTrue(ok_b)
            assert info_b is not None
            db_b = DatabaseManager(db_path=info_b.local_db_path)
            db_b.save_setting("active_watchlist", ["bitcoin"])

            ok_c, err_c, _ = mgr1.register_profile("trzeci_user", "HasloTrzecie3")
            self.assertFalse(ok_c)
            self.assertIn("limit", err_c.lower())

            # 6. Symulacja całkowitego restartu kontenera Cloud Run (nowy pusty work_dir_2!)
            mgr2 = CloudProfileManager(store=store, work_dir=work_dir_2, max_profiles=2)
            reset_profile_manager_for_tests(mgr2)

            # Błędne hasło odrzucone
            ok_wrong, _, _ = mgr2.authenticate_profile("piotr_test", "ZleHaslo")
            self.assertFalse(ok_wrong)

            # Poprawne logowanie odtwarza 100% bazy Profilu A z magazynu
            ok_login_a, _, restored_a = mgr2.authenticate_profile("piotr_test", "SilneHaslo1!")
            self.assertTrue(ok_login_a)
            assert restored_a is not None
            restored_db_a = DatabaseManager(db_path=restored_a.local_db_path)
            self.assertEqual(restored_db_a.get_active_watchlist(), ["bitcoin", "ethereum", "solana"])
            papers_a = restored_db_a.get_paper_positions()
            self.assertEqual(len(papers_a), 2)
            self.assertEqual({p["symbol"] for p in papers_a}, {"ETH", "SOL"})
            saved_demo = restored_db_a.get_setting("custom_demo_holdings", [])
            self.assertEqual(len(saved_demo), 1)
            self.assertEqual(saved_demo[0]["symbol"], "BTC")

            # Profil B nie widzi żadnych danych Profilu A
            ok_login_b, _, restored_b = mgr2.authenticate_profile("anna.inv", "HasloAnny22")
            self.assertTrue(ok_login_b)
            assert restored_b is not None
            restored_db_b = DatabaseManager(db_path=restored_b.local_db_path)
            self.assertEqual(restored_db_b.get_active_watchlist(), ["bitcoin"])
            self.assertEqual(restored_db_b.get_paper_positions(), [])

            # 7. Zmiana hasła + eksport spójnej kopii .db
            ok_ch, _ = mgr2.change_password("piotr_test", "SilneHaslo1!", "NoweHaslo99!")
            self.assertTrue(ok_ch)
            self.assertFalse(mgr2.authenticate_profile("piotr_test", "SilneHaslo1!")[0])
            self.assertTrue(mgr2.authenticate_profile("piotr_test", "NoweHaslo99!")[0])
            exported = mgr2.export_db_snapshot_bytes(restored_a.local_db_path)
            self.assertIsNotNone(exported)
            assert exported is not None
            self.assertTrue(exported.startswith(b"SQLite format 3\x00"))
        finally:
            reset_profile_manager_for_tests(None)

    def test_personalized_recommendations_sizing_levels_and_pnl_context(self) -> None:
        from core.models import Recommendation
        from modules.cognitive import TemplateRationaleProvider

        provider = TemplateRationaleProvider()
        macro = BehavioralMacroSnapshot(
            fear_greed_value=26.0,
            fear_greed_label="Fear",
            gpr_value=118.0,
            gpr_ma_30=105.0,
            gpr_spike_ratio=1.12,
            gpr_is_elevated=False,
        )

        # 1. SPRZEDAJ z konkretnym udziałem, zakresem redukcji USD, Stop-Loss i poziomem SMA20
        rec_sell = Recommendation(
            coingecko_id="ethereum",
            symbol="ETH",
            scope="PORTFOLIO",
            action="SPRZEDAJ",
            confidence=0.78,
            combined_score=-0.36,
            technical_score=-0.42,
            sentiment_score=-0.28,
            fear_greed_value=26.0,
            gpr_value=118.0,
            gpr_spike_ratio=1.12,
            rule_triggered="BEARISH_CONSENSUS",
            current_price=2450.0,
        )
        rat_sell = provider.generate_rationale(
            recommendation=rec_sell,
            technical_details={
                "rsi": 34.2,
                "trend_direction": "DOWNTREND",
                "macd_signal": "BELOW_ZERO",
                "var_95_daily_pct": 4.1,
                "sma_short": 2610.0,
                "sma_long": 2790.0,
                "personal_context": {
                    "weight_pct": 32.0,
                    "value_usd": 4000.0,
                    "liquid_capital_usd": 1200.0,
                    "liquid_share_pct": 12.0,
                    "avg_buy_price": 3000.0,
                    "unrealized_pnl_pct": -18.3,
                    "sl_tp_trigger": "STOP_LOSS",
                    "sl_tp_threshold_pct": -15.0,
                },
            },
            cognitive_details={"top_headlines": []},
            macro_snapshot=macro,
        )
        self.assertIn("32% portfela", rat_sell)
        self.assertIn("$800–$1,400", rat_sell)
        self.assertIn("Stop-Loss (-18.3%", rat_sell)
        self.assertIn("SMA20 ($2,610)", rat_sell)

        # 2. KUP przy nadważeniu >=35% portfela zwraca uwagę na koncentrację HHI
        rec_buy = Recommendation(
            coingecko_id="bitcoin",
            symbol="BTC",
            scope="PORTFOLIO",
            action="KUP",
            confidence=0.72,
            combined_score=0.31,
            technical_score=0.38,
            sentiment_score=0.22,
            fear_greed_value=26.0,
            gpr_value=118.0,
            gpr_spike_ratio=1.12,
            rule_triggered="BULLISH_SIGNAL",
            current_price=88500.0,
        )
        rat_buy = provider.generate_rationale(
            recommendation=rec_buy,
            technical_details={
                "rsi": 57.5,
                "trend_direction": "UPTREND",
                "macd_signal": "ABOVE_ZERO",
                "var_95_daily_pct": 3.2,
                "sma_short": 86200.0,
                "sma_long": 83100.0,
                "personal_context": {
                    "weight_pct": 46.0,
                    "value_usd": 9200.0,
                    "liquid_capital_usd": 2000.0,
                    "liquid_share_pct": 10.0,
                },
            },
            cognitive_details={"top_headlines": []},
            macro_snapshot=macro,
        )
        self.assertIn("46% portfela", rat_buy)
        self.assertIn("HHI", rat_buy)
        self.assertIn("SMA20 ($86,200)", rat_buy)

    def test_cloud_report_job_scheduling_shared_extraction_and_idempotency(self) -> None:
        from datetime import datetime, timezone as dt_tz
        from cloud_report_job import resolve_report_slot, run_scheduled_reports_job
        from database.cloud_profiles import (
            CloudProfileManager,
            _LocalDirObjectStore,
            reset_profile_manager_for_tests,
        )

        # 1. Wyznaczanie slotu wg czasu polskiego
        self.assertEqual(resolve_report_slot("auto", datetime(2026, 1, 15, 7, 0, tzinfo=dt_tz.utc)), "morning")
        self.assertEqual(resolve_report_slot("auto", datetime(2026, 1, 15, 19, 0, tzinfo=dt_tz.utc)), "evening")

        store_dir = os.path.join(self.tmpdir.name, "job_store")
        work_dir = os.path.join(self.tmpdir.name, "job_work")
        store = _LocalDirObjectStore(root_dir=store_dir)
        mgr = CloudProfileManager(store=store, work_dir=work_dir, max_profiles=10)
        reset_profile_manager_for_tests(mgr)

        try:
            # 2. Pusty magazyn -> 0 wywołań ekstrakcji (bezkosztowe wyjście)
            empty_res = run_scheduled_reports_job(
                slot="morning", dry_run=True, offline_mode=True, historical_days=60, profile_manager=mgr
            )
            self.assertEqual(empty_res["eligible"], 0)
            self.assertEqual(empty_res["extraction_calls"], 0)

            # 3. Utworzenie 3 profili o różnych harmonogramach
            _, _, p_morn = mgr.register_profile("jan.rano", "HasloRano1!")
            _, _, p_both = mgr.register_profile("anna.oba", "HasloOba2!")
            _, _, p_off = mgr.register_profile("marek.off", "HasloOff3!")
            assert p_morn and p_both and p_off

            db_m = DatabaseManager(db_path=p_morn.local_db_path)
            db_m.save_setting("email_config", {"recipient": "jan@example.com", "auto_report_schedule": "morning"})
            db_m.save_setting("nlp_mode", "lexicon")
            db_m.save_setting("use_llm_rationale", False)

            db_b = DatabaseManager(db_path=p_both.local_db_path)
            db_b.save_setting("email_config", {"recipient": "anna@example.com", "auto_report_schedule": "both"})
            db_b.save_setting("nlp_mode", "lexicon")
            db_b.save_setting("use_llm_rationale", False)
            db_b.save_setting(
                "custom_demo_holdings",
                [
                    {"coingecko_id": "bitcoin", "symbol": "BTC", "balance": 0.2, "avg_buy_price": 65000.0, "is_stablecoin": False},
                    {"coingecko_id": "tether", "symbol": "USDT", "balance": 3000.0, "avg_buy_price": 1.0, "is_stablecoin": True},
                ],
            )

            db_o = DatabaseManager(db_path=p_off.local_db_path)
            db_o.save_setting("email_config", {"recipient": "marek@example.com", "auto_report_schedule": "off"})

            # 4. Okno wieczorne: kwalifikuje się tylko anna.oba (1 ekstrakcja, 1 raport)
            eve_res = run_scheduled_reports_job(
                slot="evening", dry_run=True, offline_mode=True, historical_days=60, profile_manager=mgr
            )
            self.assertEqual(eve_res["slot"], "evening")
            self.assertEqual(eve_res["eligible"], 1)
            self.assertEqual(eve_res["extraction_calls"], 1)
            self.assertEqual(eve_res["archived_only"], 1)
            self.assertEqual(eve_res["details"][0]["username"], "anna.oba")
            self.assertTrue(eve_res["details"][0]["synced"])

            # 5. Okno poranne: kwalifikują się jan.rano + anna.oba przy JEDNEJ wspólnej ekstrakcji!
            morn_res = run_scheduled_reports_job(
                slot="morning", dry_run=True, offline_mode=True, historical_days=60, profile_manager=mgr
            )
            self.assertEqual(morn_res["eligible"], 2)
            self.assertEqual(morn_res["extraction_calls"], 1)
            self.assertEqual({d["username"] for d in morn_res["details"]}, {"jan.rano", "anna.oba"})

            # Sprawdź, czy raporty zostały utrwalone w magazynie profilu (po świeżym pobraniu)
            verify_path = os.path.join(self.tmpdir.name, "verify_jan.db")
            self.assertTrue(mgr.download_profile_to_path(p_morn.profile_id, verify_path))
            v_db = DatabaseManager(db_path=verify_path)
            v_reps = v_db.get_reports(limit=5)
            self.assertGreaterEqual(len(v_reps), 1)
            self.assertEqual(v_reps[0]["report_type"], "SCHEDULED")
            self.assertIn("SMA20", v_reps[0]["text_body"])

            # 6. Ochrona idempotentności: po oznaczeniu raportu jako SENT ponowny przebieg w ciągu 4h pomija profil
            v_db.save_report(
                report_type="SCHEDULED",
                subject="Test sent",
                html_body="<p>ok</p>",
                text_body="ok",
                delivery_status="SENT | EmailSMTP: wysłano",
            )
            mgr.sync_db_path(verify_path)
            idem_res = run_scheduled_reports_job(
                slot="morning", dry_run=True, offline_mode=True, historical_days=60, profile_manager=mgr
            )
            self.assertEqual(idem_res["eligible"], 1)
            self.assertEqual(idem_res["details"][0]["username"], "anna.oba")
            skipped_reasons = {s["username"]: s["reason"] for s in idem_res["skipped"]}
            self.assertEqual(skipped_reasons.get("jan.rano"), "already_sent_recently")
            self.assertEqual(skipped_reasons.get("marek.off"), "schedule_off")
        finally:
            reset_profile_manager_for_tests(None)


if __name__ == "__main__":
    unittest.main()
