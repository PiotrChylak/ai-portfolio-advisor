"""
Silnik agregujący i matryca decyzyjna Agenta AI (Rozdz. 2.4).
Łączy:
- sygnały ilościowe (SMA/EMA, RSI, MACD, VaR) z Modułu Analitycznego,
- ważony sentyment NLP skorygowany o indeks GPR z Modułu Kognitywnego,
- wskaźnik behawioralny Crypto Fear & Greed Index,
implementując reguły:
  1) Silne Potwierdzenie (Strong Confirmation -> KUP / SILNE KUP),
  2) Blokada Behawioralna / Ochronna (Protective Override -> WSTRZYMAJ SIĘ / SPRZEDAJ),
  3) Ochrona i dywersyfikacja portfela (Safe-Haven / Risk Breach).
"""

from __future__ import annotations

import numpy as np

from config import SAFE_HAVEN_ASSETS
from core.interfaces import RationaleProvider
from core.models import (
    BehavioralMacroSnapshot,
    CognitiveSignals,
    DecisionConfig,
    PortfolioRiskSummary,
    Recommendation,
    TechnicalSignals,
)
from modules.cognitive import GeminiRationaleProvider, TemplateRationaleProvider


class DecisionEngine:
    """Konfigurowalna matryca decyzyjna wspierająca paradygmat Human-in-the-Loop."""

    def __init__(
        self,
        config: DecisionConfig | None = None,
        rationale_provider: RationaleProvider | None = None,
        use_llm_rationale: bool = False,
    ):
        self.config = config or DecisionConfig()
        if rationale_provider is not None:
            self.rationale_provider = rationale_provider
        else:
            self.rationale_provider = GeminiRationaleProvider() if use_llm_rationale else TemplateRationaleProvider()

    def evaluate_asset(
        self,
        tech: TechnicalSignals,
        cog: CognitiveSignals,
        macro: BehavioralMacroSnapshot,
        scope: str = "MARKET",
        portfolio_risk: PortfolioRiskSummary | None = None,
    ) -> Recommendation:
        """Wyznacza rekomendację inwestycyjną dla pojedynczego aktywa wraz z uzasadnieniem."""
        cfg = self.config

        # Normalizacja wag konfiguracji (z ochroną przed ujemnymi wagami oraz NaN)
        wt_raw = max(0.0, float(cfg.weight_technical) if np.isfinite(cfg.weight_technical) else 0.5)
        ws_raw = max(0.0, float(cfg.weight_sentiment) if np.isfinite(cfg.weight_sentiment) else 0.35)
        wf_raw = max(0.0, float(cfg.weight_fear_greed) if np.isfinite(cfg.weight_fear_greed) else 0.15)
        w_sum = max(1e-6, wt_raw + ws_raw + wf_raw)
        w_tech = wt_raw / w_sum
        w_sent = ws_raw / w_sum
        w_fg = wf_raw / w_sum

        tech_score = float(tech.technical_score) if np.isfinite(tech.technical_score) else 0.0
        sent_score = float(cog.gpr_adjusted_sentiment) if np.isfinite(cog.gpr_adjusted_sentiment) else 0.0
        fg_val = float(macro.fear_greed_value) if np.isfinite(macro.fear_greed_value) else 50.0

        # Behawioralna korekta Fear & Greed (kontrariańska dla skrajnych stanów emocjonalnych tłumu)
        fg_score = self._fear_greed_modifier(fg_val, cfg)

        combined_score = float(
            np.clip(
                w_tech * tech_score + w_sent * sent_score + w_fg * fg_score,
                -1.0,
                1.0,
            )
        )
        if not np.isfinite(combined_score):
            combined_score = 0.0

        protective_override = False
        rule_triggered = "STANDARD"
        action = "TRZYMAJ"

        # 0. Specjalna ścieżka dla aktywów bezpiecznej przystani (USDT, USDC, PAXG)
        if tech.coingecko_id in SAFE_HAVEN_ASSETS:
            if macro.gpr_is_elevated or (portfolio_risk and portfolio_risk.diversification_alert):
                action = "KUP" if scope != "PORTFOLIO" else "TRZYMAJ"
                rule_triggered = "SAFE_HAVEN_ROTATION"
                combined_score = max(combined_score, 0.35)
            else:
                action = "TRZYMAJ"
                rule_triggered = "SAFE_HAVEN_BUFFER"

        # 1. BLOKADA BEHAWIORALNA / OCHRONNA (Rozdz. 2.4)
        # Gdy technika wskazuje na wzrosty, ale NLP/GPR wykrywa silne negatywne ryzyko makro/geopolityczne
        elif self._should_trigger_protective_override(tech, cog, macro, cfg):
            protective_override = True
            rule_triggered = "PROTECTIVE_OVERRIDE"
            severe_shock = (
                cog.gpr_adjusted_sentiment <= cfg.protective_sentiment_max * 1.45
                or macro.gpr_spike_ratio >= cfg.protective_gpr_ratio * 1.15
            )
            if scope == "PORTFOLIO" and severe_shock:
                action = "SPRZEDAJ"
            else:
                action = "WSTRZYMAJ SIĘ"
            combined_score = min(combined_score, -0.35 if action == "SPRZEDAJ" else -0.15)

        # 2. SILNE POTWIERDZENIE (Rozdz. 2.4)
        elif (
            tech.technical_score >= 0.20
            and cog.gpr_adjusted_sentiment >= 0.12
            and not macro.gpr_is_elevated
            and macro.fear_greed_value < cfg.fear_greed_extreme_greed
        ):
            rule_triggered = "STRONG_CONFIRMATION"
            action = "SILNE KUP" if combined_score >= cfg.strong_buy_threshold else "KUP"

        # 3. KONSENSUS NIEDŹWIEDZI
        elif combined_score <= cfg.sell_threshold or (
            tech.technical_score <= -0.25 and cog.gpr_adjusted_sentiment <= -0.15
        ):
            rule_triggered = "BEARISH_CONSENSUS"
            action = "SPRZEDAJ" if scope == "PORTFOLIO" else "WSTRZYMAJ SIĘ"

        # 4. STANDARDOWE PROGI MATRYCY
        elif combined_score >= cfg.strong_buy_threshold and not macro.gpr_is_elevated:
            action = "SILNE KUP"
            rule_triggered = "STRONG_SIGNAL"
        elif combined_score >= cfg.buy_threshold and not macro.gpr_is_elevated:
            action = "KUP"
            rule_triggered = "BULLISH_SIGNAL"
        elif macro.fear_greed_value >= cfg.fear_greed_extreme_greed and scope != "PORTFOLIO":
            action = "WSTRZYMAJ SIĘ"
            rule_triggered = "EXTREME_GREED_CAUTION"
        else:
            action = "TRZYMAJ" if scope == "PORTFOLIO" else "WSTRZYMAJ SIĘ"
            rule_triggered = "NEUTRAL"

        # Pewność sygnału (0.35 - 0.95) na podstawie zgodności składowych oraz liczby wiadomości
        agreement = 1.0 - abs(tech_score - sent_score) / 2.0
        strength = abs(combined_score)
        news_factor = min(1.0, cog.news_count / 5.0) * 0.12
        confidence = float(np.clip(0.35 + 0.35 * strength + 0.20 * agreement + news_factor, 0.35, 0.95))
        if not np.isfinite(confidence):
            confidence = 0.50
        if protective_override:
            confidence = max(confidence, 0.80)

        rec = Recommendation(
            coingecko_id=tech.coingecko_id,
            symbol=tech.symbol,
            scope=scope,
            action=action,
            confidence=round(confidence, 2),
            combined_score=round(combined_score, 4),
            technical_score=round(tech_score, 4),
            sentiment_score=round(sent_score, 4),
            fear_greed_value=round(fg_val, 1),
            gpr_value=round(float(macro.gpr_value) if np.isfinite(macro.gpr_value) else 100.0, 1),
            gpr_spike_ratio=round(float(macro.gpr_spike_ratio) if np.isfinite(macro.gpr_spike_ratio) else 1.0, 3),
            protective_override=protective_override,
            rule_triggered=rule_triggered,
            current_price=float(tech.current_price) if np.isfinite(tech.current_price) else 0.0,
        )

        rec.rationale = self.rationale_provider.generate_rationale(
            recommendation=rec,
            technical_details=tech.to_dict(),
            cognitive_details=cog.to_dict(),
            macro_snapshot=macro,
        )
        return rec

    @staticmethod
    def _should_trigger_protective_override(
        tech: TechnicalSignals,
        cog: CognitiveSignals,
        macro: BehavioralMacroSnapshot,
        cfg: DecisionConfig,
    ) -> bool:
        """
        Sprawdza warunek Blokady Ochronnej (Protective Override):
        1) Klasyczna rozbieżność: technika pozostaje wzrostowa (>= protective_tech_min),
           ale sentyment NLP spada poniżej progu ochronnego lub wybija GPR przy negatywnym tonie.
        2) Monotoniczna ciągłość w czasie potwierdzonego szoku geopolitycznego (GPR >= próg i silnie
           negatywny NLP): eliminuje martwą strefę między `protective_tech_min` a konsensusem spadkowym,
           aby słabnąca technika w trakcie kryzysu nigdy nie osłabiała ochrony z SPRZEDAJ na TRZYMAJ.
        """
        t_sc = float(tech.technical_score) if np.isfinite(tech.technical_score) else 0.0
        s_sc = float(cog.gpr_adjusted_sentiment) if np.isfinite(cog.gpr_adjusted_sentiment) else 0.0
        if macro.gpr_spike_ratio >= cfg.protective_gpr_ratio and s_sc <= cfg.protective_sentiment_max and t_sc > -0.25:
            return True
        if t_sc < cfg.protective_tech_min:
            return False
        if s_sc <= cfg.protective_sentiment_max:
            return True
        if macro.gpr_spike_ratio >= cfg.protective_gpr_ratio and cog.raw_sentiment < -0.08:
            return True
        return False

    @staticmethod
    def _fear_greed_modifier(fg_value: float, cfg: DecisionConfig) -> float:
        """
        Przekłada Crypto Fear & Greed Index (0-100) na łagodny czynnik kontrariański [-0.5, +0.5]:
        ekstremalna chciwość ostrzega przed przegrzaniem rynku, ekstremalny strach przed wyprzedaniem.
        """
        if fg_value >= cfg.fear_greed_extreme_greed:
            return -0.50
        if fg_value <= cfg.fear_greed_extreme_fear:
            return 0.40
        # Liniowe wygładzenie w strefie neutralnej
        return round(float((50.0 - fg_value) / 100.0), 3)
