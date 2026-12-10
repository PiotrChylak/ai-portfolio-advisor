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

        # Normalizacja wag konfiguracji
        w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
        w_tech = cfg.weight_technical / w_sum
        w_sent = cfg.weight_sentiment / w_sum
        w_fg = cfg.weight_fear_greed / w_sum

        # Behawioralna korekta Fear & Greed (kontrariańska dla skrajnych stanów emocjonalnych tłumu)
        fg_score = self._fear_greed_modifier(macro.fear_greed_value, cfg)

        combined_score = float(
            np.clip(
                w_tech * tech.technical_score + w_sent * cog.gpr_adjusted_sentiment + w_fg * fg_score,
                -1.0,
                1.0,
            )
        )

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
        agreement = 1.0 - abs(tech.technical_score - cog.gpr_adjusted_sentiment) / 2.0
        strength = abs(combined_score)
        news_factor = min(1.0, cog.news_count / 5.0) * 0.12
        confidence = float(np.clip(0.35 + 0.35 * strength + 0.20 * agreement + news_factor, 0.35, 0.95))
        if protective_override:
            confidence = max(confidence, 0.80)

        rec = Recommendation(
            coingecko_id=tech.coingecko_id,
            symbol=tech.symbol,
            scope=scope,
            action=action,
            confidence=round(confidence, 2),
            combined_score=round(combined_score, 4),
            technical_score=round(tech.technical_score, 4),
            sentiment_score=round(cog.gpr_adjusted_sentiment, 4),
            fear_greed_value=round(macro.fear_greed_value, 1),
            gpr_value=round(macro.gpr_value, 1),
            gpr_spike_ratio=round(macro.gpr_spike_ratio, 3),
            protective_override=protective_override,
            rule_triggered=rule_triggered,
            current_price=tech.current_price,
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
        Sprawdza warunek rozbieżności:
        wskaźniki techniczne nadal są wzrostowe, ale moduł NLP lub skok GPR wskazuje ryzyko systemowe.
        """
        if tech.technical_score < cfg.protective_tech_min:
            return False
        if cog.gpr_adjusted_sentiment <= cfg.protective_sentiment_max:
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
