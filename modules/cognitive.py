"""
Moduł kognitywny / NLP (Rozdz. 2.3):
- Wymienna architektura dostawców sentymentu (SentimentProvider):
  1. LexiconSentimentAnalyzer (szybki, deterministyczny, działa offline, EN + PL + geopolityka)
  2. FinBERTSentimentAnalyzer (lokalny ProsusAI/finbert przez transformers/torch z bezpiecznym fallbackiem)
  3. GeminiSentimentAnalyzer (opcjonalne API Google Gemini przez .env)
- Mechanizm ważenia sentymentu Indeksem Ryzyka Geopolitycznego (GPR, Caldara & Iacoviello, 2022):
  gdy dzienny GPR gwałtownie przekracza swoją średnią kroczącą, negatywny sentyment otrzymuje wyższą wagę.
- Generator czytelnych uzasadnień decyzji w języku polskim (szablonowy + opcjonalny Gemini LLM).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from typing import Any

import requests

from config import (
    ASSET_METADATA,
    FINBERT_ALLOW_DOWNLOAD,
    FINBERT_MODEL_NAME,
    GEMINI_API_KEY,
    GEMINI_MODEL_NAME,
    GPR_SPIKE_THRESHOLD,
    NLP_PROVIDER,
    get_gemini_api_key,
)
from core.interfaces import RationaleProvider, SentimentProvider
from core.models import (
    BehavioralMacroSnapshot,
    CognitiveSignals,
    NewsItem,
    Recommendation,
)


# ==============================================================================
# 1. SŁOWNIKI FINANSOWO-GEOPOLITYCZNE (DO SZYBKIEJ ANALIZY I WYKRYWANIA GPR)
# ==============================================================================
POSITIVE_TERMS: dict[str, float] = {
    "bullish": 0.85, "rally": 0.75, "surge": 0.80, "soar": 0.80, "breakout": 0.70,
    "adoption": 0.70, "approval": 0.80, "approved": 0.80, "etf inflow": 0.85, "inflows": 0.65,
    "institutional": 0.50, "partnership": 0.60, "upgrade": 0.55, "milestone": 0.55,
    "growth": 0.50, "recovery": 0.55, "rebound": 0.55, "rate cut": 0.75, "stimulus": 0.60,
    "dovish": 0.60, "ceasefire": 0.70, "truce": 0.65, "trade deal": 0.75, "easing": 0.55,
    "record high": 0.80, "all-time high": 0.80, "accumulation": 0.60, "optimism": 0.55,
    "wzrost": 0.55, "hossa": 0.80, "rekord": 0.65, "adopcja": 0.65, "obniżka stóp": 0.70,
    "porozumienie": 0.60, "zatwierdzenie": 0.75, "napływ kapitału": 0.75,
}

NEGATIVE_TERMS: dict[str, float] = {
    "bearish": -0.85, "crash": -0.95, "plunge": -0.85, "slump": -0.75, "sell-off": -0.80,
    "selloff": -0.80, "collapse": -0.95, "bankruptcy": -0.95, "insolvent": -0.95,
    "hack": -0.90, "hacked": -0.90, "exploit": -0.85, "breach": -0.80, "fraud": -0.90,
    "lawsuit": -0.75, "sec sues": -0.85, "ban": -0.85, "crackdown": -0.85, "outflows": -0.65,
    "liquidation": -0.80, "liquidations": -0.80, "tariff": -0.80, "tariffs": -0.85,
    "trade war": -0.90, "sanctions": -0.80, "war": -0.85, "escalation": -0.80,
    "conflict": -0.75, "missile": -0.85, "airstrike": -0.85, "recession": -0.80,
    "inflation surge": -0.75, "rate hike": -0.75, "hawkish": -0.65, "panic": -0.85,
    "fear": -0.60, "warning": -0.55, "uncertainty": -0.50, "default": -0.85,
    "spadek": -0.55, "krach": -0.95, "bessa": -0.80, "cła": -0.85, "wojna handlowa": -0.90,
    "sankcje": -0.80, "konflikt": -0.75, "eskalacja": -0.80, "włamanie": -0.85, "zakaz": -0.80,
}

GEOPOLITICAL_TERMS = (
    "tariff", "tariffs", "trade war", "sanction", "sanctions", "war", "military strike",
    "armed conflict", "escalation", "missile", "airstrike", "nato", "geopolitical", "embargo",
    "central bank", "federal reserve", "ecb", "sec", "cła", "sankcje",
    "wojna", "konflikt zbrojny", "eskalacja", "geopolityka", "regulacje",
)

NEGATIONS = {"not", "no", "never", "without", "unlikely", "denied", "nie", "bez", "brak"}
INTENSIFIERS = {"massive", "sharp", "severe", "emergency", "shock", "sudden", "extreme", "gwałtowny", "pilne"}


def _contains_whole_phrase(text_low: str, phrase: str) -> bool:
    """Dopasowanie z granicami wyrazów (\b), aby 'ban' nie łapało 'Bank', 'war' -> 'warns', 'sec' -> 'secret'."""
    return bool(re.search(rf"(?<![a-ząćęłńóśźż0-9]){re.escape(phrase)}(?![a-ząćęłńóśźż0-9])", text_low))


def detect_geopolitical_context(text: str) -> bool:
    low = (text or "").lower()
    return any(_contains_whole_phrase(low, term) for term in GEOPOLITICAL_TERMS)


def tag_assets_from_text(text: str, tracked_ids: list[str] | None = None) -> list[str]:
    """Przypisuje wiadomości do konkretnych aktywów (coingecko_id) oraz tagów MACRO / GEOPOLITICS."""
    low = (text or "").lower()
    tags: list[str] = []
    candidates = tracked_ids or list(ASSET_METADATA.keys())
    for cid in candidates:
        meta = ASSET_METADATA.get(cid, {})
        keywords = meta.get("keywords", [cid])
        for kw in keywords:
            if len(kw) <= 3:
                if re.search(rf"\b{re.escape(kw)}\b", low):
                    tags.append(cid)
                    break
            elif kw in low:
                tags.append(cid)
                break

    if detect_geopolitical_context(low):
        tags.append("GEOPOLITICS")
    if not tags or any(k in low for k in ("crypto", "market", "fed", "inflation", "economy", "macro", "rynek", "krypto")):
        if "MACRO" not in tags:
            tags.append("MACRO")

    return list(dict.fromkeys(tags))


# ==============================================================================
# 2. DOSTAWCY SENTYMENTU (PLUGGABLE SENTIMENT PROVIDERS)
# ==============================================================================
class LexiconSentimentAnalyzer(SentimentProvider):
    """
    Szybki, deterministyczny analizator sentymentu dla tekstów finansowych, krypto i geopolitycznych.
    Działa natychmiast bez pobierania dużych modeli i stanowi niezawodny fallback offline.
    """

    @property
    def engine_name(self) -> str:
        return "lexicon"

    def score_text(self, text: str) -> tuple[float, str]:
        if not text or not text.strip():
            return 0.0, "NEUTRAL"
        low = text.lower()
        tokens = re.findall(r"[a-ząćęłńóśźż0-9\-]+", low)

        hits: list[float] = []
        # Dopasowania całych wyrazów/fraz (granice słów zapobiegają błędom typu 'ban' w 'Bank', 'war' w 'warns')
        for phrase, weight in POSITIVE_TERMS.items():
            if _contains_whole_phrase(low, phrase):
                w = weight
                if self._has_preceding_negation(low, phrase):
                    w = -w * 0.7
                hits.append(w)

        for phrase, weight in NEGATIVE_TERMS.items():
            if _contains_whole_phrase(low, phrase):
                w = weight
                if self._has_preceding_negation(low, phrase):
                    w = -w * 0.5
                hits.append(w)

        if not hits:
            return 0.0, "NEUTRAL"

        raw = sum(hits) / math.sqrt(len(hits))
        if any(tok in INTENSIFIERS for tok in tokens):
            raw *= 1.18

        score = float(max(-1.0, min(1.0, raw)))
        label = "POSITIVE" if score >= 0.12 else ("NEGATIVE" if score <= -0.12 else "NEUTRAL")
        return round(score, 4), label

    @staticmethod
    def _has_preceding_negation(text_low: str, phrase: str) -> bool:
        idx = text_low.find(phrase)
        if idx <= 0:
            return False
        prefix_words = re.findall(r"[a-ząćęłńóśźż]+", text_low[max(0, idx - 24):idx])
        return any(w in NEGATIONS for w in prefix_words[-3:])


class FinBERTSentimentAnalyzer(SentimentProvider):
    """
    Specjalistyczny model finansowy FinBERT (Araci, 2019; ProsusAI/finbert).
    Ładowany leniwie (lazy-load). Jeśli model nie jest pobrany lokalnie i FINBERT_ALLOW_DOWNLOAD=False,
    bezpiecznie przełącza się na LexiconSentimentAnalyzer, nie blokując uruchomienia aplikacji.
    """

    _cached_pipeline: Any = None
    _init_attempted: bool = False
    _init_error: str = ""

    def __init__(self, model_name: str = FINBERT_MODEL_NAME, allow_download: bool = FINBERT_ALLOW_DOWNLOAD):
        self.model_name = model_name
        self.allow_download = allow_download
        self._fallback = LexiconSentimentAnalyzer()

    @property
    def engine_name(self) -> str:
        return "finbert" if FinBERTSentimentAnalyzer._cached_pipeline is not None else "lexicon (finbert-fallback)"

    def _is_model_cached_locally(self) -> bool:
        """Szybkie (<1ms) sprawdzenie cache HuggingFace przed kosztownym importem PyTorch/Transformers."""
        import os

        hf_home = os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
        hub_dir = os.getenv("HUGGINGFACE_HUB_CACHE") or os.path.join(hf_home, "hub")
        folder_name = "models--" + self.model_name.replace("/", "--")
        snapshots_dir = os.path.join(hub_dir, folder_name, "snapshots")
        return os.path.isdir(snapshots_dir) and bool(os.listdir(snapshots_dir))

    def _ensure_loaded(self) -> bool:
        if FinBERTSentimentAnalyzer._cached_pipeline is not None:
            return True
        if FinBERTSentimentAnalyzer._init_attempted and not self.allow_download:
            return False

        # Nie importuj ciężkiego PyTorch, jeśli model nie jest jeszcze pobrany lokalnie i pobieranie jest wyłączone
        if not self.allow_download and not self._is_model_cached_locally():
            FinBERTSentimentAnalyzer._init_attempted = True
            FinBERTSentimentAnalyzer._init_error = "Model FinBERT nie znajduje się w lokalnym cache."
            return False

        FinBERTSentimentAnalyzer._init_attempted = True
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            local_only = not self.allow_download
            tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=local_only)
            model = AutoModelForSequenceClassification.from_pretrained(self.model_name, local_files_only=local_only)
            FinBERTSentimentAnalyzer._cached_pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                top_k=None,
                truncation=True,
                max_length=256,
            )
            FinBERTSentimentAnalyzer._init_error = ""
            return True
        except Exception as exc:
            FinBERTSentimentAnalyzer._init_error = str(exc)
            return False

    def score_text(self, text: str) -> tuple[float, str]:
        if not text or not text.strip():
            return 0.0, "NEUTRAL"
        if not self._ensure_loaded():
            return self._fallback.score_text(text)

        try:
            outputs = FinBERTSentimentAnalyzer._cached_pipeline(text[:512])
            scores_list = outputs[0] if outputs and isinstance(outputs[0], list) else outputs
            probs = {item["label"].lower(): float(item["score"]) for item in scores_list}
            score = probs.get("positive", 0.0) - probs.get("negative", 0.0)
            score = float(max(-1.0, min(1.0, score)))
            label = "POSITIVE" if score >= 0.12 else ("NEGATIVE" if score <= -0.12 else "NEUTRAL")
            return round(score, 4), label
        except Exception:
            return self._fallback.score_text(text)


class GeminiSentimentAnalyzer(SentimentProvider):
    """
    Opcjonalny analizator sentymentu oparty na Google Gemini API (klucz w .env).
    W przypadku braku klucza lub błędu sieci bezpiecznie przechodzi na analizator leksykonowy.
    """

    def __init__(self, api_key: str | None = None, model_name: str = GEMINI_MODEL_NAME):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name
        self._fallback = LexiconSentimentAnalyzer()

    @property
    def engine_name(self) -> str:
        return f"gemini ({self.model_name})" if self.api_key else "lexicon (brak GEMINI_API_KEY)"

    def score_text(self, text: str) -> tuple[float, str]:
        if not self.api_key or not text.strip():
            return self._fallback.score_text(text)

        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        prompt = (
            "Oceń wydźwięk rynkowy poniższej wiadomości dla rynku kryptowalut i makroekonomii. "
            "Zwróć WYŁĄCZNIE poprawny JSON w formacie: "
            '{"score": <liczba od -1.0 do 1.0>, "label": "POSITIVE"|"NEGATIVE"|"NEUTRAL"}.\n\n'
            f"Tekst: {text[:600]}"
        )
        try:
            resp = requests.post(
                endpoint,
                headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "responseMimeType": "application/json",
                        "thinkingConfig": {"thinkingBudget": 0},
                    },
                },
                timeout=15,
            )
            resp.raise_for_status()
            body = resp.json()
            raw_text = body["candidates"][0]["content"]["parts"][0]["text"]
            match = re.search(r"\{.*\}", raw_text, re.DOTALL)
            if match:
                parsed = json.loads(match.group(0))
                score = float(max(-1.0, min(1.0, float(parsed.get("score", 0.0)))))
                label = str(parsed.get("label", "NEUTRAL")).upper()
                if label not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
                    label = "POSITIVE" if score >= 0.12 else ("NEGATIVE" if score <= -0.12 else "NEUTRAL")
                return round(score, 4), label
        except Exception:
            pass
        return self._fallback.score_text(text)


def build_sentiment_provider(mode: str | None = None, allow_finbert_download: bool = FINBERT_ALLOW_DOWNLOAD) -> SentimentProvider:
    """Fabryka dostawców NLP umożliwiająca łatwą zmianę silnika z UI lub .env."""
    selected = (mode or NLP_PROVIDER or "auto").lower().strip()
    if selected == "lexicon":
        return LexiconSentimentAnalyzer()
    if selected == "finbert":
        return FinBERTSentimentAnalyzer(allow_download=allow_finbert_download)
    if selected == "gemini":
        return GeminiSentimentAnalyzer()
    # Tryb 'auto': preferuje lokalnie dostępnego FinBERTa, w przeciwnym razie szybki leksykon
    fb = FinBERTSentimentAnalyzer(allow_download=allow_finbert_download)
    if fb._ensure_loaded():
        return fb
    return LexiconSentimentAnalyzer()


# ==============================================================================
# 3. MECHANIZM WAŻENIA GEOPOLITYCZNEGO (GPR WEIGHTING ENGINE - Rozdz. 2.3.2)
# ==============================================================================
class GPRWeightingEngine:
    """
    Zestawia lokalny sentyment NLP z dziennym Indeksem Ryzyka Geopolitycznego (GPR).
    Gdy wskaźnik GPR przekracza swoją średnią kroczącą powyżej progu, system automatycznie
    zaostrza wagę negatywnego sentymentu, wzmacniając ochronę portfela przed szokami makro.
    """

    def __init__(self, spike_threshold: float = GPR_SPIKE_THRESHOLD):
        self.spike_threshold = spike_threshold

    def compute_multiplier(self, gpr_value: float, gpr_ma_30: float) -> tuple[float, float, bool]:
        """Zwraca (gpr_spike_ratio, negative_multiplier, is_elevated)."""
        base = gpr_ma_30 if gpr_ma_30 and gpr_ma_30 > 0 else 100.0
        ratio = gpr_value / base
        is_elevated = ratio >= self.spike_threshold
        if is_elevated:
            # Progresywne wzmocnienie negatywnego sentymentu (od ~1.35x do maks. 1.85x)
            multiplier = 1.0 + min(0.85, (ratio - 1.0) * 1.4)
        else:
            multiplier = 1.0
        return round(ratio, 3), round(multiplier, 3), is_elevated

    def adjust_score(self, raw_score: float, gpr_multiplier: float, is_geopolitical: bool = False) -> float:
        """Wzmacnia negatywny wydźwięk podczas eskalacji ryzyka geopolitycznego."""
        if raw_score < 0:
            geo_boost = 1.15 if (is_geopolitical and gpr_multiplier > 1.0) else 1.0
            adjusted = raw_score * gpr_multiplier * geo_boost
            return round(float(max(-1.0, adjusted)), 4)
        # W okresie szoku geopolitycznego delikatnie tonuje przesadny optymizm
        if gpr_multiplier > 1.15 and raw_score > 0:
            return round(float(raw_score / math.sqrt(gpr_multiplier)), 4)
        return round(float(raw_score), 4)


# ==============================================================================
# 4. GŁÓWNY ANALIZATOR KOGNITYWNY (AGREGACJA SENTYMENTU PER AKTYWO)
# ==============================================================================
class CognitiveAnalyzer:
    """Przetwarza wiadomości przez silnik NLP i wyznacza ważony sentyment z korektą GPR."""

    def __init__(
        self,
        sentiment_provider: SentimentProvider | None = None,
        gpr_engine: GPRWeightingEngine | None = None,
    ):
        self.sentiment_provider = sentiment_provider or build_sentiment_provider()
        self.gpr_engine = gpr_engine or GPRWeightingEngine()

    def score_news_batch(
        self,
        items: list[NewsItem],
        macro: BehavioralMacroSnapshot,
    ) -> list[NewsItem]:
        """Wzbogaca listę wiadomości o wynik NLP oraz wynik skorygowany o indeks GPR."""
        _, gpr_mult, _ = self.gpr_engine.compute_multiplier(macro.gpr_value, macro.gpr_ma_30)
        for item in items:
            full_text = f"{item.title}. {item.summary}".strip()
            item.is_geopolitical = item.is_geopolitical or detect_geopolitical_context(full_text)
            if not item.asset_tags:
                item.asset_tags = tag_assets_from_text(full_text)

            raw_score, label = self.sentiment_provider.score_text(full_text)
            item.sentiment_score = raw_score
            item.sentiment_label = label
            item.gpr_adjusted_score = self.gpr_engine.adjust_score(raw_score, gpr_mult, item.is_geopolitical)
            item.nlp_engine = self.sentiment_provider.engine_name
        return items

    def aggregate_for_asset(
        self,
        coingecko_id: str,
        symbol: str,
        scored_news: list[NewsItem],
        macro: BehavioralMacroSnapshot,
    ) -> CognitiveSignals:
        """Wylicza średni ważony sentyment (świeżość × rzetelność źródła × trafność × GPR)."""
        _, gpr_mult, gpr_elevated = self.gpr_engine.compute_multiplier(macro.gpr_value, macro.gpr_ma_30)
        now = datetime.now(timezone.utc)

        relevant: list[tuple[NewsItem, float]] = []
        for item in scored_news:
            is_direct = coingecko_id in item.asset_tags
            is_macro = "MACRO" in item.asset_tags or "GEOPOLITICS" in item.asset_tags
            if not (is_direct or is_macro):
                continue

            specificity = 1.0 if is_direct else (0.70 if item.is_geopolitical else 0.45)
            recency_weight = self._recency_weight(item.published_at, now)
            total_w = specificity * recency_weight * max(0.4, item.source_reliability)
            relevant.append((item, total_w))

        if not relevant:
            return CognitiveSignals(
                coingecko_id=coingecko_id,
                symbol=symbol,
                gpr_multiplier=gpr_mult,
                geopolitical_shock=gpr_elevated,
                nlp_engine=self.sentiment_provider.engine_name,
            )

        weight_sum = sum(w for _, w in relevant)
        raw_avg = sum(item.sentiment_score * w for item, w in relevant) / weight_sum
        adj_avg = sum(item.gpr_adjusted_score * w for item, w in relevant) / weight_sum
        neg_count = sum(1 for item, _ in relevant if item.sentiment_score <= -0.12)

        # Najważniejsze nagłówki (posortowane wg siły wpływu)
        ranked = sorted(relevant, key=lambda pair: abs(pair[0].gpr_adjusted_score) * pair[1], reverse=True)
        top_headlines = [
            {
                "title": it.title,
                "source": it.source,
                "source_type": it.source_type,
                "url": it.url,
                "sentiment": it.sentiment_score,
                "gpr_adjusted": it.gpr_adjusted_score,
                "published_at": it.published_at,
            }
            for it, _ in ranked[:4]
        ]

        return CognitiveSignals(
            coingecko_id=coingecko_id,
            symbol=symbol,
            raw_sentiment=round(float(max(-1.0, min(1.0, raw_avg))), 4),
            gpr_adjusted_sentiment=round(float(max(-1.0, min(1.0, adj_avg))), 4),
            gpr_multiplier=gpr_mult,
            news_count=len(relevant),
            negative_ratio=round(neg_count / len(relevant), 3),
            geopolitical_shock=gpr_elevated,
            top_headlines=top_headlines,
            nlp_engine=self.sentiment_provider.engine_name,
        )

    @staticmethod
    def _recency_weight(published_at: str, now: datetime) -> float:
        """Wykładniczy zanik wagi starszych wiadomości (okres półtrwania ok. 3 dni)."""
        try:
            ts = datetime.fromisoformat(published_at.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
            return math.exp(-0.23 * age_days)
        except Exception:
            return 0.7


# ==============================================================================
# 5. GENERATOR UZASADNIEŃ REKOMENDACJI (POLSKI SZABLON + OPCJONALNY GEMINI LLM)
# ==============================================================================
_TREND_PL = {
    "UPTREND": "wzrostowy",
    "DOWNTREND": "spadkowy",
    "NEUTRAL": "boczny",
}

_MACD_PL = {
    "BULLISH_CROSS": "przecięcie wzrostowe linii sygnałowej",
    "BEARISH_CROSS": "przecięcie spadkowe linii sygnałowej",
    "ABOVE_ZERO": "powyżej poziomu zera (przewaga popytu)",
    "BELOW_ZERO": "poniżej poziomu zera (przewaga podaży)",
    "NEUTRAL": "neutralny",
}

_FEAR_GREED_PL = {
    "Extreme Fear": "ekstremalny strach",
    "Fear": "strach",
    "Neutral": "neutralny",
    "Greed": "chciwość",
    "Extreme Greed": "ekstremalna chciwość",
}


def _sentiment_word_pl(score: float) -> str:
    if score <= -0.45:
        return "silnie negatywny"
    if score <= -0.15:
        return "negatywny"
    if score >= 0.45:
        return "silnie pozytywny"
    if score >= 0.15:
        return "pozytywny"
    return "neutralny"


class TemplateRationaleProvider(RationaleProvider):
    """Buduje przejrzyste, ustrukturyzowane (wypunktowane) uzasadnienia w języku polskim."""

    def generate_rationale(
        self,
        recommendation: Recommendation,
        technical_details: dict[str, Any],
        cognitive_details: dict[str, Any],
        macro_snapshot: BehavioralMacroSnapshot,
    ) -> str:
        lines: list[str] = []

        # 1. Powód decyzji / aktywacji Blokady Ochronnej
        if recommendation.protective_override:
            lines.append(
                f"**Blokada Ochronna:** Wskaźniki techniczne pozostają wzrostowe ({recommendation.technical_score:+.2f}), "
                f"jednak moduł NLP wykrył {_sentiment_word_pl(recommendation.sentiment_score)} sentyment "
                f"({recommendation.sentiment_score:+.2f}) przy podwyższonym ryzyku geopolitycznym. "
                f"Sygnał ilościowy został nadpisany rekomendacją ochronną „{recommendation.action}”."
            )
        elif recommendation.rule_triggered == "STRONG_CONFIRMATION":
            lines.append(
                f"**Silne Potwierdzenie:** Zgodność obu wymiarów analizy — dodatni trend techniczny "
                f"({recommendation.technical_score:+.2f}) wspiera {_sentiment_word_pl(recommendation.sentiment_score)} "
                f"wydźwięk medialny ({recommendation.sentiment_score:+.2f})."
            )
        elif recommendation.rule_triggered == "SAFE_HAVEN_ROTATION":
            lines.append(
                "**Ochrona kapitału:** Podwyższone ryzyko geopolityczne lub portfelowe uzasadnia utrzymanie "
                "bądź zwiększenie udziału bezpiecznej przystani."
            )
        elif recommendation.rule_triggered == "SAFE_HAVEN_BUFFER":
            lines.append(
                "**Bufor płynności:** Aktywo stabilizuje portfel i stanowi rezerwę kapitału pod przyszłe okazje."
            )
        elif recommendation.rule_triggered == "BEARISH_CONSENSUS":
            lines.append(
                f"**Konsensus ostrzegawczy:** Zarówno wskaźniki techniczne ({recommendation.technical_score:+.2f}), "
                f"jak i sentyment informacyjny ({recommendation.sentiment_score:+.2f}) sygnalizują przewagę podaży."
            )
        else:
            lines.append(
                f"**Ocena ogólna:** Sygnały są mieszane lub umiarkowane "
                f"(wynik łączny {recommendation.combined_score:+.2f}: technika {recommendation.technical_score:+.2f}, "
                f"NLP {recommendation.sentiment_score:+.2f})."
            )

        # 2. Analiza techniczna (czytelny język polski, bez surowych stałych angielskich)
        rsi = technical_details.get("rsi")
        trend_pl = _TREND_PL.get(str(technical_details.get("trend_direction", "NEUTRAL")), "boczny")
        macd_pl = _MACD_PL.get(str(technical_details.get("macd_signal", "NEUTRAL")), "neutralny")
        var95 = technical_details.get("var_95_daily_pct", 0.0)
        rsi_str = f"{rsi:.1f}" if rsi is not None else "brak danych"
        lines.append(
            f"**Technika i ryzyko:** Trend {trend_pl}, RSI(14) = {rsi_str}, MACD: {macd_pl}, "
            f"dzienny VaR (95%) = {var95:.2f}%."
        )

        # 3. Kontekst makroekonomiczny i geopolityczny
        fg_pl = _FEAR_GREED_PL.get(macro_snapshot.fear_greed_label, macro_snapshot.fear_greed_label)
        gpr_state = "podwyższone" if macro_snapshot.gpr_is_elevated else "w normie"
        lines.append(
            f"**Otoczenie makro:** Fear & Greed = {macro_snapshot.fear_greed_value:.0f}/100 ({fg_pl}), "
            f"indeks GPR = {macro_snapshot.gpr_value:.1f} pkt ({gpr_state}, {macro_snapshot.gpr_spike_ratio:.2f}x średniej 30D)."
        )

        # 4. Najważniejszy bodziec z wiadomości / X
        headlines = cognitive_details.get("top_headlines") or []
        if headlines:
            top = headlines[0]
            lines.append(
                f"**Kluczowy bodziec ({top['source']}):** „{top['title'][:115]}” "
                f"(wydźwięk {_sentiment_word_pl(top['gpr_adjusted'])}, {top['gpr_adjusted']:+.2f})."
            )

        return "\n".join(lines)


class GeminiRationaleProvider(RationaleProvider):
    """
    Generuje spersonalizowane, kontekstowe uzasadnienia i podsumowanie portfela przez Gemini API.
    Wspiera tryb zbiorczy (1 zapytanie HTTP dla wszystkich rekomendacji -> szybko i bez limitu RPM)
    z czytelnym raportowaniem ewentualnego błędu i bezpiecznym fallbackiem do szablonu PL.
    """

    def __init__(self, api_key: str | None = None, model_name: str = GEMINI_MODEL_NAME):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name
        self._fallback = TemplateRationaleProvider()
        self.last_error: str = ""
        self.last_used_gemini: bool = False

    def _call_gemini(self, prompt: str, timeout: int = 45, json_mode: bool = False) -> str:
        endpoint = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        gen_cfg: dict[str, Any] = {
            "thinkingConfig": {"thinkingBudget": 0},
            "temperature": 0.35,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg,
        }
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                resp = requests.post(
                    endpoint,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:180]}")
                data = resp.json()
                return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                last_exc = exc
                if attempt == 0:
                    continue
                raise
        raise last_exc or RuntimeError("Nieznany błąd połączenia z Gemini API.")

    def generate_rationale(
        self,
        recommendation: Recommendation,
        technical_details: dict[str, Any],
        cognitive_details: dict[str, Any],
        macro_snapshot: BehavioralMacroSnapshot,
    ) -> str:
        fallback_text = self._fallback.generate_rationale(
            recommendation, technical_details, cognitive_details, macro_snapshot
        )
        if not self.api_key:
            self.last_error = "Brak GEMINI_API_KEY w .env"
            self.last_used_gemini = False
            return fallback_text

        prompt = (
            "Jesteś starszym analitykiem portfelowym AI (tryb Human-in-the-Loop). "
            "Napisz konkretne, naturalne uzasadnienie po polsku (bez żargonu kodowego typu ABOVE_ZERO) "
            "w dokładnie 3 krótkich liniach zaczynających się od pogrubionych etykiet:\n"
            "**Wniosek Gemini:** ...\n"
            "**Technika i ryzyko:** ...\n"
            "**Kontekst makro i bodźce:** ...\n\n"
            f"- Aktywo: {recommendation.symbol} ({recommendation.scope}), Rekomendacja: {recommendation.action}, Reguła: {recommendation.rule_triggered}\n"
            f"- Wynik techniczny: {recommendation.technical_score:+.2f}, RSI: {technical_details.get('rsi')}, "
            f"Trend: {technical_details.get('trend_direction')}, VaR 95%: {technical_details.get('var_95_daily_pct')}%\n"
            f"- Sentyment NLP (po korekcie GPR): {recommendation.sentiment_score:+.2f}, GPR: {macro_snapshot.gpr_value:.1f} "
            f"({macro_snapshot.gpr_spike_ratio:.2f}x MA30), Fear&Greed: {macro_snapshot.fear_greed_value:.0f}/100\n"
            f"- Najważniejsze nagłówki: {json.dumps(cognitive_details.get('top_headlines', [])[:2], ensure_ascii=False)}"
        )
        try:
            text = self._call_gemini(prompt, timeout=15)
            if text:
                self.last_error = ""
                self.last_used_gemini = True
                return f"[GEMINI]\n{text}"
        except Exception as exc:
            self.last_error = str(exc)
            self.last_used_gemini = False
        return fallback_text

    def generate_batch_rationales(
        self,
        items: list[dict[str, Any]],
        macro_snapshot: BehavioralMacroSnapshot,
        portfolio_summary_data: dict[str, Any],
    ) -> tuple[dict[str, str], str]:
        """
        Jednym zbiorczym zapytaniem generuje:
        1) unikalne, pogłębione uzasadnienia dla wszystkich rekomendacji,
        2) zwięzły komentarz strategiczny dla całego portfela.
        Zwraca (mapa {coingecko_id: uzasadnienie}, komentarz_portfelowy).
        """
        if not self.api_key or not items:
            self.last_error = "Brak GEMINI_API_KEY w .env" if not self.api_key else ""
            self.last_used_gemini = False
            return {}, ""

        compact_items = [
            {
                "id": it["coingecko_id"],
                "symbol": it["symbol"],
                "scope": it["scope"],
                "action": it["action"],
                "protective_override": it["protective_override"],
                "rule": it["rule_triggered"],
                "tech": it["technical_score"],
                "rsi": it.get("rsi"),
                "trend": it.get("trend"),
                "var95": it.get("var95"),
                "nlp": it["sentiment_score"],
                "headline": (it.get("top_headline") or "")[:110],
            }
            for it in items
        ]

        prompt = (
            "Jesteś starszym doradcą inwestycyjnym AI (system wieloagentowy Human-in-the-Loop). "
            "Na podstawie poniższych danych rynkowych i portfelowych zwróć WYŁĄCZNIE poprawny obiekt JSON "
            "(bez znaczników ```json ani tekstu przed/po) o strukturze:\n"
            "{\n"
            '  "portfolio_summary": "3 krótkie, konkretne zdania po polsku podsumowujące bieżący stan portfela, '
            'główne zagrożenia (VaR/GPR/Fear&Greed) i priorytet dla inwestora.",\n'
            '  "rationales": {\n'
            '    "<coingecko_id>": "**Wniosek Gemini:** ...\\n**Technika i ryzyko:** ...\\n**Kontekst i wiadomości:** ..."\n'
            "  }\n"
            "}\n\n"
            "Zasady: pisz naturalną, zwięzłą polszczyzną dla inwestora indywidualnego; tłumacz znaczenie liczb "
            "(np. czy RSI sygnalizuje wykupienie/wyprzedanie, dlaczego zadziałała Blokada Ochronna); "
            "nie używaj surowych angielskich stałych typu ABOVE_ZERO.\n\n"
            f"Portfel: {json.dumps(portfolio_summary_data, ensure_ascii=False)}\n"
            f"Makro: Fear&Greed={macro_snapshot.fear_greed_value:.0f}/100 ({macro_snapshot.fear_greed_label}), "
            f"GPR={macro_snapshot.gpr_value:.1f} pkt (relacja do MA30: {macro_snapshot.gpr_spike_ratio:.2f}x, "
            f"podwyższone={macro_snapshot.gpr_is_elevated})\n"
            f"Aktywa: {json.dumps(compact_items, ensure_ascii=False)}"
        )
        try:
            raw = self._call_gemini(prompt, timeout=45, json_mode=True)
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise ValueError("Odpowiedź Gemini nie zawiera poprawnego obiektu JSON.")
            parsed = json.loads(match.group(0))
            rats = parsed.get("rationales") or {}
            clean_map = {
                str(k): f"[GEMINI]\n{str(v).strip()}"
                for k, v in rats.items()
                if isinstance(v, str) and v.strip()
            }
            summary = str(parsed.get("portfolio_summary", "")).strip()
            if clean_map or summary:
                self.last_error = ""
                self.last_used_gemini = True
                return clean_map, summary
        except Exception as exc:
            self.last_error = str(exc)
            self.last_used_gemini = False
        return {}, ""


class PortfolioQAAssistant:
    """
    Konwersacyjny asystent Q&A (Gemini 2.5 Flash) odpowiadający po polsku na pytania
    inwestora o bieżący portfel, ryzyko, korelacje, GPR i rekomendacje HITL.
    """

    def __init__(self, api_key: str | None = None, model_name: str = GEMINI_MODEL_NAME):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name

    def answer_question(self, question: str, context: dict[str, Any]) -> tuple[str, str]:
        """Zwraca krotkę (odpowiedź_tekstowa, źródło_silnika)."""
        q = (question or "").strip()
        if not q:
            return "Wpisz pytanie dotyczące Twojego portfela lub bieżącej sytuacji rynkowej.", "local"

        if self.api_key:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model_name}:generateContent"
            )
            prompt = (
                "Jesteś doradczym asystentem portfelowym AI w systemie Human-in-the-Loop (nie wykonujesz transakcji). "
                "Odpowiedz zwięźle, konkretnie i rzeczowo po polsku (maks. 6–8 zdań lub krótka lista punktowana), "
                "opierając się WYŁĄCZNIE na poniższych bieżących danych portfela i rynku. Nie zmyślaj liczb.\n\n"
                f"Dane bieżące (JSON):\n{json.dumps(context, ensure_ascii=False)}\n\n"
                f"Pytanie inwestora: {q}"
            )
            try:
                resp = requests.post(
                    endpoint,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "thinkingConfig": {"thinkingBudget": 0},
                            "temperature": 0.35,
                        },
                    },
                    timeout=30,
                )
                if resp.status_code == 200:
                    text = str(resp.json()["candidates"][0]["content"]["parts"][0]["text"]).strip()
                    if text:
                        return text, f"Gemini AI ({self.model_name})"
            except Exception:
                pass

        # Deterministyczny fallback offline (odpowiedź na podstawie twardych liczb z kontekstu)
        risk = context.get("portfolio_risk", {})
        macro = context.get("macro", {})
        recs = context.get("portfolio_recommendations", [])
        rec_summary = ", ".join(f"{r['symbol']}: {r['action']}" for r in recs[:6]) or "brak rekomendacji"
        fallback = (
            f"**Podsumowanie z lokalnych danych (brak aktywnej odpowiedzi Gemini):**\n"
            f"- Wartość portfela: **${risk.get('total_value_usd', 0):,.2f}** "
            f"(wolny kapitał: {risk.get('liquid_share_pct', 0):.1f}%, dzienny VaR 95%: **{risk.get('var_95_daily_pct', 0):.2f}%**, "
            f"HHI: {risk.get('hhi_concentration', 0):.2f}, Beta vs BTC: {risk.get('beta_vs_btc', 0):.2f}).\n"
            f"- Otoczenie makro: Fear & Greed = **{macro.get('fear_greed_value', 50):.0f}/100**, "
            f"indeks GPR = **{macro.get('gpr_value', 100):.1f} pkt** ({macro.get('gpr_spike_ratio', 1.0):.2f}x średniej 30D).\n"
            f"- Bieżące rekomendacje HITL: {rec_summary}."
        )
        return fallback, "Lokalny silnik danych"

    def summarize_news_feed(self, items: list[NewsItem], feed_label: str = "portale informacyjne") -> tuple[str, str]:
        """Generuje zwięzłe, 3–4 punktowe podsumowanie strumienia newsów/social po polsku (Gemini 2.5 Flash + fallback)."""
        if not items:
            return "Brak bieżących wiadomości do podsumowania.", "local"

        sample = items[:15]
        compact = [
            {
                "source": it.source,
                "title": (it.title or "")[:180],
                "nlp": round(it.gpr_adjusted_score, 2),
                "label": it.sentiment_label,
                "geo": bool(it.is_geopolitical),
                "tags": it.asset_tags[:3],
            }
            for it in sample
        ]

        if self.api_key:
            endpoint = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model_name}:generateContent"
            )
            prompt = (
                f"Jesteś analitykiem rynków kryptowalut i makroekonomii. Na podstawie poniższych {len(compact)} najnowszych "
                f"wpisów ze strumienia ({feed_label}) przygotuj BARDZO ZWIĘZŁE mini-podsumowanie po polsku:\n"
                "- dokładnie 3 lub 4 krótkie punkty wypunktowane (- ...),\n"
                "- punkt 1: dominujący nastrój i główny temat dnia,\n"
                "- punkt 2: najważniejsze impulsy pozytywne / wzrostowe,\n"
                "- punkt 3: główne ryzyka (makro, regulacje, geopolityka),\n"
                "- punkt 4 (opcjonalny): które kryptowaluty są w centrum uwagi.\n"
                "Pisz konkretnie, bez wstępu i bez wymyślania faktów spoza listy.\n\n"
                f"Wiadomości (JSON):\n{json.dumps(compact, ensure_ascii=False)}"
            )
            try:
                resp = requests.post(
                    endpoint,
                    headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
                    json={
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "thinkingConfig": {"thinkingBudget": 0},
                            "temperature": 0.3,
                        },
                    },
                    timeout=30,
                )
                if resp.status_code == 200:
                    text = str(resp.json()["candidates"][0]["content"]["parts"][0]["text"]).strip()
                    if text:
                        return text, f"Gemini AI ({self.model_name})"
            except Exception:
                pass

        pos_n = sum(1 for x in sample if x.sentiment_label == "POSITIVE")
        neg_n = sum(1 for x in sample if x.sentiment_label == "NEGATIVE")
        geo_n = sum(1 for x in sample if x.is_geopolitical)
        avg_nlp = sum(x.gpr_adjusted_score for x in sample) / len(sample)
        top_pos = max(sample, key=lambda x: x.gpr_adjusted_score)
        top_neg = min(sample, key=lambda x: x.gpr_adjusted_score)
        mood = "przewaga optymizmu" if avg_nlp > 0.08 else ("przewaga ostrożności/ryzyka" if avg_nlp < -0.08 else "nastrój zrównoważony")
        lines = [
            f"- **Dominujący nastrój ({feed_label}):** {mood} (śr. NLP **{avg_nlp:+.2f}**, {pos_n} pozytywnych vs {neg_n} negatywnych w ostatnich {len(sample)} wpisach).",
            f"- **Najsilniejszy impuls pozytywny:** {top_pos.title[:140]} (*{top_pos.source}*, NLP `{top_pos.gpr_adjusted_score:+.2f}`).",
            f"- **Główny sygnał ostrzegawczy:** {top_neg.title[:140]} (*{top_neg.source}*, NLP `{top_neg.gpr_adjusted_score:+.2f}`).",
        ]
        if geo_n:
            lines.append(f"- **Wątek geopolityczny:** wykryto **{geo_n}** wpisów powiązanych z ryzykiem makro/geopolitycznym (wzmocniona waga GPR).")
        return "\n".join(lines), "Lokalny syntezator NLP"
