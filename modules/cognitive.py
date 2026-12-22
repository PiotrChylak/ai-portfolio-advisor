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

import hashlib
import json
import math
import re
import time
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


GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)


def call_gemini_generate_content(
    prompt: str,
    api_key: str,
    model_name: str = GEMINI_MODEL_NAME,
    *,
    timeout: int = 35,
    json_mode: bool = False,
    temperature: float | None = 0.3,
    fallback_models: tuple[str, ...] = GEMINI_FALLBACK_MODELS,
    max_retries_per_model: int = 2,
) -> tuple[str | None, str, str]:
    """
    Odporny klient Google Gemini REST API:
    - automatycznie ponawia próby przy chwilowym 429 / 503 / 500 / timeout (krótki backoff),
    - w razie wyczerpania limitu RPM/przeciążenia przełącza się na modele rezerwowe (osobna pula limitów),
    - dobiera `thinkingConfig` wyłącznie dla serii 2.5 (unikając 400 INVALID_ARGUMENT na 3.x),
    - zwraca krotkę (tekst_odpowiedzi | None, użyty_model, czytelny_opis_błędu).
    """
    if not api_key:
        return None, model_name, "Brak GEMINI_API_KEY w pliku .env."

    candidates = list(dict.fromkeys([model_name, *fallback_models]))
    last_err = "Nieznany błąd połączenia z Gemini API."

    for mdl in candidates:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
        gen_cfg: dict[str, Any] = {}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        # Parametr thinkingBudget: 0 wspierany jest przez serię 2.5; na 3.x Flash-Lite wywołuje HTTP 400
        if "2.5" in mdl:
            gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

        payload: dict[str, Any] = {"contents": [{"parts": [{"text": prompt}]}]}
        if gen_cfg:
            payload["generationConfig"] = gen_cfg

        for attempt in range(max_retries_per_model):
            try:
                resp = requests.post(
                    endpoint,
                    headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                    json=payload,
                    timeout=timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    cands = data.get("candidates") or []
                    if not cands:
                        last_err = f"{mdl}: pusta odpowiedź (brak kandydatów / filtr bezpieczeństwa)."
                        break
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
                    if text:
                        return text, mdl, ""
                    last_err = f"{mdl}: odpowiedź nie zawiera tekstu."
                    break

                if resp.status_code in {401, 403}:
                    return None, mdl, f"Błąd autoryzacji klucza GEMINI_API_KEY (HTTP {resp.status_code})."

                if resp.status_code in {400, 404}:
                    last_err = f"{mdl}: HTTP {resp.status_code} (model lub parametr nieobsługiwany)."
                    break  # natychmiast przejdź do kolejnego modelu rezerwowego

                if resp.status_code in {429, 500, 502, 503, 504}:
                    if resp.status_code == 429:
                        last_err = f"{mdl}: limit zapytań Gemini API (HTTP 429 — chwilowy limit RPM/RPD)."
                    else:
                        last_err = f"{mdl}: chwilowe przeciążenie serwera Google (HTTP {resp.status_code})."
                    if attempt + 1 < max_retries_per_model:
                        retry_hdr = resp.headers.get("Retry-After", "")
                        try:
                            wait_s = min(6.0, max(1.2, float(retry_hdr)))
                        except Exception:
                            wait_s = 1.6 * (attempt + 1)
                        time.sleep(wait_s)
                        continue
                    break  # przejdź do modelu rezerwowego

                last_err = f"{mdl}: nieoczekiwany status HTTP {resp.status_code}."
                break

            except requests.exceptions.Timeout:
                last_err = f"{mdl}: przekroczono czas oczekiwania ({timeout}s)."
                if attempt + 1 < max_retries_per_model:
                    time.sleep(1.0)
                    continue
                break
            except requests.exceptions.ConnectionError:
                last_err = "Brak połączenia z serwerem generativelanguage.googleapis.com (sprawdź sieć)."
                return None, mdl, last_err
            except Exception as exc:
                last_err = f"{mdl}: {exc}"
                break

    return None, model_name, last_err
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


_GEMINI_SENTIMENT_CACHE: dict[str, tuple[float, str]] = {}


def _sentiment_cache_key(text: str) -> str:
    return hashlib.sha1((text or "").strip().lower()[:400].encode("utf-8")).hexdigest()


def _label_from_score(score: float) -> str:
    if score >= 0.12:
        return "POSITIVE"
    if score <= -0.12:
        return "NEGATIVE"
    return "NEUTRAL"


def _parse_gemini_batch_scores(raw: str, expected_count: int) -> list[tuple[float, str]] | None:
    """Odporny parser odpowiedzi JSON z Gemini dla paczki nagłówków (tablica lub obiekt z listą)."""
    if not raw:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    parsed: Any = None
    try:
        parsed = json.loads(cleaned)
    except Exception:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if not match:
            match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except Exception:
            return None

    arr: list[Any] | None = None
    if isinstance(parsed, list):
        arr = parsed
    elif isinstance(parsed, dict):
        for v in parsed.values():
            if isinstance(v, list):
                arr = v
                break
    if not arr:
        return None

    by_id: dict[int, dict[str, Any]] = {}
    seq: list[dict[str, Any]] = []
    for elem in arr:
        if not isinstance(elem, dict):
            continue
        seq.append(elem)
        if "id" in elem:
            try:
                by_id[int(elem["id"])] = elem
            except Exception:
                pass

    out: list[tuple[float, str]] = []
    for i in range(expected_count):
        item = by_id.get(i) or (seq[i] if i < len(seq) else None)
        if not isinstance(item, dict):
            return None
        try:
            sc = float(str(item.get("score", 0.0)).replace(",", "."))
        except Exception:
            sc = 0.0
        sc = round(max(-1.0, min(1.0, sc)), 4)
        lbl = str(item.get("label", "")).upper().strip()
        if lbl not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
            lbl = _label_from_score(sc)
        out.append((sc, lbl))
    return out


class GeminiSentimentAnalyzer(SentimentProvider):
    """
    Analizator sentymentu oparty na Google Gemini API (klucz w .env) z obsługą:
    - przetwarzania wsadowego (score_batch po 12 tekstów — oszczędność limitów RPM i szybkie odświeżanie),
    - cache w pamięci procesu (ponowne cykle nie odpytują wielokrotnie tych samych nagłówków),
    - automatycznego przełączania na modele zapasowe (gemini-3.5-flash-lite / 3.1-flash-lite) i fallbacku leksykonowego.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = GEMINI_MODEL_NAME,
        offline_mode: bool = False,
    ):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name
        self.offline_mode = offline_mode
        self._fallback = LexiconSentimentAnalyzer()
        self.last_used_model = model_name
        self.last_error = ""
        self.last_batch_gemini_hits = 0

    def is_available(self) -> bool:
        return bool(self.api_key) and not self.offline_mode

    @property
    def engine_name(self) -> str:
        if not self.api_key:
            return "lexicon (brak GEMINI_API_KEY)"
        if self.offline_mode:
            return "lexicon (tryb offline)"
        return f"gemini ({self.last_used_model})"

    def score_text_raw(self, text: str) -> tuple[float, str] | None:
        """Zwraca wynik Gemini (score, label) albo None, gdy brak klucza/sieci/odpowiedzi."""
        if not self.is_available() or not (text or "").strip():
            return None
        ck = _sentiment_cache_key(text)
        if ck in _GEMINI_SENTIMENT_CACHE:
            return _GEMINI_SENTIMENT_CACHE[ck]

        prompt = (
            "Oceń wydźwięk rynkowy poniższej wiadomości dla rynku kryptowalut i makroekonomii. "
            "Zwróć WYŁĄCZNIE poprawny JSON w formacie: "
            '{"score": <liczba od -1.0 do 1.0>, "label": "POSITIVE"|"NEGATIVE"|"NEUTRAL"}.\n\n'
            f"Tekst: {text[:600]}"
        )
        raw_text, used_mdl, err = call_gemini_generate_content(
            prompt=prompt,
            api_key=self.api_key,
            model_name=self.model_name,
            timeout=15,
            json_mode=True,
            temperature=0.2,
            max_retries_per_model=2,
        )
        if raw_text:
            try:
                match = re.search(r"\{.*\}", raw_text, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    score = round(float(max(-1.0, min(1.0, float(parsed.get("score", 0.0))))), 4)
                    label = str(parsed.get("label", "NEUTRAL")).upper()
                    if label not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
                        label = _label_from_score(score)
                    self.last_used_model = used_mdl
                    self.last_error = ""
                    _GEMINI_SENTIMENT_CACHE[ck] = (score, label)
                    return score, label
            except Exception:
                pass
        self.last_error = err
        return None

    def score_text(self, text: str) -> tuple[float, str]:
        res = self.score_text_raw(text)
        return res if res is not None else self._fallback.score_text(text)

    def score_batch_raw(
        self,
        texts: list[str],
        chunk_size: int = 12,
        max_uncached: int = 36,
    ) -> list[tuple[float, str] | None]:
        """
        Ocenia listę tekstów paczkami (chunk_size=12) z wykorzystaniem cache.
        Zwraca listę wyników (score, label) lub None na pozycjach bez oceny Gemini.
        """
        n = len(texts)
        results: list[tuple[float, str] | None] = [None] * n
        self.last_batch_gemini_hits = 0
        if not self.is_available() or n == 0:
            return results

        uncached_indices: list[int] = []
        for idx, txt in enumerate(texts):
            if not (txt or "").strip():
                results[idx] = (0.0, "NEUTRAL")
                continue
            ck = _sentiment_cache_key(txt)
            if ck in _GEMINI_SENTIMENT_CACHE:
                results[idx] = _GEMINI_SENTIMENT_CACHE[ck]
                self.last_batch_gemini_hits += 1
            elif len(uncached_indices) < max_uncached:
                uncached_indices.append(idx)

        for start in range(0, len(uncached_indices), chunk_size):
            batch_idx = uncached_indices[start:start + chunk_size]
            numbered = "\n".join(
                f"{local_i}. {' '.join(texts[orig_i].split())[:260]}"
                for local_i, orig_i in enumerate(batch_idx)
            )
            prompt = (
                "Jesteś analitykiem rynku kryptowalut i makroekonomii. Oceń wydźwięk rynkowy każdego tekstu "
                "w skali [-1.0, +1.0] (gdzie -1.0 to bardzo negatywny/szok, 0.0 neutralny, +1.0 bardzo pozytywny). "
                "Zwróć WYŁĄCZNIE poprawną tablicę JSON o tej samej liczbie elementów: "
                '[{"id": 0, "score": -0.45, "label": "NEGATIVE"}, ...].\n\n'
                f"Teksty:\n{numbered}"
            )
            raw_text, used_mdl, err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=26,
                json_mode=True,
                temperature=0.1,
                max_retries_per_model=2,
            )
            if not raw_text:
                self.last_error = err
                break
            parsed = _parse_gemini_batch_scores(raw_text, len(batch_idx))
            if not parsed:
                self.last_error = "Nie udało się sparsować odpowiedzi JSON z Gemini."
                continue
            self.last_used_model = used_mdl
            self.last_error = ""
            for local_i, orig_i in enumerate(batch_idx):
                sc, lbl = parsed[local_i]
                _GEMINI_SENTIMENT_CACHE[_sentiment_cache_key(texts[orig_i])] = (sc, lbl)
                results[orig_i] = (sc, lbl)
                self.last_batch_gemini_hits += 1

        return results

    def score_batch(self, texts: list[str], chunk_size: int = 12, max_uncached: int = 36) -> list[tuple[float, str]]:
        raw = self.score_batch_raw(texts, chunk_size=chunk_size, max_uncached=max_uncached)
        return [
            res if res is not None else self._fallback.score_text(texts[i])
            for i, res in enumerate(raw)
        ]


class FinBERTGeminiEnsembleAnalyzer(SentimentProvider):
    """
    Hybrydowy silnik NLP łączący specjalistyczny model finansowy FinBERT (ProsusAI/finbert)
    z kontekstowym modelem LLM Google Gemini (domyślne wagi: 55% FinBERT + 45% Gemini).
    - FinBERT dostarcza lokalnej, skalibrowanej oceny domenowej dla wszystkich wiadomości,
    - Gemini (uruchamiany wsadowo z cache) wnosi rozumienie szerszego kontekstu makro, geopolityki i slangu krypto,
    - w razie braku sieci/klucza Gemini bezpiecznie degraduje się do samego FinBERTa, a bez FinBERTa — do Gemini/Leksykonu.
    """

    def __init__(
        self,
        weight_finbert: float = 0.55,
        weight_gemini: float = 0.45,
        allow_finbert_download: bool = FINBERT_ALLOW_DOWNLOAD,
        api_key: str | None = None,
        model_name: str = GEMINI_MODEL_NAME,
        offline_mode: bool = False,
        finbert_provider: FinBERTSentimentAnalyzer | None = None,
        gemini_provider: GeminiSentimentAnalyzer | None = None,
    ):
        w_sum = max(1e-6, weight_finbert + weight_gemini)
        self.weight_finbert = weight_finbert / w_sum
        self.weight_gemini = weight_gemini / w_sum
        self.offline_mode = offline_mode
        self.finbert = finbert_provider or FinBERTSentimentAnalyzer(allow_download=allow_finbert_download)
        self.gemini = gemini_provider or GeminiSentimentAnalyzer(
            api_key=api_key,
            model_name=model_name,
            offline_mode=offline_mode,
        )
        self._fallback = LexiconSentimentAnalyzer()
        self._last_finbert_active: bool | None = None
        self._last_gemini_active: bool | None = None

    @property
    def engine_name(self) -> str:
        fb_ok = self._last_finbert_active if self._last_finbert_active is not None else (
            FinBERTSentimentAnalyzer._cached_pipeline is not None or self.finbert._is_model_cached_locally()
        )
        gem_ok = self._last_gemini_active if self._last_gemini_active is not None else self.gemini.is_available()
        if fb_ok and gem_ok:
            w_fb = int(round(self.weight_finbert * 100))
            w_gm = 100 - w_fb
            return f"finbert+gemini ({w_fb}/{w_gm})"
        if fb_ok:
            return "finbert (gemini-fallback)"
        if gem_ok:
            return f"gemini ({self.gemini.last_used_model}, finbert-fallback)"
        return "lexicon (finbert+gemini-fallback)"

    def _combine(
        self,
        fb_res: tuple[float, str] | None,
        gem_res: tuple[float, str] | None,
        text: str,
    ) -> tuple[float, str]:
        if fb_res is not None and gem_res is not None:
            sc = round(max(-1.0, min(1.0, self.weight_finbert * fb_res[0] + self.weight_gemini * gem_res[0])), 4)
            return sc, _label_from_score(sc)
        if fb_res is not None:
            return fb_res
        if gem_res is not None:
            return gem_res
        return self._fallback.score_text(text)

    def score_text(self, text: str) -> tuple[float, str]:
        if not (text or "").strip():
            return 0.0, "NEUTRAL"
        fb_ready = self.finbert._ensure_loaded()
        fb_res = self.finbert.score_text(text) if fb_ready else None
        gem_res = self.gemini.score_text_raw(text)
        self._last_finbert_active = fb_ready
        self._last_gemini_active = gem_res is not None
        return self._combine(fb_res, gem_res, text)

    def score_batch(self, texts: list[str], chunk_size: int = 12, max_uncached: int = 36) -> list[tuple[float, str]]:
        if not texts:
            return []
        fb_ready = self.finbert._ensure_loaded()
        fb_results: list[tuple[float, str] | None] = (
            [self.finbert.score_text(t) for t in texts] if fb_ready else [None] * len(texts)
        )
        gem_results = self.gemini.score_batch_raw(texts, chunk_size=chunk_size, max_uncached=max_uncached)
        self._last_finbert_active = fb_ready
        self._last_gemini_active = any(r is not None for r in gem_results)
        return [
            self._combine(fb_results[i], gem_results[i], texts[i])
            for i in range(len(texts))
        ]


def build_sentiment_provider(
    mode: str | None = None,
    allow_finbert_download: bool = FINBERT_ALLOW_DOWNLOAD,
    offline_mode: bool = False,
) -> SentimentProvider:
    """Fabryka dostawców NLP umożliwiająca łatwą zmianę silnika z UI lub .env."""
    selected = (mode or NLP_PROVIDER or "auto").lower().strip()
    if selected == "lexicon":
        return LexiconSentimentAnalyzer()
    if selected == "finbert":
        return FinBERTSentimentAnalyzer(allow_download=allow_finbert_download)
    if selected == "gemini":
        return GeminiSentimentAnalyzer(offline_mode=offline_mode)
    if selected in {"finbert_gemini", "finbert+gemini", "hybrid", "ensemble"}:
        return FinBERTGeminiEnsembleAnalyzer(
            allow_finbert_download=allow_finbert_download,
            offline_mode=offline_mode,
        )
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
        """Wzbogaca listę wiadomości o wynik NLP oraz wynik skorygowany o indeks GPR (wsadowo dla Gemini/Hybrydy)."""
        _, gpr_mult, _ = self.gpr_engine.compute_multiplier(macro.gpr_value, macro.gpr_ma_30)
        full_texts: list[str] = []
        for item in items:
            full_text = f"{item.title}. {item.summary}".strip()
            item.is_geopolitical = item.is_geopolitical or detect_geopolitical_context(full_text)
            if not item.asset_tags:
                item.asset_tags = tag_assets_from_text(full_text)
            full_texts.append(full_text)

        if hasattr(self.sentiment_provider, "score_batch"):
            scored_pairs = self.sentiment_provider.score_batch(full_texts)
        else:
            scored_pairs = [self.sentiment_provider.score_text(t) for t in full_texts]

        engine_lbl = self.sentiment_provider.engine_name
        for item, (raw_score, label) in zip(items, scored_pairs):
            item.sentiment_score = raw_score
            item.sentiment_label = label
            item.gpr_adjusted_score = self.gpr_engine.adjust_score(raw_score, gpr_mult, item.is_geopolitical)
            item.nlp_engine = engine_lbl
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


def _rsi_zone_pl(rsi: float | None) -> str:
    if rsi is None:
        return "brak danych"
    if rsi <= 30.0:
        return "wyprzedanie"
    if rsi >= 70.0:
        return "wykupienie"
    if rsi < 45.0:
        return "słabszy impet"
    if rsi > 55.0:
        return "zdrowy impet"
    return "strefa neutralna"


def _var_risk_label_pl(var95: float) -> str:
    if var95 >= 5.0:
        return "wysokie ryzyko dzienne"
    if var95 >= 3.0:
        return "umiarkowane ryzyko dzienne"
    if var95 > 0.0:
        return "niskie ryzyko dzienne"
    return "stabilny kurs"


def _action_plan_pl(rec: Recommendation, var95: float) -> str:
    """Konkretna, zwięzła (1 zdanie) wskazówka działania w paradygmacie Human-in-the-Loop."""
    if rec.protective_override:
        if rec.action == "SPRZEDAJ":
            return "Plan HITL: rozważ redukcję 25–50% pozycji do bufora USDT/PAXG i wstrzymaj zakupy do wygaśnięcia szoku."
        return "Plan HITL: wstrzymaj nowe wejścia i chroń wolny kapitał do czasu uspokojenia wiadomości i indeksu GPR."
    if rec.rule_triggered == "SAFE_HAVEN_ROTATION":
        return "Plan HITL: utrzymuj lub zwiększ udział bezpiecznej przystani, aby amortyzować zmienność portfela."
    if rec.rule_triggered == "SAFE_HAVEN_BUFFER":
        return "Plan HITL: zachowaj ten bufor płynności na przyszłe okazje lub ochronę przed głębszą korektą."
    if rec.action == "SILNE KUP":
        size_hint = "mniejszymi transzami DCA (ze względu na podwyższony VaR)" if var95 >= 4.5 else "w 2–3 transzach DCA"
        return f"Plan HITL: pełna zgodność sygnałów — rozważ stopniowe wejście {size_hint}."
    if rec.action == "KUP":
        return "Plan HITL: przewaga sygnałów popytowych — rozważ ostrożne dokupienie w transzach lub obserwację wsparcia."
    if rec.action == "SPRZEDAJ":
        return "Plan HITL: rozważ redukcję 20–40% pozycji do USDT/PAXG (możesz sprawdzić efekt w Symulatorze sprzedaży)."
    if rec.action == "WSTRZYMAJ SIĘ":
        return "Plan HITL: wstrzymaj się z zakupem i poczekaj na czytelniejszy zwrot trendu oraz poprawę nastroju newsów."
    return "Plan HITL: utrzymuj bieżącą pozycję bez gwałtownych ruchów i monitoruj zachowanie kursu wobec średnich SMA."


def _invalidation_condition_pl(
    rec: Recommendation,
    macro: BehavioralMacroSnapshot,
) -> str:
    """Krótki, mierzalny warunek, który zmieni bieżącą rekomendację na inną."""
    if rec.protective_override:
        return "Spadek indeksu GPR poniżej 1.25× średniej 30D oraz poprawa sentymentu NLP powyżej -0.10 zdejmą blokadę ochronną."
    if rec.rule_triggered in {"SAFE_HAVEN_ROTATION", "SAFE_HAVEN_BUFFER"}:
        return "Uspokojenie zmienności (VaR portfela w normie) i silne sygnały KUP na rynku pozwolą stopniowo uruchomić rezerwę."
    if rec.action == "SPRZEDAJ":
        return "Powrót kursu nad SMA20 (wynik techniczny > +0.10) oraz wygaśnięcie negatywnych newsów zmienią sygnał na TRZYMAJ/KUP."
    if rec.action in {"KUP", "SILNE KUP"}:
        return "Utrata impetu (technika < 0), przegrzanie RSI powyżej 70 lub skok ryzyka GPR zneutralizują zalecenie zakupu."
    if rec.action == "WSTRZYMAJ SIĘ":
        return "Przełamanie trendu w górę (technika ≥ +0.20) przy neutralnym lub pozytywnym NLP (≥ +0.10) otworzy sygnał KUP."
    if macro.gpr_is_elevated:
        return "Uspokojenie napięć GPR i wybicie techniki powyżej +0.25 przesuną ocenę na KUP; pogłębienie spadku poniżej -0.25 na SPRZEDAJ."
    return "Wybicie techniki powyżej +0.25 przy wsparciu NLP przesunie ocenę na KUP, a spadek poniżej -0.25 lub szok GPR — na SPRZEDAJ."


class TemplateRationaleProvider(RationaleProvider):
    """Buduje przejrzyste, ustrukturyzowane (4 krótkie punkty) uzasadnienia w języku polskim."""

    def generate_rationale(
        self,
        recommendation: Recommendation,
        technical_details: dict[str, Any],
        cognitive_details: dict[str, Any],
        macro_snapshot: BehavioralMacroSnapshot,
    ) -> str:
        lines: list[str] = []
        var95 = float(technical_details.get("var_95_daily_pct", 0.0) or 0.0)
        plan_txt = _action_plan_pl(recommendation, var95)

        # 1. Powód decyzji + konkretny plan działania HITL
        if recommendation.protective_override:
            lines.append(
                f"**Blokada Ochronna i plan:** Wykres pozostaje wzrostowy ({recommendation.technical_score:+.2f}), "
                f"lecz moduł NLP wykrył {_sentiment_word_pl(recommendation.sentiment_score)} ton "
                f"({recommendation.sentiment_score:+.2f}) przy podwyższonym GPR, nadpisując sygnał na „{recommendation.action}”. {plan_txt}"
            )
        elif recommendation.rule_triggered == "STRONG_CONFIRMATION":
            lines.append(
                f"**Wniosek i plan działania:** Pełna zgodność trendu ({recommendation.technical_score:+.2f}) "
                f"i {_sentiment_word_pl(recommendation.sentiment_score)}ch wiadomości ({recommendation.sentiment_score:+.2f}). {plan_txt}"
            )
        elif recommendation.rule_triggered == "SAFE_HAVEN_ROTATION":
            lines.append(
                f"**Wniosek i plan działania:** Podwyższone ryzyko geopolityczne lub portfelowe premiuje aktywa defensywne. {plan_txt}"
            )
        elif recommendation.rule_triggered == "SAFE_HAVEN_BUFFER":
            lines.append(
                f"**Wniosek i plan działania:** Aktywo stabilizuje portfel jako płynna rezerwa kapitału. {plan_txt}"
            )
        elif recommendation.rule_triggered == "BEARISH_CONSENSUS":
            lines.append(
                f"**Wniosek i plan działania:** Zarówno wykres ({recommendation.technical_score:+.2f}), "
                f"jak i nastrój wiadomości ({recommendation.sentiment_score:+.2f}) sygnalizują przewagę podaży. {plan_txt}"
            )
        else:
            lines.append(
                f"**Wniosek i plan działania:** Sygnały są zrównoważone lub umiarkowane "
                f"(wynik łączny {recommendation.combined_score:+.2f}: technika {recommendation.technical_score:+.2f}, "
                f"NLP {recommendation.sentiment_score:+.2f}). {plan_txt}"
            )

        # 2. Analiza techniczna i ryzyko (z prostą interpretacją RSI i VaR)
        rsi = technical_details.get("rsi")
        trend_pl = _TREND_PL.get(str(technical_details.get("trend_direction", "NEUTRAL")), "boczny")
        macd_pl = _MACD_PL.get(str(technical_details.get("macd_signal", "NEUTRAL")), "neutralny")
        rsi_str = f"{float(rsi):.1f} ({_rsi_zone_pl(float(rsi))})" if rsi is not None else "brak danych"
        lines.append(
            f"**Technika i ryzyko:** Trend {trend_pl}, RSI(14) = {rsi_str}, MACD: {macd_pl}; "
            f"dzienny VaR 95% = {var95:.2f}% ({_var_risk_label_pl(var95)})."
        )

        # 3. Sentyment, najważniejszy news i otoczenie makro
        fg_pl = _FEAR_GREED_PL.get(macro_snapshot.fear_greed_label, macro_snapshot.fear_greed_label)
        gpr_state = "podwyższone" if macro_snapshot.gpr_is_elevated else "w normie"
        headlines = cognitive_details.get("top_headlines") or []
        hl_part = ""
        if headlines:
            top = headlines[0]
            hl_title = str(top.get("title", ""))[:88]
            hl_src = str(top.get("source", "rynek"))
            hl_part = f" Główny bodziec ({hl_src}): „{hl_title}”."
        lines.append(
            f"**Sentyment i makro:** Wydźwięk NLP {_sentiment_word_pl(recommendation.sentiment_score)} "
            f"({recommendation.sentiment_score:+.2f}), Fear & Greed = {macro_snapshot.fear_greed_value:.0f}/100 ({fg_pl}), "
            f"GPR = {macro_snapshot.gpr_value:.1f} pkt ({gpr_state}, {macro_snapshot.gpr_spike_ratio:.2f}× MA30).{hl_part}"
        )

        # 4. Warunek zmiany decyzji
        lines.append(
            f"**Co zmieni decyzję:** {_invalidation_condition_pl(recommendation, macro_snapshot)}"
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
        text, used_mdl, err = call_gemini_generate_content(
            prompt=prompt,
            api_key=self.api_key,
            model_name=self.model_name,
            timeout=timeout,
            json_mode=json_mode,
            temperature=0.35,
        )
        if text:
            self.model_name = used_mdl
            return text
        raise RuntimeError(err or "Nieznany błąd połączenia z Gemini API.")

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
            "Napisz konkretne, krótkie i łatwe do przyswojenia uzasadnienie po polsku (bez żargonu kodowego typu ABOVE_ZERO) "
            "w dokładnie 4 zwięzłych liniach (każda maks. 1–2 krótkie zdania) zaczynających się od pogrubionych etykiet:\n"
            "**Wniosek i plan działania:** ... (powód decyzji + konkretna, praktyczna sugestia HITL, np. transze DCA / redukcja 25–40% / utrzymanie bufora)\n"
            "**Technika i ryzyko:** ... (trend, prosty sens RSI i dziennego ryzyka VaR)\n"
            "**Sentyment i makro:** ... (ton newsów, główny bodziec oraz klimat Fear & Greed / GPR)\n"
            "**Co zmieni decyzję:** ... (1 konkretny warunek, który zmieni rekomendację)\n\n"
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

        compact_items = []
        for it in items:
            row: dict[str, Any] = {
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
            if it.get("avg_buy_price"):
                row["avg_buy_price"] = it["avg_buy_price"]
                row["current_price"] = it.get("current_price")
                row["unrealized_pnl_pct"] = it.get("unrealized_pnl_pct")
                row["unrealized_pnl_usd"] = it.get("unrealized_pnl_usd")
                if it.get("sl_tp_trigger"):
                    row["sl_tp_trigger"] = it["sl_tp_trigger"]
                    row["sl_tp_threshold_pct"] = it.get("sl_tp_threshold_pct")
            compact_items.append(row)

        prompt = (
            "Jesteś starszym doradcą inwestycyjnym AI (system wieloagentowy Human-in-the-Loop). "
            "Na podstawie poniższych danych rynkowych i portfelowych zwróć WYŁĄCZNIE poprawny obiekt JSON "
            "(bez znaczników ```json ani tekstu przed/po) o strukturze:\n"
            "{\n"
            '  "portfolio_summary": "3 krótkie, konkretne zdania po polsku podsumowujące bieżący stan portfela '
            '(w tym PnL i ewentualne progi Stop-Loss/Take-Profit, jeśli występują), główne zagrożenia (VaR/GPR/Fear&Greed) i priorytet działania na najbliższe dni.",\n'
            '  "rationales": {\n'
            '    "<coingecko_id>": "**Wniosek i plan działania:** ...\\n**Technika i ryzyko:** ...\\n**Sentyment i makro:** ...\\n**Co zmieni decyzję:** ..."\n'
            "  }\n"
            "}\n\n"
            "Zasady: każdy z 4 punktów ma mieć MAKSYMALNIE 1–2 krótkie, łatwe do przyswojenia zdania po polsku "
            "(użytkownik musi móc przeskanować kartę w 10 sekund, bez lania wody i bez angielskich kodów typu ABOVE_ZERO). "
            "W punkcie 'Wniosek i plan działania' podaj powód decyzji oraz praktyczną sugestię HITL (np. transze DCA, redukcja 25–40% do USDT/PAXG, utrzymanie pozycji). "
            "W punkcie 'Co zmieni decyzję' wskaż 1 konkretny warunek (np. wybicie nad SMA20, uspokojenie GPR lub spadek RSI). "
            "Jeśli aktywo posiada `avg_buy_price` i `unrealized_pnl_pct`, wykorzystaj je wyłącznie jako kontekst "
            "zarządzania pozycją i psychologii inwestora (NIGDY nie podważaj obiektywnego sygnału rynkowego z powodu ceny zakupu): "
            "przy stracie i sygnale SPRZEDAJ lub aktywnym STOP_LOSS ostrzeż przed efektem dyspozycji; "
            "przy dużym zysku lub aktywnym TAKE_PROFIT zasugeruj rozważenie częściowej realizacji zysku.\n\n"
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
            prompt = (
                "Jesteś doradczym asystentem portfelowym AI w systemie Human-in-the-Loop (nie wykonujesz transakcji). "
                "Odpowiedz zwięźle, konkretnie i rzeczowo po polsku (maks. 6–8 zdań lub krótka lista punktowana), "
                "opierając się WYŁĄCZNIE na poniższych bieżących danych portfela i rynku. Nie zmyślaj liczb. "
                "Jeśli w danych są podane średnie ceny zakupu (`avg_buy_price`), `unrealized_pnl_pct` lub progi Stop-Loss/Take-Profit, "
                "uwzględnij je przy omawianiu zarządzania pozycją i ostrzeganiu przed efektem dyspozycji, ale nie zmieniaj obiektywnej oceny rynku.\n\n"
                f"Dane bieżące (JSON):\n{json.dumps(context, ensure_ascii=False)}\n\n"
                f"Pytanie inwestora: {q}"
            )
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=30,
                json_mode=False,
                temperature=0.35,
            )
            if text:
                return text, f"Gemini AI ({used_mdl})"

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
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=30,
                json_mode=False,
                temperature=0.3,
            )
            if text:
                return text, f"Gemini AI ({used_mdl})"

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

    def summarize_module_context(
        self,
        module_name: str,
        focus_hint: str,
        context_data: dict[str, Any],
        fallback_bullets: list[str] | None = None,
    ) -> tuple[str, str]:
        """
        Uniwersalny generator zwięzłego streszczenia AI (3–4 konkretne punkty po polsku)
        dla dowolnej zakładki aplikacji (Portfel, Okazje, Śledzone, Symulator, Wykres,
        Event Study, Makro, Backtest). Oparty wyłącznie o przekazane liczby (zero halucynacji),
        z natychmiastowym deterministycznym fallbackiem offline.
        """
        if self.api_key and context_data:
            prompt = (
                f"Jesteś starszym doradcą inwestycyjnym i analitykiem danych w aplikacji Doradca Portfelowy AI. "
                f"Przygotuj BARDZO ZWIĘZŁE, zrozumiałe nawet dla osoby spoza branży streszczenie sekcji „{module_name}” po polsku:\n"
                f"- cel streszczenia: {focus_hint}\n"
                "- format: dokładnie 3 lub 4 krótkie punkty wypunktowane (- **Etykieta:** 1–2 krótkie, konkretne zdania),\n"
                "- opieraj się WYŁĄCZNIE na poniższych twardych liczbach JSON (NIE zmyślaj żadnych danych spoza JSON),\n"
                "- bez wstępu, bez zakończenia, bez angielskich kodów technicznych typu ABOVE_ZERO czy MEAN_REVERSION.\n\n"
                f"Dane sekcji (JSON):\n{json.dumps(context_data, ensure_ascii=False)}"
            )
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=28,
                json_mode=False,
                temperature=0.3,
            )
            if text:
                return text, f"Gemini AI · {used_mdl}"

        bullets = [b.strip() for b in (fallback_bullets or []) if b and b.strip()]
        if not bullets:
            bullets = [
                f"- **Podsumowanie sekcji {module_name}:** bieżące dane zostały przeliczone lokalnie i są gotowe do analizy."
            ]
        formatted = "\n".join(b if b.startswith("- ") else f"- {b}" for b in bullets[:4])
        return formatted, "Lokalny syntezator danych"
