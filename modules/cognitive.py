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
import os
import re
import sqlite3
import threading
import time
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from typing import Any

import requests

from config import (
    ASSET_METADATA,
    DB_PATH,
    FINBERT_ALLOW_DOWNLOAD,
    FINBERT_MODEL_NAME,
    GEMINI_API_KEY,
    GEMINI_CACHE_TTL_QA_SEC,
    GEMINI_CACHE_TTL_RATIONALES_SEC,
    GEMINI_CACHE_TTL_SENTIMENT_SEC,
    GEMINI_CACHE_TTL_SUMMARY_SEC,
    GEMINI_DAILY_REQUEST_LIMIT,
    GEMINI_LITE_MODEL_NAME,
    GEMINI_MODEL_NAME,
    GEMINI_RPM_LIMIT,
    GPR_SPIKE_THRESHOLD,
    NLP_PROVIDER,
    SHARED_CACHE_DB_PATH,
    SMTP_DAILY_LIMIT,
    get_gemini_api_key,
)


GEMINI_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

GEMINI_LITE_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    GEMINI_MODEL_NAME,
)


def _compact_data(obj: Any, *, quantize: bool = False) -> Any:
    """Usuwa puste wartości None i zaokrągla liczby, aby oszczędzać tokeny wejściowe i stabilizować klucze cache."""
    if isinstance(obj, dict):
        return {
            k: _compact_data(v, quantize=quantize)
            for k, v in obj.items()
            if v is not None and v != ""
        }
    if isinstance(obj, list):
        return [_compact_data(v, quantize=quantize) for v in obj]
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        if quantize:
            # Zgrubne kwantyzowanie dla klucza cache (drobne wahania cen o ~0.2% nie kasują cache)
            if abs(obj) >= 1000:
                return round(obj, -1)
            if abs(obj) >= 100:
                return round(obj, 0)
            if abs(obj) >= 10:
                return round(obj, 1)
            return round(round(obj * 20.0) / 20.0, 2)
        return round(obj, 2) if abs(obj) >= 1 else round(obj, 4)
    return obj


def _compact_json(obj: Any, *, quantize: bool = False) -> str:
    """Serializuje JSON bez zbędnych spacji (oszczędność ~15–25% tokenów wejściowych)."""
    return json.dumps(_compact_data(obj, quantize=quantize), ensure_ascii=False, separators=(",", ":"), sort_keys=quantize)


class _GeminiCacheAndBudget:
    """
    Współdzielony między sesjami i restartami cache SQLite (L2) + RAM (L1) oraz strażnik limitów
    darmowego planu Google AI Studio (RPM, limit dzienny, cooldown 429 per model).
    """

    def __init__(self, db_path: str = SHARED_CACHE_DB_PATH):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._mem_cache: dict[str, tuple[str, str, float]] = {}
        self._rpm_window: deque[float] = deque()
        self._model_cooldown_until: dict[str, float] = {}
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        if not self._initialized:
            try:
                from database.cloud_profiles import bootstrap_shared_cache_db

                bootstrap_shared_cache_db(self.db_path)
            except Exception:
                pass
        db_dir = os.path.dirname(os.path.abspath(self.db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.execute("PRAGMA journal_mode=WAL;")
        if not self._initialized:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_response_cache (
                    cache_key TEXT PRIMARY KEY,
                    task_type TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_usage_daily (
                    day_utc TEXT PRIMARY KEY,
                    requests_count INTEGER NOT NULL DEFAULT 0,
                    cache_hits INTEGER NOT NULL DEFAULT 0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    output_tokens INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS smtp_usage_daily (
                    day_utc TEXT PRIMARY KEY,
                    sent_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()
            self._initialized = True
        return conn

    @staticmethod
    def _today_utc() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def get_cached(self, cache_key: str) -> tuple[str, str] | None:
        now = time.time()
        with self._lock:
            hit = self._mem_cache.get(cache_key)
            if hit is not None:
                text, mdl, exp = hit
                if exp > now:
                    return text, mdl
                self._mem_cache.pop(cache_key, None)

            try:
                with closing(self._connect()) as conn:
                    row = conn.execute(
                        "SELECT response_text, model_name, expires_at FROM gemini_response_cache WHERE cache_key = ?",
                        (cache_key,),
                    ).fetchone()
                    if row and float(row[2]) > now:
                        text, mdl, exp = str(row[0]), str(row[1]), float(row[2])
                        if len(self._mem_cache) > 512:
                            self._mem_cache.clear()
                        self._mem_cache[cache_key] = (text, mdl, exp)
                        return text, mdl
            except Exception:
                return None
        return None

    def set_cached(self, cache_key: str, task_type: str, model_name: str, response_text: str, ttl_sec: int) -> None:
        if not cache_key or ttl_sec <= 0 or not response_text:
            return
        now = time.time()
        exp = now + ttl_sec
        with self._lock:
            if len(self._mem_cache) > 512:
                self._mem_cache.clear()
            self._mem_cache[cache_key] = (response_text, model_name, exp)
            try:
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT INTO gemini_response_cache (cache_key, task_type, model_name, response_text, created_at, expires_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        ON CONFLICT(cache_key) DO UPDATE SET
                            task_type = excluded.task_type,
                            model_name = excluded.model_name,
                            response_text = excluded.response_text,
                            created_at = excluded.created_at,
                            expires_at = excluded.expires_at
                        """,
                        (cache_key, task_type, model_name, response_text, now, exp),
                    )
                    # Okresowe czyszczenie wygasłych wpisów (tanie i bez blokowania)
                    if int(now) % 17 == 0:
                        conn.execute("DELETE FROM gemini_response_cache WHERE expires_at < ?", (now,))
                    conn.commit()
                self._sync_shared_cache_async()
            except Exception:
                pass

    def _sync_shared_cache_async(self) -> None:
        try:
            from database.cloud_profiles import schedule_shared_cache_sync

            schedule_shared_cache_sync(self.db_path)
        except Exception:
            pass

    def record_cache_hit(self) -> None:
        day = self._today_utc()
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT INTO gemini_usage_daily (day_utc, requests_count, cache_hits, prompt_tokens, output_tokens)
                        VALUES (?, 0, 1, 0, 0)
                        ON CONFLICT(day_utc) DO UPDATE SET cache_hits = cache_hits + 1
                        """,
                        (day,),
                    )
                    conn.commit()
            except Exception:
                pass

    def check_and_reserve_budget(self) -> tuple[bool, str]:
        now = time.time()
        day = self._today_utc()
        with self._lock:
            while self._rpm_window and (now - self._rpm_window[0]) > 60.0:
                self._rpm_window.popleft()
            if GEMINI_RPM_LIMIT > 0 and len(self._rpm_window) >= GEMINI_RPM_LIMIT:
                return False, f"Ochrona limitu darmowego planu ({GEMINI_RPM_LIMIT} zapytań/min) — użyto trybu lokalnego."

            try:
                with closing(self._connect()) as conn:
                    row = conn.execute(
                        "SELECT requests_count FROM gemini_usage_daily WHERE day_utc = ?",
                        (day,),
                    ).fetchone()
                    used_today = int(row[0]) if row else 0
                    if GEMINI_DAILY_REQUEST_LIMIT > 0 and used_today >= GEMINI_DAILY_REQUEST_LIMIT:
                        return (
                            False,
                            f"Osiągnięto dzienny budżet ochronny API Gemini ({used_today}/{GEMINI_DAILY_REQUEST_LIMIT}) — użyto trybu lokalnego.",
                        )
            except Exception:
                pass

            self._rpm_window.append(now)
            return True, ""

    def record_request(self, prompt_tokens: int = 0, output_tokens: int = 0) -> None:
        day = self._today_utc()
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    conn.execute(
                        """
                        INSERT INTO gemini_usage_daily (day_utc, requests_count, cache_hits, prompt_tokens, output_tokens)
                        VALUES (?, 1, 0, ?, ?)
                        ON CONFLICT(day_utc) DO UPDATE SET
                            requests_count = requests_count + 1,
                            prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                            output_tokens = output_tokens + excluded.output_tokens
                        """,
                        (day, max(0, int(prompt_tokens)), max(0, int(output_tokens))),
                    )
                    conn.commit()
                self._sync_shared_cache_async()
            except Exception:
                pass

    def is_model_in_cooldown(self, model_name: str) -> bool:
        with self._lock:
            return time.time() < self._model_cooldown_until.get(model_name, 0.0)

    def set_model_cooldown(self, model_name: str, seconds: float = 90.0) -> None:
        with self._lock:
            self._model_cooldown_until[model_name] = time.time() + max(15.0, float(seconds))

    def get_usage_stats(self) -> dict[str, int]:
        day = self._today_utc()
        stats = {
            "requests_today": 0,
            "daily_limit": GEMINI_DAILY_REQUEST_LIMIT,
            "cache_hits_today": 0,
            "prompt_tokens_today": 0,
            "output_tokens_today": 0,
        }
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    row = conn.execute(
                        "SELECT requests_count, cache_hits, prompt_tokens, output_tokens FROM gemini_usage_daily WHERE day_utc = ?",
                        (day,),
                    ).fetchone()
                    if row:
                        stats["requests_today"] = int(row[0] or 0)
                        stats["cache_hits_today"] = int(row[1] or 0)
                        stats["prompt_tokens_today"] = int(row[2] or 0)
                        stats["output_tokens_today"] = int(row[3] or 0)
            except Exception:
                pass
        return stats


    def check_and_record_smtp_send(self, limit_per_day: int = SMTP_DAILY_LIMIT) -> tuple[bool, str]:
        """Ochrona globalnego limitu wysyłek SMTP dziennie (zabezpieczenie konta nadawcy na Cloud Run)."""
        day = self._today_utc()
        with self._lock:
            try:
                with closing(self._connect()) as conn:
                    row = conn.execute(
                        "SELECT sent_count FROM smtp_usage_daily WHERE day_utc = ?",
                        (day,),
                    ).fetchone()
                    used = int(row[0]) if row else 0
                    if limit_per_day > 0 and used >= limit_per_day:
                        return False, f"Osiągnięto dzienny limit wysyłki e-mail serwera ({used}/{limit_per_day}) — raport zapisano w archiwum aplikacji."
                    conn.execute(
                        """
                        INSERT INTO smtp_usage_daily (day_utc, sent_count)
                        VALUES (?, 1)
                        ON CONFLICT(day_utc) DO UPDATE SET sent_count = sent_count + 1
                        """,
                        (day,),
                    )
                    conn.commit()
                self._sync_shared_cache_async()
                return True, ""
            except Exception:
                return True, ""


_GEMINI_STORE = _GeminiCacheAndBudget()


def check_and_record_smtp_budget() -> tuple[bool, str]:
    """Sprawdza i rezerwuje dzienny limit wysyłek e-mail po stronie serwera."""
    return _GEMINI_STORE.check_and_record_smtp_send()


def get_gemini_usage_stats() -> dict[str, int]:
    """Zwraca dzienne statystyki zużycia API Gemini i trafień cache (ochrona Free Tier)."""
    return _GEMINI_STORE.get_usage_stats()


def call_gemini_generate_content(
    prompt: str,
    api_key: str,
    model_name: str = GEMINI_MODEL_NAME,
    *,
    timeout: int = 35,
    json_mode: bool = False,
    temperature: float | None = 0.3,
    max_output_tokens: int | None = None,
    fallback_models: tuple[str, ...] = GEMINI_FALLBACK_MODELS,
    max_retries_per_model: int = 2,
    cache_key: str | None = None,
    cache_ttl_sec: int = 0,
    task_type: str = "generic",
    bypass_cache: bool = False,
) -> tuple[str | None, str, str]:
    """
    Zoptymalizowany pod kątem darmowego planu Google AI Studio klient Gemini REST API:
    - współdzielony cache SQLite + RAM (wielu użytkowników / odświeżeń = 0 dodatkowych tokenów),
    - twardy limit `maxOutputTokens` i strażnik budżetu dziennego/minutowego,
    - natychmiastowy cooldown 429 per model i przełączenie na rezerwowe Flash-Lite (osobna pula limitów),
    - `thinkingConfig: {thinkingBudget: 0}` dla serii 2.5 (bez zużywania tokenów na ukryte myślenie).
    """
    if not api_key:
        return None, model_name, "Brak GEMINI_API_KEY w pliku .env."

    if cache_key and cache_ttl_sec > 0 and not bypass_cache:
        cached = _GEMINI_STORE.get_cached(cache_key)
        if cached is not None:
            _GEMINI_STORE.record_cache_hit()
            return cached[0], f"{cached[1]} · cache", ""

    allowed, budget_err = _GEMINI_STORE.check_and_reserve_budget()
    if not allowed:
        return None, model_name, budget_err

    candidates = list(dict.fromkeys([model_name, *fallback_models]))
    active_candidates = [m for m in candidates if not _GEMINI_STORE.is_model_in_cooldown(m)]
    if not active_candidates:
        return None, model_name, "Modele Gemini w chwilowym odpoczynku po limicie 429 — użyto trybu lokalnego."

    last_err = "Nieznany błąd połączenia z Gemini API."

    for mdl in active_candidates:
        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{mdl}:generateContent"
        gen_cfg: dict[str, Any] = {}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        if temperature is not None:
            gen_cfg["temperature"] = temperature
        if max_output_tokens is not None and max_output_tokens > 0:
            gen_cfg["maxOutputTokens"] = int(max_output_tokens)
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
                    usage = data.get("usageMetadata") or {}
                    _GEMINI_STORE.record_request(
                        prompt_tokens=int(usage.get("promptTokenCount", 0) or 0),
                        output_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
                    )
                    cands = data.get("candidates") or []
                    if not cands:
                        last_err = f"{mdl}: pusta odpowiedź (brak kandydatów / filtr bezpieczeństwa)."
                        break
                    parts = (cands[0].get("content") or {}).get("parts") or []
                    text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict)).strip()
                    if text:
                        if cache_key and cache_ttl_sec > 0:
                            _GEMINI_STORE.set_cached(cache_key, task_type, mdl, text, cache_ttl_sec)
                        return text, mdl, ""
                    last_err = f"{mdl}: odpowiedź nie zawiera tekstu."
                    break

                if resp.status_code in {401, 403}:
                    return None, mdl, f"Błąd autoryzacji klucza GEMINI_API_KEY (HTTP {resp.status_code})."

                if resp.status_code in {400, 404}:
                    if resp.status_code == 404:
                        _GEMINI_STORE.set_model_cooldown(mdl, 3600.0)
                    last_err = f"{mdl}: HTTP {resp.status_code} (model lub parametr nieobsługiwany)."
                    break  # natychmiast przejdź do kolejnego modelu rezerwowego

                if resp.status_code == 429:
                    retry_hdr = resp.headers.get("Retry-After", "")
                    try:
                        cd_s = max(60.0, float(retry_hdr))
                    except Exception:
                        cd_s = 90.0
                    _GEMINI_STORE.set_model_cooldown(mdl, cd_s)
                    last_err = f"{mdl}: limit zapytań Gemini API (HTTP 429 — przełączono na model rezerwowy)."
                    break  # nie marnuj limitu na ponawianie tego samego modelu — natychmiast przejdź na rezerwowy

                if resp.status_code in {500, 502, 503, 504}:
                    last_err = f"{mdl}: chwilowe przeciążenie serwera Google (HTTP {resp.status_code})."
                    if attempt + 1 < max_retries_per_model:
                        time.sleep(1.2 * (attempt + 1))
                        continue
                    break

                last_err = f"{mdl}: nieoczekiwany status HTTP {resp.status_code}."
                break

            except requests.exceptions.Timeout:
                last_err = f"{mdl}: przekroczono czas oczekiwania ({timeout}s)."
                if attempt + 1 < max_retries_per_model:
                    time.sleep(0.8)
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


_FINBERT_SENTIMENT_CACHE: dict[str, tuple[float, str]] = {}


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

    def _resolve_local_model_dir(self) -> str:
        """Zwraca ścieżkę do wbudowanego w obraz katalogu FinBERT (np. `/app/models/finbert`), jeśli istnieje."""
        local_dir = os.getenv("FINBERT_LOCAL_DIR", "").strip()
        if local_dir and os.path.isfile(os.path.join(local_dir, "config.json")):
            return local_dir
        if os.path.isdir(self.model_name) and os.path.isfile(os.path.join(self.model_name, "config.json")):
            return self.model_name
        return ""

    def _is_model_cached_locally(self) -> bool:
        """Szybkie (<1ms) sprawdzenie wbudowanego katalogu lub cache HuggingFace przed kosztownym importem PyTorch."""
        if self._resolve_local_model_dir():
            return True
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
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer, pipeline

            try:
                torch.set_num_threads(min(2, os.cpu_count() or 2))
            except Exception:
                pass
            local_dir = self._resolve_local_model_dir()
            load_target = local_dir or self.model_name
            local_only = True if local_dir else (not self.allow_download)
            tokenizer = AutoTokenizer.from_pretrained(load_target, local_files_only=local_only)
            model = AutoModelForSequenceClassification.from_pretrained(load_target, local_files_only=local_only)
            model.eval()
            FinBERTSentimentAnalyzer._cached_pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=-1,
                top_k=None,
                truncation=True,
                max_length=256,
            )
            FinBERTSentimentAnalyzer._init_error = ""
            return True
        except Exception as exc:
            FinBERTSentimentAnalyzer._init_error = str(exc)
            return False

    @staticmethod
    def _parse_pipeline_output(raw_item: Any) -> tuple[float, str]:
        scores_list = raw_item[0] if (isinstance(raw_item, list) and raw_item and isinstance(raw_item[0], list)) else raw_item
        if isinstance(scores_list, dict):
            scores_list = [scores_list]
        probs = {str(item["label"]).lower(): float(item["score"]) for item in (scores_list or []) if isinstance(item, dict)}
        score = probs.get("positive", 0.0) - probs.get("negative", 0.0)
        score = float(max(-1.0, min(1.0, score)))
        label = "POSITIVE" if score >= 0.12 else ("NEGATIVE" if score <= -0.12 else "NEUTRAL")
        return round(score, 4), label

    def score_text(self, text: str) -> tuple[float, str]:
        if not text or not text.strip():
            return 0.0, "NEUTRAL"
        ck = _sentiment_cache_key(text)
        cached = _FINBERT_SENTIMENT_CACHE.get(ck)
        if cached is not None:
            return cached
        if not self._ensure_loaded():
            return self._fallback.score_text(text)

        try:
            outputs = FinBERTSentimentAnalyzer._cached_pipeline(text[:512])
            res = self._parse_pipeline_output(outputs)
            if len(_FINBERT_SENTIMENT_CACHE) > 2048:
                _FINBERT_SENTIMENT_CACHE.clear()
            _FINBERT_SENTIMENT_CACHE[ck] = res
            return res
        except Exception:
            return self._fallback.score_text(text)

    def score_batch(self, texts: list[str], batch_size: int = 16) -> list[tuple[float, str]]:
        """Szybkie wsadowe ocenianie na CPU z pamięcią podręczną L1 (3–4× szybciej niż pętla po 1 nagłówku)."""
        if not texts:
            return []
        if not self._ensure_loaded():
            return [self._fallback.score_text(t) for t in texts]

        results: list[tuple[float, str] | None] = [None] * len(texts)
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for idx, txt in enumerate(texts):
            if not (txt or "").strip():
                results[idx] = (0.0, "NEUTRAL")
                continue
            ck = _sentiment_cache_key(txt)
            hit = _FINBERT_SENTIMENT_CACHE.get(ck)
            if hit is not None:
                results[idx] = hit
            else:
                missing_idx.append(idx)
                missing_texts.append(txt[:512])

        if missing_texts:
            try:
                raw_outputs = FinBERTSentimentAnalyzer._cached_pipeline(missing_texts, batch_size=max(1, int(batch_size)))
                if len(_FINBERT_SENTIMENT_CACHE) > 2048:
                    _FINBERT_SENTIMENT_CACHE.clear()
                for idx, raw_out in zip(missing_idx, raw_outputs):
                    parsed = self._parse_pipeline_output(raw_out)
                    results[idx] = parsed
                    _FINBERT_SENTIMENT_CACHE[_sentiment_cache_key(texts[idx])] = parsed
            except Exception:
                for idx in missing_idx:
                    results[idx] = self.score_text(texts[idx])

        return [r if r is not None else self._fallback.score_text(texts[i]) for i, r in enumerate(results)]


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


def _get_cached_sentiment(text: str) -> tuple[float, str] | None:
    ck = _sentiment_cache_key(text)
    if ck in _GEMINI_SENTIMENT_CACHE:
        return _GEMINI_SENTIMENT_CACHE[ck]
    hit = _GEMINI_STORE.get_cached(f"sent:{ck}")
    if hit is not None:
        try:
            obj = json.loads(hit[0])
            pair = (float(obj[0]), str(obj[1]))
            _GEMINI_SENTIMENT_CACHE[ck] = pair
            _GEMINI_STORE.record_cache_hit()
            return pair
        except Exception:
            pass
    return None


def _save_cached_sentiment(text: str, score: float, label: str, model_name: str) -> None:
    ck = _sentiment_cache_key(text)
    _GEMINI_SENTIMENT_CACHE[ck] = (score, label)
    _GEMINI_STORE.set_cached(
        f"sent:{ck}",
        "sentiment",
        model_name,
        json.dumps([score, label], separators=(",", ":")),
        GEMINI_CACHE_TTL_SENTIMENT_SEC,
    )


class GeminiSentimentAnalyzer(SentimentProvider):
    """
    Analizator sentymentu oparty na Google Gemini API zoptymalizowany pod Free Tier:
    - domyślnie używa szybkiego modelu Flash-Lite (wyższe limity RPM/RPD, minimalny koszt),
    - trwały 7-dniowy cache SQLite dla każdego nagłówka (raz oceniony nagłówek nigdy nie zużywa już tokenów),
    - duże paczki (chunk_size=16, maks. 24 nowe teksty na cykl) + twardy limit `maxOutputTokens`.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = GEMINI_LITE_MODEL_NAME,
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
        cached_pair = _get_cached_sentiment(text)
        if cached_pair is not None:
            return cached_pair

        prompt = (
            'Oceń wydźwięk krypto/makro w JSON: {"score":<-1..1>,"label":"POSITIVE"|"NEGATIVE"|"NEUTRAL"}.\n'
            f"Tekst: {' '.join(text.split())[:260]}"
        )
        raw_text, used_mdl, err = call_gemini_generate_content(
            prompt=prompt,
            api_key=self.api_key,
            model_name=self.model_name,
            fallback_models=GEMINI_LITE_FALLBACK_MODELS,
            timeout=15,
            json_mode=True,
            temperature=0.1,
            max_output_tokens=64,
            max_retries_per_model=1,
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
                    _save_cached_sentiment(text, score, label, used_mdl)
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
        chunk_size: int = 16,
        max_uncached: int = 24,
    ) -> list[tuple[float, str] | None]:
        """
        Ocenia listę tekstów paczkami (chunk_size=16) z trwałym cache SQLite.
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
            cached_pair = _get_cached_sentiment(txt)
            if cached_pair is not None:
                results[idx] = cached_pair
                self.last_batch_gemini_hits += 1
            elif len(uncached_indices) < max_uncached:
                uncached_indices.append(idx)

        for start in range(0, len(uncached_indices), chunk_size):
            batch_idx = uncached_indices[start:start + chunk_size]
            numbered = "\n".join(
                f"{local_i}. {' '.join(texts[orig_i].split())[:180]}"
                for local_i, orig_i in enumerate(batch_idx)
            )
            prompt = (
                "Oceń wydźwięk krypto/makro każdego tekstu [-1.0..+1.0]. "
                'Zwróć wyłącznie tablicę JSON: [{"id":0,"score":-0.4,"label":"NEGATIVE"},...]\n'
                f"{numbered}"
            )
            raw_text, used_mdl, err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                fallback_models=GEMINI_LITE_FALLBACK_MODELS,
                timeout=24,
                json_mode=True,
                temperature=0.1,
                max_output_tokens=min(720, 48 * len(batch_idx) + 64),
                max_retries_per_model=1,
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
                _save_cached_sentiment(texts[orig_i], sc, lbl, used_mdl)
                results[orig_i] = (sc, lbl)
                self.last_batch_gemini_hits += 1

        return results

    def score_batch(self, texts: list[str], chunk_size: int = 16, max_uncached: int = 24) -> list[tuple[float, str]]:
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
        model_name: str = GEMINI_LITE_MODEL_NAME,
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

    def score_batch(self, texts: list[str], chunk_size: int = 16, max_uncached: int = 24) -> list[tuple[float, str]]:
        if not texts:
            return []
        fb_ready = self.finbert._ensure_loaded()
        if fb_ready:
            if isinstance(self.finbert, FinBERTSentimentAnalyzer):
                fb_results: list[tuple[float, str] | None] = list(self.finbert.score_batch(texts))
            else:
                fb_results = [self.finbert.score_text(t) for t in texts]
        else:
            fb_results = [None] * len(texts)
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
    """
    Fabryka dostawców NLP umożliwiająca łatwą zmianę silnika z UI lub .env.
    Tryb domyślny ('auto' / 'finbert_gemini') automatycznie wybiera najlepszą dostępną konfigurację:
    FinBERT + Gemini (55%/45%) → FinBERT → Google Gemini → Leksykon.
    """
    selected = (mode or NLP_PROVIDER or "finbert_gemini").lower().strip()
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
    # Tryb 'auto': wybiera najlepszy dostępny model (FinBERT+Gemini -> FinBERT -> Gemini -> Leksykon)
    fb = FinBERTSentimentAnalyzer(allow_download=allow_finbert_download)
    fb_ok = fb._ensure_loaded()
    gem = GeminiSentimentAnalyzer(offline_mode=offline_mode)
    gem_ok = gem.is_available()
    if fb_ok and gem_ok:
        return FinBERTGeminiEnsembleAnalyzer(
            finbert_provider=fb,
            gemini_provider=gem,
            offline_mode=offline_mode,
        )
    if fb_ok:
        return fb
    if gem_ok:
        return gem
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


def _fmt_price_compact(val: float | None) -> str:
    if val is None or val <= 0:
        return ""
    if val >= 1000:
        return f"${val:,.0f}"
    if val >= 1:
        return f"${val:,.2f}"
    return f"${val:.4f}"


def _action_plan_pl(
    rec: Recommendation,
    var95: float,
    personal: dict[str, Any] | None = None,
) -> str:
    """Konkretna, spersonalizowana wskazówka działania w paradygmacie Human-in-the-Loop."""
    p = personal or {}
    val_usd = float(p.get("value_usd") or 0.0)
    w_pct = float(p.get("weight_pct") or 0.0)
    liq_usd = float(p.get("liquid_capital_usd") or 0.0)
    liq_pct = float(p.get("liquid_share_pct") or 0.0)
    pnl_pct = p.get("unrealized_pnl_pct")
    avg_buy = p.get("avg_buy_price")
    sl_tp_trig = str(p.get("sl_tp_trigger") or "")
    sl_tp_th = p.get("sl_tp_threshold_pct")

    def _usd_range(lo_frac: float, hi_frac: float, base: float) -> str:
        if base < 50:
            return ""
        return f" (ok. ${base * lo_frac:,.0f}–${base * hi_frac:,.0f})"

    # Kontekst psychologiczny / SL-TP (bez zmieniania obiektywnego sygnału rynkowego)
    pnl_note = ""
    if sl_tp_trig == "STOP_LOSS" and pnl_pct is not None and sl_tp_th is not None:
        pnl_note = f" Uwaga: osiągnięto Twój próg Stop-Loss ({float(pnl_pct):+.1f}% ≤ {float(sl_tp_th):+.0f}%) — chroń kapitał przed efektem kosztu utopionego."
    elif sl_tp_trig == "TAKE_PROFIT" and pnl_pct is not None and sl_tp_th is not None:
        pnl_note = f" Uwaga: przekroczono Twój próg Take-Profit ({float(pnl_pct):+.1f}% ≥ {float(sl_tp_th):+.0f}%) — warto zabezpieczyć część zysku."
    elif avg_buy and pnl_pct is not None and rec.scope == "PORTFOLIO":
        if float(pnl_pct) <= -15.0:
            pnl_note = f" Twoja pozycja jest na {float(pnl_pct):+.1f}% (śr. zakup {_fmt_price_compact(float(avg_buy))}) — unikaj emocjonalnego uśredniania w spadku."
        elif float(pnl_pct) >= 25.0:
            pnl_note = f" Pozycja daje już {float(pnl_pct):+.1f}% zysku (śr. zakup {_fmt_price_compact(float(avg_buy))}) — możesz rozważyć częściową realizację lub kroczący Stop-Loss."

    if rec.protective_override:
        if rec.action == "SPRZEDAJ":
            amt = _usd_range(0.25, 0.45, val_usd)
            wt_txt = f" ({w_pct:.0f}% portfela)" if w_pct >= 1 else ""
            return f"Plan HITL: rozważ redukcję 25–45% pozycji{wt_txt}{amt} do bufora USDT/PAXG i wstrzymaj zakupy do wygaśnięcia szoku.{pnl_note}"
        return f"Plan HITL: wstrzymaj nowe wejścia i chroń wolny kapitał (${liq_usd:,.0f} w rezerwie) do czasu uspokojenia wiadomości i indeksu GPR.{pnl_note}"
    if rec.rule_triggered == "SAFE_HAVEN_ROTATION":
        return f"Plan HITL: utrzymuj lub zwiększ udział bezpiecznej przystani (obecnie płynność {liq_pct:.0f}% portfela), aby amortyzować zmienność."
    if rec.rule_triggered == "SAFE_HAVEN_BUFFER":
        return f"Plan HITL: zachowaj ten bufor płynności ({w_pct:.0f}% portfela) na przyszłe okazje po korekcie lub ochronę przed zmiennością."
    if rec.action == "SILNE KUP":
        if liq_usd > 0 and liq_pct < 8.0 and rec.scope != "SAFE_HAVEN":
            return f"Plan HITL: silna zgodność sygnałów, ale niska rezerwa gotówki ({liq_pct:.0f}% / ${liq_usd:,.0f}) — ewentualne wejście rozważ przez rotację z nadważonej pozycji.{pnl_note}"
        tranche = _usd_range(0.15, 0.25, liq_usd) if liq_usd >= 200 else ""
        size_hint = "mniejszymi transzami DCA (podwyższony VaR)" if var95 >= 4.5 else "w 2–3 transzach DCA"
        return f"Plan HITL: pełna zgodność sygnałów — rozważ stopniowe wejście {size_hint}{tranche}.{pnl_note}"
    if rec.action == "KUP":
        if w_pct >= 35.0:
            return f"Plan HITL: sygnał popytowy, ale {rec.symbol} stanowi już {w_pct:.0f}% portfela — zamiast mocno dokupować, pilnuj dywersyfikacji (HHI).{pnl_note}"
        tranche = _usd_range(0.10, 0.20, liq_usd) if liq_usd >= 200 else ""
        return f"Plan HITL: przewaga popytu — rozważ ostrożne dokupienie w transzach{tranche} lub obserwację wsparcia.{pnl_note}"
    if rec.action == "SPRZEDAJ":
        amt = _usd_range(0.20, 0.35, val_usd)
        wt_txt = f" ({w_pct:.0f}% portfela)" if w_pct >= 1 else ""
        return f"Plan HITL: rozważ redukcję 20–35% pozycji{wt_txt}{amt} do USDT/PAXG (sprawdź wpływ na VaR i 19% PIT-38 w Symulatorze sprzedaży).{pnl_note}"
    if rec.action == "WSTRZYMAJ SIĘ":
        return f"Plan HITL: wstrzymaj się z zakupem i zachowaj wolny kapitał do czasu wyraźniejszego zwrotu trendu oraz poprawy sentymentu.{pnl_note}"
    wt_txt = f" ({w_pct:.0f}% portfela)" if w_pct >= 1 else ""
    return f"Plan HITL: utrzymuj bieżącą pozycję{wt_txt} bez gwałtownych ruchów i kontroluj zachowanie kursu wobec średnich SMA.{pnl_note}"


def _invalidation_condition_pl(
    rec: Recommendation,
    macro: BehavioralMacroSnapshot,
    technical_details: dict[str, Any] | None = None,
) -> str:
    """Krótki, mierzalny warunek z konkretnymi poziomami cenowymi SMA20/SMA50, który zmieni rekomendację."""
    td = technical_details or {}
    sma20_s = _fmt_price_compact(td.get("sma_20") or td.get("sma_short"))
    sma50_s = _fmt_price_compact(td.get("sma_50") or td.get("sma_long"))
    sma20_ref = f"SMA20 ({sma20_s})" if sma20_s else "SMA20"
    sma50_ref = f"SMA50 ({sma50_s})" if sma50_s else "SMA50"

    if rec.protective_override:
        return f"Spadek GPR poniżej 1.25× MA30 oraz poprawa sentymentu NLP powyżej -0.10 (przy utrzymaniu kursu nad {sma20_ref}) zdejmą blokadę ochronną."
    if rec.rule_triggered in {"SAFE_HAVEN_ROTATION", "SAFE_HAVEN_BUFFER"}:
        return "Uspokojenie zmienności (VaR portfela w normie) i pojawienie się potwierdzonych sygnałów KUP pozwolą stopniowo uruchomić rezerwę."
    if rec.action == "SPRZEDAJ":
        return f"Powrót kursu powyżej {sma20_ref} (technika > +0.10) oraz wygaśnięcie negatywnych newsów zmienią sygnał na TRZYMAJ/KUP."
    if rec.action in {"KUP", "SILNE KUP"}:
        return f"Spadek kursu pod {sma20_ref} (technika < 0), przegrzanie RSI > 70 lub skok ryzyka GPR zneutralizują zalecenie zakupu."
    if rec.action == "WSTRZYMAJ SIĘ":
        return f"Trwałe wybicie nad {sma20_ref} (technika ≥ +0.20) przy co najmniej neutralnym NLP (≥ +0.10) otworzy sygnał KUP."
    if macro.gpr_is_elevated:
        return f"Uspokojenie napięć GPR i wybicie nad {sma20_ref} przesuną ocenę na KUP; utrata {sma50_ref} i spadek wyniku poniżej -0.25 na SPRZEDAJ."
    return f"Wybicie nad {sma20_ref} przy wsparciu NLP przesunie ocenę na KUP, a spadek pod {sma50_ref} lub szok GPR — na SPRZEDAJ."


class TemplateRationaleProvider(RationaleProvider):
    """Buduje przejrzyste, spersonalizowane (4 krótkie punkty) uzasadnienia w języku polskim."""

    def generate_rationale(
        self,
        recommendation: Recommendation,
        technical_details: dict[str, Any],
        cognitive_details: dict[str, Any],
        macro_snapshot: BehavioralMacroSnapshot,
    ) -> str:
        lines: list[str] = []
        var95 = float(technical_details.get("var_95_daily_pct", 0.0) or 0.0)
        personal = technical_details.get("personal_context") if isinstance(technical_details, dict) else None
        plan_txt = _action_plan_pl(recommendation, var95, personal=personal if isinstance(personal, dict) else None)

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

        # 4. Warunek zmiany decyzji (z konkretnymi poziomami SMA20/SMA50)
        lines.append(
            f"**Co zmieni decyzję:** {_invalidation_condition_pl(recommendation, macro_snapshot, technical_details)}"
        )

        return "\n".join(lines)


class GeminiRationaleProvider(RationaleProvider):
    """
    Generuje spersonalizowane, kontekstowe uzasadnienia i podsumowanie portfela przez Gemini API.
    Zoptymalizowany pod Free Tier: 1 zbiorcze zapytanie z twardym limitem tokenów, zwartym JSON
    oraz 45-minutowym cache SQLite współdzielonym między użytkownikami.
    """

    def __init__(self, api_key: str | None = None, model_name: str = GEMINI_MODEL_NAME):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name
        self._fallback = TemplateRationaleProvider()
        self.last_error: str = ""
        self.last_used_gemini: bool = False

    def _call_gemini(
        self,
        prompt: str,
        timeout: int = 40,
        json_mode: bool = False,
        max_output_tokens: int | None = None,
        cache_key: str | None = None,
        cache_ttl_sec: int = 0,
        task_type: str = "rationale",
    ) -> str:
        text, used_mdl, err = call_gemini_generate_content(
            prompt=prompt,
            api_key=self.api_key,
            model_name=self.model_name,
            timeout=timeout,
            json_mode=json_mode,
            temperature=0.3,
            max_output_tokens=max_output_tokens,
            cache_key=cache_key,
            cache_ttl_sec=cache_ttl_sec,
            task_type=task_type,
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

        sig_payload = {
            "id": recommendation.coingecko_id,
            "act": recommendation.action,
            "rule": recommendation.rule_triggered,
            "tech": recommendation.technical_score,
            "rsi": technical_details.get("rsi"),
            "var95": technical_details.get("var_95_daily_pct"),
            "nlp": recommendation.sentiment_score,
            "gpr": macro_snapshot.gpr_spike_ratio,
            "fg": macro_snapshot.fear_greed_value,
        }
        ck = "rat1:" + hashlib.sha256(_compact_json(sig_payload, quantize=True).encode("utf-8")).hexdigest()[:24]
        hl = [str(h.get("title", ""))[:90] for h in (cognitive_details.get("top_headlines") or [])[:2]]
        prompt = (
            "Doradca portfelowy AI (HITL). Napisz zwięzłe uzasadnienie po polsku (bez kodów EN typu ABOVE_ZERO) "
            "w dokładnie 4 liniach (po 1 krótkim zdaniu):\n"
            "**Wniosek i plan działania:** ...\n**Technika i ryzyko:** ...\n"
            "**Sentyment i makro:** ...\n**Co zmieni decyzję:** ...\n"
            f"Dane:{_compact_json(sig_payload)} News:{_compact_json(hl)}"
        )
        try:
            text = self._call_gemini(
                prompt,
                timeout=16,
                max_output_tokens=260,
                cache_key=ck,
                cache_ttl_sec=GEMINI_CACHE_TTL_RATIONALES_SEC,
                task_type="single_rationale",
            )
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
                "sma20": it.get("sma_20"),
                "sma50": it.get("sma_50"),
                "atr_pct": it.get("atr_pct"),
                "nlp": it["sentiment_score"],
                "headline": (it.get("top_headline") or "")[:85],
            }
            if it.get("weight_pct"):
                row["weight_pct"] = it["weight_pct"]
            if it.get("value_usd"):
                row["value_usd"] = it["value_usd"]
            if it.get("avg_buy_price"):
                row["avg_buy_price"] = it["avg_buy_price"]
                row["current_price"] = it.get("current_price")
                row["unrealized_pnl_pct"] = it.get("unrealized_pnl_pct")
                row["unrealized_pnl_usd"] = it.get("unrealized_pnl_usd")
                if it.get("sl_tp_trigger"):
                    row["sl_tp_trigger"] = it["sl_tp_trigger"]
                    row["sl_tp_threshold_pct"] = it.get("sl_tp_threshold_pct")
            compact_items.append(row)

        macro_compact = {
            "fg": round(macro_snapshot.fear_greed_value),
            "fg_lbl": macro_snapshot.fear_greed_label,
            "gpr": round(macro_snapshot.gpr_value, 1),
            "gpr_x": round(macro_snapshot.gpr_spike_ratio, 2),
            "gpr_hi": bool(macro_snapshot.gpr_is_elevated),
        }
        cache_sig = _compact_json(
            {"p": portfolio_summary_data, "m": macro_compact, "i": compact_items},
            quantize=True,
        )
        ck = "batch_rat:" + hashlib.sha256(cache_sig.encode("utf-8")).hexdigest()[:28]

        prompt = (
            "Jesteś doświadczonym, empatycznym osobistym doradcą portfelowym AI (HITL). Pisz naturalnym, ludzkim językiem po polsku — "
            "nie recytuj suchych liczb jak tabela, lecz łącz wiadomości, nastroje i wskaźniki w zrozumiałe wnioski, szanse i ryzyka. "
            "Zwróć WYŁĄCZNIE poprawny JSON (bez ```):\n"
            '{"portfolio_summary":"Dokładnie 4 zwięzłe akapity oddzielone \\n (po 2 krótkie, ludzkie zdania każdy):\\n'
            '**Nastroje i długofalowy wpływ wiadomości:** streść dominujący ton i główne wątki z top_market_news — wskaż, co jest krótkotrwałym szumem, a co może wpływać na rynek długofalowo.\\n'
            '**Jak czytać to razem ze wskaźnikami:** połącz ten klimat informacyjny ze stanem technicznym portfela, ryzykiem (VaR/HHI) oraz makro (Fear & Greed, GPR) i wyjaśnij prosto, co z tego wynika.\\n'
            '**Szanse i główne ryzyka:** wskaż realne szanse na najbliższe dni/tygodnie oraz największe zagrożenia dla kapitału.\\n'
            '**Wniosek doradczy dla Ciebie na dziś:** spokojna, konkretna rekomendacja dopasowana do strategii (strategy_profile), płynności (liquid_capital_usd) i ewentualnego PnL.",'
            '"rationales":{"<id>":"**Wniosek i plan działania:** ...\\n**Technika i ryzyko:** ...\\n'
            '**Sentyment i makro:** ...\\n**Co zmieni decyzję:** ..."}}\n'
            "Reguły merytoryczne:\n"
            "- Pisz przystępnie i rzeczowo jak człowiek rozmawiający z klientem, bez kodów EN (ABOVE_ZERO, SAFE_HAVEN) i bez pustych ogólników typu 'monitoruj rynek'.\n"
            "- W opisach pojedynczych aktywów (maks. 1–2 zdania na punkt) nie powtarzaj mechanicznie samych liczb — tłumacz, CO układ wykresu i newsy oznaczają w praktyce, odnosząc się do udziału (weight_pct), kwoty (value_usd), płynności i strategii.\n"
            "- Jeśli podano avg_buy_price/unrealized_pnl_pct/sl_tp_trigger, wykorzystaj je wyłącznie do zarządzania pozycją, psychologii (efekt dyspozycji) i progów SL/TP (nie zmieniaj obiektywnej akcji).\n"
            "- W punkcie 'Co zmieni decyzję' podawaj konkretne poziomy cenowe z sma20/sma50 lub progi GPR/NLP.\n"
            f"Portfel:{_compact_json(portfolio_summary_data)}\n"
            f"Makro:{_compact_json(macro_compact)}\n"
            f"Aktywa:{_compact_json(compact_items)}"
        )
        max_out = min(2900, 680 + 225 * len(compact_items))
        try:
            raw = self._call_gemini(
                prompt,
                timeout=38,
                json_mode=True,
                max_output_tokens=max_out,
                cache_key=ck,
                cache_ttl_sec=GEMINI_CACHE_TTL_RATIONALES_SEC,
                task_type="batch_rationales",
            )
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
    Konwersacyjny asystent Q&A i generator streszczeń zoptymalizowany pod Free Tier
    (zwarte JSON, limity maxOutputTokens i współdzielony cache SQLite).
    """

    def __init__(self, api_key: str | None = None, model_name: str = GEMINI_MODEL_NAME):
        self.api_key = (api_key if api_key is not None else get_gemini_api_key()) or GEMINI_API_KEY
        self.model_name = model_name

    def answer_question(self, question: str, context: dict[str, Any], *, bypass_cache: bool = False) -> tuple[str, str]:
        """Zwraca krotkę (odpowiedź_tekstowa, źródło_silnika)."""
        q = (question or "").strip()
        if not q:
            return "Wpisz pytanie dotyczące Twojego portfela lub bieżącej sytuacji rynkowej.", "local"

        if self.api_key:
            q_norm = " ".join(q.lower().split())[:220]
            ck = "qa:" + hashlib.sha256(
                (q_norm + "|" + _compact_json(context, quantize=True)).encode("utf-8")
            ).hexdigest()[:28]
            prompt = (
                "Doradczy asystent portfelowy AI (HITL, tylko odczyt). "
                "Odpowiedz krótko i rzeczowo po polsku (maks. 5–7 zdań lub punkty) WYŁĄCZNIE na podstawie danych JSON. "
                "Nie wymyślaj liczb. avg_buy_price/PnL/SL-TP traktuj jako kontekst zarządzania pozycją.\n"
                f"Dane:{_compact_json(context)}\nPytanie:{q[:400]}"
            )
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=26,
                json_mode=False,
                temperature=0.3,
                max_output_tokens=480,
                cache_key=ck,
                cache_ttl_sec=GEMINI_CACHE_TTL_QA_SEC,
                task_type="qa_chat",
                bypass_cache=bypass_cache,
            )
            if text:
                return text, f"Gemini AI ({used_mdl})"

        # Deterministyczny fallback offline (odpowiedź na podstawie twardych liczb z kontekstu)
        risk = context.get("portfolio_risk", {})
        macro = context.get("macro", {})
        recs = context.get("portfolio_recommendations", [])
        rec_summary = ", ".join(f"{r['symbol']}: {r['action']}" for r in recs[:6]) or "brak rekomendacji"
        fallback = (
            f"**Podsumowanie z lokalnych danych (tryb lokalny / limit API):**\n"
            f"- Wartość portfela: **${risk.get('total_value_usd', 0):,.2f}** "
            f"(wolny kapitał: {risk.get('liquid_share_pct', 0):.1f}%, dzienny VaR 95%: **{risk.get('var_95_daily_pct', 0):.2f}%**, "
            f"HHI: {risk.get('hhi_concentration', 0):.2f}, Beta vs BTC: {risk.get('beta_vs_btc', 0):.2f}).\n"
            f"- Otoczenie makro: Fear & Greed = **{macro.get('fear_greed_value', 50):.0f}/100**, "
            f"indeks GPR = **{macro.get('gpr_value', 100):.1f} pkt** ({macro.get('gpr_spike_ratio', 1.0):.2f}x średniej 30D).\n"
            f"- Bieżące rekomendacje HITL: {rec_summary}."
        )
        return fallback, "Lokalny silnik danych"

    def summarize_news_feed(
        self,
        items: list[NewsItem],
        feed_label: str = "portale informacyjne",
        *,
        bypass_cache: bool = False,
    ) -> tuple[str, str]:
        """Generuje zwięzłe, 3–4 punktowe podsumowanie strumienia newsów/social po polsku (cache 30 min + fallback)."""
        if not items:
            return "Brak bieżących wiadomości do podsumowania.", "local"

        sample = items[:12]
        compact = [
            {
                "s": it.source,
                "t": (it.title or "")[:130],
                "nlp": round(it.gpr_adjusted_score, 2),
                "geo": 1 if it.is_geopolitical else 0,
            }
            for it in sample
        ]

        if self.api_key:
            ck = "news_sum:" + hashlib.sha256(
                (feed_label + "|" + _compact_json(compact, quantize=True)).encode("utf-8")
            ).hexdigest()[:28]
            prompt = (
                f"Analityk krypto/makro. Streść poniższe {len(compact)} wpisów ({feed_label}) po polsku w 3–4 krótkich punktach "
                "(- **Etykieta:** 1 zdanie): 1) nastrój i temat dnia, 2) impulsy pozytywne, 3) ryzyka makro/geo, 4) kluczowe aktywa. "
                f"Bez wstępu, tylko fakty z JSON.\n{_compact_json(compact)}"
            )
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=24,
                json_mode=False,
                temperature=0.25,
                max_output_tokens=360,
                cache_key=ck,
                cache_ttl_sec=GEMINI_CACHE_TTL_SUMMARY_SEC,
                task_type="news_summary",
                bypass_cache=bypass_cache,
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
        *,
        bypass_cache: bool = False,
    ) -> tuple[str, str]:
        """
        Uniwersalny generator zwięzłego streszczenia AI (3–4 konkretne punkty po polsku)
        z 30-minutowym współdzielonym cache SQLite i limitem maxOutputTokens.
        """
        if self.api_key and context_data:
            ck = "mod_sum:" + hashlib.sha256(
                (module_name + "|" + _compact_json(context_data, quantize=True)).encode("utf-8")
            ).hexdigest()[:28]
            prompt = (
                f"Doradca portfelowy. Streść sekcję „{module_name}” po polsku w 3–4 krótkich punktach "
                f"(- **Etykieta:** 1–2 krótkie zdania). Cel: {focus_hint}. "
                "Tylko twarde liczby z JSON, bez wstępu i bez angielskich kodów technicznych.\n"
                f"{_compact_json(context_data)}"
            )
            text, used_mdl, _err = call_gemini_generate_content(
                prompt=prompt,
                api_key=self.api_key,
                model_name=self.model_name,
                timeout=24,
                json_mode=False,
                temperature=0.25,
                max_output_tokens=360,
                cache_key=ck,
                cache_ttl_sec=GEMINI_CACHE_TTL_SUMMARY_SEC,
                task_type="module_summary",
                bypass_cache=bypass_cache,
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
