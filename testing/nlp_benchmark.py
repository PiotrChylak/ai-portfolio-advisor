"""
Laboratorium Porównawcze Modeli NLP (Rozdz. 2.3.2 i Rozdz. 3–4 pracy magisterskiej):
Umożliwia bezpośrednie porównanie trzech silników analizy sentymentu na identycznej próbie nagłówków:
  1. LexiconSentimentAnalyzer (szybki, deterministyczny słownik finansowo-geopolityczny),
  2. FinBERTSentimentAnalyzer (ProsusAI/finbert — Araci, 2019),
  3. GeminiSentimentAnalyzer (Google Gemini 2.5 Flash — ocena kontekstowa LLM).

Wyznacza czas przetwarzania (ms/nagłówek), rozkład klas (POSITIVE/NEUTRAL/NEGATIVE),
średni sentyment oraz współczynnik zgodności kierunków między modelami (gotowe do eksportu CSV).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import requests

from config import FINBERT_MODEL_NAME, GEMINI_MODEL_NAME, get_gemini_api_key
from core.models import NewsItem
from modules.cognitive import FinBERTSentimentAnalyzer, LexiconSentimentAnalyzer


@dataclass
class NLPBenchmarkResult:
    """Wynik porównania silników NLP na próbie wiadomości."""
    headlines_df: pd.DataFrame
    summary_df: pd.DataFrame
    agreement_matrix: dict[str, float] = field(default_factory=dict)
    engines_active: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def is_finbert_cached() -> bool:
    """Sprawdza bez ładowania PyTorch, czy model ProsusAI/finbert znajduje się w lokalnym cache."""
    return FinBERTSentimentAnalyzer(allow_download=False)._is_model_cached_locally()


def download_and_warm_finbert() -> tuple[bool, str]:
    """Pobiera i inicjalizuje model ProsusAI/finbert z HuggingFace do lokalnego cache."""
    analyzer = FinBERTSentimentAnalyzer(model_name=FINBERT_MODEL_NAME, allow_download=True)
    FinBERTSentimentAnalyzer._init_attempted = False
    ok = analyzer._ensure_loaded()
    if ok:
        return True, f"Pobrano i załadowano model {FINBERT_MODEL_NAME} do lokalnego cache."
    return False, f"Nie udało się pobrać FinBERT: {FinBERTSentimentAnalyzer._init_error}"


def _batch_gemini_sentiment(texts: list[str], api_key: str, model_name: str = GEMINI_MODEL_NAME) -> list[tuple[float, str]] | None:
    """Ocenia paczkę nagłówków jednym zbiorczym zapytaniem do Gemini (szybko i bez limitu RPM)."""
    if not api_key or not texts:
        return None
    indexed = [{"id": i, "text": t[:220]} for i, t in enumerate(texts)]
    prompt = (
        "Oceń wydźwięk rynkowy każdego z poniższych nagłówków dla rynku kryptowalut i makroekonomii. "
        "Zwróć WYŁĄCZNIE poprawną tablicę JSON o dokładnie takiej samej liczbie elementów: "
        '[{"id": 0, "score": <-1.0..1.0>, "label": "POSITIVE"|"NEGATIVE"|"NEUTRAL"}, ...].\n\n'
        f"Nagłówki: {json.dumps(indexed, ensure_ascii=False)}"
    )
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    try:
        resp = requests.post(
            endpoint,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseMimeType": "application/json",
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            },
            timeout=35,
        )
        if resp.status_code != 200:
            return None
        raw = str(resp.json()["candidates"][0]["content"]["parts"][0]["text"])
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if not match:
            return None
        arr = json.loads(match.group(0))
        by_id = {int(x["id"]): x for x in arr if isinstance(x, dict) and "id" in x}
        out: list[tuple[float, str]] = []
        for i in range(len(texts)):
            item = by_id.get(i, {})
            sc = round(float(max(-1.0, min(1.0, float(item.get("score", 0.0))))), 4)
            lbl = str(item.get("label", "NEUTRAL")).upper()
            if lbl not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
                lbl = "POSITIVE" if sc >= 0.12 else ("NEGATIVE" if sc <= -0.12 else "NEUTRAL")
            out.append((sc, lbl))
        return out
    except Exception:
        return None


def run_nlp_comparison(
    news_items: list[NewsItem],
    sample_size: int = 12,
    include_finbert: bool = True,
    include_gemini: bool = True,
) -> NLPBenchmarkResult:
    """Porównuje Leksykon, FinBERT (jeśli w cache) oraz Gemini (jeśli klucz w .env) na tych samych nagłówkach."""
    sample = [n for n in news_items if n.title][:sample_size]
    if not sample:
        return NLPBenchmarkResult(headlines_df=pd.DataFrame(), summary_df=pd.DataFrame())

    texts = [f"{n.title}. {n.summary[:140]}" for n in sample]
    rows: list[dict[str, Any]] = [
        {"Źródło": n.source, "Nagłówek": n.title[:105]}
        for n in sample
    ]
    summary_rows: list[dict[str, Any]] = []
    engines_active: list[str] = []
    notes: list[str] = []
    labels_by_engine: dict[str, list[str]] = {}

    # 1. Leksykon (zawsze dostępny)
    lex = LexiconSentimentAnalyzer()
    t0 = time.perf_counter()
    lex_res = [lex.score_text(t) for t in texts]
    lex_ms = (time.perf_counter() - t0) * 1000.0
    engines_active.append("Leksykon")
    labels_by_engine["Leksykon"] = [lbl for _, lbl in lex_res]
    for i, (sc, lbl) in enumerate(lex_res):
        rows[i]["Leksykon (wynik)"] = round(sc, 3)
        rows[i]["Leksykon (klasa)"] = lbl
    summary_rows.append(_build_summary_row("Leksykon (słownik PL/EN)", lex_res, lex_ms))

    # 2. FinBERT (jeśli dostępny lokalnie w cache)
    if include_finbert:
        if is_finbert_cached():
            fb = FinBERTSentimentAnalyzer(allow_download=False)
            t0 = time.perf_counter()
            fb_res = [fb.score_text(t) for t in texts]
            fb_ms = (time.perf_counter() - t0) * 1000.0
            engines_active.append("FinBERT")
            labels_by_engine["FinBERT"] = [lbl for _, lbl in fb_res]
            for i, (sc, lbl) in enumerate(fb_res):
                rows[i]["FinBERT (wynik)"] = round(sc, 3)
                rows[i]["FinBERT (klasa)"] = lbl
            summary_rows.append(_build_summary_row("FinBERT (ProsusAI/finbert)", fb_res, fb_ms))
        else:
            notes.append("FinBERT nie jest jeszcze pobrany w lokalnym cache — użyj przycisku „Pobierz FinBERT”, aby włączyć go do porównania.")

    # 3. Gemini API (zbiorczym zapytaniem, jeśli klucz w .env)
    if include_gemini:
        key = get_gemini_api_key()
        if key:
            t0 = time.perf_counter()
            gem_res = _batch_gemini_sentiment(texts, key)
            gem_ms = (time.perf_counter() - t0) * 1000.0
            if gem_res:
                engines_active.append("Gemini")
                labels_by_engine["Gemini"] = [lbl for _, lbl in gem_res]
                for i, (sc, lbl) in enumerate(gem_res):
                    rows[i]["Gemini (wynik)"] = round(sc, 3)
                    rows[i]["Gemini (klasa)"] = lbl
                summary_rows.append(_build_summary_row(f"Gemini ({GEMINI_MODEL_NAME})", gem_res, gem_ms))
            else:
                notes.append("Zapytanie do Gemini API nie powiodło się (brak sieci lub limit API).")
        else:
            notes.append("Brak GEMINI_API_KEY w .env — pominięto Gemini.")

    # Zgodność klasyfikacji między parami modeli
    agreement: dict[str, float] = {}
    eng_names = list(labels_by_engine.keys())
    for i in range(len(eng_names)):
        for j in range(i + 1, len(eng_names)):
            a, b = eng_names[i], eng_names[j]
            la, lb = labels_by_engine[a], labels_by_engine[b]
            matches = sum(1 for x, y in zip(la, lb) if x == y)
            agreement[f"{a} vs {b}"] = round((matches / max(1, len(la))) * 100.0, 1)

    return NLPBenchmarkResult(
        headlines_df=pd.DataFrame(rows),
        summary_df=pd.DataFrame(summary_rows),
        agreement_matrix=agreement,
        engines_active=engines_active,
        notes=notes,
    )


def _build_summary_row(name: str, results: list[tuple[float, str]], total_ms: float) -> dict[str, Any]:
    n = max(1, len(results))
    scores = [s for s, _ in results]
    labels = [l for _, l in results]
    return {
        "Model NLP": name,
        "Średni sentyment": round(sum(scores) / n, 3),
        "Pozytywne (%)": round(labels.count("POSITIVE") / n * 100.0, 1),
        "Neutralne (%)": round(labels.count("NEUTRAL") / n * 100.0, 1),
        "Negatywne (%)": round(labels.count("NEGATIVE") / n * 100.0, 1),
        "Czas łącznie (ms)": round(total_ms, 1),
        "Śr. czas / news (ms)": round(total_ms / n, 1),
    }
