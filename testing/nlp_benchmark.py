"""
Laboratorium Porównawcze Modeli NLP (Rozdz. 2.3.2 i Rozdz. 3–4 pracy magisterskiej):
Umożliwia bezpośrednie porównanie trzech silników analizy sentymentu na identycznej próbie nagłówków:
  1. LexiconSentimentAnalyzer (szybki, deterministyczny słownik finansowo-geopolityczny),
  2. FinBERTSentimentAnalyzer (ProsusAI/finbert — Araci, 2019),
  3. GeminiSentimentAnalyzer (Google Gemini Flash — ocena kontekstowa LLM z retry, fallbackiem i cache).

Wyznacza czas przetwarzania (ms/nagłówek), rozkład klas (POSITIVE/NEUTRAL/NEGATIVE),
średni sentyment oraz współczynnik zgodności kierunków między modelami (gotowe do eksportu CSV).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import html as html_lib
import json
import re
import time
from typing import Any

import pandas as pd

from config import FINBERT_MODEL_NAME, GEMINI_MODEL_NAME, get_gemini_api_key
from core.models import NewsItem
from modules.cognitive import (
    FinBERTSentimentAnalyzer,
    LexiconSentimentAnalyzer,
    call_gemini_generate_content,
)


# Cache ocen Gemini w pamięci procesu (oszczędza limit RPM przy wielokrotnym uruchamianiu porównania)
_GEMINI_HEADLINE_CACHE: dict[str, tuple[float, str, str]] = {}


def _clean_text(raw: str) -> str:
    txt = html_lib.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(txt.split())


def _cache_key(text: str) -> str:
    return hashlib.sha1(text.strip().lower().encode("utf-8")).hexdigest()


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


def _parse_gemini_sentiment_json(raw: str, expected_count: int) -> list[tuple[float, str]] | None:
    """Odporny parser JSON — obsługuje tablicę [...], obiekt {"items":[...]} oraz bloki ```json```."""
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
    fallback_seq: list[dict[str, Any]] = []
    for item in arr:
        if not isinstance(item, dict):
            continue
        fallback_seq.append(item)
        if "id" in item:
            try:
                by_id[int(item["id"])] = item
            except Exception:
                pass

    out: list[tuple[float, str]] = []
    for i in range(expected_count):
        item = by_id.get(i) or (fallback_seq[i] if i < len(fallback_seq) else {})
        raw_sc = item.get("score", 0.0)
        try:
            sc_num = float(str(raw_sc).replace(",", "."))
        except Exception:
            sc_num = 0.0
        sc = round(float(max(-1.0, min(1.0, sc_num))), 4)
        lbl = str(item.get("label", "NEUTRAL")).upper().strip()
        if lbl not in {"POSITIVE", "NEGATIVE", "NEUTRAL"}:
            lbl = "POSITIVE" if sc >= 0.12 else ("NEGATIVE" if sc <= -0.12 else "NEUTRAL")
        out.append((sc, lbl))
    return out


def _batch_gemini_sentiment(
    texts: list[str],
    api_key: str,
    model_name: str = GEMINI_MODEL_NAME,
    chunk_size: int = 12,
) -> tuple[list[tuple[float, str]] | None, str, str, int]:
    """
    Ocenia paczkę nagłówków w kawałkach (maks. 12 naraz) z cache w pamięci,
    automatycznym retry oraz przełączeniem na model rezerwowy (np. gemini-3.5-flash-lite).
    Zwraca: (wyniki | None, użyty_model, opis_błędu, liczba_trafień_cache).
    """
    if not api_key or not texts:
        return None, model_name, "Brak GEMINI_API_KEY lub pusty zestaw nagłówków.", 0

    clean_texts = [_clean_text(t)[:220] for t in texts]
    results: list[tuple[float, str] | None] = [None] * len(clean_texts)
    missing_indices: list[int] = []
    used_models: list[str] = []
    cache_hits = 0

    for i, ct in enumerate(clean_texts):
        ck = _cache_key(ct)
        cached = _GEMINI_HEADLINE_CACHE.get(ck)
        if cached is not None:
            results[i] = (cached[0], cached[1])
            used_models.append(cached[2])
            cache_hits += 1
        else:
            missing_indices.append(i)

    # Dziel brakujące nagłówki na lekkie paczki (max 12), aby uniknąć timeoutu i ucięcia JSON
    for start in range(0, len(missing_indices), chunk_size):
        chunk_idx = missing_indices[start : start + chunk_size]
        indexed = [{"id": local_i, "text": clean_texts[orig_i]} for local_i, orig_i in enumerate(chunk_idx)]
        prompt = (
            "Oceń wydźwięk rynkowy każdego z poniższych nagłówków dla rynku kryptowalut i makroekonomii. "
            "Zwróć WYŁĄCZNIE poprawną tablicę JSON o dokładnie takiej samej liczbie elementów: "
            '[{"id": 0, "score": <-1.0..1.0>, "label": "POSITIVE"|"NEGATIVE"|"NEUTRAL"}, ...].\n\n'
            f"Nagłówki: {json.dumps(indexed, ensure_ascii=False)}"
        )

        raw, used_mdl, err = call_gemini_generate_content(
            prompt=prompt,
            api_key=api_key,
            model_name=model_name,
            timeout=35,
            json_mode=True,
            temperature=0.15,
            max_retries_per_model=2,
        )
        if not raw:
            return None, used_mdl, err or "Brak odpowiedzi z Gemini API.", cache_hits

        parsed_chunk = _parse_gemini_sentiment_json(raw, expected_count=len(chunk_idx))
        if not parsed_chunk:
            return None, used_mdl, f"{used_mdl}: nie udało się sparsować odpowiedzi JSON z Gemini.", cache_hits

        used_models.append(used_mdl)
        for orig_i, (sc, lbl) in zip(chunk_idx, parsed_chunk):
            results[orig_i] = (sc, lbl)
            _GEMINI_HEADLINE_CACHE[_cache_key(clean_texts[orig_i])] = (sc, lbl, used_mdl)

        # Delikatna pauza między paczkami (ochrona limitu RPM na Free Tier)
        if start + chunk_size < len(missing_indices):
            time.sleep(0.45)

    final_model = used_models[-1] if used_models else model_name
    final_results = [(r[0], r[1]) if r is not None else (0.0, "NEUTRAL") for r in results]
    return final_results, final_model, "", cache_hits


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

    texts = [_clean_text(f"{n.title}. {n.summary[:140]}") for n in sample]
    rows: list[dict[str, Any]] = [
        {"Źródło": n.source, "Nagłówek": _clean_text(n.title)[:105]}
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

    # 3. Gemini API (zbiorczo, z retry, fallbackiem modelu i cache nagłówków)
    if include_gemini:
        key = get_gemini_api_key()
        if key:
            t0 = time.perf_counter()
            gem_res, used_mdl, err_detail, cache_hits = _batch_gemini_sentiment(texts, key)
            gem_ms = (time.perf_counter() - t0) * 1000.0
            if gem_res:
                engines_active.append("Gemini")
                labels_by_engine["Gemini"] = [lbl for _, lbl in gem_res]
                for i, (sc, lbl) in enumerate(gem_res):
                    rows[i]["Gemini (wynik)"] = round(sc, 3)
                    rows[i]["Gemini (klasa)"] = lbl
                summary_rows.append(_build_summary_row(f"Gemini ({used_mdl})", gem_res, gem_ms))
                if used_mdl != GEMINI_MODEL_NAME:
                    notes.append(
                        f"Model główny ({GEMINI_MODEL_NAME}) był chwilowo zajęty — użyto zapasowego modelu {used_mdl}."
                    )
                if cache_hits == len(texts):
                    notes.append("Wszystkie nagłówki były już w lokalnym cache Gemini (0 zapytań API — oszczędność limitu RPM).")
                elif cache_hits > 0:
                    notes.append(f"{cache_hits}/{len(texts)} nagłówków odczytano z cache Gemini (wysłano tylko nowe).")
            else:
                notes.append(f"Zapytanie do Gemini API nie powiodło się: {err_detail}")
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
