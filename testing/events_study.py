"""
Moduł Analizy Zdarzeń (Event Study) – Rozdz. 2.4 (Campbell, Lo & MacKinlay, 1997; McWilliams & Siegel, 1997).
Łączy historyczną linię kursu cenowego z punktowymi znacznikami kluczowych wiadomości RSS i wpisów Social,
obliczając ponadprzeciętne stopy zwrotu (Abnormal Returns – AR i CAR) wokół daty publikacji bodźca.

Obsługuje także:
- gwarantowane pokrycie ostatnich N dni sesyjnych (np. 3 ostatnie dni zawsze oznaczone),
- wykrywanie i oznaczanie dni największych wzrostów i spadków w całym oknie wykresu,
- opcjonalne, buforowane dociąganie historycznych nagłówków RSS dla kluczowych dni spoza lokalnego cache,
- limit znaczników na jeden dzień (brak nakładania 8 kropek w jednym punkcie wykresu).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from email.utils import parsedate_to_datetime
import html as html_lib
import re
from typing import Any
from urllib.parse import quote_plus

import feedparser
import numpy as np
import pandas as pd
import requests

from core.models import NewsItem
from modules.cognitive import LexiconSentimentAnalyzer, detect_geopolitical_context


_TRUSTED_SOCIAL_DOMAINS = (
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "economist.com",
    "cnbc.com",
    "decrypt.co",
    "protos.com",
)


def _is_social_news(item: NewsItem) -> bool:
    src = item.source or ""
    url = (item.url or "").lower()
    return (
        item.source_type in {"SOCIAL", "X_SOCIAL"}
        or src.startswith(("Reddit/", "Bluesky/", "Mastodon/", "X/"))
        or any(dom in url for dom in ("x.com/", "reddit.com/", "bsky.app/", "mastodon.social/"))
    )


def _clean_text(raw: str) -> str:
    txt = html_lib.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return " ".join(txt.split())


@dataclass
class EventMarker:
    """Punktowy znacznik wydarzenia na wykresie cenowym (z linkiem do źródła i miarą AR/CAR)."""
    timestamp: pd.Timestamp
    price: float
    title: str
    url: str
    source: str
    source_type: str
    sentiment_score: float
    gpr_adjusted_score: float
    sentiment_label: str
    is_geopolitical: bool
    return_1d_pct: float
    abnormal_return_1d_pct: float
    car_3d_pct: float
    is_anomaly: bool
    reason_tag: str = "Zdarzenie NLP"
    daily_move_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


def detect_major_move_dates(
    price_df: pd.DataFrame,
    max_up: int = 5,
    max_down: int = 5,
    min_move_pct: float = 3.0,
) -> dict[str, float]:
    """
    Wykrywa daty (YYYY-MM-DD) największych dziennych wzrostów i spadków w szeregu cenowym.
    Zwraca słownik {date_str: daily_return_pct}.
    """
    if price_df is None or len(price_df) < 4:
        return {}
    df = price_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
    df = df.sort_values("timestamp").reset_index(drop=True)
    ret_pct = df["price"].pct_change().fillna(0.0) * 100.0
    valid_rets = ret_pct.iloc[1:]
    if valid_rets.empty:
        return {}

    std_pct = float(valid_rets.std()) if len(valid_rets) >= 3 else 0.0
    # Dla aktywów mało zmiennych (np. PAXG) używamy niższego progu, ale nie schodzimy poniżej 1.4%
    eff_thresh = max(1.4, min(min_move_pct, max(1.5, 1.35 * std_pct)))
    if std_pct >= 2.2:
        eff_thresh = max(min_move_pct, min(5.5, 1.40 * std_pct))

    rows: list[tuple[int, str, float]] = []
    for i in range(1, len(df)):
        r = float(ret_pct.iloc[i])
        if abs(r) >= eff_thresh:
            rows.append((i, df.loc[i, "timestamp"].strftime("%Y-%m-%d"), r))

    # Jeśli rynek był bardzo spokojny, wybierz po prostu po 3 najsilniejsze sesje wzrostowe i spadkowe (>= 1.2%)
    if len(rows) < 4:
        fallback_rows = [
            (i, df.loc[i, "timestamp"].strftime("%Y-%m-%d"), float(ret_pct.iloc[i]))
            for i in range(1, len(df))
            if abs(float(ret_pct.iloc[i])) >= 1.2
        ]
        rows = fallback_rows

    ups = sorted([x for x in rows if x[2] > 0], key=lambda x: x[2], reverse=True)
    downs = sorted([x for x in rows if x[2] < 0], key=lambda x: x[2])

    picked: dict[str, float] = {}
    picked_indices: list[int] = []

    def _pick_spaced(pool: list[tuple[int, str, float]], limit: int) -> None:
        count = 0
        for idx, d_str, r_val in pool:
            if count >= limit:
                break
            # Unikaj skupiania wszystkich znaczników w 2 sąsiednich dniach, chyba że ruch jest skrajny (>6%)
            if abs(r_val) < 6.0 and any(abs(idx - prev) <= 1 for prev in picked_indices):
                continue
            picked[d_str] = round(r_val, 2)
            picked_indices.append(idx)
            count += 1

    _pick_spaced(ups, max_up)
    _pick_spaced(downs, max_down)
    return picked


def fetch_historical_rss_for_dates(
    asset_id: str,
    asset_name: str,
    target_dates: list[str],
    timeout: float = 2.4,
    max_dates: int = 6,
) -> list[NewsItem]:
    """
    Lekkie, równoległe pobranie historycznych nagłówków RSS (Google News RSS) dla konkretnych
    dat (YYYY-MM-DD), dla których brakuje wpisów w lokalnej bazie SQLite.
    Działa bez klucza API; w razie braku sieci/limitu zwraca pustą listę bez błędów.
    """
    unique_dates = list(dict.fromkeys(target_dates))[:max_dates]
    if not unique_dates:
        return []

    lexicon = LexiconSentimentAnalyzer()
    query_term = asset_name if asset_name and len(asset_name) >= 3 else asset_id
    if query_term.lower() not in {"bitcoin", "ethereum", "solana", "crypto"}:
        search_base = f"{query_term} crypto"
    else:
        search_base = query_term

    def _fetch_one(date_str: str) -> NewsItem | None:
        try:
            dt = pd.to_datetime(date_str, utc=True)
            after_s = (dt - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
            before_s = (dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            q = quote_plus(f"{search_base} after:{after_s} before:{before_s}")
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            resp = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; AI-Portfolio-Agent/1.0)"},
                timeout=timeout,
            )
            if resp.status_code != 200 or not resp.text:
                return None
            feed = feedparser.parse(resp.text)
            if not getattr(feed, "entries", None):
                return None

            best_item: NewsItem | None = None
            best_rank = -1.0
            for entry in feed.entries[:6]:
                raw_title = _clean_text(getattr(entry, "title", ""))
                if not raw_title:
                    continue
                # Google News ma format „Nagłówek - Nazwa Wydawcy”
                src_name = "Google News RSS"
                clean_title = raw_title
                if " - " in raw_title:
                    parts = raw_title.rsplit(" - ", 1)
                    if len(parts[1]) <= 36:
                        clean_title, src_name = parts[0].strip(), f"{parts[1].strip()} (RSS)"

                pub_iso = f"{date_str}T12:00:00+00:00"
                raw_pub = getattr(entry, "published", "")
                if raw_pub:
                    try:
                        parsed_dt = parsedate_to_datetime(raw_pub)
                        if abs((parsed_dt.date() - dt.date()).days) <= 1:
                            pub_iso = parsed_dt.isoformat()
                    except Exception:
                        pass

                score, label = lexicon.score_text(clean_title)
                is_geo = detect_geopolitical_context(clean_title)
                rank = abs(score) * 2.0 + (0.6 if is_geo else 0.0) + (0.5 if query_term.lower() in clean_title.lower() else 0.0)
                if rank > best_rank:
                    best_rank = rank
                    best_item = NewsItem(
                        title=clean_title,
                        url=str(getattr(entry, "link", "") or ""),
                        source=src_name,
                        source_type="GEOPOLITICS" if is_geo else "NEWS",
                        summary="",
                        published_at=pub_iso,
                        asset_tags=[asset_id, "MACRO"],
                        source_reliability=0.95,
                        sentiment_score=round(score, 3),
                        sentiment_label=label,
                        gpr_adjusted_score=round(score, 3),
                        nlp_engine="lexicon",
                        is_geopolitical=is_geo,
                    )
            return best_item
        except Exception:
            return None

    results: list[NewsItem] = []
    with ThreadPoolExecutor(max_workers=min(4, len(unique_dates))) as pool:
        futs = [pool.submit(_fetch_one, d) for d in unique_dates]
        for fut in as_completed(futs):
            item = fut.result()
            if item is not None:
                results.append(item)
    return results


class EventStudyAnalyzer:
    """Wyrównuje strumień informacji z modułu NLP do szeregu cenowego i kwantyfikuje wpływ zdarzeń."""

    def __init__(self, anomaly_ar_threshold_pct: float = 2.0, sentiment_threshold: float = 0.15):
        self.anomaly_ar_threshold_pct = anomaly_ar_threshold_pct
        self.sentiment_threshold = sentiment_threshold

    def build_event_markers(
        self,
        price_df: pd.DataFrame,
        news_items: list[NewsItem],
        asset_id: str,
        max_markers: int = 20,
        include_demo: bool = True,
        always_include_last_days: int = 0,
        include_major_moves: bool = False,
        max_per_day: int = 2,
    ) -> list[EventMarker]:
        """
        Dopasowuje wiadomości do punktów na wykresie i wyznacza:
        - oczekiwaną stopę zwrotu na oknie estymacyjnym PRZED zdarzeniem (Campbell, Lo & MacKinlay, 1997),
        - 1-dniowy ponadprzeciętny zwrot AR [0, +1D],
        - 3-dniowy skumulowany ponadprzeciętny zwrot CAR [+1D, +3D].

        Gdy ustawiono `always_include_last_days > 0` oraz/lub `include_major_moves=True`:
        - gwarantuje znaczniki w ostatnich N dniach wykresu,
        - gwarantuje znaczniki w dniach największych wzrostów i spadków (dopasowując newsy
          RSS/Social z tego dnia ±1D lub — dla starszych sesji bez archiwalnego RSS — uczciwy
          znacznik „Impuls cenowy (OHLC)”),
        - ogranicza liczbę kropek na jedną świecę (`max_per_day`), eliminując nakładanie się.
        """
        if price_df is None or price_df.empty:
            return []
        if not news_items and not include_major_moves:
            return []

        df = price_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["ret"] = df["price"].pct_change().fillna(0.0)
        vol_series = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0.0, index=df.index)
        vol_ma20 = vol_series.rolling(20, min_periods=3).mean().replace(0.0, np.nan)

        fallback_mean_ret = float(df["ret"].mean())
        min_ts = df["timestamp"].min() - pd.Timedelta(days=1)
        max_ts = df["timestamp"].max() + pd.Timedelta(days=1)

        date_to_idx: dict[str, int] = {}
        idx_to_date: dict[int, str] = {}
        for i in range(len(df)):
            d_str = df.loc[i, "timestamp"].strftime("%Y-%m-%d")
            date_to_idx[d_str] = i
            idx_to_date[i] = d_str

        # Docelowe dni specjalne: ostatnie N dni + dni największych wzrostów/spadków
        last_indices: list[int] = (
            list(range(max(0, len(df) - always_include_last_days), len(df)))
            if always_include_last_days > 0
            else []
        )
        last_idx_set = set(last_indices)

        major_move_map: dict[str, float] = (
            detect_major_move_dates(df) if include_major_moves else {}
        )
        major_idx_map: dict[int, float] = {
            date_to_idx[d_str]: ret_v
            for d_str, ret_v in major_move_map.items()
            if d_str in date_to_idx
        }
        priority_idx_set = last_idx_set | set(major_idx_map.keys())

        def _compute_ar_car(idx: int) -> tuple[float, float, float, float]:
            matched_price = float(df.loc[idx, "price"])
            daily_move_pct = round(float(df.loc[idx, "ret"]) * 100.0, 2)
            est_start = max(1, idx - 30)
            est_end = max(est_start, idx - 1)
            est_slice = df.loc[est_start : est_end - 1, "ret"] if est_end > est_start else pd.Series(dtype=float)
            normal_mean_ret = float(est_slice.mean()) if len(est_slice) >= 5 else fallback_mean_ret

            next_idx = min(len(df) - 1, idx + 1)
            end_3d_idx = min(len(df) - 1, idx + 3)

            if next_idx > idx and matched_price > 0:
                ret_1d = (float(df.loc[next_idx, "price"]) - matched_price) / matched_price
                ar_1d = ret_1d - normal_mean_ret
                post_rets = df.loc[next_idx : end_3d_idx, "ret"].values
                car_3d = float(np.sum(post_rets - normal_mean_ret)) if len(post_rets) > 0 else ar_1d
            else:
                ret_1d = float(df.loc[idx, "ret"])
                ar_1d = ret_1d - normal_mean_ret
                car_3d = ar_1d

            return (
                round(ret_1d * 100.0, 2),
                round(ar_1d * 100.0, 2),
                round(car_3d * 100.0, 2),
                daily_move_pct,
            )

        def _item_quality(item: NewsItem, day_ret_pct: float) -> float:
            tags = set(item.asset_tags or [])
            is_soc = _is_social_news(item)
            q = abs(item.gpr_adjusted_score) * 2.6
            if asset_id in tags:
                q += 3.0
            if item.is_geopolitical or "GEOPOLITICS" in tags:
                q += 1.4
            if not is_soc:
                q += 0.9
            elif any(dom in (item.source or "").lower() or dom in (item.url or "").lower() for dom in _TRUSTED_SOCIAL_DOMAINS):
                q += 0.55
            else:
                # Mniej priorytetowe losowe wpisy Mastodon/Reddit bez bezpośredniego tagu aktywa
                if asset_id not in tags:
                    q -= 0.7
            q += max(0.0, (item.source_reliability - 0.8))
            # Premia za zgodność kierunku sentymentu z ruchem ceny w dniu zdarzenia
            if day_ret_pct > 1.5 and item.gpr_adjusted_score > 0.1:
                q += 0.7
            elif day_ret_pct < -1.5 and item.gpr_adjusted_score < -0.1:
                q += 0.7
            return q

        def _make_news_marker(item: NewsItem, idx: int, reason_tag: str) -> EventMarker:
            matched_ts = df.loc[idx, "timestamp"]
            matched_price = float(df.loc[idx, "price"])
            ret_1d_pct, ar_1d_pct, car_3d_pct, daily_move_pct = _compute_ar_car(idx)
            is_anomaly = (
                abs(ar_1d_pct) >= self.anomaly_ar_threshold_pct
                or abs(daily_move_pct) >= 3.0
                or abs(item.gpr_adjusted_score) >= 0.35
                or item.is_geopolitical
            )
            return EventMarker(
                timestamp=matched_ts,
                price=matched_price,
                title=_clean_text(item.title),
                url=item.url,
                source=item.source,
                source_type=item.source_type,
                sentiment_score=item.sentiment_score,
                gpr_adjusted_score=item.gpr_adjusted_score,
                sentiment_label=item.sentiment_label,
                is_geopolitical=item.is_geopolitical,
                return_1d_pct=ret_1d_pct,
                abnormal_return_1d_pct=ar_1d_pct,
                car_3d_pct=car_3d_pct,
                is_anomaly=is_anomaly,
                reason_tag=reason_tag,
                daily_move_pct=daily_move_pct,
            )

        # 1. Grupuj realne wiadomości po dokładnym dniu kalendarzowym wykresu
        day_news: dict[int, list[tuple[float, NewsItem]]] = {}
        seen_day_title: set[tuple[int, str]] = set()

        for item in news_items or []:
            if not include_demo and "(Demo)" in item.source:
                continue
            try:
                ev_ts = pd.to_datetime(item.published_at, utc=True, format="mixed")
            except Exception:
                continue
            if ev_ts < min_ts or ev_ts > max_ts:
                continue

            ev_d_str = ev_ts.strftime("%Y-%m-%d")
            if ev_d_str in date_to_idx:
                idx = date_to_idx[ev_d_str]
            else:
                diffs = (df["timestamp"] - ev_ts).abs()
                nearest_idx = int(diffs.idxmin())
                if diffs.iloc[nearest_idx] > pd.Timedelta(days=1, hours=6):
                    continue
                idx = nearest_idx

            tags = set(item.asset_tags or [])
            is_strict_relevant = (
                asset_id in tags
                or "GEOPOLITICS" in tags
                or ("MACRO" in tags and abs(item.gpr_adjusted_score) >= self.sentiment_threshold)
            )
            is_priority_day = idx in priority_idx_set
            # W dniach zwykłych zachowujemy ścisły filtr Event Study; w dniach priorytetowych dopuszczamy też szersze newsy makro/krypto
            if not is_strict_relevant and not (is_priority_day and (tags or not _is_social_news(item))):
                continue

            norm_t = re.sub(r"[^a-z0-9]", "", _clean_text(item.title).lower())[:36]
            if not norm_t or (idx, norm_t) in seen_day_title:
                continue
            seen_day_title.add((idx, norm_t))

            day_ret_pct = float(df.loc[idx, "ret"]) * 100.0
            qual = _item_quality(item, day_ret_pct)
            day_news.setdefault(idx, []).append((qual, item))

        for idx in day_news:
            day_news[idx].sort(key=lambda pair: pair[0], reverse=True)

        # Tryb klasyczny (zachowuje ścisły kontrakt jednostkowy, gdy nie włączono trybu rozszerzonego)
        if always_include_last_days <= 0 and not include_major_moves:
            classic: list[EventMarker] = []
            used_day_src: set[tuple[int, str]] = set()
            for idx, pairs in day_news.items():
                for _q, item in pairs:
                    if (idx, item.source) in used_day_src:
                        continue
                    used_day_src.add((idx, item.source))
                    classic.append(_make_news_marker(item, idx, "Zdarzenie NLP"))
            classic.sort(
                key=lambda m: (int(m.is_anomaly), abs(m.abnormal_return_1d_pct) + abs(m.gpr_adjusted_score) * 5.0),
                reverse=True,
            )
            selected = classic[:max_markers]
            selected.sort(key=lambda m: m.timestamp)
            return selected

        # 2. Tryb rozszerzony: gwarantowane ostatnie N dni + duże wzrosty/spadki + brak nakładania
        chosen_by_day: dict[int, list[EventMarker]] = {}
        used_item_ids: set[int] = set()

        def _pick_for_day(idx: int, reason_tag: str, want_both_channels: bool = True) -> int:
            """Dobiera maks. `max_per_day` najlepszych newsów (1 RSS + 1 Social) dla dnia `idx`."""
            existing = chosen_by_day.setdefault(idx, [])
            if len(existing) >= max_per_day:
                return 0
            pairs = [(q, it) for q, it in day_news.get(idx, []) if id(it) not in used_item_ids]
            if not pairs:
                return 0

            added = 0
            has_rss = any(not _is_social_news_type(m.source_type, m.source) for m in existing)
            has_soc = any(_is_social_news_type(m.source_type, m.source) for m in existing)

            rss_pool = [(q, it) for q, it in pairs if not _is_social_news(it)]
            soc_pool = [(q, it) for q, it in pairs if _is_social_news(it)]

            if rss_pool and not has_rss and len(existing) < max_per_day:
                it = rss_pool[0][1]
                existing.append(_make_news_marker(it, idx, reason_tag))
                used_item_ids.add(id(it))
                added += 1

            if want_both_channels and soc_pool and not has_soc and len(existing) < max_per_day:
                it = soc_pool[0][1]
                existing.append(_make_news_marker(it, idx, reason_tag))
                used_item_ids.add(id(it))
                added += 1

            # Jeśli nadal pusto dla tego dnia, weź po prostu najlepszy dostępny wpis
            if not existing and pairs:
                it = pairs[0][1]
                existing.append(_make_news_marker(it, idx, reason_tag))
                used_item_ids.add(id(it))
                added += 1

            return added

        def _make_price_impulse_marker(idx: int, reason_tag: str) -> EventMarker:
            matched_ts = df.loc[idx, "timestamp"]
            matched_price = float(df.loc[idx, "price"])
            ret_1d_pct, ar_1d_pct, car_3d_pct, daily_move_pct = _compute_ar_car(idx)
            vol_ratio_str = ""
            if pd.notna(vol_ma20.iloc[idx]) and vol_ma20.iloc[idx] > 0:
                vr = float(vol_series.iloc[idx] / vol_ma20.iloc[idx])
                if vr >= 1.25:
                    vol_ratio_str = f" · wolumen {vr:.1f}× średniej 20D"

            if daily_move_pct >= 2.5:
                title = f"Silny wzrost kursu ({daily_move_pct:+.2f}% w 1D){vol_ratio_str}"
                sent_lbl = "POSITIVE"
            elif daily_move_pct <= -2.5:
                title = f"Silny spadek kursu ({daily_move_pct:+.2f}% w 1D){vol_ratio_str}"
                sent_lbl = "NEGATIVE"
            else:
                title = f"Sesja bez nowych alertów RSS ({daily_move_pct:+.2f}% w 1D){vol_ratio_str}"
                sent_lbl = "NEUTRAL"

            return EventMarker(
                timestamp=matched_ts,
                price=matched_price,
                title=title,
                url="",
                source="Impuls cenowy (OHLC)",
                source_type="PRICE_MOVE",
                sentiment_score=0.0,
                gpr_adjusted_score=0.0,
                sentiment_label=sent_lbl,
                is_geopolitical=False,
                return_1d_pct=ret_1d_pct,
                abnormal_return_1d_pct=ar_1d_pct,
                car_3d_pct=car_3d_pct,
                is_anomaly=abs(daily_move_pct) >= 3.0 or abs(ar_1d_pct) >= self.anomaly_ar_threshold_pct,
                reason_tag=reason_tag,
                daily_move_pct=daily_move_pct,
            )

        # Krok A: ZAWSZE zaznacz ostatnie N dni (np. 3 ostatnie dni)
        for idx in last_indices:
            move_v = major_idx_map.get(idx)
            if move_v is not None:
                r_tag = f"Ostatnie {always_include_last_days}D · {'Duży wzrost' if move_v > 0 else 'Duży spadek'}"
            else:
                r_tag = f"Ostatnie {always_include_last_days} dni"

            added = _pick_for_day(idx, r_tag, want_both_channels=True)
            if added == 0:
                # Jeśli na ten dokładny dzień nie było scrape'u, spróbuj przypisać nieużyty news z dnia sąsiedniego (-1D)
                neighbor_pairs = [
                    (q, it) for q, it in day_news.get(idx - 1, [])
                    if id(it) not in used_item_ids and (idx - 1) not in last_idx_set
                ]
                if neighbor_pairs:
                    it = neighbor_pairs[0][1]
                    chosen_by_day.setdefault(idx, []).append(_make_news_marker(it, idx, r_tag))
                    used_item_ids.add(id(it))
                else:
                    chosen_by_day.setdefault(idx, []).append(_make_price_impulse_marker(idx, r_tag))

        # Krok B: ZAWSZE zaznacz dni największych wzrostów i spadków w całym oknie wykresu
        sorted_major = sorted(major_idx_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
        for idx, move_v in sorted_major:
            if idx in last_idx_set:
                continue
            r_tag = "Duży wzrost" if move_v > 0 else "Duży spadek"
            added = _pick_for_day(idx, r_tag, want_both_channels=False)
            if added == 0:
                # Sprawdź, czy dzień wcześniej pojawił się news będący katalizatorem tego ruchu
                prev_pairs = [
                    (q, it) for q, it in day_news.get(idx - 1, [])
                    if id(it) not in used_item_ids
                ]
                if prev_pairs:
                    it = prev_pairs[0][1]
                    chosen_by_day.setdefault(idx, []).append(_make_news_marker(it, idx, r_tag))
                    used_item_ids.add(id(it))
                else:
                    chosen_by_day.setdefault(idx, []).append(_make_price_impulse_marker(idx, r_tag))

        # Krok C: Uzupełnij pozostałe wolne sloty (do max_markers) najsilniejszymi dniami RSS/Social
        current_count = sum(len(v) for v in chosen_by_day.values())
        if current_count < max_markers:
            other_days: list[tuple[float, int]] = []
            for idx, pairs in day_news.items():
                if idx in chosen_by_day or not pairs:
                    continue
                top_q, top_it = pairs[0]
                other_days.append((top_q + abs(float(df.loc[idx, "ret"]) * 100.0) * 0.4, idx))
            other_days.sort(reverse=True)
            for _score, idx in other_days:
                if current_count >= max_markers:
                    break
                added = _pick_for_day(idx, "Wiadomość RSS/Social", want_both_channels=False)
                current_count += added

        all_selected = [m for day_list in chosen_by_day.values() for m in day_list]
        all_selected.sort(key=lambda m: (m.timestamp, 0 if m.source_type != "SOCIAL" else 1))
        return all_selected


def _is_social_news_type(source_type: str, source: str) -> bool:
    return source_type in {"SOCIAL", "X_SOCIAL"} or (source or "").startswith(("Reddit/", "Bluesky/", "Mastodon/", "X/"))
