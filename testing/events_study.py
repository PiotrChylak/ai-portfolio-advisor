"""
Moduł Analizy Zdarzeń (Event Study) – Rozdz. 2.4 (Campbell, Lo & MacKinlay, 1997; McWilliams & Siegel, 1997).
Łączy historyczną linię kursu cenowego z punktowymi znacznikami kluczowych wiadomości i wpisów z platformy X,
obliczając ponadprzeciętne stopy zwrotu (Abnormal Returns – AR i CAR) wokół daty publikacji bodźca.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np
import pandas as pd

from core.models import NewsItem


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

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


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
    ) -> list[EventMarker]:
        """
        Dopasowuje wiadomości do punktów na wykresie i wyznacza:
        - oczekiwaną stopę zwrotu na oknie estymacyjnym PRZED zdarzeniem (Campbell, Lo & MacKinlay, 1997),
        - 1-dniowy ponadprzeciętny zwrot AR [0, +1D],
        - 3-dniowy skumulowany ponadprzeciętny zwrot CAR [+1D, +3D].
        """
        if price_df is None or price_df.empty or not news_items:
            return []

        df = price_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
        df = df.sort_values("timestamp").reset_index(drop=True)
        df["ret"] = df["price"].pct_change().fillna(0.0)

        fallback_mean_ret = float(df["ret"].mean())
        min_ts = df["timestamp"].min() - pd.Timedelta(days=1)
        max_ts = df["timestamp"].max() + pd.Timedelta(days=1)

        markers: list[EventMarker] = []
        used_day_source: set[tuple[str, str]] = set()

        for item in news_items:
            if not include_demo and "(Demo)" in item.source:
                continue

            is_relevant = (
                asset_id in item.asset_tags
                or "GEOPOLITICS" in item.asset_tags
                or ("MACRO" in item.asset_tags and abs(item.gpr_adjusted_score) >= self.sentiment_threshold)
            )
            if not is_relevant:
                continue

            try:
                ev_ts = pd.to_datetime(item.published_at, utc=True, format="mixed")
            except Exception:
                continue

            if ev_ts < min_ts or ev_ts > max_ts:
                continue

            diffs = (df["timestamp"] - ev_ts).abs()
            idx = int(diffs.idxmin())
            matched_ts = df.loc[idx, "timestamp"]
            matched_price = float(df.loc[idx, "price"])

            dedup_key = (matched_ts.strftime("%Y-%m-%d"), item.source)
            if dedup_key in used_day_source:
                continue
            used_day_source.add(dedup_key)

            # Okno estymacyjne normalnej stopy zwrotu PRZED zdarzeniem [-30, -2] (bez obciążenia samym szokiem)
            est_start = max(1, idx - 30)
            est_end = max(est_start, idx - 1)
            est_slice = df.loc[est_start:est_end - 1, "ret"] if est_end > est_start else pd.Series(dtype=float)
            normal_mean_ret = float(est_slice.mean()) if len(est_slice) >= 5 else fallback_mean_ret

            # Reakcja cenowa PO zdarzeniu: [0 -> +1D] oraz skumulowana [+1D -> +3D]
            next_idx = min(len(df) - 1, idx + 1)
            end_3d_idx = min(len(df) - 1, idx + 3)

            if next_idx > idx and matched_price > 0:
                ret_1d = (float(df.loc[next_idx, "price"]) - matched_price) / matched_price
                ar_1d = ret_1d - normal_mean_ret
                post_rets = df.loc[next_idx:end_3d_idx, "ret"].values
                car_3d = float(np.sum(post_rets - normal_mean_ret)) if len(post_rets) > 0 else ar_1d
            else:
                # Zdarzenie z ostatniego dnia szeregu (brak jeszcze notowania +1D): użyj zwrotu z dnia zdarzenia
                ret_1d = float(df.loc[idx, "ret"])
                ar_1d = ret_1d - normal_mean_ret
                car_3d = ar_1d

            ar_1d_pct = round(ar_1d * 100.0, 2)
            car_3d_pct = round(car_3d * 100.0, 2)
            ret_1d_pct = round(ret_1d * 100.0, 2)
            is_anomaly = (
                abs(ar_1d_pct) >= self.anomaly_ar_threshold_pct
                or abs(item.gpr_adjusted_score) >= 0.35
                or item.is_geopolitical
            )

            markers.append(
                EventMarker(
                    timestamp=matched_ts,
                    price=matched_price,
                    title=item.title,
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
                )
            )

        # Priorytet dla anomalii oraz wydarzeń o największym wpływie
        markers.sort(
            key=lambda m: (int(m.is_anomaly), abs(m.abnormal_return_1d_pct) + abs(m.gpr_adjusted_score) * 5.0),
            reverse=True,
        )
        selected = markers[:max_markers]
        selected.sort(key=lambda m: m.timestamp)
        return selected
