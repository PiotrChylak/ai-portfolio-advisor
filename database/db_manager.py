"""
Warstwa dostępu do bazy danych SQLite (Repository Pattern).
Obsługuje bezpieczny dostęp współbieżny (tryb WAL) między panelem Streamlit a workerem w tle.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd

from config import ASSET_METADATA, DB_PATH, MARKET_WATCHLIST, SAFE_HAVEN_ASSETS
from core.models import (
    AlertItem,
    AssetHolding,
    DecisionConfig,
    MarketSnapshot,
    NewsItem,
    Recommendation,
    utc_now_iso,
)


class DatabaseManager:
    """Zarządza schematem i operacjami CRUD w lokalnej bazie SQLite."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._sync_batch_depth = 0
        self._sync_dirty = False
        self._sync_enabled = True
        db_dir = os.path.dirname(os.path.abspath(db_path))
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.init_db()

    @contextmanager
    def batch_sync(self) -> Iterator[None]:
        """
        Grupuje serię zapisów (np. cały cykl analizy rynku) w pojedynczą, atomową
        synchronizację pliku SQLite do Google Cloud Storage po zakończeniu bloku.
        """
        self._sync_batch_depth += 1
        try:
            yield
        finally:
            self._sync_batch_depth = max(0, self._sync_batch_depth - 1)
            if self._sync_batch_depth == 0 and self._sync_dirty:
                self._sync_dirty = False
                self.flush_cloud_sync()

    def flush_cloud_sync(self) -> bool:
        """Wysyła spójny snapshot bazy do Google Cloud Storage, jeśli ta baza należy do zalogowanego profilu."""
        try:
            from database.cloud_profiles import sync_profile_db_if_bound

            return bool(sync_profile_db_if_bound(self.db_path))
        except Exception:
            return False

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=20.0)
        conn.row_factory = sqlite3.Row
        did_write = False
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            changes_before = conn.total_changes
            yield conn
            conn.commit()
            did_write = conn.total_changes > changes_before
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

        if did_write and self._sync_enabled:
            if self._sync_batch_depth > 0:
                self._sync_dirty = True
            else:
                self.flush_cloud_sync()

    def init_db(self) -> None:
        schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
        with open(schema_path, "r", encoding="utf-8") as f:
            schema_sql = f.read()
        prev_sync = self._sync_enabled
        self._sync_enabled = False
        try:
            with self._connect() as conn:
                conn.executescript(schema_sql)
                # Bezpieczna migracja kolumn OHLC w istniejącej bazie (zero utraty danych)
                existing_cols = {r["name"] for r in conn.execute("PRAGMA table_info(price_history)").fetchall()}
                for col in ("open", "high", "low"):
                    if col not in existing_cols:
                        conn.execute(f"ALTER TABLE price_history ADD COLUMN {col} REAL DEFAULT NULL")
        finally:
            self._sync_enabled = prev_sync

    # ------------------------------------------------------------------
    # Portfel (Wallet Snapshots & Holdings)
    # ------------------------------------------------------------------
    def save_wallet_snapshot(
        self,
        wallet_address: str,
        mode: str,
        holdings: list[AssetHolding],
        total_value_usd: float,
        liquid_capital_usd: float,
        var_95_pct: float = 0.0,
        hhi_concentration: float = 0.0,
    ) -> int:
        now = utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO wallet_snapshots
                    (wallet_address, mode, total_value_usd, liquid_capital_usd, var_95_pct, hhi_concentration, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (wallet_address, mode, total_value_usd, liquid_capital_usd, var_95_pct, hhi_concentration, now),
            )
            snapshot_id = int(cur.lastrowid)
            for h in holdings:
                conn.execute(
                    """
                    INSERT INTO wallet_holdings
                        (snapshot_id, symbol, coingecko_id, balance, is_stablecoin, price_usd, value_usd, change_24h_pct, weight_pct)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        h.symbol,
                        h.coingecko_id,
                        h.balance,
                        int(h.is_stablecoin),
                        h.price_usd,
                        h.value_usd,
                        h.change_24h_pct,
                        h.weight_pct,
                    ),
                )
        return snapshot_id

    def get_latest_wallet_snapshot(self) -> tuple[dict[str, Any] | None, list[AssetHolding]]:
        with self._connect() as conn:
            snap = conn.execute(
                "SELECT * FROM wallet_snapshots ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not snap:
                return None, []
            rows = conn.execute(
                "SELECT * FROM wallet_holdings WHERE snapshot_id = ? ORDER BY value_usd DESC",
                (snap["id"],),
            ).fetchall()
            holdings = [
                AssetHolding(
                    symbol=r["symbol"],
                    coingecko_id=r["coingecko_id"],
                    balance=r["balance"],
                    is_stablecoin=bool(r["is_stablecoin"]),
                    price_usd=r["price_usd"],
                    value_usd=r["value_usd"],
                    change_24h_pct=r["change_24h_pct"],
                    weight_pct=r["weight_pct"],
                )
                for r in rows
            ]
            return dict(snap), holdings

    def get_wallet_history(self, limit: int = 60) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM wallet_snapshots ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows])
        return df.iloc[::-1].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Dane rynkowe (Market Snapshots & Price History)
    # ------------------------------------------------------------------
    def upsert_market_snapshots(self, snapshots: dict[str, MarketSnapshot]) -> None:
        if not snapshots:
            return
        with self._connect() as conn:
            for snap in snapshots.values():
                conn.execute(
                    """
                    INSERT INTO market_snapshots
                        (coingecko_id, symbol, name, price_usd, volume_24h, market_cap, change_24h_pct, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(coingecko_id) DO UPDATE SET
                        symbol=excluded.symbol,
                        name=excluded.name,
                        price_usd=excluded.price_usd,
                        volume_24h=excluded.volume_24h,
                        market_cap=excluded.market_cap,
                        change_24h_pct=excluded.change_24h_pct,
                        source=excluded.source,
                        updated_at=excluded.updated_at
                    """,
                    (
                        snap.coingecko_id,
                        snap.symbol,
                        snap.name,
                        snap.price_usd,
                        snap.volume_24h,
                        snap.market_cap,
                        snap.change_24h_pct,
                        snap.source,
                        snap.timestamp,
                    ),
                )

    def get_market_snapshots(self, asset_ids: list[str] | None = None) -> dict[str, MarketSnapshot]:
        with self._connect() as conn:
            if asset_ids:
                placeholders = ",".join("?" for _ in asset_ids)
                rows = conn.execute(
                    f"SELECT * FROM market_snapshots WHERE coingecko_id IN ({placeholders})",
                    asset_ids,
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM market_snapshots").fetchall()
        return {
            r["coingecko_id"]: MarketSnapshot(
                coingecko_id=r["coingecko_id"],
                symbol=r["symbol"],
                name=r["name"],
                price_usd=r["price_usd"],
                volume_24h=r["volume_24h"],
                market_cap=r["market_cap"],
                change_24h_pct=r["change_24h_pct"],
                source=r["source"],
                timestamp=r["updated_at"],
            )
            for r in rows
        }

    def save_price_history(self, asset_id: str, df: pd.DataFrame, source: str = "coingecko") -> int:
        if df is None or df.empty:
            return 0
        records = []
        for _, row in df.iterrows():
            ts = row["timestamp"]
            ts_str = ts.isoformat() if hasattr(ts, "isoformat") else str(ts)
            close_p = float(row["price"])
            open_p = float(row["open"]) if ("open" in df.columns and pd.notna(row.get("open"))) else None
            high_p = float(row["high"]) if ("high" in df.columns and pd.notna(row.get("high"))) else None
            low_p = float(row["low"]) if ("low" in df.columns and pd.notna(row.get("low"))) else None
            records.append((asset_id, ts_str, close_p, float(row.get("volume", 0.0)), open_p, high_p, low_p, source))
        with self._connect() as conn:
            # Jeśli zapisujemy prawdziwe dane rynkowe, usuń stare wiersze syntetyczne, aby nie mieszać źródeł
            if source != "synthetic_offline":
                conn.execute(
                    "DELETE FROM price_history WHERE coingecko_id = ? AND source = 'synthetic_offline'",
                    (asset_id,),
                )
            conn.executemany(
                """
                INSERT INTO price_history (coingecko_id, timestamp, price, volume, open, high, low, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(coingecko_id, timestamp) DO UPDATE SET
                    price=excluded.price,
                    volume=excluded.volume,
                    open=COALESCE(excluded.open, price_history.open),
                    high=COALESCE(excluded.high, price_history.high),
                    low=COALESCE(excluded.low, price_history.low),
                    source=excluded.source
                """,
                records,
            )
        return len(records)

    def get_price_history(self, asset_id: str, limit_days: int | None = None) -> pd.DataFrame:
        with self._connect() as conn:
            # Priorytet: dane z prawdziwych giełd/API (binance_ohlc lub coingecko), nigdy mieszane z synthetic_offline
            has_binance = conn.execute(
                "SELECT 1 FROM price_history WHERE coingecko_id = ? AND source = 'binance_ohlc' LIMIT 1",
                (asset_id,),
            ).fetchone()
            has_real = conn.execute(
                "SELECT 1 FROM price_history WHERE coingecko_id = ? AND source != 'synthetic_offline' LIMIT 1",
                (asset_id,),
            ).fetchone()
            if has_binance:
                rows = conn.execute(
                    """
                    SELECT timestamp, price, volume, open, high, low, source
                    FROM price_history
                    WHERE coingecko_id = ? AND source = 'binance_ohlc'
                    ORDER BY timestamp ASC
                    """,
                    (asset_id,),
                ).fetchall()
            elif has_real:
                rows = conn.execute(
                    """
                    SELECT timestamp, price, volume, open, high, low, source
                    FROM price_history
                    WHERE coingecko_id = ? AND source != 'synthetic_offline'
                    ORDER BY timestamp ASC
                    """,
                    (asset_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT timestamp, price, volume, open, high, low, source
                    FROM price_history
                    WHERE coingecko_id = ?
                    ORDER BY timestamp ASC
                    """,
                    (asset_id,),
                ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["timestamp", "price", "volume", "open", "high", "low", "source"])
        df = pd.DataFrame([dict(r) for r in rows])
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, format="mixed")
        df = df.sort_values("timestamp").reset_index(drop=True)
        if limit_days and not df.empty:
            cutoff = df["timestamp"].max() - pd.Timedelta(days=limit_days)
            df = df[df["timestamp"] >= cutoff].reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Wskaźniki behawioralne i geopolityczne (Fear & Greed, GPR)
    # ------------------------------------------------------------------
    def upsert_macro_indicators(
        self,
        indicator_type: str,
        rows: list[dict[str, Any]],
    ) -> None:
        if not rows:
            return
        now = utc_now_iso()
        with self._connect() as conn:
            for item in rows:
                conn.execute(
                    """
                    INSERT INTO macro_indicators
                        (indicator_type, date_str, value, secondary_value, label, source, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(indicator_type, date_str) DO UPDATE SET
                        value=excluded.value,
                        secondary_value=excluded.secondary_value,
                        label=excluded.label,
                        source=excluded.source,
                        updated_at=excluded.updated_at
                    """,
                    (
                        indicator_type,
                        str(item["date_str"]),
                        float(item["value"]),
                        item.get("secondary_value"),
                        str(item.get("label", "")),
                        str(item.get("source", "")),
                        now,
                    ),
                )

    def get_macro_series(self, indicator_type: str, limit: int = 90) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT date_str, value, secondary_value, label, source, updated_at
                FROM macro_indicators
                WHERE indicator_type = ?
                ORDER BY date_str DESC
                LIMIT ?
                """,
                (indicator_type, limit),
            ).fetchall()
        if not rows:
            return pd.DataFrame(columns=["date_str", "value", "secondary_value", "label", "source", "updated_at"])
        df = pd.DataFrame([dict(r) for r in rows]).iloc[::-1].reset_index(drop=True)
        return df

    # ------------------------------------------------------------------
    # Wiadomości i wpisy X (News & Cognitive Events)
    # ------------------------------------------------------------------
    @staticmethod
    def _news_hash(title: str, url: str) -> str:
        raw = f"{title.strip().lower()}|{url.strip().lower()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]

    def save_news_items(self, items: list[NewsItem]) -> int:
        if not items:
            return 0
        now = utc_now_iso()
        saved = 0
        with self._connect() as conn:
            for item in items:
                content_hash = self._news_hash(item.title, item.url)
                cur = conn.execute(
                    """
                    INSERT INTO news_events (
                        content_hash, title, url, source, source_type, summary, published_at,
                        asset_tags_json, source_reliability, sentiment_score, sentiment_label,
                        gpr_adjusted_score, nlp_engine, is_geopolitical, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(content_hash) DO UPDATE SET
                        source_type=excluded.source_type,
                        sentiment_score=excluded.sentiment_score,
                        sentiment_label=excluded.sentiment_label,
                        gpr_adjusted_score=excluded.gpr_adjusted_score,
                        nlp_engine=excluded.nlp_engine,
                        asset_tags_json=excluded.asset_tags_json,
                        is_geopolitical=excluded.is_geopolitical
                    """,
                    (
                        content_hash,
                        item.title,
                        item.url,
                        item.source,
                        item.source_type,
                        item.summary,
                        item.published_at,
                        json.dumps(item.asset_tags, ensure_ascii=False),
                        item.source_reliability,
                        item.sentiment_score,
                        item.sentiment_label,
                        item.gpr_adjusted_score,
                        item.nlp_engine,
                        int(item.is_geopolitical),
                        now,
                    ),
                )
                if cur.rowcount > 0:
                    saved += 1
        return saved

    def get_news_items(
        self,
        asset_id: str | None = None,
        source_type: str | None = None,
        limit: int = 100,
    ) -> list[NewsItem]:
        query = "SELECT * FROM news_events"
        clauses = []
        params: list[Any] = []
        if source_type and source_type != "ALL":
            clauses.append("source_type = ?")
            params.append(source_type)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY published_at DESC LIMIT ?"
        params.append(limit * 3 if asset_id else limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        result: list[NewsItem] = []
        for r in rows:
            tags = json.loads(r["asset_tags_json"] or '["MACRO"]')
            if asset_id and asset_id not in tags and "MACRO" not in tags and "GEOPOLITICS" not in tags:
                continue
            result.append(
                NewsItem(
                    event_id=r["id"],
                    title=r["title"],
                    url=r["url"],
                    source=r["source"],
                    source_type=r["source_type"],
                    summary=r["summary"] or "",
                    published_at=r["published_at"],
                    asset_tags=tags,
                    source_reliability=r["source_reliability"],
                    sentiment_score=r["sentiment_score"],
                    sentiment_label=r["sentiment_label"],
                    gpr_adjusted_score=r["gpr_adjusted_score"],
                    nlp_engine=r["nlp_engine"],
                    is_geopolitical=bool(r["is_geopolitical"]),
                )
            )
            if len(result) >= limit:
                break
        return result

    # ------------------------------------------------------------------
    # Rekomendacje HITL (Human-in-the-Loop)
    # ------------------------------------------------------------------
    def save_recommendations(self, recs: list[Recommendation]) -> list[int]:
        """
        Zapisuje rekomendacje z zachowaniem ciągłości decyzji Human-in-the-Loop (HITL):
        jeśli dla aktywa ostatnia rekomendacja miała identyczną akcję i status Blokady Ochronnej,
        a inwestor już podjął decyzję (ACCEPTED / REJECTED / DEFERRED), aktualizujemy metryki
        bez resetowania jego decyzji z powrotem do PENDING.
        """
        if not recs:
            return []
        ids: list[int] = []
        with self._connect() as conn:
            for rec in recs:
                prev = conn.execute(
                    """
                    SELECT id, action, protective_override, hitl_status, hitl_note, hitl_decided_at
                    FROM recommendations
                    WHERE coingecko_id = ? AND scope = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (rec.coingecko_id, rec.scope),
                ).fetchone()

                same_signal = (
                    prev is not None
                    and prev["action"] == rec.action
                    and bool(prev["protective_override"]) == bool(rec.protective_override)
                )
                if same_signal and prev["hitl_status"] != "PENDING":
                    # Zachowaj decyzję użytkownika i odśwież bieżące liczby oraz uzasadnienie
                    conn.execute(
                        """
                        UPDATE recommendations
                        SET confidence = ?, combined_score = ?, technical_score = ?,
                            sentiment_score = ?, fear_greed_value = ?, gpr_value = ?,
                            gpr_spike_ratio = ?, rule_triggered = ?, rationale = ?,
                            current_price = ?
                        WHERE id = ?
                        """,
                        (
                            rec.confidence,
                            rec.combined_score,
                            rec.technical_score,
                            rec.sentiment_score,
                            rec.fear_greed_value,
                            rec.gpr_value,
                            rec.gpr_spike_ratio,
                            rec.rule_triggered,
                            rec.rationale,
                            rec.current_price,
                            prev["id"],
                        ),
                    )
                    rec.rec_id = int(prev["id"])
                    rec.hitl_status = prev["hitl_status"]
                    rec.hitl_note = prev["hitl_note"] or ""
                    ids.append(rec.rec_id)
                    continue

                cur = conn.execute(
                    """
                    INSERT INTO recommendations (
                        coingecko_id, symbol, scope, action, confidence, combined_score,
                        technical_score, sentiment_score, fear_greed_value, gpr_value, gpr_spike_ratio,
                        protective_override, rule_triggered, rationale, current_price,
                        hitl_status, hitl_note, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec.coingecko_id,
                        rec.symbol,
                        rec.scope,
                        rec.action,
                        rec.confidence,
                        rec.combined_score,
                        rec.technical_score,
                        rec.sentiment_score,
                        rec.fear_greed_value,
                        rec.gpr_value,
                        rec.gpr_spike_ratio,
                        int(rec.protective_override),
                        rec.rule_triggered,
                        rec.rationale,
                        rec.current_price,
                        rec.hitl_status,
                        rec.hitl_note,
                        rec.created_at,
                    ),
                )
                rec.rec_id = int(cur.lastrowid)
                ids.append(rec.rec_id)
        return ids

    def get_latest_recommendations(self, scope: str | None = None, limit: int = 30) -> list[Recommendation]:
        """Zwraca najnowsze rekomendacje (po jednej ostatniej dla każdego aktywa w danym zakresie)."""
        with self._connect() as conn:
            if scope:
                rows = conn.execute(
                    """
                    SELECT r.* FROM recommendations r
                    INNER JOIN (
                        SELECT coingecko_id, MAX(id) AS max_id
                        FROM recommendations
                        WHERE scope = ?
                        GROUP BY coingecko_id
                    ) latest ON r.id = latest.max_id
                    ORDER BY r.protective_override DESC, ABS(r.combined_score) DESC
                    LIMIT ?
                    """,
                    (scope, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT r.* FROM recommendations r
                    INNER JOIN (
                        SELECT coingecko_id, MAX(id) AS max_id
                        FROM recommendations
                        GROUP BY coingecko_id
                    ) latest ON r.id = latest.max_id
                    ORDER BY r.protective_override DESC, r.scope ASC, ABS(r.combined_score) DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._row_to_recommendation(r) for r in rows]

    def get_recommendation_history(self, limit: int = 100) -> list[Recommendation]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM recommendations ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_recommendation(r) for r in rows]

    def update_hitl_decision(self, rec_id: int, status: str, note: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE recommendations
                SET hitl_status = ?, hitl_note = ?, hitl_decided_at = ?
                WHERE id = ?
                """,
                (status, note, utc_now_iso(), rec_id),
            )

    @staticmethod
    def _row_to_recommendation(r: sqlite3.Row) -> Recommendation:
        return Recommendation(
            rec_id=r["id"],
            coingecko_id=r["coingecko_id"],
            symbol=r["symbol"],
            scope=r["scope"],
            action=r["action"],
            confidence=r["confidence"],
            combined_score=r["combined_score"],
            technical_score=r["technical_score"],
            sentiment_score=r["sentiment_score"],
            fear_greed_value=r["fear_greed_value"],
            gpr_value=r["gpr_value"],
            gpr_spike_ratio=r["gpr_spike_ratio"],
            protective_override=bool(r["protective_override"]),
            rule_triggered=r["rule_triggered"],
            rationale=r["rationale"],
            current_price=r["current_price"],
            hitl_status=r["hitl_status"],
            hitl_note=r["hitl_note"] or "",
            created_at=r["created_at"],
        )

    # ------------------------------------------------------------------
    # Alerty asynchroniczne (Real-Time Critical Alerts)
    # ------------------------------------------------------------------
    def save_alert(self, alert: AlertItem) -> int:
        with self._connect() as conn:
            # Unikaj duplikowania identycznego nieprzeczytanego alertu
            existing = conn.execute(
                """
                SELECT id FROM alerts
                WHERE is_read = 0 AND category = ? AND asset_id = ? AND title = ?
                LIMIT 1
                """,
                (alert.category, alert.asset_id, alert.title),
            ).fetchone()
            if existing:
                alert.alert_id = int(existing["id"])
                return alert.alert_id

            cur = conn.execute(
                """
                INSERT INTO alerts (severity, category, title, message, asset_id, is_read, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (alert.severity, alert.category, alert.title, alert.message, alert.asset_id, int(alert.is_read), alert.created_at),
            )
            alert.alert_id = int(cur.lastrowid)
            return alert.alert_id

    def get_alerts(self, unread_only: bool = False, limit: int = 50) -> list[AlertItem]:
        query = "SELECT * FROM alerts"
        if unread_only:
            query += " WHERE is_read = 0"
        query += " ORDER BY id DESC LIMIT ?"
        with self._connect() as conn:
            rows = conn.execute(query, (limit,)).fetchall()
        return [
            AlertItem(
                alert_id=r["id"],
                severity=r["severity"],
                category=r["category"],
                title=r["title"],
                message=r["message"],
                asset_id=r["asset_id"],
                is_read=bool(r["is_read"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def mark_alert_read(self, alert_id: int) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE alerts SET is_read = 1 WHERE id = ?", (alert_id,))

    def mark_all_alerts_read(self) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE alerts SET is_read = 1")

    # ------------------------------------------------------------------
    # Archiwum raportów (Scheduled & Manual Digests)
    # ------------------------------------------------------------------
    def save_report(
        self,
        report_type: str,
        subject: str,
        html_body: str,
        text_body: str,
        delivery_status: str = "ARCHIVED",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reports (report_type, subject, html_body, text_body, delivery_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (report_type, subject, html_body, text_body, delivery_status, utc_now_iso()),
            )
            return int(cur.lastrowid)

    def get_reports(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Ustawienia aplikacji (Live Config Overrides)
    # ------------------------------------------------------------------
    def save_setting(self, key: str, value: Any) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value_json=excluded.value_json,
                    updated_at=excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), utc_now_iso()),
            )

    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM app_settings WHERE key = ?",
                (key,),
            ).fetchone()
        if not row:
            return default
        try:
            return json.loads(row["value_json"])
        except Exception:
            return default

    def load_decision_config(self) -> DecisionConfig:
        saved = self.get_setting("decision_config")
        if isinstance(saved, dict):
            return DecisionConfig.from_dict(saved)
        return DecisionConfig()

    def save_decision_config(self, cfg: DecisionConfig) -> None:
        self.save_setting("decision_config", cfg.to_dict())

    # ------------------------------------------------------------------
    # Dynamiczna lista śledzonych aktywów (Watchlist + własne z wyszukiwarki)
    # ------------------------------------------------------------------
    def get_asset_catalog(self) -> dict[str, dict[str, Any]]:
        """Zwraca scalony katalog aktywów: predefiniowane propozycje + aktywa dodane przez użytkownika."""
        catalog: dict[str, dict[str, Any]] = {}
        for cid, meta in ASSET_METADATA.items():
            entry = dict(meta)
            entry["is_suggested"] = True
            entry["is_safe_haven"] = cid in SAFE_HAVEN_ASSETS
            catalog[cid] = entry

        custom = self.get_setting("custom_assets_meta", {})
        if isinstance(custom, dict):
            for cid, meta in custom.items():
                if not isinstance(meta, dict):
                    continue
                if cid in catalog:
                    continue
                sym = str(meta.get("symbol", cid[:5])).upper()
                name = str(meta.get("name", cid.replace("-", " ").title()))
                catalog[cid] = {
                    "symbol": sym,
                    "name": name,
                    "keywords": meta.get("keywords") or [cid.lower(), sym.lower(), name.lower()],
                    "is_suggested": False,
                    "is_safe_haven": cid in SAFE_HAVEN_ASSETS,
                }
        return catalog

    def get_active_watchlist(self) -> list[str]:
        """Zwraca aktualnie zaznaczoną listę śledzonych aktywów (domyślnie propozycje MARKET_WATCHLIST)."""
        saved = self.get_setting("active_watchlist")
        if isinstance(saved, list) and len(saved) > 0:
            return list(dict.fromkeys(str(x).strip().lower() for x in saved if str(x).strip()))
        return list(MARKET_WATCHLIST)

    def save_active_watchlist(self, asset_ids: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(str(x).strip().lower() for x in asset_ids if str(x).strip()))
        self.save_setting("active_watchlist", cleaned)
        return cleaned

    def register_custom_asset(self, coingecko_id: str, symbol: str, name: str, activate: bool = True) -> None:
        """Zapisuje nowe aktywo wyszukane przez użytkownika i opcjonalnie dodaje do aktywnej listy śledzonych."""
        cid = coingecko_id.strip().lower()
        sym = symbol.strip().upper()
        clean_name = name.strip() or cid.title()
        if not cid:
            return

        custom = self.get_setting("custom_assets_meta", {})
        if not isinstance(custom, dict):
            custom = {}
        if cid not in ASSET_METADATA:
            custom[cid] = {
                "symbol": sym,
                "name": clean_name,
                "keywords": list(dict.fromkeys([cid, sym.lower(), clean_name.lower()])),
            }
            self.save_setting("custom_assets_meta", custom)

        if activate:
            wl = self.get_active_watchlist()
            if cid not in wl:
                wl.append(cid)
                self.save_active_watchlist(wl)

    def remove_custom_asset(self, coingecko_id: str) -> None:
        """Usuwa aktywo dodane przez użytkownika z katalogu własnego oraz aktywnej listy śledzonych."""
        cid = coingecko_id.strip().lower()
        custom = self.get_setting("custom_assets_meta", {})
        if isinstance(custom, dict) and cid in custom:
            del custom[cid]
            self.save_setting("custom_assets_meta", custom)
        wl = [x for x in self.get_active_watchlist() if x != cid]
        if wl:
            self.save_active_watchlist(wl)

    # ------------------------------------------------------------------
    # Symulator zakupów testowych (Paper Trading / Testy Portfela)
    # ------------------------------------------------------------------
    def add_paper_position(
        self,
        coingecko_id: str,
        symbol: str,
        name: str,
        amount_usd: float,
        quantity: float,
        entry_price: float,
        entry_date: str,
        notes: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO paper_positions
                    (coingecko_id, symbol, name, amount_usd, quantity, entry_price, entry_date, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    coingecko_id.strip().lower(),
                    symbol.strip().upper(),
                    name.strip(),
                    round(float(amount_usd), 2),
                    float(quantity),
                    float(entry_price),
                    str(entry_date)[:10],
                    notes.strip(),
                    utc_now_iso(),
                ),
            )
            return int(cur.lastrowid)

    def get_paper_positions(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_positions ORDER BY entry_date ASC, id ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_paper_position(self, pos_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_positions WHERE id = ?", (int(pos_id),))

    def clear_paper_positions(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_positions")
