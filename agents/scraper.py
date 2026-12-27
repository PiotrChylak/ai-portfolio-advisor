"""
Agent 1: Agent Ekstrakcji Danych (Scraper) – Rozdz. 2.1, 2.2.1 i 2.3.1.
Pobiera, oczyszcza i buforuje:
- dane ilościowe i świece OHLC (Binance Public Klines do 365 dni + CoinGecko API z cache SQLite),
- wskaźnik behawioralny Crypto Fear & Greed Index (Alternative.me),
- oficjalny dzienny Indeks Ryzyka Geopolitycznego GPR (Caldara & Iacoviello .xls/.csv + skalibrowane proxy),
- wiadomości RSS z wyselekcjonowanych portali finansowych/krypto/makro,
- darmowe źródła społecznościowe: Reddit JSON + Bluesky (AT Protocol) + opcjonalnie X API v2.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import io
import math
import os
import re
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any

import feedparser
import numpy as np
import pandas as pd
import requests

from config import (
    ASSET_METADATA,
    BINANCE_SYMBOLS,
    BLUESKY_HANDLES,
    COINGECKO_API_BASE,
    COINGECKO_API_KEY,
    COINGECKO_CACHE_TTL_MINUTES,
    FEAR_GREED_API_URL,
    GPR_DATA_URL,
    GPR_ROLLING_WINDOW,
    GPR_SPIKE_THRESHOLD,
    HISTORICAL_DAYS_DEFAULT,
    MARKET_WATCHLIST,
    MASTODON_HASHTAGS,
    REDDIT_SUBREDDITS,
    RSS_NEWS_FEEDS,
    SAFE_HAVEN_ASSETS,
    X_BEARER_TOKEN,
    X_INSIDER_ACCOUNTS,
    X_TRENDING_QUERIES,
    get_reddit_credentials,
    get_x_bearer_token,
)
from core.interfaces import GPRProvider, MarketDataProvider, NewsSourceProvider
from core.models import BehavioralMacroSnapshot, MarketSnapshot, NewsItem, utc_now_iso
from database.db_manager import DatabaseManager
from modules.cognitive import detect_geopolitical_context, tag_assets_from_text


_FALLBACK_BASE_PRICES: dict[str, tuple[float, float]] = {
    "bitcoin": (94500.0, 0.026),
    "wrapped-bitcoin": (94400.0, 0.026),
    "ethereum": (3250.0, 0.032),
    "solana": (188.0, 0.042),
    "binancecoin": (640.0, 0.024),
    "ripple": (2.15, 0.038),
    "cardano": (0.78, 0.036),
    "chainlink": (21.5, 0.039),
    "avalanche-2": (34.0, 0.041),
    "polkadot": (7.4, 0.035),
    "uniswap": (11.8, 0.038),
    "aave": (245.0, 0.037),
    "tether": (1.00, 0.0004),
    "usd-coin": (1.00, 0.0004),
    "pax-gold": (2720.0, 0.009),
}


def _symbol_and_name(asset_id: str) -> tuple[str, str]:
    meta = ASSET_METADATA.get(asset_id, {})
    return meta.get("symbol", asset_id[:5].upper()), meta.get("name", asset_id.title())


def _generate_synthetic_history(asset_id: str, days: int = 90) -> pd.DataFrame:
    """Generuje deterministyczny szereg OHLCV do trybu offline / testów jednostkowych."""
    base_price, daily_vol = _FALLBACK_BASE_PRICES.get(asset_id, (50.0, 0.035))
    is_stable = asset_id in {"tether", "usd-coin"}
    now_date = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    dates = [now_date - timedelta(days=days - i) for i in range(days + 1)]

    common_rng = np.random.default_rng(20261128)
    market_factor = common_rng.normal(0.0012, 0.020, size=len(dates))
    if len(dates) > 14:
        shock_idx = len(dates) - 12
        market_factor[shock_idx] -= 0.055
        if shock_idx + 1 < len(dates):
            market_factor[shock_idx + 1] -= 0.025
    if len(dates) > 7:
        rally_idx = len(dates) - 5
        market_factor[rally_idx] += 0.038

    seed = int(hashlib.md5(asset_id.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    idio = rng.normal(0.0, daily_vol * 0.65, size=len(dates))

    if is_stable:
        prices = base_price + rng.normal(0.0, 0.0005, size=len(dates))
    elif asset_id == "pax-gold":
        gold_ret = -0.25 * market_factor + rng.normal(0.0004, daily_vol, size=len(dates))
        prices = base_price * np.exp(np.cumsum(gold_ret - gold_ret.mean() * 0.5))
    else:
        beta = 1.0 if asset_id == "bitcoin" else float(rng.uniform(0.85, 1.35))
        total_ret = beta * market_factor + idio
        raw_curve = np.exp(np.cumsum(total_ret))
        prices = base_price * (raw_curve / raw_curve[-1])

    opens = np.concatenate([[prices[0]], prices[:-1]])
    spread = np.abs(rng.normal(daily_vol * 0.55, daily_vol * 0.25, size=len(dates)))
    if is_stable:
        spread = np.full(len(dates), 0.0006)
    highs = np.maximum(opens, prices) * (1.0 + spread)
    lows = np.minimum(opens, prices) * np.maximum(0.5, 1.0 - spread)
    volumes = np.abs(base_price * 15000.0 * (1.0 + np.abs(market_factor) * 18.0 + rng.uniform(0.1, 0.7, size=len(dates))))

    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(dates, utc=True),
            "open": np.round(opens, 6),
            "high": np.round(highs, 6),
            "low": np.round(lows, 6),
            "price": np.round(prices, 6),
            "volume": np.round(volumes, 2),
        }
    )


# ==============================================================================
# 1. DOSTAWCA DANYCH ILOŚCIOWYCH: BINANCE OHLC (365D) + COINGECKO + CACHE
# ==============================================================================
class CoinGeckoMarketProvider(MarketDataProvider):
    """
    Pobiera bieżące notowania z CoinGecko oraz pełne dzienne świece OHLCV (do 365 dni)
    z publicznego Binance API (bez klucza, brak ścisłych limitów 429) z fallbackiem do CoinGecko.
    """

    def __init__(
        self,
        db: DatabaseManager | None = None,
        api_base: str = COINGECKO_API_BASE,
        api_key: str = COINGECKO_API_KEY,
        timeout: int = 6,
        offline_mode: bool = False,
    ):
        self.db = db
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.offline_mode = offline_mode
        self.last_source = "coingecko"
        self._network_tripped = False
        self._binance_tripped = False

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "User-Agent": "AI-Portfolio-Agent/1.0"}
        if self.api_key:
            headers["x-cg-demo-api-key"] = self.api_key
        return headers

    def fetch_current_markets(self, asset_ids: list[str]) -> dict[str, MarketSnapshot]:
        unique_ids = list(dict.fromkeys(asset_ids))
        if not unique_ids:
            return {}

        if not self.offline_mode and not self._network_tripped:
            try:
                resp = requests.get(
                    f"{self.api_base}/coins/markets",
                    params={
                        "vs_currency": "usd",
                        "ids": ",".join(unique_ids),
                        "order": "market_cap_desc",
                        "per_page": len(unique_ids) + 5,
                        "page": 1,
                        "sparkline": "false",
                        "price_change_percentage": "24h",
                    },
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    results: dict[str, MarketSnapshot] = {}
                    for row in payload:
                        cid = row.get("id")
                        if not cid:
                            continue
                        sym, name = _symbol_and_name(cid)
                        results[cid] = MarketSnapshot(
                            coingecko_id=cid,
                            symbol=str(row.get("symbol", sym)).upper(),
                            name=str(row.get("name", name)),
                            price_usd=float(row.get("current_price") or 0.0),
                            volume_24h=float(row.get("total_volume") or 0.0),
                            market_cap=float(row.get("market_cap") or 0.0),
                            change_24h_pct=round(float(row.get("price_change_percentage_24h") or 0.0), 2),
                            source="coingecko",
                        )
                    if results:
                        self.last_source = "coingecko"
                        for cid in unique_ids:
                            if cid not in results:
                                results[cid] = self._fallback_snapshot(cid)
                        return results
                elif resp.status_code == 429:
                    self._network_tripped = True
            except Exception:
                self._network_tripped = True

        cached = self.db.get_market_snapshots(unique_ids) if self.db else {}
        results = {}
        for cid in unique_ids:
            results[cid] = cached[cid] if cid in cached else self._fallback_snapshot(cid)
        self.last_source = "cache" if cached else "synthetic_offline"
        return results

    def _fetch_binance_ohlc(self, asset_id: str, days: int, symbol_hint: str = "") -> pd.DataFrame | None:
        """Pobiera prawdziwe dzienne świece OHLCV z darmowego Binance API (bez klucza, do 365 dni)."""
        if self.offline_mode or self._binance_tripped or asset_id in {"tether", "usd-coin"}:
            return None
        pair = BINANCE_SYMBOLS.get(asset_id)
        if not pair and symbol_hint:
            clean_sym = re.sub(r"[^A-Z0-9]", "", symbol_hint.upper())
            if 2 <= len(clean_sym) <= 10:
                pair = f"{clean_sym}USDT"
        if not pair:
            return None
        try:
            limit = int(min(365, max(days + 2, 95)))
            resp = None
            for base_url in ("https://data-api.binance.vision", "https://api.binance.com"):
                try:
                    r = requests.get(
                        f"{base_url}/api/v3/klines",
                        params={"symbol": pair, "interval": "1d", "limit": limit},
                        headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                        timeout=self.timeout,
                    )
                    if r.status_code == 200:
                        resp = r
                        break
                    if r.status_code == 451:
                        continue  # geoblokada regionu (np. US Cloud Run) -> spróbuj drugiego mirrora
                    if r.status_code in {418, 429}:
                        self._binance_tripped = True
                        return None
                except Exception:
                    continue
            if resp is None:
                return None
            klines = resp.json()
            if not isinstance(klines, list) or len(klines) < 10:
                return None
            rows = [
                {
                    "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                    "open": float(k[1]),
                    "high": float(k[2]),
                    "low": float(k[3]),
                    "price": float(k[4]),
                    "volume": float(k[7]),  # quoteAssetVolume (USD)
                }
                for k in klines
            ]
            df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
            if self.db:
                self.db.save_price_history(asset_id, df, source="binance_ohlc")
            self.last_source = "binance_ohlc + coingecko"
            return df
        except Exception:
            self._binance_tripped = True
            return None

    def fetch_historical_series(self, asset_id: str, days: int = HISTORICAL_DAYS_DEFAULT) -> pd.DataFrame:
        # 1. Sprawdź świeży cache OHLC w SQLite
        if self.db:
            cached = self.db.get_price_history(asset_id, limit_days=days)
            has_ohlc = "high" in cached.columns and cached["high"].notna().sum() >= min(days - 5, 30)
            if not cached.empty and len(cached) >= min(days - 5, 30):
                last_ts = cached["timestamp"].max()
                age_min = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds() / 60.0
                src = str(cached["source"].iloc[-1])
                if age_min < max(COINGECKO_CACHE_TTL_MINUTES, 360) and (src == "binance_ohlc" or (src == "coingecko" and (has_ohlc or asset_id not in BINANCE_SYMBOLS))):
                    return cached

        # 2. Priorytet dla kryptowalut: pełne dzienne świece OHLCV z Binance (do 365 dni)
        if not self.offline_mode:
            sym_hint = ""
            if self.db:
                meta = self.db.get_asset_catalog().get(asset_id)
                if meta:
                    sym_hint = str(meta.get("symbol", ""))
            binance_df = self._fetch_binance_ohlc(asset_id, days=max(days, 180), symbol_hint=sym_hint)
            if binance_df is not None and not binance_df.empty:
                return binance_df.tail(days + 1).reset_index(drop=True)

        # 3. Fallback sieciowy: CoinGecko market_chart
        if not self.offline_mode and not self._network_tripped:
            try:
                resp = requests.get(
                    f"{self.api_base}/coins/{asset_id}/market_chart",
                    params={"vs_currency": "usd", "days": days, "interval": "daily"},
                    headers=self._headers(),
                    timeout=self.timeout,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    prices = data.get("prices", [])
                    volumes = data.get("total_volumes", [])
                    if prices:
                        vol_map = {int(ts): float(v) for ts, v in volumes}
                        rows = [
                            {
                                "timestamp": pd.to_datetime(int(ts), unit="ms", utc=True),
                                "price": float(p),
                                "volume": vol_map.get(int(ts), 0.0),
                            }
                            for ts, p in prices
                        ]
                        df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
                        if self.db:
                            self.db.save_price_history(asset_id, df, source="coingecko")
                        return df
                elif resp.status_code == 429:
                    self._network_tripped = True
            except Exception:
                self._network_tripped = True

        # 4. Fallback lokalny: cache SQLite lub syntetyczne OHLC
        if self.db:
            cached = self.db.get_price_history(asset_id, limit_days=days)
            if not cached.empty and len(cached) >= 20:
                return cached

        synthetic = _generate_synthetic_history(asset_id, days=days)
        if self.db:
            self.db.save_price_history(asset_id, synthetic, source="synthetic_offline")
        return synthetic

    def _fallback_snapshot(self, asset_id: str) -> MarketSnapshot:
        sym, name = _symbol_and_name(asset_id)
        hist = _generate_synthetic_history(asset_id, days=10)
        latest_price = float(hist["price"].iloc[-1])
        prev_price = float(hist["price"].iloc[-2]) if len(hist) >= 2 else latest_price
        chg = ((latest_price - prev_price) / prev_price * 100.0) if prev_price > 0 else 0.0
        return MarketSnapshot(
            coingecko_id=asset_id,
            symbol=sym,
            name=name,
            price_usd=round(latest_price, 6),
            volume_24h=round(float(hist["volume"].iloc[-1]), 2),
            market_cap=round(latest_price * 1_000_000.0, 2),
            change_24h_pct=round(chg, 2),
            source="synthetic_offline",
        )


# ==============================================================================
# 2. WSKAŹNIK BEHAWIORALNY: CRYPTO FEAR & GREED INDEX (ALTERNATIVE.ME)
# ==============================================================================
class FearGreedProvider:
    """Pobiera dzienny Crypto Fear & Greed Index (0-100)."""

    def __init__(self, api_url: str = FEAR_GREED_API_URL, timeout: int = 8, offline_mode: bool = False):
        self.api_url = api_url
        self.timeout = timeout
        self.offline_mode = offline_mode

    def fetch_series(self, days: int = 30) -> list[dict[str, Any]]:
        if not self.offline_mode:
            try:
                resp = requests.get(self.api_url, timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    rows = []
                    for item in data[:days]:
                        ts = datetime.fromtimestamp(int(item["timestamp"]), tz=timezone.utc)
                        rows.append(
                            {
                                "date_str": ts.strftime("%Y-%m-%d"),
                                "value": float(item["value"]),
                                "secondary_value": None,
                                "label": str(item.get("value_classification", "Neutral")),
                                "source": "alternative.me",
                            }
                        )
                    if rows:
                        # API alternative.me zwraca dane od najnowszych do najstarszych — sortujemy rosnąco po dacie,
                        # aby ostatni element (rows[-1]) był ZAWSZE dzisiejszym odczytem Fear & Greed.
                        rows.sort(key=lambda r: r["date_str"])
                        return rows
            except Exception:
                pass

        now = datetime.now(timezone.utc)
        rng = np.random.default_rng(202603)
        values = np.clip(54.0 + np.cumsum(rng.normal(0.0, 4.5, size=days)), 18.0, 84.0)
        rows = []
        for idx in range(days):
            d = (now - timedelta(days=days - 1 - idx)).strftime("%Y-%m-%d")
            val = round(float(values[idx]), 1)
            rows.append(
                {
                    "date_str": d,
                    "value": val,
                    "secondary_value": None,
                    "label": self.classify(val),
                    "source": "fallback_offline",
                }
            )
        return rows

    @staticmethod
    def classify(value: float) -> str:
        if value <= 24:
            return "Extreme Fear"
        if value <= 44:
            return "Fear"
        if value <= 55:
            return "Neutral"
        if value <= 75:
            return "Greed"
        return "Extreme Greed"


# ==============================================================================
# 3. INDEKS RYZYKA GEOPOLITYCZNEGO (OFICJALNY CALDARA & IACOVIELLO + PROXY)
# ==============================================================================
class GeopoliticalRiskProvider(GPRProvider):
    """
    Dostarcza dzienny Indeks Ryzyka Geopolitycznego (GPR) oraz jego 30-dniową średnią kroczącą:
      1) Oficjalny szereg dzienny Caldary & Iacoviello (pobierany z matteoiacoviello.com .xls
         lub wgrywany ręcznie jako .xls/.csv z poziomu panelu i buforowany w database/gpr_daily.csv),
      2) Skalibrowane proxy tekstowe z realnych nagłówków RSS (gdy plik oficjalny jest niedostępny).
    """

    _last_download_attempt_ts: float = 0.0

    def __init__(self, rolling_window: int = GPR_ROLLING_WINDOW, offline_mode: bool = False):
        self.rolling_window = rolling_window
        self.offline_mode = offline_mode
        self.bundled_csv_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "database", "gpr_daily.csv")
        if os.getenv("K_SERVICE", "").strip():
            self.local_csv_path = os.path.join("/tmp", "ai_advisor_gpr_daily.csv")
        else:
            self.local_csv_path = self.bundled_csv_path

    @staticmethod
    def _parse_gpr_dataframe(raw_df: pd.DataFrame, rolling_window: int, source_tag: str) -> pd.DataFrame | None:
        cols = {str(c).lower().strip(): c for c in raw_df.columns}
        date_col = cols.get("date") or cols.get("day") or cols.get("month")
        gpr_col = cols.get("gprd") or cols.get("gpr") or cols.get("gpr_daily") or cols.get("gprh")
        if not date_col or not gpr_col:
            return None
        out = pd.DataFrame({
            "date": pd.to_datetime(raw_df[date_col], errors="coerce").dt.strftime("%Y-%m-%d"),
            "gpr": pd.to_numeric(raw_df[gpr_col], errors="coerce"),
        }).dropna().sort_values("date").drop_duplicates(subset=["date"], keep="last")
        if len(out) < 10:
            return None
        out = out.tail(365).reset_index(drop=True)
        out["gpr_ma_30"] = out["gpr"].rolling(window=rolling_window, min_periods=5).mean().round(1)
        out["gpr"] = out["gpr"].round(1)
        out["source"] = source_tag
        return out

    def download_official_gpr(self, db: DatabaseManager | None = None) -> tuple[bool, str, pd.DataFrame | None]:
        """Pobiera oficjalny plik data_gpr_daily_recent.xls ze strony M. Iacoviello i zapisuje w cache CSV."""
        GeopoliticalRiskProvider._last_download_attempt_ts = time.time()
        try:
            resp = requests.get(GPR_DATA_URL, headers={"User-Agent": "AI-Portfolio-Agent/1.0"}, timeout=15)
            resp.raise_for_status()
            if len(resp.content) > 15 * 1024 * 1024:
                return False, "Oficjalny plik GPR przekracza bezpieczny limit rozmiaru (15 MB).", None
            return self.ingest_gpr_bytes(resp.content, "data_gpr_daily_recent.xls", db=db, source_tag="caldara_iacoviello_official")
        except Exception as exc:
            return False, f"Nie udało się pobrać oficjalnego pliku GPR: {exc}", None

    def ingest_gpr_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        db: DatabaseManager | None = None,
        source_tag: str = "caldara_iacoviello_official",
    ) -> tuple[bool, str, pd.DataFrame | None]:
        """Parsuje oficjalny plik .xls lub .csv Caldary-Iacoviello, zapisuje cache CSV oraz aktualizuje SQLite."""
        try:
            low_name = (filename or "").lower()
            if low_name.endswith(".xls"):
                raw_df = pd.read_excel(io.BytesIO(raw_bytes), engine="xlrd")
            elif low_name.endswith(".xlsx"):
                raw_df = pd.read_excel(io.BytesIO(raw_bytes))
            else:
                raw_df = pd.read_csv(io.BytesIO(raw_bytes))

            parsed = self._parse_gpr_dataframe(raw_df, self.rolling_window, source_tag)
            if parsed is None:
                return False, "Plik nie zawiera wymaganych kolumn (np. date/DAY oraz GPRD/GPR).", None

            os.makedirs(os.path.dirname(os.path.abspath(self.local_csv_path)), exist_ok=True)
            parsed[["date", "gpr"]].to_csv(self.local_csv_path, index=False)

            if db is not None:
                rows = [
                    {
                        "date_str": str(r["date"]),
                        "value": float(r["gpr"]),
                        "secondary_value": float(r["gpr_ma_30"]),
                        "label": "ELEVATED" if (r["gpr"] / max(1.0, r["gpr_ma_30"])) >= GPR_SPIKE_THRESHOLD else "NORMAL",
                        "source": source_tag,
                    }
                    for _, r in parsed.iterrows()
                ]
                db.upsert_macro_indicators("GPR", rows)

            latest = parsed.iloc[-1]
            return True, f"Załadowano oficjalny GPR ({len(parsed)} dni, ostatni: {latest['date']} = {latest['gpr']:.1f} pkt).", parsed
        except Exception as exc:
            return False, f"Błąd odczytu pliku GPR ({filename}): {exc}", None

    def fetch_gpr_series(self, news_items: list[NewsItem] | None = None) -> pd.DataFrame:
        # 1. Na starcie (lub gdy cache w /tmp / lokalnie starszy niż 6h albo data ostatniego odczytu nie jest aktualna)
        #    próbujemy pobrać najnowszy oficjalny plik Caldary-Iacoviello (z cooldownem 60 min między próbami).
        cache_path = self.local_csv_path if os.path.isfile(self.local_csv_path) else (
            self.bundled_csv_path if os.path.isfile(self.bundled_csv_path) else ""
        )
        now_ts = time.time()
        should_try_online = False
        cached_parsed: pd.DataFrame | None = None

        if cache_path:
            try:
                cdf = pd.read_csv(cache_path)
                cached_parsed = self._parse_gpr_dataframe(cdf, self.rolling_window, "caldara_iacoviello_official")
                file_age_h = (now_ts - os.path.getmtime(cache_path)) / 3600.0
                latest_date_str = str(cached_parsed.iloc[-1]["date"]) if (cached_parsed is not None and not cached_parsed.empty) else ""
                yesterday_str = (datetime.now(timezone.utc) - timedelta(days=1)).strftime("%Y-%m-%d")
                is_stale_content = bool(latest_date_str and latest_date_str < yesterday_str)
                # Jeśli używamy pliku zapakowanego w obrazie (nie z /tmp) lub dane są nieświeże / starsze niż 6h -> spróbuj pobrać
                if (cache_path != self.local_csv_path) or file_age_h > 6.0 or is_stale_content:
                    should_try_online = True
            except Exception:
                should_try_online = True
        else:
            should_try_online = True

        cooldown_ok = (now_ts - GeopoliticalRiskProvider._last_download_attempt_ts) >= 3600.0
        if should_try_online and not self.offline_mode and cooldown_ok:
            ok, _, fresh_df = self.download_official_gpr()
            if ok and fresh_df is not None:
                return fresh_df

        if cached_parsed is not None:
            return cached_parsed

        # 3. Fallback: skalibrowane proxy z nagłówków RSS wokół normy 100 pkt
        days = 60
        now = datetime.now(timezone.utc)
        rng = np.random.default_rng(202609)
        dates = [(now - timedelta(days=days - 1 - i)).strftime("%Y-%m-%d") for i in range(days)]
        noise = rng.normal(0.0, 5.5, size=days)
        values = np.empty(days, dtype=float)
        values[0] = 100.0
        for i in range(1, days):
            values[i] = 100.0 + 0.72 * (values[i - 1] - 100.0) + noise[i]

        source_label = "gpr_news_proxy"
        real_news = [it for it in (news_items or []) if "(Demo)" not in it.source]
        sample = real_news if len(real_news) >= 5 else (news_items or [])
        if sample:
            severe_geo = sum(1 for item in sample if item.is_geopolitical and item.sentiment_score <= -0.15)
            geo_share = severe_geo / max(1, len(sample))
            live_gpr = 84.0 + geo_share * 165.0
            values[-1] = round(float(np.clip(live_gpr, 75.0, 220.0)), 1)
        else:
            source_label = "gpr_baseline"

        df = pd.DataFrame({"date": dates, "gpr": np.round(np.clip(values, 70.0, 240.0), 1)})
        df["gpr_ma_30"] = df["gpr"].rolling(window=self.rolling_window, min_periods=5).mean().round(1)
        df["source"] = source_label
        return df


# ==============================================================================
# 4. DOSTAWCY WIADOMOŚCI (RSS) ORAZ DARMOWE SOCIAL MEDIA (REDDIT, BLUESKY, X)
# ==============================================================================
class RSSNewsProvider(NewsSourceProvider):
    """Pobiera i filtruje wiadomości z portali finansowych, krypto i geopolitycznych."""

    def __init__(
        self,
        feeds: list[dict[str, Any]] | None = None,
        timeout: int = 8,
        offline_mode: bool = False,
    ):
        self.feeds = feeds or RSS_NEWS_FEEDS
        self.timeout = timeout
        self.offline_mode = offline_mode

    @property
    def name(self) -> str:
        return "RSS Financial & Geopolitical Portals"

    def fetch_items(self, limit: int = 35) -> list[NewsItem]:
        if self.offline_mode:
            return []

        collected: list[NewsItem] = []
        per_feed = max(4, math.ceil(limit / max(1, len(self.feeds))))
        consecutive_failures = 0

        for feed_cfg in self.feeds:
            if consecutive_failures >= 2:
                break
            try:
                resp = requests.get(
                    feed_cfg["url"],
                    headers={"User-Agent": "AI-Portfolio-Agent/1.0 (RSS Reader)"},
                    timeout=min(self.timeout, 5),
                )
                if resp.status_code != 200:
                    consecutive_failures += 1
                    continue
                consecutive_failures = 0
                parsed = feedparser.parse(resp.content)
                for entry in parsed.entries[:per_feed]:
                    title = _strip_html(str(entry.get("title", "")))
                    link = str(entry.get("link", "")).strip()
                    if not title or not link:
                        continue
                    summary = _strip_html(str(entry.get("summary", entry.get("description", ""))))[:320]
                    pub_iso = _parse_rss_date(entry)
                    full_text = f"{title}. {summary}"
                    is_geo = detect_geopolitical_context(full_text)
                    if feed_cfg.get("type") == "GEOPOLITICS":
                        market_or_geo_ok = is_geo or any(
                            kw in full_text.lower()
                            for kw in ("economy", "inflation", "oil", "energy", "bank", "trade", "market", "tariff", "sanction", "crypto", "dollar")
                        )
                        if not market_or_geo_ok:
                            continue
                    collected.append(
                        NewsItem(
                            title=title,
                            url=link,
                            source=feed_cfg["name"],
                            source_type=feed_cfg.get("type", "NEWS"),
                            summary=summary,
                            published_at=pub_iso,
                            asset_tags=tag_assets_from_text(full_text),
                            source_reliability=float(feed_cfg.get("reliability", 1.0)),
                            is_geopolitical=is_geo,
                        )
                    )
            except Exception:
                consecutive_failures += 1
                continue

        return collected[:limit]


class RedditSocialProvider(NewsSourceProvider):
    """
    Nasłuch społeczności Reddit (r/CryptoCurrency, r/Bitcoin, r/ethereum).
    Obsługuje oficjalne uwierzytelnianie Reddit OAuth2 (client_credentials z .env:
    REDDIT_CLIENT_ID + REDDIT_CLIENT_SECRET) na oauth.reddit.com.
    Gdy klucze OAuth2 nie są skonfigurowane, próbuje publicznego JSON i w razie
    blokady anonimowej (HTTP 403/429) kończy bez ponawiania.
    """

    _USER_AGENT = "python:ai-portfolio-thesis-agent:v1.1 (by /u/thesis_research_bot)"

    def __init__(
        self,
        subreddits: list[str] | None = None,
        timeout: int = 6,
        offline_mode: bool = False,
        client_id: str | None = None,
        client_secret: str | None = None,
    ):
        self.subreddits = subreddits or REDDIT_SUBREDDITS
        self.timeout = timeout
        self.offline_mode = offline_mode
        self._explicit_client_id = client_id
        self._explicit_client_secret = client_secret
        self.last_status: str = ""

    @property
    def name(self) -> str:
        return "Reddit Crypto Communities"

    def _get_oauth_token(self, client_id: str, client_secret: str) -> str:
        """Pobiera oficjalny token dostępowy OAuth2 (application-only client_credentials)."""
        resp = requests.post(
            "https://www.reddit.com/api/v1/access_token",
            auth=(client_id, client_secret),
            data={"grant_type": "client_credentials"},
            headers={"User-Agent": self._USER_AGENT},
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            self.last_status = f"Błąd uwierzytelniania Reddit OAuth2 (HTTP {resp.status_code})"
            return ""
        token = str(resp.json().get("access_token", "")).strip()
        if not token:
            self.last_status = "Reddit OAuth2 nie zwrócił tokenu dostępowego"
        return token

    def fetch_items(self, limit: int = 18) -> list[NewsItem]:
        if self.offline_mode:
            self.last_status = "Tryb offline"
            return []

        if self._explicit_client_id is not None or self._explicit_client_secret is not None:
            cid = (self._explicit_client_id or "").strip()
            csec = (self._explicit_client_secret or "").strip()
        else:
            cid, csec = get_reddit_credentials()

        use_oauth = False
        headers = {"User-Agent": self._USER_AGENT}
        if cid and csec:
            try:
                token = self._get_oauth_token(cid, csec)
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                    use_oauth = True
            except Exception as exc:
                self.last_status = f"Błąd połączenia z Reddit OAuth2: {exc}"
                return []

        base_url = "https://oauth.reddit.com" if use_oauth else "https://www.reddit.com"
        items: list[NewsItem] = []
        per_sub = max(4, math.ceil(limit / max(1, len(self.subreddits))))

        for sub in self.subreddits:
            try:
                endpoint = f"{base_url}/r/{sub}/hot" if use_oauth else f"{base_url}/r/{sub}/hot.json"
                resp = requests.get(
                    endpoint,
                    params={"limit": per_sub + 3, "raw_json": 1},
                    headers=headers,
                    timeout=self.timeout,
                )
                if resp.status_code in (401, 403, 429):
                    if not use_oauth:
                        self.last_status = (
                            f"Reddit blokuje anonimowe zapytania JSON (HTTP {resp.status_code}) — "
                            "dodaj darmowe REDDIT_CLIENT_ID i REDDIT_CLIENT_SECRET w pliku .env"
                        )
                    else:
                        self.last_status = f"Reddit OAuth2 odrzucił zapytanie (HTTP {resp.status_code})"
                    break
                if resp.status_code != 200:
                    continue
                children = resp.json().get("data", {}).get("children", [])
                count = 0
                for ch in children:
                    d = ch.get("data", {})
                    if d.get("stickied"):
                        continue
                    title = _strip_html(str(d.get("title", "")))
                    permalink = str(d.get("permalink", ""))
                    if not title or not permalink:
                        continue
                    selftext = _strip_html(str(d.get("selftext", "")))[:240]
                    score = int(d.get("score") or 0)
                    created_utc = float(d.get("created_utc") or time.time())
                    pub_iso = datetime.fromtimestamp(created_utc, tz=timezone.utc).replace(microsecond=0).isoformat()
                    full_text = f"{title}. {selftext}"
                    # Waga wiarygodności lekko zależna od liczby głosów (0.75 - 1.0)
                    rel = round(min(1.0, 0.75 + math.log10(max(1, score)) * 0.08), 2)
                    items.append(
                        NewsItem(
                            title=title,
                            url=f"https://www.reddit.com{permalink}",
                            source=f"Reddit/r/{sub}",
                            source_type="SOCIAL",
                            summary=selftext or f"Dyskusja r/{sub} (głosy: {score}, komentarze: {d.get('num_comments', 0)}).",
                            published_at=pub_iso,
                            asset_tags=tag_assets_from_text(full_text),
                            source_reliability=rel,
                            is_geopolitical=detect_geopolitical_context(full_text),
                        )
                    )
                    count += 1
                    if count >= per_sub:
                        break
            except Exception:
                continue

        if items:
            self.last_status = "Reddit OAuth2 aktywny" if use_oauth else "Reddit public JSON aktywny"
        return items[:limit]


class BlueskySocialProvider(NewsSourceProvider):
    """Darmowy nasłuch mikrobloga Bluesky (AT Protocol public getAuthorFeed — bez klucza i bez opłat)."""

    _CRYPTO_NATIVE_HANDLES = {"decrypt.co", "protos.com", "coindesk.com"}
    _MARKET_FILTER_KW = (
        "bitcoin", "btc", "ethereum", "eth", "crypto", "stablecoin", "blockchain", "defi",
        "fed", "federal reserve", "inflation", "interest rate", "tariff", "sanction",
        "war", "oil", "gold", "dollar", "market", "stock", "bond", "treasury", "economy",
        "sec", "etf", "bank", "recession", "trade", "geopolit", "iran", "china", "russia",
    )

    def __init__(self, handles: list[str] | None = None, timeout: int = 6, offline_mode: bool = False):
        self.handles = handles or BLUESKY_HANDLES
        self.timeout = timeout
        self.offline_mode = offline_mode

    @property
    def name(self) -> str:
        return "Bluesky (AT Protocol)"

    def fetch_items(self, limit: int = 18) -> list[NewsItem]:
        if self.offline_mode:
            return []

        items: list[NewsItem] = []
        per_actor = max(3, math.ceil(limit / max(1, len(self.handles))) + 2)
        seen_uris: set[str] = set()

        for actor in self.handles:
            try:
                resp = requests.get(
                    "https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed",
                    params={"actor": actor, "limit": per_actor, "filter": "posts_no_replies"},
                    headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    continue
                feed_entries = resp.json().get("feed", [])
                added_for_actor = 0
                for entry in feed_entries:
                    post = entry.get("post", {})
                    uri = str(post.get("uri", ""))
                    if not uri or uri in seen_uris:
                        continue
                    seen_uris.add(uri)
                    author = post.get("author", {})
                    handle = str(author.get("handle", actor))
                    record = post.get("record", {})
                    text = _strip_html(str(record.get("text", "")))
                    if len(text) < 25:
                        continue

                    low_txt = text.lower()
                    is_geo = detect_geopolitical_context(text)
                    if actor not in self._CRYPTO_NATIVE_HANDLES:
                        if not (is_geo or any(kw in low_txt for kw in self._MARKET_FILTER_KW)):
                            continue

                    rkey = uri.split("/")[-1]
                    url = f"https://bsky.app/profile/{handle}/post/{rkey}"
                    created_at = str(record.get("createdAt") or utc_now_iso())
                    items.append(
                        NewsItem(
                            title=f"@{handle}: {text[:145]}",
                            url=url,
                            source=f"Bluesky/@{handle}",
                            source_type="SOCIAL",
                            summary=text[:260],
                            published_at=created_at[:19] + "+00:00" if len(created_at) >= 19 else utc_now_iso(),
                            asset_tags=tag_assets_from_text(text),
                            source_reliability=0.88 if actor in self._CRYPTO_NATIVE_HANDLES else 0.92,
                            is_geopolitical=is_geo,
                        )
                    )
                    added_for_actor += 1
                    if added_for_actor >= 3:
                        break
            except Exception:
                continue

        return items[:limit]


class MastodonSocialProvider(NewsSourceProvider):
    """Darmowy, otwarty nasłuch społeczności kryptowalutowej Mastodon (public API bez klucza)."""

    def __init__(self, hashtags: list[str] | None = None, timeout: int = 6, offline_mode: bool = False):
        self.hashtags = hashtags or MASTODON_HASHTAGS
        self.timeout = timeout
        self.offline_mode = offline_mode

    @property
    def name(self) -> str:
        return "Mastodon Crypto Community"

    def fetch_items(self, limit: int = 12) -> list[NewsItem]:
        if self.offline_mode:
            return []

        items: list[NewsItem] = []
        per_tag = max(3, math.ceil(limit / max(1, len(self.hashtags))))
        seen_urls: set[str] = set()

        for tag in self.hashtags:
            try:
                resp = requests.get(
                    f"https://mastodon.social/api/v1/timelines/tag/{tag}",
                    params={"limit": per_tag + 4},
                    headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    continue
                added = 0
                for post in resp.json():
                    lang = str(post.get("language") or "en").lower()
                    if lang not in {"en", "pl", ""}:
                        continue
                    url = str(post.get("url") or "")
                    if not url or url in seen_urls:
                        continue
                    text = _strip_html(str(post.get("content") or ""))
                    if len(text) < 30:
                        continue
                    seen_urls.add(url)
                    acct = str((post.get("account") or {}).get("acct") or "user")
                    created_at = str(post.get("created_at") or utc_now_iso())
                    items.append(
                        NewsItem(
                            title=f"@{acct}: {text[:140]}",
                            url=url,
                            source=f"Mastodon/#{tag}",
                            source_type="SOCIAL",
                            summary=text[:250],
                            published_at=created_at[:19] + "+00:00" if len(created_at) >= 19 else utc_now_iso(),
                            asset_tags=tag_assets_from_text(f"{tag} {text}"),
                            source_reliability=0.76,
                            is_geopolitical=detect_geopolitical_context(text),
                        )
                    )
                    added += 1
                    if added >= per_tag:
                        break
            except Exception:
                continue

        return items[:limit]


class XSocialProvider(NewsSourceProvider):
    """
    Nasłuch platformy X (dawniej Twitter).
    Jeśli skonfigurowano X_BEARER_TOKEN, odpytuje X API v2; w przeciwnym razie zwraca
    wpisy demonstracyjne tylko gdy brak innych żywych źródeł social (Reddit/Bluesky).
    """

    def __init__(self, bearer_token: str = X_BEARER_TOKEN, timeout: int = 8, offline_mode: bool = False):
        self.bearer_token = bearer_token
        self.timeout = timeout
        self.offline_mode = offline_mode

    @property
    def name(self) -> str:
        return "Platforma X (Insiderzy & Trendy)"

    def fetch_items(self, limit: int = 12, allow_demo_fallback: bool = True) -> list[NewsItem]:
        token = (self.bearer_token or get_x_bearer_token()).strip()
        if token and not self.offline_mode:
            live = self._fetch_from_x_api(limit=limit, token=token)
            if live:
                return live
        return self._curated_demo_x_posts() if allow_demo_fallback else []

    def _fetch_from_x_api(self, limit: int, token: str | None = None) -> list[NewsItem]:
        headers = {"Authorization": f"Bearer {token or self.bearer_token}"}
        items: list[NewsItem] = []
        authors_clause = " OR ".join(f"from:{u}" for u in X_INSIDER_ACCOUNTS[:5])
        queries = [f"({authors_clause}) -is:retweet"] + X_TRENDING_QUERIES[:1]

        for q in queries:
            try:
                resp = requests.get(
                    "https://api.x.com/2/tweets/search/recent",
                    headers=headers,
                    params={
                        "query": q,
                        "max_results": min(10, max(10, limit)),
                        "tweet.fields": "created_at,author_id",
                        "expansions": "author_id",
                        "user.fields": "username",
                    },
                    timeout=self.timeout,
                )
                if resp.status_code != 200:
                    continue
                payload = resp.json()
                users = {u["id"]: u["username"] for u in payload.get("includes", {}).get("users", [])}
                for tw in payload.get("data", []):
                    username = users.get(tw.get("author_id", ""), "insider")
                    text = str(tw.get("text", "")).strip()
                    tid = tw.get("id", "")
                    items.append(
                        NewsItem(
                            title=f"@{username}: {text[:140]}",
                            url=f"https://x.com/{username}/status/{tid}",
                            source=f"X/@{username}",
                            source_type="X_SOCIAL",
                            summary=text[:280],
                            published_at=tw.get("created_at") or utc_now_iso(),
                            asset_tags=tag_assets_from_text(text),
                            source_reliability=0.95,
                            is_geopolitical=detect_geopolitical_context(text),
                        )
                    )
            except Exception:
                continue
        return items[:limit]

    @staticmethod
    def _curated_demo_x_posts() -> list[NewsItem]:
        now = datetime.now(timezone.utc)
        templates = [
            (
                12,
                "@DeItaone: BREAKING — Announcement of additional trade tariffs sparks sharp geopolitical risk spike and global crypto sell-off",
                "https://x.com/DeItaone",
                "X/@DeItaone (Demo)",
                "X_SOCIAL",
                "Gwałtowna zapowiedź dodatkowych ceł handlowych wywołuje awersję do ryzyka na Bitcoinie i altcoinach.",
                ["bitcoin", "ethereum", "solana", "GEOPOLITICS", "MACRO"],
                True,
            ),
            (
                9,
                "@WatcherGuru: Spot Bitcoin ETF net inflows surge past $620M as institutional accumulation returns",
                "https://x.com/WatcherGuru",
                "X/@WatcherGuru (Demo)",
                "X_SOCIAL",
                "Silny napływ kapitału instytucjonalnego do funduszy ETF wzmacnia bycze momentum na rynku BTC.",
                ["bitcoin", "MACRO"],
                False,
            ),
            (
                6,
                "@VitalikButerin: Ethereum Layer 2 roadmap upgrade reduces settlement fees and boosts network adoption",
                "https://x.com/VitalikButerin",
                "X/@VitalikButerin (Demo)",
                "X_SOCIAL",
                "Aktualizacja warstwy L2 Ethereum obniża koszty transakcji i przyspiesza adopcję ekosystemu.",
                ["ethereum", "uniswap", "chainlink"],
                False,
            ),
            (
                4,
                "@WuBlockchain: Chainlink CCIP expands institutional tokenization partnership with major banks",
                "https://x.com/WuBlockchain",
                "X/@WuBlockchain (Demo)",
                "X_SOCIAL",
                "Rozszerzenie protokołu CCIP dla tokenizacji aktywów wspiera fundamentalny sentyment wokół LINK.",
                ["chainlink", "ethereum"],
                False,
            ),
            (
                2,
                "@federalreserve: Central bank signals cautious monetary policy amid inflation uncertainty and tariff pressures",
                "https://x.com/federalreserve",
                "X/@federalreserve (Demo)",
                "X_SOCIAL",
                "Ostrożna retoryka banku centralnego w obliczu niepewności inflacyjnej i napięć handlowych.",
                ["bitcoin", "ethereum", "pax-gold", "GEOPOLITICS", "MACRO"],
                True,
            ),
            (
                1,
                "@saylor: Long-term Bitcoin treasury accumulation continues despite short-term macro volatility",
                "https://x.com/saylor",
                "X/@saylor (Demo)",
                "X_SOCIAL",
                "Długoterminowa akumulacja Bitcoina pomimo krótkookresowych wahań makroekonomicznych.",
                ["bitcoin"],
                False,
            ),
        ]
        items: list[NewsItem] = []
        for days_ago, title, url, src, src_type, summary, tags, is_geo in templates:
            pub = (now - timedelta(days=days_ago, hours=2)).replace(microsecond=0).isoformat()
            items.append(
                NewsItem(
                    title=title,
                    url=url,
                    source=src,
                    source_type=src_type,
                    summary=summary,
                    published_at=pub,
                    asset_tags=tags,
                    source_reliability=0.90,
                    is_geopolitical=is_geo,
                )
            )
        return items


def _strip_html(raw: str) -> str:
    unescaped = html_lib.unescape(raw or "")
    cleaned = re.sub(r"<[^>]+>", " ", unescaped)
    return re.sub(r"\s+", " ", cleaned).strip()


def _parse_rss_date(entry: Any) -> str:
    for field_name in ("published", "updated"):
        val = entry.get(field_name)
        if val:
            try:
                dt = parsedate_to_datetime(val)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.astimezone(timezone.utc).replace(microsecond=0).isoformat()
            except Exception:
                pass
    return utc_now_iso()


def fetch_sp500_history(
    db: DatabaseManager | None = None,
    days: int = 365,
    offline_mode: bool = False,
    timeout: int = 8,
) -> pd.DataFrame:
    """
    Pobiera dzienne notowania historyczne indeksu S&P 500 (^GSPC / ^SPX) jako klasyczny benchmark TradFi
    do backtestingu i porównania strategii (buforowane lokalnie w SQLite pod kluczem 'sp500').
    Źródła: Yahoo Finance Chart API (bez klucza) -> fallback Stooq CSV -> lokalny cache SQLite.
    """
    limit_rows = max(int(days) + 30, 400)
    cached = db.get_price_history("sp500", limit_days=limit_rows) if db is not None else pd.DataFrame()
    if cached is not None and not cached.empty and len(cached) >= 30:
        try:
            last_ts = pd.to_datetime(cached["timestamp"].iloc[-1], utc=True)
            age_days = (datetime.now(timezone.utc) - last_ts.to_pydatetime()).total_seconds() / 86400.0
            if offline_mode or age_days <= 3.5:
                return cached
        except Exception:
            if offline_mode:
                return cached

    if offline_mode:
        return cached if cached is not None else pd.DataFrame()

    df_live = pd.DataFrame()

    # 1. Yahoo Finance v8 public chart endpoint (^GSPC, 2 lata świec dziennych)
    try:
        resp = requests.get(
            "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC",
            params={"range": "2y", "interval": "1d"},
            headers={"User-Agent": "Mozilla/5.0 (compatible; AI-Portfolio-Thesis-Agent/1.0)"},
            timeout=timeout,
        )
        if resp.status_code == 200:
            res_list = resp.json().get("chart", {}).get("result") or []
            if res_list:
                r0 = res_list[0]
                ts_arr = r0.get("timestamp") or []
                q0 = (r0.get("indicators", {}).get("quote") or [{}])[0]
                closes = q0.get("close") or []
                opens = q0.get("open") or closes
                highs = q0.get("high") or closes
                lows = q0.get("low") or closes
                vols = q0.get("volume") or [0.0] * len(ts_arr)
                rows = []
                for idx, ts_val in enumerate(ts_arr):
                    c_val = closes[idx] if idx < len(closes) else None
                    if c_val is None or float(c_val) <= 0:
                        continue
                    c_f = float(c_val)
                    o_f = float(opens[idx]) if (idx < len(opens) and opens[idx] is not None) else c_f
                    h_f = float(highs[idx]) if (idx < len(highs) and highs[idx] is not None) else max(o_f, c_f)
                    l_f = float(lows[idx]) if (idx < len(lows) and lows[idx] is not None) else min(o_f, c_f)
                    v_f = float(vols[idx]) if (idx < len(vols) and vols[idx] is not None) else 0.0
                    dt_iso = datetime.fromtimestamp(int(ts_val), tz=timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
                    rows.append({"timestamp": dt_iso, "open": o_f, "high": h_f, "low": l_f, "price": c_f, "volume": v_f})
                if len(rows) >= 20:
                    df_live = pd.DataFrame(rows).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").tail(limit_rows).reset_index(drop=True)
    except Exception:
        df_live = pd.DataFrame()

    # 2. Fallback: Stooq darmowe CSV (^spx)
    if df_live.empty:
        try:
            resp = requests.get(
                "https://stooq.com/q/d/l/?s=^spx&i=d",
                headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                timeout=timeout,
            )
            if resp.status_code == 200 and "Date,Open,High,Low,Close" in resp.text[:80]:
                raw_csv = pd.read_csv(io.StringIO(resp.text))
                if not raw_csv.empty and "Date" in raw_csv.columns and "Close" in raw_csv.columns:
                    raw_csv["timestamp"] = pd.to_datetime(raw_csv["Date"], utc=True, errors="coerce")
                    raw_csv["price"] = pd.to_numeric(raw_csv["Close"], errors="coerce")
                    raw_csv["open"] = pd.to_numeric(raw_csv.get("Open", raw_csv["Close"]), errors="coerce").fillna(raw_csv["price"])
                    raw_csv["high"] = pd.to_numeric(raw_csv.get("High", raw_csv["Close"]), errors="coerce").fillna(raw_csv["price"])
                    raw_csv["low"] = pd.to_numeric(raw_csv.get("Low", raw_csv["Close"]), errors="coerce").fillna(raw_csv["price"])
                    raw_csv["volume"] = pd.to_numeric(raw_csv.get("Volume", 0.0), errors="coerce").fillna(0.0)
                    clean = raw_csv[["timestamp", "open", "high", "low", "price", "volume"]].dropna(subset=["timestamp", "price"])
                    clean = clean[clean["price"] > 0].drop_duplicates(subset=["timestamp"]).sort_values("timestamp").tail(limit_rows).reset_index(drop=True)
                    if len(clean) >= 20:
                        df_live = clean
        except Exception:
            df_live = pd.DataFrame()

    if not df_live.empty:
        if db is not None:
            try:
                db.save_price_history("sp500", df_live, source="sp500_live")
            except Exception:
                pass
        return df_live

    return cached if cached is not None else pd.DataFrame()


def search_market_assets(query: str, local_catalog: dict[str, dict[str, Any]] | None = None, limit: int = 8) -> list[dict[str, Any]]:
    """
    Wyszukuje dowolne kryptowaluty przez darmowe publiczne API CoinGecko (/search)
    z natychmiastowym fallbackiem do lokalnego katalogu w trybie offline.
    """
    q = (query or "").strip()
    if len(q) < 2:
        return []

    results: list[dict[str, Any]] = []
    seen: set[str] = set()

    # 1. Wyszukiwarka na żywo CoinGecko (bez klucza API)
    try:
        resp = requests.get(
            f"{COINGECKO_API_BASE}/search",
            params={"query": q},
            headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
            timeout=6,
        )
        if resp.status_code == 200:
            for c in resp.json().get("coins", [])[: limit + 4]:
                cid = str(c.get("id", "")).strip().lower()
                if not cid or cid in seen:
                    continue
                seen.add(cid)
                results.append(
                    {
                        "coingecko_id": cid,
                        "symbol": str(c.get("symbol", "")).upper(),
                        "name": str(c.get("name", cid.title())),
                        "market_cap_rank": c.get("market_cap_rank"),
                        "source": "CoinGecko Live",
                    }
                )
                if len(results) >= limit:
                    return results
    except Exception:
        pass

    # 2. Fallback lokalny (gdy offline lub limit zapytań)
    catalog = local_catalog or ASSET_METADATA
    ql = q.lower()
    for cid, meta in catalog.items():
        if cid in seen:
            continue
        sym = str(meta.get("symbol", "")).lower()
        name = str(meta.get("name", "")).lower()
        if ql in cid or ql in sym or ql in name:
            seen.add(cid)
            results.append(
                {
                    "coingecko_id": cid,
                    "symbol": str(meta.get("symbol", cid[:5])).upper(),
                    "name": str(meta.get("name", cid.title())),
                    "market_cap_rank": None,
                    "source": "Katalog lokalny",
                }
            )
            if len(results) >= limit:
                break
    return results


def _has_network_access(host: str = "data-api.binance.vision", port: int = 443, timeout_sec: float = 2.0) -> bool:
    """Szybki test łączności na wątku daemon (nie blokuje DNS na Windows ani zamykania procesu)."""
    import socket
    import threading

    result = [False]

    def _probe() -> None:
        for h in (host, "api.coingecko.com"):
            try:
                with socket.create_connection((h, port), timeout=timeout_sec):
                    result[0] = True
                    return
            except OSError:
                continue

    t = threading.Thread(target=_probe, daemon=True)
    t.start()
    t.join(timeout=timeout_sec)
    return result[0]


# ==============================================================================
# 5. ORKIESTRATOR AGENTA EKSTRAKCJI (SCRAPER AGENT)
# ==============================================================================
class ScraperAgent:
    """Agent Ekstrakcji Danych (MAS Agent #1)."""

    def __init__(
        self,
        db: DatabaseManager,
        market_provider: MarketDataProvider | None = None,
        news_providers: list[NewsSourceProvider] | None = None,
        fear_greed_provider: FearGreedProvider | None = None,
        gpr_provider: GPRProvider | None = None,
        offline_mode: bool = False,
    ):
        self.db = db
        self.offline_mode = offline_mode
        self.market_provider = market_provider or CoinGeckoMarketProvider(db=db, offline_mode=offline_mode)
        self.news_providers = news_providers or [
            RSSNewsProvider(offline_mode=offline_mode),
            BlueskySocialProvider(offline_mode=offline_mode),
            MastodonSocialProvider(offline_mode=offline_mode),
            RedditSocialProvider(offline_mode=offline_mode),
            XSocialProvider(offline_mode=offline_mode),
        ]
        self.fear_greed_provider = fear_greed_provider or FearGreedProvider(offline_mode=offline_mode)
        self.gpr_provider = gpr_provider or GeopoliticalRiskProvider(offline_mode=offline_mode)

    def run_extraction(
        self,
        extra_asset_ids: list[str] | None = None,
        historical_days: int = HISTORICAL_DAYS_DEFAULT,
        fetch_history_for_all: bool = True,
    ) -> dict[str, Any]:
        """Wykonuje pełny cykl ekstrakcji: Binance OHLC + CoinGecko + Fear&Greed + oficjalny GPR + RSS/Reddit/Bluesky/X."""
        effective_offline = self.offline_mode
        if not effective_offline and not _has_network_access():
            effective_offline = True

        if effective_offline:
            for obj in [self.market_provider, self.fear_greed_provider, self.gpr_provider, *self.news_providers]:
                if hasattr(obj, "offline_mode"):
                    obj.offline_mode = True

        active_watchlist = self.db.get_active_watchlist() if self.db else MARKET_WATCHLIST
        all_assets = list(dict.fromkeys((extra_asset_ids or []) + active_watchlist + SAFE_HAVEN_ASSETS))

        # 1. Bieżące notowania
        snapshots = self.market_provider.fetch_current_markets(all_assets)
        self.db.upsert_market_snapshots(snapshots)

        # 2. Szeregi historyczne OHLCV
        histories_updated = 0
        target_history_assets = all_assets if fetch_history_for_all else (extra_asset_ids or MARKET_WATCHLIST[:5])
        for idx, cid in enumerate(target_history_assets):
            df = self.market_provider.fetch_historical_series(cid, days=historical_days)
            if df is not None and not df.empty:
                histories_updated += 1
            if not effective_offline and idx > 0 and idx % 6 == 0:
                time.sleep(0.2)

        # 3. Wiadomości RSS + darmowe social media (Reddit, Bluesky) + X API
        raw_news: list[NewsItem] = []
        live_social_count = 0
        for provider in self.news_providers:
            try:
                if isinstance(provider, XSocialProvider):
                    # Jeśli Reddit/Bluesky dostarczyły już żywe posty social, nie mieszaj statycznego Demo X
                    fetched = provider.fetch_items(allow_demo_fallback=(live_social_count == 0))
                else:
                    fetched = provider.fetch_items()
                if isinstance(provider, (RedditSocialProvider, BlueskySocialProvider, MastodonSocialProvider)):
                    live_social_count += len(fetched)
                raw_news.extend(fetched)
            except Exception:
                continue

        if not raw_news:
            raw_news = XSocialProvider._curated_demo_x_posts()

        # 4. Crypto Fear & Greed Index
        fg_rows = self.fear_greed_provider.fetch_series(days=30)
        self.db.upsert_macro_indicators("FEAR_GREED", fg_rows)
        latest_fg = fg_rows[-1] if fg_rows else {"value": 50.0, "label": "Neutral"}

        # 5. Oficjalny GPR Caldary-Iacoviello lub skalibrowane proxy
        gpr_df = self.gpr_provider.fetch_gpr_series(news_items=raw_news)
        gpr_rows = [
            {
                "date_str": str(r["date"]),
                "value": float(r["gpr"]),
                "secondary_value": float(r["gpr_ma_30"]),
                "label": "ELEVATED" if (r["gpr"] / max(1.0, r["gpr_ma_30"])) >= GPR_SPIKE_THRESHOLD else "NORMAL",
                "source": str(r["source"]),
            }
            for _, r in gpr_df.iterrows()
        ]
        self.db.upsert_macro_indicators("GPR", gpr_rows)
        latest_gpr = gpr_rows[-1] if gpr_rows else {"value": 100.0, "secondary_value": 100.0, "source": "baseline"}

        gpr_val = float(latest_gpr["value"])
        gpr_ma = float(latest_gpr["secondary_value"] or 100.0)
        spike_ratio = round(gpr_val / max(1.0, gpr_ma), 3)

        macro_snapshot = BehavioralMacroSnapshot(
            fear_greed_value=float(latest_fg["value"]),
            fear_greed_label=str(latest_fg["label"]),
            gpr_value=gpr_val,
            gpr_ma_30=gpr_ma,
            gpr_spike_ratio=spike_ratio,
            gpr_is_elevated=spike_ratio >= GPR_SPIKE_THRESHOLD,
            gpr_source=str(latest_gpr["source"]),
        )

        return {
            "market_snapshots": snapshots,
            "histories_updated": histories_updated,
            "raw_news": raw_news,
            "macro_snapshot": macro_snapshot,
            "fg_rows": fg_rows,
            "gpr_rows": gpr_rows,
            "market_source": getattr(self.market_provider, "last_source", "unknown"),
            "live_social_count": live_social_count,
        }
