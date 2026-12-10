"""
Samoprzewijalne paski informacyjne (Ticker Tape) na górze aplikacji w stylu Swiss Soft:
1. Pasek 1 („OKAZJE & RUCHY”): okazje z matrycy AI (KUP / głębokie wyprzedanie RSI) oraz
   największe wzrosty i spadki 24h (4 zwięzłe pola: ikona+symbol, cena, 24h%, krótki tag).
2. Pasek 2 („TOP NEWSY”): najważniejsze, zdeduplikowane wiadomości redakcyjne i makro
   (3 zwięzłe pola: etykieta sentymentu/GEO, krótki klikalny nagłówek, źródło).

Style CSS są samowystarczalne (wstrzykiwane razem z komponentem), a znaczniki używają
czystego HTML/CSS + ikon data-URI <img>, dzięki czemu są w 100% odporne na DOMPurify i hot-reload.
"""

from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from typing import Any

import requests
import streamlit as st

from agents.brain import AnalysisCycleResult
from core.models import MarketSnapshot, NewsItem, Recommendation, TechnicalSignals
from database.db_manager import DatabaseManager
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import render_html_safe


_STABLECOIN_IDS = {"tether", "usd-coin", "dai", "first-digital-usd", "ethena-usde"}
_STABLECOIN_SYMS = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDE"}

# Dodatkowa pula płynnych par Binance USDT do wychwytywania dużych ruchów 24h na szerokim rynku
_EXTRA_MARKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("AAVE", "AAVEUSDT"),
    ("DOGE", "DOGEUSDT"),
    ("SUI", "SUIUSDT"),
    ("TON", "TONUSDT"),
    ("ARB", "ARBUSDT"),
    ("LTC", "LTCUSDT"),
    ("NEAR", "NEARUSDT"),
    ("ATOM", "ATOMUSDT"),
    ("OP", "OPUSDT"),
    ("TRX", "TRXUSDT"),
    ("XLM", "XLMUSDT"),
)

# Zaufane konta mediów na Bluesky (fallback, gdyby brakowało newsów RSS)
_TRUSTED_SOCIAL_DOMAINS = (
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "economist.com",
    "cnbc.com",
    "decrypt.co",
)

# Słowa pomijane przy wykrywaniu duplikatów tematycznych w nagłówkach
_TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "into", "over", "amid", "says",
    "said", "will", "after", "more", "than", "this", "have", "been", "about",
    "crypto", "market", "markets", "price", "prices", "could", "would", "before",
}


@dataclass
class MarketTickerEntry:
    symbol: str
    price_usd: float
    change_24h_pct: float
    badge_label: str
    badge_tone: str          # good | bad | gold | warn | neutral
    priority: float
    tooltip: str


@dataclass
class NewsTickerEntry:
    title: str
    full_title: str
    url: str
    source: str
    badge_label: str
    badge_tone: str          # good | bad | geo | neutral
    priority: float
    tooltip: str


def _clean_plain_text(raw: str) -> str:
    unescaped = html.unescape(raw or "")
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return " ".join(no_tags.split())


def _truncate_clean(text: str, max_len: int = 62) -> str:
    cleaned = _clean_plain_text(text)
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1]
    if " " in cut[max_len // 2 :]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-—") + "…"


def _format_compact_price(price: float) -> str:
    """Kompaktowy, czytelny format ceny USD na pasek (bez nadmiarowych zer)."""
    p = float(price or 0.0)
    if p <= 0:
        return "$—"
    if p >= 1000:
        return f"${p:,.0f}"
    if p >= 10:
        return f"${p:,.2f}"
    if p >= 1:
        return f"${p:,.2f}"
    if p >= 0.01:
        return f"${p:,.4f}"
    return f"${p:,.5f}"


def _short_source_name(source: str) -> str:
    s = (source or "Rynek").strip()
    if s.startswith("Bluesky/@"):
        s = s.replace("Bluesky/@", "").split(".")[0].upper()
    elif "/" in s:
        s = s.split("/", 1)[0]
    s = s.replace(" World News", "").replace(" Business", "").replace(" Economy", "")
    if len(s) > 14:
        s = s[:13].rstrip() + "…"
    return s


def _topic_keywords(title: str) -> set[str]:
    words = re.findall(r"[a-zA-Z]{4,}", (title or "").lower())
    return {w for w in words if w not in _TOPIC_STOPWORDS}


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_extra_binance_movers() -> list[dict[str, Any]]:
    """
    Lekkie, buforowane (5 min) zapytanie do publicznego Binance API (bez klucza)
    dla puli płynnych altcoinów — wychwytuje duże wzrosty/spadki spoza portfela.
    """
    symbols_param = json.dumps([pair for _, pair in _EXTRA_MARKET_PAIRS], separators=(",", ":"))
    try:
        resp = requests.get(
            "https://api.binance.com/api/v3/ticker/24hr",
            params={"symbols": symbols_param},
            headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
            timeout=2.5,
        )
        if resp.status_code != 200:
            return []
        payload = resp.json()
        if not isinstance(payload, list):
            return []
        pair_to_sym = {pair: sym for sym, pair in _EXTRA_MARKET_PAIRS}
        rows: list[dict[str, Any]] = []
        for item in payload:
            pair = str(item.get("symbol") or "")
            sym = pair_to_sym.get(pair)
            if not sym:
                continue
            price = float(item.get("lastPrice") or 0.0)
            chg = float(item.get("priceChangePercent") or 0.0)
            if price > 0:
                rows.append({"symbol": sym, "price_usd": price, "change_24h_pct": round(chg, 2)})
        return rows
    except Exception:
        return []


def _classify_market_item(
    symbol: str,
    price: float,
    chg_24h: float,
    rec: Recommendation | None,
    tech: TechnicalSignals | None,
) -> tuple[str, str, float]:
    """
    Wyznacza zwięzłą, niepowtarzalną etykietę (etykieta, ton, priorytet) na podstawie
    sygnałów AI, dużych ruchów 24h oraz skrajnych odczytów RSI.
    """
    rsi = tech.rsi if (tech and tech.rsi is not None) else None
    action = rec.action if rec else ""
    override = bool(rec.protective_override) if rec else False

    # 1. Wyraźna okazja z matrycy AI
    if action == "SILNE KUP":
        return "SILNA OKAZJA", "good", 125.0 + abs(chg_24h)
    if action == "KUP":
        return "OKAZJA KUP", "good", 112.0 + abs(chg_24h)

    # 2. Aktywna blokada ochronna
    if override:
        return "BLOKADA", "bad", 104.0 + abs(chg_24h)

    # 3. Duże dzienne ruchy cenowe (mają pierwszeństwo nad ogólnym RSI, żeby uniknąć spamu „WYPRZEDANE”)
    if chg_24h >= 4.5:
        return "SILNY WZROST", "good", 98.0 + chg_24h
    if chg_24h <= -5.0:
        return "DUŻY SPADEK", "bad", 94.0 + abs(chg_24h)

    # 4. Głębokie wyprzedanie / wykupienie techniczne z konkretną wartością RSI
    if rsi is not None and rsi <= 28.0:
        return f"RSI {int(round(rsi))} · OKAZJA", "gold", 88.0 + (30.0 - rsi)
    if rsi is not None and rsi >= 72.0:
        return f"RSI {int(round(rsi))} · WYKUP.", "warn", 80.0 + (rsi - 70.0)

    # 5. Wyraźne ruchy dzienne
    if chg_24h >= 1.5:
        return "WZROST", "good", 72.0 + chg_24h
    if chg_24h <= -2.5:
        return "SPADEK", "bad", 64.0 + abs(chg_24h)

    # 6. Sygnał sprzedażowy z matrycy lub mniejszy ruch
    if action == "SPRZEDAJ":
        return "SPRZEDAJ", "bad", 56.0 + abs(chg_24h)
    if chg_24h >= 0.4:
        return "NA PLUSIE", "good", 46.0 + chg_24h
    if chg_24h <= -0.8:
        return "KOREKTA", "warn", 36.0 + abs(chg_24h)

    return "STABILNY", "neutral", 18.0 + abs(chg_24h)


def build_market_ticker_entries(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
    max_items: int = 8,
) -> list[MarketTickerEntry]:
    """Zbiera i rankuje najciekawsze okazje oraz duże wzrosty/spadki 24h (zrównoważona lista)."""
    snaps: dict[str, MarketSnapshot] = db.get_market_snapshots()
    recs_by_id: dict[str, Recommendation] = {}
    tech_by_id: dict[str, TechnicalSignals] = {}
    holding_chg: dict[str, tuple[float, float]] = {}

    if cycle:
        for r in cycle.recommendations:
            recs_by_id[r.coingecko_id] = r
        tech_by_id = dict(cycle.technical_signals or {})
        for h in cycle.holdings:
            holding_chg[h.coingecko_id] = (h.price_usd, h.change_24h_pct)
    else:
        for r in db.get_latest_recommendations(limit=25):
            recs_by_id.setdefault(r.coingecko_id, r)

    candidates: dict[str, MarketTickerEntry] = {}

    # A. Aktywa z portfela i watchlisty (pełny kontekst: cena, 24h%, RSI, rekomendacja AI)
    all_ids = list(dict.fromkeys(list(snaps.keys()) + list(recs_by_id.keys())))
    for cid in all_ids:
        if cid in _STABLECOIN_IDS:
            snap_st = snaps.get(cid)
            if not snap_st or abs(snap_st.change_24h_pct) < 0.5:
                continue

        snap = snaps.get(cid)
        rec = recs_by_id.get(cid)
        tech = tech_by_id.get(cid)

        sym = (
            (snap.symbol if snap else "")
            or (rec.symbol if rec else "")
            or (tech.symbol if tech else "")
            or cid[:5]
        ).upper()
        if sym in _STABLECOIN_SYMS and (not snap or abs(snap.change_24h_pct) < 0.5):
            continue

        price = 0.0
        chg = 0.0
        if snap and snap.price_usd > 0:
            price = snap.price_usd
            chg = snap.change_24h_pct
        elif cid in holding_chg:
            price, chg = holding_chg[cid]
        elif tech and tech.current_price > 0:
            price = tech.current_price
        elif rec and rec.current_price > 0:
            price = rec.current_price

        if price <= 0:
            continue

        badge_lbl, badge_tone, prio = _classify_market_item(sym, price, chg, rec, tech)
        tip_parts = [f"{sym}", f"Cena: {_format_compact_price(price)}", f"24h: {chg:+.2f}%"]
        if tech and tech.rsi is not None:
            tip_parts.append(f"RSI(14): {tech.rsi:.1f}")
        if rec:
            tip_parts.append(f"Agent: {rec.action}")

        candidates[sym] = MarketTickerEntry(
            symbol=sym,
            price_usd=price,
            change_24h_pct=chg,
            badge_label=badge_lbl,
            badge_tone=badge_tone,
            priority=prio,
            tooltip=" · ".join(tip_parts),
        )

    # B. Opcjonalne wzbogacenie o największe ruchy 24h z szerokiego rynku (Binance, cache 5 min)
    if not offline_mode:
        extra_rows = _fetch_extra_binance_movers()
        extra_up = sorted(
            [r for r in extra_rows if r["symbol"] not in candidates and r["change_24h_pct"] >= 1.5],
            key=lambda r: r["change_24h_pct"],
            reverse=True,
        )[:3]
        extra_down = sorted(
            [r for r in extra_rows if r["symbol"] not in candidates and r["change_24h_pct"] <= -3.5],
            key=lambda r: r["change_24h_pct"],
        )[:2]
        for row in extra_up + extra_down:
            sym = row["symbol"]
            price = row["price_usd"]
            chg = row["change_24h_pct"]
            badge_lbl, badge_tone, prio = _classify_market_item(sym, price, chg, None, None)
            candidates[sym] = MarketTickerEntry(
                symbol=sym,
                price_usd=price,
                change_24h_pct=chg,
                badge_label=badge_lbl,
                badge_tone=badge_tone,
                priority=prio - 2.0,
                tooltip=f"{sym} (szeroki rynek) · Cena: {_format_compact_price(price)} · 24h: {chg:+.2f}%",
            )

    # Zrównoważony dobór: max 2-3 okazje (KUP / RSI) + top wzrosty + największe spadki
    all_entries = list(candidates.values())
    opps = sorted(
        [e for e in all_entries if "OKAZJA" in e.badge_label],
        key=lambda x: x.priority,
        reverse=True,
    )
    selected: list[MarketTickerEntry] = list(opps[:3])
    used = {e.symbol for e in selected}

    gainers = sorted(
        [e for e in all_entries if e.symbol not in used and e.change_24h_pct > 0.25],
        key=lambda x: x.change_24h_pct,
        reverse=True,
    )
    for g in gainers[:3]:
        selected.append(g)
        used.add(g.symbol)

    rest = sorted(
        [e for e in all_entries if e.symbol not in used],
        key=lambda x: (x.priority, abs(x.change_24h_pct)),
        reverse=True,
    )
    for item in rest:
        if len(selected) >= max_items:
            break
        selected.append(item)
        used.add(item.symbol)

    return selected[:max_items]


def build_news_ticker_entries(
    db: DatabaseManager,
    max_items: int = 7,
) -> list[NewsTickerEntry]:
    """Wybiera najważniejsze, zdeduplikowane (także tematycznie) wiadomości na górny pasek."""
    raw_items: list[NewsItem] = db.get_news_items(limit=120)
    if not raw_items:
        return []

    editorial = [n for n in raw_items if n.source_type in {"NEWS", "MACRO", "GEOPOLITICS"}]
    if len(editorial) < 5:
        trusted_social = [
            n
            for n in raw_items
            if n not in editorial
            and any(dom in (n.source or "").lower() or dom in (n.url or "").lower() for dom in _TRUSTED_SOCIAL_DOMAINS)
        ]
        pool = editorial + trusted_social
    else:
        pool = editorial

    if not pool:
        pool = raw_items[:20]

    scored_candidates: list[tuple[NewsTickerEntry, set[str]]] = []
    seen_keys: set[str] = set()

    for idx, item in enumerate(pool):
        clean_full = _clean_plain_text(item.title)
        if not clean_full:
            continue
        clean_full = re.sub(r"^@[a-zA-Z0-9._-]+:\s*", "", clean_full).strip()
        dedup_key = re.sub(r"[^a-z0-9]", "", clean_full.lower())[:40]
        if not dedup_key or dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        has_crypto_tag = any(
            t and t.upper() not in {"MACRO", "CRYPTO"}
            for t in (item.asset_tags or [])
        )
        recency_bonus = max(0.0, 0.35 - idx * 0.01)
        priority = (
            abs(item.gpr_adjusted_score) * 2.6
            + (0.95 if item.is_geopolitical else 0.0)
            + (0.40 if has_crypto_tag else 0.0)
            + max(0.0, item.source_reliability - 0.85)
            + recency_bonus
        )

        if item.is_geopolitical:
            badge_lbl, badge_tone = "GEO", "geo"
        elif item.sentiment_label == "POSITIVE" or item.gpr_adjusted_score >= 0.15:
            badge_lbl, badge_tone = "POZ", "good"
        elif item.sentiment_label == "NEGATIVE" or item.gpr_adjusted_score <= -0.15:
            badge_lbl, badge_tone = "NEG", "bad"
        elif item.source_type == "MACRO":
            badge_lbl, badge_tone = "MAKRO", "neutral"
        else:
            badge_lbl, badge_tone = "INFO", "neutral"

        short_src = _short_source_name(item.source)
        short_title = _truncate_clean(clean_full, max_len=60)
        tip = f"[{badge_lbl}] {clean_full} — {item.source} (NLP: {item.gpr_adjusted_score:+.2f})"

        entry = NewsTickerEntry(
            title=short_title,
            full_title=clean_full,
            url=item.url or "#",
            source=short_src,
            badge_label=badge_lbl,
            badge_tone=badge_tone,
            priority=priority,
            tooltip=tip,
        )
        scored_candidates.append((entry, _topic_keywords(clean_full)))

    scored_candidates.sort(key=lambda pair: pair[0].priority, reverse=True)

    # Deduplikacja tematyczna: nie powtarzamy dwóch prawie identycznych historii z rzędu
    picked: list[NewsTickerEntry] = []
    picked_topics: list[set[str]] = []
    for entry, kw in scored_candidates:
        if kw and any(len(kw & prev_kw) >= 3 for prev_kw in picked_topics):
            continue
        picked.append(entry)
        picked_topics.append(kw)
        if len(picked) >= max_items:
            break

    return picked


def _build_ticker_css(market_dur_s: int, news_dur_s: int) -> str:
    """Zwraca samowystarczalny blok CSS (zero pustych linii, zero wcięć) dla obu pasków."""
    return (
        "<style>"
        "@keyframes tk-marquee{0%{transform:translate3d(0,0,0);}100%{transform:translate3d(-50%,0,0);}}"
        "div[data-testid='stHtml']:has(.tk-stack){width:100%!important;max-width:100%!important;overflow:hidden!important;}"
        ".tk-stack{display:flex!important;flex-direction:column!important;gap:9px;width:100%;max-width:100%;margin:4px 0 1.05rem 0;box-sizing:border-box;}"
        ".tk-row{display:flex!important;flex-direction:row!important;align-items:stretch!important;width:100%;max-width:100%;background:#FFFFFF;border:1px solid #CECEC6;overflow:hidden;box-sizing:border-box;transition:border-color 0.15s ease;}"
        ".tk-row:hover{border-color:#111111;}"
        ".tk-row-market{height:54px;border-left:4px solid #D48806;}"
        ".tk-row-news{height:48px;border-left:4px solid #18181B;}"
        ".tk-label{display:inline-flex!important;align-items:center!important;gap:8px;flex:0 0 174px;padding:0 15px;font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.76rem;font-weight:800;letter-spacing:0.07em;text-transform:uppercase;white-space:nowrap;box-sizing:border-box;z-index:2;}"
        ".tk-label-market{background:#18181B;color:#FFFFFF;border-right:1px solid #18181B;}"
        ".tk-label-news{background:#F3F3EE;color:#0A0A0A;border-right:1px solid #D6D6CE;}"
        ".tk-dot-gold{display:inline-block;width:8px;height:8px;background:#D48806;flex-shrink:0;}"
        ".tk-dot-ink{display:inline-block;width:8px;height:8px;background:#18181B;border:1px solid #D48806;box-sizing:border-box;flex-shrink:0;}"
        ".tk-viewport{position:relative;flex:1 1 auto;min-width:0;overflow:hidden!important;display:flex!important;align-items:center!important;-webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 24px,#000 calc(100% - 24px),transparent 100%);mask-image:linear-gradient(90deg,transparent 0%,#000 24px,#000 calc(100% - 24px),transparent 100%);}"
        ".tk-track{display:flex!important;flex-direction:row!important;align-items:center!important;width:max-content!important;will-change:transform;}"
        f".tk-track-market{{animation:tk-marquee {market_dur_s}s linear infinite;}}"
        f".tk-track-news{{animation:tk-marquee {news_dur_s}s linear infinite;}}"
        ".tk-row:hover .tk-track,.tk-row:focus-within .tk-track{animation-play-state:paused!important;}"
        ".tk-group{display:inline-flex!important;flex-direction:row!important;align-items:center!important;flex-shrink:0!important;}"
        ".tk-item{display:inline-flex!important;align-items:center!important;gap:10px;padding:0 24px;height:54px;border-right:1px solid #E9E9E2;white-space:nowrap;font-size:0.92rem;line-height:1;cursor:default;box-sizing:border-box;}"
        ".tk-sym{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.94rem;font-weight:900;color:#0A0A0A;letter-spacing:0.01em;}"
        ".tk-price{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-size:0.9rem;font-weight:650;color:#27272A;}"
        ".tk-chg{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-weight:800;font-size:0.89rem;}"
        ".tk-chg-pos{color:#0A7A3E;}"
        ".tk-chg-neg{color:#C41230;}"
        ".tk-chg-flat{color:#52525B;}"
        ".tk-tag{display:inline-flex!important;align-items:center!important;padding:4px 8px;font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.7rem;font-weight:800;letter-spacing:0.04em;text-transform:uppercase;border:1px solid transparent;line-height:1.1;flex-shrink:0;}"
        ".tk-tag-good{color:#075C2E;background:rgba(10,122,62,0.11);border-color:rgba(10,122,62,0.28);}"
        ".tk-tag-bad{color:#9E0B24;background:rgba(196,18,48,0.09);border-color:rgba(196,18,48,0.26);}"
        ".tk-tag-gold{color:#7A4B00;background:rgba(212,136,6,0.16);border-color:rgba(212,136,6,0.42);}"
        ".tk-tag-warn{color:#7A4B00;background:rgba(212,136,6,0.13);border-color:rgba(154,82,0,0.30);}"
        ".tk-tag-geo{color:#9E0B24;background:#FFF1F3;border-color:rgba(196,18,48,0.32);}"
        ".tk-tag-neutral{color:#18181B;background:#EFEFEA;border-color:#D4D4CC;}"
        ".tk-news-item{display:inline-flex!important;align-items:center!important;gap:11px;padding:0 26px;height:48px;border-right:1px solid #E9E9E2;white-space:nowrap;text-decoration:none!important;color:#0A0A0A!important;font-size:0.9rem;line-height:1;box-sizing:border-box;}"
        ".tk-news-title{font-weight:700;color:#0A0A0A;}"
        ".tk-news-item:hover .tk-news-title{text-decoration:underline!important;text-decoration-color:#D48806!important;text-decoration-thickness:2px!important;}"
        ".tk-news-src{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.76rem;font-weight:700;color:#52525B;text-transform:uppercase;letter-spacing:0.04em;}"
        "@media (max-width:720px){.tk-label{flex:0 0 126px;font-size:0.67rem;padding:0 9px;}.tk-row-market{height:48px;}.tk-item{height:48px;font-size:0.84rem;padding:0 16px;}.tk-row-news{height:44px;}.tk-news-item{height:44px;font-size:0.84rem;padding:0 18px;}}"
        "@media (prefers-reduced-motion:reduce){.tk-track{animation:none!important;}.tk-viewport{overflow-x:auto!important;-webkit-mask-image:none;mask-image:none;}}"
        "</style>"
    )


def build_top_tickers_html(
    market_entries: list[MarketTickerEntry],
    news_entries: list[NewsTickerEntry],
) -> tuple[str, int, int]:
    """
    Generuje czysty HTML (bezszwowe CSS marquee) dla obu pasków oraz wyliczone czasy pętli (s).
    Zwraca (html_markup, market_duration_s, news_duration_s).
    """
    rows_html: list[str] = []
    m_dur = 46
    n_dur = 64

    if market_entries:
        m_items_html: list[str] = []
        for entry in market_entries:
            chg_cls = "tk-chg-pos" if entry.change_24h_pct > 0.05 else ("tk-chg-neg" if entry.change_24h_pct < -0.05 else "tk-chg-flat")
            arrow = "▲" if entry.change_24h_pct > 0.05 else ("▼" if entry.change_24h_pct < -0.05 else "•")
            ico = render_crypto_icon_img(entry.symbol, size=22)
            m_items_html.append(
                f'<span class="tk-item" title="{html.escape(entry.tooltip)}">'
                f'{ico} '
                f'<span class="tk-sym">{html.escape(entry.symbol)}</span> '
                f'<span class="tk-price">{html.escape(_format_compact_price(entry.price_usd))}</span> '
                f'<span class="tk-chg {chg_cls}">{arrow} {entry.change_24h_pct:+.2f}%</span> '
                f'<span class="tk-tag tk-tag-{entry.badge_tone}">{html.escape(entry.badge_label)}</span>'
                f'</span>'
            )
        m_group = "".join(m_items_html)
        m_dur = max(40, int(round(len(market_entries) * 5.8)))
        rows_html.append(
            f'<div class="tk-row tk-row-market" aria-label="Pasek okazji i zmian rynkowych">'
            f'<div class="tk-label tk-label-market"><span class="tk-dot-gold"></span><span>Okazje &amp; Ruchy</span></div>'
            f'<div class="tk-viewport">'
            f'<div class="tk-track tk-track-market">'
            f'<div class="tk-group">{m_group}</div>'
            f'<div class="tk-group" aria-hidden="true">{m_group}</div>'
            f'</div></div></div>'
        )

    if news_entries:
        n_items_html: list[str] = []
        total_chars = 0
        for item in news_entries:
            total_chars += len(item.title) + len(item.source) + 12
            safe_url = html.escape(item.url) if item.url.startswith(("http://", "https://")) else "#"
            target_attrs = ' target="_blank" rel="noopener noreferrer"' if safe_url != "#" else ""
            n_items_html.append(
                f'<a class="tk-news-item" href="{safe_url}"{target_attrs} title="{html.escape(item.tooltip)}">'
                f'<span class="tk-tag tk-tag-{item.badge_tone}">{html.escape(item.badge_label)}</span> '
                f'<span class="tk-news-title">{html.escape(item.title)}</span> '
                f'<span class="tk-news-src">· {html.escape(item.source)}</span>'
                f'</a>'
            )
        n_group = "".join(n_items_html)
        n_dur = max(56, int(round(total_chars * 0.125)))
        rows_html.append(
            f'<div class="tk-row tk-row-news" aria-label="Pasek najważniejszych wiadomości">'
            f'<div class="tk-label tk-label-news"><span class="tk-dot-ink"></span><span>Top Newsy</span></div>'
            f'<div class="tk-viewport">'
            f'<div class="tk-track tk-track-news">'
            f'<div class="tk-group">{n_group}</div>'
            f'<div class="tk-group" aria-hidden="true">{n_group}</div>'
            f'</div></div></div>'
        )

    if not rows_html:
        return "", m_dur, n_dur

    return f'<div class="tk-stack">{"".join(rows_html)}</div>', m_dur, n_dur


def render_top_tickers(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
) -> None:
    """Renderuje na górze strony oba samoprzewijalne paski (Okazje & Ruchy + Top Newsy)."""
    market_entries = build_market_ticker_entries(db, cycle, offline_mode=offline_mode)
    news_entries = build_news_ticker_entries(db)
    markup, m_dur, n_dur = build_top_tickers_html(market_entries, news_entries)
    if markup:
        st.markdown(_build_ticker_css(m_dur, n_dur), unsafe_allow_html=True)
        render_html_safe(markup)
