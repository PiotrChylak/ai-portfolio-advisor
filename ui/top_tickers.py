"""
Samoprzewijalne paski informacyjne (Ticker Tape) na górze aplikacji w stylu Swiss Soft — 3 wyraźnie rozdzielone listwy:
1. „OKAZJE RYNKOWE”: niezależne od portfela okazje z całego rynku (ze skanera matematyczno-NLP:
   ikona + symbol, cena, wynik 0–100, krótki tag typu WYPRZEDANIE / WYBICIE / SPADAJĄCY NÓŻ).
2. „ŚLEDZONE · RUCHY”: wzrosty i spadki 24h Twoich śledzonych i portfelowych aktywów
   (ikona + symbol, cena, zmiana 24h %, krótki tag ruchu).
3. „TOP NEWSY”: najważniejsze, zdeduplikowane wiadomości redakcyjne i makro
   (tag GEO/POZ/NEG/MAKRO/INFO, krótki klikalny nagłówek, skrócone źródło).
"""

from __future__ import annotations

from dataclasses import dataclass
import html
import re

import streamlit as st

from agents.brain import AnalysisCycleResult
from core.models import MarketSnapshot, NewsItem, Recommendation, TechnicalSignals
from database.db_manager import DatabaseManager
from modules.opportunity_scanner import MarketOpportunity
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import is_dark_theme, render_html_safe
from ui.view_opportunities import get_market_opportunities_cached


_STABLECOIN_IDS = {"tether", "usd-coin", "dai", "first-digital-usd", "ethena-usde"}
_STABLECOIN_SYMS = {"USDT", "USDC", "DAI", "FDUSD", "TUSD", "USDE"}

_TRUSTED_SOCIAL_DOMAINS = (
    "reuters.com",
    "bloomberg.com",
    "wsj.com",
    "economist.com",
    "cnbc.com",
    "decrypt.co",
)

_TOPIC_STOPWORDS = {
    "the", "and", "for", "with", "that", "from", "into", "over", "amid", "says",
    "said", "will", "after", "more", "than", "this", "have", "been", "about",
    "crypto", "market", "markets", "price", "prices", "could", "would", "before",
}


@dataclass
class OpportunityTickerEntry:
    symbol: str
    price_usd: float
    score_100: float
    badge_label: str
    badge_tone: str          # good | gold | warn | bad | neutral
    tooltip: str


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


def _truncate_clean(text: str, max_len: int = 60) -> str:
    cleaned = _clean_plain_text(text)
    if len(cleaned) <= max_len:
        return cleaned
    cut = cleaned[: max_len - 1]
    if " " in cut[max_len // 2 :]:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-—") + "…"


def _format_compact_price(price: float) -> str:
    """Kompaktowy, czytelny format ceny USD na pasek."""
    p = float(price or 0.0)
    if p <= 0:
        return "$—"
    if p >= 1000:
        return f"${p:,.0f}"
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


def build_opportunity_ticker_entries(
    opportunities: list[MarketOpportunity],
    max_items: int = 8,
) -> list[OpportunityTickerEntry]:
    """Buduje zwięzłe wpisy z niezależnego skanera okazji całego rynku na pasek 1."""
    if not opportunities:
        return []

    # Priorytet: potwierdzone okazje (wybicie / wyprzedanie), potem ewentualnie najciekawsze obserwowane
    confirmed = [o for o in opportunities if o.setup_kind in {"MEAN_REVERSION", "BREAKOUT"}]
    watch = [o for o in opportunities if o.setup_kind == "FALLING_KNIFE"]
    others = [o for o in opportunities if o.setup_kind not in {"MEAN_REVERSION", "BREAKOUT", "FALLING_KNIFE", "OVERBOUGHT"}]

    pool = confirmed[:max_items]
    if len(pool) < 6:
        pool.extend(watch[: max_items - len(pool)])
    if len(pool) < 5:
        pool.extend(others[: max(0, 6 - len(pool))])

    entries: list[OpportunityTickerEntry] = []
    for o in pool[:max_items]:
        tip = (
            f"{o.symbol} ({o.name}) · {o.verdict} · Wynik: {o.opportunity_score:.0f}/100 · "
            f"Z-Score: {o.z_score_60:+.2f}σ · RSI: {o.rsi_14:.1f} · Rabat 90D: {o.drawdown_90d_pct:+.1f}% · "
            f"NLP: {o.nlp_score:+.2f}"
        )
        entries.append(
            OpportunityTickerEntry(
                symbol=o.symbol,
                price_usd=o.price_usd,
                score_100=o.opportunity_score,
                badge_label=o.short_badge,
                badge_tone=o.tone,
                tooltip=tip,
            )
        )
    return entries


def _classify_tracked_mover(
    chg_24h: float,
    rec: Recommendation | None,
) -> tuple[str, str, float]:
    """Zwięzły tag ruchu 24h dla śledzonych / portfelowych aktywów (pasek 2)."""
    override = bool(rec.protective_override) if rec else False
    if override:
        return "BLOKADA", "bad", 110.0 + abs(chg_24h)
    if chg_24h >= 4.5:
        return "SILNY WZROST", "good", 100.0 + chg_24h
    if chg_24h <= -5.0:
        return "DUŻY SPADEK", "bad", 96.0 + abs(chg_24h)
    if chg_24h >= 1.5:
        return "WZROST", "good", 74.0 + chg_24h
    if chg_24h <= -2.5:
        return "SPADEK", "bad", 66.0 + abs(chg_24h)
    if chg_24h >= 0.4:
        return "NA PLUSIE", "good", 48.0 + chg_24h
    if chg_24h <= -0.8:
        return "KOREKTA", "warn", 38.0 + abs(chg_24h)
    return "STABILNY", "neutral", 18.0 + abs(chg_24h)


def build_market_ticker_entries(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
    max_items: int = 8,
) -> list[MarketTickerEntry]:
    """Zbiera wzrosty i spadki 24h wyłącznie dla śledzonych i portfelowych aktywów użytkownika."""
    _ = offline_mode  # pasek 2 opiera się w 100% na bieżących notowaniach aktywów śledzonych/portfelowych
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

    tracked_ids = list(
        dict.fromkeys(
            list(holding_chg.keys())
            + db.get_active_watchlist()
            + list(snaps.keys())
        )
    )
    candidates: dict[str, MarketTickerEntry] = {}

    for cid in tracked_ids:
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

        badge_lbl, badge_tone, prio = _classify_tracked_mover(chg, rec)
        tip_parts = [f"{sym} (Śledzone)", f"Cena: {_format_compact_price(price)}", f"24h: {chg:+.2f}%"]
        if tech and tech.rsi is not None:
            tip_parts.append(f"RSI(14): {tech.rsi:.1f}")
        if rec:
            tip_parts.append(f"Portfel/Matryca: {rec.action}")

        candidates[sym] = MarketTickerEntry(
            symbol=sym,
            price_usd=price,
            change_24h_pct=chg,
            badge_label=badge_lbl,
            badge_tone=badge_tone,
            priority=prio,
            tooltip=" · ".join(tip_parts),
        )

    # Zrównoważony dobór: top wzrosty + największe spadki wśród śledzonych
    all_entries = list(candidates.values())
    gainers = sorted(
        [e for e in all_entries if e.change_24h_pct > 0.2],
        key=lambda x: x.change_24h_pct,
        reverse=True,
    )
    selected: list[MarketTickerEntry] = list(gainers[:3])
    used = {e.symbol for e in selected}

    rest = sorted(
        [e for e in all_entries if e.symbol not in used],
        key=lambda x: (abs(x.change_24h_pct), x.priority),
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
    """Wybiera najważniejsze, zdeduplikowane (także tematycznie) wiadomości na pasek 3."""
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


def _build_ticker_css(opp_dur_s: int, market_dur_s: int, news_dur_s: int) -> str:
    """Samowystarczalny blok CSS (zero pustych linii, zero wcięć) — stonowana, niemęcząca wzroku tabela przewijana Warm Stone Glass."""
    return (
        "<style>"
        "@keyframes tk-marquee{0%{transform:translate3d(0,0,0);}100%{transform:translate3d(-50%,0,0);}}"
        "div[data-testid='stHtml']:has(.tk-stack){width:100%!important;max-width:100%!important;overflow:visible!important;box-sizing:border-box!important;}"
        ".tk-stack{display:flex!important;flex-direction:column!important;gap:0;width:100%;max-width:100%;margin:4px 0 1.05rem 0;background:rgba(246,245,239,0.88);backdrop-filter:blur(18px) saturate(145%);-webkit-backdrop-filter:blur(18px) saturate(145%);border:1px solid rgba(29,31,35,0.12);border-top:3px solid #C27D0E;border-radius:14px;box-shadow:0 6px 20px rgba(29,31,35,0.05),inset 0 1px 0 rgba(255,255,255,0.68);overflow:hidden;box-sizing:border-box;}"
        ".tk-row{display:flex!important;flex-direction:row!important;align-items:stretch!important;width:100%;max-width:100%;height:43px;background:transparent;border-bottom:1px solid rgba(29,31,35,0.075);overflow:hidden;box-sizing:border-box;}"
        ".tk-row:last-child{border-bottom:none;}"
        ".tk-row-opp{background:rgba(194,125,14,0.04);}"
        ".tk-row-market{background:rgba(246,245,239,0.32);}"
        ".tk-row-news{background:rgba(236,234,226,0.28);}"
        ".tk-label{display:inline-flex!important;align-items:center!important;gap:8px;flex:0 0 162px;padding:0 13px;background:rgba(232,229,220,0.88);color:#1D1F23;border-right:1px solid rgba(29,31,35,0.10);font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.71rem;font-weight:800;letter-spacing:0.06em;text-transform:uppercase;white-space:nowrap;box-sizing:border-box;z-index:2;}"
        ".tk-label-opp{border-left:4px solid #C27D0E;background:rgba(236,232,220,0.92);color:#1D1F23;}"
        ".tk-label-market{border-left:4px solid #146C43;}"
        ".tk-label-news{border-left:4px solid #2D3138;}"
        ".tk-dot-gold{display:inline-block;width:7px;height:7px;border-radius:50%;background:#C27D0E;flex-shrink:0;}"
        ".tk-dot-green{display:inline-block;width:7px;height:7px;border-radius:50%;background:#146C43;flex-shrink:0;}"
        ".tk-dot-ink{display:inline-block;width:7px;height:7px;border-radius:50%;background:#23262B;border:1px solid #C27D0E;box-sizing:border-box;flex-shrink:0;}"
        ".tk-viewport{position:relative;flex:1 1 auto;min-width:0;overflow:hidden!important;display:flex!important;align-items:center!important;-webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 14px,#000 calc(100% - 14px),transparent 100%);mask-image:linear-gradient(90deg,transparent 0%,#000 14px,#000 calc(100% - 14px),transparent 100%);}"
        ".tk-track{display:flex!important;flex-direction:row!important;align-items:center!important;height:100%;width:max-content!important;will-change:transform;}"
        f".tk-track-opp{{animation:tk-marquee {opp_dur_s}s linear infinite;}}"
        f".tk-track-market{{animation:tk-marquee {market_dur_s}s linear infinite;}}"
        f".tk-track-news{{animation:tk-marquee {news_dur_s}s linear infinite;}}"
        ".tk-row:hover .tk-track,.tk-row:focus-within .tk-track{animation-play-state:paused!important;}"
        ".tk-group{display:inline-flex!important;flex-direction:row!important;align-items:center!important;height:100%;flex-shrink:0!important;}"
        ".tk-item{display:inline-flex!important;align-items:center!important;gap:9px;padding:0 24px;height:100%;border-right:1px solid rgba(29,31,35,0.08);white-space:nowrap;font-size:0.87rem;line-height:1;cursor:default;box-sizing:border-box;}"
        ".tk-sym{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.90rem;font-weight:900;color:#1D1F23;letter-spacing:0.01em;}"
        ".tk-price{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-size:0.86rem;font-weight:600;color:#555A63;}"
        ".tk-sep{color:#B8B4A8;font-weight:700;}"
        ".tk-score{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-size:0.84rem;font-weight:850;color:#915906;}"
        ".tk-score-good{color:#125C39;}"
        ".tk-chg{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums;font-weight:800;font-size:0.86rem;}"
        ".tk-chg-pos{color:#146C43;}"
        ".tk-chg-neg{color:#B4233C;}"
        ".tk-chg-flat{color:#555A63;}"
        ".tk-tag{display:inline-flex!important;align-items:center!important;padding:3px 8px;border-radius:6px;font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.68rem;font-weight:800;letter-spacing:0.04em;text-transform:uppercase;border:1px solid transparent;border-left-width:3px;line-height:1.15;flex-shrink:0;}"
        ".tk-tag-good{color:#125C39;background:rgba(20,108,67,0.09);border-color:rgba(20,108,67,0.24);border-left-color:#146C43;}"
        ".tk-tag-bad{color:#9C1C32;background:rgba(180,35,60,0.08);border-color:rgba(180,35,60,0.22);border-left-color:#B4233C;}"
        ".tk-tag-gold{color:#7A4B00;background:rgba(194,125,14,0.12);border-color:rgba(194,125,14,0.32);border-left-color:#C27D0E;}"
        ".tk-tag-warn{color:#7A4B00;background:rgba(194,125,14,0.11);border-color:rgba(145,89,6,0.26);border-left-color:#915906;}"
        ".tk-tag-geo{color:#9C1C32;background:rgba(180,35,60,0.10);border-color:rgba(180,35,60,0.28);border-left-color:#B4233C;}"
        ".tk-tag-neutral{color:#2D3138;background:#E5E3DA;border-color:#CBC7BA;border-left-color:#5B6068;}"
        ".tk-news-item{display:inline-flex!important;align-items:center!important;gap:10px;padding:0 26px;height:100%;border-right:1px solid rgba(29,31,35,0.08);white-space:nowrap;text-decoration:none!important;color:#1D1F23!important;font-size:0.87rem;line-height:1;box-sizing:border-box;}"
        ".tk-news-title{font-weight:700;color:#1D1F23;}"
        ".tk-news-item:hover .tk-news-title{text-decoration:underline!important;text-decoration-color:#C27D0E!important;text-decoration-thickness:2px!important;}"
        ".tk-news-src{font-family:'JetBrains Mono',ui-monospace,Consolas,monospace;font-size:0.73rem;font-weight:700;color:#5B6068;text-transform:uppercase;letter-spacing:0.04em;}"
        "@media (max-width:720px){.tk-label{flex:0 0 124px;font-size:0.64rem;padding:0 8px;}.tk-item{font-size:0.82rem;padding:0 16px;}.tk-news-item{font-size:0.82rem;padding:0 18px;}}"
        "@media (prefers-reduced-motion:reduce){.tk-track{animation:none!important;}.tk-viewport{overflow-x:auto!important;-webkit-mask-image:none;mask-image:none;}}"
        "</style>"
    )


def build_top_tickers_html(
    opportunity_entries: list[OpportunityTickerEntry],
    market_entries: list[MarketTickerEntry],
    news_entries: list[NewsTickerEntry],
) -> tuple[str, int, int, int]:
    """
    Generuje czysty HTML dla wszystkich 3 rozdzielonych pasków oraz wyliczone czasy pętli (s).
    Zwraca: (html_markup, opp_dur_s, market_dur_s, news_dur_s).
    """
    rows_html: list[str] = []
    o_dur = 44
    m_dur = 44
    n_dur = 62

    # 1. Pasek okazji z całego rynku (niezależny od portfela)
    if opportunity_entries:
        o_items_html: list[str] = []
        for o in opportunity_entries:
            ico = render_crypto_icon_img(o.symbol, size=20)
            sc_cls = "tk-score tk-score-good" if o.badge_tone == "good" else "tk-score"
            o_items_html.append(
                f'<span class="tk-item" title="{html.escape(o.tooltip)}">'
                f'{ico} '
                f'<span class="tk-sym">{html.escape(o.symbol)}</span> '
                f'<span class="tk-price">{html.escape(_format_compact_price(o.price_usd))}</span> '
                f'<span class="tk-sep">·</span> '
                f'<span class="{sc_cls}">{o.score_100:.0f}/100</span> '
                f'<span class="tk-tag tk-tag-{o.badge_tone}">{html.escape(o.badge_label)}</span>'
                f'</span>'
            )
        o_group = "".join(o_items_html)
        o_dur = max(54, int(round(len(opportunity_entries) * 7.8)))
        rows_html.append(
            f'<div class="tk-row tk-row-opp" aria-label="Pasek okazji z całego rynku">'
            f'<div class="tk-label tk-label-opp"><span class="tk-dot-gold"></span><span>Okazje Rynkowe</span></div>'
            f'<div class="tk-viewport">'
            f'<div class="tk-track tk-track-opp">'
            f'<div class="tk-group">{o_group}</div>'
            f'<div class="tk-group" aria-hidden="true">{o_group}</div>'
            f'</div></div></div>'
        )

    # 2. Pasek wzrostów i spadków śledzonych / portfelowych aktywów
    if market_entries:
        m_items_html: list[str] = []
        for entry in market_entries:
            chg_cls = "tk-chg-pos" if entry.change_24h_pct > 0.05 else ("tk-chg-neg" if entry.change_24h_pct < -0.05 else "tk-chg-flat")
            arrow = "▲" if entry.change_24h_pct > 0.05 else ("▼" if entry.change_24h_pct < -0.05 else "•")
            ico = render_crypto_icon_img(entry.symbol, size=20)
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
        m_dur = max(54, int(round(len(market_entries) * 7.8)))
        rows_html.append(
            f'<div class="tk-row tk-row-market" aria-label="Pasek wzrostów i spadków śledzonych aktywów">'
            f'<div class="tk-label tk-label-market"><span class="tk-dot-green"></span><span>Śledzone · Ruchy</span></div>'
            f'<div class="tk-viewport">'
            f'<div class="tk-track tk-track-market">'
            f'<div class="tk-group">{m_group}</div>'
            f'<div class="tk-group" aria-hidden="true">{m_group}</div>'
            f'</div></div></div>'
        )

    # 3. Pasek najważniejszych wiadomości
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
        n_dur = max(68, int(round(total_chars * 0.155)))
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
        return "", o_dur, m_dur, n_dur

    return f'<div class="tk-stack">{"".join(rows_html)}</div>', o_dur, m_dur, n_dur


def render_top_tickers(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
) -> None:
    """Renderuje na górze strony 3 rozdzielone paski: Okazje Rynkowe, Śledzone · Ruchy oraz Top Newsy."""
    opportunities, _src = get_market_opportunities_cached(db, cycle, offline_mode=offline_mode)
    opp_entries = build_opportunity_ticker_entries(opportunities)
    market_entries = build_market_ticker_entries(db, cycle, offline_mode=offline_mode)
    news_entries = build_news_ticker_entries(db)
    markup, o_dur, m_dur, n_dur = build_top_tickers_html(opp_entries, market_entries, news_entries)
    if markup:
        st.markdown(_build_ticker_css(o_dur, m_dur, n_dur), unsafe_allow_html=True)
        render_html_safe(markup)
