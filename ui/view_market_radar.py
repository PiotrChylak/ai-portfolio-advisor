"""
Widok 5: Wiadomości, Media Społecznościowe i Makro (GPR & Fear/Greed).
Skupiony wyłącznie na źródłach informacyjnych i wskaźnikach makroekonomicznych
(tabela śledzonych aktywów i sygnałów przeniesiona bez duplikacji do zakładki „Śledzone”).
"""

from __future__ import annotations

from collections import Counter
import html
import re
import plotly.graph_objects as go
import streamlit as st

from agents.brain import AnalysisCycleResult
from agents.scraper import GeopoliticalRiskProvider
from config import get_reddit_credentials, get_x_bearer_token
from core.models import NewsItem
from database.db_manager import DatabaseManager
from modules.cognitive import PortfolioQAAssistant
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import render_crypto_icon_img
from ui.styles import (
    FEAR_GREED_LABELS_PL,
    apply_chart_theme,
    get_help_short,
    get_help_text,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    svg_icon,
)


def _is_social_post(item: NewsItem) -> bool:
    src = item.source or ""
    url = (item.url or "").lower()
    return (
        item.source_type in {"SOCIAL", "X_SOCIAL"}
        or src.startswith(("Reddit/", "Bluesky/", "Mastodon/", "X/"))
        or any(dom in url for dom in ("x.com/", "reddit.com/", "bsky.app/", "mastodon.social/"))
    )


def _social_platform_of(item: NewsItem) -> str:
    src = item.source or ""
    url = (item.url or "").lower()
    if src.startswith("Bluesky/") or "bsky.app/" in url:
        return "Bluesky"
    if src.startswith("Mastodon/") or "mastodon.social/" in url:
        return "Mastodon"
    if src.startswith("Reddit/") or "reddit.com/" in url:
        return "Reddit"
    return "Platforma X"


def _clean_plain_text(raw: str) -> str:
    """Usuwa pozostałości tagów HTML i encji (np. &#8217;, &amp;) ze strumieni RSS/Social."""
    unescaped = html.unescape(raw or "")
    no_tags = re.sub(r"<[^>]+>", " ", unescaped)
    return " ".join(no_tags.split())


_KNOWN_CRYPTO_TAGS = {"BTC", "ETH", "SOL", "LINK", "USDT", "USDC", "PAXG", "BNB", "XRP", "ADA", "AVAX", "DOT", "DOGE", "UNI", "ARB", "MATIC", "POL", "LTC", "SUI", "TON", "AAVE", "WBTC"}


def _render_news_brief(items: list[NewsItem], feed_key: str, feed_label: str) -> None:
    """Renderuje kompaktowe mini-podsumowanie strumienia + opcjonalne streszczenie przez Gemini AI."""
    if not items:
        return

    pos_n = sum(1 for x in items if x.sentiment_label == "POSITIVE")
    neg_n = sum(1 for x in items if x.sentiment_label == "NEGATIVE")
    neu_n = len(items) - pos_n - neg_n
    geo_n = sum(1 for x in items if x.is_geopolitical)
    avg_nlp = sum(x.gpr_adjusted_score for x in items) / len(items)
    nlp_col = "#075C2E" if avg_nlp >= 0.10 else ("#C41230" if avg_nlp <= -0.10 else "#0A0A0A")

    tag_counts = Counter(t.upper() for x in items for t in (x.asset_tags or []) if t and t.upper() != "CRYPTO")
    top_tags = tag_counts.most_common(5)
    top_tags_html = " ".join(
        (
            f'<span class="news-tag" style="display:inline-flex;align-items:center;gap:4px;">'
            f'{render_crypto_icon_img(tag, size=13) if tag in _KNOWN_CRYPTO_TAGS else ""}'
            f'{html.escape(tag)} ({cnt})</span>'
        )
        for tag, cnt in top_tags
    )

    top_pos = max(items, key=lambda x: x.gpr_adjusted_score)
    top_neg = min(items, key=lambda x: x.gpr_adjusted_score)

    hl_lines = []
    if top_pos.gpr_adjusted_score > 0.05:
        hl_lines.append(
            f'<div><strong style="color:#075C2E;">▲ Najsilniejszy impuls (+{top_pos.gpr_adjusted_score:.2f}):</strong> '
            f'{html.escape(_clean_plain_text(top_pos.title)[:130])} '
            f'<span style="color:#3F3F46;">({html.escape(top_pos.source)})</span></div>'
        )
    if top_neg.gpr_adjusted_score < -0.05:
        hl_lines.append(
            f'<div><strong style="color:#C41230;">▼ Główny sygnał ryzyka ({top_neg.gpr_adjusted_score:+.2f}):</strong> '
            f'{html.escape(_clean_plain_text(top_neg.title)[:130])} '
            f'<span style="color:#3F3F46;">({html.escape(top_neg.source)})</span></div>'
        )
    if top_tags_html:
        hl_lines.append(f'<div style="margin-top:6px;display:flex;flex-wrap:wrap;align-items:center;gap:5px;"><strong style="font-size:0.74rem;text-transform:uppercase;letter-spacing:0.05em;">Najczęstsze tematy:</strong> {top_tags_html}</div>')

    geo_stat_html = f'<span style="color:#9E0B24;">Geo: {geo_n}</span>' if geo_n else ""
    c_brief, c_ai = st.columns([4.1, 1.15], vertical_alignment="top")
    with c_brief:
        render_html_safe(
            f'<div class="news-brief">'
            f'<div class="news-brief-top">'
            f'<span class="news-brief-title">Mini-podsumowanie · {html.escape(feed_label)} ({len(items)})</span>'
            f'<span class="news-brief-stats">'
            f'<span style="color:#075C2E;">+{pos_n} poz.</span>'
            f'<span style="color:#3F3F46;">{neu_n} neutr.</span>'
            f'<span style="color:#C41230;">-{neg_n} neg.</span>'
            f'<span style="color:{nlp_col};">Śr. NLP: {avg_nlp:+.2f}</span>'
            f'{geo_stat_html}'
            f'</span>'
            f'</div>'
            f'<div class="news-brief-highlights">{"".join(hl_lines)}</div>'
            f'</div>'
        )
    with c_ai:
        if st.button(
            "Streszczenie AI",
            icon=":material/auto_awesome:",
            type="primary",
            width="stretch",
            key=f"ai_brief_{feed_key}",
            help="Wygeneruj 3–4 punktowe streszczenie bieżących nagłówków po polsku (Gemini 2.5 Flash).",
        ):
            with st.spinner("Synteza bieżących nagłówków..."):
                summary_txt, src_lbl = PortfolioQAAssistant().summarize_news_feed(items, feed_label=feed_label)
                st.session_state[f"news_ai_summary_{feed_key}"] = (summary_txt, src_lbl)

    saved_ai = st.session_state.get(f"news_ai_summary_{feed_key}")
    if saved_ai:
        txt, src = saved_ai
        with st.expander(f"Streszczenie AI — {feed_label} ({src})", expanded=True, icon=":material/auto_awesome:"):
            st.markdown(txt)


def _render_feed_cards(items: list[NewsItem], is_social_feed: bool = False) -> None:
    """Renderuje wyraźne 3-strefowe karty wiadomości/social z rozwijanym podglądem (<details>) bez przeładowania."""
    cards_markup: list[str] = []
    for item in items:
        if item.sentiment_label == "POSITIVE":
            s_col, s_bg, s_lbl = "#075C2E", "rgba(10, 122, 62, 0.12)", "POZYTYWNY"
        elif item.sentiment_label == "NEGATIVE":
            s_col, s_bg, s_lbl = "#9E0B24", "rgba(196, 18, 48, 0.11)", "NEGATYWNY"
        else:
            s_col, s_bg, s_lbl = "#3F3F46", "#EFEFEA", "NEUTRALNY"

        geo_badge = '<span class="pill pill-override">GEOPOLITYKA</span>' if item.is_geopolitical else ""
        pub_str = item.published_at[:16].replace("T", " ")

        clean_title = _clean_plain_text(item.title)
        full_summary = _clean_plain_text(item.summary)
        has_distinct_summary = bool(full_summary and full_summary.lower() != clean_title.lower())
        short_snippet = (full_summary[:135].rstrip() + "…") if (has_distinct_summary and len(full_summary) > 140) else (full_summary if has_distinct_summary else "")
        summary_html = f'<div class="news-summary">{html.escape(short_snippet)}</div>' if short_snippet else ""

        tags_html = ""
        if item.asset_tags:
            chips = "".join(
                (
                    f'<span class="news-tag" style="display:inline-flex;align-items:center;gap:4px;">'
                    f'{render_crypto_icon_img(t.upper(), size=13) if t.upper() in _KNOWN_CRYPTO_TAGS else ""}'
                    f'{html.escape(t)}</span>'
                )
                for t in item.asset_tags[:5]
            )
            tags_html = f'<div class="news-tags">{chips}</div>'

        preview_text = full_summary if has_distinct_summary else "Ten wpis ze strumienia RSS/Social nie zawiera dłuższego streszczenia — pełną treść artykułu otworzysz bezpośrednio w źródle poniżej."
        geo_txt = "Tak (wzmocniona waga przy podwyższonym GPR)" if item.is_geopolitical else "Nie"
        cat_pl = {
            "NEWS": "Krypto i finanse",
            "MACRO": "Makroekonomia",
            "GEOPOLITICS": "Geopolityka",
            "SOCIAL": "Media społecznościowe",
            "X_SOCIAL": "Platforma X",
        }.get(item.source_type, item.source_type)

        details_html = (
            f'<details class="news-details">'
            f'<summary>Podgląd i analiza wpływu</summary>'
            f'<div class="news-details-body">'
            f'<div>{html.escape(preview_text)}</div>'
            f'<div class="news-details-metrics">'
            f'<span><strong>Sentyment bazowy:</strong> {item.sentiment_score:+.2f}</span>'
            f'<span><strong>Po korekcie GPR:</strong> <strong style="color:{s_col};">{item.gpr_adjusted_score:+.2f}</strong></span>'
            f'<span><strong>Kategoria:</strong> {html.escape(cat_pl)}</span>'
            f'<span><strong>Geopolityka:</strong> {geo_txt}</span>'
            f'</div>'
            f'<a class="news-details-link" href="{html.escape(item.url)}" target="_blank" rel="noopener noreferrer">Otwórz pełny artykuł w źródle ↗</a>'
            f'</div>'
            f'</details>'
        )

        if is_social_feed:
            platform = _social_platform_of(item)
            if platform == "Bluesky":
                author = item.source.replace("Bluesky/", "")
                border_style = "border-left: 4px solid #0066CC;"
                meta_prefix = f'<span class="news-source" style="color:#0066CC;">Bluesky · {html.escape(author)}</span>'
            elif platform == "Mastodon":
                author = item.source.replace("Mastodon/", "")
                border_style = "border-left: 4px solid #4B4DED;"
                meta_prefix = f'<span class="news-source" style="color:#4B4DED;">Mastodon · {html.escape(author)}</span>'
            elif platform == "Reddit":
                author = item.source.replace("Reddit/", "")
                border_style = "border-left: 4px solid #C43800;"
                meta_prefix = f'<span class="news-source" style="color:#C43800;">Reddit · {html.escape(author)}</span>'
            else:
                author = item.source.replace("X/", "")
                border_style = "border-left: 4px solid #111111;"
                meta_prefix = f'<span class="news-source">𝕏 · {html.escape(author)}</span>'
        else:
            border_style = f"border-left: 4px solid {s_col};"
            meta_prefix = f'<span class="news-source">{html.escape(item.source)}</span>'

        cards_markup.append(
            f'<div class="news-card" style="{border_style}">'
            f'<div class="news-head">'
            f'<div class="news-source-wrap">{meta_prefix}<span class="news-date">{html.escape(pub_str)} UTC</span></div>'
            f'<div class="news-badges">'
            f'<span class="pill" style="color:{s_col};border-color:{s_col};background:{s_bg};">{s_lbl} · NLP {item.gpr_adjusted_score:+.2f}</span>'
            f'{geo_badge}'
            f'</div>'
            f'</div>'
            f'<a class="news-title" href="{html.escape(item.url)}" target="_blank" rel="noopener noreferrer">'
            f'{html.escape(clean_title)} ↗</a>'
            f'{summary_html}'
            f'{tags_html}'
            f'{details_html}'
            f'</div>'
        )
    if cards_markup:
        render_html_safe("".join(cards_markup))


def render_market_radar_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    sub_portals, sub_social, sub_macro = st.tabs([
        ":material/newspaper: Portale informacyjne",
        ":material/forum: Media społecznościowe",
        ":material/monitoring: Wskaźniki makro",
    ])

    all_items = db.get_news_items(limit=180)
    portal_items = [item for item in all_items if not _is_social_post(item)]
    social_items = [item for item in all_items if _is_social_post(item)]

    # ------------------------------------------------------------------
    # Podzakładka 1: Wyłącznie artykuły z portali informacyjnych (RSS)
    # ------------------------------------------------------------------
    with sub_portals:
        p1, p2, p3, p4 = st.columns([1.2, 1.2, 0.9, 1.0])
        with p1:
            cat_filter = st.selectbox(
                "Kategoria portalu",
                ["ALL", "NEWS", "MACRO", "GEOPOLITICS"],
                format_func=lambda s: {
                    "ALL": "Wszystkie portale",
                    "NEWS": "Krypto i finanse",
                    "MACRO": "Makroekonomia",
                    "GEOPOLITICS": "Geopolityka",
                }[s],
                key="portal_cat",
            )
        with p2:
            portal_sent = st.selectbox(
                "Wydźwięk NLP",
                ["Wszystkie", "NEGATIVE", "POSITIVE", "NEUTRAL"],
                format_func=lambda s: {
                    "Wszystkie": "Każdy wydźwięk",
                    "NEGATIVE": "Negatywny (ostrzegawczy)",
                    "POSITIVE": "Pozytywny",
                    "NEUTRAL": "Neutralny",
                }[s],
                key="portal_sent",
            )
        with p3:
            portal_limit = st.selectbox("Pokaż", [10, 20, 40], index=0, format_func=lambda n: f"{n} art.", key="portal_lim")
        with p4:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            render_help_popover(["sentiment_nlp", "gpr"], button_label="Jak czytać NLP?")

        shown_portals = portal_items
        if cat_filter != "ALL":
            shown_portals = [n for n in shown_portals if n.source_type == cat_filter]
        if portal_sent != "Wszystkie":
            shown_portals = [n for n in shown_portals if n.sentiment_label == portal_sent]

        if not shown_portals:
            st.info("Brak artykułów z portali spełniających wybrane filtry.")
        else:
            _render_news_brief(shown_portals, feed_key="portals", feed_label="Portale informacyjne")
            _render_feed_cards(shown_portals[:portal_limit], is_social_feed=False)

    # ------------------------------------------------------------------
    # Podzakładka 2: Social media na żywo (Bluesky, Mastodon, Reddit, X)
    # ------------------------------------------------------------------
    with sub_social:
        live_bsky = sum(1 for n in social_items if _social_platform_of(n) == "Bluesky")
        live_masto = sum(1 for n in social_items if _social_platform_of(n) == "Mastodon")
        live_reddit = sum(1 for n in social_items if _social_platform_of(n) == "Reddit")
        live_x = sum(1 for n in social_items if _social_platform_of(n) == "Platforma X" and "(Demo)" not in n.source)
        has_x_token = bool(get_x_bearer_token())
        reddit_cid, reddit_csec = get_reddit_credentials()
        has_reddit_oauth = bool(reddit_cid and reddit_csec)
        reddit_status = "OAuth2 aktywny" if has_reddit_oauth else "wymaga darmowego OAuth2 w .env"
        x_status = "API aktywne" if has_x_token else "wymaga płatnego X_BEARER_TOKEN w .env"
        st.caption(
            f"Nasłuch na żywo: **Bluesky ({live_bsky})** • **Mastodon ({live_masto})** • "
            f"**Reddit ({live_reddit} — {reddit_status})** • **X ({live_x} — {x_status})**."
        )

        s1, s2, s3 = st.columns([1.2, 1.2, 0.9])
        with s1:
            plat_filter = st.selectbox(
                "Platforma",
                ["Wszystkie", "Bluesky", "Mastodon", "Reddit", "Platforma X"],
                key="social_plat",
            )
        with s2:
            x_sent = st.selectbox(
                "Wydźwięk NLP",
                ["Wszystkie", "NEGATIVE", "POSITIVE", "NEUTRAL"],
                format_func=lambda s: {
                    "Wszystkie": "Każdy wydźwięk",
                    "NEGATIVE": "Negatywny / Szok",
                    "POSITIVE": "Pozytywny",
                    "NEUTRAL": "Neutralny",
                }[s],
                key="x_sent",
            )
        with s3:
            x_limit = st.selectbox("Pokaż", [10, 20, 40], index=0, format_func=lambda n: f"{n} postów", key="x_lim")

        shown_social = social_items
        if plat_filter != "Wszystkie":
            shown_social = [n for n in shown_social if _social_platform_of(n) == plat_filter]
        if x_sent != "Wszystkie":
            shown_social = [n for n in shown_social if n.sentiment_label == x_sent]

        if not shown_social:
            if plat_filter == "Reddit" and not has_reddit_oauth:
                st.info(
                    "**Reddit nie zwrócił wpisów (to nie błąd aplikacji).** Reddit zablokował anonimowe pobieranie "
                    "publicznych plików JSON (`HTTP 403`). Aby włączyć bezpłatny nasłuch `r/CryptoCurrency`, "
                    "`r/Bitcoin` i `r/ethereum`, utwórz darmową aplikację typu `script` na "
                    "`reddit.com/prefs/apps` i dopisz `REDDIT_CLIENT_ID` oraz `REDDIT_CLIENT_SECRET` w pliku "
                    "`Agent/.env`, a następnie kliknij **Odśwież analizę**. "
                    "Bez żadnych kluczy działają na żywo **Bluesky** i **Mastodon**."
                )
            elif plat_filter == "Reddit" and has_reddit_oauth:
                st.info(
                    "Klucze **Reddit OAuth2** są skonfigurowane — kliknij **Odśwież analizę**, aby pobrać "
                    "bieżące dyskusje z Reddita (lub rozszerz filtr „Wydźwięk NLP”)."
                )
            elif plat_filter == "Platforma X" and not has_x_token:
                st.info(
                    "**Platforma X (Twitter) nie zwróciła wpisów (to nie błąd aplikacji).** X zamknął darmowy "
                    "odczyt postów — wymaga płatnego klucza `X_BEARER_TOKEN` (X API v2) w pliku `Agent/.env`. "
                    "Statyczne posty demonstracyjne X są celowo wyłączone, gdy działają prawdziwe źródła "
                    "**Bluesky** i **Mastodon**, aby nie mieszać danych testowych z rzeczywistym sentymentem."
                )
            elif plat_filter == "Platforma X" and has_x_token:
                st.info(
                    "Klucz `X_BEARER_TOKEN` jest ustawiony, ale brak pasujących wpisów w pamięci — kliknij "
                    "**Odśwież analizę** lub zmień filtr „Wydźwięk NLP”."
                )
            else:
                st.info("Brak wpisów społecznościowych spełniających wybrane filtry.")
        else:
            _render_news_brief(shown_social, feed_key="social", feed_label="Media społecznościowe")
            _render_feed_cards(shown_social[:x_limit], is_social_feed=True)

    # ------------------------------------------------------------------
    # Podzakładka 3: Wskaźniki behawioralne i geopolityczne (GPR & F&G)
    # ------------------------------------------------------------------
    with sub_macro:
        gpr_df = db.get_macro_series("GPR", limit=90)
        active_gpr_src = ""
        if not gpr_df.empty and "source" in gpr_df.columns:
            active_gpr_src = str(gpr_df["source"].iloc[-1])
        elif cycle:
            active_gpr_src = cycle.macro_snapshot.gpr_source

        is_official_gpr = "caldara" in active_gpr_src.lower()

        # Wyraźne karty KPI Makro nad wykresami (twarde liczby i kolorowy status przed wykresem)
        if cycle is not None:
            m = cycle.macro_snapshot
            fg_pl = FEAR_GREED_LABELS_PL.get(m.fear_greed_label, m.fear_greed_label)
            fg_tone = "bad" if m.fear_greed_value >= 75 else ("good" if m.fear_greed_value <= 25 else "neutral")
            gpr_tone = "bad" if m.gpr_is_elevated else ("warn" if m.gpr_spike_ratio >= 1.1 else "good")
            mk1, mk2, mk3, mk4 = st.columns(4, gap="medium")
            with mk1:
                render_kpi_card(
                    "Indeks GPR",
                    f"{m.gpr_value:.1f} pkt",
                    "Podwyższone ryzyko" if m.gpr_is_elevated else "Poziom w normie",
                    tone=gpr_tone,
                    help_text=get_help_text("gpr"),
                )
            with mk2:
                render_kpi_card(
                    "GPR vs średnia 30D",
                    f"{m.gpr_spike_ratio:.2f}x",
                    f"Średnia 30D: {m.gpr_ma_30:.1f} pkt",
                    tone=gpr_tone,
                    help_text=get_help_text("gpr"),
                )
            with mk3:
                render_kpi_card(
                    "Fear & Greed",
                    f"{m.fear_greed_value:.0f} / 100",
                    fg_pl,
                    tone=fg_tone,
                    help_text=get_help_text("fear_greed"),
                )
            with mk4:
                render_kpi_card(
                    "Źródło GPR",
                    "Oficjalny XLS" if is_official_gpr else "Proxy RSS",
                    "Caldara & Iacoviello" if is_official_gpr else (active_gpr_src or "gpr_news_proxy"),
                    tone="good" if is_official_gpr else "warn",
                )
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

            # Uniwersalne Streszczenie AI dla Wskaźników Makro
            macro_ai_ctx = {
                "gpr_value": m.gpr_value,
                "gpr_ma_30": m.gpr_ma_30,
                "gpr_spike_ratio": m.gpr_spike_ratio,
                "gpr_is_elevated": m.gpr_is_elevated,
                "fear_greed_value": m.fear_greed_value,
                "fear_greed_label": fg_pl,
                "gpr_source": active_gpr_src or "Caldara & Iacoviello / proxy",
            }
            macro_fallback = [
                f"**Ryzyko geopolityczne GPR:** wynosi **{m.gpr_value:.1f} pkt** ({m.gpr_spike_ratio:.2f}× średniej 30D = {m.gpr_ma_30:.1f} pkt) — stan: **{'podwyższone napięcie' if m.gpr_is_elevated else 'w normie'}**.",
                f"**Emocje inwestorów:** indeks Crypto Fear & Greed na poziomie **{m.fear_greed_value:.0f}/100** wskazuje strefę **{fg_pl}**.",
                f"**Wpływ na decyzje AI:** {'podwyższony GPR aktywnie wzmacnia wagę negatywnych wiadomości i ułatwia włączenie Blokady Ochronnej.' if m.gpr_is_elevated else 'spokojne tło GPR pozwala Matrycy Decyzyjnej oceniać rynek według standardowych wag bez blokady geopolitycznej.'}",
            ]
            render_ai_summary_panel(
                module_key="macro_gpr_fg",
                module_title="Wskaźniki makro",
                focus_hint="Wyjaśnij w prostych słowach, co oznaczają dzisiejsze poziomy GPR i Fear & Greed dla inwestora na rynku kryptowalut i dla Blokady Ochronnej.",
                context_data=macro_ai_ctx,
                fallback_bullets=macro_fallback,
                teaser="Zwięzła interpretacja dzisiejszego klimatu makro, GPR i emocji rynku.",
            )
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        with st.expander("Aktualizacja oficjalnego indeksu GPR", expanded=False, icon=":material/download:"):
            g_col1, g_col2 = st.columns([1.2, 1.8], gap="medium")
            with g_col1:
                st.markdown("**1. Automatyczne pobranie**")
                st.caption("Pobiera najnowszy dzienny plik z indeksem Caldary i Iacoviello i zapisuje lokalnie.")
                if st.button("Pobierz oficjalny GPR", type="primary", width="stretch", key="dl_official_gpr"):
                    with st.spinner("Pobieranie oficjalnego indeksu GPR..."):
                        ok, msg, _ = GeopoliticalRiskProvider().download_official_gpr(db=db)
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.warning(msg)
            with g_col2:
                st.markdown("**2. Wgranie pliku lokalnego**")
                uploaded_gpr = st.file_uploader(
                    "Wgraj plik GPR",
                    type=["xls", "xlsx", "csv"],
                    key="gpr_file_uploader",
                    label_visibility="collapsed",
                )
                if uploaded_gpr is not None:
                    ok, msg, _ = GeopoliticalRiskProvider().ingest_gpr_bytes(
                        uploaded_gpr.getvalue(), uploaded_gpr.name, db=db, source_tag="caldara_iacoviello_upload"
                    )
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

        col_gpr, col_fg = st.columns(2, gap="large")
        with col_gpr:
            if not gpr_df.empty:
                fig_gpr = go.Figure()
                fig_gpr.add_trace(
                    go.Scatter(
                        x=gpr_df["date_str"], y=gpr_df["value"],
                        mode="lines", name="Dzienny GPR",
                        line=dict(color="#C41230", width=2.3),
                        fill="tozeroy", fillcolor="rgba(196, 18, 48, 0.08)",
                    )
                )
                fig_gpr.add_trace(
                    go.Scatter(
                        x=gpr_df["date_str"], y=gpr_df["secondary_value"],
                        mode="lines", name="Średnia 30D",
                        line=dict(color="#D48806", dash="dash", width=1.8),
                    )
                )
                apply_chart_theme(fig_gpr, height=350, title="Indeks Ryzyka Geopolitycznego (GPR)")
                fig_gpr.update_layout(
                    margin=dict(l=16, r=16, t=58, b=54),
                    legend=dict(orientation="h", y=-0.22, x=0.0, yanchor="top", xanchor="left"),
                )
                st.plotly_chart(fig_gpr, width="stretch", config={"displayModeBar": False})
                st.caption(get_help_short("gpr"))

        with col_fg:
            fg_df = db.get_macro_series("FEAR_GREED", limit=30)
            if not fg_df.empty:
                fig_fg = go.Figure()
                fig_fg.add_trace(
                    go.Scatter(
                        x=fg_df["date_str"], y=fg_df["value"],
                        mode="lines+markers", name="Fear & Greed",
                        line=dict(color="#0A0A0A", width=2.3),
                        marker=dict(color="#D48806", size=6, line=dict(color="#0A0A0A", width=1)),
                        fill="tozeroy", fillcolor="rgba(212, 136, 6, 0.12)",
                    )
                )
                fig_fg.add_hline(y=75, line_dash="dash", line_color="#C41230", opacity=0.65)
                fig_fg.add_hline(y=25, line_dash="dash", line_color="#0A7A3E", opacity=0.65)
                apply_chart_theme(fig_fg, height=350, title="Crypto Fear & Greed Index (0–100)")
                fig_fg.update_layout(margin=dict(l=16, r=16, t=58, b=54))
                fig_fg.update_yaxes(range=[0, 100])
                st.plotly_chart(fig_fg, width="stretch", config={"displayModeBar": False})
                st.caption(get_help_short("fear_greed"))
