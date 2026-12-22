"""
Widok 2: Śledzone aktywa (Watchlist Manager + Sygnały Rynkowe).
- Przejrzysta lista śledzonych kryptowalut z możliwością zaznaczania/odznaczania i usuwania,
- Wyraźne oznaczenie domyślnych „Propozycji” vs aktywów „Własnych” dodanych przez wyszukiwarkę,
- Wyszukiwarka na żywo (CoinGecko Search API + fallback lokalny) pozwalająca dodać dowolny projekt,
- Podgląd uzasadnienia AI (Gemini AI / lokalne) bez dublowania tabeli w zakładce Wiadomości.
"""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from agents.brain import AnalysisCycleResult
from agents.scraper import CoinGeckoMarketProvider, search_market_assets
from config import MARKET_WATCHLIST, SAFE_HAVEN_ASSETS
from database.db_manager import DatabaseManager
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import get_crypto_icon_data_uri, render_crypto_icon_img
from ui.styles import (
    RULE_LABELS_PL,
    format_usd,
    get_help_text,
    is_gemini_rationale,
    render_action_badge,
    render_formatted_rationale,
    render_help_popover,
    render_html_safe,
    style_signals_dataframe,
)


def _fetch_single_asset_now(db: DatabaseManager, cid: str) -> None:
    """Natychmiast pobiera bieżącą cenę i historię OHLC dla nowo dodanego aktywa."""
    provider = CoinGeckoMarketProvider(db=db, offline_mode=False)
    try:
        snaps = provider.fetch_current_markets([cid])
        if snaps:
            db.upsert_market_snapshots(snaps)
        provider.fetch_historical_series(cid, days=180)
    except Exception:
        pass


def render_watchlist_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    active_set = set(active_wl)

    # 1. Górny pasek: wyszukiwarka dowolnego aktywa + pomoc
    h_left, h_right = st.columns([4.0, 1.2])
    with h_left:
        render_html_safe(
            '<div class="section-title">Śledzone aktywa i sygnały rynkowe</div>'
            '<div class="section-caption">Zaznaczaj lub odznaczaj pozycje z listy propozycji albo wyszukaj dowolną kryptowalutę, '
            'którą Agent ma analizować w kolejnych cyklach.</div>'
        )
    with h_right:
        render_help_popover(
            ["technical_score", "sentiment_nlp", "combined_score", "confidence", "safe_haven"],
            button_label="Jak czytać sygnały?",
        )

    # Wyszukiwarka na żywo (poza ograniczoną listą domyślną)
    with st.container(border=True):
        sc1, sc2 = st.columns([4.2, 1.1])
        with sc1:
            query = st.text_input(
                "Wyszukaj dowolną kryptowalutę",
                placeholder="Wpisz nazwę lub ticker (np. SUI, DOGE, AAVE, PEPE, TON, LTC, ARB)...",
                label_visibility="collapsed",
                key="wl_search_input",
            ).strip()
        with sc2:
            search_btn = st.button("Szukaj aktywa", icon=":material/search:", width="stretch", key="wl_search_btn")

        if query and (search_btn or len(query) >= 2):
            cache_key = f"wl_search_res::{query.lower()}"
            if cache_key not in st.session_state or search_btn:
                with st.spinner(f"Wyszukiwanie «{query}»..."):
                    st.session_state[cache_key] = search_market_assets(query, local_catalog=catalog, limit=6)
            found = st.session_state.get(cache_key, [])
            if not found:
                st.caption("Nie znaleziono pasujących aktywów. Spróbuj innej nazwy lub symbolu.")
            else:
                st.caption(f"Wyniki wyszukiwania dla „{query}” ({found[0].get('source', 'API')}):")
                for idx, item in enumerate(found):
                    cid = item["coingecko_id"]
                    sym = item["symbol"]
                    name = item["name"]
                    rank_str = f"#{item['market_cap_rank']}" if item.get("market_cap_rank") else "—"
                    already_tracked = cid in active_set

                    r1, r2, r3 = st.columns([3.0, 1.0, 1.3])
                    with r1:
                        st.markdown(f"**{sym}** — {name}  `{cid}`")
                    with r2:
                        st.caption(f"Ranking: {rank_str}")
                    with r3:
                        if already_tracked:
                            st.caption("Już na liście")
                        else:
                            if st.button("Dodaj i śledź", icon=":material/add:", key=f"add_wl_{cid}_{idx}", width="stretch"):
                                db.register_custom_asset(cid, sym, name, activate=True)
                                with st.spinner(f"Pobieranie notowań {sym}..."):
                                    _fetch_single_asset_now(db, cid)
                                st.success(f"Dodano **{sym} ({name})** do śledzonych aktywów. Kliknij „Odśwież analizę rynku”, aby policzyć dla niego pełną rekomendację AI.")
                                st.rerun()

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # 2. Przejrzysty filtr kategorii + interaktywna tabela z zaznaczaniem/odznaczaniem
    f1, f2 = st.columns([2.8, 1.4])
    with f1:
        view_filter = st.radio(
            "Filtr widoku",
            options=["Wszystkie w katalogu", "Tylko aktywne", "Propozycje", "Dodane własne"],
            horizontal=True,
            label_visibility="collapsed",
            key="wl_filter",
        )
    with f2:
        st.caption(f"Aktywnie śledzone: **{len(active_wl)}** + Safe Haven (**{len(SAFE_HAVEN_ASSETS)}**)")

    all_recs = db.get_latest_recommendations(limit=60)
    rec_map = {r.coingecko_id: r for r in all_recs}
    snapshots = db.get_market_snapshots()

    # Zbuduj kompletną, uporządkowaną listę: aktywne najpierw, potem odznaczone propozycje
    ordered_ids = list(dict.fromkeys(active_wl + MARKET_WATCHLIST + [cid for cid in catalog if cid not in SAFE_HAVEN_ASSETS and cid != "wrapped-bitcoin"]))
    rows = []
    for cid in ordered_ids:
        meta = catalog.get(cid, {"symbol": cid[:5].upper(), "name": cid.title(), "is_suggested": False, "is_safe_haven": False})
        is_suggested = bool(meta.get("is_suggested", False))
        is_active = cid in active_set

        if view_filter == "Tylko aktywne" and not is_active:
            continue
        if view_filter == "Propozycje" and not is_suggested:
            continue
        if view_filter == "Dodane własne" and is_suggested:
            continue

        snap = snapshots.get(cid)
        rec = rec_map.get(cid)
        price_val = snap.price_usd if snap else (rec.current_price if rec else 0.0)
        chg_str = f"{snap.change_24h_pct:+.2f}%" if snap else "—"
        sig_str = (
            (f"{rec.action} [BLOKADA]" if rec.protective_override else rec.action)
            if rec
            else ("Nowe — kliknij Odśwież" if is_active else "Nieaktywne")
        )
        rows.append(
            {
                "id": cid,
                "Ikona": get_crypto_icon_data_uri(meta["symbol"]),
                "Śledzone": is_active,
                "Status": "Aktywne" if is_active else "Wyłączone",
                "Aktywo": f"{meta['symbol']} — {meta['name']}",
                "Typ": "Propozycja" if is_suggested else "Własne",
                "Cena": format_usd(price_val) if price_val > 0 else "—",
                "24h": chg_str,
                "Sygnał AI": sig_str,
                "Pewność": f"{int(rec.confidence * 100)}%" if rec else "—",
                "Technika": f"{rec.technical_score:+.2f}" if rec else "—",
                "NLP": f"{rec.sentiment_score:+.2f}" if rec else "—",
            }
        )

    if rows:
        full_df = pd.DataFrame(rows)

        # Uniwersalne Streszczenie AI dla śledzonych aktywów
        active_recs_wl = [rec_map[cid] for cid in active_wl if cid in rec_map]
        if active_recs_wl:
            wl_buys = [r.symbol for r in active_recs_wl if r.action in {"KUP", "SILNE KUP"}]
            wl_blocks = [r.symbol for r in active_recs_wl if r.protective_override or r.action == "SPRZEDAJ"]
            avg_t = sum(r.technical_score for r in active_recs_wl) / len(active_recs_wl)
            avg_s = sum(r.sentiment_score for r in active_recs_wl) / len(active_recs_wl)
            wl_ai_ctx = {
                "active_count": len(active_wl),
                "avg_technical_score": round(avg_t, 2),
                "avg_sentiment_score": round(avg_s, 2),
                "buy_signals": wl_buys,
                "sell_or_blocked": wl_blocks,
                "assets": [
                    {"symbol": r.symbol, "action": r.action, "tech": r.technical_score, "nlp": r.sentiment_score, "confidence": r.confidence}
                    for r in active_recs_wl[:8]
                ],
            }
            wl_fallback = [
                f"**Obraz listy śledzonych:** aktywnie monitorowanych jest **{len(active_wl)}** kryptowalut (średnia technika **{avg_t:+.2f}**, średni sentyment NLP **{avg_s:+.2f}**).",
                f"**Sygnały popytowe:** {', '.join(wl_buys) if wl_buys else 'brak wyraźnych sygnałów KUP na ten moment'}.",
                f"**Sygnały ostrzegawcze:** {', '.join(wl_blocks) if wl_blocks else 'brak aktywnych blokad lub sygnałów sprzedaży'}.",
            ]
            render_ai_summary_panel(
                module_key="watchlist_signals",
                module_title="Śledzone aktywa",
                focus_hint="Streść ogólny nastrój wśród śledzonych aktywów, wskaż najsilniejsze i najsłabsze kryptowaluty z listy oraz na co warto zwrócić uwagę.",
                context_data=wl_ai_ctx,
                fallback_bullets=wl_fallback,
                teaser="Zestawienie najważniejszych sygnałów z Twojej listy śledzonych aktywów.",
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        # Czytelna tabela analityczna z ikonami, pogrubieniem kluczowych kolumn i kolorowaniem sygnałów/wskaźników
        display_cols = ["Ikona", "Aktywo", "Status", "Typ", "Cena", "24h", "Sygnał AI", "Pewność", "Technika", "NLP"]
        display_df = full_df[display_cols].copy()
        st.dataframe(
            style_signals_dataframe(
                display_df,
                signal_cols=["Sygnał AI", "Status"],
                delta_cols=["24h"],
                bold_cols=["Aktywo", "Cena", "Pewność"],
                score_cols=["Technika", "NLP"],
            ),
            width="stretch",
            hide_index=True,
            column_config={
                "Ikona": st.column_config.ImageColumn("", width="small"),
                "Typ": st.column_config.TextColumn("Kategoria", help="Propozycja = predefiniowany koszyk początkowy; Własne = dodane przez wyszukiwarkę."),
                "Technika": st.column_config.TextColumn("Technika", help=get_help_text("technical_score")),
                "NLP": st.column_config.TextColumn("NLP", help=get_help_text("sentiment_nlp")),
            },
        )

        # Oddzielny, przejrzysty panel zarządzania zaznaczeniem (checkboxy)
        with st.expander("Zarządzaj listą śledzonych aktywów", expanded=False, icon=":material/tune:"):
            edit_df = full_df[["id", "Śledzone", "Aktywo", "Typ", "Cena", "Sygnał AI"]].copy()
            edited = st.data_editor(
                edit_df,
                width="stretch",
                hide_index=True,
                disabled=["id", "Aktywo", "Typ", "Cena", "Sygnał AI"],
                column_order=["Śledzone", "Aktywo", "Typ", "Cena", "Sygnał AI"],
                column_config={
                    "Śledzone": st.column_config.CheckboxColumn("Śledź", help="Zaznacz, aby Agent pobierał dane OHLC, newsy i generował sygnały dla tego aktywa."),
                    "Typ": st.column_config.TextColumn("Kategoria"),
                },
                key=f"wl_editor_{view_filter}",
            )

            b1, b2, b3 = st.columns([1.4, 1.4, 1.6])
            with b1:
                if st.button("Zapisz zmiany na liście", icon=":material/save:", type="primary", width="stretch", key="save_wl_btn"):
                    visible_ids = set(edited["id"].tolist())
                    checked_visible = set(edited.loc[edited["Śledzone"], "id"].tolist())
                    new_active = [cid for cid in active_wl if cid not in visible_ids]
                    for cid in edited["id"].tolist():
                        if cid in checked_visible and cid not in new_active:
                            new_active.append(cid)
                    if not new_active:
                        st.warning("Pozostaw zaznaczone co najmniej 1 aktywo.")
                    else:
                        db.save_active_watchlist(new_active)
                        st.success(f"Zapisano listę śledzonych aktywów ({len(new_active)} pozycji). Kliknij „Odśwież analizę rynku”, aby przeliczyć nowe sygnały.")
                        st.rerun()
            with b2:
                if st.button("Przywróć domyślne propozycje", icon=":material/restart_alt:", width="stretch", key="reset_wl_btn"):
                    db.save_active_watchlist(list(MARKET_WATCHLIST))
                    st.info("Przywrócono domyślne propozycje śledzonych aktywów.")
                    st.rerun()
            with b3:
                custom_ids = [cid for cid, m in catalog.items() if not m.get("is_suggested")]
                if custom_ids:
                    with st.popover("Usuń własne aktywo", icon=":material/delete:"):
                        del_cid = st.selectbox(
                            "Wybierz aktywo do usunięcia",
                            options=custom_ids,
                            format_func=lambda c: f"{catalog[c]['symbol']} — {catalog[c]['name']}",
                            key="del_custom_sel",
                        )
                        if st.button("Usuń z katalogu", icon=":material/delete:", type="primary", width="stretch", key="del_custom_confirm"):
                            db.remove_custom_asset(del_cid)
                            st.rerun()

    # 3. Czysty podgląd uzasadnienia AI dla wybranego aktywa z listy śledzonych (lub Safe Haven)
    tracked_with_rec = [
        rec_map[cid]
        for cid in list(dict.fromkeys(active_wl + SAFE_HAVEN_ASSETS))
        if cid in rec_map
    ]
    if tracked_with_rec:
        st.divider()
        sel_col, _ = st.columns([2.2, 2.8])
        with sel_col:
            chosen_cid = st.selectbox(
                "Szczegółowe uzasadnienie AI dla śledzonego aktywa",
                options=[r.coingecko_id for r in tracked_with_rec],
                format_func=lambda cid: (
                    f"{rec_map[cid].symbol} — {rec_map[cid].action}"
                    f"{' (Safe Haven)' if cid in SAFE_HAVEN_ASSETS else ''}"
                ),
                key="wl_rationale_sel",
            )
        chosen = rec_map.get(chosen_cid)
        if chosen:
            rule_pl = RULE_LABELS_PL.get(chosen.rule_triggered, chosen.rule_triggered)
            render_html_safe(
                f'<div class="crypto-inline-hdr" style="margin-bottom:6px;">'
                f'{render_crypto_icon_img(chosen.symbol, size=24)}'
                f'<strong style="font-size:1.02rem;color:#0A0A0A;">{html.escape(chosen.symbol)}</strong>'
                f'{render_action_badge(chosen.action, chosen.protective_override, is_gemini=is_gemini_rationale(chosen.rationale))}'
                f'<span class="pill pill-soft">{format_usd(chosen.current_price)}</span>'
                f'<span class="pill pill-soft">{html.escape(rule_pl)}</span>'
                f'</div>'
            )
            render_formatted_rationale(chosen.rationale, chosen.protective_override)
