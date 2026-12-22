"""
Widok 3: Testy Portfela (Symulator zakupów — Paper Trading).
Umożliwia wpisanie dowolnej kwoty lub ilości aktywa, które chcesz przetestować (na dziś lub na wybraną datę wstecz),
a następnie na bieżąco porównuje:
  - wynik BEZ rekomendacji Agenta (pasywne Buy & Hold),
  - wynik Z zastosowaniem rekomendacji Agenta AI (wejścia/wyjścia + Blokady Ochronne GPR).
"""

from __future__ import annotations

from datetime import date, timedelta
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents.brain import AnalysisCycleResult
from agents.scraper import CoinGeckoMarketProvider
from database.db_manager import DatabaseManager
from testing.paper_tracker import evaluate_paper_portfolio, lookup_price_on_date
from ui.ai_summary_box import render_ai_summary_panel
from ui.crypto_icons import get_crypto_icon_data_uri
from ui.styles import (
    apply_chart_theme,
    format_usd,
    render_help_popover,
    render_html_safe,
    render_kpi_card,
    style_signals_dataframe,
)


def render_paper_trading_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    catalog = db.get_asset_catalog()
    active_wl = db.get_active_watchlist()
    held_ids = [h.coingecko_id for h in cycle.holdings] if cycle else []
    selectable_ids = list(dict.fromkeys(active_wl + held_ids + list(catalog.keys())))
    selectable_ids = [cid for cid in selectable_ids if cid not in {"tether", "usd-coin", "wrapped-bitcoin"}]

    h_l, h_r = st.columns([4.0, 1.2])
    with h_l:
        render_html_safe(
            '<div class="section-title">Symulator zakupów testowych</div>'
            '<div class="section-caption">Wpisz, jakie aktywo i za ile chcesz przetestować — system śledzi jego zachowanie '
            'i porównuje wynik z rekomendacjami Agenta AI wobec pasywnego trzymania.</div>'
        )
    with h_r:
        render_help_popover(
            ["decision_outcome", "protective_override", "bps", "hitl"],
            button_label="Jak działa symulator?",
        )

    snapshots = db.get_market_snapshots()

    # 1. Czysty, prosty formularz dodawania testowego zakupu
    with st.container(border=True):
        st.markdown("##### Dodaj testowy zakup do śledzenia")
        c1, c2, c3, c4 = st.columns([1.6, 1.0, 1.1, 1.3])
        with c1:
            chosen_cid = st.selectbox(
                "Aktywo",
                options=selectable_ids,
                format_func=lambda cid: f"{catalog.get(cid, {}).get('symbol', cid.upper())} — {catalog.get(cid, {}).get('name', cid.title())}",
                key="pt_asset_sel",
            )
        with c2:
            input_mode = st.radio("Podaj w", options=["Kwota USD", "Ilość szt."], horizontal=True, key="pt_mode")
        with c3:
            if input_mode == "Kwota USD":
                amount_input = st.number_input("Kwota zakupu · USD", min_value=10.0, max_value=1_000_000.0, value=1000.0, step=100.0, key="pt_usd")
                qty_input = 0.0
            else:
                qty_input = st.number_input("Ilość jednostek", min_value=0.0001, max_value=1_000_000.0, value=0.5, step=0.1, format="%.4f", key="pt_qty")
                amount_input = 0.0
        with c4:
            date_preset = st.selectbox(
                "Moment zakupu",
                options=["Dzisiaj", "30 dni temu", "60 dni temu", "90 dni temu", "Własna data"],
                index=1,
                help="Wybierz datę historyczną, aby od razu zobaczyć różnicę AI vs Buy & Hold, lub «Dzisiaj», aby śledzić pozycję na bieżąco w przyszłości.",
                key="pt_date_preset",
            )

        today = date.today()
        if date_preset == "Dzisiaj":
            entry_dt = today
        elif date_preset.startswith("30"):
            entry_dt = today - timedelta(days=30)
        elif date_preset.startswith("60"):
            entry_dt = today - timedelta(days=60)
        elif date_preset.startswith("90"):
            entry_dt = today - timedelta(days=90)
        else:
            entry_dt = st.date_input("Wybierz datę zakupu", value=today - timedelta(days=30), min_value=today - timedelta(days=350), max_value=today, key="pt_custom_date")

        # Podgląd ceny wejścia z bazy
        hist_preview = db.get_price_history(chosen_cid, limit_days=365)
        snap_p = snapshots[chosen_cid].price_usd if chosen_cid in snapshots else 0.0
        if entry_dt == today and snap_p > 0:
            est_entry_price, resolved_date = snap_p, today.isoformat()
        else:
            est_entry_price, resolved_date = lookup_price_on_date(hist_preview, entry_dt.isoformat(), fallback_price=snap_p)

        meta = catalog.get(chosen_cid, {"symbol": chosen_cid[:5].upper(), "name": chosen_cid.title()})
        if est_entry_price > 0:
            calc_usd = amount_input if input_mode == "Kwota USD" else (qty_input * est_entry_price)
            calc_qty = (amount_input / est_entry_price) if input_mode == "Kwota USD" else qty_input
            st.caption(
                f"Szacowana cena zakupu · {resolved_date}: **{format_usd(est_entry_price)}** • "
                f"Pozycja: **{calc_qty:,.5f} {meta['symbol']}** o wartości **${calc_usd:,.2f}**"
            )
        else:
            calc_usd, calc_qty = amount_input, qty_input
            st.caption("Brak zapisanej historii dla tego aktywa — zostanie pobrana po kliknięciu «Dodaj».")

        n_col, btn_col = st.columns([3.5, 1.4])
        with n_col:
            note_txt = st.text_input("Notatka", placeholder="Opcjonalna notatka, np. test przed realnym zakupem...", label_visibility="collapsed", key="pt_note")
        with btn_col:
            if st.button("Dodaj testowy zakup", icon=":material/add:", type="primary", width="stretch", key="pt_add_btn"):
                if est_entry_price <= 0:
                    prov = CoinGeckoMarketProvider(db=db, offline_mode=False)
                    sn = prov.fetch_current_markets([chosen_cid])
                    if sn:
                        db.upsert_market_snapshots(sn)
                        snap_p = sn[chosen_cid].price_usd
                    df_new = prov.fetch_historical_series(chosen_cid, days=180)
                    est_entry_price, resolved_date = lookup_price_on_date(df_new, entry_dt.isoformat(), fallback_price=snap_p)

                if est_entry_price <= 0:
                    st.error("Nie udało się ustalić ceny dla wybranego aktywa. Sprawdź połączenie z siecią.")
                else:
                    final_usd = amount_input if input_mode == "Kwota USD" else (qty_input * est_entry_price)
                    final_qty = (amount_input / est_entry_price) if input_mode == "Kwota USD" else qty_input
                    db.add_paper_position(
                        coingecko_id=chosen_cid,
                        symbol=meta["symbol"],
                        name=meta["name"],
                        amount_usd=final_usd,
                        quantity=final_qty,
                        entry_price=est_entry_price,
                        entry_date=resolved_date,
                        notes=note_txt,
                    )
                    st.success(f"Dodano testową pozycję: **{final_qty:,.5f} {meta['symbol']}** (${final_usd:,.2f}) od {resolved_date}.")
                    st.rerun()

    # 2. Ewaluacja zapisanych pozycji testowych + wybór trybu reinwestycji / uśredniania
    positions = db.get_paper_positions()
    if not positions:
        st.info("Dodaj powyżej pierwsze testowe aktywo (np. zakup BTC lub ETH sprzed 30 dni lub od dzisiaj), aby zobaczyć porównanie **Z rekomendacjami AI vs Bez AI**.")
        return

    st.markdown("<div style='height:6px;'></div>", unsafe_allow_html=True)
    m_c1, m_c2 = st.columns([3.2, 1.4], vertical_alignment="center")
    with m_c1:
        reinv_label = st.radio(
            "Strategia reinwestycji kapitału po sprzedaży",
            options=[
                "Pełna reinwestycja",
                "Transze DCA 50/50",
                "Tylko ochrona",
            ],
            index=0,
            horizontal=True,
            key="pt_reinv_mode",
            help=(
                "• Pełna reinwestycja: po sprzedaży ochronnej cały uratowany kapitał wraca automatycznie przy kolejnym sygnale KUP.\n"
                "• Transze DCA 50/50: kontrolowany powrót w 2 krokach (50% przy głębokim wyprzedaniu z poprawą MACD + 50% przy KUP; bez przekraczania 100% kapitału).\n"
                "• Tylko ochrona: jednorazowe wyjście do gotówki bez ponownego wejścia."
            ),
        )
    with m_c2:
        st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
        park_paxg = st.checkbox(
            "Parkuj gotówkę w złocie PAXG",
            value=False,
            key="pt_park_paxg",
            help="Gdy Agent sprzeda aktywo i czeka na sygnał KUP, wolny kapitał pracuje w stokenizowanym złocie PAXG zamiast stać na 0% w USDT.",
        )

    reinv_mode_key = {
        "Pełna reinwestycja": "reinvest_full",
        "Transze DCA 50/50": "reinvest_dca",
        "Tylko ochrona": "protect_only",
    }[reinv_label]

    needed_ids = list(dict.fromkeys(p["coingecko_id"] for p in positions))
    histories = {cid: db.get_price_history(cid, limit_days=365) for cid in needed_ids}
    paxg_hist = db.get_price_history("pax-gold", limit_days=365) if park_paxg else None
    latest_recs = {r.coingecko_id: r for r in db.get_latest_recommendations(limit=60)}
    news_items = db.get_news_items(limit=200)
    gpr_df = db.get_macro_series("GPR", limit=365)

    ev = evaluate_paper_portfolio(
        paper_positions=positions,
        price_histories=histories,
        market_snapshots=snapshots,
        latest_recs=latest_recs,
        news_items=news_items,
        gpr_df=gpr_df,
        decision_cfg=db.load_decision_config(),
        reinvestment_mode=reinv_mode_key,
        park_in_safe_haven=park_paxg,
        safe_haven_df=paxg_hist,
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # 3. Trzy zwięzłe karty KPI
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        reentry_sub = f"Wyjścia: {ev.total_protections} • Powroty KUP: {ev.total_reentries}"
        render_kpi_card(
            "Portfel z Agentem AI",
            f"${ev.total_ai_value_usd:,.2f}",
            f"Wynik: {ev.total_ai_pnl_usd:+,.2f} $ ({ev.total_ai_pnl_pct:+.2f}%) • {reentry_sub}",
            tone="good" if ev.total_ai_pnl_usd >= 0 else "bad",
            help_text="Wartość Twojego portfela testowego przy wybranym trybie reinwestycji i Blokadach Ochronnych GPR (po kosztach 15 bps).",
        )
    with k2:
        render_kpi_card(
            "Portfel bez AI · Buy & Hold",
            f"${ev.total_bh_value_usd:,.2f}",
            f"Wynik: {ev.total_bh_pnl_usd:+,.2f} $ ({ev.total_bh_pnl_pct:+.2f}%) • Wkład: ${ev.total_invested_usd:,.0f}",
            tone="good" if ev.total_bh_pnl_usd >= 0 else "bad",
            help_text="Wartość tych samych testowych zakupów, gdybyś po prostu je trzymał bez słuchania rekomendacji Agenta.",
        )
    with k3:
        diff_tone = "good" if ev.net_ai_vs_bh_usd >= 0 else "bad"
        verdict = "Przewaga rekomendacji AI" if ev.net_ai_vs_bh_usd > 0.05 else ("Remis / pozycje od dziś" if abs(ev.net_ai_vs_bh_usd) <= 0.05 else "Pasywne trzymanie wyżej")
        render_kpi_card(
            "Różnica · Agent AI vs Buy & Hold",
            f"{ev.net_ai_vs_bh_usd:+,.2f} $ ({ev.net_ai_vs_bh_pct:+.2f} pp)",
            verdict,
            tone=diff_tone if abs(ev.net_ai_vs_bh_usd) > 0.05 else "neutral",
            help_text="Bezpośrednia różnica końcowej wartości portfela testowego między stosowaniem rekomendacji Agenta a ich ignorowaniem.",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Uniwersalne Streszczenie AI dla Symulatora
    pt_ai_ctx = {
        "mode": reinv_label,
        "park_in_paxg": ev.park_in_safe_haven,
        "total_invested_usd": ev.total_invested_usd,
        "ai_value_usd": ev.total_ai_value_usd,
        "ai_pnl_pct": ev.total_ai_pnl_pct,
        "bh_value_usd": ev.total_bh_value_usd,
        "bh_pnl_pct": ev.total_bh_pnl_pct,
        "net_ai_vs_bh_usd": ev.net_ai_vs_bh_usd,
        "protections": ev.total_protections,
        "reentries": ev.total_reentries,
        "positions": [
            {
                "symbol": e.symbol,
                "entry_date": e.entry_date,
                "bh_pnl_pct": e.bh_pnl_pct,
                "ai_pnl_pct": e.ai_pnl_pct,
                "state": e.ai_state_label,
                "current_signal": e.current_signal,
            }
            for e in ev.positions[:8]
        ],
    }
    pt_fallback = [
        f"**Bilans symulacji:** wkład **${ev.total_invested_usd:,.2f}** dał **${ev.total_ai_value_usd:,.2f}** z Agentem AI ({ev.total_ai_pnl_pct:+.2f}%) wobec **${ev.total_bh_value_usd:,.2f}** w pasywnym Buy & Hold ({ev.total_bh_pnl_pct:+.2f}%).",
        f"**Efekt ochrony i powrotów:** różnica wynosi **{ev.net_ai_vs_bh_usd:+,.2f} $** ({ev.net_ai_vs_bh_pct:+.2f} pp) przy **{ev.total_protections}** wyjściach ochronnych i **{ev.total_reentries}** powrotach KUP w trybie „{reinv_label}”.",
        f"**Praktyczny wniosek:** sprawdź dziennik sygnałów poniżej, aby zobaczyć dokładne daty wejść i wyjść lub przetestuj wariant z parkowaniem gotówki w złocie PAXG.",
    ]
    render_ai_summary_panel(
        module_key=f"paper_trading_{reinv_mode_key}_{ev.park_in_safe_haven}",
        module_title="Symulator zakupów",
        focus_hint="Oceń skuteczność decyzji Agenta AI wobec pasywnego Buy & Hold w tym portfelu testowym oraz wskaż, które pozycje najbardziej zyskały lub wymagają uwagi.",
        context_data=pt_ai_ctx,
        fallback_bullets=pt_fallback,
        teaser="Podsumuj wynik portfela testowego z Agentem AI wobec pasywnego trzymania.",
    )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 4. Wykres porównawczy obu scenariuszy + znaczniki wejść (KUP/DCA) i wyjść (SPRZEDAJ)
    all_actions = [a for e in ev.positions for a in e.ai_actions_log]
    if not ev.equity_df.empty and len(ev.equity_df) >= 2:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=ev.equity_df["timestamp"], y=ev.equity_df["invested_usd"],
                mode="lines", name="Wpłacony kapitał",
                line=dict(color="#52525B", width=1.4, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ev.equity_df["timestamp"], y=ev.equity_df["buy_and_hold_usd"],
                mode="lines", name="Bez rekomendacji AI (Buy & Hold)",
                line=dict(color="#0E7490", width=2.0, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ev.equity_df["timestamp"], y=ev.equity_df["with_ai_agent_usd"],
                mode="lines", name="Z rekomendacjami Agenta AI",
                line=dict(color="#D48806", width=2.9),
            )
        )

        # Nałóż punkty transakcji (SPRZEDAJ vs KUP / REINWESTYCJA / TRANSZA DCA) na krzywą portfela AI
        if all_actions:
            eq_by_date = {
                ts.strftime("%Y-%m-%d"): float(val)
                for ts, val in zip(ev.equity_df["timestamp"], ev.equity_df["with_ai_agent_usd"])
            }
            buys_x, buys_y, buys_txt = [], [], []
            sells_x, sells_y, sells_txt = [], [], []
            for act in all_actions:
                d_str = str(act.get("Data", ""))[:10]
                if d_str not in eq_by_date:
                    continue
                is_buy = any(tok in str(act.get("Akcja Agenta", "")).upper() for tok in ("KUP", "DOKUP", "TRANSZA"))
                tip = f"<b>{act['Aktywo']} · {act['Akcja Agenta']}</b><br>Cena: {format_usd(float(act['Cena']))} · Ekspozycja: {act.get('Ekspozycja', '')}<br>{act.get('Powód', '')}"
                if is_buy:
                    buys_x.append(pd.to_datetime(d_str, utc=True))
                    buys_y.append(eq_by_date[d_str])
                    buys_txt.append(tip)
                else:
                    sells_x.append(pd.to_datetime(d_str, utc=True))
                    sells_y.append(eq_by_date[d_str])
                    sells_txt.append(tip)
            if sells_x:
                fig.add_trace(
                    go.Scatter(
                        x=sells_x, y=sells_y, mode="markers", name="Wyjście ochronne (SPRZEDAJ)",
                        marker=dict(symbol="triangle-down", size=11, color="#C41230", line=dict(width=1.2, color="#0A0A0A")),
                        hovertext=sells_txt, hoverinfo="text+x",
                    )
                )
            if buys_x:
                fig.add_trace(
                    go.Scatter(
                        x=buys_x, y=buys_y, mode="markers", name="Reinwestycja (KUP / DCA)",
                        marker=dict(symbol="triangle-up", size=11, color="#0A7A3E", line=dict(width=1.2, color="#0A0A0A")),
                        hovertext=buys_txt, hoverinfo="text+x",
                    )
                )

        park_lbl = " + PAXG" if ev.park_in_safe_haven else ""
        apply_chart_theme(fig, height=380, title=f"Wartość portfela testowego: Z Agentem AI ({reinv_label}{park_lbl}) vs Bez AI")
        fig.update_layout(
            yaxis_title="Wartość (USD)",
            hovermode="x unified",
            margin=dict(l=16, r=16, t=58, b=62),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")

        if ev.total_protections > 0 and ev.total_reentries == 0 and reinv_mode_key != "protect_only":
            st.caption(
                "Informacja: w badanym oknie po sygnale SPRZEDAJ nie pojawił się jeszcze sygnał powrotu KUP — "
                "uratowana gotówka czeka na pierwsze potwierdzenie odbicia (możesz przetestować tryb **Transze DCA 50%/50%** lub **Parkowanie w PAXG** powyżej)."
            )
    else:
        st.caption("Dla pozycji dodanych z dzisiejszą datą wykres porównawczy AI vs Buy & Hold będzie narastał wraz z kolejnymi dniami notowań.")

    # 5. Przejrzysta tabela pozycji testowych
    render_html_safe(
        '<div class="section-title">Aktywne pozycje testowe</div>'
        '<div class="section-caption">Porównanie każdej wpisanej transzy z osobna wraz z bieżącym stanem ekspozycji AI i liczbą reinwestycji.</div>'
    )
    tbl_rows = [
        {
            "Ikona": get_crypto_icon_data_uri(e.symbol),
            "ID": e.pos_id,
            "Aktywo": f"{e.symbol} ({e.name})",
            "Data zakupu": e.entry_date,
            "Wkład": f"${e.amount_usd:,.2f}",
            "Cena zakupu": format_usd(e.entry_price),
            "Cena dziś": format_usd(e.current_price),
            "Stan AI": e.ai_state_label,
            "Powroty KUP": e.ai_reentries_count,
            "Bez AI (B&H)": f"{e.bh_pnl_pct:+.2f}%",
            "Z Agentem AI": f"{e.ai_pnl_pct:+.2f}%",
            "Różnica AI": f"{e.ai_vs_bh_usd:+,.2f} $",
            "Bieżący sygnał": f"{e.current_signal} [BLOKADA]" if e.protective_override else e.current_signal,
        }
        for e in ev.positions
    ]
    tbl_df = pd.DataFrame(tbl_rows)
    st.dataframe(
        style_signals_dataframe(
            tbl_df,
            signal_cols=["Bieżący sygnał"],
            delta_cols=["Bez AI (B&H)", "Z Agentem AI", "Różnica AI"],
            bold_cols=["Aktywo", "Wkład"],
        ),
        width="stretch",
        hide_index=True,
        column_config={"Ikona": st.column_config.ImageColumn("", width="small")},
    )

    # 5b. Zbiorcze uśrednienie kosztu zakupu (DCA) oraz akumulacja sztuk (AI vs B&H)
    if ev.asset_dca_summary:
        has_multi_tranche = any(x["tranches"] > 1 for x in ev.asset_dca_summary)
        with st.expander(
            f"Uśrednienie ceny zakupu i akumulacja sztuk · {len(ev.asset_dca_summary)} aktywów",
            expanded=has_multi_tranche,
            icon=":material/layers:",
        ):
            st.caption(
                "Dla wielu zakupów tego samego aktywa system wylicza średnią ważoną cenę wejścia (DCA). "
                "Kolumna „Szt. AI (siła nabywcza)” pokazuje, ile sztuk aktywa posiada lub może dziś odkupić portfel AI względem pasywnego B&H."
            )
            dca_rows = [
                {
                    "Ikona": get_crypto_icon_data_uri(d["symbol"]),
                    "Aktywo": f"{d['symbol']} ({d['name']})",
                    "Transze": d["tranches"],
                    "Łączny wkład": f"${d['total_invested_usd']:,.2f}",
                    "Śr. cena zakupu (DCA)": format_usd(d["weighted_avg_price"]),
                    "Cena dziś": format_usd(d["current_price"]),
                    "Szt. B&H": f"{d['bh_qty']:,.5f}",
                    "Szt. AI (siła nabywcza)": f"{d['ai_effective_qty']:,.5f}",
                    "Premia sztuk (AI)": f"{d['qty_gain_pct']:+.2f}%",
                    "Różnica AI ($)": f"{d['ai_vs_bh_usd']:+,.2f} $",
                }
                for d in ev.asset_dca_summary
            ]
            dca_df = pd.DataFrame(dca_rows)
            st.dataframe(
                style_signals_dataframe(
                    dca_df,
                    delta_cols=["Premia sztuk (AI)", "Różnica AI ($)"],
                    bold_cols=["Aktywo", "Śr. cena zakupu (DCA)"],
                ),
                width="stretch",
                hide_index=True,
                column_config={"Ikona": st.column_config.ImageColumn("", width="small")},
            )

    # 6. Zwinięty dziennik sygnałów AI + zarządzanie pozycjami
    c_exp1, c_exp2 = st.columns([2.2, 1.4])
    with c_exp1:
        with st.expander(f"Sygnały Agenta wykonane w symulacji ({len(all_actions)})", expanded=False, icon=":material/history:"):
            if all_actions:
                clean_acts = [
                    {k: v for k, v in a.items() if k != "equity_at_action"}
                    for a in sorted(all_actions, key=lambda x: x["Data"], reverse=True)
                ]
                act_df = pd.DataFrame(clean_acts)
                st.dataframe(
                    style_signals_dataframe(act_df, signal_cols=["Akcja Agenta"]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("W wybranym okresie Agent nie sygnalizował zmian kierunku dla tych pozycji (utrzymywał pozycję).")
    with c_exp2:
        with st.expander("Usuń pozycję testową", expanded=False, icon=":material/delete:"):
            del_id = st.selectbox(
                "Wybierz pozycję",
                options=[e.pos_id for e in ev.positions],
                format_func=lambda pid: next(
                    (f"#{e.pos_id} • {e.symbol} (${e.amount_usd:,.0f} od {e.entry_date})" for e in ev.positions if e.pos_id == pid),
                    str(pid),
                ),
                label_visibility="collapsed",
                key="pt_del_sel",
            )
            d1, d2 = st.columns(2)
            if d1.button("Usuń wybraną", width="stretch", key="pt_del_one"):
                db.delete_paper_position(del_id)
                st.rerun()
            if d2.button("Wyczyść wszystkie", width="stretch", key="pt_del_all"):
                db.clear_paper_positions()
                st.rerun()
