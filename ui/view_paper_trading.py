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
            '<div class="section-title">Symulator zakupów testowych (Paper Trading)</div>'
            '<div class="section-caption">Wpisz, jakie aktywo i za ile chcesz przetestować — system śledzi jego zachowanie '
            'i porównuje wynik po zastosowaniu rekomendacji Agenta AI względem pasywnego trzymania.</div>'
        )
    with h_r:
        render_help_popover(
            ["decision_outcome", "protective_override", "bps", "hitl"],
            button_label="Jak działa test?",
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
            input_mode = st.radio("Podaj w", options=["Kwota ($)", "Ilość szt."], horizontal=True, key="pt_mode")
        with c3:
            if input_mode == "Kwota ($)":
                amount_input = st.number_input("Kwota zakupu ($)", min_value=10.0, max_value=1_000_000.0, value=1000.0, step=100.0, key="pt_usd")
                qty_input = 0.0
            else:
                qty_input = st.number_input("Ilość jednostek", min_value=0.0001, max_value=1_000_000.0, value=0.5, step=0.1, format="%.4f", key="pt_qty")
                amount_input = 0.0
        with c4:
            date_preset = st.selectbox(
                "Moment zakupu",
                options=["Dzisiaj (śledzenie na żywo)", "30 dni temu (test wstecz)", "60 dni temu (test wstecz)", "90 dni temu (test wstecz)", "Własna data"],
                index=1,
                help="Wybierz datę historyczną, aby od razu zobaczyć różnicę AI vs Buy & Hold, lub «Dzisiaj», aby śledzić pozycję na bieżąco w przyszłości.",
                key="pt_date_preset",
            )

        today = date.today()
        if date_preset == "Dzisiaj (śledzenie na żywo)":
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
            calc_usd = amount_input if input_mode == "Kwota ($)" else (qty_input * est_entry_price)
            calc_qty = (amount_input / est_entry_price) if input_mode == "Kwota ($)" else qty_input
            st.caption(
                f"Szacowana cena zakupu ({resolved_date}): **{format_usd(est_entry_price)}** • "
                f"Pozycja: **{calc_qty:,.5f} {meta['symbol']}** o wartości **${calc_usd:,.2f}**"
            )
        else:
            calc_usd, calc_qty = amount_input, qty_input
            st.caption("Brak zapisanej historii dla tego aktywa — zostanie pobrana po kliknięciu «Dodaj».")

        n_col, btn_col = st.columns([3.5, 1.4])
        with n_col:
            note_txt = st.text_input("Notatka (opcjonalnie)", placeholder="np. Test przed podjęciem realnej decyzji zakupu...", label_visibility="collapsed", key="pt_note")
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
                    final_usd = amount_input if input_mode == "Kwota ($)" else (qty_input * est_entry_price)
                    final_qty = (amount_input / est_entry_price) if input_mode == "Kwota ($)" else qty_input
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

    # 2. Ewaluacja zapisanych pozycji testowych
    positions = db.get_paper_positions()
    if not positions:
        st.info("Dodaj powyżej pierwsze testowe aktywo (np. zakup BTC lub ETH sprzed 30 dni lub od dzisiaj), aby zobaczyć porównanie **Z rekomendacjami AI vs Bez AI**.")
        return

    needed_ids = list(dict.fromkeys(p["coingecko_id"] for p in positions))
    histories = {cid: db.get_price_history(cid, limit_days=365) for cid in needed_ids}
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
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    # 3. Trzy zwięzłe karty KPI
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_kpi_card(
            "Portfel testowy Z rekomendacjami AI",
            f"${ev.total_ai_value_usd:,.2f}",
            f"Wynik: {ev.total_ai_pnl_usd:+,.2f} $ ({ev.total_ai_pnl_pct:+.2f}%) • Wkład: ${ev.total_invested_usd:,.0f}",
            tone="good" if ev.total_ai_pnl_usd >= 0 else "bad",
            help_text="Wartość Twojego portfela testowego przy stosowaniu sygnałów wejścia/wyjścia i Blokad Ochronnych GPR (po kosztach 15 bps).",
        )
    with k2:
        render_kpi_card(
            "Portfel testowy BEZ AI (Buy & Hold)",
            f"${ev.total_bh_value_usd:,.2f}",
            f"Wynik: {ev.total_bh_pnl_usd:+,.2f} $ ({ev.total_bh_pnl_pct:+.2f}%) • Pasywne trzymanie",
            tone="good" if ev.total_bh_pnl_usd >= 0 else "bad",
            help_text="Wartość tych samych testowych zakupów, gdybyś po prostu je trzymał bez słuchania rekomendacji Agenta.",
        )
    with k3:
        diff_tone = "good" if ev.net_ai_vs_bh_usd >= 0 else "bad"
        verdict = "Przewaga rekomendacji AI" if ev.net_ai_vs_bh_usd > 0.05 else ("Remis / pozycje od dziś" if abs(ev.net_ai_vs_bh_usd) <= 0.05 else "Pasywne trzymanie wyżej")
        render_kpi_card(
            "Różnica: Posłuchanie AI vs Brak reakcji",
            f"{ev.net_ai_vs_bh_usd:+,.2f} $ ({ev.net_ai_vs_bh_pct:+.2f} pp)",
            verdict,
            tone=diff_tone if abs(ev.net_ai_vs_bh_usd) > 0.05 else "neutral",
            help_text="Bezpośrednia różnica końcowej wartości portfela testowego między stosowaniem rekomendacji Agenta a ich ignorowaniem.",
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 4. Wykres porównawczy obu scenariuszy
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
        apply_chart_theme(fig, height=360, title="Porównanie wartości portfela testowego: Z Agentem AI vs Bez AI")
        fig.update_layout(
            yaxis_title="Wartość (USD)",
            hovermode="x unified",
            margin=dict(l=16, r=16, t=58, b=54),
            legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        )
        st.plotly_chart(fig, width="stretch")
    else:
        st.caption("Dla pozycji dodanych z dzisiejszą datą wykres porównawczy AI vs Buy & Hold będzie narastał wraz z kolejnymi dniami notowań.")

    # 5. Przejrzysta tabela pozycji testowych
    render_html_safe(
        '<div class="section-title">Aktywne pozycje testowe</div>'
        '<div class="section-caption">Porównanie każdej wpisanej pozycji osobno — w nawiasie wynik po zastosowaniu sygnałów AI i aktualna rekomendacja.</div>'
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

    # 6. Zwinięty dziennik sygnałów AI + zarządzanie pozycjami
    all_actions = [a for e in ev.positions for a in e.ai_actions_log]
    c_exp1, c_exp2 = st.columns([2.2, 1.4])
    with c_exp1:
        with st.expander(f"Sygnały Agenta wykonane w symulacji ({len(all_actions)})", expanded=False, icon=":material/history:"):
            if all_actions:
                act_df = pd.DataFrame(sorted(all_actions, key=lambda x: x["Data"], reverse=True))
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
