"""Odchudzony, przejrzysty panel boczny z wieloportfelowym menedżerem Multi-Chain (auto-detekcja sieci)."""

from __future__ import annotations

from typing import Any

import streamlit as st

from config import (
    DEFAULT_WALLET_ADDRESS,
    GCS_BUCKET_NAME,
    HISTORICAL_DAYS_DEFAULT,
    IS_CLOUD_RUN,
    WEB3_NETWORKS,
    get_gemini_api_key,
)
from database.cloud_profiles import get_profile_manager
from database.db_manager import DatabaseManager
from modules.cognitive import get_gemini_usage_stats
from ui.chat_widget import open_ai_chat_dialog
from ui.guides_dialogs import (
    open_thesis_guide_dialog,
    open_user_guide_dialog,
)
from ui.styles import format_usd, open_full_glossary_dialog, render_html_safe
from wallet.connector import (
    CHAIN_SHORT_BADGES,
    SUPPORTED_CHAIN_LABELS,
    WalletConnector,
    detect_wallet_chain,
    parse_wallet_input_lines,
    shorten_address,
)

_STABLE_IDS = {"tether", "usd-coin", "dai", "first-digital-usd"}


def merge_demo_position(
    positions: list[dict[str, Any]],
    coingecko_id: str,
    symbol: str,
    add_qty: float,
    buy_price: float,
    is_stablecoin: bool,
    average_existing: bool = True,
) -> list[dict[str, Any]]:
    """
    Dodaje pozycję do listy portfela demo lub aktualizuje istniejącą.
    Gdy `average_existing=True` i aktywo już istnieje, sumuje ilości i wylicza średnią ważoną cenę zakupu (DCA).
    """
    out = [dict(p) for p in positions]
    cid = str(coingecko_id).strip()
    sym = str(symbol).strip().upper()
    qty = float(add_qty)
    price = max(0.0, float(buy_price))
    if not cid or not sym or qty <= 0:
        return out

    for p in out:
        if str(p.get("coingecko_id", "")).strip() == cid:
            old_qty = float(p.get("balance") or 0.0)
            old_price = float(p.get("avg_buy_price") or 0.0)
            if average_existing and old_qty > 0:
                new_qty = old_qty + qty
                if old_price > 0 and price > 0:
                    new_price = (old_qty * old_price + qty * price) / new_qty
                elif price > 0:
                    new_price = price
                else:
                    new_price = old_price
            else:
                new_qty = qty
                new_price = price if price > 0 else old_price
            p["balance"] = round(new_qty, 4 if is_stablecoin else 6)
            p["avg_buy_price"] = round(new_price, 6) if new_price > 0 else 0.0
            p["is_stablecoin"] = bool(is_stablecoin)
            return out

    out.append(
        {
            "coingecko_id": cid,
            "symbol": sym,
            "balance": round(qty, 4 if is_stablecoin else 6),
            "avg_buy_price": round(price, 6) if price > 0 else (1.0 if is_stablecoin else 0.0),
            "is_stablecoin": bool(is_stablecoin),
        }
    )
    return out


@st.dialog("Kreator własnego portfela demo", width="large")
def open_demo_portfolio_builder_dialog(db: DatabaseManager) -> None:
    """Interaktywny kreator pozwalający zbudować własny portfel demo aktywo po aktywie (ilość + śr. cena zakupu)."""
    st.caption(
        "Dodawaj po kolei posiadane kryptowaluty, ich ilość oraz uśrednioną cenę zakupu (USD). "
        "Jeśli dodasz to samo aktywo ponownie, możesz automatycznie uśrednić cenę zakupu z kilku transz."
    )

    if "demo_builder_draft" not in st.session_state:
        saved = db.get_setting("custom_demo_holdings", None)
        if isinstance(saved, list) and saved:
            st.session_state["demo_builder_draft"] = [dict(x) for x in saved if isinstance(x, dict)]
        else:
            st.session_state["demo_builder_draft"] = []

    draft: list[dict[str, Any]] = st.session_state["demo_builder_draft"]
    catalog = db.get_asset_catalog()
    snapshots = db.get_market_snapshots()

    # Lista aktywów do wyboru (najpopularniejsze na górze)
    priority_order = [
        "bitcoin", "ethereum", "solana", "tether", "usd-coin", "pax-gold",
        "chainlink", "binancecoin", "ripple", "cardano", "avalanche-2",
        "polkadot", "uniswap", "aave", "tron", "litecoin", "dogecoin", "polygon-ecosystem-token",
    ]
    all_ids = list(dict.fromkeys([c for c in priority_order if c in catalog] + sorted(catalog.keys())))
    if not all_ids:
        all_ids = ["bitcoin", "ethereum", "solana", "tether"]

    def _asset_label(cid: str) -> str:
        meta = catalog.get(cid, {})
        sym = str(meta.get("symbol", cid[:5])).upper()
        name = str(meta.get("name", cid.title()))
        snap = snapshots.get(cid)
        p_hint = f" · teraz {format_usd(snap.price_usd)}" if (snap and snap.price_usd > 0) else ""
        return f"{sym} — {name}{p_hint}"

    # Formularz dodawania pojedynczej pozycji
    with st.container(border=True):
        c_asset, c_qty, c_price = st.columns([2.2, 1.1, 1.3])
        with c_asset:
            sel_cid = st.selectbox(
                "Aktywo",
                options=all_ids,
                format_func=_asset_label,
                key="demo_bld_asset",
            )
        sel_meta = catalog.get(sel_cid, {})
        sel_sym = str(sel_meta.get("symbol", sel_cid[:5])).upper()
        sel_stable = sel_cid in _STABLE_IDS or sel_sym in {"USDT", "USDC", "DAI", "FDUSD"}
        live_snap = snapshots.get(sel_cid)
        live_price = float(live_snap.price_usd) if (live_snap and live_snap.price_usd > 0) else (1.0 if sel_stable else 0.0)

        with c_qty:
            qty_in = st.number_input(
                f"Ilość ({sel_sym})",
                min_value=0.0,
                value=1000.0 if sel_stable else 0.1,
                step=100.0 if sel_stable else 0.05,
                format="%.6f" if not sel_stable else "%.2f",
                key=f"demo_bld_qty_{sel_cid}",
            )
        with c_price:
            price_in = st.number_input(
                "Śr. cena zakupu (USD)",
                min_value=0.0,
                value=1.0 if sel_stable else round(live_price, 2),
                step=0.01 if sel_stable else max(0.01, round(live_price * 0.01, 2)),
                format="%.2f",
                help="Wpisz swoją uśrednioną cenę zakupu (lub pozostaw 0, aby pominąć liczenie PnL dla tej pozycji).",
                key=f"demo_bld_price_{sel_cid}",
            )

        already_exists = any(str(p.get("coingecko_id", "")) == sel_cid for p in draft)
        avg_existing = True
        if already_exists:
            avg_existing = st.checkbox(
                f"{sel_sym} jest już na liście — dolicz jako kolejną transzę i automatycznie uśrednij cenę zakupu",
                value=True,
                key="demo_bld_avg_mode",
            )

        b_add, b_tpl, b_clr = st.columns([1.8, 1.5, 1.0])
        with b_add:
            if st.button("Dodaj / zaktualizuj aktywo", icon=":material/add:", type="primary", width="stretch", key="demo_bld_add_btn"):
                if qty_in <= 0:
                    st.warning("Podaj ilość większą od 0.")
                else:
                    st.session_state["demo_builder_draft"] = merge_demo_position(
                        draft,
                        coingecko_id=sel_cid,
                        symbol=sel_sym,
                        add_qty=qty_in,
                        buy_price=price_in,
                        is_stablecoin=sel_stable,
                        average_existing=avg_existing,
                    )
                    st.rerun()
        with b_tpl:
            if st.button("Wczytaj domyślny szablon", icon=":material/auto_fix_high:", width="stretch", key="demo_bld_tpl_btn"):
                st.session_state["demo_builder_draft"] = [
                    {**item, "avg_buy_price": 0.0} for item in WalletConnector._get_demo_portfolio(None)
                ]
                st.rerun()
        with b_clr:
            if st.button("Wyczyść", icon=":material/delete_sweep:", width="stretch", key="demo_bld_clr_btn"):
                st.session_state["demo_builder_draft"] = []
                st.rerun()

    # Podgląd budowanego portfela
    st.markdown("##### Pozycje w Twoim portfelu demo")
    if not draft:
        st.info("Lista jest na razie pusta — dodaj wyżej pierwsze aktywo (np. BTC, ETH, USDT) lub wczytaj domyślny szablon.")
    else:
        total_est = 0.0
        remove_pos: int | None = None
        for idx, p in enumerate(draft):
            cid = str(p.get("coingecko_id", ""))
            sym = str(p.get("symbol", "")).upper()
            bal = float(p.get("balance") or 0.0)
            abp = float(p.get("avg_buy_price") or 0.0)
            is_st = bool(p.get("is_stablecoin", False))
            snap = snapshots.get(cid)
            cur_p = float(snap.price_usd) if (snap and snap.price_usd > 0) else (1.0 if is_st else abp)
            val_est = bal * cur_p
            total_est += val_est
            pnl_str = ""
            if abp > 0 and cur_p > 0 and not is_st:
                pnl_pct = (cur_p - abp) / abp * 100.0
                pnl_str = f" · PnL: **{pnl_pct:+.1f}%**"
            qty_str = f"{bal:,.6f}".rstrip("0").rstrip(".")

            r_info, r_del = st.columns([5.2, 0.8], vertical_alignment="center")
            with r_info:
                buy_txt = f"śr. zakup: **{format_usd(abp)}**" if abp > 0 else "śr. zakup: *nie podano*"
                st.markdown(
                    f"**{sym}** · `{qty_str}` szt. · {buy_txt} · szac. wartość: **{format_usd(val_est)}**{pnl_str}"
                )
            with r_del:
                if st.button("", icon=":material/delete:", key=f"demo_bld_rm_{idx}_{cid}", help=f"Usuń {sym}"):
                    remove_pos = idx

        if remove_pos is not None:
            draft.pop(remove_pos)
            st.session_state["demo_builder_draft"] = draft
            st.rerun()

        st.caption(f"Łącznie **{len(draft)}** pozycji · szacowana wartość portfela: **{format_usd(total_est)}**")

    st.markdown("---")
    f1, f2 = st.columns([2.2, 1.4])
    with f1:
        if st.button(
            "Zapisz portfel demo i przelicz analizę",
            icon=":material/check_circle:",
            type="primary",
            width="stretch",
            disabled=(len(draft) == 0),
            key="demo_bld_save_btn",
        ):
            db.save_setting("custom_demo_holdings", draft)
            db.save_setting("use_demo_wallet", True)
            # Zsynchronizuj wpisane średnie ceny zakupu z mapą cost basis
            cb_map = db.get_setting("portfolio_cost_basis", {})
            if not isinstance(cb_map, dict):
                cb_map = {}
            else:
                cb_map = dict(cb_map)
            for p in draft:
                cid = str(p.get("coingecko_id", "")).strip()
                abp = float(p.get("avg_buy_price") or 0.0)
                if cid and abp > 0 and not p.get("is_stablecoin", False):
                    cb_map[cid] = abp
                elif cid in cb_map and abp <= 0:
                    cb_map.pop(cid, None)
            db.save_setting("portfolio_cost_basis", cb_map)
            st.session_state.pop("demo_builder_draft", None)
            st.session_state["sb_wallet_mode"] = "Portfel demo"
            st.session_state["force_run_cycle"] = True
            st.rerun()
    with f2:
        if st.button(
            "Przywróć domyślny demo",
            icon=":material/restart_alt:",
            width="stretch",
            key="demo_bld_reset_btn",
        ):
            db.save_setting("custom_demo_holdings", [])
            db.save_setting("use_demo_wallet", True)
            st.session_state.pop("demo_builder_draft", None)
            st.session_state["sb_wallet_mode"] = "Portfel demo"
            st.session_state["force_run_cycle"] = True
            st.rerun()


def _load_saved_wallets(db: DatabaseManager) -> list[dict[str, Any]]:
    """Wczytuje listę zapisanych portfeli ze SQLite (z automatyczną migracją starego pojedynczego adresu)."""
    saved = db.get_setting("wallet_entries", None)
    if isinstance(saved, list):
        cleaned: list[dict[str, Any]] = []
        for item in saved:
            if not isinstance(item, dict):
                continue
            addr = str(item.get("address", "")).strip()
            if not addr:
                continue
            det = detect_wallet_chain(addr)
            chain = str(item.get("chain") or det["chain"] or "auto")
            cleaned.append(
                {
                    "address": det["normalized"] if det["valid"] else addr,
                    "label": str(item.get("label", "")).strip(),
                    "chain": chain,
                    "enabled": bool(item.get("enabled", True)),
                }
            )
        return cleaned

    # Jednorazowa migracja wcześniejszego pojedynczego ustawienia wallet_address
    legacy_addr = str(db.get_setting("wallet_address", DEFAULT_WALLET_ADDRESS) or "").strip()
    if legacy_addr:
        det = detect_wallet_chain(legacy_addr)
        entry = {
            "address": det["normalized"] if det["valid"] else legacy_addr,
            "label": "Domyślny EVM" if legacy_addr == DEFAULT_WALLET_ADDRESS else "",
            "chain": "evm_auto" if det["chain"] == "evm_auto" else det["chain"],
            "enabled": True,
        }
        db.save_setting("wallet_entries", [entry])
        return [entry]
    return []


def _wallet_key(addr: str) -> str:
    s = (addr or "").strip()
    return s.lower() if s.lower().startswith(("0x", "bc1", "ltc1", "addr1")) else s


def _reset_session_for_profile_switch() -> None:
    """Czyści klucze stanu sesji zależne od bazy danych podczas logowania lub wylogowania."""
    keep_keys = {"active_page", "ui_theme", "active_profile", "_isolated_session_db_path", "_prev_active_page"}
    for key in list(st.session_state.keys()):
        if key not in keep_keys:
            st.session_state.pop(key, None)
    st.session_state["force_run_cycle"] = True


@st.dialog("Profil użytkownika", width="small")
def open_profile_dialog(db: DatabaseManager) -> None:
    """Obsługuje logowanie, tworzenie trwałego profilu (Cloud Storage / lokalnie) oraz zarządzanie kontem."""
    mgr = get_profile_manager()
    active_prof = st.session_state.get("active_profile")
    storage_desc = (
        "Google Cloud Storage (trwały zapis w chmurze)"
        if mgr.is_gcs
        else "Lokalny magazyn profili (`database/profiles/`)"
    )

    if isinstance(active_prof, dict) and active_prof.get("profile_id"):
        pid = str(active_prof["profile_id"])
        disp = str(active_prof.get("display_name") or active_prof.get("username") or "Profil")
        sync_info = mgr.get_sync_status(pid)
        last_sync = str(sync_info.get("last_sync_at") or active_prof.get("last_sync_at") or "")
        sync_lbl = f"{last_sync[:16].replace('T', ' ')} UTC" if last_sync else "po kolejnym zapisie"

        st.markdown(f"#### @{disp}")
        st.caption(f"**Magazyn:** {storage_desc}  \n**Ostatnia synchronizacja:** `{sync_lbl}`")
        if sync_info.get("error"):
            st.warning(f"Ostatnia synchronizacja nie powiodła się: {sync_info['error']}")

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Synchronizuj teraz", icon=":material/cloud_upload:", type="primary", width="stretch", key="prof_sync_now"):
                ok, info_msg = mgr.sync_db_path(db.db_path)
                if ok:
                    active_prof["last_sync_at"] = info_msg
                    st.session_state["active_profile"] = active_prof
                    st.success("Zapisano aktualny stan profilu.")
                else:
                    st.error(f"Nie udało się zsynchronizować: {info_msg}")
        with c2:
            if st.button("Wyloguj", icon=":material/logout:", width="stretch", key="prof_dlg_logout"):
                mgr.sync_db_path(db.db_path)
                st.session_state.pop("active_profile", None)
                _reset_session_for_profile_switch()
                st.rerun()

        snap_bytes = mgr.export_db_snapshot_bytes(db.db_path)
        if snap_bytes:
            st.download_button(
                "Pobierz kopię zapasową bazy (.db)",
                data=snap_bytes,
                file_name=f"doradca_{active_prof.get('username', 'profil')}.db",
                mime="application/x-sqlite3",
                icon=":material/download:",
                width="stretch",
                key="prof_download_backup",
            )

        with st.expander("Zmień hasło", expanded=False, icon=":material/key:"):
            cur_pw = st.text_input("Obecne hasło", type="password", key="prof_chg_cur")
            new_pw1 = st.text_input("Nowe hasło (min. 6 znaków)", type="password", key="prof_chg_new1")
            new_pw2 = st.text_input("Powtórz nowe hasło", type="password", key="prof_chg_new2")
            if st.button("Zapisz nowe hasło", width="stretch", key="prof_chg_save"):
                if new_pw1 != new_pw2:
                    st.error("Nowe hasła nie są identyczne.")
                else:
                    ok_ch, msg_ch = mgr.change_password(str(active_prof.get("username", "")), cur_pw, new_pw1)
                    if ok_ch:
                        st.success(msg_ch)
                    else:
                        st.error(msg_ch)
        return

    st.caption(
        f"**Magazyn profili:** {storage_desc}. "
        "Zaloguj się lub utwórz własny profil, aby Twój portfel, Symulator (Paper Trading), "
        "decyzje HITL, śledzone aktywa i raporty były dostępne przy każdym kolejnym powrocie."
    )

    tab_login, tab_reg = st.tabs(["Zaloguj się", "Utwórz trwały profil"])

    with tab_login:
        with st.form("profile_login_form", clear_on_submit=False):
            l_user = st.text_input("Login", placeholder="np. piotr.krypto")
            l_pass = st.text_input("Hasło", type="password", placeholder="Wpisz hasło")
            submitted_login = st.form_submit_button("Zaloguj się", type="primary", width="stretch")
        if submitted_login:
            ok, msg, info = mgr.authenticate_profile(l_user, l_pass)
            if ok and info is not None:
                st.session_state["active_profile"] = {
                    "profile_id": info.profile_id,
                    "username": info.username,
                    "display_name": info.display_name,
                    "local_db_path": info.local_db_path,
                    "storage_backend": info.storage_backend,
                    "last_sync_at": info.last_sync_at,
                }
                _reset_session_for_profile_switch()
                st.rerun()
            else:
                st.error(msg)

    with tab_reg:
        with st.form("profile_register_form", clear_on_submit=False):
            r_user = st.text_input("Wybierz login (3–32 znaki)", placeholder="np. anna_inv")
            r_pass1 = st.text_input("Hasło (min. 6 znaków)", type="password")
            r_pass2 = st.text_input("Powtórz hasło", type="password")
            migrate_guest = st.checkbox(
                "Przenieś mój bieżący portfel, symulator i ustawienia z tej sesji",
                value=True,
            )
            submitted_reg = st.form_submit_button("Utwórz profil i zapisz dane", type="primary", width="stretch")
        if submitted_reg:
            if r_pass1 != r_pass2:
                st.error("Podane hasła nie są identyczne.")
            else:
                ok, msg, info = mgr.register_profile(
                    r_user,
                    r_pass1,
                    migrate_from_db_path=db.db_path if migrate_guest else None,
                )
                if ok and info is not None:
                    st.session_state["active_profile"] = {
                        "profile_id": info.profile_id,
                        "username": info.username,
                        "display_name": info.display_name,
                        "local_db_path": info.local_db_path,
                        "storage_backend": info.storage_backend,
                        "last_sync_at": info.last_sync_at,
                    }
                    _reset_session_for_profile_switch()
                    st.rerun()
                else:
                    st.error(msg)


def render_sidebar(db: DatabaseManager) -> dict[str, Any]:
    """Renderuje panel sterowania z obsługą trwałych profili i listy portfeli Multi-Chain."""
    with st.sidebar:
        run_cycle_clicked = st.button(
            "Odśwież analizę rynku",
            type="primary",
            icon=":material/refresh:",
            width="stretch",
        )
        sb_c1, sb_c2 = st.columns(2)
        with sb_c1:
            if st.button("Agent AI", icon=":material/smart_toy:", width="stretch", help="Otwórz Czat z Agentem Doradczym AI z dowolnej zakładki"):
                open_ai_chat_dialog(db, st.session_state.get("last_cycle"))
        with sb_c2:
            if st.button("Słownik", icon=":material/menu_book:", width="stretch", help="Pełny słowniczek wskaźników i pojęć"):
                open_full_glossary_dialog()

        sb_g1, sb_g2 = st.columns(2)
        with sb_g1:
            if st.button("Instrukcja", icon=":material/help:", width="stretch", key="sb_open_user_guide", help="Praktyczny przewodnik korzystania z aplikacji krok po kroku"):
                open_user_guide_dialog()
        with sb_g2:
            if st.button("Praca mgr", icon=":material/school:", width="stretch", key="sb_open_thesis_guide", help="Przewodnik metodologiczny do pracy magisterskiej: teoria, badania ilościowe, UX/XAI/HITL i ograniczenia"):
                open_thesis_guide_dialog()

        st.markdown("---")
        st.markdown("##### Profil użytkownika")
        active_prof = st.session_state.get("active_profile")
        prof_mgr = get_profile_manager()
        if isinstance(active_prof, dict) and active_prof.get("profile_id"):
            p_disp = str(active_prof.get("display_name") or active_prof.get("username") or "Profil")
            p_sync = prof_mgr.get_sync_status(str(active_prof["profile_id"]))
            p_ts = str(p_sync.get("last_sync_at") or active_prof.get("last_sync_at") or "")
            p_ts_short = f" · {p_ts[11:16]} UTC" if len(p_ts) >= 16 else ""
            backend_lbl = "Cloud Storage" if prof_mgr.is_gcs else "Profil lokalny"
            st.caption(f"**@{p_disp}** · {backend_lbl}{p_ts_short}")
            pc1, pc2 = st.columns(2)
            with pc1:
                if st.button("Konto", icon=":material/manage_accounts:", width="stretch", key="sb_open_profile_account"):
                    open_profile_dialog(db)
            with pc2:
                if st.button("Wyloguj", icon=":material/logout:", width="stretch", key="sb_logout_profile"):
                    prof_mgr.sync_db_path(db.db_path)
                    st.session_state.pop("active_profile", None)
                    _reset_session_for_profile_switch()
                    st.rerun()
        else:
            if IS_CLOUD_RUN or bool(GCS_BUCKET_NAME):
                st.caption("Aktywny: **Tryb Gość** (sesja tymczasowa). Zaloguj się, aby zachować portfel i historię.")
                btn_lbl = "Zaloguj / Utwórz profil"
            else:
                st.caption("Aktywny: **Lokalna baza** (zapis trwały na dysku).")
                btn_lbl = "Przełącz / utwórz profil"
            if st.button(
                btn_lbl,
                icon=":material/account_circle:",
                width="stretch",
                key="sb_open_profile_login",
                help="Utwórz lub wczytaj własny profil (Login + Hasło), aby trwale zapisywać portfel, Paper Trading, decyzje HITL i raporty.",
            ):
                open_profile_dialog(db)

        st.markdown("---")
        st.markdown("##### Portfele")

        saved_mode_demo = bool(db.get_setting("use_demo_wallet", True))
        wallet_mode_choice = st.radio(
            "Źródło portfela",
            options=["Portfel demo", "Własne portfele"],
            index=0 if saved_mode_demo else 1,
            label_visibility="collapsed",
            key="sb_wallet_mode",
        )
        use_demo_wallet = wallet_mode_choice == "Portfel demo"
        if use_demo_wallet != saved_mode_demo:
            db.save_setting("use_demo_wallet", use_demo_wallet)

        wallet_entries = _load_saved_wallets(db)
        wallet_address = wallet_entries[0]["address"] if wallet_entries else DEFAULT_WALLET_ADDRESS
        network = "auto"

        if use_demo_wallet:
            custom_demo_saved = db.get_setting("custom_demo_holdings", None)
            has_custom_demo = isinstance(custom_demo_saved, list) and len(custom_demo_saved) > 0
            st.caption(
                f"Aktywny: **{'Własny · ' + str(len(custom_demo_saved)) + ' aktywów' if has_custom_demo else 'Domyślny · 5 aktywów'}**"
            )
            if st.button(
                "Stwórz / edytuj portfel demo",
                icon=":material/edit_note:",
                width="stretch",
                key="sb_open_demo_builder",
                help="Dodawaj po kolei aktywa, ich ilości oraz uśrednione ceny zakupu, aby testować analizę na własnym portfelu demo.",
            ):
                st.session_state.pop("demo_builder_draft", None)
                open_demo_portfolio_builder_dialog(db)
        else:
            active_n = sum(1 for w in wallet_entries if w.get("enabled", True))
            st.caption(
                f"Aktywne portfele: **{active_n}/{len(wallet_entries)}** · "
                "salda z wielu sieci (BTC, ETH/L2/BSC, SOL, TRX, LTC, XRP, ADA, DOGE) są automatycznie łączone."
            )

            # 1. Lista zapisanych portfeli z przełącznikiem aktywności i usuwaniem
            if wallet_entries:
                changed = False
                remove_idx: int | None = None
                for idx, entry in enumerate(wallet_entries):
                    addr = entry["address"]
                    chain = entry.get("chain", "auto")
                    badge = (
                        detect_wallet_chain(addr)["badge"]
                        if chain == "bitcoin_hd"
                        else CHAIN_SHORT_BADGES.get(chain, detect_wallet_chain(addr)["badge"])
                    )
                    short_a = shorten_address(addr, head=6, tail=4)
                    lbl_txt = f" ({entry['label']})" if entry.get("label") else ""

                    c_chk, c_del = st.columns([4.4, 1.0], vertical_alignment="center")
                    with c_chk:
                        new_en = st.checkbox(
                            f"**{badge}** · `{short_a}`{lbl_txt}",
                            value=bool(entry.get("enabled", True)),
                            key=f"wl_en_{idx}_{_wallet_key(addr)[:12]}",
                            help=f"Pełny adres: {addr}\nSieć: {SUPPORTED_CHAIN_LABELS.get(chain, chain)}",
                        )
                        if new_en != bool(entry.get("enabled", True)):
                            entry["enabled"] = new_en
                            changed = True
                    with c_del:
                        if st.button(
                            "",
                            icon=":material/delete:",
                            key=f"wl_del_{idx}_{_wallet_key(addr)[:12]}",
                            help=f"Usuń {short_a} z listy portfeli",
                        ):
                            remove_idx = idx

                if remove_idx is not None:
                    wallet_entries.pop(remove_idx)
                    db.save_setting("wallet_entries", wallet_entries)
                    st.rerun()
                elif changed:
                    db.save_setting("wallet_entries", wallet_entries)

            # 2. Szybkie dodawanie jednego lub całej listy adresów (z automatycznym rozpoznawaniem sieci!)
            if st.session_state.pop("sb_clear_wallet_form", False):
                st.session_state["sb_new_wallets_input"] = ""
                st.session_state["sb_new_wallet_label"] = ""

            with st.expander(
                "Dodaj adres portfela",
                expanded=(len(wallet_entries) == 0),
                icon=":material/add:",
            ):
                raw_input = st.text_area(
                    "Wklej 1 adres lub listę (po jednym w linii)",
                    placeholder="0x... (ETH / Arbitrum / Polygon / Base / BSC)\nzpub... / ypub... / xpub... (cały portfel BTC HD)\nbc1q... (pojedynczy BTC), SOL, TRX, LTC, XRP, ADA...",
                    height=96,
                    key="sb_new_wallets_input",
                    help="Wyłącznie publiczne adresy read-only. Dla Bitcoin (portfele HD jak Ledger/Trezor/Exodus/Trust) wklej klucz zpub/ypub/xpub, aby automatycznie zsumować wszystkie adresy odbiorcze i resztowe. NIGDY nie wklejaj xprv/yprv/zprv ani frazy seed.",
                )
                parsed_addrs = parse_wallet_input_lines(raw_input)

                # Podgląd wykrytych sieci na żywo
                if parsed_addrs:
                    preview_lines: list[str] = []
                    for a in parsed_addrs[:6]:
                        det = detect_wallet_chain(a)
                        if det["valid"]:
                            preview_lines.append(f"• `{shorten_address(a)}` → **{det['badge']}** ({det['label']})")
                        elif det["badge"] == "STOP":
                            preview_lines.append(f"• :red[**STOP:** {det['reason']}]")
                        else:
                            preview_lines.append(f"• `{shorten_address(a)}` → :red[nierozpoznany format]")
                    if len(parsed_addrs) > 6:
                        preview_lines.append(f"• … oraz {len(parsed_addrs) - 6} kolejnych")
                    st.caption("**Wykryte sieci:**\n" + "\n".join(preview_lines))

                opt_label = st.text_input(
                    "Etykieta (opcjonalnie)",
                    placeholder="np. MetaMask, Ledger, Phantom...",
                    key="sb_new_wallet_label",
                ).strip()

                chain_override = st.selectbox(
                    "Tryb sieci",
                    options=["auto", "ethereum", "arbitrum", "polygon", "base", "optimism", "bsc"],
                    index=0,
                    format_func=lambda k: SUPPORTED_CHAIN_LABELS.get(k, k),
                    key="sb_chain_override",
                    help="Zostaw „Auto — wykryj sieć”, aby system sam rozpoznał BTC/SOL/TRX/LTC/XRP/ADA/DOGE oraz przeskanował wszystkie sieci EVM dla adresów 0x...",
                )

                if st.button("Dodaj do listy portfeli", icon=":material/add:", width="stretch", key="sb_add_wallets_btn"):
                    if not parsed_addrs:
                        st.warning("Wklej co najmniej jeden publiczny adres portfela.")
                    else:
                        existing_keys = {_wallet_key(w["address"]) for w in wallet_entries}
                        added_cnt = 0
                        skipped_dup = 0
                        invalid_list: list[str] = []

                        for a in parsed_addrs:
                            det = detect_wallet_chain(a)
                            if not det["valid"]:
                                invalid_list.append(shorten_address(a))
                                continue
                            norm_a = det["normalized"]
                            k = _wallet_key(norm_a)
                            if k in existing_keys:
                                skipped_dup += 1
                                continue
                            # Nadpisanie konkretnej sieci EVM działa tylko dla adresów 0x...
                            chosen_chain = (
                                chain_override
                                if (chain_override in WEB3_NETWORKS and det["chain"] == "evm_auto")
                                else det["chain"]
                            )
                            wallet_entries.append(
                                {
                                    "address": norm_a,
                                    "label": opt_label if len(parsed_addrs) == 1 else (f"{opt_label} {added_cnt + 1}" if opt_label else ""),
                                    "chain": chosen_chain,
                                    "enabled": True,
                                }
                            )
                            existing_keys.add(k)
                            added_cnt += 1

                        if added_cnt > 0:
                            db.save_setting("wallet_entries", wallet_entries)
                            db.save_setting("wallet_address", wallet_entries[0]["address"])
                            st.session_state["sb_clear_wallet_form"] = True
                            st.success(f"Dodano **{added_cnt}** portfel(e). Kliknij „Skanuj wybrane portfele”, aby wczytać salda.")
                        if skipped_dup:
                            st.info(f"Pominięto {skipped_dup} duplikat(y) — już na liście.")
                        if invalid_list:
                            st.error(f"Nierozpoznany format adresu: {', '.join(invalid_list)}")
                        if added_cnt > 0:
                            st.rerun()

            if wallet_entries and st.button(
                "Skanuj wybrane portfele",
                icon=":material/account_balance_wallet:",
                width="stretch",
                key="sb_scan_wallets_now",
                help="Odczytuje aktualne salda ze wszystkich zaznaczonych portfeli i odświeża analizę.",
            ):
                run_cycle_clicked = True

            # 3. Raport odczytu sieci z ostatniego cyklu
            cycle_now = st.session_state.get("last_cycle")
            reports = getattr(cycle_now, "wallet_scan_reports", []) if cycle_now else []
            if reports:
                with st.expander(f"Status odczytu sieci ({len(reports)})", expanded=False, icon=":material/hub:"):
                    for rep in reports:
                        nets_lbl = ", ".join(rep.get("detected_networks") or []) or rep.get("badge", "?")
                        lbl_prefix = f"{rep['label']} · " if rep.get("label") else ""
                        st.caption(
                            f"**{lbl_prefix}`{rep['short_address']}`** [{nets_lbl}]  \n"
                            f"{rep.get('status', 'OK')}"
                        )

        with st.expander("Ustawienia zaawansowane", expanded=False, icon=":material/tune:"):
            nlp_options = ["auto", "finbert_gemini", "finbert", "gemini", "lexicon"]
            saved_nlp_mode = str(db.get_setting("nlp_mode", "auto") or "auto")
            if saved_nlp_mode not in nlp_options:
                saved_nlp_mode = "auto"
            nlp_mode = st.selectbox(
                "Silnik analizy wiadomości",
                options=nlp_options,
                index=nlp_options.index(saved_nlp_mode),
                format_func=lambda x: {
                    "auto": "Automatyczny",
                    "finbert_gemini": "FinBERT + Gemini",
                    "finbert": "FinBERT",
                    "gemini": "Google Gemini",
                    "lexicon": "Leksykon",
                }[x],
                help=(
                    "FinBERT + Gemini łączy lokalny model finansowy ProsusAI/finbert (55%) "
                    "z kontekstową oceną Google Gemini Flash (45%). "
                    "W razie braku klucza lub sieci automatycznie przełącza się na dostępny silnik."
                ),
            )
            if nlp_mode != saved_nlp_mode:
                db.save_setting("nlp_mode", nlp_mode)
            has_gemini_key = bool(get_gemini_api_key())
            if nlp_mode in {"finbert_gemini", "gemini"} and not has_gemini_key:
                st.caption("Usługa Gemini AI jest chwilowo niedostępna — system użyje lokalnego silnika.")
            saved_use_llm = db.get_setting("use_llm_rationale", has_gemini_key)
            default_llm = bool(saved_use_llm) if has_gemini_key else False
            use_llm_rationale = st.checkbox(
                "Uzasadnienia i podsumowanie Gemini AI",
                value=default_llm,
                disabled=not has_gemini_key,
                help=(
                    "Generuje spersonalizowane opisy rekomendacji oraz podsumowanie portfela przez Gemini AI."
                    if has_gemini_key
                    else "Funkcja wymaga aktywnego klucza AI po stronie serwera."
                ),
            )
            if has_gemini_key and use_llm_rationale != bool(saved_use_llm):
                db.save_setting("use_llm_rationale", use_llm_rationale)
            offline_mode = st.checkbox(
                "Wymuś tryb offline",
                value=False,
            )
            historical_days = st.slider(
                "Zakres historii cen · dni",
                min_value=45,
                max_value=365,
                value=min(365, max(HISTORICAL_DAYS_DEFAULT, 180)),
                step=15,
                help="Do 365 dni dziennych świec OHLC z giełdy Binance (z automatycznym zapasem z CoinGecko).",
            )
            saved_show_tickers = bool(db.get_setting("show_top_tickers", True))
            show_top_tickers = st.checkbox(
                "Pokaż górne paski przewijane",
                value=saved_show_tickers,
                help="Wyświetla paski Okazje Rynkowe, Śledzone · Ruchy oraz Top Newsy na górze strony. Odznacz, aby uzyskać jeszcze spokojniejszy widok.",
            )
            if show_top_tickers != saved_show_tickers:
                db.save_setting("show_top_tickers", show_top_tickers)

        cycle = st.session_state.get("last_cycle")
        if cycle is not None:
            if nlp_mode != getattr(cycle, "nlp_mode", "auto"):
                st.info("Zmieniono silnik NLP — kliknij **Odśwież analizę rynku**, aby przeliczyć sentyment nowym modelem.")
            if use_llm_rationale != getattr(cycle, "use_llm_rationale", False):
                st.info("Zmieniono tryb Gemini — kliknij **Odśwież analizę rynku**, aby wygenerować nowe opisy.")
            if getattr(cycle, "rationale_warning", ""):
                st.warning(f"Gemini: {cycle.rationale_warning[:140]}")

            st.markdown("---")
            gem_line = ""
            if get_gemini_api_key():
                g_stats = get_gemini_usage_stats()
                gem_line = (
                    f"  \n**Limit AI dziś:** `{g_stats['requests_today']}/{g_stats['daily_limit']}` "
                    f"(cache: `{g_stats['cache_hits_today']}`)"
                )
            st.caption(
                f"**Aktualizacja:** {cycle.completed_at[11:16]} UTC  \n"
                f"**Portfel:** `{cycle.wallet_status[:80]}`  \n"
                f"**Silnik NLP:** `{cycle.nlp_engine}`  \n"
                f"**Uzasadnienia:** `{getattr(cycle, 'rationale_engine', 'Szablon lokalny')}`  \n"
                f"**Dane cenowe:** `{cycle.market_source}`{gem_line}"
            )

    return {
        "wallet_address": wallet_address or DEFAULT_WALLET_ADDRESS,
        "wallet_entries": wallet_entries,
        "use_demo_wallet": use_demo_wallet,
        "network": network,
        "nlp_mode": nlp_mode,
        "use_llm_rationale": use_llm_rationale,
        "offline_mode": offline_mode,
        "historical_days": historical_days,
        "show_top_tickers": show_top_tickers,
        "run_cycle_clicked": run_cycle_clicked,
    }
