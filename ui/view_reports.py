"""
Widok: Raporty Zbiorcze (08:00/20:00), Konfiguracja odbiorcy E-mail oraz Dziennik decyzji HITL.
(Strojenie reguł Matrycy Decyzyjnej znajduje się w osobnym module `view_decision_rules.py`.)
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from agents.brain import AnalysisCycleResult
from config import ALERT_RECIPIENT_EMAIL, REPORT_TIMES, get_smtp_server_config
from database.db_manager import DatabaseManager
from modules.notifier import EmailSMTPChannel, NotificationManager
from ui.crypto_icons import get_crypto_icon_data_uri
from ui.sidebar import open_profile_dialog
from ui.styles import HITL_LABELS, render_kpi_card, style_signals_dataframe
from ui.view_opportunities import get_market_opportunities_cached


def _wrap_report_html_for_preview(raw_html: str) -> str:
    """
    Gwarantuje czytelny, nierozjechany podgląd zarówno dla nowych, jak i starszych raportów HTML z bazy
    (białe tło karty, kontrastowy ciemny tekst, równe szerokości kolumn tabeli).
    """
    if "<!DOCTYPE html>" in (raw_html or ""):
        return raw_html
    return f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<style>
  body {{ margin:0; padding:14px; background:#F8F8F5; font-family:Inter,Segoe UI,Arial,sans-serif; color:#0A0A0A; }}
  .legacy-card {{ max-width:900px; margin:0 auto; background:#FFFFFF; border:1px solid #111111; border-radius:0; padding:18px 22px; color:#0A0A0A; }}
  table {{ width:100% !important; border-collapse:collapse; table-layout:fixed; }}
  th, td {{ word-wrap:break-word; vertical-align:top; color:#0A0A0A; }}
</style>
</head>
<body><div class="legacy-card">{raw_html}</div></body>
</html>"""


def render_reports_and_settings_tab(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None,
    offline_mode: bool = False,
) -> None:
    sub_rep, sub_audit = st.tabs([
        ":material/mail: Raporty i e-mail",
        ":material/history: Dziennik decyzji",
    ])

    # ------------------------------------------------------------------
    # Podzakładka 1: Raporty zbiorcze i wysyłka na wpisany e-mail odbiorcy
    # (konfiguracja serwera SMTP przeniesiona bezpiecznie do panelu bocznego / Secrets)
    # ------------------------------------------------------------------
    with sub_rep:
        saved_email_cfg = db.get_setting("email_config", {})
        if not isinstance(saved_email_cfg, dict):
            saved_email_cfg = {}

        srv_smtp = get_smtp_server_config()
        current_recipient = str(
            saved_email_cfg.get("recipient")
            or srv_smtp.get("default_recipient")
            or ALERT_RECIPIENT_EMAIL
            or ""
        )
        schedule_options = ["off", "morning", "evening", "both"]
        schedule_labels = {
            "off": "Wyłączone (tylko wysyłka ręczna)",
            "morning": "Rano · 08:00 (czas polski)",
            "evening": "Wieczorem · 20:00 (czas polski)",
            "both": "Rano i wieczorem · 08:00 i 20:00",
        }
        saved_schedule = str(saved_email_cfg.get("auto_report_schedule") or "off").strip().lower()
        if saved_schedule not in schedule_options:
            saved_schedule = "off"

        active_prof = st.session_state.get("active_profile")
        is_logged_in = isinstance(active_prof, dict) and bool(active_prof.get("profile_id"))

        smtp_ch = EmailSMTPChannel.from_db_or_env(db, recipient_override=current_recipient if is_logged_in else "")
        smtp_transport_ready = bool(smtp_ch.host and smtp_ch.user and smtp_ch.password)

        recipient_input = ""
        gen_send = False

        if not is_logged_in:
            # Tryb niezalogowany (Gość): brak formularza e-mail i brak możliwości wysyłki SMTP (ochrona przed spamem)
            g1, g2 = st.columns(2, gap="medium")
            with g1:
                render_kpi_card(
                    "Tryb raportowania",
                    "Podgląd lokalny",
                    "Generuj, przeglądaj i pobieraj raporty HTML / TXT poniżej",
                    tone="neutral",
                )
            with g2:
                render_kpi_card(
                    "Wysyłka na e-mail",
                    "Wymaga profilu",
                    "Wysyłka ręczna i cykliczna (08:00 / 20:00) po zalogowaniu",
                    tone="warn",
                )

            st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

            with st.container(border=True):
                info_col, login_col = st.columns([3.4, 1.4], vertical_alignment="center")
                with info_col:
                    st.markdown(
                        "**Wysyłka raportów na e-mail wymaga zalogowania.**  \n"
                        "Zaloguj się lub utwórz własny profil, aby wpisać adres odbiorcy oraz włączyć jednorazową "
                        "lub automatyczną wysyłkę raportów (08:00 / 20:00)."
                    )
                with login_col:
                    if st.button(
                        "Zaloguj / Utwórz profil",
                        icon=":material/login:",
                        type="primary",
                        width="stretch",
                        key="rep_guest_login_btn",
                    ):
                        open_profile_dialog(db)

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            gen_local = st.button(
                "Wygeneruj podgląd raportu",
                icon=":material/mail:",
                type="primary",
                width="stretch",
                disabled=cycle is None,
            )
        else:
            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                if current_recipient and saved_schedule != "off":
                    sched_val = {"morning": "08:00", "evening": "20:00", "both": "08:00 / 20:00"}[saved_schedule]
                    sched_sub = "Automatyczna wysyłka aktywna (czas polski)"
                    sched_tone = "good"
                else:
                    sched_val = "Na żądanie"
                    sched_sub = "Włącz automatyczną wysyłkę 08:00 / 20:00 poniżej"
                    sched_tone = "neutral"
                render_kpi_card("Harmonogram raportów", sched_val, sched_sub, tone=sched_tone)
            with c2:
                render_kpi_card(
                    "Odbiorca e-mail",
                    current_recipient if current_recipient else "Nie wpisano",
                    "Wpisz swój adres poniżej, aby otrzymać raport",
                    tone="good" if current_recipient else "warn",
                )
            with c3:
                if smtp_ch.server_managed or smtp_transport_ready:
                    smtp_val = "Gotowa"
                    smtp_sub = "Wysyłka e-mail aktywna po stronie serwera"
                    smtp_tone = "good"
                else:
                    smtp_val = "Archiwum lokalne"
                    smtp_sub = "Podgląd oraz pobieranie HTML i TXT aktywne"
                    smtp_tone = "neutral"
                render_kpi_card("Wysyłka e-mail", smtp_val, smtp_sub, tone=smtp_tone)

            st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

            # Formularz wyłącznie dla zalogowanych profili — adres e-mail odbiorcy + harmonogram (08:00 / 20:00)
            with st.container(border=True):
                st.markdown("##### Wysyłka raportu Executive Digest na Twój e-mail")

                em_col, sch_col, btn_col = st.columns([2.3, 2.1, 1.2], vertical_alignment="bottom")
                with em_col:
                    recipient_input = st.text_input(
                        "Adres e-mail odbiorcy",
                        value=current_recipient,
                        placeholder="np. jan.kowalski@gmail.com",
                    ).strip()
                with sch_col:
                    selected_schedule = st.selectbox(
                        "Automatyczna wysyłka cykliczna",
                        options=schedule_options,
                        index=schedule_options.index(saved_schedule),
                        format_func=lambda k: schedule_labels[k],
                        help=(
                            "Raport przelicza Twój portfel, reguły decyzji oraz świeże dane rynkowe "
                            "(08:00 po zamknięciu świecy dobowej UTC i sesji azjatyckiej; 20:00 w trakcie sesji USA)."
                        ),
                    )
                with btn_col:
                    if st.button("Zapisz ustawienia", icon=":material/save:", width="stretch"):
                        if selected_schedule != "off" and ("@" not in recipient_input or "." not in recipient_input.split("@")[-1]):
                            st.warning("Aby włączyć automatyczną wysyłkę raportów, wpisz poprawny adres e-mail odbiorcy.")
                        else:
                            updated = dict(saved_email_cfg)
                            updated["recipient"] = recipient_input
                            updated["auto_report_schedule"] = selected_schedule
                            db.save_setting("email_config", updated)
                            if recipient_input and updated["auto_report_schedule"] != "off":
                                st.success(
                                    f"Zapisano odbiorcę **{recipient_input}** · harmonogram: **{schedule_labels[updated['auto_report_schedule']]}**."
                                )
                            elif recipient_input:
                                st.success(f"Zapisano adres odbiorcy: **{recipient_input}** (wysyłka ręczna na żądanie).")
                            else:
                                st.success("Zapisano ustawienia (wyczyszczono adres odbiorcy i wyłączono harmonogram).")
                            st.rerun()

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

            b1, b2 = st.columns(2)
            with b1:
                gen_local = st.button("Wygeneruj podgląd raportu", icon=":material/mail:", width="stretch", disabled=cycle is None)
            with b2:
                gen_send = st.button(
                    f"Wygeneruj i wyślij na {recipient_input or 'wpisany e-mail'}",
                    icon=":material/send:",
                    type="primary",
                    width="stretch",
                    disabled=cycle is None,
                )

        if (gen_local or (gen_send and is_logged_in)) and cycle is not None:
            effective_send = bool(gen_send and is_logged_in)
            # Prosta ochrona anty-spamowa (20 s przerwy między kolejnymi wysyłkami e-mail w jednej sesji)
            cooldown_sec = 20
            last_sent = float(st.session_state.get("last_email_sent_ts", 0.0) or 0.0)
            elapsed = time.time() - last_sent
            if effective_send and smtp_transport_ready and last_sent > 0 and elapsed < cooldown_sec:
                wait_left = int(cooldown_sec - elapsed) + 1
                st.warning(f"Ochrona przed wielokrotnym wysłaniem: odczekaj jeszcze **{wait_left} s** przed wysłaniem kolejnego e-maila.")
                effective_send = False
            else:
                if is_logged_in and recipient_input and recipient_input != current_recipient:
                    updated = dict(saved_email_cfg)
                    updated["recipient"] = recipient_input
                    db.save_setting("email_config", updated)

                notifier = NotificationManager(db=db, recipient_override=recipient_input if is_logged_in else "")
                with st.spinner("Przygotowywanie raportu (w tym Top 5 okazji rynkowych)..."):
                    try:
                        market_opps, _ = get_market_opportunities_cached(db, cycle, offline_mode=offline_mode)
                    except Exception:
                        market_opps = None
                    info = notifier.generate_and_dispatch_report(
                        portfolio_risk=cycle.portfolio_risk,
                        macro=cycle.macro_snapshot,
                        recommendations=cycle.recommendations,
                        alerts=cycle.new_alerts,
                        report_type="MANUAL",
                        send_external=effective_send,
                        ai_summary=getattr(cycle, "portfolio_ai_summary", ""),
                        opportunities=market_opps,
                        holdings=cycle.holdings,
                        technical_signals=cycle.technical_signals,
                        position_risk_rules=db.get_setting("position_risk_rules", None),
                    )
                if info["delivery_status"] == "SENT":
                    st.session_state["last_email_sent_ts"] = time.time()
                    st.success(f"Wysłano raport #{info['report_id']} na adres **{recipient_input}**!")
                elif effective_send:
                    st.warning(f"Zapisano raport #{info['report_id']} w archiwum. " + " ".join(info["channel_messages"]))
                else:
                    st.success(f"Zapisano raport #{info['report_id']} w archiwum lokalnym.")

        reports = db.get_reports(limit=8)
        if reports:
            st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Ostatnie raporty</div>', unsafe_allow_html=True)
            for rep in reports:
                is_sent = str(rep.get("delivery_status", "")).startswith("SENT")
                st_badge = ":green-badge[Wysłany]" if is_sent else ":gray-badge[Archiwum]"
                with st.expander(f"**#{rep['id']}**  ·  {rep['subject']}  ·  {st_badge}", expanded=False, icon=":material/mail:"):
                    st.caption(f"Status dostarczenia: `{rep['delivery_status']}`")
                    st.components.v1.html(_wrap_report_html_for_preview(rep["html_body"]), height=660, scrolling=True)
                    d1, d2 = st.columns(2)
                    with d1:
                        st.download_button(
                            "Pobierz raport · HTML",
                            icon=":material/download:",
                            data=_wrap_report_html_for_preview(rep["html_body"]).encode("utf-8"),
                            file_name=f"raport_ai_{rep['id']}.html",
                            mime="text/html",
                            key=f"dl_html_{rep['id']}",
                            width="stretch",
                        )
                    with d2:
                        st.download_button(
                            "Pobierz raport · TXT",
                            icon=":material/download:",
                            data=rep["text_body"].encode("utf-8"),
                            file_name=f"raport_ai_{rep['id']}.txt",
                            mime="text/plain",
                            key=f"dl_txt_{rep['id']}",
                            width="stretch",
                        )
        else:
            st.info("Kliknij przycisk powyżej, aby wygenerować pierwszy raport zbiorczy.")

    # ------------------------------------------------------------------
    # Podzakładka 2: Audyt decyzji HITL i historia alertów
    # ------------------------------------------------------------------
    with sub_audit:
        history = db.get_recommendation_history(limit=60)
        if history:
            accepted = sum(1 for r in history if r.hitl_status == "ACCEPTED")
            rejected = sum(1 for r in history if r.hitl_status == "REJECTED")
            pending = sum(1 for r in history if r.hitl_status == "PENDING")
            decided = accepted + rejected
            agree_pct = (accepted / decided * 100.0) if decided > 0 else 0.0

            a1, a2, a3, a4 = st.columns(4, gap="medium")
            with a1:
                render_kpi_card("Zatwierdzone", str(accepted), "Decyzje zaakceptowane przez inwestora", tone="good")
            with a2:
                render_kpi_card("Odrzucone", str(rejected), "Decyzje odrzucone przez inwestora")
            with a3:
                render_kpi_card("Oczekujące", str(pending), "Wymagają weryfikacji HITL", tone="warn" if pending else "neutral")
            with a4:
                render_kpi_card(
                    "Zgodność HITL",
                    f"{agree_pct:.0f}%" if decided else "—",
                    f"Akceptacja: {accepted}/{decided} rozstrzygniętych" if decided else "Brak rozstrzygniętych decyzji",
                    tone="good" if agree_pct >= 60 else ("warn" if decided else "neutral"),
                    help_text="Odsetek rekomendacji Agenta zaakceptowanych przez inwestora (ciągłość decyzji jest zachowywana przy odświeżeniu, jeśli sygnał się nie zmienił).",
                )

            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            hist_df = pd.DataFrame([
                {
                    "Ikona": get_crypto_icon_data_uri(r.symbol),
                    "Data UTC": r.created_at[:16].replace("T", " "),
                    "Aktywo": r.symbol,
                    "Sygnał": f"{r.action} [BLOKADA]" if r.protective_override else r.action,
                    "Łączny": f"{r.combined_score:+.2f}",
                    "Decyzja HITL": HITL_LABELS.get(r.hitl_status, r.hitl_status),
                    "Notatka": r.hitl_note,
                }
                for r in history[:30]
            ])
            st.dataframe(
                style_signals_dataframe(
                    hist_df,
                    signal_cols=["Sygnał", "Decyzja HITL"],
                    bold_cols=["Aktywo"],
                    score_cols=["Łączny"],
                ),
                width="stretch",
                hide_index=True,
                column_config={"Ikona": st.column_config.ImageColumn("", width="small")},
            )

        with st.expander("Pełna historia alertów asynchronicznych", expanded=False, icon=":material/notifications:"):
            alerts = db.get_alerts(unread_only=False, limit=30)
            if alerts:
                alerts_df = pd.DataFrame([
                    {
                        "Data UTC": a.created_at[:16].replace("T", " "),
                        "Poziom": a.severity,
                        "Tytuł": a.title,
                        "Status": "Przeczytany" if a.is_read else "Aktywny",
                    }
                    for a in alerts
                ])
                st.dataframe(
                    style_signals_dataframe(alerts_df, signal_cols=["Poziom"], bold_cols=["Tytuł"]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.caption("Brak historii alertów.")
