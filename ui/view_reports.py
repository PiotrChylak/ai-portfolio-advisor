"""
Widok: Raporty Zbiorcze (08:00/20:00), Konfiguracja odbiorcy E-mail oraz Dziennik decyzji HITL.
(Strojenie reguł Matrycy Decyzyjnej znajduje się w osobnym module `view_decision_rules.py`.)
"""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from agents.brain import AnalysisCycleResult
from config import ALERT_RECIPIENT_EMAIL, IS_CLOUD_RUN, REPORT_TIMES, get_smtp_server_config
from database.db_manager import DatabaseManager
from modules.notifier import EmailSMTPChannel, NotificationManager
from ui.crypto_icons import get_crypto_icon_data_uri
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
        smtp_ch = EmailSMTPChannel.from_db_or_env(db, recipient_override=current_recipient)
        smtp_transport_ready = bool(smtp_ch.host and smtp_ch.user and smtp_ch.password)

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            if IS_CLOUD_RUN:
                render_kpi_card(
                    "Tryb raportowania",
                    "Na żądanie",
                    "Generuj i wysyłaj raport w dowolnym momencie poniżej",
                )
            else:
                render_kpi_card(
                    "Harmonogram raportów",
                    " / ".join(REPORT_TIMES),
                    "Automatycznie przez worker.py lub na żądanie poniżej",
                )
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

        # Czysty formularz — użytkownik wpisuje WYŁĄCZNIE swój adres e-mail odbiorcy
        with st.container(border=True):
            st.markdown("##### Wysyłka raportu Executive Digest na Twój e-mail")

            em_col, btn_col = st.columns([3.2, 1.2])
            with em_col:
                recipient_input = st.text_input(
                    "Adres e-mail odbiorcy",
                    value=current_recipient,
                    placeholder="Wpisz swój e-mail, np. jan.kowalski@gmail.com",
                    label_visibility="collapsed",
                ).strip()
            with btn_col:
                if st.button("Zapisz e-mail", icon=":material/save:", width="stretch"):
                    updated = dict(saved_email_cfg)
                    updated["recipient"] = recipient_input
                    db.save_setting("email_config", updated)
                    st.success(f"Zapisano adres odbiorcy: {recipient_input}" if recipient_input else "Wyczyszczono adres odbiorcy.")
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

        if (gen_local or gen_send) and cycle is not None:
            # Prosta ochrona anty-spamowa (20 s przerwy między kolejnymi wysyłkami e-mail w jednej sesji)
            cooldown_sec = 20
            last_sent = float(st.session_state.get("last_email_sent_ts", 0.0) or 0.0)
            elapsed = time.time() - last_sent
            if gen_send and smtp_transport_ready and last_sent > 0 and elapsed < cooldown_sec:
                wait_left = int(cooldown_sec - elapsed) + 1
                st.warning(f"Ochrona przed wielokrotnym wysłaniem: odczekaj jeszcze **{wait_left} s** przed wysłaniem kolejnego e-maila.")
                gen_send = False
            else:
                if recipient_input and recipient_input != current_recipient:
                    updated = dict(saved_email_cfg)
                    updated["recipient"] = recipient_input
                    db.save_setting("email_config", updated)

                notifier = NotificationManager(db=db, recipient_override=recipient_input)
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
                        send_external=gen_send,
                        ai_summary=getattr(cycle, "portfolio_ai_summary", ""),
                        opportunities=market_opps,
                        holdings=cycle.holdings,
                        technical_signals=cycle.technical_signals,
                        position_risk_rules=db.get_setting("position_risk_rules", None),
                    )
                if info["delivery_status"] == "SENT":
                    st.session_state["last_email_sent_ts"] = time.time()
                    st.success(f"Wysłano raport #{info['report_id']} na adres **{recipient_input}**!")
                elif gen_send:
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
