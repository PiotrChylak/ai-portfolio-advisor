"""
Widok 5: Raporty Zbiorcze (08:00/20:00), Konfiguracja E-mail z poziomu aplikacji,
Strojenie Matrycy Decyzyjnej oraz Audyt decyzji HITL.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agents.brain import AnalysisCycleResult
from config import ALERT_RECIPIENT_EMAIL, REPORT_TIMES, SMTP_HOST, SMTP_PORT, SMTP_USER
from core.models import DecisionConfig
from database.db_manager import DatabaseManager
from modules.notifier import EmailSMTPChannel, NotificationManager
from ui.crypto_icons import get_crypto_icon_data_uri
from ui.styles import HITL_LABELS, render_help_popover, render_kpi_card, style_signals_dataframe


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


def render_reports_and_settings_tab(db: DatabaseManager, cycle: AnalysisCycleResult | None) -> None:
    sub_rep, sub_cfg, sub_audit = st.tabs([
        ":material/mail: Raporty i E-mail",
        ":material/sliders: Reguły Matrycy Decyzyjnej",
        ":material/history: Audyt decyzji HITL",
    ])

    # ------------------------------------------------------------------
    # Podzakładka 1: Raporty zbiorcze i wysyłka na e-mail wpisywany w aplikacji
    # ------------------------------------------------------------------
    with sub_rep:
        saved_email_cfg = db.get_setting("email_config", {})
        if not isinstance(saved_email_cfg, dict):
            saved_email_cfg = {}

        current_recipient = str(saved_email_cfg.get("recipient") or ALERT_RECIPIENT_EMAIL or "")
        smtp_ch = EmailSMTPChannel.from_db_or_env(db)

        c1, c2, c3 = st.columns(3, gap="medium")
        with c1:
            render_kpi_card("Harmonogram (worker.py)", " / ".join(REPORT_TIMES), "Dwa raporty zbiorcze dziennie")
        with c2:
            render_kpi_card(
                "Odbiorca e-mail",
                current_recipient if current_recipient else "Nie wpisano",
                "Wpisz adres poniżej, aby wysyłać raporty",
                tone="good" if current_recipient else "warn",
            )
        with c3:
            render_kpi_card(
                "Wysyłka SMTP",
                "Gotowa " if smtp_ch.is_configured() else "Wymaga danych SMTP",
                f"Serwer: {smtp_ch.host}" if smtp_ch.host else "Uzupełnij serwer i hasło aplikacji poniżej",
                tone="good" if smtp_ch.is_configured() else "neutral",
            )

        st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)

        # Formularz adresu e-mail bezpośrednio w aplikacji
        with st.container(border=True):
            st.markdown("##### Wysyłka raportów i alertów na Twój e-mail")
            em_col, btn_col = st.columns([3.2, 1.2])
            with em_col:
                recipient_input = st.text_input(
                    "Adres e-mail odbiorcy",
                    value=current_recipient,
                    placeholder="np. twoj.email@gmail.com",
                    label_visibility="collapsed",
                ).strip()
            with btn_col:
                if st.button("Zapisz e-mail", icon=":material/save:", width="stretch"):
                    updated = dict(saved_email_cfg)
                    updated["recipient"] = recipient_input
                    db.save_setting("email_config", updated)
                    st.success(f"Zapisano adres odbiorcy: {recipient_input}" if recipient_input else "Wyczyszczono adres odbiorcy.")
                    st.rerun()

            with st.expander("Ustawienia serwera wysyłkowego SMTP (Gmail / Outlook / własny)", expanded=not smtp_ch.is_configured(), icon=":material/tune:"):
                st.caption(
                    "Dla Gmaila wpisz host `smtp.gmail.com`, port `587`, swój adres Gmail oraz **16-znakowe Hasło Aplikacji Google** "
                    "(Konto Google → Bezpieczeństwo → Weryfikacja dwuetapowa → Hasła do aplikacji). Dane możesz też wpisać w pliku `.env`."
                )
                with st.form("smtp_settings_form"):
                    s1, s2 = st.columns([2.2, 1.0])
                    s_host = s1.text_input("Serwer SMTP", value=str(saved_email_cfg.get("smtp_host") or SMTP_HOST or "smtp.gmail.com"))
                    s_port = s2.number_input("Port (STARTTLS)", min_value=1, max_value=65535, value=int(saved_email_cfg.get("smtp_port") or SMTP_PORT or 587))
                    s3, s4 = st.columns(2)
                    s_user = s3.text_input("Login / adres nadawcy SMTP", value=str(saved_email_cfg.get("smtp_user") or SMTP_USER or recipient_input))
                    s_pass = s4.text_input("Hasło aplikacji SMTP", value=str(saved_email_cfg.get("smtp_password") or ""), type="password")
                    if st.form_submit_button("Zapisz konfigurację SMTP", icon=":material/save:", width="stretch"):
                        updated = dict(saved_email_cfg)
                        updated.update({
                            "recipient": recipient_input or current_recipient,
                            "smtp_host": s_host.strip(),
                            "smtp_port": int(s_port),
                            "smtp_user": s_user.strip(),
                            "smtp_from": s_user.strip(),
                            "smtp_password": s_pass.strip(),
                        })
                        db.save_setting("email_config", updated)
                        st.success("Zapisano konfigurację SMTP.")
                        st.rerun()

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

        b1, b2 = st.columns(2)
        with b1:
            gen_local = st.button("Wygeneruj podgląd raportu (archiwum)", icon=":material/mail:", width="stretch", disabled=cycle is None)
        with b2:
            gen_send = st.button(
                f"Wygeneruj i wyślij na {recipient_input or 'wpisany e-mail'}",
                icon=":material/send:",
                type="primary",
                width="stretch",
                disabled=cycle is None,
            )

        if (gen_local or gen_send) and cycle is not None:
            if recipient_input and recipient_input != current_recipient:
                updated = dict(saved_email_cfg)
                updated["recipient"] = recipient_input
                db.save_setting("email_config", updated)

            notifier = NotificationManager(db=db, recipient_override=recipient_input)
            info = notifier.generate_and_dispatch_report(
                portfolio_risk=cycle.portfolio_risk,
                macro=cycle.macro_snapshot,
                recommendations=cycle.recommendations,
                alerts=cycle.new_alerts,
                report_type="MANUAL",
                send_external=gen_send,
                ai_summary=getattr(cycle, "portfolio_ai_summary", ""),
            )
            if info["delivery_status"] == "SENT":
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
                    st.components.v1.html(_wrap_report_html_for_preview(rep["html_body"]), height=560, scrolling=True)
                    d1, d2 = st.columns(2)
                    with d1:
                        st.download_button(
                            "Pobierz raport (HTML)",
                            icon=":material/download:",
                            data=_wrap_report_html_for_preview(rep["html_body"]).encode("utf-8"),
                            file_name=f"raport_ai_{rep['id']}.html",
                            mime="text/html",
                            key=f"dl_html_{rep['id']}",
                            width="stretch",
                        )
                    with d2:
                        st.download_button(
                            "Pobierz raport (TXT)",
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
    # Podzakładka 2: Konfigurator wag Matrycy Decyzyjnej
    # ------------------------------------------------------------------
    with sub_cfg:
        cfg_h1, cfg_h2 = st.columns([3.5, 1.2])
        with cfg_h1:
            st.caption("Zmiany zapisywane są w bazie SQLite i od razu wpływają na decyzje Agenta oraz Backtesting.")
        with cfg_h2:
            render_help_popover(
                ["combined_score", "protective_override", "strong_confirmation", "var_95", "hhi", "gpr"],
                button_label="Jak działają reguły?",
            )

        cfg = db.load_decision_config()

        with st.form("decision_config_form"):
            st.markdown("##### Wagi sygnałów")
            w1, w2, w3 = st.columns(3)
            w_tech = w1.slider("Analiza techniczna", 0.0, 1.0, float(cfg.weight_technical), 0.05)
            w_sent = w2.slider("Sentyment NLP + GPR", 0.0, 1.0, float(cfg.weight_sentiment), 0.05)
            w_fg = w3.slider("Fear & Greed", 0.0, 0.5, float(cfg.weight_fear_greed), 0.05)

            st.markdown("##### Progi sygnałów i Blokady Ochronnej")
            p1, p2, p3 = st.columns(3)
            buy_th = p1.slider("Próg KUP", 0.05, 0.70, float(cfg.buy_threshold), 0.02)
            strong_buy_th = p2.slider("Próg SILNE KUP", 0.30, 0.90, float(cfg.strong_buy_threshold), 0.02)
            sell_th = p3.slider("Próg SPRZEDAJ", -0.70, -0.05, float(cfg.sell_threshold), 0.02)

            b1, b2, b3 = st.columns(3)
            prot_tech = b1.slider("Blokada: min. technika", 0.0, 0.50, float(cfg.protective_tech_min), 0.05)
            prot_sent = b2.slider("Blokada: maks. NLP", -0.80, -0.05, float(cfg.protective_sentiment_max), 0.02)
            prot_gpr = b3.slider("Blokada: skok GPR (x MA30)", 1.05, 2.00, float(cfg.protective_gpr_ratio), 0.05)

            st.markdown("##### Alerty ryzyka portfela")
            r1, r2 = st.columns(2)
            var_th = r1.slider("Próg alertu VaR 95% (%)", 2.0, 15.0, float(cfg.var_alert_threshold_pct), 0.5)
            hhi_th = r2.slider("Próg koncentracji HHI", 0.25, 0.85, float(cfg.hhi_alert_threshold), 0.05)

            c_save, c_reset = st.columns(2)
            submitted = c_save.form_submit_button("Zapisz ustawienia", icon=":material/save:", type="primary", width="stretch")
            reset = c_reset.form_submit_button("Przywróć domyślne", icon=":material/restart_alt:", width="stretch")

            if submitted:
                db.save_decision_config(
                    DecisionConfig(
                        weight_technical=w_tech,
                        weight_sentiment=w_sent,
                        weight_fear_greed=w_fg,
                        buy_threshold=buy_th,
                        strong_buy_threshold=max(strong_buy_th, buy_th + 0.05),
                        sell_threshold=sell_th,
                        protective_tech_min=prot_tech,
                        protective_sentiment_max=prot_sent,
                        protective_gpr_ratio=prot_gpr,
                        var_alert_threshold_pct=var_th,
                        hhi_alert_threshold=hhi_th,
                    )
                )
                st.success("Zapisano ustawienia matrycy. Kliknij „Odśwież analizę rynku” w panelu bocznym.")
            elif reset:
                db.save_decision_config(DecisionConfig())
                st.info("Przywrócono domyślne parametry.")

    # ------------------------------------------------------------------
    # Podzakładka 3: Audyt decyzji HITL i historia alertów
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

            st.caption("Ciągłość HITL aktywna: zatwierdzone, odrzucone lub odłożone decyzje są zachowywane po odświeżeniu danych rynkowych, dopóki rekomendacja Agenta dla aktywa nie ulegnie zmianie.")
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
