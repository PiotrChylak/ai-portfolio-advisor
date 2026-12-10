"""
Moduł raportowania i alertów dwutorowych (Rozdz. 2.4):
1. Raporty harmonogramowe (np. 08:00 i 20:00) – zbiorcze podsumowanie portfela,
   rekomendacji, uzasadnień AI oraz kluczowych wiadomości.
2. Alerty asynchroniczne (czasu rzeczywistego) – natychmiastowe powiadomienia
   o Blokadzie Ochronnej, skoku GPR, przekroczeniu VaR lub ponadprzeciętnych okazjach.

Kanał wysyłki:
- EmailSMTPChannel (konfigurowalny zarówno przez .env, jak i bezpośrednio z poziomu aplikacji webowej!),
- Archiwizacja w bazie SQLite (zawsze aktywna – pełny, czytelny podgląd w Dashboardzie).
"""

from __future__ import annotations

import html as html_lib
import re
import smtplib
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

from config import (
    ALERT_RECIPIENT_EMAIL,
    SMTP_FROM,
    SMTP_HOST,
    SMTP_PASSWORD,
    SMTP_PORT,
    SMTP_USER,
)
from ui.crypto_icons import render_email_crypto_dot
from core.interfaces import NotificationChannel
from core.models import (
    AlertItem,
    BehavioralMacroSnapshot,
    NewsItem,
    PortfolioRiskSummary,
    Recommendation,
)
from database.db_manager import DatabaseManager


class EmailSMTPChannel(NotificationChannel):
    """Kanał wysyłki e-mail przez SMTP (STARTTLS) z obsługą ustawień z UI oraz .env."""

    def __init__(
        self,
        host: str = SMTP_HOST,
        port: int = SMTP_PORT,
        user: str = SMTP_USER,
        password: str = SMTP_PASSWORD,
        sender: str = SMTP_FROM,
        recipient: str = ALERT_RECIPIENT_EMAIL,
    ):
        self.host = (host or "").strip()
        self.port = int(port or 587)
        self.user = (user or "").strip()
        self.password = (password or "").strip()
        self.sender = (sender or self.user or "").strip()
        self.recipient = (recipient or "").strip()

    @classmethod
    def from_db_or_env(cls, db: DatabaseManager | None, recipient_override: str = "") -> "EmailSMTPChannel":
        """Ładuje konfigurację SMTP z bazy SQLite (ustawionej w aplikacji) z fallbackiem do .env."""
        saved = db.get_setting("email_config", {}) if db else {}
        if not isinstance(saved, dict):
            saved = {}
        recipient = (recipient_override or saved.get("recipient") or ALERT_RECIPIENT_EMAIL or "").strip()
        host = (saved.get("smtp_host") or SMTP_HOST or "").strip()
        port = int(saved.get("smtp_port") or SMTP_PORT or 587)
        user = (saved.get("smtp_user") or SMTP_USER or "").strip()
        password = (saved.get("smtp_password") or SMTP_PASSWORD or "").strip()
        sender = (saved.get("smtp_from") or SMTP_FROM or user or "").strip()
        return cls(host=host, port=port, user=user, password=password, sender=sender, recipient=recipient)

    @property
    def channel_name(self) -> str:
        return "Email SMTP"

    def is_configured(self) -> bool:
        return bool(self.host and self.user and self.password and self.recipient)

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.recipient:
            missing.append("adres odbiorcy")
        if not self.host:
            missing.append("serwer SMTP (np. smtp.gmail.com)")
        if not self.user:
            missing.append("login SMTP")
        if not self.password:
            missing.append("hasło aplikacji SMTP")
        return missing

    def send_report(self, subject: str, html_body: str, text_body: str) -> tuple[bool, str]:
        if not self.is_configured():
            miss = ", ".join(self.missing_fields())
            return False, f"Brak pełnej konfiguracji e-mail ({miss}) – raport zapisano w archiwum aplikacji."
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.sender
            msg["To"] = self.recipient
            msg.attach(MIMEText(text_body, "plain", "utf-8"))
            msg.attach(MIMEText(html_body, "html", "utf-8"))

            with smtplib.SMTP(self.host, self.port, timeout=14) as server:
                server.starttls()
                server.login(self.user, self.password)
                server.sendmail(self.sender, [self.recipient], msg.as_string())
            return True, f"Wysłano raport e-mail na adres {self.recipient}."
        except Exception as exc:
            return False, f"Błąd wysyłki SMTP: {exc}"

    def send_alert(self, alert: AlertItem) -> tuple[bool, str]:
        subject = f"[ALERT {alert.severity}] {alert.title}"
        text_body = f"{alert.title}\n\nKategoria: {alert.category}\nAktywo: {alert.asset_id}\n\n{alert.message}"
        html_body = (
            f"<!DOCTYPE html><html><body style='font-family:Segoe UI,Arial,sans-serif;background:#f8fafc;padding:20px;color:#0f172a;'>"
            f"<div style='max-width:680px;margin:auto;background:#ffffff;border-radius:12px;padding:20px;border-left:5px solid #dc2626;'>"
            f"<h2 style='margin-top:0;color:#991b1b;'>🚨 {html_lib.escape(alert.title)}</h2>"
            f"<p><strong>Poziom:</strong> {html_lib.escape(alert.severity)} | <strong>Aktywo:</strong> {html_lib.escape(alert.asset_id)}</p>"
            f"<p style='line-height:1.6;'>{html_lib.escape(alert.message).replace(chr(10), '<br>')}</p>"
            f"<hr style='border:none;border-top:1px solid #e2e8f0;'>"
            f"<small style='color:#64748b;'>System Wieloagentowy AI (tryb Human-in-the-Loop – brak automatycznej egzekucji zleceń)</small>"
            f"</div></body></html>"
        )
        return self.send_report(subject, html_body, text_body)


class NotificationManager:
    """Zarządza generowaniem raportów okresowych oraz wysyłką e-mail i zapisem alertów."""

    def __init__(
        self,
        db: DatabaseManager,
        channels: list[NotificationChannel] | None = None,
        recipient_override: str = "",
    ):
        self.db = db
        self.channels = (
            channels
            if channels is not None
            else [EmailSMTPChannel.from_db_or_env(db, recipient_override=recipient_override)]
        )

    def evaluate_and_emit_alerts(
        self,
        recommendations: list[Recommendation],
        portfolio_risk: PortfolioRiskSummary,
        macro: BehavioralMacroSnapshot,
        dispatch_external: bool = False,
    ) -> list[AlertItem]:
        """Generuje alerty asynchroniczne na podstawie bieżącego cyklu analizy."""
        generated: list[AlertItem] = []

        for rec in recommendations:
            if rec.protective_override:
                generated.append(
                    AlertItem(
                        severity="CRITICAL",
                        category="PROTECTIVE_OVERRIDE",
                        asset_id=rec.coingecko_id,
                        title=f"Blokada Ochronna dla {rec.symbol} → {rec.action}",
                        message=(
                            f"Powód: technika wskazuje wzrosty ({rec.technical_score:+.2f}), ale sentyment NLP "
                            f"spadł do {rec.sentiment_score:+.2f} przy GPR {macro.gpr_value:.1f} pkt "
                            f"({macro.gpr_spike_ratio:.2f}x średniej).\n"
                            f"Zalecenie: {rec.action} (wymaga autoryzacji inwestora w sekcji HITL)."
                        ),
                    )
                )
            elif rec.scope == "MARKET" and rec.action == "SILNE KUP" and rec.confidence >= 0.72:
                generated.append(
                    AlertItem(
                        severity="OPPORTUNITY",
                        category="OPPORTUNITY",
                        asset_id=rec.coingecko_id,
                        title=f"Silna okazja rynkowa: {rec.symbol} → {rec.action}",
                        message=(
                            f"Synergia sygnałów: technika {rec.technical_score:+.2f} oraz pozytywny sentyment "
                            f"NLP {rec.sentiment_score:+.2f} (pewność {int(rec.confidence * 100)}%).\n"
                            f"Cena bieżąca: ${rec.current_price:,.4f}."
                        ),
                    )
                )

        if macro.gpr_is_elevated:
            generated.append(
                AlertItem(
                    severity="CRITICAL",
                    category="GPR_SHOCK",
                    asset_id="MACRO",
                    title=f"Skok ryzyka geopolitycznego GPR ({macro.gpr_value:.1f} pkt)",
                    message=(
                        f"Poziom GPR: {macro.gpr_value:.1f} pkt wobec średniej 30D {macro.gpr_ma_30:.1f} pkt "
                        f"({macro.gpr_spike_ratio:.2f}x).\n"
                        f"Działanie systemu: automatycznie zwiększono wagę negatywnego sentymentu dla ochrony portfela."
                    ),
                )
            )

        if portfolio_risk.diversification_alert:
            generated.append(
                AlertItem(
                    severity="WARNING",
                    category="DIVERSIFICATION",
                    asset_id="PORTFOLIO",
                    title="Alert ryzyka i dywersyfikacji portfela (VaR / HHI)",
                    message=portfolio_risk.diversification_message,
                )
            )

        for alert in generated:
            self.db.save_alert(alert)
            if dispatch_external and alert.severity == "CRITICAL":
                for ch in self.channels:
                    ch.send_alert(alert)

        return generated

    def build_digest_report(
        self,
        portfolio_risk: PortfolioRiskSummary,
        macro: BehavioralMacroSnapshot,
        recommendations: list[Recommendation],
        alerts: list[AlertItem],
        ai_summary: str = "",
        news_items: list[NewsItem] | None = None,
    ) -> tuple[str, str, str]:
        """
        Tworzy zwięzły, przejrzysty raport zbiorczy (Executive Digest — mobile-first max 620px):
        najważniejsze KPI (w tym Beta i PnL), komentarz Gemini AI, krytyczne alerty,
        najważniejsze wiadomości rynkowe z oceną wpływu, czytelne karty portfela
        oraz kompaktową tabelę Top 5 śledzonych okazji.
        """
        now_local = datetime.now().strftime("%Y-%m-%d %H:%M")
        subject = f"Raport Doradcy AI (HITL) – Portfel i Rynek Krypto [{now_local}]"

        portfolio_recs = [r for r in recommendations if r.scope == "PORTFOLIO"]
        market_recs = [r for r in recommendations if r.scope != "PORTFOLIO"][:5]
        all_news = news_items if news_items is not None else self.db.get_news_items(limit=40)

        def _clean_plain(raw: str) -> str:
            txt = html_lib.unescape(raw or "")
            txt = re.sub(r"<[^>]+>", " ", txt)
            return " ".join(txt.split())

        def _parse_rationale_points(raw: str, max_lines: int = 3) -> list[tuple[str, str]]:
            """Czyści tekst z surowych znaczników Markdown (**...**) i rozbija na pary (etykieta, treść)."""
            cleaned = (raw or "").replace("[GEMINI]", "").strip()
            if not cleaned:
                return [("Analiza", "Brak szczegółowego uzasadnienia.")]
            if "\n" not in cleaned:
                cleaned = re.sub(r"\s+(Obraz techniczny:)", r"\n\1", cleaned)
                cleaned = re.sub(r"\s+(Kluczowy bodziec[^:]*:)", r"\n\1", cleaned)
                cleaned = re.sub(r"\s+Paradygmat HITL:.*$", "", cleaned).strip()

            points: list[tuple[str, str]] = []
            for raw_ln in cleaned.splitlines():
                # Usuń tylko znak wypunktowania na początku (NIE zjadaj otwierających ** przed pogrubieniem!)
                ln = re.sub(r"^\s*(?:[-•]|\*\s+)\s*", "", raw_ln.strip()).strip()
                if not ln or ln.lower().startswith("paradygmat hitl"):
                    continue
                m_md = re.match(r"^\*{1,2}([^*:]{2,48}?):?\*{1,2}:?\s*(.+)$", ln)
                m_plain = re.match(r"^([A-ZŁŚŻŹĆŃÓ][^:]{2,42}):\s*(.+)$", ln)
                if m_md:
                    lbl = m_md.group(1).strip().rstrip(":")
                    body = m_md.group(2).strip()
                elif m_plain:
                    lbl = m_plain.group(1).strip()
                    body = m_plain.group(2).strip()
                else:
                    lbl = "Analiza"
                    body = ln
                lbl = lbl.replace("**", "").replace("*", "").strip()
                body = body.replace("**", "").strip()
                if body:
                    points.append((lbl, body))
                if len(points) >= max_lines:
                    break
            return points or [("Analiza", cleaned.replace("**", "")[:220])]

        def _highlight_numbers_html(text: str) -> str:
            """Subtelnie pogrubia liczby z jednostkami (% / $ / pkt / RSI / VaR) dla szybkiego skanowania."""
            escaped = html_lib.escape(text)
            return re.sub(
                r"((?:\$[\d,]+(?:\.\d+)?)|(?:[+-]?\d+(?:[.,]\d+)?%)|(?:(?:RSI|VaR|GPR|ADX|HHI|Beta|Sharpe)\s*(?:na poziomie\s*)?[+-]?\d+(?:[.,]\d+)?%?))",
                r"<strong style='color:#0A0A0A;'>\1</strong>",
                escaped,
            )

        def _select_top_news(items: list[NewsItem], limit: int = 4) -> list[NewsItem]:
            if not items:
                return []
            seen_titles: set[str] = set()
            ranked: list[tuple[float, NewsItem]] = []
            for it in items:
                t_key = _clean_plain(it.title).lower()[:70]
                if not t_key or t_key in seen_titles:
                    continue
                seen_titles.add(t_key)
                impact_weight = abs(it.gpr_adjusted_score) + (0.25 if it.is_geopolitical else 0.0)
                ranked.append((impact_weight, it))
            ranked.sort(key=lambda pair: pair[0], reverse=True)
            return [it for _, it in ranked[:limit]]

        def _describe_news_impact(it: NewsItem) -> str:
            tags = [t.upper() for t in (it.asset_tags or []) if t and t.upper() != "CRYPTO"][:4]
            scope_txt = ", ".join(tags) if tags else "szeroki rynek krypto"
            if it.sentiment_label == "NEGATIVE":
                direction = f"Presja podażowa / wzrost ostrożności dla: {scope_txt}."
            elif it.sentiment_label == "POSITIVE":
                direction = f"Impuls popytowy / poprawa sentymentu dla: {scope_txt}."
            else:
                direction = f"Kontekst informacyjny o umiarkowanym wpływie na: {scope_txt}."
            if it.is_geopolitical:
                direction += " Wątek geopolityczny (wzmocniona waga GPR w matrycy ochronnej)."
            return direction

        top_news = _select_top_news(all_news, limit=4)

        # Wersja tekstowa (zwięzła)
        lines = [
            f"=== {subject} ===",
            "",
            "1. KLUCZOWE METRYKI PORTFELA",
            f"- Wartość: ${portfolio_risk.total_value_usd:,.2f} (wolny kapitał: ${portfolio_risk.liquid_capital_usd:,.0f} / {portfolio_risk.liquid_share_pct:.1f}%)",
            f"- Ryzyko: dzienny VaR 95% = {portfolio_risk.var_95_daily_pct:.2f}% | HHI = {portfolio_risk.hhi_concentration:.2f} | Beta vs BTC = {portfolio_risk.beta_vs_btc:.2f}",
            f"- Makro: Fear & Greed = {macro.fear_greed_value:.0f}/100 ({macro.fear_greed_label}) | GPR = {macro.gpr_value:.1f} pkt ({macro.gpr_spike_ratio:.2f}x MA30)",
        ]
        if ai_summary:
            lines += ["", "2. PODSUMOWANIE GEMINI AI", ai_summary.strip()]

        lines += ["", "3. REKOMENDACJE DLA PORTFELA (HITL)"]
        for r in portfolio_recs:
            flag = " [BLOKADA OCHRONNA]" if r.protective_override else ""
            pts = _parse_rationale_points(r.rationale, max_lines=3)
            lines.append(f"- {r.symbol}: {r.action}{flag} (pewność {int(r.confidence*100)}%, Tech {r.technical_score:+.2f}, NLP {r.sentiment_score:+.2f})")
            for lbl, body in pts:
                lines.append(f"  * {lbl}: {body}")

        if top_news:
            lines += ["", "4. NAJWAŻNIEJSZE WIADOMOŚCI I ICH WPŁYW NA RYNEK"]
            for it in top_news:
                geo_tag = " [GEOPOLITYKA]" if it.is_geopolitical else ""
                lines.append(f"- [{it.sentiment_label} {it.gpr_adjusted_score:+.2f}]{geo_tag} {_clean_plain(it.title)} ({it.source})")
                lines.append(f"  Wpływ: {_describe_news_impact(it)}")

        lines += ["", "5. TOP 5 ŚLEDZONYCH OKAZJI RYNKOWYCH"]
        for r in market_recs:
            lines.append(f"- {r.symbol}: {r.action} | Cena: ${r.current_price:,.4f} | Pewność: {int(r.confidence*100)}%")

        if alerts:
            lines += ["", "6. AKTYWNE ALERTY"]
            for a in alerts[:3]:
                lines.append(f"- [{a.severity}] {a.title}")

        lines += ["", "Tryb doradczy Human-in-the-Loop (read-only, bez automatycznych transakcji)."]
        text_body = "\n".join(lines)

        def _badge_colors(action: str) -> tuple[str, str]:
            return {
                "SILNE KUP": ("#E8F5EE", "#075C2E"),
                "KUP": ("#E8F5EE", "#075C2E"),
                "TRZYMAJ": ("#EFEFEA", "#18181B"),
                "WSTRZYMAJ SIĘ": ("#FBF2E1", "#7A4B00"),
                "SPRZEDAJ": ("#FCECEF", "#9E0B24"),
            }.get(action, ("#EFEFEA", "#18181B"))

        def _score_color(val: float) -> str:
            if val >= 0.12:
                return "#075C2E"
            if val <= -0.12:
                return "#C41230"
            return "#0A0A0A"

        def _sec_title_html(text: str, accent: str = "#D48806") -> str:
            return (
                f"<div style='margin:22px 0 10px 0;padding-bottom:6px;border-bottom:2px solid #111111;"
                f"font-size:12px;font-weight:800;text-transform:uppercase;letter-spacing:0.08em;color:#0A0A0A;'>"
                f"<span style='display:inline-block;width:9px;height:9px;background:{accent};"
                f"border:1px solid #111111;vertical-align:middle;margin-right:8px;'></span>{text}</div>"
            )

        # Karty portfela z wyraźnymi, oddzielonymi blokami uzasadnienia (zero zlanego tekstu i zero surowych **)
        def _build_portfolio_card_html(r: Recommendation) -> str:
            badge_bg, badge_fg = _badge_colors(r.action)
            border_left = "#C41230" if r.protective_override else badge_fg
            override_banner = (
                "<div style='margin:9px 0 6px 0;padding:6px 10px;background:#FCECEF;border:1px solid #C41230;"
                "border-left:4px solid #C41230;font-size:11px;font-weight:800;color:#9E0B24;text-transform:uppercase;letter-spacing:0.04em;'>"
                "BLOKADA OCHRONNA — nadpisano sygnał techniczny</div>"
                if r.protective_override
                else ""
            )
            price_fmt = f"${r.current_price:,.2f}" if r.current_price >= 1 else f"${r.current_price:,.4f}"
            pts = _parse_rationale_points(r.rationale, max_lines=3)
            rat_blocks = []
            for idx, (lbl, body) in enumerate(pts):
                sep = "border-top:1px solid #E5E5DF;padding-top:8px;margin-top:8px;" if idx > 0 else ""
                lbl_col = "#9E0B24" if "blokad" in lbl.lower() else ("#A66A00" if "gemini" in lbl.lower() or "wniosek" in lbl.lower() else "#0A0A0A")
                rat_blocks.append(
                    f"<div style='{sep}'>"
                    f"<div style='font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:{lbl_col};margin-bottom:3px;'>{html_lib.escape(lbl)}</div>"
                    f"<div style='font-size:13px;line-height:1.58;color:#18181B;word-break:break-word;'>{_highlight_numbers_html(body)}</div>"
                    f"</div>"
                )
            formatted_rat = "".join(rat_blocks)
            tech_col = _score_color(r.technical_score)
            nlp_col = _score_color(r.sentiment_score)
            return (
                f"<table role='presentation' width='100%' cellpadding='0' cellspacing='0' "
                f"style='width:100%;border-collapse:collapse;background:#FFFFFF;border:1px solid #111111;"
                f"border-left:5px solid {border_left};margin-bottom:13px;'>"
                f"<tr><td style='padding:13px 15px;'>"
                f"  <table role='presentation' width='100%' cellpadding='0' cellspacing='0' style='width:100%;border-collapse:collapse;'>"
                f"    <tr>"
                f"      <td style='vertical-align:middle;text-align:left;'>"
                f"        {render_email_crypto_dot(r.symbol)}"
                f"        <span style='font-family:Consolas,Menlo,monospace;font-size:16px;font-weight:900;color:#0A0A0A;vertical-align:middle;'>{html_lib.escape(r.symbol)}</span>"
                f"        <span style='font-family:Consolas,Menlo,monospace;font-size:13px;font-weight:700;color:#3F3F46;margin-left:8px;vertical-align:middle;'>{price_fmt}</span>"
                f"      </td>"
                f"      <td style='vertical-align:middle;text-align:right;'>"
                f"        <span style='display:inline-block;background:{badge_bg};color:{badge_fg};"
                f"        border:1px solid {badge_fg};border-left:4px solid {badge_fg};"
                f"        padding:3px 9px;font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.05em;'>{html_lib.escape(r.action)}</span>"
                f"      </td>"
                f"    </tr>"
                f"  </table>"
                f"  <table role='presentation' width='100%' cellpadding='0' cellspacing='0' "
                f"  style='width:100%;border-collapse:collapse;margin-top:10px;background:#F8F8F5;border:1px solid #C9C9C2;'>"
                f"    <tr>"
                f"      <td width='33%' style='padding:7px 9px;border-right:1px solid #C9C9C2;'>"
                f"        <div style='font-size:9.5px;text-transform:uppercase;letter-spacing:0.06em;color:#3F3F46;font-weight:700;'>Pewność</div>"
                f"        <div style='font-family:Consolas,Menlo,monospace;font-size:13.5px;font-weight:800;color:#0A0A0A;margin-top:2px;'>{int(r.confidence * 100)}%</div>"
                f"      </td>"
                f"      <td width='33%' style='padding:7px 9px;border-right:1px solid #C9C9C2;'>"
                f"        <div style='font-size:9.5px;text-transform:uppercase;letter-spacing:0.06em;color:#3F3F46;font-weight:700;'>Technika</div>"
                f"        <div style='font-family:Consolas,Menlo,monospace;font-size:13.5px;font-weight:800;color:{tech_col};margin-top:2px;'>{r.technical_score:+.2f}</div>"
                f"      </td>"
                f"      <td width='34%' style='padding:7px 9px;'>"
                f"        <div style='font-size:9.5px;text-transform:uppercase;letter-spacing:0.06em;color:#3F3F46;font-weight:700;'>NLP (GPR)</div>"
                f"        <div style='font-family:Consolas,Menlo,monospace;font-size:13.5px;font-weight:800;color:{nlp_col};margin-top:2px;'>{r.sentiment_score:+.2f}</div>"
                f"      </td>"
                f"    </tr>"
                f"  </table>"
                f"  {override_banner}"
                f"  <div style='margin-top:11px;'>{formatted_rat}</div>"
                f"</td></tr></table>"
            )

        portfolio_cards_html = "".join(_build_portfolio_card_html(r) for r in portfolio_recs) or (
            "<p style='font-size:13px;color:#3F3F46;'>Brak aktywów portfelowych w tym cyklu.</p>"
        )

        # Sekcja najważniejszych wiadomości rynkowych i oceny ich wpływu
        news_section_html = ""
        if top_news:
            pos_cnt = sum(1 for n in all_news if n.sentiment_label == "POSITIVE")
            neg_cnt = sum(1 for n in all_news if n.sentiment_label == "NEGATIVE")
            neu_cnt = max(0, len(all_news) - pos_cnt - neg_cnt)
            avg_news_nlp = (sum(n.gpr_adjusted_score for n in all_news) / len(all_news)) if all_news else 0.0
            avg_col = _score_color(avg_news_nlp)

            brief_strip = (
                f"<div style='margin-bottom:10px;padding:8px 11px;background:#F8F8F5;border:1px solid #C9C9C2;"
                f"font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#18181B;'>"
                f"<strong>Puls informacyjny ({len(all_news)} źródeł):</strong> &nbsp;"
                f"<span style='color:#075C2E;font-weight:800;'>+{pos_cnt} poz.</span> · "
                f"<span style='color:#3F3F46;font-weight:700;'>{neu_cnt} neutr.</span> · "
                f"<span style='color:#C41230;font-weight:800;'>-{neg_cnt} neg.</span> · "
                f"Śr. NLP: <strong style='color:{avg_col};'>{avg_news_nlp:+.2f}</strong>"
                f"</div>"
            )
            news_cards = []
            for it in top_news:
                if it.sentiment_label == "POSITIVE":
                    n_bg, n_fg, n_lbl = "#E8F5EE", "#075C2E", "POZYTYWNY"
                elif it.sentiment_label == "NEGATIVE":
                    n_bg, n_fg, n_lbl = "#FCECEF", "#9E0B24", "NEGATYWNY"
                else:
                    n_bg, n_fg, n_lbl = "#EFEFEA", "#3F3F46", "NEUTRALNY"
                geo_chip = (
                    "<span style='display:inline-block;margin-left:5px;padding:1px 6px;background:#FCECEF;"
                    "border:1px solid #C41230;color:#9E0B24;font-size:9.5px;font-weight:800;'>GEOPOLITYKA</span>"
                    if it.is_geopolitical
                    else ""
                )
                title_clean = _clean_plain(it.title)
                sum_clean = _clean_plain(it.summary)[:170]
                sum_row = (
                    f"<div style='margin-top:5px;font-size:12px;line-height:1.5;color:#3F3F46;'>{html_lib.escape(sum_clean)}{'…' if len(_clean_plain(it.summary)) > 170 else ''}</div>"
                    if sum_clean and sum_clean.lower() != title_clean.lower()
                    else ""
                )
                pub_txt = (it.published_at or "")[:16].replace("T", " ")
                news_cards.append(
                    f"<table role='presentation' width='100%' cellpadding='0' cellspacing='0' "
                    f"style='width:100%;border-collapse:collapse;background:#FFFFFF;border:1px solid #C9C9C2;"
                    f"border-left:4px solid {n_fg};margin-bottom:9px;'>"
                    f"<tr><td style='padding:10px 12px;'>"
                    f"  <table role='presentation' width='100%' cellpadding='0' cellspacing='0' style='width:100%;border-collapse:collapse;margin-bottom:5px;'>"
                    f"    <tr>"
                    f"      <td style='font-size:11px;color:#3F3F46;vertical-align:middle;'>"
                    f"        <strong style='color:#0A0A0A;'>{html_lib.escape(it.source)}</strong> · "
                    f"        <span style='font-family:Consolas,Menlo,monospace;'>{html_lib.escape(pub_txt)} UTC</span>"
                    f"      </td>"
                    f"      <td style='text-align:right;vertical-align:middle;'>"
                    f"        <span style='display:inline-block;background:{n_bg};color:{n_fg};border:1px solid {n_fg};"
                    f"        padding:1px 6px;font-family:Consolas,Menlo,monospace;font-size:10px;font-weight:800;'>{n_lbl} {it.gpr_adjusted_score:+.2f}</span>{geo_chip}"
                    f"      </td>"
                    f"    </tr>"
                    f"  </table>"
                    f"  <a href='{html_lib.escape(it.url)}' target='_blank' style='display:block;font-size:13.5px;font-weight:800;color:#0A0A0A;text-decoration:none;line-height:1.4;'>{html_lib.escape(title_clean)} ↗</a>"
                    f"  {sum_row}"
                    f"  <div style='margin-top:6px;padding-top:6px;border-top:1px dashed #D4D4CC;font-size:12px;line-height:1.48;color:#18181B;'>"
                    f"    <strong style='color:{n_fg};text-transform:uppercase;font-size:10px;letter-spacing:0.05em;'>Potencjalny wpływ:</strong> "
                    f"    {html_lib.escape(_describe_news_impact(it))}"
                    f"  </div>"
                    f"</td></tr></table>"
                )
            news_section_html = (
                _sec_title_html("Najważniejsze wiadomości i ich wpływ na rynek")
                + brief_strip
                + "".join(news_cards)
            )

        # Kompaktowa tabela Top 5 śledzonych okazji (zebra striping + pogrubione liczby + kolorowe sygnały)
        market_rows = []
        for idx, r in enumerate(market_recs):
            bg, fg = _badge_colors(r.action)
            row_bg = "#FFFFFF" if idx % 2 == 0 else "#F8F8F5"
            p_fmt = f"${r.current_price:,.2f}" if r.current_price >= 1 else f"${r.current_price:,.4f}"
            market_rows.append(
                f"<tr style='background:{row_bg};'>"
                f"<td style='padding:9px 9px;border-bottom:1px solid #C9C9C2;font-family:Consolas,Menlo,monospace;font-size:13.5px;font-weight:900;color:#0A0A0A;'>{render_email_crypto_dot(r.symbol)}<span style='vertical-align:middle;'>{html_lib.escape(r.symbol)}</span></td>"
                f"<td style='padding:9px 9px;border-bottom:1px solid #C9C9C2;font-family:Consolas,Menlo,monospace;font-size:12.5px;font-weight:700;color:#0A0A0A;text-align:right;'>{p_fmt}</td>"
                f"<td style='padding:9px 9px;border-bottom:1px solid #C9C9C2;text-align:center;'>"
                f"<span style='display:inline-block;background:{bg};color:{fg};border:1px solid {fg};border-left:4px solid {fg};padding:2px 7px;font-size:10.5px;font-weight:800;text-transform:uppercase;'>{html_lib.escape(r.action)}</span></td>"
                f"<td style='padding:9px 9px;border-bottom:1px solid #C9C9C2;font-family:Consolas,Menlo,monospace;font-size:12.5px;font-weight:800;color:#0A0A0A;text-align:right;'>{int(r.confidence * 100)}%</td>"
                f"</tr>"
            )
        market_table_html = (
            "<table role='presentation' width='100%' cellpadding='0' cellspacing='0' "
            "style='width:100%;border-collapse:collapse;background:#FFFFFF;border:1px solid #111111;'>"
            "<tr style='background:#111111;'>"
            "<th style='padding:9px 9px;font-size:10.5px;color:#FFFFFF;text-align:left;text-transform:uppercase;letter-spacing:0.07em;'>Aktywo</th>"
            "<th style='padding:9px 9px;font-size:10.5px;color:#FFFFFF;text-align:right;text-transform:uppercase;letter-spacing:0.07em;'>Cena</th>"
            "<th style='padding:9px 9px;font-size:10.5px;color:#FFFFFF;text-align:center;text-transform:uppercase;letter-spacing:0.07em;'>Sygnał</th>"
            "<th style='padding:9px 9px;font-size:10.5px;color:#FFFFFF;text-align:right;text-transform:uppercase;letter-spacing:0.07em;'>Pewność</th>"
            "</tr>"
            + "".join(market_rows)
            + "</table>"
        ) if market_rows else "<p style='font-size:13px;color:#3F3F46;'>Brak śledzonych okazji.</p>"

        ai_summary_html = ""
        if ai_summary.strip():
            # Podziel komentarz strategiczny na przejrzyste, osobne punkty zamiast jednej zbitej bryły tekstu
            raw_sents = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+(?=[A-ZŁŚŻŹĆŃÓ])", ai_summary.strip().replace("**", ""))
                if s.strip()
            ]
            sent_rows = "".join(
                f"<div style='padding:5px 0;{'border-top:1px solid #ECECE6;' if i > 0 else ''}font-size:13px;line-height:1.58;color:#18181B;'>"
                f"<span style='color:#D48806;font-weight:900;margin-right:6px;'>▪</span>{_highlight_numbers_html(sent)}</div>"
                for i, sent in enumerate(raw_sents)
            )
            ai_summary_html = (
                f"<div style='margin:16px 0;padding:13px 15px;background:#FFFFFF;border:1px solid #111111;"
                f"border-left:6px solid #D48806;'>"
                f"<div style='margin-bottom:8px;padding-bottom:6px;border-bottom:1px solid #E5E5DF;'>"
                f"<span style='display:inline-block;background:#111111;color:#FFFFFF;border-left:4px solid #D48806;"
                f"padding:2px 7px;font-size:10px;font-weight:800;text-transform:uppercase;letter-spacing:0.08em;'>Gemini AI</span>"
                f"<span style='font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:#0A0A0A;margin-left:8px;'>Komentarz strategiczny</span>"
                f"</div>"
                f"{sent_rows}</div>"
            )

        alerts_section_html = ""
        if alerts:
            alert_items = "".join(
                f"<div style='padding:9px 12px;margin-bottom:7px;background:#FFFFFF;border:1px solid #111111;border-left:5px solid #C41230;"
                f"font-size:12.5px;line-height:1.48;color:#0A0A0A;'>"
                f"<strong style='color:#9E0B24;'>[{html_lib.escape(a.severity)}]</strong> <strong>{html_lib.escape(a.title)}</strong></div>"
                for a in alerts[:3]
            )
            alerts_section_html = _sec_title_html("Najważniejsze alerty", accent="#C41230") + alert_items

        gpr_badge_color = "#C41230" if macro.gpr_is_elevated else "#075C2E"
        gpr_status_txt = "Podwyższone" if macro.gpr_is_elevated else "W normie"
        var_color = "#C41230" if portfolio_risk.var_95_daily_pct >= 5.0 else ("#7A4B00" if portfolio_risk.var_95_daily_pct >= 3.0 else "#075C2E")
        fg_color = "#C41230" if macro.fear_greed_value >= 75 else ("#075C2E" if macro.fear_greed_value <= 25 else "#0A0A0A")
        if portfolio_risk.total_unrealized_pnl_pct is not None:
            pnl_col = "#075C2E" if portfolio_risk.total_unrealized_pnl_pct >= 0 else "#C41230"
            pnl_sub = f"<span style='color:{pnl_col};font-weight:800;'>PnL: {portfolio_risk.total_unrealized_pnl_pct:+.1f}%</span>"
        else:
            pnl_sub = f"Gotówka: <strong style='color:#0A0A0A;'>{portfolio_risk.liquid_share_pct:.1f}%</strong>"

        html_body = f"""<!DOCTYPE html>
<html lang="pl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>{html_lib.escape(subject)}</title>
</head>
<body style="margin:0;padding:0;background-color:#F8F8F5;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Arial,sans-serif;color:#0A0A0A;-webkit-text-size-adjust:100%;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="width:100%;background-color:#F8F8F5;padding:14px 8px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="width:100%;max-width:620px;background-color:#FFFFFF;border:1px solid #111111;border-top:6px solid #D48806;">
          <tr>
            <td style="background-color:#FFFFFF;padding:18px 18px 14px 18px;color:#0A0A0A;border-bottom:2px solid #111111;">
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="width:100%;border-collapse:collapse;">
                <tr>
                  <td style="vertical-align:top;">
                    <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.11em;color:#3F3F46;font-weight:700;">Wieloagentowy system doradczy · HITL</div>
                    <div style="font-size:21px;font-weight:900;letter-spacing:-0.03em;text-transform:uppercase;margin-top:4px;color:#0A0A0A;">Doradca Portfelowy AI<span style="display:inline-block;width:9px;height:9px;background:#D48806;border:1px solid #111111;margin-left:5px;vertical-align:baseline;"></span></div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#3F3F46;margin-top:5px;">Executive Digest · <strong>{html_lib.escape(now_local)}</strong></div>
                  </td>
                  <td style="vertical-align:top;text-align:right;">
                    <span style="display:inline-block;border:1px solid #111111;padding:3px 8px;font-family:Consolas,Menlo,monospace;font-size:10px;font-weight:800;text-transform:uppercase;color:#0A0A0A;">READ-ONLY</span>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
          <tr>
            <td style="padding:16px 14px;">
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="width:100%;border-collapse:separate;border-spacing:6px;">
                <tr>
                  <td width="50%" style="width:50%;background:#FFFFFF;border:1px solid #111111;border-top:3px solid #111111;padding:11px 12px;vertical-align:top;">
                    <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#3F3F46;font-weight:700;">Wartość portfela</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:19px;font-weight:900;color:#0A0A0A;margin-top:4px;">${portfolio_risk.total_value_usd:,.2f}</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#3F3F46;margin-top:3px;">{pnl_sub}</div>
                  </td>
                  <td width="50%" style="width:50%;background:#FFFFFF;border:1px solid #111111;border-top:3px solid {var_color};padding:11px 12px;vertical-align:top;">
                    <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#3F3F46;font-weight:700;">Ryzyko (VaR 95%)</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:19px;font-weight:900;color:{var_color};margin-top:4px;">{portfolio_risk.var_95_daily_pct:.2f}%</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#3F3F46;margin-top:3px;">HHI: <strong style="color:#0A0A0A;">{portfolio_risk.hhi_concentration:.2f}</strong> · Beta: <strong style="color:#0A0A0A;">{portfolio_risk.beta_vs_btc:.2f}</strong></div>
                  </td>
                </tr>
                <tr>
                  <td width="50%" style="width:50%;background:#FFFFFF;border:1px solid #111111;border-top:3px solid {fg_color};padding:11px 12px;vertical-align:top;">
                    <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#3F3F46;font-weight:700;">Fear &amp; Greed</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:19px;font-weight:900;color:{fg_color};margin-top:4px;">{macro.fear_greed_value:.0f} / 100</div>
                    <div style="font-size:12px;font-weight:700;color:#3F3F46;margin-top:3px;">{html_lib.escape(macro.fear_greed_label)}</div>
                  </td>
                  <td width="50%" style="width:50%;background:#FFFFFF;border:1px solid #111111;border-top:3px solid {gpr_badge_color};padding:11px 12px;vertical-align:top;">
                    <div style="font-size:10px;text-transform:uppercase;letter-spacing:0.08em;color:#3F3F46;font-weight:700;">Indeks GPR</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:19px;font-weight:900;color:{gpr_badge_color};margin-top:4px;">{macro.gpr_value:.1f} pkt</div>
                    <div style="font-family:Consolas,Menlo,monospace;font-size:11.5px;color:#3F3F46;margin-top:3px;"><strong style="color:{gpr_badge_color};">{gpr_status_txt}</strong> ({macro.gpr_spike_ratio:.2f}x MA30)</div>
                  </td>
                </tr>
              </table>

              {ai_summary_html}
              {alerts_section_html}
              {news_section_html}

              {_sec_title_html("Rekomendacje dla portfela")}
              {portfolio_cards_html}

              {_sec_title_html("Śledzone aktywa (Top 5)")}
              {market_table_html}

              <div style="margin-top:18px;padding-top:10px;border-top:1px solid #C9C9C2;font-size:11.5px;line-height:1.5;color:#3F3F46;">
                <strong style="color:#0A0A0A;">Tryb Human-in-the-Loop (Read-Only):</strong> raport ma charakter analityczno-doradczy i nie inicjuje żadnych automatycznych transakcji.
              </div>
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""
        return subject, html_body, text_body

    def generate_and_dispatch_report(
        self,
        portfolio_risk: PortfolioRiskSummary,
        macro: BehavioralMacroSnapshot,
        recommendations: list[Recommendation],
        alerts: list[AlertItem],
        report_type: str = "MANUAL",
        send_external: bool = True,
        ai_summary: str = "",
        news_items: list[NewsItem] | None = None,
    ) -> dict[str, Any]:
        """Tworzy raport, archiwizuje w bazie SQLite i opcjonalnie wysyła na wpisany e-mail."""
        subject, html_body, text_body = self.build_digest_report(
            portfolio_risk,
            macro,
            recommendations,
            alerts,
            ai_summary=ai_summary,
            news_items=news_items,
        )
        statuses = []
        any_sent = False
        if send_external:
            for ch in self.channels:
                ok, msg = ch.send_report(subject, html_body, text_body)
                statuses.append(f"{ch.channel_name}: {msg}")
                if ok:
                    any_sent = True

        delivery_status = "SENT" if any_sent else "ARCHIVED_LOCAL"
        report_id = self.db.save_report(
            report_type=report_type,
            subject=subject,
            html_body=html_body,
            text_body=text_body,
            delivery_status=f"{delivery_status} | {'; '.join(statuses)}" if statuses else delivery_status,
        )
        return {
            "report_id": report_id,
            "subject": subject,
            "delivery_status": delivery_status,
            "channel_messages": statuses,
            "html_body": html_body,
            "text_body": text_body,
        }
