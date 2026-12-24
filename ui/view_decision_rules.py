"""
Dedykowany moduł: Reguły decyzji (Matryca Decyzyjna, Blokada Ochronna i progi ryzyka).
Konfiguracja wag, progów sygnałów oraz bezpieczników wpływa jednocześnie na rekomendacje
portfelowe, obserwowanych aktywów, symulator oraz wyniki backtestingu.
"""

from __future__ import annotations

import streamlit as st

from agents.brain import AnalysisCycleResult
from core.models import DecisionConfig
from database.db_manager import DatabaseManager
from ui.ai_summary_box import render_ai_summary_panel
from ui.styles import get_help_text, render_help_popover, render_html_safe, render_kpi_card


_PRESETS: dict[str, tuple[str, str, DecisionConfig]] = {
    "balanced": (
        "Zbalansowany (Domyślny)",
        "Równowaga techniki (50%), newsów NLP/GPR (35%) i nastrojów F&G (15%).",
        DecisionConfig(),
    ),
    "defensive": (
        "Defensywny (Ochrona kapitału)",
        "Większy wpływ NLP/GPR (45%), czulsza Blokada Ochronna i niższy próg alertu VaR.",
        DecisionConfig(
            weight_technical=0.40,
            weight_sentiment=0.45,
            weight_fear_greed=0.15,
            buy_threshold=0.30,
            strong_buy_threshold=0.65,
            sell_threshold=-0.20,
            protective_tech_min=0.10,
            protective_sentiment_max=-0.15,
            protective_gpr_ratio=1.15,
            var_alert_threshold_pct=4.0,
            hhi_alert_threshold=0.35,
        ),
    ),
    "technical": (
        "Techniczny (Dominacja OHLC)",
        "Priorytet analizy wykresu (65%), mniejsza wrażliwość na krótkotrwały szum newsów.",
        DecisionConfig(
            weight_technical=0.65,
            weight_sentiment=0.25,
            weight_fear_greed=0.10,
            buy_threshold=0.22,
            strong_buy_threshold=0.56,
            sell_threshold=-0.26,
            protective_tech_min=0.20,
            protective_sentiment_max=-0.28,
            protective_gpr_ratio=1.35,
            var_alert_threshold_pct=6.0,
            hhi_alert_threshold=0.45,
        ),
    ),
}


def _profile_style_label(cfg: DecisionConfig) -> str:
    w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
    t_share = cfg.weight_technical / w_sum
    s_share = cfg.weight_sentiment / w_sum
    if s_share >= 0.42 or cfg.protective_gpr_ratio <= 1.18 or cfg.protective_sentiment_max >= -0.16:
        return "Defensywny (silna ochrona przed szokami)"
    if t_share >= 0.60:
        return "Techniczny (dominacja wykresu OHLC)"
    return "Zbalansowany (hybrydowy)"


def render_decision_rules_tab(
    db: DatabaseManager,
    cycle: AnalysisCycleResult | None = None,
) -> None:
    """Samodzielna zakładka główna: Strojenie reguł Matrycy Decyzyjnej, Blokady Ochronnej i alertów ryzyka."""
    hdr_l, hdr_r = st.columns([3.5, 1.3])
    with hdr_l:
        render_html_safe('<div class="section-title">Reguły decyzji i Matryca Decyzyjna</div>')
    with hdr_r:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        render_help_popover(
            ["combined_score", "protective_override", "strong_confirmation", "var_95", "hhi", "gpr"],
            button_label="Jak działają reguły?",
        )

    cfg = db.load_decision_config()
    w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
    wt_pct = int(round((cfg.weight_technical / w_sum) * 100))
    ws_pct = int(round((cfg.weight_sentiment / w_sum) * 100))
    wf_pct = max(0, 100 - wt_pct - ws_pct)
    profile_lbl = _profile_style_label(cfg)

    # 1. Karty KPI aktywnej konfiguracji
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Wagi Matrycy (100%)",
            f"{wt_pct}% / {ws_pct}% / {wf_pct}%",
            "Technika / NLP+GPR / F&G",
            help_text=get_help_text("combined_score"),
        )
    with k2:
        render_kpi_card(
            "Progi rekomendacji",
            f"≥ {cfg.buy_threshold:+.2f} / ≤ {cfg.sell_threshold:+.2f}",
            f"KUP / SPRZEDAJ · Silne KUP ≥ {cfg.strong_buy_threshold:+.2f}",
            tone="good",
            help_text=get_help_text("strong_confirmation"),
        )
    with k3:
        render_kpi_card(
            "Blokada Ochronna",
            f"NLP ≤ {cfg.protective_sentiment_max:+.2f}",
            f"lub skok GPR ≥ {cfg.protective_gpr_ratio:.2f}× (Tech ≥ {cfg.protective_tech_min:+.2f})",
            tone="warn",
            help_text=get_help_text("protective_override"),
        )
    with k4:
        render_kpi_card(
            "Alerty ryzyka portfela",
            f"VaR ≥ {cfg.var_alert_threshold_pct:.1f}%",
            f"Koncentracja HHI ≥ {cfg.hhi_alert_threshold:.2f} · {profile_lbl.split(' ')[0]}",
            help_text=f"{get_help_text('var_95')} {get_help_text('hhi')}",
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 2. Uniwersalne Streszczenie AI konfiguracji reguł
    active_overrides = sum(1 for r in (cycle.recommendations if cycle else []) if r.protective_override)
    rules_ai_ctx = {
        "profile_style": profile_lbl,
        "weights_normalized_pct": {"technical": wt_pct, "nlp_gpr": ws_pct, "fear_greed": wf_pct},
        "buy_threshold": cfg.buy_threshold,
        "strong_buy_threshold": cfg.strong_buy_threshold,
        "sell_threshold": cfg.sell_threshold,
        "protective_tech_min": cfg.protective_tech_min,
        "protective_sentiment_max": cfg.protective_sentiment_max,
        "protective_gpr_ratio": cfg.protective_gpr_ratio,
        "var_alert_threshold_pct": cfg.var_alert_threshold_pct,
        "hhi_alert_threshold": cfg.hhi_alert_threshold,
        "active_protective_overrides_in_cycle": active_overrides,
    }
    rules_fallback = [
        f"**Charakter obecnych reguł:** profil **{profile_lbl}** — udział analizy technicznej wynosi **{wt_pct}%**, sentymentu NLP+GPR **{ws_pct}%**, a korekty emocji Fear & Greed **{wf_pct}%**.",
        f"**Czułość wejścia i wyjścia:** sygnał **KUP** pojawia się od wyniku **{cfg.buy_threshold:+.2f}** (SILNE KUP od **{cfg.strong_buy_threshold:+.2f}**), a **SPRZEDAJ** poniżej **{cfg.sell_threshold:+.2f}**.",
        f"**Ochrona kapitału:** Blokada Ochronna zatrzyma zakup przy sentymencie **≤ {cfg.protective_sentiment_max:+.2f}** lub skoku geopolitycznym **GPR ≥ {cfg.protective_gpr_ratio:.2f}× MA30** (aktywne blokady w bieżącym cyklu: **{active_overrides}**); alerty ryzyka uruchamiają się od **VaR {cfg.var_alert_threshold_pct:.1f}%** i **HHI {cfg.hhi_alert_threshold:.2f}**.",
    ]
    render_ai_summary_panel(
        module_key="decision_rules",
        module_title="Reguły decyzji",
        focus_hint="Oceń prostym językiem, czy aktualne wagi i progi Matrycy Decyzyjnej są defensywne, zbalansowane czy agresywne oraz jak wpływają na częstotliwość sygnałów i bezpieczeństwo kapitału.",
        context_data=rules_ai_ctx,
        fallback_bullets=rules_fallback,
        teaser="Oceń obecny profil wag, progów i czułości Blokady Ochronnej po polsku.",
    )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 3. Gotowe profile startowe (1 kliknięcie — wygodne także do analizy wrażliwości w pracy mgr)
    render_html_safe('<div class="section-title">Szybkie profile strategii</div>')
    p_cols = st.columns(3, gap="medium")
    for col, (p_key, (p_title, p_desc, p_cfg)) in zip(p_cols, _PRESETS.items()):
        with col:
            with st.container(border=True):
                st.markdown(f"**{p_title}**")
                st.caption(p_desc)
                if st.button(
                    "Zastosuj profil",
                    icon=":material/tune:",
                    key=f"rules_preset_{p_key}",
                    width="stretch",
                ):
                    db.save_decision_config(p_cfg)
                    st.session_state["rules_flash_msg"] = f"Zastosowano profil „{p_title}”. Możesz odświeżyć analizę, aby przeliczyć sygnały."
                    st.rerun()

    flash_msg = st.session_state.pop("rules_flash_msg", "")
    if flash_msg:
        st.success(flash_msg)

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 4. Precyzyjny konfigurator suwakowy Matrycy Decyzyjnej
    render_html_safe(
        '<div class="section-title">Precyzyjne strojenie parametrów</div>'
        '<div class="section-caption">Wagi są automatycznie normalizowane do 100%.</div>'
    )

    with st.form("decision_config_form"):
        st.markdown("##### 1. Wagi sygnałów w Matrycy Decyzyjnej")
        w1, w2, w3 = st.columns(3)
        w_tech = w1.slider("Analiza techniczna (OHLC)", 0.0, 1.0, float(cfg.weight_technical), 0.05)
        w_sent = w2.slider("Sentyment NLP + GPR", 0.0, 1.0, float(cfg.weight_sentiment), 0.05)
        w_fg = w3.slider("Emocje Fear & Greed", 0.0, 0.5, float(cfg.weight_fear_greed), 0.05)

        st.divider()
        st.markdown("##### 2. Progi rekomendacji i czułość Blokady Ochronnej")
        p1, p2, p3 = st.columns(3)
        buy_th = p1.slider("Próg KUP", 0.05, 0.70, float(cfg.buy_threshold), 0.02)
        strong_buy_th = p2.slider("Próg SILNE KUP", 0.30, 0.90, float(cfg.strong_buy_threshold), 0.02)
        sell_th = p3.slider("Próg SPRZEDAJ", -0.70, -0.05, float(cfg.sell_threshold), 0.02)

        b1, b2, b3 = st.columns(3)
        prot_tech = b1.slider("Blokada: min. technika", 0.0, 0.50, float(cfg.protective_tech_min), 0.05)
        prot_sent = b2.slider("Blokada: maks. NLP", -0.80, -0.05, float(cfg.protective_sentiment_max), 0.02)
        prot_gpr = b3.slider("Blokada: skok GPR (× MA30)", 1.05, 2.00, float(cfg.protective_gpr_ratio), 0.05)

        st.divider()
        st.markdown("##### 3. Alerty ryzyka portfela")
        r1, r2 = st.columns(2)
        var_th = r1.slider("Próg alertu dziennego VaR 95% (%)", 2.0, 15.0, float(cfg.var_alert_threshold_pct), 0.5)
        hhi_th = r2.slider("Próg alertu koncentracji HHI", 0.25, 0.85, float(cfg.hhi_alert_threshold), 0.05)

        c_apply, c_save, c_reset = st.columns([1.4, 1.1, 1.0])
        save_and_run = c_apply.form_submit_button(
            "Zapisz i przelicz analizę",
            icon=":material/refresh:",
            type="primary",
            width="stretch",
        )
        submitted = c_save.form_submit_button(
            "Zapisz ustawienia",
            icon=":material/save:",
            width="stretch",
        )
        reset = c_reset.form_submit_button(
            "Przywróć domyślne",
            icon=":material/restart_alt:",
            width="stretch",
        )

        if save_and_run or submitted:
            new_cfg = DecisionConfig(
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
            db.save_decision_config(new_cfg)
            if save_and_run:
                st.session_state["force_run_cycle"] = True
                st.session_state["rules_flash_msg"] = "Zapisano nowe reguły i przeliczono analizę rynku."
            else:
                st.session_state["rules_flash_msg"] = "Zapisano ustawienia Matrycy Decyzyjnej."
            st.rerun()
        elif reset:
            db.save_decision_config(DecisionConfig())
            st.session_state["rules_flash_msg"] = "Przywrócono domyślne parametry Matrycy Decyzyjnej."
            st.rerun()

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # 5. Przejrzyste podsumowanie aktywnych reguł decyzyjnych (3 karty w stylu Light & Dark Glass)
    e1, e2, e3 = st.columns(3, gap="medium")
    with e1:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);'
            'border-top:3px solid var(--sw-gold);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-gold-ink);margin-bottom:5px;">Aktywny wzór Matrycy</div>'
            f'<div style="font-family:var(--sw-mono);font-size:0.84rem;font-weight:800;color:var(--sw-ink);margin-bottom:6px;">'
            f'Score = {wt_pct}%·Tech + {ws_pct}%·NLP + {wf_pct}%·F&amp;G</div>'
            '<div style="font-size:0.84rem;line-height:1.5;color:var(--sw-body);">'
            f'KUP od <strong>{cfg.buy_threshold:+.2f}</strong>, SILNE KUP od <strong>{cfg.strong_buy_threshold:+.2f}</strong>, '
            f'SPRZEDAJ poniżej <strong>{cfg.sell_threshold:+.2f}</strong>.'
            '</div></div>'
        )
    with e2:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);'
            'border-top:3px solid var(--sw-green);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-green);margin-bottom:5px;">Reguła Silnego Potwierdzenia</div>'
            '<div style="font-size:0.84rem;line-height:1.5;color:var(--sw-body);">'
            'Gdy wykres (OHLC) oraz wiadomości (NLP+GPR) wskazują ten sam kierunek wzrostowy i wynik łączny przekracza próg '
            f'<strong>{cfg.strong_buy_threshold:+.2f}</strong>, system podnosi pewność sygnału i wydaje rekomendację <strong>SILNE KUP</strong>.'
            '</div></div>'
        )
    with e3:
        render_html_safe(
            '<div style="background:var(--sw-surface);backdrop-filter:blur(16px);border:1px solid var(--sw-hair);'
            'border-top:3px solid var(--sw-red);border-radius:13px;box-shadow:var(--sw-glass-shadow);padding:13px 15px;height:100%;">'
            '<div style="font-size:0.74rem;font-weight:800;text-transform:uppercase;letter-spacing:0.07em;color:var(--sw-red);margin-bottom:5px;">Reguła Blokady Ochronnej</div>'
            '<div style="font-size:0.84rem;line-height:1.5;color:var(--sw-body);">'
            f'Mimo wzrostowego wykresu (Tech ≥ <strong>{cfg.protective_tech_min:+.2f}</strong>), nagły spadek nastrojów '
            f'(NLP ≤ <strong>{cfg.protective_sentiment_max:+.2f}</strong>) lub skok ryzyka geopolitycznego '
            f'(GPR ≥ <strong>{cfg.protective_gpr_ratio:.2f}×</strong>) automatycznie blokuje zakup.'
            '</div></div>'
        )
