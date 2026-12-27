"""
Dedykowany moduł: Reguły decyzji (Matryca Decyzyjna, Blokada Ochronna i progi ryzyka).
Konfiguracja wag, progów sygnałów oraz bezpieczników wpływa jednocześnie na rekomendacje
portfelowe, obserwowanych aktywów, symulator oraz wyniki backtestingu.
"""

from __future__ import annotations

import html as html_lib

import streamlit as st

from agents.brain import AnalysisCycleResult
from core.models import DecisionConfig
from database.db_manager import DatabaseManager
from ui.ai_summary_box import render_ai_summary_panel
from ui.styles import get_help_text, render_help_popover, render_html_safe, render_kpi_card


_PRESETS: dict[str, dict[str, object]] = {
    "defensive": {
        "title": "Defensywny",
        "risk_badge": "Niskie ryzyko",
        "accent": "#0A7A3E",
        "desc": "Priorytet ochrony kapitału: wysoka waga NLP/GPR, czuła Blokada Ochronna i wczesne alerty VaR/HHI.",
        "cfg": DecisionConfig(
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
    },
    "balanced": {
        "title": "Zbalansowany",
        "risk_badge": "Domyślny",
        "accent": "#C27D0E",
        "desc": "Złoty środek między wykresem (50%), newsami NLP/GPR (35%) i emocjami Fear & Greed (15%).",
        "cfg": DecisionConfig(),
    },
    "technical": {
        "title": "Techniczny",
        "risk_badge": "Średnie ryzyko",
        "accent": "#0E7490",
        "desc": "Dominacja wskaźników OHLC (65%) przy ograniczonej wrażliwości na krótkotrwały szum medialny.",
        "cfg": DecisionConfig(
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
    },
    "contrarian": {
        "title": "Kontrariański",
        "risk_badge": "Podwyższone",
        "accent": "#9A5200",
        "desc": "Mocniejszy akcent na skrajny strach i chciwość (F&G 35%) — szuka okazji podczas paniki tłumu.",
        "cfg": DecisionConfig(
            weight_technical=0.40,
            weight_sentiment=0.25,
            weight_fear_greed=0.35,
            buy_threshold=0.20,
            strong_buy_threshold=0.52,
            sell_threshold=-0.28,
            protective_tech_min=0.20,
            protective_sentiment_max=-0.32,
            protective_gpr_ratio=1.40,
            var_alert_threshold_pct=6.5,
            hhi_alert_threshold=0.50,
        ),
    },
    "aggressive": {
        "title": "Agresywny",
        "risk_badge": "Wysokie ryzyko",
        "accent": "#B4233C",
        "desc": "Niższy próg wejścia KUP, późniejsza sprzedaż oraz luźniejsza Blokada Ochronna i wyższa tolerancja VaR.",
        "cfg": DecisionConfig(
            weight_technical=0.60,
            weight_sentiment=0.20,
            weight_fear_greed=0.20,
            buy_threshold=0.15,
            strong_buy_threshold=0.44,
            sell_threshold=-0.35,
            protective_tech_min=0.30,
            protective_sentiment_max=-0.40,
            protective_gpr_ratio=1.50,
            var_alert_threshold_pct=8.5,
            hhi_alert_threshold=0.60,
        ),
    },
}


def _compute_risk_appetite_score(cfg: DecisionConfig) -> int:
    """
    Oblicza syntetyczny wskaźnik agresywności konfiguracji w skali 0–100:
    0 = skrajnie defensywny (ochrona kapitału), 50 = zbalansowany, 100 = wysoce agresywny.
    """
    def _norm(val: float, lo: float, hi: float, invert: bool = False) -> float:
        r = max(0.0, min(1.0, (val - lo) / max(1e-6, hi - lo)))
        return 1.0 - r if invert else r

    w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
    s_share = cfg.weight_sentiment / w_sum

    parts = [
        _norm(cfg.buy_threshold, 0.10, 0.45, invert=True) * 0.22,
        _norm(cfg.sell_threshold, -0.50, -0.10, invert=True) * 0.16,
        _norm(cfg.protective_gpr_ratio, 1.10, 1.65, invert=False) * 0.16,
        _norm(cfg.protective_sentiment_max, -0.50, -0.10, invert=True) * 0.14,
        _norm(cfg.var_alert_threshold_pct, 3.0, 10.0, invert=False) * 0.14,
        _norm(cfg.hhi_alert_threshold, 0.30, 0.65, invert=False) * 0.08,
        _norm(s_share, 0.15, 0.50, invert=True) * 0.10,
    ]
    return int(round(max(0.0, min(100.0, sum(parts) * 100.0))))


def _profile_style_label(cfg: DecisionConfig) -> str:
    w_sum = max(1e-6, cfg.weight_technical + cfg.weight_sentiment + cfg.weight_fear_greed)
    t_share = cfg.weight_technical / w_sum
    fg_share = cfg.weight_fear_greed / w_sum
    risk_score = _compute_risk_appetite_score(cfg)
    if risk_score >= 66:
        return "Agresywny (wysoka tolerancja ryzyka)"
    if risk_score <= 34:
        return "Defensywny (silna ochrona kapitału)"
    if fg_share >= 0.28:
        return "Kontrariański (akcent na nastroje F&G)"
    if t_share >= 0.60:
        return "Techniczny (dominacja wykresu OHLC)"
    return "Zbalansowany (hybrydowy)"


def _matches_preset(cfg: DecisionConfig, target: DecisionConfig) -> bool:
    fields = (
        "weight_technical",
        "weight_sentiment",
        "weight_fear_greed",
        "buy_threshold",
        "strong_buy_threshold",
        "sell_threshold",
        "protective_tech_min",
        "protective_sentiment_max",
        "protective_gpr_ratio",
        "var_alert_threshold_pct",
        "hhi_alert_threshold",
    )
    return all(abs(float(getattr(cfg, f)) - float(getattr(target, f))) < 1e-3 for f in fields)


def _render_slider_cue(left_label: str, right_label: str, *, left_tone: str = "neutral", right_tone: str = "neutral") -> None:
    """Renderuje subtelny, dwukierunkowy pasek orientacyjny pod suwakiem (defensywnie ↔ ryzykowniej)."""
    tone_colors = {
        "defensive": "#0A7A3E",
        "aggressive": "#B4233C",
        "accent": "#9A5200",
        "neutral": "#5B6068",
    }
    c_l = tone_colors.get(left_tone, "#5B6068")
    c_r = tone_colors.get(right_tone, "#5B6068")
    render_html_safe(
        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;'
        f'margin:-8px 0 10px 0;padding:0 2px;font-size:0.71rem;font-weight:650;letter-spacing:0.01em;line-height:1.25;">'
        f'<span style="color:{c_l};opacity:0.88;">← {html_lib.escape(left_label)}</span>'
        f'<span style="color:{c_r};opacity:0.88;text-align:right;">{html_lib.escape(right_label)} →</span>'
        f'</div>'
    )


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
    risk_score = _compute_risk_appetite_score(cfg)
    risk_tone = "good" if risk_score <= 34 else ("bad" if risk_score >= 66 else "neutral")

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
            "Profil ryzyka strategii",
            f"{risk_score}/100 · {profile_lbl.split(' ')[0]}",
            f"VaR ≥ {cfg.var_alert_threshold_pct:.1f}% · HHI ≥ {cfg.hhi_alert_threshold:.2f}",
            tone=risk_tone,
            help_text=f"{get_help_text('var_95')} {get_help_text('hhi')}",
        )

    # Subtelny wizualny pasek: podział wag + spektrum Defensywny <-> Agresywny
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    render_html_safe(
        '<div style="display:grid;grid-template-columns:1.15fr 1fr;gap:12px;margin-bottom:6px;">'
        # Karta 1: Rozkład wag 100%
        '<div style="background:var(--sw-surface);backdrop-filter:blur(14px);border:1px solid var(--sw-hair);'
        'border-radius:12px;padding:11px 14px;box-shadow:var(--sw-glass-shadow);">'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
        '<span style="font-size:0.71rem;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:var(--sw-muted);">Udział filarów w decyzji</span>'
        f'<span style="font-family:var(--sw-mono);font-size:0.72rem;font-weight:750;color:var(--sw-ink);">Tech {wt_pct}% · NLP {ws_pct}% · F&amp;G {wf_pct}%</span>'
        '</div>'
        '<div style="display:flex;height:9px;border-radius:999px;overflow:hidden;background:rgba(29,31,35,0.08);">'
        f'<div style="width:{wt_pct}%;background:#23262B;" title="Technika OHLC: {wt_pct}%"></div>'
        f'<div style="width:{ws_pct}%;background:#0E7490;" title="Sentyment NLP + GPR: {ws_pct}%"></div>'
        f'<div style="width:{wf_pct}%;background:#C27D0E;" title="Emocje Fear & Greed: {wf_pct}%"></div>'
        '</div>'
        '</div>'
        # Karta 2: Spektrum defensywny <-> agresywny
        '<div style="background:var(--sw-surface);backdrop-filter:blur(14px);border:1px solid var(--sw-hair);'
        'border-radius:12px;padding:11px 14px;box-shadow:var(--sw-glass-shadow);">'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">'
        '<span style="font-size:0.71rem;font-weight:800;text-transform:uppercase;letter-spacing:0.06em;color:var(--sw-muted);">Charakter taktyki</span>'
        f'<span style="font-family:var(--sw-mono);font-size:0.72rem;font-weight:800;color:var(--sw-ink);">{html_lib.escape(profile_lbl)}</span>'
        '</div>'
        '<div style="position:relative;height:9px;border-radius:999px;'
        'background:linear-gradient(90deg, rgba(10,122,62,0.38) 0%, rgba(194,125,14,0.34) 50%, rgba(180,35,60,0.42) 100%);">'
        f'<div style="position:absolute;top:-3px;left:calc({risk_score}% - 7px);width:14px;height:14px;border-radius:50%;'
        'background:#1D1F23;border:2px solid #F5F4EE;box-shadow:0 2px 6px rgba(0,0,0,0.28);"></div>'
        '</div>'
        '<div style="display:flex;justify-content:space-between;font-size:0.67rem;font-weight:700;margin-top:4px;">'
        '<span style="color:#0A7A3E;">Defensywny</span>'
        '<span style="color:#8F5B04;">Zbalansowany</span>'
        '<span style="color:#B4233C;">Agresywny</span>'
        '</div>'
        '</div>'
        '</div>'
    )

    # 2. Uniwersalne Streszczenie AI konfiguracji reguł
    active_overrides = sum(1 for r in (cycle.recommendations if cycle else []) if r.protective_override)
    rules_ai_ctx = {
        "profile_style": profile_lbl,
        "risk_appetite_score_0_100": risk_score,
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
        f"**Charakter obecnych reguł:** profil **{profile_lbl}** (indeks agresywności **{risk_score}/100**) — udział analizy technicznej wynosi **{wt_pct}%**, sentymentu NLP+GPR **{ws_pct}%**, a korekty emocji Fear & Greed **{wf_pct}%**.",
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

    # 3. Gotowe profile startowe (5 profili: od Defensywnego po Agresywny)
    render_html_safe('<div class="section-title">Szybkie profile strategii</div>')
    p_cols = st.columns(len(_PRESETS), gap="small")
    for col, (p_key, p_meta) in zip(p_cols, _PRESETS.items()):
        p_title = str(p_meta["title"])
        p_badge = str(p_meta["risk_badge"])
        p_accent = str(p_meta["accent"])
        p_desc = str(p_meta["desc"])
        p_cfg: DecisionConfig = p_meta["cfg"]  # type: ignore[assignment]
        is_active = _matches_preset(cfg, p_cfg)
        pw_sum = max(1e-6, p_cfg.weight_technical + p_cfg.weight_sentiment + p_cfg.weight_fear_greed)
        p_t = int(round((p_cfg.weight_technical / pw_sum) * 100))
        p_s = int(round((p_cfg.weight_sentiment / pw_sum) * 100))
        p_f = max(0, 100 - p_t - p_s)

        with col:
            active_pill = (
                f'<span style="background:{p_accent};color:#FFFFFF;font-family:var(--sw-mono);font-size:0.60rem;'
                'font-weight:800;padding:2px 6px;border-radius:999px;letter-spacing:0.05em;">AKTYWNY</span>'
                if is_active
                else f'<span style="background:rgba(29,31,35,0.06);color:{p_accent};font-family:var(--sw-mono);'
                f'font-size:0.60rem;font-weight:750;padding:2px 6px;border-radius:999px;">{html_lib.escape(p_badge)}</span>'
            )
            border_style = f"border:1.5px solid {p_accent};" if is_active else "border:1px solid var(--sw-hair);"
            render_html_safe(
                f'<div style="background:var(--sw-surface);backdrop-filter:blur(14px);{border_style}'
                f'border-top:3.5px solid {p_accent};border-radius:12px;padding:11px 12px;margin-bottom:6px;'
                f'min-height:132px;display:flex;flex-direction:column;justify-content:space-between;box-shadow:var(--sw-glass-shadow);">'
                '<div>'
                '<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:5px;flex-wrap:wrap;">'
                f'<span style="font-size:0.88rem;font-weight:850;color:var(--sw-ink);">{html_lib.escape(p_title)}</span>'
                f'{active_pill}'
                '</div>'
                f'<div style="font-size:0.76rem;line-height:1.42;color:var(--sw-body);">{html_lib.escape(p_desc)}</div>'
                '</div>'
                f'<div style="margin-top:8px;padding-top:6px;border-top:1px dashed var(--sw-hair);font-family:var(--sw-mono);'
                f'font-size:0.68rem;font-weight:700;color:var(--sw-muted);">'
                f'{p_t}/{p_s}/{p_f}% · KUP ≥ {p_cfg.buy_threshold:+.2f}</div>'
                '</div>'
            )
            if st.button(
                "Aktywny" if is_active else "Zastosuj",
                icon=":material/check:" if is_active else ":material/tune:",
                type="primary" if is_active else "secondary",
                key=f"rules_preset_{p_key}",
                width="stretch",
                disabled=is_active,
            ):
                db.save_decision_config(p_cfg)
                st.session_state["rules_flash_msg"] = f"Zastosowano profil „{p_title}”. Kliknij „Odśwież analizę rynku”, aby przeliczyć sygnały."
                st.rerun()

    flash_msg = st.session_state.pop("rules_flash_msg", "")
    if flash_msg:
        st.success(flash_msg)

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    # 4. Precyzyjny konfigurator suwakowy Matrycy Decyzyjnej (z ? przy każdym suwaku i subtelnymi kierunkami ryzyka)
    render_html_safe(
        '<div class="section-title">Precyzyjne strojenie parametrów</div>'
        '<div class="section-caption">Najedź na znak (?) przy dowolnym suwaku, aby zobaczyć jego wpływ; podpisy pod suwakami wskazują kierunek taktyki (defensywnie ↔ ryzykowniej).</div>'
    )

    with st.form("decision_config_form"):
        with st.container(border=True):
            st.markdown("##### 1. Wagi sygnałów w Matrycy Decyzyjnej")
            w1, w2, w3 = st.columns(3, gap="medium")
            with w1:
                w_tech = st.slider(
                    "Analiza techniczna (OHLC)",
                    0.0, 1.0, float(cfg.weight_technical), 0.05,
                    help="Waga wskaźników wykresu (SMA/EMA, RSI, MACD, ADX, Z-Score). Wyższa wartość opiera decyzje głównie na trendzie cenowym; niższa oddaje większy głos wiadomościom i ryzyku makro. Wagi są automatycznie normalizowane do 100%.",
                )
                _render_slider_cue("Więcej makro i NLP", "Dominacja wykresu", left_tone="defensive", right_tone="accent")
            with w2:
                w_sent = st.slider(
                    "Sentyment NLP + GPR",
                    0.0, 1.0, float(cfg.weight_sentiment), 0.05,
                    help="Waga analizy wiadomości (FinBERT + Gemini) korygowanej indeksem ryzyka geopolitycznego GPR. Wyższa wartość zwiększa czułość na szoki informacyjne i chroni przed gwałtownymi spadkami po złych newsach.",
                )
                _render_slider_cue("Mniej wrażliwy na newsy", "Silniejsza ochrona NLP/GPR", left_tone="aggressive", right_tone="defensive")
            with w3:
                w_fg = st.slider(
                    "Emocje Fear & Greed",
                    0.0, 0.5, float(cfg.weight_fear_greed), 0.05,
                    help="Waga kontrariańskiego indeksu strachu i chciwości (0–100). Przy wyższej wadze system mocniej zachęca do zakupów w skrajnym strachu i ostrzega przed przegrzaniem w skrajnej chciwości.",
                )
                _render_slider_cue("Neutralnie", "Silniej kontrariańsko", left_tone="neutral", right_tone="accent")

        with st.container(border=True):
            st.markdown("##### 2. Progi rekomendacji KUP / SPRZEDAJ")
            p1, p2, p3 = st.columns(3, gap="medium")
            with p1:
                buy_th = st.slider(
                    "Próg KUP",
                    0.05, 0.70, float(cfg.buy_threshold), 0.02,
                    help="Minimalny wynik łączny Matrycy (od -1 do +1) potrzebny do wydania sygnału KUP. Niższy próg generuje częstsze i wcześniejsze wejścia (bardziej agresywnie); wyższy wymaga silniejszego potwierdzenia (bardziej defensywnie).",
                )
                _render_slider_cue("Agresywniej (częstsze KUP)", "Defensywniej (surowszy próg)", left_tone="aggressive", right_tone="defensive")
            with p2:
                strong_buy_th = st.slider(
                    "Próg SILNE KUP",
                    0.30, 0.90, float(cfg.strong_buy_threshold), 0.02,
                    help="Próg dla najwyższej klasy rekomendacji SILNE KUP (wymagającej zgodności wykresu i newsów). Niższa wartość częściej oznacza mocne okazje; wyższa rezerwuje etykietę wyłącznie dla bardzo silnych trendów.",
                )
                _render_slider_cue("Agresywniej", "Defensywniej (tylko pewne)", left_tone="aggressive", right_tone="defensive")
            with p3:
                sell_th = st.slider(
                    "Próg SPRZEDAJ",
                    -0.70, -0.05, float(cfg.sell_threshold), 0.02,
                    help="Poziom wyniku łącznego, poniżej którego system sugeruje SPRZEDAJ. Wartość bliższa -0.70 (w lewo) oznacza późniejszą sprzedaż i dłuższe przetrzymywanie pozycji; wartość bliższa -0.05 (w prawo) szybciej tnie ekspozycję.",
                )
                _render_slider_cue("Agresywniej (później tnie)", "Defensywniej (szybsza sprzedaż)", left_tone="aggressive", right_tone="defensive")

        with st.container(border=True):
            st.markdown("##### 3. Czułość Blokady Ochronnej (hamulec kryzysowy)")
            b1, b2, b3 = st.columns(3, gap="medium")
            with b1:
                prot_tech = st.slider(
                    "Blokada: min. technika",
                    0.0, 0.50, float(cfg.protective_tech_min), 0.05,
                    help="Od jakiej oceny technicznej wykresu Blokada Ochronna zaczyna nadpisywać pozytywny trend w obliczu złych newsów. Niższy próg (w lewo) chroni szerzej — także przy lekkim trendzie; wyższy (w prawo) zawęża działanie blokady.",
                )
                _render_slider_cue("Defensywniej (szersza ochrona)", "Agresywniej (węższa)", left_tone="defensive", right_tone="aggressive")
            with b2:
                prot_sent = st.slider(
                    "Blokada: maks. NLP",
                    -0.80, -0.05, float(cfg.protective_sentiment_max), 0.02,
                    help="Poziom negatywnego sentymentu wiadomości, przy którym włącza się Blokada Ochronna. Wartość bliżej -0.05 (w prawo) reaguje już na umiarkowanie złe newsy (defensywnie); bliżej -0.80 (w lewo) blokuje dopiero przy skrajnej panice.",
                )
                _render_slider_cue("Agresywniej (rzadziej blokuje)", "Defensywniej (czulsza blokada)", left_tone="aggressive", right_tone="defensive")
            with b3:
                prot_gpr = st.slider(
                    "Blokada: skok GPR (× MA30)",
                    1.05, 2.00, float(cfg.protective_gpr_ratio), 0.05,
                    help="Krotność dziennego indeksu ryzyka geopolitycznego GPR względem jego 30-dniowej średniej (np. 1.25× = +25% powyżej normy). Niższa wartość uruchamia blokadę szybciej przy pierwszych napięciach; wyższa reaguje tylko na duże szoki.",
                )
                _render_slider_cue("Defensywniej (czulszy GPR)", "Agresywniej (tylko silne szoki)", left_tone="defensive", right_tone="aggressive")

        with st.container(border=True):
            st.markdown("##### 4. Alerty ryzyka portfela (VaR i koncentracja HHI)")
            r1, r2 = st.columns(2, gap="medium")
            with r1:
                var_th = st.slider(
                    "Próg alertu dziennego VaR 95% (%)",
                    2.0, 15.0, float(cfg.var_alert_threshold_pct), 0.5,
                    help="Maksymalna akceptowalna dzienna strata portfela (z 95% pewnością), powyżej której system wyświetli ostrzeżenie ryzyka w Centrum Alertów. Niższy próg szybciej sygnalizuje potrzebę zwiększenia bezpiecznych przystani (USDT / PAXG).",
                )
                _render_slider_cue("Defensywniej (niska tolerancja straty)", "Agresywniej (wyższa zmienność)", left_tone="defensive", right_tone="aggressive")
            with r2:
                hhi_th = st.slider(
                    "Próg alertu koncentracji HHI",
                    0.25, 0.85, float(cfg.hhi_alert_threshold), 0.05,
                    help="Indeks Herfindahla-Hirschmana (od 0 do 1) mierzący skupienie kapitału w niewielu monetach (np. 1.0 = 100% w jednym aktywie, 0.25 = równe 4 pozycje). Niższy próg wcześniej przypomina o dywersyfikacji portfela.",
                )
                _render_slider_cue("Defensywniej (szeroka dywersyfikacja)", "Agresywniej (większe skupienie)", left_tone="defensive", right_tone="aggressive")

        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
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

    # 5. Przejrzyste podsumowanie aktywnych reguł decyzyjnych (3 karty w stylu Light Glass)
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
