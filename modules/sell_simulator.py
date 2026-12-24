"""
Symulator sprzedaży i rebalansowania portfela („What-If Sell Simulator”):
Pozwala inwestorowi jednym kliknięciem sprawdzić przed podjęciem decyzji (HITL),
jak częściowa lub całkowita sprzedaż wybranego aktywa wpłynie na:
- zrealizowany wynik PnL (jeśli podano średnią cenę zakupu) oraz orientacyjny podatek PIT-38 (19% przy wyjściu do fiat vs 0% przy rotacji do stablecoina/PAXG w Polsce),
- dzienne ryzyko portfela (VaR 95%), koncentrację (HHI), Betę względem BTC,
- udział wolnego kapitału (bufor gotówkowy) i wagę sprzedawanej pozycji.

W trybie Portfela Demo umożliwia także zastosowanie symulowanej sprzedaży na żywo.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from core.models import AssetHolding, DecisionConfig
from modules.analytical import AnalyticalEngine


DESTINATION_LABELS: dict[str, str] = {
    "usdt": "Stablecoin USDT (bufor gotówkowy · 0% PIT w PL)",
    "paxg": "Złoto PAXG (bezpieczna przystań · 0% PIT w PL)",
    "fiat": "Wypłata do Fiat (poza portfel · szac. 19% PIT-38 od zysku)",
}

DEFAULT_POSITION_RISK_RULES: dict[str, Any] = {
    "enabled": True,
    "stop_loss_pct": -15.0,
    "take_profit_pct": 35.0,
}


def normalize_position_risk_rules(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Normalizuje opcjonalne progi Stop-Loss / Take-Profit pozycji (osobna warstwa ochrony, nie zmienia sygnału rynku)."""
    src = raw if isinstance(raw, dict) else {}
    enabled = bool(src.get("enabled", DEFAULT_POSITION_RISK_RULES["enabled"]))
    try:
        sl = float(src.get("stop_loss_pct", DEFAULT_POSITION_RISK_RULES["stop_loss_pct"]))
    except Exception:
        sl = float(DEFAULT_POSITION_RISK_RULES["stop_loss_pct"])
    try:
        tp = float(src.get("take_profit_pct", DEFAULT_POSITION_RISK_RULES["take_profit_pct"]))
    except Exception:
        tp = float(DEFAULT_POSITION_RISK_RULES["take_profit_pct"])
    sl = -abs(sl) if sl != 0 else 0.0
    tp = abs(tp) if tp != 0 else 0.0
    return {"enabled": enabled, "stop_loss_pct": round(sl, 1), "take_profit_pct": round(tp, 1)}


def evaluate_position_sl_tp(
    holdings: list[AssetHolding],
    rules: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """
    Sprawdza, które pozycje portfela z wpisaną średnią ceną zakupu osiągnęły próg
    Stop-Loss (np. <= -15%) lub Take-Profit (np. >= +35%).
    Zwraca mapę {coingecko_id: {status, badge, severity, title, message, pnl_pct, threshold_pct, dismiss_key}}.
    """
    cfg = normalize_position_risk_rules(rules)
    if not cfg["enabled"]:
        return {}

    sl_th = float(cfg["stop_loss_pct"])
    tp_th = float(cfg["take_profit_pct"])
    triggers: dict[str, dict[str, Any]] = {}

    for h in holdings:
        if h.is_stablecoin or h.avg_buy_price is None or h.avg_buy_price <= 0 or h.unrealized_pnl_pct is None:
            continue
        pnl_pct = float(h.unrealized_pnl_pct)
        avg_p = float(h.avg_buy_price)
        cur_p = float(h.price_usd)
        avg_fmt = f"${avg_p:,.2f}" if avg_p >= 1 else f"${avg_p:,.4f}"
        cur_fmt = f"${cur_p:,.2f}" if cur_p >= 1 else f"${cur_p:,.4f}"

        if sl_th < 0 and pnl_pct <= sl_th:
            triggers[h.coingecko_id] = {
                "status": "STOP_LOSS",
                "symbol": h.symbol,
                "badge": f"STOP-LOSS {pnl_pct:+.1f}% (≤ {sl_th:.0f}%)",
                "severity": "CRITICAL",
                "title": f"Próg Stop-Loss dla {h.symbol} ({pnl_pct:+.1f}%)",
                "message": (
                    f"Pozycja {h.symbol} znajduje się na {pnl_pct:+.1f}% względem średniej ceny zakupu "
                    f"({avg_fmt} → {cur_fmt}), przekraczając ustawiony próg obrony {sl_th:.0f}%.\n"
                    f"Wskazówka HITL: rozważ redukcję ryzyka w Symulatorze sprzedaży — nie ulegaj efektowi dyspozycji."
                ),
                "pnl_pct": round(pnl_pct, 2),
                "threshold_pct": sl_th,
                "dismiss_key": f"STOP_LOSS:{h.coingecko_id}:{sl_th:.1f}:{avg_p:.2f}",
            }
        elif tp_th > 0 and pnl_pct >= tp_th:
            triggers[h.coingecko_id] = {
                "status": "TAKE_PROFIT",
                "symbol": h.symbol,
                "badge": f"TAKE-PROFIT {pnl_pct:+.1f}% (≥ +{tp_th:.0f}%)",
                "severity": "OPPORTUNITY",
                "title": f"Cel Take-Profit dla {h.symbol} ({pnl_pct:+.1f}%)",
                "message": (
                    f"Pozycja {h.symbol} osiągnęła {pnl_pct:+.1f}% niezrealizowanego zysku względem średniej ceny zakupu "
                    f"({avg_fmt} → {cur_fmt}), przekraczając Twój próg Take-Profit (+{tp_th:.0f}%).\n"
                    f"Wskazówka HITL: rozważ częściową realizację zysku (np. 25–50% do USDT/PAXG) lub podniesienie poziomu obrony."
                ),
                "pnl_pct": round(pnl_pct, 2),
                "threshold_pct": tp_th,
                "dismiss_key": f"TAKE_PROFIT:{h.coingecko_id}:{tp_th:.1f}:{avg_p:.2f}",
            }
    return triggers


def collect_active_alerts(db: Any, cycle: Any | None) -> dict[str, Any]:
    """
    Jedno źródło prawdy dla licznika alertów w nagłówku (ALERTY: N) oraz panelu „Aktywne alerty (N)”.
    Łączy bieżące alerty pozycyjne (Stop-Loss / Take-Profit / Efekt dyspozycji) z nieprzeczytanymi
    alertami systemowymi z bazy, usuwając duplikaty oraz pozycje wcześniej oznaczone przyciskiem OK.
    """
    pos_rules = normalize_position_risk_rules(db.get_setting("position_risk_rules", None))
    dismissed_raw = db.get_setting("dismissed_position_alerts", [])
    dismissed_set = {str(x) for x in dismissed_raw} if isinstance(dismissed_raw, list) else set()

    holdings = list(getattr(cycle, "holdings", []) or []) if cycle is not None else []
    risk = getattr(cycle, "portfolio_risk", None) if cycle is not None else None
    sl_tp_map = evaluate_position_sl_tp(holdings, rules=pos_rules)

    raw_unread = db.get_alerts(unread_only=True, limit=50)
    all_unread_db_ids = [int(a.alert_id) for a in raw_unread if a.alert_id is not None]

    # Zmapuj DB alerty SL/TP (aby po kliknięciu OK zamknąć także duplikaty zapisane w bazie)
    sl_tp_db_ids: dict[tuple[str, str], list[int]] = {}
    for a in raw_unread:
        if a.category in {"STOP_LOSS", "TAKE_PROFIT"} and a.alert_id is not None:
            sl_tp_db_ids.setdefault((a.category, a.asset_id), []).append(int(a.alert_id))

    live_alerts: list[dict[str, Any]] = []
    # 1. Alerty Stop-Loss / Take-Profit (aktywne i nieukryte przez użytkownika)
    for cid, trig in sl_tp_map.items():
        d_key = str(trig["dismiss_key"])
        if d_key in dismissed_set:
            continue
        live_alerts.append(
            {
                "dismiss_key": d_key,
                "kind": str(trig["status"]),
                "symbol": str(trig["symbol"]),
                "asset_id": cid,
                "pnl_pct": float(trig["pnl_pct"]),
                "title": str(trig["title"]),
                "message": str(trig["message"]),
                "severity": str(trig["severity"]),
                "matching_db_ids": list(sl_tp_db_ids.get((str(trig["status"]), cid), [])),
            }
        )

    # 2. Ostrzeżenie behawioralne — efekt dyspozycji (PnL)
    disp_msg = str(getattr(risk, "disposition_effect_warning", "") or "").strip() if risk is not None else ""
    if disp_msg:
        # Hash całego komunikatu (uwzględnia wszystkie wymienione symbole, nie tylko pierwsze 64 znaki)
        import hashlib
        disp_key = f"DISPOSITION:{hashlib.sha1(disp_msg.encode('utf-8')).hexdigest()[:16]}"
        if disp_key not in dismissed_set:
            live_alerts.append(
                {
                    "dismiss_key": disp_key,
                    "kind": "DISPOSITION",
                    "symbol": "",
                    "asset_id": "PORTFOLIO",
                    "pnl_pct": None,
                    "title": "Ostrzeżenie behawioralne — efekt dyspozycji (PnL)",
                    "message": disp_msg,
                    "severity": "WARNING",
                    "matching_db_ids": [],
                }
            )

    # 3. Nieprzeczytane alerty systemowe z bazy (z deduplikacją powtarzających się wpisów z kolejnych cykli)
    grouped_db: dict[tuple[str, str], dict[str, Any]] = {}
    for a in raw_unread:
        # Pomijamy DB alerty SL/TP dla bieżących pozycji (obsługiwane wyżej przez live_alerts + dismissed_set)
        if a.category in {"STOP_LOSS", "TAKE_PROFIT"} and a.asset_id in sl_tp_map:
            continue
        g_key = (str(a.category), str(a.asset_id))
        if g_key not in grouped_db:
            grouped_db[g_key] = {
                "alert": a,
                "matching_db_ids": [int(a.alert_id)] if a.alert_id is not None else [],
            }
        elif a.alert_id is not None:
            grouped_db[g_key]["matching_db_ids"].append(int(a.alert_id))

    db_alerts = list(grouped_db.values())
    total_count = len(live_alerts) + len(db_alerts)
    critical_count = sum(1 for x in live_alerts if x["severity"] == "CRITICAL") + sum(
        1 for x in db_alerts if x["alert"].severity == "CRITICAL"
    )
    return {
        "live_alerts": live_alerts,
        "db_alerts": db_alerts,
        "total_count": total_count,
        "critical_count": critical_count,
        "sl_tp_map": sl_tp_map,
        "pos_rules": pos_rules,
        "all_unread_db_ids": all_unread_db_ids,
    }


def dismiss_position_alert(db: Any, dismiss_key: str, matching_db_ids: list[int] | None = None) -> None:
    """Ukrywa alert pozycyjny/behawioralny po kliknięciu OK oraz oznacza powiązane wpisy w bazie jako przeczytane."""
    saved = db.get_setting("dismissed_position_alerts", [])
    keys = [str(x) for x in saved] if isinstance(saved, list) else []
    if dismiss_key and dismiss_key not in keys:
        keys.append(dismiss_key)
    # Ogranicz rozmiar listy w ustawieniach do 80 ostatnich kluczy
    db.save_setting("dismissed_position_alerts", keys[-80:])
    for aid in (matching_db_ids or []):
        db.mark_alert_read(int(aid))


def dismiss_all_active_alerts(db: Any, active_bundle: dict[str, Any]) -> None:
    """Oznacza wszystkie aktywne alerty (systemowe z bazy oraz bieżące SL/TP/behawioralne) jako przeczytane/ukryte."""
    db.mark_all_alerts_read()
    saved = db.get_setting("dismissed_position_alerts", [])
    keys = [str(x) for x in saved] if isinstance(saved, list) else []
    for item in active_bundle.get("live_alerts") or []:
        dk = str(item.get("dismiss_key", ""))
        if dk and dk not in keys:
            keys.append(dk)
    db.save_setting("dismissed_position_alerts", keys[-80:])


@dataclass
class SellSimulationResult:
    """Porównanie stanu portfela PRZED i PO symulowanej sprzedaży wybranego aktywa."""

    coingecko_id: str
    symbol: str
    destination: str
    sell_pct: float
    current_price: float
    sell_qty: float
    remaining_qty: float
    sell_value_usd: float
    fee_usd: float
    avg_buy_price: float | None
    realized_pnl_usd: float | None
    realized_pnl_pct: float | None
    estimated_tax_usd: float
    net_proceeds_usd: float
    before_total_usd: float
    after_total_usd: float
    before_cash_pct: float
    after_cash_pct: float
    before_var_pct: float
    after_var_pct: float
    before_var_usd: float
    after_var_usd: float
    before_hhi: float
    after_hhi: float
    before_beta: float
    after_beta: float
    before_asset_weight_pct: float
    after_asset_weight_pct: float
    summary_verdict: str
    after_holdings_dicts: list[dict[str, Any]] = field(default_factory=list)


def _clone_holding(h: AssetHolding) -> AssetHolding:
    return AssetHolding(
        symbol=h.symbol,
        coingecko_id=h.coingecko_id,
        balance=float(h.balance),
        is_stablecoin=bool(h.is_stablecoin),
        price_usd=float(h.price_usd),
        value_usd=float(h.value_usd),
        weight_pct=float(h.weight_pct),
        change_24h_pct=float(h.change_24h_pct),
        avg_buy_price=h.avg_buy_price,
        unrealized_pnl_usd=h.unrealized_pnl_usd,
        unrealized_pnl_pct=h.unrealized_pnl_pct,
    )


def simulate_portfolio_sale(
    holdings: list[AssetHolding],
    price_histories: dict[str, pd.DataFrame],
    decision_cfg: DecisionConfig,
    cost_basis_map: dict[str, float] | None,
    sell_asset_id: str,
    sell_pct: float,
    destination: str = "usdt",
    fee_pct: float = 0.10,
    paxg_price: float = 0.0,
) -> SellSimulationResult | None:
    """
    Symuluje sprzedaż `sell_pct`% pozycji `sell_asset_id` i zwraca pełne porównanie ryzyka
    PRZED vs PO (VaR 95%, HHI, Beta, gotówka, PnL, szacowany podatek przy wyjściu do fiat).
    """
    if not holdings or sell_pct <= 0:
        return None
    sell_pct = min(100.0, max(1.0, float(sell_pct)))
    dest = destination if destination in DESTINATION_LABELS else "usdt"
    cb_map = dict(cost_basis_map or {})

    # 1. Stan PRZED (na klonach, aby nie mutować bieżącego cyklu)
    before_holdings = [_clone_holding(h) for h in holdings]
    target = next((h for h in before_holdings if h.coingecko_id == sell_asset_id), None)
    if target is None or target.balance <= 0 or target.price_usd <= 0:
        return None

    engine = AnalyticalEngine()
    before_risk, _ = engine.analyze_portfolio_risk(
        holdings=before_holdings,
        price_histories=price_histories,
        decision_cfg=decision_cfg,
        cost_basis_map=cb_map,
    )
    before_asset_weight = float(target.weight_pct)

    # 2. Kalkulacja sprzedawanej transzy
    sell_qty = target.balance * (sell_pct / 100.0)
    remaining_qty = max(0.0, target.balance - sell_qty)
    sell_value_usd = sell_qty * target.price_usd
    fee_usd = sell_value_usd * max(0.0, float(fee_pct)) / 100.0
    proceeds_after_fee = max(0.0, sell_value_usd - fee_usd)

    raw_abp = target.avg_buy_price or cb_map.get(target.coingecko_id) or cb_map.get(target.symbol)
    avg_buy_price = float(raw_abp) if (raw_abp is not None and float(raw_abp) > 0) else None
    realized_pnl_usd: float | None = None
    realized_pnl_pct: float | None = None
    if avg_buy_price is not None and not target.is_stablecoin:
        cost_sold = sell_qty * avg_buy_price
        realized_pnl_usd = proceeds_after_fee - cost_sold
        realized_pnl_pct = (realized_pnl_usd / cost_sold * 100.0) if cost_sold > 0 else 0.0

    # W Polsce krypto->stablecoin/PAXG jest neutralne podatkowo; wyjście do fiat z zyskiem = 19% PIT-38
    estimated_tax_usd = 0.0
    if dest == "fiat" and realized_pnl_usd is not None and realized_pnl_usd > 0:
        estimated_tax_usd = realized_pnl_usd * 0.19
    net_proceeds_usd = max(0.0, proceeds_after_fee - estimated_tax_usd)

    # 3. Konstrukcja portfela PO sprzedaży
    after_holdings: list[AssetHolding] = []
    for h in before_holdings:
        if h.coingecko_id == sell_asset_id:
            if remaining_qty > 1e-8 and sell_pct < 99.99:
                nh = _clone_holding(h)
                nh.balance = round(remaining_qty, 4 if nh.is_stablecoin else 6)
                nh.value_usd = round(nh.balance * nh.price_usd, 2)
                after_holdings.append(nh)
        else:
            after_holdings.append(_clone_holding(h))

    if dest == "usdt" and proceeds_after_fee > 0:
        usdt_h = next((h for h in after_holdings if h.coingecko_id == "tether"), None)
        if usdt_h is not None:
            usdt_h.balance = round(usdt_h.balance + proceeds_after_fee, 4)
            usdt_h.value_usd = round(usdt_h.balance * (usdt_h.price_usd or 1.0), 2)
        else:
            after_holdings.append(
                AssetHolding(
                    symbol="USDT",
                    coingecko_id="tether",
                    balance=round(proceeds_after_fee, 4),
                    is_stablecoin=True,
                    price_usd=1.0,
                    value_usd=round(proceeds_after_fee, 2),
                    change_24h_pct=0.0,
                )
            )
    elif dest == "paxg" and proceeds_after_fee > 0:
        eff_paxg_p = float(paxg_price or 0.0)
        if eff_paxg_p <= 0:
            paxg_df = price_histories.get("pax-gold")
            if paxg_df is not None and not paxg_df.empty and "price" in paxg_df.columns:
                eff_paxg_p = float(paxg_df["price"].iloc[-1])
        if eff_paxg_p <= 0:
            eff_paxg_p = 2700.0
        added_paxg = proceeds_after_fee / eff_paxg_p
        paxg_h = next((h for h in after_holdings if h.coingecko_id == "pax-gold"), None)
        if paxg_h is not None:
            old_b = paxg_h.balance
            paxg_h.balance = round(old_b + added_paxg, 6)
            paxg_h.price_usd = eff_paxg_p
            paxg_h.value_usd = round(paxg_h.balance * eff_paxg_p, 2)
        else:
            after_holdings.append(
                AssetHolding(
                    symbol="PAXG",
                    coingecko_id="pax-gold",
                    balance=round(added_paxg, 6),
                    is_stablecoin=False,
                    price_usd=eff_paxg_p,
                    value_usd=round(added_paxg * eff_paxg_p, 2),
                    change_24h_pct=0.0,
                    avg_buy_price=eff_paxg_p,
                )
            )

    if after_holdings:
        after_risk, _ = engine.analyze_portfolio_risk(
            holdings=after_holdings,
            price_histories=price_histories,
            decision_cfg=decision_cfg,
            cost_basis_map=cb_map,
        )
    else:
        from core.models import PortfolioRiskSummary
        after_risk = PortfolioRiskSummary()

    after_target = next((h for h in after_holdings if h.coingecko_id == sell_asset_id), None)
    after_asset_weight = float(after_target.weight_pct) if after_target is not None else 0.0

    # Gotowa lista słowników do opcjonalnego zastosowania w portfelu demo
    after_dicts: list[dict[str, Any]] = []
    for h in after_holdings:
        abp_val = h.avg_buy_price or cb_map.get(h.coingecko_id) or (1.0 if h.is_stablecoin else 0.0)
        after_dicts.append(
            {
                "coingecko_id": h.coingecko_id,
                "symbol": h.symbol,
                "balance": round(float(h.balance), 4 if h.is_stablecoin else 6),
                "avg_buy_price": round(float(abp_val or 0.0), 6),
                "is_stablecoin": bool(h.is_stablecoin),
            }
        )

    # Zwięzłe podsumowanie słowne
    var_diff = after_risk.var_95_daily_pct - before_risk.var_95_daily_pct
    hhi_diff = after_risk.hhi_concentration - before_risk.hhi_concentration
    parts: list[str] = []
    if var_diff <= -0.05:
        parts.append(f"obniży dzienny VaR 95% o {abs(var_diff):.2f} p.p. (do {after_risk.var_95_daily_pct:.2f}%)")
    elif var_diff >= 0.05:
        parts.append(f"podniesie dzienny VaR 95% o {var_diff:.2f} p.p. (do {after_risk.var_95_daily_pct:.2f}%)")
    else:
        parts.append(f"utrzyma dzienny VaR 95% w okolicach {after_risk.var_95_daily_pct:.2f}%")

    if hhi_diff <= -0.01:
        parts.append(f"poprawi dywersyfikację (HHI: {before_risk.hhi_concentration:.2f} → {after_risk.hhi_concentration:.2f})")
    elif hhi_diff >= 0.01:
        parts.append(f"zwiększy koncentrację HHI ({before_risk.hhi_concentration:.2f} → {after_risk.hhi_concentration:.2f})")

    if dest == "usdt":
        parts.append(f"podniesie bufor gotówkowy do {after_risk.liquid_share_pct:.1f}%")
    elif dest == "paxg":
        parts.append("przeniesie kapitał do złota PAXG (bezpieczna przystań)")
    else:
        tax_note = f" po szacowanym podatku PIT-38 (${estimated_tax_usd:,.0f})" if estimated_tax_usd > 0 else ""
        parts.append(f"uwolni ${net_proceeds_usd:,.2f} netto poza rynek krypto{tax_note}")

    verdict = f"Sprzedaż {sell_pct:.0f}% pozycji {target.symbol} " + ", ".join(parts) + "."

    return SellSimulationResult(
        coingecko_id=target.coingecko_id,
        symbol=target.symbol,
        destination=dest,
        sell_pct=round(sell_pct, 1),
        current_price=round(target.price_usd, 6),
        sell_qty=round(sell_qty, 6),
        remaining_qty=round(remaining_qty, 6),
        sell_value_usd=round(sell_value_usd, 2),
        fee_usd=round(fee_usd, 2),
        avg_buy_price=round(avg_buy_price, 6) if avg_buy_price is not None else None,
        realized_pnl_usd=round(realized_pnl_usd, 2) if realized_pnl_usd is not None else None,
        realized_pnl_pct=round(realized_pnl_pct, 2) if realized_pnl_pct is not None else None,
        estimated_tax_usd=round(estimated_tax_usd, 2),
        net_proceeds_usd=round(net_proceeds_usd, 2),
        before_total_usd=round(before_risk.total_value_usd, 2),
        after_total_usd=round(after_risk.total_value_usd, 2),
        before_cash_pct=round(before_risk.liquid_share_pct, 2),
        after_cash_pct=round(after_risk.liquid_share_pct, 2),
        before_var_pct=round(before_risk.var_95_daily_pct, 2),
        after_var_pct=round(after_risk.var_95_daily_pct, 2),
        before_var_usd=round(before_risk.var_95_daily_usd, 2),
        after_var_usd=round(after_risk.var_95_daily_usd, 2),
        before_hhi=round(before_risk.hhi_concentration, 3),
        after_hhi=round(after_risk.hhi_concentration, 3),
        before_beta=round(before_risk.beta_vs_btc, 3),
        after_beta=round(after_risk.beta_vs_btc, 3),
        before_asset_weight_pct=round(before_asset_weight, 2),
        after_asset_weight_pct=round(after_asset_weight, 2),
        summary_verdict=verdict,
        after_holdings_dicts=after_dicts,
    )
