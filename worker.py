"""
Proces pracujący w tle 24/7 (Background Worker) – Rozdz. 2.1 i 2.4.
Uruchamia cykliczną ekstrakcję oraz analizę wieloagentową (alerty asynchroniczne)
oraz wysyła harmonogramowe raporty zbiorcze o wyznaczonych porach (domyślnie 08:00 i 20:00).

Przykłady użycia:
  python worker.py --once              # Pojedynczy cykl analizy
  python worker.py --once --report     # Pojedynczy cykl + wygenerowanie raportu zbiorczego
  python worker.py --daemon            # Tryb ciągły 24/7 (pod serwer dedykowany)
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime

import schedule

from agents.brain import BrainAgent
from config import DEFAULT_WALLET_ADDRESS, REPORT_TIMES, SCRAPER_INTERVAL_MINUTES
from database.db_manager import DatabaseManager
from modules.opportunity_scanner import scan_market_opportunities


def run_monitoring_job(
    wallet_address: str,
    use_demo_wallet: bool,
    nlp_mode: str,
    offline: bool,
    send_report: bool = False,
    report_type: str = "SCHEDULED",
) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] Start cyklu systemu wieloagentowego (wallet={wallet_address[:10]}..., nlp={nlp_mode})...")
    db = DatabaseManager()
    brain = BrainAgent(db=db, nlp_mode=nlp_mode, offline_mode=offline)
    result = brain.run_full_cycle(
        wallet_address=wallet_address,
        use_demo_wallet=use_demo_wallet,
        dispatch_external_alerts=True,
    )
    print(
        f"[{ts}] Zakończono cykl: wartość portfela=${result.portfolio_risk.total_value_usd:,.2f}, "
        f"VaR95={result.portfolio_risk.var_95_daily_pct:.2f}%, "
        f"GPR={result.macro_snapshot.gpr_value:.1f}, "
        f"rekomendacje={len(result.recommendations)}, nowe_alerty={len(result.new_alerts)}"
    )

    if send_report:
        try:
            port_ids = {h.coingecko_id for h in result.holdings if not h.is_stablecoin}
            market_opps, _ = scan_market_opportunities(
                db=db,
                macro=result.macro_snapshot,
                portfolio_ids=port_ids,
                recommendations=result.recommendations,
                offline_mode=offline,
                max_assets=32,
            )
        except Exception:
            market_opps = None
        report_info = brain.notifier.generate_and_dispatch_report(
            portfolio_risk=result.portfolio_risk,
            macro=result.macro_snapshot,
            recommendations=result.recommendations,
            alerts=result.new_alerts,
            report_type=report_type,
            send_external=True,
            ai_summary=result.portfolio_ai_summary,
            opportunities=market_opps,
            holdings=result.holdings,
            technical_signals=result.technical_signals,
            position_risk_rules=db.get_setting("position_risk_rules", None),
        )
        print(f"[{ts}] Raport #{report_info['report_id']} ({report_info['delivery_status']}): {report_info['subject']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Background Worker dla Systemu Wieloagentowego AI.")
    parser.add_argument("--once", action="store_true", help="Uruchom pojedynczy cykl i zakończ.")
    parser.add_argument("--daemon", action="store_true", help="Uruchom ciągły harmonogram 24/7.")
    parser.add_argument("--report", action="store_true", help="Wygeneruj również raport zbiorczy (z --once).")
    parser.add_argument("--wallet", default=DEFAULT_WALLET_ADDRESS, help="Publiczny adres portfela (read-only).")
    parser.add_argument("--onchain", action="store_true", help="Użyj odczytu on-chain Web3 zamiast portfela demo.")
    parser.add_argument("--nlp", default="auto", choices=["auto", "finbert_gemini", "lexicon", "finbert", "gemini"], help="Silnik NLP.")
    parser.add_argument("--offline", action="store_true", help="Wymuś tryb offline (cache/dane syntetyczne).")
    args = parser.parse_args(argv)

    use_demo = not args.onchain

    if args.once or not args.daemon:
        run_monitoring_job(
            wallet_address=args.wallet,
            use_demo_wallet=use_demo,
            nlp_mode=args.nlp,
            offline=args.offline,
            send_report=args.report,
            report_type="MANUAL",
        )
        return 0

    print(
        f"Uruchamianie workera 24/7: analiza co {SCRAPER_INTERVAL_MINUTES} min, "
        f"raporty harmonogramowe o {REPORT_TIMES}."
    )
    # Pierwszy cykl od razu po starcie
    run_monitoring_job(args.wallet, use_demo, args.nlp, args.offline, send_report=False)

    schedule.every(SCRAPER_INTERVAL_MINUTES).minutes.do(
        run_monitoring_job, args.wallet, use_demo, args.nlp, args.offline, False, "SCHEDULED"
    )
    for t_str in REPORT_TIMES:
        schedule.every().day.at(t_str).do(
            run_monitoring_job, args.wallet, use_demo, args.nlp, args.offline, True, "SCHEDULED"
        )

    try:
        while True:
            schedule.run_pending()
            time.sleep(15)
    except KeyboardInterrupt:
        print("Zatrzymano worker na żądanie użytkownika.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
