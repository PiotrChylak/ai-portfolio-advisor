"""
Zadanie wsadowe Google Cloud Run Job (uruchamiane przez Cloud Scheduler o 08:00 i 20:00 Europe/Warsaw).

Architektura bezkosztowa (0 zł / miesiąc w Google Cloud Free Tier):
1. Pobiera listę trwałych profili z Cloud Storage (`profiles/_registry.json`).
2. Sprawdza, które profile mają zapisany poprawny e-mail odbiorcy ORAZ włączony harmonogram
   pasujący do bieżącego okna (`morning` 08:00 / `evening` 20:00 / `both`), a także czy nie wysłano
   im już raportu w ostatnich 4 godzinach (ochrona idempotentności przed dublowaniem).
3. Jeśli 0 profili spełnia warunki — kończy natychmiast (~1 s, 0 zapytań rynkowych i 0 tokenów AI).
4. Jeśli są subskrybenci:
   - Wykonuje JEDNĄ wspólną ekstrakcję danych rynkowych (Binance/CoinGecko OHLCV, RSS, social,
     Fear & Greed, oficjalny GPR) oraz JEDNO skanowanie szerokiego rynku Okazji.
   - Dla każdego subskrybenta uruchamia dokładnie ten sam silnik `BrainAgent` na jego własnym
     portfelu (demo lub Web3), własnych `Regułach decyzji` i preferowanym silniku NLP
     (`FinBERT + Gemini` z współdzielonym cache w RAM i SQLite).
   - Wysyła spersonalizowany raport Executive Digest HTML/TXT przez SMTP, archiwizuje go w bazie
     profilu i atomowo wysyła zaktualizowaną bazę z powrotem do Google Cloud Storage.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
import os
import re
import sys
import tempfile
from typing import Any

from agents.brain import BrainAgent
from agents.scraper import ScraperAgent
from config import (
    DEFAULT_WALLET_ADDRESS,
    HISTORICAL_DAYS_DEFAULT,
    MARKET_WATCHLIST,
    NLP_PROVIDER,
    SAFE_HAVEN_ASSETS,
    SHARED_CACHE_DB_PATH,
    get_gemini_api_key,
)
from core.models import Recommendation
from database.cloud_profiles import CloudProfileManager, get_profile_manager
from database.db_manager import DatabaseManager
from modules.cognitive import CognitiveAnalyzer, build_sentiment_provider
from modules.notifier import NotificationManager
from modules.opportunity_scanner import MarketOpportunity, scan_market_opportunities
from wallet.connector import detect_wallet_chain


VALID_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _get_warsaw_tz():
    try:
        from zoneinfo import ZoneInfo

        return ZoneInfo("Europe/Warsaw")
    except Exception:
        # Bezpieczny fallback na Windows bez pakietu tzdata (CET UTC+1)
        return timezone(timedelta(hours=1))


def resolve_report_slot(slot: str = "auto", now_utc: datetime | None = None) -> str:
    """Wyznacza okno raportowe ('morning' lub 'evening') na podstawie czasu polskiego."""
    clean = (slot or "auto").strip().lower()
    if clean in {"morning", "evening"}:
        return clean
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    local_dt = ref.astimezone(_get_warsaw_tz())
    return "morning" if local_dt.hour < 14 else "evening"


def schedule_matches_slot(schedule: str, slot: str) -> bool:
    s = (schedule or "off").strip().lower()
    return s == "both" or s == slot


def _mask_email(addr: str) -> str:
    if "@" not in addr:
        return "***"
    local, domain = addr.split("@", 1)
    head = local[:2] if len(local) >= 2 else local[:1]
    return f"{head}***@{domain}"


def _has_recent_scheduled_send(
    db: DatabaseManager,
    min_gap_hours: float = 4.0,
    now_utc: datetime | None = None,
) -> bool:
    """Chroni przed wysłaniem duplikatu tego samego raportu przy ponowieniu wywołania (retry)."""
    ref = now_utc or datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)
    for rep in db.get_reports(limit=10):
        if str(rep.get("report_type") or "").upper() != "SCHEDULED":
            continue
        status = str(rep.get("delivery_status") or "")
        if not status.startswith("SENT"):
            continue
        ts_raw = str(rep.get("created_at") or "").strip()
        if not ts_raw:
            continue
        try:
            dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if (ref - dt).total_seconds() < float(min_gap_hours) * 3600.0:
                return True
        except Exception:
            continue
    return False


def _load_user_wallet_entries(db: DatabaseManager) -> list[dict[str, Any]] | None:
    saved = db.get_setting("wallet_entries", None)
    if not isinstance(saved, list):
        return None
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
    return cleaned or None


def _extract_subscriber_config(db: DatabaseManager) -> dict[str, Any]:
    """Odczytuje dokładnie te same ustawienia profilu, z których korzysta interfejs Streamlit."""
    use_demo = bool(db.get_setting("use_demo_wallet", True))
    wallet_entries = _load_user_wallet_entries(db)
    wallet_address = str(db.get_setting("wallet_address", DEFAULT_WALLET_ADDRESS) or DEFAULT_WALLET_ADDRESS).strip()
    if wallet_entries:
        wallet_address = wallet_entries[0]["address"]

    valid_nlp = {"finbert_gemini", "auto", "finbert", "gemini", "lexicon"}
    default_nlp = NLP_PROVIDER if NLP_PROVIDER in valid_nlp else "finbert_gemini"
    nlp_mode = str(db.get_setting("nlp_mode", default_nlp) or default_nlp).strip().lower()
    if nlp_mode not in valid_nlp:
        nlp_mode = default_nlp

    has_gemini_key = bool(get_gemini_api_key())
    saved_use_llm = db.get_setting("use_llm_rationale", has_gemini_key)
    use_llm_rationale = bool(saved_use_llm) and has_gemini_key

    extra_ids: list[str] = []
    custom_demo = db.get_setting("custom_demo_holdings", None)
    if isinstance(custom_demo, list):
        for item in custom_demo:
            if isinstance(item, dict) and item.get("coingecko_id"):
                extra_ids.append(str(item["coingecko_id"]).strip())
    extra_ids.extend(db.get_active_watchlist())
    extra_ids.extend([p["coingecko_id"] for p in db.get_paper_positions() if p.get("coingecko_id")])

    return {
        "use_demo_wallet": use_demo,
        "wallet_entries": wallet_entries,
        "wallet_address": wallet_address,
        "nlp_mode": nlp_mode,
        "use_llm_rationale": use_llm_rationale,
        "extra_asset_ids": list(dict.fromkeys([c for c in extra_ids if c])),
    }


def _personalize_opportunities(
    base_opps: list[MarketOpportunity],
    portfolio_ids: set[str],
    watchlist_ids: set[str],
    recommendations: list[Recommendation],
) -> list[MarketOpportunity]:
    """Taguje wspólną listę okazji pod konkretny portfel i rekomendacje subskrybenta (0 zapytań sieciowych)."""
    rec_by_id = {r.coingecko_id: r for r in recommendations}
    out: list[MarketOpportunity] = []
    for opp in base_opps:
        rec = rec_by_id.get(opp.coingecko_id)
        out.append(
            replace(
                opp,
                in_portfolio=opp.coingecko_id in portfolio_ids,
                in_watchlist=opp.coingecko_id in watchlist_ids,
                portfolio_action=rec.action if rec is not None else "",
            )
        )
    return out


def run_scheduled_reports_job(
    slot: str = "auto",
    *,
    dry_run: bool = False,
    offline_mode: bool = False,
    historical_days: int = HISTORICAL_DAYS_DEFAULT,
    force: bool = False,
    min_gap_hours: float = 4.0,
    profile_manager: CloudProfileManager | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """
    Główny przebieg Cloud Run Job dla cyklicznych raportów 08:00 / 20:00.
    Zwraca strukturalne podsumowanie wykonania (gotowe do logów Cloud Logging i testów).
    """
    active_slot = resolve_report_slot(slot=slot, now_utc=now_utc)
    mgr = profile_manager or get_profile_manager()
    mgr.bootstrap_shared_cache(SHARED_CACHE_DB_PATH)

    profiles = mgr.list_registered_profiles()
    summary: dict[str, Any] = {
        "slot": active_slot,
        "dry_run": bool(dry_run),
        "offline_mode": bool(offline_mode),
        "backend": mgr.backend_name,
        "profiles_total": len(profiles),
        "eligible": 0,
        "sent": 0,
        "archived_only": 0,
        "skipped": [],
        "errors": [],
        "extraction_calls": 0,
        "details": [],
    }

    if not profiles:
        return summary

    with tempfile.TemporaryDirectory(prefix="cloud_report_job_") as tmpdir:
        # Faza 1: szybka filtracja subskrybentów bez żadnych wywołań sieciowych rynku/AI
        subscribers: list[dict[str, Any]] = []
        union_asset_ids: list[str] = list(dict.fromkeys(list(MARKET_WATCHLIST) + list(SAFE_HAVEN_ASSETS)))

        for prof in profiles:
            pid = prof["profile_id"]
            uname = prof["username"]
            local_db_path = os.path.join(tmpdir, f"profile_{pid}.db")
            try:
                downloaded = mgr.download_profile_to_path(pid, local_db_path)
            except Exception as exc:
                summary["errors"].append({"username": uname, "stage": "download", "error": str(exc)[:180]})
                continue
            if not downloaded or not os.path.exists(local_db_path):
                summary["skipped"].append({"username": uname, "reason": "no_db_yet"})
                continue

            user_db = DatabaseManager(db_path=local_db_path)
            user_db._sync_enabled = False
            email_cfg = user_db.get_setting("email_config", {})
            if not isinstance(email_cfg, dict):
                email_cfg = {}

            recipient = str(email_cfg.get("recipient") or "").strip()
            schedule = str(email_cfg.get("auto_report_schedule") or "off").strip().lower()
            if not schedule_matches_slot(schedule, active_slot):
                summary["skipped"].append({"username": uname, "reason": f"schedule_{schedule}"})
                continue
            if not VALID_EMAIL_RE.match(recipient):
                summary["skipped"].append({"username": uname, "reason": "invalid_or_empty_email"})
                continue
            if not force and _has_recent_scheduled_send(user_db, min_gap_hours=min_gap_hours, now_utc=now_utc):
                summary["skipped"].append({"username": uname, "reason": "already_sent_recently"})
                continue

            cfg = _extract_subscriber_config(user_db)
            for cid in cfg["extra_asset_ids"]:
                if cid not in union_asset_ids:
                    union_asset_ids.append(cid)

            subscribers.append(
                {
                    "profile_id": pid,
                    "username": uname,
                    "db_path": local_db_path,
                    "recipient": recipient,
                    "schedule": schedule,
                    **cfg,
                }
            )

        summary["eligible"] = len(subscribers)
        if not subscribers:
            return summary

        # Faza 2: JEDNA wspólna ekstrakcja rynku, wiadomości, makro oraz szerokiego skanera Okazji
        shared_db_path = os.path.join(tmpdir, "shared_extraction.db")
        shared_db = DatabaseManager(db_path=shared_db_path)
        shared_db._sync_enabled = False
        scraper = ScraperAgent(db=shared_db, offline_mode=offline_mode)
        extracted = scraper.run_extraction(
            extra_asset_ids=union_asset_ids,
            historical_days=historical_days,
            fetch_history_for_all=True,
        )
        summary["extraction_calls"] = 1

        price_histories = {
            cid: shared_db.get_price_history(cid, limit_days=historical_days)
            for cid in union_asset_ids
        }
        prefetched_extraction: dict[str, Any] = {
            "market_snapshots": extracted["market_snapshots"],
            "macro_snapshot": extracted["macro_snapshot"],
            "raw_news": extracted["raw_news"],
            "fg_rows": extracted.get("fg_rows", []),
            "gpr_rows": extracted.get("gpr_rows", []),
            "market_source": extracted.get("market_source", "unknown"),
            "price_histories": price_histories,
        }

        try:
            # Zapisz ocenione newsy do shared_db, aby skaner Okazji uwzględniał świeży sentyment NLP/GPR
            # (oraz wstępnie ogrzał współdzielony cache FinBERT/Gemini dla wszystkich subskrybentów)
            primary_nlp_mode = subscribers[0]["nlp_mode"]
            shared_cog = CognitiveAnalyzer(
                sentiment_provider=build_sentiment_provider(
                    mode=primary_nlp_mode,
                    offline_mode=offline_mode,
                )
            )
            shared_news_copy = [replace(it) for it in extracted["raw_news"]]
            shared_db.save_news_items(shared_cog.score_news_batch(shared_news_copy, extracted["macro_snapshot"]))
        except Exception:
            pass

        try:
            base_opportunities, _ = scan_market_opportunities(
                db=shared_db,
                macro=extracted["macro_snapshot"],
                offline_mode=offline_mode,
                max_assets=32,
            )
        except Exception:
            base_opportunities = []

        # Faza 3: Spersonalizowany przebieg BrainAgent + wysyłka + atomowy zapis do GCS dla każdego subskrybenta
        for sub in subscribers:
            uname = sub["username"]
            try:
                user_db = DatabaseManager(db_path=sub["db_path"])
                user_db._sync_enabled = False

                brain = BrainAgent(
                    db=user_db,
                    nlp_mode=sub["nlp_mode"],
                    use_llm_rationale=sub["use_llm_rationale"],
                    offline_mode=offline_mode,
                )
                cycle = brain.run_full_cycle(
                    wallet_address=sub["wallet_address"],
                    use_demo_wallet=sub["use_demo_wallet"],
                    historical_days=historical_days,
                    dispatch_external_alerts=False,
                    wallet_entries=sub["wallet_entries"],
                    prefetched_extraction=prefetched_extraction,
                )

                port_ids = {h.coingecko_id for h in cycle.holdings if not h.is_stablecoin}
                wl_ids = set(user_db.get_active_watchlist())
                user_opps = _personalize_opportunities(
                    base_opportunities,
                    portfolio_ids=port_ids,
                    watchlist_ids=wl_ids,
                    recommendations=cycle.recommendations,
                )

                notifier = NotificationManager(db=user_db, recipient_override=sub["recipient"])
                info = notifier.generate_and_dispatch_report(
                    portfolio_risk=cycle.portfolio_risk,
                    macro=cycle.macro_snapshot,
                    recommendations=cycle.recommendations,
                    alerts=cycle.new_alerts,
                    report_type="SCHEDULED",
                    send_external=(not dry_run),
                    ai_summary=cycle.portfolio_ai_summary,
                    opportunities=user_opps,
                    holdings=cycle.holdings,
                    technical_signals=cycle.technical_signals,
                    position_risk_rules=user_db.get_setting("position_risk_rules", None),
                )

                synced, sync_info = mgr.sync_db_path(sub["db_path"])
                if info["delivery_status"] == "SENT":
                    summary["sent"] += 1
                else:
                    summary["archived_only"] += 1

                summary["details"].append(
                    {
                        "username": uname,
                        "recipient_masked": _mask_email(sub["recipient"]),
                        "report_id": info["report_id"],
                        "delivery_status": info["delivery_status"],
                        "nlp_engine": cycle.nlp_engine,
                        "rationale_engine": cycle.rationale_engine,
                        "synced": bool(synced),
                        "sync_info": sync_info if not synced else "ok",
                    }
                )
            except Exception as exc:
                summary["errors"].append({"username": uname, "stage": "run_and_send", "error": str(exc)[:220]})

    # Faza 4: Synchroniczny zapis współdzielonego cache Gemini/SMTP przed wyjściem kontenera
    mgr.flush_shared_cache_sync(SHARED_CACHE_DB_PATH)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Cloud Run Job: cykliczne raporty e-mail Executive Digest (08:00 / 20:00 Europe/Warsaw)."
    )
    parser.add_argument(
        "--slot",
        choices=["auto", "morning", "evening"],
        default="auto",
        help="Okno raportowe (domyślnie auto wg czasu polskiego Europe/Warsaw).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generuje i archiwizuje raporty bez faktycznej wysyłki przez SMTP.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Wymusza tryb offline (do lokalnych testów bez sieci).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignoruje 4-godzinną blokadę idempotentności (do ręcznych testów).",
    )
    parser.add_argument(
        "--historical-days",
        type=int,
        default=HISTORICAL_DAYS_DEFAULT,
        help=f"Liczba dni historii cen do obliczeń (domyślnie {HISTORICAL_DAYS_DEFAULT}).",
    )
    args = parser.parse_args(argv)

    result = run_scheduled_reports_job(
        slot=args.slot,
        dry_run=args.dry_run,
        offline_mode=args.offline,
        historical_days=args.historical_days,
        force=args.force,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    # Zwróć kod błędu wyłącznie gdy WSZYSCY subskrybenci zakończyli się błędem
    if result["eligible"] > 0 and result["sent"] == 0 and result["archived_only"] == 0 and result["errors"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
