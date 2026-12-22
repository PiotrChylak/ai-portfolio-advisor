"""
Wielosieciowy konektor portfeli Read-Only z automatycznym rozpoznawaniem sieci:
- EVM Auto (0x...): równolegle skanuje Ethereum, Arbitrum, Polygon, Base, Optimism i BNB Smart Chain,
  automatycznie wykrywając wszystkie sieci, na których adres posiada środki (ETH/POL/BNB + ERC-20/BEP-20),
- Bitcoin (bc1... / 1... / 3... zweryfikowane Base58Check): Blockstream + Mempool.space,
- Solana (32-bajtowy klucz Base58): publiczne RPC Solana (SOL + główne tokeny SPL),
- Tron (T... Base58Check 0x41): TronGrid (TRX + TRC-20 USDT/USDC),
- Litecoin (ltc1... / L... / M...): Litecoinspace (LTC),
- XRP Ledger (r...): publiczne RPC Ripple (XRP),
- Cardano (addr1...): Koios REST API (ADA),
- Dogecoin (D... Base58Check 0x1e): BlockCypher (DOGE).

Wyłącznie odczyt publicznych sald (zero kluczy prywatnych, zero podpisywania transakcji).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import re
from typing import Any

import requests
from web3 import Web3

from config import DEFAULT_WALLET_ADDRESS, ETH_RPC_URL, WEB3_NETWORKS
from wallet.btc_hd import derive_btc_addresses, is_private_extended_key, parse_extended_pubkey
from wallet.token_mapper import (
    ERC20_TOKEN_MAP,
    MINIMAL_ERC20_ABI,
    MULTICHAIN_ERC20_MAP,
    SOLANA_SPL_TOKEN_MAP,
    TRON_TRC20_TOKENS,
)


_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_MAP = {ch: idx for idx, ch in enumerate(_B58_ALPHABET)}
_BECH32_CHARSET = set("qpzry9x8gf2tvdw0s3jn54khce6mua7l")

SUPPORTED_CHAIN_LABELS: dict[str, str] = {
    "auto": "Auto — wykryj sieć",
    "evm_auto": "EVM Auto (ETH / ARB / POL / Base / OP / BSC)",
    "ethereum": "Ethereum Mainnet",
    "arbitrum": "Arbitrum One (L2)",
    "polygon": "Polygon PoS (L2)",
    "base": "Base (L2)",
    "optimism": "Optimism (L2)",
    "bsc": "BNB Smart Chain",
    "bitcoin": "Bitcoin (BTC)",
    "bitcoin_hd": "Bitcoin HD (zpub / ypub / xpub)",
    "solana": "Solana (SOL + SPL)",
    "tron": "Tron (TRX + TRC-20)",
    "litecoin": "Litecoin (LTC)",
    "xrp": "XRP Ledger (XRP)",
    "cardano": "Cardano (ADA)",
    "dogecoin": "Dogecoin (DOGE)",
}

CHAIN_SHORT_BADGES: dict[str, str] = {
    "evm_auto": "EVM Auto",
    "ethereum": "ETH",
    "arbitrum": "ARB",
    "polygon": "POL",
    "base": "BASE",
    "optimism": "OP",
    "bsc": "BSC",
    "bitcoin": "BTC",
    "bitcoin_hd": "BTC HD",
    "solana": "SOL",
    "tron": "TRX",
    "litecoin": "LTC",
    "xrp": "XRP",
    "cardano": "ADA",
    "dogecoin": "DOGE",
    "unknown": "?",
}


def _b58_decode(s: str) -> bytes | None:
    """Dekoduje ciąg Base58 na surowe bajty (z zachowaniem wiodących zer)."""
    if not s:
        return None
    num = 0
    for ch in s:
        v = _B58_MAP.get(ch)
        if v is None:
            return None
        num = num * 58 + v
    raw = num.to_bytes((num.bit_length() + 7) // 8, "big") if num > 0 else b""
    pad = 0
    for ch in s:
        if ch == "1":
            pad += 1
        else:
            break
    return b"\x00" * pad + raw


def _b58check_version(s: str) -> int | None:
    """Jeśli adres ma poprawną 25-bajtową sumę kontrolną Base58Check, zwraca bajt wersji (0..255)."""
    raw = _b58_decode(s)
    if raw is None or len(raw) != 25:
        return None
    payload, chk = raw[:-4], raw[-4:]
    digest = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    if digest != chk:
        return None
    return payload[0]


def detect_wallet_chain(address: str) -> dict[str, Any]:
    """
    Automatycznie wykrywa blockchain / rodzinę sieci po formacie i kryptograficznej sumie kontrolnej adresu.
    Zwraca słownik: {valid, chain, label, badge, normalized, reason}.
    """
    addr = (address or "").strip()
    if not addr or any(ch.isspace() for ch in addr):
        return {
            "valid": False,
            "chain": "unknown",
            "label": "Nieprawidłowy adres",
            "badge": "?",
            "normalized": addr,
            "reason": "Adres jest pusty lub zawiera spacje.",
        }

    # 0. Ochrona bezpieczeństwa: jawna blokada kluczy prywatnych xprv/yprv/zprv
    if is_private_extended_key(addr):
        return {
            "valid": False,
            "chain": "unknown",
            "label": "ZABLOKOWANO: klucz prywatny!",
            "badge": "STOP",
            "normalized": "",
            "reason": "Wykryto klucz prywatny (xprv/yprv/zprv)! NIGDY go nie wklejaj — użyj wyłącznie publicznego klucza zpub/ypub/xpub (Read-Only).",
        }

    # 0b. Bitcoin HD Extended Public Key (zpub / ypub / xpub — zsumuje wszystkie adresy odbiorcze i resztowe)
    hd_info = parse_extended_pubkey(addr)
    if hd_info is not None:
        kind = hd_info["kind"].upper()
        return {
            "valid": True,
            "chain": "bitcoin_hd",
            "label": f"Bitcoin HD ({kind} — wszystkie adresy odbiorcze i resztowe)",
            "badge": f"BTC {kind}",
            "normalized": addr,
            "reason": f"Publiczny klucz rozszerzony {kind} (Read-Only) — automatycznie skanuje adresy odbiorcze (0/i) i resztowe (1/i).",
        }

    # 1. EVM (Ethereum / Arbitrum / Polygon / Base / Optimism / BSC)
    if addr.startswith(("0x", "0X")) and len(addr) == 42 and re.fullmatch(r"0[xX][0-9a-fA-F]{40}", addr):
        try:
            norm = Web3.to_checksum_address(addr)
        except Exception:
            norm = addr
        return {
            "valid": True,
            "chain": "evm_auto",
            "label": SUPPORTED_CHAIN_LABELS["evm_auto"],
            "badge": "EVM Auto",
            "normalized": norm,
            "reason": "Format 0x (40 znaków hex) — automatyczne skanowanie wszystkich sieci EVM.",
        }

    low = addr.lower()

    # 2. Bitcoin Bech32 / Taproot (bc1q... / bc1p...)
    if low.startswith("bc1") and 42 <= len(low) <= 62 and set(low[3:]).issubset(_BECH32_CHARSET):
        return {
            "valid": True,
            "chain": "bitcoin",
            "label": SUPPORTED_CHAIN_LABELS["bitcoin"],
            "badge": "BTC",
            "normalized": low,
            "reason": "Bitcoin SegWit / Taproot (Bech32).",
        }

    # 3. Litecoin Bech32 (ltc1...)
    if low.startswith("ltc1") and 43 <= len(low) <= 63 and set(low[4:]).issubset(_BECH32_CHARSET):
        return {
            "valid": True,
            "chain": "litecoin",
            "label": SUPPORTED_CHAIN_LABELS["litecoin"],
            "badge": "LTC",
            "normalized": low,
            "reason": "Litecoin SegWit (Bech32).",
        }

    # 4. Cardano Shelley (addr1...)
    if low.startswith("addr1") and 50 <= len(low) <= 120 and set(low[5:]).issubset(_BECH32_CHARSET):
        return {
            "valid": True,
            "chain": "cardano",
            "label": SUPPORTED_CHAIN_LABELS["cardano"],
            "badge": "ADA",
            "normalized": low,
            "reason": "Cardano Shelley (Bech32).",
        }

    # 5. Kryptograficzny Base58Check (jednoznacznie rozróżnia BTC, Tron, Litecoin i Dogecoin!)
    ver = _b58check_version(addr)
    if ver is not None:
        if ver in {0x00, 0x05}:
            return {
                "valid": True,
                "chain": "bitcoin",
                "label": SUPPORTED_CHAIN_LABELS["bitcoin"],
                "badge": "BTC",
                "normalized": addr,
                "reason": "Bitcoin Legacy / P2SH (zweryfikowana suma kontrolna Base58Check).",
            }
        if ver == 0x41:
            return {
                "valid": True,
                "chain": "tron",
                "label": SUPPORTED_CHAIN_LABELS["tron"],
                "badge": "TRX",
                "normalized": addr,
                "reason": "Tron Mainnet (zweryfikowany prefiks 0x41).",
            }
        if ver in {0x30, 0x32}:
            return {
                "valid": True,
                "chain": "litecoin",
                "label": SUPPORTED_CHAIN_LABELS["litecoin"],
                "badge": "LTC",
                "normalized": addr,
                "reason": "Litecoin (zweryfikowana suma kontrolna Base58Check).",
            }
        if ver in {0x1E, 0x16}:
            return {
                "valid": True,
                "chain": "dogecoin",
                "label": SUPPORTED_CHAIN_LABELS["dogecoin"],
                "badge": "DOGE",
                "normalized": addr,
                "reason": "Dogecoin (zweryfikowana suma kontrolna Base58Check).",
            }

    # 6. XRP Ledger (r..., 25–35 znaków Base58)
    if addr.startswith("r") and 25 <= len(addr) <= 35 and all(ch in _B58_MAP for ch in addr):
        return {
            "valid": True,
            "chain": "xrp",
            "label": SUPPORTED_CHAIN_LABELS["xrp"],
            "badge": "XRP",
            "normalized": addr,
            "reason": "Format konta XRP Ledger (r...).",
        }

    # 7. Solana (32-bajtowy klucz publiczny Ed25519 w Base58, zwykle 32–44 znaki)
    if 32 <= len(addr) <= 44:
        decoded = _b58_decode(addr)
        if decoded is not None and len(decoded) == 32:
            return {
                "valid": True,
                "chain": "solana",
                "label": SUPPORTED_CHAIN_LABELS["solana"],
                "badge": "SOL",
                "normalized": addr,
                "reason": "32-bajtowy klucz publiczny Ed25519 (Solana).",
            }

    return {
        "valid": False,
        "chain": "unknown",
        "label": "Nierozpoznany format adresu",
        "badge": "?",
        "normalized": addr,
        "reason": "Obsługiwane formaty: 0x... (EVM), bc1/1/3... (BTC), Solana, T... (Tron), ltc1/L/M (LTC), r... (XRP), addr1... (ADA), D... (DOGE).",
    }


def parse_wallet_input_lines(raw_text: str) -> list[str]:
    """Rozbija wklejony tekst (jeden lub wiele adresów w liniach / po przecinkach) na unikalną listę adresów."""
    if not raw_text:
        return []
    parts = re.split(r"[\r\n,;]+", raw_text)
    out: list[str] = []
    seen: set[str] = set()
    for p in parts:
        cleaned = p.strip()
        if not cleaned:
            continue
        key = cleaned.lower() if cleaned.lower().startswith(("0x", "bc1", "ltc1", "addr1")) else cleaned
        if key not in seen:
            seen.add(key)
            out.append(cleaned)
    return out


def shorten_address(addr: str, head: int = 6, tail: int = 4) -> str:
    s = (addr or "").strip()
    if len(s) <= head + tail + 2:
        return s
    return f"{s[:head]}…{s[-tail:]}"


class WalletConnector:
    """
    Obsługuje połączenie read-only z pojedynczym adresem lub listą portfeli Multi-Chain
    (EVM Auto: Ethereum/Arbitrum/Polygon/Base/Optimism/BSC + Bitcoin, Solana, Tron, Litecoin, XRP, Cardano, Dogecoin).
    """

    def __init__(self, rpc_url: str = ETH_RPC_URL, timeout: int = 7, network: str = "ethereum"):
        self.network = network if network in WEB3_NETWORKS else "ethereum"
        net_cfg = WEB3_NETWORKS[self.network]
        self.rpc_urls = net_cfg["rpcs"] if rpc_url == ETH_RPC_URL else [rpc_url] + net_cfg["rpcs"]
        self.rpc_url = self.rpc_urls[0]
        self.timeout = timeout
        self.last_status_message = ""
        self.last_wallet_reports: list[dict[str, Any]] = []
        self.last_active_chains: list[str] = []
        self.w3 = self._build_web3(self.rpc_url, timeout)

    @staticmethod
    def _build_web3(rpc_url: str, timeout: int) -> Web3:
        return Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": timeout}))

    def is_connected(self) -> bool:
        try:
            return bool(self.w3.is_connected())
        except Exception:
            return False

    def ensure_connection(self) -> bool:
        """Próbuje połączyć się z głównym RPC wybranej sieci, a w razie awarii przełącza na zapasowe węzły."""
        if self.is_connected():
            return True
        for fallback_url in self.rpc_urls:
            if fallback_url == self.rpc_url:
                continue
            candidate = self._build_web3(fallback_url, self.timeout)
            try:
                if candidate.is_connected():
                    self.w3 = candidate
                    self.rpc_url = fallback_url
                    return True
            except Exception:
                continue
        return False

    def validate_address(self, address: str) -> bool:
        """Waliduje dowolny obsługiwany adres (EVM, BTC, SOL, TRX, LTC, XRP, ADA, DOGE)."""
        return bool(detect_wallet_chain(address)["valid"])

    # ------------------------------------------------------------------
    # Skanery poszczególnych sieci (100% Read-Only)
    # ------------------------------------------------------------------
    def _scan_single_evm_network(self, checksum_addr: str, net_key: str) -> tuple[str, list[dict], str | None]:
        """Skanuje jedną sieć EVM (saldo natywne + popularne tokeny ERC-20/BEP-20)."""
        net_cfg = WEB3_NETWORKS[net_key]
        token_map = MULTICHAIN_ERC20_MAP.get(net_key, ERC20_TOKEN_MAP)
        w3_conn: Web3 | None = None

        for rpc in net_cfg["rpcs"]:
            cand = self._build_web3(rpc, min(self.timeout, 6))
            try:
                if cand.is_connected():
                    w3_conn = cand
                    break
            except Exception:
                continue

        if w3_conn is None:
            return net_key, [], f"brak połączenia RPC ({net_cfg['label']})"

        found: list[dict] = []
        try:
            native_wei = w3_conn.eth.get_balance(checksum_addr)
            native_bal = float(w3_conn.from_wei(native_wei, "ether"))
            if native_bal > 0.00001:
                found.append(
                    {
                        "symbol": net_cfg["native_symbol"],
                        "balance": round(native_bal, 6),
                        "coingecko_id": net_cfg["native_coingecko_id"],
                        "is_stablecoin": False,
                        "network": net_cfg["label"],
                    }
                )
        except Exception as exc:
            return net_key, [], str(exc)

        for symbol, info in token_map.items():
            try:
                c_addr = w3_conn.to_checksum_address(info["address"])
                contract = w3_conn.eth.contract(address=c_addr, abi=MINIMAL_ERC20_ABI)
                raw_bal = contract.functions.balanceOf(checksum_addr).call()
                bal = raw_bal / (10 ** info["decimals"])
                if bal > 0.0001:
                    found.append(
                        {
                            "symbol": symbol,
                            "balance": round(bal, 4),
                            "coingecko_id": info["coingecko_id"],
                            "is_stablecoin": bool(info["is_stablecoin"]),
                            "network": net_cfg["label"],
                        }
                    )
            except Exception:
                continue

        return net_key, found, None

    def _scan_evm_auto(self, address: str, only_network: str | None = None) -> tuple[list[dict], list[str], str]:
        """Skanuje adres 0x... równolegle na wszystkich sieciach EVM (lub jednej wskazanej)."""
        checksum = Web3.to_checksum_address(address.strip())
        target_nets = [only_network] if (only_network and only_network in WEB3_NETWORKS) else list(WEB3_NETWORKS.keys())
        all_found: list[dict] = []
        active_nets: list[str] = []
        errors: list[str] = []

        with ThreadPoolExecutor(max_workers=min(6, len(target_nets))) as pool:
            futs = [pool.submit(self._scan_single_evm_network, checksum, nk) for nk in target_nets]
            for fut in as_completed(futs):
                nk, items, err = fut.result()
                if items:
                    all_found.extend(items)
                    active_nets.append(WEB3_NETWORKS[nk].get("short", nk.upper()))
                elif err:
                    errors.append(err)

        if all_found:
            return all_found, active_nets, f"Wykryto aktywa na: {', '.join(active_nets)}"
        if len(errors) == len(target_nets):
            return [], [], f"Błąd RPC ({errors[0][:70]})"
        return [], [], "Brak wykrytych sald na obsługiwanych sieciach EVM"

    def _query_btc_address_stats(self, address: str) -> tuple[int, int, str | None]:
        """Zwraca (saldo_satoshi, liczba_tx, błąd_lub_None) dla pojedynczego adresu BTC."""
        endpoints = [
            f"https://blockstream.info/api/address/{address}",
            f"https://mempool.space/api/address/{address}",
        ]
        last_err = ""
        for url in endpoints:
            try:
                resp = requests.get(url, headers={"User-Agent": "AI-Portfolio-Agent/1.0"}, timeout=self.timeout)
                if resp.status_code != 200:
                    last_err = f"HTTP {resp.status_code}"
                    continue
                data = resp.json()
                c_stats = data.get("chain_stats") or {}
                m_stats = data.get("mempool_stats") or {}
                tx_cnt = int(c_stats.get("tx_count", 0)) + int(m_stats.get("tx_count", 0))
                sat = (
                    int(c_stats.get("funded_txo_sum", 0))
                    - int(c_stats.get("spent_txo_sum", 0))
                    + int(m_stats.get("funded_txo_sum", 0))
                    - int(m_stats.get("spent_txo_sum", 0))
                )
                return max(0, sat), tx_cnt, None
            except Exception as exc:
                last_err = str(exc)
        return 0, 0, last_err or "brak odpowiedzi"

    def _scan_bitcoin(self, address: str) -> tuple[list[dict], list[str], str]:
        """Odczyt salda pojedynczego adresu BTC z Blockstream / Mempool.space."""
        sat, tx_cnt, err = self._query_btc_address_stats(address)
        if err is not None:
            return [], [], f"Błąd odczytu BTC ({err[:70]})"
        btc_bal = sat / 1e8
        if btc_bal > 0.000005:
            return (
                [{"symbol": "BTC", "balance": round(btc_bal, 6), "coingecko_id": "bitcoin", "is_stablecoin": False, "network": "Bitcoin"}],
                ["BTC"],
                f"Odczytano {btc_bal:.6f} BTC",
            )
        if tx_cnt > 0:
            return [], ["BTC"], "Saldo 0 BTC (adres był używany, ale środki przeniesiono na inny adres resztowy — wklej klucz zpub/ypub/xpub)."
        return [], ["BTC"], "Saldo 0 BTC na tym adresie (portfele HD generują nowy adres do każdej wpłaty — wklej klucz zpub/ypub/xpub, aby odczytać cały portfel)."

    def _scan_bitcoin_hd(self, ext_key: str, gap_limit: int = 8, max_per_branch: int = 50) -> tuple[list[dict], list[str], str]:
        """
        Skanuje cały portfel Bitcoin HD (zpub/ypub/xpub): wyprowadza kolejne adresy odbiorcze (0/i)
        oraz resztowe (1/i) z limitem luki (gap limit) i sumuje wszystkie aktywne UTXO.
        Dla kluczy xpub (często eksportowanych przez Ledger Live także dla SegWit) automatycznie
        sprawdza warianty bc1q / 3 / 1, jeśli domyślny nie ma transakcji.
        """
        parsed = parse_extended_pubkey(ext_key)
        if not parsed:
            return [], [], "Niepoprawny klucz rozszerzony zpub/ypub/xpub"

        addr_type = parsed["kind"]

        # Inteligentny wykrywacz typu skryptu dla kluczy xpub (np. eksport Ledger Live Native/Nested SegWit)
        if addr_type == "xpub":
            for probe_kind in ("zpub", "ypub", "xpub"):
                probe_addrs = derive_btc_addresses(ext_key, change=0, start_index=0, count=3, addr_type_override=probe_kind)
                with ThreadPoolExecutor(max_workers=len(probe_addrs)) as pool:
                    probe_res = list(pool.map(self._query_btc_address_stats, probe_addrs))
                if any(tx_c > 0 for _, tx_c, _ in probe_res):
                    addr_type = probe_kind
                    break

        total_sat = 0
        used_addrs = 0
        total_err = 0
        batch_size = 5

        for branch in (0, 1):  # 0 = odbiorcze (receive), 1 = resztowe (change)
            consecutive_unused = 0
            idx = 0
            while idx < max_per_branch and consecutive_unused < gap_limit:
                addrs = derive_btc_addresses(
                    ext_key,
                    change=branch,
                    start_index=idx,
                    count=min(batch_size, max_per_branch - idx),
                    addr_type_override=addr_type,
                )
                if not addrs:
                    break
                batch_results: list[tuple[int, int, str | None]] = [(0, 0, None)] * len(addrs)
                with ThreadPoolExecutor(max_workers=len(addrs)) as pool:
                    fut_map = {pool.submit(self._query_btc_address_stats, a): pos for pos, a in enumerate(addrs)}
                    for fut in as_completed(fut_map):
                        batch_results[fut_map[fut]] = fut.result()

                for sat, tx_cnt, err in batch_results:
                    if err is not None:
                        total_err += 1
                        consecutive_unused += 1
                    elif tx_cnt > 0:
                        used_addrs += 1
                        total_sat += sat
                        consecutive_unused = 0
                    else:
                        consecutive_unused += 1
                idx += len(addrs)
                if total_err >= 5 and used_addrs == 0:
                    return [], [], "Błąd odczytu eksploratora BTC (Blockstream/Mempool)"

        btc_bal = total_sat / 1e8
        kind_lbl = parsed["kind"].upper()
        if btc_bal > 0.000005:
            return (
                [{"symbol": "BTC", "balance": round(btc_bal, 6), "coingecko_id": "bitcoin", "is_stablecoin": False, "network": f"Bitcoin HD ({kind_lbl})"}],
                ["BTC"],
                f"Odczytano {btc_bal:.6f} BTC ({kind_lbl}, znaleziono {used_addrs} użytych adresów HD)",
            )
        return [], ["BTC"], f"Saldo 0 BTC dla klucza {kind_lbl} (użyte adresy: {used_addrs})"

    def _scan_solana(self, address: str) -> tuple[list[dict], list[str], str]:
        """Odczyt salda SOL oraz głównych tokenów SPL z publicznego RPC Solana."""
        rpcs = [
            "https://api.mainnet-beta.solana.com",
            "https://solana-rpc.publicnode.com",
        ]
        last_err = ""
        for rpc in rpcs:
            try:
                r_sol = requests.post(
                    rpc,
                    json={"jsonrpc": "2.0", "id": 1, "method": "getBalance", "params": [address]},
                    headers={"Content-Type": "application/json"},
                    timeout=self.timeout,
                )
                if r_sol.status_code != 200:
                    last_err = f"HTTP {r_sol.status_code}"
                    continue
                j_sol = r_sol.json()
                if "error" in j_sol:
                    last_err = str(j_sol["error"])
                    continue
                lamports = int((j_sol.get("result") or {}).get("value", 0))
                sol_bal = lamports / 1e9
                found: list[dict] = []
                if sol_bal > 0.0001:
                    found.append(
                        {"symbol": "SOL", "balance": round(sol_bal, 6), "coingecko_id": "solana", "is_stablecoin": False, "network": "Solana"}
                    )

                # Opcjonalny odczyt popularnych tokenów SPL (USDC, USDT, WBTC, ETH, RENDER, BONK, WIF)
                try:
                    r_spl = requests.post(
                        rpc,
                        json={
                            "jsonrpc": "2.0",
                            "id": 2,
                            "method": "getTokenAccountsByOwner",
                            "params": [
                                address,
                                {"programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"},
                                {"encoding": "jsonParsed"},
                            ],
                        },
                        headers={"Content-Type": "application/json"},
                        timeout=self.timeout,
                    )
                    if r_spl.status_code == 200:
                        accts = ((r_spl.json().get("result") or {}).get("value")) or []
                        for acc in accts:
                            info = (((acc.get("account") or {}).get("data") or {}).get("parsed") or {}).get("info") or {}
                            mint = str(info.get("mint") or "")
                            if mint not in SOLANA_SPL_TOKEN_MAP:
                                continue
                            ui_amt = float((info.get("tokenAmount") or {}).get("uiAmount") or 0.0)
                            if ui_amt > 0.0001:
                                meta = SOLANA_SPL_TOKEN_MAP[mint]
                                found.append(
                                    {
                                        "symbol": meta["symbol"],
                                        "balance": round(ui_amt, 4),
                                        "coingecko_id": meta["coingecko_id"],
                                        "is_stablecoin": bool(meta["is_stablecoin"]),
                                        "network": "Solana SPL",
                                    }
                                )
                except Exception:
                    pass

                if found:
                    return found, ["SOL"], f"Wykryto {len(found)} aktywów na Solana"
                return [], ["SOL"], "Saldo 0 SOL / SPL"
            except Exception as exc:
                last_err = str(exc)
        return [], [], f"Błąd odczytu Solana ({last_err[:70]})"

    def _scan_tron(self, address: str) -> tuple[list[dict], list[str], str]:
        """Odczyt salda TRX oraz TRC-20 (USDT/USDC) z publicznego API TronGrid."""
        try:
            resp = requests.get(
                f"https://api.trongrid.io/v1/accounts/{address}",
                headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], [], f"Błąd TronGrid (HTTP {resp.status_code})"
            rows = (resp.json() or {}).get("data") or []
            if not rows:
                return [], ["TRX"], "Brak aktywności na koncie Tron"
            acct = rows[0]
            found: list[dict] = []
            trx_bal = float(acct.get("balance", 0)) / 1e6
            if trx_bal > 0.01:
                found.append({"symbol": "TRX", "balance": round(trx_bal, 4), "coingecko_id": "tron", "is_stablecoin": False, "network": "Tron"})
            for trc_map in acct.get("trc20") or []:
                if not isinstance(trc_map, dict):
                    continue
                for contract_addr, raw_val in trc_map.items():
                    if contract_addr in TRON_TRC20_TOKENS:
                        meta = TRON_TRC20_TOKENS[contract_addr]
                        bal = float(raw_val) / (10 ** meta["decimals"])
                        if bal > 0.01:
                            found.append(
                                {
                                    "symbol": meta["symbol"],
                                    "balance": round(bal, 4),
                                    "coingecko_id": meta["coingecko_id"],
                                    "is_stablecoin": bool(meta["is_stablecoin"]),
                                    "network": "Tron TRC-20",
                                }
                            )
            if found:
                return found, ["TRX"], f"Wykryto {len(found)} aktywów na Tron"
            return [], ["TRX"], "Saldo 0 TRX / TRC-20"
        except Exception as exc:
            return [], [], f"Błąd odczytu Tron ({str(exc)[:70]})"

    def _scan_litecoin(self, address: str) -> tuple[list[dict], list[str], str]:
        try:
            resp = requests.get(
                f"https://litecoinspace.org/api/address/{address}",
                headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], [], f"HTTP {resp.status_code}"
            c_stats = (resp.json() or {}).get("chain_stats") or {}
            lit = max(0, int(c_stats.get("funded_txo_sum", 0)) - int(c_stats.get("spent_txo_sum", 0)))
            bal = lit / 1e8
            if bal > 0.0001:
                return (
                    [{"symbol": "LTC", "balance": round(bal, 6), "coingecko_id": "litecoin", "is_stablecoin": False, "network": "Litecoin"}],
                    ["LTC"],
                    f"Odczytano {bal:.4f} LTC",
                )
            return [], ["LTC"], "Saldo 0 LTC"
        except Exception as exc:
            return [], [], f"Błąd odczytu LTC ({str(exc)[:70]})"

    def _scan_xrp(self, address: str) -> tuple[list[dict], list[str], str]:
        try:
            resp = requests.post(
                "https://s1.ripple.com:51234/",
                json={"method": "account_info", "params": [{"account": address, "ledger_index": "validated"}]},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], [], f"HTTP {resp.status_code}"
            acct = ((resp.json() or {}).get("result") or {}).get("account_data") or {}
            drops = float(acct.get("Balance", 0))
            bal = drops / 1e6
            if bal > 0.01:
                return (
                    [{"symbol": "XRP", "balance": round(bal, 4), "coingecko_id": "ripple", "is_stablecoin": False, "network": "XRP Ledger"}],
                    ["XRP"],
                    f"Odczytano {bal:.2f} XRP",
                )
            return [], ["XRP"], "Saldo 0 XRP"
        except Exception as exc:
            return [], [], f"Błąd odczytu XRP ({str(exc)[:70]})"

    def _scan_cardano(self, address: str) -> tuple[list[dict], list[str], str]:
        try:
            resp = requests.post(
                "https://api.koios.rest/api/v1/address_info",
                json={"_addresses": [address]},
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], [], f"HTTP {resp.status_code}"
            rows = resp.json() or []
            if not rows:
                return [], ["ADA"], "Saldo 0 ADA"
            lovelace = float(rows[0].get("balance", 0))
            bal = lovelace / 1e6
            if bal > 0.01:
                return (
                    [{"symbol": "ADA", "balance": round(bal, 4), "coingecko_id": "cardano", "is_stablecoin": False, "network": "Cardano"}],
                    ["ADA"],
                    f"Odczytano {bal:.2f} ADA",
                )
            return [], ["ADA"], "Saldo 0 ADA"
        except Exception as exc:
            return [], [], f"Błąd odczytu ADA ({str(exc)[:70]})"

    def _scan_dogecoin(self, address: str) -> tuple[list[dict], list[str], str]:
        try:
            resp = requests.get(
                f"https://api.blockcypher.com/v1/doge/main/addrs/{address}/balance",
                headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                return [], [], f"HTTP {resp.status_code}"
            bal = float((resp.json() or {}).get("final_balance", 0)) / 1e8
            if bal > 0.01:
                return (
                    [{"symbol": "DOGE", "balance": round(bal, 2), "coingecko_id": "dogecoin", "is_stablecoin": False, "network": "Dogecoin"}],
                    ["DOGE"],
                    f"Odczytano {bal:.2f} DOGE",
                )
            return [], ["DOGE"], "Saldo 0 DOGE"
        except Exception as exc:
            return [], [], f"Błąd odczytu DOGE ({str(exc)[:70]})"

    def _scan_wallet_entry(self, entry: dict[str, Any]) -> tuple[list[dict], dict[str, Any]]:
        """Skanuje pojedynczy wpis z listy portfeli (z auto-detekcją sieci lub wskazaną siecią)."""
        raw_addr = str(entry.get("address", "")).strip()
        label = str(entry.get("label", "")).strip()
        pref_chain = str(entry.get("chain", "auto") or "auto").strip().lower()

        det = detect_wallet_chain(raw_addr)
        if not det["valid"]:
            return [], {
                "address": raw_addr,
                "short_address": shorten_address(raw_addr),
                "label": label,
                "chain": "unknown",
                "badge": "?",
                "detected_networks": [],
                "assets_count": 0,
                "status": f"Niepoprawny adres: {det['reason']}",
                "ok": False,
            }

        addr = det["normalized"]
        chain = det["chain"] if pref_chain in {"auto", "", "unknown"} else pref_chain
        # Jeśli ręcznie wybrano pojedynczą sieć EVM, upewnij się że adres to 0x...
        if chain in WEB3_NETWORKS and det["chain"] != "evm_auto":
            chain = det["chain"]

        if chain == "evm_auto":
            items, nets, msg = self._scan_evm_auto(addr, only_network=None)
        elif chain in WEB3_NETWORKS:
            items, nets, msg = self._scan_evm_auto(addr, only_network=chain)
        elif chain == "bitcoin":
            items, nets, msg = self._scan_bitcoin(addr)
        elif chain == "bitcoin_hd":
            items, nets, msg = self._scan_bitcoin_hd(addr)
        elif chain == "solana":
            items, nets, msg = self._scan_solana(addr)
        elif chain == "tron":
            items, nets, msg = self._scan_tron(addr)
        elif chain == "litecoin":
            items, nets, msg = self._scan_litecoin(addr)
        elif chain == "xrp":
            items, nets, msg = self._scan_xrp(addr)
        elif chain == "cardano":
            items, nets, msg = self._scan_cardano(addr)
        elif chain == "dogecoin":
            items, nets, msg = self._scan_dogecoin(addr)
        else:
            items, nets, msg = [], [], "Nieobsługiwana sieć"

        report = {
            "address": addr,
            "short_address": shorten_address(addr),
            "label": label,
            "chain": chain,
            "badge": CHAIN_SHORT_BADGES.get(chain, chain.upper()),
            "detected_networks": nets,
            "assets_count": len(items),
            "status": msg,
            "ok": bool(items) or ("Saldo 0" in msg or "Brak wykrytych" in msg or "Brak aktywności" in msg),
        }
        return items, report

    @staticmethod
    def _aggregate_holdings(raw_items: list[dict]) -> list[dict]:
        """Sumuje salda tych samych aktywów (coingecko_id) ze wszystkich portfeli i sieci w jeden portfel."""
        merged: dict[str, dict[str, Any]] = {}
        for item in raw_items:
            cid = str(item.get("coingecko_id") or "")
            bal = float(item.get("balance") or 0.0)
            if not cid or bal <= 0:
                continue
            if cid not in merged:
                merged[cid] = {
                    "symbol": str(item.get("symbol") or cid[:5].upper()).upper(),
                    "balance": bal,
                    "coingecko_id": cid,
                    "is_stablecoin": bool(item.get("is_stablecoin", False)),
                }
            else:
                merged[cid]["balance"] += bal

        result = []
        for row in merged.values():
            prec = 4 if row["is_stablecoin"] else 6
            row["balance"] = round(float(row["balance"]), prec)
            result.append(row)
        return result

    def fetch_multi_wallet_holdings(
        self,
        wallet_entries: list[dict[str, Any]],
        use_demo_fallback: bool = False,
        custom_demo_holdings: list[dict[str, Any]] | None = None,
    ) -> list[dict]:
        """
        Skanuje równolegle listę portfeli użytkownika (BTC, ETH/L2/BSC, SOL, TRX, LTC, XRP, ADA, DOGE),
        automatycznie wykrywając sieci i agregując salda w jeden spójny portfel.
        """
        self.last_wallet_reports = []
        self.last_active_chains = []

        if use_demo_fallback:
            demo_items = self._get_demo_portfolio(custom_demo_holdings)
            if custom_demo_holdings:
                self.last_status_message = f"Własny portfel demo ({len(demo_items)} aktywów)."
            else:
                self.last_status_message = "Tryb demonstracyjny (portfel symulacyjny)."
            return demo_items

        active_entries = [e for e in (wallet_entries or []) if e.get("enabled", True) and str(e.get("address", "")).strip()]
        if not active_entries:
            self.last_status_message = "Brak aktywnych adresów portfeli — załadowano portfel demonstracyjny."
            return self._get_demo_portfolio(custom_demo_holdings)

        all_items: list[dict] = []
        reports: list[dict[str, Any]] = []
        active_chains: list[str] = []

        with ThreadPoolExecutor(max_workers=min(6, len(active_entries))) as pool:
            futs = [pool.submit(self._scan_wallet_entry, entry) for entry in active_entries]
            for fut in as_completed(futs):
                items, rep = fut.result()
                all_items.extend(items)
                reports.append(rep)
                for ch in rep.get("detected_networks") or []:
                    if ch not in active_chains:
                        active_chains.append(ch)

        self.last_wallet_reports = reports
        self.last_active_chains = active_chains
        aggregated = self._aggregate_holdings(all_items)

        if not aggregated:
            self.last_status_message = (
                f"Nie wykryto sald dla {len(active_entries)} adresów ({', '.join(active_chains) or 'brak odpowiedzi'}) "
                "– pokazano portfel demonstracyjny."
            )
            return self._get_demo_portfolio(custom_demo_holdings)

        chains_str = ", ".join(active_chains) if active_chains else "Multi-Chain"
        self.last_status_message = (
            f"Odczyt on-chain ({len(active_entries)} portf., sieci: {chains_str}, read-only): "
            f"wykryto {len(aggregated)} aktywów."
        )
        return aggregated

    def fetch_wallet_holdings(
        self,
        wallet_address: str = DEFAULT_WALLET_ADDRESS,
        use_demo_fallback: bool = False,
        network: str | None = None,
        custom_demo_holdings: list[dict[str, Any]] | None = None,
    ) -> list[dict]:
        """
        Wstecznie kompatybilna metoda dla pojedynczego adresu (z automatycznym rozpoznaniem sieci,
        jeśli `network` jest None lub 'auto', lub dla adresów spoza EVM np. BTC/SOL).
        """
        if network and network in WEB3_NETWORKS and network != self.network:
            self.network = network
            self.rpc_urls = WEB3_NETWORKS[self.network]["rpcs"]
            self.rpc_url = self.rpc_urls[0]
            self.w3 = self._build_web3(self.rpc_url, self.timeout)

        if use_demo_fallback:
            demo_items = self._get_demo_portfolio(custom_demo_holdings)
            self.last_status_message = (
                f"Własny portfel demo ({len(demo_items)} aktywów)."
                if custom_demo_holdings
                else "Tryb demonstracyjny (portfel symulacyjny)."
            )
            self.last_wallet_reports = []
            self.last_active_chains = []
            return demo_items

        det = detect_wallet_chain(wallet_address)
        if not det["valid"]:
            self.last_status_message = "Niepoprawny adres portfela – załadowano portfel demonstracyjny."
            self.last_wallet_reports = []
            self.last_active_chains = []
            return self._get_demo_portfolio(custom_demo_holdings)

        chain_pref = network if (network and network in WEB3_NETWORKS and det["chain"] == "evm_auto") else "auto"
        return self.fetch_multi_wallet_holdings(
            [{"address": wallet_address, "chain": chain_pref, "label": "", "enabled": True}],
            use_demo_fallback=False,
            custom_demo_holdings=custom_demo_holdings,
        )

    @staticmethod
    def _get_demo_portfolio(custom_holdings: list[dict[str, Any]] | None = None) -> list[dict]:
        """Zwraca własny portfel demo (jeśli zdefiniowany przez użytkownika) lub domyślny portfel symulacyjny."""
        if custom_holdings and isinstance(custom_holdings, list):
            cleaned: list[dict] = []
            stable_ids = {"tether", "usd-coin", "dai", "first-digital-usd"}
            for item in custom_holdings:
                if not isinstance(item, dict):
                    continue
                cid = str(item.get("coingecko_id", "")).strip()
                sym = str(item.get("symbol", "")).strip().upper()
                try:
                    bal = float(item.get("balance", 0.0))
                except Exception:
                    bal = 0.0
                if not cid or not sym or bal <= 0:
                    continue
                is_stable = bool(item.get("is_stablecoin", cid in stable_ids or sym in {"USDT", "USDC", "DAI", "FDUSD"}))
                row = {
                    "symbol": sym,
                    "balance": round(bal, 4 if is_stable else 6),
                    "coingecko_id": cid,
                    "is_stablecoin": is_stable,
                }
                try:
                    abp = float(item.get("avg_buy_price") or 0.0)
                except Exception:
                    abp = 0.0
                if abp > 0:
                    row["avg_buy_price"] = round(abp, 6)
                cleaned.append(row)
            if cleaned:
                return WalletConnector._aggregate_holdings(cleaned)
        return [
            {"symbol": "BTC", "balance": 0.15, "coingecko_id": "bitcoin", "is_stablecoin": False},
            {"symbol": "ETH", "balance": 2.50, "coingecko_id": "ethereum", "is_stablecoin": False},
            {"symbol": "SOL", "balance": 18.0, "coingecko_id": "solana", "is_stablecoin": False},
            {"symbol": "LINK", "balance": 120.0, "coingecko_id": "chainlink", "is_stablecoin": False},
            {"symbol": "USDT", "balance": 2500.0, "coingecko_id": "tether", "is_stablecoin": True},
        ]
