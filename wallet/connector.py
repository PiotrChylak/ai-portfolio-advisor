from web3 import Web3
from config import ETH_RPC_URL, ETH_FALLBACK_RPC_URLS, DEFAULT_WALLET_ADDRESS, WEB3_NETWORKS
from wallet.token_mapper import ERC20_TOKEN_MAP, MULTICHAIN_ERC20_MAP, MINIMAL_ERC20_ABI


class WalletConnector:
    """Obsługuje połączenie read-only z portfelem Web3 (Ethereum Mainnet + sieci L2: Arbitrum, Polygon)."""

    def __init__(self, rpc_url: str = ETH_RPC_URL, timeout: int = 8, network: str = "ethereum"):
        self.network = network if network in WEB3_NETWORKS else "ethereum"
        net_cfg = WEB3_NETWORKS[self.network]
        self.rpc_urls = net_cfg["rpcs"] if rpc_url == ETH_RPC_URL else [rpc_url] + net_cfg["rpcs"]
        self.rpc_url = self.rpc_urls[0]
        self.timeout = timeout
        self.last_status_message = ""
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
        if not address or not isinstance(address, str):
            return False
        try:
            return bool(self.w3.is_address(address.strip()))
        except Exception:
            return False

    def fetch_wallet_holdings(
        self,
        wallet_address: str = DEFAULT_WALLET_ADDRESS,
        use_demo_fallback: bool = False,
        network: str | None = None,
    ) -> list[dict]:
        """
        Skanuje publiczny adres portfela w trybie read-only na wybranej sieci EVM.
        Zwraca listę posiadanych kryptowalut wraz z ich identyfikatorami CoinGecko.
        """
        if network and network in WEB3_NETWORKS and network != self.network:
            self.network = network
            self.rpc_urls = WEB3_NETWORKS[self.network]["rpcs"]
            self.rpc_url = self.rpc_urls[0]
            self.w3 = self._build_web3(self.rpc_url, self.timeout)

        if use_demo_fallback:
            self.last_status_message = "Tryb demonstracyjny (portfel symulacyjny)."
            return self._get_demo_portfolio()

        if not self.validate_address(wallet_address):
            self.last_status_message = "Niepoprawny adres EVM – załadowano portfel demonstracyjny."
            return self._get_demo_portfolio()

        checksum_address = self.w3.to_checksum_address(wallet_address.strip())
        net_cfg = WEB3_NETWORKS[self.network]
        token_map = MULTICHAIN_ERC20_MAP.get(self.network, ERC20_TOKEN_MAP)
        holdings: list[dict] = []

        try:
            if not self.ensure_connection():
                raise ConnectionError(f"Brak odpowiedzi z węzłów RPC ({net_cfg['label']}).")

            # 1. Pobranie salda natywnego (ETH / MATIC)
            native_wei = self.w3.eth.get_balance(checksum_address)
            native_balance = float(self.w3.from_wei(native_wei, "ether"))
            if native_balance > 0.00001:
                holdings.append({
                    "symbol": net_cfg["native_symbol"],
                    "balance": round(native_balance, 6),
                    "coingecko_id": net_cfg["native_coingecko_id"],
                    "is_stablecoin": False,
                })

            # 2. Skanowanie kontraktów tokenów ERC-20 (wyłącznie odczyt balanceOf)
            for symbol, info in token_map.items():
                try:
                    contract_addr = self.w3.to_checksum_address(info["address"])
                    contract = self.w3.eth.contract(address=contract_addr, abi=MINIMAL_ERC20_ABI)
                    raw_balance = contract.functions.balanceOf(checksum_address).call()
                    token_balance = raw_balance / (10 ** info["decimals"])

                    if token_balance > 0.0001:
                        holdings.append({
                            "symbol": symbol,
                            "balance": round(token_balance, 4),
                            "coingecko_id": info["coingecko_id"],
                            "is_stablecoin": info["is_stablecoin"],
                        })
                except Exception:
                    continue

            self.last_status_message = f"Odczyt on-chain ({net_cfg['label']}, read-only): wykryto {len(holdings)} aktywów."
        except Exception as e:
            self.last_status_message = f"Błąd odczytu on-chain ({e}) – aktywowano portfel demonstracyjny."
            return self._get_demo_portfolio()

        if not holdings:
            self.last_status_message = f"Portfel na sieci {net_cfg['label']} nie posiada obsługiwanych aktywów – pokazano portfel demo."
            return self._get_demo_portfolio()

        return holdings

    @staticmethod
    def _get_demo_portfolio() -> list[dict]:
        """Przykładowy portfel inwestora używany do symulacji i testów lokalnych."""
        return [
            {"symbol": "BTC", "balance": 0.15, "coingecko_id": "bitcoin", "is_stablecoin": False},
            {"symbol": "ETH", "balance": 2.50, "coingecko_id": "ethereum", "is_stablecoin": False},
            {"symbol": "SOL", "balance": 18.0, "coingecko_id": "solana", "is_stablecoin": False},
            {"symbol": "LINK", "balance": 120.0, "coingecko_id": "chainlink", "is_stablecoin": False},
            {"symbol": "USDT", "balance": 2500.0, "coingecko_id": "tether", "is_stablecoin": True},
        ]


if __name__ == "__main__":
    connector = WalletConnector()
    print(f"Połączono z siecią Ethereum: {connector.is_connected()}")
    assets = connector.fetch_wallet_holdings()
    print(connector.last_status_message)
    print("Wykryte aktywa w portfelu (on-chain):", assets)
