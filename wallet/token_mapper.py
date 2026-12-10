# Słownik popularnych tokenów ERC-20 w sieci Ethereum Mainnet
# Klucz: symbol tokena -> Wartość: adres kontraktu, liczba miejsc po przecinku (decimals), ID w CoinGecko
ERC20_TOKEN_MAP = {
    "USDT": {
        "address": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "decimals": 6,
        "coingecko_id": "tether",
        "is_stablecoin": True
    },
    "USDC": {
        "address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "decimals": 6,
        "coingecko_id": "usd-coin",
        "is_stablecoin": True
    },
    "WBTC": {
        "address": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
        "decimals": 8,
        "coingecko_id": "wrapped-bitcoin",
        "is_stablecoin": False
    },
    "LINK": {
        "address": "0x514910771AF9Ca656af840dff83E8264EcF986CA",
        "decimals": 18,
        "coingecko_id": "chainlink",
        "is_stablecoin": False
    },
    "UNI": {
        "address": "0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984",
        "decimals": 18,
        "coingecko_id": "uniswap",
        "is_stablecoin": False
    },
    "AAVE": {
        "address": "0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9",
        "decimals": 18,
        "coingecko_id": "aave",
        "is_stablecoin": False
    },
    "PAXG": {
        "address": "0x45804880De22913dafe09f4980848ECE6EcbAf78",
        "decimals": 18,
        "coingecko_id": "pax-gold",
        "is_stablecoin": False
    }
}

# Tokeny ERC-20 w wybranych sieciach EVM (Multi-chain read-only)
MULTICHAIN_ERC20_MAP = {
    "ethereum": ERC20_TOKEN_MAP,
    "arbitrum": {
        "USDT": {"address": "0xFd086bC7CD5C481DCC9C85ebE478A1C0b69FCbb9", "decimals": 6, "coingecko_id": "tether", "is_stablecoin": True},
        "USDC": {"address": "0xaf88d065e77c8cC2239327C5EDb3A432268e5831", "decimals": 6, "coingecko_id": "usd-coin", "is_stablecoin": True},
        "WBTC": {"address": "0x2f2a2543B76A4166549F7aaB2e75Bef0aefC5B0f", "decimals": 8, "coingecko_id": "wrapped-bitcoin", "is_stablecoin": False},
        "LINK": {"address": "0xf97f4df75117a78c1A5a0DBb814Af92458539FB4", "decimals": 18, "coingecko_id": "chainlink", "is_stablecoin": False},
        "UNI": {"address": "0xFa7F8980b0f1E64A2062791cc3b0871572f1F7f0", "decimals": 18, "coingecko_id": "uniswap", "is_stablecoin": False},
    },
    "polygon": {
        "USDT": {"address": "0xc2132D05D31c914a87C6611C10748AEb04B58e8F", "decimals": 6, "coingecko_id": "tether", "is_stablecoin": True},
        "USDC": {"address": "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359", "decimals": 6, "coingecko_id": "usd-coin", "is_stablecoin": True},
        "WBTC": {"address": "0x1BFD67037B42Cf73acF2047067bd4F2C47D9BfD6", "decimals": 8, "coingecko_id": "wrapped-bitcoin", "is_stablecoin": False},
        "LINK": {"address": "0x53E0bca35eC356BD5ddDFebbD1Fc0fD03FaBad39", "decimals": 18, "coingecko_id": "chainlink", "is_stablecoin": False},
    },
}

# Minimalne ABI standardu ERC-20 potrzebne wyłącznie do odczytu salda (tryb read-only)
MINIMAL_ERC20_ABI = [
    {
        "constant": True,
        "inputs": [{"name": "_owner", "type": "address"}],
        "name": "balanceOf",
        "outputs": [{"name": "balance", "type": "uint256"}],
        "type": "function",
    }
]

def get_coingecko_ids_from_holdings(holdings: list[dict]) -> list[str]:
    """Zwraca unikalną listę identyfikatorów CoinGecko dla aktywów z portfela."""
    return list({item["coingecko_id"] for item in holdings if item.get("balance", 0) > 0})