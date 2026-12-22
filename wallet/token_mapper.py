# Słownik popularnych tokenów ERC-20 / BEP-20 / SPL / TRC-20 dla skanera Multi-Chain (read-only)
# Klucz: symbol tokena -> adres kontraktu, decimals, coingecko_id, is_stablecoin

ERC20_TOKEN_MAP = {
    "USDT": {
        "address": "0xdAC17F958D2ee523a2206206994597C13D831ec7",
        "decimals": 6,
        "coingecko_id": "tether",
        "is_stablecoin": True,
    },
    "USDC": {
        "address": "0xA0b86991c6218b36c1d19D4a2e9Eb0cE3606eB48",
        "decimals": 6,
        "coingecko_id": "usd-coin",
        "is_stablecoin": True,
    },
    "WBTC": {
        "address": "0x2260FAC5E5542a773Aa44fBCfeDf7C193bc2C599",
        "decimals": 8,
        "coingecko_id": "wrapped-bitcoin",
        "is_stablecoin": False,
    },
    "LINK": {
        "address": "0x514910771AF9Ca656af840dff83E8264EcF986CA",
        "decimals": 18,
        "coingecko_id": "chainlink",
        "is_stablecoin": False,
    },
    "UNI": {
        "address": "0x1f9840a85d5aF5bf1D1762F925BDADdC4201F984",
        "decimals": 18,
        "coingecko_id": "uniswap",
        "is_stablecoin": False,
    },
    "AAVE": {
        "address": "0x7Fc66500c84A76Ad7e9c93437bFc5Ac33E2DDaE9",
        "decimals": 18,
        "coingecko_id": "aave",
        "is_stablecoin": False,
    },
    "PAXG": {
        "address": "0x45804880De22913dafe09f4980848ECE6EcbAf78",
        "decimals": 18,
        "coingecko_id": "pax-gold",
        "is_stablecoin": False,
    },
}

# Tokeny ERC-20 / BEP-20 w obsługiwanych sieciach EVM (Ethereum, Arbitrum, Polygon, Base, Optimism, BSC)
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
    "base": {
        "USDC": {"address": "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", "decimals": 6, "coingecko_id": "usd-coin", "is_stablecoin": True},
        "WBTC": {"address": "0x0555E30da8f98308EdB960aa94C0Db47230d2B9c", "decimals": 8, "coingecko_id": "wrapped-bitcoin", "is_stablecoin": False},
        "LINK": {"address": "0x88Fb150BDc53A65fe94Dea0c9BA0a6dAf8C6e196", "decimals": 18, "coingecko_id": "chainlink", "is_stablecoin": False},
    },
    "optimism": {
        "USDT": {"address": "0x94b008aA00579c1307B0EF2c499aD98a8ce58e58", "decimals": 6, "coingecko_id": "tether", "is_stablecoin": True},
        "USDC": {"address": "0x0b2C639c533813f4Aa9D7837CAf62653d097Ff85", "decimals": 6, "coingecko_id": "usd-coin", "is_stablecoin": True},
        "WBTC": {"address": "0x68f180fcCe6836688e9084f035309E29Bf0A2095", "decimals": 8, "coingecko_id": "wrapped-bitcoin", "is_stablecoin": False},
        "LINK": {"address": "0x350a791Bfc2C21F9Ed5d10980Dad2e2638ffa7f6", "decimals": 18, "coingecko_id": "chainlink", "is_stablecoin": False},
    },
    "bsc": {
        "USDT": {"address": "0x55d398326f99059fF775485246999027B3197955", "decimals": 18, "coingecko_id": "tether", "is_stablecoin": True},
        "USDC": {"address": "0x8AC76a51cc950d9822D68b83fE1Ad97B32Cd580d", "decimals": 18, "coingecko_id": "usd-coin", "is_stablecoin": True},
        "ETH": {"address": "0x2170Ed0880ac9A755fd29B2688956BD959F933F8", "decimals": 18, "coingecko_id": "ethereum", "is_stablecoin": False},
        "LINK": {"address": "0xF8A0BF9cF54Bb92F17374d9e9A321E6a111a51bD", "decimals": 18, "coingecko_id": "chainlink", "is_stablecoin": False},
    },
}

# Popularne tokeny SPL w sieci Solana (mint -> metadane)
SOLANA_SPL_TOKEN_MAP = {
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": {"symbol": "USDC", "coingecko_id": "usd-coin", "is_stablecoin": True},
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": {"symbol": "USDT", "coingecko_id": "tether", "is_stablecoin": True},
    "3NZ9JMVBmGAqocybic2c7LQCJScmgsAZ6vQqTDzcqmJh": {"symbol": "WBTC", "coingecko_id": "wrapped-bitcoin", "is_stablecoin": False},
    "7vfCXTUXx5WJV5JADk17DUJ4ksgau7utNKj4b963voxs": {"symbol": "ETH", "coingecko_id": "ethereum", "is_stablecoin": False},
    "2FPyTwcZLUg1MDrwsyoP4D6s1tM7hAkHYRjkNb5w6Pxk": {"symbol": "ETH", "coingecko_id": "ethereum", "is_stablecoin": False},
    "rndrizKT3MK1iimdxRdWabcF7Zg7AR5T4nud4EkHBof": {"symbol": "RENDER", "coingecko_id": "render-token", "is_stablecoin": False},
    "DezXAZ8z7PnrnRJjz3wXBoRgixCa6xjnB7YaB1pPB263": {"symbol": "BONK", "coingecko_id": "bonk", "is_stablecoin": False},
    "EKpQGSJtjMFqKZ9KQanSqYXRcF8fBopzLHYxdM65zcjm": {"symbol": "WIF", "coingecko_id": "dogwifcoin", "is_stablecoin": False},
}

# Kontrakt TRC-20 USDT w sieci Tron
TRON_TRC20_TOKENS = {
    "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t": {"symbol": "USDT", "decimals": 6, "coingecko_id": "tether", "is_stablecoin": True},
    "TEkxiTehnzSmSe2XqrBj4w32RUN966rdz8": {"symbol": "USDC", "decimals": 6, "coingecko_id": "usd-coin", "is_stablecoin": True},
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
