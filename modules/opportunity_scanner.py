"""
Skaner Okazji Rynkowych (Portfolio-Agnostic Opportunity Scanner):
Analizuje cały płynny rynek kryptowalut (niezależnie od obecnego stanu portfela i listy śledzonych),
łącząc dwie rygorystyczne perspektywy ilościowe z filtrem sentymentu NLP/GPR:
  1. Powrót do średniej / Statystyczne niedowartościowanie (Z-Score 60D, Bollinger %B, RSI(14),
     Williams %R, rabat od szczytu 90D) + filtr „spadającego noża” (czy impet MACD wyhamowuje),
  2. Wybicie trendowe (Momentum Breakout: SMA20/50, rosnący MACD, wolumen vs MA20, ADX, brak przegrzania),
  3. Kontekst NLP & Makro (dopasowanie newsów RSS/Social dla coina + filtr skandali/szoków GPR
     oraz kontrariańska korekta Fear & Greed).

Ważne rozróżnienie ekonomiczne:
- W zakładce „Portfel” priorytetem jest ochrona posiadanego kapitału (VaR, korelacja, MaxDD), więc
  w trendzie spadkowym Agent może rekomendować SPRZEDAJ / redukcję pozycji.
- W skanerze „Okazje” oceniamy punkt wejścia dla świeżego kapitału (od zera), wyraźnie rozdzielając
  potwierdzone okazje (wybicie lub wyprzedanie z wyhamowaniem) od pułapki „spadającego noża”.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import requests

from core.models import BehavioralMacroSnapshot, NewsItem, Recommendation
from database.db_manager import DatabaseManager
from modules.analytical import AnalyticalEngine


# Metadane popularnych płynnych aktywów (symbol -> coingecko_id, pełna nazwa, sektor, słowa kluczowe NLP)
MARKET_SYMBOL_META: dict[str, tuple[str, str, str, list[str]]] = {
    "BTC": ("bitcoin", "Bitcoin", "Layer 1", ["bitcoin", "btc", "spot btc"]),
    "ETH": ("ethereum", "Ethereum", "Layer 1", ["ethereum", "eth", "ether"]),
    "SOL": ("solana", "Solana", "Layer 1", ["solana", "sol"]),
    "BNB": ("binancecoin", "BNB", "Exchange / L1", ["bnb", "binance coin", "binance"]),
    "XRP": ("ripple", "XRP", "Payments", ["xrp", "ripple"]),
    "ADA": ("cardano", "Cardano", "Layer 1", ["cardano", "ada"]),
    "DOGE": ("dogecoin", "Dogecoin", "Meme", ["dogecoin", "doge"]),
    "LINK": ("chainlink", "Chainlink", "Oracle / Infra", ["chainlink", "link", "ccip"]),
    "AVAX": ("avalanche-2", "Avalanche", "Layer 1", ["avalanche", "avax"]),
    "DOT": ("polkadot", "Polkadot", "Layer 0", ["polkadot", "dot"]),
    "UNI": ("uniswap", "Uniswap", "DeFi", ["uniswap", "uni"]),
    "AAVE": ("aave", "Aave", "DeFi", ["aave"]),
    "SUI": ("sui", "Sui", "Layer 1", ["sui"]),
    "TON": ("the-open-network", "Toncoin", "Layer 1", ["toncoin", "ton network", "telegram ton"]),
    "ARB": ("arbitrum", "Arbitrum", "Layer 2", ["arbitrum", "arb"]),
    "OP": ("optimism", "Optimism", "Layer 2", ["optimism"]),
    "LTC": ("litecoin", "Litecoin", "Payments", ["litecoin", "ltc"]),
    "NEAR": ("near", "NEAR Protocol", "AI / L1", ["near protocol"]),
    "ATOM": ("cosmos", "Cosmos", "Layer 0", ["cosmos", "atom"]),
    "XLM": ("stellar", "Stellar", "Payments", ["stellar", "xlm"]),
    "TRX": ("tron", "TRON", "Layer 1", ["tron", "trx"]),
    "HBAR": ("hedera-hashgraph", "Hedera", "Enterprise L1", ["hedera", "hbar"]),
    "APT": ("aptos", "Aptos", "Layer 1", ["aptos", "apt"]),
    "INJ": ("injective-protocol", "Injective", "DeFi / L1", ["injective", "inj"]),
    "RENDER": ("render-token", "Render", "AI / DePIN", ["render", "rndr"]),
    "TAO": ("bittensor", "Bittensor", "AI", ["bittensor", "tao"]),
    "FET": ("fetch-ai", "Artificial Superintelligence", "AI", ["fetch.ai", "fet", "asi"]),
    "FIL": ("filecoin", "Filecoin", "DePIN / Storage", ["filecoin", "fil"]),
    "BCH": ("bitcoin-cash", "Bitcoin Cash", "Payments", ["bitcoin cash", "bch"]),
    "ETC": ("ethereum-classic", "Ethereum Classic", "Layer 1", ["ethereum classic", "etc"]),
    "ICP": ("internet-computer", "Internet Computer", "Layer 1", ["internet computer", "icp"]),
    "PEPE": ("pepe", "Pepe", "Meme", ["pepe"]),
    "SHIB": ("shiba-inu", "Shiba Inu", "Meme", ["shiba inu", "shib"]),
    "WIF": ("dogwifcoin", "dogwifhat", "Meme", ["dogwifhat", "wif"]),
    "BONK": ("bonk", "Bonk", "Meme", ["bonk"]),
    "STRK": ("starknet", "Starknet", "Layer 2", ["starknet", "strk"]),
    "POL": ("polygon-ecosystem-token", "Polygon", "Layer 2", ["polygon", "matic", "pol"]),
    "PAXG": ("pax-gold", "PAX Gold", "RWA / Gold", ["paxg", "pax gold", "gold"]),
    "ENA": ("ethena", "Ethena", "DeFi", ["ethena", "ena"]),
    "PENDLE": ("pendle", "Pendle", "DeFi", ["pendle"]),
    "SEI": ("sei-network", "Sei", "Layer 1", ["sei network"]),
    "TIA": ("celestia", "Celestia", "Modular", ["celestia", "tia"]),
    "LDO": ("lido-dao", "Lido DAO", "Liquid Staking", ["lido", "ldo"]),
    "CRV": ("curve-dao-token", "Curve DAO", "DeFi", ["curve", "crv"]),
    "ALGO": ("algorand", "Algorand", "Layer 1", ["algorand", "algo"]),
    "VET": ("vechain", "VeChain", "Enterprise", ["vechain", "vet"]),
    "ONDO": ("ondo-finance", "Ondo", "RWA", ["ondo"]),
    "WLD": ("worldcoin-wld", "Worldcoin", "AI / Identity", ["worldcoin", "wld"]),
    "JUP": ("jupiter-exchange-solana", "Jupiter", "DeFi / Solana", ["jupiter", "jup"]),
    "PYTH": ("pyth-network", "Pyth Network", "Oracle / Infra", ["pyth"]),
    "FLOKI": ("floki", "Floki", "Meme / Ecosystem", ["floki"]),
    "GRT": ("the-graph", "The Graph", "Indexing / AI", ["the graph", "grt"]),
    "IMX": ("immutable-x", "Immutable", "Gaming / L2", ["immutable", "imx"]),
    "MKR": ("maker", "Maker", "DeFi / RWA", ["maker", "makerdao", "mkr"]),
    "STX": ("blockstack", "Stacks", "Bitcoin L2", ["stacks", "stx"]),
    "AR": ("arweave", "Arweave", "DePIN / Storage", ["arweave"]),
    "ENS": ("ethereum-name-service", "Ethereum Name Service", "Web3 Identity", ["ens", "ethereum name service"]),
    "ZRO": ("layerzero", "LayerZero", "Interoperability", ["layerzero", "zro"]),
    "EIGEN": ("eigenlayer", "EigenLayer", "Restaking", ["eigenlayer", "eigen"]),
    "KAS": ("kaspa", "Kaspa", "Layer 1 (PoW)", ["kaspa", "kas"]),
    "RUNE": ("thorchain", "THORChain", "Cross-Chain DeFi", ["thorchain", "rune"]),
    "ZEC": ("zcash", "Zcash", "Privacy", ["zcash", "zec"]),
    "TRUMP": ("official-trump", "Official Trump", "Meme / PolitiFi", ["trump coin", "official trump"]),
    "PENGU": ("pudgy-penguins", "Pudgy Penguins", "NFT / Consumer", ["pudgy penguins", "pengu"]),
    "HYPE": ("hyperliquid", "Hyperliquid", "Perp DEX / L1", ["hyperliquid", "hype"]),
    "VIRTUAL": ("virtual-protocol", "Virtuals Protocol", "AI Agents", ["virtuals protocol"]),
    "S": ("sonic-3", "Sonic", "Layer 1", ["sonic network", "fantom"]),
    "MORPHO": ("morpho", "Morpho", "DeFi Lending", ["morpho"]),
    "CAKE": ("pancakeswap-token", "PancakeSwap", "DeFi / DEX", ["pancakeswap", "cake"]),
    "DYDX": ("dydx-chain", "dYdX", "Perp DEX", ["dydx"]),
    "QNT": ("quant-network", "Quant", "Enterprise Interop", ["quant", "qnt"]),
    "CHZ": ("chiliz", "Chiliz", "SportFi", ["chiliz", "chz"]),
    "SAND": ("the-sandbox", "The Sandbox", "Metaverse / Gaming", ["sandbox", "sand"]),
    "MANA": ("decentraland", "Decentraland", "Metaverse", ["decentraland", "mana"]),
    "AXS": ("axie-infinity", "Axie Infinity", "Gaming", ["axie infinity", "axs"]),
    "ORDI": ("ordinals", "ORDI", "Bitcoin BRC-20", ["ordinals", "ordi"]),
    "SNX": ("havven", "Synthetix", "DeFi Derivatives", ["synthetix", "snx"]),
    "COMP": ("compound-governance-token", "Compound", "DeFi Lending", ["compound"]),
    "GALA": ("gala", "Gala", "Gaming / Web3", ["gala games", "gala"]),
    "THETA": ("theta-token", "Theta Network", "DePIN / Video", ["theta network"]),
    "EGLD": ("elrond-erd-2", "MultiversX", "Layer 1", ["multiversx", "egld"]),
    "FLOW": ("flow", "Flow", "Consumer L1", ["flow blockchain"]),
    "XMR": ("monero", "Monero", "Privacy", ["monero", "xmr"]),
    "NOT": ("notcoin", "Notcoin", "Telegram / Gaming", ["notcoin"]),
    "RAY": ("raydium", "Raydium", "DeFi / Solana", ["raydium"]),
    "JTO": ("jito-governance-token", "Jito", "Liquid Staking", ["jito"]),
    "BOME": ("book-of-meme", "BOOK OF MEME", "Meme", ["book of meme", "bome"]),
    "PNUT": ("peanut-the-squirrel", "Peanut the Squirrel", "Meme", ["pnut"]),
    "TURBO": ("turbo", "Turbo", "AI / Meme", ["turbo"]),
    "KAITO": ("kaito", "Kaito", "AI / InfoFi", ["kaito"]),
    "BERA": ("berachain-bera", "Berachain", "Layer 1 / DeFi", ["berachain", "bera"]),
    "IP": ("story-2", "Story", "IP / Layer 1", ["story protocol"]),
    "SYRUP": ("syrup", "Maple Finance", "DeFi / RWA Lending", ["maple finance", "syrup"]),
}

# Zwięzłe, merytoryczne opisy po polsku (1 zdanie: czym jest projekt i jaką pełni funkcję na rynku)
MARKET_ASSET_DESCRIPTIONS: dict[str, str] = {
    "BTC": "Największa kryptowaluta i cyfrowy magazyn wartości (Proof-of-Work), pełniąca rolę głównego benchmarku i rezerwy całego rynku krypto.",
    "ETH": "Wiodąca platforma smart kontraktów (Layer 1) będąca fundamentem dla większości aplikacji DeFi, stablecoinów, tokenizacji RWA i sieci Layer 2.",
    "SOL": "Wysokowydajny blockchain Layer 1 o bardzo niskich opłatach, dominujący w handlu detalicznym DEX, płatnościach on-chain i aplikacjach konsumenckich.",
    "BNB": "Natywny token ekosystemu Binance i sieci BNB Smart Chain, wykorzystywany do opłat sieciowych, zniżek giełdowych i projektów DeFi.",
    "XRP": "Kryptowaluta sieci XRP Ledger stworzona z myślą o szybkich, tanich rozliczeniach transgranicznych i płynności międzybankowej.",
    "ADA": "Blockchain Layer 1 oparty na recenzowanych badaniach naukowych (Proof-of-Stake), skupiony na bezpieczeństwie, zarządzaniu on-chain i stabilności.",
    "DOGE": "Najstarszy i najpłynniejszy memecoin o ogromnym zasięgu społecznościowym — silnie wrażliwy na nastroje rynku i media społecznościowe.",
    "LINK": "Lider zdecentralizowanych wyroczni (oracles) dostarczający dane rynkowe i komunikację międzyłańcuchową (CCIP) dla DeFi oraz instytucji finansowych.",
    "AVAX": "Szybka sieć Layer 1 z architekturą podsieci (Subnets), wykorzystywana w DeFi, grach Web3 oraz instytucjonalnych projektach tokenizacji RWA.",
    "DOT": "Protokół warstwy zerowej (Layer 0) łączący niezależne wyspecjalizowane blockchainy (parachainy) ze wspólnym modelem bezpieczeństwa.",
    "UNI": "Token zarządzania największej zdecentralizowanej giełdy (DEX) na Ethereum i sieciach L2, opartej na modelu automatycznego animatora rynku (AMM).",
    "AAVE": "Wiodący zdecentralizowany protokół pożyczkowy (DeFi), umożliwiający lokowanie kapitału na procent i zaciąganie pożyczek pod zastaw krypto.",
    "SUI": "Nowoczesny blockchain Layer 1 (język Move) zaprojektowany pod równoległe przetwarzanie transakcji, gry Web3 i szybkie aplikacje DeFi.",
    "TON": "Sieć Layer 1 ściśle zintegrowana z komunikatorem Telegram, napędzająca mini-aplikacje Web3, płatności i masową adopcję detaliczną.",
    "ARB": "Największa sieć skalująca Ethereum typu Optimistic Rollup (Layer 2) z bogatym ekosystemem DeFi i wielokrotnie niższymi opłatami niż główna sieć.",
    "OP": "Sieć Layer 2 na Ethereum oraz twórca standardu OP Stack (Superchain), na którym buduje wiele innych sieci (m.in. Base).",
    "LTC": "Jedna z najstarszych kryptowalut („cyfrowe srebro” wobec Bitcoina), ceniona za prostotę, długą historię bez przestojów i niskie opłaty płatnicze.",
    "NEAR": "Skalowalna sieć Layer 1 wykorzystująca sharding i abstrakcję kont, silnie pozycjonująca się na styku Web3 i zdecentralizowanej sztucznej inteligencji (AI).",
    "ATOM": "Centralny token ekosystemu Cosmos Hub — „internetu blockchainów” łączącego niezależne sieci za pomocą protokołu IBC.",
    "XLM": "Sieć płatnicza nastawiona na szybkie przekazy pieniężne, obsługę stablecoinów i tokenizację walut fiducjarnych w krajach rozwijających się.",
    "TRX": "Sieć Layer 1 o dużej przepustowości i niskich kosztach, będąca jednym z głównych globalnych kanałów transferu stablecoina USDT.",
    "HBAR": "Korporacyjna sieć DLT (algorytm Hashgraph) zarządzana przez radę globalnych firm, nastawiona na tokenizację, płatności i ślad audytowy.",
    "APT": "Szybki blockchain Layer 1 oparty na języku Move (wywodzącym się z projektu Diem), celujący w skalowalne DeFi i aplikacje konsumenckie.",
    "INJ": "Wyspecjalizowana sieć Layer 1 zbudowana pod zdecentralizowane rynki finansowe, instrumenty pochodne, księgi zleceń (orderbook) i RWA.",
    "RENDER": "Zdecentralizowana sieć GPU (DePIN) udostępniająca moc obliczeniową do renderowania grafiki 3D oraz obliczeń sztucznej inteligencji.",
    "TAO": "Zdecentralizowany rynek modeli uczenia maszynowego (AI), w którym wyspecjalizowane podsieci konkurują o nagrody za jakość predykcji i wnioskowania.",
    "FET": "Sojusz projektów AI (ASI Alliance) rozwijający autonomicznych agentów oprogramowania i zdecentralizowaną infrastrukturę danych dla AI.",
    "FIL": "Zdecentralizowana sieć przechowywania danych (DePIN / Storage) stanowiąca otwartą alternatywę dla tradycyjnych chmur obiektowych.",
    "BCH": "Fork Bitcoina z większym rozmiarem bloku, zaprojektowany jako szybki i tani pieniądz elektroniczny do codziennych płatności peer-to-peer.",
    "ETC": "Pierwotny łańcuch Ethereum (Proof-of-Work), który zachował niezmienność historii transakcji po podziale sieci w 2016 roku.",
    "ICP": "Sieć Layer 1 umożliwiająca hostowanie pełnych aplikacji webowych, backendu i obliczeń AI bezpośrednio on-chain bez chmury Web2.",
    "PEPE": "Jeden z najpopularniejszych memecoinów nowej fali (ERC-20) — wysoka płynność i zmienność, brak wewnętrznych przepływów fundamentalnych.",
    "SHIB": "Rozbudowany memecoin na Ethereum z własną siecią L2 (Shibarium) i zdecentralizowaną giełdą, napędzany głównie sentymentem społeczności.",
    "WIF": "Główny memecoin ekosystemu Solana — czysto spekulacyjny, wysoce zmienny instrument reagujący silnie na ruchy SOL i apetyt na ryzyko.",
    "BONK": "Społecznościowy memecoin w ekosystemie Solana, zintegrowany z wieloma portfelami, botami handlowymi i aplikacjami DeFi na tej sieci.",
    "STRK": "Sieć Layer 2 na Ethereum oparta na dowodach kryptograficznych ZK-STARK, umożliwiająca wysoką skalowalność i abstrakcję kont.",
    "POL": "Natywny token ekosystemu Polygon (następca MATIC), zabezpieczający sieć PoS oraz warstwę agregacji łańcuchów ZK (AggLayer).",
    "PAXG": "Stokenizowane złoto fizyczne emitowane przez regulowaną spółkę Paxos (1 PAXG = 1 uncja trojańska złota) — defensywna bezpieczna przystań.",
    "ENA": "Protokół DeFi stojący za syntetycznym dolarem USDe (strategia delta-neutralna), generujący rentowność z rynków kontraktów perpetual.",
    "PENDLE": "Protokół DeFi umożliwiający rozdzielanie i handel przyszłą stopą zwrotu (yield trading) z aktywów oprocentowanych i stakingu.",
    "SEI": "Szybki blockchain Layer 1 ze zrównoleglonym EVM, zoptymalizowany pod niskie opóźnienia w handlu on-chain i aplikacjach DeFi.",
    "TIA": "Pionier modularnych blockchainów — dedykowana warstwa dostępności danych (Data Availability), z której korzystają zewnętrzne rollupy.",
    "LDO": "Token zarządzania największego protokołu płynnego stakingu (Liquid Staking, stETH) w ekosystemie Ethereum.",
    "CRV": "Zdecentralizowana giełda zoptymalizowana pod handel stablecoinami i aktywami o zbliżonej wartości przy minimalnym poślizgu cenowym.",
    "ALGO": "Sieć Layer 1 (Pure Proof-of-Stake) z natychmiastową finalnością transakcji, wykorzystywana m.in. w tokenizacji aktywów i płatnościach.",
    "VET": "Korporacyjny blockchain skupiony na śledzeniu łańcuchów dostaw, certyfikacji produktów i rozwiązaniach ESG dla przedsiębiorstw.",
    "ONDO": "Lider sektora RWA tokenizujący tradycyjne aktywa finansowe — głównie amerykańskie bony skarbowe (USDY/OUSG) — na potrzeby rynku on-chain.",
    "WLD": "Projekt cyfrowej tożsamości (Proof-of-Personhood) w erze AI, budujący globalną sieć weryfikacji ludzi i portfel płatniczy World App.",
    "JUP": "Główny agregator płynności DEX i platforma kontraktów perpetual w ekosystemie Solana, obsługująca większość wolumenu swapów na tej sieci.",
    "PYTH": "Sieć wyroczni wysokiej częstotliwości dostarczająca bezpośrednie kwotowania giełdowe i instytucjonalne dla ponad 50 blockchainów.",
    "FLOKI": "Rozpoznawalny memecoin z rozbudowanym ekosystemem (gra Valhalla, narzędzia DeFi i marketing masowy), o wysokiej zmienności.",
    "GRT": "Zdecentralizowany protokół indeksowania danych blockchain („Google dla Web3”), dostarczający zapytania API aplikacjom DeFi i analitycznym.",
    "IMX": "Infrastruktura Layer 2 na Ethereum dedykowana grom Web3 i zasobom NFT z zerowymi opłatami gas dla graczy.",
    "MKR": "Token zarządzania protokołem MakerDAO (Sky), stojącym za zdecentralizowanym stablecoinem DAI/USDS zabezpieczonym kryptowalutami i obligacjami RWA.",
    "STX": "Warstwa Layer 2 dla Bitcoina umożliwiająca uruchamianie smart kontraktów i aplikacji DeFi rozliczanych bezpośrednio na bezpieczeństwie BTC.",
    "AR": "Sieć trwałego, niezmiennego przechowywania danych (Permaweb / DePIN) z jednorazową opłatą za wieloletnią archiwizację.",
    "ENS": "Zdecentralizowany system nazw domen `.eth` na Ethereum, zastępujący długie adresy portfeli czytelnymi identyfikatorami Web3.",
    "ZRO": "Protokół komunikacji międzyłańcuchowej (omnichain), pozwalający aplikacjom i tokenom bezpiecznie przesyłać wiadomości między dziesiątkami sieci.",
    "EIGEN": "Pionier restakingu na Ethereum — pozwala ponownie wykorzystać zastakowane ETH do zabezpieczania nowych usług i protokołów (AVS).",
    "KAS": "Szybka sieć Layer 1 Proof-of-Work oparta na strukturze BlockDAG (protokół GHOSTDAG), łącząca wysoką przepustowość z klasycznym PoW.",
    "RUNE": "Zdecentralizowana sieć płynności cross-chain umożliwiająca bezpośrednią wymianę natywnych monet (np. BTC ↔ ETH) bez mostów typu wrapped.",
    "ZEC": "Kryptowaluta skupiona na prywatności transakcji dzięki dowodom z wiedzą zerową (zk-SNARKs), oferująca opcjonalne adresy ukryte.",
    "TRUMP": "Oficjalny memecoin (PolitiFi) na sieci Solana — aktywo o skrajnie wysokiej zmienności, silnie reagujące na nagłówki polityczne.",
    "PENGU": "Token marki konsumenckiej i kolekcji NFT Pudgy Penguins (ekosystem Solana/Abstract), łączący społeczność krypto z produktami detalicznymi.",
    "HYPE": "Natywny token wysokowydajnej zdecentralizowanej giełdy kontraktów perpetual i dedykowanej sieci Layer 1 z księgą zleceń on-chain.",
    "VIRTUAL": "Platforma tworzenia i współwłasności autonomicznych agentów AI w ekosystemie Base i Solana (sektor AI Agents).",
    "S": "Następca sieci Fantom — wysokowydajny blockchain Layer 1 kompatybilny z EVM, skupiony na szybkim DeFi i podziale opłat z twórcami.",
    "MORPHO": "Modularny protokół pożyczkowy DeFi (Ethereum/Base) poprawiający efektywność oprocentowania poprzez bezpośrednie kojarzenie pożyczkodawców.",
    "CAKE": "Główna zdecentralizowana giełda (DEX) w ekosystemie BNB Smart Chain z funkcjami farmingu, loterii i handlu wielołańcuchowego.",
    "DYDX": "Zdecentralizowana giełda instrumentów pochodnych (kontrakty perpetual) działająca na własnym wyspecjalizowanym łańcuchu Cosmos.",
    "QNT": "Korporacyjna platforma interoperacyjności (Overledger) łącząca tradycyjne systemy bankowe i instytucjonalne z sieciami blockchain.",
    "CHZ": "Infrastruktura SportFi (Socios.com) umożliwiająca klubom sportowym emisję oficjalnych fan tokenów i angażowanie kibiców.",
    "SAND": "Wirtualny świat (metaverse) i platforma gier Web3 oparta na własności cyfrowych działek oraz zasobów NFT.",
    "MANA": "Jeden z pierwszych zdecentralizowanych światów wirtualnych (metaverse) na Ethereum, zarządzany przez organizację DAO.",
    "AXS": "Token ekosystemu gry Web3 Axie Infinity (sieć Ronin), pioniera modelu Play-to-Earn i cyfrowej własności przedmiotów w grach.",
    "ORDI": "Pierwszy token standardu BRC-20 oparty na protokole Ordinals w sieci Bitcoin — aktywo silnie skorelowane z nastrojami wokół ekosystemu BTC.",
    "SNX": "Protokół DeFi dostarczający płynność dla zdecentralizowanych aktywów syntetycznych i kontraktów pochodnych (perpetual futures).",
    "COMP": "Jeden z pionierskich protokołów pożyczkowych DeFi na Ethereum, ustanawiający standard algorytmicznych rynków pieniężnych on-chain.",
    "GALA": "Ekosystem gier Web3, muzyki i rozrywki rozwijający własną sieć GalaChain dla twórców i graczy.",
    "THETA": "Zdecentralizowana sieć dostarczania wideo i mocy obliczeniowej edge (DePIN) obniżająca koszty streamingu i obliczeń AI.",
    "EGLD": "Skalowalny blockchain Layer 1 wykorzystujący pełny sharding (Adaptive State Sharding) pod płatności i aplikacje konsumenckie.",
    "FLOW": "Blockchain zaprojektowany z myślą o aplikacjach konsumenckich, grach oraz oficjalnych kolekcjach NFT dużych marek sportowych i rozrywkowych.",
    "XMR": "Wiodąca kryptowaluta zapewniająca domyślną, pełną prywatność nadawcy, odbiorcy i kwoty transakcji (podwyższone ryzyko regulacyjne).",
    "NOT": "Społecznościowy token gier i misji Web3 w ekosystemie Telegram/TON, który przyciągnął miliony nowych użytkowników do krypto.",
    "RAY": "Jedna z największych zdecentralizowanych giełd (AMM) i centrów płynności w ekosystemie Solana.",
    "JTO": "Wiodący protokół płynnego stakingu i infrastruktury MEV na sieci Solana (JitoSOL).",
    "BOME": "Memecoin w ekosystemie Solana poświęcony kulturze memów — wysoka zmienność i charakter czysto spekulacyjny.",
    "PNUT": "Wiralowy memecoin na sieci Solana napędzany trendami w mediach społecznościowych — bardzo wysokie ryzyko i zmienność.",
    "TURBO": "Społecznościowy memecoin stworzony przy użyciu narzędzi generatywnej AI — silnie spekulacyjny i podatny na wahania sentymentu.",
    "KAITO": "Platforma analityki rynkowej i indeksowania informacji krypto wspomagana przez AI (sektor InfoFi).",
    "BERA": "Sieć Layer 1 kompatybilna z EVM oparta na unikalnym konsensusie Proof-of-Liquidity, łączącym bezpieczeństwo sieci z płynnością DeFi.",
    "IP": "Wyspecjalizowana sieć Layer 1 (Story Protocol) służąca do programowalnego rejestrowania, licencjonowania i monetyzacji własności intelektualnej w erze AI.",
    "SYRUP": "Instytucjonalna platforma pożyczek DeFi/RWA (Maple Finance), oferująca oprocentowane pule kapitałowe zabezpieczone nadmiarowo.",
}


def get_asset_description(symbol: str, name: str = "", sector: str = "") -> str:
    """Zwraca krótkie, 1-zdaniowe wyjaśnienie po polsku, czym jest dany projekt i czego dotyczy."""
    s = (symbol or "").upper().strip()
    if s in MARKET_ASSET_DESCRIPTIONS:
        return MARKET_ASSET_DESCRIPTIONS[s]
    sec = (sector or "").strip()
    nm = (name or s).strip()
    if sec and sec not in {"Altcoin", "Krypto"}:
        return f"Kryptowaluta {nm} z sektora {sec} notowana na głównych rynkach spot — przed zakupem zweryfikuj płynność i fundamenty projektu."
    return f"Płynny altcoin ({nm}) wykryty automatycznie na rynku spot — przed wejściem sprawdź cel projektu, kapitalizację i ryzyko zmienności."

_EXCLUDED_BASE_SYMS = {
    "U", "USDT", "USDC", "FDUSD", "TUSD", "DAI", "USDE", "USDP", "BUSD", "USD1", "RLUSD",
    "USDG", "USDO", "USYC", "USDS", "PYUSD", "GUSD", "FRAX", "LUSD", "CRVUSD", "GHO",
    "EUR", "EURI", "AEUR", "TRY", "BRL", "GBP", "AUD", "XUSD", "BFUSD",
    "WBTC", "WETH", "WBETH", "STETH", "BNSOL",
}


@dataclass
class MarketOpportunity:
    """Pojedyncza kandydatura okazji rynkowej oceniona w separacji od portfela."""
    symbol: str
    coingecko_id: str
    name: str
    sector: str
    price_usd: float
    change_24h_pct: float
    volume_24h_usd: float
    opportunity_score: float          # 0..100 (łączny wynik matematyka + NLP)
    value_score: float                # 0..100 (niedowartościowanie / powrót do średniej)
    momentum_score: float             # 0..100 (wybicie trendowe + wolumen)
    nlp_score: float                  # -1..+1 (sentyment skorygowany o GPR)
    verdict: str                      # SILNA OKAZJA · WYPRZEDANIE | OKAZJA · WYBICIE | OBSERWUJ · SPADAJĄCY NÓŻ | ...
    short_badge: str                  # krótki 1-2 wyrazowy tag na pasek górny
    tone: str                         # good | gold | warn | bad | neutral
    setup_kind: str                   # MEAN_REVERSION | BREAKOUT | FALLING_KNIFE | OVERBOUGHT | NEUTRAL
    z_score_60: float
    bb_pct_b: float
    rsi_14: float
    williams_r: float
    adx_14: float
    atr_pct: float
    var_95_pct: float
    drawdown_90d_pct: float           # np. -34.2 (%)
    upside_to_sma50_pct: float        # potencjał powrotu do SMA50 (%)
    vol_ratio_20d: float              # dzisiejszy wolumen / MA20
    is_falling_knife: bool
    is_stabilizing: bool
    direct_news_count: int
    top_headline: str = ""
    top_headline_source: str = ""
    top_headline_url: str = ""
    rationale_points: list[str] = field(default_factory=list)
    in_portfolio: bool = False
    in_watchlist: bool = False
    portfolio_action: str = ""        # np. SPRZEDAJ w portfelu vs OKAZJA tutaj
    portfolio_contrast: str = ""
    description: str = ""             # zwięzłe 1-zdaniowe info czym jest projekt i czego dotyczy
    data_source: str = "binance"


def _meta_for_symbol(sym: str, catalog: dict[str, dict[str, Any]] | None = None) -> tuple[str, str, str, list[str]]:
    s = (sym or "").upper().strip()
    if s in MARKET_SYMBOL_META:
        return MARKET_SYMBOL_META[s]
    if catalog:
        for cid, info in catalog.items():
            if str(info.get("symbol", "")).upper() == s:
                nm = str(info.get("name", s))
                return cid, nm, "Krypto", [nm.lower(), s.lower()]
    return s.lower(), s, "Altcoin", [s.lower()]


def _is_excluded_pair(base_sym: str) -> bool:
    s = base_sym.upper()
    if s in _EXCLUDED_BASE_SYMS:
        return True
    if "USD" in s or s.startswith("EUR"):
        return True
    if any(s.endswith(suf) for suf in ("UP", "DOWN", "BULL", "BEAR")) and len(s) > 4:
        return True
    return False


def fetch_broad_market_ohlcv(
    db: DatabaseManager,
    extra_symbols: list[str] | None = None,
    max_assets: int = 32,
    offline_mode: bool = False,
) -> tuple[dict[str, dict[str, Any]], str]:
    """
    Pobiera 90-dniowe dzienne świece OHLCV dla przekroju ~30 najpłynniejszych kryptowalut
    z całego rynku (Binance Public API, bez klucza) + aktywów śledzonych.
    W trybie offline/awarii sieci korzysta z danych lokalnych SQLite.
    Zwraca: ({symbol: {"df": DataFrame, "price": float, "chg_24h": float, "vol_24h": float}}, source_label).
    """
    universe_meta: dict[str, dict[str, float]] = {}

    if not offline_mode:
        try:
            active_binance_base = "https://data-api.binance.vision"
            resp = None
            for base_url in ("https://data-api.binance.vision", "https://api.binance.com"):
                try:
                    r = requests.get(
                        f"{base_url}/api/v3/ticker/24hr",
                        headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                        timeout=5.0,
                    )
                    if r.status_code == 200:
                        resp = r
                        active_binance_base = base_url
                        break
                except Exception:
                    continue
            if resp is not None and resp.status_code == 200:
                raw_tickers = resp.json()
                liquid: list[dict[str, Any]] = []
                by_base: dict[str, dict[str, Any]] = {}
                for row in raw_tickers:
                    pair = str(row.get("symbol") or "")
                    if not pair.endswith("USDT"):
                        continue
                    base = pair[:-4]
                    if not base or not base.isalnum() or _is_excluded_pair(base):
                        continue
                    try:
                        price = float(row.get("lastPrice") or 0.0)
                        qvol = float(row.get("quoteVolume") or 0.0)
                        chg = float(row.get("priceChangePercent") or 0.0)
                    except Exception:
                        continue
                    if price <= 0 or qvol < 10_000_000.0:
                        continue
                    rec = {"base": base, "pair": pair, "price": price, "vol_24h": qvol, "chg_24h": round(chg, 2)}
                    liquid.append(rec)
                    by_base[base] = rec

                # 1. Najpierw znane, płynne kryptowaluty z szerokiej bazy rynkowej (wg wolumenu 24h)
                known_liquid = sorted(
                    [x for x in liquid if x["base"] in MARKET_SYMBOL_META],
                    key=lambda x: x["vol_24h"],
                    reverse=True,
                )[:20]
                # 2. Top 6 największych spadków 24h na całym rynku (kandydaci Mean-Reversion)
                top_losers = sorted(
                    [x for x in liquid if x["chg_24h"] <= -2.5 and x["vol_24h"] >= 15_000_000.0],
                    key=lambda x: x["chg_24h"],
                )[:6]
                # 3. Top 6 największych wzrostów 24h na całym rynku (kandydaci Breakout)
                top_gainers = sorted(
                    [x for x in liquid if x["chg_24h"] >= 2.5 and x["vol_24h"] >= 15_000_000.0],
                    key=lambda x: x["chg_24h"],
                    reverse=True,
                )[:6]
                # 4. Uzupełnienie o najpłynniejsze pozostałe pary krypto z całego rynku
                top_vol = sorted(liquid, key=lambda x: x["vol_24h"], reverse=True)[:15]

                picked_list: list[dict[str, Any]] = []
                seen_syms: set[str] = set()
                for group in (known_liquid, top_losers, top_gainers, top_vol):
                    for item in group:
                        if item["base"] not in seen_syms and len(picked_list) < max_assets:
                            picked_list.append(item)
                            seen_syms.add(item["base"])

                # Zawsze dołącz też śledzone / portfelowe symbole (jeśli istnieją na Binance)
                for sym in extra_symbols or []:
                    su = sym.upper()
                    if su not in seen_syms and su in by_base and not _is_excluded_pair(su):
                        picked_list.append(by_base[su])
                        seen_syms.add(su)

                def _fetch_kline(item: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
                    try:
                        kr = requests.get(
                            f"{active_binance_base}/api/v3/klines",
                            params={"symbol": item["pair"], "interval": "1d", "limit": 92},
                            headers={"User-Agent": "AI-Portfolio-Agent/1.0"},
                            timeout=4.0,
                        )
                        if kr.status_code != 200:
                            return None
                        kl = kr.json()
                        if not isinstance(kl, list) or len(kl) < 25:
                            return None
                        df = pd.DataFrame(
                            [
                                {
                                    "timestamp": pd.to_datetime(int(k[0]), unit="ms", utc=True),
                                    "open": float(k[1]),
                                    "high": float(k[2]),
                                    "low": float(k[3]),
                                    "price": float(k[4]),
                                    "volume": float(k[7]),  # quote asset volume (USD)
                                }
                                for k in kl
                            ]
                        )
                        return item["base"], {
                            "df": df,
                            "price": item["price"],
                            "chg_24h": item["chg_24h"],
                            "vol_24h": item["vol_24h"],
                            "source": "binance_live",
                        }
                    except Exception:
                        return None

                live_bundle: dict[str, dict[str, Any]] = {}
                with ThreadPoolExecutor(max_workers=8) as pool:
                    futs = [pool.submit(_fetch_kline, it) for it in picked_list]
                    for fut in as_completed(futs):
                        out = fut.result()
                        if out is not None:
                            live_bundle[out[0]] = out[1]

                if len(live_bundle) >= 6:
                    return live_bundle, "Binance Live (szeroki rynek)"
        except Exception:
            pass

    # Fallback lokalny (tryb offline lub awaria sieci): wszystkie nie-stablecoiny z SQLite
    snaps = db.get_market_snapshots()
    catalog = db.get_asset_catalog()
    local_bundle: dict[str, dict[str, Any]] = {}
    candidate_ids = list(dict.fromkeys(list(snaps.keys()) + list(catalog.keys())))
    for cid in candidate_ids:
        meta = catalog.get(cid, {})
        sym = str((snaps[cid].symbol if cid in snaps else meta.get("symbol", cid[:5]))).upper()
        if _is_excluded_pair(sym):
            continue
        df = db.get_price_history(cid, limit_days=95)
        if df is None or len(df) < 20:
            continue
        snap = snaps.get(cid)
        price = float(snap.price_usd) if (snap and snap.price_usd > 0) else float(df["price"].iloc[-1])
        chg = float(snap.change_24h_pct) if snap else round(float((df["price"].iloc[-1] / max(df["price"].iloc[-2], 1e-9) - 1.0) * 100.0), 2)
        vol = float(snap.volume_24h) if (snap and snap.volume_24h > 0) else float(df["volume"].iloc[-1] if "volume" in df.columns else 0.0)
        local_bundle[sym] = {
            "df": df,
            "price": price,
            "chg_24h": chg,
            "vol_24h": vol,
            "source": "sqlite_cache",
        }
    return local_bundle, "Baza lokalna SQLite (cache/offline)"


def _score_asset_nlp(
    coingecko_id: str,
    symbol: str,
    keywords: list[str],
    news_items: list[NewsItem],
    macro: BehavioralMacroSnapshot,
) -> tuple[float, int, bool, str, str, str]:
    """
    Wyznacza sentyment NLP dla konkretnego coina na podstawie bieżących wiadomości ze SQLite.
    Zwraca: (nlp_score, direct_count, has_negative_shock, top_title, top_source, top_url).
    """
    direct_hits: list[NewsItem] = []
    macro_scores: list[float] = []
    sym_pat = re.compile(rf"\b{re.escape(symbol.lower())}\b") if len(symbol) >= 3 else None

    for item in news_items or []:
        tags_low = {t.lower() for t in (item.asset_tags or [])}
        text_low = f"{item.title or ''} {item.summary or ''}".lower()
        is_direct = (
            coingecko_id.lower() in tags_low
            or symbol.lower() in tags_low
            or any(kw in text_low for kw in keywords if len(kw) >= 4)
            or (sym_pat is not None and bool(sym_pat.search(text_low)))
        )
        if is_direct:
            direct_hits.append(item)
        elif "macro" in tags_low or "geopolitics" in tags_low or "crypto" in tags_low:
            macro_scores.append(item.gpr_adjusted_score)

    if direct_hits:
        # Ważona średnia po rzetelności źródła i sile sentymentu
        w_sum = 0.0
        s_sum = 0.0
        for idx, it in enumerate(direct_hits[:12]):
            rec_w = math.exp(-0.12 * idx) * max(0.5, it.source_reliability)
            s_sum += it.gpr_adjusted_score * rec_w
            w_sum += rec_w
        avg_nlp = s_sum / max(w_sum, 1e-6)
        # Wybierz najważniejszy nagłówek (największy |gpr_adjusted_score|)
        top = max(direct_hits[:12], key=lambda x: (abs(x.gpr_adjusted_score), x.source_reliability))
        has_neg_shock = any(it.gpr_adjusted_score <= -0.45 for it in direct_hits[:8]) or avg_nlp <= -0.35
        return (
            round(float(max(-1.0, min(1.0, avg_nlp))), 3),
            len(direct_hits),
            has_neg_shock,
            top.title or "",
            top.source or "",
            top.url or "",
        )

    # Brak bezpośredniego newsa o tym altcoinie -> łagodnie tłumione tło makro/krypto
    macro_avg = (sum(macro_scores[:25]) / len(macro_scores[:25])) * 0.45 if macro_scores else 0.0
    if macro.gpr_is_elevated and macro_avg < 0:
        macro_avg = max(-0.5, macro_avg * 1.15)
    return round(float(max(-1.0, min(1.0, macro_avg))), 3), 0, False, "", "", ""


def evaluate_opportunity(
    symbol: str,
    price_df: pd.DataFrame,
    price_usd: float,
    change_24h_pct: float,
    volume_24h_usd: float,
    news_items: list[NewsItem],
    macro: BehavioralMacroSnapshot,
    *,
    catalog: dict[str, dict[str, Any]] | None = None,
    portfolio_ids: set[str] | None = None,
    watchlist_ids: set[str] | None = None,
    rec_by_id: dict[str, Recommendation] | None = None,
    data_source: str = "binance_live",
) -> MarketOpportunity | None:
    """Wyznacza kompletny, niezależny od portfela profil okazji (matematyka + NLP) dla jednego aktywa."""
    if price_df is None or len(price_df) < 20:
        return None

    cid, name, sector, keywords = _meta_for_symbol(symbol, catalog=catalog)
    eng = AnalyticalEngine()
    daily = eng._normalize_to_daily(price_df)
    if len(daily) < 20:
        return None
    df = eng.enrich_dataframe(daily)
    tech = eng.analyze_asset(cid, symbol, daily)

    closes = df["price"].astype(float)
    last_p = float(price_usd) if price_usd > 0 else float(closes.iloc[-1])
    if last_p <= 0:
        return None

    # 1. Z-Score względem okna 60D (lub całego dostępnego szeregu, jeśli <60D)
    win_z = closes.tail(min(60, len(closes)))
    mean_z = float(win_z.mean())
    std_z = float(win_z.std()) if len(win_z) >= 5 else 0.0
    z_score_60 = (last_p - mean_z) / std_z if std_z > 1e-12 else 0.0

    # 2. Pasma Bollingera (20D, 2 sigma, odchylenie populacyjne ddof=0 wg Bollingera 2001) -> %B
    win_bb = closes.tail(20)
    bb_mid = float(win_bb.mean())
    bb_std = float(win_bb.std(ddof=0)) if len(win_bb) >= 5 else 0.0
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_pct_b = (last_p - bb_lower) / max(bb_upper - bb_lower, 1e-12) if bb_std > 1e-12 else 0.5

    # 3. Rabat od szczytu 90D oraz potencjał powrotu do SMA50 (lub szczytu 90D)
    highs_col = df["high"].astype(float) if ("high" in df.columns and df["high"].notna().any()) else closes
    high_90d = float(highs_col.tail(min(90, len(df))).max())
    drawdown_90d_pct = ((last_p / high_90d) - 1.0) * 100.0 if high_90d > 0 else 0.0

    # Matematyczny filtr nieznanych stablecoinów (cena ~1 USD i minimalna zmienność 90D)
    low_90d = float(closes.tail(min(90, len(df))).min())
    range_90d_pct = ((high_90d / max(low_90d, 1e-12)) - 1.0) * 100.0
    if 0.96 <= last_p <= 1.04 and range_90d_pct < 3.5:
        return None

    sma50 = float(tech.sma_long) if tech.sma_long else mean_z
    sma20 = float(tech.sma_short) if tech.sma_short else bb_mid
    upside_to_sma50_pct = ((sma50 / last_p) - 1.0) * 100.0 if last_p > 0 else 0.0

    # 4. Oscylatory i impet (filtr spadającego noża)
    rsi = float(tech.rsi) if tech.rsi is not None else 50.0
    rsi_prev = float(df["rsi"].iloc[-2]) if ("rsi" in df.columns and len(df) >= 2 and pd.notna(df["rsi"].iloc[-2])) else rsi
    wr = float(tech.williams_r) if tech.williams_r is not None else -50.0
    adx = float(tech.adx_14) if tech.adx_14 is not None else 18.0
    atr_pct = float(tech.atr_pct) if tech.atr_pct is not None else 3.5
    var95 = float(tech.var_95_daily_pct)

    macd_hist = float(tech.macd_hist) if tech.macd_hist is not None else 0.0
    macd_hist_prev = (
        float(df["macd_hist"].iloc[-2])
        if ("macd_hist" in df.columns and len(df) >= 2 and pd.notna(df["macd_hist"].iloc[-2]))
        else macd_hist
    )
    macd_improving = macd_hist > macd_hist_prev

    vol_s = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0.0, index=df.index)
    vol_ma20 = float(vol_s.tail(20).mean()) if len(vol_s) >= 5 else 0.0
    vol_ratio = float(vol_s.iloc[-1] / vol_ma20) if vol_ma20 > 0 else 1.0

    is_falling_knife = (
        last_p < sma20
        and macd_hist < 0
        and (not macd_improving)
        and (change_24h_pct <= -2.2 or (adx >= 28.0 and rsi < 33.0))
    )
    # Wzajemna rozłączność: aktywo zakwalifikowane jako „spadający nóż” nie może jednocześnie
    # otrzymać premii za wyhamowanie spadku.
    is_stabilizing = (not is_falling_knife) and (
        macd_improving
        or (rsi_prev < 32.0 and rsi > rsi_prev + 0.8)
        or (change_24h_pct >= 0.6 and z_score_60 <= -0.8)
    )

    # 5. Sentyment NLP dla tego aktywa + kontrariański kontekst Fear & Greed
    nlp_score, direct_news_n, has_neg_shock, top_hl, top_src, top_url = _score_asset_nlp(
        cid, symbol, keywords, news_items, macro
    )
    fg = float(macro.fear_greed_value)

    # ==========================================================
    # POD-WYNIK A: Powrót do średniej / Statystyczna okazja cenowa (0..100)
    # ==========================================================
    val_pts = 35.0
    # Z-Score (60D)
    if z_score_60 <= -1.8:
        val_pts += 24.0
    elif z_score_60 <= -1.3:
        val_pts += 18.0
    elif z_score_60 <= -0.8:
        val_pts += 11.0
    elif z_score_60 >= 1.2:
        val_pts -= 16.0

    # Bollinger %B
    if bb_pct_b <= 0.05:
        val_pts += 14.0
    elif bb_pct_b <= 0.20:
        val_pts += 9.0
    elif bb_pct_b >= 0.88:
        val_pts -= 14.0

    # RSI(14) + Williams %R
    if rsi <= 28.0:
        val_pts += 16.0
    elif rsi <= 35.0:
        val_pts += 11.0
    elif rsi <= 42.0:
        val_pts += 5.0
    elif rsi >= 70.0:
        val_pts -= 18.0

    if wr <= -82.0:
        val_pts += 6.0

    # Rabat od szczytu 90D (słodki punkt: -18% do -60%; bez premii dla skrajnych załamań > -80%)
    if -65.0 <= drawdown_90d_pct <= -25.0:
        val_pts += 9.0
    elif -25.0 < drawdown_90d_pct <= -14.0:
        val_pts += 5.0

    # Filtr „spadającego noża” vs potwierdzenie wyhamowania
    if is_stabilizing and z_score_60 <= -0.7:
        val_pts += 10.0
    if is_falling_knife:
        val_pts -= 11.0
    if has_neg_shock:
        val_pts -= 16.0

    # Relacja potencjału odbicia do zmienności dziennej (upside / ATR)
    if upside_to_sma50_pct >= 10.0 and atr_pct > 0 and (upside_to_sma50_pct / atr_pct) >= 2.5:
        val_pts += 5.0

    value_score = float(max(0.0, min(100.0, val_pts)))

    # ==========================================================
    # POD-WYNIK B: Wybicie trendowe / Momentum Breakout (0..100)
    # ==========================================================
    mom_pts = 32.0
    if last_p > sma20:
        mom_pts += 14.0
    if tech.ma_crossover == "GOLDEN_CROSS":
        mom_pts += 15.0
    elif sma20 > sma50:
        mom_pts += 12.0
    if last_p < sma20 and last_p < sma50:
        mom_pts -= 16.0

    if macd_hist > 0 and macd_improving:
        mom_pts += 14.0
    elif macd_hist > 0 or macd_improving:
        mom_pts += 6.0
    else:
        mom_pts -= 8.0

    # Zdrowe RSI dla wybicia (48..68 — przegrzanie >73 karane!)
    if 48.0 <= rsi <= 68.0:
        mom_pts += 12.0
    elif rsi > 73.0:
        mom_pts -= 18.0
    elif rsi < 38.0:
        mom_pts -= 8.0

    if vol_ratio >= 1.35 and change_24h_pct > 0.5:
        mom_pts += 10.0
    elif vol_ratio >= 1.10 and change_24h_pct > 0:
        mom_pts += 5.0

    if adx >= 22.0 and last_p > sma20:
        mom_pts += 6.0
    if has_neg_shock:
        mom_pts -= 18.0

    momentum_score = float(max(0.0, min(100.0, mom_pts)))

    # ==========================================================
    # POD-WYNIK C: NLP & Kontekst Behawioralny (0..100, waga 30%)
    # ==========================================================
    nlp_0_100 = 50.0 + nlp_score * 42.0
    # Kontrariańska korekta Fear & Greed: strach wspiera okazje Mean-Reversion (bez skandalu), euforia ostrzega
    if fg <= 25.0 and value_score >= momentum_score and not has_neg_shock:
        nlp_0_100 += 9.0
    elif fg >= 78.0:
        nlp_0_100 -= 12.0
    if macro.gpr_is_elevated and nlp_score < -0.15:
        nlp_0_100 -= 8.0
    nlp_0_100 = float(max(0.0, min(100.0, nlp_0_100)))

    # Łączny wynik okazji (0..100)
    dom_math = max(value_score, momentum_score)
    opp_score = round(float(max(0.0, min(100.0, 0.70 * dom_math + 0.30 * nlp_0_100))), 1)

    # Klasyfikacja typu okazji
    is_overbought = (rsi >= 72.0 and bb_pct_b >= 0.90) or (z_score_60 >= 2.2 and bb_pct_b >= 0.90)
    if is_overbought:
        verdict = "PRZEGRZANE · CZEKAJ"
        short_badge = "PRZEGRZANE"
        tone = "warn"
        setup_kind = "OVERBOUGHT"
    elif momentum_score >= value_score and opp_score >= 64.0 and not has_neg_shock:
        if opp_score >= 75.0:
            verdict = "SILNA OKAZJA · WYBICIE"
            short_badge = "SILNE WYBICIE"
        else:
            verdict = "OKAZJA · WYBICIE"
            short_badge = "WYBICIE"
        tone = "good"
        setup_kind = "BREAKOUT"
    elif value_score >= 58.0 and opp_score >= 58.0:
        if is_falling_knife or has_neg_shock:
            verdict = "OBSERWUJ · SPADAJĄCY NÓŻ"
            short_badge = "SPADAJĄCY NÓŻ"
            tone = "warn"
            setup_kind = "FALLING_KNIFE"
        elif opp_score >= 73.0:
            verdict = "SILNA OKAZJA · WYPRZEDANIE"
            short_badge = "SILNA OKAZJA"
            tone = "good"
            setup_kind = "MEAN_REVERSION"
        else:
            verdict = "OKAZJA · WYPRZEDANIE"
            short_badge = "WYPRZEDANIE"
            tone = "gold"
            setup_kind = "MEAN_REVERSION"
    elif opp_score >= 53.0:
        verdict = "KANDYDAT · OBSERWUJ"
        short_badge = "OBSERWUJ"
        tone = "neutral"
        setup_kind = "NEUTRAL"
    else:
        verdict = "BRAK WYRAŹNEJ OKAZJI"
        short_badge = "NEUTRALNE"
        tone = "neutral"
        setup_kind = "NEUTRAL"

    # Czytelne, oparte na twardych liczbach uzasadnienie
    pts: list[str] = []
    if setup_kind in {"MEAN_REVERSION", "FALLING_KNIFE"}:
        pts.append(
            f"**Statystyczne dyskonto:** Z-Score(60D) = **{z_score_60:+.2f}σ**, Bollinger %B = **{bb_pct_b:.2f}**, "
            f"rabat od szczytu 90D: **{drawdown_90d_pct:+.1f}%** (potencjał powrotu do SMA50: **{upside_to_sma50_pct:+.1f}%**)."
        )
        stab_txt = (
            "Widoczne wczesne wyhamowanie spadku (poprawa histogramu MACD / odbicie RSI)."
            if is_stabilizing
            else "Uwaga: impet spadkowy nadal przyspiesza (ryzyko łapania spadającego noża — lepiej czekać na potwierdzenie lub rozłożyć wejście w transzach DCA)."
        )
        pts.append(f"**Oscylatory i impet:** RSI(14) = **{rsi:.1f}**, Williams %R = **{wr:.0f}**, ATR = **{atr_pct:.2f}%**. {stab_txt}")
    elif setup_kind == "BREAKOUT":
        pts.append(
            f"**Trend i wybicie:** Kurs powyżej SMA20, RSI(14) = **{rsi:.1f}** (zdrowy impet bez przegrzania), "
            f"ADX(14) = **{adx:.1f}**, wolumen **{vol_ratio:.2f}×** średniej 20D."
        )
        pts.append(
            f"**Ryzyko i zmienność:** Dzienne ATR = **{atr_pct:.2f}%**, VaR 95% (1D) = **{var95:.2f}%**, "
            f"dystans od szczytu 90D = **{drawdown_90d_pct:+.1f}%**."
        )
    else:
        pts.append(
            f"**Obraz ilościowy:** Z-Score(60D) = **{z_score_60:+.2f}σ**, RSI(14) = **{rsi:.1f}**, "
            f"Bollinger %B = **{bb_pct_b:.2f}**, rabat od szczytu 90D = **{drawdown_90d_pct:+.1f}%**."
        )

    if direct_news_n > 0:
        pts.append(
            f"**Sentyment NLP ({direct_news_n} wzmianek):** wynik **{nlp_score:+.2f}** (po korekcie GPR). "
            f"Kluczowy nagłówek ({top_src}): „{top_hl[:110]}”."
        )
    else:
        fg_note = " (skrajny strach sprzyja kontrariańskiemu szukaniu okazji)" if fg <= 25 else ""
        pts.append(
            f"**Kontekst NLP i Makro:** brak negatywnych szoków specyficznych dla {symbol}; tło rynkowe NLP = **{nlp_score:+.2f}**, "
            f"Fear & Greed = **{fg:.0f}/100**{fg_note}."
        )

    # Kontrast względem portfela (edukacyjna przejrzystość dla użytkownika)
    in_port = bool(portfolio_ids and cid in portfolio_ids)
    in_wl = bool(watchlist_ids and cid in watchlist_ids)
    port_act = rec_by_id[cid].action if (rec_by_id and cid in rec_by_id) else ""
    contrast = ""
    if in_port and port_act in {"SPRZEDAJ", "WSTRZYMAJ SIĘ"} and setup_kind in {"MEAN_REVERSION", "FALLING_KNIFE", "BREAKOUT"}:
        contrast = (
            f"W zakładce Portfel masz już {symbol} i Agent zaleca „{port_act}” (ochrona istniejącego kapitału i kontrola VaR/trendu). "
            f"Tutaj oceniamy wyłącznie atrakcyjność wejścia dla nowego kapitału od zera."
        )
    elif in_port:
        contrast = f"Aktywo znajduje się już w Twoim portfelu (bieżąca decyzja portfelowa: {port_act or 'TRZYMAJ'})."
    elif in_wl:
        contrast = f"Aktywo jest na Twojej liście śledzonych (decyzja matrycy: {port_act or '—'})."
    else:
        contrast = "Spoza Twojej listy śledzonych — wykryte automatycznie przez skaner szerokiego rynku."

    return MarketOpportunity(
        symbol=symbol.upper(),
        coingecko_id=cid,
        name=name,
        sector=sector,
        price_usd=last_p,
        change_24h_pct=round(float(change_24h_pct), 2),
        volume_24h_usd=float(volume_24h_usd),
        opportunity_score=opp_score,
        value_score=round(value_score, 1),
        momentum_score=round(momentum_score, 1),
        nlp_score=nlp_score,
        verdict=verdict,
        short_badge=short_badge,
        tone=tone,
        setup_kind=setup_kind,
        z_score_60=round(z_score_60, 2),
        bb_pct_b=round(bb_pct_b, 2),
        rsi_14=round(rsi, 1),
        williams_r=round(wr, 1),
        adx_14=round(adx, 1),
        atr_pct=round(atr_pct, 2),
        var_95_pct=round(var95, 2),
        drawdown_90d_pct=round(drawdown_90d_pct, 1),
        upside_to_sma50_pct=round(upside_to_sma50_pct, 1),
        vol_ratio_20d=round(vol_ratio, 2),
        is_falling_knife=is_falling_knife,
        is_stabilizing=is_stabilizing,
        direct_news_count=direct_news_n,
        top_headline=top_hl,
        top_headline_source=top_src,
        top_headline_url=top_url,
        rationale_points=pts,
        in_portfolio=in_port,
        in_watchlist=in_wl,
        portfolio_action=port_act,
        portfolio_contrast=contrast,
        description=get_asset_description(symbol, name, sector),
        data_source=data_source,
    )


def scan_market_opportunities(
    db: DatabaseManager,
    macro: BehavioralMacroSnapshot | None = None,
    *,
    portfolio_ids: set[str] | None = None,
    watchlist_ids: set[str] | None = None,
    recommendations: list[Recommendation] | None = None,
    offline_mode: bool = False,
    max_assets: int = 32,
) -> tuple[list[MarketOpportunity], str]:
    """
    Skanuje szeroki rynek kryptowalut i zwraca posortowaną listę okazji
    (najwyższy wynik matematyczno-NLP na górze) oraz etykietę źródła danych.
    """
    catalog = db.get_asset_catalog()
    active_wl = set(watchlist_ids if watchlist_ids is not None else db.get_active_watchlist())
    port_set = set(portfolio_ids or set())
    rec_map = {r.coingecko_id: r for r in (recommendations or db.get_latest_recommendations(limit=40))}
    news_items = db.get_news_items(limit=250)

    if macro is None:
        fg_df = db.get_macro_series("FEAR_GREED", limit=1)
        gpr_df = db.get_macro_series("GPR", limit=30)
        fg_val = float(fg_df["value"].iloc[-1]) if not fg_df.empty else 50.0
        gpr_val = float(gpr_df["value"].iloc[-1]) if not gpr_df.empty else 100.0
        gpr_ma = float(gpr_df["value"].mean()) if not gpr_df.empty else 100.0
        macro = BehavioralMacroSnapshot(
            fear_greed_value=fg_val,
            gpr_value=gpr_val,
            gpr_ma_30=gpr_ma,
            gpr_spike_ratio=round(gpr_val / max(gpr_ma, 1.0), 3),
            gpr_is_elevated=(gpr_val / max(gpr_ma, 1.0)) >= 1.25,
        )

    extra_syms = [
        str(catalog.get(cid, {}).get("symbol", "")).upper()
        for cid in (port_set | active_wl)
        if catalog.get(cid, {}).get("symbol")
    ]
    bundle, source_lbl = fetch_broad_market_ohlcv(
        db=db,
        extra_symbols=extra_syms,
        max_assets=max_assets,
        offline_mode=offline_mode,
    )

    opportunities: list[MarketOpportunity] = []
    for sym, data in bundle.items():
        opp = evaluate_opportunity(
            symbol=sym,
            price_df=data["df"],
            price_usd=data["price"],
            change_24h_pct=data["chg_24h"],
            volume_24h_usd=data["vol_24h"],
            news_items=news_items,
            macro=macro,
            catalog=catalog,
            portfolio_ids=port_set,
            watchlist_ids=active_wl,
            rec_by_id=rec_map,
            data_source=data.get("source", "binance_live"),
        )
        if opp is not None:
            opportunities.append(opp)

    # Sortowanie: najpierw potwierdzone okazje (WYBICIE / WYPRZEDANIE), potem OBSERWUJ, wg wyniku 0..100
    kind_rank = {
        "BREAKOUT": 3,
        "MEAN_REVERSION": 3,
        "FALLING_KNIFE": 2,
        "NEUTRAL": 1,
        "OVERBOUGHT": 0,
    }
    opportunities.sort(
        key=lambda o: (kind_rank.get(o.setup_kind, 1), o.opportunity_score, o.volume_24h_usd),
        reverse=True,
    )
    return opportunities, source_lbl
