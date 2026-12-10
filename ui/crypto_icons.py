"""
Wektorowe ikony kryptowalut (SVG 48x48 -> data URI) o spójnej stylistyce Swiss Soft.
Działają natychmiast (0 ms), także w trybie offline, bez limitów zapytań i bez rozmycia
zarówno w tabelach Streamlit (st.column_config.ImageColumn), jak i w kartach HTML.
"""

from __future__ import annotations

import base64
from functools import lru_cache
import hashlib


# Oficjalne kolory bazowe + proste, natychmiast rozpoznawalne wektory SVG w przestrzeni 48x48
_BRAND_COLORS: dict[str, str] = {
    "BTC": "#F7931A",
    "WBTC": "#28282B",
    "ETH": "#627EEA",
    "SOL": "#111111",
    "LINK": "#2A5ADA",
    "USDT": "#26A17B",
    "USDC": "#2775CA",
    "PAXG": "#D48806",
    "BNB": "#F0B90B",
    "XRP": "#111111",
    "ADA": "#0033AD",
    "AVAX": "#E84142",
    "DOT": "#E6007A",
    "DOGE": "#C2A633",
    "UNI": "#FF007A",
    "ARB": "#28A0F0",
    "MATIC": "#8247E5",
    "POL": "#8247E5",
    "LTC": "#345D9D",
    "SUI": "#4DA2FF",
    "TON": "#0098EA",
    "AAVE": "#8B5CF6",
    "ATOM": "#2E3148",
    "NEAR": "#111111",
    "OP": "#FF0420",
    "PEPE": "#3C8D2F",
    "SHIB": "#F08C00",
    "TRX": "#EB0029",
    "XLM": "#111111",
}

_FALLBACK_COLORS = ["#111111", "#0E7490", "#0A7A3E", "#4F46E5", "#9A5200", "#7C2D12", "#334155"]


def _clean_symbol(raw: str) -> str:
    s = (raw or "?").strip().upper()
    if "—" in s:
        s = s.split("—", 1)[0].strip()
    if "(" in s:
        s = s.split("(", 1)[0].strip()
    return s.split()[0] if s.split() else "?"


def get_crypto_brand_color(symbol: str) -> str:
    sym = _clean_symbol(symbol)
    if sym in _BRAND_COLORS:
        return _BRAND_COLORS[sym]
    h = int(hashlib.md5(sym.encode("utf-8")).hexdigest()[:6], 16)
    return _FALLBACK_COLORS[h % len(_FALLBACK_COLORS)]


def _build_svg_inner(sym: str) -> tuple[str, str]:
    """Zwraca (tło_koła, wewnętrzny_wektor_SVG) dla podanego tickera."""
    bg = get_crypto_brand_color(sym)

    if sym == "BTC":
        inner = (
            '<text x="24" y="32" text-anchor="middle" fill="#FFFFFF" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="25">₿</text>'
        )
        return bg, inner

    if sym == "WBTC":
        inner = (
            '<circle cx="24" cy="24" r="17" fill="none" stroke="#F7931A" stroke-width="2.5"/>'
            '<text x="24" y="31" text-anchor="middle" fill="#F7931A" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="21">₿</text>'
        )
        return bg, inner

    if sym == "ETH":
        inner = (
            '<polygon points="24,8 14,24.5 24,30 34,24.5" fill="#FFFFFF" fill-opacity="0.95"/>'
            '<polygon points="24,8 24,30 34,24.5" fill="#DCE4FF" fill-opacity="0.75"/>'
            '<polygon points="24,32.5 14,27 24,40 34,27" fill="#FFFFFF" fill-opacity="0.9"/>'
            '<polygon points="24,32.5 24,40 34,27" fill="#DCE4FF" fill-opacity="0.7"/>'
        )
        return bg, inner

    if sym == "SOL":
        inner = (
            '<defs><linearGradient id="solg" x1="0" y1="1" x2="1" y2="0">'
            '<stop offset="0%" stop-color="#00FFA3"/><stop offset="100%" stop-color="#DC1FFF"/>'
            '</linearGradient></defs>'
            '<polygon points="14,17 34,17 37,13 17,13" fill="url(#solg)"/>'
            '<polygon points="11,26 31,26 34,22 14,22" fill="url(#solg)"/>'
            '<polygon points="14,35 34,35 37,31 17,31" fill="url(#solg)"/>'
        )
        return bg, inner

    if sym == "LINK":
        inner = (
            '<polygon points="24,10 35,16.5 35,31.5 24,38 13,31.5 13,16.5" '
            'fill="none" stroke="#FFFFFF" stroke-width="4.2" stroke-linejoin="miter"/>'
        )
        return bg, inner

    if sym == "USDT":
        inner = (
            '<path d="M13 15h22v4.5h-8.5V35h-5V19.5H13V15z" fill="#FFFFFF"/>'
            '<ellipse cx="24" cy="23.5" rx="11.5" ry="3.2" fill="none" stroke="#FFFFFF" stroke-width="2.2"/>'
        )
        return bg, inner

    if sym == "USDC":
        inner = (
            '<circle cx="24" cy="24" r="15" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-dasharray="18 6"/>'
            '<text x="24" y="31" text-anchor="middle" fill="#FFFFFF" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="22">$</text>'
        )
        return bg, inner

    if sym == "PAXG":
        inner = (
            '<polygon points="14,30 18,18 30,18 34,30" fill="#FFFFFF" fill-opacity="0.22" stroke="#FFFFFF" stroke-width="2"/>'
            '<text x="24" y="29" text-anchor="middle" fill="#FFFFFF" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="14">Au</text>'
        )
        return bg, inner

    if sym == "BNB":
        inner = (
            '<polygon points="24,10 30,16 24,22 18,16" fill="#111111"/>'
            '<polygon points="24,26 30,32 24,38 18,32" fill="#111111"/>'
            '<polygon points="10,24 16,18 22,24 16,30" fill="#111111"/>'
            '<polygon points="26,24 32,18 38,24 32,30" fill="#111111"/>'
            '<polygon points="24,20 28,24 24,28 20,24" fill="#111111"/>'
        )
        return bg, inner

    if sym == "XRP":
        inner = (
            '<path d="M13 13l8.5 8.5a3.5 3.5 0 0 0 5 0L35 13M13 35l8.5-8.5a3.5 3.5 0 0 1 5 0L35 35" '
            'fill="none" stroke="#FFFFFF" stroke-width="3.6" stroke-linecap="square"/>'
        )
        return bg, inner

    if sym == "ADA":
        inner = (
            '<circle cx="24" cy="24" r="3.5" fill="#FFFFFF"/>'
            '<circle cx="24" cy="14" r="2.3" fill="#FFFFFF"/><circle cx="24" cy="34" r="2.3" fill="#FFFFFF"/>'
            '<circle cx="15.3" cy="19" r="2.3" fill="#FFFFFF"/><circle cx="32.7" cy="19" r="2.3" fill="#FFFFFF"/>'
            '<circle cx="15.3" cy="29" r="2.3" fill="#FFFFFF"/><circle cx="32.7" cy="29" r="2.3" fill="#FFFFFF"/>'
        )
        return bg, inner

    if sym == "AVAX":
        inner = (
            '<polygon points="21,12 11,34 18,34 24,21 27,27 23,34 31,34" fill="#FFFFFF"/>'
            '<polygon points="31,24 26,34 36,34" fill="#FFFFFF"/>'
        )
        return bg, inner

    if sym == "DOT":
        inner = (
            '<circle cx="24" cy="13" r="3.4" fill="#FFFFFF"/><circle cx="24" cy="35" r="3.4" fill="#FFFFFF"/>'
            '<circle cx="14.5" cy="18.5" r="3.4" fill="#FFFFFF"/><circle cx="33.5" cy="18.5" r="3.4" fill="#FFFFFF"/>'
            '<circle cx="14.5" cy="29.5" r="3.4" fill="#FFFFFF"/><circle cx="33.5" cy="29.5" r="3.4" fill="#FFFFFF"/>'
        )
        return bg, inner

    if sym == "TON":
        inner = (
            '<polygon points="13,15 35,15 24,36" fill="none" stroke="#FFFFFF" stroke-width="3.2" stroke-linejoin="miter"/>'
            '<line x1="24" y1="15" x2="24" y2="35" stroke="#FFFFFF" stroke-width="2.6"/>'
        )
        return bg, inner

    if sym == "SUI":
        inner = (
            '<path d="M24 11 C17 20 14 24 14 29 A10 10 0 0 0 34 29 C34 24 31 20 24 11 Z" '
            'fill="none" stroke="#FFFFFF" stroke-width="3"/>'
        )
        return bg, inner

    if sym == "DOGE":
        inner = (
            '<text x="24" y="32" text-anchor="middle" fill="#FFFFFF" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="24">Ð</text>'
        )
        return bg, inner

    if sym == "LTC":
        inner = (
            '<text x="24" y="32" text-anchor="middle" fill="#FFFFFF" '
            'font-family="Arial,Helvetica,sans-serif" font-weight="900" font-size="24">Ł</text>'
        )
        return bg, inner

    # Czytelny wektorowy monogram dla dowolnego innego aktywa
    label = sym[:3] if len(sym) <= 3 else sym[:2]
    fsize = 15 if len(label) == 3 else 18
    inner = (
        f'<text x="24" y="30" text-anchor="middle" fill="#FFFFFF" '
        f'font-family="Consolas,Arial,sans-serif" font-weight="800" font-size="{fsize}">{label}</text>'
    )
    return bg, inner


@lru_cache(maxsize=256)
def get_crypto_icon_svg(symbol: str) -> str:
    """Zwraca kompletny kod SVG 48x48 z cienką czarną obwódką Swiss."""
    sym = _clean_symbol(symbol)
    bg, inner = _build_svg_inner(sym)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 48 48">'
        f'<circle cx="24" cy="24" r="22" fill="{bg}" stroke="#111111" stroke-width="2.2"/>'
        f'{inner}'
        f'</svg>'
    )


@lru_cache(maxsize=256)
def get_crypto_icon_data_uri(symbol: str) -> str:
    """Zwraca natychmiastowy data URI (SVG base64) gotowy dla st.column_config.ImageColumn oraz <img>."""
    svg_bytes = get_crypto_icon_svg(symbol).encode("utf-8")
    b64 = base64.b64encode(svg_bytes).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def render_crypto_icon_img(symbol: str, size: int = 20) -> str:
    """Zwraca gotowy tag <img> z wektorową ikoną kryptowaluty do osadzenia w HTML."""
    uri = get_crypto_icon_data_uri(symbol)
    sym = _clean_symbol(symbol)
    return (
        f'<img class="crypto-ico" src="{uri}" width="{size}" height="{size}" '
        f'alt="{sym}" style="width:{size}px;height:{size}px;vertical-align:middle;" />'
    )


def render_email_crypto_dot(symbol: str) -> str:
    """Kompaktowy, kompatybilny z każdym klientem poczty kolorowy badge ikony kryptowaluty do raportu HTML."""
    sym = _clean_symbol(symbol)
    bg = get_crypto_brand_color(sym)
    fg = "#111111" if sym == "BNB" else "#FFFFFF"
    glyph = {"BTC": "₿", "WBTC": "₿", "ETH": "◆", "USDT": "₮", "USDC": "$", "DOGE": "Ð", "LTC": "Ł", "PAXG": "Au"}.get(
        sym, sym[:2]
    )
    return (
        f"<span style='display:inline-block;width:22px;height:22px;line-height:22px;text-align:center;"
        f"background:{bg};color:{fg};border:1px solid #111111;border-radius:50%;font-family:Arial,sans-serif;"
        f"font-size:11px;font-weight:900;vertical-align:middle;margin-right:7px;'>{glyph}</span>"
    )
