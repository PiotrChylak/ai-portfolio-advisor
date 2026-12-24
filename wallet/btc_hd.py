"""
Czysto-pythonowy moduł kryptograficzny dla portfeli Bitcoin HD (Watch-Only / Read-Only):
Obsługuje klucze rozszerzone (Extended Public Keys):
  - zpub... (BIP-84 Native SegWit -> adresy bc1q...)
  - ypub... (BIP-49 Nested SegWit -> adresy 3...)
  - xpub... (BIP-44 Legacy -> adresy 1..., z opcją wyprowadzenia także bc1q/3 dla eksportów Ledger Live)

100% Read-Only: wykonuje wyłącznie nieutwardzoną derywację kluczy publicznych CKDpub (BIP-32).
Jawnie blokuje klucze prywatne (xprv / yprv / zprv), aby chronić użytkownika.
"""

from __future__ import annotations

import hashlib
import hmac
import struct


# Parametry krzywej eliptycznej secp256k1 (Bitcoin)
_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8
_G = (_GX, _GY)

_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_MAP = {ch: idx for idx, ch in enumerate(_B58_ALPHABET)}
_BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"

# Wersje kluczy rozszerzonych Bitcoin Mainnet
EXT_PUB_VERSIONS: dict[bytes, str] = {
    bytes.fromhex("0488b21e"): "xpub",  # BIP-44 Legacy (1...)
    bytes.fromhex("049d7cb2"): "ypub",  # BIP-49 Nested SegWit (3...)
    bytes.fromhex("04b24746"): "zpub",  # BIP-84 Native SegWit (bc1q...)
}

EXT_PRV_PREFIXES = ("xprv", "yprv", "zprv", "tprv", "uprv", "vprv")


def _b58_encode(data: bytes) -> str:
    num = int.from_bytes(data, "big")
    chars: list[str] = []
    while num > 0:
        num, rem = divmod(num, 58)
        chars.append(_B58_ALPHABET[rem])
    pad = 0
    for b in data:
        if b == 0:
            pad += 1
        else:
            break
    return "1" * pad + "".join(reversed(chars))


def _b58_decode(s: str) -> bytes | None:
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


def _b58check_encode(payload: bytes) -> str:
    chk = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    return _b58_encode(payload + chk)


def _b58check_decode(s: str) -> bytes | None:
    raw = _b58_decode(s)
    if raw is None or len(raw) < 5:
        return None
    payload, chk = raw[:-4], raw[-4:]
    if hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4] != chk:
        return None
    return payload


def _ripemd160_pure(data: bytes) -> bytes:
    """
    Czysto pythonowa implementacja RIPEMD-160 (ISO/IEC 10118-3) jako fallback dla OpenSSL 3.0+
    na kontenerach Linux (Google Cloud Run), gdzie `hashlib.new("ripemd160")` jest wyłączone.
    """
    def _rol(x: int, n: int) -> int:
        return ((x << n) | (x >> (32 - n))) & 0xFFFFFFFF

    def _f(j: int, x: int, y: int, z: int) -> int:
        if j < 16:
            return x ^ y ^ z
        if j < 32:
            return (x & y) | (~x & z)
        if j < 48:
            return (x | ~y) ^ z
        if j < 64:
            return (x & z) | (y & ~z)
        return x ^ (y | ~z)

    r1 = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
          3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
          4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13]
    r2 = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
          15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
          12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11]
    s1 = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
          11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
          9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6]
    s2 = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
          9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
          8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11]
    k1 = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E]
    k2 = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000]

    msg = bytearray(data)
    bit_len = len(msg) * 8
    msg.append(0x80)
    while (len(msg) % 64) != 56:
        msg.append(0)
    msg += struct.pack("<Q", bit_len)

    h0, h1, h2, h3, h4 = 0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0
    for off in range(0, len(msg), 64):
        x = struct.unpack("<16I", msg[off : off + 64])
        a1, b1, c1, d1, e1 = h0, h1, h2, h3, h4
        a2, b2, c2, d2, e2 = h0, h1, h2, h3, h4
        for j in range(80):
            t1 = (_rol((a1 + _f(j, b1, c1, d1) + x[r1[j]] + k1[j // 16]) & 0xFFFFFFFF, s1[j]) + e1) & 0xFFFFFFFF
            a1, e1, d1, c1, b1 = e1, d1, _rol(c1, 10), b1, t1
            t2 = (_rol((a2 + _f(79 - j, b2, c2, d2) + x[r2[j]] + k2[j // 16]) & 0xFFFFFFFF, s2[j]) + e2) & 0xFFFFFFFF
            a2, e2, d2, c2, b2 = e2, d2, _rol(c2, 10), b2, t2
        t = (h1 + c1 + d2) & 0xFFFFFFFF
        h1 = (h2 + d1 + e2) & 0xFFFFFFFF
        h2 = (h3 + e1 + a2) & 0xFFFFFFFF
        h3 = (h4 + a1 + b2) & 0xFFFFFFFF
        h4 = (h0 + b1 + c2) & 0xFFFFFFFF
        h0 = t
    return struct.pack("<5I", h0, h1, h2, h3, h4)


def _hash160(data: bytes) -> bytes:
    sha = hashlib.sha256(data).digest()
    try:
        return hashlib.new("ripemd160", sha).digest()
    except ValueError:
        return _ripemd160_pure(sha)


# ------------------------------------------------------------------
# Arytmetyka krzywej secp256k1
# ------------------------------------------------------------------
def _point_add(p1: tuple[int, int] | None, p2: tuple[int, int] | None) -> tuple[int, int] | None:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and y1 != y2:
        return None
    if x1 == x2:
        lam = (3 * x1 * x1 * pow(2 * y1, _P - 2, _P)) % _P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % _P, _P - 2, _P)) % _P
    x3 = (lam * lam - x1 - x2) % _P
    y3 = (lam * (x1 - x3) - y1) % _P
    return (x3, y3)


def _point_mul(k: int, point: tuple[int, int] = _G) -> tuple[int, int] | None:
    k = k % _N
    if k == 0:
        return None
    res: tuple[int, int] | None = None
    addend: tuple[int, int] | None = point
    while k:
        if k & 1:
            res = _point_add(res, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return res


def _decompress_pubkey(pub33: bytes) -> tuple[int, int]:
    if len(pub33) != 33 or pub33[0] not in (2, 3):
        raise ValueError("Niepoprawny skompresowany klucz publiczny secp256k1.")
    x = int.from_bytes(pub33[1:], "big")
    y_sq = (pow(x, 3, _P) + 7) % _P
    y = pow(y_sq, (_P + 1) // 4, _P)
    if (y * y) % _P != y_sq:
        raise ValueError("Punkt nie leży na krzywej secp256k1.")
    if (y & 1) != (pub33[0] & 1):
        y = _P - y
    return (x, y)


def _compress_pubkey(pt: tuple[int, int]) -> bytes:
    x, y = pt
    prefix = b"\x02" if (y % 2 == 0) else b"\x03"
    return prefix + x.to_bytes(32, "big")


# ------------------------------------------------------------------
# Kodowanie Bech32 (BIP-173 dla adresów bc1q...)
# ------------------------------------------------------------------
def _bech32_polymod(values: list[int]) -> int:
    gen = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            if (b >> i) & 1:
                chk ^= gen[i]
    return chk


def _bech32_hrp_expand(hrp: str) -> list[int]:
    return [ord(x) >> 5 for x in hrp] + [0] + [ord(x) & 31 for x in hrp]


def _convertbits(data: bytes, frombits: int, tobits: int, pad: bool = True) -> list[int]:
    acc = 0
    bits = 0
    ret: list[int] = []
    maxv = (1 << tobits) - 1
    for b in data:
        acc = (acc << frombits) | b
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad and bits:
        ret.append((acc << (tobits - bits)) & maxv)
    return ret


def encode_p2wpkh_bech32(pubkey_hash20: bytes, hrp: str = "bc") -> str:
    """Koduje 20-bajtowy HASH160 w adres Native SegWit Bech32 (bc1q...)."""
    data = [0] + _convertbits(pubkey_hash20, 8, 5, pad=True)
    values = _bech32_hrp_expand(hrp) + data
    polymod = _bech32_polymod(values + [0, 0, 0, 0, 0, 0]) ^ 1
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    return hrp + "1" + "".join(_BECH32_CHARSET[d] for d in (data + checksum))


def pubkey_to_btc_address(pub33: bytes, addr_type: str = "zpub") -> str:
    """Konwertuje 33-bajtowy klucz publiczny na adres Bitcoin zgodny z typem konta (zpub/ypub/xpub)."""
    h160 = _hash160(pub33)
    if addr_type == "zpub":
        return encode_p2wpkh_bech32(h160, hrp="bc")
    if addr_type == "ypub":
        # P2SH-P2WPKH: HASH160(OP_0 <20-byte-key-hash>)
        redeem = b"\x00\x14" + h160
        return _b58check_encode(b"\x05" + _hash160(redeem))
    # xpub -> BIP-44 P2PKH (1...)
    return _b58check_encode(b"\x00" + h160)


# ------------------------------------------------------------------
# Parsowanie i derywacja BIP-32 (CKDpub — wyłącznie klucze publiczne)
# ------------------------------------------------------------------
def is_private_extended_key(value: str) -> bool:
    """Wykrywa prywatny klucz rozszerzony (xprv/yprv/zprv), który NIGDY nie powinien być podawany."""
    s = (value or "").strip()
    return s.startswith(EXT_PRV_PREFIXES) and len(s) >= 100


def parse_extended_pubkey(ext_key: str) -> dict | None:
    """
    Waliduje i parsuje klucz rozszerzony xpub / ypub / zpub.
    Zwraca słownik {kind, depth, chain_code, pubkey} albo None przy błędnym kluczu.
    """
    s = (ext_key or "").strip()
    if not s or len(s) < 100 or len(s) > 120:
        return None
    if is_private_extended_key(s):
        return None
    payload = _b58check_decode(s)
    if payload is None or len(payload) != 78:
        return None
    version = payload[:4]
    kind = EXT_PUB_VERSIONS.get(version)
    if not kind:
        return None
    depth = payload[4]
    chain_code = payload[13:45]
    pubkey = payload[45:78]
    try:
        _decompress_pubkey(pubkey)
    except Exception:
        return None
    return {
        "kind": kind,
        "depth": depth,
        "chain_code": chain_code,
        "pubkey": pubkey,
    }


def ckd_pub(pubkey: bytes, chain_code: bytes, index: int) -> tuple[bytes, bytes]:
    """Nieutwardzona derywacja potomnego klucza publicznego BIP-32 (CKDpub, index < 2^31)."""
    if index < 0 or index >= 0x80000000:
        raise ValueError("CKDpub wspiera wyłącznie nieutwardzone indeksy (0 .. 2^31 - 1).")
    data = pubkey + struct.pack(">I", index)
    digest = hmac.new(chain_code, data, hashlib.sha512).digest()
    il = int.from_bytes(digest[:32], "big")
    ir = digest[32:]
    if il >= _N:
        raise ValueError("Rzadki nieprawidłowy skalar BIP-32 (il >= n).")
    parent_pt = _decompress_pubkey(pubkey)
    child_pt = _point_add(_point_mul(il, _G), parent_pt)
    if child_pt is None:
        raise ValueError("Nieprawidłowy punkt w nieskończoności BIP-32.")
    return _compress_pubkey(child_pt), ir


def derive_btc_addresses(
    ext_key: str,
    change: int = 0,
    start_index: int = 0,
    count: int = 10,
    addr_type_override: str | None = None,
) -> list[str]:
    """
    Wyprowadza `count` kolejnych adresów Bitcoin z klucza konta (xpub/ypub/zpub)
    dla gałęzi zewnętrznej (change=0, adresy odbiorcze) lub wewnętrznej (change=1, adresy resztowe).
    """
    parsed = parse_extended_pubkey(ext_key)
    if parsed is None:
        return []
    addr_type = addr_type_override or parsed["kind"]
    branch_pub, branch_cc = ckd_pub(parsed["pubkey"], parsed["chain_code"], change)
    addresses: list[str] = []
    for idx in range(start_index, start_index + count):
        child_pub, _ = ckd_pub(branch_pub, branch_cc, idx)
        addresses.append(pubkey_to_btc_address(child_pub, addr_type=addr_type))
    return addresses
