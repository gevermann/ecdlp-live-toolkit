"""Derive the ecdlp.live daily challenge public key Q from a drand quicknet beacon.

Pure stdlib implementation of the ecdlp.live RFC 9380 challenge derivation
(hash_to_curve, expand_message_xmd SHA-256, SSWU or SVDW, random-oracle 2-point
sum, cofactor clearing).
"""
import hashlib
import json
import urllib.request
from datetime import datetime, timezone

CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS = 1692803367
PERIOD = 3
RELAYS = [
    "https://api.drand.sh",
    "https://drand.cloudflare.com",
    "https://api2.drand.sh",
    "https://api3.drand.sh",
]

# id: (p, a, b, n, h, gx, gy, map, L, zSigned)
CURVES = {
    "ecdlp-36": (0xffffffffb, 0xffffffff8, 0x21, 0xffff911cb, 1, 0x2, 0x3f3f2025c, "sswu", 21, -5),
    "ecdlp-52": (0xfffffffffff53, 0xfffffffffff50, 0x7c, 0xffffff93b7551, 1, 0x2, 0xbaa6a51ea47ae, "sswu", 23, -3),
    "ecdlp-64": (0xffffffffffffff43, 0xffffffffffffff40, 0x93, 0xfffffffff4110c1d, 1, 0x4, 0xc8ff979844ad4580, "sswu", 24, 7),
    "ecdlp-80": (0xffffffffffffffffffbf, 0xffffffffffffffffffbc, 0x5, 0xfffffffffe820ef79bab, 1, 0x7, 0x1112b53010172edf2664, "sswu", 26, -4),
    "ecdlp-96": (0xffffffffffffffffffffffef, 0xffffffffffffffffffffffec, 0x49, 0xffffffffffffc9e15e67db59, 1, 0x2, 0x6eaad194bd901851b2f6cfaa, "sswu", 28, -4),
    "ss-36": (0x3ffffff373, 1, 0, 0xffffffcdd, 4, 0x5, 0x12ef4e02f8, "svdw", 21, -1),
    "ss-52": (0x3ffffffffffac3, 1, 0, 0xffffffffffeb1, 4, 0x6, 0x12bd3ad70c8a42, "svdw", 23, -1),
    "ss-68": (0xc9a5eb21bf1ad0167, 1, 0, 0xeefd8873d903557, 216, 0x19, 0x5ff68a210bab86a18, "svdw", 25, 1),
    "ss-128": (0x91e871f6ce770231df3fcc62d6ef8a9b, 1, 0, 0x247a1c7db39dc08c77cff318b5bbe2a7, 4, 0xb, 0x144770100b24a018c5569eb310504222, "svdw", 32, 4),
    "bn-96": (0x800edc33324abaad30caa07b, 0, 3, 0x800edc33324a059dbcf2a185, 1, 1, 2, "svdw", 28, 1),
    "mnt4-126": (0x33596ba8606bb014d1f9f66e65d97751, 0x33596ba8606bb014d1f9f66e65d9774e, 0x229a572ee5271aecdb2b04ac17a13bb9,
                 0x33596ba8606bb01544a140ea0926d901, 1, 0x4, 0x19e86a464e2088c96dec50506c955514, "sswu", 32, -7),
    "mnt6-124": (0x0e9a93c834234c2431400a30c6eb34c5, 0x073d4d36b842b49dd347b163ba234c45, 0x04d388cf2581cdbe8cda76427c17882e,
                 0x0e9a93c834234c246e64e13b4e5969b7, 1, 0x5, 0x0648a382f6f3d6663018f19f0a027c24, "sswu", 32, 6),
}
_SUITE = {"ecdlp-36": "ECDLP36", "ecdlp-52": "ECDLP52", "ecdlp-64": "ECDLP64",
          "ecdlp-80": "ECDLP80", "ecdlp-96": "ECDLP96", "ss-36": "SS36", "ss-52": "SS52",
          "ss-68": "SS68", "ss-128": "SS128", "bn-96": "BN96G1", "mnt4-126": "MNT4126G1", "mnt6-124": "MNT6124G1"}


def _dst(curve_id):
    m = "SVDW" if CURVES[curve_id][7] == "svdw" else "SSWU"
    return ("ECDLP.LIVE-V1-with-%s_XMD:SHA-256_%s_RO_" % (_SUITE[curve_id], m)).encode()


# ---------------- drand ----------------
def fetch_drand(round):
    last = None
    for base in RELAYS:
        url = "%s/%s/public/%d" % (base, CHAIN, round)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ecdlp-live-toolkit/0.1"})
            with urllib.request.urlopen(req, timeout=20) as r:
                d = json.loads(r.read())
            sig = d["signature"]
            got_round = int(d["round"])
            if got_round != round:
                raise ValueError("round mismatch: got %d, want %d" % (got_round, round))
            rnd = hashlib.sha256(bytes.fromhex(sig)).hexdigest()
            if d.get("randomness") and d["randomness"].lower() != rnd:
                raise ValueError("randomness != sha256(signature)")
            return {"round": got_round, "randomness": rnd, "signature": sig}
        except Exception as e:  # try next relay
            last = e
    raise RuntimeError("all drand relays failed: %r" % (last,))


def round_for_date(iso_date):
    y, m, d = map(int, iso_date.split("-"))
    mid = int(datetime(y, m, d, tzinfo=timezone.utc).timestamp())
    diff = mid - GENESIS
    if diff < 0:
        raise ValueError("date predates drand quicknet genesis")
    return -(-diff // PERIOD) + 1


# ---------------- RFC 9380 helpers ----------------
_R_IN_PAD = bytes(64)


def _expand_message_xmd_prime(msg, dst_prime, len_in_bytes):
    ell = -(-len_in_bytes // 32)
    if ell > 255:
        raise ValueError("expand_message_xmd: bad sizes")
    b0 = hashlib.sha256(_R_IN_PAD + msg + len_in_bytes.to_bytes(2, "big") + b"\x00" + dst_prime).digest()
    b1 = hashlib.sha256(b0 + b"\x01" + dst_prime).digest()
    if ell == 1:
        return b1[:len_in_bytes]
    b0_int = int.from_bytes(b0, "big")
    if ell == 2:
        b2 = hashlib.sha256((b0_int ^ int.from_bytes(b1, "big")).to_bytes(32, "big") + b"\x02" + dst_prime).digest()
        return (b1 + b2)[:len_in_bytes]
    out = [b1]
    prev = b1
    for i in range(2, ell + 1):
        prev = hashlib.sha256((b0_int ^ int.from_bytes(prev, "big")).to_bytes(32, "big") + bytes([i]) + dst_prime).digest()
        out.append(prev)
    return b"".join(out)[:len_in_bytes]


def expand_message_xmd(msg, dst, len_in_bytes):
    if len(dst) > 255:
        raise ValueError("expand_message_xmd: bad sizes")
    return _expand_message_xmd_prime(msg, dst + bytes([len(dst)]), len_in_bytes)


def _sqrt(a, p):
    a %= p
    if a == 0:
        return 0
    if p & 3 == 3:
        return pow(a, (p + 1) >> 2, p)
    if pow(a, (p - 1) >> 1, p) != 1:
        return 0
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) >> 1, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) >> 1, p)
    while t != 1:
        tt, i = t, 0
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, (b * b) % p, (t * b * b) % p, (r * b) % p
    return r


def _inv(a, p):
    return pow(a % p, -1, p)


def _add(P, Q, p, a):
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P
    x2, y2 = Q
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * _inv(2 * y1, p) % p
    else:
        lam = (y2 - y1) * _inv(x2 - x1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def _mul(P, k, p, a):
    acc = None
    while k > 0:
        if k & 1:
            acc = _add(acc, P, p, a)
        P = _add(P, P, p, a)
        k >>= 1
    return acc


def _map_sswu(p, a, b, z, u):
    tv1 = z * u * u % p
    tv2 = (tv1 * tv1 + tv1) % p
    tv3 = b * (tv2 + 1) % p
    tv4 = a * (-tv2 % p if tv2 != 0 else z) % p
    tv6sq = tv4 * tv4 % p
    gx1num = ((tv3 * tv3 + a * tv6sq) * tv3 + b * tv6sq * tv4) % p
    v = tv6sq * tv4 % p
    ratio = gx1num * _inv(v, p) % p
    y1 = _sqrt(ratio, p)
    if y1 * y1 % p == ratio:
        xnum, y = tv3, y1
    else:
        y1 = _sqrt(z * ratio, p)
        xnum, y = tv1 * tv3 % p, tv1 * u % p * y1 % p
    if (u & 1) != (y & 1):
        y = -y % p
    return (xnum * _inv(tv4, p) % p, y)


def _svdw_consts(p, a, b, z):
    c1 = (z * z * z + a * z + b) % p
    c2 = (-z * _inv(2, p)) % p
    t = (3 * z * z + 4 * a) % p
    c3 = _sqrt(-c1 * t, p)
    if c3 & 1:
        c3 = -c3 % p
    c4 = (-4 * c1 % p * _inv(t, p)) % p
    return (c1, c2, c3, c4)


def _map_svdw(p, a, b, z, u, consts=None):
    if consts is None:
        c1, c2, c3, c4 = _svdw_consts(p, a, b, z)
    else:
        c1, c2, c3, c4 = consts
    half_p = (p - 1) >> 1
    tv1i = u * u % p * c1 % p
    tv2 = (1 + tv1i) % p
    tv1 = (1 - tv1i) % p
    tv12 = (tv1 * tv2) % p
    tv3 = 0 if tv12 == 0 else _inv(tv12, p)
    tv4 = u * tv1 % p * tv3 % p * c3 % p
    x1 = (c2 - tv4) % p
    gx1 = (x1 * x1 * x1 + a * x1 + b) % p
    if gx1 == 0 or pow(gx1, half_p, p) == 1:
        x, gx = x1, gx1
    else:
        x2 = (c2 + tv4) % p
        gx2 = (x2 * x2 * x2 + a * x2 + b) % p
        if gx2 == 0 or pow(gx2, half_p, p) == 1:
            x, gx = x2, gx2
        else:
            t3 = (tv2 * tv2 % p * tv3) % p
            x = (t3 * t3 % p * c4 + z) % p
            gx = (x * x * x + a * x + b) % p
    y = _sqrt(gx, p)
    if (u & 1) != (y & 1):
        y = -y % p
    return (x, y)


def _build_precomp():
    pre = {}
    for cid, (p, a, b, n, h, _gx, _gy, mp, L, zs) in CURVES.items():
        dst = _dst(cid)
        dst_prime = dst + bytes([len(dst)])
        z = zs % p
        consts = _svdw_consts(p, a, b, z) if mp == "svdw" else None
        pre[cid] = (p, a, b, n, h, mp, L, 2 * L, z, dst_prime, consts)
    return pre


_PRECOMP = _build_precomp()
_LAST_MSG = None


def round_message(round, signature_hex):
    key = (round, signature_hex)
    cached = _LAST_MSG
    if cached is not None and cached[0] == key:
        return cached[1]
    randomness = hashlib.sha256(bytes.fromhex(signature_hex)).digest()
    msg = b"ecdlp.live:v1:round:" + str(round).encode() + b":" + randomness
    globals()["_LAST_MSG"] = (key, msg)
    return msg


def derive_q_from_msg(curve_id, msg, check=True):
    p, a, b, n, h, mp, L, two_L, z, dst_prime, consts = _PRECOMP[curve_id]
    uni = _expand_message_xmd_prime(msg, dst_prime, two_L)
    u0 = int.from_bytes(uni[:L], "big") % p
    u1 = int.from_bytes(uni[L:], "big") % p
    if mp == "sswu":
        Q = _add(_map_sswu(p, a, b, z, u0), _map_sswu(p, a, b, z, u1), p, a)
    else:
        Q = _add(_map_svdw(p, a, b, z, u0, consts), _map_svdw(p, a, b, z, u1, consts), p, a)
    if h > 1 and Q is not None:
        Q = _mul(Q, h, p, a)
    if Q is None:
        raise ValueError("hash_to_curve produced point at infinity")
    x, y = Q
    if check:
        # on the midnight hot path we pass check=False: submit() verifies d*G==Q and
        # the server checks the key, so the slow n*Q scalar-mult is not needed here.
        assert (y * y - (x ** 3 + a * x + b)) % p == 0, "Q not on curve"
        assert _mul(Q, n, p, a) is None, "n*Q != O"
    return x, y


def derive_all_curves(round, signature_hex, curves=None, check=False):
    msg = round_message(round, signature_hex)
    targets = CURVES if curves is None else curves
    return {cid: derive_q_from_msg(cid, msg, check=check) for cid in targets}


def derive_q(curve_id, round, signature_hex, check=True):
    return derive_q_from_msg(curve_id, round_message(round, signature_hex), check=check)


if __name__ == "__main__":
    import sys
    date = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    r = round_for_date(date)
    d = fetch_drand(r)
    for c in CURVES:
        x, y = derive_q(c, r, d["signature"])
        print(c, date, r, hex(x), hex(y))
