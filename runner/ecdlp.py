"""Curve parameters, point arithmetic, BSGS, and ECDSA signing (P1363, low-s) for ecdlp.live."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import secrets
import sys
from typing import Optional, Tuple

_COMMON_DIR = Path(__file__).resolve().parent.parent / "solvers" / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))

try:
    import py_nt as _py_nt
except ImportError:
    _py_nt = None

Point = Optional[Tuple[int, int]]

CURVES = {
    'ecdlp-36': dict(p=2**36 - 5, b=33, n=0xffff911cb, G=(2, 0x3f3f2025c), nb=5),
    'ecdlp-52': dict(p=0x000fffffffffff53, b=124, n=0x000ffffff93b7551, G=(2, 0x000baa6a51ea47ae), nb=7),
    'ecdlp-64': dict(p=0xffffffffffffff43, b=147, n=0xfffffffff4110c1d, G=(4, 0xc8ff979844ad4580), nb=8),
    'ecdlp-80': dict(p=2**80 - 65, b=5, n=0xfffffffffe820ef79bab, G=(7, 0x1112b53010172edf2664), nb=10),
    'ecdlp-96': dict(p=2**96 - 17, b=73, n=0xffffffffffffc9e15e67db59, G=(2, 0x6eaad194bd901851b2f6cfaa), nb=12),  # a = p-3
    'eccp-109': dict(
        p=0x1bd579792b380b5b521e6d9fb599, a=0xfd4c926fd178e9805e663021744,
        b=0x153d3cbb508ffe3a7f31ff4faffd, n=0x1bd579792b380b049c4d13a75ae5,
        G=(0x4cc974ebbcbfdc3636feb9f11c7, 0x7611b0eb1229c0bfc5f35521692), nb=14,
    ),
    'secp112r1': dict(
        p=0xdb7c2abf62e35e668076bead208b, a=0xdb7c2abf62e35e668076bead2088,
        b=0x659ef8ba043916eede8911702b22, n=0xdb7c2abf62e35e7628dfac6561c5,
        G=(0x9487239995a5ee76b55f9c2f098, 0xa89ce5af8724c0a23e0e0ff77500), nb=14,
    ),
    'curve125': dict(
        p=0x1ffffffffffffffffffffffffffffff7, a=0x15555555555555555555555341571e0f,
        b=0xf684bda12f684bda1308f79f3c0fd9b, n=0x7fffffffffffffff86372349fbba0eb,
        G=(0x15555555555555555555555555562a79, 0xb976324a6df18ef4c6bca2f90249a7e), nb=16,
    ),
    'secp144k1': dict(
        p=0xfffffffffffffffffffffffffffffffff8b3, a=0, b=7,
        n=0xfffffffffffffffffe75f6f0f0c72fe841d1,
        G=(0xb33f4f69a88768a79d3f029c3928d61ff18d, 0x29c5fdf724157d6b1bcca8a783ff6d7676c3), nb=18,
    ),
    'p160': dict(
        p=0xffffffffffffffffffffffffffffffff7fffffff, a=0xffffffffffffffffffffffffffffffff7ffffffc,
        b=0x1c97befc54bd7a8b65acf89f81d4d4adc565fa45, n=0x100000000000000000001f4c8f927aed3ca752257,
        G=(0x4a96b5688ef573284664698968c38bb913cbfc82, 0x23a628553168947d59dcc912042351377ac5fb32), nb=21,
    ),
    'p192': dict(
        p=0xfffffffffffffffffffffffffffffffeffffffffffffffff, a=0xfffffffffffffffffffffffffffffffefffffffffffffffc,
        b=0x64210519e59c80e70fa7e9ab72243049feb8deecc146b9b1, n=0xffffffffffffffffffffffff99def836146bc9b1b4d22831,
        G=(0x188da80eb03090f67cbf20eb43a18800f4ff0afd82ff1012, 0x7192b95ffc8da78631011ed6b24cdd573f977a11e794811), nb=24,
    ),
    'bn-160': dict(
        p=0xffffffda48afd02cccf4fe550dc1ddf3f4046e43, a=0, b=3,
        n=0xffffffda48afd02cccf3fe550dd4bad595810cdd, G=(1, 2), nb=20,
    ),
    # supersingular y^2 = x^3 + x, cofactor 4; ECDSA over the prime-order subgroup
    'ss-36': dict(p=2**38 - 3213, a=1, b=0, n=0xffffffcdd, G=(5, 0x12ef4e02f8), nb=5),
    'ss-52': dict(p=2**54 - 1341, a=1, b=0, n=0xffffffffffeb1, G=(6, 0x12bd3ad70c8a42), nb=7),
    # supersingular y^2 = x^3 + x, cofactor 216; 68-bit field, 60-bit prime subgroup.
    # First curve here whose field exceeds 64 bits -- see solvers/small/field68.inc.
    'ss-68': dict(p=0xc9a5eb21bf1ad0167, a=1, b=0, n=0xeefd8873d903557,
                  G=(0x19, 0x5ff68a210bab86a18), nb=8),
    'ss-128': dict(
        p=0x91e871f6ce770231df3fcc62d6ef8a9b, a=1, b=0,
        n=0x247a1c7db39dc08c77cff318b5bbe2a7,
        G=(0xb, 0x144770100b24a018c5569eb310504222), nb=16,
    ),
    'ss-192': dict(
        p=0xa51058bcd34160fc58257cbb0a1d6caa51175124e9fb106b, a=1, b=0,
        n=0x2944162f34d0583f16095f2ec2875b2a9445d4493a7ec41b,
        G=(0xa, 0x1166767a3f18f3918c41770a3011b094e97ad0fbd9bb6bae), nb=24,
    ),
    'ss-224': dict(
        p=0xb58d5eb90ae6ae40242a7206f06e0fc53ed251897ca7a10c8a91a81b, a=1, b=0,
        n=0x2d6357ae42b9ab90090a9c81bc1b83f14fb494625f29e84322a46a07,
        G=(0x5, 0x5161daf40de37b5bb1827faa1c7fffd6a9bab585ad352e172d33e5f3), nb=28,
    ),
    'ss-256': dict(
        p=0xaf3284467eae6496fafdf4d5083dd823803c95d4be09905c5002cfd9e54d458b, a=1, b=0,
        n=0x2bcca1119fab9925bebf7d35420f7608e00f25752f8264171400b3f679535163,
        G=(0x5, 0x64929ddd8aad8db897b103b93d1ce2142f4d012a7dbafa78d193b0728d79df3e), nb=32,
    ),
    'ss-320': dict(
        p=0xe2af2849c7f34136bc504ee7c6df83c25199bc51672ef7e662e8a69d24194c40ffa0eb2faa743df3, a=1, b=0,
        n=0x38abca1271fcd04daf1413b9f1b7e0f094666f1459cbbdf998ba29a7490653103fe83acbea9d0f7d,
        G=(0x6, 0x5af0f2681583b15ffdb56ef4a3aff97c00702e698634cc9caa05c19026c34df4bdca77ae3fab4676), nb=40,
    ),
    'ss-384': dict(
        p=0xbaec132c88743609ff6b1efa5bd37a5e2db0d1668e9e29d1cacaa4b0db95460c0de5ca65547e047d5a7c7ebb7431238b, a=1, b=0,
        n=0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3,
        G=(0x4, 0x27cc58d0b2b6f0ef1e7b37ca08eb4b342d81f3f2cf9670736e87ce747e8c9a547382ab5d6e82546290e932ebcb5b2e7f), nb=48,
    ),
    'ss-512': dict(
        p=0xb37b0f66791cecccab01f7a0339b81ef06870b10af4ad39bfc72ec66ba83e158cc1dee19f691a4a703ae0c117ff472aed89b2d738cf40399c26210aee9dcb5db, a=1, b=0,
        n=0x2cdec3d99e473b332ac07de80ce6e07bc1a1c2c42bd2b4e6ff1cbb19aea0f85633077b867da46929c0eb83045ffd1cabb626cb5ce33d00e67098842bba772d77,
        G=(0x9, 0x24213b934383fa702f5693c9bf645702d72c4e1e2f67ae112c36e72cdb42cdd644ea31e57a9f3624eccd5f936e25b6ab426976a0b32571bfd59ba6c1c95498),
        nb=64, sig_hash='sha512',
    ),
    'ss-512-trapdoor': dict(
        p=0xbbe964628f889b0348e7a03116afdc5c9c938672609c1e5b3a5aa9273535fcfd795b3325fdbe3144b353e36985c6b0e98b521d035f63468c900cf6f188c4492b, a=1, b=0,
        n=0x110500d62f8b146394371ae2312a1a9498b6ec51946d4435843ad65310345b4d3e5491ac66931d5ef80831c6b7b01cbc668b23212e21311c49887d14121,
        G=(0x7397ed30b8dc4902a3c6acb885251332372bb9a71e813fc6b20bdd0b37f056b42a25043d3a0e37a1d4547053f1538c6ad8c0ed1d2cacc6702c4d7971adfed54a,
           0xa67acfc97a57ad21cae84a1e1847b08c622a8bcb7f911732d03f13c303ea16e812a0c23f419e93682a383ded34476d0232c1bd3fc3b5412e7cfeb78ed1057402),
        nb=62, sig_hash='sha512',
    ),
    'bn-96': dict(p=0x800edc33324abaad30caa07b, a=0, b=3, n=0x800edc33324a059dbcf2a185, G=(1, 2), nb=12),
    'mnt4-126': dict(p=0x33596ba8606bb014d1f9f66e65d97751, b=0x229a572ee5271aecdb2b04ac17a13bb9,
                     n=0x33596ba8606bb01544a140ea0926d901, G=(4, 0x19e86a464e2088c96dec50506c955514), nb=16),
    'mnt4-298': dict(
        p=0x3bcf7bcd473a266249da7b0548ecaeec9635d1330ea41a9e35e51200e12c90cd65a71660001, a=2,
        b=0x3545a27639415585ea4d523234fc3edd2a2070a085c7b980f4e9cd21a515d4b0ef528ec0fd5,
        n=0x3bcf7bcd473a266249da7b0548ecaeec9635cf44194fb494c07925d6ad3bb4334a400000001,
        G=(0x7a2caf82a1ba85213fe6ca3875aee86aba8f73d69060c4079492b948dea216b5b9c8d2af46,
           0x2db619461cc82672f7f159fec2e89d0148dcc9862d36778c1afd96a71e29cba48e710a48ab2), nb=38,
    ),
    'mnt6-124': dict(p=0x0E9A93C834234C2431400A30C6EB34C5, a=0x073D4D36B842B49DD347B163BA234C45,
                     b=0x04D388CF2581CDBE8CDA76427C17882E, n=0x0E9A93C834234C246E64E13B4E5969B7,
                     G=(5, 0x0648A382F6F3D6663018F19F0A027C24), nb=16),
    'mnt6-159': dict(
        p=0x6da035d6c365b49575d31c38205468fcfd6a65c5, a=0x4d435d10b8eab42c337b0a012a9ad2d823d4c2e8,
        b=0x4279bf796017095e72b303eed8b24b7685f83749, n=0x248abc9cebcc918727469694bc7f6b835b34c6fd,
        G=(0x28c5dff9f2eae5a3128e58ef8bce65919c57ca03, 0x4c9eceef2b7dda7dea5633be072f7c39673cb8ac), nb=20,
    ),
    'cp3-240': dict(
        p=0xbaca1639f4241c52b76306849f4c38f5fdc91c3ca837de60c77b984ce283,
        a=0xbaca1639f4241c52b76306849f4c38f5fdc91c3ca837de60c77b984ce260, b=0x62,
        n=0x2f785d58139ba7a7da292704123d69,
        G=(0xacc83d8fc322df37f2ed02576a3c04c0a00bc8e343a9f371d1ac982ec78e,
           0xb257e05e4f87387b8ac1f9f91605c4f4c1d89d87d2382263b1c64304793), nb=15,
    ),
    'bls12-184': dict(
        p=0xb551a9c27acd335b8b8e94ab0bb5d9923dd44d82589c4f, a=0, b=4,
        n=0xa7e999cce302f6ff19cd85de7627b71,
        G=(0x94a6a017efa689d2f46948f928a1cfa6492077c843f6ea,
           0xfe45b7f3727ef4a4529787e7520947fcd77cc6a37c0b2), nb=16,
    ),
    'bls12-256': dict(
        p=0xe37b46f4f7d348d1dd4c71fc5b0f54ed7e62ce5f08bf6aa9341bb2dbc44ee2d3, a=0, b=4,
        n=0xc3527c06dcef95cfe3619d6fd4794b9933905316431,
        G=(0x64d3dc3ead5f79cc6e02e79c06fe658eb4b85e0c0f5c2f1f30fbd76d542e14ce,
           0x9fd73484e8bbd18651dd896f06524e38b2a47de4d204f59a6788592cc394eb0c), nb=22,
    ),
    'bn-128': dict(
        p=0x800035859fb80c906d94fd828a58b687, a=0, b=3,
        n=0x800035859fb80c8fb88fe477193955c1, G=(1, 2), nb=16,
    ),
}

# Characteristic-3 curves y^2 = x^3 - x + b over GF(3^m) = GF(3)[t]/(t^m + c1*t^k + c0)
CHAR3_CURVES = {
    'char3-97': dict(
        m=97, k=12, c1=1, c0=2, b=1,
        q=0x357f023f0dc204f0cdc846ca921f1add8447283,
        n=0x7a46e0901f72546f8d3eba717e08644135de41,
        h=7,
        G=(0x00f3902a066c25186e135ae614a70238be4c89cc, 0x001a0291011561a66dbc44c4bde01e70173b29dc),
        nb=19, coord_bytes=20,
    ),
    'char3-163': dict(
        m=163, k=59, c1=2, c0=1, b=2,
        q=0x51824e66e76a1e71d84f88487f6c9762f16455bc4c171194169440131ea92759b,
        n=0x51824e66e76a1e71d84f88487f6c97632ff0fdd30a54ed1df8d81266f6adaebe5,
        h=1,
        G=(0x00b6a3d9791b9d7f2ee23e0de066dab4918cf00d4f56862f3979caa1bceb076f4b,
           0x041190ba85e1e8b886157b2c447ef74a9f682ce8228b435c8bacb6c4a13cac9d85),
        nb=33, coord_bytes=33,
    ),
}

ALL_CURVES = tuple(list(CURVES.keys()) + list(CHAR3_CURVES.keys()))

_SPREAD3 = tuple(sum(((x >> b) & 1) << (3 * b) for b in range(8)) for x in range(256))


def _gf3_add(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    t = a[0] ^ b[0]
    u = a[1] ^ b[1]
    return ((t & ~u) | (a[1] & b[1]), (u & ~t) | (a[0] & b[0]))


def _gf3_sub(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, int]:
    t = a[0] ^ b[1]
    u = a[1] ^ b[0]
    return ((t & ~u) | (a[1] & b[0]), (u & ~t) | (a[0] & b[1]))


def _gf3_neg(a: Tuple[int, int]) -> Tuple[int, int]:
    return (a[1], a[0])


def _gf3_reduce(p0: int, p1: int, m: int, k: int, c1: int, c0: int, top_mask: int) -> Tuple[int, int]:
    while (p0 | p1) >> m:
        h0 = p0 >> m
        h1 = p1 >> m
        p0 &= top_mask
        p1 &= top_mask
        # add (-c0) * h
        b0, b1 = (h1, h0) if c0 == 1 else (h0, h1)
        t = p0 ^ b0
        u = p1 ^ b1
        p0, p1 = (t & ~u) | (p1 & b1), (u & ~t) | (p0 & b0)
        # add (-c1) * (h << k)
        s0, s1 = (h1 << k, h0 << k) if c1 == 1 else (h0 << k, h1 << k)
        t = p0 ^ s0
        u = p1 ^ s1
        p0, p1 = (t & ~u) | (p1 & s1), (u & ~t) | (p0 & s0)
    return (p0, p1)


def _gf3_mul(a: Tuple[int, int], b: Tuple[int, int], m: int, k: int, c1: int, c0: int, top_mask: int) -> Tuple[int, int]:
    a0, a1 = a
    b0, b1 = b
    p0 = 0
    p1 = 0
    cur0 = b0
    while cur0:
        lsb = cur0 & -cur0
        sh = lsb.bit_length() - 1
        s0, s1 = a0 << sh, a1 << sh
        t = p0 ^ s0
        u = p1 ^ s1
        p0, p1 = (t & ~u) | (p1 & s1), (u & ~t) | (p0 & s0)
        cur0 ^= lsb
    cur1 = b1
    while cur1:
        lsb = cur1 & -cur1
        sh = lsb.bit_length() - 1
        s0, s1 = a1 << sh, a0 << sh
        t = p0 ^ s0
        u = p1 ^ s1
        p0, p1 = (t & ~u) | (p1 & s1), (u & ~t) | (p0 & s0)
        cur1 ^= lsb
    return _gf3_reduce(p0, p1, m, k, c1, c0, top_mask)


def _gf3_cube(a: Tuple[int, int], m: int, k: int, c1: int, c0: int, top_mask: int) -> Tuple[int, int]:
    a0, a1 = a
    p0 = 0
    p1 = 0
    shift = 0
    while a0 or a1:
        x0 = a0 & 0xFF
        x1 = a1 & 0xFF
        if x0:
            p0 |= _SPREAD3[x0] << shift
        if x1:
            p1 |= _SPREAD3[x1] << shift
        a0 >>= 8
        a1 >>= 8
        shift += 24
    return _gf3_reduce(p0, p1, m, k, c1, c0, top_mask)


def _gf3_frob_pow(a: Tuple[int, int], count: int, m: int, k: int, c1: int, c0: int, top_mask: int) -> Tuple[int, int]:
    for _ in range(count):
        a = _gf3_cube(a, m, k, c1, c0, top_mask)
    return a


def _gf3_inv(z: Tuple[int, int], m: int, k: int, c1: int, c0: int, top_mask: int) -> Tuple[int, int]:
    if z == (0, 0):
        raise ZeroDivisionError("GF(3^m) zero inverse")
    z2 = _gf3_mul(z, z, m, k, c1, c0, top_mask)
    w = _gf3_cube(z2, m, k, c1, c0, top_mask)  # z^6

    def prod3(cnt: int) -> Tuple[int, int]:
        if cnt == 1:
            return w
        half = cnt >> 1
        p = prod3(half)
        res = _gf3_mul(p, _gf3_frob_pow(p, half, m, k, c1, c0, top_mask), m, k, c1, c0, top_mask)
        if cnt & 1:
            res = _gf3_mul(w, _gf3_cube(res, m, k, c1, c0, top_mask), m, k, c1, c0, top_mask)
        return res

    return _gf3_mul(z, prod3(m - 1), m, k, c1, c0, top_mask)


def _gf3_sqrt(z: Tuple[int, int], m: int, k: int, c1: int, c0: int, top_mask: int) -> Optional[Tuple[int, int]]:
    if z == (0, 0):
        return (0, 0)
    z2 = _gf3_mul(z, z, m, k, c1, c0, top_mask)
    w = _gf3_cube(z2, m, k, c1, c0, top_mask)

    def prod9(cnt: int) -> Tuple[int, int]:
        if cnt == 1:
            return w
        half = cnt >> 1
        p = prod9(half)
        res = _gf3_mul(p, _gf3_frob_pow(p, 2 * half, m, k, c1, c0, top_mask), m, k, c1, c0, top_mask)
        if cnt & 1:
            res = _gf3_mul(w, _gf3_frob_pow(res, 2, m, k, c1, c0, top_mask), m, k, c1, c0, top_mask)
        return res

    y = _gf3_mul(z, prod9((m - 1) >> 1), m, k, c1, c0, top_mask)
    if _gf3_mul(y, y, m, k, c1, c0, top_mask) == z:
        return y
    return None


def _gf3_from_int(v: int, m: int) -> Tuple[int, int]:
    lo = 0
    hi = 0
    bit = 1
    for _ in range(m):
        v, trit = divmod(v, 3)
        if trit == 1:
            lo |= bit
        elif trit == 2:
            hi |= bit
        bit <<= 1
    return (lo, hi)


def _gf3_to_int(a: Tuple[int, int], m: int) -> int:
    lo, hi = a
    v = 0
    for i in range(m - 1, -1, -1):
        v *= 3
        if (lo >> i) & 1:
            v += 1
        elif (hi >> i) & 1:
            v += 2
    return v


def _gf3_sgn0(a: Tuple[int, int]) -> int:
    lo, hi = a
    nz = lo | hi
    if nz == 0:
        return 0
    lsb = nz & -nz
    return 1 if (lo & lsb) else 0


def _ecdsa_hash_int(msg: bytes, n: int, sig_hash: str = 'sha256') -> int:
    if sig_hash == 'sha512':
        digest = hashlib.sha512(msg).digest()
        digest_bits = 512
    elif sig_hash == 'sha256':
        digest = hashlib.sha256(msg).digest()
        digest_bits = 256
    else:
        raise ValueError(f'unsupported sig_hash: {sig_hash!r}')
    return (int.from_bytes(digest, 'big') >> max(0, digest_bits - n.bit_length())) % n


class Char3Curve:
    """Characteristic-3 curve ``y^2 = x^3 - x + b`` over ``GF(3^m)``."""

    def __init__(self, cid: str):
        c = CHAR3_CURVES[cid]
        self.id = cid
        self.m: int = c['m']
        self.k: int = c['k']
        self.c1: int = c['c1']
        self.c0: int = c['c0']
        self.b: int = c['b']
        self.q: int = c['q']
        self.p: int = c['q']  # field size alias
        self.a: int = -1
        self.n: int = c['n']
        self.h: int = c['h']
        self.G: Tuple[int, int] = c['G']
        self.nb: int = c['nb']
        self.coord_bytes: int = c['coord_bytes']
        self.sig_hash: str = c.get('sig_hash', 'sha256')
        self._top_mask = (1 << self.m) - 1
        self._b_el = (1, 0) if self.b == 1 else ((0, 1) if self.b == 2 else (0, 0))

    def _f_mul(self, u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[int, int]:
        return _gf3_mul(u, v, self.m, self.k, self.c1, self.c0, self._top_mask)

    def _f_cube(self, u: Tuple[int, int]) -> Tuple[int, int]:
        return _gf3_cube(u, self.m, self.k, self.c1, self.c0, self._top_mask)

    def _f_inv(self, u: Tuple[int, int]) -> Tuple[int, int]:
        return _gf3_inv(u, self.m, self.k, self.c1, self.c0, self._top_mask)

    def _to_el(self, v: int) -> Tuple[int, int]:
        return _gf3_from_int(v, self.m)

    def _to_int(self, el: Tuple[int, int]) -> int:
        return _gf3_to_int(el, self.m)

    def on_curve(self, P: Point) -> bool:
        if P is None:
            return True
        x_int, y_int = P
        if not (0 <= x_int < self.q and 0 <= y_int < self.q):
            return False
        x = self._to_el(x_int)
        y = self._to_el(y_int)
        lhs = self._f_mul(y, y)
        rhs = _gf3_add(_gf3_sub(self._f_cube(x), x), self._b_el)
        return lhs == rhs

    def _jdouble(self, pt):
        if pt is None:
            return None
        X, Y, Z = pt
        if Y == (0, 0) or Z == (0, 0):
            return None
        Z2 = self._f_mul(Z, Z)
        Z4 = self._f_mul(Z2, Z2)
        Y2 = self._f_mul(Y, Y)
        Y4 = self._f_mul(Y2, Y2)
        S = self._f_mul(X, Y2)
        X3 = _gf3_add(self._f_mul(Z4, Z4), S)
        Y3 = _gf3_add(self._f_mul(_gf3_neg(Z4), _gf3_sub(S, X3)), Y4)
        Z3 = _gf3_neg(self._f_mul(Y, Z))
        return (X3, Y3, Z3)

    def _jadd(self, p1, p2):
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        X1, Y1, Z1 = p1
        X2, Y2, Z2 = p2
        Z11 = self._f_mul(Z1, Z1)
        Z22 = self._f_mul(Z2, Z2)
        U1 = self._f_mul(X1, Z22)
        U2 = self._f_mul(X2, Z11)
        S1 = self._f_mul(Y1, self._f_mul(Z2, Z22))
        S2 = self._f_mul(Y2, self._f_mul(Z1, Z11))
        H = _gf3_sub(U2, U1)
        R = _gf3_sub(S2, S1)
        if H == (0, 0):
            return self._jdouble(p1) if R == (0, 0) else None
        H2 = self._f_mul(H, H)
        H3 = self._f_mul(H, H2)
        U1H2 = self._f_mul(U1, H2)
        X3 = _gf3_add(_gf3_sub(self._f_mul(R, R), H3), U1H2)
        Y3 = _gf3_sub(self._f_mul(R, _gf3_sub(U1H2, X3)), self._f_mul(S1, H3))
        Z3 = self._f_mul(H, self._f_mul(Z1, Z2))
        return (X3, Y3, Z3)

    def _jto_affine(self, pt) -> Point:
        if pt is None or pt[2] == (0, 0):
            return None
        zi = self._f_inv(pt[2])
        zi2 = self._f_mul(zi, zi)
        zi3 = self._f_mul(zi2, zi)
        return (self._to_int(self._f_mul(pt[0], zi2)), self._to_int(self._f_mul(pt[1], zi3)))

    def add(self, P: Point, Q: Point) -> Point:
        if P is None:
            return Q
        if Q is None:
            return P
        j1 = (self._to_el(P[0]), self._to_el(P[1]), (1, 0))
        j2 = (self._to_el(Q[0]), self._to_el(Q[1]), (1, 0))
        return self._jto_affine(self._jadd(j1, j2))

    def mul(self, k: int, P: Point) -> Point:
        if P is None or k == 0:
            return None
        px = self._to_el(P[0])
        py = self._to_el(P[1])
        if k < 0:
            py = _gf3_neg(py)
            k = -k
        R = None
        cur = (px, py, (1, 0))
        while k:
            if k & 1:
                R = self._jadd(R, cur)
            k >>= 1
            if k:
                cur = self._jdouble(cur)
        return self._jto_affine(R)

    def bsgs(self, Q: Point) -> Optional[int]:
        n = self.n
        m = math.isqrt(n) + 1
        baby = {}
        P = None
        for j in range(m):
            baby.setdefault(P, j)
            P = self.add(P, self.G)
        step = self.mul(n - m, self.G)
        R = Q
        for i in range(m):
            if R in baby:
                return (i * m + baby[R]) % n
            R = self.add(R, step)
        return None

    def sign(self, d: int, msg: bytes) -> str:
        n = self.n
        z = _ecdsa_hash_int(msg, n, self.sig_hash)
        while True:
            k = secrets.randbelow(n - 1) + 1
            pt = self.mul(k, self.G)
            if pt is None:
                continue
            r = pt[0] % n
            s = pow(k, -1, n) * (z + r * d) % n
            if r and s:
                break
        if s > n // 2:
            s = n - s
        Q = self.mul(d, self.G)
        w = pow(s, -1, n)
        X = self.add(self.mul(z * w % n, self.G), self.mul(r * w % n, Q))
        assert X is not None and X[0] % n == r
        return r.to_bytes(self.nb, 'big').hex() + s.to_bytes(self.nb, 'big').hex()

    def verify(self, Q: Point, msg: bytes, sig_hex: str) -> bool:
        raw = bytes.fromhex(sig_hex)
        if len(raw) != 2 * self.nb or Q is None or not self.on_curve(Q):
            return False
        if self.h > 1 and self.mul(self.n, Q) is not None:
            return False
        r = int.from_bytes(raw[:self.nb], 'big')
        s = int.from_bytes(raw[self.nb:], 'big')
        if not (1 <= r < self.n and 1 <= s <= self.n // 2):
            return False
        z = _ecdsa_hash_int(msg, self.n, self.sig_hash)
        w = pow(s, -1, self.n)
        X = self.add(self.mul(z * w % self.n, self.G), self.mul(r * w % self.n, Q))
        return X is not None and (X[0] % self.n) == r


class Curve:
    def __new__(cls, cid: str):
        if cid in CHAR3_CURVES:
            return Char3Curve(cid)
        return super().__new__(cls)

    def __init__(self, cid: str):
        c = CURVES[cid]
        self.id = cid
        self.p = c['p']
        self.a = c.get('a', c['p'] - 3) % c['p']
        self.b = c['b']
        self.n = c['n']
        self.G = c['G']
        self.nb = c['nb']
        self.sig_hash = c.get('sig_hash', 'sha256')

    def on_curve(self, P: Point) -> bool:
        if P is None:
            return True
        x, y = P
        if not (0 <= x < self.p and 0 <= y < self.p):
            return False
        return (y * y - x * x * x - self.a * x - self.b) % self.p == 0

    def add(self, P: Point, Q: Point) -> Point:
        if _py_nt is not None:
            return _py_nt.ec_add(P, Q, self.a, self.p)
        p = self.p
        if P is None:
            return Q
        if Q is None:
            return P
        if P[0] == Q[0]:
            if (P[1] + Q[1]) % p == 0:
                return None
            l = (3 * P[0] * P[0] + self.a) * pow(2 * P[1], -1, p) % p
        else:
            l = (Q[1] - P[1]) * pow(Q[0] - P[0], -1, p) % p
        x = (l * l - P[0] - Q[0]) % p
        return (x, (l * (P[0] - x) - P[1]) % p)

    def _jdouble(self, pt):
        if pt is None:
            return None
        p = self.p
        x, y, z = pt
        if y == 0 or z == 0:
            return None
        y2 = (y * y) % p
        s = (4 * x * y2) % p
        if self.a == p - 3:
            z2 = (z * z) % p
            m = (3 * (x - z2) * (x + z2)) % p
        else:
            z2 = (z * z) % p
            m = (3 * x * x + self.a * z2 * z2) % p
        x3 = (m * m - 2 * s) % p
        y3 = (m * (s - x3) - 8 * y2 * y2) % p
        z3 = (2 * y * z) % p
        return (x3, y3, z3)

    def _jadd(self, p1, p2):
        if p1 is None:
            return p2
        if p2 is None:
            return p1
        p = self.p
        x1, y1, z1 = p1
        x2, y2, z2 = p2
        z1z1 = (z1 * z1) % p
        z2z2 = (z2 * z2) % p
        u1 = (x1 * z2z2) % p
        u2 = (x2 * z1z1) % p
        s1 = (y1 * z2 * z2z2) % p
        s2 = (y2 * z1 * z1z1) % p
        if u1 == u2:
            if s1 != s2:
                return None
            return self._jdouble(p1)
        h = (u2 - u1) % p
        r = (s2 - s1) % p
        hh = (h * h) % p
        hhh = (h * hh) % p
        v = (u1 * hh) % p
        x3 = (r * r - hhh - 2 * v) % p
        y3 = (r * (v - x3) - s1 * hhh) % p
        z3 = (h * z1 * z2) % p
        return (x3, y3, z3)

    def mul(self, k: int, P: Point) -> Point:
        if _py_nt is not None:
            return _py_nt.ec_mul(k, P, self.a, self.p)
        if P is None or k == 0:
            return None
        if k < 0:
            P = (P[0], (-P[1]) % self.p)
            k = -k
        R = None
        cur = (P[0] % self.p, P[1] % self.p, 1)
        while k:
            if k & 1:
                R = self._jadd(R, cur)
            k >>= 1
            if k:
                cur = self._jdouble(cur)
        if R is None:
            return None
        p = self.p
        zi = pow(R[2], -1, p)
        zi2 = (zi * zi) % p
        return ((R[0] * zi2) % p, (R[1] * zi2 * zi) % p)

    def bsgs(self, Q: Point) -> Optional[int]:
        n = self.n
        m = math.isqrt(n) + 1
        baby = {}
        P = None
        for j in range(m):
            baby.setdefault(P, j)
            P = self.add(P, self.G)
        step = self.mul(n - m, self.G)
        R = Q
        for i in range(m):
            if R in baby:
                return (i * m + baby[R]) % n
            R = self.add(R, step)
        return None

    def sign(self, d: int, msg: bytes) -> str:
        n = self.n
        z = _ecdsa_hash_int(msg, n, self.sig_hash)
        while True:
            k = secrets.randbelow(n - 1) + 1
            pt = self.mul(k, self.G)
            if pt is None:
                continue
            r = pt[0] % n
            s = pow(k, -1, n) * (z + r * d) % n
            if r and s:
                break
        if s > n // 2:
            s = n - s
        Q = self.mul(d, self.G)
        w = pow(s, -1, n)            # local verify before returning
        X = self.add(self.mul(z * w % n, self.G), self.mul(r * w % n, Q))
        assert X is not None and X[0] % n == r
        return r.to_bytes(self.nb, 'big').hex() + s.to_bytes(self.nb, 'big').hex()

    def verify(self, Q: Point, msg: bytes, sig_hex: str) -> bool:
        raw = bytes.fromhex(sig_hex)
        if len(raw) != 2 * self.nb or Q is None or not self.on_curve(Q):
            return False
        r = int.from_bytes(raw[:self.nb], 'big')
        s = int.from_bytes(raw[self.nb:], 'big')
        if not (1 <= r < self.n and 1 <= s <= self.n // 2):
            return False
        z = _ecdsa_hash_int(msg, self.n, self.sig_hash)
        w = pow(s, -1, self.n)
        X = self.add(self.mul(z * w % self.n, self.G), self.mul(r * w % self.n, Q))
        return X is not None and (X[0] % self.n) == r
