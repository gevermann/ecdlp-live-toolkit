"""Derive the ecdlp.live daily challenge public key Q from a drand quicknet beacon.

Pure stdlib implementation of the ecdlp.live RFC 9380 challenge derivation
(hash_to_curve, expand_message_xmd SHA-256/SHA-512, SSWU, SVDW, char-3 TI_RO_,
random-oracle 2-point sum, cofactor clearing).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import urllib.request
from datetime import datetime, timezone

_RUNNER_DIR = Path(__file__).resolve().parent
_COMMON_DIR = _RUNNER_DIR.parent / "solvers" / "common"
if _COMMON_DIR.is_dir() and str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))

import py_nt as _py_nt
import ecdlp as _ecdlp

CHAIN = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
GENESIS = 1692803367
PERIOD = 3
RELAYS = [
    "https://api.drand.sh",
    "https://drand.cloudflare.com",
    "https://api2.drand.sh",
    "https://api3.drand.sh",
]

# Prime-field / GLV / pairing SHA-256 curves.
# id: (p, a, b, n, h, gx, gy, map, L, zSigned)
CURVES = {
    "ecdlp-36": (0xffffffffb, 0xffffffff8, 0x21, 0xffff911cb, 1, 0x2, 0x3f3f2025c, "sswu", 21, -5),
    "ecdlp-52": (0xfffffffffff53, 0xfffffffffff50, 0x7c, 0xffffff93b7551, 1, 0x2, 0xbaa6a51ea47ae, "sswu", 23, -3),
    "ecdlp-64": (0xffffffffffffff43, 0xffffffffffffff40, 0x93, 0xfffffffff4110c1d, 1, 0x4, 0xc8ff979844ad4580, "sswu", 24, 7),
    "ecdlp-80": (0xffffffffffffffffffbf, 0xffffffffffffffffffbc, 0x5, 0xfffffffffe820ef79bab, 1, 0x7, 0x1112b53010172edf2664, "sswu", 26, -4),
    "ecdlp-96": (0xffffffffffffffffffffffef, 0xffffffffffffffffffffffec, 0x49, 0xffffffffffffc9e15e67db59, 1, 0x2, 0x6eaad194bd901851b2f6cfaa, "sswu", 28, -4),
    "eccp-109": (0x1bd579792b380b5b521e6d9fb599, 0xfd4c926fd178e9805e663021744, 0x153d3cbb508ffe3a7f31ff4faffd, 0x1bd579792b380b049c4d13a75ae5, 1, 0x4cc974ebbcbfdc3636feb9f11c7, 0x7611b0eb1229c0bfc5f35521692, "sswu", 30, 3),
    "secp112r1": (0xdb7c2abf62e35e668076bead208b, 0xdb7c2abf62e35e668076bead2088, 0x659ef8ba043916eede8911702b22, 0xdb7c2abf62e35e7628dfac6561c5, 1, 0x9487239995a5ee76b55f9c2f098, 0xa89ce5af8724c0a23e0e0ff77500, "sswu", 30, 14),
    "curve125": (0x1ffffffffffffffffffffffffffffff7, 0x15555555555555555555555341571e0f, 0xf684bda12f684bda1308f79f3c0fd9b, 0x7fffffffffffffff86372349fbba0eb, 4, 0x15555555555555555555555555562a79, 0xb976324a6df18ef4c6bca2f90249a7e, "sswu", 32, -2),
    "secp144k1": (0xfffffffffffffffffffffffffffffffff8b3, 0x0, 0x7, 0xfffffffffffffffffe75f6f0f0c72fe841d1, 1, 0xb33f4f69a88768a79d3f029c3928d61ff18d, 0x29c5fdf724157d6b1bcca8a783ff6d7676c3, "svdw", 34, -1),
    "p160": (0xffffffffffffffffffffffffffffffff7fffffff, 0xffffffffffffffffffffffffffffffff7ffffffc, 0x1c97befc54bd7a8b65acf89f81d4d4adc565fa45, 0x100000000000000000001f4c8f927aed3ca752257, 1, 0x4a96b5688ef573284664698968c38bb913cbfc82, 0x23a628553168947d59dcc912042351377ac5fb32, "sswu", 36, 3),
    "p192": (0xfffffffffffffffffffffffffffffffeffffffffffffffff, 0xfffffffffffffffffffffffffffffffefffffffffffffffc, 0x64210519e59c80e70fa7e9ab72243049feb8deecc146b9b1, 0xffffffffffffffffffffffff99def836146bc9b1b4d22831, 1, 0x188da80eb03090f67cbf20eb43a18800f4ff0afd82ff1012, 0x7192b95ffc8da78631011ed6b24cdd573f977a11e794811, "sswu", 40, -5),
    "bn-160": (0xffffffda48afd02cccf4fe550dc1ddf3f4046e43, 0x0, 0x3, 0xffffffda48afd02cccf3fe550dd4bad595810cdd, 1, 0x1, 0x2, "svdw", 36, 1),
    "ss-36": (0x3ffffff373, 1, 0, 0xffffffcdd, 4, 0x5, 0x12ef4e02f8, "svdw", 21, -1),
    "ss-52": (0x3ffffffffffac3, 1, 0, 0xffffffffffeb1, 4, 0x6, 0x12bd3ad70c8a42, "svdw", 23, -1),
    "ss-68": (0xc9a5eb21bf1ad0167, 1, 0, 0xeefd8873d903557, 216, 0x19, 0x5ff68a210bab86a18, "svdw", 25, 1),
    "ss-128": (0x91e871f6ce770231df3fcc62d6ef8a9b, 1, 0, 0x247a1c7db39dc08c77cff318b5bbe2a7, 4, 0xb, 0x144770100b24a018c5569eb310504222, "svdw", 32, 4),
    "ss-192": (0xa51058bcd34160fc58257cbb0a1d6caa51175124e9fb106b, 1, 0, 0x2944162f34d0583f16095f2ec2875b2a9445d4493a7ec41b, 4, 0xa, 0x1166767a3f18f3918c41770a3011b094e97ad0fbd9bb6bae, "svdw", 40, -3),
    "ss-224": (0xb58d5eb90ae6ae40242a7206f06e0fc53ed251897ca7a10c8a91a81b, 1, 0, 0x2d6357ae42b9ab90090a9c81bc1b83f14fb494625f29e84322a46a07, 4, 0x5, 0x5161daf40de37b5bb1827faa1c7fffd6a9bab585ad352e172d33e5f3, "svdw", 44, 3),
    "ss-256": (0xaf3284467eae6496fafdf4d5083dd823803c95d4be09905c5002cfd9e54d458b, 1, 0, 0x2bcca1119fab9925bebf7d35420f7608e00f25752f8264171400b3f679535163, 4, 0x5, 0x64929ddd8aad8db897b103b93d1ce2142f4d012a7dbafa78d193b0728d79df3e, "svdw", 48, -1),
    "ss-320": (0xe2af2849c7f34136bc504ee7c6df83c25199bc51672ef7e662e8a69d24194c40ffa0eb2faa743df3, 1, 0, 0x38abca1271fcd04daf1413b9f1b7e0f094666f1459cbbdf998ba29a7490653103fe83acbea9d0f7d, 4, 0x6, 0x5af0f2681583b15ffdb56ef4a3aff97c00702e698634cc9caa05c19026c34df4bdca77ae3fab4676, "svdw", 56, -1),
    "ss-384": (0xbaec132c88743609ff6b1efa5bd37a5e2db0d1668e9e29d1cacaa4b0db95460c0de5ca65547e047d5a7c7ebb7431238b, 1, 0, 0x2ebb04cb221d0d827fdac7be96f4de978b6c3459a3a78a7472b2a92c36e5518303797299551f811f569f1faedd0c48e3, 4, 0x4, 0x27cc58d0b2b6f0ef1e7b37ca08eb4b342d81f3f2cf9670736e87ce747e8c9a547382ab5d6e82546290e932ebcb5b2e7f, "svdw", 64, 1),
    "bn-96": (0x800edc33324abaad30caa07b, 0, 3, 0x800edc33324a059dbcf2a185, 1, 1, 2, "svdw", 28, 1),
    "mnt4-126": (0x33596ba8606bb014d1f9f66e65d97751, 0x33596ba8606bb014d1f9f66e65d9774e, 0x229a572ee5271aecdb2b04ac17a13bb9,
                 0x33596ba8606bb01544a140ea0926d901, 1, 0x4, 0x19e86a464e2088c96dec50506c955514, "sswu", 32, -7),
    "mnt4-298": (0x3bcf7bcd473a266249da7b0548ecaeec9635d1330ea41a9e35e51200e12c90cd65a71660001, 0x2, 0x3545a27639415585ea4d523234fc3edd2a2070a085c7b980f4e9cd21a515d4b0ef528ec0fd5,
                 0x3bcf7bcd473a266249da7b0548ecaeec9635cf44194fb494c07925d6ad3bb4334a400000001, 1,
                 0x7a2caf82a1ba85213fe6ca3875aee86aba8f73d69060c4079492b948dea216b5b9c8d2af46,
                 0x2db619461cc82672f7f159fec2e89d0148dcc9862d36778c1afd96a71e29cba48e710a48ab2, "sswu", 54, 31),
    "mnt6-124": (0x0e9a93c834234c2431400a30c6eb34c5, 0x073d4d36b842b49dd347b163ba234c45, 0x04d388cf2581cdbe8cda76427c17882e,
                 0x0e9a93c834234c246e64e13b4e5969b7, 1, 0x5, 0x0648a382f6f3d6663018f19f0a027c24, "sswu", 32, 6),
    "mnt6-159": (0x6da035d6c365b49575d31c38205468fcfd6a65c5, 0x4d435d10b8eab42c337b0a012a9ad2d823d4c2e8, 0x4279bf796017095e72b303eed8b24b7685f83749,
                 0x248abc9cebcc918727469694bc7f6b835b34c6fd, 3,
                 0x28c5dff9f2eae5a3128e58ef8bce65919c57ca03, 0x4c9eceef2b7dda7dea5633be072f7c39673cb8ac, "sswu", 36, 5),
    "cp3-240": (0xbaca1639f4241c52b76306849f4c38f5fdc91c3ca837de60c77b984ce283,
                0xbaca1639f4241c52b76306849f4c38f5fdc91c3ca837de60c77b984ce260, 0x62,
                0x2f785d58139ba7a7da292704123d69, 0x3ef543e4f5d9f4197dd10d3e3d2c218,
                0xacc83d8fc322df37f2ed02576a3c04c0a00bc8e343a9f371d1ac982ec78e,
                0xb257e05e4f87387b8ac1f9f91605c4f4c1d89d87d2382263b1c64304793, "sswu", 48, -4),
    "bls12-184": (0xb551a9c27acd335b8b8e94ab0bb5d9923dd44d82589c4f, 0, 4,
                  0xa7e999cce302f6ff19cd85de7627b71, 0x1147088d2b281f93,
                  0x94a6a017efa689d2f46948f928a1cfa6492077c843f6ea,
                  0xfe45b7f3727ef4a4529787e7520947fcd77cc6a37c0b2, "svdw", 39, 3),
    "bls12-256": (0xe37b46f4f7d348d1dd4c71fc5b0f54ed7e62ce5f08bf6aa9341bb2dbc44ee2d3, 0, 4,
                  0xc3527c06dcef95cfe3619d6fd4794b9933905316431, 0x12a2659915788374ef9a0c,
                  0x64d3dc3ead5f79cc6e02e79c06fe658eb4b85e0c0f5c2f1f30fbd76d542e14ce,
                  0x9fd73484e8bbd18651dd896f06524e38b2a47de4d204f59a6788592cc394eb0c, "svdw", 48, -3),
    "bn-128": (0x800035859fb80c906d94fd828a58b687, 0, 3,
               0x800035859fb80c8fb88fe477193955c1, 1, 1, 2, "svdw", 32, 1),
}

_SUITE = {
    "ecdlp-36": "ECDLP36", "ecdlp-52": "ECDLP52", "ecdlp-64": "ECDLP64",
    "ecdlp-80": "ECDLP80", "ecdlp-96": "ECDLP96", "eccp-109": "ECCp109",
    "secp112r1": "secp112r1", "curve125": "CURVE125", "secp144k1": "secp144k1",
    "p160": "secp160r1", "p192": "P192", "bn-160": "BN160G1",
    "ss-36": "SS36", "ss-52": "SS52", "ss-68": "SS68", "ss-128": "SS128",
    "ss-192": "SS192", "ss-224": "SS224", "ss-256": "SS256", "ss-320": "SS320",
    "ss-384": "SS384",
    "bn-96": "BN96G1", "mnt4-126": "MNT4126G1", "mnt4-298": "MNT4298G1",
    "mnt6-124": "MNT6124G1", "mnt6-159": "MNT6159G1", "cp3-240": "CP3240G1",
    "bls12-184": "BLS12184G1", "bls12-256": "BLS12256G1", "bn-128": "BN128G1",
}

# SHA-512 supersingular curves (separate family from SHA-256 prime tuples)
SHA512_CURVES = {
    "ss-512": {
        "p": 0xb37b0f66791cecccab01f7a0339b81ef06870b10af4ad39bfc72ec66ba83e158cc1dee19f691a4a703ae0c117ff472aed89b2d738cf40399c26210aee9dcb5db,
        "a": 1,
        "b": 0,
        "n": 0x2cdec3d99e473b332ac07de80ce6e07bc1a1c2c42bd2b4e6ff1cbb19aea0f85633077b867da46929c0eb83045ffd1cabb626cb5ce33d00e67098842bba772d77,
        "h": 4,
        "gx": 0x9,
        "gy": 0x24213b934383fa702f5693c9bf645702d72c4e1e2f67ae112c36e72cdb42cdd644ea31e57a9f3624eccd5f936e25b6ab426976a0b32571bfd59ba6c1c95498,
        "map": "svdw",
        "L": 96,
        "z_signed": -3,
        "hash": "sha512",
        "suite": "SS512",
        "dst": b"ECDLP.LIVE-V1-with-SS512_XMD:SHA-512_SVDW_RO_",
    },
    "ss-512-trapdoor": {
        "p": 0xbbe964628f889b0348e7a03116afdc5c9c938672609c1e5b3a5aa9273535fcfd795b3325fdbe3144b353e36985c6b0e98b521d035f63468c900cf6f188c4492b,
        "a": 1,
        "b": 0,
        "n": 0x110500d62f8b146394371ae2312a1a9498b6ec51946d4435843ad65310345b4d3e5491ac66931d5ef80831c6b7b01cbc668b23212e21311c49887d14121,
        "h": 0xb0a7ac,
        "gx": 0x7397ed30b8dc4902a3c6acb885251332372bb9a71e813fc6b20bdd0b37f056b42a25043d3a0e37a1d4547053f1538c6ad8c0ed1d2cacc6702c4d7971adfed54a,
        "gy": 0xa67acfc97a57ad21cae84a1e1847b08c622a8bcb7f911732d03f13c303ea16e812a0c23f419e93682a383ded34476d0232c1bd3fc3b5412e7cfeb78ed1057402,
        "map": "svdw",
        "L": 96,
        "z_signed": 4,
        "hash": "sha512",
        "suite": "SS512TRAPDOOR",
        "dst": b"ECDLP.LIVE-V1-with-SS512TRAPDOOR_XMD:SHA-512_SVDW_RO_",
    },
}

# Characteristic-3 curves GF(3^m) using XMD:SHA-256_TI_RO_ try-and-increment
CHAR3_CURVES = {
    "char3-97": {
        "m": 97,
        "k": 12,
        "c1": 1,
        "c0": 2,
        "b": 1,
        "q": 0x357f023f0dc204f0cdc846ca921f1add8447283,
        "n": 0x7a46e0901f72546f8d3eba717e08644135de41,
        "h": 7,
        "gx": 0x00f3902a066c25186e135ae614a70238be4c89cc,
        "gy": 0x001a0291011561a66dbc44c4bde01e70173b29dc,
        "map": "ti",
        "L": 36,
        "hash": "sha256",
        "suite": "CHAR3_97",
        "dst": b"ECDLP.LIVE-V1-with-CHAR3_97_XMD:SHA-256_TI_RO_",
    },
    "char3-163": {
        "m": 163,
        "k": 59,
        "c1": 2,
        "c0": 1,
        "b": 2,
        "q": 0x51824e66e76a1e71d84f88487f6c9762f16455bc4c171194169440131ea92759b,
        "n": 0x51824e66e76a1e71d84f88487f6c97632ff0fdd30a54ed1df8d81266f6adaebe5,
        "h": 1,
        "gx": 0x00b6a3d9791b9d7f2ee23e0de066dab4918cf00d4f56862f3979caa1bceb076f4b,
        "gy": 0x041190ba85e1e8b886157b2c447ef74a9f682ce8228b435c8bacb6c4a13cac9d85,
        "map": "ti",
        "L": 49,
        "hash": "sha256",
        "suite": "CHAR3_163",
        "dst": b"ECDLP.LIVE-V1-with-CHAR3_163_XMD:SHA-256_TI_RO_",
    },
}

ALL_CURVES = tuple(list(CURVES.keys()) + list(SHA512_CURVES.keys()) + list(CHAR3_CURVES.keys()))


def _dst(curve_id: str) -> bytes:
    if curve_id in SHA512_CURVES:
        return SHA512_CURVES[curve_id]["dst"]
    if curve_id in CHAR3_CURVES:
        return CHAR3_CURVES[curve_id]["dst"]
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
            raw_round = d["round"]
            if not (isinstance(raw_round, int) and not isinstance(raw_round, bool)):
                raise ValueError("invalid round type: %r" % (raw_round,))
            got_round = raw_round
            if got_round != round:
                raise ValueError("round mismatch: got %d, want %d" % (got_round, round))
            rnd = hashlib.sha256(bytes.fromhex(sig)).hexdigest()
            if "randomness" in d and d["randomness"] is not None:
                if not isinstance(d["randomness"], str) or d["randomness"].lower() != rnd:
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
def _expand_message_xmd_prime(msg, dst_prime, len_in_bytes, hash_name="sha256"):
    return _py_nt.expand_message_xmd_prime(msg, dst_prime, len_in_bytes, hash_name=hash_name)


def expand_message_xmd(msg, dst, len_in_bytes, hash_name="sha256"):
    return _py_nt.expand_message_xmd(msg, dst, len_in_bytes, hash_name=hash_name)


def _sqrt(a, p):
    return _py_nt.tonelli_shanks(a, p)


def _inv(a, p):
    return pow(a % p, -1, p)


def _add(P, Q, p, a):
    return _py_nt.ec_add(P, Q, a, p)


def _mul(P, k, p, a):
    return _py_nt.ec_mul(k, P, a, p)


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
        pre[cid] = (p, a, b, n, h, mp, L, 2 * L, z, dst_prime, consts, "sha256")
    for cid, spec in SHA512_CURVES.items():
        p = spec["p"]
        a = spec["a"]
        b = spec["b"]
        n = spec["n"]
        h = spec["h"]
        mp = spec["map"]
        L = spec["L"]
        dst = spec["dst"]
        dst_prime = dst + bytes([len(dst)])
        z = spec["z_signed"] % p
        consts = _svdw_consts(p, a, b, z) if mp == "svdw" else None
        pre[cid] = (p, a, b, n, h, mp, L, 2 * L, z, dst_prime, consts, spec["hash"])
    return pre


def _build_char3_precomp():
    pre = {}
    for cid, spec in CHAR3_CURVES.items():
        dst = spec["dst"]
        dst_prime = dst + bytes([len(dst)])
        pre[cid] = (spec, dst_prime, _ecdlp.Char3Curve(cid))
    return pre


_PRECOMP = _build_precomp()
_CHAR3_PRECOMP = _build_char3_precomp()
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


def _derive_char3_from_msg(curve_id, msg, check=True):
    spec, dst_prime, curve = _CHAR3_PRECOMP[curve_id]
    m, k, c1, c0 = spec["m"], spec["k"], spec["c1"], spec["c0"]
    q, n, h, L = spec["q"], spec["n"], spec["h"], spec["L"]
    top_mask = (1 << m) - 1
    b_el = curve._b_el
    for counter in range(256):
        uniform = _expand_message_xmd_prime(msg + counter.to_bytes(4, "big"), dst_prime, L, hash_name="sha256")
        x_int = int.from_bytes(uniform, "big") % q
        x = _ecdlp._gf3_from_int(x_int, m)
        rhs = _ecdlp._gf3_add(_ecdlp._gf3_sub(_ecdlp._gf3_cube(x, m, k, c1, c0, top_mask), x), b_el)
        if rhs == (0, 0):
            continue
        y = _ecdlp._gf3_sqrt(rhs, m, k, c1, c0, top_mask)
        if y is None:
            continue
        if _ecdlp._gf3_sgn0(y) == 1:
            y = _ecdlp._gf3_neg(y)
        pt = (_ecdlp._gf3_to_int(x, m), _ecdlp._gf3_to_int(y, m))
        if h > 1:
            pt = curve.mul(h, pt)
        if pt is not None:
            if check:
                assert curve.on_curve(pt), "Q not on char3 curve"
                assert curve.mul(n, pt) is None, "n*Q != O"
            return pt
    raise ValueError("char3 hash_to_curve failed within 256 iterations")


def derive_q_from_msg(curve_id, msg, check=True):
    if curve_id in _CHAR3_PRECOMP:
        return _derive_char3_from_msg(curve_id, msg, check=check)
    p, a, b, n, h, mp, L, two_L, z, dst_prime, consts, hash_name = _PRECOMP[curve_id]
    uni = _expand_message_xmd_prime(msg, dst_prime, two_L, hash_name=hash_name)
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
    targets = ALL_CURVES if curves is None else curves
    return {cid: derive_q_from_msg(cid, msg, check=check) for cid in targets}


def derive_q(curve_id, round, signature_hex, check=True):
    return derive_q_from_msg(curve_id, round_message(round, signature_hex), check=check)


if __name__ == "__main__":
    date = sys.argv[1] if len(sys.argv) > 1 else datetime.now(timezone.utc).strftime("%Y-%m-%d")
    r = round_for_date(date)
    d = fetch_drand(r)
    for c in ALL_CURVES:
        x, y = derive_q(c, r, d["signature"])
        print(c, date, r, hex(x), hex(y))
