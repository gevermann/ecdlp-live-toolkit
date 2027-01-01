"""Pure-stdlib number theory, lattice reduction, elliptic curve, and RFC 9380 helpers.

Python 3.9+ standard library only (zero third-party dependencies).
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from typing import Optional, Sequence, Tuple, Union

Point = Optional[Tuple[int, int]]

_SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53)
# First 12 bases are deterministic for all n < 3.317e24 (Sorenson & Webster);
# extra bases give overwhelming confidence for cryptographic-sized primes.
_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73)

_HASH_SPECS = {
    "sha256": (hashlib.sha256, 32, 64),
    "sha-256": (hashlib.sha256, 32, 64),
    "sha512": (hashlib.sha512, 64, 128),
    "sha-512": (hashlib.sha512, 64, 128),
}


def is_prime_mr(n: int) -> bool:
    """Miller-Rabin primality test (deterministic below 3.317e24)."""
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in _MR_BASES:
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def tonelli_shanks(a: int, p: int, raise_on_nonresidue: bool = False) -> int:
    """Square root of ``a`` modulo prime ``p``.

    Returns 0 when ``a`` is not a quadratic residue mod ``p`` (unless
    ``raise_on_nonresidue=True``, in which case ``ValueError`` is raised).
    """
    a %= p
    if a == 0:
        return 0
    if p == 2:
        return a
    if (p & 3) == 3:
        r = pow(a, (p + 1) >> 2, p)
        if (r * r) % p != a:
            if raise_on_nonresidue:
                raise ValueError(f"{a} is not a quadratic residue mod {p}")
            return 0
        return r
    if pow(a, (p - 1) >> 1, p) != 1:
        if raise_on_nonresidue:
            raise ValueError(f"{a} is not a quadratic residue mod {p}")
        return 0
    q, s = p - 1, 0
    while (q & 1) == 0:
        q >>= 1
        s += 1
    z = 2
    while pow(z, (p - 1) >> 1, p) != p - 1:
        z += 1
    m = s
    c = pow(z, q, p)
    t = pow(a, q, p)
    r = pow(a, (q + 1) >> 1, p)
    while t != 1:
        tt = t
        i = 0
        while tt != 1:
            tt = (tt * tt) % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        b2 = (b * b) % p
        m = i
        c = b2
        t = (t * b2) % p
        r = (r * b) % p
    return r


def poly_trim(a: Sequence[int]) -> list[int]:
    """Trim trailing zero coefficients of an ascending-degree polynomial."""
    out = list(a)
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out if out else [0]


def poly_divmod(a: Sequence[int], b: Sequence[int], p: int) -> tuple[list[int], list[int]]:
    """Euclidean division ``a = q * b + r`` in ``F_p[x]`` (ascending degree)."""
    rem = [c % p for c in a]
    rem = poly_trim(rem)
    div = poly_trim([c % p for c in b])
    if div == [0]:
        raise ZeroDivisionError("polynomial division by zero")
    db = len(div) - 1
    if db == 0:
        inv_b0 = pow(div[0], -1, p)
        return poly_trim([(c * inv_b0) % p for c in rem]), [0]
    if len(rem) - 1 < db:
        return [0], rem
    inv_lc = pow(div[-1], -1, p)
    q = [0] * (len(rem) - db)
    for i in range(len(rem) - 1, db - 1, -1):
        c = (rem[i] * inv_lc) % p
        q[i - db] = c
        if c:
            for j in range(db + 1):
                rem[i - db + j] = (rem[i - db + j] - c * div[j]) % p
    return poly_trim(q), poly_trim(rem[:db])


def poly_mul_mod(
    a: Sequence[int],
    b: Sequence[int],
    mod: Sequence[int],
    p: int,
) -> list[int]:
    """Multiply ``a * b mod mod`` in ``F_p[x]`` (ascending degree)."""
    if not a or not b:
        return [0]
    prod = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        xi = x % p
        if xi:
            for j, y in enumerate(b):
                prod[i + j] += xi * (y % p)
    return poly_divmod(prod, mod, p)[1]


def poly_pow_mod(
    base: Sequence[int],
    exp: int,
    mod: Sequence[int],
    p: int,
) -> list[int]:
    """Compute ``base^exp mod mod`` in ``F_p[x]`` (ascending degree)."""
    if exp < 0:
        raise ValueError("poly_pow_mod requires non-negative exponent")
    mod_t = poly_trim([c % p for c in mod])
    if len(mod_t) <= 1:
        return [0]
    res = [1]
    cur = poly_divmod(base, mod_t, p)[1]
    e = exp
    while e > 0:
        if e & 1:
            res = poly_mul_mod(res, cur, mod_t, p)
        e >>= 1
        if e:
            cur = poly_mul_mod(cur, cur, mod_t, p)
    return res


def gauss_reduce_2d(
    u: tuple[int, int],
    v: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """2D Lagrange-Gauss lattice basis reduction returning ``(s1, s2)`` with ``||s1|| <= ||s2||``."""
    u0, u1 = int(u[0]), int(u[1])
    v0, v1 = int(v[0]), int(v[1])
    nu = u0 * u0 + u1 * u1
    nv = v0 * v0 + v1 * v1
    while True:
        if nv < nu:
            u0, u1, v0, v1 = v0, v1, u0, u1
            nu, nv = nv, nu
        if nu == 0:
            return (u0, u1), (v0, v1)
        dot = u0 * v0 + u1 * v1
        mu = (2 * dot + nu) // (2 * nu)
        if mu == 0:
            return (u0, u1), (v0, v1)
        v0 -= mu * u0
        v1 -= mu * u1
        nv = v0 * v0 + v1 * v1


def _nearest_int_fraction(x: Fraction) -> int:
    num, den = x.numerator, x.denominator
    return (2 * num + den) // (2 * den)


def int_lll(
    basis: Sequence[Sequence[int]],
    delta: Union[float, Tuple[int, int]] = (3, 4),
) -> list[list[int]]:
    """Exact rational Gram-Schmidt integer LLL lattice basis reduction."""
    if not basis:
        return []
    b = [[int(x) for x in row] for row in basis]
    n = len(b)
    if n == 1:
        return b
    m = len(b[0])
    if any(len(row) != m for row in b):
        raise ValueError("int_lll: all basis rows must have the same dimension")
    if isinstance(delta, tuple):
        delta_f = Fraction(int(delta[0]), int(delta[1]))
    else:
        delta_f = Fraction(delta).limit_denominator(10**9)
    if not (Fraction(1, 4) < delta_f < 1):
        raise ValueError(f"int_lll: delta must be in (1/4, 1), got {delta_f}")

    def dot(u: list[int], v: list[int]) -> int:
        return sum(ui * vi for ui, vi in zip(u, v))

    def gram_schmidt() -> tuple[list[list[Fraction]], list[Fraction]]:
        ortho: list[list[Fraction]] = []
        norms: list[Fraction] = []
        for i in range(n):
            vi = [Fraction(x) for x in b[i]]
            for j in range(i):
                if norms[j] != 0:
                    mu = sum(vi[k] * ortho[j][k] for k in range(m)) / norms[j]
                    if mu != 0:
                        for k in range(m):
                            vi[k] -= mu * ortho[j][k]
            ortho.append(vi)
            norms.append(sum(x * x for x in vi))
        return ortho, norms

    ortho, norms = gram_schmidt()
    k = 1
    while k < n:
        for j in range(k - 1, -1, -1):
            if norms[j] == 0:
                continue
            mu = sum(b[k][t] * ortho[j][t] for t in range(m)) / norms[j]
            q = _nearest_int_fraction(mu)
            if q != 0:
                for t in range(m):
                    b[k][t] -= q * b[j][t]
                ortho, norms = gram_schmidt()
        if norms[k - 1] == 0:
            if norms[k] != 0:
                b[k], b[k - 1] = b[k - 1], b[k]
                ortho, norms = gram_schmidt()
                k = max(k - 1, 1)
            else:
                k += 1
            continue
        mu_prev = sum(b[k][t] * ortho[k - 1][t] for t in range(m)) / norms[k - 1]
        lhs = norms[k]
        rhs = (delta_f - mu_prev * mu_prev) * norms[k - 1]
        if lhs >= rhs:
            k += 1
        else:
            b[k], b[k - 1] = b[k - 1], b[k]
            ortho, norms = gram_schmidt()
            k = max(k - 1, 1)
    return b


def ec_add(P: Point, Q: Point, a: int, p: int) -> Point:
    """Affine point addition on short Weierstrass curve ``y^2 = x^3 + a*x + b (mod p)``."""
    if P is None:
        return Q
    if Q is None:
        return P
    x1, y1 = P[0] % p, P[1] % p
    x2, y2 = Q[0] % p, Q[1] % p
    if x1 == x2:
        if (y1 + y2) % p == 0:
            return None
        lam = (3 * x1 * x1 + a) * pow(2 * y1, -1, p) % p
    else:
        lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
    x3 = (lam * lam - x1 - x2) % p
    return (x3, (lam * (x1 - x3) - y1) % p)


def _ec_jdouble(pt: tuple[int, int, int], a: int, p: int, a_is_m3: bool) -> Optional[tuple[int, int, int]]:
    x, y, z = pt
    if y == 0 or z == 0:
        return None
    y2 = (y * y) % p
    s = (4 * x * y2) % p
    z2 = (z * z) % p
    if a_is_m3:
        m = (3 * (x - z2) * (x + z2)) % p
    else:
        m = (3 * x * x + a * z2 * z2) % p
    x3 = (m * m - 2 * s) % p
    y3 = (m * (s - x3) - 8 * y2 * y2) % p
    z3 = (2 * y * z) % p
    return (x3, y3, z3)


def _ec_jadd(
    p1: Optional[tuple[int, int, int]],
    p2: Optional[tuple[int, int, int]],
    a: int,
    p: int,
    a_is_m3: bool,
) -> Optional[tuple[int, int, int]]:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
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
        return _ec_jdouble(p1, a, p, a_is_m3)
    h = (u2 - u1) % p
    r = (s2 - s1) % p
    hh = (h * h) % p
    hhh = (h * hh) % p
    v = (u1 * hh) % p
    x3 = (r * r - hhh - 2 * v) % p
    y3 = (r * (v - x3) - s1 * hhh) % p
    z3 = (h * z1 * z2) % p
    return (x3, y3, z3)


def ec_mul(k: int, P: Point, a: int, p: int) -> Point:
    """Scalar multiplication ``k * P`` on short Weierstrass curve ``y^2 = x^3 + a*x + b (mod p)``."""
    if P is None or k == 0:
        return None
    if k < 0:
        P = (P[0] % p, (-P[1]) % p)
        k = -k
    if k == 1:
        return (P[0] % p, P[1] % p)
    a_mod = a % p
    a_is_m3 = a_mod == (p - 3) % p
    acc: Optional[tuple[int, int, int]] = None
    cur: Optional[tuple[int, int, int]] = (P[0] % p, P[1] % p, 1)
    while k:
        if k & 1:
            acc = _ec_jadd(acc, cur, a_mod, p, a_is_m3)
        k >>= 1
        if k and cur is not None:
            cur = _ec_jdouble(cur, a_mod, p, a_is_m3)
    if acc is None:
        return None
    zi = pow(acc[2], -1, p)
    zi2 = (zi * zi) % p
    return ((acc[0] * zi2) % p, (acc[1] * zi2 * zi) % p)


def _resolve_hash_spec(hash_name: str):
    spec = _HASH_SPECS.get(hash_name.lower())
    if spec is None:
        raise ValueError(f"unsupported XMD hash: {hash_name!r} (expected SHA-256 or SHA-512)")
    return spec


def expand_message_xmd_prime(
    msg: bytes,
    dst_prime: bytes,
    len_in_bytes: int,
    hash_name: str = "sha256",
) -> bytes:
    """RFC 9380 §5.3.1 ``expand_message_xmd`` given a pre-formatted ``DST_prime``."""
    hash_fn, b_in_bytes, s_in_bytes = _resolve_hash_spec(hash_name)
    if len_in_bytes < 0 or len_in_bytes > 0xFFFF:
        raise ValueError("expand_message_xmd: bad len_in_bytes")
    if len_in_bytes == 0:
        return b""
    ell = -(-len_in_bytes // b_in_bytes)
    if ell > 255:
        raise ValueError("expand_message_xmd: len_in_bytes requires >255 blocks")
    z_pad = bytes(s_in_bytes)
    b0 = hash_fn(z_pad + msg + len_in_bytes.to_bytes(2, "big") + b"\x00" + dst_prime).digest()
    b1 = hash_fn(b0 + b"\x01" + dst_prime).digest()
    if ell == 1:
        return b1[:len_in_bytes]
    b0_int = int.from_bytes(b0, "big")
    if ell == 2:
        b2 = hash_fn(
            (b0_int ^ int.from_bytes(b1, "big")).to_bytes(b_in_bytes, "big") + b"\x02" + dst_prime
        ).digest()
        return (b1 + b2)[:len_in_bytes]
    out = [b1]
    prev = b1
    for i in range(2, ell + 1):
        prev = hash_fn(
            (b0_int ^ int.from_bytes(prev, "big")).to_bytes(b_in_bytes, "big")
            + bytes([i])
            + dst_prime
        ).digest()
        out.append(prev)
    return b"".join(out)[:len_in_bytes]


def expand_message_xmd(
    msg: bytes,
    dst: bytes,
    len_in_bytes: int,
    hash_name: str = "sha256",
) -> bytes:
    """RFC 9380 §5.3.1 / §5.3.3 ``expand_message_xmd`` (SHA-256 or SHA-512)."""
    hash_fn, _b_in_bytes, _s_in_bytes = _resolve_hash_spec(hash_name)
    if len(dst) > 255:
        dst = hash_fn(b"H2C-OVERSIZE-DST-" + dst).digest()
    dst_prime = dst + bytes([len(dst)])
    return expand_message_xmd_prime(msg, dst_prime, len_in_bytes, hash_name=hash_name)


def hash_to_field(
    msg: bytes,
    count: int,
    p: int,
    L: int,
    dst: bytes,
    hash_name: str = "sha256",
) -> list[int]:
    """RFC 9380 §5.2 ``hash_to_field`` over prime field ``F_p`` (extension degree m=1)."""
    if count < 0 or L <= 0:
        raise ValueError("hash_to_field: invalid count or L")
    uniform = expand_message_xmd(msg, dst, count * L, hash_name=hash_name)
    return [int.from_bytes(uniform[i * L : (i + 1) * L], "big") % p for i in range(count)]
