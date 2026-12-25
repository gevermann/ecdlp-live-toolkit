"""Curve parameters, point arithmetic, BSGS for ecdlp-36, and ECDSA signing (P1363, low-s) for ecdlp.live."""
import hashlib, math, secrets

CURVES = {
    'ecdlp-36': dict(p=2**36 - 5, b=33, n=0xffff911cb, G=(2, 0x3f3f2025c), nb=5),
    'ecdlp-52': dict(p=0x000fffffffffff53, b=124, n=0x000ffffff93b7551, G=(2, 0x000baa6a51ea47ae), nb=7),
    'ecdlp-64': dict(p=0xffffffffffffff43, b=147, n=0xfffffffff4110c1d, G=(4, 0xc8ff979844ad4580), nb=8),
    'ecdlp-80': dict(p=2**80 - 65, b=5, n=0xfffffffffe820ef79bab, G=(7, 0x1112b53010172edf2664), nb=10),
    'ecdlp-96': dict(p=2**96 - 17, b=73, n=0xffffffffffffc9e15e67db59, G=(2, 0x6eaad194bd901851b2f6cfaa), nb=12),  # a = p-3
    # supersingular y^2 = x^3 + x, cofactor 4; ECDSA over the prime-order subgroup
    'ss-36': dict(p=2**38 - 3213, a=1, b=0, n=0xffffffcdd, G=(5, 0x12ef4e02f8), nb=5),
    'ss-52': dict(p=2**54 - 1341, a=1, b=0, n=0xffffffffffeb1, G=(6, 0x12bd3ad70c8a42), nb=7),
    # supersingular y^2 = x^3 + x, cofactor 216; 68-bit field, 60-bit prime subgroup.
    # First curve here whose field exceeds 64 bits -- see solvers/small/field68.inc.
    'ss-68': dict(p=0xc9a5eb21bf1ad0167, a=1, b=0, n=0xeefd8873d903557,
                  G=(0x19, 0x5ff68a210bab86a18), nb=8),
    'mnt4-126': dict(p=0x33596ba8606bb014d1f9f66e65d97751, b=0x229a572ee5271aecdb2b04ac17a13bb9,
                     n=0x33596ba8606bb01544a140ea0926d901, G=(4, 0x19e86a464e2088c96dec50506c955514), nb=16),
    'mnt6-124': dict(p=0x0E9A93C834234C2431400A30C6EB34C5, a=0x073D4D36B842B49DD347B163BA234C45,
                     b=0x04D388CF2581CDBE8CDA76427C17882E, n=0x0E9A93C834234C246E64E13B4E5969B7,
                     G=(5, 0x0648A382F6F3D6663018F19F0A027C24), nb=16),
}

class Curve:
    def __init__(self, cid):
        c = CURVES[cid]; self.id = cid
        self.p, self.a, self.b, self.n, self.G, self.nb = c['p'], c.get('a', c['p'] - 3) % c['p'], c['b'], c['n'], c['G'], c['nb']

    def on_curve(self, P):
        if P is None:
            return True
        x, y = P
        return (y * y - x * x * x - self.a * x - self.b) % self.p == 0

    def add(self, P, Q):
        p = self.p
        if P is None: return Q
        if Q is None: return P
        if P[0] == Q[0]:
            if (P[1] + Q[1]) % p == 0: return None
            l = (3 * P[0] * P[0] + self.a) * pow(2 * P[1], -1, p) % p
        else:
            l = (Q[1] - P[1]) * pow(Q[0] - P[0], -1, p) % p
        x = (l * l - P[0] - Q[0]) % p
        return (x, (l * (P[0] - x) - P[1]) % p)

    def mul(self, k, P):
        R = None
        while k:
            if k & 1: R = self.add(R, P)
            P = self.add(P, P); k >>= 1
        return R

    def bsgs(self, Q):
        n = self.n; m = math.isqrt(n) + 1
        baby = {}; P = None
        for j in range(m):
            baby.setdefault(P, j); P = self.add(P, self.G)
        step = self.mul(n - m, self.G); R = Q
        for i in range(m):
            if R in baby: return (i * m + baby[R]) % n
            R = self.add(R, step)
        return None

    def sign(self, d, msg: bytes):
        n = self.n
        z = (int.from_bytes(hashlib.sha256(msg).digest(), 'big') >> (256 - n.bit_length())) % n
        while True:
            k = secrets.randbelow(n - 1) + 1
            r = self.mul(k, self.G)[0] % n
            s = pow(k, -1, n) * (z + r * d) % n
            if r and s: break
        if s > n // 2: s = n - s
        Q = self.mul(d, self.G); w = pow(s, -1, n)            # local verify before returning
        X = self.add(self.mul(z * w % n, self.G), self.mul(r * w % n, Q))
        assert X[0] % n == r
        return r.to_bytes(self.nb, 'big').hex() + s.to_bytes(self.nb, 'big').hex()
