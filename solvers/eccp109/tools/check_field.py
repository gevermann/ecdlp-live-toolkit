
#!/usr/bin/env python3
"""Cross-check the field/scalar/EC operations dumped by hosttest with Python
big integers (stdlib only).

usage: W109_RBITS=<96|116|128> check_field.py <dumpfile>

W109_RBITS is the Montgomery radix the binary was built with: 128 (default),
116 (-DW109_R116, eccp109) or 96 (-DW109_R96, bn96).

Line formats (all numbers hex, standard form unless noted):
  stepbits B                    decimal; r = 2^B step points (must come first)
  curve name p a b n gx gy      start a curve section
  mod m                         start a raw-modulus section (Montgomery only)
  glv omega lam                 6-fold GLV curves (a == 0, 3 | p-1, 3 | n-1) only:
                                omega a cube root of unity mod p (the one with the
                                smaller Montgomery representation), lam the cube
                                root of unity mod n with lam*G == (omega*gx, gy)
  tomont x X                    X == x * R mod p
  mmul A B r                    r == A*B*R^-1 mod p   (raw Montgomery product)
  mmulfs A B r                  as mmul, and the Montgomery reduction's final
                                conditional subtraction MUST fire:
                                (A*B + q*p)/R >= p with q = -A*B/p mod R
  fmul/fadd/fsub x y r, fneg/finv x r
  branchk X k                   k decimal; X raw Montgomery integer;
                                k == (((lo^hi) * MUL) mod 2^64) >> (64 - B)
  canonx X Xc rot               raw Montgomery x, canonical x = min over
                                {X, X*omega, X*omega^2}, rotation (0 unless GLV)
  canon Y Yc sym                raw Montgomery y, canonical y, symmetry element
                                (rot << 1) | flip; rot from the preceding canonx
  sadd/ssub/smul u v r, sneg/sinv u r      (mod n)
  ecmul k x y rx ry             'inf inf' for the point at infinity
  ecadd x1 y1 x2 y2 x3 y3
  ecdbl x1 y1 x3 y3
  step k c x y                  step table entry (c_k regenerated here)
  delta c x y
  end
"""
import os, sys

M64 = (1 << 64) - 1
R = 1 << int(os.environ.get("W109_RBITS", "128"))
SEED_STEPS = 0x109C0FFEE1090001
BRANCH_MUL = 0x9E3779B97F4A7C15


class SplitMix:
    def __init__(self, seed):
        self.s = seed & M64

    def next(self):
        self.s = (self.s + 0x9E3779B97F4A7C15) & M64
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M64
        return z ^ (z >> 31)

    def draw128(self):
        h = self.next()
        l = self.next()
        return (h << 64) | l

    def draw_nonzero(self, n):
        while True:
            v = self.draw128() % n
            if v:
                return v


def _egcd_inv(x, m):
    a, b, u, v = x % m, m, 1, 0
    while b:
        q = a // b
        a, b = b, a - q * b
        u, v = v, u - q * v
    if a != 1:
        raise ValueError("not invertible")
    return u % m


if sys.version_info >= (3, 8):
    def modinv(x, m):
        return pow(x, -1, m)
else:
    modinv = _egcd_inv


class Curve:
    def __init__(self, p, a, b, n, gx, gy):
        self.p, self.a, self.b, self.n = p, a, b, n
        self.G = (gx, gy)

    def on(self, P):
        if P is None:
            return True
        x, y = P
        return (y * y - (x * x * x + self.a * x + self.b)) % self.p == 0

    def add(self, P, Q):
        p = self.p
        if P is None:
            return Q
        if Q is None:
            return P
        x1, y1 = P
        x2, y2 = Q
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = (3 * x1 * x1 + self.a) * modinv(2 * y1 % p, p) % p
        else:
            lam = (y2 - y1) * modinv((x2 - x1) % p, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    def mul(self, k, P):
        Rr = None
        while k:
            if k & 1:
                Rr = self.add(Rr, P)
            P = self.add(P, P)
            k >>= 1
        return Rr


def branchk(X, stepbits):
    return ((((X & M64) ^ ((X >> 64) & M64)) * BRANCH_MUL) & M64) >> (64 - stepbits)


def is_glv6(c):
    return c.a == 0 and (c.p - 1) % 3 == 0 and (c.n - 1) % 3 == 0


def cube_roots_of_unity(m):
    """The two nontrivial cube roots of unity mod prime m (3 | m-1)."""
    for g in range(2, 1000):
        w = pow(g, (m - 1) // 3, m)
        if w != 1:
            return w, w * w % m
    raise ValueError("no cube root of unity")


def pt(tx, ty):
    if tx == "inf":
        return None
    return (int(tx, 16), int(ty, 16))


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    counts = {}
    errors = []
    cur = None       # Curve or None
    p = None         # current modulus for field/Montgomery ops
    n = None
    rng = None
    step_idx = 0
    delta_seen = False
    section = None
    nlines = 0
    stepbits = None
    nsteps = None
    glv = None       # (omega, lam) for a 6-fold GLV curve section, verified
    glv_seen = False
    canonx_seen = 0
    last_rot = None

    def bad(lineno, line, why):
        if len(errors) < 30:
            errors.append("line %d: %s  [%s]" % (lineno, line.strip(), why))
        else:
            errors.append(None)

    with open(sys.argv[1]) as f:
        for lineno, line in enumerate(f, 1):
            t = line.split()
            if not t:
                continue
            op = t[0]
            nlines += 1
            counts[op] = counts.get(op, 0) + 1
            try:
                if op == "stepbits":
                    sb = int(t[1])
                    if stepbits is not None or section is not None or not (4 <= sb <= 16):
                        bad(lineno, line, "stepbits must appear once, first, in 4..16")
                    else:
                        stepbits = sb
                        nsteps = 1 << sb
                elif op == "curve":
                    if stepbits is None:
                        bad(lineno, line, "no 'stepbits' line before the first curve")
                        stepbits, nsteps = 13, 1 << 13
                    name = t[1]
                    v = [int(x, 16) for x in t[2:8]]
                    cur = Curve(*v)
                    p, n = cur.p, cur.n
                    rng = SplitMix(SEED_STEPS)
                    step_idx = 0
                    delta_seen = False
                    section = "curve " + name
                    glv, glv_seen, canonx_seen, last_rot = None, False, 0, None
                    if not (p & 1) or p >= (1 << 113) or n >= (1 << 113):
                        bad(lineno, line, "parameter size")
                    if not cur.on(cur.G):
                        bad(lineno, line, "G not on curve")
                    if cur.mul(n, cur.G) is not None:
                        bad(lineno, line, "n*G != O")
                    if pow(2, p - 1, p) != 1 or pow(2, n - 1, n) != 1:
                        bad(lineno, line, "p or n not prime")
                    if (4 * cur.a ** 3 + 27 * cur.b ** 2) % p == 0:
                        bad(lineno, line, "singular curve")
                elif op == "glv":
                    w, lam = int(t[1], 16), int(t[2], 16)
                    if cur is None or not is_glv6(cur) or glv_seen:
                        bad(lineno, line, "glv line outside a (single) 6-fold GLV curve section")
                    else:
                        glv_seen = True
                        w1, w2 = cube_roots_of_unity(cur.p)
                        ew = w1 if w1 * R % cur.p < w2 * R % cur.p else w2
                        if w != ew:
                            bad(lineno, line, "omega is not the cube root with the smaller Montgomery form")
                        elif lam in (0, 1) or pow(lam, 3, cur.n) != 1:
                            bad(lineno, line, "lam is not a nontrivial cube root of unity mod n")
                        elif cur.mul(lam, cur.G) != (w * cur.G[0] % cur.p, cur.G[1]):
                            bad(lineno, line, "lam*G != (omega*gx, gy)")
                        else:
                            glv = (w, lam)
                elif op == "mod":
                    cur = None
                    p = int(t[1], 16)
                    n = None
                    section = "mod"
                elif op == "end":
                    if cur is not None and is_glv6(cur) and (glv is None or canonx_seen == 0):
                        bad(lineno, line, "6-fold GLV curve without a verified glv line and canonx lines")
                    if cur is not None:
                        if step_idx != nsteps:
                            bad(lineno, line, "expected %d step lines, got %d" % (nsteps, step_idx))
                        if not delta_seen:
                            bad(lineno, line, "missing delta line")
                    section = None
                elif op == "tomont":
                    x, X = int(t[1], 16), int(t[2], 16)
                    if X != x * R % p:
                        bad(lineno, line, "tomont")
                elif op == "mmul":
                    A, B, r = int(t[1], 16), int(t[2], 16), int(t[3], 16)
                    if r >= p or (r * R - A * B) % p != 0:
                        bad(lineno, line, "mmul")
                elif op == "mmulfs":
                    A, B, r = int(t[1], 16), int(t[2], 16), int(t[3], 16)
                    T = A * B
                    q = (-T * modinv(p, R)) % R
                    s = T + q * p
                    u = s // R
                    if not (0 < A < p and 0 < B < p):
                        bad(lineno, line, "mmulfs operand range")
                    elif s % R != 0:
                        bad(lineno, line, "mmulfs internal (quotient)")
                    elif u < p or u >= 2 * p:
                        bad(lineno, line, "mmulfs: the final subtraction does NOT fire for this vector")
                    elif r != u - p or (r * R - T) % p != 0:
                        bad(lineno, line, "mmulfs result")
                elif op in ("fmul", "fadd", "fsub"):
                    x, y, r = int(t[1], 16), int(t[2], 16), int(t[3], 16)
                    e = {"fmul": x * y, "fadd": x + y, "fsub": x - y}[op] % p
                    if r != e:
                        bad(lineno, line, op)
                elif op == "fneg":
                    x, r = int(t[1], 16), int(t[2], 16)
                    if r != (-x) % p:
                        bad(lineno, line, op)
                elif op == "finv":
                    x, r = int(t[1], 16), int(t[2], 16)
                    e = modinv(x, p) if x % p else 0
                    if r != e:
                        bad(lineno, line, op)
                elif op == "branchk":
                    X, k = int(t[1], 16), int(t[2])
                    if branchk(X, stepbits) != k or not (0 <= k < nsteps):
                        bad(lineno, line, op)
                elif op == "canonx":
                    X, Xc, rot = int(t[1], 16), int(t[2], 16), int(t[3])
                    canonx_seen += 1
                    if glv is None:
                        cand = [X % p]
                    else:
                        w = glv[0]
                        # X*omega in Montgomery form is X*omega_mont*R^-1 == X*omega (mod p)
                        cand = [X % p, X * w % p, X * w * w % p]
                    er = min(range(len(cand)), key=lambda i: (cand[i], i))
                    if Xc != cand[er] or rot != er:
                        bad(lineno, line, op)
                    last_rot = rot
                elif op == "canon":
                    Y, Yc, fl = int(t[1], 16), int(t[2], 16), int(t[3])
                    efl = 1 if Y > p - Y else 0
                    eY = p - Y if efl else Y
                    erot = last_rot if last_rot is not None else 0
                    if Yc != eY or fl != (erot << 1 | efl):
                        bad(lineno, line, op)
                    last_rot = None
                elif op in ("sadd", "ssub", "smul"):
                    u, v, r = int(t[1], 16), int(t[2], 16), int(t[3], 16)
                    e = {"smul": u * v, "sadd": u + v, "ssub": u - v}[op] % n
                    if r != e:
                        bad(lineno, line, op)
                elif op == "sneg":
                    u, r = int(t[1], 16), int(t[2], 16)
                    if r != (-u) % n:
                        bad(lineno, line, op)
                elif op == "sinv":
                    u, r = int(t[1], 16), int(t[2], 16)
                    if r >= n or r * u % n != 1:
                        bad(lineno, line, op)
                elif op == "ecmul":
                    k = int(t[1], 16)
                    P, Rr = pt(t[2], t[3]), pt(t[4], t[5])
                    if not cur.on(P) or cur.mul(k, P) != Rr:
                        bad(lineno, line, op)
                elif op == "ecadd":
                    P, Q, Rr = pt(t[1], t[2]), pt(t[3], t[4]), pt(t[5], t[6])
                    if not cur.on(P) or not cur.on(Q) or cur.add(P, Q) != Rr:
                        bad(lineno, line, op)
                elif op == "ecdbl":
                    P, Rr = pt(t[1], t[2]), pt(t[3], t[4])
                    if cur.add(P, P) != Rr:
                        bad(lineno, line, op)
                elif op == "step":
                    k, c = int(t[1]), int(t[2], 16)
                    M = pt(t[3], t[4])
                    ec = rng.draw_nonzero(n)
                    if k != step_idx or c != ec:
                        bad(lineno, line, "step scalar (splitmix stream)")
                    elif cur.mul(c, cur.G) != M:
                        bad(lineno, line, "M_k != c_k*G")
                    step_idx += 1
                elif op == "delta":
                    c = int(t[1], 16)
                    D = pt(t[2], t[3])
                    if step_idx != nsteps:
                        bad(lineno, line, "delta before all steps")
                    ec = rng.draw_nonzero(n)
                    if c != ec or cur.mul(c, cur.G) != D:
                        bad(lineno, line, "DELTA / D")
                    delta_seen = True
                else:
                    bad(lineno, line, "unknown op")
            except Exception as exc:  # malformed line
                bad(lineno, line, "exception: %r" % (exc,))

    if section is not None:
        errors.append("file ended inside section '%s' (missing 'end')" % section)
    required = ["stepbits", "curve", "mod", "tomont", "mmul", "mmulfs", "fmul", "fadd", "fsub",
                "fneg", "finv", "branchk", "canon", "sadd", "ssub", "sneg", "smul", "sinv",
                "ecmul", "ecadd", "ecdbl", "step", "delta"]
    for r in required:
        if counts.get(r, 0) == 0:
            errors.append("no '%s' lines in dump" % r)

    print("check_field: stepbits=%s, %d lines: %s" % (
        stepbits, nlines, ", ".join("%s=%d" % (k, counts[k]) for k in sorted(counts))))
    if errors:
        shown = [e for e in errors if e is not None]
        for e in shown:
            print("MISMATCH " + e)
        print("check_field: FAILED (%d problems)" % len(errors))
        return 1
    print("check_field: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
