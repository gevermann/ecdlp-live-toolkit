#!/usr/bin/env python3
"""Unit tests for solvers/ss512_trapdoor/scan_trapdoor.py."""
import math
import random
import unittest

import scan_trapdoor as st


class TestTrapdoorScanner(unittest.TestCase):
    def test_curve_invariants_and_svdw(self):
        for name, c in st.CURVES.items():
            with self.subTest(curve=name):
                self.assertTrue(st.is_prime(c["p"]))
                self.assertTrue(st.is_prime(c["n"]))
                self.assertEqual(c["p"] + 1, c["h"] * c["n"])
                g = (c["gx"], c["gy"])
                self.assertEqual((g[1] ** 2 - (g[0] ** 3 + c["a"] * g[0] + c["b"])) % c["p"], 0)
                self.assertIsNone(st.ec_mul(c["n"], g, c["a"], c["p"]))
                self.assertTrue(st.verify_derive_q(c))

    def test_planted_cyclotomic_trapdoor_detected(self):
        # Build p | Phi_12(u) = u^4 - u^2 + 1 with cofactor k > 1000 (far past naive max_k=32).
        phi12 = st.cyclotomic_poly(12)
        self.assertEqual(phi12, [1, 0, -1, 0, 1])
        u = (1 << 100) + 1234567
        val = st.eval_hom_z(phi12, u, 1)
        # Strip small factors to get a large prime factor p with a huge cofactor k = val // p.
        primes = st.sieve_primes(10000)
        rem = val
        for q in primes:
            while rem % q == 0:
                rem //= q
        # Search small offsets until rem is prime and cofactor is > 100 bits (use a known prime factor).
        found = None
        for du in range(5000):
            cand_u = (1 << 110) + du
            v = st.eval_hom_z(phi12, cand_u, 1)
            # Force a huge cofactor by finding a ~220b composite multiple: take v = k*p where p is prime and k ~ 2^120.
            # Simpler: pick a prime divisor directly when small factors exist; check v//d is prime with d > 2^60.
            t = v
            small = 1
            for q in primes:
                while t % q == 0:
                    t //= q
                    small *= q
            if small.bit_length() >= 32 and st.is_prime(t):
                found = (cand_u, t, small)
                break
        if found is None:
            # Construct directly via modular lift: pick prime p ~ 2^300 dividing f(a/b) for large a,b?
            # Easier: plant a 256-bit prime factor of (a^4 - a^2*b^2 + b^4) with b=1, small k (~2^40) OR
            # just test with any prime divisor > 2^128 of Phi_12(u) (still guarantees cofactor k > 1!).
            for du in range(2000):
                cand_u = (1 << 90) + du
                v = st.eval_hom_z(phi12, cand_u, 1)
                t = v
                small = 1
                for q in primes:
                    while t % q == 0:
                        t //= q
                        small *= q
                if small >= 1000 and st.is_prime(t):
                    found = (cand_u, t, small)
                    break
        self.assertIsNotNone(found, "failed to construct synthetic Phi_12 prime")
        u_hit, p_hit, k_hit = found
        self.assertGreaterEqual(k_hit, 1000)
        hits = st.find_nontrivial_short_root(phi12, p_hit, thresh_bits=120, rng=random.Random(1))
        self.assertTrue(any(abs(h[1]) == u_hit and h[2] == 1 for h in hits), f"missed planted root {u_hit}: {hits}")

    def test_planted_rational_root_detected(self):
        # Plant p | (a^3 + 2*a*b^2 - b^3) with rational u = a/b, a,b ~ 2^80, nontrivial cofactor k > 1.
        f = [-1, 2, 0, 1]  # x^3 + 2x - 1
        primes = st.sieve_primes(10000)
        found = None
        a0, b0 = (1 << 80) + 17, (1 << 79) + 5
        for da in range(2000):
            a = a0 + da
            b = b0
            if math.gcd(a, b) != 1:
                continue
            v = abs(st.eval_hom_z(f, a, b))
            t = v
            small = 1
            for q in primes:
                while t % q == 0:
                    t //= q
                    small *= q
            if small >= 100 and st.is_prime(t):
                found = (a, b, t, small)
                break
        self.assertIsNotNone(found, "failed to construct synthetic rational-root prime")
        a_hit, b_hit, p_hit, k_hit = found
        self.assertGreaterEqual(k_hit, 100)
        hits = st.find_nontrivial_short_root(f, p_hit, thresh_bits=90, rng=random.Random(2))
        self.assertTrue(
            any(h[0] == "rat" and abs(h[1]) == a_hit and h[2] == b_hit for h in hits),
            f"missed planted rational root {a_hit}/{b_hit}: {hits}",
        )

    def test_nontrivial_filter_rejects_z_roots(self):
        # x^2 - 121 has Z-roots +-11, which MUST be filtered out because eval_hom_z == 0.
        p = st.CURVES["ss-512-trapdoor"]["p"]
        f = [-121, 0, 1]
        hits = st.find_nontrivial_short_root(f, p, thresh_bits=230, rng=random.Random(3))
        self.assertEqual(hits, [])

    def test_factor_small_reports_prime_remainder(self):
        primes = st.sieve_primes(1000)
        facs, rem, complete = st.factor_small(st.CURVES["ss-512-trapdoor"]["h"], primes)
        self.assertTrue(complete)
        self.assertEqual(facs, {2: 2, 5: 1, 31: 1, 71: 1})
        self.assertEqual(rem, 263)

    def test_williams_pp1_finds_smooth_pp1_factor(self):
        # p + 1 is 100-smooth while p - 1 is not; also require a P^2-4 NQR seed in (3, 5, 7, 11).
        primes = st.sieve_primes(1000)
        small = [r for r in primes if r <= 100]
        base = 2 * 3 * 7 * 11 * 13 * 17 * 19 * 23 * 29
        cand = None
        for k in (1, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59):
            for e in range(1, 30):
                t = (1 << e) * k * base - 1
                if not st.is_prime(t):
                    continue
                if st.factor_small(t - 1, small)[1] <= 1000:
                    continue
                if any(pow(P * P - 4, (t - 1) >> 1, t) == t - 1 for P in (3, 5, 7, 11)):
                    cand = t
                    break
            if cand is not None:
                break
        self.assertIsNotNone(cand)
        q = (1 << 63) + 1
        while not st.is_prime(q) or st.factor_small(q + 1, small)[1] < 1000:
            q += 2
        g = st.williams_pp1(cand * q, primes, b1=300)
        self.assertEqual(g, cand)


if __name__ == "__main__":
    unittest.main()
