/* ss-68 field: p = 0xc9a5eb21bf1ad0167 is 68 bits and has no 2^k - c form (2^68 mod p is 66 bits),
   so Crandall reduction is unavailable. Montgomery instead, R = 2^128.
   Elements are held in Montgomery form (x*R mod p). mulm preserves the domain, so the walk, the DP
   predicate and the 32-bit table key all run on the Montgomery representative. That is self-consistent;
   it only matters at the boundaries (curve setup, parsing Q, printing), which convert explicitly. */
#define P_LO 0x9a5eb21bf1ad0167ULL
#define P_HI 0xcULL
static const u128 P    = ((u128)P_HI<<64)|P_LO;
static const u64  MN0  = 0xd8e370312dea75a9ULL;                      /* -P^-1 mod 2^64 */
static const u128 MR2  = ((u128)0x3ULL<<64)|0x4d5fdb248f4f1a7bULL;   /* 2^256 mod P */
static const u128 MONE = (u128)0xe9f0e31f44ac7be0ULL;                 /* 2^128 mod P = 1 in Montgomery form */

/* REDC: T (3 limbs, t3 == 0 since a,b < P < 2^68 => T < P^2 < 2^136) -> T*R^-1 mod P */
static inline u128 redc4(u64 t0, u64 t1, u64 t2, u64 t3){
  /* Round 0: eliminate t0 with P = (12 << 64) | P_LO */
  {
    u64 m = t0 * MN0;
    u128 m12 = (u128)m * 12ULL;
    u128 s0 = (u128)m * P_LO + t0;
    u128 s1 = m12 + t1 + (s0 >> 64);
    t1 = (u64)s1;
    u128 s2 = (u128)t2 + (s1 >> 64);
    t2 = (u64)s2;
    t3 += (u64)(s2 >> 64);
  }
  /* Round 1: eliminate t1 */
  {
    u64 m = t1 * MN0;
    u128 m12 = (u128)m * 12ULL;
    u128 s1 = (u128)m * P_LO + t1;
    u128 s2 = m12 + t2 + (s1 >> 64);
    t2 = (u64)s2;
    t3 += (u64)(s2 >> 64);
  }
  u128 r = ((u128)t3 << 64) | t2;
  return r >= P ? r - P : r;
}
static inline u128 mulm(u128 a, u128 b){
  u64 a0 = (u64)a, a1 = (u64)(a >> 64), b0 = (u64)b, b1 = (u64)(b >> 64);
  u128 lo = (u128)a0 * b0;
  u128 mid = (lo >> 64) + (u128)a1 * b0 + (u128)a0 * b1; /* < 25 * 2^64 */
  u64 hi = (u64)(mid >> 64) + a1 * b1;                    /* <= 24 + 144 = 168 */
  return redc4((u64)lo, (u64)mid, hi, 0);
}
static inline u128 addm(u128 a, u128 b){ u128 s=a+b; return s>=P? s-P : s; }
static inline u128 subm(u128 a, u128 b){ return a>=b? a-b : a+P-b; }
static inline u128 to_mont(u128 a){ return mulm(a, MR2); }
static inline u128 of_mont(u128 a){ return mulm(a, 1); }
static const u128 MR3 = ((u128)0x2ULL<<64)|0x50b392374c219c85ULL;   /* 2^384 mod P */
/* Exact x * 2^-k mod P for 0 <= x < P < 2^68 and 1 <= k <= 60 (x + (2^60-1)*P < 0.79 * 2^128). */
static inline u128 div2k_68(u128 x, int k){
  u64 m = ((u64)x * MN0) & ((1ULL << k) - 1ULL);
  return (x + (u128)m * P_LO + (((u128)m * 12ULL) << 64)) >> k;
}
static inline u128 div2k_any(u128 x, int k){
  if(__builtin_expect(k > 60, 0)){ x = div2k_68(x, 60); k -= 60; }
  return k ? div2k_68(x, k) : x;
}
static inline int ctz_u128(u128 x){
  return (u64)x ? __builtin_ctzll((u64)x) : (64 + __builtin_ctzll((u64)(x >> 64)));
}

/* Binary extended Euclid with odd-invariant single-ctz + multi-bit div2k Montgomery halving
   and a u64 (u, v) inner loop once (u | v) fits in 64 bits (~94% of iterations). */
static u128 invm(u128 a){
  if(__builtin_expect(a >= P, 0)) a %= P;
  if(__builtin_expect(a == 0, 0)) return 0;
  u128 u = a, v = P, x1 = 1, x2 = 0;
  {
    int kz = ctz_u128(u);
    if(kz){ u >>= kz; x1 = div2k_any(x1, kz); }
  }
  while(((u | v) >> 64) != 0){
    if(u >= v){
      u -= v; x1 = subm(x1, x2);
      if(u == 0) return mulm(x2, MR3);
      int kz = ctz_u128(u);
      u >>= kz; x1 = div2k_any(x1, kz);
    } else {
      v -= u; x2 = subm(x2, x1);
      if(v == 0) return mulm(x1, MR3);
      int kz = ctz_u128(v);
      v >>= kz; x2 = div2k_any(x2, kz);
    }
  }
  u64 u64v = (u64)u, v64 = (u64)v;
  while(u64v != v64){
    if(u64v > v64){
      u64v -= v64; x1 = subm(x1, x2);
      int kz = __builtin_ctzll(u64v);
      u64v >>= kz; x1 = div2k_any(x1, kz);
    } else {
      v64 -= u64v; x2 = subm(x2, x1);
      int kz = __builtin_ctzll(v64);
      v64 >>= kz; x2 = div2k_any(x2, kz);
    }
  }
  return mulm(x1, MR3);
}
