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

/* REDC: T (4 limbs, T < P*R) -> T*R^-1 mod P */
static inline u128 redc4(u64 t0,u64 t1,u64 t2,u64 t3){
  u64 t[4]={t0,t1,t2,t3};
  const u64 pl[2]={P_LO,(u64)P_HI};
  for(int i=0;i<2;i++){
    u64 m = t[i]*MN0;                                   /* mod 2^64 */
    u128 carry=0;
    for(int j=0;j<2;j++){ u128 s=(u128)m*pl[j]+t[i+j]+carry; t[i+j]=(u64)s; carry=s>>64; }
    for(int j=i+2;j<4&&carry;j++){ u128 s=(u128)t[j]+carry; t[j]=(u64)s; carry=s>>64; }
  }
  u128 r=((u128)t[3]<<64)|t[2];
  return r>=P? r-P : r;
}
static inline u128 mulm(u128 a, u128 b){
  u64 a0=(u64)a, a1=(u64)(a>>64), b0=(u64)b, b1=(u64)(b>>64);
  u128 lo=(u128)a0*b0;
  u128 mid=(lo>>64)+(u128)a1*b0+(u128)a0*b1;            /* < 2^70 */
  u128 hi=(mid>>64)+(u128)a1*b1;                        /* < 2^9  */
  return redc4((u64)lo,(u64)mid,(u64)hi,(u64)(hi>>64));
}
static inline u128 addm(u128 a, u128 b){ u128 s=a+b; return s>=P? s-P : s; }
static inline u128 subm(u128 a, u128 b){ return a>=b? a-b : a+P-b; }
static inline u128 to_mont(u128 a){ return mulm(a, MR2); }
static inline u128 of_mont(u128 a){ return mulm(a, 1); }
static const u128 MR3 = ((u128)0x2ULL<<64)|0x50b392374c219c85ULL;   /* 2^384 mod P */

/* Binary extended Euclid on the Montgomery representative, then one correction multiply.
   eea(a*R) = (a*R)^-1 = a^-1 * R^-1, and mulm(that, R3) = a^-1 * R^-1 * R^3 * R^-1 = a^-1 * R,
   which is a^-1 in Montgomery form. This replaces a ~100-multiply Fermat chain with ~140 cheap
   shift/subtract steps plus one mulm, which is what lets SB drop and the DP-arrival transient
   (SB*2^DPBITS/2r, a floor no thread count can touch) shrink with it. */
static u128 invm(u128 a){
  if(a>=P) a%=P;
  /* 0 has no inverse. Without this the first `while(!(u&1))` spins forever on u=0;
     returning 0 turns a hang into a wrong answer, which is far easier to notice.
     No hot-path cost: it is hoisted out of the loop. Every current call site already
     passes a nonzero value, so this is defensive only. */
  if(a==0) return 0;
  u128 u=a, v=P, x1=1, x2=0;
  while(u!=1 && v!=1){
    while(!(u&1)){ u>>=1; x1 = (x1&1)? (x1+P)>>1 : x1>>1; }
    while(!(v&1)){ v>>=1; x2 = (x2&1)? (x2+P)>>1 : x2>>1; }
    if(u>=v){ u-=v; x1 = subm(x1,x2); } else { v-=u; x2 = subm(x2,x1); }
  }
  return mulm(u==1? x1 : x2, MR3);
}
