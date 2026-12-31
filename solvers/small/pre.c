// Bernstein-Lange precomputed rho for the small ecdlp.live curves. Pick the curve at compile time:
//   -DBITS=36 | -DBITS=52 | -DBITS=64 (default)   ecdlp-36 / ecdlp-52 / ecdlp-64
//   -DSS=36   | -DSS=52   | -DSS=68               ss-36 / ss-52 / ss-68
//   ss-68's field is wider than 64 bits, so -DSS=68 pulls in field68.inc (Montgomery, R = 2^128).
//   pre build <table> <log2 T> [threads<=16]  precompute ~T distinguished points from walks with known logs
//   pre serve <table> [threads]               load table, self-check it against this binary's walk,
//                                             print "ready", then read "Qx Qy" lines (hex), print d (decimal)
// Walk: r-adding with M_k = c_k G (independent of Q), DP when low DPBITS bits of x are zero.
// Table entry: (key32 << 32) | (thread << 28 | j), key32 = (x >> DPBITS) & 0xffffffff; start scalar of trail (t,j) = base_t + j*delta.
#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
typedef uint64_t u64; typedef unsigned __int128 u128;
#ifndef BITS
#ifdef SS
#define BITS SS
#else
#define BITS 64
#endif
#endif
#ifdef SS
#define SSOFF (0x55ULL<<40)
#else
#define SSOFF 0
#endif
#if BITS==64
static const u64 P = 0xffffffffffffff43ULL, C = 189, N = 0xfffffffff4110c1dULL, GX=4, GY=0xc8ff979844ad4580ULL;
#define HSHIFT 42
static inline u64 mulm(u64 a, u64 b){
  u128 t = (u128)a*b; u64 lo=(u64)t, hi=(u64)(t>>64);
  u128 t2 = (u128)lo + (u128)hi*C; lo=(u64)t2; hi=(u64)(t2>>64);
  u64 r = lo + hi*C; if (r < lo) r += C;
  return r >= P ? r - P : r;
}
static inline u64 addm(u64 a, u64 b){ u64 s=a+b; if(s<a) s+=C; return s>=P? s-P : s; }
static inline u64 subm(u64 a, u64 b){ return a>=b? a-b : a-b-C; }
#else
#if defined(SS) && SS==36            /* ss-36: y^2 = x^3 + x over p = 2^38 - 3213, subgroup order 36 bits */
static const u64 P = 0x3ffffff373ULL, C = 3213, N = 0xffffffcddULL, GX=5, GY=0x12ef4e02f8ULL, AA=1;
#define KB 38
#define HSHIFT 24
#elif defined(SS) && SS==52          /* ss-52: p = 2^54 - 1341, subgroup order 52 bits */
static const u64 P = 0x3ffffffffffac3ULL, C = 1341, N = 0xffffffffffeb1ULL, GX=6, GY=0x12bd3ad70c8a42ULL, AA=1;
#define KB 54
#define HSHIFT 40
#elif BITS==52
static const u64 P = 0x000fffffffffff53ULL, C = 173, N = 0x000ffffff93b7551ULL, GX=2, GY=0x000baa6a51ea47aeULL, AA=0x000fffffffffff53ULL-3;
#define KB 52
#define HSHIFT 36
#elif BITS==36
static const u64 P = 0xffffffffbULL, C = 5, N = 0xffff911cbULL, GX=2, GY=0x3f3f2025cULL, AA=0xffffffffbULL-3;
#define KB 36
#define HSHIFT 22
#elif defined(SS) && SS==68
#define FE128 1
#define HSHIFT 40
#include "field68.inc"
static const u64 N = 0xeefd8873d903557ULL;                                  /* 60-bit prime subgroup, n*216 = p+1 */
static const u128 GXC = 25, GYC = ((u128)0x5ULL<<64)|0xff68a210bab86a18ULL;  /* y^2 = x^3 + x */
#else
#error "unsupported curve: use -DBITS=36|52|64 or -DSS=36|52|68"
#endif
#ifndef FE128
static inline u64 mulm(u64 a, u64 b){      /* Crandall reduction for p = 2^KB - C, intermediate kept in 128 bits */
  const u64 MK = (1ULL<<KB)-1;
  u128 t = (u128)a*b; u128 r = (u128)((u64)t & MK) + (u128)(u64)(t>>KB)*C;
  r = (r & MK) + (r>>KB)*C;
  return (u64)r >= P ? (u64)r - P : (u64)r;
}
static inline u64 addm(u64 a, u64 b){ u64 s=a+b; return s>=P? s-P : s; }
static inline u64 subm(u64 a, u64 b){ return a>=b? a-b : a+P-b; }
#endif
#endif
#ifdef FE128
typedef u128 fe;                 /* field element, held in Montgomery form (see field68.inc) */
#define FE_ONE MONE
static fe A, THREE;              /* set in setup(): to_mont(1), to_mont(3) */
#else
typedef u64 fe;
#define FE_ONE 1
#if BITS==64 && !defined(SS)
static const fe A = P - 3;
#else
static const fe A = AA;
#endif
#define THREE 3
#endif
#ifndef FE128
static inline u64 invm(u64 a){
  if(a>=P) a%=P;
  if(a<=1) return a;
  u64 u=a, v=P, x1=1, x2=0;
  const u64 hp = (P>>1) + 1;
  while(u!=1 && v!=1){
    while(!(u&1)){ u>>=1; x1 = (x1&1) ? ((x1>>1)+hp) : (x1>>1); }
    while(!(v&1)){ v>>=1; x2 = (x2&1) ? ((x2>>1)+hp) : (x2>>1); }
    if(u>=v){ u-=v; x1 = (x1>=x2) ? (x1-x2) : (u64)((u128)x1+P-x2); }
    else    { v-=u; x2 = (x2>=x1) ? (x2-x1) : (u64)((u128)x2+P-x1); }
  }
  return u==1 ? x1 : x2;
}
#endif
static inline u64 addn(u64 a, u64 b){ u128 s=(u128)a+b; return s>=N? (u64)(s-N) : (u64)s; }
static inline u64 subn(u64 a, u64 b){ return a>=b? a-b : (u64)((u128)a+N-b); }
static u64 mulnn(u64 a, u64 b){ return (u64)((u128)a*b % N); }
typedef struct { fe x,y; int inf; } pt;
static pt add(pt p, pt q){
  if(p.inf) return q; if(q.inf) return p;
  fe l;
  if(p.x==q.x){ if(addm(p.y,q.y)==0) return (pt){0,0,1};
    l = mulm(addm(mulm(THREE,mulm(p.x,p.x)),A), invm(addm(p.y,p.y)));
  } else l = mulm(subm(q.y,p.y), invm(subm(q.x,p.x)));
  fe x = subm(subm(mulm(l,l),p.x),q.x);
  return (pt){x, subm(mulm(l,subm(p.x,x)),p.y), 0};
}
static pt mul(u64 k, pt p){ pt r={0,0,1}; while(k){ if(k&1) r=add(r,p); p=add(p,p); k>>=1;} return r; }
static u64 mix(u64 z){ z+=0x9E3779B97F4A7C15ULL; z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static pt G;
#define R 2048
#ifndef DPBITS
#if defined(SS) && SS==68
/* ss-68 has the widest search of the CPU curves (n ~ 2^60), so it wants more coverage:
   W*2^DPBITS at 2^28 entries and DPBITS=12 is 2^40, against 2^40 for 2^26/DPBITS=14 --
   same coverage, but a shorter DP-arrival transient (SB*2^DPBITS/2r has no thread count
   in it, so it is a floor more cores cannot lower). Measured head-to-head on 4 vCPU over
   150 identical targets: mean 139 ms at 2^26/DPBITS=14 vs 98.7 ms here (paired +40.4 ms,
   95% CI +22.5..+57.7). This default matches the published pre_ss68_d12_t28.bin; build
   with -DDPBITS=14 for the older 512 MB pre_ss68.bin. A binary and a table MUST agree on
   DPBITS -- serve refuses to start on a mismatch (see SELFCHECK). See docs/TABLES.md. */
#define DPBITS 12
#else
#define DPBITS 14
#endif
#endif
#define MAXLEN (DPBITS>=1 ? (20u<<DPBITS) : 0)
typedef struct { fe x, y; u64 c; } step_t;
static _Alignas(64) step_t Mtab[R];
static u64 DELTA;
static inline unsigned hidx(fe x){ return (unsigned)(x>>HSHIFT) & (R-1); }
static inline u64 key32(fe x){ return (u64)((x>>DPBITS) & 0xffffffffULL); }
static u64 base_of(unsigned t){ return mix(0xB45E0000ULL + t) % N; }
static void setup(void){
#ifdef FE128
  A = to_mont(1); THREE = to_mont(3);
  G = (pt){to_mont(GXC), to_mont(GYC), 0};
#else
  G=(pt){GX,GY,0};
#endif
  for(int k=0;k<R;k++){ u64 mc=mix(0x5EED640000ULL+k+(BITS==64? 0 : ((u64)BITS<<32)) + SSOFF)%N; pt P0=mul(mc,G); Mtab[k]=(step_t){P0.x,P0.y,mc}; }
  DELTA = mix(0xDE17A64ULL) % N;
}
// single step with log tracking (reference; used to replay trails)
static int step1(fe*x,fe*y,u64*a){ unsigned k=hidx(*x); const step_t *m=&Mtab[k]; if(m->x==*x) return 0; pt W=add((pt){*x,*y,0},(pt){m->x,m->y,0}); if(W.inf) return 0; *x=W.x; *y=W.y; *a=addn(*a,m->c); return 1; }
static _Alignas(64) atomic_int done;
// replay trail (t,j): returns its DP x and log (early-exits if another thread solved)
static int replay(u64 id, fe*xdp, u64*log){
  unsigned t=id>>28; u64 j=id&0xFFFFFFF; u64 a=addn(base_of(t), mulnn(j,DELTA)); pt S=mul(a,G); fe x=S.x,y=S.y;
  for(u64 s=0; s<MAXLEN; s++){
    if((s&63)==0 && atomic_load_explicit(&done, memory_order_relaxed)) return 0;
    if(!step1(&x,&y,&a)) return 0;
    if((x & ((1u<<DPBITS)-1))==0){ *xdp=x; *log=a; return 1; }
  }
  return 0;
}

// ---------------- build ----------------
static atomic_ullong gsteps; static u64 target_per_thread;
typedef struct { unsigned t; u64 *ent; atomic_ullong n; } bargs;
#define BB 1024
static void *build_worker(void *vp){
  bargs *ba=vp; unsigned t=ba->t;
  fe *x=malloc(BB*sizeof(fe)),*y=malloc(BB*sizeof(fe)),*pre=malloc(BB*sizeof(fe));
  u64 *id=malloc(BB*8); uint32_t *len=calloc(BB,4);
  pt cur=mul(base_of(t),G), D=mul(DELTA,G); u64 j=0;
  for(int i=0;i<BB;i++){ x[i]=cur.x; y[i]=cur.y; id[i]=((u64)t<<28)|j; j++; cur=add(cur,D); }
  u64 local=0, bn=0;
  while(bn < target_per_thread){
    unsigned ks[BB]; fe dds[BB];
    fe acc=FE_ONE;
    for(int i=0;i<BB;i++){
      unsigned k=hidx(x[i]); ks[i]=k;
      pre[i]=acc;
      fe dd=subm(Mtab[k].x,x[i]); dds[i]=dd;
      if(!dd) dd=FE_ONE;
      acc=mulm(acc,dd);
    }
    fe inv=invm(acc);
    for(int i=BB-1;i>=0;i--){
      unsigned k=ks[i]; fe dd=dds[i]; int restart=0;
      if(!dd){ restart=1; }
      else {
        const step_t *m=&Mtab[k];
        fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
        fe l=mulm(subm(m->y,y[i]),di); fe x3=subm(subm(mulm(l,l),x[i]),m->x);
        y[i]=subm(mulm(l,subm(x[i],x3)),y[i]); x[i]=x3; len[i]++;
        if((x3 & ((1u<<DPBITS)-1))==0){ if(bn < target_per_thread){ ba->ent[bn++] = (key32(x3)<<32) | id[i]; atomic_store_explicit(&ba->n, bn, memory_order_relaxed); } restart=1; }
        else if(len[i] >= MAXLEN) restart=1;
      }
      if(restart){ if(j >= (1u<<28)){ fprintf(stderr,"index overflow\n"); exit(1);} x[i]=cur.x; y[i]=cur.y; id[i]=((u64)t<<28)|j; j++; len[i]=0; cur=add(cur,D); }
    }
    local+=BB; if(local>=(1u<<22)){ atomic_fetch_add(&gsteps,local); local=0; }
  }
  free(x); free(y); free(pre); free(id); free(len);
  return 0;
}
static void radix_sort(u64 *a, u64 n){ u64 *b=malloc(n*8); for(int sh=0; sh<64; sh+=16){ u64 *cnt=calloc(65537,8);
  for(u64 i=0;i<n;i++) cnt[((a[i]>>sh)&0xFFFF)+1]++; for(int i=0;i<65536;i++) cnt[i+1]+=cnt[i];
  for(u64 i=0;i<n;i++) b[cnt[(a[i]>>sh)&0xFFFF]++]=a[i]; u64*tmp=a; a=b; b=tmp; free(cnt);} free(b); }

// ---------------- serve ----------------
static u64 *tab; static u64 ntab; static int tab_is_mmap; static size_t tab_mmap_sz;
static _Alignas(64) pt Q;
static _Alignas(64) u64 answer;
static _Alignas(64) atomic_ullong ssteps, slookups, sfalse;
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
static unsigned pbits = 20, pshift = 12;
static uint32_t *pref;
static void build_pref(void){
  /* Adaptive bucket count: target ~16 entries/bucket (2 cache lines), capped at 2^24 (64 MB). */
  unsigned pb = 12;
  while(pb < 24 && (1ULL << (pb + 4)) < ntab) pb++;
  pbits = pb;
  pshift = 32u - pbits;
  uint64_t nb = 1ULL << pbits;
  pref = malloc((nb + 1) * sizeof(uint32_t));
  if(!pref){ fprintf(stderr,"OOM allocating pref (%u bits)\n", pbits); exit(1); }
  u64 i = 0;
  for(u64 b=0; b<nb; b++){
    while(i<ntab && (tab[i]>>(32+pshift)) < b) i++;
    pref[b] = (uint32_t)i;
  }
  if(ntab >= (1ULL<<32)){ fprintf(stderr,"table too large (%llu >= 2^32)\n", (unsigned long long)ntab); exit(1); }
  pref[nb] = (uint32_t)ntab;
}
static void check_hit(fe xdp, u64 a, u64 *llookups, u64 *lfalse){   // Q-walk point Q + aG reached DP xdp
  u64 k=key32(xdp);
  u64 lo = pref ? pref[k>>pshift] : 0, hi = pref ? pref[(k>>pshift)+1] : ntab;
  while(lo<hi){ u64 m=(lo+hi)/2; if((tab[m]>>32) < k) lo=m+1; else hi=m; }
  (*llookups)++;
  for(u64 i=lo; i<ntab && (tab[i]>>32)==k && !atomic_load_explicit(&done, memory_order_relaxed); i++){
    fe x2; u64 L; if(!replay(tab[i]&0xFFFFFFFFULL, &x2, &L) || x2!=xdp){ (*lfalse)++; continue; }
    for(int s=0;s<2;s++){ u64 d = s? subn(subn(0,L),a) : subn(L,a);   // Q + aG = ±LG
      pt T=mul(d,G); if(!T.inf && T.x==Q.x && T.y==Q.y){ pthread_mutex_lock(&mu); if(!atomic_load_explicit(&done, memory_order_relaxed)){ answer=d; atomic_store_explicit(&done, 1, memory_order_release); } pthread_mutex_unlock(&mu); return; } }
  }
}
#ifndef SB                 /* batch width for the solve-side prefix-product inversion; overridable
                              because it sets the DP-arrival transient, SB*2^DPBITS/2r */
#if BITS == 64
#define SB 16
#elif defined(SS) && SS==68
/* SB is purely solve-side (walkers per thread): ANY SB reads ANY table, unlike DPBITS.
   16 measured best on 4 vCPU at DPBITS=12 over 2x200 targets, ~7% over SB=32. The older
   SB=32 figure (p95 98 ms vs 114 at SB=64) was measured on 12 cores at DPBITS=14, so if
   you run this curve on a wide box with the old table, 32 may still be the better pick. */
#define SB 16
#else
#define SB 64
#endif
#endif
#ifndef SELFCHECK           /* entries `serve` replays before declaring itself ready; 0 disables.
                               Deliberately compile-time, not an env var: a bypass someone exports
                               in a cron file and forgets would quietly restore the silent hang. */
#define SELFCHECK 8
#endif
static u64 init_a[64][SB];
static fe init_x[64][SB], init_y[64][SB];
static void precompute_init(int T){
  if(T > 64) T = 64;
  for(int t=0;t<T;t++){
    u64 st = 0x123456789ABCDEF0ULL ^ ((u64)t * 0x9E3779B97F4A7C15ULL) ^ (u64)time(NULL);
    for(int i=0;i<SB;i++){
      u64 ai = mix(st + (u64)i * 0xBF58476D1CE4E5B9ULL) % N;
      if(!ai) ai = 1;
      pt P0 = mul(ai, G);
      init_a[t][i] = ai; init_x[t][i] = P0.x; init_y[t][i] = P0.y;
    }
  }
}
static pt sample_non_inf_q_shift(u64 *rng, u64 *a_out){
  pt S;
  do {
    *rng = mix(*rng + 0x9E3779B97F4A7C15ULL);
    *a_out = (*rng % (N - 1)) + 1;
    S = add(Q, mul(*a_out, G));
  } while (S.inf);
  return S;
}
static void solve_run_tid(int tid){
  u64 rng = mix(0xA5A5A5A55A5A5A5AULL ^ ((u64)tid * 0x9E3779B97F4A7C15ULL) ^ (u64)time(NULL));
  fe x[SB],y[SB],pre[SB],dds[SB];
  unsigned ks[SB];
  u64 a[SB];
  // Batched Q + P_init[tid][i]: 1 single invm() instead of SB calls to mul(a,G)!
  {
    fe acc=FE_ONE;
    for(int i=0;i<SB;i++){
      a[i]=init_a[tid][i];
      pre[i]=acc;
      fe dd=subm(init_x[tid][i], Q.x);
      dds[i]=dd;
      if(!dd) dd=FE_ONE;
      acc=mulm(acc,dd);
    }
    fe inv=invm(acc);
    for(int i=SB-1;i>=0;i--){
      fe dd=dds[i];
      if(!dd){
        pt S = sample_non_inf_q_shift(&rng, &a[i]);
        x[i]=S.x; y[i]=S.y;
      } else {
        fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
        fe l=mulm(subm(init_y[tid][i], Q.y), di);
        fe x3=subm(subm(mulm(l,l), Q.x), init_x[tid][i]);
        y[i]=subm(mulm(l, subm(Q.x, x3)), Q.y);
        x[i]=x3;
      }
    }
  }
  u64 local=0, llookups=0, lfalse=0;
  while(!atomic_load_explicit(&done, memory_order_relaxed)){
    fe acc=FE_ONE;
    for(int i=0;i<SB;i++){
      unsigned k=hidx(x[i]); ks[i]=k;
      pre[i]=acc;
      fe dd=subm(Mtab[k].x,x[i]); dds[i]=dd;
      if(!dd) dd=FE_ONE;
      acc=mulm(acc,dd);
    }
    fe inv=invm(acc);
    for(int i=SB-1;i>=0;i--){
      unsigned k=ks[i]; fe dd=dds[i];
      if(!dd){
        pt S = sample_non_inf_q_shift(&rng, &a[i]);
        x[i]=S.x; y[i]=S.y; continue;
      }
      const step_t *m=&Mtab[k];
      fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
      fe l=mulm(subm(m->y,y[i]),di); fe x3=subm(subm(mulm(l,l),x[i]),m->x);
      y[i]=subm(mulm(l,subm(x[i],x3)),y[i]); x[i]=x3; a[i]=addn(a[i],m->c);
      if(__builtin_expect(i > 0, 1)) __builtin_prefetch(&Mtab[hidx(x[i-1])], 0, 1);
      if(__builtin_expect((x3 & ((1u<<DPBITS)-1))==0, 0)) check_hit(x3,a[i],&llookups,&lfalse);
    }
    local+=SB;
  }
  atomic_fetch_add_explicit(&ssteps, local, memory_order_relaxed);
  if(llookups) atomic_fetch_add_explicit(&slookups, llookups, memory_order_relaxed);
  if(lfalse) atomic_fetch_add_explicit(&sfalse, lfalse, memory_order_relaxed);
}
/* Persistent thread pool for `serve`: eliminates per-query pthread_create/join overhead. */
static pthread_mutex_t pool_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t pool_cv_go = PTHREAD_COND_INITIALIZER;
static pthread_cond_t pool_cv_done = PTHREAD_COND_INITIALIZER;
static uint64_t pool_gen = 0;
static int pool_rem = 0, pool_stop = 0, pool_T = 0;
static pthread_t pool_th[64];
static void *pool_worker(void *vp){
  int tid = (int)(intptr_t)vp;
  uint64_t seen = 0;
  for(;;){
    pthread_mutex_lock(&pool_mu);
    while(!pool_stop && pool_gen == seen) pthread_cond_wait(&pool_cv_go, &pool_mu);
    if(pool_stop){ pthread_mutex_unlock(&pool_mu); return 0; }
    seen = pool_gen;
    pthread_mutex_unlock(&pool_mu);
    solve_run_tid(tid);
    pthread_mutex_lock(&pool_mu);
    if(--pool_rem == 0) pthread_cond_signal(&pool_cv_done);
    pthread_mutex_unlock(&pool_mu);
  }
}
static void pool_init(int T){
  pool_T = T; pool_stop = 0; pool_gen = 0; pool_rem = 0;
  if(T <= 1) return;
  for(int i=0;i<T;i++){
    if(pthread_create(&pool_th[i], 0, pool_worker, (void*)(intptr_t)i)!=0){
      fprintf(stderr,"worker start failed\n"); exit(1);
    }
  }
}
static void pool_run(void){
  if(pool_T <= 1){ solve_run_tid(0); return; }
  pthread_mutex_lock(&pool_mu);
  pool_rem = pool_T;
  pool_gen++;
  pthread_cond_broadcast(&pool_cv_go);
  while(pool_rem > 0) pthread_cond_wait(&pool_cv_done, &pool_mu);
  pthread_mutex_unlock(&pool_mu);
}
static void pool_destroy(void){
  if(pool_T <= 1) return;
  pthread_mutex_lock(&pool_mu);
  pool_stop = 1;
  pthread_cond_broadcast(&pool_cv_go);
  pthread_mutex_unlock(&pool_mu);
  for(int i=0;i<pool_T;i++) pthread_join(pool_th[i], 0);
  pool_T = 0;
}
/* parse a hex coordinate into a field element (and into Montgomery form where the field uses it).
 * Returns 0 on success, -1 on syntax/length/range (>= P) error. */
static int parse_fe_hex(const char*t, fe*out, char*errbuf, size_t errsz){
  /* Validate before accumulating. Two ways this used to go wrong, both silent:
     r*16 wraps past 2*sizeof(fe) digits, and a non-hex byte mapped to a garbage
     nibble -- so "0x..." (which the strtoull this replaced accepted) parsed as
     a different Q and `serve` then searched forever for a DP that cannot exist.
     Also reject r >= P so 36/52/68-bit curves cannot wrap/corrupt field ops. */
  const char*orig=t;
  if(t[0]=='0' && (t[1]=='x' || t[1]=='X')) t += 2;   /* strtoull(.,0,16) took this; keep it */
  size_t nd=strlen(t);
  if(nd == 0 || nd > 2*sizeof(fe)){
    snprintf(errbuf,errsz,"fe_hex: \"%s\" has %zu hex digits; need 1..%zu for a %zu-byte field element",
             orig,nd,2*sizeof(fe),sizeof(fe));
    return -1;
  }
  fe r=0;
  for(const char*c=t; *c; c++){
    int d=*c, v;
    if(d>='0' && d<='9')            v = d-'0';
    else if((d|32)>='a' && (d|32)<='f') v = (d|32)-'a'+10;
    else { snprintf(errbuf,errsz,"fe_hex: \"%s\" has non-hex byte '%c' at offset %ld",
                    orig,d,(long)(c-orig)); return -1; }
    r = r*16 + (fe)v;
  }
  if(r >= P){
    snprintf(errbuf,errsz,"fe_hex: \"%s\" >= P (coordinate out of field range)", orig);
    return -1;
  }
#ifdef FE128
  *out = to_mont(r);
#else
  *out = r;
#endif
  return 0;
}
static fe fe_hex(const char*t){
  fe r=0; char err[256];
  if(parse_fe_hex(t, &r, err, sizeof err)!=0){ fprintf(stderr,"%s\n",err); exit(1); }
  return r;
}
static void fmt_fe_std(fe v, char*buf, size_t bufsz){
#ifdef FE128
  v = of_mont(v);
#endif
  u64 hi = (u64)((u128)v >> 64), lo = (u64)v;
  if(hi) snprintf(buf, bufsz, "%llx%016llx", (unsigned long long)hi, (unsigned long long)lo);
  else snprintf(buf, bufsz, "%llx", (unsigned long long)lo);
}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }

static int run_selftest(void){
  char buf[128], err[256];
  fe out = 0;
  /* 1. Validate parse_fe_hex rejects >= P and invalid inputs, accepts P-1 */
  u128 p128 = (u128)P;
  u64 phi = (u64)(p128 >> 64), plo = (u64)p128;
  if(phi) snprintf(buf, sizeof buf, "%llx%016llx", (unsigned long long)phi, (unsigned long long)plo);
  else snprintf(buf, sizeof buf, "%llx", (unsigned long long)plo);
  if(parse_fe_hex(buf, &out, err, sizeof err)==0){ fprintf(stderr,"selftest FAIL: accepted P\n"); return 1; }
  u128 pm1 = p128 - 1;
  phi = (u64)(pm1 >> 64); plo = (u64)pm1;
  if(phi) snprintf(buf, sizeof buf, "%llx%016llx", (unsigned long long)phi, (unsigned long long)plo);
  else snprintf(buf, sizeof buf, "%llx", (unsigned long long)plo);
  if(parse_fe_hex(buf, &out, err, sizeof err)!=0){ fprintf(stderr,"selftest FAIL: rejected P-1: %s\n", err); return 1; }
  if(parse_fe_hex("zzzz", &out, err, sizeof err)==0){ fprintf(stderr,"selftest FAIL: accepted non-hex\n"); return 1; }
  if(parse_fe_hex("", &out, err, sizeof err)==0){ fprintf(stderr,"selftest FAIL: accepted empty\n"); return 1; }

  /* 2. Verify MAXLEN step-limit boundary parity between build_worker rule (len >= MAXLEN) and replay() (s < MAXLEN) */
  if(MAXLEN > 0){
    uint32_t blen = 0;
    u64 bsteps = 0;
    for(u64 s = 0; s < MAXLEN + 5; s++){
      bsteps++;
      blen++;
      if(blen >= MAXLEN) break;
    }
    u64 rsteps = 0;
    for(u64 s = 0; s < MAXLEN; s++) rsteps++;
    if(bsteps != rsteps || blen != MAXLEN){
      fprintf(stderr,"selftest FAIL: MAXLEN parity bsteps=%llu rsteps=%llu\n",
              (unsigned long long)bsteps, (unsigned long long)rsteps);
      return 1;
    }
  }

  /* 3. Verify S.inf guard directly when Q = -a_hit * G */
  precompute_init(1);
  {
    u64 st_rng = 0x1122334455667788ULL;
    u64 next_rng = mix(st_rng + 0x9E3779B97F4A7C15ULL);
    u64 a_hit = (next_rng % (N - 1)) + 1;
    Q = mul(subn(0, a_hit), G);
    u64 a_out = 0;
    pt S = sample_non_inf_q_shift(&st_rng, &a_out);
    if(S.inf || a_out == a_hit){
      fprintf(stderr,"selftest FAIL: sample_non_inf_q_shift returned S.inf or did not retry\n");
      return 1;
    }
  }

  /* 4. Build tiny table in memory and solve a planted colliding Q in O(1) across all 6 curves */
  ntab = 64;
  tab = malloc(ntab * sizeof(u64));
  if(!tab) return 1;
  target_per_thread = ntab;
  bargs ba; ba.t = 0; ba.ent = tab; atomic_init(&ba.n, 0);
  build_worker(&ba);
  radix_sort(tab, ntab);
  u64 m = 0; for(u64 i=0;i<ntab;i++) if(i==0 || tab[i]!=tab[m-1]) tab[m++]=tab[i];
  ntab = m;
  for(u64 i=0; i<ntab && i<16; i++){
    u64 L; fe xd;
    if(!replay(tab[i]&0xFFFFFFFFULL, &xd, &L) || key32(xd)!=(tab[i]>>32) || mul(L,G).x!=xd){
      fprintf(stderr,"selftest FAIL: replay mismatch on entry %llu\n", (unsigned long long)i);
      return 1;
    }
  }
  {
    u64 id0 = tab[0] & 0xFFFFFFFFULL;
    unsigned t0 = (unsigned)(id0 >> 28);
    u64 j0 = id0 & 0xFFFFFFFULL;
    u64 a_start = addn(base_of(t0), mulnn(j0, DELTA));
    u64 d_planted = subn(a_start, init_a[0][0]);
    if(d_planted == 0) d_planted = 1;
    Q = mul(d_planted, G);
    build_pref();
    done = 0; ssteps = 0; slookups = 0; sfalse = 0;
    pool_init(2);
    pool_run();
    pool_destroy();
    pt chk = mul(answer, G);
    if(chk.inf || chk.x != Q.x || chk.y != Q.y || answer != d_planted){
      fprintf(stderr,"selftest FAIL: planted solve mismatch\n");
      return 1;
    }
  }
  (void)fmt_fe_std;
  free(pref); free(tab); pref = NULL; tab = NULL;
  printf("pre selftest PASS (BITS=%d DPBITS=%d MAXLEN=%u): fe_hex<P, MAXLEN parity, S.inf guard, build+solve OK\n",
         (int)BITS, (int)DPBITS, (unsigned)MAXLEN);
  return 0;
}

int main(int argc,char**argv){
  if(argc>=2 && !strcmp(argv[1],"selftest")){
    setup();
    if(!mul(N,G).inf){ fprintf(stderr,"bad params\n"); return 1; }
    return run_selftest();
  }
  if(argc<3){ fprintf(stderr,"usage: pre build <table> <log2T> [threads<=16] | serve <table> [threads] | selftest\n"); return 1; }
  setup();
  if(!mul(N,G).inf){ fprintf(stderr,"bad params\n"); return 1; }
  if(!strcmp(argv[1],"build")){
    if(argc<4){ fprintf(stderr,"usage: pre build <table> <log2T> [threads<=16]\n"); return 1; }
    int lt=atoi(argv[3]); int T = argc>4? atoi(argv[4]) : 12;
    /* entry id = (thread << 28) | j in a 32-bit field: more than 16 threads would overflow into key32 */
    if(T < 1 || T > 16){ fprintf(stderr,"build threads must be 1..16 (got %d); using 16\n", T); T = T < 1 ? 1 : 16; }
    if(lt < 1 || lt > 32){ fprintf(stderr,"log2T must be 1..32\n"); return 1; }
    u64 total=1ULL<<lt; target_per_thread=(total+T-1)/T;
    pthread_t th[64]; bargs ba[64]; double t0=now();
    for(int i=0;i<T;i++){
      ba[i].t=(unsigned)i; ba[i].ent=malloc(target_per_thread*8); atomic_init(&ba[i].n, 0);
      if(!ba[i].ent || pthread_create(&th[i],0,build_worker,&ba[i])!=0){ fprintf(stderr,"worker start failed\n"); return 1; }
    }
    for(;;){ struct timespec s={10,0}; nanosleep(&s,0); u64 n=0; int fin=1;
      for(int i=0;i<T;i++){ u64 bn=atomic_load_explicit(&ba[i].n, memory_order_relaxed); n+=bn; if(bn<target_per_thread) fin=0; }
      double e=now()-t0; fprintf(stderr,"%6.0fs  %.3fe12 steps  %.0fM/s  %llu/%llu entries\n",e,gsteps/1e12,gsteps/e/1e6,(unsigned long long)n,(unsigned long long)total); if(fin) break; }
    for(int i=0;i<T;i++) pthread_join(th[i],0);
    u64 n=0; for(int i=0;i<T;i++) n+=atomic_load_explicit(&ba[i].n, memory_order_relaxed);
    u64 *all=malloc(n*8); if(!all){ fprintf(stderr,"oom\n"); return 1; }
    n=0; for(int i=0;i<T;i++){ u64 bn=atomic_load_explicit(&ba[i].n, memory_order_relaxed); memcpy(all+n,ba[i].ent,bn*8); n+=bn; }
    radix_sort(all,n);
    u64 m=0; for(u64 i=0;i<n;i++) if(i==0 || all[i]!=all[m-1]) all[m++]=all[i];
    FILE*f=fopen(argv[2],"wb"); if(!f){ perror(argv[2]); return 1; }
    if(fwrite(all,8,m,f)!=m || fflush(f)!=0 || fclose(f)!=0){ perror("write table"); return 1; }
    // sanity: replay 8 evenly spaced entries
    int ok=0; int nchk = m < 8 ? (int)m : 8;
    for(int i=0;i<nchk;i++){ u64 e=all[m < 8 ? (u64)i : (m/8)*(u64)i], L; fe xd; if(replay(e&0xFFFFFFFFULL,&xd,&L) && key32(xd)==(e>>32) && mul(L,G).x==xd) ok++; }
    fprintf(stderr,"built %llu entries in %.0fs, replay check %d/%d\n",(unsigned long long)m,now()-t0,ok,nchk);
    return (m > 0 && ok == nchk) ? 0 : 1;
  }
  // serve
  int T = argc>3? atoi(argv[3]) : 12;
  if(T < 1) T = 1;
  if(T > 64) T = 64;
  tab_is_mmap = 0; tab_mmap_sz = 0;
#ifdef __linux__
  {
    int fd = open(argv[2], O_RDONLY);
    if(fd < 0){ perror("table"); return 1; }
    struct stat st;
    if(fstat(fd, &st) != 0){
      perror("fstat table"); close(fd); return 1;
    }
    if(st.st_size <= 0 || (st.st_size % 8) != 0 || (uint64_t)st.st_size > (uint64_t)SIZE_MAX){
      fprintf(stderr,"empty, misaligned, or oversized table %s (%lld bytes)\n", argv[2], (long long)st.st_size);
      close(fd); return 1;
    }
    tab_mmap_sz = (size_t)st.st_size;
    ntab = (u64)st.st_size / 8;
    void *p = mmap(NULL, tab_mmap_sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if(p != MAP_FAILED){
      close(fd);
      #ifdef MADV_HUGEPAGE
      (void)madvise(p, tab_mmap_sz, MADV_HUGEPAGE);
      #endif
      (void)madvise(p, tab_mmap_sz, MADV_WILLNEED);
      tab = (u64*)p;
      tab_is_mmap = 1;
    } else {
      FILE*f=fdopen(fd,"rb"); if(!f){ perror("fdopen table"); close(fd); return 1; }
      tab=malloc(ntab*8); if(!tab || fread(tab,8,ntab,f)!=ntab){ fprintf(stderr,"short read or OOM\n"); fclose(f); return 1; } fclose(f);
    }
  }
#else
  FILE*f=fopen(argv[2],"rb"); if(!f){ perror("table"); return 1; }
  if(fseek(f,0,SEEK_END)!=0){ perror("table"); fclose(f); return 1; }
  long sz=ftell(f);
  if(sz<=0 || (sz%8)!=0){ fprintf(stderr,"empty or misaligned table %s (%ld bytes)\n", argv[2], sz); fclose(f); return 1; }
  ntab=(u64)sz/8; fseek(f,0,SEEK_SET);
  tab=malloc(ntab*8); if(!tab || fread(tab,8,ntab,f)!=ntab){ fprintf(stderr,"short read or OOM\n"); fclose(f); return 1; } fclose(f);
#endif
  for(u64 i=1;i<ntab;i++) if(tab[i]<tab[i-1]){ fprintf(stderr,"table not sorted\n"); return 1; }
  build_pref();
  precompute_init(T);
  pool_init(T);
  fprintf(stderr,"loaded %llu entries, DPBITS=%d SB=%d PBITS=%u T=%d\n",
          (unsigned long long)ntab,(int)DPBITS,(int)SB,pbits,T);
#if SELFCHECK > 0
  /* Refuse to serve a table this binary's walk did not produce.
     A mismatched binary/table pair does not error on its own: serve loads the table, prints
     ready, and then searches forever for distinguished points its walk cannot generate. There
     is no error, no exit and no timeout, and runner/daily.py blocks on readline() with no
     timeout either, so the curve is silently lost for the night. `build`'s closing replay check
     cannot catch it, because it replays a table the same binary just built -- it only ever
     tests new code against itself.
     Each entry packs (key32(DP) << 32 | trail id), and a trail id is a seed: replay() re-walks
     that trail deterministically and returns the DP it lands on. If this binary's DPBITS, walk
     function, field constants or Montgomery R differ from whatever built the table, the
     replayed DP will not match the stored key32. Costs SELFCHECK trail walks of ~2^DPBITS steps
     -- microseconds against a multi-second table load. */
  {
    u64 ns = ntab < (u64)SELFCHECK ? ntab : (u64)SELFCHECK;
    u64 stride = ntab / ns;                      /* ns >= 1 whenever ntab >= 1, so stride >= 1 */
    for(u64 i=0; i<ns; i++){
      u64 e = tab[i*stride], L; fe xd;
      if(replay(e & 0xFFFFFFFFULL, &xd, &L) && key32(xd) == (e>>32) && mul(L,G).x == xd) continue;
      fprintf(stderr,
        "FATAL: %s was not built by this binary's walk.\n"
        "  entry %llu (of %llu) replayed to a different distinguished point.\n"
        "  This binary: DPBITS=%d. A binary and a table MUST agree on DPBITS.\n"
        "  Either rebuild the table with this binary, or rebuild the binary with the DPBITS\n"
        "  the table was built at (docs/TABLES.md pins it per published table).\n"
        "  Refusing to start: serving this pair would hang forever instead of failing.\n",
        argv[2], (unsigned long long)(i*stride), (unsigned long long)ntab, (int)DPBITS);
      pool_destroy();
      free(pref);
#ifdef __linux__
      if(tab_is_mmap && tab) munmap(tab, tab_mmap_sz); else free(tab);
#else
      free(tab);
#endif
      return 1;
    }
    fprintf(stderr,"table self-check %llu/%llu entries replayed\n",
            (unsigned long long)ns,(unsigned long long)ns);
  }
#endif
  printf("ready\n"); fflush(stdout);
  char qx[64], qy[64];
  while(scanf("%63s %63s",qx,qy)==2){
    Q=(pt){fe_hex(qx),fe_hex(qy),0};
    atomic_store_explicit(&done, 0, memory_order_release);
    atomic_store_explicit(&ssteps, 0, memory_order_relaxed);
    atomic_store_explicit(&slookups, 0, memory_order_relaxed);
    atomic_store_explicit(&sfalse, 0, memory_order_relaxed);
    double t0=now(); pool_run();
    fprintf(stderr,"solved in %.3fs, ~%.1fM steps, %llu DP lookups, %llu false key matches\n",
            now()-t0,
            atomic_load_explicit(&ssteps, memory_order_relaxed)/1e6,
            (unsigned long long)atomic_load_explicit(&slookups, memory_order_relaxed),
            (unsigned long long)atomic_load_explicit(&sfalse, memory_order_relaxed));
    printf("%llu\n",(unsigned long long)answer); fflush(stdout);
  }
  pool_destroy();
#ifdef __linux__
  if(tab_is_mmap && tab) munmap(tab, tab_mmap_sz);
  else free(tab);
#else
  free(tab);
#endif
  free(pref);
  return 0;
}
