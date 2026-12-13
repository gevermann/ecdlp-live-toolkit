// Bernstein-Lange precomputed rho for the small ecdlp.live curves. Pick the curve at compile time:
//   -DBITS=36 | -DBITS=52 | -DBITS=64 (default)   ecdlp-36 / ecdlp-52 / ecdlp-64
//   -DSS=36   | -DSS=52   | -DSS=68               ss-36 / ss-52 / ss-68
//   ss-68's field is wider than 64 bits, so -DSS=68 pulls in field68.inc (Montgomery, R = 2^128).
//   pre build <table> <log2 T> [threads<=16]  precompute ~T distinguished points from walks with known logs
//   pre serve <table> [threads]               load table, self-check it against this binary's walk,
//                                             print "ready", then read "Qx Qy" lines (hex), print d (decimal)
// Walk: r-adding with M_k = c_k G (independent of Q), DP when low DPBITS bits of x are zero.
// Table entry: (key32 << 32) | (thread << 28 | j), key32 = (x >> DPBITS) & 0xffffffff; start scalar of trail (t,j) = base_t + j*delta.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdatomic.h>
#include <time.h>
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
static fe Mx[R], My[R];
static u64 Mc[R], DELTA;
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
  for(int k=0;k<R;k++){ Mc[k]=mix(0x5EED640000ULL+k+(BITS==64? 0 : ((u64)BITS<<32)) + SSOFF)%N; pt M=mul(Mc[k],G); Mx[k]=M.x; My[k]=M.y; }
  DELTA = mix(0xDE17A64ULL) % N;
}
// single step with log tracking (reference; used to replay trails)
static int step1(fe*x,fe*y,u64*a){ unsigned k=hidx(*x); if(Mx[k]==*x) return 0; pt W=add((pt){*x,*y,0},(pt){Mx[k],My[k],0}); if(W.inf) return 0; *x=W.x; *y=W.y; *a=addn(*a,Mc[k]); return 1; }
static atomic_int done;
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
    fe acc=FE_ONE;
    for(int i=0;i<BB;i++){ pre[i]=acc; fe dd=subm(Mx[hidx(x[i])],x[i]); if(!dd) dd=FE_ONE; acc=mulm(acc,dd); }
    fe inv=invm(acc);
    for(int i=BB-1;i>=0;i--){
      unsigned k=hidx(x[i]); fe dd=subm(Mx[k],x[i]); int restart=0;
      if(!dd){ restart=1; }
      else {
        fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
        fe l=mulm(subm(My[k],y[i]),di); fe x3=subm(subm(mulm(l,l),x[i]),Mx[k]);
        y[i]=subm(mulm(l,subm(x[i],x3)),y[i]); x[i]=x3; len[i]++;
        if((x3 & ((1u<<DPBITS)-1))==0){ if(bn < target_per_thread){ ba->ent[bn++] = (key32(x3)<<32) | id[i]; atomic_store_explicit(&ba->n, bn, memory_order_relaxed); } restart=1; }
        else if(len[i] > MAXLEN) restart=1;
      }
      if(restart){ if(j >= (1u<<28)){ fprintf(stderr,"index overflow\n"); exit(1);} x[i]=cur.x; y[i]=cur.y; id[i]=((u64)t<<28)|j; j++; len[i]=0; cur=add(cur,D); }
    }
    local+=BB; if(local>=(1u<<22)){ atomic_fetch_add(&gsteps,local); local=0; }
  }
  return 0;
}
static void radix_sort(u64 *a, u64 n){ u64 *b=malloc(n*8); for(int sh=0; sh<64; sh+=16){ u64 *cnt=calloc(65537,8);
  for(u64 i=0;i<n;i++) cnt[((a[i]>>sh)&0xFFFF)+1]++; for(int i=0;i<65536;i++) cnt[i+1]+=cnt[i];
  for(u64 i=0;i<n;i++) b[cnt[(a[i]>>sh)&0xFFFF]++]=a[i]; u64*tmp=a; a=b; b=tmp; free(cnt);} free(b); }

// ---------------- serve ----------------
static u64 *tab; static u64 ntab; static pt Q; static u64 answer; static atomic_ullong ssteps, slookups, sfalse;
static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER;
#define PBITS 20
#define PSHIFT (32 - PBITS)
static uint32_t *pref;
static void build_pref(void){
  pref = malloc(((1u<<PBITS)+1) * sizeof(uint32_t));
  u64 i = 0;
  for(u64 b=0; b<(1ULL<<PBITS); b++){
    while(i<ntab && (tab[i]>>(32+PSHIFT)) < b) i++;
    pref[b] = (uint32_t)i;
  }
  pref[1u<<PBITS] = (uint32_t)ntab;
}
static void check_hit(fe xdp, u64 a){   // Q-walk point Q + aG reached DP xdp
  u64 k=key32(xdp);
  u64 lo = pref ? pref[k>>PSHIFT] : 0, hi = pref ? pref[(k>>PSHIFT)+1] : ntab;
  while(lo<hi){ u64 m=(lo+hi)/2; if((tab[m]>>32) < k) lo=m+1; else hi=m; }
  atomic_fetch_add(&slookups,1);
  for(u64 i=lo; i<ntab && (tab[i]>>32)==k && !done; i++){
    fe x2; u64 L; if(!replay(tab[i]&0xFFFFFFFFULL, &x2, &L) || x2!=xdp){ atomic_fetch_add(&sfalse,1); continue; }
    for(int s=0;s<2;s++){ u64 d = s? subn(subn(0,L),a) : subn(L,a);   // Q + aG = ±LG
      pt T=mul(d,G); if(!T.inf && T.x==Q.x && T.y==Q.y){ pthread_mutex_lock(&mu); if(!done){ answer=d; done=1; } pthread_mutex_unlock(&mu); return; } }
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
static void *solve_worker(void *vp){
  int tid = (int)(intptr_t)vp;
  u64 rng = mix(0xA5A5A5A55A5A5A5AULL ^ ((u64)tid * 0x9E3779B97F4A7C15ULL) ^ (u64)time(NULL));
  fe x[SB],y[SB],pre[SB];
  u64 a[SB];
  // Batched Q + P_init[tid][i]: 1 single invm() instead of SB calls to mul(a,G)!
  {
    fe acc=FE_ONE;
    for(int i=0;i<SB;i++){
      a[i]=init_a[tid][i];
      pre[i]=acc;
      fe dd=subm(init_x[tid][i], Q.x);
      if(!dd) dd=FE_ONE;
      acc=mulm(acc,dd);
    }
    fe inv=invm(acc);
    for(int i=SB-1;i>=0;i--){
      fe dd=subm(init_x[tid][i], Q.x);
      if(!dd){
        rng = mix(rng + 0x9E3779B97F4A7C15ULL);
        a[i] = (rng % (N - 1)) + 1;
        pt S=add(Q,mul(a[i],G)); x[i]=S.x; y[i]=S.y;
      } else {
        fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
        fe l=mulm(subm(init_y[tid][i], Q.y), di);
        fe x3=subm(subm(mulm(l,l), Q.x), init_x[tid][i]);
        y[i]=subm(mulm(l, subm(Q.x, x3)), Q.y);
        x[i]=x3;
      }
    }
  }
  u64 local=0;
  while(!done){
    fe acc=FE_ONE;
    for(int i=0;i<SB;i++){ pre[i]=acc; fe dd=subm(Mx[hidx(x[i])],x[i]); if(!dd) dd=FE_ONE; acc=mulm(acc,dd); }
    fe inv=invm(acc);
    for(int i=SB-1;i>=0;i--){
      unsigned k=hidx(x[i]); fe dd=subm(Mx[k],x[i]);
      if(!dd){ rng = mix(rng + 0x9E3779B97F4A7C15ULL); a[i] = (rng % (N - 1)) + 1; pt S=add(Q,mul(a[i],G)); x[i]=S.x; y[i]=S.y; continue; }
      fe di=mulm(inv,pre[i]); inv=mulm(inv,dd);
      fe l=mulm(subm(My[k],y[i]),di); fe x3=subm(subm(mulm(l,l),x[i]),Mx[k]);
      y[i]=subm(mulm(l,subm(x[i],x3)),y[i]); x[i]=x3; a[i]=addn(a[i],Mc[k]);
      if((x3 & ((1u<<DPBITS)-1))==0) check_hit(x3,a[i]);
    }
    local+=SB; if(local>=(1u<<16)){ atomic_fetch_add(&ssteps,local); local=0; }
  }
  return 0;
}
/* parse a hex coordinate into a field element (and into Montgomery form where the field uses it) */
static fe fe_hex(const char*t){
  /* Validate before accumulating. Two ways this used to go wrong, both silent:
     r*16 wraps past 2*sizeof(fe) digits, and a non-hex byte mapped to a garbage
     nibble -- so "0x..." (which the strtoull this replaced accepted) parsed as
     a different Q and `serve` then searched forever for a DP that cannot exist.
     A wrong Q is unrecoverable and looks exactly like a slow solve, so both are
     fatal here. The length bound doubles as to_mont's precondition under FE128
     (input < R = 2^128). daily.py never sends either form; this is for the human
     at a terminal, which is precisely who cannot debug an unexplained hang. */
  const char*orig=t;
  if(t[0]=='0' && (t[1]=='x' || t[1]=='X')) t += 2;   /* strtoull(.,0,16) took this; keep it */
  size_t nd=strlen(t);
  if(nd == 0 || nd > 2*sizeof(fe)){
    fprintf(stderr,"fe_hex: \"%s\" has %zu hex digits; need 1..%zu for a %zu-byte field element\n",
            orig,nd,2*sizeof(fe),sizeof(fe));
    exit(1);
  }
  fe r=0;
  for(const char*c=t; *c; c++){
    int d=*c, v;
    if(d>='0' && d<='9')            v = d-'0';
    else if((d|32)>='a' && (d|32)<='f') v = (d|32)-'a'+10;
    else { fprintf(stderr,"fe_hex: \"%s\" has non-hex byte '%c' at offset %ld\n",
                   orig,d,(long)(c-orig)); exit(1); }
    r = r*16 + (fe)v;
  }
#ifdef FE128
  return to_mont(r);
#else
  return r;
#endif
}
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }

int main(int argc,char**argv){
  if(argc<3){ fprintf(stderr,"usage: pre build <table> <log2T> [threads<=16] | serve <table> [threads]\n"); return 1; }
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
    int ok=0; for(int i=0;i<8;i++){ u64 e=all[(m/8)*i], L; fe xd; if(replay(e&0xFFFFFFFFULL,&xd,&L) && key32(xd)==(e>>32) && mul(L,G).x==xd) ok++; }
    fprintf(stderr,"built %llu entries in %.0fs, replay check %d/8\n",(unsigned long long)m,now()-t0,ok);
    return ok==8? 0 : 1;
  }
  // serve
  int T = argc>3? atoi(argv[3]) : 12;
  if(T < 1) T = 1;
  if(T > 64) T = 64;
  FILE*f=fopen(argv[2],"rb"); if(!f){ perror("table"); return 1; }
  if(fseek(f,0,SEEK_END)!=0){ perror("table"); fclose(f); return 1; }
  long sz=ftell(f);
  if(sz<=0 || (sz%8)!=0){ fprintf(stderr,"empty or misaligned table %s (%ld bytes)\n", argv[2], sz); fclose(f); return 1; }
  ntab=(u64)sz/8; fseek(f,0,SEEK_SET);
  tab=malloc(ntab*8); if(!tab || fread(tab,8,ntab,f)!=ntab){ fprintf(stderr,"short read or OOM\n"); fclose(f); return 1; } fclose(f);
  for(u64 i=1;i<ntab;i++) if(tab[i]<tab[i-1]){ fprintf(stderr,"table not sorted\n"); return 1; }
  build_pref();
  precompute_init(T);
  fprintf(stderr,"loaded %llu entries, DPBITS=%d SB=%d\n",
          (unsigned long long)ntab,(int)DPBITS,(int)SB);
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
      return 1;
    }
    fprintf(stderr,"table self-check %llu/%llu entries replayed\n",
            (unsigned long long)ns,(unsigned long long)ns);
  }
#endif
  printf("ready\n"); fflush(stdout);
  char qx[64], qy[64];
  while(scanf("%63s %63s",qx,qy)==2){
    Q=(pt){fe_hex(qx),fe_hex(qy),0}; done=0; ssteps=0; slookups=0; sfalse=0;
    double t0=now(); pthread_t th[64]; for(int i=0;i<T;i++) pthread_create(&th[i],0,solve_worker,(void*)(intptr_t)i); for(int i=0;i<T;i++) pthread_join(th[i],0);
    fprintf(stderr,"solved in %.3fs, ~%.1fM steps, %llu DP lookups, %llu false key matches\n",now()-t0,ssteps/1e6,(unsigned long long)slookups,(unsigned long long)sfalse);
    printf("%llu\n",(unsigned long long)answer); fflush(stdout);
  }
  return 0;
}
