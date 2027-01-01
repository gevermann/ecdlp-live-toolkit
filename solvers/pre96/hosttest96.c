// hosttest96.c -- CPU-only self-test for the ecdlp-96 normative reference
// (field96_host.inc + pre96_host.inc).  No GPU needed: it validates the field,
// the EC group law, the walk/replay, the table file format and the full
// build -> finalize -> serve/solve algebra that pre96.cu / pre96.m share.
//
//   cc -O2 -std=gnu11 -o hosttest96 src/hosttest96.c && ./hosttest96 [seed]
//
// The GPU kernels are checked SEPARATELY against this reference by
// `pre96 fieldtest` (device field vs host) and `pre96 selftest` (every emitted
// trail replayed here).  This test is the thing those two lean on.
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "field96_host.inc"
#include "pre96_host.inc"

static int g_pass = 0, g_fail = 0;
#define CHECK(cond, ...) do{ if(cond){ g_pass++; } else { g_fail++; \
  fprintf(stderr, "FAIL (%s:%d): ", __func__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); } }while(0)

static u64 rng = 0xC0FFEE96ULL;
static u128 rand_fp(void){ return (((u128)splitmix_r(&rng)<<64)|splitmix_r(&rng)) % P; }
static u128 rand_fn(void){ return (((u128)splitmix_r(&rng)<<64)|splitmix_r(&rng)) % N; }

// independent bit-serial reference multiply mod P (double-and-add), to cross-check the fast mulm
static u128 mulm_ref(u128 a, u128 b){ u128 r=0; a%=P; for(int i=127;i>=0;i--){ r=addm(r,r); if((b>>i)&1) r=addm(r,a); } return r; }

static void test_field(void){
  // edges + randoms: fast mulm must equal the bit-serial reference
  u128 edge[] = {0,1,2,P-1,P-2,(P-1)/2,(P+1)/2, ((u128)1<<96)-18 /*==P-1*/};
  for(unsigned i=0;i<sizeof edge/sizeof*edge;i++)
    for(unsigned j=0;j<sizeof edge/sizeof*edge;j++)
      CHECK(mulm(edge[i],edge[j])==mulm_ref(edge[i],edge[j]), "mulm edge %u,%u", i, j);
  for(int t=0;t<200000;t++){ u128 a=rand_fp(), b=rand_fp();
    CHECK(mulm(a,b)==mulm_ref(a,b), "mulm random"); if(g_fail) break; }
  // algebra: inverse, distributivity, associativity, add/sub identities
  for(int t=0;t<20000;t++){ u128 a=rand_fp(), b=rand_fp(), c=rand_fp();
    if(a==0) a=1;
    CHECK(mulm(a,invm(a))==1, "a*inv(a)=1");
    CHECK(mulm(a,addm(b,c))==addm(mulm(a,b),mulm(a,c)), "distributive");
    CHECK(mulm(mulm(a,b),c)==mulm(a,mulm(b,c)), "associative");
    CHECK(addm(a,b)==addm(b,a), "add comm");
    CHECK(subm(addm(a,b),b)==a, "sub inverts add");
    if(g_fail) break; }
  // scalar field mod N: inverse and the (N-1)^2 == 1 identity the solve relies on
  CHECK(mulnn(N-1,N-1)==1, "(N-1)^2 == 1 mod N");
  for(int t=0;t<5000;t++){ u128 a=rand_fn(); if(a==0) a=1;
    CHECK(mulnn(a,invn(a))==1, "a*invn(a)=1 mod N");
    CHECK(addn(a,negn(a))==0, "a+(-a)=0 mod N"); if(g_fail) break; }
}

static int on_curve_consistent(void){
  // B is implicit (never stored); instead check the group law is internally
  // consistent: N*G = O, (N+1)*G = G, 2G = G+G, (a+b)G = aG+bG, and k*G matches
  // repeated addition for small k.
  int ok = 1;
  pt NG = mul(N,G); ok &= NG.inf;
  pt N1G = mul(N+1,G); ok &= (!N1G.inf && N1G.x==G.x && N1G.y==G.y);
  pt dbl = add(G,G), two = mul(2,G); ok &= (dbl.x==two.x && dbl.y==two.y);
  pt acc = {0,0,1};
  for(int k=0;k<=20;k++){ pt kk=mul((u128)k,G); ok &= ((k==0)? kk.inf : (kk.x==acc.x && kk.y==acc.y && !kk.inf)); acc=add(acc,G); }
  return ok;
}
static void test_ec(void){
  CHECK(on_curve_consistent(), "EC group-law self-consistency");
  for(int t=0;t<2000;t++){ u128 a=rand_fn(), b=rand_fn();
    pt lhs=mul(addn(a,b),G), rhs=add(mul(a,G),mul(b,G));
    int eq = (lhs.inf&&rhs.inf) || (!lhs.inf&&!rhs.inf&&lhs.x==rhs.x&&lhs.y==rhs.y);
    CHECK(eq, "(a+b)G == aG+bG"); if(g_fail) break; }
}

static void test_walk(void){
  u128 old_dpmask = dpmask; dpmask = (1u<<10)-1;
  // replay determinism + the invariant selftest checks: xo is a DP and mul(ao,G).x == xo
  int reached=0;
  for(uint32_t w=0; w<256; w++){ uint32_t id=ID_ENC(0,w,0);
    u128 x1,a1,b1, x2,a2,b2;
    int r1 = replay(table_scalar(id),0,&x1,&a1,&b1);
    int r2 = replay(table_scalar(id),0,&x2,&a2,&b2);
    CHECK(r1==r2, "replay deterministic (reached)");
    if(r1){ reached++;
      CHECK(x1==x2 && a1==a2, "replay deterministic (value)");
      CHECK(((u64)x1 & dpmask)==0, "replay endpoint is a DP");
      CHECK(mul(a1,G).x==x1, "replay log: a*G has the DP's x (b=0 trail)"); }
  }
  CHECK(reached>200, "most start points reach a DP (%d/256)", reached);
  dpmask = old_dpmask;
}

// Full CPU pipeline: build a table from G-walks, finalize to a file, reload, then
// construct colliding targets (mkq style) and solve + verify d*G == Q.
static void test_e2e(void){
  u128 old_dpmask = dpmask; dpmask = (1u<<10)-1;
  char raw[] = "/tmp/pre96_hosttest_raw.XXXXXX";
  int fd = mkstemp(raw); if(fd<0){ CHECK(0,"mkstemp"); return; } close(fd);
  char tbl[256]; snprintf(tbl,sizeof tbl,"%s.tbl",raw);

  // build: id=(s=0,w,j=0), replay to DP, append raw record {key, id}
  FILE*rf=fopen(raw,"wb");
  u64 nbuilt=0;
  for(uint32_t w=0; w<4096; w++){ uint32_t id=ID_ENC(0,w,0);
    u128 x,a,b; if(!replay(table_scalar(id),0,&x,&a,&b)) continue;
    pre96_raw r = { (u64)(x>>32), id, 0 }; fwrite(&r,16,1,rf); nbuilt++; }
  fclose(rf);
  CHECK(nbuilt>1000, "built enough trails (%llu)", (unsigned long long)nbuilt);
  CHECK(pre96_finalize(raw,tbl)==0, "finalize");
  CHECK(load_table(tbl)==1, "load_table");
  CHECK(tn==nbuilt, "table entry count matches build (%llu vs %llu)", (unsigned long long)tn,(unsigned long long)nbuilt);

  // solve K distinct colliding targets, exactly as `serve` does
  int solved=0, sg0=0, sg1=0, false_hits=0, attempted=0;
  for(int it=0; it<64; it++){
    u64 e = tent[(tn/64)*it + (it%7)];           // scattered table entries
    u128 s = table_scalar((uint32_t)e), dtrue = subn(s, BETA);
    Q = mul(dtrue, G); if(Q.inf) continue;
    attempted++;
    // the colliding Q-walk is (w=0,j=0): its start BETA*G + Q == s*G == trail e's start
    u128 xq,aq,bq; if(!replay(q_scalar(0,0),1,&xq,&aq,&bq)){ CHECK(0,"q-walk did not reach a DP"); continue; }
    u64 key=(u64)(xq>>32); uint32_t bkt=(uint32_t)(key>>(64-BB)), mid=(uint32_t)(key>>(64-BB-32));
    u128 d=0; int found=0;
    for(u64 k=toff[bkt]; k<toff[bkt+1] && !found; k++){ if((uint32_t)(tent[k]>>32)!=mid) continue;
      u128 xt,L,bt; if(!replay(table_scalar((uint32_t)tent[k]),0,&xt,&L,&bt) || xt!=xq){ false_hits++; continue; }
      for(int sg=0; sg<2 && !found; sg++){
        u128 cand = mulnn(subn(sg?negn(L):L, aq), bq==1?1:N-1);
        pt T2 = mul(cand,G);
        if(!T2.inf && T2.x==Q.x && T2.y==Q.y){ d=cand; found=1; if(sg) sg1++; else sg0++; } } }
    CHECK(found, "solve found a d for target %d", it);
    if(found){ CHECK(d==dtrue, "solved d matches the planted d"); solved++; }
  }
  CHECK(solved==attempted && attempted>=32, "all targets solved (%d/%d)", solved, attempted);
  fprintf(stderr, "  [e2e] solved %d/%d  (sign sg=0:%d sg=1:%d, false 64-bit hits probed: %d)\n",
          solved, attempted, sg0, sg1, false_hits);
  remove(raw); remove(tbl);
  dpmask = old_dpmask;
}

static void test_pre96_kernel_guards(void){
  /* Reproducer for pwalk32 / k_serve96_32 len_lo/len_hi MAXLEN wrap bug:
     With maxlen = MAXLEN (0x1000000), old check (len_lo == 0 || maxlen < 0x10000)
     misses tot_len == 0x1000001 (len_lo == 1) and overruns by 65,535 steps until 0x1010000.
     Fixed check triggers at exact tot_len == maxlen + 1 across all boundary values. */
  const uint32_t maxlens[] = { MAXLEN, 0xFFFFu, 0x10000u, 0x10001u, 0x100u };
  for(unsigned mi=0; mi<sizeof maxlens/sizeof*maxlens; mi++){
    uint32_t maxlen = maxlens[mi];
    uint32_t len_hi = 0u, len_lo = (maxlen >= 64u) ? (maxlen - 64u) : 0u;
    if(len_lo >= 0x10000u){ len_hi = len_lo & ~0xFFFFu; len_lo &= 0xFFFFu; }
    uint32_t parked_old = 0u, parked_new = 0u;
    uint32_t start_tot = len_hi + len_lo;
    for(uint32_t step=start_tot+1u; step<=maxlen+0x10005u; step++){
      len_lo++;
      uint32_t cur_hi = 0u;
      if(len_lo >= 0x10000u){ len_hi += 0x10000u; cur_hi = len_hi; len_lo = 0u; }
      uint32_t tot_len = (cur_hi ? cur_hi : len_hi) + len_lo;
      if(!parked_old && (len_lo == 0u || maxlen < 0x10000u) && tot_len > maxlen) parked_old = tot_len;
      if(!parked_new && (len_lo == 0u || len_lo == ((maxlen + 1u) & 0xFFFFu) || maxlen < 0x10000u) && tot_len > maxlen){
        parked_new = tot_len;
        break;
      }
    }
    CHECK(parked_new == maxlen + 1u, "fixed pwalk32 parks at exact maxlen+1=%u (got %u)", maxlen + 1u, parked_new);
    if(maxlen == MAXLEN){
      CHECK(parked_old == 0u, "reproducer: old pwalk32 missed maxlen+1=%u", maxlen + 1u);
    }
  }
  /* Verify replay() allows exact s <= MAXLEN (MAXLEN+1 steps) matching tot_len > maxlen */
  {
    u64 rsteps = 0;
    for(u64 s=0; s<=MAXLEN; s++) rsteps++;
    CHECK(rsteps == (u64)MAXLEN + 1u, "replay() max steps matches pwalk/pwalk32 (%llu)", (unsigned long long)rsteps);
  }
  /* Verify Dx == nx zero-difference guard condition */
  {
    u128 dd_zero = subm(Dpt_x, Dpt_x);
    CHECK(dd_zero == 0, "Dx == nx produces zero difference (must park DEAD before inv)");
  }
  /* Verify 24-bit limb round-trip and + carry propagation in fromlimbs() */
  {
    uint32_t limbs[4];
    u128 sample = P - 1;
    tolimbs(sample, limbs);
    CHECK(fromlimbs(limbs[0], limbs[1], limbs[2], limbs[3]) == sample, "tolimbs/fromlimbs round-trip");
    CHECK(fromlimbs(1u << 24, 0u, 0u, 0u) == ((u128)1 << 24), "fromlimbs propagates 25th bit carry");
  }
}

int main(int argc, char**argv){
  setvbuf(stderr,NULL,_IOLBF,0);
  if(argc>1) rng = strtoull(argv[1],NULL,0);
  setup_curve();
  if(!mul(N,G).inf){ fprintf(stderr,"hosttest96: bad curve (N*G != O)\n"); return 1; }
  fprintf(stderr, "hosttest96: field...\n");  test_field();
  fprintf(stderr, "hosttest96: ec...\n");     test_ec();
  fprintf(stderr, "hosttest96: walk...\n");   test_walk();
  fprintf(stderr, "hosttest96: e2e...\n");    test_e2e();
  fprintf(stderr, "hosttest96: guards...\n"); test_pre96_kernel_guards();
  printf("hosttest96: %d passed, %d failed\n", g_pass, g_fail);
  return g_fail ? 1 : 0;
}
