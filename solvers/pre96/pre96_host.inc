// pre96_host.inc -- the NORMATIVE host reference for ecdlp-96 (Bernstein-Lange precomputed rho).
//
// This is the single source of truth for the walk function, the scalar / id
// encoding, the short-cycle rule and the table format.  pre96.cu (CUDA),
// pre96.m (Metal) and hosttest96.c (CPU self-test) all include it AFTER
// field96_host.inc, so the GPU kernels only have to reproduce the field and the
// (x,y) walk -- the (a,b) coefficients, the solve and the table are defined once
// here.  The GPU device field is checked against this reference by `fieldtest`
// and every emitted trail is replayed through replay() by `selftest`.
//
// Requires (from field96_host.inc): u64, u128, pt, P, A, N, HALFP, G, Q,
// add(), mul(), canon(), hidx(), Mx/My/Ma/Mb, R, sm_state, splitmix(),
// rndn_det(), hex(), phex().
#pragma once

static u64 splitmix_r(u64 *st){ u64 z=(*st+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }

#define DPB 20
#if defined(__cplusplus)
static_assert(DPB<=24, "DPB>24 breaks the low-24-bit DP-mask test ((x.a & dpmask)==0) in both GPU kernels");   // 
#else
_Static_assert(DPB<=24, "DPB>24 breaks the low-24-bit DP-mask test ((x.a & dpmask)==0) in both GPU kernels");
#endif
#define MAXLEN (16u<<DPB)
#define CYC_PERIOD 2048u   /* power of two; len%CYC_PERIOD==0: record tag(x). MUST match pre96_kernel.metal.inc, pre96.metal and the CUDA kernel */
#define CYC_LAG 12u        /* lcm(2,4,6,12); len%CYC_PERIOD==CYC_LAG and tag(x)==recorded: abandon trail (as MAXLEN) */
#define NARR 20            /* walker state columns: x[0..3] y[4..7] nx[8..11] ny[12..15] OFF[16] LEN[17] J[18] CYC[19] */
#define JBITS 8
#define WBITS 21
#define SBITS 3            /* JBITS+WBITS+SBITS must equal 32; w (walk index) fits NW up to 2^21 */
#define JMAX (1u<<JBITS)
#define SMAX (1u<<SBITS)
#define ID_ENC(s,w,j) ( ((uint32_t)(s)<<(WBITS+JBITS)) | ((uint32_t)(w)<<JBITS) | (uint32_t)(j) )
#define ID_S(id) ((id)>>(WBITS+JBITS))
#define ID_W(id) (((id)>>JBITS) & ((1u<<WBITS)-1))
#define ID_J(id) ((id) & ((1u<<JBITS)-1))

static u128 Dpt_x, Dpt_y, DELTA, GAMMA, BETA;
static inline u128 alpha_s(uint32_t s){ u64 st=0xA1FA80000ULL+s*7919ULL; u64 h=splitmix_r(&st), l=splitmix_r(&st); return (((u128)h<<64)|l)%N; }
static u64 dpmask = (1u<<DPB)-1;
#if defined(__GNUC__) || defined(__clang__)
__attribute__((unused))
#endif
static u64 cyc_total;      // cycle abandons reported by the GPU (stats only)
static inline uint32_t cyc_tag(u128 x){ return (uint32_t)x; }   // low 32 bits of x == GPU cyctag(): limb a | (limb b<<24)

static void setup_curve(void){
  A=hex("ffffffffffffffffffffffec"); N=hex("ffffffffffffc9e15e67db59"); HALFP=(P-1)/2;
  G=(pt){2,hex("6eaad194bd901851b2f6cfaa"),0};
  sm_state = 0x96BEEF96ULL;                       // fixed walk: M_k = c_k G, independent of any target (bit-identical across backends)
  for(int k=0;k<R;k++){ Ma[k]=rndn_det(); Mb[k]=0; pt M=mul(Ma[k],G); Mx[k]=M.x; My[k]=M.y; }
  DELTA=rndn_det(); GAMMA=rndn_det(); BETA=rndn_det();
  pt D=mul(DELTA,G); Dpt_x=D.x; Dpt_y=D.y;
}
// one step of the shared walk function; tracks P = aG + bQ.  Steps are multiples
// of G only (Mb[k]=0), so the step function depends only on the current point.
static inline int fstep(u128*x,u128*y,u128*a,u128*b){
  unsigned j=hidx(*x);
  for(int t=0;t<R;t++,j=(j+1)&(R-1)){
    if(Mx[j]==*x) return 0;
    pt W=add((pt){*x,*y,0},(pt){Mx[j],My[j],0});
    if(W.inf) return 0;
    u128 na=addn(*a,Ma[j]), nb=addn(*b,Mb[j]), ny=W.y; canon(&ny,&na,&nb);
    if(hidx(W.x)!=j){ *x=W.x; *y=ny; *a=na; *b=nb; return 1; }
  }
  return 0;
}
// replay a trail starting at aG + bQ to its first DP; returns 1 and the DP + its coefficients.
// Same len counter / phases / tag as the kernel (len = accepted steps = s+1; len 0 is the start point, phase 0).
// The host also keeps the full x of the recorded point and only gives up when it really recurs (cx==x): a pure
// 2^-32 tag collision (which the GPU abandons, no emit) must not make a trail of the table unreplayable.
static inline int replay(u128 a, u128 b, u128*xo, u128*ao, u128*bo){
  pt S = b? add(mul(a,G), Q) : mul(a,G); if(S.inf) return 0;
  u128 x=S.x, y=S.y; canon(&y,&a,&b);
  u128 cx=x; uint32_t cyc=cyc_tag(x);
  for(u64 s=0; s<=MAXLEN; s++){
    if(!fstep(&x,&y,&a,&b)) return 0;
    if(((u64)x & dpmask)==0){ *xo=x; *ao=a; *bo=b; return 1; }
    uint32_t ph=(uint32_t)(s+1)&(CYC_PERIOD-1u);
    if(ph==0u){ cyc=cyc_tag(x); cx=x; } else if(ph==CYC_LAG && cyc==cyc_tag(x) && cx==x) return 0;
  }
  return 0;
}
static inline u128 table_scalar(uint32_t id){ uint32_t s=ID_S(id), w=ID_W(id), j=ID_J(id);
  return addn(addn(alpha_s(s), mulnn(GAMMA,w)), mulnn(DELTA,j)); }
static inline u128 q_scalar(uint32_t w, uint32_t j){ return addn(addn(BETA, mulnn(GAMMA,w)), mulnn(DELTA,j)); }

static inline void tolimbs(u128 v, uint32_t*o){ o[0]=(uint32_t)(v&0xFFFFFF); o[1]=(uint32_t)((v>>24)&0xFFFFFF); o[2]=(uint32_t)((v>>48)&0xFFFFFF); o[3]=(uint32_t)((v>>72)&0xFFFFFF); }
// use + (not |): if a limb ever carries a 25th bit (a device-field carry bug),
// + propagates it into the next limb instead of silently OR-corrupting the value.
// On canonical < 2^24 limbs the two are identical.  
static inline u128 fromlimbs(uint32_t a, uint32_t b, uint32_t c, uint32_t d){ return (u128)a + ((u128)b<<24) + ((u128)c<<48) + ((u128)d<<72); }

// ---- table (bucketed by the top BB bits of the 64-bit key) ----
#define BB 24
// Walk/curve fingerprint stored in the header so a table can only be loaded by a
// build that produced bit-identical walk parameters: catches a wrong curve, a
// changed id-bit layout, an old pre80 table, or a cross-backend splitmix
// eval-order mismatch (M-table halves swapped) -- any of which would otherwise
// just fail every CPU replay as a silent "false hit" and waste the day.  
static u64 pre96_mix1(u64 h, u64 v){ h^=v; h*=0x100000001B3ULL; h^=h>>29; h*=0xBF58476D1CE4E5B9ULL; return h^(h>>31); }
static u64 pre96_wfp(void){
  u64 h=0xcbf29ce484222325ULL;
  const u128 cs[]={P,A,N,G.x,G.y,DELTA,GAMMA,BETA,Dpt_x,Mx[0],My[0],Ma[0],Mx[R-1],Ma[R-1]};
  for(unsigned i=0;i<sizeof cs/sizeof cs[0];i++){ h=pre96_mix1(h,(u64)cs[i]); h=pre96_mix1(h,(u64)(cs[i]>>64)); }
  h=pre96_mix1(h, ((u64)R<<32) | (((u64)SBITS<<16)|((u64)WBITS<<8)|(u64)JBITS));
  h=pre96_mix1(h, ((u64)BB<<8) | (u64)DPB);
  return h;
}
typedef struct { u64 magic, n, bbits, dpbits, wfp; } thdr;
#define PRE96_TABLE_MAGIC 0x5052453936320002ULL  /* "PRE962" + v2; distinct from the old pre80-derived magic, bumped for the wfp field */
static uint32_t *toff; static u64 *tent; static u64 tn;
static inline int load_table(const char*path){
  FILE*f=fopen(path,"rb"); if(!f) return 0; thdr h;
  if(fread(&h,sizeof h,1,f)!=1 || h.magic!=PRE96_TABLE_MAGIC || h.bbits!=BB || h.dpbits!=DPB
     || h.n>=(1ULL<<32) || h.wfp!=pre96_wfp()){ fclose(f); return 0; }   // reject >=2^32 and wrong walk params
  tn=h.n; toff=(uint32_t*)malloc(((size_t)1<<BB)*4+4); tent=(u64*)malloc(tn?tn*8:8);
  if(!toff||!tent){ fclose(f); return 0; }
  if(fread(toff,4,((size_t)1<<BB)+1,f)!=((size_t)1<<BB)+1 || fread(tent,8,tn,f)!=tn){ fclose(f); return 0; }
  fclose(f);
  if(toff[0]!=0 || (u64)toff[(size_t)1<<BB]!=tn) return 0;            // validate bucket-offset invariants
  for(size_t b=0;b<((size_t)1<<BB);b++) if(toff[b]>toff[b+1]) return 0;
  return 1;
}
// Sort a raw file of {u64 key; u32 id; u32 pad;} records into a bucketed table
// (CPU only; identical format to the one load_table() reads).  Returns 0 on success.
typedef struct { u64 key; uint32_t id, pad; } pre96_raw;
static inline int pre96_finalize(const char*rawpath, const char*tablepath){
  FILE*rf=fopen(rawpath,"rb"); if(!rf){ perror(rawpath); return 1; } fseek(rf,0,SEEK_END); long rawbytes=ftell(rf); fseek(rf,0,SEEK_SET);
  if(rawbytes<0){ perror("ftell"); fclose(rf); return 1; }
  if((u64)rawbytes%16u) fprintf(stderr,"pre96_finalize: WARNING raw file is %ld bytes, not a multiple of 16 -- a partial/misaligned record; ignoring the trailing %ld byte(s)\n",rawbytes,(long)((u64)rawbytes%16u));   // crash/ENOSPC misalignment
  u64 n=(u64)rawbytes/16;
  if(n>=(1ULL<<32)){ fprintf(stderr,"pre96_finalize: %llu entries >= 2^32 exceeds the u32 bucket-offset table format; split the build or widen the format\n",(unsigned long long)n); fclose(rf); return 1; }   // 
  uint32_t *cnt=(uint32_t*)calloc(((size_t)1<<BB)+1,4); pre96_raw *buf=(pre96_raw*)malloc(16u<<20); size_t m;
  u64 left=n;   // the raw file may still be growing: read exactly n records in both passes
  if(!cnt||!buf){ fprintf(stderr,"pre96_finalize: out of memory\n"); return 1; }
  while(left && (m=fread(buf,16,left<(1u<<20)?left:(1u<<20),rf))>0){ left-=m; for(size_t i=0;i<m;i++) cnt[(buf[i].key>>(64-BB))+1]++; }
  for(size_t b=0;b<((size_t)1<<BB);b++) cnt[b+1]+=cnt[b];
  u64 *ent=(u64*)malloc(n?n*8:8); uint32_t *pos=(uint32_t*)malloc(((size_t)1<<BB)*4);
  if(!ent||!pos){ fprintf(stderr,"pre96_finalize: out of memory\n"); return 1; }
  memcpy(pos,cnt,((size_t)1<<BB)*4);
  fseek(rf,0,SEEK_SET); left=n;
  while(left && (m=fread(buf,16,left<(1u<<20)?left:(1u<<20),rf))>0){ left-=m; for(size_t i=0;i<m;i++){ u64 k=buf[i].key; ent[pos[k>>(64-BB)]++] = ((u64)(uint32_t)(k>>(64-BB-32))<<32) | buf[i].id; } }
  fclose(rf);
  for(size_t b=0;b<((size_t)1<<BB);b++){ u64 lo=cnt[b], hi=cnt[b+1];   // insertion sort within bucket
    for(u64 i=lo+1;i<hi;i++){ u64 v=ent[i]; u64 kk=i; while(kk>lo && ent[kk-1]>v){ ent[kk]=ent[kk-1]; kk--; } ent[kk]=v; } }
  char tmp[4096]; snprintf(tmp,sizeof tmp,"%s.tmp",tablepath);
  FILE*tf=fopen(tmp,"wb"); if(!tf){ perror(tmp); return 1; } thdr h={PRE96_TABLE_MAGIC,n,BB,DPB,pre96_wfp()};
  if(fwrite(&h,sizeof h,1,tf)!=1 || fwrite(cnt,4,((size_t)1<<BB)+1,tf)!=((size_t)1<<BB)+1 || fwrite(ent,8,n,tf)!=(size_t)n){   // 
    fprintf(stderr,"pre96_finalize: short write (disk full?)\n"); fclose(tf); remove(tmp); return 1; }
  if(fclose(tf)!=0 || rename(tmp,tablepath)!=0){ perror("write table"); return 1; }
  free(cnt); free(buf); free(ent); free(pos);
  fprintf(stderr,"table: %llu entries\n",(unsigned long long)n); return 0;
}
