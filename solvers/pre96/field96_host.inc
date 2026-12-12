// 96-bit host field for ecdlp-96 (p = 2^96 - 17). Same interface as field80_host.inc so pre96.m mirrors pre80.m.
typedef uint64_t u64; typedef unsigned __int128 u128;
#define ONE ((u128)1)
#define M48 ((ONE<<48)-1)
#define M96 ((ONE<<96)-1)
static const u128 P = (ONE<<96) - 17;
static u128 A, N, HALFP;
static inline u128 mulm(u128 a, u128 b){        // validated against Python over 2^18 cases
  u64 aL=(u64)(a & M48), aH=(u64)(a>>48), bL=(u64)(b & M48), bH=(u64)(b>>48);
  u128 P0=(u128)aL*bL, P1=(u128)aL*bH+(u128)aH*bL, P2=(u128)aH*bH;
  u128 lo = P0 + ((P1 & M48) << 48);
  u128 hi = P2 + (P1 >> 48) + (lo >> 96);
  lo &= M96;
  u128 r = lo + hi*17;
  r = (r & M96) + (r>>96)*17;
  return r >= P ? r - P : r;
}
static inline u128 addm(u128 a, u128 b){ u128 s=a+b; return s>=P? s-P : s; }
static inline u128 subm(u128 a, u128 b){ return a>=b? a-b : a+P-b; }
static u128 invm(u128 a){ u128 e=P-2, r=1; while(e){ if(e&1) r=mulm(r,a); a=mulm(a,a); e>>=1;} return r; }
static inline u128 addn(u128 a, u128 b){ u128 s=a+b; return s>=N? s-N : s; }
static inline u128 negn(u128 a){ return a? N-a : 0; }
static inline u128 subn(u128 a, u128 b){ return a>=b? a-b : a+N-b; }
static u128 mulnn(u128 a, u128 b){ u128 r=0; for(int i=95;i>=0;i--){ r=addn(r,r); if((b>>i)&1) r=addn(r,a);} return r; }
static u128 invn(u128 a){ u128 e=N-2, r=1; while(e){ if(e&1) r=mulnn(r,a); a=mulnn(a,a); e>>=1;} return r; }
typedef struct { u128 x,y; int inf; } pt;
static pt add(pt p, pt q){
  if(p.inf) return q; if(q.inf) return p;
  u128 l;
  if(p.x==q.x){ if(addm(p.y,q.y)==0) return (pt){0,0,1};
    l = mulm(addm(mulm(3,mulm(p.x,p.x)),A), invm(addm(p.y,p.y)));
  } else l = mulm(subm(q.y,p.y), invm(subm(q.x,p.x)));
  u128 x = subm(subm(mulm(l,l),p.x),q.x);
  return (pt){x, subm(mulm(l,subm(p.x,x)),p.y), 0};
}
static pt mul(u128 k, pt p){ pt r={0,0,1}; while(k){ if(k&1) r=add(r,p); p=add(p,p); k>>=1;} return r; }
static pt G, Q;
static pt lin(u128 a, u128 b){ return add(mul(a,G), mul(b,Q)); }
static u128 hex(const char*s){ u128 r=0; for(;*s;s++){ int c=*s; r = r*16 + (c<='9'? c-'0' : (c|32)-'a'+10);} return r; }
static void phex(FILE*f, u128 v){ fprintf(f,"%08llx%016llx",(unsigned long long)(u64)(v>>64),(unsigned long long)(u64)v); }
static u64 sm_state; static u64 splitmix(void){ u64 z=(sm_state+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
// The two splitmix() draws MUST be sequenced explicitly. `(a<<64)|b` with two
// function-call operands leaves their order unspecified in C/C++, so nvcc (x86
// host) and Apple clang (arm64) could draw the halves in opposite order and
// build mutually incompatible M-tables / DELTA / GAMMA / BETA -- a silent
// cross-backend table break. High word first (matches every other draw site).
// 
static u128 rndn_det(void){ u64 h=splitmix(); u64 l=splitmix(); return (((u128)h<<64)|l) % N; }
#define R 2048
static u128 Mx[R], My[R], Ma[R], Mb[R];
static inline unsigned hidx(u128 x){ return (unsigned)(x>>37) & (R-1); }   // kernel branch(): bits 37..47
static void canon(u128 *y, u128 *a, u128 *b){ if(*y > HALFP){ *y=P-*y; *a=negn(*a); *b=negn(*b);} }
