typedef uint64_t u64; typedef unsigned __int128 u128;
#define ONE ((u128)1)
static const u128 P = (ONE<<80) - 65, M80 = (ONE<<80) - 1;
static u128 A, N, HALFP;
static inline u128 mulm(u128 a, u128 b){
  u64 a0=(u64)a, a1=(u64)(a>>64), b0=(u64)b, b1=(u64)(b>>64);
  u128 lo=(u128)a0*b0, mid=(u128)a0*b1+(u128)a1*b0, hh=(u128)a1*b1;
  u128 X=(lo>>64)+mid+(hh<<64);
  u128 L=((X&0xffff)<<64)|(u64)lo, H=X>>16;
  u128 r=L+H*65; r=(r&M80)+(r>>80)*65;
  return r>=P? r-P : r;
}
static inline u128 addm(u128 a, u128 b){ u128 s=a+b; return s>=P? s-P : s; }
static inline u128 subm(u128 a, u128 b){ return a>=b? a-b : a+P-b; }
static inline u128 sqrn_h(u128 x, int n){ for(int i=0;i<n;i++) x=mulm(x,x); return x; }
static u128 invm(u128 x){
  u128 e2=mulm(mulm(x,x),x);
  u128 e4=mulm(sqrn_h(e2,2),e2);
  u128 e8=mulm(sqrn_h(e4,4),e4);
  u128 e16=mulm(sqrn_h(e8,8),e8);
  u128 e32=mulm(sqrn_h(e16,16),e16);
  u128 e64=mulm(sqrn_h(e32,32),e32);
  u128 e72=mulm(sqrn_h(e64,8),e8);
  u128 e73=mulm(mulm(e72,e72),x);
  return mulm(sqrn_h(e73,7), mulm(sqrn_h(e4,2), x));
}
static inline u128 addn(u128 a, u128 b){ u128 s=a+b; return s>=N? s-N : s; }
static inline u128 negn(u128 a){ return a? N-a : 0; }
static inline u128 subn(u128 a, u128 b){ return a>=b? a-b : a+N-b; }
static u128 mulnn(u128 a, u128 b){ u128 r=0; for(int i=127;i>=0;i--){ r=addn(r,r); if((b>>i)&1) r=addn(r,a);} return r; }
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
static void phex(FILE*f, u128 v){ fprintf(f,"%04llx%016llx",(unsigned long long)(u64)(v>>64),(unsigned long long)(u64)v); }
static u64 sm_state; static u64 splitmix(void){ u64 z=(sm_state+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static u128 rndn_det(void){ u64 hi = splitmix(); u64 lo = splitmix(); return (((u128)hi<<64)|lo) % N; }
#define R 2048
static u128 Mx[R], My[R], Ma[R], Mb[R];
static inline unsigned hidx(u128 x){ return (unsigned)(x>>40) & (R-1); }
static void canon(u128 *y, u128 *a, u128 *b){ if(*y > HALFP){ *y=P-*y; *a=negn(*a); *b=negn(*b);} }

