#include <metal_stdlib>
using namespace metal;
#define MASK 0x7FFFFFFu
struct fe { uint a, b, c; };   // value = a + b*2^27 + c*2^54, p = 2^80 - 65
constant uint P0 = 0x7FFFFFFu - 64u, P1 = 0x7FFFFFFu, P2 = 0x3FFFFFFu;
constant uint H0 = 0x7FFFFFFu - 32u, H1 = 0x7FFFFFFu, H2 = 0x1FFFFFFu;   // (p-1)/2
inline ulong m64(uint x, uint y){ return ((ulong)mulhi(x,y) << 32) | (ulong)(x*y); }
inline fe red1(fe v){
  int t0 = int(v.a) - int(P0);
  int t1 = int(v.b) - int(P1) + (t0 >> 27);
  int t2 = int(v.c) - int(P2) + (t1 >> 27);
  if (t2 >= 0) return fe{uint(t0) & MASK, uint(t1) & MASK, uint(t2)};
  return v;
}
inline fe fmul(fe x, fe y){
  ulong c0 = m64(x.a,y.a);
  ulong c1 = m64(x.a,y.b) + m64(x.b,y.a);
  ulong c2 = m64(x.a,y.c) + m64(x.b,y.b) + m64(x.c,y.a);
  ulong c3 = m64(x.b,y.c) + m64(x.c,y.b);
  ulong c4 = m64(x.c,y.c);
  ulong d0 = c0 + (c3<<7) + (c3<<1);
  ulong d1 = c1 + (c4<<7) + (c4<<1) + (d0 >> 27);
  ulong d2 = c2 + (d1 >> 27);
  ulong t  = d2 >> 27;
  ulong e0 = (d0 & MASK) + (t<<7) + (t<<1);
  uint r1 = uint(d1 & MASK) + uint(e0 >> 27);
  uint r0 = uint(e0) & MASK;
  uint r2 = uint(d2 & MASK) + (r1 >> 27); r1 &= MASK;
  uint t2 = r2 >> 27; r2 &= MASK;
  r0 += t2*130u;
  r1 += r0 >> 27; r0 &= MASK; r2 += r1 >> 27; r1 &= MASK;
  return red1(red1(fe{r0,r1,r2}));
}
inline fe fadd(fe x, fe y){
  uint r0 = x.a + y.a; uint r1 = x.b + y.b + (r0>>27); r0 &= MASK; uint r2 = x.c + y.c + (r1>>27); r1 &= MASK;
  return red1(fe{r0,r1,r2});
}
inline fe fsub(fe x, fe y){
  int t0 = int(x.a) - int(y.a);
  int t1 = int(x.b) - int(y.b) + (t0 >> 27);
  int t2 = int(x.c) - int(y.c) + (t1 >> 27);
  uint u0 = uint(t0) & MASK, u1 = uint(t1) & MASK;
  if (t2 >= 0) return fe{u0,u1,uint(t2)};
  u0 += P0; u1 += P1 + (u0>>27); u0 &= MASK;
  int u2 = t2 + int(P2) + int(u1>>27); u1 &= MASK;
  return fe{u0,u1,uint(u2)};
}
inline fe sqrn(fe x, int n){ for(int i=0;i<n;i++) x=fmul(x,x); return x; }
inline fe finv(fe x){   // x^(p-2), p-2 = 2^7*(2^73-1) + 61
  fe e2 = fmul(fmul(x,x),x);
  fe e4 = fmul(sqrn(e2,2),e2);
  fe e8 = fmul(sqrn(e4,4),e4);
  fe e16 = fmul(sqrn(e8,8),e8);
  fe e32 = fmul(sqrn(e16,16),e16);
  fe e64 = fmul(sqrn(e32,32),e32);
  fe e72 = fmul(sqrn(e64,8),e8);
  fe e73 = fmul(fmul(e72,e72),x);
  return fmul(sqrn(e73,7), fmul(sqrn(e4,2),x));
}
inline bool iszero(fe x){ return (x.a|x.b|x.c)==0; }
inline bool gthalf(fe y){ return y.c>H2 || (y.c==H2 && (y.b>H1 || (y.b==H1 && y.a>H0))); }

kernel void ftest(device const uint* in [[buffer(0)]], device uint* out [[buffer(1)]], uint gid [[thread_position_in_grid]]){
  fe a = {in[gid*6],in[gid*6+1],in[gid*6+2]}, b = {in[gid*6+3],in[gid*6+4],in[gid*6+5]};
  fe r[4] = { fmul(a,b), fsub(a,b), fadd(a,b), finv(a) };
  for(int i=0;i<4;i++){ out[gid*12+i*3]=r[i].a; out[gid*12+i*3+1]=r[i].b; out[gid*12+i*3+2]=r[i].c; }
}


// Precomputation-style walks for ecdlp-80. Each trail runs from a start point to its first distinguished point
// (or is abandoned), then the walk restarts at its stored next start point, and next += D.
// Step function is identical to rho80.c / gpu80 (negation map: y <= (p-1)/2, look-ahead on branch repeats).
struct Params { uint T, W, iters, dpmask, maxlen, cap, jmax; };
#define DEAD 0xFFFFFFFFu
#define SKIP 0xFFFFFFFFu

inline void emit(device atomic_uint* cnt, device uint* out, uint cap, fe x, uint w, uint j){
  uint i = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
  if (i < cap){ out[i*6]=x.a; out[i*6+1]=x.b; out[i*6+2]=x.c; out[i*6+3]=w; out[i*6+4]=j; out[i*6+5]=0u; }
}

// move walk w to its next start point (canonicalised), advance next by D, bump trail counter
inline void restart(device uint* S, uint NW, uint w, fe Dx, fe Dy, uint jmax){
  device uint *XA=S, *XB=S+NW, *XC=S+2*NW, *YA=S+3*NW, *YB=S+4*NW, *YC=S+5*NW,
              *NXA=S+6*NW, *NXB=S+7*NW, *NXC=S+8*NW, *NYA=S+9*NW, *NYB=S+10*NW, *NYC=S+11*NW,
              *OFF=S+12*NW, *LEN=S+13*NW, *J=S+14*NW;
  fe nx = {NXA[w],NXB[w],NXC[w]}, ny = {NYA[w],NYB[w],NYC[w]};
  fe cy = gthalf(ny) ? fsub(fe{0u,0u,0u}, ny) : ny;
  XA[w]=nx.a; XB[w]=nx.b; XC[w]=nx.c; YA[w]=cy.a; YB[w]=cy.b; YC[w]=cy.c;
  fe dd = fsub(Dx, nx);
  uint j = J[w] + 1u; J[w] = j; LEN[w] = 0u;
  if (iszero(dd) || j >= jmax) { OFF[w] = DEAD; return; }
  fe l = fmul(fsub(Dy, ny), finv(dd));
  fe x3 = fsub(fsub(fmul(l,l), nx), Dx);
  fe y3 = fsub(fmul(l, fsub(nx, x3)), ny);
  NXA[w]=x3.a; NXB[w]=x3.b; NXC[w]=x3.c; NYA[w]=y3.a; NYB[w]=y3.b; NYC[w]=y3.c;
  OFF[w] = 0u;
}

kernel void pwalk(device uint* S [[buffer(0)]], device uint* PRE [[buffer(1)]], constant uint* Mt [[buffer(2)]],
                  device atomic_uint* cnt [[buffer(3)]], device uint* out [[buffer(4)]], constant Params& pr [[buffer(5)]],
                  uint gid [[thread_position_in_grid]]){
  if (gid >= pr.T) return;
  const uint NW = pr.T * pr.W;
  device uint *XA=S, *XB=S+NW, *XC=S+2*NW, *YA=S+3*NW, *YB=S+4*NW, *YC=S+5*NW,
              *OFF=S+12*NW, *LEN=S+13*NW, *J=S+14*NW;
  const fe Dx = {Mt[2048*6],Mt[2048*6+1],Mt[2048*6+2]}, Dy = {Mt[2048*6+3],Mt[2048*6+4],Mt[2048*6+5]};
  for (uint it=0; it<pr.iters; it++){
    fe acc = {1u,0u,0u};
    for (uint i=0;i<pr.W;i++){
      uint w = i*pr.T + gid;
      if (OFF[w]==DEAD){ PRE[2*NW+w]=SKIP; continue; }
      fe x = {XA[w],XB[w],XC[w]};
      uint k = ((x.b>>13) + OFF[w]) & 2047u;
      fe dd = fsub(fe{Mt[k*6],Mt[k*6+1],Mt[k*6+2]}, x);
      if (iszero(dd)) { PRE[2*NW+w]=SKIP; restart(S,NW,w,Dx,Dy,pr.jmax); continue; }
      PRE[w]=acc.a; PRE[NW+w]=acc.b; PRE[2*NW+w]=acc.c;
      acc = fmul(acc,dd);
    }
    fe inv = finv(acc);
    for (int i=int(pr.W)-1;i>=0;i--){
      uint w = uint(i)*pr.T + gid;
      if (PRE[2*NW+w]==SKIP) continue;
      uint off = OFF[w];
      fe x = {XA[w],XB[w],XC[w]}, y = {YA[w],YB[w],YC[w]};
      uint k = ((x.b>>13) + off) & 2047u;
      fe mx = {Mt[k*6],Mt[k*6+1],Mt[k*6+2]}, my = {Mt[k*6+3],Mt[k*6+4],Mt[k*6+5]};
      fe dd = fsub(mx,x);
      fe di = fmul(inv, fe{PRE[w],PRE[NW+w],PRE[2*NW+w]}); inv = fmul(inv, dd);
      fe lam = fmul(fsub(my,y), di);
      fe x3 = fsub(fsub(fmul(lam,lam), x), mx);
      if (((x3.b>>13)&2047u) == k){                       // look-ahead: try next branch next iteration
        off++; if (off >= 2048u) restart(S,NW,w,Dx,Dy,pr.jmax); else OFF[w]=off;
        continue;
      }
      fe y3 = fsub(fmul(lam, fsub(x,x3)), y);
      if (gthalf(y3)) y3 = fsub(fe{0u,0u,0u}, y3);
      XA[w]=x3.a; XB[w]=x3.b; XC[w]=x3.c; YA[w]=y3.a; YB[w]=y3.b; YC[w]=y3.c; OFF[w]=0u;
      if ((x3.a & pr.dpmask)==0u){ emit(cnt,out,pr.cap,x3,w,J[w]); restart(S,NW,w,Dx,Dy,pr.jmax); }
      else { uint len = LEN[w]+1u; LEN[w]=len; if (len >= pr.maxlen) restart(S,NW,w,Dx,Dy,pr.jmax); }
    }
  }
}
