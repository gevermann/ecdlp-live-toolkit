// CUDA device field for ecdlp-96 (p = 2^96 - 17), 4x24-bit limbs. Mirrors field96.metal.inc operation-for-operation.
// Validate on the target GPU with `pre96 fieldtest` (vs the CPU reference) before trusting a build.
#pragma once
#include <cstdint>
typedef unsigned long long u64c;
#define M24 0xFFFFFFu
struct fe { unsigned a, b, c, d; };   // value = a + b*2^24 + c*2^48 + d*2^72
__device__ __constant__ unsigned P0=0xFFFFEFu, P1=0xFFFFFFu, P2=0xFFFFFFu, P3=0xFFFFFFu;
__device__ __constant__ unsigned H0=0xFFFFF7u, H1=0xFFFFFFu, H2=0xFFFFFFu, H3=0x7FFFFFu;   // (p-1)/2
__device__ __forceinline__ u64c m(unsigned x, unsigned y){ return (u64c)x * y; }

__device__ __forceinline__ fe red1(fe v){
  int t0 = (int)v.a - (int)P0;
  int t1 = (int)v.b - (int)P1 + (t0 >> 24);
  int t2 = (int)v.c - (int)P2 + (t1 >> 24);
  int t3 = (int)v.d - (int)P3 + (t2 >> 24);
  if (t3 >= 0){ fe r={ (unsigned)t0 & M24, (unsigned)t1 & M24, (unsigned)t2 & M24, (unsigned)t3 }; return r; }
  return v;
}
__device__ __forceinline__ fe norm(u64c d0, u64c d1, u64c d2, u64c d3){
  for (int pass=0; pass<2; pass++){
    d1 += d0 >> 24; d0 &= M24;
    d2 += d1 >> 24; d1 &= M24;
    d3 += d2 >> 24; d2 &= M24;
    u64c top = d3 >> 24; d3 &= M24;
    d0 += 17 * top;
  }
  d1 += d0 >> 24; d0 &= M24;   // fold the pass-2 carry out of d0 (top2==1 => d1<=68, no carry past d1) so every limb stays < 2^24
  fe v={ (unsigned)d0, (unsigned)d1, (unsigned)d2, (unsigned)d3 };
  return red1(red1(v));
}
__device__ __forceinline__ fe fmul(fe x, fe y){
  u64c c0 = m(x.a,y.a);
  u64c c1 = m(x.a,y.b) + m(x.b,y.a);
  u64c c2 = m(x.a,y.c) + m(x.b,y.b) + m(x.c,y.a);
  u64c c3 = m(x.a,y.d) + m(x.b,y.c) + m(x.c,y.b) + m(x.d,y.a);
  u64c c4 = m(x.b,y.d) + m(x.c,y.c) + m(x.d,y.b);
  u64c c5 = m(x.c,y.d) + m(x.d,y.c);
  u64c c6 = m(x.d,y.d);
  return norm(c0 + 17*c4, c1 + 17*c5, c2 + 17*c6, c3);
}
__device__ __forceinline__ fe fadd(fe x, fe y){
  unsigned r0=x.a+y.a; unsigned r1=x.b+y.b+(r0>>24); r0&=M24; unsigned r2=x.c+y.c+(r1>>24); r1&=M24; unsigned r3=x.d+y.d+(r2>>24); r2&=M24;
  unsigned top=r3>>24; r3&=M24; r0+=17*top;
  r1+=r0>>24; r0&=M24; r2+=r1>>24; r1&=M24; r3+=r2>>24; r2&=M24;   // full carry chain; red1 then handles r3<=2^24
  fe v={r0,r1,r2,r3}; return red1(v);
}
__device__ __forceinline__ fe fsub(fe x, fe y){
  int t0 = (int)x.a - (int)y.a;
  int t1 = (int)x.b - (int)y.b + (t0 >> 24);
  int t2 = (int)x.c - (int)y.c + (t1 >> 24);
  int t3 = (int)x.d - (int)y.d + (t2 >> 24);
  unsigned u0=(unsigned)t0&M24, u1=(unsigned)t1&M24, u2=(unsigned)t2&M24;
  if (t3 >= 0){ fe v={u0,u1,u2,(unsigned)t3}; return v; }
  u0 += P0; u1 += P1 + (u0>>24); u0&=M24; u2 += P2 + (u1>>24); u1&=M24;
  int u3 = t3 + (int)P3 + (int)(u2>>24); u2&=M24;
  fe v={u0,u1,u2,(unsigned)u3}; return v;
}
__device__ __forceinline__ fe sqrn(fe x, int n){ for(int i=0;i<n;i++) x=fmul(x,x); return x; }
__device__ __forceinline__ fe finv(fe x){   // x^(p-2), p-2 = (2^91-1)*2^5 + 13
  fe e1=x;
  fe e2=fmul(sqrn(e1,1),e1);
  fe e3=fmul(sqrn(e2,1),e1);
  fe e6=fmul(sqrn(e3,3),e3);
  fe e12=fmul(sqrn(e6,6),e6);
  fe e24=fmul(sqrn(e12,12),e12);
  fe e48=fmul(sqrn(e24,24),e24);
  fe e72=fmul(sqrn(e48,24),e24);
  fe e84=fmul(sqrn(e72,12),e12);
  fe e90=fmul(sqrn(e84,6),e6);
  fe e91=fmul(sqrn(e90,1),e1);
  fe hi=sqrn(e91,5);
  fe x2=fmul(x,x); fe x4=fmul(x2,x2); fe x8=fmul(x4,x4);
  fe x13=fmul(fmul(x8,x4),x);
  return fmul(hi,x13);
}
__device__ __forceinline__ bool iszero(fe x){ return (x.a|x.b|x.c|x.d)==0; }
__device__ __forceinline__ bool gthalf(fe y){ return (y.d>H3) || (y.d==H3 && (y.c>H2 || (y.c==H2 && (y.b>H1 || (y.b==H1 && y.a>H0))))); }
__device__ __forceinline__ unsigned branchk(fe x){ return (x.b >> 13) & 2047u; }
