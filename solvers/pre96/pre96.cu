
// Precomputed (Bernstein-Lange) Pollard rho for ecdlp-96 on CUDA (RTX 40xx/50xx). Walk-function-identical to
// the CPU reference in field96_host.inc / pre96_host.inc, so raw tables from different GPUs merge.
//   pre96 fieldtest                              GPU field arithmetic (incl. fe32 + block_inv96) vs CPU reference
//   pre96 bench [dev] [W]                        walk-only Gsteps/s: legacy 4x24 vs fe32 + block_inv96
//   pre96 selftest                               short build, every trail replayed on the CPU  (run SECOND)
//   pre96 build <raw> <sessfile> [log2] [dev]    append trail endpoints to <raw> until 2^log2 (resumable)
//   pre96 finalize <raw> <table>                 sort raw endpoints into a bucketed table (CPU only)
//   pre96 mkq <table>                            print a synthetic "Qx Qy d" that exercises a table hit
//   pre96 serve <table> [T] [W] [dev]            load table, print "ready", solve "Qx Qy" lines -> d (hex)
// Short-cycle detection (fruitless 4-cycles etc.): see CYC_PERIOD/CYC_LAG. A trail that never trips it is unchanged.
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <csignal>
#include <ctime>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <cuda_runtime.h>
#include "field96_host.inc"
#include "pre96_host.inc"
#include "pre96_field.cuh"


// ================= CUDA kernel (mirror of pre96_kernel.metal.inc) =================
struct Params { unsigned T,W,iters,dpmask,maxlen,cap,jmax; };
#define DEAD 0xFFFFFFFFu
#define SKIP 0xFFFFFFFFu
__device__ __forceinline__ fe ldx(const unsigned*S,unsigned NW,unsigned w){ fe v={S[0*NW+w],S[1*NW+w],S[2*NW+w],S[3*NW+w]}; return v; }
__device__ __forceinline__ fe ldy(const unsigned*S,unsigned NW,unsigned w){ fe v={S[4*NW+w],S[5*NW+w],S[6*NW+w],S[7*NW+w]}; return v; }
__device__ __forceinline__ void stx(unsigned*S,unsigned NW,unsigned w,fe v){ S[0*NW+w]=v.a;S[1*NW+w]=v.b;S[2*NW+w]=v.c;S[3*NW+w]=v.d; }
__device__ __forceinline__ void sty(unsigned*S,unsigned NW,unsigned w,fe v){ S[4*NW+w]=v.a;S[5*NW+w]=v.b;S[6*NW+w]=v.c;S[7*NW+w]=v.d; }
__device__ __forceinline__ fe ldnx(const unsigned*S,unsigned NW,unsigned w){ fe v={S[8*NW+w],S[9*NW+w],S[10*NW+w],S[11*NW+w]}; return v; }
__device__ __forceinline__ fe ldny(const unsigned*S,unsigned NW,unsigned w){ fe v={S[12*NW+w],S[13*NW+w],S[14*NW+w],S[15*NW+w]}; return v; }
__device__ __forceinline__ void stnx(unsigned*S,unsigned NW,unsigned w,fe v){ S[8*NW+w]=v.a;S[9*NW+w]=v.b;S[10*NW+w]=v.c;S[11*NW+w]=v.d; }
__device__ __forceinline__ void stny(unsigned*S,unsigned NW,unsigned w,fe v){ S[12*NW+w]=v.a;S[13*NW+w]=v.b;S[14*NW+w]=v.c;S[15*NW+w]=v.d; }
__device__ __forceinline__ unsigned cyctag(fe x){ return x.a | (x.b<<24); }   // low 32 bits of x == host cyc_tag()
__device__ __forceinline__ void emit(unsigned*cnt,unsigned*out,unsigned cap,fe x,unsigned w,unsigned j){
  unsigned i=atomicAdd(cnt,1u); if(i<cap){ out[i*6]=x.a;out[i*6+1]=x.b;out[i*6+2]=x.c;out[i*6+3]=x.d;out[i*6+4]=w;out[i*6+5]=j; }
}
__device__ __forceinline__ void restart(unsigned*S,unsigned NW,unsigned w,fe Dx,fe Dy,unsigned jmax){
  fe nx=ldnx(S,NW,w), ny=ldny(S,NW,w);
  fe zero={0,0,0,0}; fe cy = gthalf(ny)? fsub(zero,ny) : ny;
  stx(S,NW,w,nx); sty(S,NW,w,cy); S[19*NW+w]=cyctag(nx);   // len=0 is phase 0: record the start point
  fe dd=fsub(Dx,nx);
  unsigned j=S[18*NW+w]+1u; S[18*NW+w]=j; S[17*NW+w]=0u;
  if(iszero(dd) || j>=jmax){ S[16*NW+w]=DEAD; return; }
  fe l=fmul(fsub(Dy,ny),finv(dd));
  fe x3=fsub(fsub(fmul(l,l),nx),Dx);
  fe y3=fsub(fmul(l,fsub(nx,x3)),ny);
  stnx(S,NW,w,x3); stny(S,NW,w,y3);
  S[16*NW+w] = 0u;
}
__global__ void pwalk(unsigned*S, unsigned*PRE, const unsigned*Mt, unsigned*cnt, unsigned*out, Params pr){
  unsigned gid = blockIdx.x*blockDim.x + threadIdx.x; if(gid>=pr.T) return;
  const unsigned NW=pr.T*pr.W;
  unsigned *OFF=S+16*NW, *LEN=S+17*NW, *CYC=S+19*NW;
  fe Dx={Mt[2048*8],Mt[2048*8+1],Mt[2048*8+2],Mt[2048*8+3]};
  fe Dy={Mt[2048*8+4],Mt[2048*8+5],Mt[2048*8+6],Mt[2048*8+7]};
  for(unsigned it=0; it<pr.iters; it++){
    fe acc={1u,0u,0u,0u};
    for(unsigned i=0;i<pr.W;i++){
      unsigned w=i*pr.T+gid;
      if(OFF[w]==DEAD){ PRE[2*NW+w]=SKIP; continue; }
      fe x=ldx(S,NW,w);
      unsigned k=(branchk(x)+OFF[w])&2047u;
      fe md={Mt[k*8],Mt[k*8+1],Mt[k*8+2],Mt[k*8+3]};
      fe dd=fsub(md,x);
      if(iszero(dd)){ PRE[2*NW+w]=SKIP; restart(S,NW,w,Dx,Dy,pr.jmax); continue; }
      PRE[w]=acc.a; PRE[NW+w]=acc.b; PRE[2*NW+w]=acc.c; PRE[3*NW+w]=acc.d;
      acc=fmul_l(acc,dd);
    }
    fe inv=finv_l(acc);
    for(int i=(int)pr.W-1;i>=0;i--){
      unsigned w=(unsigned)i*pr.T+gid;
      if(PRE[2*NW+w]==SKIP) continue;
      unsigned off=OFF[w];
      fe x=ldx(S,NW,w), y=ldy(S,NW,w);
      unsigned k=(branchk(x)+off)&2047u;
      fe mx={Mt[k*8],Mt[k*8+1],Mt[k*8+2],Mt[k*8+3]}, my={Mt[k*8+4],Mt[k*8+5],Mt[k*8+6],Mt[k*8+7]};
      fe dd=fsub(mx,x);
      fe pre={PRE[w],PRE[NW+w],PRE[2*NW+w],PRE[3*NW+w]};
      fe di=fmul_l(inv,pre); inv=fmul_l(inv,dd);
      fe lam=fmul_l(fsub(my,y),di);
      fe x3=fsub(fsub(fcanon(fsqr_l(lam)),x),mx);
      if(branchk(x3)==k){ off++; if(off>=2048u) restart(S,NW,w,Dx,Dy,pr.jmax); else OFF[w]=off; continue; }
      fe y3=fsub(fmul(lam,fsub(x,x3)),y);
      fe zero={0,0,0,0}; if(gthalf(y3)) y3=fsub(zero,y3);
      stx(S,NW,w,x3); sty(S,NW,w,y3); OFF[w]=0u;
      if((x3.a & pr.dpmask)==0u){ emit(cnt,out,pr.cap,x3,w,S[18*NW+w]); restart(S,NW,w,Dx,Dy,pr.jmax); }
      else { unsigned len=LEN[w]+1u; LEN[w]=len;
        if(len>pr.maxlen) restart(S,NW,w,Dx,Dy,pr.jmax);
        else { unsigned ph=len&(CYC_PERIOD-1u);          // short-cycle detection (same rule in Metal kernel and host replay)
          if(ph==0u) CYC[w]=cyctag(x3);
          else if(ph==CYC_LAG && CYC[w]==cyctag(x3)){ atomicAdd(cnt+1,1u); restart(S,NW,w,Dx,Dy,pr.jmax); } } }
    }
  }
}

__global__ void ftest(const unsigned*in, unsigned*out, int n){
  int i=blockIdx.x*blockDim.x+threadIdx.x; if(i>=n) return;
  fe a={in[i*12],in[i*12+1],in[i*12+2],in[i*12+3]}, b={in[i*12+4],in[i*12+5],in[i*12+6],in[i*12+7]};
  fe L={in[i*12+8],in[i*12+9],in[i*12+10],in[i*12+11]};   // crafted LAZY limbs: limb1 up to 2^24+127, value may be >= 2^96
  fe r[12]={fmul(a,b),fadd(a,b),fsub(a,b),finv(a),
            fcanon(fsqr_l(fmul_l(a,b))),fcanon(finv_l(a)),   // [4],[5]: lazy chains fed from canonical inputs
            fmul(fmul_l(a,b),b),                             // [6]:     canonical fmul with a lazy operand (pwalk's lam*(x-x3))
            fcanon(L),fmul(L,b),                             // [7],[8]: worst-case limb1 into fcanon and into fmul
            fcanon(fmul_l(L,L)),fcanon(fsqr_l(L)),           // [9],[10]: both operands lazy; fsqr_l's doubled terms at the bound
            fcanon(finv_l(L))};                              // [11]:    a full finv_l chain started from a worst-case lazy value
  for(int j=0;j<12;j++){ out[i*48+j*4]=r[j].a; out[i*48+j*4+1]=r[j].b; out[i*48+j*4+2]=r[j].c; out[i*48+j*4+3]=r[j].d; }
}

struct Hit96 { unsigned xa, xb, xc, xd, w, j, tab_id; };

// Fast GPU Q-walk init: given precomputed Base[w] = (BETA + (woff+w)*GAMMA)*G, compute S = Q + Base[w] and Nx = S + D
__global__ void k_init_q96(const unsigned *__restrict__ B, unsigned *__restrict__ S,
                           const unsigned *__restrict__ Mt, fe Qx, fe Qy, unsigned T, unsigned W){
  unsigned gid = blockIdx.x*blockDim.x + threadIdx.x; if(gid >= T) return;
  const unsigned NW = T*W;
  fe Dx={Mt[2048*8],Mt[2048*8+1],Mt[2048*8+2],Mt[2048*8+3]};
  fe Dy={Mt[2048*8+4],Mt[2048*8+5],Mt[2048*8+6],Mt[2048*8+7]};
  fe pre[32], acc={1u,0u,0u,0u};
  for(unsigned i=0;i<W;i++){
    unsigned w=i*T+gid; pre[i]=acc;
    fe bx={B[w],B[NW+w],B[2*NW+w],B[3*NW+w]};
    fe dd=fsub(bx,Qx); if(iszero(dd)) dd={1u,0u,0u,0u};
    acc=fmul(acc,dd);
  }
  fe inv=finv(acc);
  for(int i=(int)W-1;i>=0;i--){
    unsigned w=(unsigned)i*T+gid;
    fe bx={B[w],B[NW+w],B[2*NW+w],B[3*NW+w]};
    fe by={B[4*NW+w],B[5*NW+w],B[6*NW+w],B[7*NW+w]};
    fe dd=fsub(bx,Qx);
    if(iszero(dd)){ S[16*NW+w]=DEAD; }
    else {
      fe di=fmul(inv,pre[i]); inv=fmul(inv,dd);
      fe l=fmul(fsub(by,Qy),di);
      fe sx=fsub(fsub(fmul(l,l),Qx),bx);
      fe sy=fsub(fmul(l,fsub(Qx,sx)),Qy);
      fe zero={0,0,0,0}; fe cy=gthalf(sy)? fsub(zero,sy) : sy;
      stx(S,NW,w,sx); sty(S,NW,w,cy); stnx(S,NW,w,sx); stny(S,NW,w,sy);
      S[16*NW+w]=0u; S[17*NW+w]=0u; S[18*NW+w]=0u; S[19*NW+w]=cyctag(sx);
    }
  }
  acc={1u,0u,0u,0u};
  for(unsigned i=0;i<W;i++){
    unsigned w=i*T+gid; pre[i]=acc;
    if(S[16*NW+w]==DEAD) continue;
    fe sx=ldnx(S,NW,w); fe dd=fsub(Dx,sx); if(iszero(dd)) dd={1u,0u,0u,0u};
    acc=fmul(acc,dd);
  }
  inv=finv(acc);
  for(int i=(int)W-1;i>=0;i--){
    unsigned w=(unsigned)i*T+gid;
    if(S[16*NW+w]==DEAD) continue;
    fe sx=ldnx(S,NW,w), sy=ldny(S,NW,w);
    fe dd=fsub(Dx,sx);
    if(iszero(dd)){ S[16*NW+w]=DEAD; }
    else {
      fe di=fmul(inv,pre[i]); inv=fmul(inv,dd);
      fe l=fmul(fsub(Dy,sy),di);
      fe nx=fsub(fsub(fmul(l,l),sx),Dx);
      fe ny=fsub(fmul(l,fsub(sx,nx)),sy);
      stnx(S,NW,w,nx); stny(S,NW,w,ny);
    }
  }
}

// Multi-GPU serve kernel with ON-GPU VRAM table lookup
__global__ void k_serve96(unsigned *__restrict__ S, unsigned *__restrict__ PRE, const unsigned *__restrict__ Mt,
                          const uint32_t *__restrict__ toff_d, const u64 *__restrict__ tent_d,
                          unsigned *__restrict__ hit_cnt, Hit96 *__restrict__ hits, Params pr, unsigned woff){
  unsigned gid = blockIdx.x*blockDim.x + threadIdx.x; if(gid>=pr.T) return;
  const unsigned NW=pr.T*pr.W;
  unsigned *OFF=S+16*NW, *LEN=S+17*NW, *CYC=S+19*NW;
  fe Dx={__ldg(&Mt[2048*8]),__ldg(&Mt[2048*8+1]),__ldg(&Mt[2048*8+2]),__ldg(&Mt[2048*8+3])};
  fe Dy={__ldg(&Mt[2048*8+4]),__ldg(&Mt[2048*8+5]),__ldg(&Mt[2048*8+6]),__ldg(&Mt[2048*8+7])};
  for(unsigned it=0; it<pr.iters; it++){
    if((it&31u)==0u && *hit_cnt!=0u) break;
    fe acc={1u,0u,0u,0u};
    for(unsigned i=0;i<pr.W;i++){
      unsigned w=i*pr.T+gid;
      if(OFF[w]==DEAD){ PRE[2*NW+w]=SKIP; continue; }
      fe x=ldx(S,NW,w);
      unsigned k=(branchk(x)+OFF[w])&2047u;
      fe md={__ldg(&Mt[k*8]),__ldg(&Mt[k*8+1]),__ldg(&Mt[k*8+2]),__ldg(&Mt[k*8+3])};
      fe dd=fsub(md,x);
      if(iszero(dd)){ PRE[2*NW+w]=SKIP; restart(S,NW,w,Dx,Dy,pr.jmax); continue; }
      PRE[w]=acc.a; PRE[NW+w]=acc.b; PRE[2*NW+w]=acc.c; PRE[3*NW+w]=acc.d;
      acc=fmul_l(acc,dd);
    }
    fe inv=finv_l(acc);
    for(int i=(int)pr.W-1;i>=0;i--){
      unsigned w=(unsigned)i*pr.T+gid;
      if(PRE[2*NW+w]==SKIP) continue;
      unsigned off=OFF[w];
      fe x=ldx(S,NW,w), y=ldy(S,NW,w);
      unsigned k=(branchk(x)+off)&2047u;
      fe mx={__ldg(&Mt[k*8]),__ldg(&Mt[k*8+1]),__ldg(&Mt[k*8+2]),__ldg(&Mt[k*8+3])};
      fe my={__ldg(&Mt[k*8+4]),__ldg(&Mt[k*8+5]),__ldg(&Mt[k*8+6]),__ldg(&Mt[k*8+7])};
      fe dd=fsub(mx,x);
      fe pre={PRE[w],PRE[NW+w],PRE[2*NW+w],PRE[3*NW+w]};
      fe di=fmul_l(inv,pre); inv=fmul_l(inv,dd);
      fe lam=fmul_l(fsub(my,y),di);
      fe x3=fsub(fsub(fcanon(fsqr_l(lam)),x),mx);
      if(branchk(x3)==k){ off++; if(off>=2048u) restart(S,NW,w,Dx,Dy,pr.jmax); else OFF[w]=off; continue; }
      fe y3=fsub(fmul(lam,fsub(x,x3)),y);
      fe zero={0,0,0,0}; if(gthalf(y3)) y3=fsub(zero,y3);
      stx(S,NW,w,x3); sty(S,NW,w,y3); OFF[w]=0u;
      if((x3.a & pr.dpmask)==0u){
        // key = (u64)(x3 >> 32) = (x3.b >> 8) | (x3.c << 16) | (x3.d << 40)
        u64 key = ((u64)x3.b >> 8) | ((u64)x3.c << 16) | ((u64)x3.d << 40);
        uint32_t b = (uint32_t)(key >> (64 - BB));
        uint32_t mid = (uint32_t)(key >> (64 - BB - 32));
        uint32_t lo = __ldg(&toff_d[b]), hi = __ldg(&toff_d[b+1u]);
        for(uint32_t pos=lo; pos<hi; pos++){
          u64 e = __ldg(&tent_d[pos]);
          if((uint32_t)(e>>32) == mid){
            unsigned idx = atomicAdd(hit_cnt, 1u);
            if(idx < pr.cap) hits[idx] = {x3.a,x3.b,x3.c,x3.d, w+woff, S[18*NW+w], (unsigned)e};
          }
        }
        restart(S,NW,w,Dx,Dy,pr.jmax);
      } else {
        unsigned len=LEN[w]+1u; LEN[w]=len;
        if(len>pr.maxlen) restart(S,NW,w,Dx,Dy,pr.jmax);
        else { unsigned ph=len&(CYC_PERIOD-1u);
          if(ph==0u) CYC[w]=cyctag(x3);
          else if(ph==CYC_LAG && CYC[w]==cyctag(x3)){ restart(S,NW,w,Dx,Dy,pr.jmax); } }
      }
    }
  }
}

#ifndef PRE96_NO_FE32
// ================= 3x32-bit fe32 + block_inv96 register-resident kernels =================
#define PARK96 0xFFFFFFFEu
#define M96_KMASK 0x7FFu
#define M96_OFFNZ (1u << 11)
#define M96_SPEC  (1u << 12)
__device__ __forceinline__ bool iszero32(fe32 x){ return (x.a|x.b|x.c)==0u; }
__device__ __forceinline__ bool gthalf32(fe32 y){ return (y.c>H96_2) || (y.c==H96_2 && (y.b>H96_1 || (y.b==H96_1 && y.a>H96_0))); }
__device__ __forceinline__ unsigned branchk32(fe32 x){ return (x.b >> 5) & 2047u; }   // bits 37..47 == host hidx()
__device__ __forceinline__ fe32 ldx32(const unsigned*S,unsigned NW,unsigned w){ return fe24_to_fe32(ldx(S,NW,w)); }
__device__ __forceinline__ fe32 ldy32(const unsigned*S,unsigned NW,unsigned w){ return fe24_to_fe32(ldy(S,NW,w)); }
__device__ __forceinline__ void stx32(unsigned*S,unsigned NW,unsigned w,fe32 v){ stx(S,NW,w,fe32_to_fe24(v)); }
__device__ __forceinline__ void sty32(unsigned*S,unsigned NW,unsigned w,fe32 v){ sty(S,NW,w,fe32_to_fe24(v)); }
__device__ __forceinline__ void emit32(unsigned*cnt,unsigned*out,unsigned cap,fe32 x32,unsigned w,unsigned j){
  fe x = fe32_to_fe24(x32);
  emit(cnt,out,cap,x,w,j);
}
// Deferred restart kernel: keeps kinv96() completely out of the hot walk loop so register pressure drops
// from 253 regs + 584 B spill down to <= 128 regs + 0 B spill (4x higher SM occupancy on Blackwell).
__global__ void k_restart32(unsigned*__restrict__ S, const unsigned*__restrict__ Mt32,
                            unsigned NW, unsigned jmax){
  unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
  if(w >= NW || S[16*NW+w] != PARK96) return;
  fe32 Dx = {__ldg(&Mt32[2048*6+0]),__ldg(&Mt32[2048*6+1]),__ldg(&Mt32[2048*6+2])};
  fe32 Dy = {__ldg(&Mt32[2048*6+3]),__ldg(&Mt32[2048*6+4]),__ldg(&Mt32[2048*6+5])};
  fe32 nx = fe24_to_fe32(ldnx(S,NW,w)), ny = fe24_to_fe32(ldny(S,NW,w));
  fe32 cy = gthalf32(ny)? fsub32({0u,0u,0u},ny) : ny;
  stx32(S,NW,w,nx); sty32(S,NW,w,cy); S[19*NW+w] = nx.a;
  fe32 dd = fsub32(Dx,nx);
  unsigned j = S[18*NW+w] + 1u; S[18*NW+w] = j; S[17*NW+w] = 0u;
  if(iszero32(dd) || j >= jmax){ S[16*NW+w] = DEAD; return; }
  fe32 l = fmul32(fsub32(Dy,ny), kinv96(dd));
  fe32 x3 = fsub32(fsub32(fsqr32(l),nx),Dx);
  fe32 y3 = fsub32(fmul32(l,fsub32(nx,x3)),ny);
  stnx(S,NW,w,fe32_to_fe24(x3)); stny(S,NW,w,fe32_to_fe24(y3));
  S[16*NW+w] = 0u;
}
__device__ __forceinline__ void park32(unsigned*S, unsigned NW, unsigned w, unsigned &meta, unsigned*park_cnt){
  S[16*NW+w] = PARK96;
  meta = (meta & 0xFFFF0000u) | M96_SPEC;
  atomicAdd(park_cnt, 1u);
}
template <int WF, int MIN_BLK>
__global__ __launch_bounds__(128, MIN_BLK) void pwalk32(unsigned*__restrict__ S, const unsigned*__restrict__ Mt32,
                        unsigned*__restrict__ cnt, unsigned*__restrict__ out, Params pr){
  __shared__ u32 s_kt[101 * 3];
  __shared__ fe32 s_pre[128 * (WF > 1 ? WF - 1 : 1)];
  const unsigned tid = threadIdx.x;
  for(unsigned idx=tid; idx<101u*3u; idx+=128u) s_kt[idx] = d_kt96[idx];
  __syncthreads();
  const unsigned gid = blockIdx.x * 128u + tid;
  const unsigned NW = pr.T * (unsigned)WF;
  fe32 lX[WF], lY[WF];
  unsigned lM[WF]; // bits 0..10=k, 11=OFFNZ, 12=SPEC, 16..31=len_lo
  #pragma unroll
  for(int i=0;i<WF;i++){
    unsigned w=(unsigned)i*pr.T+gid;
    lX[i]=ldx32(S,NW,w); lY[i]=ldy32(S,NW,w);
    unsigned off=S[16*NW+w], len0=S[17*NW+w];
    S[17*NW+w]=len0 & ~0xFFFFu;
    unsigned meta = (len0 & 0xFFFFu) << 16;
    if(off>=PARK96) meta |= M96_SPEC;
    else if(off!=0u) meta |= M96_OFFNZ;
    else meta |= branchk32(lX[i]);
    lM[i]=meta;
  }
  for(unsigned it=0; it<pr.iters; it++){
    fe32 acc={1u,0u,0u};
    unsigned skip_mask=0u;
    #pragma unroll
    for(int i=0;i<WF;i++){
      unsigned m=lM[i];
      if(__builtin_expect((m & (M96_OFFNZ|M96_SPEC))==0u, 1)){
        unsigned k=m & M96_KMASK;
        fe32 md={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
        fe32 dd=fsub32(md,lX[i]);
        if(__builtin_expect(iszero32(dd), 0)){
          skip_mask |= (1u<<i);
          park32(S,NW,(unsigned)i*pr.T+gid,lM[i],cnt+2);
        } else {
          if(i>0) s_pre[(i-1)*128+tid]=acc;
          acc=(i==0)? dd : fmul32_lz(acc,dd);
        }
      } else if(m & M96_SPEC){
        skip_mask |= (1u<<i);
        if(i>0) s_pre[(i-1)*128+tid]=acc;
      } else {
        unsigned w=(unsigned)i*pr.T+gid;
        unsigned k=(branchk32(lX[i])+S[16*NW+w])&2047u;
        fe32 md={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
        fe32 dd=fsub32(md,lX[i]);
        if(__builtin_expect(iszero32(dd), 0)){
          skip_mask |= (1u<<i);
          park32(S,NW,w,lM[i],cnt+2);
        } else {
          lM[i]=(m & ~M96_KMASK)|k;
          if(i>0) s_pre[(i-1)*128+tid]=acc;
          acc=(i==0)? dd : fmul32_lz(acc,dd);
        }
      }
    }
    fe32 inv=block_inv96(acc, s_kt);
    #pragma unroll
    for(int i=WF-1;i>=0;i--){
      if(__builtin_expect((skip_mask & (1u<<i))!=0u, 0)) continue;
      unsigned w=(unsigned)i*pr.T+gid;
      unsigned m=lM[i];
      unsigned k=m & M96_KMASK;
      fe32 x=lX[i], y=lY[i];
      fe32 mx={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
      fe32 my={__ldg(&Mt32[k*6+3]),__ldg(&Mt32[k*6+4]),__ldg(&Mt32[k*6+5])};
      fe32 dd=fsub32(mx,x);
      fe32 di=(i>0)? fmul32_lz(inv,s_pre[(i-1)*128+tid]) : inv;
      if(i>0) inv=fmul32_lz(inv,dd);
      fe32 lam=fmul32(fsub32(my,y),di);
      fe32 x3=fsub32(fsub32(fsqr32(lam),x),mx);
      unsigned nk=branchk32(x3);
      if(__builtin_expect(nk==k, 0)){
        unsigned off=S[16*NW+w]+1u;
        if(off>=2048u) park32(S,NW,w,lM[i],cnt+2);
        else { S[16*NW+w]=off; lM[i]=(m & 0xFFFF0000u)|M96_OFFNZ; }
        continue;
      }
      fe32 y3=fsub32(fmul32(lam,fsub32(x,x3)),y);
      if(gthalf32(y3)) y3=fsub32({0u,0u,0u},y3);
      lX[i]=x3; lY[i]=y3;
      if(__builtin_expect((x3.a & pr.dpmask)==0u, 0)){
        emit32(cnt,out,pr.cap,x3,w,S[18*NW+w]);
        park32(S,NW,w,lM[i],cnt+2);
      } else {
        unsigned len_lo=(m>>16)+1u;
        unsigned len_hi=0u;
        if(__builtin_expect(len_lo>=0x10000u, 0)){
          len_hi=S[17*NW+w]+0x10000u; S[17*NW+w]=len_hi; len_lo=0u;
        }
        lM[i]=(len_lo<<16)|nk;
        if(__builtin_expect((m & M96_OFFNZ)!=0u, 0)) S[16*NW+w]=0u;
        unsigned ph=len_lo&(CYC_PERIOD-1u);
        if(__builtin_expect(ph==0u || ph==CYC_LAG, 0)){
          if(ph==0u) S[19*NW+w]=x3.a;
          else if(S[19*NW+w]==x3.a){ atomicAdd(cnt+1,1u); park32(S,NW,w,lM[i],cnt+2); continue; }
        }
        if(__builtin_expect((len_lo==0u || len_lo==((pr.maxlen+1u)&0xFFFFu) || pr.maxlen<0x10000u), 0)){
          unsigned tot_len=(len_hi?len_hi:S[17*NW+w])+len_lo;
          if(tot_len>pr.maxlen) park32(S,NW,w,lM[i],cnt+2);
        }
      }
    }
  }
  #pragma unroll
  for(int i=0;i<WF;i++){
    if((lM[i] & M96_SPEC)!=0u) continue;
    unsigned w=(unsigned)i*pr.T+gid;
    stx32(S,NW,w,lX[i]); sty32(S,NW,w,lY[i]);
    S[17*NW+w]|=(lM[i]>>16);
  }
}

template <int WF, int MIN_BLK>
__global__ __launch_bounds__(128, MIN_BLK) void k_serve96_32(unsigned*__restrict__ S, const unsigned*__restrict__ Mt32,
                             const uint32_t*__restrict__ toff_d, const u64*__restrict__ tent_d,
                             unsigned*__restrict__ hit_cnt, Hit96*__restrict__ hits, unsigned*__restrict__ park_cnt,
                             Params pr, unsigned woff){
  __shared__ u32 s_kt[101 * 3];
  __shared__ fe32 s_pre[128 * (WF > 1 ? WF - 1 : 1)];
  __shared__ int s_stop;
  const unsigned tid = threadIdx.x;
  for(unsigned idx=tid; idx<101u*3u; idx+=128u) s_kt[idx] = d_kt96[idx];
  __syncthreads();
  const unsigned gid = blockIdx.x * 128u + tid;
  const unsigned NW = pr.T * (unsigned)WF;
  fe32 lX[WF], lY[WF];
  unsigned lM[WF];
  #pragma unroll
  for(int i=0;i<WF;i++){
    unsigned w=(unsigned)i*pr.T+gid;
    lX[i]=ldx32(S,NW,w); lY[i]=ldy32(S,NW,w);
    unsigned off=S[16*NW+w], len0=S[17*NW+w];
    S[17*NW+w]=len0 & ~0xFFFFu;
    unsigned meta = (len0 & 0xFFFFu) << 16;
    if(off>=PARK96) meta |= M96_SPEC;
    else if(off!=0u) meta |= M96_OFFNZ;
    else meta |= branchk32(lX[i]);
    lM[i]=meta;
  }
  for(unsigned it=0; it<pr.iters; it++){
    if((it&31u)==0u){
      if(tid==0u) s_stop = (*hit_cnt != 0u);
      __syncthreads();
      if(s_stop) break;
    }
    fe32 acc={1u,0u,0u};
    unsigned skip_mask=0u;
    #pragma unroll
    for(int i=0;i<WF;i++){
      unsigned m=lM[i];
      if(__builtin_expect((m & (M96_OFFNZ|M96_SPEC))==0u, 1)){
        unsigned k=m & M96_KMASK;
        fe32 md={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
        fe32 dd=fsub32(md,lX[i]);
        if(__builtin_expect(iszero32(dd), 0)){
          skip_mask |= (1u<<i);
          park32(S,NW,(unsigned)i*pr.T+gid,lM[i],park_cnt);
        } else {
          if(i>0) s_pre[(i-1)*128+tid]=acc;
          acc=(i==0)? dd : fmul32(acc,dd);
        }
      } else if(m & M96_SPEC){
        skip_mask |= (1u<<i);
        if(i>0) s_pre[(i-1)*128+tid]=acc;
      } else {
        unsigned w=(unsigned)i*pr.T+gid;
        unsigned k=(branchk32(lX[i])+S[16*NW+w])&2047u;
        fe32 md={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
        fe32 dd=fsub32(md,lX[i]);
        if(__builtin_expect(iszero32(dd), 0)){
          skip_mask |= (1u<<i);
          park32(S,NW,w,lM[i],park_cnt);
        } else {
          lM[i]=(m & ~M96_KMASK)|k;
          if(i>0) s_pre[(i-1)*128+tid]=acc;
          acc=(i==0)? dd : fmul32(acc,dd);
        }
      }
    }
    fe32 inv=block_inv96(acc, s_kt);
    #pragma unroll
    for(int i=WF-1;i>=0;i--){
      if(__builtin_expect((skip_mask & (1u<<i))!=0u, 0)) continue;
      unsigned w=(unsigned)i*pr.T+gid;
      unsigned m=lM[i];
      unsigned k=m & M96_KMASK;
      fe32 x=lX[i], y=lY[i];
      fe32 mx={__ldg(&Mt32[k*6+0]),__ldg(&Mt32[k*6+1]),__ldg(&Mt32[k*6+2])};
      fe32 my={__ldg(&Mt32[k*6+3]),__ldg(&Mt32[k*6+4]),__ldg(&Mt32[k*6+5])};
      fe32 dd=fsub32(mx,x);
      fe32 di=(i>0)? fmul32_lz(inv,s_pre[(i-1)*128+tid]) : inv;
      if(i>0) inv=fmul32_lz(inv,dd);
      fe32 lam=fmul32(fsub32(my,y),di);
      fe32 x3=fsub32(fsub32(fsqr32(lam),x),mx);
      unsigned nk=branchk32(x3);
      if(__builtin_expect(nk==k, 0)){
        unsigned off=S[16*NW+w]+1u;
        if(off>=2048u) park32(S,NW,w,lM[i],park_cnt);
        else { S[16*NW+w]=off; lM[i]=(m & 0xFFFF0000u)|M96_OFFNZ; }
        continue;
      }
      fe32 y3=fsub32(fmul32(lam,fsub32(x,x3)),y);
      if(gthalf32(y3)) y3=fsub32({0u,0u,0u},y3);
      lX[i]=x3; lY[i]=y3;
      if(__builtin_expect((x3.a & pr.dpmask)==0u, 0)){
        u64 key = (u64)x3.b | ((u64)x3.c << 32);
        uint32_t b = (uint32_t)(key >> (64 - BB));
        uint32_t mid = (uint32_t)(key >> (64 - BB - 32));
        uint32_t lo = __ldg(&toff_d[b]), hi = __ldg(&toff_d[b+1u]), end = hi;
        while(lo < hi){
          uint32_t mid_i = lo + ((hi - lo) >> 1);
          if((uint32_t)(__ldg(&tent_d[mid_i])>>32) < mid) lo = mid_i + 1u;
          else hi = mid_i;
        }
        for(uint32_t pos=lo; pos<end; pos++){
          u64 e = __ldg(&tent_d[pos]);
          if((uint32_t)(e>>32) != mid) break;
          unsigned idx = atomicAdd(hit_cnt, 1u);
          if(idx < pr.cap){
            fe x24 = fe32_to_fe24(x3);
            hits[idx] = {x24.a,x24.b,x24.c,x24.d, w+woff, S[18*NW+w], (unsigned)e};
          }
        }
        park32(S,NW,w,lM[i],park_cnt);
      } else {
        unsigned len_lo=(m>>16)+1u;
        unsigned len_hi=0u;
        if(__builtin_expect(len_lo>=0x10000u, 0)){
          len_hi=S[17*NW+w]+0x10000u; S[17*NW+w]=len_hi; len_lo=0u;
        }
        lM[i]=(len_lo<<16)|nk;
        if(__builtin_expect((m & M96_OFFNZ)!=0u, 0)) S[16*NW+w]=0u;
        unsigned ph=len_lo&(CYC_PERIOD-1u);
        if(__builtin_expect(ph==0u || ph==CYC_LAG, 0)){
          if(ph==0u) S[19*NW+w]=x3.a;
          else if(S[19*NW+w]==x3.a){ park32(S,NW,w,lM[i],park_cnt); continue; }
        }
        if(__builtin_expect((len_lo==0u || len_lo==((pr.maxlen+1u)&0xFFFFu) || pr.maxlen<0x10000u), 0)){
          unsigned tot_len=(len_hi?len_hi:S[17*NW+w])+len_lo;
          if(tot_len>pr.maxlen) park32(S,NW,w,lM[i],park_cnt);
        }
      }
    }
  }
  #pragma unroll
  for(int i=0;i<WF;i++){
    if((lM[i] & M96_SPEC)!=0u) continue;
    unsigned w=(unsigned)i*pr.T+gid;
    stx32(S,NW,w,lX[i]); sty32(S,NW,w,lY[i]);
    S[17*NW+w]|=(lM[i]>>16);
  }
}

__device__ __forceinline__ void d_bar96p(u32 id, u32 nthr) {
  asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(nthr) : "memory");
}

template<u32 C> struct Ws96Tag { static constexpr u32 value = C; };

static constexpr u32 WS96P_W_WALK  = 15u;
static constexpr u32 WS96P_N_GRP   = 5u;
static constexpr u32 WS96P_THREADS = 512u;
static constexpr u32 WS96P_WALK_T  = WS96P_W_WALK * 32u;

template<int B_BANK, int USE_SMEM_MT>
__host__ __device__ static constexpr size_t ws96p_smem_bytes() {
  constexpr size_t SH_PREF = (size_t)(B_BANK - 1);
  constexpr size_t words =
      3u * (2u * SH_PREF * WS96P_W_WALK * 32u) +
      3u * (2u * WS96P_N_GRP * 32u) +
      3u * (2u * WS96P_N_GRP * 32u) +
      101u * 3u +
      (USE_SMEM_MT ? 6u * 2049u : 0u);
  return words * sizeof(u32);
}

// Unified 15+1 Warp-Specialized fe32 kernel for pre96 (build & serve):
// - 15 worker warps (480 threads, 5 groups of 3) step bank cur while warp 15 inverts bank cur^1.
// - Compile-time Ws96Tag<0/1> keeps lX[2*B], lY[2*B], lM[2*B] 100% register-resident (0 B stack frame).
// - Optional SoA s_Mt32 (48 KiB) eliminates L1 step-table misses.
template<int B_BANK, int USE_SMEM_MT, int SERVE_MODE, int GLOBAL_Y = 0>
__global__ __launch_bounds__(WS96P_THREADS, 1)
void k_pwalk96_ws(unsigned *__restrict__ S, const unsigned *__restrict__ Mt32,
                  const uint32_t *__restrict__ toff_d, const u64 *__restrict__ tent_d,
                  unsigned *__restrict__ cnt, unsigned *__restrict__ out_build,
                  Hit96 *__restrict__ hits_serve, Params pr, unsigned woff) {
  static_assert(B_BANK >= 2 && B_BANK <= 6, "B_BANK must be 2..6");
  static_assert(ws96p_smem_bytes<B_BANK, USE_SMEM_MT>() <= 99u * 1024u, "ws96p SMEM exceeds 99 KiB opt-in limit");
  constexpr u32 SH_PREF = (u32)(B_BANK - 1);
  constexpr u32 PREF_ELEMS = 2u * SH_PREF * WS96P_W_WALK * 32u;
  constexpr u32 GRP_ELEMS  = 2u * WS96P_N_GRP * 32u;
  constexpr u32 COMM_ELEMS = 2u * WS96P_N_GRP * 32u;
  extern __shared__ u32 smem[];
  __shared__ int s_stop;
  u32 *const s_p0 = smem;
  u32 *const s_p1 = s_p0 + PREF_ELEMS;
  u32 *const s_p2 = s_p1 + PREF_ELEMS;
  u32 *const s_g0 = s_p2 + PREF_ELEMS;
  u32 *const s_g1 = s_g0 + GRP_ELEMS;
  u32 *const s_g2 = s_g1 + GRP_ELEMS;
  u32 *const s_c0 = s_g2 + GRP_ELEMS;
  u32 *const s_c1 = s_c0 + COMM_ELEMS;
  u32 *const s_c2 = s_c1 + COMM_ELEMS;
  u32 *const s_kt = s_c2 + COMM_ELEMS;
  u32 *const s_mx0 = USE_SMEM_MT ? (s_kt + 101u * 3u) : nullptr;
  u32 *const s_mx1 = USE_SMEM_MT ? (s_mx0 + 2049u) : nullptr;
  u32 *const s_mx2 = USE_SMEM_MT ? (s_mx1 + 2049u) : nullptr;
  u32 *const s_my0 = USE_SMEM_MT ? (s_mx2 + 2049u) : nullptr;
  u32 *const s_my1 = USE_SMEM_MT ? (s_my0 + 2049u) : nullptr;
  u32 *const s_my2 = USE_SMEM_MT ? (s_my1 + 2049u) : nullptr;

  const u32 tid  = threadIdx.x;
  for (u32 idx = tid; idx < 101u * 3u; idx += WS96P_THREADS) s_kt[idx] = d_kt96[idx];
  if constexpr (USE_SMEM_MT) {
    for (u32 k = tid; k < 2049u; k += WS96P_THREADS) {
      s_mx0[k] = __ldg(&Mt32[k * 6 + 0]); s_mx1[k] = __ldg(&Mt32[k * 6 + 1]); s_mx2[k] = __ldg(&Mt32[k * 6 + 2]);
      s_my0[k] = __ldg(&Mt32[k * 6 + 3]); s_my1[k] = __ldg(&Mt32[k * 6 + 4]); s_my2[k] = __ldg(&Mt32[k * 6 + 5]);
    }
  }
  const u32 wid  = tid >> 5;
  const u32 lane = tid & 31u;
  const u32 grp  = wid / 3u;
  const u32 gr   = wid % 3u;
  const u32 gid  = blockIdx.x * WS96P_WALK_T + tid;
  const u32 NW   = pr.T * (u32)(2 * B_BANK);
  const u32 steps = pr.iters;
  unsigned *const park_cnt = SERVE_MODE ? (cnt + 1) : (cnt + 2);
  if (steps == 0u) return;
  __syncthreads();

  auto ld_mx = [&](u32 k) -> fe32 {
    if constexpr (USE_SMEM_MT) return {s_mx0[k], s_mx1[k], s_mx2[k]};
    return {__ldg(&Mt32[k * 6 + 0]), __ldg(&Mt32[k * 6 + 1]), __ldg(&Mt32[k * 6 + 2])};
  };
  auto ld_mxy = [&](u32 k, fe32 &mx, fe32 &my) {
    if constexpr (USE_SMEM_MT) {
      mx = {s_mx0[k], s_mx1[k], s_mx2[k]};
      my = {s_my0[k], s_my1[k], s_my2[k]};
    } else {
      mx = {__ldg(&Mt32[k * 6 + 0]), __ldg(&Mt32[k * 6 + 1]), __ldg(&Mt32[k * 6 + 2])};
      my = {__ldg(&Mt32[k * 6 + 3]), __ldg(&Mt32[k * 6 + 4]), __ldg(&Mt32[k * 6 + 5])};
    }
  };
  auto ld_pref = [&](u32 bank, u32 slot) -> fe32 {
    const u32 o = ((bank * SH_PREF + slot) * WS96P_W_WALK + wid) * 32u + lane;
    return {s_p0[o], s_p1[o], s_p2[o]};
  };
  auto st_pref = [&](u32 bank, u32 slot, fe32 v) {
    const u32 o = ((bank * SH_PREF + slot) * WS96P_W_WALK + wid) * 32u + lane;
    s_p0[o] = v.a; s_p1[o] = v.b; s_p2[o] = v.c;
  };
  auto ld_grp = [&](u32 bank, u32 g) -> fe32 {
    const u32 o = (bank * WS96P_N_GRP + g) * 32u + lane;
    return {s_g0[o], s_g1[o], s_g2[o]};
  };
  auto st_grp = [&](u32 bank, u32 g, fe32 v) {
    const u32 o = (bank * WS96P_N_GRP + g) * 32u + lane;
    s_g0[o] = v.a; s_g1[o] = v.b; s_g2[o] = v.c;
  };
  auto ld_comm = [&](u32 slot) -> fe32 {
    const u32 o = slot * 32u + lane;
    return {s_c0[o], s_c1[o], s_c2[o]};
  };
  auto st_comm = [&](u32 slot, fe32 v) {
    const u32 o = slot * 32u + lane;
    s_c0[o] = v.a; s_c1[o] = v.b; s_c2[o] = v.c;
  };

  fe32 pp0 = {1u, 0u, 0u}, pp1 = {1u, 0u, 0u};
  auto publish_acc = [&](u32 bank, fe32 acc) {
    const u32 c0 = grp * 2u;
    if (gr == 0u)      st_grp(bank, grp, acc);
    else if (gr == 1u) st_comm(c0, acc);
    else               st_comm(c0 + 1u, acc);
    d_bar96p(grp + 1u, 96u);
    const fe32 o1 = (gr == 0u) ? ld_comm(c0) : ld_grp(bank, grp);
    const fe32 o2 = (gr == 2u) ? ld_comm(c0) : ld_comm(c0 + 1u);
    const fe32 pp = fmul32_lz(o1, o2);
    d_bar96p(grp + 1u, 96u);
    if (gr == 0u) st_grp(bank, grp, fmul32_lz(acc, pp));
    if (bank) pp1 = pp; else pp0 = pp;
  };
  auto acquire_inv = [&](u32 bank) -> fe32 {
    const fe32 ginv = ld_grp(bank, grp);
    d_bar96p(grp + 1u, 96u);
    return fmul32_lz(ginv, bank ? pp1 : pp0);
  };
  auto invert_bank = [&](u32 bank) {
    const fe32 a0 = ld_grp(bank, 0u), a1 = ld_grp(bank, 1u), a2 = ld_grp(bank, 2u),
               a3 = ld_grp(bank, 3u), a4 = ld_grp(bank, 4u);
    const fe32 p1 = fmul32_lz(a0, a1);
    const fe32 p2 = fmul32_lz(p1, a2);
    const fe32 p3 = fmul32_lz(p2, a3);
    fe32 rinv = kinv96_t(fmul32(p3, a4), s_kt);
    st_grp(bank, 4u, fmul32_lz(rinv, p3)); rinv = fmul32_lz(rinv, a4);
    st_grp(bank, 3u, fmul32_lz(rinv, p2)); rinv = fmul32_lz(rinv, a3);
    st_grp(bank, 2u, fmul32_lz(rinv, p1)); rinv = fmul32_lz(rinv, a2);
    st_grp(bank, 1u, fmul32_lz(rinv, a0)); rinv = fmul32_lz(rinv, a1);
    st_grp(bank, 0u, rinv);
  };

  fe32 lX[2 * B_BANK];
  fe32 lY[GLOBAL_Y ? 1 : (2 * B_BANK)];
  unsigned lM[2 * B_BANK];
  u32 skip_pair = 0u;
  auto ld_y = [&](u32 slot, u32 w) -> fe32 {
    if constexpr (GLOBAL_Y) return ldy32(S, NW, w);
    return lY[slot];
  };
  auto st_y = [&](u32 slot, u32 w, fe32 y) {
    if constexpr (GLOBAL_Y) sty32(S, NW, w, y);
    else lY[slot] = y;
  };

  if (wid < WS96P_W_WALK) {
    #pragma unroll
    for (u32 bank = 0u; bank < 2u; ++bank) {
      fe32 acc = {1u, 0u, 0u};
      #pragma unroll
      for (int i = 0; i < B_BANK; ++i) {
        const u32 slot = bank * (u32)B_BANK + (u32)i;
        const u32 w = slot * pr.T + gid;
        const fe32 x = ldx32(S, NW, w);
        const unsigned off = S[16 * NW + w], len0 = S[17 * NW + w];
        S[17 * NW + w] = len0 & ~0xFFFFu;
        unsigned meta = (len0 & 0xFFFFu) << 16;
        lX[slot] = x; if constexpr (!GLOBAL_Y) lY[slot] = ldy32(S, NW, w);
        fe32 dd = {1u, 0u, 0u};
        if (off >= PARK96) {
          meta |= M96_SPEC;
          skip_pair |= (1u << (bank * 16u + (u32)i));
        } else {
          const unsigned k = (off != 0u) ? ((branchk32(x) + off) & 2047u) : branchk32(x);
          meta |= (off != 0u ? M96_OFFNZ : 0u) | k;
          dd = fsub32(ld_mx(k), x);
          if (__builtin_expect(iszero32(dd), 0)) {
            park32(S, NW, w, meta, park_cnt);
            skip_pair |= (1u << (bank * 16u + (u32)i));
            dd = {1u, 0u, 0u};
          }
        }
        lM[slot] = meta;
        if (i > 0) st_pref(bank, (u32)(i - 1), acc);
        acc = (i == 0) ? dd : fmul32_lz(acc, dd);
      }
      publish_acc(bank, acc);
    }
  }
  __syncthreads();
  if (wid == WS96P_W_WALK) invert_bank(0u);
  if (tid == 0u) s_stop = 0;
  __syncthreads();

  auto run_bank = [&](auto cur_c, bool need_fwd) {
    constexpr u32 cur = decltype(cur_c)::value;
    if (wid < WS96P_W_WALK) {
      fe32 inv = acquire_inv(cur);
      fe32 next_acc = {1u, 0u, 0u};
      #pragma unroll
      for (int i = B_BANK - 1; i >= 0; --i) {
        const u32 slot = cur * (u32)B_BANK + (u32)i;
        const u32 sbit = 1u << (cur * 16u + (u32)i);
        const bool was_skip = (skip_pair & sbit) != 0u;
        const fe32 di = (i > 0) ? fmul32_lz(inv, ld_pref(cur, (u32)(i - 1))) : inv;
        fe32 ndx = {1u, 0u, 0u};
        bool now_skip = was_skip;
        if (!was_skip) {
          const u32 w = slot * pr.T + gid;
          unsigned m = lM[slot];
          const unsigned k = m & M96_KMASK;
          const fe32 x = lX[slot], y = ld_y(slot, w);
          fe32 mx, my;
          ld_mxy(k, mx, my);
          const fe32 dd = fsub32(mx, x);
          if (i > 0) inv = fmul32_lz(inv, dd);
          const fe32 lam = fmul32(fsub32(my, y), di);
          const fe32 x3 = fsub32(fsub32(fsqr32(lam), x), mx);
          const unsigned nk = branchk32(x3);
          if (__builtin_expect(nk == k, 0)) {
            const unsigned off = S[16 * NW + w] + 1u;
            if (off >= 2048u) {
              park32(S, NW, w, m, park_cnt);
              lM[slot] = m;
              now_skip = true;
            } else {
              S[16 * NW + w] = off;
              const unsigned nk2 = (branchk32(x) + off) & 2047u;
              m = (m & 0xFFFF0000u) | M96_OFFNZ | nk2;
              lM[slot] = m;
              if (need_fwd) {
                ndx = fsub32(ld_mx(nk2), x);
                if (__builtin_expect(iszero32(ndx), 0)) {
                  park32(S, NW, w, m, park_cnt);
                  lM[slot] = m;
                  now_skip = true; ndx = {1u, 0u, 0u};
                }
              }
            }
          } else {
            fe32 y3 = fsub32(fmul32(lam, fsub32(x, x3)), y);
            if (gthalf32(y3)) {
              u32 na, nb, nc;
              asm("sub.cc.u32  %0, %3, %6;\n\t"
                  "subc.cc.u32 %1, %4, %7;\n\t"
                  "subc.u32    %2, %5, %8;"
                  : "=&r"(na), "=&r"(nb), "=&r"(nc)
                  : "r"(P96_0), "r"(P96_1), "r"(P96_2), "r"(y3.a), "r"(y3.b), "r"(y3.c));
              y3 = {na, nb, nc};
            }
            lX[slot] = x3; st_y(slot, w, y3);
            if (__builtin_expect((x3.a & pr.dpmask) == 0u, 0)) {
              if constexpr (SERVE_MODE) {
                const u64 key = (u64)x3.b | ((u64)x3.c << 32);
                const uint32_t b = (uint32_t)(key >> (64 - BB));
                const uint32_t mid = (uint32_t)(key >> (64 - BB - 32));
                uint32_t lo = __ldg(&toff_d[b]), hi = __ldg(&toff_d[b + 1u]), end = hi;
                while (lo < hi) {
                  const uint32_t mid_i = lo + ((hi - lo) >> 1);
                  if ((uint32_t)(__ldg(&tent_d[mid_i]) >> 32) < mid) lo = mid_i + 1u;
                  else hi = mid_i;
                }
                for (uint32_t pos = lo; pos < end; pos++) {
                  const u64 e = __ldg(&tent_d[pos]);
                  if ((uint32_t)(e >> 32) != mid) break;
                  const unsigned idx = atomicAdd(cnt, 1u);
                  if (idx < pr.cap) {
                    const fe x24 = fe32_to_fe24(x3);
                    hits_serve[idx] = {x24.a, x24.b, x24.c, x24.d, w + woff, S[18 * NW + w], (unsigned)e};
                  }
                }
              } else {
                emit32(cnt, out_build, pr.cap, x3, w, S[18 * NW + w]);
              }
              park32(S, NW, w, m, park_cnt);
              lM[slot] = m;
              now_skip = true;
            } else {
              unsigned len_lo = (m >> 16) + 1u;
              unsigned len_hi = 0u;
              if (__builtin_expect(len_lo >= 0x10000u, 0)) {
                len_hi = S[17 * NW + w] + 0x10000u; S[17 * NW + w] = len_hi; len_lo = 0u;
              }
              m = (len_lo << 16) | nk;
              if (__builtin_expect((lM[slot] & M96_OFFNZ) != 0u, 0)) S[16 * NW + w] = 0u;
              const unsigned ph = len_lo & (CYC_PERIOD - 1u);
              if (__builtin_expect(ph == 0u || ph == CYC_LAG, 0)) {
                if (ph == 0u) S[19 * NW + w] = x3.a;
                else if (S[19 * NW + w] == x3.a) {
                  if constexpr (!SERVE_MODE) atomicAdd(cnt + 1, 1u);
                  park32(S, NW, w, m, park_cnt);
                  now_skip = true;
                }
              }
              if (!now_skip && __builtin_expect((len_lo == 0u || len_lo == ((pr.maxlen + 1u) & 0xFFFFu) || pr.maxlen < 0x10000u), 0)) {
                const unsigned tot_len = (len_hi ? len_hi : S[17 * NW + w]) + len_lo;
                if (tot_len > pr.maxlen) {
                  park32(S, NW, w, m, park_cnt);
                  now_skip = true;
                }
              }
              lM[slot] = m;
              if (!now_skip && need_fwd) {
                ndx = fsub32(ld_mx(nk), x3);
                if (__builtin_expect(iszero32(ndx), 0)) {
                  park32(S, NW, w, m, park_cnt);
                  lM[slot] = m;
                  now_skip = true; ndx = {1u, 0u, 0u};
                }
              }
            }
          }
        }
        if (now_skip) skip_pair |= sbit; else skip_pair &= ~sbit;
        if (need_fwd) {
          if (i > 0) st_pref(cur, (u32)(i - 1), ndx);
          else next_acc = ndx;
        }
      }
      if (need_fwd) {
        fe32 acc = next_acc;
        #pragma unroll
        for (int i = 1; i < B_BANK; ++i) {
          const fe32 ndx = ld_pref(cur, (u32)(i - 1));
          st_pref(cur, (u32)(i - 1), acc);
          acc = fmul32_lz(acc, ndx);
        }
        publish_acc(cur, acc);
      }
    } else {
      if (need_fwd || cur == 0u) invert_bank(cur ^ 1u);
    }
  };

  for (u32 it = 0u; it < steps; ++it) {
    if constexpr (SERVE_MODE) {
      if ((it & 15u) == 0u && s_stop) break;
    }
    const bool need_fwd = (it + 1u < steps);
    run_bank(Ws96Tag<0u>{}, need_fwd);
    __syncthreads();
    run_bank(Ws96Tag<1u>{}, need_fwd);
    if constexpr (SERVE_MODE) {
      if ((it & 15u) == 15u && tid == 0u) s_stop = (*cnt != 0u);
    }
    __syncthreads();
  }

  if (wid < WS96P_W_WALK) {
    #pragma unroll
    for (u32 slot = 0u; slot < (u32)(2 * B_BANK); ++slot) {
      if ((lM[slot] & M96_SPEC) != 0u) continue;
      const u32 w = slot * pr.T + gid;
      stx32(S, NW, w, lX[slot]); if constexpr (!GLOBAL_Y) sty32(S, NW, w, lY[slot]);
      S[17 * NW + w] |= (lM[slot] >> 16);
    }
  }
}

__global__ void ftest_block_inv96(const unsigned*in, unsigned*out, int n){
  __shared__ u32 s_kt[101 * 3];
  const unsigned tid = threadIdx.x;
  for(unsigned idx=tid; idx<101u*3u; idx+=128u) s_kt[idx] = d_kt96[idx];
  __syncthreads();
  int i = (int)(blockIdx.x * 128u + tid);
  fe32 v = (i < n) ? fe24_to_fe32({in[i*12],in[i*12+1],in[i*12+2],in[i*12+3]}) : fe32{1u,0u,0u};
  fe32 inv = block_inv96(v, s_kt);
  if(i < n){
    fe r = fe32_to_fe24(inv);
    out[i*4]=r.a; out[i*4+1]=r.b; out[i*4+2]=r.c; out[i*4+3]=r.d;
  }
}
#endif

// ================= CUDA host plumbing =================
#define CK(e) do{ cudaError_t _e=(e); if(_e!=cudaSuccess){ fprintf(stderr,"CUDA %s @%d: %s\n",#e,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)
struct { unsigned T,W,NW,iters,cap; unsigned *dS,*dP,*dM,*dM32,*dC,*dO; unsigned *hS,*hO; } g;
static void pack_mt32(unsigned *Mt32){
  auto to32 = [](u128 v, unsigned *o){ o[0]=(unsigned)v; o[1]=(unsigned)(v>>32); o[2]=(unsigned)(v>>64); };
  for(int k=0;k<R;k++){ to32(Mx[k],Mt32+k*6); to32(My[k],Mt32+k*6+3); }
  to32(Dpt_x,Mt32+R*6); to32(Dpt_y,Mt32+R*6+3);
}
static void gpu_init(unsigned T, unsigned W, unsigned iters, int dev){
  CK(cudaSetDevice(dev)); g.T=T; g.W=W; g.NW=T*W; g.iters=iters; g.cap=1u<<20;
  CK(cudaMalloc(&g.dS,(size_t)g.NW*NARR*4)); CK(cudaMalloc(&g.dP,(size_t)g.NW*4*4));
  CK(cudaMalloc(&g.dM,(R+1)*8*4)); CK(cudaMalloc(&g.dM32,(R+1)*6*4)); CK(cudaMalloc(&g.dC,12)); CK(cudaMalloc(&g.dO,(size_t)g.cap*6*4));   // dC: [0]=records, [1]=cycle abandons, [2]=parked
  g.hS=(unsigned*)malloc((size_t)g.NW*NARR*4); g.hO=(unsigned*)malloc((size_t)g.cap*6*4);
  unsigned *Mt=(unsigned*)malloc((R+1)*8*4);
  for(int k=0;k<R;k++){ tolimbs(Mx[k],Mt+k*8); tolimbs(My[k],Mt+k*8+4); }
  tolimbs(Dpt_x,Mt+R*8); tolimbs(Dpt_y,Mt+R*8+4);
  CK(cudaMemcpy(g.dM,Mt,(R+1)*8*4,cudaMemcpyHostToDevice)); free(Mt);
  unsigned *Mt32=(unsigned*)malloc((R+1)*6*4); pack_mt32(Mt32);
  CK(cudaMemcpy(g.dM32,Mt32,(R+1)*6*4,cudaMemcpyHostToDevice)); free(Mt32);
}
// restart cap passed to the kernel. build MUST keep JMAX (j is packed into the
// 8-bit id field); serve raises it (q_scalar() takes the full j, nothing stored)
// or every walker dies after 256 trails and serve spins to the 20h timeout. 
static unsigned g_jmax = JMAX;
static void set_walk(uint32_t w, pt S){
  unsigned *St=g.hS, NW=g.NW, l[4];
  if(S.inf){ St[16*NW+w]=DEAD; return; }   // degenerate start -> mark DEAD, don't walk garbage
  pt Nx=add(S,(pt){Dpt_x,Dpt_y,0});
  u128 y = S.y>HALFP? P-S.y : S.y;
  tolimbs(S.x,l); for(int i=0;i<4;i++) St[i*NW+w]=l[i];
  tolimbs(y,l);   for(int i=0;i<4;i++) St[(4+i)*NW+w]=l[i];
  tolimbs(Nx.x,l);for(int i=0;i<4;i++) St[(8+i)*NW+w]=l[i];
  tolimbs(Nx.y,l);for(int i=0;i<4;i++) St[(12+i)*NW+w]=l[i];
  St[16*NW+w]=0; St[17*NW+w]=0; St[18*NW+w]=0; St[19*NW+w]=cyc_tag(S.x);   // OFF, LEN, J, CYC
}
static void init_walks(u128 base, int withQ){
  pt cur = mul(base,G); if(withQ) cur=add(cur,Q); pt step=mul(GAMMA,G);
  for(uint32_t w=0; w<g.NW; w++){ set_walk(w,cur); cur=add(cur,step); }
  CK(cudaMemcpy(g.dS,g.hS,(size_t)g.NW*NARR*4,cudaMemcpyHostToDevice));
}
static void ws96p_ensure_attr_build() {
  static std::mutex mu;
  static bool done[64] = {};
  int dev = 0; CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(mu);
  if (dev < 0 || dev >= 64 || !done[dev]) {
    CK(cudaFuncSetAttribute(k_pwalk96_ws<4, 1, 0, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<4, 1>()));
    if (dev >= 0 && dev < 64) done[dev] = true;
  }
}
static void ws96p_ensure_attr_serve() {
  static std::mutex mu;
  static bool done[64] = {};
  int dev = 0; CK(cudaGetDevice(&dev));
  std::lock_guard<std::mutex> lk(mu);
  if (dev < 0 || dev >= 64 || !done[dev]) {
    CK(cudaFuncSetAttribute(k_pwalk96_ws<4, 1, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<4, 1>()));
    if (dev >= 0 && dev < 64) done[dev] = true;
  }
}

static uint32_t gpu_run(void){
  CK(cudaMemset(g.dC,0,12));
  Params pr={g.T,g.W,g.iters,(unsigned)dpmask,MAXLEN,g.cap,g_jmax};
  int used_fast = 0;
#ifndef PRE96_NO_FE32
  const bool use_ws = !getenv("PRE96_LEGACY") &&
                      (!getenv("PRE96_WS") || atoi(getenv("PRE96_WS")) != 0) &&
                      (g.T % WS96P_WALK_T == 0u) && (g.W == 8u);
  if(use_ws){
    used_fast = 1;
    ws96p_ensure_attr_build();
    k_pwalk96_ws<4, 1, 0, 0><<<g.T / WS96P_WALK_T, WS96P_THREADS, ws96p_smem_bytes<4, 1>()>>>(g.dS, g.dM32, nullptr, nullptr, g.dC, g.dO, nullptr, pr, 0u);
  } else if(!getenv("PRE96_LEGACY") && (g.T % 128u == 0u) && (g.W == 4u || g.W == 8u)){
    used_fast = 1;
    static std::mutex carve_mu;
    static bool carve_done[64] = {};
    int cdev = 0; CK(cudaGetDevice(&cdev));
    {
      std::lock_guard<std::mutex> lk(carve_mu);
      if(cdev < 0 || cdev >= 64 || !carve_done[cdev]){
        int cv = getenv("PRE96_CARVE") ? atoi(getenv("PRE96_CARVE")) : 50;
        CK(cudaFuncSetAttribute(pwalk32<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cv));
        CK(cudaFuncSetAttribute(k_serve96_32<4, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, cv));
        if(cdev >= 0 && cdev < 64) carve_done[cdev] = true;
      }
    }
    unsigned grid = g.T / 128u;
    if(g.W == 4u) pwalk32<4, 4><<<grid,128>>>(g.dS,g.dM32,g.dC,g.dO,pr);
    else          pwalk32<8, 2><<<grid,128>>>(g.dS,g.dM32,g.dC,g.dO,pr);
  } else
#endif
  {
    int blk=64, grid=(g.T+blk-1)/blk;
    pwalk<<<grid,blk>>>(g.dS,g.dP,g.dM,g.dC,g.dO,pr);
  }
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  uint32_t c[3]; CK(cudaMemcpy(c,g.dC,12,cudaMemcpyDeviceToHost)); uint32_t n=c[0]; cyc_total+=c[1];
#ifndef PRE96_NO_FE32
  if(used_fast && c[2]){
    k_restart32<<<(g.NW+127u)/128u,128u>>>(g.dS,g.dM32,g.NW,g_jmax);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  }
#endif
  if(n>g.cap){ fprintf(stderr,"record overflow\n"); n=g.cap; }
  if(n) CK(cudaMemcpy(g.hO,g.dO,(size_t)n*6*4,cudaMemcpyDeviceToHost));
  return n;
}
static uint32_t live_walks(void){
  CK(cudaMemcpy(g.hS+16*g.NW, g.dS+16*g.NW, (size_t)g.NW*4, cudaMemcpyDeviceToHost));
  uint32_t n=0; for(uint32_t w=0;w<g.NW;w++) if(g.hS[16*g.NW+w]!=DEAD) n++; return n;
}


static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9; }

int main(int argc, char**argv){
  setvbuf(stderr,NULL,_IOLBF,0);
  if(argc<2){ fprintf(stderr,"see source header for usage\n"); return 1; }
  const char*mode=argv[1]; setup_curve();
  if(!mul(N,G).inf){ fprintf(stderr,"bad curve\n"); return 1; }

  if(!strcmp(mode,"fieldtest")){     // device field vs CPU reference
    gpu_init(256,1,1,argc>2?atoi(argv[2]):0);
    const int n=1<<16; unsigned *in,*out; CK(cudaMallocManaged(&in,n*12*4)); CK(cudaMallocManaged(&out,n*48*4));
    u64 st=777; u128 *va=(u128*)malloc(n*16),*vb=(u128*)malloc(n*16),*vl=(u128*)malloc(n*16);
    // Worst-case lazy limbs: limb1 at its bound 2^24+127, and limb1 exactly at the 2^24 carry boundary. The first
    // row is every limb maximal, whose value exceeds 2^96 and forces fcanon's fold. These cannot be produced by
    // tolimbs (which is canonical by construction), so they are written straight into the limb slots.
    static const unsigned LZ[6][4] = {
      {0xFFFFFFu, 0x100007Fu, 0xFFFFFFu, 0xFFFFFFu},
      {0u,        0x100007Fu, 0u,        0xFFFFFFu},
      {0xFFFFFFu, 0x100007Fu, 0u,        0u       },
      {1u,        0x100007Fu, 0xFFFFFFu, 0u       },
      {0xFFFFEFu, 0x100007Fu, 0xFFFFFFu, 0xFFFFFFu},
      {0u,        0x1000000u, 0u,        0u       },
    };
    for(int i=0;i<n;i++){ va[i]=((((u128)splitmix_r(&st))<<64)|splitmix_r(&st))%P; vb[i]=((((u128)splitmix_r(&st))<<64)|splitmix_r(&st))%P;
      if(i<6){ u128 e[6]={0,1,2,P-1,P-2,(P-1)/2}; va[i]=e[i]; vb[i]=e[(i+3)%6]; } if(!va[i]) va[i]=1;
      tolimbs(va[i],in+i*12); tolimbs(vb[i],in+i*12+4);
      unsigned*L=in+i*12+8;
      if(i<6){ for(int j=0;j<4;j++) L[j]=LZ[i][j]; }
      else { tolimbs(va[i],L); L[1]=(L[1]&0xFFFFFFu)+(unsigned)(i&127); }   // limb1 <= 2^24+127: still lazy-legal
      vl[i]=fromlimbs(L[0],L[1],L[2],L[3])%P;
      if(!vl[i]){ for(int j=0;j<4;j++) L[j]=LZ[0][j]; vl[i]=fromlimbs(L[0],L[1],L[2],L[3])%P; } }   // finv_l needs nonzero
    ftest<<<(n+255)/256,256>>>(in,out,n); CK(cudaDeviceSynchronize());
    int bad=0; for(int i=0;i<n;i++){ u128 ab=mulm(va[i],vb[i]);
      u128 ex[12]={ab,addm(va[i],vb[i]),subm(va[i],vb[i]),invm(va[i]),mulm(ab,ab),invm(va[i]),
                   mulm(ab,vb[i]),
                   vl[i],mulm(vl[i],vb[i]),mulm(vl[i],vl[i]),mulm(vl[i],vl[i]),invm(vl[i])};
      for(int j=0;j<12;j++) if(fromlimbs(out[i*48+j*4],out[i*48+j*4+1],out[i*48+j*4+2],out[i*48+j*4+3])!=ex[j]) bad++; }
#ifndef PRE96_NO_FE32
    // Verify 128-thread cooperative block_inv96 including explicit zeros (prevents kinv96(0) hang)
    unsigned *bi_out; CK(cudaMallocManaged(&bi_out, n*4*4));
    in[0]=in[1]=in[2]=in[3]=0u; va[0]=0;
    in[129*12]=in[129*12+1]=in[129*12+2]=in[129*12+3]=0u; va[129]=0;
    ftest_block_inv96<<<(n+127)/128,128>>>(in,bi_out,n); CK(cudaDeviceSynchronize());
    int bi_bad=0;
    for(int i=0;i<n;i++){
      u128 exi = va[i] ? invm(va[i]) : 0;
      u128 got = fromlimbs(bi_out[i*4],bi_out[i*4+1],bi_out[i*4+2],bi_out[i*4+3]);
      if(got != exi) bi_bad++;
    }
    printf("fieldtest block_inv96: %d mismatches -> %s\n", bi_bad, bi_bad?"BROKEN":"ok");
    bad += bi_bad;
#endif
    printf("fieldtest: %d mismatches -> %s\n",bad,bad?"BROKEN":"ok"); return bad!=0;
  }

  if(!strcmp(mode,"bench")){
    int dev=argc>2?atoi(argv[2]):0;
    unsigned W=argc>3?(unsigned)atoi(argv[3]):4u;
    if(W!=4u && W!=8u) W=4u;
    unsigned T = 65536u, iters = 128u;
    dpmask = (1u<<20)-1u;
    gpu_init(T,W,iters,dev);
    auto run_b = [&](const char *label, int fast){
      init_walks(alpha_s(7),0);
      Params pr={g.T,g.W,g.iters,(unsigned)dpmask,MAXLEN,g.cap,0xFFFFFFFFu};
      auto launch = [&](){
        CK(cudaMemset(g.dC,0,12));
#ifndef PRE96_NO_FE32
        if(fast){
          if(g.W==4u) pwalk32<4, 4><<<g.T/128u,128>>>(g.dS,g.dM32,g.dC,g.dO,pr);
          else        pwalk32<8, 2><<<g.T/128u,128>>>(g.dS,g.dM32,g.dC,g.dO,pr);
          return;
        }
#endif
        pwalk<<<(g.T+63)/64,64>>>(g.dS,g.dP,g.dM,g.dC,g.dO,pr);
      };
      launch(); CK(cudaDeviceSynchronize());
      double t0=now();
      const int reps=4;
      for(int r=0;r<reps;r++) launch();
      CK(cudaDeviceSynchronize());
      double dt=now()-t0;
      double steps=(double)reps*(double)g.NW*(double)g.iters;
      printf("bench %-22s T=%u W=%u NW=%u iters=%u: %.3f Gsteps/s (%.3fs)\n",
             label,g.T,g.W,g.NW,g.iters,steps/dt/1e9,dt);
    };
    run_b("legacy_4x24", 0);
#ifndef PRE96_NO_FE32
    run_b("fe32_block_inv96", 1);
    if(getenv("PRE96_WS") && atoi(getenv("PRE96_WS")) != 0){
      unsigned wsT = getenv("PRE96_T") ? (unsigned)atoi(getenv("PRE96_T")) : 81600u;
      unsigned wsW = getenv("PRE96_W") ? (unsigned)atoi(getenv("PRE96_W")) : 8u;
      int smem_mt = getenv("PRE96_WS_SMEM_MT") ? atoi(getenv("PRE96_WS_SMEM_MT")) : 1;
      if(wsT % WS96P_WALK_T == 0u && (wsW == 4u || wsW == 6u || wsW == 8u)){
        gpu_init(wsT, wsW, iters, dev);
        init_walks(alpha_s(7), 0);
        Params pr={g.T,g.W,g.iters,(unsigned)dpmask,MAXLEN,g.cap,0xFFFFFFFFu};
        auto launch_ws = [&](){
          CK(cudaMemset(g.dC,0,12));
          if(wsW == 4u){
            CK(cudaFuncSetAttribute(k_pwalk96_ws<2,1,0,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<2,1>()));
            k_pwalk96_ws<2,1,0,0><<<g.T/WS96P_WALK_T,WS96P_THREADS,ws96p_smem_bytes<2,1>()>>>(g.dS,g.dM32,nullptr,nullptr,g.dC,g.dO,nullptr,pr,0u);
          } else if(wsW == 6u){
            CK(cudaFuncSetAttribute(k_pwalk96_ws<3,1,0,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<3,1>()));
            k_pwalk96_ws<3,1,0,0><<<g.T/WS96P_WALK_T,WS96P_THREADS,ws96p_smem_bytes<3,1>()>>>(g.dS,g.dM32,nullptr,nullptr,g.dC,g.dO,nullptr,pr,0u);
          } else {
            if(smem_mt){
              CK(cudaFuncSetAttribute(k_pwalk96_ws<4,1,0,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<4,1>()));
              k_pwalk96_ws<4,1,0,0><<<g.T/WS96P_WALK_T,WS96P_THREADS,ws96p_smem_bytes<4,1>()>>>(g.dS,g.dM32,nullptr,nullptr,g.dC,g.dO,nullptr,pr,0u);
            } else {
              CK(cudaFuncSetAttribute(k_pwalk96_ws<4,0,0,0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ws96p_smem_bytes<4,0>()));
              k_pwalk96_ws<4,0,0,0><<<g.T/WS96P_WALK_T,WS96P_THREADS,ws96p_smem_bytes<4,0>()>>>(g.dS,g.dM32,nullptr,nullptr,g.dC,g.dO,nullptr,pr,0u);
            }
          }
        };
        launch_ws(); CK(cudaDeviceSynchronize());
        double t0=now();
        const int reps=4;
        for(int r=0;r<reps;r++) launch_ws();
        CK(cudaDeviceSynchronize());
        double dt=now()-t0;
        double steps=(double)reps*(double)g.NW*(double)g.iters;
        printf("bench %-22s T=%u W=%u NW=%u iters=%u: %.3f Gsteps/s (%.3fs)\n",
               smem_mt?"fe32_ws_smem_mt":"fe32_ws_l1_mt",g.T,g.W,g.NW,g.iters,steps/dt/1e9,dt);
      }
    }
#endif
    return 0;
  }

  if(!strcmp(mode,"selftest")){
    dpmask=(1u<<8)-1;
    unsigned stT = getenv("PRE_T") ? (unsigned)atoi(getenv("PRE_T")) : 1024u;
    unsigned stW = getenv("PRE_W") ? (unsigned)atoi(getenv("PRE_W")) : 8u;
    gpu_init(stT,stW,32,argc>2?atoi(argv[2]):0); init_walks(alpha_s(15),0);
    int ok=0, bad=0, tot=0;
    for(int d=0; d<8; d++){ uint32_t n=gpu_run();
      for(uint32_t i=0;i<n && tot<2000;i++,tot++){ uint32_t w=g.hO[i*6+4], j=g.hO[i*6+5]; u128 x=fromlimbs(g.hO[i*6],g.hO[i*6+1],g.hO[i*6+2],g.hO[i*6+3]);
        u128 a=addn(addn(alpha_s(15),mulnn(GAMMA,w)),mulnn(DELTA,j)), xo,ao,bo;
        if(replay(a,0,&xo,&ao,&bo) && xo==x && mul(ao,G).x==x) ok++; else bad++; } }
    printf("selftest: %d trails replayed OK, %d bad\n",ok,bad); return bad!=0||ok==0;
  }

  if(!strcmp(mode,"build")){
    if(argc<4){ fprintf(stderr,"usage: pre96 build <out.raw> <sess.state> [log2_target] [dev]\n"); return 1; }
    const char*raw=argv[2], *sessf=argv[3]; int lt=argc>4?atoi(argv[4]):31; int dev=argc>5?atoi(argv[5]):0; u64 target=1ULL<<lt;   // default 31; 2^32 overflows the u32 bucket-offset format
    FILE*rf=fopen(raw,"ab"); if(!rf){ perror(raw); return 1; } fseek(rf,0,SEEK_END); long fb=ftell(rf);
    if(fb%16){ fprintf(stderr,"raw file %s is %ld bytes, not a multiple of 16 -- a crash/ENOSPC left a partial record; truncate it before appending\n",raw,fb); fclose(rf); return 1; }   // 
    u64 have=(u64)fb/16;
    unsigned bT=getenv("PRE_T")?atoi(getenv("PRE_T")):262144, bW=getenv("PRE_W")?atoi(getenv("PRE_W")):8, bIt=getenv("PRE_IT")?atoi(getenv("PRE_IT")):128;
    gpu_init(bT,bW,bIt,dev); signal(SIGPIPE,SIG_IGN);   // NW=bT*bW must be <= 2^21 (ID_W field); default uses fast fe32 pwalk32<8,2> (NW=2^21)
    const bool b_ws = (!getenv("PRE96_WS") || atoi(getenv("PRE96_WS")) != 0) && (bT%WS96P_WALK_T==0u) && (bW==8u);
    if(!getenv("PRE96_LEGACY") && !b_ws && (bT%128u!=0u || (bW!=4u && bW!=8u)))
      fprintf(stderr,"pre96: WARNING: T=%u W=%u falls back to legacy 4x24 kernel (use W=8 & T%%480==0 for WS, or W=4|8 & T%%128==0 for fe32)\n",bT,bW);
    if(g.NW > (1u<<WBITS)){ fprintf(stderr,"NW=%u exceeds 2^WBITS=%u; w would overflow the id -- reduce PRE_T*PRE_W\n",g.NW,1u<<WBITS); fclose(rf); return 1; }   // 
    double t0=now(), last=t0; u64 steps=0, rec0=have; int checked=0;
    while(have<target){
      uint32_t s=0; FILE*sf=fopen(sessf,"r"); if(sf){ if(fscanf(sf,"%u",&s)!=1) s=0; fclose(sf); }
      unsigned send=getenv("PRE_SEND")?(unsigned)atoi(getenv("PRE_SEND")):SMAX; if(s>=send||s>=SMAX){ fprintf(stderr,"session range done (s=%u, end=%u)\n",s,send<SMAX?send:SMAX); break; }
      sf=fopen(sessf,"w");
      if(!sf){ perror(sessf); fclose(rf); return 2; }
      {
        int werr = (fprintf(sf,"%u\n",s+1)<0);
        int saved = errno;
        int cerr = (fclose(sf)!=0);
        if(werr || cerr){
          if(!werr) saved = errno;
          errno = saved;
          perror(sessf); fclose(rf); return 2;
        }
      }
      init_walks(alpha_s(s),0);
      fprintf(stderr,"session %u: %u walks, %llu/%llu so far\n",s,g.NW,(unsigned long long)have,(unsigned long long)target);
      for(;have<target;){
        uint32_t n=gpu_run(); steps += (u64)g.NW*g.iters;
        for(uint32_t i=0;i<n && have<target;i++){ uint32_t w=g.hO[i*6+4], j=g.hO[i*6+5]; u128 x=fromlimbs(g.hO[i*6],g.hO[i*6+1],g.hO[i*6+2],g.hO[i*6+3]);
          struct { u64 key; uint32_t id, pad; } r = { (u64)(x>>32), ID_ENC(s,w,j), 0 };
          if(checked<16 || (have&0xFFFFF)==0){ u128 xo,ao,bo; if(!replay(table_scalar(r.id),0,&xo,&ao,&bo)||xo!=x){ fprintf(stderr,"REPLAY MISMATCH id=%08x\n",r.id); return 2; } checked++; }
          if(fwrite(&r,16,1,rf)!=1){ perror("fwrite raw (disk full?)"); fclose(rf); return 2; } have++; }   // 
        if(now()-last>(getenv("PRE_LOG")?atof(getenv("PRE_LOG")):60)){ last=now(); fflush(rf); uint32_t lw=live_walks();   // honor PRE_LOG like pre96.m
          fprintf(stderr,"%7.0fs  %.3fe12 steps  %.0fM/s  %llu entries (+%.0f/s)  live %u  cyc %llu\n",now()-t0,steps/1e12,steps/(now()-t0)/1e6,
            (unsigned long long)have,(have-rec0)/(now()-t0),lw,(unsigned long long)cyc_total); if(lw<g.NW/20) break; }
      }
      fflush(rf);
    }
    fclose(rf); fprintf(stderr,"build reached %llu entries\n",(unsigned long long)have); return 0;
  }

  if(!strcmp(mode,"finalize")){
    if(argc!=4){ fprintf(stderr,"usage: pre96 finalize <in.raw> <out.bin> (single raw input file)\n"); return 1; }
    return pre96_finalize(argv[2], argv[3]);
  }

  if(!strcmp(mode,"mkq")){
    if(argc<3){ fprintf(stderr,"usage: pre96 mkq <table.bin>\n"); return 1; }
    if(!load_table(argv[2])){ fprintf(stderr,"bad table\n"); return 1; }
    u64 e=tent[tn/2]; u128 s=table_scalar((uint32_t)e), d=subn(s,BETA); pt Qp=mul(d,G);
    phex(stdout,Qp.x); printf(" "); phex(stdout,Qp.y); printf(" "); phex(stdout,d); printf("\n"); return 0;
  }

  if(!strcmp(mode,"serve")){
    if(argc<3){ fprintf(stderr,"usage: pre96 serve <table.bin> [--devs D,...] [--T T] [--W W]\n"); return 1; }
    std::vector<int> devs;
    uint32_t T=130560, W=8;   // NW=1,044,480; T%128==0 & W==8 activates fast fe32 k_serve96_32<8,2>
    for(int i=3;i<argc;i++){
      if(!strcmp(argv[i],"--devs") && i+1<argc){
        char *s=strdup(argv[++i]);
        for(char *p=strtok(s,","); p; p=strtok(NULL,",")) devs.push_back(atoi(p));
        free(s);
      } else if(!strcmp(argv[i],"--T") && i+1<argc) T=(uint32_t)atoi(argv[++i]);
      else if(!strcmp(argv[i],"--W") && i+1<argc) W=(uint32_t)atoi(argv[++i]);
      else if(i==3 && argv[i][0]!='-') T=(uint32_t)atoi(argv[i]);
      else if(i==4 && argv[i][0]!='-') W=(uint32_t)atoi(argv[i]);
      else if(i==5 && argv[i][0]!='-') devs.push_back(atoi(argv[i]));
    }
    if(W>32) W=32;
    if(devs.empty()) devs.push_back(0);
    const bool s_ws = (!getenv("PRE96_WS") || atoi(getenv("PRE96_WS")) != 0) && (T%WS96P_WALK_T==0u) && (W==8u);
    if(!getenv("PRE96_LEGACY") && !s_ws && (T%128u!=0u || (W!=4u && W!=8u)))
      fprintf(stderr,"pre96: WARNING: T=%u W=%u falls back to legacy 4x24 kernel (use W=8 & T%%480==0 for WS, or W=4|8 & T%%128==0 for fe32)\n",T,W);
    double t0=now(); if(!load_table(argv[2])){ fprintf(stderr,"cannot load %s\n",argv[2]); return 1; }
    fprintf(stderr,"pre96: loaded %llu entries in %.1fs (%zu GPUs, T=%u W=%u)\n",(unsigned long long)tn,now()-t0,devs.size(),T,W);

    unsigned *hMt=(unsigned*)malloc((R+1)*8*4);
    for(int k=0;k<R;k++){ tolimbs(Mx[k],hMt+k*8); tolimbs(My[k],hMt+k*8+4); }
    tolimbs(Dpt_x,hMt+R*8); tolimbs(Dpt_y,hMt+R*8+4);
    unsigned *hMt32=(unsigned*)malloc((R+1)*6*4); pack_mt32(hMt32);

    struct Dev96 { int dev; unsigned T,W,NW,woff; unsigned *dB,*dS,*dP,*dM,*dM32,*dHitCnt; uint32_t *dToff; u64 *dTent; Hit96 *dHits,*hHits; };
    std::vector<Dev96> ctxs(devs.size());
    std::vector<std::thread> ith;
    for(size_t i=0;i<devs.size();i++){
      ith.emplace_back([&,i](){
        Dev96 &c=ctxs[i]; c.dev=devs[i]; c.T=T; c.W=W; c.NW=T*W; c.woff=(unsigned)(i*T*W);
        CK(cudaSetDevice(c.dev));
        CK(cudaMalloc(&c.dM,(R+1)*8*4)); CK(cudaMemcpy(c.dM,hMt,(R+1)*8*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dM32,(R+1)*6*4)); CK(cudaMemcpy(c.dM32,hMt32,(R+1)*6*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dToff,(((size_t)1<<BB)+1)*4)); CK(cudaMemcpy(c.dToff,toff,(((size_t)1<<BB)+1)*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dTent,tn*8)); CK(cudaMemcpy(c.dTent,tent,tn*8,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dB,(size_t)c.NW*8*4)); CK(cudaMalloc(&c.dS,(size_t)c.NW*NARR*4)); CK(cudaMalloc(&c.dP,(size_t)c.NW*4*4));
        CK(cudaMalloc(&c.dHitCnt,8)); CK(cudaMalloc(&c.dHits,1024*sizeof(Hit96))); CK(cudaMallocHost(&c.hHits,1024*sizeof(Hit96)));
        unsigned *hB=(unsigned*)malloc((size_t)c.NW*8*4);
        u128 base=addn(BETA,mulnn(GAMMA,c.woff)); pt cur=mul(base,G), step=mul(GAMMA,G);
        for(unsigned w=0;w<c.NW;w++){
          unsigned lx[4],ly[4]; tolimbs(cur.x,lx); tolimbs(cur.y,ly);
          for(int j=0;j<4;j++){ hB[j*c.NW+w]=lx[j]; hB[(4+j)*c.NW+w]=ly[j]; }
          cur=add(cur,step);
        }
        CK(cudaMemcpy(c.dB,hB,(size_t)c.NW*8*4,cudaMemcpyHostToDevice)); free(hB);
      });
    }
    for(auto &th:ith) th.join();
    free(hMt); free(hMt32);
    fprintf(stderr,"pre96: %zu GPUs pre-warmed in %.1fs\n",devs.size(),now()-t0);
    printf("ready\n"); fflush(stdout);

    char qx[64], qy[64];
    while(scanf("%63s %63s",qx,qy)==2){
      Q=(pt){hex(qx),hex(qy),0}; if(!mul(N,Q).inf){ printf("error\n"); fflush(stdout); continue; }
      unsigned qlx[4],qly[4]; tolimbs(Q.x,qlx); tolimbs(Q.y,qly);
      fe dQx={qlx[0],qlx[1],qlx[2],qlx[3]}, dQy={qly[0],qly[1],qly[2],qly[3]};
      double ts=now(); std::atomic<int> found{0}; u128 ans_d=0;
      std::vector<std::thread> wth;
      for(size_t i=0;i<ctxs.size();i++){
        wth.emplace_back([&,i](){
          Dev96 &c=ctxs[i]; CK(cudaSetDevice(c.dev));
          unsigned blk=128u, grid=(c.T+blk-1u)/blk;
          k_init_q96<<<grid,blk>>>(c.dB,c.dS,c.dM,dQx,dQy,c.T,c.W);
          Params pr={c.T,c.W,128u,(unsigned)dpmask,MAXLEN,1024u,0xFFFFFFFFu};
          while(!found.load(std::memory_order_relaxed)){
            CK(cudaMemset(c.dHitCnt,0,8));
            unsigned n=0;
#ifndef PRE96_NO_FE32
            const bool srv_ws = !getenv("PRE96_LEGACY") &&
                                (!getenv("PRE96_WS") || atoi(getenv("PRE96_WS")) != 0) &&
                                (c.T % WS96P_WALK_T == 0u) && (c.W == 8u);
            if(srv_ws){
              ws96p_ensure_attr_serve();
              k_pwalk96_ws<4,1,1,0><<<c.T/WS96P_WALK_T,WS96P_THREADS,ws96p_smem_bytes<4,1>()>>>(c.dS,c.dM32,c.dToff,c.dTent,c.dHitCnt,nullptr,c.dHits,pr,c.woff);
              unsigned np[2]={0,0}; CK(cudaMemcpy(np,c.dHitCnt,8,cudaMemcpyDeviceToHost));
              n=np[0];
              if(np[1]) k_restart32<<<(c.NW+127u)/128u,128u>>>(c.dS,c.dM32,c.NW,pr.jmax);
            } else if(!getenv("PRE96_LEGACY") && (c.T%128u==0u) && (c.W==4u || c.W==8u)){
              if(c.W==4u) k_serve96_32<4, 4><<<c.T/128u,128>>>(c.dS,c.dM32,c.dToff,c.dTent,c.dHitCnt,c.dHits,c.dHitCnt+1,pr,c.woff);
              else        k_serve96_32<8, 2><<<c.T/128u,128>>>(c.dS,c.dM32,c.dToff,c.dTent,c.dHitCnt,c.dHits,c.dHitCnt+1,pr,c.woff);
              unsigned np[2]={0,0}; CK(cudaMemcpy(np,c.dHitCnt,8,cudaMemcpyDeviceToHost));
              n=np[0];
              if(np[1]) k_restart32<<<(c.NW+127u)/128u,128u>>>(c.dS,c.dM32,c.NW,pr.jmax);
            } else
#endif
            {
              k_serve96<<<grid,blk>>>(c.dS,c.dP,c.dM,c.dToff,c.dTent,c.dHitCnt,c.dHits,pr,c.woff);
              CK(cudaMemcpy(&n,c.dHitCnt,4,cudaMemcpyDeviceToHost));
            }
            if(n>1024u) n=1024u;
            if(n){
              CK(cudaMemcpy(c.hHits,c.dHits,n*sizeof(Hit96),cudaMemcpyDeviceToHost));
              for(unsigned h=0;h<n && !found.load();h++){
                u128 x=fromlimbs(c.hHits[h].xa,c.hHits[h].xb,c.hHits[h].xc,c.hHits[h].xd);
                u128 xt,L,bt,xq,aq,bq;
                if(!replay(table_scalar(c.hHits[h].tab_id),0,&xt,&L,&bt)||xt!=x) continue;
                if(!replay(q_scalar(c.hHits[h].w,c.hHits[h].j),1,&xq,&aq,&bq)||xq!=x) continue;
                for(int sg=0;sg<2;sg++){
                  u128 cand=mulnn(subn(sg?negn(L):L,aq), bq==1?1:N-1);
                  pt T2=mul(cand,G);
                  if(!T2.inf && T2.x==Q.x && T2.y==Q.y){ if(found.exchange(1)==0) ans_d=cand; return; }
                }
              }
            }
          }
        });
      }
      for(auto &th:wth) th.join();
      fprintf(stderr,"pre96: solve %s in %.2fs\n",found.load()?"found":"GAVEUP",now()-ts);
      if(found.load()){ phex(stdout,ans_d); printf("\n"); } else printf("error\n");
      fflush(stdout);
    }
    return 0;
  }
  fprintf(stderr,"unknown mode\n"); return 1;
}
