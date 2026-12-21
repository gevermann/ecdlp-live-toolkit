
// Precomputed (Bernstein-Lange) Pollard rho for ecdlp-96 on CUDA (RTX 40xx/50xx). Walk-function-identical to
// the CPU reference in field96_host.inc / pre96_host.inc, so raw tables from different GPUs merge.
//   pre96 fieldtest                              GPU field arithmetic vs CPU reference  (run FIRST on new hardware)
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
  fe l=fmul(fsub(Dy,ny),finv(fsub(Dx,nx)));
  fe x3=fsub(fsub(fmul(l,l),nx),Dx);
  fe y3=fsub(fmul(l,fsub(nx,x3)),ny);
  stnx(S,NW,w,x3); stny(S,NW,w,y3);
  unsigned j=S[18*NW+w]+1u; S[18*NW+w]=j; S[17*NW+w]=0u;
  S[16*NW+w] = (j>=jmax)? DEAD : 0u;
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

// ================= CUDA host plumbing =================
#define CK(e) do{ cudaError_t _e=(e); if(_e!=cudaSuccess){ fprintf(stderr,"CUDA %s @%d: %s\n",#e,__LINE__,cudaGetErrorString(_e)); exit(1);} }while(0)
struct { unsigned T,W,NW,iters,cap; unsigned *dS,*dP,*dM,*dC,*dO; unsigned *hS,*hO; } g;
static void gpu_init(unsigned T, unsigned W, unsigned iters, int dev){
  CK(cudaSetDevice(dev)); g.T=T; g.W=W; g.NW=T*W; g.iters=iters; g.cap=1u<<20;
  CK(cudaMalloc(&g.dS,(size_t)g.NW*NARR*4)); CK(cudaMalloc(&g.dP,(size_t)g.NW*4*4));
  CK(cudaMalloc(&g.dM,(R+1)*8*4)); CK(cudaMalloc(&g.dC,8)); CK(cudaMalloc(&g.dO,(size_t)g.cap*6*4));   // dC: [0]=records, [1]=cycle abandons
  g.hS=(unsigned*)malloc((size_t)g.NW*NARR*4); g.hO=(unsigned*)malloc((size_t)g.cap*6*4);
  unsigned *Mt=(unsigned*)malloc((R+1)*8*4);
  for(int k=0;k<R;k++){ tolimbs(Mx[k],Mt+k*8); tolimbs(My[k],Mt+k*8+4); }
  tolimbs(Dpt_x,Mt+R*8); tolimbs(Dpt_y,Mt+R*8+4);
  CK(cudaMemcpy(g.dM,Mt,(R+1)*8*4,cudaMemcpyHostToDevice)); free(Mt);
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
static uint32_t gpu_run(void){
  CK(cudaMemset(g.dC,0,8));
  Params pr={g.T,g.W,g.iters,(unsigned)dpmask,MAXLEN,g.cap,g_jmax};
  int blk=64, grid=(g.T+blk-1)/blk;
  pwalk<<<grid,blk>>>(g.dS,g.dP,g.dM,g.dC,g.dO,pr);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  uint32_t c[2]; CK(cudaMemcpy(c,g.dC,8,cudaMemcpyDeviceToHost)); uint32_t n=c[0]; cyc_total+=c[1];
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
    printf("fieldtest: %d mismatches -> %s\n",bad,bad?"BROKEN":"ok"); return bad!=0;
  }

  if(!strcmp(mode,"selftest")){
    dpmask=(1u<<8)-1; gpu_init(1024,8,32,argc>2?atoi(argv[2]):0); init_walks(alpha_s(15),0);
    int ok=0, bad=0, tot=0;
    for(int d=0; d<8; d++){ uint32_t n=gpu_run();
      for(uint32_t i=0;i<n && tot<2000;i++,tot++){ uint32_t w=g.hO[i*6+4], j=g.hO[i*6+5]; u128 x=fromlimbs(g.hO[i*6],g.hO[i*6+1],g.hO[i*6+2],g.hO[i*6+3]);
        u128 a=addn(addn(alpha_s(15),mulnn(GAMMA,w)),mulnn(DELTA,j)), xo,ao,bo;
        if(replay(a,0,&xo,&ao,&bo) && xo==x && mul(ao,G).x==x) ok++; else bad++; } }
    printf("selftest: %d trails replayed OK, %d bad\n",ok,bad); return bad!=0||ok==0;
  }

  if(!strcmp(mode,"build")){
    const char*raw=argv[2], *sessf=argv[3]; int lt=argc>4?atoi(argv[4]):31; int dev=argc>5?atoi(argv[5]):0; u64 target=1ULL<<lt;   // default 31; 2^32 overflows the u32 bucket-offset format
    FILE*rf=fopen(raw,"ab"); if(!rf){ perror(raw); return 1; } fseek(rf,0,SEEK_END); long fb=ftell(rf);
    if(fb%16){ fprintf(stderr,"raw file %s is %ld bytes, not a multiple of 16 -- a crash/ENOSPC left a partial record; truncate it before appending\n",raw,fb); fclose(rf); return 1; }   // 
    u64 have=(u64)fb/16;
    unsigned bT=getenv("PRE_T")?atoi(getenv("PRE_T")):65536, bW=getenv("PRE_W")?atoi(getenv("PRE_W")):32, bIt=getenv("PRE_IT")?atoi(getenv("PRE_IT")):64;
    gpu_init(bT,bW,bIt,dev); signal(SIGPIPE,SIG_IGN);   // NW=bT*bW must be <= 2^21 (ID_W field); 5090 default NW=2^21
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
    if(!load_table(argv[2])){ fprintf(stderr,"bad table\n"); return 1; }
    u64 e=tent[tn/2]; u128 s=table_scalar((uint32_t)e), d=subn(s,BETA); pt Qp=mul(d,G);
    phex(stdout,Qp.x); printf(" "); phex(stdout,Qp.y); printf(" "); phex(stdout,d); printf("\n"); return 0;
  }

  if(!strcmp(mode,"serve")){
    std::vector<int> devs;
    uint32_t T=43520, W=24;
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
    double t0=now(); if(!load_table(argv[2])){ fprintf(stderr,"cannot load %s\n",argv[2]); return 1; }
    fprintf(stderr,"pre96: loaded %llu entries in %.1fs (%zu GPUs, T=%u W=%u)\n",(unsigned long long)tn,now()-t0,devs.size(),T,W);

    unsigned *hMt=(unsigned*)malloc((R+1)*8*4);
    for(int k=0;k<R;k++){ tolimbs(Mx[k],hMt+k*8); tolimbs(My[k],hMt+k*8+4); }
    tolimbs(Dpt_x,hMt+R*8); tolimbs(Dpt_y,hMt+R*8+4);

    struct Dev96 { int dev; unsigned T,W,NW,woff; unsigned *dB,*dS,*dP,*dM,*dHitCnt; uint32_t *dToff; u64 *dTent; Hit96 *dHits,*hHits; };
    std::vector<Dev96> ctxs(devs.size());
    std::vector<std::thread> ith;
    for(size_t i=0;i<devs.size();i++){
      ith.emplace_back([&,i](){
        Dev96 &c=ctxs[i]; c.dev=devs[i]; c.T=T; c.W=W; c.NW=T*W; c.woff=(unsigned)(i*T*W);
        CK(cudaSetDevice(c.dev));
        CK(cudaMalloc(&c.dM,(R+1)*8*4)); CK(cudaMemcpy(c.dM,hMt,(R+1)*8*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dToff,(((size_t)1<<BB)+1)*4)); CK(cudaMemcpy(c.dToff,toff,(((size_t)1<<BB)+1)*4,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dTent,tn*8)); CK(cudaMemcpy(c.dTent,tent,tn*8,cudaMemcpyHostToDevice));
        CK(cudaMalloc(&c.dB,(size_t)c.NW*8*4)); CK(cudaMalloc(&c.dS,(size_t)c.NW*NARR*4)); CK(cudaMalloc(&c.dP,(size_t)c.NW*4*4));
        CK(cudaMalloc(&c.dHitCnt,4)); CK(cudaMalloc(&c.dHits,1024*sizeof(Hit96))); CK(cudaMallocHost(&c.hHits,1024*sizeof(Hit96)));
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
    free(hMt);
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
            CK(cudaMemset(c.dHitCnt,0,4));
            k_serve96<<<grid,blk>>>(c.dS,c.dP,c.dM,c.dToff,c.dTent,c.dHitCnt,c.dHits,pr,c.woff);
            unsigned n=0; CK(cudaMemcpy(&n,c.dHitCnt,4,cudaMemcpyDeviceToHost));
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
