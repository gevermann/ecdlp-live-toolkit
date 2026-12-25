// Precomputed (Bernstein-Lange) Pollard rho for ecdlp-80 on Metal.
//   pre80 test                                     GPU field arithmetic vs host
//   pre80 selftest                                 short build with small DPs, every trail replayed on the CPU
//   pre80 build <raw> <sessfile> [entries_log2]    append trail endpoints to <raw> until 2^entries_log2 (resumable)
//   pre80 finalize <raw> <table>                   sort raw endpoints into a bucketed table
//   pre80 mkq <table>                              print a synthetic "Qx Qy d" whose solve exercises a table hit
//   pre80 serve <table> [T] [W]                    load table, print "ready", solve "Qx Qy" lines -> d (hex)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include "field80_host.inc"
static u64 splitmix_r(u64 *st){ u64 z=(*st+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }

#define DPB 16
#define MAXLEN (16u<<DPB)
#define JMAX 1024
static u128 Dpt_x, Dpt_y, DELTA, GAMMA, BETA;
static u128 alpha_s(uint32_t s){ u64 st=0xA1FA80000ULL+s*7919ULL; u64 h=splitmix_r(&st), l=splitmix_r(&st); return (((u128)h<<64)|l)%N; }
static u64 dpmask = (1u<<DPB)-1;

static void setup_curve(void){
  A=hex("ffffffffffffffffffbc"); N=hex("fffffffffe820ef79bab"); HALFP=(P-1)/2;
  G=(pt){7,hex("1112b53010172edf2664"),0};
  sm_state = 0x80BEEF80ULL;                       // fixed walk: M_k = c_k G, independent of any target
  for(int k=0;k<R;k++){ Ma[k]=rndn_det(); Mb[k]=0; pt M=mul(Ma[k],G); Mx[k]=M.x; My[k]=M.y; }
  DELTA=rndn_det(); GAMMA=rndn_det(); BETA=rndn_det();
  pt D=mul(DELTA,G); Dpt_x=D.x; Dpt_y=D.y;
}
// one step of the shared walk function (same as rho80.c batched step + slow_step); tracks P = aG + bQ
static int fstep(u128*x,u128*y,u128*a,u128*b){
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
// replay a trail starting at aG + bQ to its first DP; returns 1 and the DP + its coefficients
static int replay(u128 a, u128 b, u128*xo, u128*ao, u128*bo){
  pt S = b? add(mul(a,G), Q) : mul(a,G); if(S.inf) return 0;
  u128 x=S.x, y=S.y; canon(&y,&a,&b);
  for(u64 s=0; s<MAXLEN; s++){
    if(!fstep(&x,&y,&a,&b)) return 0;
    if(((u64)x & dpmask)==0){ *xo=x; *ao=a; *bo=b; return 1; }
  }
  return 0;
}
static u128 table_scalar(uint32_t id){ uint32_t s=id>>28, w=(id>>10)&0x3FFFF, j=id&0x3FF;
  return addn(addn(alpha_s(s), mulnn(GAMMA,w)), mulnn(DELTA,j)); }
static u128 q_scalar(uint32_t w, uint32_t j){ return addn(addn(BETA, mulnn(GAMMA,w)), mulnn(DELTA,j)); }

static void tolimbs(u128 v, uint32_t*o){ o[0]=(uint32_t)(v&0x7FFFFFF); o[1]=(uint32_t)((v>>27)&0x7FFFFFF); o[2]=(uint32_t)(v>>54); }
static u128 fromlimbs(uint32_t a, uint32_t b, uint32_t c){ return (u128)a | ((u128)b<<27) | ((u128)c<<54); }

// ---- GPU walker ----
typedef struct { id<MTLDevice> dev; id<MTLCommandQueue> q; id<MTLComputePipelineState> ps, fps;
  id<MTLBuffer> bS,bP,bM,bC,bO,bPr; uint32_t T,W,NW,iters,cap; } gpu_t;
static gpu_t g;
static void gpu_init(uint32_t T, uint32_t W, uint32_t iters){
  @autoreleasepool {
  g.dev=MTLCreateSystemDefaultDevice(); NSError*err=nil;
  if(!g.dev){ fprintf(stderr,"pre80: no Metal device available\n"); exit(1); }
  NSString *path = getenv("PRE80_METAL")? [NSString stringWithUTF8String:getenv("PRE80_METAL")] : @"pre80.metal";
  NSString *src=[NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
  if(!src){ fprintf(stderr,"cannot read %s: %s\n",[path UTF8String], err ? [[err localizedDescription] UTF8String] : "unknown"); exit(1); }
  id<MTLLibrary> lib=[g.dev newLibraryWithSource:src options:[MTLCompileOptions new] error:&err]; if(!lib){ NSLog(@"%@",err); exit(1); }
  g.ps=[g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"pwalk"] error:&err];
  g.fps=[g.dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"ftest"] error:&err];
  if(!g.ps||!g.fps){ NSLog(@"%@",err); exit(1); }
  g.q=[g.dev newCommandQueue]; if(!g.q){ fprintf(stderr,"pre80: newCommandQueue failed\n"); exit(1); }
  g.T=T; g.W=W; g.NW=T*W; g.iters=iters; g.cap=1<<20;
  g.bS=[g.dev newBufferWithLength:(size_t)g.NW*15*4 options:0]; g.bP=[g.dev newBufferWithLength:(size_t)g.NW*3*4 options:0];
  g.bM=[g.dev newBufferWithLength:(R+1)*6*4 options:0]; g.bC=[g.dev newBufferWithLength:4 options:0];
  g.bO=[g.dev newBufferWithLength:(size_t)g.cap*24 options:0]; g.bPr=[g.dev newBufferWithLength:28 options:0];
  if(!g.bS||!g.bP||!g.bM||!g.bC||!g.bO||!g.bPr){ fprintf(stderr,"pre80: Metal buffer allocation failed\n"); exit(1); }
  uint32_t *Mt=g.bM.contents; for(int k=0;k<R;k++){ tolimbs(Mx[k],Mt+k*6); tolimbs(My[k],Mt+k*6+3); }
  tolimbs(Dpt_x,Mt+R*6); tolimbs(Dpt_y,Mt+R*6+3);
  uint32_t *pr=g.bPr.contents; pr[0]=T; pr[1]=W; pr[2]=iters; pr[3]=(uint32_t)dpmask; pr[4]=MAXLEN; pr[5]=g.cap; pr[6]=JMAX;
  }
}
// set walk w to start at point S (trail j=0), next = S + D
static void set_walk(uint32_t w, pt S){
  uint32_t *St=g.bS.contents, NW=g.NW, l[3]; pt Nx=add(S,(pt){Dpt_x,Dpt_y,0});
  u128 y = S.y>HALFP? P-S.y : S.y;
  tolimbs(S.x,l); St[w]=l[0]; St[NW+w]=l[1]; St[2*NW+w]=l[2]; tolimbs(y,l); St[3*NW+w]=l[0]; St[4*NW+w]=l[1]; St[5*NW+w]=l[2];
  tolimbs(Nx.x,l); St[6*NW+w]=l[0]; St[7*NW+w]=l[1]; St[8*NW+w]=l[2]; tolimbs(Nx.y,l); St[9*NW+w]=l[0]; St[10*NW+w]=l[1]; St[11*NW+w]=l[2];
  St[12*NW+w]=0; St[13*NW+w]=0; St[14*NW+w]=0;
}
// walks w = 0..NW-1 start at base + w*GAMMA (times G), plus Q if withQ
static void init_walks(u128 base, int withQ){
  pt cur = mul(base,G); if(withQ) cur=add(cur,Q); pt step=mul(GAMMA,G);
  for(uint32_t w=0; w<g.NW; w++){ set_walk(w,cur); cur=add(cur,step); }
}
static uint32_t gpu_run(void){   // one dispatch; returns number of records
  @autoreleasepool {
  *(uint32_t*)g.bC.contents=0;
  id<MTLCommandBuffer> cb=[g.q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
  if(!cb||!en){ fprintf(stderr,"pre80: failed to create command buffer/encoder\n"); exit(1); }
  [en setComputePipelineState:g.ps]; [en setBuffer:g.bS offset:0 atIndex:0]; [en setBuffer:g.bP offset:0 atIndex:1]; [en setBuffer:g.bM offset:0 atIndex:2];
  [en setBuffer:g.bC offset:0 atIndex:3]; [en setBuffer:g.bO offset:0 atIndex:4]; [en setBuffer:g.bPr offset:0 atIndex:5];
  [en dispatchThreads:MTLSizeMake(g.T,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
  if(cb.error){ NSLog(@"GPU error %@",cb.error); exit(1); }
  uint32_t n=*(uint32_t*)g.bC.contents; if(n>g.cap){ fprintf(stderr,"record overflow\n"); n=g.cap; } return n;
  }
}
static uint32_t live_walks(void){ uint32_t *St=g.bS.contents, n=0; for(uint32_t w=0;w<g.NW;w++) if(St[12*g.NW+w]!=0xFFFFFFFFu) n++; return n; }

// ---- table ----
#define BB 24
typedef struct { u64 magic, n, bbits, dpbits; } thdr;
static uint32_t *toff; static u64 *tent; static u64 tn;
static int load_table(const char*path){
  FILE*f=fopen(path,"rb"); if(!f) return 0; thdr h;
  if(fread(&h,sizeof h,1,f)!=1 || h.magic!=0x5437384F504C4345ULL || h.bbits!=BB || h.dpbits!=DPB || h.n==0 || h.n>=(1ULL<<32)){ fclose(f); return 0; }
  tn=h.n; const size_t nb=(size_t)1<<BB;
  toff=malloc((nb+1)*4); tent=malloc(tn*8);
  if(!toff || !tent || fread(toff,4,nb+1,f)!=nb+1 || fread(tent,8,tn,f)!=tn){ free(toff); free(tent); toff=NULL; tent=NULL; fclose(f); return 0; }
  fclose(f);
  if(toff[0]!=0 || toff[nb]!=(uint32_t)tn){ free(toff); free(tent); toff=NULL; tent=NULL; return 0; }
  for(size_t b=0;b<nb;b++) if(toff[b]>toff[b+1]){ free(toff); free(tent); toff=NULL; tent=NULL; return 0; }
  return 1;
}
static double now(void){ return CFAbsoluteTimeGetCurrent(); }

int main(int argc, char**argv){ @autoreleasepool {
  setvbuf(stderr,NULL,_IOLBF,0);
  if(argc<2){ fprintf(stderr,"see source header for usage\n"); return 1; }
  const char*mode=argv[1]; setup_curve();
  if(!mul(N,G).inf){ fprintf(stderr,"bad curve\n"); return 1; }

  if(!strcmp(mode,"test")){
    gpu_init(64,1,1);
    const int n=1<<16; id<MTLBuffer> bi=[g.dev newBufferWithLength:n*24 options:0], bo=[g.dev newBufferWithLength:n*48 options:0];
    if(!bi||!bo){ fprintf(stderr,"pre80: Metal buffer allocation failed\n"); return 1; }
    uint32_t*in=bi.contents; u128 *va=malloc(n*16), *vb=malloc(n*16); u64 st=12345;
    if(!va||!vb){ fprintf(stderr,"pre80: OOM\n"); free(va); free(vb); return 1; }
    for(int i=0;i<n;i++){ va[i]=((((u128)splitmix_r(&st))<<64)|splitmix_r(&st))%P; vb[i]=((((u128)splitmix_r(&st))<<64)|splitmix_r(&st))%P;
      if(i<4){ va[i]= i<2? P-1-i : i; vb[i]= i&1? P-1 : 0; } if(!va[i]) va[i]=1; tolimbs(va[i],in+i*6); tolimbs(vb[i],in+i*6+3); }
    id<MTLCommandBuffer> cb=[g.q commandBuffer]; id<MTLComputeCommandEncoder> en=[cb computeCommandEncoder];
    if(!cb||!en){ fprintf(stderr,"pre80: command buffer failed\n"); free(va); free(vb); return 1; }
    [en setComputePipelineState:g.fps]; [en setBuffer:bi offset:0 atIndex:0]; [en setBuffer:bo offset:0 atIndex:1];
    [en dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; [en endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.error){ NSLog(@"GPU error %@",cb.error); free(va); free(vb); return 1; }
    uint32_t*o=bo.contents; int bad=0;
    for(int i=0;i<n;i++){ u128 ex[4]={mulm(va[i],vb[i]),subm(va[i],vb[i]),addm(va[i],vb[i]),invm(va[i])};
      for(int j=0;j<4;j++) if(fromlimbs(o[i*12+j*3],o[i*12+j*3+1],o[i*12+j*3+2])!=ex[j]) bad++; }
    free(va); free(vb);
    printf("field test: %d mismatches\n",bad); return bad!=0;
  }

  if(!strcmp(mode,"selftest")){    // small DPs so trails are short; replay every record on the CPU
    dpmask=(1u<<8)-1; gpu_init(1024,8,32); init_walks(alpha_s(15),0);
    /* Verify MAXLEN parity & Dx==nx restart guard */
    {
      uint32_t *pr=g.bPr.contents;
      uint32_t saved_iters = pr[2], saved_dpmask = pr[3], saved_maxlen = pr[4];
      pr[2] = 8u;          /* 8 steps: len >= maxlen(8) must restart on step 8, len > maxlen(8) would NOT! */
      pr[3] = 0xFFFFFFFFu; /* suppress DP hits so walk tests exact maxlen cutoff */
      pr[4] = 8u;
      pt P0 = mul(alpha_s(14), G);
      set_walk(0, P0);
      uint32_t *St=g.bS.contents;
      gpu_run();
      if(St[14*g.NW + 0] != 1u || St[13*g.NW + 0] != 0u){
        fprintf(stderr,"selftest FAIL: maxlen=8 off-by-1 (J=%u len=%u)\n", St[14*g.NW+0], St[13*g.NW+0]);
        return 1;
      }
      pr[2] = 1u;
      pr[4] = 1u;
      set_walk(0, P0);
      uint32_t lx[3], ly[3]; tolimbs(Dpt_x, lx); tolimbs(Dpt_y, ly);
      St[6*g.NW]=lx[0]; St[7*g.NW]=lx[1]; St[8*g.NW]=lx[2];
      St[9*g.NW]=ly[0]; St[10*g.NW]=ly[1]; St[11*g.NW]=ly[2];
      gpu_run();
      if(St[12*g.NW + 0] != 0xFFFFFFFFu){ fprintf(stderr,"selftest FAIL: Dx==nx did not mark DEAD\n"); return 1; }
      pr[2] = saved_iters; pr[3] = saved_dpmask; pr[4] = saved_maxlen;
      init_walks(alpha_s(15),0);
    }
    int ok=0, bad=0, tot=0;
    for(int d=0; d<8; d++){ uint32_t n=gpu_run(); uint32_t*out=g.bO.contents;
      for(uint32_t i=0;i<n && tot<2000;i++,tot++){ uint32_t w=out[i*6+3], j=out[i*6+4]; u128 x=fromlimbs(out[i*6],out[i*6+1],out[i*6+2]);
        u128 a=addn(addn(alpha_s(15),mulnn(GAMMA,w)),mulnn(DELTA,j)), xo,ao,bo;
        if(replay(a,0,&xo,&ao,&bo) && xo==x && mul(ao,G).x==x) ok++; else bad++; } }
    printf("selftest: %d trails replayed OK, %d bad\n",ok,bad); return bad!=0 || ok==0;
  }

  if(!strcmp(mode,"build")){
    if(argc<4){ fprintf(stderr,"usage: pre80 build <raw> <sessfile> [entries_log2]\n"); return 1; }
    const char*raw=argv[2], *sessf=argv[3]; int lt = argc>4? atoi(argv[4]) : 30; u64 target=1ULL<<lt;
    FILE*rf=fopen(raw,"ab"); if(!rf){ perror(raw); return 1; }
    if(fseek(rf,0,SEEK_END)!=0){ perror(raw); fclose(rf); return 1; }
    long rsz=ftell(rf); if(rsz<0){ perror(raw); fclose(rf); return 1; }
    u64 have=(u64)rsz/16;
    gpu_init(8192,32,64);
    signal(SIGPIPE,SIG_IGN);
    double t0=now(), last=t0; u64 steps=0, rec0=have; int checked=0;
    while(have < target){
      uint32_t s=0; FILE*sf=fopen(sessf,"r"); if(sf){ if(fscanf(sf,"%u",&s)!=1) s=0; fclose(sf); }
      if(s>=16){ fprintf(stderr,"out of session ids\n"); break; }
      sf=fopen(sessf,"w");
      if(!sf){ perror(sessf); fclose(rf); return 1; }
      if(fprintf(sf,"%u\n",s+1)<0 || fclose(sf)!=0){ perror(sessf); fclose(rf); return 1; }
      init_walks(alpha_s(s),0);
      fprintf(stderr,"session %u: %u walks, %llu/%llu entries so far\n",s,g.NW,(unsigned long long)have,(unsigned long long)target);
      for(; have<target; ){
        uint32_t n=gpu_run(); uint32_t*out=g.bO.contents; steps += (u64)g.NW*g.iters;
        for(uint32_t i=0;i<n;i++){ uint32_t w=out[i*6+3], j=out[i*6+4]; u128 x=fromlimbs(out[i*6],out[i*6+1],out[i*6+2]);
          struct { u64 key; uint32_t id, pad; } r = { (u64)(x>>DPB), (s<<28)|(w<<10)|j, 0 };
          if(checked<16 || (have & 0xFFFFF)==0){   // spot-check by CPU replay
            u128 xo,ao,bo; if(!replay(table_scalar(r.id),0,&xo,&ao,&bo) || xo!=x){ fprintf(stderr,"REPLAY MISMATCH id=%08x\n",r.id); fclose(rf); return 2; } checked++; }
          if(fwrite(&r,16,1,rf)!=1){ perror("fwrite raw"); fclose(rf); return 1; }
          have++; }
        if(now()-last>60){ last=now(); fflush(rf); uint32_t lw=live_walks();
          fprintf(stderr,"%7.0fs  %.3fe12 steps  %.0fM/s  %llu entries (+%.0f/s)  live walks %u\n",now()-t0,steps/1e12,steps/(now()-t0)/1e6,
            (unsigned long long)have,(have-rec0)/(now()-t0),lw);
          if(lw < g.NW/20) break; }
      }
      fflush(rf);
    }
    fclose(rf); fprintf(stderr,"build reached %llu entries\n",(unsigned long long)have); return 0;
  }

  if(!strcmp(mode,"finalize")){
    if(argc<4){ fprintf(stderr,"usage: pre80 finalize <raw> <table>\n"); return 1; }
    FILE*rf=fopen(argv[2],"rb"); if(!rf){ perror(argv[2]); return 1; }
    if(fseek(rf,0,SEEK_END)!=0){ perror(argv[2]); fclose(rf); return 1; }
    long rsz=ftell(rf); if(rsz<0){ perror(argv[2]); fclose(rf); return 1; }
    u64 n=(u64)rsz/16; fseek(rf,0,SEEK_SET);
    uint32_t *cnt=calloc(((size_t)1<<BB)+1,4); struct { u64 key; uint32_t id, pad; } *buf=malloc(16<<20); size_t m;
    if(!cnt||!buf){ fprintf(stderr,"pre80 finalize: OOM\n"); free(cnt); free(buf); fclose(rf); return 1; }
    u64 left=n;   // the raw file may still be growing: read exactly n records in both passes
    while(left && (m=fread(buf,16,left<(1u<<20)?left:(1u<<20),rf))>0){ left-=m; for(size_t i=0;i<m;i++) cnt[(buf[i].key>>(64-BB))+1]++; }
    for(size_t b=0;b<((size_t)1<<BB);b++) cnt[b+1]+=cnt[b];
    u64 *ent=malloc(n?n*8:8); uint32_t *pos=malloc(((size_t)1<<BB)*4);
    if(!ent||!pos){ fprintf(stderr,"pre80 finalize: OOM\n"); free(cnt); free(buf); free(ent); free(pos); fclose(rf); return 1; }
    memcpy(pos,cnt,((size_t)1<<BB)*4);
    fseek(rf,0,SEEK_SET);
    left=n;
    while(left && (m=fread(buf,16,left<(1u<<20)?left:(1u<<20),rf))>0){ left-=m; for(size_t i=0;i<m;i++){ u64 k=buf[i].key; ent[pos[k>>(64-BB)]++] = ((u64)(uint32_t)(k>>(64-BB-32))<<32) | buf[i].id; } }
    fclose(rf);
    for(size_t b=0;b<((size_t)1<<BB);b++){ u64 lo=cnt[b], hi=cnt[b+1];   // insertion sort within bucket
      for(u64 i=lo+1;i<hi;i++){ u64 v=ent[i]; u64 k=i; while(k>lo && ent[k-1]>v){ ent[k]=ent[k-1]; k--; } ent[k]=v; } }
    char tmp[4096]; snprintf(tmp,sizeof tmp,"%s.tmp",argv[3]);
    FILE*tf=fopen(tmp,"wb");
    if(!tf){ perror(tmp); free(cnt); free(buf); free(ent); free(pos); return 1; }
    thdr h={0x5437384F504C4345ULL,n,BB,DPB};
    if(fwrite(&h,sizeof h,1,tf)!=1 || fwrite(cnt,4,((size_t)1<<BB)+1,tf)!=((size_t)1<<BB)+1 || (n && fwrite(ent,8,n,tf)!=n)){
      perror("write table"); fclose(tf); remove(tmp); free(cnt); free(buf); free(ent); free(pos); return 1;
    }
    if(fclose(tf)!=0 || rename(tmp,argv[3])!=0){ perror("write table"); remove(tmp); free(cnt); free(buf); free(ent); free(pos); return 1; }
    free(cnt); free(buf); free(ent); free(pos);
    fprintf(stderr,"table: %llu entries\n",(unsigned long long)n); return 0;
  }

  if(!strcmp(mode,"mkq")){   // pick a table trail; choose d so that Q-walk (w=0,j=0) starts exactly on that trail's start
    if(argc<3){ fprintf(stderr,"usage: pre80 mkq <table>\n"); return 1; }
    if(!load_table(argv[2])){ fprintf(stderr,"bad table\n"); return 1; }
    u64 e=tent[tn/2]; u128 s=table_scalar((uint32_t)e), d=subn(s,BETA); pt Qp=mul(d,G);
    printf("%llx%016llx %llx%016llx ",(unsigned long long)(u64)(Qp.x>>64),(unsigned long long)(u64)Qp.x,(unsigned long long)(u64)(Qp.y>>64),(unsigned long long)(u64)Qp.y);
    phex(stdout,d); printf("\n"); return 0;
  }

  if(!strcmp(mode,"serve")){
    if(argc<3){ fprintf(stderr,"usage: pre80 serve <table> [T] [W]\n"); return 1; }
    uint32_t T = argc>3? atoi(argv[3]) : 8192, W = argc>4? atoi(argv[4]) : 32;
    double t0=now(); if(!load_table(argv[2])){ fprintf(stderr,"cannot load table %s\n",argv[2]); return 1; }
    fprintf(stderr,"loaded %llu entries in %.1fs\n",(unsigned long long)tn,now()-t0);
    gpu_init(T,W,16); printf("ready\n"); fflush(stdout);
    char qx[64], qy[64];
    while(scanf("%63s %63s",qx,qy)==2){
      Q=(pt){hex(qx),hex(qy),0}; if(!mul(N,Q).inf){ printf("error\n"); fflush(stdout); continue; }
      double ts=now(); init_walks(BETA,1); u64 steps=0, lookups=0, falsehits=0; u128 d=0; int found=0;
      while(!found){
        uint32_t n=gpu_run(); uint32_t*out=g.bO.contents; steps += (u64)g.NW*g.iters;
        for(uint32_t i=0;i<n && !found;i++){ u128 x=fromlimbs(out[i*6],out[i*6+1],out[i*6+2]); uint32_t w=out[i*6+3], j=out[i*6+4];
          u64 key=(u64)(x>>DPB); uint32_t b=(uint32_t)(key>>(64-BB)), mid=(uint32_t)(key>>(64-BB-32)); lookups++;
          for(u64 k=toff[b]; k<toff[b+1] && !found; k++){ if((uint32_t)(tent[k]>>32)!=mid) continue;
            u128 xt,L,bt,xq,aq,bq;
            if(!replay(table_scalar((uint32_t)tent[k]),0,&xt,&L,&bt) || xt!=x){ falsehits++; continue; }
            if(!replay(q_scalar(w,j),1,&xq,&aq,&bq) || xq!=x){ fprintf(stderr,"q-trail replay failed w=%u j=%u\n",w,j); continue; }
            for(int sg=0; sg<2 && !found; sg++){   // L G = ±(aq G + bq Q), bq = ±1
              u128 cand = mulnn(subn(sg? negn(L):L, aq), bq==1? 1 : N-1);
              pt T2=mul(cand,G); if(!T2.inf && T2.x==Q.x && T2.y==Q.y){ d=cand; found=1; } } } }
        if(now()-ts > 3600*20) break;
      }
      fprintf(stderr,"solve: %s in %.2fs, %.2fe9 steps, %llu DP lookups, %llu false hits\n",found?"found":"GAVE UP",now()-ts,steps/1e9,
        (unsigned long long)lookups,(unsigned long long)falsehits);
      if(found){ phex(stdout,d); printf("\n"); } else printf("error\n");
      fflush(stdout);
    }
    return 0;
  }
  fprintf(stderr,"unknown mode\n"); return 1;
} }
