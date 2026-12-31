// 3x32-bit two-fold Crandall PTX field + Kaliski almost-inverse + 128-thread block_inv96
// for ecdlp-96 (p = 2^96 - 17). Exact 32-bit word boundaries -> zero funnel shifts in reduction.
#pragma once
#include <cstdint>

typedef uint32_t u32;
struct fe32 { u32 a, b, c; };

static constexpr u32 P96_0 = 0xFFFFFFEFu, P96_1 = 0xFFFFFFFFu, P96_2 = 0xFFFFFFFFu;
static constexpr u32 H96_0 = 0xFFFFFFF7u, H96_1 = 0xFFFFFFFFu, H96_2 = 0x7FFFFFFFu;

// 2^-k mod (2^96 - 17) for k = 96..196 (101 entries, verified in Python).
static __device__ const u32 d_kt96[101 * 3] = {
  0xf0f0f0e1u, 0xf0f0f0f0u, 0xf0f0f0f0u, // k=96
  0x78787868u, 0x78787878u, 0xf8787878u, // k=97
  0x3c3c3c34u, 0x3c3c3c3cu, 0x7c3c3c3cu, // k=98
  0x1e1e1e1au, 0x1e1e1e1eu, 0x3e1e1e1eu, // k=99
  0x0f0f0f0du, 0x0f0f0f0fu, 0x1f0f0f0fu, // k=100
  0x8787877eu, 0x87878787u, 0x8f878787u, // k=101
  0xc3c3c3bfu, 0xc3c3c3c3u, 0x47c3c3c3u, // k=102
  0xe1e1e1d7u, 0xe1e1e1e1u, 0xa3e1e1e1u, // k=103
  0xf0f0f0e3u, 0xf0f0f0f0u, 0xd1f0f0f0u, // k=104
  0x78787869u, 0x78787878u, 0xe8f87878u, // k=105
  0x3c3c3c2cu, 0x3c3c3c3cu, 0xf47c3c3cu, // k=106
  0x1e1e1e16u, 0x1e1e1e1eu, 0x7a3e1e1eu, // k=107
  0x0f0f0f0bu, 0x0f0f0f0fu, 0x3d1f0f0fu, // k=108
  0x8787877du, 0x87878787u, 0x9e8f8787u, // k=109
  0xc3c3c3b6u, 0xc3c3c3c3u, 0xcf47c3c3u, // k=110
  0xe1e1e1dbu, 0xe1e1e1e1u, 0x67a3e1e1u, // k=111
  0xf0f0f0e5u, 0xf0f0f0f0u, 0xb3d1f0f0u, // k=112
  0x7878786au, 0x78787878u, 0xd9e8f878u, // k=113
  0x3c3c3c35u, 0x3c3c3c3cu, 0x6cf47c3cu, // k=114
  0x1e1e1e12u, 0x1e1e1e1eu, 0xb67a3e1eu, // k=115
  0x0f0f0f09u, 0x0f0f0f0fu, 0x5b3d1f0fu, // k=116
  0x8787877cu, 0x87878787u, 0xad9e8f87u, // k=117
  0xc3c3c3beu, 0xc3c3c3c3u, 0x56cf47c3u, // k=118
  0xe1e1e1dfu, 0xe1e1e1e1u, 0x2b67a3e1u, // k=119
  0xf0f0f0e7u, 0xf0f0f0f0u, 0x95b3d1f0u, // k=120
  0x7878786bu, 0x78787878u, 0xcad9e8f8u, // k=121
  0x3c3c3c2du, 0x3c3c3c3cu, 0xe56cf47cu, // k=122
  0x1e1e1e0eu, 0x1e1e1e1eu, 0xf2b67a3eu, // k=123
  0x0f0f0f07u, 0x0f0f0f0fu, 0x795b3d1fu, // k=124
  0x8787877bu, 0x87878787u, 0xbcad9e8fu, // k=125
  0xc3c3c3b5u, 0xc3c3c3c3u, 0xde56cf47u, // k=126
  0xe1e1e1d2u, 0xe1e1e1e1u, 0xef2b67a3u, // k=127
  0xf0f0f0e9u, 0xf0f0f0f0u, 0x7795b3d1u, // k=128
  0x7878786cu, 0xf8787878u, 0xbbcad9e8u, // k=129
  0x3c3c3c36u, 0x7c3c3c3cu, 0x5de56cf4u, // k=130
  0x1e1e1e1bu, 0x3e1e1e1eu, 0x2ef2b67au, // k=131
  0x0f0f0f05u, 0x1f0f0f0fu, 0x97795b3du, // k=132
  0x8787877au, 0x8f878787u, 0xcbbcad9eu, // k=133
  0xc3c3c3bdu, 0x47c3c3c3u, 0x65de56cfu, // k=134
  0xe1e1e1d6u, 0xa3e1e1e1u, 0xb2ef2b67u, // k=135
  0xf0f0f0ebu, 0xd1f0f0f0u, 0x597795b3u, // k=136
  0x7878786du, 0xe8f87878u, 0xacbbcad9u, // k=137
  0x3c3c3c2eu, 0xf47c3c3cu, 0xd65de56cu, // k=138
  0x1e1e1e17u, 0x7a3e1e1eu, 0x6b2ef2b6u, // k=139
  0x0f0f0f03u, 0x3d1f0f0fu, 0xb597795bu, // k=140
  0x87878779u, 0x9e8f8787u, 0xdacbbcadu, // k=141
  0xc3c3c3b4u, 0xcf47c3c3u, 0xed65de56u, // k=142
  0xe1e1e1dau, 0x67a3e1e1u, 0x76b2ef2bu, // k=143
  0xf0f0f0edu, 0xb3d1f0f0u, 0x3b597795u, // k=144
  0x7878786eu, 0xd9e8f878u, 0x9dacbbcau, // k=145
  0x3c3c3c37u, 0x6cf47c3cu, 0x4ed65de5u, // k=146
  0x1e1e1e13u, 0xb67a3e1eu, 0xa76b2ef2u, // k=147
  0x0f0f0f01u, 0x5b3d1f0fu, 0xd3b59779u, // k=148
  0x87878778u, 0xad9e8f87u, 0xe9dacbbcu, // k=149
  0xc3c3c3bcu, 0x56cf47c3u, 0x74ed65deu, // k=150
  0xe1e1e1deu, 0x2b67a3e1u, 0x3a76b2efu, // k=151
  0xf0f0f0efu, 0x95b3d1f0u, 0x1d3b5977u, // k=152
  0x7878786fu, 0xcad9e8f8u, 0x8e9dacbbu, // k=153
  0x3c3c3c2fu, 0xe56cf47cu, 0xc74ed65du, // k=154
  0x1e1e1e0fu, 0xf2b67a3eu, 0xe3a76b2eu, // k=155
  0x0f0f0effu, 0x795b3d1fu, 0xf1d3b597u, // k=156
  0x87878777u, 0xbcad9e8fu, 0xf8e9dacbu, // k=157
  0xc3c3c3b3u, 0xde56cf47u, 0xfc74ed65u, // k=158
  0xe1e1e1d1u, 0xef2b67a3u, 0xfe3a76b2u, // k=159
  0xf0f0f0e0u, 0x7795b3d1u, 0xff1d3b59u, // k=160
  0xf8787870u, 0xbbcad9e8u, 0x7f8e9dacu, // k=161
  0x7c3c3c38u, 0x5de56cf4u, 0x3fc74ed6u, // k=162
  0x3e1e1e1cu, 0x2ef2b67au, 0x1fe3a76bu, // k=163
  0x1f0f0f0eu, 0x97795b3du, 0x0ff1d3b5u, // k=164
  0x8f878787u, 0xcbbcad9eu, 0x07f8e9dau, // k=165
  0x47c3c3bbu, 0x65de56cfu, 0x83fc74edu, // k=166
  0xa3e1e1d5u, 0xb2ef2b67u, 0xc1fe3a76u, // k=167
  0xd1f0f0e2u, 0x597795b3u, 0xe0ff1d3bu, // k=168
  0xe8f87871u, 0xacbbcad9u, 0x707f8e9du, // k=169
  0xf47c3c30u, 0xd65de56cu, 0xb83fc74eu, // k=170
  0x7a3e1e18u, 0x6b2ef2b6u, 0x5c1fe3a7u, // k=171
  0x3d1f0f0cu, 0xb597795bu, 0x2e0ff1d3u, // k=172
  0x9e8f8786u, 0xdacbbcadu, 0x1707f8e9u, // k=173
  0xcf47c3c3u, 0xed65de56u, 0x0b83fc74u, // k=174
  0x67a3e1d9u, 0x76b2ef2bu, 0x85c1fe3au, // k=175
  0xb3d1f0e4u, 0x3b597795u, 0xc2e0ff1du, // k=176
  0xd9e8f872u, 0x9dacbbcau, 0x61707f8eu, // k=177
  0x6cf47c39u, 0x4ed65de5u, 0x30b83fc7u, // k=178
  0xb67a3e14u, 0xa76b2ef2u, 0x985c1fe3u, // k=179
  0x5b3d1f0au, 0xd3b59779u, 0x4c2e0ff1u, // k=180
  0xad9e8f85u, 0xe9dacbbcu, 0x261707f8u, // k=181
  0x56cf47bau, 0x74ed65deu, 0x930b83fcu, // k=182
  0x2b67a3ddu, 0x3a76b2efu, 0x4985c1feu, // k=183
  0x95b3d1e6u, 0x1d3b5977u, 0xa4c2e0ffu, // k=184
  0xcad9e8f3u, 0x8e9dacbbu, 0x5261707fu, // k=185
  0xe56cf471u, 0xc74ed65du, 0xa930b83fu, // k=186
  0xf2b67a30u, 0xe3a76b2eu, 0xd4985c1fu, // k=187
  0x795b3d18u, 0xf1d3b597u, 0x6a4c2e0fu, // k=188
  0xbcad9e8cu, 0xf8e9dacbu, 0x35261707u, // k=189
  0xde56cf46u, 0xfc74ed65u, 0x1a930b83u, // k=190
  0xef2b67a3u, 0xfe3a76b2u, 0x0d4985c1u, // k=191
  0x7795b3c9u, 0xff1d3b59u, 0x86a4c2e0u, // k=192
  0xbbcad9dcu, 0x7f8e9dacu, 0xc3526170u, // k=193
  0x5de56ceeu, 0x3fc74ed6u, 0x61a930b8u, // k=194
  0x2ef2b677u, 0x1fe3a76bu, 0x30d4985cu, // k=195
  0x97795b33u, 0x0ff1d3b5u, 0x986a4c2eu, // k=196
};


__device__ __forceinline__ fe32 red1_32(u32 a, u32 b, u32 c) {
  u32 t0, t1, t2, cy;
  asm("add.cc.u32  %0, %4, 17;\n\t"
      "addc.cc.u32 %1, %5, 0;\n\t"
      "addc.cc.u32 %2, %6, 0;\n\t"
      "addc.u32    %3, 0, 0;"
      : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(cy)
      : "r"(a), "r"(b), "r"(c));
  return cy ? fe32{t0, t1, t2} : fe32{a, b, c};
}

// Fold 6-limb product mod 2^96 - 17 -> lazy < 2^96 (no final red1_32).
__device__ __forceinline__ fe32 crandall_fold96_lz(u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 ov;
  const u32 c17 = 17u;
  asm("mad.lo.cc.u32  %0, %4, %7, %0;\n\t"
      "madc.hi.cc.u32 %1, %4, %7, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
      "madc.hi.u32    %3, %6, %7, 0;\n\t"
      "mad.lo.cc.u32  %1, %5, %7, %1;\n\t"
      "madc.lo.cc.u32 %2, %6, %7, %2;\n\t"
      "addc.u32       %3, %3, 0;"
      : "+&r"(r0), "+&r"(r1), "+&r"(r2), "=&r"(ov)
      : "r"(r3), "r"(r4), "r"(r5), "r"(c17));
  u32 ov2 = 0u;
  asm("mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
      "addc.cc.u32   %1, %1, 0;\n\t"
      "addc.cc.u32   %2, %2, 0;\n\t"
      "addc.u32      %3, 0, 0;"
      : "+r"(r0), "+r"(r1), "+r"(r2), "=r"(ov2)
      : "r"(ov), "r"(c17));
  const u32 add17 = ov2 ? 17u : 0u;
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, 0;\n\t"
      "addc.u32    %2, %2, 0;"
      : "+r"(r0), "+r"(r1), "+r"(r2)
      : "r"(add17));
  return fe32{r0, r1, r2};
}

// Fused Fold-3 + red1_32: returns canonical [0, 2^96 - 17) with one carry chain instead of two!
__device__ __forceinline__ fe32 crandall_fold96(u32 r0, u32 r1, u32 r2, u32 r3, u32 r4, u32 r5) {
  u32 ov;
  const u32 c17 = 17u;
  asm("mad.lo.cc.u32  %0, %4, %7, %0;\n\t"
      "madc.hi.cc.u32 %1, %4, %7, %1;\n\t"
      "madc.hi.cc.u32 %2, %5, %7, %2;\n\t"
      "madc.hi.u32    %3, %6, %7, 0;\n\t"
      "mad.lo.cc.u32  %1, %5, %7, %1;\n\t"
      "madc.lo.cc.u32 %2, %6, %7, %2;\n\t"
      "addc.u32       %3, %3, 0;"
      : "+&r"(r0), "+&r"(r1), "+&r"(r2), "=&r"(ov)
      : "r"(r3), "r"(r4), "r"(r5), "r"(c17));
  u32 ov2 = 0u;
  asm("mad.lo.cc.u32 %0, %4, %5, %0;\n\t"
      "addc.cc.u32   %1, %1, 0;\n\t"
      "addc.cc.u32   %2, %2, 0;\n\t"
      "addc.u32      %3, 0, 0;"
      : "+r"(r0), "+r"(r1), "+r"(r2), "=r"(ov2)
      : "r"(ov), "r"(c17));
  // If ov2==1 (pre-fold was 2^96 + r, r < 289) OR r+17 carries (r >= 2^96 - 17), result is r + 17.
  u32 t0, t1, t2, cy;
  asm("add.cc.u32  %0, %4, 17;\n\t"
      "addc.cc.u32 %1, %5, 0;\n\t"
      "addc.cc.u32 %2, %6, 0;\n\t"
      "addc.u32    %3, 0, 0;"
      : "=&r"(t0), "=&r"(t1), "=&r"(t2), "=&r"(cy)
      : "r"(r0), "r"(r1), "r"(r2));
  return (ov2 | cy) ? fe32{t0, t1, t2} : fe32{r0, r1, r2};
}

__device__ __forceinline__ fe32 fadd32(fe32 x, fe32 y) {
  u32 a, b, c, cy;
  asm("add.cc.u32  %0, %4, %7;\n\t"
      "addc.cc.u32 %1, %5, %8;\n\t"
      "addc.cc.u32 %2, %6, %9;\n\t"
      "addc.u32    %3, 0, 0;"
      : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(cy)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  const u32 add17 = cy ? 17u : 0u;
  asm("add.cc.u32  %0, %0, %3;\n\t"
      "addc.cc.u32 %1, %1, 0;\n\t"
      "addc.u32    %2, %2, 0;"
      : "+r"(a), "+r"(b), "+r"(c)
      : "r"(add17));
  return red1_32(a, b, c);
}

__device__ __forceinline__ fe32 fsub32(fe32 x, fe32 y) {
  u32 a, b, c, bw;
  asm("sub.cc.u32  %0, %4, %7;\n\t"
      "subc.cc.u32 %1, %5, %8;\n\t"
      "subc.cc.u32 %2, %6, %9;\n\t"
      "subc.u32    %3, 0, 0;"
      : "=&r"(a), "=&r"(b), "=&r"(c), "=&r"(bw)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  // For 0 <= x < y < 2^96 - 17, (2^96 + x - y) >= 18 > 17, so subtracting 17 never borrows.
  const u32 sub17 = bw ? 17u : 0u;
  asm("sub.cc.u32  %0, %0, %3;\n\t"
      "subc.cc.u32 %1, %1, 0;\n\t"
      "subc.u32    %2, %2, 0;"
      : "+r"(a), "+r"(b), "+r"(c)
      : "r"(sub17));
  return {a, b, c};
}

__device__ __forceinline__ fe32 fmul32_lz(fe32 x, fe32 y) {
  u32 r0, r1, r2, r3, r4, r5;
  asm("mul.lo.u32     %0, %6, %9;\n\t"
      "mul.hi.u32     %1, %6, %9;\n\t"
      "mad.lo.cc.u32  %1, %6, %10, %1;\n\t"
      "madc.hi.u32    %2, %6, %10, 0;\n\t"
      "mad.lo.cc.u32  %2, %6, %11, %2;\n\t"
      "madc.hi.u32    %3, %6, %11, 0;\n\t"
      "mad.lo.cc.u32  %1, %7, %9, %1;\n\t"
      "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
      "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
      "addc.u32       %4, 0, 0;\n\t"
      "mad.hi.cc.u32  %2, %7, %9, %2;\n\t"
      "madc.hi.cc.u32 %3, %7, %10, %3;\n\t"
      "madc.hi.u32    %4, %7, %11, %4;\n\t"
      "mad.lo.cc.u32  %2, %8, %9, %2;\n\t"
      "madc.lo.cc.u32 %3, %8, %10, %3;\n\t"
      "madc.lo.cc.u32 %4, %8, %11, %4;\n\t"
      "addc.u32       %5, 0, 0;\n\t"
      "mad.hi.cc.u32  %3, %8, %9, %3;\n\t"
      "madc.hi.cc.u32 %4, %8, %10, %4;\n\t"
      "madc.hi.u32    %5, %8, %11, %5;"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4), "=&r"(r5)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  return crandall_fold96_lz(r0, r1, r2, r3, r4, r5);
}

__device__ __forceinline__ fe32 fmul32(fe32 x, fe32 y) {
  u32 r0, r1, r2, r3, r4, r5;
  // Tight 3x3->6 schoolbook multiply in pure 32-bit PTX (zero .reg .u64, zero extra temps).
  // Row 0: (r0..r3) = x.a * y; Row 1/2 split lo/hi passes so no carry can escape top limb.
  asm("mul.lo.u32     %0, %6, %9;\n\t"
      "mul.hi.u32     %1, %6, %9;\n\t"
      "mad.lo.cc.u32  %1, %6, %10, %1;\n\t"
      "madc.hi.u32    %2, %6, %10, 0;\n\t"
      "mad.lo.cc.u32  %2, %6, %11, %2;\n\t"
      "madc.hi.u32    %3, %6, %11, 0;\n\t"
      "mad.lo.cc.u32  %1, %7, %9, %1;\n\t"
      "madc.lo.cc.u32 %2, %7, %10, %2;\n\t"
      "madc.lo.cc.u32 %3, %7, %11, %3;\n\t"
      "addc.u32       %4, 0, 0;\n\t"
      "mad.hi.cc.u32  %2, %7, %9, %2;\n\t"
      "madc.hi.cc.u32 %3, %7, %10, %3;\n\t"
      "madc.hi.u32    %4, %7, %11, %4;\n\t"
      "mad.lo.cc.u32  %2, %8, %9, %2;\n\t"
      "madc.lo.cc.u32 %3, %8, %10, %3;\n\t"
      "madc.lo.cc.u32 %4, %8, %11, %4;\n\t"
      "addc.u32       %5, 0, 0;\n\t"
      "mad.hi.cc.u32  %3, %8, %9, %3;\n\t"
      "madc.hi.cc.u32 %4, %8, %10, %4;\n\t"
      "madc.hi.u32    %5, %8, %11, %5;"
      : "=&r"(r0), "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4), "=&r"(r5)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(y.a), "r"(y.b), "r"(y.c));
  return crandall_fold96(r0, r1, r2, r3, r4, r5);
}

__device__ __forceinline__ fe32 fsqr32(fe32 x) {
  u32 c1, c2, c3, c4, c5, r0, r1, r2, r3, r4, r5;
  asm("mul.lo.u32     %0, %6, %7;\n\t"
      "mul.hi.u32     %1, %6, %7;\n\t"
      "mad.lo.cc.u32  %1, %6, %8, %1;\n\t"
      "madc.hi.u32    %2, %6, %8, 0;\n\t"
      "mad.lo.cc.u32  %2, %7, %8, %2;\n\t"
      "madc.hi.u32    %3, %7, %8, 0;\n\t"
      "add.cc.u32     %0, %0, %0;\n\t"
      "addc.cc.u32    %1, %1, %1;\n\t"
      "addc.cc.u32    %2, %2, %2;\n\t"
      "addc.cc.u32    %3, %3, %3;\n\t"
      "addc.u32       %4, 0, 0;\n\t"
      "mul.lo.u32     %5, %6, %6;"
      : "=&r"(c1), "=&r"(c2), "=&r"(c3), "=&r"(c4), "=&r"(c5), "=&r"(r0)
      : "r"(x.a), "r"(x.b), "r"(x.c));
  asm("mad.hi.cc.u32  %0, %5, %5, %8;\n\t"
      "madc.lo.cc.u32 %1, %6, %6, %9;\n\t"
      "madc.hi.cc.u32 %2, %6, %6, %10;\n\t"
      "madc.lo.cc.u32 %3, %7, %7, %11;\n\t"
      "madc.hi.u32    %4, %7, %7, %12;"
      : "=&r"(r1), "=&r"(r2), "=&r"(r3), "=&r"(r4), "=&r"(r5)
      : "r"(x.a), "r"(x.b), "r"(x.c), "r"(c1), "r"(c2), "r"(c3), "r"(c4), "r"(c5));
  return crandall_fold96(r0, r1, r2, r3, r4, r5);
}

__device__ __forceinline__ void shr3v96(u32 &a, u32 &b, u32 &c, int &k) {
  k = 0;
  while ((a | 0u) == 0u && (b | c) != 0u) { a = b; b = c; c = 0u; k += 32; }
  if (a != 0u) {
    int tz = __ffs(a) - 1;
    if (tz > 0) {
      a = __funnelshift_r(a, b, tz);
      b = __funnelshift_r(b, c, tz);
      c >>= tz;
      k += tz;
    }
  }
}

__device__ __forceinline__ void shl3_96(u32 &a, u32 &b, u32 &c, int tz) {
  if (tz >= 64) { c = a << (tz - 64); b = 0u; a = 0u; }
  else if (tz >= 32) { int s = tz - 32; c = __funnelshift_l(a, b, s); b = a << s; a = 0u; }
  else if (tz > 0) { c = __funnelshift_l(b, c, tz); b = __funnelshift_l(a, b, tz); a <<= tz; }
}

__device__ __noinline__ fe32 kinv96_t(fe32 x, const u32 *ktab) {
  u32 u0 = P96_0, u1 = P96_1, u2 = P96_2, v0 = x.a, v1 = x.b, v2 = x.c;
  u32 r0 = 0u, r1 = 0u, r2 = 0u, s0 = 1u, s1 = 0u, s2 = 0u, flip = 0u;
  int k;
  shr3v96(v0, v1, v2, k);
  for (;;) {
    u32 lw = u0 - v0;
    while (lw != 0u) { // unrolled 2x (matches pre80 kinv_t register renaming)
      {
        const int tz = __clz(__brev(lw));
        u32 a0, a1, a2, bw, b0, b1, b2;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
        const u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
        v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
        flip ^= bw;
        u0 = __funnelshift_r(d0, d1, tz); u1 = __funnelshift_r(d1, d2, tz); u2 = d2 >> tz;
        s2 = __funnelshift_l(h1, h2, tz); s1 = __funnelshift_l(h0, h1, tz); s0 = h0 << tz;
        r0 = m0; r1 = m1; r2 = m2;
        k += tz;
        lw = u0 - v0;
      }
      if (lw == 0u) break;
      {
        const int tz = __clz(__brev(lw));
        u32 a0, a1, a2, bw, b0, b1, b2;
        asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
            : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
        asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
            : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
        const bool lt = bw != 0u;
        const u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
        u32 m0, m1, m2;
        asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
            : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
        const u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
        v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
        flip ^= bw;
        u0 = __funnelshift_r(d0, d1, tz); u1 = __funnelshift_r(d1, d2, tz); u2 = d2 >> tz;
        s2 = __funnelshift_l(h1, h2, tz); s1 = __funnelshift_l(h0, h1, tz); s0 = h0 << tz;
        r0 = m0; r1 = m1; r2 = m2;
        k += tz;
        lw = u0 - v0;
      }
    }
    if (u1 == v1 && u2 == v2) break;
    u32 a0, a1, a2, bw, b0, b1, b2;
    asm("sub.cc.u32 %0, %4, %7;\n\tsubc.cc.u32 %1, %5, %8;\n\tsubc.cc.u32 %2, %6, %9;\n\tsubc.u32 %3, 0, 0;"
        : "=&r"(a0), "=&r"(a1), "=&r"(a2), "=&r"(bw) : "r"(u0), "r"(u1), "r"(u2), "r"(v0), "r"(v1), "r"(v2));
    asm("sub.cc.u32 %0, %3, %6;\n\tsubc.cc.u32 %1, %4, %7;\n\tsubc.u32 %2, %5, %8;"
        : "=&r"(b0), "=&r"(b1), "=&r"(b2) : "r"(v0), "r"(v1), "r"(v2), "r"(u0), "r"(u1), "r"(u2));
    const bool lt = bw != 0u;
    u32 d0 = lt ? b0 : a0, d1 = lt ? b1 : a1, d2 = lt ? b2 : a2;
    u32 m0, m1, m2;
    asm("add.cc.u32 %0, %3, %6;\n\taddc.cc.u32 %1, %4, %7;\n\taddc.u32 %2, %5, %8;"
        : "=&r"(m0), "=&r"(m1), "=&r"(m2) : "r"(r0), "r"(r1), "r"(r2), "r"(s0), "r"(s1), "r"(s2));
    u32 h0 = lt ? r0 : s0, h1 = lt ? r1 : s1, h2 = lt ? r2 : s2;
    v0 = lt ? u0 : v0; v1 = lt ? u1 : v1; v2 = lt ? u2 : v2;
    flip ^= bw;
    int tz;
    shr3v96(d0, d1, d2, tz);
    shl3_96(h0, h1, h2, tz);
    u0 = d0; u1 = d1; u2 = d2; s0 = h0; s1 = h1; s2 = h2; r0 = m0; r1 = m1; r2 = m2;
    k += tz;
  }
  if (flip) { r0 = s0; r1 = s1; r2 = s2; }
  const u32 rc = r2 >> 31;
  r2 = __funnelshift_l(r1, r2, 1); r1 = __funnelshift_l(r0, r1, 1); r0 <<= 1; k += 1;
  const u32 add17 = rc ? 17u : 0u;
  asm("add.cc.u32 %0, %0, %3;\n\taddc.cc.u32 %1, %1, 0;\n\taddc.u32 %2, %2, 0;"
      : "+r"(r0), "+r"(r1), "+r"(r2)
      : "r"(add17));
  fe32 r = red1_32(r0, r1, r2);
  fe32 pr = fsub32({0u, 0u, 0u}, r);
  const u32 *kt = ktab + (k - 96) * 3;
  return fmul32(pr, {kt[0], kt[1], kt[2]});
}

__device__ __forceinline__ fe32 kinv96(fe32 x) { return kinv96_t(x, d_kt96); }

// 128-thread block-cooperative product-tree batch inversion (1 kinv96 per warp-0 lane, 4 values/lane).
// Zero inputs are safely substituted with 1 in the product tree and mapped back to 0 (prevents kinv96(0) hang).
__device__ __forceinline__ fe32 block_inv96(fe32 acc, const u32 *s_kt) {
  __shared__ fe32 s_val[128];
  const u32 tid = threadIdx.x;
  const bool is_z = (acc.a | acc.b | acc.c) == 0u;
  s_val[tid] = is_z ? fe32{1u, 0u, 0u} : acc;
  __syncthreads();
  if (tid < 32u) {
    const fe32 v0 = s_val[tid], v1 = s_val[tid + 32u], v2 = s_val[tid + 64u], v3 = s_val[tid + 96u];
    const fe32 p01 = fmul32_lz(v0, v1), p23 = fmul32_lz(v2, v3);
    const fe32 p0123 = fmul32(p01, p23);
    const fe32 inv_all = kinv96_t(p0123, s_kt);
    const fe32 i01 = fmul32_lz(inv_all, p23), i23 = fmul32_lz(inv_all, p01);
    s_val[tid]       = fmul32(i01, v1);
    s_val[tid + 32u] = fmul32(i01, v0);
    s_val[tid + 64u] = fmul32(i23, v3);
    s_val[tid + 96u] = fmul32(i23, v2);
  }
  __syncthreads();
  return is_z ? fe32{0u, 0u, 0u} : s_val[tid];
}

// Lossless conversion helpers between legacy 4x24 fe and 3x32 fe32 (keeps raw/table formats compatible).
__device__ __forceinline__ fe32 fe24_to_fe32(fe x) {
  return {
    x.a | (x.b << 24),
    (x.b >> 8) | (x.c << 16),
    (x.c >> 16) | (x.d << 8)
  };
}
__device__ __forceinline__ fe fe32_to_fe24(fe32 x) {
  return {
    x.a & 0xFFFFFFu,
    ((x.a >> 24) | (x.b << 8)) & 0xFFFFFFu,
    ((x.b >> 16) | (x.c << 16)) & 0xFFFFFFu,
    (x.c >> 8) & 0xFFFFFFu
  };
}
