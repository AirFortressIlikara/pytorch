/* int8 weights x fp32 activation decode GEMV, v12u:
 * 16-byte uint4 weight loads + 16-byte float4 activation loads + full-kb (32 K)
 * load batching (1 check/kb) + hardware single-instruction byte-to-fp32 unpack
 * (`v_fcvt_f32_u80..u83`)!
 *
 * Packing (done once in PackGemv7U4 via `byte ^ 0x80`):
 *   Each signed int8 weight q in [-128, 127] is stored as unsigned u = q + 128 in [0, 255].
 *   Padded tail bytes (k .. KMAX) are stored as 0x80 (q = 0) with X tail = 0.0f.
 *   Host stores xbias = -128.0f * sum(X[0..k)) at X[KMAX].
 *   Inner loop executes ONLY `v_fcvt_f32_u8[0..3]` + `v_mac_f32` = 2.00 VALU ops/weight
 *   (down from 4.25 VALU ops/weight in v12 shift-unpack: >2x ALU reduction, zero spills)!
 *
 * Layout (same total bytes `NP * KMAX` as v7/v9/v10):
 *   Wp4[(kb * 2 + h) * NP + col] = uint4(W_u8[col][kb*32 + h*16 .. +16))
 *
 * Contract: K == KMAX, N % (32*CL) == 0, X has KMAX+1 floats (X[KMAX] = -128*sum(X)),
 * host zeroes ticket page before each dispatch, grid = 32 * (N / (32*CL)), groups = 1, wg = 32.
 */
#ifndef KMAX
#define KMAX 1024u
#endif
#ifndef CL
#define CL 4u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 2048u
#endif
#define BLOCKS (KMAX / 32u)
#define STRIP (32u * CL)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

#define U8_0(w) ((float)((w) & 0xffu))
#define U8_1(w) ((float)(((w) >> 8) & 0xffu))
#define U8_2(w) ((float)(((w) >> 16) & 0xffu))
#define U8_3(w) ((float)((w) >> 24))

#define DOT4(acc, ww, xv) do { \
  (acc) = fma(U8_0(ww), (xv).x, (acc)); \
  (acc) = fma(U8_1(ww), (xv).y, (acc)); \
  (acc) = fma(U8_2(ww), (xv).z, (acc)); \
  (acc) = fma(U8_3(ww), (xv).w, (acc)); \
} while (0)

#define DOT16(acc, w4, x0, x1, x2, x3) do { \
  DOT4((acc), (w4).x, (x0)); \
  DOT4((acc), (w4).y, (x1)); \
  DOT4((acc), (w4).z, (x2)); \
  DOT4((acc), (w4).w, (x3)); \
} while (0)

__kernel void gemv_i8_f32(__global const uint4* Wp4,
                          __global const float* X,
                          __global float* Y,
                          __global const float* S,
                          __global unsigned* cnt,
                          uint N,
                          uint NP) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint c0 = claim * STRIP + lane;
  const __global uint4* base = Wp4 + c0;
  float a0 = 0.0f;
#if CL >= 2
  float a1 = 0.0f;
#endif
#if CL >= 4
  float a2 = 0.0f, a3 = 0.0f;
#endif

  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float4* xp4 = (const __global float4*)(X + kb * 32u);
    const __global uint4* wp0 = base + (size_t)(kb * 2u) * NP;
    const __global uint4* wp1 = wp0 + NP;

    /* Batch all 8 float4 X loads + all 2*CL uint4 W loads before any ALU (1 check/kb). */
    const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
    const float4 x4 = xp4[4], x5 = xp4[5], x6 = xp4[6], x7 = xp4[7];
    const uint4 w0_0 = wp0[0u];
#if CL >= 2
    const uint4 w0_1 = wp0[32u];
#endif
#if CL >= 4
    const uint4 w0_2 = wp0[64u];
    const uint4 w0_3 = wp0[96u];
#endif
    const uint4 w1_0 = wp1[0u];
#if CL >= 2
    const uint4 w1_1 = wp1[32u];
#endif
#if CL >= 4
    const uint4 w1_2 = wp1[64u];
    const uint4 w1_3 = wp1[96u];
#endif

    DOT16(a0, w0_0, x0, x1, x2, x3);
#if CL >= 2
    DOT16(a1, w0_1, x0, x1, x2, x3);
#endif
#if CL >= 4
    DOT16(a2, w0_2, x0, x1, x2, x3);
    DOT16(a3, w0_3, x0, x1, x2, x3);
#endif
    DOT16(a0, w1_0, x4, x5, x6, x7);
#if CL >= 2
    DOT16(a1, w1_1, x4, x5, x6, x7);
#endif
#if CL >= 4
    DOT16(a2, w1_2, x4, x5, x6, x7);
    DOT16(a3, w1_3, x4, x5, x6, x7);
#endif
  }

  const float xbias = X[KMAX];
  Y[c0] = (a0 + xbias) * S[c0];
#if CL >= 2
  Y[c0 + 32u] = (a1 + xbias) * S[c0 + 32u];
#endif
#if CL >= 4
  Y[c0 + 64u] = (a2 + xbias) * S[c0 + 64u];
  Y[c0 + 96u] = (a3 + xbias) * S[c0 + 96u];
#endif
}
