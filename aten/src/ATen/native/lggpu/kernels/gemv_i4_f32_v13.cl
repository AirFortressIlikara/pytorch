/* W4A32 (4-bit signed weight-only, group_size=128) decode GEMV, v13u:
 * 16-byte uint4 weight loads (32 nibbles per load = half the DRAM traffic of v12 INT8)
 * + hardware single-instruction byte-to-fp32 unpack (`v_fcvt_f32_u80..u83`)!
 *
 * Packing (done once in PackGemv13Q4 via `byte ^ 0x88`):
 *   Each signed 4-bit weight q in [-8, 7] is stored as unsigned u = q + 8 in [0, 15].
 *   Low nibble of byte b -> u_even in [0, 15]; high nibble -> u_odd in [0, 15].
 *   For a 32-bit word ww holding 8 nibbles:
 *     _lo = ww & 0x0f0f0f0fu  -> bytes 0..3 hold u0, u2, u4, u6 (exact)
 *     _hi = ww & 0xf0f0f0f0u  -> bytes 0..3 hold 16*u1, 16*u3, 16*u5, 16*u7 (exact)
 *   The host pre-scales odd X elements by 1/16 (exact exponent -4, zero precision loss)
 *   and stores xsums[grp] = -8.0f * sum(X[grp*128 .. +128)) at X[KMAX + grp].
 *   Masks 0x0f0f0f0f and 0xf0f0f0f0 are loaded from cnt[0..1] (opaque to InstCombine)
 *   so LGGPUISelDAGToDAG selects `v_fcvt_f32_u80/u81/u82/u83` -> 2.25 VALU ops/weight
 *   instead of 4.0 VALU ops/weight (1.78x ALU reduction)!
 *
 * Contract: K == KMAX (multiple of 128), N % (32*CL) == 0, NP >= N, grid = 32*(N/(32*CL)),
 * groups = 1, wg = 32, cnt[0]=0x0f0f0f0f, cnt[1]=0xf0f0f0f0, ticket cells zeroed.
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
#define GROUPS (KMAX / 128u)
#define STRIP (32u * CL)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

#define U8_0(w) ((float)((w) & 0xffu))
#define U8_1(w) ((float)(((w) >> 8) & 0xffu))
#define U8_2(w) ((float)(((w) >> 16) & 0xffu))
#define U8_3(w) ((float)((w) >> 24))

#define DOT8_U4_FAST(acc, ww, xa, xb, mlo, mhi) do { \
  const uint _lo = (ww) & (mlo); \
  const uint _hi = (ww) & (mhi); \
  (acc) = fma(U8_0(_lo), (xa).x, (acc)); \
  (acc) = fma(U8_0(_hi), (xa).y, (acc)); \
  (acc) = fma(U8_1(_lo), (xa).z, (acc)); \
  (acc) = fma(U8_1(_hi), (xa).w, (acc)); \
  (acc) = fma(U8_2(_lo), (xb).x, (acc)); \
  (acc) = fma(U8_2(_hi), (xb).y, (acc)); \
  (acc) = fma(U8_3(_lo), (xb).z, (acc)); \
  (acc) = fma(U8_3(_hi), (xb).w, (acc)); \
} while (0)

#define DOT32_U4_FAST(acc, w4, x0, x1, x2, x3, x4, x5, x6, x7, mlo, mhi) do { \
  DOT8_U4_FAST((acc), (w4).x, (x0), (x1), (mlo), (mhi)); \
  DOT8_U4_FAST((acc), (w4).y, (x2), (x3), (mlo), (mhi)); \
  DOT8_U4_FAST((acc), (w4).z, (x4), (x5), (mlo), (mhi)); \
  DOT8_U4_FAST((acc), (w4).w, (x6), (x7), (mlo), (mhi)); \
} while (0)

__kernel void gemv_i4_f32(__global const uint4* Wp4,    /* [KMAX/32][NP] uint4 (16B = 32 u4 nibbles) */
                          __global const float* X,      /* [KMAX] scaled X + [GROUPS] xbias */
                          __global float* Y,            /* [N] */
                          __global const float* S,      /* [KMAX/128][NP] per-group-128 scale */
                          __global unsigned* cnt,       /* [0]=0x0f0f0f0f,[1]=0xf0f0f0f0,[320..]=ticket */
                          uint N,
                          uint NP) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint c0 = claim * STRIP + lane;
  const __global uint4* base = Wp4 + c0;
  const __global float* sbase = S + c0;
  const __global float* xsums = X + KMAX;
  const uint mlo = cnt[0u];
  const uint mhi = cnt[1u];
  float a0 = 0.0f;
#if CL >= 2
  float a1 = 0.0f;
#endif
#if CL >= 4
  float a2 = 0.0f, a3 = 0.0f;
#endif

  for (uint grp = 0; grp < GROUPS; ++grp) {
    float g0 = 0.0f;
#if CL >= 2
    float g1 = 0.0f;
#endif
#if CL >= 4
    float g2 = 0.0f, g3 = 0.0f;
#endif
    const __global float* sp = sbase + (size_t)grp * NP;
    const float sc0 = sp[0u];
#if CL >= 2
    const float sc1 = sp[32u];
#endif
#if CL >= 4
    const float sc2 = sp[64u];
    const float sc3 = sp[96u];
#endif
    const float xbias = xsums[grp];

    for (uint sub = 0; sub < 4u; ++sub) {
      const uint kb = grp * 4u + sub;
      const __global float4* xp4 = (const __global float4*)(X + kb * 32u);
      const __global uint4* wp = base + (size_t)kb * NP;

      const float4 x0 = xp4[0], x1 = xp4[1], x2 = xp4[2], x3 = xp4[3];
      const float4 x4 = xp4[4], x5 = xp4[5], x6 = xp4[6], x7 = xp4[7];
      const uint4 w0 = wp[0u];
#if CL >= 2
      const uint4 w1 = wp[32u];
#endif
#if CL >= 4
      const uint4 w2 = wp[64u];
      const uint4 w3 = wp[96u];
#endif
      DOT32_U4_FAST(g0, w0, x0, x1, x2, x3, x4, x5, x6, x7, mlo, mhi);
#if CL >= 2
      DOT32_U4_FAST(g1, w1, x0, x1, x2, x3, x4, x5, x6, x7, mlo, mhi);
#endif
#if CL >= 4
      DOT32_U4_FAST(g2, w2, x0, x1, x2, x3, x4, x5, x6, x7, mlo, mhi);
      DOT32_U4_FAST(g3, w3, x0, x1, x2, x3, x4, x5, x6, x7, mlo, mhi);
#endif
    }
    a0 = fma(g0 + xbias, sc0, a0);
#if CL >= 2
    a1 = fma(g1 + xbias, sc1, a1);
#endif
#if CL >= 4
    a2 = fma(g2 + xbias, sc2, a2);
    a3 = fma(g3 + xbias, sc3, a3);
#endif
  }

  Y[c0] = a0;
#if CL >= 2
  Y[c0 + 32u] = a1;
#endif
#if CL >= 4
  Y[c0 + 64u] = a2;
  Y[c0 + 96u] = a3;
#endif
}
