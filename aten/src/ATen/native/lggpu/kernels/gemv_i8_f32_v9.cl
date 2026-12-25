/* int8 weights x fp32 activation decode GEMV, v9: four output columns per lane,
 * one ascending-k accumulator per column.
 *
 * v7 (one column per lane, kernel gemv_i8_f32_v7.cl) is correct and streams
 * 3.3-3.8 GB/s.  The ALU probe kernels/gemv_i8_f32_p_alu.cl showed the op is not
 * arithmetic bound (6x less arithmetic, same time), so the lever is fewer
 * activation loads per weight: v9 gives each lane four columns spaced 32 apart,
 * so a wave covers 128 columns and one activation read serves four dots.
 *
 *   lane L of strip s owns columns  s*128 + j*32 + L        (j = 0..3)
 *   weight word q of column c        = Wp[(kb*8 + q) * N + c]
 *
 * Per k-block a lane issues 8*4 weight loads (one 128-byte contiguous run per
 * instruction, exactly as v7) and only 32 activation loads for 128 weights --
 * 0.25 per weight instead of 1.0.
 *
 * The accumulation is one fp32 accumulator per column, ascending in k: that is
 * the natural sum order, and it is why the device result sits closer to the
 * float64 reference than the CPU's own fp32 result does (measured at
 * 1x1024x128: device 9.6e-4, CPU 3.6e-3 from the exact answer).
 *
 * Contract: K == KMAX, N % 128 == 0, host zeroes the ticket page before each
 * dispatch, host packs the weights as in v7, grid = 32 * ceil(N/128),
 * groups = 1, wg = 32.  The host must NOT launch more waves than there are
 * 128-column strips: unlike v7 this kernel has no clamp for surplus claims,
 * because a clamp here would need a per-column select on four stores.
 */
#ifndef KMAX
#define KMAX 1024u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 1024u
#endif
/* NP is the plane stride in words, i.e. 4*NP bytes between two 4-byte weight
 * planes.  It is an ARGUMENT, not N, because the measured stream rate depends
 * on it: at fixed k, n a multiple of 2048 gives ~9-10 GB/s while n=8960 and
 * n=9216 give 6.9-8.0, and the split follows n rather than k or the buffer size
 * (G7-perf.md section 8).  The host therefore rounds the stride up to a multiple
 * of 2048 words (8 KiB) and packs the padded layout; padded words are never read
 * -- every access is plane_base + col with col < N -- so the padding costs
 * address space and no bandwidth. */
#define BLOCKS (KMAX / 32u)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

#define WB(wv, sh) ((float)(int)(signed char)(((wv) >> (sh)) & 0xffu))

__kernel void gemv_i8_f32(__global const uint* Wp,     /* [(BLOCKS*8)][NP] */
                          __global const float* X,     /* [KMAX] */
                          __global float* Y,           /* [N] */
                          __global const float* S,     /* [N] per-column scale */
                          __global unsigned* cnt,      /* ticket page */
                          uint N,                      /* columns this dispatch owns */
                          uint NP) {                   /* plane stride, words */
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const __global uint* base = Wp + claim * 128u + lane;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    const __global uint* wp = base + (size_t)kb * 8u * NP;
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const float x0 = xp[q * 4u + 0u], x1 = xp[q * 4u + 1u];
      const float x2 = xp[q * 4u + 2u], x3 = xp[q * 4u + 3u];
      const uint w0 = wp[q * NP];
      const uint w1 = wp[q * NP + 32u];
      const uint w2 = wp[q * NP + 64u];
      const uint w3 = wp[q * NP + 96u];
      a0 += WB(w0, 0) * x0 + WB(w0, 8) * x1 + WB(w0, 16) * x2 + WB(w0, 24) * x3;
      a1 += WB(w1, 0) * x0 + WB(w1, 8) * x1 + WB(w1, 16) * x2 + WB(w1, 24) * x3;
      a2 += WB(w2, 0) * x0 + WB(w2, 8) * x1 + WB(w2, 16) * x2 + WB(w2, 24) * x3;
      a3 += WB(w3, 0) * x0 + WB(w3, 8) * x1 + WB(w3, 16) * x2 + WB(w3, 24) * x3;
    }
  }
  const uint c0 = claim * 128u + lane;
  Y[c0] = a0 * S[c0];
  Y[c0 + 32u] = a1 * S[c0 + 32u];
  Y[c0 + 64u] = a2 * S[c0 + 64u];
  Y[c0 + 96u] = a3 * S[c0 + 96u];
}
