/* int8 weights x fp32 activation decode GEMV, v10: CL output columns per lane,
 * i.e. a strip of 32*CL columns per wave.  CL is a compile-time knob because the
 * number of waves is what the carrier schedules, not the number of columns.
 *
 * Why: the carrier runs at most 32 waves concurrently (measured, work/gate0/G7-perf.md
 * section 10).  A dispatch of W waves costs ceil(W/32) sequential chunks, and a
 * lone wave streams at only ~0.4 GB/s, so the last partial chunk costs a full
 * single-wave time no matter how few waves it holds.  v9 (CL = 4, 128 columns per
 * wave) therefore pays for 70 waves on n = 8960 (32 + 32 + 6, the 6-wave tail as
 * expensive as a whole chunk) and uses only 12 waves on n = 1536 (too few to fill
 * the machine).  Both are fixed by choosing CL so that the strip count lands close
 * to 32:
 *
 *   n = 1536, CL = 2  -> 24 strips  (was 12)
 *   n = 8192, CL = 8  -> 32 strips  (was 64 = two full chunks, no loss)
 *   n = 8960, CL = 10 -> 28 strips  (was 70 = two chunks + a 6-wave tail)
 *
 * Layout, packing and summation order are v9's, unchanged: lane L of strip s owns
 * columns s*(32*CL) + j*32 + L for j = 0..CL-1, and every column accumulates in
 * ascending k with one fp32 accumulator, which is why the device stays closer to
 * the float64 reference than the CPU's own fp32 result does.
 *
 * Contract: K == KMAX, N % (32*CL) == 0 (EXACT: the host must not dispatch a
 * partial last strip -- there is no column guard, by design, because a guard needs
 * a per-column select on CL stores), host zeroes the ticket page, NP = plane
 * stride in words, grid = 32 * strips, groups = 1, wg = 32, and no more waves than
 * strips (there is no clamp for surplus claims).
 */
#ifndef KMAX
#define KMAX 1024u
#endif
#ifndef CL
#define CL 4u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 1024u
#endif
#define BLOCKS (KMAX / 32u)
#define STRIP (32u * CL)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

#define WB(wv, sh) ((float)(int)(signed char)(((wv) >> (sh)) & 0xffu))

__kernel void gemv_i8_f32(__global const uint* Wp,     /* [(BLOCKS*8)][NP] */
                          __global const float* X,     /* [KMAX] */
                          __global float* Y,           /* [N] */
                          __global const float* S,     /* [N] per-column scale */
                          __global unsigned* cnt,      /* ticket page */
                          uint N,                      /* columns (unused: see contract) */
                          uint NP) {                   /* plane stride, words */
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint c0 = claim * STRIP + lane;
  const __global uint* base = Wp + c0;
  float a[CL];
#pragma unroll
  for (uint j = 0; j < CL; ++j) a[j] = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    const __global uint* wp = base + (size_t)kb * 8u * NP;
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const float x0 = xp[q * 4u + 0u], x1 = xp[q * 4u + 1u];
      const float x2 = xp[q * 4u + 2u], x3 = xp[q * 4u + 3u];
#pragma unroll
      for (uint j = 0; j < CL; ++j) {
        /* One 4-byte load per lane per column; across the wave the CL loads of a
         * given j are the 128 contiguous bytes q*NP + j*32, exactly as v9. */
        const uint w = wp[q * NP + j * 32u];
        a[j] += WB(w, 0) * x0 + WB(w, 8) * x1 + WB(w, 16) * x2 + WB(w, 24) * x3;
      }
    }
  }
#pragma unroll
  for (uint j = 0; j < CL; ++j) {
    const uint c = c0 + j * 32u;
    Y[c] = a[j] * S[c];
  }
}
