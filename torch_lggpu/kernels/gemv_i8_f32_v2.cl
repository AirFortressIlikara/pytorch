/* int8 weights x fp32 activation GEMV, second version: the kg8v shape.
 *
 * v1 (one work-item per row, 16 scalar byte loads per 16 bytes) was numerically
 * right but ran at 0.22 GB/s: adjacent work-items read different rows, so nothing
 * coalesced, and the kernel unrolled to 98 k instructions.  This version follows
 * kernels/kg8v.cl instead:
 *
 *   * TPR threads cooperate on ONE row, adjacent threads reading adjacent 16-byte
 *     chunks, so a wavefront touches whole 128-byte lines;
 *   * weights are fetched as int4 (16 bytes) instead of 16 scalar byte loads;
 *   * the activation is staged in local memory once per work-group.
 *
 * The reduction is NOT done here.  This backend rejects divergent control flow,
 * so `if (t == 0) { sum; store; }` cannot be expressed; instead every thread
 * writes its own partial and the host adds TPR floats per row (n*TPR floats, e.g.
 * 128 KB at n = 1024 -- negligible next to the weight traffic) and applies the
 * per-column scale there.
 *
 * Contract: K % 16 == 0, K <= KMAX (compile-time tier), N % ROWS == 0,
 * Y[n] = scale[n] * sum_k W[n*K+k] * X[k], partials[row*TPR + t].
 */
#ifndef KMAX
#define KMAX 1024u
#endif
// TPR threads per row, ROWS rows per work-group; NLOCAL must stay <= 256, the
// largest work-group this part takes.  Overridable with -DTPR=/-DROWS= so the
// shape can be swept without editing the source (the numbers measured here are
// recorded in work/gate0/G6-decode-gemv.md).
#ifndef TPR
#define TPR 32u
#endif
#ifndef ROWS
#define ROWS 8u
#endif
#define NLOCAL (TPR * ROWS)

__kernel void gemv_i8_f32(__global const char* W,
                          __global const float* X,
                          __global float* partial,
                          uint N,
                          uint K) {
  __local float xl[KMAX];
  const uint lid = get_local_id(0);
  const uint t = lid % TPR;
  const uint r = lid / TPR;
  const uint nk = KMAX >> 4;  // 16-byte weight chunks per row

  // Stage the activation once per work-group (KMAX floats = 4 KB at KMAX = 1024).
  // Scalar stores: the backend rejects narrow vector values, so no float4 here.
  // Constant trip count and a lid-only index: a thread-dependent *bound* is
  // divergent control flow, which this backend refuses.
  for (uint it = 0; it < (KMAX / NLOCAL); ++it) {
    const uint i = lid + it * NLOCAL;
    xl[i] = X[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint row = get_group_id(0) * ROWS + r;
  // 32-bit word loads, four per 16-byte chunk.  A 128-bit `int4` load would be
  // four instructions instead of one, but this compiler rejects vector values
  // outright ("native OpenCL narrow vector values are not implemented"), so the
  // next best thing is one word per four weights.
  const __global uint* w = (const __global uint*)(W + (size_t)row * KMAX);
  float acc = 0.0f;
  // Each thread takes chunks t, t+TPR, ... -- a constant number of them
  // (nk / TPR), which keeps the trip count uniform and therefore legal.
#pragma unroll
  for (uint it = 0; it < (KMAX / 16u / TPR); ++it) {
    const uint kb = t + it * TPR;
    const uint o = kb * 4u;
    const uint wv0 = w[o + 0u];
    const uint wv1 = w[o + 1u];
    const uint wv2 = w[o + 2u];
    const uint wv3 = w[o + 3u];
    const uint off = kb * 16u;
    const float a0 = xl[off + 0u];
    const float a1 = xl[off + 1u];
    const float a2 = xl[off + 2u];
    const float a3 = xl[off + 3u];
    const float a4 = xl[off + 4u];
    const float a5 = xl[off + 5u];
    const float a6 = xl[off + 6u];
    const float a7 = xl[off + 7u];
    const float a8 = xl[off + 8u];
    const float a9 = xl[off + 9u];
    const float a10 = xl[off + 10u];
    const float a11 = xl[off + 11u];
    const float a12 = xl[off + 12u];
    const float a13 = xl[off + 13u];
    const float a14 = xl[off + 14u];
    const float a15 = xl[off + 15u];
    // Signed byte -> float, one statement per element: the backend rejects the
    // select/branch shapes that a tight loop over a vector produces.
    acc += (float)(int)(signed char)(wv0 & 0xff) * a0;
    acc += (float)(int)(signed char)((wv0 >> 8) & 0xff) * a1;
    acc += (float)(int)(signed char)((wv0 >> 16) & 0xff) * a2;
    acc += (float)(int)(signed char)((wv0 >> 24) & 0xff) * a3;
    acc += (float)(int)(signed char)(wv1 & 0xff) * a4;
    acc += (float)(int)(signed char)((wv1 >> 8) & 0xff) * a5;
    acc += (float)(int)(signed char)((wv1 >> 16) & 0xff) * a6;
    acc += (float)(int)(signed char)((wv1 >> 24) & 0xff) * a7;
    acc += (float)(int)(signed char)(wv2 & 0xff) * a8;
    acc += (float)(int)(signed char)((wv2 >> 8) & 0xff) * a9;
    acc += (float)(int)(signed char)((wv2 >> 16) & 0xff) * a10;
    acc += (float)(int)(signed char)((wv2 >> 24) & 0xff) * a11;
    acc += (float)(int)(signed char)(wv3 & 0xff) * a12;
    acc += (float)(int)(signed char)((wv3 >> 8) & 0xff) * a13;
    acc += (float)(int)(signed char)((wv3 >> 16) & 0xff) * a14;
    acc += (float)(int)(signed char)((wv3 >> 24) & 0xff) * a15;
  }
  partial[row * TPR + t] = acc;
}
