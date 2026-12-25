/* int8 weights x fp32 activation GEMV, third version: no local staging.
 *
 * v2 (this file's predecessor) staged the activation in local memory once per
 * work-group and scored 0.401 ms at 1x1024x1024 against the CPU's 0.311 ms.  The
 * remaining gap is the serialisation: this driver cannot tell waves apart (its
 * get_global_id is wave-relative), so a dispatch is ONE 256-thread work-group
 * walking the geometry record's entries one at a time -- n/ROWS visits, each
 * paying the staging loop plus a barrier before any weight byte moves.
 *
 * v3 keeps the coalescing of v2 (TPR threads per row, adjacent threads on
 * adjacent 16-byte chunks) and drops the staging: the activation is read through
 * the global pointer instead, which is 4 KB and stays in L1 for the whole
 * dispatch.  That removes the barrier and the per-visit copy, which is the only
 * thing between the kernel and the weight stream.
 *
 * Everything else is inherited from v2 and is a hard constraint of this backend,
 * not a choice:
 *   * no vector values (int4/float4) -- "native OpenCL narrow vector values are
 *     not implemented", so weights are read as 32-bit words;
 *   * no divergent control flow -- no `if (t == 0)` reduction, so every thread
 *     writes its own partial and the host adds TPR floats per row and applies the
 *     per-column scale; no thread-dependent loop bounds, so both loops have a
 *     constant trip count.
 *
 * Contract: K % 16 == 0, K <= KMAX (compile-time tier), N % ROWS == 0,
 * partial[n*TPR + t] = sum over that thread's chunks of W[n][k] * X[k].
 */
#ifndef KMAX
#define KMAX 1024u
#endif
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
  const uint lid = get_local_id(0);
  const uint t = lid % TPR;
  const uint r = lid / TPR;

  const uint row = get_group_id(0) * ROWS + r;
  const __global uint* w = (const __global uint*)(W + (size_t)row * KMAX);
  float acc = 0.0f;
#pragma unroll
  for (uint it = 0; it < (KMAX / 16u / TPR); ++it) {
    const uint kb = t + it * TPR;
    const uint o = kb * 4u;
    const uint wv0 = w[o + 0u];
    const uint wv1 = w[o + 1u];
    const uint wv2 = w[o + 2u];
    const uint wv3 = w[o + 3u];
    const uint off = kb * 16u;
    const float a0 = X[off + 0u];
    const float a1 = X[off + 1u];
    const float a2 = X[off + 2u];
    const float a3 = X[off + 3u];
    const float a4 = X[off + 4u];
    const float a5 = X[off + 5u];
    const float a6 = X[off + 6u];
    const float a7 = X[off + 7u];
    const float a8 = X[off + 8u];
    const float a9 = X[off + 9u];
    const float a10 = X[off + 10u];
    const float a11 = X[off + 11u];
    const float a12 = X[off + 12u];
    const float a13 = X[off + 13u];
    const float a14 = X[off + 14u];
    const float a15 = X[off + 15u];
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
