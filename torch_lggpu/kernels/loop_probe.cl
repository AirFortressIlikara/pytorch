/* Can a kernel loop with a RUNTIME trip count?
 *
 * ANSWER, measured 2026-11-26 in two steps, and the second step corrects the first:
 *
 *   1. COMPILING: yes.  All five forms below build (2616-3864 B).
 *   2. RUNNING: NO.  kernels/gemv_f32_b_probe.cl put the same loop in front of a
 *      working launcher and read the result back:
 *          P3  for (k = 0; k < klen; ++k) r += x[xb + k];   -> 1 of 4 waves correct
 *          P5  for (k = 0; k < 128u; ++k) r += x[xb + k];   -> 4 of 4 correct
 *          P6  const uint n = 128; for (k = 0; k < n; ++k)  -> 4 of 4 correct
 *      i.e. a trip count taken from an ARGUMENT does not execute correctly, while one
 *      the compiler can fold to a constant does.  P2 (a 64-bit address computed from
 *      klen and ncol, no loop) was 4 of 4, so it is the loop bound and not the address
 *      arithmetic.
 *
 * Consequence: the int8 GEMV family's one-image-per-K (gemv_i8_f32_v9_k1024/1536/...
 * .lgb) is a NECESSITY on this toolchain, not a performance choice, and any new kernel
 * that reduces over a length known only at runtime needs the same tiering.
 *
 * The original question this file was written for -- "can bmm's reduction length be an
 * argument?" -- is therefore answered NO, which is why the batched GEMV never worked.
 *
 * source: work/gate0/torch_lggpu/kernels/loop_probe.cl
 */
#ifndef PROBE
#define PROBE 4
#endif

__kernel void loop_probe(__global const float* a,
                         __global float* o,
                         uint n,
                         uint nb) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  float acc = 0.0f;
#if PROBE == 0
  for (uint i = 0; i < n; ++i) acc += a[i];
#elif PROBE == 1
  uint i = 0;
  while (i < n) {
    acc += a[i];
    ++i;
  }
#elif PROBE == 2
  for (uint i = lane; i < n; i += 32u) acc += a[i];
#elif PROBE == 3
  for (uint b = 0; b < nb; ++b) {
    for (uint i = 0; i < n; ++i) acc += a[b * n + i];
  }
#else
  for (uint i = 0; i < 64u; ++i) acc += a[i];
#endif
  o[lane] = acc;
}
