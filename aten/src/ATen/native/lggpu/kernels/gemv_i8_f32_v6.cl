/* int8 weights x fp32 activation GEMV, fourth version: one claim per work-group.
 *
 * v3 was correct but stuck at ~0.40 ms at 1x1024x1024 against the CPU's 0.31 ms,
 * and three separate optimisations (dropping the local staging, sweeping
 * TPR/ROWS, caching the weight upload) all measured the SAME number.  The reason
 * is structural: on this driver get_global_id is wave-relative and the visit
 * index (get_group_id) only advances through the geometry record, which the
 * launcher walks serially -- so a dispatch runs ONE 256-thread work-group and the
 * n/ROWS row segments go one after another, leaving DRAM latency unhidden
 * (measured ~2 GB/s against the 9.5 GB/s streaming ceiling).
 *
 * v4 breaks that with the ticket protocol, which is how the provider's own
 * gemm32_1024 image gets one wave per block in parallel.  Each work-group claims
 * a counter cell and the claim names its row segment; the launcher dispatches
 * one work-group per segment (grid = wg * segments) and the host zeroes the
 * counter page before every dispatch so claims start at 0.
 *
 * The claim lowers to an atomic, so the image must be built with
 * LGGPU_OPENCL_SIMT=1 (gen_fgemm32.py says the same thing about its ticket
 * images).  A claim past the segment count is clamped by the caller's grid, so
 * the kernel reads `claim * ROWS` directly.
 *
 * Unchanged from v3: no vector values ("native OpenCL narrow vector values are
 * not implemented"), no divergent control flow (no `if (t == 0)` reduction; the
 * host adds TPR partials per row), constant loop trip counts, TPR threads per row
 * on adjacent 16-byte chunks.
 *
 * Contract: K % 16 == 0, K <= KMAX, N % ROWS == 0, grid = NLOCAL * (N / ROWS),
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

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void gemv_i8_f32(__global const char* W,
                          __global const float* X,
                          __global float* partial,
                          __global unsigned* cnt,
                          uint N,
                          uint K) {
  const uint lid = get_local_id(0);
  const uint t = lid % TPR;
  const uint r = lid / TPR;

  // One claim per lane, each from its OWN counter cell (cnt[320 + lane*8] is the
  // layout gen_fgemm32.py uses).  Every group advances every cell by exactly one,
  // so all lanes of a group read the same claim without needing
  // __lggpu_first_lane -- and the workspace's own note on this family says that
  // touching first_lane breaks the claim ("原子认领：单独用是对的，一碰 first_lane 就毁").
  const unsigned claim = __lggpu_ticket(&cnt[320 + lid * 8u], (N + ROWS - 1u) / ROWS);
  const uint seg = claim;

  const uint row = seg * ROWS + r;
  // 64-bit word loads: two per 16-byte chunk instead of four 32-bit ones, i.e.
  // half as many load instructions for the same bytes.  128-bit vectors are not
  // available on this compiler ("native OpenCL narrow vector values are not
  // implemented"), so a ulong is the widest single load it will take.
  const __global ulong* w = (const __global ulong*)(W + (size_t)row * KMAX);
  float acc = 0.0f;
#pragma unroll
  for (uint it = 0; it < (KMAX / 16u / TPR); ++it) {
    // Contiguous per thread: thread t owns bytes [t*CHUNKS*16, (t+1)*CHUNKS*16) of
    // the row, so its own stream is sequential (one 128-byte span at TPR = 8,
    // KMAX = 1024) while the TPR threads of a row still cover the row end to end.
    // The strided form (t + it*TPR) was measured at the same 3 GB/s, so this is
    // the shape that tests whether the strided per-thread stream was the limit.
    const uint kb = t * (KMAX / 16u / TPR) + it;
    const uint o = kb * 2u;
    const ulong wq0 = w[o + 0u];
    const ulong wq1 = w[o + 1u];
    const uint wv0 = (uint)(wq0 & 0xffffffffu);
    const uint wv1 = (uint)(wq0 >> 32);
    const uint wv2 = (uint)(wq1 & 0xffffffffu);
    const uint wv3 = (uint)(wq1 >> 32);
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
