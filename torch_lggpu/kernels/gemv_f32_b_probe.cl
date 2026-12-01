/* Bisect the body of gemv_f32_b with the launcher held fixed.
 *
 * G7-perf.md 30 established with kernels/gemv_f32_b_dbg.cl that LaunchGemvF32B, the
 * ABI-5 geometry, the ticket page and the meta table are all correct (a 12-wave
 * dispatch produced claims 0..11 and the exact meta encodings, in 0.281 ms), so the
 * fault in the batched GEMV is inside the arithmetic.  This image has the SAME
 * 8-argument signature and adds one piece at a time:
 *
 *   P0  out[c] = x[0]                                  scalar load through x
 *   P1  out[c] = w[0]                                  scalar load through w
 *   P2  out[c] = w[(klen-1)*ncol + ncol-1]             izextent / address arithmetic
 *   P3  s = sum_k x[k]                                 runtime-bounded loop
 *   P4  s_j = sum_k x[k]*w[k*ncol + base+j*32]         the real body (CL accumulators)
 *
 * Each variant writes to out[c], so the harness reads back exactly what the wave saw.
 * source: work/gate0/torch_lggpu/kernels/gemv_f32_b_probe.cl
 */
#ifndef P
#define P 0
#endif
#ifndef CL
#define CL 4u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void gemv_f32_b(__global const float* w,
                         __global const float* x,
                         __global float* out,
                         __global const uint* meta,
                         __global unsigned* cnt,
                         uint ncol,
                         uint klen,
                         uint nclaim) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint c = claim < nclaim ? claim : (nclaim - 1u);
  const uint m = meta[c];
  const uint b = m >> 16;
  const uint s = m & 0xffffu;
  const uint base = s * (32u * CL) + lane;
  const size_t wb = (size_t)b * (size_t)klen * (size_t)ncol;
  const size_t xb = (size_t)b * (size_t)klen;
  float r = 0.0f;
#if P == 0
  r = x[0];
#elif P == 1
  r = w[0];
#elif P == 2
  r = w[wb + (size_t)(klen - 1u) * (size_t)ncol + (size_t)(ncol - 1u)];
#elif P == 3
  for (uint k = 0; k < klen; ++k) r += x[xb + k];
#elif P == 5
  /* Same sum, LITERAL bound (klen is guaranteed 128 in this probe).  P3 vs P5 is
   * the whole question: if the literal form is correct, the fix is one image per
   * reduction-length tier -- the same trade the int8 GEMV family already makes. */
  for (uint k = 0; k < 128u; ++k) r += x[xb + k];
#elif P == 21
  /* The proven int8 GEMV shape (kernels/gemv_i8_f32_v9.cl:59-78), adapted to fp32
   * weights: a per-BLOCK pointer, then a compile-time unrolled run of loads whose
   * runtime scale is the row stride.  Every runtime term lives in the pointer; every
   * in-loop offset is a compile-time constant.  P18 (the same arithmetic as flat index
   * expressions) is wrong, so this is the test of whether the SHAPE is the difference. */
  const __global float* wb21 = w + wb + (size_t)base;
  for (uint kb = 0; kb < 16u; ++kb) {
    const __global float* wq = wb21 + (size_t)kb * 8u * (size_t)ncol;
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const float xv = x[xb + kb * 8u + q];
      r += xv * wq[(size_t)q * (size_t)ncol];
    }
  }
#elif P == 17
  /* w read once per iteration, strided by ncol, NO runtime column: the sum of
   * COLUMN 0 of this batch.  P15 (contiguous w) is the row; this is the column. */
  for (uint k = 0; k < 128u; ++k) r += w[wb + (size_t)(k * ncol)];
#elif P == 18
  /* P17 plus the runtime column `base` (== lane): lane L sums column L, so the
   * expected value is one of the 32 column sums (checked with "any lane"). */
  for (uint k = 0; k < 128u; ++k) r += w[wb + (size_t)(k * ncol) + (size_t)base];
#elif P == 15
  /* P5's exact shape, but reading w (the FIRST pointer argument) instead of x (the
   * second).  P5 (loop over x) is 4 of 4 correct; every variant that reads w inside a
   * loop is wrong; P2 (one w read, no loop) is correct.  This separates "reads w in a
   * loop" from "stride/index arithmetic". */
  for (uint k = 0; k < 128u; ++k) r += w[wb + k];
#elif P == 16
  /* The mirror image: read x with the strided index w used, staying in bounds because
   * this probe is dispatched with ncol == klen == 128. */
  for (uint k = 0; k < 128u; ++k) r += x[xb + (size_t)(k * ncol)];
#elif P == 14
  /* P8 with the x value hoisted OUT of the loop: only ONE distinct pointer is loaded
   * inside the body.  If this is exact, the defect is "two different loads in one loop
   * iteration" and the fix is the int8 GEMV's structure (load a tile of x into registers,
   * then loop the weights against it). */
  const float xv14 = x[xb];
  float r14 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    r14 += xv14 * w[wb + (size_t)(k * ncol) + (size_t)base];
  }
  r = r14;
#elif P == 12
  /* P8 with the row address advanced by a POINTER INCREMENT instead of a 64-bit
   * multiply by ncol inside the loop.  P8 (the multiply) fails, P5 (no w load) works,
   * P2 (the same multiply, outside any loop) works -- so the suspect is the in-loop
   * 64-bit multiply. */
  float r12 = 0.0f;
  const __global float* wp = w + wb + (size_t)base;
  for (uint k = 0; k < 128u; ++k) {
    r12 += x[xb + k] * wp[0];
    wp += ncol;
  }
  r = r12;
#elif P == 13
  /* Same as P8 but the row offset is computed with 32-bit arithmetic and only then
   * widened: (size_t)(k * ncol) instead of (size_t)k * (size_t)ncol. */
  float r13 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    r13 += x[xb + k] * w[wb + (size_t)(k * ncol) + (size_t)base];
  }
  r = r13;
#elif P == 8
  /* One scalar accumulator, one w load per iteration, NO guard: the smallest step
   * from the working P5 towards the real body. */
  float r8 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    r8 += x[xb + k] * w[wb + (size_t)k * (size_t)ncol + (size_t)base];
  }
  r = r8;
#elif P == 9
  /* P8 plus the guard, still one accumulator. */
  float r9 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    if (base < ncol) r9 += x[xb + k] * w[wb + (size_t)k * (size_t)ncol + (size_t)base];
  }
  r = r9;
#elif P == 10
  /* Two accumulators as plain scalars, two loads per iteration. */
  float a0 = 0.0f, a1 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
    a0 += xv * w[row + (size_t)base];
    a1 += xv * w[row + (size_t)(base + 32u)];
  }
  r = a0 + a1;
#elif P == 11
  /* Four accumulators as plain scalars (NOT an array), four loads per iteration:
   * the real body minus `acc[CL]`. */
  float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
    b0 += xv * w[row + (size_t)base];
    b1 += xv * w[row + (size_t)(base + 32u)];
    b2 += xv * w[row + (size_t)(base + 64u)];
    b3 += xv * w[row + (size_t)(base + 96u)];
  }
  r = b0 + b1 + b2 + b3;
#elif P == 7
  /* The real body, with the trip count folded to a constant instead of read from
   * the `klen` argument (P3 vs P5/P6 showed that is the difference).  klen is still
   * used for the batch strides -- that is address arithmetic, not a loop bound. */
  float acc7[CL];
#pragma unroll
  for (uint j = 0; j < CL; ++j) acc7[j] = 0.0f;
  for (uint k = 0; k < 128u; ++k) {
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
#pragma unroll
    for (uint j = 0; j < CL; ++j) {
      const uint col = base + j * 32u;
      if (col < ncol) acc7[j] += xv * w[row + col];
    }
  }
  r = acc7[0];
#elif P == 6
  /* Literal bound, but the trip count still comes from a REGISTER (klen-1) so the
   * loop cannot be fully unrolled: this separates "literal constant" from
   * "constant foldable at compile time". */
  const uint n = 128u;
  for (uint k = 0; k < n; ++k) r += x[xb + k];
#else
  float acc[CL];
#pragma unroll
  for (uint j = 0; j < CL; ++j) acc[j] = 0.0f;
  for (uint k = 0; k < klen; ++k) {
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
#pragma unroll
    for (uint j = 0; j < CL; ++j) {
      const uint col = base + j * 32u;
      if (col < ncol) acc[j] += xv * w[row + col];
    }
  }
  r = acc[0];
#endif
  out[c] = r;
}
