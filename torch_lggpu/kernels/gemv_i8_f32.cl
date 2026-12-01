/* int8 weights x fp32 activation GEMV for the decode shapes (m = 1).
 *
 * Design is the workspace's proven kg8v shape (kernels/kg8v.cl): one work-item
 * owns one whole output row and streams the weight row, because decode is
 * bandwidth bound -- every weight byte is read exactly once per token and the
 * arithmetic is irrelevant.  kg8v's own comment explains why the tile GEMM loses
 * here: it re-reads each B tile once per row partition, i.e. 8x the weight
 * traffic at M=512, and decode cannot amortise that.
 *
 * Differences from kg8v, both deliberate:
 *   * weights are signed int8, not uint4, so the dot is a plain signed multiply
 *     (the unsigned trick in kg8v needs the host-side correction terms and there
 *     is no reason to pay them here);
 *   * the activation is fp32 (torch's _weight_int8pack_mm contract), so the
 *     accumulator is a float and no unpacking of the activation is needed.
 *
 * Contract: K % 16 == 0, N arbitrary, Y[n] = scale[n] * sum_k W[n*K+k] * X[k].
 * One work-item per row, 32 work-items per group, groups = ceil(N / 32).
 */
__kernel void gemv_i8_f32(__global const char* W,
                          __global const float* X,
                          __global float* Y,
                          __global const float* scale,
                          uint N,
                          uint K) {
  // get_global_id(0) is wave-relative on this driver (the provider's own fp32
  // arm says so), so a dispatch cannot tell its waves apart that way.  The row is
  // therefore visit_index * WG + local_id: the visit index is get_group_id(0),
  // which the launcher advances once per entry of the geometry record, and every
  // work-item of the visit handles one row.  WG is the work-group size (256 here,
  // the largest this part takes): one visit covers 256 output rows, which is what
  // makes the dispatch wide enough to be worth one KCD packet.
#define WG 256u
  const uint n = get_group_id(0) * WG + get_local_id(0);
  // No `if (n >= N) return`: this backend rejects divergent control flow, and the
  // caller launches exactly one work-item per row (N % 32 == 0 is required there),
  // so the guard is unnecessary rather than dropped.
  const __global char* row = W + (size_t)n * K;
  // Trip count must be constant for this backend, so K is a compile-time tier:
  // LGGPU_OPENCL --options -DKMAX=<k> and the caller passes the matching image.
#ifndef KMAX
#define KMAX 1024u
#endif
  const uint nk = KMAX >> 4;  // 16-byte chunks per row
  float acc = 0.0f;
#pragma unroll
  for (uint kb = 0; kb < nk; ++kb) {
    const uint off = kb * 16;
    // Sixteen signed bytes against sixteen floats.  Kept as separate statements
    // because this backend rejects the branch/select shapes a small loop
    // produces (kg8v had the same constraint and unrolled its DOT4U the same way).
    float s0 = 0.0f;
    s0 += (float)(int)row[off + 0] * X[off + 0];
    s0 += (float)(int)row[off + 1] * X[off + 1];
    s0 += (float)(int)row[off + 2] * X[off + 2];
    s0 += (float)(int)row[off + 3] * X[off + 3];
    s0 += (float)(int)row[off + 4] * X[off + 4];
    s0 += (float)(int)row[off + 5] * X[off + 5];
    s0 += (float)(int)row[off + 6] * X[off + 6];
    s0 += (float)(int)row[off + 7] * X[off + 7];
    s0 += (float)(int)row[off + 8] * X[off + 8];
    s0 += (float)(int)row[off + 9] * X[off + 9];
    s0 += (float)(int)row[off + 10] * X[off + 10];
    s0 += (float)(int)row[off + 11] * X[off + 11];
    s0 += (float)(int)row[off + 12] * X[off + 12];
    s0 += (float)(int)row[off + 13] * X[off + 13];
    s0 += (float)(int)row[off + 14] * X[off + 14];
    s0 += (float)(int)row[off + 15] * X[off + 15];
    acc += s0;
  }
  Y[n] = acc * scale[n];
}
