/* REFUTED / DO NOT SHIP -- kept only as the record of a measured negative.
 *
 * This is the four-operator image that seemed like an obvious simplification
 * (one image, one ticket protocol, an `op` scalar instead of one image per
 * operator).  It is 14840 B with 14656 B of instructions, and on this carrier
 * that is the problem:
 *
 *   n = 8960   (18 waves)  0.2177 ms  vs 0.0532 for the 2856 B single-op image
 *   n = 65536  (128 waves) 1.9668 ms  AND 4096 of 65536 elements WRONG
 *   n = 32768  (64 waves)  2080 of 32768 elements wrong, first bad index 20960
 *
 * The first bad element always lands in the last CHUNK iteration (j=15) of some
 * wave and only appears once the wave count passes ~40.  The image header, the
 * argument table (6 args, `op` at offset 36, kernarg 140 -- the same as the
 * 5-argument image) and the geometry were all checked, so this is the carrier
 * punishing a large code path, not a wiring mistake.  It also explains why the
 * empty-body probe of G6 section 10 still cost 0.241 ms per dispatch.
 *
 * The family that shipped instead is kernels/ew_op_f32_tk.cl with -DOP=0..3,
 * one small image per operator, cached by path in the host
 * (`EwImageFor`).  Measurements: work/gate0/G7-perf.md section 16.2.
 *
 * kernarg: (const float* a, const float* b, float* out, unsigned* cnt, uint n, uint op)
 */
#ifndef CHUNK
#define CHUNK 16u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void ew_f32(__global const float* a,
                     __global const float* b,
                     __global float* out,
                     __global unsigned* cnt,
                     uint n,
                     uint op) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint base = claim * (32u * CHUNK) + lane;
#pragma unroll
  for (uint j = 0; j < CHUNK; ++j) {
    const uint i = base + j * 32u;
    const uint k = i < n ? i : (n - 1u);
    const float x = a[k];
    const float y = b[k];
    float r;
    if (op == 1u) {
      r = x * y;
    } else if (op == 2u) {
      r = x > 0.0f ? x : 0.0f;
    } else if (op == 3u) {
      r = x - y;
    } else {
      r = x + y;
    }
    out[k] = r;
  }
}
