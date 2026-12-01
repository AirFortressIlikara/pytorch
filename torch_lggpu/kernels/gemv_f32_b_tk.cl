/* Batched fp32 GEMV: out[b][n] = sum_k x[b][k] * W[b][k][n].
 *
 * This is what decode attention needs twice per layer:
 *   attn_weights = torch.matmul(q, k.transpose(2, 3))   # [B,1,d] @ [B,d,t]
 *   attn_output  = torch.matmul(attn_weights, v)        # [B,1,t] @ [B,t,d]
 * i.e. M = 1 per batch, which is a GEMV per head.  The reduction length is the
 * KV-cache length, so it changes every token -- which is why this kernel takes
 * `klen` as an ARGUMENT.  That is only possible because a loop with a runtime trip
 * count compiles on this backend (kernels/loop_probe.cl PROBE 0-3: plain for,
 * while, lane-strided and nested runtime loops all build); the GEMV family's
 * compile-time KMAX tiers are a performance choice, not a requirement.
 *
 * The one thing that does NOT compile is an integer divide by a runtime value
 * ("phase 2 models only constant-divisor integer division: udiv"), and the mapping
 * from a wave's claim to (batch, strip) would need exactly that.  So the host
 * builds the mapping instead: meta[claim] = (b << 16) | strip.  The host launches
 * exactly nclaim waves and the ticket hands out 0..nclaim-1, so every index is
 * valid; no clamping is needed.
 *
 * Access pattern is the GEMV family's: for a fixed k, the 32 lanes of a wave read
 * 32 consecutive floats of the row, and the CL column groups are 32 floats apart,
 * so a wave touches 32*CL contiguous floats (CL=4 -> 512 B) per row.
 *
 * kernarg: (const float* w, const float* x, float* out,
 *           const uint* meta, unsigned* cnt,
 *           uint ncol, uint klen, uint nclaim)
 * -- 5 pointers + 3 scalars.  w is [nbatch][klen][ncol] contiguous, x is
 * [nbatch][klen], out is [nbatch][ncol].
 */
#ifndef CL
#define CL 4u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif
/* KMAX 0 = loop with the runtime bound `klen`.  A non-zero KMAX = a literal bound
 * with a guard, i.e. one image per reduction-length tier.
 *
 * STATUS 2026-11-26: REFUTED, not registered (G7-perf.md 27).  The first version of
 * this header blamed the runtime loop bound; that was WRONG and is corrected here.
 * Measured afterwards: both bound forms fail identically, and the real signature is
 *   - one wave (1 batch) is EXACT, 4 waves leave batches 1 and 3 never written,
 *   - a FIXED ~16.5 ms per dispatch regardless of wave count (1 wave = 16.8 ms),
 *   - the same failure with get_group_id(0) instead of the ticket, and with the
 *     shared scratch zeroed before the dispatch,
 *   - vgpr=127, i.e. the register ceiling, which makes spilling the leading suspect.
 * The next attempt must first get vgpr well down (fewer pointer args, CL=1, no
 * `meta` indirection) and prove on a 1-wave shape that it is both exact and cheap. */
#ifndef USE_GID
#define USE_GID 0
#endif
#ifndef KMAX
#define KMAX 0u
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);
/* The image pointer type: on this target a `__global` pointer is 64-bit and the
 * width is baked into the argument record, so the calls below stay 8-byte. */

__kernel void gemv_f32_b(__global const float* w,
                         __global const float* x,
                         __global float* out,
                         __global const uint* meta,
                         __global unsigned* cnt,
                         uint ncol,
                         uint klen,
                         uint nclaim) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
#if USE_GID
  /* get_group_id instead of the ticket.  Measured 2026-11-26: with the ticket, a
   * 4-wave dispatch (4 batches, 1 strip each) left batches 1 and 3 UNWRITTEN and
   * produced batches 0 and 2 exactly -- i.e. the claims handed out were 0, 2, 4, 6,
   * not 0..3.  A kernel that maps claim -> (batch, strip) therefore cannot use the
   * ticket; the work-group index is dense by construction (one group = one wave). */
  const uint claim = (uint)get_group_id(0);
#else
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
#endif
  const uint c = claim < nclaim ? claim : (nclaim - 1u);
  const uint m = meta[c];
  const uint b = m >> 16;
  const uint s = m & 0xffffu;
  const uint base = s * (32u * CL) + lane;
  const size_t wb = (size_t)b * (size_t)klen * (size_t)ncol;
  const size_t xb = (size_t)b * (size_t)klen;
  const size_t ob = (size_t)b * (size_t)ncol;

  float acc[CL];
#pragma unroll
  for (uint j = 0; j < CL; ++j) acc[j] = 0.0f;

#if KMAX > 0
  for (uint k = 0; k < (unsigned)KMAX; ++k) {
    if (k >= klen) break;
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
#pragma unroll
    for (uint j = 0; j < CL; ++j) {
      const uint col = base + j * 32u;
      if (col < ncol) acc[j] += xv * w[row + col];
    }
  }
#else
  for (uint k = 0; k < klen; ++k) {
    const float xv = x[xb + k];
    const size_t row = wb + (size_t)k * (size_t)ncol;
#pragma unroll
    for (uint j = 0; j < CL; ++j) {
      const uint col = base + j * 32u;
      if (col < ncol) acc[j] += xv * w[row + col];
    }
  }
#endif

#pragma unroll
  for (uint j = 0; j < CL; ++j) {
    const uint col = base + j * 32u;
    if (col < ncol) out[ob + col] = acc[j];
  }
}
