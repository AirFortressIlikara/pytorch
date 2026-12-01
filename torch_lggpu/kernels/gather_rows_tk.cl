/* Gather rows: out[i] = src[idx[i / cols] * cols + (i % cols)]
 *
 * This is at::index_select(dim=0) on a 2-D table, which is what nn.Embedding
 * calls.  It matters far more than its size suggests: the unregistered op goes
 * through cpu_fallback, which copies EVERY tensor argument to the host -- so a
 * decode loop would copy the whole embedding table once per token (vocab 151936
 * x hidden 1536: 233 MB int8, 933 MB fp32) to fetch ONE row.
 *
 * The integer divide and modulo below are the reason this kernel did not exist
 * earlier: the carrier has no fdiv, and I had assumed integer division shared
 * that fate.  It does not -- kernels/math_probe.cl PROBE 8/9 show udiv and urem
 * compile (only the FLOAT divide is unselectable), PROBE 10/11 show fptosi and
 * sitofp work, PROBE 12/13 show compare+select and fmax work.
 *
 * Contract: `idx` is int64 (ulong here -- the widest scalar load this backend
 * has), `src` is [rows, cols] contiguous, `out` is [nidx, cols] contiguous, and
 * `nout = nidx * cols`.  Guard-free like the rest: out-of-range flat indices
 * CLAMP onto the last output element, which is idempotent because several lanes
 * writing nout-1 write the same gathered value.
 *
 * ESIZE picks the element type: 4 = fp32, 1 = int8.
 */
#ifndef ESIZE
#define ESIZE 4
#endif
#ifndef CHUNK
#define CHUNK 16u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif

#if ESIZE == 4
typedef float elem_t;
#else
typedef char elem_t;
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void gather_rows(__global const elem_t* src,
                          __global const ulong* idx,
                          __global elem_t* out,
                          __global unsigned* cnt,
                          uint nout,
                          uint cols) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint base = claim * (32u * CHUNK) + lane;
#pragma unroll
  for (uint j = 0; j < CHUNK; ++j) {
    const uint i0 = base + j * 32u;
    const uint i = i0 < nout ? i0 : (nout - 1u);
    const uint row = i / cols;
    const uint col = i % cols;
    out[i] = src[(uint)idx[row] * cols + col];
  }
}
