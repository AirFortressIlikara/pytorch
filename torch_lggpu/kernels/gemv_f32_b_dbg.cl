/* Debug kernel: prove which (batch, strip) pairs actually reach the hardware.
 *
 * Same 8-argument signature as gemv_f32_b so the existing LaunchGemvF32B fills the
 * packet unchanged; the body is replaced by two stores.  This is the experiment
 * G7-perf.md 27.3 said the next bmm attempt had to start with, because a batched
 * GEMV needs a work index that is dense by construction and the ticket's claims
 * turned out not to be (a 4-wave dispatch wrote batches 0 and 2 only).
 *
 * With tickets: if all lanes of a wave receive ONE claim, every lane writes the same
 * word and out[0..nclaim-1] must hold the exact meta encodings the host built.
 * With per-lane claims, all 32 lanes write different entries, which shows up as
 * out[] holding a permutation of a much larger index range.  Either way the array
 * tells us what the hardware actually ran.
 *
 *   out[claim] = meta[claim]        (encoded (batch << 16) | strip)
 *   out[nclaim + claim] = 0xa5a5     (a second marker, to catch a claim running twice)
 *
 * source: work/gate0/torch_lggpu/kernels/gemv_f32_b_dbg.cl
 */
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
  out[c] = (float)meta[c];
  out[nclaim + c] = (float)claim;
}
