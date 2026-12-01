/* fp32 elementwise add over the ticket protocol: each WAVE claims a slice of
 * 32*CHUNK elements, which is what makes the op parallel across waves.
 *
 * Why a ticket: the compiled kernel walks its record's `groups` serially, and
 * `get_global_id` does not encode which wave is asking, so the only launch that
 * stays correct with more than one wave is one where the work index comes from
 * the ticket rather than from the id.  With one wave the same work took 1.04 ms
 * at n = 65536 (work/gate0/G7-perf.md); the wave count is the only difference
 * here, and the slice is claimed per wave exactly as the gemv family does it.
 *
 * kernarg: (const float* a, const float* b, float* out, unsigned* cnt, uint n)
 * -- the launcher fills the offsets the image's argument records declare.
 *
 * Guard-free like the rest of this backend: out-of-range indices CLAMP onto the
 * last element instead of returning (divergent control flow is rejected), and
 * a clamp is idempotent here because several lanes writing n-1 write the same
 * value.  The host zeroes `cnt` before each dispatch.
 */
#ifndef CHUNK
#define CHUNK 16u
#endif
/* Literal ticket bound: one dispatch covers at most MAXCLAIM * 32 * CHUNK
 * elements (4096 * 512 = 2 M).  The host chunks anything larger. */
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void add_f32(__global const float* a,
                      __global const float* b,
                      __global float* out,
                      __global unsigned* cnt,
                      uint n) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint base = claim * (32u * CHUNK) + lane;
#pragma unroll
  for (uint j = 0; j < CHUNK; ++j) {
    const uint i = base + j * 32u;
    const uint k = i < n ? i : (n - 1u);
    out[k] = a[k] + b[k];
  }
}
