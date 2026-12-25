/* One fp32 elementwise image per operator, from ONE source, selected by -DOP.
 *
 * The body is add_f32_tk.cl's with the operator replaced, and the reason it is
 * one source per operator rather than one image with an `op` selector is
 * measured, not stylistic: a 14840 B four-operator image (kernels/ew_f32_tk.cl)
 * ran 4.1x slower at 18 waves and 18.3x at 128 than this 2856 B shape, and
 * returned WRONG values once the wave count passed ~40 (n = 65536: 4096 of 65536
 * elements wrong, the first one in the last iteration of wave 40).  The same
 * shape built small is exact and fast at every size measured
 * (n = 8960 / 65536 / 262144 -> 0.0532 / 0.1076 / 0.3435 ms, all bit-equal to
 * the CPU).  So: one operator per image, and the host keeps every variant
 * resident because switching images by reloading costs ~0.5 ms per switch.
 *
 *   OP 0  out = a + b        -> add_f32_tk.lgb   (built from add_f32_tk.cl, the
 *                                                 image every acceptance test has
 *                                                 exercised since G7; not rebuilt)
 *   OP 1  out = a * b        -> mul_f32_tk.lgb
 *   OP 2  out = max(a, 0)    -> relu_f32_tk.lgb  (b unread)
 *   OP 3  out = a - b        -> sub_f32_tk.lgb
 *
 * There is no sigmoid here on purpose: this backend cannot select an fdiv, so
 * 1/(1+exp(-x)) does not compile (LLVM ERROR: Cannot select: f32 = fdiv ...), and
 * exp() alone expands into a sequence that also needs one.  That is the real
 * reason the sigmoid/softmax/rsqrt chains stay on the host.
 *
 * kernarg: (const float* a, const float* b, float* out, unsigned* cnt, uint n)
 * Guard-free: out-of-range indices clamp onto the last element, which is
 * idempotent because several lanes writing n-1 write the same value.
 */
#ifndef OP
#define OP 1u
#endif
#ifndef CHUNK
#define CHUNK 16u
#endif
/* Literal ticket bound: one dispatch covers at most MAXCLAIM * 32 * CHUNK
 * elements (4096 * 512 = 2 M).  The host chunks anything larger. */
#ifndef MAXCLAIM
#define MAXCLAIM 4096u
#endif

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void ew_op_f32(__global const float* a,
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
#if OP == 0
    out[k] = a[k] + b[k];
#elif OP == 1
    out[k] = a[k] * b[k];
#elif OP == 2
    out[k] = !(a[k] <= 0.0f) ? a[k] : 0.0f; /* NaN must propagate */
#else
    out[k] = a[k] - b[k];
#endif
  }
}
