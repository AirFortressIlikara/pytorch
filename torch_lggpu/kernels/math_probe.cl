/* Which float math can this backend select at all?
 *
 * Context: `1.0f / x` and `exp(x)` both fail with "LLVM ERROR: Cannot select:
 * f32 = fdiv", which is why sigmoid / softmax / rsqrt / rmsnorm have no device
 * implementation (work/gate0/G7-perf.md section 16.3).  A reciprocal is the gate
 * for all of them, so this probe asks whether one can be built from only
 * mul/add/sub -- Newton-Raphson from an integer bit-trick seed, which is the
 * classic division-free form:
 *
 *   r0 = as_float(0x7EF311E0 - as_uint(x))      // bitcast seed
 *   r1 = r0 * (2 - x*r0)                        // one step, ~11 bits
 *   r2 = r1 * (2 - x*r1)                        // ~22 bits
 *
 * ...and whether the usual builtins (native_recip, exp2, sqrt, fabs) map to
 * instructions instead.
 *
 * Compile with -DPROBE=<n>, one kernel body per probe, and read the exit code:
 *   PROBE 0  native_recip     1  bitcast seed only      2  seed + 1 NR step
 *   PROBE 3  exp2             4  sqrt                   5  fabs
 *   PROBE 6  integer bit test 7  control (mul/sub only -- must always pass)
 *
 * The control matters: it proves a failure is about the operator and not about
 * the harness.  source: work/gate0/torch_lggpu/kernels/math_probe.cl
 */
#ifndef PROBE
#define PROBE 7
#endif

__kernel void math_probe(__global float* o, __global const float* x, uint n) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const float v = x[lane] + 1.5f; /* keep it positive and away from 0 */
  float r;
#if PROBE == 0
  r = native_recip(v);
#elif PROBE == 1
  r = as_float(0x7EF311E0u - as_uint(v));
#elif PROBE == 2
  const float s0 = as_float(0x7EF311E0u - as_uint(v));
  r = s0 * (2.0f - v * s0);
#elif PROBE == 3
  r = exp2(v);
#elif PROBE == 4
  r = sqrt(v);
#elif PROBE == 5
  r = fabs(-v);
#elif PROBE == 6
  r = (float)(as_uint(v) & 1u);
#elif PROBE == 8
  /* integer division / modulo: the gate for broadcast (b[i % n]) and for any
   * gather that has to split a flat index into (row, column). */
  const uint u = as_uint(v);
  r = (float)(u / 3u);
#elif PROBE == 9
  const uint u = as_uint(v);
  r = (float)(u % 3u);
#elif PROBE == 10
  r = (float)((int)v);          /* fptosi: the range reduction an exp needs */
#elif PROBE == 11
  r = (float)(int)(as_uint(v) & 7u);   /* sitofp */
#elif PROBE == 12
  r = v > 0.0f ? v : -v;        /* compare + select */
#elif PROBE == 13
  r = fmax(v, 1.0f);            /* clamp */
#else
  r = v * v - v;
#endif
  o[lane] = r;
}
