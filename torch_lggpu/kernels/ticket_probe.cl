/* Does this compiler support the ticket claim that kernels/kg8v.cl and
 * gen_fgemm32.py both rely on?
 *
 * Every attempt to run more than one work-group per dispatch has produced the
 * SAME rows: get_global_id is wave-relative on this driver, and the visit index
 * (get_group_id) only advances through the geometry record, which the launcher
 * walks serially.  The provider's answer is the ticket protocol: each wave claims
 * a counter cell and uses the claim as its work id, which is what makes their
 * gemm32_1024 image run at one wave per block in parallel.
 *
 * The claim lowers to an atomic, so it needs LGGPU_OPENCL_SIMT=1 (the provider's
 * fgemm32.cl says exactly that).  This probe only establishes whether the builtin
 * is available to us at all: if it compiles, a parallel GEMV becomes a matter of
 * claiming row segments; if it does not, the single-work-group ceiling is
 * structural for our toolchain.
 */
extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void ticket_probe(__global unsigned* cnt, __global unsigned* out, uint n) {
  const unsigned claim = __lggpu_ticket(&cnt[320], n);
  out[get_group_id(0)] = claim;
}
