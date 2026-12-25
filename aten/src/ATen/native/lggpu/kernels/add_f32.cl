// Minimal fp32 elementwise add for the G2 milestone.
//
// Deliberately guard-free: the element count is required to be a multiple of
// the work-group size by the caller, and this backend's element selector turns
// a guard into a `select` it rejects.  Also deliberately free of anything that
// lowers to `check` (see work/gate0/G2-device-kernel.md: the shipped
// ew_add_f32.lgb has six `check k vm vs` and stalls the wave for that reason).
//
// kernarg: (const float* a, const float* b, float* out) -- the launcher fills
// the offsets the image's argument records declare, so the order here is the
// order the host must use.
__kernel void add_f32(__global const float* a,
                      __global const float* b,
                      __global float* out) {
  const uint i = get_global_id(0);
  out[i] = a[i] + b[i];
}
