// Minimal fp32 elementwise add with a kernel-side completion bitmap.
//
// The bitmap is the fix for a measured problem: the driver's completion word is
// written ~100 ms after a dispatch (sometimes 80 us), while our submission
// itself costs 0.24 ms, and the CP fetch timestamp (completion word 4) changes
// at *fetch* time -- waiting on it reads results too early (measured: one of
// four results wrong on a slow kernel).  So each work-item publishes its own
// "I am past the store" flag and the host polls that instead: strict (every
// item is accounted for) and fast (the bitmap is CPU-mapped, UMA).
//
// Guard-free on purpose: the caller launches exactly one item per element and
// requires the count to be a multiple of the work-group size.
__kernel void add_f32(__global const float* a,
                      __global const float* b,
                      __global float* out,
                      __global uchar* flags) {
  const uint i = get_global_id(0);
  out[i] = a[i] + b[i];
  // No mem_fence: this backend rejects the OpenCL call ("LGGPU OpenCL call is
  // not implemented: _Z9mem_fencej"), so ordering between the output store and
  // this flag rests on the hardware keeping one work-item's stores in program
  // order.  The host re-reads the output after the bitmap fills, and the
  // acceptance run compares every element, so a reordering fault would show up
  // as a wrong value rather than silently.
  flags[i] = (uchar)1;
}
