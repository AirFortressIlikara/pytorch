/* Discriminator, not a kernel: same signature, same argument slots and the same
 * ticket protocol as kernels/gemv_i8_f32_v7.cl, but it writes a constant.  If
 * the bench still reports allclose=True with this image selected through
 * LGGPU_TORCH_GEMV_IMAGE, the v7 launcher is not the path that ran. */
#ifndef KMAX
#define KMAX 1024u
#endif
#define MAXCLAIM 1024u

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

__kernel void gemv_i8_f32(__global const uint* Wp,
                          __global const float* X,
                          __global float* Y,
                          __global const float* S,
                          __global unsigned* cnt,
                          uint N) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint col0 = claim * 32u + lane;
  const uint col = col0 < N ? col0 : (N - 1u);
  Y[col] = 12345.0f + (float)(int)X[0] + (float)(int)Wp[0] + (float)(int)cnt[0] +
           (float)(int)col + S[0];
}
