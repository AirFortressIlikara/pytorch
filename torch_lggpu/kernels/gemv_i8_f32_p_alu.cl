/* Probe, not a kernel we ship: is the v7 GEMV limited by its arithmetic or by
 * its memory traffic?
 *
 * Same ticket protocol, same 8 weight loads and 32 activation loads per
 * k-block, same buffers and geometry as kernels/gemv_i8_f32_v7.cl, but the
 * per-weight work drops from (shift, convert, fma) to one accumulate per WORD
 * plus adds that keep the remaining activation loads alive.  That takes the
 * instruction count per k-block from ~424 to ~72 with the memory traffic
 * unchanged.
 *
 *   probe fast  -> the op is ALU bound and the fix is fewer ops per weight
 *   probe same  -> the op is memory bound and the fix is a better access shape
 *
 * Build with the same recipe as v7 (LGGPU_OPENCL_SIMT=1, --abi 5,
 * -DKMAX=<k>) and select it with LGGPU_TORCH_GEMV_IMAGE=<path>.
 */
#ifndef KMAX
#define KMAX 1024u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 1024u
#endif
#define BLOCKS (KMAX / 32u)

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
  float acc0 = 0.0f, acc1 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    const __global uint* wp = Wp + (size_t)kb * 8u * N + col;
    // Eight weight loads: one convert+fma each instead of four.
    acc0 += (float)(int)wp[0u * N] * xp[0];
    acc0 += (float)(int)wp[1u * N] * xp[4];
    acc0 += (float)(int)wp[2u * N] * xp[8];
    acc0 += (float)(int)wp[3u * N] * xp[12];
    acc0 += (float)(int)wp[4u * N] * xp[16];
    acc0 += (float)(int)wp[5u * N] * xp[20];
    acc0 += (float)(int)wp[6u * N] * xp[24];
    acc0 += (float)(int)wp[7u * N] * xp[28];
    // The other 24 activation loads stay: a pure add each, so the 32 loads per
    // k-block are still issued and cannot be optimised away.
    acc1 += xp[1] + xp[2] + xp[3] + xp[5] + xp[6] + xp[7] + xp[9] + xp[10];
    acc1 += xp[11] + xp[13] + xp[14] + xp[15] + xp[17] + xp[18] + xp[19];
    acc1 += xp[21] + xp[22] + xp[23] + xp[25] + xp[26] + xp[27];
    acc1 += xp[29] + xp[30] + xp[31];
  }
  Y[col] = (acc0 + acc1) * S[col];
}
