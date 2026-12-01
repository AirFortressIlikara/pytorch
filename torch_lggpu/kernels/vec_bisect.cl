/* Bisect for the "native OpenCL narrow vector values are not implemented"
 * diagnostic that the v7 GEMV hits.  One kernel per test, selected with
 * --kernel, so a failure names the exact shape rather than a line number.
 *
 * Results so far (compile_opencl.py --abi 5, LGGPU_OPENCL_SIMT=1):
 *   p_v1 int4 at a dynamic index, straight line              ok
 *   p_v2 int4 inside a loop, BLOCKS = 2                     ok
 *   p_v3 two int4 loads in one iteration                     ok
 *   p_v5 eight live int4 + as_float, BLOCKS = 2              ok
 *   p_v6 64-bit vector index                                ok
 * so neither the vector load, nor the dynamic index, nor
 * eight live vectors is the trigger; p_v5b below adds the only thing p_v5
 * lacked -- all 32 terms of the k-block used.
 */
#ifndef BLOCKS
#define BLOCKS 2u
#endif

/* p_v5: 8 live int4 + as_float, three terms only. */
__kernel void p_v5(__global const int4* W, __global const int4* X,
                   __global float* Y, uint N) {
  const uint col = 3u;
  const __global int4* w = W + col;
  float acc = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global int4* xp = X + kb * 8u;
    const int4 xa = xp[0], xb = xp[1], xc = xp[2], xd = xp[3];
    const int4 xe = xp[4], xf = xp[5], xg = xp[6], xh = xp[7];
    const int4 wa = w[(kb * 2u) * N];
    acc += (float)((wa.x << 24) >> 24) * as_float(xa.x);
    acc += (float)((wa.w << 24) >> 24) * as_float(xh.w);
    acc += (float)((xb.x << 24) >> 24) * as_float(xf.z);
  }
  Y[col] = acc;
}

#define WB(wv, sh) ((float)(int)(signed char)(((wv) >> (sh)) & 0xff))
#define DOT4(wv, xv)                                                        \
  (WB(wv, 0) * as_float((xv).x) + WB(wv, 8) * as_float((xv).y) +            \
   WB(wv, 16) * as_float((xv).z) + WB(wv, 24) * as_float((xv).w))

/* p_v5b: the eight vectors are live but only ONE is used per iteration step,
 * and all four of its components are consumed (p_v5 used one each). */
__kernel void p_v5b(__global const int4* W, __global const int4* X,
                    __global float* Y, uint N) {
  const uint col = 3u;
  const __global int4* w = W + col;
  float acc = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global int4* xp = X + kb * 8u;
    const int4 wa = w[(kb * 2u) * N];
    const int4 xa = xp[0];
    acc += DOT4(wa.x, xa);
  }
  Y[col] = acc;
}

/* p_v5c: one live vector at a time, eight DOT4 groups, four accumulators --
 * the shape kernels/gemv_i8_f32_v7.cl uses. */
__kernel void p_v5c(__global const int4* W, __global const int4* X,
                    __global float* Y, __global const float* S, uint N) {
  const uint col = 3u;
  const __global int4* w = W + col;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global int4* xp = X + kb * 8u;
    int4 xv;
    int4 wv = w[(kb * 2u) * N];
    xv = xp[0]; acc0 += DOT4(wv.x, xv);
    xv = xp[1]; acc1 += DOT4(wv.y, xv);
    xv = xp[2]; acc2 += DOT4(wv.z, xv);
    xv = xp[3]; acc3 += DOT4(wv.w, xv);
    wv = w[(kb * 2u + 1u) * N];
    xv = xp[4]; acc0 += DOT4(wv.x, xv);
    xv = xp[5]; acc1 += DOT4(wv.y, xv);
    xv = xp[6]; acc2 += DOT4(wv.z, xv);
    xv = xp[7]; acc3 += DOT4(wv.w, xv);
  }
  Y[col] = ((acc0 + acc1) + (acc2 + acc3)) * S[col];
}

/* p_v5d: same arithmetic, but every activation component comes from a scalar
 * float load (the broadcast form) -- no vector value anywhere. */
__kernel void p_v5d(__global const int4* W, __global const float* X,
                    __global float* Y, __global const float* S, uint N) {
  const uint col = 3u;
  const __global int4* w = W + col;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    int4 wv = w[(kb * 2u) * N];
    acc0 += WB(wv.x, 0) * xp[0] + WB(wv.x, 8) * xp[1] + WB(wv.x, 16) * xp[2] +
            WB(wv.x, 24) * xp[3];
    acc1 += WB(wv.y, 0) * xp[4] + WB(wv.y, 8) * xp[5] + WB(wv.y, 16) * xp[6] +
            WB(wv.y, 24) * xp[7];
    acc2 += WB(wv.z, 0) * xp[8] + WB(wv.z, 8) * xp[9] + WB(wv.z, 16) * xp[10] +
            WB(wv.z, 24) * xp[11];
    acc3 += WB(wv.w, 0) * xp[12] + WB(wv.w, 8) * xp[13] +
            WB(wv.w, 16) * xp[14] + WB(wv.w, 24) * xp[15];
    wv = w[(kb * 2u + 1u) * N];
    acc0 += WB(wv.x, 0) * xp[16] + WB(wv.x, 8) * xp[17] +
            WB(wv.x, 16) * xp[18] + WB(wv.x, 24) * xp[19];
    acc1 += WB(wv.y, 0) * xp[20] + WB(wv.y, 8) * xp[21] +
            WB(wv.y, 16) * xp[22] + WB(wv.y, 24) * xp[23];
    acc2 += WB(wv.z, 0) * xp[24] + WB(wv.z, 8) * xp[25] +
            WB(wv.z, 16) * xp[26] + WB(wv.z, 24) * xp[27];
    acc3 += WB(wv.w, 0) * xp[28] + WB(wv.w, 8) * xp[29] +
            WB(wv.w, 16) * xp[30] + WB(wv.w, 24) * xp[31];
  }
  Y[col] = ((acc0 + acc1) + (acc2 + acc3)) * S[col];
}
