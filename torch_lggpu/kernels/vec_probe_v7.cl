/* Syntax probe for the v7 GEMV: can this compiler load int4, bitcast with
 * as_float, and select instead of branching?  Nothing here is a kernel we ship;
 * it exists so a compile failure names the one construct that is not allowed
 * before the real kernel is written against it. */
__kernel void vec_probe(__global const int4* W,
                        __global const int4* X,
                        __global float* Y,
                        __global const float* S,
                        __global unsigned* cnt,
                        uint N) {
  const int4 a = X[0];
  const int4 w = W[0];
  const uint c0 = 1u;
  const uint c = c0 < N ? c0 : (N - 1u);
  float acc = (float)((w.x << 24) >> 24) * as_float(a.x);
  acc += (float)((w.y << 24) >> 24) * as_float(a.y);
  Y[c] = acc * S[c];
}
