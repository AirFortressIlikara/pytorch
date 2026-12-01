// int8-weight matrix multiply with fp32 activations for the G2 milestone:
//   out[m, n] = (sum_k A[m, k] * W[n, k]) * scales[n]
// A (M x K) fp32 row-major, W (N x K) int8 row-major (weights are (N, K), the
// layout torch's _weight_int8pack_mm takes), scales (N) fp32, out (M x N) fp32.
//
// Same backend constraints as mm_i8.cl, all measured rather than assumed:
// variable-divisor division is rejected at compile time, divergent control flow
// is rejected, and the launcher refuses a 2-D grid.  So the grid is flat, one
// work-item per output element, and N and K are compile-time constants that
// turn the index split into a shift and a mask.
#define LOG2N 6
#define N 64
#define K 64

__kernel void mm_w8_f32(__global const float* A,
                        __global const char* W,
                        __global float* C,
                        __global const float* scales) {
  const int gid = get_global_id(0);
  const int row = gid >> LOG2N;
  const int col = gid & (N - 1);
  __global const float* arow = A + row * K;
  __global const char* wrow = W + col * K;
  float acc = 0.0f;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    acc += arow[k] * (float)wrow[k];
  }
  C[gid] = acc * scales[col];
}
