// Minimal int8 matrix multiply for the G2 milestone: C = A @ B with
// A (M x K) int8 row-major, B (K x N) int8 row-major, C (M x N) int32.
//
// One work-item per output element on a flat 1-D grid.  Three constraints
// shaped this, all measured against this backend rather than assumed:
//   * it rejects variable-divisor division at compile time ("phase 2 models
//     only constant-divisor integer division"), so row = gid / N is out;
//   * it rejects divergent control flow, so the K loop has a compile-time trip
//     count and is fully unrolled;
//   * the launcher refuses a 2-D grid unless ORT_LGGPU_KCD_ALLOW_2D is set, and
//     with it the second dimension did not index rows correctly (row 0 right,
//     every later row wrong), so the grid stays flat.
// Hence row = gid >> LOG2N and col = gid & (N-1) with N, K compile-time
// constants: the image is shape-specialised, which is how the workspace's own
// kernels are built.
#define LOG2N 6
#define N 64
#define K 64

__kernel void mm_i8(__global const char* A,
                    __global const char* B,
                    __global int* C) {
  const int gid = get_global_id(0);
  const int row = gid >> LOG2N;
  const int col = gid & (N - 1);
  __global const char* arow = A + row * K;
  int acc = 0;
  #pragma unroll
  for (int k = 0; k < K; ++k) {
    acc += ((int)arow[k]) * ((int)B[k * N + col]);
  }
  C[gid] = acc;
}
