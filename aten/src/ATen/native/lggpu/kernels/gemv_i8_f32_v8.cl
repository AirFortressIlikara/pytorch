/* int8 weights x fp32 activation decode GEMV, v8: four output columns per lane.
 *
 * v7 (one column per lane) is correct and measures 2.1-2.5 GB/s.  The ALU probe
 * kernels/gemv_i8_f32_p_alu.cl cuts the per-weight arithmetic 6x with the memory
 * traffic unchanged and measures the SAME time, so the limit is the load path,
 * not the ALU; the provider's own gemv_i8t4 does 2.3-4.7x better in weights/s on
 * the same carrier with the same activation broadcast, so there is headroom that
 * is not arithmetic.
 *
 * v8 halves the number of loads per weight by giving each lane FOUR columns
 * spaced 32 apart (a wave covers 128 columns), so one 4-byte load still covers
 * 32 consecutive columns (128 contiguous bytes) but serves four dots:
 *
 *   lane L of strip s owns columns  s*128 + j*32 + L   for j = 0..3
 *   weight word w of column c        = Wp[(kb*8 + w) * N + c]     (v7's layout)
 *
 * Per k-block a lane therefore issues 8*4 = 32 weight loads for 128 weights
 * (0.25 per weight, unchanged) but only 32 activation loads for those same 128
 * weights (0.25 per weight, down from 1.0), and the activation vector is read
 * once per 128 columns instead of once per 32.
 *
 * Contract: K == KMAX, N % 128 == 0 (the strip width; the host falls back to v7
 * otherwise), host zeroes the ticket page, grid = 32 * waves, groups = 1, wg = 32.
 */
#ifndef KMAX
#define KMAX 1024u
#endif
#ifndef MAXCLAIM
#define MAXCLAIM 1024u
#endif
#define BLOCKS (KMAX / 32u)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

#define WB(wv, sh) ((float)(int)(signed char)(((wv) >> (sh)) & 0xffu))

__kernel void gemv_i8_f32(__global const uint* Wp,     /* [(BLOCKS*8)][N] */
                          __global const float* X,     /* [KMAX] */
                          __global float* Y,           /* [N] */
                          __global const float* S,     /* [N] per-column scale */
                          __global unsigned* cnt,      /* ticket page */
                          uint N) {
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const __global uint* base = Wp + claim * 128u + lane;
  // Four columns, two accumulators each: eight independent FADD chains so the
  // 32 dependent adds per k-block cannot serialise on FADD latency.
  float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
  float a20 = 0.0f, a21 = 0.0f, a30 = 0.0f, a31 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    const __global uint* wp = base + (size_t)kb * 8u * N;
    // q indexes the four bytes of a word, so xp[q*4 .. q*4+3] are the four
    // activations that word's four weights multiply.
    uint w0, w1, w2, w3;
    w0 = wp[0u * N]; w1 = wp[0u * N + 32u]; w2 = wp[0u * N + 64u]; w3 = wp[0u * N + 96u];
    a00 += WB(w0, 0) * xp[0] + WB(w0, 8) * xp[1] + WB(w0, 16) * xp[2] + WB(w0, 24) * xp[3];
    a10 += WB(w1, 0) * xp[0] + WB(w1, 8) * xp[1] + WB(w1, 16) * xp[2] + WB(w1, 24) * xp[3];
    a20 += WB(w2, 0) * xp[0] + WB(w2, 8) * xp[1] + WB(w2, 16) * xp[2] + WB(w2, 24) * xp[3];
    a30 += WB(w3, 0) * xp[0] + WB(w3, 8) * xp[1] + WB(w3, 16) * xp[2] + WB(w3, 24) * xp[3];
    w0 = wp[1u * N]; w1 = wp[1u * N + 32u]; w2 = wp[1u * N + 64u]; w3 = wp[1u * N + 96u];
    a01 += WB(w0, 0) * xp[4] + WB(w0, 8) * xp[5] + WB(w0, 16) * xp[6] + WB(w0, 24) * xp[7];
    a11 += WB(w1, 0) * xp[4] + WB(w1, 8) * xp[5] + WB(w1, 16) * xp[6] + WB(w1, 24) * xp[7];
    a21 += WB(w2, 0) * xp[4] + WB(w2, 8) * xp[5] + WB(w2, 16) * xp[6] + WB(w2, 24) * xp[7];
    a31 += WB(w3, 0) * xp[4] + WB(w3, 8) * xp[5] + WB(w3, 16) * xp[6] + WB(w3, 24) * xp[7];
    w0 = wp[2u * N]; w1 = wp[2u * N + 32u]; w2 = wp[2u * N + 64u]; w3 = wp[2u * N + 96u];
    a00 += WB(w0, 0) * xp[8] + WB(w0, 8) * xp[9] + WB(w0, 16) * xp[10] + WB(w0, 24) * xp[11];
    a10 += WB(w1, 0) * xp[8] + WB(w1, 8) * xp[9] + WB(w1, 16) * xp[10] + WB(w1, 24) * xp[11];
    a20 += WB(w2, 0) * xp[8] + WB(w2, 8) * xp[9] + WB(w2, 16) * xp[10] + WB(w2, 24) * xp[11];
    a30 += WB(w3, 0) * xp[8] + WB(w3, 8) * xp[9] + WB(w3, 16) * xp[10] + WB(w3, 24) * xp[11];
    w0 = wp[3u * N]; w1 = wp[3u * N + 32u]; w2 = wp[3u * N + 64u]; w3 = wp[3u * N + 96u];
    a01 += WB(w0, 0) * xp[12] + WB(w0, 8) * xp[13] + WB(w0, 16) * xp[14] + WB(w0, 24) * xp[15];
    a11 += WB(w1, 0) * xp[12] + WB(w1, 8) * xp[13] + WB(w1, 16) * xp[14] + WB(w1, 24) * xp[15];
    a21 += WB(w2, 0) * xp[12] + WB(w2, 8) * xp[13] + WB(w2, 16) * xp[14] + WB(w2, 24) * xp[15];
    a31 += WB(w3, 0) * xp[12] + WB(w3, 8) * xp[13] + WB(w3, 16) * xp[14] + WB(w3, 24) * xp[15];
    w0 = wp[4u * N]; w1 = wp[4u * N + 32u]; w2 = wp[4u * N + 64u]; w3 = wp[4u * N + 96u];
    a00 += WB(w0, 0) * xp[16] + WB(w0, 8) * xp[17] + WB(w0, 16) * xp[18] + WB(w0, 24) * xp[19];
    a10 += WB(w1, 0) * xp[16] + WB(w1, 8) * xp[17] + WB(w1, 16) * xp[18] + WB(w1, 24) * xp[19];
    a20 += WB(w2, 0) * xp[16] + WB(w2, 8) * xp[17] + WB(w2, 16) * xp[18] + WB(w2, 24) * xp[19];
    a30 += WB(w3, 0) * xp[16] + WB(w3, 8) * xp[17] + WB(w3, 16) * xp[18] + WB(w3, 24) * xp[19];
    w0 = wp[5u * N]; w1 = wp[5u * N + 32u]; w2 = wp[5u * N + 64u]; w3 = wp[5u * N + 96u];
    a01 += WB(w0, 0) * xp[20] + WB(w0, 8) * xp[21] + WB(w0, 16) * xp[22] + WB(w0, 24) * xp[23];
    a11 += WB(w1, 0) * xp[20] + WB(w1, 8) * xp[21] + WB(w1, 16) * xp[22] + WB(w1, 24) * xp[23];
    a21 += WB(w2, 0) * xp[20] + WB(w2, 8) * xp[21] + WB(w2, 16) * xp[22] + WB(w2, 24) * xp[23];
    a31 += WB(w3, 0) * xp[20] + WB(w3, 8) * xp[21] + WB(w3, 16) * xp[22] + WB(w3, 24) * xp[23];
    w0 = wp[6u * N]; w1 = wp[6u * N + 32u]; w2 = wp[6u * N + 64u]; w3 = wp[6u * N + 96u];
    a00 += WB(w0, 0) * xp[24] + WB(w0, 8) * xp[25] + WB(w0, 16) * xp[26] + WB(w0, 24) * xp[27];
    a10 += WB(w1, 0) * xp[24] + WB(w1, 8) * xp[25] + WB(w1, 16) * xp[26] + WB(w1, 24) * xp[27];
    a20 += WB(w2, 0) * xp[24] + WB(w2, 8) * xp[25] + WB(w2, 16) * xp[26] + WB(w2, 24) * xp[27];
    a30 += WB(w3, 0) * xp[24] + WB(w3, 8) * xp[25] + WB(w3, 16) * xp[26] + WB(w3, 24) * xp[27];
    w0 = wp[7u * N]; w1 = wp[7u * N + 32u]; w2 = wp[7u * N + 64u]; w3 = wp[7u * N + 96u];
    a01 += WB(w0, 0) * xp[28] + WB(w0, 8) * xp[29] + WB(w0, 16) * xp[30] + WB(w0, 24) * xp[31];
    a11 += WB(w1, 0) * xp[28] + WB(w1, 8) * xp[29] + WB(w1, 16) * xp[30] + WB(w1, 24) * xp[31];
    a21 += WB(w2, 0) * xp[28] + WB(w2, 8) * xp[29] + WB(w2, 16) * xp[30] + WB(w2, 24) * xp[31];
    a31 += WB(w3, 0) * xp[28] + WB(w3, 8) * xp[29] + WB(w3, 16) * xp[30] + WB(w3, 24) * xp[31];
  }
  // Columns: strip*128 + j*32 + lane, j = 0..3.
  const uint c0 = claim * 128u + lane;
  Y[c0] = (a00 + a01) * S[c0];
  Y[c0 + 32u] = (a10 + a11) * S[c0 + 32u];
  Y[c0 + 64u] = (a20 + a21) * S[c0 + 64u];
  Y[c0 + 96u] = (a30 + a31) * S[c0 + 96u];
}
