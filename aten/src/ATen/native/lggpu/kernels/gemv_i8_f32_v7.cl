/* int8 weights x fp32 activation decode GEMV, v7: the provider's own geometry.
 *
 * Why v1-v6 all landed at 0.40 ms and this one should not
 * ------------------------------------------------------
 * v2..v6 kept the row-cooperative shape: TPR threads per output row, ROWS rows
 * per claim.  Each row's threads read their own slices of X, so *every row*
 * reads the whole activation vector: X costs n * k * 4 bytes of requests on top
 * of n * k bytes of weights.  The provider's gemv_i8t4 (measured 9.2 GB/s at
 * K=1536 and 11 GB/s at K=8960) reads the other way round: ONE LANE PER OUTPUT
 * COLUMN, so the 32 lanes of a wave read the SAME activation word in the same
 * instruction -- one broadcast request instead of 32 -- and X costs k * 4 bytes
 * per dispatch instead of n * k * 4.
 *
 * Weight layout (host packs, pure permutation of the bytes):
 *
 *     Wp[((kb*8 + h*4 + q) * N) + col] = word q of W[col][kb*32 + h*16 .. +16]
 *
 * i.e. structure-of-arrays: word q of every 16-byte group is its own N-wide
 * plane, so the 32 lanes of a wave read 32 CONSECUTIVE words (128 bytes) per
 * load instruction.  The provider's layout is the array-of-structures version
 * of the same thing (16 bytes per lane, 512 contiguous bytes per instruction);
 * this one is used because 16-byte vector values do not survive being fed to
 * float arithmetic on this compiler -- "LLVM ERROR: native OpenCL narrow vector
 * values are not implemented", bisected in kernels/vec_bisect.cl.  With SoA the
 * kernel uses no vector type at all and every load below is 4 bytes.
 *
 * Work distribution is the ticket protocol, because this driver's
 * get_global_id is wave-relative: a wave cannot tell itself apart from the
 * next.  Claim k names the 32-column strip k, and the host dispatches exactly
 * ceil(N/32) waves, so every lane lands on a real column.  A lane whose column
 * is past N is CLAMPED to N-1 rather than returned from (divergent control
 * flow is not implemented, and `if (col >= N) return` is exactly that); the
 * duplicate lane computes the same value and stores it to the same address.
 *
 * Contract: K == KMAX (compile-time tier -- the k loop needs a literal trip
 * count), N >= 1, host zeroes the ticket page before each dispatch, host packs
 * the weights as above, grid = 32 * waves, groups = 1, wg = 32.
 */
#ifndef KMAX
#define KMAX 1024u
#endif
/* Literal ticket bound: at most MAXCLAIM * 32 columns per dispatch. */
#ifndef MAXCLAIM
#define MAXCLAIM 1024u
#endif
#define BLOCKS (KMAX / 32u)

extern unsigned __lggpu_ticket(__global unsigned*, unsigned);

/* Weight byte at bit sh of word wv.  The signed char cast is what makes a
 * negative weight negative; the float cast is exact (|w| <= 128 < 2^24). */
#define WB(wv, sh) ((float)(int)(signed char)(((wv) >> (sh)) & 0xffu))

__kernel void gemv_i8_f32(__global const uint* Wp,     /* [(BLOCKS*8)][NP] */
                          __global const float* X,     /* [KMAX] */
                          __global float* Y,           /* [N] */
                          __global const float* S,     /* [N] per-column scale */
                          __global unsigned* cnt,      /* ticket page */
                          uint N,                      /* columns */
                          uint NP) {                   /* plane stride, words */
  const uint lane = ((uint)get_local_id(0)) & 31u;
  const uint claim = __lggpu_ticket(&cnt[320u + lane * 8u], (unsigned)MAXCLAIM);
  const uint col0 = claim * 32u + lane;
  const uint col = col0 < N ? col0 : (N - 1u);
  // Four accumulators: a single chain of 32 dependent FADDs per k-block would
  // serialise on FADD latency and there is only one wave per claim to hide it.
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint kb = 0; kb < BLOCKS; ++kb) {
    const __global float* xp = X + kb * 32u;
    const __global uint* wp = Wp + (size_t)kb * 8u * NP + col;
    const uint w0 = wp[0u * NP], w1 = wp[1u * NP], w2 = wp[2u * NP], w3 = wp[3u * NP];
    const uint w4 = wp[4u * NP], w5 = wp[5u * NP], w6 = wp[6u * NP], w7 = wp[7u * NP];
    acc0 += WB(w0, 0) * xp[0] + WB(w0, 8) * xp[1] + WB(w0, 16) * xp[2] +
            WB(w0, 24) * xp[3];
    acc1 += WB(w1, 0) * xp[4] + WB(w1, 8) * xp[5] + WB(w1, 16) * xp[6] +
            WB(w1, 24) * xp[7];
    acc2 += WB(w2, 0) * xp[8] + WB(w2, 8) * xp[9] + WB(w2, 16) * xp[10] +
            WB(w2, 24) * xp[11];
    acc3 += WB(w3, 0) * xp[12] + WB(w3, 8) * xp[13] + WB(w3, 16) * xp[14] +
            WB(w3, 24) * xp[15];
    acc0 += WB(w4, 0) * xp[16] + WB(w4, 8) * xp[17] + WB(w4, 16) * xp[18] +
            WB(w4, 24) * xp[19];
    acc1 += WB(w5, 0) * xp[20] + WB(w5, 8) * xp[21] + WB(w5, 16) * xp[22] +
            WB(w5, 24) * xp[23];
    acc2 += WB(w6, 0) * xp[24] + WB(w6, 8) * xp[25] + WB(w6, 16) * xp[26] +
            WB(w6, 24) * xp[27];
    acc3 += WB(w7, 0) * xp[28] + WB(w7, 8) * xp[29] + WB(w7, 16) * xp[30] +
            WB(w7, 24) * xp[31];
  }
  Y[col] = ((acc0 + acc1) + (acc2 + acc3)) * S[col];
}
