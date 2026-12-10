#!/usr/bin/env python3
"""Emit the fp32 GEMM kernel with its per-lane loop fully unrolled.

Why a generator: the backend cannot select `brcond` for the small row loops
(`Cannot select: ch = brcond ... for.body.i`, measured 2026-11-07 with an 8-row
per-lane tile), and `#pragma unroll` does not change the IR it sees.  The int8
tier kernels solve the same problem by generating straight-line code, so this
does the same for fp32: every load and every FMA is a separate statement, and
the only loop left is the k step, whose trip count is a compile-time constant.

  python3 gen_fgemm32.py --rows 8 --cols 8 --kstep 2 > fgemm32.cl

Layout: 32 lanes cover one sub-tile of (rows_per_lane * 4) x (cols_per_lane * 8)
outputs -- four row groups and eight column groups -- and a 64x64 block is
`64 // (4*rows)` sub-tiles stacked in rows.  Both 4x8 (v4) and 8x8 (wanted) fit
that rule, so the generator can reproduce v4 as a control.
"""
import argparse
import os


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=8, help="outputs per lane, rows")
    ap.add_argument("--cols", type=int, default=8, help="outputs per lane, cols")
    ap.add_argument("--kstep", type=int, default=2, help="k values per iteration")
    ap.add_argument("--a-layout", choices=("row", "k"), default="row",
                    help="row: A[m][k] with stride KMAX; k: A packed k-major A[k][m] "
                         "(one 64-byte line per k for a lane's four rows)")
    ap.add_argument("--waves-per-group", type=int, default=1, metavar="W",
                    help="how many waves of one work-group take DIFFERENT blocks.  The wave "
                         "index comes from get_local_id(0) >> 5, which the hardware provides; "
                         "block = get_group_id(0) * W + wave.  This is the parallelism that "
                         "matters: a work-group of 32*W threads lets W waves run at once (the "
                         "ALU probe measured wg=256 taking the same time as wg=32 for 8x the "
                         "work), and unlike multiple work-groups, the waves of one group can "
                         "tell themselves apart without the driver preload contract.  The host "
                         "must dispatch wg = 32*W and put blocks/W in the record.  Distinct from "
                         "--block-waves, where W waves COOPERATE on one block.")
    ap.add_argument("--block-from", choices=("arg", "ticket", "groupid"), default="arg",
                    help="arg: the host passes the block index (one dispatch per block); "
                         "ticket: the wave claims a ticket and that is its block, so one "
                         "dispatch can cover every block (needs SIMT=1 to compile); "
                         "groupid: the block index is get_group_id(0), which "
                         "LGGPUNativeGroupLoop virtualises so ONE dispatched work-group "
                         "walks every group the geometry record names (this is the shape "
                         "journal section 748 measured as the way past the dispatch ceiling)")
    ap.add_argument("--ticket-order", choices=("cols", "rows"), default="cols",
                    help="cols (default): consecutive tickets walk along a row of blocks, so "
                         "a work-group's waves reuse the same A rows.  rows: consecutive "
                         "tickets walk down a column of blocks, so waves of one work-group "
                         "reuse the same B columns -- worth testing because B is re-read "
                         "m/64 times and there is no L2 to keep it (journal section 157)")
    ap.add_argument("--ticket-stride", type=int, default=0, metavar="NW",
                    help="ticket mode only: claim ONCE per wave and then walk the block grid "
                         "with a static stride (blk += NW).  0 keeps the historical shape, one "
                         "block per claim, which needs one dispatch per block-group.  The claim "
                         "must not go inside the loop: it costs ~45 us and loses increments "
                         "under concurrency (authority/lg200/mesa-opencl.md:139-140), and putting "
                         "it before the compiler's group loop makes the kernel a no-op "
                         "(journal/lg200/wave-concurrency-20261106.md section 21.2).  The host "
                         "dispatches 32*NW threads and zeroes the claim cell before the launch.")
    ap.add_argument("--ticket-bound", choices=("open", "blocks"), default="open",
                    help="open (default) claims with the 0x7fffffff bound the kernels have "
                         "always used, so the hardware hands out more tickets than there are "
                         "blocks (8x on small shapes, 1.9x at 512^3) and the surplus decodes "
                         "past the grid.  blocks wraps the claim at the block count instead: "
                         "the hardware has no per-wave identity, so with two or more waves "
                         "per work-group the surplus is what makes waves collide on one "
                         "block (journal section 202)")
    ap.add_argument("--prefetch", action="store_true",
                    help="keep the next k step's operands in registers so each "
                         "iteration overlaps its loads with the previous one's FMAs")
    ap.add_argument("--stage-wave", action="store_true",
                    help="stage the block's 64 A rows and 64 B columns into the raw "
                         "scratch space once per k, wave-locally: one 16-byte global "
                         "load per lane instead of six, and the operands come back "
                         "from scratch (section 42 measured scratch loads 10.8x "
                         "cheaper than global ones).  Needs --rows 16 --cols 8 "
                         "--kstep 1 --a-layout k.  Also the test of whether the "
                         "eight waves of a work-group share the space: if they do, "
                         "the correctness check fails")
    ap.add_argument("--sm-base", type=int, default=8192, metavar="BYTES",
                    help="raw scratch byte offset the staging area starts at")
    ap.add_argument("--stage-reads", choices=("grouped", "interleaved"), default="grouped",
                    help="grouped: all scratch loads before the FMAs, so the completion "
                         "pass fuses them into one wait per k; interleaved: one load per "
                         "row, fewer live registers but one wait per load (69 waits and "
                         "733 ms were measured with interleaved, journal section 43)")
    ap.add_argument("--stage-b", type=int, default=0, metavar="KBLK",
                    help="stage B[KBLK][64] in __local once per k block and share it "
                         "across the wave's four row groups (0 = read B from DRAM)")
    ap.add_argument("--vec-ab", action="store_true",
                    help="load the four k-major A rows as one float4 and the eight B "
                         "columns as two float4 (3 loads per k instead of 12)")
    ap.add_argument("--probe", choices=("none", "alu", "alu0", "fma", "cover"), default="none",
                    help="alu: keep the FMA count but fold every load into a small "
                         "window (kc & 7), so the working set stays cache-resident and "
                         "the run measures ALU issue rather than memory; "
                         "alu0: fold to a single k row (64-byte working set, always "
                         "resident -- the strict version of alu, since this board has "
                         "no L2 and a 16 KiB window can still miss); "
                         "fma: hoist the loads out of the k loop entirely, so the loop "
                         "body is 64 FMAs only -- the ALU ceiling of this kernel shape; "
                         "cover: skip the compute and bump a counter at the first "
                         "element of the block the ticket names, so the dispatch can be "
                         "checked for untouched or doubly-claimed blocks -- it shares "
                         "this generator's decode instead of a hand-written copy, which "
                         "is what made the first coverage attempt unreadable")
    ap.add_argument("--incr-ptr", action="store_true",
                    help="advance two k-major pointers instead of recomputing "
                         "(kc)*M and (kc)*N every iteration; the generated assembly "
                         "otherwise spends more instructions on 64-bit address "
                         "arithmetic than on FMAs")
    ap.add_argument("--unroll", type=int, default=1, metavar="N",
                    help="emit N sequential k bodies per loop iteration.  Each one "
                         "loads and consumes its own operands, so registers stay at "
                         "accumulators+N_operands, while the per-iteration memory "
                         "drain (the check before the branch) is paid once per N k "
                         "instead of once per k")
    ap.add_argument("--loads-first", action="store_true",
                    help="with --kstep above 1, issue every k batch's loads before "
                         "the first FMA so the completion wait is paid once per "
                         "batch instead of once per k.  The kernel is latency-bound, "
                         "so this trades K*(R+C) live operands for fewer drains "
                         "(journal section 95).")
    ap.add_argument("--pipeline", action="store_true",
                    help="carry the previous k batch's operands in registers while "
                         "the current batch's loads are in flight, so the FMAs of one "
                         "batch overlap the next batch's memory latency (journal "
                         "section 97).  Costs 2*K*(R+C)/4 extra vector registers.")
    ap.add_argument("--store-guard", action="store_true",
                    help="keep the per-row 'rr < M' branch on the stores.  Off by "
                         "default: row0 is clamped into range, so every stored row is "
                         "valid and a surplus claim repeats the last window's values, "
                         "while the branch itself is lane-dependent and makes the SIMT "
                         "item interpreter take over the kernel (journal section 89).")
    ap.add_argument("--row-chunk", type=int, default=0, metavar="CH",
                    help="emit the FMA block in row chunks of CH rows, loading each "
                         "chunk's A operands just before its FMAs instead of loading "
                         "all R rows up front.  Peak liveness drops from "
                         "accumulators+R+C to accumulators+CH+C, which is what a tile "
                         "wider than 128 accumulators needs to stay inside the 256 "
                         "register file (journal section 88).  0 keeps one chunk.")
    ap.add_argument("--decode-trips", type=int, default=64, metavar="N",
                    help="bound of the ticket->block subtraction loop.  64 is the historical value and it is also "
                         "the reason a ticket past 64 row blocks decodes to the wrong block (measured: m=4160 "
                         "bit-exact, m=4224 not).  Raising it lifts that ceiling at the cost of N iterations per "
                         "block; the image only grows by the loop bound's immediate, so N is cheap to try.")
    ap.add_argument("--block-waves", type=int, default=1, metavar="W",
                    help="how many waves cooperate on one 64x64 block.  W=1 keeps the "
                         "current shape (one wave, whole block, 8x8 per lane).  W=4 "
                         "gives each wave one 16x64 row strip with a 4x8 per-lane tile "
                         "-- 32 accumulators instead of 64, which is what lets a "
                         "128-thread work-group (ORT_LGGPU_F32_WG=128) hold four waves "
                         "without spilling.  The wave learns its slice from its ticket: "
                         "tile = ticket // W, slice = ticket mod W.")
    ap.add_argument("--block-cols", type=int, default=64, metavar="BC",
                    help="columns in one block, and so how many lane column groups the "
                         "tile has: col_groups = BC / cols, row_groups = 32 / col_groups, "
                         "and the wave's row span is rows * row_groups.  64 is the shape "
                         "every shipped image uses; 128 with --cols 16 gives eight column "
                         "groups and four row groups, which is the 12x16 tile of journal "
                         "section 57 (7 loads per 192 FMAs).  Must be a power of two so "
                         "the block decode stays a shift.")
    ap.add_argument("--macro-rows", type=int, default=64, metavar="MR",
                    help="rows in one macro tile; 64 keeps the current block shape, 96 "
                         "is the vendor Tensile macro tile (MT96x64).  With --rows 6 "
                         "--cols 4 --block-waves 8 the eight waves of a 256-thread "
                         "work-group each take a 12-row strip, which is a 6x4 thread "
                         "tile: 24 accumulators instead of 64.")
    ap.add_argument("--vec-int4", action="store_true",
                    help="with --vec-ab, load through __global const int4 instead of "
                         "vload4.  v4f32 is not a legal register type here, so "
                         "`load <4 x float>` is scalarized into four b32 loads; v4i32 is "
                         "legal and selects load_v_flat_b128, one 16-byte instruction.  "
                         "as_float4 is a bitcast and free")
    ap.add_argument("--volatile-loads", action="store_true",
                    help="with --vec-int4, make the 16-byte load volatile.  clang at -O2 "
                         "splits a vector load that is only used through its components "
                         "(SROA), and a volatile load is not split, so the IR keeps "
                         "`load <4 x i32>` -- which this backend already selects as one "
                         "load_v_flat_b128")
    ap.add_argument("--buff-loads", action="store_true",
                    help="with --vec-int4, read the 16-byte operands through the "
                         "buffer row with an immediate byte offset instead of a flat "
                         "address.  The ISA's flat form has no offset field, so every "
                         "access builds a 64-bit address (346 add/addc instructions in "
                         "a 1017-instruction kernel); the buffer form takes the offset "
                         "in $uo12, which is how the vendor's inner loops address a "
                         "lane's operands (journal sections 146 and 148)")
    ap.add_argument("--early-exit", action="store_true",
                    help="return before the k loop when the decoded ticket is past the "
                         "block grid.  The hardware hands out ~8 claims per work-group "
                         "regardless of the grid (journal section 32), so those waves "
                         "currently compute and store rows M..2M-1 -- work the shape's "
                         "FLOPs do not count and memory that lies past the end of C")
    ap.add_argument("--drop-loads", choices=("none", "a", "b", "both"), default="none",
                    help="hoist one operand's loads out of the k loop (the FMA count and "
                         "the stores stay identical).  'a' halves the loaded elements per "
                         "k from 16 to 8, 'both' removes them all: the measured time "
                         "against the untouched kernel says whether the loop is limited "
                         "by loaded elements or by FMA issue")
    ap.add_argument("--sentinel", action="store_true",
                    help="write C[0] = 12345 before anything else.  A probe reading C[0] "
                         "then says whether the kernel body ran at all, which separates "
                         "'wrong tile arithmetic' from 'the launch did not execute' "
                         "(journal section 33)")
    ap.add_argument("--int4-stores", action="store_true",
                    help="write C through int4 instead of vstore4, so the backend selects "
                         "store_v_flat_b128 (16 bytes) rather than scalarising a float4 into four "
                         "b32 stores.  The loads already rely on the same trick (journal 973).")
    ap.add_argument("--drop-stores", action="store_true",
                    help="keep every FMA and every load but skip writing C (the accumulators "
                         "are summed into one word that is stored once).  Subtracting the "
                         "measured time from the normal kernel says what the stores cost, "
                         "the same way --drop-loads prices the loads (journal 964).")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()

    R, C, K = args.rows, args.cols, args.kstep
    a_k_major = args.a_layout == "k"
    ticket = args.block_from == "ticket"
    # Raw scratch markers (compile_opencl.py rewrites the calls into
    # llvm.lggpu.{load,store}.sm.*; see journal sections 42.1 and 43).
    sm_decls = ("extern int __lggpu_sm_load_i32(int);\n"
                "extern void __lggpu_sm_store_i32(int, int);\n"
                if args.stage_wave else "")
    # Buffer-row operand reads with an immediate byte offset (compile_opencl.py
    # rewrites the two calls into the descriptor and the offset-carrying load; see
    # journal sections 146 and 148).
    if args.buff_loads:
        # The per-lane index form: the descriptor stays wave-uniform and the lane's own byte
        # offset is the instruction's vector address with idxen set.  The plain form cannot
        # express a lane-varying base at all (journal 793, 795).
        sm_decls += ("extern int4 __lggpu_buffer_desc(long);\n"
                     "extern int4 __lggpu_load_buff_off(int4, int);\n"
                     "extern int4 __lggpu_load_buff_off_idx(int4, int, int);\n"
                     "extern int4 __lggpu_buffer_desc_row(long);\n")
    # A group wider than one wave rendezvous with the hardware barrier; the
    # OpenCL one lowers to a completion check under the one-wave ABI.
    if args.stage_b and args.block_waves > 1:
        sm_decls += "extern void __lggpu_barrier(void);\n"
    BC = args.block_cols
    # The block column index used to be decoded with a shift, which forced the block
    # width to a power of two.  The vendor's dispatching layout is 64x96 -- 16x16
    # threads with a 4x6 tile (journal section 141) -- so the decode is a division by
    # a compile-time constant instead; the compiler turns that into the same
    # multiply-shift, and a power-of-two width keeps its cheap shift.
    if BC <= 0:
        raise SystemExit("block columns must be positive")
    BC_SHIFT = BC.bit_length() - 1 if (BC & (BC - 1)) == 0 else None
    # The block decode needs the number of column blocks.  This used to be a
    # 64-iteration subtraction loop because a 16-bit constant division lowered into
    # an i16 mulhi the selector could not take (journal section 142).  The backend
    # promotes narrow division now (section 166), so the plain division is back: it
    # is one multiply-shift instead of a loop, and the loop's live values were part
    # of the register peak that kept a 24-accumulator kernel out of four waves per
    # SIMD (section 190).
    if False:
        nb_decl = ("  int nb_blocks = 0;\n"
                   "  {\n"
                   "    int rem = ncols;\n"
                   "    _Pragma(\"unroll 1\")\n"
                   "    for (int i = 0; i < 64; ++i) {\n"
                   "      const int ge = (rem >= %d) ? 1 : 0;\n"
                   "      rem = ge ? rem - %d : rem;\n"
                   "      nb_blocks += ge;\n"
                   "    }\n"
                   "  }\n") % (BC, BC)
        NB = "nb_blocks"
    else:
        nb_decl = ""
        NB = "(ncols / %d)" % BC
    BCB = "(bc * %d)" % BC
    # --ticket-order rows: consecutive tickets walk down a column of blocks, so the
    # waves of one work-group share their B columns.  B is re-read m/MACRO_ROWS times
    # and there is no L2, so only concurrent blocks can reuse it (journal section
    # 157).  The row-block count comes from the m half of NM, counted with the same
    # subtraction loop because a runtime division is not selectable here.
    if args.ticket_order == "rows":
        row_decl = ("  int nrows = (NM >> 16) & 0xffff;\n"
                    "  int mb_blocks = 0;\n"
                    "  {\n"
                    "    int rem = nrows;\n"
                    "    _Pragma(\"unroll 1\")\n"
                    "    for (int i = 0; i < 64; ++i) {\n"
                    "      const int ge = (rem >= %d) ? 1 : 0;\n"
                    "      rem = ge ? rem - %d : rem;\n"
                    "      mb_blocks += ge;\n"
                    "    }\n"
                    "  }\n") % (args.macro_rows, args.macro_rows)
        row_decode = ("  int br = 0;\n"
                      "  int bc = blk;\n"
                      "  _Pragma(\"unroll 1\")\n"
                      "  for (int i = 0; i < 64; ++i) {\n"
                      "    const int d = bc - mb_blocks;\n"
                      "    const int ge = (d >= 0) ? 1 : 0;\n"
                      "    bc = ge ? d : bc;\n"
                      "    br += ge;\n"
                      "  }\n")
    else:
        row_decl = ""
        row_decode = ("  int br = 0;\n"
                      "  int bc = blk;\n"
                      "  /* unroll 1: with a constant trip count the unroller turns this into that many\n"
                      "   * blocks, and every accumulator then needs a PHI per block -- 1070 PHIs and a\n"
                      "   * peak liveness of 404 for a 20x8 tile, which is why tiles wider than 128\n"
                      "   * accumulators could not be allocated (journal section 89).  The bound is also\n"
                      "   * the row-block ceiling: a ticket past it decodes to the wrong block, which is\n"
                      "   * why --decode-trips exists (64 measured bit-exact at m=4160, wrong at 4224). */\n"
                      "  _Pragma(\"unroll 1\")\n"
                      "  for (int i = 0; i < %d; ++i) {\n"
                      "    const int d = bc - %s;\n"
                      "    const int ge = (d >= 0) ? 1 : 0;\n"
                      "    bc = ge ? d : bc;\n"
                      "    br += ge;\n"
                      "  }\n") % (args.decode_trips, NB)
    col_groups_ = BC // C
    if col_groups_ <= 0 or col_groups_ > 32 or (32 % col_groups_) != 0:
        raise SystemExit(f"cols per lane {C} gives {col_groups_} column groups in {BC} "
                         f"block columns, need 32 % groups == 0")
    sub_rows = R * (32 // col_groups_)  # one wave's row span, from its row groups
    if args.macro_rows % sub_rows:
        raise SystemExit(f"sub-tile rows {sub_rows} must divide the macro rows {args.macro_rows}")
    subtiles = args.macro_rows // sub_rows

    if args.vec_int4:
        # The load shape is what the kernel's cost is made of: a wide 16-byte
        # load costs the same as a narrow one, so this line is the difference
        # between four loads and sixteen (journal sections 35-37).
        load_note = (" * Operands are %d 16-byte aligned loads per k (int4, volatile so clang\n"
                     " * keeps the vector load), not %d scalar ones."
                     % (R // 4 + C // 4, R + C))
    elif args.vec_ab:
        load_note = (" * Operands are %d vector loads per k; `vload4` alone does not\n"
                     " * produce a wide flat load without --vec-int4 --volatile-loads."
                     % (R // 4 + C // 4))
    else:
        load_note = " * Operands are %d scalar loads per k." % (R + C)

    o = []
    o.append("""/* fp32 GEMM for the LG200 KCD path -- GENERATED by gen_fgemm32.py.
 *
 * One dispatch per 64x64 output block: get_global_id is wave-relative on this
 * driver, so a dispatch cannot tell its waves apart without the ticket
 * protocol, and that protocol needs a workspace pool the launcher does not
 * create yet (tickets read back 15/14, journal section 11.3).  The block index
 * therefore travels in the fifth argument.
 *
 * Per-lane tile %dx%d: %d FMAs per k.  Every load and
 * FMA is a separate statement because a small row loop makes the backend fail
 * with "Cannot select: brcond" (journal section 11.4).
 *
%s
 *
 * KMAX is a compile-time constant (one image per K tier); the k loop below has
 * a constant trip count, which is the only loop shape the backend keeps.
 */
""" % (R, C, R * C, load_note))
    o.append("#ifndef KMAX\n#define KMAX 1024\n#endif\n")
    o.append("#define ROWS_PER_LANE %d" % R)
    o.append("#define COLS_PER_LANE %d" % C)
    o.append("#define SUB_ROWS %d   /* one wave's row span */" % sub_rows)
    o.append("#define SUBTILES %d" % subtiles)
    o.append("#define MACRO_ROWS %d   /* rows in one macro tile */\n" % args.macro_rows)
    # The claim's wrap bound.  "open" is the historical 0x7fffffff: the counter
    # never wraps, so the hardware hands out more tickets than there are blocks and
    # the surplus decodes past the grid.  "blocks" wraps at the block count, which
    # keeps every ticket inside the grid; that matters once a work-group holds more
    # than one wave, because the hardware exposes no per-wave identity and surplus
    # tickets are what make two waves of one group land on the same block.
    if args.ticket_bound == "blocks":
        ticket_bound = ("((unsigned)((NM >> 16) / %d) * (unsigned)((NM & 0xffff) / %d))"
                        % (args.macro_rows, BC))
    else:
        ticket_bound = "0x7fffffffu"
    # --ticket-stride N: one claim per wave, then a STATIC stride over the block grid.
    # Why not claim per iteration: authority/lg200/mesa-opencl.md:139-140 measured a claim at
    # ~45 us and, worse, the atomic loses three increments under concurrency, so a
    # claim-per-block loop is both slow and imprecise.  Why not claim outside the compiler's
    # group loop: journal/lg200/wave-concurrency-20261106.md section 21.2 measured three such
    # variants all at claim_counter=0, i.e. the kernel became a no-op.  The recipe that works
    # is one claim giving each wave a band, then "for (tile = band; tile < NT; tile += NW)"
    # (mesa-opencl.md:114).  The loop contains no atomics and no branches.
    if ticket and args.ticket_stride > 1:
        nblocks = "(((NM >> 16) / %d) * ((NM & 0xffff) / %d))" % (args.macro_rows, BC)
        blk_qual = ""
        # The claim is unsigned and is cast to int: a counter that is not where we think it is
        # returns something above INT_MAX, the cast makes blk negative, and `blk < nblocks` then
        # stays true until the add wraps -- which is an infinite loop on the GPU, not a wrong
        # answer.  That is what hung the board for thirty seconds and reset it four times
        # (journal 809).  Clamp before the loop so a bad claim costs one skipped block instead.
        stride_head = ("  /* %d waves, one claim each: the ticket is this wave's band, then a\n"
                       "   * static stride over the block grid -- no atomics and no branches in\n"
                       "   * the loop (mesa-opencl.md:114, journal section 773).  The claim is\n"
                       "   * clamped: an unclamped negative band never terminates. */\n"
                       "  const int nblocks = %s;\n"
                       "  if ((unsigned)blk >= (unsigned)nblocks) blk = nblocks;\n"
                       "  for (int it_ = 0; it_ < 256; ++it_, blk += %d) {\n"
                       "    if (blk >= nblocks) break;\n"
                       % (args.ticket_stride, nblocks, args.ticket_stride))
    else:
        blk_qual = "const "
        stride_head = ""
    if ticket:
        o.append("""extern unsigned __lggpu_ticket(__global unsigned *, unsigned);
extern unsigned __lggpu_first_lane(unsigned);
%s
__kernel void fgemm32(__global const float* Ap, __global const float* Bp,
                      __global float* C, int NM, __global int* cnt) {
  const unsigned gid = get_global_id(0);
  const int lane = (int)(gid & 31u);
  /* One ticket per block, claimed without a branch: every lane claims in its
   * own cell and __lggpu_first_lane broadcasts lane 0's claim to the wave (the
   * arrangement the int8 tier kernel documents -- a guarded claim costs ~42 us
   * per block because a masked access becomes a pointer select plus a fence).
   * Requires LGGPU_OPENCL_SIMT=1 for the atomicrmw the claim lowers to. */
  unsigned ticket = __lggpu_ticket((__global unsigned *)&cnt[320 + lane * 8u], %s);
  ticket = __lggpu_first_lane(ticket);
  %sint blk = (int)ticket;
  const int ncols = NM & 0xffff;
%s
  /* The claim count is NOT the block count (measured: 8x for small shapes, 1.9x
   * at 512^3, journal sections 29-30), so a ticket larger than the block grid
   * decodes to a block past the last row.  There is no modulo here because this
   * backend cannot select sdivrem, and guarding every store was measured to break
   * the code generation (see the note at the store emission). */
%s""" % (sm_decls, ticket_bound, blk_qual, nb_decl,
            stride_head + row_decl + row_decode))
    if args.block_waves > 1 and ticket:
        # W waves cooperate on one block.  In ticket mode each wave claims its own
        # ticket, so the block is ticket / W and the wave's slice is ticket % W;
        # the slice is one sub-tile row strip (SUB_ROWS rows, every column).
        o.append("  /* %d waves per block: ticket / %d names the block, ticket %% %d the slice */\n"
                 % (args.block_waves, args.block_waves, args.block_waves))
        o.append("  const int wv = blk & %d;" % (args.block_waves - 1))
        o.append("  const int tile = blk >> %d;" % (args.block_waves.bit_length() - 1))
        o.append("  br = 0;\n  bc = tile;\n"
                 "  for (int i = 0; i < 64; ++i) {\n"
                 "    const int d = bc - %s;\n"
                 "    const int ge = (d >= 0) ? 1 : 0;\n"
                 "    bc = ge ? d : bc;\n"
                 "    br += ge;\n"
                 "  }\n" % NB)
    if args.block_waves > 1 and not ticket:
        # Argument mode passes one block per dispatch, so the block index is the
        # argument and the wave's slice comes from its position inside the group.
        # This used to be emitted above the kernel declaration, where `blk` does not
        # exist yet, and the build failed with "use of undeclared identifier 'blk'"
        # (journal section 190).
        arg_wave_decl = ("  const int wv = (int)((get_global_id(0) >> 5u) & %du);\n"
                         % (args.block_waves - 1))
    else:
        arg_wave_decl = ""
    if not ticket:
        # The argument stays in the signature in every mode so the kernarg layout does not
        # change with the block source; groupid mode just does not read it.  The pass rewrites
        # get_group_id across loop iterations, so one dispatched work-group still walks blocks
        # 0..N-1 and the record's group count is what decides N.
        # W waves of one group take different blocks: wave = get_local_id(0) >> 5 is a hardware
        # value, so this needs no driver preload.  The record's group count is then blocks/W,
        # and the host dispatches one work-group of 32*W threads.
        blk_decl = ("  const int blk = (int)get_group_id(0) * %d + (int)(get_local_id(0) >> 5u);\n"
                    % args.waves_per_group
                    if args.block_from == "groupid" else "")
        blk_param = "int blk_arg" if args.block_from == "groupid" else "int blk"
        # The host packs its block index as br | (bc << 16), so an image that READS that
        # argument can take the two halves apart directly.  get_group_id() hands out a linear
        # index instead -- 0, 1, 2, ... -- and taking it apart the same way leaves bc at 0 for
        # every block, i.e. every row of the output computed against the first column of B.
        # The ticket path already solves exactly this, so groupid mode reuses its decode.
        if args.block_from == "groupid":
            # row_decode divides by the column-block count, which the ticket path declares as
            # ncols earlier in its own body; here nothing has declared it yet.
            decode = "  const int ncols = NM & 0xffff;\n" + row_decl + row_decode
        else:
            decode = ("  const int br = blk & 0xffff;\n"
                      "  const int bc = (blk >> 16) & 0xffff;\n")
        o.append("""__kernel void fgemm32(__global const float* Ap, __global const float* Bp,
                      __global float* C, int NM, %s) {
  const unsigned gid = get_global_id(0);
  const int lane = (int)(gid & 31u);
%s%s%s""" % (blk_param, blk_decl, decode, arg_wave_decl))
    if args.early_exit and a_k_major:
        # The ticket register hands out roughly 8 claims per hardware work-group
        # whatever the block grid is (journal section 32), and the surplus claims
        # decode to block rows past M.  Without this return they run the whole k
        # loop and store to rows M..2M-1, which is both wasted work and memory
        # past the end of C.  The row base is the test, not the claim count: the
        # decode loop already saturates br at the last row block.
        o.append("""  /* surplus claim: no block to compute */
  if (br * MACRO_ROWS >= (NM >> 16)) return;
""")
    # Lane -> (row group, column group).  The column count decides how many lane
    # groups a row spans: with BC=64, C=8 there are eight column groups and four
    # row groups (1 wave covers 4*R rows x 64 columns); with BC=128, C=16 there
    # are eight column groups again but each is twice as wide, so the wave spans
    # 4*R rows x 128 columns -- the 12x16 tile of journal section 57.
    o.append("""  const int lr = (lane / %d) * ROWS_PER_LANE;
  const int lc = (lane %% %d) * COLS_PER_LANE;
""" % (col_groups_, col_groups_))
    if a_k_major:
        o.append("""  /* A is packed k-major: element (k, row) at k*M + row, so one lane's four
   * rows at one k are four consecutive floats -- one 64-byte line instead of
   * three extra lines per k (journal section 13.3).  N and M travel packed in
   * the fourth argument because the ABI has five slots. */
  const int N = NM & 0xffff;
  const int M = (NM >> 16) & 0xffff;
""")
    else:
        # The fourth argument is always packed as n | (m << 16) by
        # lggpu_kcd_backend.cc, so the row-major path has to mask too.  It used to
        # keep NM whole, which made every store address N-times too far and left
        # C untouched -- the 12-row tile wrote zeros with no fault until this was
        # found (journal section 83).  The shipped 16x8 kernel has the masked form
        # at fgemm32.cl:67, so the generator had drifted from it.
        o.append("  const int N = NM & 0xffff;\n")
        # The clamped row window needs M, which only the k-major path declared:
        # a macro tile that does not divide M with the row-major A layout used to
        # emit `M` undeclared and fail to compile (found on 2026-11-08 while
        # isolating the 12-row tile).  The launcher always packs M in the high
        # half of the fourth argument, so it is available either way.
        if args.macro_rows != 64:
            o.append("  const int M = (NM >> 16) & 0xffff;\n")
    if args.stage_b:
        # __local storage must be declared in the kernel's outermost scope; the
        # compute below reuses the same buffer for both sub-tiles.
        o.append("  __local float bs[%d];\n" % (args.stage_b * 64))
    # The unclamped row base is what the store mask must test: when the window is
    # clamped into range for the loads, the clamped rows hold duplicated data and
    # must not reach C.  Only a macro tile that does not divide M needs this.
    #
    # Turning this on for the 64-row tile as well was tried on 2026-11-08 to make
    # surplus claims harmless (the hardware issues more tickets than blocks, journal
    # sections 29-30).  It compiles but destroys the code: the image grew from 5224
    # to 17128 bytes, 512^3 went from 6.2 ms to 218 ms, and every output was zero
    # because the guarded stores never fired.  So the guard stays limited to the
    # macro tile that actually needs it, and the surplus-claim fix has to happen
    # somewhere else.
    guard = args.macro_rows != 64
    if args.block_waves > 1:
        # One sub-tile per wave: the slice index picks the row strip directly, so
        # the trip count is 1 (constant, which this backend needs) and no loop is
        # emitted at all.
        o.append("  {\n    const int s = wv;\n")
    else:
        o.append("  for (int s = 0; s < SUBTILES; ++s) {\n")
    if guard:
        o.append("    const int row0_raw = (br * MACRO_ROWS) + (s * SUB_ROWS) + lr;\n")
        o.append("    const int row0 =\n"
                 "        (row0_raw + ROWS_PER_LANE <= M) ? row0_raw : (M - ROWS_PER_LANE);\n")
    else:
        o.append("    const int row0 = (br * MACRO_ROWS) + (s * SUB_ROWS) + lr;\n")
    # Column clamp, the exact counterpart of the row clamp above.  Without it a macro
    # tile that does not divide N makes the last block column store past the end of C,
    # which is why the host had to truncate the block count (n / macro_cols) and
    # silently dropped those output elements.  Clamping repeats the last valid window
    # idempotently, which is what the row clamp already does, so a ceiling block count
    # becomes safe.
    if guard:
        o.append("    const int col0_raw = %s + lc;\n" % BCB)
        o.append("    const int col0 =\n"
                 "        (col0_raw + COLS_PER_LANE <= N) ? col0_raw : (N - COLS_PER_LANE);\n")
    else:
        o.append("    const int col0 = %s + lc;\n" % BCB)
    if a_k_major:
        o.append("    __global const float* a_ptr = Ap + (long)row0;\n")
    else:
        o.append("    __global const float* a_ptr = Ap + (long)row0 * KMAX;\n")
    o.append("    __global const float* b_ptr = Bp + (long)col0;\n")
    for i in range(R):
        for j in range(C):
            o.append("    float acc_%d_%d = 0.0f;" % (i, j))

    def emit_a(name, kexpr, const=True):
        q = "const float" if const else "float"
        if args.probe in ("alu", "alu0"):
            kexpr = "(kc & 7)" if args.probe == "alu" else "(kc & 0)"
        if args.drop_loads in ("a", "both"):
            kexpr = "0"
        if args.vec_ab and a_k_major and R % 4 == 0:
            # The lane's k-major rows at one k are consecutive floats, so every
            # group of four rows is one 16-byte load: R=8 needs two, R=4 one.
            #
            # The load is spelled as an int4 dereference, not vload4: v4f32 is
            # not a legal register type in this backend, so `load <4 x float>`
            # is scalarized by the type legalizer into four b32 loads (and
            # `vstore4` into four b32 stores).  v4i32 IS legal (VGPR128), and
            # LGGPUISelDAGToDAG selects it as load_v_flat_b128 -- the 16-byte
            # row the ISA defines.  as_float4 is a bitcast, so it costs nothing.
            # --buff-loads: one descriptor per k row, then every group is an immediate-offset
            # load.  The row descriptor's extent is 4096 bytes, i.e. the whole row at KMAX=1024,
            # and 4*g is a compile-time constant, which the instruction's uo12 field requires.
            # This is what removes the per-load 64-bit address: the kernel had 386 address adds
            # against 512 MACs, and the vendor's own inner loops never materialise an address at
            # all (journal 786, 788).
            # All loads first, then all the component extracts.  Extracting right after each load
            # makes the load's consumer appear immediately, which pins the backend's completion
            # fence to that spot and gives one CHECK per load -- six loads, six CHECKs before the
            # first FMA in the delivered kernel (journal 959).  as_float is a bitcast, so moving the
            # extract down costs nothing and lets -lggpu-flat-fence-late merge the waits.
            deferred_extracts = []
            for g in range(R // 4):
                if args.vec_int4 and args.buff_loads:
                    # Same form the row-chunk path uses (journal 795, 955): the descriptor covers the
                    # uniform part only (Ap plus this k row) and the lane's own byte offset rides in
                    # the instruction's vector address with idxen set.  The flat form has no offset
                    # field, so it rebuilds a 64-bit address per group -- 398 address instructions
                    # against 512 MACs in the delivered kernel (journal 953).
                    if g == 0:
                        o.append("      const int4 %sd = __lggpu_buffer_desc_row((long)(Ap + (long)(%s) * M));"
                                 % (name, kexpr))
                    o.append("      const int4 %sv%d = __lggpu_load_buff_off_idx(%sd, %d, (int)((long)row0 * 4));"
                             % (name, g, name, 16 * g))
                    for i in range(4):
                        deferred_extracts.append("      %s %s%d = as_float(%sv%d.%s);"
                                                 % (q, name, 4 * g + i, name, g, "xyzw"[i]))
                elif args.vec_int4:
                    vol = "volatile " if args.volatile_loads else ""
                    o.append("      const int4 %sv%d = *(%s__global const int4*)(a_ptr + (long)(%s) * M + %d);"
                             % (name, g, vol, kexpr, 4 * g))
                    for i in range(4):
                        deferred_extracts.append("      %s %s%d = as_float(%sv%d.%s);"
                                                 % (q, name, 4 * g + i, name, g, "xyzw"[i]))
                else:
                    o.append("      const float4 %sv%d = vload4(0, a_ptr + (long)(%s) * M + %d);"
                             % (name, g, kexpr, 4 * g))
                    for i in range(4):
                        deferred_extracts.append("      %s %s%d = %sv%d.%s;"
                                                 % (q, name, 4 * g + i, name, g, "xyzw"[i]))
            o.extend(deferred_extracts)
            return
        for i in range(R):
            if a_k_major:
                o.append("      %s %s%d = a_ptr[(long)(%s) * M + %d];" % (q, name, i, kexpr, i))
            elif args.volatile_loads:
                # volatile keeps clang's SLP vectorizer from fusing the R row loads
                # into one <64 x float> plus shufflevectors.  Those shuffles produce
                # 4-wide values the LGGPU OpenCL lowering has no lane entry for, and the
                # kernel stops with "narrow vector operand" (journal section 695).
                o.append("      %s %s%d = *(volatile const __global float*)(a_ptr + (long)%d * KMAX + (%s));"
                         % (q, name, i, i, kexpr))
            else:
                o.append("      %s %s%d = a_ptr[(long)%d * KMAX + (%s)];" % (q, name, i, i, kexpr))

    def emit_b(name, kexpr, const=True):
        q = "const float" if const else "float"
        if args.probe in ("alu", "alu0"):
            kexpr = "(kc & 7)" if args.probe == "alu" else "(kc & 0)"
        if args.drop_loads in ("b", "both"):
            kexpr = "0"
        if args.vec_ab and C % 4 == 0:
            # C contiguous columns: C/4 16-byte loads instead of C scalars.  The
            # shipped shapes are C=8 (two loads) and C=16 (four, journal section
            # 57's 12x16 tile); the loop is written for any multiple of four.
            if args.vec_int4:
                vol = "volatile " if args.volatile_loads else ""
                for g in range(C // 4):
                    tail = "" if g == 0 else " + %d" % (4 * g)
                    o.append("      const int4 %sv%d = *(%s__global const int4*)(b_ptr + (long)(%s) * N%s);"
                             % (name, g, vol, kexpr, tail))
                for j in range(C):
                    g, lane_in_group = divmod(j, 4)
                    o.append("      %s %s%d = as_float(%sv%d.%s);"
                             % (q, name, j, name, g, "xyzw"[lane_in_group]))
                return
        if args.vec_ab and args.vec_int4 and C % 4 in (2, 3):
            # Six columns per lane is the vendor's own thread tile (TT4_6, journal
            # section 141) and it used to fall through to six scalar loads, which
            # cost ~10 memory operations per 24 FMAs and measured 5.4 GFLOPS
            # (section 143).  Four of the columns are one 16-byte load and the rest
            # are a single 8-byte load (plus one scalar when the remainder is three);
            # the per-lane column base is a multiple of two, so the pair is aligned.
            vol = "volatile " if args.volatile_loads else ""
            groups, rem = C // 4, C % 4
            for g in range(groups):
                tail = "" if g == 0 else " + %d" % (4 * g)
                o.append("      const int4 %sv%d = *(%s__global const int4*)(b_ptr + (long)(%s) * N%s);"
                         % (name, g, vol, kexpr, tail))
                for i in range(4):
                    o.append("      %s %s%d = as_float(%sv%d.%s);"
                             % (q, name, 4 * g + i, name, g, "xyzw"[i]))
            base = 4 * groups
            o.append("      const int2 %sp = *(%s__global const int2*)(b_ptr + (long)(%s) * N + %d);"
                     % (name, vol, kexpr, base))
            o.append("      %s %s%d = as_float(%sp.x);" % (q, name, base, name))
            o.append("      %s %s%d = as_float(%sp.y);" % (q, name, base + 1, name))
            if rem == 3:
                o.append("      %s %s%d = b_ptr[(long)(%s) * N + %d];"
                         % (q, name, base + 2, kexpr, base + 2))
            return
        for j in range(C):
            o.append("      %s %s%d = b_ptr[(long)(%s) * N + %d];" % (q, name, j, kexpr, j))

    def emit_fma(a_prefix, b_prefix):
        for i in range(R):
            for j in range(C):
                o.append("      acc_%d_%d += %s%d * %s%d;" % (i, j, a_prefix, i, b_prefix, j))

    if args.stage_wave:
        # Wave-local staging through the raw scratch space (journal sections 42
        # and 43).  Within one k the wave's row groups all read the same A rows
        # and its column groups all read the same 64 B columns, so the direct
        # form issues R/4 + C/4 16-byte global loads per lane for R*C FMAs while
        # the sub-tile only *needs* SUB_ROWS + 64 floats in total.  Here each
        # lane fetches four of them once, writes them to scratch, and every lane
        # reads its own R + C operands back:
        #   per lane per k: 1 global 16-byte load, 4 scratch stores and R + C
        #   scratch loads instead of R/4 + C/4 global 16-byte loads.
        # A 16-byte scratch row does not exist (b32/b64 only), so the four
        # floats go out as four b32 stores.
        # No barrier: the stores and the loads are in program order inside one
        # wave, and section 42.3 measured that lanes of a wave see each other's
        # stores.  If the eight waves of a work-group shared this space, the
        # correctness check would fail, so the kernel is also the sharing test.
        if not (a_k_major and K == 1):
            raise SystemExit("--stage-wave needs --kstep 1 --a-layout k")
        n_a = sub_rows                 # A floats one sub-tile needs (one per row)
        n_b = 64                       # B floats (one per column)
        lanes_a = n_a // 4             # one lane stages four floats
        lanes_b = n_b // 4
        if lanes_a + lanes_b > 32:
            raise SystemExit("staging needs %d lanes, only 32 exist" % (lanes_a + lanes_b))
        b_off = n_a * 4                # B's byte offset inside the staging area
        pad_off = (n_a + n_b) * 4      # lanes that stage nothing write here
        o.append("  /* staging: %d A rows + %d B columns = %d bytes per wave */"
                 % (n_a, n_b, (n_a + n_b) * 4))
        o.append("  const int sm_off = %d;" % args.sm_base)
        o.append("  __global const float* a_blk = Ap + (long)(br * MACRO_ROWS + (s * SUB_ROWS));")
        o.append("  __global const float* b_blk = Bp + (long)%s;" % BCB)
        o.append("  for (int kc = 0; kc < KMAX; kc += 1) {")
        o.append("    /* lane < %d stages four A rows, then %d lanes four B columns */"
                 % (lanes_a, lanes_b))
        o.append("    const int is_a = (lane < %d) ? 1 : 0;" % lanes_a)
        o.append("    const int is_b = (lane >= %d && lane < %d) ? 1 : 0;"
                 % (lanes_a, lanes_a + lanes_b))
        o.append("    __global const float* sp =")
        o.append("        is_a ? (a_blk + (long)kc * M + (long)(lane << 2))")
        o.append("             : (is_b ? (b_blk + (long)kc * N + (long)((lane - %d) << 2))"
                 % lanes_a)
        o.append("                      : b_blk);")
        o.append("    const int so = is_a ? (lane << 4)")
        o.append("                  : (is_b ? %d + ((lane - %d) << 4) : %d + ((lane - %d) << 4));"
                 % (b_off, lanes_a, pad_off, lanes_a + lanes_b))
        # volatile keeps clang from splitting the 16-byte staging load (SROA), but the
        # LGGPU OpenCL lowering rejects the resulting value with "narrow vector
        # operand": the volatile load never enters the wide-memory set, so the operand
        # read by its constant-index extracts is missing from the lane map.  The real
        # fix belongs in the backend; LGGPU_STAGE_VOLATILE=0 is the local experiment
        # that shows whether dropping volatile is enough.
        stage_vol = "volatile " if os.environ.get("LGGPU_STAGE_VOLATILE", "1") != "0" else ""
        if os.environ.get("LGGPU_STAGE_SCALAR", "0") == "1":
            # Four scalar loads instead of one 16-byte load.  The wide form is refused by
            # the LGGPU OpenCL lowering ("narrow vector operand") because the pointer it
            # reads through is chosen by a per-lane select: the select is scalarised by
            # the lane machinery while the wide load is not, so the vector's consumers
            # lose their operand from the lane map.  Until the backend handles that, the
            # scalar form is the only one that compiles.
            for j in range(4):
                o.append("    __lggpu_sm_store_i32(sm_off + so + %d, sp[%d]);" % (4 * j, j))
        else:
            o.append("    const int4 sv = *(%s__global const int4*)sp;" % stage_vol)
            for j in range(4):
                o.append("    __lggpu_sm_store_i32(sm_off + so + %d, sv.%s);"
                         % (4 * j, "xyzw"[j]))
        # Read back.  Grouped (default) emits every scratch load before the FMAs,
        # so the completion pass fuses them into one wait per k; interleaved emits
        # one load per row and keeps only C + 1 values live, which is what the
        # 128-accumulator shape needs but costs one wait per load (measured: 69
        # waits in the loop body, 5.1 -> 733 ms, journal section 43).
        if args.stage_reads == "grouped":
            for i in range(R):
                o.append("    const float a_%d = as_float(__lggpu_sm_load_i32(sm_off + ((lr + %d) << 2)));"
                         % (i, i))
            for j in range(C):
                o.append("    const float b_%d = as_float(__lggpu_sm_load_i32(sm_off + %d + ((lc + %d) << 2)));"
                         % (j, b_off, j))
            for i in range(R):
                for j in range(C):
                    o.append("    acc_%d_%d += a_%d * b_%d;" % (i, j, i, j))
        else:
            for j in range(C):
                o.append("    const float b_%d = as_float(__lggpu_sm_load_i32(sm_off + %d + ((lc + %d) << 2)));"
                         % (j, b_off, j))
            for i in range(R):
                o.append("    const float a_%d = as_float(__lggpu_sm_load_i32(sm_off + ((lr + %d) << 2)));"
                         % (i, i))
                for j in range(C):
                    o.append("    acc_%d_%d += a_%d * b_%d;" % (i, j, i, j))
        o.append("  }")
        o.append("")

    if args.stage_b:
        # Stage B[kb .. kb+KBLK-1][0..63] in __local once per k block: the wave's
        # four row groups all read the same 64 columns, so without staging each of
        # B's lines makes four separate trips from DRAM (the LG200 has no L2), and
        # the kernel is latency-bound (journal section 16.2).  The launcher maps
        # its 32 KiB local object at 0x750000000 and compile_opencl.py passes the
        # same address as -lggpu-opencl-local-base for ABI >= 5, so this is the
        # one address the kernel and the launcher already agree on.
        kb = args.stage_b
        # The staging is cooperative across the whole WORK-GROUP, so the width is
        # 32 lanes per wave times the waves in the group.  With one wave per group
        # that is the original 32; the vendor runs eight waves per group and stages
        # with all 256 threads, which is what makes a 12-k block fit (journal
        # section 187).
        group_lanes = 32 * args.block_waves
        per_lane = (kb * BC + group_lanes - 1) // group_lanes
        # group_lanes is a power of two, so the group-local id is a mask of the
        # global one; the backend has no separate local id here.
        o.append("  const int gid_in_group = (int)(get_global_id(0)) & %d;"
                 % (group_lanes - 1))
        o.append("    __global const float* b_base = Bp + (long)%s;" % BCB)
        o.append("    for (int kb = 0; kb < KMAX; kb += %d) {" % kb)
        o.append("      /* stage: %d floats per lane of %d, then a barrier */"
                 % (per_lane, group_lanes))
        o.append("      for (int q = 0; q < %d; ++q) {" % per_lane)
        o.append("        const int idx = q * %d + gid_in_group;" % group_lanes)
        o.append("        if (idx < %d) {" % (kb * BC))
        o.append("          bs[idx] = b_base[(long)(kb + (idx / %d)) * N + (idx %% %d)];"
                 % (BC, BC))
        o.append("        }")
        o.append("      }")
        # A group wider than one wave needs the hardware rendezvous: the OpenCL
        # barrier lowers to a completion CHECK because the ABI runs one wave per
        # group, and a check does not order another wave's stores.  The __lggpu_
        # barrier marker is the opt-in the compiler documents for this case.
        stage_bar = ("__lggpu_barrier()" if args.block_waves > 1
                     else "barrier(CLK_LOCAL_MEM_FENCE)")
        o.append("      %s;" % stage_bar)
        for t in range(kb):
            o.append("      /* k = kb + %d: %d A loads from DRAM, %d FMAs, B from local */"
                     % (t, R, R * C))
            o.append("      {")
            emit_a("a%d_" % t, "kb + %d" % t)
            for j in range(C):
                o.append("      const float b%d_%d = bs[%d * %d + lc + %d];"
                         % (t, j, t, BC, j))
            emit_fma("a%d_" % t, "b%d_" % t)
            o.append("      }")
        o.append("      %s;" % stage_bar)
        o.append("    }")
    elif args.probe == "cover":
        # No compute: bump the counter that sits at the first element of the block
        # this wave decoded.  Zero means a block no wave ever claimed, more than one
        # means two waves wrote the same rows -- the two ways a multi-wave dispatch
        # can go wrong, told apart by one run.  The decode above is this generator's
        # own, so the numbers describe the real kernel's geometry.
        o.append("    if (br * MACRO_ROWS < (NM >> 16)) {")
        o.append("      C[((br * MACRO_ROWS) * (NM & 0xffff)) + (bc * %d)] += 1.0f;" % BC)
        o.append("    }")
    elif args.probe == "fma":
        # Loads once, outside the loop; the loop body is 64 FMAs only.  Whatever
        # this measures is the ceiling of the kernel's ALU shape -- if it is not
        # far above the real kernel, the FMA/issue design is the limit, not memory.
        emit_a("a_", "0")
        emit_b("b_", "0")
        o.append("    for (int kc = 0; kc < KMAX; kc += 1) {")
        emit_fma("a_", "b_")
        o.append("    }")
    elif args.prefetch:
        # One k step ahead in registers: the loads for k+1 are issued before the
        # FMAs for k, so an iteration overlaps its memory latency with the
        # previous iteration's arithmetic instead of waiting for it.  The kernel
        # is latency-bound (journal section 16.2), which is what this attacks.
        o.append("    /* k = 0 preloaded, then each iteration computes k while k+1 loads */")
        emit_a("pa_", "0", const=False)
        emit_b("pb_", "0", const=False)
        o.append("    for (int kc = 0; kc + 1 < KMAX; kc += 1) {")
        emit_a("na_", "kc + 1")
        emit_b("nb_", "kc + 1")
        emit_fma("pa_", "pb_")
        for i in range(R):
            o.append("      pa_%d = na_%d;" % (i, i))
        for j in range(C):
            o.append("      pb_%d = nb_%d;" % (j, j))
        o.append("    }")
        emit_fma("pa_", "pb_")
    else:
        if args.incr_ptr and a_k_major and args.pipeline:
            # Software-pipelined k batches.  The k loop carries the *previous*
            # batch's operands (`p_`) while the current batch's loads (`n_`) are in
            # flight, so the FMAs of one batch overlap the memory latency of the
            # next.  The completion wait lands in front of the first consumer of
            # `n_`, which is the FMA of the following iteration, so the wait itself
            # stays off the critical path -- that is the whole point: --kstep 4
            # already amortises one wait over four k values, and this hides what
            # remains (journal section 96).
            o.append("    /* pipelined: batch kc+%d loads while batch kc computes */" % K)
            o.append("    __global const float* ap = a_ptr;")
            o.append("    __global const float* bp = b_ptr;")
            for t in range(K):
                a_off = "" if t == 0 else " + (long)%d * M" % t
                b_off = "" if t == 0 else " + (long)%d * N" % t
                for g in range(R // 4):
                    o.append("    int4 p%d_a%d = *(volatile __global const int4*)(ap%s + %d);"
                             % (t, g, a_off, 4 * g))
                for g in range(C // 4):
                    tail = "" if g == 0 else " + %d" % (4 * g)
                    o.append("    int4 p%d_b%d = *(volatile __global const int4*)(bp%s%s);"
                             % (t, g, b_off, tail))
            o.append("    for (int kc = %d; kc < KMAX; kc += %d) {" % (K, K))
            o.append("      __global const float* nap = ap + (long)%d * M;" % K)
            o.append("      __global const float* nbp = bp + (long)%d * N;" % K)
            for t in range(K):
                a_off = "" if t == 0 else " + (long)%d * M" % t
                b_off = "" if t == 0 else " + (long)%d * N" % t
                for g in range(R // 4):
                    o.append("      const int4 n%d_a%d = *(volatile __global const int4*)(nap%s + %d);"
                             % (t, g, a_off, 4 * g))
                for g in range(C // 4):
                    tail = "" if g == 0 else " + %d" % (4 * g)
                    o.append("      const int4 n%d_b%d = *(volatile __global const int4*)(nbp%s%s);"
                             % (t, g, b_off, tail))
            for t in range(K):
                for g in range(R // 4):
                    for i in range(4):
                        o.append("      const float a%d_%d = as_float(p%d_a%d.%s);"
                                 % (t, 4 * g + i, t, g, "xyzw"[i]))
                for g in range(C // 4):
                    for j in range(4):
                        o.append("      const float b%d_%d = as_float(p%d_b%d.%s);"
                                 % (t, 4 * g + j, t, g, "xyzw"[j]))
            for t in range(K):
                for i in range(R):
                    for j in range(C):
                        o.append("      acc_%d_%d += a%d_%d * b%d_%d;"
                                 % (i, j, t, i, t, j))
            o.append("      ap = nap;")
            o.append("      bp = nbp;")
            for t in range(K):
                # Assign the four components, not the vector: a v4i32 vector
                # assignment comes back as an unselectable `v4f32 = bitcast`.
                for g in range(R // 4):
                    for c in "xyzw":
                        o.append("      p%d_a%d.%s = n%d_a%d.%s;" % (t, g, c, t, g, c))
                for g in range(C // 4):
                    for c in "xyzw":
                        o.append("      p%d_b%d.%s = n%d_b%d.%s;" % (t, g, c, t, g, c))
            o.append("    }")
            # Epilogue: the last batch, whose loads never entered the loop.
            for t in range(K):
                for g in range(R // 4):
                    for i in range(4):
                        o.append("    const float ea%d_%d = as_float(p%d_a%d.%s);"
                                 % (t, 4 * g + i, t, g, "xyzw"[i]))
                for g in range(C // 4):
                    for j in range(4):
                        o.append("    const float eb%d_%d = as_float(p%d_b%d.%s);"
                                 % (t, 4 * g + j, t, g, "xyzw"[j]))
            for t in range(K):
                for i in range(R):
                    for j in range(C):
                        o.append("    acc_%d_%d += ea%d_%d * eb%d_%d;"
                                 % (i, j, t, i, t, j))
        elif args.incr_ptr and a_k_major:
            # Advance two pointers instead of recomputing (kc)*M and (kc)*N: the
            # generated assembly otherwise spends ~234 integer instructions (63-bit
            # add/addc pairs, multiplies, shifts) against 64 FMAs, which is where
            # the 21%-of-clpeak plateau came from (journal section 21).
            o.append("    __global const float* ap = a_ptr;")
            o.append("    __global const float* bp = b_ptr;")
            # --unroll repeats the k batch inside one loop body.  With --buff-loads that is what
            # makes the conversion pay: a descriptor costs about two address operations to
            # build, so rebuilding nine of them every four k values cancelled almost all of the
            # saving (386 -> 354 in journal 790).  Unrolling by U amortises that over U times the
            # loads, while the offsets inside a batch stay immediate.
            o.append("    for (int kc = 0; kc < KMAX; kc += %d) {" % (K * args.unroll))
            # --loads-first issues every k batch's loads before the first FMA, so
            # the pass that puts one completion wait in front of the first consumer
            # emits ONE drain per K k values instead of one per k.  The kernel is
            # latency-bound (journal section 16.2): per k it waits ~memory latency
            # and then computes 128 FMAs, and two waves per SIMD only half cover
            # that wait.  Two k values per drain turns the ratio from
            # 2*128/(L+128) into 2*256/(L+256), which for L ~ 512 cycles is 0.40 ->
            # 0.67 of the FP32 peak.
            saved_fma = []
            if args.loads_first and K > 1:
                o.append("      { /* %d k values: all %d loads, then %d FMAs */"
                         % (K, K * (R + C), K * R * C))
            for u in range(args.unroll):
              for t in range(K):
                tid = u * K + t
                if not (args.loads_first and K > 1):
                    o.append("      /* k = kc + %d: %d loads, then %d FMAs */" % (tid, R + C, R * C))
                    o.append("      {")
                if (args.row_chunk and args.row_chunk < R and args.vec_ab
                        and args.vec_int4 and R % 4 == 0 and C % 4 == 0
                        and args.row_chunk % 4 == 0):
                    # Chunked form: B first (C registers), then each chunk's A rows
                    # loaded immediately before their FMAs, so the live set is
                    # accumulators + CH + C instead of accumulators + R + C.  A tile
                    # wider than 16 rows needs this to stay under 256 registers.
                    vol = "volatile " if args.volatile_loads else ""
                    off = "" if t == 0 else " + (long)%d * N" % t
                    for g in range(C // 4):
                        tail = "" if g == 0 else " + %d" % (4 * g)
                        o.append("      const int4 b%d_v%d = *(%s__global const int4*)(bp%s%s);"
                                 % (t, g, vol, off, tail))
                    for j in range(C):
                        g, k = divmod(j, 4)
                        o.append("      const float b%d_%d = as_float(b%d_v%d.%s);"
                                 % (t, j, t, g, "xyzw"[k]))
                    aoff = "" if t == 0 else " + (long)%d * M" % t
                    for lo in range(0, R, args.row_chunk):
                        o.append("      { /* rows %d..%d */" % (lo, lo + args.row_chunk))
                        for g in range(lo // 4, (lo + args.row_chunk) // 4):
                            o.append("      const int4 a%d_v%d = *(%s__global const int4*)(ap%s + %d);"
                                     % (t, g, vol, aoff, 4 * g))
                            for i in range(4):
                                o.append("      const float a%d_%d = as_float(a%d_v%d.%s);"
                                         % (t, 4 * g + i, t, g, "xyzw"[i]))
                        for i in range(lo, lo + args.row_chunk):
                            for j in range(C):
                                o.append("      acc_%d_%d += a%d_%d * b%d_%d;"
                                         % (i, j, t, i, t, j))
                        o.append("      }")
                    o.append("      }")
                    continue
                # Each sub-iteration of the k batch is a different k, so it has to
                # step the pointer by its own row: with an incrementing pointer the
                # generator used to emit the same address for every t, which made
                # --kstep above 1 read k = kc over and over (wrong results, and a
                # flattering cache profile; found in journal section 84).
                a_off = "" if tid == 0 else " + (long)%d * M" % tid
                b_off = "" if tid == 0 else " + (long)%d * N" % tid
                if args.vec_ab and R % 4 == 0:
                    if args.vec_int4 and args.buff_loads:
                        # One descriptor for this k, then one buffer load per 16-byte
                        # group whose byte offset is an immediate.  The flat form has
                        # no offset field, so it would have to add a 64-bit address
                        # per group (journal sections 146 and 148).
                        # The descriptor must be WAVE-UNIFORM: it is an SGPR quad, and feeding it
                        # a_ptr -- which carries row0 and therefore the lane -- made the hardware
                        # read one lane's base as the shared one and the rest of the wave fault
                        # (journal 792).  So the base here is the uniform part only (Ap plus the
                        # k row), and the lane's own byte offset rides in the instruction's vector
                        # address with idxen set (journal 795, verified on hardware).
                        # The row form has a 4096-byte extent, not 64: with idxen the lane's own
                        # byte offset counts against it, and row0 reaches 2044 bytes at m=512, so
                        # the 64-byte descriptor silently clamped every access past the first
                        # sixteen floats (measured: bad=8153 at 512^3 with the small extent).
                        o.append("      const int4 a%d_d = __lggpu_buffer_desc_row((long)(Ap + (long)(kc + %d) * M));"
                                 % (tid, tid))
                        for g in range(R // 4):
                            o.append("      const int4 a%d_v%d = __lggpu_load_buff_off_idx(a%d_d, %d, (int)((long)row0 * 4));"
                                     % (tid, g, tid, 16 * g))
                            for i in range(4):
                                o.append("      const float a%d_%d = as_float(a%d_v%d.%s);"
                                         % (tid, 4 * g + i, tid, g, "xyzw"[i]))
                    else:
                        for g in range(R // 4):
                            if args.vec_int4:
                                vol = "volatile " if args.volatile_loads else ""
                                o.append("      const int4 a%d_v%d = *(%s__global const int4*)(ap%s + %d);"
                                         % (t, g, vol, a_off, 4 * g))
                                for i in range(4):
                                    o.append("      const float a%d_%d = as_float(a%d_v%d.%s);"
                                             % (t, 4 * g + i, t, g, "xyzw"[i]))
                            else:
                                o.append("      const float4 a%d_v%d = vload4(0, ap%s + %d);"
                                         % (t, g, a_off, 4 * g))
                                for i in range(4):
                                    o.append("      const float a%d_%d = a%d_v%d.%s;"
                                             % (t, 4 * g + i, t, g, "xyzw"[i]))
                else:
                    for i in range(R):
                        if t == 0:
                            o.append("      const float a%d_%d = ap[%d];" % (t, i, i))
                        else:
                            o.append("      const float a%d_%d = ap[(long)%d * M + %d];"
                                     % (t, i, t, i))
                if args.vec_ab and C % 4 == 0:
                    if args.vec_int4 and args.buff_loads:
                        # Same split as A: uniform base in the descriptor, the lane's offset in
                        # the vector address (journal 793, 795).
                        o.append("      const int4 b%d_d = __lggpu_buffer_desc_row((long)(Bp + (long)(kc + %d) * N));"
                                 % (tid, tid))
                        for g in range(C // 4):
                            o.append("      const int4 b%d_v%d = __lggpu_load_buff_off_idx(b%d_d, %d, (int)((long)col0 * 4));"
                                     % (tid, g, tid, 16 * g))
                        for j in range(C):
                            g, k = divmod(j, 4)
                            o.append("      const float b%d_%d = as_float(b%d_v%d.%s);"
                                     % (tid, j, tid, g, "xyzw"[k]))
                    elif args.vec_int4:
                        vol = "volatile " if args.volatile_loads else ""
                        for g in range(C // 4):
                            tail = "" if g == 0 else " + %d" % (4 * g)
                            o.append("      const int4 b%d_v%d = *(%s__global const int4*)(bp%s%s);"
                                     % (t, g, vol, b_off, tail))
                        for j in range(C):
                            g, k = divmod(j, 4)
                            o.append("      const float b%d_%d = as_float(b%d_v%d.%s);"
                                     % (t, j, t, g, "xyzw"[k]))
                    else:
                        for g in range(C // 4):
                            tail = "" if g == 0 else " + %d" % (4 * g)
                            o.append("      const float4 b%d_v%d = vload4(0, bp%s);" % (t, g, tail))
                        for j in range(C):
                            g, k = divmod(j, 4)
                            o.append("      const float b%d_%d = b%d_v%d.%s;"
                                     % (t, j, t, g, "xyzw"[k]))
                elif args.vec_ab and args.vec_int4 and C % 4 in (2, 3):
                    # Mixed width, same reason as in emit_b: a six-column thread tile
                    # is the vendor's own (TT4_6) and six scalar loads per k measured
                    # 5.4 GFLOPS (journal sections 141-143).
                    vol = "volatile " if args.volatile_loads else ""
                    groups, rem = C // 4, C % 4
                    for g in range(groups):
                        tail = "" if g == 0 else " + %d" % (4 * g)
                        o.append("      const int4 b%d_v%d = *(%s__global const int4*)(bp%s%s);"
                                 % (t, g, vol, b_off, tail))
                        for i in range(4):
                            o.append("      const float b%d_%d = as_float(b%d_v%d.%s);"
                                     % (t, 4 * g + i, t, g, "xyzw"[i]))
                    base = 4 * groups
                    o.append("      const long b%d_p = *(%s__global const long*)(bp%s + %d);"
                             % (t, vol, b_off, base))
                    o.append("      const float b%d_%d = as_float((uint)(b%d_p & 0xffffffffL));"
                             % (t, base, t))
                    o.append("      const float b%d_%d = as_float((uint)(b%d_p >> 32));"
                             % (t, base + 1, t))
                    if rem == 3:
                        o.append("      const float b%d_%d = bp%s[%d];"
                                 % (t, base + 2, b_off, base + 2))
                else:
                    for j in range(C):
                        o.append("      const float b%d_%d = bp[%d];" % (t, j, j))
                before_fma = len(o)
                emit_fma("a%d_" % tid, "b%d_" % tid)
                if args.loads_first and K > 1:
                    # Hold the FMAs back until every k batch has issued its loads.
                    saved_fma.extend(o[before_fma:])
                    del o[before_fma:]
                else:
                    o.append("      }")
            if args.loads_first and K > 1:
                # A compiler barrier, because the loads-first emission alone was not enough: the
                # scheduler sinks the loads back between the FMAs and the image ends up with 16
                # loads before its first MAC instead of the shipped image's 41 of 43.  That depth
                # is exactly what justifies 256 registers and hides the latency the two-wave limit
                # leaves exposed (journal 875).
                if not os.environ.get("LGGPU_NO_BARRIER"):
                    o.append("      __asm__ __volatile__(\"\" ::: \"memory\");")
                o.extend(saved_fma)
                o.append("      }")
            o.append("      ap += M * %d;" % (K * args.unroll))
            o.append("      bp += N * %d;" % (K * args.unroll))
            o.append("    }")
        else:
            o.append("\n    for (int kc = 0; kc < KMAX; kc += %d) {" % (K * args.unroll))
            nbatch = K * args.unroll
            if args.loads_first and nbatch > 1:
                # Hoisting in the plain path, which never had it: --loads-first only reached the
                # other branch, so this recipe always emitted load-then-FMA per k and held just 16
                # loads in flight where the shipped image holds 41 of its 43 before the first MAC
                # (journal 875/876).  One scope for every batch's loads, then one for every FMA.
                o.append("      { /* %d k values: all %d loads, then %d FMAs */"
                         % (nbatch, nbatch * (R + C), nbatch * R * C))
                for u in range(args.unroll):
                    for t in range(K):
                        kexpr = "kc + %d" % (u * K + t)
                        emit_a("a%d_%d_" % (u, t), kexpr)
                        emit_b("b%d_%d_" % (u, t), kexpr)
                if not os.environ.get("LGGPU_NO_BARRIER"):
                    o.append("      __asm__ __volatile__(\"\" ::: \"memory\");")
                for u in range(args.unroll):
                    for t in range(K):
                        emit_fma("a%d_%d_" % (u, t), "b%d_%d_" % (u, t))
                o.append("      }")
            else:
                for u in range(args.unroll):
                    for t in range(K):
                        kexpr = "kc + %d" % (u * K + t)
                        o.append("      /* k = %s: %d loads, then %d FMAs */"
                                 % (kexpr, R + C, R * C))
                        o.append("      {")
                        emit_a("a%d_%d_" % (u, t), kexpr)
                        emit_b("b%d_%d_" % (u, t), kexpr)
                        emit_fma("a%d_%d_" % (u, t), "b%d_%d_" % (u, t))
                        o.append("      }")
            o.append("    }")
    o.append("")
    # Rows past the matrix are masked.  Two reasons this is unconditional now: a
    # 96-row macro tile does not divide 512, and the hardware issues more tickets
    # than blocks (8x for small shapes, 1.9x at 512^3), so surplus waves land on
    # block indices past the last row.
    o.append("  /* rows past M are not stored (macro tiles do not divide M, surplus claims) */")
    # Vector stores where they are aligned: COLS_PER_LANE is a multiple of 4, so
    # two float4 stores per row; a scalar fallback keeps other widths legal.
    #
    # The per-row `rr < M` branch is what turns this kernel into the SIMT item
    # interpreter: it depends on the lane, so the CFG becomes divergent, and that
    # pass then builds one block per source block with a PHI slot per value -- 181
    # blocks and 386 copies at the loop head for a 20-row tile, which is what made
    # every tile wider than 128 accumulators spill (journal section 89).  It is also
    # unnecessary: row0 is clamped into range above, so every row this lane writes
    # is valid, and a surplus claim repeats the last valid window with the values
    # that window already holds (idempotent).  --store-guard restores the branch for
    # a tile whose clamp is under test.
    if args.drop_stores:
        # Sum every accumulator and store that one word.  The FMAs cannot be dropped (the sum
        # depends on all of them) but C is written once instead of R*C times, so the measured
        # difference against the normal kernel is what the stores cost (journal 964/965).
        names = ["acc_%d_%d" % (i, j) for i in range(R) for j in range(C)]
        o.append("  {")
        o.append("    float t = %s;" % " + ".join(names))
        o.append("    C[(long)row0 * N + col0] = t;")
        o.append("  }")
    elif C % 4 == 0:
        for i in range(R):
            # Store at the row the accumulation actually used (row0, after the
            # clamp), not the raw row: clamping shifts the window, and writing at
            # raw+i puts acc_i two rows away from the data it holds.
            o.append("    {\n      const int rr = row0 + %d;" % i)
            if guard and args.store_guard:
                o.append("      if (rr < M) {")
            o.append("      __global float* c = C + (long)rr * N + col0;")
            for q in range(C // 4):
                names = ", ".join("acc_%d_%d" % (i, 4 * q + j) for j in range(4))
                if args.int4_stores:
                    # int4, not vstore4: v4f32 is not a legal register type here, so `vstore4` is
                    # scalarised into four b32 stores (that is why the delivered kernel shows 128
                    # store_v_flat_b32).  v4i32 IS legal -- it selects store_v_flat_b128, the 16-byte
                    # row the ISA defines, exactly as the int4 loads select load_v_flat_b128.
                    ints = ", ".join("as_int(acc_%d_%d)" % (i, 4 * q + j) for j in range(4))
                    o.append("      *(__global int4*)(c + %d) = (int4)(%s);" % (4 * q, ints))
                else:
                    o.append("      vstore4((float4)(%s), 0, c + %d);" % (names, 4 * q))
            if guard and args.store_guard:
                o.append("      }")
            o.append("    }")
    else:
        for i in range(R):
            o.append("    {\n      const int rr = row0 + %d;" % i)
            if guard:
                o.append("      if (rr < M) {")
            o.append("      __global float* c = C + (long)rr * N + col0;")
            for j in range(C):
                o.append("      c[%d] = acc_%d_%d;" % (j, i, j))
            if guard:
                o.append("      }")
            o.append("    }")
    # Close the stride loop first when ticket mode opened one (see --ticket-stride).
    stride_tail = "  }\n" if (ticket and args.ticket_stride > 1) else ""
    o.append("  }\n" + stride_tail + "}")

    text = "\n".join(o) + "\n"
    if args.out == "-":
        print(text, end="")
    else:
        with open(args.out, "w") as f:  # noqa: P201 - generator output, not a repo edit
            f.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
