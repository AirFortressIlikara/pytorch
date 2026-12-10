#!/usr/bin/env python3
"""Build and vary the deployed int8 champion kernel.

There is no from-scratch emitter for this kernel: `gemm32_1024_intrinsics.cl` is hand-maintained
(8-argument ABI, ticket block claim, software-pipelined k body, hand-tuned store epilogue) and the
older `asm/gen_gemm.py` emits a different, 4-argument kernel.  So the source of truth stays the .cl
and this script does two things:

  --verify     rebuild the .cl and check it reproduces the deployed image byte for byte
               (md5 3b02cd9f..., FNV-1a 0x5d80c9615c6fa2c5 = the pin in kKbTiers kb=112)

  --k-param    emit a runtime-k-loop variant (nine-argument signature, KN last).  **This does not
               compile on this backend** and is kept as the recorded negative result: llc aborts with
               "Cannot select: t527: v4i32 = select_cc ..." because the instruction selector cannot
               lower the loop's back edge (the same limitation the workspace documented for a branch
               in the kernel body).  The MMA body therefore has to stay fully unrolled, which is why
               K is baked into the image in the first place -- not a design preference.

The usable consequence is K-SPECIALISED images instead of K-parameterised ones: the unrolled body is
a clean period-3 rotation (37 + 37 + 36 blocks plus one drain block), so one image per K value we care
about can be tiled from the trusted pattern.  Tiling must first reproduce nkb=112 byte for byte before
any other K is generated.

Usage:
  python3 gen_gemm32_variants.py --verify  [--src PATH] [--compile DIR]
  python3 gen_gemm32_variants.py --k-param --out PATH [--src PATH]
"""
import argparse
import hashlib
import os
import pathlib
import re
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = next((parent for parent in HERE.parents if (parent / "lg200-llvm").is_dir()), HERE)
DEFAULT_SRC = HERE / "gemm32_1024_intrinsics.cl"
DEPLOYED_MD5 = "3b02cd9f29d020f4e4d4f440654b319a"
DEPLOYED_FNV = 0x5D80C9615C6FA2C5          # kKbTiers kb=112 pin in lggpu_kcd_backend.cc

# Markers in the maintained source.  The transform keys off these rather than line numbers, so an
# edit that shifts lines does not silently change what gets replaced.
BODY_START = "  int w3 = 0;\n"
EPILOGUE_START = "  {\n  const unsigned tr = r0 + 0u;\n"


def fnv1a64(data):
    h = 0xCBF29CE484222325
    for byte in data:
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def compile_cl(src_path, out_path, artifacts):
    env = dict(os.environ)
    env.update({
        "LGGPU_LLVM_BIN": str(REPO / "work/tmp/llvmbin"),
        "LGGPU_LLC_REAL": str(REPO / "lg200-llvm/build/bin/llc"),
        "LGGPU_CLANG": str(REPO / "lg200-llvm/build/bin/clang"),
        "LGGPU_OPENCL_SIMT": "1",
        "LGGPU_LLVM_NATIVE_ABI": "5",
        "LGGPU_OPENCL_ALLOW_ATOMIC": "1",
        "LGGPU_ALLOW_DYNAMIC_MMA_WINDOW": "1",
        "LGGPU_LLVM_ARTIFACTS": str(artifacts),
    })
    with open(src_path, "rb") as f:
        proc = subprocess.run(
            [sys.executable, str(REPO / "lg200-llvm/tools/compile_opencl.py"),
             "--kernel", "gemm32", "--abi", "5"],
            stdin=f, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode != 0:
        sys.stderr.write(proc.stderr.decode(errors="replace")[-2000:])
        return False
    pathlib.Path(out_path).write_bytes(proc.stdout)
    return True


def verify(args):
    artifacts = pathlib.Path(args.compile) / "art" / "verify"
    out = pathlib.Path(args.compile) / "gemm32_verify.lgb"
    pathlib.Path(args.compile).mkdir(parents=True, exist_ok=True)
    if not compile_cl(args.src, out, artifacts):
        print("FAIL: the source does not compile")
        return 1
    data = out.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    fnv = fnv1a64(data)
    ok = True
    if md5 != DEPLOYED_MD5:
        print("FAIL md5  %s != deployed %s" % (md5, DEPLOYED_MD5))
        ok = False
    if fnv != DEPLOYED_FNV:
        print("FAIL fnv  0x%016x != pin 0x%016x" % (fnv, DEPLOYED_FNV))
        ok = False
    if ok:
        print("ok   %s reproduces the deployed image" % args.src.name)
        print("     md5 %s  fnv 0x%016x  size %d" % (md5, fnv, len(data)))
    return 0 if ok else 1


def apply_f32_epilogue(emitted):
    sig_old = (
        "__kernel void gemm32(__global const int* Ap, __global const int* Bp,\n"
        "                     __global int* C, int N,\n"
        "                     __global int* cnt,\n"
        "                     int gmagic, int gshift, int rows_real) {"
    )
    sig_new = (
        "__kernel void gemm32(__global const int* restrict Ap, __global const int* restrict Bp,\n"
        "                     __global float* restrict C, int N,\n"
        "                     __global int* restrict cnt,\n"
        "                     int gmagic, int gshift, int rows_real,\n"
        "                     __global const float* restrict Ascale,\n"
        "                     __global const float* restrict Wscale,\n"
        "                     __global const float* restrict Bias) {"
    )
    if sig_old not in emitted:
        raise SystemExit("FAIL: gemm32 signature not found for --f32-epilogue")
    out = emitted.replace(sig_old, sig_new, 1)
    out = re.sub(
        r"  const unsigned nn = \(unsigned\)N;",
        lambda m: (
            m.group(0) + "\n"
            "  const float4 asv = *(__global const float4 *)(Ascale + row0);\n"
            "  const float4 ws0 = *(__global const float4 *)(Wscale + col0 + 0u);\n"
            "  const float4 ws1 = *(__global const float4 *)(Wscale + col0 + 4u);\n"
            "  const float4 bs0 = *(__global const float4 *)(Bias + col0 + 0u);\n"
            "  const float4 bs1 = *(__global const float4 *)(Bias + col0 + 4u);"
        ),
        out,
    )
    pat = re.compile(
        r"^(\s*)\*\(__global int4 \*\)\(C \+ \(row0 \+ (\d)u\) \* nn \+ col0 \+ (\d)u\) = "
        r"\(int4\)\((.*)\);$",
        re.M,
    )
    idx = 0
    r_comp = {"0": "x", "1": "y", "2": "z", "3": "w"}

    def repl_st(m):
        nonlocal idx
        ind, r, c, args_str = m.groups()
        tag = idx
        idx += 1
        rc = r_comp[r]
        wvec = "ws0" if c == "0" else "ws1"
        bvec = "bs0" if c == "0" else "bs1"
        return (
            f"{ind}const int4 qv{tag} = (int4)({args_str});\n"
            f"{ind}const float4 fv{tag} = (float4)((float)qv{tag}.x, (float)qv{tag}.y, (float)qv{tag}.z, (float)qv{tag}.w);\n"
            f"{ind}*(__global float4 *)(C + (row0 + {r}u) * nn + col0 + {c}u) = "
            f"fv{tag} * asv.{rc} * {wvec} + {bvec};"
        )

    out = pat.sub(repl_st, out)
    if idx != 32:
        raise SystemExit("FAIL: expected 32 stores for --f32-epilogue, got %d" % idx)
    return out


def tile_k_blocks(args):
    """Emit a K-specialised variant by tiling the maintained kernel's own block pattern.

    The unrolled body is a period-3 rotation: block kb loads k = kb+2 into slot (kb+2) % 3 and issues the
    four MMAs on slot kb % 3; the last two blocks are the pipeline drain (MMAs only).  Emitting N blocks
    is therefore: take the source's blocks 0..2 as templates, keep each one's phase, and rewrite the
    load offsets to (kb+2)*128; then append the source's own two drain blocks.

    Judgement: with --k-blocks 112 the emitted file must be byte-identical to the source, or the tiling
    rule is wrong and nothing else may be generated with it.
    """
    import re
    text = args.src.read_text()
    head, rest = text.split(BODY_START, 1)
    body, tail = rest.split(EPILOGUE_START, 1)
    epilogue = EPILOGUE_START + tail
    blocks = re.findall(r"\{[^{}]*\}", body, re.S)
    # The pipeline preloads (the first two k blocks' loads) sit between BODY_START and the first block and
    # have to be carried through unchanged; dropping them was the first thing the N=112 comparison caught.
    first = body.index("  {", body.index("int4 a0_2"))
    prelude = body[:first]
    if len(blocks) != 112:
        print("FAIL: expected 112 blocks in the source, found %d" % len(blocks))
        return 1
    templates = blocks[:3]
    n = args.k_blocks
    if n < 3:
        print("FAIL: need at least 3 k blocks")
        return 1
    out = [head, BODY_START, prelude]
    for kb in range(n - 2):
        tpl = templates[kb % 3]
        # every "+ <n>u" inside a template is that block's load offset; rewrite them all to (kb+2)*128
        off = (kb + 2) * 128
        out.append("  " + re.sub(r"\+\s*\d+u", "+ %du" % off, tpl))
        out.append("\n")
    for s in ((n - 2) % 3, (n - 1) % 3):
        out.append(
            "  {\n"
            f"  w0 = lggpu_mma_v4s(a0_{s}, b0_{s});\n"
            f"  w1 = lggpu_mma_v4s2(a0_{s}, b1_{s});\n"
            f"  w2 = lggpu_mma_v4s3(a1_{s}, b0_{s});\n"
            f"  w3 = lggpu_mma_v4s4(a1_{s}, b1_{s});\n"
            "  }\n"
        )
    out.append(epilogue)
    emitted = "".join(out)
    # The packed stride is the k-block count, not a constant: the host packs (m/32)*kb_stride*128 words, so an
    # image with a different nkb must address a matching stride or every k block after the first reads the wrong
    # place.  Rewriting it keeps the image self-consistent for any K.
    emitted = re.sub(r"const unsigned stride = \d+u \* 128u;",
                     "const unsigned stride = %du * 128u;" % n, emitted)
    if args.f32_epilogue:
        emitted = apply_f32_epilogue(emitted)
    pathlib.Path(args.out).write_text(emitted)
    print("wrote %s: %d k blocks (K = %d)" % (args.out, n, n * 16))
    return 0


def quadrants_1(args):
    """Emit the 32x32-block variant: one MMA window (w0) instead of four, block coords not doubled.

    The deployed kernel's block is 64x64 because one 32-lane group issues four MMAs covering four 32x32
    quadrants.  A 32x32 block keeps only w0, so a 72-row/72-column shape needs ceil(72/32)^2 = 9 blocks instead
    of ceil(72/64)^2 = 4 blocks that each do four quadrants: 9 MMA issues per k against 16.

    What is copied through unchanged: the prologue, the pipeline preloads, the k body's loads and the w0 store
    block.  What is dropped: the w1/w2/w3 MMAs and their three store blocks.  What is changed: r0 = rp and
    c0 = cp (no *2), because a block now covers one quadrant.

    Judgement: on 72x1024x72 and on 1024x1792x1024 the output must be element for element identical to the
    deployed kernel before any timing is believed.
    """
    text = args.src.read_text()
    out = text.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp;")
    out = out.replace("const unsigned c0 = cp * 2u;", "const unsigned c0 = cp;")
    if out == text:
        print("FAIL: could not find the block-coordinate doubling")
        return 1
    # Drop the three extra MMA windows from every k block.
    for w in ("w1", "w2", "w3"):
        out, n = re.subn(r"\n *%s = lggpu_mma_v4s\d\(a\d_\d, b\d_\d\);" % w, "", out)
        if n == 0:
            print("FAIL: no MMA assignment found for %s" % w)
            return 1
    # Keep only the first store block.  The marker `tr = r0 + 0u` appears TWICE in the source, because two of the
    # four quadrants start at row r0 (the (r0,c0) and (r0,c0+1) ones), so the first store block is the text between
    # the first and the second occurrence.
    marker = "  {\n  const unsigned tr = r0 + 0u;"
    parts = out.split(marker)
    if len(parts) != 3:
        print("FAIL: expected the marker twice, found %d occurrences" % (len(parts) - 1))
        return 1
    out = parts[0] + marker + parts[1].rstrip() + "\n}\n"
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* 32x32-block variant: one MMA window per block, block coords not doubled.\n"
                      " * Generated by gen_gemm32_variants.py --quadrants 1 from gemm32_1024_intrinsics.cl.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (32x32 blocks, one MMA window)" % args.out)
    return 0


def quadrants_2(args):
    """Emit the 32x64-block variant: two MMA windows (w0, w1), block covers 32 rows x 64 columns.

    Block geometry compared with the other two, for a 72x72 output:

        2x2 quadrants (64x64, deployed)   ceil(72/64)^2 = 4 blocks x 4 MMA = 16 issues
        1x2 quadrants (32x64, this one)   ceil(72/32)*ceil(72/64) = 3*2 = 6 blocks x 2 MMA = 12 issues
        1x1 quadrant  (32x32)             ceil(72/32)^2 = 9 blocks x 1 MMA  =  9 issues

    Fewer issues is not automatically faster: every block also pays a ticket claim, a load sequence and a dispatch,
    so the ranking at 72x1024x72 has to be measured.
    """
    text = args.src.read_text()
    out = text.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp;")
    if out == text:
        print("FAIL: could not find the row-coordinate doubling")
        return 1
    for w in ("w2", "w3"):
        out, n = re.subn(r"\n *%s = lggpu_mma_v4s\d\(a\d_\d, b\d_\d\);" % w, "", out)
        if n == 0:
            print("FAIL: no MMA assignment found for %s" % w)
            return 1
    # The two store blocks that start at row r0 are exactly w0 and w1; drop everything from the first store block
    # that starts at r0 + 1.
    cut = out.index("  {\n  const unsigned tr = r0 + 1u;")
    out = out[:cut].rstrip() + "\n}\n"
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* 32x64-block variant: two MMA windows per block (w0, w1), rows not doubled.\n"
                      " * Generated by gen_gemm32_variants.py --quadrants 2 from gemm32_1024_intrinsics.cl.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (32x64 blocks, two MMA windows)" % args.out)
    return 0


def quadrants_4x1(args):
    """Emit the 128x32-block variant: four MMA windows stacked in rows, block covers 128 rows x 32 columns.

    Still four accumulator windows, so the register cost is identical to the deployed 64x64 -- what changes is how the
    four quadrants are laid out.  For a 72x72 output that is the difference between four blocks of four quadrants (16
    MMA issues, 128x128 covered) and three blocks of four quadrants (12 issues, 128x96 covered).

    The transform keeps the body untouched (all four MMAs stay) and only rewrites geometry: r0 = rp * 4 and c0 = cp
    (a block spans four quadrant rows and one quadrant column), plus the four store headers so w0..w3 land on
    (r0+0,c0) (r0+1,c0) (r0+2,c0) (r0+3,c0) instead of the deployed (r0, c0) (r0, c0+1) (r0+1, c0) (r0+1, c0+1).
    """
    text = args.src.read_text()
    out = text.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp * 4u;")
    out = out.replace("const unsigned c0 = cp * 2u;", "const unsigned c0 = cp;")
    if out == text:
        print("FAIL: could not find the block-coordinate doubling")
        return 1
    headers = re.findall(r"  const unsigned tr = r0 \+ (\d+)u;\n  const unsigned tc = c0 \+ (\d+)u;", out)
    if len(headers) != 4:
        print("FAIL: expected 4 store headers, found %d" % len(headers))
        return 1
    wanted = [(0, 0), (1, 0), (2, 0), (3, 0)]
    pieces = re.split(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    # pieces[0] is the text before the first header, then header/text pairs
    rebuilt = [pieces[0]]
    for i, _ in enumerate(headers):
        body = pieces[2 * i + 2]
        tr, tc = wanted[i]
        rebuilt.append("  const unsigned tr = r0 + %du;\n  const unsigned tc = c0 + %du;" % (tr, tc))
        rebuilt.append(body)
    out = "".join(rebuilt)
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* 128x32-block variant: four MMA windows stacked in rows, columns not doubled.\n"
                      " * Generated by gen_gemm32_variants.py --quadrants 4 from gemm32_1024_intrinsics.cl.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (128x32 blocks, four windows in rows)" % args.out)
    return 0


def quadrants_rows4_cols1(args):
    """Emit a REAL 128x32 block: four row groups feeding the four accumulator windows against one column group.

    The kernel as deployed loads two row groups (ia, ia1 = ia + stride) and two column groups (ib, ib1) and wires
    w0=(a0,b0) w1=(a0,b1) w2=(a1,b0) w3=(a1,b1), i.e. a 64x64 tile.  A 128x32 block needs the four windows to see four
    DIFFERENT row groups against the SAME column group:

        w0 = x (a0_s, b0_s)     w1 = x2(a1_s, b0_s)
        w2 = x3(a2_s, b0_s)     w3 = x4(a3_s, b0_s)

    so the b1 operand group is repurposed as a2 (pointed at Ap + ia2) and a third row group a3 is added.  Register
    arithmetic: the deployed variant image is vgpr 219, dropping nothing but repointing b1->a2 is free, and a3 costs
    3 stages x int4 = 12 VGPR, giving 231 of 256 -- it fits without spilling.

    Stores go to (r0+0..3, c0) and the block multipliers become r0 = rp*4, c0 = cp, which is what a 128x32 grid needs.
    """
    text = args.src.read_text()
    # 1. b1_* becomes a2_* everywhere (declarations, loads and the MMA uses).
    out = text.replace("b1_", "a2_")
    # 2. Those loads must now read A, not B, at the third row group.
    out = out.replace("(Bp + ib1 + ", "(Ap + ia2 + ")
    if "(Bp + ib1 + " in out or "b1_" in out:
        print("FAIL: the b1 rename left traces behind")
        return 1
    # 3. The two new row-group bases, next to the existing ones.
    anchor = "  const unsigned ia1 = ia + stride;\n  const unsigned ib1 = ib + stride;"
    if anchor not in out:
        print("FAIL: could not find the ia1/ib1 definitions")
        return 1
    out = out.replace(anchor,
                      "  const unsigned ia1 = ia + stride;\n"
                      "  const unsigned ia2 = ia + 2u * stride;\n"
                      "  const unsigned ia3 = ia + 3u * stride;\n"
                      "  const unsigned ib1 = ib + stride;")
    # 4. Block geometry: one column group, four row groups.
    out = out.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp * 4u;")
    out = out.replace("const unsigned c0 = cp * 2u;", "const unsigned c0 = cp;")
    # 5. Declare the third row group's registers BEFORE the pipeline preloads that assign them.  Declaring them next to
    #    the a2_2 declarations is too late: the preload for stage 0 (which is a definition, not an assignment) comes
    #    earlier in the function and its a3 twin is an assignment, so the register has to exist by then.
    decl = "  int w3 = 0;"
    if decl not in out:
        print("FAIL: could not find 'int w3 = 0;' to anchor the a3 declarations")
        return 1
    out = out.replace(decl, decl + "\n  int4 a3_0;\n  int4 a3_1;\n  int4 a3_2;", 1)
    # 6. Every a2 load gets its a3 twin at the same offset, one row group further down.
    n = 0
    for off in sorted(set(re.findall(r"a2_(\d) = \*\(__global const int4 \*\)\(Ap \+ ia2 \+ (\d+u)\);", out))):
        pass
    def add_a3(m):
        nonlocal n
        n += 1
        return m.group(0) + "\n  a3_%s = *(__global const int4 *)(Ap + ia3 + %s);" % (m.group(1), m.group(2))
    out = re.sub(r"a2_(\d) = \*\(__global const int4 \*\)\(Ap \+ ia2 \+ (\d+u)\);", add_a3, out)
    if n < 3:
        print("FAIL: expected at least 3 a2 loads to twin, found %d" % n)
        return 1
    # 7. Rewire the four windows: four row groups, one column group.
    for s in "012":
        out = out.replace("w1 = lggpu_mma_v4s2(a0_%s, a2_%s);" % (s, s),
                          "w1 = lggpu_mma_v4s2(a1_%s, b0_%s);" % (s, s))
        out = out.replace("w2 = lggpu_mma_v4s3(a1_%s, b0_%s);" % (s, s),
                          "w2 = lggpu_mma_v4s3(a2_%s, b0_%s);" % (s, s))
        out = out.replace("w3 = lggpu_mma_v4s4(a1_%s, a2_%s);" % (s, s),
                          "w3 = lggpu_mma_v4s4(a3_%s, b0_%s);" % (s, s))
    if "a2_0);" in out and "lggpu_mma_v4s4(a1_0, a2_0)" in out:
        print("FAIL: the w3 rewiring did not apply")
        return 1
    # 8. Rewrite the four store headers to (r0+0,c0) (r0+1,c0) (r0+2,c0) (r0+3,c0).  Without this the epilogue still writes
    #    the source's (r0,c0) (r0,c0+1) (r0+1,c0) (r0+1,c0+1) layout while c0 now means one column group, which scatters the
    #    four quadrants over a 64x64 region and makes every cell wrong -- measured exactly that on the first attempt.
    headers = re.findall(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    if len(headers) != 4:
        print("FAIL: expected 4 store headers, found %d" % len(headers))
        return 1
    pieces = re.split(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    rebuilt = [pieces[0]]
    for i in range(4):
        rebuilt.append("  const unsigned tr = r0 + %du;\n  const unsigned tc = c0 + 0u;" % i)
        rebuilt.append(pieces[2 * i + 2])
    out = "".join(rebuilt)
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* 128x32-block variant, REAL: four row groups (a0..a3) against one column group (b0).\n"
                      " * Generated by gen_gemm32_variants.py --quadrants 8 from gemm32_1024_intrinsics.cl.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (128x32: four row groups, one column group, %d a3 loads)" % (args.out, n))
    return 0


def probe_all_windows_same_operand(args):
    """Structural probe: feed ALL FOUR accumulator windows the same (a0, b0) and store them at
    (r0+0,c0) (r0+1,c0) (r0+2,c0) (r0+3,c0).

    If the four 32-row bands then hold identical values, the windows differ only in which accumulator they write and the
    row each band lands on comes purely from the store coordinate.  If the bands differ, a window carries a built-in row
    offset -- which would mean the operand wiring for windows 2..4 has to compensate for it, and that is the likely reason
    windows 1 and 2 are the two that come out wrong in the real 128x32 image.
    """
    text = args.src.read_text()
    out = text.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp * 4u;")
    out = out.replace("const unsigned c0 = cp * 2u;", "const unsigned c0 = cp;")
    for s in "012":
        out = out.replace("w1 = lggpu_mma_v4s2(a0_%s, b1_%s);" % (s, s), "w1 = lggpu_mma_v4s2(a0_%s, b0_%s);" % (s, s))
        out = out.replace("w2 = lggpu_mma_v4s3(a1_%s, b0_%s);" % (s, s), "w2 = lggpu_mma_v4s3(a0_%s, b0_%s);" % (s, s))
        out = out.replace("w3 = lggpu_mma_v4s4(a1_%s, b1_%s);" % (s, s), "w3 = lggpu_mma_v4s4(a0_%s, b0_%s);" % (s, s))
    headers = re.findall(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    if len(headers) != 4:
        print("FAIL: expected 4 store headers, found %d" % len(headers))
        return 1
    pieces = re.split(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    rebuilt = [pieces[0]]
    for i in range(4):
        rebuilt.append("  const unsigned tr = r0 + %du;\n  const unsigned tc = c0 + 0u;" % i)
        rebuilt.append(pieces[2 * i + 2])
    out = "".join(rebuilt)
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* PROBE: all four windows fed (a0,b0).\\n * Generated by gen_gemm32_variants.py --quadrants 9.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (probe: four windows, same operand pair)" % args.out)
    return 0


def quadrants_rows3_cols1(args):
    """96x32 block: three row groups against one column group, i.e. the 128x32 idea minus the a3 operand group.

    This exists to separate two explanations for the 128x32 image being wrong in exactly the first two row bands: the
    operand wiring (which the probe exonerated) and the register pressure of a fifth operand group across three pipeline
    stages.  If three groups come out exact, the wiring is fine and the fourth group is what breaks it.
    """
    text = args.src.read_text()
    out = text.replace("b1_", "a2_")
    out = out.replace("(Bp + ib1 + ", "(Ap + ia2 + ")
    if "(Bp + ib1 + " in out or "b1_" in out:
        print("FAIL: the b1 rename left traces behind")
        return 1
    anchor = "  const unsigned ia1 = ia + stride;\n  const unsigned ib1 = ib + stride;"
    if anchor not in out:
        print("FAIL: could not find the ia1/ib1 definitions")
        return 1
    out = out.replace(anchor,
                      "  const unsigned ia1 = ia + stride;\n"
                      "  const unsigned ia2 = ia + 2u * stride;\n"
                      "  const unsigned ib1 = ib + stride;")
    out = out.replace("const unsigned r0 = rp * 2u;", "const unsigned r0 = rp * 3u;")
    out = out.replace("const unsigned c0 = cp * 2u;", "const unsigned c0 = cp;")
    for s in "012":
        out = out.replace("w1 = lggpu_mma_v4s2(a0_%s, a2_%s);" % (s, s),
                          "w1 = lggpu_mma_v4s2(a1_%s, b0_%s);" % (s, s))
        out = out.replace("w2 = lggpu_mma_v4s3(a1_%s, b0_%s);" % (s, s),
                          "w2 = lggpu_mma_v4s3(a2_%s, b0_%s);" % (s, s))
        # the fourth window and its store block go away entirely
        out = re.sub(r"\n *w3 = lggpu_mma_v4s4\(a\d_\d, \w+_\d\);", "", out)
    # Keep the first three store blocks and drop the fourth, then renumber all three to (r0+i, c0).
    pieces = re.split(r"(  const unsigned tr = r0 \+ \d+u;\n  const unsigned tc = c0 \+ \d+u;)", out)
    headers = [p for p in pieces if p.startswith("  const unsigned tr =")]
    if len(headers) != 4:
        print("FAIL: expected 4 store headers in the source, found %d" % len(headers))
        return 1
    rebuilt = [pieces[0]]
    for i in range(3):
        rebuilt.append("  const unsigned tr = r0 + %du;\n  const unsigned tc = c0 + 0u;" % i)
        rebuilt.append(pieces[2 * i + 2])
    out = "".join(rebuilt).rstrip() + "\n}\n"
    out = out.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                      "/* 96x32-block variant: three row groups (a0..a2) against one column group (b0).\n"
                      " * Generated by gen_gemm32_variants.py --quadrants 3 from gemm32_1024_intrinsics.cl.", 1)
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (96x32: three row groups, one column group)" % args.out)
    return 0


def k_param(args):
    text = args.src.read_text()
    if BODY_START not in text:
        print("FAIL: marker %r not found -- the source changed shape" % BODY_START)
        return 1
    if EPILOGUE_START not in text:
        print("FAIL: marker %r not found -- the source changed shape" % EPILOGUE_START)
        return 1

    head, rest = text.split(BODY_START, 1)
    _body, tail = rest.split(EPILOGUE_START, 1)
    epilogue = EPILOGUE_START + tail

    # Signature: one more argument, KN, last.  Everything before it stays as it is.
    if "int gmagic, int gshift, int rows_real) {" not in head:
        print("FAIL: the eight-argument signature was not found")
        return 1
    head = head.replace("int gmagic, int gshift, int rows_real) {",
                        "int gmagic, int gshift, int rows_real, int KN) {", 1)
    head = head.replace("/* Generated by gen_gemm.py: 112 k blocks of 16, fully unrolled.",
                        "/* k-parameterised variant: same tile, same epilogue, K from the ninth argument.\n"
                        " * Generated by gen_gemm32_variants.py --k-param from gemm32_1024_intrinsics.cl;\n"
                        " * the prologue and the store epilogue are that file's text unchanged.", 1)

    body = """  int w3 = 0;
  /* Runtime k loop.  v1: no software pipelining -- that is register renaming across unrolled text
   * in the champion and cannot be carried into a loop verbatim.  K now comes from the argument, so
   * one image covers any depth instead of 112*16 = 1792. */
  for (int kb = 0; kb < KN; ++kb) {
    const unsigned ko = (unsigned)kb * 128u;
    const int4 a0 = *(__global const int4 *)(Ap + ia + ko);
    const int4 a1 = *(__global const int4 *)(Ap + ia1 + ko);
    const int4 b0 = *(__global const int4 *)(Bp + ib + ko);
    const int4 b1 = *(__global const int4 *)(Bp + ib1 + ko);
    w0 = lggpu_mma_v4s(a0, b0);
    w1 = lggpu_mma_v4s2(a0, b1);
    w2 = lggpu_mma_v4s3(a1, b0);
    w3 = lggpu_mma_v4s4(a1, b1);
  }
"""
    out = head + body + epilogue
    pathlib.Path(args.out).write_text(out)
    print("wrote %s (%d lines)" % (args.out, out.count("\n") + 1))
    print("       signature has KN, body is a runtime loop, prologue and epilogue unchanged")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, default=DEFAULT_SRC)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--k-param", action="store_true")
    ap.add_argument("--k-blocks", type=int, help="emit a K-specialised variant with this many 16-wide k blocks")
    ap.add_argument("--f32-epilogue", action="store_true",
                    help="emit 11-arg float4 dequant+bias epilogue (C fp32, Ascale, Wscale, Bias)")
    ap.add_argument("--quadrants", type=int, choices=[1, 2, 3, 4, 8, 9],
                    help="1 = 32x32, 2 = 32x64, 4 = 128x32 (window move only, INVALID), 8 = 128x32 real (four row groups)")
    ap.add_argument("--out", type=pathlib.Path)
    ap.add_argument("--compile", type=pathlib.Path, default=REPO / "work/tmp/g32var")
    args = ap.parse_args()
    if args.verify:
        return verify(args)
    if args.quadrants == 3:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return quadrants_rows3_cols1(args)
    if args.quadrants == 9:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return probe_all_windows_same_operand(args)
    if args.quadrants == 8:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return quadrants_rows4_cols1(args)
    if args.quadrants == 4:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return quadrants_4x1(args)
    if args.quadrants == 2:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return quadrants_2(args)
    if args.quadrants == 1:
        if args.out is None:
            print("--quadrants needs --out")
            return 2
        return quadrants_1(args)
    if args.k_blocks is not None:
        if args.out is None:
            print("--k-blocks needs --out")
            return 2
        return tile_k_blocks(args)
    if args.k_param:
        if args.out is None:
            print("--k-param needs --out")
            return 2
        return k_param(args)
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
