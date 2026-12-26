"""Does a provider GEMM image depend on the launcher zeroing the 128 KiB scratch?

The launcher zeroes that window before every dispatch unless the spec says the
kernel declares no local memory (G6 round 7).  Our own kernels are flagged; the
provider's gemm32/fgemm32 tiers are not, and pay ~190 us per dispatch for it.

The question is empirical, not documentary: the vendor kernels stage operands
through the window, but a kernel that WRITES before it reads does not care what
was there.  So run the same shape TWICE with a different shape in between -- if
the image reads stale scratch, the second run of the first shape sees the other
shape's leftovers and its output changes.  Compare with torch.equal (this torch
has no NumPy, so no numpy/md5 shortcut).

    ORT_LGGPU_KCD_ZERO_SM=0 python3 provider_sm_test.py     # zeroing off
    python3 provider_sm_test.py                            # zeroing on (default)
"""

import os
import sys

import torch
import torch.lggpu as lggpu  # noqa: F401

A_INT = (256, 1024, 256)     # m, k, n  -> int8 tile GEMM, gemm32_1024.lgb
B_INT = (512, 512, 512)      # a shape with a different block count
A_F32 = (256, 1024, 256)     # -> fp32 tile GEMM, fgemm32_k1024.lgb


def main() -> None:
    mode = "off" if os.environ.get("ORT_LGGPU_KCD_ZERO_SM") == "0" else "on"
    torch.manual_seed(1234)
    m, k, n = A_INT
    ai = torch.randint(-128, 127, (m, k), dtype=torch.int8)
    bi = torch.randint(-128, 127, (k, n), dtype=torch.int8)
    aim, bim = ai.to("lggpu"), bi.to("lggpu")
    ref_int = torch._int_mm(ai, bi)

    bm, bk, bn = B_INT
    ci = torch.randint(-128, 127, (bm, bk), dtype=torch.int8)
    di = torch.randint(-128, 127, (bk, bn), dtype=torch.int8)
    cim, dim = ci.to("lggpu"), di.to("lggpu")

    x = torch.randn(A_F32[0], A_F32[1])          # m x k
    w = torch.randint(-128, 127, (A_F32[2], A_F32[1]), dtype=torch.int8)  # n x k
    s = torch.rand(A_F32[2])
    xm, wm, sm = x.to("lggpu"), w.to("lggpu"), s.to("lggpu")
    ref_f32 = torch._weight_int8pack_mm(x, w, s)
    ref_b = torch._int_mm(ci, di)

    print(f"SM zeroing = {mode}")
    res = {}
    steps = [
        ("int8 A run1", lambda: torch._int_mm(aim, bim), ref_int),
        ("int8 B     ", lambda: torch._int_mm(cim, dim), ref_b),
        ("int8 A run2", lambda: torch._int_mm(aim, bim), ref_int),
        ("f32  A run1", lambda: torch._weight_int8pack_mm(xm, wm, sm), ref_f32),
        ("int8 B again", lambda: torch._int_mm(cim, dim), ref_b),
        ("f32  A run2", lambda: torch._weight_int8pack_mm(xm, wm, sm), ref_f32),
    ]
    for label, fn, ref in steps:
        got = fn().cpu()
        d = float((got - ref).abs().max())
        res[label] = got
        print(f"  {label}: maxabs_vs_cpu={d:.3e}")

    # Same input, same image, different scratch history -> must be identical.
    same_int = bool(torch.equal(res["int8 A run1"], res["int8 A run2"]))
    same_f32 = bool(torch.equal(res["f32  A run1"], res["f32  A run2"]))
    same_b = bool(torch.equal(res["int8 B     "], res["int8 B again"]))
    print(f"  repeated-run identical: int8A={same_int} fp32A={same_f32} int8B={same_b}")
    # And write the bytes of the two A runs somewhere the caller can diff across modes.
    with open(f"/tmp/sm_{mode}_int8a.bin", "wb") as f:
        f.write(res["int8 A run2"].contiguous().view(torch.uint8).tolist().__repr__().encode())
    if not (same_int and same_f32 and same_b):
        print("  VERDICT: STALE-SM DEPENDENT")
        sys.exit(1)
    print("  VERDICT: repeatable with this zeroing mode")


if __name__ == "__main__":
    main()
