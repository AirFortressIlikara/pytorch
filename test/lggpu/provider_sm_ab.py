"""Do the provider GEMM images depend on the launcher zeroing the 128 KiB scratch?

The launcher zeroes that window before every dispatch unless the spec says the
kernel declares no local memory (G6 round 7: ~190 us per dispatch, a CPU write
into private VRAM at ~0.7 GB/s).  Our own kernels are flagged; the provider's
gemm32/fgemm32 tiers are not.

The question is empirical: the vendor kernels stage operands through the window,
but a kernel that WRITES before it reads does not care what was there.  The
launcher reads ORT_LGGPU_KCD_ZERO_SM through getenv on every dispatch, so this
script flips it INSIDE one process and compares the two outputs with
torch.equal on the same inputs -- same tensors, same images, only the memset
differs.  That is a stronger test than two processes, and it also covers shapes
whose CPU reference would take a second to compute.

    python3 provider_sm_ab.py
"""

import os
import sys

import torch
import torch.lggpu as lggpu  # noqa: F401

# (label, kind, m, k, n): kind picks the op whose launch path runs that image.
CASES = [
    ("int8 256x1024x256", "int8", 256, 1024, 256),    # gemm32_1024.lgb
    ("int8 512x512x512", "int8", 512, 512, 512),
    ("int8 1024x1024x1024", "int8", 1024, 1024, 1024),
    ("int8 1024x1792x1024", "int8", 1024, 1792, 1024),
    ("f32  256x1024x256", "f32", 256, 1024, 256),     # fgemm32_k1024.lgb
]


def run(kind, m, k, n, want_cpu_ref):
    torch.manual_seed(7)
    if kind == "int8":
        a = torch.randint(-128, 127, (m, k), dtype=torch.int8)
        b = torch.randint(-128, 127, (k, n), dtype=torch.int8)
        am, bm = a.to("lggpu"), b.to("lggpu")
        fn = lambda: torch._int_mm(am, bm)                      # noqa: E731
        ref = torch._int_mm(a, b) if want_cpu_ref else None
    else:
        a = torch.randn(m, k)
        b = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        s = torch.rand(n)
        am, bm, sm = a.to("lggpu"), b.to("lggpu"), s.to("lggpu")
        fn = lambda: torch._weight_int8pack_mm(am, bm, sm)      # noqa: E731
        ref = torch._weight_int8pack_mm(a, b, s) if want_cpu_ref else None
    return fn, ref


def main() -> None:
    bad = 0
    for label, kind, m, k, n in CASES:
        fn, ref = run(kind, m, k, n, True)
        os.environ.pop("ORT_LGGPU_KCD_ZERO_SM", None)
        on = fn().cpu()                       # zeroing ON (default behaviour)
        os.environ["ORT_LGGPU_KCD_ZERO_SM"] = "0"
        off = fn().cpu()                      # zeroing OFF
        os.environ.pop("ORT_LGGPU_KCD_ZERO_SM", None)
        same = bool(torch.equal(on, off))
        dref = float((on - ref).abs().max()) if ref is not None else float("nan")
        bad += 0 if same else 1
        print(f"  {label:22s} on==off: {same}   on_vs_cpu: {dref:.3e}")
    print(f"  VERDICT: {'images are INDEPENDENT of the scratch zeroing' if bad == 0 else f'{bad} shape(s) DEPEND on it'}")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
