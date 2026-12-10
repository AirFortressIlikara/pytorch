"""Decode GEMV (m = 1) on LG200: device vs CPU at the shapes G6 names.

Every number is reported in the three-part form this workspace requires:
carrier = LG200 / submit path = one KCD dispatch per op the device op runs /
kernel = the .lgb image named in the header.

Correctness is reported against TWO references, because at k >= 1536 an fp32
reference is itself order dependent: `ref32` is what the CPU kernel returns and
`ref64` is the same dot product in float64.  What matters is whether the device
is further from the exact answer than the CPU arm is -- if both sit the same
distance away, the difference is mutual fp32 rounding and not a device bug.

Run on the board:
    LGGPU_TORCH_GEMV=1 LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
        python3 gemv_bench.py
    LGGPU_TORCH_GEMV=1 LGGPU_TORCH_GEMV_KERNEL=v6 ...   # the row-cooperative A/B
    LGGPU_TORCH_GEMV=1 LGGPU_TORCH_GEMV_COLS=128 \
        LGGPU_TORCH_GEMV_IMAGE=~/pkg/kernels/gemv_i8_f32_v8_k1024.lgb ...  # v8
"""

import os
import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

# (m, k, n): m is the decode batch, k the contraction, n the output columns.
SHAPES = [
    (1, 1024, 1024),
    (1, 1024, 4096),
    (1, 1536, 8960),
    (1, 8960, 8960),
    (1, 8960, 8192),
]


def timed(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    torch.manual_seed(0)
    # `gemv_bench.py one 1024 128` runs one arbitrary shape: needed to bisect a
    # kernel at a single strip / single wave, which the fixed list cannot express.
    if len(sys.argv) > 3 and sys.argv[1] == "one":
        shapes = [(1, int(sys.argv[2]), int(sys.argv[3]))]
    else:
        lo = int(sys.argv[1]) if len(sys.argv) > 1 else 0
        hi = int(sys.argv[2]) if len(sys.argv) > 2 else len(SHAPES)
        shapes = SHAPES[lo:hi]
    kernels = os.environ.get("LGGPU_KERNEL_DIR", os.path.expanduser("~/pkg/kernels"))
    print("carrier=LG200  submit=KCD (one dispatch per device op)  "
          f"GEMV={os.environ.get('LGGPU_TORCH_GEMV', 'criterion (default)')}  "
          f"kernel={os.environ.get('LGGPU_TORCH_GEMV_KERNEL', 'v9/v7 by shape')}  "
          f"cols={os.environ.get('LGGPU_TORCH_GEMV_COLS', 'by shape')}  "
          f"waves_floor={os.environ.get('LGGPU_TORCH_GEMV_WAVES', '12')}")
    for m, k, n in shapes:
        # Which image launchers Gemv7 picks is decided in C++ by shape (v9 for
        # n % 128 == 0 with >= 16 strips, else v7); an explicit override or the
        # v6 legacy knob is visible here, the default is reported as "by shape".
        if os.environ.get("LGGPU_TORCH_GEMV_IMAGE"):
            img = os.path.basename(os.environ["LGGPU_TORCH_GEMV_IMAGE"])
        elif os.environ.get("LGGPU_TORCH_GEMV_KERNEL") == "v6":
            img = f"gemv_i8_f32_v6_k{k}.lgb"
        else:
            img = "by shape (v9/v7)"
        x = torch.randn(m, k)
        w = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        s = torch.rand(n)
        xd, wd, sd = x.to("lggpu"), w.to("lggpu"), s.to("lggpu")

        ref = torch._weight_int8pack_mm(x, w, s)
        # float64 reference: the answer both fp32 arms approximate
        ref64 = (x.double() @ w.double().t()) * s.double()
        got = torch._weight_int8pack_mm(xd, wd, sd).cpu()
        maxabs = float((got - ref).abs().max())
        scale = float(ref.abs().max())
        d_dev = float((got.double() - ref64).abs().max())
        d_cpu = float((ref.double() - ref64).abs().max())
        close = bool(torch.allclose(got, ref, rtol=1e-4, atol=1e-3))
        # second call with a different activation: the packed-weight cache must
        # not change the answer.  Compared against the FIRST call's own deviation
        # from the CPU, so this measures the cache and not the fp32 order (which
        # at k = 8960 exceeds an absolute atol on cancellation-heavy outputs).
        x2 = torch.randn(m, k)
        ref2 = torch._weight_int8pack_mm(x2, w, s)
        got2 = torch._weight_int8pack_mm(x2.to("lggpu"), wd, sd).cpu()
        dev2 = float((got2 - ref2).abs().max())
        stable = dev2 <= max(2.0 * maxabs, 1e-6)

        dev = timed(lambda: torch._weight_int8pack_mm(xd, wd, sd).cpu(), 5)
        cpu = timed(lambda: torch._weight_int8pack_mm(x, w, s), 20)
        gbs = (n * k) / 1e9 / (dev * 1e-3)
        print(f"1x{k}x{n:<6} dev={dev:8.3f} ms  cpu={cpu:8.3f} ms  ratio={cpu / dev:6.2f}x  "
              f"dev_stream={gbs:5.2f} GB/s  maxabs={maxabs:.3e} "
              f"rel={maxabs / scale if scale else 0:.2e} "
              f"d_dev={d_dev:.3e} d_cpu={d_cpu:.3e} allclose={close} reuse_ok={stable}  "
              f"image={img}")


if __name__ == "__main__":
    main()
