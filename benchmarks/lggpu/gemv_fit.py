"""Cost model of the device GEMV: dispatch floor and marginal stream rate.

The op costs `floor + bytes / rate`.  Both terms are measured by sweeping n at a
fixed k (bytes = n*k) and fitting a line; the floor is what an interpreter-only
shape (n = 32, one 32-column strip) already costs, and it is the same KCD round
trip every device op pays (G3: 0.24 ms after the BO cache landed).

    LGGPU_TORCH_GEMV=1 LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
        python3 gemv_fit.py [k] [kernel]

kernel is v7 (default) or v6; the fit is printed for both the raw timings and
the least-squares line, because a two-point slope hid a superlinear term once.
"""

import os
import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401


def timed(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    torch.manual_seed(0)
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 1024
    ns = [32, 64, 128, 256, 512, 1024, 2048, 4096]
    print(f"carrier=LG200 submit=KCD(one dispatch/op) k={k} "
          f"kernel={os.environ.get('LGGPU_TORCH_GEMV_KERNEL', 'v7')} "
          f"waves_floor={os.environ.get('LGGPU_TORCH_GEMV_WAVES', '12')}")
    pts = []
    for n in ns:
        x = torch.randn(1, k)
        w = torch.randint(-128, 127, (n, k), dtype=torch.int8)
        s = torch.rand(n)
        ref = torch._weight_int8pack_mm(x, w, s)
        xd, wd, sd = x.to("lggpu"), w.to("lggpu"), s.to("lggpu")
        got = torch._weight_int8pack_mm(xd, wd, sd).cpu()
        ok = bool(torch.allclose(got, ref, rtol=1e-4, atol=1e-3))
        dev = timed(lambda: torch._weight_int8pack_mm(xd, wd, sd).cpu(), 5)
        mb = n * k / 1e6
        pts.append((mb, dev))
        print(f"  n={n:5d}  bytes={mb:7.2f} MB  dev={dev:8.3f} ms  "
              f"rate={mb / dev:5.2f} GB/s  allclose={ok}")
    # least squares over the two largest points, then the same including n=32
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    slope = (y2 - y1) / (x2 - x1)
    print(f"fit (last two):   floor={y1 - slope * x1:7.3f} ms  marginal={1.0 / slope:5.2f} GB/s")
    n_ = len(pts)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    sxx = sum(p[0] * p[0] for p in pts)
    sxy = sum(p[0] * p[1] for p in pts)
    den = n_ * sxx - sx * sx
    b = (n_ * sxy - sx * sy) / den
    a = (sy - b * sx) / n_
    print(f"fit (all {n_} pts):  floor={a:7.3f} ms  marginal={1.0 / b:5.2f} GB/s")


if __name__ == "__main__":
    main()
