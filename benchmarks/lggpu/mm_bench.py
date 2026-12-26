"""aten::mm on LG200: device vs the fallback vs the bare CPU multiply.

Three arms, same shapes, same process:
  * device   -- torch.mm on lggpu tensors, now registered (fp32 tile family).
  * fallback -- what an UNREGISTERED op costs: copy both operands to the host, run
                the CPU kernel, copy the result back.  This, not the bare CPU
                column, is what a user paid before the registration existed.
  * cpu      -- the CPU kernel on host tensors, for reference.

The gate is device_preferred_fp32_gemm (m and n multiples of 64, k <= 2048, and
enough FLOPs to cover a dispatch), so the table also shows the shapes that stay
on the host and the reason.

    carrier   = LG200
    submit    = one KCD dispatch (fgemm32_k<kmax>.lgb) or cpu_fallback
    kernel    = fgemm32_k{512,1024,1792,2048}.lgb

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 mm_bench.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

# (m, n, k) -- m*k*n is the multiply size; the gate needs m%64==0, n%64==0,
# k<=2048 and ~2.2 MFLOP of work.
SHAPES = ((256, 256, 1024), (512, 512, 512), (1024, 1024, 1024),
          (1024, 1024, 1792), (128, 128, 128), (64, 64, 64), (96, 96, 96))


def timed(fn, iters=3, warmup=1):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    torch.manual_seed(0)
    print("carrier=LG200  submit=KCD/1 dispatch (fgemm32_k<kmax>.lgb) / cpu_fallback  "
          "kernel=fgemm32_k{512,1024,1792,2048}.lgb")
    print(f"{'m x n x k':>22} {'GFLOP':>7} {'dev_ms':>9} {'fb_ms':>9} {'cpu_ms':>9} "
          f"{'cpu/dev':>8} {'fb/dev':>7}  check")
    for m, n, k in SHAPES:
        a = torch.randn(m, k)
        b = torch.randn(k, n)
        ad, bd = a.to("lggpu"), b.to("lggpu")
        out = torch.mm(ad, bd).cpu()
        ref = torch.mm(a, b)
        scale = float(ref.abs().max())
        err = float((out - ref).abs().max())
        gflop = 2.0 * m * n * k / 1e9
        dev = timed(lambda: torch.mm(ad, bd))
        fb = timed(lambda: torch.mm(a, b).to("lggpu"))
        cpu = timed(lambda: torch.mm(a, b))
        on_dev = "exact" if err == 0.0 else f"rel={err / scale:.1e}"
        note = "" if (m % 64 == 0 and n % 64 == 0 and gflop * 1e9 > 2.2e6) else "  (gate: host)"
        print(f"{m:5d}x{n:<5d}x{k:<5d} {gflop:7.2f} {dev:9.3f} {fb:9.3f} {cpu:9.3f} "
              f"{cpu / dev:8.2f} {fb / dev:7.2f}  {on_dev}{note}")

    # The case that matters most: nn.Linear.  at::linear calls
    # addmm(bias, input, weight.t()), so its B operand is a TRANSPOSED view -- a
    # contiguous-only gate leaves it on the host, which is why this arm is in the
    # probe and not left to the mm rows above.
    print()
    print(f"{'case':>22} {'dev_ms':>9} {'cpu_ms':>9} {'ratio':>6}  check")
    for feat in (1024, 512):
        cpu_lin = torch.nn.Linear(feat, feat)
        dev_lin = torch.nn.Linear(feat, feat)
        dev_lin.load_state_dict(cpu_lin.state_dict())
        dev_lin = dev_lin.to("lggpu")
        x = torch.randn(feat, feat)
        xd = x.to("lggpu")   # the SAME input: two randn() calls would compare
                             # different problems (this probe did that once and
                             # reported rel=1.6e+00 for a correct Linear)
        with torch.no_grad():
            ref = cpu_lin(x)
            got = dev_lin(xd).cpu()
            err = float((got - ref).abs().max()) / float(ref.abs().max())
            dev = timed(lambda: dev_lin(xd))
            cpu = timed(lambda: cpu_lin(x))
        print(f"{'nn.Linear ' + str(feat) + '^3':>22} {dev:9.3f} {cpu:9.3f} {cpu / dev:6.2f}  "
              f"rel={err:.1e}")


if __name__ == "__main__":
    main()
