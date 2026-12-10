"""How does the fp32 elementwise dispatch time depend on the WAVE COUNT?

The GEMV scan (gemv_wave_scan.py) measured a scheduling boundary: the carrier
runs at most 32 waves at once, so a dispatch costs ceil(waves/32) sequential
chunks and the leftover chunk costs a full lone-wave time (work/gate0/G7-perf.md
section 10).  This asks whether the same boundary governs the elementwise
family, which is worth knowing before changing it: add_f32_tk.cl claims ONE
32*CHUNK slice per wave, so its wave count is fixed at ceil(n / (32*CHUNK)) and
cannot be lowered without giving the kernel a claim loop.

Sweeping n therefore sweeps the wave count one wave at a time, with one image and
no host change.  A step of about one lone-wave time (2 KB of reads + 2 KB of
writes per wave here) wherever ceil(n/512) crosses a multiple of 32 would say
the boundary is the same, and would put a number on what a claim loop could buy.

    carrier   = LG200
    submit    = one KCD dispatch per op (lggpu_kcd_launch_run spins on the
                completion word, so the timed region covers the kernel)
    kernel    = $LGGPU_KERNEL_DIR/add_f32_tk.lgb (CHUNK = 16)

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
        python3 ew_wave_scan.py <n0> <n1> <step> [iters] [reps]
"""

import os
import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

CHUNK = 16  # must match CHUNK in kernels/add_f32_tk.cl


def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    if len(sys.argv) < 4:
        print(__doc__)
        raise SystemExit(2)
    n0, n1, step = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    reps = int(sys.argv[5]) if len(sys.argv) > 5 else 3

    print(f"carrier=LG200 submit=KCD/1 dispatch  kernel=add_f32_tk.lgb (CHUNK={CHUNK})  "
          f"iters={iters} reps={reps}")
    print(f"{'n':>7} {'waves':>5} {'KB':>8} {'dev_ms':>9} {'copy_ms':>8} {'net_ms':>8} "
          f"{'GB/s':>6} {'per_wave_us':>12}")

    worst = 0.0
    for n in range(n0, n1 + 1, step):
        a = torch.ones(n, device="lggpu")
        b = torch.full((n,), 2.0, device="lggpu")
        # One correctness check per row: the clamp path must still be exact.
        got = (a + b).cpu()
        ok = bool(torch.equal(got, torch.full((n,), 3.0)))
        worst = max(worst, float((got - 3.0).abs().max()))
        devs = [timed(lambda: a + b, iters, 2) for _ in range(reps)]
        # Baseline: the same output volume copied device->host, no dispatch.
        copies = [timed(lambda: a.cpu(), iters, 2) for _ in range(reps)]
        dev, copy = min(devs), min(copies)
        net = dev - copy
        kb = n * 4 * 3 / 1e3
        waves = (n + 32 * CHUNK - 1) // (32 * CHUNK)
        print(f"{n:7d} {waves:5d} {kb:8.1f} {dev:9.4f} {copy:8.4f} {net:8.4f} "
              f"{n * 4 * 3 / 1e9 / (net * 1e-3):6.2f} {net * 1e3 / waves:12.2f}"
              + ("" if ok else "  WRONG")
              + ("" if max(devs) - min(devs) < 0.05 * dev else
                 f"  spread={100 * (max(devs) - min(devs)) / dev:.0f}%"))
    print(f"max |out - 3| over the sweep = {worst:.3e}")


if __name__ == "__main__":
    main()
