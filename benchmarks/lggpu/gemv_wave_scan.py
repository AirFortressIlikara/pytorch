"""How does the decode GEMV dispatch time depend on the NUMBER OF WAVES?

Why this exists: at a fixed k, n = 8192 streams at 8.4-10.2 GB/s while n = 8960
and n = 9216 sit at 6.9-8.0, and padding the plane stride moved nothing
(G7-perf.md section 8).  The remaining suspect is wave scheduling, because
gemv_i8_f32_v9.cl gives one wave (32 lanes) exactly one 128-column strip, so
`n / 128` IS the wave count: `items = waves * 32`, `wg = 32`, `groups = 1`
(LaunchGemv7).  Sweeping n therefore walks the wave count one wave at a time
with no host change and one image.

Each wave reads the same amount (k * 128 bytes of weights), so if the curve is a
staircase the step width is the number of waves that run concurrently, and if it
is a straight line the time is set by bytes rather than by scheduling.

There is no reference here -- correctness is gemv_bench.py's job.  What is timed
is `dev` = one full op (pack cached, dispatch, completion wait, copy back the n
floats) and `copy` = the same volume copied without a dispatch, so the table can
show the net kernel time and not the host-side write into VRAM.

    carrier   = LG200
    submit    = one KCD dispatch per op (lggpu_kcd_launch_run spins on the
                completion word, so the timed region covers the kernel)
    kernel    = $LGGPU_KERNEL_DIR/gemv_i8_f32_v9_k<k>.lgb

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg LGGPU_TORCH_GEMV=1 \
        python3 gemv_wave_scan.py <k> <n0> <n1> <step> [iters] [reps]

`LGGPU_TORCH_GEMV=1` is forced deliberately: the criterion is not what is under
test, and at small n it would send the op to the host.
"""

import os
import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)


def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    if len(sys.argv) < 5:
        print(__doc__)
        raise SystemExit(2)
    k = int(sys.argv[1])
    n0, n1, step = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    iters = int(sys.argv[5]) if len(sys.argv) > 5 else 5
    reps = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    if n0 < 2048 and not os.environ.get("LGGPU_TORCH_GEMV_IMAGE"):
        # Below 2048 columns the launcher picks v7 (32-column strips, 12-wave
        # floor), which is a different kernel: not what this scan measures.  With
        # an explicit image the launcher dispatches that image whatever the shape,
        # which is how the 6-16 wave region (the "one segment costs a whole
        # lone-wave time" floor) gets measured.
        print(f"n0={n0} < 2048 would dispatch v7, not v9 -- refusing "
              f"(set LGGPU_TORCH_GEMV_IMAGE to force the image)", file=sys.stderr)
        raise SystemExit(2)

    torch.manual_seed(0)
    # One weight tensor at the largest n, sliced per shape: the device copy of
    # k*n bytes happens once, and only the C++ pack depends on n.
    x = torch.randn(1, k)
    s = torch.rand(n1)
    w = torch.randint(-128, 127, (n1, k), dtype=torch.int8)
    xd, sd, wd = x.to("lggpu"), s.to("lggpu"), w.to("lggpu")

    print(f"carrier=LG200 submit=KCD/1 dispatch  kernel=gemv_i8_f32_v9_k{k}.lgb  "
          f"GEMV={os.environ.get('LGGPU_TORCH_GEMV', 'criterion')}  "
          f"iters={iters} reps={reps}")
    print(f"{'n':>6} {'strip':>5} {'MB':>7} {'dev_ms':>9} {'copy_ms':>8} {'net_ms':>8} "
          f"{'GB/s':>6} {'per_strip_us':>12}")

    for n in range(n0, n1 + 1, step):
        wdn, sdn = wd[:n], sd[:n]
        devs = [timed(lambda: torch._weight_int8pack_mm(xd, wdn, sdn), iters, 1)
                for _ in range(reps)]
        copies = [timed(lambda: sdn.cpu(), iters, 1) for _ in range(reps)]
        dev = min(devs)
        copy = min(copies)
        net = dev - copy
        mb = n * k / 1e6
        strips = n // 128
        print(f"{n:6d} {strips:5d} {mb:7.2f} {dev:9.3f} {copy:8.3f} {net:8.3f} "
              f"{mb / net:6.2f} {net * 1e3 / strips:12.1f}"
              + ("" if max(devs) - min(devs) < 0.03 * dev else
                 f"  spread={100 * (max(devs) - min(devs)) / dev:.0f}%"))


if __name__ == "__main__":
    main()
