"""What does the CPU fallback cost relative to a device kernel, at the same size?

Add has its own ticket kernel; mul does not, so `a * b` goes through
cpu_fallback (copy both operands to the host, run aten, copy back).  The
interesting question is not "which is faster at CPU arithmetic" but "what does
the round trip cost", because at decode sizes the tensors are small enough that
the two copies dominate.

    carrier   = LG200
    submit    = add: one KCD dispatch (add_f32_tk.lgb) / mul: cpu_fallback, no dispatch
    kernel    = kernels/add_f32_tk.lgb (device add), none for mul

Both arms are timed as full ops including the sync, and `add_cpu`/`mul_cpu` are
the same expression on host tensors, so the table shows the cost of the device
boundary separately from the arithmetic.

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 ew_fallback_ab.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

SIZES = (8960, 65536, 262144, 1048576)


def timed(fn, iters=20, warmup=3):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    print("carrier=LG200  submit=KCD/1 dispatch (add) / cpu_fallback (mul)  "
          "kernel=add_f32_tk.lgb / none")
    print(f"{'n':>8} {'add_dev':>9} {'mul_fb':>9} {'add_cpu':>9} {'mul_cpu':>9} "
          f"{'fb/add':>7}  exact")
    for n in SIZES:
        a = torch.ones(n, device="lggpu")
        b = torch.full((n,), 2.0, device="lggpu")
        ca, cb = torch.ones(n), torch.full((n,), 2.0)
        dev = timed(lambda: a + b)
        fb = timed(lambda: a * b)
        ac = timed(lambda: ca + cb, iters=20)
        mc = timed(lambda: ca * cb, iters=20)
        ok_mul = float((a * b).cpu().sum()) == 2.0 * n
        ok_add = float((a + b).cpu().sum()) == 3.0 * n
        print(f"{n:8d} {dev:9.4f} {fb:9.4f} {ac:9.4f} {mc:9.4f} {fb / dev:7.2f}  "
              f"mul={ok_mul} add={ok_add}")


if __name__ == "__main__":
    main()
