"""perf 采样的最小负载。每个模式只做一件事，并且**只在闸门打开后才进计时循环**，
这样 `perf stat -p` / `perf record -p` 的剖面不会被 ~6 s 的 torch import 污染
（kernels/llamacpp_lg200.md:633 的教训：加载完成之后再采样）。

用法：
    python3 perf_probe.py add 3000      # add n=1024：45 µs 派发地板
    python3 perf_probe.py gemv 2000     # _weight_int8pack_mm 1x1024x1024（设备 GEMV）
    python3 perf_probe.py mm 20         # _int_mm 1x4096x8192（宿主回退，别名/拷贝对比）
    python3 perf_probe.py pad 3000      # 纯 CPU 对照

闸门协议：预热完打印 `READY <pid>`，然后等 `PROBE_GATE`（默认 ~/perf.go）
出现；harness 在这之后 attach perf 并 touch 闸门。
"""

import os
import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401


def gate() -> None:
    path = os.environ.get("PROBE_GATE", os.path.expanduser("~/perf.go"))
    if os.path.exists(path):
        os.unlink(path)
    print(f"READY {os.getpid()}", flush=True)
    while not os.path.exists(path):
        time.sleep(0.002)


def main() -> None:
    mode = sys.argv[1]
    iters = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    torch.manual_seed(0)
    if mode == "add":
        n = 1024
        ea = torch.ones(n, device="lggpu")
        eb = torch.ones(n, device="lggpu")

        def step():
            (ea + eb).cpu()

    elif mode == "addbig":
        # n = 65536: the shape bench_ops.py has always reported at 68 ms/op
        # (650x the CPU) and G3 called "kernel work, 2048 groups".  perf decides
        # whether that is the GPU or the host spinning on it.
        n = 65536
        ea = torch.ones(n, device="lggpu")
        eb = torch.ones(n, device="lggpu")

        def step():
            (ea + eb).cpu()

    elif mode == "gemv":
        k, n = 1024, 1024
        x = torch.randn(1, k).to("lggpu")
        w = torch.randint(-128, 127, (n, k), dtype=torch.int8).to("lggpu")
        s = torch.rand(n).to("lggpu")

        def step():
            torch._weight_int8pack_mm(x, w, s)

    elif mode == "mm":
        k, n = 4096, 8192
        a = torch.randint(-128, 127, (1, k), dtype=torch.int8).to("lggpu")
        b = torch.randint(-128, 127, (k, n), dtype=torch.int8).to("lggpu")

        def step():
            torch._int_mm(a, b)

    elif mode == "pad":
        def step():
            sum(range(32))

    else:
        raise SystemExit(f"unknown mode {mode}")

    warm = 1 if mode in ("mm", "addbig") else 10
    for _ in range(warm):  # 池、镜像、第一块 BO 都在这之前发生
        step()
    gate()
    t0 = time.perf_counter()
    for _ in range(iters):
        step()
    dt = (time.perf_counter() - t0) / iters * 1e3
    print(f"{mode}: {iters} iters, {dt:.4f} ms/iter")


if __name__ == "__main__":
    main()
