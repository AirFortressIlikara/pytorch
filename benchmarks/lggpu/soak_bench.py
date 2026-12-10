"""Does a long decode loop stay flat?

Every device op allocates an output BO and every fallback allocates two host
tensors.  None of that shows up in a single-shot benchmark, but a decode loop is
hundreds of thousands of op calls, so a leak of even one BO per call turns into
an OOM long before anything looks slow.  This probe runs the registered ops and a
decode-shaped chain for many iterations and reports RSS at intervals.

    carrier  = LG200
    submit   = KCD dispatch (registered ops) / cpu_fallback (unregistered)
    kernel   = gemv_i8_f32_v10_k8960_c2.lgb, *_f32_tk.lgb as the shapes select

Pass criterion is a FLAT RSS: the last window must not exceed the first by more
than FLAT_MB.  A steady upward slope is the signal; the absolute value is not.

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 soak_bench.py [iters]
"""

import sys
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

FLAT_MB = 24.0


def rss_mb() -> float:
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def decode_soak(steps: int, layers: int) -> bool:
    """The real decode loop: reuse decode_step_bench's weights and step().

    The op-only loop above never holds 1.5 GB of weights or a warm pack cache; this
    one does, so it is the one that would expose a per-token leak in the pack cache
    or in the 113-tensor working set.  It also shows whether the per-step time
    drifts over a long run (thermal or cache-related).
    """
    import decode_step_bench as d

    print(f"\n--- decode soak: {layers} layer(s), {steps} steps ---")
    dev = lambda t: t.to("lggpu")  # noqa: E731
    hd = d.make_w(d.HEAD[1], d.HEAD[2], dev)
    p0 = {name: d.make_w(n, k, dev) for name, n, k in d.LAYER}
    weights = [p0] * layers
    x = torch.randn(1, d.HIDDEN, device="lggpu")
    for _ in range(2):
        _ = d.step(x, weights, hd)
    base = rss_mb()
    times = []
    t0 = time.perf_counter()
    for i in range(1, steps + 1):
        t1 = time.perf_counter()
        out = d.step(x, weights, hd)
        times.append(1000.0 * (time.perf_counter() - t1))
        if i % max(1, steps // 8) == 0 or i == 1:
            r = rss_mb()
            print(f"{i:6d} {r:8.1f} {times[-1]:9.2f}  delta={r - base:+.1f} MB")
    hmm = bool(torch.isnan(out).any().item())
    end = rss_mb()
    first_window = sum(times[: max(1, steps // 4)]) / max(1, len(times[: max(1, steps // 4)]))
    last_window = sum(times[-max(1, steps // 4):]) / max(1, len(times[-max(1, steps // 4):]))
    print(f"grew={end - base:+.1f} MB  step {first_window:.2f} -> {last_window:.2f} ms "
          f"({100.0 * (last_window - first_window) / first_window:+.1f}%)  nan={hmm}")
    print(f"total {steps} steps in {time.perf_counter() - t0:.1f} s")
    return (end - base) <= FLAT_MB and not hmm


def cold_start(layers: int) -> bool:
    """What the FIRST token costs, packing included.

    Steady-state numbers hide it: every _weight_int8pack_mm packs its weight into
    the GEMV layout the first time it sees it, and a 1.5B model has 113 weights
    (1.54 GB).  A decode loop pays all of that inside its first step, which is the
    user-visible time-to-first-token, so it belongs in the report next to the
    264 ms steady state rather than in a footnote.
    """
    import decode_step_bench as d

    dev = lambda t: t.to("lggpu")  # noqa: E731
    print(f"--- cold start: {layers} layer(s), no warm-up ---")
    t0 = time.perf_counter()
    hd = d.make_w(d.HEAD[1], d.HEAD[2], dev)
    p0 = {name: d.make_w(n, k, dev) for name, n, k in d.LAYER}
    weights = [p0] * layers
    x = torch.randn(1, d.HIDDEN, device="lggpu")
    setup = time.perf_counter() - t0
    mb = (sum(n * k for _, n, k in d.LAYER) * layers + d.HEAD[1] * d.HEAD[2]) / 1e6
    print(f"host allocation of the weights: {1000.0 * setup:.1f} ms  ({mb:.0f} MB)")
    for i in range(1, 4):
        t1 = time.perf_counter()
        _ = d.step(x, weights, hd)
        print(f"step {i}: {1000.0 * (time.perf_counter() - t1):9.1f} ms")
    t2 = time.perf_counter()
    n = 5
    for _ in range(n):
        _ = d.step(x, weights, hd)
    steady = 1000.0 * (time.perf_counter() - t2) / n
    print(f"steady state ({n} steps): {steady:.1f} ms")
    return True


def main() -> None:
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    if len(sys.argv) > 2 and sys.argv[2] == "decode":
        layers = int(sys.argv[3]) if len(sys.argv) > 3 else 28
        ok = decode_soak(iters, layers)
        sys.exit(0 if ok else 1)
    if len(sys.argv) > 2 and sys.argv[2] == "cold":
        layers = int(sys.argv[3]) if len(sys.argv) > 3 else 28
        sys.exit(0 if cold_start(layers) else 1)
    h = torch.randn(1, 1536, device="lggpu")
    wide = torch.randn(1, 17920, device="lggpu")
    w = torch.randint(-128, 127, (8960, 1536), dtype=torch.int8, device="lggpu")
    s = torch.rand(8960, device="lggpu") * 0.01 + 0.005
    table = torch.randn(4096, 1536, device="lggpu")
    ka = torch.randn(1, 12, 64, 128, device="lggpu")
    kb = torch.randn(1, 12, 1, 128, device="lggpu")
    ma = torch.randn(256, 512, device="lggpu")
    mb = torch.randn(512, 256, device="lggpu")
    bias = torch.randn(256, device="lggpu")

    # Warm every path once: the first call pays the image load / pack / criterion
    # bookkeeping, which is not what this probe is looking for.
    for _ in range(3):
        _ = h + h
        _ = wide * wide
        _ = torch.relu(wide)
        _ = torch._weight_int8pack_mm(h, w, s)
        _ = torch.index_select(table, 0, torch.tensor([7], device="lggpu"))
        _ = torch.cat([ka, kb], dim=2)
        _ = torch.addmm(bias, ma, mb)
    torch_lggpu.device_sync() if hasattr(torch_lggpu, "device_sync") else None

    print("carrier=LG200  submit=KCD dispatch / cpu_fallback  "
          "kernel=gemv_i8_f32_v10_k8960_c2.lgb + *_f32_tk.lgb")
    print(f"{'iter':>6} {'rss MB':>8} {'ms/iter':>8}  note")
    base = None
    t0 = time.perf_counter()
    for it in range(1, iters + 1):
        # Decode-shaped body: 4 dispatches of GEMV + the elementwise chain that a
        # transformer layer does, then the "cache" and "embedding" paths.
        acc = torch._weight_int8pack_mm(h, w, s)
        acc = acc * acc
        acc = torch.relu(acc)
        acc = torch._weight_int8pack_mm(h, w, s)
        acc = acc + acc
        _ = torch.index_select(table, 0, torch.tensor([it & 1023], device="lggpu"))
        if it % 8 == 0:
            _ = torch.cat([ka, kb], dim=2)
            _ = torch.cat([ka, kb], dim=2)
        if it % 32 == 0:
            _ = torch.addmm(bias, ma, mb)
        if it % 25 == 0 or it == 1:
            r = rss_mb()
            if base is None:
                base = r
            print(f"{it:6d} {r:8.1f} {1000.0 * (time.perf_counter() - t0) / it:8.2f}  "
                  f"delta={r - base:+.1f} MB")
    end = rss_mb()
    grew = end - base
    ok = grew <= FLAT_MB
    print(f"\nfirst={base:.1f} MB last={end:.1f} MB grew={grew:+.1f} MB "
          f"({FLAT_MB:.0f} MB allowed)  -> {'FLAT' if ok else 'LEAK?'}")
    print(f"total {iters} iterations in {time.perf_counter() - t0:.1f} s")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
