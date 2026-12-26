"""One int8 decode token through the lggpu backend, end to end, against the CPU.

The op list and the byte volume follow the real Qwen2.5-1.5B decode dataflow
(kernels/runner_int8.md "decode 每 token 数据流"), so the number this prints is a
faithful cost model of a token, not a toy:

    per layer   qkv 2048x1536, o_proj 1536x1536, gate+up 17920x1536,
                down 1536x8960                                    = 46.79 MB
    head        lm_head 151936x1536                               = 233.37 MB
    28 layers + head                                              = 1543.5 MB

That is within 0.5% of the model's real int8 weight volume (1.55 GB), so
`ms/token` here is the number a decode loop would see.  What is NOT modelled is
attention's scores and RoPE: both are O(past * head_dim) rather than O(weights),
and at past = 8 they are microseconds against 200+ ms of streaming.  They are
named in the output rather than hidden.

Two weight modes:
  * shared (default) -- every layer reuses one weight set.  Memory-safe, and it
    measures the per-layer cost with the packed cache warm, which is what a
    steady-state decode loop sees;
  * distinct -- one weight set per layer, dropped from the host as soon as it is
    on the device.  28 distinct layers is 1.54 GB of weights plus 1.54 GB of
    packed copies, so this also stress-tests the pack cache's 1.5 GiB cap.

    carrier   = LG200
    submit    = one KCD dispatch per _weight_int8pack_mm; every other aten op
                falls back to the CPU
    kernel    = gemv_i8_f32_v9_k<K>.lgb (wide), gemv_i8_f32_v10_k<K>_c2.lgb
                (17..32 strips of 64 columns)

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
        python3 decode_step_bench.py [layers] [shared|distinct]
"""

import gc
import os
import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HIDDEN = 1536
QKV = 2048            # 12 heads x 128 (q) + 2 x 128 (k) + 2 x 128 (v)
GATE_UP = 17920       # gate 8960 + up 8960, one matmul in the real dataflow
DOWN_K = 8960
VOCAB = 151936
EPS = 1e-6

# (name, n, k) in execution order, exactly the runner_int8.md dataflow minus
# attention/RoPE.
LAYER = (("qkv", QKV, HIDDEN), ("o", HIDDEN, HIDDEN),
         ("gate_up", GATE_UP, HIDDEN), ("down", HIDDEN, DOWN_K))
HEAD = ("head", VOCAB, HIDDEN)


def timed(fn, iters=5, warmup=2):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def make_w(n, k, dev):
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8)
    s = torch.rand(n) * 0.01 + 0.005
    return dev(w), dev(s)


def layer_block(h, p, copy_w):
    a = torch._weight_int8pack_mm(h, *p["qkv"])
    # qkv's 2048 columns are [q 1536 | k 256 | v 256]; in the real dataflow
    # attention turns them into a 1536-wide output that o_proj consumes.  Taking
    # the q slice costs nothing (a view, no copy, offset 0) and keeps o_proj's
    # real shape (1536 x 1536).  Attention itself is the omission declared in the
    # header, not something this line pretends to do.
    a = a[:, :HIDDEN]
    a = a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + EPS)
    a = torch._weight_int8pack_mm(a, *p["o"])
    r = h + a
    n = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS)
    gate_up = torch._weight_int8pack_mm(n, *p["gate_up"])
    # gate_up is [gate | up] in one tensor: split, silu the gate, multiply.
    gate, up = gate_up[:, :DOWN_K], gate_up[:, DOWN_K:]
    act = (gate * torch.sigmoid(gate)) * up
    out = torch._weight_int8pack_mm(act, *p["down"])
    return r + out


def step(x, weights, head):
    h = x
    for p in weights:
        h = layer_block(h, p, None)
    return torch._weight_int8pack_mm(h, *head)


def main() -> None:
    layers = int(os.getenv("LAYERS", "1")) if os.getenv("LAYERS") else None
    if len(__import__("sys").argv) > 1:
        layers = int(__import__("sys").argv[1])
    if layers is None:
        layers = 1
    mode = (__import__("sys").argv[2] if len(__import__("sys").argv) > 2 else "shared").lower()

    torch.manual_seed(0)
    dev = lambda t: t.to("lggpu")  # noqa: E731

    mb_layer = sum(n * k for _, n, k in LAYER) / 1e6
    mb_total = mb_layer * layers + HEAD[1] * HEAD[2] / 1e6
    print(f"carrier=LG200  submit=KCD/1 dispatch per _weight_int8pack_mm, "
          f"cpu_fallback for everything else  kernel=gemv_i8_f32_v9_k<K>.lgb / v10_c2")
    print(f"layers={layers} mode={mode}  weights={mb_total:.1f} MB/token "
          f"(layer {mb_layer:.2f} MB, head {HEAD[1] * HEAD[2] / 1e6:.2f} MB)  "
          f"omitted: attention scores, RoPE")

    x = torch.randn(1, HIDDEN)
    xd = dev(x)
    hd = make_w(HEAD[1], HEAD[2], dev)
    # The CPU arm keeps its own copies; the distinct mode must not (it would need
    # twice the model in one 5.9 GB address space).
    hc = (hd[0].cpu(), hd[1].cpu())

    if mode == "distinct":
        weights_d = []
        for _ in range(layers):
            p = {}
            for name, n, k in LAYER:
                wd, sd = make_w(n, k, dev)
                p[name] = (wd, sd)
            weights_d.append(p)
        weights_c = None
        gc.collect()
    else:
        p0 = {name: make_w(n, k, dev) for name, n, k in LAYER}
        weights_d = [p0] * layers
        weights_c = [{name: (t[0].cpu(), t[1].cpu()) for name, t in p0.items()}
                     for _ in range(1)]

    # Agreement on one layer (the distinct mode would need a whole CPU model to
    # compare layer by layer; the shared mode covers the arithmetic).
    if weights_c is not None:
        ref = layer_block(x, weights_c[0], None)
        got = layer_block(xd, weights_d[0], None).cpu()
        scale = float(ref.abs().max())
        err = float((got - ref).abs().max())
        print(f"agreement(1 layer): max|dev-cpu|={err:.3e} scale={scale:.3e} "
              f"rel={err / scale:.2e}")

    gpu = timed(lambda: step(xd, weights_d, hd), iters=3, warmup=1)
    line = f"{layers} layer(s) + head: device={gpu:9.3f} ms  {mb_total / gpu:5.2f} GB/s"
    if weights_c is not None:
        cpu = timed(lambda: step(x, weights_c * layers, hc), iters=3, warmup=1)
        line += f"  cpu={cpu:9.3f} ms  ratio={cpu / gpu:5.2f}x"
    print(line)
    if layers > 1:
        print(f"per layer: {gpu / layers:.3f} ms  (head is {HEAD[1] * HEAD[2] / 1e6 / gpu * 1e-3:.3f} "
              f"of it at the per-op rate below)")

    # Per-op split, device only, on hot buffers: steady-state op costs.
    print(f"\n{'op':>8} {'n':>7} {'k':>6} {'MB':>7} {'dev_ms':>9} {'GB/s':>6}  per layer/token")
    tot = 0.0
    for name, n, k in (HEAD,) + LAYER:
        w, s = (hd if name == "head" else weights_d[0][name])
        act = torch.randn(1, k, device="lggpu")
        ms = timed(lambda: torch._weight_int8pack_mm(act, w, s), iters=5)
        reps = 1 if name == "head" else layers
        tot += ms * reps
        print(f"{name:>8} {n:7d} {k:6d} {n * k / 1e6:7.2f} {ms:9.3f} {n * k / 1e6 / ms:6.2f}"
              f"  x{reps}")
    print(f"{'sum':>8} {'':>7} {'':>6} {mb_total:7.2f} {tot:9.3f} {mb_total / tot:6.2f}   "
          f"(end-to-end {gpu:.3f} ms, so {gpu - tot:.3f} ms is everything else)")


if __name__ == "__main__":
    main()
