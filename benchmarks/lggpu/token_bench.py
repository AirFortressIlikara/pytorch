"""The complete decode step, measured end to end, with attention and both attention arms.

decode_step_bench.py models the weights path and says so in its header: "omitted:
attention scores, RoPE".  G7-perf.md 24 priced attention separately and 28 showed the
attention arm matters (HF's default SDPA is 1.3-1.7x slower than eager here), so the
number a user actually wants -- ms per token at a given context length -- has never
been measured as ONE step.

This probe runs the whole step:

    per layer:  rmsnorm -> qkv GEMV -> [KV cache write in place] -> attention
                -> o GEMV -> residual -> rmsnorm -> gate_up GEMV -> silu*up
                -> down GEMV -> residual
    then:       lm_head GEMV

and reports the step with attention and without it, so the attention share is a
difference of two measurements rather than a model.

The KV cache is PRE-ALLOCATED and written in place (`cache[:, :, pos] = new`), which is
the pattern G7-perf.md 22.4 recommends over torch.cat.  Modelling HF's DynamicCache
(56 x torch.cat per token of a growing cache) would add ~190 ms/token at past=2048 on
top and is deliberately NOT in this number.

One configuration per process, because the weights are 1.5 GB and taking both arms in
one process would need them twice (see G7-perf.md 30.2).

    carrier  = LG200
    submit   = KCD/1 dispatch per _weight_int8pack_mm, cpu_fallback for everything else
    kernel   = gemv_i8_f32_v9_k<K>.lgb (wide), gemv_i8_f32_v10_k<K>_c2.lgb (64-col strips)

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 token_bench.py <past> <eager|sdpa> [cpu]
"""

import sys
import time

import torch
import torch.nn.functional as F
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HIDDEN = 1536
QKV = 2048
GATE_UP = 17920
DOWN_K = 8960
VOCAB = 151936
EPS = 1e-6
HEADS, KV_HEADS, HEAD_DIM = 12, 2, 128
GROUPS = HEADS // KV_HEADS
SCALE = HEAD_DIM ** -0.5
LAYERS = 28

LAYER = (("qkv", QKV, HIDDEN), ("o", HIDDEN, HIDDEN),
         ("gate_up", GATE_UP, HIDDEN), ("down", HIDDEN, DOWN_K))
HEAD = ("head", VOCAB, HIDDEN)


def make_w(n, k, dev):
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8)
    s = torch.rand(n) * 0.01 + 0.005
    return dev(w), dev(s)


def repeat_kv(x, n_rep):
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def eager_attn(q, k, v):
    ks = repeat_kv(k, GROUPS)
    vs = repeat_kv(v, GROUPS)
    w = torch.matmul(q, ks.transpose(2, 3)) * SCALE
    w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(w, vs).transpose(1, 2).contiguous()


def sdpa_attn(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, scale=SCALE,
                                          enable_gqa=True).transpose(1, 2).contiguous()


def main() -> None:
    past = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    arm = (sys.argv[2] if len(sys.argv) > 2 else "eager").lower()
    use_cpu = len(sys.argv) > 3 and sys.argv[3].lower() == "cpu"
    torch.manual_seed(0)
    dev = (lambda t: t) if use_cpu else (lambda t: t.to("lggpu"))
    attn_fn = eager_attn if arm == "eager" else sdpa_attn

    p0 = {name: make_w(n, k, dev) for name, n, k in LAYER}
    hd = make_w(HEAD[1], HEAD[2], dev)
    # Pre-allocated KV cache, one per layer, written in place.
    ck = [torch.zeros(1, KV_HEADS, past + 1, HEAD_DIM).to(
        "cpu" if use_cpu else "lggpu") for _ in range(LAYERS)]
    cv = [torch.zeros(1, KV_HEADS, past + 1, HEAD_DIM).to(
        "cpu" if use_cpu else "lggpu") for _ in range(LAYERS)]
    # Prime the cache so attention reads real data.
    for i in range(LAYERS):
        ck[i].normal_()
        cv[i].normal_()
    x = torch.randn(1, HIDDEN)
    x = dev(x)

    def gemm(a, ws):
        return torch._weight_int8pack_mm(a, ws[0], ws[1])

    def step(do_attn):
        h = x
        for i in range(LAYERS):
            p = p0
            n = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + EPS)
            qkv = gemm(n, p["qkv"])
            if do_attn:
                q = qkv[:, :HIDDEN].view(1, HEADS, 1, HEAD_DIM)
                k = qkv[:, HIDDEN:HIDDEN + KV_HEADS * HEAD_DIM].view(1, KV_HEADS, 1, HEAD_DIM)
                v = qkv[:, HIDDEN + KV_HEADS * HEAD_DIM:].view(1, KV_HEADS, 1, HEAD_DIM)
                ck[i][:, :, past:past + 1, :].copy_(k)
                cv[i][:, :, past:past + 1, :].copy_(v)
                o = attn_fn(q, ck[i], cv[i])
                a = o.reshape(1, HIDDEN)
            else:
                a = qkv[:, :HIDDEN]
            a = gemm(a, p["o"])
            r = h + a
            n2 = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + EPS)
            gu = gemm(n2, p["gate_up"])
            gate, up = gu[:, :DOWN_K], gu[:, DOWN_K:]
            act = (gate * torch.sigmoid(gate)) * up
            out = gemm(act, p["down"])
            h = r + out
        return gemm(h, hd)

    who = "cpu" if use_cpu else "device"
    print(f"carrier=LG200  submit=KCD/1 per GEMV, cpu_fallback otherwise  "
          f"kernel=gemv_i8_f32_v9/v10_c2  past={past} arm={arm} on {who}")
    for _ in range(2):
        step(True)
        step(False)
    def timed(fn, iters=3):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) / iters * 1e3
    full = timed(lambda: step(True))
    noattn = timed(lambda: step(False))
    print(f"  full step      {full:8.2f} ms")
    print(f"  without attn   {noattn:8.2f} ms")
    print(f"  attention      {full - noattn:8.2f} ms   (measured as a difference, not modelled)")


if __name__ == "__main__":
    main()
