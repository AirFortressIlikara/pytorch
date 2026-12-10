"""A real 28-layer model, end to end, greedy, dev-vs-CPU token by token.

Every number this backend has published so far came from shape compositions
(decode_step_bench, token_bench, mm_bench, ...): no probe ever built a MODEL --
embedding, per-layer RMSNorm, real QKV layout, RoPE, a growing KV cache, attention,
SwiGLU MLP, lm_head, sampling -- and ran it for several tokens.  That is the gap this
closes, and it is a correctness gap, not a performance one.

The dataflow is HF's (transformers 5.24.1, models/qwen2/modeling_qwen2.py):
  Qwen2RMSNorm.forward        :240-245   x * rsqrt(mean(x^2)+eps) * weight
  eager_attention_forward     :142-165   repeat_kv -> matmul -> scale -> softmax
                                         -> matmul -> transpose(1,2).contiguous()
  Qwen2MLP (SwiGLU)                      down(silu(gate) * up)
  DynamicCache.update         cache_utils.py:136-137  cat([past, new], dim=-2)
RoPE uses theta = 1e6 (Qwen2's rope_theta) and the rotate_half convention.

Shapes are Qwen2.5-1.5B's: hidden 1536, 12 q heads, 2 KV heads, head_dim 128,
qkv 2048 (= 1536 q + 256 k + 256 v), gate+up 17920, down 8960, vocab 151936.

Two arms, one process each (the int8 weights are 1.54 GB; both arms at once would need
them twice):
    python3 run_hf_like.py lggpu
    python3 run_hf_like.py cpu
Both start from the same seed and the same prompt, generate STEPS tokens greedily and
print the token ids plus a logits checksum, so the two outputs can be diffed.

    carrier  = LG200
    submit   = KCD/1 dispatch per _weight_int8pack_mm; every other aten op falls back
    kernel   = gemv_i8_f32_v9_k<K>.lgb / v10_k<K>_c2.lgb (attention has no kernel)

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 run_hf_like.py lggpu
"""

import os
import sys
import time

import torch
import torch.nn.functional as F
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HIDDEN = 1536
HEADS, KV_HEADS, HEAD_DIM = 12, 2, 128
QKV = 2048
GATE_UP = 17920
DOWN_K = 8960
EPS = 1e-6
THETA = 1e6
SCALE = HEAD_DIM ** -0.5
PROMPT = 1234

# The full configuration is Qwen2.5-1.5B's: 28 layers, vocab 151936.  It runs the
# device arm at ~4.0 GB (weights 1.54 + the pack cache's second copy 1.54 + the fp32
# embedding table 0.93) against a ~4.5 GB budget, so its TIMING there is not a clean
# measurement (G7-perf.md 33.3).  RH_LAYERS / RH_VOCAB shrink it enough to compare
# speed honestly; the correctness comparison works in either configuration.
LAYERS = int(os.environ.get("RH_LAYERS", "28"))
SHARE = int(os.environ.get("RH_SHARE", str(LAYERS)))
ARENA = os.environ.get("RH_ARENA", "") != ""
# RH_PAD_MB: map an extra untouched-by-the-kernel buffer of N MiB on the device.  It is
# read once at build time so the pages really exist, and never used again.  It exists to
# tell "the threshold is the WEIGHT footprint" apart from "the threshold is the TOTAL
# device footprint": at SHARE=18 the weights are 0.84 GB and the step is still fast
# (lm_head 29.68 ms), but the total (weights + head + fp32 embedding) is already ~2.0 GB.
PAD_MB = int(os.environ.get("RH_PAD_MB", "0"))
# RH_HOST_PAD_MB: hold N MiB of HOST memory.  On this UMA board "device memory" is host
# RAM as well, so the question "is the ENOMEM about the device or about the process"
# cannot be answered from the device side alone: the probe already holds ~2.1 GB of host
# tensors, and the driver's GTT allocation competes with them for the same physical pages.
HOST_PAD_MB = int(os.environ.get("RH_HOST_PAD_MB", "0"))
EMBED_HOST = os.environ.get("RH_EMBED_HOST", "") != ""
EMBED_KIND = ("host" if EMBED_HOST else os.environ.get("RH_EMBED", "device")).lower()
# RH_INPLACE=1 hands every int8 weight to torch_lggpu.pack_in_place_(), so the pack cache
# keeps no second copy.  The weights' original layout is gone afterwards -- this probe only
# ever runs GEMVs on them, which is exactly the contract the API asks the caller to honour.
INPLACE = os.environ.get("RH_INPLACE", "") != ""
# RH_ATTN=eager (default, HF's dataflow with repeat_kv) | gqa_loop (per KV head against the
# unrepeated cache: same arithmetic, six times fewer bytes moved).
ATTN = os.environ.get("RH_ATTN", "eager").lower()
VOCAB = int(os.environ.get("RH_VOCAB", "151936"))
STEPS = int(os.environ.get("RH_STEPS", "8"))
# RH_PAST: start from a context that is already this long, so the KV cache is real size.
# The measured margin to the ~2.9 GiB wall is only ~50 MiB (G7-perf.md 45.3: peak 2948),
# and the cache costs 56 KiB per position for 28 layers, so past=1024 (~56 MiB) is
# already enough to cross it -- which is what decides whether the 1.6x of 38-44 is a
# property of the model or of an empty context.
PAST = int(os.environ.get("RH_PAST", "0"))
PROF = os.environ.get("RH_PROF", "") != ""
# RH_COMPILE=1 wraps the three HF primitive chains (rmsnorm, rotate_half RoPE,
# silu*up SwiGLU) with torch.compile(..., backend="lggpu") so the FX fusion
# pass replaces them with single-pass UMA C++ ops without changing model math.
COMPILE = os.environ.get("RH_COMPILE", "") != ""
QUANT = os.environ.get("RH_QUANT", "int8").lower()


def make_weight(n, k, dev):
    if QUANT == "int4":
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        s = torch.rand(n, k // 128) * 0.04 + 0.02
        return dev(w), dev(s)
    w = torch.randint(-128, 127, (n, k), dtype=torch.int8)
    s = torch.rand(n) * 0.01 + 0.005
    return dev(w), dev(s)


def proj(x, ws):
    if QUANT == "int4":
        return torch.ops.lggpu.weight_int4pack_mm(x, ws[0], ws[1], 128)
    return torch._weight_int8pack_mm(x, ws[0], ws[1])


def rmsnorm(x, w):
    return w * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS))


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(q, k, c, s):
    return q * c + rotate_half(q) * s, k * c + rotate_half(k) * s


def swiglu_act(gate, up):
    return (gate * torch.sigmoid(gate)) * up


def eager_attn(q, ck, cv):
    ks = repeat_kv(ck, HEADS // KV_HEADS)
    vs = repeat_kv(cv, HEADS // KV_HEADS)
    w = torch.matmul(q, ks.transpose(2, 3)) * SCALE
    w = F.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(w, vs).transpose(1, 2).contiguous().reshape(1, HIDDEN)


if COMPILE:
    rmsnorm = torch.compile(rmsnorm, backend="lggpu")
    apply_rope = torch.compile(apply_rope, backend="lggpu")
    swiglu_act = torch.compile(swiglu_act, backend="lggpu")
    eager_attn = torch.compile(eager_attn, backend="lggpu")


def repeat_kv(x, n_rep):
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def build(dev):
    torch.manual_seed(0)
    head = make_weight(VOCAB, HIDDEN, dev)
    # The embedding table.  Three layouts, because G7-perf.md 38 showed the device
    # footprint has a hard price:
    #   device (default)  fp32 on the device, 890 MiB at vocab 151936
    #   RH_EMBED_HOST=1   fp32 on the HOST; a decode step reads one 6 KiB row per token
    #   RH_EMBED=int8     int8 on the device, 222 MiB, dequantised one row per token
    # int8 is the one that matters on this board: it keeps the table resident (no 890 MiB
    # of host RAM either -- hosting it dropped MemAvailable to 518 MB) while keeping the
    # total device footprint (weights + head + table) at 1543+233+222 = 1998 MiB, i.e.
    # just under the ~2 GiB ceiling.
    if EMBED_KIND == "int8":
        embed = (dev(torch.randint(-127, 127, (VOCAB, HIDDEN), dtype=torch.int8)),
                 dev(torch.rand(VOCAB) * 0.0004 + 0.0001))
    elif EMBED_KIND == "host":
        embed = torch.randn(VOCAB, HIDDEN) * 0.02
    else:
        embed = dev(torch.randn(VOCAB, HIDDEN) * 0.02)
    layers = []
    # SHARE: how many DISTINCT weight sets to build.  With SHARE == LAYERS (the default)
    # every layer owns its weights, i.e. 4 BOs per layer.  With a smaller SHARE the same
    # weights are reused cyclically, so the arithmetic per token is unchanged while the
    # number of live weight mappings drops -- the control G7-perf.md 36.4 asks for, to
    # tell "many mappings / TLB" apart from "many packed bytes".
    share = min(SHARE, LAYERS)
    if ARENA:
        # SAME BYTES, ONE BO.  Every weight of every layer is a view into a single flat
        # int8 buffer (and a single flat float buffer for the scales), so the total mapped
        # footprint is identical to the default layout while the number of device
        # mappings drops from 4*share to 2.  If the step time falls back to the
        # share=4..14 level, the tax is the COUNT of mappings; if it stays high, it is
        # the bytes.  Views carry a storage_offset, which _weight_int8pack_mm honours.
        shapes = (("qkv", QKV, HIDDEN), ("o", HIDDEN, HIDDEN),
                  ("gate_up", GATE_UP, HIDDEN), ("down", HIDDEN, DOWN_K))
        tot_i8 = share * sum(n * k for _, n, k in shapes)
        tot_rows = share * sum(n for _, n, _ in shapes)
        big_w = dev(torch.randint(-128, 127, (tot_i8,), dtype=torch.int8))
        big_s = dev(torch.rand(tot_rows) * 0.01 + 0.005)
        # The two RMSNorm vectors per layer go into a second arena, so the count of live
        # mappings is 3 (weights, scales, norms) plus head+embed instead of 6 per layer.
        big_n = dev(torch.ones(share * 2 * HIDDEN) *
                    (1.0 + 0.01 * torch.randn(share * 2 * HIDDEN)))
        off, sov = 0, 0
        for li in range(share):
            d = {}
            d["n1"] = big_n[(2 * li) * HIDDEN:(2 * li + 1) * HIDDEN]
            d["n2"] = big_n[(2 * li + 1) * HIDDEN:(2 * li + 2) * HIDDEN]
            for name, n, k in shapes:
                d[name] = (big_w[off:off + n * k].view(n, k),
                           big_s[sov:sov + n])
                off += n * k
                sov += n
            layers.append(d)
        return head, embed, layers, *rope_tables(dev)
    for _ in range(share):
        layers.append({
            "qkv": make_weight(QKV, HIDDEN, dev),
            "o": make_weight(HIDDEN, HIDDEN, dev),
            "gate_up": make_weight(GATE_UP, HIDDEN, dev),
            "down": make_weight(HIDDEN, DOWN_K, dev),
            "n1": dev(torch.ones(HIDDEN) * (1.0 + 0.01 * torch.randn(HIDDEN))),
            "n2": dev(torch.ones(HIDDEN) * (1.0 + 0.01 * torch.randn(HIDDEN))),
        })
    # RoPE tables, one row per position.
    return head, embed, layers, *rope_tables(dev)


def rope_tables(dev):
    inv = 1.0 / (THETA ** (torch.arange(0, HEAD_DIM, 2).float() / HEAD_DIM))
    pos = torch.arange(PAST + STEPS + 1).float()[:, None]
    freqs = pos * inv[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    cos = dev(emb.cos()).unsqueeze(0).unsqueeze(0)   # [1,1,PAST+STEPS+1,D]
    sin = dev(emb.sin()).unsqueeze(0).unsqueeze(0)
    return cos, sin


def device_footprint_mb(layers, head, embed, caches) -> float:
    """Bytes actually resident on the device, counted from the tensors.

    G7-perf.md 38: above ~2 GiB (measured: between ~1956 and ~1976 MiB) EVERY device
    kernel loses ~2.3x -- the same lm_head weight went 29.7 -> 68.7 ms just because
    unrelated memory was mapped.  This number is printed on every run so a measurement
    can never be attributed to the wrong regime again.
    """
    total = [0]

    def add(t):
        # Recurse: the layer weights and the int8 embedding are (tensor, scale) tuples,
        # and skipping them silently undercounted by 1250 MiB on the first try.
        if isinstance(t, torch.Tensor):
            if t.device.type != "cpu":
                total[0] += t.numel() * t.element_size()
        elif isinstance(t, (tuple, list)):
            for u in t:
                add(u)

    for t in head:
        add(t)
    if isinstance(embed, tuple):
        for t in embed:
            add(t)
    else:
        add(embed)
    for d in layers:
        for v in d.values():
            add(v)
    for pair in caches:
        for t in pair:
            add(t)
    return total[0] / (1024.0 * 1024.0)


def peak_rss_mb() -> float:
    """Peak resident set size (VmHWM).  The point of printing it: lowering
    LGGPU_TORCH_PACK_CAP_MB is supposed to give RAM back, and VmHWM is what says
    whether it actually did (G7-perf.md 35)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def mem_available_mb() -> float:
    """System-wide available RAM.  This is the number that sees KCD BOs: they are GTT
    (system RAM), so they never show up in the process's VmHWM -- which is why
    G7-perf.md 35.3 had to qualify its RSS measurement."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def forward(tok, pos, caches, head, embed, layers, cos, sin, dev, tm=None):
    """One decode step.  `tm` (a dict) accumulates per-section wall time.

    The dispatches are synchronous, so a plain wall clock around each section is an
    honest attribution -- no sync call is needed and none is used.
    """
    def tick(name, t0):
        if tm is not None:
            tm[name] = tm.get(name, 0.0) + (time.perf_counter() - t0)

    t0 = time.perf_counter()
    idx = dev(torch.tensor([tok]))
    if EMBED_KIND == "int8":
        # One row of int8 plus its per-row scale, dequantised here (1536 values).
        row = embed[0].index_select(0, idx)                       # [1, HIDDEN] int8
        x = row.to(torch.float32) * embed[1].index_select(0, idx)  # [1, HIDDEN]
    else:
        x = embed.index_select(0, idx)                            # [1, HIDDEN]
        if EMBED_KIND == "host":
            x = dev(x)
    tick("embed", t0)
    for li, p in enumerate(layers * ((LAYERS + len(layers) - 1) // len(layers))):
        if li >= LAYERS:
            break
        t0 = time.perf_counter()
        n = rmsnorm(x, p["n1"])
        tick("rmsnorm", t0)
        t0 = time.perf_counter()
        qkv = proj(n, p["qkv"])   # [1, 2048]
        tick("gemm qkv", t0)
        q = qkv[:, :HIDDEN].view(1, HEADS, 1, HEAD_DIM)
        k = qkv[:, HIDDEN:HIDDEN + KV_HEADS * HEAD_DIM].view(1, KV_HEADS, 1, HEAD_DIM)
        v = qkv[:, HIDDEN + KV_HEADS * HEAD_DIM:].view(1, KV_HEADS, 1, HEAD_DIM)
        t0 = time.perf_counter()
        c, s = cos[:, :, pos:pos + 1], sin[:, :, pos:pos + 1]
        q, k = apply_rope(q, k, c, s)
        tick("rope", t0)
        t0 = time.perf_counter()
        ck, cv = caches[li]
        ck[:, :, pos:pos + 1, :] = k
        cv[:, :, pos:pos + 1, :] = v
        tick("cache write", t0)
        t0 = time.perf_counter()
        if ATTN == "gqa_loop":
            # NO repeat_kv.  HF's eager path materialises G copies of the cache (25 MB per
            # layer at past=2048, 4.3 GB/s worth of pure copying) so that a [12,1,128] x
            # [12,128,2048] bmm will accept it.  The same arithmetic can be done per KV head
            # against the UNREPEATED cache: each of the two heads does a [6,1,128] x
            # [128,2048] matmul, so the cache is read once instead of six times and never
            # copied.  Mathematically identical (the group shares one K/V); the only thing
            # that changes is how many bytes move.
            q5 = q.view(KV_HEADS, HEADS // KV_HEADS, 1, HEAD_DIM)   # [2,6,1,128]
            outs = []
            for h in range(KV_HEADS):
                ta = time.perf_counter()
                kh = ck[0, h].transpose(0, 1)                   # [128,t]
                wv = torch.matmul(q5[h], kh) * SCALE            # [6,1,t]
                tick("attn mm1", ta)
                ta = time.perf_counter()
                wv = F.softmax(wv, dim=-1, dtype=torch.float32).to(q.dtype)
                tick("attn softmax", ta)
                ta = time.perf_counter()
                outs.append(torch.matmul(wv, cv[0, h]))          # [6,1,128]
                tick("attn mm2", ta)
            ta = time.perf_counter()
            o = torch.cat(outs, 0).reshape(1, HEADS, 1, HEAD_DIM)
            o = o.transpose(1, 2).contiguous().reshape(1, HIDDEN)
            tick("attn assemble", ta)
        else:
            o = eager_attn(q, ck, cv)
        tick("attention", t0)
        t0 = time.perf_counter()
        x = x + proj(o, p["o"])
        tick("gemm o", t0)
        t0 = time.perf_counter()
        n = rmsnorm(x, p["n2"])
        tick("rmsnorm", t0)
        t0 = time.perf_counter()
        gu = proj(n, p["gate_up"])
        tick("gemm gate_up", t0)
        t0 = time.perf_counter()
        gate, up = gu[:, :DOWN_K], gu[:, DOWN_K:]
        act = swiglu_act(gate, up)
        tick("silu*up", t0)
        t0 = time.perf_counter()
        x = x + proj(act, p["down"])
        tick("gemm down", t0)
    t0 = time.perf_counter()
    out = proj(x, head)       # [1, VOCAB]
    tick("lm_head", t0)
    return out


def main() -> None:
    arm = (sys.argv[1] if len(sys.argv) > 1 else "lggpu").lower()
    use_cpu = arm == "cpu"
    dev = (lambda t: t) if use_cpu else (lambda t: t.to("lggpu"))
    print(f"carrier=LG200  submit=KCD/1 per GEMV, cpu_fallback otherwise  "
          f"kernel=gemv_i8_f32_v9/v10_c2  arm={arm} layers={LAYERS} steps={STEPS}")
    t0 = time.perf_counter()
    head, embed, layers, cos, sin = build(dev)
    pad = None
    if PAD_MB > 0 and not use_cpu:
        # Touched once so the mapping is real, then kept alive but never read again.
        pad = dev(torch.zeros(PAD_MB << 20, dtype=torch.int8))
        pad.add_(1)
        print(f"padded {PAD_MB} MB on the device (total footprint control)")
    build_s = time.perf_counter() - t0
    host_pad = None
    if HOST_PAD_MB > 0:
        # Touched so the pages exist, then kept alive and never read again.
        host_pad = torch.zeros(HOST_PAD_MB << 20, dtype=torch.int8)
        host_pad.add_(1)
        print(f"padded {HOST_PAD_MB} MB in HOST memory (is the ENOMEM about the host?)")
    npast = PAST + STEPS + 1
    caches = [(dev(torch.zeros(1, KV_HEADS, npast, HEAD_DIM)),
               dev(torch.zeros(1, KV_HEADS, npast, HEAD_DIM))) for _ in range(LAYERS)]
    if PAST > 0:
        # Fill the pre-existing context so attention reads real data, and write the row
        # ONCE per layer instead of PAST times: on the device a per-row write is a
        # dispatch, and 28 x 2 x PAST of them would dominate the build time.
        for ck, cv in caches:
            ck.normal_()
            cv.normal_()
        print(f"pre-filled a context of {PAST} positions "
              f"({56.0 * PAST / 1024.0:.0f} MiB of KV cache)")
    # Printed BEFORE the timing loop: this is the number that decides whether the run is
    # in the fast regime or the 2.3x-slower one (G7-perf.md 38).  Never read a timing
    # from this probe without it.
    if INPLACE and not use_cpu:
        # Hand every int8 weight over ONCE, before any dispatch: after this their device
        # buffers hold the packed layout, so the pack cache never keeps a second copy.
        n_done = 0
        for d in layers:
            for name in ("qkv", "o", "gate_up", "down"):
                torch_lggpu.pack_in_place_(d[name][0])
                n_done += 1
        torch_lggpu.pack_in_place_(head[0])
        n_done += 1
        print(f"converted {n_done} weights in place "
              f"(pack cache now holds {torch_lggpu.pack_bytes()} bytes)")
    fp = device_footprint_mb(layers, head, embed, caches)
    # 2900 MiB is measured, not guessed: with the host embedding, pad=32 keeps the peak at
    # 2980 MiB and the 223 MiB lm_head pack still succeeds; pad=64 moves the peak to where
    # that same pack fails with rc=-12, and its failure costs 2.3x on lm_head (G7-perf.md 44).
    warn = ("   *** peak footprint is near the ~2.9 GiB wall: the largest weight may fail "
            "to pack and cost 2.3x" if fp > 2900.0 else "")
    print(f"tensors={fp:.0f} MiB  embed={EMBED_KIND}  share={len(layers)}{warn}")
    tokens = [PROMPT]
    t1 = time.perf_counter()
    last = None
    mem_min = mem_available_mb()
    for pos in range(PAST, PAST + STEPS):
        logits = forward(tokens[-1], pos, caches, head, embed, layers, cos, sin, dev)
        mem_min = min(mem_min, mem_available_mb())
        row = logits[0]
        nxt = int(row.argmax().item())
        tokens.append(nxt)
        last = row
    run_s = time.perf_counter() - t1
    top = torch.topk(last, 5)
    print(f"build {build_s:.1f} s   {STEPS} tokens {run_s:.2f} s  "
          f"({1000.0 * run_s / STEPS:.1f} ms/token)")
    print(f"tokens={tokens}")
    print(f"min_mem_available={mem_min:.0f} MB")
    print(f"peak_rss={peak_rss_mb():.0f} MB")
    # The pack cache holds a SECOND copy of the packed weights.  It only exists after the
    # first dispatch, so it is reported here and added to the tensor-side number: the
    # complete footprint is the only one that can be compared against the ~2 GiB
    # question of G7-perf.md 38/39.
    try:
        packs = torch_lggpu.pack_bytes() / (1024.0 * 1024.0)
        print(f"packs={packs:.0f} MiB  complete_footprint={fp + packs:.0f} MiB")
    except AttributeError:
        print("packs=n/a (torch_lggpu.pack_bytes missing)")
    print(f"mem_available={mem_available_mb():.0f} MB")
    print(f"last_logits_sum={float(last.sum()):.6f}")
    print("top5_ids=" + str([int(i) for i in top.indices.tolist()]))
    print("top5_vals=" + str([round(float(v), 5) for v in top.values.tolist()]))
    if PROF:
        # One more step with the sections timed.  The cache already has STEPS+1 slots,
        # so re-run position STEPS-1 (overwriting that slot is harmless: it is the same
        # value the loop just wrote).
        tm = {}
        t2 = time.perf_counter()
        _ = forward(tokens[-1], PAST + STEPS - 1, caches, head, embed, layers, cos, sin,
                    dev, tm)
        total = time.perf_counter() - t2
        print(f"\nprofiled step: {1000.0 * total:.1f} ms   (layers={LAYERS} vocab={VOCAB})")
        for name, sec in sorted(tm.items(), key=lambda kv: -kv[1]):
            print(f"  {name:>14} {1000.0 * sec:8.2f} ms  {100.0 * sec / total:5.1f}%")
        print(f"  {'(measured sum)':>14} {1000.0 * sum(tm.values()):8.2f} ms")


if __name__ == "__main__":
    main()
