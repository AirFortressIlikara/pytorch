"""Which attention path should a real model take on this backend, and what does it cost?

Encoded from the installed generation's source (transformers 5.24.1):
  models/qwen2/modeling_qwen2.py:142-165  eager_attention_forward
      repeat_kv -> matmul -> *scaling -> +mask -> softmax(dtype=fp32) -> matmul
      -> transpose(1,2).contiguous()
  cache_utils.py:136-137                  DynamicCache.update uses torch.cat

HF defaults `attn_implementation` to "sdpa" for most models, in which case the
whole block becomes ONE call: torch.nn.functional.scaled_dot_product_attention.
That matters here because on a PrivateUse1 backend with no SDPA kernel the op has
two very different fates, and nobody has measured which one happens:
  (a) it errors  -> a real HF model cannot run at all in its default configuration;
  (b) it takes the CompositeExplicitAutograd math path -> same matmul/softmax ops as
      eager, but WITHOUT repeat_kv materialising six copies of the KV cache
      (G7-perf.md 24.3 measured that copy at 5.9 of 16.6 ms per layer at past=2048).

    carrier  = LG200
    submit   = cpu_fallback for every arm (no attention kernel exists)
    kernel   = none

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 sdpa_bench.py
"""

import time

import torch
import torch.nn.functional as F
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HEADS, KV_HEADS, HEAD_DIM, LAYERS = 12, 2, 128, 28
GROUPS = HEADS // KV_HEADS
SCALE = HEAD_DIM ** -0.5


def once(fn, iters=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def repeat_kv(x, n_rep):
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def eager(q, k, v):
    ks = repeat_kv(k, GROUPS)
    vs = repeat_kv(v, GROUPS)
    w = torch.matmul(q, ks.transpose(2, 3)) * SCALE
    w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
    o = torch.matmul(w, vs)
    return o.transpose(1, 2).contiguous()


def sdpa_repeat(q, k, v):
    # Aligned to eager()'s layout: HF's eager path returns transpose(1,2) so the
    # caller gets (batch, seq, hidden), while SDPA returns (batch, heads, seq, dim).
    # Comparing them without the transpose reports rel=1.8 on the CPU too, i.e. the
    # mismatch is the probe's, not the backend's.
    return F.scaled_dot_product_attention(q, repeat_kv(k, GROUPS), repeat_kv(v, GROUPS),
                                          scale=SCALE).transpose(1, 2).contiguous()


def sdpa_gqa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, scale=SCALE,
                                          enable_gqa=True).transpose(1, 2).contiguous()


def main() -> None:
    print("carrier=LG200  submit=cpu_fallback  kernel=none")
    # The compatibility question comes first: if SDPA raises, a default HF model
    # cannot run here at all and the cost comparison is moot.
    try:
        q = torch.randn(1, HEADS, 1, HEAD_DIM, device="lggpu")
        k = torch.randn(1, KV_HEADS, 64, HEAD_DIM, device="lggpu")
        v = torch.randn(1, KV_HEADS, 64, HEAD_DIM, device="lggpu")
        _ = sdpa_gqa(q, k, v)
        print("SDPA enable_gqa=True:             AVAILABLE")
    except Exception as exc:                     # noqa: BLE001
        print(f"SDPA enable_gqa=True:             ERROR {type(exc).__name__}: {exc}")
    try:
        q4 = torch.randn(1, HEADS, 1, HEAD_DIM, device="lggpu")
        k4 = torch.randn(1, HEADS, 64, HEAD_DIM, device="lggpu")
        v4 = torch.randn(1, HEADS, 64, HEAD_DIM, device="lggpu")
        _ = F.scaled_dot_product_attention(q4, k4, v4, scale=SCALE)
        print("SDPA with repeated KV:            AVAILABLE")
    except Exception as exc:                     # noqa: BLE001
        print(f"SDPA with repeated KV:            ERROR {type(exc).__name__}: {exc}")

    print(f"\n{'past':>6} {'eager ms':>9} {'sdpa+rep ms':>12} {'sdpa gqa ms':>12} "
          f"{'eager/sdpa':>11}  rel(sdpa)")
    for t in (64, 512, 2048):
        q = torch.randn(1, HEADS, 1, HEAD_DIM, device="lggpu")
        k = torch.randn(1, KV_HEADS, t, HEAD_DIM, device="lggpu")
        v = torch.randn(1, KV_HEADS, t, HEAD_DIM, device="lggpu")
        ref = eager(q.cpu(), k.cpu(), v.cpu())
        e = once(lambda: eager(q, k, v))
        sr = once(lambda: sdpa_repeat(q, k, v))
        sg = once(lambda: sdpa_gqa(q, k, v))
        got = sdpa_gqa(q, k, v).cpu()
        rel = float((got - ref).abs().max() / float(ref.abs().max()))
        print(f"{t:6d} {e:9.3f} {sr:12.3f} {sg:12.3f} {e / sg:11.2f}  {rel:.1e}")
        print(f"{'x28 layers':>6} {e * LAYERS:9.1f} {sr * LAYERS:12.1f} {sg * LAYERS:12.1f}")


if __name__ == "__main__":
    main()
