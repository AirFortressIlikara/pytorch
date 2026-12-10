"""What attention costs a decode step, using HF's actual op sequence.

decode_step_bench.py models the weights path and says so: "omitted: attention
scores, RoPE".  This probe prices that omission, and it does not guess the op
sequence -- it is read out of the installed-generation source:

  transformers 5.24.1, src/transformers/models/qwen2/modeling_qwen2.py:142-165
  (eager_attention_forward):
      key_states    = repeat_kv(key, num_key_value_groups)
      attn_weights  = torch.matmul(query, key_states.transpose(2, 3)) * scaling
      attn_weights  = attn_weights + attention_mask          # None at decode
      attn_weights  = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
      attn_output   = torch.matmul(attn_weights, value_states)
      attn_output   = attn_output.transpose(1, 2).contiguous()

  transformers 5.24.1, src/transformers/cache_utils.py:136-137
  (DynamicCache.update):  self.keys = torch.cat([self.keys, key_states], dim=-2)

Qwen2.5-1.5B: 12 heads, 2 KV heads (num_key_value_groups = 6), head_dim 128.

    carrier  = LG200
    submit   = cpu_fallback for every op here (bmm / softmax / repeat_kv are not
               registered; cat is, since G7-perf.md 22)
    kernel   = none for the attention body; edgecat uses the host memcpy path

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 attn_bench.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HEADS, KV_HEADS, HEAD_DIM, LAYERS = 12, 2, 128, 28
GROUPS = HEADS // KV_HEADS


def once(fn, iters=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def repeat_kv(x, n_rep):
    # Exactly HF's repeat_kv: expand then reshape, which materialises n_rep copies.
    b, h, t, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, t, d).reshape(b, h * n_rep, t, d)


def main() -> None:
    print("carrier=LG200  submit=cpu_fallback (bmm/softmax unregistered)  kernel=none")
    print(f"Qwen2.5-1.5B attention: {HEADS} heads, {KV_HEADS} KV heads "
          f"(repeat x{GROUPS}), head_dim {HEAD_DIM}")
    for t in (64, 512, 2048):
        q = torch.randn(1, HEADS, 1, HEAD_DIM).to("lggpu")
        k = torch.randn(1, KV_HEADS, t, HEAD_DIM).to("lggpu")
        v = torch.randn(1, KV_HEADS, t, HEAD_DIM).to("lggpu")
        qc, kc, vc = q.cpu(), k.cpu(), v.cpu()
        kv_mb = k.numel() * 4 / 1e6

        def block(q, k, v):
            ks = repeat_kv(k, GROUPS)
            vs = repeat_kv(v, GROUPS)
            w = torch.matmul(q, ks.transpose(2, 3)) * (HEAD_DIM ** -0.5)
            w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
            o = torch.matmul(w, vs)
            return o.transpose(1, 2).contiguous()

        ref = block(qc, kc, vc)
        got = block(q, k, v).cpu()
        rel = float((got - ref).abs().max() / float(ref.abs().max()))

        # Same expression with every device op forced through the host, i.e. what
        # cpu_fallback does: input to CPU, compute, result back.
        def block_fb(q, k, v):
            return block(q.cpu(), k.cpu(), v.cpu()).to("lggpu")

        # Exclusive parts: materialise the repeated KV once so the matmul and
        # softmax rows do not each re-count repeat_kv.
        ks = repeat_kv(k, GROUPS)
        vs = repeat_kv(v, GROUPS)
        w = torch.matmul(q, ks.transpose(2, 3))
        parts = {
            "repeat_kv k+v": lambda: (repeat_kv(k, GROUPS), repeat_kv(v, GROUPS)),
            "matmul q@k^T": lambda: torch.matmul(q, ks.transpose(2, 3)),
            "softmax fp32": lambda: torch.nn.functional.softmax(w, dim=-1,
                                                                dtype=torch.float32),
            "matmul w@v": lambda: torch.matmul(w, vs),
        }
        print(f"\n--- past {t}  (KV cache {kv_mb:.2f} MB each, x{GROUPS} = "
              f"{kv_mb * GROUPS:.1f} MB materialised) ---")
        for name, fn in parts.items():
            print(f"  {name:>16} {once(fn):9.3f} ms")
        d = once(lambda: block(q, k, v))
        fb = once(lambda: block_fb(q, k, v))
        c = once(lambda: block(qc, kc, vc))
        print(f"  {'whole block':>16} {d:9.3f} ms device / {fb:8.3f} ms forced-fallback / "
              f"{c:8.3f} ms cpu")
        print(f"  {'x28 layers':>16} {d * LAYERS:9.1f} device / {fb * LAYERS:8.1f} fallback / "
              f"{c * LAYERS:8.1f} cpu   ms/token   rel={rel:.1e}")

    # The cache append, for completeness: registered (host memcpy), and the
    # alternative the model could use instead.
    t = 2048
    past = torch.randn(1, KV_HEADS, t, HEAD_DIM).to("lggpu")
    new = torch.randn(1, KV_HEADS, 1, HEAD_DIM).to("lggpu")
    print(f"\n--- cache append at past={t} ---")
    print(f"  {'torch.cat':>16} {once(lambda: torch.cat([past, new], dim=-2)):9.3f} ms  (registered)")
    print(f"  {'copy_ into slice':>16} "
          f"{once(lambda: torch.empty(1, KV_HEADS, t + 1, HEAD_DIM, device='lggpu')[:, :, :t].copy_(past)):9.3f} ms")


if __name__ == "__main__":
    main()
