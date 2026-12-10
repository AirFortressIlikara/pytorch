"""Where SDPA's extra cost goes, measured against the source it comes from.

aten/src/ATen/native/transformers/attention.cpp:962-975, the CompositeExplicitAutograd
math path that a PrivateUse1 backend takes:

    auto [key_expanded, value_expanded] =
        pre_process_group_query_attention_input(query, key_acc, value_acc, enable_gqa);
    auto attn = at::matmul(query, key_expanded.transpose(-2, -1) * scaling_factor);
    ...
    attn = at::_safe_softmax(attn, -1);
    ...
    return at::matmul(attn, value_expanded)

Two things there are NOT in HF's eager path (modeling_qwen2.py:142-165):

  1. the scale multiplies the WHOLE K CACHE (`key_expanded.transpose(-2,-1) * scaling`)
     instead of the attention SCORES, which are [1, heads, 1, past] -- i.e. O(past*d)
     elementwise work instead of O(heads*past);
  2. the matmul's K operand is a TRANSPOSE of that product, so it is non-contiguous,
     and our mm path refuses non-contiguous B (it would need a stride-aware pack).

This probe prices both, so the 1.3-1.7x gap in sdpa_bench.py has a mechanism rather
than a shrug.

    carrier  = LG200
    submit   = cpu_fallback for every op here (mul / matmul on 4-D / softmax)
    kernel   = none

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 sdpa_math_cost.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HEADS, KV_HEADS, HEAD_DIM = 12, 2, 128
GROUPS = HEADS // KV_HEADS
SCALE = HEAD_DIM ** -0.5


def once(fn, iters=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    print("carrier=LG200  submit=cpu_fallback  kernel=none")
    for past in (512, 2048):
        q = torch.randn(1, HEADS, 1, HEAD_DIM, device="lggpu")
        k = torch.randn(1, KV_HEADS, past, HEAD_DIM, device="lggpu")
        v = torch.randn(1, KV_HEADS, past, HEAD_DIM, device="lggpu")
        # The GQA-expanded K the math path works on.
        kx = k[:, :, None, :, :].expand(1, KV_HEADS, GROUPS, past, HEAD_DIM).reshape(
            1, KV_HEADS * GROUPS, past, HEAD_DIM)
        mb = kx.numel() * 4 / 1e6
        w = torch.matmul(q, kx.transpose(-2, -1))
        print(f"\n--- past {past}: expanded K = {mb:.2f} MB ---")
        rows = {
            "kx * SCALE  (whole K cache)": lambda: kx * SCALE,
            "kx.transpose(-2,-1) * SCALE": lambda: kx.transpose(-2, -1) * SCALE,
            "matmul(q, kx.transpose(-2,-1))": lambda: torch.matmul(q, kx.transpose(-2, -1)),
            "_safe_softmax(scores)": lambda: torch.ops.aten._safe_softmax(w, -1),
            "softmax(scores)": lambda: torch.nn.functional.softmax(w, dim=-1),
            "scores * SCALE  (what eager does)": lambda: w * SCALE,
            "matmul(w, v_expanded)": lambda: torch.matmul(
                w, v[:, :, None, :, :].expand(1, KV_HEADS, GROUPS, past, HEAD_DIM)
                   .reshape(1, KV_HEADS * GROUPS, past, HEAD_DIM)),
        }
        for name, fn in rows.items():
            print(f"  {name:>34} {once(fn):9.3f} ms")


if __name__ == "__main__":
    main()
