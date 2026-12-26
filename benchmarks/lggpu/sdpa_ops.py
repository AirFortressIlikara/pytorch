"""What does scaled_dot_product_attention actually decompose into on this backend?

sdpa_bench.py measured the surprise: on PrivateUse1, F.scaled_dot_product_attention
(the default path for most HF models since transformers 4.36) is 1.3-1.7x SLOWER than
the explicit eager sequence it replaces, even though it avoids materialising six
copies of the KV cache (G7-perf.md 24.3/28).  A number without a mechanism is not a
conclusion, so this records the aten ops the composite math path actually dispatches.

Mechanism, not guesswork: a TorchDispatchMode intercepts every aten call, so the list
below IS what ran -- including the ops our backend has no kernel for and therefore
ships to the host.

    carrier  = LG200
    submit   = whatever each op in the list does (KCD kernel / cpu_fallback)
    kernel   = none for attention

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 sdpa_ops.py
"""

import collections

import torch
import torch.nn.functional as F
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)
from torch.utils._python_dispatch import TorchDispatchMode

HEADS, KV_HEADS, HEAD_DIM = 12, 2, 128
SCALE = HEAD_DIM ** -0.5


class OpLog(TorchDispatchMode):
    def __init__(self):
        self.ops = collections.Counter()
        self.order = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        self.ops[name] += 1
        if name not in self.order:
            self.order.append(name)
        return func(*args, **(kwargs or {}))


def main() -> None:
    t = 512
    q = torch.randn(1, HEADS, 1, HEAD_DIM, device="lggpu")
    k = torch.randn(1, KV_HEADS, t, HEAD_DIM, device="lggpu")
    v = torch.randn(1, KV_HEADS, t, HEAD_DIM, device="lggpu")

    print("carrier=LG200  submit=per-op  kernel=none")
    log = OpLog()
    with log:
        out = F.scaled_dot_product_attention(q, k, v, scale=SCALE, enable_gqa=True)
    torch_lggpu.device_sync() if hasattr(torch_lggpu, "device_sync") else None
    print(f"\nscaled_dot_product_attention(enable_gqa=True) at past={t} -> "
          f"{len(log.order)} distinct aten ops, {sum(log.ops.values())} calls total:")
    for name in log.order:
        print(f"  {log.ops[name]:3d}x {name}")

    # The same numbers for the explicit sequence HF's eager path uses, so the two
    # lists can be compared op for op.
    def repeat_kv(x, n_rep):
        b, h, tt, d = x.shape
        return x[:, :, None, :, :].expand(b, h, n_rep, tt, d).reshape(b, h * n_rep, tt, d)

    log2 = OpLog()
    with log2:
        ks = repeat_kv(k, HEADS // KV_HEADS)
        vs = repeat_kv(v, HEADS // KV_HEADS)
        w = torch.matmul(q, ks.transpose(2, 3)) * SCALE
        w = torch.nn.functional.softmax(w, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(w, vs)
        o = o.transpose(1, 2).contiguous()
    print(f"\neager sequence (transformers modeling_qwen2.py:142-165) -> "
          f"{len(log2.order)} distinct aten ops, {sum(log2.ops.values())} calls total:")
    for name in log2.order:
        print(f"  {log2.ops[name]:3d}x {name}")


if __name__ == "__main__":
    main()
