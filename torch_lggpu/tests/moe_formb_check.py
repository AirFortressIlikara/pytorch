"""fast_hf Form B (ModuleList experts): does the fusion fire and match?

Synthesised block -- no checkpoint needed.  The reference is the same block
computed with the unfused Int4Linear forwards, so this validates the fusion
wiring, not the kernels.
"""

import torch
import torch.nn.functional as F

from torch_lggpu.quant import Int4Linear
from torch_lggpu.fast_hf import _fuse_moe_module

HID, INTER, E, TOPK = 256, 256, 3, 2


class Expert(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = Int4Linear(torch.randn(2 * INTER, HID))
        self.down_proj = Int4Linear(torch.randn(HID, INTER))


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(HID, E, bias=False)
        self.experts = torch.nn.ModuleList([Expert() for _ in range(E)])
        self.top_k = TOPK


def reference(mod, x):
    shape = x.shape
    x = x.reshape(-1, shape[-1])
    logits = mod.gate(x)
    vals, idx = logits.topk(TOPK, dim=-1)
    vals = torch.softmax(vals, dim=-1)
    out = torch.zeros_like(x)
    for t in range(x.size(0)):
        for j in range(TOPK):
            e = int(idx[t, j])
            gu = mod.experts[e].gate_up_proj(x[t : t + 1])
            g, u = gu.chunk(2, dim=-1)
            out[t : t + 1] += vals[t, j] * mod.experts[e].down_proj(F.silu(g) * u)
    return out.reshape(shape)


def main():
    torch.manual_seed(0)
    mod = Block().to("lggpu")
    x = torch.randn(1, 1, HID).to("lggpu")
    ref = reference(mod, x)
    ok = _fuse_moe_module(mod)
    fused = mod(x)
    out = fused[0] if isinstance(fused, tuple) else fused
    rel = float((out - ref).abs().max()) / (float(ref.abs().max()) + 1e-12)
    print(f"fused={ok} rel={rel:.3e}", flush=True)
    raise SystemExit(0 if ok and rel < 1e-4 else 1)


main()
