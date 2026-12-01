"""On-device QLoRA (frozen W4A32 / INT8 base + trainable FP32 LoRA adapters) for LG200."""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-rank adapter `y = base(x) + (x @ A.T @ B.T) * (alpha / r)` over a frozen base linear."""

    def __init__(
        self,
        base: nn.Module,
        r: int = 8,
        alpha: float = 16.0,
    ):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(max(1, self.r))

        ref_buf = next(iter(self.base.buffers()), None)
        if ref_buf is None:
            ref_buf = next(iter(self.base.parameters()))
        dev = ref_buf.device

        a_init = torch.empty((self.r, self.in_features), dtype=torch.float32)
        nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0))
        b_init = torch.zeros((self.out_features, self.r), dtype=torch.float32)
        self.lora_A = nn.Parameter(a_init.to(dev))
        self.lora_B = nn.Parameter(b_init.to(dev))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # Keep x in autograd graph even if caller did not call x.requires_grad_()
        lora_out = torch.matmul(torch.matmul(x, self.lora_A.t()), self.lora_B.t()) * self.scale
        return base_out + lora_out


def inject_lora_(
    model: nn.Module,
    r: int = 8,
    alpha: float = 16.0,
    target_names: tuple[str, ...] = ("q_proj", "v_proj", "o_proj"),
) -> tuple[int, int]:
    """Freeze `model` and wrap matching Linear/Int4Linear/Int8Linear leaves with `LoRALinear`.

    Returns `(num_wrapped_modules, total_trainable_params)`.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    wrapped = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if name in target_names and hasattr(child, "in_features") and hasattr(child, "out_features"):
                if not isinstance(child, LoRALinear):
                    setattr(mod, name, LoRALinear(child, r=r, alpha=alpha))
                    wrapped += 1
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return wrapped, trainable


def save_lora(model: nn.Module, path: str | os.PathLike) -> int:
    """Save only trainable LoRA parameters (`lora_A`, `lora_B`) to a safetensors file."""
    from safetensors.torch import save_file

    tensors = {
        k: p.detach().cpu().contiguous()
        for k, p in model.named_parameters()
        if p.requires_grad
    }
    save_file(tensors, str(path))
    return len(tensors)


def load_lora_(model: nn.Module, path: str | os.PathLike) -> int:
    """Load saved LoRA adapter weights into an existing LoRA-injected model."""
    from safetensors import safe_open

    p_map = dict(model.named_parameters())
    loaded = 0
    with safe_open(str(path), framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if k in p_map:
                tgt = p_map[k]
                src = sf.get_tensor(k).to(tgt.device)
                with torch.no_grad():
                    tgt.copy_(src)
                loaded += 1
    return loaded
