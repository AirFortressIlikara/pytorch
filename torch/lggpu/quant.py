"""Per-channel symmetric int8 weight quantization helper for any nn.Module / HF model.

Replaces `nn.Linear` (and HuggingFace GPT-2 `Conv1D`) layers with `Int8Linear`,
which dispatches through `torch._weight_int8pack_mm` -- hitting LG200's VRAM
GEMV pool on decode (m=1) and fp32 tile GEMM on large prefill automatically.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HostFP16Embedding(nn.Module):
    """Host-RAM fp16 embedding table (0 MiB device GTT) transparent to `model.to("lggpu")`.

    Keeps large vocabulary tables (e.g. 151k-200k tokens = 450-780 MiB in fp16) in host RAM
    while returning fp32 embeddings on the target device (`lggpu` by default).
    """

    def __init__(
        self,
        weight: torch.Tensor,
        out_device: str | torch.device = "lggpu",
        padding_idx: int | None = None,
    ):
        super().__init__()
        self.register_buffer("weight", weight.detach().to(device="cpu", dtype=torch.float16).contiguous())
        self.num_embeddings = int(self.weight.shape[0])
        self.embedding_dim = int(self.weight.shape[1])
        self.padding_idx = padding_idx
        self._out_device = torch.device(out_device)

    def _apply(self, fn, recurse: bool = True):
        # Record target device if caller runs `model.to("lggpu")`, but never move weight off CPU.
        try:
            probe = fn(torch.empty(0, dtype=torch.float32))
            if isinstance(probe, torch.Tensor):
                self._out_device = probe.device
        except Exception:
            pass
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        target = input_ids.device if input_ids.device.type != "cpu" else self._out_device
        ids_cpu = input_ids if input_ids.device.type == "cpu" else input_ids.to("cpu")
        out = F.embedding(ids_cpu, self.weight, padding_idx=self.padding_idx).to(torch.float32)
        if target.type != "cpu":
            out = out.to(target)
        return out


def quantize_embeddings_host_fp16_(
    module: nn.Module,
    out_device: str | torch.device = "lggpu",
    min_num_embeddings: int = 16384,
) -> int:
    """In-place replace large nn.Embedding layers with HostFP16Embedding (0 MiB device GTT)."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Embedding) and child.num_embeddings >= min_num_embeddings:
            setattr(
                module,
                name,
                HostFP16Embedding(child.weight, out_device=out_device, padding_idx=child.padding_idx),
            )
            replaced += 1
        else:
            replaced += quantize_embeddings_host_fp16_(
                child, out_device=out_device, min_num_embeddings=min_num_embeddings
            )
    return replaced


class _Int8PackMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: torch.Tensor, weight_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(weight_i8, scale)
        return torch._weight_int8pack_mm(x2d, weight_i8, scale)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight_i8, scale = ctx.saved_tensors
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.ops.lggpu.weight_int8pack_dx(go, weight_i8, scale)
        return dx, None, None


class _Int4PackMMFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x2d: torch.Tensor, weight_packed: torch.Tensor, scales: torch.Tensor, group_size: int) -> torch.Tensor:
        ctx.save_for_backward(weight_packed, scales)
        ctx.group_size = int(group_size)
        return torch.ops.lggpu.weight_int4pack_mm(x2d, weight_packed, scales, int(group_size))

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        weight_packed, scales = ctx.saved_tensors
        go = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        dx = torch.ops.lggpu.weight_int4pack_dx(go, weight_packed, scales, ctx.group_size)
        return dx, None, None, None


class Int8Linear(nn.Module):
    def __init__(self, weight_f32: torch.Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        # weight_f32: [out_features, in_features]
        w = weight_f32.detach().to(torch.float32)
        scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q = (w / scale.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8).contiguous()
        self.in_features = int(q.shape[1])
        self.out_features = int(q.shape[0])
        self.register_buffer("weight", q)
        self.register_buffer("scale", scale.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            # Registered rather than a plain attribute: loaders read a bias that
            # arrives after its weight (the normal state_dict order) through the
            # generic `attr in _buffers` branch, and an unregistered None made
            # them drop it silently.
            self.register_buffer("bias", None)

    @classmethod
    def from_quantized(
        cls,
        weight_i8: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> "Int8Linear":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.out_features = int(weight_i8.shape[0])
        obj.in_features = int(weight_i8.shape[1])
        obj.register_buffer("weight", weight_i8.contiguous())
        obj.register_buffer("scale", scale.to(torch.float32).contiguous())
        if bias is not None:
            obj.register_buffer("bias", bias.to(torch.float32).contiguous())
        else:
            obj.register_buffer("bias", None)  # see Int8Linear.__init__
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        w_dev = self.weight.device
        if x2d.device != w_dev:
            x_in = x2d.to(w_dev)
            if torch.is_grad_enabled() and x_in.requires_grad:
                out = _Int8PackMMFn.apply(x_in, self.weight, self.scale)
            elif w_dev.type == "cpu":
                out = torch.ops.lggpu.weight_int8pack_mm_cpu(x_in, self.weight, self.scale)
                if self.bias is not None:
                    out = out + (self.bias if self.bias.device == w_dev else self.bias.to(w_dev))
            elif self.bias is not None:
                b_in = self.bias if self.bias.device == w_dev else self.bias.to(w_dev)
                out = torch.ops.lggpu.weight_int8pack_mm_bias(x_in, self.weight, self.scale, b_in)
            else:
                out = torch._weight_int8pack_mm(x_in, self.weight, self.scale)
            return out.to(x2d.device).reshape(*orig_shape[:-1], self.out_features)
        if torch.is_grad_enabled() and x2d.requires_grad:
            out = _Int8PackMMFn.apply(x2d, self.weight, self.scale)
            if self.bias is not None:
                out = out + self.bias
        elif self.bias is not None and w_dev.type != "cpu":
            out = torch.ops.lggpu.weight_int8pack_mm_bias(x2d, self.weight, self.scale, self.bias)
        else:
            out = torch._weight_int8pack_mm(x2d, self.weight, self.scale)
            if self.bias is not None:
                out = out + self.bias
        return out.reshape(*orig_shape[:-1], self.out_features)


def quantize_int8_(
    module: nn.Module,
    min_in_features: int = 256,
    skip_names: tuple[str, ...] = (),
    _prefix: str = "",
) -> int:
    """In-place replace Linear / HF Conv1D layers with Int8Linear. Returns count replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        full = f"{_prefix}.{name}" if _prefix else name
        if any(s in full for s in skip_names):
            continue
        cls_name = type(child).__name__
        if isinstance(child, nn.Linear) and child.in_features >= min_in_features:
            setattr(module, name, Int8Linear(child.weight, child.bias))
            replaced += 1
        elif cls_name == "Conv1D" and hasattr(child, "weight") and child.weight.dim() == 2:
            # HF GPT-2 Conv1D stores weight as [in_features, out_features]
            if child.weight.shape[0] >= min_in_features:
                setattr(module, name, Int8Linear(child.weight.t(), getattr(child, "bias", None)))
                replaced += 1
        else:
            replaced += quantize_int8_(child, min_in_features=min_in_features,
                                       skip_names=skip_names, _prefix=full)
    return replaced


class Int4Linear(nn.Module):
    """Group-wise symmetric 4-bit signed weight-only linear (W4A32, group_size=128).

    Stores packed int4 weights as uint8 [out_features, in_features // 2] (low nibble =
    even k, high nibble = odd k) and fp32 per-group scales [out_features, in_features // group_size].
    Dispatches through `torch.ops.lggpu.weight_int4pack_mm` -- hitting LG200's
    `gemv_i4_f32_v13` VRAM GEMV kernel on decode (m=1) at half the weight traffic and
    half the VRAM footprint of Int8Linear.
    """

    def __init__(
        self,
        weight_f32: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
    ):
        super().__init__()
        w = weight_f32.detach().to(torch.float32)
        n, k = int(w.shape[0]), int(w.shape[1])
        if k % group_size != 0:
            raise ValueError(f"Int4Linear requires in_features ({k}) % group_size ({group_size}) == 0")
        wg = w.reshape(n, k // group_size, group_size)
        scale = wg.abs().amax(dim=2).clamp(min=1e-8) / 7.0
        q = (wg / scale.unsqueeze(2)).round().clamp(-8, 7).to(torch.int8).reshape(n, k)
        q_u8 = q.to(torch.uint8)
        w_packed = ((q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)).contiguous()
        self.in_features = k
        self.out_features = n
        self.group_size = int(group_size)
        self.register_buffer("weight_packed", w_packed)
        self.register_buffer("scales", scale.to(torch.float32).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.register_buffer("bias", None)  # see Int8Linear.__init__

    @classmethod
    def from_packed(
        cls,
        weight_packed: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None = None,
        group_size: int = 128,
    ) -> "Int4Linear":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.out_features = int(weight_packed.shape[0])
        obj.in_features = int(weight_packed.shape[1]) * 2
        obj.group_size = int(group_size)
        obj.register_buffer("weight_packed", weight_packed.contiguous())
        obj.register_buffer("scales", scales.to(torch.float32).contiguous())
        if bias is not None:
            obj.register_buffer("bias", bias.to(torch.float32).contiguous())
        else:
            obj.register_buffer("bias", None)  # see Int8Linear.__init__
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, self.in_features)
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        w_dev = self.weight_packed.device
        if x2d.device != w_dev:
            x_in = x2d.to(w_dev)
            if torch.is_grad_enabled() and x_in.requires_grad:
                out = _Int4PackMMFn.apply(x_in, self.weight_packed, self.scales, self.group_size)
            else:
                out = torch.ops.lggpu.weight_int4pack_mm(
                    x_in, self.weight_packed, self.scales, self.group_size
                )
            if self.bias is not None:
                out = out + (self.bias if self.bias.device == w_dev else self.bias.to(w_dev))
            return out.to(x2d.device).reshape(*orig_shape[:-1], self.out_features)
        if torch.is_grad_enabled() and x2d.requires_grad:
            out = _Int4PackMMFn.apply(x2d, self.weight_packed, self.scales, self.group_size)
            if self.bias is not None:
                out = out + self.bias
        elif self.bias is not None:
            # The bias is folded into the op's epilogue (GPU when the f32
            # epilogue image is selected) instead of costing a separate output
            # allocation plus an add_tensor dispatch.
            out = torch.ops.lggpu.weight_int4pack_mm_bias(
                x2d, self.weight_packed, self.scales, self.bias, self.group_size
            )
        else:
            out = torch.ops.lggpu.weight_int4pack_mm(
                x2d, self.weight_packed, self.scales, self.group_size
            )
        return out.reshape(*orig_shape[:-1], self.out_features)


class QuantParallelExperts(nn.Module):
    """Quantized drop-in for 3D stacked-expert MoE layers (e.g. GraniteMoeParallelExperts).

    Stores one quantized `Int4Linear` or `Int8Linear` per expert and skips zero-token experts
    in `forward(inputs, expert_size)`, avoiding empty dispatches during sparse decode.
    """

    def __init__(
        self,
        weight_3d: torch.Tensor,
        quant: str = "int4",
        group_size: int = 128,
        device: str | torch.device | None = None,
    ):
        super().__init__()
        w3 = weight_3d.detach().to(torch.float32)
        self.num_experts = int(w3.shape[0])
        self.output_size = int(w3.shape[1])
        self.input_size = int(w3.shape[2])
        self.quant = quant
        self.group_size = int(group_size)
        use_i4 = (quant == "int4") and ((self.input_size % group_size) == 0)
        experts = []
        for i in range(self.num_experts):
            m: nn.Module = (
                Int4Linear(w3[i], None, group_size=group_size)
                if use_i4
                else Int8Linear(w3[i], None)
            )
            if device is not None:
                m = m.to(device)
            experts.append(m)
        self.experts = nn.ModuleList(experts)

    @classmethod
    def from_experts(
        cls,
        experts: list[nn.Module],
        quant: str,
        group_size: int = 128,
    ) -> "QuantParallelExperts":
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.num_experts = len(experts)
        obj.output_size = int(experts[0].out_features)
        obj.input_size = int(experts[0].in_features)
        obj.quant = quant
        obj.group_size = int(group_size)
        obj.experts = nn.ModuleList(experts)
        return obj

    def forward(self, inputs: torch.Tensor, expert_size: list[int]) -> torch.Tensor:
        out_list: list[torch.Tensor] = []
        off = 0
        for i, sz in enumerate(expert_size):
            sz_i = int(sz)
            if sz_i <= 0:
                continue
            out_list.append(self.experts[i](inputs[off : off + sz_i]))
            off += sz_i
        if not out_list:
            return inputs.new_empty((0, self.output_size))
        if len(out_list) == 1:
            return out_list[0]
        return torch.cat(out_list, dim=0)


class Int8Conv2d(nn.Module):
    """Per-output-channel symmetric int8 Conv2d backed by LG200 INT8 MMA (`im2col + gemm32`).

    Cuts Conv2d weight memory by 4x (e.g. SD-2.1 UNet 3.46 GB -> ~0.85 GB) so large Diffusion
    UNets fit comfortably under LG200's GTT ceiling and run every 3x3/1x1 conv on GPU MMA.
    """

    def __init__(
        self,
        weight_f32: torch.Tensor,
        bias: torch.Tensor | None = None,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ):
        super().__init__()
        w = weight_f32.detach().to(torch.float32)
        oc = int(w.shape[0])
        self.in_channels = int(w.shape[1])
        self.out_channels = oc
        self.kernel_size = (int(w.shape[2]), int(w.shape[3]))
        self.stride = (int(stride[0]), int(stride[1]))
        self.padding = (int(padding[0]), int(padding[1]))
        w2 = w.reshape(oc, -1)
        amax = w2.abs().amax(dim=1).clamp(min=1e-8)
        scale = (amax / 127.0).contiguous()
        q = torch.round(w2 / scale.unsqueeze(1)).clamp(-127, 127).to(torch.int8).reshape_as(w).contiguous()
        self.register_buffer("weight", q)
        self.register_buffer("scale", scale)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(torch.float32).contiguous())
        else:
            self.register_buffer("bias", None)  # see Int8Linear.__init__

    @classmethod
    def from_quantized(
        cls,
        weight_i8: torch.Tensor,
        scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
    ) -> "Int8Conv2d":
        """Rebuild from an already-quantized weight (the cache path, mirroring Int8Linear)."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.out_channels = int(weight_i8.shape[0])
        obj.in_channels = int(weight_i8.shape[1])
        obj.kernel_size = (int(weight_i8.shape[2]), int(weight_i8.shape[3]))
        obj.stride = (int(stride[0]), int(stride[1]))
        obj.padding = (int(padding[0]), int(padding[1]))
        obj.register_buffer("weight", weight_i8.contiguous())
        obj.register_buffer("scale", scale.to(torch.float32).contiguous())
        if bias is not None:
            obj.register_buffer("bias", bias.to(torch.float32).contiguous())
        else:
            obj.register_buffer("bias", None)
        return obj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.ops.lggpu.conv2d_int8pack(
            x, self.weight, self.scale, self.bias,
            self.stride[0], self.stride[1], self.padding[0], self.padding[1],
        )


def quantize_int4_(
    module: nn.Module,
    group_size: int = 128,
    min_in_features: int = 256,
    skip_names: tuple[str, ...] = (),
    _prefix: str = "",
) -> int:
    """In-place replace Linear / HF Conv1D layers with Int4Linear. Returns count replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        full = f"{_prefix}.{name}" if _prefix else name
        if any(s in full for s in skip_names):
            continue
        cls_name = type(child).__name__
        if isinstance(child, nn.Linear) and child.in_features >= min_in_features:
            if child.in_features % group_size == 0:
                setattr(module, name, Int4Linear(child.weight, child.bias, group_size=group_size))
                replaced += 1
            else:
                setattr(module, name, Int8Linear(child.weight, child.bias))
                replaced += 1
        elif cls_name == "Conv1D" and hasattr(child, "weight") and child.weight.dim() == 2:
            in_f = int(child.weight.shape[0])
            if in_f >= min_in_features:
                if in_f % group_size == 0:
                    setattr(
                        module,
                        name,
                        Int4Linear(child.weight.t(), getattr(child, "bias", None), group_size=group_size),
                    )
                else:
                    setattr(module, name, Int8Linear(child.weight.t(), getattr(child, "bias", None)))
                replaced += 1
        else:
            replaced += quantize_int4_(
                child,
                group_size=group_size,
                min_in_features=min_in_features,
                skip_names=skip_names,
                _prefix=full,
            )
    return replaced


def merge_quant_linears(linears: list[nn.Module]) -> nn.Module | None:
    """Merge sibling Int4Linear or Int8Linear modules along dim=0 into one module."""
    if not linears:
        return None
    if all(isinstance(m, Int4Linear) for m in linears):
        gs = linears[0].group_size
        in_f = linears[0].in_features
        has_b = linears[0].bias is not None
        if any(m.group_size != gs or m.in_features != in_f or (m.bias is not None) != has_b for m in linears):
            return None
        w_cat = torch.cat([m.weight_packed for m in linears], dim=0).contiguous()
        s_cat = torch.cat([m.scales for m in linears], dim=0).contiguous()
        b_cat = torch.cat([m.bias for m in linears], dim=0).contiguous() if has_b else None
        return Int4Linear.from_packed(w_cat, s_cat, b_cat, group_size=gs)
    if all(isinstance(m, Int8Linear) for m in linears):
        in_f = linears[0].in_features
        has_b = linears[0].bias is not None
        if any(m.in_features != in_f or (m.bias is not None) != has_b for m in linears):
            return None
        w_cat = torch.cat([m.weight for m in linears], dim=0).contiguous()
        s_cat = torch.cat([m.scale for m in linears], dim=0).contiguous()
        b_cat = torch.cat([m.bias for m in linears], dim=0).contiguous() if has_b else None
        return Int8Linear.from_quantized(w_cat, s_cat, b_cat)
    return None
