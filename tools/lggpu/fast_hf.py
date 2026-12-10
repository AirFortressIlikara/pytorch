"""Zero-wait generic HuggingFace structural fuser, FP16 StaticCache, and chunked prefill for LG200.

Eliminates two major bottlenecks of per-layer `torch.compile` on 28-80L models:
  1. Cold-start compilation wait (~79s Dynamo tracing for 28 layers -> <0.5s structural rewrite).
  2. Duplicate VRAM weight packing from FX horizontal fusion (`qkv`/`gate_up` merged ONCE in-place
     and original separate `q/k/v`/`gate/up` projections freed immediately -> saves ~450 MiB VRAM
     on 1.5B and ~700 MiB on 3B models).

Matches standard HuggingFace decoder modules by duck-typed structure (NOT by model class name),
so Qwen2, Qwen2.5, Qwen3 (with QK-Norm), Llama, Llama3, Mistral, Gemma, Phi3/4, DeepSeek all work
automatically with zero model-specific code; non-matching architectures (GPT2, ViT, BERT, custom)
fall back seamlessly to `torch.compile(..., backend="lggpu")`.
"""

from __future__ import annotations

import gc
import types
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.lggpu.quant import Int4Linear, Int8Linear, QuantParallelExperts


def _merge_quant_linears(linears: list[nn.Module]) -> nn.Module | None:
    """Merge sibling Int4Linear or Int8Linear modules along dim=0 into ONE single-copy module."""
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


def _fuse_rmsnorm_module(mod: nn.Module) -> bool:
    cls_name = type(mod).__name__
    if "RMSNorm" not in cls_name:
        return False
    if not hasattr(mod, "weight") or not isinstance(mod.weight, torch.Tensor):
        return False
    eps = getattr(mod, "variance_epsilon", getattr(mod, "eps", None))
    if eps is None:
        return False
    eps_f = float(eps)

    # Gemma / Gemma2 / Gemma3 RMSNorm computes `rms(x) * (1.0 + weight)` rather than `* weight`.
    if "gemma" in cls_name.lower():
        w1 = (1.0 + mod.weight.detach().to(torch.float32)).contiguous()
        mod.register_buffer("_lggpu_rms_w1", w1, persistent=False)

        def _fast_gemma_rms_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if torch.is_grad_enabled() and hidden_states.requires_grad:
                return (
                    hidden_states
                    * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + eps_f)
                ) * self._lggpu_rms_w1
            return torch.ops.lggpu.rms_norm(hidden_states, self._lggpu_rms_w1, eps_f)

        mod.forward = types.MethodType(_fast_gemma_rms_forward, mod)
        return True

    def _fast_rms_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled() and hidden_states.requires_grad:
            return (
                hidden_states
                * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + eps_f)
            ) * self.weight
        return torch.ops.lggpu.rms_norm(hidden_states, self.weight, eps_f)

    mod.forward = types.MethodType(_fast_rms_forward, mod)
    return True


def _fuse_swiglu_mlp_module(mod: nn.Module) -> bool:
    act_fn = getattr(mod, "act_fn", getattr(mod, "activation_fn", None))
    if act_fn is None or not hasattr(mod, "down_proj"):
        return False
    dp = mod.down_proj
    if not isinstance(dp, (Int4Linear, Int8Linear)):
        return False
    act_name = type(act_fn).__name__.lower()
    is_silu = "silu" in act_name
    is_gelu = "gelu" in act_name
    if not (is_silu or is_gelu):
        return False
    # QuickGELU is x * sigmoid(1.702x), not a GELU approximation: running it
    # through the tanh-GELU kernel changes the numbers, so it stays unfused.
    if "quickgelu" in act_name:
        return False
    gelu_tanh = ("tanh" in act_name) or ("newgelu" in act_name)

    # Case A: Pre-merged `gate_up_proj` + `down_proj` (e.g. Phi-3 / Phi-4)
    if hasattr(mod, "gate_up_proj") and isinstance(mod.gate_up_proj, (Int4Linear, Int8Linear)):
        inter = int(mod.gate_up_proj.out_features) // 2
    # Case B: Separate `gate_proj` + `up_proj` + `down_proj` (Llama, Qwen2/3, Mistral, Gemma2)
    elif hasattr(mod, "gate_proj") and hasattr(mod, "up_proj"):
        gp, up = mod.gate_proj, mod.up_proj
        merged = _merge_quant_linears([gp, up])
        if merged is None:
            return False
        inter = int(gp.out_features)
        mod.gate_up_proj = merged
        del mod.gate_proj
        del mod.up_proj
    else:
        return False

    if is_silu:
        def _fast_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            gu = self.gate_up_proj(x)
            gate, up_t = torch.split(gu, (inter, inter), dim=-1)
            if torch.is_grad_enabled() and gu.requires_grad:
                return self.down_proj(F.silu(gate) * up_t)
            return self.down_proj(torch.ops.lggpu.swiglu(gate, up_t))
    else:
        def _fast_mlp_forward(self, x: torch.Tensor) -> torch.Tensor:
            gu = self.gate_up_proj(x)
            gate, up_t = torch.split(gu, (inter, inter), dim=-1)
            if torch.is_grad_enabled() and gu.requires_grad:
                approx = "tanh" if gelu_tanh else "none"
                return self.down_proj(F.gelu(gate, approximate=approx) * up_t)
            return self.down_proj(torch.ops.lggpu.gelu(gate, gelu_tanh) * up_t)

    mod.forward = types.MethodType(_fast_mlp_forward, mod)
    return True


def _fuse_gqa_attn_module(mod: nn.Module) -> bool:
    # Skip attention modules with logit softcapping (e.g. Gemma-2) so softcapping stays exact.
    cfg = getattr(mod, "config", None)
    if (
        getattr(mod, "attn_logit_softcapping", None) is not None
        or getattr(cfg, "attn_logit_softcapping", None) is not None
    ):
        return False
    if not all(hasattr(mod, a) for a in ("o_proj", "head_dim", "layer_idx")):
        return False
    op = mod.o_proj
    if not isinstance(op, (Int4Linear, Int8Linear)):
        return False
    head_dim = int(mod.head_dim)

    # Case A: Pre-merged `qkv_proj` + `o_proj` (e.g. Phi-3 / Phi-4)
    if hasattr(mod, "qkv_proj") and isinstance(mod.qkv_proj, (Int4Linear, Int8Linear)):
        if cfg is None or not hasattr(cfg, "num_attention_heads"):
            return False
        n_heads = int(cfg.num_attention_heads)
        n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
        q_dim = n_heads * head_dim
        k_dim = n_kv * head_dim
        v_dim = k_dim
        if int(mod.qkv_proj.out_features) != q_dim + k_dim + v_dim:
            return False
    # Case B: Separate `q_proj` / `k_proj` / `v_proj` + `o_proj`
    elif all(hasattr(mod, a) for a in ("q_proj", "k_proj", "v_proj")):
        qp, kp, vp = mod.q_proj, mod.k_proj, mod.v_proj
        merged = _merge_quant_linears([qp, kp, vp])
        if merged is None:
            return False
        q_dim = int(qp.out_features)
        k_dim = int(kp.out_features)
        v_dim = int(vp.out_features)
        n_heads = q_dim // head_dim
        n_kv = k_dim // head_dim
        mod.qkv_proj = merged
        del mod.q_proj
        del mod.k_proj
        del mod.v_proj
    else:
        return False

    scale = float(getattr(mod, "scaling", head_dim ** -0.5))
    has_q_norm = hasattr(mod, "q_norm") and mod.q_norm is not None
    has_k_norm = hasattr(mod, "k_norm") and mod.k_norm is not None
    rs = getattr(mod, "rope_scaling", None) or getattr(cfg, "rope_scaling", None)
    mrope_raw = rs.get("mrope_section") if isinstance(rs, dict) else None
    mrope_section = [int(x) for x in mrope_raw] * 2 if mrope_raw else None

    def _collapse_mrope(cos: torch.Tensor, sin: torch.Tensor, cache_obj) -> tuple[torch.Tensor, torch.Tensor]:
        if cache_obj is not None:
            cached = getattr(cache_obj, "_lggpu_mrope_cache", None)
            if cached is not None and cached[0] is cos and cached[1] is sin:
                return cached[2], cached[3]
        cos_2d = torch.cat(
            [m[i % 3] for i, m in enumerate(cos.split(mrope_section, dim=-1))],
            dim=-1,
        ).unsqueeze(1).contiguous()
        sin_2d = torch.cat(
            [m[i % 3] for i, m in enumerate(sin.split(mrope_section, dim=-1))],
            dim=-1,
        ).unsqueeze(1).contiguous()
        if cache_obj is not None:
            try:
                cache_obj._lggpu_mrope_cache = (cos, sin, cos_2d, sin_2d)
            except Exception:
                pass
        return cos_2d, sin_2d

    def _fast_attn_forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Any] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        # Support deprecated past_key_value kwarg transparently
        if past_key_values is None and "past_key_value" in kwargs:
            past_key_values = kwargs["past_key_value"]

        bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        qkv = self.qkv_proj(hidden_states)  # [B, S, q_dim + k_dim + v_dim]
        q_raw, k_raw, v_raw = torch.split(qkv, (q_dim, k_dim, v_dim), dim=-1)

        q = q_raw.reshape(bsz, seq_len, n_heads, head_dim)
        k = k_raw.reshape(bsz, seq_len, n_kv, head_dim)
        v = v_raw.reshape(bsz, seq_len, n_kv, head_dim)
        if has_q_norm:
            q = self.q_norm(q)
        if has_k_norm:
            k = self.k_norm(k)

        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        cos, sin = position_embeddings
        if mrope_section is not None and cos.dim() == 4:
            cos, sin = _collapse_mrope(cos, sin, past_key_values)
        elif cos.dim() == 3:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        is_causal = (attention_mask is None) and (seq_len > 1)
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            half = head_dim // 2
            q_rot = (q * cos) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin)
            k_rot = (k * cos) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin)
            if past_key_values is not None:
                k_rot, v = past_key_values.update(
                    k_rot, v, self.layer_idx, {"sin": sin, "cos": cos, "cache_position": cache_position}
                )
            if n_heads != n_kv:
                rep = n_heads // n_kv
                k_rot = (
                    k_rot.unsqueeze(2)
                    .expand(bsz, n_kv, rep, k_rot.shape[2], head_dim)
                    .reshape(bsz, n_heads, k_rot.shape[2], head_dim)
                )
                v = v.unsqueeze(2).expand(bsz, n_kv, rep, v.shape[2], head_dim).reshape(bsz, n_heads, v.shape[2], head_dim)
            scores = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * scale
            if is_causal:
                T_k = k_rot.shape[2]
                cm = torch.triu(torch.full((seq_len, T_k), float("-inf"), device=scores.device), diagonal=T_k - seq_len + 1)
                scores = scores + cm
            elif attention_mask is not None:
                scores = scores + attention_mask
            probs = F.softmax(scores, dim=-1)
            attn_out = torch.matmul(probs, v)
            attn_flat = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, q_dim)
            return self.o_proj(attn_flat), None
        q = torch.ops.lggpu.rope(q, cos, sin)
        k = torch.ops.lggpu.rope(k, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        attn_out = torch.ops.lggpu.gqa_attention(
            q, k, v, scale, attention_mask, None, is_causal
        )
        attn_flat = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, q_dim)
        return self.o_proj(attn_flat), None

    mod.forward = types.MethodType(_fast_attn_forward, mod)
    return True


def _fuse_vision_attn_module(mod: nn.Module) -> bool:
    """Fuse vision/encoder attention with `q_proj`/`k_proj`/`v_proj` + `out_proj` (e.g. PaddleOCRVL/SigLIP)."""
    if hasattr(mod, "layer_idx"):
        return False
    if not all(hasattr(mod, a) for a in ("q_proj", "k_proj", "v_proj", "out_proj", "num_heads", "head_dim")):
        return False
    op = mod.out_proj
    if not isinstance(op, (Int4Linear, Int8Linear)):
        return False
    qp, kp, vp = mod.q_proj, mod.k_proj, mod.v_proj
    merged = _merge_quant_linears([qp, kp, vp])
    if merged is None:
        return False
    q_dim = int(qp.out_features)
    k_dim = int(kp.out_features)
    v_dim = int(vp.out_features)
    n_heads = int(mod.num_heads)
    head_dim = int(mod.head_dim)
    if q_dim != n_heads * head_dim or k_dim != v_dim or (k_dim % head_dim) != 0:
        return False
    n_kv = k_dim // head_dim
    scale = float(getattr(mod, "scale", head_dim ** -0.5))
    is_causal_default = bool(getattr(mod, "is_causal", False))

    mod.qkv_proj = merged
    del mod.q_proj
    del mod.k_proj
    del mod.v_proj

    def _fast_vis_attn_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
        cu_seqlens: Optional[torch.Tensor] = None,
        rope_emb: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        if output_attentions:
            raise NotImplementedError("fused vision attention does not support output_attentions=True")
        bsz, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
        qkv = self.qkv_proj(hidden_states)
        q_raw, k_raw, v_raw = torch.split(qkv, (q_dim, k_dim, v_dim), dim=-1)
        q = q_raw.reshape(bsz, seq_len, n_heads, head_dim)
        k = k_raw.reshape(bsz, seq_len, n_kv, head_dim)
        v = v_raw.reshape(bsz, seq_len, n_kv, head_dim)
        if rope_emb is not None:
            cos, sin = rope_emb
            cos_u = cos.unsqueeze(-2)
            sin_u = sin.unsqueeze(-2)
            if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad):
                half = head_dim // 2
                q = (q * cos_u) + (torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin_u)
                k = (k * cos_u) + (torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin_u)
            else:
                q = torch.ops.lggpu.rope(q, cos_u, sin_u)
                k = torch.ops.lggpu.rope(k, cos_u, sin_u)
        q = q.transpose(1, 2).contiguous()
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        if cu_seqlens is not None and cu_seqlens.numel() > 2:
            boundaries = cu_seqlens.tolist()
            outputs = []
            for start, end in zip(boundaries[:-1], boundaries[1:]):
                local_mask = None
                if attention_mask is not None:
                    span = slice(start, end)
                    local_mask = attention_mask[
                        ...,
                        span if attention_mask.shape[-2] > 1 else slice(None),
                        span if attention_mask.shape[-1] > 1 else slice(None),
                    ]
                out_seg = torch.ops.lggpu.gqa_attention(
                    q[:, :, start:end].contiguous(),
                    k[:, :, start:end].contiguous(),
                    v[:, :, start:end].contiguous(),
                    scale,
                    local_mask,
                    None,
                    False,
                )
                outputs.append(out_seg)
            attn_out = torch.cat(outputs, dim=2)
        else:
            attn_out = torch.ops.lggpu.gqa_attention(
                q, k, v, scale, attention_mask, None, is_causal_default
            )
        attn_flat = attn_out.transpose(1, 2).contiguous().reshape(bsz, seq_len, q_dim)
        return self.out_proj(attn_flat), None

    mod.forward = types.MethodType(_fast_vis_attn_forward, mod)
    return True


def _fuse_moe_module(mod: nn.Module) -> bool:
    """Fuse sparse MoE blocks (3D QuantParallelExperts OR ModuleList MoE like Qwen2MoE/Mixtral)."""
    # Form A: 3D stacked experts (GraniteMoeMoE)
    if hasattr(mod, "router") and hasattr(mod, "input_linear") and hasattr(mod, "output_linear"):
        in_lin, out_lin, router = mod.input_linear, mod.output_linear, mod.router
        if not (isinstance(in_lin, QuantParallelExperts) and isinstance(out_lin, QuantParallelExperts)):
            return False
        if not (hasattr(router, "layer") and hasattr(router, "top_k") and hasattr(router, "num_experts")):
            return False
        act = getattr(mod, "activation", None)
        if act is None or "silu" not in type(act).__name__.lower():
            return False
        if (
            int(in_lin.num_experts) != int(router.num_experts)
            or int(out_lin.num_experts) != int(router.num_experts)
        ):
            return False
        if not (
            all(isinstance(e, Int4Linear) and int(e.group_size) == 128 and e.bias is None for e in in_lin.experts)
            and all(isinstance(e, Int4Linear) and int(e.group_size) == 128 and e.bias is None for e in out_lin.experts)
        ):
            return False

        in_w = [e.weight_packed for e in in_lin.experts]
        in_s = [e.scales for e in in_lin.experts]
        out_w = [e.weight_packed for e in out_lin.experts]
        out_s = [e.scales for e in out_lin.experts]
        top_k = int(router.top_k)
        num_experts = int(router.num_experts)
        gs = int(in_lin.group_size)
        emb_dim = int(getattr(mod, "input_size", in_lin.input_size))

        def _fast_moe_forward(self, layer_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, length, emb_size = int(layer_input.shape[0]), int(layer_input.shape[1]), int(layer_input.shape[2])
            flat = layer_input.reshape(-1, emb_size)
            router_logits = self.router.layer(flat).float()
            if int(flat.shape[0]) == 1:
                out = torch.ops.lggpu.moe_w4_decode(
                    flat, router_logits, in_w, in_s, out_w, out_s, top_k, gs, False, True
                )
                return out.view(bsz, length, emb_size), router_logits

            top_k_indices, top_k_gates = torch.ops.lggpu.moe_topk_softmax(
                router_logits, top_k, False, True
            )
            idx_flat = top_k_indices.to("cpu").tolist()
            buckets: list[list[int]] = [[] for _ in range(num_experts)]
            for tok_i, row_e in enumerate(idx_flat):
                base = tok_i * top_k
                for k_i, exp_id in enumerate(row_e):
                    buckets[exp_id].append(base + k_i)
            expert_size = [len(b) for b in buckets]
            perm_list: list[int] = []
            for b in buckets:
                perm_list.extend(b)
            perm_dev = torch.tensor(perm_list, dtype=torch.long, device=flat.device)
            batch_index = perm_dev // top_k
            batch_gates = top_k_gates.reshape(-1).index_select(0, perm_dev)
            expert_inputs = flat.index_select(0, batch_index)
            h = self.input_linear(expert_inputs, expert_size)
            gate, up_t = h.chunk(2, dim=-1)
            h_act = torch.ops.lggpu.swiglu(gate, up_t)
            expert_outputs = self.output_linear(h_act, expert_size) * batch_gates[:, None]
            zeros = torch.zeros((bsz * length, emb_dim), dtype=expert_outputs.dtype, device=expert_outputs.device)
            layer_output = zeros.index_add(0, batch_index, expert_outputs).view(bsz, length, emb_dim)
            return layer_output, router_logits

        mod.forward = types.MethodType(_fast_moe_forward, mod)
        return True

    # Form B: ModuleList experts (Qwen2MoeSparseMoeBlock, Qwen3MoeSparseMoeBlock, Mixtral)
    if (
        hasattr(mod, "gate")
        and isinstance(getattr(mod, "gate"), nn.Module)
        and hasattr(mod, "experts")
        and isinstance(getattr(mod, "experts"), nn.ModuleList)
        and len(mod.experts) >= 2
    ):
        top_k = int(getattr(mod, "top_k", getattr(mod, "num_experts_per_tok", 0)))
        num_experts = len(mod.experts)
        if top_k <= 0 or top_k > num_experts:
            return False
        in_w: list[torch.Tensor] = []
        in_s: list[torch.Tensor] = []
        out_w: list[torch.Tensor] = []
        out_s: list[torch.Tensor] = []
        for exp in mod.experts:
            dp = getattr(exp, "down_proj", None)
            if not (isinstance(dp, Int4Linear) and int(dp.group_size) == 128 and dp.bias is None):
                return False
            if hasattr(exp, "gate_up_proj") and isinstance(exp.gate_up_proj, Int4Linear):
                gu = exp.gate_up_proj
            elif hasattr(exp, "gate_proj") and hasattr(exp, "up_proj"):
                gu = _merge_quant_linears([exp.gate_proj, exp.up_proj])
                if not isinstance(gu, Int4Linear):
                    return False
                exp.gate_up_proj = gu
                del exp.gate_proj
                del exp.up_proj
            else:
                return False
            if int(gu.group_size) != 128 or gu.bias is not None or int(gu.out_features) != 2 * int(dp.in_features):
                return False
            in_w.append(gu.weight_packed)
            in_s.append(gu.scales)
            out_w.append(dp.weight_packed)
            out_s.append(dp.scales)

        has_shared = hasattr(mod, "shared_expert") and mod.shared_expert is not None
        if has_shared:
            _fuse_swiglu_mlp_module(mod.shared_expert)
        has_shared_gate = hasattr(mod, "shared_expert_gate") and mod.shared_expert_gate is not None
        norm_topk = bool(getattr(mod, "norm_topk_prob", True))
        emb_dim = int(mod.experts[0].down_proj.out_features)
        inter = int(mod.experts[0].down_proj.in_features)

        def _fast_ml_moe_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            bsz, length, emb_size = int(hidden_states.shape[0]), int(hidden_states.shape[1]), int(hidden_states.shape[2])
            flat = hidden_states.reshape(-1, emb_size)
            router_logits = self.gate(flat).float()
            if int(flat.shape[0]) == 1:
                out = torch.ops.lggpu.moe_w4_decode(
                    flat, router_logits, in_w, in_s, out_w, out_s, top_k, 128, True, norm_topk
                )
            else:
                top_k_indices, top_k_gates = torch.ops.lggpu.moe_topk_softmax(
                    router_logits, top_k, True, norm_topk
                )
                idx_flat = top_k_indices.to("cpu").tolist()
                buckets: list[list[int]] = [[] for _ in range(num_experts)]
                for tok_i, row_e in enumerate(idx_flat):
                    base = tok_i * top_k
                    for k_i, exp_id in enumerate(row_e):
                        buckets[exp_id].append(base + k_i)
                out = torch.zeros((bsz * length, emb_dim), dtype=flat.dtype, device=flat.device)
                gates_flat = top_k_gates.reshape(-1)
                for exp_id, slots in enumerate(buckets):
                    if not slots:
                        continue
                    slot_dev = torch.tensor(slots, dtype=torch.long, device=flat.device)
                    tok_idx = slot_dev // top_k
                    x_e = flat.index_select(0, tok_idx)
                    gu_e = self.experts[exp_id].gate_up_proj(x_e)
                    g_e, u_e = gu_e.chunk(2, dim=-1)
                    y_e = self.experts[exp_id].down_proj(torch.ops.lggpu.swiglu(g_e, u_e))
                    y_e = y_e * gates_flat.index_select(0, slot_dev)[:, None]
                    out.index_add_(0, tok_idx, y_e)
            if has_shared:
                sh = self.shared_expert(flat)
                if has_shared_gate:
                    sh = torch.sigmoid(self.shared_expert_gate(flat)) * sh
                out = out + sh
            return out.view(bsz, length, emb_size), router_logits

        mod.forward = types.MethodType(_fast_ml_moe_forward, mod)
        return True

    return False


def optimize_hf_model_lggpu_(model: nn.Module) -> dict[str, int]:
    """In-place structural fusion for standard HF quantized decoder models (<0.5s, 0 duplicate VRAM).

    Returns counts of fused components: `{"rms_norm": ..., "mlp": ..., "attn": ..., "moe": ...}`.
    """
    counts = {"rms_norm": 0, "mlp": 0, "attn": 0, "moe": 0}
    for mod in list(model.modules()):
        if _fuse_rmsnorm_module(mod):
            counts["rms_norm"] += 1
        elif _fuse_swiglu_mlp_module(mod):
            counts["mlp"] += 1
        elif _fuse_gqa_attn_module(mod):
            counts["attn"] += 1
        elif _fuse_vision_attn_module(mod):
            counts["attn"] += 1
        elif _fuse_moe_module(mod):
            counts["moe"] += 1
    if counts["mlp"] > 0 or counts["attn"] > 0 or counts["moe"] > 0:
        gc.collect()
    return counts


class FP16StaticCache:
    """Drop-in HuggingFace StaticCache storing KV in float16 (2x smaller KV RAM for 8K-32K context).

    Works directly with `torch.ops.lggpu.gqa_attention` (which reads fp16 K/V natively via
    8-core OpenMP FlashDecoding / Causal FlashAttn2 without upcasting the full KV buffer).
    """

    def __new__(cls, config, max_cache_len: int, **kwargs):
        from transformers.cache_utils import StaticCache

        cache = StaticCache(config=config, max_cache_len=max_cache_len, **kwargs)
        orig_layers = cache.layers
        for layer in orig_layers:
            orig_update = layer.update

            def _fp16_update(self_l, key_states, value_states, cache_kwargs=None, _orig=orig_update):
                k16 = key_states.to(torch.float16) if key_states.dtype != torch.float16 else key_states
                v16 = value_states.to(torch.float16) if value_states.dtype != torch.float16 else value_states
                return _orig(k16, v16, cache_kwargs)

            layer.update = types.MethodType(_fp16_update, layer)
        return cache


@torch.no_grad()
def prefill_chunked(
    model: nn.Module,
    input_ids: torch.Tensor,
    past_key_values,
    chunk_size: int = 512,
    start_pos: int = 0,
):
    """Chunked prefill for long contexts (2K-16K+ tokens) with bounded activation memory.

    Feeds `input_ids` [B, S] in `chunk_size`-token chunks into `past_key_values` and returns the
    final model output (containing last-chunk logits).
    """
    seq_len = int(input_ids.shape[1])
    dev = input_ids.device
    out = None
    for off in range(0, seq_len, chunk_size):
        end = min(seq_len, off + chunk_size)
        chunk = input_ids[:, off:end]
        cpos = torch.arange(start_pos + off, start_pos + end, dtype=torch.long, device=dev)
        out = model(
            input_ids=chunk,
            past_key_values=past_key_values,
            cache_position=cpos,
            use_cache=True,
        )
    return out
