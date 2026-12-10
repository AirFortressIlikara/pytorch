"""Generic streaming safetensors loader with on-the-fly W4A32 / INT8 quantization for LG200.

Loads ANY HuggingFace `nn.Module` (single-file or sharded `*.safetensors`) directly into
LG200's 2 GB BIOS VRAM weight pool + host fp16 embeddings without ever materializing full
fp32/bf16 weights in host RAM. Zero model-specific conversion scripts required.
"""

from __future__ import annotations

import gc
import json
import os
from typing import Iterable

import torch
import torch.nn as nn

from .quant import HostFP16Embedding, Int4Linear, Int8Conv2d, Int8Linear, QuantParallelExperts


def _resolve_safetensors_files(model_dir_or_files: str | os.PathLike | Iterable[str]) -> list[str]:
    if isinstance(model_dir_or_files, (str, os.PathLike)):
        p = str(model_dir_or_files)
        if os.path.isfile(p):
            return [p]
        idx_path = os.path.join(p, "model.safetensors.index.json")
        if os.path.isfile(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            shards = sorted(set(idx["weight_map"].values()))
            return [os.path.join(p, s) for s in shards]
        single = os.path.join(p, "model.safetensors")
        if os.path.isfile(single):
            return [single]
        found = sorted(
            os.path.join(p, fn) for fn in os.listdir(p) if fn.endswith(".safetensors")
        )
        if not found:
            raise FileNotFoundError(f"No .safetensors files found in {p}")
        return found
    return [str(x) for x in model_dir_or_files]


def _get_parent_and_attr(root: nn.Module, dotted_mod: str) -> tuple[nn.Module, str]:
    parts = dotted_mod.split(".")
    cur = root
    for p in parts[:-1]:
        cur = getattr(cur, p)
    return cur, parts[-1]


def _make_quant_linear(
    w_f32: torch.Tensor,
    bias: torch.Tensor | None,
    quant: str,
    group_size: int,
    device: str | torch.device,
) -> nn.Module:
    in_f = int(w_f32.shape[1])
    if quant == "int4" and (in_f % group_size) == 0:
        mod: nn.Module = Int4Linear(w_f32, bias, group_size=group_size)
    else:
        mod = Int8Linear(w_f32, bias)
    return mod.to(device)


def load_safetensors_quantized_(
    model: nn.Module,
    model_dir_or_files: str | os.PathLike | Iterable[str],
    quant: str = "int4",
    group_size: int = 128,
    device: str | torch.device = "lggpu",
    host_fp16_embed: bool = True,
    min_in_features: int = 256,
    skip_names: tuple[str, ...] = (),
    quantize_conv: bool = False,
) -> dict[str, int]:
    """Stream `.safetensors` weights into `model` (even if instantiated on `meta` device).

    Quantizes `nn.Linear` / HF `Conv1D` layers one tensor at a time on CPU and transfers only
    the packed quantized weights to `device`, keeping peak RAM bounded on 6 GB UMA boards.
    Handles tied `lm_head.weight` <-> `embed_tokens.weight` automatically.
    """
    from safetensors import safe_open

    files = _resolve_safetensors_files(model_dir_or_files)
    mod_map: dict[str, nn.Module] = dict(model.named_modules())

    # Collect all keys across shards so we know up front which modules have biases or tied weights
    file_keys: list[tuple[str, set[str]]] = []
    all_keys: set[str] = set()
    for fp in files:
        with safe_open(fp, framework="pt", device="cpu") as sf:
            ks = set(sf.keys())
            file_keys.append((fp, ks))
            all_keys.update(ks)

    # Detect tied output projection (lm_head, Whisper proj_out, etc.) absent from safetensors
    tied_lm_head_name: str | None = None
    embed_key_for_tie: str | None = None
    cfg = getattr(model, "config", None)
    if hasattr(model, "get_output_embeddings") and hasattr(model, "get_input_embeddings"):
        try:
            out_emb = model.get_output_embeddings()
            in_emb = model.get_input_embeddings()
        except Exception:
            out_emb, in_emb = None, None
        if out_emb is not None and in_emb is not None and out_emb is not in_emb:
            out_name = next((n for n, m in mod_map.items() if m is out_emb), None)
            in_name = next((n for n, m in mod_map.items() if m is in_emb), None)
            if (
                out_name
                and in_name
                and f"{out_name}.weight" not in all_keys
                and f"{in_name}.weight" in all_keys
            ):
                tied_lm_head_name = out_name
                embed_key_for_tie = f"{in_name}.weight"
    if (
        tied_lm_head_name is None
        and getattr(cfg, "tie_word_embeddings", False)
        and "lm_head" in mod_map
        and "lm_head.weight" not in all_keys
    ):
        tied_lm_head_name = "lm_head"
        for cand in ("model.embed_tokens.weight", "transformer.wte.weight", "embed_tokens.weight"):
            if cand in all_keys:
                embed_key_for_tie = cand
                break

    deferred_biases: dict[str, torch.Tensor] = {}
    quantized_modules: dict[str, nn.Module] = {}
    stats = {"quant_linear": 0, "host_embed": 0, "other_tensors": 0}

    def _bind_tied_output_head(raw_embed_weight: torch.Tensor) -> None:
        if tied_lm_head_name is None or tied_lm_head_name in quantized_modules:
            return
        lm_mod = mod_map.get(tied_lm_head_name)
        lm_bias = deferred_biases.pop(tied_lm_head_name, None)
        if isinstance(lm_mod, nn.Linear) and lm_mod.in_features >= min_in_features:
            q_lm = _make_quant_linear(
                raw_embed_weight.to(torch.float32), lm_bias, quant, group_size, device
            )
            p_lm, a_lm = _get_parent_and_attr(model, tied_lm_head_name)
            setattr(p_lm, a_lm, q_lm)
            mod_map[tied_lm_head_name] = q_lm
            quantized_modules[tied_lm_head_name] = q_lm
            stats["quant_linear"] += 1
        elif isinstance(lm_mod, nn.Linear):
            lm_mod._parameters["weight"] = nn.Parameter(
                raw_embed_weight.to(torch.float32).contiguous().to(device), requires_grad=False
            )
            if lm_bias is not None:
                lm_mod._parameters["bias"] = nn.Parameter(lm_bias.to(device), requires_grad=False)
            stats["other_tensors"] += 1

    for fp, ks in file_keys:
        with safe_open(fp, framework="pt", device="cpu") as sf:
            for key in sorted(ks):
                if "." not in key:
                    mod_name, attr = "", key
                else:
                    mod_name, attr = key.rsplit(".", 1)

                target_mod = mod_map.get(mod_name)
                if target_mod is None:
                    continue

                is_skipped = any(s in mod_name for s in skip_names)

                # Case 1: Large Embedding -> HostFP16Embedding (0 MiB device GTT)
                if (
                    attr == "weight"
                    and isinstance(target_mod, nn.Embedding)
                    and host_fp16_embed
                    and not is_skipped
                ):
                    raw = sf.get_tensor(key)
                    emb = HostFP16Embedding(
                        raw, out_device=device, padding_idx=target_mod.padding_idx
                    )
                    parent, child_attr = _get_parent_and_attr(model, mod_name)
                    setattr(parent, child_attr, emb)
                    mod_map[mod_name] = emb
                    stats["host_embed"] += 1

                    # If output head (lm_head / proj_out) is tied to this embedding, quantize now
                    if key == embed_key_for_tie:
                        _bind_tied_output_head(raw)
                    del raw
                    continue

                # Case 2: Target Linear / HF Conv1D weight -> stream quantize directly to device
                cls_name = type(target_mod).__name__
                is_linear = isinstance(target_mod, nn.Linear) and target_mod.in_features >= min_in_features
                is_conv1d = (
                    cls_name == "Conv1D"
                    and hasattr(target_mod, "weight")
                    and target_mod.weight.dim() == 2
                    and int(target_mod.weight.shape[0]) >= min_in_features
                )
                if (is_linear or is_conv1d) and not is_skipped:
                    if attr == "bias":
                        b = sf.get_tensor(key).to(torch.float32).contiguous()
                        if mod_name in quantized_modules:
                            qm = quantized_modules[mod_name]
                            qm.register_buffer("bias", b.to(device))
                        else:
                            deferred_biases[mod_name] = b
                        continue
                    if attr == "weight":
                        raw = sf.get_tensor(key).to(torch.float32)
                        if is_conv1d:
                            raw = raw.t().contiguous()
                        b = deferred_biases.pop(mod_name, None)
                        qm = _make_quant_linear(raw, b, quant, group_size, device)
                        parent, child_attr = _get_parent_and_attr(model, mod_name)
                        setattr(parent, child_attr, qm)
                        mod_map[mod_name] = qm
                        quantized_modules[mod_name] = qm
                        stats["quant_linear"] += 1
                        del raw
                        continue

                # Case 2b: 3D stacked MoE experts (e.g. GraniteMoeParallelExperts [E, out, in])
                if (
                    attr == "weight"
                    and not is_skipped
                    and hasattr(target_mod, "num_experts")
                    and hasattr(target_mod, "weight")
                    and isinstance(target_mod.weight, torch.Tensor)
                    and target_mod.weight.dim() == 3
                    and int(target_mod.weight.shape[2]) >= min_in_features
                ):
                    raw3 = sf.get_tensor(key)
                    qpe = QuantParallelExperts(raw3, quant=quant, group_size=group_size, device=device)
                    parent, child_attr = _get_parent_and_attr(model, mod_name)
                    setattr(parent, child_attr, qpe)
                    mod_map[mod_name] = qpe
                    quantized_modules[mod_name] = qpe
                    stats["quant_linear"] += qpe.num_experts
                    del raw3
                    continue

                # Case 2c: Standard Conv2d -> Int8Conv2d (4x smaller GTT for Diffusion UNet / CNNs)
                if (
                    quantize_conv
                    and not is_skipped
                    and isinstance(target_mod, nn.Conv2d)
                    and target_mod.groups == 1
                    and target_mod.dilation == (1, 1)
                    and target_mod.out_channels >= 64
                    and (target_mod.in_channels * target_mod.kernel_size[0] * target_mod.kernel_size[1]) >= 128
                ):
                    if attr == "bias":
                        b = sf.get_tensor(key).to(torch.float32).contiguous()
                        if mod_name in quantized_modules:
                            quantized_modules[mod_name].register_buffer("bias", b.to(device))
                        else:
                            deferred_biases[mod_name] = b
                        continue
                    if attr == "weight":
                        raw = sf.get_tensor(key).to(torch.float32)
                        b = deferred_biases.pop(mod_name, None)
                        qc = Int8Conv2d(raw, b, stride=target_mod.stride, padding=target_mod.padding).to(device)
                        parent, child_attr = _get_parent_and_attr(model, mod_name)
                        setattr(parent, child_attr, qc)
                        mod_map[mod_name] = qc
                        quantized_modules[mod_name] = qc
                        stats["quant_linear"] += 1
                        del raw
                        continue

                # Case 3: Norms, biases, small linears, convs, device embeddings -> fp32 on device
                raw_t = sf.get_tensor(key)
                t = raw_t.to(torch.float32).contiguous().to(device)
                if attr in target_mod._parameters:
                    target_mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
                elif attr in target_mod._buffers:
                    target_mod._buffers[attr] = t
                stats["other_tensors"] += 1
                if key == embed_key_for_tie:
                    _bind_tied_output_head(raw_t)
                del raw_t

    # Materialize any remaining non-persistent meta buffers (e.g. rotary_emb.inv_freq, position_ids)
    _materialize_meta_buffers_(model, cfg, device)

    gc.collect()
    return stats


def _materialize_meta_buffers_(model: nn.Module, cfg, device: str | torch.device) -> None:
    """Materialize non-persistent meta buffers (inv_freq, position_ids, bucket_coords, etc.)."""
    cand_cfgs = []
    for c in (
        cfg,
        getattr(cfg, "text_config", None),
        getattr(cfg, "vision_config", None),
        getattr(cfg, "encoder", None),
        getattr(cfg, "decoder", None),
    ):
        if c is not None and c not in cand_cfgs:
            cand_cfgs.append(c)

    for mod_name, mod in list(model.named_modules()):
        meta_bufs = [
            (bname, buf)
            for bname, buf in mod._buffers.items()
            if buf is not None and buf.is_meta
        ]
        if not meta_bufs:
            continue
        mod_cfgs = []
        mc = getattr(mod, "config", None)
        if mc is not None:
            mod_cfgs.append(mc)
        mod_cfgs.extend(c for c in cand_cfgs if c not in mod_cfgs)

        # Case A: Leaf buffer-only module (e.g. LlamaRotaryEmbedding, Qwen2RotaryEmbedding, GraniteMoeRotaryEmbedding)
        if len(list(mod.parameters())) == 0:
            replaced = False
            # Some rotary modules take (dim, theta) rather than (config) -- e.g. SigLIP's
            # `SigLIPRotaryEmbedding(dim, theta)`. Passing a config raises TypeError, and when
            # every attempt is swallowed the buffer used to be silently zero-filled below,
            # which turns RoPE into a no-op while the model still produces fluent output.
            errors = []
            for c in mod_cfgs:
                try:
                    fresh = type(mod)(c).to(device)
                    if mod_name:
                        parent, child_attr = _get_parent_and_attr(model, mod_name)
                        setattr(parent, child_attr, fresh)
                    replaced = True
                    break
                except Exception as e:
                    errors.append(f"{type(mod).__name__}(config): {type(e).__name__}: {e}")
            if replaced:
                continue
            # Config-less constructors: rebuild from the module's own scalar attributes.
            try:
                kwargs = {
                    k: v for k, v in vars(mod).items()
                    if isinstance(v, (int, float)) and k in ("dim", "theta", "base")
                }
                fresh = type(mod)(**kwargs).to(device)
                for bname, buf in meta_bufs:
                    fb = fresh._buffers.get(bname)
                    if fb is not None and not fb.is_meta and fb.shape == buf.shape:
                        mod._buffers[bname] = fb.to(device)
                replaced = True
                continue
            except Exception as e:
                errors.append(f"{type(mod).__name__}(**attrs): {type(e).__name__}: {e}")
            raise RuntimeError(
                f"cannot materialize meta buffers of {mod_name or type(mod).__name__}; "
                f"refusing to zero-fill (zero inv_freq makes RoPE a no-op): " + " | ".join(errors)
            )

        # Case B: Module with parameters (e.g. CLIPTextEmbeddings, Idefics3VisionEmbeddings)
        remaining = []
        for bname, buf in meta_bufs:
            if bname == "position_ids" and buf.dtype in (torch.int64, torch.int32):
                mod._buffers[bname] = torch.arange(
                    buf.numel(), dtype=buf.dtype, device=device
                ).reshape(buf.shape)
            else:
                remaining.append((bname, buf))
        if not remaining:
            continue

        n_params = sum(p.numel() for p in mod.parameters())
        if n_params <= (16 << 20):
            fresh = None
            for c in mod_cfgs:
                try:
                    fresh = type(mod)(c)
                    break
                except Exception:
                    pass
            if fresh is not None:
                for bname, buf in list(remaining):
                    fb = fresh._buffers.get(bname)
                    if fb is not None and not fb.is_meta and fb.shape == buf.shape:
                        mod._buffers[bname] = fb.to(device)
                        remaining = [(bn, bf) for bn, bf in remaining if bn != bname]
                del fresh

        for bname, buf in remaining:
            raise RuntimeError(
                f"cannot materialize meta buffer {mod_name}.{bname} "
                f"shape={tuple(buf.shape)}; refusing to zero-fill"
            )


def compile_lggpu_model_(model: nn.Module, dynamic: bool = True, structural: bool = True) -> nn.Module:
    """Optimize a HuggingFace or PyTorch model for LG200.

    When `structural=True` (default), first attempts zero-wait duck-typed structural fusion
    (`optimize_hf_model_lggpu_`): merges sibling `q/k/v` & `gate/up` into single-copy quantized
    projections (saving ~450 MiB VRAM on 1.5B, ~700 MiB on 3B) and wires fused RMSNorm / RoPE /
    GQA / SwiGLU in <0.5s with zero 28-layer Dynamo cold-start wait. Falls back transparently to
    per-layer `torch.compile(..., backend='lggpu')` for non-decoder architectures (GPT2, ViT, BERT).
    """
    if structural:
        # fast_hf is an application-layer helper kept in tools/lggpu/, not in the
        # torch package, so it is optional: without it the per-layer compile
        # below is the only path.
        try:
            from .fast_hf import optimize_hf_model_lggpu_
        except ImportError:
            optimize_hf_model_lggpu_ = None
        if optimize_hf_model_lggpu_ is not None:
            counts = optimize_hf_model_lggpu_(model)
            if counts["attn"] > 0 or counts["mlp"] > 0:
                return model
    try:
        import torch._dynamo as _dynamo

        if _dynamo.config.cache_size_limit < 256:
            _dynamo.config.cache_size_limit = 256
        if getattr(_dynamo.config, "accumulated_cache_size_limit", 0) < 512:
            _dynamo.config.accumulated_cache_size_limit = 512
    except Exception:
        pass
    layer_paths = (
        ("model", "layers"),
        ("transformer", "h"),
        ("encoder", "layer"),
        ("vit", "encoder", "layer"),
        ("layers",),
    )
    for path in layer_paths:
        cur: object = model
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if isinstance(cur, nn.ModuleList) and len(cur) > 0:
            for i in range(len(cur)):
                cur[i] = torch.compile(cur[i], backend="lggpu", dynamic=dynamic)
            # Also compile final norm if present (avoids 5-op eager RMSNorm fallback)
            for norm_path in (("model", "norm"), ("transformer", "ln_f"), ("norm",)):
                p: object = model
                for attr in norm_path[:-1]:
                    p = getattr(p, attr, None)
                    if p is None:
                        break
                if p is not None and hasattr(p, norm_path[-1]):
                    nm = getattr(p, norm_path[-1])
                    if isinstance(nm, nn.Module):
                        setattr(p, norm_path[-1], torch.compile(nm, backend="lggpu", dynamic=dynamic))
                    break
            return model
    return torch.compile(model, backend="lggpu", dynamic=dynamic)


def save_quantized_cache(model: nn.Module, cache_path: str | os.PathLike) -> None:
    """Save a quantized `model` (Int4Linear / Int8Linear / HostFP16Embedding + fp32 params) to 1 safetensors file."""
    from safetensors.torch import save_file

    spec: dict[str, dict] = {}
    tensors: dict[str, torch.Tensor] = {}
    covered_mods: set[str] = set()

    for mod_name, mod in model.named_modules():
        if isinstance(mod, QuantParallelExperts):
            covered_mods.add(mod_name)
            for i in range(mod.num_experts):
                covered_mods.add(f"{mod_name}.experts.{i}")
            is_i4 = isinstance(mod.experts[0], Int4Linear)
            spec[mod_name] = {
                "type": "parallel_experts_int4" if is_i4 else "parallel_experts_int8",
                "num_experts": mod.num_experts,
                "group_size": int(mod.group_size),
            }
            if is_i4:
                tensors[f"{mod_name}.weight_packed"] = torch.stack(
                    [e.weight_packed.detach().cpu() for e in mod.experts], dim=0
                ).contiguous()
                tensors[f"{mod_name}.scales"] = torch.stack(
                    [e.scales.detach().cpu() for e in mod.experts], dim=0
                ).contiguous()
            else:
                tensors[f"{mod_name}.weight"] = torch.stack(
                    [e.weight.detach().cpu() for e in mod.experts], dim=0
                ).contiguous()
                tensors[f"{mod_name}.scale"] = torch.stack(
                    [e.scale.detach().cpu() for e in mod.experts], dim=0
                ).contiguous()
        elif isinstance(mod, Int4Linear):
            if mod_name in covered_mods:
                continue
            covered_mods.add(mod_name)
            spec[mod_name] = {
                "type": "int4",
                "group_size": int(mod.group_size),
                "has_bias": mod.bias is not None,
            }
            tensors[f"{mod_name}.weight_packed"] = mod.weight_packed.detach().cpu()
            tensors[f"{mod_name}.scales"] = mod.scales.detach().cpu()
            if mod.bias is not None:
                tensors[f"{mod_name}.bias"] = mod.bias.detach().cpu()
        elif isinstance(mod, Int8Linear):
            if mod_name in covered_mods:
                continue
            covered_mods.add(mod_name)
            spec[mod_name] = {
                "type": "int8",
                "has_bias": mod.bias is not None,
            }
            tensors[f"{mod_name}.weight"] = mod.weight.detach().cpu()
            tensors[f"{mod_name}.scale"] = mod.scale.detach().cpu()
            if mod.bias is not None:
                tensors[f"{mod_name}.bias"] = mod.bias.detach().cpu()
        elif isinstance(mod, Int8Conv2d):
            if mod_name in covered_mods:
                continue
            covered_mods.add(mod_name)
            spec[mod_name] = {
                "type": "int8_conv",
                "has_bias": mod.bias is not None,
                "stride": [int(mod.stride[0]), int(mod.stride[1])],
                "padding": [int(mod.padding[0]), int(mod.padding[1])],
            }
            tensors[f"{mod_name}.weight"] = mod.weight.detach().cpu()
            tensors[f"{mod_name}.scale"] = mod.scale.detach().cpu()
            if mod.bias is not None:
                tensors[f"{mod_name}.bias"] = mod.bias.detach().cpu()
        elif isinstance(mod, HostFP16Embedding):
            covered_mods.add(mod_name)
            spec[mod_name] = {
                "type": "host_fp16_embed",
                "padding_idx": mod.padding_idx,
            }
            tensors[f"{mod_name}.weight"] = mod.weight.detach().cpu()

    for pname, p in model.named_parameters():
        mod_name = pname.rsplit(".", 1)[0] if "." in pname else ""
        if mod_name not in covered_mods and not p.is_meta:
            tensors[pname] = p.detach().cpu()
    for bname, b in model.named_buffers():
        mod_name = bname.rsplit(".", 1)[0] if "." in bname else ""
        if mod_name not in covered_mods and not b.is_meta:
            tensors[bname] = b.detach().cpu()

    os.makedirs(os.path.dirname(os.path.abspath(str(cache_path))), exist_ok=True)
    tmp_path = str(cache_path) + ".tmp"
    save_file(tensors, tmp_path, metadata={"lggpu_spec": json.dumps(spec, separators=(",", ":"))})
    os.replace(tmp_path, str(cache_path))


def load_quantized_cache_(
    model: nn.Module,
    cache_path: str | os.PathLike,
    device: str | torch.device = "lggpu",
) -> dict[str, int]:
    """Fast-load a pre-quantized `.safetensors` cache into a `meta`-initialized `model` (~2s vs ~60s)."""
    from safetensors import safe_open

    mod_map: dict[str, nn.Module] = dict(model.named_modules())
    cfg = getattr(model, "config", None)
    stats = {"quant_linear": 0, "host_embed": 0, "other_tensors": 0}

    with safe_open(str(cache_path), framework="pt", device="cpu") as sf:
        md = sf.metadata() or {}
        if "lggpu_spec" not in md:
            raise ValueError(f"{cache_path} is missing lggpu_spec metadata")
        spec: dict[str, dict] = json.loads(md["lggpu_spec"])
        consumed: set[str] = set()

        for mod_name, info in spec.items():
            if mod_name not in mod_map:
                continue
            parent, attr = _get_parent_and_attr(model, mod_name)
            t = info["type"]
            if t == "int4":
                wp = sf.get_tensor(f"{mod_name}.weight_packed").to(device)
                sc = sf.get_tensor(f"{mod_name}.scales").to(device)
                consumed.update((f"{mod_name}.weight_packed", f"{mod_name}.scales"))
                b = None
                if info.get("has_bias"):
                    b = sf.get_tensor(f"{mod_name}.bias").to(device)
                    consumed.add(f"{mod_name}.bias")
                qm = Int4Linear.from_packed(wp, sc, b, group_size=int(info["group_size"]))
                setattr(parent, attr, qm)
                mod_map[mod_name] = qm
                stats["quant_linear"] += 1
            elif t == "int8":
                wi = sf.get_tensor(f"{mod_name}.weight").to(device)
                sc = sf.get_tensor(f"{mod_name}.scale").to(device)
                consumed.update((f"{mod_name}.weight", f"{mod_name}.scale"))
                b = None
                if info.get("has_bias"):
                    b = sf.get_tensor(f"{mod_name}.bias").to(device)
                    consumed.add(f"{mod_name}.bias")
                qm = Int8Linear.from_quantized(wi, sc, b)
                setattr(parent, attr, qm)
                mod_map[mod_name] = qm
                stats["quant_linear"] += 1
            elif t == "int8_conv":
                wi = sf.get_tensor(f"{mod_name}.weight").to(device)
                sc = sf.get_tensor(f"{mod_name}.scale").to(device)
                consumed.update((f"{mod_name}.weight", f"{mod_name}.scale"))
                b = None
                if info.get("has_bias"):
                    b = sf.get_tensor(f"{mod_name}.bias").to(device)
                    consumed.add(f"{mod_name}.bias")
                qm = Int8Conv2d.from_quantized(
                    wi,
                    sc,
                    b,
                    stride=tuple(info.get("stride", (1, 1))),
                    padding=tuple(info.get("padding", (0, 0))),
                )
                setattr(parent, attr, qm)
                mod_map[mod_name] = qm
                stats["quant_linear"] += 1
            elif t == "parallel_experts_int4":
                wp3 = sf.get_tensor(f"{mod_name}.weight_packed")
                sc3 = sf.get_tensor(f"{mod_name}.scales")
                consumed.update((f"{mod_name}.weight_packed", f"{mod_name}.scales"))
                gs = int(info["group_size"])
                exps = [
                    Int4Linear.from_packed(
                        wp3[i].contiguous().to(device), sc3[i].contiguous().to(device), None, group_size=gs
                    )
                    for i in range(int(info["num_experts"]))
                ]
                qpe = QuantParallelExperts.from_experts(exps, quant="int4", group_size=gs)
                setattr(parent, attr, qpe)
                mod_map[mod_name] = qpe
                stats["quant_linear"] += qpe.num_experts
            elif t == "parallel_experts_int8":
                wi3 = sf.get_tensor(f"{mod_name}.weight")
                sc3 = sf.get_tensor(f"{mod_name}.scale")
                consumed.update((f"{mod_name}.weight", f"{mod_name}.scale"))
                exps = [
                    Int8Linear.from_quantized(
                        wi3[i].contiguous().to(device), sc3[i].contiguous().to(device), None
                    )
                    for i in range(int(info["num_experts"]))
                ]
                qpe = QuantParallelExperts.from_experts(exps, quant="int8")
                setattr(parent, attr, qpe)
                mod_map[mod_name] = qpe
                stats["quant_linear"] += qpe.num_experts
            elif t == "host_fp16_embed":
                w = sf.get_tensor(f"{mod_name}.weight")
                consumed.add(f"{mod_name}.weight")
                emb = HostFP16Embedding(w, out_device=device, padding_idx=info.get("padding_idx"))
                setattr(parent, attr, emb)
                mod_map[mod_name] = emb
                stats["host_embed"] += 1

        for key in sf.keys():
            if key in consumed:
                continue
            mod_name, attr = key.rsplit(".", 1) if "." in key else ("", key)
            target_mod = mod_map.get(mod_name)
            if target_mod is None:
                continue
            val = sf.get_tensor(key).to(device)
            if attr in target_mod._parameters:
                target_mod._parameters[attr] = nn.Parameter(val, requires_grad=False)
            elif attr in target_mod._buffers:
                target_mod._buffers[attr] = val
            stats["other_tensors"] += 1

    # Materialize any non-persistent meta buffers (e.g. rotary_emb.inv_freq, position_ids)
    _materialize_meta_buffers_(model, cfg, device)

    gc.collect()
    return stats


def place_and_pack_model_(
    model: nn.Module,
    device: str | torch.device = "lggpu",
    pack_in_place: bool = True,
    merge_projections: bool = True,
    gtt_limit_mb: int = 2680,
) -> dict[str, int]:
    """Place a loaded/quantized model onto LG200 (VRAM first, then GTT up to cap, tail on CPU)."""
    from . import gtt_bytes, pack_in_place_, vram_state
    from .quant import merge_quant_linears

    target = torch.device(device)
    if target.type == "cpu":
        return {"vram_or_gtt": 0, "cpu_tail": 0, "failed": 0}

    if merge_projections:
        for mod in model.modules():
            if (
                not hasattr(mod, "qkv_proj")
                and all(hasattr(mod, a) for a in ("q_proj", "k_proj", "v_proj"))
                and all(isinstance(getattr(mod, a), (Int4Linear, Int8Linear)) for a in ("q_proj", "k_proj", "v_proj"))
            ):
                merged = merge_quant_linears([mod.q_proj, mod.k_proj, mod.v_proj])
                if merged is not None:
                    mod.qkv_proj = merged
                    del mod.q_proj, mod.k_proj, mod.v_proj
            if (
                not hasattr(mod, "gate_up_proj")
                and hasattr(mod, "gate_proj")
                and hasattr(mod, "up_proj")
                and isinstance(mod.gate_proj, (Int4Linear, Int8Linear))
                and isinstance(mod.up_proj, (Int4Linear, Int8Linear))
            ):
                merged = merge_quant_linears([mod.gate_proj, mod.up_proj])
                if merged is not None:
                    mod.gate_up_proj = merged
                    del mod.gate_proj, mod.up_proj
        gc.collect()

    limit_bytes = int(gtt_limit_mb) << 20
    stats = {"gpu": 0, "cpu": 0, "packed": 0}
    vram_full = False

    def _move_mod(m: nn.Module, w_tensor_name: str, is_i4: bool):
        nonlocal vram_full
        wt = getattr(m, w_tensor_name)
        w_bytes = wt.numel() * wt.element_size()
        _, v_used, _, _ = vram_state()
        gtt_now = gtt_bytes()
        if wt.device.type != "cpu":
            stats["gpu"] += 1
            should_pack = pack_in_place and (is_i4 or int(wt.shape[0]) >= 64)
            if should_pack:
                try:
                    if is_i4:
                        pack_in_place_(wt, m.scales)
                    else:
                        pack_in_place_(wt)
                    stats["packed"] += 1
                except Exception:
                    pass
            return

        # Hard GTT headroom guard: even when aiming for VRAM, m.to(target) briefly
        # buffers the weight in GTT before pack_in_place_ swaps it into VRAM.
        can_try_vram = (not vram_full) and (gtt_now + w_bytes <= limit_bytes or v_used + w_bytes <= (1920 << 20))
        can_fit_gtt = (gtt_now + w_bytes) <= limit_bytes
        if can_try_vram or can_fit_gtt:
            m.to(target)
            wt = getattr(m, w_tensor_name)
            should_pack = pack_in_place and wt.device.type != "cpu" and (is_i4 or int(wt.shape[0]) >= 64)
            if should_pack:
                try:
                    if is_i4:
                        pack_in_place_(wt, m.scales)
                    else:
                        pack_in_place_(wt)
                    stats["packed"] += 1
                except Exception:
                    pass
            _, v_after, _, _ = vram_state()
            if not vram_full and v_after <= v_used:
                vram_full = True
            # If VRAM couldn't take it and GTT exceeded the safety limit, move cleanly back to CPU.
            if v_after <= v_used and gtt_bytes() > limit_bytes:
                m.to("cpu")
                stats["cpu"] += 1
                return
            stats["gpu"] += 1
        else:
            stats["cpu"] += 1

    quant_mods = set()
    for _, m in model.named_modules():
        if isinstance(m, HostFP16Embedding):
            m._out_device = target
            continue
        if isinstance(m, Int4Linear):
            quant_mods.add(m)
            _move_mod(m, "weight_packed", True)
        elif isinstance(m, Int8Linear):
            quant_mods.add(m)
            _move_mod(m, "weight", False)

    # Move remaining small fp32/norm parameters and buffers to device.
    for _, m in model.named_modules():
        if isinstance(m, HostFP16Embedding) or m in quant_mods:
            continue
        for pname, p in list(m._parameters.items()):
            if p is not None and not p.is_meta and p.device != target:
                m._parameters[pname] = nn.Parameter(p.detach().to(target), requires_grad=False)
        for bname, b in list(m._buffers.items()):
            if b is not None and not b.is_meta and b.device != target:
                m._buffers[bname] = b.detach().to(target)
    gc.collect()
    return stats


def from_pretrained_lggpu(
    model_cls,
    model_dir: str | os.PathLike,
    quant: str = "int4",
    group_size: int = 128,
    device: str | torch.device = "lggpu",
    compile_model: bool = True,
    mma_prefill: bool | None = None,
    host_fp16_embed: bool = True,
    min_in_features: int = 256,
    skip_names: tuple[str, ...] = (),
    cache_path: str | os.PathLike | None = None,
    config_kwargs: dict | None = None,
    pack_in_place: bool = True,
    gtt_limit_mb: int = 2680,
):
    """One-liner universal loader: meta-init -> stream-quantize safetensors -> compile on LG200.

    If `cache_path` is provided:
      - If `cache_path` exists, fast-loads pre-quantized tensors directly (~2s vs ~60s).
      - Otherwise, streams & quantizes from `model_dir` and saves `cache_path` for future instant loads.
    """
    from transformers import AutoConfig

    from . import set_prefill_mma

    cfg = AutoConfig.from_pretrained(str(model_dir), **(config_kwargs or {}))
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        if hasattr(model_cls, "from_config"):
            model = model_cls.from_config(cfg)
        else:
            model = model_cls(cfg)

    model.eval()
    stage_on_cpu = bool(pack_in_place and str(device).startswith("lggpu") and quant in ("int4", "int8"))
    load_dev = "cpu" if stage_on_cpu else device
    if cache_path is not None and os.path.isfile(str(cache_path)):
        load_quantized_cache_(model, cache_path, device=load_dev)
    else:
        load_safetensors_quantized_(
            model,
            model_dir,
            quant=quant,
            group_size=group_size,
            device=load_dev,
            host_fp16_embed=host_fp16_embed,
            min_in_features=min_in_features,
            skip_names=skip_names,
        )
        if cache_path is not None:
            save_quantized_cache(model, cache_path)
    if stage_on_cpu or pack_in_place:
        place_and_pack_model_(
            model,
            device=device,
            pack_in_place=bool(pack_in_place),
            merge_projections=bool(compile_model),
            gtt_limit_mb=gtt_limit_mb,
        )
    if mma_prefill is not None:
        set_prefill_mma(bool(mma_prefill))
    if compile_model:
        model = compile_lggpu_model_(model, dynamic=True)
    return model
