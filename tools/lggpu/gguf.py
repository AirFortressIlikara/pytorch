"""Zero-dependency GGUF v2/v3 direct streaming loader for LG200 (`torch_lggpu`).

Parses GGUF files (F32, F16, Q4_0, Q8_0, Q4_K, Q6_K) tensor-by-tensor without materializing full
FP32 weights in RAM, streams directly into HuggingFace architectures quantized as `Int4Linear`
(`W4A32` BIOS VRAM GEMV) or `Int8Linear` + `HostFP16Embedding`, and bundles a standalone
`GGUFTokenizer` reading `tokenizer.ggml.*` directly from the same GGUF file.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import re
import struct
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from .loader import (
    _get_parent_and_attr,
    _make_quant_linear,
    _materialize_meta_buffers_,
    compile_lggpu_model_,
    place_and_pack_model_,
)
from .quant import HostFP16Embedding, Int8Linear


# GGML tensor types & block byte layouts
_GGML_F32 = 0
_GGML_F16 = 1
_GGML_Q4_0 = 2
_GGML_Q8_0 = 8
_GGML_Q4_K = 12
_GGML_Q6_K = 14


def _dequant_q4_0(raw: bytes, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 18).reshape(nb, 18)
    d = arr[:, :2].view(np.float16).astype(np.float32)  # [nb, 1]
    qs = arr[:, 2:]  # [nb, 16]
    lo = (qs & 0x0F).astype(np.float32) - 8.0
    hi = (qs >> 4).astype(np.float32) - 8.0
    out = np.concatenate([lo, hi], axis=1) * d
    return out.reshape(-1)


def _dequant_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    nb = n_elems // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 34).reshape(nb, 34)
    d = arr[:, :2].view(np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * d).reshape(-1)


def _dequant_q4_k(raw: bytes, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 144).reshape(nb, 144)
    d = arr[:, 0:2].view(np.float16).astype(np.float32)      # [nb, 1]
    dmin = arr[:, 2:4].view(np.float16).astype(np.float32)   # [nb, 1]
    sc_raw = arr[:, 4:16].astype(np.uint32)                  # [nb, 12]
    qs = arr[:, 16:144].reshape(nb, 4, 32)                   # [nb, 4, 32]

    # Exact ggml get_scale_min_k4 for j = 0..7
    sc = np.empty((nb, 8), dtype=np.float32)
    mn = np.empty((nb, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (sc_raw[:, j] & 63).astype(np.float32)
        mn[:, j] = (sc_raw[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((sc_raw[:, j + 4] & 0xF) | ((sc_raw[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((sc_raw[:, j + 4] >> 4) | ((sc_raw[:, j] >> 6) << 4)).astype(np.float32)

    out = np.empty((nb, 4, 64), dtype=np.float32)
    for c in range(4):
        d1 = (d * sc[:, 2 * c : 2 * c + 1])
        m1 = (dmin * mn[:, 2 * c : 2 * c + 1])
        d2 = (d * sc[:, 2 * c + 1 : 2 * c + 2])
        m2 = (dmin * mn[:, 2 * c + 1 : 2 * c + 2])
        q_c = qs[:, c, :]
        out[:, c, 0:32] = (q_c & 0x0F).astype(np.float32) * d1 - m1
        out[:, c, 32:64] = (q_c >> 4).astype(np.float32) * d2 - m2
    return out.reshape(-1)


def _dequant_q6_k(raw: bytes, n_elems: int) -> np.ndarray:
    nb = n_elems // 256
    arr = np.frombuffer(raw, dtype=np.uint8, count=nb * 210).reshape(nb, 210)
    ql = arr[:, 0:128].reshape(nb, 2, 64)
    qh = arr[:, 128:192].reshape(nb, 2, 32)
    sc = arr[:, 192:208].view(np.int8).astype(np.float32).reshape(nb, 2, 8)
    d = arr[:, 208:210].view(np.float16).astype(np.float32).reshape(nb, 1)

    out = np.empty((nb, 2, 128), dtype=np.float32)
    for h in range(2):
        ql_h = ql[:, h, :]
        qh_h = qh[:, h, :]
        sc_h = sc[:, h, :]
        for is_idx, l0, l1 in ((0, 0, 16), (1, 16, 32)):
            qh_s = qh_h[:, l0:l1]
            ql_lo = ql_h[:, l0:l1]
            ql_hi = ql_h[:, l0 + 32 : l1 + 32]
            q1 = ((ql_lo & 0xF) | (((qh_s >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql_hi & 0xF) | (((qh_s >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql_lo >> 4) | (((qh_s >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql_hi >> 4) | (((qh_s >> 6) & 3) << 4)).astype(np.int32) - 32
            out[:, h, l0 + 0 : l1 + 0] = d * sc_h[:, is_idx + 0 : is_idx + 1] * q1
            out[:, h, l0 + 32 : l1 + 32] = d * sc_h[:, is_idx + 2 : is_idx + 3] * q2
            out[:, h, l0 + 64 : l1 + 64] = d * sc_h[:, is_idx + 4 : is_idx + 5] * q3
            out[:, h, l0 + 96 : l1 + 96] = d * sc_h[:, is_idx + 6 : is_idx + 7] * q4
    return out.reshape(-1)


def _tensor_byte_size(ttype: int, n_elems: int) -> int:
    if ttype == _GGML_F32:
        return n_elems * 4
    if ttype == _GGML_F16:
        return n_elems * 2
    if ttype == _GGML_Q4_0:
        return (n_elems // 32) * 18
    if ttype == _GGML_Q8_0:
        return (n_elems // 32) * 34
    if ttype == _GGML_Q4_K:
        return (n_elems // 256) * 144
    if ttype == _GGML_Q6_K:
        return (n_elems // 256) * 210
    raise NotImplementedError(f"Unsupported GGML tensor type {ttype}")


def _dequant_tensor(raw: bytes, ttype: int, dims: tuple[int, ...]) -> torch.Tensor:
    shape = tuple(reversed(dims))
    n_elems = 1
    for s in shape:
        n_elems *= int(s)
    if ttype == _GGML_F32:
        arr = np.frombuffer(raw, dtype=np.float32, count=n_elems).copy()
    elif ttype == _GGML_F16:
        arr = np.frombuffer(raw, dtype=np.float16, count=n_elems).astype(np.float32)
    elif ttype == _GGML_Q4_0:
        arr = _dequant_q4_0(raw, n_elems)
    elif ttype == _GGML_Q8_0:
        arr = _dequant_q8_0(raw, n_elems)
    elif ttype == _GGML_Q4_K:
        arr = _dequant_q4_k(raw, n_elems)
    elif ttype == _GGML_Q6_K:
        arr = _dequant_q6_k(raw, n_elems)
    else:
        raise NotImplementedError(f"Unsupported GGML tensor type {ttype}")
    t = torch.frombuffer(bytearray(np.ascontiguousarray(arr, dtype=np.float32).tobytes()), dtype=torch.float32)
    return t.reshape(shape).clone()


def parse_gguf(path: str) -> tuple[dict[str, Any], dict[str, tuple[tuple[int, ...], int, int]]]:
    """Parse GGUF v2/v3 metadata + tensor descriptors `(gguf_dims, ttype, abs_file_offset)`."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {ver}")

        def _rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def _rval(vt: int):
            if vt == 0:
                return struct.unpack("<B", f.read(1))[0]
            if vt == 1:
                return struct.unpack("<b", f.read(1))[0]
            if vt == 2:
                return struct.unpack("<H", f.read(2))[0]
            if vt == 3:
                return struct.unpack("<h", f.read(2))[0]
            if vt == 4:
                return struct.unpack("<I", f.read(4))[0]
            if vt == 5:
                return struct.unpack("<i", f.read(4))[0]
            if vt == 6:
                return struct.unpack("<f", f.read(4))[0]
            if vt == 7:
                return struct.unpack("<?", f.read(1))[0]
            if vt == 8:
                return _rstr()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                return [_rval(et) for _ in range(cnt)]
            if vt == 10:
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 11:
                return struct.unpack("<q", f.read(8))[0]
            if vt == 12:
                return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"Unknown GGUF metadata type {vt}")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            k = _rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            meta[k] = _rval(vt)

        tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        for _ in range(n_tensors):
            name = _rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = tuple(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            ttype, rel_off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, ttype, rel_off)

        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_start = ((pos + align - 1) // align) * align
        tensors = {k: (d, tt, data_start + off) for k, (d, tt, off) in tensors.items()}
        return meta, tensors


class GGUFTokenizer:
    """Zero-dependency standalone BPE tokenizer initialized directly from GGUF metadata."""

    def __init__(self, meta: dict[str, Any]):
        self.tokens: list[str] = list(meta.get("tokenizer.ggml.tokens", []))
        self.vocab: dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self.bos_token_id: int | None = meta.get("tokenizer.ggml.bos_token_id")
        self.eos_token_id: int | None = meta.get("tokenizer.ggml.eos_token_id")
        self.pad_token_id: int | None = meta.get("tokenizer.ggml.padding_token_id", self.eos_token_id)
        self.add_bos: bool = bool(meta.get("tokenizer.ggml.add_bos_token", False))
        self.tok_model: str = str(meta.get("tokenizer.ggml.model", "gpt2"))
        ttypes = meta.get("tokenizer.ggml.token_type", [])
        self.special_ids: set[int] = {
            i for i, tt in enumerate(ttypes) if int(tt) in (3, 4)
        }
        if self.bos_token_id is not None:
            self.special_ids.add(int(self.bos_token_id))
        if self.eos_token_id is not None:
            self.special_ids.add(int(self.eos_token_id))
        special_strs = sorted(
            (self.tokens[i] for i in self.special_ids if 0 <= i < len(self.tokens) and self.tokens[i]),
            key=len,
            reverse=True,
        )
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in special_strs) + ")") if special_strs else None

        merges = meta.get("tokenizer.ggml.merges", [])
        self.bpe_ranks = {}
        for i, m in enumerate(merges):
            parts = m.split(" ") if isinstance(m, str) else []
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = i

        bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.byte_enc = dict(zip(bs, [chr(c) for c in cs]))
        self.byte_dec = {chr(c): b for b, c in zip(bs, cs)}
        self._cache: dict[str, list[str]] = {}
        self._pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+")

    def _bpe(self, token: str) -> list[str]:
        if token in self._cache:
            return self._cache[token]
        word = tuple(token)
        if len(word) <= 1:
            return list(word)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: self.bpe_ranks.get(p, 1 << 30))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            nw, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    nw.append(first + second)
                    i += 2
                else:
                    nw.append(word[i])
                    i += 1
            word = tuple(nw)
        res = list(word)
        self._cache[token] = res
        return res

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids: list[int] = []
        if add_special_tokens and self.add_bos and self.bos_token_id is not None:
            ids.append(int(self.bos_token_id))
        chunks = self._special_re.split(text) if self._special_re is not None else [text]
        for ch in chunks:
            if not ch:
                continue
            if ch in self.vocab and self.vocab[ch] in self.special_ids:
                ids.append(self.vocab[ch])
                continue
            if self.bpe_ranks:
                for piece in self._pat.findall(ch):
                    enc_p = "".join(self.byte_enc[b] for b in piece.encode("utf-8"))
                    for tok in self._bpe(enc_p):
                        if tok in self.vocab:
                            ids.append(self.vocab[tok])
            else:
                # SentencePiece / fallback longest match
                s = ch.replace(" ", "▁")
                i = 0
                while i < len(s):
                    matched = None
                    for j in range(min(len(s), i + 32), i, -1):
                        sub = s[i:j]
                        if sub in self.vocab:
                            matched = self.vocab[sub]
                            i = j
                            break
                    if matched is not None:
                        ids.append(matched)
                    else:
                        i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        raw_bytes = bytearray()
        out_parts: list[str] = []
        for idx in ids:
            idx_i = int(idx)
            if idx_i < 0 or idx_i >= len(self.tokens):
                continue
            if skip_special_tokens and idx_i in self.special_ids:
                continue
            tok = self.tokens[idx_i]
            if self.bpe_ranks:
                for ch in tok:
                    if ch in self.byte_dec:
                        raw_bytes.append(self.byte_dec[ch])
                    else:
                        if raw_bytes:
                            out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                            raw_bytes.clear()
                        out_parts.append(ch)
            else:
                out_parts.append(tok.replace("▁", " "))
        if raw_bytes:
            out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(out_parts)


def _gguf_tensor_to_hf_name(gname: str) -> str | None:
    top_map = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output_norm.weight": "model.norm.weight",
        "output.weight": "lm_head.weight",
    }
    if gname in top_map:
        return top_map[gname]
    if not gname.startswith("blk."):
        return None
    rest = gname[4:]
    layer_s, tail = rest.split(".", 1)
    p = f"model.layers.{layer_s}."
    blk_map = {
        "attn_norm.weight": p + "input_layernorm.weight",
        "ffn_norm.weight": p + "post_attention_layernorm.weight",
        "attn_q.weight": p + "self_attn.q_proj.weight",
        "attn_q.bias": p + "self_attn.q_proj.bias",
        "attn_k.weight": p + "self_attn.k_proj.weight",
        "attn_k.bias": p + "self_attn.k_proj.bias",
        "attn_v.weight": p + "self_attn.v_proj.weight",
        "attn_v.bias": p + "self_attn.v_proj.bias",
        "attn_output.weight": p + "self_attn.o_proj.weight",
        "attn_q_norm.weight": p + "self_attn.q_norm.weight",
        "attn_k_norm.weight": p + "self_attn.k_norm.weight",
        "ffn_gate.weight": p + "mlp.gate_proj.weight",
        "ffn_up.weight": p + "mlp.up_proj.weight",
        "ffn_down.weight": p + "mlp.down_proj.weight",
    }
    return blk_map.get(tail)


def _build_hf_config_from_gguf(meta: dict[str, Any], tensors: dict[str, tuple]):
    from transformers import LlamaConfig, Qwen2Config

    arch = str(meta.get("general.architecture", "qwen2")).lower()
    p = arch + "."
    vocab_size = len(meta.get("tokenizer.ggml.tokens", [])) or int(tensors["token_embd.weight"][0][1])
    hidden = int(meta[p + "embedding_length"])
    inter = int(meta[p + "feed_forward_length"])
    n_layers = int(meta[p + "block_count"])
    n_heads = int(meta[p + "attention.head_count"])
    n_kv = int(meta.get(p + "attention.head_count_kv", n_heads))
    head_dim = int(meta.get(p + "attention.key_length", hidden // n_heads))
    rope_theta = float(meta.get(p + "rope.freq_base", 10000.0))
    rms_eps = float(meta.get(p + "attention.layer_norm_rms_epsilon", 1e-6))
    max_pos = int(meta.get(p + "context_length", 32768))
    tie_emb = "output.weight" not in tensors
    bos_id = int(meta.get("tokenizer.ggml.bos_token_id", 1))
    eos_id = int(meta.get("tokenizer.ggml.eos_token_id", 2))

    common = dict(
        vocab_size=vocab_size,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        max_position_embeddings=min(max_pos, 32768),
        rms_norm_eps=rms_eps,
        rope_theta=rope_theta,
        tie_word_embeddings=tie_emb,
        bos_token_id=bos_id,
        eos_token_id=eos_id,
    )
    if arch == "qwen2":
        cfg = Qwen2Config(**common)
    elif arch == "llama":
        cfg = LlamaConfig(head_dim=head_dim, **common)
    else:
        raise NotImplementedError(f"GGUF architecture {arch!r} not yet supported")
    if hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = "sdpa"
    return cfg, arch


def _q8_0_to_int8_linear_chunked(
    raw: bytes,
    dims: tuple[int, ...],
    bias: torch.Tensor | None,
    device: str | torch.device,
) -> Int8Linear:
    """Fast chunked Q8_0 -> Int8Linear conversion avoiding 4x full-tensor fp32 allocation."""
    n = int(dims[1])
    k = int(dims[0])
    nb_row = k // 32
    arr = np.frombuffer(raw, dtype=np.uint8, count=n * nb_row * 34).reshape(n, nb_row, 34)
    q_out = torch.empty((n, k), dtype=torch.int8)
    s_out = torch.empty((n,), dtype=torch.float32)
    q_ptr = q_out.data_ptr()
    s_ptr = s_out.data_ptr()
    chunk = 1024
    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        sub = arr[r0:r1]
        d = sub[:, :, :2].view(np.float16).astype(np.float32)
        qs = sub[:, :, 2:].view(np.int8).astype(np.float32)
        vals = (qs * d).reshape(r1 - r0, k)
        sc = np.ascontiguousarray(np.maximum(np.abs(vals).max(axis=1), 1e-8) / 127.0, dtype=np.float32)
        qc = np.ascontiguousarray(np.clip(np.rint(vals / sc[:, None]), -128, 127), dtype=np.int8)
        ctypes.memmove(q_ptr + r0 * k, qc.ctypes.data, qc.nbytes)
        ctypes.memmove(s_ptr + r0 * 4, sc.ctypes.data, sc.nbytes)
    return Int8Linear.from_quantized(
        q_out.to(device),
        s_out.to(device),
        bias.to(device) if bias is not None else None,
    )


def from_gguf_lggpu(
    gguf_path: str | os.PathLike,
    quant: str = "int4",
    group_size: int = 128,
    device: str | torch.device = "lggpu",
    compile_model: bool = True,
    mma_prefill: bool = True,
    host_fp16_embed: bool = True,
    min_in_features: int = 256,
    pack_in_place: bool = True,
    gtt_limit_mb: int = 2680,
) -> tuple[nn.Module, GGUFTokenizer]:
    """Stream any compatible GGUF v2/v3 file (Q4_K/Q6_K/Q4_0/Q8_0/F16/F32) directly onto LG200."""
    from transformers import AutoModelForCausalLM

    from . import set_prefill_mma

    path = str(gguf_path)
    meta, tensors = parse_gguf(path)
    cfg, arch = _build_hf_config_from_gguf(meta, tensors)
    tok = GGUFTokenizer(meta)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_heads))

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)
    model.eval()
    mod_map = dict(model.named_modules())

    def _uninterleave_llama(t: torch.Tensor, heads: int) -> torch.Tensor:
        if t.dim() == 2:
            return t.view(heads, head_dim // 2, 2, t.shape[1]).transpose(1, 2).reshape_as(t).contiguous()
        return t.view(heads, head_dim // 2, 2).transpose(1, 2).reshape_as(t).contiguous()

    deferred_biases: dict[str, torch.Tensor] = {}
    quantized_mods: dict[str, nn.Module] = {}

    stage_on_cpu = bool(pack_in_place and str(device).startswith("lggpu") and quant in ("int4", "int8"))
    load_dev = "cpu" if stage_on_cpu else device

    with open(path, "rb") as f:
        for gname, (dims, ttype, abs_off) in tensors.items():
            hf_name = _gguf_tensor_to_hf_name(gname)
            if hf_name is None or "." not in hf_name:
                continue
            mod_name, attr = hf_name.rsplit(".", 1)
            target_mod = mod_map.get(mod_name)
            if target_mod is None:
                continue
            n_elems = 1
            for d in dims:
                n_elems *= int(d)
            n_bytes = _tensor_byte_size(ttype, n_elems)
            f.seek(abs_off)
            raw_bytes = f.read(n_bytes)

            if (
                attr == "weight"
                and ttype == _GGML_Q8_0
                and quant == "int8"
                and isinstance(target_mod, nn.Linear)
                and target_mod.in_features >= min_in_features
                and len(dims) == 2
                and arch != "llama"
            ):
                b = deferred_biases.pop(mod_name, None)
                qm = _q8_0_to_int8_linear_chunked(raw_bytes, dims, b, load_dev)
                parent, child_attr = _get_parent_and_attr(model, mod_name)
                setattr(parent, child_attr, qm)
                mod_map[mod_name] = qm
                quantized_mods[mod_name] = qm
                continue

            w = _dequant_tensor(raw_bytes, ttype, dims)

            if arch == "llama":
                if mod_name.endswith("self_attn.q_proj"):
                    w = _uninterleave_llama(w, n_heads)
                elif mod_name.endswith("self_attn.k_proj"):
                    w = _uninterleave_llama(w, n_kv)

            if attr == "weight" and isinstance(target_mod, nn.Embedding):
                # Tied output head: with no output.weight in the file the head
                # shares this matrix.  This used to run only on the
                # host_fp16_embed path, so with that off -- or with a head too
                # small to quantize -- lm_head.weight stayed on meta and the
                # first forward failed.
                if "output.weight" not in tensors and "lm_head" in mod_map:
                    lm_mod = mod_map["lm_head"]
                    if isinstance(lm_mod, nn.Linear):
                        p_lm, a_lm = _get_parent_and_attr(model, "lm_head")
                        if lm_mod.in_features >= min_in_features:
                            q_lm = _make_quant_linear(w, None, quant, group_size, load_dev)
                            setattr(p_lm, a_lm, q_lm)
                            mod_map["lm_head"] = q_lm
                            quantized_mods["lm_head"] = q_lm
                        else:
                            lm_mod._parameters["weight"] = nn.Parameter(
                                w.contiguous().to(load_dev), requires_grad=False)
                if host_fp16_embed:
                    emb = HostFP16Embedding(
                        w, out_device=device, padding_idx=target_mod.padding_idx)
                    parent, child_attr = _get_parent_and_attr(model, mod_name)
                    setattr(parent, child_attr, emb)
                    mod_map[mod_name] = emb
                    del w
                    continue

            if isinstance(target_mod, nn.Linear) and target_mod.in_features >= min_in_features:
                if attr == "bias":
                    if mod_name in quantized_mods:
                        quantized_mods[mod_name].register_buffer("bias", w.contiguous().to(load_dev))
                    else:
                        deferred_biases[mod_name] = w.contiguous()
                    continue
                if attr == "weight":
                    b = deferred_biases.pop(mod_name, None)
                    qm = _make_quant_linear(w, b, quant, group_size, load_dev)
                    parent, child_attr = _get_parent_and_attr(model, mod_name)
                    setattr(parent, child_attr, qm)
                    mod_map[mod_name] = qm
                    quantized_mods[mod_name] = qm
                    del w
                    continue

            t_dev = w.contiguous().to(load_dev)
            if attr in target_mod._parameters:
                target_mod._parameters[attr] = nn.Parameter(t_dev, requires_grad=False)
            elif attr in target_mod._buffers:
                target_mod._buffers[attr] = t_dev
            del w

    _materialize_meta_buffers_(model, cfg, load_dev)
    gc.collect()
    if stage_on_cpu or pack_in_place:
        place_and_pack_model_(
            model,
            device=device,
            pack_in_place=bool(pack_in_place),
            merge_projections=bool(compile_model),
            gtt_limit_mb=gtt_limit_mb,
        )
    set_prefill_mma(bool(mma_prefill))
    if compile_model:
        model = compile_lggpu_model_(model, dynamic=True)
    return model, tok
