"""Real-weight End-to-End LLM Q&A Demo on LG200 (`torch_lggpu` + HuggingFace `transformers`).

Loads real `DeepSeek-R1-Distill-Qwen-1.5B-Q8_0.gguf` weights (or any Qwen2-arch Q8_0 GGUF)
directly into a standard HuggingFace `Qwen2ForCausalLM` with ZERO model code edits:
  - Pure-Python GPT-2 byte-level BPE tokenizer extracted directly from GGUF metadata
    (full English + Chinese UTF-8 + DeepSeek-R1 `<think>` / `<｜User｜>` special tokens).
  - Streaming layer-by-layer Q8_0 -> `Int4Linear` (W4A32 `v13u`, ~786 MiB VRAM, ~10 tok/s)
    or `Int8Linear` (`v12u`, ~1472 MiB VRAM, ~8.3 tok/s + INT8 MMA prefill).
  - `HostFP16Embedding` keeps the 151,936 x 1,536 embedding table lossless in 445 MiB host
    fp16 (0 MiB device GTT, <0.1 ms/token row gather).
  - Every `Qwen2DecoderLayer` is compiled with `torch.compile(layer, backend="lggpu", dynamic=True)`,
    automatically fusing RMSNorm, SwiGLU, RoPE, 8-core LSX FlashDecoding/Causal FlashAttn2,
    and horizontal QKV / Gate+Up projections.

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 real_llm_chat_demo.py --quant int4
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 real_llm_chat_demo.py --quant int8 --mma-prefill
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 real_llm_chat_demo.py --interactive

    carrier = LG200
    submit  = KCD/1 + BIOS 2 GB VRAM pool + torch.compile("lggpu") LSX UMA & FX hproj fusion
    kernel  = gemv_i4_f32_v13_k*_c*.lgb (W4A32) / gemv_i8_f32_v12_k*_c*.lgb (INT8) + gemm32_1024.lgb
"""

import argparse
import gc
import mmap
import os
import re
import struct
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

# Prove PyTorch `torch.backends` autoload works before importing torch_lggpu
assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"
import torch_lggpu
from transformers import DynamicCache, Qwen2Config, Qwen2ForCausalLM


# ---------------------------------------------------------------------------
# Pure-Python GPT-2 Byte-Level BPE Tokenizer (from GGUF metadata)
# ---------------------------------------------------------------------------

def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class GGUFBPETokenizer:
    """Self-contained GPT-2/Qwen2 byte-level BPE tokenizer loaded from GGUF KV metadata."""

    # Pure-Python regex approximating Qwen2/cl100k pre-tokenization (ASCII + CJK/Unicode)
    _PAT = re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n0-9A-Za-z\u4e00-\u9fff\s]?[A-Za-z]+|"
        r"[\u4e00-\u9fff]|"
        r"[0-9]|"
        r" ?[^\s0-9A-Za-z\u4e00-\u9fff]+[\r\n]*|"
        r"\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int],
                 bos_id: int, eos_id: int):
        self.id_to_tok = tokens
        self.tok_to_id = {t: i for i, t in enumerate(tokens)}
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(merges):
            sp = m.split(" ")
            if len(sp) == 2:
                self.bpe_ranks[(sp[0], sp[1])] = rank
        self.special_to_id: dict[str, int] = {}
        for i, (t, ty) in enumerate(zip(tokens, token_types)):
            if ty in (3, 4) and t:
                self.special_to_id[t] = i
        # Longest-first regex for special tokens
        if self.special_to_id:
            sp_sorted = sorted(self.special_to_id.keys(), key=len, reverse=True)
            self._sp_re = re.compile("(" + "|".join(re.escape(s) for s in sp_sorted) + ")")
        else:
            self._sp_re = None
        self._bpe_cache: dict[str, list[str]] = {}

    def _bpe(self, token: str) -> list[str]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = list(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        while True:
            best_rank = 1 << 30
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, add_bos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        parts = self._sp_re.split(text) if self._sp_re is not None else [text]
        for part in parts:
            if not part:
                continue
            sid = self.special_to_id.get(part)
            if sid is not None:
                ids.append(sid)
                continue
            for chunk in self._PAT.findall(part):
                enc = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
                for btok in self._bpe(enc):
                    tid = self.tok_to_id.get(btok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out_parts = []
        raw_bytes = bytearray()
        for i in ids:
            if i < 0 or i >= len(self.id_to_tok):
                continue
            tok = self.id_to_tok[i]
            if tok in self.special_to_id:
                if raw_bytes:
                    out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                    raw_bytes.clear()
                if not skip_special:
                    out_parts.append(tok)
                continue
            for ch in tok:
                b = self.u2b.get(ch)
                if b is not None:
                    raw_bytes.append(b)
                else:
                    if raw_bytes:
                        out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
                        raw_bytes.clear()
                    out_parts.append(ch)
        if raw_bytes:
            out_parts.append(raw_bytes.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def format_r1_prompt(self, user_msg: str, enable_think: bool = True) -> str:
        if enable_think:
            return f"<｜begin▁of▁sentence｜><｜User｜>{user_msg}<｜Assistant｜><think>\n"
        return f"<｜begin▁of▁sentence｜><｜User｜>{user_msg}<｜Assistant｜><think>\n</think>\n"


# ---------------------------------------------------------------------------
# GGUF Q8_0 Streaming Reader -> HuggingFace Qwen2ForCausalLM
# ---------------------------------------------------------------------------

class HostFP16Embedding(nn.Module):
    """Lossless fp16 host embedding: 0 MiB device GTT, <0.1 ms per decode lookup."""

    def __init__(self, weight_fp16_cpu: torch.Tensor):
        super().__init__()
        self._weight_cpu = weight_fp16_cpu.contiguous()  # deliberately NOT a Parameter/buffer so .to("lggpu") leaves it on CPU

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        ids_cpu = input_ids.to("cpu") if dev.type != "cpu" else input_ids
        out = F.embedding(ids_cpu, self._weight_cpu).to(torch.float32)
        return out.to(dev) if dev.type != "cpu" else out


class GGUFReader:
    _SCALAR = {
        0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i",
        6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
    }

    def __init__(self, path: str):
        self.path = path
        self.kv: dict = {}
        self.tensors: dict[str, tuple[tuple[int, ...], int, int]] = {}
        self._f = open(path, "rb")
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self._parse_header()

    def close(self):
        self._mm.close()
        self._f.close()

    def _parse_header(self):
        f = self._f
        f.seek(0)
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF", f"Not a GGUF file: {magic!r}"

        def read_str() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", errors="replace")

        def read_val(vt: int, keep: bool = True):
            if vt in self._SCALAR:
                fmt = self._SCALAR[vt]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vt == 8:
                return read_str()
            if vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if not keep:
                    if et in self._SCALAR:
                        f.seek(cnt * struct.calcsize(self._SCALAR[et]), 1)
                        return None
                    if et == 8:
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                        return None
                if et in self._SCALAR:
                    fmt = "<" + self._SCALAR[et][1] * cnt
                    return list(struct.unpack(fmt, f.read(struct.calcsize(fmt))))
                return [read_val(et, True) for _ in range(cnt)]
            raise ValueError(f"Unsupported GGUF value type {vt}")

        skip_keys = {"tokenizer.ggml.scores"}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            v = read_val(vt, keep=(k not in skip_keys))
            if k not in skip_keys:
                self.kv[k] = v

        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            ttype, off = struct.unpack("<IQ", f.read(12))
            self.tensors[name] = (dims, ttype, off)

        align = int(self.kv.get("general.alignment", 32))
        pos = f.tell()
        self.data_offset = (pos + align - 1) // align * align

    def read_tensor_f32(self, name: str) -> torch.Tensor:
        dims, ttype, rel_off = self.tensors[name]
        off = self.data_offset + rel_off
        numel = 1
        for d in dims:
            numel *= d
        # GGUF dims are reversed relative to PyTorch: (ne0, ne1) -> PyTorch (ne1, ne0)
        pt_shape = tuple(reversed(dims))
        mv = memoryview(self._mm)
        if ttype == 0:  # F32
            t = torch.frombuffer(mv[off : off + numel * 4], dtype=torch.float32).clone()
            return t.reshape(pt_shape)
        if ttype == 1:  # F16
            t = torch.frombuffer(mv[off : off + numel * 2], dtype=torch.float16).to(torch.float32)
            return t.reshape(pt_shape)
        if ttype == 8:  # Q8_0: 32 elements = 2B fp16 scale + 32B int8
            assert numel % 32 == 0
            n_blk = numel // 32
            raw = torch.frombuffer(mv[off : off + n_blk * 34], dtype=torch.uint8).reshape(n_blk, 34)
            scales = raw[:, :2].contiguous().view(torch.float16).to(torch.float32)
            qs = raw[:, 2:].view(torch.int8).to(torch.float32)
            return (qs * scales).reshape(pt_shape)
        raise ValueError(f"Unsupported GGUF tensor type {ttype} for {name}")


    def read_tensor_f32_rows(self, name: str, row0: int, row1: int) -> torch.Tensor:
        """Read a contiguous slice of rows [row0, row1) from a 2-D Q8_0/F16/F32 tensor."""
        dims, ttype, rel_off = self.tensors[name]
        assert len(dims) == 2
        ne0, ne1 = int(dims[0]), int(dims[1])
        nrows = row1 - row0
        mv = memoryview(self._mm)
        if ttype == 8:
            assert ne0 % 32 == 0
            blk_per_row = ne0 // 32
            b0 = row0 * blk_per_row
            nb = nrows * blk_per_row
            off = self.data_offset + rel_off + b0 * 34
            raw = torch.frombuffer(mv[off : off + nb * 34], dtype=torch.uint8).reshape(nb, 34)
            scales = raw[:, :2].contiguous().view(torch.float16).to(torch.float32)
            qs = raw[:, 2:].view(torch.int8).to(torch.float32)
            return (qs * scales).reshape(nrows, ne0)
        full = self.read_tensor_f32(name)
        return full[row0:row1].clone()


def _make_quant_linear_slabbed(rdr: GGUFReader, w_name: str, quant: str, group_size: int = 128,
                               slab_rows: int = 16384):
    """Quantize a huge 2-D tensor (like lm_head 151936x1536) in row slabs to keep peak RSS low."""
    dims, _, _ = rdr.tensors[w_name]
    k, n = int(dims[0]), int(dims[1])
    if quant == "int4":
        w_packed = torch.empty((n, k // 2), dtype=torch.uint8)
        scales = torch.empty((n, k // group_size), dtype=torch.float32)
        for r0 in range(0, n, slab_rows):
            r1 = min(n, r0 + slab_rows)
            w = rdr.read_tensor_f32_rows(w_name, r0, r1)
            wg = w.reshape(r1 - r0, k // group_size, group_size)
            sc = wg.abs().amax(dim=2).clamp(min=1e-8) / 7.0
            q = (wg / sc.unsqueeze(2)).round().clamp(-8, 7).to(torch.int8).reshape(r1 - r0, k)
            qu = q.to(torch.uint8)
            w_packed[r0:r1] = (qu[:, 0::2] & 0x0F) | ((qu[:, 1::2] & 0x0F) << 4)
            scales[r0:r1] = sc
            del w, wg, sc, q, qu
        mod = torch_lggpu.Int4Linear.__new__(torch_lggpu.Int4Linear)
        nn.Module.__init__(mod)
        mod.in_features = k
        mod.out_features = n
        mod.group_size = group_size
        mod.register_buffer("weight_packed", w_packed.contiguous())
        mod.register_buffer("scales", scales.contiguous())
        mod.bias = None
        return mod
    w_q = torch.empty((n, k), dtype=torch.int8)
    scales = torch.empty((n,), dtype=torch.float32)
    for r0 in range(0, n, slab_rows):
        r1 = min(n, r0 + slab_rows)
        w = rdr.read_tensor_f32_rows(w_name, r0, r1)
        sc = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        w_q[r0:r1] = (w / sc.unsqueeze(1)).round().clamp(-128, 127).to(torch.int8)
        scales[r0:r1] = sc
        del w, sc
    mod = torch_lggpu.Int8Linear.__new__(torch_lggpu.Int8Linear)
    nn.Module.__init__(mod)
    mod.in_features = k
    mod.out_features = n
    mod.register_buffer("weight", w_q.contiguous())
    mod.register_buffer("scale", scales.contiguous())
    mod.bias = None
    return mod


def build_qwen2_from_gguf(gguf_path: str, quant: str = "int4", group_size: int = 128):
    """Stream-load Q8_0 GGUF into a real HF Qwen2ForCausalLM with minimal peak RAM."""
    t0 = time.perf_counter()
    rdr = GGUFReader(gguf_path)
    kv = rdr.kv
    tok = GGUFBPETokenizer(
        kv["tokenizer.ggml.tokens"],
        kv["tokenizer.ggml.merges"],
        kv["tokenizer.ggml.token_type"],
        int(kv.get("tokenizer.ggml.bos_token_id", 151646)),
        int(kv.get("tokenizer.ggml.eos_token_id", 151643)),
    )
    n_layers = int(kv["qwen2.block_count"])
    hidden = int(kv["qwen2.embedding_length"])
    inter = int(kv["qwen2.feed_forward_length"])
    n_heads = int(kv["qwen2.attention.head_count"])
    n_kv = int(kv["qwen2.attention.head_count_kv"])
    rope_theta = float(kv.get("qwen2.rope.freq_base", 10000.0))
    eps = float(kv.get("qwen2.attention.layer_norm_rms_epsilon", 1e-6))
    vocab = len(kv["tokenizer.ggml.tokens"])

    cfg = Qwen2Config(
        vocab_size=vocab,
        hidden_size=hidden,
        intermediate_size=inter,
        num_hidden_layers=n_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv,
        rms_norm_eps=eps,
        rope_theta=rope_theta,
        tie_word_embeddings=False,
    )
    # Build shell on meta device so we NEVER allocate 6 GB of random fp32 weights!
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    model.eval()

    def make_lin(w_name: str, b_name: str | None = None):
        w = rdr.read_tensor_f32(w_name)
        b = rdr.read_tensor_f32(b_name) if (b_name is not None and b_name in rdr.tensors) else None
        if quant == "int4":
            mod = torch_lggpu.Int4Linear(w, b, group_size=group_size)
        elif quant == "int8":
            mod = torch_lggpu.Int8Linear(w, b)
        else:
            raise ValueError(f"Unsupported quant: {quant}")
        del w, b
        return mod

    # 1. Host fp16 embedding (slabbed dequant -> ~100 MB temp instead of 934 MB)
    emb_fp16 = torch.empty((vocab, hidden), dtype=torch.float16)
    for r0 in range(0, vocab, 16384):
        r1 = min(vocab, r0 + 16384)
        emb_fp16[r0:r1] = rdr.read_tensor_f32_rows("token_embd.weight", r0, r1).to(torch.float16)
    model.model.embed_tokens = HostFP16Embedding(emb_fp16)
    del emb_fp16

    # 2. Rebuild rotary_emb on CPU (meta had no buffer values)
    from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
    model.model.rotary_emb = Qwen2RotaryEmbedding(config=cfg)

    # 3. Stream all 28 transformer layers
    for i in range(n_layers):
        layer = model.model.layers[i]
        layer.input_layernorm.weight = nn.Parameter(
            rdr.read_tensor_f32(f"blk.{i}.attn_norm.weight"), requires_grad=False
        )
        layer.post_attention_layernorm.weight = nn.Parameter(
            rdr.read_tensor_f32(f"blk.{i}.ffn_norm.weight"), requires_grad=False
        )
        layer.self_attn.q_proj = make_lin(f"blk.{i}.attn_q.weight", f"blk.{i}.attn_q.bias")
        layer.self_attn.k_proj = make_lin(f"blk.{i}.attn_k.weight", f"blk.{i}.attn_k.bias")
        layer.self_attn.v_proj = make_lin(f"blk.{i}.attn_v.weight", f"blk.{i}.attn_v.bias")
        layer.self_attn.o_proj = make_lin(f"blk.{i}.attn_output.weight")
        layer.mlp.gate_proj = make_lin(f"blk.{i}.ffn_gate.weight")
        layer.mlp.up_proj = make_lin(f"blk.{i}.ffn_up.weight")
        layer.mlp.down_proj = make_lin(f"blk.{i}.ffn_down.weight")
        if (i + 1) % 7 == 0 or i == n_layers - 1:
            gc.collect()

    # 4. Final norm + lm_head (slabbed quantization to keep peak RSS low)
    model.model.norm.weight = nn.Parameter(
        rdr.read_tensor_f32("output_norm.weight"), requires_grad=False
    )
    model.lm_head = _make_quant_linear_slabbed(rdr, "output.weight", quant, group_size=group_size)
    rdr.close()
    gc.collect()
    dt = time.perf_counter() - t0
    print(
        f"[load] {os.path.basename(gguf_path)} -> HF Qwen2ForCausalLM ({n_layers}L, {quant.upper()}) "
        f"in {dt:.1f}s",
        flush=True,
    )
    return model, tok


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def generate_stream(
    model,
    tok: GGUFBPETokenizer,
    prompt_text: str,
    device: str,
    max_new_tokens: int = 96,
    mma_prefill: bool = False,
    stream: bool = True,
    print_prefix: str = "",
):
    ids = tok.encode(prompt_text, add_bos=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    prompt_len = len(ids)

    past = DynamicCache()
    gen_ids: list[int] = []

    with torch.no_grad():
        # 1. Prefill
        if device == "lggpu" and mma_prefill:
            torch_lggpu.set_prefill_mma(True)
        t_pre0 = time.perf_counter()
        out = model(input_ids=input_ids, past_key_values=past, use_cache=True)
        t_pre = (time.perf_counter() - t_pre0) * 1e3
        if device == "lggpu" and mma_prefill:
            torch_lggpu.set_prefill_mma(False)

        nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
        gen_ids.append(nxt)
        if stream:
            sys.stdout.write(print_prefix)
            sys.stdout.write(tok.decode([nxt]))
            sys.stdout.flush()

        # 2. Autoregressive Decode
        step_times = []
        for _ in range(max_new_tokens - 1):
            if nxt == tok.eos_id:
                break
            cur = torch.tensor([[nxt]], dtype=torch.long, device=device)
            t0 = time.perf_counter()
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            dt_ms = (time.perf_counter() - t0) * 1e3
            step_times.append(dt_ms)
            nxt = int(out.logits[:, -1, :].argmax(dim=-1).item())
            gen_ids.append(nxt)
            if stream:
                sys.stdout.write(tok.decode([nxt]))
                sys.stdout.flush()
    if stream:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # Drop step 0 (VRAM weight packing + dynamic decode trace warmup if first prompt)
    steady = step_times[1:] if len(step_times) > 2 else step_times
    avg_dec_ms = sum(steady) / len(steady) if steady else 0.0
    dec_tps = 1000.0 / avg_dec_ms if avg_dec_ms > 0 else 0.0
    pre_tps = prompt_len * 1000.0 / t_pre if t_pre > 0 else 0.0
    return {
        "prompt_len": prompt_len,
        "gen_ids": gen_ids,
        "text": tok.decode(gen_ids, skip_special=True),
        "prefill_ms": t_pre,
        "prefill_tps": pre_tps,
        "decode_ms": avg_dec_ms,
        "decode_tps": dec_tps,
        "first_step_ms": step_times[0] if step_times else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Real-weight DeepSeek-R1-Qwen-1.5B Q&A demo on LG200")
    ap.add_argument(
        "--gguf",
        default=os.path.expanduser("~/models/DeepSeek-R1-Distill-Qwen-1.5B-Q8_0.gguf"),
        help="Path to Qwen2-arch Q8_0 GGUF file",
    )
    ap.add_argument("--quant", choices=("int4", "int8"), default="int4")
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--mma-prefill", action="store_true", help="Enable INT8 MMA for prefill (int8 only)")
    ap.add_argument("--no-compile", action="store_true", help="Disable torch.compile(backend='lggpu')")
    ap.add_argument("--no-think", action="store_true", help="Skip <think> block for direct concise answers")
    ap.add_argument("--compare-cpu", type=int, default=0, help="Run first N tokens on CPU to verify exact parity")
    ap.add_argument("--interactive", action="store_true", help="Interactive terminal chat REPL")
    ap.add_argument(
        "--prompts",
        nargs="*",
        default=[
            "Solve step by step: What is 17 * 24 + 13? Give the final answer clearly.",
            "用简洁的中文解释什么是 GPU 统一内存架构（UMA），列出两个优点。",
        ],
    )
    args = ap.parse_args()

    model, tok = build_qwen2_from_gguf(args.gguf, quant=args.quant, group_size=128)

    cpu_check_ids = None
    if args.compare_cpu > 0:
        p0 = tok.format_r1_prompt(args.prompts[0], enable_think=not args.no_think)
        print(f"\n[CPU parity ref] generating {args.compare_cpu} tokens on CPU...", flush=True)
        res_cpu = generate_stream(model, tok, p0, "cpu", max_new_tokens=args.compare_cpu, stream=False)
        cpu_check_ids = res_cpu["gen_ids"]
        print(
            f"[CPU parity ref] prefill={res_cpu['prefill_ms']:.1f}ms  decode={res_cpu['decode_ms']:.1f}ms/tok "
            f"({res_cpu['decode_tps']:.2f} tok/s)  ids[:8]={cpu_check_ids[:8]}",
            flush=True,
        )

    t_mv0 = time.perf_counter()
    model = model.to("lggpu")
    if not args.no_compile:
        for i, layer in enumerate(model.model.layers):
            model.model.layers[i] = torch.compile(layer, backend="lggpu", dynamic=True)
    print(f"[ready] moved to lggpu + torch.compile in {time.perf_counter() - t_mv0:.1f}s", flush=True)

    # Warmup 2-step compile & VRAM weight packing with a tiny 2-token prompt
    t_w0 = time.perf_counter()
    _ = generate_stream(model, tok, "<｜begin▁of▁sentence｜>Hi", "lggpu", max_new_tokens=3, stream=False)
    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"[warmup] compile + VRAM pack done in {time.perf_counter() - t_w0:.1f}s | "
        f"vram_pack={v_pack/(1<<20):.0f} MiB  gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f} MiB  "
        f"peak_rss={peak_rss_mb():.0f} MB",
        flush=True,
    )

    if args.interactive:
        print("\n=== LG200 Interactive Chat (type 'quit' to exit) ===", flush=True)
        while True:
            try:
                user_msg = input("\nUser> ").strip()
            except EOFError:
                break
            if not user_msg or user_msg.lower() in ("quit", "exit"):
                break
            prompt = tok.format_r1_prompt(user_msg, enable_think=not args.no_think)
            res = generate_stream(
                model, tok, prompt, "lggpu", max_new_tokens=args.max_tokens,
                mma_prefill=args.mma_prefill, stream=True, print_prefix="Assistant> ",
            )
            print(
                f"  [stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
                f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
                f"({res['decode_tps']:.2f} tok/s)",
                flush=True,
            )
        return

    print(
        f"\n=== LG200 Real-Weight Q&A Demo ({os.path.basename(args.gguf)}, quant={args.quant.upper()}, "
        f"mma_prefill={args.mma_prefill}) ===",
        flush=True,
    )
    for idx, user_msg in enumerate(args.prompts):
        print(f"\n--- Prompt {idx + 1}: {user_msg} ---", flush=True)
        prompt = tok.format_r1_prompt(user_msg, enable_think=not args.no_think)
        res = generate_stream(
            model, tok, prompt, "lggpu", max_new_tokens=args.max_tokens,
            mma_prefill=args.mma_prefill, stream=True, print_prefix="Assistant> ",
        )
        print(
            f"[stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
            f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
            f"({res['decode_tps']:.2f} tok/s) | gen={len(res['gen_ids'])} tok",
            flush=True,
        )
        if idx == 0 and cpu_check_ids is not None:
            n_cmp = min(len(cpu_check_ids), len(res["gen_ids"]))
            exact = res["gen_ids"][:n_cmp] == cpu_check_ids[:n_cmp]
            print(
                f"[parity vs CPU] first {n_cmp} tokens exact_match={exact} "
                f"(dev={res['gen_ids'][:8]} cpu={cpu_check_ids[:8]})",
                flush=True,
            )

    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"\n[summary] carrier=LG200 quant={args.quant.upper()} vram_pack={v_pack/(1<<20):.0f}MiB "
        f"gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f}MiB peak_rss={peak_rss_mb():.0f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
