"""Real-weight Microsoft Aion-1.0-Instruct-2.3B End-to-End Q&A Demo on LG200 (`torch_lggpu`).

Exact implementation of `microsoft/Aion-1.0-Instruct-2.3B` matching `modeling_aion_instruct.py`:
  - 2.29B params: 28 layers, hidden=2048, inter=8192, 24q/8kv heads, head_dim=128, vocab=200,029
  - Per-head QK-Norm (`q_norm` & `k_norm` RMSNorm on head_dim=128)
  - Hybrid Attention: 21 sliding-window layers (W=2048, default RoPE theta=32000) +
    7 full-attention layers (indices 2,3,4,9,13,15,16, YaRN RoPE factor=16, orig=2048, mscale)
  - All 2.29B weights pre-fused (`qkv`, `gate_up`) and quantized to W4A32 (`group_size=128`),
    fitting 100% inside LG200's 2 GB BIOS VRAM (~1,247 MiB packed, 0 MiB GTT pack cache)
  - Pre-allocated static KV cache + direct `torch_lggpu` fused UMA ops (RMSNorm, RoPE, SwiGLU,
    8-core LSX FlashDecoding / Causal FlashAttn2) -> zero Dynamo graph breaks!
  - Pure-Python GPT-2/o200k ByteLevel BPE tokenizer loaded directly from `tokenizer.json`.

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 aion_chat_demo.py --model-dir ~/models/aion-1.0-w4
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 aion_chat_demo.py --model-dir ~/models/aion-1.0-w4 --interactive

    carrier = LG200
    submit  = KCD/1 + BIOS 2 GB VRAM weight pool + fused 8-core LSX UMA ops
    kernel  = gemv_i4_f32_v13_k{2048,4096,8192}_c{2,4}.lgb + fgemm32_k*.lgb
"""

import argparse
import gc
import json
import math
import mmap
import os
import re
import struct
import sys
import time

import torch
import torch.nn.functional as F

# Prove PyTorch `torch.backends` autoload works before importing torch_lggpu
assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"
import torch_lggpu


# ---------------------------------------------------------------------------
# Pure-Python ByteLevel BPE Tokenizer from HuggingFace `tokenizer.json`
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


class TokenizerJsonBPE:
    """Self-contained pure-Python ByteLevel BPE tokenizer from HF `tokenizer.json`."""

    # Pure-Python approximation of o200k pre-tokenization (matches optional leading space with words!)
    _PAT = re.compile(
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|"
        r"[^\r\n0-9A-Za-z\u4e00-\u9fff\u3040-\u30ff]?[A-Za-z]+|"
        r"[\u4e00-\u9fff\u3040-\u30ff]|"
        r"[0-9]{1,3}|"
        r" ?[^\s0-9A-Za-z\u4e00-\u9fff\u3040-\u30ff]+[\r\n/]*|"
        r"\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, tok_json_path: str):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tj = json.load(f)
        vocab: dict[str, int] = tj["model"]["vocab"]
        self.tok_to_id: dict[str, int] = dict(vocab)
        self.special_to_id: dict[str, int] = {}
        for at in tj.get("added_tokens", []):
            cid = int(at["id"])
            content = at["content"]
            self.tok_to_id[content] = cid
            self.special_to_id[content] = cid
        max_id = max(self.tok_to_id.values())
        self.id_to_tok: list[str] = [""] * (max_id + 1)
        for t, i in self.tok_to_id.items():
            self.id_to_tok[i] = t

        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, m in enumerate(tj["model"].get("merges", [])):
            if isinstance(m, list) and len(m) == 2:
                self.bpe_ranks[(m[0], m[1])] = rank
            elif isinstance(m, str):
                sp = m.split(" ")
                if len(sp) == 2:
                    self.bpe_ranks[(sp[0], sp[1])] = rank

        sp_sorted = sorted(self.special_to_id.keys(), key=len, reverse=True)
        self._sp_re = re.compile("(" + "|".join(re.escape(s) for s in sp_sorted) + ")") if sp_sorted else None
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

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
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

    def format_aion_prompt(self, user_msg: str, system_extra: str = "") -> str:
        sys_txt = (
            "You are Aion Instruct, a large language model trained by Microsoft.\n"
            "Knowledge cutoff: 2025-12\n"
            "Current date: 2026-11-27"
        )
        if system_extra:
            sys_txt += "\n\n" + system_extra
        return f"<|system|>{sys_txt}<|end|><|user|>{user_msg}<|end|><|assistant|>"


# ---------------------------------------------------------------------------
# Exact Dual-RoPE (Default + YaRN) matching `modeling_aion_instruct.py`
# ---------------------------------------------------------------------------

def build_rope_tables(cfg: dict, max_seq: int, device: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    head_dim = int(cfg["head_dim"])
    rope_params = cfg["rope_parameters"]
    tables: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    pos = torch.arange(max_seq, dtype=torch.float32)

    for layer_type, rp in rope_params.items():
        base = float(rp["rope_theta"])
        rtype = rp.get("rope_type", "default")
        if rtype == "default":
            inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
            attn_scale = 1.0
        elif rtype == "yarn":
            factor = float(rp["factor"])
            orig_max = int(rp.get("original_max_position_embeddings", 2048))
            beta_fast = float(rp.get("beta_fast", 32.0))
            beta_slow = float(rp.get("beta_slow", 1.0))
            attn_scale = 0.1 * math.log(factor) + 1.0 if factor > 1.0 else 1.0

            def find_corr_dim(n_rot: float) -> float:
                return (head_dim * math.log(orig_max / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(base))

            low = max(math.floor(find_corr_dim(beta_fast)), 0)
            high = min(math.ceil(find_corr_dim(beta_slow)), head_dim - 1)
            denom = (high - low) if high != low else 0.001
            ramp = torch.clamp((torch.arange(head_dim // 2, dtype=torch.float32) - low) / denom, 0.0, 1.0)
            extrap_factor = 1.0 - ramp
            pos_freqs = base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
            inv_freq = (1.0 / (factor * pos_freqs)) * (1.0 - extrap_factor) + (1.0 / pos_freqs) * extrap_factor
        else:
            raise ValueError(f"Unsupported rope_type: {rtype}")

        freqs = torch.outer(pos, inv_freq)  # [max_seq, head_dim/2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_seq, head_dim]
        cos = (emb.cos() * attn_scale).unsqueeze(0).unsqueeze(0).contiguous().to(device)  # [1, 1, max_seq, D]
        sin = (emb.sin() * attn_scale).unsqueeze(0).unsqueeze(0).contiguous().to(device)
        tables[layer_type] = (cos, sin)
    return tables


# ---------------------------------------------------------------------------
# Fast mmap safetensors loader -> AionInstructW4
# ---------------------------------------------------------------------------

class AionInstructW4:
    """Exact Aion-1.0-Instruct-2.3B W4A32 runtime with static KV cache and zero graph breaks."""

    _PT_DTYPE = {"U8": torch.uint8, "I8": torch.int8, "F16": torch.float16, "F32": torch.float32}

    def __init__(self, model_dir: str, device: str = "lggpu", max_seq: int = 2048):
        self.device = device
        self.max_seq = max_seq
        with open(os.path.join(model_dir, "config.json")) as f:
            self.cfg = json.load(f)
        self.n_layers = int(self.cfg["num_hidden_layers"])
        self.hidden = int(self.cfg["hidden_size"])
        self.inter = int(self.cfg["intermediate_size"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.q_dim = self.n_heads * self.head_dim      # 3072
        self.kv_dim = self.n_kv * self.head_dim        # 1024
        self.eps = float(self.cfg["rms_norm_eps"])
        self.scale = self.head_dim ** -0.5
        self.layer_types = list(self.cfg["layer_types"])
        self.sliding_window = int(self.cfg.get("sliding_window", 2048))
        eos = self.cfg.get("eos_token_id", 200020)
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.eos_ids.add(int(self.cfg.get("pad_token_id", 199999)))

        st_path = os.path.join(model_dir, "aion_1_0_2.3b_w4.safetensors")
        t0 = time.perf_counter()
        self._load_safetensors(st_path, device)
        self.rope = build_rope_tables(self.cfg, max_seq, device)
        # Pre-allocate static KV cache once: [28, 1, 8, max_seq, 128] fp32
        self.caches = [
            (
                torch.empty((1, self.n_kv, max_seq, self.head_dim), dtype=torch.float32, device=device),
                torch.empty((1, self.n_kv, max_seq, self.head_dim), dtype=torch.float32, device=device),
            )
            for _ in range(self.n_layers)
        ]
        print(
            f"[load] Aion-1.0-Instruct-2.3B W4A32 ({self.n_layers}L, 2.29B) on {device} "
            f"in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def _load_safetensors(self, path: str, device: str):
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
            data_off = 8 + hdr_len
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                mv = memoryview(mm)

                def get(name: str, dst_dev: str) -> torch.Tensor:
                    m = hdr[name]
                    s, e = m["data_offsets"]
                    dt = self._PT_DTYPE[m["dtype"]]
                    sub = mv[data_off + s : data_off + e]
                    t = torch.frombuffer(sub, dtype=dt).reshape(m["shape"])
                    out = t.clone() if dst_dev == "cpu" else t.to(dst_dev)
                    del t
                    sub.release()
                    return out

                # Host fp16 embedding (0 MiB device GTT)
                self.embed_fp16 = get("embed_tokens.fp16", "cpu")
                self.lm_head_w = get("lm_head.w4", device)
                self.lm_head_s = get("lm_head.s", device)
                self.final_norm = get("norm.weight", device)

                self.layers = []
                for i in range(self.n_layers):
                    self.layers.append({
                        "in_norm": get(f"L{i}.in_norm", device),
                        "post_norm": get(f"L{i}.post_norm", device),
                        "q_norm": get(f"L{i}.q_norm", device),
                        "k_norm": get(f"L{i}.k_norm", device),
                        "qkv_w": get(f"L{i}.qkv.w4", device),
                        "qkv_s": get(f"L{i}.qkv.s", device),
                        "o_w": get(f"L{i}.o.w4", device),
                        "o_s": get(f"L{i}.o.s", device),
                        "gu_w": get(f"L{i}.gu.w4", device),
                        "gu_s": get(f"L{i}.gu.s", device),
                        "down_w": get(f"L{i}.down.w4", device),
                        "down_s": get(f"L{i}.down.s", device),
                    })
            finally:
                mv.release()
                mm.close()

    @torch.no_grad()
    def forward_step(self, token_ids: list[int], pos: int) -> torch.Tensor:
        """Forward `S = len(token_ids)` tokens starting at KV position `pos`; return last-token logits."""
        S = len(token_ids)
        ids_cpu = torch.tensor(token_ids, dtype=torch.long)
        x = F.embedding(ids_cpu, self.embed_fp16).to(torch.float32)
        if self.device != "cpu":
            x = x.to(self.device)  # [S, 2048]

        is_causal = S > 1
        end_pos = pos + S
        for i, L in enumerate(self.layers):
            ltype = self.layer_types[i]
            cos_all, sin_all = self.rope[ltype]
            cos = cos_all[:, :, pos:end_pos, :]  # [1, 1, S, 128]
            sin = sin_all[:, :, pos:end_pos, :]

            # 1. Pre-attention RMSNorm + fused QKV W4A32
            h = torch.ops.torch_lggpu.rms_norm(x, L["in_norm"], self.eps)
            qkv = torch.ops.torch_lggpu.weight_int4pack_mm(h, L["qkv_w"], L["qkv_s"], 128)
            q_raw, k_raw, v_raw = torch.split(qkv, (self.q_dim, self.kv_dim, self.kv_dim), dim=1)

            # 2. Per-head QK-Norm (Aion / Qwen3 style) + RoPE
            q = torch.ops.torch_lggpu.rms_norm(
                q_raw.reshape(1, S, self.n_heads, self.head_dim), L["q_norm"], self.eps
            ).transpose(1, 2).contiguous()
            k = torch.ops.torch_lggpu.rms_norm(
                k_raw.reshape(1, S, self.n_kv, self.head_dim), L["k_norm"], self.eps
            ).transpose(1, 2).contiguous()
            v = v_raw.reshape(1, S, self.n_kv, self.head_dim).transpose(1, 2).contiguous()

            q = torch.ops.torch_lggpu.rope(q, cos, sin)
            k = torch.ops.torch_lggpu.rope(k, cos, sin)

            # 3. Static KV cache update + GQA attention (sliding window or full)
            ck, cv = self.caches[i]
            ck[:, :, pos:end_pos, :] = k
            cv[:, :, pos:end_pos, :] = v
            t_start = max(0, end_pos - self.sliding_window) if ltype == "sliding_attention" else 0
            k_win = ck[:, :, t_start:end_pos, :]
            v_win = cv[:, :, t_start:end_pos, :]
            attn = torch.ops.torch_lggpu.gqa_attention(q, k_win, v_win, self.scale, None, None, is_causal)
            attn_flat = attn.transpose(1, 2).contiguous().reshape(S, self.q_dim)

            # 4. O-proj + residual
            o = torch.ops.torch_lggpu.weight_int4pack_mm(attn_flat, L["o_w"], L["o_s"], 128)
            x = x + o

            # 5. Post-attention RMSNorm + fused Gate/Up + SwiGLU + Down + residual
            h2 = torch.ops.torch_lggpu.rms_norm(x, L["post_norm"], self.eps)
            gu = torch.ops.torch_lggpu.weight_int4pack_mm(h2, L["gu_w"], L["gu_s"], 128)
            gate, up = torch.split(gu, (self.inter, self.inter), dim=1)
            act = torch.ops.torch_lggpu.swiglu(gate, up)
            down = torch.ops.torch_lggpu.weight_int4pack_mm(act, L["down_w"], L["down_s"], 128)
            x = x + down

        # 6. Final RMSNorm + tied W4A32 lm_head (only last token needed!)
        x_last = torch.ops.torch_lggpu.rms_norm(x[-1:, :], self.final_norm, self.eps)
        logits = torch.ops.torch_lggpu.weight_int4pack_mm(x_last, self.lm_head_w, self.lm_head_s, 128)
        return logits[0]


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def generate(model: AionInstructW4, tok: TokenizerJsonBPE, user_msg: str, max_tokens: int = 96,
             stream: bool = True, prefix: str = "Assistant> "):
    prompt = tok.format_aion_prompt(user_msg)
    ids = tok.encode(prompt)
    t_p0 = time.perf_counter()
    logits = model.forward_step(ids, 0)
    t_pre = (time.perf_counter() - t_p0) * 1e3
    pos = len(ids)

    nxt = int(logits.argmax().item())
    gen_ids: list[int] = []
    step_ms: list[float] = []
    if stream:
        sys.stdout.write(prefix)
        sys.stdout.flush()

    while len(gen_ids) < max_tokens and nxt not in model.eos_ids:
        gen_ids.append(nxt)
        if stream:
            sys.stdout.write(tok.decode([nxt], skip_special=True))
            sys.stdout.flush()
        if len(gen_ids) >= max_tokens or pos >= model.max_seq - 1:
            break
        t0 = time.perf_counter()
        logits = model.forward_step([nxt], pos)
        step_ms.append((time.perf_counter() - t0) * 1e3)
        pos += 1
        nxt = int(logits.argmax().item())

    if stream:
        sys.stdout.write("\n")
        sys.stdout.flush()
    avg_dec = sum(step_ms) / len(step_ms) if step_ms else 0.0
    return {
        "prompt_len": len(ids),
        "gen_ids": gen_ids,
        "text": tok.decode(gen_ids, skip_special=True),
        "prefill_ms": t_pre,
        "prefill_tps": len(ids) * 1000.0 / t_pre if t_pre > 0 else 0.0,
        "decode_ms": avg_dec,
        "decode_tps": 1000.0 / avg_dec if avg_dec > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Microsoft Aion-1.0-Instruct-2.3B W4A32 Q&A demo on LG200")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/aion-1.0-w4"))
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--compare-cpu", type=int, default=0, help="Verify first N tokens against CPU reference")
    ap.add_argument("--mma-prefill", action="store_true", help="Enable W4->INT8 dynamic MMA prefill (gemm32_1024)")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument(
        "--prompts",
        nargs="*",
        default=[
            "Solve step by step: What is 17 * 24 + 13? Give the final answer clearly.",
            "用简洁的中文解释什么是 GPU 统一内存架构（UMA），列出两个优点。",
            "Write a short Python function to check if a number is prime.",
        ],
    )
    args = ap.parse_args()

    t_tok0 = time.perf_counter()
    tok = TokenizerJsonBPE(os.path.join(args.model_dir, "tokenizer.json"))
    print(f"[tok] loaded o200k BPE tokenizer ({len(tok.id_to_tok)} vocab) in {time.perf_counter()-t_tok0:.2f}s", flush=True)

    cpu_ref_ids = None
    if args.compare_cpu > 0:
        m_cpu = AionInstructW4(args.model_dir, device="cpu", max_seq=512)
        res_cpu = generate(m_cpu, tok, args.prompts[0], max_tokens=args.compare_cpu, stream=False)
        cpu_ref_ids = res_cpu["gen_ids"]
        print(
            f"[CPU ref] prefill={res_cpu['prefill_ms']:.1f}ms ({res_cpu['prefill_tps']:.1f} tok/s) "
            f"decode={res_cpu['decode_ms']:.1f}ms/tok ({res_cpu['decode_tps']:.2f} tok/s) ids[:8]={cpu_ref_ids[:8]}",
            flush=True,
        )
        del m_cpu
        gc.collect()

    if args.mma_prefill:
        torch_lggpu.set_prefill_mma(True)
    else:
        torch_lggpu.set_prefill_mma(False)

    model = AionInstructW4(args.model_dir, device="lggpu", max_seq=2048)

    # Warmup 2 decode steps to pack all 1,247 MiB of W4A32 weights into BIOS 2 GB VRAM
    t_w0 = time.perf_counter()
    _ = model.forward_step([199999], 0)
    _ = model.forward_step([199999], 1)
    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"[warmup] VRAM weight pack done in {time.perf_counter()-t_w0:.2f}s | "
        f"vram_pack={v_pack/(1<<20):.0f} MiB  gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f} MiB  "
        f"peak_rss={peak_rss_mb():.0f} MB",
        flush=True,
    )

    if args.interactive:
        print("\n=== Microsoft Aion-1.0-Instruct-2.3B on LG200 (type 'quit' to exit) ===", flush=True)
        while True:
            try:
                user_msg = input("\nUser> ").strip()
            except EOFError:
                break
            if not user_msg or user_msg.lower() in ("quit", "exit"):
                break
            res = generate(model, tok, user_msg, max_tokens=args.max_tokens, stream=True)
            print(
                f"  [stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
                f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
                f"({res['decode_tps']:.2f} tok/s) | gen={len(res['gen_ids'])} tok",
                flush=True,
            )
        return

    print("\n=== Microsoft Aion-1.0-Instruct-2.3B (W4A32 v13u) Live Q&A on LG200 ===", flush=True)
    for idx, user_msg in enumerate(args.prompts):
        print(f"\n--- Prompt {idx + 1}: {user_msg} ---", flush=True)
        res = generate(model, tok, user_msg, max_tokens=args.max_tokens, stream=True)
        print(
            f"[stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
            f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
            f"({res['decode_tps']:.2f} tok/s) | gen={len(res['gen_ids'])} tok",
            flush=True,
        )
        if idx == 0 and cpu_ref_ids is not None:
            n_cmp = min(len(cpu_ref_ids), len(res["gen_ids"]))
            exact = res["gen_ids"][:n_cmp] == cpu_ref_ids[:n_cmp]
            print(
                f"[parity vs CPU] first {n_cmp} tokens exact_match={exact} "
                f"(dev={res['gen_ids'][:8]} cpu={cpu_ref_ids[:8]})",
                flush=True,
            )

    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"\n[summary] carrier=LG200 model=Aion-1.0-Instruct-2.3B quant=W4A32 "
        f"vram_pack={v_pack/(1<<20):.0f}MiB gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f}MiB "
        f"peak_rss={peak_rss_mb():.0f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
