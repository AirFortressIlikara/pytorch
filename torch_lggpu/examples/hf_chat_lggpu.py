"""Universal zero-model-code HuggingFace LLM runner on LG200 (`torch_lggpu`).

Works on ANY standard HuggingFace causal LM directory (single-file or sharded `.safetensors`,
e.g. Qwen3-1.7B, Qwen2.5-3B, Llama-3, Mistral) using ONLY universal APIs:
  - `transformers.AutoTokenizer.from_pretrained` + `apply_chat_template`
  - `torch_lggpu.from_pretrained_lggpu(AutoModelForCausalLM, ...)` (meta-init -> stream W4/INT8
    quantize directly into LG200's 2 GB BIOS VRAM -> <1s zero-wait single-copy structural fusion)
  - Official HuggingFace `model.generate(...)` AND streaming `FP16StaticCache` / `StaticCache`

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
      python3 ~/hf_chat_lggpu.py --model-dir ~/models/Qwen3-1.7B --max-tokens 96 --fp16-kv
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
      python3 ~/hf_chat_lggpu.py --model-dir ~/models/Qwen3-1.7B --interactive --fp16-kv 2>/dev/null
"""

import argparse
import sys
import time

import torch

# Prove PyTorch plugin autoload works BEFORE importing torch_lggpu
assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"

import torch_lggpu
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, StaticCache
except ImportError:  # Allow `--help` without HuggingFace installed
    AutoModelForCausalLM = AutoTokenizer = StaticCache = None


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def format_prompt(tok, user_msg: str, enable_thinking: bool = False) -> str:
    msgs = [{"role": "user", "content": user_msg}]
    try:
        return tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return user_msg


def run_hf_generate(model, tok, user_msg: str, max_tokens: int, enable_thinking: bool) -> dict:
    """Verify official unmodified HuggingFace `model.generate(...)` on LG200."""
    prompt = format_prompt(tok, user_msg, enable_thinking=enable_thinking)
    inputs = tok(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to("lggpu")
    attn_mask = inputs["attention_mask"].to("lggpu")
    t0 = time.perf_counter()
    with torch.no_grad():
        out_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attn_mask,
            max_new_tokens=max_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.eos_token_id,
        )
    dt = (time.perf_counter() - t0) * 1e3
    gen = out_ids[0, input_ids.shape[1] :].tolist()
    return {
        "prompt_len": int(input_ids.shape[1]),
        "gen_len": len(gen),
        "total_ms": dt,
        "text": tok.decode(gen, skip_special_tokens=True),
    }


def stream_chat(
    model,
    tok,
    user_msg: str,
    max_tokens: int,
    max_cache_len: int,
    fp16_kv: bool,
    enable_thinking: bool,
    stream: bool = True,
) -> dict:
    prompt = format_prompt(tok, user_msg, enable_thinking=enable_thinking)
    ids = tok.encode(prompt, add_special_tokens=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device="lggpu")
    cache = (
        torch_lggpu.FP16StaticCache(config=model.config, max_cache_len=max_cache_len)
        if fp16_kv
        else StaticCache(config=model.config, max_cache_len=max_cache_len)
    )
    eos_ids = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    cfg_eos = getattr(model.config, "eos_token_id", None)
    if isinstance(cfg_eos, list):
        eos_ids.update(int(x) for x in cfg_eos)
    elif cfg_eos is not None:
        eos_ids.add(int(cfg_eos))

    with torch.no_grad():
        t_p0 = time.perf_counter()
        out = torch_lggpu.prefill_chunked(model, input_ids, cache, chunk_size=512)
        t_pre = (time.perf_counter() - t_p0) * 1e3
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        pos = len(ids)

        gen_ids: list[int] = []
        step_ms: list[float] = []
        printed_text = ""
        if stream:
            sys.stdout.write("Assistant> ")
            sys.stdout.flush()

        while len(gen_ids) < max_tokens:
            tid = int(nxt.item())
            if tid in eos_ids:
                break
            gen_ids.append(tid)
            if stream:
                full_text = tok.decode(gen_ids, skip_special_tokens=True)
                if not full_text.endswith("\ufffd") and len(full_text) > len(printed_text):
                    sys.stdout.write(full_text[len(printed_text) :])
                    sys.stdout.flush()
                    printed_text = full_text
            if len(gen_ids) >= max_tokens or pos >= max_cache_len - 1:
                break
            cpos = torch.tensor([pos], dtype=torch.long, device="lggpu")
            t0 = time.perf_counter()
            out = model(input_ids=nxt, past_key_values=cache, cache_position=cpos, use_cache=True)
            step_ms.append((time.perf_counter() - t0) * 1e3)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            pos += 1

    if stream:
        sys.stdout.write("\n")
        sys.stdout.flush()
    avg_dec = sum(step_ms) / len(step_ms) if step_ms else 0.0
    return {
        "prompt_len": len(ids),
        "gen_ids": gen_ids,
        "text": tok.decode(gen_ids, skip_special_tokens=True),
        "prefill_ms": t_pre,
        "prefill_tps": len(ids) * 1000.0 / t_pre if t_pre > 0 else 0.0,
        "decode_ms": avg_dec,
        "decode_tps": 1000.0 / avg_dec if avg_dec > 0 else 0.0,
    }


def main():
    ap = argparse.ArgumentParser(description="Universal zero-script HuggingFace LLM runner on LG200")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--cache-path", default=None, help="Optional pre-quantized safetensors cache (~2s startup)")
    ap.add_argument("--quant", default="int4", choices=["int4", "int8"])
    ap.add_argument("--max-tokens", type=int, default=96)
    ap.add_argument("--max-cache-len", type=int, default=4096)
    ap.add_argument("--fp16-kv", action="store_true", help="Use FP16StaticCache (2x smaller KV RAM)")
    ap.add_argument("--no-mma-prefill", action="store_true")
    ap.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode")
    ap.add_argument("--test-hf-generate", action="store_true", help="Also verify official HF model.generate()")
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

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    print(f"[tok] {type(tok).__name__} (vocab={len(tok)}) loaded in {time.perf_counter()-t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    model = torch_lggpu.from_pretrained_lggpu(
        AutoModelForCausalLM,
        args.model_dir,
        quant=args.quant,
        device="lggpu",
        compile_model=True,
        mma_prefill=not args.no_mma_prefill,
        host_fp16_embed=True,
        cache_path=args.cache_path,
    )
    print(
        f"[load] {type(model).__name__} ({args.quant.upper()}, zero-wait structural fusion) "
        f"streamed in {time.perf_counter()-t0:.2f}s | peak_rss={peak_rss_mb():.0f} MB",
        flush=True,
    )

    # Warmup 2 decode steps to pack all weights into BIOS 2 GB VRAM once
    t_w0 = time.perf_counter()
    with torch.no_grad():
        wc = (
            torch_lggpu.FP16StaticCache(config=model.config, max_cache_len=64)
            if args.fp16_kv
            else StaticCache(config=model.config, max_cache_len=64)
        )
        w_id = torch.tensor([[1]], dtype=torch.long, device="lggpu")
        _ = model(input_ids=w_id, past_key_values=wc, cache_position=torch.tensor([0], device="lggpu"), use_cache=True)
        _ = model(input_ids=w_id, past_key_values=wc, cache_position=torch.tensor([1], device="lggpu"), use_cache=True)
    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"[warmup] VRAM weight pack done in {time.perf_counter()-t_w0:.2f}s | "
        f"vram_pack={v_pack/(1<<20):.0f} MiB  gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f} MiB  "
        f"peak_rss={peak_rss_mb():.0f} MB",
        flush=True,
    )

    if args.test_hf_generate:
        print("\n=== Official HF model.generate() Verification ===", flush=True)
        g = run_hf_generate(model, tok, "What is 6 * 7? Answer with just the number.", 16, args.thinking)
        print(
            f"  [model.generate] prompt={g['prompt_len']} tok | gen={g['gen_len']} tok | "
            f"total={g['total_ms']:.1f}ms | text={g['text']!r}",
            flush=True,
        )

    if args.interactive:
        print(f"\n=== {type(model).__name__} on LG200 (type 'quit' to exit) ===", flush=True)
        while True:
            try:
                user_msg = input("\nUser> ").strip()
            except EOFError:
                break
            if not user_msg or user_msg.lower() in ("quit", "exit"):
                break
            res = stream_chat(
                model, tok, user_msg, args.max_tokens, args.max_cache_len, args.fp16_kv, args.thinking, True
            )
            print(
                f"  [stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
                f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
                f"({res['decode_tps']:.2f} tok/s) | gen={len(res['gen_ids'])} tok",
                flush=True,
            )
        return

    print(f"\n=== {type(model).__name__} ({args.quant.upper()}, fp16_kv={args.fp16_kv}) Live Q&A on LG200 ===", flush=True)
    for idx, user_msg in enumerate(args.prompts):
        print(f"\n--- Prompt {idx + 1}: {user_msg} ---", flush=True)
        res = stream_chat(
            model, tok, user_msg, args.max_tokens, args.max_cache_len, args.fp16_kv, args.thinking, True
        )
        print(
            f"[stats] prompt={res['prompt_len']} tok | prefill={res['prefill_ms']:.1f}ms "
            f"({res['prefill_tps']:.1f} tok/s) | decode={res['decode_ms']:.1f}ms/tok "
            f"({res['decode_tps']:.2f} tok/s) | gen={len(res['gen_ids'])} tok",
            flush=True,
        )

    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"\n[summary] carrier=LG200 model={type(model).__name__} quant={args.quant.upper()} "
        f"fp16_kv={args.fp16_kv} vram_pack={v_pack/(1<<20):.0f}MiB "
        f"gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f}MiB peak_rss={peak_rss_mb():.0f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
