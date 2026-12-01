"""End-to-end verification of torch_lggpu's 3 universal HuggingFace pillars on LG200:

  1. Real pure-Python `tokenizers` + `jinja2` -> unmodified `AutoTokenizer.from_pretrained`
     + `apply_chat_template` on real 200k-vocab `Aion-1.0-Instruct-2.3B/tokenizer.json`.
  2. Generic streaming `safetensors` W4A32/INT8 loader (`torch_lggpu.from_pretrained_lggpu`
     + `HostFP16Embedding`) on unmodified HF `AutoModelForCausalLM` (Qwen2 + Qwen3 + Llama3)
     with meta-init, tied lm_head handling, and zero model-specific scripts.
  3. Native UMA `aten::index_copy_` + `gqa_attention` prefix-valid StaticCache fast path ->
     A/B benchmark of unmodified 28L 1.5B HF `Qwen2ForCausalLM` with `DynamicCache` vs
     `StaticCache` under `torch.compile("lggpu")`, proving exact token parity and speedup.

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 ~/universal_hf_bench.py
"""

import gc
import os
import shutil
import tempfile
import time

import torch
import torch.nn.functional as F

# Prove PyTorch plugin autoload works BEFORE importing torch_lggpu
assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"

import torch_lggpu
from safetensors.torch import save_file
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DynamicCache,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    StaticCache,
)


def test_pillar1_autotokenizer(aion_dir: str) -> None:
    print("\n=== Pillar 1: Unmodified HF AutoTokenizer + apply_chat_template ===", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(aion_dir, use_fast=True)
    dt = time.perf_counter() - t0
    msgs = [{"role": "user", "content": "用简洁的中文解释 UMA，17 * 24 + 13 = ?"}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    batch = tok(
        [prompt, "Hello LG200 PyTorch!"],
        padding=True,
        return_tensors="pt",
    )
    ids0 = tok.encode(prompt, add_special_tokens=False)
    dec0 = tok.decode(ids0, skip_special_tokens=False)
    print(
        f"  loaded {type(tok).__name__} (vocab={len(tok)}) in {dt:.2f}s | "
        f"prompt_toks={len(ids0)} | batch_shape={tuple(batch['input_ids'].shape)} | "
        f"exact_roundtrip={dec0 == prompt}",
        flush=True,
    )
    assert dec0 == prompt, f"roundtrip mismatch: {dec0!r} vs {prompt!r}"
    assert batch["input_ids"].shape[0] == 2
    assert "<|user|>" in prompt and "<|assistant|>" in prompt
    print("  PASS Pillar 1 (AutoTokenizer + apply_chat_template)", flush=True)


def test_pillar2_streaming_loader() -> None:
    print("\n=== Pillar 2: Generic Streaming safetensors Loader (from_pretrained_lggpu) ===", flush=True)
    torch.manual_seed(42)
    configs = [
        (
            "Qwen2-4L (tied)",
            Qwen2ForCausalLM,
            Qwen2Config(
                vocab_size=2048,
                hidden_size=512,
                intermediate_size=1024,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                tie_word_embeddings=True,
            ),
        ),
        (
            "Qwen3-4L (QK-Norm, untied)",
            Qwen3ForCausalLM,
            Qwen3Config(
                vocab_size=2048,
                hidden_size=512,
                intermediate_size=1024,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                head_dim=64,
                tie_word_embeddings=False,
            ),
        ),
        (
            "Llama3-4L (untied)",
            LlamaForCausalLM,
            LlamaConfig(
                vocab_size=2048,
                hidden_size=512,
                intermediate_size=1024,
                num_hidden_layers=4,
                num_attention_heads=8,
                num_key_value_heads=2,
                tie_word_embeddings=False,
            ),
        ),
    ]

    for label, cls, cfg in configs:
        tmpdir = tempfile.mkdtemp(prefix="lggpu_st_")
        try:
            ref = cls(cfg).eval()
            cfg.save_pretrained(tmpdir)
            sd = {k: v.to(torch.bfloat16) for k, v in ref.state_dict().items()}
            if getattr(cfg, "tie_word_embeddings", False) and "lm_head.weight" in sd:
                del sd["lm_head.weight"]
            save_file(sd, os.path.join(tmpdir, "model.safetensors"))

            # CPU quantized reference from the exact same bf16 weights
            ref_bf16 = cls(cfg).eval()
            torch_lggpu.load_safetensors_quantized_(
                ref_bf16, tmpdir, quant="int4", group_size=128, device="cpu", host_fp16_embed=True
            )
            ids = torch.tensor([[1, 42, 17, 99, 5, 13]], dtype=torch.long)
            with torch.no_grad():
                y_cpu = ref_bf16(input_ids=ids, use_cache=False).logits

            # 1-line generic streaming load + compile on LG200
            t0 = time.perf_counter()
            dev_m = torch_lggpu.from_pretrained_lggpu(
                AutoModelForCausalLM,
                tmpdir,
                quant="int4",
                group_size=128,
                device="lggpu",
                compile_model=True,
                mma_prefill=False,
                host_fp16_embed=True,
            )
            t_load = (time.perf_counter() - t0) * 1e3
            with torch.no_grad():
                y_dev = dev_m(input_ids=ids.to("lggpu"), use_cache=False).logits.cpu()

            rel = (y_cpu - y_dev).norm().item() / (y_cpu.norm().item() + 1e-12)
            top1_ok = bool((y_cpu[0, -1].argmax() == y_dev[0, -1].argmax()).item())
            print(
                f"  {label:28s} load+compile={t_load:6.1f}ms  rel={rel:.2e}  top1_match={top1_ok}",
                flush=True,
            )
            assert rel < 1e-4 and top1_ok, f"{label} mismatch rel={rel}"
            del dev_m, ref, ref_bf16
            gc.collect()
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)
    print("  PASS Pillar 2 (Generic streaming safetensors W4A32 loader)", flush=True)


def test_pillar3_static_cache() -> None:
    print("\n=== Pillar 3: Native UMA index_copy_ + StaticCache Zero-Break Decode ===", flush=True)
    # 3a. Bit-exact unit check on aten::index_copy_ and StaticCache prefix-mask GQA
    buf_c = torch.zeros((1, 8, 256, 128), dtype=torch.float32)
    src_c = torch.randn((1, 8, 1, 128), dtype=torch.float32)
    pos_c = torch.tensor([37], dtype=torch.long)
    buf_d = buf_c.to("lggpu")
    buf_c.index_copy_(2, pos_c, src_c)
    buf_d.index_copy_(2, pos_c.to("lggpu"), src_c.to("lggpu"))
    assert torch.equal(buf_c, buf_d.cpu()), "index_copy_ mismatch!"

    q_c = torch.randn((1, 12, 1, 128), dtype=torch.float32)
    k_c = torch.randn((1, 2, 256, 128), dtype=torch.float32)
    v_c = torch.randn((1, 2, 256, 128), dtype=torch.float32)
    mask_c = torch.full((1, 1, 1, 256), float("-inf"), dtype=torch.float32)
    mask_c[:, :, :, :38] = 0.0
    y_ref = F.scaled_dot_product_attention(
        q_c, k_c[:, :, :38, :].repeat_interleave(6, dim=1), v_c[:, :, :38, :].repeat_interleave(6, dim=1)
    )
    y_sc = torch.ops.torch_lggpu.gqa_attention(
        q_c.to("lggpu"), k_c.to("lggpu"), v_c.to("lggpu"), None, mask_c.to("lggpu"), None, False
    ).cpu()
    rel_gqa = (y_ref - y_sc).norm().item() / (y_ref.norm().item() + 1e-12)
    print(f"  unit checks: index_copy_ exact=True  StaticCache-GQA rel={rel_gqa:.2e}", flush=True)
    assert rel_gqa < 1e-5, f"StaticCache GQA rel={rel_gqa}"

    # 3b. Unmodified HF Qwen2ForCausalLM (28L, 1.5B dimensions, W4A32 + HostFP16Embedding):
    #     A/B DynamicCache vs StaticCache under torch.compile("lggpu")
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=151936,
        hidden_size=1536,
        intermediate_size=8960,
        num_hidden_layers=28,
        num_attention_heads=12,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    cfg._attn_implementation = "sdpa"
    # Build quantized 28L 1.5B model directly on meta -> stream random W4 weights (same shape as real 1.5B)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(cfg)
    model.eval()
    # Materialize weights directly in W4A32 + HostFP16Embedding (0 peak fp32 1.5B RAM!)
    def _init_w4(mod: torch.nn.Module):
        for name, child in list(mod.named_children()):
            if isinstance(child, torch.nn.Embedding):
                w = torch.randn((child.num_embeddings, child.embedding_dim), dtype=torch.float16) * 0.02
                setattr(mod, name, torch_lggpu.HostFP16Embedding(w, out_device="lggpu"))
            elif isinstance(child, torch.nn.Linear):
                n, k = child.out_features, child.in_features
                wp = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="lggpu")
                sc = torch.full((n, k // 128), 0.005, dtype=torch.float32, device="lggpu")
                b = torch.zeros(n, dtype=torch.float32, device="lggpu") if child.bias is not None else None
                setattr(mod, name, torch_lggpu.Int4Linear.from_packed(wp, sc, b, group_size=128))
            else:
                _init_w4(child)
        for pname, p in list(mod._parameters.items()):
            if p is not None and p.is_meta:
                mod._parameters[pname] = torch.nn.Parameter(
                    torch.ones(p.shape, dtype=torch.float32, device="lggpu"), requires_grad=False
                )
        if any(b is not None and b.is_meta for b in mod.buffers(recurse=False)):
            if len(list(mod.parameters(recurse=False))) == 0:
                fresh = type(mod)(cfg).to("lggpu")
                for bname, buf in fresh._buffers.items():
                    mod._buffers[bname] = buf
            else:
                for bname, buf in list(mod._buffers.items()):
                    if buf is not None and buf.is_meta:
                        mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device="lggpu")

    _init_w4(model)
    torch_lggpu.set_prefill_mma(True)

    # A: DynamicCache (compile_lggpu_model_ with dynamic=True)
    torch_lggpu.compile_lggpu_model_(model, dynamic=True)
    prompt = torch.randint(10, 5000, (1, 64), dtype=torch.long, device="lggpu")

    with torch.no_grad():
        dyn_cache = DynamicCache()
        # Warmup prefill + decode so VRAM pack is warm for fair A/B
        _ = model(input_ids=prompt, past_key_values=dyn_cache, use_cache=True)
        dyn_cache = DynamicCache()
        t0 = time.perf_counter()
        out_p_dyn = model(input_ids=prompt, past_key_values=dyn_cache, use_cache=True)
        t_pre_dyn = (time.perf_counter() - t0) * 1e3
        nxt = out_p_dyn.logits[:, -1:, :].argmax(dim=-1)
        dyn_ids = [int(nxt.item())]
        dyn_ts = []
        for step in range(8):
            t0 = time.perf_counter()
            out_d = model(input_ids=nxt, past_key_values=dyn_cache, use_cache=True)
            dt = (time.perf_counter() - t0) * 1e3
            if step >= 2:
                dyn_ts.append(dt)
            nxt = out_d.logits[:, -1:, :].argmax(dim=-1)
            dyn_ids.append(int(nxt.item()))

    # B: StaticCache (same compiled model, zero torch.cat allocations, native UMA index_copy_ + prefix GQA!)
    with torch.no_grad():
        st_cache = StaticCache(config=cfg, max_cache_len=256)
        cpos_pre = torch.arange(64, dtype=torch.long, device="lggpu")
        t0 = time.perf_counter()
        out_p_st = model(input_ids=prompt, past_key_values=st_cache, cache_position=cpos_pre, use_cache=True)
        t_pre_st = (time.perf_counter() - t0) * 1e3
        nxt_s = out_p_st.logits[:, -1:, :].argmax(dim=-1)
        st_ids = [int(nxt_s.item())]
        st_ts = []
        for step in range(8):
            cpos = torch.tensor([64 + step], dtype=torch.long, device="lggpu")
            t0 = time.perf_counter()
            out_s = model(input_ids=nxt_s, past_key_values=st_cache, cache_position=cpos, use_cache=True)
            dt = (time.perf_counter() - t0) * 1e3
            if step >= 2:
                st_ts.append(dt)
            nxt_s = out_s.logits[:, -1:, :].argmax(dim=-1)
            st_ids.append(int(nxt_s.item()))

    avg_dyn = sum(dyn_ts) / len(dyn_ts)
    avg_st = sum(st_ts) / len(st_ts)
    v_chunk, v_used, v_cnt, v_pack = torch_lggpu.vram_state()
    print(
        f"  HF Qwen2-1.5B-28L W4A32 (unmodified):\n"
        f"    DynamicCache: prefill64={t_pre_dyn:6.1f}ms  "
        f"decode={avg_dyn:6.1f}ms/tok ({1000/avg_dyn:.2f} tok/s)  ids={dyn_ids[:6]}\n"
        f"    StaticCache : prefill64={t_pre_st:6.1f}ms  decode={avg_st:6.1f}ms/tok ({1000/avg_st:.2f} tok/s)  ids={st_ids[:6]}\n"
        f"    parity={dyn_ids == st_ids}  StaticCache speedup={avg_dyn/avg_st:.2f}x  "
        f"vram_pack={v_pack/(1<<20):.0f}MiB  gtt_pack={torch_lggpu.pack_bytes()/(1<<20):.0f}MiB",
        flush=True,
    )
    assert dyn_ids == st_ids, f"DynamicCache vs StaticCache token mismatch: {dyn_ids} vs {st_ids}"
    print("  PASS Pillar 3 (StaticCache zero-break decode on unmodified 28L HF Qwen2)", flush=True)


if __name__ == "__main__":
    test_pillar1_autotokenizer(os.path.expanduser("~/models/aion-1.0-w4"))
    test_pillar2_streaming_loader()
    test_pillar3_static_cache()
    print("\nALL_3_UNIVERSAL_PILLARS_PASS", flush=True)
