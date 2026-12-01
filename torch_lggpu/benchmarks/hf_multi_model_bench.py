"""Multi-architecture real HuggingFace `transformers` validation on LG200 (G11).

Deliberately does NOT `import torch_lggpu` before touching `device="lggpu"` to
prove PyTorch `torch.backends` autoload works out of the box.

Validates 5 genuinely distinct real `transformers` architectures end-to-end
(accuracy vs CPU + eager vs `torch.compile(backend="lggpu")` latency):
  1. Qwen2ForCausalLM   (GQA 12q/2kv, head_dim=128, RMSNorm + SwiGLU + RoPE, hidden=1536, inter=8960)
  2. LlamaForCausalLM   (GQA 32q/8kv, head_dim=64,  RMSNorm + SwiGLU + RoPE, hidden=2048, inter=8192)
  3. MistralForCausalLM (GQA 16q/4kv, head_dim=128, k=6144->8192 K-padding,  hidden=2048, inter=6144)
  4. GPT2LMHeadModel    (MHA 16q/16kv, Conv1D + LayerNorm + GELU, k=1024/4096, odd vocab=50257 N-padding)
  5. ViTModel           (Vision Transformer: Conv2d patch embed + LayerNorm + GELU + fp32 Linear S=197)

    carrier = LG200
    submit  = KCD/1 + VRAM GEMV / fp32 tile GEMM + torch.compile("lggpu") LSX UMA fusion
    kernel  = gemv_i8_f32_v9/v10_c2/v7 + fgemm32_k* (zero new GPU images)
"""

import gc
import os
import sys
import time

import torch

# Prove autoload registered `lggpu` BEFORE importing torch_lggpu explicitly:
assert torch._C._get_privateuse1_backend_name() == "lggpu", "autoload failed!"
assert torch.accelerator.is_available(), "torch.accelerator not available!"

import torch_lggpu  # only for quantize_int8_ / vram_state helpers
import transformers
from transformers import (
    BertConfig,
    BertModel,
    DynamicCache,
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    MistralConfig,
    MistralForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
    ViTConfig,
    ViTModel,
)


def make_causal_past(num_layers, kv_heads, past_len, head_dim, device):
    cache = DynamicCache()
    for li in range(num_layers):
        k = torch.randn(1, kv_heads, past_len, head_dim, device=device) * 0.1
        v = torch.randn(1, kv_heads, past_len, head_dim, device=device) * 0.1
        cache.update(k, v, li)
    return cache


def bench_causal_lm(name, model_cpu, kv_heads, head_dim, past_len=256, steps=5):
    model_cpu.eval()
    quant_mode = os.environ.get("HF_QUANT", "int8").lower()
    if quant_mode == "int4":
        n_q = torch_lggpu.quantize_int4_(model_cpu, group_size=128, min_in_features=256)
    else:
        n_q = torch_lggpu.quantize_int8_(model_cpu, min_in_features=256)
    num_layers = model_cpu.config.num_hidden_layers if hasattr(model_cpu.config, "num_hidden_layers") else model_cpu.config.n_layer
    torch.manual_seed(42)
    tok = torch.tensor([[17]], dtype=torch.long)

    # 1. CPU reference (same quantized weights, same initial past)
    with torch.no_grad():
        past_cpu = make_causal_past(num_layers, kv_heads, past_len, head_dim, "cpu")
        t0 = time.perf_counter()
        ref_ids = []
        cur = tok
        for _ in range(steps):
            out = model_cpu(input_ids=cur, past_key_values=past_cpu, use_cache=True)
            logits_ref = out.logits[:, -1, :]
            nxt = int(logits_ref.argmax(dim=-1).item())
            ref_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long)
        cpu_ms = (time.perf_counter() - t0) / steps * 1e3

    # 2. Move to lggpu and compile each transformer block with backend="lggpu"
    model_dev = model_cpu.to("lggpu")
    blocks = (
        model_dev.model.layers
        if hasattr(model_dev, "model") and hasattr(model_dev.model, "layers")
        else model_dev.transformer.h
    )
    compiled_blocks = [torch.compile(b, backend="lggpu", dynamic=True) for b in blocks]
    if hasattr(model_dev, "model") and hasattr(model_dev.model, "layers"):
        for i, cb in enumerate(compiled_blocks):
            model_dev.model.layers[i] = cb
    else:
        for i, cb in enumerate(compiled_blocks):
            model_dev.transformer.h[i] = cb

    with torch.no_grad():
        # Warmup (2 steps so dynamic KV-cache shape is compiled & VRAM weight pack completes)
        past_w = make_causal_past(num_layers, kv_heads, past_len, head_dim, "lggpu")
        for _ in range(2):
            _ = model_dev(input_ids=tok.to("lggpu"), past_key_values=past_w, use_cache=True)
        del past_w

        # Exact parity run against CPU (fresh seed so past matches CPU bit-for-bit)
        torch.manual_seed(42)
        past_dev = make_causal_past(num_layers, kv_heads, past_len, head_dim, "lggpu")
        dev_ids = []
        cur = tok.to("lggpu")
        t0 = time.perf_counter()
        for _ in range(steps):
            out = model_dev(input_ids=cur, past_key_values=past_dev, use_cache=True)
            logits_dev = out.logits[:, -1, :]
            nxt = int(logits_dev.argmax(dim=-1).item())
            dev_ids.append(nxt)
            cur = torch.tensor([[nxt]], dtype=torch.long, device="lggpu")
        dev_ms = (time.perf_counter() - t0) / steps * 1e3
        ld = logits_dev.cpu()
        maxabs = float((ld - logits_ref).abs().max())
        scale = float(logits_ref.abs().max())
        rel = maxabs / scale if scale > 0 else 0.0
        vram_chunks_b, vram_used_b, _, vram_pack_b = torch_lggpu.vram_state()

    ok = (dev_ids == ref_ids) and (rel < 5e-3)
    print(
        f"{name:22s} layers={num_layers:2d} int8_ops={n_q:3d} past={past_len:4d} | "
        f"dev={dev_ms:7.2f} ms  cpu={cpu_ms:7.2f} ms  speedup={cpu_ms/dev_ms:5.2f}x | "
        f"rel={rel:.2e} tokens_match={dev_ids==ref_ids} ({'PASS' if ok else 'FAIL'}) "
        f"vram_pack={vram_pack_b/(1<<20):.0f}MiB"
    )
    if not ok:
        print(f"  ref_ids={ref_ids}  dev_ids={dev_ids}  maxabs={maxabs:.4e}")
    del model_dev, past_dev, blocks, compiled_blocks
    torch._dynamo.reset()
    gc.collect()
    return ok


def bench_vit(name, model_cpu, seq_iters=5):
    model_cpu.eval()
    torch.manual_seed(42)
    pix = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(1):
            ref = model_cpu(pixel_values=pix).last_hidden_state
        t0 = time.perf_counter()
        for _ in range(seq_iters):
            ref = model_cpu(pixel_values=pix).last_hidden_state
        cpu_ms = (time.perf_counter() - t0) / seq_iters * 1e3

    model_dev = model_cpu.to("lggpu")
    for i, layer in enumerate(model_dev.encoder.layer):
        model_dev.encoder.layer[i] = torch.compile(layer, backend="lggpu")
    pix_d = pix.to("lggpu")
    with torch.no_grad():
        for _ in range(2):
            got = model_dev(pixel_values=pix_d).last_hidden_state
        t0 = time.perf_counter()
        for _ in range(seq_iters):
            got = model_dev(pixel_values=pix_d).last_hidden_state
        dev_ms = (time.perf_counter() - t0) / seq_iters * 1e3
        gc_cpu = got.cpu()
        maxabs = float((gc_cpu - ref).abs().max())
        scale = float(ref.abs().max())
        rel = maxabs / scale if scale > 0 else 0.0
    ok = rel < 1e-4
    print(
        f"{name:22s} layers={model_cpu.config.num_hidden_layers:2d} fp32_enc seq=197   | "
        f"dev={dev_ms:7.2f} ms  cpu={cpu_ms:7.2f} ms  speedup={cpu_ms/dev_ms:5.2f}x | "
        f"rel={rel:.2e} ({'PASS' if ok else 'FAIL'})"
    )
    del model_dev, pix_d
    torch._dynamo.reset()
    gc.collect()
    return ok


def bench_bert(name, model_cpu, seq_len=192, seq_iters=5):
    model_cpu.eval()
    torch.manual_seed(42)
    ids = torch.randint(0, model_cpu.config.vocab_size, (1, seq_len), dtype=torch.long)
    with torch.no_grad():
        for _ in range(1):
            ref = model_cpu(input_ids=ids).last_hidden_state
        t0 = time.perf_counter()
        for _ in range(seq_iters):
            ref = model_cpu(input_ids=ids).last_hidden_state
        cpu_ms = (time.perf_counter() - t0) / seq_iters * 1e3

    model_dev = model_cpu.to("lggpu")
    for i, layer in enumerate(model_dev.encoder.layer):
        model_dev.encoder.layer[i] = torch.compile(layer, backend="lggpu")
    ids_d = ids.to("lggpu")
    with torch.no_grad():
        for _ in range(2):
            got = model_dev(input_ids=ids_d).last_hidden_state
        t0 = time.perf_counter()
        for _ in range(seq_iters):
            got = model_dev(input_ids=ids_d).last_hidden_state
        dev_ms = (time.perf_counter() - t0) / seq_iters * 1e3
        gc_cpu = got.cpu()
        maxabs = float((gc_cpu - ref).abs().max())
        scale = float(ref.abs().max())
        rel = maxabs / scale if scale > 0 else 0.0
    ok = rel < 1e-4
    print(
        f"{name:22s} layers={model_cpu.config.num_hidden_layers:2d} fp32_enc seq={seq_len:<3d}   | "
        f"dev={dev_ms:7.2f} ms  cpu={cpu_ms:7.2f} ms  speedup={cpu_ms/dev_ms:5.2f}x | "
        f"rel={rel:.2e} ({'PASS' if ok else 'FAIL'})"
    )
    del model_dev, ids_d
    torch._dynamo.reset()
    gc.collect()
    return ok


def main():
    print(
        f"carrier=LG200  autoload={torch._C._get_privateuse1_backend_name()}  "
        f"accelerator={torch.accelerator.current_accelerator()}  "
        f"transformers={transformers.__version__}"
    )
    all_ok = True
    which = set(sys.argv[1:]) if len(sys.argv) > 1 else {"qwen2", "llama", "mistral", "gpt2", "vit", "bert"}

    if "qwen2" in which:
        torch.manual_seed(1)
        cfg = Qwen2Config(
            vocab_size=32000, hidden_size=1536, intermediate_size=8960,
            num_hidden_layers=4, num_attention_heads=12, num_key_value_heads=2,
            attn_implementation="eager",
        )
        all_ok &= bench_causal_lm("HF Qwen2 (1.5B-4L)", Qwen2ForCausalLM(cfg), 2, 128, past_len=512)

    if "llama" in which:
        torch.manual_seed(2)
        cfg = LlamaConfig(
            vocab_size=32000, hidden_size=2048, intermediate_size=8192,
            num_hidden_layers=4, num_attention_heads=32, num_key_value_heads=8,
            attn_implementation="eager",
        )
        all_ok &= bench_causal_lm("HF Llama3 (1B-4L)", LlamaForCausalLM(cfg), 8, 64, past_len=512)

    if "mistral" in which:
        torch.manual_seed(3)
        cfg = MistralConfig(
            vocab_size=32000, hidden_size=2048, intermediate_size=6144,
            num_hidden_layers=4, num_attention_heads=16, num_key_value_heads=4,
            attn_implementation="eager",
        )
        all_ok &= bench_causal_lm("HF Mistral (k=6144)", MistralForCausalLM(cfg), 4, 128, past_len=512)

    if "gpt2" in which:
        torch.manual_seed(4)
        cfg = GPT2Config(
            vocab_size=50257, n_embd=1024, n_inner=4096, n_layer=4, n_head=16,
            attn_implementation="eager",
        )
        all_ok &= bench_causal_lm("HF GPT2-Med (50257)", GPT2LMHeadModel(cfg), 16, 64, past_len=256)

    if "vit" in which:
        torch.manual_seed(5)
        cfg = ViTConfig(
            hidden_size=1024, intermediate_size=4096, num_hidden_layers=4,
            num_attention_heads=16, image_size=224, patch_size=16,
            attn_implementation="eager",
        )
        all_ok &= bench_vit("HF ViT-Large (4L)", ViTModel(cfg))

    if "bert" in which:
        torch.manual_seed(6)
        cfg = BertConfig(
            vocab_size=30522, hidden_size=1024, intermediate_size=4096,
            num_hidden_layers=4, num_attention_heads=16,
            attn_implementation="eager",
        )
        all_ok &= bench_bert("HF BERT-Large (4L)", BertModel(cfg), seq_len=192)

    print("OVERALL:", "ALL PASS" if all_ok else "SOME FAILED")
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
