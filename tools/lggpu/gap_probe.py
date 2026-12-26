"""Gap-discovery profiler for CNN, Diffusion UNet, and non-standard small LLMs on LG200.

Runs 6 representative real architectures on `lggpu` with `torch_lggpu.set_fallback_trace(True)`
and compares wall-clock latency + exact CPU parity while reporting the Top fallback ops for each:
  1. CNN: HuggingFace `ResNetModel` (ResNet-50, 224x224)
  2. CNN Detection: `YOLOv5s`-style C3/SPPF ConvNet (320x320)
  3. Diffusion UNet: SD-1.5 / SD-Turbo style UNet (320/640/1280 ResBlocks + GroupNorm + SiLU + SpatialTransformer)
  4. Non-standard LLM #1: HF `Gemma2ForCausalLM` (Sliding Window + GeGLU + Logit Softcapping + Gemma2RMSNorm)
  5. Non-standard LLM #2: HF `Phi3ForCausalLM` (merged `qkv_proj` + merged `gate_up_proj`, k=3072)
  6. Non-standard LLM #3: HF `Qwen2MoeForCausalLM` (MoE topk + router softmax + small-m experts)
  7. Batched Decode: HF `Qwen3ForCausalLM` (`batch=4` with left-padding mask -> hits `2<=m<=15` + padded SDPA)
"""

import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.lggpu as torch_lggpu

assert torch._C._dispatch_key_for_device("lggpu") == "LGGPU", "lggpu backend not registered!"


def print_stats(title: str, dev_ms: float, cpu_ms: float, max_rel: float, top_n: int = 8):
    stats = torch_lggpu.fallback_stats()
    fb_ms = sum(x[2] for x in stats)
    pct = (100.0 * fb_ms / dev_ms) if dev_ms > 0 else 0.0
    print(
        f"\n=== {title} ===\n"
        f"  LG200={dev_ms:.1f} ms | CPU={cpu_ms:.1f} ms | speedup={cpu_ms/max(dev_ms,1e-6):.2f}x "
        f"| rel={max_rel:.2e} | cpu_fallback={fb_ms:.1f} ms ({pct:.1f}%)"
    )
    for op, calls, ms, shp in stats[:top_n]:
        print(f"    {op:42s} calls={calls:4d}  {ms:7.1f} ms  sample={shp}")


# ---- 1. CNN: HuggingFace ResNet-50 ----
def bench_resnet50():
    from transformers import ResNetConfig, ResNetModel

    torch.manual_seed(0)
    cfg = ResNetConfig(num_channels=3, embedding_size=64, hidden_sizes=[256, 512, 1024, 2048], depths=[3, 4, 6, 3])
    m_cpu = ResNetModel(cfg).eval()
    x_cpu = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        t0 = time.perf_counter()
        y_cpu = m_cpu(x_cpu).last_hidden_state
        cpu_ms = (time.perf_counter() - t0) * 1e3

    m_dev = m_cpu.to("lggpu")
    x_dev = x_cpu.to("lggpu")
    with torch.no_grad():
        _ = m_dev(x_dev)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        y_dev = m_dev(x_dev).last_hidden_state
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((y_dev.cpu() - y_cpu).abs().max() / (y_cpu.abs().max() + 1e-8))
    print_stats("1. CNN: HF ResNet-50 (1x3x224x224)", dev_ms, cpu_ms, rel)


# ---- 2. Diffusion UNet (SD-1.5 / SD-Turbo realistic blocks) ----
class ResBlock(nn.Module):
    def __init__(self, c_in, c_out, groups=32):
        super().__init__()
        self.norm1 = nn.GroupNorm(groups, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm2 = nn.GroupNorm(groups, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class SpatialTransformerBlock(nn.Module):
    def __init__(self, dim, heads, ctx_dim=768):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm_in = nn.GroupNorm(32, dim)
        self.proj_in = nn.Conv2d(dim, dim, 1)
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out1 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.q2 = nn.Linear(dim, dim, bias=False)
        self.kv2 = nn.Linear(ctx_dim, dim * 2, bias=False)
        self.out2 = nn.Linear(dim, dim)
        self.ln3 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, dim * 8)
        self.ff2 = nn.Linear(dim * 4, dim)
        self.proj_out = nn.Conv2d(dim, dim, 1)

    def forward(self, x, ctx):
        B, C, H, W = x.shape
        res = x
        h = self.proj_in(self.norm_in(x)).permute(0, 2, 3, 1).reshape(B, H * W, C)
        # Self-attention
        q, k, v = self.qkv(self.ln1(h)).chunk(3, dim=-1)
        q = q.view(B, H * W, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, H * W, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, H * W, self.heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, H * W, C)
        h = h + self.out1(a)
        # Cross-attention
        q2 = self.q2(self.ln2(h)).view(B, H * W, self.heads, self.head_dim).transpose(1, 2)
        k2, v2 = self.kv2(ctx).chunk(2, dim=-1)
        k2 = k2.view(B, ctx.shape[1], self.heads, self.head_dim).transpose(1, 2)
        v2 = v2.view(B, ctx.shape[1], self.heads, self.head_dim).transpose(1, 2)
        a2 = F.scaled_dot_product_attention(q2, k2, v2).transpose(1, 2).reshape(B, H * W, C)
        h = h + self.out2(a2)
        # GEGLU FFN
        g, u = self.ff1(self.ln3(h)).chunk(2, dim=-1)
        h = h + self.ff2(u * F.gelu(g))
        return res + self.proj_out(h.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous())


class MiniSDUNet(nn.Module):
    """Exact SD-1.5 channel/resolution skeleton (320@32 -> 640@16 -> 1280@8 -> up)."""
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 320, 3, padding=1)
        self.d1 = ResBlock(320, 320)
        self.t1 = SpatialTransformerBlock(320, 8)
        self.down1 = nn.Conv2d(320, 320, 3, stride=2, padding=1)
        self.d2 = ResBlock(320, 640)
        self.t2 = SpatialTransformerBlock(640, 8)
        self.down2 = nn.Conv2d(640, 640, 3, stride=2, padding=1)
        self.mid1 = ResBlock(640, 1280)
        self.midt = SpatialTransformerBlock(1280, 8)
        self.mid2 = ResBlock(1280, 640)
        self.u2 = ResBlock(1280, 640)
        self.u1 = ResBlock(960, 320)
        self.norm_out = nn.GroupNorm(32, 320)
        self.conv_out = nn.Conv2d(320, 4, 3, padding=1)

    def forward(self, x, ctx):
        h1 = self.t1(self.d1(self.conv_in(x)), ctx)
        h2 = self.t2(self.d2(self.down1(h1)), ctx)
        m = self.mid2(self.midt(self.mid1(self.down2(h2)), ctx))
        u2 = self.u2(torch.cat([F.interpolate(m, scale_factor=2.0, mode="nearest"), h2], dim=1))
        u1 = self.u1(torch.cat([F.interpolate(u2, scale_factor=2.0, mode="nearest"), h1], dim=1))
        return self.conv_out(F.silu(self.norm_out(u1)))


def bench_diffusion_unet():
    torch.manual_seed(0)
    m_cpu = MiniSDUNet().eval()
    x_cpu = torch.randn(1, 4, 32, 32)
    ctx_cpu = torch.randn(1, 77, 768)
    with torch.no_grad():
        t0 = time.perf_counter()
        y_cpu = m_cpu(x_cpu, ctx_cpu)
        cpu_ms = (time.perf_counter() - t0) * 1e3

    # Quantize linear layers to INT8 + MMA prefill (same as standard lggpu usage)
    import copy
    m_dev = copy.deepcopy(m_cpu)
    torch_lggpu.quantize_int8_(m_dev, min_in_features=256)
    m_dev = m_dev.to("lggpu")
    torch_lggpu.set_prefill_mma(True)
    x_dev, ctx_dev = x_cpu.to("lggpu"), ctx_cpu.to("lggpu")
    with torch.no_grad():
        _ = m_dev(x_dev, ctx_dev)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        y_dev = m_dev(x_dev, ctx_dev)
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((y_dev.cpu() - y_cpu).abs().max() / (y_cpu.abs().max() + 1e-8))
    print_stats("2. Diffusion UNet: SD-1.5 blocks (320/640/1280 @ 32x32, ctx=77)", dev_ms, cpu_ms, rel)


# ---- 3. Non-standard LLM #1: HF Gemma-2 (Sliding Window + GeGLU + Softcapping) ----
def bench_gemma2():
    from transformers import Gemma2Config, Gemma2ForCausalLM

    torch.manual_seed(0)
    cfg = Gemma2Config(
        vocab_size=8192, hidden_size=2048, intermediate_size=8192,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=4,
        head_dim=256, sliding_window=128,
    )
    m_cpu = Gemma2ForCausalLM(cfg).eval()
    torch_lggpu.quantize_int4_(m_cpu, min_in_features=256)
    ids = torch.randint(0, 8192, (1, 32))
    with torch.no_grad():
        t0 = time.perf_counter()
        o_c = m_cpu(ids, use_cache=True)
        o_c2 = m_cpu(torch.tensor([[10]]), past_key_values=o_c.past_key_values, use_cache=True)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        ref = o_c2.logits

    import copy
    m_dev = copy.deepcopy(m_cpu).to("lggpu")
    torch_lggpu.compile_lggpu_model_(m_dev, structural=True)
    torch_lggpu.set_prefill_mma(True)
    ids_d = ids.to("lggpu")
    t1_d = torch.tensor([[10]], device="lggpu")
    with torch.no_grad():
        o = m_dev(ids_d, use_cache=True)
        _ = m_dev(t1_d, past_key_values=o.past_key_values, use_cache=True)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        o_d = m_dev(ids_d, use_cache=True)
        o_d2 = m_dev(t1_d, past_key_values=o_d.past_key_values, use_cache=True)
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((o_d2.logits.cpu() - ref).abs().max() / (ref.abs().max() + 1e-8))
    print_stats("3. Non-std LLM: HF Gemma-2-4L (SlidingWin+GeGLU+Softcap, pf32+dec1)", dev_ms, cpu_ms, rel)


# ---- 4. Non-standard LLM #2: HF Phi-3 (merged qkv_proj + gate_up_proj, k=3072) ----
def bench_phi3():
    from transformers import Phi3Config, Phi3ForCausalLM

    torch.manual_seed(0)
    cfg = Phi3Config(
        vocab_size=8192, pad_token_id=0, hidden_size=3072, intermediate_size=8192,
        num_hidden_layers=4, num_attention_heads=24, num_key_value_heads=8,
    )
    m_cpu = Phi3ForCausalLM(cfg).eval()
    torch_lggpu.quantize_int4_(m_cpu, min_in_features=256)
    ids = torch.randint(0, 8192, (1, 32))
    with torch.no_grad():
        t0 = time.perf_counter()
        o_c = m_cpu(ids, use_cache=True)
        o_c2 = m_cpu(torch.tensor([[10]]), past_key_values=o_c.past_key_values, use_cache=True)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        ref = o_c2.logits

    import copy
    m_dev = copy.deepcopy(m_cpu).to("lggpu")
    torch_lggpu.compile_lggpu_model_(m_dev, structural=True)
    torch_lggpu.set_prefill_mma(True)
    ids_d = ids.to("lggpu")
    t1_d = torch.tensor([[10]], device="lggpu")
    with torch.no_grad():
        o = m_dev(ids_d, use_cache=True)
        _ = m_dev(t1_d, past_key_values=o.past_key_values, use_cache=True)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        o_d = m_dev(ids_d, use_cache=True)
        o_d2 = m_dev(t1_d, past_key_values=o_d.past_key_values, use_cache=True)
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((o_d2.logits.cpu() - ref).abs().max() / (ref.abs().max() + 1e-8))
    print_stats("4. Non-std LLM: HF Phi-3-4L (merged qkv+gate_up, h=3072, pf32+dec1)", dev_ms, cpu_ms, rel)


# ---- 5. Non-standard LLM #3: HF Qwen2MoE (topk + router + small-m experts) ----
def bench_qwen2_moe():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2MoeConfig(
        vocab_size=8192, hidden_size=1024, intermediate_size=2048,
        moe_intermediate_size=1024, shared_expert_intermediate_size=2048,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
    )
    m_cpu = Qwen2MoeForCausalLM(cfg).eval()
    torch_lggpu.quantize_int4_(m_cpu, min_in_features=256)
    ids = torch.randint(0, 8192, (1, 32))
    with torch.no_grad():
        t0 = time.perf_counter()
        o_c = m_cpu(ids, use_cache=True)
        o_c2 = m_cpu(torch.tensor([[10]]), past_key_values=o_c.past_key_values, use_cache=True)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        ref = o_c2.logits

    import copy
    m_dev = copy.deepcopy(m_cpu).to("lggpu")
    torch_lggpu.compile_lggpu_model_(m_dev, structural=True)
    torch_lggpu.set_prefill_mma(True)
    ids_d = ids.to("lggpu")
    t1_d = torch.tensor([[10]], device="lggpu")
    with torch.no_grad():
        o = m_dev(ids_d, use_cache=True)
        _ = m_dev(t1_d, past_key_values=o.past_key_values, use_cache=True)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        o_d = m_dev(ids_d, use_cache=True)
        o_d2 = m_dev(t1_d, past_key_values=o_d.past_key_values, use_cache=True)
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((o_d2.logits.cpu() - ref).abs().max() / (ref.abs().max() + 1e-8))
    print_stats("5. Non-std LLM: HF Qwen2MoE-4L (8 experts top2, pf32+dec1)", dev_ms, cpu_ms, rel)


# ---- 6. Batched Decode (batch=4 with left-padding mask -> 2<=m<=15 + padded SDPA) ----
def bench_batch4_decode():
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=8192, hidden_size=2048, intermediate_size=6144,
        num_hidden_layers=4, num_attention_heads=16, num_key_value_heads=8, head_dim=128,
    )
    m_cpu = Qwen3ForCausalLM(cfg).eval()
    torch_lggpu.quantize_int4_(m_cpu, min_in_features=256)
    ids = torch.randint(0, 8192, (4, 16))
    attn_mask = torch.ones((4, 16), dtype=torch.long)
    attn_mask[0, :4] = 0
    attn_mask[1, :2] = 0
    dec_ids = torch.randint(0, 8192, (4, 1))
    dec_mask = torch.cat([attn_mask, torch.ones((4, 1), dtype=torch.long)], dim=1)
    with torch.no_grad():
        o_c = m_cpu(ids, attention_mask=attn_mask, use_cache=True)
        t0 = time.perf_counter()
        o_c2 = m_cpu(dec_ids, attention_mask=dec_mask, past_key_values=o_c.past_key_values, use_cache=True)
        cpu_ms = (time.perf_counter() - t0) * 1e3
        ref = o_c2.logits

    import copy
    m_dev = copy.deepcopy(m_cpu).to("lggpu")
    torch_lggpu.compile_lggpu_model_(m_dev, structural=True)
    torch_lggpu.set_prefill_mma(True)
    with torch.no_grad():
        o_d = m_dev(ids.to("lggpu"), attention_mask=attn_mask.to("lggpu"), use_cache=True)
        _ = m_dev(dec_ids.to("lggpu"), attention_mask=dec_mask.to("lggpu"), past_key_values=o_d.past_key_values, use_cache=True)
        o_d = m_dev(ids.to("lggpu"), attention_mask=attn_mask.to("lggpu"), use_cache=True)
        torch_lggpu.reset_fallback_stats()
        torch_lggpu.set_fallback_trace(True)
        t0 = time.perf_counter()
        o_d2 = m_dev(dec_ids.to("lggpu"), attention_mask=dec_mask.to("lggpu"), past_key_values=o_d.past_key_values, use_cache=True)
        dev_ms = (time.perf_counter() - t0) * 1e3
        torch_lggpu.set_fallback_trace(False)
    rel = float((o_d2.logits.cpu() - ref).abs().max() / (ref.abs().max() + 1e-8))
    print_stats("6. Batched Decode: HF Qwen3-4L (batch=4 left-pad, m=4 decode)", dev_ms, cpu_ms, rel)


if __name__ == "__main__":
    for fn in (bench_resnet50, bench_diffusion_unet, bench_gemma2, bench_phi3, bench_qwen2_moe, bench_batch4_decode):
        try:
            fn()
        except Exception as e:
            import traceback
            print(f"\n!!! {fn.__name__} FAILED: {e}")
            traceback.print_exc()
