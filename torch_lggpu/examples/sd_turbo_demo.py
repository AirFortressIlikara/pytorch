"""Real-weight 1-step Text-to-Image Diffusion on LG200 (`torch_lggpu`): StabilityAI SD-Turbo.

Zero `diffusers` dependency: loads exact official `stabilityai/sd-turbo` safetensors weights
into unmodified HuggingFace `CLIPTextModel` + exact key-matched SD-2.1 `UNet2DConditionModel`
+ `AutoencoderKL` Decoder, runs 1-step (or N-step) Euler denoising on LG200 (`im2col + gemm32`
GPU MMA Conv2d + INT8 MMA Linears + 8-core LSX `aten::scaled_dot_product_attention`), saves a
real 512x512 PNG, and reports LG200 vs CPU latency + `fallback_stats()`.

Usage on LG200:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg \
      python3 ~/sd_turbo_demo.py --model-dir ~/models/sd-turbo --out ~/sd_turbo_out.png
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

assert torch._C._get_privateuse1_backend_name() == "lggpu", "lggpu autoload failed!"
import torch_lggpu
from safetensors import safe_open
from transformers import CLIPTextModel


def clip_tokenize_77(tok_dir: str, prompt: str) -> torch.Tensor:
    """Exact OpenCLIP BPE tokenizer (vocab.json + merges.txt, zero third-party `regex` dep)."""
    import json, re
    with open(os.path.join(tok_dir, "vocab.json"), "r", encoding="utf-8") as f:
        encoder = json.load(f)
    with open(os.path.join(tok_dir, "merges.txt"), "r", encoding="utf-8") as f:
        lines = f.read().splitlines()[1 : 49152 - 256 - 2 + 1]
    bpe_ranks = {tuple(l.split()): i for i, l in enumerate(lines) if len(l.split()) == 2}
    # Standard GPT-2/CLIP byte-to-unicode table
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_enc = dict(zip(bs, [chr(c) for c in cs]))

    def bpe(token: str) -> list[str]:
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            bigram = min(pairs, key=lambda p: bpe_ranks.get(p, 1 << 30))
            if bigram not in bpe_ranks:
                break
            first, second = bigram
            new_word, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        return list(word)

    text = re.sub(r"\s+", " ", prompt.strip().lower())
    pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\s a-z0-9]+")
    sot = encoder["<|startoftext|>"]
    eot = encoder["<|endoftext|>"]
    ids = [sot]
    for tok in pat.findall(text):
        enc_tok = "".join(byte_enc[b] for b in tok.encode("utf-8"))
        for piece in bpe(enc_tok):
            if piece in encoder:
                ids.append(encoder[piece])
    ids = ids[:76] + [eot]
    # OpenCLIP (SD-2.1 / SD-Turbo) pads with 0 ("!" token_id=0 in SD-2.1? No, check pad_token_id in tokenizer_config!)
    pad_id = eot
    tc_path = os.path.join(tok_dir, "tokenizer_config.json")
    if os.path.isfile(tc_path):
        tc = json.load(open(tc_path, "r", encoding="utf-8"))
        pt = tc.get("pad_token")
        if isinstance(pt, dict):
            pt = pt.get("content")
        if pt in encoder:
            pad_id = encoder[pt]
    if len(ids) < 77:
        ids += [pad_id] * (77 - len(ids))
    return torch.tensor([ids[:77]], dtype=torch.long)


# ------------------------------------------------------------------ Timestep Embedding
def get_timestep_embedding(timesteps: torch.Tensor, dim: int = 320) -> torch.Tensor:
    half = dim // 2
    exponent = -math.log(10000.0) * torch.arange(half, dtype=torch.float32, device=timesteps.device) / half
    emb = timesteps.float()[:, None] * torch.exp(exponent)[None, :]
    # SD-2.1 / SD-Turbo config: flip_sin_to_cos=True, freq_shift=0
    return torch.cat([torch.cos(emb), torch.sin(emb)], dim=-1)


class TimestepEmbedding(nn.Module):
    def __init__(self, in_dim: int = 320, time_dim: int = 1280):
        super().__init__()
        self.linear_1 = nn.Linear(in_dim, time_dim)
        self.linear_2 = nn.Linear(time_dim, time_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


# ------------------------------------------------------------------ UNet Blocks (exact SD-2.1 keys)
class ResnetBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, temb_ch: int | None = 1280):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_ch, eps=1e-5)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.time_emb_proj = nn.Linear(temb_ch, out_ch) if temb_ch is not None else None
        self.norm2 = nn.GroupNorm(32, out_ch, eps=1e-5)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.conv_shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x: torch.Tensor, temb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        if self.time_emb_proj is not None and temb is not None:
            h = h + self.time_emb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        res = self.conv_shortcut(x) if self.conv_shortcut is not None else x
        return res + h


class Downsample2D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample2D(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class CrossAttention(nn.Module):
    def __init__(self, query_dim: int, ctx_dim: int | None, heads: int, head_dim: int = 64):
        super().__init__()
        ctx = query_dim if ctx_dim is None else ctx_dim
        inner = heads * head_dim
        self.heads = heads
        self.head_dim = head_dim
        self.to_q = nn.Linear(query_dim, inner, bias=False)
        self.to_k = nn.Linear(ctx, inner, bias=False)
        self.to_v = nn.Linear(ctx, inner, bias=False)
        self.to_out = nn.ModuleList([nn.Linear(inner, query_dim)])

    def forward(self, x: torch.Tensor, ctx: torch.Tensor | None = None) -> torch.Tensor:
        B, S, _ = x.shape
        kv_in = x if ctx is None else ctx
        T = kv_in.shape[1]
        q = self.to_q(x).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = self.to_k(kv_in).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        v = self.to_v(kv_in).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, S, self.heads * self.head_dim)
        return self.to_out[0](out)


class GEGLU(nn.Module):
    def __init__(self, dim_in: int, dim_out: int):
        super().__init__()
        self.proj = nn.Linear(dim_in, dim_out * 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, gate = self.proj(x).chunk(2, dim=-1)
        return h * F.gelu(gate)


class FeedForward(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.net = nn.ModuleList([GEGLU(dim, dim * mult), nn.Identity(), nn.Linear(dim * mult, dim)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net[2](self.net[0](x))


class BasicTransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, head_dim: int, ctx_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = CrossAttention(dim, None, heads, head_dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = CrossAttention(dim, ctx_dim, heads, head_dim)
        self.norm3 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        x = x + self.attn1(self.norm1(x), None)
        x = x + self.attn2(self.norm2(x), ctx)
        x = x + self.ff(self.norm3(x))
        return x


class Transformer2DModel(nn.Module):
    """SD-2.1 SpatialTransformer with `use_linear_projection=True`."""

    def __init__(self, dim: int, heads: int, head_dim: int = 64, ctx_dim: int = 1024):
        super().__init__()
        self.norm = nn.GroupNorm(32, dim, eps=1e-6)
        self.proj_in = nn.Linear(dim, dim)
        self.transformer_blocks = nn.ModuleList([BasicTransformerBlock(dim, heads, head_dim, ctx_dim)])
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        res = x
        h = self.norm(x).permute(0, 2, 3, 1).contiguous().view(B, H * W, C)
        h = self.proj_in(h)
        for blk in self.transformer_blocks:
            h = blk(h, ctx)
        h = self.proj_out(h).view(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        return res + h


class CrossAttnDownBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, heads: int, add_down: bool = True, ctx_dim: int = 1024):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(in_ch, out_ch), ResnetBlock2D(out_ch, out_ch)])
        self.attentions = nn.ModuleList([
            Transformer2DModel(out_ch, heads, 64, ctx_dim),
            Transformer2DModel(out_ch, heads, 64, ctx_dim),
        ])
        self.downsamplers = nn.ModuleList([Downsample2D(out_ch)]) if add_down else None

    def forward(self, x: torch.Tensor, temb: torch.Tensor, ctx: torch.Tensor):
        skips = []
        for res, attn in zip(self.resnets, self.attentions):
            x = attn(res(x, temb), ctx)
            skips.append(x)
        if self.downsamplers is not None:
            x = self.downsamplers[0](x)
            skips.append(x)
        return x, skips


class DownBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(in_ch, out_ch), ResnetBlock2D(out_ch, out_ch)])

    def forward(self, x: torch.Tensor, temb: torch.Tensor, ctx: torch.Tensor):
        skips = []
        for res in self.resnets:
            x = res(x, temb)
            skips.append(x)
        return x, skips


class UNetMidBlock2DCrossAttn(nn.Module):
    def __init__(self, ch: int = 1280, heads: int = 20, ctx_dim: int = 1024):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(ch, ch), ResnetBlock2D(ch, ch)])
        self.attentions = nn.ModuleList([Transformer2DModel(ch, heads, 64, ctx_dim)])

    def forward(self, x: torch.Tensor, temb: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        x = self.resnets[0](x, temb)
        x = self.attentions[0](x, ctx)
        x = self.resnets[1](x, temb)
        return x


class UpBlock2D(nn.Module):
    def __init__(self, prev_ch: int, out_ch: int, skip_chs: list[int], add_up: bool = True):
        super().__init__()
        resnets = []
        cur = prev_ch
        for sc in skip_chs:
            resnets.append(ResnetBlock2D(cur + sc, out_ch))
            cur = out_ch
        self.resnets = nn.ModuleList(resnets)
        self.upsamplers = nn.ModuleList([Upsample2D(out_ch)]) if add_up else None

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor], temb: torch.Tensor, ctx: torch.Tensor):
        for res in self.resnets:
            x = res(torch.cat([x, skips.pop()], dim=1), temb)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class CrossAttnUpBlock2D(nn.Module):
    def __init__(self, prev_ch: int, out_ch: int, skip_chs: list[int], heads: int, add_up: bool = True, ctx_dim: int = 1024):
        super().__init__()
        resnets, attns = [], []
        cur = prev_ch
        for sc in skip_chs:
            resnets.append(ResnetBlock2D(cur + sc, out_ch))
            attns.append(Transformer2DModel(out_ch, heads, 64, ctx_dim))
            cur = out_ch
        self.resnets = nn.ModuleList(resnets)
        self.attentions = nn.ModuleList(attns)
        self.upsamplers = nn.ModuleList([Upsample2D(out_ch)]) if add_up else None

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor], temb: torch.Tensor, ctx: torch.Tensor):
        for res, attn in zip(self.resnets, self.attentions):
            x = attn(res(torch.cat([x, skips.pop()], dim=1), temb), ctx)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class SD21UNet(nn.Module):
    """Exact StabilityAI SD-2.1 / SD-Turbo UNet2DConditionModel (686 parameters)."""

    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 320, 3, padding=1)
        self.time_embedding = TimestepEmbedding(320, 1280)
        self.down_blocks = nn.ModuleList([
            CrossAttnDownBlock2D(320, 320, heads=5, add_down=True),
            CrossAttnDownBlock2D(320, 640, heads=10, add_down=True),
            CrossAttnDownBlock2D(640, 1280, heads=20, add_down=True),
            DownBlock2D(1280, 1280),
        ])
        self.mid_block = UNetMidBlock2DCrossAttn(1280, heads=20)
        self.up_blocks = nn.ModuleList([
            UpBlock2D(1280, 1280, [1280, 1280, 1280], add_up=True),
            CrossAttnUpBlock2D(1280, 1280, [1280, 1280, 640], heads=20, add_up=True),
            CrossAttnUpBlock2D(1280, 640, [640, 640, 320], heads=10, add_up=True),
            CrossAttnUpBlock2D(640, 320, [320, 320, 320], heads=5, add_up=False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 320, eps=1e-5)
        self.conv_out = nn.Conv2d(320, 4, 3, padding=1)

    def forward(self, sample: torch.Tensor, timestep: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        temb = self.time_embedding(get_timestep_embedding(timestep, 320))
        x = self.conv_in(sample)
        skips = [x]
        for blk in self.down_blocks:
            x, ds = blk(x, temb, ctx)
            skips.extend(ds)
        x = self.mid_block(x, temb, ctx)
        for blk in self.up_blocks:
            x = blk(x, skips, temb, ctx)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


# ------------------------------------------------------------------ VAE Decoder (exact diffusers keys)
class VAEAttention(nn.Module):
    def __init__(self, ch: int = 512):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, ch, eps=1e-6)
        self.to_q = nn.Linear(ch, ch)
        self.to_k = nn.Linear(ch, ch)
        self.to_v = nn.Linear(ch, ch)
        self.to_out = nn.ModuleList([nn.Linear(ch, ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.group_norm(x).view(B, C, H * W).transpose(1, 2).contiguous()
        q = self.to_q(h).unsqueeze(1)
        k = self.to_k(h).unsqueeze(1)
        v = self.to_v(h).unsqueeze(1)
        a = F.scaled_dot_product_attention(q, k, v).squeeze(1)
        a = self.to_out[0](a).transpose(1, 2).contiguous().view(B, C, H, W)
        return x + a


class VAEMidBlock(nn.Module):
    def __init__(self, ch: int = 512):
        super().__init__()
        self.resnets = nn.ModuleList([ResnetBlock2D(ch, ch, None), ResnetBlock2D(ch, ch, None)])
        self.attentions = nn.ModuleList([VAEAttention(ch)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class VAEUpBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_up: bool):
        super().__init__()
        self.resnets = nn.ModuleList([
            ResnetBlock2D(in_ch, out_ch, None),
            ResnetBlock2D(out_ch, out_ch, None),
            ResnetBlock2D(out_ch, out_ch, None),
        ])
        self.upsamplers = nn.ModuleList([Upsample2D(out_ch)]) if add_up else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for res in self.resnets:
            x = res(x)
        if self.upsamplers is not None:
            x = self.upsamplers[0](x)
        return x


class VAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(4, 512, 3, padding=1)
        self.mid_block = VAEMidBlock(512)
        self.up_blocks = nn.ModuleList([
            VAEUpBlock(512, 512, True),
            VAEUpBlock(512, 512, True),
            VAEUpBlock(512, 256, True),
            VAEUpBlock(256, 128, False),
        ])
        self.conv_norm_out = nn.GroupNorm(32, 128, eps=1e-6)
        self.conv_out = nn.Conv2d(128, 3, 3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.mid_block(self.conv_in(z))
        for blk in self.up_blocks:
            x = blk(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class SDVAEDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_quant_conv = nn.Conv2d(4, 4, 1)
        self.decoder = VAEDecoder()

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.post_quant_conv(latents / 0.18215))


def load_safetensors_f32(path: str, prefix_filter: tuple[str, ...] | None = None) -> dict[str, torch.Tensor]:
    sd = {}
    with safe_open(path, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            if prefix_filter is not None and not k.startswith(prefix_filter):
                continue
            sd[k] = sf.get_tensor(k).to(torch.float32).contiguous()
    return sd


def save_rgb_png(img_tensor: torch.Tensor, out_path: str) -> None:
    arr = img_tensor[0].detach().cpu().float().clamp(-1.0, 1.0)
    arr = ((arr + 1.0) * 127.5).round().to(torch.uint8).permute(1, 2, 0).contiguous()
    h, w, _ = arr.shape
    raw = bytes(arr.reshape(-1).tolist())
    Image.frombytes("RGB", (w, h), raw).save(out_path)


def euler_sigmas(num_steps: int) -> tuple[list[int], list[float]]:
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    all_sigmas = ((1.0 - alphas_cumprod) / alphas_cumprod).sqrt()
    # Trailing timestep spacing (official SD-Turbo config)
    step_ratio = 1000 // num_steps
    timesteps = [int(round(1000 - 1 - i * step_ratio)) for i in range(num_steps)]
    sigmas = [float(all_sigmas[t]) for t in timesteps] + [0.0]
    return timesteps, sigmas


def main():
    ap = argparse.ArgumentParser(description="Real SD-Turbo 1-step Text-to-Image on LG200")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/sd-turbo"))
    ap.add_argument(
        "--prompt",
        default="A close-up wildlife photo of a cute red panda sitting on snowy pine branches, "
        "fluffy orange and white fur, sharp focus",
    )
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=int, default=512, choices=[256, 384, 512])
    ap.add_argument("--out", default=os.path.expanduser("~/sd_turbo_out.png"))
    ap.add_argument("--bench-cpu", action="store_true", help="Also run CPU UNet+VAE reference")
    args = ap.parse_args()

    torch_lggpu.set_prefill_mma(True)
    timesteps, sigmas = euler_sigmas(args.steps)
    lh = lw = args.size // 8
    print(
        f"[SD-Turbo] prompt={args.prompt!r} | size={args.size}x{args.size} | "
        f"steps={args.steps} (t={timesteps}, sigma0={sigmas[0]:.4f})",
        flush=True,
    )

    # 1. CLIP Text Encoder (unmodified HF CLIPTextModel, INT8 quantized on LG200)
    t0 = time.perf_counter()
    ids = clip_tokenize_77(os.path.join(args.model_dir, "tokenizer"), args.prompt)
    te = torch_lggpu.from_pretrained_lggpu(
        CLIPTextModel,
        os.path.join(args.model_dir, "text_encoder"),
        quant="int8",
        device="lggpu",
        compile_model=False,
        mma_prefill=True,
        host_fp16_embed=False,
    )
    with torch.no_grad():
        t_te0 = time.perf_counter()
        pos_ids = torch.arange(ids.shape[1], dtype=torch.long, device="lggpu").unsqueeze(0)
        ctx = te(ids.to("lggpu"), position_ids=pos_ids).last_hidden_state
        t_te_ms = (time.perf_counter() - t_te0) * 1e3
    print(f"[CLIP] loaded+encoded {tuple(ctx.shape)} in {t_te_ms:.1f} ms (total {time.perf_counter()-t0:.2f}s)", flush=True)
    del te

    # Deterministic initial noise
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    noise = torch.randn((1, 4, lh, lw), generator=g, dtype=torch.float32)

    # 2. SD-2.1 UNet (zero-swap meta-init -> stream INT8 linears + INT8 Conv2d directly to lggpu)
    t1 = time.perf_counter()
    with torch.device("meta"):
        unet = SD21UNet().eval()
    torch_lggpu.load_safetensors_quantized_(
        unet,
        os.path.join(args.model_dir, "unet", "diffusion_pytorch_model.fp16.safetensors"),
        quant="int8",
        device="lggpu",
        host_fp16_embed=False,
        min_in_features=256,
        quantize_conv=True,
    )
    print(f"[UNet] streamed 686 tensors (INT8 Linear + INT8 Conv2d) -> lggpu in {time.perf_counter()-t1:.2f}s", flush=True)

    latents = (noise * sigmas[0]).to("lggpu")
    torch_lggpu.reset_fallback_stats()
    torch_lggpu.set_fallback_trace(True)
    t_u0 = time.perf_counter()
    with torch.no_grad():
        for i, t_val in enumerate(timesteps):
            sig = sigmas[i]
            sig_next = sigmas[i + 1]
            inp = latents / math.sqrt(sig * sig + 1.0)
            t_ten = torch.tensor([float(t_val)], device="lggpu")
            eps = unet(inp, t_ten, ctx)
            pred_x0 = latents - sig * eps
            # Euler step: x_next = pred_x0 + sig_next * (latents - pred_x0) / sig
            latents = pred_x0 + (sig_next / sig) * (latents - pred_x0) if sig_next > 0 else pred_x0
    t_unet_ms = (time.perf_counter() - t_u0) * 1e3
    unet_stats = torch_lggpu.fallback_stats()
    torch_lggpu.set_fallback_trace(False)
    print(f"[UNet] {args.steps}-step denoising done in {t_unet_ms:.1f} ms ({t_unet_ms/args.steps:.1f} ms/step)", flush=True)
    for op, calls, ms, shp in unet_stats[:6]:
        print(f"    UNet fb: {op:38s} calls={calls:3d}  {ms:7.1f} ms  sample={shp}", flush=True)
    del unet, ctx

    # 3. VAE Decoder -> 512x512 RGB PNG (zero-swap meta-init streaming)
    t2 = time.perf_counter()
    with torch.device("meta"):
        vae = SDVAEDecoder().eval()
    torch_lggpu.load_safetensors_quantized_(
        vae,
        os.path.join(args.model_dir, "vae", "diffusion_pytorch_model.fp16.safetensors"),
        quant="int8",
        device="lggpu",
        host_fp16_embed=False,
        min_in_features=256,
        quantize_conv=True,
    )
    torch_lggpu.reset_fallback_stats()
    torch_lggpu.set_fallback_trace(True)
    with torch.no_grad():
        t_v0 = time.perf_counter()
        img = vae(latents)
        t_vae_ms = (time.perf_counter() - t_v0) * 1e3
    vae_stats = torch_lggpu.fallback_stats()
    torch_lggpu.set_fallback_trace(False)
    print(f"[VAE] decoded {tuple(img.shape)} in {t_vae_ms:.1f} ms (load {time.perf_counter()-t2:.2f}s)", flush=True)
    for op, calls, ms, shp in vae_stats[:6]:
        print(f"    VAE  fb: {op:38s} calls={calls:3d}  {ms:7.1f} ms  sample={shp}", flush=True)

    save_rgb_png(img, args.out)
    tot_ms = t_te_ms + t_unet_ms + t_vae_ms
    print(
        f"[SD-Turbo LG200 DONE] saved {args.out} ({args.size}x{args.size}) | "
        f"CLIP={t_te_ms:.0f}ms + UNet={t_unet_ms:.0f}ms + VAE={t_vae_ms:.0f}ms = E2E {tot_ms:.0f}ms ({tot_ms/1000:.2f}s)",
        flush=True,
    )

    if args.bench_cpu:
        print("[CPU ref] timing 1 UNet step + VAE decode on CPU...", flush=True)
        unet_c = SD21UNet().eval()
        unet_c.load_state_dict(
            load_safetensors_f32(
                os.path.join(args.model_dir, "unet", "diffusion_pytorch_model.fp16.safetensors")
            ),
            strict=True,
        )
        vae_c = SDVAEDecoder().eval()
        vae_c.load_state_dict(
            load_safetensors_f32(
                os.path.join(args.model_dir, "vae", "diffusion_pytorch_model.fp16.safetensors"),
                prefix_filter=("decoder.", "post_quant_conv."),
            ),
            strict=True,
        )
        with torch.no_grad():
            ctx_c = torch.zeros(1, 77, 1024)
            z_c = noise * sigmas[0]
            tc0 = time.perf_counter()
            _ = unet_c(z_c / math.sqrt(sigmas[0] ** 2 + 1.0), torch.tensor([float(timesteps[0])]), ctx_c)
            tc_unet = (time.perf_counter() - tc0) * 1e3
            tc1 = time.perf_counter()
            _ = vae_c(z_c)
            tc_vae = (time.perf_counter() - tc1) * 1e3
        print(
            f"[CPU ref] UNet_1step={tc_unet:.0f}ms ({tc_unet/(t_unet_ms/args.steps):.2f}x) | "
            f"VAE={tc_vae:.0f}ms ({tc_vae/t_vae_ms:.2f}x)",
            flush=True,
        )


if __name__ == "__main__":
    main()
