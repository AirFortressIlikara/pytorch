"""G27 comprehensive verification suite on LG200:
  1. Vision/Audio/Diffusion native ops (LayerNorm, GroupNorm, UpsampleNearest2d,
     Depthwise Conv1d/2d, Dilated Conv1d, ConvTranspose1d/2d GPU MMA) + SmolVLM & SD-Turbo VAE re-checks.
  2. GEMV k=3072 tier + ModuleList MoE fusion (HF Qwen2MoE) + Direct GGUF loading & generation
     (DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf).
  3. On-device QLoRA fine-tuning closed loop on frozen W4A32 Qwen3-1.7B (grad parity + loss drop
     + generation change + LoRA save/reload).
"""

import copy
import os
import statistics
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.lggpu as torch_lggpu

# Application-layer siblings: they moved out of the core package on purpose, so
# this script reaches them directly now that it lives next to them.
import fast_hf
import gguf
import lora

assert torch._C._dispatch_key_for_device("lggpu") == "LGGPU", "lggpu backend not registered!"


def _rel_cos(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    ac = a.detach().cpu().float().flatten()
    bc = b.detach().cpu().float().flatten()
    rel = (ac - bc).norm().item() / max(1e-12, ac.norm().item())
    cos = F.cosine_similarity(ac, bc, dim=0).item()
    return rel, cos


def test_pillar1_ops():
    print("\n================ [Pillar 1] Native Vision/Audio/Diffusion Ops ================", flush=True)
    torch_lggpu.set_prefill_mma(True)
    torch.manual_seed(0)

    def bench_pair(name, cpu_fn, dev_fn, iters=10):
        y_c = cpu_fn()
        y_d = dev_fn()
        rel, cos = _rel_cos(y_c, y_d)
        tc = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = cpu_fn()
            tc.append((time.perf_counter() - t0) * 1e3)
        td = []
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = dev_fn()
            td.append((time.perf_counter() - t0) * 1e3)
        mc, md = statistics.median(tc), statistics.median(td)
        print(f"  {name:34s}: LG200={md:6.2f}ms  CPU={mc:7.2f}ms ({mc/md:5.2f}x) | rel={rel:.2e} cos={cos:.6f}", flush=True)
        return rel, cos

    # 1. LayerNorm [1, 1024, 768] (SmolVLM SigLIP)
    x = torch.randn(1, 1024, 768)
    w, b = torch.randn(768), torch.randn(768)
    xd, wd, bd = x.to("lggpu"), w.to("lggpu"), b.to("lggpu")
    r, _ = bench_pair("LayerNorm [1,1024,768]", lambda: F.layer_norm(x, (768,), w, b, 1e-6),
                      lambda: F.layer_norm(xd, (768,), wd, bd, 1e-6))
    assert r < 1e-5

    # 2. GroupNorm [1, 512, 64, 64] & [1, 128, 512, 512] (SD-Turbo VAE)
    for shp in ((1, 512, 64, 64), (1, 128, 256, 256)):
        gx = torch.randn(*shp)
        gw, gb = torch.randn(shp[1]), torch.randn(shp[1])
        gxd, gwd, gbd = gx.to("lggpu"), gw.to("lggpu"), gb.to("lggpu")
        r, _ = bench_pair(f"GroupNorm32 {list(shp)}", lambda: F.group_norm(gx, 32, gw, gb, 1e-6),
                          lambda: F.group_norm(gxd, 32, gwd, gbd, 1e-6), iters=6)
        assert r < 1e-5

    # 3. Upsample nearest2d 2x [1, 256, 256, 256] -> [1, 256, 512, 512]
    ux = torch.randn(1, 256, 256, 256)
    uxd = ux.to("lggpu")
    r, _ = bench_pair("UpsampleNearest2x [256,256^2]",
                      lambda: F.interpolate(ux, scale_factor=2.0, mode="nearest"),
                      lambda: F.interpolate(uxd, scale_factor=2.0, mode="nearest"), iters=6)
    assert r == 0.0

    # 4. Depthwise Conv2d (MobileNet 3x3) & Depthwise Conv1d (Mamba k=4)
    dw2_x, dw2_w = torch.randn(1, 384, 56, 56), torch.randn(384, 1, 3, 3)
    dw2_xd, dw2_wd = dw2_x.to("lggpu"), dw2_w.to("lggpu")
    r, _ = bench_pair("DepthwiseConv2d [384,56^2]",
                      lambda: F.conv2d(dw2_x, dw2_w, padding=1, groups=384),
                      lambda: F.conv2d(dw2_xd, dw2_wd, padding=1, groups=384), iters=6)
    assert r < 1e-5

    dw1_x, dw1_w = torch.randn(1, 1024, 512), torch.randn(1024, 1, 4)
    dw1_xd, dw1_wd = dw1_x.to("lggpu"), dw1_w.to("lggpu")
    r, _ = bench_pair("DepthwiseConv1d [1024,512]",
                      lambda: F.conv1d(dw1_x, dw1_w, padding=3, groups=1024),
                      lambda: F.conv1d(dw1_xd, dw1_wd, padding=3, groups=1024), iters=6)
    assert r < 1e-5

    # 5. Dilated Conv1d (HiFi-GAN ResBlock k=3, dilation=5)
    dc1_x, dc1_w = torch.randn(1, 256, 512), torch.randn(256, 256, 3)
    dc1_xd, dc1_wd = dc1_x.to("lggpu"), dc1_w.to("lggpu")
    r, c = bench_pair("DilatedConv1d d=5 [256,512]",
                      lambda: F.conv1d(dc1_x, dc1_w, padding=5, dilation=5),
                      lambda: F.conv1d(dc1_xd, dc1_wd, padding=5, dilation=5), iters=6)
    assert r < 0.03 and c > 0.999

    # 6. ConvTranspose1d (HiFi-GAN vocoder upsample 512->256, k=16, s=8, p=4)
    ct1_x, ct1_w, ct1_b = torch.randn(1, 512, 128), torch.randn(512, 256, 16) * 0.02, torch.randn(256)
    ct1_xd, ct1_wd, ct1_bd = ct1_x.to("lggpu"), ct1_w.to("lggpu"), ct1_b.to("lggpu")
    r, c = bench_pair("ConvTranspose1d 512->256 k16 s8",
                      lambda: F.conv_transpose1d(ct1_x, ct1_w, ct1_b, stride=8, padding=4),
                      lambda: F.conv_transpose1d(ct1_xd, ct1_wd, ct1_bd, stride=8, padding=4), iters=6)
    assert r < 0.03 and c > 0.999

    # 7. ConvTranspose2d (256->128, 32^2 -> 64^2, k=4, s=2, p=1)
    ct2_x, ct2_w, ct2_b = torch.randn(1, 256, 32, 32), torch.randn(256, 128, 4, 4) * 0.02, torch.randn(128)
    ct2_xd, ct2_wd, ct2_bd = ct2_x.to("lggpu"), ct2_w.to("lggpu"), ct2_b.to("lggpu")
    r, c = bench_pair("ConvTranspose2d 256->128 32->64",
                      lambda: F.conv_transpose2d(ct2_x, ct2_w, ct2_b, stride=2, padding=1),
                      lambda: F.conv_transpose2d(ct2_xd, ct2_wd, ct2_bd, stride=2, padding=1), iters=6)
    assert r < 0.03 and c > 0.999


def test_pillar2_k3072_moe_gguf():
    print("\n================ [Pillar 2] k=3072 + ModuleList MoE + Direct GGUF ================", flush=True)
    torch.manual_seed(0)

    # 1. k=3072 v13u parity & speed
    k = 3072
    for n, cl in ((1024, "c1"), (2048, "c2"), (3072, "c4")):
        x = torch.randn(1, k)
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        s = torch.rand(n, k // 128) * 0.05 + 0.001
        ref = torch.ops.lggpu.weight_int4pack_mm(x, w, s, 128)
        xd, wd, sd = x.to("lggpu"), w.to("lggpu"), s.to("lggpu")
        for _ in range(3):
            got = torch.ops.lggpu.weight_int4pack_mm(xd, wd, sd, 128).cpu()
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = torch.ops.lggpu.weight_int4pack_mm(xd, wd, sd, 128)
            ts.append((time.perf_counter() - t0) * 1e3)
        tc = []
        for _ in range(15):
            t0 = time.perf_counter()
            _ = torch.ops.lggpu.weight_int4pack_mm(x, w, s, 128)
            tc.append((time.perf_counter() - t0) * 1e3)
        md, mc = statistics.median(ts), statistics.median(tc)
        rel, cos = _rel_cos(ref, got)
        gbps = (n * k * 0.5) / (md * 1e-3) / 1e9
        print(
            f"  v13 k3072 {cl} [{n},{k}]: GPU={md:.3f}ms ({gbps:.2f} GB/s) "
            f"vs CPU={mc:.3f}ms ({mc/md:.2f}x) rel={rel:.2e}",
            flush=True,
        )
        assert rel < 1e-5 and cos > 0.999999

    # 2. ModuleList MoE (HF Qwen2MoeForCausalLM 4L, 8 experts top-2 + shared_expert)
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM
    cfg = Qwen2MoeConfig(
        vocab_size=8192, hidden_size=1024, intermediate_size=2048,
        moe_intermediate_size=1024, shared_expert_intermediate_size=2048,
        num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
        num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
    )
    cfg._attn_implementation = "sdpa"
    m_q2m = Qwen2MoeForCausalLM(cfg).eval()
    torch_lggpu.quantize_int4_(m_q2m, min_in_features=256, skip_names=("lm_head",))
    m_q2m = m_q2m.to("lggpu")

    blk_ref = m_q2m.model.layers[0].mlp
    blk_fus = copy.deepcopy(blk_ref)
    assert fast_hf._fuse_moe_module(blk_fus)
    for T in (1, 12):
        hx = torch.randn(1, T, 1024, device="lggpu")
        with torch.no_grad():
            yr, lr = blk_ref(hx)
            yf, lf = blk_fus(hx)
        rel, cos = _rel_cos(yr, yf)
        print(f"  Qwen2MoE Block parity (T={T:2d}): rel={rel:.2e} cos={cos:.8f}", flush=True)
        assert rel < 1e-5 and cos > 0.999999

    from transformers import StaticCache
    ids = torch.randint(0, 8192, (1, 16), device="lggpu")
    c_ref = StaticCache(config=cfg, max_cache_len=128)
    with torch.no_grad():
        # Warm up all 8 experts once so timing compares warm steady-state decode
        xdum = torch.randn(1, 1024, device="lggpu")
        for lyr in m_q2m.model.layers:
            _ = lyr.mlp.shared_expert(xdum)
            for ex in lyr.mlp.experts:
                _ = ex(xdum)
        _ = m_q2m(input_ids=ids, past_key_values=c_ref, cache_position=torch.arange(16, device="lggpu"), use_cache=True)
        t_unf = []
        for i in range(16, 36):
            t0 = time.perf_counter()
            _ = m_q2m(
                input_ids=torch.tensor([[i % 64]], device="lggpu"),
                past_key_values=c_ref,
                cache_position=torch.tensor([i], device="lggpu"),
                use_cache=True,
            )
            t_unf.append((time.perf_counter() - t0) * 1e3)
    counts = fast_hf.optimize_hf_model_lggpu_(m_q2m)
    c_fus = StaticCache(config=cfg, max_cache_len=128)
    with torch.no_grad():
        for lyr in m_q2m.model.layers:
            _ = lyr.mlp.shared_expert(xdum)
            for ex in lyr.mlp.experts:
                gu = ex.gate_up_proj(xdum)
                _ = ex.down_proj(gu[:, :1024])
        _ = m_q2m(input_ids=ids, past_key_values=c_fus, cache_position=torch.arange(16, device="lggpu"), use_cache=True)
        t_fus = []
        for i in range(16, 36):
            t0 = time.perf_counter()
            _ = m_q2m(
                input_ids=torch.tensor([[i % 64]], device="lggpu"),
                past_key_values=c_fus,
                cache_position=torch.tensor([i], device="lggpu"),
                use_cache=True,
            )
            t_fus.append((time.perf_counter() - t0) * 1e3)
    print(
        f"  Qwen2MoE 4L decode: unfused={statistics.median(t_unf):.2f}ms -> "
        f"fused={statistics.median(t_fus):.2f}ms "
        f"({statistics.median(t_unf)/statistics.median(t_fus):.2f}x) | counts={counts}",
        flush=True,
    )
    del m_q2m, blk_fus, blk_ref

    # 3. Direct GGUF real-weight run: DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf (ZERO safetensors)
    gguf_path = os.path.expanduser("~/models/DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf")
    t0 = time.perf_counter()
    m_gguf, gtok = gguf.from_gguf_lggpu(gguf_path, quant="int4", device="lggpu")
    t_load = time.perf_counter() - t0
    g_cache = fast_hf.FP16StaticCache(config=m_gguf.config, max_cache_len=256)
    prompt = "<｜begin▁of▁sentence｜><｜User｜>What is 15 * 12? Answer concisely.<｜Assistant｜><think>\n</think>\n"
    pids = gtok.encode(prompt, add_special_tokens=False)
    print(f"  [GGUF] loaded {gguf_path} in {t_load:.2f}s | prompt_tok={len(pids)}", flush=True)
    torch_lggpu.reset_fallback_stats()
    torch_lggpu.set_fallback_trace(True)
    with torch.no_grad():
        tp0 = time.perf_counter()
        out = m_gguf(input_ids=torch.tensor([pids], dtype=torch.long, device="lggpu"),
                     past_key_values=g_cache, cache_position=torch.arange(len(pids), device="lggpu"), use_cache=True)
        tp_ms = (time.perf_counter() - tp0) * 1e3
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        pos = len(pids)
        gen = []
        dec_ms = []
        for _ in range(32):
            tid = int(nxt.item())
            if tid == gtok.eos_token_id:
                break
            gen.append(tid)
            td0 = time.perf_counter()
            out = m_gguf(input_ids=nxt, past_key_values=g_cache, cache_position=torch.tensor([pos], device="lggpu"), use_cache=True)
            dec_ms.append((time.perf_counter() - td0) * 1e3)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            pos += 1
    torch_lggpu.set_fallback_trace(False)
    _, _, _, v_pack = torch_lggpu.vram_state()
    ans = gtok.decode(gen, skip_special_tokens=True).strip()
    med_dec = statistics.median(dec_ms)
    print(
        f"  [GGUF Q4_K_M -> LG200 W4] prefill={tp_ms:.1f}ms ({len(pids)*1e3/tp_ms:.1f} tok/s) | "
        f"decode={med_dec:.2f}ms/tok ({1e3/med_dec:.2f} tok/s) | "
        f"vram_pack={v_pack/(1<<20):.0f}MiB",
        flush=True,
    )
    print(f"  [GGUF answer] {ans!r}", flush=True)
    del m_gguf, g_cache


def test_pillar3_qlora():
    print("\n================ [Pillar 3] On-Device QLoRA Closed Loop ================", flush=True)
    torch.manual_seed(0)

    # 1. Gradient parity: Int4Linear + LoRALinear on lggpu vs CPU FP32 reference
    in_f, out_f, m_seq = 512, 256, 8
    w_raw = torch.randn(out_f, in_f) * 0.05
    q_mod = torch_lggpu.Int4Linear(w_raw, None, group_size=128)
    # Reconstruct exact dequantized FP32 reference matrix for exact gradient check
    w_cpu = torch.empty(out_f, in_f)
    wp, sc = q_mod.weight_packed, q_mod.scales
    for c in range(in_f // 2):
        lo = ((wp[:, c].to(torch.int8) << 4) >> 4).float()
        hi = (wp[:, c].to(torch.int8) >> 4).float()
        g = (c * 2) // 128
        w_cpu[:, c * 2] = lo * sc[:, g]
        w_cpu[:, c * 2 + 1] = hi * sc[:, g]

    lora_dev = lora.LoRALinear(q_mod.to("lggpu"), r=8, alpha=16.0)
    lora_ref = nn.Linear(in_f, out_f, bias=False)
    with torch.no_grad():
        lora_ref.weight.copy_(w_cpu)
    lora_ref_wrap = lora.LoRALinear(lora_ref, r=8, alpha=16.0)
    with torch.no_grad():
        lora_ref_wrap.lora_A.copy_(lora_dev.lora_A.cpu())
        lora_ref_wrap.lora_B.copy_(lora_dev.lora_B.cpu())

    x_base = torch.randn(1, m_seq, in_f)
    xd = x_base.clone().to("lggpu").requires_grad_(True)
    xc = x_base.clone().requires_grad_(True)
    dy = torch.randn(1, m_seq, out_f)
    lora_dev(xd).backward(dy.to("lggpu"))
    lora_ref_wrap(xc).backward(dy)
    rx, cx = _rel_cos(xc.grad, xd.grad)
    ra, _ = _rel_cos(lora_ref_wrap.lora_A.grad, lora_dev.lora_A.grad)
    rb, _ = _rel_cos(lora_ref_wrap.lora_B.grad, lora_dev.lora_B.grad)
    print(f"  [QLoRA Grad Parity] dX rel={rx:.2e} cos={cx:.7f} | dA rel={ra:.2e} | dB rel={rb:.2e}", flush=True)
    assert rx < 1e-5 and ra < 1e-5 and rb < 1e-5

    # 2. Real QLoRA fine-tuning on frozen W4 Qwen3-1.7B on LG200
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = os.path.expanduser("~/models/Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(mdir, use_fast=True)
    model = torch_lggpu.from_pretrained_lggpu(
        AutoModelForCausalLM, mdir, quant="int4", device="lggpu",
        compile_model=False, mma_prefill=True, host_fp16_embed=True,
        cache_path=f"{mdir}/lggpu_w4.safetensors",
    )
    n_wrap, n_train = lora.inject_lora_(model, r=8, alpha=16.0, target_names=("q_proj", "v_proj", "o_proj"))
    model.train()
    print(f"  [QLoRA Inject] wrapped={n_wrap} layers | trainable_params={n_train:,}", flush=True)

    q_prompt = "User: What is the codename of this Loongson GPU board?\nAssistant:"
    sample_text = q_prompt + " Antigravity-LG200-Starship!"

    def greedy_reply(max_new=14):
        model.eval()
        ids = tok.encode(q_prompt, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device="lggpu")
        gen = []
        with torch.no_grad():
            for _ in range(max_new):
                logits = model(input_ids=inp, use_cache=False).logits[:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                tid = int(nxt.item())
                if tid == tok.eos_token_id:
                    break
                gen.append(tid)
                inp = torch.cat([inp, nxt], dim=1)
        return tok.decode(gen, skip_special_tokens=True).strip()

    before = greedy_reply()
    print(f"  [QLoRA BEFORE] {before!r}", flush=True)

    train_ids = tok.encode(sample_text, add_special_tokens=False)
    x_tr = torch.tensor([train_ids[:-1]], dtype=torch.long, device="lggpu")
    y_tr = torch.tensor([train_ids[1:]], dtype=torch.long)
    # Mask prompt tokens so loss concentrates on the target codename
    ans_start = len(tok.encode(q_prompt, add_special_tokens=False)) - 1
    y_tr[:, :ans_start] = -100
    y_dev = y_tr.to("lggpu")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-3)
    model.train()
    losses, step_ms = [], []
    for step in range(18):
        ts0 = time.perf_counter()
        opt.zero_grad()
        logits = model(input_ids=x_tr, use_cache=False).logits
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y_dev.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        step_ms.append((time.perf_counter() - ts0) * 1e3)
        losses.append(float(loss.item()))
    print(
        f"  [QLoRA TRAIN 18 steps] loss: {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"median step={statistics.median(step_ms):.1f} ms/step (seq={x_tr.shape[1]})",
        flush=True,
    )
    assert losses[-1] < 0.05

    after = greedy_reply()
    print(f"  [QLoRA AFTER ] {after!r}", flush=True)
    assert "Antigravity-LG200-Starship" in after

    lora_path = "/tmp/qwen3_g27_lora.safetensors"
    n_saved = lora.save_lora(model, lora_path)
    # Zero LoRA weights, reload, and verify exact recovery
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    n_reloaded = lora.load_lora_(model, lora_path)
    reloaded = greedy_reply()
    print(f"  [QLoRA SAVE/RELOAD] saved={n_saved} reloaded={n_reloaded} -> {reloaded!r}", flush=True)
    assert reloaded == after


if __name__ == "__main__":
    test_pillar1_ops()
    test_pillar2_k3072_moe_gguf()
    test_pillar3_qlora()
    print("\nALL G27 VERIFICATION TESTS PASSED!", flush=True)
