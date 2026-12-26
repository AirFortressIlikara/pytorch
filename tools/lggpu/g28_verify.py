#!/usr/bin/env python3
"""G28 verification suite on LG200 (Direction A):
  1. storage_offset safety on pack_in_place_, _weight_int8pack_mm, weight_int4pack_mm, weight_int*_dx
  2. 8-slot KCD async command ring + fast kernarg A/B (batched m=4 W4/W8 & Granite-3.1-1B-A400M MoE)
  3. GPU INT8 MMA QLoRA backward dX + real Qwen3-1.7B 18-step fine-tuning A/B
"""
import os
import statistics
import subprocess
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch.lggpu as torch_lggpu  # noqa: F401

# Application-layer siblings: they moved out of the core package on purpose, so
# this script reaches them directly now that it lives next to them.
import fast_hf
import lora


def _rel_cos(ref: torch.Tensor, got: torch.Tensor) -> tuple[float, float]:
    rc = ref.detach().float().cpu().reshape(-1)
    gc = got.detach().float().cpu().reshape(-1)
    rel = float((rc - gc).norm() / rc.norm().clamp_min(1e-12))
    cos = float(F.cosine_similarity(rc.unsqueeze(0), gc.unsqueeze(0)).item())
    return rel, cos


def test_storage_offset():
    print("\n================ [G28-1] storage_offset Safety Audit ================", flush=True)
    torch.manual_seed(42)

    # 1. _weight_int8pack_mm row-sliced weight before & after pack_in_place_
    n_total, k_in, m_rows = 2048, 1024, 3
    w_parent_cpu = torch.randint(-60, 61, (n_total, k_in), dtype=torch.int8)
    s_parent_cpu = (torch.rand(n_total) * 0.05 + 0.01).float()
    x_cpu = torch.randn(m_rows, k_in)

    w_parent_dev = w_parent_cpu.to("lggpu")
    s_parent_dev = s_parent_cpu.to("lggpu")
    x_dev = x_cpu.to("lggpu")

    off_row = 512
    sub_n = 1024
    w_view_dev = w_parent_dev[off_row:off_row + sub_n]
    s_view_dev = s_parent_dev[off_row:off_row + sub_n]
    assert w_view_dev.storage_offset() == off_row * k_in
    ref_view = torch._weight_int8pack_mm(x_cpu, w_parent_cpu[off_row:off_row + sub_n],
                                         s_parent_cpu[off_row:off_row + sub_n])

    got_before = torch._weight_int8pack_mm(x_dev, w_view_dev, s_view_dev)
    r0, c0 = _rel_cos(ref_view, got_before)
    print(f"  W8 row-view GEMV (packed copy): rel={r0:.2e} cos={c0:.7f}", flush=True)
    assert r0 < 1e-5

    # Now pack_in_place_ on the sliced view: MUST respect storage_offset and MUST NOT corrupt rows [0:off_row]
    torch.ops.lggpu.pack_in_place_(w_view_dev)
    w_prefix_after = w_parent_dev[:off_row].cpu()
    assert torch.equal(w_prefix_after, w_parent_cpu[:off_row]), "pack_in_place_ corrupted prefix rows!"
    got_inplace = torch._weight_int8pack_mm(x_dev, w_view_dev, s_view_dev)
    r1, c1 = _rel_cos(ref_view, got_inplace)
    print(f"  W8 row-view GEMV (pack_in_place_): rel={r1:.2e} cos={c1:.7f} | prefix_intact=True", flush=True)
    assert r1 < 1e-5

    # 2. weight_int4pack_mm & weight_int4pack_dx on sliced views
    w4_parent_cpu = torch.randint(0, 256, (n_total, k_in // 2), dtype=torch.uint8)
    s4_parent_cpu = (torch.rand(n_total, k_in // 128) * 0.04 + 0.01).float()
    w4_dev = w4_parent_cpu.to("lggpu")
    s4_dev = s4_parent_cpu.to("lggpu")
    w4_view_dev = w4_dev[off_row:off_row + sub_n]
    s4_view_dev = s4_dev[off_row:off_row + sub_n]

    ref4_mm = torch.ops.lggpu.weight_int4pack_mm(
        x_cpu, w4_parent_cpu[off_row:off_row + sub_n], s4_parent_cpu[off_row:off_row + sub_n], 128
    )
    got4_mm = torch.ops.lggpu.weight_int4pack_mm(x_dev, w4_view_dev, s4_view_dev, 128)
    r2, c2 = _rel_cos(ref4_mm, got4_mm)
    print(f"  W4 row-view weight_int4pack_mm: rel={r2:.2e} cos={c2:.7f}", flush=True)
    assert r2 < 1e-5

    dy_cpu = torch.randn(4, sub_n)
    dy_dev = dy_cpu.to("lggpu")
    ref4_dx = torch.ops.lggpu.weight_int4pack_dx(
        dy_cpu, w4_parent_cpu[off_row:off_row + sub_n], s4_parent_cpu[off_row:off_row + sub_n], 128
    )
    got4_dx = torch.ops.lggpu.weight_int4pack_dx(dy_dev, w4_view_dev, s4_view_dev, 128)
    r3, c3 = _rel_cos(ref4_dx, got4_dx)
    print(f"  W4 row-view weight_int4pack_dx: rel={r3:.2e} cos={c3:.7f}", flush=True)
    assert r3 < 1e-5


def _run_sub_bench(code: str, extra_env: dict[str, str]) -> str:
    env = os.environ.copy()
    env.update(extra_env)
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    return out.strip()


def test_async_ring_ab():
    print("\n================ [G28-2] 8-Slot KCD Async Ring A/B ================", flush=True)

    # A. Batched m=4 W4 and W8 decode A/B (LGGPU_TORCH_ASYNC_RING=0 vs 1)
    batch_code = """
import statistics, time, torch
import torch.lggpu as torch_lggpu
torch.manual_seed(7)
m, n, k = 4, 3072, 3072
x = torch.randn(m, k, device="lggpu")
lin = torch.nn.Linear(k, n, bias=False)
w_q4 = torch_lggpu.Int4Linear(lin.weight.data, None, group_size=128).to("lggpu")
w_q8 = torch_lggpu.Int8Linear(lin.weight.data, None).to("lggpu")
# Warmup packs
_ = w_q4(x); _ = w_q8(x)
ref4 = torch.ops.lggpu.weight_int4pack_mm(x.cpu(), w_q4.weight_packed.cpu(), w_q4.scales.cpu(), 128)
got4 = w_q4(x).cpu()
rel4 = float((ref4 - got4).norm() / ref4.norm())
assert rel4 < 1e-5, f"rel4={rel4}"
ref8 = torch._weight_int8pack_mm(x.cpu(), w_q8.weight.cpu(), w_q8.scale.cpu())
got8 = w_q8(x).cpu()
rel8 = float((ref8 - got8).norm() / ref8.norm())
assert rel8 < 1e-5, f"rel8={rel8}"
t4, t8 = [], []
for _ in range(12):
    t0 = time.perf_counter(); _ = w_q4(x); t4.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); _ = w_q8(x); t8.append((time.perf_counter() - t0) * 1e3)
print(f"W4_m4={statistics.median(t4):.3f}ms W8_m4={statistics.median(t8):.3f}ms rel4={rel4:.2e} rel8={rel8:.2e}")
"""
    res_sync = _run_sub_bench(batch_code, {"LGGPU_TORCH_ASYNC_RING": "0"})
    res_async = _run_sub_bench(batch_code, {"LGGPU_TORCH_ASYNC_RING": "1"})
    print(f"  [Batched m=4] sync (ring=0): {res_sync}", flush=True)
    print(f"  [Batched m=4] async(ring=1): {res_async}", flush=True)

    # B. Real Granite-3.1-1B-A400M-Instruct MoE 20-step decode A/B (ring=0 vs 1)
    moe_code = """
import os, statistics, time, torch
import torch.lggpu as torch_lggpu
from transformers import AutoModelForCausalLM, AutoTokenizer
mdir = os.path.expanduser("~/models/granite-3.1-1b-a400m-instruct")
tok = AutoTokenizer.from_pretrained(mdir, use_fast=True)
model = torch_lggpu.from_pretrained_lggpu(
    AutoModelForCausalLM, mdir, quant="int4", device="lggpu",
    compile_model=True, host_fp16_embed=True,
    cache_path=f"{mdir}/lggpu_w4.safetensors",
)
prompt = "User: Explain why prime numbers are important in one paragraph.\\nAssistant:"
ids = tok.encode(prompt, add_special_tokens=False)
inp = torch.tensor([ids], dtype=torch.long, device="lggpu")
past = fast_hf.FP16StaticCache(model.config, max_cache_len=256)
cpos = torch.arange(len(ids), dtype=torch.long, device="lggpu")
with torch.no_grad():
    out = model(input_ids=inp, past_key_values=past, cache_position=cpos, use_cache=True)
    nxt = out.logits[:, -1:, :].argmax(dim=-1)
    gen = [int(nxt.item())]
    lat = []
    pos = len(ids)
    for _ in range(19):
        t0 = time.perf_counter()
        out = model(
            input_ids=nxt,
            past_key_values=past,
            cache_position=torch.tensor([pos], dtype=torch.long, device="lggpu"),
            use_cache=True,
        )
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        lat.append((time.perf_counter() - t0) * 1e3)
        gen.append(int(nxt.item()))
        pos += 1
med = statistics.median(lat)
print(f"MOE_DECODE med={med:.2f}ms tok_s={1000.0/med:.2f} toks={gen[:10]}")
"""
    m_sync = _run_sub_bench(moe_code, {"LGGPU_TORCH_ASYNC_RING": "0"})
    m_async = _run_sub_bench(moe_code, {"LGGPU_TORCH_ASYNC_RING": "1"})
    print(f"  [Granite-3.1 MoE 20tok] sync (ring=0): {m_sync}", flush=True)
    print(f"  [Granite-3.1 MoE 20tok] async(ring=1): {m_async}", flush=True)
    toks_s = m_sync.split("toks=")[1]
    toks_a = m_async.split("toks=")[1]
    assert toks_s == toks_a, f"Token mismatch sync={toks_s} vs async={toks_a}"


def _test_dx_pair(name: str, m: int, n: int, k: int, qtype: str, masked_ce: bool = False):
    torch.manual_seed(123)
    w_raw = torch.randn(n, k) * 0.04
    if masked_ce:
        # Realistic CrossEntropy dY: zero rows for masked prompt tokens, sharp softmax - 1_y for active tokens
        dy = torch.zeros(m, n)
        active = min(m, 9)
        for r in range(m - active, m):
            logits = torch.randn(n) * 1.5
            probs = torch.softmax(logits, dim=-1)
            probs[(r * 997 + 17) % n] -= 1.0
            dy[r] = probs
    else:
        dy = torch.randn(m, n) * 0.1

    dy_dev = dy.to("lggpu")
    if qtype == "int4":
        mod = torch_lggpu.Int4Linear(w_raw, None, group_size=128).to("lggpu")
        fn_cpu = lambda: torch.ops.lggpu.weight_int4pack_dx(
            dy, mod.weight_packed.cpu(), mod.scales.cpu(), 128
        )
        fn_dev = lambda: torch.ops.lggpu.weight_int4pack_dx(
            dy_dev, mod.weight_packed, mod.scales, 128
        )
    else:
        mod = torch_lggpu.Int8Linear(w_raw, None).to("lggpu")
        fn_cpu = lambda: torch.ops.lggpu.weight_int8pack_dx(
            dy, mod.weight.cpu(), mod.scale.cpu()
        )
        fn_dev = lambda: torch.ops.lggpu.weight_int8pack_dx(
            dy_dev, mod.weight, mod.scale
        )

    ref = fn_cpu()
    got = fn_dev()
    rel, cos = _rel_cos(ref, got)
    t_cpu, t_gpu = [], []
    for _ in range(3):
        t0 = time.perf_counter(); _ = fn_cpu(); t_cpu.append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); _ = fn_dev(); t_gpu.append((time.perf_counter() - t0) * 1e3)
    mc, mg = statistics.median(t_cpu), statistics.median(t_gpu)
    print(f"  {name:34s}: GPU={mg:7.2f}ms vs CPU={mc:7.2f}ms ({mc/mg:5.2f}x) | rel={rel:.2e} cos={cos:.6f}", flush=True)
    assert cos > 0.995, f"{name} cos={cos} rel={rel}"


def test_gpu_qlora_dx():
    print("\n================ [G28-3] GPU INT8 MMA QLoRA dX & Qwen3-1.7B A/B ================", flush=True)
    torch_lggpu.set_prefill_mma(True)
    _test_dx_pair("W4 dX [27,2048]@[2048,2048]", 27, 2048, 2048, "int4")
    _test_dx_pair("W4 dX [27,6144]@[6144,2048]", 27, 6144, 2048, "int4")
    _test_dx_pair("W4 dX CE lm_head [27,151936->2048]", 27, 151936, 2048, "int4", masked_ce=True)
    _test_dx_pair("W8 dX [27,2048]@[2048,2048]", 27, 2048, 2048, "int8")
    _test_dx_pair("W8 dX CE lm_head [27,151936->2048]", 27, 151936, 2048, "int8", masked_ce=True)

    # Real Qwen3-1.7B 18-step QLoRA fine-tuning with GPU MMA backward enabled (mma_prefill=True -> LGGPU_TORCH_PREFILL_MMA=1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mdir = os.path.expanduser("~/models/Qwen3-1.7B")
    tok = AutoTokenizer.from_pretrained(mdir, use_fast=True)
    model = torch_lggpu.from_pretrained_lggpu(
        AutoModelForCausalLM, mdir, quant="int4", device="lggpu",
        compile_model=False, mma_prefill=True, host_fp16_embed=True,
        cache_path=f"{mdir}/lggpu_w4.safetensors",
    )
    n_wrap, n_train = lora.inject_lora_(
        model, r=8, alpha=16.0, target_names=("q_proj", "v_proj", "o_proj")
    )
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
    ans_start = len(tok.encode(q_prompt, add_special_tokens=False)) - 1
    y_tr[:, :ans_start] = -100
    y_dev = y_tr.to("lggpu")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-3)
    model.train()
    losses, step_ms = [], []
    for _ in range(18):
        ts0 = time.perf_counter()
        opt.zero_grad()
        logits = model(input_ids=x_tr, use_cache=False).logits
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y_dev.view(-1), ignore_index=-100)
        loss.backward()
        opt.step()
        step_ms.append((time.perf_counter() - ts0) * 1e3)
        losses.append(float(loss.item()))
    med_step = statistics.median(step_ms)
    print(
        f"  [QLoRA GPU MMA 18 steps] loss: {losses[0]:.4f} -> {losses[-1]:.4f} | "
        f"median step={med_step:.1f} ms/step (G27 baseline=24660.1 ms, speedup={24660.1/med_step:.2f}x)",
        flush=True,
    )
    assert losses[-1] < 0.05

    after = greedy_reply()
    print(f"  [QLoRA AFTER ] {after!r}", flush=True)
    assert "Antigravity-LG200-Starship" in after

    lora_path = "/tmp/qwen3_g28_lora.safetensors"
    n_saved = lora.save_lora(model, lora_path)
    with torch.no_grad():
        for p in model.parameters():
            if p.requires_grad:
                p.zero_()
    n_reloaded = lora.load_lora_(model, lora_path)
    reloaded = greedy_reply()
    print(f"  [QLoRA SAVE/RELOAD] saved={n_saved} reloaded={n_reloaded} -> {reloaded!r}", flush=True)
    assert reloaded == after


if __name__ == "__main__":
    test_storage_offset()
    test_async_ring_ab()
    test_gpu_qlora_dx()
    print("\nALL G28 VERIFICATION TESTS PASSED!", flush=True)
