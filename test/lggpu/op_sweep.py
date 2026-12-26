"""Correctness sweep for every operator this backend registers.

Why: bench_ops.py checks three fixed shapes, and the two silent-wrong-value bugs
this backend has had so far (add returning a 1-D tensor regardless of input rank,
and the argument-count/ticket mismatch) were both invisible to it.  On this
hardware a wrong dispatch does not necessarily error -- it can hang or, worse,
return plausible numbers -- so the cheap insurance is a battery that compares
device against CPU over a spread of shapes, ranks, views and scalars.

The reference is always the CPU kernel for the SAME expression on host tensors,
and the tolerance is per op:
  * add / mul / sub / relu are elementwise, so they must be BIT-equal (tol 0);
  * mm / addmm / _int_mm / _weight_int8pack_mm change the accumulation order
    (tiles, K-chunks), so they are compared relative to the output scale with a
    tolerance far below the device's measured error (1e-5 for the fp32 GEMMs,
    1e-4 for the int8 ones, whose sums are integers of larger magnitude).

Cases are named so a failure says what to fix, and every case that is EXPECTED to
fall back is marked -- a fallback is still checked for correctness, only the path
differs.

    carrier  = LG200
    submit   = KCD dispatch when the case is on the device, cpu_fallback otherwise
    kernel   = whatever the case's shape selects (printed in the summary line)

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 op_sweep.py
"""

import sys

import torch
import torch.lggpu as lggpu  # noqa: F401  (registers the lggpu backend)

CASES = []
# Cases whose contract is "must be rejected": a silent acceptance here would be
# a wrong-value path (group_size odd breaks the nibble addressing; odd k cannot
# even be expressed as 2 * packed_width).
RAISE_CASES = []
# Cases with a value-level contract that the (dev, cpu) comparison cannot state,
# e.g. "the result must contain NaN".  fn() returns True for pass.
CHECKS = []


def raises(name, fn):
    RAISE_CASES.append((name, fn))


def check(name, fn):
    CHECKS.append((name, fn))


def case(name, fn, tol, note=""):
    CASES.append((name, fn, tol, note))


def rel_of(dev, cpu):
    scale = float(cpu.abs().max())
    if scale == 0.0:
        return 0.0 if float(dev.abs().max()) == 0.0 else float("inf")
    return float((dev - cpu).abs().max()) / scale


# ---------------------------------------------------------------- elementwise
def elementwise():
    for opname, op in (("add", torch.add), ("mul", torch.mul), ("sub", torch.sub)):
        for shape in ((65536,), (1, 1536), (2, 3, 512), (1, 17920)):
            def f(op=op, shape=shape):
                a = torch.randn(*shape, device="lggpu")
                b = torch.randn(*shape, device="lggpu")
                return op(a, b).cpu(), op(a.cpu(), b.cpu())
            case(f"{opname} {shape}", f, 0.0)
        def f_odd(op=op):
            a = torch.randn(1000, device="lggpu")
            b = torch.randn(1000, device="lggpu")
            return op(a, b).cpu(), op(a.cpu(), b.cpu())
        case(f"{opname} 1000 (numel%32!=0, host)", f_odd, 0.0)

    def f_alpha():
        a = torch.randn(4096, device="lggpu")
        b = torch.randn(4096, device="lggpu")
        return torch.add(a, b, alpha=2.0).cpu(), torch.add(a.cpu(), b.cpu(), alpha=2.0)
    case("add alpha=2 (host)", f_alpha, 0.0)

    def f_view():
        base = torch.randn(2, 8192, device="lggpu")
        v = base[1]                      # storage_offset 8192, still contiguous
        return (v * 1.0).cpu(), (base.cpu()[1] * 1.0)
    case("mul on a view (storage_offset)", f_view, 0.0)

    def f_transposed():
        a = torch.randn(512, 512, device="lggpu").t()   # non-contiguous
        b = torch.randn(512, 512, device="lggpu").t()
        return (a * b).cpu(), (a.cpu() * b.cpu())
    case("mul transposed (non-contiguous, host)", f_transposed, 0.0)

    def f_relu():
        a = torch.randn(1, 8960, device="lggpu")
        return torch.relu(a).cpu(), torch.relu(a.cpu())
    case("relu (1,8960)", f_relu, 0.0)

    def activations():
        import torch.nn.functional as F
        acts = (
            ("relu", torch.relu, 0.0),
            ("relu_", lambda t: t.clone().relu_(), 0.0),
            ("silu", F.silu, 1e-6),
            ("silu_", lambda t: F.silu(t.clone(), inplace=True), 1e-6),
            ("gelu exact", F.gelu, 1e-6),
            ("gelu tanh", lambda t: F.gelu(t, approximate="tanh"), 1e-6),
            ("sigmoid", torch.sigmoid, 1e-6),
            ("sigmoid_", lambda t: t.clone().sigmoid_(), 1e-6),
            ("tanh", torch.tanh, 1e-6),
            ("tanh_", lambda t: t.clone().tanh_(), 1e-6),
            ("leaky_relu", lambda t: F.leaky_relu(t, 0.1), 0.0),
            ("leaky_relu_", lambda t: F.leaky_relu(t.clone(), 0.1, inplace=True), 0.0),
            ("relu6 (hardtanh)", F.relu6, 0.0),
            ("hardtanh_", lambda t: F.hardtanh(t.clone(), -2.5, 3.5, inplace=True), 0.0),
            ("hardswish", F.hardswish, 1e-6),
            ("hardswish_", lambda t: F.hardswish(t.clone(), inplace=True), 1e-6),
            ("hardsigmoid", F.hardsigmoid, 1e-6),
            ("hardsigmoid_", lambda t: F.hardsigmoid(t.clone(), inplace=True), 1e-6),
            ("elu", lambda t: F.elu(t, alpha=1.2), 1e-6),
            ("elu_", lambda t: F.elu(t.clone(), alpha=1.2, inplace=True), 1e-6),
            ("selu", F.selu, 1e-6),
            ("selu_", lambda t: F.selu(t.clone(), inplace=True), 1e-6),
            ("mish", F.mish, 2e-6),
            ("mish_", lambda t: F.mish(t.clone(), inplace=True), 2e-6),
            ("softplus", F.softplus, 1e-6),
        )
        for name, fn, tol in acts:
            def f_act(fn=fn):
                x = torch.randn(7, 515, device="lggpu") * 3.0
                return fn(x).cpu(), fn(x.cpu())
            case(f"act {name} (7,515)", f_act, tol)

        def f_act_strided():
            x = torch.randn(8, 256, device="lggpu") * 3.0
            a, b = x.chunk(2, dim=-1)
            ac, bc = x.cpu().chunk(2, dim=-1)
            dev = (torch.tanh(a) + F.gelu(b)).cpu()
            ref = torch.tanh(ac) + F.gelu(bc)
            return dev, ref
        case("act strided chunk tanh+gelu", f_act_strided, 1e-6)

        def f_act_out():
            x = torch.randn(1027, device="lggpu") * 3.0
            out = torch.empty_like(x)
            torch.sigmoid(x, out=out)
            return out.cpu(), torch.sigmoid(x.cpu())
        case("act sigmoid.out (1027)", f_act_out, 1e-6)
    activations()

    def f_broadcast_numel_equal():
        # EQUAL NUMEL, DIFFERENT SHAPES: [1536] * [1,1536].  The device path used to
        # accept this (it checked numel, not shape) and return empty_like(self), i.e. a
        # 1-D tensor -- the same class of bug as `add` returning 1-D, one broadcast
        # away.  Found by the end-to-end model probe inside RMSNorm's `weight * hidden`
        # (G7-perf.md 33).
        w = torch.randn(1536, device="lggpu")
        x = torch.randn(1, 1536, device="lggpu")
        return (w * x).cpu(), w.cpu() * x.cpu()
    case("mul [1536]x[1,1536] (broadcast, equal numel)", f_broadcast_numel_equal, 0.0)

    def f_broadcast_rowwise():
        # The next step out: [2,1536] + [1536] is NOT equal-numel, so it must fall back.
        a = torch.randn(2, 1536, device="lggpu")
        b = torch.randn(1536, device="lggpu")
        return (a + b).cpu(), a.cpu() + b.cpu()
    case("add [2,1536]+[1536] (broadcast, host)", f_broadcast_rowwise, 0.0)


# ---------------------------------------------------------------- fp32 GEMM
def gemms():
    for m, n, k in ((256, 256, 2048), (256, 256, 2049), (256, 256, 4096),
                    (128, 100, 256), (128, 100, 2049),
                    (1024, 1024, 1024), (128, 128, 128), (64, 64, 64), (96, 96, 96)):
        def f(m=m, n=n, k=k):
            a = torch.randn(m, k, device="lggpu")
            b = torch.randn(k, n, device="lggpu")
            return torch.mm(a, b).cpu(), torch.mm(a.cpu(), b.cpu())
        note = "" if (m >= 64 and n >= 64) else " (host: <64 gate)"
        case(f"mm {m}x{n}x{k}{note}", f, 1e-5)

    def f_btransposed():
        m, n, k = 256, 256, 1536
        a = torch.randn(m, k, device="lggpu")
        w = torch.randn(n, k, device="lggpu")            # nn.Linear's layout
        return torch.mm(a, w.t()).cpu(), torch.mm(a.cpu(), w.cpu().t())
    case("mm transposed B (Linear layout)", f_btransposed, 1e-5)

    def f_addmm_vec():
        m, n, k = 512, 512, 512
        a = torch.randn(m, k, device="lggpu")
        w = torch.randn(n, k, device="lggpu")
        bias = torch.randn(n, device="lggpu")
        return (torch.addmm(bias, a, w.t()).cpu(),
                torch.addmm(bias.cpu(), a.cpu(), w.cpu().t()))
    case("addmm bias[n] (Linear)", f_addmm_vec, 1e-5)

    def f_addmm_mat():
        m, n, k = 128, 128, 512
        a = torch.randn(m, k, device="lggpu")
        b = torch.randn(k, n, device="lggpu")
        bias = torch.randn(m, n, device="lggpu")
        return (torch.addmm(bias, a, b).cpu(), torch.addmm(bias.cpu(), a.cpu(), b.cpu()))
    case("addmm bias[m,n]", f_addmm_mat, 1e-5)

    def f_addmm_non64():
        m, n, k = 128, 100, 256
        a = torch.randn(m, k, device="lggpu")
        w = torch.randn(n, k, device="lggpu")
        bias = torch.randn(n, device="lggpu")
        return (torch.addmm(bias, a, w.t()).cpu(),
                torch.addmm(bias.cpu(), a.cpu(), w.cpu().t()))
    case("addmm 128x100x256 bias[n]", f_addmm_non64, 1e-5)

    def f_addmm_beta():
        m, n, k = 128, 128, 512
        a = torch.randn(m, k, device="lggpu")
        b = torch.randn(k, n, device="lggpu")
        bias = torch.randn(n, device="lggpu")
        return (torch.addmm(bias, a, b, beta=2.0).cpu(),
                torch.addmm(bias.cpu(), a.cpu(), b.cpu(), beta=2.0))
    case("addmm beta=2 (host)", f_addmm_beta, 1e-5)


# ---------------------------------------------------------------- int8
def int_ops():
    for m, n, k in ((256, 256, 256), (64, 64, 64), (1, 1024, 1024), (48, 1024, 48)):
        def f(m=m, n=n, k=k):
            a = torch.randint(-128, 127, (m, k), dtype=torch.int8, device="lggpu")
            b = torch.randint(-128, 127, (k, n), dtype=torch.int8, device="lggpu")
            return torch._int_mm(a, b).cpu(), torch._int_mm(a.cpu(), b.cpu())
        case(f"_int_mm {m}x{n}x{k}", f, 1e-4)

    for k, n in ((1024, 1024), (1536, 8960), (1536, 2048)):
        def f(k=k, n=n):
            x = torch.randn(1, k, device="lggpu")
            w = torch.randint(-128, 127, (n, k), dtype=torch.int8, device="lggpu")
            s = torch.rand(n, device="lggpu") * 0.01
            return (torch._weight_int8pack_mm(x, w, s).cpu(),
                    torch._weight_int8pack_mm(x.cpu(), w.cpu(), s.cpu()))
        case(f"_weight_int8pack_mm 1x{k}x{n}", f, 1e-4)

    def f_wview():
        # The GEMV launcher used to take the weight BO's base pointer and ignore
        # storage_offset, so a ROW-SLICED weight silently used the wrong rows.
        # This case is the one that catches it.
        k, n, pad = 1024, 2048, 64
        base = torch.randint(-128, 127, (n + pad, k), dtype=torch.int8)
        sbase = torch.rand(n + pad) * 0.01
        wd = base.to("lggpu")[pad:]
        sd = sbase.to("lggpu")[pad:]
        x = torch.randn(1, k, device="lggpu")
        return (torch._weight_int8pack_mm(x, wd, sd).cpu(),
                torch._weight_int8pack_mm(x.cpu(), base[pad:], sbase[pad:]))
    case("_weight_int8pack_mm weight row-view (storage_offset)", f_wview, 1e-4)

    def f_wcol():
        # Same class, on the ACTIVATION: a column view is contiguous with a
        # storage_offset, and the GEMV launcher reads it directly.
        k, kk = 1024, 64
        xbase = torch.randn(1, k + kk, device="lggpu")
        xv = xbase[:, kk:]
        w = torch.randint(-128, 127, (512, k), dtype=torch.int8, device="lggpu")
        s = torch.rand(512, device="lggpu") * 0.01
        return (torch._weight_int8pack_mm(xv, w, s).cpu(),
                torch._weight_int8pack_mm(xbase.cpu()[:, kk:], w.cpu(), s.cpu()))
    case("_weight_int8pack_mm activation column-view", f_wcol, 1e-4)

    def f_imview():
        # _int_mm packs both operands on the host, so a sliced int8 operand has
        # to be offset before the packer runs.
        m, n, k, pad = 128, 128, 256, 64
        abase = torch.randint(-128, 127, (m + pad, k), dtype=torch.int8)
        av = abase.to("lggpu")[pad:]
        b = torch.randint(-128, 127, (k, n), dtype=torch.int8, device="lggpu")
        return (torch._int_mm(av, b).cpu(), torch._int_mm(abase[pad:], b.cpu()))
    case("_int_mm A row-view (storage_offset)", f_imview, 1e-4)


# ---------------------------------------------------------------- gather
def gathers():
    for isint, nidx in ((False, 1), (False, 64), (True, 1), (True, 64)):
        def f(isint=isint, nidx=nidx):
            rows, cols = 4096, 1536
            tab = (torch.randint(-128, 127, (rows, cols), dtype=torch.int8) if isint
                   else torch.randn(rows, cols))
            idx = torch.randint(0, rows, (nidx,))
            tabd, idxd = tab.to("lggpu"), idx.to("lggpu")
            return (torch.index_select(tabd, 0, idxd).cpu(), torch.index_select(tab, 0, idx))
        tag = "int8" if isint else "f32"
        case(f"index_select {tag} {nidx} row(s) of 4096x1536", f, 0.0)

    def f_embed():
        # The shape nn.Embedding actually produces, plus the view it returns.
        vocab, hid = 151936, 1536
        w = torch.randn(vocab, hid).to("lggpu")
        ids = torch.tensor([[7, 42, 999]])
        return (torch.nn.functional.embedding(ids.to("lggpu"), w).cpu(),
                torch.nn.functional.embedding(ids, w.cpu()))
    case("F.embedding 3 ids from 151936x1536 (f32)", f_embed, 0.0)


# ---------------------------------------------------------------- concat
def concats():
    def f_kv():
        # The decode KV-cache append: cat along a middle dim, 12 outer blocks.
        # All three lengths are checked (flattened, since their shapes differ).
        dev_parts, cpu_parts = [], []
        for t in (1, 7, 64):
            past = torch.randn(1, 12, t, 128, device="lggpu")
            new = torch.randn(1, 12, 1, 128, device="lggpu")
            dev_parts.append(torch.cat([past, new], dim=2).cpu().reshape(-1))
            cpu_parts.append(torch.cat([past.cpu(), new.cpu()], dim=2).reshape(-1))
        return torch.cat(dev_parts), torch.cat(cpu_parts)
    case("cat KV cache [1,12,t,128] dim=2 (t=1,7,64)", f_kv, 0.0)

    def f_dim0():
        a = torch.randn(64, 32, device="lggpu")
        b = torch.randn(17, 32, device="lggpu")   # ragged along the cat dim
        c = torch.randn(3, 32, device="lggpu")
        return (torch.cat([a, b, c], dim=0).cpu(), torch.cat([a.cpu(), b.cpu(), c.cpu()], dim=0))
    case("cat 3 tensors dim=0 (ragged)", f_dim0, 0.0)

    def f_dim_last():
        a = torch.randn(4, 8, device="lggpu")
        b = torch.randn(4, 5, device="lggpu")
        return (torch.cat([a, b], dim=-1).cpu(), torch.cat([a.cpu(), b.cpu()], dim=-1))
    case("cat dim=-1", f_dim_last, 0.0)

    def f_int8():
        a = torch.randint(-128, 127, (32, 16), dtype=torch.int8, device="lggpu")
        b = torch.randint(-128, 127, (8, 16), dtype=torch.int8, device="lggpu")
        return (torch.cat([a, b], dim=0).cpu(), torch.cat([a.cpu(), b.cpu()], dim=0))
    case("cat int8 dim=0", f_int8, 0.0)

    def f_empty():
        a = torch.randn(4, 8, device="lggpu")
        e = torch.zeros(0, 8, device="lggpu")
        return (torch.cat([a, e], dim=0).cpu(), torch.cat([a.cpu(), e.cpu()], dim=0))
    case("cat with a 0-row input", f_empty, 0.0)


# ---------------------------------------------------------------- attention shapes
def attention_shapes():
    def f_repeat_kv():
        # HF's repeat_kv: expand then reshape, which forces a materialising copy
        # through clone(Contiguous).  clone is unregistered ON PURPOSE (G7-perf.md
        # 24.2), so this checks the composite path it relies on.
        b, kv, t, d, groups = 1, 2, 64, 128, 6
        x = torch.randn(b, kv, t, d)
        xd = x.to("lggpu")
        dev = xd[:, :, None, :, :].expand(b, kv, groups, t, d).reshape(b, kv * groups, t, d)
        cpu = x[:, :, None, :, :].expand(b, kv, groups, t, d).reshape(b, kv * groups, t, d)
        return dev.cpu(), cpu
    case("repeat_kv expand+reshape (clone composite)", f_repeat_kv, 0.0)

    def f_gqa_f16kv():
        # The fp16 KV path runs its own converter; finite values exercise the
        # exact bias arithmetic without touching the inf/NaN branches.
        torch.manual_seed(11)
        q = torch.randn(1, 2, 1, 16, device="lggpu")
        k = torch.randn(1, 1, 8, 16, device="lggpu").half()
        v = torch.randn(1, 1, 8, 16, device="lggpu").half()
        dev = torch.ops.lggpu.gqa_attention(q, k, v, 0.25)
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.cpu(), k.cpu().float(), v.cpu().float(), scale=0.25)
        return dev.cpu(), ref
    case("gqa_attention fp16 k/v (finite)", f_gqa_f16kv, 1e-4)

    def f_transpose_contig():
        # attn_output.transpose(1, 2).contiguous() from eager_attention_forward.
        x = torch.randn(1, 1, 12, 128, device="lggpu")
        return (x.transpose(1, 2).contiguous().cpu(),
                x.cpu().transpose(1, 2).contiguous())
    case("transpose(1,2).contiguous()", f_transpose_contig, 0.0)

    def f_bmm_strided():
        a = torch.randn(2, 4, 32, device="lggpu")
        b = torch.randn(2, 48, 32, device="lggpu").transpose(1, 2)
        return torch.bmm(a, b).cpu(), torch.bmm(a.cpu(), b.cpu())
    case("bmm strided [2,4,32]@[2,32,48]", f_bmm_strided, 1e-5)

    def f_matmul4d():
        # torch.matmul on 4-D decomposes to bmm: [1,12,1,d] @ [1,12,d,t].
        q = torch.randn(1, 12, 1, 128, device="lggpu")
        k = torch.randn(1, 12, 64, 128, device="lggpu")
        return (torch.matmul(q, k.transpose(2, 3)).cpu(),
                torch.matmul(q.cpu(), k.cpu().transpose(2, 3)))
    case("matmul 4-D (bmm path)", f_matmul4d, 1e-5)

    def f_softmax():
        s = torch.randn(1, 12, 1, 128, device="lggpu")
        r = torch.nn.functional.softmax(s, dim=-1, dtype=torch.float32)
        return r.cpu(), torch.nn.functional.softmax(s.cpu(), dim=-1, dtype=torch.float32)
    case("softmax dim=-1 dtype=fp32", f_softmax, 1e-6)


# ------------------------------------------------------------------- fused ops
def fused_ops():
    """The lggpu.* custom ops a model calls directly.

    Their names collide with aten ops, so a coverage grep for "rms_norm" in this
    file looked satisfied while the fused entry points were never called.  Each
    case here calls torch.ops.lggpu.<op> and compares against a CPU
    reference built from the same inputs in fp64 where the reduction order
    matters.
    """

    def f_rms():
        x = torch.randn(4, 256)
        w = torch.randn(256)
        eps = 1e-6
        dev = torch.ops.lggpu.rms_norm(x.to("lggpu"), w.to("lggpu"), eps).cpu()
        xd = x.double()
        ref = (xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + eps) * w.double()).float()
        return dev, ref
    case("lggpu.rms_norm", f_rms, 1e-5)

    def f_ln():
        x = torch.randn(4, 256)
        w = torch.randn(256)
        b = torch.randn(256)
        eps = 1e-5
        dev = torch.ops.lggpu.layer_norm(
            x.to("lggpu"), w.to("lggpu"), b.to("lggpu"), eps
        ).cpu()
        return dev, torch.nn.functional.layer_norm(x, (256,), w, b, eps)
    case("lggpu.layer_norm", f_ln, 1e-5)

    def f_gelu_exact():
        x = torch.randn(1000)
        dev = torch.ops.lggpu.gelu(x.to("lggpu"), False).cpu()
        return dev, torch.nn.functional.gelu(x)
    case("lggpu.gelu exact", f_gelu_exact, 1e-6)

    def f_gelu_tanh():
        x = torch.randn(1024)
        dev = torch.ops.lggpu.gelu(x.to("lggpu"), True).cpu()
        return dev, torch.nn.functional.gelu(x, approximate="tanh")
    case("lggpu.gelu tanh", f_gelu_tanh, 1e-6)

    def f_swiglu():
        g = torch.randn(8, 512)
        u = torch.randn(8, 512)
        dev = torch.ops.lggpu.swiglu(g.to("lggpu"), u.to("lggpu")).cpu()
        return dev, torch.nn.functional.silu(g) * u
    case("lggpu.swiglu", f_swiglu, 1e-6)

    def f_rope():
        d = 64
        q = torch.randn(6, d)
        cos = torch.randn(6, d)
        sin = torch.randn(6, d)
        dev = torch.ops.lggpu.rope(
            q.to("lggpu"), cos.to("lggpu"), sin.to("lggpu")
        ).cpu()
        rot = torch.cat([-q[..., d // 2:], q[..., : d // 2]], dim=-1)
        return dev, q * cos + rot * sin
    case("lggpu.rope", f_rope, 1e-6)

    def f_conv_i8():
        x = torch.randn(1, 4, 8, 8)
        w_i8 = torch.randint(-127, 127, (6, 4, 3, 3), dtype=torch.int8)
        s = torch.rand(6) + 0.1
        bias = torch.randn(6)
        dev = torch.ops.lggpu.conv2d_int8pack(
            x.to("lggpu"),
            w_i8.to("lggpu"),
            s.to("lggpu"),
            bias.to("lggpu"),
            1, 1, 1, 1,
        ).cpu()
        wf = w_i8.float() * s[:, None, None, None]
        return dev, torch.nn.functional.conv2d(x, wf, bias, 1, 1)
    case("lggpu.conv2d_int8pack", f_conv_i8, 1e-5)

    def f_w8_prefill_mma_non64():
        import torch.lggpu as lggpu
        prev = lggpu.get_prefill_mma()
        lggpu.set_prefill_mma(True)
        try:
            x = torch.randn(16, 256, device="lggpu")
            w = torch.randint(-64, 64, (100, 256), dtype=torch.int8, device="lggpu")
            s = torch.rand(100, device="lggpu") * 0.01 + 0.005
            return (torch._weight_int8pack_mm(x, w, s).cpu(),
                    torch._weight_int8pack_mm(x.cpu(), w.cpu(), s.cpu()))
        finally:
            lggpu.set_prefill_mma(prev)
    case("_weight_int8pack_mm prefill m=16 n=100 MMA", f_w8_prefill_mma_non64, 3e-2)

    def f_w8_prefill_fgemm_non64():
        import torch.lggpu as lggpu
        prev = lggpu.get_prefill_mma()
        lggpu.set_prefill_mma(False)
        try:
            x = torch.randn(64, 256, device="lggpu")
            w = torch.randint(-64, 64, (100, 256), dtype=torch.int8, device="lggpu")
            s = torch.rand(100, device="lggpu") * 0.01 + 0.005
            return (torch._weight_int8pack_mm(x, w, s).cpu(),
                    torch._weight_int8pack_mm(x.cpu(), w.cpu(), s.cpu()))
        finally:
            lggpu.set_prefill_mma(prev)
    case("_weight_int8pack_mm prefill m=64 n=100 fgemm", f_w8_prefill_fgemm_non64, 1e-4)

    def f_gdn():
        import torch.nn.functional as F
        torch.manual_seed(7)
        B, S, Hk, Hv, D, K = 1, 4, 2, 4, 16, 4
        kd, vd = Hk * D, Hv * D
        cd = 2 * kd + vd
        qkvz = torch.randn(B, S, cd + vd)
        ba = torch.randn(B, S, 2 * Hv)
        cw = torch.randn(cd, K)
        dt_b = torch.randn(Hv)
        sa = -torch.rand(Hv) - 0.1
        nw = torch.randn(D)
        cs0 = torch.randn(B, cd, K - 1)
        ss0 = torch.randn(B, Hv, D, D)
        cs_d = cs0.clone().to("lggpu")
        ss_d = ss0.clone().to("lggpu")
        got = torch.ops.lggpu.gated_delta_net(
            qkvz.to("lggpu"), ba.to("lggpu"), cw.to("lggpu"),
            dt_b.to("lggpu"), sa.to("lggpu"), nw.to("lggpu"),
            cs_d, ss_d, Hk, 1e-6,
        ).cpu()
        # Reference on CPU
        cs_r = cs0.clone()
        ss_r = ss0.clone()
        rep = Hv // Hk
        outs = []
        for t in range(S):
            win = torch.cat([cs_r, qkvz[:, t : t + 1, :cd].transpose(1, 2)], dim=2)
            cs_r = win[:, :, 1:].clone()
            conv_y = F.silu((win * cw.unsqueeze(0)).sum(dim=2))
            q = conv_y[:, :kd].view(B, Hk, D)
            k = conv_y[:, kd : 2 * kd].view(B, Hk, D)
            v = conv_y[:, 2 * kd :].view(B, Hv, D)
            q = F.normalize(q, p=2, dim=-1) * (D ** -0.5)
            k = F.normalize(k, p=2, dim=-1)
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
            beta = torch.sigmoid(ba[:, t, :Hv])
            decay = torch.exp(F.softplus(ba[:, t, Hv:] + dt_b) * sa)
            ss_r = ss_r * decay[..., None, None]
            sk = (ss_r * k.unsqueeze(-1)).sum(dim=-2)
            delta = (v - sk) * beta.unsqueeze(-1)
            ss_r = ss_r + k.unsqueeze(-1) * delta.unsqueeze(-2)
            y_raw = (ss_r * q.unsqueeze(-1)).sum(dim=-2)
            z = qkvz[:, t, cd:].view(B, Hv, D)
            rms = torch.rsqrt((y_raw * y_raw).mean(dim=-1, keepdim=True) + 1e-6)
            outs.append((y_raw * rms * nw) * F.silu(z))
        ref = torch.stack(outs, dim=1).reshape(B, S, vd)
        if rel_of(cs_d.cpu(), cs_r) > 1e-5 or rel_of(ss_d.cpu(), ss_r) > 1e-5:
            raise AssertionError("gated_delta_net state mismatch")
        return got, ref
    case("lggpu.gated_delta_net", f_gdn, 1e-5)

    def f_causal_st(S, T):
        # The fused causal arm is S == T only.  With S != T the reference is the
        # TOP-LEFT mask, and before this was handled the device answer was rel
        # ~1.0 for both directions (wrong mask for S < T, no mask for S > T).
        def run():
            q = torch.randn(1, 2, S, 32)
            k = torch.randn(1, 2, T, 32)
            v = torch.randn(1, 2, T, 32)
            dev = torch.nn.functional.scaled_dot_product_attention(
                q.to("lggpu"), k.to("lggpu"), v.to("lggpu"), is_causal=True
            ).cpu()
            ref = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=True
            )
            return dev, ref
        return run
    case("sdpa is_causal S=4 T=128", f_causal_st(4, 128), 1e-5)
    case("sdpa is_causal S=4 T=8", f_causal_st(4, 8), 1e-5)
    case("sdpa is_causal S=8 T=4", f_causal_st(8, 4), 1e-5)

    def f_int8_dx():
        # dx = dy @ (w * scale[:, None]); the weight stays int8 and the scale is
        # per output column of the forward, i.e. per row of w here.
        dy = torch.randn(3, 16)
        w = torch.randint(-127, 127, (16, 64), dtype=torch.int8)
        s = torch.rand(16) + 0.1
        dev = torch.ops.lggpu.weight_int8pack_dx(
            dy.to("lggpu"), w.to("lggpu"), s.to("lggpu")
        ).cpu()
        return dev, dy @ (w.float() * s[:, None])
    case("lggpu.weight_int8pack_dx", f_int8_dx, 1e-5)

    def f_gqa_f16kv():
        # The fused op has an fp16 K/V arm (decode stores the cache in fp16);
        # nothing in this file exercised it, so a decode shape is compared
        # against the same math in fp32.
        torch.manual_seed(5)
        q = torch.randn(1, 12, 1, 128)
        k = torch.randn(1, 2, 38, 128).half()
        v = torch.randn(1, 2, 38, 128).half()
        dev = torch.ops.lggpu.gqa_attention(
            q.to("lggpu"), k.to("lggpu"), v.to("lggpu"), None, None, None, False
        ).cpu()
        kf = k.float().repeat_interleave(6, dim=1)
        vf = v.float().repeat_interleave(6, dim=1)
        return dev, torch.nn.functional.scaled_dot_product_attention(q, kf, vf)
    case("lggpu.gqa_attention fp16 kv", f_gqa_f16kv, 1e-4)

    def f_u4_dx():
        # No independent dequantiser in this tree, so the forward is the oracle:
        # weight_int4pack_mm(eye(k), w, s) returns W^T, and dx must equal dy @ W.
        # That is the contract a user calls (forward and its dx on the same
        # packed weight), even though it cannot catch a wrong W shared by both.
        n, k, g = 4, 8, 2
        w = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
        s = torch.rand(n, k // g) + 0.1
        dy = torch.randn(3, n)
        eye = torch.eye(k)
        w_t = torch.ops.lggpu.weight_int4pack_mm(
            eye.to("lggpu"), w.to("lggpu"), s.to("lggpu"), g
        ).cpu()
        w_f = w_t.t()  # dequantised [n, k]
        dev = torch.ops.lggpu.weight_int4pack_dx(
            dy.to("lggpu"), w.to("lggpu"), s.to("lggpu"), g
        ).cpu()
        return dev, dy @ w_f
    case("lggpu.weight_int4pack_dx", f_u4_dx, 1e-5)

    def hproj_bias_fuses():
        """Horizontal fusion must match weight_int8pack_mm_bias (e.g. Qwen2.5 QKV)."""
        from torch.lggpu.compile import fuse_lggpu_graph
        import torch.fx as fx

        class BiasQKV(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = torch.randint(-8, 8, (64, 256), dtype=torch.int8)
                self.s1 = torch.rand(64) + 0.1
                self.b1 = torch.randn(64)
                self.w2 = torch.randint(-8, 8, (128, 256), dtype=torch.int8)
                self.s2 = torch.rand(128) + 0.1
                self.b2 = torch.randn(128)

            def forward(self, x):
                return (
                    torch.ops.lggpu.weight_int8pack_mm_bias(x, self.w1, self.s1, self.b1),
                    torch.ops.lggpu.weight_int8pack_mm_bias(x, self.w2, self.s2, self.b2),
                )

        torch.manual_seed(3)
        mod = BiasQKV()
        fut = fuse_lggpu_graph(fx.symbolic_trace(mod))
        fused = any(
            n.op == "call_module"
            and type(fut.get_submodule(str(n.target))).__name__ == "_FusedHorizontalProj"
            for n in fut.graph.nodes
        )
        x = torch.randn(1, 256).to("lggpu")
        mod.w1, mod.s1, mod.b1 = mod.w1.to("lggpu"), mod.s1.to("lggpu"), mod.b1.to("lggpu")
        mod.w2, mod.s2, mod.b2 = mod.w2.to("lggpu"), mod.s2.to("lggpu"), mod.b2.to("lggpu")
        fut.w1, fut.s1, fut.b1 = mod.w1, mod.s1, mod.b1
        fut.w2, fut.s2, fut.b2 = mod.w2, mod.s2, mod.b2
        r0, r1 = mod(x)
        g0, g1 = fut(x)
        return bool(fused and rel_of(g0.cpu(), r0.cpu()) <= 1e-4 and rel_of(g1.cpu(), r1.cpu()) <= 1e-4)

    check("torch.compile fuses weight_int8pack_mm_bias", hproj_bias_fuses)

    def pack_in_place_refresh():
        """pack_in_place_ permutes the weight into its own BO; GEMV must not move.

        The device arm has to be on for the permutation to mean anything (the
        host path reads the raw layout), and Cfg() is read once per process, so
        this runs a child interpreter rather than switching the parent.
        """
        import os
        import subprocess
        import sys

        code = r"""
import torch
n, k = 256, 1024
torch.manual_seed(0)
w = torch.randint(-8, 8, (n, k), dtype=torch.int8)
x = torch.randn(1, k)
s = torch.rand(n)
wd = w.to("lggpu")
y1 = torch._weight_int8pack_mm(x.to("lggpu"), wd, s.to("lggpu")).cpu()
ref = x @ (w.float() * s[:, None]).T
torch.ops.lggpu.pack_in_place_(wd)
y2 = torch._weight_int8pack_mm(x.to("lggpu"), wd, s.to("lggpu")).cpu()
rel = float((y2 - ref).abs().max()) / (float(ref.abs().max()) + 1e-12)
rel1 = float((y1 - ref).abs().max()) / (float(ref.abs().max()) + 1e-12)
print(f"RESULT first={rel1:.3e} packed={rel:.3e}")
raise SystemExit(0 if rel <= 1e-4 else 1)
"""
        env = dict(os.environ)
        env["LGGPU_TORCH_GEMV"] = "1"
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300
        )
        return r.returncode == 0
    check("lggpu.pack_in_place_ keeps GEMV", pack_in_place_refresh)

    def fgemm_gid8_refused():
        """LGGPU_TORCH_FGEMM_GID+W8 must not answer: the W=8 grid is wrong.

        Measured 2026-12-01: with both envs mm(256,1024,256) returned abs_sum
        1.03e+05 against the reference's 1.67e+06 and 1024^3 came out at rel 1.0.
        The launcher now refuses the combination and falls back to the ticket
        image, so the answer must match the CPU with the envs set.
        """
        import os
        import subprocess
        import sys

        code = r"""
import torch
torch.manual_seed(0)
a = torch.randn(256, 1024); b = torch.randn(1024, 256)
dev = torch.mm(a.to("lggpu"), b.to("lggpu")).cpu()
ref = a @ b
rel = float((dev - ref).abs().max()) / (float(ref.abs().max()) + 1e-12)
print(f"RESULT rel={rel:.3e}")
raise SystemExit(0 if rel <= 1e-5 else 1)
"""
        env = dict(os.environ)
        env["LGGPU_TORCH_FGEMM_GID"] = "1"
        env["LGGPU_TORCH_FGEMM_W8"] = "1"
        r = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300
        )
        return r.returncode == 0
    check("fgemm gid+W8 falls back instead of answering", fgemm_gid8_refused)

    def hproj_fuses_and_refreshes():
        """torch.compile's horizontal projection fuse: it must fire, and refresh.

        The pass used to require every weight to precede the first projection,
        which no real module satisfies (w2 comes after proj1), so it never fired;
        and its concat cache keyed on the address only, so an in-place weight
        update kept the old product.
        """
        import torch.fx as fx

        from torch.lggpu.compile import fuse_lggpu_graph

        class TwoProj(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = torch.randint(-8, 8, (64, 256), dtype=torch.int8)
                self.s1 = torch.rand(64) + 0.1
                self.w2 = torch.randint(-8, 8, (192, 256), dtype=torch.int8)
                self.s2 = torch.rand(192) + 0.1

            def forward(self, x):
                return (
                    torch._weight_int8pack_mm(x, self.w1, self.s1),
                    torch._weight_int8pack_mm(x, self.w2, self.s2),
                )

        torch.manual_seed(0)
        mod = TwoProj()
        fut = fuse_lggpu_graph(fx.symbolic_trace(mod))
        fused = any(
            n.op == "call_module"
            and type(fut.get_submodule(str(n.target))).__name__ == "_FusedHorizontalProj"
            for n in fut.graph.nodes
        )
        x = torch.randn(1, 256)
        xd = x.to("lggpu")
        a1, b1 = fut(xd)
        r1 = x @ (mod.w1.float() * mod.s1[:, None]).T
        new_w1 = torch.randint(-8, 8, mod.w1.shape, dtype=torch.int8)
        new_w2 = torch.randint(-8, 8, mod.w2.shape, dtype=torch.int8)
        mod.w1.copy_(new_w1)
        mod.w2.copy_(new_w2)
        a2, b2 = fut(xd)
        r2 = x @ (new_w1.float() * mod.s1[:, None]).T
        r2b = x @ (new_w2.float() * mod.s2[:, None]).T
        rel = max(rel_of(a1.cpu(), r1), rel_of(a2.cpu(), r2), rel_of(b2.cpu(), r2b))
        return bool(fused and rel <= 1e-5)

    check("compile hproj fires + refreshes", hproj_fuses_and_refreshes)

    def hproj_interleaved_mlp_topo():
        """Interleaved MLP (proj1 -> silu -> reshape2 -> proj2) must stay topo-valid."""
        import torch.fx as fx
        import torch.nn.functional as F

        from torch.lggpu.compile import fuse_lggpu_graph

        class InterleavedMLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w1 = torch.randint(0, 256, (128, 128), dtype=torch.uint8)
                self.s1 = torch.rand(128, 2) + 0.1
                self.w2 = torch.randint(0, 256, (128, 128), dtype=torch.uint8)
                self.s2 = torch.rand(128, 2) + 0.1

            def forward(self, x):
                x1 = x.reshape(-1, 256)
                p1 = torch.ops.lggpu.weight_int4pack_mm(x1, self.w1, self.s1, 128)
                a1 = F.silu(p1.reshape(1, 2, 128))
                x2 = x.reshape(-1, 256)
                p2 = torch.ops.lggpu.weight_int4pack_mm(x2, self.w2, self.s2, 128)
                return a1 * p2.reshape(1, 2, 128)

        torch.manual_seed(0)
        mod = InterleavedMLP()
        fut = fuse_lggpu_graph(fx.symbolic_trace(mod))
        fut.graph.lint()
        x = torch.randn(1, 2, 256)
        xd = x.to("lggpu")
        got = fut(xd).cpu()
        ref = mod(x)
        return rel_of(got, ref) <= 1e-4

    check("compile hproj interleaved MLP topo", hproj_interleaved_mlp_topo)

    def pack_in_place_refuses_padded_tiers():
        """pack_in_place_ must refuse k!=k_tier / n!=n_pad instead of double-packing."""
        ok = True
        for n, k in ((2048, 6144), (2049, 1024)):
            w4 = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="lggpu")
            s4 = (torch.rand(n, k // 128) + 0.1).to("lggpu")
            try:
                torch.ops.lggpu.pack_in_place_(w4, s4)
                ok = False
            except RuntimeError:
                pass
        for n, k in ((3072, 768), (51865, 1024)):
            w8 = torch.randint(-8, 8, (n, k), dtype=torch.int8, device="lggpu")
            try:
                torch.ops.lggpu.pack_in_place_(w8)
                ok = False
            except RuntimeError:
                pass
        return ok

    check("pack_in_place_ refuses padded tiers", pack_in_place_refuses_padded_tiers)

    def moe_formb_fuses():
        """fast_hf Form B (ModuleList experts) fused == unfused reference.

        Synthesised from Int4Linear over random fp32 weights, so it needs no
        checkpoint.  The reference is the same block computed through the
        unfused expert linears; this validates the fusion wiring, not the
        kernels.
        """
        import torch.nn.functional as F

        from fast_hf import _fuse_moe_module
        from torch.lggpu.quant import Int4Linear

        hid, inter, E, topk = 256, 256, 3, 2

        class Expert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = Int4Linear(torch.randn(2 * inter, hid))
                self.down_proj = Int4Linear(torch.randn(hid, inter))

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = torch.nn.Linear(hid, E, bias=False)
                self.experts = torch.nn.ModuleList([Expert() for _ in range(E)])
                self.top_k = topk

        def ref_of(mod, x):
            shape = x.shape
            xf = x.reshape(-1, shape[-1])
            logits = mod.gate(xf)
            vals, idx = logits.topk(topk, dim=-1)
            vals = torch.softmax(vals, dim=-1)
            out = torch.zeros_like(xf)
            for t in range(xf.size(0)):
                for j in range(topk):
                    e = int(idx[t, j])
                    gu = mod.experts[e].gate_up_proj(xf[t : t + 1])
                    g, u = gu.chunk(2, dim=-1)
                    out[t : t + 1] += vals[t, j] * mod.experts[e].down_proj(F.silu(g) * u)
            return out.reshape(shape)

        torch.manual_seed(0)
        mod = Block().to("lggpu")
        x = torch.randn(1, 1, hid).to("lggpu")
        ref = ref_of(mod, x)
        ok = _fuse_moe_module(mod)
        fused = mod(x)
        out = fused[0] if isinstance(fused, tuple) else fused
        return bool(ok and rel_of(out.cpu(), ref.cpu()) <= 1e-4)

    check("fast_hf MoE Form B fused == unfused", moe_formb_fuses)

    def moe_inplace_vs_fresh():
        """A rewritten expert must not be served from the pack cache.

        No reference implementation is needed: the same bytes go in twice, once
        through an in-place copy_ (same address) and once behind a fresh tensor
        (cold cache).  This is the probe that caught the stale q4 pack; with the
        device arm off (the default here) it still exercises the op and the
        shape contract.
        """
        torch.manual_seed(11)
        E, D, inter = 2, 256, 256
        in_out = 2 * inter
        in_w = [torch.randint(0, 255, (in_out, D // 2), dtype=torch.uint8) for _ in range(E)]
        in_s = [torch.randn(in_out, D // 128) for _ in range(E)]
        out_w = [torch.randint(0, 255, (D, inter // 2), dtype=torch.uint8) for _ in range(E)]
        out_s = [torch.randn(D, inter // 128) for _ in range(E)]
        x = torch.randn(1, D).to("lggpu")
        logits = torch.tensor([[1.0, 0.0]]).to("lggpu")
        dev_in = [t.to("lggpu") for t in in_w]
        dev_s = [t.to("lggpu") for t in in_s]
        dev_out = [t.to("lggpu") for t in out_w]
        dev_sout = [t.to("lggpu") for t in out_s]

        def call(win, sin, wout, sout):
            return torch.ops.lggpu.moe_w4_decode(
                x, logits, win, sin, wout, sout, 1, 128, True, True
            ).cpu()

        call(dev_in, dev_s, dev_out, dev_sout)
        new_in = torch.randint(0, 255, (in_out, D // 2), dtype=torch.uint8)
        new_out = torch.randint(0, 255, (D, inter // 2), dtype=torch.uint8)
        ptr = dev_in[0].data_ptr()
        dev_in[0].copy_(new_in.to("lggpu"))
        dev_out[0].copy_(new_out.to("lggpu"))
        assert dev_in[0].data_ptr() == ptr
        cached = call(dev_in, dev_s, dev_out, dev_sout)
        fresh = call(
            [new_in.to("lggpu")] + dev_in[1:],
            dev_s,
            [new_out.to("lggpu")] + dev_out[1:],
            dev_sout,
        )
        return bool(torch.equal(cached, fresh))
    check("lggpu.moe_w4_decode in-place refresh", moe_inplace_vs_fresh)


def reject_contracts():
    # A silent accept here returns wrong gradients: the i4 decoder assumes the
    # group's nibbles are byte-aligned inside the row (g_bytes = group_size / 2).
    def f_dx_odd_group():
        dy = torch.randn(2, 4, device="lggpu")
        w = torch.randint(0, 256, (4, 4), dtype=torch.uint8, device="lggpu")
        s = torch.rand(4, 8, device="lggpu")  # k = 8, group_size = 1
        torch.ops.lggpu.weight_int4pack_dx(dy, w, s, 1)

    raises("weight_int4pack_dx rejects odd group_size", f_dx_odd_group)

    # k is 2 * packed width, and group_size must be even, so an odd k can never
    # reach the int4 packer; the op must say so instead of interpreting garbage.
    def f_mm_odd_k():
        x = torch.randn(4, 15, device="lggpu")
        w = torch.randint(0, 256, (4, 8), dtype=torch.uint8, device="lggpu")
        s = torch.rand(4, 15, device="lggpu")
        torch.ops.lggpu.weight_int4pack_mm(x, w, s, 1)

    raises("weight_int4pack_mm rejects odd k (k=15)", f_mm_odd_k)


def nan_contracts():
    # fp16 inf/NaN must propagate: the converter's bias arithmetic turned them
    # into finite values, which then got folded into the attention scores.
    def f_inf_kv():
        d = 8
        q = torch.zeros(1, 1, 1, d, device="lggpu")
        q[..., 0] = 1.0
        k = torch.zeros(1, 1, 1, d, dtype=torch.float16, device="lggpu")
        k[..., 0] = float("inf")
        v = torch.zeros_like(k)
        v[..., 0] = 1.0
        out = torch.ops.lggpu.gqa_attention(q, k, v, 1.0)
        return bool(torch.isnan(out).all())

    check("gqa_attention fp16 inf KV -> NaN", f_inf_kv)

    def f_nan_kv():
        d = 8
        q = torch.zeros(1, 1, 1, d, device="lggpu")
        q[..., 0] = 1.0
        k = torch.zeros(1, 1, 1, d, dtype=torch.float16, device="lggpu")
        k[..., 0] = float("nan")
        v = torch.zeros_like(k)
        v[..., 0] = 1.0
        out = torch.ops.lggpu.gqa_attention(q, k, v, 1.0)
        return bool(torch.isnan(out).all())

    check("gqa_attention fp16 NaN KV -> NaN", f_nan_kv)

    def f_nan_activations():
        import torch.nn.functional as F
        base = torch.tensor([float("nan"), float("-inf"), float("inf"), 0.0], device="lggpu")
        for fn in (torch.relu, F.silu, F.gelu, torch.sigmoid, torch.tanh, F.mish, F.softplus, F.selu):
            y = fn(base).cpu()
            if not bool(torch.isnan(y[0])):
                return False
        return True

    check("activations NaN preservation", f_nan_activations)


def main() -> None:
    elementwise()
    gemms()
    int_ops()
    gathers()
    concats()
    attention_shapes()
    fused_ops()
    reject_contracts()
    nan_contracts()
    print("carrier=LG200  submit=KCD dispatch / cpu_fallback / host memcpy per case  "
          "kernel=per-shape (see G7-perf.md)")
    print(f"{'case':>52} {'tol':>7} {'rel':>10}  result")
    bad = 0
    for name, fn, tol, _note in CASES:
        try:
            dev, cpu = fn()
        except Exception as e:                       # noqa: BLE001
            print(f"{name:>52} {tol:7.0e} {'-':>10}  EXCEPTION {type(e).__name__}: {e}")
            bad += 1
            continue
        if dev.shape != cpu.shape:
            print(f"{name:>52} {tol:7.0e} {'-':>10}  SHAPE {tuple(dev.shape)} vs "
                  f"{tuple(cpu.shape)}")
            bad += 1
            continue
        rel = rel_of(dev, cpu)
        ok = rel <= tol
        bad += 0 if ok else 1
        print(f"{name:>52} {tol:7.0e} {rel:10.2e}  {'PASS' if ok else 'FAIL'}")
    for name, fn in RAISE_CASES:
        try:
            fn()
        except RuntimeError as e:
            first = str(e).splitlines()[0][:60]
            print(f"{name:>52} {'-':>7} {'-':>10}  PASS (rejected: {first})")
        except Exception as e:                       # noqa: BLE001
            print(f"{name:>52} {'-':>7} {'-':>10}  FAIL wrong exception {type(e).__name__}")
            bad += 1
        else:
            print(f"{name:>52} {'-':>7} {'-':>10}  FAIL accepted")
            bad += 1
    for name, fn in CHECKS:
        try:
            ok = bool(fn())
        except Exception as e:                       # noqa: BLE001
            print(f"{name:>52} {'-':>7} {'-':>10}  FAIL exception {type(e).__name__}")
            bad += 1
            continue
        bad += 0 if ok else 1
        print(f"{name:>52} {'-':>7} {'-':>10}  {'PASS' if ok else 'FAIL'}")
    total = len(CASES) + len(RAISE_CASES) + len(CHECKS)
    print(f"\n{total - bad}/{total} pass")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
