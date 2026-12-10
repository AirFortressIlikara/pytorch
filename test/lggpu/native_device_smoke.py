"""Native LGGPU device smoke test (the device is a real DeviceType, not a renamed placeholder).

Run on the LG200 board with the isolated package on PYTHONPATH:

    python3 native_device_smoke.py
"""

import torch
import torch.nn.functional as F
import torch.lggpu as lggpu


def main() -> None:
    assert torch.lggpu.is_available()
    assert torch.accelerator.is_available()
    assert torch._C._dispatch_key_for_device("lggpu") == "LGGPU"
    assert torch.device("lggpu").type == "lggpu"

    x = torch.empty(16, device="lggpu")
    x.fill_(2.0)
    assert x.device.type == "lggpu"
    assert float((x + x).sum()) == 64.0

    # The resize hook is the ATen-side path the generic placeholder backend used to own.
    x.resize_(8)
    x.fill_(1.0)
    assert x.numel() == 8
    assert float(x.sum()) == 8.0

    # Standard device conversion must dispatch to the same LGGPU factories.
    y = torch.arange(8, dtype=torch.float32).to("lggpu")
    assert y.device.type == "lggpu"
    assert float(y.sum()) == 28.0

    z = torch.empty_strided((4, 4), (1, 4), device="lggpu")
    z.fill_(3.0)
    assert float(z.sum()) == 48.0

    # View kernels migrated from the extension to native_functions.yaml.
    a = torch.arange(12, dtype=torch.float32, device="lggpu").reshape(3, 4)
    b = a.as_strided((3, 2), (4, 1))
    assert float(b.sum()) == 27.0
    c = torch.ops.aten._reshape_alias(a, (3, 2), (4, 1))
    assert float(c.sum()) == 27.0
    assert float(a.view(2, 6).sum()) == 66.0

    dst = torch.empty(1, device="lggpu")
    torch.ops.aten._copy_from_and_resize(a, dst)
    assert dst.shape == a.shape
    assert float(dst.sum()) == 66.0
    dst2 = torch.empty_like(a)
    torch.ops.aten._copy_from(a, dst2)
    assert float(dst2.sum()) == 66.0
    assert torch.ops.aten._has_compatible_shallow_copy_type(a, a)
    assert float(a[0, 0]) == 0.0

    lr = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0], device="lggpu")
    lr_ref = torch.tensor([-0.2, -0.1, 0.0, 1.0, 2.0])
    assert torch.allclose(torch.nn.functional.leaky_relu(lr, 0.1).cpu(), lr_ref)
    lr_inplace = lr.clone()
    torch.nn.functional.leaky_relu_(lr_inplace, 0.1)
    assert torch.allclose(lr_inplace.cpu(), lr_ref)
    lr_out = torch.empty_like(lr)
    torch.ops.aten.leaky_relu.out(lr, 0.1, out=lr_out)
    assert torch.allclose(lr_out.cpu(), lr_ref)

    act = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], device="lggpu")
    for fn in (F.silu, torch.sigmoid, torch.tanh):
        assert torch.allclose(fn(act).cpu(), fn(act.cpu()))
    assert torch.allclose(
        F.hardtanh(act, -0.25, 0.75).cpu(),
        F.hardtanh(act.cpu(), -0.25, 0.75),
    )
    silu_inplace = act.clone()
    F.silu(silu_inplace, inplace=True)
    assert torch.allclose(silu_inplace.cpu(), F.silu(act.cpu()))
    hardtanh_out = torch.empty_like(act)
    torch.ops.aten.hardtanh.out(act, -0.25, 0.75, out=hardtanh_out)
    assert torch.allclose(
        hardtanh_out.cpu(), F.hardtanh(act.cpu(), -0.25, 0.75)
    )
    for fn in (F.hardswish, F.hardsigmoid, F.elu, F.mish, F.softplus):
        assert torch.allclose(fn(act).cpu(), fn(act.cpu()))
    elu_out = torch.empty_like(act)
    torch.ops.aten.elu.out(act, 1.0, 1.0, 1.0, out=elu_out)
    assert torch.allclose(elu_out.cpu(), F.elu(act.cpu()))
    assert torch.allclose(F.selu(act).cpu(), F.selu(act.cpu()))
    for approximate in ("none", "tanh"):
        assert torch.allclose(
            F.gelu(act, approximate=approximate).cpu(),
            F.gelu(act.cpu(), approximate=approximate),
        )
    gelu_inplace = act.clone()
    torch.ops.aten.gelu_(gelu_inplace, approximate="tanh")
    assert torch.allclose(
        gelu_inplace.cpu(), F.gelu(act.cpu(), approximate="tanh")
    )
    gelu_out = torch.empty_like(act)
    torch.ops.aten.gelu.out(act, approximate="none", out=gelu_out)
    assert torch.allclose(gelu_out.cpu(), F.gelu(act.cpu()))
    assert torch.allclose(F.relu(act).cpu(), F.relu(act.cpu()))
    relu_inplace = act.clone()
    torch.ops.aten.relu_(relu_inplace)
    assert torch.allclose(relu_inplace.cpu(), F.relu(act.cpu()))
    relu_out = torch.empty_like(act)
    torch.ops.aten.relu.out(act, out=relu_out)
    assert torch.allclose(relu_out.cpu(), F.relu(act.cpu()))
    assert torch.allclose((act + act).cpu(), act.cpu() + act.cpu())
    assert torch.allclose(
        torch.add(act, act, alpha=2.0).cpu(),
        torch.add(act.cpu(), act.cpu(), alpha=2.0),
    )
    assert torch.allclose((act * act).cpu(), act.cpu() * act.cpu())
    assert torch.allclose((act - act).cpu(), act.cpu() - act.cpu())
    up_in = torch.arange(24, dtype=torch.float32, device="lggpu").reshape(2, 3, 2, 2)
    up = F.interpolate(up_in, size=(4, 4), mode="nearest")
    assert torch.allclose(
        up.cpu(), F.interpolate(up_in.cpu(), size=(4, 4), mode="nearest")
    )
    up_out = torch.empty_like(up)
    torch.ops.aten.upsample_nearest2d.out(up_in, (4, 4), out=up_out)
    assert torch.allclose(
        up_out.cpu(), F.interpolate(up_in.cpu(), size=(4, 4), mode="nearest")
    )
    ln_in = torch.randn(2, 3, 4, device="lggpu")
    ln_w = torch.randn(4, device="lggpu")
    ln_b = torch.randn(4, device="lggpu")
    ln_got = torch.native_layer_norm(ln_in, [4], ln_w, ln_b, 1e-5)
    ln_ref = torch.native_layer_norm(ln_in.cpu(), [4], ln_w.cpu(), ln_b.cpu(), 1e-5)
    for got, ref in zip(ln_got, ln_ref):
        if not torch.allclose(got.cpu(), ref):
            raise AssertionError("native_layer_norm mismatch")
    gn_in = torch.randn(2, 6, 4, device="lggpu")
    gn_w = torch.randn(6, device="lggpu")
    gn_b = torch.randn(6, device="lggpu")
    gn_got = torch.native_group_norm(gn_in, gn_w, gn_b, 2, 6, 4, 3, 1e-5)
    gn_ref = torch.native_group_norm(
        gn_in.cpu(), gn_w.cpu(), gn_b.cpu(), 2, 6, 4, 3, 1e-5
    )
    for got, ref in zip(gn_got, gn_ref):
        if not torch.allclose(got.cpu(), ref):
            raise AssertionError("native_group_norm mismatch")
    mm_a = torch.randn(2, 3, device="lggpu")
    mm_b = torch.randn(3, 4, device="lggpu")
    assert torch.allclose(torch.mm(mm_a, mm_b).cpu(), torch.mm(mm_a.cpu(), mm_b.cpu()))
    mm_bias = torch.randn(4, device="lggpu")
    assert torch.allclose(
        torch.addmm(mm_bias, mm_a, mm_b).cpu(),
        torch.addmm(mm_bias.cpu(), mm_a.cpu(), mm_b.cpu()),
    )
    imm_a = torch.ones(2, 3, dtype=torch.int8, device="lggpu")
    imm_b = torch.ones(3, 4, dtype=torch.int8, device="lggpu")
    assert torch.equal(
        torch._int_mm(imm_a, imm_b).cpu(),
        torch._int_mm(imm_a.cpu(), imm_b.cpu()),
    )
    idx = torch.tensor([0, 2], dtype=torch.int64, device="lggpu")
    idx_base = torch.randn(3, 3, device="lggpu")
    assert torch.allclose(
        torch.index_select(idx_base, 0, idx).cpu(),
        torch.index_select(idx_base.cpu(), 0, idx.cpu()),
    )
    idx_src = torch.randn(2, 3, device="lggpu")
    idx_copy_self = torch.zeros(3, 3, device="lggpu")
    torch.ops.aten.index_copy_(idx_copy_self, 0, idx, idx_src)
    idx_copy_ref = torch.zeros(3, 3)
    torch.ops.aten.index_copy_(idx_copy_ref, 0, idx.cpu(), idx_src.cpu())
    if not torch.allclose(idx_copy_self.cpu(), idx_copy_ref):
        raise AssertionError("index_copy_ mismatch")
    idx_add_self = torch.zeros(3, 3, device="lggpu")
    torch.ops.aten.index_add_(idx_add_self, 0, idx, idx_src, alpha=2.0)
    idx_add_ref = torch.zeros(3, 3)
    torch.ops.aten.index_add_(idx_add_ref, 0, idx.cpu(), idx_src.cpu(), alpha=2.0)
    if not torch.allclose(idx_add_self.cpu(), idx_add_ref):
        raise AssertionError("index_add_ mismatch")
    idx_add_out = torch.zeros(3, 3, device="lggpu")
    torch.ops.aten.index_add.out(
        idx_add_self, 0, idx, idx_src, alpha=2.0, out=idx_add_out
    )
    idx_add_out_ref = torch.index_add(
        idx_add_ref, 0, idx.cpu(), idx_src.cpu(), alpha=2.0
    )
    if not torch.allclose(idx_add_out.cpu(), idx_add_out_ref):
        raise AssertionError("index_add.out mismatch")
    assert torch.allclose(torch.cat([act, act]).cpu(), torch.cat([act.cpu(), act.cpu()]))
    conv_in = torch.randn(1, 2, 4, 4, device="lggpu")
    conv_w = torch.randn(3, 2, 3, 3, device="lggpu")
    conv_b = torch.randn(3, device="lggpu")
    if not torch.allclose(
        F.conv2d(conv_in, conv_w, conv_b, padding=1).cpu(),
        F.conv2d(conv_in.cpu(), conv_w.cpu(), conv_b.cpu(), padding=1),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise AssertionError("conv2d mismatch")
    sdpa_q = torch.randn(1, 1, 4, 8, device="lggpu")
    sdpa_k = torch.randn(1, 1, 4, 8, device="lggpu")
    sdpa_v = torch.randn(1, 1, 4, 8, device="lggpu")
    if not torch.allclose(
        F.scaled_dot_product_attention(sdpa_q, sdpa_k, sdpa_v).cpu(),
        F.scaled_dot_product_attention(sdpa_q.cpu(), sdpa_k.cpu(), sdpa_v.cpu()),
        atol=1e-5,
        rtol=1e-5,
    ):
        raise AssertionError("scaled_dot_product_attention mismatch")

    print("native LGGPU device smoke: PASS")


if __name__ == "__main__":
    main()
