"""LoongArch CPU SIMD/BLAS/quantized kernel regression tests."""

import torch


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).abs().max()) / (float(b.abs().max()) + 1e-12)


def test_math_vec() -> None:
    x = torch.linspace(-4.0, 4.0, 1025, dtype=torch.float32)
    xd = x.double()
    for fn_f, fn_d, tol in (
        (torch.exp, torch.exp, 1e-6),
        (torch.exp2, torch.exp2, 1e-6),
        (torch.expm1, torch.expm1, 1e-6),
        (torch.sin, torch.sin, 1e-6),
        (torch.cos, torch.cos, 1e-6),
        (lambda t: torch.pow(t.abs() + 0.1, 1.7), lambda t: torch.pow(t.abs() + 0.1, 1.7), 1e-5),
    ):
        assert _rel(fn_f(x), fn_d(xd).float()) <= tol

    xp = torch.linspace(0.05, 8.0, 1025, dtype=torch.float32)
    xpd = xp.double()
    for fn in (torch.log, torch.log2, torch.log10, torch.log1p):
        assert _rel(fn(xp), fn(xpd).float()) <= 1e-6


def test_blas_and_bmm() -> None:
    torch.manual_seed(0)
    for dtype, tol in ((torch.float32, 1e-5), (torch.float16, 1e-2), (torch.bfloat16, 2e-2)):
        a = torch.randn(37, 65, dtype=dtype)
        b = torch.randn(65, 41, dtype=dtype)
        ref = torch.mm(a.float(), b.float())
        assert _rel(torch.mm(a, b).float(), ref) <= tol

    ba = torch.randn(3, 17, 33, dtype=torch.float16)
    bb = torch.randn(3, 33, 29, dtype=torch.float16)
    assert _rel(torch.bmm(ba, bb).float(), torch.bmm(ba.float(), bb.float())) <= 1e-2


def test_int_mm_and_conv() -> None:
    torch.manual_seed(1)
    a = torch.randint(-64, 64, (19, 64), dtype=torch.int8)
    b = torch.randint(-64, 64, (64, 33), dtype=torch.int8)
    got = torch._int_mm(a, b)
    ref = a.int() @ b.int()
    assert torch.equal(got, ref)

    x = torch.randn(2, 16, 12, 12)
    w = torch.randn(24, 16, 3, 3)
    y = torch.nn.functional.conv2d(x, w, padding=1)
    assert y.shape == (2, 24, 12, 12)


def test_quant_pack_mm() -> None:
    torch.manual_seed(2)
    for m in (1, 7, 16):
        x = torch.randn(m, 128)
        w = torch.randint(-127, 127, (96, 128), dtype=torch.int8)
        s = torch.rand(96) * 0.02 + 0.005
        got = torch._weight_int8pack_mm(x, w, s)
        ref = x @ (w.float() * s[:, None]).t()
        assert _rel(got, ref) <= 1e-5


def test_upsample() -> None:
    x = torch.randn(2, 8, 11, 13)
    y = torch.nn.functional.interpolate(x, scale_factor=2, mode="nearest")
    assert y.shape == (2, 8, 22, 26)
    assert torch.equal(y[:, :, 0::2, 0::2], x)


def main() -> None:
    test_math_vec()
    test_blas_and_bmm()
    test_int_mm_and_conv()
    test_quant_pack_mm()
    test_upsample()
    print("test_loongarch_cpu_ops: PASS")


if __name__ == "__main__":
    main()
