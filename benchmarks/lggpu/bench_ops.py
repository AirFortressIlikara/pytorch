"""Device-vs-CPU timings for the G2 device ops (LG200).

Every number is (carrier = LG200 / submit path = KCD launch per op / kernel =
the .lgb image named in the printout), which is the three-part form this
workspace requires before a number may be quoted as a result.

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 bench_ops.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the backend)

M, K, N = 64, 64, 64


def timed(fn, iters, warmup=2):
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    torch.manual_seed(0)
    a = torch.randn(M, K)
    w = torch.randint(-128, 127, (N, K), dtype=torch.int8)
    s = torch.rand(N)
    ai = torch.randint(-128, 127, (M, K), dtype=torch.int8)
    bi = torch.randint(-128, 127, (K, N), dtype=torch.int8)
    ad, wd, sd = a.to("lggpu"), w.to("lggpu"), s.to("lggpu")
    aid, bid = ai.to("lggpu"), bi.to("lggpu")

    # correctness first: a device number without a correctness statement is noise
    ok_int = bool(torch.equal(torch._int_mm(aid, bid).cpu(), torch._int_mm(ai, bi)))
    ok_w8 = bool(torch.allclose(torch._weight_int8pack_mm(ad, wd, sd).cpu(),
                                torch._weight_int8pack_mm(a, w, s), rtol=1e-4, atol=1e-3))
    # add was never checked here until 2026-11-26 (G7-perf.md §3): its old launch
    # geometry did (items/wg)^2 group executions, which happened to be IDEMPOTENT
    # -- every redundant pass overwrote the same outputs -- so a wrong-looking
    # number never appeared.  Any non-idempotent kernel (accumulate, atomics)
    # would have been silently wrong, so the check belongs here.
    na, nb = torch.randn(65536), torch.randn(65536)
    ok_add = bool(torch.equal((na.to("lggpu") + nb.to("lggpu")).cpu(), na + nb))
    print(f"correctness: _int_mm equal={ok_int}  _weight_int8pack_mm allclose={ok_w8}  "
          f"add equal={ok_add}")

    dev_int = timed(lambda: torch._int_mm(aid, bid), 5)
    cpu_int = timed(lambda: torch._int_mm(ai, bi), 200)
    print(f"_int_mm          {M}x{K}x{N} int8->int32   dev={dev_int:9.3f} ms  cpu={cpu_int:8.4f} ms  "
          f"ratio={dev_int / cpu_int:7.1f}x   kernel=mm_i8.lgb")

    dev_w8 = timed(lambda: torch._weight_int8pack_mm(ad, wd, sd), 5)
    cpu_w8 = timed(lambda: torch._weight_int8pack_mm(a, w, s), 200)
    print(f"_weight_int8pack_mm {M}x{K}x{N} fp32*int8    dev={dev_w8:9.3f} ms  cpu={cpu_w8:8.4f} ms  "
          f"ratio={dev_w8 / cpu_w8:7.1f}x   kernel=mm_w8_f32.lgb")

    n = 65536
    ea = torch.ones(n, device="lggpu")
    eb = torch.ones(n, device="lggpu")
    da = torch.ones(n)
    db = torch.ones(n)

    def dev_add() -> None:
        (ea + eb).cpu()

    dev_add_ms = timed(dev_add, 5)
    cpu_add_ms = timed(lambda: da + db, 200)
    print(f"add              {n} fp32             dev={dev_add_ms:9.3f} ms  cpu={cpu_add_ms:8.4f} ms  "
          f"ratio={dev_add_ms / cpu_add_ms:7.1f}x   kernel=add_f32_tk.lgb (ticket)")


if __name__ == "__main__":
    main()
