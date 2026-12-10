"""What the remaining unregistered ops cost a real decode step.

The index_select finding (G7-perf.md 21) generalised into a rule: an op with no
kernel takes cpu_fallback, and cpu_fallback copies EVERY tensor argument to the
host, so the cost of a missing op scales with its INPUT size, not with what it
computes.  This probe prices the three ops a transformer decode loop hits that
are still unregistered, at the shapes Qwen2.5-1.5B actually uses:

  torch.cat       KV cache append: cat([past, new], dim=2) per layer per token.
                  past is [1, 12, t, 128] fp32, i.e. it grows with the context.
  .contiguous()   after a permute; clone() is what contiguous() calls.
  F.softmax       attention scores [1, 12, 1, t].

    carrier  = LG200
    submit   = cpu_fallback (these ops have no kernel)
    kernel   = none

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 leftover_bench.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

HEADS, HEAD_DIM, LAYERS = 12, 128, 28


def once(fn, iters=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    print("carrier=LG200  submit=cpu_fallback  kernel=none")
    print(f"{'case':>44} {'in MB':>8} {'ms':>9} {'x%s/token' % LAYERS:>10} {'note':>22}")
    for t in (128, 512, 2048):
        past = torch.randn(1, HEADS, t, HEAD_DIM).to("lggpu")
        new = torch.randn(1, HEADS, 1, HEAD_DIM).to("lggpu")
        ref = torch.cat([past.cpu(), new.cpu()], dim=2)
        got = torch.cat([past, new], dim=2).cpu()
        ms = once(lambda: torch.cat([past, new], dim=2))
        mb = past.numel() * 4 / 1e6 + new.numel() * 4 / 1e6
        # A decode step appends to the K AND V caches of every layer.
        print(f"{'cat KV cache t=%d (2 caches)' % t:>44} {mb:8.2f} {ms:9.3f} "
              f"{ms * 2 * LAYERS / 1000:9.3f}s  {'exact' if torch.equal(got, ref) else 'MISMATCH'}")
        del past

    x = torch.randn(1, HEADS, 2048, HEAD_DIM).to("lggpu")
    xt = x.permute(0, 1, 3, 2)                      # non-contiguous view
    ref = xt.cpu().contiguous()
    got = xt.contiguous().cpu()
    ms = once(lambda: xt.contiguous())
    print(f"{'contiguous() of [1,12,128,2048] view':>44} {x.numel() * 4 / 1e6:8.2f} {ms:9.3f} "
          f"{ms * 2 * LAYERS / 1000:9.3f}s  {'exact' if torch.equal(got, ref) else 'MISMATCH'}")

    for t in (2048,):
        s = torch.randn(1, HEADS, 1, t).to("lggpu")
        ref = torch.softmax(s.cpu(), dim=-1)
        got = torch.softmax(s, dim=-1).cpu()
        ms = once(lambda: torch.softmax(s, dim=-1))
        rel = float((got - ref).abs().max() / float(ref.abs().max()))
        print(f"{'softmax [1,12,1,%d]' % t:>44} {s.numel() * 4 / 1e6:8.2f} {ms:9.3f} "
              f"{ms * 2 * LAYERS / 1000:9.3f}s  rel={rel:.1e} (needs a reduction)")

    # copy_ is REGISTERED, but _copy_from aliases both BO mappings as CPU tensors
    # and calls at::native::copy_, so a device-to-device copy runs at host memcpy
    # speed (writes into a BO mapping are the slow side).
    print()
    for mb in (1, 4, 12):
        n = int(mb * 1e6 / 4)
        src = torch.randn(n, device="lggpu")
        dst = torch.empty(n, device="lggpu")
        ref = src.cpu()
        dst.copy_(src)
        ok = torch.equal(dst.cpu(), ref)
        ms = once(lambda: dst.copy_(src))
        print(f"{'copy_ device->device %d MB' % mb:>44} {mb:8.2f} {ms:9.3f} "
              f"{mb / ms:9.2f} GB/s  {'exact' if ok else 'MISMATCH'}")


if __name__ == "__main__":
    main()
