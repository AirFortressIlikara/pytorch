"""Embedding lookup: the registered path vs the cpu_fallback it replaced.

nn.Embedding calls index_select(weight, 0, ids).  Before this op was registered
the call took cpu_fallback, which copies EVERY tensor argument to the host -- so
a decode loop copied the whole table once per token to fetch one row.  Measured
then (LG200 / cpu_fallback / no kernel), against a 24.6 / 98.3 ms pure-copy
ceiling: 72.4 ms for a 233 MB int8 table and 277.1 ms for a 933 MB fp32 one.

The registered path is a host-side memcpy into the output BO's CPU mapping, which
on this UMA machine IS the device memory (see G7-perf.md 21).  This probe keeps
the old arm measurable by handing it an int32 index, which the registered kernel
refuses -- so both arms run in one process, same table, same row.

    carrier  = LG200
    submit   = host memcpy into the output BO mapping (registered) /
               cpu_fallback (int32 index, forced)
    kernel   = none

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 embed_bench.py
"""

import time

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)

VOCAB, HIDDEN = 151936, 1536   # Qwen2.5-1.5B


def once(fn, iters=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return (time.perf_counter() - t0) / iters * 1e3


def main() -> None:
    print("carrier=LG200  submit=host memcpy into the output BO / cpu_fallback  kernel=none")
    print(f"{'dtype':>8} {'table MB':>9} {'device ms':>10} {'fallback ms':>12} "
          f"{'gain':>7} {'ceiling ms':>11}  exact")
    for isint in (True, False):
        tab = (torch.randint(-128, 127, (VOCAB, HIDDEN), dtype=torch.int8) if isint
               else torch.randn(VOCAB, HIDDEN))
        tabd = tab.to("lggpu")
        row = 1234
        idx_long = torch.tensor([row]).to("lggpu")
        idx_int = torch.tensor([row], dtype=torch.int32).to("lggpu")
        ref = torch.index_select(tab, 0, torch.tensor([row]))
        got = torch.index_select(tabd, 0, idx_long).cpu()
        dev = once(lambda: torch.index_select(tabd, 0, idx_long))
        fb = once(lambda: torch.index_select(tabd, 0, idx_int), iters=2)
        mb = VOCAB * HIDDEN * tab.element_size() / 1e6
        print(f"{str(tab.dtype):>8} {mb:9.1f} {dev:10.3f} {fb:12.1f} {fb / dev:7.0f} "
              f"{mb / 9.5:11.1f}  {bool(torch.equal(got, ref))}")
        del tab, tabd


if __name__ == "__main__":
    main()
