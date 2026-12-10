"""How much device memory can this backend actually hand out?

Everything above ~2.9 GB in the last few rounds (G7-perf.md 38-41) has been described by
a word I never measured: "the pool runs out".  The pack cache could not take the 233 MB
lm_head even though it was under its own 1536 MiB cap, and the model-side fixes that DID
work (moving a 890 MiB table off the device, storing it as int8) all look like "free some
device memory".  So the number that decides all of it deserves to be measured directly.

Method: allocate device tensors in fixed steps until an allocation raises, tracking the
total.  Each step is touched so the pages really exist (UMA: a BO's CPU mapping IS the
device memory, so a memset is the honest "commit").  No kernel is dispatched -- this is
about the allocator and the driver, not about compute.

    carrier  = LG200
    submit   = none (allocation only)
    kernel   = none

Run on the board:
    LD_LIBRARY_PATH=~/pkg/torch/lib PYTHONPATH=~/pkg python3 alloc_ceiling.py [step_mb]
"""

import sys

import torch
import torch.lggpu as torch_lggpu  # noqa: F401  (registers the lggpu backend)


def mem_available_mb() -> float:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def main() -> None:
    # "single <mb>" tries ONE allocation of that many MB, which is the mode that found
    # the real limit: the 233 MB lm_head pack fails with rc=-12 (ENOMEM) while 128 MB
    # chunks happily reach 3584 MB, so the wall is per-BO, not total (G7-perf.md 42).
    # "seq <chunk_mb> <count> <then_mb>": hold <count> chunks, then request <then_mb> in
    # one piece -- the state a real model is in when its large weight fails to pack.
    if len(sys.argv) > 4 and sys.argv[1] == "seq":
        chunk, count, then_mb = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
        print(f"carrier=LG200  submit=none (allocation only)  kernel=none  "
              f"hold {count}x{chunk} MB then request {then_mb} MB")
        held = []
        for _ in range(count):
            t = torch.empty(chunk << 20, dtype=torch.int8, device="lggpu")
            t.fill_(1)
            held.append(t)
        print(f"  holding {count * chunk} MB, MemAvailable {mem_available_mb():.0f} MB")
        try:
            big = torch.empty(then_mb << 20, dtype=torch.int8, device="lggpu")
            big.fill_(1)
            print(f"  then {then_mb} MB: OK   (total {count * chunk + then_mb} MB)")
        except Exception as exc:                 # noqa: BLE001
            print(f"  then {then_mb} MB: FAILED {type(exc).__name__}: "
                  f"{str(exc).splitlines()[0][:100]}")
        return
    if len(sys.argv) > 2 and sys.argv[1] == "single":
        mb = int(sys.argv[2])
        print(f"carrier=LG200  submit=none (allocation only)  kernel=none  single={mb} MB")
        try:
            t = torch.empty(mb << 20, dtype=torch.int8, device="lggpu")
            t.fill_(1)
            print(f"  single {mb} MB: OK")
        except Exception as exc:                 # noqa: BLE001
            print(f"  single {mb} MB: FAILED {type(exc).__name__}: "
                  f"{str(exc).splitlines()[0][:120]}")
        return
    step_mb = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    # BOUNDED on purpose: this is UMA, so "device memory" is host RAM and the kernel's
    # OOM killer arrives BEFORE the allocator has a chance to fail -- the first version of
    # this probe simply died with no output.  So stop at a byte budget or when free RAM
    # gets thin, and report which of the two stopped us.
    max_mb = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    floor_mb = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    print(f"carrier=LG200  submit=none (allocation only)  kernel=none  "
          f"step={step_mb} MB  max={max_mb} MB  floor={floor_mb} MB")
    print(f"MemAvailable before: {mem_available_mb():.0f} MB")
    held = []
    total = 0
    stop = "reached max"
    try:
        while total < max_mb:
            if mem_available_mb() < floor_mb:
                stop = "hit the free-RAM floor"
                break
            t = torch.empty(step_mb << 20, dtype=torch.int8, device="lggpu")
            t.fill_(1)          # commit: on UMA the mapping is the memory
            held.append(t)
            total += step_mb
            if total % (step_mb * 8) == 0:
                print(f"  {total:5d} MB allocated   MemAvailable {mem_available_mb():.0f} MB")
    except Exception as exc:                     # noqa: BLE001 - any failure is the answer
        stop = f"allocation failed: {type(exc).__name__}: {str(exc).splitlines()[0][:120]}"
    finally:
        del held
    print(f"\nstopped after {total} MB ({stop})")
    print(f"final: MemAvailable {mem_available_mb():.0f} MB")


if __name__ == "__main__":
    main()
