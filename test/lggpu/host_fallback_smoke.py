"""Host-fallback allocator smoke test with LGGPU_TORCH_BO=0.

The regular memory_api_smoke.py requires torch.lggpu.is_available(), which is
false when the KCD BO pool is deliberately disabled.  This test checks the
fallback path instead: tensors can still be allocated with device="lggpu" while
their storage comes from lggpu_rt_host_alloc(), and the memory counters move
symmetrically on allocate/free.

    carrier = LG200
    submit  = none -- host allocation, no device dispatch
    kernel  = n/a (host fallback accounting only)

Run on the board:

    LGGPU_TORCH_BO=0 python3 host_fallback_smoke.py
"""

import os
import torch


def main() -> None:
    if os.environ.get("LGGPU_TORCH_BO") != "0":
        raise AssertionError("run this with LGGPU_TORCH_BO=0 to force host fallback")

    torch.accelerator.reset_accumulated_memory_stats()
    torch.accelerator.reset_peak_memory_stats()

    before = torch.accelerator.memory_allocated()
    x = torch.empty(1 << 20, dtype=torch.float32, device="lggpu")
    during = torch.accelerator.memory_allocated()
    if x.device.type != "lggpu":
        raise AssertionError(f"unexpected device {x.device}")
    if during < before + (1 << 22):
        raise AssertionError(f"fallback allocation was not accounted: {before} -> {during}")

    stats = torch.accelerator.memory_stats()
    if "allocated_bytes.all.current" not in stats:
        raise AssertionError("missing allocated_bytes.all.current")
    if stats["allocated_bytes.all.current"] < during - before:
        raise AssertionError("stats do not match memory_allocated")

    del x
    after = torch.accelerator.memory_allocated()
    if after > before:
        raise AssertionError(f"fallback allocation leaked: {before} -> {after}")

    print("host_fallback_smoke OK")


if __name__ == "__main__":
    main()
