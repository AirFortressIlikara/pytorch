"""torch.accelerator memory API smoke test for the LGGPU device allocator.

Why: the LGGPU allocator derived from plain c10::Allocator, so
c10::getDeviceAllocator()'s dynamic_cast to c10::DeviceAllocator failed and
every torch.accelerator memory call died on an internal assert
("Allocator for LGGPU is not a DeviceAllocator").  This checks the API answers,
and that the numbers it answers with move the way an allocation makes them move.

    carrier = LG200
    submit  = none -- every allocation here is a KCD BO map, no dispatch
    kernel  = n/a (allocator accounting only)

Run on the board with the isolated package on PYTHONPATH:

    python3 memory_api_smoke.py
"""

import torch
import torch.lggpu as lggpu


def main() -> None:
    assert torch.lggpu.is_available()
    assert torch._C._accelerator_isAllocatorInitialized()

    torch.accelerator.reset_peak_memory_stats()
    torch.accelerator.reset_accumulated_memory_stats()

    before = torch.accelerator.memory_allocated()
    stats = torch.accelerator.memory_stats()
    assert "allocated_bytes.all.current" in stats
    assert "reserved_bytes.all.current" in stats
    assert stats["reserved_bytes.all.current"] >= 0
    assert stats["num_device_alloc"] >= 0

    # An allocation must show up in allocated_bytes and in the peak; freeing it
    # must drop current back without moving the peak.
    x = torch.empty(1 << 20, dtype=torch.float32, device="lggpu")
    during = torch.accelerator.memory_allocated()
    assert during >= before + (1 << 22), (before, during)
    assert torch.accelerator.max_memory_allocated() >= during
    del x
    after = torch.accelerator.memory_allocated()
    assert after <= during
    assert torch.accelerator.max_memory_allocated() >= during

    # reset_peak_memory_stats re-bases the peak on the current value.
    torch.accelerator.reset_peak_memory_stats()
    assert torch.accelerator.max_memory_allocated() == torch.accelerator.memory_allocated()

    # empty_cache() hands the retained free list back to the driver; it must not
    # disturb a live allocation.
    keep = torch.zeros(1024, dtype=torch.float32, device="lggpu")
    torch.accelerator.empty_cache()
    assert keep.device.type == "lggpu"
    assert float(keep.sum()) == 0.0

    free_bytes, total_bytes = torch.lggpu.mem_get_info()
    assert total_bytes > 0
    assert 0 <= free_bytes <= total_bytes

    print(f"memory_api_smoke OK free={free_bytes} total={total_bytes}")


if __name__ == "__main__":
    main()
