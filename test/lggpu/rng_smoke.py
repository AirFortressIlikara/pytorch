"""torch.accelerator RNG API smoke test for the LGGPU device.

Why: LggpuHooksInterface implemented neither getDefaultGenerator nor
getNewGenerator, so torch.accelerator.random.initial_seed() and get_rng_state()
raised "You should register LGGPUHooksInterface ... and implement
getDefaultGenerator".  torch.lggpu.manual_seed() on top of that only stored the
number in a module global and seeded nothing at all.

LG200 has no device RNG: every op that needs randomness runs the CPU kernel on
the UMA mapping, so the LGGPU generator IS the CPU generator.  Seeding it
therefore also seeds CPU randomness, which this test asserts rather than hides.

    carrier = LG200
    submit  = none -- this exercises the generator and CPU-side randn only
    kernel  = n/a (no dispatch)

Run on the board with the isolated package on PYTHONPATH:

    python3 rng_smoke.py
"""

import torch
import torch.lggpu as lggpu


def main() -> None:
    assert torch.lggpu.is_available()

    torch.lggpu.manual_seed(1234)
    assert torch.accelerator.random.initial_seed() == 1234

    torch.lggpu.manual_seed_all(4321)
    assert torch.accelerator.random.initial_seed() == 4321
    # The accelerator generator is the CPU one, so the CPU seed moves with it.
    assert torch.initial_seed() == 4321

    state = torch.accelerator.random.get_rng_state()
    assert state.dtype == torch.uint8
    assert state.numel() > 0
    assert len(torch.accelerator.random.get_rng_state_all()) == torch.lggpu.device_count()

    # The seed must actually change what a random op produces.
    torch.lggpu.manual_seed(7)
    first = torch.randn(8)
    torch.lggpu.manual_seed(7)
    second = torch.randn(8)
    assert torch.equal(first, second)

    torch.lggpu.manual_seed(8)
    third = torch.randn(8)
    assert not torch.equal(first, third)

    print("rng_smoke OK")


if __name__ == "__main__":
    main()
