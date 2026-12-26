"""torch.lggpu Stream / Event / device-primitive API smoke test.

Why: the LGGPU device guard used to answer only getStream/exchangeStream and
synchronizeStream, so `torch.accelerator.synchronize()`, `torch.Stream.query()`
and every `torch.Event` operation raised "backend doesn't support ...".  This
checks the host-side markers the guard impl now implements, and that the Python
wrappers reject what the single-stream backend cannot honour instead of
silently ignoring it.

    carrier = LG200
    submit  = KCD dispatch (only the `x + x` case reaches the device)
    kernel  = embedded .lgb via the LGGPU native add handler

Run on the board with the isolated package on PYTHONPATH:

    python3 stream_event_smoke.py
"""

import torch
import torch.lggpu as lggpu


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    raise AssertionError(f"expected {exc.__name__} from {fn}")


def main() -> None:
    assert torch.lggpu.is_available()

    # The guard impl must answer these now; both used to raise.
    assert torch.accelerator.current_accelerator().type == "lggpu"
    torch.accelerator.synchronize()
    assert torch.accelerator.device_count() == 1

    stream = torch.lggpu.current_stream()
    assert isinstance(stream, torch.lggpu.Stream)
    assert isinstance(stream, torch.Stream)
    assert stream.device == torch.device("lggpu", 0)
    # One stream exists, so every handle is the same stream.
    assert stream == torch.lggpu.Stream()
    assert stream == torch.Stream(device="lggpu")
    assert torch.accelerator.current_stream(0) == stream
    torch.lggpu.set_stream(stream)

    with torch.lggpu.Stream() as scoped:
        assert scoped == torch.lggpu.current_stream()

    x = torch.arange(8, dtype=torch.float32, device="lggpu")
    assert stream.query()
    stream.synchronize()
    assert float(x.sum()) == 28.0

    # Timed events drain before stamping, so elapsed_time is a real gap.
    start = torch.lggpu.Event(enable_timing=True)
    end = torch.lggpu.Event(enable_timing=True)
    start.record()
    y = (x + x).sum()
    end.record()
    end.synchronize()
    assert float(y) == 56.0
    assert start.elapsed_time(end) >= 0.0

    # An unrecorded event is already complete; a recorded one drains.
    plain = torch.lggpu.Event()
    assert plain.query()
    plain.record()
    assert plain.query()
    plain.synchronize()
    stream.wait_event(plain)
    stream.wait_stream(torch.lggpu.Stream())
    assert stream.record_event().query()

    # What the single-stream backend cannot honour must raise, not be ignored.
    _raises(lambda: torch.lggpu.Stream(priority=1), AssertionError)
    _raises(lambda: torch.lggpu.Event(interprocess=True), AssertionError)
    _raises(lambda: torch.lggpu.Stream(device="cpu"), AssertionError)
    _raises(lambda: torch.lggpu.Stream(device=1), AssertionError)
    _raises(lambda: torch.lggpu.set_stream("not a stream"), AssertionError)
    # TORCH_CHECK_VALUE in c10/core/impl/InlineEvent.h raises ValueError here.
    _raises(lambda: torch.lggpu.Event().elapsed_time(torch.lggpu.Event()), ValueError)

    print("stream_event_smoke OK")


if __name__ == "__main__":
    main()
