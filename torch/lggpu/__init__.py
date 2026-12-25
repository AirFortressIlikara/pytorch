"""Minimal runtime module for the lggpu device (what torch.cuda is for CUDA).

Registered as ``torch.lggpu`` by ``torch._register_device_module`` so that
``torch.tensor(..., device="lggpu")`` and device-agnostic code can find it.
G1 keeps this deliberately small.  The current backend has one default stream;
the Stream/Event API below is a conservative single-stream implementation: record
and wait are real synchronization barriers, not asynchronous KCD events.
"""

import torch

# The bindings are a submodule of torch._C, added by torch/csrc/lggpu/Module.cpp
# only when the build has USE_LGGPU=ON.  torch/__init__.py imports this module
# unconditionally, so an OFF build must still import and report "not compiled"
# instead of failing the whole torch import.
_C = getattr(torch._C, "_lggpu", None)


def _require_C():
    if _C is None:
        raise RuntimeError(
            "PyTorch was compiled without LGGPU support (USE_LGGPU=OFF); "
            "rebuild with -DUSE_LGGPU=ON to use torch.lggpu"
        )
    return _C

# Submodules, imported eagerly so torch.lggpu.compile / .quant / .loader resolve
# without the caller having to import them first.
from . import compile as compile, loader as loader, quant as quant

compile.register_compile_backend()

# The quantisation and loading helpers were re-exported from the package the
# out-of-tree backend shipped, so keep that surface: callers reach for
# torch.lggpu.quantize_int4_ / Int4Linear / from_pretrained_lggpu, not for the
# submodule.  The application-layer pieces (fast_hf, gguf, lora) are NOT
# re-exported -- they live in tools/lggpu/ on purpose.
from .loader import (
    compile_lggpu_model_,
    from_pretrained_lggpu,
    load_quantized_cache_,
    load_safetensors_quantized_,
    place_and_pack_model_,
    save_quantized_cache,
)
from .quant import (
    HostFP16Embedding,
    Int4Linear,
    Int8Linear,
    quantize_embeddings_host_fp16_,
    quantize_int4_,
    quantize_int8_,
)

__all__ = [
    "is_available",
    "device_count",
    "current_device",
    "set_device",
    "synchronize",
    "current_stream",
    "set_stream",
    "Stream",
    "Event",
    "get_device_name",
    "get_device_properties",
    "get_device_capability",
    "is_initialized",
    "get_amp_supported_dtype",
    "manual_seed",
    "manual_seed_all",
    "empty_cache",
    "mem_get_info",
]


def _lggpu_device(device) -> torch.device:
    _require_C()
    if device is None:
        return torch.device("lggpu", 0)
    if isinstance(device, int):
        index = device
    else:
        dev = device if isinstance(device, torch.device) else torch.device(device)
        if dev.type != "lggpu":
            raise AssertionError(f"lggpu: expected an lggpu device, got {device!r}")
        index = 0 if dev.index is None else dev.index
    if index != 0:
        raise AssertionError(f"lggpu: invalid device index {index} (only 0 exists)")
    return torch.device("lggpu", 0)


def is_available() -> bool:
    # The old stub returned True unconditionally, so it also said yes when the
    # KCD VM could not be acquired and the allocator had fallen back to host
    # memory (no GPU kernel runs in that state).
    return _C is not None and _C.is_available()


def device_count() -> int:
    return 0 if _C is None else _C.device_count()


def current_device() -> int:
    return 0


def set_device(device) -> None:
    # torch._C has no _get_device_index; the hasattr guard made every index
    # resolve to 0, so set_device(1) passed silently.  Normalise here instead.
    if isinstance(device, int):
        index = device
    else:
        dev = torch.device(device)
        index = 0 if dev.index is None else dev.index
    if index != 0:
        raise AssertionError(f"lggpu: invalid device index {index} (only 0 exists)")


def synchronize(device=None) -> None:
    # A real wait: with LGGPU_TORCH_ASYNC=1 / LGGPU_KCD_ASYNC=1 the dispatch is
    # left in flight, and the old no-op returned before the result existed.
    _require_C()
    torch.ops.lggpu.synchronize()


def get_device_name(device=None) -> str:
    return "Loongson LG200"


def get_device_properties(device=None) -> dict:
    return _require_C().device_properties()


def get_device_capability(device=None) -> dict:
    return {}


def is_initialized() -> bool:
    return True


def get_amp_supported_dtype():
    # Float32-primary backend today; returning [torch.float16, torch.bfloat16]
    # allows torch.amp.autocast(device_type="lggpu", enabled=False) used by HF
    # RotaryEmbedding and other device-agnostic modules without assertion error.
    return [torch.float16, torch.bfloat16]


def _is_in_bad_fork() -> bool:
    return False


def manual_seed(seed: int) -> None:
    # LG200 has no device RNG: every op that needs randomness runs the CPU kernel
    # on the UMA mapping, so the LGGPU generator IS the CPU generator and seeding
    # it necessarily seeds CPU randomness too.  The old implementation only
    # stored the number in a module global and seeded nothing.
    _require_C()
    torch._C._accelerator_getDefaultGenerator(current_device()).manual_seed(int(seed))


def manual_seed_all(seed: int) -> None:
    _require_C()
    for index in range(device_count()):
        torch._C._accelerator_getDefaultGenerator(index).manual_seed(int(seed))


def empty_cache() -> None:
    return None


def mem_get_info(device=None) -> tuple[int, int]:
    """``(free, total)`` bytes an LGGPU allocation can still reach.

    LG200 is UMA: a device allocation is host memory the driver maps into the
    GPU window, so the ceiling is system RAM rather than a separate device
    heap.  What this backend already holds from the driver is
    ``lggpu.gtt_bytes()`` / ``vram_state()``, and
    ``torch.accelerator.memory_stats()`` reports it as ``reserved_bytes``.
    """
    _lggpu_device(device)
    return torch.accelerator.get_memory_info(0)


class Stream(torch.Stream):
    """The single LG200 stream.

    LG200 has exactly one stream, so every instance is the same stream and
    ``with`` never changes where work runs; ``synchronize()`` still drains the
    KCD queue.  There are no stream priorities, so a non-zero priority is
    rejected instead of being silently dropped.
    """

    def __new__(cls, device=None, priority=0, **kwargs):
        if kwargs:
            # Raw (stream_id, device_index, device_type) reconstruction, which is
            # what current_stream() below hands over.
            return super().__new__(cls, **kwargs)
        if priority != 0:
            raise AssertionError("lggpu: the single LG200 stream has no priorities")
        return super().__new__(cls, device=_lggpu_device(device), priority=0)

    def __repr__(self) -> str:
        return f"<torch.lggpu.Stream device={self.device} stream_id={self.stream_id}>"


def Event(enable_timing=False, blocking=False, interprocess=False) -> torch.Event:
    """A host-side LG200 event marker.

    ``record()`` on an event created with ``enable_timing=True`` drains the
    queue and then stamps the host clock, so ``elapsed_time()`` is the
    host-observed gap between two fully retired points.  Without timing,
    ``record()`` stays cheap and the drain happens in ``query()``, ``wait()``
    and ``synchronize()``.  LG200 cannot share an event between processes.

    This is a factory, not a ``torch.Event`` subclass, and that is deliberate:
    ``THPEvent_elapsed_time`` and ``THPStream_record_event`` compare
    ``Py_TYPE(other)`` against ``THPEventClass`` exactly, so a subclass
    instance would be rejected with "expected other to be a torch.Event
    object".  ``torch.Stream`` has no such check (``THPStream_Check`` uses
    ``PyObject_IsInstance``), which is why ``Stream`` below is a real class.
    """
    if interprocess:
        raise AssertionError("lggpu: LG200 events cannot be shared between processes")
    return torch.Event(
        _lggpu_device(None),
        enable_timing=enable_timing,
        blocking=blocking,
        interprocess=False,
    )


def current_stream(device=None) -> Stream:
    _lggpu_device(device)
    stream_id, device_index, device_type = _require_C().current_stream()
    return Stream(stream_id=stream_id, device_index=device_index, device_type=device_type)


def set_stream(stream) -> None:
    if not isinstance(stream, torch.Stream):
        raise AssertionError(f"lggpu: expected a torch.Stream, got {type(stream).__name__}")
    _lggpu_device(stream.device)
    # One stream exists, so the stream being asked for is already the current
    # one; this validates the request rather than changing any state.


# ---- torch.ops.lggpu wrappers -------------------------------------------------
# The custom ops are registered by ATen/native/lggpu/lggpu_bindings.cpp under
# the lggpu namespace; these keep the call sites free of torch.ops.


def rms_norm(x, weight, eps: float = 1e-6):
    """Fused UMA RMSNorm: weight * (x * rsqrt(mean(x^2) + eps))."""
    _require_C()
    return torch.ops.lggpu.rms_norm(x, weight, float(eps))


def weight_int4pack_mm(x, weight_packed, scales, group_size: int = 128):
    """W4A32 group-wise signed 4-bit weight matmul (hits LG200 v13 GEMV on m=1)."""
    _require_C()
    return torch.ops.lggpu.weight_int4pack_mm(x, weight_packed, scales, int(group_size))


def swiglu(gate, up):
    """Fused UMA SwiGLU: (gate * sigmoid(gate)) * up."""
    _require_C()
    return torch.ops.lggpu.swiglu(gate, up)


def rope(q, cos, sin):
    """Fused UMA rotate_half RoPE: q * cos + rotate_half(q) * sin."""
    _require_C()
    return torch.ops.lggpu.rope(q, cos, sin)


def gqa_attention(q, k, v, scale: float | None = None):
    """Fused 8-core LSX UMA FlashDecoding GQA attention (no repeat_kv).

    `scale=None` keeps the 1/sqrt(head_dim) default; an explicit 0.0 is a real
    scale (it used to be read as "not given").
    """
    _require_C()
    return torch.ops.lggpu.gqa_attention(q, k, v, None if scale is None else float(scale))


def gated_delta_net(
    qkvz,
    ba,
    conv_w,
    dt_bias,
    ssm_a,
    ssm_norm_w,
    conv_state,
    ssm_state,
    n_k_heads: int,
    eps: float = 1e-6,
):
    """Fused 8-core LSX UMA GatedDeltaNet SSM block (updates states in place)."""
    _require_C()
    return torch.ops.lggpu.gated_delta_net(
        qkvz,
        ba,
        conv_w,
        dt_bias,
        ssm_a,
        ssm_norm_w,
        conv_state,
        ssm_state,
        int(n_k_heads),
        float(eps),
    )


def pack_in_place_(weight, scales=None):
    """Convert a quantized weight to the GEMV packed layout IN PLACE -- the caller's data is gone.

    Opt-in by construction: nothing calls this unless you do, so the default path keeps
    user tensors read-only.  After the call the weight's own device buffer holds the packed
    layout, which means the backend no longer keeps a SECOND copy of it in the pack cache --
    the copy that pushed a 1.5B model to ~2.9 GiB and made the fast weights path and long
    contexts mutually exclusive (G7-perf.md 47.4).  Requires int8 2-D contiguous on the
    device and k a multiple of 32; raises otherwise.

    int4 (`weight_packed` uint8 with `scales` fp32 [n][k/128]) is the other dialect: pass
    `scales` and the packed scale plane gets a BO of its own.  This is what makes a 7B W4
    model fit a 5.9 GB board at all -- without it the pack cache needs a second 3.5 GB.

    The conversion itself needs a temporary of the weight's size (the packed layout is a
    permutation, so it cannot be written over its own source), so the win is the STEADY
    STATE footprint, not the peak during the call.
    """
    _require_C()
    return torch.ops.lggpu.pack_in_place_(weight, scales)


# ---- read-only introspection -------------------------------------------------
# pack_bytes() is the second copy of the weights that the GEMV pack cache keeps
# resident, which the tensor-side footprint cannot see (G7-perf.md 39.2 / 40).
# None of these change any allocation behaviour.


def pack_bytes():
    """Bytes currently retained by the GEMV pack cache (a second copy of the weights)."""
    return _require_C().pack_bytes()


def device_sync() -> None:
    """Drain the KCD queue: LGGPU_TORCH_ASYNC=1 leaves the dispatch in flight."""
    _require_C().device_sync()


def pool_state():
    """(next_va, free-list entries, free-list bytes) -- the VA-walk diagnostic.

    next_va only moves forward, and free_ctx only re-uses BOs up to 64 MiB, so a model
    that keeps allocating and dropping 27-233 MB buffers walks this pointer away from the
    driver's usable window; that is the hypothesis behind the ENOMEM in G7-perf.md 42.
    """
    return _require_C().pool_state()


def gtt_bytes() -> int:
    """Total GTT bytes currently mapped with KCD by this backend."""
    return int(_require_C().gtt_bytes())


def kcd_live() -> bool:
    """Return True if KCD BO backing is active (False means host malloc CPU fallback)."""
    return bool(_require_C().kcd_live())


def vram_state():
    """(vram_chunk_bytes, vram_used_bytes, vram_chunks, vram_pack_bytes) -- VRAM weight pool."""
    return _require_C().vram_state()


def set_prefill_mma(enabled: bool) -> None:
    """Enable/disable dynamic W8A8 INT8 MMA (`gemm32_1024.lgb`) for Int8Linear prefill (m>=32)."""
    _require_C().set_prefill_mma(bool(enabled))


def get_prefill_mma() -> bool:
    """Return whether dynamic W8A8 INT8 MMA prefill is currently enabled."""
    return bool(_require_C().get_prefill_mma())


def kernel_dir() -> str:
    """Return the resolved directory holding LG200 .lgb kernel images."""
    return str(_require_C().kernel_dir())


def set_fallback_trace(enabled: bool) -> None:
    """Enable/disable runtime cpu_fallback operator profiling."""
    _require_C().set_fallback_trace(bool(enabled))


def reset_fallback_stats() -> None:
    """Clear collected cpu_fallback operator profiling statistics."""
    _require_C().reset_fallback_stats()


def fallback_stats() -> list[tuple[str, int, float, str]]:
    """Return sorted list of `(op_name, calls, total_ms, sample_shape)`."""
    return list(_require_C().fallback_stats())


def footprint_bytes(tensors=()):
    """pack cache bytes plus the element bytes of the tensors the caller passes.

    A model's real device footprint is both halves; using only one of them is what made
    the '~2 GiB ceiling' impossible to pin down in G7-perf.md 38/39.
    """
    total = _require_C().pack_bytes()
    for t in tensors:
        try:
            total += t.numel() * t.element_size()
        except AttributeError:
            pass
    return total
