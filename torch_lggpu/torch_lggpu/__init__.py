"""LG200 (lggpu) device backend for PyTorch -- G1 milestone.

Importing this package:
  1. loads the C++ extension, which registers the PrivateUse1 device guard,
     the UMA allocator and the 13 minimal aten ops plus the CPU fallback;
  2. renames PrivateUse1 to "lggpu" so ``torch.device("lggpu")`` works;
  3. registers the runtime module as ``torch.lggpu`` (device-agnostic code and
     ``torch.tensor(..., device="lggpu")`` look it up);
  4. generates the ``Tensor.lggpu()`` / ``Module.lggpu()`` convenience methods.

Nothing here allocates device memory at import time.
"""

def _autoload() -> None:
    """Entry point for PyTorch's `torch.backends` plugin autoloader (RFC #122468).

    Defined before `import torch` so importing `torch_lggpu` (or a submodule such as
    `torch_lggpu.cli_server`) before `import torch` never hits a circular import when
    PyTorch runs `_import_device_backends()`.
    """
    return None


import torch

from . import _C  # noqa: F401  (side effect: registers the backend)
from . import lggpu as _lggpu_module
from .compile import fuse_lggpu_graph, lggpu_backend, register_compile_backend
from .fast_hf import FP16StaticCache, optimize_hf_model_lggpu_, prefill_chunked
from .gguf import GGUFTokenizer, from_gguf_lggpu
from .lora import LoRALinear, inject_lora_, load_lora_, save_lora
from .loader import (
    compile_lggpu_model_,
    from_pretrained_lggpu,
    load_quantized_cache_,
    load_safetensors_quantized_,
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

torch.utils.rename_privateuse1_backend("lggpu")
torch._register_device_module("lggpu", _lggpu_module)
torch.utils.generate_methods_for_privateuse1_backend(for_storage=True)

__all__ = [
    "_C",
    "HostFP16Embedding",
    "Int4Linear",
    "Int8Linear",
    "quantize_embeddings_host_fp16_",
    "quantize_int4_",
    "quantize_int8_",
    "FP16StaticCache",
    "optimize_hf_model_lggpu_",
    "prefill_chunked",
    "compile_lggpu_model_",
    "load_safetensors_quantized_",
    "save_quantized_cache",
    "load_quantized_cache_",
    "from_pretrained_lggpu",
    "from_gguf_lggpu",
    "GGUFTokenizer",
    "LoRALinear",
    "inject_lora_",
    "save_lora",
    "load_lora_",
    "weight_int4pack_mm",
    "rms_norm",
    "swiglu",
    "rope",
    "gqa_attention",
    "fuse_lggpu_graph",
    "lggpu_backend",
    "pack_bytes",
    "pack_in_place_",
    "pool_state",
    "vram_state",
    "footprint_bytes",
    "set_prefill_mma",
    "get_prefill_mma",
    "kernel_dir",
    "set_fallback_trace",
    "reset_fallback_stats",
    "fallback_stats",
]


def rms_norm(x, weight, eps: float = 1e-6):
    """Fused UMA RMSNorm: weight * (x * rsqrt(mean(x^2) + eps))."""
    return torch.ops.torch_lggpu.rms_norm(x, weight, float(eps))


def weight_int4pack_mm(x, weight_packed, scales, group_size: int = 128):
    """W4A32 group-wise signed 4-bit weight matmul (hits LG200 v13 GEMV on m=1)."""
    return torch.ops.torch_lggpu.weight_int4pack_mm(x, weight_packed, scales, int(group_size))


def swiglu(gate, up):
    """Fused UMA SwiGLU: (gate * sigmoid(gate)) * up."""
    return torch.ops.torch_lggpu.swiglu(gate, up)


def rope(q, cos, sin):
    """Fused UMA rotate_half RoPE: q * cos + rotate_half(q) * sin."""
    return torch.ops.torch_lggpu.rope(q, cos, sin)


def gqa_attention(q, k, v, scale: float | None = None):
    """Fused 8-core LSX UMA FlashDecoding GQA attention (no repeat_kv).

    `scale=None` keeps the 1/sqrt(head_dim) default; an explicit 0.0 is a real
    scale (it used to be read as "not given").
    """
    return torch.ops.torch_lggpu.gqa_attention(q, k, v, None if scale is None else float(scale))

# Read-only introspection helpers, re-exported so a probe does not have to reach into
# _C.  pack_bytes() is the second copy of the weights that the GEMV pack cache keeps
# resident, which the tensor-side footprint cannot see (G7-perf.md 39.2 / 40).  Neither
# changes any allocation behaviour.
def pack_bytes():
    """Bytes currently retained by the GEMV pack cache (a second copy of the weights)."""
    return _C.pack_bytes()


def pack_in_place_(weight):
    """Convert an int8 weight to the GEMV packed layout IN PLACE -- the caller's data is gone.

    Opt-in by construction: nothing calls this unless you do, so the default path keeps
    user tensors read-only.  After the call the weight's own device buffer holds the packed
    layout, which means the backend no longer keeps a SECOND copy of it in the pack cache --
    the copy that pushed a 1.5B model to ~2.9 GiB and made the fast weights path and long
    contexts mutually exclusive (G7-perf.md 47.4).  Requires int8, 2-D, contiguous, on the
    device, and k a multiple of 32; raises otherwise.

    The conversion itself needs a temporary of the weight's size (the packed layout is a
    permutation, so it cannot be written over its own source), so the win is the STEADY
    STATE footprint, not the peak during the call.
    """
    return torch.ops.torch_lggpu.pack_in_place_(weight)


def pool_state():
    """(next_va, free-list entries, free-list bytes) -- the VA-walk diagnostic.

    next_va only moves forward, and free_ctx only re-uses BOs up to 64 MiB, so a model
    that keeps allocating and dropping 27-233 MB buffers walks this pointer away from the
    driver's usable window; that is the hypothesis behind the ENOMEM in G7-perf.md 42.
    """
    return _C.pool_state()


def vram_state():
    """(vram_chunk_bytes, vram_used_bytes, vram_chunks, vram_pack_bytes) -- VRAM weight pool."""
    return _C.vram_state()


def set_prefill_mma(enabled: bool) -> None:
    """Enable/disable dynamic W8A8 INT8 MMA (`gemm32_1024.lgb`) for Int8Linear prefill (m>=32)."""
    _C.set_prefill_mma(bool(enabled))


def get_prefill_mma() -> bool:
    """Return whether dynamic W8A8 INT8 MMA prefill is currently enabled."""
    return bool(_C.get_prefill_mma())


def kernel_dir() -> str:
    """Return the resolved directory holding LG200 .lgb kernel images."""
    return str(_C.kernel_dir())


def set_fallback_trace(enabled: bool) -> None:
    """Enable/disable runtime cpu_fallback operator profiling."""
    _C.set_fallback_trace(bool(enabled))


def reset_fallback_stats() -> None:
    """Clear collected cpu_fallback operator profiling statistics."""
    _C.reset_fallback_stats()


def fallback_stats() -> list[tuple[str, int, float, str]]:
    """Return sorted list of `(op_name, calls, total_ms, sample_shape)`."""
    return list(_C.fallback_stats())


def footprint_bytes(tensors=()):
    """pack cache bytes plus the element bytes of the tensors the caller passes.

    A model's real device footprint is both halves; using only one of them is what made
    the '~2 GiB ceiling' impossible to pin down in G7-perf.md 38/39.
    """
    total = _C.pack_bytes()
    for t in tensors:
        try:
            total += t.numel() * t.element_size()
        except AttributeError:
            pass
    return total
