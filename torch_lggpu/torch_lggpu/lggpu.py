"""Minimal runtime module for the lggpu device (what torch.cuda is for CUDA).

Registered as ``torch.lggpu`` by ``torch._register_device_module`` so that
``torch.tensor(..., device="lggpu")`` and device-agnostic code can find it.
G1 keeps this deliberately small; G2 adds streams/events backed by KCD.
"""

import torch

__all__ = [
    "is_available",
    "device_count",
    "current_device",
    "set_device",
    "synchronize",
    "get_device_name",
    "get_device_capability",
    "is_initialized",
    "get_amp_supported_dtype",
    "manual_seed",
    "manual_seed_all",
    "empty_cache",
]

_SEED = 0


def is_available() -> bool:
    return _C_is_available()


def _C_is_available() -> bool:
    return True


def device_count() -> int:
    return 1


def current_device() -> int:
    return 0


def set_device(device) -> None:
    index = torch._C._get_device_index(device, optional=False) if hasattr(torch._C, "_get_device_index") else 0
    if index != 0:
        raise AssertionError(f"lggpu: invalid device index {index} (only 0 exists)")


def synchronize(device=None) -> None:
    # Every op is synchronous today (submit + wait inside the kernel path).
    return None


def get_device_name(device=None) -> str:
    return "Loongson LG200"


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
    global _SEED
    _SEED = int(seed)


def manual_seed_all(seed: int) -> None:
    manual_seed(seed)


def empty_cache() -> None:
    return None
