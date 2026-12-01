# `torch_lggpu` — Cleanroom PyTorch PrivateUse1 Backend for Loongson LG200 (2K3000)

A cleanroom `PrivateUse1` backend (built against the upstream tree named by `version.txt`) targeting the Loongson LG200 GPU via our own KCD/1 compute dispatch (including an 8-slot async command ring), BIOS 2 GB VRAM weight pool, LLVM-compiled `.lgb` GEMV/MMA kernels, and 8-core LoongArch LSX/OpenMP UMA operators — zero vendor compute libraries (`liblacm`/`libpmr64`) linked.

## Features

- **Zero-import plugin autoload**: `[torch.backends]` entry point registers `device="lggpu"` automatically.
- **BIOS 2 GB VRAM quantized Decode**: `Int8Linear` (`v12u`, up to `16.23 GB/s` = 97% physical DRAM ceiling) and `Int4Linear` (`v13u`, W4A32 `group_size=128`, ~10.8 tok/s on 1.5B, ~8.3 tok/s on 2.3B).
- **K-Depth Specialized INT8 & W4→INT8 MMA Prefill**: `gemm32_k{16,32,48,64,96,112,128}.lgb` (`m >= 16`) with 8-slot KCD async dispatch ring (`KARG_RING_VA` / `SIG_RING_VA` / `KD_RING_VA`), up to 102x CPU on single shapes and `48-82 tok/s` end-to-end prefill on 2.3B models.
- **Multimodal, Diffusion & MoE Coverage**:
  - 8-core LSX UMA `native_layer_norm`, `native_group_norm`, `upsample_nearest2d`, depthwise/dilated/grouped/transposed `Conv1d`/`Conv2d` (`Int8Conv2d`).
  - End-to-end `SD-Turbo` (512x512 text-to-image), `SmolVLM-500M`, `Whisper-Small`, `Qwen3`, and `Granite-3.1-1B-A400M` / `Qwen2MoE` with universal `ModuleList` expert fusion (`QuantParallelExperts`).
- **Zero-wait generic HF & Standalone GGUF**: merges `qkv` + `gate_up` into single-copy quantized projections (`< 0.8 s` startup), falls back to `torch.compile(..., backend="lggpu")` for non-decoder architectures, and supports standalone streaming `from_gguf_lggpu` + `GGUFTokenizer`.
- **8K–16K Long Context & On-Device QLoRA**: native LSX-vectorized `FP16StaticCache` + `prefill_chunked`, plus `LoRALinear` (`inject_lora_`, `save_lora`, `load_lora_`) with GPU INT8 MMA `dX` backward.
- **Instant quantized reload cache** (`cache_path=...`) + **OpenAI-compatible HTTP API server** (`lggpu-serve`) & interactive CLI (`lggpu-chat`).

## Configuration

The backend reads 85 environment switches (kernel image overrides, kernel
selection, dispatch/ring tuning, debug dumps).  All of them, with the file and
line that reads them and what "unset" means, are listed in
[docs/env-vars.md](docs/env-vars.md).  The short version:

- `LGGPU_KERNEL_DIR` points at the `.lgb` image directory; unset means
  `<dir of _C.so>/kernels`, then `$HOME/pkg/kernels`.
- `LGGPU_TORCH_GEMV*`, `LGGPU_TORCH_PREFILL_MMA`, `LGGPU_TORCH_DX_MMA`,
  `LGGPU_TORCH_CONV_MMA` select kernels and are exercised by the gate.
- `ORT_LGGPU_*` names still work but are from the ONNX Runtime era; they are not
  a stable surface.

## Design notes

Comments in `csrc/` cite a "journal" by section number.  That journal is the
append-only engineering log of the `loonggpu-re` checkout, not part of this
repository; [docs/journal-map.md](docs/journal-map.md) lists the entries this
tree refers to and what each one answers.  The comments state the conclusion
inline — the section number is provenance.

## Repository Layout

```text
torch_lggpu/
├── csrc/           # PyTorch PrivateUse1 C++ backend & 8-core LSX/OpenMP UMA ops
├── torch_lggpu/    # Python package (quant, loader, compile, fast_hf, gguf, lora)
├── kernels/        # Cleanroom OpenCL kernel sources for LG200 (GEMV, MMA GEMM, elementwise)
├── examples/       # Chat CLIs, OpenAI server, SD-Turbo, VLM, Whisper, and Aion demos
├── benchmarks/     # Decode/prefill, GEMV/GEMM wave scans, SDPA, and soak benchmarks
├── tests/          # Op sweeps, correctness checks, and G27/G28 verification suites
├── pyproject.toml
└── LICENSE         # MIT
```

## Prerequisites & Portability

- **Kernel / GPU driver**: LoongGPU DKMS driver exposing `/dev/kcd` and `/dev/dri/renderD128` (current user in `video`/`render` group). **Zero vendor userspace compute libs** (`libpmr64` / `liblacm` / `libdrm` / ROCm / Mesa / LLVM) are linked.
- **Python & PyTorch ABI**: LoongArch64 Python 3.14 (`cp314`) + ABI-matching PyTorch 2.15 (`libtorch_cpu.so` / `libtorch.so` / `libc10.so`, C++11 ABI). `_C.so` carries `RPATH=$ORIGIN/../torch/lib` and resolves bundled `.lgb` kernels dynamically (`$LGGPU_KERNEL_DIR` → `<site-packages>/torch_lggpu/kernels`).
- **Optional HF LLM/Whisper/Diffusion deps**: `transformers`, `safetensors`, `tokenizers`, `jinja2`, `pillow`.

## Quickstart (LG200 Board)

```sh
pip install --no-deps torch_lggpu-0.2.0-cp314-cp314-linux_loongarch64.whl
```

```python
import torch  # automatically loads torch_lggpu via [torch.backends] entry point
import torch_lggpu
from transformers import AutoModelForCausalLM, AutoTokenizer

print("backend:", torch._C._get_privateuse1_backend_name(), "kernels:", torch_lggpu.kernel_dir())
tok = AutoTokenizer.from_pretrained("~/models/Qwen2.5-3B-Instruct")
model = torch_lggpu.from_pretrained_lggpu(
    AutoModelForCausalLM,
    "~/models/Qwen2.5-3B-Instruct",
    quant="int4",
    mma_prefill=True,
    cache_path="~/models/Qwen2.5-3B-Instruct/lggpu_w4.safetensors",
)
```

### Interactive CLI & OpenAI-Compatible API Server (`console_scripts`)

```sh
# Interactive chat (installed as `lggpu-chat` CLI)
lggpu-chat --model-dir ~/models/Qwen2.5-3B-Instruct \
  --cache-path ~/models/Qwen2.5-3B-Instruct/lggpu_w4.safetensors \
  --fp16-kv --max-cache-len 4096 --interactive

# OpenAI-compatible server on http://0.0.0.0:8000/v1 (installed as `lggpu-serve` CLI)
lggpu-serve --model-dir ~/models/Qwen2.5-3B-Instruct \
  --cache-path ~/models/Qwen2.5-3B-Instruct/lggpu_w4.safetensors \
  --host 0.0.0.0 --port 8000 --fp16-kv --max-cache-len 4096
```

## Build & Package (Host Cross-Compile)

```sh
sh torch_lggpu/scripts/build_torch_lggpu.sh   # Cross-build _C.so for loongarch64
sh torch_lggpu/scripts/build_wheel.sh         # Build PEP-427 .whl in torch_lggpu/dist/
BOARD=user@lg200 KEY=~/.ssh/id_ed25519 \
  sh torch_lggpu/scripts/torch_gate.sh        # 9 checks on the board (deploys the tests first)
BOARD=user@lg200 KEY=~/.ssh/id_ed25519 LGGPU_GATE_SELFTEST=1 \
  sh torch_lggpu/scripts/torch_gate.sh        # adds check 9b, the GTT-wall selftest
```

`torch_gate.sh` is the single gate: it copies `tests/` and `benchmarks/` from
this checkout to the board's home directory, verifies the copies by md5, then
runs every check (`--quick` skips soak and attn).  `BOARD`/`KEY` are required
(`LGGPU_BOARD`/`LGGPU_SSH_KEY` are accepted as aliases); `GATE_OUT` overrides
the log directory.

`scripts/build_torch_lggpu.sh` is the only supported build path; there is no
CMake project (the CMake path could not be verified against a libtorch that was
never `cmake --install`ed, so it was removed rather than shipped untested).
`pip install .` works only after that script has run in the same tree, because
`_C.so` and `kernels/*` are untracked build products; `setup.py` fails with a
clear message instead of producing a wheel without them.  Set
`KERNEL_DIR=<dir>` when building to stage the `.lgb` images next to `_C.so`
(and into the pip wheel); the staging directory is replaced on every build and
gets a `kernels/MANIFEST` with each image's md5, plus `# so_md5`, `# count` and
`# set_md5` (a byte-sorted hash of the image set).  `build_wheel.sh` refuses to
run when that directory is missing or empty, so a release cannot silently ship
without images.

## Concurrency (single-threaded by contract)

The backend drives one KCD queue and keeps process-global mutable state on the
dispatch path: `g_karg_slot` selects the shared argument page for the next
submit, and the launch families keep about twenty function-local `static`
scratch vectors that are reused between dispatches.  Nothing locks them, and
the aten operator entries do not take the launcher's
`lggpu_kcd_launch_acquire` / `release` pair.  Two threads calling PrivateUse1
operators at the same time therefore do not crash: they silently overwrite each
other's arguments or scratch and return wrong values.

Supported model: one thread issues device operators.  Serialize at the caller
if you need more (there is one device and one queue anyway).  Making the
backend re-entrant is future work: it needs either a recursive mutex at every
operator entry or per-thread scratch buffers plus per-thread argument pages.

## License

MIT — see [LICENSE](LICENSE).
