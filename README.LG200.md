# PyTorch for Loongson LG200 (2K3000) GPU (`lggpu` backend)

This repository is a fork of upstream `pytorch/pytorch` with minimal LoongArch64 cross-build support and a cleanroom **in-tree** `lggpu` backend targeting the Loongson LG200 (2K3000) GPU. `lggpu` is a first-class device (`DeviceType::LGGPU`, `DispatchKey::LGGPU`), not a `PrivateUse1` extension: there is no out-of-tree package to build or load. The upstream baseline is whatever `version.txt` names (the same backend tree is carried on more than one upstream branch), so neither this file nor the packaging scripts pin a PyTorch version.

## Upstream Delta (Easy Rebase)

Build toolchain and LoongArch64 LSX CPU vectorization additions over upstream PyTorch:
- `cmake/LoongArch64Toolchain.cmake`: configurable LoongArch64 CMake cross-compilation toolchain (`LOONGARCH64_CROSS_PREFIX`, `LOONGARCH64_SYSROOT`).
- `cmake/Modules/FindLSX.cmake`, `cmake/Dependencies.cmake`, `cmake/Codegen.cmake`, `CMakeLists.txt`, `aten/src/ATen/CMakeLists.txt`: adds `USE_SLEEF` (set `-DUSE_SLEEF=OFF` on architectures without a SLEEF backend such as LoongArch64) and `CXX_LSX_FOUND` (`-mlsx`, `-mcmodel=medium`, and normal LSX capability codegen for all CPU kernels).
- `aten/src/ATen/native/DispatchStub.{h,cpp}`, `aten/src/ATen/Version.cpp`, `torch/headeronly/cpu/vec/intrinsics.h`, `aten/src/ATen/cpu/vec/`: `CPUCapability::LSX` (`getauxval(AT_HWCAP) & HWCAP_LOONGARCH_LSX` + `ATEN_CPU_CAPABILITY=lsx|default`) and the full `vec128/lsx/` `Vectorized` type backend, including quantized and complex types used by Lerp.

## Where the LG200 backend lives

- `c10/lggpu/`: cleanroom MIT-licensed LG200 KCD/1 compute dispatch & BO memory runtime (`kcd/`, 8-slot async command ring; zero `liblacm` / `libpmr64` / `libdrm` linkage), the caching allocator registered for `DeviceType::LGGPU`, the device guard/stream, and `LggpuConfig` — every `LGGPU_*` environment knob resolved once in one place.
- `aten/src/ATen/lggpu/`: ATen hooks, empty-tensor factory, generator and the `cpu_fallback` catch-all.
- `aten/src/ATen/native/lggpu/`: the LG200 device kernels (mm / prefill GEMM / GEMV / elementwise / fused / pack ops) plus the OpenCL sources in `kernels/*.cl` and the `lggpu::` custom ops (`rms_norm`, `swiglu`, `rope`, `gqa_attention`, `weight_int4pack_mm`, ...).
- `aten/src/ATen/native/cpu/Lsx*.cpp`: generic 8-core LoongArch LSX/OpenMP host kernels, dispatched through the normal `CPU_CAPABILITY_LSX` `DispatchStub` so `device="cpu"` benefits too.
- `torch/csrc/lggpu/` + `torch/lggpu/`: the `torch._C._lggpu` bindings and the `torch.lggpu` Python module (`is_available`, `Stream`/`Event`, `Int4Linear` / `Int8Linear`, `from_pretrained_lggpu`, `torch.compile(backend="lggpu")`).
- `test/lggpu/`, `benchmarks/lggpu/`, `tools/lggpu/`: tests, benchmarks, cross-build / packaging / board-gate scripts, and the application-layer helpers (HF & GGUF loaders, CLI chat/server, QLoRA) that deliberately stay out of `torch/`.

## Quick Build (Host Cross-Compile)

1. Fetch PyTorch submodules (`git submodule update --init --recursive`) and configure for `loongarch64` with `USE_LGGPU=ON`:
   ```sh
   cmake -S . -B build-loongarch64 \
     -DCMAKE_TOOLCHAIN_FILE=cmake/LoongArch64Toolchain.cmake \
     -DUSE_SLEEF=OFF -DUSE_CPU_VECTORIZATION=1 -DUSE_LGGPU=ON
   JOBS=5 sh tools/lggpu/build_guarded.sh          # torch_cpu, OOM-guarded
   JOBS=5 TARGET=torch_python sh tools/lggpu/build_guarded.sh
   ```
2. `cmake/Lggpu.cmake` compiles `aten/src/ATen/native/lggpu/kernels/*.cl` to `.lgb` with `lg200-llvm` at build time and embeds the images into `libtorch_cpu.so` (`scripts/build_lggpu_images.sh` + `scripts/write_lggpu_headers.py`); no `.lgb` is committed. Setting `LGGPU_KERNEL_DIR` (or one of the `LGGPU_*_IMAGE` paths) makes the runtime read that image from disk instead, which is how a single kernel is hot-swapped on the board.
3. Package and gate on the board with `tools/lggpu/assemble_torch_pkg.sh` and `tools/lggpu/torch_gate.sh`.
