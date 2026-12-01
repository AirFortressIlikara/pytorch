# PyTorch for Loongson LG200 (2K3000) GPU (`lggpu` backend)

This repository is a fork of upstream `pytorch/pytorch` with minimal LoongArch64 cross-build support and a cleanroom `PrivateUse1` backend ([`torch_lggpu/`](torch_lggpu/)) targeting the Loongson LG200 (2K3000) GPU. The upstream baseline is whatever `version.txt` names (the same backend tree is carried on more than one upstream branch), so neither this file nor the packaging scripts pin a PyTorch version.

## Upstream Delta (Easy Rebase)

Only two build files touch upstream PyTorch proper:
- `aten/src/ATen/CMakeLists.txt`: adds the `LGGPU_SKIP_SLEEF` CMake option so LoongArch64 builds with `-DUSE_CPU_VECTORIZATION=0` skip the bundled `sleef` library (which lacks a LoongArch backend).
- `cmake/LoongArch64Toolchain.cmake`: configurable LoongArch64 CMake cross-compilation toolchain (`LOONGARCH64_CROSS_PREFIX`, `LOONGARCH64_SYSROOT`).

Everything LG200-specific lives self-contained under [`torch_lggpu/`](torch_lggpu/):
- `torch_lggpu/csrc/kcd/`: cleanroom MIT-licensed LG200 KCD/1 compute dispatch & BO memory runtime (8-slot async command ring; zero `liblacm` / `libpmr64` / `libdrm` linkage).
- `torch_lggpu/csrc/`: `PrivateUse1` allocator/guard/ATen backend (`lggpu_backend.cpp`) + 8-core LoongArch LSX/OpenMP UMA operators (`lggpu_uma_ops.cpp`).
- `torch_lggpu/torch_lggpu/`: Python package with `[torch.backends]` autoload, `Int4Linear` / `Int8Linear`, `FP16StaticCache`, `torch.compile(backend="lggpu")`, streaming HF & GGUF loaders, and on-device QLoRA (`LoRALinear`).
- `torch_lggpu/kernels/`: cleanroom OpenCL kernel sources (`.cl`) for LG200 GEMV, MMA GEMM, and elementwise ops.
- `torch_lggpu/scripts/`, `examples/`, `benchmarks/`, `tests/`: cross-build/wheel scripts, CLI/model demos, benchmarks, and verification suites.

## Quick Build (Host Cross-Compile)

1. Fetch PyTorch submodules (`git submodule update --init --recursive`) and configure/build PyTorch for `loongarch64` with `-DCMAKE_TOOLCHAIN_FILE=cmake/LoongArch64Toolchain.cmake -DLGGPU_SKIP_SLEEF=ON -DUSE_CPU_VECTORIZATION=0` (see `torch_lggpu/scripts/build_guarded.sh` and `torch_lggpu/scripts/assemble_torch_pkg.sh`).
2. Cross-build the `torch_lggpu` extension and package a PEP-427 wheel:
   ```sh
   sh torch_lggpu/scripts/build_torch_lggpu.sh
   sh torch_lggpu/scripts/build_wheel.sh
   ```

See [`torch_lggpu/README.md`](torch_lggpu/README.md) for full details, model usage, and CLI/server entry points.
