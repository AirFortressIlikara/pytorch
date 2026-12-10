#!/bin/sh
# Build the LG200 kernel image set (.lgb) that cmake/Lggpu.cmake embeds.
#
# This is the in-tree port of work/tools/torch_images_build.sh. The recipes are
# unchanged -- each one was validated against the shipped image on the board by
# requiring the same size, abi byte, kernarg bytes and instruction count -- and
# so are the flags; the only difference is that the compiler is no longer
# addressed through a workspace-relative path:
#
#   LGGPU_LLVM_ROOT        directory holding tools/compile_opencl.py and
#                          build-libclc-native/spir64--.bc (required)
#   LGGPU_LLVM_BIN         toolchain bin dir; must be absolute, because
#                          compile_opencl.py resolves clang through it
#                          (default $LGGPU_LLVM_ROOT/build/bin)
#   LGGPU_CLANG            default $LGGPU_LLVM_BIN/clang
#   LGGPU_OPENCL_BUILTINS  default $LGGPU_LLVM_ROOT/build-libclc-native/spir64--.bc
#
# Usage: build_lggpu_images.sh <out-dir> [family...]
#        families default to: v12 v13 v2v10 mm ew fgemm gemm32 g32tiers variants
#        opt-in extra family: retired (historical/probe control images)
#
# Every runtime-reachable image name the LGGPU backend can construct is built
# by default and checked by work/tools/lggpu_kernel_audit.py.
set -u

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
OUT=${1:?out dir}
shift
FAMILIES=${*:-v12 v13 v2v10 mm ew fgemm gemm32 g32tiers variants}

LLVM_ROOT=${LGGPU_LLVM_ROOT:?set LGGPU_LLVM_ROOT to the lg200-llvm checkout}
TC=${LGGPU_LLVM_BIN:-$LLVM_ROOT/build/bin}
CLANG=${LGGPU_CLANG:-$TC/clang}
BUILTINS=${LGGPU_OPENCL_BUILTINS:-$LLVM_ROOT/build-libclc-native/spir64--.bc}
COMPILE=$LLVM_ROOT/tools/compile_opencl.py

case "$TC" in
  /*) ;;
  *) echo "LGGPU_LLVM_BIN must be absolute (got '$TC')" >&2; exit 8 ;;
esac
for f in "$COMPILE" "$CLANG" "$BUILTINS"; do
  [ -f "$f" ] || { echo "missing $f" >&2; exit 8; }
done

K=$HERE/../aten/src/ATen/native/lggpu/kernels
PROV=$K
mkdir -p "$OUT" || exit 9

want() { for f in $FAMILIES; do [ "$f" = "$1" ] && return 0; done; return 1; }

FAILED=0

build() { # outname src kernel abi opts extra_env
  name=$1; src=$2; kern=$3; abi=$4; opts=${5:-}; extra=${6:-}
  [ -f "$src" ] || { echo "NO-SOURCE $name ($src)" >&2; FAILED=$((FAILED+1)); return 1; }
  out=$OUT/$name.lgb
  env LGGPU_LLVM_BIN="$TC" LGGPU_CLANG="$CLANG" LGGPU_OPENCL_BUILTINS="$BUILTINS" \
      LGGPU_OPENCL_SIMT=1 LGGPU_OPENCL_ALLOW_ATOMIC=1 \
      PYTHONPATH="$LLVM_ROOT/tools" $extra \
      timeout 300 python3 "$COMPILE" \
        --kernel "$kern" --abi "$abi" --options="$opts" < "$src" > "$out" 2> "$out.err"
  if [ $? -ne 0 ] || [ ! -s "$out" ]; then
    detail=$(grep -oE '(LLVM ERROR|error): .*' "$out.err" | head -1 | cut -c1-70)
    [ -n "$detail" ] || detail=$(head -3 "$out.err" | tr '\n' ' ' | cut -c1-180)
    echo "BUILD-FAIL $name: $detail" >&2
    FAILED=$((FAILED+1))
    return 1
  fi
}

if want v12; then
  echo "== v12 (int8 decode GEMV, the default decode path) =="
  for k in 1024 1536 2048 3072 3584 4096 8192 8960 11008 18944; do for c in 1 2 4; do
    build "gemv_i8_f32_v12_k${k}_c${c}" "$K/gemv_i8_f32_v12.cl" gemv_i8_f32 5 "-DKMAX=${k}u -DCL=${c}u"
  done; done
fi

if want v13; then
  echo "== v13 (int4 W4A32 decode GEMV) =="
  for k in 512 1024 1536 2048 3072 3584 4096 8192 8960 11008 18944; do for c in 1 2 4; do
    build "gemv_i4_f32_v13_k${k}_c${c}" "$K/gemv_i4_f32_v13.cl" gemv_i4_f32 5 "-DKMAX=${k}u -DCL=${c}u"
  done; done
fi

if want v2v10; then
  echo "== v2..v10 (GEMV generations still on a runtime fallback path) =="
  for k in 1024 1536 2048; do
    build "gemv_i8_f32_v6_k${k}" "$K/gemv_i8_f32_v6.cl" gemv_i8_f32 5 "-DKMAX=${k}u -DTPR=8u -DROWS=32u"
  done
  for k in 1024 1536 2048 3072 3584 4096 8192 8960 11008 18944; do
    build "gemv_i8_f32_v7_k${k}" "$K/gemv_i8_f32_v7.cl" gemv_i8_f32 5 "-DKMAX=${k}u"
    build "gemv_i8_f32_v9_k${k}" "$K/gemv_i8_f32_v9.cl" gemv_i8_f32 5 "-DKMAX=${k}u"
    build "gemv_i8_f32_v10_k${k}_c2" "$K/gemv_i8_f32_v10.cl" gemv_i8_f32 5 "-DKMAX=${k}u -DCL=2u"
  done
fi

if want mm; then
  echo "== 2D mm =="
  build mm_i8 "$K/mm_i8.cl" mm_i8 5
  build mm_w8_f32 "$K/mm_w8_f32.cl" mm_w8_f32 5
fi

if want ew; then
  echo "== elementwise =="
  build add_f32_tk "$K/add_f32_tk.cl" add_f32 5
  # The operator images come from ONE source, selected by -DOP, and the file's
  # own header states the mapping (OP 0 add, 1 mul, 2 relu, 3 sub). Rebuilt with
  # that mapping each one reproduces its shipped size, abi, kernarg bytes and
  # instruction count exactly:
  #   OP=1 -> mul_f32_tk 2856 B 336 instructions
  #   OP=2 -> relu_f32_tk 2584 B 303 instructions   (NaN-propagating compare)
  #   OP=3 -> sub_f32_tk 2856 B 336 instructions
  # The relu line is load-bearing: the two-instruction form `a > 0 ? a : 0`
  # swallows NaN and, because the CHUNK loop is unrolled, costs 16 more
  # instructions (2712 B / 319) than `!(a <= 0) ? a : 0`. The shipped image is
  # the 2584 B one, so a size change here means the source regressed.
  for pair in "1 mul_f32_tk" "2 relu_f32_tk" "3 sub_f32_tk"; do
    set -- $pair
    build "$2" "$K/ew_op_f32_tk.cl" ew_op_f32 5 "-DOP=$1u"
  done
fi

if want fgemm; then
  echo "== fgemm32 (fp32 prefill GEMM; needs the 256-VGPR budget of its own tile) =="
  GEN_FGEMM=$K/gen_fgemm32.py
  mkdir -p "$OUT/gen"
  for k in 64 256 512 1024 1792 2048; do
    build "fgemm32_k${k}" "$PROV/fgemm32.cl" fgemm32 5 "-DKMAX=$k" \
      "LGGPU_OPENCL_WIDE_ITEMS=1 LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
  done
  for mode in arg gid; do
    block_from=$mode
    [ "$mode" = gid ] && block_from=groupid
    for k in 512 1024 1792 2048; do
      src=$OUT/gen/fgemm32_${mode}_k${k}.cl
      if ! python3 "$GEN_FGEMM" --block-from "$block_from" --kstep 64 --out "$src" >/dev/null 2>&1; then
        echo "GEN-FAIL fgemm32_${mode}_k${k}" >&2; FAILED=$((FAILED+1)); continue
      fi
      build "fgemm32_${mode}_k${k}" "$src" fgemm32 5 "-DKMAX=$k" \
        "LGGPU_OPENCL_WIDE_ITEMS=1 LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
    done
  done
fi

if want gemm32; then
  echo "== gemm32 (int8 prefill MMA champion) =="
  build gemm32_1024 "$K/gemm32_1024_intrinsics.cl" gemm32 5 "" \
    "LGGPU_ALLOW_DYNAMIC_MMA_WINDOW=1 LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
fi

if want variants; then
  echo "== GEMV-B runtime GID/ticket variant =="
  build gemv_f32_b_c4_gid_tk "$K/gemv_f32_b_tk.cl" gemv_f32_b 5 "-DCL=4u -DUSE_GID=1u -DKMAX=8192u"
fi

if want retired; then
  echo "== retired/probe control images (opt-in only, not embedded by default) =="
  build gemv_i8_f32_v2_k1024 "$K/gemv_i8_f32_v2.cl" gemv_i8_f32 5
  build gemv_i8_f32_v3_k1024 "$K/gemv_i8_f32_v3.cl" gemv_i8_f32 5 "-DKMAX=1024u -DTPR=8u -DROWS=32u"
  build gemv_i8_f32_v4_k1024 "$K/gemv_i8_f32_v4.cl" gemv_i8_f32 5 "-DKMAX=1024u -DTPR=32u -DROWS=4u"
  build gemv_i8_f32_k1024 "$K/gemv_i8_f32.cl" gemv_i8_f32 5 "" \
    "LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
  for k in 1024 1536 2048 4096 8192 8960; do
    build "gemv_i8_f32_v8_k${k}" "$K/gemv_i8_f32_v8.cl" gemv_i8_f32 5 "-DKMAX=${k}u"
  done
  for pair in "1024 4" "8192 8" "8960 10"; do
    set -- $pair
    build "gemv_i8_f32_v10_k$1_c$2" "$K/gemv_i8_f32_v10.cl" gemv_i8_f32 5 "-DKMAX=$1u -DCL=$2u" \
      "LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
  done
  build gemv_i8_f32_p_alu_k1024 "$K/gemv_i8_f32_p_alu.cl" gemv_i8_f32 5 "-DKMAX=1024u"
  build gemv_i8_f32_p_alu_k8960 "$K/gemv_i8_f32_p_alu.cl" gemv_i8_f32 5 "-DKMAX=8960u"
  build gemv_p_wrong_k1024 "$K/gemv_p_wrong.cl" gemv_i8_f32 5 "-DKMAX=1024u"
  build add_f32 "$K/add_f32.cl" add_f32 4
  build add_f32_abi5 "$K/add_f32.cl" add_f32 5
  build add_f32_flags "$K/add_f32_flags.cl" add_f32 5
  build gemv_f32_b_dbg "$K/gemv_f32_b_dbg.cl" gemv_f32_b 5
  build gemv_f32_b_c2_tk "$K/gemv_f32_b_tk.cl" gemv_f32_b 5 "-DCL=2u"
  build gemv_f32_b_c4_tk "$K/gemv_f32_b_tk.cl" gemv_f32_b 5 "-DCL=4u"
  build gemv_f32_b_c4_k8192_tk "$K/gemv_f32_b_tk.cl" gemv_f32_b 5 "-DCL=4u -DKMAX=8192u"
fi

if want g32tiers; then
  echo "== gemm32 K-depth tiers (gemm32_k<kb>.lgb, kb = K/16; the backend picks these for kb != 112) =="
  # The 112-block body is a period-3 rotation, so gen_gemm32_variants.py --k-blocks
  # tiles it from the source's own first three blocks and rewrites the packed
  # stride to the new block count. Its self-check is "112 blocks must reproduce
  # the source byte for byte", and that passes.
  GEN=$K/gen_gemm32_variants.py
  mkdir -p "$OUT/gen"
  for kb in 16 20 32 40 48 64 72 80 96 128 144 180 288; do
    if ! python3 "$GEN" --k-blocks "$kb" --out "$OUT/gen/gemm32_k${kb}.cl" >/dev/null 2>&1; then
      echo "GEN-FAIL gemm32_k${kb}" >&2; FAILED=$((FAILED+1)); continue
    fi
    build "gemm32_k${kb}" "$OUT/gen/gemm32_k${kb}.cl" gemm32 5 "" \
      "LGGPU_ALLOW_DYNAMIC_MMA_WINDOW=1 LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
  done
  # Only K-tiers <= 128 compile with 0 sm spills for the 11-arg f32 epilogue
  # (k144/180/288 spill 36 slots to sm and fault under KCD); K > 2048 stays on gemm32_k*.
  for kb in 16 20 32 40 48 64 72 80 96 112 128; do
    if ! python3 "$GEN" --k-blocks "$kb" --f32-epilogue --out "$OUT/gen/gemm32_f32_k${kb}.cl" >/dev/null 2>&1; then
      echo "GEN-FAIL gemm32_f32_k${kb}" >&2; FAILED=$((FAILED+1)); continue
    fi
    build "gemm32_f32_k${kb}" "$OUT/gen/gemm32_f32_k${kb}.cl" gemm32 5 "" \
      "LGGPU_ALLOW_DYNAMIC_MMA_WINDOW=1 LGGPU_LLVM_EXTRA_FLAGS=-lggpu-max-vgprs=256"
  done
fi

n=$(ls "$OUT"/*.lgb 2>/dev/null | wc -l)
echo "built $n image(s) into $OUT ($FAILED failed)"
[ "$FAILED" = 0 ] || exit 1
