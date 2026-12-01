#!/bin/sh
# Cross-build the torch_lggpu extension (KCD-BO backed) against the cross libtorch.
#
# The cleanroom KCD layer is C, so it is compiled with gcc and linked in; the
# extension itself is compiled with g++ (PyTorch 2.15 needs C++20).
#
# There is exactly one build script: work/gate0/build_torch_lggpu.sh is a thin
# wrapper that points PYTORCH_SRC / KCD_DIR / OUT_DIR at the gate0 tree.  Both
# used to compile their own copy of csrc/, which is how the two trees drifted
# apart (work/torch-lg200-code-review-20261130.md section 2.8).
set -eu
# Diagnostics are parsed below, so pin the locale: a translated compiler prints
# its own "warning" tag and the ratchet would silently count 0.
LC_ALL=C
export LC_ALL
EXT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${PYTORCH_SRC:-$(cd "$EXT/.." && pwd)}
B=${PYTORCH_BUILD:-$SRC/build-loongarch64}
OUT=${OUT_DIR:-$EXT/torch_lggpu}
KCD=${KCD_DIR:-$EXT/csrc/kcd}
PYBIND11_INC=${PYBIND11_INC:-$SRC/third_party/pybind11/include}
OBJ=${OBJ_DIR:-$EXT/obj}
CC=${CC:-loongarch64-aosc-linux-gnu-gcc}
CXX=${CXX:-loongarch64-aosc-linux-gnu-g++}
PY_INC=${PY_INC:-/usr/include/python3.14}
WARN_BASELINE=${WARN_BASELINE:-$(dirname "$0")/warnings.baseline}

mkdir -p "$OUT" "$OBJ"

if ! "$CC" -O2 -std=gnu11 -D_GNU_SOURCE -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -I"$KCD" \
  -c "$KCD/lggpu_kcd.c" -o "$OBJ/lggpu_kcd.o" 2> "$OBJ/kcd.log"; then
  cat "$OBJ/kcd.log" >&2
  exit 1
fi
if ! "$CC" -O2 -std=gnu11 -D_GNU_SOURCE -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra -I"$KCD" \
  -c "$KCD/lggpu_kcd_launch.c" -o "$OBJ/lggpu_kcd_launch.o" 2>> "$OBJ/kcd.log"; then
  cat "$OBJ/kcd.log" >&2
  exit 1
fi

# -Wall -Wextra are diagnostics, not failures: -Werror was rejected on
# 2026-11-30 because it ties the build to one compiler version and to upstream
# headers we do not control.  The ratchet below is what prevents a regression:
# the build fails only when OUR translation units (the KCD C layer included) add
# warnings over the recorded baseline.  Upstream headers are filtered out.
#
# The backend is nine TUs now, and each re-parses the ATen headers, so they are
# compiled in parallel.  JOBS defaults to 4: each g++ on a backend TU peaks at
# ~1-2 GiB, and this workspace's build policy is measured memory, not nproc.
JOBS=${JOBS:-4}
TUS="lggpu_backend lggpu_core lggpu_ew lggpu_mm lggpu_prefill lggpu_gemv lggpu_gemv13 lggpu_bindings lggpu_fused"
CFLAGS_TU="-O1 -std=c++20 -fPIC -fopenmp -Wall -Wextra \
-fvisibility=hidden -fvisibility-inlines-hidden -ffunction-sections -fdata-sections \
-DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=_C -D_GLIBCXX_USE_CXX11_ABI=1 \
-I$B -I$SRC -I$PY_INC -I$SRC/torch/csrc/api/include -I$SRC/aten/src -I$B/aten/src \
-I$PYBIND11_INC -I$KCD -I$EXT/csrc"

# Nine TUs each parse the ATen headers (~10 s of the ~15 s per TU).  Precompile
# our header once and let every TU pick up the .gch; the shim lives in $OBJ so
# the source tree stays clean.  The PCH costs ~26 s, so it is cached.  Anything
# the precompiled include pulls in must be part of the staleness test: GCC
# validates only the file named by -include, not the headers it includes, so a
# stale PCH is used silently and a changed kcd header would be compiled with the
# old declarations (measured 2026-11-30: adding a macro to lggpu_kcd.h did not
# reach a TU until the gch was removed).  Rebuild when any local header, or this
# script, is newer than the gch.
PCH_SHIM=$OBJ/lggpu_pch.h
printf '#include "lggpu_backend.h"\n' > "$PCH_SHIM"
# The gch is only valid for one (PYTORCH_SRC, PYTORCH_BUILD) pair: the headers
# it baked are that tree's, so switching upstreams inside one OUT/OBJ directory
# used to reuse it silently.  The key file is rewritten only when the pair
# changes, so its mtime is a real "the tree moved" signal.
PCH_KEY="$SRC|$B"
PCH_STAMP=$OBJ/pch.key
if [ ! -f "$PCH_STAMP" ] || [ "$(cat "$PCH_STAMP")" != "$PCH_KEY" ]; then
  printf '%s\n' "$PCH_KEY" > "$PCH_STAMP"
fi
if [ ! -f "$PCH_SHIM.gch" ] ||
   [ -n "$(find "$EXT/csrc" "$KCD" -name '*.h' -newer "$PCH_SHIM.gch" -print -quit)" ] ||
   [ "$0" -nt "$PCH_SHIM.gch" ] ||
   [ "$PCH_STAMP" -nt "$PCH_SHIM.gch" ]; then
  if ! "$CXX" $CFLAGS_TU -x c++-header "$PCH_SHIM" -o "$PCH_SHIM.gch" 2> "$OBJ/lggpu_pch.log"; then
    cat "$OBJ/lggpu_pch.log" >&2
    exit 1
  fi
fi
CFLAGS_TU="$CFLAGS_TU -I$OBJ -include lggpu_pch.h"

compile_one() {
  src=$1
  log=$OBJ/$2.log
  # shellcheck disable=SC2086
  "$CXX" $CFLAGS_TU -c "$src" -o "$OBJ/$2.o" 2> "$log"
}

rc=0
n=0
pids=""
( "$CXX" -O3 -mlsx -fopenmp -fno-math-errno -std=c++20 -fPIC -Wall -Wextra \
    -fvisibility=hidden -ffunction-sections -fdata-sections \
    -c "$EXT/csrc/lggpu_uma_ops.cpp" -o "$OBJ/lggpu_uma_ops.o" 2> "$OBJ/lggpu_uma_ops.log" ) &
pids="$pids $!"
n=$((n + 1))
for t in $TUS; do
  ( compile_one "$EXT/csrc/$t.cpp" "$t" ) &
  pids="$pids $!"
  n=$((n + 1))
  if [ "$n" -ge "$JOBS" ]; then
    for p in $pids; do wait "$p" || rc=1; done
    pids=""
    n=0
  fi
done
for p in $pids; do wait "$p" || rc=1; done
if [ "$rc" -ne 0 ]; then
  cat "$OBJ"/*.log >&2
  exit 1
fi

set +e
"$CXX" -shared -fopenmp -Wl,--gc-sections \
  "$OBJ/lggpu_uma_ops.o" "$OBJ/lggpu_kcd.o" "$OBJ/lggpu_kcd_launch.o" \
  $(for t in $TUS; do printf '%s ' "$OBJ/$t.o"; done) \
  -L"$B/lib" -Wl,-rpath,'$ORIGIN/../torch/lib' -ltorch_cpu -ltorch -lc10 -ldl \
  -o "$OUT/_C.so" 2> "$OBJ/backend.log"
rc=$?
set -e

grep -h "warning:" "$OBJ"/*.log 2>/dev/null \
  | grep -F "$EXT/csrc/" > "$OBJ/ours.txt" || true
cat "$OBJ/ours.txt"
if [ "$rc" -ne 0 ]; then
  cat "$OBJ"/lggpu_*.log "$OBJ/backend.log" >&2
  exit "$rc"
fi

ours=$(wc -l < "$OBJ/ours.txt" | tr -d ' ')
limit=$(awk '!/^#/ && NF {print $1; exit}' "$WARN_BASELINE" 2>/dev/null || echo 0)
limit=${limit:-0}
if [ "$ours" -gt "$limit" ]; then
  echo "lggpu: $ours warnings from our sources, baseline is $limit (see $OBJ/ours.txt)" >&2
  exit 1
fi
# Stage the .lgb images next to the extension when a directory is given.  This
# lets kernel_dir() resolve <so dir>/kernels and lets a pip wheel built from
# this tree carry them; scripts/build_wheel.sh stages the same files under
# pkg/kernels for the release wheel.  Replace rather than merge: a wheel must
# not carry images left over from an earlier staging run.  MANIFEST records the
# name and md5 of exactly what this build staged.
if [ -n "${KERNEL_DIR:-}" ] && [ ! -d "$KERNEL_DIR" ]; then
  echo "lggpu: KERNEL_DIR=$KERNEL_DIR is not a directory; no images are staged" >&2
fi
if [ -n "${KERNEL_DIR:-}" ] && [ -d "$KERNEL_DIR" ]; then
  kern_src=$(cd "$KERNEL_DIR" && pwd)
  # Staging into the directory we are about to wipe deletes the source set (it
  # happened: KERNEL_DIR=$OUT/kernels removed all 135 images, and the run
  # reported "count: 0" as if the source had been empty).
  abs_out=$(cd "$OUT" 2>/dev/null && pwd || printf '%s' "$OUT")
  case "$kern_src/" in
    "$abs_out"/*)
      echo "lggpu: KERNEL_DIR=$kern_src is inside OUT=$abs_out; refusing to wipe it" >&2
      exit 1
      ;;
  esac
  rm -rf "$OUT/kernels"
  mkdir -p "$OUT/kernels"
  so_md5=$(md5sum "$OUT/_C.so" | cut -d' ' -f1)
  # The packaged MANIFEST must be deterministic: no timestamps and no build
  # paths, or two builds of the same sources produce different wheels and the
  # release leaks the builder's directory layout.  set_md5 identifies the exact
  # image set; the human-readable provenance goes to $OBJ/kernels.provenance.
  printf '# so_md5: %s\n' "$so_md5" > "$OUT/kernels/MANIFEST"
  n=0
  skipped=0
  for k in "$KERNEL_DIR"/*.lgb; do
    [ -e "$k" ] || continue
    kn=$(basename "$k")
    # The image directory also holds probes, deliberately-wrong controls and
    # refuted variants (49 of 135 in the deployed set).  Staging all of them put
    # gemv_p_wrong_*.lgb and gfb_p*.lgb into the wheel; only the families the
    # backend can actually name are shipped.  LGGPU_ALLOW_ALL_KERNELS=1 stages
    # everything again (a control run that selects an image through an
    # LGGPU_TORCH_*_IMAGE override).
    if [ "${LGGPU_ALLOW_ALL_KERNELS:-0}" != "1" ]; then
      case "$kn" in
        *_probe*|*_dbg*|*_wrong*|*_bisect*|gfb_p*)
          skipped=$((skipped + 1)); continue ;;
        # ABI-4 image (the runtime rejects it) and the refuted four-operator
        # elementwise image: both are in the directory but never loadable.
        add_f32.lgb|ew_f32_tk.lgb)
          skipped=$((skipped + 1)); continue ;;
      esac
      case "$kn" in
        add_f32_tk.lgb|mul_f32_tk.lgb|relu_f32_tk.lgb|sub_f32_tk.lgb)
          ;;
        mm_i8.lgb|mm_w8_f32.lgb|gemm32_*.lgb|fgemm32_*.lgb|gemv_f32_b_*.lgb)
          ;;
        # v2/v4/v5/v8 are superseded row-cooperative shapes: no code path builds
        # their names (the launchers select v6/v7/v9/v10/v12 and v13), and none of
        # them loads in any configuration measured so far -- the gemv_force matrix
        # over k=1024..11008 plus the whole gate (op_sweep, decode, mm) only ever
        # pull v6/v7/v9/v10/v12/v13.  Listed before the v* glob because case takes
        # the first match.
        gemv_i8_f32_v2_*.lgb|gemv_i8_f32_v4_*.lgb|gemv_i8_f32_v5_*.lgb|gemv_i8_f32_v8_*.lgb)
          skipped=$((skipped + 1)); continue ;;
        gemv_i8_f32_v*.lgb|gemv_i4_f32_v*.lgb|ew_add_f32.lgb)
          ;;
        *)
          skipped=$((skipped + 1)); continue ;;
      esac
    fi
    cp -f "$k" "$OUT/kernels/"
    printf '%s  %s\n' "$(md5sum "$k" | cut -d' ' -f1)" "$kn" >> "$OUT/kernels/MANIFEST"
    n=$((n + 1))
  done
  if [ "$skipped" -ne 0 ]; then
    echo "lggpu: staged $n image(s), skipped $skipped non-production .lgb (LGGPU_ALLOW_ALL_KERNELS=1 keeps them)" >&2
  fi
  # set_md5 is the byte-sorted (LC_ALL=C) hash of the image lines, so it does not
  # depend on the caller's locale; it identifies the exact image set.
  set_md5=$(grep -v '^#' "$OUT/kernels/MANIFEST" | LC_ALL=C sort | md5sum | cut -d' ' -f1)
  printf '# count: %s\n' "$n" >> "$OUT/kernels/MANIFEST"
  printf '# set_md5: %s\n' "$set_md5" >> "$OUT/kernels/MANIFEST"
  {
    printf 'staged_from: %s\n' "$kern_src"
    printf 'staged_at_utc: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf 'so_md5: %s\n' "$so_md5"
    printf 'set_md5: %s\n' "$set_md5"
    printf 'count: %s\n' "$n"
    if [ -f "$kern_src-PROVENANCE" ]; then
      printf 'upstream_provenance:\n'
      cat "$kern_src-PROVENANCE"
    fi
  } > "$OBJ/kernels.provenance"
  cat "$OBJ/kernels.provenance" >&2
fi
echo "built: $OUT/_C.so (our warnings: $ours / baseline $limit)"
