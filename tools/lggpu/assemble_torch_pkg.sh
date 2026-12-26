#!/bin/sh
# Assemble a runnable `torch` package for the LG200 board from the cross build.
#
# PyTorch's own packaging is done by setup.py (build_py + install); we are
# cross-compiling, so setup.py cannot install for the target here.  This script
# does the minimum the importer needs:
#   torch/            python sources (no csrc/, no include/, no build dirs)
#   torch/_C.so       the compiled extension (libtorch_python.so)
#   torch/lib/*.so    libtorch_cpu / libc10 / libtorch, found via $ORIGIN/lib
#   torch/version.py  version metadata that torch/__init__.py reads
set -eu

EXT=$(cd "$(dirname "$0")/.." && pwd)
SRC=${PYTORCH_SRC:-$(cd "$EXT/.." && pwd)}
B=${PYTORCH_BUILD:-$SRC/build-loongarch64}
PKG=${PKG_DIR:-$EXT/pkg}
GIT=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo "31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457")

[ -f "$B/lib/libtorch_python.so" ] || { echo "missing $B/lib/libtorch_python.so" >&2; exit 1; }
[ -f "$B/lib/libtorch_cpu.so" ]    || { echo "missing $B/lib/libtorch_cpu.so" >&2; exit 1; }
[ -f "$B/lib/libc10.so" ]          || { echo "missing $B/lib/libc10.so" >&2; exit 1; }

rm -rf "$PKG"
mkdir -p "$PKG/torch/lib"

rsync -a \
  --exclude 'csrc/' --exclude 'include/' --exclude 'lib/' \
  --exclude '__pycache__/' --exclude '*.pyc' \
  "$SRC/torch/" "$PKG/torch/"

# The real extension module is the thin stub target `_C` (torch/CMakeLists.txt:463);
# it is built with the *host* SOABI suffix, but importlib also accepts a plain
# `.so`, so we ship it as torch/_C.so and put the implementation lib in lib/.
CSTUB=$(ls "$B"/torch/_C*.so 2>/dev/null | head -1)
[ -n "$CSTUB" ] || { echo "missing $B/torch/_C*.so" >&2; exit 1; }
cp "$CSTUB" "$PKG/torch/_C.so"
cp "$B/lib/libtorch_python.so" "$PKG/torch/lib/"
cp "$B/lib/libtorch_cpu.so" "$PKG/torch/lib/"
cp "$B/lib/libc10.so"       "$PKG/torch/lib/"
[ -f "$B/lib/liblggpu_rt.so" ] && cp "$B/lib/liblggpu_rt.so" "$PKG/torch/lib/"
[ -f "$B/lib/libtorch.so" ] && cp "$B/lib/libtorch.so" "$PKG/torch/lib/"
[ -f "$B/lib/libshm.so" ]   && cp "$B/lib/libshm.so"   "$PKG/torch/lib/"
[ -f "$B/lib/libtorch_global_deps.so" ] && cp "$B/lib/libtorch_global_deps.so" "$PKG/torch/lib/"

# torch/__init__.py:2612 refuses to import without torch/bin/torch_shm_manager.
mkdir -p "$PKG/torch/bin"
if [ -f "$B/bin/torch_shm_manager" ]; then
  cp "$B/bin/torch_shm_manager" "$PKG/torch/bin/"
  chmod 755 "$PKG/torch/bin/torch_shm_manager"
else
  echo "missing $B/bin/torch_shm_manager (build target torch_shm_manager)" >&2
fi

# version.txt is the source of truth: the literal 2.15.0 this used to write
# mislabelled every package built from main (version.txt = 2.17.0a0).
VERSION=$(tr -d '[:space:]' < "$SRC/version.txt" 2>/dev/null)
: "${VERSION:=unknown}"
cat > "$PKG/torch/version.py" <<EOF
__version__ = '$VERSION'
debug = False
cuda = None
hip = None
git_version = '$GIT'
EOF

# torchgen and functorch are top-level packages in the wheel, not part of torch/.
[ -d "$SRC/torchgen" ] && rsync -a --exclude '__pycache__/' --exclude '*.pyc' "$SRC/torchgen/" "$PKG/torchgen/"
[ -d "$SRC/functorch" ] && rsync -a --exclude '__pycache__/' --exclude '*.pyc' --exclude 'benchmarks/' --exclude 'docs/' --exclude 'examples/' --exclude 'test/' "$SRC/functorch/" "$PKG/functorch/"

echo "--- package ---"
du -sh "$PKG/torch" "$PKG/torch/lib" 2>/dev/null
ls -la "$PKG/torch/_C.so" | awk '{print $5, $9}'
file "$PKG/torch/_C.so" | cut -c1-100
echo "--- rpath ---"
loongarch64-aosc-linux-gnu-objdump -p "$PKG/torch/_C.so" 2>/dev/null | grep -E "RUNPATH|RPATH|NEEDED" | head -8
