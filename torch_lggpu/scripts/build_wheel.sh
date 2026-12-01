#!/bin/sh
# Build a standard PEP-427 wheel for torch_lggpu (LoongArch64 Python 3.14 +
# the PrivateUse1 backend; the PyTorch version comes from version.txt).
# Bundles torch_lggpu (_C.so + Python modules + entry_points autoload) and verified LG200 .lgb kernels.
set -eu
EXT=$(cd "$(dirname "$0")/.." && pwd)
PKG=${PKG_DIR:-$EXT/pkg}
# Images are staged next to the extension by build_torch_lggpu.sh; $EXT/pkg is
# the older release staging layout and usually does not exist.  Refuse to build
# without images: a kernel-less wheel installs and then fails to load anything,
# and add_dir() would silently skip the directory.
KDIR=${KERNEL_DIR:-$EXT/torch_lggpu/kernels}
OUT=${WHEEL_OUT:-$EXT/dist}
VER="0.2.0"
WHL="$OUT/torch_lggpu-${VER}-cp314-cp314-linux_loongarch64.whl"

# Same staleness gate as setup.py: a wheel built from an _C.so that predates the
# sources installs and looks normal while missing whatever changed.  The release
# path used to be the only one without this check.
EXT_SO="$EXT/torch_lggpu/_C.so"
if [ ! -f "$EXT_SO" ]; then
  echo "lggpu: $EXT_SO missing; build it first:" >&2
  echo "  sh torch_lggpu/scripts/build_torch_lggpu.sh" >&2
  exit 1
fi
newest_src=$(find "$EXT/csrc" "$EXT/scripts/build_torch_lggpu.sh" -newer "$EXT_SO" -print -quit 2>/dev/null)
if [ -n "$newest_src" ]; then
  echo "lggpu: _C.so is older than $newest_src; rebuild it:" >&2
  echo "  sh torch_lggpu/scripts/build_torch_lggpu.sh" >&2
  exit 1
fi

imgs=$(ls "$KDIR"/*.lgb 2>/dev/null | wc -l | tr -d ' ')
if [ "${imgs:-0}" -eq 0 ]; then
  echo "lggpu: no .lgb images under $KDIR; stage them first:" >&2
  echo "  KERNEL_DIR=<dir> sh torch_lggpu/scripts/build_torch_lggpu.sh" >&2
  exit 1
fi
if [ ! -f "$KDIR/MANIFEST" ]; then
  echo "lggpu: $KDIR/MANIFEST missing; stage with scripts/build_torch_lggpu.sh" >&2
  exit 1
fi
manifest_count=$(awk '/^# count:/ {print $3; exit}' "$KDIR/MANIFEST")
if [ -n "$manifest_count" ] && [ "$manifest_count" -ne "$imgs" ]; then
  echo "lggpu: MANIFEST says $manifest_count images but $KDIR has $imgs" >&2
  exit 1
fi

mkdir -p "$OUT"
python3 - "$EXT" "$PKG" "$KDIR" "$WHL" "$VER" << 'PY'
import base64, hashlib, os, sys, zipfile

ext_root, pkg, kdir, whl, ver = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
mod_dir = os.path.join(pkg, "torch_lggpu") if os.path.isdir(os.path.join(pkg, "torch_lggpu")) else os.path.join(ext_root, "torch_lggpu")
dist_info = f"torch_lggpu-{ver}.dist-info"
records = []

def add_bytes(zf, arcname, data: bytes):
    zf.writestr(arcname, data)
    h = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    records.append(f"{arcname},sha256={h},{len(data)}")

def add_dir(zf, src_dir, arc_prefix, skip_dirs=(), skip_files=()):
    if not os.path.isdir(src_dir):
        return
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        rel_root = os.path.relpath(root, src_dir)
        if rel_root.split(os.sep)[0] in skip_dirs:
            continue
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo")):
                continue
            rel = os.path.relpath(os.path.join(root, fn), src_dir)
            if rel in skip_files:
                continue
            with open(os.path.join(root, fn), "rb") as f:
                add_bytes(zf, f"{arc_prefix}/{rel}", f.read())

with zipfile.ZipFile(whl, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    # kdir may live inside mod_dir (our staging puts it there); skip it in the
    # module walk so the images are not added twice.
    # The two console-script modules exist in the package as editable-install
    # shims; the real implementations are written below.  Skipping the shims
    # here keeps one RECORD entry per path (a duplicate broke wheel validation).
    add_dir(
        zf,
        mod_dir,
        "torch_lggpu",
        skip_dirs=("kernels",),
        skip_files=("cli_server.py", "cli_chat.py"),
    )
    add_dir(zf, kdir, "torch_lggpu/kernels")
    for src_fn, dst_fn in (
        ("examples/lggpu_openai_server.py", "torch_lggpu/cli_server.py"),
        ("examples/hf_chat_lggpu.py", "torch_lggpu/cli_chat.py"),
    ):
        src_p = os.path.join(ext_root, src_fn)
        if os.path.isfile(src_p):
            with open(src_p, "rb") as f:
                add_bytes(zf, dst_fn, f.read())
    lic_p = os.path.join(ext_root, "LICENSE")
    if os.path.isfile(lic_p):
        with open(lic_p, "rb") as f:
            add_bytes(zf, f"{dist_info}/LICENSE", f.read())
    metadata = (
        f"Metadata-Version: 2.1\n"
        f"Name: torch-lggpu\n"
        f"Version: {ver}\n"
        f"Summary: Cleanroom PyTorch PrivateUse1 backend for Loongson LG200 (2K3000) GPU\n"
        f"License: MIT\n"
        f"Requires-Python: >=3.11\n"
        f"Requires-Dist: torch\n"
        # torch_lggpu.gguf imports numpy at module scope and __init__ imports
        # gguf, so `import torch` (which autoloads this backend) needs it.
        f"Requires-Dist: numpy\n"
    ).encode("utf-8")
    wheel_txt = (
        "Wheel-Version: 1.0\n"
        "Generator: build_wheel.sh\n"
        "Root-Is-Purelib: false\n"
        "Tag: cp314-cp314-linux_loongarch64\n"
    ).encode("utf-8")
    ep_txt = (
        "[torch.backends]\n"
        "lggpu = torch_lggpu:_autoload\n"
        "[torch_dynamo_backends]\n"
        "lggpu = torch_lggpu.compile:lggpu_backend\n"
        "[console_scripts]\n"
        "lggpu-serve = torch_lggpu.cli_server:main\n"
        "lggpu-chat = torch_lggpu.cli_chat:main\n"
    ).encode("utf-8")
    add_bytes(zf, f"{dist_info}/METADATA", metadata)
    add_bytes(zf, f"{dist_info}/WHEEL", wheel_txt)
    add_bytes(zf, f"{dist_info}/entry_points.txt", ep_txt)
    records.append(f"{dist_info}/RECORD,,")
    zf.writestr(f"{dist_info}/RECORD", ("\n".join(records) + "\n").encode("utf-8"))

print(f"built wheel: {whl} ({os.path.getsize(whl)/(1<<20):.2f} MiB, {len(records)} files)")
PY
