"""Build metadata for `pip install .`.

The package ships a prebuilt, cross-compiled `_C.so` (see
scripts/build_torch_lggpu.sh) rather than compiling in setup.py: doing the
cross build here would need the whole libtorch toolchain and would duplicate
the supported build path.  This file exists so pip tags the wheel for the
target (cp314 / linux_loongarch64) instead of producing py3-none-any with a
LoongArch binary inside.

It also refuses to build a wheel that cannot work: a clean checkout has no
_C.so (it is an untracked build product), and setuptools would otherwise
happily produce a 14-entry wheel that fails at `import _C`.  Build the
complete, kernel-bearing wheel with scripts/build_wheel.sh.
"""

import os
import shutil
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py
from wheel.bdist_wheel import bdist_wheel as _bdist_wheel

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "torch_lggpu"
SO = PKG / "_C.so"
KERNELS = PKG / "kernels"

# Console scripts declared in [project.scripts]; pyproject's build path does not
# stage them (build_wheel.sh copies them into the wheel), so do it here or the
# installed `lggpu-serve`/`lggpu-chat` fail with ModuleNotFoundError.
CLI_COPIES = (
    (ROOT / "examples" / "lggpu_openai_server.py", "cli_server.py"),
    (ROOT / "examples" / "hf_chat_lggpu.py", "cli_chat.py"),
)


def _require_fresh_so():
    if not SO.is_file():
        raise SystemExit(
            "torch_lggpu: _C.so is missing (clean checkout?).  Build it first:\n"
            "  sh torch_lggpu/scripts/build_torch_lggpu.sh\n"
            "or build the release wheel with scripts/build_wheel.sh."
        )
    sources = (
        list((ROOT / "csrc").rglob("*.cpp"))
        + list((ROOT / "csrc").rglob("*.h"))
        + list((ROOT / "csrc").rglob("*.c"))  # the KCD layer is C
    )
    # The build script carries the compiler flags; a change there invalidates the
    # binary just as a source edit does (same lesson as the PCH staleness test).
    sources.append(ROOT / "scripts" / "build_torch_lggpu.sh")
    if sources:
        newest = max(p.stat().st_mtime for p in sources)
        if SO.stat().st_mtime < newest:
            raise SystemExit(
                "torch_lggpu: _C.so is older than the sources in csrc/ (or the build "
                "script).  Rebuild it:\n  sh torch_lggpu/scripts/build_torch_lggpu.sh"
            )
    staged = sorted(KERNELS.glob("*.lgb")) if KERNELS.is_dir() else []
    if not staged:
        print(
            "torch_lggpu: warning: no .lgb images staged under torch_lggpu/kernels; "
            "the wheel will need LGGPU_KERNEL_DIR or ~/pkg/kernels at run time.  "
            "Stage them with KERNEL_DIR=<dir> scripts/build_torch_lggpu.sh.",
            file=sys.stderr,
        )


class BinaryDistribution(Distribution):
    """Declare the package non-pure: it carries a compiled extension."""

    def has_ext_modules(self):
        return True


class build_py(_build_py):
    """Check the prebuilt extension, then add the console-script modules."""

    def run(self):
        # Not at import time: `pip install -e .`, `pip download` and any
        # metadata query import this file on trees that have no _C.so.
        _require_fresh_so()
        super().run()
        dest = Path(self.build_lib) / "torch_lggpu"
        for src, name in CLI_COPIES:
            if src.is_file():
                shutil.copyfile(src, dest / name)


class bdist_wheel(_bdist_wheel):
    """Tag the wheel for the target the _C.so was built for, not the build host."""

    def get_tag(self):
        py = os.environ.get("LGGPU_WHEEL_PY", "cp314")
        plat = os.environ.get("LGGPU_WHEEL_PLAT", "linux_loongarch64")
        return py, py, plat


setup(distclass=BinaryDistribution, cmdclass={"bdist_wheel": bdist_wheel, "build_py": build_py})
