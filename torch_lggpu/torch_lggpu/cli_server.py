"""Console entry point for `lggpu-serve` in a source (editable) tree.

The implementation is `examples/lggpu_openai_server.py`.  A wheel built by
scripts/build_wheel.sh (or `pip install .`, which runs setup.py's build_py)
copies that file over this one, so an installed wheel imports it directly and
never takes the path below.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_examples = os.path.join(os.path.dirname(_here), "examples")
if _examples not in sys.path:
    sys.path.insert(0, _examples)

try:
    from lggpu_openai_server import main  # noqa: F401
except ImportError as exc:  # pragma: no cover - wheels do not take this path
    raise SystemExit(
        "torch_lggpu: examples/lggpu_openai_server.py is missing; install the "
        "wheel built by scripts/build_wheel.sh instead of an editable install"
    ) from exc
