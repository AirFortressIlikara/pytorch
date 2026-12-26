"""Console entry point for `lggpu-chat` in a source (editable) tree.

See cli_server.py: the wheel build copies examples/hf_chat_lggpu.py over this.
"""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_examples = os.path.join(os.path.dirname(_here), "examples")
if _examples not in sys.path:
    sys.path.insert(0, _examples)

try:
    from hf_chat_lggpu import main  # noqa: F401
except ImportError as exc:  # pragma: no cover - wheels do not take this path
    raise SystemExit(
        "torch_lggpu: examples/hf_chat_lggpu.py is missing; install the wheel "
        "built by scripts/build_wheel.sh instead of an editable install"
    ) from exc
