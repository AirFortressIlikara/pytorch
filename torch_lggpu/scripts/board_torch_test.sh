#!/bin/sh
# Board-side acceptance test for the cross-built torch package.
# Run on the LG200 board; the package is expected at ~/pkg/torch.
set -eu
PY=${PY:-python3}
cd "$HOME"
# The cross build bakes the host build-tree RPATH into the .so; on the board the
# libs live in torch/lib, so point the loader there explicitly (a patchelf step
# would remove the need for this).
export LD_LIBRARY_PATH="$HOME/pkg/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "== python =="; $PY -V
echo "== package =="; du -sh "$HOME/pkg/torch" 2>/dev/null || { echo "no ~/pkg/torch"; exit 1; }
echo "== import torch =="
PYTHONPATH="$HOME/pkg" $PY - <<'EOF'
import torch
print("version:", torch.__version__)
print("device_count(cpu):", torch.get_num_threads())
a = torch.ones(4)
b = a + 1
print("ones(4)+1:", b.tolist())
print("dtype:", b.dtype, "sum:", float(b.sum()))
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
print("matmul:", (x @ x.T).shape, float((x @ x.T)[0, 0]))
EOF
echo "== done =="
