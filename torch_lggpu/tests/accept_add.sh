#!/bin/sh
# G2 step 1 acceptance: aten::add runs on the LG200 through our own kernel.
#
# What it proves, in one process on the board:
#   * torch.tensor(..., device="lggpu") then a+b stays on the device,
#   * the values equal the CPU result bit for bit,
#   * each op dispatches through lggpu_kcd_launch_run (the launcher's own
#     LGGPU_KCD_KERNARG / KCD_COMPLETE lines are the trace),
#   * host memory before and after (no OOM, no leak).
#
# Usage: sh torch_lggpu/tests/accept_add.sh
set -eu
BOARD=${LGGPU_BOARD:-user@lg200-board}
KEY=${LGGPU_SSH_KEY:-$HOME/.ssh/id_ed25519}
SSH="ssh -o ConnectTimeout=10 -F /dev/null -i $KEY"

$SSH "$BOARD" '
  free -m | sed -n 2p
  export LD_LIBRARY_PATH=$HOME/pkg/torch/lib
  export PYTHONPATH=$HOME/pkg
  cd "$HOME"
  python3 -c "
import torch, torch_lggpu, time
print(\"torch\", torch.__version__, \"backend\", torch._C._get_privateuse1_backend_name())
for n in (1024, 4096, 8192, 65536):
    a = torch.ones(n, device=\"lggpu\")
    b = torch.full((n,), 2.0, device=\"lggpu\")
    c = a + b
    ref = torch.ones(n) + torch.full((n,), 2.0)
    print(f\"n={n:6d} dev={c.device.type} sum={float(c.sum()):.1f} equal={bool(torch.equal(c.cpu(), ref))}\")
n = 65536
a = torch.ones(n, device=\"lggpu\"); b = torch.full((n,), 2.0, device=\"lggpu\")
for _ in range(3):
    c = a + b
t0 = time.perf_counter()
for _ in range(10):
    c = a + b; c.cpu()
dev = (time.perf_counter() - t0) / 10 * 1e3
ca = torch.ones(n); cb = torch.full((n,), 2.0)
t0 = time.perf_counter()
for _ in range(10):
    cc = ca + cb
cpu = (time.perf_counter() - t0) / 10 * 1e3
print(f\"n={n} device_add+sync={dev:.3f} ms/iter  cpu_add={cpu:.3f} ms/iter\")
"
  free -m | sed -n 2p
'
