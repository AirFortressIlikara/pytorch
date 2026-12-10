#!/bin/sh
# One command that re-checks everything this backend claims.
#
# Eleven rounds of work left seven probes (bench_ops, gemv_bench, mm_bench,
# decode_step_bench, op_sweep, soak_bench, attn_bench) that each have to be
# remembered and run by hand, and the standing requirement "keep the default path
# unchanged, bench_ops' three correctness checks True, board_state --gpu printing a
# median" was being verified by copy-pasting commands every round.  This is that,
# as a mechanical gate: every check prints PASS/FAIL, the exit code is non-zero if
# anything failed, and the tolerance of each check is written next to it.
#
# What it is NOT: a benchmark.  The bounds are wide on purpose (they catch a
# regression, not a 3% drift); the authoritative numbers live in G7-perf.md.
#
#   BOARD=user@board KEY=~/.ssh/id_ed25519 sh tools/lggpu/torch_gate.sh
#   ... --quick    # skip the two slow ones (soak, attn)
#
# BOARD and KEY are required (or LGGPU_BOARD / LGGPU_SSH_KEY); OUT defaults to
# $EXT/obj/gate and can be overridden with GATE_OUT.  The script deploys the
# tests/benchmarks from this tree to the board's home directory before running
# them and verifies the copies by md5, so a checkout is always what gets tested.
#
# carrier  = LG200                (all checks)
# submit   = KCD dispatch / cpu_fallback, per check
# kernel   = as each probe selects
set -u

EXT=$(cd "$(dirname "$0")/.." && pwd)
ROOT=$(cd "$EXT/.." && pwd)
BOARD=${BOARD:-${LGGPU_BOARD:-}}
KEY=${KEY:-${LGGPU_SSH_KEY:-$HOME/.ssh/id_ed25519}}
REMOTE_ENV=${REMOTE_ENV:-'export LD_LIBRARY_PATH=$HOME/pkg/torch/lib PYTHONPATH=$HOME/pkg'}
OUT=${GATE_OUT:-$ROOT/obj/gate}
QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1

if [ -z "$BOARD" ]; then
  echo "torch_gate: set BOARD=user@host (or LGGPU_BOARD) to the LG200 board" >&2
  exit 2
fi
if [ ! -f "$KEY" ]; then
  echo "torch_gate: SSH key not found: $KEY (set KEY or LGGPU_SSH_KEY)" >&2
  exit 2
fi

mkdir -p "$OUT" || exit 9

# The checks below run scripts that live in this tree.  Deploy them first: board
# copies drift (a Nov 26 op_sweep.py was still running while the repo's version
# had grown new cases).  Verify the copies after deploying: an scp that fails
# halfway must stop the gate, not silently leave the old file in place.
SRC_TESTS=$ROOT/test/lggpu
SRC_BENCH=$ROOT/benchmarks/lggpu
# fast_hf.py is application-layer (tools/lggpu/), deliberately not inside
# torch/lggpu/, but op_sweep's MoE-fusion case imports one helper from it.
SRC_TOOLS=$ROOT/tools/lggpu
DEPLOY="op_sweep.py bench_ops.py gemv_bench.py mm_bench.py decode_step_bench.py soak_bench.py attn_bench.py token_bench.py run_hf_like.py fast_hf.py"
deploy_srcs=""
for f in $DEPLOY; do
  if [ -f "$SRC_TESTS/$f" ]; then
    deploy_srcs="$deploy_srcs $SRC_TESTS/$f"
  elif [ -f "$SRC_BENCH/$f" ]; then
    deploy_srcs="$deploy_srcs $SRC_BENCH/$f"
  else
    deploy_srcs="$deploy_srcs $SRC_TOOLS/$f"
  fi
done
# shellcheck disable=SC2086
if ! scp -q -F /dev/null -i "$KEY" -o ConnectTimeout=10 $deploy_srcs "$BOARD:~/"; then
  echo "verdict: STOP -- could not deploy the test scripts"
  exit 9
fi
: > "$OUT/deploy.local"
for f in $DEPLOY; do
  src="$SRC_TESTS/$f"
  [ -f "$src" ] || src="$SRC_BENCH/$f"
  [ -f "$src" ] || src="$SRC_TOOLS/$f"
  printf '%s  %s\n' "$(md5sum "$src" | cut -d' ' -f1)" "$f" >> "$OUT/deploy.local"
done
if ! ssh -F /dev/null -i "$KEY" -o ConnectTimeout=10 "$BOARD" \
    "cd ~ && md5sum $DEPLOY" > "$OUT/deploy.remote" 2>/dev/null; then
  echo "verdict: STOP -- could not read back the deployed test scripts"
  exit 9
fi
sort "$OUT/deploy.local" > "$OUT/deploy.local.sorted"
sort "$OUT/deploy.remote" > "$OUT/deploy.remote.sorted"
if ! cmp -s "$OUT/deploy.local.sorted" "$OUT/deploy.remote.sorted"; then
  echo "verdict: STOP -- deployed test scripts do not match this tree"
  diff "$OUT/deploy.local.sorted" "$OUT/deploy.remote.sorted" | head -6
  exit 9
fi

fails=0
pass() { printf '  PASS  %s\n' "$1"; }
fail() { printf '  FAIL  %s\n' "$1"; fails=$((fails + 1)); }
info() { printf '  ..    %s\n' "$1"; }

# Runs a command on the board with the torch environment, output to $OUT/<tag>.log
run() {
  tag=$1
  shift
  ssh -F /dev/null -i "$KEY" -o ConnectTimeout=10 "$BOARD" \
    "cd ~ && $REMOTE_ENV && $*" > "$OUT/$tag.log" 2>&1
  rc=$?
  # The driver prints KCD completion chatter on success; strip it so the logs are
  # readable, but keep everything else (a real error must stay visible).
  # 'cannot open' is NOT filtered: it is the loader's only report for a missing
  # _C.so or .lgb, which is exactly what this gate exists to catch.
  grep -vE 'LGGPU_KCD|KERNARG|Error in cpuinfo|pool up|image loaded' \
    "$OUT/$tag.log" > "$OUT/$tag.clean" 2>/dev/null
  return $rc
}

echo "=== 0. board is alive and the GPU accepts a dispatch ==="
if [ -n "${BOARD_STATE_CMD:-}" ]; then
  if sh -c "$BOARD_STATE_CMD" 2>&1 | tee "$OUT/board.log" | grep -q 'median [0-9]'; then
    pass "board_state --gpu printed a median"
  else
    fail "board_state --gpu did not print a median (ACQUIRE_VM? board wedged?)"
    echo "verdict: STOP -- fix the board before running the rest"
    echo "         (see $OUT/board.log; a wrong cwd or key is not a wedged board)"
    exit 3
  fi
else
  if run board_ping "python3 -c 'import torch; a = torch.ones(64, device=\"lggpu\"); b = a + 1; assert float(b.sum()) == 128.0; print(\"liveness OK\")'"; then
    pass "board SSH + lggpu dispatch liveness check passed"
  else
    fail "board SSH or lggpu dispatch liveness check failed"
    echo "verdict: STOP -- check BOARD/KEY and the board state"
    exit 3
  fi
fi

echo "=== 1. bench_ops: three correctness checks (the standing requirement) ==="
run bench_ops python3 bench_ops.py
if grep -q 'correctness: _int_mm equal=True  _weight_int8pack_mm allclose=True  add equal=True' \
     "$OUT/bench_ops.clean"; then
  pass "bench_ops: all three correctness True"
else
  fail "bench_ops: $(grep 'correctness' "$OUT/bench_ops.clean" || echo 'no correctness line')"
  grep 'correctness' "$OUT/bench_ops.clean" || true
fi

echo "=== 2. op_sweep: correctness + rejection contracts (>=56 cases) ==="
run op_sweep python3 op_sweep.py
tail1=$(grep -E '^[0-9]+/[0-9]+ pass' "$OUT/op_sweep.clean" | tail -1)
n_ok=${tail1%%/*}
n_all=$(echo "$tail1" | sed -n 's|^[0-9]*/\([0-9]*\) pass$|\1|p')
if [ -n "$n_ok" ] && [ "$n_ok" = "${n_all:-x}" ] && [ "${n_all:-0}" -ge 56 ]; then
  pass "op_sweep: $tail1"
else
  fail "op_sweep: ${tail1:-no summary line} (want all passing, at least 56 cases)"
  grep -E 'FAIL|EXCEPTION' "$OUT/op_sweep.clean" | head -5
fi

echo "=== 3. gemv_bench: five fixed shapes, device time and stream rate ==="
run gemv_bench python3 gemv_bench.py
nlines=$(grep -cE '^1x' "$OUT/gemv_bench.clean")
# The device arm must stay fast in ABSOLUTE terms.  The old check was
# "dev faster than cpu", which stopped being a device check when
# _weight_int8pack_mm gained an LSX fast path on the CPU side (Step 1B, 4.1-5.8x
# on this op): the CPU baseline dropped from 0.317 to 0.076 ms at 1x1024x1024
# while dev stayed at 0.119-0.120 ms, so the ratio fell below 1.0 with no device
# regression at all.  Two shapes where a dispatch is under 0.3 ms are dominated by
# the fixed submit cost, so they cannot beat a 0.076 ms CPU call; the bound below
# keeps them honest instead.
nfast=$(grep -E '^1x' "$OUT/gemv_bench.clean" | sed -n 's/.*ratio= *\([0-9.]*\)x.*/\1/p' \
        | awk '$1 >= 1.0' | wc -l)
nbound=$(grep -E '^1x' "$OUT/gemv_bench.clean" \
        | sed -n 's/^\(\S*\) *dev= *\([0-9.]*\) ms.*ratio= *\([0-9.]*\)x.*dev_stream= *\([0-9.]*\) GB\/s.*/\1 \2 \3 \4/p' \
        | awk '($1=="1x1024x1024" && $2<=0.140 && $4>=8.0) ||
                ($1=="1x1024x4096" && $2<=0.330 && $4>=13.0) ||
                ($1=="1x1536x8960" && $2<=1.000 && $4>=13.5) ||
                ($1=="1x8960x8960" && $2<=5.600 && $4>=14.0) ||
                ($1=="1x8960x8192" && $2<=5.000 && $4>=14.5)' | wc -l)
if [ "$nlines" = "5" ] && [ "$nbound" = "5" ]; then
  pass "gemv_bench: 5/5 shapes inside their dev-time / stream-rate bounds"
  grep -E '^1x' "$OUT/gemv_bench.clean" | sed -n 's/^\(\S*\).*ratio= *\([0-9.]*\)x.*dev_stream= *\([0-9.]*\) GB\/s.*/         \1  \2x  \3 GB\/s/p'
else
  fail "gemv_bench: ${nbound:-0}/${nlines:-0} shapes inside their dev-time / stream-rate bounds"
  grep -E '^1x' "$OUT/gemv_bench.clean" | cut -c1-110
fi

echo "=== 4. mm_bench: fp32 GEMM and Linear within 1e-5 ==="
run mm_bench python3 mm_bench.py
# When CPU BLAS (OpenBLAS FMA) is active, 1024^3 accumulation order differs
# slightly from fgemm32's sequential order (~1.4e-6 rel) instead of 0.0 exact;
# allow exact or rel <= 1e-5, matching the nn.Linear criterion below.
mmexact=$(grep -cE '^ *1024x1024 x1024 .*exact' "$OUT/mm_bench.clean")
mmrel=$(sed -n 's/^ *1024x1024 x1024 .*rel=\([0-9.e+-]*\).*/\1/p' \
        "$OUT/mm_bench.clean" | head -1)
mmok=0
if [ "$mmexact" = "1" ] || awk "BEGIN{exit !(${mmrel:-9} <= 1e-5)}"; then
  mmok=1
fi
linrel=$(sed -n 's/.*nn\.Linear 1024\^3 *[0-9.]* *[0-9.]* *[0-9.]* *rel=\([0-9.e+-]*\).*/\1/p' \
         "$OUT/mm_bench.clean" | head -1)
if [ "$mmok" = "1" ] && awk "BEGIN{exit !(${linrel:-9} <= 1e-5)}"; then
  mmtag=$([ "$mmexact" = "1" ] && echo "bit-exact" || echo "rel=${mmrel}")
  pass "mm_bench: 1024^3 ${mmtag}, nn.Linear rel=${linrel}"
  grep -E 'nn\.Linear|1024x1024 x1024' "$OUT/mm_bench.clean"
else
  fail "mm_bench: exact=$mmexact rel=${mmrel:-none} Linear rel=${linrel:-none}"
  grep -E '1024x1024 x1024|nn\.Linear' "$OUT/mm_bench.clean"
fi

echo "=== 5. decode: 28-layer int8 token, device time in 110-170 ms ==="
run decode python3 decode_step_bench.py 28 shared
line=$(grep 'layer(s) + head' "$OUT/decode.clean" | tail -1)
ms=$(echo "$line" | sed -n 's/.*device= *\([0-9.]*\) ms.*/\1/p')
rt=$(echo "$line" | sed -n 's/.*ratio= *\([0-9.]*\)x.*/\1/p')
# The 110-170 ms device window is the gate.  The ratio against the CPU arm is
# REPORTED, not gated: it is a property of the CPU baseline, not of the device
# path.  It was 4.36x while the CPU arm's _weight_int8pack_mm ran the scalar
# loop; Step 1B gave that op an LSX fast path, the CPU arm fell from 483.7 ms to
# 189.3 ms, and the ratio became 1.71x with device time flat (110.976 -> 110.871
# ms).  A 3.0x floor now demands a 63 ms device step, which the fixed
# per-dispatch submit cost cannot reach; a floor of 1.71x would fail the real
# measurement.  So it is printed for context only.
if awk -v ms="${ms:-0}" 'BEGIN{exit !(ms >= 110 && ms <= 170)}'; then
  pass "decode: ${ms} ms device (${rt}x the CPU, reported)"
else
  fail "decode: ${ms:-none} ms device (want 110-170 ms)"
fi

if [ "$QUICK" = "0" ]; then
  echo "=== 6. soak: 60 decode steps must stay flat (a leak shows here) ==="
  run soak python3 soak_bench.py 60 decode 28
  if grep -q 'FLAT\|grew=+0' "$OUT/soak.clean" && ! grep -q 'LEAK?' "$OUT/soak.clean"; then
    pass "soak: RSS flat"
    grep -E 'grew=' "$OUT/soak.clean"
  else
    fail "soak: RSS grew or the run failed"
    grep -E 'grew=|LEAK|Error' "$OUT/soak.clean" | head -3
  fi

  echo "=== 8. token_bench: the complete step at past=512, eager (150-310 ms) ==="
  # This is the number G7-perf.md 29 tells the world (weights + attention + everything,
  # with a pre-allocated KV cache written in place).  Gating it keeps the published
  # figure honest: the weights-only number is checked by check 5, and the attention
  # share is the difference of two measurements inside this one run.
  # Lower bound widened 220 -> 150 ms after zero-copy UMA bmm cut past=512 to ~193 ms.
  run token512 python3 token_bench.py 512 eager
  tfull=$(sed -n 's/^  full step *\([0-9.]*\) ms.*/\1/p' "$OUT/token512.clean" | head -1)
  tatt=$(sed -n 's/^  attention *\([0-9.]*\) ms.*/\1/p' "$OUT/token512.clean" | head -1)
  if awk "BEGIN{exit !(${tfull:-0} >= 150 && ${tfull:-0} <= 310)}"; then
    pass "token_bench past=512: full ${tfull} ms (attention ${tatt} ms)"
  else
    fail "token_bench past=512: full=${tfull:-none} ms (want 150-310)"
    grep -E 'full step|attention ' "$OUT/token512.clean" | head -3
  fi

  echo "=== 9. real model: the ~2.9 GiB wall must not be crossed (0 pack failures, lm_head < 25 ms) ==="
  # G7-perf.md 44 / G8 / G13: with VRAM weight pool + v12 16-byte int4 GEMV active by
  # default, the 1472 MiB packed weights live in BIOS 2 GB VRAM instead of GTT and
  # lm_head streams at ~15.5-16.2 GB/s (~15 ms).
  run memwall "RH_EMBED_HOST=1 RH_PROF=1 python3 run_hf_like.py lggpu"
  nfail=$(grep -c 'TORCH_BO alloc failed' "$OUT/memwall.clean" 2>/dev/null || true)
  lhead=$(sed -n 's/^ *lm_head *\([0-9.]*\) ms.*/\1/p' "$OUT/memwall.clean" | head -1)
  fp=$(sed -n 's/.*complete_footprint=\([0-9]*\) MiB.*/\1/p' "$OUT/memwall.clean" | head -1)
  if [ "${nfail:-1}" = "0" ] && awk "BEGIN{exit !(${lhead:-999} > 0 && ${lhead:-999} < 25)}"; then
    pass "real model: no pack failures, lm_head ${lhead} ms (GTT peak ${fp:-?} MiB)"
  else
    fail "real model: ${nfail:-?} pack allocation failure(s), lm_head=${lhead:-none} ms (want 0 and <25; GTT peak ${fp:-?} MiB)"
    grep -E 'TORCH_BO alloc failed|lm_head|complete_footprint' "$OUT/memwall.clean" | head -4
  fi
  if [ "${LGGPU_GATE_SELFTEST:-0}" = "1" ]; then
    # Proves the check above can FAIL on GTT: disabling VRAM (LGGPU_TORCH_GEMV_VRAM=0)
    # plus 64 MiB of extra device memory pushes GTT over the ~2.9 GiB wall (G7-perf.md 44.1).
    echo "=== 9b. selftest: GTT-only + 64 MiB device pad MUST trip the wall ==="
    run memwall_bad "LGGPU_TORCH_GEMV_VRAM=0 RH_EMBED_HOST=1 RH_PROF=1 RH_PAD_MB=64 python3 run_hf_like.py lggpu"
    nbad=$(grep -c 'TORCH_BO alloc failed' "$OUT/memwall_bad.clean" 2>/dev/null || true)
    lbad=$(sed -n 's/^ *lm_head *\([0-9.]*\) ms.*/\1/p' "$OUT/memwall_bad.clean" | head -1)
    if [ "${nbad:-0}" != "0" ] && awk "BEGIN{exit !(${lbad:-0} > 40)}"; then
      pass "selftest: +64 MiB tripped it (${nbad} failure(s), lm_head ${lbad} ms)"
    else
      fail "selftest: +64 MiB did NOT trip the wall (${nbad:-?} failures, lm_head=${lbad:-none}) -- check 9 is not measuring what it claims"
    fi
  fi

  echo "=== 7. attn_bench: attention pricing (reported, not gated) ==="
  run attn python3 attn_bench.py
  grep -E 'whole block|past ' "$OUT/attn.clean" | sed 's/^/         /'
  info "attention is priced, not gated: it has no device kernel yet (G7-perf.md 24)"
fi

echo
if [ "$fails" = "0" ]; then
  echo "torch_gate: PASS  (carrier LG200; every default path as documented)"
  exit 0
fi
echo "torch_gate: FAIL $fails check(s); logs in $OUT/"
exit 1
