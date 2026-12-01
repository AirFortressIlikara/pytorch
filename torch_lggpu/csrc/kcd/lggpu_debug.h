/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * Debug instrumentation switch: LGGPU_DIAG.
 *
 * WHY THIS EXISTS
 *   The bring-up backend carries per-event instrumentation (register
 *   allocation traces, BO bookkeeping, per-block control-flow dumps).  It is
 *   indispensable when an output does not match expectations and dead weight
 *   when it does: an unconditional fprintf on a hot path is a write syscall per
 *   event and a stalled terminal when stderr is a slow tty.
 *
 *   So the instrumentation is OFF unless the environment asks for it:
 *
 *       LGGPU_DIAG=1 clinfo
 *
 *   Presence of the variable enables it (same convention as LGGPU_DUMP_NIR and
 *   the other LGGPU_* switches in this driver).
 *
 * WHAT IS *NOT* BEHIND THIS SWITCH
 *   Refusals ("compute shader ... refused", "refusing to launch"), failures
 *   ("... failed", "fence wait FAILED") and the SILENT-compile-failure
 * backtrace stay unconditional on purpose: this backend's contract is that a
 * refusal reaches the caller's stderr and a degraded mapping cannot pass for a
 * good one.  Debug noise is optional; bad news is not.
 */

#ifndef LGGPU_DEBUG_H
#define LGGPU_DEBUG_H

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>

/* Cached: the hot call sites are per-instruction and getenv is not free.
 * The value is read once per process; flipping the variable mid-run is not
 * supported (nothing in the tooling needs it). */
/* Per-dispatch witnesses: the patched code hash, the kernarg hash and the
 * completion record are the evidence that the CP fetched and executed exactly
 * this stream, so they stay on by default -- an acceptance run has to be able
 * to show what it executed. They cost three unconditional writes and two hashes
 * (one over the code BO, one over local memory) per dispatch, which a run that
 * only needs the caller's own verified result does not have to pay: every CTS
 * case checks its result buffers. LGGPU_KCD_WITNESS=0 turns them off; anything
 * else, including the variable being unset, keeps them. Failure and refusal
 * diagnostics are not part of this switch.
 */
static inline bool lggpu_kcd_witness_enabled(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* value = getenv("LGGPU_KCD_WITNESS");
    cached = !(value && value[0] == '0' && value[1] == '\0');
  }
  return cached != 0;
}

static inline bool lggpu_debug_enabled(void) {
  static int enabled = -1;

  if (enabled < 0)
    enabled = getenv("LGGPU_DIAG") != NULL;
  return enabled != 0;
}

/* printf-to-stderr with the caller's own format kept verbatim, so existing log
 * parsers keep working when the instrumentation is switched on. */
#define lggpu_diag_printf(...)      \
  do {                              \
    if (lggpu_debug_enabled())      \
      fprintf(stderr, __VA_ARGS__); \
  } while (0)

#endif /* LGGPU_DEBUG_H */
