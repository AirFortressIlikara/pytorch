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
 * this stream. They are OPT-IN (LGGPU_KCD_WITNESS=1) because they also force
 * the slow kernarg path -- fast_karg is refused while the witness is on, so a
 * default-on witness cost every dispatch an 8 KiB memset plus a 32 KiB local
 * hash and a line on stderr.  An acceptance run sets the variable and gets the
 * evidence back.  Failure and refusal diagnostics are not part of this switch.
 */
static inline bool lggpu_kcd_witness_enabled(void) {
  static int cached = -1;
  if (cached < 0) {
    const char* value = getenv("LGGPU_KCD_WITNESS");
    /* WITNESS_ALL asks for the unsampled stream, so it implies the witness. */
    cached = (value && value[0] == '1' && value[1] == '\0') ||
        getenv("LGGPU_KCD_WITNESS_ALL") != NULL;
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
