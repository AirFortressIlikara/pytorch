/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * lggpu_kcd_launch.c -- pure glue: a Mesa-compiled program becomes a KCD
 * dispatch.
 */
#include "lggpu_kcd_launch.h"
#include "lggpu_debug.h"
#include "lggpu_kcd.h"

#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include "util/os_time.h"
#include "util/simple_mtx.h"

#define KD_VA 0x700000000ull
#define KARG_VA LGGPU_KCD_KARG_VA
/* Second kernarg slot.  A chunked dispatch can only overlap the next chunk's
 * submit with the current chunk's execution if the arguments live somewhere the
 * next fill does not overwrite, and the kernel reads them through a fixed VA
 * that the packet names, so the slot is a second BO at its own VA rather than a
 * second offset. The slots are only reachable through
 * lggpu_kcd_launch_set_slot/submit/wait (work/gemv-async-submit-design.md). */
/* 0x727000000 was the first choice for both and is WRONG: it is kConvWPoolVa,
 * the int8 conv weight pool, which maps up to 144 MiB from there
 * (lggpu_kcd_internal.h:156).  A session that ran a conv node and a two-slot
 * GEMV would have asked the driver to map an occupied VA -- the failure mode
 * the VA map (work/lggpu-va-map.md §2) exists to prevent. Slot 1 lives inside
 * the launcher's own 0x7000_0000 block instead: KD 0x700000000, KARG0
 * 0x700010000 (+8 KiB), OUT 0x700030000, scratch 0x700040000 (+128 KiB),
 * completion 0 0x700060000 (+4 KiB), and the two new windows above them.
 *
 * Both windows are a MiB apart, and that is not cosmetic: the first attempt put
 * the completion page at KARG2_VA + 0x2000 and the allocation was refused
 * (`gemv launch rc=-6` on the first node, then g_failed turned every later node
 * into `exit 17` and the step went 580 -> 6399 ms).  The kernarg BO is 8 KiB
 * but the kernel tracks mappings at 64 KiB granularity, so a neighbour inside
 * the same 64 KiB block is not free; one MiB of separation removes the
 * question. */
#define KARG2_VA 0x700080000ull
/* Second completion page, one per kernarg slot. */
#define SIG2_VA 0x700090000ull
/* 8-slot async command ring pools in the launcher's 0x7001_0000..0x7003_FFFF
 * range (64 KiB each, 1 MiB apart per 64 KiB mapping granularity rule). Slots
 * 0..1 stay at their original fixed VAs (KARG_VA/SIG_VA/KD_VA and
 * KARG2_VA/SIG2_VA/KD_RING+0x1000); slots 2..7 slice KARG_RING_VA (8 KiB/slot),
 * SIG_RING_VA (4 KiB/slot), KD_RING_VA (4 KiB/slot). */
#define KARG_RING_VA 0x700100000ull
#define SIG_RING_VA 0x700200000ull
#define KD_RING_VA 0x700300000ull
/* Append-only until circular pointer units are independently established.
 * A separate VA keeps the larger allocation clear of scratch/signals. The
 * previous 64 KiB allocation exhausted after 455 direct launches, before a
 * complete ordinary BabelStream run. Exhaustion must still fail explicitly. */
#define RING_VA 0x760000000ull
/* Per-work-item private frames: 32 lanes * 4096 bytes, written by the native
 * compiler's alloca rewrite. Uninitialized by contract, cleared once at map. */
#define PRIVATE_VA 0x770000000ull
#define PRIVATE_BYTES (32ull * 4096ull)
#define SM_VA 0x740000000ull
#define SM_BYTES (16ull * 1024ull * 1024ull)
/* The ring is append-only until the launch unit's wrap protocol is measured.
 * Each synchronous dispatch appends about 140 bytes, so 1 MiB served ~7,400
 * dispatches and the longer CTS suites (hiloeo and friends) exhausted it,
 * which then latched the whole unit as failed. 64 MiB keeps the same contract
 * with roughly 466,000 dispatches (hiloeo alone needs more than 58,000); a
 * longer run still fails loudly at ENOSPC. */
#define RING_BYTES (64 * 1024 * 1024)
#define OUT_VA 0x700030000ull
/* Direct-stream objects.  SCRATCH_VA/BYTES are
 * the vendor's scratch shape: 128 KiB of private VRAM that the stream declares
 * with bit 63 set (journal §170.3). */
#define SCRATCH_VA 0x700040000ull
#define SCRATCH_BYTES 0x20000ull
#define SIG_VA 0x700060000ull
#define SIG_BYTES 4096ull
/* The agent-owned words have no driver-side source yet: they are fields of the
 * vendor's AQL queue object, and these are its captured values (journal §170.3,
 * §171).  They are inputs, not derivations -- keep them named and together. */
#define AGENT_CFG0 0x00010000u
#define AGENT_CFG1 0x00020000u
#define AGENT_SCRATCH_FLAGS 0x00ca4facu
#define AGENT_DESC_FLAGS 0x00000facu
#define AGENT_90 5u

/* Between polls of the CP's read pointer: the compute thread must not spin.
 *
 * The interval is ALSO the timing floor of every KCD measurement.  The launch
 * returns at the first poll that sees the fetch, so a 1 ms sleep quantises the
 * completion of anything the CP fetches faster than that.  Measured
 * 2026-09-28: a warmed-up launch reports done_ms ~1.24 ms, and a kernel with
 * 32768 instructions is indistinguishable from one with 8 because both finish
 * inside the first sleep (journal section 194).
 *
 * LGGPU_KCD_POLL_US lowers the interval FOR MEASUREMENT ONLY; the default is
 * unchanged.  Polling this ring is a busy-wait on a shared read pointer, so the
 * long interval is the right default.  The spin COUNT follows the interval
 * (see launch_poll_spins): the caller's ~2 s bound is one decision, and
 * lowering the sleep without raising the count would turn a merely slow fetch
 * into a spurious -ETIMEDOUT. */
#define LGGPU_KCD_POLL_US_DEFAULT 1000u
#define LGGPU_KCD_POLL_BUDGET_US 2000000ull

static unsigned launch_poll_us(void) {
  static long cached = -1;

  if (cached < 0) {
    const char* s = getenv("LGGPU_KCD_POLL_US");
    char* end = NULL;
    long v = (s && *s) ? strtol(s, &end, 10) : 0;

    cached = (s && *s && end && *end == '\0' && v >= 1 && v <= 1000000)
        ? v
        : (long)LGGPU_KCD_POLL_US_DEFAULT;
  }
  return (unsigned)cached;
}

static unsigned launch_poll_spins(void) {
  unsigned long long spins = LGGPU_KCD_POLL_BUDGET_US / launch_poll_us();

  if (spins < 1)
    spins = 1;
  if (spins > 2000000)
    spins = 2000000;
  return (unsigned)spins;
}

static void launch_pause(void) {
  unsigned us = launch_poll_us();
  struct timespec ts = {us / 1000000u, (long)(us % 1000000u) * 1000L};

  nanosleep(&ts, NULL);
}

static struct lggpu_kcd_device g_dev;
static struct lggpu_kcd_queue g_q;
static struct lggpu_kcd_bo g_kd_bo, g_karg_bo, g_ring_bo;
/* Multi-slot kernarg/.kd/completion buffers for the 8-slot async ring. */
static struct lggpu_kcd_bo g_karg_bo2, g_karg_ring_bo, g_kd_ring_bo;
static unsigned g_karg_slot;
/* Set by lggpu_kcd_launch_submit(): fill and submit, leave the completion to
 * the caller's later wait. */
static int g_skip_wait;

static struct lggpu_kcd_bo g_sm_bo, g_local_bo, g_private_bo;
static struct lggpu_kcd_bo g_scratch_bo, g_sig_bo, g_sig_bo2, g_sig_ring_bo;

static void* karg_cpu_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return g_karg_bo.cpu;
  if (s == 1u)
    return g_karg_bo2.cpu;
  return g_karg_ring_bo.cpu ? (uint8_t*)g_karg_ring_bo.cpu + s * 8192u : NULL;
}

static uint64_t karg_va_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return KARG_VA;
  if (s == 1u)
    return KARG2_VA;
  return KARG_RING_VA + (uint64_t)s * 8192ull;
}

static void* sig_cpu_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return g_sig_bo.cpu;
  if (s == 1u)
    return g_sig_bo2.cpu;
  return g_sig_ring_bo.cpu ? (uint8_t*)g_sig_ring_bo.cpu + s * 4096u : NULL;
}

static uint64_t sig_va_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return SIG_VA;
  if (s == 1u)
    return SIG2_VA;
  return SIG_RING_VA + (uint64_t)s * 4096ull;
}

static void* kd_cpu_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return g_kd_bo.cpu;
  return g_kd_ring_bo.cpu ? (uint8_t*)g_kd_ring_bo.cpu + s * 4096u : NULL;
}

static uint64_t kd_va_slot(unsigned s) {
  s %= LGGPU_KCD_RING_SLOTS;
  if (s == 0u)
    return KD_VA;
  return KD_RING_VA + (uint64_t)s * 4096ull;
}

static int g_ready, g_failed;
static simple_mtx_t g_launch_mutex = SIMPLE_MTX_INITIALIZER;
static _Atomic uint64_t g_completed_seq;
static int g_vm_ready, g_vm_fd = -1;
/* One completion state entry per async ring slot. */
static volatile uint64_t* g_completion[LGGPU_KCD_RING_SLOTS];
static int64_t g_armed_ns[LGGPU_KCD_RING_SLOTS];
static uint64_t g_last_seq;
/* How long the most recent submission occupied the device: armed -> the word
 * the shader writes when the last work-group retires.  This is the measurement
 * the launch path adapts the group chunk on (see lggpu_opencl_update_chunk):
 * the chunk has to be large enough to amortise the submit round trip and small
 * enough that one submission cannot reach the KCD's completion deadline. */
static _Atomic int64_t g_last_runtime_ns;

/* COMPLETION PROBE (journal 259): what does a SUCCESSFUL dispatch write into
 * the completion page, and when?
 *
 * Journal section 16.2 established that the vendor's completion signal is a
 * RECORD, not a flag: at the vendor's VA, +0x08/+0x10/+0x18 held values while
 * another signal page was still all zero because that dispatch was still in
 * flight.  Our own SIG page was all zero after a dispatch that never completed,
 * which says "not finished" but does NOT yet say which word a finished dispatch
 * writes -- and a user fence that polls the wrong word would never signal.
 *
 * So: dump the page, and (only with LGGPU_KCD_COMPLETION_PROBE=1) re-arm it and
 * wait for it, reporting the first word that changes and how long it took.
 * Pure reads of our own mapped GTT page; nothing is submitted here. */
static int launch_completion_probe(void) {
  static long cached = -1;

  if (cached < 0) {
    const char* s = getenv("LGGPU_KCD_COMPLETION_PROBE");
    char* end = NULL;
    long v = (s && *s) ? strtol(s, &end, 10) : 0;

    cached = (s && *s && end && *end == '\0' && v >= 1 && v <= 1) ? 1 : 0;
  }
  return (int)cached;
}

/* The fence's own knobs.
 *
 * LGGPU_KCD_ARM_VALUE (default 0) is the value the completion word is armed
 * with before the submit.  It exists so the "can this fail?" question has a
 * hardware answer that is BOUNDED: armed at the value the hardware itself
 * writes (0xffffffffffffffff, journal 259), a correct detector must report "did
 * not change" within its bound instead of a change.  The work still runs and
 * the output is still correct, so the control cannot corrupt the device.
 *
 * LGGPU_KCD_FENCE=0 suppresses publishing the user fence; it is only for that
 * control run, because a fence on a word that will never change would block
 * clFinish by design. */
static uint64_t launch_arm_value(void) {
  static int cached = -1;
  static uint64_t value;

  if (cached < 0) {
    const char* s = getenv("LGGPU_KCD_ARM_VALUE");
    char* end = NULL;
    unsigned long long v = (s && *s) ? strtoull(s, &end, 0) : 0;

    if (s && *s && end && *end == '\0') {
      value = (uint64_t)v;
      cached = 1;
    } else {
      value = 0;
      cached = 0;
    }
  }
  return value;
}

static int launch_fence_enabled(void) {
  static long cached = -1;

  if (cached < 0) {
    const char* s = getenv("LGGPU_KCD_FENCE");
    char* end = NULL;
    long v = (s && *s) ? strtol(s, &end, 10) : 1;

    cached = (s && *s && end && *end == '\0' && v == 0) ? 0 : 1;
  }
  return (int)cached;
}

static void launch_dump_completion(const char* when, int64_t t0) {
  const volatile uint64_t* w = (const volatile uint64_t*)g_sig_bo.cpu;
  unsigned nz = 0;

  if (!g_sig_bo.cpu)
    return;
  const uint64_t armed = launch_arm_value();

  for (unsigned i = 0; i < 8; i++)
    if (w[i] != armed)
      nz++;
  fprintf(
      stderr,
      "lggpu: KCD completion %s (+%lld us, armed 0x%llx, "
      "%u/8 words changed):",
      when,
      (long long)((os_time_get_nano() - t0) / 1000),
      (unsigned long long)armed,
      nz);
  for (unsigned i = 0; i < 8; i++)
    fprintf(stderr, " [%u]=0x%llx", 8 * i, (unsigned long long)w[i]);
  fprintf(stderr, "\n");
  fflush(stderr);
}

int lggpu_kcd_launch_prepare(int drm_fd) {
  if (drm_fd < 0 || g_failed)
    return -EINVAL;
  if (g_vm_ready)
    return g_vm_fd == drm_fd ? 0 : -EBUSY;
  int rc = lggpu_kcd_init(&g_dev, drm_fd);
  if (rc) {
    fprintf(
        stderr,
        "lggpu: KCD ACQUIRE_VM failed on screen fd %d: %d\n",
        drm_fd,
        rc);
    g_failed = 1;
    return rc;
  }
  g_vm_fd = drm_fd;
  g_vm_ready = 1;
  return 0;
}

struct lggpu_kcd_device* lggpu_kcd_launch_device(void) {
  return g_vm_ready ? &g_dev : NULL;
}

/* After a successful lggpu_kcd_launch_run(): the word the caller must wait on
 * for COMPLETION (not for the CP's fetch -- journal 259), the value it was
 * armed with, when it was armed, and the submission sequence.  Returns false
 * when no dispatch has been armed yet. */
/* Which word of the completion page the FENCE watches.  Default 0, which is the
 * word the hardware writes (journal 259).  Any other value is a NEGATIVE
 * CONTROL: the work still completes and word 0 is still written, but the fence
 * is pointed at a word nothing ever writes, so clFinish must report that it did
 * NOT complete.
 *
 * Why a control is needed at all: arming word 0 to "the value the hardware
 * writes" does NOT suppress the change, because that value is not a constant --
 * armed to 0xffffffffffffffff on 2026-09-29 (this boot), the hardware wrote
 * 0xfffffffffffffffe, i.e. all-ones minus one (journal 266).  A guessed
 * constant cannot make the word stand still; a word the hardware never touches
 * can.
 *
 * Only words 1..511 of our own 4 KiB GTT page are addressable here, and this
 * knob only makes the fence READ a word -- it never writes one, so it cannot
 * repeat the whole-page arming that faulted a boot in journal 260.
 */
static unsigned launch_fence_word(void) {
  const char* e = getenv("LGGPU_KCD_FENCE_WORD");
  long v;

  if (!e || !*e)
    return 0;
  v = strtol(e, NULL, 0);
  if (v < 0 || v > 511)
    return 0;
  return (unsigned)v;
}

int lggpu_kcd_launch_completion(
    volatile uint64_t** word,
    uint64_t* before,
    int64_t* armed_ns,
    uint64_t* seq) {
  const unsigned s = g_karg_slot % LGGPU_KCD_RING_SLOTS;
  if (!g_completion[s] || !launch_fence_enabled())
    return false;
  *word = (volatile uint64_t*)sig_cpu_slot(s) + launch_fence_word();
  /* Word 0 has a robust "before" -- the value we armed it to -- so the answer
   * cannot depend on whether the GPU wrote it before this call.  A control word
   * was never armed, so its before is whatever it holds now (and it holds it
   * forever, which is the point). */
  *before = launch_fence_word() == 0 ? launch_arm_value() : **word;
  *armed_ns = g_armed_ns[s];
  *seq = g_last_seq;
  return true;
}

/* Does the firmware write anything back into the hidden geometry block it was
 * given?  The block at H = kernarg_size-16 is the vendor shape (grid at +0,
 * work-group size at +12), and a multi-block dispatch is the only case where a
 * per-wave value could appear there.  The block is CPU-mapped, so the answer is
 * one readback after completion:
 * loonggpu-re/journal/lg200/lacm-vs-native-20261101.md §70. Probe only -- it
 * prints, it does not change the launch. */
static void launch_dump_hidden(const char* when, uint32_t H) {
  const char* env = getenv("LGGPU_KCD_KARG_DUMP");
  const uint8_t* base = (const uint8_t*)karg_cpu_slot(g_karg_slot);
  if (!env || env[0] == '0' || !base)
    return;
  const uint8_t* h = base + H;
  fprintf(stderr, "lggpu: hidden block %s (H=%u):", when, H);
  for (unsigned i = 0; i < 116; i += 4) {
    uint32_t word;
    memcpy(&word, h + i, sizeof(word));
    fprintf(stderr, " %u=%08x", i, word);
  }
  fprintf(stderr, "\n");
}

/* Ring consumption is not completion. Word zero is the established GPU end
 * record; never substitute one of the diagnostic control words for it. */
static int launch_wait_slot(unsigned slot) {
  const unsigned s = slot % LGGPU_KCD_RING_SLOTS;
  if (g_failed)
    return -EIO;
  if (!g_completion[s])
    return 0;
  const int64_t deadline = g_armed_ns[s] + INT64_C(30000000000);
  /* Spin before sleeping.  A 50 us sleep between polls is a quantiser: the
   * empty-entry-point floor measured `complete` at 117-119 us, which is two to
   * three of those sleeps, while the CP consumes the same dispatch in 13-36 us
   * (loonggpu-re/journal/lg200/wave-concurrency-20261106.md section 57).  Spin
   * for a bounded budget so short kernels are not rounded up, then fall back to
   * the sleep so a long kernel does not burn a core.  LGGPU_KCD_SPIN_US tunes
   * the budget; 0 restores the old always-sleep behaviour for a bisect. */
  /* -1 = not decided yet, -2 = adaptive (the default), >= 0 = fixed from the
   * environment (0 means always sleep, for a bisect). */
  static int64_t spin_us = -1;
  if (spin_us == -1) {
    const char* env_s = getenv("LGGPU_KCD_SPIN_US");
    char* end = NULL;
    const long v = (env_s && *env_s) ? strtol(env_s, &end, 10) : -1;
    const bool given =
        env_s && *env_s && end && *end == '\0' && v >= 0 && v <= 10000000;
    spin_us = given ? (int64_t)v : -2;
  }
  int64_t effective_spin_us = spin_us;
  if (spin_us == -2) {
    /* Adaptive: a fixed budget either burns a core (too long) or rounds a
     * short kernel up to a 50 us poll (too short).  The previous dispatch's
     * measured runtime is the best predictor available, so spin 1.5x of it,
     * never less than the old 2 ms floor. */
    const int64_t last_ns =
        atomic_load_explicit(&g_last_runtime_ns, memory_order_relaxed);
    effective_spin_us = last_ns > 0 ? (last_ns / 1000) * 3 / 2 : 2000;
    if (effective_spin_us < 2000)
      effective_spin_us = 2000;
    if (effective_spin_us > 20000000)
      effective_spin_us = 20000000;
  }
  const int64_t spin_until = g_armed_ns[s] + effective_spin_us * INT64_C(1000);
  /* Two clock reads per poll was measured at 29.1% of this loop's cycles
   * (perf record -F 3000 on the torch add loop: __vdso_clock_gettime 24.15%,
   * clock_gettime@@GLIBC 3.44%, clock_gettime@plt 1.51%, against 2.04% in
   * launch_wait_slot itself), so it was cut to one read per 64 polls --
   * and the WALL TIME DID NOT MOVE (add 0.0662 -> 0.0671 ms/op, cycles/op
   * 193k -> 195k, instructions +47%).  The wait is bounded by the uncached
   * reads of the completion word, not by the clock; the old shape is kept
   * because the cheaper one buys nothing and spends instructions
   * (work/gate0/G7-perf.md section 3). */
  while (*g_completion[s] == launch_arm_value()) {
    if (os_time_get_nano() >= deadline) {
      g_failed = 1;
      fprintf(
          stderr,
          "lggpu: GPU completion timed out; reusable storage remains locked out\n");
      return -ETIMEDOUT;
    }
    if (os_time_get_nano() >= spin_until)
      os_time_sleep(50);
  }
  // Order observation of the GPU's end record before CPU reuse of its data.
  atomic_thread_fence(memory_order_seq_cst);
  atomic_store_explicit(&g_completed_seq, g_last_seq, memory_order_release);
  atomic_store_explicit(
      &g_last_runtime_ns,
      os_time_get_nano() - g_armed_ns[s],
      memory_order_release);
  return 0;
}

static int launch_wait_complete(void) {
  return launch_wait_slot(g_karg_slot);
}

int lggpu_kcd_launch_acquire(void) {
  simple_mtx_lock(&g_launch_mutex);
  int rc = launch_wait_complete();
  if (rc)
    simple_mtx_unlock(&g_launch_mutex);
  return rc;
}

void lggpu_kcd_launch_release(void) {
  simple_mtx_unlock(&g_launch_mutex);
}

/* Which kernarg slot the next lggpu_kcd_launch_run/submit fills.  0 is the
 * original buffer at KARG_VA and stays the default, so a caller that never
 * touches this keeps today's behaviour byte for byte.  1 is the second buffer
 * at KARG2_VA; it exists so a chunked dispatch can write the next chunk's
 * arguments while the previous chunk is still in flight.  The caller owns the
 * protocol: it must not reuse a slot until the dispatch that used it has
 * retired, which on one in-order queue means waiting for the completion armed
 * after that submit (work/gemv-async-submit-design.md). */
void lggpu_kcd_launch_set_slot(unsigned slot) {
  g_karg_slot = slot % LGGPU_KCD_RING_SLOTS;
}

/* Fill the selected kernarg slot and submit, WITHOUT waiting for completion.
 * Returns the same codes as lggpu_kcd_launch_run for the fill/submit half; the
 * completion half belongs to lggpu_kcd_launch_wait(). */
int lggpu_kcd_launch_submit(const struct lggpu_kcd_launch_spec* s) {
  g_skip_wait = 1;
  const int rc = lggpu_kcd_launch_run(s);
  g_skip_wait = 0;
  return rc;
}

/* Wait for the most recently submitted dispatch, i.e. the one armed on the
 * current slot.  In-order retirement on the single queue makes it a barrier for
 * every earlier submit as well.  Must be called between acquire() and
 * release(), like a submission. */
int lggpu_kcd_launch_wait(void) {
  return launch_wait_complete();
}

/* Wait for the dispatch that was submitted through the given slot.  This is
 * what a two-slot caller needs before it refills that slot: waiting on the slot
 * that is about to be reused lets the other slot's dispatch keep running, which
 * a single "wait for the last submit" cannot express. */
int lggpu_kcd_launch_wait_slot(unsigned slot) {
  return launch_wait_slot(slot);
}

bool lggpu_kcd_async_mode(void) {
  static int cached = -1;
  if (cached < 0)
    cached = getenv("LGGPU_KCD_ASYNC") != NULL;
  return cached != 0;
}

/* Raw submissions carry a stream we did not build, so their kernargs are not in
 * our argument pages and cannot be scanned.  Count them and let the caller fall
 * back to "assume everything is in flight" until the next full sync. */
static unsigned long g_raw_submits;

int lggpu_kcd_launch_bo_in_flight(uint64_t lo, uint64_t hi) {
  if (g_raw_submits != 0ul)
    return 1;
  if (hi <= lo)
    hi = lo + 1u;
  const uint64_t armed = launch_arm_value();
  for (unsigned s = 0; s < LGGPU_KCD_RING_SLOTS; ++s) {
    volatile uint64_t* c = g_completion[s];
    if (c == NULL)
      continue;
    /* Acquire load: a slot whose word left the arm value has retired. */
    if (__atomic_load_n(c, __ATOMIC_ACQUIRE) != armed)
      continue;
    const uint8_t* base = (const uint8_t*)karg_cpu_slot(s);
    if (base == NULL)
      continue;
    /* ABI contract: every 64-bit pointer argument in a kernarg block is 8-byte
     * aligned, so an 8-byte stride visits all of them.  A kernel that packed a
     * VA at off % 8 == 4 would be missed here and its BO would be freed while
     * still in flight; if that ever happens this scan has to become byte-wise
     * (or be replaced by recording the pointers at submit time). */
    for (unsigned off = 0; off + 8u <= 8192u; off += 8u) {
      uint64_t v;
      memcpy(&v, base + off, sizeof v);
      if (v >= lo && v < hi)
        return 1;
    }
  }
  return 0;
}

int lggpu_kcd_launch_sync(void) {
  if (g_failed)
    return -EIO;
  int rc = 0;
  /* Every slot that still shows the arm value has work in flight; waiting only
   * g_karg_slot would miss a two-slot caller whose last submit was elsewhere.
   */
  for (unsigned s = 0; s < LGGPU_KCD_RING_SLOTS; ++s) {
    if (!g_completion[s])
      continue;
    /* Acquire load: the GPU's stores must not be reordered after this check. */
    if (__atomic_load_n(g_completion[s], __ATOMIC_ACQUIRE) !=
        launch_arm_value())
      continue; /* already retired: do not re-stamp the runtime */
    rc = launch_wait_slot(s);
    if (rc)
      return rc;
  }
  /* Even when everything had already retired, order the GPU's writes before
   * the caller's host reads on a weakly ordered machine. */
  atomic_thread_fence(memory_order_seq_cst);
  /* Nothing we know how to track can still be reading a BO after this. */
  g_raw_submits = 0;
  return 0;
}

int64_t lggpu_kcd_last_runtime_ns(void) {
  return atomic_load_explicit(&g_last_runtime_ns, memory_order_acquire);
}

/* The completion-signal page, for timing work.
 *
 * The firmware writes four free-running 64-bit counters into it at +0x20
 * (enqueue), +0x30 (wave start), +0x38 (wave end) and +0x28 (retire); the
 * window +0x38 - +0x30 is the kernel's execution. That was located on the DRM
 * path by another project and reproduced here on the KCD path: a 1024-cubed
 * dispatch of the delivered ls8 kernel reads 13568837 ticks for the window,
 * i.e. 18.1 ms at the calibrated 1.333 ns/tick, against a 17.57 ms wall
 * reading, and the ordering +0x20 <= +0x30 <= +0x38 <= +0x28 holds with the
 * same fixed 2081-tick gap between enqueue and wave start (journal 974).
 *
 * Pointer is valid only while the launch client holds the device: call it
 * between lggpu_kcd_launch_acquire and lggpu_kcd_launch_release.
 */
const volatile uint64_t* lggpu_kcd_launch_signal_cpu(void) {
  return g_sig_bo.cpu ? (const volatile uint64_t*)g_sig_bo.cpu : NULL;
}

bool lggpu_kcd_primary_complete(const volatile uint64_t* word, uint64_t seq) {
  // Old fence objects must stay complete when the same word is rearmed for a
  // later dispatch. Diagnostic nonzero fence-word probes keep their behavior.
  return seq && word == (const volatile uint64_t*)g_sig_bo.cpu &&
      seq <= atomic_load_explicit(&g_completed_seq, memory_order_acquire);
}

/* Bring the device up: map the fixed-VA BOs and create the one compute queue.
 *
 * This is split out of lggpu_kcd_launch_run so a caller can pay it at session
 * creation instead of inside its first inference call.  The 250 ms settling
 * interval below is unavoidable -- the kernel's restore worker can evict a
 * queue created before it runs -- and it alone put the first call over the
 * 100 ms budget.
 *
 * Precondition: every DRM mapping this process will make is already done (see
 * the race note), which is why the caller, not launch_run, decides when to call
 * this.
 */
int lggpu_kcd_launch_prime(void) {
  if (g_ready)
    return 0;
  if (g_failed)
    return -1;
  /* Screen creation already acquired this VM while its VA tree was empty.
   * loonggpu_vm_make_compute rejects conversion after the first BO map. */
  if (lggpu_kcd_alloc_map(&g_dev, &g_kd_bo, KD_VA, 4096) ||
      lggpu_kcd_alloc_map(&g_dev, &g_karg_bo, KARG_VA, 8192) ||
      lggpu_kcd_alloc_map(&g_dev, &g_karg_bo2, KARG2_VA, 8192) ||
      lggpu_kcd_alloc_map(&g_dev, &g_karg_ring_bo, KARG_RING_VA, 65536) ||
      lggpu_kcd_alloc_map(&g_dev, &g_kd_ring_bo, KD_RING_VA, 65536) ||
      lggpu_kcd_alloc_map(
          &g_dev, &g_local_bo, LGGPU_KCD_LOCAL_VA, LGGPU_KCD_LOCAL_BYTES) ||
      lggpu_kcd_alloc_map(&g_dev, &g_private_bo, PRIVATE_VA, PRIVATE_BYTES) ||
      lggpu_kcd_alloc_map(&g_dev, &g_ring_bo, RING_VA, RING_BYTES + 4096)) {
    g_failed = 1;
    return -3;
  }
  memset(g_kd_bo.cpu, 0, 4096);
  memset(g_karg_bo.cpu, 0, 8192);
  memset(g_karg_bo2.cpu, 0, 8192);
  memset(g_karg_ring_bo.cpu, 0, 65536);
  memset(g_kd_ring_bo.cpu, 0, 65536);
  /* DRM BO mapping can evict this process's compute queues. The shipped
   * kernel schedules restore_process_worker after PROCESS_RESTORE_TIME_MS
   * (100 ms). A queue created before that worker runs gets an inactive
   * MQD, which the later restore does not rebuild. The native runtime made
   * this old race reproducible: CREATE_QUEUE logged evicted=1/type=0 and
   * the completion record never changed. Wait after the LAST DRM mapping,
   * before creating the only queue. Do not UPDATE_QUEUE or resubmit a
   * timed-out dispatch; neither has a proven safe recovery contract.
   * This bounded settling interval is not a completion witness: the
   * existing completion timeout and post-run health gate remain required.
   */
  os_time_sleep(250000);
  if (lggpu_kcd_create_queue(
          &g_dev,
          &g_q,
          RING_VA,
          g_ring_bo.cpu,
          RING_BYTES,
          (char*)g_ring_bo.cpu + RING_BYTES,
          (char*)g_ring_bo.cpu + RING_BYTES + 4)) {
    g_failed = 1;
    return -3;
  }
  if (getenv("LGGPU_SM_PUBLISH")) {
    /* journal 450: 16 MiB sm window at a free VA (KD/RING live at 0x7000...).
     */
    if (lggpu_kcd_alloc_map(&g_dev, &g_sm_bo, SM_VA, SM_BYTES)) {
      g_failed = 1;
      return -3;
    }
    fprintf(
        stderr,
        "lggpu: SM_WINDOW va=0x%llx bytes=%llu\n",
        (unsigned long long)SM_VA,
        (unsigned long long)SM_BYTES);
  }
  g_ready = 1;
  return 0;
}

int lggpu_kcd_launch_run(const struct lggpu_kcd_launch_spec* s) {
  /* The hidden geometry occupies 18 bytes starting at H.  For a user blob
   * of at least 16 bytes, H=size-16, so the last two bytes extend beyond the
   * supplied blob.  Reject before touching /dev/kcd or the 8 KiB arg
   * allocation. */
  /* The vendor's fp32 dispatch is two-dimensional (AQL grid 4096 x 16), and
   * this check forbids any grid dimension above 1, which is why a 2-D dispatch
   * came back as EINVAL.  ORT_LGGPU_KCD_ALLOW_2D relaxes only that clause so
   * the vendor geometry can be reproduced; everything else is still validated
   * (journal 646). */
  const char* allow2d = getenv("ORT_LGGPU_KCD_ALLOW_2D");
  const int relax2d = (allow2d != NULL && allow2d[0] != '\0');
  if (!s || (s->kernarg_size && !s->kernarg) ||
      s->kernarg_size > LGGPU_KCD_KI_COPY_OFF - 2u ||
      s->ki_zext_count > LGGPU_KCD_MAX_KI_SLOTS ||
      s->local_bytes > LGGPU_KCD_LOCAL_BYTES || !s->grid[0] || !s->wg[0] ||
      s->wg[0] > UINT16_MAX || s->wg[1] != 1 || s->wg[2] != 1 ||
      (!relax2d && (s->grid[1] != 1 || s->grid[2] != 1)))
    return -EINVAL;
  if (g_failed)
    return -1;
  if (!g_vm_ready || g_vm_fd != s->drm_fd)
    return -EINVAL;
  /* One observation point for every launcher: what this client was handed.
     Diffing two callers means diffing this line, not guessing. */
  if (getenv("LGGPU_KCD_SPEC_DUMP")) {
    fprintf(
        stderr,
        "lggpu: SPEC prog=0x%llx sgpr=%u vgpr=%u priv=%u lds=%u local=%u ksz=%u "
        "grid=%u,%u,%u wg=%u,%u,%u kizext=%u\n",
        (unsigned long long)s->prog_va,
        s->sgpr,
        s->vgpr,
        s->priv,
        s->lds,
        s->local_bytes,
        s->kernarg_size,
        s->grid[0],
        s->grid[1],
        s->grid[2],
        s->wg[0],
        s->wg[1],
        s->wg[2],
        s->ki_zext_count);
  }
  if (!g_ready) {
    const int rc = lggpu_kcd_launch_prime();
    if (rc)
      return rc;
  }
  const bool fast_karg = s->skip_sm_zero != 0 && s->ki_zext_count == 0 &&
      !lggpu_kcd_witness_enabled() &&
      getenv("LGGPU_KCD_FULL_KARG_ZERO") == NULL;
  uint8_t* karg_cpu = (uint8_t*)karg_cpu_slot(g_karg_slot);
  uint32_t ksz = s->kernarg_size;
  /* Fill padding and unused storage as guards. The completion wait and
   * outer launch mutex keep previous groups from accessing this reset. */
  if (s->local_bytes)
    memset(g_local_bo.cpu, 0xa5, LGGPU_KCD_LOCAL_BYTES);
  /* Zero slot kernarg once on allocation; fast_karg dispatches overwrite
   * [0..ksz+2) and [LGGPU_KCD_KI_COPY_OFF..+ksz), skipping the full 8 KiB
   * memset. */
  if (!fast_karg) {
    memset(karg_cpu, 0, 8192);
  } else if (ksz < 8192u) {
    uint32_t clr_end = (ksz + 32u) & ~15u;
    if (clr_end > 8192u)
      clr_end = 8192u;
    if (clr_end > ksz)
      memset(karg_cpu + ksz, 0, clr_end - ksz);
  }
  if (ksz)
    memcpy(karg_cpu, s->kernarg, ksz);
  /* LGGPU_KCD_KARG_SRC_DUMP=1 prints what the caller handed over, before
   * anything is copied or overwritten.  2026-11-10: a benchmark kernel that
   * declares one pointer argument read neither 0x700010000 nor 0x700010800 as
   * the value the probe says it wrote (journal 988).  Everything on the
   * assembly side had been checked against known constants by then, so the
   * question is whether the blob arriving here is the one the probe built --
   * this answers that, and nothing else does.
   */
  if (getenv("LGGPU_KCD_KARG_SRC_DUMP")) {
    const uint8_t* src = (const uint8_t*)s->kernarg;
    fprintf(stderr, "lggpu: KARG_SRC ksz=%u:", ksz);
    for (unsigned i = 0; i < 16 && i < ksz && src; ++i)
      fprintf(stderr, " %02x", src[i]);
    if (ksz >= 16 && src) {
      const uint8_t* tail = src + ksz - 16;
      fprintf(stderr, " | tail16:");
      for (unsigned i = 0; i < 16; ++i)
        fprintf(stderr, " %02x", tail[i]);
    }
    fprintf(stderr, "\n");
    fflush(stderr);
  }
  uint32_t H = ksz >= 16 ? ksz - 16 : ksz;
  uint8_t* h = karg_cpu + H;
  memcpy(h + 0, &s->grid[0], 4);
  memcpy(h + 4, &s->grid[1], 4);
  memcpy(h + 8, &s->grid[2], 4);
  uint16_t wg[3] = {(uint16_t)s->wg[0], (uint16_t)s->wg[1], (uint16_t)s->wg[2]};
  memcpy(h + 12, &wg[0], 2);
  memcpy(h + 14, &wg[1], 2);
  memcpy(h + 16, &wg[2], 2);
  /* ABI-5 kernels read their arguments from +LGGPU_KCD_KI_COPY_OFF (+0x800), so
   * always write that copy (only skip zeroing the 8 KiB page and unused
   * scratch). */
  if (s->kernarg_size) {
    memcpy(karg_cpu + LGGPU_KCD_KI_COPY_OFF, s->kernarg, s->kernarg_size);
    if (fast_karg) {
      uint32_t kclr_end = (ksz + 32u) & ~15u;
      if (LGGPU_KCD_KI_COPY_OFF + kclr_end > 8192u) {
        kclr_end = 8192u - LGGPU_KCD_KI_COPY_OFF;
      }
      if (kclr_end > ksz) {
        memset(karg_cpu + LGGPU_KCD_KI_COPY_OFF + ksz, 0, kclr_end - ksz);
      }
    }
  }
  if (!fast_karg && s->ki_zext_count) {
    memcpy(
        karg_cpu + LGGPU_KCD_KI_SCRATCH_OFF,
        s->ki_zext,
        s->ki_zext_count * sizeof(uint32_t));
  }
  /* Hash the actual GPU-readable copy, not the earlier host input pointer.
   * Native v4 code reads this record, so a code hash alone cannot identify
   * its arguments. Keep this witness adjacent to the launch it describes. */
  if (lggpu_kcd_witness_enabled()) {
    uint64_t argument_hash = UINT64_C(14695981039346656037);
    const uint8_t* argument_copy = karg_cpu + LGGPU_KCD_KI_COPY_OFF;
    for (uint32_t i = 0; i < ksz; ++i) {
      argument_hash ^= argument_copy[i];
      argument_hash *= UINT64_C(1099511628211);
    }
    /* One line per distinct argument record, not per dispatch: a benchmark
     * hands the same record thousands of times and each print is a syscall
     * inside the launch (loonggpu-re/journal/lg200/wave-concurrency-20261106.md
     * §58). LGGPU_KCD_WITNESS_ALL=1 restores the full stream. */
    static uint64_t karg_last;
    static bool karg_have;
    if (getenv("LGGPU_KCD_WITNESS_ALL") || !karg_have ||
        argument_hash != karg_last) {
      karg_last = argument_hash;
      karg_have = true;
      fprintf(
          stderr,
          "LGGPU_KCD_KERNARG bytes=%u fnv=%016llx\n",
          ksz,
          (unsigned long long)argument_hash);
    }
  }

  {
    /* The vendor's REAL dispatch shape (journal §167.2/§170): the .kd BO
     * holds the in-memory descriptor (absolute entry, geometry from the
     * packet), VDD's two config-word patches are applied on top, and the
     * 35-dword stream is read straight out of that descriptor. */
    if (!g_scratch_bo.cpu) {
      if (lggpu_kcd_alloc_vram_private(
              &g_dev, &g_scratch_bo, SCRATCH_VA, SCRATCH_BYTES) ||
          lggpu_kcd_alloc_gtt(&g_dev, &g_sig_bo, SIG_VA, SIG_BYTES) ||
          lggpu_kcd_alloc_gtt(&g_dev, &g_sig_bo2, SIG2_VA, SIG_BYTES) ||
          lggpu_kcd_alloc_gtt(&g_dev, &g_sig_ring_bo, SIG_RING_VA, 65536)) {
        g_failed = 1;
        return -6;
      }
      if (g_scratch_bo.gpu_va != SCRATCH_VA ||
          g_scratch_bo.size != SCRATCH_BYTES || g_sig_bo.gpu_va != SIG_VA ||
          g_sig_bo2.gpu_va != SIG2_VA || g_sig_ring_bo.gpu_va != SIG_RING_VA) {
        g_failed = 1;
        return -6;
      }
      memset(g_scratch_bo.cpu, 0, SCRATCH_BYTES);
      memset(g_sig_bo.cpu, 0, SIG_BYTES);
      memset(g_sig_bo2.cpu, 0, SIG_BYTES);
      memset(g_sig_ring_bo.cpu, 0, 65536);
    }
    /* The vendor kernel stages operands through the group's shared-memory
     * window and reads them back with `load_sm_b32` (192 of them in the loop
     * body), so whatever the previous launch left in that window is visible to
     * the next one.  Zeroing it only at first init (the block above) leaves
     * every later dispatch reading stale words, which is why identical runs
     * gave nan / nan / 16.119 for K=16 (journal section 502).
     * ORT_LGGPU_KCD_ZERO_SM=0 restores the old behaviour for A/B.
     *
     * A caller whose kernel declares no local memory may set spec.skip_sm_zero
     * and skip this: the scratch write goes through a CPU mapping of private
     * VRAM at ~0.7 GB/s, so 128 KiB costs ~190 us per dispatch (measured,
     * work/gate0/G6-decode-gemv.md round 7). */
    if (!s->skip_sm_zero && getenv("ORT_LGGPU_KCD_ZERO_SM") == NULL)
      memset(g_scratch_bo.cpu, 0, SCRATCH_BYTES);
    struct lggpu_kcd_direct_inputs di;
    uint32_t stream[40];
    memset(&di, 0, sizeof di);
    di.entry_va = s->prog_va;
    /* The vendor's AQL packet points kernel_object at its ARGUMENT BLOCK (the
     * 96 bytes at BO+0x180 holding M/N/K, the four pointers and the strides),
     * not at a descriptor.  Our launcher hardcodes KD_VA and, without
     * PREBUILT_KD, rewrites that buffer with build_dispatch, so a captured
     * argument block never reaches the kernel.  ORT_LGGPU_KCD_KOBJ_KARG=1
     * passes the page itself, which is where our ABI-layout arguments live
     * (journal section 452). */
    di.kernel_obj_va = getenv("ORT_LGGPU_KCD_KOBJ_KARG") != NULL
        ? KARG_VA
        : kd_va_slot(g_karg_slot);
    di.kernarg_va = karg_va_slot(g_karg_slot);
    di.scratch_va = SCRATCH_VA;
    di.scratch_size = SCRATCH_BYTES;
    di.completion_va = sig_va_slot(g_karg_slot);
    di.scratch_flags = AGENT_SCRATCH_FLAGS;
    di.cfg_agent[0] = AGENT_CFG0;
    di.cfg_agent[1] = AGENT_CFG1;
    di.desc_flags = AGENT_DESC_FLAGS;
    /* The group header in the command stream is derived from desc_flags bits
     * [11:9]: 0xfac -> 0x787, while the vendor's own ring capture carries
     * 0x187, which is what 0x220 produces (lggpu_kcd.c:589 note).
     * ORT_LGGPU_KCD_DESC_FLAGS overrides it so the two can be compared (journal
     * section 459). */
    const char* df = getenv("ORT_LGGPU_KCD_DESC_FLAGS");
    if (df != NULL && df[0] != '\0')
      di.desc_flags = (uint32_t)strtoul(df, NULL, 0);
    di.agent90 = AGENT_90;
    di.sgpr = s->sgpr;
    di.vgpr = s->vgpr;
    di.private_size = s->priv;
    /* The caller declares how much scratch the kernel touches; 0 keeps the
     * template's (zero) window, which is what every launch did until the
     * staged and spilling kernels needed a real one (journal section 77). */
    di.lds_size = s->lds;
    memcpy(di.grid, s->grid, sizeof di.grid);
    memcpy(di.wg, s->wg, sizeof di.wg);
    di.desc_out = (uint8_t*)kd_cpu_slot(g_karg_slot);
    int n = lggpu_kcd_build_direct_launch(&di, stream, 40);
    if (n < 0)
      return -4;
    /* Word overrides, for the words where our packet differs from the vendor's
     * own ring
     * (`queue_ring_4822_1_q0.bin`) and the difference could be what limits a
     * dispatch to 32 work-items (journal section 712): 0x04  ours 0x000000ff
     * vendor 0x0000003f 0x14  ours 0x10000000   vendor 0x00088060 0x24  ours
     * 0x00401089   vendor 0x00201089 0x28  ours 0x00040000   vendor 0x00060000
     *     0x2c  ours 0x80000007   vendor 0x00000004
     * Only two GPU runs survive per boot on this board, so being able to send
     * the vendor's exact word without editing code is what makes a comparison
     * possible at all.  ORT_LGGPU_KCD_CFG30/CFG34 already do this for
     * 0x1c/0x20. */
    {
      struct {
        int off;
        const char* env;
      } ovr[] = {
          {0x04, "ORT_LGGPU_KCD_W04"},
          {0x14, "ORT_LGGPU_KCD_W14"},
          {0x24, "ORT_LGGPU_KCD_W24"},
          {0x28, "ORT_LGGPU_KCD_W28"},
          {0x2c, "ORT_LGGPU_KCD_W2C"},
      };
      for (unsigned i = 0; i < sizeof ovr / sizeof ovr[0]; ++i) {
        const char* v = getenv(ovr[i].env);
        if (v != NULL && v[0] != '\0')
          stream[ovr[i].off / 4] = (uint32_t)strtoul(v, NULL, 0);
      }
    }
    /* The vendor's ring capture (queue_ring_4822_1_q0.bin) is the ground truth
     * for the dispatch words, and cfg30/cfg34 in the stream differ from the
     * .kd's.  Print the packet we build so the two can be compared word by word
     * instead of one knob at a time (journal section 665). */
    if (getenv("LGGPU_KCD_PACKET_DUMP")) {
      fprintf(stderr, "lggpu: packet n=%d:", n);
      for (int i = 0; i < n && i < 32; ++i)
        fprintf(stderr, " %02x=%08x", i * 4, stream[i]);
      fprintf(stderr, "\n");
    }
    /* The ring is append-only (no wrap protocol is implemented), so a grid
     * billed as many single-group dispatches eventually fills it. Every
     * earlier submission has been consumed by this point, so restart the
     * queue with an empty ring instead of failing the dispatch.
     *
     * This must run BEFORE the completion word is armed below: the drain waits
     * on all eight slots, and a slot armed but not yet submitted never
     * completes, so the reverse order cost a full 30 s timeout and left
     * g_failed set, which rejects every later launch.
     *
     * pending_wptr is a BYTE offset while n counts dwords, so n is scaled. */
    if (g_q.pending_wptr + (uint32_t)n * 4u + 1024u > RING_BYTES) {
      unsigned previous_used = g_q.pending_wptr;
      /* Destroying the queue discards the ring, so retire all ring slots before
       * restart. */
      for (unsigned s = 0; s < LGGPU_KCD_RING_SLOTS; ++s) {
        const int wrc = launch_wait_slot(s);
        if (wrc)
          return wrc;
      }
      if (lggpu_kcd_destroy_queue(&g_dev, &g_q)) {
        g_failed = 1;
        fprintf(stderr, "lggpu: KCD ring restart failed\n");
        return -EIO;
      }
      /* Clear the host cells BEFORE the new queue exists: the driver latches
       * the write pointer at create time, and the old ~64 MiB value would
       * publish the whole retired ring to it.  Release stores: the driver
       * polls these cells and the reset must be visible before the create. */
      volatile uint32_t* wcell =
          (volatile uint32_t*)((char*)g_ring_bo.cpu + RING_BYTES);
      volatile uint32_t* rcell =
          (volatile uint32_t*)((char*)g_ring_bo.cpu + RING_BYTES + 4);
      __atomic_store_n(wcell, 0u, __ATOMIC_RELEASE);
      __atomic_store_n(rcell, 0u, __ATOMIC_RELEASE);
      if (lggpu_kcd_create_queue(
              &g_dev,
              &g_q,
              RING_VA,
              g_ring_bo.cpu,
              RING_BYTES,
              (char*)g_ring_bo.cpu + RING_BYTES,
              (char*)g_ring_bo.cpu + RING_BYTES + 4)) {
        g_failed = 1;
        fprintf(stderr, "lggpu: KCD ring restart failed\n");
        return -EIO;
      }
      g_q.pending_wptr = 0;
      fprintf(
          stderr,
          "lggpu: KCD ring restarted after %u bytes\n",
          (unsigned)previous_used);
    }
    int64_t ct0 = os_time_get_nano();
    /* ALWAYS arm word 0 before the submit.  The completion flag is a value
     * transition, not a level (journal 259), so a word still holding the
     * previous dispatch's 0xffff... would make the next fence signal before
     * any work was done.  Only word 0 is touched in normal operation; the
     * probe zeroes the whole first 64 bytes so its dump is readable. */
    ((volatile uint64_t*)sig_cpu_slot(g_karg_slot))[0] = launch_arm_value();
    if (launch_completion_probe()) {
      /* ONLY word 0 is ever written, even here (journal 260).  An earlier
       * version of this probe armed the whole first 64 bytes, and the one run
       * that armed them to a non-zero value (LGGPU_KCD_ARM_VALUE, the
       * negative control) was followed ~20 s later by a
       * VM_CONTEXT1_PROTECTION_FAULT with an all-ones-ish address -- on this
       * boot, in that boot's only run that wrote non-zero garbage into words
       * other than 0.  The vendor's own record has a VA-like u64 at +0x18, so
       * the leading hypothesis is that the CP READS some of those words and a
       * garbage value there derails it.  Reads are safe; writes are not, and
       * the fence only ever needs word 0. */
      launch_dump_completion("after arm (before submit)", ct0);
      launch_dump_completion("before submit", ct0);
    }
    g_completion[g_karg_slot] = (volatile uint64_t*)sig_cpu_slot(g_karg_slot);
    g_armed_ns[g_karg_slot] = ct0;
    g_last_seq++;
    const int64_t ct_fill = os_time_get_nano();
    int submit_rc = lggpu_kcd_submit_mcs(&g_dev, &g_q, stream, (uint32_t)n);
    const int64_t ct_submit = os_time_get_nano();
    if (submit_rc) {
      /* This sequence was never completed. Reject later launches instead
       * of waiting on its freshly armed signal as valid work. Keep the
       * original errno: ring capacity and a device error are distinct. */
      g_failed = 1;
      fprintf(
          stderr,
          "lggpu: KCD submit failed rc=%d used=%u ring_bytes=%u\n",
          submit_rc,
          g_q.pending_wptr,
          RING_BYTES);
      return submit_rc;
    }
    /* Reporting success for a stream the CP never fetched is the mistake
     * journal §169 documents, so wait for the whole
     * published window to be consumed (~2 s bound).  The comparison is
     * against whatever the driver published, so it does not depend on the
     * still-undetermined wptr unit. */
    /* The completion record below is the witness that the CP fetched and
     * executed this stream, so the consumption wait is only needed to keep the
     * ring from overwriting an entry that was never read: measure it on that
     * boundary instead of on every dispatch (2026-10-30: every dispatch paid
     * ~9 ms for the CP's read-pointer cadence, measured 8.76 ms with a 1 us
     * poll, while the GPU work itself was 1.08 ms). */
    const bool ring_tight =
        g_q.pending_wptr + (uint32_t)n * 4u + 4096u > RING_BYTES;
    if (ring_tight &&
        lggpu_kcd_poll_consumed(
            g_q.rptr_cpu,
            g_q.pending_wptr,
            launch_poll_spins(),
            launch_pause)) {
      /* The published window may not have been read.  A later dispatch would
       * overwrite entries the CP could still fetch, so this sequence is ruined
       * even though the submit returned 0 -- same treatment as a submit
       * failure. */
      g_failed = 1;
      launch_dump_completion("at CP-consumed (TIMED OUT)", ct0);
      return -ETIMEDOUT;
    }
    /* The successful-completion dump is a per-dispatch witness like the four
     * lines above; the TIMED-OUT one on the previous line is a failure report
     * and stays unconditional.  A benchmark would pay one fprintf per launch
     * for it -- 21 us of a 0.219 ms floor on the empty entry point -- so the
     * witness keeps the first few dispatches and then samples: the first ones
     * show what an acceptance run executed, the sample keeps a long run
     * covered, and LGGPU_KCD_WITNESS_ALL=1 restores the full stream
     * (loonggpu-re/journal/lg200/wave-concurrency-20261106.md section 56). */
    if (lggpu_kcd_witness_enabled()) {
      static unsigned dumped;
      if (dumped < 8 || getenv("LGGPU_KCD_WITNESS_ALL") ||
          (g_last_seq % 1024) == 0) {
        dumped++;
        launch_dump_completion("at CP-consumed", ct0);
      }
    }
    const bool consumed_before_done =
        *g_completion[g_karg_slot] == launch_arm_value();
    /* LGGPU_KCD_ASYNC=1 returns without waiting for this dispatch: the next
     * lggpu_kcd_launch_acquire() waits for it before any buffer is touched
     * again, so at most one launch is in flight and the host work of the next
     * one overlaps the device time of this one.  MEASUREMENT ONLY until the
     * device run proves two things: the caller still sees completion before it
     * reads a result (rusticl marks the event done when this call returns, so
     * a short kernel could be read too early -- mismatches would show it), and
     * the buffers this launch patches are not rewritten before it retires.
     * loonggpu-re/journal/lg200/wave-concurrency-20261106.md section 63. */
    const bool async = getenv("LGGPU_KCD_ASYNC") != NULL || g_skip_wait;
    int completed = async ? 0 : launch_wait_complete();
    if (getenv("LGGPU_KCD_PROFILE")) {
      const int64_t ct_done = os_time_get_nano();
      fprintf(
          stderr,
          "LGGPU_KCD_PROFILE fill=%lld us submit=%lld us complete=%lld us total=%lld us\n",
          (long long)((ct_fill - ct0) / 1000),
          (long long)((ct_submit - ct_fill) / 1000),
          (long long)((ct_done - ct_submit) / 1000),
          (long long)((ct_done - ct0) / 1000));
    }
    if (completed)
      return completed;
    launch_dump_hidden("after completion", H);
    if (lggpu_kcd_witness_enabled()) {
      if (s->local_bytes) {
        uint64_t hash = UINT64_C(14695981039346656037);
        const uint8_t* bytes = g_local_bo.cpu;
        for (unsigned i = 0; i < LGGPU_KCD_LOCAL_BYTES; ++i) {
          hash ^= bytes[i];
          hash *= UINT64_C(1099511628211);
        }
        fprintf(
            stderr,
            "LGGPU_KCD_LOCAL bytes=%u capacity=%u fnv=%016llx\n",
            s->local_bytes,
            LGGPU_KCD_LOCAL_BYTES,
            (unsigned long long)hash);
      }
      /* Sampled like the completion dump: the first few launches prove what
       * ran, then one every 1024 keeps a long run covered, and the sample is
       * what removes the per-dispatch syscall from the floor
       * (loonggpu-re/journal/lg200/wave-concurrency-20261106.md §58). */
      static unsigned complete_printed;
      if (complete_printed < 8 || getenv("LGGPU_KCD_WITNESS_ALL") ||
          (g_last_seq % 1024) == 0) {
        complete_printed++;
        fprintf(
            stderr,
            "LGGPU_KCD_COMPLETE seq=%llu elapsed_us=%lld consumed_before_done=%u\n",
            (unsigned long long)g_last_seq,
            (long long)((os_time_get_nano() - ct0) / 1000),
            consumed_before_done);
      }
    }
    if (launch_completion_probe()) {
      /* Wait for the record, bounded, so "never written" is a result and not
       * a hang.  Report the FIRST word that changes: that is the word a user
       * fence has to poll. */
      const volatile uint64_t* w = (const volatile uint64_t*)g_sig_bo.cpu;
      const int64_t deadline = os_time_get_nano() + 2000000000ll;

      const uint64_t armed = launch_arm_value();

      while (os_time_get_nano() < deadline) {
        int hit = -1;
        for (unsigned i = 0; i < 8; i++)
          if (w[i] != armed) {
            hit = (int)i;
            break;
          }
        if (hit >= 0) {
          fprintf(
              stderr,
              "lggpu: KCD completion first CHANGED word index "
              "%d (VA offset +0x%x) at +%lld us after submit\n",
              hit,
              8 * (unsigned)hit,
              (long long)((os_time_get_nano() - ct0) / 1000));
          break;
        }
        struct timespec ts = {0, 200000L};
        nanosleep(&ts, NULL);
      }
      if (lggpu_kcd_witness_enabled())
        launch_dump_completion("after completion wait", ct0);
    }
    return 0;
  }
}

/* Submit an arbitrary MCS stream through the launcher's own queue.
 *
 * A tool that builds its own lggpu_kcd_device + queue cannot get its work
 * executed: the header warns that a second device on the same fd is a different
 * handle, and a queue created outside this file is never consumed by the CP
 * (measured: poll returns -ETIMEDOUT with rptr stuck at 0, journal sections
 * 460/461).  This entry point exists so a replay tool can send the exact dword
 * stream it wants through the queue that is registered with the driver. */
int lggpu_kcd_launch_submit_raw(const uint32_t* stream, uint32_t ndwords) {
  if (stream == NULL || ndwords == 0)
    return -EINVAL;
  if (!g_ready || g_failed)
    return -EIO;
  const int rc = lggpu_kcd_submit_mcs(&g_dev, &g_q, stream, ndwords);
  if (rc)
    return rc;
  ++g_raw_submits;
  if (lggpu_kcd_poll_consumed(
          g_q.rptr_cpu, g_q.pending_wptr, launch_poll_spins(), launch_pause))
    return -ETIMEDOUT;
  return 0;
}

/* Read back the launcher's ring read pointer, so a caller can tell "the CP
 * consumed the stream" from "the submission was rejected" instead of inferring
 * it from a zero output buffer (journal section 460). */
uint32_t lggpu_kcd_launch_rptr(void) {
  return (g_q.rptr_cpu != NULL) ? *g_q.rptr_cpu : 0u;
}

/* CPU pointers into the launcher's own .kd and kernarg BOs.  A replay tool
 * cannot map those fixed VAs itself ("maps ... overlaps", journal section 462),
 * so it writes its captured descriptor / argument block straight into the
 * objects the queue resolves. */
void* lggpu_kcd_launch_kd_cpu(void) {
  return g_kd_bo.cpu;
}

void* lggpu_kcd_launch_karg_cpu(void) {
  return g_karg_bo.cpu;
}

uint64_t lggpu_kcd_launch_kd_va(void) {
  return g_kd_bo.gpu_va;
}

uint64_t lggpu_kcd_launch_karg_va(void) {
  return g_karg_bo.gpu_va;
}

uint64_t lggpu_kcd_launch_karg_va_slot(unsigned slot) {
  return karg_va_slot(slot);
}
