/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * lggpu_kcd.h -- KCD compute-queue layer for Mesa (cleanroom, interface facts).
 *
 * Implements the queue/submit half of tools/lacm/KCD-HOWTO.md §1/§2/§4/§5.
 * All layouts below are kernel-UAPI/measurement FACTS (not derived from any
 * vendor implementation text): CREATE_QUEUE offsets cross-verified against the
 * shipped driver's dispatch table (journal deb-audit §9), MCS encodings
 * verified against live ring captures (journal deb-audit §11/§14).
 * Hang discipline baked in: single queue per device context (T1), bounded
 * submit retries (0xd), loud failures (no-trap-handler platform).
 */
#ifndef LGGPU_KCD_H
#define LGGPU_KCD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- kernel UAPI facts (stable; 29-command surface, these 8 suffice) ---- */
#define LGGPU_KCD_PATH "/dev/kcd"

#define LGKCD_IOC_CMD(nr, size, dir) \
  ((dir) << 30 | (uint32_t)(size) << 16 | 0x4bu << 8 | (nr))
#define LGKCD_IOC_GET_VERSION LGKCD_IOC_CMD(0x01, 8, 2)
#define LGKCD_IOC_CREATE_QUEUE LGKCD_IOC_CMD(0x02, 72, 3)
#define LGKCD_IOC_DESTROY_QUEUE LGKCD_IOC_CMD(0x03, 8, 3)
#define LGKCD_IOC_UPDATE_QUEUE LGKCD_IOC_CMD(0x07, 24, 1)
#define LGKCD_IOC_ACQUIRE_VM LGKCD_IOC_CMD(0x15, 8, 1)
#define LGKCD_IOC_ALLOC_MEMORY LGKCD_IOC_CMD(0x16, 40, 3)
#define LGKCD_IOC_MAP_MEMORY LGKCD_IOC_CMD(0x18, 24, 3)
#define LGKCD_IOC_UNMAP_MEMORY LGKCD_IOC_CMD(0x19, 24, 3)
#define LGKCD_IOC_SUBMIT_QUEUE LGKCD_IOC_CMD(0x25, 8, 3)
#define LGKCD_EAGAIN_SUBMIT 13 /* submit retry code (0xd) */

/* CREATE_QUEUE args: offsets are the ABI (72 bytes). */
struct lggpu_kcd_create_queue_args {
  uint64_t ring_base_address; /* +0x00 GPU VA, family >= 4 GiB (R67) */
  uint64_t write_pointer_address; /* +0x08 GPU VA of wptr dword */
  uint64_t read_pointer_address; /* +0x10 GPU VA of rptr dword */
  uint64_t doorbell_offset; /* +0x18 out */
  uint32_t ring_size; /* +0x20 bytes */
  uint32_t gpu_id; /* +0x24 */
  uint32_t queue_type; /* +0x28 0=COMPUTE 1=SDMA */
  uint32_t queue_percentage; /* +0x2c */
  uint32_t queue_priority; /* +0x30 */
  uint32_t queue_id; /* +0x34 out */
  uint64_t ctx_save_restore_address; /* +0x38 */
  uint32_t ctx_save_restore_size; /* +0x40 */
  uint32_t pad; /* +0x44 */
};

/* ---- device / queue objects -------------------------------------------- */
struct lggpu_kcd_device {
  int kfd; /* /dev/kcd fd */
  int drm_fd; /* render node: CPU-maps driver-allocated BOs */
  uint32_t gpu_id;
  uint64_t gpuvm_base;
  /* single-active-queue rule (hang pattern T1) */
  int active_queues;
};

struct lggpu_kcd_queue {
  uint32_t queue_id;
  uint64_t ring_va; /* GPU VA of ring base */
  uint32_t* ring_cpu; /* CPU mapping of ring (dword stream target) */
  uint32_t ring_dwords; /* usable = ring_dwords - 1 (full convention) */
  volatile uint32_t* wptr_cpu; /* CPU ptr to wptr slot (dword units) */
  volatile uint32_t* rptr_cpu;
  uint32_t pending_wptr; /* NotifyCP serialization slot (HARDWARE ABI §5) */
  /* Experimental unit control for the unresolved pointer ABI (R96).
   * Queue creation clears it; only the isolated candidate sets it. */
  uint8_t wptr_dword_units;
};

int lggpu_kcd_init(struct lggpu_kcd_device* dev, int drm_fd);
int lggpu_kcd_create_queue(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    uint64_t ring_va,
    void* ring_cpu,
    uint32_t ring_bytes,
    void* wptr_cpu,
    void* rptr_cpu);
int lggpu_kcd_create_queue_ex(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    uint64_t ring_va,
    void* ring_cpu,
    uint32_t ring_bytes,
    uint64_t wptr_va,
    void* wptr_cpu,
    uint64_t rptr_va,
    void* rptr_cpu);
int lggpu_kcd_destroy_queue(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q);

/* Submit `ndwords` of MCS stream appended at the current wptr.  Encodes the
 * publish sequence of KCD-HOWTO §5: release-store wptr, then SUBMIT_QUEUE
 * with bounded 0xd retries. */
/* Wait until the CP has consumed the whole published window -- i.e. rptr
 * reaches `want`, whatever unit the driver published in (the unit itself is
 * undetermined; loonggpu-re journal §169).  Returns 0 when consumed,
 * -ETIMEDOUT otherwise, and calls `pause` (may be NULL) between polls so the
 * offline test can drive the loop without sleeping.  `spins` bounds the wait:
 * a queue the CP never fetches must fail here rather than report success. */
int lggpu_kcd_poll_consumed(
    volatile uint32_t* rptr,
    uint32_t want,
    unsigned spins,
    void (*pause)(void));

int lggpu_kcd_submit_mcs(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    const uint32_t* stream,
    uint32_t ndwords);

/* ---- MCS command encoders (KCD-HOWTO §4; golden-tested) ---------------- */
uint32_t lggpu_mcs_sbmt(uint8_t param, uint32_t prev_word);
uint32_t lggpu_mcs_group_header(
    uint8_t f1,
    uint8_t f2,
    uint8_t f3,
    uint32_t prev_word);
/* Stscfg-family record: word0 = 0x89-form header with count; caller fills
 * body words (reg/val stream).  Returns header word. */
uint32_t lggpu_mcs_stscfg_header(
    uint16_t count,
    uint16_t flags,
    uint32_t prev_word);
#define LGGPU_MCS_OP_SBMT 0x8au
#define LGGPU_MCS_OP_GROUP 0x87u
#define LGGPU_MCS_OP_STSCFG 0x89u

/* ---- dispatch stream builder (HOWTO §4 typical launch sequence) -------- *
 * Semantics status: header/merge forms are capture-verified (goldens); the
 * Group body word order follows the live capture shape (journal deb-audit
 * §14) with ceil(grid/wg) block counts computed at build time, mirroring the
 * measured builder behaviour.  Fields whose hardware semantics are still
 * [未定] are named by position only. */
struct lggpu_mcs_dispatch_desc {
  const uint32_t (*regvals)[2]; /* .LGGPU.config-style (reg, val) pairs */
  uint32_t nregvals;
  uint32_t grid[3]; /* grid x/y/z (blocks) */
  uint32_t wg[3]; /* workgroup x/y/z */
  uint64_t kernel_obj; /* .kd GPU VA; NOT the Sbmt u64 (see below) */
  uint64_t completion_va; /* completion signal: the Sbmt u64 payload
                           * (libvdd-runtime64 SubmitAqlPacketLg200 reads
                           * vdd_kernel_dispatch_packet_s+56 = the signal
                           * vdd_signal_create returned; journal §21/§22) */
  uint64_t kernarg_va; /* (recorded in stream tail word slot) */
};

/* Encode one dispatch into `buf` (capacity `cap` dwords); returns dwords
 * written, or -1 if it would not fit. */
int lggpu_mcs_build_dispatch(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_dispatch_desc* d,
    uint32_t prev_word);

/* Append helpers (each returns dwords written). */
uint32_t lggpu_mcs_append_stscfg(
    uint32_t* buf,
    uint32_t off,
    const uint32_t (*regvals)[2],
    uint32_t n,
    uint32_t prev_word);
uint32_t lggpu_mcs_append_group(
    uint32_t* buf,
    uint32_t off,
    uint8_t f1,
    uint8_t f2,
    uint8_t f3,
    const uint32_t body[6],
    uint32_t prev_word);
uint32_t lggpu_mcs_append_sbmt(
    uint32_t* buf,
    uint32_t off,
    uint8_t param,
    uint64_t payload,
    int with_payload,
    uint32_t prev_word);

/* Tail verbs (single-word, capture-verified; journal §16): */
#define LGGPU_MCS_OP_CINV 0x8bu /* 0x8b | (op4@[11:8]) | (flag@16) */
#define LGGPU_MCS_OP_SYNC 0x8cu
#define LGGPU_MCS_OP_WAIT 0x8du
#define LGGPU_MCS_OP_WBDBAR 0x16u
uint32_t lggpu_mcs_cinv(uint8_t op4, uint8_t flag);
/* LG200 compact Group (capture form: hdr + 3 body words). */
uint32_t lggpu_mcs_group_hdr_lg200(uint8_t flags, uint32_t prev_word);

/* Full-grammar dispatch (ring175 syntax):
 *   Stscfg* -> Group -> Wait -> Cinv(0xf,0) -> Sbmt+kernel_obj -> Wbdbar */
int lggpu_mcs_build_dispatch_v2(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_dispatch_desc* d);

/* ---- Direct (kernel_object) dispatch stream ---------------------------- *
 * The stream the vendor VDD builds for a real OpenCL kernel launch: seven
 * Stscfg records read straight out of the 96-byte kernel_object descriptor,
 * then Group/Wait/Cinv/Sbmt(completion)/Wbdbar.  36 dwords for the captured
 * SetZero launch.  Field-for-field decode, the oracle bytes and the address
 * provenance are in loonggpu-re journal §167.2 -- do not "clean up" the
 * constants below without a new capture.
 *
 * Two of the record payloads are NOT yet derived from anything (captured
 * values for that launch): cfg[3] (the sel=4 record) and the scratch flags.
 * They are inputs here on purpose -- inventing semantics for them would put
 * an unverified number in the stream.  entry_cfg30/34 are likewise passed in
 * until the +0x30/+0x34 patch formula is resolved (journal §167.2 notes the
 * hand-check is off by 0x2003). */
struct lggpu_mcs_direct_desc {
  uint64_t entry_va; /* descriptor +0x20: ABSOLUTE entry VA */
  uint32_t entry_cfg30; /* descriptor +0x30, copied into the sel=0x20 rec */
  uint32_t entry_cfg34; /* descriptor +0x34 */
  uint64_t kernel_obj_va; /* the descriptor's own GPU VA (sel=0x50) */
  uint64_t kernarg_va; /* sel=0x58 */
  uint64_t scratch_va; /* sel=0x40 (bit 63 set) and sel=0x60 */
  uint64_t scratch_size; /* sel=0x40 dword 2 */
  uint32_t scratch_flags; /* sel=0x40 dword 3 */
  uint32_t cfg_agent[2]; /* sel=4 dwords 1..2: captured agent fields
                          * {0x10000, 0x20000} -- queue/agent state we do
                          * not own yet.  dword 0 is DERIVED from wg. */
  uint32_t private_word; /* sel=0x68: roundup_pow2(private segment) */
  uint32_t desc_flags; /* descriptor +0x00; group header = (f>>9)&7 */
  uint32_t grid[3]; /* blocks */
  uint32_t wg[3]; /* workgroup size; body = ceil(grid/wg) */
  uint64_t completion_va; /* Sbmt u64 payload */
};
int lggpu_mcs_build_direct(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_direct_desc* d);
/* The sel=4 first dword is not a queue constant: the vendor's builder packs
 * the workgroup into it (disassembly 0x3d220..0x3d280):
 *   (wg.x-1) | ((wg.y-1) & 0x3ff) << 10 | ((wg.z-1) & 0x3ff) << 20
 * The captured direct stream's 0x1f is wg=(32,1,1); the older wrapper stream's
 * 0x3f is wg=(64,1,1) -- a different DISPATCH, not a different queue. */
uint32_t lggpu_mcs_wg_pack(const uint32_t wg[3]);

/* Fill the agent-owned fields of a direct dispatch description from the
 * vendor's AQL queue object -- the 16 KiB page the AQL submit call receives as
 * its `queue` argument, whose +0x68..+0x90 fields the VDD builder reads
 * (disassembly 0x3d27c..0x3d418; byte layout in loonggpu-re journal §170.3):
 *
 *   +0x68 u32 cfg_agent[0]      +0x6c u32 cfg_agent[1]
 *   +0x70 u64 scratch | bit63   +0x78 u32 scratch size
 *   +0x7c u32 scratch flags     +0x80 u64 scratch plain
 *
 * Only those fields are read; the rest of the page is the runtime's own
 * bookkeeping (counts, masks, even host pointers), so a page built for this
 * purpose needs nothing else.  Keeping the stream's values and the page in
 * sync through one reader is the point: duplicating them is how they drift. */
void lggpu_kcd_direct_from_queue_object(
    const uint8_t* page,
    struct lggpu_mcs_direct_desc* d);

/* The same page's +0x90 word; its low 5 bits become descriptor +0x30[27:23]
 * when the in-memory descriptor is patched (lggpu_kd_patch_dispatch). */
uint32_t lggpu_kcd_queue_object_agent90(const uint8_t* page);

/* Build the 96-byte descriptor as it must look IN MEMORY at dispatch time
 * (captured after-form): +0x00 = 0x00000fac, the AQL packet geometry at
 * +0x04/+0x0c/+0x10/+0x14, private_word at +0x18, the ABSOLUTE entry VA at
 * +0x20, kernarg at +0x28, and the two still-unresolved config words at
 * +0x30/+0x34.  Do NOT confuse this with lggpu_kd_build(), which fabricates
 * the on-disk .kd record whose +0x20 is PC-relative (R81); the runtime loader
 * rewrites that field to the absolute VA before dispatch. */
struct lggpu_kd_dispatch_params {
  uint64_t entry_va; /* absolute entry VA */
  uint64_t kernarg_va; /* +0x28 */
  uint32_t wg[3]; /* +0x04/+0x06/+0x08 (u16 each) */
  uint32_t grid[3]; /* +0x0c/+0x10/+0x14 (u32 each) */
  uint32_t private_word; /* +0x18 */
  uint32_t cfg30; /* +0x30 pre-patch value (see lggpu_kd_patch_dispatch) */
  uint32_t cfg34; /* +0x34 pre-patch value */
};
void lggpu_kd_build_dispatch(
    uint8_t out96[96],
    const struct lggpu_kd_dispatch_params* p);

/* Apply the two config-word patches VDD performs on the in-memory descriptor
 * in its type-2 branch (disassembly of AqlQueue::SubmitAqlPacketLg200,
 * 0x3d2a4..0x3d320), on top of whatever the template already holds:
 *
 *   +0x30: if private != 0, bits[27:23] = agent90[4:0]
 *          always            bits[20:10] = ((desc[0x1c] * 8 + 0x3f8) >> 10) &
 * 0x7ff +0x34: bits[13:12] = 2, then
 *          ((wgprod << 22) + 0x7c00000) keeps only bits >= 27, the rest comes
 *          from the masked pre-patch word, then bits[21:20] and [23:22] are set
 *          by |0x3c0000.
 *
 * `agent90` is an agent/queue field we do not own; pass the captured value
 * (its low 5 bits are 5 in the oracle run).  Verified against the captured
 * after-descriptor in the offline test. */
void lggpu_kd_patch_dispatch(
    uint8_t out96[96],
    const uint32_t wg[3],
    uint32_t private_word,
    uint32_t agent90);

/* ---- KCD memory (HOWTO §2: ring/BO source used by the real stack) ------- *
 * ALLOC_MEMORY_OF_GPU + MAP_MEMORY_TO_GPU then mmap(/dev/kcd, offset) --
 * the mmap-offset encoding is the allocation handle (amdkfd-style); the hw
 * test verifies the exact encoding on hardware and fails loudly otherwise. */
struct lggpu_kcd_bo {
  uint64_t gpu_va;
  void* cpu;
  uint64_t size;
  uint64_t alloc_handle; /* mmap offset carrier */
};

int lggpu_kcd_alloc_map(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size);
/* Driver-allocated GTT BO (no userptr backing), CPU-mapped through the render
 * node.  The kernel can kmap this kind and refuses userptr outright
 * (loonggpu_lgkcd_gpuvm.c: "userptr can't be mapped to kernel"), which is what
 * forces the event page to be one of these. */
int lggpu_kcd_alloc_gtt(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size);
/* Driver-allocated VRAM BO, the type the vendor runtime gives the high twin of
 * a translated region (VRAM|PUBLIC|EXECUTABLE|WRITABLE).  Same carrier and same
 * render-node CPU mapping as alloc_gtt; only the memory type differs. */
int lggpu_kcd_alloc_vram(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size);
/* Private VRAM (VRAM|WRITABLE, PUBLIC/EXECUTABLE clear): the type the vendor
 * gives the per-queue scratch object the direct dispatch stream names. */
int lggpu_kcd_alloc_vram_private(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size);
int lggpu_kcd_free_unmap(struct lggpu_kcd_device* dev, struct lggpu_kcd_bo* bo);

/* ---- .kd fabrication for Mesa-compiled shaders (state.md §0.2 formulas,
 * 4622/4622 measured): builds the 96-byte kernel descriptor the dispatch
 * needs from a plain program BO.  entry is PC-relative (R81). */
struct lggpu_kd_params {
  uint64_t kd_va; /* GPU VA where the 96 B descriptor will live */
  uint64_t prog_va; /* GPU VA of the program (entry target) */
  uint32_t private_size; /* +0x18 */
  uint32_t lds_size; /* +0x1c */
  uint32_t sgpr; /* used to derive resource word */
  uint32_t vgpr;
};
void lggpu_kd_build(uint8_t out96[96], const struct lggpu_kd_params* p);
uint32_t lggpu_kd_resource_word(uint32_t sgpr, uint32_t vgpr);
/* The +0x34 word the .kd fabricator writes: across the vendor corpus it is
 * 0x77 in 4536/4622 descriptors and 0x76 in 86, and what separates those two
 * is not identified (loonggpu-re journal §171.3), so this stays a named
 * constant instead of a formula. */
#define LGGPU_KD_CFG34_CONST 0x00000077u

/* VDD computes the in-memory descriptor's +0x18 as roundup_pow2() of the
 * kernel's private segment size (journal §171.1); a zero size stays zero,
 * because the +0x30 patch is conditional on it (journal §170.2). */
uint32_t lggpu_kd_roundup_pow2(uint32_t v);

/* Everything a launch has to supply for the direct (kernel_object) dispatch
 * shape (journal §167.2).  The agent-owned words have no driver-side source
 * yet -- they are fields of the vendor's AQL queue object (journal §170.3) --
 * so the caller passes the captured values and they stay visible as inputs. */
struct lggpu_kcd_direct_inputs {
  uint64_t entry_va, kernel_obj_va, kernarg_va;
  uint64_t scratch_va, scratch_size, completion_va;
  uint32_t scratch_flags, cfg_agent[2], desc_flags, agent90;
  uint32_t sgpr, vgpr, private_size;
  /* Bytes of work-group shared memory this kernel uses.  The firmware sizes the
   * group's LDS region from this number (descriptor +0x1c, and resource word 0
   * bits 20:10 carry it in 128-byte units), so a kernel that touches scratch
   * without declaring it runs off the end of its own window.  Zero keeps the
   * template's value, which is what every single-wave kernel so far has used.
   */
  uint32_t lds_size;
  uint32_t grid[3], wg[3];
  uint8_t* desc_out; /* 96-byte descriptor the stream reads */
};
/* Build the descriptor AND the 35-dword stream for one launch.  Returns the
 * dword count, or negative.  This is the whole driver-side recipe in one
 * place, so the offline test can pin it against the captured stream. */
int lggpu_kcd_build_direct_launch(
    const struct lggpu_kcd_direct_inputs* in,
    uint32_t* buf,
    uint32_t cap);

#ifdef __cplusplus
}
#endif
#endif /* LGGPU_KCD_H */
