/* Copyright (c) 2026 Ilikara <3435193369@qq.com>
 * SPDX-License-Identifier: MIT
 *
 * lggpu_kcd.c -- KCD compute-queue layer (see lggpu_kcd.h; facts only).
 */
#include "lggpu_kcd.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#define LGGPU_KCD_SUBMIT_RETRIES 50 /* 0xd -> 100 ms each, bounded (T3) */
/* ACQUIRE_VM is released asynchronously: the previous client's teardown runs on
 * a workqueue (kcd_process_wq_release), so a process started immediately after
 * its predecessor exits gets EBUSY (-16) or EINVAL (-22) instead of a VM.
 * Measured on 2026-11-17 (work/llm15b-ops.md §203): three board wedges in 25
 * minutes and every one of them was this transient failure reaching the
 * caller's error path, where close(fd) blocks forever in loonggpu_vm_fini ->
 * drm_sched_entity_flush while holding the lock drm_open takes -- after that
 * even opening the device hangs, and only a power cycle recovers it.  Waiting
 * is the entire fix: the failure path, not the busy VM, is what costs a board.
 * Bounded so a genuine argument bug still surfaces, 2 s later, with its own
 * errno. */
#define LGGPU_KCD_ACQUIRE_RETRIES 40
#define LGGPU_KCD_ACQUIRE_SLEEP_MS 50

int lggpu_kcd_init(struct lggpu_kcd_device* dev, int drm_fd) {
  struct {
    uint32_t major, minor;
  } ver;
  struct {
    uint64_t base, limit;
  } ap[4]; /* GET_APERTURES_NEW subset */
  struct {
    uint32_t drm_fd, gpu_id;
  } vm;
  uint32_t num_nodes = 4;

  memset(dev, 0, sizeof(*dev));
  dev->kfd = open(LGGPU_KCD_PATH, O_RDWR);
  if (dev->kfd < 0)
    return -errno;
  dev->drm_fd = drm_fd;
  memset(&ver, 0, sizeof ver);
  if (ioctl(dev->kfd, LGKCD_IOC_GET_VERSION, &ver)) {
    int e = -errno;
    close(dev->kfd);
    return e;
  }
  /* GET_APERTURES_NEW(0x14): gpuvm base/limit + gpu_id per node; the
   * exact trailing fields are kernel-side padding -- read 16 nodes' worth
   * through the standard args carrier. */
  {
    struct {
      uint64_t ptr;
      uint32_t num;
      uint32_t pad;
    } args;
    struct {
      uint64_t gpuvm_base, gpuvm_limit, scratch_base, scratch_limit;
      uint64_t gpuvm_base_limit, scratch_base_limit;
      uint32_t gpu_id, pad;
    } nodes[4];
    memset(&args, 0, sizeof args);
    memset(nodes, 0, sizeof nodes);
    args.ptr = (uint64_t)(uintptr_t)nodes;
    args.num = 4;
    if (ioctl(dev->kfd, LGKCD_IOC_CMD(0x14, 16, 3), &args)) {
      int e = -errno;
      close(dev->kfd);
      return e;
    }
    dev->gpu_id = nodes[0].gpu_id;
    dev->gpuvm_base = nodes[0].gpuvm_base;
    (void)ap;
    (void)num_nodes;
  }
  memset(&vm, 0, sizeof vm);
  vm.drm_fd = (uint32_t)drm_fd;
  vm.gpu_id = dev->gpu_id;
  for (int acquire_try = 0;; ++acquire_try) {
    if (ioctl(dev->kfd, LGKCD_IOC_ACQUIRE_VM, &vm) == 0)
      return 0;
    /* errno is POSITIVE.  Negating it here (the file's return convention) and
     * then comparing the negative value against EBUSY/EAGAIN/EINVAL made every
     * one of them non-retryable, so this loop never retried once: the first
     * transient busy after a predecessor's asynchronous teardown went straight
     * to the close() path the comment above calls the expensive one. */
    const int err = errno;
    const int retryable = (err == EBUSY || err == EAGAIN || err == EINVAL);
    if (!retryable || acquire_try >= LGGPU_KCD_ACQUIRE_RETRIES) {
      fprintf(
          stderr,
          "lggpu: KCD ACQUIRE_VM gave up after %d attempt(s): %d\n",
          acquire_try + 1,
          err);
      close(dev->kfd);
      dev->kfd = -1; /* never leave a closed descriptor where a later ioctl
                        would use it */
      return -err;
    }
    if (acquire_try == 0)
      fprintf(
          stderr,
          "lggpu: KCD ACQUIRE_VM busy (%d), waiting up to %d ms\n",
          err,
          LGGPU_KCD_ACQUIRE_RETRIES * LGGPU_KCD_ACQUIRE_SLEEP_MS);
    usleep(LGGPU_KCD_ACQUIRE_SLEEP_MS * 1000);
  }
}

int lggpu_kcd_create_queue_ex(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    uint64_t ring_va,
    void* ring_cpu,
    uint32_t ring_bytes,
    uint64_t wptr_va,
    void* wptr_cpu,
    uint64_t rptr_va,
    void* rptr_cpu) {
  struct lggpu_kcd_create_queue_args a;
  /* Route B: allow a second queue, mirroring the vendor runtime (journal
   * 22/30). */
  if (dev->active_queues >= 2)
    return -EBUSY;
  memset(&a, 0, sizeof a);
  a.ring_base_address = ring_va;
  a.write_pointer_address = wptr_va; /* real-stack geometry (journal 39) */
  a.read_pointer_address = rptr_va;
  a.ring_size = ring_bytes;
  a.gpu_id = dev->gpu_id;
  a.queue_type = 0;
  a.queue_percentage = 100;
  a.queue_priority = 7;
  if (ioctl(dev->kfd, LGKCD_IOC_CREATE_QUEUE, &a))
    return -errno;
  q->queue_id = a.queue_id;
  q->ring_va = ring_va;
  q->ring_cpu = (uint32_t*)ring_cpu;
  q->ring_dwords = ring_bytes / 4;
  q->wptr_cpu = (volatile uint32_t*)wptr_cpu;
  q->rptr_cpu = (volatile uint32_t*)rptr_cpu;
  q->pending_wptr = *q->wptr_cpu;
  q->wptr_dword_units = 0;
  dev->active_queues++;
  return 0;
}

int lggpu_kcd_create_queue(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    uint64_t ring_va,
    void* ring_cpu,
    uint32_t ring_bytes,
    void* wptr_cpu,
    void* rptr_cpu) {
  struct lggpu_kcd_create_queue_args a;
  /* T1: one active user queue per process context, ever. */
  /* Route B: allow a second queue, mirroring the vendor runtime (journal
   * 22/30). */
  if (dev->active_queues >= 2)
    return -EBUSY;
  memset(&a, 0, sizeof a);
  a.ring_base_address = ring_va;
  a.write_pointer_address = ring_va + (uint64_t)ring_bytes;
  a.read_pointer_address = ring_va + (uint64_t)ring_bytes + 4;
  a.ring_size = ring_bytes;
  a.gpu_id = dev->gpu_id;
  a.queue_type = 0; /* COMPUTE */
  a.queue_percentage = 100;
  a.queue_priority = 7;
  if (ioctl(dev->kfd, LGKCD_IOC_CREATE_QUEUE, &a))
    return -errno;
  q->queue_id = a.queue_id;
  q->ring_va = ring_va;
  q->ring_cpu = (uint32_t*)ring_cpu;
  q->ring_dwords = ring_bytes / 4;
  q->wptr_cpu = (volatile uint32_t*)wptr_cpu;
  q->rptr_cpu = (volatile uint32_t*)rptr_cpu;
  q->pending_wptr = *q->wptr_cpu;
  q->wptr_dword_units = 0;
  dev->active_queues++; /* create_queue_ex already counted its own */
  return 0;
}

int lggpu_kcd_destroy_queue(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q) {
  struct {
    uint32_t queue_id;
    uint32_t pad;
  } d = {q->queue_id, 0};
  int rc = ioctl(dev->kfd, LGKCD_IOC_DESTROY_QUEUE, &d) ? -errno : 0;
  if (rc == 0 && dev->active_queues > 0)
    dev->active_queues--; /* was `= 0`, which forgot any second queue */
  return rc;
}

int lggpu_kcd_poll_consumed(
    volatile uint32_t* rptr,
    uint32_t want,
    unsigned spins,
    void (*pause)(void)) {
  for (unsigned i = 0; i < spins; i++) {
    uint32_t got = __atomic_load_n(rptr, __ATOMIC_ACQUIRE);
    if (got >= want)
      return 0;
    if (pause)
      pause();
  }
  return __atomic_load_n(rptr, __ATOMIC_ACQUIRE) >= want ? 0 : -ETIMEDOUT;
}

int lggpu_kcd_submit_mcs(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_queue* q,
    const uint32_t* stream,
    uint32_t ndwords) {
  /* The wptr unit remains unresolved (R96).  Normal callers retain the
   * byte-offset candidate; the isolated acceptance test can publish a dword
   * count with exactly the same ring bytes for a single-variable control. */
  uint32_t w_dw = q->wptr_dword_units ? q->pending_wptr : q->pending_wptr / 4u;
  uint32_t padded = (ndwords + 3u) & ~3u; /* 16-byte publish granularity */
  if (padded < 4u)
    padded = 4u;
  if (padded > q->ring_dwords - 1)
    return -E2BIG;
  if (w_dw + padded > q->ring_dwords) /* no wrap handling yet: fail loudly */
    return -ENOSPC;
  memcpy(&q->ring_cpu[w_dw], stream, ndwords * 4);
  for (uint32_t i = ndwords; i < padded; i++)
    q->ring_cpu[w_dw + i] = 0x00000000u; /* NOP */
  w_dw += padded;
  uint32_t w = q->wptr_dword_units ? w_dw : w_dw * 4u;

  /* NotifyCP sequence (KCD-HOWTO §5): release-store wptr, then kick. */
  __atomic_store_n(q->wptr_cpu, w, __ATOMIC_RELEASE);
  for (int i = 0; i < LGGPU_KCD_SUBMIT_RETRIES; i++) {
    struct {
      uint32_t queue_id;
      uint32_t pad;
    } s = {q->queue_id, 0};
    if (!ioctl(dev->kfd, LGKCD_IOC_SUBMIT_QUEUE, &s)) {
      q->pending_wptr = w;
      return 0;
    }
    if (errno != LGKCD_EAGAIN_SUBMIT)
      return -errno;
    usleep(100000); /* 0xd -> 100 ms retry */
  }
  return -ETIMEDOUT;
}

/* ---- MCS encoders ------------------------------------------------------ *
 * Encoding facts (capture-verified, journal deb-audit §11/§14): command word
 * = low byte opcode | params in bits 8..10 | high bits merged from prev. */

uint32_t lggpu_mcs_sbmt(uint8_t param, uint32_t prev_word) {
  return (prev_word & 0xfffffe00u) | ((uint32_t)(param & 1) << 8) |
      LGGPU_MCS_OP_SBMT;
}

uint32_t lggpu_mcs_group_header(
    uint8_t f1,
    uint8_t f2,
    uint8_t f3,
    uint32_t prev_word) {
  return (prev_word & 0xfffff800u) | ((uint32_t)(f1 & 1) << 8) |
      ((uint32_t)(f2 & 1) << 9) | ((uint32_t)(f3 & 1) << 10) |
      LGGPU_MCS_OP_GROUP;
}

uint32_t lggpu_mcs_stscfg_header(
    uint16_t count,
    uint16_t flags,
    uint32_t prev_word) {
  /* Capture-verified formula (AppendStscfgCommand, journal §16):
   *   header = 0x89 | ((flags>>2) & 0xfff) << 8 | (count & 0xf) << 20
   * body = `count` dwords; NO high-bit merge (unlike Sbmt/Group).
   * Ring175 goldens: (4,3)->0x00300189, (0x20,4)->0x00400889,
   *                 (0x40,2)->0x00201089. */
  (void)prev_word;
  return 0x89u | (((uint32_t)(flags >> 2) & 0xfffu) << 8) |
      (((uint32_t)count & 0xfu) << 20);
}

uint32_t lggpu_mcs_append_stscfg(
    uint32_t* buf,
    uint32_t off,
    const uint32_t (*regvals)[2],
    uint32_t n,
    uint32_t prev_word) {
  /* Legacy pair-stream form kept for callers; header carries true count. */
  buf[off] = lggpu_mcs_stscfg_header((uint16_t)(2 * n), 0, prev_word);
  for (uint32_t i = 0; i < n; i++) {
    buf[off + 1 + 2 * i] = regvals[i][0];
    buf[off + 2 + 2 * i] = regvals[i][1];
  }
  return 1 + 2 * n;
}

uint32_t lggpu_mcs_append_group(
    uint32_t* buf,
    uint32_t off,
    uint8_t f1,
    uint8_t f2,
    uint8_t f3,
    const uint32_t body[6],
    uint32_t prev_word) {
  buf[off] = lggpu_mcs_group_header(f1, f2, f3, prev_word);
  for (int i = 0; i < 6; i++)
    buf[off + 1 + i] = body[i];
  return 7;
}

uint32_t lggpu_mcs_append_sbmt(
    uint32_t* buf,
    uint32_t off,
    uint8_t param,
    uint64_t payload,
    int with_payload,
    uint32_t prev_word) {
  buf[off] = lggpu_mcs_sbmt(param, prev_word);
  if (with_payload) { /* u64 payload form (kernel_obj load) */
    buf[off + 1] = (uint32_t)payload;
    buf[off + 2] = (uint32_t)(payload >> 32);
    return 3;
  }
  return 1;
}

uint32_t lggpu_mcs_cinv(uint8_t op4, uint8_t flag) {
  return 0x8bu | (((uint32_t)op4 & 0xfu) << 8) | (((uint32_t)flag & 1u) << 16);
}

uint32_t lggpu_mcs_group_hdr_lg200(uint8_t flags, uint32_t prev_word) {
  return (prev_word & 0xffff0000u) | (((uint32_t)flags & 0xffu) << 8) |
      LGGPU_MCS_OP_GROUP;
}

int lggpu_mcs_build_dispatch_v2(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_dispatch_desc* d) {
  uint32_t off = 0;
  if (d->nregvals) {
    /* The appender has no cap of its own, so the room is checked first. */
    if (1u + 2u * d->nregvals > cap)
      return -1;
    off += lggpu_mcs_append_stscfg(buf, off, d->regvals, d->nregvals, 0);
  }
  if (off + 10 > cap)
    return -1;
  /* Group: LG200 compact (16 B = hdr + 3 body).  Body semantics
   * (AppendGroupCommand base-class disasm + ring175): body[i] = grid[i]/wg[i]
   * per axis -- capture 8 = 256/32. */
  buf[off++] = lggpu_mcs_group_hdr_lg200(0x01, 0);
  for (int i = 0; i < 3; i++) {
    uint32_t g = d->grid[i] ? d->grid[i] : 1;
    uint32_t w = d->wg[i] ? d->wg[i] : 1;
    buf[off++] = (g + w - 1) / w; /* ceil(grid/wg) blocks */
  }
  buf[off++] = LGGPU_MCS_OP_WAIT; /* 0x8d */
  buf[off++] = lggpu_mcs_cinv(0xf, 0); /* 0x8b | 0xf<<8 */
  /* The Sbmt u64 is the completion SIGNAL, not a kernel address:
   * libvdd-runtime64's SubmitAqlPacketLg200 reads it from
   * vdd_kernel_dispatch_packet_s + 56 (the field BlitKernel::LaunchKernel
   * fills from vdd_signal_create) and passes it here.  The captured
   * success's value (0x400bffc00) lies in a CPU-visible pool, which is
   * where a polled signal lives.  Evidence: journal
   * kcd-shape-gate-20260927 §21/§22. */
  off += lggpu_mcs_append_sbmt(buf, off, 0, d->completion_va, 1, 0);
  buf[off++] = LGGPU_MCS_OP_WBDBAR; /* 0x16 */
  return (int)off;
}

/* Diagnostic: on a refused explicit VA, say WHO holds it.  Reading the caller's
 * own /proc/self/maps is the only way to tell "we already allocated that" from
 * "the process had it all along" -- the two have very different fixes, and both
 * showed up as a bare EEXIST.  Journal 49.1. */
static void lggpu_kcd_report_overlap(uint64_t va, uint64_t size, int why) {
  FILE* f = fopen("/proc/self/maps", "r");
  char line[512];
  if (!f) {
    fprintf(stderr, "     maps: unreadable (%d)\n", why);
    return;
  }
  while (fgets(line, sizeof line, f)) {
    unsigned long long lo, hi;
    if (sscanf(line, "%llx-%llx", &lo, &hi) != 2)
      continue;
    if (hi > va && lo < va + size)
      fprintf(
          stderr,
          "     maps: 0x%llx-0x%llx overlaps [0x%llx,0x%llx): %s",
          lo,
          hi,
          (unsigned long long)va,
          (unsigned long long)(va + size),
          line + 0);
  }
  fclose(f);
}

int lggpu_kcd_alloc_map(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size) {
  /* UAPI facts (work/kcdprobe/kcd_ioctl.h): alloc = {va_addr, size, handle,
   * mmap_offset(out), gpu_id, flags}; map = {handle, device_ids_array_ptr,
   * n_devices, n_success}. */
  struct {
    uint64_t va_addr, size, handle, mmap_offset;
    uint32_t gpu_id, flags;
  } a;
  struct {
    uint64_t handle, dev_ids_ptr;
    uint32_t n_devices, n_success;
  } m;
  uint32_t dev_id = dev->gpu_id;

  memset(&a, 0, sizeof a);
  a.va_addr = gpu_va;
  a.size = size;
  a.gpu_id = dev->gpu_id;
  a.flags = 0xc0000004u; /* measured from live stack ALLOC args */
  /* No low-address floor.  We used to refuse gpu_va < 4 GiB here, but that was
   * our invention, not the UAPI's: the vendor runtime allocates its own kernel
   * objects in the 1..4 GiB aperture (captured: low 0x4005c000 against high
   * 0x13e801c000, delta 0xfe7c0000) and its alias page registers exactly those
   * windows.  Every non-empty alias segment we built stayed above 4 GiB, and
   * the CP stalled on all of them while an empty segment ran clean (journal
   * 38/43/44/ 48).  Alignment, size and overflow are still checked, and
   * MAP_FIXED_NOREPLACE still refuses any address already in use. */
  if ((gpu_va & 0x3fffu) || !size || size > SIZE_MAX ||
      gpu_va > UINT64_MAX - size)
    return -EINVAL;
  /* userptr form (confirmed live): mmap_offset carries a USER pointer to
   * backing memory; the mapping IS the buffer (no /dev/kcd mmap needed). */
  /* Identity form (real stack: mmap_offset == va_addr).  A fixed mapping must
   * fail if the address is occupied: MAP_FIXED silently discards any existing
   * mapping there, including process data unrelated to this allocation. */
#ifndef MAP_FIXED_NOREPLACE
  return -ENOTSUP;
#else
  void* user = mmap(
      (void*)(uintptr_t)gpu_va,
      (size_t)size,
      PROT_READ | PROT_WRITE,
      MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
      -1,
      0);
  if (user == MAP_FAILED) {
    if (errno == EEXIST)
      lggpu_kcd_report_overlap(gpu_va, size, errno);
    return -errno;
  }
  if ((uint64_t)(uintptr_t)user != gpu_va) {
    munmap(user, (size_t)size); /* old kernel ignored NOREPLACE */
    return -EEXIST;
  }
  a.mmap_offset = (uint64_t)(uintptr_t)user;
  if (ioctl(dev->kfd, LGKCD_IOC_ALLOC_MEMORY, &a)) {
    int e = -errno;
    munmap(user, (size_t)size);
    return e;
  }
  memset(&m, 0, sizeof m);
  m.handle = a.handle;
  m.dev_ids_ptr = (uint64_t)(uintptr_t)&dev_id;
  m.n_devices = 1;
  if (ioctl(dev->kfd, LGKCD_IOC_MAP_MEMORY, &m)) {
    int e = -errno;
    struct {
      uint64_t handle;
    } f = {a.handle};
    ioctl(dev->kfd, LGKCD_IOC_CMD(0x17, 8, 1), &f);
    munmap(user, (size_t)size);
    return e;
  }
  bo->gpu_va = gpu_va;
  bo->size = size;
  bo->alloc_handle = a.handle;
  bo->cpu = user; /* userptr: mapping is the buffer */
  return 0;
#endif
}

/* Memory types for a driver-allocated BO (kcd_ioctl.h:298-305).  Measured, not
 * inferred: the vendor runtime's own ALLOC_MEMORY_OF_GPU arguments are in every
 * tracer capture, and all 41 of them are byte-identical across two independent
 * runs (loonggpu-re/journal/lg200/kcd-kernel-object-20260927.md §106).  That
 * table is what fixes which side of an alias pair is which: the LOW twin of a
 * translated region is USERPTR (its mmap_offset is the user pointer), the HIGH
 * twin the alias translates onto is VRAM with PUBLIC set. */
// clang-format off
#define LGKCD_ALLOC_GTT 0xc0000002u /* GTT | WRITABLE | EXECUTABLE        */
#define LGKCD_ALLOC_VRAM 0xe0000001u /* VRAM | PUBLIC | EXECUTABLE | WRITABLE \
                                      */
// clang-format on

/* Driver-allocated BO shared by the two entry points below.  Unlike alloc_map,
 * the pages belong to the kernel, so mmap_offset is 0 on the way in and the
 * kernel's own offset comes back; a mistyped flags word that still said USERPTR
 * would be refused with EINVAL there rather than quietly handing back a buffer
 * we cannot write. */
static int lggpu_kcd_alloc_driver(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size,
    uint32_t flags) {
  struct {
    uint64_t va_addr, size, handle, mmap_offset;
    uint32_t gpu_id, flags;
  } a;
  struct {
    uint64_t handle, dev_ids_ptr;
    uint32_t n_devices, n_success;
  } m;
  uint32_t dev_id = dev->gpu_id;
  void* user;

  memset(&a, 0, sizeof a);
  a.va_addr = gpu_va;
  a.size = size;
  a.gpu_id = dev->gpu_id;
  a.flags = flags;
  a.mmap_offset = 0; /* to KCD: userptr only; from KCD: mmap offset */
  if ((gpu_va & 0x3fffu) || !size || size > SIZE_MAX ||
      gpu_va > UINT64_MAX - size || dev->drm_fd < 0)
    return -EINVAL;
  if (ioctl(dev->kfd, LGKCD_IOC_ALLOC_MEMORY, &a))
    return -errno;
  user = mmap(
      NULL,
      (size_t)size,
      PROT_READ | PROT_WRITE,
      MAP_SHARED,
      dev->drm_fd,
      (off_t)a.mmap_offset);
  if (user == MAP_FAILED) {
    int e = -errno;
    struct {
      uint64_t handle;
    } f = {a.handle};
    ioctl(dev->kfd, LGKCD_IOC_CMD(0x17, 8, 1), &f);
    return e;
  }
  memset(&m, 0, sizeof m);
  m.handle = a.handle;
  m.dev_ids_ptr = (uint64_t)(uintptr_t)&dev_id;
  m.n_devices = 1;
  if (ioctl(dev->kfd, LGKCD_IOC_MAP_MEMORY, &m)) {
    int e = -errno;
    struct {
      uint64_t handle;
    } f = {a.handle};
    ioctl(dev->kfd, LGKCD_IOC_CMD(0x17, 8, 1), &f);
    munmap(user, (size_t)size);
    return e;
  }
  bo->gpu_va = gpu_va;
  bo->size = size;
  bo->alloc_handle = a.handle;
  bo->cpu = user;
  /* One line per allocation so two launchers can be diffed call by call.  The
   * size and VA are what the CP resolves, and a launcher that allocates the
   * same buffers in a different order or size is not doing the same thing even
   * when every argument it passes is identical. */
  if (getenv("LGGPU_KCD_ALLOC_TRACE"))
    fprintf(
        stderr,
        "lggpu: ALLOC va=0x%llx size=0x%llx flags=0x%08x handle=%llu\n",
        (unsigned long long)gpu_va,
        (unsigned long long)size,
        flags,
        (unsigned long long)a.handle);
  return 0;
}

int lggpu_kcd_alloc_gtt(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size) {
  /* The event page must be one of these: the kernel has to kmap it, and
   * loonggpu_lgkcd_gpuvm_map_gtt_bo_to_kernel() refuses a userptr BO outright
   * ("userptr can't be mapped to kernel"). */
  return lggpu_kcd_alloc_driver(dev, bo, gpu_va, size, LGKCD_ALLOC_GTT);
}

int lggpu_kcd_alloc_vram(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size) {
  /* The GPU-side twin of a translated region.  PUBLIC+VRAM is refused on a
   * small BAR ("Alloc host visible vram on small bar is not allowed",
   * lgkcd/kcd_chardev.c:807), so where the vendor's runtime uses this type a
   * refusal is loud and immediate rather than a silent downgrade. */
  return lggpu_kcd_alloc_driver(dev, bo, gpu_va, size, LGKCD_ALLOC_VRAM);
}

int lggpu_kcd_alloc_vram_private(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo,
    uint64_t gpu_va,
    uint64_t size) {
  /* VRAM|WRITABLE with PUBLIC and EXECUTABLE clear -- the exact type the
   * vendor's runtime gives the per-queue scratch object (131072 B at
   * 0x13c8c00000, flags 0x80000001 in the oracle run's ALLOC table; the
   * direct dispatch stream names it in its sel=0x40/sel=0x60 records).
   * loonggpu-re journal §167.2. */
  return lggpu_kcd_alloc_driver(dev, bo, gpu_va, size, 0x80000001u);
}

int lggpu_kcd_free_unmap(
    struct lggpu_kcd_device* dev,
    struct lggpu_kcd_bo* bo) {
  struct {
    uint64_t handle, dev_ids_ptr;
    uint32_t n_devices, n_success;
  } u;
  uint32_t dev_id = dev->gpu_id;
  struct {
    uint64_t handle;
  } f = {bo->alloc_handle};
  if (bo->cpu)
    munmap(bo->cpu, (size_t)bo->size);
  memset(&u, 0, sizeof u);
  u.handle = bo->alloc_handle;
  u.dev_ids_ptr = (uint64_t)(uintptr_t)&dev_id;
  u.n_devices = 1;
  ioctl(dev->kfd, LGKCD_IOC_UNMAP_MEMORY, &u);
  return ioctl(dev->kfd, LGKCD_IOC_CMD(0x17, 8, 1), &f) ? -errno : 0;
}

/* .kd fabrication (state.md §0.2): 96 B descriptor, formulas measured on
 * 4622/4622 real descriptors. */
uint32_t lggpu_kd_resource_word(uint32_t sgpr, uint32_t vgpr) {
  uint32_t s = (sgpr + 7) / 8; /* ceil(sgpr/8) */
  uint32_t v = (vgpr + 3) / 4; /* ceil(vgpr/4) */
  return (s << 6) | v; /* bits[15:11] = 0 */
}

uint32_t lggpu_kd_roundup_pow2(uint32_t v) {
  uint32_t r = 1;
  if (!v)
    return 0;
  /* v > 2^31 has no power of two at or above it in 32 bits; without this the
   * shift wraps to 0 and `0 < v` loops forever. */
  if (v > 0x80000000u)
    return 0;
  while (r < v)
    r <<= 1;
  return r;
}

void lggpu_kd_build(uint8_t out96[96], const struct lggpu_kd_params* p) {
  memset(out96, 0, 96);
  uint32_t magic = 0x00000fac; /* +0x00 version/magic (4622/4622) */
  memcpy(out96 + 0x00, &magic, 4);
  memcpy(out96 + 0x18, &p->private_size, 4);
  memcpy(out96 + 0x1c, &p->lds_size, 4);
  /* +0x20 entry = PC-relative: prog_va - (kd_va + 0x20) (R81) */
  int64_t rel = (int64_t)p->prog_va - (int64_t)(p->kd_va + 0x20);
  uint32_t rel32 = (uint32_t)(rel & 0xffffffffu);
  memcpy(out96 + 0x20, &rel32, 4);
  uint32_t rw = lggpu_kd_resource_word(p->sgpr, p->vgpr);
  memcpy(out96 + 0x30, &rw, 4);
  /* +0x34 is not a formula field: across every descriptor in the vendor
   * corpus it is 0x77 (4536/4622) or 0x76 (86), and the discriminator between
   * those two is not identified (journal §171).  Leaving it zero -- which is
   * what this builder did -- loses bits the CP is handed after VDD's patch
   * (journal §170.2 turns the template word into 0x083c2077 for the oracle
   * launch, and a zero template gives 0x083c2000 instead). */
  uint32_t kd34 = LGGPU_KD_CFG34_CONST;
  memcpy(out96 + 0x34, &kd34, 4);
}

void lggpu_kcd_direct_from_queue_object(
    const uint8_t* page,
    struct lggpu_mcs_direct_desc* d) {
  /* Offsets from the vendor's own page (journal §170.3); the offline test
   * feeds the captured head bytes, so a wrong offset cannot pass. */
  uint32_t cfg0, cfg1, size, flags;
  uint64_t plain;
  memcpy(&cfg0, page + 0x68, 4);
  memcpy(&cfg1, page + 0x6c, 4);
  memcpy(&plain, page + 0x80, 8);
  memcpy(&size, page + 0x78, 4);
  memcpy(&flags, page + 0x7c, 4);
  d->cfg_agent[0] = cfg0;
  d->cfg_agent[1] = cfg1;
  d->scratch_va = plain;
  d->scratch_size = size;
  d->scratch_flags = flags;
}

uint32_t lggpu_kcd_queue_object_agent90(const uint8_t* page) {
  uint32_t w;
  memcpy(&w, page + 0x90, 4);
  return w & 0x1fu;
}

uint32_t lggpu_mcs_wg_pack(const uint32_t wg[3]) {
  /* Disassembly 0x3d220..0x3d234: bstrins packs (wg.y-1)&0x3ff at bit 10 and
   * (wg.z-1)&0x3ff at bit 20 on top of (wg.x-1).  Values come straight from
   * the AQL packet's u16 fields, so a zero-sized axis packs 0x3ff. */
  uint32_t x = (wg[0] ? wg[0] : 1u) - 1u;
  uint32_t y = (wg[1] ? wg[1] : 1u) - 1u;
  uint32_t z = (wg[2] ? wg[2] : 1u) - 1u;
  return (x & 0x3ffu) | ((y & 0x3ffu) << 10) | ((z & 0x3ffu) << 20);
}

int lggpu_mcs_build_direct(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_direct_desc* d) {
  /* Record order and headers are byte-for-byte the captured vendor stream
   * (loonggpu-re journal §167.2).  Stscfg header = 0x89 | ((sel>>2)<<8) |
   * (count<<20); the sel=0x50 (0x14<<8) and sel=0x58 (0x16<<8) values are
   * the same formula the VDD decompile gives.  Group header flags are the
   * descriptor's bits [11:9] packed low-to-high: 0xfac -> 0x787, 0x220 ->
   * 0x187, which is how the two captured streams differ. */
  uint32_t off = 0;
  if (cap < 36)
    return -1;
#define STSCFG(sel, n) \
  (0x89u | ((((uint32_t)(sel)) >> 2) << 8) | ((uint32_t)(n) << 20))
  buf[off++] = STSCFG(0x04, 3);
  buf[off++] = lggpu_mcs_wg_pack(d->wg);
  buf[off++] = d->cfg_agent[0];
  buf[off++] = d->cfg_agent[1];
  buf[off++] = STSCFG(0x20, 4);
  buf[off++] = (uint32_t)d->entry_va;
  buf[off++] = (uint32_t)(d->entry_va >> 32);
  buf[off++] = d->entry_cfg30;
  buf[off++] = d->entry_cfg34;
  /* The vendor's own ring capture (~/lacpt.dump/queue_ring_1228_1_q0.bin, 22
   * dwords) decodes with this same STSCFG formula into exactly three groups:
   *   STSCFG(0x04,3)  wg_pack, agent0, agent1
   *   STSCFG(0x20,4)  entry_lo, entry_hi, cfg30, cfg34
   *   STSCFG(0x40,2)  scratch_lo, scratch_hi        <- TWO words, no size/flags
   * and it never emits 0x50/0x58/0x60/0x68.  Our builder emits 35 dwords
   * because it adds those four groups (kernel_obj, kernarg, scratch_va,
   * private_word). ORT_LGGPU_KCD_STREAM_VENDOR=1 emits the vendor's form
   * instead, with our values in the same slots (journal section 458). */
  if (getenv("ORT_LGGPU_KCD_STREAM_VENDOR") != NULL) {
    buf[off++] = STSCFG(0x40, 2);
    buf[off++] = (uint32_t)(d->scratch_va | (1ull << 63));
    buf[off++] = (uint32_t)((d->scratch_va | (1ull << 63)) >> 32);
  } else {
    buf[off++] = STSCFG(0x40, 4);
    buf[off++] = (uint32_t)(d->scratch_va | (1ull << 63));
    buf[off++] = (uint32_t)((d->scratch_va | (1ull << 63)) >> 32);
    buf[off++] = (uint32_t)d->scratch_size;
    buf[off++] = d->scratch_flags;
    buf[off++] = STSCFG(0x50, 2);
    buf[off++] = (uint32_t)d->kernel_obj_va;
    buf[off++] = (uint32_t)(d->kernel_obj_va >> 32);
    buf[off++] = STSCFG(0x58, 2);
    buf[off++] = (uint32_t)d->kernarg_va;
    buf[off++] = (uint32_t)(d->kernarg_va >> 32);
    buf[off++] = STSCFG(0x60, 2);
    buf[off++] = (uint32_t)d->scratch_va;
    buf[off++] = (uint32_t)(d->scratch_va >> 32);
    buf[off++] = STSCFG(0x68, 1);
    buf[off++] = d->private_word;
  }
  buf[off++] =
      lggpu_mcs_group_hdr_lg200((uint8_t)((d->desc_flags >> 9) & 7u), 0);
  for (int i = 0; i < 3; i++) {
    uint32_t g = d->grid[i] ? d->grid[i] : 1;
    uint32_t w = d->wg[i] ? d->wg[i] : 1;
    buf[off++] = (g + w - 1) / w;
  }
  buf[off++] = LGGPU_MCS_OP_WAIT; /* 0x8d */
  buf[off++] = lggpu_mcs_cinv(0xf, 0); /* 0xf8b */
  off += lggpu_mcs_append_sbmt(buf, off, 0, d->completion_va, 1, 0);
  buf[off++] = LGGPU_MCS_OP_WBDBAR; /* 0x16 */
  /* ORT_LGGPU_KCD_DUMP_STREAM=1 prints the dwords actually sent.  A working
   * launch (the probe, which reaches the kernel) and a launch whose stream is
   * fetched but whose shader never stores (vend_replay) produce two dumps that
   * can then be diffed field by field -- that difference is the answer to "why
   * does the shader not run" (journal section 465). */
  if (getenv("ORT_LGGPU_KCD_DUMP_STREAM") != NULL) {
    fprintf(stderr, "stream[%u]:", (unsigned)off);
    for (uint32_t i = 0; i < off; i++)
      fprintf(stderr, " %08x", buf[i]);
    fprintf(
        stderr,
        "\n  entry=%#llx kobj=%#llx karg=%#llx scratch=%#llx size=%llu "
        "flags=%#x cfg30=%#x cfg34=%#x wg=%u,%u,%u grid=%u,%u,%u\n",
        (unsigned long long)d->entry_va,
        (unsigned long long)d->kernel_obj_va,
        (unsigned long long)d->kernarg_va,
        (unsigned long long)d->scratch_va,
        (unsigned long long)d->scratch_size,
        d->scratch_flags,
        d->entry_cfg30,
        d->entry_cfg34,
        d->wg[0],
        d->wg[1],
        d->wg[2],
        d->grid[0],
        d->grid[1],
        d->grid[2]);
  }
#undef STSCFG
  return (int)off;
}

void lggpu_kd_build_dispatch(
    uint8_t out96[96],
    const struct lggpu_kd_dispatch_params* p) {
  /* The in-memory form the runtime hands to dispatch (captured after-form;
   * journal §167.2).  Unlike lggpu_kd_build() this is NOT the .kd file
   * record: +0x20 is the ABSOLUTE entry VA, and the geometry fields mirror
   * the AQL packet, not the on-disk descriptor. */
  memset(out96, 0, 96);
  uint32_t magic = 0x00000fac;
  memcpy(out96 + 0x00, &magic, 4);
  for (int i = 0; i < 3; i++) {
    uint16_t wg = (uint16_t)p->wg[i];
    memcpy(out96 + 0x04 + 2 * i, &wg, 2);
  }
  for (int i = 0; i < 3; i++)
    memcpy(out96 + 0x0c + 4 * i, &p->grid[i], 4);
  memcpy(out96 + 0x18, &p->private_word, 4);
  memcpy(out96 + 0x20, &p->entry_va, 8);
  memcpy(out96 + 0x28, &p->kernarg_va, 8);
  memcpy(out96 + 0x30, &p->cfg30, 4);
  memcpy(out96 + 0x34, &p->cfg34, 4);
}

void lggpu_kd_patch_dispatch(
    uint8_t out96[96],
    const uint32_t wg[3],
    uint32_t private_word,
    uint32_t agent90) {
  uint32_t w30, w34, desc1c;
  memcpy(&w30, out96 + 0x30, 4);
  memcpy(&w34, out96 + 0x34, 4);
  memcpy(&desc1c, out96 + 0x1c, 4);

  /* +0x30 (0x3d2a4..0x3d2d4) */
  if (private_word)
    w30 = (w30 & ~(0x1fu << 23)) | ((agent90 & 0x1fu) << 23);
  uint32_t gran = ((desc1c * 8u + 0x3f8u) >> 10) & 0x7ffu;
  w30 = (w30 & ~(0x7ffu << 10)) | (gran << 10);

  /* +0x34 (0x3d2d8..0x3d320) */
  w34 = (w34 & ~0x3000u) | 0x2000u; /* bits[13:12] = 2 */
  uint32_t keep = w34 & 0x7c02fffu;
  uint32_t prod =
      (wg[0] ? wg[0] : 1u) * (wg[1] ? wg[1] : 1u) * (wg[2] ? wg[2] : 1u);
  uint32_t hi = (prod << 22) + 0x7c00000u; /* only bits >=27 survive */
  w34 = (hi & ~0x7ffffffu) | keep;
  w34 |= 0x3c0000u;

  memcpy(out96 + 0x30, &w30, 4);
  memcpy(out96 + 0x34, &w34, 4);
}

int lggpu_kcd_build_direct_launch(
    const struct lggpu_kcd_direct_inputs* in,
    uint32_t* buf,
    uint32_t cap) {
  struct lggpu_kd_dispatch_params dp;
  struct lggpu_mcs_direct_desc dd;
  if (!in || !in->desc_out || !buf)
    return -1;
  /* Emit the vendor's own 22-dword ring packet verbatim, replacing only the
   * code entry.  Every other word (wg_pack, agent, cfg30, cfg34, group header,
   * scratch) stays exactly as captured, which is the one form of replication
   * that does not require knowing what those coupled fields mean (journal
   * section 669, and work/vendor-tensile/re doc section 11). */
  const char* rp = getenv("ORT_LGGPU_KCD_RAW_PACKET");
  if (rp != NULL && rp[0] != '\0') {
    FILE* rf = fopen(rp, "rb");
    if (rf == NULL)
      return -5;
    uint32_t raw[22];
    const size_t got = fread(raw, 4, 22, rf);
    fclose(rf);
    if (got < 22)
      return -5;
    if (cap < 22)
      return -1;
    memcpy(buf, raw, sizeof raw);
    buf[5] = (uint32_t)in->entry_va; /* +0x14 entry_lo */
    buf[6] = (uint32_t)(in->entry_va >> 32); /* +0x18 entry_hi */
    return 22;
  }
  memset(&dp, 0, sizeof dp);
  dp.entry_va = in->entry_va;
  dp.kernarg_va = in->kernarg_va;
  memcpy(dp.wg, in->wg, sizeof dp.wg);
  memcpy(dp.grid, in->grid, sizeof dp.grid);
  dp.private_word = lggpu_kd_roundup_pow2(in->private_size);
  dp.cfg30 = lggpu_kd_resource_word(in->sgpr, in->vgpr);
  /* Bits 16..23 of cfg30 are the WORK-GROUP'S WAVE COUNT, not a user-SGPR
     preload count.  The two vendor descriptors captured together settle it:
     the fp32 GEMM, whose group is 8 waves, carries cfg30 = 0x000802df (0x08 in
     those bits) and the SetZero kernel carries cfg30 = 0x001000c3 (0x10), while
     neither image has any user-SGPR table (the .kd is zero from +0x38 on).  The
     knob below used to be documented as a preload count, so writing 60 into it
     claimed 60 waves per group and reset the GPU four times (journal section
     199).  It is kept, with the meaning corrected, as WAVES_PER_GROUP. */
  const char* wp = getenv("ORT_LGGPU_KCD_WAVES_PER_GROUP");
  if (wp != NULL && wp[0] != '\0') {
    const long v = strtol(wp, NULL, 0);
    if (v > 0 && v <= 64)
      dp.cfg30 = (dp.cfg30 & ~(0xffu << 16)) | ((uint32_t)v << 16);
  }
  dp.cfg34 = LGGPU_KD_CFG34_CONST;
  /* The vendor's own ring stream carries cfg30/cfg34 = 0x103 / 0x103c2024,
   * which are NOT the .kd's +0x30/+0x34 (0x2df / 0x3c0076) -- the stream and
   * the descriptor keep different words in those two slots.  These knobs let a
   * replay send the stream's values without touching the descriptor (journal
   * section 464). */
  const char* c30 = getenv("ORT_LGGPU_KCD_CFG30");
  if (c30 != NULL && c30[0] != '\0')
    dp.cfg30 = (uint32_t)strtoul(c30, NULL, 0);
  const char* c34 = getenv("ORT_LGGPU_KCD_CFG34");
  if (c34 != NULL && c34[0] != '\0')
    dp.cfg34 = (uint32_t)strtoul(c34, NULL, 0);
  /* A captured descriptor is the payload itself: the vendor's own words carry
   * the geometry this launcher has no formula for (cfg30 bits 16..23 = 8 waves
   * per group, cfg34 = 0x403c2076 with sgpr 60 / 32 lanes / vgpr 118).  When
   * the caller passes one, keep every word and only re-point the two addresses
   * that depend on where our launcher placed the code and arguments.
   * Manufacturing would overwrite exactly the fields the capture exists to
   * preserve. */
  const char* prebuilt = getenv("ORT_LGGPU_KCD_PREBUILT_KD");
  if (prebuilt != NULL && prebuilt[0] != '\0') {
    uint8_t captured[256];
    FILE* f = fopen(prebuilt, "rb");
    if (f == NULL)
      return -2;
    const size_t got = fread(captured, 1, sizeof captured, f);
    fclose(f);
    /* desc_out is a 96-byte descriptor by contract (lggpu_kcd.h).  A longer
     * capture is not this format, and truncating it would rewrite words the
     * stream reads. */
    if (got < 0x38 || got > 0x60) {
      fprintf(
          stderr,
          "lggpu: ORT_LGGPU_KCD_PREBUILT_KD %s is %zu bytes, want 0x38..0x60\n",
          prebuilt,
          got);
      return -2;
    }
    /* desc_out is a reused slot buffer: a short file would leave the tail of
     * the previous descriptor in the words the stream reads. */
    memset(in->desc_out, 0, 96);
    memcpy(in->desc_out, captured, got);
    uint64_t entry = in->entry_va, karg = in->kernarg_va;
    memcpy(in->desc_out + 0x20, &entry, 8);
    memcpy(in->desc_out + 0x28, &karg, 8);
    /* The user-SGPR count lives in cfg30 bits 16..23 and the capture carries 8
     * there (8), which is the group's WAVE COUNT (see the note at the resource
     * word above), not a preload count.  Overwriting it with 60 made the driver
     * claim a 60-wave group and reset the GPU.  Kept behind the corrected name
     * so a future experiment can vary the wave count without re-deriving this.
     */
    const char* wg = getenv("ORT_LGGPU_KCD_WAVES_PER_GROUP");
    if (wg != NULL && wg[0] != '\0') {
      const long v = strtol(wg, NULL, 0);
      if (v > 0 && v <= 64) {
        uint32_t cfg30;
        memcpy(&cfg30, in->desc_out + 0x30, 4);
        cfg30 = (cfg30 & ~(0xffu << 16)) | ((uint32_t)v << 16);
        memcpy(in->desc_out + 0x30, &cfg30, 4);
      }
    }
  } else {
    lggpu_kd_build_dispatch(in->desc_out, &dp);
  }
  /* Declare the work-group shared-memory window before patching, because the
   * resource word's granularity field is derived from this same word.  Without
   * it the firmware sizes the group's LDS region from whatever the template
   * holds (zero), and a kernel that stages operands or spills registers in
   * scratch runs past its own window and faults the GPU (journal section 77).
   */
  if (in->lds_size) {
    uint32_t lds = in->lds_size;
    memcpy(in->desc_out + 0x1c, &lds, 4);
  }
  /* The patch derives the resource word from wg/private, which is right for a
   * manufactured descriptor and wrong for a captured one: it would overwrite
   * the vendor's own cfg30/cfg34.  A captured descriptor is already complete.
   */
  if (prebuilt == NULL || prebuilt[0] == '\0')
    lggpu_kd_patch_dispatch(in->desc_out, dp.wg, dp.private_word, in->agent90);

  memset(&dd, 0, sizeof dd);
  dd.entry_va = in->entry_va;
  dd.kernel_obj_va = in->kernel_obj_va;
  dd.kernarg_va = in->kernarg_va;
  dd.scratch_va = in->scratch_va;
  dd.scratch_size = in->scratch_size;
  dd.scratch_flags = in->scratch_flags;
  dd.cfg_agent[0] = in->cfg_agent[0];
  dd.cfg_agent[1] = in->cfg_agent[1];
  dd.private_word = dp.private_word;
  dd.desc_flags = in->desc_flags;
  memcpy(dd.grid, in->grid, sizeof dd.grid);
  memcpy(dd.wg, in->wg, sizeof dd.wg);
  dd.completion_va = in->completion_va;
  /* the stream must carry what the descriptor actually holds */
  memcpy(&dd.entry_cfg30, in->desc_out + 0x30, 4);
  memcpy(&dd.entry_cfg34, in->desc_out + 0x34, 4);
  return lggpu_mcs_build_direct(buf, cap, &dd);
}

int lggpu_mcs_build_dispatch(
    uint32_t* buf,
    uint32_t cap,
    const struct lggpu_mcs_dispatch_desc* d,
    uint32_t prev_word) {
  uint32_t off = 0, w;
  uint32_t body[6];
  if (d->nregvals) {
    /* Checked before the write: lggpu_mcs_append_stscfg has no cap. */
    if (1u + 2u * d->nregvals > cap)
      return -1;
    w = lggpu_mcs_append_stscfg(buf, off, d->regvals, d->nregvals, prev_word);
    prev_word = buf[off];
    off += w;
  }
  /* Group body: capture order {?, blk_x, blk_y, …}; block counts =
   * ceil(grid/wg) per axis (measured builder semantics). */
  body[0] = 8; /* capture-form word */
  body[1] = (d->wg[0] + d->grid[0] - 1) / d->grid[0];
  body[2] = (d->wg[1] + d->grid[1] - 1) / d->grid[1];
  body[3] = d->grid[2] ? d->grid[2] : 1;
  body[4] = d->grid[0];
  body[5] = d->wg[0];
  w = lggpu_mcs_append_group(buf, off, 1, 0, 0, body, prev_word);
  prev_word = buf[off];
  off += w;
  (void)d->completion_va;
  (void)d->kernarg_va;
  (void)d->kernel_obj;
  if (off + 3 > cap)
    return -1;
  w = lggpu_mcs_append_sbmt(buf, off, 0, d->kernel_obj, 1, prev_word);
  off += w;
  return (int)off;
}
