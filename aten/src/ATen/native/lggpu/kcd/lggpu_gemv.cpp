// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: criterion_gemv.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include <ATen/native/lggpu/lggpu_backend.h>

namespace at::native::lggpu {

// ---------------------------------------------------------------- device/host
// criterion Measured constants, all from this board (LG200, KCD launcher, GEMM
// images in $LGGPU_KERNEL_DIR):
//
//   dispatch overhead   0.24 ms per KCD dispatch   (G3: add at 0.274 ms/op
//   total) int8 gemm32         ~5 ns/MAC                  (G4: 1024x1792x1024
//   in 11.1 ms
//                                                   = 3.67 GMAC -> 0.30 Tops)
//   fp32 fgemm32 gid    ~0.25 ns/flop              (G5: 256x1024x256 in 29 ms)
//   CPU int8 matmul     ~7.7 ns/MAC                (G4: 1024x1792x1024 in 714.6
//   ms) CPU fp32 mm         ~56 ns/flop                (G5: 256x1024x256
//   in 19.2 ms)
//
// The criterion is deliberately one line per operator so a reader can check it
// against the numbers above.  It only decides what to TRY; the caller still
// verifies nothing -- correctness is the host reference, not this estimate.
bool device_preferred_int8_gemm(int64_t m, int64_t k, int64_t n) {
  if (m <= 0 || k <= 0 || n <= 0)
    return false;
  if ((m % 64) || (n % 64) || (k % 16))
    return false;
  if ((m / 64) * (n / 64) > 2048)
    return false;
  const double macs = static_cast<double>(m) * k * n;
  // The two per-MAC constants below are WRONG by 20x (host) and 600x (device),
  // measured 2026-11-26: the device runs the provider gemm32 at 8.0e-3 ns/MAC
  // (1024^3 in 8.445 ms) and the CPU at 0.25-0.57 ns/MAC (64^3 0.065 ms).  They
  // are kept anyway because the decision they produce is still the better one
  // at the shapes we can measure, and because a re-calibration was tried and
  // lost:
  //   64^3         old model -> device 0.312 ms   new model -> host path 0.334
  //   ms 128^3        old -> device 0.392 (1.08x)     new -> device 0.392
  //   256x1024x256 old -> device 0.815 (46.9x)     new -> device 0.834
  //   1024^3       old -> device 8.6   (57.9x)     new -> device 8.445
  // Why the new model lost at 64^3: it compared against the pure CPU number
  // (0.065 ms), but this backend's host FALLBACK costs ~0.33 ms there because
  // it copies the tensor to the CPU and back (three .to() calls on 4 KiB
  // tensors). A correct model therefore needs the fallback-path cost, not the
  // CPU kernel's, and its break-even moves to ~3.6e5 MACs.  That is a
  // calibration job with its own validation grid; until then the shipped pair
  // stays, and the honest statement is that a device/host decision within ~2x
  // of break-even is not predictable to better than 10% here.  (Open item in
  // STATUS.md.)
  const double device_ms = 0.24 + macs * 5e-6; // 5 ns/MAC + one dispatch
  const double host_ms = macs * 7.7e-6; // CPU int8 matmul, measured
  return device_ms < host_ms * 0.9;
}

bool device_preferred_fp32_gemm(int64_t m, int64_t k, int64_t n) {
  if (m <= 0 || k <= 0 || n <= 0)
    return false;
  if ((m % 64) || (n % 64))
    return false;
  return ::lggpu::rt::gemm::fp32_gemm_cost_preferred(m, k, n);
}

// Decode GEMV (m = 1).
bool device_preferred_gemv1(int64_t n, int64_t k) {
  if (n <= 0 || k <= 0)
    return false;
  const int64_t k_tier = ::lggpu::rt::gemv::pick_v12_tier(k);
  if (k_tier == 0)
    return false;
  // LGGPU_TORCH_GEMV=0/1 forces the arm off/on; anything else lets the numbers
  // below decide.  The forcing knobs exist because this path is what the G6
  // numbers are measured with, not because the default needs them.
  if (Cfg().gemv_force == 0)
    return false;
  if (Cfg().gemv_force == 1)
    return true;
  // All constants measured on this board (LG200, one KCD dispatch per op,
  // images gemv_i8_f32_v7/v9_k<K>.lgb; tables in work/gate0/G6-decode-gemv.md):
  //   dispatch floor      0.045 ms
  //   device, 1 col/lane  3.3-3.8 GB/s   -> 0.26-0.30 ms/MB
  //   device, 4 col/lane  6.0-8.2 GB/s   -> 0.12-0.17 ms/MB
  //   CPU (this op)       0.294 ms/MB    -> 3.4 GB/s
  const int64_t n_pad = ((n + 31) / 32) * 32;
  const double mb_real = static_cast<double>(n) * static_cast<double>(k) / 1e6;
  const double mb_pad =
      static_cast<double>(n_pad) * static_cast<double>(k_tier) / 1e6;
  const double rate_gbps = (n_pad > 2048) ? 10.0 : 8.0;
  const double device_ms = 0.045 + mb_pad / rate_gbps;
  const double host_ms = 0.294 * mb_real;
  return device_ms < host_ms * 0.9;
}

// Decode GEMV: m = 1, int8 weights, fp32 activation, per-column scale.
// One work-item per output row, which is the shape kernels/kg8v.cl documents as
// the right one for decode: every weight byte is read exactly once per token,
// so the tile GEMM's re-reading of each B tile (once per row partition) is what
// makes it useless at m = 1.
GemvArena g_gemv;

bool EnsureG(GemvArena& g, BoCtx** bo, size_t* have, size_t want) {
  (void)g;
  if (*bo != nullptr && *have >= want)
    return true;
  if (*bo != nullptr)
    g_pool.free_ctx(*bo);
  *bo = g_pool.alloc(want);
  if (*bo == nullptr)
    return false;
  *have = want;
  return true;
}

bool LaunchGemv1(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va,
    uint64_t y_va) {
  if (n <= 0 || k <= 0)
    return false;
  // Provider-shaped path first (kernel gemv_i8_f32_v7.cl).  The row-cooperative
  // kernels below read the whole activation vector once per output row, which
  // is n*k*4 bytes of extra requests on top of the n*k weight bytes; v7 gives
  // each lane one column so X becomes a broadcast.  LGGPU_TORCH_GEMV_KERNEL=v6
  // keeps the old shape for A/B against the numbers in G6-decode-gemv.md.
  {
    const char* want = Cfg().gemv_kernel;
    const bool v6 = want != nullptr && want[0] == 'v' && want[1] == '6';
    // SPLITTING WIDE OUTPUTS WAS TRIED AND REFUTED (G7-perf.md 47.2):
    // dispatching the head as three 74 MiB column slabs keeps the total packed
    // bytes identical, so it does not move the wall at all -- it only adds
    // failure points.  Measured: past=0 unchanged (296.5 ms, lm_head 32.1
    // vs 28.5) but past=512 got worse (611.3 vs 458.8 ms, lm_head 97.2 vs 68.8)
    // because the 27-32 MB packs of the other layers started failing too.  The
    // constraint is the TOTAL packed bytes, not the largest single request.
    if (!v6 && LaunchGemv7(n, k, w, x, scale, y, scale_va, y_va))
      return true;
    // Say so: a silent fall-through here is indistinguishable from a device arm
    // that ran and was slow, which is exactly the mistake this line prevents.
    if (Cfg().gemv_trace) {
      fprintf(
          stderr,
          "lggpu: gemv7 unavailable (n=%lld k=%lld) -> row-cooperative path\n",
          (long long)n,
          (long long)k);
    }
  }
  // TPR threads cooperate on one row and ROWS rows go per visit; the image is
  // built with the same pair (kernels/gemv_i8_f32_v3.cl takes -DTPR/-DROWS), so
  // these three constants and the image must be changed together -- sweeping
  // the kernel without them is what dumped core earlier. Swept on the board:
  // TPR=32/ROWS=8 and TPR=8/ROWS=32 both give ~0.40 ms at 1x1024x1024, so the
  // pair only has to match the image's -DTPR/-DROWS. v5 uses TPR=8 so each
  // thread owns a contiguous 128-byte span of its row.
  const int64_t tpr = 8, rows = 32;
  const int64_t wg = tpr * rows;
  if (wg > 256)
    return false;
  if ((k % 16) != 0 || (n % rows) != 0)
    return false;
  // One image per K tier (the kernel needs a constant trip count); the tiers
  // the decode shapes here use are built beside it.
  //
  // k >= 8192 is refused on purpose.  Measured 2026-11-28 on a healthy device:
  // the v6 image is wrong at both large tiers, in ABI 5 and ABI 6 alike
  // (1x8960x8960 maxabs 2.655e+04 rel 1.12, 1x8960x8192 maxabs 3.372e+04
  // rel 1.24), while v9/v7 serves the same shape in 5.392 ms (4.37x the CPU
  // arm) at fp32 accumulation rounding.  This arm is reached only through
  // LGGPU_TORCH_GEMV_KERNEL=v6, and an A/B that quietly returns wrong numbers
  // is worse than no A/B, so it says so and declines instead.
  if (k >= 8192) {
    fprintf(
        stderr,
        "lggpu: gemv v6 declines k=%lld (measured wrong in both ABIs, D48); "
        "v9/v7 serves this tier\n",
        (long long)k);
    return false;
  }
  if (k != 1024 && k != 1536 && k != 2048)
    return false;
  char fname[96];
  std::snprintf(fname, sizeof fname, "gemv_i8_f32_v6_k%lld.lgb", (long long)k);
  const std::string path = lggpu_kernel_path(fname);
  if (g_gemv.k != k || !g_gemv.image.loaded) {
    g_gemv.image = MmImage{};
    if (!LoadMmFrom(path.c_str(), g_gemv.image))
      return false;
    g_gemv.k = k;
  }
  const size_t w_bytes = static_cast<size_t>(n) * k;
  const size_t x_bytes = static_cast<size_t>(k) * 4;
  const size_t s_bytes = static_cast<size_t>(n) * 4;
  // v2 writes TPR partial sums per row and the host adds them: this backend
  // cannot express the `if (t == 0)` reduction, and 32 floats per row is 128 KB
  // at n = 1024, i.e. nothing next to the weight traffic.
  const size_t y_bytes = static_cast<size_t>(n) * static_cast<size_t>(tpr) * 4;
  if (!EnsureG(g_gemv, &g_gemv.w, &g_gemv.w_bytes, w_bytes))
    return false;
  if (!EnsureG(g_gemv, &g_gemv.x, &g_gemv.x_bytes, x_bytes))
    return false;
  if (!EnsureG(g_gemv, &g_gemv.s, &g_gemv.s_bytes, s_bytes))
    return false;
  if (!EnsureG(g_gemv, &g_gemv.y, &g_gemv.y_bytes, y_bytes))
    return false;
  if (!EnsureG(g_gemv, &g_gemv.tickets, &g_gemv.t_bytes, 64u << 10))
    return false;
  std::memset(g_gemv.tickets->cpu, 0, 64u << 10);
  // Weights are the same tensor every token in decode, so skip the host copy
  // when nothing about them changed: at n = 4096 the upload is 4 MB, i.e. ~0.4
  // ms of a 2.0 ms op (the kernel streams at a measured ~2 GB/s, so the copy
  // was 20% of the whole call).  Activation and scale change per token and are
  // tiny.
  const bool w_same =
      (g_gemv.last_w == w) && (g_gemv.last_n == n) && (g_gemv.last_k == k);
  if (!w_same) {
    std::memcpy(g_gemv.w->cpu, w, w_bytes);
    g_gemv.last_w = w;
    g_gemv.last_n = n;
    g_gemv.last_k = k;
  }
  std::memcpy(g_gemv.x->cpu, x, x_bytes);
  std::memcpy(g_gemv.s->cpu, scale, s_bytes);

  const MmImage& img = g_gemv.image;
  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  const uint64_t args[6] = {
      g_gemv.w->va,
      g_gemv.x->va,
      g_gemv.y->va,
      g_gemv.tickets->va,
      static_cast<uint64_t>(static_cast<uint32_t>(n)),
      static_cast<uint64_t>(static_cast<uint32_t>(k))};
  const uint32_t visits = static_cast<uint32_t>(n / rows);
  if (!BuildMmKernarg(
          img,
          args,
          6u,
          kernarg.data(),
          kernarg.size(),
          static_cast<uint64_t>(n),
          1u,
          static_cast<uint32_t>(wg)))
    return false;

  lggpu_kcd_launch_spec spec{};
  if (!InitMmSlotLaunchSpec(
          &spec,
          img,
          0u,
          false,
          512u,
          kernarg.data(),
          kernarg.size(),
          static_cast<uint32_t>(wg) * visits,
          true,
          nullptr,
          static_cast<uint32_t>(wg))) {
    return false;
  }
  const int rc = lggpu_kcd_launch_run(&spec);
  if (rc != 0) {
    fprintf(
        stderr,
        "lggpu: gemv launch rc=%d (n=%lld k=%lld)\n",
        rc,
        (long long)n,
        (long long)k);
    return false;
  }
  // Reduce the TPR partials per row and apply the per-column scale.  This is
  // the reduction the kernel cannot do (no divergent control flow), and it
  // costs two float adds per weight byte read at most -- 32 adds per row.
  {
    const float* part = static_cast<const float*>(g_gemv.y->cpu);
    for (int64_t row = 0; row < n; ++row) {
      float acc = 0.0f;
      for (int64_t t = 0; t < tpr; ++t)
        acc += part[row * tpr + t];
      y[row] = acc * scale[row];
    }
  }
  return true;
}

// ------------------------------------------------------------------ GEMV v7
// Provider-shaped decode GEMV: one lane per output column, so the 32 lanes of a
// wave read the same activation word (a broadcast) instead of 32 different
// ones, and the n*k*4 bytes of per-row activation traffic that the row-
// cooperative kernels paid disappear.  Weights are repacked into an SoA of
// 4-byte words so each load instruction covers 32 consecutive words; the layout
// and the compiler constraint that forces scalar loads are in
// kernels/gemv_i8_f32_v7.cl.
// One packed weight, keyed by the bytes it was made from.  A decode loop calls
// every projection of the model once per token, so a single-slot cache repacks
// ALL of them every token: measured with two 13.76 MB weights alternating,
// pack = 10.7-11.2 ms per call against a 2.03 ms kernel (5.4x), and the
// end-to-end token went 125.6 -> 843.3 ms as soon as lm_head started coming
// through this path (decode_step_bench.py, 2026-11-26).  Hence a small LRU.
//
// The key is the weight BO's CPU mapping (what the caller hands us) plus the
// packed shape.  A weight that is freed and whose BO is reused at the same
// address with the same n/k would hit a stale entry -- the pre-existing hazard
// of the single-slot version, unchanged here and not made worse, because an
// evicted entry is dropped the moment its bytes are needed again.
// Packed copies cost exactly what the int8 weights cost, so the cap is also the
// largest model that will not thrash.  A 1.5B model is ~1.5 GB of int8 weights.

// Cap in bytes, with an override for measurement.  The trade is measured in
// G7-perf.md 35: a full-size 1.5B model fits exactly under 1536 MiB, which
// means the cache holds a SECOND copy of every weight (1.54 GB) on a board with
// ~4.5 GB free, and the resulting memory pressure cost the 28-layer model 2.3x
// on the same op (§34.2).  A smaller cap frees RAM but re-packs on eviction,
// which is a full host pass over the weight -- so the curve has a minimum
// somewhere.
size_t Gemv7PackCap() {
  static const size_t cached = [] {
    const long mb = Cfg().pack_cap_mb;
    if (mb > 0) {
      fprintf(stderr, "lggpu: pack cache cap overridden to %ld MiB\n", mb);
      return static_cast<size_t>(mb) << 20;
    }
    return kGemv7PackCap;
  }();
  return cached;
}
// Images, keyed by path.  One slot per path is not enough: a real layer
// alternates kernels (n=1536 takes the 64-column image for o_proj/down and the
// 128-column one for qkv, and down has a different k tier), so a single slot
// reloaded four images PER LAYER -- measured with the loader's own "mm image
// loaded" line, 4 per iteration -- and the in-situ cost of the o_proj GEMV was
// 1.446 ms against 0.414 ms when the image was resident (2026-11-26).  A reload
// allocates a code BO and copies the image, which is why it is worth keeping
// every variant alive: they are 5-70 KB each.
Gemv7Arena g_gemv7;

void ReleaseGemvPackBo(BoCtx* v, size_t b) {
  if (v == nullptr)
    return;
  if (v->suballoc) {
    g_gemv7.vram_pack_bytes -= b;
    g_vram_pool.free_slice(v);
  } else {
    g_gemv7.pack_bytes -= b;
    g_pool.free_ctx(v);
  }
}

void RebuildPacksQ4Idx() {
  g_gemv7.packs_q4_idx.clear();
  for (size_t i = 0; i < g_gemv7.packs_q4.size(); ++i) {
    g_gemv7.packs_q4_idx.emplace(g_gemv7.packs_q4[i].w, i);
  }
}

// Exposed to Python as lggpu.pack_bytes() (G7-perf.md 40).  Reports
// GTT-backed pack cache bytes that compete with tensors for system RAM / GTT;
// VRAM-backed packs live in the separate 2 GB VRAM window and are reported by
// vram_state().
size_t gemv7_pack_bytes() {
  return g_gemv7.pack_bytes;
}

std::tuple<uint64_t, uint64_t, uint64_t, uint64_t> vram_state() {
  auto [chunk_b, used_b, n_chunks] = g_vram_pool.state();
  return {
      chunk_b,
      used_b,
      n_chunks,
      static_cast<uint64_t>(g_gemv7.vram_pack_bytes)};
}

// (next_va, free-list entries, free-list bytes).  next_va is the number that
// decides whether the pool is WALKING away from the driver's usable VA window:
// free_ctx only keeps BOs up to 64 MiB for reuse, so every larger BO is handed
// back to the driver and its VA is never recycled -- the bump pointer just
// moves on.  A decoder allocates and drops 27-233 MB BOs constantly, which is
// how next_va reached 42 GB by the time the lm_head pack failed with ENOMEM
// (G7-perf.md 42.1 / 43).  Read-only.
std::tuple<uint64_t, uint64_t, uint64_t> pool_state() {
  return {
      g_pool.next_va_snapshot(),
      static_cast<uint64_t>(g_pool.free_entries()),
      static_cast<uint64_t>(g_pool.free_bytes())};
}

// Returns the resident image for `path`, loading it the first time it is seen.
const MmImage* Gemv7ImageFor(const char* path) {
  for (Gemv7Image& e : g_gemv7.images)
    if (e.path == path)
      return &e.img;
  Gemv7Image e;
  e.path = path;
  if (!LoadMmFrom(path, e.img))
    return nullptr;
  g_gemv7.images.push_back(std::move(e));
  return &g_gemv7.images.back().img;
}

// Weights the CALLER has handed over with lggpu.pack_in_place_(): their
// own BO now holds the packed layout, so there is no second copy and no cache
// entry (G7-perf.md 50). Keyed by the host address of the weight, which is how
// the pack cache is keyed too.
std::unordered_map<const void*, BoCtx> g_inplace;

BoCtx* Gemv7Packed(
    const int8_t* w,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool u4,
    bool* hit) {
  // In-place weights need no packing at all: the data is already in the right
  // layout in its own BO.  Only applies when unpadded (np == n && k_tier == k).
  if (np == n && k_tier == k) {
    auto it = g_inplace.find(w);
    if (it != g_inplace.end() &&
        it->second.size >= static_cast<uint64_t>(np * k_tier)) {
      if (hit != nullptr)
        *hit = true;
      return &it->second;
    }
  }
  for (Gemv7Pack& p : g_gemv7.packs) {
    if (p.w == w && p.n == n && p.k == k && p.np == np && p.k_tier == k_tier &&
        p.u4 == u4) {
      p.stamp = ++g_gemv7.pack_clock;
      if (hit != nullptr)
        *hit = true;
      return p.bo;
    }
  }
  if (hit != nullptr)
    *hit = false;
  const size_t want = static_cast<size_t>(np) * static_cast<size_t>(k_tier);
  // Evict least-recently-used entries until this one fits; if it cannot fit
  // even alone (a model larger than the cap) it still gets a slot of its own.
  // An eviction returns a pack BO to the pool while a dispatch that reads it
  // may still be queued (the async paths submit several back to back, and the
  // pool hands the same VA to the next allocation), so drain once when anything
  // is actually going to go.
  const size_t cap = Gemv7PackCap();
  size_t combined_bytes = g_gemv7.pack_bytes + g_gemv7.vram_pack_bytes;
  ::lggpu::rt::cache::evict_lru_to_fit(
      g_gemv7.packs,
      combined_bytes,
      cap,
      want,
      [](const Gemv7Pack& p) { return p.stamp; },
      [](const Gemv7Pack& p) { return p.bytes; },
      [](Gemv7Pack& p) { ReleaseGemvPackBo(p.bo, p.bytes); },
      []() { LggpuSyncBeforeHostRead(); },
      2 * cap);
  BoCtx* bo = g_vram_pool.alloc(want);
  if (bo == nullptr) {
    bo = g_pool.alloc(want);
  }
  if (bo == nullptr) {
    static size_t g_nopack = 0;
    ++g_nopack;
    if (g_nopack == 1) {
      fprintf(
          stderr,
          "lggpu: gemv7 no pack BO (%zu bytes) -- this weight stays unpacked; "
          "further failures are counted silently\n",
          want);
    }
    return nullptr;
  }
  if (u4) {
    lggpu_pack_gemv_i8_u4(
        w, n, np, k, k_tier, static_cast<uint8_t*>(bo->cpu));
  } else {
    lggpu_pack_gemv_i8(w, n, np, k, k_tier, static_cast<uint8_t*>(bo->cpu));
  }
  if (bo->suballoc) {
    // Drain CPU write-combining store buffers to VRAM before any GPU dispatch
    // reads it.
    __sync_synchronize();
  }
  g_gemv7.packs.push_back(
      Gemv7Pack{w, n, k, np, k_tier, u4, bo, want, ++g_gemv7.pack_clock});
  if (bo->suballoc) {
    g_gemv7.vram_pack_bytes += want;
  } else {
    g_gemv7.pack_bytes += want;
  }
  return bo;
}

// PackGemv7, UnpackGemv7, PackGemv7U4 and UnpackGemv7U4 were moved to
// lggpu-rt/src/pack_lsx.cpp (`lggpu_pack_gemv_i8` / `lggpu_unpack_gemv_i8` /
// `lggpu_pack_gemv_i8_u4` / `lggpu_unpack_gemv_i8_u4`).

bool EnsureG7(BoCtx** bo, size_t* have, size_t want) {
  if (*bo != nullptr && *have >= want)
    return true;
  if (*bo != nullptr)
    g_pool.free_ctx(*bo);
  *bo = g_pool.alloc(want);
  if (*bo == nullptr)
    return false;
  *have = want;
  return true;
}

// Drop every pack cache / in-place entry whose source weight lives inside
// [lo, hi).  Two callers: the allocator (a BO is being freed or recycled) and
// NoteWeightVersion (a weight was rewritten without moving).
static void InvalidateWeightRange(uintptr_t lo, uintptr_t hi) {
  size_t dummy_i8_bytes = g_gemv7.pack_bytes + g_gemv7.vram_pack_bytes;
  ::lggpu::rt::cache::invalidate_entries(
      g_gemv7.packs,
      dummy_i8_bytes,
      [](const Gemv7Pack& p) { return p.bytes; },
      [lo, hi](const Gemv7Pack& p) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(p.w);
        return wp >= lo && wp < hi;
      },
      [](Gemv7Pack& p) { ReleaseGemvPackBo(p.bo, p.bytes); });
  for (auto it = g_inplace.begin(); it != g_inplace.end();) {
    const uintptr_t wp = reinterpret_cast<uintptr_t>(it->first);
    if (wp >= lo && wp < hi) {
      it = g_inplace.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = g_inplace_q4.begin(); it != g_inplace_q4.end();) {
    const uintptr_t wp = reinterpret_cast<uintptr_t>(it->first);
    if (wp >= lo && wp < hi) {
      if (it->second.s != nullptr) {
        if (it->second.s->suballoc)
          g_vram_pool.free_slice(it->second.s);
        else
          g_pool.free_ctx(it->second.s);
      }
      it = g_inplace_q4.erase(it);
    } else {
      ++it;
    }
  }
  size_t dummy_q4_bytes = g_gemv7.pack_bytes + g_gemv7.vram_pack_bytes;
  const size_t erased_q4 = ::lggpu::rt::cache::invalidate_entries(
      g_gemv7.packs_q4,
      dummy_q4_bytes,
      [](const Gemv13Pack& p) { return p.w_bytes + p.s_bytes; },
      [lo, hi](const Gemv13Pack& p) {
        const uintptr_t wp = reinterpret_cast<uintptr_t>(p.w);
        const uintptr_t sp = reinterpret_cast<uintptr_t>(p.s);
        return (wp >= lo && wp < hi) || (sp >= lo && sp < hi);
      },
      [](Gemv13Pack& p) {
        ReleaseGemvPackBo(p.w_bo, p.w_bytes);
        ReleaseGemvPackBo(p.s_bo, p.s_bytes);
      });
  if (erased_q4 > 0)
    RebuildPacksQ4Idx();
  g_fp32_tp_cache.invalidate_range(lo, hi);
  g_fg32_b_cache.invalidate_range(lo, hi);
  g_gemm32_b_cache.invalidate_range(lo, hi);
  g_gemm32_q4_b_cache.invalidate_range(lo, hi);
  InvalidateConvI8CacheForRange(lo, hi);
  // The row-cooperative GEMV stages the weight in a private BO and skips the
  // upload while the same source pointer and shape come back (g_gemv.last_w).
  // The pool hands this VA to the next allocation, so a free inside that range
  // has to drop the stamp: otherwise a new weight at the old address is never
  // uploaded and the kernel reads the previous weight's bytes.  Measured with
  // LGGPU_TORCH_GEMV=1 LGGPU_TORCH_GEMV_KERNEL=v6 on LG200: three trials that
  // reused 0x7f852f0000 returned rel 1.56-2.08 against the CPU reference.
  const uintptr_t lw = reinterpret_cast<uintptr_t>(g_gemv.last_w);
  if (g_gemv.last_w != nullptr && lw >= lo && lw < hi) {
    g_gemv.last_w = nullptr;
    g_gemv.last_n = 0;
    g_gemv.last_k = 0;
  }
  // The version stamps are per address and would otherwise live forever: a BO
  // free (or a fallback free, which comes through ForgetWeightVersion) is the
  // moment the address stops naming that weight.
  if (hi > lo) {
    lggpu_rt_cache_forget_versions_range(
        reinterpret_cast<const void*>(lo), static_cast<size_t>(hi - lo));
  }
}

void InvalidateGemv7PacksForBo(const BoCtx* bo) {
  if (bo == nullptr || bo->cpu == nullptr || bo->size == 0)
    return;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(bo->cpu);
  InvalidateWeightRange(lo, lo + static_cast<uintptr_t>(bo->size));
}

void InvalidateGemv7PacksForRange(const void* cpu, size_t size, void*) {
  if (cpu == nullptr || size == 0)
    return;
  const uintptr_t lo = reinterpret_cast<uintptr_t>(cpu);
  InvalidateWeightRange(lo, lo + static_cast<uintptr_t>(size));
}

// An in-place update (w.copy_(...)) keeps the address and the shape, which is
// all of these caches key on; the version counter is the only evidence that the
// bytes moved.  Record it per address and drop that address's entries when it
// changes.  Measured on LG200 with LGGPU_TORCH_GEMV=1: after one copy_ both the
// v6 staging stamp and the v7 pack answered rel 1.56 instead of the reference.
void NoteWeightVersion(const void* p, uint32_t ver) {
  if (p == nullptr)
    return;
  if (lggpu_rt_cache_note_version(p, ver) > 0) {
    const uintptr_t at = reinterpret_cast<uintptr_t>(p);
    InvalidateWeightRange(at, at + 1);
  }
}

void ForgetWeightVersion(const void* p) {
  lggpu_rt_cache_forget_version(p);
}

void ForgetWeightVersionRange(const void* p, size_t size, void*) {
  lggpu_rt_cache_forget_versions_range(p, size);
}

bool ComputeGemv7Geom(
    int64_t n,
    int64_t k,
    bool use_u4,
    int64_t floor_waves,
    int64_t* out_ktier,
    ::lggpu::rt::gemv::StripGeom* out_g) {
  if (n <= 0 || k <= 0)
    return false;
  const int64_t k_tier = ::lggpu::rt::gemv::pick_v12_tier(k);
  if (!::lggpu::rt::gemv::i8_pad_cost_acceptable(n, k, k_tier))
    return false;
  const int64_t force_cols =
      (Cfg().gemv_cols >= 32 && Cfg().gemv_cols <= 4096) ? Cfg().gemv_cols : 0;
  const int64_t npad_align = Cfg().gemv_npad ? 2048 : 0;
  if (!::lggpu::rt::gemv::compute_strip_geom(
          n, k, k_tier, use_u4, 2048, 0, force_cols, floor_waves, npad_align,
          out_g)) {
    return false;
  }
  if (out_ktier != nullptr)
    *out_ktier = k_tier;
  return true;
}

bool Gemv7SlotGeometry(
    int64_t n,
    int64_t k,
    bool use_u4,
    int64_t* out_ktier,
    int64_t* out_npad) {
  ::lggpu::rt::gemv::StripGeom g{};
  int64_t k_tier = 0;
  if (!ComputeGemv7Geom(n, k, use_u4, 12, &k_tier, &g))
    return false;
  *out_ktier = k_tier;
  *out_npad = g.np;
  return true;
}

bool LaunchGemv7Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_ws,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va,
    uint64_t y_va,
    KcdSlotRingGuard* ring) {
  const bool use_u4 = Cfg().gemv_u4;
  int64_t floor_waves = 12;
  if (Cfg().gemv_waves >= 1 && Cfg().gemv_waves <= 2048)
    floor_waves = Cfg().gemv_waves;
  int64_t k_tier = 0;
  ::lggpu::rt::gemv::StripGeom g{};
  if (!ComputeGemv7Geom(n, k, use_u4, floor_waves, &k_tier, &g))
    return false;
  const int64_t n_pad = g.n_pad;
  const int64_t np = g.np;
  const int64_t waves = g.waves;

  char fname[96];
  if (use_u4) {
    ::lggpu::rt::gemv::format_v12_image_name(fname, sizeof fname, k_tier, g.cl);
  } else if (g.wide) {
    std::snprintf(
        fname, sizeof fname, "gemv_i8_f32_v9_k%lld.lgb", (long long)k_tier);
  } else if (g.mid) {
    std::snprintf(
        fname, sizeof fname, "gemv_i8_f32_v10_k%lld_c2.lgb", (long long)k_tier);
  } else {
    std::snprintf(
        fname, sizeof fname, "gemv_i8_f32_v7_k%lld.lgb", (long long)k_tier);
  }
  std::string path = lggpu_kernel_path(fname);
  if (Cfg().gemv_image != nullptr && Cfg().gemv_image[0] != '\0')
    path = Cfg().gemv_image;
  const MmImage* img_p = Gemv7ImageFor(path.c_str());
  if (img_p == nullptr)
    return false;
  const MmImage& img = *img_p;
  const bool gprof = Cfg().gemv_prof;
  const auto t_ensure0 = std::chrono::steady_clock::now();
  const size_t w_bytes = static_cast<size_t>(np) * static_cast<size_t>(k_tier);
  const bool direct_s = (scale_va != 0 && n == n_pad);
  const bool direct_y = (y_va != 0 && n == n_pad);
  if (!skip_ensure) {
    if (!EnsureG7(
            &g_gemv7.x,
            &g_gemv7.x_bytes,
            static_cast<size_t>(k_tier + 1) * 4u) ||
        (!direct_s &&
         !EnsureG7(
             &g_gemv7.s, &g_gemv7.s_bytes, static_cast<size_t>(n_pad) * 4u)) ||
        (!direct_y &&
         !EnsureG7(
             &g_gemv7.y, &g_gemv7.y_bytes, static_cast<size_t>(n_pad) * 4u)) ||
        !EnsureG7(&g_gemv7.cnt, &g_gemv7.cnt_bytes, 64u << 10)) {
      fprintf(
          stderr,
          "lggpu: gemv7 no BO (n=%lld k=%lld)\n",
          (long long)n,
          (long long)k);
      return false;
    }
  }
  const auto t_ensure1 = std::chrono::steady_clock::now();
  bool w_same = false;
  BoCtx* wp = Gemv7Packed(w, n, k, np, k_tier, use_u4, &w_same);
  if (wp == nullptr) {
    fprintf(
        stderr,
        "lggpu: gemv7 no pack BO (n=%lld k=%lld, %zu weight bytes)\n",
        (long long)n,
        (long long)k,
        w_bytes);
    return false;
  }
  const auto t_pack1 = std::chrono::steady_clock::now();
  float* x_dev = reinterpret_cast<float*>(
      static_cast<uint8_t*>(g_gemv7.x->cpu) + x_off_bytes);
  std::memcpy(x_dev, x, static_cast<size_t>(k) * 4u);
  if (k_tier > k) {
    std::memset(x_dev + k, 0, static_cast<size_t>(k_tier - k) * 4u);
  }
  if (use_u4) {
    x_dev[k_tier] = -128.0f * at::native::lsx_sum_f32(x, k);
  }
  if (!reuse_ws && !direct_s) {
    std::memcpy(g_gemv7.s->cpu, scale, static_cast<size_t>(n) * 4u);
    if (n_pad > n) {
      std::memset(
          static_cast<uint8_t*>(g_gemv7.s->cpu) + static_cast<size_t>(n) * 4u,
          0,
          static_cast<size_t>(n_pad - n) * 4u);
    }
  }
  uint8_t* cnt_slot = static_cast<uint8_t*>(g_gemv7.cnt->cpu) + cnt_off_bytes;
  if (use_u4) {
    ::lggpu::rt::gemv::zero_ticket_counters(cnt_slot, false);
  } else {
    std::memset(cnt_slot, 0, 8u << 10);
  }
  const auto t_fill1 = std::chrono::steady_clock::now();
  if (gprof) {
    auto us = [](auto a, auto b) {
      return std::chrono::duration<double, std::micro>(b - a).count();
    };
    fprintf(
        stderr,
        "lggpu: GEMV7_PROF ensure=%.1f us pack=%.1f us fill=%.1f us%s\n",
        us(t_ensure0, t_ensure1),
        us(t_ensure1, t_pack1),
        us(t_pack1, t_fill1),
        w_same ? " (weights cached)" : " (weights REPACKED)");
  }

  const size_t ka_bytes = static_cast<size_t>(img.kernarg_bytes) + 16u;
  uint8_t kernarg_stack[512];
  std::vector<uint8_t> kernarg_heap;
  const uint64_t args[7] = {
      wp->va,
      g_gemv7.x->va + x_off_bytes,
      direct_y ? y_va : (g_gemv7.y->va + y_off_bytes),
      direct_s ? scale_va : g_gemv7.s->va,
      g_gemv7.cnt->va + cnt_off_bytes,
      static_cast<uint64_t>(static_cast<uint32_t>(n_pad)),
      static_cast<uint64_t>(static_cast<uint32_t>(np))};
  const uint32_t items = static_cast<uint32_t>(waves * 32);
  uint8_t* ka = ::lggpu::rt::gemv::build_strip_kernarg(
      ka_bytes,
      kernarg_stack,
      sizeof(kernarg_stack),
      kernarg_heap,
      [&](uint8_t* dst, size_t dst_bytes) {
        return BuildMmKernarg(
            img, args, 7u, dst, dst_bytes, static_cast<uint64_t>(items), 1u, 32u);
      });
  if (ka == nullptr)
    return false;

  lggpu_kcd_launch_spec spec{};
  if (!InitMmSlotLaunchSpec(
          &spec, img, ring_slot, submit_only, 512u, ka, ka_bytes, items))
    return false;
  const int rc = LaunchSlotSpec(&spec, ring_slot, submit_only, ring);
  const auto t_launch_done = std::chrono::steady_clock::now();
  if (rc != 0) {
    fprintf(
        stderr,
        "lggpu: gemv7 launch rc=%d (n=%lld k=%lld)\n",
        rc,
        (long long)n,
        (long long)k);
    return false;
  }
  if (!submit_only && !direct_y && y != nullptr) {
    std::memcpy(
        y,
        static_cast<const uint8_t*>(g_gemv7.y->cpu) + y_off_bytes,
        static_cast<size_t>(n) * 4u);
  }
  if (gprof) {
    auto us = [](auto a, auto b) {
      return std::chrono::duration<double, std::micro>(b - a).count();
    };
    const auto t_end = std::chrono::steady_clock::now();
    fprintf(
        stderr,
        "lggpu: GEMV7_PROF launch=%.1f us (rc=%d items=%u) copyback=%.1f us\n",
        us(t_fill1, t_launch_done),
        rc,
        items,
        us(t_launch_done, t_end));
  }
  return true;
}

bool LaunchGemv7(
    int64_t n,
    int64_t k,
    const int8_t* w,
    const float* x,
    const float* scale,
    float* y,
    uint64_t scale_va,
    uint64_t y_va) {
  return LaunchGemv7Slot(
      0, false, false, false, 0, 0, 0, n, k, w, x, scale, y, scale_va, y_va);
}

bool LaunchGemv7BatchAsync(
    int64_t m,
    int64_t n,
    int64_t k,
    const int8_t* w_base,
    const float* a_base,
    const float* s_base,
    float* o_base,
    uint64_t scale_va,
    uint64_t y_va) {
  if (m < 2 || m > 63)
    return false;
  const char* want_k = Cfg().gemv_kernel;
  if (want_k != nullptr && want_k[0] == 'v' && want_k[1] == '6')
    return false;
  const bool use_u4 = Cfg().gemv_u4;
  int64_t k_tier = 0, n_pad = 0;
  if (!Gemv7SlotGeometry(n, k, use_u4, &k_tier, &n_pad))
    return false;
  const bool direct_s = (scale_va != 0 && n == n_pad);
  const bool direct_y = (y_va != 0 && n == n_pad);
  const size_t slots = static_cast<size_t>(std::min<int64_t>(8, m));
  const size_t x_slot =
      ((static_cast<size_t>(k_tier + 1) * 4u) + 63u) & ~size_t(63);
  const size_t y_slot = ((static_cast<size_t>(n_pad) * 4u) + 63u) & ~size_t(63);
  if (!EnsureG7(&g_gemv7.x, &g_gemv7.x_bytes, slots * x_slot) ||
      (!direct_s &&
       !EnsureG7(
           &g_gemv7.s, &g_gemv7.s_bytes, static_cast<size_t>(n_pad) * 4u)) ||
      (!direct_y && !EnsureG7(&g_gemv7.y, &g_gemv7.y_bytes, slots * y_slot)) ||
      !EnsureG7(&g_gemv7.cnt, &g_gemv7.cnt_bytes, 64u << 10)) {
    return false;
  }
  const unsigned slots_used = static_cast<unsigned>(slots);
  return ::lggpu::rt::gemv::run_gemv_batch_slots<LGGPU_KCD_RING_SLOTS, KcdSlotRingGuard>(
      m,
      slots_used,
      [](int64_t, unsigned) {},
      [&](int64_t row, unsigned s, bool use_ring, KcdSlotRingGuard* ring) {
        const uint64_t row_y_va = direct_y
            ? (y_va + static_cast<uint64_t>(row) * static_cast<uint64_t>(n) * 4u)
            : 0ull;
        return LaunchGemv7Slot(
            s,
            use_ring,
            row > 0,
            true,
            static_cast<size_t>(s) * x_slot,
            static_cast<size_t>(s) * y_slot,
            static_cast<size_t>(s) * 8192u,
            n,
            k,
            w_base,
            a_base + row * k,
            s_base,
            nullptr,
            scale_va,
            row_y_va,
            ring);
      },
      [&](int64_t row, unsigned s) {
        if (!direct_y) {
          const uint8_t* yb = static_cast<const uint8_t*>(g_gemv7.y->cpu);
          std::memcpy(
              o_base + row * n,
              yb + static_cast<size_t>(s) * y_slot,
              static_cast<size_t>(n) * 4u);
        }
      });
}

} // namespace at::native::lggpu
