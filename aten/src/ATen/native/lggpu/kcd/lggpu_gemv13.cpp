// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: gemv13.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include <ATen/native/lggpu/lggpu_backend.h>

namespace at::native::lggpu {

// ------------------------------------------------------------------ GEMV v13
// (W4A32) 4-bit signed weight-only decode GEMV (group_size=128): 16-byte int4
// loads = 32 nibbles per load (half the DRAM weight traffic & half the VRAM
// footprint of v12 INT8). Scales [n, k/128] are transposed to [k_tier/128, np]
// and cached in VRAM alongside Wp4 so per-token dispatch has ZERO scale copy
// overhead.

// PackGemv13Q4, UnpackGemv13Q4 and UnpackGemv13Scales moved to
// lggpu-rt/src/pack_lsx.cpp (`lggpu_pack_gemv_i4_q4`,
// `lggpu_unpack_gemv_i4_q4`, `lggpu_unpack_gemv_scales_f32`).

// In-place int4 weights: see InplaceQ4 in lggpu_backend.h.  Keyed by the weight
// pointer, exactly like g_inplace.
std::unordered_map<const void*, InplaceQ4> g_inplace_q4;

const Gemv13Pack* Gemv13Packed(
    const uint8_t* w,
    const float* s,
    int64_t n,
    int64_t k,
    int64_t np,
    int64_t k_tier,
    bool* hit) {
  // In-place weights need no packing and no cache entry: their own BO already
  // holds the q4 layout, so the per-token dispatch allocates nothing.  Only the
  // exact-tier case is legal (pack_in_place_ enforces np == n && k_tier == k).
  if (np == n && k_tier == k) {
    const auto ip = g_inplace_q4.find(w);
    if (ip != g_inplace_q4.end()) {
      static Gemv13Pack entry;
      entry = Gemv13Pack{};
      entry.w = w;
      entry.s = s;
      entry.n = n;
      entry.k = k;
      entry.np = np;
      entry.k_tier = k_tier;
      entry.w_bo = ip->second.w;
      entry.s_bo = ip->second.s;
      entry.w_bytes =
          static_cast<size_t>(np) * static_cast<size_t>(k_tier) / 2u;
      entry.s_bytes =
          static_cast<size_t>(k_tier / 128) * static_cast<size_t>(np) * 4u;
      entry.stamp = ++g_gemv7.pack_clock;
      if (hit != nullptr)
        *hit = true;
      return &entry;
    }
  }
  if (auto it = g_gemv7.packs_q4_idx.find(w);
      it != g_gemv7.packs_q4_idx.end()) {
    const size_t idx = it->second;
    if (idx < g_gemv7.packs_q4.size()) {
      Gemv13Pack& p = g_gemv7.packs_q4[idx];
      if (p.w == w && p.s == s && p.n == n && p.k == k && p.np == np &&
          p.k_tier == k_tier) {
        p.stamp = ++g_gemv7.pack_clock;
        if (hit != nullptr)
          *hit = true;
        return &p;
      }
    }
  }
  for (Gemv13Pack& p : g_gemv7.packs_q4) {
    if (p.w == w && p.s == s && p.n == n && p.k == k && p.np == np &&
        p.k_tier == k_tier) {
      p.stamp = ++g_gemv7.pack_clock;
      if (hit != nullptr)
        *hit = true;
      return &p;
    }
  }
  if (hit != nullptr)
    *hit = false;
  const size_t w_want =
      static_cast<size_t>(np) * static_cast<size_t>(k_tier / 2);
  const size_t s_want = static_cast<size_t>(np) *
      static_cast<size_t>(k_tier / 128) * sizeof(float);
  const size_t total_want = w_want + s_want;
  const size_t cap = Gemv7PackCap();
  const size_t before_sz = g_gemv7.packs_q4.size();
  size_t combined_bytes = g_gemv7.pack_bytes + g_gemv7.vram_pack_bytes;
  ::lggpu::rt::cache::evict_lru_to_fit(
      g_gemv7.packs_q4,
      combined_bytes,
      cap,
      total_want,
      [](const Gemv13Pack& p) { return p.stamp; },
      [](const Gemv13Pack& p) { return p.w_bytes + p.s_bytes; },
      [](Gemv13Pack& p) {
        ReleaseGemvPackBo(p.w_bo, p.w_bytes);
        ReleaseGemvPackBo(p.s_bo, p.s_bytes);
      },
      []() { LggpuSyncBeforeHostRead(); },
      2 * cap);
  if (g_gemv7.packs_q4.size() != before_sz)
    RebuildPacksQ4Idx();
  auto alloc_weight = [](size_t bytes) -> BoCtx* {
    BoCtx* bo = g_vram_pool.alloc(bytes);
    if (bo == nullptr)
      bo = g_pool.alloc(bytes);
    return bo;
  };
  BoCtx* w_bo = alloc_weight(w_want);
  BoCtx* s_bo = (w_bo != nullptr) ? alloc_weight(s_want) : nullptr;
  if (w_bo == nullptr || s_bo == nullptr) {
    if (w_bo != nullptr) {
      if (w_bo->suballoc)
        g_vram_pool.free_slice(w_bo);
      else
        g_pool.free_ctx(w_bo);
    }
    return nullptr;
  }
  lggpu_pack_gemv_i4_q4(
      w,
      s,
      n,
      np,
      k,
      k_tier,
      static_cast<uint8_t*>(w_bo->cpu),
      static_cast<float*>(s_bo->cpu));
  if (w_bo->suballoc || s_bo->suballoc) {
    __sync_synchronize();
  }
  g_gemv7.packs_q4.push_back(Gemv13Pack{
      w,
      s,
      n,
      k,
      np,
      k_tier,
      w_bo,
      s_bo,
      w_want,
      s_want,
      ++g_gemv7.pack_clock});
  g_gemv7.packs_q4_idx.emplace(w, g_gemv7.packs_q4.size() - 1);
  if (w_bo->suballoc)
    g_gemv7.vram_pack_bytes += w_want;
  else
    g_gemv7.pack_bytes += w_want;
  if (s_bo->suballoc)
    g_gemv7.vram_pack_bytes += s_want;
  else
    g_gemv7.pack_bytes += s_want;
  return &g_gemv7.packs_q4.back();
}

bool device_preferred_gemv_q4(int64_t n, int64_t k) {
  if (n <= 0 || ::lggpu::rt::gemv::pick_v13_tier(k) == 0)
    return false;
  if (Cfg().gemv_force == 0)
    return false;
  if (Cfg().gemv_force == 1)
    return true;
  return ::lggpu::rt::gemv::i4_preferred_macs(n, k);
}

void PrepareGemv13XTo(int64_t k, int64_t k_tier, const float* x, float* x_dev) {
  lggpu_prepare_gemv_i4_x(k, k_tier, x, x_dev);
}

bool ComputeGemv13Geom(
    int64_t n,
    int64_t k,
    int64_t* out_ktier,
    ::lggpu::rt::gemv::StripGeom* out_g) {
  const int64_t k_tier = ::lggpu::rt::gemv::pick_v13_tier(k);
  if (k_tier == 0)
    return false;
  const int64_t force_cols =
      (Cfg().gemv_cols == 32 || Cfg().gemv_cols == 64 || Cfg().gemv_cols == 128)
      ? Cfg().gemv_cols
      : 0;
  if (!::lggpu::rt::gemv::compute_strip_geom(
          n, k, k_tier, true, 2049, 0, force_cols, 0, 0, out_g)) {
    return false;
  }
  if (out_ktier != nullptr)
    *out_ktier = k_tier;
  return true;
}

bool Gemv13SlotGeometry(
    int64_t n,
    int64_t k,
    int64_t* out_ktier,
    int64_t* out_npad) {
  ::lggpu::rt::gemv::StripGeom g{};
  int64_t k_tier = 0;
  if (!ComputeGemv13Geom(n, k, &k_tier, &g))
    return false;
  *out_ktier = k_tier;
  *out_npad = g.n_pad;
  return true;
}

bool LaunchGemv13Q4Slot(
    unsigned ring_slot,
    bool submit_only,
    bool reuse_x,
    bool skip_ensure,
    size_t x_off_bytes,
    size_t y_off_bytes,
    size_t cnt_off_bytes,
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    uint64_t y_va) {
  int64_t k_tier = 0;
  ::lggpu::rt::gemv::StripGeom g{};
  if (!ComputeGemv13Geom(n, k, &k_tier, &g))
    return false;
  const int64_t n_pad = g.n_pad;
  const int64_t waves = g.waves;
  const int cl = g.cl;
  char fname[96];
  ::lggpu::rt::gemv::format_v13_image_name(fname, sizeof fname, k_tier, cl);
  const std::string path = lggpu_kernel_path(fname);
  const MmImage* img_p = Gemv7ImageFor(path.c_str());
  if (img_p == nullptr)
    return false;
  const MmImage& img = *img_p;
  const int64_t np = n_pad;
  const int64_t groups_tier = k_tier / 128;
  const size_t need_x_bytes = static_cast<size_t>(k_tier + groups_tier) * 4u;
  const bool direct_y = (y_va != 0 && n == n_pad);
  const bool x_was_ready =
      skip_ensure || (g_gemv7.x != nullptr && g_gemv7.x_bytes >= need_x_bytes);
  if (!skip_ensure) {
    if (!EnsureG7(&g_gemv7.x, &g_gemv7.x_bytes, need_x_bytes) ||
        (!direct_y &&
         !EnsureG7(
             &g_gemv7.y, &g_gemv7.y_bytes, static_cast<size_t>(n_pad) * 4u)) ||
        !EnsureG7(&g_gemv7.cnt, &g_gemv7.cnt_bytes, 64u << 10)) {
      return false;
    }
  }
  bool w_same = false;
  const Gemv13Pack* pk = Gemv13Packed(w, s, n, k, np, k_tier, &w_same);
  if (pk == nullptr)
    return false;
  if (!reuse_x || !x_was_ready) {
    PrepareGemv13XTo(
        k,
        k_tier,
        x,
        reinterpret_cast<float*>(
            static_cast<uint8_t*>(g_gemv7.x->cpu) + x_off_bytes));
  }
  uint32_t* cnt_u32 = reinterpret_cast<uint32_t*>(
      static_cast<uint8_t*>(g_gemv7.cnt->cpu) + cnt_off_bytes);
  ::lggpu::rt::gemv::zero_ticket_counters(cnt_u32, true);

  const size_t ka_bytes = static_cast<size_t>(img.kernarg_bytes) + 16u;
  uint8_t kernarg_stack[512];
  std::vector<uint8_t> kernarg_heap;
  const uint64_t args[7] = {
      pk->w_bo->va,
      g_gemv7.x->va + x_off_bytes,
      direct_y ? y_va : (g_gemv7.y->va + y_off_bytes),
      pk->s_bo->va,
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
  const int rc = LaunchSlotSpec(&spec, ring_slot, submit_only);
  if (rc != 0) {
    fprintf(
        stderr,
        "lggpu: gemv13_q4 launch rc=%d (n=%lld k=%lld)\n",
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
  return true;
}

bool LaunchGemv13Q4Core(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    bool reuse_x,
    uint64_t y_va) {
  return LaunchGemv13Q4Slot(
      0, false, reuse_x, false, 0, 0, 0, n, k, w, x, s, y, y_va);
}

bool LaunchGemv13Q4(
    int64_t n,
    int64_t k,
    const uint8_t* w,
    const float* x,
    const float* s,
    float* y,
    uint64_t y_va) {
  return LaunchGemv13Q4Core(n, k, w, x, s, y, false, y_va);
}

FGemm32BPackCache g_fg32_b_cache;

bool LaunchFGemm32Ex(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    int64_t lda,
    const float* b,
    int64_t ldb,
    bool b_trans_nk,
    const float* b_cache_root,
    size_t b_sub_elems,
    float* c,
    const float* bias_row) {
  if (m <= 0 || n <= 0 || k <= 0)
    return false;
  const int64_t m_pad = ((m + 63) / 64) * 64;
  const int64_t n_pad = ((n + 63) / 64) * 64;
  // A's row stride: `k` for a whole operand, larger for a K-chunk of one.
  const int64_t astride = lda > 0 ? lda : k;
  if (astride < k)
    return false;
  const bool arg_mode = Cfg().fgemm_arg;
  const bool gid_mode = !arg_mode && Cfg().fgemm_gid;
  const bool ticket_mode = !arg_mode && !gid_mode;
  const int64_t kmax = ::lggpu::rt::gemm::pick_fgemm32_kmax(k, ticket_mode);
  if (kmax == 0)
    return false;
  char fname[96];
  const int gid_waves = (gid_mode && Cfg().fgemm_w8) ? 8 : 1;
  // W=8 measured wrong on LG200 because this driver does not expose a usable
  // wave index.  Refuse before loading fgemm32_gid8_* so the known-bad image is
  // never a runtime dependency.
  if (gid_mode && gid_waves > 1)
    return false;
  const char* variant = ticket_mode ? "" : (gid_mode ? "_gid" : "_arg");
  std::snprintf(
      fname,
      sizeof fname,
      "fgemm32%s%s_k%lld.lgb",
      variant,
      gid_mode && gid_waves > 1 ? "8" : "",
      (long long)kmax);
  const std::string path = lggpu_kernel_path(fname);
  MmImage& img = g_f32.images[path];
  if (!img.loaded) {
    if (!LoadMmFrom(path.c_str(), img))
      return false;
  }

  Gemm32Geom geom{};
  if (!gemm32_geom(m_pad, k, n_pad, &geom))
    return false;
  if (ticket_mode) {
    if ((m_pad % 32) != 0 || (n_pad % 64) != 0)
      return false;
    geom.rows_real = static_cast<uint32_t>(m_pad / 32);
    geom.blocks = geom.rows_real * static_cast<uint32_t>(n_pad / 64);
    geom.items = geom.blocks * 32;
    if (geom.blocks == 0 || geom.blocks > 2048)
      return false;
  }

  const int64_t pad_rows = ticket_mode ? 64 * 16 : 0;
  const size_t a_bytes =
      static_cast<size_t>(m_pad + pad_rows) * kmax * 4; // A[m_pad][KMAX]
  const size_t b_bytes =
      static_cast<size_t>(kmax) * n_pad * 4; // B[KMAX][n_pad]
  const size_t c_bytes = static_cast<size_t>(m_pad + pad_rows) * n_pad * 4;
  const size_t t_bytes = 64u << 10;
  if (!EnsureF(g_f32, &g_f32.a, &g_f32.a_bytes, a_bytes))
    return false;
  if (!EnsureF(g_f32, &g_f32.c, &g_f32.c_bytes, c_bytes))
    return false;
  if (!EnsureF(g_f32, &g_f32.tickets, &g_f32.t_bytes, t_bytes))
    return false;

  BoCtx* cached_b = nullptr;
  if (b_cache_root != nullptr) {
    cached_b = g_fg32_b_cache.get(
        b_cache_root, b_sub_elems, k, n, kmax, n_pad, ldb, b_trans_nk);
  }
  uint64_t b_va = 0;
  if (cached_b != nullptr) {
    b_va = cached_b->va;
  } else {
    if (!EnsureF(g_f32, &g_f32.b, &g_f32.b_bytes, b_bytes))
      return false;
    float* b_dst = static_cast<float*>(g_f32.b->cpu);
    ::lggpu::rt::gemm::pack_fgemm32_b(
        b, k, n, n_pad, ldb, b_trans_nk, b_dst);
    if (kmax > k) {
      std::memset(
          b_dst + static_cast<size_t>(k) * static_cast<size_t>(n_pad),
          0,
          static_cast<size_t>(kmax - k) * static_cast<size_t>(n_pad) * 4u);
    }
    b_va = g_f32.b->va;
  }

  std::memset(g_f32.tickets->cpu, 0, t_bytes);
  float* a_dst = static_cast<float*>(g_f32.a->cpu);
  if (ticket_mode) {
    ::lggpu::rt::gemm::pack_fgemm32_a_k_major(a, m, m_pad, k, astride, a_dst);
    if (kmax > k) {
      std::memset(
          a_dst + static_cast<size_t>(k) * static_cast<size_t>(m_pad),
          0,
          static_cast<size_t>(kmax - k) * static_cast<size_t>(m_pad) * 4u);
    }
  } else {
    std::memset(a_dst, 0, a_bytes);
    for (int64_t i = 0; i < m; ++i) {
      std::memcpy(a_dst + i * kmax, a + i * astride, static_cast<size_t>(k) * 4);
    }
  }

  std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
  const uint64_t ptrs[8] = {
      g_f32.a->va,
      b_va,
      g_f32.c->va,
      static_cast<uint64_t>(n_pad) | (static_cast<uint64_t>(m_pad) << 16),
      gid_mode ? 0ull : g_f32.tickets->va,
      0,
      0,
      0};
  const uint32_t rec = img.kernarg_bytes - 100;
  auto u32 = [&](uint32_t o, uint32_t v) {
    std::memcpy(kernarg.data() + rec + o, &v, 4);
  };
  auto u64 = [&](uint32_t o, uint64_t v) {
    std::memcpy(kernarg.data() + rec + o, &v, 8);
  };
  if (gid_mode && (geom.blocks % static_cast<uint32_t>(gid_waves)) != 0)
    return false;
  const uint32_t rec_groups = ticket_mode ? 1u : 1u;
  (void)gid_waves;
  if (!BuildMmKernarg(
          img,
          ptrs,
          8u,
          kernarg.data(),
          kernarg.size(),
          geom.items,
          rec_groups,
          32u))
    return false;

  if (img.code_bo == nullptr)
    return false;
  lggpu_kcd_launch_spec spec;
  // One wave walks the whole record: every entry is one block (groupid image)
  // or one ticket claim (ticket image).  Measured: this shape is what makes the
  // multi-block results correct; the block count itself lives in the record.
  // The provider's fp32 launch sets grid = wg * groups when more than one wave
  // shares a work-group (lggpu_kcd_f32.cc: "A group is the unit this launcher
  // dispatches, so the grid counts groups, not waves").  With W=1 that reduces
  // to one wave walking the record, which is the shape that first produced
  // correct multi-block results here.
  const uint32_t grid_x = (gid_mode || ticket_mode)
      ? (32u * static_cast<uint32_t>(gid_waves) * geom.blocks)
      : 32u;
  // W waves per work-group: the group is 32*W work-items, and one visit runs W
  // blocks at once (blk = group_id * W + wave inside the kernel).
  const uint32_t wg_x = gid_mode ? static_cast<uint32_t>(32 * gid_waves) : 32u;
  // Same in-process A/B as the int8 tier above (provider_sm_ab.py): the fp32
  // image is bit-identical with the scratch zeroing on or off, so skip it
  // unless LGGPU_TORCH_SM_ZERO=1 asks for the old behaviour.
  InitBoLaunchSpec(
      &spec,
      img,
      img.code_bo,
      16384u,
      kernarg.data(),
      kernarg.size(),
      grid_x,
      !Cfg().sm_zero,
      wg_x);
  // The provider's tier image takes A/B with the driver's global-base patch;
  // the groupid image this workspace compiles loads them from its argument
  // record, so patching it would corrupt instructions.
  // ABI 6 images read A/B from their argument record; dwords 2/4/6/8 are an
  // opcode immediate and a whole instruction there (see lggpu_mm.cpp's guard).
  if (!gid_mode) {
    PatchGemm32CodeBo(img, img.code_bo, g_f32.a->va, b_va);
  }
  // arg mode: one dispatch per block, the block index in argument 4 -- the
  // shape the provider's fp32 arm uses on this driver.  Everything else
  // (record, grid, work-group) is one wave doing one block.
  const int64_t dispatches = arg_mode ? static_cast<int64_t>(geom.blocks) : 1;
  const uint32_t arg4_off = [&]() -> uint32_t {
    const uint32_t* hdr = img.header.data();
    for (uint32_t i = 0; i < img.arg_count; ++i) {
      if (i == 4)
        return hdr[14 + 4 * i + 2];
    }
    return 28;
  }();
  int rc = 0;
  for (int64_t b = 0; b < dispatches && rc == 0; ++b) {
    if (arg_mode) {
      // The kernel decodes its argument as `br = blk & 0xffff; bc = (blk >>
      // 16)`, NOT as a linear block index.  Passing the linear index made block
      // b >= rows decode to a row-block past M, so the kernel stored past the
      // end of C
      // -- and on this UMA part that writes into the process's own memory,
      // which is why the run died with a core dump rather than a wrong answer.
      const int64_t cols64 = static_cast<int64_t>(n_pad / 64);
      const uint32_t br = static_cast<uint32_t>(b / cols64);
      const uint32_t bc = static_cast<uint32_t>(b % cols64);
      const uint32_t blk = (bc << 16) | (br & 0xffffu);
      std::memcpy(kernarg.data() + arg4_off, &blk, 4);
      u64(48, 32);
      u32(72, 1);
      u32(84, 1u | (1u << 8));
    }
    rc = lggpu_kcd_launch_run(&spec);
  }
  if (rc != 0) {
    fprintf(
        stderr,
        "lggpu: fgemm32 launch rc=%d (m=%lld n=%lld k=%lld kmax=%lld blocks=%u)\n",
        rc,
        (long long)m,
        (long long)n,
        (long long)k,
        (long long)kmax,
        geom.blocks);
    return false;
  }
  ::lggpu::rt::gemm::writeback_fgemm32_tile(
      static_cast<const float*>(g_f32.c->cpu), m, n, n_pad, c, n, false, bias_row);
  return true;
}

bool LaunchFGemm32(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a,
    const float* b,
    float* c,
    int64_t lda) {
  return LaunchFGemm32Ex(m, n, k, a, lda, b, n, false, nullptr, 0, c);
}

// Fallback profiler: enabled via LGGPU_FALLBACK_TRACE=1 or
// FallbackProfiler, g_fb_prof and format_tensor_shape live in
// ATen/lggpu/LggpuFallback.cpp.

// Cached per-OC int8 quantization of fp32 Conv weights for GPU INT8 MMA
// convolution. Invalidated automatically when the source weight BO is freed in
// InvalidateGemv7PacksForBo.

ConvI8WeightCache g_conv_i8_cache;

void InvalidateConvI8CacheForRange(uintptr_t lo, uintptr_t hi) {
  g_conv_i8_cache.invalidate_range(lo, hi);
}

// aten::convolution_overrideable: PyTorch routes Conv1d/Conv2d/Conv3d on
// LGGPU here instead of boxed cpu_fallback.  Accelerates standard
// Conv1d/Conv2d via im2col + LG200 INT8 MMA (`gemm32_k*`, when
// `prefill_mma_enabled()`) or exact FP32 `fgemm32` (for large K >= 512 where
// there is zero small-K padding waste); small/grouped/transposed convolutions
// forward cleanly to CPU.
at::Tensor convolution_overrideable_tensor(
    const at::Tensor& input,
    const at::Tensor& weight,
    const std::optional<at::Tensor>& bias,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    bool transposed,
    at::IntArrayRef output_padding,
    int64_t groups) {
  const bool is_1d = (input.dim() == 3 && weight.dim() == 3);
  const bool is_2d = (input.dim() == 4 && weight.dim() == 4);
  // Keep FP32 Conv2d exact unless LGGPU_TORCH_CONV_MMA=1 opts into W8A8 MMA
  // (quantizing FP32 Conv2d on prefill_mma alone adds ~1.3e-2 error on ViT).
  const bool mma_enabled = Cfg().conv_mma;
  if ((is_1d || is_2d) && groups >= 1 && input.is_lggpu() &&
      weight.is_lggpu() && input.scalar_type() == at::kFloat &&
      weight.scalar_type() == at::kFloat && !Cfg().no_gpu_conv) {
    const int64_t N = input.size(0);
    const int64_t IC = input.size(1);

    // Branch A: Forward Conv1d / Conv2d (standard, dilated, depthwise, or
    // grouped)
    if (!transposed) {
      const int64_t OC = weight.size(0);
      const int64_t ic_g = IC / groups;
      const int64_t oc_g = OC / groups;
      int64_t K_g = 0, OH = 1, OW = 1, OHW = 0;
      if (is_1d) {
        const int64_t L = input.size(2), KL = weight.size(2);
        const int64_t SL = stride[0], PL = padding[0], DL = dilation[0];
        OHW = (L + 2 * PL - DL * (KL - 1) - 1) / SL + 1;
        K_g = ic_g * KL;
      } else {
        const int64_t H = input.size(2), W = input.size(3);
        const int64_t KH = weight.size(2), KW = weight.size(3);
        const int64_t SH = stride[0], SW = stride[1], PH = padding[0],
                      PW = padding[1];
        const int64_t DH = dilation[0], DW = dilation[1];
        OH = (H + 2 * PH - DH * (KH - 1) - 1) / SH + 1;
        OW = (W + 2 * PW - DW * (KW - 1) - 1) / SW + 1;
        OHW = OH * OW;
        K_g = ic_g * KH * KW;
      }
      const int64_t M_total = N * OHW;
      const int64_t macs = M_total * oc_g * K_g * groups;

      // Branch A1: Depthwise Conv1d / Conv2d (groups == IC, Mamba / MobileNet /
      // ConvNeXt)
      if (groups == IC && IC > 1 && (OC % IC) == 0 && weight.size(1) == 1) {
        const at::Tensor in_c =
            input.is_contiguous() ? input : input.contiguous();
        const at::Tensor w_c =
            weight.is_contiguous() ? weight : weight.contiguous();
        at::Tensor bias_c;
        const float* bp = nullptr;
        if (bias.has_value() && bias->defined()) {
          bias_c = bias->is_contiguous() ? *bias : bias->contiguous();
          bp = bias_c.data_ptr<float>();
        }
        at::Tensor out = is_1d ? empty_memory_format(
                                     {N, OC, OHW},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt)
                               : empty_memory_format(
                                     {N, OC, OH, OW},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt);
        if (is_1d) {
          at::native::lsx_depthwise_conv1d_f32(
              in_c.data_ptr<float>(),
              w_c.data_ptr<float>(),
              bp,
              out.data_ptr<float>(),
              N,
              IC,
              oc_g,
              input.size(2),
              weight.size(2),
              stride[0],
              padding[0],
              dilation[0],
              OHW);
        } else {
          at::native::lsx_depthwise_conv2d_f32(
              in_c.data_ptr<float>(),
              w_c.data_ptr<float>(),
              bp,
              out.data_ptr<float>(),
              N,
              IC,
              oc_g,
              input.size(2),
              input.size(3),
              weight.size(2),
              weight.size(3),
              stride[0],
              stride[1],
              padding[0],
              padding[1],
              dilation[0],
              dilation[1],
              OH,
              OW);
        }
        return out;
      }

      // Branch A2: Standard or Dilated or Large-Group Conv1d/Conv2d on GPU INT8
      // MMA
      const bool use_mma = mma_enabled && (OC % groups) == 0 &&
          (IC % groups) == 0 && weight.size(1) == ic_g && M_total >= 16 &&
          oc_g >= 64 && K_g >= 128 && macs >= (2ll << 20);
      if (use_mma) {
        const at::Tensor in_c =
            input.is_contiguous() ? input : input.contiguous();
        const at::Tensor w_c =
            weight.is_contiguous() ? weight : weight.contiguous();
        at::Tensor bias_c;
        const float* bp = nullptr;
        if (bias.has_value() && bias->defined()) {
          bias_c = bias->is_contiguous() ? *bias : bias->contiguous();
          bp = bias_c.data_ptr<float>();
        }
        at::Tensor out = is_1d ? empty_memory_format(
                                     {N, OC, OHW},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt)
                               : empty_memory_format(
                                     {N, OC, OH, OW},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt);
        const float* inp = in_c.data_ptr<float>();
        const float* wp = w_c.data_ptr<float>();
        float* outp = out.data_ptr<float>();

        const int64_t band_max = std::max<int64_t>(
            64,
            std::min<int64_t>(2048, (8ll << 20) / std::max<int64_t>(1, K_g)));
        thread_local std::vector<float> col_buf, gemm_buf, in_g_buf, out_g_buf;
        const ConvI8Entry* ci8 = g_conv_i8_cache.get_or_quantize(wp, OC, K_g);
        bool all_ok = true;
        if (groups == 1) {
          if (!is_1d &&
              LaunchGemm32Conv2d2D(
                  inp,
                  ci8->w_i8.data(),
                  ci8->w_sc.data(),
                  bp,
                  outp,
                  N,
                  IC,
                  OC,
                  input.size(2),
                  input.size(3),
                  weight.size(2),
                  weight.size(3),
                  stride[0],
                  stride[1],
                  padding[0],
                  padding[1],
                  dilation[0],
                  dilation[1],
                  OH,
                  OW)) {
            return out;
          }
          for (int64_t r0 = 0; r0 < M_total && all_ok; r0 += band_max) {
            const int64_t m_band = std::min(band_max, M_total - r0);
            col_buf.resize(
                static_cast<size_t>(m_band) * static_cast<size_t>(K_g));
            gemm_buf.resize(
                static_cast<size_t>(m_band) * static_cast<size_t>(OC));
            if (is_1d) {
              at::native::lsx_im2col_1d_dil_f32(
                  inp,
                  col_buf.data(),
                  IC,
                  input.size(2),
                  weight.size(2),
                  stride[0],
                  padding[0],
                  dilation[0],
                  OHW,
                  r0,
                  m_band);
            } else {
              at::native::lsx_im2col_2d_dil_f32(
                  inp,
                  col_buf.data(),
                  IC,
                  input.size(2),
                  input.size(3),
                  weight.size(2),
                  weight.size(3),
                  stride[0],
                  stride[1],
                  padding[0],
                  padding[1],
                  dilation[0],
                  dilation[1],
                  OH,
                  OW,
                  r0,
                  m_band);
            }
            all_ok = LaunchGemm32Prefill(
                m_band,
                OC,
                K_g,
                col_buf.data(),
                ci8->w_i8.data(),
                ci8->w_sc.data(),
                gemm_buf.data());
            if (all_ok) {
              lggpu_col_to_nchw_bias_f32(
                  gemm_buf.data(), bp, outp, OC, OHW, r0, m_band);
            }
          }
        } else {
          const int64_t in_sp =
              is_1d ? input.size(2) : (input.size(2) * input.size(3));
          for (int64_t g = 0; g < groups && all_ok; ++g) {
            const float* in_ptr = inp;
            float* out_ptr = outp;
            if (N == 1) {
              in_ptr = inp + g * ic_g * in_sp;
              out_ptr = outp + g * oc_g * OHW;
            } else {
              in_g_buf.resize(static_cast<size_t>(N * ic_g * in_sp));
              for (int64_t n = 0; n < N; ++n) {
                std::memcpy(
                    in_g_buf.data() + n * ic_g * in_sp,
                    inp + (n * IC + g * ic_g) * in_sp,
                    static_cast<size_t>(ic_g * in_sp) * sizeof(float));
              }
              out_g_buf.resize(static_cast<size_t>(N * oc_g * OHW));
              in_ptr = in_g_buf.data();
              out_ptr = out_g_buf.data();
            }
            const int8_t* w_i8_g = ci8->w_i8.data() + g * oc_g * K_g;
            const float* w_sc_g = ci8->w_sc.data() + g * oc_g;
            const float* bp_g = (bp != nullptr) ? (bp + g * oc_g) : nullptr;
            for (int64_t r0 = 0; r0 < M_total && all_ok; r0 += band_max) {
              const int64_t m_band = std::min(band_max, M_total - r0);
              col_buf.resize(
                  static_cast<size_t>(m_band) * static_cast<size_t>(K_g));
              gemm_buf.resize(
                  static_cast<size_t>(m_band) * static_cast<size_t>(oc_g));
              if (is_1d) {
                at::native::lsx_im2col_1d_dil_f32(
                    in_ptr,
                    col_buf.data(),
                    ic_g,
                    input.size(2),
                    weight.size(2),
                    stride[0],
                    padding[0],
                    dilation[0],
                    OHW,
                    r0,
                    m_band);
              } else {
                at::native::lsx_im2col_2d_dil_f32(
                    in_ptr,
                    col_buf.data(),
                    ic_g,
                    input.size(2),
                    input.size(3),
                    weight.size(2),
                    weight.size(3),
                    stride[0],
                    stride[1],
                    padding[0],
                    padding[1],
                    dilation[0],
                    dilation[1],
                    OH,
                    OW,
                    r0,
                    m_band);
              }
              all_ok = LaunchGemm32Prefill(
                  m_band,
                  oc_g,
                  K_g,
                  col_buf.data(),
                  w_i8_g,
                  w_sc_g,
                  gemm_buf.data());
              if (all_ok) {
                lggpu_col_to_nchw_bias_f32(
                    gemm_buf.data(), bp_g, out_ptr, oc_g, OHW, r0, m_band);
              }
            }
            if (all_ok && N > 1) {
              for (int64_t n = 0; n < N; ++n) {
                std::memcpy(
                    outp + (n * OC + g * oc_g) * OHW,
                    out_g_buf.data() + n * oc_g * OHW,
                    static_cast<size_t>(oc_g * OHW) * sizeof(float));
              }
            }
          }
        }
        if (all_ok)
          return out;
      }
      // Branch A3: Exact FP32 Conv2d via im2col + LaunchFGemm32Ex (or 8-core
      // LSX FP32 Conv2d when shape is outside FGEMM32 break-even).
      if (!is_1d && groups == 1 && weight.size(1) == IC && OH > 0 && OW > 0) {
        const at::Tensor in_c =
            input.is_contiguous() ? input : input.contiguous();
        const at::Tensor w_c =
            weight.is_contiguous() ? weight : weight.contiguous();
        at::Tensor bias_c;
        const float* bp = nullptr;
        if (bias.has_value() && bias->defined()) {
          bias_c = bias->is_contiguous() ? *bias : bias->contiguous();
          bp = bias_c.data_ptr<float>();
        }
        at::Tensor out = empty_memory_format(
            {N, OC, OH, OW},
            at::kFloat,
            c10::Layout::Strided,
            input.device(),
            false,
            std::nullopt);
        LggpuSyncBeforeHostRead();
        const int64_t m_pad = ((M_total + 63) / 64) * 64;
        const int64_t n_pad = ((OC + 63) / 64) * 64;
        if (N == 1 && M_total >= 64 && OC >= 64 && K_g >= 256 &&
            K_g <= 2048 && (m_pad / 32) * (n_pad / 64) <= 2048 &&
            device_preferred_fp32_gemm(m_pad, K_g, n_pad)) {
          thread_local std::vector<float> col_f32, gemm_f32;
          col_f32.resize(
              static_cast<size_t>(M_total) * static_cast<size_t>(K_g));
          gemm_f32.resize(
              static_cast<size_t>(M_total) * static_cast<size_t>(OC));
          at::native::lsx_im2col_2d_dil_f32(
              in_c.data_ptr<float>(),
              col_f32.data(),
              IC,
              input.size(2),
              input.size(3),
              weight.size(2),
              weight.size(3),
              stride[0],
              stride[1],
              padding[0],
              padding[1],
              dilation[0],
              dilation[1],
              OH,
              OW,
              0,
              M_total);
          const float* wp = w_c.data_ptr<float>();
          const BoCtx* wbo = BoOf(w_c);
          const float* b_root =
              (wbo != nullptr && w_c.is_same(weight)) ? wp : nullptr;
          if (LaunchFGemm32Ex(
                  M_total,
                  OC,
                  K_g,
                  col_f32.data(),
                  K_g,
                  wp,
                  K_g,
                  true,
                  b_root,
                  0,
                  gemm_f32.data(),
                  nullptr)) {
            lggpu_col_to_nchw_bias_f32(
                gemm_f32.data(), bp, out.data_ptr<float>(), OC, OHW, 0, M_total);
            return out;
          }
        }
        at::native::lsx_conv2d_f32(
            in_c.data_ptr<float>(),
            w_c.data_ptr<float>(),
            bp,
            out.data_ptr<float>(),
            N,
            IC,
            OC,
            input.size(2),
            input.size(3),
            weight.size(2),
            weight.size(3),
            stride[0],
            stride[1],
            padding[0],
            padding[1],
            dilation[0],
            dilation[1],
            OH,
            OW);
        return out;
      }
    } else if (groups == 1 && weight.size(0) == IC) {
      // Branch B: ConvTranspose1d / ConvTranspose2d via GPU INT8 MMA + UMA
      // col2im
      const int64_t OC = weight.size(1);
      const int64_t k_sp =
          is_1d ? weight.size(2) : (weight.size(2) * weight.size(3));
      const int64_t N_out = OC * k_sp;
      const int64_t in_sp =
          is_1d ? input.size(2) : (input.size(2) * input.size(3));
      const int64_t M_total = N * in_sp;
      const int64_t macs = M_total * N_out * IC;
      if (mma_enabled && M_total >= 16 && N_out >= 64 && IC >= 128 &&
          macs >= (2ll << 20)) {
        const at::Tensor in_c =
            input.is_contiguous() ? input : input.contiguous();
        const at::Tensor w_c =
            weight.is_contiguous() ? weight : weight.contiguous();
        at::Tensor bias_c;
        const float* bp = nullptr;
        if (bias.has_value() && bias->defined()) {
          bias_c = bias->is_contiguous() ? *bias : bias->contiguous();
          bp = bias_c.data_ptr<float>();
        }
        int64_t OH = 1, OW = 1, OL = 1;
        if (is_1d) {
          const int64_t L = input.size(2), KL = weight.size(2);
          const int64_t SL = stride[0], PL = padding[0], DL = dilation[0];
          const int64_t OP =
              (output_padding.size() >= 1) ? output_padding[0] : 0;
          OL = (L - 1) * SL - 2 * PL + DL * (KL - 1) + OP + 1;
        } else {
          const int64_t H = input.size(2), W = input.size(3);
          const int64_t KH = weight.size(2), KW = weight.size(3);
          const int64_t SH = stride[0], SW = stride[1], PH = padding[0],
                        PW = padding[1];
          const int64_t DH = dilation[0], DW = dilation[1];
          const int64_t OPH =
              (output_padding.size() >= 1) ? output_padding[0] : 0;
          const int64_t OPW =
              (output_padding.size() >= 2) ? output_padding[1] : 0;
          OH = (H - 1) * SH - 2 * PH + DH * (KH - 1) + OPH + 1;
          OW = (W - 1) * SW - 2 * PW + DW * (KW - 1) + OPW + 1;
        }
        at::Tensor out = is_1d ? empty_memory_format(
                                     {N, OC, OL},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt)
                               : empty_memory_format(
                                     {N, OC, OH, OW},
                                     at::kFloat,
                                     c10::Layout::Strided,
                                     input.device(),
                                     false,
                                     std::nullopt);
        const float* inp = in_c.data_ptr<float>();
        float* outp = out.data_ptr<float>();
        const int64_t out_sp = is_1d ? OL : (OH * OW);
        for (int64_t n = 0; n < N; ++n) {
          for (int64_t c = 0; c < OC; ++c) {
            float* dst = outp + (n * OC + c) * out_sp;
            if (bp == nullptr || bp[c] == 0.0f) {
              std::memset(dst, 0, static_cast<size_t>(out_sp) * sizeof(float));
            } else {
              std::fill(dst, dst + out_sp, bp[c]);
            }
          }
        }
        const ConvI8Entry* ci8 = g_conv_i8_cache.get_or_quantize_transposed(
            w_c.data_ptr<float>(), IC, N_out);
        const int64_t band_max = std::max<int64_t>(
            64,
            std::min<int64_t>(2048, (8ll << 20) / std::max<int64_t>(1, IC)));
        thread_local std::vector<float> a_buf, col_buf;
        bool all_ok = true;
        for (int64_t r0 = 0; r0 < M_total && all_ok; r0 += band_max) {
          const int64_t m_band = std::min(band_max, M_total - r0);
          a_buf.resize(static_cast<size_t>(m_band) * static_cast<size_t>(IC));
          col_buf.resize(
              static_cast<size_t>(m_band) * static_cast<size_t>(N_out));
          for (int64_t r = 0; r < m_band; ++r) {
            const int64_t gidx = r0 + r;
            const int64_t n = gidx / in_sp;
            const int64_t sp = gidx % in_sp;
            const float* in_n = inp + n * IC * in_sp + sp;
            float* dst = a_buf.data() + r * IC;
            for (int64_t c = 0; c < IC; ++c)
              dst[c] = in_n[c * in_sp];
          }
          all_ok = LaunchGemm32Prefill(
              m_band,
              N_out,
              IC,
              a_buf.data(),
              ci8->w_i8.data(),
              ci8->w_sc.data(),
              col_buf.data());
          if (all_ok) {
            if (is_1d) {
              at::native::lsx_col2im_1d_f32(
                  col_buf.data(),
                  bp,
                  outp,
                  OC,
                  OL,
                  input.size(2),
                  weight.size(2),
                  stride[0],
                  padding[0],
                  dilation[0],
                  r0,
                  m_band,
                  0);
            } else {
              at::native::lsx_col2im_2d_f32(
                  col_buf.data(),
                  bp,
                  outp,
                  OC,
                  OH,
                  OW,
                  input.size(2),
                  input.size(3),
                  weight.size(2),
                  weight.size(3),
                  stride[0],
                  stride[1],
                  padding[0],
                  padding[1],
                  dilation[0],
                  dilation[1],
                  r0,
                  m_band,
                  0);
            }
          }
        }
        if (all_ok)
          return out;
      }
    }
  }
  const bool trace = g_fb_prof.enabled();
  const auto t0 = trace ? std::chrono::steady_clock::now()
                        : std::chrono::steady_clock::time_point{};
  std::optional<at::Tensor> bias_cpu = std::nullopt;
  if (bias.has_value() && bias->defined()) {
    bias_cpu = bias->to(at::kCPU);
  }
  at::Tensor out = at::convolution(
                       input.to(at::kCPU),
                       weight.to(at::kCPU),
                       bias_cpu,
                       stride,
                       padding,
                       dilation,
                       transposed,
                       output_padding,
                       groups)
                       .to(input.device());
  if (trace) {
    const double us = std::chrono::duration<double, std::micro>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::string shp = format_tensor_shape(input) + "*W" +
        format_tensor_shape(weight) +
        (groups > 1 ? ("/g" + std::to_string(groups)) : "");
    g_fb_prof.record(
        transposed ? "aten::conv_transpose[cpu]" : "aten::convolution[cpu]",
        us,
        shp);
  }
  return out;
}

} // namespace at::native::lggpu
