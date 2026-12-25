// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 lggpu backend: prefill.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include <ATen/native/lggpu/lggpu_backend.h>

namespace at::native::lggpu {

// ---------------------------------------------------------------- gemm32
// prefill (W8A8 MMA) High-throughput prefill for Int8Linear using
// gemm32_1024.lgb (INT8 MMA, 6.9 TOPS peak / 0.745 TOPS measured, ~5-8x faster
// than fgemm32 and 30-60x faster than CPU). Supports arbitrary m >= 32,
// arbitrary n >= 64, arbitrary k >= 128 via:
//   - dynamic per-row fp32->int8 activation quantization (OpenMP)
//   - K-chunking (<= 1792) + N-tiling (keeping blocks <= 1024 per dispatch)
//   - 256 MiB LRU cache of packed B chunks (invalidated automatically in
//   InvalidateGemv7PacksForBo)

int g_prefill_mma_mode =
    -1; // -1 = env LGGPU_TORCH_PREFILL_MMA, 0 = off, 1 = on

std::unordered_map<int, MmImage> g_g32_kdepth_images;
std::unordered_map<int, MmImage> g_g32_f32_kdepth_images;

inline int64_t PickGemm32ChunkMax(int64_t m_pad, int64_t k) {
  return ::lggpu::rt::gemm::pick_gemm32_chunk_max(m_pad, k, Cfg().no_kdepth);
}

MmImage* Gemm32ImageFor(int* io_kb) {
  return ::lggpu::rt::gemm::resolve_gemm32_i32_with_fallback(
      io_kb, [](int kb) -> MmImage* {
        auto it = g_g32_kdepth_images.find(kb);
        if (it != g_g32_kdepth_images.end())
          return &it->second;
        char fname[64];
        ::lggpu::rt::gemm::format_gemm32_i32_image_name(fname, sizeof fname, kb);
        const std::string path = lggpu_kernel_path(fname);
        MmImage img;
        if (LoadMmFrom(path.c_str(), img)) {
          auto [ins, _] = g_g32_kdepth_images.emplace(kb, std::move(img));
          return &ins->second;
        }
        return nullptr;
      });
}

MmImage* Gemm32F32ImageFor(int kb) {
  char fname[64];
  if (!::lggpu::rt::gemm::format_gemm32_f32_image_name(fname, sizeof fname, kb))
    return nullptr;
  auto it = g_g32_f32_kdepth_images.find(kb);
  if (it != g_g32_f32_kdepth_images.end())
    return &it->second;
  static std::unordered_map<int, bool> missing;
  if (missing.count(kb))
    return nullptr;
  const std::string path = lggpu_kernel_path(fname);
  MmImage img;
  if (LoadMmFrom(path.c_str(), img) && img.arg_count >= 11) {
    auto [ins, _] = g_g32_f32_kdepth_images.emplace(kb, std::move(img));
    return &ins->second;
  }
  missing[kb] = true;
  return nullptr;
}

inline bool StageGemm32Epi(
    int cur,
    int64_t m_real,
    int64_t m_pad,
    int64_t nc_real,
    int64_t nc_pad,
    const float* a_scale,
    const float* w_scale,
    const float* bias,
    uint64_t* out_a_va,
    uint64_t* out_w_va,
    uint64_t* out_b_va) {
  const size_t total = static_cast<size_t>(m_pad) * sizeof(float) +
      2 * static_cast<size_t>(nc_pad) * sizeof(float);
  if (!Ensure(g_g32, &g_g32.epi[cur], &g_g32.epi_bytes[cur], total))
    return false;
  ::lggpu::rt::gemm::stage_gemm32_epi(
      static_cast<float*>(g_g32.epi[cur]->cpu),
      g_g32.epi[cur]->va,
      m_real,
      m_pad,
      nc_real,
      nc_pad,
      a_scale,
      w_scale,
      bias,
      out_a_va,
      out_w_va,
      out_b_va);
  return true;
}

inline void CopyF32Strided(
    const float* __restrict__ src,
    int64_t src_stride,
    float* __restrict__ dst,
    int64_t m,
    int64_t dst_stride,
    int64_t n0,
    int64_t nc_real) {
  ::lggpu::rt::gemm::copy_f32_strided(
      src, src_stride, dst, m, dst_stride, n0, nc_real);
}

struct TorchGemm32OpsBase {
  using KernelHandle = const MmImage*;
  KcdSlotRingGuard& ring;
  const char* launch_tag;

  bool ensure_ticket_bo(unsigned slot, size_t bytes) {
    return Ensure(g_g32, &g_g32.tickets[slot], &g_g32.t_bytes[slot], bytes);
  }
  bool ensure_a_bo(unsigned slot, size_t bytes) {
    return Ensure(g_g32, &g_g32.a[slot], &g_g32.a_bytes[slot], bytes);
  }
  bool ensure_c_bo(unsigned slot, size_t bytes) {
    return Ensure(g_g32, &g_g32.c[slot], &g_g32.c_bytes[slot], bytes);
  }
  void* slot_ticket_cpu(unsigned slot) const {
    return g_g32.tickets[slot]->cpu;
  }
  uint64_t slot_ticket_va(unsigned slot) const {
    return g_g32.tickets[slot]->va;
  }
  uint64_t slot_a_va(unsigned slot) const {
    return g_g32.a[slot]->va;
  }
  void* slot_c_cpu(unsigned slot) const {
    return g_g32.c[slot]->cpu;
  }
  uint64_t slot_c_va(unsigned slot) const {
    return g_g32.c[slot]->va;
  }

  bool resolve_kernel(
      bool try_f32_epi,
      int64_t kc,
      int* io_kb,
      bool* out_use_f32,
      KernelHandle* out_kh) const {
    MmImage* img_p = try_f32_epi ? Gemm32F32ImageFor(*io_kb) : nullptr;
    const bool f32_ok = (img_p != nullptr && *io_kb * 16 >= kc);
    if (!f32_ok)
      img_p = Gemm32ImageFor(io_kb);
    if (img_p == nullptr || *io_kb * 16 < kc)
      return false;
    *out_use_f32 = f32_ok;
    *out_kh = img_p;
    return true;
  }
  bool compute_geom(
      int64_t m_pad,
      int64_t k_eff,
      int64_t nc_pad,
      uint32_t* gmagic,
      uint32_t* gshift,
      uint32_t* rows_real,
      uint32_t* items,
      uint32_t* groups,
      uint32_t* grid) const {
    Gemm32Geom geom{};
    if (!gemm32_geom(m_pad, k_eff, nc_pad, &geom) || geom.blocks > 1024)
      return false;
    *gmagic = geom.gmagic;
    *gshift = geom.gshift;
    *rows_real = geom.rows_real;
    *items = geom.items;
    *groups = geom.groups;
    *grid = geom.grid;
    return true;
  }
  bool launch_tile(
      unsigned cur,
      bool use_ring,
      KernelHandle kh,
      const uint64_t* ptrs,
      uint32_t n_ptrs,
      uint32_t items,
      uint32_t groups,
      uint32_t grid,
      uint64_t b_va,
      int64_t m_real,
      int64_t nc_pad,
      int64_t k0,
      int64_t kc,
      int kb_stride) {
    const MmImage& img = *kh;
    std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
    if (!BuildMmKernarg(
            img, ptrs, n_ptrs, kernarg.data(), kernarg.size(), items, groups, 32u)) {
      return false;
    }
    lggpu_kcd_launch_spec spec{};
    BoCtx* code_bo = nullptr;
    if (!InitMmSlotLaunchSpec(
            &spec,
            img,
            cur,
            use_ring,
            16384u,
            kernarg.data(),
            kernarg.size(),
            grid,
            !Cfg().sm_zero,
            &code_bo)) {
      return false;
    }
    PatchGemm32CodeBo(img, code_bo, g_g32.a[cur]->va, b_va);
    const int rc = use_ring ? (ring.submit_slot(cur, &spec) ? 0 : -1)
                            : lggpu_kcd_launch_run(&spec);
    if (rc != 0) {
      fprintf(
          stderr,
          "lggpu: gemm32 %s rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
          launch_tag,
          rc,
          (long long)m_real,
          (long long)nc_pad,
          (long long)k0,
          (long long)kc,
          kb_stride);
      return false;
    }
    return true;
  }
};

Gemm32BPackCache g_gemm32_b_cache;
Gemm32Q4BPackCache g_gemm32_q4_b_cache;

bool prefill_mma_enabled() {
  if (g_prefill_mma_mode >= 0)
    return g_prefill_mma_mode != 0;
  return Cfg().prefill_mma;
}

void set_prefill_mma_enabled(bool enabled) {
  g_prefill_mma_mode = enabled ? 1 : 0;
}

bool LaunchGemm32PrefillOut(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    const int8_t* b_cache_key) {
  if (m <= 0 || n <= 0 || k <= 0)
    return false;

  const int64_t m_pad = ((m + 63) / 64) * 64;
  const int64_t row_blocks = m_pad / 64;
  if (row_blocks > 1024)
    return false;

  LggpuSyncBeforeHostRead();
  std::vector<int64_t> outlier_rows;
  if (!Cfg().mma_no_outlier_guard) {
    const float inv_k = 1.0f / static_cast<float>(k);
    int64_t n_outlier = 0;
    for (int64_t r = 0; r < m; ++r) {
      const float* xr = a_f32 + r * k;
      float amax = 0.0f;
      float sabs = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        const float v = std::fabs(xr[j]);
        sabs += v;
        if (v > amax)
          amax = v;
      }
      if (amax > 1e-4f && amax > 64.0f * (sabs * inv_k)) {
        ++n_outlier;
        outlier_rows.push_back(r);
      }
    }
    const int64_t pct = Cfg().q4_outlier_pct;
    if (pct < 100 && n_outlier * 100 >= std::max<int64_t>(1, m) * pct) {
      return false;
    }
  }

  thread_local std::vector<int8_t> q_a;
  thread_local std::vector<float> a_scale;
  q_a.resize(static_cast<size_t>(m) * k);
  a_scale.resize(static_cast<size_t>(m));
  lggpu_quant_rowwise_f32_i8(a_f32, q_a.data(), a_scale.data(), m, k);

  KcdSlotRingGuard ring;
  if (!ring.acquire())
    return false;

  struct TorchW8A8Ops : TorchGemm32OpsBase {
    const int8_t* w_nk;
    const int8_t* b_cache_key;
    int64_t m;
    int64_t n;
    const float* bias;
    float* out_f32;

    TorchW8A8Ops(
        KcdSlotRingGuard& r,
        const int8_t* w,
        const int8_t* bk,
        int64_t mv,
        int64_t nv,
        const float* b,
        float* of)
        : TorchGemm32OpsBase{r, "prefill"}, w_nk(w), b_cache_key(bk),
          m(mv), n(nv), bias(b), out_f32(of) {}

    bool get_b_bo(
        unsigned,
        int64_t n0,
        int64_t nc_real,
        int64_t nc_pad,
        int64_t k_total,
        int64_t k0,
        int64_t kc,
        int kb_stride,
        size_t,
        bool,
        uint64_t* out_va) const {
      BoCtx* b_bo = g_gemm32_b_cache.get(
          w_nk, n0, nc_real, nc_pad, k_total, k0, kc, kb_stride, b_cache_key);
      if (b_bo == nullptr)
        return false;
      *out_va = b_bo->va;
      return true;
    }
    bool stage_epi(
        unsigned cur,
        int64_t m_real,
        int64_t m_pad,
        int64_t nc_real,
        int64_t nc_pad,
        const float* a_sc,
        const float* w_sc,
        const float* bias_slice,
        uint64_t* a_va,
        uint64_t* w_va,
        uint64_t* b_va) const {
      return StageGemm32Epi(
          static_cast<int>(cur),
          m_real,
          m_pad,
          nc_real,
          nc_pad,
          a_sc,
          w_sc,
          bias_slice,
          a_va,
          w_va,
          b_va);
    }
    void pack_a(
        const int8_t* qa,
        int64_t m_real,
        int64_t m_pad,
        int64_t k_total,
        int64_t k0,
        int64_t kc,
        int kb_stride,
        unsigned cur) const {
      lggpu_pack_a_i8(
          qa,
          m_real,
          m_pad,
          k_total,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.a[cur]->cpu));
    }
    void dequant_c_i32_acc(
        const int32_t* c_dev,
        int64_t nc_pad,
        const float* a_sc,
        const float* w_sc_off,
        float* out_ptr,
        int64_t m_real,
        int64_t n_total,
        int64_t n0,
        int64_t nc_real,
        int acc_flag) const {
      lggpu_dequant_c_i32_f32_acc(
          c_dev, nc_pad, a_sc, w_sc_off, out_ptr, m_real, n_total, n0, nc_real, acc_flag);
    }
    void add_i32_strided(
        int32_t* acc_ptr,
        const int32_t* c_dev,
        int64_t m_real,
        int64_t nc_real,
        int64_t nc_pad) const {
      lggpu_add_i32_strided(acc_ptr, c_dev, m_real, nc_real, nc_pad);
    }
    void dequant_c_i32(
        const int32_t* acc_ptr,
        const float* a_sc,
        const float* w_sc_off,
        float* out_ptr,
        int64_t m_real,
        int64_t n_total,
        int64_t n0,
        int64_t nc_real) const {
      lggpu_dequant_c_i32_f32(
          acc_ptr, a_sc, w_sc_off, out_ptr, m_real, n_total, n0, nc_real);
    }
    void apply_bias(int64_t n0, int64_t nc_real) const {
      if (bias != nullptr) {
        at::native::lsx_add_bias_rows_strided_inplace_f32(
            out_f32 + n0, n, bias + n0, m, nc_real);
      }
    }
  } ops{ring, w_nk, b_cache_key, m, n, bias, out_f32};

  const unsigned cfg_slots = async_ring_enabled() ? 2u : 1u;
  const bool f32_epi_ok = Cfg().f32_epi && !Cfg().no_kdepth;
  if (!::lggpu::rt::gemm::run_w8a8_prefill<LGGPU_KCD_RING_SLOTS>(
          m,
          n,
          k,
          q_a.data(),
          a_scale.data(),
          const_cast<float*>(w_scale),
          bias,
          out_f32,
          out_va,
          cfg_slots,
          Cfg().no_kdepth,
          f32_epi_ok,
          false,
          ops,
          ring)) {
    return false;
  }
  for (int64_t r : outlier_rows) {
    float* row = out_f32 + r * n;
    at::native::lsx_w8a32_mm_f32(a_f32 + r * k, w_nk, w_scale, row, 1, n, k);
    if (bias != nullptr) {
      at::native::lsx_add_inplace_f32(row, bias, n);
    }
  }
  return true;
}

bool LaunchGemm32Prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32) {
  return LaunchGemm32PrefillOut(
      m, n, k, a_f32, w_nk, w_scale, out_f32, nullptr, 0);
}

bool LaunchGemm32Conv2d2D(
    const float* inp,
    const int8_t* w_nk,
    const float* w_scale,
    const float* bias,
    float* outp,
    int64_t N,
    int64_t IC,
    int64_t OC,
    int64_t H,
    int64_t W,
    int64_t KH,
    int64_t KW,
    int64_t sh,
    int64_t sw,
    int64_t ph,
    int64_t pw,
    int64_t dh,
    int64_t dw,
    int64_t OH,
    int64_t OW) {
  const int64_t OHW = OH * OW;
  const int64_t M_total = N * OHW;
  const int64_t K = IC * KH * KW;
  if (M_total < 16 || OC < 64 || K < 128)
    return false;

  const int64_t nc_pad = ((OC + 63) / 64) * 64;
  const int64_t n_blocks = nc_pad / 64;
  if (n_blocks > 1024)
    return false;
  const int64_t single_tile_rows = std::max<int64_t>(1, 1024 / n_blocks) * 64;
  int64_t band_max = std::min<int64_t>(
      std::min<int64_t>(8192, single_tile_rows),
      (20ll << 20) / std::max<int64_t>(1, K));
  band_max = std::max<int64_t>(64, (band_max / 64) * 64);
  if ((band_max / 64) * n_blocks > 1024)
    return false;

  LggpuSyncBeforeHostRead();

  const int64_t k_chunk_max =
      PickGemm32ChunkMax(((std::min(band_max, M_total) + 63) / 64) * 64, K);
  const int64_t n_kchunks = (K + k_chunk_max - 1) / k_chunk_max;
  const bool try_f32_epi =
      (n_kchunks == 1) && Cfg().f32_epi && !Cfg().no_kdepth;
  const int64_t num_bands = (M_total + band_max - 1) / band_max;
  const size_t t_bytes = 64u << 10;
  const bool dbl = async_ring_enabled();
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;
  if (dbl && !Ensure(g_g32, &g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes))
    return false;

  thread_local std::vector<int8_t> q_a[2];
  thread_local std::vector<float> a_scale[2];
  thread_local std::vector<int32_t> acc_i32;

  auto prep_band = [&](int64_t b) {
    const int slot = static_cast<int>(b & 1);
    const int64_t r0 = b * band_max;
    const int64_t m_band = std::min(band_max, M_total - r0);
    q_a[slot].resize(static_cast<size_t>(m_band) * K);
    a_scale[slot].resize(static_cast<size_t>(m_band));
    lggpu_im2col_quant_2d_dil_i8(
        inp,
        q_a[slot].data(),
        a_scale[slot].data(),
        IC,
        H,
        W,
        KH,
        KW,
        sh,
        sw,
        ph,
        pw,
        dh,
        dw,
        OH,
        OW,
        r0,
        m_band);
  };

  prep_band(0);

  int dispatch_idx = 0;
  bool has_prev = false;
  int prev_slot = 0;
  SlotRelease release_slot(dbl, has_prev, prev_slot);
  int64_t prev_b = 0, prev_kidx = 0, prev_r0 = 0, prev_m = 0;
  bool prev_use_f32 = false;

  auto flush_prev = [&]() -> bool {
    if (!has_prev)
      return true;
    if (!release_slot.wait(static_cast<unsigned>(prev_slot)))
      return false;
    const int pslot = static_cast<int>(prev_b & 1);
    if (prev_use_f32) {
      lggpu_f32_to_nchw_f32(
          static_cast<const float*>(g_g32.c[prev_slot]->cpu),
          outp,
          nc_pad,
          OC,
          OHW,
          prev_r0,
          prev_m);
    } else {
      const int32_t* c_dev =
          static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu);
      if (prev_kidx == n_kchunks - 1) {
        lggpu_dequant_c_i32_to_nchw_bias_f32(
            prev_kidx > 0 ? acc_i32.data() : nullptr,
            c_dev,
            nc_pad,
            a_scale[pslot].data(),
            w_scale,
            bias,
            outp,
            OC,
            OHW,
            prev_r0,
            prev_m,
            prev_kidx > 0 ? 1 : 0);
      } else {
        if (prev_kidx == 0) {
          acc_i32.assign(static_cast<size_t>(prev_m) * OC, 0);
        }
        lggpu_add_i32_strided(acc_i32.data(), c_dev, prev_m, OC, nc_pad);
      }
    }
    has_prev = false;
    return true;
  };

  for (int64_t b = 0; b < num_bands; ++b) {
    const int bslot = static_cast<int>(b & 1);
    const int64_t r0 = b * band_max;
    const int64_t m_band = std::min(band_max, M_total - r0);
    const int64_t m_pad = ((m_band + 63) / 64) * 64;
    const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;

    for (int64_t kidx = 0; kidx < n_kchunks; ++kidx) {
      const int cur = dbl ? (dispatch_idx & 1) : 0;
      const int64_t k0 = kidx * k_chunk_max;
      const int64_t kc = std::min(k_chunk_max, K - k0);
      int kb_stride = PickGemm32Kb(kc);
      MmImage* img_p = try_f32_epi ? Gemm32F32ImageFor(kb_stride) : nullptr;
      bool use_f32_epi = (img_p != nullptr && kb_stride * 16 >= kc);
      if (!use_f32_epi) {
        img_p = Gemm32ImageFor(&kb_stride);
      }
      if (img_p == nullptr || kb_stride * 16 < kc)
        return false;
      const MmImage& img = *img_p;
      Gemm32Geom geom{};
      if (!gemm32_geom(
              m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom))
        return false;
      const size_t a_bytes =
          static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;
      if (!Ensure(g_g32, &g_g32.a[cur], &g_g32.a_bytes[cur], a_bytes) ||
          !Ensure(g_g32, &g_g32.c[cur], &g_g32.c_bytes[cur], c_bytes)) {
        return false;
      }

      uint64_t epi_a_va = 0, epi_w_va = 0, epi_b_va = 0;
      if (use_f32_epi &&
          !StageGemm32Epi(
              cur,
              m_band,
              m_pad,
              OC,
              nc_pad,
              a_scale[bslot].data(),
              w_scale,
              bias,
              &epi_a_va,
              &epi_w_va,
              &epi_b_va)) {
        return false;
      }

      lggpu_pack_a_i8(
          q_a[bslot].data(),
          m_band,
          m_pad,
          K,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.a[cur]->cpu));
      BoCtx* b_bo =
          g_gemm32_b_cache.get(w_nk, 0, OC, nc_pad, K, k0, kc, kb_stride);
      if (b_bo == nullptr)
        return false;
      std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

      std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
      const uint64_t ptrs[11] = {
          g_g32.a[cur]->va,
          b_bo->va,
          g_g32.c[cur]->va,
          static_cast<uint64_t>(nc_pad),
          g_g32.tickets[cur]->va,
          static_cast<uint64_t>(geom.gmagic),
          static_cast<uint64_t>(geom.gshift),
          static_cast<uint64_t>(geom.rows_real),
          epi_a_va,
          epi_w_va,
          epi_b_va};
      if (!BuildMmKernarg(
              img,
              ptrs,
              11u,
              kernarg.data(),
              kernarg.size(),
              geom.items,
              geom.groups,
              32u))
        return false;

      lggpu_kcd_launch_spec spec{};
      BoCtx* code_bo = nullptr;
      if (!InitMmSlotLaunchSpec(
              &spec,
              img,
              static_cast<unsigned>(cur),
              dbl,
              16384u,
              kernarg.data(),
              kernarg.size(),
              geom.grid,
              !Cfg().sm_zero,
              &code_bo)) {
        return false;
      }
      PatchGemm32CodeBo(img, code_bo, g_g32.a[cur]->va, b_bo->va);
      int rc = 0;
      if (dbl) {
        rc = release_slot.submit(static_cast<unsigned>(cur), &spec) ? 0 : -1;
      } else {
        rc = lggpu_kcd_launch_run(&spec);
      }
      if (rc != 0) {
        fprintf(
            stderr,
            "lggpu: gemm32 conv2d rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
            rc,
            (long long)m_band,
            (long long)nc_pad,
            (long long)k0,
            (long long)kc,
            kb_stride);
        return false;
      }

      if (dbl) {
        if (!flush_prev()) {
          return false;
        }
        // Overlap CPU im2col+quant for next band while GPU executes chunk 0 of
        // this band.
        if (kidx == 0 && b + 1 < num_bands) {
          prep_band(b + 1);
        }
        has_prev = true;
        prev_slot = cur;
        prev_b = b;
        prev_kidx = kidx;
        prev_r0 = r0;
        prev_m = m_band;
        prev_use_f32 = use_f32_epi;
        ++dispatch_idx;
      } else if (use_f32_epi) {
        lggpu_f32_to_nchw_f32(
            static_cast<const float*>(g_g32.c[0]->cpu),
            outp,
            nc_pad,
            OC,
            OHW,
            r0,
            m_band);
      } else {
        const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[0]->cpu);
        if (kidx == n_kchunks - 1) {
          lggpu_dequant_c_i32_to_nchw_bias_f32(
              kidx > 0 ? acc_i32.data() : nullptr,
              c_dev,
              nc_pad,
              a_scale[bslot].data(),
              w_scale,
              bias,
              outp,
              OC,
              OHW,
              r0,
              m_band,
              kidx > 0 ? 1 : 0);
        } else {
          if (kidx == 0)
            acc_i32.assign(static_cast<size_t>(m_band) * OC, 0);
          lggpu_add_i32_strided(acc_i32.data(), c_dev, m_band, OC, nc_pad);
        }
      }
    }
    if (!dbl && b + 1 < num_bands) {
      prep_band(b + 1);
    }
  }
  if (dbl && !flush_prev()) {
    return false;
  }
  return true;
}

bool LaunchGemm32PrefillQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* a_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* out_f32,
    const float* bias,
    uint64_t out_va,
    bool b_cache_ok) {
  if (m <= 0 || n <= 0 || k <= 0 || group_size <= 0 || (group_size % 16) != 0)
    return false;

  // Outlier-aware mixed-precision guard (protects Qwen2.5 / Llama BOS-sink and
  // down_proj activation spikes where max / mean_abs > 32 would squash 99% of
  // channels under int8): normal layers (max/mean ~ 4..15) take zero
  // overhead; the outlier rows are repaired in exact W4A32 after MMA; when more
  // than LGGPU_TORCH_Q4_OUTLIER_PCT percent of rows are extreme outliers the
  // whole layer falls back to exact W4A32.
  //
  // With LGGPU_TORCH_Q4_COL_REPAIR=J the layer no longer falls back: the J
  // largest-magnitude columns of every row are clipped out of the int8 row
  // quantisation and their contribution is added back in fp32 afterwards, which
  // costs J*n per row instead of k*n.  Measured on the PaddleOCR-VL-1.8
  // projector (50x4608x4608, 50/50 rows over threshold, spikes in ~4 columns):
  // rel error vs exact W4A32 9.5e-2 -> 8.3e-3 at J=4, for 4/4608 of the work.
  const int64_t col_repair =
      std::min<int64_t>(Cfg().q4_col_repair, std::max<int64_t>(0, k - 1));
  std::vector<int64_t> outlier_rows;
  // clipped[r * col_repair + j] = column index clipped out of row r, and its
  // original value (the launcher quantises a clipped copy of the row).
  std::vector<int32_t> clip_cols;
  std::vector<float> clip_vals;
  std::vector<float> a_clipped;
  if (!Cfg().mma_no_outlier_guard) {
    const float inv_k = 1.0f / static_cast<float>(k);
    int64_t n_outlier = 0;
    for (int64_t r = 0; r < m; ++r) {
      const float* xr = a_f32 + r * k;
      float amax = 0.0f;
      float sabs = 0.0f;
      for (int64_t j = 0; j < k; ++j) {
        const float v = std::fabs(xr[j]);
        sabs += v;
        if (v > amax)
          amax = v;
      }
      if (amax > 1e-4f && amax > 64.0f * (sabs * inv_k)) {
        ++n_outlier;
        outlier_rows.push_back(r);
      }
    }
    const int64_t pct = Cfg().q4_outlier_pct;
    const bool reject =
        pct < 100 && n_outlier * 100 >= std::max<int64_t>(1, m) * pct;
    if (reject && col_repair <= 0) {
      return false;
    }
    if (reject && col_repair > 0) {
      // The layer would have been rejected; repair its rows by column instead.
      a_clipped.assign(a_f32, a_f32 + static_cast<size_t>(m) * k);
      clip_cols.assign(static_cast<size_t>(m) * col_repair, -1);
      clip_vals.assign(static_cast<size_t>(m) * col_repair, 0.0f);
      for (int64_t r = 0; r < m; ++r) {
        float* row = a_clipped.data() + r * k;
        // Repeatedly clip the current maximum until the row's ratio is under
        // the threshold or the column budget is spent.  A single pass over the
        // J largest values is not enough when removing one exposes the next.
        for (int64_t j = 0; j < col_repair; ++j) {
          float mx = 0.0f;
          int64_t at = -1;
          for (int64_t c = 0; c < k; ++c) {
            const float v = std::fabs(row[c]);
            if (v > mx) {
              mx = v;
              at = c;
            }
          }
          if (at < 0 || mx <= 1e-4f)
            break;
          const size_t slot = static_cast<size_t>(r) * col_repair + j;
          clip_cols[slot] = static_cast<int32_t>(at);
          clip_vals[slot] = row[at];
          row[at] = 0.0f;
        }
      }
    }
  }
  if (!a_clipped.empty()) {
    // Rows repaired by column must not ALSO be re-run through the whole-row
    // W4A32 pass below: their clipped product plus the fp32 column terms is the
    // answer.
    outlier_rows.clear();
  }
  const float* a_used = a_clipped.empty() ? a_f32 : a_clipped.data();

  const int64_t m_pad = ((m + 63) / 64) * 64;
  if ((m_pad / 64) > 1024)
    return false;

  KcdSlotRingGuard ring;
  if (!ring.acquire())
    return false;

  struct TorchW4A8Ops : TorchGemm32OpsBase {
    int64_t m;
    int64_t n;
    int64_t group_size;
    const float* a_used;
    const uint8_t* w_packed;
    const float* w_scales;
    const float* bias;
    float* out_f32;
    bool b_cache_ok;
    std::vector<int8_t> q_a;
    std::vector<float> a_scale_buf[LGGPU_KCD_RING_SLOTS];
    std::vector<float> w_scale_buf[LGGPU_KCD_RING_SLOTS];

    TorchW4A8Ops(
        KcdSlotRingGuard& r,
        int64_t mv,
        int64_t nv,
        int64_t gs,
        const float* au,
        const uint8_t* wp,
        const float* ws,
        const float* b,
        float* of,
        bool bco)
        : TorchGemm32OpsBase{r, "q4 prefill"}, m(mv), n(nv), group_size(gs),
          a_used(au), w_packed(wp), w_scales(ws), bias(b), out_f32(of),
          b_cache_ok(bco) {}

    bool ensure_ticket_bo(unsigned slot, size_t bytes) {
      a_scale_buf[slot].resize(static_cast<size_t>(m));
      return TorchGemm32OpsBase::ensure_ticket_bo(slot, bytes);
    }
    bool get_b_bo(
        unsigned cur,
        int64_t n0,
        int64_t nc_real,
        int64_t nc_pad,
        int64_t k_total,
        int64_t k0,
        int64_t kc,
        int kb_stride,
        size_t b_bytes,
        bool,
        uint64_t* out_va) {
      if (Cfg().q4_b_cache && b_cache_ok) {
        const Gemm32Q4BPackEntry* cached = g_gemm32_q4_b_cache.get(
            w_packed,
            w_scales,
            group_size,
            n0,
            nc_real,
            nc_pad,
            k_total,
            k0,
            kc,
            kb_stride);
        if (cached != nullptr) {
          w_scale_buf[cur].assign(cached->w_sc.begin(), cached->w_sc.end());
          *out_va = cached->bo->va;
          return true;
        }
      }
      if (!Ensure(g_g32, &g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes))
        return false;
      w_scale_buf[cur].resize(static_cast<size_t>(nc_real));
      lggpu_pack_b_nk_i4_to_i8(
          w_packed,
          w_scales,
          group_size,
          n0,
          nc_real,
          nc_pad,
          k_total,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.b[cur]->cpu),
          w_scale_buf[cur].data());
      *out_va = g_g32.b[cur]->va;
      return true;
    }
    void pack_a(
        int64_t m_real,
        int64_t m_pad_arg,
        int64_t k_total,
        int64_t k0,
        int64_t kc,
        int kb_stride,
        unsigned cur) {
      q_a.resize(static_cast<size_t>(m_real) * kc);
      lggpu_quant_rowwise_slice_f32_i8(
          a_used, q_a.data(), a_scale_buf[cur].data(), m_real, k_total, k0, kc);
      lggpu_pack_a_i8(
          q_a.data(),
          m_real,
          m_pad_arg,
          kc,
          0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.a[cur]->cpu));
    }
    bool stage_epi(
        unsigned cur,
        int64_t m_real,
        int64_t m_pad_arg,
        int64_t n0,
        int64_t nc_real,
        int64_t nc_pad,
        uint64_t* a_va,
        uint64_t* w_va,
        uint64_t* b_va) const {
      return StageGemm32Epi(
          static_cast<int>(cur),
          m_real,
          m_pad_arg,
          nc_real,
          nc_pad,
          a_scale_buf[cur].data(),
          w_scale_buf[cur].data(),
          bias != nullptr ? (bias + n0) : nullptr,
          a_va,
          w_va,
          b_va);
    }
    void flush_i32_tile(
        const ::lggpu::rt::gemm::PendingGemm32Tile& pt,
        const int32_t* c_dev,
        int64_t) const {
      lggpu_dequant_c_i32_f32_acc(
          c_dev,
          pt.nc_pad,
          a_scale_buf[pt.slot].data(),
          w_scale_buf[pt.slot].data(),
          out_f32,
          m,
          n,
          pt.n0,
          pt.nc_real,
          pt.kidx > 0 ? 1 : 0);
      if (pt.kidx == 0 && bias != nullptr) {
        at::native::lsx_add_bias_rows_strided_inplace_f32(
            out_f32 + pt.n0, n, bias + pt.n0, m, pt.nc_real);
      }
    }
  };

  TorchW4A8Ops w4_ops{
      ring, m, n, group_size, a_used, w_packed, w_scales, bias, out_f32, b_cache_ok};
  const unsigned cfg_slots = async_ring_enabled() ? 2u : 1u;
  const bool f32_epi_ok = Cfg().f32_epi && !Cfg().no_kdepth;
  if (!::lggpu::rt::gemm::run_gemm32_prefill<LGGPU_KCD_RING_SLOTS>(
          m,
          n,
          k,
          group_size,
          16384,
          out_f32,
          out_va,
          cfg_slots,
          Cfg().no_kdepth,
          f32_epi_ok,
          false,
          w4_ops,
          ring)) {
    return false;
  }

  // Column repair: add back, in fp32, the contribution of every activation
  // column that was clipped out of the int8 row quantisation.  Each clipped
  // column needs one dequantised weight column (n floats), so the whole pass is
  // m * J * n work against the k*n per row the W4A32 fallback would have cost.
  if (!clip_cols.empty()) {
    LggpuSyncBeforeHostRead();
    std::vector<float> wcol(static_cast<size_t>(n));
    // Columns repeat across rows (the same channel spikes in every row), so
    // dequantise each distinct column once.
    std::unordered_map<int32_t, std::vector<float>> wcols;
    for (int64_t r = 0; r < m; ++r) {
      float* row = out_f32 + r * n;
      for (int64_t j = 0; j < col_repair; ++j) {
        const size_t slot = static_cast<size_t>(r) * col_repair + j;
        const int32_t c = clip_cols[slot];
        if (c < 0)
          continue;
        auto it = wcols.find(c);
        if (it == wcols.end()) {
          std::vector<float> col(static_cast<size_t>(n));
          lggpu_w4_column_f32(
              w_packed, w_scales, n, k, group_size, c, col.data());
          it = wcols.emplace(c, std::move(col)).first;
        }
        const float xv = clip_vals[slot];
        const float* wc = it->second.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (n >= 2048)
#endif
        for (int64_t e = 0; e < n; ++e) {
          row[e] += xv * wc[e];
        }
      }
    }
  }

  // Exact W4A32 repair for any extreme activation-outlier rows (e.g. BOS
  // attention-sink).  The epilogue has already added the bias to those rows by
  // now, and the repair overwrites the row with the bare product, so the bias
  // is re-added here.
  for (int64_t r : outlier_rows) {
    float* row = out_f32 + r * n;
    at::native::lsx_w4a32_mm_f32(
        a_f32 + r * k, w_packed, w_scales, row, 1, n, k, group_size);
    if (bias != nullptr) {
      at::native::lsx_add_inplace_f32(row, bias, n);
    }
  }
  return true;
}

bool LaunchGemm32DxQ4(
    int64_t m,
    int64_t n,
    int64_t k,
    int64_t group_size,
    const float* dy_f32,
    const uint8_t* w_packed,
    const float* w_scales,
    float* dx_f32) {
  if (m <= 0 || n <= 0 || k <= 0 || group_size <= 0 || (group_size % 32) != 0 ||
      (k % 32) != 0) {
    return false;
  }

  // Zero-row compression: skip masked CrossEntropy prompt positions cleanly.
  std::vector<int64_t> active_rows;
  active_rows.reserve(static_cast<size_t>(m));
  for (int64_t r = 0; r < m; ++r) {
    const float* row = dy_f32 + r * n;
    bool nz = false;
    for (int64_t c = 0; c < n; ++c) {
      if (row[c] != 0.0f) {
        nz = true;
        break;
      }
    }
    if (nz) {
      active_rows.push_back(r);
    } else {
      std::memset(dx_f32 + r * k, 0, static_cast<size_t>(k) * sizeof(float));
    }
  }
  const int64_t active_m = static_cast<int64_t>(active_rows.size());
  if (active_m == 0)
    return true;

  std::vector<float> dy_act, dx_act;
  const float* dy_ptr = dy_f32;
  float* dx_ptr = dx_f32;
  if (active_m < m) {
    dy_act.resize(static_cast<size_t>(active_m) * n);
    dx_act.resize(static_cast<size_t>(active_m) * k);
    for (int64_t ar = 0; ar < active_m; ++ar) {
      std::memcpy(
          dy_act.data() + ar * n,
          dy_f32 + active_rows[static_cast<size_t>(ar)] * n,
          static_cast<size_t>(n) * sizeof(float));
    }
    dy_ptr = dy_act.data();
    dx_ptr = dx_act.data();
  }

  if (active_m <= 2 && static_cast<double>(n) * k < 16e6) {
    at::native::lsx_w4a32_dx_f32(
        dy_ptr, w_packed, w_scales, dx_ptr, active_m, n, k, group_size);
    if (active_m < m) {
      for (int64_t ar = 0; ar < active_m; ++ar) {
        std::memcpy(
            dx_f32 + active_rows[static_cast<size_t>(ar)] * k,
            dx_ptr + ar * k,
            static_cast<size_t>(k) * sizeof(float));
      }
    }
    return true;
  }

  const int64_t m_pad = ((active_m + 63) / 64) * 64;
  const int64_t row_blocks = m_pad / 64;
  if (row_blocks > 1024)
    return false;
  const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
  const int64_t n_tile_max = std::min<int64_t>(max_n_blocks * 64, 16384);
  const int64_t n_tiles = (k + n_tile_max - 1) / n_tile_max;
  std::vector<uint8_t> tile_written(static_cast<size_t>(n_tiles), 0);

  const bool no_kd = Cfg().no_kdepth;
  const int64_t k_chunk_max =
      (!no_kd && (n % 1792) != 0 && n >= 2048) ? 2048 : 1792;
  const size_t t_bytes = 64u << 10;
  const bool dbl = async_ring_enabled();
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;
  if (dbl && !Ensure(g_g32, &g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes))
    return false;

  thread_local std::vector<int8_t> q_a;
  thread_local std::vector<float> a_scale_buf[2];
  thread_local std::vector<float> w_scale_buf[2];
  a_scale_buf[0].resize(static_cast<size_t>(active_m));
  a_scale_buf[1].resize(static_cast<size_t>(active_m));

  int64_t last_k0[2] = {-1, -1};
  int chunk_idx = 0;
  bool has_prev = false;
  int prev_slot = 0;
  SlotRelease release_slot(dbl, has_prev, prev_slot);
  int64_t prev_n0 = 0, prev_nc_real = 0, prev_nc_pad = 0, prev_tidx = 0;

  for (int64_t k0 = 0; k0 < n; k0 += k_chunk_max) {
    const int64_t kc = std::min(k_chunk_max, n - k0);
    bool chunk_nz = false;
    for (int64_t r = 0; r < active_m && !chunk_nz; ++r) {
      const float* row = dy_ptr + r * n + k0;
      for (int64_t j = 0; j < kc; ++j) {
        if (row[j] != 0.0f) {
          chunk_nz = true;
          break;
        }
      }
    }
    if (!chunk_nz)
      continue;

    int kb_stride = PickGemm32Kb(kc);
    MmImage* img_p = Gemm32ImageFor(&kb_stride);
    if (img_p == nullptr || kb_stride * 16 < kc) {
      return false;
    }
    const MmImage& img = *img_p;
    std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
    const size_t a_bytes =
        static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;

    int64_t t_idx = 0;
    for (int64_t n0 = 0; n0 < k; n0 += n_tile_max, ++t_idx) {
      const int cur = dbl ? (chunk_idx & 1) : 0;
      const int64_t nc_real = std::min(n_tile_max, k - n0);
      const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
      Gemm32Geom geom{};
      if (!gemm32_geom(
              m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom)) {
        return false;
      }
      const size_t b_bytes =
          static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
      const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
      if (!Ensure(g_g32, &g_g32.a[cur], &g_g32.a_bytes[cur], a_bytes) ||
          !Ensure(g_g32, &g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes) ||
          !Ensure(g_g32, &g_g32.c[cur], &g_g32.c_bytes[cur], c_bytes)) {
        return false;
      }

      if (last_k0[cur] != k0) {
        q_a.resize(static_cast<size_t>(active_m) * kc);
        lggpu_quant_rowwise_slice_f32_i8(
            dy_ptr, q_a.data(), a_scale_buf[cur].data(), active_m, n, k0, kc);
        lggpu_pack_a_i8(
            q_a.data(),
            active_m,
            m_pad,
            kc,
            0,
            kc,
            kb_stride,
            static_cast<int32_t*>(g_g32.a[cur]->cpu));
        last_k0[cur] = k0;
      }
      w_scale_buf[cur].resize(static_cast<size_t>(nc_real));
      lggpu_pack_b_kn_i4_to_i8(
          w_packed,
          w_scales,
          group_size,
          n0,
          nc_real,
          nc_pad,
          k,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.b[cur]->cpu),
          w_scale_buf[cur].data());
      std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

      std::fill(kernarg.begin(), kernarg.end(), 0);
      const uint64_t ptrs[8] = {
          g_g32.a[cur]->va,
          g_g32.b[cur]->va,
          g_g32.c[cur]->va,
          static_cast<uint64_t>(nc_pad),
          g_g32.tickets[cur]->va,
          static_cast<uint64_t>(geom.gmagic),
          static_cast<uint64_t>(geom.gshift),
          static_cast<uint64_t>(geom.rows_real)};
      if (!BuildMmKernarg(
              img,
              ptrs,
              8u,
              kernarg.data(),
              kernarg.size(),
              geom.items,
              geom.groups,
              32u)) {
        return false;
      }

      lggpu_kcd_launch_spec spec{};
      BoCtx* code_bo = nullptr;
      if (!InitMmSlotLaunchSpec(
              &spec,
              img,
              static_cast<unsigned>(cur),
              dbl,
              16384u,
              kernarg.data(),
              kernarg.size(),
              geom.grid,
              !Cfg().sm_zero,
              &code_bo)) {
        return false;
      }
      PatchGemm32CodeBo(img, code_bo, g_g32.a[cur]->va, g_g32.b[cur]->va);

      int rc = 0;
      if (dbl) {
        rc = release_slot.submit(static_cast<unsigned>(cur), &spec) ? 0 : -1;
      } else {
        rc = lggpu_kcd_launch_run(&spec);
      }
      if (rc != 0) {
        fprintf(
            stderr,
            "lggpu: gemm32 dx_q4 rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
            rc,
            (long long)active_m,
            (long long)nc_pad,
            (long long)k0,
            (long long)kc,
            kb_stride);
        return false;
      }

      if (dbl) {
        if (has_prev) {
          if (!release_slot.wait(static_cast<unsigned>(prev_slot))) {
            return false;
          }
          lggpu_dequant_c_i32_f32_acc(
              static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
              prev_nc_pad,
              a_scale_buf[prev_slot].data(),
              w_scale_buf[prev_slot].data(),
              dx_ptr,
              active_m,
              k,
              prev_n0,
              prev_nc_real,
              tile_written[static_cast<size_t>(prev_tidx)] ? 1 : 0);
          tile_written[static_cast<size_t>(prev_tidx)] = 1;
        }
        has_prev = true;
        prev_slot = cur;
        prev_n0 = n0;
        prev_nc_real = nc_real;
        prev_nc_pad = nc_pad;
        prev_tidx = t_idx;
        ++chunk_idx;
      } else {
        lggpu_dequant_c_i32_f32_acc(
            static_cast<const int32_t*>(g_g32.c[0]->cpu),
            nc_pad,
            a_scale_buf[0].data(),
            w_scale_buf[0].data(),
            dx_ptr,
            active_m,
            k,
            n0,
            nc_real,
            tile_written[static_cast<size_t>(t_idx)] ? 1 : 0);
        tile_written[static_cast<size_t>(t_idx)] = 1;
      }
    }
  }
  if (dbl && has_prev) {
    if (!release_slot.wait(static_cast<unsigned>(prev_slot))) {
      return false;
    }
    has_prev = false;
    lggpu_dequant_c_i32_f32_acc(
        static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
        prev_nc_pad,
        a_scale_buf[prev_slot].data(),
        w_scale_buf[prev_slot].data(),
        dx_ptr,
        active_m,
        k,
        prev_n0,
        prev_nc_real,
        tile_written[static_cast<size_t>(prev_tidx)] ? 1 : 0);
    tile_written[static_cast<size_t>(prev_tidx)] = 1;
  }

  for (int64_t ti = 0; ti < n_tiles; ++ti) {
    if (!tile_written[static_cast<size_t>(ti)]) {
      const int64_t n0 = ti * n_tile_max;
      const int64_t nc_real = std::min(n_tile_max, k - n0);
      for (int64_t r = 0; r < active_m; ++r) {
        std::memset(
            dx_ptr + r * k + n0,
            0,
            static_cast<size_t>(nc_real) * sizeof(float));
      }
    }
  }
  if (active_m < m) {
    for (int64_t ar = 0; ar < active_m; ++ar) {
      std::memcpy(
          dx_f32 + active_rows[static_cast<size_t>(ar)] * k,
          dx_ptr + ar * k,
          static_cast<size_t>(k) * sizeof(float));
    }
  }
  return true;
}

bool LaunchGemm32DxI8(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* dy_f32,
    const int8_t* w_i8,
    const float* w_scale,
    float* dx_f32) {
  if (m <= 0 || n <= 0 || k <= 0 || (k % 32) != 0)
    return false;

  std::vector<int64_t> active_rows;
  active_rows.reserve(static_cast<size_t>(m));
  for (int64_t r = 0; r < m; ++r) {
    const float* row = dy_f32 + r * n;
    bool nz = false;
    for (int64_t c = 0; c < n; ++c) {
      if (row[c] != 0.0f) {
        nz = true;
        break;
      }
    }
    if (nz) {
      active_rows.push_back(r);
    } else {
      std::memset(dx_f32 + r * k, 0, static_cast<size_t>(k) * sizeof(float));
    }
  }
  const int64_t active_m = static_cast<int64_t>(active_rows.size());
  if (active_m == 0)
    return true;

  std::vector<float> dy_act, dx_act;
  const float* dy_ptr = dy_f32;
  float* dx_ptr = dx_f32;
  if (active_m < m) {
    dy_act.resize(static_cast<size_t>(active_m) * n);
    dx_act.resize(static_cast<size_t>(active_m) * k);
    for (int64_t ar = 0; ar < active_m; ++ar) {
      std::memcpy(
          dy_act.data() + ar * n,
          dy_f32 + active_rows[static_cast<size_t>(ar)] * n,
          static_cast<size_t>(n) * sizeof(float));
    }
    dy_ptr = dy_act.data();
    dx_ptr = dx_act.data();
  }

  if (active_m <= 2 && static_cast<double>(n) * k < 16e6) {
    at::native::lsx_w8a32_dx_f32(dy_ptr, w_i8, w_scale, dx_ptr, active_m, n, k);
    if (active_m < m) {
      for (int64_t ar = 0; ar < active_m; ++ar) {
        std::memcpy(
            dx_f32 + active_rows[static_cast<size_t>(ar)] * k,
            dx_ptr + ar * k,
            static_cast<size_t>(k) * sizeof(float));
      }
    }
    return true;
  }

  const int64_t m_pad = ((active_m + 63) / 64) * 64;
  const int64_t row_blocks = m_pad / 64;
  if (row_blocks > 1024)
    return false;
  const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
  const int64_t n_tile_max = std::min<int64_t>(max_n_blocks * 64, 16384);
  const int64_t n_tiles = (k + n_tile_max - 1) / n_tile_max;
  std::vector<uint8_t> tile_written(static_cast<size_t>(n_tiles), 0);

  const bool no_kd = Cfg().no_kdepth;
  const int64_t k_chunk_max =
      (!no_kd && (n % 1792) != 0 && n >= 2048) ? 2048 : 1792;
  const size_t t_bytes = 64u << 10;
  const bool dbl = async_ring_enabled();
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;
  if (dbl && !Ensure(g_g32, &g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes))
    return false;

  thread_local std::vector<int8_t> q_a;
  thread_local std::vector<float> a_scale_buf[2];
  thread_local std::vector<float> unit_scale;
  a_scale_buf[0].resize(static_cast<size_t>(active_m));
  a_scale_buf[1].resize(static_cast<size_t>(active_m));
  unit_scale.assign(static_cast<size_t>(std::min(k, n_tile_max)), 1.0f);

  int64_t last_k0[2] = {-1, -1};
  int chunk_idx = 0;
  bool has_prev = false;
  int prev_slot = 0;
  SlotRelease release_slot(dbl, has_prev, prev_slot);
  int64_t prev_n0 = 0, prev_nc_real = 0, prev_nc_pad = 0, prev_tidx = 0;

  for (int64_t k0 = 0; k0 < n; k0 += k_chunk_max) {
    const int64_t kc = std::min(k_chunk_max, n - k0);
    bool chunk_nz = false;
    for (int64_t r = 0; r < active_m && !chunk_nz; ++r) {
      const float* row = dy_ptr + r * n + k0;
      for (int64_t j = 0; j < kc; ++j) {
        if (row[j] != 0.0f) {
          chunk_nz = true;
          break;
        }
      }
    }
    if (!chunk_nz)
      continue;

    int kb_stride = PickGemm32Kb(kc);
    MmImage* img_p = Gemm32ImageFor(&kb_stride);
    if (img_p == nullptr || kb_stride * 16 < kc) {
      return false;
    }
    const MmImage& img = *img_p;
    std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
    const size_t a_bytes =
        static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;

    int64_t t_idx = 0;
    for (int64_t n0 = 0; n0 < k; n0 += n_tile_max, ++t_idx) {
      const int cur = dbl ? (chunk_idx & 1) : 0;
      const int64_t nc_real = std::min(n_tile_max, k - n0);
      const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
      Gemm32Geom geom{};
      if (!gemm32_geom(
              m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom)) {
        return false;
      }
      const size_t b_bytes =
          static_cast<size_t>(nc_pad / 32) * kb_stride * 128 * 4;
      const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
      if (!Ensure(g_g32, &g_g32.a[cur], &g_g32.a_bytes[cur], a_bytes) ||
          !Ensure(g_g32, &g_g32.b[cur], &g_g32.b_bytes[cur], b_bytes) ||
          !Ensure(g_g32, &g_g32.c[cur], &g_g32.c_bytes[cur], c_bytes)) {
        return false;
      }

      if (last_k0[cur] != k0) {
        q_a.resize(static_cast<size_t>(active_m) * kc);
        lggpu_quant_rowwise_scaled_slice_f32_i8(
            dy_ptr,
            w_scale,
            q_a.data(),
            a_scale_buf[cur].data(),
            active_m,
            n,
            k0,
            kc);
        lggpu_pack_a_i8(
            q_a.data(),
            active_m,
            m_pad,
            kc,
            0,
            kc,
            kb_stride,
            static_cast<int32_t*>(g_g32.a[cur]->cpu));
        last_k0[cur] = k0;
      }
      lggpu_pack_b_kn_i8(
          w_i8,
          n0,
          nc_real,
          nc_pad,
          k,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.b[cur]->cpu));
      std::memset(g_g32.tickets[cur]->cpu, 0, t_bytes);

      std::fill(kernarg.begin(), kernarg.end(), 0);
      const uint64_t ptrs[8] = {
          g_g32.a[cur]->va,
          g_g32.b[cur]->va,
          g_g32.c[cur]->va,
          static_cast<uint64_t>(nc_pad),
          g_g32.tickets[cur]->va,
          static_cast<uint64_t>(geom.gmagic),
          static_cast<uint64_t>(geom.gshift),
          static_cast<uint64_t>(geom.rows_real)};
      if (!BuildMmKernarg(
              img,
              ptrs,
              8u,
              kernarg.data(),
              kernarg.size(),
              geom.items,
              geom.groups,
              32u)) {
        return false;
      }

      lggpu_kcd_launch_spec spec{};
      BoCtx* code_bo = nullptr;
      if (!InitMmSlotLaunchSpec(
              &spec,
              img,
              static_cast<unsigned>(cur),
              dbl,
              16384u,
              kernarg.data(),
              kernarg.size(),
              geom.grid,
              !Cfg().sm_zero,
              &code_bo)) {
        return false;
      }
      PatchGemm32CodeBo(img, code_bo, g_g32.a[cur]->va, g_g32.b[cur]->va);

      int rc = 0;
      if (dbl) {
        rc = release_slot.submit(static_cast<unsigned>(cur), &spec) ? 0 : -1;
      } else {
        rc = lggpu_kcd_launch_run(&spec);
      }
      if (rc != 0) {
        fprintf(
            stderr,
            "lggpu: gemm32 dx_i8 rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
            rc,
            (long long)active_m,
            (long long)nc_pad,
            (long long)k0,
            (long long)kc,
            kb_stride);
        return false;
      }

      if (dbl) {
        if (has_prev) {
          if (!release_slot.wait(static_cast<unsigned>(prev_slot))) {
            return false;
          }
          lggpu_dequant_c_i32_f32_acc(
              static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
              prev_nc_pad,
              a_scale_buf[prev_slot].data(),
              unit_scale.data(),
              dx_ptr,
              active_m,
              k,
              prev_n0,
              prev_nc_real,
              tile_written[static_cast<size_t>(prev_tidx)] ? 1 : 0);
          tile_written[static_cast<size_t>(prev_tidx)] = 1;
        }
        has_prev = true;
        prev_slot = cur;
        prev_n0 = n0;
        prev_nc_real = nc_real;
        prev_nc_pad = nc_pad;
        prev_tidx = t_idx;
        ++chunk_idx;
      } else {
        lggpu_dequant_c_i32_f32_acc(
            static_cast<const int32_t*>(g_g32.c[0]->cpu),
            nc_pad,
            a_scale_buf[0].data(),
            unit_scale.data(),
            dx_ptr,
            active_m,
            k,
            n0,
            nc_real,
            tile_written[static_cast<size_t>(t_idx)] ? 1 : 0);
        tile_written[static_cast<size_t>(t_idx)] = 1;
      }
    }
  }
  if (dbl && has_prev) {
    if (!release_slot.wait(static_cast<unsigned>(prev_slot))) {
      return false;
    }
    has_prev = false;
    lggpu_dequant_c_i32_f32_acc(
        static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
        prev_nc_pad,
        a_scale_buf[prev_slot].data(),
        unit_scale.data(),
        dx_ptr,
        active_m,
        k,
        prev_n0,
        prev_nc_real,
        tile_written[static_cast<size_t>(prev_tidx)] ? 1 : 0);
    tile_written[static_cast<size_t>(prev_tidx)] = 1;
  }

  for (int64_t ti = 0; ti < n_tiles; ++ti) {
    if (!tile_written[static_cast<size_t>(ti)]) {
      const int64_t n0 = ti * n_tile_max;
      const int64_t nc_real = std::min(n_tile_max, k - n0);
      for (int64_t r = 0; r < active_m; ++r) {
        std::memset(
            dx_ptr + r * k + n0,
            0,
            static_cast<size_t>(nc_real) * sizeof(float));
      }
    }
  }
  if (active_m < m) {
    for (int64_t ar = 0; ar < active_m; ++ar) {
      std::memcpy(
          dx_f32 + active_rows[static_cast<size_t>(ar)] * k,
          dx_ptr + ar * k,
          static_cast<size_t>(k) * sizeof(float));
    }
  }
  return true;
}

// ---------------------------------------------------------------- fp32 GEMM
// (fgemm32) The fp32 tile family, used by _weight_int8pack_mm once the int8
// weights are dequantised into a row-major B.  Contract, from the provider's
// own notes (lggpu_kcd_f32.cc) and kernels/images.json:
//   * images fgemm32_k{512,1024,1792,2048}.lgb, one per KMAX
//   * A is row-major A[m][k] padded to KMAX (k-major is for the replicated
//     vendor kernel; journal 761 measured k-major as 1048576/1048576 wrong)
//   * B is row-major B[k][n] (its k stride is n), zero-filled past k
//   * C is m x n fp32
//   * argument 3 is the packed nm = n | (m << 16), argument 4 the ticket page
//     that must be zeroed before every dispatch

FGemm32Arena g_f32;

bool EnsureF(FGemm32Arena& g, BoCtx** bo, size_t* have, size_t want) {
  (void)g;
  if (*bo != nullptr && *have >= want)
    return true;
  if (*bo != nullptr)
    g_pool.free_ctx(*bo);
  *bo = g_pool.alloc(want);
  if (*bo == nullptr)
    return false;
  std::memset((*bo)->cpu, 0, want);
  *have = want;
  return true;
}

} // namespace at::native::lggpu
