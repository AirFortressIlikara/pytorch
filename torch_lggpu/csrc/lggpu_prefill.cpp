// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
// LG200 torch_lggpu backend: prefill.
// Split out of lggpu_backend.cpp on 2026-11-30; shared state and
// declarations are in lggpu_backend.h.
#include "lggpu_backend.h"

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

int PickGemm32Kb(int64_t kc) {
  if (Cfg().no_kdepth)
    return 112;
  const int64_t need_kb = (kc + 15) / 16;
  static constexpr int kTiers[] = {16, 32, 48, 64, 96, 112, 128};
  for (int t : kTiers) {
    if (t >= need_kb)
      return t;
  }
  return 128;
}

MmImage* Gemm32ImageFor(int* io_kb) {
  int kb = *io_kb;
  auto it = g_g32_kdepth_images.find(kb);
  if (it != g_g32_kdepth_images.end())
    return &it->second;
  char fname[64];
  if (kb == 112) {
    std::snprintf(fname, sizeof fname, "gemm32_1024.lgb");
  } else {
    std::snprintf(fname, sizeof fname, "gemm32_k%d.lgb", kb);
  }
  const std::string path = lggpu_kernel_path(fname);
  MmImage img;
  if (LoadMmFrom(path.c_str(), img)) {
    auto [ins, _] = g_g32_kdepth_images.emplace(kb, std::move(img));
    return &ins->second;
  }
  if (kb != 112) {
    *io_kb = 112;
    return Gemm32ImageFor(io_kb);
  }
  return nullptr;
}

Gemm32BPackCache g_gemm32_b_cache;

bool prefill_mma_enabled() {
  if (g_prefill_mma_mode >= 0)
    return g_prefill_mma_mode != 0;
  return Cfg().prefill_mma;
}

void set_prefill_mma_enabled(bool enabled) {
  g_prefill_mma_mode = enabled ? 1 : 0;
}

bool LaunchGemm32Prefill(
    int64_t m,
    int64_t n,
    int64_t k,
    const float* a_f32,
    const int8_t* w_nk,
    const float* w_scale,
    float* out_f32) {
  if (m <= 0 || n <= 0 || k <= 0)
    return false;

  const int64_t m_pad = ((m + 63) / 64) * 64;
  const int64_t row_blocks = m_pad / 64;
  if (row_blocks > 1024)
    return false;
  const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
  const int64_t n_tile_max = max_n_blocks * 64;

  static std::vector<int8_t> q_a;
  static std::vector<float> a_scale;
  static std::vector<int32_t> acc_i32;
  q_a.resize(static_cast<size_t>(m) * k);
  a_scale.resize(static_cast<size_t>(m));
  lggpu_uma_quant_rowwise_f32_i8(a_f32, q_a.data(), a_scale.data(), m, k);

  const bool no_kd = Cfg().no_kdepth;
  const int64_t k_chunk_max =
      (!no_kd && (k % 1792) != 0 && k >= 2048) ? 2048 : 1792;
  const size_t t_bytes = 64u << 10;
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;

  for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
    const int64_t nc_real = std::min(n_tile_max, n - n0);
    const int64_t nc_pad = ((nc_real + 63) / 64) * 64;
    const size_t c_bytes = static_cast<size_t>(m_pad) * nc_pad * 4;
    if (!Ensure(g_g32, &g_g32.c[0], &g_g32.c_bytes[0], c_bytes))
      return false;

    acc_i32.assign(static_cast<size_t>(m) * nc_real, 0);

    for (int64_t k0 = 0; k0 < k; k0 += k_chunk_max) {
      const int64_t kc = std::min(k_chunk_max, k - k0);
      int kb_stride = PickGemm32Kb(kc);
      MmImage* img_p = Gemm32ImageFor(&kb_stride);
      if (img_p == nullptr)
        return false;
      const MmImage& img = *img_p;
      if (kb_stride * 16 < kc) {
        // Fallback when k128 image unavailable: split via 1792
        return false;
      }
      Gemm32Geom geom{};
      if (!gemm32_geom(
              m_pad, static_cast<int64_t>(kb_stride) * 16, nc_pad, &geom))
        return false;
      const size_t a_bytes =
          static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;
      if (!Ensure(g_g32, &g_g32.a[0], &g_g32.a_bytes[0], a_bytes))
        return false;

      lggpu_uma_pack_a_i8(
          q_a.data(),
          m,
          m_pad,
          k,
          k0,
          kc,
          kb_stride,
          static_cast<int32_t*>(g_g32.a[0]->cpu));
      BoCtx* b_bo =
          g_gemm32_b_cache.get(w_nk, n0, nc_real, nc_pad, k, k0, kc, kb_stride);
      if (b_bo == nullptr)
        return false;
      std::memset(g_g32.tickets[0]->cpu, 0, t_bytes);

      const uint32_t* hdr = img.header.data();
      std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
      const uint64_t ptrs[8] = {
          g_g32.a[0]->va,
          b_bo->va,
          g_g32.c[0]->va,
          static_cast<uint64_t>(nc_pad),
          g_g32.tickets[0]->va,
          static_cast<uint64_t>(geom.gmagic),
          static_cast<uint64_t>(geom.gshift),
          static_cast<uint64_t>(geom.rows_real)};
      for (uint32_t i = 0; i < img.arg_count && i < 8; ++i) {
        const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                       off = hdr[14 + 4 * i + 2];
        if (off + size > kernarg.size())
          return false;
        if (kind == 1) {
          std::memcpy(kernarg.data() + off, &ptrs[i], 8);
        } else {
          const uint32_t v = static_cast<uint32_t>(ptrs[i]);
          std::memcpy(kernarg.data() + off, &v, size);
        }
      }
      const uint32_t rec = img.kernarg_bytes - 100;
      WriteGemm32Record(kernarg.data(), rec, geom.items, geom.groups, 32);

      LaunchSpec spec;
      spec.drm_fd = g_pool.drm_fd;
      spec.prog_va =
          img.code_va + static_cast<uint64_t>(img.code_start_word) * 4ull;
      spec.sgpr = img.sgpr;
      spec.vgpr = img.vgpr;
      spec.lds = 16384;
      if (!Cfg().sm_zero)
        spec.skip_sm_zero = 1;
      spec.kernarg = kernarg.data();
      spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
      spec.grid[0] = geom.grid;

      // ABI 6 images read A/B from their argument record; dwords 2/4/6/8 are
      // an opcode immediate and a whole instruction there, so patching them
      // corrupts the kernel (see the same guard in lggpu_mm.cpp).
      if (!Cfg().no_patch && img.version < 6) {
        uint32_t* code = static_cast<uint32_t*>(img.code_bo->cpu);
        code[2] = static_cast<uint32_t>(g_g32.a[0]->va);
        code[4] = static_cast<uint32_t>(g_g32.a[0]->va >> 32);
        code[6] = static_cast<uint32_t>(b_bo->va);
        code[8] = static_cast<uint32_t>(b_bo->va >> 32);
      }
      const int rc = lggpu_kcd_launch_run(&spec);
      if (rc != 0) {
        fprintf(
            stderr,
            "lggpu: gemm32 prefill rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
            rc,
            (long long)m,
            (long long)nc_pad,
            (long long)k0,
            (long long)kc,
            kb_stride);
        return false;
      }
      const int32_t* c_dev = static_cast<const int32_t*>(g_g32.c[0]->cpu);
      for (int64_t r = 0; r < m; ++r) {
        int32_t* ar = acc_i32.data() + r * nc_real;
        const int32_t* cr = c_dev + r * nc_pad;
        for (int64_t c = 0; c < nc_real; ++c)
          ar[c] += cr[c];
      }
    }
    lggpu_uma_dequant_c_i32_f32(
        acc_i32.data(), a_scale.data(), w_scale, out_f32, m, n, n0, nc_real);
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
    float* out_f32) {
  if (m <= 0 || n <= 0 || k <= 0 || group_size <= 0 || (group_size % 16) != 0)
    return false;

  // Outlier-aware mixed-precision guard (protects Qwen2.5 / Llama BOS-sink and
  // down_proj activation spikes where max / mean_abs > 32 would squash 99% of
  // channels under int8): normal layers (max/mean ~ 4..15) take zero
  // overhead; 1..m/4 outlier rows are repaired in exact W4A32 after MMA; if
  // >=50% of rows are extreme outliers, fall back to exact W4A32.
  std::vector<int64_t> outlier_rows;
  if (!Cfg().mma_no_outlier_guard) {
    const float inv_k = 1.0f / static_cast<float>(k);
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
        outlier_rows.push_back(r);
      }
    }
    if (static_cast<int64_t>(outlier_rows.size()) * 2 >= m) {
      return false;
    }
  }

  const int64_t m_pad = ((m + 63) / 64) * 64;
  const int64_t row_blocks = m_pad / 64;
  if (row_blocks > 1024)
    return false;
  const int64_t max_n_blocks = std::max<int64_t>(1, 1024 / row_blocks);
  const int64_t n_tile_max = std::min<int64_t>(max_n_blocks * 64, 16384);

  const bool no_kd = Cfg().no_kdepth;
  const int64_t k_chunk_max =
      (!no_kd && (k % 1792) != 0 && k >= 2048) ? 2048 : 1792;
  const size_t t_bytes = 64u << 10;
  const bool dbl = async_ring_enabled();
  if (!Ensure(g_g32, &g_g32.tickets[0], &g_g32.t_bytes[0], t_bytes))
    return false;
  if (dbl && !Ensure(g_g32, &g_g32.tickets[1], &g_g32.t_bytes[1], t_bytes))
    return false;

  static std::vector<int8_t> q_a;
  static std::vector<float> a_scale_buf[2];
  static std::vector<float> w_scale_buf[2];
  a_scale_buf[0].resize(static_cast<size_t>(m));
  a_scale_buf[1].resize(static_cast<size_t>(m));

  int64_t last_k0[2] = {-1, -1};
  int chunk_idx = 0;
  bool has_prev = false;
  int prev_slot = 0;
  SlotRelease release_slot(dbl, has_prev, prev_slot);
  int64_t prev_k0 = 0, prev_n0 = 0, prev_nc_real = 0, prev_nc_pad = 0;

  auto wait_drain_prev = [&]() -> bool {
    if (!has_prev)
      return true;
    const int wrc =
        lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot));
    if (wrc != 0)
      return false;
    return true;
  };

  for (int64_t k0 = 0; k0 < k; k0 += k_chunk_max) {
    const int64_t kc = std::min(k_chunk_max, k - k0);
    int kb_stride = PickGemm32Kb(kc);
    MmImage* img_p = Gemm32ImageFor(&kb_stride);
    if (img_p == nullptr || kb_stride * 16 < kc) {
      return false;
    }
    const MmImage& img = *img_p;
    const uint32_t* hdr = img.header.data();
    std::vector<uint8_t> kernarg(img.kernarg_bytes + 16, 0);
    const size_t a_bytes =
        static_cast<size_t>(m_pad / 32) * kb_stride * 128 * 4;

    for (int64_t n0 = 0; n0 < n; n0 += n_tile_max) {
      const int cur = dbl ? (chunk_idx & 1) : 0;
      const int64_t nc_real = std::min(n_tile_max, n - n0);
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
        q_a.resize(static_cast<size_t>(m) * kc);
        lggpu_uma_quant_rowwise_slice_f32_i8(
            a_f32, q_a.data(), a_scale_buf[cur].data(), m, k, k0, kc);
        lggpu_uma_pack_a_i8(
            q_a.data(),
            m,
            m_pad,
            kc,
            0,
            kc,
            kb_stride,
            static_cast<int32_t*>(g_g32.a[cur]->cpu));
        last_k0[cur] = k0;
      }
      w_scale_buf[cur].resize(static_cast<size_t>(nc_real));
      lggpu_uma_pack_b_nk_i4_to_i8(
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
      for (uint32_t i = 0; i < img.arg_count && i < 8; ++i) {
        const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                       off = hdr[14 + 4 * i + 2];
        if (off + size > kernarg.size()) {
          return false;
        }
        if (kind == 1) {
          std::memcpy(kernarg.data() + off, &ptrs[i], 8);
        } else {
          const uint32_t v = static_cast<uint32_t>(ptrs[i]);
          std::memcpy(kernarg.data() + off, &v, size);
        }
      }
      const uint32_t rec = img.kernarg_bytes - 100;
      WriteGemm32Record(kernarg.data(), rec, geom.items, geom.groups, 32);

      BoCtx* code_bo =
          MmImageSlotBo(img, dbl ? static_cast<unsigned>(cur) : 0u);
      if (code_bo == nullptr) {
        return false;
      }

      LaunchSpec spec;
      spec.drm_fd = g_pool.drm_fd;
      spec.prog_va =
          code_bo->va + static_cast<uint64_t>(img.code_start_word) * 4ull;
      spec.sgpr = img.sgpr;
      spec.vgpr = img.vgpr;
      spec.lds = 16384;
      if (!Cfg().sm_zero)
        spec.skip_sm_zero = 1;
      spec.kernarg = kernarg.data();
      spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
      spec.grid[0] = geom.grid;

      // ABI 6 images read A/B from their argument record; dwords 2/4/6/8 are
      // an opcode immediate and a whole instruction there, so patching them
      // corrupts the kernel (see the same guard in lggpu_mm.cpp).
      if (!Cfg().no_patch && img.version < 6) {
        uint32_t* code = static_cast<uint32_t*>(code_bo->cpu);
        code[2] = static_cast<uint32_t>(g_g32.a[cur]->va);
        code[4] = static_cast<uint32_t>(g_g32.a[cur]->va >> 32);
        code[6] = static_cast<uint32_t>(g_g32.b[cur]->va);
        code[8] = static_cast<uint32_t>(g_g32.b[cur]->va >> 32);
      }

      int rc = 0;
      if (dbl) {
        lggpu_kcd_launch_set_slot(static_cast<unsigned>(cur));
        rc = lggpu_kcd_launch_submit(&spec);
      } else {
        rc = lggpu_kcd_launch_run(&spec);
      }
      if (rc != 0) {
        fprintf(
            stderr,
            "lggpu: gemm32 q4 prefill rc=%d (m=%lld n=%lld k0=%lld kc=%lld kb=%d)\n",
            rc,
            (long long)m,
            (long long)nc_pad,
            (long long)k0,
            (long long)kc,
            kb_stride);
        return false;
      }

      if (dbl) {
        if (has_prev) {
          if (!wait_drain_prev()) {
            lggpu_kcd_launch_wait_slot(static_cast<unsigned>(cur));
            return false;
          }
          lggpu_uma_dequant_c_i32_f32_acc(
              static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
              prev_nc_pad,
              a_scale_buf[prev_slot].data(),
              w_scale_buf[prev_slot].data(),
              out_f32,
              m,
              n,
              prev_n0,
              prev_nc_real,
              prev_k0 > 0 ? 1 : 0);
        }
        has_prev = true;
        prev_slot = cur;
        prev_k0 = k0;
        prev_n0 = n0;
        prev_nc_real = nc_real;
        prev_nc_pad = nc_pad;
        ++chunk_idx;
      } else {
        lggpu_uma_dequant_c_i32_f32_acc(
            static_cast<const int32_t*>(g_g32.c[0]->cpu),
            nc_pad,
            a_scale_buf[0].data(),
            w_scale_buf[0].data(),
            out_f32,
            m,
            n,
            n0,
            nc_real,
            k0 > 0 ? 1 : 0);
      }
    }
  }
  if (dbl && has_prev) {
    if (!wait_drain_prev()) {
      return false;
    }
    lggpu_uma_dequant_c_i32_f32_acc(
        static_cast<const int32_t*>(g_g32.c[prev_slot]->cpu),
        prev_nc_pad,
        a_scale_buf[prev_slot].data(),
        w_scale_buf[prev_slot].data(),
        out_f32,
        m,
        n,
        prev_n0,
        prev_nc_real,
        prev_k0 > 0 ? 1 : 0);
  }

  // Exact W4A32 repair for any extreme activation-outlier rows (e.g. BOS
  // attention-sink).
  for (int64_t r : outlier_rows) {
    lggpu_uma_w4a32_mm_f32(
        a_f32 + r * k,
        w_packed,
        w_scales,
        out_f32 + r * n,
        1,
        n,
        k,
        group_size);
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
    lggpu_uma_w4a32_dx_f32(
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

  static std::vector<int8_t> q_a;
  static std::vector<float> a_scale_buf[2];
  static std::vector<float> w_scale_buf[2];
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
    const uint32_t* hdr = img.header.data();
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
        lggpu_uma_quant_rowwise_slice_f32_i8(
            dy_ptr, q_a.data(), a_scale_buf[cur].data(), active_m, n, k0, kc);
        lggpu_uma_pack_a_i8(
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
      lggpu_uma_pack_b_kn_i4_to_i8(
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
      for (uint32_t i = 0; i < img.arg_count && i < 8; ++i) {
        const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                       off = hdr[14 + 4 * i + 2];
        if (off + size > kernarg.size()) {
          return false;
        }
        if (kind == 1) {
          std::memcpy(kernarg.data() + off, &ptrs[i], 8);
        } else {
          const uint32_t v = static_cast<uint32_t>(ptrs[i]);
          std::memcpy(kernarg.data() + off, &v, size);
        }
      }
      const uint32_t rec = img.kernarg_bytes - 100;
      WriteGemm32Record(kernarg.data(), rec, geom.items, geom.groups, 32);

      BoCtx* code_bo =
          MmImageSlotBo(img, dbl ? static_cast<unsigned>(cur) : 0u);
      if (code_bo == nullptr) {
        return false;
      }

      LaunchSpec spec;
      spec.drm_fd = g_pool.drm_fd;
      spec.prog_va =
          code_bo->va + static_cast<uint64_t>(img.code_start_word) * 4ull;
      spec.sgpr = img.sgpr;
      spec.vgpr = img.vgpr;
      spec.lds = 16384;
      if (!Cfg().sm_zero)
        spec.skip_sm_zero = 1;
      spec.kernarg = kernarg.data();
      spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
      spec.grid[0] = geom.grid;

      // ABI 6 images read A/B from their argument record; dwords 2/4/6/8 are
      // an opcode immediate and a whole instruction there, so patching them
      // corrupts the kernel (see the same guard in lggpu_mm.cpp).
      if (!Cfg().no_patch && img.version < 6) {
        uint32_t* code = static_cast<uint32_t*>(code_bo->cpu);
        code[2] = static_cast<uint32_t>(g_g32.a[cur]->va);
        code[4] = static_cast<uint32_t>(g_g32.a[cur]->va >> 32);
        code[6] = static_cast<uint32_t>(g_g32.b[cur]->va);
        code[8] = static_cast<uint32_t>(g_g32.b[cur]->va >> 32);
      }

      int rc = 0;
      if (dbl) {
        lggpu_kcd_launch_set_slot(static_cast<unsigned>(cur));
        rc = lggpu_kcd_launch_submit(&spec);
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
          if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot)) !=
              0) {
            lggpu_kcd_launch_wait_slot(static_cast<unsigned>(cur));
            return false;
          }
          lggpu_uma_dequant_c_i32_f32_acc(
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
        lggpu_uma_dequant_c_i32_f32_acc(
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
    if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot)) != 0) {
      return false;
    }
    lggpu_uma_dequant_c_i32_f32_acc(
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
    lggpu_uma_w8a32_dx_f32(dy_ptr, w_i8, w_scale, dx_ptr, active_m, n, k);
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

  static std::vector<int8_t> q_a;
  static std::vector<float> a_scale_buf[2];
  static std::vector<float> unit_scale;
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
    const uint32_t* hdr = img.header.data();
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
        lggpu_uma_quant_rowwise_scaled_slice_f32_i8(
            dy_ptr,
            w_scale,
            q_a.data(),
            a_scale_buf[cur].data(),
            active_m,
            n,
            k0,
            kc);
        lggpu_uma_pack_a_i8(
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
      lggpu_uma_pack_b_kn_i8(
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
      for (uint32_t i = 0; i < img.arg_count && i < 8; ++i) {
        const uint32_t kind = hdr[14 + 4 * i + 0], size = hdr[14 + 4 * i + 1],
                       off = hdr[14 + 4 * i + 2];
        if (off + size > kernarg.size()) {
          return false;
        }
        if (kind == 1) {
          std::memcpy(kernarg.data() + off, &ptrs[i], 8);
        } else {
          const uint32_t v = static_cast<uint32_t>(ptrs[i]);
          std::memcpy(kernarg.data() + off, &v, size);
        }
      }
      const uint32_t rec = img.kernarg_bytes - 100;
      WriteGemm32Record(kernarg.data(), rec, geom.items, geom.groups, 32);

      BoCtx* code_bo =
          MmImageSlotBo(img, dbl ? static_cast<unsigned>(cur) : 0u);
      if (code_bo == nullptr) {
        return false;
      }

      LaunchSpec spec;
      spec.drm_fd = g_pool.drm_fd;
      spec.prog_va =
          code_bo->va + static_cast<uint64_t>(img.code_start_word) * 4ull;
      spec.sgpr = img.sgpr;
      spec.vgpr = img.vgpr;
      spec.lds = 16384;
      if (!Cfg().sm_zero)
        spec.skip_sm_zero = 1;
      spec.kernarg = kernarg.data();
      spec.kernarg_size = static_cast<uint32_t>(kernarg.size());
      spec.grid[0] = geom.grid;

      // ABI 6 images read A/B from their argument record; dwords 2/4/6/8 are
      // an opcode immediate and a whole instruction there, so patching them
      // corrupts the kernel (see the same guard in lggpu_mm.cpp).
      if (!Cfg().no_patch && img.version < 6) {
        uint32_t* code = static_cast<uint32_t*>(code_bo->cpu);
        code[2] = static_cast<uint32_t>(g_g32.a[cur]->va);
        code[4] = static_cast<uint32_t>(g_g32.a[cur]->va >> 32);
        code[6] = static_cast<uint32_t>(g_g32.b[cur]->va);
        code[8] = static_cast<uint32_t>(g_g32.b[cur]->va >> 32);
      }

      int rc = 0;
      if (dbl) {
        lggpu_kcd_launch_set_slot(static_cast<unsigned>(cur));
        rc = lggpu_kcd_launch_submit(&spec);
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
          if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot)) !=
              0) {
            lggpu_kcd_launch_wait_slot(static_cast<unsigned>(cur));
            return false;
          }
          lggpu_uma_dequant_c_i32_f32_acc(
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
        lggpu_uma_dequant_c_i32_f32_acc(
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
    if (lggpu_kcd_launch_wait_slot(static_cast<unsigned>(prev_slot)) != 0) {
      return false;
    }
    lggpu_uma_dequant_c_i32_f32_acc(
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
  *have = want;
  return true;
}

} // namespace at::native::lggpu
