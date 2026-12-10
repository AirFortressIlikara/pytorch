#define TORCH_ASSERT_ONLY_METHOD_OPERATORS
#include <ATen/native/CPUBlas.h>
#include <ATen/native/mkl/LinearAlgebra.h>
#include <ATen/native/mkldnn/Matmul.h>

#include <c10/util/SmallBuffer.h>
#include <c10/util/irange.h>

#include <climits>
#if !defined(__s390x__) && !defined(__powerpc__) && !defined(__loongarch__)
#include <cpuinfo.h>
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
#include <ATen/Parallel.h>
#include <ATen/native/DispatchStub.h>
#include <dlfcn.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <type_traits>
#endif

#if AT_BUILD_WITH_BLAS()
#if C10_IOS
#include <Accelerate/Accelerate.h>
#elif !defined(_ARMPL_H)
extern "C" void dgemm_(char *transa, char *transb, int *m, int *n, int *k, double *alpha, const double *a, int *lda, const double *b, int *ldb, double *beta, double *c, int *ldc);
extern "C" void sgemm_(char *transa, char *transb, int *m, int *n, int *k, float *alpha, const float *a, int *lda, const float *b, int *ldb, float *beta, float *c, int *ldc);
extern "C" void cgemm_(char *transa, char *transb, int *m, int *n, int *k, void *alpha, const void *a, int *lda, const void *b, int *ldb, void *beta, void *c, int *ldc);
extern "C" void zgemm_(char *transa, char *transb, int *m, int *n, int *k, void *alpha, const void *a, int *lda, const void *b, int *ldb, void *beta, void *c, int *ldc);
#ifdef BLAS_HAS_SBGEMM
extern "C" void sbgemm_(char *transa, char *transb, int *m, int *n, int *k,
                float *alpha,
                const at::BFloat16 *a, int *lda,
                const at::BFloat16 *b, int *ldb,
                float *beta,
                float *c, int *ldc);
#endif  // BLAS_HAS_SBGEMM
#ifdef BLAS_HAS_SHGEMM
extern "C" void shgemm_(char *transa, char *transb, int *m, int *n, int *k,
                float *alpha,
                const at::Half *a, int *lda,
                const at::Half *b, int *ldb,
                float *beta,
                float *c, int *ldc);
#endif  // BLAS_HAS_SHGEMM
extern "C" void cswap_(int *n, const void *x, int *incx, void *y, int *incy);
extern "C" void dcopy_(int *n, const double *x, int *incx, double *y, int *incy);
extern "C" void scopy_(int *n, const float *x, int *incx, float *y, int *incy);
extern "C" void zcopy_(int *n, const void *x, int *incx, void *y, int *incy);
extern "C" void ccopy_(int *n, const void *x, int *incx, void *y, int *incy);
extern "C" void daxpy_(int *n, double *a, const double *x, int *incx, double *y, int *incy);
extern "C" void saxpy_(int *n, float *a, const float *x, int *incx, float *y, int *incy);
extern "C" void caxpy_(int *n, void *a, const void *x, int *incx, void *y, int *incy);
extern "C" void zaxpy_(int *n, void *a, const void *x, int *incx, void *y, int *incy);
#endif  // C10_IOS
#endif  // AT_BUILD_WITH_BLAS

#ifdef USE_FBGEMM
#include <fbgemm/FbgemmI64.h>
#endif  // USE_FBGEMM

#if AT_MKLDNN_ENABLED()
#include <ideep.hpp>
// Add uKernel API versioning to be compatible with different oneDNN versions
// oneDNN 3.6.x updates the ukernel APIs of brgemm and brgemm_pack_B
// brgemm_pack_B is changed to transform and the setting of brgemm beta is changed to set_add_C
#if (IDEEP_VERSION_MAJOR == 3 && IDEEP_VERSION_MINOR == 5)
#define ONEDNN_UKERNEL_1
#elif ((IDEEP_VERSION_MAJOR == 3 && IDEEP_VERSION_MINOR >= 6) || (IDEEP_VERSION_MAJOR > 3))
#define ONEDNN_UKERNEL_2
#endif
#if ((defined(ONEDNN_UKERNEL_1) || defined(ONEDNN_UKERNEL_2)) && (defined(__x86_64__) || (defined(_M_X64) && !defined(_M_ARM64EC))))
#define ONEDNN_UKERNEL_ENABLED
#endif

#if IDEEP_PREREQ(3, 9, 0, 0)
#define ONEDNN_FP8_UKERNEL_AVAILABLE
#endif

#endif  // AT_MKLDNN_ENABLED()

#if defined(ONEDNN_UKERNEL_ENABLED)
#include <oneapi/dnnl/dnnl_ukernel.hpp>
#include <oneapi/dnnl/dnnl.hpp>
#endif // oneDNN BRGEMM

namespace at::native::cpublas {
namespace internal {

void normalize_last_dims(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    int64_t *lda, int64_t *ldb, int64_t *ldc) {
  if (n == 1) {
    *ldc = m;
  }

  if(transa != TransposeType::NoTranspose) {
    if (m == 1) {
      *lda = k;
    }
  } else if(k == 1) {
    *lda = m;
  }

  if(transb != TransposeType::NoTranspose) {
    if (k == 1) {
      *ldb = n;
    }
  } else if (n == 1) {
    *ldb = k;
  }
}
}  // namespace internal

namespace {
C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wunneeded-internal-declaration")
bool use_blas_gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    int64_t lda, int64_t ldb, int64_t ldc) {
  const bool transa_ = transa != TransposeType::NoTranspose;
  const bool transb_ = transb != TransposeType::NoTranspose;
  return (
      (m <= INT_MAX) && (n <= INT_MAX) && (k <= INT_MAX) &&
      (lda <= INT_MAX) && (ldb <= INT_MAX) && (ldc <= INT_MAX) &&
      (lda >= std::max(int64_t{1}, (transa_ ? k : m))) &&
      (ldb >= std::max(int64_t{1}, (transb_ ? n : k))) &&
      (ldc >= std::max(int64_t{1}, m)));
}
C10_DIAGNOSTIC_POP()

#ifdef USE_FBGEMM
fbgemm::matrix_op_t to_fbgemm(TransposeType trans) {
  switch (trans) {
    case TransposeType::Transpose: return fbgemm::matrix_op_t::Transpose;
    case TransposeType::NoTranspose: return fbgemm::matrix_op_t::NoTranspose;
    case TransposeType::ConjTranspose: TORCH_INTERNAL_ASSERT(false, "ConjTranspose type is not supported in fbgemm");
  }
  TORCH_INTERNAL_ASSERT(false, "Invalid transpose type");
}
#endif  // USE_FBGEMM

#if (AT_BUILD_WITH_BLAS() && C10_IOS)
CBLAS_TRANSPOSE to_apple_accelerate_transpose(TransposeType trans) {
  switch (trans) {
    case TransposeType::Transpose: return CblasTrans;
    case TransposeType::NoTranspose: return CblasNoTrans;
    case TransposeType::ConjTranspose: return CblasConjTrans;
  }
  TORCH_INTERNAL_ASSERT(false, "Invalid transpose type");
}
#endif

#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
struct LoongArchOpenBLASApi {
  using sgemm_fn = void (*)(
      int,
      int,
      int,
      int,
      int,
      int,
      float,
      const float*,
      int,
      const float*,
      int,
      float,
      float*,
      int);
  using dgemm_fn = void (*)(
      int,
      int,
      int,
      int,
      int,
      int,
      double,
      const double*,
      int,
      const double*,
      int,
      double,
      double*,
      int);
  using cgemm_fn = void (*)(
      int,
      int,
      int,
      int,
      int,
      int,
      const void*,
      const void*,
      int,
      const void*,
      int,
      const void*,
      void*,
      int);
  using zgemm_fn = void (*)(
      int,
      int,
      int,
      int,
      int,
      int,
      const void*,
      const void*,
      int,
      const void*,
      int,
      const void*,
      void*,
      int);
  using sgemv_fn = void (*)(
      int,
      int,
      int,
      int,
      float,
      const float*,
      int,
      const float*,
      int,
      float,
      float*,
      int);
  using dgemv_fn = void (*)(
      int,
      int,
      int,
      int,
      double,
      const double*,
      int,
      const double*,
      int,
      double,
      double*,
      int);
  using set_threads_fn = void (*)(int);
  using get_threads_fn = int (*)();
  using get_config_fn = const char* (*)();

  sgemm_fn sgemm = nullptr;
  dgemm_fn dgemm = nullptr;
  cgemm_fn cgemm = nullptr;
  zgemm_fn zgemm = nullptr;
  sgemv_fn sgemv = nullptr;
  dgemv_fn dgemv = nullptr;
  set_threads_fn set_threads = nullptr;
  get_threads_fn get_threads = nullptr;
  bool available = false;
};

const LoongArchOpenBLASApi& get_loongarch_openblas() {
  static LoongArchOpenBLASApi api;
  static std::once_flag once;
  std::call_once(once, []() {
    const char* disabled = std::getenv("TORCH_LOONGARCH_DISABLE_OPENBLAS");
    if (disabled != nullptr && std::strcmp(disabled, "1") == 0) {
      return;
    }
    // Keep OpenBLAS's pthread spin brief so immediately following OpenMP
    // regions (e.g. FlashAttention/conv2d) do not contend with idle workers.
    setenv("OPENBLAS_THREAD_TIMEOUT", "12", 0);
    void* handle = dlopen("libopenblas.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) {
      handle = dlopen("libopenblas.so", RTLD_LAZY | RTLD_LOCAL);
    }
    if (handle == nullptr) {
      return;
    }
    auto get_config = reinterpret_cast<LoongArchOpenBLASApi::get_config_fn>(
        dlsym(handle, "openblas_get_config"));
    if (get_config != nullptr) {
      const char* cfg = get_config();
      if (cfg != nullptr && std::strstr(cfg, "USE_64BITINT") != nullptr) {
        return;
      }
    }
    api.sgemm = reinterpret_cast<LoongArchOpenBLASApi::sgemm_fn>(
        dlsym(handle, "cblas_sgemm"));
    api.dgemm = reinterpret_cast<LoongArchOpenBLASApi::dgemm_fn>(
        dlsym(handle, "cblas_dgemm"));
    api.cgemm = reinterpret_cast<LoongArchOpenBLASApi::cgemm_fn>(
        dlsym(handle, "cblas_cgemm"));
    api.zgemm = reinterpret_cast<LoongArchOpenBLASApi::zgemm_fn>(
        dlsym(handle, "cblas_zgemm"));
    api.sgemv = reinterpret_cast<LoongArchOpenBLASApi::sgemv_fn>(
        dlsym(handle, "cblas_sgemv"));
    api.dgemv = reinterpret_cast<LoongArchOpenBLASApi::dgemv_fn>(
        dlsym(handle, "cblas_dgemv"));
    api.set_threads = reinterpret_cast<LoongArchOpenBLASApi::set_threads_fn>(
        dlsym(handle, "openblas_set_num_threads"));
    api.get_threads = reinterpret_cast<LoongArchOpenBLASApi::get_threads_fn>(
        dlsym(handle, "openblas_get_num_threads"));
    api.available =
        (api.sgemm != nullptr && api.dgemm != nullptr && api.cgemm != nullptr &&
         api.zgemm != nullptr);
  });
  return api;
}

int to_cblas_trans(TransposeType trans) {
  switch (trans) {
    case TransposeType::NoTranspose:
      return 111; // CblasNoTrans
    case TransposeType::Transpose:
      return 112; // CblasTrans
    case TransposeType::ConjTranspose:
      return 113; // CblasConjTrans
  }
  TORCH_INTERNAL_ASSERT(false, "Invalid transpose type");
}

bool should_use_loongarch_openblas(int64_t m, int64_t n, int64_t k) {
  if (at::native::get_cpu_capability() == CPUCapability::DEFAULT) {
    return false;
  }
  if (at::in_parallel_region() || m <= 0 || n <= 0 || k <= 0) {
    return false;
  }
  if (m * n * k < 4096) {
    return false;
  }
  if (!get_loongarch_openblas().available) {
    return false;
  }
  const auto& api = get_loongarch_openblas();
  if (api.set_threads != nullptr && api.get_threads != nullptr) {
    const int want = std::max(1, at::get_num_threads());
    if (api.get_threads() != want) {
      static std::mutex thread_mu;
      std::lock_guard<std::mutex> lock(thread_mu);
      if (api.get_threads() != want) {
        api.set_threads(want);
      }
    }
  }
  return true;
}

template <typename scalar_t, typename GemmFn, typename GemvFn>
void run_loongarch_real_blas(
    GemmFn gemm_fn,
    GemvFn gemv_fn,
    TransposeType transa,
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    scalar_t alpha,
    const scalar_t* a,
    int64_t lda,
    const scalar_t* b,
    int64_t ldb,
    scalar_t beta,
    scalar_t* c,
    int64_t ldc) {
  constexpr int kColMajor = 102;
  if (n == 1 && m > 1 && gemv_fn != nullptr && m * k >= 65536) {
    const int trans_a = to_cblas_trans(transa);
    const int rows_a =
        static_cast<int>((transa == TransposeType::NoTranspose) ? m : k);
    const int cols_a =
        static_cast<int>((transa == TransposeType::NoTranspose) ? k : m);
    const int incx =
        static_cast<int>((transb == TransposeType::NoTranspose) ? 1 : ldb);
    gemv_fn(
        kColMajor,
        trans_a,
        rows_a,
        cols_a,
        alpha,
        a,
        static_cast<int>(lda),
        b,
        incx,
        beta,
        c,
        1);
    return;
  }
  if (m == 1 && n > 1 && gemv_fn != nullptr && n * k >= 65536) {
    const int trans_b = (transb == TransposeType::NoTranspose) ? 112 : 111;
    const int rows_b =
        static_cast<int>((transb == TransposeType::NoTranspose) ? k : n);
    const int cols_b =
        static_cast<int>((transb == TransposeType::NoTranspose) ? n : k);
    const int incx =
        static_cast<int>((transa == TransposeType::NoTranspose) ? lda : 1);
    gemv_fn(
        kColMajor,
        trans_b,
        rows_b,
        cols_b,
        alpha,
        b,
        static_cast<int>(ldb),
        a,
        incx,
        beta,
        c,
        static_cast<int>(ldc));
    return;
  }
  gemm_fn(
      kColMajor,
      to_cblas_trans(transa),
      to_cblas_trans(transb),
      static_cast<int>(m),
      static_cast<int>(n),
      static_cast<int>(k),
      alpha,
      a,
      static_cast<int>(lda),
      b,
      static_cast<int>(ldb),
      beta,
      c,
      static_cast<int>(ldc));
}

template <typename src_t, typename dst_t>
void run_loongarch_reduced_blas_batch(
    TransposeType transa,
    TransposeType transb,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const src_t* a,
    int64_t lda,
    int64_t batch_stride_a,
    const src_t* b,
    int64_t ldb,
    int64_t batch_stride_b,
    float beta,
    dst_t* c,
    int64_t ldc,
    int64_t batch_stride_c) {
  const auto& api = get_loongarch_openblas();
  const int64_t rows_a = (transa == TransposeType::NoTranspose) ? m : k;
  const int64_t cols_a = (transa == TransposeType::NoTranspose) ? k : m;
  const int64_t rows_b = (transb == TransposeType::NoTranspose) ? k : n;
  const int64_t cols_b = (transb == TransposeType::NoTranspose) ? n : k;
  const auto src_dtype = c10::CppTypeToScalarType<src_t>::value;

  auto convert_batched = [&](const auto* src,
                             int64_t rows,
                             int64_t cols,
                             int64_t ld,
                             int64_t b_stride,
                             bool to_float,
                             auto* dst,
                             bool dst_is_packed) {
    const int64_t mat_elems = rows * cols;
    const int64_t n_mats = (b_stride == 0) ? 1 : batch_size;
    const int64_t total = n_mats * mat_elems;
    at::parallel_for(0, total, 4096, [&](int64_t start, int64_t end) {
      int64_t idx = start;
      int64_t rem = end - start;
      while (rem > 0) {
        const int64_t b_idx = idx / mat_elems;
        const int64_t in_mat = idx % mat_elems;
        const int64_t col = in_mat / rows;
        const int64_t row = in_mat % rows;
        const int64_t take = std::min(rem, rows - row);
        const int64_t src_off = to_float
            ? (b_idx * b_stride + col * ld + row)
            : (b_idx * mat_elems + col * rows + row);
        const int64_t dst_off = dst_is_packed
            ? (b_idx * mat_elems + col * rows + row)
            : (b_idx * b_stride + col * ld + row);
        reduced_cvt_stub(
            kCPU, src_dtype, to_float, take, src + src_off, dst + dst_off);
        idx += take;
        rem -= take;
      }
    });
  };

  const int64_t a_mats = (batch_stride_a == 0) ? 1 : batch_size;
  const int64_t b_mats = (batch_stride_b == 0) ? 1 : batch_size;
  const int64_t mat_a_elems = rows_a * cols_a;
  const int64_t mat_b_elems = rows_b * cols_b;
  auto a_f = std::make_unique<float[]>(
      static_cast<size_t>(a_mats) * static_cast<size_t>(mat_a_elems));
  auto b_f = std::make_unique<float[]>(
      static_cast<size_t>(b_mats) * static_cast<size_t>(mat_b_elems));
  convert_batched(
      a, rows_a, cols_a, lda, batch_stride_a, true, a_f.get(), true);
  convert_batched(
      b, rows_b, cols_b, ldb, batch_stride_b, true, b_f.get(), true);

  constexpr int kColMajor = 102;
  const int c_transa = to_cblas_trans(transa);
  const int c_transb = to_cblas_trans(transb);
  if constexpr (std::is_same_v<dst_t, float>) {
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      const float* ab =
          a_f.get() + ((batch_stride_a == 0) ? 0 : batch * mat_a_elems);
      const float* bb =
          b_f.get() + ((batch_stride_b == 0) ? 0 : batch * mat_b_elems);
      api.sgemm(
          kColMajor,
          c_transa,
          c_transb,
          static_cast<int>(m),
          static_cast<int>(n),
          static_cast<int>(k),
          alpha,
          ab,
          static_cast<int>(rows_a),
          bb,
          static_cast<int>(rows_b),
          beta,
          c + batch * batch_stride_c,
          static_cast<int>(ldc));
    }
    return;
  } else {
    const int64_t mat_c_elems = m * n;
    auto c_f = std::make_unique<float[]>(
        static_cast<size_t>(batch_size) * static_cast<size_t>(mat_c_elems));
    if (beta != 0.0f) {
      convert_batched(c, m, n, ldc, batch_stride_c, true, c_f.get(), true);
    }
    for (int64_t batch = 0; batch < batch_size; ++batch) {
      const float* ab =
          a_f.get() + ((batch_stride_a == 0) ? 0 : batch * mat_a_elems);
      const float* bb =
          b_f.get() + ((batch_stride_b == 0) ? 0 : batch * mat_b_elems);
      api.sgemm(
          kColMajor,
          c_transa,
          c_transb,
          static_cast<int>(m),
          static_cast<int>(n),
          static_cast<int>(k),
          alpha,
          ab,
          static_cast<int>(rows_a),
          bb,
          static_cast<int>(rows_b),
          beta,
          c_f.get() + batch * mat_c_elems,
          static_cast<int>(m));
    }
    convert_batched(c_f.get(), m, n, ldc, batch_stride_c, false, c, false);
  }
}

template <typename src_t, typename dst_t>
void run_loongarch_reduced_blas(
    TransposeType transa,
    TransposeType transb,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const src_t* a,
    int64_t lda,
    const src_t* b,
    int64_t ldb,
    float beta,
    dst_t* c,
    int64_t ldc) {
  run_loongarch_reduced_blas_batch(
      transa, transb, 1, m, n, k, alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0);
}
#endif

}  // namespace (anonymous)

DEFINE_DISPATCH(gemm_stub);
DEFINE_DISPATCH(gemm_no_downcast_stub);
DEFINE_DISPATCH(reduced_cvt_stub);

bool loongarch_conv_prefer_openblas(int64_t m, int64_t n, int64_t k) {
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  return m > 1 && n > 1 && m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k);
#else
  (void)m;
  (void)n;
  (void)k;
  return false;
#endif
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const double alpha,
    const double *a, int64_t lda,
    const double *b, int64_t ldb,
    const double beta,
    double *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_BUILD_WITH_BLAS()
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    double alpha_ = alpha, beta_ = beta;
    #if C10_IOS
    CBLAS_TRANSPOSE transa_ = to_apple_accelerate_transpose(transa);
    CBLAS_TRANSPOSE transb_ = to_apple_accelerate_transpose(transb);
    cblas_dgemm(CblasColMajor,
      transa_, transb_,
      m_, n_, k_,
      alpha_,
      a, lda_,
      b, ldb_,
      beta_,
      c, ldc_);
    #else
    char transa_ = to_blas(transa), transb_ = to_blas(transb);
    dgemm_(
        &transa_, &transb_,
        &m_, &n_, &k_,
        &alpha_,
        a, &lda_,
        b, &ldb_,
        &beta_,
        c, &ldc_);
    #endif
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    const auto& api = get_loongarch_openblas();
    run_loongarch_real_blas(
        api.dgemm,
        api.dgemv,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc);
    return;
  }
#endif
  gemm_stub(
      at::kCPU, at::kDouble,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

#ifndef armpl_doublecomplex_t
#define COMPLEX_DBL(a) a
#define COMPLEX_DBL_CONST(a) a
#define COMPLEX_FLOAT(a) a
#define COMPLEX_FLOAT_CONST(a) a
#else
#define COMPLEX_DBL(a) ((armpl_doublecomplex_t*)a)
#define COMPLEX_DBL_CONST(a) ((const armpl_doublecomplex_t*)a)
#define COMPLEX_FLOAT(a) ((armpl_singlecomplex_t*)a)
#define COMPLEX_FLOAT_CONST(a) ((const armpl_singlecomplex_t*)a)
#endif

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const float alpha,
    const float *a, int64_t lda,
    const float *b, int64_t ldb,
    const float beta,
    float *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_MKLDNN_ENABLED()
   if (mkldnn_reduced_f32_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
     return;
   }
#endif
#if AT_BUILD_WITH_BLAS()
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    float alpha_ = alpha, beta_ = beta;
    #if C10_IOS
    CBLAS_TRANSPOSE transa_ = to_apple_accelerate_transpose(transa);
    CBLAS_TRANSPOSE transb_ = to_apple_accelerate_transpose(transb);
    cblas_sgemm(CblasColMajor,
      transa_, transb_,
      m_, n_, k_,
      alpha_,
      a, lda_,
      b, ldb_,
      beta_,
      c, ldc_);
    #else
    char transa_ = to_blas(transa), transb_ = to_blas(transb);
    sgemm_(
        &transa_, &transb_,
        &m_, &n_, &k_,
        &alpha_,
        a, &lda_,
        b, &ldb_,
        &beta_,
        c, &ldc_);
    #endif
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    const auto& api = get_loongarch_openblas();
    run_loongarch_real_blas(
        api.sgemm,
        api.sgemv,
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a,
        lda,
        b,
        ldb,
        beta,
        c,
        ldc);
    return;
  }
#endif
  gemm_stub(
      at::kCPU, at::kFloat,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const c10::complex<double> alpha,
    const c10::complex<double> *a, int64_t lda,
    const c10::complex<double> *b, int64_t ldb,
    const c10::complex<double> beta,
    c10::complex<double> *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_BUILD_WITH_BLAS()
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    c10::complex<double> alpha_ = alpha, beta_ = beta;
    #if C10_IOS
    CBLAS_TRANSPOSE transa_ = to_apple_accelerate_transpose(transa);
    CBLAS_TRANSPOSE transb_ = to_apple_accelerate_transpose(transb);
    cblas_zgemm(CblasColMajor,
      transa_, transb_,
      m_, n_, k_,
      &alpha_,
      a, lda_,
      b, ldb_,
      &beta_,
      c, ldc_);
    #else
    char transa_ = to_blas(transa), transb_ = to_blas(transb);
    zgemm_(
        &transa_, &transb_,
        &m_, &n_, &k_,
        COMPLEX_DBL_CONST(&alpha_),
        COMPLEX_DBL_CONST(a), &lda_,
        COMPLEX_DBL_CONST(b), &ldb_,
        COMPLEX_DBL_CONST(&beta_),
        COMPLEX_DBL(c), &ldc_);
    #endif
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    const auto& api = get_loongarch_openblas();
    constexpr int kColMajor = 102;
    api.zgemm(
        kColMajor,
        to_cblas_trans(transa),
        to_cblas_trans(transb),
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        &alpha,
        a,
        static_cast<int>(lda),
        b,
        static_cast<int>(ldb),
        &beta,
        c,
        static_cast<int>(ldc));
    return;
  }
#endif
  gemm_stub(
      at::kCPU, at::kComplexDouble,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const c10::complex<float> alpha,
    const c10::complex<float> *a, int64_t lda,
    const c10::complex<float> *b, int64_t ldb,
    const c10::complex<float> beta,
    c10::complex<float> *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_BUILD_WITH_BLAS()
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    c10::complex<float> alpha_ = alpha, beta_ = beta;
    #if C10_IOS
    CBLAS_TRANSPOSE transa_ = to_apple_accelerate_transpose(transa);
    CBLAS_TRANSPOSE transb_ = to_apple_accelerate_transpose(transb);
    cblas_cgemm(CblasColMajor,
      transa_, transb_,
      m_, n_, k_,
      &alpha_,
      a, lda_,
      b, ldb_,
      &beta_,
      c, ldc_);
    #else
    char transa_ = to_blas(transa), transb_ = to_blas(transb);
    cgemm_(
        &transa_, &transb_,
        &m_, &n_, &k_,
        COMPLEX_FLOAT_CONST(&alpha_),
        COMPLEX_FLOAT_CONST(a), &lda_,
        COMPLEX_FLOAT_CONST(b), &ldb_,
        COMPLEX_FLOAT_CONST(&beta_),
        COMPLEX_FLOAT(c), &ldc_);
    #endif
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    const auto& api = get_loongarch_openblas();
    constexpr int kColMajor = 102;
    api.cgemm(
        kColMajor,
        to_cblas_trans(transa),
        to_cblas_trans(transb),
        static_cast<int>(m),
        static_cast<int>(n),
        static_cast<int>(k),
        &alpha,
        a,
        static_cast<int>(lda),
        b,
        static_cast<int>(ldb),
        &beta,
        c,
        static_cast<int>(ldc));
    return;
  }
#endif
  gemm_stub(
      at::kCPU, at::kComplexFloat,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
   TransposeType transa, TransposeType transb,
   int64_t m, int64_t n, int64_t k,
   const float alpha,
   const at::BFloat16 *a, int64_t lda,
   const at::BFloat16 *b, int64_t ldb,
   const float beta,
   at::BFloat16 *c, int64_t ldc) {
   internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_MKLDNN_ENABLED()
#ifdef __aarch64__
   // MKLDNN also supports ARM for bf16, and the bypass is only
   // currently intended for x86/x86_64.
   const bool use_bf16_gemv_trans = false;
#elif defined(__powerpc__) || defined(__loongarch__)
   const bool use_bf16_gemv_trans = false;
#else
   const bool bf16_gemv_trans_would_be_faster = cpuinfo_initialize() &&
     !cpuinfo_has_x86_avx512bf16();
   const bool use_bf16_gemv_trans = bf16_gemv_trans_would_be_faster &&
     transa == TransposeType::Transpose &&
     transb == TransposeType::NoTranspose && n == 1 && alpha == 1.0;
#endif
   if (!use_bf16_gemv_trans && mkldnn_bf16_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
     return;
   }
#endif
#if AT_BUILD_WITH_BLAS() && defined(BLAS_HAS_SBGEMM)
   if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
      int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
      char transa_ = to_blas(transa), transb_ = to_blas(transb);
      float alpha_ = alpha, beta_ = beta;
      int64_t c_size = static_cast<int64_t>(n_) * m_;
      // C matrix in OpenBLAS sbgemm are of type "float" so we have to convert, copy and copy back.
      std::vector<float> float_v(c_size, 0.0f);
      for (const auto j : c10::irange(n)) {
        for (const auto i : c10::irange(m)) {
          float_v[j * m_ + i] = c10::convert<float>(c[j * ldc_ + i]);
        }
      }
      sbgemm_(&transa_, &transb_,
              &m_, &n_, &k_,
              &alpha_,
              a, &lda_,
              b, &ldb_,
              &beta_,
              float_v.data(), &m_);
      for (const auto j : c10::irange(n)) {
        for (const auto i : c10::irange(m)) {
          c[j * ldc_ + i] = c10::convert<at::BFloat16>(float_v[j * m_ + i]);
        }
      }
      return;
   }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (m > 1 && n > 1 && m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    run_loongarch_reduced_blas(
        transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#endif
   gemm_stub(
      at::kCPU, at::kBFloat16,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
   TransposeType transa, TransposeType transb,
   int64_t m, int64_t n, int64_t k,
   const float alpha,
   const at::Half *a, int64_t lda,
   const at::Half *b, int64_t ldb,
   const float beta,
   at::Half *c, int64_t ldc) {
   internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_MKLDNN_ENABLED()
   // Per https://github.com/pytorch/pytorch/pull/137918#discussion_r1825460179 ,
   // we should not bother checking for !cpuinfo_has_x86_avx512fp16() here,
   // because "onednn (mkldnn) won't use avx512fp16 to compute gemms by default
   // because the avx512fp16 fma would incur accuracy loss".
#if defined(__powerpc__) || defined(__loongarch__)
   const bool fp16_gemv_trans_would_be_faster = false;
#else
   const bool fp16_gemv_trans_would_be_faster = cpuinfo_initialize() &&
     cpuinfo_has_x86_f16c();
#endif
   const bool use_fp16_gemv_trans = fp16_gemv_trans_would_be_faster &&
     transa == TransposeType::Transpose &&
     transb == TransposeType::NoTranspose && n == 1 && alpha == 1.0;
   if (!use_fp16_gemv_trans &&
       mkldnn_fp16_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
     return;
   }
#endif
#if AT_BUILD_WITH_BLAS() && defined(BLAS_HAS_SHGEMM)
   if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
      int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
      char transa_ = to_blas(transa), transb_ = to_blas(transb);
      float alpha_ = alpha, beta_ = beta;
      int64_t c_size = static_cast<int64_t>(n_) * m_;
      // C matrix in OpenBLAS shgemm are of type "float" so we have to convert, copy and copy back.
      std::vector<float> float_v(c_size, 0.0f);
      for (const auto j : c10::irange(n)) {
        for (const auto i : c10::irange(m)) {
          float_v[j * m_ + i] = c10::convert<float>(c[j * ldc_ + i]);
        }
      }
      shgemm_(&transa_, &transb_,
              &m_, &n_, &k_,
              &alpha_,
              a, &lda_,
              b, &ldb_,
              &beta_,
              float_v.data(), &m_);
      for (const auto j : c10::irange(n)) {
        for (const auto i : c10::irange(m)) {
          c[j * ldc_ + i] = c10::convert<at::Half>(float_v[j * m_ + i]);
        }
      }
      return;
   }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (m > 1 && n > 1 && m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    run_loongarch_reduced_blas(
        transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#endif
   gemm_stub(
      at::kCPU, at::kHalf,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const float alpha,
    const at::BFloat16 *a, int64_t lda,
    const at::BFloat16 *b, int64_t ldb,
    const float beta,
    float *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_BUILD_WITH_BLAS() && defined(BLAS_HAS_SBGEMM)
   if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
      int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
      char transa_ = to_blas(transa), transb_ = to_blas(transb);
      float alpha_ = alpha, beta_ = beta;
      sbgemm_(&transa_, &transb_,
              &m_, &n_, &k_,
              &alpha_,
              a, &lda_,
              b, &ldb_,
              &beta_,
              c, &ldc_);
      return;
   }
#endif
#if AT_MKLDNN_ACL_ENABLED()
// add heuristic based on shape to dispatch to sbgemm_ vs MKLDNN
   if (mkldnn_bf16f32_gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc)) {
     return;
   }
#endif //AT_MKLDNN_ACL_ENABLED

#ifdef MKL_HAS_SBGEMM
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    mkl_gemm_bf16bf16f32(transa, transb, m_, n_, k_, alpha, a, lda_, b, ldb_, beta, c, ldc_);
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (m > 1 && n > 1 && m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    run_loongarch_reduced_blas(
        transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#endif
  gemm_no_downcast_stub(
      at::kCPU, at::kBFloat16,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const float alpha,
    const at::Half *a, int64_t lda,
    const at::Half *b, int64_t ldb,
    const float beta,
    float *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#if AT_BUILD_WITH_BLAS() && defined(BLAS_HAS_SHGEMM)
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    char transa_ = to_blas(transa), transb_ = to_blas(transb);
    float alpha_ = alpha, beta_ = beta;
    shgemm_(&transa_, &transb_,
            &m_, &n_, &k_,
            &alpha_,
            a, &lda_,
            b, &ldb_,
            &beta_,
            c, &ldc_);
    return;
  }
#endif
#ifdef MKL_HAS_SHGEMM
  if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc;
    mkl_gemm_f16f16f32(transa, transb, m_, n_, k_, alpha, a, lda_, b, ldb_, beta, c, ldc_);
    return;
  }
#endif
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  if (m > 1 && n > 1 && m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    run_loongarch_reduced_blas(
        transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#endif
  gemm_no_downcast_stub(
      at::kCPU, at::kHalf,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    TransposeType transa, TransposeType transb,
    int64_t m, int64_t n, int64_t k,
    const int64_t alpha,
    const int64_t *a, int64_t lda,
    const int64_t *b, int64_t ldb,
    const int64_t beta,
    int64_t *c, int64_t ldc) {
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
#ifdef USE_FBGEMM
  if (alpha == 1 && (beta == 0 || beta == 1)) {
    // In FBGEMM, we assume row-major ordering; However, here we assume the
    // column-major ordering following the FORTRAN tradition in BLAS interface
    // in this function: we can configure the layout (row/column-major ordering)
    // of A and B by changing transa_ and transb_, but we cannot change the
    // layout of C with this FORTRAN-style BLAS interface.
    //
    // The workaround is that we compute
    // C^T (n x m) = B^T (n x k) * A^T (k x m) instead.
    //
    // In this way we view C^T as the row-major ordering when passing to FBGEMM.
    fbgemm::cblas_gemm_i64_i64acc(
        to_fbgemm(transb),
        to_fbgemm(transa),
        n,
        m,
        k,
        b,
        ldb,
        a,
        lda,
        beta == 1,
        c,
        ldc);
    return;
  }
#endif

  gemm_stub(
      kCPU, kLong,
      transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

template <typename scalar_t>
static void gemm_batched_mkl_impl(
      TransposeType transa, TransposeType transb,
      int64_t batch_size, int64_t m, int64_t n, int64_t k,
      scalar_t alpha,
      const scalar_t **a, int64_t lda,
      const scalar_t **b, int64_t ldb,
      scalar_t beta,
      scalar_t **c, int64_t ldc) {
  for (int64_t i = 0; i < batch_size;) {
    int sub_batch = std::min(batch_size - i, int64_t{INT_MAX});
    mkl_gemm_batched(transa, transb, sub_batch, m, n, k, alpha,
                     &a[i], lda, &b[i], ldb, beta, &c[i], ldc);
    i += sub_batch;
  }
}

template <typename scalar_t>
using is_blas_library_type = std::integral_constant<bool,
    std::is_same_v<scalar_t, double> ||
    std::is_same_v<scalar_t, float> ||
    std::is_same_v<scalar_t, c10::complex<double>> ||
    std::is_same_v<scalar_t, c10::complex<float>>>;

template <typename scalar_t>
static void gemm_batched_generic(
    TransposeType transa, TransposeType transb,
    int64_t batch_size, int64_t m, int64_t n, int64_t k,
    scalar_t alpha,
    const scalar_t **a, int64_t lda,
    const scalar_t **b, int64_t ldb,
    scalar_t beta,
    scalar_t **c, int64_t ldc) {
  for (const auto batch : c10::irange(batch_size)) {
    gemm(transa, transb, m, n, k, alpha, a[batch], lda, b[batch], ldb, beta, c[batch], ldc);
  }
}

template <typename scalar_t>
[[maybe_unused]] static void gemm_batched(
    TransposeType transa, TransposeType transb,
    int64_t batch_size, int64_t m, int64_t n, int64_t k,
    scalar_t alpha,
    const scalar_t **a, int64_t lda,
    const scalar_t **b, int64_t ldb,
    scalar_t beta,
    scalar_t **c, int64_t ldc) {
  if (batch_size == 1) {
    return gemm(transa, transb, m, n, k, alpha, a[0], lda, b[0], ldb, beta, c[0], ldc);
  }

  if constexpr (AT_MKL_ENABLED() && is_blas_library_type<scalar_t>::value) {
    internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
    if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
      gemm_batched_mkl_impl(
          transa, transb, batch_size, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    } else {
      gemm_batched_generic(
          transa, transb, batch_size, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }
  } else {
    gemm_batched_generic(
        transa, transb, batch_size, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }
}

template <typename scalar_t>
static void gemm_batched_with_stride_generic(
    TransposeType transa, TransposeType transb,
    int64_t batch_size, int64_t m, int64_t n, int64_t k,
    scalar_t alpha,
    const scalar_t *a, int64_t lda, int64_t batch_stride_a,
    const scalar_t *b, int64_t ldb, int64_t batch_stride_b,
    scalar_t beta,
    scalar_t *c, int64_t ldc, int64_t batch_stride_c) {
  for (const auto batch : c10::irange(batch_size)) {
    const auto a_batch = a + batch_stride_a * batch;
    const auto b_batch = b + batch_stride_b * batch;
    const auto c_batch = c + batch_stride_c * batch;
    gemm(transa, transb, m, n, k, alpha, a_batch, lda, b_batch, ldb, beta, c_batch, ldc);
  }
}

template <typename scalar_t>
void gemm_batched_with_stride(
    TransposeType transa, TransposeType transb,
    int64_t batch_size, int64_t m, int64_t n, int64_t k,
    scalar_t alpha,
    const scalar_t *a, int64_t lda, int64_t batch_stride_a,
    const scalar_t *b, int64_t ldb, int64_t batch_stride_b,
    scalar_t beta,
    scalar_t *c, int64_t ldc, int64_t batch_stride_c) {
  if (batch_size == 1) {
    return gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  }

  if constexpr (AT_MKL_ENABLED() && is_blas_library_type<scalar_t>::value) {
    internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
    if (use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
      c10::SmallBuffer<const scalar_t*, 16> a_ptrs(batch_size);
      c10::SmallBuffer<const scalar_t*, 16> b_ptrs(batch_size);
      c10::SmallBuffer<scalar_t*, 16> c_ptrs(batch_size);

      for (const auto batch : c10::irange(batch_size)) {
        a_ptrs[batch] = a + batch_stride_a * batch;
        b_ptrs[batch] = b + batch_stride_b * batch;
        c_ptrs[batch] = c + batch_stride_c * batch;
      }
      gemm_batched_mkl_impl(
          transa, transb, batch_size, m, n, k, alpha, a_ptrs.data(), lda,
          b_ptrs.data(), ldb, beta, c_ptrs.data(), ldc);
    } else {
      gemm_batched_with_stride_generic(
          transa, transb, batch_size, m, n, k, alpha, a, lda, batch_stride_a,
          b, ldb, batch_stride_b, beta, c, ldc, batch_stride_c);
    }
  } else {
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
    if constexpr (
        std::is_same_v<scalar_t, at::BFloat16> ||
        std::is_same_v<scalar_t, at::Half>) {
      internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
      if (m > 1 && n > 1 && batch_size * m * n * k >= 32768 &&
          should_use_loongarch_openblas(m, n, k) &&
          use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
        run_loongarch_reduced_blas_batch(
            transa,
            transb,
            batch_size,
            m,
            n,
            k,
            static_cast<float>(alpha),
            a,
            lda,
            batch_stride_a,
            b,
            ldb,
            batch_stride_b,
            static_cast<float>(beta),
            c,
            ldc,
            batch_stride_c);
        return;
      }
    }
#endif
    gemm_batched_with_stride_generic(transa, transb, batch_size, m, n, k, alpha,
                                     a, lda, batch_stride_a, b, ldb, batch_stride_b,
                                     beta, c, ldc, batch_stride_c);
  }
}

namespace {
template <typename scalar_t>
void gemm_batched_with_stride_reduced(
    TransposeType transa,
    TransposeType transb,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const scalar_t* a,
    int64_t lda,
    int64_t batch_stride_a,
    const scalar_t* b,
    int64_t ldb,
    int64_t batch_stride_b,
    float beta,
    scalar_t* c,
    int64_t ldc,
    int64_t batch_stride_c) {
  if (batch_size == 1) {
    gemm(transa, transb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
#if !AT_BUILD_WITH_BLAS() && defined(__linux__) && defined(__loongarch__)
  internal::normalize_last_dims(transa, transb, m, n, k, &lda, &ldb, &ldc);
  if (m > 1 && n > 1 && batch_size * m * n * k >= 32768 &&
      should_use_loongarch_openblas(m, n, k) &&
      use_blas_gemm(transa, transb, m, n, k, lda, ldb, ldc)) {
    run_loongarch_reduced_blas_batch(
        transa,
        transb,
        batch_size,
        m,
        n,
        k,
        alpha,
        a,
        lda,
        batch_stride_a,
        b,
        ldb,
        batch_stride_b,
        beta,
        c,
        ldc,
        batch_stride_c);
    return;
  }
#endif
  for (const auto batch : c10::irange(batch_size)) {
    gemm(
        transa,
        transb,
        m,
        n,
        k,
        alpha,
        a + batch_stride_a * batch,
        lda,
        b + batch_stride_b * batch,
        ldb,
        beta,
        c + batch_stride_c * batch,
        ldc);
  }
}
} // namespace

void gemm_batched_with_stride(
    TransposeType transa,
    TransposeType transb,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const at::BFloat16* a,
    int64_t lda,
    int64_t batch_stride_a,
    const at::BFloat16* b,
    int64_t ldb,
    int64_t batch_stride_b,
    float beta,
    at::BFloat16* c,
    int64_t ldc,
    int64_t batch_stride_c) {
  gemm_batched_with_stride_reduced(
      transa,
      transb,
      batch_size,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      batch_stride_a,
      b,
      ldb,
      batch_stride_b,
      beta,
      c,
      ldc,
      batch_stride_c);
}

void gemm_batched_with_stride(
    TransposeType transa,
    TransposeType transb,
    int64_t batch_size,
    int64_t m,
    int64_t n,
    int64_t k,
    float alpha,
    const at::Half* a,
    int64_t lda,
    int64_t batch_stride_a,
    const at::Half* b,
    int64_t ldb,
    int64_t batch_stride_b,
    float beta,
    at::Half* c,
    int64_t ldc,
    int64_t batch_stride_c) {
  gemm_batched_with_stride_reduced(
      transa,
      transb,
      batch_size,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      batch_stride_a,
      b,
      ldb,
      batch_stride_b,
      beta,
      c,
      ldc,
      batch_stride_c);
}

#define INSTANTIATE_BATCHED_GEMM(scalar_t, DType)               \
  template void gemm_batched(                                   \
      TransposeType transa, TransposeType transb,               \
      int64_t batch_size, int64_t m, int64_t n, int64_t k,      \
      scalar_t alpha,                                           \
      const scalar_t **a, int64_t lda,                          \
      const scalar_t **b, int64_t ldb,                          \
      scalar_t beta,                                            \
      scalar_t **c, int64_t ldc);                               \
  template void gemm_batched_with_stride(                       \
      TransposeType transa, TransposeType transb,               \
      int64_t batch_size, int64_t m, int64_t n, int64_t k,      \
      scalar_t alpha,                                           \
      const scalar_t *a, int64_t lda, int64_t batch_stride_a,   \
      const scalar_t *b, int64_t ldb, int64_t batch_stride_b,   \
      scalar_t beta,                                            \
      scalar_t *c, int64_t ldc, int64_t batch_stride_c);

AT_FORALL_SCALAR_TYPES_WITH_COMPLEX_EXCEPT_COMPLEX_HALF_F8NZ(INSTANTIATE_BATCHED_GEMM)

DEFINE_DISPATCH(axpy_stub);

void axpy(int64_t n, double a, const double *x, int64_t incx, double *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) )
  {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_daxpy(i_n, a, x, i_incx, y, i_incy);
    #else
    daxpy_(&i_n, &a, x, &i_incx, y, &i_incy);
    #endif
    return;
  }
  #endif
  axpy_stub(
      kCPU, at::kDouble,
      n, a, x, incx, y, incy);
}

void axpy(int64_t n, float a, const float *x, int64_t incx, float *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) )
  {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_saxpy(i_n, a, x, i_incx, y, i_incy);
    #else
    saxpy_(&i_n, &a, x, &i_incx, y, &i_incy);
    #endif
    return;
  }
  #endif
  axpy_stub(
      kCPU, at::kFloat,
      n, a, x, incx, y, incy);
}

void axpy(int64_t n, c10::complex<double> a, const c10::complex<double> *x, int64_t incx, c10::complex<double> *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) )
  {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_zaxpy(i_n, &a, x, i_incx, y, i_incy);
    #else
    zaxpy_(&i_n, COMPLEX_DBL(&a), COMPLEX_DBL_CONST(x), &i_incx, COMPLEX_DBL(y), &i_incy);
    #endif
    return;
  }
  #endif
  axpy_stub(
      kCPU, at::kComplexDouble,
      n, a, x, incx, y, incy);
}

void axpy(int64_t n, c10::complex<float> a, const c10::complex<float> *x, int64_t incx, c10::complex<float> *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) )
  {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_caxpy(i_n, &a, x, i_incx, y, i_incy);
    #else
    caxpy_(&i_n, COMPLEX_FLOAT(&a), COMPLEX_FLOAT_CONST(x), &i_incx, COMPLEX_FLOAT(y), &i_incy);
    #endif
    return;
  }
  #endif
  axpy_stub(
      kCPU, at::kComplexFloat,
      n, a, x, incx, y, incy);
}

DEFINE_DISPATCH(copy_stub);

void copy(int64_t n, const double *x, int64_t incx, double *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) ) {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_dcopy(i_n, x, i_incx, y, i_incy);
    #else
    dcopy_(&i_n, x, &i_incx, y, &i_incy);
    #endif
    return;
  }
  #endif
  copy_stub(
      kCPU, at::kDouble,
      n, x, incx, y, incy);
}

void copy(int64_t n, const float *x, int64_t incx, float *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) ) {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_scopy(i_n, x, i_incx, y, i_incy);
    #else
    scopy_(&i_n, x, &i_incx, y, &i_incy);
    #endif
    return;
  }
  #endif
  copy_stub(
      kCPU, at::kFloat,
      n, x, incx, y, incy);
}

void copy(int64_t n, const c10::complex<double> *x, int64_t incx, c10::complex<double> *y, int64_t incy) {
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) ) {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_zcopy(i_n, x, i_incx, y, i_incy);
    #else
    zcopy_(&i_n, COMPLEX_DBL_CONST(x), &i_incx, COMPLEX_DBL(y), &i_incy);
    #endif
    return;
  }
  #endif
  copy_stub(
      kCPU, at::kComplexDouble,
      n, x, incx, y, incy);
}

void copy(int64_t n, const c10::complex<float> *x, int64_t incx, c10::complex<float> *y, int64_t incy){
  if(n == 1)
  {
    incx = 1;
    incy = 1;
  }
  #if AT_BUILD_WITH_BLAS()
  if( (n <= INT_MAX) && (incx <= INT_MAX) && (incy <= INT_MAX) ) {
    int i_n = static_cast<int>(n);
    int i_incx = static_cast<int>(incx);
    int i_incy = static_cast<int>(incy);
    #if C10_IOS
    cblas_ccopy(i_n, &x, i_incx, y, i_incy);
    #else
    ccopy_(&i_n, COMPLEX_FLOAT(x), &i_incx, COMPLEX_FLOAT(y), &i_incy);
    #endif
    return;
  }
  #endif
  copy_stub(
      kCPU, at::kComplexFloat,
      n, x, incx, y, incy);
}

// oneDNN BRGEMM
#if defined(ONEDNN_UKERNEL_ENABLED)
struct BrgemmKey {
  int64_t M;
  int64_t N;
  int64_t K;
  int64_t batch_size;
  int64_t lda;
  int64_t ldb;
  int64_t ldc;
  ScalarType dt_a;
  ScalarType dt_b;
  ScalarType dt_c;
  bool add_C;

  BrgemmKey(
      int64_t M,
      int64_t N,
      int64_t K,
      int64_t batch_size,
      int64_t lda,
      int64_t ldb,
      int64_t ldc,
      ScalarType dt_a,
      ScalarType dt_b,
      ScalarType dt_c,
      bool add_C)
      : M(M),
        N(N),
        K(K),
        batch_size(batch_size),
        lda(lda),
        ldb(ldb),
        ldc(ldc),
        dt_a(dt_a),
        dt_b(dt_b),
        dt_c(dt_c),
        add_C(add_C) {}
  bool operator==(const BrgemmKey& other) const {
    return M == other.M && N == other.N && K == other.K &&
        batch_size == other.batch_size && lda == other.lda &&
        ldb == other.ldb && ldc == other.ldc && dt_a == other.dt_a &&
        dt_b == other.dt_b && dt_c == other.dt_c && add_C == other.add_C;
  }
};

struct PackKey {
  int64_t K;
  int64_t N;
  int64_t ld_in;
  int64_t ld_out;
  ScalarType dt_in;
  ScalarType dt_out;
  PackKey(
      int64_t K,
      int64_t N,
      int64_t ld_in,
      int64_t ld_out,
      ScalarType dt_in,
      ScalarType dt_out)
      : K(K),
        N(N),
        ld_in(ld_in),
        ld_out(ld_out),
        dt_in(dt_in),
        dt_out(dt_out) {}
  bool operator==(const PackKey& other) const {
    return N == other.N && K == other.K && ld_in == other.ld_in &&
        ld_out == other.ld_out && dt_in == other.dt_in &&
        dt_out == other.dt_out;
  }
};

static inline dnnl::memory::data_type get_dnnl_dtype(ScalarType dtype) {
  using at::ScalarType;
  using data_type = dnnl::memory::data_type;
  switch (dtype) {
    case ScalarType::Float:          return data_type::f32;
    case ScalarType::BFloat16:       return data_type::bf16;
    case ScalarType::Half:           return data_type::f16;
    case ScalarType::Int:            return data_type::s32;
    case ScalarType::Byte:           return data_type::u8;
    case ScalarType::Char:           return data_type::s8;
    case ScalarType::Float8_e4m3fn:  return data_type::f8_e4m3;
    case ScalarType::Float8_e5m2:    return data_type::f8_e5m2;
    default:
      TORCH_CHECK(false, "Unsupported dtype for oneDNN");
  }
}

template<typename key_t>
struct UnsafeUkernelKeyHasher {
  std::size_t operator()(const key_t& key) const;
};

template<>
std::size_t UnsafeUkernelKeyHasher<BrgemmKey>::operator()(const BrgemmKey& key) const {
  // Use M, N, K add_C, and ldc to compute hash to reduce the overhead as
  // batch size and data types are unlikely to change within the same kernel and
  // lda/ldb are likely to be related to M, K, N or use fixed values.
  std::size_t h = std::hash<int64_t>()(key.M);
  h = std::hash<int64_t>()(key.N) ^ (h << 1);
  h = std::hash<int64_t>()(key.K) ^ (h << 1);
  h = std::hash<bool>()(key.add_C) ^ (h << 1);
  h = std::hash<int64_t>()(key.ldc) ^ (h << 1);
  return h;
}

template<>
std::size_t UnsafeUkernelKeyHasher<PackKey>::operator()(const PackKey& key) const {
  // Use K and N to compute hash to reduce the overhead as
  // data types are unlikely to change and
  // ld_in/ld_out is likely to be related to K, N or use fixed values
  std::size_t h = std::hash<int64_t>()(key.K);
  h = std::hash<int64_t>()(key.N) ^ (h << 1);
  return h;
}

template <typename key_t, typename value_t>
struct KernelCache  {
  using kstore_t = std::unordered_map<key_t, std::shared_ptr<value_t>, UnsafeUkernelKeyHasher<key_t>>;
  static std::shared_ptr<value_t>&& fetch_or_create(
      const key_t& key,
      const std::function<std::shared_ptr<value_t>()>& callback) {
    auto&& search = get_store().find(key);
    if (search != get_store().end()) {
      return std::move(search->second);
    } else {
      get_store().insert({key, callback()});
      return std::move(get_store()[key]);
    }
  }

  static kstore_t& get_store() {
    static thread_local kstore_t cache_kernels;
    return cache_kernels;
  }
};

// Helper struct for convenient brgemm configuration
struct GemmHelper {
  GemmHelper(
      int64_t M,
      int64_t N,
      int64_t K,
      int64_t bs,
      int64_t ld_a,
      int64_t ld_b,
      int64_t ld_c,
      ScalarType dt_a,
      ScalarType dt_b,
      ScalarType dt_c,
      const bool add_C) {
    // Create brgemm
#if defined(ONEDNN_UKERNEL_1)
    brg = dnnl::ukernel::brgemm(
        M,
        N,
        K,
        bs,
        ld_a,
        ld_b,
        ld_c,
        get_dnnl_dtype(dt_a),
        get_dnnl_dtype(dt_b),
        get_dnnl_dtype(dt_c),
        1,
        add_C ? 1 : 0);
#elif defined(ONEDNN_UKERNEL_2)
    brg = dnnl::ukernel::brgemm(
        M,
        N,
        K,
        bs,
        ld_a,
        ld_b,
        ld_c,
        get_dnnl_dtype(dt_a),
        get_dnnl_dtype(dt_b),
        get_dnnl_dtype(dt_c));
    brg.set_add_C(add_C);
    brg.finalize();
#endif
    // Create a scratchpad buffer for the brgemm execution
    scratchpad = std::vector<uint8_t>(brg.get_scratchpad_size());
    // Prepare default vector of pairs of tensors A and B offsets for each batch.
    A_B_offsets.resize(1);
    A_B_offsets[0] = std::make_pair(0, 0);
  }
  dnnl::ukernel::brgemm brg;
  std::vector<uint8_t> scratchpad;
  std::vector<std::pair<int64_t, int64_t>> A_B_offsets;
};

struct Brgemm : public KernelCache <BrgemmKey, GemmHelper> {
  // Fetch/create GemmHelper object and execute brgemm with batch size = 1
  template <typename scalar_t_a, typename scalar_t_b, typename scalar_t_c>
  static void call(
      int64_t M,
      int64_t N,
      int64_t K,
      int64_t ld_a,
      int64_t ld_b,
      int64_t ld_c,
      const bool add_C,
      const scalar_t_a* A,
      const scalar_t_b* B,
      scalar_t_c* C) {
    auto&& key = BrgemmKey(
        M,
        N,
        K,
        1,
        ld_a,
        ld_b,
        ld_c,
        c10::CppTypeToScalarType<scalar_t_a>::value,
        c10::CppTypeToScalarType<scalar_t_b>::value,
        c10::CppTypeToScalarType<scalar_t_c>::value,
        add_C);
    // Fetch/create GemmHelper object
    auto&& value = fetch_or_create(key, [&]() {
      auto&& v = std::make_shared<GemmHelper>(
          M,
          N,
          K,
          1,
          ld_a,
          ld_b,
          ld_c,
          c10::CppTypeToScalarType<scalar_t_a>::value,
          c10::CppTypeToScalarType<scalar_t_b>::value,
          c10::CppTypeToScalarType<scalar_t_c>::value,
          add_C);
      (*v).brg.generate();
      return v;
    });
    if (get_current() != value) {
#if defined(ONEDNN_UKERNEL_1)
      dnnl::ukernel::brgemm::release_hw_context();
#endif
      ((*value).brg).set_hw_context();
      get_current() = value;
    }
    ((*value).brg)
        .execute(A, B, (*value).A_B_offsets, C, (*value).scratchpad.data());
  }

  static std::shared_ptr<GemmHelper>& get_current() {
    static thread_local std::shared_ptr<GemmHelper> current;
    return current;
  }

  static bool device_check(ScalarType dtype) {
    if (!at::globalContext().userEnabledMkldnn()) {
      return false;
    }
    static bool fp16_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_fp16;
    static bool fp32_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx2;
    static bool bf16_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core;
    static bool u8_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx;
    static bool s8_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_vnni;
#ifdef ONEDNN_FP8_UKERNEL_AVAILABLE
    static bool f8_support = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx;
#else
    static bool f8_support = false;
#endif
    switch (dtype) {
      case ScalarType::Half:          return fp16_support;
      case ScalarType::Float:         return fp32_support;
      case ScalarType::BFloat16:      return bf16_support;
      case ScalarType::Byte:          return u8_support;
      case ScalarType::Char:          return s8_support;
      case ScalarType::Float8_e4m3fn: return f8_support;
      case ScalarType::Float8_e5m2:   return f8_support;
      default:                        return false;
    }
  }
};

#if defined(ONEDNN_UKERNEL_1)
using pack_t = dnnl::ukernel::brgemm_pack_B;
#elif defined(ONEDNN_UKERNEL_2)
using pack_t = dnnl::ukernel::transform;
#endif
struct Pack : public KernelCache <PackKey, pack_t> {
  static void call(
      int64_t K,
      int64_t N,
      int64_t ld_in,
      int64_t ld_out,
      ScalarType dt_in,
      ScalarType dt_out,
      const void* in,
      void* out) {
    auto&& key = PackKey(K, N, ld_in, ld_out, dt_in, dt_out);
    auto&& pack = fetch_or_create(key, [&]() {
      auto&& p = std::make_shared<pack_t>(
#if defined(ONEDNN_UKERNEL_1)
          K, N, ld_in, ld_out, get_dnnl_dtype(dt_in), get_dnnl_dtype(dt_out));
#elif defined(ONEDNN_UKERNEL_2)
          K, N, dnnl::ukernel::pack_type::no_trans, ld_in, ld_out, get_dnnl_dtype(dt_in), get_dnnl_dtype(dt_out));
#endif
      if (could_pack(dt_in)) {
        (*p).generate();
      }
      return p;
    });
    if (could_pack(dt_in)) {
      (*pack).execute(in, out);
    } else {
      TORCH_CHECK(false, "No need to pack");
    }
  }

  static bool could_pack(ScalarType dtype) {
    if (!at::globalContext().userEnabledMkldnn()) {
      return false;
    }
    static bool fp16_pack = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx_fp16;
    static bool bf16_pack = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx;
    static bool bit8_pack = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx;
#ifdef ONEDNN_FP8_UKERNEL_AVAILABLE
    static bool fp8_pack = dnnl::get_effective_cpu_isa() >= dnnl::cpu_isa::avx512_core_amx;
#else
    static bool fp8_pack = false;
#endif
    switch (dtype) {
      case ScalarType::Half:          return fp16_pack;
      case ScalarType::BFloat16:      return bf16_pack;
      case ScalarType::Byte:          return bit8_pack;
      case ScalarType::Char:          return bit8_pack;
      case ScalarType::Float8_e4m3fn: return fp8_pack;
      case ScalarType::Float8_e5m2:   return fp8_pack;
      default:                        return false;
    }
  }
};
#endif

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const float* A,
    const float* B,
    float* C,
    bool is_vnni) {

  TORCH_CHECK(!is_vnni,
    "Float Brgemm does not support vnni layout.");

#if defined(ONEDNN_UKERNEL_ENABLED)
  if (Brgemm::device_check(ScalarType::Float)) {
    Brgemm::call<float, float, float>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // fallback path
  auto beta = add_C ? 1 : 0;
  gemm(
    at::native::TransposeType::NoTranspose,
    at::native::TransposeType::NoTranspose,
    N, M, K, 1,
    B, ld_b, A, ld_a,
    beta, C, ld_c);
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const at::BFloat16* A,
    const at::BFloat16* B,
    float* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni && Brgemm::device_check(ScalarType::BFloat16)) {
    Brgemm::call<at::BFloat16, at::BFloat16, float>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // fallback path
  TORCH_CHECK(!is_vnni,
    "BFloat16 Brgemm VNNI format is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
  auto beta = add_C ? 1 : 0;
  gemm(
    at::native::TransposeType::NoTranspose,
    at::native::TransposeType::NoTranspose,
    N, M, K, 1,
    B, ld_b, A, ld_a,
    beta, C, ld_c);
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const at::Half* A,
    const at::Half* B,
    float* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni && Brgemm::device_check(ScalarType::Half)) {
    Brgemm::call<at::Half, at::Half, float>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // fallback path
  TORCH_CHECK(!is_vnni,
    "Half Brgemm VNNI format is only supported on X64 when oneDNN ukernel is enabled and `amx_fp16` is supported");
  auto beta = add_C ? 1 : 0;
  gemm(
    at::native::TransposeType::NoTranspose,
    at::native::TransposeType::NoTranspose,
    N, M, K, 1,
    B, ld_b, A, ld_a,
    beta, C, ld_c);
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const unsigned char* A,
    const unsigned char* B,
    int32_t* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni && Brgemm::device_check(ScalarType::Byte)) {
    Brgemm::call<unsigned char, unsigned char, int32_t>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // raise an error if the path is not supported
  TORCH_CHECK(false,
    "U8 Brgemm is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const unsigned char* A,
    const signed char* B,
    int32_t* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni && Brgemm::device_check(ScalarType::Char)) {
    Brgemm::call<unsigned char, signed char, int32_t>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // raise an error if the path is not supported
  TORCH_CHECK(false,
    "I8 Brgemm is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const signed char* A,
    const signed char* B,
    int32_t* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni && Brgemm::device_check(ScalarType::Char)) {
    Brgemm::call<signed char, signed char, int32_t>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // raise an error if the path is not supported
  TORCH_CHECK(false,
    "I8 Brgemm is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const at::Float8_e4m3fn* A,
    const at::Float8_e4m3fn* B,
    float* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED) && defined(ONEDNN_FP8_UKERNEL_AVAILABLE)
  if (is_vnni && Brgemm::device_check(ScalarType::Float8_e4m3fn)) {
    Brgemm::call<at::Float8_e4m3fn, at::Float8_e4m3fn, float>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // raise an error if the path is not supported
  TORCH_CHECK(false,
    "F8 Brgemm is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
}

void brgemm(
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t ld_a,
    int64_t ld_b,
    int64_t ld_c,
    const bool add_C,
    const at::Float8_e5m2* A,
    const at::Float8_e5m2* B,
    float* C,
    bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED) && defined(ONEDNN_FP8_UKERNEL_AVAILABLE)
  if (is_vnni && Brgemm::device_check(ScalarType::Float8_e5m2)) {
    Brgemm::call<at::Float8_e5m2, at::Float8_e5m2, float>(
      M, N, K, ld_a, ld_b, ld_c, add_C, A, B, C);
    return;
  }
#endif
  // raise an error if the path is not supported
  TORCH_CHECK(false,
    "F8 Brgemm is only supported on X64 when oneDNN ukernel is enabled and `amx` is supported");
}

void brgemm_release(bool is_vnni) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  if (is_vnni) {
    dnnl::ukernel::brgemm::release_hw_context();
    Brgemm::get_current() = nullptr;
  }
#endif
}

void pack(
    int64_t K,
    int64_t N,
    int64_t ld_in,
    int64_t ld_out,
    ScalarType dt_in,
    ScalarType dt_out,
    const void* in,
    void* out) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  Pack::call(K, N, ld_in, ld_out, dt_in, dt_out, in, out);
#else
  TORCH_CHECK(false, "pack is only supported on X64 with oneDNN ukernel enabled");
#endif
}

bool could_pack(ScalarType dt_in) {
#if defined(ONEDNN_UKERNEL_ENABLED)
  return Pack::could_pack(dt_in);
#else
  return false;
#endif
}

} // namespace at::native::cpublas
