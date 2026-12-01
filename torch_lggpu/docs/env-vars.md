# Environment knobs

Every switch this backend reads from the environment, where it is read, and
what "unset" means.  Generated from the sources; regenerate with:

```sh
grep -rhoE '"(LGGPU|ORT_LGGPU)_[A-Z0-9_]+"' csrc | tr -d '"' | sort -u
```

Two reading models:

* **Backend** knobs are resolved once by `Cfg()` (`csrc/lggpu_backend.h`) on the
  first operator call and cached; changing them afterwards has no effect.
* **KCD layer** knobs are read on the dispatch path (some on every launch).  They
  are internal tuning and debug switches; the defaults are what the gate runs.

The `ORT_LGGPU_*` names are from the ONNX Runtime era.  They still work but are
not part of the stable surface; prefer the `LGGPU_*` name when both exist.

## Backend (51)

| variable | read at | default | first read |
|---|---|---|---|
| `LGGPU_EW_ADD_IMAGE` | `csrc/lggpu_backend.h:255` | unset | `const char* ew_add_image = Env("LGGPU_EW_ADD_IMAGE");` |
| `LGGPU_EW_ALLOW_V4` | `csrc/lggpu_backend.h:302` | unset (presence enables) | `bool ew_allow_v4 = EnvPresent("LGGPU_EW_ALLOW_V4");` |
| `LGGPU_EW_ALL_WAVES` | `csrc/lggpu_backend.h:301` | unset (presence enables) | `bool ew_all_waves = EnvPresent("LGGPU_EW_ALL_WAVES");` |
| `LGGPU_EW_SELFTEST` | `csrc/lggpu_backend.h:297` | unset (presence enables) | `bool selftest_ew = EnvPresent("LGGPU_EW_SELFTEST");` |
| `LGGPU_FALLBACK_TRACE` | `csrc/lggpu_backend.h:296` | unset/0 | `bool fallback_trace = EnvOn("LGGPU_FALLBACK_TRACE");` |
| `LGGPU_GF32_ENABLE` | `csrc/lggpu_backend.h:305` | unset (presence enables) | `bool gf32_enable = EnvPresent("LGGPU_GF32_ENABLE");` |
| `LGGPU_GF32_FORCE` | `csrc/lggpu_backend.h:304` | unset (presence enables) | `bool gf32_force = EnvPresent("LGGPU_GF32_FORCE");` |
| `LGGPU_GF32_IMG` | `csrc/lggpu_backend.h:256` | unset | `const char* gf32_img = Env("LGGPU_GF32_IMG");` |
| `LGGPU_GF32_LDS` | `csrc/lggpu_backend.h:279` | 0 | `long gf32_lds = EnvLong("LGGPU_GF32_LDS");` |
| `LGGPU_GF32_SELFTEST` | `csrc/lggpu_backend.h:298` | unset (presence enables) | `bool selftest_gf32 = EnvPresent("LGGPU_GF32_SELFTEST");` |
| `LGGPU_GF32_SM_ZERO` | `csrc/lggpu_backend.h:281` | unset (presence enables) | `bool gf32_sm_zero = EnvPresent("LGGPU_GF32_SM_ZERO");` |
| `LGGPU_KERNEL_DIR` | `csrc/lggpu_backend.h:252` | unset | `const char* kernel_dir = Env("LGGPU_KERNEL_DIR"); // image directory override` |
| `LGGPU_MM_IMAGE` | `csrc/lggpu_backend.h:253` | unset | `const char* mm_image = Env("LGGPU_MM_IMAGE");` |
| `LGGPU_TORCH_ASYNC` | `csrc/lggpu_backend.h:270` | first byte == '1' | `bool async = EnvFirstIs("LGGPU_TORCH_ASYNC", '1');` |
| `LGGPU_TORCH_ASYNC_RING` | `csrc/lggpu_backend.h:271` | first byte == '0' | `bool async_ring = !EnvFirstIs("LGGPU_TORCH_ASYNC_RING", '0'); // on unless =0` |
| `LGGPU_TORCH_BO` | `csrc/lggpu_backend.h:262` | first byte == '0' | `bool bo_disabled = EnvFirstIs("LGGPU_TORCH_BO", '0');` |
| `LGGPU_TORCH_BO_TRACE` | `csrc/lggpu_backend.h:263` | unset (presence enables) | `bool bo_trace = EnvPresent("LGGPU_TORCH_BO_TRACE");` |
| `LGGPU_TORCH_CODE_VA` | `csrc/lggpu_backend.h:273` | 0 | `unsigned long long code_va = EnvULL("LGGPU_TORCH_CODE_VA");` |
| `LGGPU_TORCH_CONV_MMA` | `csrc/lggpu_backend.h:288` | first byte == '1' | `bool conv_mma = EnvFirstIs("LGGPU_TORCH_CONV_MMA", '1');` |
| `LGGPU_TORCH_DEFER` | `csrc/lggpu_backend.h:275` | unset (presence enables) | `bool defer = EnvPresent("LGGPU_TORCH_DEFER");` |
| `LGGPU_TORCH_DX_MMA` | `csrc/lggpu_backend.h:290` | first byte == '0' | `bool dx_mma = !EnvFirstIs("LGGPU_TORCH_DX_MMA", '0'); // on unless =0` |
| `LGGPU_TORCH_FGEMM_ARG` | `csrc/lggpu_backend.h:311` | unset (presence enables) | `bool fgemm_arg = EnvPresent("LGGPU_TORCH_FGEMM_ARG");` |
| `LGGPU_TORCH_FGEMM_GID` | `csrc/lggpu_backend.h:312` | unset (presence enables) | `bool fgemm_gid = EnvPresent("LGGPU_TORCH_FGEMM_GID");` |
| `LGGPU_TORCH_FGEMM_W8` | `csrc/lggpu_backend.h:313` | unset (presence enables) | `bool fgemm_w8 = EnvPresent("LGGPU_TORCH_FGEMM_W8");` |
| `LGGPU_TORCH_FREE_MB` | `csrc/lggpu_backend.h:261` | 0 | `long free_mb = EnvLong("LGGPU_TORCH_FREE_MB"); // >0 caps the retained list` |
| `LGGPU_TORCH_GEMM32_NO_KDEPTH` | `csrc/lggpu_backend.h:285` | unset/0 | `bool no_kdepth = EnvOn("LGGPU_TORCH_GEMM32_NO_KDEPTH");` |
| `LGGPU_TORCH_GEMV` | `csrc/lggpu_backend.h:306` | -1 | `int gemv_force = EnvTri("LGGPU_TORCH_GEMV"); // -1 unset, 0 off, 1 on` |
| `LGGPU_TORCH_GEMV_COLS` | `csrc/lggpu_backend.h:308` | 0 | `long gemv_cols = EnvLong("LGGPU_TORCH_GEMV_COLS");` |
| `LGGPU_TORCH_GEMV_IMAGE` | `csrc/lggpu_backend.h:257` | unset | `const char* gemv_image = Env("LGGPU_TORCH_GEMV_IMAGE");` |
| `LGGPU_TORCH_GEMV_KERNEL` | `csrc/lggpu_backend.h:258` | unset | `const char* gemv_kernel = Env("LGGPU_TORCH_GEMV_KERNEL"); // "v6" keeps the old GEMV shape` |
| `LGGPU_TORCH_GEMV_NPAD` | `csrc/lggpu_backend.h:309` | unset/0 (nonzero enables) | `bool gemv_npad = EnvSetNotZero("LGGPU_TORCH_GEMV_NPAD");` |
| `LGGPU_TORCH_GEMV_PROF` | `csrc/lggpu_backend.h:294` | unset (presence enables) | `bool gemv_prof = EnvPresent("LGGPU_TORCH_GEMV_PROF");` |
| `LGGPU_TORCH_GEMV_TRACE` | `csrc/lggpu_backend.h:295` | unset (presence enables) | `bool gemv_trace = EnvPresent("LGGPU_TORCH_GEMV_TRACE");` |
| `LGGPU_TORCH_GEMV_U4` | `csrc/lggpu_backend.h:307` | first byte == '0' | `bool gemv_u4 = !EnvFirstIs("LGGPU_TORCH_GEMV_U4", '0'); // on unless =0` |
| `LGGPU_TORCH_GEMV_VRAM` | `csrc/lggpu_backend.h:265` | first byte == '0' | `bool gemv_vram = !EnvFirstIs("LGGPU_TORCH_GEMV_VRAM", '0'); // on unless =0` |
| `LGGPU_TORCH_GEMV_WAVES` | `csrc/lggpu_backend.h:310` | 0 | `long gemv_waves = EnvLong("LGGPU_TORCH_GEMV_WAVES");` |
| `LGGPU_TORCH_LDS` | `csrc/lggpu_backend.h:278` | 0 | `long lds = EnvLong("LGGPU_TORCH_LDS"); // >0 overrides the declaration` |
| `LGGPU_TORCH_MMA_NO_OUTLIER_GUARD` | `csrc/lggpu_backend.h:287` | unset (presence enables) | `bool mma_no_outlier_guard = EnvPresent("LGGPU_TORCH_MMA_NO_OUTLIER_GUARD");` |
| `LGGPU_TORCH_NO_ALIAS` | `csrc/lggpu_backend.h:303` | unset/0 (nonzero enables) | `bool no_alias = EnvSetNotZero("LGGPU_TORCH_NO_ALIAS");` |
| `LGGPU_TORCH_NO_GPU_CONV` | `csrc/lggpu_backend.h:289` | unset (presence enables) | `bool no_gpu_conv = EnvPresent("LGGPU_TORCH_NO_GPU_CONV");` |
| `LGGPU_TORCH_NO_PATCH` | `csrc/lggpu_backend.h:282` | unset (presence enables) | `bool no_patch = EnvPresent("LGGPU_TORCH_NO_PATCH");` |
| `LGGPU_TORCH_PACK_CAP_MB` | `csrc/lggpu_backend.h:267` | 0 | `long pack_cap_mb = EnvLong("LGGPU_TORCH_PACK_CAP_MB");` |
| `LGGPU_TORCH_PREFILL_MMA` | `csrc/lggpu_backend.h:286` | unset/0 | `bool prefill_mma = EnvOn("LGGPU_TORCH_PREFILL_MMA");` |
| `LGGPU_TORCH_PRIV` | `csrc/lggpu_backend.h:283` | 0 | `unsigned long priv = EnvUL("LGGPU_TORCH_PRIV");` |
| `LGGPU_TORCH_PROF` | `csrc/lggpu_backend.h:293` | unset (presence enables) | `bool prof = EnvPresent("LGGPU_TORCH_PROF");` |
| `LGGPU_TORCH_SLOT` | `csrc/lggpu_backend.h:272` | -1 | `long slot = EnvLong("LGGPU_TORCH_SLOT", -1); // -1 = leave the slot alone` |
| `LGGPU_TORCH_SM_ZERO` | `csrc/lggpu_backend.h:280` | unset (presence enables) | `bool sm_zero = EnvPresent("LGGPU_TORCH_SM_ZERO"); // =1 keeps the 128 KiB memset` |
| `LGGPU_TORCH_TRACE_SLOT` | `csrc/lggpu_backend.h:274` | unset (presence enables) | `bool trace_slot = EnvPresent("LGGPU_TORCH_TRACE_SLOT");` |
| `LGGPU_TORCH_VRAM_CHUNK_MB` | `csrc/lggpu_backend.h:266` | 0 | `long vram_chunk_mb = EnvLong("LGGPU_TORCH_VRAM_CHUNK_MB");` |
| `LGGPU_TORCH_VRAM_TRACE` | `csrc/lggpu_backend.h:264` | unset (presence enables) | `bool vram_trace = EnvPresent("LGGPU_TORCH_VRAM_TRACE");` |
| `LGGPU_W8_IMAGE` | `csrc/lggpu_backend.h:254` | unset | `const char* w8_image = Env("LGGPU_W8_IMAGE");` |

## KCD dispatch layer (18)

| variable | read at | default | first read |
|---|---|---|---|
| `LGGPU_DIAG` | `csrc/kcd/lggpu_debug.h:65` | see source | `enabled = getenv("LGGPU_DIAG") != NULL;` |
| `LGGPU_KCD_ALLOC_TRACE` | `csrc/kcd/lggpu_kcd.c:476` | see source | `if (getenv("LGGPU_KCD_ALLOC_TRACE"))` |
| `LGGPU_KCD_ARM_VALUE` | `csrc/kcd/lggpu_kcd_launch.c:257` | see source | `const char *s = getenv("LGGPU_KCD_ARM_VALUE");` |
| `LGGPU_KCD_ASYNC` | `csrc/kcd/lggpu_kcd_launch.c:975` | see source | `const bool async = getenv("LGGPU_KCD_ASYNC") != NULL || g_skip_wait;` |
| `LGGPU_KCD_COMPLETION_PROBE` | `csrc/kcd/lggpu_kcd_launch.c:229` | see source | `const char *s = getenv("LGGPU_KCD_COMPLETION_PROBE");` |
| `LGGPU_KCD_FENCE` | `csrc/kcd/lggpu_kcd_launch.c:278` | see source | `const char *s = getenv("LGGPU_KCD_FENCE");` |
| `LGGPU_KCD_FENCE_WORD` | `csrc/kcd/lggpu_kcd_launch.c:357` | see source | `const char *e = getenv("LGGPU_KCD_FENCE_WORD");` |
| `LGGPU_KCD_FULL_KARG_ZERO` | `csrc/kcd/lggpu_kcd_launch.c:670` | see source | `getenv("LGGPU_KCD_FULL_KARG_ZERO") == NULL;` |
| `LGGPU_KCD_KARG_DUMP` | `csrc/kcd/lggpu_kcd_launch.c:395` | see source | `const char *env = getenv("LGGPU_KCD_KARG_DUMP");` |
| `LGGPU_KCD_KARG_SRC_DUMP` | `csrc/kcd/lggpu_kcd_launch.c:693` | see source | `if (getenv("LGGPU_KCD_KARG_SRC_DUMP")) {` |
| `LGGPU_KCD_PACKET_DUMP` | `csrc/kcd/lggpu_kcd_launch.c:855` | see source | `if (getenv("LGGPU_KCD_PACKET_DUMP")) {` |
| `LGGPU_KCD_POLL_US` | `csrc/kcd/lggpu_kcd_launch.c:107` | see source | `const char *s = getenv("LGGPU_KCD_POLL_US");` |
| `LGGPU_KCD_PROFILE` | `csrc/kcd/lggpu_kcd_launch.c:977` | see source | `if (getenv("LGGPU_KCD_PROFILE")) {` |
| `LGGPU_KCD_SPEC_DUMP` | `csrc/kcd/lggpu_kcd_launch.c:656` | see source | `if (getenv("LGGPU_KCD_SPEC_DUMP")) {` |
| `LGGPU_KCD_SPIN_US` | `csrc/kcd/lggpu_kcd_launch.c:429` | see source | `const char *env_s = getenv("LGGPU_KCD_SPIN_US");` |
| `LGGPU_KCD_WITNESS` | `csrc/kcd/lggpu_debug.h:53` | off (set `=1` to enable) | `const char *value = getenv("LGGPU_KCD_WITNESS");` |
| `LGGPU_KCD_WITNESS_ALL` | `csrc/kcd/lggpu_kcd_launch.c:746` | see source | `if (getenv("LGGPU_KCD_WITNESS_ALL") || !karg_have || argument_hash != karg_last) {` |
| `LGGPU_SM_PUBLISH` | `csrc/kcd/lggpu_kcd_launch.c:620` | see source | `if (getenv("LGGPU_SM_PUBLISH")) {` |

## Legacy ONNX Runtime names (16)

These still work but are not part of the stable surface.

| variable | read at | default | first read |
|---|---|---|---|
| `ORT_LGGPU_KCD_ALLOW_2D` | `csrc/kcd/lggpu_kcd_launch.c:641` | see source | `const char *allow2d = getenv("ORT_LGGPU_KCD_ALLOW_2D");` |
| `ORT_LGGPU_KCD_CFG30` | `csrc/kcd/lggpu_kcd.c:794` | see source | `if (const char* c30 = getenv("ORT_LGGPU_KCD_CFG30"); c30 != NULL && c30[0] != '\0')` |
| `ORT_LGGPU_KCD_CFG34` | `csrc/kcd/lggpu_kcd.c:796` | see source | `if (const char* c34 = getenv("ORT_LGGPU_KCD_CFG34"); c34 != NULL && c34[0] != '\0')` |
| `ORT_LGGPU_KCD_DESC_FLAGS` | `csrc/kcd/lggpu_kcd_launch.c:813` | see source | `if (const char* df = getenv("ORT_LGGPU_KCD_DESC_FLAGS"); df != NULL && df[0] != '\0')` |
| `ORT_LGGPU_KCD_DUMP_STREAM` | `csrc/kcd/lggpu_kcd.c:679` | see source | `if (getenv("ORT_LGGPU_KCD_DUMP_STREAM") != NULL) {` |
| `ORT_LGGPU_KCD_KOBJ_KARG` | `csrc/kcd/lggpu_kcd_launch.c:800` | see source | `di.kernel_obj_va = getenv("ORT_LGGPU_KCD_KOBJ_KARG") != NULL ? KARG_VA : kd_va_slot(g_karg_slot);` |
| `ORT_LGGPU_KCD_PREBUILT_KD` | `csrc/kcd/lggpu_kcd.c:804` | see source | `const char* prebuilt = getenv("ORT_LGGPU_KCD_PREBUILT_KD");` |
| `ORT_LGGPU_KCD_RAW_PACKET` | `csrc/kcd/lggpu_kcd.c:756` | see source | `if (const char* rp = getenv("ORT_LGGPU_KCD_RAW_PACKET"); rp != NULL && rp[0] != '\0') {` |
| `ORT_LGGPU_KCD_STREAM_VENDOR` | `csrc/kcd/lggpu_kcd.c:641` | see source | `if (getenv("ORT_LGGPU_KCD_STREAM_VENDOR") != NULL) {` |
| `ORT_LGGPU_KCD_W04` | `csrc/kcd/lggpu_kcd_launch.c:841` | table entry | `{0x04, "ORT_LGGPU_KCD_W04"}, {0x14, "ORT_LGGPU_KCD_W14"},` |
| `ORT_LGGPU_KCD_W14` | `csrc/kcd/lggpu_kcd_launch.c:841` | table entry | `{0x04, "ORT_LGGPU_KCD_W04"}, {0x14, "ORT_LGGPU_KCD_W14"},` |
| `ORT_LGGPU_KCD_W24` | `csrc/kcd/lggpu_kcd_launch.c:842` | table entry | `{0x24, "ORT_LGGPU_KCD_W24"}, {0x28, "ORT_LGGPU_KCD_W28"},` |
| `ORT_LGGPU_KCD_W28` | `csrc/kcd/lggpu_kcd_launch.c:842` | table entry | `{0x24, "ORT_LGGPU_KCD_W24"}, {0x28, "ORT_LGGPU_KCD_W28"},` |
| `ORT_LGGPU_KCD_W2C` | `csrc/kcd/lggpu_kcd_launch.c:843` | table entry | `{0x2c, "ORT_LGGPU_KCD_W2C"},` |
| `ORT_LGGPU_KCD_WAVES_PER_GROUP` | `csrc/kcd/lggpu_kcd.c:784` | see source | `if (const char* w = getenv("ORT_LGGPU_KCD_WAVES_PER_GROUP"); w != NULL && w[0] != '\0') {` |
| `ORT_LGGPU_KCD_ZERO_SM` | `csrc/kcd/lggpu_kcd_launch.c:788` | see source | `if (!s->skip_sm_zero && getenv("ORT_LGGPU_KCD_ZERO_SM") == NULL)` |

## Risk notes

* `LGGPU_KCD_ASYNC`, `LGGPU_KCD_FENCE*`, `LGGPU_KCD_ARM_VALUE` and the
  `ORT_LGGPU_KCD_*` geometry switches change how a dispatch is submitted or how
  completion is detected.  A wrong value can hang the queue or make a healthy
  board look wedged; the gate does not set any of them.
* `LGGPU_TORCH_GEMV`, `LGGPU_TORCH_GEMV_U4`, `LGGPU_TORCH_PREFILL_MMA`,
  `LGGPU_TORCH_DX_MMA`, `LGGPU_TORCH_CONV_MMA` select kernels; they are the ones
  the correctness gate exercises by default.
* The `*_IMAGE` / `LGGPU_KERNEL_DIR` switches point at `.lgb` files; a missing
  file makes the operator fall back or fail loudly depending on the path.
