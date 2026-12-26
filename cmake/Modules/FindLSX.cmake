IF(CMAKE_SYSTEM_NAME MATCHES "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^loongarch")
  message("-- <FindLSX>")

  SET(VECTORIZATION_CODE  "
    #include <lsxintrin.h>
    using vfloat32 = float __attribute__ ((vector_size (16)));
    static vfloat32 vfma_ext(vfloat32 a, vfloat32 b, vfloat32 c) {
      return reinterpret_cast<vfloat32>(
        __lsx_vfmadd_s(reinterpret_cast<__m128>(a),
                       reinterpret_cast<__m128>(b),
                       reinterpret_cast<__m128>(c)));
    }
    int main(){
        vfloat32 a = {1.f, 2.f, 3.f, 4.f};
        vfloat32 b = {2.f, 2.f, 2.f, 2.f};
        vfloat32 c = {0.5f, 0.5f, 0.5f, 0.5f};
        vfloat32 hf = vfma_ext(a, b, c);
        int ret = (int)(hf[0]*1000+hf[1]*100+hf[2]*10+hf[3]);
        return (ret == 2468) ? 0 : -1;
    }
   ")

  SET(ARCH_SIMD_TEST_FLAGS " -mlsx")
  SET(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
  SET(CMAKE_REQUIRED_FLAGS "${ARCH_SIMD_TEST_FLAGS}")
  # Do compilation check instead of runtime check
  # in case it is compiled on older hardware
  # or crosscompiled
  CHECK_CXX_SOURCE_COMPILES("${VECTORIZATION_CODE}"  COMPILE_OUT_LSX)
  SET(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
  if(COMPILE_OUT_LSX)
    message("-- LSX flags were set.")
    set(CXX_LSX_FOUND TRUE)
    SET(CXX_LSX_FLAGS  "${ARCH_SIMD_TEST_FLAGS}" )
  else()
    message("-- LSX flags were NOT set.")
  endif()
  message("-- </FindLSX>")

endif()
