if(CMAKE_SYSTEM_NAME MATCHES "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^loongarch")
  message("-- <FindLASX>")

  set(VECTORIZATION_CODE "
    #include <lasxintrin.h>
    using vfloat32 = float __attribute__ ((vector_size (32)));
    static vfloat32 vfma_ext(vfloat32 a, vfloat32 b, vfloat32 c) {
      return reinterpret_cast<vfloat32>(
        __lasx_xvfmadd_s(reinterpret_cast<__m256>(a),
                         reinterpret_cast<__m256>(b),
                         reinterpret_cast<__m256>(c)));
    }
    int main(){
        vfloat32 a = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};
        vfloat32 b = {2.f, 2.f, 2.f, 2.f, 2.f, 2.f, 2.f, 2.f};
        vfloat32 c = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        vfloat32 hf = vfma_ext(a, b, c);
        int ret = (int)(hf[0] + hf[7]);
        return (ret == 19) ? 0 : -1;
    }
   ")

  set(ARCH_SIMD_TEST_FLAGS " -mlasx")
  set(CMAKE_REQUIRED_FLAGS_SAVE ${CMAKE_REQUIRED_FLAGS})
  set(CMAKE_REQUIRED_FLAGS "${ARCH_SIMD_TEST_FLAGS}")
  # Do compilation check instead of runtime check
  # in case it is compiled on older hardware
  # or crosscompiled
  check_cxx_source_compiles("${VECTORIZATION_CODE}" COMPILE_OUT_LASX)
  set(CMAKE_REQUIRED_FLAGS ${CMAKE_REQUIRED_FLAGS_SAVE})
  if(COMPILE_OUT_LASX)
    message("-- LASX flags were set.")
    set(CXX_LASX_FOUND TRUE)
    set(CXX_LASX_FLAGS "${ARCH_SIMD_TEST_FLAGS}")
  else()
    message("-- LASX flags were NOT set.")
  endif()
  message("-- </FindLASX>")

endif()
