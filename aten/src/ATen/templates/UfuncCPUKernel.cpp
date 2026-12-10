#define TORCH_ASSERT_NO_OPERATORS

#include <ATen/native/ufunc/${name}.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/TensorIterator.h>
#include <ATen/native/cpu/Loops.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/Dispatch.h>
#include <c10/core/Scalar.h>

#if defined(CPU_CAPABILITY_LSX)
#include <ATen/Parallel.h>
#include <ATen/native/cpu/LsxOps.h>
#endif

namespace at {
namespace native {
${native_definitions}
}} // namespace at::native
