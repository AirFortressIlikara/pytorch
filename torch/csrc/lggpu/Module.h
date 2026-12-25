// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <torch/csrc/utils/pybind.h>

namespace torch::lggpu {

// Adds torch._C._lggpu and installs the LG200 kernel handlers.  Called from
// torch/csrc/Module.cpp when USE_LGGPU is on, so importing torch is enough to
// make the device usable -- the same contract torch.cuda has.
TORCH_PYTHON_API void initLggpuBindings(PyObject* module);

} // namespace torch::lggpu
