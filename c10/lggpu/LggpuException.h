// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Ilikara <3435193369@qq.com>
#pragma once

#include <c10/util/Exception.h>

#include <cstring>

namespace c10::lggpu {

// The KCD layer never throws: it returns 0 or a negative errno.  This turns one
// into a c10::Error carrying the strerror text, so a failed ioctl says which
// ioctl it was instead of surfacing as a bare -22.
//
// Use it only where failure has to be fatal.  The pool's init path and the
// launch paths deliberately degrade instead (host malloc fallback, "return
// false"), and must keep doing so.
#define C10_LGGPU_CHECK(EXPR, WHAT)                                  \
  do {                                                               \
    const int _lggpu_rc = (EXPR);                                    \
    if (_lggpu_rc != 0) {                                            \
      const int _lggpu_err = _lggpu_rc < 0 ? -_lggpu_rc : _lggpu_rc; \
      TORCH_CHECK(                                                   \
          false,                                                     \
          "lggpu: ",                                                 \
          WHAT,                                                      \
          " failed: ",                                               \
          std::strerror(_lggpu_err),                                 \
          " (rc=",                                                   \
          _lggpu_rc,                                                 \
          ")");                                                      \
    }                                                                \
  } while (0)

} // namespace c10::lggpu
