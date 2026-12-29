#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace dxvk { namespace tf2 {
  // Capture + symbolicate the current call stack (Windows-only). Returns
  // a formatted multi-line string suitable for logging. Skips the top
  // `framesToSkip` frames (to hide the helper itself). Result is cached
  // by stack-fingerprint hash so repeat sites emit once; subsequent
  // calls with the same fingerprint return a short summary. Safe to
  // call from any thread — internally serializes around dbghelp.
  std::string captureBoneStackTrace(uint32_t framesToSkip = 1);
}}
