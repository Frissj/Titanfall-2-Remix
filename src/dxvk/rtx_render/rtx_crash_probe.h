/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
*
* NV-DXVK [CrashProbe] — name the faulting site instead of guessing at it.
*
* Two crashes were recorded with NO diagnostic of any kind, both exception
* code 0xC0000409:
*   03:28:24  ucrtbase.dll  +0xa527e
*   01:28:15  tier0.dll     +0x26170   (the game's own module)
*
* 0xC0000409 is STATUS_STACK_BUFFER_OVERRUN, which Windows also uses for
* __fastfail(). That matters: __fastfail deliberately bypasses SEH and vectored
* handlers, so a VEH alone would catch nothing. The reachable paths that end in
* a CRT fast-fail are:
*
*   - an uncaught C++ exception  -> std::terminate -> abort
*   - abort() called directly    -> SIGABRT
*   - a CRT function given an invalid argument -> invalid parameter handler
*
* All three are hookable BEFORE the fast-fail, which is the whole point. A VEH
* is also installed for ordinary access violations (0xC0000005), first-chance,
* logged once, and always passing the exception on — it never changes control
* flow.
*
* Output is module+offset, resolvable against d3d11.pdb (which lives in
* Titanfall2\bin\x64_retail) via dbghelp. Symbolising in-process is avoided on
* purpose: SymFromAddr takes a loader-adjacent lock, and doing that from a
* crashing thread is a good way to hang instead of reporting.
*
* Costs nothing when nothing crashes: installation is one-shot, and no hook
* runs on the normal path.
*/
#pragma once

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>

#include <windows.h>

#include "../../util/log/log.h"
#include "../../util/util_string.h"
#include "../../util/util_error.h"

namespace dxvk::crashprobe {

  // Module+offset for each frame. Deliberately not symbolised in-process.
  inline std::string captureBacktrace(uint32_t skip = 2) {
    static constexpr DWORD kMaxFrames = 48;
    void* frames[kMaxFrames] = {};
    const USHORT n = RtlCaptureStackBackTrace(
      static_cast<DWORD>(skip), kMaxFrames, frames, nullptr);

    std::string out;
    for (USHORT i = 0; i < n; ++i) {
      HMODULE mod = nullptr;
      char name[MAX_PATH] = {};
      const char* shortName = "?";
      uintptr_t offset = reinterpret_cast<uintptr_t>(frames[i]);

      if (GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(frames[i]), &mod) && mod != nullptr) {
        if (GetModuleFileNameA(mod, name, sizeof(name) - 1) != 0) {
          const char* slash = strrchr(name, '\\');
          shortName = (slash != nullptr) ? slash + 1 : name;
        }
        offset -= reinterpret_cast<uintptr_t>(mod);
      }

      char line[MAX_PATH + 64] = {};
      std::snprintf(line, sizeof(line), "\n    #%02u %s+0x%llx",
                    static_cast<unsigned>(i), shortName,
                    static_cast<unsigned long long>(offset));
      out += line;
    }
    return out;
  }

  inline std::atomic<bool>& reported() {
    static std::atomic<bool> r { false };
    return r;
  }

  // Log at most one crash report. A second thread faulting while the first is
  // still formatting would otherwise interleave two stacks into an unreadable
  // mess, and the first one is the one that matters.
  inline void report(const char* what, const std::string& extra = std::string()) {
    bool expected = false;
    if (!reported().compare_exchange_strong(expected, true)) {
      return;
    }
    Logger::err(str::format(
      "[CrashProbe] ", what, extra,
      " tid=", static_cast<uint32_t>(GetCurrentThreadId()),
      captureBacktrace()));
    Logger::flush();
  }

  inline void onTerminate() {
    std::string detail;
    // If a C++ exception is in flight, its type/message is the single most
    // useful fact available and is lost the moment abort() runs.
    if (auto ex = std::current_exception()) {
      try {
        std::rethrow_exception(ex);
      } catch (const std::exception& e) {
        detail = std::string(" uncaught std::exception what=\"") + e.what() + "\"";
      } catch (const DxvkError& e) {
        detail = std::string(" uncaught DxvkError message=\"") + e.message() + "\"";
      } catch (...) {
        detail = " uncaught non-standard exception";
      }
    } else {
      detail = " terminate with no active exception";
    }
    report("std::terminate", detail);
    // Fall through to the previous handler / abort.
  }

  inline void onAbort(int) {
    report("SIGABRT (abort)");
  }

  inline _invalid_parameter_handler& previousInvalidParameterHandler() {
    static _invalid_parameter_handler h = nullptr;
    return h;
  }

  inline void onInvalidParameter(const wchar_t* expression, const wchar_t* function,
                                 const wchar_t* file, unsigned int line, uintptr_t reserved) {
    // The CRT's default here is __fastfail, i.e. instant death with no
    // unwinding — so this hook is the only chance to say anything at all.
    report("CRT invalid parameter");
    // Returning would make the CRT call carry on with an error code instead of
    // ending the process. Keep whatever would have happened without the probe.
    if (previousInvalidParameterHandler() != nullptr) {
      previousInvalidParameterHandler()(expression, function, file, line, reserved);
      return;
    }
    __fastfail(FAST_FAIL_INVALID_ARG);
  }

  // Opened at install, because opening a file allocates and the report below
  // may be running on a corrupt heap.
  inline HANDLE& crashFile() {
    static HANDLE h = INVALID_HANDLE_VALUE;
    return h;
  }

  // The module's own name from its export directory, or "" if it has none.
  // GetModuleFileName allocates; this only reads the mapped image.
  inline const char* moduleNameNoAlloc(const void* base) {
    const auto* image = static_cast<const uint8_t*>(base);
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(image);
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(image + dos->e_lfanew);
    const DWORD rva = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_EXPORT].VirtualAddress;
    if (rva == 0) {
      return "";
    }
    const auto* exports = reinterpret_cast<const IMAGE_EXPORT_DIRECTORY*>(image + rva);
    return exports->Name != 0 ? reinterpret_cast<const char*>(image + exports->Name) : "";
  }

  // Appends one fault to rtx-remix/logs/remix-crash.txt. NO HEAP: stack buffer,
  // snprintf of integers and strings, and a write to an already open handle.
  // Not through Logger for the same reason.
  inline void writeFaultNoAlloc(const EXCEPTION_RECORD* rec) {
    if (crashFile() == INVALID_HANDLE_VALUE) {
      return;
    }

    char buf[6144];
    int len = 0;
    const auto append = [&](const char* fmt, auto... args) {
      if (len < int(sizeof(buf)) - 1) {
        const int n = std::snprintf(buf + len, sizeof(buf) - size_t(len), fmt, args...);
        if (n > 0) {
          len = (len + n < int(sizeof(buf)) - 1) ? len + n : int(sizeof(buf)) - 1;
        }
      }
    };
    const auto appendAddress = [&](const void* address) {
      void* base = nullptr;
      if (RtlPcToFileHeader(const_cast<void*>(address), &base) != nullptr && base != nullptr) {
        append("%.64s+0x%llx (base=0x%llx)", moduleNameNoAlloc(base),
               static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(address) - reinterpret_cast<uintptr_t>(base)),
               static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base)));
      } else {
        append("<no-module> 0x%llx", static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(address)));
      }
    };

    SYSTEMTIME now;
    GetLocalTime(&now);
    append("[%02u:%02u:%02u.%03u] first-chance code=0x%08lx tid=%lu at ",
           unsigned(now.wHour), unsigned(now.wMinute), unsigned(now.wSecond), unsigned(now.wMilliseconds),
           static_cast<unsigned long>(rec->ExceptionCode), static_cast<unsigned long>(GetCurrentThreadId()));
    appendAddress(rec->ExceptionAddress);
    for (DWORD i = 0; i < rec->NumberParameters && i < 4; ++i) {
      append(" p%lu=0x%llx", static_cast<unsigned long>(i),
             static_cast<unsigned long long>(rec->ExceptionInformation[i]));
    }
    append("\r\n");

    void* frames[48] = {};
    const USHORT n = RtlCaptureStackBackTrace(1, 48, frames, nullptr);
    for (USHORT i = 0; i < n; ++i) {
      append("    #%02u ", unsigned(i));
      appendAddress(frames[i]);
      append("\r\n");
    }

    DWORD written = 0;
    WriteFile(crashFile(), buf, static_cast<DWORD>(len), &written, nullptr);
    FlushFileBuffers(crashFile());
  }

  inline LONG CALLBACK onVectoredException(EXCEPTION_POINTERS* info) {
    // Fatal codes only. First-chance handlers see a lot of ordinary
    // exceptions (C++ throws, debugger notifications) that are handled
    // perfectly well downstream; logging those would bury the real fault.
    constexpr DWORD kHeapCorruption = 0xC0000374;
    switch (info->ExceptionRecord->ExceptionCode) {
      case kHeapCorruption:
        // ntdll hands this one straight to error reporting, so the unhandled
        // exception filter never sees it. Not budgeted: it is always the end.
        writeFaultNoAlloc(info->ExceptionRecord);
        break;
      case EXCEPTION_ACCESS_VIOLATION:
      case EXCEPTION_IN_PAGE_ERROR:
      case EXCEPTION_ILLEGAL_INSTRUCTION:
      case EXCEPTION_PRIV_INSTRUCTION: {
        // Some of these are caught and handled by whoever raised them, so one
        // report is not enough to be sure of including the fatal one. Read the
        // LAST entry in the file.
        static std::atomic<uint32_t> s_count { 0 };
        if (s_count.fetch_add(1, std::memory_order_relaxed) < 64) {
          writeFaultNoAlloc(info->ExceptionRecord);
        }
        break;
      }
      default:
        break;
    }
    // Never swallow. This probe reports; it must not alter behaviour.
    return EXCEPTION_CONTINUE_SEARCH;
  }

  // faultFilePath: where first-chance faults are appended. Without it only the
  // Logger-based hooks report.
  inline void ensureInstalled(const char* faultFilePath = nullptr) {
    static std::atomic<bool> installed { false };
    bool expected = false;
    if (!installed.compare_exchange_strong(expected, true)) {
      return;
    }
    std::set_terminate(&onTerminate);
    std::signal(SIGABRT, &onAbort);
    previousInvalidParameterHandler() = _set_invalid_parameter_handler(&onInvalidParameter);
    if (faultFilePath != nullptr) {
      crashFile() = CreateFileA(faultFilePath, FILE_APPEND_DATA, FILE_SHARE_READ, nullptr,
                                OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    }
    AddVectoredExceptionHandler(1 /*first*/, &onVectoredException);
    Logger::warn(str::format("[CrashProbe] installed (terminate / SIGABRT / CRT-invalid-param / fatal exceptions). Faults go to ",
                             crashFile() != INVALID_HANDLE_VALUE ? faultFilePath : "<nowhere: no fault file>"));
  }

}
