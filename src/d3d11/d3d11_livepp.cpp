#include "d3d11_livepp.h"

#ifdef REMIX_LIVEPP_PATH

#include <windows.h>

#include <algorithm>
#include <string>

#include "../util/log/log.h"
#include "../util/util_string.h"

#pragma warning(push, 0)
#include "LPP_API_x64_CPP.h"
#pragma warning(pop)

namespace dxvk::livepp {

  static lpp::LppSynchronizedAgent g_agent = {};
  static bool g_valid = false;

  // The broker window is the only other place these appear, and the log is what
  // gets read. All of them run on a Live++ thread.
  static void onConnection(void*, lpp::LppConnectionStatus status) {
    Logger::warn(str::format("[LiveCode] connection ",
      (status == lpp::LPP_CONNECTION_STATUS_SUCCESS ? "ok" : "FAILED"),
      " status=", uint32_t(status)));
  }

  static void onCompileStart(lpp::LppCompileStartHookId, const wchar_t* const, const wchar_t* const source) {
    Logger::warn(str::format("[LiveCode] compiling ", str::fromws(source)));
  }

  static void onCompileError(lpp::LppCompileErrorHookId, const wchar_t* const, const wchar_t* const source,
                             const wchar_t* const output) {
    Logger::err(str::format("[LiveCode] COMPILE FAILED ", str::fromws(source), "\n", str::fromws(output)));
  }

  static void onCompiled(lpp::LppPostcompileHookId, const wchar_t* const, unsigned int fileCount) {
    Logger::warn(str::format("[LiveCode] compiled files=", fileCount));
  }

  static void onLinkError(lpp::LppLinkErrorHookId, const wchar_t* const, const wchar_t* const output) {
    Logger::err(str::format("[LiveCode] LINK FAILED\n", str::fromws(output)));
  }

  static void onPatched(lpp::LppHotReloadPostpatchHookId, const wchar_t* const,
                        const wchar_t* const* const files, unsigned int fileCount,
                        const wchar_t* const* const, unsigned int) {
    for (unsigned int i = 0; i < fileCount; ++i)
      Logger::warn(str::format("[LiveCode] patched ", str::fromws(files[i])));
  }

  LPP_COMPILE_START_HOOK(onCompileStart);
  LPP_COMPILE_ERROR_HOOK(onCompileError);
  LPP_POSTCOMPILE_HOOK(onCompiled);
  LPP_LINK_ERROR_HOOK(onLinkError);
  LPP_HOTRELOAD_POSTPATCH_HOOK(onPatched);

  void start() {
    lpp::LppProjectPreferences prefs = lpp::LppCreateDefaultProjectPreferences();
    prefs.compiler.removeShowIncludes = true;    // ninja's dependency flag; only noise here
    prefs.hotReload.captureToolchainEnvironmentTimeout = 60000;
    // Ours has to see a fault first (remix-crash.txt), and a modal dialog over a
    // fullscreen game is a hang.
    prefs.exceptionHandler.isEnabled = false;

    std::wstring path = REMIX_LIVEPP_PATH;
    std::replace(path.begin(), path.end(), L'/', L'\\');   // LoadLibrary wants backslashes
    g_agent = lpp::LppCreateSynchronizedAgentWithPreferences(nullptr, path.c_str(), &prefs);
    g_valid = lpp::LppIsValidSynchronizedAgent(&g_agent);
    if (!g_valid) {
      Logger::err(str::format("[LiveCode] agent not loaded, error=", uint32_t(GetLastError())));
      return;
    }
    g_agent.OnConnection(nullptr, &onConnection);
    g_agent.EnableModule(lpp::LppGetCurrentModulePath(), lpp::LPP_MODULES_OPTION_NONE, nullptr, nullptr);
    Logger::warn("[LiveCode] agent loaded");
  }

  void requestReload() {
    if (g_valid)
      g_agent.ScheduleReload();
    else
      Logger::warn("[LiveCode] reload requested but the agent is not running");
  }

  bool patchReady() {
    return g_valid && g_agent.WantsReload(lpp::LPP_RELOAD_OPTION_SYNCHRONIZE_WITH_RELOAD);
  }

  void applyPatch() {
    g_agent.Reload(lpp::LPP_RELOAD_BEHAVIOUR_WAIT_UNTIL_CHANGES_ARE_APPLIED);
  }

}

#else

namespace dxvk::livepp {
  void start() { }
  void requestReload() { }
  bool patchReady() { return false; }
  void applyPatch() { }
}

#endif
