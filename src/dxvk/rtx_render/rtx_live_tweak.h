/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

#include <string>
#include <utility>
#include <vector>
#include <windows.h>

#include "rtx_option.h"

namespace dxvk {

  class RtxOptionLayer;

  /**
   * \brief Live tweak layer
   *
   * Owns a top-priority, file-backed RtxOption layer whose config file is re-read
   * whenever it changes on disk. Any rtx.* option written into that file takes
   * effect on the next frame, so values can be retuned while the game is running
   * rather than restarting to change a setting.
   *
   * Priority: the layer sits at kRtxOptionLayerLiveTweakKey, which shares the
   * maximum priority with "Quality Presets" and wins the alphabetical tie-break,
   * so a value written here overrides every other layer, user.conf included.
   * See the comment on that key for why the tie-break resolves that way.
   *
   * Change detection uses a directory change-notification handle rather than
   * stat()ing the file every frame. rtx_option.cpp records that per-frame file
   * I/O on this code path stalled the loading screen, so the steady-state cost
   * here is one zero-timeout wait on a kernel object and no file I/O at all
   * until the watched directory actually changes.
   *
   * Feedback: once a reload has been applied, a companion "<configPath>.status"
   * file is written reporting the requested and the resolved value of every
   * option in the config. A requested value that did not survive to the resolved
   * value is reported there, which is what catches a layer-priority error or a
   * misspelled option name instead of leaving it to be inferred from the render.
   */
  class LiveTweak {
  public:
    static LiveTweak& get();

    LiveTweak(const LiveTweak&) = delete;
    LiveTweak(LiveTweak&&) noexcept = delete;
    LiveTweak& operator=(const LiveTweak&) = delete;
    LiveTweak& operator=(LiveTweak&&) noexcept = delete;

    /**
     * \brief Per-frame update
     *
     * Polls for config file changes and stages them onto the live layer. Must be
     * called on the dxvk-cs thread immediately before
     * RtxOptionManager::applyPendingValues, so that a staged reload is applied
     * in the same frame the change is detected.
     */
    void update();

    RTX_OPTION_ENV("rtx.liveTweak", bool, enable, true, "RTX_LIVE_TWEAK",
      "Watch the live tweak config file and apply rtx.* option changes from it while the game is running.");
    RTX_OPTION("rtx.liveTweak", std::string, configPath, "rtx-remix/live.conf",
      "Path to the live tweak config file. A relative path resolves against the working directory. The absolute path actually used is logged once at startup.");
    RTX_OPTION("rtx.liveTweak", int, settleFrames, 2,
      "Frames to wait after a change notification before reading the config, so a partially written file is not parsed.");
    RTX_OPTION("rtx.liveTweak", bool, writeStatusFile, true,
      "Write a '<configPath>.status' file after each reload, reporting requested against resolved values.");
    RTX_OPTION("rtx.liveTweak", int, screenshot, 0,
      "Takes a screenshot into '<exe-dir>/Screenshots' each time this value changes, so one can be requested from the live tweak config.");
    RTX_OPTION("rtx.liveTweak", std::string, consoleCommand, "",
      "Each time this value changes, the game runs it as a console command, such as 'map sp_tday'. Results: [ConsoleCommand] in remix-dxvk.log.");
    RTX_OPTION("rtx.liveTweak", int, recycleState, 0,
      "Each time this value changes, drains every thread and the GPU after the next present, then destroys the reloadable per-draw state so the next frame rebuilds it. This is the step a live C++ patch that changes data layouts has to run around; see D3D11SwapChain::RecycleReloadableState. Results: [StateRecycle] in remix-dxvk.log.");
    RTX_OPTION("rtx.liveTweak", int, patchCode, 0,
      "Each time this value changes, compiles the C++ files modified since the game started and patches them into the running game. Needs a build with Live++ support, see d3d11_livepp.h. Results, compile errors included: [LiveCode] in remix-dxvk.log.");
    RTX_OPTION("rtx.liveTweak", int, patchApproved, 0,
      "A compiled patch is applied once this equals rtx.liveTweak.patchCode. scripts-common/live_patch.py sets it after checking the compiled files for changes that Live++ cannot apply.");

  private:
    LiveTweak() = default;
    ~LiveTweak();

    // Resolves the configured path and opens the directory watch. Returns false
    // if the feature could not be brought up, in which case it has already
    // disabled itself and logged the reason.
    bool ensureInitialized();
    void closeWatch();

    // Logs once and latches the feature off for the rest of the process. Used
    // for the cases where retrying every frame would only repeat the failure.
    void disableWithReason(const char* what);

    // Tombstone, 2026-12-19. This class briefly gated its logging and its
    // status file on !RtxOptionManager::suppressCallbacksForThisDll(), on the
    // reading that the flag identifies a satellite DLL which should not report.
    // It does not. This fork links libdxvk.a statically into d3d11.dll, so
    // there is one DLL and one copy of the flag, and d3d11_main.cpp calls
    // RtxOptions::Create(false), which latches it true for the lifetime of the
    // process. The gate was therefore always closed: the layer loaded and
    // applied correctly but never logged a line or wrote a status file, which
    // looked exactly like the per-frame hook never running. Report
    // unconditionally - there is only ever one instance driving the watch,
    // because only the renderer calls injectRTX.

    // Re-reads the config file and stages it onto the layer.
    void reload();

    // Drops every value this layer contributed, for when the config is deleted
    // or emptied. Caller must hold RtxOptionImpl::getUpdateMutex().
    void clearLayerValues();

    // Writes the status file. Called on the frame after a reload, so that the
    // resolved values it reports are post-apply.
    void writeStatus();

    RtxOptionLayer* m_layer = nullptr;
    HANDLE m_watchHandle = INVALID_HANDLE_VALUE;

    std::string m_resolvedPath;     // absolute path actually used
    std::wstring m_resolvedPathW;
    std::wstring m_watchDirW;

    bool m_initialized = false;
    bool m_disabled = false;
    bool m_loggedDisabledByOption = false;

    int m_settleCountdown = 0;
    uint64_t m_frame = 0;

    // Stamp of the config as last parsed. Directory notifications fire for any
    // file in the directory, so an unrelated write must not cause a reparse.
    uint64_t m_lastWriteTime = 0;
    uint64_t m_lastSize = 0;
    bool m_haveStamp = false;

    // Set when a reload has been staged but is not yet reflected in resolved
    // values.
    bool m_statusPending = false;
    uint64_t m_reloadFrame = 0;
    uint32_t m_reloadCount = 0;
    std::vector<std::pair<std::string, std::string>> m_requested;
  };

}
