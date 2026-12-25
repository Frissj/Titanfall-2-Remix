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
#include "rtx_live_tweak.h"
#include "rtx_live_state.h"

#include "rtx_option_constants.h"
#include "rtx_option_layer.h"
#include "rtx_option_manager.h"

#include "../util/log/log.h"
#include "../util/util_string.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <system_error>
#include <unordered_map>

namespace dxvk {

  namespace livestate {

    struct ThreadSlots {
      std::unordered_map<std::string, ThreadSlot> slots;

      void clear() {
        for (auto& kv : slots)
          kv.second.destroy(kv.second.value);
        slots.clear();
      }
      ~ThreadSlots() { clear(); }
    };
    static thread_local ThreadSlots s_threadSlots;

    ThreadSlot& threadSlot(const char* name) { return s_threadSlots.slots[name]; }
    void clearThreadSlots() { s_threadSlots.clear(); }

  }

  namespace {

    std::string trimmed(const std::string& value) {
      const auto begin = value.find_first_not_of(" \t\r\n");
      if (begin == std::string::npos) {
        return std::string();
      }
      const auto end = value.find_last_not_of(" \t\r\n");
      return value.substr(begin, end - begin + 1);
    }

    std::string lowered(std::string value) {
      std::transform(value.begin(), value.end(), value.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
      return value;
    }

    // Parses a value as a double, requiring the whole string to be consumed.
    bool asNumber(const std::string& value, double& out) {
      if (value.empty()) {
        return false;
      }
      char* end = nullptr;
      const double parsed = std::strtod(value.c_str(), &end);
      if (end == value.c_str() || end == nullptr || *end != '\0') {
        return false;
      }
      out = parsed;
      return true;
    }

    bool asBoolean(const std::string& value, bool& out) {
      const std::string v = lowered(value);
      if (v == "true" || v == "yes" || v == "1") {
        out = true;
        return true;
      }
      if (v == "false" || v == "no" || v == "0") {
        out = false;
        return true;
      }
      return false;
    }

    // Compares a value as written in the config against a value as formatted by
    // RtxOptionImpl. These are produced by different code paths, so an exact
    // string compare reports spurious mismatches ("1.5" against "1.500000",
    // "true" against "True"). Numbers and booleans are therefore compared by
    // value, and everything else case-insensitively after trimming.
    bool valuesLookEqual(const std::string& requested, const std::string& resolved) {
      const std::string a = trimmed(requested);
      const std::string b = trimmed(resolved);

      if (lowered(a) == lowered(b)) {
        return true;
      }

      bool boolA = false;
      bool boolB = false;
      if (asBoolean(a, boolA) && asBoolean(b, boolB)) {
        return boolA == boolB;
      }

      double numA = 0.0;
      double numB = 0.0;
      if (asNumber(a, numA) && asNumber(b, numB)) {
        const double scale = std::max({ 1.0, std::abs(numA), std::abs(numB) });
        return std::abs(numA - numB) <= 1e-5 * scale;
      }

      // Vector types are formatted as comma or space separated components;
      // compare them component-wise so formatting differences do not register
      // as a failed tweak.
      auto split = [](const std::string& value) {
        std::vector<std::string> parts;
        std::string current;
        for (const char c : value) {
          if (c == ',' || c == ' ' || c == '\t') {
            if (!current.empty()) {
              parts.push_back(current);
              current.clear();
            }
          } else {
            current.push_back(c);
          }
        }
        if (!current.empty()) {
          parts.push_back(current);
        }
        return parts;
      };

      const std::vector<std::string> partsA = split(a);
      const std::vector<std::string> partsB = split(b);
      if (partsA.size() < 2 || partsA.size() != partsB.size()) {
        return false;
      }

      for (size_t i = 0; i < partsA.size(); ++i) {
        double componentA = 0.0;
        double componentB = 0.0;
        if (!asNumber(partsA[i], componentA) || !asNumber(partsB[i], componentB)) {
          return false;
        }
        const double scale = std::max({ 1.0, std::abs(componentA), std::abs(componentB) });
        if (std::abs(componentA - componentB) > 1e-5 * scale) {
          return false;
        }
      }

      return true;
    }

    // Reads size and last-write time without opening the file, so an unrelated
    // write in the watched directory costs one metadata query rather than a
    // parse of the config.
    bool readFileStamp(const std::wstring& path, uint64_t& writeTime, uint64_t& size) {
      WIN32_FILE_ATTRIBUTE_DATA attributes {};
      if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &attributes)) {
        return false;
      }

      writeTime = (static_cast<uint64_t>(attributes.ftLastWriteTime.dwHighDateTime) << 32)
                | static_cast<uint64_t>(attributes.ftLastWriteTime.dwLowDateTime);
      size = (static_cast<uint64_t>(attributes.nFileSizeHigh) << 32)
           | static_cast<uint64_t>(attributes.nFileSizeLow);
      return true;
    }

  }

  LiveTweak& LiveTweak::get() {
    static LiveTweak instance;
    return instance;
  }

  LiveTweak::~LiveTweak() {
    closeWatch();
  }

  void LiveTweak::closeWatch() {
    if (m_watchHandle != INVALID_HANDLE_VALUE) {
      FindCloseChangeNotification(m_watchHandle);
      m_watchHandle = INVALID_HANDLE_VALUE;
    }
  }

  void LiveTweak::disableWithReason(const char* what) {
    m_disabled = true;
    closeWatch();
    Logger::warn(str::format("[LiveTweak] disabled: ", what,
                             " (GetLastError=", GetLastError(), ")"));
  }

  bool LiveTweak::ensureInitialized() {
    if (m_initialized) {
      return true;
    }

    // Resolve the configured path against the working directory, so the path
    // written to the log is the one to actually put a file at.
    std::error_code ec;
    const std::filesystem::path configured { configPath() };
    const std::filesystem::path absolute = std::filesystem::absolute(configured, ec);
    if (ec) {
      disableWithReason("could not resolve the config path to an absolute path");
      return false;
    }

    const std::filesystem::path directory = absolute.parent_path();
    if (directory.empty()) {
      disableWithReason("the config path has no parent directory to watch");
      return false;
    }

    // Create the directory if it is absent, so the feature works without the
    // user having to make it by hand before the first run.
    if (!std::filesystem::exists(directory, ec)) {
      std::filesystem::create_directories(directory, ec);
      if (ec) {
        disableWithReason("could not create the directory holding the config");
        return false;
      }
    }

    // .string() rather than .u8string(): the latter changes return type between
    // C++17 and C++20, and this path is handed to narrow-string consumers below.
    m_resolvedPath = absolute.string();
    m_resolvedPathW = absolute.wstring();
    m_watchDirW = directory.wstring();

    // FILE_NOTIFY_CHANGE_FILE_NAME is needed alongside LAST_WRITE because many
    // editors save by writing a temporary file and renaming it over the target,
    // which produces no write notification for the target itself.
    m_watchHandle = FindFirstChangeNotificationW(
      m_watchDirW.c_str(), FALSE,
      FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_SIZE);

    if (m_watchHandle == INVALID_HANDLE_VALUE) {
      disableWithReason("could not watch the directory holding the config");
      return false;
    }

    // acquireLayer loads the config file if it is already present, so the
    // initial contents need no separate read here. Guarded because toggling
    // rtx.liveTweak.enable re-runs this, and acquiring twice would take a
    // second reference to a layer that is never released.
    if (m_layer == nullptr) {
      m_layer = RtxOptionManager::acquireLayer(
        m_resolvedPath, kRtxOptionLayerLiveTweakKey,
        1.0f, 0.1f, /* isSystemLayer */ true, /* config */ nullptr);
    }

    if (m_layer == nullptr) {
      disableWithReason("could not acquire the live tweak option layer");
      return false;
    }

    m_haveStamp = readFileStamp(m_resolvedPathW, m_lastWriteTime, m_lastSize);

    // Record whatever the layer already holds and request a status write, so
    // the very first status file confirms the watch is running and names the
    // path, whether or not a config file exists yet.
    m_requested.clear();
    for (const auto& [name, value] : m_layer->getConfig().getOptions()) {
      m_requested.emplace_back(name, value);
    }
    m_statusPending = true;
    m_reloadFrame = m_frame;

    Logger::info(str::format("[LiveTweak] watching \"", m_resolvedPath, "\" (",
                             m_requested.size(), " option(s) at startup). Status is written to \"",
                             m_resolvedPath, ".status\"."));

    m_initialized = true;
    return true;
  }

  void LiveTweak::clearLayerValues() {
    // Removing the layer's values cannot go through setConfig + markDirty.
    // RtxOptionLayer::applyPendingChanges only ever calls applyToAllOptions for
    // an enabled layer, and that function returns immediately when the layer is
    // not "valid" - which RtxOptionLayer::isValid defines as the config holding
    // at least one option. An emptied config is therefore never applied, and the
    // values from the previous config would stay in effect indefinitely with no
    // file left on disk to explain them.
    //
    // removeFromAllOptions drops this layer's value from every option and marks
    // each affected option dirty via disableLayerValue, so the next
    // applyPendingValues re-resolves them down to whatever layer was underneath.
    // Caller holds RtxOptionImpl::getUpdateMutex().
    m_layer->removeFromAllOptions();
  }

  void LiveTweak::reload() {
    uint64_t writeTime = 0;
    uint64_t size = 0;
    const bool exists = readFileStamp(m_resolvedPathW, writeTime, size);

    if (!exists) {
      // The config was removed. Drop the layer's values so that tweaks stop
      // applying rather than being stuck at their last value with no file to
      // explain them.
      if (m_haveStamp) {
        {
          std::unique_lock<std::mutex> lock(RtxOptionImpl::getUpdateMutex());
          m_layer->setConfig(Config());
          clearLayerValues();
        }

        m_haveStamp = false;
        m_requested.clear();
        m_statusPending = true;
        m_reloadFrame = m_frame;
        ++m_reloadCount;

        Logger::info("[LiveTweak] config removed, live tweak values cleared.");
      }
      return;
    }

    // Directory notifications fire for every file in the directory, including
    // the status file this class writes itself. Without this check that write
    // would notify us and cause an endless reparse.
    if (m_haveStamp && writeTime == m_lastWriteTime && size == m_lastSize) {
      return;
    }

    Config config = Config::getOptionLayerConfig(m_resolvedPath);

    m_requested.clear();
    for (const auto& [name, value] : config.getOptions()) {
      m_requested.emplace_back(name, value);
    }

    {
      std::unique_lock<std::mutex> lock(RtxOptionImpl::getUpdateMutex());
      m_layer->setConfig(config);

      // applyToAllOptions only inserts the options the config names, so a line
      // deleted while others remain would keep its old value. Drop everything
      // first; both steps land in the same applyPendingValues, so an option that
      // is still listed never resolves to the layer underneath.
      clearLayerValues();

      // With every line commented out there is nothing to insert, and the removal
      // above is already the whole reload.
      if (!config.getOptions().empty()) {
        m_layer->markDirty();
      }
    }

    m_lastWriteTime = writeTime;
    m_lastSize = size;
    m_haveStamp = true;
    m_statusPending = true;
    m_reloadFrame = m_frame;
    ++m_reloadCount;

    Logger::info(str::format("[LiveTweak] reloaded \"", m_resolvedPath, "\": ",
                             m_requested.size(), " option(s)."));
  }

  void LiveTweak::writeStatus() {
    m_statusPending = false;

    if (!writeStatusFile()) {
      return;
    }

    size_t ok = 0;
    size_t unknown = 0;
    size_t differs = 0;
    std::ostringstream rows;

    {
      std::unique_lock<std::mutex> lock(RtxOptionImpl::getUpdateMutex());

      // The global option map is keyed by hash, so build a name lookup. This
      // runs only on a reload, not per frame.
      const auto options = RtxOptionImpl::getGlobalOptionMap();
      std::unordered_map<std::string, RtxOptionImpl*> byName;
      byName.reserve(options->size());
      for (const auto& [hash, option] : *options) {
        if (option != nullptr) {
          byName.emplace(option->getFullName(), option);
        }
      }

      std::sort(m_requested.begin(), m_requested.end());

      for (const auto& [name, requested] : m_requested) {
        const auto it = byName.find(name);
        if (it == byName.end()) {
          ++unknown;
          rows << name << " requested=" << requested << " result=UNKNOWN-OPTION\n";
          continue;
        }

        const std::string resolved = it->second->getResolvedValueAsString();
        if (valuesLookEqual(requested, resolved)) {
          ++ok;
          rows << name << " requested=" << requested << " resolved=" << resolved << " result=ok\n";
        } else {
          ++differs;
          rows << name << " requested=" << requested << " resolved=" << resolved << " result=DIFFERS\n";
        }
      }
    }

    const std::string statusPath = m_resolvedPath + ".status";
    // Opened through the wide path so a non-ASCII install directory still works.
    std::ofstream file(std::filesystem::path(m_resolvedPathW + L".status"), std::ios::trunc);
    if (!file.is_open()) {
      Logger::warn(str::format("[LiveTweak] could not write the status file \"", statusPath, "\"."));
      return;
    }

    file << "# Remix live tweak status\n"
         << "# 'resolved' is the value in effect after the reload was applied.\n"
         << "# result=DIFFERS means the request did not reach the option: either a higher\n"
         << "# priority layer overrode it, or the value was clamped or rejected.\n"
         << "# result=UNKNOWN-OPTION means no rtx option goes by that name.\n"
         << "config=" << m_resolvedPath << "\n"
         << "frame=" << m_frame << "\n"
         << "reloadedAtFrame=" << m_reloadFrame << "\n"
         << "reloadCount=" << m_reloadCount << "\n"
         << "requested=" << m_requested.size() << "\n"
         << "ok=" << ok << "\n"
         << "differs=" << differs << "\n"
         << "unknown=" << unknown << "\n"
         << "---\n"
         << rows.str();

    if (differs != 0 || unknown != 0) {
      Logger::warn(str::format("[LiveTweak] ", differs, " option(s) did not take effect and ",
                               unknown, " were not recognised. See \"", statusPath, "\"."));
    }
  }

  void LiveTweak::update() {
    ++m_frame;

    if (m_disabled) {
      return;
    }

    if (!enable()) {
      // Logged once so that "turned off" is distinguishable from "the per-frame
      // hook is not running at all". Those two look identical from the log
      // otherwise, which cost a build to tell apart once already.
      if (!m_loggedDisabledByOption) {
        m_loggedDisabledByOption = true;
        Logger::info("[LiveTweak] rtx.liveTweak.enable is false; not watching for config changes.");
      }

      // Leave any already-applied values in place; clearing them on disable
      // would be a surprising second effect of turning the watch off.
      closeWatch();
      m_initialized = false;
      return;
    }

    if (!ensureInitialized()) {
      return;
    }

    // A status write is deferred by one frame so that the resolved values it
    // reports are the ones applyPendingValues produced from the staged reload.
    if (m_statusPending && m_frame > m_reloadFrame) {
      writeStatus();
    }

    if (WaitForSingleObject(m_watchHandle, 0) == WAIT_OBJECT_0) {
      // Re-arm before reading: a write that lands between the read and the
      // re-arm would otherwise be missed.
      if (!FindNextChangeNotification(m_watchHandle)) {
        disableWithReason("could not re-arm the directory change notification");
        return;
      }

      m_settleCountdown = std::max(1, settleFrames());
    }

    if (m_settleCountdown > 0 && --m_settleCountdown == 0) {
      reload();
    }
  }

}
