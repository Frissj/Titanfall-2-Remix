/*
* Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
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
#include <cassert>
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>

#include "dxvk_device.h"

#include "../util/util_string.h"

#include "rtx_shader_manager.h"
#include "rtx_options.h"

namespace dxvk {
  // dxvk_raytracing.cpp
  void recompileUsedRaytracingPipelines(
    DxvkPipelineManager& pipelineManager,
    const std::vector<std::pair<Rc<DxvkShader>, Rc<DxvkShader>>>& replaced);

  namespace {
#ifdef REMIX_SHADER_LIVE_EDIT
    // Warning: These executable-related strings and paths are intentionally not configurable. By being constant expressions they may be stored in
    // a read only section of the executable's memory, protecting them from corruption or manipulation that could lead to security issues. This has
    // the downside of reducing how flexible the runtime shader recompilation system is as build-specific paths for instance will not be valid on other
    // machinies, but this should not be a huge issue as it is intended to be a local development-only feature to begin with, rather than something
    // a user would need to be able to configure. For any sort of exceptional cases, this information can be modified manually in the source code for
    // a custom build (e.g. needing to do shader debugging remotely on a machine Remix was not built on, requiring the paths be hardcoded to something else).

    constexpr auto recompileCommandPythonExecutableName{ L"python.exe" };
    constexpr auto recompileCommandArguments{ str::string_viewz(
      // Note: python.exe put here as a bit of a hack to provide Python with the argv[0] it expects from the shell. Without this Python will not interpret
      // the arguments properly (as it starts parsing arguments at argv[1] not [0]). This argv[0] is not the full path of the executable that is found,
      // but programs generally don't rely on this value being the actual path of the program so this should be fine. If it does need to be the full path
      // though, then another temporary buffer will have to be created to memcpy the found path of the Python executable and the arguments together (this
      // complexity has just been avoided unless it actually becomes a problem).
      L"python.exe " WIDEN_MACRO_LITERAL(RUNTIME_SHADER_RECOMPILATION_PYTHON_ARGUMENTS)
      L" -only \"" WIDEN_MACRO_LITERAL(RUNTIME_SHADER_RECOMPILATION_SPIRV_BINARY_OUTPUT_PATH) L"/live_shaders.txt\""
    ) };
    // Names of the loaded shaders, one per line, for -only above. A shared include reaches several hundred variants, most of
    // which are not loaded. The skipped ones stay out of date on disk, so the next build (or reload that has them loaded)
    // compiles them.
    constexpr auto loadedShaderListPath{
      RUNTIME_SHADER_RECOMPILATION_SPIRV_BINARY_OUTPUT_PATH "/live_shaders.txt"
    };
    constexpr auto shaderSourcePath{
      WIDEN_MACRO_LITERAL(RUNTIME_SHADER_RECOMPILATION_SHADER_SOURCE_PATH)
    };
    constexpr auto spirvBinaryOutputPath{
      // Note: No widening needed as this is expected to be a UTF-8 string (may need the u8 prefix if the compiler does not default to UTF-8).
      RUNTIME_SHADER_RECOMPILATION_SPIRV_BINARY_OUTPUT_PATH
    };

    // A build packs only the shaders a game has loaded before (compile_shaders.py), so the first use of another one compiles
    // it here, on the thread that asked: up to a minute once, or a second or two from the shader cache. Compiling it also
    // puts it on the list of the next build.
    bool compileMissingShader(const char* name) {
      static std::mutex s_mutex;
      std::lock_guard<std::mutex> lock(s_mutex);

      const std::string listPath = std::string(spirvBinaryOutputPath) + "/missing_shader.txt";
      {
        std::ofstream list(listPath, std::ios::trunc);
        list << name << '\n';
        if (!list.flush())
          return false;   // not the computer that built this
      }
      Logger::warn(str::format("[MissingShader] ", name, " is not in the shader package, compiling it"));

      // The last -only counts. CreateProcessW may write into the command line, hence the copy.
      std::wstring command = std::wstring(recompileCommandArguments.data()) + L" -only \"" + str::tows(listPath.c_str()) + L"\"";
      STARTUPINFOW startup = { };
      startup.cb = sizeof(startup);
      PROCESS_INFORMATION process = { };
      if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &startup, &process)) {
        Logger::err(str::format("[MissingShader] python did not start, error ", GetLastError()));
        return false;
      }
      WaitForSingleObject(process.hProcess, INFINITE);
      DWORD exitCode = 1;
      GetExitCodeProcess(process.hProcess, &exitCode);
      CloseHandle(process.hThread);
      CloseHandle(process.hProcess);
      Logger::warn(str::format("[MissingShader] ", name, exitCode == 0 ? " compiled" : " FAILED to compile"));
      return exitCode == 0;
    }
#endif
  }

  ShaderManager* ShaderManager::s_instance = nullptr;

  ShaderManager::ShaderManager() :
#ifdef REMIX_SHADER_LIVE_EDIT
    m_recompileShadersOnLaunch{ RtxOptions::Shader::recompileOnLaunch() },
#endif
    m_device{ nullptr } {
#if defined(RTX_USE_PACKAGED_SHADERS)
    if (!m_shaderPackage.init()) {
      Logger::err("Fatal: shader package initialization failed.");
    }
#endif
  }

  ShaderManager::~ShaderManager() {
#ifdef REMIX_SHADER_LIVE_EDIT
    // Free resources for runtime shader recompilation

    freeShaderChangeNotification();

    if (getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation) {
      terminateSpirVRecompilation();
    }
#endif
  }

  SpirvCodeBuffer ShaderManager::getSpirvCode(const char* name, size_t codeSize, const uint32_t* staticCode) {
#if !defined(RTX_USE_PACKAGED_SHADERS)
    return SpirvCodeBuffer(uint32_t(codeSize / sizeof(uint32_t)), staticCode);
#else
    if (staticCode != nullptr) {
      return SpirvCodeBuffer(uint32_t(codeSize / sizeof(uint32_t)), staticCode);
    }

    SpirvCodeBuffer code = m_shaderPackage.getSpirvCode(name);
#ifdef REMIX_SHADER_LIVE_EDIT
    // NV-DXVK [ShaderLiveEdit]: a shader added by a live patch is newer than the package. live_patch.py compiled it to disk.
    // One that the build skipped is compiled now, which does nothing when the file on disk is up to date.
    if (code.size() == 0 && compileMissingShader(name)) {
      std::ifstream file(std::filesystem::path(spirvBinaryOutputPath) / (std::string(name) + ".spv"), std::ios::binary);
      if (file) {
        Logger::info(str::format("[ShaderLiveEdit] ", name, " is not in the shader package, using the compiled file"));
        return SpirvCodeBuffer(file);
      }
    }
#endif
    return code;
#endif
  }

  ShaderManager* ShaderManager::getInstance() {
    if (s_instance == nullptr) {
      s_instance = new ShaderManager();
    }
    return s_instance;
  }

  void ShaderManager::destroyInstance() {
    delete s_instance;
    s_instance = nullptr;
  }

#ifdef REMIX_SHADER_DEBUG_INFO_PATH
  void ShaderManager::loadDebugSpirv(ShaderInfo& info) {
    const auto filePath = std::filesystem::path{ WIDEN_MACRO_LITERAL(REMIX_SHADER_DEBUG_INFO_PATH) } / (std::string{ info.m_name } + ".spv");
    const auto spirvPath = filePath.u8string();

    std::ifstream file(filePath, std::ios::binary);

    if (!file) {
      Logger::warn(str::format("No debug info SPIR-V found, using the embedded shader: \"", spirvPath, "\""));
      return;
    }

    SpirvCodeBuffer code(file);

    if (code.size()) {
      info.m_staticCode = code;
    } else {
      Logger::warn(str::format("Shader file was empty: \"", spirvPath, "\""));
    }
  }
#endif

#ifdef REMIX_SHADER_LIVE_EDIT
  // The reload whose shaders are compiling in the background. Not a member, so that no layout changes.
  struct PendingReload {
    std::vector<std::pair<std::string, Rc<DxvkShader>>> shaders;
    std::string result;
    bool successful = false;
  };

  static PendingReload& pendingReload() {
    static PendingReload& s_pending = *new PendingReload();   // never destroyed: it must not outlive the device at exit
    return s_pending;
  }

  void ShaderManager::update() {
    // Reload shaders on launch if requested

    if (m_recompileShadersOnLaunch) {
      static bool isFirstFrame = true;

      // Skip shader reload at the start of a first frame as the render passes haven't initialized their shaders,
      // and do not request a reload if there is already a reload active
      if (!isFirstFrame && getShaderReloadPhase() == ShaderReloadPhase::Idle) {
        requestReloadShaders();

        m_recompileShadersOnLaunch = false;
      }

      isFirstFrame = false;
    }

    // Handle live edit mode

    if (!RtxOptions::Shader::useLiveEditMode()) {
      // Free the change notification as it's no longer needed

      freeShaderChangeNotification();

      m_shaderChangePending = false;
      m_shaderWatchFailed = false;
    } else if (!m_shaderWatchFailed) {
      // Note: A failure latches here rather than turning the option off. The option can be held on by a
      // higher priority layer (live.conf), which would override that and retry the failure every frame.

      bool shadersChanged{ false };

      if (!allocateShaderChangeNotification() || !checkShaderChangeNotification(shadersChanged)) {
        freeShaderChangeNotification();

        m_shaderWatchFailed = true;
      } else if (shadersChanged) {
        m_shaderChangePending = true;
      } else if (m_shaderChangePending && getShaderReloadPhase() == ShaderReloadPhase::Idle) {
        // A frame without a further notification has passed, so a multi-step save has finished

        m_shaderChangePending = false;

        requestReloadShaders();
      }
    }

    // Attempt to finalize reloading shaders asynchronously if SPIR-V recompilation is active
    // Note: This is done as the only reason this recompilation would be active during the update call like this
    // is if it was specified to be non-blocking in the request, as otherwise it would've finished entierly within
    // that call.

    if (getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation) {
      tryFinalizeReloadShaders(false);
    }

    // Switch to the reloaded shaders once the workers have built all of them. Until then the game runs on the
    // old ones: using a shader that is still compiling stops the game until it is done.

    if (getShaderReloadPhase() == ShaderReloadPhase::ShaderRecreation &&
        m_device->getCommon()->pipelineManager().remixShaderCompilationCount() == 0) {
      std::lock_guard<dxvk::mutex> shaderMapLock(m_shaderMapLock);

      for (auto& [name, shader] : pendingReload().shaders) {
        m_shaderMap.at(name).m_shader.push_back(shader);
      }
      pendingReload().shaders.clear();

      m_lastShaderReloadStatus = pendingReload().successful ? ShaderReloadStatus::Success : ShaderReloadStatus::Failure;
      m_shaderReloadPhase = ShaderReloadPhase::Idle;

      Logger::info(str::format(pendingReload().result, " f=", m_device->getCurrentFrameId()));
    }
  }

  void ShaderManager::requestReloadShaders() {
    // Ensure shader reloading is not currently active
    // Note: This requires the external caller to check this condition which is why there is an assertion here,
    // but returning early is done as well just to avoid resource leaks from improper usage.

    assert(getShaderReloadPhase() == ShaderReloadPhase::Idle);

    if (getShaderReloadPhase() != ShaderReloadPhase::Idle) {
      return;
    }

    m_lastShaderReloadStatus = ShaderReloadStatus::Unknown;

    Logger::info("Runtime shader recompilation initiated.");

    // Attempt to dispatch a SPIR-V recompilation process

    if (!dispatchSpirVRecompilation()) {
      return;
    }

    // Attempt to finalize reloading shaders synchronously if async SPIR-V recompilation is disabled

    if (!RtxOptions::Shader::asyncSpirVRecompilation()) {
      tryFinalizeReloadShaders(true);
    }
  }

  ShaderManager::ShaderReloadPhase ShaderManager::getShaderReloadPhase() const {
    return m_shaderReloadPhase;
  }

  ShaderManager::ShaderReloadStatus ShaderManager::getLastShaderReloadStatus() const {
    return m_lastShaderReloadStatus;
  }

  bool ShaderManager::allocateShaderChangeNotification() {
    // Skip allocation if the change notification is already allocated

    if (m_shaderChangeNotificationObject != NULL) {
      return true;
    }

    // Allocate the change notification

    // Note: File name changes are watched too as many editors save by renaming a temporary file over the original.
    const auto findFirstChangeNotificationResult{
      FindFirstChangeNotificationW(shaderSourcePath, TRUE, FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_FILE_NAME)
    };

    if (findFirstChangeNotificationResult == INVALID_HANDLE_VALUE) {
      const auto findFirstChangeNotificationErrorCode{ GetLastError() };

      Logger::err(str::format("Unable to create the live shader edit file change notification. Error code: ", findFirstChangeNotificationErrorCode));

      return false;
    }

    m_shaderChangeNotificationObject = findFirstChangeNotificationResult;

    Logger::info(str::format("[ShaderLiveEdit] watching \"", RUNTIME_SHADER_RECOMPILATION_SHADER_SOURCE_PATH, "\""));

    return true;
  }

  void ShaderManager::freeShaderChangeNotification() {
    // Skip freeing if the change notification is already freed

    if (m_shaderChangeNotificationObject == NULL) {
      return;
    }

    // Free the change notification

    const auto findCloseChangeNotificationResult{
      FindCloseChangeNotification(m_shaderChangeNotificationObject)
    };

    if (findCloseChangeNotificationResult == 0) {
      const auto findCloseChangeNotficationErrorCode{ GetLastError() };

      Logger::warn(str::format("Unable to close the live shader edit file change notification. Error code: ", findCloseChangeNotficationErrorCode));

      // Note: Fallthrough to the usual path from here, nothing much else we can do at this point other than retrying potentially, but a small resource leak is fine for now.
    }

    m_shaderChangeNotificationObject = NULL;
  }

  bool ShaderManager::checkShaderChangeNotification(bool& shadersChanged) {
    // Check the status of the change notification

    if (WaitForSingleObject(m_shaderChangeNotificationObject, 0) == WAIT_OBJECT_0) {
      // Continue monitorying by scheduling the next change notification

      if (FindNextChangeNotification(m_shaderChangeNotificationObject) == 0) {
        const auto findNextChangeNotificationErrorCode{ GetLastError() };

        Logger::err(str::format("Unable to re-create the live shader edit file change notification. Error code: ", findNextChangeNotificationErrorCode));

        return false;
      }

      shadersChanged = true;

      return true;
    }

    shadersChanged = false;

    return true;
  }

  bool ShaderManager::dispatchSpirVRecompilation() {
    // Ensure shader reloading is not currently active

    assert(getShaderReloadPhase() == ShaderReloadPhase::Idle);

    // Locate the Python install
    // Note: This assumes pythom.exe is in the user's PATH or otherwise accessible via the typical Windows system search paths.

    // Note: Limited to MAX_PATH, technically paths on modern Windows can be longer but this should be fine for development purposes.
    std::array<wchar_t, MAX_PATH> pythonExecutablePath;

    // Note: This function may return 0 or a value greater than the array size passed in on failure. Both failure cases need to be taken into account to avoid reading
    // from a buffer that is not properly filled with the desired path. Will output the properly null-terminated string otherwise.
    const auto searchPathResult{
      SearchPathW(NULL, recompileCommandPythonExecutableName, NULL, pythonExecutablePath.size(), pythonExecutablePath.data(), NULL)
    };

    if (searchPathResult == 0) {
      const auto searchPathErrorCode{ GetLastError() };

      Logger::err(str::format("Unable to find Python executable in system search paths for shader recompilation. Error code: ", searchPathErrorCode));

      return false;
    } else if (searchPathResult > pythonExecutablePath.size()) {
      Logger::err(str::format("Python executable path length for shader recompilation exceeds allocated limit. Required: ", searchPathResult, ", Limit: ", pythonExecutablePath.size()));

      return false;
    }

    // Note: On success, the returned value is the length of the string not including the null terminator.
    assert(pythonExecutablePath[searchPathResult] == L'\0');

    // Write the list of loaded shaders the compile is limited to

    {
      std::ofstream loadedShaderList(loadedShaderListPath, std::ios::trunc);

      {
        std::lock_guard<dxvk::mutex> shaderMapLock(m_shaderMapLock);

        for (const auto& [name, info] : m_shaderMap) {
          loadedShaderList << info.m_name << '\n';
        }
      }

      loadedShaderList.close();

      if (!loadedShaderList) {
        Logger::err(str::format("Unable to write the loaded shader list for shader recompilation: ", loadedShaderListPath));

        return false;
      }
    }

    // Make a copy of the recompile command arguments
    // Note: This must be done due to unusual design with Windows' CreateProcessW API where the argument string must be non-const as it can apparently be
    // modified by the function for some reason. We want to maintain a constexpr argument string though to prevent the possibility of corruption or modification
    // of that memory, so making a fresh copy of it every time like this is probably the best way of satisfying both of those requirements.

    std::array<wchar_t, recompileCommandArguments.size()> recompileCommandArgumentsCopy{};

    // Note: String view range in this case includes the null terminator due to using the str::string_viewz helper. Important that the null terminator
    // is copied over for proper behavior.
    std::copy(recompileCommandArguments.cbegin(), recompileCommandArguments.cend(), recompileCommandArgumentsCopy.begin());

    assert(recompileCommandArgumentsCopy.back() == L'\0');

    // Create read/write pipes to direct the new process's stdout/stderr to

    SECURITY_ATTRIBUTES pipeSecurityAttributes;

    ZeroMemory(&pipeSecurityAttributes, sizeof(pipeSecurityAttributes));

    pipeSecurityAttributes.nLength = sizeof(SECURITY_ATTRIBUTES);
    // Note: Allow the handles to be inherited by the new child process once it's made. We only really want the write handle to be inherited however,
    // so the read handle will have to have inheritance disabled afterwards.
    pipeSecurityAttributes.bInheritHandle = TRUE;
    pipeSecurityAttributes.lpSecurityDescriptor = NULL;

    const auto createPipeResult{
      CreatePipe(&m_spirVRecompilationOutputReadPipe, &m_spirVRecompilationOutputWritePipe, &pipeSecurityAttributes, 0)
    };

    if (createPipeResult == 0) {
      const auto createPipeErrorCode{ GetLastError() };

      Logger::err(str::format("Unable to create a output read/write pipe for the Python shader recompilation process. Error code: ", createPipeErrorCode));

      return false;
    }

    // Disable inheritence on the output read pipe
    // Note: This is done as the read pipe should not be inherited as it is to be used for reading from the output pipe once the child process writes
    // to it.

    const auto setHandleInformationResult{
      SetHandleInformation(m_spirVRecompilationOutputReadPipe, HANDLE_FLAG_INHERIT, 0)
    };

    if (setHandleInformationResult == 0) {
      // Free allocated resources

      CloseHandle(m_spirVRecompilationOutputReadPipe);
      CloseHandle(m_spirVRecompilationOutputWritePipe);

      // Get error information

      const auto setHandleInformationErrorCode{ GetLastError() };

      Logger::err(str::format("Unable to disable inheritance on the output read pipe for the Python shader recompilation process. Error code: ", setHandleInformationErrorCode));

      return false;
    }

    // Invoke Python to run the compile script

    // Warning: Obviously, invoking Python can introduce potential security holes into Remix, so the data passed to CreateProcess needs to be
    // considered carefully. Generally:
    // - Do not allow user or runtime-specified executable names or arguments as these may allow for manipulation of the intended behavior (searching
    //   for a constant defined name should be fine though even if it may resolve to different locations at runtime as this behavior will be more controlled
    //   by the user). Also, do not attempt to allow such functionality by sanitizing arguments/etc as this is difficult to do especially with complex
    //   argument parsing and bound to be done incorrectly.
    // - Do not use the shell to invoke this process (rather use SearchPath+CreateProcess) as doing so may allow for potential shell injection if
    //   user-specified information is allowed to be passed into the shell.
    // - Do not allow this code to exist for non-development builds. This is a development feature and any risk associated with invoking Python in
    //   Remix directly should be limited in scope to a small subset of users.
    // If more flexible behavior is desired in the future, then this code should probably be moved out of Remix and into an external script which is
    // fully executed manually or via the build system somehow (slightly annoying though as builds cannot be invoked while debugging).

    // Note: Development-only code sanity check, see above.
#ifndef REMIX_SHADER_LIVE_EDIT
#error REMIX_SHADER_LIVE_EDIT must be defined for runtime shader recompilation code.
#endif

    STARTUPINFOW startupInformation;

    ZeroMemory(&startupInformation, sizeof(startupInformation));
    ZeroMemory(&m_spirVRecompilationDispatchInformation, sizeof(m_spirVRecompilationDispatchInformation));

    startupInformation.cb = sizeof(startupInformation);
    startupInformation.hStdError = m_spirVRecompilationOutputWritePipe;
    startupInformation.hStdOutput = m_spirVRecompilationOutputWritePipe;
    startupInformation.dwFlags |= STARTF_USESTDHANDLES;

    // Note: bInheritHandles set to true here to tell CreateProcess to try and inherit and inheritable handles in Remix. This is required because the standard output/error write pipe handle
    // must be inherited by the child process for it to write to this pipe properly, otherwise no data will be written to the pipe (and no error will be thrown either strangely enough).
    // Note: No console window, as one appearing would take focus and knock the game out of exclusive fullscreen. Below normal
    // priority (which the compiler processes inherit) so that a compile does not starve the game.
    const auto createProcessResult{
      CreateProcessW(pythonExecutablePath.data(), recompileCommandArgumentsCopy.data(), NULL, NULL, TRUE, CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, NULL, NULL, &startupInformation, &m_spirVRecompilationDispatchInformation)
    };

    if (createProcessResult == 0) {
      // Free allocated resources

      CloseHandle(m_spirVRecompilationOutputReadPipe);
      CloseHandle(m_spirVRecompilationOutputWritePipe);

      // Get error information
      const auto createProcessErrorCode{ GetLastError() };

      Logger::err(str::format("Unable create a Python shader recompilation process. Error code: ", createProcessErrorCode));

      return false;
    }

    // Note: Not closing hProcess and hThread handles outputted to the process information structure passed to CreateProcess here as we do need the process handle at least to wait on the child
    // process and get the return code later. Otherwise it is best to close these handles immediately as Windows will not fully destroy a created process until all handles to it have been
    // closed (so leaving these open will only allow the child to be destroyed once the parent process ends). See this for more info: https://stackoverflow.com/a/38236860

    // Note: Microsoft's documentation claims the output write pipe must be closed here for the child process's exit status to be detected:
    // https://learn.microsoft.com/en-us/windows/win32/procthread/creating-a-child-process-with-redirected-input-and-output
    // This however doesn't seem to be the case. Instead, the pipe seems to need to be emptied to allow the child process to finally exit, likely because the data in the pipe is keeping the process
    // alive in some sort of zombie state until it is emptied and destroyed. Closing the output write pipe here still works fine of course, but it does cause a subsequent peek operation to the
    // read pipe to result in a broken pipe error after all the data has been read from it. To avoid having to handle this error, we simply close the output write pipe later as this allows the
    // peek operation to return 0 bytes left in the pipe and then the handles can be freed after. It is a bit weird though that by doing this no broken pipe error occurs as this seems to suggest
    // the pipe isn't actually destroyed until we free both the read/write handles ourselves, but apparently having it empty is all it takes for the child process to exit rather than it being fully
    // destroyed. If this behavior ever changes in the future then simply close the output write pipe here and handle the broken pipe error when peeking from the pipe as an expected case.

    // Set the reload phase to SPIR-V Recompilation now that the process has been started successfully

    m_shaderReloadPhase = ShaderReloadPhase::SPIRVRecompilation;

    return true;
  }

  bool ShaderManager::tryGetSpirVRecompilationResults(bool blockUntilCompletion, bool& completed, bool& result) {
    // Ensure the shader reloading is in the SPIR-V recompilation phase as otherwise there is no process to get results from

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Block until the process has completed if requested, or poll the status

    const auto waitForSingleObjectResult{
      WaitForSingleObject(m_spirVRecompilationDispatchInformation.hProcess, blockUntilCompletion ? INFINITE : 0)
    };

    if (blockUntilCompletion || waitForSingleObjectResult == WAIT_OBJECT_0) {
      // Get the exit code from the process now that it has exited

      DWORD exitCode;

      const auto getExitCodeResult{
        GetExitCodeProcess(m_spirVRecompilationDispatchInformation.hProcess, &exitCode)
      };

      if (!getExitCodeResult) {
        const auto getExitCodeErrorCode{ GetLastError() };

        Logger::err(str::format("Unable get exit code from Python shader recompilation process. Error code: ", getExitCodeErrorCode));

        return false;
      }

      completed = true;
      result = exitCode == 0;

      return true;
    } else {
      completed = false;
    }

    return true;
  }

  void ShaderManager::logSpirVRecompilationOutput() const {
    // Ensure the shader reloading is in the SPIR-V recompilation phase, indicating the output pipe is still valid

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Read information from the SPIR-V recompilation process's output pipe until none is left

    std::string combinedOutputString;

    combinedOutputString.reserve(4096);

    for (;;) {
      // Check if any bytes are available in the read side of the process's output pipe

      DWORD bytesAvailable;

      const auto peekNamedPipeResult{ PeekNamedPipe(m_spirVRecompilationOutputReadPipe, NULL, 0, NULL, &bytesAvailable, NULL) };

      if (peekNamedPipeResult == FALSE) {
        const auto peekNamedPipeErrorCode{ GetLastError() };

        Logger::err(str::format("Unable peek from standard output/error pipe for the Python shader recompilation process. Error code: ", peekNamedPipeErrorCode));

        break;
      }

      // Note: No bytes available means we shouldn't try a read as that may block forever if the pipe is empty.
      if (bytesAvailable == 0) {
        break;
      }

      // Read from the read side of the process's output pipe into a buffer
      // Note: This is a synchronous read operation so care must be taken to not have it stall the game or block forever if the pipe never provides any data.

      std::array<CHAR, 4096> readBuffer;
      DWORD bytesRead;

      const auto readFileResult{ ReadFile(m_spirVRecompilationOutputReadPipe, readBuffer.data(), readBuffer.size(), &bytesRead, NULL) };

      if (readFileResult == FALSE) {
        const auto readFileErrorCode{ GetLastError() };

        Logger::err(str::format("Unable read from standard output/error pipe for the Python shader recompilation process. Error code: ", readFileErrorCode));

        break;
      }

      // Note: If no bytes are read and no error has occured then this indicates all the data in the pipe up to this point has been read.
      if (bytesRead == 0) {
        break;
      }

      // Combine the read buffer of data into the combined output string

      combinedOutputString += std::string(readBuffer.data(), bytesRead);
    }

    // Log the combined output from the SPIR-V recompilation process's output pipe if non-empty

    if (!combinedOutputString.empty()) {
      Logger::info(combinedOutputString);
    }
  }

  void ShaderManager::freeSpirVRecompilationHandles() {
    // Ensure the shader reloading is in the SPIR-V recompilation phase, indicating the handles have not yet been freed

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Free the handles retreived from the created process

    CloseHandle(m_spirVRecompilationDispatchInformation.hProcess);
    CloseHandle(m_spirVRecompilationDispatchInformation.hThread);

    // Free pipe handles

    CloseHandle(m_spirVRecompilationOutputReadPipe);
    CloseHandle(m_spirVRecompilationOutputWritePipe);
  }

  void ShaderManager::terminateSpirVRecompilation() {
    // Ensure shader reloading is in the SPIR-V recompilation phase

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Note: Shader manager is destructing, no sense in trying to continue compiling shaders, so the process
    // should be stopped to avoid a lingering process.
    TerminateProcess(m_spirVRecompilationDispatchInformation.hProcess, 1);

    freeSpirVRecompilationHandles();

    // Re-set the reload phase to Idle now that the process has been terminated

    m_shaderReloadPhase = ShaderReloadPhase::Idle;
  }

  // The inputs a shader declares in descriptor set 0, the set its C++ class describes.
  static std::set<uint32_t> declaredBindings(SpirvCodeBuffer code) {
    std::map<uint32_t, uint32_t> bindings, sets;

    for (auto ins : code) {
      if (ins.opCode() == spv::OpDecorate && ins.arg(2) == spv::DecorationBinding) {
        bindings[ins.arg(1)] = ins.arg(3);
      } else if (ins.opCode() == spv::OpDecorate && ins.arg(2) == spv::DecorationDescriptorSet) {
        sets[ins.arg(1)] = ins.arg(3);
      }
    }

    std::set<uint32_t> result;

    for (const auto& [id, binding] : bindings) {
      if (sets[id] == 0) {
        result.insert(binding);
      }
    }

    return result;
  }

  bool ShaderManager::hasInterface(const ShaderInfo& info, const std::vector<dxvk::DxvkResourceSlot>& slots, uint32_t pushBufferSize) {
    return info.m_pushBufferSize == pushBufferSize &&
      std::equal(slots.begin(), slots.end(), info.m_slots.begin(), info.m_slots.end(), [](const DxvkResourceSlot& a, const DxvkResourceSlot& b) {
        return a.slot == b.slot && a.type == b.type && a.view == b.view && a.access == b.access && a.count == b.count && a.flags == b.flags;
      });
  }

  void ShaderManager::changeInterface(ShaderInfo& info, const std::vector<dxvk::DxvkResourceSlot>& slots, uint32_t pushBufferSize) {
    info.m_slots = slots;
    info.m_pushBufferSize = pushBufferSize;

    std::ifstream file((std::filesystem::path{ spirvBinaryOutputPath } / (std::string { info.m_name } + ".spv")).u8string(), std::ios::binary);

    if (file) {
      SpirvCodeBuffer code(file);

      if (code.size()) {
        info.m_staticCode = code;
      }
    }

    info.m_shader.emplace_back(findOrRegisterShader(createShader(info), info));

    // A reload still in preparation holds this shader with its old inputs.
    auto& ready = pendingReload().shaders;
    ready.erase(std::remove_if(ready.begin(), ready.end(), [&](const auto& s) { return s.first == info.m_name; }), ready.end());

    Logger::info(str::format("[ShaderLiveEdit] new inputs for ", info.m_name, ": slots=", info.m_slots.size(), " pushBytes=", pushBufferSize));
  }

  void ShaderManager::recreateShaders() {
    // Ensure shader reloading was previously the SPIR-V recompilation phase

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Set the reload phase to Shader Recreation

    m_shaderReloadPhase = ShaderReloadPhase::ShaderRecreation;

    // Recreate the shaders within the shader map whose recompiled SPIR-V differs from what is loaded
    // Note: Only those, as each new shader object makes the driver build a new pipeline from scratch. Recreating all of them
    // turned a one line edit into a rebuild of every pipeline.

    bool allShaderRecreationSuccessful = true;
    uint32_t numShadersSwapped = 0;
    std::string swappedShaderNames;
    std::string waitingForPatch;
    std::vector<std::pair<Rc<DxvkShader>, Rc<DxvkShader>>> replaced;   // old, new

    // Other threads look up and add shaders during the reload.
    std::lock_guard<dxvk::mutex> shaderMapLock(m_shaderMapLock);

    for (auto& [name, info] : m_shaderMap) {
      const auto shaderSPIRVBinaryPath = (std::filesystem::path{ spirvBinaryOutputPath } / (std::string { info.m_name } + ".spv")).u8string();

      bool recreationSuccessful = false;
      std::ifstream file(shaderSPIRVBinaryPath, std::ios::binary);

      if (file) {
        SpirvCodeBuffer code(file);

        if (code.size()) {
          const bool isCodeUnchanged =
            code.size() == info.m_staticCode.size() &&
            std::memcmp(code.data(), info.m_staticCode.data(), code.size()) == 0;

          // A new input that the C++ does not bind yet would be read unbound. Keep the old shader until
          // the C++ is patched too: changeInterface then loads this one.
          bool needsPatch = false;

          if (!isCodeUnchanged) {
            const std::set<uint32_t> before = declaredBindings(info.m_staticCode);

            for (const uint32_t binding : declaredBindings(code)) {
              needsPatch |= before.count(binding) == 0 &&
                std::none_of(info.m_slots.begin(), info.m_slots.end(), [binding](const DxvkResourceSlot& s) { return s.slot == binding; });
            }
          }

          if (needsPatch) {
            waitingForPatch += str::format(" ", info.m_name);
          } else if (!isCodeUnchanged) {
            info.m_staticCode = code; // Update the code
            pendingReload().shaders.emplace_back(name, findOrRegisterShader(createShader(info), info));   // compute: starts its background compile
            replaced.emplace_back(info.m_shader.back(), pendingReload().shaders.back().second);

            ++numShadersSwapped;
            swappedShaderNames += str::format(" ", info.m_name);
          }

          recreationSuccessful = true;
        }
      }

      if (!recreationSuccessful) {
        Logger::err(str::format("Failed to recreate a shader from a SPIR-V binary: \"", shaderSPIRVBinaryPath, "\""));

        allShaderRecreationSuccessful = false;
      }
    }

    recompileUsedRaytracingPipelines(m_device->getCommon()->pipelineManager(), replaced);

    // The phase stays at Shader Recreation: update() finishes the reload once the compiles are done.

    pendingReload().successful = allShaderRecreationSuccessful;
    pendingReload().result = str::format("[ShaderLiveEdit] reload ", allShaderRecreationSuccessful ? "ok" : "INCOMPLETE",
                                         " swapped=", numShadersSwapped, "/", m_shaderMap.size(), ":", swappedShaderNames,
                                         waitingForPatch.empty() ? "" : " | new inputs, run live_patch.py:", waitingForPatch);
  }

  void ShaderManager::tryFinalizeReloadShaders(bool blockUntilComplete) {
    // Ensure the shader reloading is in the SPIR-V recompilation phase
    // Note: This is the phase the finalization process is expected to work off of, either by waiting for the SPIR-V recompilation process
    // to complete or by checking if the results are available yet and then recreating shaders afterwards.

    assert(getShaderReloadPhase() == ShaderReloadPhase::SPIRVRecompilation);

    // Log any SPIR-V recompilation output information
    // Note: While this is called every update no data is actually put into the pipe the logging is done from until the child process is finished for
    // whatever reason, so while in theory having this call here would allow for realtime output in practice it is all logged in one big batch. This is
    // perhaps for the best though to prevent incomplete output from being logged and partially cut off.
    // Previously simply letting the Python process share the console window allowed for this sort of "realtime" output, but as a comprimise to have this
    // information actually written to the log it is simply done all at once at the end now. There is probably a way to get this sort of realtime stdout
    // information but it is probably not simple to do.
    // Finally, this function actually has to be called here as well as otherwise the SPIR-V recompilation process will never have its exit status signaled.
    // This is likely because Windows only destroys a pipe once it is emptied, and if the pipe is non-empty the child process is kept alive as a zombie despite
    // having finished to allow for the parent process to empty the pipe that is being shared between both processes.

    logSpirVRecompilationOutput();

    // Attempt to get results from the SPIR-V compilation process

    bool completed;
    bool result;

    if (tryGetSpirVRecompilationResults(blockUntilComplete, completed, result)) {
      // Note: If blocking until completion is requested and the result function returns without error, then the completed flag should always be true.
      if (blockUntilComplete) {
        assert(completed);
      }

      if (completed) {
        // Free recompilation handles now that the process has completed

        freeSpirVRecompilationHandles();

        if (result) {
          // Recreate the shaders from the SPIR-V binaries which should now be available

          recreateShaders();
        } else {
          // Indicate that shader recompilation has failed

          m_lastShaderReloadStatus = ShaderReloadStatus::Failure;
          m_shaderReloadPhase = ShaderReloadPhase::Idle;

          Logger::err("[ShaderLiveEdit] reload FAILED: compile error, output above. The previous shaders stay in use.");
        }

        // Ensure the SPIR-V recompilation phase is over: update() finishes the reload, or it failed

        assert(getShaderReloadPhase() != ShaderReloadPhase::SPIRVRecompilation);
      }
    } else {
      // Terminate the SPIR-V recompilation in the case of an error while trying to read results

      terminateSpirVRecompilation();

      // Ensure the shader reload phase has been re-set to Idle after terminating SPIR-V recompilation

      assert(getShaderReloadPhase() == ShaderReloadPhase::Idle);
    }
  }
#endif

} // namespace dxvk
