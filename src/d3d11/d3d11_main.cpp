#include <array>
#include <filesystem>

#include <windows.h>

#include "../dxgi/dxgi_adapter.h"

#include "../dxvk/dxvk_instance.h"
#include "../dxvk/rtx_render/rtx_options.h"

#include "d3d11_device.h"
#include "d3d11_enums.h"
#include "d3d11_interop.h"

#include "../util/util_env.h"
#include "../util/util_filesys.h"
#include "../util/log/log.h"
#include "../util/util_string.h"

#include "GFSDK_Aftermath_GpuCrashDump.h"
#include "../dxvk/rtx_render/rtx_crash_probe.h"

namespace {
  // Previous filter (typically Windows' default WER filter). Chained from
  // ours so WER still gets a shot at producing a minidump.
  LPTOP_LEVEL_EXCEPTION_FILTER g_prevFilter = nullptr;

  // NV-DXVK: resolve a code address to "module+0xoffset".
  //
  // The filter used to log only a bare address, which is not actionable: a raw
  // address cannot be attributed to a module without the load-address list, and
  // that list is only printed by an unrelated diagnostic that may not have run.
  // GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT is required here - taking a
  // reference on a module from inside a crash filter can deadlock against a
  // loader lock that the faulting thread may already hold.
  std::string describeCodeAddr(const void* p) {
    if (p == nullptr)
      return "<null>";

    HMODULE mod = nullptr;
    if (!GetModuleHandleExA(
          GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
          reinterpret_cast<LPCSTR>(p), &mod) || mod == nullptr) {
      // Not inside any mapped image: JIT/thunk/heap-executed code, or the
      // address is simply garbage. Either fact is worth seeing explicitly.
      return dxvk::str::format("<no-module>@0x", std::hex,
                               reinterpret_cast<uintptr_t>(p), std::dec);
    }

    char path[MAX_PATH] = {};
    const DWORD n = GetModuleFileNameA(mod, path, MAX_PATH);
    const char* name = "<unnamed>";
    if (n != 0) {
      name = path;
      for (DWORD i = 0; i < n; ++i) {
        if (path[i] == '\\' || path[i] == '/')
          name = path + i + 1;
      }
    }

    const uintptr_t base = reinterpret_cast<uintptr_t>(mod);
    const uintptr_t off  = reinterpret_cast<uintptr_t>(p) - base;
    return dxvk::str::format(name, "+0x", std::hex, off,
                             " (base=0x", base, ")", std::dec);
  }

  LONG WINAPI remixUnhandledExceptionFilter(EXCEPTION_POINTERS* pExceptionInfo) {
    // (a) Flush remix-dxvk.log / d3d11.log so the last lines reach disk
    // before the OS tears the process down. ofstream destructors won't run
    // on a crash path.
    const EXCEPTION_RECORD* rec = pExceptionInfo ? pExceptionInfo->ExceptionRecord : nullptr;
    const DWORD code = rec ? rec->ExceptionCode : 0u;
    const void* addr = rec ? rec->ExceptionAddress : nullptr;
    // For AV, ExceptionInformation[0] = 0(read)/1(write)/8(DEP), [1] = bad target address.
    // Logging it makes null/use-after-free dereferences trivial to spot in the log.
    std::string avDetails;
    if (code == EXCEPTION_ACCESS_VIOLATION && rec && rec->NumberParameters >= 2) {
      const char* kind = "?";
      switch (rec->ExceptionInformation[0]) {
        case 0: kind = "read";  break;
        case 1: kind = "write"; break;
        case 8: kind = "exec";  break;
      }
      avDetails = dxvk::str::format(
        " av=", kind,
        " target=0x", std::hex, rec->ExceptionInformation[1], std::dec);
    }
    dxvk::Logger::err(dxvk::str::format(
      "[UnhandledException] code=0x", std::hex, code, std::dec,
      " addr=", addr, avDetails,
      " in ", describeCodeAddr(addr).c_str(),
      " — flushing log and polling Aftermath"));

    // Registers, so the bad operand can be identified. An AV target of
    // 0xffffffffffffffff (or a small offset from it) means something
    // dereferenced a -1 sentinel rather than a freed or null pointer, and
    // seeing which register holds it says whether it came from an index
    // computation, a return value, or a loaded field.
    if (pExceptionInfo && pExceptionInfo->ContextRecord) {
      const CONTEXT* c = pExceptionInfo->ContextRecord;
      dxvk::Logger::err(dxvk::str::format(
        "[UnhandledException] regs rip=0x", std::hex, c->Rip,
        " rsp=0x", c->Rsp, " rbp=0x", c->Rbp,
        " rax=0x", c->Rax, " rbx=0x", c->Rbx, " rcx=0x", c->Rcx,
        " rdx=0x", c->Rdx, " rsi=0x", c->Rsi, " rdi=0x", c->Rdi,
        " r8=0x", c->R8, " r9=0x", c->R9, " r10=0x", c->R10,
        " r11=0x", c->R11, " r12=0x", c->R12, " r13=0x", c->R13,
        " r14=0x", c->R14, " r15=0x", c->R15, std::dec));
    }

    // Backtrace, module-resolved. Frame 0 is inside this filter; the faulting
    // frames follow after the kernel's KiUserExceptionDispatcher, because the
    // filter runs on the faulting thread's own stack. This is the same
    // RtlCaptureStackBackTrace idiom the draw-call diagnostics use, and it is
    // what decides whether a crash is ours or the game's - the single question
    // a bare fault address cannot answer.
    {
      void* frames[40] = {};
      const USHORT captured = RtlCaptureStackBackTrace(0u, 40u, frames, nullptr);
      for (USHORT i = 0; i < captured; ++i) {
        dxvk::Logger::err(dxvk::str::format(
          "[UnhandledException] frame[", i, "] ", frames[i],
          " ", describeCodeAddr(frames[i]).c_str()));
      }
      if (captured == 0)
        dxvk::Logger::err("[UnhandledException] frame capture returned 0 frames");
    }

    dxvk::Logger::flush();

    // (b) Give Aftermath a single, bounded chance to deliver an in-flight
    // GPU crash dump. The DxvkSubmissionQueue path that polls for up to
    // 500 s lives behind a vkQueueSubmit returning DEVICE_LOST — which
    // doesn't happen on a CPU-side AV. Poll briefly here so the .nv-gpudmp
    // gets written if the driver had detected a GPU fault.
    {
      GFSDK_Aftermath_CrashDump_Status status = GFSDK_Aftermath_CrashDump_Status_NotStarted;
      const int kMaxIters = 20;          // 20 * 100ms = 2 s ceiling
      const int kSleepMs  = 100;
      for (int i = 0; i < kMaxIters; ++i) {
        const GFSDK_Aftermath_Result r = GFSDK_Aftermath_GetCrashDumpStatus(&status);
        if (!GFSDK_Aftermath_SUCCEED(r)) {
          // Aftermath unavailable / not initialized; nothing to wait on.
          break;
        }
        if (status == GFSDK_Aftermath_CrashDump_Status_Finished
         || status == GFSDK_Aftermath_CrashDump_Status_Unknown) {
          break;
        }
        Sleep(kSleepMs);
      }
      dxvk::Logger::err(dxvk::str::format(
        "[UnhandledException] Aftermath final status=", static_cast<int>(status)));
      dxvk::Logger::flush();
    }

    // Chain to the previous filter (WER) so a minidump still gets created
    // when LocalDumps is configured. Returning EXCEPTION_CONTINUE_SEARCH
    // also works, but the chained call gives prior handlers a chance.
    if (g_prevFilter)
      return g_prevFilter(pExceptionInfo);
    return EXCEPTION_CONTINUE_SEARCH;
  }
}

// Ensure all Remix runtime DLLs (dxgi, NRD, DLSS, etc.) are found in the
// game directory rather than falling back to the system directory.  Some
// launchers (Rockstar, Epic, Steam) change the working directory or use
// restricted DLL search paths, which causes LoadLibrary to miss the local
// copies.  Setting the DLL directory to our own module's folder fixes this
// for any game on any GPU.
BOOL APIENTRY DllMain(HMODULE hModule, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        wchar_t path[MAX_PATH];
        if (GetModuleFileNameW(hModule, path, MAX_PATH)) {
            wchar_t* sep = wcsrchr(path, L'\\');
            if (sep) {
                *sep = L'\0';
                SetDllDirectoryW(path);
            }
        }

        // NV-DXVK: install crash-time hook so we always flush the log and
        // give Aftermath a chance to write its dump before the OS kills
        // the process. SetUnhandledExceptionFilter is process-wide; we
        // remember the previous filter and chain to it.
        g_prevFilter = SetUnhandledExceptionFilter(remixUnhandledExceptionFilter);
    }
    return TRUE;
}

namespace dxvk {
  Logger Logger::s_instance("d3d11.log");
}
  
extern "C" {
  using namespace dxvk;
  
  DLLEXPORT HRESULT __stdcall D3D11CoreCreateDevice(
          IDXGIFactory*       pFactory,
          IDXGIAdapter*       pAdapter,
          UINT                Flags,
    const D3D_FEATURE_LEVEL*  pFeatureLevels,
          UINT                FeatureLevels,
          ID3D11Device**      ppDevice) {
    InitReturnPtr(ppDevice);

    // Initialise the RTX filesystem (log/mod/capture paths) relative to the
    // game exe, then re-open the log file under that path.  Must be ONCE since
    // D3D11CoreCreateDevice can be called multiple times.
    ONCE(
      const auto exePath = env::getExePath();
      const auto exeDir  = std::filesystem::path(exePath).parent_path();
      util::RtxFileSys::init(exeDir.string());
      Logger::initRtxLog();
      util::RtxFileSys::print();

      // As early as the log exists: a crash before the probe is installed leaves no trace.
      crashprobe::ensureInstalled(
        (util::RtxFileSys::path(util::RtxFileSys::Logs) / "remix-crash.txt").string().c_str());

      // d3d11.dll has its own per-DLL inline-static copies of every RtxOption<T> (see the macro
      // expansion at rtx_option.h:830 — `inline static RtxOption<type> name = ...`). Without
      // running Create() here those copies stay at their compile-time defaults, so direct option
      // reads from inside d3d11.dll (UI-texture hash sets for MaybeEarlyInjectForUITexture, the
      // debug-view index, etc.) ignore rtx.conf entirely.
      //
      // The earlier sledgehammer fix was to skip Create() outright because the full version
      // fired every registered onChange callback against d3d11.dll's half-built state — the
      // callbacks expect to mutate the rendering DxvkInstance and from this address space they
      // corrupt state badly enough to drop Titanfall 2's main menu to ~3 FPS.
      //
      // Create(invokeCallbacks=false) is the targeted fix: it parses every config layer and
      // resolves m_resolvedValue for every option in d3d11.dll's address space (so reads work),
      // but skips markOptionsWithCallbacksDirty() and the forceOnChange callback storm. The
      // rendering DLL still calls Create() with invokeCallbacks=true, so derived presets and
      // GPU-state callbacks run exactly once where they belong.
      //
      // Side effect we had to neutralize: d3d11_rtx.cpp:571 used to run
      // `setDeferred(FusedWorldViewMode::View, defaults)`. Pre-fix that silently no-opped in
      // d3d11.dll (isInitialized=false). Post-fix it actually took effect, which broke the
      // matrix-extraction code that implicitly assumed the unfused convention. That setDeferred
      // is now commented out — both DLLs see the compile-time default (None), which is what the
      // matrix code already produces.
      RtxOptions::Create(/* invokeCallbacks */ false);
    );

    Rc<DxvkAdapter>  dxvkAdapter;
    Rc<DxvkInstance> dxvkInstance;

    Com<IDXGIDXVKAdapter> dxgiVkAdapter;
    
    // Try to find the corresponding Vulkan device for the DXGI adapter
    if (SUCCEEDED(pAdapter->QueryInterface(__uuidof(IDXGIDXVKAdapter), reinterpret_cast<void**>(&dxgiVkAdapter)))) {
      dxvkAdapter  = dxgiVkAdapter->GetDXVKAdapter();
      dxvkInstance = dxgiVkAdapter->GetDXVKInstance();
    } else {
      Logger::warn("D3D11CoreCreateDevice: Adapter is not a DXVK adapter");
      DXGI_ADAPTER_DESC desc;
      pAdapter->GetDesc(&desc);

      dxvkInstance = new DxvkInstance();
      dxvkAdapter  = dxvkInstance->findAdapterByLuid(&desc.AdapterLuid);

      if (dxvkAdapter == nullptr)
        dxvkAdapter = dxvkInstance->findAdapterByDeviceId(desc.VendorId, desc.DeviceId);
      
      if (dxvkAdapter == nullptr)
        dxvkAdapter = dxvkInstance->enumAdapters(0);

      if (dxvkAdapter == nullptr)
        return E_FAIL;
    }
    
    // Feature levels to probe if the
    // application does not specify any.
    std::array<D3D_FEATURE_LEVEL, 6> defaultFeatureLevels = {
      D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_1,
      D3D_FEATURE_LEVEL_10_0, D3D_FEATURE_LEVEL_9_3,
      D3D_FEATURE_LEVEL_9_2,  D3D_FEATURE_LEVEL_9_1,
    };
    
    if (pFeatureLevels == nullptr || FeatureLevels == 0) {
      pFeatureLevels = defaultFeatureLevels.data();
      FeatureLevels  = defaultFeatureLevels.size();
    }
    
    // Find the highest feature level supported by the device.
    // This works because the feature level array is ordered.
    UINT flId;

    for (flId = 0 ; flId < FeatureLevels; flId++) {
      Logger::info(str::format("D3D11CoreCreateDevice: Probing ", pFeatureLevels[flId]));
      
      if (D3D11Device::CheckFeatureLevelSupport(dxvkInstance, dxvkAdapter, pFeatureLevels[flId]))
        break;
    }
    
    if (flId == FeatureLevels) {
      Logger::err("D3D11CoreCreateDevice: Requested feature level not supported");
      return E_INVALIDARG;
    }
    
    // Try to create the device with the given parameters.
    const D3D_FEATURE_LEVEL fl = pFeatureLevels[flId];
    
    try {
      Logger::info(str::format("D3D11CoreCreateDevice: Using feature level ", fl));
      Com<D3D11DXGIDevice> device = new D3D11DXGIDevice(
        pAdapter, dxvkInstance, dxvkAdapter, fl, Flags);
      
      return device->QueryInterface(
        __uuidof(ID3D11Device),
        reinterpret_cast<void**>(ppDevice));
    } catch (const DxvkError& e) {
      Logger::err("D3D11CoreCreateDevice: Failed to create D3D11 device");
      return E_FAIL;
    }
  }
  
  
  static HRESULT D3D11InternalCreateDeviceAndSwapChain(
          IDXGIAdapter*         pAdapter,
          D3D_DRIVER_TYPE       DriverType,
          HMODULE               Software,
          UINT                  Flags,
    const D3D_FEATURE_LEVEL*    pFeatureLevels,
          UINT                  FeatureLevels,
          UINT                  SDKVersion,
    const DXGI_SWAP_CHAIN_DESC* pSwapChainDesc,
          IDXGISwapChain**      ppSwapChain,
          ID3D11Device**        ppDevice,
          D3D_FEATURE_LEVEL*    pFeatureLevel,
          ID3D11DeviceContext** ppImmediateContext) {
    InitReturnPtr(ppDevice);
    InitReturnPtr(ppSwapChain);
    InitReturnPtr(ppImmediateContext);

    if (pFeatureLevel)
      *pFeatureLevel = D3D_FEATURE_LEVEL(0);

    HRESULT hr;

    Com<IDXGIFactory> dxgiFactory = nullptr;
    Com<IDXGIAdapter> dxgiAdapter = pAdapter;
    Com<ID3D11Device> device      = nullptr;
    
    if (ppSwapChain && !pSwapChainDesc)
      return E_INVALIDARG;
    
    if (!pAdapter) {
      // We'll treat everything as hardware, even if the
      // Vulkan device is actually a software device.
      if (DriverType != D3D_DRIVER_TYPE_HARDWARE)
        Logger::warn("D3D11CreateDevice: Unsupported driver type");
      
      // We'll use the first adapter returned by a DXGI factory
      hr = CreateDXGIFactory1(__uuidof(IDXGIFactory), reinterpret_cast<void**>(&dxgiFactory));

      if (FAILED(hr)) {
        Logger::err("D3D11CreateDevice: Failed to create a DXGI factory");
        return hr;
      }

      hr = dxgiFactory->EnumAdapters(0, &dxgiAdapter);

      if (FAILED(hr)) {
        Logger::err("D3D11CreateDevice: No default adapter available");
        return hr;
      }
    } else {
      // We should be able to query the DXGI factory from the adapter
      if (FAILED(dxgiAdapter->GetParent(__uuidof(IDXGIFactory), reinterpret_cast<void**>(&dxgiFactory)))) {
        Logger::err("D3D11CreateDevice: Failed to query DXGI factory from DXGI adapter");
        return E_INVALIDARG;
      }
      
      // In theory we could ignore these, but the Microsoft docs explicitly
      // state that we need to return E_INVALIDARG in case the arguments are
      // invalid. Both the driver type and software parameter can only be
      // set if the adapter itself is unspecified.
      // See: https://msdn.microsoft.com/en-us/library/windows/desktop/ff476082(v=vs.85).aspx
      if (DriverType != D3D_DRIVER_TYPE_UNKNOWN || Software)
        return E_INVALIDARG;
    }
    
    // Create the actual device
    hr = D3D11CoreCreateDevice(
      dxgiFactory.ptr(), dxgiAdapter.ptr(),
      Flags, pFeatureLevels, FeatureLevels,
      &device);
    
    if (FAILED(hr))
      return hr;
    
    // Create the swap chain, if requested
    if (ppSwapChain) {
      DXGI_SWAP_CHAIN_DESC desc = *pSwapChainDesc;
      hr = dxgiFactory->CreateSwapChain(device.ptr(), &desc, ppSwapChain);

      if (FAILED(hr)) {
        Logger::err("D3D11CreateDevice: Failed to create swap chain");
        return hr;
      }
    }
    
    // Write back whatever info the application requested
    if (pFeatureLevel)
      *pFeatureLevel = device->GetFeatureLevel();
    
    if (ppDevice)
      *ppDevice = device.ref();
    
    if (ppImmediateContext)
      device->GetImmediateContext(ppImmediateContext);

    // If we were unable to write back the device and the
    // swap chain, the application has no way of working
    // with the device so we should report S_FALSE here.
    if (!ppDevice && !ppImmediateContext && !ppSwapChain)
      return S_FALSE;
    
    return S_OK;
  }
  

  DLLEXPORT HRESULT __stdcall D3D11CreateDevice(
          IDXGIAdapter*         pAdapter,
          D3D_DRIVER_TYPE       DriverType,
          HMODULE               Software,
          UINT                  Flags,
    const D3D_FEATURE_LEVEL*    pFeatureLevels,
          UINT                  FeatureLevels,
          UINT                  SDKVersion,
          ID3D11Device**        ppDevice,
          D3D_FEATURE_LEVEL*    pFeatureLevel,
          ID3D11DeviceContext** ppImmediateContext) {
    return D3D11InternalCreateDeviceAndSwapChain(
      pAdapter, DriverType, Software, Flags,
      pFeatureLevels, FeatureLevels, SDKVersion,
      nullptr, nullptr,
      ppDevice, pFeatureLevel, ppImmediateContext);
  }
  
  
  DLLEXPORT HRESULT __stdcall D3D11CreateDeviceAndSwapChain(
          IDXGIAdapter*         pAdapter,
          D3D_DRIVER_TYPE       DriverType,
          HMODULE               Software,
          UINT                  Flags,
    const D3D_FEATURE_LEVEL*    pFeatureLevels,
          UINT                  FeatureLevels,
          UINT                  SDKVersion,
    const DXGI_SWAP_CHAIN_DESC* pSwapChainDesc,
          IDXGISwapChain**      ppSwapChain,
          ID3D11Device**        ppDevice,
          D3D_FEATURE_LEVEL*    pFeatureLevel,
          ID3D11DeviceContext** ppImmediateContext) {
    return D3D11InternalCreateDeviceAndSwapChain(
      pAdapter, DriverType, Software, Flags,
      pFeatureLevels, FeatureLevels, SDKVersion,
      pSwapChainDesc, ppSwapChain,
      ppDevice, pFeatureLevel, ppImmediateContext);
  }
  

  DLLEXPORT HRESULT __stdcall D3D11On12CreateDevice(
          IUnknown*             pDevice,
          UINT                  Flags,
    const D3D_FEATURE_LEVEL*    pFeatureLevels,
          UINT                  FeatureLevels,
          IUnknown* const*      ppCommandQueues,
          UINT                  NumQueues,
          UINT                  NodeMask,
          ID3D11Device**        ppDevice,
          ID3D11DeviceContext** ppImmediateContext,
          D3D_FEATURE_LEVEL*    pChosenFeatureLevel) {
    static bool s_errorShown = false;

    if (!std::exchange(s_errorShown, true))
      Logger::err("D3D11On12CreateDevice: Not implemented");

    return E_NOTIMPL;
  }

}