#include "d3d11_context_imm.h"
#include "d3d11_device.h"
#include "d3d11_swapchain.h"
#include "d3d11_livepp.h"
// NV-DXVK [Perf.Boundary]: g_presentEnterNs / g_presentExitNs / steadyNowNs.
#include "d3d11_vanish_diag.h"

#include "../dxvk/imgui/dxvk_imgui.h"
#include "../dxvk/rtx_render/rtx_option_manager.h"
#include "../dxvk/rtx_render/rtx_live_tweak.h"

#include <mutex>
#include <unordered_map>
#include <chrono>

namespace dxvk {

  // Per-HWND map so the static WndProc callback can find its swapchain.
  static std::mutex                                    g_d3d11WndProcMutex;
  static std::unordered_map<HWND, D3D11SwapChain*>    g_d3d11WndProcMap;

  // Primary swap chain: only this one renders the Remix UI overlay and drives
  // RT frame boundaries (EndFrame / OnPresent).  Multi-device games (Unity,
  // UE4) and emulators create multiple swap chains; without this guard the
  // overlay would render twice and RT state would be confused.  The first
  // swap chain to present claims primary.  If it's destroyed, the next one
  // takes over.
  static std::mutex          g_primaryMutex;
  static D3D11SwapChain*     g_primarySwapChain = nullptr;

  static LRESULT CALLBACK D3D11SwapChainWndProc(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    D3D11SwapChain* sc  = nullptr;
    WNDPROC         prev = nullptr;
    {
      std::lock_guard<std::mutex> lk(g_d3d11WndProcMutex);
      auto it = g_d3d11WndProcMap.find(hWnd);
      if (it != g_d3d11WndProcMap.end()) {
        sc   = it->second;
        prev = sc->m_prevWndProc;
      }
    }

    // --- In-process input handling ---
    // The D3D11 bridge loads directly into the game process. The game's
    // WndProc and DefWindowProcW have direct side effects on the message queue:
    //
    //  - DefWindowProcW(WM_SYSKEYDOWN) activates the system menu, which
    //    generates spurious WM_KEYUP events that reset ImGui's key state.
    //    This makes hotkeys rapid-toggle (open/close every frame) instead
    //    of toggling once per press.
    //
    //  - WM_SYSCHAR triggers SC_KEYMENU in DefWindowProcW, adding more
    //    key state corruption.
    //
    // Fix: let ImGui process ALL messages first, then block system key
    // messages from reaching the game's WndProc / DefWindowProcW.
    // Allow Alt+F4 (close), Alt+Enter (fullscreen), and bare Alt
    // (VK_MENU) through so standard OS combos still work.

    if (sc != nullptr) {
      auto& gui = sc->m_device->getCommon()->getImgui();
      if (gui.isInit()) {
        // ImGui sees the message first — updates key state and UI input
        gui.wndProcHandler(hWnd, msg, wParam, lParam);

        // When the Remix UI is open, block keyboard and mouse from the game
        const bool uiOpen = RtxOptions::showUI() != UIType::None;
        if (uiOpen) {
          const bool isKeyMsg   = (msg >= WM_KEYFIRST && msg <= WM_KEYLAST)
                               || (msg >= WM_SYSKEYDOWN && msg <= WM_SYSDEADCHAR);
          const bool isMouseMsg = (msg >= WM_MOUSEFIRST && msg <= WM_MOUSELAST)
                               || msg == WM_INPUT;
          if (isKeyMsg || isMouseMsg)
            return 0;
        }
      }
    }

    // Block system key messages from the game to prevent key state corruption.
    // Bare Alt (VK_MENU) passes through so games can detect Alt held/released.
    // Alt+F4 and Alt+Enter pass through for close and fullscreen toggle.
    switch (msg) {
    case WM_SYSKEYDOWN:
    case WM_SYSKEYUP:
      if (wParam == VK_MENU || wParam == VK_F4 || wParam == VK_RETURN)
        break;  // allow these through to the game
      return 0;
    case WM_SYSCHAR:
      return 0;
    }

    return prev ? CallWindowProcW(prev, hWnd, msg, wParam, lParam)
                : DefWindowProcW(hWnd, msg, wParam, lParam);
  }

  static uint16_t MapGammaControlPoint(float x) {
    if (x < 0.0f) x = 0.0f;
    if (x > 1.0f) x = 1.0f;
    return uint16_t(65535.0f * x);
  }


  D3D11SwapChain::D3D11SwapChain(
          D3D11DXGIDevice*        pContainer,
          D3D11Device*            pDevice,
          HWND                    hWnd,
    const DXGI_SWAP_CHAIN_DESC1*  pDesc)
  : m_dxgiDevice(pContainer),
    m_parent    (pDevice),
    m_window    (hWnd),
    m_desc      (*pDesc),
    m_device    (pDevice->GetDXVKDevice()),
    m_context   (m_device->createContext()),
    m_frameLatencyCap(pDevice->GetOptions()->maxFrameLatency) {
    // NV-DXVK: very early entry trace -- proves the member-init list
    // finished.  If any later step throws/crashes we still know the ctor
    // was reached.
    Logger::info(str::format(
      "[D3D11SwapChain] ctor entry this=0x", std::hex, (uintptr_t)this,
      " hWnd=0x", (uintptr_t)hWnd,
      " pDesc=0x", (uintptr_t)pDesc, std::dec));

    CreateFrameLatencyEvent();
    Logger::info("[D3D11SwapChain] CreateFrameLatencyEvent done");

    // Hook the game's WndProc so ImGui receives WM_KEYDOWN/WM_KEYUP for hotkeys.
    // Must use SetWindowLongPtrW (GWLP_WNDPROC) — the correct x64 API.
    {
      std::lock_guard<std::mutex> lk(g_d3d11WndProcMutex);
      if (g_d3d11WndProcMap.find(hWnd) == g_d3d11WndProcMap.end()) {
        m_prevWndProc = reinterpret_cast<WNDPROC>(
          SetWindowLongPtrW(hWnd, GWLP_WNDPROC,
            reinterpret_cast<LONG_PTR>(D3D11SwapChainWndProc)));
        g_d3d11WndProcMap[hWnd] = this;
      }
    }
    Logger::info("[D3D11SwapChain] WndProc hook installed");

    Logger::info(str::format("[D3D11SwapChain] Created: HWND=", (uintptr_t)hWnd,
      " ", pDesc->Width, "x", pDesc->Height,
      " fmt=", pDesc->Format,
      " buffers=", pDesc->BufferCount,
      " this=", (uintptr_t)this));

    if (!pDevice->GetOptions()->deferSurfaceCreation) {
      Logger::info("[D3D11SwapChain] CreatePresenter()...");
      CreatePresenter();
      Logger::info("[D3D11SwapChain] CreatePresenter() done");
    } else {
      Logger::info("[D3D11SwapChain] deferSurfaceCreation set, skipping CreatePresenter");
    }

    Logger::info("[D3D11SwapChain] CreateBackBuffer()...");
    CreateBackBuffer();
    Logger::info("[D3D11SwapChain] CreateBackBuffer() done");

    Logger::info("[D3D11SwapChain] CreateBlitter()...");
    CreateBlitter();
    Logger::info("[D3D11SwapChain] CreateBlitter() done");

    Logger::info("[D3D11SwapChain] CreateHud()...");
    CreateHud();
    Logger::info("[D3D11SwapChain] CreateHud() done; ctor complete");
  }


  D3D11SwapChain::~D3D11SwapChain() {
    // Restore the original WndProc and remove from map FIRST — prevents the
    // static WndProc callback from accessing this swap chain while waitForIdle
    // runs.  Messages during cleanup reach the game's own handler.
    if (m_prevWndProc != nullptr) {
      std::lock_guard<std::mutex> lk(g_d3d11WndProcMutex);
      SetWindowLongPtrW(m_window, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(m_prevWndProc));
      g_d3d11WndProcMap.erase(m_window);
      m_prevWndProc = nullptr;
    }

    m_device->waitForSubmission(&m_presentStatus);
    m_device->waitForIdle();

    // Release primary swap chain ownership so the next one can take over.
    {
      std::lock_guard<std::mutex> lk(g_primaryMutex);
      if (g_primarySwapChain == this) {
        g_primarySwapChain = nullptr;
        // A chain destroyed while blocked must not leave capture paused.
        D3D11Rtx::SetPresentBlocked(false);
      }
    }
    
    if (m_backBuffer)
      m_backBuffer->ReleasePrivate();

    DestroyFrameLatencyEvent();
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::QueryInterface(
          REFIID                  riid,
          void**                  ppvObject) {
    if (ppvObject == nullptr)
      return E_POINTER;

    InitReturnPtr(ppvObject);

    if (riid == __uuidof(IUnknown)
     || riid == __uuidof(IDXGIVkSwapChain)) {
      *ppvObject = ref(this);
      return S_OK;
    }

    Logger::warn("D3D11SwapChain::QueryInterface: Unknown interface query");
    return E_NOINTERFACE;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::GetDesc(
          DXGI_SWAP_CHAIN_DESC1*    pDesc) {
    *pDesc = m_desc;
    return S_OK;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::GetAdapter(
          REFIID                    riid,
          void**                    ppvObject) {
    return m_dxgiDevice->GetParent(riid, ppvObject);
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::GetDevice(
          REFIID                    riid,
          void**                    ppDevice) {
    return m_dxgiDevice->QueryInterface(riid, ppDevice);
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::GetImage(
          UINT                      BufferId,
          REFIID                    riid,
          void**                    ppBuffer) {
    InitReturnPtr(ppBuffer);

    if (BufferId > 0) {
      Logger::err("D3D11: GetImage: BufferId > 0 not supported");
      return DXGI_ERROR_UNSUPPORTED;
    }

    return m_backBuffer->QueryInterface(riid, ppBuffer);
  }


  UINT STDMETHODCALLTYPE D3D11SwapChain::GetImageIndex() {
    return 0;
  }


  UINT STDMETHODCALLTYPE D3D11SwapChain::GetFrameLatency() {
    return m_frameLatency;
  }


  HANDLE STDMETHODCALLTYPE D3D11SwapChain::GetFrameLatencyEvent() {
    return m_frameLatencyEvent;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::ChangeProperties(
    const DXGI_SWAP_CHAIN_DESC1*  pDesc) {

    m_dirty |= m_desc.Format      != pDesc->Format
            || m_desc.Width       != pDesc->Width
            || m_desc.Height      != pDesc->Height
            || m_desc.BufferCount != pDesc->BufferCount
            || m_desc.Flags       != pDesc->Flags;

    m_desc = *pDesc;
    CreateBackBuffer();
    return S_OK;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::SetPresentRegion(
    const RECT*                     pRegion) {
    // TODO implement
    return E_NOTIMPL;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::SetGammaControl(
          UINT                      NumControlPoints,
    const DXGI_RGB*                 pControlPoints) {
    bool isIdentity = true;

    if (NumControlPoints > 1) {
      std::array<DxvkGammaCp, 1025> cp;

      if (NumControlPoints > cp.size())
        return E_INVALIDARG;
      
      for (uint32_t i = 0; i < NumControlPoints; i++) {
        uint16_t identity = MapGammaControlPoint(float(i) / float(NumControlPoints - 1));

        cp[i].r = MapGammaControlPoint(pControlPoints[i].Red);
        cp[i].g = MapGammaControlPoint(pControlPoints[i].Green);
        cp[i].b = MapGammaControlPoint(pControlPoints[i].Blue);
        cp[i].a = 0;

        isIdentity &= cp[i].r == identity
                   && cp[i].g == identity
                   && cp[i].b == identity;
      }

      if (!isIdentity)
        m_blitter->setGammaRamp(NumControlPoints, cp.data());
    }

    if (isIdentity)
      m_blitter->setGammaRamp(0, nullptr);

    return S_OK;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::SetFrameLatency(
          UINT                      MaxLatency) {
    if (MaxLatency == 0 || MaxLatency > DXGI_MAX_SWAP_CHAIN_BUFFERS)
      return DXGI_ERROR_INVALID_CALL;

    if (m_frameLatencyEvent) {
      // Windows DXGI does not seem to handle the case where the new maximum
      // latency is less than the current value, and some games relying on
      // this behaviour will hang if we attempt to decrement the semaphore.
      // Thus, only increment the semaphore as necessary.
      if (MaxLatency > m_frameLatency)
        ReleaseSemaphore(m_frameLatencyEvent, MaxLatency - m_frameLatency, nullptr);
    }

    m_frameLatency = MaxLatency;
    return S_OK;
  }


  HRESULT STDMETHODCALLTYPE D3D11SwapChain::Present(
          UINT                      SyncInterval,
          UINT                      PresentFlags,
    const DXGI_PRESENT_PARAMETERS*  pPresentParameters) {
    // NV-DXVK [Perf.PresentWall]: splits the frame into the two halves nothing
    // else in this tree measures.
    //
    //   outsideMs = end of the previous Present -> entry to this one. This is
    //               the game's own frame: simulation, its thread pool, its
    //               D3D11 call stream. DXVK cannot see inside it.
    //   insideMs  = the duration of this Present call, which contains Remix's
    //               whole injection and the blit.
    //
    // Their sum IS the frame. Nsight measured the frame at ~165 ms with only
    // ~50 ms of GPU work and a ~105 ms GPU-idle window, while DXVK's own CPU
    // counters ([Perf.Entry] 1.8 ms, totalInjectUs ~6 ms) account for almost
    // nothing - so the missing time is in one of these two, and this says which
    // without any further inference.
    //
    // A CPU-sampled capture showed the game process's stacks dominated by
    // tier0.dll (Source's threading library, 283,542 sampled stacks) and kernel
    // sync, with 3,229 context switches and 237 Sleep() calls per frame. If
    // outsideMs owns the frame, that is where the fix belongs and every
    // remaining Remix-side GPU optimisation is wasted effort.
    {
      static std::atomic<uint64_t> s_frames { 0 };
      static std::atomic<uint64_t> s_outsideNs { 0 };
      static std::atomic<uint64_t> s_outsideMaxNs { 0 };
      static std::atomic<uint64_t> s_insideNs { 0 };
      static std::atomic<uint64_t> s_insideMaxNs { 0 };
      static std::atomic<uint64_t> s_lastPresentEndNs { 0 };
      static std::atomic<uint64_t> s_windowStartNs { 0 };
      static const auto s_epoch = dxvk::high_resolution_clock::now();

      const uint64_t nowNs = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
        dxvk::high_resolution_clock::now() - s_epoch).count());

      // [Perf.Boundary]: publish Present's entry/exit on the steady_clock epoch
      // shared with the entry-point hooks, so the frame-boundary gap they
      // measure can be split at this call. Separate from nowNs above, which is
      // relative to this function's own epoch.
      vanish_diag::g_presentEnterNs.store(vanish_diag::steadyNowNs(), std::memory_order_relaxed);
      vanish_diag::g_presentTid.store(uint32_t(GetCurrentThreadId()), std::memory_order_relaxed);

      const uint64_t prevEnd = s_lastPresentEndNs.load(std::memory_order_relaxed);
      if (prevEnd != 0ull && nowNs > prevEnd) {
        const uint64_t outNs = nowNs - prevEnd;
        s_outsideNs.fetch_add(outNs, std::memory_order_relaxed);
        uint64_t prevMax = s_outsideMaxNs.load(std::memory_order_relaxed);
        while (outNs > prevMax
            && !s_outsideMaxNs.compare_exchange_weak(prevMax, outNs, std::memory_order_relaxed)) { }
      }

      // Scope guard: Present has several early-return paths (DXGI_PRESENT_TEST,
      // device-lost), and a gap measured from a Present we never timed the end
      // of would silently inflate outsideMs. Recording the end in a destructor
      // makes every exit path correct.
      struct PresentWallScope {
        uint64_t startNs;
        const dxvk::high_resolution_clock::time_point& epoch;
        std::atomic<uint64_t>& insideTotal;
        std::atomic<uint64_t>& insideMax;
        std::atomic<uint64_t>& lastEnd;
        std::atomic<uint64_t>& frames;

        ~PresentWallScope() {
          // [Perf.Boundary]: stamped in the destructor so every early-return
          // path out of Present still publishes an exit time.
          vanish_diag::g_presentExitNs.store(vanish_diag::steadyNowNs(), std::memory_order_relaxed);

          const uint64_t endNs = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
            dxvk::high_resolution_clock::now() - epoch).count());
          const uint64_t inNs = endNs - startNs;

          insideTotal.fetch_add(inNs, std::memory_order_relaxed);
          lastEnd.store(endNs, std::memory_order_relaxed);
          frames.fetch_add(1, std::memory_order_relaxed);

          uint64_t prevMax = insideMax.load(std::memory_order_relaxed);
          while (inNs > prevMax
              && !insideMax.compare_exchange_weak(prevMax, inNs, std::memory_order_relaxed)) { }
        }
      } presentWallScope { nowNs, s_epoch, s_insideNs, s_insideMaxNs, s_lastPresentEndNs, s_frames };

      uint64_t windowStart = s_windowStartNs.load(std::memory_order_relaxed);
      if (windowStart == 0ull) {
        s_windowStartNs.compare_exchange_strong(windowStart, nowNs, std::memory_order_relaxed);
      } else if (nowNs - windowStart >= 5000000000ull
              && s_windowStartNs.compare_exchange_strong(windowStart, nowNs, std::memory_order_relaxed)) {
        const double   windowS = double(nowNs - windowStart) / 1.0e9;
        const uint64_t frames  = s_frames.exchange(0, std::memory_order_relaxed);
        const double   fSafe   = frames ? double(frames) : 1.0;

        Logger::warn(str::format(
          "[Perf.PresentWall] window=", windowS, "s",
          " frames=", frames,
          " frameMsAvg=", (windowS * 1000.0) / fSafe,
          " outsideMsPerFrame=", (double(s_outsideNs.exchange(0, std::memory_order_relaxed)) / 1.0e6) / fSafe,
          " outsideMsMax=", double(s_outsideMaxNs.exchange(0, std::memory_order_relaxed)) / 1.0e6,
          " insideMsPerFrame=", (double(s_insideNs.exchange(0, std::memory_order_relaxed)) / 1.0e6) / fSafe,
          " insideMsMax=", double(s_insideMaxNs.exchange(0, std::memory_order_relaxed)) / 1.0e6,
          " presentTid=", uint32_t(GetCurrentThreadId())));
      }
    }

    auto options = m_parent->GetOptions();

    if (options->syncInterval >= 0)
      SyncInterval = options->syncInterval;

    if (!(PresentFlags & DXGI_PRESENT_TEST)) {
      bool vsync = SyncInterval != 0;

      m_dirty |= vsync != m_vsync;
      m_vsync  = vsync;

      // NV-DXVK: latch the Remix vsync state from the implicit swapchain on
      // first present. RtxOptions::enableVsyncState starts as
      // WaitingForImplicitSwapchain and is meant to be resolved once the app
      // creates its device + swapchain. The D3D11 path never latched it, so
      // it stayed WaitingForImplicitSwapchain forever and opening the
      // developer menu tripped the assert in ImGUI::showVsyncOptions.
      // If the user explicitly set rtx.enableVsync, the option's onChange
      // handler already resolved enableVsyncState, so this no-ops.
      if (RtxOptions::enableVsyncState == EnableVsync::WaitingForImplicitSwapchain) {
        RtxOptions::enableVsyncState = m_vsync ? EnableVsync::On : EnableVsync::Off;
      }
    }

    if (m_presenter == nullptr)
      CreatePresenter();

    HRESULT hr = S_OK;

    if (!m_presenter->hasSwapChain()) {
      RecreateSwapChain(m_vsync);
      m_dirty = false;
    }

    if (!m_presenter->hasSwapChain()) {
      hr = DXGI_STATUS_OCCLUDED;

      // [NoPresentGate]: no EndFrame will run, so stop capturing draws for one.
      // Cleared in PresentImage, right after the EndFrame that ends the pause.
      bool isPrimary = false;
      {
        std::lock_guard<std::mutex> lk(g_primaryMutex);
        isPrimary = (g_primarySwapChain == this);
      }
      if (isPrimary) {
        D3D11Rtx::SetPresentBlocked(true);

        // Keep live.conf and the reload point working while minimised. The
        // config is normally polled by injectRTX, which does not run now; same
        // thread and same order as there.
        if (!(PresentFlags & DXGI_PRESENT_TEST) && m_device->getDeviceStatus() == VK_SUCCESS) {
          Com<ID3D11DeviceContext> deviceContext = nullptr;
          m_parent->GetImmediateContext(&deviceContext);
          auto immediateContext = static_cast<D3D11ImmediateContext*>(deviceContext.ptr());
          {
            auto lock = immediateContext->LockContext();
            immediateContext->EmitCs([cDevice = m_device](DxvkContext*) {
              LiveTweak::get().update();
              RtxOptionManager::applyPendingValues(cDevice.ptr(), false);
            });
            immediateContext->FlushCsChunk();
          }
          RecycleReloadableState();
        }
      }
    }

    if (m_device->getDeviceStatus() != VK_SUCCESS)
      hr = DXGI_ERROR_DEVICE_RESET;

    if ((PresentFlags & DXGI_PRESENT_TEST) || hr != S_OK)
      return hr;

    if (std::exchange(m_dirty, false))
      RecreateSwapChain(m_vsync);
    
    try {
      PresentImage(SyncInterval);
      RecycleReloadableState();
    } catch (const DxvkError& e) {
      Logger::err(e.message());
      hr = E_FAIL;
    }

    return hr;
  }


  void STDMETHODCALLTYPE D3D11SwapChain::NotifyModeChange(
          BOOL                      Windowed,
    const DXGI_MODE_DESC*           pDisplayMode) {
    if (Windowed || !pDisplayMode) {
      // Display modes aren't meaningful in windowed mode
      m_displayRefreshRate = 0.0;
    } else {
      DXGI_RATIONAL rate = pDisplayMode->RefreshRate;
      m_displayRefreshRate = double(rate.Numerator) / double(rate.Denominator);
    }

    if (m_presenter != nullptr)
      m_presenter->setFrameRateLimiterRefreshRate(m_displayRefreshRate);
  }


  // THE RELOAD POINT. After PresentImage rather than inside EndFrame, because
  // PresentImage still emits CS work and a queue submit after EndFrame returns,
  // and because EndFrame is itself one of the functions a patch would replace.
  // Here no D3D11Rtx frame is on this thread's stack.
  //
  // Order matters: the CS thread feeds the submission queue, so it has to be
  // empty before the device wait means anything. Costs a few compares until
  // rtx.liveTweak.recycleState changes or a code patch is ready, and then one
  // full stall.
  //
  // NOT DRAINED: the engine's own threads, which enter our hooks whenever they
  // like. Live++ swaps a function's code safely under a running thread, and
  // nothing recycled here is reachable from a hook, so neither needs them held.
  // Recycling a type that a hook reads would: do not give a cache that a hook
  // touches a livestate wrapper.
  //
  // What is rebuilt: the scene (SceneManager and all it owns), D3D11Rtx, and
  // every static wrapped by rtx_live_state.h. The scene refills from the next
  // frame's draws, as after a level change.
  void D3D11SwapChain::RecycleReloadableState() {
    {
      std::lock_guard<std::mutex> lk(g_primaryMutex);
      if (g_primarySwapChain != this)
        return;   // a request stays pending for the chain that owns the frame
    }

    static const bool s_started = []() { livepp::start(); return true; }();
    (void) s_started;

    static int s_lastPatchRequest = LiveTweak::patchCode();
    const int patchRequest = LiveTweak::patchCode();
    if (patchRequest != s_lastPatchRequest) {
      s_lastPatchRequest = patchRequest;
      livepp::requestReload();
    }

    static int s_lastRequest = LiveTweak::recycleState();
    const int request = LiveTweak::recycleState();
    const bool patchReady = livepp::patchReady() && LiveTweak::patchApproved() == patchRequest;
    if (request == s_lastRequest && !patchReady)
      return;

    Com<ID3D11DeviceContext> deviceContext = nullptr;
    m_parent->GetImmediateContext(&deviceContext);
    auto immediateContext = static_cast<D3D11ImmediateContext*>(deviceContext.ptr());

    const auto t0 = std::chrono::steady_clock::now();
    immediateContext->SynchronizeCsThread(DxvkCsThread::SynchronizeAll);
    const auto t1 = std::chrono::steady_clock::now();
    immediateContext->SynchronizeDevice();
    const auto t2 = std::chrono::steady_clock::now();
    DxvkObjects* const common = immediateContext->m_device->getCommon();
    const size_t rtxSize = immediateContext->m_rtxBlock.size();
    const size_t sceneSize = common->sceneSize();
    const bool ok = common->teardownScene();
    uint32_t caches = 0;
    if (ok) {
      // Destroying it joins the geometry workers, and their thread_local caches
      // go with them. That leaves this thread's and the CS thread's.
      immediateContext->m_rtxBlock.destroy();
      immediateContext->EmitCs([&caches](DxvkContext*) { caches += livestate::resetThread(); });
      immediateContext->SynchronizeCsThread(DxvkCsThread::SynchronizeAll);
      caches += livestate::resetThread() + livestate::resetShared();
    }
    const auto t3 = std::chrono::steady_clock::now();
    // The old code has destroyed what it built; the new code builds it again.
    if (ok && patchReady)
      livepp::applyPatch();
    const auto t4 = std::chrono::steady_clock::now();
    if (ok) {
      livestate::createShared();
      common->rebuildScene();
      immediateContext->m_rtxBlock.create(immediateContext);
      immediateContext->m_rtx.Initialize();
      // The game binds only what changes, so a slot the old code damaged would stay damaged.
      immediateContext->RestoreState();
    }
    const auto t5 = std::chrono::steady_clock::now();

    // Refused means a frame is mid-collection: leave the request pending and
    // try again after the next present.
    if (ok)
      s_lastRequest = request;

    const auto us = [](auto a, auto b) {
      return std::chrono::duration_cast<std::chrono::microseconds>(b - a).count();
    };
    Logger::warn(str::format(
      "[StateRecycle] minimised=", (m_presenter->hasSwapChain() ? 0 : 1), " request=", request, (ok ? " done" : " REFUSED (frame in progress or assets loading)"),
      " csDrainUs=", us(t0, t1), " gpuIdleUs=", us(t1, t2), " teardownUs=", us(t2, t3),
      " patch=", (ok && patchReady ? 1 : 0), " patchUs=", us(t3, t4), " rebuildUs=", us(t4, t5),
      " caches=", caches, " sizeof D3D11Rtx=", rtxSize, "->", immediateContext->m_rtxBlock.size(),
      " SceneManager=", sceneSize, "->", common->sceneSize(),
      "  | next [XfChain] line must restart chain= from near 0"));
  }


  HRESULT D3D11SwapChain::PresentImage(UINT SyncInterval) {
    Com<ID3D11DeviceContext> deviceContext = nullptr;
    m_parent->GetImmediateContext(&deviceContext);

    auto immediateContext = static_cast<D3D11ImmediateContext*>(deviceContext.ptr());

    // Determine primary swap chain BEFORE flush.
    // Only the primary drives RT frame boundaries and the Remix overlay.
    // A chain whose context has draws steals primary — ensures EndFrame,
    // draws, and injectRTX share one CS thread.
    bool isPrimary = false;
    bool stole = false;
    {
      std::lock_guard<std::mutex> lk(g_primaryMutex);
      const bool thisHasDraws = (immediateContext->m_rtx.getDrawCallID() > 0);
      if (g_primarySwapChain == nullptr) {
        g_primarySwapChain = this;
        stole = true;
      } else if (g_primarySwapChain != this && thisHasDraws) {
        g_primarySwapChain = this;
        stole = true;
      }
      isPrimary = (g_primarySwapChain == this);
    }

    if (stole) {
      Logger::info(str::format("[D3D11SwapChain] Primary claimed: HWND=", (uintptr_t)m_window,
        " draws=", immediateContext->m_rtx.getDrawCallID(),
        " ", m_desc.Width, "x", m_desc.Height,
        " this=", (uintptr_t)this));
    }

    // NV-DXVK: Publish the current m_swapImage to D3D11Rtx BEFORE EndFrame
    // so the next frame's first UI-texture-tagged draw
    // (MaybeEarlyInjectForUITexture) can pass it as injectRTX's target
    // image. m_swapImage is stable until the swap chain is recreated
    // (resize), so this is a cheap pointer-compare no-op after the first
    // present; it re-logs on actual resize.
    if (isPrimary) {
      immediateContext->m_rtx.SetSwapchainBackbuffer(m_swapImage);
    }

    // EndFrame BEFORE Flush — EndFrame emits injectRTX to the CS queue;
    // the Flush below submits those RT commands to the GPU so the backbuffer
    // contains the ray-traced composite when the blitter copies it to the
    // Vulkan swap chain image.
    if (isPrimary) {
      // [NativePicture]: the reference to compare Remix against. Setting
      // rtx.liveTweak.screenshot to a new NEGATIVE value lets the game raster by itself, as
      // it does while minimised, long enough for its exposure to settle; its finished
      // picture is saved as Screenshots/nativeImage_<n>_<frames left>.dds, then ray tracing goes on.
      static int s_lastRequest = LiveTweak::screenshot();
      static uint32_t s_nativeFrames = 0;
      if (s_nativeFrames > 0) {
        // Four pictures along the way: equal ones mean the exposure had settled.
        if (--s_nativeFrames % 150 == 0)
          immediateContext->EmitCs([cImage = m_swapImage, cName = str::format("nativeImage_", -s_lastRequest, "_", s_nativeFrames, ".dds")](DxvkContext* ctx) {
            ctx->getCommonObjects()->metaExporter().dumpImageToFile(ctx, "./Screenshots/", cName, cImage);
          });
      } else {
        immediateContext->m_rtx.EndFrame(m_swapImage);
        const int request = LiveTweak::screenshot();
        // From 0 is live.conf being read for the first time, with the last session's request still in it.
        const int before = std::exchange(s_lastRequest, request);
        if (before != request && before != 0 && request < 0)
          s_nativeFrames = 600;
      }
      D3D11Rtx::SetPresentBlocked(s_nativeFrames > 0);
      // NV-DXVK [Perf.SpinAge]: after this frame's injectRTX, before the Flush
      // that submits it -- marks the end of this frame's GPU work.
      immediateContext->NotifyPresent();
    }

    // Flush all pending CS work: game draw commands AND (if primary) the
    // injectRTX RT blit.  After this, m_swapImage holds the composited image.
    immediateContext->Flush();

    // Bump our frame id.
    ++m_frameId;
    
    for (uint32_t i = 0; i < SyncInterval || i < 1; i++) {
      SynchronizePresent();

      if (!m_presenter->hasSwapChain())
        return DXGI_STATUS_OCCLUDED;

      // Presentation semaphores and WSI swap chain image
      vk::PresenterInfo info = m_presenter->info();
      vk::PresenterSync sync;

      uint32_t imageIndex = 0;

      VkResult status = m_presenter->acquireNextImage(sync, imageIndex);

      uint32_t acquireRetries = 0;
      while (status != VK_SUCCESS) {
        RecreateSwapChain(m_vsync);

        if (!m_presenter->hasSwapChain())
          return DXGI_STATUS_OCCLUDED;
        
        info = m_presenter->info();
        status = m_presenter->acquireNextImage(sync, imageIndex);

        if (status == VK_SUBOPTIMAL_KHR)
          break;

        // Bail out after a few retries — the surface keeps invalidating
        // (window backgrounded, minimized, or being resized).  The caller
        // will retry on the next Present call.
        if (++acquireRetries > 3)
          return DXGI_STATUS_OCCLUDED;
      }

      // Resolve back buffer if it is multisampled. We
      // only have to do it only for the first frame.
      m_context->beginRecording(
        m_device->createCommandList());
      
      m_blitter->presentImage(m_context.ptr(),
        m_imageViews.at(imageIndex), VkRect2D(),
        m_swapImageView, VkRect2D());

      // NV-DXVK [Coverage] FinalGrid: record a raw readback of the final
      // backbuffer into the present command list (before it is submitted in
      // SubmitPresent). m_swapImage already holds the fully-composited frame.
      CaptureFinalGrid();

      if (m_hud != nullptr)
        m_hud->render(m_context, info.format, info.imageExtent);

      if (isPrimary) {
        // Ensure our WndProc hook is installed and points to THIS swap chain.
        // Needed when: (a) game replaced our hook, or (b) a previous primary's
        // destructor restored the original WndProc before this chain took over.
        {
          std::lock_guard<std::mutex> lk(g_d3d11WndProcMutex);
          WNDPROC current = reinterpret_cast<WNDPROC>(GetWindowLongPtrW(m_window, GWLP_WNDPROC));
          if (current != D3D11SwapChainWndProc) {
            m_prevWndProc = current;
            SetWindowLongPtrW(m_window, GWLP_WNDPROC, reinterpret_cast<LONG_PTR>(D3D11SwapChainWndProc));
          }
          g_d3d11WndProcMap[m_window] = this;
        }

        // Render Remix ImGui overlay onto the swap image (primary only).
        // Commit deferred RtxOption changes (e.g. showUI from Alt+X) on the
        // main thread.  injectRTX on the CS thread has early returns that can
        // skip applyPendingValues entirely, so we must commit here.
        RtxOptionManager::applyPendingValues(m_device.ptr(), false);
        auto& gui = m_device->getCommon()->getImgui();
        // Upstream's ImGUI::render reads the window from DxvkObjects; publish
        // this swapchain's window first so the overlay binds to the right HWND.
        m_context->getCommonObjects()->setWindowHandle(m_window);
        gui.render(m_context, info.imageExtent);
      }

      if (i + 1 >= SyncInterval)
        m_context->signal(m_frameLatencySignal, m_frameId);

      if (isPrimary) {
        // Register the acquired swapchain image as the present target.
        immediateContext->m_rtx.OnPresent(m_imageViews.at(imageIndex)->image());
      }

      SubmitPresent(immediateContext, sync, i, isPrimary);
    }

    SyncFrameLatency();
    return S_OK;
  }


  void D3D11SwapChain::SubmitPresent(
          D3D11ImmediateContext*  pContext,
    const vk::PresenterSync&      Sync,
          uint32_t                FrameId,
          bool                    IsPrimary) {
    auto lock = pContext->LockContext();

    // Present from CS thread so that we don't
    // have to synchronize with it first.
    m_presentStatus.result = VK_NOT_READY;

    pContext->EmitCs([this,
      cFrameId     = FrameId,
      cSync        = Sync,
      cHud         = m_hud,
      cIsPrimary   = IsPrimary,
      cCommandList = m_context->endRecording()
    ] (DxvkContext* ctx) {
      m_device->submitCommandList(cCommandList,
        cSync.acquire, cSync.present);

      if (cHud != nullptr && !cFrameId)
        cHud->update(0);

      m_device->presentImage(0, false, 0, m_presenter, &m_presentStatus);

      // Only the primary chain advances the Remix frame counter.  Secondary
      // chains (video/loading) present their own images but must not bump
      // getCurrentFrameId() — that would desynchronize the camera validity
      // check in injectRTX and cause "not detecting a valid camera" errors.
      if (cIsPrimary) {
        m_device->incrementPresentCount();
        // NV-DXVK: Throttled — was firing every present, which on loading
        // screens running at 400+ FPS generated 400+ log lines per second
        // on the CS thread.  Combined with similar-rate per-frame blocks
        // from D3D11Rtx::EndFrame (see sDropPresent comment there) this
        // pushed the CS thread's mutex-guarded Logger writes over the
        // syscall budget and the game appeared to hang on the loading
        // screen. 1/64 gives roughly one line per visible second at
        // typical fast-loading FPS, still enough to monitor frameId
        // progress.
        const uint32_t fid = m_device->getCurrentFrameId();
        if ((fid & 0x3F) == 0) {
          Logger::info(str::format(
            "[D3D11SwapChain] CS incrementPresentCount: newFrameId=", fid));
        }
      }
    });

    if (IsPrimary)   // the render thread counts the same frame in the commands above
      D3D11Rtx::s_gameFrame.fetch_add(1u, std::memory_order_relaxed);

    pContext->FlushCsChunk();
  }


  void D3D11SwapChain::SynchronizePresent() {
    // Recreate swap chain if the previous present call failed
    VkResult status = m_device->waitForSubmission(&m_presentStatus);

    if (status != VK_SUCCESS)
      RecreateSwapChain(m_vsync);
  }


  // NV-DXVK [Coverage] FinalGrid: raw, no-threshold per-pixel readout of the
  // FINAL presented backbuffer (after TF2's native composite chain). Reads the
  // literal swapchain image, so it is immune to the RT surfaceIndex/VS
  // attribution aliasing that the other Coverage probes suffer from. Records an
  // image->host-buffer copy into m_context (submitted with the present), then an
  // async task waits on a fence and logs a 32x18 grid of (r,g,b) per cell.
  void D3D11SwapChain::CaptureFinalGrid() {
    // Gated behind tf2HeavyProbes (default OFF): this does an ~8MB backbuffer
    // readback + an 18-row grid log EVERY present — a per-frame stall/log-flood
    // that hangs the game. logSurfaceCoverage alone keeps the cheap [ShipBox];
    // the heavy FinalGrid only runs when tf2HeavyProbes is explicitly enabled.
    if (!RtxOptions::logSurfaceCoverage() || !RtxOptions::tf2HeavyProbes())
      return;
    if (m_swapImage == nullptr)
      return;
    // Capture EVERY present: the artifact we're chasing is a transient flash
    // (full-width, partial-height, not reliably reproducible), so a throttled
    // sampler skips over it. Every-frame readback is heavier (~8MB copy/frame)
    // — intended for short repro sessions, not always-on. m_finalGridFrameCounter
    // is still bumped so the cadence can be re-throttled here trivially later.
    ++m_finalGridFrameCounter;

    const auto& info = m_swapImage->info();
    const uint32_t W = info.extent.width;
    const uint32_t H = info.extent.height;
    if (W == 0u || H == 0u)
      return;

    // Only the common 32bpp UNORM/SRGB backbuffer formats are decoded here.
    const VkFormat fmt = info.format;
    const bool isBGRA = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    const bool isRGBA = (fmt == VK_FORMAT_R8G8B8A8_UNORM || fmt == VK_FORMAT_R8G8B8A8_SRGB);
    if (!isBGRA && !isRGBA) {
      static bool sWarned = false;
      if (!sWarned) {
        sWarned = true;
        Logger::info(str::format(
          "[Coverage] FinalGrid: unsupported backbuffer format ", uint32_t(fmt),
          " — add a decoder to CaptureFinalGrid()."));
      }
      return;
    }

    const VkDeviceSize rowBytes = VkDeviceSize(W) * 4u;
    const VkDeviceSize total    = rowBytes * VkDeviceSize(H);

    if (m_finalGridBuffer == nullptr || m_finalGridBuffer->info().size < total) {
      DxvkBufferCreateInfo bufInfo {};
      bufInfo.size   = total;
      bufInfo.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bufInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
      bufInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
      m_finalGridBuffer = m_device->createBuffer(bufInfo,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
        VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
        DxvkMemoryStats::Category::RTXBuffer, "FinalGrid Readback");
    }
    if (m_finalGridSignal == nullptr)
      m_finalGridSignal = new sync::Fence();

    VkImageSubresourceLayers subres {};
    subres.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    subres.mipLevel       = 0;
    subres.baseArrayLayer = 0;
    subres.layerCount     = 1;

    // copyImageToBuffer performs the source-image layout acquire internally.
    // rowAlignment=4 => tightly-packed W*4 row pitch (matches the CPU read below).
    m_context->copyImageToBuffer(
      m_finalGridBuffer, 0, 4u, 4u,
      m_swapImage, subres, VkOffset3D { 0, 0, 0 }, VkExtent3D { W, H, 1u });

    m_context->emitMemoryBarrier(0,
      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_HOST_BIT,     VK_ACCESS_HOST_READ_BIT);

    const uint64_t sv = ++m_finalGridSignalValue;
    m_context->signal(m_finalGridSignal, sv);

    Rc<DxvkBuffer>  buf     = m_finalGridBuffer;
    Rc<sync::Fence> sig     = m_finalGridSignal;
    const uint32_t  frameId = m_device->getCurrentFrameId();

    // Reap completed tasks so the vector does not grow unbounded.
    for (auto it = m_finalGridTasks.begin(); it != m_finalGridTasks.end();) {
      if (it->valid() && it->wait_for(std::chrono::seconds(0)) == std::future_status::ready)
        it = m_finalGridTasks.erase(it);
      else
        ++it;
    }

    m_finalGridTasks.push_back(std::async(std::launch::async,
      [buf, sig, sv, W, H, rowBytes, isBGRA, frameId]() {
        sig->wait(sv);
        const uint8_t* base = reinterpret_cast<const uint8_t*>(buf->mapPtr(0));
        if (base == nullptr)
          return;
        constexpr uint32_t COLS = 32u, ROWS = 18u;
        for (uint32_t row = 0u; row < ROWS; ++row) {
          const uint32_t y = ((row * 2u + 1u) * H) / (ROWS * 2u);
          std::string line;
          for (uint32_t col = 0u; col < COLS; ++col) {
            const uint32_t x = ((col * 2u + 1u) * W) / (COLS * 2u);
            const uint8_t* px = base + VkDeviceSize(y) * rowBytes + VkDeviceSize(x) * 4u;
            const uint32_t r = isBGRA ? px[2] : px[0];
            const uint32_t g = px[1];
            const uint32_t b = isBGRA ? px[0] : px[2];
            line += str::format(" (", r, ",", g, ",", b, ")");
          }
          Logger::info(str::format("[Coverage] FinalGrid f=", frameId, " row=", row, line));
        }
      }));
  }


  void D3D11SwapChain::RecreateSwapChain(BOOL Vsync) {
    // Ensure that we can safely destroy the swap chain
    m_device->waitForSubmission(&m_presentStatus);
    m_device->waitForIdle();

    m_presentStatus.result = VK_SUCCESS;

    vk::PresenterDesc presenterDesc;
    presenterDesc.imageExtent     = { m_desc.Width, m_desc.Height };
    presenterDesc.imageCount      = PickImageCount(m_desc.BufferCount + 1);
    presenterDesc.numFormats      = PickFormats(m_desc.Format, presenterDesc.formats);
    presenterDesc.numPresentModes = PickPresentModes(Vsync, presenterDesc.presentModes);
    presenterDesc.fullScreenExclusive = PickFullscreenMode();

    if (m_presenter->recreateSwapChain(presenterDesc) != VK_SUCCESS)
      throw DxvkError("D3D11SwapChain: Failed to recreate swap chain");
    
    CreateRenderTargetViews();
  }


  void D3D11SwapChain::CreateFrameLatencyEvent() {
    m_frameLatencySignal = new sync::CallbackFence(m_frameId);

    if (m_desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT)
      m_frameLatencyEvent = CreateSemaphore(nullptr, m_frameLatency, DXGI_MAX_SWAP_CHAIN_BUFFERS, nullptr);
  }


  void D3D11SwapChain::CreatePresenter() {
    DxvkDeviceQueue graphicsQueue = m_device->queues().graphics;

    vk::PresenterDevice presenterDevice;
    presenterDevice.queueFamily   = graphicsQueue.queueFamily;
    presenterDevice.queue         = graphicsQueue.queueHandle;
    presenterDevice.adapter       = m_device->adapter()->handle();
    presenterDevice.features.fullScreenExclusive = m_device->extensions().extFullScreenExclusive;

    vk::PresenterDesc presenterDesc;
    presenterDesc.imageExtent     = { m_desc.Width, m_desc.Height };
    presenterDesc.imageCount      = PickImageCount(m_desc.BufferCount + 1);
    presenterDesc.numFormats      = PickFormats(m_desc.Format, presenterDesc.formats);
    presenterDesc.numPresentModes = PickPresentModes(false, presenterDesc.presentModes);
    presenterDesc.fullScreenExclusive = PickFullscreenMode();

    m_presenter = new vk::Presenter(m_window,
      m_device->adapter()->vki(),
      m_device->vkd(),
      presenterDevice,
      presenterDesc);
    
    m_presenter->setFrameRateLimit(m_parent->GetOptions()->maxFrameRate);
    m_presenter->setFrameRateLimiterRefreshRate(m_displayRefreshRate);

    CreateRenderTargetViews();
  }


  void D3D11SwapChain::CreateRenderTargetViews() {
    vk::PresenterInfo info = m_presenter->info();

    m_imageViews.clear();
    m_imageViews.resize(info.imageCount);

    DxvkImageCreateInfo imageInfo;
    imageInfo.type        = VK_IMAGE_TYPE_2D;
    imageInfo.format      = info.format.format;
    imageInfo.flags       = 0;
    imageInfo.sampleCount = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.extent      = { info.imageExtent.width, info.imageExtent.height, 1 };
    imageInfo.numLayers   = 1;
    imageInfo.mipLevels   = 1;
    imageInfo.usage       = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    imageInfo.stages      = 0;
    imageInfo.access      = 0;
    imageInfo.tiling      = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.layout      = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    imageInfo.shared      = VK_TRUE;

    DxvkImageViewCreateInfo viewInfo;
    viewInfo.type         = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format       = info.format.format;
    viewInfo.usage        = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    viewInfo.aspect       = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.minLevel     = 0;
    viewInfo.numLevels    = 1;
    viewInfo.minLayer     = 0;
    viewInfo.numLayers    = 1;

    for (uint32_t i = 0; i < info.imageCount; i++) {
      VkImage imageHandle = m_presenter->getImage(i).image;
      
      Rc<DxvkImage> image = new DxvkImage(
        m_device.ptr(), imageInfo, imageHandle);

      m_imageViews[i] = new DxvkImageView(
        m_device->vkd(), image, viewInfo);
    }
  }


  void D3D11SwapChain::CreateBackBuffer() {
    // Explicitly destroy current swap image before
    // creating a new one to free up resources
    if (m_backBuffer)
      m_backBuffer->ReleasePrivate();
    
    m_swapImage         = nullptr;
    m_swapImageView     = nullptr;
    m_backBuffer        = nullptr;

    // Create new back buffer
    D3D11_COMMON_TEXTURE_DESC desc;
    desc.Width              = std::max(m_desc.Width,  1u);
    desc.Height             = std::max(m_desc.Height, 1u);
    desc.Depth              = 1;
    desc.MipLevels          = 1;
    desc.ArraySize          = 1;
    desc.Format             = m_desc.Format;
    desc.SampleDesc         = m_desc.SampleDesc;
    desc.Usage              = D3D11_USAGE_DEFAULT;
    desc.BindFlags          = 0;
    desc.CPUAccessFlags     = 0;
    desc.MiscFlags          = 0;
    desc.TextureLayout      = D3D11_TEXTURE_LAYOUT_UNDEFINED;

    if (m_desc.BufferUsage & DXGI_USAGE_RENDER_TARGET_OUTPUT)
      desc.BindFlags |= D3D11_BIND_RENDER_TARGET;

    if (m_desc.BufferUsage & DXGI_USAGE_SHADER_INPUT)
      desc.BindFlags |= D3D11_BIND_SHADER_RESOURCE;

    if (m_desc.BufferUsage & DXGI_USAGE_UNORDERED_ACCESS)
      desc.BindFlags |= D3D11_BIND_UNORDERED_ACCESS;
    
    if (m_desc.Flags & DXGI_SWAP_CHAIN_FLAG_GDI_COMPATIBLE)
      desc.MiscFlags |= D3D11_RESOURCE_MISC_GDI_COMPATIBLE;
    
    DXGI_USAGE dxgiUsage = DXGI_USAGE_BACK_BUFFER;

    if (m_desc.SwapEffect == DXGI_SWAP_EFFECT_DISCARD
     || m_desc.SwapEffect == DXGI_SWAP_EFFECT_FLIP_DISCARD)
      dxgiUsage |= DXGI_USAGE_DISCARD_ON_PRESENT;

    m_backBuffer = new D3D11Texture2D(m_parent, &desc, dxgiUsage, VK_NULL_HANDLE);
    m_backBuffer->AddRefPrivate();

    m_swapImage = GetCommonTexture(m_backBuffer)->GetImage();

    // Create an image view that allows the
    // image to be bound as a shader resource.
    DxvkImageViewCreateInfo viewInfo;
    viewInfo.type       = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format     = m_swapImage->info().format;
    viewInfo.usage      = VK_IMAGE_USAGE_SAMPLED_BIT;
    viewInfo.aspect     = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.minLevel   = 0;
    viewInfo.numLevels  = 1;
    viewInfo.minLayer   = 0;
    viewInfo.numLayers  = 1;
    m_swapImageView = m_device->createImageView(m_swapImage, viewInfo);
    
    // Initialize the image so that we can use it. Clearing
    // to black prevents garbled output for the first frame.
    VkImageSubresourceRange subresources;
    subresources.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    subresources.baseMipLevel   = 0;
    subresources.levelCount     = 1;
    subresources.baseArrayLayer = 0;
    subresources.layerCount     = 1;

    VkClearColorValue clearColor;
    clearColor.float32[0] = 0.0f;
    clearColor.float32[1] = 0.0f;
    clearColor.float32[2] = 0.0f;
    clearColor.float32[3] = 0.0f;

    m_context->beginRecording(
      m_device->createCommandList());
    
    m_context->clearColorImage(
      m_swapImage, clearColor, subresources);

    m_device->submitCommandList(
      m_context->endRecording(),
      VK_NULL_HANDLE,
      VK_NULL_HANDLE);
  }


  void D3D11SwapChain::CreateBlitter() {
    m_blitter = new DxvkSwapchainBlitter(m_device);    
  }


  void D3D11SwapChain::CreateHud() {
    m_hud = hud::Hud::createHud(m_device);

    if (m_hud != nullptr)
      m_hud->addItem<hud::HudClientApiItem>("api", 1, GetApiName());
  }


  void D3D11SwapChain::DestroyFrameLatencyEvent() {
    CloseHandle(m_frameLatencyEvent);
  }


  void D3D11SwapChain::SyncFrameLatency() {
    // Wait for the sync event so that we respect the maximum frame latency
    m_frameLatencySignal->wait(m_frameId - GetActualFrameLatency());

    if (m_frameLatencyEvent) {
      m_frameLatencySignal->setCallback(m_frameId, [cFrameLatencyEvent = m_frameLatencyEvent] () {
        ReleaseSemaphore(cFrameLatencyEvent, 1, nullptr);
      });
    }
  }


  uint32_t D3D11SwapChain::GetActualFrameLatency() {
    uint32_t maxFrameLatency = m_frameLatency;

    if (!(m_desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT))
      m_dxgiDevice->GetMaximumFrameLatency(&maxFrameLatency);

    if (m_frameLatencyCap)
      maxFrameLatency = std::min(maxFrameLatency, m_frameLatencyCap);

    maxFrameLatency = std::min(maxFrameLatency, m_desc.BufferCount + 1);
    return maxFrameLatency;
  }


  uint32_t D3D11SwapChain::PickFormats(
          DXGI_FORMAT               Format,
          VkSurfaceFormatKHR*       pDstFormats) {
    uint32_t n = 0;

    switch (Format) {
      default:
        Logger::warn(str::format("D3D11SwapChain: Unexpected format: ", m_desc.Format));
        
      case DXGI_FORMAT_R8G8B8A8_UNORM:
      case DXGI_FORMAT_B8G8R8A8_UNORM: {
        pDstFormats[n++] = { VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
        pDstFormats[n++] = { VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
      } break;
      
      case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
      case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: {
        pDstFormats[n++] = { VK_FORMAT_R8G8B8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
        pDstFormats[n++] = { VK_FORMAT_B8G8R8A8_SRGB, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
      } break;
      
      case DXGI_FORMAT_R10G10B10A2_UNORM: {
        pDstFormats[n++] = { VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
        pDstFormats[n++] = { VK_FORMAT_A2R10G10B10_UNORM_PACK32, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
      } break;
      
      case DXGI_FORMAT_R16G16B16A16_FLOAT: {
        pDstFormats[n++] = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR };
      } break;
    }

    return n;
  }


  uint32_t D3D11SwapChain::PickPresentModes(
          BOOL                      Vsync,
          VkPresentModeKHR*         pDstModes) {
    uint32_t n = 0;

    if (Vsync) {
      if (m_parent->GetOptions()->tearFree == Tristate::False)
        pDstModes[n++] = VK_PRESENT_MODE_FIFO_RELAXED_KHR;
      pDstModes[n++] = VK_PRESENT_MODE_FIFO_KHR;
    } else {
      if (m_parent->GetOptions()->tearFree != Tristate::True)
        pDstModes[n++] = VK_PRESENT_MODE_IMMEDIATE_KHR;
      pDstModes[n++] = VK_PRESENT_MODE_MAILBOX_KHR;
    }

    return n;
  }


  uint32_t D3D11SwapChain::PickImageCount(
          UINT                      Preferred) {
    int32_t option = m_parent->GetOptions()->numBackBuffers;
    return option > 0 ? uint32_t(option) : uint32_t(Preferred);
  }


  VkFullScreenExclusiveEXT D3D11SwapChain::PickFullscreenMode() {
    return m_desc.Flags & DXGI_SWAP_CHAIN_FLAG_ALLOW_MODE_SWITCH
      ? VK_FULL_SCREEN_EXCLUSIVE_ALLOWED_EXT
      : VK_FULL_SCREEN_EXCLUSIVE_DISALLOWED_EXT;
  }


  std::string D3D11SwapChain::GetApiName() const {
    Com<IDXGIDXVKDevice> device;
    m_parent->QueryInterface(__uuidof(IDXGIDXVKDevice), reinterpret_cast<void**>(&device));

    uint32_t apiVersion = device->GetAPIVersion();
    uint32_t featureLevel = m_parent->GetFeatureLevel();

    uint32_t flHi = (featureLevel >> 12);
    uint32_t flLo = (featureLevel >> 8) & 0x7;

    return str::format("D3D", apiVersion, " FL", flHi, "_", flLo);
  }

}
