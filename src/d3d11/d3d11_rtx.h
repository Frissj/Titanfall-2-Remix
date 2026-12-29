#pragma once

#include "d3d11_include.h"
#include "d3d11_context_state.h"
#include <array>
#include <atomic>
#include <memory>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../dxvk/rtx_render/rtx_types.h"
#include "../dxvk/rtx_render/rtx_hashing.h"
#include "../dxvk/rtx_render/rtx_materials.h"
#include "../dxvk/dxvk_buffer.h"
#include "../util/util_matrix.h"
#include "../util/util_jobs.h"

namespace dxvk {

  class D3D11DeviceContext;

  struct CardDraw;      // one particle draw; in d3d11_rtx.cpp
  struct MatSnapshot;   // what FillMaterialData reads of the bound state; in d3d11_rtx.cpp

  class D3D11Rtx {
  public:
    explicit D3D11Rtx(D3D11DeviceContext* pContext);
    ~D3D11Rtx();

    // One frame's scene, listed on the game thread and handed to the render thread. In d3d11_rtx.cpp.
    struct FramePacket;

    void Initialize();
    // Returns true if the draw was captured for RT (caller should skip rasterization).
    bool OnDraw(UINT vertexCount, UINT startVertex);
    bool OnDrawIndexed(UINT indexCount, UINT startIndex, INT baseVertex);
    bool OnDrawInstanced(UINT vertexCountPerInstance, UINT instanceCount, UINT startVertex, UINT startInstance);
    bool OnDrawIndexedInstanced(UINT indexCountPerInstance, UINT instanceCount, UINT startIndex, INT baseVertex, UINT startInstance);

    // The game sends its list of all bones through UpdateSubresource. The copy says which model a draw shows: see
    // nativePropsSkipBones.
    void noteBones(const void* data, size_t size, size_t offset, size_t bufferSize);

    // Must be called with the context lock held.
    // EndFrame runs the RT pipeline writing output into backbuffer (called BEFORE recording the blit).
    void EndFrame(const Rc<DxvkImage>& backbuffer);
    // OnPresent registers the swapchain present image (called AFTER recording the blit).
    void OnPresent(const Rc<DxvkImage>& swapchainImage);

    // NV-DXVK [NoPresentGate] 2026-12-19: true while the primary swap chain has
    // no Vulkan swap chain (minimised / alt-tabbed out of exclusive fullscreen).
    // Present then returns OCCLUDED before EndFrame, but the game keeps drawing,
    // so SubmitDraw had no frame boundary: the 18:23 run took 7.28M draws in one
    // "frame" (138 s of SubmitDraw), and came back with 2,748 extra stash buffers
    // (0.39 -> 2.05 GB free), 12k -> 17k resident records, and prepScene's merge
    // at 11-18 ms instead of 4. SubmitDraw refuses capture while this is set and
    // the draws raster natively. Static: deferred contexts own their own D3D11Rtx.
    inline static std::atomic<bool> s_presentBlocked { false };
    static void SetPresentBlocked(bool blocked);

    // The number of the frame the game is making now: what DxvkDevice::getCurrentFrameId() will say when the render
    // thread gets to its commands. Asking the device here gives the render thread's frame, one or more behind.
    // Static for the same reason. ponytail: one device per process; give it to the device if there are ever two.
    inline static std::atomic<uint32_t> s_gameFrame { 0u };
    static uint32_t gameFrame() { return s_gameFrame.load(std::memory_order_relaxed); }

    uint32_t getDrawCallID() const { return m_drawCallID; }
    // NV-DXVK [Perf.SpinAge]: whether this frame's injectRTX has already been
    // emitted (the UI-texture early inject), i.e. sits ahead of anything the
    // immediate context records from here to Present.
    bool EarlyInjectFiredThisFrame() const { return m_earlyInjectFiredThisFrame; }

    // NV-DXVK: Cross-context draw-count transfer. Deferred contexts record
    // draws onto their own D3D11Rtx instance, so their m_drawCallID is
    // independent from the immediate context's.  FinishCommandList snapshots
    // the deferred counter into the D3D11CommandList and resets it (so the
    // next recording on that deferred context starts from zero); at
    // ExecuteCommandList time the immediate context accumulates the stored
    // count so D3D11Rtx::EndFrame reports the true total for the frame and
    // the kMaxConcurrentDraws throttle remains meaningful.
    void resetDrawCallID() {
      m_drawCallID = 0;
    }
    void addDrawCallID(uint32_t count) { m_drawCallID += count; }

    // NV-DXVK: Cache the swap-chain backbuffer image so the uiTextures
    // insertion hook (MaybeEarlyInjectForUITexture) has a target to pass
    // to injectRTX without reaching into the swap chain mid-draw. Called
    // once per present from D3D11SwapChain::PresentImage. Only actually
    // re-binds + logs when the underlying DxvkImage changes (resize),
    // otherwise a cheap no-op.
    void SetSwapchainBackbuffer(const Rc<DxvkImage>& backbuffer);

  private:
    // NV-DXVK: Implements the "standard Remix way" UI path that was
    // declared in rtx_options.h (rtx.uiTextures) but never actually wired
    // up in this DX11 port. On entry to SubmitDraw we scan the currently
    // bound PS SRVs; if any image hash matches RtxOptions::uiTextures()
    // and we haven't already fired this frame, we emit injectRTX into the
    // main CS chunk so the RT render+blit happens BEFORE the game's
    // subsequent UI native-raster EmitCs's (this draw and all following
    // UI draws). D3D11Rtx::EndFrame's usual tail injectRTX then hits the
    // m_frameLastInjected guard (rtx_context.cpp:491) and no-ops on the
    // CS thread, so we don't double-inject and we don't touch CS-chunk
    // ordering.
    //
    // Why hash-gated instead of heuristic: my earlier FullscreenQuad /
    // NoLayout heuristic kept tripping on post-process fullscreen quads,
    // deferring the game's own scene composition past injectRTX and
    // ending up with a black scene. User-declared texture hashes don't
    // have that ambiguity — post-process passes don't use HUD textures.
    void MaybeEarlyInjectForUITexture();

    // NV-DXVK: 64-bit prefix of the currently bound VS / PS SHA1 — same
    // bitpattern the HUD-filter log prints as vsHash/psHash, and the
    // comparison key used against rtx.uiVertexShaderHashes /
    // rtx.uiPixelShaderHashes. Member (not free function) because
    // D3D11DeviceContext::m_state is protected; D3D11Rtx is a friend.
    void GetCurrentVsPsHashes(XXH64_hash_t& outVs, XXH64_hash_t& outPs) const;

    D3D11DeviceContext*                  m_context;
    bool m_startedJobs = false;
    std::vector<std::shared_ptr<CardDraw>> m_cardDraws;        // this frame's particles, for the next packet
    std::deque<std::shared_ptr<FramePacket>> m_framePackets;   // handed to the render thread, answers not read yet. Oldest first
    // Lists this frame's scene from the engine's data and hands it to the render thread. First thing in
    // EndFrame, so the scene is committed before the ray tracing.
    void flushGeometryBatch();

    uint32_t                             m_drawCallID = 0;
    // True once ANY draw in the current frame was captured for RT.
    // Once Remix is active, ALL D3D11 rasterization is suppressed (including
    // filtered draws) because the game's native rasterization shares render
    // targets with Remix output → write hazards → corruption → TDR.
    // Reset to false each EndFrame. During menus (no RT captures), this stays
    // false and all draws rasterize normally.
    std::atomic<bool>                    m_remixActiveThisFrame { false };
    // NV-DXVK: Per-frame gate for MaybeEarlyInjectForUITexture so the
    // injectRTX lambda is emitted at most once per frame even though
    // many HUD draws will match a uiTextures entry. Reset in EndFrame.
    bool                                 m_earlyInjectFiredThisFrame = false;
    // NV-DXVK [EngineCam]: last value of g_engineMainFrame that EndFrame
    // forwarded to camera_manager via processExternalCamera. Compared each
    // EndFrame against the live counter; if equal, the trampoline didn't
    // fire this frame (e.g. menu/loading/no-world-pass) so we skip the
    // update and leave Main on its previous valid pose. Initialised to
    // UINT32_MAX so the first real capture (counter == 1) always fires.
    uint32_t                             m_lastConsumedEngineMainFrame = UINT32_MAX;
    // NV-DXVK [CamGeoLatch]: the pose the EndFrame consumer last actually fed
    // to Main, kept so a present with NO new world render (the no-advance
    // branch) re-feeds exactly that instead of a fresher live capture. Without
    // it, advance and no-advance presents would land Main at different poses
    // and reintroduce a phase jump.
    //
    // This replaced [zigzag fix B], an 8-deep delay ring that fed Main the
    // capture N engine-frames behind the newest (rtx.engineHookMainCameraFrame-
    // Delay). That compensated for the camera/geometry mismatch instead of
    // removing it. The mismatch itself is now gone: the camera is latched at
    // the frame's first draw (see g_latchPending in d3d11_rtx.cpp) so it
    // travels with the geometry it belongs to. Ring, option and delay cache
    // deleted 2026-07-30 after the fix was confirmed on screen and in the log
    // (latch=1 on 1555/1555 frames; liveEf != engFrame on 1552 of them, so the
    // old consumer was reading the wrong engine frame's camera almost always).
    //
    // Written only by the EndFrame consumer, on the same (calling) thread as
    // the rest of it, so a plain member is race-free.
    bool                                 m_engineCamLastConsumedValid = false;
    float                                m_engineCamLastConsumedW2v[16] = {};
    float                                m_engineCamLastConsumedV2p[16] = {};
    // NV-DXVK [EngineCam-Skybox]: parallel to m_lastConsumedEngineMainFrame
    // but for the 3D-skybox sub-view trampoline capture. Used by the
    // [EngineSky] diagnostic logger in EndFrame to deduplicate the
    // capture-frame counter.
    uint32_t                             m_lastConsumedEngineSkyFrame  = UINT32_MAX;
    // NV-DXVK [HUD-Option5 v4]: TF2's composite PS (1d403438f8cee21c)
    // writes its tonemapped output to the 2048x1152 R8G8B8A8_SRGB
    // backbuffer. We blit our post-tonemap RT over that image between
    // composite and the subsequent HUD rasters, so HUD layers on top
    // of our RT. `Pending` is set when the composite draw is seen and
    // consumed on the next SubmitDraw (which queues the blit lambda
    // AFTER the composite draw and BEFORE the first HUD draw on CS).
    // `ThisFrame` is a sticky copy reset in EndFrame.
    Rc<DxvkImage>                        m_compositeOutputPending;
    Rc<DxvkImage>                        m_compositeOutputThisFrame;
    // NV-DXVK: Latest primary-swap-chain backbuffer — captured in
    // D3D11SwapChain::PresentImage on every present. Stable across frames
    // unless the swap chain is recreated (resize), so the refresh is
    // free in steady state. MaybeEarlyInjectForUITexture hands this to
    // injectRTX as its targetImage.
    Rc<DxvkImage>                        m_cachedBackbuffer;
    // NV-DXVK: Raw draw counter incremented on every OnDraw* call BEFORE
    // any filtering.  Used purely for diagnostics so the EndFrame log can
    // distinguish "game issued no draws" from "game issued N draws but all
    // of them were rejected by SubmitDraw's pre-filters".
    uint32_t                             m_rawDrawCount = 0;

    // NV-DXVK: the canonical gameplay camera origin, populated by the
    // bone-fanout RDEF lookup at line ~593. Different VS permutations have
    // different c_cameraOrigin values bound to their cb2 (reflection probes,
    // shadow maps, mech cockpit, etc.), so path 1 and path 3 can't trust the
    // c_cameraOrigin of whatever VS happens to trigger Main latch. Instead
    // they use THIS value — the one the actual gameplay BSP fanout shader
    // reports — which is authoritative for "the camera we want to raytrace
    // from". Valid once any bone-fanout draw fires in the session.
    Vector3                              m_lastFanoutCamOrigin{ 0.0f, 0.0f, 0.0f };
    bool                                 m_hasFanoutCamOrigin = false;

    std::vector<uint8_t>                 m_fullBoneCache;   // see noteBones

    mutable Rc<DxvkSampler>              m_defaultSampler;

    Rc<DxvkSampler> getDefaultSampler() const;
    // NV-DXVK [EngineSunCapture]: probe the bound VS/PS cbuffers for fields
    // that hold the engine's per-frame sun direction and colour, and
    // publish them via publishEngineSunCapture() so RtxAtmosphere can
    // override the slider-driven Hillaire sun. Cheap to call per-draw:
    // once a (cb, field) pair is latched on first match, future calls
    // resolve straight via FindCBField with no string compares.
    // Returns true if a snapshot was published this call.
    bool CaptureEngineSunFromCb();
    // NV-DXVK [SkyProbe.cubeRender]: snapshots cb2 (CBufCommonPerCamera)
    // contents + matrix/origin offsets into dcs.skyProbeCubeCapture, so
    // RtxContext::rasterizeToSkyProbe can later run TF2's sky shader 6
    // times with cube-face View×Projection overrides. Resolves dxvk-side
    // cb slot via computeConstantBufferBinding, field offsets via the
    // same FindCBField path as the sun/sky-tint capture. Returns true on
    // successful snapshot.
    bool CaptureSkyProbeCubeFromCb(DrawCallState& dcs);
    // NV-DXVK [EngineLightsCapture]: convert mirrored s_globalLights
    // entries to RtxLegacyLight and submit via RtxContext::addLights.
    // Throttled to once per frame internally - safe to call from the
    // per-draw fanout point.
    void SubmitEngineLights();

    // What one of the game's draws is good for. The scene itself is built from the
    // engine's own data (NativeFeed, NativeModelFeed, NativeWorldFeed).
    enum class DrawUse {
      Screen,   // HUD, menus, or ray tracing is paused: the game rasters it
      Scene,    // shows an object of the engine's lists: it is traced, not rastered
      Unused,   // shadow maps, depth passes, post-processing: ray tracing replaces it
    };
    struct GameDraw {
      bool indexed = false;
      UINT count = 0, start = 0;
      INT  base = 0;
      UINT copies = 1, startInstance = 0;
    };
    // The one entry of all four OnDraw* functions. True: the game's own raster is not needed.
    bool takeDraw(const GameDraw& d);
    DrawUse classifyDraw(const GameDraw& d);
    void takePictureDraws();   // post-processing and HUD composites that Remix hooks into
    void drawSky(const GameDraw& d);
    bool drawsHud(const GameDraw& d) const;

    // NV-DXVK [engine-post forward]: if the current draw is the host game's
    // final post-process composite (binds CBufEnginePost), harvest its
    // parameters into Remix's post pipeline (bloom/exposure via setDeferred,
    // tonemap/CC/DoF via EnginePostState) and return true so the caller drops
    // the draw instead of injecting it as scene geometry. Returns false (and
    // does nothing) when the gate is off or the draw is not the post pass.
    bool HarvestEnginePostAndForward();
    // Runs the bound heat-haze draw into HeatHaze (rtx_engine_post_state.h).
    void captureHeatHaze(bool indexed, UINT count, UINT start, INT base);
    static DrawCallState cardDrawState(const CardDraw& draw, DxvkDevice* device, uint32_t lookId, bool onlyLight);
    static void makeCardDraw(CardDraw& draw, DxvkDevice* device);
    void FillMaterialData(LegacyMaterialData& mat, const MatSnapshot& snap) const;
  };

}
