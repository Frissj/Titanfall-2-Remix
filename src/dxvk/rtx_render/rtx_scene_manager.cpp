/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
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
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_set>
// NV-DXVK [Perf.Report]: [ProcDCS], [Perf.PrepScene] and [MatChurn] all emit
// from this file and are the dxvk-cs body plus the hygiene gate.
#include "rtx_live_state.h"
#include "rtx_perf_report.h"
#include <vector>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <cstring>
#include <cstdlib>

#include "rtx_asset_replacer.h"
#include "rtx_scene_manager.h"
#include "../dxvk_alloc_probe.h"
#include "rtx_cpu_stall_probe.h"
#include "rtx_sky_compositor.h"
#include "rtx_opacity_micromap_manager.h"
#include "dxvk_device.h"
#include "dxvk_context.h"
#include "dxvk_buffer.h"
#include "rtx_context.h"
#include "rtx_debug_view.h"
#include "rtx_water_sim.h"
#include "rtx_options.h"
#include "rtx_intersection_test.h"
#include "rtx_preserved_object_picking.h"
#include "rtx_terrain_baker.h"
#include "rtx_texture_manager.h"
#include "rtx_texture.h"
#include "rtx_xess.h"
#include "rtx_asset_exporter.h"
#include "../../util/util_filesys.h"
#include "../../util/util_env.h"
#include "../../lssusd/game_exporter_paths.h"
#include "rtx_geometry_initializer.h"

#include <assert.h>

#include "rtx_cb_types.h"
#include "vulkan/vulkan_core.h"

#include "rtx_game_capturer.h"
#include "rtx_matrix_helpers.h"
#include "rtx_skipping_writer.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_lights_data.h"
#include "rtx_light_utils.h"

#include "../util/util_global_time.h"
#include "../util/util_struct_hash.h"
#include "rtx_uv_distortion.h"

#include "rtx/pass/particles/particle_system_common.h"

namespace {
  // helper function to ensure generating spatialMapHash for external draws is done the same way in multiple places.
  XXH64_hash_t spatialMapHashForExternalDrawMesh(remixapi_MeshHandle mesh) {
    const uintptr_t meshId = reinterpret_cast<uintptr_t>(mesh);
    return XXH3_64bits(&meshId, sizeof(meshId));
  }
} // namespace

namespace dxvk {

  // NV-DXVK [Phase2b]: the CS-side consume pointer. Set by
  // RtxContext::commitGeometryToRT around its submitDrawState call for a
  // batched draw; null everywhere else (external draws, replacements'
  // recursion, the option-off path), which makes every consumer below fall
  // through to the unchanged legacy behavior. CS-thread-local by construction.
  thread_local ShardedDrawInfo* t_shardedConsume = nullptr;

  // NV-DXVK [MatChurn]: defined in rtx_texture_manager.cpp, incremented in the
  // D3D11 layer whenever a game image enters the material path without a hash.
  // See SceneManager::logMaterialChurn.
  extern std::atomic<uint64_t> g_newGameImageHashStamps;

  // NV-DXVK [SceneClearProbe]: defined in rtx_camera_manager.cpp; used in
  // SceneManager::clear() to gate the unconditional log on gameplay so we
  // don't emit ~1024 lines during pre-gameplay loading (every load-frame
  // invalid-scene triggers a clear with default sceneKeepAliveFrames=0).
  namespace tf2 {
    extern std::atomic<uint32_t> g_engineHookCaptureCount;
    extern std::atomic<bool> g_engineCullingOff;   // rtx_camera_manager.cpp

  }

  // Compute a hash that can be used to check if an external draw is identical to the previous frame's draw.
  XXH64_hash_t ExternalDrawState::computeExternalDrawIdentityHash() const {
    struct ExternalDrawIdentityHashData {
      uintptr_t meshId;
      XXH64_hash_t materialHash;
      XXH64_hash_t boneHash;
      CameraType::Enum cameraType;
      uint32_t categoriesRaw;
      XXH64_hash_t particleDescHash;
      XXH64_hash_t gpuInstancingHash;
      TexGenMode texgenMode;
      uint8_t usesVertexShader;
      uint8_t usesPixelShader;
      uint8_t zWriteEnable;
      uint8_t zEnable;
      uint8_t skyAutoDetected;
      uint8_t _pad0;
      uint8_t _pad1;
      Matrix4 objectToWorld;
      Matrix4 textureTransform;
    };

    ExternalDrawIdentityHashData data{};

    const DrawCallTransforms& transforms = drawCall.getTransformData();
    data.meshId = reinterpret_cast<uintptr_t>(mesh);
    data.materialHash = drawCall.getMaterialData().getHash();
    data.boneHash = drawCall.getSkinningState().boneHash;
    data.cameraType = cameraType;
    data.categoriesRaw = categories.raw();

    if (optionalParticleDesc.has_value()) {
      data.particleDescHash = optionalParticleDesc->calcHash();
    }

    if (!gpuInstancingTransforms.empty()) {
      data.gpuInstancingHash = XXH3_64bits(
          gpuInstancingTransforms.data(),
          gpuInstancingTransforms.size() * sizeof(Matrix4));
    }

    data.texgenMode = transforms.texgenMode;
    data.usesVertexShader = drawCall.usesVertexShader ? 1u : 0u;
    data.usesPixelShader = drawCall.usesPixelShader ? 1u : 0u;
    data.zWriteEnable = drawCall.zWriteEnable ? 1u : 0u;
    data.zEnable = drawCall.zEnable ? 1u : 0u;
    data.skyAutoDetected = drawCall.skyAutoDetected ? 1u : 0u;
    data.objectToWorld = transforms.objectToWorld;
    data.textureTransform = transforms.textureTransform;

    return hashStructByMemory<ExternalDrawIdentityHashData,
        &ExternalDrawIdentityHashData::meshId,
        &ExternalDrawIdentityHashData::materialHash,
        &ExternalDrawIdentityHashData::boneHash,
        &ExternalDrawIdentityHashData::cameraType,
        &ExternalDrawIdentityHashData::categoriesRaw,
        &ExternalDrawIdentityHashData::particleDescHash,
        &ExternalDrawIdentityHashData::gpuInstancingHash,
        &ExternalDrawIdentityHashData::texgenMode,
        &ExternalDrawIdentityHashData::usesVertexShader,
        &ExternalDrawIdentityHashData::usesPixelShader,
        &ExternalDrawIdentityHashData::zWriteEnable,
        &ExternalDrawIdentityHashData::zEnable,
        &ExternalDrawIdentityHashData::skyAutoDetected,
        &ExternalDrawIdentityHashData::_pad0,
        &ExternalDrawIdentityHashData::_pad1,
        &ExternalDrawIdentityHashData::objectToWorld,
        &ExternalDrawIdentityHashData::textureTransform>(data);
  }

  SceneManager::SceneManager(DxvkDevice* device, BindlessResourceManager& bindlessResourceManager)
    : CommonDeviceObject(device)
    , m_instanceManager(device, this)
    , m_accelManager(device)
    , m_lightManager(device)
    , m_graphManager()
    , m_rayPortalManager(device, this)
    , m_drawCallCache(device)
    , m_drawCallTracker(device)
    , m_bindlessResourceManager(bindlessResourceManager)
    , m_pReplacer(new AssetReplacer())
    , m_terrainBaker(new TerrainBaker())
    , m_skyCompositor(new RtxSkyCompositor(device))
    , m_gpuResidentScene(gpuResidentScene() ? std::make_unique<GpuResidentScene>(device) : nullptr)
    , m_cameraManager(device)
    , m_uniqueObjectSearchDistance(RtxOptions::uniqueObjectDistance()) {
    InstanceEventHandler instanceEvents(this);
    instanceEvents.onInstanceAddedCallback = [this](RtInstance& instance) { onInstanceAdded(instance); };
    instanceEvents.onInstanceUpdatedCallback = [this](RtInstance& instance, const DrawCallState& drawCall, const MaterialData* material, bool hasTransformChanged, bool hasVerticesChanged, bool isFirstUpdateThisFrame) { onInstanceUpdated(instance, drawCall, material, hasTransformChanged, hasVerticesChanged, isFirstUpdateThisFrame); };
    instanceEvents.onInstanceDestroyedCallback = [this](RtInstance& instance) { onInstanceDestroyed(instance); };
    // NV-DXVK [perf] sec 4c: this handler's onInstanceUpdated resolves a surface
    // material and binds its index. m_surfaceMaterialCache is never cleared per
    // frame, so for an instance whose material inputs and the binding epoch are
    // both unchanged it re-derives the index the instance already holds. Opt in to
    // being skipped in that case -- see the gate at the bottom of updateInstance.
    // The RayPortal path (processRayPortalData) is excluded there, not here.
    instanceEvents.skippableWhenBindingUnchanged = true;
    m_instanceManager.addEventHandler(instanceEvents);
  }

  SceneManager::~SceneManager() { }

  bool SceneManager::hasAnyMods() const {
    return m_pReplacer->hasAnyMods();
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMaterialBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetMaterialBuffer(*m_gpuResidentScene)
      : m_surfaceMaterialBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMaterialExtensionBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetMaterialExtensionBuffer(*m_gpuResidentScene)
      : m_surfaceMaterialExtensionBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getVolumeMaterialBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_volumeMaterialBuffer;
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceBuffer(*m_gpuResidentScene)
      : m_accelManager.getSurfaceBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getSurfaceMappingBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceMappingBuffer(*m_gpuResidentScene)
      : m_accelManager.getSurfaceMappingBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getEyeDataBuffer() const {
    // GPU-resident scene surfaces are never eyes.
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_accelManager.getEyeDataBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getCurrentFramePrimitiveIDPrefixSumBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetCurrentPrimitiveIDPrefixSumBuffer(*m_gpuResidentScene)
      : m_accelManager.getCurrentFramePrimitiveIDPrefixSumBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getLastFramePrimitiveIDPrefixSumBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetPreviousPrimitiveIDPrefixSumBuffer(*m_gpuResidentScene)
      : m_accelManager.getLastFramePrimitiveIDPrefixSumBuffer();
  }

  Rc<DxvkBuffer> SceneManager::getBillboardsBuffer() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetEmptyBuffer(*m_gpuResidentScene)
      : m_accelManager.getBillboardsBuffer();
  }

  uint32_t SceneManager::getSurfaceCount() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetSurfaceCount(*m_gpuResidentScene)
      : m_accelManager.getSurfaceCount();
  }

  bool SceneManager::hasRenderableScene() const {
    if (m_gpuResidentScene != nullptr) {
      return gpuResidentSceneHasRenderableSurfaces(*m_gpuResidentScene);
    }

    // Surfaces with a zero instance mask can exist without any TLAS instances, which leaves the TLAS unbuilt.
    return m_accelManager.getSurfaceBuffer() != nullptr &&
           m_device->getCommon()->getResources().getTLAS(Tlas::Opaque).accelStructure != nullptr;
  }

  bool SceneManager::isPreviousFrameSceneAvailable() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneHasPreviousScene(*m_gpuResidentScene)
      : m_previousFrameSceneAvailable && getSurfaceMappingBuffer().ptr() != nullptr;
  }

  uint32_t SceneManager::getStartInMediumMaterialIndex() const {
    return m_gpuResidentScene != nullptr
      ? gpuResidentSceneGetCameraMediumMaterialIndex(*m_gpuResidentScene)
      : m_startInMediumMaterialIndex;
  }

  // The GPU-resident scene does not count POM materials, so it keeps POM enabled.
  uint32_t SceneManager::getActivePOMCount() const {
    return m_gpuResidentScene != nullptr ? 1 : m_activePOMCount;
  }

  // The GPU-resident scene does not count thin-opaque materials, so their resources are always allocated.
  bool SceneManager::isThinOpaqueMaterialExist() const {
    return m_gpuResidentScene != nullptr || m_thinOpaqueCount > 0;
  }

  // The GPU-resident scene does not count SSS materials, so their resources are always allocated.
  bool SceneManager::isSssMaterialExist() const {
    return m_gpuResidentScene != nullptr || m_sssCount > 0;
  }

  bool SceneManager::prepareRemixApiGeometry(DxvkContext* ctx, RasterGeometry&& input, RaytraceGeometry& output) {
    if (m_bufferCache.getTotalCount() >= kBufferCacheLimit && m_bufferCache.getActiveCount() >= kBufferCacheLimit) {
      ONCE(Logger::warn("[RTX] GPU-resident scene exceeded the bindless buffer capacity. Some meshes will not be ray traced."));
      return false;
    }

    DrawCallState drawCall;
    drawCall.modifyGeometryData() = std::move(input);
    BlasEntry blas(drawCall);
    if (processGeometryInfo<true>(Rc<DxvkContext>(ctx), drawCall, &blas) == ObjectCacheState::kInvalid) {
      unregisterGeometryBuffers(blas.modifiedGeometryData);
      return false;
    }
    output = std::move(blas.modifiedGeometryData);
    return true;
  }

  void SceneManager::releaseRemixApiGeometry(RaytraceGeometry& geometry) {
    unregisterGeometryBuffers(geometry);
    geometry = RaytraceGeometry {};
  }

  RtSurfaceMaterial SceneManager::createRemixApiSurfaceMaterial(const MaterialData& material,
                                                                uint32_t subsurfaceMaterialIndex,
                                                                std::optional<RtSubsurfaceMaterial>& subsurfaceMaterial) {
    const DrawCallState drawCall;
    return createSurfaceMaterial(material, drawCall, nullptr, false, true, subsurfaceMaterialIndex, &subsurfaceMaterial);
  }

  std::vector<Mod::State> SceneManager::getReplacementStates() const {
    return m_pReplacer->getReplacementStates();
  }

  void SceneManager::initialize(Rc<DxvkContext> ctx) {
    ScopedCpuProfileZone();
    m_pReplacer->initialize(ctx);
  }

  void SceneManager::logStatistics() {
    if (m_opacityMicromapManager.get()) {
      m_opacityMicromapManager->logStatistics();
    }
  }

  Vector3 SceneManager::getSceneUp() {
    return RtxOptions::zUp() ? Vector3(0.f, 0.f, 1.f) : Vector3(0.f, 1.f, 0.f);
  }

  Vector3 SceneManager::getSceneForward() {
    return RtxOptions::zUp() ? Vector3(0.f, 1.f, 0.f) : Vector3(0.f, 0.f, 1.f);
  }

  Vector3 SceneManager::calculateSceneRight() {
    const Vector3 up = SceneManager::getSceneUp();
    const Vector3 forward = SceneManager::getSceneForward();
    return RtxOptions::leftHandedCoordinateSystem() ? cross(up, forward) : cross(forward, up);
  }

  Vector3 SceneManager::worldToSceneOrientedVector(const Vector3& worldVector) {
    return RtxOptions::zUp() ? worldVector : Vector3(worldVector.x, worldVector.z, worldVector.y);
  }

  Vector3 SceneManager::sceneToWorldOrientedVector(const Vector3& sceneVector) {
    // Same transform applies to and from
    return worldToSceneOrientedVector(sceneVector);
  }

  float SceneManager::getTotalMipBias() {
    auto& resourceManager = m_device->getCommon()->getResources();

    const bool temporalUpscaling = RtxOptions::isDLSSOrRayReconstructionEnabled() || RtxOptions::isXeSSEnabled() || RtxOptions::isTAAEnabled();

    float totalUpscaleMipBias = 0.0f;

    if (temporalUpscaling) {
      if (RtxOptions::isXeSSEnabled()) {
        // XeSS uses the new formula from the XeSS developer guide
        totalUpscaleMipBias = -log2(resourceManager.getUpscaleRatio());

        // Add XeSS-specific mip bias when XeSS is active
        DxvkXeSS& xess = m_device->getCommon()->metaXeSS();
        if (xess.isActive()) {
          float xessMipBias = xess.calcRecommendedMipBias();
          totalUpscaleMipBias += xessMipBias;
        }
      } else {
        // Restore original behavior for DLSS, TAA, and other upscalers
        totalUpscaleMipBias = log2(resourceManager.getUpscaleRatio()) + RtxOptions::upscalingMipBias();
      }
    }

    return totalUpscaleMipBias + RtxOptions::nativeMipBias();
  }

  float SceneManager::getCalculatedUpscalingMipBias() {
    auto& resourceManager = m_device->getCommon()->getResources();
    
    const bool temporalUpscaling = RtxOptions::isXeSSEnabled();
    if (!temporalUpscaling) {
      return 0.0f;
    }
    
    float calculatedUpscalingBias = -log2(resourceManager.getUpscaleRatio());
    return calculatedUpscalingBias;
  }

  void SceneManager::clear(Rc<DxvkContext> ctx, bool needWfi) {
    ScopedCpuProfileZone();

    // The GPU-resident scene's resources live until the API destroys them,
    // so a missing camera or an asset change must not invalidate its buffer and texture indices.
    if (m_gpuResidentScene != nullptr) {
      return;
    }



    // NV-DXVK [ResidentScene] slice 8: the scene this was built from is gone, so
    // whatever residency had harvested describes a level that is no longer
    // loaded. Publishing it here, at the single point every reset funnels
    // through, is what lets the frame thread arm the seed pass without needing
    // to recognise a level change itself. See g_sceneEpoch.
    g_sceneEpoch.fetch_add(1u, std::memory_order_relaxed);

    auto& textureManager = m_device->getCommon()->getTextureManager();

    // Only clear once after the scene disappears, to avoid adding a WFI on every frame through clear().
    if (needWfi) {
      if (ctx.ptr())
        ctx->flushCommandList();
      m_device->waitForIdle();
    }

    // unregister all geometry buffers and verify that nothing has leaked.
    // (this function could be debug only, but this isn't a hot path.) 
    verifyAndReleaseBufferCache();

    m_geo2replacement.clear();
    m_blasBuildBudget.onSceneCleared();

    // We still need to clear caches even if the scene wasn't rendered
    m_bindlessResourceManager.releaseBufferDescriptors(ctx, needWfi);
    m_bufferCache.clear();
    m_plainMaterials.clear();
    m_preCreationSurfaceMaterialMap.clear();
    m_volumeMaterialCache.clear();

    // Clear ReplacementInstances first: their destructors call clear() which
    // accesses prims[] to mark entities for GC and clear back-pointers.
    // Entities must still be alive at this point.
    m_drawCallTracker.clear();

    // Called before instance manager's clear, so that it resets all tracked instances in Opacity Micromap manager at once
    if (m_opacityMicromapManager.get())
      m_opacityMicromapManager->clear();

    // Invalidate AccelManager's bucket cache before InstanceManager::clear() deletes
    // every RtInstance. The cache holds raw RtInstance* in m_cachedBuckets[].instances /
    // .surfaces and m_instanceBucketIndex, and the next frame's mergeInstancesIntoBlas
    // dirty check would dereference those (now-freed) pointers. The per-instance
    // onInstanceDestroyed -> removeInstanceFromBucketCache hook only patches the index
    // map, not the vectors, so a bulk reset must drop the cache wholesale.
    m_accelManager.clear(ctx.ptr());

    // Instance destruction fires onInstanceDestroyed -> releaseSurfaceMaterial for every
    // game-submitted instance, decrementing texture ref counts and feature counts.
    // The surface material cache must still be valid here so those releases are not
    // silently skipped by the bounds check in releaseSurfaceMaterial.
    m_instanceManager.clear();

    // After all instances are destroyed their retain/release pairs must be balanced.
    // If any count is non-zero here there is a retain/release mismatch.
    if (m_activePOMCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: POM count is ", m_activePOMCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: POM count non-zero after instance destruction");
      m_activePOMCount = 0;
    }
    if (m_sssCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: SSS count is ", m_sssCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: SSS count non-zero after instance destruction");
      m_sssCount = 0;
    }
    if (m_thinOpaqueCount != 0) {
      Logger::err(str::format("[RTX] SceneManager::clear: thin-opaque count is ", m_thinOpaqueCount, " after instance destruction (retain/release mismatch)"));
      assert(false && "SceneManager::clear: thin-opaque count non-zero after instance destruction");
      m_thinOpaqueCount = 0;
    }
    textureManager.assertAllRefCountsZero();

    // Now safe to clear material caches; all ref counts have been released.
    m_surfaceMaterialCache.clear();
    m_surfaceMaterialExtensionCache.clear();
    m_lightManager.clear();
    m_graphManager.clear();
    m_rayPortalManager.clear();
    m_drawCallCache.clear();
    textureManager.clear();
    m_textureCacheGenerationValidForPreserve = textureManager.getTextureCacheGeneration();

    m_previousFrameSceneAvailable = false;
    m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
    m_fogStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_externalStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_startInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_lastResolvedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
    m_lastUploadedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
    m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    m_lastUploadedSludgeWaterMaterialIndexInCache = kInvalidMaterialCacheIndex;
  }

  void SceneManager::invalidateChangedReplacements(const AssetChanges& changes) {
    ScopedCpuProfileZone();
    if (changes.empty()) {
      return;
    }

    for (const auto& pReplacementInstance : m_drawCallTracker.getReplacementInstances()) {
      ReplacementInstance* pInstance = pReplacementInstance.get();
      if (pInstance == nullptr) {
        continue;
      }
      const auto& bucket = pInstance->activeReplacements;
      if (bucket && bucket->stale.load(std::memory_order_acquire)) {
        pInstance->clear();
        continue;
      }
      if (!changes.dirtyMatHashes.empty()) {
        bool materialChanged = changes.dirtyMatHashes.count(pInstance->materialHash) != 0;
        for (const auto& prim : pInstance->prims) {
          if (materialChanged) {
            break;
          }
          const auto* pRtInstance = prim.getInstance();
          if (pRtInstance == nullptr || pRtInstance->getBlas() == nullptr) {
            continue;
          }
          const auto& drawCall = pRtInstance->getBlas()->input;
          materialChanged = drawCall.isCameraMaterialDirty(changes.dirtyMatHashes);
        }
        if (materialChanged) {
          pInstance->clear();
        }
      }
    }
  }

  void SceneManager::garbageCollection(const Rc<DxvkContext>& ctx) {
    ScopedCpuProfileZone();
    addQueuedLights();

    const uint32_t frame = m_device->getCurrentFrameId();
    const bool canExpire = frame > RtxOptions::numFramesToKeepGeometryData();
    const size_t oldestFrame = frame - RtxOptions::numFramesToKeepGeometryData();

    // Garbage collection for BLAS/Scene objects
    //
    // When anti-culling is enabled, we need to check if any instances are outside frustum. Because in such
    // case the life of the instances will be extended and we need to keep the BLAS as well.
    auto& entries = m_drawCallCache.getEntries();
    const ResidentScene& residentScene = m_instanceManager.getResidentScene();
    const auto collectEntry = [&](auto& iter) {
      BlasEntry& blas = iter->second;
      if (blas.frameLastTouched >= oldestFrame) {
        ++iter;
        return;
      }
      // An instance that is held must keep its geometry: without it the instance goes as well.
      if (RtxOptions::ResidentScene::enable()) {
        for (const RtInstance* instance : blas.getLinkedInstances()) {
          if (residentScene.holdsInstance(instance)) {
            ++iter;
            return;
          }
        }
      }
      onSceneObjectDestroyed(blas);
      m_accelManager.retireDynamicBlas(ctx, blas);
      iter = m_drawCallCache.erase(iter);
    };

    // With nothing culled an object that is not drawn is gone, in view or not, so there is nothing to test.
    if (!RtxOptions::AntiCulling::isObjectAntiCullingEnabled() || tf2::g_engineCullingOff.load(std::memory_order_relaxed)) {
      if (canExpire) {
        for (auto iter = entries.begin(); iter != entries.end(); ) {
          collectEntry(iter);
        }
      }
    } else {
      // Check for camera cut. Anti-Culling should NOT be enabled during a camera cut.
      // In some cases, we can't reliably detect a camera cut (e.g., when the game doesn't set up the View Matrix),
      // so we must disable Anti-Culling to prevent visual corruption.
      RtCamera& camera = getCamera();
      const bool test = !camera.isCameraCut() && m_isAntiCullingSupported;
      const bool useBox = RtxOptions::needsMeshBoundingBox();
      const bool useSat = useBox && RtxOptions::AntiCulling::Object::enableHighPrecisionAntiCulling();
      const bool infiniteFar = camera.shouldUseInfiniteFarFrustum();
      const Matrix4d worldToView = camera.getWorldToView(false);

      // Which instances are inside the frustum is up to each instance alone, what follows from it is not.
      struct Verdict {
        const RtInstance* instance;
        XXH64_hash_t hash = kEmptyHash;   // of the ones outside
        bool inside = true;
      };
      std::vector<Verdict> verdicts;
      for (const auto& entry : entries) {
        for (const RtInstance* instance : entry.second.getLinkedInstances()) {
          verdicts.push_back({ instance });
        }
      }
      if (test) {
        jobs::Counter tested;
        jobs::parallelFor("gc.frustum", jobs::Priority::CriticalPath, static_cast<uint32_t>(verdicts.size()), 128u, [&](uint32_t i) {
          const RtInstance* instance = verdicts[i].instance;
          const Matrix4 objectToView = worldToView * instance->getTransform();
          const AxisAlignedBoundingBox& box = instance->getBlas()->input.getGeometryData().boundingBox;
          verdicts[i].inside = useSat
            ? boundingBoxIntersectsFrustumSAT(camera, box.minPos, box.maxPos, objectToView, infiniteFar)
            : useBox
              ? boundingBoxIntersectsFrustum(camera.getFrustum(), box.minPos, box.maxPos, objectToView)
              : camera.getFrustum().CheckSphere(float3(objectToView[3][0], objectToView[3][1], objectToView[3][2]), 0);
          if (!verdicts[i].inside && !instance->testCategoryFlags(InstanceCategories::IgnoreAntiCulling)) {
            verdicts[i].hash = instance->calculateAntiCullingHash();
          }
        }, tested);
        jobs::flush(tested);
      }

      fast_unordered_cache<const RtInstance*> outsideFrustumInstancesCache;
      outsideFrustumInstancesCache.reserve(verdicts.size());
      size_t at = 0;
      for (auto iter = entries.begin(); iter != entries.end(); ) {
        bool isAllInstancesInCurrentBlasInsideFrustum = true;
        for (const RtInstance* instance : iter->second.getLinkedInstances()) {
          const Verdict& verdict = verdicts[at++];
          assert(verdict.instance == instance);
          const bool ignoresAntiCulling = instance->testCategoryFlags(InstanceCategories::IgnoreAntiCulling);
          if (verdict.inside && !ignoresAntiCulling) {
            instance->markAsInsideFrustum();
            continue;
          }
          instance->markAsOutsideFrustum();
          isAllInstancesInCurrentBlasInsideFrustum = false;
          if (ignoresAntiCulling) {
            continue;
          }
          // Of duplicates outside the frustum, only the one that was updated last is kept.
          const XXH64_hash_t hash = verdict.hash != kEmptyHash ? verdict.hash : instance->calculateAntiCullingHash();
          const auto [other, isNew] = outsideFrustumInstancesCache.emplace(hash, instance);
          if (!isNew && instance->getId() != other->second->getId()) {
            if (instance->getFrameLastUpdated() < other->second->getFrameLastUpdated()) {
              instance->markAsInsideFrustum();
            } else {
              other->second->markAsInsideFrustum();
              other->second = instance;
            }
          }
        }
        // If all instances in current BLAS are inside the frustum, then use original GC logic to recycle BLAS Objects
        if (isAllInstancesInCurrentBlasInsideFrustum && canExpire) {
          collectEntry(iter);
        } else {
          ++iter;
        }
      }
    }

    // Perform GC on the other managers. Instances go before the lights and after the geometry that marked them.
    m_drawCallTracker.garbageCollectReplacementInstances(getCamera(), m_isAntiCullingSupported);
    m_instanceManager.garbageCollection();
    m_accelManager.garbageCollection();
    m_rayPortalManager.garbageCollection();

    // The bindless slots of retired buffers, once no submitted frame can still read through them. After the
    // instances, so that none of those marked above keeps a slot alive.
    m_bufferCache.reclaim(frame, kMaxFramesInFlight);

    m_pReplacer->garbageCollect(frame);
  }

  void SceneManager::onDestroy() {
    if (m_gpuResidentScene != nullptr) {
      gpuResidentSceneOnDestroy(*m_gpuResidentScene);
    }

    // First, because the mods' rebuild workers read through RtxInitializer and the
    // texture manager, and DxvkObjects destroys both before it destroys us. This is
    // the only point on the teardown path where everything they touch is still alive.
    jobs::flush(m_freeing);
    m_plainMaterials.clear();
    m_pReplacer->onDestroy();

    m_accelManager.onDestroy();
    if (m_opacityMicromapManager) {
      m_opacityMicromapManager->onDestroy();
    }
  }




  // NV-DXVK [Phase2b]: the cache-state DECISION, extracted so the flush-side
  // shard task (which cannot record GPU work) and processGeometryInfo (the CS
  // record step) share ONE implementation and cannot disagree — both inputs are
  // stable between the two call sites by the drain contract. Includes every
  // override that feeds the final result: the hash compares, the unobservable
  // GPU-bone-base rule, the pendingSrcBake recovery, and the smooth-normals
  // promotion. Does NOT include the invalid-input checks (those keep their
  // ONCE-logged sites in processGeometryInfo; the flush side tests the same two
  // conditions itself and routes such draws to the legacy path).
  template<bool isNew>
  SceneManager::ObjectCacheState SceneManager::computeGeometryCacheState(const DrawCallState& drawCallState, const RaytraceGeometry& inOutGeometry, bool* outForcedByPendingSrcBake) {
    const RasterGeometry& input = drawCallState.getGeometryData();
    ObjectCacheState result = ObjectCacheState::KBuildBVH;
    if (outForcedByPendingSrcBake != nullptr) {
      *outForcedByPendingSrcBake = false;
    }

    if (!isNew) {
      // This is a geometry we've seen before, that requires updating
      //  'inOutGeometry' has valid historical data
      if (input.hashes[HashComponents::Indices] == inOutGeometry.hashes[HashComponents::Indices]) {
        // Check if the vertex positions have changed, requiring a BVH refit
        if (input.hashes[HashComponents::VertexPosition] == inOutGeometry.hashes[HashComponents::VertexPosition]
         && input.hashes[HashComponents::VertexShader] == inOutGeometry.hashes[HashComponents::VertexShader]
         && drawCallState.getSkinningState().boneHash == inOutGeometry.lastBoneHash) {
          result = ObjectCacheState::kUpdateInstance;
        } else {
          result = ObjectCacheState::kUpdateBVH;
        }
      }
    }

    // [BoneWindow fix, part 2]: an unobservable GPU-resident bone base must be
    // treated as dirty — see the full rationale at the (former) inline site.
    if (!isNew
        && result == ObjectCacheState::kUpdateInstance
        && input.boneBaseBuffer.defined()) {
      result = ObjectCacheState::kUpdateBVH;
    }

    // [s2s mangle/black FIX B]: a prior bake caught the source mid-upload —
    // force a re-cache until a bake lands with the source ready. The out-flag
    // marks exactly this override for the recovery-termination logic in
    // processGeometryInfo (single-retry gate at the pendingSrcBake clear).
    if (!isNew && inOutGeometry.pendingSrcBake && result == ObjectCacheState::kUpdateInstance) {
      result = ObjectCacheState::kUpdateBVH;
      if (outForcedByPendingSrcBake != nullptr) {
        *outForcedByPendingSrcBake = true;
      }
    }

    // NV-DXVK: a cutout's depth pass draws the lit pass's mesh through a vertex layout
    // without NORMAL, and shares its entry ([ShaderSplitMerge]). It must not replace the
    // authored normals the lit pass already put there with generated ones.
    if (!isNew
        && result != ObjectCacheState::KBuildBVH
        && !inOutGeometry.pendingSrcBake
        && !input.normalBuffer.defined()
        && !input.boneBaseBuffer.defined()
        && inOutGeometry.normalBuffer.defined()
        && !inOutGeometry.smoothNormalsApplied
        && !drawCallState.testCategoryFlags(InstanceCategories::SmoothNormals)
        && input.hashes[HashComponents::VertexPosition] == inOutGeometry.hashes[HashComponents::VertexPosition]
        && drawCallState.getSkinningState().boneHash == inOutGeometry.lastBoneHash) {
      return ObjectCacheState::kUpdateInstance;
    }

    // Smooth-normals state flip (added or removed) promotes to kUpdateBVH so the
    // vertex data is re-interleaved and the dispatch runs (or originals return).
    if (drawCallState.shouldGenerateSmoothNormals() != inOutGeometry.smoothNormalsApplied
        && result == ObjectCacheState::kUpdateInstance) {
      result = ObjectCacheState::kUpdateBVH;
    }

    return result;
  }

  // NV-DXVK [Phase2b]: explicit instantiations so the flush-side driver (defined
  // later in this file) and any future caller link against both variants.
  template SceneManager::ObjectCacheState SceneManager::computeGeometryCacheState<true>(const DrawCallState&, const RaytraceGeometry&, bool*);
  template SceneManager::ObjectCacheState SceneManager::computeGeometryCacheState<false>(const DrawCallState&, const RaytraceGeometry&, bool*);

  template<bool isNew>
  SceneManager::ObjectCacheState SceneManager::processGeometryInfo(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    ScopedCpuProfileZone();
    const RasterGeometry& input = drawCallState.getGeometryData();
    RaytraceGeometry& inOutGeometry = pBlas->modifiedGeometryData;


    // NV-DXVK [Phase2b]: the decision now lives in computeGeometryCacheState —
    // ONE implementation for this (CS record) site and the flush-side shard.
    // The overrides that used to be inline below (bone-base, pendingSrcBake,
    // smooth-normals promotion) are all inside it; the blocks that follow keep
    // only their probes and side effects.
    bool forcedByPendingSrcBake = false;
    ObjectCacheState result = computeGeometryCacheState<isNew>(drawCallState, inOutGeometry, &forcedByPendingSrcBake);
    // (The [BoneWindow fix, part 2] unobservable-bone-base override — full
    // rationale preserved in git history — now lives in computeGeometryCacheState.)

    // NV-DXVK [s2s mangle/black FIX B]: is a SOURCE buffer's engine upload still
    // in flight right now? (index→collapse/black, position→explode/mangle if read now.)
    const bool srcPending = (input.indexBuffer.defined() && input.indexBuffer.isPendingGpuWrite())
                         || (input.positionBuffer.defined() && input.positionBuffer.isPendingGpuWrite());
    // If a PRIOR bake of this geometry caught the source mid-upload, the cached
    // BLAS input is zero/garbage and kUpdateInstance would freeze it forever.
    // Force a re-cache (kUpdateBVH) every frame until a bake lands with the source
    // ready (pendingSrcBake clears below). Fix A's barrier alone was insufficient
    // (the upload is cross-queue / recorded AFTER our read in submission order),
    // so re-caching once the source is genuinely ready is the robust fix.
    //
    // NV-DXVK [Perf.GeoChurn follow-up]: this recovery never terminated. Its exit
    // condition is "a bake lands with srcPending == false", but srcPending is
    // GeometryBuffer::isPendingGpuWrite() -> DxvkResource::isInUse(Write), which
    // is a whole-buffer refcount incremented the moment ANY command touching that
    // buffer is RECORDED and only released when that command list completes on the
    // GPU. For a buffer the engine re-uploads every frame it is therefore true
    // essentially every time we sample it, so the exit condition is unreachable by
    // construction and every affected geometry re-baked forever. Measured:
    // pend == updBvh == 140 of 352 entries on every sampled frame, re-interleaving
    // 9.2M of the scene's 9.75M vertices per frame (8.4M of it the capital-ship
    // hulls, vs 0x29566a60). That is the bulk of the ~18 ms scene rebuild.
    //
    // `forcedByPendingSrcBake` marks the bakes that exist ONLY to recover from a
    // prior racy bake, so the clear below can be made to actually terminate.
    // NV-DXVK [Phase2b]: the override itself (and the flag derivation) moved
    // into computeGeometryCacheState — `forcedByPendingSrcBake` above carries
    // its out-param, so the recovery-termination logic below is unchanged.



    // These checks run before any write to the cached output, so a rejected draw leaves an existing entry intact.
    if (!input.positionBuffer.defined()) {
      ONCE(Logger::err("processGeometryInfo: no position data on input detected"));
      return ObjectCacheState::kInvalid;
    }

    if (input.vertexCount == 0) {
      ONCE(Logger::err("processGeometryInfo: input data is violating some assumptions"));
      return ObjectCacheState::kInvalid;
    }

    // Copy the input directly to the output as a starting point for our modified geometry data.
    // A copy, not a reference: the [Perf.GeoChurn] comparisons and updateBufferCache()
    // below need the cached geometry as it stood before this bake. Written back at the end.
    RaytraceGeometry output = inOutGeometry;

    output.particlePickingBuffer = input.particlePickingBuffer.defined()
      ? RaytraceBuffer(input.particlePickingBuffer, 0, sizeof(uint32_t), VK_FORMAT_R32_UINT)
      : RaytraceBuffer();
    output.particlePickingPrimitivesPerParticle = input.particlePickingPrimitivesPerParticle;

    output.lastBoneHash = drawCallState.getSkinningState().boneHash;

    // Update draw parameters
    output.cullMode = drawCallState.getCullMode();
    output.frontFace = input.frontFace;

    // Copy the hashes over
    output.hashes = input.hashes;

    // Set to 1 if inspection of the GeometryData structures contents on CPU is desired
    #define DEBUG_GEOMETRY_MEMORY 0
    constexpr VkMemoryPropertyFlags memoryProperty = DEBUG_GEOMETRY_MEMORY ? (VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    // Assume we won't need this, and update the value if required
    output.previousPositionBuffer = RaytraceBuffer();

    // Force the interleaved vertex layout to include space for normals when the smooth normals
    // compute pass is going to run. See DrawCallState::shouldGenerateSmoothNormals() for the rule.
    const bool needsSmoothNormals = drawCallState.shouldGenerateSmoothNormals();
    const bool forceNormals = needsSmoothNormals && !input.normalBuffer.defined();

    // NV-DXVK [Phase2b]: the smooth-normals-flip promotion moved into
    // computeGeometryCacheState (it reads the PRE-copy flag there, which is the
    // same value `output` holds at this point). Only the flag clear stays here —
    // it is an output mutation, not a decision.
    if (!needsSmoothNormals) {
      output.smoothNormalsApplied = false;
    }

    const bool copiesVertices = result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH;
    const std::shared_ptr<const RasterGeometry> vramGeometry = copiesVertices ? promoteReplacement(ctx, drawCallState) : nullptr;
    const RasterGeometry& vertexSource = vramGeometry != nullptr ? *vramGeometry : input;
    const bool isSkinned = output.lastBoneHash != 0;
    // Shared with the BLAS build budget's estimate of a first build's memory.
    const RtxGeometryUtils::BlasInputLayout layout = RtxGeometryUtils::getBlasInputLayout(input, vertexSource, forceNormals);
    const size_t vertexStride = layout.vertexStride;

    auto memoryCategory = drawCallState.isGeometryOverriden()
      ? DxvkMemoryStats::Category::RTXReplacementGeometry
      : DxvkMemoryStats::Category::RTXAccelerationStructure;



    if ((result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH)
        && srcPending) {
      ctx->emitMemoryBarrier(0,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT);
    }

    switch (result) {
      case ObjectCacheState::KBuildBVH: {
        // Set up the ideal vertex params, if input vertices are interleaved, it's safe to assume the positionBuffer stride is the vertex stride
        output.vertexCount = input.vertexCount;

        const size_t vertexBufferSize = output.vertexCount * vertexStride;

        // Set up the ideal index params
        output.indexCount = RtxGeometryUtils::getBlasIndexCount(input, layout);
        const VkIndexType indexBufferType = RtxGeometryUtils::getBlasIndexType(input, layout);
        const size_t indexStride = (indexBufferType == VK_INDEX_TYPE_UINT16) ? 2 : 4;

        // Make sure we're not stomping something else...
        assert(output.indexCacheBuffer == nullptr && output.historyBuffer[0] == nullptr);

        DxvkBufferCreateInfo info;
        info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
        info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
        info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

        if (!RtxGeometryUtils::firstBuildCopiesIndices(layout, vramGeometry != nullptr)) {
          // The BLAS reads the promoted indices directly.
          const RasterBuffer& indices = vramGeometry->indexBuffer;
          output.indexCacheBuffer = indices.buffer();
          output.indexBuffer = RaytraceBuffer(DxvkBufferSlice(indices), indices.offsetFromSlice(), indices.stride(), indices.indexType());
        } else {
          info.size = align(output.indexCount * indexStride, CACHE_LINE_SIZE);
          {
            output.indexCacheBuffer = m_device->createBuffer(info, memoryProperty, memoryCategory, "Index Cache Buffer");
          }

          if (!RtxGeometryUtils::cacheIndexDataOnGPU(ctx, input, output)) {
            ONCE(Logger::err("processGeometryInfo: failed to cache index data on GPU"));
            return ObjectCacheState::kInvalid;
          }

          output.indexBuffer = RaytraceBuffer(DxvkBufferSlice(output.indexCacheBuffer), 0, indexStride, indexBufferType);
        }

        if (!RtxGeometryUtils::firstBuildCopiesVertices(layout, vramGeometry != nullptr, isSkinned)) {
          // The BLAS reads the promoted vertices directly.
          output.historyBuffer[0] = vramGeometry->positionBuffer.buffer();
          RtxGeometryUtils::processGeometryBuffers(*vramGeometry, output);
        } else {
          info.size = align(vertexBufferSize, CACHE_LINE_SIZE);
          {
            output.historyBuffer[0] = m_device->createBuffer(info, memoryProperty, memoryCategory, "Geometry Buffer");
          }

          RtxGeometryUtils::cacheVertexDataOnGPU(ctx, vertexSource, output, forceNormals);
        }
        break;
      }
      case ObjectCacheState::kUpdateBVH: {
        bool invalidateHistory = false;

        // Stride changed, so we must recreate the previous buffer and use identical data
        if (output.historyBuffer[0]->info().size != align(vertexStride * input.vertexCount, CACHE_LINE_SIZE)) {
          auto desc = output.historyBuffer[0]->info();
          desc.size = align(vertexStride * input.vertexCount, CACHE_LINE_SIZE);
          {
            output.historyBuffer[0] = m_device->createBuffer(desc, memoryProperty, memoryCategory, "Geometry Buffer");
          }

          // Invalidate the current buffer
          output.historyBuffer[1] = nullptr;

          // Mark this object for realignment
          invalidateHistory = true;
        }

        // Use the previous updates vertex data for previous position lookup
        std::swap(output.historyBuffer[0], output.historyBuffer[1]);

        if (output.historyBuffer[0].ptr() == nullptr) {
          output.historyBuffer[0] = m_device->createBuffer(output.historyBuffer[1]->info(), memoryProperty, memoryCategory, "Geometry Buffer");
        }

        RtxGeometryUtils::cacheVertexDataOnGPU(ctx, vertexSource, output, forceNormals);

        // NV-DXVK [s2s mangle/black FIX B]: the normal kUpdateBVH path does
        // not copy the indices again. When we're
        // re-caching to RECOVER from a bad bake (prior bake caught the source
        // mid-upload), re-copy the index from source too, else the zeroed index
        // cache (collapse → black) would never be fixed.
        if (inOutGeometry.pendingSrcBake) {
          RtxGeometryUtils::cacheIndexDataOnGPU(ctx, input, output);
        }

        // Sometimes, we need to invalidate history, do that here by copying the current buffer to the previous..
        if (invalidateHistory) {
          m_device->getCommon()->metaGeometryUtils().flushInterleave(ctx);   // the copy reads it
          ctx->copyBuffer(output.historyBuffer[1], 0, output.historyBuffer[0], 0, output.historyBuffer[1]->info().size);
        }

        // Assign the previous buffer using the last slice (copy most params from the position, just change buffer)
        output.previousPositionBuffer = RaytraceBuffer(DxvkBufferSlice(output.historyBuffer[1], 0, output.positionBuffer.length()), output.positionBuffer.offsetFromSlice(), output.positionBuffer.stride(), output.positionBuffer.vertexFormat());
        break;
      }
      default:
        break;
    }


    // NV-DXVK [s2s mangle/black FIX B]: record whether THIS bake read a source
    // whose engine upload was still in flight. If so, the force-recache above
    // keeps re-caching next frame; once a bake lands with srcPending=false the
    // data is good and this clears, settling back to kUpdateInstance. Only the
    // caching states (re)write the cache; kUpdateInstance carries the clear flag.
    if (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH) {
      if (forcedByPendingSrcBake && RtxOptions::pendingSrcBakeSingleRetry()) {
        // This bake IS the recovery, and it has converged — clear rather than
        // re-latch srcPending (which would re-arm the recovery forever, see above).
        //
        // Why one retry is sufficient and not merely a frame-count guess: the
        // upload we raced was the upload of the content the previous bake was
        // trying to read. A full frame has elapsed since — including the
        // per-frame fence wait (fenceWaitMs 73-94, i.e. we block on the GPU
        // every frame) — so that upload has demonstrably completed before this
        // bake reads the source. srcPending may well still be true here, but if
        // so it is true because of a NEWER upload; and if that newer upload
        // carries different content, the vertex-position hash differs and the
        // ordinary comparison at the top of this function re-caches on its own
        // merit. Either way this geometry cannot be left frozen on stale bytes,
        // which is the failure FIX B exists to prevent.
        output.pendingSrcBake = false;
      } else {
        output.pendingSrcBake = srcPending;
      }
    }

    // Update color buffer in BVH with DrawCallState
    // The user can disable/enable color buffer for specific materials, so we manually sync the DrawCallState and BVH here to keep the color buffer in BVH updated.
    // Note, we don't setup kUpdateBVH because it's too waste to update all buffers if only the color buffer needs to be updated.
    if (output.color0Buffer.defined() && !drawCallState.geometryData.color0Buffer.defined()) {
      // Remove the color buffer in BVH if the color buffer from drawcall is removed by ignoreBakedLighting
      output.color0Buffer = RaytraceBuffer();
    } else if (!output.color0Buffer.defined() && drawCallState.geometryData.color0Buffer.defined()) {
      // Write the color buffer back to BVH if the color buffer is enabled again
      const DxvkBufferSlice slice = DxvkBufferSlice(output.historyBuffer[0]);
      const auto& colorBuffer = drawCallState.geometryData.color0Buffer;
      output.color0Buffer = RaytraceBuffer(slice, colorBuffer.offsetFromSlice(), colorBuffer.stride(), colorBuffer.vertexFormat());
    }

    // NV-DXVK: TF2 worldspace VGUI — propagate the 3 captured auxiliary
    // structured-buffer SRVs (font/img/styles) from RasterGeometry to
    // RaytraceGeometry so updateBufferCache can register them in the
    // bindless storage-buffer table. The VGUI evaluator reads them at hit
    // time via the resulting bindless indices; no interleaving is needed
    // because they're already shader-friendly StructuredBuffer<>'s.
    auto cloneVguiSb = [](const RasterBuffer& src) -> RaytraceBuffer {
      if (!src.defined()) return RaytraceBuffer();
      return RaytraceBuffer(src, src.offsetFromSlice(), src.stride(), src.vertexFormat());
    };
    output.vguiFontBoundsBuffer = cloneVguiSb(input.vguiFontBoundsBuffer);
    output.vguiImgBoundsBuffer  = cloneVguiSb(input.vguiImgBoundsBuffer);
    output.vguiStylesBuffer     = cloneVguiSb(input.vguiStylesBuffer);

    // Update buffers in the cache
    {
      updateBufferCache(inOutGeometry, output);
    }


    // Finalize our modified geometry data to the output
    inOutGeometry = std::move(output);

    return result;
  }


  void SceneManager::onFrameEnd(Rc<DxvkContext> ctx, bool raytracedThisFrame) {
    ScopedCpuProfileZone();

    // Light conversions use replacements and rtx options, which change at frame end

    if (m_gpuResidentScene != nullptr) {
      manageTextureVram();
      m_geo2replacement.clear();

      gpuResidentSceneEndFrame(*m_gpuResidentScene, *this);
      m_cameraManager.onFrameEnd();
      if (raytracedThisFrame) {
        m_graphManager.update(ctx);
      }
      return;
    }

    // Commit this frame's texture registrations for preserve next frame. Must run before
    // manageTextureVram(), which may clear the cache and bump the generation so the
    // following frame takes the dynamic path for every draw call.
    m_textureCacheGenerationValidForPreserve =
        m_device->getCommon()->getTextureManager().getTextureCacheGeneration();

    manageTextureVram();

    m_geo2replacement.clear();

    // Update graphs before applying any hot-reload: invalidateChangedReplacements runs
    // below and marks GraphInstances for GC in the same frame-end, but garbageCollection
    // only runs at the start of the next frame (in prepareSceneData). Running update here
    // ensures it always operates on fully valid instances with live backing data.
    // RtxOptions will still be pending, so any changes to them will apply next frame.
    if (raytracedThisFrame) {
      m_graphManager.update(ctx);
    }

    AssetChanges changes;
    const bool changedSync = m_pReplacer->checkForChanges(ctx);
    const bool appliedRebuild = m_pReplacer->applyPendingRebuilds(ctx, changes);
    // NV-DXVK: a hot reload clears the scene here, it does not go through
    // invalidateChangedReplacements. That only reaches the draw call tracker's
    // instances. Game draws live in the resident scene and are served from it
    // without resolving their material again, so they would keep the old one until
    // the level changes.
    const bool sceneCleared = m_enqueueDelayedClear || changedSync || (appliedRebuild && !changes.empty());
    if (sceneCleared) {
      clear(ctx, true);
      m_enqueueDelayedClear = false;
    }

    // After the clear above, so that a cleared scene plans from scratch.
    // Only a ray-traced frame builds BLASes. Planning on other frames would grant work that the next scene pass builds all at once.
    if (raytracedThisFrame) {
      m_blasBuildBudget.planNextFrame(*m_device, m_accelManager, m_device->getCurrentFrameId(), m_cameraManager.getLastCameraCutFrameId());
    }

    m_cameraManager.onFrameEnd();
    // The exporter is skipped on a cleared frame, because clear() emptied the instance table
    // and an empty snapshot would look like a camera that sees nothing.
    // A request left queued gets a real answer on the next frame.
    // It runs before InstanceManager::onFrameEnd, which resets the surface indices it reports.
    if (raytracedThisFrame && !sceneCleared) {
      m_visibleSetExporter.onFrameEnd(m_cameraManager, m_instanceManager.getInstanceTable(), m_accelManager.getOrderedInstances(),
                                      *getAssetReplacer(), m_device->getCommon()->metaDebugView().ObjectPicking,
                                      m_device->getCurrentFrameId());
    }
    m_instanceManager.onFrameEnd();
    m_previousFrameSceneAvailable = raytracedThisFrame && !sceneCleared && RtxOptions::enablePreviousTLAS();

    // NV-DXVK [Phase2b]: publish the buffer table's size for the flush-side
    // pre-pass, which reads it (drain-ordered, no race) as the overflow
    // predictor because the live count is written on this thread, after the
    // flush.
    //
    // NV-DXVK [stable buffer identity]: THE CLEAR THAT USED TO BE HERE IS GONE,
    // and that is the whole point of the change. Clearing the table every frame
    // is what made a slot index mean nothing outside the frame that produced it,
    // and it is what a surface that was uploaded without being re-derived then
    // read through. Slots are now released by retire() plus the reclaim sweep in
    // garbageCollection(), on evidence that nothing references them. The only
    // remaining whole-table clear is in SceneManager::clear(), where the scene
    // genuinely goes away.
    m_bufferCacheLastFrameCount = m_bufferCache.getTotalCount();
    if (raytracedThisFrame) {
      std::lock_guard lock { m_drawCallMeta.mutex };
      const uint8_t curTick = m_drawCallMeta.ticker;
      const uint8_t nextTick = (m_drawCallMeta.ticker + 1) % m_drawCallMeta.MaxTicks;

      m_drawCallMeta.ready[curTick] = true;

      m_drawCallMeta.infos[nextTick].clear();
      m_drawCallMeta.ready[nextTick] = false;
      m_drawCallMeta.ticker = nextTick;
    }

    m_terrainBaker->onFrameEnd(ctx);

    if (m_opacityMicromapManager) {
      m_opacityMicromapManager->onFrameEnd();
    }
    
    m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
    m_fogStartInMediumMaterialIndex_inCache = UINT32_MAX;
    m_startInMediumMaterialIndex_inCache = UINT32_MAX;
    m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;

    if (m_uniqueObjectSearchDistance != RtxOptions::uniqueObjectDistance()) {
      m_uniqueObjectSearchDistance = RtxOptions::uniqueObjectDistance();
      // Both: game draws resolve instances through the per-BlasEntry maps,
      // replacement/light/API draws through the tracker's.
      m_drawCallCache.rebuildSpatialMaps();
      m_drawCallTracker.rebuildSpatialMaps(m_uniqueObjectSearchDistance * 2.f);
    }

    // NV-DXVK [perf] sec 4c: refresh the binding epoch BEFORE the per-frame caches
    // below are cleared, so a consumer reading it this frame sees the state the
    // indices were actually left in. Summing monotonic counters means any insert,
    // free or clear on either cache moves it, and nothing has to remember to set a
    // flag -- see getBindingEpoch() in the header for why a cross-frame cache of a
    // material index is unsound without this.
    //
    // INSERTS ARE DELIBERATELY EXCLUDED. The first version of this summed insert
    // counts too, and that was wrong in a way the log made obvious: [MatChurn]
    // reports matNew=2..4 and texNew=2 EVERY frame in normal play while matClear,
    // texFree and texClear stay 0, so an insert-sensitive epoch moved every frame
    // and invalidated every cached binding -- tailSkip read 0-4%.
    //
    // An insert cannot invalidate anything. SparseUniqueCache::track either pops a
    // free-list slot or push_back()s; in both cases every existing entry keeps its
    // index. Only free() (which pushes an index back for reuse) and clear() can
    // make a previously-handed-out index refer to something else, and those are
    // exactly the two events a cross-frame binding cache must not miss.
    {
      auto& epochTextureManager = m_device->getCommon()->getTextureManager();
      m_bindingEpoch = m_surfaceMaterialCache.getFreeCount()
                     + m_surfaceMaterialCache.getClearCount()
                     + epochTextureManager.getCacheFreeCount()
                     + epochTextureManager.getCacheClearCount();

      // Finished materials last until something they were built from changes.
      const MaterialInputs inputs { m_bindingEpoch, RtxOptionImpl::getChangeCount(), getTotalMipBias() };
      if (inputs != m_materialInputs || m_preCreationSurfaceMaterialMap.size() > 65536) {
        m_materialInputs = inputs;
        m_preCreationSurfaceMaterialMap.clear();
      }
    }

    // Clear replacement material hashes before the next frame.  These are used by components, so must clear after graphManager updates.
    clearFrameReplacementMaterialHashes();
    
    // Clear mesh hashes before the next frame.  These are used by components, so must clear after graphManager updates.
    clearFrameMeshHashes();
    
    // Reset the fog state to get it re-discovered on the next frame
    ImGUI::SetFogStates(m_fogStates, m_fog.getHash());
    m_fog = FogState();
    m_fogStates.clear();

    
    // Any drawcall translation invalidation has been consumed by this point. Clear the flag before new dirty options are processed.
    RtxOptionManager::clearDrawcallTranslationInvalid();
  }

  std::unordered_set<XXH64_hash_t> uniqueHashes;






  void SceneManager::registerFogState(const DrawCallState& input) {
    if (input.getFogState().mode == FogMode::None) {
      return;
    }
    XXH64_hash_t fogHash = input.getFogState().getHash();
    if (m_fogStates.find(fogHash) != m_fogStates.end()) {
      return;
    }
    // Only do anything if we haven't seen this fog before.
    m_fogStates[fogHash] = input.getFogState();

    std::shared_ptr<MaterialData> pFogReplacement = m_pReplacer->getReplacementMaterial(fogHash);
    if (pFogReplacement) {
      // Track this replacement material hash for hash checking
      trackReplacementMaterialHash(fogHash);
      // Fog has been replaced by a translucent material to start the camera in,
      // meaning that it was being used to indicate 'underwater' or something similar.
      if (pFogReplacement->getType() != MaterialDataType::Translucent) {
        Logger::warn(str::format("Fog replacement materials must be translucent.  Ignoring material for ", std::hex, m_fog.getHash()));
      } else {
        uint32_t id = UINT32_MAX;
        createSurfaceMaterial(*pFogReplacement, input, &id);
        assert(id != UINT32_MAX);
        // NV-DXVK: the FOG member. The Phase2b pre-pass's copy of this block
        // wrote m_startInMediumMaterialIndex_inCache instead -- the resolved
        // value prepareSceneData recomputes every frame FROM this one (external
        // override, else fog) -- so on the sharded path a fog replacement's
        // start-in-medium material was overwritten before it was ever read.
        m_fogStartInMediumMaterialIndex_inCache = id;
      }
    } else if (m_fog.mode == FogMode::None) {
      // render the first unreplaced fog.
      m_fog = input.getFogState();
    }
  }

  void SceneManager::submitDrawState(Rc<DxvkContext> ctx, const DrawCallState& input, const MaterialData* overrideMaterialData) {
    ScopedCpuProfileZone();
    if (m_gpuResidentScene != nullptr) {
      ONCE(Logger::warn("[RTX] Game geometry is not ray traced while rtx.gpuResidentScene is enabled."));
      return;
    }



    // NV-DXVK [Phase2b]: slim path for a sharded draw — the flush-side pre-pass
    // already ran everything between here and processDrawCallState (entry
    // diagnostics, the buffer-cache overflow check, the fog block, the hash +
    // replacement lookup, determineMaterialData), so re-running it would
    // double-mutate the caches it touches. The render material travels in the
    // sidecar, post-instance-manager mutations included. Legacy routes
    // (kLegacyCS / kNone / external draws with no sidecar) fall through to the
    // unchanged full path below.
    if (t_shardedConsume != nullptr
        && t_shardedConsume->route == ShardedDrawInfo::Route::kSharded) {
      assert(t_shardedConsume->renderMaterial != nullptr);
      processDrawCallState(ctx, input, *t_shardedConsume->renderMaterial, nullptr, nullptr);
      return;
    }





    if (m_bufferCache.getTotalCount() >= kBufferCacheLimit && m_bufferCache.getActiveCount() >= kBufferCacheLimit) {
      ONCE(Logger::info("[RTX-Compatibility-Info] This application is pushing more unique buffers than is currently supported - some objects may not raytrace."));
      return;
    }

    registerFogState(input);


    const XXH64_hash_t activeReplacementHash = input.getHash(RtxOptions::geometryAssetHashRule());

    // Track this mesh hash for mesh hash checking
    trackMeshHash(activeReplacementHash);

    std::shared_ptr<const ReplacementBucket> pReplacements = m_pReplacer->getReplacementsForMesh(activeReplacementHash);

    // TODO (REMIX-656): Remove this once we can transition content to new hash
    if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash0) == rules::LegacyAssetHash0) {
      if (!pReplacements) {
        const XXH64_hash_t legacyHash = input.getHashLegacy(rules::LegacyAssetHash0);
        trackMeshHash(legacyHash);
        pReplacements = m_pReplacer->getReplacementsForMesh(legacyHash);
        if (RtxOptions::logLegacyHashReplacementMatches() && pReplacements && uniqueHashes.find(legacyHash) == uniqueHashes.end()) {
          uniqueHashes.insert(legacyHash);
          Logger::info(str::format("[Legacy-Hash-Replacement] Found a mesh referenced from legacyHash0: ", std::hex, legacyHash, ", new hash: ", std::hex, activeReplacementHash));
        }
      }
    }

    if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash1) == rules::LegacyAssetHash1) {
      if (!pReplacements) {
        const XXH64_hash_t legacyHash = input.getHashLegacy(rules::LegacyAssetHash1);
        trackMeshHash(legacyHash);
        pReplacements = m_pReplacer->getReplacementsForMesh(legacyHash);
        if (RtxOptions::logLegacyHashReplacementMatches() && pReplacements && uniqueHashes.find(legacyHash) == uniqueHashes.end()) {
          uniqueHashes.insert(legacyHash);
          Logger::info(str::format("[Legacy-Hash-Replacement] Found a mesh referenced from legacyHash1: ", std::hex, legacyHash, ", new hash: ", std::hex, activeReplacementHash));
        }
      }
    }


    MaterialData renderMaterialData = determineMaterialData(overrideMaterialData, input);


    // A replacement that is still loading, or still waiting for its BLAS build
    // budget, draws its original mesh for now.
    bool replacementPending = false;

    if (pReplacements != nullptr) {
      // NV-DXVK: only asset replacements are tracked per draw call. A game draw
      // resolves its instance through InstanceManager::findSimilarInstance
      // (per-BlasEntry spatial maps, stable prop ids, fanout split) and is held
      // and reaped at the instance level, so it takes neither a
      // ReplacementInstance nor upstream's preserve path -- this fork's resident
      // scene and fast instance update cover that ground for it.
      //
      // A rigid part is moved by its bone in its own instance transform (RasterGeometry::rigidBone).
      // Its motion vectors come from that instance's previous transform, so each draw must keep its own instance.
      // Instances of a skinned mesh can share one objectToWorld and differ only in their bones, so the bones decide between them.
      const std::vector<uint32_t>* pRigidBones = !pReplacements->rigidBones.empty() ? &pReplacements->rigidBones : nullptr;
      ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(
          input, m_rayPortalManager, overrideMaterialData, pRigidBones);

      const uint32_t currentFrameId = m_device->getCurrentFrameId();
      const bool secondSubmissionThisFrame = (replacementInstance->frameLastSeen == currentFrameId);

      if (!pReplacements->stale) {
        auto& geometryInitializer = m_device->getCommon()->getGeometryInitializer();

        // Check if replacement geometries are ready
        for (auto& replacement : pReplacements->replacements) {
          if (!replacement.geometry) {
            continue;
          }

          GeometryInitializer::setLastUsedFrame(replacement.geometry, currentFrameId);

          if (!geometryInitializer.isReady(replacement.geometry)) {
            // Not ready yet - schedule replacement geometry initialization
            geometryInitializer.scheduleInitialize(replacement.geometry);
            replacementPending = true;
          }
        }
      }

      // A ready replacement keeps drawing its original mesh until the BLAS build budget admits it.
      // Skinned draws, such as view models and characters, are not budgeted: they build or refit their BLASes every frame anyway.
      // Only meshes that draw with a material that is not ignored build a BLAS, with the materials drawReplacements gives them.
      // A mesh that this replacement still has an instance of, for example one kept alive by anti-culling, keeps its BLAS.
      if (!replacementPending && !pReplacements->stale && input.getSkinningState().boneHash == 0 &&
          m_blasBuildBudget.needsAdmission(*pReplacements, currentFrameId)) {
        const MaterialData* pMaterial = &renderMaterialData;
        const bool active = replacementInstance->activeReplacements == pReplacements;
        std::vector<bool> buildsGeometry(pReplacements->replacements.size());
        for (size_t i = 0; i < buildsGeometry.size(); ++i) {
          const AssetReplacement& replacement = pReplacements->replacements[i];
          if (const MaterialData* pReplacementMaterial = getReplacementMeshMaterial(replacement)) {
            pMaterial = pReplacementMaterial;
          }
          const bool instanced = active && i < replacementInstance->prims.size() && replacementInstance->prims[i].getInstance() != nullptr;
          buildsGeometry[i] = replacement.geometry != nullptr && !pMaterial->getIgnored() && !instanced;
        }
        replacementPending = !m_blasBuildBudget.admit(pReplacements, buildsGeometry, input, currentFrameId);
      }

      if (!replacementPending) {
        // drawReplacements needs the prims set up for this bucket, so reset them when
        // the replacement set changes (async load completing, hot reload, variant toggle).
        if (replacementInstance->activeReplacements != pReplacements) {
          replacementInstance->setup({}, pReplacements->replacements.size(), pReplacements);
        }

        // Recompute dynamic-feature bits on each dynamic update.
        replacementInstance->dirtyFlags.clr(ReplacementInstance::kDynamicFeatureMask);

        drawReplacements(ctx, &input, pReplacements, renderMaterialData, replacementInstance);
      } else if (replacementInstance->activeReplacements != nullptr) {
        // The game draw below takes over, so let go of what the replacement drew.
        replacementInstance->clear();
      }

      // Tracker state for the ReplacementInstance GC (anti-culling, age) and for
      // next frame's lookup drift check.
      replacementInstance->frameLastSeen = currentFrameId;
      replacementInstance->categoryFlags = input.getCategoryFlags().raw();
      replacementInstance->isSkinned = input.getSkinningState().numBones > 0;
      // On the first submission of a new frame, refresh the cached source buffer from this draw. Only
      // the first submission updates it, so the identity is deterministic (the first pass's buffer).
      if (!secondSubmissionThisFrame) {
        replacementInstance->sourceVertexBufferAddress = input.getGeometryData().sourceVertexBufferAddress;
      }
      replacementInstance->textureTransform = input.getTransformData().textureTransform;
      replacementInstance->texgenMode = input.getTransformData().texgenMode;
    }

    if (replacementPending) {
      // NV-DXVK [ResidentScene]: without a resident key. A record built from the
      // stand-in would let later frames keep it alive without coming back here, and
      // the replacement would never be asked about again.
      DrawCallState originalDraw = input;
      originalDraw.residentKey = 0ull;
      processDrawCallState(ctx, originalDraw, renderMaterialData, nullptr, nullptr, nullptr);
    } else if (pReplacements == nullptr) {
      processDrawCallState(ctx, input, renderMaterialData, nullptr, nullptr, nullptr);
    }
  }


  // Runs on any thread.
  MaterialData SceneManager::determineMaterialData(const MaterialData* overrideMaterialData, const DrawCallState& input) const {
    ScopedCpuProfileZone();
    if (overrideMaterialData != nullptr) {
      return *overrideMaterialData;
    }

    // Test if any direct material replacements exist.
    const auto pReplacementMaterial = input.findMaterialReplacement(
      [this](XXH64_hash_t hash) { return m_pReplacer->getReplacementMaterial(hash); });
    if (pReplacementMaterial != nullptr) {
      // Copy, since the legacy material is merged into it.
      MaterialData renderMaterialData = *pReplacementMaterial;
      renderMaterialData.mergeLegacyMaterial(input.getMaterialData());
      return renderMaterialData;
    }

    // Check if a Ray Portal override is needed.
    size_t rayPortalTextureIndex;
    if (RtxOptions::getRayPortalTextureIndex(input.getMaterialData().getHash(), rayPortalTextureIndex)) {
      assert(rayPortalTextureIndex < maxRayPortalCount);
      assert(rayPortalTextureIndex < (std::numeric_limits<uint8_t>::max)());
      MaterialData renderMaterialData = input.getMaterialData().as<RayPortalMaterialData>();
      renderMaterialData.getRayPortalMaterialData().setRayPortalIndex(rayPortalTextureIndex);
      return renderMaterialData;
    }

    return input.getMaterialData().as<OpaqueMaterialData>();
  }

  void SceneManager::createEffectLight(Rc<DxvkContext> ctx, const DrawCallState& input, const RtInstance* instance) {
    const float effectLightIntensity = RtxOptions::effectLightIntensity();
    if (effectLightIntensity <= 0.f)
      return;

    const RasterGeometry& geometryData = input.getGeometryData();

    const GeometryBufferData bufferData(geometryData);
    
    if (!bufferData.indexData && geometryData.indexCount > 0 || !bufferData.positionData)
      return;

    // Find centroid of point cloud.
    Vector3 centroid = Vector3();
    uint32_t counter = 0;
    if (geometryData.indexCount > 0) {
      for (uint32_t i = 0; i < geometryData.indexCount; i++) {
        const uint16_t index = bufferData.getIndex(i);
        centroid += bufferData.getPosition(index);
        ++counter;
      }
    } else {
      for (uint32_t i = 0; i < geometryData.vertexCount; i++) {
        centroid += bufferData.getPosition(i);
        ++counter;
      }
    }
    centroid /= (float) counter;
    
    const Vector4 renderingPos = input.getTransformData().objectToView * Vector4(centroid.x, centroid.y, centroid.z, 1.0f);
    // Note: False used in getViewToWorld since the renderingPos of the object is defined with respect to the game's object to view
    // matrix, not our freecam's, and as such we want to convert it back to world space using the matching matrix.
    const Vector4 worldPos{ getCamera().getViewToWorld(false) * Vector4d{ renderingPos } };

    RtLightShaping shaping{};

    float lightRadius = std::max(RtxOptions::effectLightRadius(), 1e-3f);
    const Vector3 lightPosition { worldPos.x, worldPos.y, worldPos.z };
    Vector3 lightRadiance;
    if (RtxOptions::effectLightPlasmaBall()) {
      // Todo: Make these options more configurable via config options.
      const double timeMilliseconds = static_cast<double>(GlobalTime::get().absoluteTimeMs());
      const double animationPhase = sin(timeMilliseconds * 0.006) * 0.5 + 0.5;
      lightRadiance = lerp(Vector3(1.f, 0.921f, 0.738f), Vector3(1.f, 0.521f, 0.238f), animationPhase);
    } else {
      const auto& diffuse = input.getMaterialData().getLegacyMaterial().Diffuse;
      lightRadiance = Vector3(diffuse[0], diffuse[1], diffuse[2]) * RtxOptions::effectLightColor();
    }
    const float surfaceArea = 4.f * kPi * lightRadius * lightRadius;
    const float radianceFactor = 1e5f * effectLightIntensity / surfaceArea;
    lightRadiance *= radianceFactor;

    RtLight rtLight(RtSphereLight(lightPosition, lightRadiance, lightRadius, shaping));
    rtLight.isDynamic = true;

    m_lightManager.addLight(rtLight, input, RtLightAntiCullingType::MeshReplacement);
  }

  std::optional<DrawCallState> SceneManager::buildReplacementMeshDrawCallState(
      const DrawCallState& input,
      const AssetReplacement& replacement) {
    if (replacement.includeOriginal) {
      auto newDrawCallState = std::make_optional<DrawCallState>(input);
      newDrawCallState->modifyCategoryFlags() = replacement.categories.applyCategoryFlags(newDrawCallState->getCategoryFlags());
      // NV-DXVK [fanout split]: a replacement prim must resolve to exactly one
      // RtInstance -- drawReplacements stores it in ReplacementInstance::prims.
      // Clearing the flag keeps a replaced fanout batch on the point-instancer path.
      newDrawCallState->modifyTransformData().isFanoutBatch = false;
      return newDrawCallState;
    }

    if (replacement.type == AssetReplacement::eMesh) {
      auto newDrawCallState = std::make_optional<DrawCallState>(input);

      DrawCallTransforms& transforms = newDrawCallState->modifyTransformData();
      // NV-DXVK [fanout split]: as above -- one RtInstance per replacement prim.
      // The transforms here are the replacement's own GeomPointInstancer set,
      // which is a stable authored batch and belongs on the PI path anyway.
      transforms.isFanoutBatch = false;
      transforms.objectToWorld = transforms.objectToWorld * replacement.replacementToObject;
      transforms.objectToView = transforms.objectToView * replacement.replacementToObject;
      if (replacement.instancesToObject && !replacement.instancesToObject->empty()) {
        transforms.instancesToObject = replacement.instancesToObject;
      } else {
        transforms.instancesToObject = nullptr;
      }
      // Mesh replacements don't support these.
      transforms.textureTransform = Matrix4();
      transforms.texgenMode = TexGenMode::None;

      // RasterGeometry is a value member of MeshReplacement, not separately allocated.
      // The aliasing ctor makes a shared_ptr<RasterGeometry> that shares the ref-count
      // of the MeshReplacement, keeping it alive for the BlasEntry's lifetime.
      newDrawCallState->overrideGeometryData(
        std::shared_ptr<const RasterGeometry>(replacement.geometry, &replacement.geometry->data));
      newDrawCallState->modifyCategoryFlags() = replacement.categories.applyCategoryFlags(newDrawCallState->getCategoryFlags());
      newDrawCallState->isReplacementMesh = true;

      // rtx.bakeRigidReplacementSkinning: static geometry that follows one bone of a skinned draw is moved by that bone.
      // A draw without bones already has its one bone in objectToWorld (see finalizeSkinningData).
      // A bone the draw lacks has a zero matrix, and a bone that collapses some axes keeps the others.
      // A bone that stays singular, such as a rank-two matrix with no short axis, is nudged to an invertible matrix that keeps its other dimensions.
      // Skinning would flatten the part onto a plane, which a rigid transform cannot do, so the part is squeezed almost flat instead.
      // Only a bone with non-finite axes shrinks the part to a point.
      SkinningData& skinning = newDrawCallState->getSkinningStateMutable();
      const int32_t rigidBone = replacement.geometry->data.rigidBone;
      if (rigidBone >= 0 && skinning.numBones > 0) {
        const uint32_t boneCount = std::min(skinning.numBones, uint32_t(skinning.pBoneMatrices.size()));
        Matrix4 bone = uint32_t(rigidBone) < boneCount ? skinning.pBoneMatrices[rigidBone] : Matrix4(0.f);

        // Skinning writes only the position's xyz, so the next transform sees a point with w = 1: the bone is affine, whatever its homogeneous row holds.
        // A bone the draw lacks, or with a non-finite translation, has no translation.
        bone[0].w = bone[1].w = bone[2].w = 0.f;
        bone[3].w = 1.f;
        if (!std::isfinite(bone[3].x) || !std::isfinite(bone[3].y) || !std::isfinite(bone[3].z)) {
          bone[3] = Vector4(0.f, 0.f, 0.f, 1.f);
        }

        // A bone needs repair only when both it and the placed part fail the test.
        // So a nearly singular bone that the placement makes up for is kept, and so is a sound bone under a thin placement.
        // The determinant is compared to the product of the axis lengths, so a large scale of one axis does not read as a collapse.
        const Matrix3 placement3(transforms.objectToWorld);
        const auto isInvertible = [](const Matrix3& m) {
          const float axisVolume = length(m[0]) * length(m[1]) * length(m[2]);
          return std::abs(dot(cross(m[0], m[1]), m[2])) > 1e-6f * axisVolume;
        };
        const auto needsRepair = [&](const Matrix4& b) {
          return !isInvertible(Matrix3(b)) && !isInvertible(placement3 * Matrix3(b));
        };
        const auto isFinite = [](const Matrix3& m) {
          for (uint32_t axis = 0; axis < 3; ++axis) {
            if (!std::isfinite(m[axis].x) || !std::isfinite(m[axis].y) || !std::isfinite(m[axis].z)) {
              return false;
            }
          }
          return true;
        };

        constexpr float kCollapsed = 1e-4f;
        if (!isFinite(Matrix3(bone))) {
          bone[0] = Vector4(kCollapsed, 0.f, 0.f, 0.f);
          bone[1] = Vector4(0.f, kCollapsed, 0.f, 0.f);
          bone[2] = Vector4(0.f, 0.f, kCollapsed, 0.f);
        }

        // Only the bone is repaired, as only it can be at fault when the placement is invertible.
        // A singular placement, such as one that scales an object to nothing to hide it, is drawn as it is, like any draw with that placement.
        if (needsRepair(bone) && isInvertible(placement3)) {
          // Only the axes the bone collapses are shrunk, so the dimensions it keeps survive
          const float maxBoneAxis = std::max({ length(bone[0].xyz()), length(bone[1].xyz()), length(bone[2].xyz()) });
          for (uint32_t axis = 0; axis < 3; ++axis) {
            if (length(bone[axis].xyz()) <= 1e-6f * maxBoneAxis) {
              bone[axis] = Vector4(axis == 0 ? kCollapsed : 0.f, axis == 1 ? kCollapsed : 0.f, axis == 2 ? kCollapsed : 0.f, 0.f);
            }
          }

          if (needsRepair(bone)) {
            // Adding a small multiple of the identity leaves the bone's other axes almost unchanged and makes it invertible
            const Matrix4 singularBone = bone;
            const float singularMaxBoneAxis = std::max({ length(bone[0].xyz()), length(bone[1].xyz()), length(bone[2].xyz()) });
            for (float nudge = kCollapsed; nudge <= 1.f && needsRepair(bone); nudge *= 4.f) {
              bone = singularBone;
              for (uint32_t axis = 0; axis < 3; ++axis) {
                bone[axis][axis] += nudge * singularMaxBoneAxis;
              }
            }
          }

          if (needsRepair(bone)) {
            bone[0] = Vector4(kCollapsed, 0.f, 0.f, 0.f);
            bone[1] = Vector4(0.f, kCollapsed, 0.f, 0.f);
            bone[2] = Vector4(0.f, 0.f, kCollapsed, 0.f);
          }
        }

        // Normals are turned as skinning turns them: by the bone, then by the inverse transpose of the placement.
        // That needs no inverse of the bone, which can be nearly singular.
        // A singular placement has no inverse, so its cofactor matrix turns the normals instead.
        // That is the inverse transpose scaled by the determinant, and it keeps the normal of a placement that flattens the object.
        Matrix3 normalPlacement = transpose(inverse(placement3));
        if (!isFinite(normalPlacement)) {
          const float determinant = dot(cross(placement3[0], placement3[1]), placement3[2]);
          normalPlacement = Matrix3(cross(placement3[1], placement3[2]), cross(placement3[2], placement3[0]), cross(placement3[0], placement3[1]));
          normalPlacement = determinant < 0.f ? normalPlacement * -1.f : normalPlacement;
        }
        const Matrix3 normalObjectToWorld = normalPlacement * Matrix3(bone);

        transforms.objectToWorld = transforms.objectToWorld * bone;
        transforms.objectToView = transforms.objectToView * bone;
        // Only a placement with non-finite axes, which no normal matrix can turn, keeps the default.
        if (isFinite(normalObjectToWorld)) {
          transforms.normalObjectToWorld = normalObjectToWorld;
        }
        skinning = SkinningData();
      }
      return newDrawCallState;
    }

    return std::nullopt;
  }

  void SceneManager::registerReplacement(const DrawCallState& state, const std::shared_ptr<MeshReplacement>& replacement) {
    if (replacement == nullptr) {
      return;
    }

    m_geo2replacement.try_emplace(&state.getGeometryData(), replacement);
  }

  std::shared_ptr<const RasterGeometry> SceneManager::promoteReplacement(const Rc<DxvkContext>& ctx, const DrawCallState& state) {
    auto it = m_geo2replacement.find(&state.getGeometryData());
    if (it == m_geo2replacement.end()) {
      return nullptr;
    }

    return m_device->getCommon()->getGeometryInitializer().promoteToDeviceLocal(ctx, it->second);
  }

  void SceneManager::drawReplacements(Rc<DxvkContext> ctx, const DrawCallState* input, const std::shared_ptr<const ReplacementBucket>& pReplacements, MaterialData& renderMaterialData, ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    if (pReplacements == nullptr) {
      assert(false && "pReplacements should never be nullptr here");
      ONCE(Logger::err("pReplacements should never be nullptr in SceneManager::drawReplacements"));
      return;
    }

    const std::vector<AssetReplacement>& replacements = pReplacements->replacements;
    if (replacementInstance->prims.size() != replacements.size()) {
      ONCE(Logger::err(str::format(
        "SceneManager::drawReplacements: Expected ", replacements.size(),
        " replacement slots, found ", replacementInstance->prims.size(),
        " for mesh hash 0x", std::hex, input->getHash(RtxOptions::geometryAssetHashRule()), ".")));
      assert(false && "Replacement slot count does not match the replacement bucket");
      return;
    }

    for (size_t i = 0; i < replacements.size(); i++) {
      auto& replacement = replacements[i];
      RtInstance* instance = nullptr;

      std::optional<DrawCallState> newDrawCallState = SceneManager::buildReplacementMeshDrawCallState(*input, replacement);
      if (newDrawCallState.has_value()) {
        if (!replacement.includeOriginal) {
          registerReplacement(*newDrawCallState, replacement.geometry);
        }

        // Note: Material Data replaced if a replacement is specified in the Mesh Replacement.
        // Only meaningful when geometry is replaced (eMesh); the includeOriginal branch keeps the
        // game's original material data.
        if (const MaterialData* pReplacementMaterial = getReplacementMeshMaterial(replacement)) {
          renderMaterialData = *pReplacementMaterial;
        }

        const RtxParticleSystemDesc* pParticleSystemDesc = replacement.particleSystem.has_value() ? &replacement.particleSystem.value() : nullptr;
        RtInstance* existingInstance = replacementInstance->prims[i].getInstance();
        instance = processDrawCallState(ctx, *newDrawCallState, renderMaterialData, replacementInstance, existingInstance, pParticleSystemDesc);
      }

      if (instance != nullptr) {
        if (replacementInstance->prims[i].getUntyped() != instance) {
          instance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, instance, PrimInstance::Type::Instance);
        }
        replacementInstance->promoteMeshRoot(i);
        markReplacementGeometryResident(*instance);
      }
    }

    processReplacementLights(input, pReplacements.get(), replacementInstance);
    processReplacementGraphs(ctx, input, pReplacements.get(), replacementInstance);

    replacementInstance->recalculateBoundingBox(
        input->getTransformData().objectToWorld,
        &input->getGeometryData().boundingBox);
  }
  
  void SceneManager::processReplacementLights(
      const DrawCallState* input, const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      auto&& replacement = pReplacements->replacements[i];
      if (replacement.type == AssetReplacement::eLight) {
        if (replacementInstance->root.getUntyped() == nullptr) {
          Logger::err(str::format(
              "Light prims anchored to a mesh replacement must also include actual meshes.  mesh hash: ",
              std::hex, input->getHash(RtxOptions::geometryAssetHashRule())
          ));
          break;
        }
        if (replacement.lightData.has_value()) {
          RtLight objectSpaceLight = replacement.lightData->toRtLight();

          // Transform to world space for the actual light creation
          RtLight localLight = objectSpaceLight;
          localLight.applyTransform(input->getTransformData().objectToWorld);

          RtLight* existingLight = (replacementInstance->prims.size() > i)
              ? replacementInstance->prims[i].getLight() : nullptr;
          if (existingLight != nullptr) {
            if (existingLight->getPrimInstanceOwner().getReplacementInstance() != replacementInstance) {
              ONCE(assert(false && "light in a replacementInstance believes it is owned by a different replacementInstance."));
            }
            m_lightManager.updateExternallyTrackedLight(existingLight, localLight);
          } else {
            RtLight* newLight = m_lightManager.createExternallyTrackedLight(localLight);
            newLight->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, newLight, PrimInstance::Type::Light);
          }
        }
      }
    }
  }

  void SceneManager::processReplacementGraphs(
      Rc<DxvkContext> ctx, const DrawCallState* input, const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      auto&& replacement = pReplacements->replacements[i];
      if (replacement.type == AssetReplacement::eGraph) {
        bool hasGraph = (replacementInstance->prims.size() > i) &&
                        (replacementInstance->prims[i].getGraph() != nullptr);
        if (!hasGraph) {
          if (!replacement.graphState) {
            Logger::err(str::format(
                "Graph prims missing graph state in mesh replacement.  mesh hash: ",
                std::hex, input->getHash(RtxOptions::geometryAssetHashRule())
            ));
            break;
          }
          GraphInstance* graphInstance = m_graphManager.addInstance(ctx, replacement.graphState);
          if (graphInstance) {
            graphInstance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, graphInstance, PrimInstance::Type::Graph);
          }
        }
      }
    }
  }

  namespace {
    // The buffers a RaytraceGeometry can hold a bindless slot for, each paired
    // with the field that holds the slot.
    //
    // ONE list, walked by both the bind and the retire, because the two used to
    // be separate hand-written runs of if/else and a buffer added to the geometry
    // has to reach both of them. Miss the bind and the surface reads a stale
    // slot; miss the retire and the slot is never reclaimed. Order is the order
    // the tape used to append in, kept so slot numbers in an old log still read
    // sensibly against a new one.
    struct GeoBufferSlot {
      RaytraceBuffer RaytraceGeometry::* buffer;
      uint32_t RaytraceGeometry::* index;
    };

    constexpr GeoBufferSlot kGeoBufferSlots[] = {
      { &RaytraceGeometry::indexBuffer,            &RaytraceGeometry::indexBufferIndex },
      { &RaytraceGeometry::normalBuffer,           &RaytraceGeometry::normalBufferIndex },
      { &RaytraceGeometry::color0Buffer,           &RaytraceGeometry::color0BufferIndex },
      { &RaytraceGeometry::texcoordBuffer,         &RaytraceGeometry::texcoordBufferIndex },
      { &RaytraceGeometry::texcoordBoundsBuffer,   &RaytraceGeometry::texcoordBoundsBufferIndex },
      { &RaytraceGeometry::positionBuffer,         &RaytraceGeometry::positionBufferIndex },
      { &RaytraceGeometry::previousPositionBuffer, &RaytraceGeometry::previousPositionBufferIndex },
      { &RaytraceGeometry::particlePickingBuffer,  &RaytraceGeometry::particlePickingBufferIndex },
      // NV-DXVK: TF2 worldspace VGUI auxiliary structured buffers. These are the
      // game's own SRVs rather than buffers Remix allocated, and they are
      // re-cloned from the draw on every call, so if the game renames one the
      // geometry silently starts holding a different slice. That is the reason
      // the retire below cannot assume only a destroyed geometry orphans slots.
      { &RaytraceGeometry::vguiFontBoundsBuffer,   &RaytraceGeometry::vguiFontBoundsBufferIndex },
      { &RaytraceGeometry::vguiImgBoundsBuffer,    &RaytraceGeometry::vguiImgBoundsBufferIndex },
      { &RaytraceGeometry::vguiStylesBuffer,       &RaytraceGeometry::vguiStylesBufferIndex },
    };

    constexpr size_t kGeoBufferSlotCount = sizeof(kGeoBufferSlots) / sizeof(kGeoBufferSlots[0]);
  }

  void SceneManager::updateBufferCache(const RaytraceGeometry& oldGeoData, RaytraceGeometry& newGeoData) {
    ScopedCpuProfileZone();

    const uint32_t frameId = m_device->getCurrentFrameId();

    // BIND. newGeoData was copied from oldGeoData before the bake, so every index
    // field already holds the slot the previous bake handed it. Slots are stable
    // now, so a field whose buffer did not move needs no work at all -- the index
    // it is already carrying still names the same buffer. The tape had to
    // re-track every field of every draw every frame only because its indices did
    // not survive the frame boundary; nine slice compares replace nine appends.
    //
    // retain() asks the table whether the slot still holds this exact buffer
    // rather than comparing against oldGeoData, and re-asserts ownership when it
    // does. The re-assertion matters for the buffers several geometries share
    // (the VGUI structured buffers), where one geometry being destroyed retires a
    // slot another one still holds.
    for (const GeoBufferSlot& slot : kGeoBufferSlots) {
      const RaytraceBuffer& buffer = newGeoData.*(slot.buffer);
      uint32_t& index = newGeoData.*(slot.index);

      if (!buffer.defined()) {
        index = kSurfaceInvalidBufferIndex;
        continue;
      }

      if (index != kSurfaceInvalidBufferIndex && m_bufferCache.retain(index, buffer, frameId)) {
        continue;
      }

      index = m_bufferCache.track(buffer, frameId);
    }

    // RETIRE. A bake can replace the buffers this geometry holds: a vertex count
    // change reallocates both history buffers, and the VGUI structured buffers
    // are re-cloned from the draw on every call, so they follow the game's own
    // SRV. Whatever the geometry no longer references has to be handed back, or
    // the table grows without bound -- and it is the LIVE geometry that does
    // this, so retiring only on destruction would not be enough.
    //
    // Compare against the WHOLE new set, not field by field. The two history
    // buffers exchange roles on every vertex update -- position takes what was
    // previous-position and vice versa -- so a field-by-field comparison would
    // report both as changed and retire a buffer the geometry still holds.
    //
    // The cheap test first: when every field is unchanged there is nothing to
    // retire, and that is the overwhelmingly common case (a draw that resolved to
    // kUpdateInstance touches no buffer at all).
    bool anyBufferMoved = false;
    for (const GeoBufferSlot& slot : kGeoBufferSlots) {
      if (!(oldGeoData.*(slot.buffer)).matches(newGeoData.*(slot.buffer))) {
        anyBufferMoved = true;
        break;
      }
    }

    if (!anyBufferMoved) {
      return;
    }

    for (size_t i = 0; i < kGeoBufferSlotCount; ++i) {
      const RaytraceBuffer& released = oldGeoData.*(kGeoBufferSlots[i].buffer);
      if (!released.defined()) {
        continue;
      }

      bool stillHeld = false;
      for (size_t j = 0; j < kGeoBufferSlotCount && !stillHeld; ++j) {
        const RaytraceBuffer& kept = newGeoData.*(kGeoBufferSlots[j].buffer);
        stillHeld = kept.defined() && kept.matches(released);
      }

      if (!stillHeld) {
        m_bufferCache.retire(released);
      }
    }
  }

  void SceneManager::retireGeometryBufferSlots(const RaytraceGeometry& geoData) {
    for (const GeoBufferSlot& slot : kGeoBufferSlots) {
      const RaytraceBuffer& buffer = geoData.*(slot.buffer);
      if (buffer.defined()) {
        m_bufferCache.retire(buffer);
      }
    }
  }

  void SceneManager::syncLinkedInstances(BlasEntry* pBlas) {
    // [GpuScene] slice 8b: these instances are rewritten without a stamp, so
    // tell the surface pack its predictor may not vouch for them.
    ++pBlas->surfaceInputGen;
    for (RtInstance* inst : pBlas->getLinkedInstances()) {
      inst->syncBufferIndicesFromBlas();
    }
  }

  void SceneManager::unregisterGeometryBuffers(RaytraceGeometry& geo) {
    // NV-DXVK: this fork's BufferSlotTable has no per-slot refcount to release.
    // The geometry lets go of its slots by retiring them (reclaim() frees them
    // once no surface reads through them), and forgets the indices.
    retireGeometryBufferSlots(geo);
    for (const GeoBufferSlot& slot : kGeoBufferSlots) {
      geo.*(slot.index) = kSurfaceInvalidBufferIndex;
    }
  }

  void SceneManager::verifyAndReleaseBufferCache() {
    for (auto& [hash, entry] : m_drawCallCache.getEntries()) {
      unregisterGeometryBuffers(entry.modifiedGeometryData);
    }
    // Every slot is owned by some geometry, so once every geometry has let go,
    // every slot the table still holds must be retired.
    const uint32_t unretired = m_bufferCache.getActiveCount() - m_bufferCache.getRetiredCount();
    if (unretired != 0) {
      ONCE(Logger::warn(str::format("[RTX] BufferSlotTable: ", unretired,
                                    " slot(s) still owned after every geometry retired its buffers at scene clear")));
    }
  }

  const MaterialData* SceneManager::getReplacementMeshMaterial(const AssetReplacement& replacement) {
    return !replacement.includeOriginal && replacement.type == AssetReplacement::eMesh ? replacement.materialData.get() : nullptr;
  }

  void SceneManager::markReplacementGeometryResident(RtInstance& instance) {
    const PrimInstanceOwner& owner = instance.getPrimInstanceOwner();
    const ReplacementInstance* pReplacementInstance = owner.getReplacementInstance();
    if (pReplacementInstance == nullptr || pReplacementInstance->activeReplacements == nullptr) {
      return;
    }
    const std::vector<AssetReplacement>& replacements = pReplacementInstance->activeReplacements->replacements;
    const size_t index = owner.getReplacementIndex();
    if (index < replacements.size() && replacements[index].geometry != nullptr) {
      m_blasBuildBudget.markResident(*replacements[index].geometry, m_device->getCurrentFrameId());
    }
  }

  void SceneManager::preserveInstance(
      RtInstance& instance,
      const DrawCallState* pInput) {
    ScopedCpuProfileZone();
    BlasEntry* pBlas = instance.getBlas();
    if (pBlas == nullptr) {
      return;
    }

    instance.setFrameLastUpdated(m_device->getCurrentFrameId());

    // One-shot cleanup for the first preserve frame after a dynamic update; isPreservePath is
    // false on the dynamic path, so flipping it here doubles as the "first frame" signal.
    if (!instance.surface.isPreservePath) {
      instance.surface.isPreservePath = true;

      // The last dynamic update may have left hasMaterialChanged == true.
      instance.surface.hasMaterialChanged = false;

      // The last dynamic update may have left prevObjectToWorld != objectToWorld and
      // isStatic == false (e.g. after a transform-changing move()). Re-sync once.
      if (!instance.surface.isStatic) {
        instance.surface.prevObjectToWorld = instance.surface.objectToWorld;
        instance.surface.isStatic = true;
      }
    }

    // On the first preserve encounter per frame, release the previousPositionBuffer slot
    // so instances don't carry a stale previous-position index forward. Subsequent preserve
    // draws on the same BLAS this frame skip this (frameLastTouched already == current).
    if (pBlas->frameLastTouched != m_device->getCurrentFrameId()
        && pBlas->modifiedGeometryData.previousPositionBuffer.defined()) {
      const RaytraceGeometry oldGeoData = pBlas->modifiedGeometryData;
      pBlas->modifiedGeometryData.previousPositionBuffer = RaytraceBuffer();
      updateBufferCache(oldGeoData, pBlas->modifiedGeometryData);
      syncLinkedInstances(pBlas);
    }

    pBlas->frameLastTouched = m_device->getCurrentFrameId();
    markReplacementGeometryResident(instance);

    const uint32_t surfaceMatIdx = instance.surface.surfaceMaterialIndex;

    // Ray Portal refresh on the preserve path. RayPortalManager::clear() wipes m_rayPortalInfos
    // every frame in endFrame, so processRayPortalData must repopulate the slot for any portal
    // instance still present. The cached RtSurfaceMaterial supplies the RayPortalIndex and the
    // resource-cache key processRayPortalData needs.
    if (instance.getMaterialType() == MaterialDataType::RayPortal &&
        surfaceMatIdx < m_surfaceMaterialCache.getTotalCount()) {
      const RtSurfaceMaterial& surfaceMaterial = m_surfaceMaterialCache.getObjectTable()[surfaceMatIdx];
      if (surfaceMaterial.getType() == RtSurfaceMaterialType::RayPortal) {
        // The masks decide where the portal is and have no sampler feedback: track them every frame it is drawn
        const RtRayPortalSurfaceMaterial& portal = surfaceMaterial.getRayPortalSurfaceMaterial();
        const std::vector<TextureRef>& textures = m_device->getCommon()->getTextureManager().getTextureTable();
        for (uint32_t maskIndex : { portal.getMaskTextureIndex(), portal.getMaskTextureIndex2() }) {
          if (maskIndex < textures.size()) {
            const TextureRef mask = textures[maskIndex];
            trackTexture(mask, maskIndex, true, false);
          }
        }
        m_rayPortalManager.processRayPortalData(instance, surfaceMaterial);
      }
    }

    // m_billboards is cleared every frame in InstanceManager::onFrameEnd, so re-run the
    // billboard step to repopulate it and refresh m_firstBillboard / m_billboardCount for
    // this frame's unordered TLAS. pInput is null on the anti-culling preserve path;
    // those instances are off-screen and don't need portal-space billboards.
    if (pInput != nullptr && m_cameraManager.isCameraValid(CameraType::Main)) {
      m_instanceManager.refreshBillboardsForCurrentFrame(
          instance,
          pInput->cameraType,
          m_cameraManager.getMainCamera().getDirection(false));
    }
  }

  void SceneManager::syncPreservedReplacementMeshesState(
      const DrawCallState& input,
      const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance) {
    if (pReplacements == nullptr) {
      return;
    }
    // Push this frame's per-replacement DrawCallState into each prim's BlasEntry::input.
    // Preserve path: RtInstance state is unchanged from the last dynamic update; only BLAS
    // input tracks remix state. The construction matches drawReplacements() (both share
    // buildReplacementMeshDrawCallState) so dynamic and preserve paths feed identical
    // DrawCallStates into the BlasEntry.
    for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
      if (replacementInstance->prims.size() <= i) {
        break;
      }
      RtInstance* instance = replacementInstance->prims[i].getInstance();
      if (instance == nullptr) {
        continue;
      }
      BlasEntry* pBlas = instance->getBlas();
      if (pBlas == nullptr) {
        continue;
      }
      std::optional<DrawCallState> newDrawCallState =
          SceneManager::buildReplacementMeshDrawCallState(input, pReplacements->replacements[i]);
      if (newDrawCallState.has_value()) {
        pBlas->input = *newDrawCallState;
      }
    }
  }

  void SceneManager::preserveReplacementInstance(
      Rc<DxvkContext> ctx,
      const DrawCallState& input,
      const std::shared_ptr<const ReplacementBucket>& pReplacements,
      ReplacementInstance* replacementInstance) {
    ScopedCpuProfileZone();
    // Refresh BlasEntry::input with this frame's draw state BEFORE dispatching preserveInstance.
    // refreshBillboardsForCurrentFrame -> createBeams / createBillboards consult
    // pBlas->input.getGeometryData() and call mapPtr() on its RasterBuffer slices to read
    // CPU-side positions/texcoords. If pBlas->input is left over from a previous frame, those
    // slices may reference vertex memory that has been recycled (notably with useSharedHeap=off
    // in the bridge), giving zero-fill positions and tripping the normalize() assert in
    // createBeams. Refreshing here keeps the dynamic and preserve paths feeding the same
    // frame's geometry into billboard / beam creation.
    if (pReplacements != nullptr) {
      syncPreservedReplacementMeshesState(input, pReplacements.get(), replacementInstance);
    } else if (replacementInstance->prims.size() > 0) {
      RtInstance* inst = replacementInstance->prims[0].getInstance();
      if (inst != nullptr && inst->getBlas() != nullptr) {
        inst->getBlas()->input = input;
      }
    }

    // Re-register per-frame buffer cache indices (same order as dynamic path: buffers resolved first).
    // No MaterialData is threaded through: SceneManager::preserveInstance reads the cached
    // RtSurfaceMaterial via surfaceMaterialIndex (Ray Portals included), and InstanceManager
    // event handlers contract for a null material on the preserve path.
    preserveInstancesWithObjectPicking(
      replacementInstance->prims,
      input.drawCallID,
      [&](RtInstance& instance) {
        preserveInstance(instance, &input);
        m_instanceManager.preserveInstance(instance, input, nullptr);
      },
      [&] {
        trackObjectPickingMeta(input, input.drawCallID);
      });

    replacementInstance->recalculateBoundingBox(
        input.getTransformData().objectToWorld, &input.getGeometryData().boundingBox);
  }

  SceneManager::ObjectCacheState SceneManager::onSceneObjectAdded(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    // This is a new object.
    ObjectCacheState result = processGeometryInfo<true>(ctx, drawCallState, pBlas);
    if (result == ObjectCacheState::kInvalid) {
      return result;
    }
    
    assert(result == ObjectCacheState::KBuildBVH);

    pBlas->frameLastUpdated = m_device->getCurrentFrameId();
    m_instanceManager.notifySceneChanged();

    return result;
  }
  
  SceneManager::ObjectCacheState SceneManager::onSceneObjectUpdated(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas) {
    if (pBlas->frameLastTouched == m_device->getCurrentFrameId()) {
      pBlas->cacheMaterial(drawCallState.getMaterialData());
      // Refresh the cached bone matrices for a mesh drawn repeatedly in one frame.
      // An entry is only reused here when boneHash matches, and that hash covers just
      // [minBoneIndex, numBones), so this updates the matrices below that range.
      if (pBlas->input.getSkinningStateMutable().numBones > 0 &&
          drawCallState.getSkinningState().numBones == pBlas->input.getSkinningState().numBones) {
        pBlas->input.getSkinningStateMutable().pBoneMatrices = drawCallState.getSkinningState().pBoneMatrices;
      }
      return SceneManager::ObjectCacheState::kUpdateInstance;
    }

    // TODO: If mesh is static, no need to do any of the below, just use the existing modifiedGeometryData and set result to kInstanceUpdate.
    ObjectCacheState result = processGeometryInfo<false>(ctx, drawCallState, pBlas);
    if (result == ObjectCacheState::kInvalid) {
      return result;
    }

    // We dont expect to hit the rebuild path here - since this would indicate an index buffer or other topological change, and that *should* trigger a new scene object (since the hash would change)
    assert(result != ObjectCacheState::KBuildBVH);

    if (result == ObjectCacheState::kUpdateBVH) {
      pBlas->frameLastUpdated = m_device->getCurrentFrameId();
      m_instanceManager.notifySceneChanged();
    }
    
    pBlas->clearMaterialCache();
    pBlas->input = drawCallState; // cache the draw state for the next time.
    return result;
  }
  
  // NV-DXVK slice 7: the transform INPUT a draw writes onto its instances --
  // final objectToWorld plus the placement bytes, when there is a placement
  // list. Stored by ResidentScene::build as Record::builtXformHash and compared
  // at every serve (ResidentScene::judge). Never 0 for a real draw, since the
  // matrix is always hashed.
  static uint64_t residentXformHash(const DrawCallState& dcs) {
    const DrawCallTransforms& tf = dcs.getTransformData();
    uint64_t h = XXH64(&tf.objectToWorld, sizeof(Matrix4), 0x7f0a11ull);
    if (tf.instancesToObject != nullptr && !tf.instancesToObject->empty()) {
      h = XXH64(tf.instancesToObject->data(),
                tf.instancesToObject->size() * sizeof(Matrix4), h);
    }
    return h;
  }

  bool SceneManager::touchResidentRecord(const DrawCallState& drawCallState, uint32_t frameId) {
    registerFogState(drawCallState);
    return ResidentScene::served(residentServe(drawCallState, frameId));
  }


  // Is an unchanged object still exactly what the scene holds? Then it is marked as seen and nothing else happens.
  ResidentScene::ServeVerdict SceneManager::residentServe(const DrawCallState& dcs, uint32_t frame) {
    if (RtxOptions::shouldConvertToLight(dcs.getMaterialData().getHash())) {
      return ResidentScene::ServeVerdict::kEffectLight;
    }
    const DrawCallTransforms& tf = dcs.getTransformData();
    ResidentScene::ServeDraw draw;
    draw.boneHash = dcs.getSkinningState().boneHash;
    draw.o2w = &tf.objectToWorld;
    draw.placements = RtxOptions::splitFanoutInstances() && tf.splitsIntoInstances() ? tf.instancesToObject.get() : nullptr;
    draw.xformHash = residentXformHash(dcs);
    return m_instanceManager.getResidentScene().touch(dcs.residentKey, frame, draw);
  }

  bool SceneManager::holdResident(uint64_t key) {
    return m_instanceManager.getResidentScene().hold(key);
  }

  void SceneManager::releaseResident(uint64_t key) {
    m_instanceManager.getResidentScene().release(key);
  }

  void SceneManager::releaseAllResident() {
    const std::unordered_set<uint64_t> keys = m_instanceManager.getResidentScene().held();
    for (const uint64_t key : keys) {
      releaseResident(key);
    }
  }

  std::vector<uint64_t> SceneManager::takeLostResident() {
    std::vector<uint64_t> lost = m_instanceManager.getResidentScene().takeLost();
    for (const uint64_t key : lost) {
      releaseResident(key);
    }
    return lost;
  }

  void SceneManager::onSceneObjectDestroyed(const BlasEntry& blas) {
    // The geometry goes away with the entry, so every bindless slot it holds is
    // orphaned here. Retire, do not free: a surface uploaded in an earlier frame
    // can still carry one of these indices and the GPU can still be reading it.
    // The reclaim sweep frees the slot once the surface upload stops reporting a
    // reference to it.
    retireGeometryBufferSlots(blas.modifiedGeometryData);

    for (RtInstance* instance : blas.getLinkedInstances()) {
      instance->markForGarbageCollection();
      instance->markAsUnlinkedFromBlasEntryForGarbageCollection();
    }
  }

  void SceneManager::onInstanceAdded(RtInstance& instance) {
    BlasEntry* pBlas = instance.getBlas();
    if (pBlas != nullptr) {
      pBlas->linkInstance(&instance);
    }
  }

  void SceneManager::onInstanceUpdated(RtInstance& instance, const DrawCallState& drawCall, const MaterialData* pMaterial, const bool hasTransformChanged, const bool hasVerticesChanged, const bool isFirstUpdateThisFrame) {
    // The preserve path passes a null material and reuses RtSurfaceMaterial via
    // RtInstance::surface.surfaceMaterialIndex; the dynamic path always provides a material.
    if (instance.surface.isPreservePath) {
      assert(pMaterial == nullptr);
      return;
    }
    assert(pMaterial != nullptr);
    const MaterialData& material = *pMaterial;

    // Every moved object would otherwise queue for the shared lock just to find that no capture is running.
    if ((hasTransformChanged || hasVerticesChanged) && !m_device->getCommon()->capturer()->isIdle()) {
      // NV-DXVK [Phase2b]: setInstanceUpdateFlag writes an unlocked global map
      // (GameCapturer::instanceFlags) — inert unless capturing, but a capture
      // during the sharded phase would race it. Cold (xfChg~1%), so the escape
      // lock covers it.
      std::unique_lock<std::mutex> capLock;
      if (inShardedInstancePhase()) {
        capLock = std::unique_lock<std::mutex>(m_instanceManager.shardEscapeMutex());
      }
      auto capturer = m_device->getCommon()->capturer();
      if (hasTransformChanged) {
        capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::XformUpdate);
      }

      if (hasVerticesChanged) {
        capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::PositionsUpdate);
        capturer->setInstanceUpdateFlag(instance, GameCapturer::InstFlag::NormalsUpdate);
      }
    }

    // Create and bind the RT material.
    // NV-DXVK [perf]: take the cache index while we are here. bindMaterial below
    // used to re-derive it with a second map lookup, per instance per frame.
    uint32_t surfaceMaterialIndex = UINT32_MAX;
    const RtSurfaceMaterial& surfaceMaterial = createSurfaceMaterial(material, drawCall, &surfaceMaterialIndex);


    // NV-DXVK TF2 "white character parts" diagnostic, v2.
    // v1 gated on isFirstUpdateThisFrame+albedoEmpty hypothesis: zero hits
    // across a 28-min gameplay session, so that hypothesis is wrong — first
    // updates DO arrive with a non-empty colorTextures[0]. White must come
    // from somewhere downstream of the LegacyMaterialData -> SurfaceMaterial
    // path, not from the bindMaterial gate.
    //
    // v2: log EVERY distinct material-binding event for skinned instances so
    // we can see what actually gets bound and follow it forward. Dedupe by
    // (instance, isFirst, albedoHash) tuple so a stable scene produces a
    // bounded log instead of one line per frame.
    //
    // Each line shows the LegacyMaterialData albedo that fed createSurfaceMaterial,
    // PLUS the resulting RtSurfaceMaterial type and whether it has a valid
    // albedo/opacity texture. If a draw arrives with a non-empty
    // legacy-albedo but the surface material ends up with a null albedo,
    // that's the smoking gun and points the bug at determineMaterialData /
    // as<OpaqueMaterialData>() / createSurfaceMaterial.
    //
    // Gating: any OPAQUE surface that ended up with no albedo texture index at
    // all. Skinned or not -- see the narrowing note below.
    //
    // WIDENED 2026-08-22. The original gate was skinned-only and says so; that
    // skips world, UI and sky entirely, which is fine for the bone-related bug
    // it was written for and useless for the general case. An opaque surface
    // whose albedo index is kSurfaceMaterialInvalidTextureIndex is LITERALLY the
    // untextured-white symptom -- there is no texture for the shader to sample
    // -- so it belongs in this probe whether or not the mesh has bones, and a
    // prop that renders white without being skinned was invisible here before.
    //
    // Restricted to Opaque deliberately: surfaceAlbedoEmpty defaults to true for
    // every other surface type below, so gating on it unrestricted would fire on
    // every translucent draw in the frame and drown the thing being looked for.
    // The existing sLoggedKeys dedup and kMaxLines cap still bound the volume.
    //
    // NARROWED to whiteCandidate alone. The skinned half of the gate logged
    // draws that are FINE -- a session after the world white-surface fix landed
    // spent all 557 of its lines on skinned draws reading surfEmpty=0, controls
    // rather than findings. kMaxLines is 1500 for the whole process, so on a
    // long session the controls exhaust the budget and a genuine white surface
    // appearing later is never logged at all. That turns the probe from an alarm
    // into one that quietly expires.
    //
    // Nothing is lost by dropping the skinned term. whiteCandidate is a property
    // of the resulting surface, not of the mesh, so a white SKINNED draw still
    // matches it -- which is the case the original skinned-only gate existed to
    // catch. What goes away is only the healthy skinned traffic.
    bool whiteCandidate = false;
    if (surfaceMaterial.getType() == RtSurfaceMaterialType::Opaque) {
      whiteCandidate = (surfaceMaterial.getOpaqueSurfaceMaterial().getAlbedoOpacityTextureIndex()
                        == kSurfaceMaterialInvalidTextureIndex);
    }

    if(isFirstUpdateThisFrame) {
      const uint32_t oldMatIdx = instance.surface.surfaceMaterialIndex;
      m_instanceManager.bindMaterial(instance, surfaceMaterial, surfaceMaterialIndex);
      // Texture ref counts and scene-wide feature counts follow the bound material.
      const uint32_t newMatIdx = instance.surface.surfaceMaterialIndex;
      if (newMatIdx != oldMatIdx) {
        // NV-DXVK [Phase2b]: the counts are shared, unlocked CS-domain state --
        // the same Sec-6 escape createSurfaceMaterial's miss path takes. Only a
        // binding CHANGE gets here, so the steady state never takes the lock.
        std::unique_lock<std::mutex> refLock;
        if (inShardedInstancePhase()) {
          refLock = std::unique_lock<std::mutex>(m_instanceManager.shardEscapeMutex());
        }
        retainSurfaceMaterial(newMatIdx);
        releaseSurfaceMaterial(oldMatIdx);
      }
    }

    // Update portal
    if (surfaceMaterial.getType() == RtSurfaceMaterialType::RayPortal) {
      // NV-DXVK [Phase2b]: RayPortalManager state is global and pair-order
      // sensitive; findSimilarInstance's portal virtual-matching also READS it
      // lock-free during the parallel phase, which is only sound because no one
      // writes it then. Defer to the CS record step (ordered, pre-injectRTX),
      // which re-derives the surface material via the per-thread memo.
      if (inShardedInstancePhase()) {
        t_shardPhase.currentOps->rayPortal = true;
      } else {
        m_rayPortalManager.processRayPortalData(instance, surfaceMaterial);
      }
    }
  }

  void SceneManager::retainSurfaceMaterial(uint32_t matIdx) {
    // Retain is always called with newMatIdx from createSurfaceMaterial, which must return
    // a valid in-bounds index. An out-of-bounds index here indicates a logic error upstream.
    if (matIdx >= m_surfaceMaterialCache.getTotalCount()) {
      Logger::err(str::format("[RTX] retainSurfaceMaterial: matIdx ", matIdx,
        " out of bounds (cache size ", m_surfaceMaterialCache.getTotalCount(),
        "; createSurfaceMaterial returned invalid index"));
      assert(false && "retainSurfaceMaterial: matIdx out of bounds");
      return;
    }
    auto& textureManager = m_device->getCommon()->getTextureManager();
    const RtSurfaceMaterial& mat = m_surfaceMaterialCache.getObjectTable()[matIdx];
    mat.forEachTextureIndex([&](uint32_t texIdx) {
      textureManager.retainTexture(texIdx);
    });
    if (mat.getType() == RtSurfaceMaterialType::Opaque) {
      const RtOpaqueSurfaceMaterial& opaque = mat.getOpaqueSurfaceMaterial();
      if (opaque.hasValidDisplacement()) {
        ++m_activePOMCount;
      }
      const uint32_t subsurfaceIdx = opaque.getSubsurfaceMaterialIndex();
      if (subsurfaceIdx != SURFACE_INDEX_INVALID &&
          subsurfaceIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        const RtSurfaceMaterial& extMat = m_surfaceMaterialExtensionCache.getObjectTable()[subsurfaceIdx];
        extMat.forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.retainTexture(texIdx);
        });
        if (extMat.getType() == RtSurfaceMaterialType::Subsurface) {
          const float radiusScale = extMat.getSubsurfaceMaterial().getSubsurfaceRadiusScale();
          if (radiusScale > 0.0f)      ++m_sssCount;
          else if (radiusScale < 0.0f) ++m_thinOpaqueCount;
        }
      }
    }
  }

  void SceneManager::releaseSurfaceMaterial(uint32_t matIdx) {
    // Out-of-bounds covers instances that were never bound (surfaceMaterialIndex ==
    // kSurfaceInvalidSurfaceMaterialIndex). Renderer-created instances skip
    // onInstanceDestroyedCallback entirely so they never reach here.
    if (matIdx >= m_surfaceMaterialCache.getTotalCount()) {
      return;
    }
    auto& textureManager = m_device->getCommon()->getTextureManager();
    const RtSurfaceMaterial& mat = m_surfaceMaterialCache.getObjectTable()[matIdx];
    mat.forEachTextureIndex([&](uint32_t texIdx) {
      textureManager.releaseTexture(texIdx);
    });
    if (mat.getType() == RtSurfaceMaterialType::Opaque) {
      const RtOpaqueSurfaceMaterial& opaque = mat.getOpaqueSurfaceMaterial();
      if (opaque.hasValidDisplacement()) {
        if (m_activePOMCount == 0) {
          Logger::err("[RTX] releaseSurfaceMaterial: POM count underflow (mismatched retain/release)");
          assert(false && "releaseSurfaceMaterial: POM count underflow");
        } else {
          --m_activePOMCount;
        }
      }
      const uint32_t subsurfaceIdx = opaque.getSubsurfaceMaterialIndex();
      if (subsurfaceIdx != SURFACE_INDEX_INVALID &&
          subsurfaceIdx < m_surfaceMaterialExtensionCache.getTotalCount()) {
        const RtSurfaceMaterial& extMat = m_surfaceMaterialExtensionCache.getObjectTable()[subsurfaceIdx];
        extMat.forEachTextureIndex([&](uint32_t texIdx) {
          textureManager.releaseTexture(texIdx);
        });
        if (extMat.getType() == RtSurfaceMaterialType::Subsurface) {
          const float radiusScale = extMat.getSubsurfaceMaterial().getSubsurfaceRadiusScale();
          if (radiusScale > 0.0f) {
            if (m_sssCount == 0) {
              Logger::err("[RTX] releaseSurfaceMaterial: SSS count underflow (mismatched retain/release)");
              assert(false && "releaseSurfaceMaterial: SSS count underflow");
            } else {
              --m_sssCount;
            }
          } else if (radiusScale < 0.0f) {
            if (m_thinOpaqueCount == 0) {
              Logger::err("[RTX] releaseSurfaceMaterial: thin-opaque count underflow (mismatched retain/release)");
              assert(false && "releaseSurfaceMaterial: thin-opaque count underflow");
            } else {
              --m_thinOpaqueCount;
            }
          }
        }
      }
    }
  }

  void SceneManager::onInstanceDestroyed(RtInstance& instance) {
    releaseSurfaceMaterial(instance.surface.surfaceMaterialIndex);

    // Evict from the AccelManager bucket cache to prevent stale pointer ABA issues.
    m_accelManager.removeInstanceFromBucketCache(&instance);

    BlasEntry* pBlas = instance.getBlas();
    // NV-DXVK: a BlasEntry destroyed by SceneManager::garbageCollection() has
    // already unlinked every instance on it (onSceneObjectDestroyed), and the
    // entry itself is gone, so an unlinked instance must not touch it again.
    if (pBlas != nullptr && !instance.isUnlinkedForGC()) {
      pBlas->unlinkInstance(&instance);
    }
  }

  // Helper to populate the texture cache with this resource (and patch sampler if required for texture)
  void SceneManager::trackTexture(const TextureRef& inputTexture,
                                  uint32_t& textureIndex,
                                  bool hasTexcoords,
                                  bool withFeedback,
                                  uint16_t* inout_samplerFeedbackStamp) {
    // If no texcoords, no need to bind the texture
    if (!hasTexcoords) {
      // NV-DXVK: count dropped texture bindings so we can tell whether the
      // "no UVs" path is the root cause of missing textures. Log a summary
      // every 500 drops so the file doesn't explode.
      static std::atomic<uint32_t> sNoUvDropCount{0};
      const uint32_t count = ++sNoUvDropCount;
      if (count == 1 || (count % 500) == 0) {
        Logger::info(str::format(
          "[RTX-Compatibility-Info] Dropping texture bind — mesh has no UVs. "
          "Total dropped so far: ", count));
      }
      return;
    }

    if (inout_samplerFeedbackStamp != nullptr &&
        *inout_samplerFeedbackStamp == SAMPLER_FEEDBACK_INVALID &&
        inputTexture.getManagedTexture() != nullptr) {
      *inout_samplerFeedbackStamp = inputTexture.getManagedTexture()->m_samplerFeedbackStamp;
    }

    const uint16_t stamp = inout_samplerFeedbackStamp != nullptr
      ? *inout_samplerFeedbackStamp
      : SAMPLER_FEEDBACK_INVALID;
    auto& textureManager = m_device->getCommon()->getTextureManager();
    textureManager.addTexture(inputTexture, stamp, withFeedback, textureIndex);
  }

  RtInstance* SceneManager::processDrawCallState(const Rc<DxvkContext>& ctx, const DrawCallState& drawCallState, MaterialData& renderMaterialData,ReplacementInstance* replacementInstance, RtInstance* existingInstance, const RtxParticleSystemDesc* pParticleSystemDesc) {
    ScopedCpuProfileZone();





    if (renderMaterialData.getIgnored()) {
      return nullptr;
    }

    // Clear the preserve-path flag at the start of a dynamic update.
    if (existingInstance != nullptr) {
      existingInstance->surface.isPreservePath = false;
    }

    // NV-DXVK [Phase2b]: CS-side consume. For a sharded draw the pre-pass
    // already resolved the BlasEntry, stamped frameLastTouched/noteDraw, and ran
    // the CPU bookkeeping halves of onSceneObject{Added,Updated} (material
    // cache ops + input copy) on the flush side; the shard decided the cache
    // state. What remains HERE is the GPU-record half: processGeometryInfo
    // recomputes the identical decision (computeGeometryCacheState — same
    // inputs, unchanged since the flush by the drain contract) and records the
    // bake's copies/dispatches + updateBufferCache at this draw's CS position,
    // exactly like the legacy path.
    ShardedDrawInfo* const p2b =
      (t_shardedConsume != nullptr && t_shardedConsume->route == ShardedDrawInfo::Route::kSharded)
        ? t_shardedConsume : nullptr;

    ObjectCacheState result = ObjectCacheState::kInvalid;
    BlasEntry* pBlas = nullptr;
    // A sharded draw's entry was resolved by the flush-side pre-pass, so it exists here.
    DrawCallCache::CacheState cacheState = DrawCallCache::CacheState::kExisted;
    if (p2b != nullptr) {
      pBlas = p2b->pBlas;
      if (!p2b->blasFirstDrawOfFrame || p2b->geometryKept) {
        // Same-frame duplicate of this entry: the legacy path's touched-fast
        // branch (cacheMaterial + kUpdateInstance); cacheMaterial ran at flush.
        result = ObjectCacheState::kUpdateInstance;
      } else if (static_cast<ObjectCacheState>(p2b->geomResult) == ObjectCacheState::KBuildBVH) {
        // onSceneObjectAdded minus the flush-side halves.
        result = processGeometryInfo<true>(ctx, drawCallState, pBlas);
        pBlas->frameLastUpdated = m_device->getCurrentFrameId();
      } else {
        // onSceneObjectUpdated minus the flush-side halves (clearMaterialCache +
        // input copy ran at flush; the buffer-field fixup happens below).
        result = processGeometryInfo<false>(ctx, drawCallState, pBlas);
        if (result == ObjectCacheState::kUpdateBVH) {
          pBlas->frameLastUpdated = m_device->getCurrentFrameId();
        }
      }
      // NV-DXVK [Phase2b]: the flush-side copy (pBlas->input = drawCallState) ran
      // earlier; give it the buffers this draw holds now.
      if (p2b->blasFirstDrawOfFrame && !p2b->geometryKept) {
        RasterGeometry& cachedGeo = pBlas->input.geometryData;
        const RasterGeometry& liveGeo = drawCallState.geometryData;
        cachedGeo.positionBuffer     = liveGeo.positionBuffer;
        cachedGeo.normalBuffer       = liveGeo.normalBuffer;
        cachedGeo.texcoordBuffer     = liveGeo.texcoordBuffer;
        cachedGeo.texcoord1Buffer    = liveGeo.texcoord1Buffer;
        cachedGeo.color0Buffer       = liveGeo.color0Buffer;
        cachedGeo.indexBuffer        = liveGeo.indexBuffer;
      }
    } else if ((cacheState = m_drawCallCache.get(drawCallState, &pBlas)) == DrawCallCache::CacheState::kExisted) {
      result = onSceneObjectUpdated(ctx, drawCallState, pBlas);
    } else {
      result = onSceneObjectAdded(ctx, drawCallState, pBlas);
    }

    assert(pBlas != nullptr);

    if (result == ObjectCacheState::kInvalid) {
      ONCE(Logger::err("[RTX] processDrawCallState: dropped a draw call with geometry that cannot be ray traced."));

      // Garbage collection never removes an entry that was never touched, so a new entry is erased here.
      if (cacheState == DrawCallCache::CacheState::kNew) {
        auto& entries = m_drawCallCache.getEntries();
        auto range = entries.equal_range(drawCallState.getGeometryData().getHashForRule<rules::TopologicalHash>());
        for (auto iter = range.first; iter != range.second; ++iter) {
          if (&iter->second == pBlas) {
            unregisterGeometryBuffers(iter->second.modifiedGeometryData);
            m_drawCallCache.erase(iter);
            break;
          }
        }
      }
      // NV-DXVK [Phase2b]: a sharded draw's instances were made at the flush, before
      // the geometry was recorded. They have nothing to trace, so let the GC take them.
      if (p2b != nullptr) {
        for (RtInstance* shardInstance : p2b->instances) {
          if (shardInstance != nullptr) {
            shardInstance->markForGarbageCollection();
          }
        }
      }
      return nullptr;
    }

    if (p2b == nullptr) {
    // Update the input state, so we always have a reference to the original draw call state
    pBlas->frameLastTouched = m_device->getCurrentFrameId();
    // NV-DXVK [ReapJoin]: same site, but a COUNT rather than a flag — see the
    // BlasEntry::noteDraw comment for why the flag cannot judge one instance of
    // a multi-copy mesh. This is the only place a draw is bound to an entry, so
    // it is the only place the count can be correct.
    pBlas->noteDraw(m_device->getCurrentFrameId());
    }  // NV-DXVK [Phase2b]: sharded draws were stamped in the ordered pre-pass.


    // Generate smooth normals for geometry that is flagged via the SmoothNormals texture category.
    // This is useful for older games where geometry may lack smooth normals, especially
    // when using the VertexShader Capture mechanism. The smooth normals are computed on the GPU
    // from the triangle mesh (area-weighted) and written into the normal buffer.
    // Only dispatch on BVH build/update - for static geometry, positions don't change so
    // the normals computed on the first pass remain valid for subsequent frames.
    if (drawCallState.shouldGenerateSmoothNormals() &&
        (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH)) {
      m_device->getCommon()->metaGeometryUtils().flushInterleave(ctx);   // it reads them
      m_device->getCommon()->metaGeometryUtils().dispatchSmoothNormals(ctx, drawCallState.getGeometryData(), pBlas->modifiedGeometryData);
      pBlas->modifiedGeometryData.smoothNormalsApplied = true;
      // dispatchSmoothNormals() changes the vertex buffers, which need to be re-synced.
      syncLinkedInstances(pBlas);
      pBlas->frameLastUpdated = pBlas->frameLastTouched;
      m_instanceManager.notifySceneChanged();
    }

    // A non-zero bone count does not imply the weight buffer is defined.
    // processSkinning derives the count from D3DRS_VERTEXBLEND and the vertex
    // declaration, while the buffer is populated only when the stream had a
    // valid mapped slice. A fixed-function indexed-blend draw may legally
    // leave the weight stream unbound while still reporting a bone count.
    if (drawCallState.getSkinningState().numBones > 0 &&
        drawCallState.getGeometryData().numBonesPerVertex > 0 &&
        drawCallState.getGeometryData().blendWeightBuffer.defined() &&
        (result == ObjectCacheState::KBuildBVH || result == ObjectCacheState::kUpdateBVH)) {
      // NV-DXVK TF2: dispatchSkinning is the LEGACY (D3D9/fixed-function)
      // skinning path. It asserts on the normal format being one of
      // R32G32B32_SFLOAT / R32G32B32A32_SFLOAT / R32_UINT and assumes
      // float blend weights. TF2's character meshes use packed formats
      // (normals as R10G10B10A2_UNORM = fmt 98, weights as R16G16_SINT
      // = fmt 82) that the legacy shader can't handle — it was only
      // reached previously when the bone-weight-format gate kept TF2
      // draws OUT of the skinning path entirely.
      //
      // After fixing that gate so TF2 skinned draws get numBones set
      // (required so the accel manager picks the DYNAMIC BLAS path,
      // which handles bone-driven per-frame refit correctly), this
      // line started triggering the assert for TF2 draws.
      //
      // For TF2 the INTERLEAVER (processGeometryInfo / dispatchInterleave)
      // already performs the bone-weighted skinning with the correct
      // decode for packed positions + weights, writing skinned world-
      // space verts into modifiedGeometryData. So dispatchSkinning here
      // would be a redundant second pass AND would corrupt verts by
      // re-transforming them.
      //
      // Gate on the normal format: if the game's normal buffer matches
      // one of the legacy-supported formats, dispatch (legacy skinning
      // path). Otherwise skip — the interleaver handled it.
      //
      // NV-DXVK TF2: VK_FORMAT_R32_UINT (98) was previously in this list
      // under the comment "R10G10B10A2_UNORM = fmt 98". That comment was
      // wrong — fmt 98 is R32_UINT (vulkan_core.h:1710); R10G10B10A2_UNORM
      // is fmt 64. Source-side normals are never octahedral (octahedral is
      // only the smooth-normals dispatch's OUTPUT format on the modified
      // buffer), so allowing R32_UINT here only ever matches TF2's
      // axis-dominant packed normals — which the legacy float-only
      // skinning shader corrupts. The interleaver already skins TF2 verts
      // via applyWeightedBones with the correct packed-format decode.
      const VkFormat normFmt = drawCallState.getGeometryData().normalBuffer.vertexFormat();
      const bool normalFormatSupported =
        normFmt == VK_FORMAT_R32G32B32_SFLOAT
        || normFmt == VK_FORMAT_R32G32B32A32_SFLOAT;
      if (normalFormatSupported) {
        // Skinned replacement uses its device memory copy and the cached draw state keeps its host verts
        const std::shared_ptr<const RasterGeometry> vramGeometry = promoteReplacement(ctx, drawCallState);
        m_device->getCommon()->metaGeometryUtils().flushInterleave(ctx);   // both write the same buffer
        if (vramGeometry != nullptr) {
          DrawCallState skinningState = drawCallState;
          skinningState.overrideGeometryData(vramGeometry);
          m_device->getCommon()->metaGeometryUtils().dispatchSkinning(skinningState, pBlas->modifiedGeometryData);
        } else {
          m_device->getCommon()->metaGeometryUtils().dispatchSkinning(drawCallState, pBlas->modifiedGeometryData);
        }
        pBlas->frameLastUpdated = pBlas->frameLastTouched;
        m_instanceManager.notifySceneChanged();
      }
    }



    // NV-DXVK [fanout split]: a game-submitted bone-fanout draw carries N
    // independent props whose membership churns every frame, so it resolves to N
    // RtInstances rather than one. Conditions, all required:
    //   - the option is on (off = the pre-split single-instance behaviour, so the
    //     ~5x CPU instance count can be A/B'd against it without a rebuild)
    //   - the draw is a game fanout batch, not a USD PointInstancer or the
    //     external-GPU-instancing path (see DrawCallTransforms::isFanoutBatch)
    //   - no existingInstance: a replacement sub-prim must resolve to exactly the
    //     RtInstance the ReplacementInstance already stored
    //   - more than one placement, or static props (DrawCallTransforms::splitsIntoInstances)
    const DrawCallTransforms& pdcsTransforms = drawCallState.getTransformData();
    const bool splitFanout =
      RtxOptions::splitFanoutInstances()
      && existingInstance == nullptr
      && pdcsTransforms.splitsIntoInstances();

    // Reused across draws so the split costs no per-draw allocation. thread_local
    // rather than a member because processDrawCallState is reached from the
    // draw-submission path and the instance manager's own probes already assume
    // per-thread state.
    static thread_local livestate::LiveTlsCache<std::vector<RtInstance*>> sFanoutInstances;

    RtInstance* instance = nullptr;
    if (p2b != nullptr) {
      // NV-DXVK [Phase2b]: the find/update work ran in the flush-side shard (or
      // its ordered-tail continuation). Consume the produced instances, then
      // replay the CS-domain residue the workers recorded: the surface buffer
      // rebind (only valid after processGeometryInfo's updateBufferCache above),
      // the billboard stage (positional buffer reads + m_billboards appends),
      // the deferred OMM callbacks (with the REAL billboard outcome), and
      // ray-portal registration.
      sFanoutInstances.assign(p2b->instances.begin(), p2b->instances.end());
      instance = sFanoutInstances.empty() ? nullptr : sFanoutInstances[0];
      for (ShardedDrawInfo::PendingInstanceOps& ops : p2b->pendingOps) {
        if (ops.instance == nullptr) {
          continue;
        }
        if (ops.bindBuffers) {
          m_instanceManager.bindInstanceBuffersFromBlas(*pBlas, *ops.instance);
        }
        bool billboardsGotGenerated = false;
        if (ops.billboard) {
          billboardsGotGenerated = m_instanceManager.runBillboardStage(
            *ops.instance, m_cameraManager.getMainCamera().getDirection(false));
        }
        if (ops.omm || (billboardsGotGenerated && RtxOptions::getEnableOpacityMicromap())) {
          m_instanceManager.fireDeferredOmmCallbacks(
            *ops.instance, drawCallState, renderMaterialData,
            ops.evHasTransformChanged, ops.evHasPreviousPositions, ops.evIsFirstUpdateThisFrame);
        }
        if (ops.rayPortal) {
          uint32_t portalMatIndex = UINT32_MAX;
          const RtSurfaceMaterial& portalMat =
            createSurfaceMaterial(renderMaterialData, drawCallState, &portalMatIndex);
          m_rayPortalManager.processRayPortalData(*ops.instance, portalMat);
        }
      }
    } else if (splitFanout) {
      m_instanceManager.processSceneObjectFanout(m_cameraManager, m_rayPortalManager, *pBlas, drawCallState, renderMaterialData, sFanoutInstances);
      // The first prop stands in for the draw where a single instance is all the
      // interface allows (the ReplacementInstance identity check, which a fanout
      // draw never reaches). Everything that can legitimately act on all of them
      // iterates the full list below instead.
      instance = sFanoutInstances.empty() ? nullptr : sFanoutInstances[0];
    } else {
      sFanoutInstances.clear();
      instance = m_instanceManager.processSceneObject(m_cameraManager, m_rayPortalManager, *pBlas, drawCallState, renderMaterialData, existingInstance);
      if (instance != nullptr) {
        sFanoutInstances.push_back(instance);
      }
    }


    // NV-DXVK [ResidentScene] slice 6, CS half: PUBLISH WHAT THIS DRAW RESOLVED
    // TO, so a later frame's gate hit has something to keep alive.
    //
    // HERE AND NOWHERE ELSE. sFanoutInstances is the complete produced list on
    // all three routes above -- the sharded consume, the fanout split and the
    // single-instance case all leave it final at this point -- and this is the
    // first line after which that is true. Anything earlier would record a
    // partial list, and a record with a hole in it stamps some of an object's
    // instances and lets the rest retire, which is the failure with no FAIL to
    // catch it.
    //
    // SCORE BEFORE BUILD. score() compares the record as it stands against what
    // the full path just produced, so it has to run while the record still
    // describes the PREVIOUS resolution. build() overwrites it.
    if (RtxOptions::ResidentScene::enable() && drawCallState.residentKey != 0ull) {
      ResidentScene& residentScene = m_instanceManager.getResidentScene();



      // An empty list is not a record. A draw that produced no instance has
      // nothing to keep alive, and filing it would make the gate serve an empty
      // touch forever -- which reads as a hit and does nothing, the worst of
      // both. build() rejects it below; this test only saves the call.
      if (!sFanoutInstances.empty()) {

        residentScene.build(drawCallState.residentKey,
                            drawCallState.residentGenHash,
                            drawCallState.residentSrcVertexBuffer,
                            drawCallState.residentSrcIndexBuffer,
                            m_device->getCurrentFrameId(),
                            sFanoutInstances,
                            residentXformHash(drawCallState));

      }
    }

    // Check if a light should be created for this Material
    // NV-DXVK [fanout split]: once per DRAW, not once per instance. createEffectLight
    // derives the light position from the draw call's own geometry centroid and
    // objectToView and does not read the instance transform at all, so calling it
    // per split prop would stack N coincident lights rather than distribute them.
    if (instance && RtxOptions::shouldConvertToLight(drawCallState.getMaterialData().getHash())) {
      createEffectLight(ctx, drawCallState, instance);
    }

    const bool objectPickingActive = m_device->getCommon()->getResources().getRaytracingOutput()
      .m_downscaled.primaryObjectPicking.isValid();

    if (objectPickingActive && instance && g_allowMappingLegacyHashToObjectPickingValue) {
      auto meta = DrawCallMetaInfo {};
      {
        XXH64_hash_t h;
        h = drawCallState.getMaterialData().getColorTexture().getImageHash();
        if (h != kEmptyHash) {
          meta.legacyTextureHash = h;
        }
        h = drawCallState.getMaterialData().getColorTexture2().getImageHash();
        if (h != kEmptyHash) {
          meta.legacyTextureHash2 = h;
        }
      }

      {
        std::lock_guard lock { m_drawCallMeta.mutex };
        // NV-DXVK [fanout split]: every instance, not just the representative.
        // objectPickingValue is per-RtInstance, so registering only the first
        // would leave the other ~53 props of a split batch unpickable — the exact
        // silent breakage that made the per-prop-instance API worth having.
        // Non-split draws contribute a single entry here, as before.
        for (RtInstance* pickInstance : sFanoutInstances) {
          auto [iter, isNew] = m_drawCallMeta.infos[m_drawCallMeta.ticker].emplace(pickInstance->surface.objectPickingValue, meta);
          ONCE_IF_FALSE(isNew, Logger::warn(
            "Found multiple draw calls with the same \'objectPickingValue\'. "
            "Ignoring further MetaInfo-s, some objects might be not be available through object picking"));
        }
      }
    }

    // Priority ordering for particle system descriptors is: Mesh, Material, Texture.  This matches the implementation in toolkit.
    // By this point, pParticleSystemDesc will contain the information from a mesh replacement (if one exists), so we just handle
    // materials replacements, and texture taggin categories below.
    RtxParticleSystemDesc globalParticleDesc; // Storage for global desc if needed
    if (!pParticleSystemDesc) {
      pParticleSystemDesc = renderMaterialData.getParticleSystemDesc();
    }
    if (!pParticleSystemDesc && drawCallState.getCategoryFlags().test(InstanceCategories::ParticleEmitter)) {
      globalParticleDesc = RtxParticleSystemManager::createGlobalParticleSystemDesc();
      pParticleSystemDesc = &globalParticleDesc;
    }
    if (instance && pParticleSystemDesc) {
      RtxParticleSystemManager& particleSystem = device()->getCommon()->metaParticleSystem();
      // NV-DXVK [fanout split]: spawn once per DRAW. The particle count comes from
      // the draw call (getNumberOfParticlesToSpawn(drawCallState)) and the batch
      // emits as one emitter, so calling this per split prop would multiply the
      // emission rate by the batch size.
      particleSystem.spawnParticles(ctx.ptr(), *pParticleSystemDesc, *instance, drawCallState, renderMaterialData);

      if (pParticleSystemDesc->hideEmitter) {
        // ...but hiding IS per instance: leaving the other props visible would
        // show the emitter geometry the desc asked to hide.
        for (RtInstance* emitterInstance : sFanoutInstances) {
          emitterInstance->setHidden(true);
        }
      }

      // A game draw has no ReplacementInstance (see submitDrawState).
      if (replacementInstance != nullptr) {
        replacementInstance->dirtyFlags.set(ReplacementInstance::DirtyFlag::ParticleSystem);
      }
    }


    return instance;
  }

  // A stage failed, so nothing says which objects are whole. All that the scene did not keep as they were go in one by
  // one instead, when they are committed. A failure there ends the game with a message, as it does for any other object.
  static void redoFailedBatch(InstanceManager& instances, std::vector<SceneManager::ShardedDrawBatchItem>& batch) {
    t_shardPhase = ShardedInstancePhase {};   // the job that failed may have run on this thread
    for (SceneManager::ShardedDrawBatchItem& item : batch) {
      ShardedDrawInfo& info = *item.info;
      if (info.route == ShardedDrawInfo::Route::kResidentServed) {
        continue;
      }
      for (const DeferredSpatialOp& op : info.spatialOps) {   // these instances have moved already
        instances.applyDeferredSpatialOp(op);
      }
      const bool cameraDone = info.cameraDone;
      info = ShardedDrawInfo {};
      info.route = ShardedDrawInfo::Route::kLegacyCS;
      info.cameraDone = cameraDone;
    }
    Logger::err(str::format("[Jobs] a scene stage failed: ", batch.size(), " objects of this frame go in one by one"));
  }

  // The object stages of the frame graph. Objects that share geometry share a shard and stay in order, so a
  // shard owns its geometry and the instances on it. What it may not touch, it leaves for the tail.
  void SceneManager::processDeferredDrawBatch(std::vector<ShardedDrawBatchItem>& batch) {
    ScopedCpuProfileZone();
    const uint32_t fid = m_device->getCurrentFrameId();
    FrameStamp::heldFrame = fid;   // everything held is seen in this frame
    if (batch.empty()) {
      return;
    }

    struct Look {
      std::shared_ptr<const ReplacementBucket> replacements;
      XXH64_hash_t hashes[3] = { kEmptyHash, kEmptyHash, kEmptyHash };
      XXH64_hash_t newMaterial = kEmptyHash;   // the key of a material that m_plainMaterials did not have
      bool ready = false;
    };
    std::vector<Look> looks(batch.size());

    // Materials that are the game's own, kept from frame to frame. Nothing changes one once it is made.
    if (std::exchange(m_plainMaterialOptions, RtxOptionImpl::getChangeCount()) != RtxOptionImpl::getChangeCount()) {
      m_plainMaterials.clear();
    } else if (fid % 256u == 0u) {
      for (auto it = m_plainMaterials.begin(); it != m_plainMaterials.end(); ) {
        it = fid - it->second.lastFrame.load(std::memory_order_relaxed) > 256u ? m_plainMaterials.erase(it) : std::next(it);
      }
    }
    std::vector<std::vector<uint32_t>> shards;
    std::unordered_map<BlasEntry*, uint32_t> shardOf;

    // The debugging tools need the draws in order, and a buffer table that is about to overflow drops some of them.
    const bool shardable = !RtxOptions::enableInstanceDebuggingTools()
      && (m_bufferCacheLastFrameCount + (m_bufferCacheLastFrameCount >> 3)) < kBufferCacheLimit;

    bool finished = false;   // set by the last stage, which does not run when one before it failed
    std::optional<jobs::Graph> graph(std::in_place, jobs::Priority::RenderPath);   // last, so that it is finished before anything above goes away

    // Everything that depends on the object alone.
    graph->parallelFor("scene.look", static_cast<uint32_t>(batch.size()), 8u, [&](uint32_t i) {
      DrawCallState& dcs = *batch[i].dcs;
      Look& look = looks[i];
      if (!(look.ready = dcs.finalizePendingFutures(nullptr))) {
        return;
      }
      look.hashes[0] = dcs.getHash(RtxOptions::geometryAssetHashRule());
      look.replacements = m_pReplacer->getReplacementsForMesh(look.hashes[0]);
      if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash0) == rules::LegacyAssetHash0 && !look.replacements) {
        look.hashes[1] = dcs.getHashLegacy(rules::LegacyAssetHash0);
        look.replacements = m_pReplacer->getReplacementsForMesh(look.hashes[1]);
      }
      if ((RtxOptions::geometryHashGenerationRule() & rules::LegacyAssetHash1) == rules::LegacyAssetHash1 && !look.replacements) {
        look.hashes[2] = dcs.getHashLegacy(rules::LegacyAssetHash1);
        look.replacements = m_pReplacer->getReplacementsForMesh(look.hashes[2]);
      }
      std::shared_ptr<MaterialData>& material = batch[i].info->renderMaterial;
      size_t portal;
      const bool plain = dcs.findMaterialReplacement([this](XXH64_hash_t hash) { return m_pReplacer->getReplacementMaterial(hash); }) == nullptr
        && !RtxOptions::getRayPortalTextureIndex(dcs.getMaterialData().getHash(), portal);
      const XXH64_hash_t key = plain ? dcs.getMaterialData().getOpaqueConversionKey() : kEmptyHash;
      // Only read here: what is missing goes in when the next stage runs, alone.
      const auto known = plain ? m_plainMaterials.find(key) : m_plainMaterials.end();
      if (known != m_plainMaterials.end()) {
        material = known->second.material;
        if (known->second.lastFrame.load(std::memory_order_relaxed) != fid) {
          known->second.lastFrame.store(fid, std::memory_order_relaxed);
        }
      } else {
        material = std::make_shared<MaterialData>(determineMaterialData(nullptr, dcs));
        look.newMaterial = key;
      }
    });

    // The shared tables, in order: camera, fog, resident records and the geometry cache.
    graph->next().run("scene.admit", [&] {
      for (uint32_t i = 0; i < batch.size(); ++i) {
        DrawCallState& dcs = *batch[i].dcs;
        ShardedDrawInfo& info = *batch[i].info;
        const Look& look = looks[i];
        info.route = ShardedDrawInfo::Route::kLegacyCS;
        if (!look.ready) {
          continue;
        }
        if (look.newMaterial != kEmptyHash) {
          PlainMaterial& kept = m_plainMaterials[look.newMaterial];
          kept.material = info.renderMaterial;
          kept.lastFrame.store(fid, std::memory_order_relaxed);
        }
        dcs.cameraType = m_cameraManager.processCameraData(dcs);
        info.cameraDone = true;

        const RasterGeometry& geo = dcs.getGeometryData();
        const bool sky = dcs.cameraType == CameraType::Sky || dcs.getTransformData().isSubViewSkybox
          || dcs.testCategoryFlags(InstanceCategories::Sky) || dcs.skyAutoDetected;
        if (!shardable || sky || dcs.testCategoryFlags(InstanceCategories::Terrain) || dcs.cameraType == CameraType::Unknown
            || !geo.positionBuffer.defined() || geo.vertexCount == 0) {
          continue;
        }

        registerFogState(dcs);
        for (const XXH64_hash_t hash : look.hashes) {
          trackMeshHash(hash);
        }
        if (look.replacements != nullptr) {
          continue;
        }

        // An object the engine feed knows to be unchanged stays as it is.
        if (dcs.residentPredictHit && dcs.residentKey != 0ull && RtxOptions::ResidentScene::enable()) {
          const ResidentScene::ServeVerdict verdict = residentServe(dcs, fid);
          if (ResidentScene::served(verdict)) {
            info.route = ShardedDrawInfo::Route::kResidentServed;
            continue;
          }
          ++m_notServed[size_t(verdict)];
        }

        info.route = ShardedDrawInfo::Route::kSharded;
        if (info.renderMaterial->getIgnored()) {
          continue;
        }
        BlasEntry* pBlas = nullptr;
        m_drawCallCache.get(dcs, &pBlas);
        info.pBlas = pBlas;
        info.blasFirstDrawOfFrame = pBlas->frameLastTouched != fid;
        pBlas->frameLastTouched = fid;
        pBlas->noteDraw(fid);
        const auto [shard, isNew] = shardOf.try_emplace(pBlas, static_cast<uint32_t>(shards.size()));
        if (isNew) {
          shards.emplace_back();
        }
        shards[shard->second].push_back(i);
      }

      jobs::parallelFor("scene.update", jobs::Priority::RenderPath, static_cast<uint32_t>(shards.size()), 1u, [&](uint32_t s) {
        bool geometryKept = false;
        for (const uint32_t i : shards[s]) {
          runShardedDrawItem(batch[i], geometryKept);
        }
      }, *jobs::current());
    });

    // What the shards could not do themselves: new instances, and moves between places in the spatial map. In order,
    // so that the result does not depend on which worker was first.
    graph->next().run("scene.tail", [&] {
      const auto sharded = [](const ShardedDrawBatchItem& item) {
        return item.info->route == ShardedDrawInfo::Route::kSharded && item.info->pBlas != nullptr;
      };
      for (ShardedDrawBatchItem& item : batch) {
        if (sharded(item)) {
          for (const DeferredSpatialOp& op : item.info->spatialOps) {
            m_instanceManager.applyDeferredSpatialOp(op);
          }
          item.info->spatialOps.clear();
        }
      }
      for (ShardedDrawBatchItem& item : batch) {
        if (sharded(item)) {
          runShardedDrawTail(item);
        }
      }
      finished = true;
    });

    // The stages above never touch a lamp, so this thread adds them in the meantime.
    // What did not change since the last frame, and yet could not stay as it was. Zero when the scene stands still.
    if (++m_notServedFrames >= 256u) {
      static const char* const s_why[] = { "", "", "unknown", "invalid", "unsafe", "micromap", "claimed", "light", "moved", "bake" };
      static_assert(std::size(s_why) == size_t(ResidentScene::ServeVerdict::kCount));
      std::string why;
      for (size_t i = 0; i < m_notServed.size(); ++i) {
        if (m_notServed[i] != 0u) why += str::format(" ", s_why[i], "=", m_notServed[i]);
      }
      if (!why.empty()) Logger::warn(str::format("[NotServed] in 256 frames:", why));
      m_notServed.fill(0u);
      m_notServedFrames = 0u;
    }
    addQueuedLights();

    graph.reset();
    if (!finished) {
      redoFailedBatch(m_instanceManager, batch);
    }
  }

  // What processGeometryInfo does to geometry whose shape stays and whose buffers all stay too: a few plain fields.
  // False if a buffer could come or go, or its slot could be shared with other geometry: those need the command thread.
  static bool keepGeometry(const DrawCallState& drawCallState, RaytraceGeometry& geometry) {
    const RasterGeometry& input = drawCallState.getGeometryData();
    if (drawCallState.isGeometryOverriden() || !input.positionBuffer.defined() || input.vertexCount == 0
        || geometry.previousPositionBuffer.defined()
        || input.color0Buffer.defined() != geometry.color0Buffer.defined()
        || input.particlePickingBuffer.defined() || geometry.particlePickingBuffer.defined()
        || input.vguiFontBoundsBuffer.defined() || geometry.vguiFontBoundsBuffer.defined()
        || input.vguiImgBoundsBuffer.defined() || geometry.vguiImgBoundsBuffer.defined()
        || input.vguiStylesBuffer.defined() || geometry.vguiStylesBuffer.defined()) {
      return false;
    }
    geometry.particlePickingPrimitivesPerParticle = input.particlePickingPrimitivesPerParticle;
    geometry.lastBoneHash = drawCallState.getSkinningState().boneHash;
    geometry.cullMode = drawCallState.getCullMode();
    geometry.frontFace = input.frontFace;
    geometry.hashes = input.hashes;
    if (!drawCallState.shouldGenerateSmoothNormals()) {
      geometry.smoothNormalsApplied = false;
    }
    return true;
  }

  // NV-DXVK [Phase2b]: one arena item's shard-task body — geom decide + CPU
  // bookkeeping (the flush-side halves of onSceneObject{Added,Updated}) and the
  // instance work, under exclusive BLAS ownership. Runs on a worker (or the
  // game thread via the inline fallback).
  // geometryKept goes from the first draw of an entry to the others in its shard (ShardedDrawInfo::geometryKept).
  void SceneManager::runShardedDrawItem(ShardedDrawBatchItem& item, bool& geometryKept) {
    DrawCallState& dcs = *item.dcs;
    ShardedDrawInfo& info = *item.info;
    BlasEntry* pBlas = info.pBlas;
    const uint32_t fid = m_device->getCurrentFrameId();

    // ---- geom decide + apply (Step 5) ------------------------------------
    if (info.blasFirstDrawOfFrame) {
      // A blas created by this frame's pre-pass has frameCreated == fid; the
      // second-and-later draws of it are not blasFirstDrawOfFrame, so this
      // conjunction is exactly DrawCallCache::get's kNew for this draw.
      const bool wasNew = (pBlas->frameCreated == fid);
      const ObjectCacheState r = wasNew
        ? computeGeometryCacheState<true>(dcs, pBlas->modifiedGeometryData)
        : computeGeometryCacheState<false>(dcs, pBlas->modifiedGeometryData);
      info.geomResult = static_cast<int8_t>(r);
      if (!wasNew) {
        // onSceneObjectUpdated's flush-side halves. The input copy is
        // pre-rebind; the CS record step re-points its buffer fields at the
        // capture (see processDrawCallState's fixup).
        pBlas->clearMaterialCache();
        pBlas->input = dcs;
      }
      geometryKept = r == ObjectCacheState::kUpdateInstance && keepGeometry(dcs, pBlas->modifiedGeometryData);
    } else {
      // Same-frame duplicate: onSceneObjectUpdated's touched-fast path.
      info.geomResult = static_cast<int8_t>(ObjectCacheState::kUpdateInstance);
      pBlas->cacheMaterial(dcs.getMaterialData());
    }

    info.geometryKept = geometryKept;

    // ---- instance work (Steps 3-4) ---------------------------------------
    t_shardPhase.info = &info;
    t_shardPhase.deferredThisDraw = false;
    t_shardPhase.allowMiss = false;
    t_shardPhase.currentOps = nullptr;

    static thread_local livestate::LiveTlsCache<std::vector<RtInstance*>> sShardInstances;
    sShardInstances.clear();

    const DrawCallTransforms& tf = dcs.getTransformData();
    const bool splitFanout = RtxOptions::splitFanoutInstances() && tf.splitsIntoInstances();

    if (splitFanout) {
      m_instanceManager.processSceneObjectFanout(m_cameraManager, m_rayPortalManager,
        *pBlas, dcs, *info.renderMaterial, sShardInstances);
    } else {
      RtInstance* inst = m_instanceManager.processSceneObject(m_cameraManager, m_rayPortalManager,
        *pBlas, dcs, *info.renderMaterial, nullptr);
      if (inst != nullptr) {
        sShardInstances.push_back(inst);
      } else if (t_shardPhase.deferredThisDraw) {
        info.needsTailContinuation = true;
      }
    }
    info.instances.assign(sShardInstances.begin(), sShardInstances.end());
    if (geometryKept) {
      for (ShardedDrawInfo::PendingInstanceOps& ops : info.pendingOps) {
        if (ops.instance != nullptr && std::exchange(ops.bindBuffers, false)) {
          m_instanceManager.bindInstanceBuffersFromBlas(*pBlas, *ops.instance);
        }
      }
    }

    t_shardPhase = ShardedInstancePhase {};
  }

  // NV-DXVK [Phase2b]: the ordered-tail continuation for one item. All worker
  // spatial ops for the batch were applied before entering this function, so a
  // migration cannot be followed by another item's stale operation.
  void SceneManager::runShardedDrawTail(ShardedDrawBatchItem& item) {
    DrawCallState& dcs = *item.dcs;
    ShardedDrawInfo& info = *item.info;

    if (!info.needsTailContinuation && info.deferredPlacements.empty()) {
      return;
    }

    t_shardPhase.info = &info;
    t_shardPhase.deferredThisDraw = false;
    t_shardPhase.allowMiss = true;
    t_shardPhase.currentOps = nullptr;

    if (info.needsTailContinuation) {
      info.needsTailContinuation = false;
      RtInstance* inst = m_instanceManager.processSceneObject(m_cameraManager, m_rayPortalManager,
        *info.pBlas, dcs, *info.renderMaterial, nullptr);
      if (inst != nullptr) {
        info.instances.insert(info.instances.begin(), inst);
      }
    }
    if (!info.deferredPlacements.empty()) {
      m_instanceManager.processDeferredFanoutPlacements(m_cameraManager, m_rayPortalManager,
        *info.pBlas, dcs, *info.renderMaterial,
        info.deferredPlacements, info.instances);
      info.deferredPlacements.clear();
    }

    t_shardPhase = ShardedInstancePhase {};

    // Ops the continuation recorded in allowMiss mode are CS-domain only
    // (buffer binds / billboards / OMM live in pendingOps, replayed on CS);
    // map writes ran inline. Anything that still landed here applies now.
    for (const DeferredSpatialOp& op : info.spatialOps) {
      m_instanceManager.applyDeferredSpatialOp(op);
    }
    info.spatialOps.clear();
  }


  void SceneManager::trackObjectPickingMeta(
      const DrawCallState& drawCallState,
      ObjectPickingValue objectPickingValue) {
    const bool objectPickingActive = m_device->getCommon()->getResources().getRaytracingOutput()
      .m_downscaled.primaryObjectPicking.isValid();
    if (!objectPickingActive || !g_allowMappingLegacyHashToObjectPickingValue) {
      return;
    }

    auto meta = DrawCallMetaInfo {};
    XXH64_hash_t h = drawCallState.getMaterialData().getColorTexture().getImageHash();
    if (h != kEmptyHash) {
      meta.legacyTextureHash = h;
    }
    h = drawCallState.getMaterialData().getColorTexture2().getImageHash();
    if (h != kEmptyHash) {
      meta.legacyTextureHash2 = h;
    }

    std::lock_guard lock { m_drawCallMeta.mutex };
    auto [iter, isNew] = m_drawCallMeta.infos[m_drawCallMeta.ticker].emplace(objectPickingValue, meta);
    ONCE_IF_FALSE(isNew, Logger::warn(
      "Found multiple draw calls with the same \'objectPickingValue\'. "
      "Ignoring further MetaInfo-s, some objects might be not be available through object picking"));
  }

  // [UvDistortion] Hands a flowing liquid's parameters (rtx_uv_distortion.h) to
  // applyUvDistortion in opaque_surface_material_interaction.slangh.
  //
  // Each distortion texture becomes one entry of the material extension buffer, written
  // through RtSubsurfaceMaterial because its eight free halves and one texture are exactly
  // a layer: 2x2 matrix, translate, intensity. The matrices are relative to uv1, which the
  // surface's textureTransform has already applied. The two texture fields then hold the
  // entries' numbers, and the textures move to secondary/height, which this material does
  // not read, because only those are reference counted.
  template<typename Cache>
  static void trackUvDistortion(Cache& cache, bool hasScreenSpaceEmissive,
                                uint32_t& distortionIndex, uint32_t& distortion2Index,
                                uint32_t& secondaryTextureIndex, uint32_t& heightTextureIndex,
                                float& displaceIn, float& displaceOut,
                                Vector2& row0, Vector2& row1, Vector2& translate) {
    if (hasScreenSpaceEmissive || distortionIndex == kSurfaceMaterialInvalidTextureIndex) {
      return;
    }
    const uint32_t texture = distortionIndex;
    const uint32_t texture2 = distortion2Index;
    const UvDistortion* d = UvDistortion::find(uint32_t(row0.x));
    distortionIndex = distortion2Index = kSurfaceMaterialInvalidTextureIndex;
    if (d == nullptr) {
      return;
    }
    if (d->intensity2[1] == -1536.0f) {   // two glowing textures, nothing flows: the shader takes the numbers as they are
      const auto addNumbers = [&](uint32_t textureIndex, const Vector3& a, const Vector3& b, float c, float e) {
        return uint32_t(cache.track(RtSubsurfaceMaterial {
          textureIndex, kSurfaceMaterialInvalidTextureIndex, kSurfaceMaterialInvalidTextureIndex, a, 1.0f, b, c, 1.0f, e }));
      };
      distortionIndex = addNumbers(texture, Vector3(d->uv1X[0], d->uv1X[1], d->uv1Y[0]), Vector3(d->uv1Y[1], d->uv1T[0], d->uv1T[1]), d->uv3X[0], d->uv3Y[1]);
      distortion2Index = addNumbers(texture2, Vector3(d->uv3T[0], d->uv3T[1], d->intensity[0]), Vector3(d->intensity[1], d->intensity2[0], d->uv2T[0]), d->uv2T[1], -1536.0f);
      secondaryTextureIndex = texture;
      heightTextureIndex = texture2;
      displaceIn = displaceOut = 0.0f;
      row0 = Vector2(d->uv2X[0], d->uv2X[1]);
      row1 = Vector2(d->uv2Y[0], d->uv2Y[1]);
      translate = Vector2(d->uv3X[1], d->uv3Y[0]);
      return;
    }
    const float det = d->uv1X[0] * d->uv1Y[1] - d->uv1X[1] * d->uv1Y[0];
    // A shield's edge fades (rtx_uv_distortion.h): the exponents take each layer's radius scale, inner and outer take
    // the rows below, which the shader works out from the layers' matrices for this kind.
    const bool shield = d->intensity2[1] == -32768.0f;
    const auto addLayer = [&](uint32_t textureIndex, const float (&x)[2], const float (&y)[2],
                              const float (&t)[2], const float (&intensity)[2], float fadeExponent) {
      return uint32_t(cache.track(RtSubsurfaceMaterial {
        textureIndex, kSurfaceMaterialInvalidTextureIndex, kSurfaceMaterialInvalidTextureIndex,
        Vector3((x[0] * d->uv1Y[1] - x[1] * d->uv1Y[0]) / det,
                (x[1] * d->uv1X[0] - x[0] * d->uv1X[1]) / det,
                (y[0] * d->uv1Y[1] - y[1] * d->uv1Y[0]) / det),
        1.0f,
        Vector3((y[1] * d->uv1X[0] - y[0] * d->uv1X[1]) / det, t[0], t[1]),
        intensity[0],
        shield ? fadeExponent : 1.0f,   // not negative: the vectors are written as they are
        intensity[1] }));
    };
    // A shield reads its distortion at the mesh's own coordinates.
    const float firstX[2] = { shield ? 1.0f : d->uv3X[0], shield ? 0.0f : d->uv3X[1] };
    const float firstY[2] = { shield ? 0.0f : d->uv3Y[0], shield ? 1.0f : d->uv3Y[1] };
    const float firstT[2] = { shield ? 0.0f : d->uv3T[0], shield ? 0.0f : d->uv3T[1] };
    distortionIndex  = addLayer(texture,  firstX, firstY, firstT, d->intensity, d->uv3X[0]);
    distortion2Index = addLayer(texture2, d->uv2X, d->uv2Y, d->uv2T, d->intensity2, d->uv3Y[1]);
    secondaryTextureIndex = texture;
    heightTextureIndex = texture2;
    displaceIn = displaceOut = 0.0f;
    row0 = shield ? Vector2(d->uv3X[1], d->uv3Y[0]) : Vector2(d->uv1X[0], d->uv1Y[1]);
    row1 = shield ? Vector2(d->uv3T[0], d->uv3T[1]) : Vector2(d->uv2X[0], d->uv2Y[1]);
    translate = Vector2(d->uv1T[0], d->uv1T[1]);
  }

  RtSurfaceMaterial SceneManager::createSurfaceMaterial(const MaterialData& renderMaterialData,
                                                        const DrawCallState& drawCallState,
                                                        uint32_t* out_indexInCache,
                                                        bool cacheResult,
                                                        bool hasTexcoordsOverride,
                                                        uint32_t subsurfaceMaterialIndexOverride,
                                                        std::optional<RtSubsurfaceMaterial>* pOutSubsurfaceMaterial) {
    ScopedCpuProfileZone();
    if (pOutSubsurfaceMaterial != nullptr) {
      pOutSubsurfaceMaterial->reset();
    }
    const bool hasTexcoords = hasTexcoordsOverride || drawCallState.hasTextureCoordinates();
    const auto renderMaterialDataType = renderMaterialData.getType();

    // Everything the result depends on, computed without a lock. Options, the mip bias and freed texture slots are
    // covered by dropping the whole map when they change (onFrameEnd).
    const auto& transformData = drawCallState.getTransformData();
    const auto samplerHash = [](const Rc<DxvkSampler>& s) {
      return s != nullptr ? s->info().calculateHash() : kEmptyHash;
    };
    const bool albedoOpacityIsRenderTarget = renderMaterialDataType == MaterialDataType::Opaque &&
      drawCallState.isRaytracedRenderTargetTexture(renderMaterialData.getOpaqueMaterialData().getAlbedoOpacityTexture());
    const bool isHairCard = drawCallState.testCategoryFlags(InstanceCategories::HairCards);

    XXH64_hash_t key[24] = {};
    uint32_t keySize = 0;
    key[keySize++] = renderMaterialData.getHash();
    key[keySize++] = samplerHash(renderMaterialData.getSamplerOverride());
    key[keySize++] = samplerHash(drawCallState.getMaterialData().getSampler());
    key[keySize++] = (uint64_t(renderMaterialDataType) << 8)
                   | (hasTexcoords                             ? 1u : 0u)
                   | (drawCallState.isEye()                    ? 2u : 0u)
                   | (drawCallState.isUsingRaytracedRenderTarget ? 4u : 0u)
                   | (albedoOpacityIsRenderTarget              ? 8u : 0u)
                   | (isHairCard                               ? 16u : 0u)
                   | (transformData.isSubView                  ? 32u : 0u)
                   | (transformData.isSubViewSkybox            ? 64u : 0u);
    // The texture objects themselves: the material's hash only covers their content, which is zero for render targets
    // and unchanged when a texture is made again.
    if (renderMaterialDataType == MaterialDataType::Opaque) {
      const auto& o = renderMaterialData.getOpaqueMaterialData();
      for (const TextureRef* t : { &o.getAlbedoOpacityTexture(), &o.getSecondaryTexture(), &o.getNormalTexture(),
                                   &o.getTangentTexture(), &o.getHeightTexture(), &o.getRoughnessTexture(),
                                   &o.getMetallicTexture(), &o.getEmissiveColorTexture(),
                                   &o.getSubsurfaceTransmittanceTexture(), &o.getSubsurfaceThicknessTexture(),
                                   &o.getSubsurfaceSingleScatteringAlbedoTexture(), &o.getSubsurfaceRadiusTexture(),
                                   &o.getAmbientOcclusionTexture(), &o.getLightmapTexture(), &o.getLightmap2Texture(),
                                   &o.getDetailTexture(), &o.getCloudMaskTexture(), &o.getScreenSpaceEmissiveMaskTexture() }) {
        key[keySize++] = t->isValid() ? t->getUniqueKey() : 0;
      }
    }
    assert(keySize <= std::size(key));
    const XXH64_hash_t preCreationHash = XXH3_64bits(key, keySize * sizeof(key[0]));

    // Portals are built every time: their masks are marked as used each frame, see addTexture.
    const bool reusable = cacheResult && renderMaterialDataType != MaterialDataType::RayPortal;
    const auto lookup = [&]() -> std::optional<RtSurfaceMaterial> {
      std::shared_lock lock { m_surfaceMaterialMutex };
      const auto it = m_preCreationSurfaceMaterialMap.find(preCreationHash);
      if (it == m_preCreationSurfaceMaterialMap.end()) {
        return std::nullopt;
      }
      if (out_indexInCache) {
        *out_indexInCache = it->second;
      }
      return m_surfaceMaterialCache.at(it->second);
    };

    m_matLookupCount.fetch_add(1, std::memory_order_relaxed);
    if (reusable) {
      if (auto found = lookup()) {
        return *found;
      }
    }

    // Building a material touches the sampler, texture and extension tables, so one thread at a time.
    std::unique_lock<std::mutex> matEscapeLock;
    if (inShardedInstancePhase()) {
      matEscapeLock = std::unique_lock<std::mutex>(m_instanceManager.shardEscapeMutex());
      if (reusable) {
        if (auto found = lookup()) {   // built by another thread while this one waited
          return *found;
        }
      }
    }
    m_matPreMissCount.fetch_add(1, std::memory_order_relaxed);

    // We're going to use this to create a modified sampler for replacement textures.
    // Legacy and replacement materials should follow same filtering but due to lack of override capability per texture
    // legacy textures use original sampler to stay true to the original intent while replacements use more advanced filtering
    // for better quality by default.
    const Rc<DxvkSampler>& samplerOverride = renderMaterialData.getSamplerOverride();
    Rc<DxvkSampler> sampler = samplerOverride;


    // If the original sampler if valid and there isnt an override sampler
    // go ahead with patching and maybe merging the sampler states
    //
    // !! STANDING DEFECT: this branch is DEAD in this fork. The
    // !! [D3D11Rtx.SamplerBranch] probe directly above reports case=0
    // !! (samplerOverride non-null) as the ONLY case that ever occurs, so
    // !! samplerOverride == nullptr never holds and patchSampler is never
    // !! reached from here. Consequence: rtx.nativeMipBias, rtx.upscalingMipBias,
    // !! rtx.useAnisotropicFiltering, rtx.maxAnisotropySamples AND the DLSS mip
    // !! bias are all inert - the final sampler is TF2's own D3D11 sampler desc
    // !! verbatim (aniso 16, lod bias 0). The DLSS one is a live visual-quality
    // !! bug whenever DLSS is enabled.
    // !!
    // !! If you are here because a mip-bias or aniso setting "did nothing":
    // !! that is this, the setting is not broken and the value is not wrong.
    // !! Confirm with the case= line in the log before spending a session on it.
    // !! rtx.perfForceSamplerMipBias / rtx.perfForceSamplerAniso exist precisely
    // !! because of this - they apply AFTER the branch, to whichever sampler won.
    if (samplerOverride == nullptr && drawCallState.getMaterialData().getSampler().ptr() != nullptr) {
      DxvkSamplerCreateInfo samplerInfo = drawCallState.getMaterialData().getSampler()->info(); // Use sampler create info struct as convenience
      renderMaterialData.populateSamplerInfo(samplerInfo);

      sampler = patchSampler(samplerInfo.magFilter,
                             samplerInfo.addressModeU, samplerInfo.addressModeV, samplerInfo.addressModeW,
                             samplerInfo.borderColor);
    }
    if (drawCallState.isEye()) {
      // force eye whites and iris to not repeat
      sampler = patchSampler(
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        {}
      );
    }
    // NV-DXVK [perf]: forced mip-bias / anisotropy on the FINAL material sampler.
    //
    // Deliberately after the whole branch above, because the branch is exactly
    // what defeated the normal options: patchSampler (the only consumer of
    // getTotalMipBias and useAnisotropicFiltering) is skipped whenever
    // samplerOverride is non-null, which here is always. Re-deriving the sampler
    // from the winner's own info means this lands no matter which path produced
    // it, and it is a diagnostic override only - both options are inert by
    // default, so the shipped sampler is unchanged when they are not set.
    if (sampler != nullptr) {
      const float forcedBias  = RtxOptions::perfForceSamplerMipBias();
      const float forcedAniso = RtxOptions::perfForceSamplerAniso();

      if (forcedBias != 0.0f || forcedAniso >= 0.0f) {
        const DxvkSamplerCreateInfo& src = sampler->info();
        DxvkSamplerCreateInfo forced = src;

        forced.mipmapLodBias = src.mipmapLodBias + forcedBias;

        if (forcedAniso >= 0.0f) {
          // <=1 tap is isotropic by definition, so express that as the feature
          // being off rather than as maxAnisotropy=1 - the two are equivalent to
          // the hardware but only the former is unambiguous in the log line.
          if (forcedAniso <= 1.0f) {
            forced.useAnisotropy = VK_FALSE;
            forced.maxAnisotropy = 1.0f;
          } else {
            const VkPhysicalDeviceLimits& limits =
              m_device->properties().core.properties.limits;
            forced.useAnisotropy = VK_TRUE;
            forced.maxAnisotropy = std::min(limits.maxSamplerAnisotropy, forcedAniso);
          }
        }

        // DxvkDevice::createSampler does not deduplicate, unlike
        // Resources::getSampler which keeps its own cache. Calling it per
        // material per frame would mint a fresh VkSampler every time and run the
        // descriptor pool out of samplers, which would present as a driver error
        // rather than as a bad diagnostic. Memoize on the same hash the resource
        // manager uses. Resources::getSampler is not reusable directly here
        // because it takes a bool for anisotropy and reads the tap count from
        // RtxOptions, and this probe needs to force the count explicitly.
        static std::mutex s_forcedSamplerMu;
        static std::unordered_map<XXH64_hash_t, Rc<DxvkSampler>> s_forcedSamplerCache;
        const XXH64_hash_t forcedKey = forced.calculateHash();
        {
          std::lock_guard<std::mutex> lk(s_forcedSamplerMu);
          auto it = s_forcedSamplerCache.find(forcedKey);
          if (it != s_forcedSamplerCache.end()) {
            sampler = it->second;
          } else {
            sampler = m_device->createSampler(forced);
            s_forcedSamplerCache.emplace(forcedKey, sampler);
          }
        }
      }
    }

    uint32_t samplerIndex = trackSampler(sampler);

    uint32_t samplerIndex2 = UINT32_MAX;
    if (renderMaterialDataType == MaterialDataType::RayPortal) {
      samplerIndex2 = trackSampler(drawCallState.getMaterialData().getSampler2());
    }

    std::optional<RtSurfaceMaterial> surfaceMaterial;

    if (renderMaterialDataType == MaterialDataType::Opaque) {
      uint32_t albedoOpacityTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t secondaryTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t normalTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t tangentTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t heightTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t roughnessTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t metallicTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t emissiveColorTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t ambientOcclusionTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t lightmapTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t lightmap2TextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t detailTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t cloudMaskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t screenSpaceEmissiveMaskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceMaterialIndex = SURFACE_INDEX_INVALID;
      uint32_t subsurfaceTransmittanceTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceThicknessTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      uint32_t subsurfaceSingleScatteringAlbedoTextureIndex = kSurfaceMaterialInvalidTextureIndex;

      float anisotropy;
      float emissiveIntensity;
      Vector4 albedoOpacityConstant;
      float roughnessConstant;
      float metallicConstant;
      Vector3 emissiveColorConstant;
      bool enableEmissive;
      bool thinFilmEnable = false;
      bool alphaIsThinFilmThickness = false;
      float thinFilmThicknessConstant = 0.0f;
      float displaceIn = 0.0f;
      float displaceOut = 0.0f;
      bool isUsingRaytracedRenderTarget = drawCallState.isUsingRaytracedRenderTarget;
      uint16_t samplerFeedbackStamp = SAMPLER_FEEDBACK_INVALID;

      Vector3 subsurfaceTransmittanceColor(0.0f, 0.0f, 0.0f);
      float subsurfaceMeasurementDistance = 0.0f;
      Vector3 subsurfaceSingleScatteringAlbedo(0.0f, 0.0f, 0.0f);
      float subsurfaceVolumetricAnisotropy = 0.0f;

      float subsurfaceRadiusScale = 0.0f;
      float subsurfaceMaxSampleRadius = 0.0f;

      bool ignoreAlphaChannel = false;
      bool albedoIsSRGB = false;
      bool metallicIsSRGB = false;
      bool emissiveIsSRGB = false;
      // NV-DXVK [SubViewPremultOverride]: shadow `getAlbedoIsPremultiplied()`
      // so we can OR-in the override below for sub-view VS hashes. The
      // material's own flag flows through by default; only the targeted
      // VS-hash override flips it on.
      bool albedoIsPremultiplied = false;
      // NV-DXVK [SubViewSkyboxEmissiveOverride]: set true for draws
      // structurally identified as the 3D-skybox painted dome (large
      // world-AABB sub-view geometry). Routes albedo → emissiveRadiance
      // in the slang shader so the dome renders its baked colour
      // instead of integrating against in-scene lights that don't
      // reach 6M+ units away. See drawCallState.getTransformData()
      // .isSubViewSkybox + d3d11_rtx.cpp [SubViewSkyboxClassify].
      bool bakedAlbedoAsEmissive = false;

      constexpr Vector4 kWhiteModeAlbedo = Vector4(0.7f, 0.7f, 0.7f, 1.0f);

      const auto& opaqueMaterialData = renderMaterialData.getOpaqueMaterialData();

      if (RtxOptions::useWhiteMaterialMode()) {
        albedoOpacityConstant = kWhiteModeAlbedo;
        metallicConstant = 0.f;
        roughnessConstant = 1.f;
      } else {
        if (opaqueMaterialData.getAlbedoOpacityTexture().getManagedTexture() != nullptr) {
          samplerFeedbackStamp = opaqueMaterialData.getAlbedoOpacityTexture().getManagedTexture()->m_samplerFeedbackStamp;
        }

        trackTexture(opaqueMaterialData.getAlbedoOpacityTexture(), albedoOpacityTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

        // NV-DXVK: detect whether the albedo texture is bound with an
        // sRGB-format image view. If so the HW sampler already converts
        // sRGB->linear, and the slang shader must NOT also run its software
        // gammaToLinear() (that double-decode crushes albedo dark - it is
        // why TF2's BC7_SRGB sky cloud textures rendered near-black).
        // Flagged onto the GPU material via OPAQUE_SURFACE_MATERIAL_FLAG_
        // ALBEDO_IS_SRGB. Derived purely from the albedo texture, so it
        // needs no separate material-hash contribution.
        {
          const TextureRef& albTexRef = opaqueMaterialData.getAlbedoOpacityTexture();
          const DxvkImageView* albView = albTexRef.getImageView();
          if (albView != nullptr) {
            const DxvkFormatInfo* albFmtInfo = imageFormatInfo(albView->info().format);
            albedoIsSRGB = albFmtInfo != nullptr
              && albFmtInfo->flags.test(DxvkFormatFlag::ColorSpaceSrgb);
          }

          // NV-DXVK: same question for the metallic/spec and emissive slots. The
          // detection is identical - is the bound view an sRGB format - but the
          // three channels want three different responses to the same answer:
          //
          //   albedo    sRGB data, decode wanted     -> skip the software decode
          //   metallic  linear F0, decode never wanted -> undo it
          //   emissive  sRGB data, decode wanted     -> skip the software decode
          //
          // so they cannot share a flag. See the flag definitions in
          // shared_constants.h for why F0 in particular cannot survive the decode.
          {
            const DxvkImageView* metView = opaqueMaterialData.getMetallicTexture().getImageView();
            if (metView != nullptr) {
              const DxvkFormatInfo* metFmtInfo = imageFormatInfo(metView->info().format);
              metallicIsSRGB = metFmtInfo != nullptr
                && metFmtInfo->flags.test(DxvkFormatFlag::ColorSpaceSrgb);
            }

            const DxvkImageView* emiView = opaqueMaterialData.getEmissiveColorTexture().getImageView();
            if (emiView != nullptr) {
              const DxvkFormatInfo* emiFmtInfo = imageFormatInfo(emiView->info().format);
              emissiveIsSRGB = emiFmtInfo != nullptr
                && emiFmtInfo->flags.test(DxvkFormatFlag::ColorSpaceSrgb);
            }
          }


        }

        // NV-DXVK [SubViewSkyboxEmissiveOverride]: for the painted
        // 3D-skybox dome sub-set of sub-view draws (structurally
        // identified by AABB diagonal > 5M units — see
        // DrawCallTransforms::isSubViewSkybox), set the
        // bakedAlbedoAsEmissive flag so the slang shader routes
        // albedo into emissiveRadiance and zeros the diffuse /
        // specular response. Reason: the dome sits ~6.75M units from
        // any in-scene light, so light × albedo = 0 and the path
        // tracer renders pure black despite the GBuffer holding the
        // correct sampled colour. The flag tells the shader to skip
        // the light integral and output the baked colour directly.
        // One-shot log per VS so we can verify in-log which shaders
        // receive the override.
        if (drawCallState.getTransformData().isSubViewSkybox && !RtxOptions::disableSubViewSkyboxEmissive()) {
          const XXH64_hash_t vsHashSkybox =
              drawCallState.getTransformData().vertexShaderHash;
          if (!bakedAlbedoAsEmissive) {
            bakedAlbedoAsEmissive = true;
            static std::mutex sLogMu;
            static std::unordered_set<XXH64_hash_t> sLogged;
            bool first = false;
            {
              std::lock_guard<std::mutex> g(sLogMu);
              first = sLogged.insert(vsHashSkybox).second;
            }
            if (first) {
              Logger::info(str::format(
                "[SubViewSkyboxEmissiveOverride] forcing BAKED_ALBEDO_AS_EMISSIVE for vsHash=0x",
                std::hex, vsHashSkybox, std::dec,
                " (isSubViewSkybox=1, unlit in the engine; routes albedo → emissive in shader)"));
            }
          }
        }

        // NV-DXVK [SubView{Srgb,Premult}Override]: encoding-pipeline
        // overrides for engine-hook sub-view reproject draws (the
        // painted 3D-skybox dome, mountains, distant ships in TF2).
        // Gated on the structural `isSubView` tag set at the path-13
        // o2w site in d3d11_rtx — replaces the previous hardcoded
        // `kSubViewVsHashes` list, which silently rotted whenever
        // game binaries / mods / shaders changed.
        //
        // Why both flags:
        //  - SRGB:    AlbedoDrift coverage showed VS_eda5e (xxh
        //             0x2a729f16017d841b) pushing 786K pixels/frame of
        //             drift through DriftStageGamma — the slang
        //             gammaToLinear() decode at opaque_surface_-
        //             material_interaction.slangh:1456 was sending
        //             the sub-view's mid-tone albedo down to ~0.07
        //             linear. The sub-view's bound albedo view is
        //             UNORM (not sRGB), so format-based detection
        //             above left albedoIsSRGB=false; force it on so
        //             gammaToLinear is skipped for pre-lit content.
        //  - Premult: After the SRGB override DriftStageGamma went to
        //             ~0 but DriftStageAdjusted jumped to 148K pixels
        //             for VS_eda5e — the opacity-multiply step inside
        //             albedoToAdjustedAlbedo at slangh:1697 was
        //             darkening the sky. The premult flag is the
        //             existing in-codebase bypass that hands back raw
        //             `albedo` directly, skipping that multiply.
        //
        // Sky still rendering black after both flags is a *downstream*
        // problem (sub-view sits ~6.75M units from any light source,
        // radiance = albedo * 0 = 0) — see HANDOFF_TF2_SUBVIEW_SKY_-
        // BLACKBOX.md for Change 2 (emissive routing) which depends
        // on the structural tag added here.
        if (drawCallState.getTransformData().isSubView) {
          const XXH64_hash_t vsHash =
              drawCallState.getTransformData().vertexShaderHash;
          if (!albedoIsSRGB) {
            albedoIsSRGB = true;
            // One-shot per VS hash so we can confirm in-log which
            // sub-view shaders actually triggered the override at
            // runtime — same dedup granularity the hash-list version
            // had, just keyed off the structural signal now.
            static std::mutex sLogMu;
            static std::unordered_set<XXH64_hash_t> sLogged;
            bool first = false;
            {
              std::lock_guard<std::mutex> g(sLogMu);
              first = sLogged.insert(vsHash).second;
            }
            if (first) {
              Logger::info(str::format(
                "[SubViewSrgbOverride] forcing ALBEDO_IS_SRGB for vsHash=0x",
                std::hex, vsHash, std::dec,
                " (isSubView=1, was format-derived false, override skips gammaToLinear)"));
            }
          }
          if (!albedoIsPremultiplied) {
            albedoIsPremultiplied = true;
            static std::mutex sLogMu;
            static std::unordered_set<XXH64_hash_t> sLogged;
            bool first = false;
            {
              std::lock_guard<std::mutex> g(sLogMu);
              first = sLogged.insert(vsHash).second;
            }
            if (first) {
              Logger::info(str::format(
                "[SubViewPremultOverride] forcing ALBEDO_IS_PREMULTIPLIED for vsHash=0x",
                std::hex, vsHash, std::dec,
                " (isSubView=1, skips opacity-multiply in albedoToAdjustedAlbedo)"));
            }
          }
        }

        // NV-DXVK [SubViewPremultOverride]: OR-in the material's own
        // premult flag last, so any opaqueMaterialData that legitimately
        // says "I'm premultiplied" still propagates even if the VS hash
        // isn't in our sub-view list.
        albedoIsPremultiplied = albedoIsPremultiplied
                              || opaqueMaterialData.getAlbedoIsPremultiplied();
        trackTexture(opaqueMaterialData.getRoughnessTexture(), roughnessTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        trackTexture(opaqueMaterialData.getMetallicTexture(), metallicTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
        trackTexture(opaqueMaterialData.getSecondaryTexture(), secondaryTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

        albedoOpacityConstant.xyz() = opaqueMaterialData.getAlbedoConstant();
        albedoOpacityConstant.w = opaqueMaterialData.getOpacityConstant();
        metallicConstant = opaqueMaterialData.getMetallicConstant();
        roughnessConstant = opaqueMaterialData.getRoughnessConstant();
      }

      trackTexture(opaqueMaterialData.getNormalTexture(), normalTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getTangentTexture(), tangentTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getHeightTexture(), heightTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getEmissiveColorTexture(), emissiveColorTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getAmbientOcclusionTexture(), ambientOcclusionTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getLightmapTexture(),         lightmapTextureIndex,        hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getLightmap2Texture(),        lightmap2TextureIndex,       hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getDetailTexture(),           detailTextureIndex,          hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getCloudMaskTexture(),        cloudMaskTextureIndex,       hasTexcoords, true, &samplerFeedbackStamp);
      trackTexture(opaqueMaterialData.getScreenSpaceEmissiveMaskTexture(), screenSpaceEmissiveMaskTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

      emissiveIntensity = opaqueMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity();
      emissiveColorConstant = opaqueMaterialData.getEmissiveColorConstant();
      enableEmissive = opaqueMaterialData.getEnableEmission();
      anisotropy = opaqueMaterialData.getAnisotropyConstant();
        
      thinFilmEnable = opaqueMaterialData.getEnableThinFilm();
      alphaIsThinFilmThickness = opaqueMaterialData.getAlphaIsThinFilmThickness();
      thinFilmThicknessConstant = opaqueMaterialData.getThinFilmThicknessConstant();
      displaceIn = opaqueMaterialData.getDisplaceIn();
      displaceOut = opaqueMaterialData.getDisplaceOut();

      ignoreAlphaChannel = opaqueMaterialData.getIgnoreAlphaChannel();

      subsurfaceMeasurementDistance = opaqueMaterialData.getSubsurfaceMeasurementDistance() * RtxOptions::SubsurfaceScattering::surfaceThicknessScale();

      const bool isSubsurfaceScatteringDiffusionProfile = opaqueMaterialData.getSubsurfaceDiffusionProfile();

      if ((cacheResult || pOutSubsurfaceMaterial != nullptr) &&
          ((RtxOptions::SubsurfaceScattering::enableThinOpaque()       && subsurfaceMeasurementDistance > 0.0f) ||
           (RtxOptions::SubsurfaceScattering::enableDiffusionProfile() && isSubsurfaceScatteringDiffusionProfile))) {

        subsurfaceTransmittanceColor = opaqueMaterialData.getSubsurfaceTransmittanceColor();
        subsurfaceVolumetricAnisotropy = opaqueMaterialData.getSubsurfaceVolumetricAnisotropy();

        if (isSubsurfaceScatteringDiffusionProfile) {
          // NOTE: reuse of the variable!
          subsurfaceSingleScatteringAlbedo = opaqueMaterialData.getSubsurfaceRadius(); 
          subsurfaceMaxSampleRadius = std::max(0.F, opaqueMaterialData.getSubsurfaceMaxSampleRadius());
          subsurfaceRadiusScale = std::max(opaqueMaterialData.getSubsurfaceRadiusScale(), 1e-5f);
          assert(subsurfaceRadiusScale > 0);
        } else /* if thin opaque */ {
          assert(subsurfaceMeasurementDistance > 0);

          subsurfaceSingleScatteringAlbedo = opaqueMaterialData.getSubsurfaceSingleScatteringAlbedo();
          subsurfaceMaxSampleRadius = 0;
          subsurfaceRadiusScale = -1;
          assert(subsurfaceRadiusScale < 0);  // if < 0, then shaders assume that
                                              // this material is not SubsurfaceScatter, but just SingleScatter
                                              // same here, but <0.F
        }

        if (RtxOptions::SubsurfaceScattering::enableTextureMaps()) {
          trackTexture(opaqueMaterialData.getSubsurfaceTransmittanceTexture(), subsurfaceTransmittanceTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

          if (isSubsurfaceScatteringDiffusionProfile) {
            // NOTE: reuse of 'subsurfaceSingleScatteringAlbedoTextureIndex' variable!
            trackTexture(opaqueMaterialData.getSubsurfaceRadiusTexture(), subsurfaceSingleScatteringAlbedoTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
          } else {
            trackTexture(opaqueMaterialData.getSubsurfaceSingleScatteringAlbedoTexture(), subsurfaceSingleScatteringAlbedoTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
            trackTexture(opaqueMaterialData.getSubsurfaceThicknessTexture(), subsurfaceThicknessTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
          }
        }

        auto subsurfaceMaterial = RtSubsurfaceMaterial{
          subsurfaceTransmittanceTextureIndex,
          subsurfaceThicknessTextureIndex,
          subsurfaceSingleScatteringAlbedoTextureIndex,
          subsurfaceTransmittanceColor,
          subsurfaceMeasurementDistance,
          subsurfaceSingleScatteringAlbedo,
          subsurfaceVolumetricAnisotropy,
          subsurfaceRadiusScale,
          subsurfaceMaxSampleRadius,
        };
        if (pOutSubsurfaceMaterial == nullptr) {
          subsurfaceMaterialIndex = m_surfaceMaterialExtensionCache.track(subsurfaceMaterial);
        } else if (subsurfaceMaterialIndexOverride < SURFACE_INDEX_INVALID) {
          subsurfaceMaterialIndex = subsurfaceMaterialIndexOverride;
          pOutSubsurfaceMaterial->emplace(std::move(subsurfaceMaterial));
        } else {
          assert(false);
        }
      }

      Vector2 uvRow0 = opaqueMaterialData.getScreenSpaceEmissiveMatRow0();
      Vector2 uvRow1 = opaqueMaterialData.getScreenSpaceEmissiveMatRow1();
      Vector2 uvTranslate = opaqueMaterialData.getScreenSpaceEmissiveTranslate();
      trackUvDistortion(m_surfaceMaterialExtensionCache, opaqueMaterialData.getHasScreenSpaceEmissive(),
        screenSpaceEmissiveMaskTextureIndex, cloudMaskTextureIndex, secondaryTextureIndex, heightTextureIndex,
        displaceIn, displaceOut, uvRow0, uvRow1, uvTranslate);

      const RtOpaqueSurfaceMaterial opaqueSurfaceMaterial{
        albedoOpacityTextureIndex, normalTextureIndex,
        tangentTextureIndex, heightTextureIndex, roughnessTextureIndex,
        metallicTextureIndex, emissiveColorTextureIndex,
        anisotropy, emissiveIntensity,
        albedoOpacityConstant,
        roughnessConstant, metallicConstant,
        emissiveColorConstant, enableEmissive,
        ignoreAlphaChannel, thinFilmEnable, alphaIsThinFilmThickness,
        thinFilmThicknessConstant, samplerIndex, displaceIn, displaceOut, 
        opaqueMaterialData.getEnableDLSSControlMask(),
        opaqueMaterialData.getDLSSControlMaskIntensity(),
        opaqueMaterialData.getDLSSControlMaskToneStrength(),
        opaqueMaterialData.getDLSSControlMaskStructuralStrength(),
        subsurfaceMaterialIndex, isUsingRaytracedRenderTarget, isHairCard,
        samplerFeedbackStamp,
        secondaryTextureIndex,
        albedoOpacityIsRenderTarget,
        ambientOcclusionTextureIndex,
        lightmapTextureIndex,
        lightmap2TextureIndex,
        detailTextureIndex,
        cloudMaskTextureIndex,
        // NV-DXVK: Source/TF2 alpha-modulate-emissive flag — sourced from
        // OpaqueMaterialData (set in LegacyMaterialData::as<>() based on the
        // PS's c_useAlphaModulateEmissive D3D_SVF_USED), routed through to
        // the GPU surface material via a single flag bit.
        opaqueMaterialData.getAlphaModulateEmissive(),
        // NV-DXVK: tint-from-constant flag — when set, the slang shader
        // multiplies the per-pixel emissive texture sample by the
        // emissiveColorConstant tint, matching the original PS's
        // `emissive = sample * c_emissiveTint`.
        opaqueMaterialData.getEmissiveTintFromConstant(),
        // NV-DXVK: TF2 viewmodel screen-space scrolling overlay emissive —
        // when true, the slang shader samples emissive at SV_Position-derived
        // UV using the matrix+translate below, and (if maskTextureIndex is
        // valid) multiplies by the mask sampled at mesh UV.
        opaqueMaterialData.getHasScreenSpaceEmissive(),
        uvRow0,
        uvRow1,
        uvTranslate,
        screenSpaceEmissiveMaskTextureIndex,
        // NV-DXVK: albedo texture bound with an sRGB-format view — shader
        // skips its software gammaToLinear() to avoid a double sRGB decode.
        albedoIsSRGB,
        metallicIsSRGB,
        emissiveIsSRGB,
        // NV-DXVK: TF2 3D-skybox cloud billboard — opaque surface shader
        // reconstructs the game's fog-blend synthesis. See
        // OPAQUE_SURFACE_MATERIAL_FLAG_TF2_SKYBOX_FOG.
        opaqueMaterialData.getTf2SkyboxFog(),
        // NV-DXVK: premultiplied-alpha-blend source — the slang shader
        // skips the opacity-multiply inside albedoToAdjustedAlbedo /
        // calcBaseReflectivity for these surfaces (their .rgb is
        // already (color*alpha); multiplying again would double-darken
        // soft cloud edges into noisy dark dots). See
        // OPAQUE_SURFACE_MATERIAL_FLAG_ALBEDO_IS_PREMULTIPLIED.
        albedoIsPremultiplied,
        // NV-DXVK: baked-albedo-as-emissive — for sub-view sky-dome
        // content whose colour is already authored complete. Slang
        // shader routes albedo → emissiveRadiance, zeros diffuse /
        // specular. See OPAQUE_SURFACE_MATERIAL_FLAG_BAKED_ALBEDO_AS_
        // EMISSIVE. Derived from DrawCallTransforms::isSubViewSkybox
        // (AABB-diagonal-based structural classifier in d3d11_rtx).
        bakedAlbedoAsEmissive
      };

      surfaceMaterial.emplace(opaqueSurfaceMaterial);
    } else if (renderMaterialDataType == MaterialDataType::Translucent) {
      surfaceMaterial.emplace(createTranslucentSurfaceMaterial(renderMaterialData.getTranslucentMaterialData(), samplerIndex, hasTexcoords));
    } else if (renderMaterialDataType == MaterialDataType::RayPortal) {
      const auto& rayPortalMaterialData = renderMaterialData.getRayPortalMaterialData();

      uint32_t maskTextureIndex = kSurfaceMaterialInvalidTextureIndex;
      trackTexture(rayPortalMaterialData.getMaskTexture(), maskTextureIndex, hasTexcoords, false);
      uint32_t maskTextureIndex2 = kSurfaceMaterialInvalidTextureIndex;
      trackTexture(rayPortalMaterialData.getMaskTexture2(), maskTextureIndex2, hasTexcoords, false);

      uint8_t rayPortalIndex = rayPortalMaterialData.getRayPortalIndex();
      float rotationSpeed = rayPortalMaterialData.getRotationSpeed();
      bool enableEmissive = rayPortalMaterialData.getEnableEmission();
      float emissiveIntensity = rayPortalMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity();

      const RtRayPortalSurfaceMaterial rayPortalSurfaceMaterial{
        maskTextureIndex, maskTextureIndex2, rayPortalIndex,
        rotationSpeed, enableEmissive, emissiveIntensity, samplerIndex, samplerIndex2
      };

      surfaceMaterial.emplace(rayPortalSurfaceMaterial);
    }

    assert(surfaceMaterial.has_value());
    assert(surfaceMaterial->validate());

    if (!cacheResult) {
      return *surfaceMaterial;
    }

    std::lock_guard lock { m_surfaceMaterialMutex };
    const uint32_t index = m_surfaceMaterialCache.track(*surfaceMaterial);
    if (reusable) {
      m_preCreationSurfaceMaterialMap[preCreationHash] = index;
    }
    if (out_indexInCache) {
      *out_indexInCache = index;
    }
    return m_surfaceMaterialCache.at(index);
  }


  RtTranslucentSurfaceMaterial SceneManager::createTranslucentSurfaceMaterial(const TranslucentMaterialData& translucentMaterialData,
                                                                              uint32_t samplerIndex,
                                                                              bool hasTexcoords) {
    uint32_t normalTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint32_t transmittanceTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint32_t emissiveColorTextureIndex = kSurfaceMaterialInvalidTextureIndex;
    uint16_t samplerFeedbackStamp = SAMPLER_FEEDBACK_INVALID;

    trackTexture(translucentMaterialData.getNormalTexture(), normalTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
    trackTexture(translucentMaterialData.getTransmittanceTexture(), transmittanceTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);
    trackTexture(translucentMaterialData.getEmissiveColorTexture(), emissiveColorTextureIndex, hasTexcoords, true, &samplerFeedbackStamp);

    return RtTranslucentSurfaceMaterial{
      normalTextureIndex,
      transmittanceTextureIndex,
      emissiveColorTextureIndex,
      translucentMaterialData.getRefractiveIndex() * std::clamp(TranslucentMaterialOptions::refractiveIndexScale(), 0.0f, 3.0f),
      translucentMaterialData.getTransmittanceMeasurementDistance(),
      translucentMaterialData.getTransmittanceColor(),
      translucentMaterialData.getEnableEmission(),
      translucentMaterialData.getEmissiveIntensity() * RtxOptions::emissiveIntensity(),
      translucentMaterialData.getEmissiveColorConstant(),
      translucentMaterialData.getEnableThinWalled(),
      translucentMaterialData.getThinWallThickness(),
      translucentMaterialData.getEnableDiffuseLayer(),
      samplerIndex,
      samplerFeedbackStamp
    };
  }

  Rc<DxvkSampler> SceneManager::getOrCreateExternalSampler() {
    if (m_externalSampler == nullptr) {
      auto s = DxvkSamplerCreateInfo {};
      {
        s.magFilter = VK_FILTER_LINEAR;
        s.minFilter = VK_FILTER_LINEAR;
        s.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        s.mipmapLodBias = 0.f;
        s.mipmapLodMin = 0.f;
        s.mipmapLodMax = 0.f;
        s.useAnisotropy = VK_FALSE;
        s.maxAnisotropy = 1.f;
        s.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        s.compareToDepth = VK_FALSE;
        s.compareOp = VK_COMPARE_OP_NEVER;
        s.borderColor = VkClearColorValue {};
        s.usePixelCoord = VK_FALSE;
      }
      m_externalSampler = m_device->createSampler(s);
    }

    return m_externalSampler;
  }

  void SceneManager::setExternalStartInMediumMaterial(const MaterialData& translucentMaterial) {
    assert(translucentMaterial.getType() == MaterialDataType::Translucent);

    const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
    const auto surfaceMaterial = RtSurfaceMaterial(
      createTranslucentSurfaceMaterial(translucentMaterial.getTranslucentMaterialData(), samplerIndex, true));

    m_externalStartInMediumMaterialIndex_inCache = m_surfaceMaterialCache.track(surfaceMaterial);
  }

  void SceneManager::clearExternalStartInMediumMaterial() {
    m_externalStartInMediumMaterialIndex_inCache = UINT32_MAX;
  }

  void SceneManager::setStartInMediumMaterial(const MaterialData& translucentMaterial) {
    assert(translucentMaterial.getType() == MaterialDataType::Translucent);
    std::lock_guard lock { m_startInMediumMaterialMutex };
    m_pendingClearStartInMediumMaterial = false;
    m_pendingStartInMediumMaterial = translucentMaterial;
  }

  void SceneManager::clearStartInMediumMaterial() {
    std::lock_guard lock { m_startInMediumMaterialMutex };
    m_pendingStartInMediumMaterial.reset();
    m_pendingClearStartInMediumMaterial = true;
  }

  std::optional<XXH64_hash_t> SceneManager::findLegacyTextureHashByObjectPickingValue(uint32_t objectPickingValue) {
    std::lock_guard lock { m_drawCallMeta.mutex };

    auto tryFindIn = [](const std::unordered_map<ObjectPickingValue, DrawCallMetaInfo>& table, ObjectPickingValue toFind)
      -> std::optional<XXH64_hash_t> {
      auto found = table.find(toFind);
      if (found != table.end()) {
        const DrawCallMetaInfo& meta = found->second;
        if (meta.legacyTextureHash != kEmptyHash) {
          return meta.legacyTextureHash;
        }
      }
      return std::nullopt;
    };

    const int ticksToCheck[] = {
      m_drawCallMeta.ticker, // current tick
      (m_drawCallMeta.ticker + m_drawCallMeta.MaxTicks - 1) % m_drawCallMeta.MaxTicks, // prev tick
    };
    for (int tick : ticksToCheck) {
      if (m_drawCallMeta.ready[tick]) {
        if (auto h = tryFindIn(m_drawCallMeta.infos[tick], objectPickingValue)) {
          return h;
        }
      }
    }
    return std::nullopt;
  }

  std::vector<ObjectPickingValue> SceneManager::gatherObjectPickingValuesByTextureHash(XXH64_hash_t texHash) {
    std::lock_guard lock { m_drawCallMeta.mutex };
    assert(texHash != kEmptyHash);

    const int ticksToCheck[] = {
      m_drawCallMeta.ticker, // current tick
      (m_drawCallMeta.ticker + m_drawCallMeta.MaxTicks - 1) % m_drawCallMeta.MaxTicks, // prev tick
    };

    auto correspondingValues = std::vector<ObjectPickingValue> {};
    for (int tick : ticksToCheck) {
      if (m_drawCallMeta.ready[tick]) {
        for (const auto& [pickingValue, meta] : m_drawCallMeta.infos[tick]) {
          if (texHash == meta.legacyTextureHash) {
            correspondingValues.push_back(pickingValue);
          } else if (texHash == meta.legacyTextureHash2) {
            correspondingValues.push_back(pickingValue);
          }
        }
        break;
      }
    }
    return correspondingValues;
  }

  SceneManager::SamplerIndex SceneManager::trackSampler(Rc<DxvkSampler> sampler) {
    if (sampler == nullptr) {
      ONCE(Logger::info("Found a null sampler. Fallback to linear-repeat"));
      sampler = patchSampler(
        VK_FILTER_LINEAR,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VK_SAMPLER_ADDRESS_MODE_REPEAT,
        VkClearColorValue {});
    }
    return m_samplerCache.track(sampler);
  }

  Rc<DxvkSampler> SceneManager::patchSampler( const VkFilter filterMode,
                                              const VkSamplerAddressMode addressModeU,
                                              const VkSamplerAddressMode addressModeV,
                                              const VkSamplerAddressMode addressModeW,
                                              const VkClearColorValue borderColor) {
    auto& resourceManager = m_device->getCommon()->getResources();
    // Create a sampler to account for DLSS lod bias and any custom filtering overrides the user has set
    return resourceManager.getSampler(
      filterMode,
      VK_SAMPLER_MIPMAP_MODE_LINEAR,
      addressModeU,
      addressModeV,
      addressModeW,
      borderColor,
      getTotalMipBias(),
      RtxOptions::useAnisotropicFiltering());
  }

  void SceneManager::queueLights(const RtxLegacyLight* lights, uint32_t count) {
    m_queuedLights.insert(m_queuedLights.end(), lights, lights + count);
  }

  void SceneManager::addQueuedLights() {
    if (m_queuedLights.empty()) {
      return;
    }
    ScopedCpuProfileZone();
    const uint32_t count = static_cast<uint32_t>(m_queuedLights.size());
    if (m_convertedLights.size() < count) {
      m_convertedLights.resize(count);
    }
    jobs::Counter converted;
    jobs::parallelFor("lights.convert", jobs::Priority::RenderPath, count, 64u, [this](uint32_t i) {
      convertLight(m_queuedLights[i], m_convertedLights[i]);
    }, converted);
    jobs::flush(converted);
    std::vector<uint32_t> strays;   // new ones last: LightManager::addLight looks for them among the old that did not come
    for (uint32_t i = 0; i < count; ++i) {
      const ConvertedLight& converted = m_convertedLights[i];
      if (converted.rtLight.has_value() && converted.pReplacements == nullptr && !m_lightManager.knowsLight(*converted.rtLight)) {
        strays.push_back(i);
      } else if (!converted.same || !m_lightManager.keepGameLight(*converted.rtLight)) {
        addLight(m_queuedLights[i], converted);
      }
    }
    for (const uint32_t i : strays) {
      addLight(m_queuedLights[i], m_convertedLights[i]);
    }
    m_queuedLights.clear();
  }

  void SceneManager::freeLater(std::shared_ptr<void> object) {
    jobs::run("scene.free", jobs::Priority::Latent, [object = std::move(object)]() mutable { object.reset(); }, m_freeing);
  }

  void SceneManager::convertLight(const RtxLegacyLight& light, ConvertedLight& converted) const {
    const uint32_t options = RtxOptionImpl::getChangeCount();
    converted.same = converted.options == options && converted.rtLight.has_value() && converted.pReplacements == nullptr
      && std::memcmp(&converted.from, &light, sizeof(light)) == 0 && m_pReplacer->getReplacementsForLight(converted.rtLight->getInitialHash()) == nullptr;
    if (converted.same) {
      return;
    }
    std::memcpy(&converted.from, &light, sizeof(light));   // with its padding, for the comparison
    converted.options = options;
    converted.rtLight.reset();
    converted.pReplacements = nullptr;
    converted.replacementLights.clear();
    converted.replacementBoundingBox = {};

    // Attempt to convert the legacy light to RT
    std::optional<LightData> lightData = LightData::tryCreate(light);
    if (lightData.has_value()) {
      converted.rtLight = lightData->toRtLight();
      // The game hands over all its own lamps every frame, and they flicker and dim on purpose. Any other
      // light is put to sleep once it has stood still for a while, and then keeps its brightness for good.
      converted.rtLight->isDynamic = light.Fade.mode != 0u || light.forceHash != kEmptyHash;
      converted.pReplacements = m_pReplacer->getReplacementsForLight(converted.rtLight->getInitialHash());
    }
    if (converted.pReplacements) {
      const Matrix4 lightTransform = LightUtils::getLightTransform(light);
      AxisAlignedBoundingBox& litBBox = converted.replacementBoundingBox;
      for (const auto& replacement : converted.pReplacements->replacements) {
        if (replacement.type != AssetReplacement::eLight || !replacement.lightData.has_value()) {
          converted.replacementLights.emplace_back();
          continue;
        }
        LightData replacementLight = replacement.lightData.value();

        // Merge the legacy light into replacements based on overrides.
        // Must happen before AABB extraction: some entries (e.g. the translated
        // original game light) have Unknown lightType and zero position/radius
        // until merged with the legacy light.
        replacementLight.merge(light);

        // Convert to runtime light
        RtLight rtReplacementLight = replacementLight.toRtLight();

        const Vector3 pos = rtReplacementLight.getPosition();
        float lightRadius = 0.f;
        if (rtReplacementLight.getType() == RtLightType::Sphere) {
          lightRadius = rtReplacementLight.getSphereLight().getRadius();
        }
        for (uint32_t j = 0; j < 3; j++) {
          litBBox.minPos[j] = std::min(litBBox.minPos[j], pos[j] - lightRadius);
          litBBox.maxPos[j] = std::max(litBBox.maxPos[j], pos[j] + lightRadius);
        }

        // Transform the replacement light by the legacy light
        if (replacementLight.relativeTransform()) {
          rtReplacementLight.applyTransform(lightTransform);
        }
        converted.replacementLights.emplace_back(rtReplacementLight);
      }
    }
  }

  void SceneManager::addLight(const RtxLegacyLight& light, const ConvertedLight& converted) {
    // Note: Skip adding this light if it is somehow malformed such that it could not be created.
    if (!converted.rtLight.has_value()) {
      return;
    }

    const RtLight& rtLight = *converted.rtLight;
    const std::shared_ptr<const ReplacementBucket>& pReplacements = converted.pReplacements;

    // Build identity hash from the light's stable hash + position. Used by
    // both the replacement and the toggle-off cleanup paths below; must stay
    // in sync between them so they target the same RI.
    const XXH64_hash_t lightAssetHash = rtLight.getInitialHash();
    const Vector3 lightPos = rtLight.getPosition();
    const XXH64_hash_t lightIdHash = XXH64(&lightPos, sizeof(Vector3), lightAssetHash);

    if (pReplacements) {
      const Matrix4 lightTransform = LightUtils::getLightTransform(light);

      // Build identity hash from the light's stable hash + position
      const XXH64_hash_t lightAssetHash = rtLight.getInitialHash();
      const Vector3 lightPos = rtLight.getPosition();
      XXH64_hash_t lightIdHash = lightAssetHash;
      lightIdHash = XXH64(&lightPos, sizeof(Vector3), lightIdHash);

      const ReplacementInstance::LookupKey lightKey { lightIdHash, lightAssetHash, kEmptyHash, kEmptyHash, lightPos, lightTransform };
      ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(lightKey);

      // Reinitialize if the bucket changed. Unchanged buckets keep the same address
      // (in-place updates), so pointer inequality is sufficient. clear() re-dirties
      // the bounding box that lightBoundingBox below depends on.
      if (replacementInstance->root.getUntyped() != nullptr &&
          replacementInstance->activeReplacements.get() != pReplacements.get()) {
        replacementInstance->clear();
      }

      // All lights in a light replacement are externally tracked, with their
      // lifecycle managed by the ReplacementInstance. This unifies root and sub-light
      // handling: create on first frame, update on subsequent frames.
      // TODO(TREX-1091) to implement meshes as light replacements, replace the below loop with a call to drawReplacements.
      const bool needsBBoxUpdate = replacementInstance->boundingBoxDirty;
      const AxisAlignedBoundingBox& litBBox = converted.replacementBoundingBox;
      for (size_t i = 0; i < pReplacements->replacements.size(); i++) {
        const auto& replacement = pReplacements->replacements[i];
        if (replacement.type == AssetReplacement::eLight && replacement.lightData.has_value()) {
          const RtLight& rtReplacementLight = *converted.replacementLights[i];

          RtLight* existingLight = (replacementInstance->prims.size() > i)
              ? replacementInstance->prims[i].getLight() : nullptr;
          if (existingLight != nullptr) {
            m_lightManager.updateExternallyTrackedLight(existingLight, rtReplacementLight);
          } else {
            RtLight* newLight = m_lightManager.createExternallyTrackedLight(rtReplacementLight);
            if (newLight != nullptr) {
              if (replacementInstance->prims.empty()) {
                replacementInstance->setup(PrimInstance(newLight, PrimInstance::Type::Light), pReplacements->replacements.size(), pReplacements);
              }
              newLight->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, newLight, PrimInstance::Type::Light);
              if (replacementInstance->root.getUntyped() == nullptr) {
                replacementInstance->root = PrimInstance(newLight, PrimInstance::Type::Light);
              }
            }
          }
        } else {
          assert(false); // We don't support meshes as children of lights yet.
        }
      }

      replacementInstance->frameLastSeen = m_device->getCurrentFrameId();
      replacementInstance->objectToWorld = lightTransform;
      if (needsBBoxUpdate) {
        if (litBBox.isValid()) {
          replacementInstance->lightBoundingBox = litBBox;
        }
        replacementInstance->boundingBoxDirty = false;
      }
    } else {
      // If this light previously had a replacement (e.g. enableReplacementLights
      // was just toggled off), the externally-tracked replacement lights are
      // still alive in LightManager -- they have no frame-age GC; their
      // lifecycle is owned by the RI. Tear down the RI so its prims get marked
      // for GC; otherwise the user sees the replacement lights and the original
      // game light rendering simultaneously until DrawCallTracker collects the
      // RI ~numFramesToKeepInstances frames later.
      if (ReplacementInstance* stale = m_drawCallTracker.findReplacementInstanceByIdentity(lightIdHash)) {
        if (stale->activeReplacements != nullptr) {
          stale->clear();
        }
      }

      // This is a light coming from the game directly, so use the appropriate API for filter rules
      m_lightManager.addGameLight(light.Type, rtLight);
    }
  }

  // NV-DXVK [MatChurn]: per-frame material/texture identity churn.
  //
  // See MaterialChurnSample in rtx_scene_manager.h for why this exists and how
  // to read it. In short: the flicker is present in raw albedo but the per-pixel
  // VS identity is stable, so the same surface resolves every frame and returns
  // a different albedo. This measures the rate at which material and texture
  // IDENTITIES are being minted for a scene that is not changing.
  //
  // One aggregate line per gameplay frame. Deliberately not throttled: the
  // dominant failure mode here is a SINGLE-frame dropout, and every fixed-stride
  // sampler this investigation has used sat at one phase forever and reported
  // the artifact clean (rtx.conf trap 9). Deliberately not per-draw either:
  // per-draw logging slows the CS thread enough to change the artifact.
  //
  // Gameplay gate is the project-standard predicate (camera valid + TLAS not
  // near-empty), so menu and loading frames - where a genuine wave of new
  // materials is expected and meaningless - do not enter the timeline.
  void SceneManager::logMaterialChurn() {
    if (!RtxOptions::logMaterialChurn()) {
      return;
    }

    const uint32_t fid = m_device->getCurrentFrameId();
    const bool cameraValid = getCamera().isValid(fid);
    const bool tlasReady = getInstanceTable().size() >= 32u;
    if (!cameraValid || !tlasReady) {
      return;
    }

    auto& textureManager = m_device->getCommon()->getTextureManager();

    MaterialChurnSample cur;
    cur.matLookups      = m_matLookupCount.load(std::memory_order_relaxed);
    cur.matPreMiss      = m_matPreMissCount.load(std::memory_order_relaxed);
    cur.matInserts      = m_surfaceMaterialCache.getInsertCount();
    cur.matExtInserts   = m_surfaceMaterialExtensionCache.getInsertCount();
    cur.matClears       = m_surfaceMaterialCache.getClearCount();
    cur.samplerInserts  = m_samplerCache.getInsertCount();
    cur.texInserts      = textureManager.getCacheInsertCount();
    cur.texFrees        = textureManager.getCacheFreeCount();
    cur.texClears       = textureManager.getCacheClearCount();
    cur.bufInserts      = m_bufferCache.getInsertCount();
    cur.bufRetires      = m_bufferCache.getRetireCount();
    cur.bufFrees        = m_bufferCache.getFreeCount();
    cur.bufRevives      = m_bufferCache.getReviveCount();
    cur.imgStamps       = g_newGameImageHashStamps.load(std::memory_order_relaxed);
    cur.mtQueued        = RtxTextureManager::getManagedQueuedCount();
    cur.mtDemoteReq     = RtxTextureManager::getManagedDemoteRequestCount();
    cur.mtVidMem        = RtxTextureManager::getManagedVidMemCount();
    cur.mtViewSwaps     = RtxTextureManager::getManagedMipViewSwapCount();
    cur.mtFailed        = RtxTextureManager::getManagedFailedCount();
    cur.valid           = true;

    // NV-DXVK [perf] slice 0 (2026-09-12): ONE LINE PER SECOND. This is not the
    // fixed-stride sampler trap 9 warns about -- that trap SAMPLED one frame in
    // N. Here every delta is cur - (sample at the last emit), i.e. the exact SUM
    // over every frame of the window, the per-frame table stats (bl*, *ReDummied)
    // are summed frame by frame, and worst{} carries the single frame with the
    // largest matNew / texNew, so a one-frame dropout still reads non-zero.
    struct ChurnWin {
      std::chrono::steady_clock::time_point start {};
      uint32_t frames = 0;
      uint64_t prevFrameMat = 0, prevFrameTex = 0;
      uint64_t blChg = 0, blDrop = 0, blRecov = 0, blGrew = 0, bufReDummied = 0, texReDummied = 0;
      uint64_t worstMat = 0, worstTex = 0;
      uint32_t worstMatFrame = 0, worstTexFrame = 0;
    };
    static ChurnWin s_cw;  // CS thread only
    const auto cwNow = std::chrono::steady_clock::now();

    // First gameplay frame establishes the baseline. Emitting a delta against a
    // zeroed sample would report the entire load-in as one frame of churn.
    if (!m_prevChurn.valid) {
      m_prevChurn = cur;
      s_cw = ChurnWin {};
      s_cw.start = cwNow;
      s_cw.prevFrameMat = cur.matInserts;
      s_cw.prevFrameTex = cur.texInserts;
      return;
    }

    const MaterialChurnSample& p = m_prevChurn;
    const auto d = [](uint64_t now, uint64_t before) { return now - before; };

    const BindlessResourceManager::TextureTableStats& bl =
      m_bindlessResourceManager.getTextureTableStats();

    // NV-DXVK [BindlessTail]: per-table lengths. The buffer table is the one
    // the shader indexes with Surface.positionBufferIndex / indexBufferIndex,
    // so its shrink is what opens the undefined-slot window; the texture one
    // is carried alongside only so the two can be told apart in the same line.
    const BindlessResourceManager::TableStats& bufTable =
      m_bindlessResourceManager.getTableStats(BindlessResourceManager::Table::Buffers);
    const BindlessResourceManager::TableStats& texTable =
      m_bindlessResourceManager.getTableStats(BindlessResourceManager::Table::Textures);

    // NV-DXVK [Perf.Report]: THE hygiene gate (map section 6). matNew nonzero in
    // steady state means material identities are being minted for a scene that is
    // not changing, and every timing number in the report is then incomparable to
    // any other capture -- so the report prints a loud banner on it rather than
    // letting a reader assume the table is clean.
    // Per FRAME, as before -- the report's hygiene gate is not windowed.
    const uint64_t frameMatNew = d(cur.matInserts, s_cw.prevFrameMat);
    const uint64_t frameTexNew = d(cur.texInserts, s_cw.prevFrameTex);
    s_cw.prevFrameMat = cur.matInserts;
    s_cw.prevFrameTex = cur.texInserts;
    perfreport::publish(perfreport::Slot::HygMatNew, double(frameMatNew));
    perfreport::publish(perfreport::Slot::HygMatTotal,
      double(m_surfaceMaterialCache.getTotalCount()));

    s_cw.frames += 1u;
    s_cw.blChg += bl.changed;
    s_cw.blDrop += bl.dropped;
    s_cw.blRecov += bl.recovered;
    s_cw.blGrew += bl.grew;
    s_cw.bufReDummied += bufTable.reDummied;
    s_cw.texReDummied += texTable.reDummied;
    if (frameMatNew > s_cw.worstMat) { s_cw.worstMat = frameMatNew; s_cw.worstMatFrame = fid; }
    if (frameTexNew > s_cw.worstTex) { s_cw.worstTex = frameTexNew; s_cw.worstTexFrame = fid; }
    if (cwNow - s_cw.start < std::chrono::seconds(1)) {
      return;
    }

    Logger::info(str::format(
      "[MatChurn] f=", fid,
      " frames=", s_cw.frames,
      " worst{matNew=", s_cw.worstMat, "@", s_cw.worstMatFrame,
      " texNew=", s_cw.worstTex, "@", s_cw.worstTexFrame, "}",
      // Materials. matNew is the headline: a nonzero steady-state value means
      // material identities are being minted for a scene that is not changing.
      " matLookup=", d(cur.matLookups, p.matLookups),
      " matBuild=", d(cur.matPreMiss, p.matPreMiss),
      " matNew=", d(cur.matInserts, p.matInserts),
      " matExtNew=", d(cur.matExtInserts, p.matExtInserts),
      // matClear separates innocent re-creation (SceneManager::clear() wiped the
      // cache, so EVERY material must be rebuilt) from real identity churn. A
      // matNew spike on a frame with matClear=1 is a scene reset, not the bug.
      " matClear=", d(cur.matClears, p.matClears),
      " matTotal=", m_surfaceMaterialCache.getTotalCount(),
      " matActive=", m_surfaceMaterialCache.getActiveCount(),
      " sampNew=", d(cur.samplerInserts, p.samplerInserts),
      // Textures. texNew/texFree are bindless slot lifetime; imgNew is the
      // producer - a game DxvkImage the material path had never seen.
      " | texNew=", d(cur.texInserts, p.texInserts),
      " texFree=", d(cur.texFrees, p.texFrees),
      " texClear=", d(cur.texClears, p.texClears),
      " texTotal=", textureManager.getCacheTotalCount(),
      " texActive=", textureManager.getCacheActiveCount(),
      " imgNew=", d(cur.imgStamps, p.imgStamps),
      // Replacement-asset streaming. All zero in a mod-less run, which is the
      // point: it rules the ManagedTexture path out instead of assuming it.
      " | mtQueue=", d(cur.mtQueued, p.mtQueued),
      " mtDemote=", d(cur.mtDemoteReq, p.mtDemoteReq),
      " mtVid=", d(cur.mtVidMem, p.mtVidMem),
      " mtSwap=", d(cur.mtViewSwaps, p.mtViewSwaps),
      " mtFail=", d(cur.mtFailed, p.mtFailed),
      // Bindless texture table, as actually written this frame.
      " | blSlots=", bl.slots,
      " blChg=", s_cw.blChg,
      " blDrop=", s_cw.blDrop,
      " blRecov=", s_cw.blRecov,
      " blGrew=", s_cw.blGrew,
      // NV-DXVK [BindlessTail]: the BUFFER table, which is the one the
      // device-loss chain runs through and the one nothing was measuring.
      // blSlots above is the TEXTURE table, and in TF2 that only ever grows
      // (blDrop=0 every frame of the 23:57 device loss), so it cannot see the
      // shrink that leaves stale descriptors behind a shrinking count.
      //
      // Read it as: bufReDummied > 0 on a frame means the buffer table SHRANK,
      // and every slot in that window was, before this fix, still serving the
      // previous cycle's descriptor to any out-of-range index. Join those
      // frames against [ReapJoin] live= and [TlasRealloc] to see the scene
      // collapse that produced them.
      //
      // NV-DXVK [stable buffer identity]: bufReDummied should now be rare rather
      // than hundreds a frame. The table no longer collapses and rebuilds every
      // frame, so it only shrinks when the reclaim sweep actually hands slots
      // back, which is what bufFreed counts.
      " | bufSlots=", bufTable.live,
      " bufPeak=", bufTable.peakLive,
      " bufReDummied=", s_cw.bufReDummied,
      // NV-DXVK [stable buffer identity]: the identity side of the same table.
      // bufLive is how many slots hold a buffer, bufRetired how many of those
      // their owner has released and the sweep has not yet been able to free.
      // The four deltas are per-window; in a settled scene bufNew is the one
      // that must be flat, because a slot that keeps being reissued is exactly
      // the instability this replaced.
      " | bufLive=", m_bufferCache.getActiveCount(),
      " bufTotal=", m_bufferCache.getTotalCount(),
      " bufRetired=", m_bufferCache.getRetiredCount(),
      " bufSpare=", m_bufferCache.getFreeSlotCount(),
      " bufNew=", d(cur.bufInserts, p.bufInserts),
      " bufRetire=", d(cur.bufRetires, p.bufRetires),
      " bufFreed=", d(cur.bufFrees, p.bufFrees),
      " bufRevived=", d(cur.bufRevives, p.bufRevives),
      " texTableSlots=", texTable.live,
      " texTablePeak=", texTable.peakLive,
      " texReDummied=", s_cw.texReDummied));

    m_prevChurn = cur;
    const uint64_t keepMat = s_cw.prevFrameMat, keepTex = s_cw.prevFrameTex;
    s_cw = ChurnWin {};
    s_cw.start = cwNow;
    s_cw.prevFrameMat = keepMat;
    s_cw.prevFrameTex = keepTex;
  }

  // NV-DXVK [GpuScene] slice 8: one line per second under rtx.gpuScene.logStats.
  // Per-frame averages for the steady quantities (kept/chg/up/full/regions),
  // window totals for the events (new/moved/freed/...). The verify totals are
  // cumulative and are the gate: struct= and rbFail= must read 0.
  void SceneManager::logGpuSceneStats() {
    if (!RtxOptions::GpuScene::logStats()) {
      return;
    }
    static auto s_last = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    if (now - s_last < std::chrono::seconds(1)) {
      return;
    }
    s_last = now;

    const SurfaceSlotTable& slots = m_accelManager.getSurfaceSlots();
    const SurfaceSlotTable::Stats& ss = slots.stats();
    const DeltaUploadTable::Stats& sd = m_accelManager.getSurfaceDelta().stats();
    const DeltaUploadTable::Stats& td = m_accelManager.getTransformDelta().stats();
    const DeltaUploadTable::Stats& md = m_surfaceMaterialDelta.stats();
    const DeltaUploadTable::Stats& ed = m_surfaceMaterialExtensionDelta.stats();
    const DeltaUploadTable::Stats& vd = m_volumeMaterialDelta.stats();
    const AccelManager::GpuSceneVerify& vfy = m_accelManager.getGpuSceneVerify();
    const AccelManager::MergedBlasStats& mb = m_accelManager.getMergedBlasStats();
    const DeltaUploadTable::Stats& id = m_accelManager.getInstanceDelta().stats();
    const AccelManager::TlasRefitStats& tr = m_accelManager.getTlasRefitStats();
    const AccelManager::SurfacePackStats& sp = m_accelManager.getSurfacePackStats();

    auto perFrame = [](uint64_t v, uint32_t frames) -> uint64_t {
      return frames != 0u ? v / frames : 0u;
    };
    auto table = [&perFrame](const char* tag, const DeltaUploadTable::Stats& s) -> std::string {
      return str::format(" ", tag, "{chg=", perFrame(s.changed, s.frames),
                         "/", perFrame(s.elements, s.frames),
                         " up=", perFrame(s.uploadBytes, s.frames),
                         " full=", perFrame(s.fullBytes, s.frames),
                         " rgn=", perFrame(s.regions, s.frames),
                         " new=", s.replaced, "}");
    };

    const uint32_t rb = sd.verifyReadbacks + td.verifyReadbacks + md.verifyReadbacks + id.verifyReadbacks;
    const uint32_t rbFail = sd.verifyFail + td.verifyFail + md.verifyFail + id.verifyFail;
    Logger::warn(str::format(
      "[GpuScene] f=", m_device->getCurrentFrameId(),
      " slots{live=", slots.liveSlots(), " hw=", slots.highWater(), " runs=", slots.runCount(), "}",
      " runs{kept=", perFrame(ss.kept, sd.frames), " new=", ss.created, " moved=", ss.moved,
      " resized=", ss.resized, " freed=", ss.freed, " rekey=", ss.rekeyed,
      " overflow=", ss.overflow, " compact=", ss.compactions, "}",
      table("surf", sd),
      // Slice 8b: pred = slots proven unchanged, kept = not packed. Under
      // verify kept is 0 and every frame is scored; fail and rows are
      // CUMULATIVE and must read 0 across a sweep before verify goes off.
      " pack{pred=", perFrame(sp.predicted, sp.frames), " kept=", perFrame(sd.kept, sd.frames),
      " scored=", sp.scored, " fail=", sp.skipFail,
      " rows=0x", std::hex, sp.failRows, std::dec, " q=", (sp.quarantined ? 1 : 0), "}",
      table("mat", md),
      " matPack{pred=", perFrame(m_matPack.predicted, md.frames), " kept=", perFrame(m_matPack.kept, md.frames),
      " fail=", m_matPack.skipFail, " q=", (m_matPack.quarantined ? 1 : 0), "}",
      table("xform", td), table("ext", ed), table("vol", vd),
      table("inst", id),
      " tlas{refit=", tr.refit, " build=", tr.build,
      " why{cadence=", tr.whyCadence, " topo=", tr.whyTopology, " realloc=", tr.whyRealloc, "}}",
      " bktBlas{n=", perFrame(mb.buckets, mb.frames), " pin=", perFrame(mb.pinHit, mb.frames),
      " szHit=", perFrame(mb.sizeHit, mb.frames), " skip=", perFrame(mb.skip, mb.frames),
      " upd=", perFrame(mb.update, mb.frames), " build=", perFrame(mb.build, mb.frames),
      " new=", mb.created, "}",
      // Window totals, except the triangles, which are per frame.
      // same ~ build: the micromap builds repeat themselves and can be skipped. same ~ 0: they are real work.
      " ommBlas{build=", mb.ommBuild, " same=", mb.ommSame, " rebound=", mb.ommRebound,
      " tris=", perFrame(mb.buildTris, mb.frames), " sameTris=", perFrame(mb.ommSameTris, mb.frames), "}",
      " verify{on=", (RtxOptions::GpuScene::verify() ? 1 : 0),
      " struct=", vfy.structFail, " dbl=", vfy.doubleClaim,
      " tlasRefs=", perFrame(vfy.tlasRefs, vfy.frames), " pi=", perFrame(vfy.piRanges, vfy.frames),
      " rb=", rb, " rbFail=", rbFail, "}",
      "  <- held scene: surf up << full, runs{new moved}~0, bktBlas{pin=szHit=n new=0}; struct=0 and rbFail=0 before verify goes off"));

    m_accelManager.resetGpuSceneStats();
    m_matPack.predicted = 0u;
    m_matPack.kept = 0u;
    m_surfaceMaterialDelta.resetStats();
    m_surfaceMaterialExtensionDelta.resetStats();
    m_volumeMaterialDelta.resetStats();
  }

  void SceneManager::prepareSceneResources() {
    if (m_gpuResidentScene != nullptr) {
      gpuResidentScenePrepareResources(*m_gpuResidentScene, *this);
    }
  }

  void SceneManager::prepareSceneData(Rc<RtxContext> ctx, DxvkBarrierSet& execBarriers) {
    ScopedGpuProfileZone(ctx, "Build Scene");

    // Before anything below reads the meshes.
    m_device->getCommon()->metaGeometryUtils().flushInterleave(ctx);

    if (m_gpuResidentScene != nullptr) {
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Graph Overrides");
        m_graphManager.applySceneOverrides(ctx);
      }
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Bindless Resources");
        auto& textureManager = m_device->getCommon()->getTextureManager();
        if (m_bindlessResourceManager.prepareSceneData(
              ctx, textureManager.getTextureTable(), getBufferTable(),
              m_bufferCache.getUpdatedSlots(), getSamplerTable())) {
          m_bufferCache.clearUpdatedSlots();
        }
      }
      {
        ScopedCpuProfileZoneN("GPU Resident Scene Light Buffers");
        // Erases removed retained lights and releases the light debug UI lock.
        m_lightManager.garbageCollection(getCamera());
        m_lightManager.packLights(m_cameraManager);
        m_lightManager.uploadLights(ctx);
      }
      gpuResidentScenePrepare(*m_gpuResidentScene, ctx, execBarriers);
      return;
    }

    // [Perf.PrepScene] CPU wall-time sub-split. prepareSceneData is the frame's
    // single biggest cost (~99.9% of entry_tailToBranch, 18-42 ms); split it to
    // find the leaf. Per-frame values, logged every 10 frames at offset (==5),
    // which dodges the %30==0 [SpawnGeomDiag] census (multiples of 30 are
    // %10==0) so its cost doesn't pollute a bucket. Gated on
    // rtx.logPrepSceneSplit, NOT rtx.logSurfaceCoverage — see the emit site.
    // The timestamps themselves are unconditional: nine steady_clock::now()
    // calls at ~41 ns is ~0.4 us against an 18-42 ms stage, and taking them
    // always means the gate can be flipped at runtime with no rebuild.
    auto tPs = std::chrono::steady_clock::now();
    int64_t ps_gc = 0, ps_setup1 = 0, ps_instSetup = 0,
            ps_merge = 0, ps_accel = 0, ps_light = 0,
            ps_surfMat = 0, ps_cull = 0, ps_tlas = 0, ps_tail = 0;
    auto markPs = [&tPs](int64_t& sink) {
      const auto now = std::chrono::steady_clock::now();
      sink = std::chrono::duration_cast<std::chrono::microseconds>(now - tPs).count();
      tPs = now;
    };

    // NV-DXVK [perf]: [Perf.Alloc] allocation/lock-stall probe (dxvk_alloc_probe.h).
    // Armed and zeroed here, read at the emit site at the bottom of this
    // function, so the window is EXACTLY prepareSceneData — the same span the
    // ps_* buckets cover. That is deliberate: the question this answers is
    // "when merge/upload/dynBlas spikes, was it blocked in the allocator?", and
    // a window that matched the whole frame would mix in allocations made
    // during dispatch and present and make the correlation unreadable.
    // Allocations outside this function are simply not counted.
    allocProbe::g_enabled.store(RtxOptions::logPrepSceneSplit(), std::memory_order_relaxed);
    allocProbe::resetAll();

    // NV-DXVK [perf]: [Perf.Stall] blocked-vs-busy sample. Only taken on the
    // frames that actually emit, because QueryThreadCycleTime costs ~0.44 us per
    // call — negligible twice a frame, which is why it works here and was
    // refuted for per-draw buckets. Same window as [Perf.Alloc] and the ps_*
    // buckets: entry to emit of this function.
    const bool psStallSample = RtxOptions::logPrepSceneSplit()
                            && (m_device->getCurrentFrameId() % 10u) == 5u;
    cpuStall::Sample psStall0;
    if (psStallSample) {
      psStall0 = cpuStall::take();
    }

  #ifdef REMIX_DEVELOPMENT
    if (m_device->getCurrentFrameId() == RtxOptions::dumpAllInstancesOnFrame()) {
      // Print all RtInstances for debugging
      printAllRtInstances();
    }
  #endif


    // NV-DXVK [Perf.Gc] I4: garbageCollection() is NO LONGER CALLED HERE. It
    // runs at the end of RtxContext::injectRTX, after this frame's ray tracing
    // has been submitted, so the GPU is not left waiting on it -- see the note
    // at that call. ps_gc now reads ~0; the collection's own cost is [Perf.Gc].

    // Correct instance identification within clusters of interchangeable
    // instances now that every draw call for the frame has been submitted.
    m_drawCallTracker.repairClusteredInstanceHistory(m_device->getCurrentFrameId());
    markPs(ps_gc);

    // Re-register buffers, textures, and materials for anti-culled instances.
    // These instances survived GC but the game didn't submit draw calls for them
    // this frame, so their per-frame table indices (buffer cache, material cache)
    // are stale. Without this, they would render with wrong geometry or textures.
    {
      const uint32_t currentFrameId = m_device->getCurrentFrameId();
      for (auto& ri : m_drawCallTracker.getReplacementInstances()) {
        if (ri->frameLastSeen == currentFrameId) {
          continue;
        }
        for (auto& prim : ri->prims) {
          RtInstance* instance = prim.getInstance();
          if (instance != nullptr) {
            preserveInstance(*instance);
          }
        }
      }
    }

    // [Perf.PrepScene] setup1{}: preserve walk / bindless tables / the rest.
    // setup1 went 140 -> 1,300-4,400 us across the 2026-12-19 alt-tab.
    const auto tSu1Preserve = std::chrono::steady_clock::now();

    m_graphManager.applySceneOverrides(ctx);

    m_terrainBaker->prepareSceneData(ctx);
    m_device->getCommon()->metaWaterSim().prepareSceneData(ctx.ptr());
    const auto tSu1Bindless = std::chrono::steady_clock::now();

    auto& textureManager = m_device->getCommon()->getTextureManager();
    if (m_bindlessResourceManager.prepareSceneData(
          ctx, textureManager.getTextureTable(), getBufferTable(),
          m_bufferCache.getUpdatedSlots(), getSamplerTable())) {
      m_bufferCache.clearUpdatedSlots();
    }
    const auto tSu1End = std::chrono::steady_clock::now();
    const int64_t ps_su1Preserve = std::chrono::duration_cast<std::chrono::microseconds>(tSu1Preserve - tPs).count();
    const int64_t ps_su1Bindless = std::chrono::duration_cast<std::chrono::microseconds>(tSu1End - tSu1Bindless).count();

    // NV-DXVK [MatChurn]: emitted here because everything it reports is now
    // final for this frame - all of this frame's draws have resolved their
    // materials and textures, garbageCollection has run, and the bindless table
    // has just been rebuilt, so blChg/blDrop describe the descriptors the ray
    // tracer is about to sample from.
    logMaterialChurn();

    markPs(ps_setup1);


    // If there are no instances, we should do nothing!
    if (m_instanceManager.getActiveCount() == 0) {
      m_device->getCommon()->capturer()->reportPendingCaptureBlocked("there are no active instances in the scene");

      // Clear the ray portal data before the next frame
      m_rayPortalManager.clear();

      // No TLAS build tracks the pooled BLASes this frame, so track them here before they are released.
      m_accelManager.trackBlases(ctx);
      // Cached BLASes are released in the merge but if there are no instances then the merge won't be run
      m_accelManager.clear(ctx.ptr());
      m_lightManager.garbageCollection(getCamera());
      return;
    }

    m_rayPortalManager.prepareSceneData(ctx);
    // Note: only main camera needs to be teleportation corrected as only that one is used for ray tracing & denoising
    m_rayPortalManager.fixCameraInBetweenPortals(m_cameraManager.getCamera(CameraType::Main));
    m_rayPortalManager.fixCameraInBetweenPortals(m_cameraManager.getCamera(CameraType::ViewModel));
    m_rayPortalManager.createVirtualCameras(m_cameraManager);
    const bool didTeleport = m_rayPortalManager.detectTeleportationAndCorrectCameraHistory(
      m_cameraManager.getCamera(CameraType::Main),
      m_cameraManager.isCameraValid(CameraType::ViewModel) ? &m_cameraManager.getCamera(CameraType::ViewModel) : nullptr);

    {
      const uint32_t previousStartInMediumMaterialIndexInCache = m_lastResolvedStartInMediumMaterialIndexInCache;
      std::optional<MaterialData> pendingStartInMediumMaterial;
      uint32_t persistentStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
      bool clearStartInMediumMaterial = false;
      {
        std::lock_guard lock { m_startInMediumMaterialMutex };
        clearStartInMediumMaterial = m_pendingClearStartInMediumMaterial;
        m_pendingClearStartInMediumMaterial = false;
        if (m_pendingStartInMediumMaterial.has_value()) {
          pendingStartInMediumMaterial = std::move(m_pendingStartInMediumMaterial);
          m_pendingStartInMediumMaterial.reset();
        }
      }

      if (clearStartInMediumMaterial) {
        m_persistentStartInMediumMaterial.reset();
      }

      if (pendingStartInMediumMaterial.has_value()) {
        m_persistentStartInMediumMaterial = std::move(pendingStartInMediumMaterial);
      }

      if (m_persistentStartInMediumMaterial.has_value()) {
        assert(m_persistentStartInMediumMaterial->getType() == MaterialDataType::Translucent);
        const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
        const auto surfaceMaterial = RtSurfaceMaterial(
          createTranslucentSurfaceMaterial(m_persistentStartInMediumMaterial->getTranslucentMaterialData(), samplerIndex, true));
        persistentStartInMediumMaterialIndexInCache = m_surfaceMaterialCache.track(surfaceMaterial);
      }

      m_startInMediumMaterialIndex_inCache = m_externalStartInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex
        ? m_externalStartInMediumMaterialIndex_inCache
        : persistentStartInMediumMaterialIndexInCache != kInvalidMaterialCacheIndex
          ? persistentStartInMediumMaterialIndexInCache
          : m_fogStartInMediumMaterialIndex_inCache;

      if (m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex &&
          m_startInMediumMaterialIndex_inCache >= m_surfaceMaterialCache.getObjectTable().size()) {
        Logger::debug(str::format(
          "[RTX] Ignoring stale camera medium material cache index ", m_startInMediumMaterialIndex_inCache,
          " on frame ", m_device->getCurrentFrameId(),
          "; surfaceMaterialCacheSize=", m_surfaceMaterialCache.getObjectTable().size()));
        m_startInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
      }

      if (m_startInMediumMaterialIndex_inCache != previousStartInMediumMaterialIndexInCache) {
        Logger::debug(str::format(
          "[RTX] View history invalidated due to camera medium change on frame ", m_device->getCurrentFrameId(),
          ": previousStartInMediumInCache=", previousStartInMediumMaterialIndexInCache,
          ", currentStartInMediumInCache=", m_startInMediumMaterialIndex_inCache,
          ", cleared=", clearStartInMediumMaterial ? "true" : "false",
          ", pendingSet=", pendingStartInMediumMaterial.has_value() ? "true" : "false"));
        m_cameraManager.getMainCamera().invalidateViewHistory(m_device->getCurrentFrameId());
      }
      m_lastResolvedStartInMediumMaterialIndexInCache = m_startInMediumMaterialIndex_inCache;
    }

    // The water that sludge opens into is a translucent material of its own, uploaded after the camera medium.
    m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;
    if (RtxWaterSim::Sludge::enable()) {
      const TranslucentMaterialData sludgeWater {
        {},
        {},
        {},
        RtxWaterSim::Sludge::kWaterRefractiveIndex,
        RtxWaterSim::Sludge::waterTransmittance(),
        RtxWaterSim::Sludge::waterMeasurementDistanceMeters() * RtxOptions::getMeterToWorldUnitScale(),
        false, // EnableEmission
        0.f, // EmissiveIntensity
        Vector3(0.f), // EmissiveColorConstant
        0, // SpriteSheetRows
        0, // SpriteSheetCols
        0, // SpriteSheetFPS
        false, // EnableThinWalled
        0.001f, // ThinWallThickness
        false, // EnableDiffuseLayer
        lss::Mdl::Filter::Linear,
        lss::Mdl::WrapMode::Repeat, // U
        lss::Mdl::WrapMode::Repeat, // V
        0.f, // TextureScrollRate
        0.f, // TextureScrollAngle
        Vector2(1.f), // TextureScale
        Vector2(0.f), // TextureOffset
        0.f, // TextureRotation
      };
      const auto samplerIndex = trackSampler(getOrCreateExternalSampler());
      m_sludgeWaterMaterialIndex_inCache = m_surfaceMaterialCache.track(
        RtSurfaceMaterial(createTranslucentSurfaceMaterial(sludgeWater, samplerIndex, true)));
    }

    if (m_cameraManager.isCameraCutThisFrame()) {
      // Ignore camera cut events on teleportation so we don't flush the caches
      if (!didTeleport) {
        Logger::info(str::format("Camera cut detected on frame ", m_device->getCurrentFrameId()));
        m_enqueueDelayedClear = true;
      }
    }

    // Initialize/remove opacity micromap manager
    if (RtxOptions::getEnableOpacityMicromap()) {
      if (!m_opacityMicromapManager.get() || 
          // Reset the manager on camera cuts
          m_enqueueDelayedClear) {
        if (m_opacityMicromapManager.get())
          m_instanceManager.removeEventHandler(m_opacityMicromapManager.get());

        m_opacityMicromapManager = std::make_unique<OpacityMicromapManager>(m_device);
        m_instanceManager.addEventHandler(m_opacityMicromapManager->getInstanceEventHandler());
        // Seed candidates with instances that were added before the event handler was registered
        m_opacityMicromapManager->seedCandidates(m_instanceManager.getInstanceTable());
        Logger::info("[RTX] Opacity Micromap: enabled");
      }
    } else if (m_opacityMicromapManager.get()) {
      invalidateOpacityMicromapBindings();
      m_instanceManager.removeEventHandler(m_opacityMicromapManager.get());
      m_opacityMicromapManager = nullptr;
      Logger::info("[RTX] Opacity Micromap: disabled");
    }

    RtxParticleSystemManager& particles = m_device->getCommon()->metaParticleSystem();
    particles.simulate(ctx.ptr());
    m_device->getCommon()->metaWaterSim().update(ctx.ptr());

    m_instanceManager.findPortalForVirtualInstances(m_cameraManager, m_rayPortalManager);
    m_instanceManager.createViewModelInstances(ctx, m_cameraManager, m_rayPortalManager);
    m_instanceManager.createPlayerModelVirtualInstances(ctx, m_cameraManager, m_rayPortalManager);

    markPs(ps_instSetup);
    // The lights and what is traced know nothing of each other. The camera has its final place by now.
    m_lightManager.unlockForUi();
    jobs::Counter lights;
    jobs::run("lights.pack", jobs::Priority::RenderPath, [this] {
      m_lightManager.garbageCollection(getCamera());
      m_lightManager.dynamicLightMatching();
      m_lightManager.packLights(m_cameraManager);
    }, lights);
    m_accelManager.mergeInstancesIntoBlas(ctx, execBarriers, textureManager.getTextureTable(), m_cameraManager, m_instanceManager, m_opacityMicromapManager.get());
    markPs(ps_merge);

    // Call on the other managers to prepare their GPU data for the current scene.
    //
    // NV-DXVK [perf]: these two used to share one `accelLight` bucket, which read
    // as "4.9 ms/frame on a light stage" on a map whose light table is empty
    // ([EngineLights.census] resident=0 active=0) and sent one investigation
    // looking for phantom light work. The bucket was a portmanteau of two
    // different managers. Split so the accel half and the light half are never
    // again attributed to each other.
    m_accelManager.prepareSceneData(ctx, execBarriers, m_instanceManager);
    markPs(ps_accel);
    jobs::flush(lights);
    m_lightManager.uploadLights(ctx);
    markPs(ps_light);

    // PointInstancer duplicate material entries are unused because their copied
    // surfaces reference the template material slot.
    //
    // When the scene is unchanged (fast-skip path in mergeInstancesIntoBlas),
    // the surface order and material data are normally identical to last frame.
    // Baked terrain materials are updated independently of acceleration-structure
    // scene generation, so keep their surface-material upload live.
    // NV-DXVK [GpuScene] slice 8: the surface-material table, indexed by the
    // same persistent slots as the surface table, packed into its delta mirror
    // every frame; only slots whose bytes changed are sent.
    //
    // The gate that used to guard this (!wasSceneUnchangedThisFrame ||
    // terrain baking || start-in-medium or sludge water change) is gone:
    // wasSceneUnchanged is hard-false in this fork, so the gate was always open
    // and the table was re-packed into a fresh heap vector and uploaded whole
    // every frame. The delta compare now IS the change test, and it covers
    // terrain-baked, start-in-medium and sludge water changes by construction
    // because it compares bytes.
    {
      DxvkBufferCreateInfo matInfo;
      // NV-DXVK [GpuScene]: TRANSFER_SRC so rtx.gpuScene.verify can read it back.
      matInfo.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
        | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
        | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      matInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR
        | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
      matInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT;

      if (m_surfaceMaterialCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateSurfaceMaterials");
        // Note: We duplicate the materials in the buffer so we don't have to do pointer chasing on the GPU
        const uint32_t surfaceCount = m_accelManager.getSurfaceCount();
        // The materials that no surface references follow the surfaces' own: camera medium, then sludge water.
        const bool hasStartInMedium = m_startInMediumMaterialIndex_inCache != kInvalidMaterialCacheIndex;
        const bool hasSludgeWater = m_sludgeWaterMaterialIndex_inCache != kInvalidMaterialCacheIndex;
        const uint32_t entries = surfaceCount + (hasStartInMedium ? 1u : 0u) + (hasSludgeWater ? 1u : 0u);

        matInfo.size = align(size_t(entries) * kSurfaceMaterialGPUSize, kBufferAlignment);
        // Hidden emitters can populate the material cache before any particle surfaces exist.
        if (matInfo.size > 0 && (m_surfaceMaterialBuffer == nullptr || matInfo.size > m_surfaceMaterialBuffer->info().size)) {
          m_surfaceMaterialBuffer = m_device->createBuffer(matInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Surface Material Buffer");
          m_surfaceMaterialBufferReplaced = true;
        }

        m_surfaceMaterialDelta.beginFrame(entries, m_surfaceMaterialBufferReplaced);
        m_surfaceMaterialBufferReplaced = false;

        const auto& ordered = m_accelManager.getOrderedInstances();
        const auto& materialTable = m_surfaceMaterialCache.getObjectTable();

        // NV-DXVK [GpuScene] slice 8b: THE CHANGED-SLOT PREDICTOR, material
        // half. A slot's bytes are RtSurfaceMaterial::writeGPUData(entry, slot)
        // where the entry is materialTable[surfaceMaterialIndex]. The entry's
        // content is fixed while its cache generation is (track/free/clear
        // move it), the slot index is the loop index, and the only other
        // inputs are the five global hacks rtx_materials.h reads -- folded into
        // one epoch here. Equal index + generation + epoch proves equal bytes,
        // whoever owns the slot, so no instance stamp is involved. In-place
        // writes through the cache's mutable accessors are the one thing the
        // generation cannot see, which is what the score is for.
        //
        // Same discipline as the surface table: scored every frame under
        // rtx.gpuScene.verify, kept otherwise with a full scored pack every
        // 64th frame, and any fail quarantines it for the session.
        uint64_t matEpoch = 0x9E3779B97F4A7C15ull;
        {
          const float g[5] = {
            dxvk::getEmissiveIntensity(), dxvk::getDisplacementFactor(),
            dxvk::getDisplacementInFactor(), dxvk::getDisplacementOutFactor(),
            dxvk::getEnableDiffuseLayerOverrideHack() ? 1.0f : 0.0f };
          matEpoch = XXH64(g, sizeof(g), matEpoch);
        }
        const bool matEpochSame = (matEpoch == m_matGlobalsEpoch);
        m_matGlobalsEpoch = matEpoch;
        const bool matVerifyOn = RtxOptions::GpuScene::verify();
        const bool matSample = ((++m_matPackFrame) % 64u) == 0u;
        const bool matPredictOn = !m_matPack.quarantined && matEpochSame;
        const bool matSkipArmed = matPredictOn && !matVerifyOn && !matSample;
        const bool matScoring = matPredictOn && (matVerifyOn || matSample);
        if (m_matSlotInputs.size() < surfaceCount) {
          m_matSlotInputs.resize(surfaceCount);
        }
        uint32_t matFail = 0u, matFirstFail = ~0u;

        for (uint32_t surfaceIndex = 0; surfaceIndex < surfaceCount; ++surfaceIndex) {
          const RtInstance* pInstance = ordered[surfaceIndex];
          if (pInstance == nullptr) {
            continue;  // hole
          }
          // PointInstancer duplicates (entries beyond the template) reference the
          // template material slot, so their own slots are never read.
          const auto& surf = pInstance->surface;
          if (surf.instancesToObject != nullptr &&
              surf.surfaceIndexOfFirstInstance != SIZE_MAX &&
              surfaceIndex > surf.surfaceIndexOfFirstInstance) {
            m_surfaceMaterialDelta.gpuOwned(surfaceIndex);
            continue;
          }
          assert(surf.surfaceMaterialIndex < materialTable.size());
          MaterialSlotInputs& in = m_matSlotInputs[surfaceIndex];
          const uint32_t matGen = m_surfaceMaterialCache.getGeneration(surf.surfaceMaterialIndex);
          const bool unchanged = matPredictOn
              && m_surfaceMaterialDelta.vouches(surfaceIndex)
              && in.matIndex == surf.surfaceMaterialIndex
              && in.matGen == matGen;
          if (unchanged) {
            ++m_matPack.predicted;
          }
          if (unchanged && matSkipArmed) {
            m_surfaceMaterialDelta.keep(surfaceIndex);
            ++m_matPack.kept;
            continue;
          }
          std::size_t dataOffset = 0;
          materialTable[surf.surfaceMaterialIndex].writeGPUData(m_surfaceMaterialDelta.scratch(), dataOffset, surfaceIndex);
          assert(dataOffset == kSurfaceMaterialGPUSize);
          if (unchanged && matScoring
              && std::memcmp(m_surfaceMaterialDelta.mirrorAt(surfaceIndex),
                             m_surfaceMaterialDelta.scratch(), kSurfaceMaterialGPUSize) != 0) {
            if (matFail == 0u) {
              matFirstFail = surfaceIndex;
            }
            ++matFail;
          }
          m_surfaceMaterialDelta.commit(surfaceIndex);
          in.matIndex = surf.surfaceMaterialIndex;
          in.matGen = matGen;
        }

        if (matFail != 0u) {
          m_matPack.skipFail += matFail;
          m_matPack.quarantined = true;
          Logger::warn(str::format(
            "[GpuScene] SKIP-FAIL table=material f=", m_device->getCurrentFrameId(),
            " slots=", matFail, "/", surfaceCount,
            " first{slot=", matFirstFail,
            " matIndex=", m_matSlotInputs[matFirstFail].matIndex, "}",
            " verify=", (matVerifyOn ? 1 : 0),
            "  <- a material entry changed in place without a cache generation; changed-slot"
            " packing is quarantined for the session"));
        }

        if (hasStartInMedium) {
          std::size_t dataOffset = 0;
          materialTable[m_startInMediumMaterialIndex_inCache].writeGPUData(m_surfaceMaterialDelta.scratch(), dataOffset, surfaceCount);
          m_surfaceMaterialDelta.commit(surfaceCount);
          m_startInMediumMaterialIndex = surfaceCount;
        } else {
          m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
        }

        if (hasSludgeWater) {
          const uint32_t sludgeWaterIndex = entries - 1u;
          std::size_t dataOffset = 0;
          materialTable[m_sludgeWaterMaterialIndex_inCache].writeGPUData(m_surfaceMaterialDelta.scratch(), dataOffset, sludgeWaterIndex);
          m_surfaceMaterialDelta.commit(sludgeWaterIndex);
          m_sludgeWaterMaterialIndex = sludgeWaterIndex;
        } else {
          m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
        }

        m_surfaceMaterialDelta.upload(ctx.ptr(), m_surfaceMaterialBuffer);

        if (RtxOptions::GpuScene::verify()) {
          const uint32_t vFrame = m_device->getCurrentFrameId();
          m_surfaceMaterialDelta.harvestVerify(vFrame);
          if ((vFrame % std::max(1u, RtxOptions::GpuScene::verifyInterval())) == 0u) {
            m_surfaceMaterialDelta.scheduleVerify(ctx.ptr(), m_device, m_surfaceMaterialBuffer, vFrame);
          }
        }
      } else {
        m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
        m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
      }
    }
    markPs(ps_surfMat);

    // GPU-driven PointInstancer culling: overwrites visible instance placeholders
    // in m_vkInstanceBuffer with proper transforms and masks, and copies per-instance
    // surface data from templates. Must run after prepareSceneData
    // (which uploads placeholders) and before buildTlas.
    m_accelManager.dispatchPointInstancerCulling(ctx, m_cameraManager);
    markPs(ps_cull);

    // Build the TLAS
    m_accelManager.buildTlas(ctx);
    markPs(ps_tlas);

    // NV-DXVK [GpuScene] slice 8: the extension and volume material tables.
    // These were rebuilt into a fresh heap vector and uploaded whole behind a
    // !wasSceneUnchangedThisFrame() gate that is always true in this fork (the
    // scene-generation fast path is disabled in mergeInstancesIntoBlas). Now
    // they are packed into their delta mirrors every frame and only the
    // material-cache slots whose bytes changed are sent.
    {
      DxvkBufferCreateInfo info;
      info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                 | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
      info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

      // Surface Material Extension Buffer
      if (m_surfaceMaterialExtensionCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateSurfaceMaterialExtensions");
        const uint32_t extCount = static_cast<uint32_t>(m_surfaceMaterialExtensionCache.getTotalCount());
        info.size = align(size_t(extCount) * kSurfaceMaterialGPUSize, kBufferAlignment);
        if (m_surfaceMaterialExtensionBuffer == nullptr || info.size > m_surfaceMaterialExtensionBuffer->info().size) {
          m_surfaceMaterialExtensionBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Surface Material Extension Buffer");
          m_surfaceMaterialExtensionBufferReplaced = true;
        }

        m_surfaceMaterialExtensionDelta.beginFrame(extCount, m_surfaceMaterialExtensionBufferReplaced);
        m_surfaceMaterialExtensionBufferReplaced = false;
        uint32_t surfaceIndex = 0;
        for (auto&& surfaceMaterialExtension : m_surfaceMaterialExtensionCache.getObjectTable()) {
          if (surfaceIndex >= extCount) {
            break;
          }
          std::size_t dataOffset = 0;
          surfaceMaterialExtension.writeGPUData(m_surfaceMaterialExtensionDelta.scratch(), dataOffset, surfaceIndex);
          assert(dataOffset == kSurfaceMaterialGPUSize);
          m_surfaceMaterialExtensionDelta.commit(surfaceIndex);
          surfaceIndex++;
        }
        m_surfaceMaterialExtensionDelta.upload(ctx.ptr(), m_surfaceMaterialExtensionBuffer);
      }

      // Volume Material buffer
      if (m_volumeMaterialCache.getTotalCount() > 0) {
        ScopedGpuProfileZone(ctx, "updateVolumeMaterials");
        const uint32_t volCount = static_cast<uint32_t>(m_volumeMaterialCache.getTotalCount());
        info.size = align(size_t(volCount) * kVolumeMaterialGPUSize, kBufferAlignment);
        if (m_volumeMaterialBuffer == nullptr || info.size > m_volumeMaterialBuffer->info().size) {
          m_volumeMaterialBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Volume Material Buffer");
          m_volumeMaterialBufferReplaced = true;
        }

        m_volumeMaterialDelta.beginFrame(volCount, m_volumeMaterialBufferReplaced);
        m_volumeMaterialBufferReplaced = false;
        uint32_t volIndex = 0;
        for (auto&& volumeMaterial : m_volumeMaterialCache.getObjectTable()) {
          if (volIndex >= volCount) {
            break;
          }
          std::size_t dataOffset = 0;
          volumeMaterial.writeGPUData(m_volumeMaterialDelta.scratch(), dataOffset);
          assert(dataOffset == kVolumeMaterialGPUSize);
          m_volumeMaterialDelta.commit(volIndex);
          volIndex++;
        }
        m_volumeMaterialDelta.upload(ctx.ptr(), m_volumeMaterialBuffer);
      }
    }

    logGpuSceneStats();

    ctx->emitMemoryBarrier(0,
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR,
      VK_ACCESS_SHADER_READ_BIT);

    // Update stats
    m_device->statCounters().setCtr(DxvkStatCounter::RtxBlasCount, AccelManager::getBlasCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxBufferCount, m_bufferCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxTextureCount, textureManager.getTextureTable().size());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxReplacementTextureCount, textureManager.getActiveReplacementTextures());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxInstanceCount, m_instanceManager.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSurfaceMaterialCount, m_surfaceMaterialCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSurfaceMaterialExtensionCount, m_surfaceMaterialExtensionCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxVolumeMaterialCount, m_volumeMaterialCache.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxLightCount, m_lightManager.getActiveCount());
    m_device->statCounters().setCtr(DxvkStatCounter::RtxSamplers, m_samplerCache.getActiveCount());

    m_device->getCommon()->capturer()->step(ctx, ctx->getCommonObjects()->getLastKnownWindowHandle());

    // Clear the ray portal data before the next frame
    m_rayPortalManager.clear();

    // Check Anti-Culling Support:
    // When the game doesn't set up the View Matrix, we must disable Anti-Culling to prevent visual corruption.
    m_isAntiCullingSupported = (getCamera().getViewToWorld() != Matrix4d());

    markPs(ps_tail);
    // [Perf.PrepScene] per-frame sub-split (us) of the entry_tailToBranch leaf.
    // Throttled at fid%10==5, which still dodges the %30==0 [SpawnGeomDiag]
    // census (30 % 10 == 0, so the two never collide) and is a superset of the
    // old %30==15 sample points.
    //
    // Gate: rtx.logPrepSceneSplit. This was rtx.logSurfaceCoverage, which is a
    // ~104 ms/frame switch (it arms 52 atomics per primary hit in the shader),
    // so reading the split required first quadrupling the frame — every number
    // it printed described a workload that does not exist in normal play. The
    // new gate costs one bool test plus one Logger::warn per ten frames; at
    // ~10 fps that is ~1 line/s, next to nothing beside [NrcBounds] which
    // prints every frame.
    //
    // Ten frames rather than thirty because this stage swings 2.3x (18.5 /
    // 26.4 / 42.4 ms) on a STATIC camera with flat instance counts. At ~10 fps
    // the old throttle sampled once per three seconds, and three points cannot
    // show a distribution — the variance is itself the lead, so it has to be
    // sampled densely enough to see which sub-stage carries it.
    if (RtxOptions::logPrepSceneSplit() && (m_device->getCurrentFrameId() % 10u) == 5u) {
      // NV-DXVK [Perf.Report]: the once-per-frame SERIAL pass -- the largest
      // indivisible block anywhere in the frame, and nothing overlaps it. Values
      // here are microseconds for ONE frame (this line is per-frame, not a
      // window), so they convert straight to ms without a frame divisor.
      {
        const double kUsToMs = 1.0 / 1000.0;
        perfreport::publish(perfreport::Slot::PrepSceneMs,
          double(ps_gc + ps_setup1 + ps_instSetup + ps_merge + ps_accel
               + ps_light + ps_surfMat + ps_cull + ps_tlas + ps_tail) * kUsToMs);
        perfreport::publish(perfreport::Slot::PrepMergeMs,   double(ps_merge)   * kUsToMs);
        perfreport::publish(perfreport::Slot::PrepGcMs,      double(ps_gc)      * kUsToMs);
        perfreport::publish(perfreport::Slot::PrepSurfMatMs, double(ps_surfMat) * kUsToMs);
        perfreport::publish(perfreport::Slot::PrepSetupMs,
          double(ps_setup1 + ps_instSetup) * kUsToMs);
        perfreport::publish(perfreport::Slot::PrepTlasMs,
          double(ps_tlas + ps_accel + ps_light) * kUsToMs);
      }

      Logger::warn(str::format("[Perf.PrepScene] frame=", m_device->getCurrentFrameId(),
        " gc=", ps_gc, " setup1=", ps_setup1,
        "{preserve=", ps_su1Preserve, " bindless=", ps_su1Bindless, "}",
        " instSetup=", ps_instSetup, " merge=", ps_merge,
        " accel=", ps_accel, " light=", ps_light,
        " surfMat=", ps_surfMat, " cull=", ps_cull, " tlas=", ps_tlas, " tail=", ps_tail,
        " inst=", m_instanceManager.getActiveCount(),
        " surf=", m_accelManager.getSurfaceCount()));

      // NV-DXVK [perf]: [Perf.Alloc] — allocator/lock stalls incurred INSIDE this
      // prepareSceneData call. Pair it with the [Perf.PrepScene] line printed
      // just above (same frame, same window).
      //
      // Each mechanism reports total us, worst SINGLE occurrence us, and count.
      // maxUs is the field that matters: the spikes being chased are one bad
      // acquire, and an average over hundreds of fast calls would bury it.
      //
      //   memAlloc   DxvkMemoryAllocator::alloc overall
      //   typeLock   contended waits on the per-memory-type mutex
      //   vkAlloc    vkAllocateMemory (the driver call)
      //   freeChunks freeEmptyChunks, which runs with the type mutex dropped
      //   slice      DxvkBuffer::allocSlice free-list refills (+ refills count)
      //
      // How to read it against the spiking bucket:
      //   a maxUs in the same ms range as the spike  -> that is the stall, fix it
      //   all buckets ~0 on a spiking frame          -> NOT the allocator; the
      //                                                 next suspects are the
      //                                                 texture/staging paths
      //                                                 and resource tracking
      // NV-DXVK [perf]: [Perf.Stall] — is the spiking bucket BLOCKED or BUSY?
      // See rtx_cpu_stall_probe.h. Read this FIRST when a ps_* bucket spikes:
      //   blockedUs ~= the spike  -> the thread was off-core; find what it waits
      //                              on. busyPct will be well under 100.
      //   cpuUs ~= wallUs         -> real execution. Then check faults: a large
      //                              delta means memory-stalled work (first-touch
      //                              on grown vectors, working-set trimming),
      //                              not compute, and the fix is allocation
      //                              patterns rather than the loop itself.
      // faults is process-wide, so other threads contribute; treat a big delta
      // as a pointer, not proof.
      if (psStallSample) {
        const auto d = cpuStall::diff(psStall0, cpuStall::take());
        Logger::warn(str::format("[Perf.Stall] frame=", m_device->getCurrentFrameId(),
          " wallUs=", d.wallUs,
          " cpuUs=", d.cpuUs,
          " blockedUs=", d.blockedUs,
          " busyPct=", d.busyPct,
          " faults=", d.faults,
          " wsMB=", (d.workingSet >> 20)));
      }

      {
        using namespace allocProbe;
        const uint64_t totalStallNs = g_memAlloc.totalNs.load(std::memory_order_relaxed)
                                    + g_typeLock.totalNs.load(std::memory_order_relaxed)
                                    + g_freeChunks.totalNs.load(std::memory_order_relaxed)
                                    + g_slice.totalNs.load(std::memory_order_relaxed);
        auto us = [](uint64_t ns) { return ns / 1000u; };
        Logger::warn(str::format("[Perf.Alloc] frame=", m_device->getCurrentFrameId(),
          " stallTotal=", us(totalStallNs),
          " | memAlloc=", us(g_memAlloc.totalNs.load(std::memory_order_relaxed)),
            " max=", us(g_memAlloc.maxNs.load(std::memory_order_relaxed)),
            " n=", g_memAlloc.count.load(std::memory_order_relaxed),
          " | typeLock=", us(g_typeLock.totalNs.load(std::memory_order_relaxed)),
            " max=", us(g_typeLock.maxNs.load(std::memory_order_relaxed)),
            " n=", g_typeLock.count.load(std::memory_order_relaxed),
          " | vkAlloc=", us(g_vkAlloc.totalNs.load(std::memory_order_relaxed)),
            " max=", us(g_vkAlloc.maxNs.load(std::memory_order_relaxed)),
            " n=", g_vkAlloc.count.load(std::memory_order_relaxed),
          " | freeChunks=", us(g_freeChunks.totalNs.load(std::memory_order_relaxed)),
            " max=", us(g_freeChunks.maxNs.load(std::memory_order_relaxed)),
            " n=", g_freeChunks.count.load(std::memory_order_relaxed),
          " | slice=", us(g_slice.totalNs.load(std::memory_order_relaxed)),
            " max=", us(g_slice.maxNs.load(std::memory_order_relaxed)),
            " refills=", g_sliceRefills.load(std::memory_order_relaxed)));
      }
    }
  }

  static_assert(std::is_same_v< decltype(RtSurface::objectPickingValue), ObjectPickingValue>);

  void SceneManager::submitExternalDraw(const Rc<DxvkContext>& ctx, std::unique_ptr<ExternalDrawState> pstate) {
    ScopedCpuProfileZone();

    Rc<DxvkSampler> externalSampler = getOrCreateExternalSampler();

    auto& state = *pstate;
    state.drawCall.isExternalDraw = true;

    {
      state.drawCall.modifyMaterialData().samplers[0] = externalSampler;
      state.drawCall.modifyMaterialData().samplers[1] = externalSampler;
    }
    {
      const RtCamera& rtCamera = ctx->getCommonObjects()->getSceneManager().getCameraManager()
        .getCamera(state.cameraType);
      state.drawCall.modifyTransformData().worldToView = rtCamera.getWorldToViewf();
      state.drawCall.modifyTransformData().viewToProjection = rtCamera.getViewToProjectionf();
      state.drawCall.modifyTransformData().objectToView = state.drawCall.getTransformData().worldToView * state.drawCall.getTransformData().objectToWorld;
    }

    if (!state.gpuInstancingTransforms.empty()) {
      state.drawCall.modifyTransformData().instancesToObject =
        std::make_shared<const std::vector<Matrix4>>(std::move(state.gpuInstancingTransforms));
    }

    if (state.categories.test(InstanceCategories::Sky)) {
      static_cast<RtxContext*>(ctx.ptr())->queueExternalSkyDraw(std::move(state));
      return;
    }

    const auto submeshesRef = m_pReplacer->accessExternalMesh(state.mesh);
    const auto& submeshes = *submeshesRef;

    const XXH64_hash_t identityHash = state.computeExternalDrawIdentityHash();
    const XXH64_hash_t spatialMapHash = spatialMapHashForExternalDrawMesh(state.mesh);
    const Matrix4& xform = state.drawCall.getTransformData().objectToWorld;
    const XXH64_hash_t matHash = state.drawCall.getMaterialData().getHash();
    const Vector3 worldPos = xform[3].xyz();

    const ReplacementInstance::LookupKey externalKey { identityHash, spatialMapHash, matHash, kEmptyHash, worldPos, xform };
    ReplacementInstance* replacementInstance = m_drawCallTracker.findOrCreateReplacementInstance(externalKey);
    replacementInstance->dirtyFlags.clr(ReplacementInstance::kDynamicFeatureMask);

    AxisAlignedBoundingBox geometryBBox;

    for (size_t i = 0; i < submeshes.size(); i++) {
      // submeshes[i] is an element of the vector owned by submeshesRef, not separately
      // allocated. The aliasing ctor shares submeshesRef's ref-count while pointing at
      // the element, keeping the vector alive if destroyExternalMesh erases the entry
      // while a BlasEntry still holds this pointer.
      state.drawCall.overrideGeometryData(
        std::shared_ptr<const RasterGeometry>(submeshesRef, &submeshes[i]));
      state.drawCall.overrideCullMode(state.doubleSided ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT);

      const MaterialData* material = m_pReplacer->accessExternalMaterial(submeshes[i].externalMaterial);
      if (material != nullptr) {
        state.drawCall.modifyMaterialData().setHashOverride(material->getHash());
      } 

      const RtxParticleSystemDesc* pParticles = nullptr;
      if (state.optionalParticleDesc.has_value()) {
        pParticles = &state.optionalParticleDesc.value();
      }

      RtInstance* existingInstance = (replacementInstance->prims.size() > i)
          ? replacementInstance->prims[i].getInstance() : nullptr;

      static const MaterialData defaultMaterialData(LegacyMaterialData::createDefault());
      // A copy: the instance manager may patch the render material in place.
      MaterialData materialData = material != nullptr ? *material : defaultMaterialData;

      RtInstance* instance = processDrawCallState(ctx, state.drawCall, materialData, replacementInstance, existingInstance, pParticles);

      if (instance != nullptr) {
        if (replacementInstance->root.getUntyped() == nullptr) {
          replacementInstance->setup(PrimInstance(instance, PrimInstance::Type::Instance), submeshes.size(), nullptr);
        }
        if (replacementInstance->prims.size() > i &&
            replacementInstance->prims[i].getUntyped() != instance) {
          instance->getPrimInstanceOwner().setReplacementInstance(replacementInstance, i, instance,
              PrimInstance::Type::Instance);
        }
      }

      geometryBBox.unionWith(submeshes[i].boundingBox);
    }

    replacementInstance->frameLastSeen = m_device->getCurrentFrameId();

    if (geometryBBox.isValid()) {
      replacementInstance->geometryBoundingBox = geometryBBox;
      replacementInstance->objectToWorld = xform;
    }
  }

  // Set from remixapi_dxvk_CreateD3D9() when the client is an editor/DCC host (HdRemix).
  bool g_remixApiEditorModeEnabled = false;

  void SceneManager::destroyExternalMesh(const Rc<DxvkContext>& ctx, remixapi_MeshHandle handle) {
    if (!handle) {
      return;
    }

    m_drawCallTracker.removeReplacementInstancesWithSpatialMapHash(
        spatialMapHashForExternalDrawMesh(handle));
    m_pReplacer->destroyExternalMesh(handle);

    // An API-driven client (HdRemix) stops presenting the moment its scene becomes empty, so
    // injectRTX() - and with it garbageCollection(), the sceneKeepAliveFrames-based clear() and
    // onFrameEnd()/manageTextureVram() - never runs again, and the DXVK frame id stops advancing.
    // The whole scene would stay committed and the next scene would be allocated on top of it
    // (DXVK memory is a high water mark), leaking a full scene worth of VRAM per open/close
    // cycle. The last DestroyMesh is the authoritative teardown signal and it already runs on the
    // dxvk-cs thread with a live context, so do the teardown here.
    if (ctx.ptr() != nullptr &&
        g_remixApiEditorModeEnabled &&
        RtxOptions::clearSceneOnLastExternalMeshDestroyed() &&
        !m_pReplacer->hasExternalMeshes()) {
      clear(ctx, /* needWfi = */ true);
      // DXVK doesnt free chunks for us by default (its high water mark), so hand the geometry,
      // BLAS, OMM and buffer-cache memory freed above back to the system.
      m_device->getCommon()->memoryManager().freeUnusedChunks();
    }
  }

  namespace {
    bool ifTrue_andThenSetFalse(std::atomic_bool& atomicBool) {
      bool expected = true;
      if (atomicBool.compare_exchange_strong(expected, false)) {
        return true;
      }
      return false;
    }
  } // unnamed

  void SceneManager::requestTextureVramFree() {
    m_forceFreeTextureMemory.store(true);
  }

  void SceneManager::requestVramCompaction() {
    m_forceFreeUnusedDxvkAllocatorChunks.store(true);
  }

  void SceneManager::requestClear() {
    m_clearRequested.store(true);
  }

  void SceneManager::clearIfRequested(const Rc<DxvkContext>& ctx) {
    if (ifTrue_andThenSetFalse(m_clearRequested)) {
      clear(ctx, /* needWfi = */ ctx != nullptr);
    }
  }

  void SceneManager::manageTextureVram() {
    bool freeUnused = false;
    bool freeTextures = false;
    {
      if (ifTrue_andThenSetFalse(m_forceFreeTextureMemory)) {
        freeTextures = true;
        freeUnused = true;
      }
      if (ifTrue_andThenSetFalse(m_forceFreeUnusedDxvkAllocatorChunks)) {
        freeUnused = true;
      }
    }

    if (freeTextures) {
      if (m_gpuResidentScene != nullptr) {
        gpuResidentScenePrepareTextureCacheClear(*m_gpuResidentScene);
      }
      m_device->getCommon()->getTextureManager().clear();

      if (m_opacityMicromapManager) {
        m_opacityMicromapManager->clear();
      }
    }

    // NV-DXVK [Perf.ChunkTrim] (2026-08-06): the automatic trigger this call has
    // never had. Until now freeUnusedChunks() was reachable ONLY through the two
    // m_forceFree* atomics above, both of which are manual UI actions -- so on a
    // normal play session the allocator's high-water mark was never given back,
    // which is precisely why VRAM was observed to climb and never recover.
    //
    // MEASURED, [Perf.MemCat], BT mission steady state:
    //   heap0(VRAM) alloc=7569MB used=5313MB slack=2255MB
    // 30% of everything taken from the driver held in chunks with nothing
    // suballocated in them -- a bigger line item than the game's own textures
    // (appTex=2329MB) or the acceleration structures (rtxAccel=2229MB).
    //
    // SAFETY IS INHERITED, NOT ASSUMED: this sets the SAME freeUnused flag the
    // force path sets, so the trim still happens at the same point in the frame
    // (SceneManager::onFrameEnd), on the same thread, through the same call.
    // Nothing about the trim changes -- only when it is asked for.
    //
    // Tested against the LARGEST heap's slack rather than the sum, so a big
    // VRAM heap cannot be masked by a small tidy system heap.
    bool         autoTrim      = false;
    VkDeviceSize autoTrimSlack = 0;

    if (!freeUnused && RtxOptions::autoFreeUnusedChunks()) {
      DxvkMemoryAllocator& memoryManager = m_device->getCommon()->memoryManager();
      const uint32_t heapCount = memoryManager.getMemoryProperties().memoryHeapCount;

      VkDeviceSize worstSlack = 0;
      for (uint32_t i = 0; i < heapCount; ++i) {
        const DxvkMemoryStats stats = m_device->getMemoryStats(i);
        const VkDeviceSize allocated = stats.totalAllocated();
        const VkDeviceSize used      = stats.totalUsed();

        if (allocated > used)
          worstSlack = std::max(worstSlack, allocated - used);
      }

      const VkDeviceSize slackThreshold =
        VkDeviceSize(RtxOptions::autoFreeUnusedChunksSlackMB()) << 20;

      // BACK-OFF AFTER A FRUITLESS TRIM. Slack over the threshold does NOT mean
      // there is anything to recover: only entirely-empty chunks can be freed,
      // and slack sitting inside partially-used chunks is fragmentation that no
      // trim reaches. MEASURED 2026-08-06: after 7 productive trims recovered
      // 1360 MB, the next 50 consecutive trims freed 0 chunks each while slack
      // sat at ~1900 MB -- fifty heap walks, each taking every per-memory-type
      // lock, to accomplish nothing. Without this the policy retries forever.
      //
      // The retry condition is slack GROWTH, and that is exact rather than a
      // heuristic. A chunk can only become newly empty if either allocated rose
      // (new chunks exist) or used fell (suballocations were released), and
      // slack = allocated - used rises in both cases. Slack falling means used
      // rose, i.e. more allocation, which cannot empty a chunk. So if slack has
      // not grown since a trim that found nothing, there is provably nothing
      // new to find.
      const VkDeviceSize retryDelta =
        VkDeviceSize(RtxOptions::autoFreeUnusedChunksRetryDeltaMB()) << 20;
      const bool worthRetrying =
        (m_fruitlessTrimSlack == 0) || (worstSlack > m_fruitlessTrimSlack + retryDelta);

      if (worstSlack >= slackThreshold && worthRetrying) {
        const auto now = std::chrono::steady_clock::now();
        const bool neverTrimmed =
          m_lastChunkTrimTime == std::chrono::steady_clock::time_point::min();
        const int64_t sinceMs = neverTrimmed ? 0 :
          std::chrono::duration_cast<std::chrono::milliseconds>(
            now - m_lastChunkTrimTime).count();

        if (neverTrimmed || sinceMs >= int64_t(RtxOptions::autoFreeUnusedChunksCooldownMs())) {
          m_lastChunkTrimTime = now;
          freeUnused    = true;
          autoTrim      = true;
          autoTrimSlack = worstSlack;
        }
      }
    }

    if (freeUnused) {
      // DXVK doesnt free chunks for us by default (its high water mark) so force release some memory back to the system here.

      // NV-DXVK [Perf.ChunkTrim]: report what the trim actually RECOVERED, not
      // what triggered it. Only genuinely empty chunks can be released; slack
      // inside a partially-used chunk is fragmentation and no policy reaches it,
      // so recovered is expected to be well under the slack that fired this.
      // Tune rtx.autoFreeUnusedChunksSlackMB against this line, not a guess.
      DxvkMemoryAllocator& memoryManager = m_device->getCommon()->memoryManager();
      const uint32_t heapCount = memoryManager.getMemoryProperties().memoryHeapCount;

      VkDeviceSize beforeAllocated = 0;
      VkDeviceSize beforeUsed      = 0;
      for (uint32_t i = 0; i < heapCount; ++i) {
        const DxvkMemoryStats stats = m_device->getMemoryStats(i);
        beforeAllocated += stats.totalAllocated();
        beforeUsed      += stats.totalUsed();
      }

      // THE AUTOMATIC PATH IS BUDGETED, THE MANUAL ONE IS NOT, and the
      // difference is deliberate. A chunk is 320 MB device-local and releasing
      // it is a vkFreeMemory of the whole allocation, so freeing every empty
      // chunk at once is a multi-GB burst of driver work on one frame. That is
      // fine when the USER asked for it at a moment of their choosing, and it
      // is a visible stutter when a background policy decides mid-firefight.
      // So: forced -> 0 (unlimited, unchanged behaviour); auto -> a small
      // per-trim budget, which still drains the heap fully, just spread over
      // seconds. 2255 MB of slack is ~7 chunks, i.e. ~7 seconds at the default
      // 1 chunk/second, with one vkFreeMemory on each of those frames.
      const uint32_t trimBudget =
        autoTrim ? RtxOptions::autoFreeUnusedChunksMaxPerTrim() : 0u;

      const uint32_t chunksFreed = memoryManager.freeUnusedChunks(trimBudget);

      VkDeviceSize afterAllocated = 0;
      for (uint32_t i = 0; i < heapCount; ++i)
        afterAllocated += m_device->getMemoryStats(i).totalAllocated();

      const VkDeviceSize recovered =
        (beforeAllocated > afterAllocated) ? (beforeAllocated - afterAllocated) : 0;

      // Arm or clear the back-off described above. A trim that freed nothing
      // records the slack level it gave up at, so the policy stays quiet until
      // slack grows past it; a productive trim clears the record, because more
      // chunks may now be reachable and the next attempt should be allowed.
      // Only the automatic path participates -- an explicit force-free is a
      // user decision and must never be suppressed by a previous null result.
      if (autoTrim)
        m_fruitlessTrimSlack = (chunksFreed == 0) ? autoTrimSlack : 0;

      Logger::warn(str::format(
        "[Perf.ChunkTrim] trigger=", (autoTrim ? "auto" : "forced"),
        " budget=", trimBudget, (trimBudget == 0 ? "(unlimited)" : ""),
        " chunks=", chunksFreed,
        " allocated=", (beforeAllocated >> 20), "->", (afterAllocated >> 20), "MB",
        " recovered=", (recovered >> 20), "MB",
        " used=", (beforeUsed >> 20), "MB",
        " slack=", ((beforeAllocated > beforeUsed) ? ((beforeAllocated - beforeUsed) >> 20) : 0), "MB",
        (autoTrim && chunksFreed == 0) ? " -> backing off until slack grows" : ""));
    }
  }

  void SceneManager::printAllRtInstances() {
  #ifdef REMIX_DEVELOPMENT
    
    const auto& instances = m_instanceManager.getInstanceTable();
    Logger::info(str::format("=== Printing all RtInstances (", instances.size(), " total) ==="));
    
    for (size_t i = 0; i < instances.size(); ++i) {
      const RtInstance* instance = instances[i];
      if (instance != nullptr) {
        Logger::info(str::format("Instance ", i, ":"));
        instance->printDebugInfo(m_pReplacer.get(), static_cast<InstanceDetailLevel>(VisibleSetExporter::detailLevel()));
      } else {
        Logger::warn(str::format("Instance ", i, ": nullptr"));
      }
    }
    
    Logger::info("=== End RtInstances Print ===");
  #endif
  }

  void SceneManager::trackReplacementMaterialHash(XXH64_hash_t materialHash) {
    if (materialHash != kEmptyHash) {
      m_currentFrameReplacementMaterialHashes[materialHash]++;
    }
  }

  bool SceneManager::isReplacementMaterialHashUsedThisFrame(XXH64_hash_t materialHash) const {
    return m_currentFrameReplacementMaterialHashes.find(materialHash) != m_currentFrameReplacementMaterialHashes.end();
  }

  uint32_t SceneManager::getReplacementMaterialHashUsageCount(XXH64_hash_t materialHash) const {
    auto it = m_currentFrameReplacementMaterialHashes.find(materialHash);
    return (it != m_currentFrameReplacementMaterialHashes.end()) ? it->second : 0;
  }

  void SceneManager::clearFrameReplacementMaterialHashes() {
    m_currentFrameReplacementMaterialHashes.clear();
  }

  void SceneManager::trackMeshHash(XXH64_hash_t meshHash) {
    if (meshHash != kEmptyHash) {
      m_currentFrameMeshHashes[meshHash]++;
    }
  }

  bool SceneManager::isMeshHashUsedThisFrame(XXH64_hash_t meshHash) const {
    return m_currentFrameMeshHashes.find(meshHash) != m_currentFrameMeshHashes.end();
  }

  uint32_t SceneManager::getMeshHashUsageCount(XXH64_hash_t meshHash) const {
    auto it = m_currentFrameMeshHashes.find(meshHash);
    return (it != m_currentFrameMeshHashes.end()) ? it->second : 0;
  }

  void SceneManager::clearFrameMeshHashes() {
    m_currentFrameMeshHashes.clear();
  }

}  // namespace dxvk
