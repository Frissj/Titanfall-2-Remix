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
#pragma once

#include <chrono>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <vector>
#include <set>
#include <shared_mutex>
#include <unordered_set>
#include <unordered_map>
#include <variant>

#include "../dxvk_buffer.h"
#include "../dxvk_image.h"
#include "../dxvk_staging.h"
#include "../dxvk_bind_mask.h"
#include "../util/util_hashtable.h"
#include "../../util/util_jobs.h"

#include "rtx_globals.h"
#include "rtx_gpu_resident_scene.h"
#include "rtx_retained_buffer_table.h"
#include "rtx_types.h"
#include "rtx_common_object.h"
#include "rtx_camera_manager.h"
#include "rtx_draw_call_cache.h"
#include "rtx_draw_call_tracker.h"
#include "rtx_sparse_unique_cache.h"
#include "rtx_light_manager.h"
#include "rtx_instance_manager.h"
#include "rtx_accel_manager.h"
#include "rtx_blas_build_budget.h"
#include "rtx_ray_portal_manager.h"
#include "rtx_bindless_resource_manager.h"
#include "rtx_objectpicking.h"
#include "rtx_mod_manager.h"
#include "graph/rtx_graph_manager.h"
#include "rtx_particle_system.h"
#include "rtx_cb_types.h"
#include "rtx_visible_set_exporter.h"

namespace dxvk 
{
class DxvkContext;
class DxvkDevice;
struct AssetReplacement;
struct AssetReplacer;
class OpacityMicromapManager;
class TerrainBaker;
class RtxSkyCompositor;

// The resource cache can be *searched* by other users
class ResourceCache {
public:
  bool find(const RtSurfaceMaterial& surf, uint32_t& outIdx) const { return m_surfaceMaterialCache.find(surf, outIdx); }
  const RtSurfaceMaterial& get(const uint32_t index) const { return m_surfaceMaterialCache.getObjectTable()[index]; }

  // NV-DXVK [perf] handoff v5 sec 4c: BINDING EPOCH.
  //
  // A monotonic stamp that changes whenever a surface-material index or a
  // bindless texture slot COULD have moved -- i.e. whenever either cache took an
  // insert, a free or a clear. It exists so a consumer can cache "this instance
  // is already bound to material index N" across frames without re-deriving it.
  //
  // WHY IT IS REQUIRED, not belt-and-braces: m_preCreationSurfaceMaterialMap is
  // cleared every frame with the stated reason "not currently safe to cache these
  // across frames (due to texture indices and rtx options potentially changing)".
  // Any cross-frame cache of a material index inherits that hazard exactly. In a
  // settled scene [MatChurn] reports matNew=0 texNew=0 texFree=0 texClear=0 so the
  // epoch is flat and the cache holds; during streaming it moves and every cached
  // binding is invalidated in the same frame the slot moved. Without it, a texture
  // that streamed into a recycled bindless slot would render on the wrong surface.
  uint64_t getBindingEpoch() const { return m_bindingEpoch; }

protected:
  // Bindless buffer identity is the SLICE and nothing else: the underlying
  // buffer object plus the byte range, which is all a VkDescriptorBufferInfo
  // carries. Stride and vertex format are held per surface (RtSurface::
  // positionStride and its siblings), so two views of one range with different
  // strides are correctly one bindless slot. This is the same rule
  // BufferRefTable::DefaultMatcher applied, kept deliberately so that moving to
  // stable slots does not also change what counts as one buffer.
  struct RaytraceBufferHashFn {
    size_t operator() (const RaytraceBuffer& buffer) const {
      const uint64_t identity[3] = {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buffer.buffer().ptr())),
        static_cast<uint64_t>(buffer.offset()),
        static_cast<uint64_t>(buffer.length()),
      };
      return static_cast<size_t>(XXH3_64bits(identity, sizeof(identity)));
    }
  };

  struct RaytraceBufferKeyEqual {
    bool operator() (const RaytraceBuffer& lhs, const RaytraceBuffer& rhs) const {
      return lhs.matches(rhs);
    }
  };

  BufferSlotTable<RaytraceBuffer, RaytraceBufferHashFn, RaytraceBufferKeyEqual> m_bufferCache;

  struct SurfaceMaterialHashFn {
    size_t operator() (const RtSurfaceMaterial& mat) const {
      return (size_t)mat.getHash();
    }
  };
  SparseUniqueCache<RtSurfaceMaterial, SurfaceMaterialHashFn> m_surfaceMaterialCache;
  SparseUniqueCache<RtSurfaceMaterial, SurfaceMaterialHashFn> m_surfaceMaterialExtensionCache;
  // Finished materials by everything they are built from. Kept across frames, see MaterialInputs. While the scene
  // jobs run, the mutex guards this map and m_surfaceMaterialCache: many readers, one writer.
  fast_unordered_cache<uint32_t> m_preCreationSurfaceMaterialMap;
  std::shared_mutex m_surfaceMaterialMutex;

  // What a finished material depends on besides its key.
  struct MaterialInputs {
    uint64_t bindingEpoch = 0;
    uint32_t optionChanges = 0;
    float mipBias = 0.0f;
    bool operator!=(const MaterialInputs& o) const {
      return bindingEpoch != o.bindingEpoch || optionChanges != o.optionChanges || mipBias != o.mipBias;
    }
  };
  MaterialInputs m_materialInputs;


  struct VolumeMaterialHashFn {
    size_t operator() (const RtVolumeMaterial& mat) const {
      return (size_t)mat.getHash();
    }
  };
  SparseUniqueCache<RtVolumeMaterial, VolumeMaterialHashFn> m_volumeMaterialCache;

  struct SamplerHashFn {
    size_t operator() (const Rc<DxvkSampler>& sampler) const {
      return (size_t) sampler->hash();
    }
  };

  struct SamplerKeyEqual {
    bool operator()(const Rc<DxvkSampler>& lhs, const Rc<DxvkSampler>& rhs) const {
      return lhs->info() == rhs->info();
    }
  };

  SparseUniqueCache<Rc<DxvkSampler>, SamplerHashFn, SamplerKeyEqual> m_samplerCache;

  // NV-DXVK [perf] sec 4c: see getBindingEpoch(). Recomputed once per frame in
  // SceneManager from the caches' own monotonic insert/free/clear counters, so it
  // cannot drift out of sync with them the way a hand-maintained dirty flag would.
  uint64_t m_bindingEpoch = 0;
};

struct ExternalDrawState {
  DrawCallState drawCall {};
  remixapi_MeshHandle mesh {};
  CameraType::Enum cameraType {};
  CategoryFlags categories {};
  bool doubleSided {};
  std::optional<RtxParticleSystemDesc> optionalParticleDesc {};
  std::vector<Matrix4> gpuInstancingTransforms {};

  // Draw-instance identity for ReplacementInstance lookup. Excludes per-frame camera matrices
  // (worldToView / viewToProjection / objectToView) filled in submitExternalDraw after hashing.
  XXH64_hash_t computeExternalDrawIdentityHash() const;
};

// Scene manager is a super manager, it's the interface between rendering and world state
// along with managing the operation of other caches, scene manager also manages the cache
// directly for "SceneObject"'s - which are "unique meshes/geometry", which map 1-to-1 with
// BLAS entries in raytracing terminology.
class SceneManager : public CommonDeviceObject, public ResourceCache {
public:
  RTX_OPTION("rtx", bool, gpuResidentScene, false,
             "Experimental. Keeps Remix API materials, meshes and instances resident on the GPU and uploads only what changed each frame.\n"
             "D3D9 geometry is not ray traced while it is enabled, so it is meant for applications that render only through the Remix API.\n"
             "Requires an application restart to change. See documentation/GpuResidentScene.md.");
  RTX_OPTION_ARGS("rtx", uint32_t, gpuResidentSceneMaxSurfaceCount, 65535,
                  "Number of instance surface slots that the GPU-resident scene allocates up front. Each instance takes one slot for every surface of its mesh.\n"
                  "Each slot takes roughly 460 bytes of GPU memory and about twice that in system memory, whether it is used or not.\n"
                  "Requires an application restart to change. See documentation/GpuResidentScene.md.",
                  args.minValue = 1, args.maxValue = 2097151);
  RTX_OPTION_ARGS("rtx", uint32_t, gpuResidentSceneMaxMaterialCount, 65535,
                  "Number of material slots that the GPU-resident scene allocates up front.\n"
                  "Each slot takes 128 bytes of GPU memory and more than that in system memory, whether it is used or not.\n"
                  "Requires an application restart to change. See documentation/GpuResidentScene.md.",
                  args.minValue = 1, args.maxValue = 2097151);

  SceneManager(SceneManager const&) = delete;
  SceneManager& operator=(SceneManager const&) = delete;

  SceneManager(DxvkDevice* device, BindlessResourceManager& bindlessResourceManager);
  ~SceneManager();

  void initialize(Rc<DxvkContext> ctx);
  void logStatistics();

  void onDestroy();

  // Returns nullptr unless rtx.gpuResidentScene was enabled when the scene manager was created.
  GpuResidentScene* tryGpuResidentScene() { return m_gpuResidentScene.get(); }

  // Remix API geometry and materials of the GPU-resident scene live outside the per-frame caches.
  bool prepareRemixApiGeometry(DxvkContext* ctx, RasterGeometry&& input, RaytraceGeometry& output);
  void releaseRemixApiGeometry(RaytraceGeometry& geometry);
  RtSurfaceMaterial createRemixApiSurfaceMaterial(const MaterialData& material,
                                                  uint32_t subsurfaceMaterialIndex,
                                                  std::optional<RtSubsurfaceMaterial>& subsurfaceMaterial);

  void submitDrawState(Rc<DxvkContext> ctx, const DrawCallState& input, const MaterialData* overrideMaterialData);
  void submitExternalDraw(const Rc<DxvkContext>& ctx, std::unique_ptr<ExternalDrawState> state);
  void setStartInMediumMaterial(const MaterialData& translucentMaterial);
  void clearStartInMediumMaterial();

  // Remove an externally created mesh and all associated replacement instances.
  // Note: this is only safe to call from the dxvk-cs thread.
  // When the last external mesh goes away, tears the scene down and releases unused
  // DXVK chunks (see REMIX-5845) because an API client may never present again.
  void destroyExternalMesh(const Rc<DxvkContext>& ctx, remixapi_MeshHandle handle);
  
  void setExternalStartInMediumMaterial(const MaterialData& translucentMaterial);
  void clearExternalStartInMediumMaterial();
  
  bool hasAnyMods() const;
  std::vector<Mod::State> getReplacementStates() const;

  RtxGlobals& getGlobals() { return m_globals; }

  Rc<DxvkBuffer> getSurfaceMaterialBuffer() const;
  Rc<DxvkBuffer> getSurfaceMaterialExtensionBuffer() const;
  Rc<DxvkBuffer> getVolumeMaterialBuffer() const;
  Rc<DxvkBuffer> getSurfaceBuffer() const;
  Rc<DxvkBuffer> getSurfaceMappingBuffer() const;
  Rc<DxvkBuffer> getEyeDataBuffer() const;
  Rc<DxvkBuffer> getCurrentFramePrimitiveIDPrefixSumBuffer() const;
  Rc<DxvkBuffer> getLastFramePrimitiveIDPrefixSumBuffer() const;
  Rc<DxvkBuffer> getBillboardsBuffer() const;
  uint32_t getSurfaceCount() const;
  bool hasRenderableScene() const;
  bool isPreviousFrameSceneAvailable() const;

  const std::vector<Rc<DxvkSampler>>& getSamplerTable() const { return m_samplerCache.getObjectTable(); }
  const std::vector<RaytraceBuffer>& getBufferTable() const { return m_bufferCache.getObjectTable(); }

  // NV-DXVK [ResidentScene] slice 6: keep alive without reprocessing.
  //
  // The key names one draw the frame-thread gate proved unchanged. Returns true
  // when a valid, non-empty record was found and its instances were stamped --
  // and ONLY then may the caller skip the draw. False means there is nothing to
  // keep alive, the caller must commit in full, and the miss is reported through
  // [ResidentScene] touchMiss rather than swallowed.
  //
  // Takes the draw rather than the key because a served draw still owes the
  // frame one thing that is not geometry: its fog state. m_fog and m_fogStates
  // are cleared every frame and rediscovered from the draws that carry fog, so
  // a skip that returned before registering it would leave a fully served frame
  // with no fog. Registration is idempotent, so a touch that misses and falls
  // through to submitDrawState registers the same state twice harmlessly.
  bool touchResidentRecord(const DrawCallState& drawCallState, uint32_t frameId);

  // NV-DXVK: the scene calls of the engine's own lists (ARCHITECTURE_PLAN_3 section 3.3). An object is submitted once, by
  // processDeferredDrawBatch. When that serves it unchanged it can be held: it then stays, and costs nothing per frame,
  // until it is released. Call these only while dxvk-cs is drained.
  bool holdResident(uint64_t key);
  void releaseResident(uint64_t key);
  void releaseAllResident();
  // Held objects the scene dropped by itself. They are released already, and have to be submitted again.
  std::vector<uint64_t> takeLostResident();

  // One live surface about to be uploaded carries this bindless buffer slot.
  //
  // Called from AccelManager::uploadSurfaceData, which rewrites every live
  // surface every frame and so sees the complete set of referenced slots. This
  // is the evidence the reclaim sweep in garbageCollection() waits on before
  // recycling a retired slot: it observes a reference instead of inferring one
  // from an instance's age, which is what makes recycling safe for an instance
  // that is kept alive without being redrawn.
  void markBufferSlotReferenced(uint32_t bufferIndex, uint32_t frameId) {
    m_bufferCache.markReferenced(bufferIndex, frameId);
  }

  const std::vector<RtInstance*>& getInstanceTable() const { return m_instanceManager.getInstanceTable(); }
  
  const InstanceManager& getInstanceManager() const { return m_instanceManager; }
  const AccelManager& getAccelManager() const { return m_accelManager; }
  const BlasBuildBudget& getBlasBuildBudget() const { return m_blasBuildBudget; }
  const LightManager& getLightManager() const { return m_lightManager; }
  const GraphManager& getGraphManager() const { return m_graphManager; }
  const RayPortalManager& getRayPortalManager() const { return m_rayPortalManager; }
  const BindlessResourceManager& getBindlessResourceManager() const { return m_bindlessResourceManager; }
  OpacityMicromapManager* getOpacityMicromapManager() const { return m_opacityMicromapManager.get(); }
  LightManager& getLightManager() { return m_lightManager; }
  GraphManager& getGraphManager() { return m_graphManager; }
  std::unique_ptr<AssetReplacer>& getAssetReplacer() { return m_pReplacer; }
  TerrainBaker& getTerrainBaker() { return *m_terrainBaker.get(); }
  RtxSkyCompositor& getSkyCompositor() { return *m_skyCompositor; }

  // Scene utility functions
  void invalidateOpacityMicromapBindings() {
    m_accelManager.invalidateOpacityMicromapBindings();
    m_instanceManager.notifySceneChanged();
  }

  static Vector3 getSceneUp();
  static Vector3 getSceneForward();
  static Vector3 calculateSceneRight();

  // Reswizzles input vector to an output that has xy coordinates on scene's horizontal axes and z coordinate to be on the scene's vertical axis
  static Vector3 worldToSceneOrientedVector(const Vector3& worldVector); 

  static Vector3 sceneToWorldOrientedVector(const Vector3& sceneVector);

  // Taken over together, while the scene jobs run (processDeferredDrawBatch) or at the latest in garbageCollection.
  void queueLights(const RtxLegacyLight* lights, uint32_t count);
  // Lets a worker destroy it: freeing a frame's draws takes longer than looking at them.
  void freeLater(std::shared_ptr<void> object);

  const CameraManager& getCameraManager() const { return m_cameraManager; }
  CameraManager& getCameraManager() { return m_cameraManager; }
  const RtCamera& getCamera() const { return m_cameraManager.getMainCamera(); }
  RtCamera& getCamera() { return m_cameraManager.getMainCamera(); }

  const FogState& getFogState() const { return m_fog; }
  FogState& getFogState() { return m_fog; }
  const fast_unordered_cache<FogState>& getFogStates() const { return m_fogStates; }

  uint32_t getStartInMediumMaterialIndex() const;
  // Returns the index into the surface materials of the water that sludge opens into, see RtxWaterSim::Sludge.
  // Returns SURFACE_INDEX_INVALID while sludge is off.
  uint32_t getSludgeWaterMaterialIndex() const { return m_sludgeWaterMaterialIndex; }

  // NV-DXVK: TF2 holo-character / viewmodel screen-space emissive needs
  // the engine's `c_gameTime` (CBufCommonPerCamera offset 300) as the
  // multiplier on c_uv1Translate, so the scrolling pattern matches native.
  // The d3d11 layer captures it from any draw that uses the screen-space
  // emissive pattern (see [ScreenSpaceEmissive.GameTimeWatch] in
  // d3d11_rtx.cpp::FillMaterialData) and stashes it here. RtxContext reads
  // the latest value when populating RaytraceArgs.screenSpaceEmissiveTime
  // each frame. Atomic because FillMaterialData runs on the cs thread
  // while raytrace-args fill runs from the main render path.
  //
  // Why not RtxOptions::timeSinceStartSeconds: that's wall-clock from app
  // start, which keeps ticking during pause. The native PS uses gameplay
  // time which freezes during pause — so the lines should also freeze.
  void setEngineGameTime(float t) { m_engineGameTime.store(t, std::memory_order_relaxed); }
  float getEngineGameTime() const { return m_engineGameTime.load(std::memory_order_relaxed); }

  // NV-DXVK: TF2 3D-skybox cloud fog reconstruction. Camera-global fog
  // params (CBufCommonPerCamera c_fogParams k0-k3 + c_maxLightingValue) and
  // the cloud material's c_fogColorFactor, captured per-frame from the cloud
  // draws in d3d11_rtx.cpp::FillMaterialData. RtxContext copies these into
  // RaytraceArgs.tf2Fog* each frame. Mutex-guarded because FillMaterialData
  // runs on the cs thread while raytrace-args fill runs from the render
  // path, and the four vectors must be read as a consistent set.
  struct Tf2CloudFogParams {
    Vector4 k1_k0w  = Vector4(0.f, 0.f, 0.f, 0.f); // xyz = k1, w = k0.w
    Vector4 k2_k2w  = Vector4(0.f, 0.f, 0.f, 0.f); // xyz = k2, w = k2.w
    Vector4 k3      = Vector4(0.f, 0.f, 0.f, 0.f); // xyz = sun dir, w = sun scale
    Vector4 misc    = Vector4(0.f, 0.f, 0.f, 0.f); // x = c_fogColorFactor, y = c_maxLightingValue, z = valid
  };
  void setTf2CloudFog(const Tf2CloudFogParams& p) {
    std::lock_guard<std::mutex> lk(m_tf2CloudFogMutex);
    m_tf2CloudFog = p;
  }
  Tf2CloudFogParams getTf2CloudFog() const {
    std::lock_guard<std::mutex> lk(m_tf2CloudFogMutex);
    return m_tf2CloudFog;
  }
  
  uint32_t getActivePOMCount() const;

  float getTotalMipBias();
  float getCalculatedUpscalingMipBias();

  // ISceneManager but not really
  void clear(Rc<DxvkContext> ctx, bool needWfi);
  // Requests a clear from an option callback.
  // The ending frame is not submitted yet and still uses the scene, so the clear has to flush it first.
  void requestClear();
  // Clears the scene after flushing the context and waiting for the GPU, if a clear was requested.
  // The context may be null only before anything has been rendered, and then the clear does not wait.
  void clearIfRequested(const Rc<DxvkContext>& ctx);
  // Unbinds the resources released by a clear() that had no context, such as the one during initialization.
  void releaseClearedBindings(DxvkContext& ctx) { m_accelManager.releaseClearedBindings(ctx); }
  // Clears only the ReplacementInstances whose buckets changed; unchanged RIs keep their
  // RtInstances, RtLights and graphs. Every consumer owns what it points at, so nothing
  // global needs clearing.
  void invalidateChangedReplacements(const AssetChanges& changes);
  void garbageCollection(const Rc<DxvkContext>& ctx);
  // Creates the GPU-resident scene's dirty materials, which must happen before the frame's texture upload.
  void prepareSceneResources();
  void prepareSceneData(Rc<RtxContext> ctx, class DxvkBarrierSet& execBarriers);

  void onFrameEnd(Rc<DxvkContext> ctx, bool raytracedThisFrame);

  // GameCapturer
  void triggerUsdCapture() const;
  bool isGameCapturerIdle() const;

  using SamplerIndex = uint32_t;

  void trackTexture(const TextureRef& inputTexture,
                    uint32_t& textureIndex,
                    bool hasTexcoords,
                    bool withFeedback = true,
                    uint16_t* inout_samplerFeedbackStamp = nullptr);
  [[nodiscard]] SamplerIndex trackSampler(Rc<DxvkSampler> sampler);

  std::optional<XXH64_hash_t> findLegacyTextureHashByObjectPickingValue(uint32_t objectPickingValue);
  std::vector<ObjectPickingValue> gatherObjectPickingValuesByTextureHash(XXH64_hash_t texHash);

  // Replacement material hash tracking
  void trackReplacementMaterialHash(XXH64_hash_t materialHash);
  bool isReplacementMaterialHashUsedThisFrame(XXH64_hash_t materialHash) const;
  uint32_t getReplacementMaterialHashUsageCount(XXH64_hash_t materialHash) const;
  void clearFrameReplacementMaterialHashes();

  // Mesh hash tracking
  void trackMeshHash(XXH64_hash_t meshHash);
  bool isMeshHashUsedThisFrame(XXH64_hash_t meshHash) const;
  uint32_t getMeshHashUsageCount(XXH64_hash_t meshHash) const;
  void clearFrameMeshHashes();

  Rc<DxvkSampler> patchSampler( const VkFilter filterMode,
                                const VkSamplerAddressMode addressModeU,
                                const VkSamplerAddressMode addressModeV,
                                const VkSamplerAddressMode addressModeW,
                                const VkClearColorValue borderColor);

  void requestTextureVramFree();
  void requestVramCompaction();
  void manageTextureVram();

  bool isThinOpaqueMaterialExist() const;
  bool isSssMaterialExist() const;

  bool isAntiCullingSupported() const { return m_isAntiCullingSupported; }

public:
  // NV-DXVK [Phase2b]: public — the instance manager's worker-phase code reads
  // ShardedDrawInfo::geomResult as this enum to predict post-bake state.
  enum class ObjectCacheState
  {
    kUpdateInstance = 0,
    kUpdateBVH = 1,
    KBuildBVH = 2,
    kInvalid = -1
  };

  // NV-DXVK [Phase2b]: one entry of the flush-side batch — parallel views into
  // the d3d11 arena's DrawWorkItems (the arena type is private to d3d11_rtx.cpp).
  struct ShardedDrawBatchItem {
    DrawCallState* dcs = nullptr;
    ShardedDrawInfo* info = nullptr;
  };
  // (t_shardedConsume — the CS-side consume pointer — is declared after the
  // class; see the definition comment in rtx_scene_manager.cpp.)
  // The object stages of the frame graph, see ARCHITECTURE_JOBS.md: look, admit, update, tail.
  void processDeferredDrawBatch(std::vector<ShardedDrawBatchItem>& batch);

private:
  // Handles conversion of geometry data coming from a draw call, to the data used by the raytracing backend
  template<bool isNew>
  ObjectCacheState processGeometryInfo(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas);

  // NV-DXVK [Phase2b]: the geometry cache-state DECISION, extracted from
  // processGeometryInfo so the flush-side shard (which cannot record GPU work)
  // and the CS-side record (processGeometryInfo itself) share ONE
  // implementation. Pure function of (drawCallState, inOutGeometry) — both are
  // stable between the two call sites by the drain contract, so the two sides
  // cannot disagree.
  template<bool isNew>
  static ObjectCacheState computeGeometryCacheState(const DrawCallState& drawCallState, const RaytraceGeometry& inOutGeometry, bool* outForcedByPendingSrcBake = nullptr);

  // NV-DXVK [Phase2b]: shard-task body for one arena item (geom decide/apply +
  // instance work), and the ordered-tail continuation for items whose find
  // deferred. Defined in rtx_scene_manager.cpp.
  void runShardedDrawItem(ShardedDrawBatchItem& item, bool& geometryKept);
  void runShardedDrawTail(ShardedDrawBatchItem& item);

  // Consumes a draw call state and updates the scene state accordingly
  // replacementInstance is null for a game draw: only asset replacements and
  // remix API draws are tracked per draw call (see submitDrawState).
  // materialData is non-const because the instance manager may patch it.
  RtInstance* processDrawCallState(const Rc<DxvkContext>& ctx,
                                   const DrawCallState& blasInput,
                                   MaterialData& materialData,
                                   ReplacementInstance* replacementInstance,
                                   RtInstance* existingInstance = nullptr,
                                   const RtxParticleSystemDesc* pParticleSystemDesc = nullptr);

  // With cacheResult false, the material bypasses the per-frame surface material cache.
  // A non-null pOutSubsurfaceMaterial receives the subsurface material instead of the extension cache,
  // and the returned material refers to it through subsurfaceMaterialIndexOverride.
  // With hasTexcoordsOverride, textures are tracked even when the draw call has no texture coordinates.
  RtSurfaceMaterial createSurfaceMaterial(const MaterialData& renderMaterialData,
                                          const DrawCallState& drawCallState,
                                          uint32_t* out_indexInCache = nullptr,
                                          bool cacheResult = true,
                                          bool hasTexcoordsOverride = false,
                                          uint32_t subsurfaceMaterialIndexOverride = SURFACE_INDEX_INVALID,
                                          std::optional<RtSubsurfaceMaterial>* pOutSubsurfaceMaterial = nullptr);

  // Binds newGeoData's buffers to bindless slots and retires the slots that
  // oldGeoData held and newGeoData no longer does. oldGeoData is the cached
  // geometry as it stood before this bake, so the two together say exactly which
  // buffers the geometry let go of.
  void updateBufferCache(const RaytraceGeometry& oldGeoData, RaytraceGeometry& newGeoData);

  // Retires every bindless slot this geometry holds. Used when the geometry
  // itself is going away with its BlasEntry.
  void retireGeometryBufferSlots(const RaytraceGeometry& geoData);

  // Retain / release all resources associated with the surface material at the given cache index:
  // texture ref counts (via RtxTextureManager) and scene-wide feature counts (POM, SSS, thin-opaque).
  // Called when an instance's bound material changes or the instance is destroyed.
  void retainSurfaceMaterial(uint32_t matIdx);
  void releaseSurfaceMaterial(uint32_t matIdx);

  RtTranslucentSurfaceMaterial createTranslucentSurfaceMaterial(const TranslucentMaterialData& translucentMaterialData,
                                                                uint32_t samplerIndex,
                                                                bool hasTexcoords);
  Rc<DxvkSampler> getOrCreateExternalSampler();

  // Propagate the BLAS's current geometry buffer indices/strides/formats to all
  // currently-linked instances.
  void syncLinkedInstances(BlasEntry* pBlas);

  // Retire a geometry's bindless buffer slots and forget their indices.
  void unregisterGeometryBuffers(RaytraceGeometry& geo);

  // Retire every BlasEntry's buffer slots and check that no slot is left owned.
  // Called from clear() to detect registration/retire imbalances before wiping the table.
  void verifyAndReleaseBufferCache();

  // Called whenever a new BLAS scene object is added to the cache
  ObjectCacheState onSceneObjectAdded(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas);
  // Called whenever a BLAS scene object is updated
  ObjectCacheState onSceneObjectUpdated(Rc<DxvkContext> ctx, const DrawCallState& drawCallState, BlasEntry* pBlas);
  // Called whenever a BLAS scene object is destroyed: retires its buffer slots
  // and marks every linked instance for GC.
  void onSceneObjectDestroyed(const BlasEntry& pBlas);
  // Called whenever a new instance has been added to the database
  void onInstanceAdded(RtInstance& instance);
  // Called whenever instance metadata is updated
  void onInstanceUpdated(RtInstance& instance, const DrawCallState& drawCall, const MaterialData* material, const bool hasTransformChanged, const bool hasVerticesdChanged, const bool isFirstUpdateThisFrame);
  // Called whenever an instance has been removed from the database
  void onInstanceDestroyed(RtInstance& instance);

  void drawReplacements(Rc<DxvkContext> ctx, const DrawCallState* input, const std::shared_ptr<const ReplacementBucket>& pReplacements, MaterialData& renderMaterialData, ReplacementInstance* replacementInstance);

  // The material that drawReplacements gives a replacement mesh, or nullptr if it keeps the one the previous meshes drew with.
  static const MaterialData* getReplacementMeshMaterial(const AssetReplacement& replacement);

  // Records with the BLAS build budget that the replacement geometry an instance draws has a BLAS in this frame.
  void markReplacementGeometryResident(RtInstance& instance);

  // Build the per-replacement DrawCallState used by both the dynamic (drawReplacements) and
  // preserve (syncPreservedReplacementMeshesState) paths so they always feed the same input
  // into the BlasEntry / processDrawCallState. Returns std::nullopt for replacement types
  // that don't drive a mesh draw (lights, graphs).
  // Static member so the friendship of SceneManager with DrawCallState carries through.
  static std::optional<DrawCallState> buildReplacementMeshDrawCallState(
      const DrawCallState& input,
      const AssetReplacement& replacement);

  // A drawn replacement registers its host VB and a BLAS build/refit acquires the VRAM copy of it.
  // Cached draw state keeps the host geometry, so AssetReplacements::garbageCollect() can demote the replacement.
  void registerReplacement(const DrawCallState& state, const std::shared_ptr<MeshReplacement>& replacement);
  // Returns the geometry with its vertex attributes in device local memory.
  // Returns nullptr when the draw is not a registered replacement or its promotion fails.
  std::shared_ptr<const RasterGeometry> promoteReplacement(const Rc<DxvkContext>& ctx, const DrawCallState& state);
  // Keyed by the replacement's geometry, which the replacement draw call state points at.
  // Cleared at the end of every frame.
  std::unordered_map<const RasterGeometry*, std::shared_ptr<MeshReplacement>> m_geo2replacement;

  // Minimal per-frame work for the preserve path (unchanged / anti-culled draws).
  // When pInput is set (preserve replacement draw path), also runs the ray-portal refresh
  // via processRayPortalData on the cached RtSurfaceMaterial.
  void preserveInstance(
      RtInstance& instance,
      const DrawCallState* pInput = nullptr);

  // Lights and graph prims for mesh replacements (drawReplacements / dynamic path).
  void processReplacementLights(const DrawCallState* input, const ReplacementBucket* pReplacements, ReplacementInstance* replacementInstance);
  void processReplacementGraphs(Rc<DxvkContext> ctx, const DrawCallState* input, const ReplacementBucket* pReplacements, ReplacementInstance* replacementInstance);

  // Preserve path: minimal work to keep replacement meshes, lights, and graphs alive (buffer cache, textures, light touch, bbox).
  void preserveReplacementInstance(
      Rc<DxvkContext> ctx,
      const DrawCallState& input,
      const std::shared_ptr<const ReplacementBucket>& pReplacements,
      ReplacementInstance* replacementInstance);

  void trackObjectPickingMeta(const DrawCallState& drawCallState, ObjectPickingValue objectPickingValue);

  // Refreshes BlasEntry::input and per-instance draw state on the preserve path (matches drawReplacements'
  // DrawCallState wiring).
  void syncPreservedReplacementMeshesState(
      const DrawCallState& input,
      const ReplacementBucket* pReplacements,
      ReplacementInstance* replacementInstance);

  void createEffectLight(Rc<DxvkContext> ctx, const DrawCallState& input, const RtInstance* instance);

  // Print all RtInstances for debugging
  void printAllRtInstances();
  
  MaterialData determineMaterialData(const MaterialData* overrideMaterialData, const DrawCallState& input) const;

  // The per-draw fog discovery -- first sighting of a fog state this frame, its
  // replacement material, and the first unreplaced fog becoming m_fog. ONE copy,
  // called by submitDrawState, the Phase2b pre-pass and the resident skip.
  void registerFogState(const DrawCallState& input);

  // NV-DXVK slice 7: the serve decision for one draw the gate predicted
  // unchanged, shared by the flush-side pre-pass and the CS skip. commit=false
  // is the probe (verify); commit=true is the touch, and on success the draw's
  // primitive is noted as observed -- a served draw is still an observation of
  // its object, and RenderObjectDB would otherwise retire it after quietFrames.
  ResidentScene::ServeVerdict residentServe(const DrawCallState& dcs, uint32_t frame);

  const uint32_t kInvalidMaterialCacheIndex = UINT32_MAX;
  bool m_enqueueDelayedClear = false;
  bool m_previousFrameSceneAvailable = false;

  RtxGlobals m_globals;

  // Hash/Cache's
  InstanceManager m_instanceManager;
  AccelManager m_accelManager;
  BlasBuildBudget m_blasBuildBudget {};
  LightManager m_lightManager;
  GraphManager m_graphManager;
  RayPortalManager m_rayPortalManager;
  BindlessResourceManager& m_bindlessResourceManager;   // owned by DxvkObjects
  std::unique_ptr<OpacityMicromapManager> m_opacityMicromapManager;

  DrawCallCache m_drawCallCache;

  CameraManager m_cameraManager;

  VisibleSetExporter m_visibleSetExporter;

  std::unique_ptr<AssetReplacer> m_pReplacer;

  std::unique_ptr<TerrainBaker> m_terrainBaker;
  std::unique_ptr<RtxSkyCompositor> m_skyCompositor;

  std::unique_ptr<GpuResidentScene> m_gpuResidentScene;

  FogState m_fog;
  fast_unordered_cache<FogState> m_fogStates;
  std::mutex m_startInMediumMaterialMutex;
  std::optional<MaterialData> m_pendingStartInMediumMaterial;
  bool m_pendingClearStartInMediumMaterial = false;
  std::optional<MaterialData> m_persistentStartInMediumMaterial;
  uint32_t m_startInMediumMaterialIndex = SURFACE_INDEX_INVALID;
  uint32_t m_fogStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
  uint32_t m_externalStartInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
  uint32_t m_startInMediumMaterialIndex_inCache = kInvalidMaterialCacheIndex;
  uint32_t m_lastResolvedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
  uint32_t m_lastUploadedStartInMediumMaterialIndexInCache = kInvalidMaterialCacheIndex;
  // The water that sludge opens into, uploaded after the camera medium.
  uint32_t m_sludgeWaterMaterialIndex = SURFACE_INDEX_INVALID;
  uint32_t m_sludgeWaterMaterialIndex_inCache = kInvalidMaterialCacheIndex;
  uint32_t m_lastUploadedSludgeWaterMaterialIndexInCache = kInvalidMaterialCacheIndex;

  // TODO: Move the following resources and getters to RtResources class
  Rc<DxvkBuffer> m_surfaceMaterialBuffer;
  Rc<DxvkBuffer> m_surfaceMaterialExtensionBuffer;
  Rc<DxvkBuffer> m_volumeMaterialBuffer;
  // NV-DXVK [GpuScene] slice 8: delta mirrors for the three material tables.
  // The surface-material table is indexed by the persistent surface slots, so
  // it inherits their stability; the extension and volume tables are indexed
  // by material-cache slot. All three used to be rebuilt into a fresh heap
  // vector and uploaded whole every frame -- the "unchanged scene" skip that
  // guarded them never fires in this fork (wasSceneUnchangedThisFrame is
  // hard-false, see mergeInstancesIntoBlas).
  DeltaUploadTable m_surfaceMaterialDelta { uint32_t(kSurfaceMaterialGPUSize), "material" };
  DeltaUploadTable m_surfaceMaterialExtensionDelta { uint32_t(kSurfaceMaterialGPUSize), "materialExt" };
  DeltaUploadTable m_volumeMaterialDelta { uint32_t(kVolumeMaterialGPUSize), "volume" };
  bool m_surfaceMaterialBufferReplaced = false;
  bool m_surfaceMaterialExtensionBufferReplaced = false;
  bool m_volumeMaterialBufferReplaced = false;
  // Slice 8b: what each surface-material slot was last PACKED from. The bytes
  // are a pure function of the cache entry (index + its content generation),
  // the slot index and the material globals epoch, so equal inputs prove equal
  // bytes without packing. Same verify / sample / quarantine discipline as the
  // surface table (AccelManager::uploadSurfaceData).
  struct MaterialSlotInputs {
    uint32_t matIndex = UINT32_MAX;
    uint32_t matGen = 0;
  };
  std::vector<MaterialSlotInputs> m_matSlotInputs;
  uint64_t m_matGlobalsEpoch = 0;
  uint32_t m_matPackFrame = 0;
  struct MaterialPackStats {
    uint64_t predicted = 0;
    uint64_t kept = 0;
    uint32_t skipFail = 0;    // CUMULATIVE. Must stay 0.
    bool quarantined = false;
  } m_matPack;
  uint32_t m_gpuSceneLastLogFrame = 0u;
  void logGpuSceneStats();

  // CPU-side buffers to avoid per-frame allocations and page-faults in fresh pages. For performance.
  // NOTE: not zeroed, like AccelManager's surface data: the GPU never reads padding, which release builds leave unwritten.
  std::vector<unsigned char> m_scratchSurfaceMaterialsGPUData;
  std::vector<unsigned char> m_scratchSurfaceMaterialExtensionsGPUData;
  std::vector<unsigned char> m_scratchVolumeMaterialsGPUData;

  uint32_t m_activePOMCount = 0;
  
  float m_uniqueObjectSearchDistance = 1.f;

  struct DrawCallMetaInfo {
    XXH64_hash_t legacyTextureHash { kEmptyHash };
    XXH64_hash_t legacyTextureHash2 { kEmptyHash };
  };
  struct DrawCallMeta {
    constexpr static inline uint8_t MaxTicks = 2;
    std::unordered_map<ObjectPickingValue, DrawCallMetaInfo> infos[MaxTicks] {};
    bool ready[MaxTicks] {};
    uint8_t ticker {};
    dxvk::mutex mutex {};
  } m_drawCallMeta {};

  // TODO: expand to many different
  Rc<DxvkSampler> m_externalSampler = nullptr;

  std::atomic_bool m_forceFreeTextureMemory = false;
  std::atomic_bool m_forceFreeUnusedDxvkAllocatorChunks = false;
  std::atomic_bool m_clearRequested = false;

  // NV-DXVK [Perf.ChunkTrim] (2026-08-06): when the automatic empty-chunk trim
  // last ran, for rtx.autoFreeUnusedChunksCooldownMs. Only ever touched from
  // SceneManager::manageTextureVram on the frame-end thread, so it needs no
  // synchronisation -- unlike the two force atomics above, which are set from
  // the UI thread. time_point::min() means "never trimmed", which makes the
  // first qualifying frame fire immediately rather than waiting out a cooldown
  // measured from process start.
  std::chrono::steady_clock::time_point m_lastChunkTrimTime =
    std::chrono::steady_clock::time_point::min();

  // NV-DXVK [Perf.ChunkTrim]: slack level at which an automatic trim last found
  // NOTHING to free, or 0 when the last one was productive. Suppresses further
  // attempts until slack grows past it -- see the back-off reasoning in
  // SceneManager::manageTextureVram. Same thread as m_lastChunkTrimTime.
  VkDeviceSize m_fruitlessTrimSlack = 0;

  // NV-DXVK: latest captured engine c_gameTime — see setEngineGameTime
  // comment above. Default 0 → before any draw of the screen-space
  // emissive pattern fires, the slang samples at the constant baseline
  // (translate × 0 = no offset), which matches native at game-time-zero.
  std::atomic<float> m_engineGameTime { 0.0f };

  // NV-DXVK: latest captured TF2 cloud fog params — see setTf2CloudFog.
  mutable std::mutex m_tf2CloudFogMutex;
  Tf2CloudFogParams m_tf2CloudFog;

  uint32_t m_thinOpaqueCount = 0;
  uint32_t m_sssCount = 0;

  bool m_isAntiCullingSupported = true;

  // Matches RtxTextureManager::m_textureCacheGeneration after a completed frame's texture
  // registrations. Updated once per frame in onFrameEnd (before manageTextureVram). Left
  // stale when manageTextureVram clears the cache so the next frame is all-dynamic.
  uint32_t m_textureCacheGenerationValidForPreserve = 0;

  // Replacement material hash tracking for current frame (hash -> count)
  std::unordered_map<XXH64_hash_t, uint32_t> m_currentFrameReplacementMaterialHashes;

  // Mesh hash tracking for current frame (hash -> count)
  std::unordered_map<XXH64_hash_t, uint32_t> m_currentFrameMeshHashes;

  // NV-DXVK [MatChurn]: material/texture identity churn, measured per frame.
  //
  // WHY THIS EXISTS. The flicker survives every geometry-side elimination and
  // is present in RAW ALBEDO (debugViewIdx=32) while the per-pixel vertex-shader
  // view (861) stays rock steady: the same surface is hit and resolved every
  // frame but returns a different albedo. The only remaining chain is
  // surface -> material -> texture, and material identity in this fork is
  // derived from the DxvkImage POINTER, which the game's texture streaming
  // recreates while the object is still on screen. That predicts a continuous,
  // camera-independent stream of NEW material and texture identities for
  // objects that never move - which is what these counters measure.
  //
  // Everything is a monotonic counter sampled once per frame and diffed against
  // the previous sample, so a per-frame rate needs no reset and no coordination
  // with frame boundaries. Aggregate only, one line per frame: per-draw logging
  // has repeatedly heisen-masked this artifact by slowing the CS thread.
  //
  // Read it as: in a steady scene with a still camera, matNew / texNew / imgNew
  // should all be 0. Any of them running hot continuously IS the churn, and the
  // frames where they spike are joinable by f= against the on-screen flick.
  struct MaterialChurnSample {
    uint64_t matLookups = 0;   // createSurfaceMaterial calls
    uint64_t matPreMiss = 0;   // ...that missed the per-frame pre-creation map
    uint64_t matInserts = 0;   // ...that produced a brand new material index
    uint64_t matExtInserts = 0;// new subsurface-extension material indices
    uint64_t matClears = 0;    // SceneManager::clear() wiped the material cache
    uint64_t samplerInserts = 0;
    uint64_t texInserts = 0;   // new bindless texture slots
    uint64_t texFrees = 0;
    uint64_t texClears = 0;
    // NV-DXVK [stable buffer identity]: the same four events on the BUFFER
    // table. In a settled scene all four are flat, which is the statement that
    // buffer identity is stable. bufNew climbing frame after frame in a still
    // scene means the same real buffer is being handed a new slot repeatedly,
    // and it is the number that would have exposed the tape immediately.
    uint64_t bufInserts = 0;   // new bindless buffer slots
    uint64_t bufRetires = 0;   // slots whose owner let go of the buffer
    uint64_t bufFrees = 0;     // retired slots the reclaim sweep handed back
    uint64_t bufRevives = 0;   // retired slots claimed again before being freed
    uint64_t imgStamps = 0;    // new game DxvkImages entering the material path
    uint64_t mtQueued = 0;
    uint64_t mtDemoteReq = 0;
    uint64_t mtVidMem = 0;
    uint64_t mtViewSwaps = 0;
    uint64_t mtFailed = 0;
    bool valid = false;        // false until the first sample is taken
  };
  MaterialChurnSample m_prevChurn;

  // The two counters above that have no home in a cache object: how many times
  // createSurfaceMaterial ran this session, and how many of those had to build a
  // material from scratch because m_preCreationSurfaceMaterialMap (cleared every
  // frame) had no entry. The ratio is the per-frame dedup rate; the INSERT count
  // into m_surfaceMaterialCache is the part that should be zero in a steady scene.
  // NV-DXVK [Phase2b]: last frame's final m_bufferCache slot count, captured in
  // onFrameEnd. The pre-pass admission gate on the game thread reads it to
  // predict the overflow cliff, and it reads this snapshot rather than the live
  // count because the count is written on the CS thread, after the flush.
  uint32_t m_bufferCacheLastFrameCount = 0;

  // NV-DXVK [Phase2b]: atomics — createSurfaceMaterial's memo-hit path now runs
  // on workers, and these are bumped there. Relaxed increments; readers use
  // .load() at the [MatChurn] emit.
  std::atomic<uint64_t> m_matLookupCount { 0 };
  std::atomic<uint64_t> m_matPreMissCount { 0 };

  void logMaterialChurn();

  // The game's lamps, handed over once per frame
  struct ConvertedLight {
    std::optional<RtLight> rtLight; // empty if the light could not be converted
    std::shared_ptr<const ReplacementBucket> pReplacements;
    // Per replacement: the merged and transformed light, empty if not a light
    std::vector<std::optional<RtLight>> replacementLights;
    AxisAlignedBoundingBox replacementBoundingBox;
    RtxLegacyLight from;            // what it was made of,
    uint32_t options = UINT32_MAX;  // and under which options (RtxOptionImpl::getChangeCount)
    bool same = false;              // as in the last frame
  };
  std::vector<RtxLegacyLight> m_queuedLights;
  struct PlainMaterial {
    std::shared_ptr<MaterialData> material;
    std::atomic<uint32_t> lastFrame { 0u };
  };
  std::unordered_map<XXH64_hash_t, PlainMaterial> m_plainMaterials;   // by LegacyMaterialData::getOpaqueConversionKey
  uint32_t m_plainMaterialOptions = UINT32_MAX;                       // and the options they were made under
  std::array<uint32_t, size_t(ResidentScene::ServeVerdict::kCount)> m_notServed = {};   // by reason, for the log
  uint32_t m_notServedFrames = 0;
  std::vector<ConvertedLight> m_convertedLights;   // by place in the queue: a lamp that did not change is not made again
  void addQueuedLights();
  void convertLight(const RtxLegacyLight& light, ConvertedLight& converted) const;
  void addLight(const RtxLegacyLight& light, const ConvertedLight& converted);
  jobs::Counter m_freeing;

  DrawCallTracker m_drawCallTracker;
};

// NV-DXVK [Phase2b]: the CS-side consume pointer — non-null only while
// RtxContext::commitGeometryToRT is executing a batched draw's lambda on
// dxvk-cs; submitDrawState / processDrawCallState read it to take the slim
// (consume-precomputed) path when its route is kSharded. Defined in
// rtx_scene_manager.cpp.
extern thread_local ShardedDrawInfo* t_shardedConsume;

}  // namespace nvvk
