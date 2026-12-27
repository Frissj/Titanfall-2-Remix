/*
* Copyright (c) 2022-2023, NVIDIA CORPORATION. All rights reserved.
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
#include <algorithm>
#include <atomic>
#include <cfloat>
// NV-DXVK [Perf.Report]: [Perf.Merge] is the largest component of the serial
// once-per-frame chunk on dxvk-cs.
#include "rtx_live_state.h"
#include "rtx_perf_report.h"
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#include <assert.h>
#include <fstream>
#include <ctime>
#include <chrono>
#include <unordered_set>
#include <unordered_map>
#include <array>
#include <string>
#include <algorithm>
#include "../../util/util_filesys.h"

#include "rtx.h"
#include "rtx_context.h"
#include "rtx_opacity_micromap_manager.h"
#include "rtx_scene_manager.h"
#include "rtx_accel_manager.h"
#include "rtx_debug_probes.h"
#include "rtx_point_instancer_system.h"
// NV-DXVK [perf]: RtCamera must be complete for the [Perf.TlasOverlap] probe's
// getPosition/getDirection; it arrives transitively today, but the probe should
// not depend on that.
#include "rtx_camera_manager.h"

#include "rtx_cb_types.h"
#include "../../util/util_global_time.h"
#include "rtx_matrix_helpers.h"
#include "rtx_skipping_writer.h"

#include "dxvk_scoped_annotation.h"
#include "rtx_options.h"
#include "rtx_mesh_trace.h"
#include "rtx_crash_probe.h"

#include "rtx/pass/instance_definitions.h"
#include "rtx/concept/billboard.h"

#include "rtx/pass/common_binding_indices.h"

namespace dxvk {

  // NV-DXVK [BlasLifecycle]: defined in rtx_camera_manager.cpp; lets the
  // [MtnPIAdd] probe gate its per-batch logging to gameplay frames.
  namespace tf2 {
    extern std::atomic<uint32_t> g_engineHookCaptureCount;
    // How much further than normal the engine keeps its static props while the player zooms in. Read by nativePropGatherHook (d3d11_rtx.cpp).
    std::atomic<float> g_propFadeScale { 1.0f };
  }

  // Make this static and not a member of AccelManager to make it safe updating the count from ~PooledBlas()
  static int g_blasCount = 0;

  static Vector3 g_propFadeCamera;   // what RtSurface::fadeDistance is measured from

  // [BulkPush] Per-vsHash tally of pushes into m_reorderedSurfaces.
  // Why: HANDOFF_TF2_SUBVIEW_STALE_PARTIAL.md identifies a table-collapse
  // event (~8700 entries -> ~240 between frames) as the unresolved cause of
  // intermittent stale rectangles. This probe attributes which vertex
  // shader is bulking the ordered-surface table on the spike frames so we
  // can identify the PointInstancer / billboard / fanout entity creating
  // ~8500 slots when present. Cleared at the start of mergeInstancesIntoBlas;
  // dumped at the end iff m_reorderedSurfaces.size() > 1000. Single-threaded
  // (CS thread; addBlas is only called from inside mergeInstancesIntoBlas).
  namespace {
    struct BulkPushStat {
      uint32_t pushes = 0;
      uint32_t lastPrimCount = 0;
      const char* lastSite = "?";
    };
  }
  static livestate::LiveCache<std::unordered_map<uint64_t, BulkPushStat>> g_bulkPushTally;

  static inline void tallyReorderedPush(RtInstance* instance, const char* site) {
    // NV-DXVK [perf] 2026-08-07: gated on rtx.logGeomDiag (default off), which
    // is the same gate the [SpawnGeomDiag.*] family this probe belongs to
    // already uses, and which mergeInstancesIntoBlas reads once as geomDiagOn.
    //
    // It was unconditional, and it is not cheap: m_reorderedSurfaces takes
    // ~8,305 pushes per frame ([Perf.PrepScene] surf=8305) across three call
    // sites, and each one does a getBlas() pointer chase plus an
    // unordered_map lookup-or-insert on g_bulkPushTally. That is ~8.3k hash
    // operations per frame on dxvk-cs, the thread the frame is sized by.
    //
    // AND ITS OUTPUT IS BEING THROWN AWAY. "[BulkPush]" is in the conf's
    // rtx.logDenyTags list, so log.cpp drops the line the tally exists to
    // produce -- the exact failure PERF_INSTRUMENTATION_MAP sec 4d warns
    // about: the code ran and paid for it and nothing was emitted. The dump
    // fires every frame too, since its threshold is size() > 1000 against
    // ~8,305 actual pushes.
    //
    // The investigation it was built for (HANDOFF_TF2_SUBVIEW_STALE_PARTIAL,
    // the ~8700 -> ~240 table collapse) is closed. Re-enable with
    // rtx.logGeomDiag AND remove [BulkPush] from logDenyTags -- both, or it
    // still prints nothing.
    if (!RtxOptions::logGeomDiag()) { return; }

    uint64_t vsHash = 0;
    uint32_t primCount = 0;
    if (instance != nullptr) {
      BlasEntry* be = instance->getBlas();
      if (be != nullptr) {
        vsHash = static_cast<uint64_t>(
          be->input.getTransformData().vertexShaderHash);
        if (!be->buildRanges.empty()) {
          primCount = be->buildRanges[0].primitiveCount;
        }
      }
    }
    auto& s = g_bulkPushTally[vsHash];
    ++s.pushes;
    s.lastPrimCount = primCount;
    s.lastSite = site;
  }

  AccelManager::AccelManager(DxvkDevice* device)
    : CommonDeviceObject(device)
    , m_gpuCrashRecorder(
        device->config().enableGpuCrashState,
        device->config().enableGpuCrashStateBufferRetention)
    // Note: The scratch buffer's device address must be aligned to the minimum alignment required by the Vulkan runtime, otherwise
    //    // even if scratch allocation offsets are aligned they may add to a device address which will mess up this alignment (the alignment
    //    // requirement in Vulkan applies to the scratch buffer's device address, not just an offset as the name may imply). The lack of
    //    // this alignment override created issues on Intel GPUs where the min scratch alignment is 128 bytes but the underlying buffer was
    //    // only allocated with a 64 byte alignment.
    //    // Note: This could use the value of m_scratchAlignment, but this is duplicated to avoid potential future initialization order issues.
    , m_scratchAlignment(device->properties().khrDeviceAccelerationStructureProperties.minAccelerationStructureScratchOffsetAlignment) {
  }

  void AccelManager::clear(DxvkContext* ctx) {
    m_gpuCrashRecorder.clear();
    m_blasPool.clear();
    m_mergedBucketBlas.clear();
    // NV-DXVK [Perf.MergeP]: the persistent buckets hold RtInstance*/device
    // addresses from the torn-down scene -- never let a post-clear frame
    // sequence-match against them.
    m_persistBuckets.clear();
    m_persistMembers.clear();
    m_persistValid = false;

    // Releases the BLASes of the cleared scene that compaction and the fast path hold.
    // Command lists still track the ones that submitted work uses.
    m_activeDynamicBlases.clear();
    // Drops the cleared scene's surfaces, so that a frame without instances does not trace the TLAS that references the released BLASes.
    // The surface buffer itself is released below, once the context no longer binds it.
    m_reorderedSurfaces.clear();
    m_pointInstancerBatches.clear();
    memset(m_pointInstancerSlotsPerType, 0, sizeof(m_pointInstancerSlotsPerType));
    m_compactionWrites.clear();
    for (const Rc<BlasCompactionQueries>& queries : m_compactionQueries) {
      queries->blases.clear();
    }
    m_compactionQueries.clear();
    m_retiredBlas.clear();
    m_uncompactedBlasBytes = 0;

    // Invalidate incremental rebuild cache
    m_cachedBuckets.clear();
    m_instanceBucketIndex.clear();
    m_cachedDynamicBlasEntries.clear();
    resetUniqueDynamicBlasGroups();
    m_lastProcessedGeneration = UINT64_MAX;
    m_ommBindPending = false;

    // NV-DXVK [GpuScene]: the runs name instances of the torn-down scene, and the
    // surface and instance buffers are released below, so the mirrors stop
    // vouching for what the device holds.
    m_surfaceSlots.clear();
    m_reorderedSurfaces.clear();
    m_reorderedSurfacesFirstIndexOffset.clear();
    m_surfaceDelta.invalidateAll();
    m_slotInputs.clear();
    m_transformDelta.invalidateAll();
    m_instanceDelta.invalidateAll();
    for (int t = 0; t < Tlas::Count; ++t) {
      m_tlasInstSig[t].clear();
      m_tlasPiSlotsLast[t] = 0u;
      m_tlasPiSigLast[t] = 0ull;
      m_tlasLastFlags[t] = 0u;
      m_tlasTopologySame[t] = false;
      m_tlasRefitRun[t] = 0u;
      // [SceneCull]: the sources name buckets m_persistBuckets just freed.
      m_mergedSources[t].clear();
    }
    m_sceneCull.invalidate();
    m_prefixSumHeldCurrent.clear();
    m_prefixSumHeldLast.clear();
    uploadSurfaceDataFuncState.uploadedSurfaceIndexMapping.clear();

    // The context may still bind these, so keep them until releaseClearedBindings() can unbind the matching slots.
    // Without a context, that happens once the render context calls it.
    if (m_vkInstanceBuffer != nullptr) {
      m_clearedBuffers.push_back(std::move(m_vkInstanceBuffer));
    }
    if (m_surfaceBuffer != nullptr) {
      m_clearedBuffers.push_back(std::move(m_surfaceBuffer));
    }
    m_device->getCommon()->metaPointInstancerSystem().clear(m_clearedBuffers);
    m_vkInstanceBuffer = nullptr;
    m_surfaceBuffer = nullptr;
    for (uint32_t type = 0; type < Tlas::Count; ++type) {
      Tlas& tlas = m_device->getCommon()->getResources().getTLAS(Tlas::Type(type));
      for (Rc<DxvkAccelStructure>* pAccelStructure : { &tlas.accelStructure, &tlas.previousAccelStructure }) {
        if (*pAccelStructure != nullptr) {
          m_clearedAccelStructures.push_back(std::move(*pAccelStructure));
        }
        *pAccelStructure = nullptr;
      }
    }

    if (ctx != nullptr) {
      releaseClearedBindings(*ctx);
    }
  }

  // NV-DXVK [GpuScene] slice 8: acquire a persistent run and publish it into
  // the slot table (owner + firstIndex offset per slot). Every surface enters
  // the table through here; there is no other writer of m_reorderedSurfaces.
  uint32_t AccelManager::acquireSurfaceRun(uint64_t key, uint32_t count, RtInstance* uniformOwner,
                                           RtInstance* const* perSlotOwners,
                                           const uint32_t* firstIndexOffsets) {
    const uint32_t base = m_surfaceSlots.acquire(key, count, SURFACE_INDEX_MAX_VALUE);
    if (base == SurfaceSlotTable::kNoSlot) {
      return base;
    }

    const uint32_t hw = m_surfaceSlots.highWater();
    if (m_reorderedSurfaces.size() < hw) {
      m_reorderedSurfaces.resize(hw, nullptr);
      m_reorderedSurfacesFirstIndexOffset.resize(hw, 0u);
    }

    const bool verify = RtxOptions::GpuScene::verify();
    if (verify && m_slotClaimEpoch.size() < hw) {
      m_slotClaimEpoch.resize(hw, 0u);
    }

    for (uint32_t i = 0; i < count; ++i) {
      const uint32_t slot = base + i;
      if (verify) {
        // THE DOUBLE-CLAIM TRIPWIRE. The allocator never hands a live slot to a
        // second run within a walk; if it ever did, two surfaces would share one
        // slot and one of them would render with the other's data.
        if (m_slotClaimEpoch[slot] == m_slotClaimWalk) {
          ++m_gsVerify.doubleClaim;
          ++m_gsVerify.structFail;
        }
        m_slotClaimEpoch[slot] = m_slotClaimWalk;
      }
      m_reorderedSurfaces[slot] = (perSlotOwners != nullptr) ? perSlotOwners[i] : uniformOwner;
      m_reorderedSurfacesFirstIndexOffset[slot] = (firstIndexOffsets != nullptr) ? firstIndexOffsets[i] : 0u;
    }
    return base;
  }

  // NV-DXVK [GpuScene] slice 8, structural half of the gate. Every surface
  // index the TLAS will carry, and every PointInstancer range, must land on
  // slots this walk published. Runs after buildBlases (so bucket TLAS entries
  // exist) and before billboards are appended (their customIndex is a
  // billboard index, not a surface slot).
  void AccelManager::verifyGpuSceneStructure() {
    ++m_gsVerify.frames;
    const uint32_t slotCount = static_cast<uint32_t>(m_reorderedSurfaces.size());
    uint32_t bad = 0u, firstBadType = 0u, firstBadSlot = ~0u;

    for (int t = 0; t < Tlas::Count; ++t) {
      for (const VkAccelerationStructureInstanceKHR& inst : m_mergedInstances[t]) {
        ++m_gsVerify.tlasRefs;
        const uint32_t slot = inst.instanceCustomIndex & uint32_t(CUSTOM_INDEX_SURFACE_MASK);
        if (slot >= slotCount || m_reorderedSurfaces[slot] == nullptr) {
          if (bad == 0u) {
            firstBadType = uint32_t(t);
            firstBadSlot = slot;
          }
          ++bad;
        }
      }
    }
    for (const PointInstancerBatch& b : m_pointInstancerBatches) {
      ++m_gsVerify.piRanges;
      const uint64_t end = uint64_t(b.baseSurfaceIndex) + b.instanceCount;
      bool ok = end <= slotCount;
      if (ok) {
        const RtInstance* owner = m_reorderedSurfaces[b.baseSurfaceIndex];
        for (uint32_t i = 0; ok && i < b.instanceCount; ++i) {
          ok = (owner != nullptr) && (m_reorderedSurfaces[b.baseSurfaceIndex + i] == owner);
        }
      }
      if (!ok) {
        if (bad == 0u) {
          firstBadType = 100u + uint32_t(b.tlasType);
          firstBadSlot = b.baseSurfaceIndex;
        }
        ++bad;
      }
    }

    if (bad != 0u) {
      m_gsVerify.structFail += bad;
      // Unthrottled: a TLAS entry pointing at a slot nobody owns is a surface
      // rendered with a hole's (or another object's) data.
      Logger::warn(str::format(
        "[GpuScene] STRUCT-FAIL f=", m_device->getCurrentFrameId(),
        " bad=", bad,
        " first{type=", firstBadType, " slot=", firstBadSlot, "}",
        " slots=", slotCount,
        "  <- a TLAS surface index or PointInstancer range lands on a slot this walk did not publish"
        " (type>=100 = PointInstancer batch)"));
    }
  }

  void AccelManager::resetGpuSceneStats() {
    m_surfaceSlots.resetStats();
    m_surfaceDelta.resetStats();
    m_transformDelta.resetStats();
    m_gsVerify.frames = 0u;
    m_gsVerify.tlasRefs = 0u;
    m_gsVerify.piRanges = 0u;
    m_mergedBlasStats = MergedBlasStats();
    m_instanceDelta.resetStats();
    m_tlasRefitStats = TlasRefitStats();
    // Slice 8b: the window fields only; skipFail / failRows / quarantined are
    // the gate and stay cumulative.
    m_surfPack.frames = 0u;
    m_surfPack.predicted = 0u;
    m_surfPack.skipped = 0u;
    m_surfPack.scored = 0u;
  }

  // NV-DXVK [SceneCull] slice 9: the cull record of one CPU-owned TLAS entry.
  // A dynamic-BLAS entry records its BLAS's object box -- the shader applies the
  // entry's own transform, as the deleted CPU loop applied getTransform() -- so
  // a static entry's record never changes and never re-uploads. A merged
  // bucket's entry has an identity transform (its geometry is baked
  // world-space), so it records the union of its members' world boxes, each
  // served from the member's cullAabbCache (keyed on the raw transform bits and
  // the object box, as the CPU loop keyed it). A member without a BLAS or a
  // valid box leaves the whole bucket untested, i.e. kept: fail safe.
  void AccelManager::packSceneCullRecord(const MergedEntrySource& src, SceneCullRecord& record) {
    record = SceneCullRecord {};
    if (src.instance != nullptr) {
      const BlasEntry* blas = (src.blas != nullptr) ? src.blas : src.instance->getBlas();
      if (blas == nullptr) {
        return;
      }
      const AxisAlignedBoundingBox& box = blas->input.getGeometryData().boundingBox;
      if (!box.isValid()) {
        return;
      }
      record.boxMin = box.minPos;
      record.boxMax = box.maxPos;
      record.flags = SCENE_CULL_RECORD_TESTED
                   | (SceneCullPass::isSkinned(*blas) ? SCENE_CULL_RECORD_SKINNED : 0u);
      return;
    }
    if (src.bucket == nullptr || src.bucket->originalInstances.empty()) {
      return;
    }

    Vector3 lo {  FLT_MAX,  FLT_MAX,  FLT_MAX };
    Vector3 hi { -FLT_MAX, -FLT_MAX, -FLT_MAX };
    bool skinned = false;
    for (RtInstance* member : src.bucket->originalInstances) {
      const BlasEntry* blas = (member != nullptr) ? member->getBlas() : nullptr;
      if (blas == nullptr) {
        return;
      }
      const AxisAlignedBoundingBox& box = blas->input.getGeometryData().boundingBox;
      if (!box.isValid()) {
        return;
      }
      const auto& xf = member->getVkInstance().transform;
      RtInstance::CullAabbCache& cache = member->cullAabbCache;
      const bool hit = cache.valid
        && std::memcmp(cache.xform, xf.matrix, sizeof(cache.xform)) == 0
        && cache.boxMin.x == box.minPos.x && cache.boxMin.y == box.minPos.y && cache.boxMin.z == box.minPos.z
        && cache.boxMax.x == box.maxPos.x && cache.boxMax.y == box.maxPos.y && cache.boxMax.z == box.maxPos.z;
      if (!hit) {
        const Matrix4 o2w = member->getTransform();
        Vector3 clo {  FLT_MAX,  FLT_MAX,  FLT_MAX };
        Vector3 chi { -FLT_MAX, -FLT_MAX, -FLT_MAX };
        for (uint32_t c = 0; c < 8; ++c) {
          const Vector4 w4 = o2w * Vector4(
            (c & 1u) ? box.maxPos.x : box.minPos.x,
            (c & 2u) ? box.maxPos.y : box.minPos.y,
            (c & 4u) ? box.maxPos.z : box.minPos.z,
            1.0f);
          clo.x = std::min(clo.x, w4.x); chi.x = std::max(chi.x, w4.x);
          clo.y = std::min(clo.y, w4.y); chi.y = std::max(chi.y, w4.y);
          clo.z = std::min(clo.z, w4.z); chi.z = std::max(chi.z, w4.z);
        }
        std::memcpy(cache.xform, xf.matrix, sizeof(cache.xform));
        cache.boxMin = box.minPos;
        cache.boxMax = box.maxPos;
        cache.lo = clo;
        cache.hi = chi;
        cache.valid = true;
      }
      lo.x = std::min(lo.x, cache.lo.x); hi.x = std::max(hi.x, cache.hi.x);
      lo.y = std::min(lo.y, cache.lo.y); hi.y = std::max(hi.y, cache.hi.y);
      lo.z = std::min(lo.z, cache.lo.z); hi.z = std::max(hi.z, cache.hi.z);
      skinned = skinned || SceneCullPass::isSkinned(*blas);
    }
    record.boxMin = lo;
    record.boxMax = hi;
    record.flags = SCENE_CULL_RECORD_TESTED | (skinned ? SCENE_CULL_RECORD_SKINNED : 0u);
  }

  uint64_t AccelManager::bucketCompatKey(const BlasBucket& bucket) {
    BlasBucketKey key;
    key.instanceShaderBindingTableRecordOffset = bucket.instanceShaderBindingTableRecordOffset;
    key.customIndexFlags = bucket.customIndexFlags;
    key.instanceFlags = bucket.instanceFlags;
    key.instanceMask = bucket.instanceMask;
    key.usesUnorderedApproximations = bucket.usesUnorderedApproximations;
    key.isSubsurface = bucket.hasSssInstances;
    key.isChanging = bucket.isChanging;
    return static_cast<uint64_t>(BlasBucketKeyHash {}(key));
  }

  void AccelManager::releaseClearedBindings(DxvkContext& ctx) {
    if (m_clearedBuffers.empty() && m_clearedAccelStructures.empty()) {
      return;
    }

    const auto isClearedBuffer = [this](const DxvkBuffer* pBuffer) {
      return std::any_of(m_clearedBuffers.begin(), m_clearedBuffers.end(), [pBuffer](const Rc<DxvkBuffer>& cleared) { return cleared.ptr() == pBuffer; });
    };
    const auto isClearedAccelStructure = [this](const DxvkAccelStructure* pAccelStructure) {
      return std::any_of(m_clearedAccelStructures.begin(), m_clearedAccelStructures.end(),
                         [pAccelStructure](const Rc<DxvkAccelStructure>& cleared) { return cleared.ptr() == pAccelStructure; });
    };

    // Passes share slot numbers, so unbind only the slots that still hold a cleared object.
    // Command lists track their own references, so work in flight is not affected.
    for (uint32_t slot = 0; slot < MaxNumResourceSlots; ++slot) {
      const DxvkShaderResourceSlot& binding = ctx.getShaderResourceSlot(slot);
      if (binding.accelStructure != nullptr && isClearedAccelStructure(binding.accelStructure.ptr())) {
        ctx.bindAccelerationStructure(slot, nullptr);
      }
      if (binding.bufferSlice.defined() && isClearedBuffer(binding.bufferSlice.buffer().ptr())) {
        ctx.bindResourceBuffer(slot, DxvkBufferSlice());
      }
    }

    m_clearedBuffers.clear();
    m_clearedAccelStructures.clear();
  }

  void AccelManager::resetUniqueDynamicBlasGroups() {
    for (uint32_t i = 0; i < m_uniqueDynamicBlasCount; ++i) {
      m_uniqueDynamicBlas[i].blasEntry = nullptr;
      m_uniqueDynamicBlas[i].instances.clear();
    }
    m_uniqueDynamicBlasCount = 0;
    m_uniqueDynamicBlasIndex.clear();
  }

  void AccelManager::removeInstanceFromBucketCache(RtInstance* instance) {
    if (m_instanceBucketIndex.erase(instance) == 0) {
      return;
    }

    m_lastProcessedGeneration = UINT64_MAX;
  }

  void AccelManager::garbageCollection() {
    // Can be configured per game: 'rtx.numFramesToKeepBLAS'
    // Note: keep the BLAS for at least two frames so that they're alive for previous-frame TLAS access.
    const uint32_t numFramesToKeepBLAS = std::max(RtxOptions::enablePreviousTLAS() ? 2u : 1u, RtxOptions::numFramesToKeepBLAS());

    // Remove instances past their lifetime or marked for GC explicitly
    const uint32_t currentFrame = m_device->getCurrentFrameId();

    // Remove all pooled BLAS that haven't been used for a few frames
    for (uint32_t i = 0; i < m_blasPool.size();) {
      Rc<PooledBlas>& blas = m_blasPool[i];

      if (blas->frameLastTouched + numFramesToKeepBLAS < currentFrame) {
        // Put this BLAS to the end of the vector
        std::swap(blas, m_blasPool.back());
        // Remove the last element
        m_blasPool.pop_back();
        continue;
      }
      ++i;
    }

    // NV-DXVK [GpuScene]: a pin never outlives the pool's claim on its BLAS --
    // same predicate, so a pinned BLAS is always also a pool BLAS.
    for (auto it = m_mergedBucketBlas.begin(); it != m_mergedBucketBlas.end();) {
      MergedBucketBlas& entry = it->second;
      for (Rc<PooledBlas>& pinned : entry.pinned) {
        if (pinned != nullptr && pinned->frameLastTouched + numFramesToKeepBLAS < currentFrame) {
          pinned = nullptr;
        }
      }
      if (entry.pinned[0] == nullptr && entry.pinned[1] == nullptr &&
          entry.lastFrame + numFramesToKeepBLAS < currentFrame) {
        it = m_mergedBucketBlas.erase(it);
      } else {
        ++it;
      }
    }

    m_device->getCommon()->metaPointInstancerSystem().garbageCollect();
  }
  
  PooledBlas::PooledBlas() {
    ++g_blasCount;
    buildInfo.geometryCount = 0;
    buildInfo.pGeometries = nullptr;
  }

  PooledBlas::~PooledBlas() {
    if (buildInfo.pGeometries) {
      delete[] buildInfo.pGeometries;
      buildInfo.pGeometries = nullptr;
    }
    accelerationStructureReference = 0;
    accelStructure = nullptr;
    setBoundOmms({});
    --g_blasCount;
  }

  void PooledBlas::setBoundOmms(std::vector<Rc<DxvkOpacityMicromap>>&& omms) {
    for (const Rc<DxvkOpacityMicromap>& omm : omms) {
      ++omm->blasPinCount;
    }
    for (const Rc<DxvkOpacityMicromap>& omm : m_boundOmms) {
      --omm->blasPinCount;
    }
    m_boundOmms = std::move(omms);
  }

  // Keep a copy of the build info to validate it for potential updateability
  static void copyAccelerationStructureBuildGeometryInfo(const VkAccelerationStructureBuildGeometryInfoKHR& srcInfo, VkAccelerationStructureBuildGeometryInfoKHR& dstInfo)
  {
    const VkAccelerationStructureGeometryKHR* pGeometries = dstInfo.pGeometries;
    if (srcInfo.pGeometries) {
      if (srcInfo.geometryCount != dstInfo.geometryCount) {
        if (pGeometries) {
          delete[] pGeometries;
        }
        pGeometries = new VkAccelerationStructureGeometryKHR[srcInfo.geometryCount];
      }
      std::memcpy((void*) pGeometries, srcInfo.pGeometries, srcInfo.geometryCount * sizeof(VkAccelerationStructureGeometryKHR));

      dstInfo = srcInfo;
      dstInfo.pGeometries = pGeometries;
    }
  }

  uint32_t AccelManager::getBlasCount() {
    // Should never be negative, but just in case...
    return uint32_t(std::max(g_blasCount, 0));
  }

  bool AccelManager::BlasBucket::tryAddInstance(RtInstance* instance, VkDeviceAddress transformDeviceAddress) {
    const uint8_t geometryInstanceMask = instance->getVkInstance().mask;
    const uint32_t geometryCustomIndexFlags = instance->getVkInstance().instanceCustomIndex & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK);
    const bool geometryUsesUnorderedApproximations = instance->usesUnorderedApproximations();
    const VkGeometryInstanceFlagsKHR geometryInstanceFlags = instance->getVkInstance().flags;
    const uint32_t geometryInstanceShaderBindingTableRecordOffset = instance->getVkInstance().instanceShaderBindingTableRecordOffset;

    if (!geometries.empty()) {
      if (instanceMask != geometryInstanceMask) {
        return false;
      }
      if (instanceShaderBindingTableRecordOffset != geometryInstanceShaderBindingTableRecordOffset) {
        return false;
      }
      if (customIndexFlags != geometryCustomIndexFlags) {
        return false;
      }
      if (instanceFlags != geometryInstanceFlags) {
        return false;
      }
      if (usesUnorderedApproximations != geometryUsesUnorderedApproximations) {
        return false;
      }
      if (hasSssInstances != instance->isSubsurface()) {
        return false;
      }
    }

    BlasEntry* blasEntry = instance->getBlas();

    // The BlasEntry's own geometries stay in object space: a dynamic BLAS of the same mesh is built from them.
    const size_t firstGeometry = geometries.size();
    geometries.insert(geometries.end(), blasEntry->buildGeometries.begin(), blasEntry->buildGeometries.end());
    for (size_t i = firstGeometry; i < geometries.size(); ++i) {
      geometries[i].geometry.triangles.transformData.deviceAddress = transformDeviceAddress;
    }
    ranges.insert(ranges.end(), blasEntry->buildRanges.begin(), blasEntry->buildRanges.end());

    for (auto& range : blasEntry->buildRanges) {
      originalInstances.push_back(instance);
      primitiveCounts.push_back(range.primitiveCount);
    }
    instanceBillboardIndices.insert(instanceBillboardIndices.end(), instance->billboardIndices.begin(), instance->billboardIndices.end());
    indexOffsets.insert(indexOffsets.end(), instance->indexOffsets.begin(), instance->indexOffsets.end());

    instanceShaderBindingTableRecordOffset = geometryInstanceShaderBindingTableRecordOffset;
    instanceMask = geometryInstanceMask;
    customIndexFlags = geometryCustomIndexFlags;
    instanceFlags = geometryInstanceFlags;
    usesUnorderedApproximations = geometryUsesUnorderedApproximations;
    hasSssInstances = instance->isSubsurface();
    return true;
  }

  // NV-DXVK [SpikeRB]: GPU readback of the PROCESSED buffers the AS build
  // consumes (modifiedGeometryData) for the s2s hull-trim draws. Every
  // CPU-side check of the capture is exact (GeoWindow: vertex window, index
  // slice offset, buffer identity), yet rays hit razor slivers MangleProbe
  // can't find in the submit-time data — so the divergence must be in the
  // processed data or downstream. Capture here (the same fields written into
  // triangleData), copy to host staging at the probe-E readback site, walk
  // the triangles two frames later, report max object-space edge.
  //   razor edges in [SpikeRB]  -> processed data corrupt (deferred-copy race
  //                                class: game updated pooled VB/IB between
  //                                submit and our copy) — fix = snapshot at
  //                                submit / correct hazard tracking.
  //   clean in [SpikeRB]        -> data fine; divergence is downstream
  //                                (build-range vs TLAS instance pairing).
  namespace tf2 { extern std::atomic<uint32_t> g_pickCenterDrawId; }
  static Rc<DxvkBuffer> s_srbPosBuf;
  static VkDeviceSize   s_srbPosOff    = 0;
  static uint32_t       s_srbPosStride = 0;
  static VkFormat       s_srbPosFmt    = VK_FORMAT_UNDEFINED;
  static uint32_t       s_srbVtxCount  = 0;
  static Rc<DxvkBuffer> s_srbIdxBuf;
  static VkDeviceSize   s_srbIdxOff    = 0;
  static VkIndexType    s_srbIdxType   = VK_INDEX_TYPE_UINT16;
  static uint32_t       s_srbIdxCount  = 0;
  static uint32_t       s_srbDrawId    = 0;
  static uint64_t       s_srbVs        = 0;
  static int            s_srbIsPick    = 0;
  static uint32_t       s_srbCapFrame  = 0xFFFFFFFFu;  // frame a capture was stored for
  static uint32_t       s_srbSeenFrame = 0xFFFFFFFFu;  // rotation bookkeeping
  static uint32_t       s_srbSeenN     = 0;
  // [SpikeRB] index-offset audit: the BLAS reads indices at indexBuffer's slice
  // device address (no offsetFromSlice). If the processed (modifiedGeometryData)
  // index slice offset doesn't match the SOURCE draw's index slice offset, the
  // BLAS reads the wrong draw's indices from the shared cluster IB -> mangled
  // triangles. These capture both so the [SpikeRB] line proves/refutes it.
  static uint64_t       s_srbMgIdxOff  = 0;   // modifiedGeometryData.indexBuffer.offset()
  static uint64_t       s_srbMgIdxFS   = 0;   //   .offsetFromSlice()
  static uint64_t       s_srbSrcIdxOff = 0;   // input.getGeometryData().indexBuffer.offset()
  static uint64_t       s_srbSrcIdxFS  = 0;   //   .offsetFromSlice()
  static int            s_srbIdxBufSame = 0;  // mg.indexBuffer.buffer() == src.indexBuffer.buffer()
  // [SpikeRB] buffer-MEMORY identity: the BLAS-input index/vertex cache buffers
  // are written ONCE (KBuild) and reused (kUpdateInstance). When a write-once
  // buffer reads zero (collapse) / exploded (mangle) with NO re-cache, the
  // question is whether the SAME device address holds bad content (cached-bad
  // from a not-ready source at KBuild, or clobbered/aliased in place) vs the
  // buffer relocated. Track the device addresses the BLAS actually reads.
  static uint64_t       s_srbIdxAddr   = 0;   // mg.indexBuffer.getDeviceAddress()
  static uint64_t       s_srbPosAddr   = 0;   // mg.positionBuffer.getDeviceAddress()

  // NV-DXVK [Perf.Merge] I4: fillGeometryInfoFromBlasEntry SPLIT IN TWO HALVES.
  //
  // It writes two things: the BlasEntry's build geometry, which is SHARED by
  // every instance of that BLAS, and the instance's own billboard geometry
  // indices. mergeInstancesIntoBlas called it once per dynamic INSTANCE, and
  // [Perf.Merge] reads uniqueBlas=49 against ->dyn=1425: each shared entry was
  // rebuilt ~29 times a frame, and only the last write survived to the dynBlas
  // loop. The merge loop now runs the per-instance half inline and the whole
  // fill once per unique BLAS with the instance that used to write last, which
  // is the same final state by construction.
  //
  // The billboard split predicate, shared by both halves and by the caller so it
  // cannot drift between them.
  // Returns whether the instance splits its geometry into one build geometry per billboard, so that each billboard binds its own opacity micromap.
  // ToDo: get rid of usesIndices requirement, it's not needed to build OMMs. It's only used by fillGeometryInfoFromBlasEntry.
  static bool usesSplitBillboardGeometry(const BlasEntry& blasEntry, const RtInstance& instance, const OpacityMicromapManager* opacityMicromapManager) {
    return blasEntry.modifiedGeometryData.usesIndices() &&
           opacityMicromapManager &&
           opacityMicromapManager->isActive() &&
           OpacityMicromapManager::usesOpacityMicromap(instance) &&
           OpacityMicromapManager::usesSplitBillboardOpacityMicromap(instance);
  }

  // The per-INSTANCE half: which build geometry each of the instance's
  // billboards maps to. Two primitives (one quad) per billboard.
  static void fillInstanceGeometryIndices(RtInstance& instance, bool splitBillboards) {
    instance.billboardIndices.clear();
    instance.indexOffsets.clear();
    instance.clearBillboardGeometryDirty();
    if (splitBillboards) {
      constexpr uint32_t kNumIndicesPerBillboardQuad = 2u * 3u;
      for (uint32_t billboardIndex = 0; billboardIndex < instance.getBillboardCount(); billboardIndex++) {
        instance.billboardIndices.push_back(billboardIndex);
        instance.indexOffsets.push_back(billboardIndex * kNumIndicesPerBillboardQuad);
      }
    } else {
      instance.billboardIndices.push_back(0);
      instance.indexOffsets.push_back(0);
    }
  }

  static void fillGeometryInfoFromBlasEntry(BlasEntry& blasEntry, RtInstance& instance, const OpacityMicromapManager* opacityMicromapManager) {
    ScopedCpuProfileZone();
    blasEntry.buildGeometries.clear();
    blasEntry.buildRanges.clear();
    blasEntry.buildGeometriesFrame = blasEntry.frameLastUpdated;
    const bool splitBillboards = usesSplitBillboardGeometry(blasEntry, instance, opacityMicromapManager);
    fillInstanceGeometryIndices(instance, splitBillboards);

    // [ZigBlas] DECISIVE: the buffer address + transform the AS build ACTUALLY
    // consumes for the viewmodel. Match posAddr against [ZigDispatch] (the buffer
    // I correct) and [ZigInst]. If they differ, the RT builds from a different
    // buffer than I'm modifying -> that's why "no change". Gated to viewmodel
    // instances (mask == OBJECT_MASK_VIEWMODEL) to avoid flooding from BSP.
    if (instance.isViewModel()) {
      const auto& pb = blasEntry.modifiedGeometryData.positionBuffer;
      const uint64_t addr = pb.defined() ? ((uint64_t)pb.getDeviceAddress() + pb.offsetFromSlice()) : 0ull;
      const auto& o2w = instance.getTransform();
      Logger::info(str::format(
        "[ZigBlas] inst=", (const void*)&instance,
        " blas=", (const void*)&blasEntry,
        " posAddr=", addr,
        " vtx=", blasEntry.modifiedGeometryData.vertexCount,
        " mask=0x", std::hex, (uint32_t)instance.getVkInstance().mask, std::dec,
        " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")"));
    }

    // [SpikeRB] capture — one trim draw per frame: the picked draw wins;
    // otherwise rotate through the frame's trim entries (salt = frame%8) so
    // successive frames cover different sub-draws.
    //
    // NV-DXVK [perf]: gated on rtx.logGeomDiag. This runs per INSTANCE inside
    // the merge loop (~460x/frame), and the readback half it feeds — see the
    // matching gate in dispatchPointInstancerCulling — copies buffers and
    // walks every triangle. Leaving the capture ungated would keep arming that
    // readback even with the consumer off.
    if (RtxOptions::logGeomDiag()) {
      const uint64_t vsRb = static_cast<uint64_t>(blasEntry.input.getTransformData().vertexShaderHash);
      // NV-DXVK: trim-only (reverted the sub-view broadening — it starved the
      // trim sampling, only 4 trim reads in 59 frames, so a black run looked
      // "clean" by luck). Geometry now confirms the trims ARE the backdrop, so
      // sample them DENSELY across black + sky frames.
      if ((vsRb == 0x29566a60d473af50ull || vsRb == 0x29a262d2e574b21cull)
          && blasEntry.modifiedGeometryData.usesIndices()
          && blasEntry.modifiedGeometryData.vertexCount > 0) {
        const uint32_t fRb = instance.getFrameLastUpdated();
        if (s_srbSeenFrame != fRb) { s_srbSeenFrame = fRb; s_srbSeenN = 0; }
        const uint32_t seenIdx = s_srbSeenN++;
        const uint32_t pickRb = tf2::g_pickCenterDrawId.load(std::memory_order_relaxed);
        const bool isPick = (pickRb != 0u && blasEntry.input.drawCallID == pickRb);
        const bool rotateHit = (seenIdx == (fRb % 64u));  // widened: many more eligible draws now (trims + reprojected sub-views)
        const bool alreadyCaptured = (s_srbCapFrame == fRb);
        if (isPick || (rotateHit && !alreadyCaptured)) {
          const auto& mg = blasEntry.modifiedGeometryData;
          s_srbPosBuf    = mg.positionBuffer.buffer();
          s_srbPosOff    = mg.positionBuffer.offset() + mg.positionBuffer.offsetFromSlice();
          s_srbPosStride = mg.positionBuffer.stride();
          s_srbPosFmt    = mg.positionBuffer.vertexFormat();
          s_srbVtxCount  = mg.vertexCount;
          s_srbIdxBuf    = mg.indexBuffer.buffer();
          // Match the BLAS exactly: it reads indices at indexBuffer's slice
          // device address (getDeviceAddress(), NO offsetFromSlice). So the
          // buffer-relative copy offset is offset() only — same as the BLAS.
          s_srbIdxOff    = mg.indexBuffer.offset();
          s_srbIdxType   = mg.indexBuffer.indexType();
          s_srbIdxCount  = mg.indexCount;
          s_srbDrawId    = blasEntry.input.drawCallID;
          s_srbVs        = vsRb;
          s_srbIsPick    = isPick ? 1 : 0;
          s_srbCapFrame  = fRb;
          // Device addresses the BLAS build actually reads (same accessors as
          // cacheIndexDataOnGPU's geometry setup). Tracked across the black
          // stretch to tell cached-bad/clobbered-in-place (stable addr) from
          // relocation (changing addr).
          s_srbIdxAddr   = mg.indexBuffer.getDeviceAddress();
          s_srbPosAddr   = mg.positionBuffer.getDeviceAddress();
          // Index-offset audit: processed vs source index slice.
          const RasterGeometry& srcGeo = blasEntry.input.getGeometryData();
          s_srbMgIdxOff   = static_cast<uint64_t>(mg.indexBuffer.offset());
          s_srbMgIdxFS    = static_cast<uint64_t>(mg.indexBuffer.offsetFromSlice());
          s_srbSrcIdxOff  = static_cast<uint64_t>(srcGeo.indexBuffer.offset());
          s_srbSrcIdxFS   = static_cast<uint64_t>(srcGeo.indexBuffer.offsetFromSlice());
          s_srbIdxBufSame = (mg.indexBuffer.buffer().ptr() == srcGeo.indexBuffer.buffer().ptr()) ? 1 : 0;
        }
      }
    }

    // Associate each billboard with a unique geometry entry
    // (The instance's half of each billboard mapping was written by
    // fillInstanceGeometryIndices above.)
    if (splitBillboards) {

      VkAccelerationStructureGeometryKHR geometry = {};
      geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      geometry.flags = instance.getGeometryFlags();

      VkAccelerationStructureGeometryTrianglesDataKHR& triangleData = geometry.geometry.triangles;
      triangleData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      triangleData.indexData.deviceAddress = blasEntry.modifiedGeometryData.indexBuffer.getDeviceAddress();
      triangleData.indexType = blasEntry.modifiedGeometryData.indexBuffer.indexType();
      triangleData.vertexData.deviceAddress = blasEntry.modifiedGeometryData.positionBuffer.getDeviceAddress() + blasEntry.modifiedGeometryData.positionBuffer.offsetFromSlice();
      triangleData.vertexStride = blasEntry.modifiedGeometryData.positionBuffer.stride();
      triangleData.vertexFormat = blasEntry.modifiedGeometryData.positionBuffer.vertexFormat();
      triangleData.maxVertex = blasEntry.modifiedGeometryData.vertexCount - 1;

      assert((blasEntry.modifiedGeometryData.calculatePrimitiveCount() & 1) == 0);
      VkAccelerationStructureBuildRangeInfoKHR buildRange = {};
      buildRange.primitiveCount = 2;

      for (uint32_t billboardIndex = 0; billboardIndex < instance.getBillboardCount(); billboardIndex++) {
        const uint32_t kNumIndicesPerBillboardQuad = buildRange.primitiveCount * 3;
        buildRange.primitiveOffset = (billboardIndex * kNumIndicesPerBillboardQuad * blasEntry.modifiedGeometryData.indexBuffer.stride());
        blasEntry.buildGeometries.push_back(geometry);
        blasEntry.buildRanges.push_back(buildRange);
      }
    } else {
      VkAccelerationStructureGeometryKHR geometry = {};

      geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      geometry.flags = instance.getGeometryFlags();

      VkAccelerationStructureGeometryTrianglesDataKHR& triangleData = geometry.geometry.triangles;

      const bool usesIndices = blasEntry.modifiedGeometryData.usesIndices();

      triangleData.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;

      if (usesIndices) {
        triangleData.indexData.deviceAddress = blasEntry.modifiedGeometryData.indexBuffer.getDeviceAddress();
        triangleData.indexType = blasEntry.modifiedGeometryData.indexBuffer.indexType();
      } else {
        triangleData.indexData.deviceAddress = 0;
        triangleData.indexType = VK_INDEX_TYPE_NONE_KHR;
      }

      triangleData.vertexData.deviceAddress = blasEntry.modifiedGeometryData.positionBuffer.getDeviceAddress() + blasEntry.modifiedGeometryData.positionBuffer.offsetFromSlice();
      triangleData.vertexStride = blasEntry.modifiedGeometryData.positionBuffer.stride();
      triangleData.vertexFormat = blasEntry.modifiedGeometryData.positionBuffer.vertexFormat();
      triangleData.maxVertex = blasEntry.modifiedGeometryData.vertexCount - 1;

      VkAccelerationStructureBuildRangeInfoKHR buildRange = {};
      buildRange.primitiveCount = blasEntry.modifiedGeometryData.calculatePrimitiveCount();
      buildRange.primitiveOffset = 0;

      // NV-DXVK [BlasFill] SESSION-F: the dropship vanishes with a 0-primitive BLAS
      // while GC-time modIdx=80988 (full). buildRange.primitiveCount IS set here from
      // calculatePrimitiveCount() = indexCount/3, so blasPrim=0 means indexCount was 0
      // AT THIS MOMENT (BLAS build) though GC later sees 80988 — a timing/phase or
      // wrong-instance (fanout) issue. Log the ACTUAL built instance + its counts here.
      // Diff against [HullCensus] modIdx for the same instance ptr across a despawn:
      //   indexCount==0 here, same inst ptr  -> TIMING: geometry not populated at build
      //   indexCount==80988 here             -> something clears buildRanges after this
      //   inst ptr differs from the modIdx=80988 census inst -> FANOUT (wrong instance built)
      // m_frameLastUpdated doubles as a staleness signal (lags => geometry not updated this frame).
      //
      // NV-DXVK [perf] slice 0 (2026-09-13): in log.cpp's default deny list with
      // the rest of the dropship family ([HullSAT], [Ship*], [Widow*]); this was
      // two strstr over the model name on every fill. Re-enable with
      // rtx.logDenyTags = -[BlasFill].
      static const bool kBlasFillDenied = Logger::tagDenied("[BlasFill]");
      if (!kBlasFillDenied
          && blasEntry.input.studioModelName[0] != '\0'
          && (std::strstr(blasEntry.input.studioModelName, "Crow_dropship") != nullptr
           || std::strstr(blasEntry.input.studioModelName, "widow") != nullptr)) {
        Logger::warn(str::format(
          "[BlasFill] frameLastUpd=", instance.getFrameLastUpdated(),
          " inst=0x", std::hex, reinterpret_cast<uintptr_t>(&instance), std::dec,
          " name=", blasEntry.input.studioModelName,
          " usesIdx=", (blasEntry.modifiedGeometryData.usesIndices() ? 1 : 0),
          " idxCount=", blasEntry.modifiedGeometryData.indexCount,
          " vtxCount=", blasEntry.modifiedGeometryData.vertexCount,
          " calcPrim=", buildRange.primitiveCount,
          " mask=0x", std::hex, instance.getVkInstance().mask, std::dec));
      }

      blasEntry.buildGeometries.push_back(geometry);
      blasEntry.buildRanges.push_back(buildRange);
    }
  }
  int AccelManager::getCurrentFramePrimitiveIDPrefixSumBufferID() const {
    return m_device->getCurrentFrameId() & 0x1;
  }

  uint32_t additionalAccelerationStructureFlags() {
    return RtxOptions::lowMemoryGpu() ? VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR : 0;
  }

  // NV-DXVK [perf]: acceleration-structure BUILD QUALITY.
  //
  // Every BLAS and the TLAS are built PREFER_FAST_BUILD. That flag asks the
  // driver for a tree that is cheap to construct and correspondingly poor to
  // traverse — loose, overlapping nodes, so rays descend into subtrees holding
  // nothing they can hit. It is the right trade for geometry that changes every
  // frame and receives few rays. It is the wrong trade for a path tracer, which
  // builds once and then fires millions of rays at the result.
  //
  // Why this is the live hypothesis: measured, gb_primaryRays is 10 ms against a
  // near-empty scene and 142 ms against the full one, so the cost is real
  // ray-geometry interaction — not fixed per-thread overhead, not shading, not
  // fan-out over map-spanning boxes (all three tested and refuted). Build quality
  // is the one remaining input that scales with ray count AND with scene content
  // while being completely invisible to every shading option, which is exactly
  // the signature every experiment has produced.
  //
  // ALLOW_UPDATE compounds it: [Perf.Blas] reports 22 of 26 builds per frame are
  // refits, and a refit keeps the topology chosen at the original build while the
  // geometry underneath it moves, so node overlap grows the longer a BLAS goes
  // without a true rebuild.
  //
  // Both default to current behaviour. Switching either at runtime is safe:
  // validateUpdateMode rejects a refit when the flags differ, so the structures
  // rebuild themselves on the next frame.
  uint32_t accelerationStructureBuildQualityFlags() {
    uint32_t flags = RtxOptions::asPreferFastTrace()
      ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
      : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

    if (!RtxOptions::asDisableUpdates())
      flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

    return flags | additionalAccelerationStructureFlags();
  }

  // The build flags of a BLAS of its own. A static BLAS (rtx.staticBlas) is built once for
  // trace speed and compaction, instead of fast builds and refits; every other one keeps the
  // rtx.asPreferFastTrace / rtx.asDisableUpdates choice above.
  static VkBuildAccelerationStructureFlagsKHR ownBlasBuildFlags(bool compact) {
    return compact
      ? (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR | additionalAccelerationStructureFlags())
      : accelerationStructureBuildQualityFlags();
  }

  void AccelManager::createAndBuildIntersectionBlas(Rc<DxvkContext> ctx, DxvkBarrierSet& execBarriers) {
    if (m_intersectionBlas.ptr()) {
      return;
    }

    VkAccelerationStructureGeometryKHR geometry {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geometry.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    geometry.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo;
    buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    buildInfo.pNext = nullptr;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = additionalAccelerationStructureFlags();
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;
    buildInfo.dstAccelerationStructure = VK_NULL_HANDLE;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geometry;
    buildInfo.ppGeometries = nullptr;

    uint32_t maxPrimitiveCount = 1;
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo {};
    sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    m_device->vkd()->vkGetAccelerationStructureBuildSizesKHR(m_device->handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &maxPrimitiveCount, &sizeInfo);

    m_intersectionBlas = createPooledBlas(sizeInfo.accelerationStructureSize, "BLAS Intersection");
    
    buildInfo.dstAccelerationStructure = m_intersectionBlas->accelStructure->getAccelStructure();

    VkAabbPositionsKHR aabbPositions = { -1.f, -1.f, -1.f, 1.f, 1.f, 1.f };

    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
    info.size = sizeof(aabbPositions);

    m_aabbBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "AABB Buffer");
    // Note: don't use ctx->updateBuffer() because that will place the command on the InitBuffer, not ExecBuffer.
    ctx->getCommandList()->cmdUpdateBuffer(DxvkCmdBuffer::ExecBuffer, m_aabbBuffer->getBufferRaw(), m_aabbBuffer->getSliceHandle().offset, sizeof(aabbPositions), &aabbPositions);
    
    execBarriers.accessBuffer(
      m_aabbBuffer->getSliceHandle(),
      VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_SHADER_READ_BIT);

    // No other build may have allocated the scratch buffer this frame, so allocate it before the barrier uses it.
    const size_t requiredScratchAllocSize = sizeInfo.buildScratchSize + m_scratchAlignment;
    const Rc<DxvkBuffer> scratchBuffer = getScratchMemory(requiredScratchAllocSize);

    execBarriers.accessBuffer(
      scratchBuffer->getSliceHandle(),
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_NV,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_NV);

    execBarriers.recordCommands(ctx->getCommandList());
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(scratchBuffer);

    geometry.geometry.aabbs.data.deviceAddress = m_aabbBuffer->getDeviceAddress();

    buildInfo.scratchData.deviceAddress = scratchBuffer->getDeviceAddress();
    assert(buildInfo.scratchData.deviceAddress % m_scratchAlignment == 0); // Note: Required by the Vulkan specification.

    VkAccelerationStructureBuildRangeInfoKHR buildRange {};
    buildRange.primitiveCount = 1;
    const VkAccelerationStructureBuildRangeInfoKHR* pBuildRange = &buildRange;

    ctx->getCommandList()->vkCmdBuildAccelerationStructuresKHR(1, &buildInfo, &pBuildRange);

    execBarriers.accessBuffer(
      scratchBuffer->getSliceHandle(),
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_NV,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_NV);

    execBarriers.recordCommands(ctx->getCommandList());
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(scratchBuffer);
  }

  Rc<DxvkBuffer> AccelManager::getScratchMemory(const size_t requiredScratchAllocSize) {
    if (m_scratchBuffer == nullptr || m_scratchBuffer->info().size < requiredScratchAllocSize) {
      DxvkBufferCreateInfo bufferCreateInfo {};
      bufferCreateInfo.size = requiredScratchAllocSize;
      bufferCreateInfo.access = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      bufferCreateInfo.stages = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
      bufferCreateInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
      m_scratchBuffer = m_device->createBuffer(bufferCreateInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "BVH Scratch");
    }

    return m_scratchBuffer;
  }

  Rc<PooledBlas> AccelManager::createPooledBlas(size_t bufferSize, const char* name) const {
    auto newBlas = new PooledBlas();

    DxvkBufferCreateInfo bufferCreateInfo {};
    bufferCreateInfo.size = bufferSize;
    bufferCreateInfo.access = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    bufferCreateInfo.stages = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    bufferCreateInfo.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    newBlas->accelStructure = m_device->createAccelStructure(bufferCreateInfo, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, name);

    newBlas->accelerationStructureReference = newBlas->accelStructure->getAccelDeviceAddress();

    return newBlas;
  }

  // NV-DXVK [perf]: BLAS extent census, drained by [Perf.Blas].
  //
  // Two runs out of three put the GPU at ~350 ms/frame with idle near zero, on
  // a scene of only ~476 instances / ~165 BLAS / ~107k primitives. A 1080p path
  // trace over that little geometry has no business costing 350 ms, and the
  // classic cause is acceleration-structure quality rather than volume: a
  // handful of BLAS whose bounds span the world force every ray to descend into
  // them. This codebase has a documented history of exactly that failure mode
  // (razor slivers from part-posed bone palettes flinging vertices ~700 units,
  // and mangled write-once BLAS input producing exploded positions).
  //
  // The object-space bounding box is already computed and stored on the input
  // geometry, so this is a read, not a new pass — but ONLY when
  // RtxOptions::needsMeshBoundingBox() is true (anti-culling, terrain baking,
  // NEE cache, or rtx.enableAlwaysCalculateAABB). With all of those off the
  // future never resolves and boundingBox stays at its invalid sentinel, so the
  // census reports how many boxes were actually valid rather than silently
  // showing an empty histogram.
  //
  // What matters is not size alone — the 3D-skybox dome legitimately spans
  // ~25.8M units — but size relative to primitive count: a huge box holding few
  // triangles is a sliver, and slivers are what wreck traversal.
  struct BlasExtentCensus {
    std::atomic<uint64_t> seen    { 0ull };  // BLAS walked
    std::atomic<uint64_t> valid   { 0ull };  // ...with a resolved bounding box
    std::atomic<uint64_t> hist[8] = {};      // log10 buckets of the AABB diagonal
    std::mutex            topMu;
    struct Top { float diag; uint32_t prims; } top[3] = {};
  };
  static BlasExtentCensus g_blasExtents;

  // NV-DXVK [perf]: world-space counterpart of the above, populated per INSTANCE
  // in mergeInstancesIntoBlas. This is the one that can see a sane BLAS inflated
  // by a bad objectToWorld — see the comment at the census site.
  struct WorldExtentCensus {
    std::atomic<uint64_t> count     { 0ull };
    std::atomic<uint64_t> inflated  { 0ull };  // world diag > 100x object diag
    std::atomic<uint64_t> nonFinite { 0ull };  // NaN/Inf transform
    std::atomic<uint64_t> hist[8] = {};
    std::mutex            topMu;
    struct Top { float diag; float objDiag; uint32_t prims; } top[3] = {};
  };
  static WorldExtentCensus g_worldExtents;

  // NV-DXVK [perf]: TLAS OVERLAP census — how many instances a single ray has to
  // descend into.
  //
  // The existing WorldExtentCensus asks "did a bad transform inflate this box?"
  // and answers no (inflated100x=0, widest reads world=obj x1). That is a real
  // answer to a different question. An instance can be legitimately enormous in
  // object space — the widest is 42945 units with 26356 prims, and world==obj —
  // and pass the inflation check while still costing exactly as much as a
  // corrupted one, because TLAS traversal cost is not set by whether a box is
  // *wrong*, it is set by how many boxes a ray is *inside*.
  //
  // [Perf.World] already reports ~88 instances/frame in the 1e4..1e5 diagonal
  // bucket. If those all span the map, every primary ray enters ~88 BLASes and
  // walks each one before it can shade a single pixel — which would be per-ray,
  // linear in ray count, and completely invariant to shading options. That
  // matches every measurement taken so far, and nothing has tested it.
  //
  // The direct measurement is point containment: for a point in space, how many
  // instance world-AABBs contain it. That IS the number of BLASes a ray passing
  // through that point must enter. Sampled along the camera's view ray because
  // that is where the primary rays actually go.
  struct TlasOverlapCensus {
    std::mutex mu;
    std::vector<Vector3> mins;
    std::vector<Vector3> maxs;
    // Identity of each box, so the containing set can be named rather than just
    // counted. 44 map-spanning boxes have completely different fixes depending on
    // whether they are merged world batches, 3D-skybox backdrop, or props.
    std::vector<uint32_t> prims;
    std::vector<float>    diags;
    // Which draw call produced the box. Names the offenders so the fix can target
    // the right geometry stream instead of guessing from primitive counts.
    std::vector<uint64_t> vsHashes;
    std::vector<uint64_t> matHashes;

    uint64_t culled = 0;  // instances masked off by perfCullInstancesLargerThan

    // Opacity census over EVERY instance, not just the BLAS-merge path.
    //
    // [Perf.Tlas] reported 0.7% any-hit and I used that to retire the any-hit
    // theory — but it walks blasBuckets, which is the merge path only (~200 of
    // ~467 instances). Instances with dedicated BLASes, which includes the large
    // ship hulls, were never in that sample. A non-opaque hit does not end
    // traversal: it returns to the shader, and resolve_expanded.slangh runs an
    // UNCAPPED `while (rayQuery.Proceed())`. If the uncensused instances are
    // largely FORCE_NO_OPAQUE that is per-instance shader work per ray, which is
    // exactly the linear-in-instance-count behaviour the cull tests measured.
    uint64_t allGeoms = 0, allPrims = 0;
    uint64_t allOpaqueGeoms = 0, allOpaquePrims = 0;
    uint64_t allAnyHitGeoms = 0, allAnyHitPrims = 0;
    uint64_t allForceNoOpaque = 0;

    // Accumulated over the log window.
    uint64_t frames      = 0;
    uint64_t sumAtCamera = 0;
    uint64_t sumAlongRay = 0;   // summed over kRaySamples points
    uint64_t raySamples  = 0;
    uint64_t maxAnyPoint = 0;
    uint64_t sumInstances = 0;
    std::chrono::steady_clock::time_point lastLog {};
  };
  static TlasOverlapCensus g_tlasOverlap;

  static uint32_t blasPrimsForCensus(const BlasEntry* blasEntry) {
    return blasEntry->modifiedGeometryData.calculatePrimitiveCount();
  }

  // Force Merge All Meshes is a debugging override, so it also keeps meshes out of static BLASes.
  static bool isStaticBlasEnabled() {
    return AccelManager::StaticBlasOptions::enable() && !RtxOptions::forceMergeAllMeshes();
  }

  VkAccelerationStructureBuildSizesInfoKHR AccelManager::getFirstBuildSizes(uint32_t vertexCount, uint32_t triangleCount, bool skinned) const {
    VkAccelerationStructureGeometryKHR geometry {};
    {
      geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
      geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      geometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      geometry.geometry.triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
      geometry.geometry.triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
      geometry.geometry.triangles.vertexStride = sizeof(float) * 3;
      geometry.geometry.triangles.maxVertex = vertexCount > 0 ? vertexCount - 1 : 0;
      geometry.geometry.triangles.indexType = VK_INDEX_TYPE_UINT32;
    }

    // Matches the flags mergeInstancesIntoBlas gives a first build.
    const bool compact = !skinned && isStaticBlasEnabled();
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo {};
    {
      buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      buildInfo.flags = ownBlasBuildFlags(compact);
      buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      buildInfo.geometryCount = 1;
      buildInfo.pGeometries = &geometry;
    }

    VkAccelerationStructureBuildSizesInfoKHR sizes {};
    {
      sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    }
    m_device->vkd()->vkGetAccelerationStructureBuildSizesKHR(m_device->handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                             &buildInfo, &triangleCount, &sizes);
    return sizes;
  }

  size_t AccelManager::getUncompactedBlasBytes() const {
    size_t bytes = m_uncompactedBlasBytes;
    for (const auto& retired : m_retiredBlas) {
      bytes += retired.first->info().size;
    }
    return bytes;
  }

  // NV-DXVK [Layer1 static-BLAS persistence]: a mesh whose geometry did NOT
  // change this frame gains nothing from the per-frame-rebuilt merged BLAS —
  // route it to its own dynamic BLAS so the existing reuse path builds it once
  // and then neither rebuilds nor refits it while it stays static (the dynamic
  // loop sets update = (frameLastUpdated == currentFrame); a static mesh
  // has frameLastUpdated lagging, so update=false and build=false => reuse).
  // Staticness signal is BlasEntry::frameLastUpdated, which processGeometryInfo
  // advances only on a real geometry change (kUpdateBVH / KBuildBVH) and which
  // is set during this frame's SceneManager draw processing — that runs before
  // mergeInstancesIntoBlas, so it is authoritative here. Gated on a prim-count
  // floor so tiny meshes still merge (avoids TLAS bloat from many small BLAS),
  // and excludes skinned / point-instancer geometry (both already routed dynamic
  // for their own reasons). Behind rtx.persistStaticBlas (default off).
  // Remix's own rtx.staticBlas is the compacted form for meshes that already have
  // a BLAS of their own; this one is what takes meshes out of the merged BLAS.
  bool AccelManager::persistsStaticBlas(const RtInstance& instance, const BlasEntry& blasEntry) const {
    return m_blasRouting.persistStaticBlas
        && instance.surface.instancesToObject == nullptr
        && blasEntry.input.getSkinningState().numBones == 0
        && blasEntry.frameLastUpdated != m_blasRouting.currentFrame
        && blasEntry.modifiedGeometryData.calculatePrimitiveCount() >= m_blasRouting.minPrimsInDynamicBlas;
  }

  bool AccelManager::isMergedGeometryChanging(const RtInstance& instance, const BlasEntry& blasEntry) const {
    // rtx.forceMergeAllMeshes asks for as few BLASes as possible, so it does not separate them.
    if (m_blasRouting.separateChangingFrames == 0 || m_blasRouting.forceMergeAllMeshes) {
      return false;
    }
    // Geometry that changed recently, or that moves this frame, gets merged BLASes of its own, so that its changes do not rebuild those of static geometry.
    // Geometry not updated since it was created leaves them sooner, so that the view after a camera cut does not stay in them.
    const bool neverUpdated = blasEntry.frameLastUpdated == blasEntry.frameCreated;
    const uint32_t changingFrames = neverUpdated && m_blasRouting.newGeometryChangingFrames > 0
      ? m_blasRouting.newGeometryChangingFrames
      : m_blasRouting.separateChangingFrames;
    // NV-DXVK: this fork does not maintain RtInstance::isBlasDirty, so "moves this frame" is read off the transforms.
    return instance.surface.objectToWorld != instance.surface.prevObjectToWorld ||
           m_blasRouting.currentFrame - blasEntry.frameLastUpdated < changingFrames;
  }

  bool AccelManager::requestsOwnBlas(const RtInstance& instance, const BlasEntry& blasEntry) const {
    const uint32_t minPrimsInDynamicBLAS = m_blasRouting.minPrimsInDynamicBlas;
    const uint32_t maxPrimsForMergedBLAS = m_blasRouting.maxPrimsInMergedBlas;
    const uint32_t blasPrims = blasEntry.modifiedGeometryData.calculatePrimitiveCount();

    // Static geometry moved by a bone every frame (RasterGeometry::rigidBone) gets its own BLAS, built once.
    // In a merged BLAS, its new transform every frame would rebuild that BLAS.
    const bool movedByBone = blasEntry.input.getGeometryData().rigidBone >= 0;

    // A BLAS built for compaction belongs to a static BLAS, which isStaticBlas routes, so it is dropped when the geometry loses it.
    const bool keepDynamicBlas = std::any_of(blasEntry.dynamicBlases.begin(), blasEntry.dynamicBlases.end(), [](const BlasEntry::DynamicBlas& dynamicBlas) {
      return dynamicBlas.blas != nullptr && !(dynamicBlas.blas->buildInfo.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);
    });

    // A replacement mesh gets a BLAS of its own that TLAS instances place.
    // Merged BLASes would copy it once per instance.
    const bool ownReplacement = blasEntry.input.isReplacementMesh;

    const bool multipleInstances = blasEntry.getLinkedInstances().size() > 1;

    // Figure out if this blas should be a dynamic one
    const bool requestDynamicBlas = ownReplacement ||
                                    movedByBone ||
                                    instance.surface.fadeDistance > 0.0f ||             // NV-DXVK: a static prop fades by the flags of its own TLAS instance, and never moves
                                    instance.surface.instancesToObject != nullptr ||    // Point instancer geometry is replicated many times in a scene, we want to reuse the BLAS memory for these objects
                                    blasEntry.input.getSkinningState().numBones != 0 || // Skinned meshes are always desirable to give a dynamic BLAS, since we'll want to make use of BVH update for performance reasons
                                    multipleInstances ||                                // Meshes that are used in instances multiple times should benefit from BLAS reuse
                                    keepDynamicBlas ||                                  // If we already have a dynamic BLAS, keep using it.
                                    blasPrims > maxPrimsForMergedBLAS ||                // Avoid large meshes ending up in the merged BLAS which is built every frame.  # prims is proportional to build cost.
                                    persistsStaticBlas(instance, blasEntry) ||          // NV-DXVK: static geometry -> persistent reused BLAS (rtx.persistStaticBlas)
                                    m_blasRouting.minimizeBlasMerging;                  // Option to attempt putting as many objects into dynamic BLAS as possible.

    // NV-DXVK: a BlasEntry with several instances is not merged for being small or by rtx.forceMergeAllMeshes, which avoids the
    // dynamic/merged conflict. A split layout is the exception: it applies to every instance of the geometry, so there is no conflict.
    const bool forceMergedBlas = (blasEntry.splitLayoutPass == m_scenePass ||                                    // An instance splits this geometry into one build geometry per billboard, which only merged BLASes hold
                                  (!multipleInstances &&
                                   ((!m_blasRouting.minimizeBlasMerging && !movedByBone && !ownReplacement && blasPrims < minPrimsInDynamicBLAS) ||   // Avoid creating lots of small dynamic BLAS
                                    m_blasRouting.forceMergeAllMeshes))) &&                                     // Setting to force all meshes into the merged BLAS
                                    instance.surface.fadeDistance == 0.0f &&
                                    instance.surface.instancesToObject == nullptr;                              // Never merge point instancer geometry

    return requestDynamicBlas && !forceMergedBlas;
  }

  bool AccelManager::decideStaticBlasRouting(const std::vector<RtInstance*>& instances, const uint32_t currentFrame) {
    ++m_scenePass;
    m_routedBlasEntries.clear();
    m_nextStaticBlasFrame = kInvalidFrameIndex;
    const bool enabled = isStaticBlasEnabled();
    // Disabled static BLASes leave every decision stale, so isStaticBlas returns false without visiting the instances.
    // Geometries that had one are not in cached buckets, so no bucket needs re-routing.
    if (!enabled) {
      return false;
    }
    // A mesh must go at least one frame unchanged, so that one changing every frame never gets a static BLAS.
    const uint32_t minStaticFrames = std::max(StaticBlasOptions::minStaticFrames(), 1u);

    // Skips the instances that the routing loop in mergeInstancesIntoBlas skips before it checks the bucket cache.
    // Instances in clean cached buckets count too, since they must take the same route as the rest of their geometry.
    for (RtInstance* instance : instances) {
      if (instance->isHidden() || instance->isMarkedForGC() || instance->getVkInstance().mask == 0) {
        continue;
      }
      BlasEntry* blasEntry = instance->getBlas();
      assert(blasEntry);

      // A billboard instance can split its geometry for opacity micromaps, which a static BLAS does not support.
      const bool instanceQualifies = instance->getBillboardCount() == 0;
      if (blasEntry->staticBlasPass != m_scenePass) {
        // A decision from before the previous pass is stale, since a pass with static BLASes disabled does not decide.
        const bool previous = blasEntry->staticBlas && blasEntry->staticBlasPass + 1 == m_scenePass;
        blasEntry->staticBlasPass = m_scenePass;
        m_routedBlasEntries.emplace_back(blasEntry, previous);
        blasEntry->staticBlas = true;
        blasEntry->staticBlasOwnRequested = false;
      }
      blasEntry->staticBlas = blasEntry->staticBlas && instanceQualifies;
      blasEntry->staticBlasOwnRequested = blasEntry->staticBlasOwnRequested || requestsOwnBlas(*instance, *blasEntry);
    }

    // A mesh must get a BLAS of its own anyway, must not be skinned, and must go unchanged for a while.
    // A mesh that would be merged stays merged, whatever its size: rtx.maxPrimsInMergedBLAS decides which meshes are too large to merge.
    // A static mesh stays static while it does not change, even when nothing else gives it a BLAS of its own any more,
    // for example when it is down to one instance, since merging it would discard its compacted BLAS.
    // A skinned mesh keeps an updateable BLAS, since a compacted BLAS cannot be updated when the mesh animates.
    // A replacement whose vertices never changed goes static at once, so that it does not get a fast-build BLAS first.
    bool anyChanged = false;
    for (const auto& [blasEntry, previous] : m_routedBlasEntries) {
      const uint32_t unchangedFrames = currentFrame - blasEntry->frameLastUpdated;
      const bool isReplacement = blasEntry->input.isReplacementMesh;
      const bool eligible = blasEntry->staticBlas && (blasEntry->staticBlasOwnRequested || previous) && blasEntry->input.getSkinningState().numBones == 0;
      const bool neverUpdated = isReplacement && blasEntry->frameLastUpdated == blasEntry->frameCreated;
      blasEntry->staticBlas = eligible && (unchangedFrames >= minStaticFrames || neverUpdated);
      if (eligible && !blasEntry->staticBlas) {
        // Saturates, so that a wrapping frame counter cannot schedule a pass in the past.
        const uint64_t staticFrame = uint64_t(currentFrame) + (minStaticFrames - unchangedFrames);
        m_nextStaticBlasFrame = std::min(m_nextStaticBlasFrame, uint32_t(std::min<uint64_t>(staticFrame, kInvalidFrameIndex - 1)));
      }
      blasEntry->staticBlasChanged = blasEntry->staticBlas != previous;
      anyChanged = anyChanged || blasEntry->staticBlasChanged;
    }
    return anyChanged;
  }

  void AccelManager::onBlasBuild(PooledBlas& blas, VkBuildAccelerationStructureFlagsKHR flags) {
    // A new build has no compacted size yet, so a build that allows compaction is queued for a size query.
    blas.frameLastBuilt = m_device->getCurrentFrameId();
    blas.compactedSize = 0;
    blas.awaitingCompaction = (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR) != 0;
    if (blas.awaitingCompaction) {
      m_compactionWrites.push_back(&blas);
    }
  }

  void AccelManager::queryCompactedSizes(Rc<DxvkContext> ctx) {
    // Reads the sizes queried in earlier frames once their command list has finished.
    while (!m_compactionQueries.empty() && !m_compactionQueries.front()->isInUse()) {
      BlasCompactionQueries& queries = *m_compactionQueries.front();
      std::vector<uint64_t> sizes(queries.blases.size());
      const bool read = queries.vkd->vkGetQueryPoolResults(queries.vkd->device(), queries.pool, 0, uint32_t(sizes.size()), sizes.size() * sizeof(uint64_t),
                                                           sizes.data(), sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
      for (size_t i = 0; i < sizes.size(); ++i) {
        // A size is stale when its BLAS was rebuilt after the query, which queued it again.
        PooledBlas& blas = *queries.blases[i];
        if (blas.frameLastBuilt <= queries.frame) {
          blas.compactedSize = read ? sizes[i] : 0;
          // A BLAS without a size, or one that compaction would not shrink, stays as it is.
          blas.awaitingCompaction = blas.compactedSize != 0 && blas.compactedSize < blas.accelStructure->info().size;
        }
      }
      if (read) {
        // Forces the next frame to process the scene even when nothing changed, so that it compacts these BLASes.
        m_lastProcessedGeneration = UINT64_MAX;
      }
      // Releases the BLASes here, not on the thread where the command list later drops the queries.
      queries.blases.clear();
      m_compactionQueries.erase(m_compactionQueries.begin());
    }

    // Queries the sizes of this frame's builds, which the barrier in buildTlas has finished.
    if (m_compactionWrites.empty()) {
      return;
    }
    Rc<BlasCompactionQueries> queries = new BlasCompactionQueries();
    queries->vkd = m_device->vkd();
    queries->frame = m_device->getCurrentFrameId();
    queries->blases.swap(m_compactionWrites);
    VkQueryPoolCreateInfo poolInfo { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    poolInfo.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    poolInfo.queryCount = uint32_t(queries->blases.size());
    VkQueryPool pool = VK_NULL_HANDLE;
    const VkResult result = queries->vkd->vkCreateQueryPool(queries->vkd->device(), &poolInfo, nullptr, &pool);
    if (result != VK_SUCCESS) {
      // The BLASes stay uncompacted, since they get no compacted size.
      ONCE(Logger::warn(str::format("Failed to create BLAS compaction query pool: ", result)));
      for (const Rc<PooledBlas>& blas : queries->blases) {
        blas->awaitingCompaction = false;
      }
      return;
    }
    queries->pool = pool;
    std::vector<VkAccelerationStructureKHR> handles;
    for (const Rc<PooledBlas>& blas : queries->blases) {
      handles.push_back(blas->accelStructure->getAccelStructure());
    }
    ctx->getCommandList()->cmdResetQueryPool(queries->pool, 0, poolInfo.queryCount);
    ctx->vkCmdWriteAccelerationStructuresPropertiesKHR(poolInfo.queryCount, handles.data(), VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, queries->pool, 0);
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(queries);
    m_compactionQueries.push_back(std::move(queries));
  }

  bool AccelManager::compactBlas(Rc<DxvkContext> ctx, PooledBlas& blas, size_t& copiedBytes) {
    // Compacts a BLAS once its compacted size is known and the frame's budget allows.
    // The first copy of a frame may exceed the budget, so that a BLAS larger than the budget still gets compacted.
    const size_t size = blas.accelStructure->info().size;
    if (blas.compactedSize == 0 || blas.compactedSize >= size) {
      return false;
    }
    const size_t budget = size_t(StaticBlasOptions::compactionBudgetMB()) << 20;
    if (budget != 0 && copiedBytes != 0 && copiedBytes + size > budget) {
      // Forces the next frame to process the scene even when nothing changed, so that it compacts this BLAS.
      m_lastProcessedGeneration = UINT64_MAX;
      return false;
    }
    copiedBytes += size;

    // The PooledBlas switches to the copy, and buildTlas keeps the original alive while earlier frames may still trace it.
    const Rc<PooledBlas> compacted = createPooledBlas(blas.compactedSize, "BLAS Compacted");
    VkCopyAccelerationStructureInfoKHR copyInfo { VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR };
    copyInfo.src = blas.accelStructure->getAccelStructure();
    copyInfo.dst = compacted->accelStructure->getAccelStructure();
    copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
    ctx->vkCmdCopyAccelerationStructureKHR(&copyInfo);
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blas.accelStructure);
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(compacted->accelStructure);
    m_retiredBlas.emplace_back(std::move(blas.accelStructure), m_device->getCurrentFrameId());
    blas.accelStructure = compacted->accelStructure;
    blas.accelerationStructureReference = compacted->accelerationStructureReference;
    blas.awaitingCompaction = false;
    return true;
  }

  static void trackBlasBuildResources(const Rc<DxvkContext>& ctx, DxvkBarrierSet& execBarriers, const BlasEntry* blasEntry) {
    ScopedCpuProfileZone();

    {
      g_blasExtents.seen.fetch_add(1, std::memory_order_relaxed);

      // boundingBox lives on the INPUT RasterGeometry, not on the interleaved
      // RaytraceGeometry.
      const auto& bb = blasEntry->input.getGeometryData().boundingBox;
      if (bb.isValid()) {
        const Vector3 ext = bb.maxPos - bb.minPos;
        const float   diag = length(ext);

        if (std::isfinite(diag)) {
          g_blasExtents.valid.fetch_add(1, std::memory_order_relaxed);

          uint32_t bucket = 0;
          for (float t = 10.0f; bucket < 7u && diag >= t; t *= 10.0f)
            ++bucket;
          g_blasExtents.hist[bucket].fetch_add(1, std::memory_order_relaxed);

          const uint32_t prims = blasEntry->modifiedGeometryData.calculatePrimitiveCount();
          std::lock_guard<std::mutex> lk(g_blasExtents.topMu);

          // Keep top[] sorted descending: find the slot, shift the tail down,
          // then insert. Overwriting in place without the shift would leave the
          // lower slots holding whatever happened to land there first.
          for (int i = 0; i < 3; ++i) {
            if (diag > g_blasExtents.top[i].diag) {
              for (int j = 2; j > i; --j)
                g_blasExtents.top[j] = g_blasExtents.top[j - 1];
              g_blasExtents.top[i] = { diag, prims };
              break;
            }
          }
        }
      }
    }
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blasEntry->modifiedGeometryData.positionBuffer.buffer());
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blasEntry->modifiedGeometryData.indexBuffer.buffer());

    // TDR-DIAG: log the source buffer info for each BLAS build's geometry
    static uint32_t sBlasTrackLog = 0;
    if (sBlasTrackLog < 100) {
      ++sBlasTrackLog;
      const auto& pb = blasEntry->modifiedGeometryData.positionBuffer;
      const auto& ib = blasEntry->modifiedGeometryData.indexBuffer;
      Logger::info(str::format("[BLAS-TRACK] #", sBlasTrackLog,
        " posBuf=0x", std::hex, (uintptr_t)(pb.buffer() != nullptr ? pb.buffer().ptr() : nullptr),
        " posMF=0x", (pb.buffer() != nullptr ? pb.buffer()->memFlags() : 0),
        " posUsage=0x", (pb.buffer() != nullptr ? pb.buffer()->info().usage : 0u),
        " posSize=", std::dec, (pb.buffer() != nullptr ? pb.buffer()->info().size : 0),
        " | idxBuf=0x", std::hex, (uintptr_t)(ib.buffer() != nullptr ? ib.buffer().ptr() : nullptr),
        " idxMF=0x", (ib.buffer() != nullptr ? ib.buffer()->memFlags() : 0),
        " idxUsage=0x", (ib.buffer() != nullptr ? ib.buffer()->info().usage : 0u),
        " idxSize=", std::dec, (ib.buffer() != nullptr ? ib.buffer()->info().size : 0)));
    }

    auto& positionBuffer = blasEntry->modifiedGeometryData.positionBuffer.buffer();

    execBarriers.accessBuffer(
      positionBuffer->getSliceHandle(),
      positionBuffer->info().stages,
      positionBuffer->info().access,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_SHADER_READ_BIT);

    auto& indexBuffer = blasEntry->modifiedGeometryData.indexBuffer.buffer();

    execBarriers.accessBuffer(
      indexBuffer->getSliceHandle(),
      indexBuffer->info().stages,
      indexBuffer->info().access,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_SHADER_READ_BIT);

    // NV-DXVK [perf]: do NOT flush here.
    //
    // This function is called once per BLAS from the two collection loops in
    // mergeInstancesIntoBlas, and flushing per call turned the accumulating
    // barrier set into one global memory barrier per BLAS. [Perf.Barrier]
    // measured the result: 351 XFER|RT->ASBUILD barriers per frame with
    // img=0 buf=0 mem=351 — i.e. 351 full pipeline drains, all of them global
    // rather than resource-scoped, against a scene of only ~165 BLAS.
    //
    // Accumulating is both correct and the existing design intent: every access
    // added here is a read-for-AS-build, so there is no hazard between them, no
    // build command is issued anywhere inside mergeInstancesIntoBlas, and
    // buildBlases already flushes the whole set immediately before the batched
    // vkCmdBuildAccelerationStructuresKHR — its comment there says explicitly
    // that it exists to execute the barriers generated by mergeInstancesIntoBlas.
    // Dropping this call leaves that single flush covering the same accesses.
  }

  // Tracks the micromaps a BLAS was built with, so they outlive every command list that uses the BLAS.
  static void trackBoundOmms(const Rc<DxvkContext>& ctx, const PooledBlas& blas) {
    for (const Rc<DxvkOpacityMicromap>& omm : blas.getBoundOmms()) {
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(omm);
    }
  }

  void AccelManager::mergeInstancesIntoBlas(Rc<DxvkContext> ctx,
                                            DxvkBarrierSet& execBarriers,
                                            const std::vector<TextureRef>& textures,
                                            const CameraManager& cameraManager,
                                            InstanceManager& instanceManager,
                                            OpacityMicromapManager* opacityMicromapManager) {
    ScopedGpuProfileZone(ctx, "buildBLAS");

    // NV-DXVK [perf]: the overlap census holds THIS frame's boxes only — it is a
    // spatial question, so accumulating across frames would mix instances that
    // were never coresident. Cleared here rather than at the log point because
    // the census site below runs per instance and has no frame boundary of its
    // own. capacity is retained, so this does not allocate at steady state.
    {
      std::lock_guard<std::mutex> lk(g_tlasOverlap.mu);
      g_tlasOverlap.mins.clear();
      g_tlasOverlap.maxs.clear();
      g_tlasOverlap.prims.clear();
      g_tlasOverlap.diags.clear();
      g_tlasOverlap.vsHashes.clear();
      g_tlasOverlap.matHashes.clear();
    }

    // [Perf.Merge] CPU wall-time sub-split — find where mergeInstancesIntoBlas's
    // time goes (it ranges 17–150ms; the whole 60fps frame budget is 16.6ms).
    auto tMrg = std::chrono::steady_clock::now();
    int64_t mrg_setup = 0, mrg_loop = 0, mrg_census = 0, mrg_tcFlush = 0,
            mrg_dynBlas = 0, mrg_tail = 0, mrg_buildBlases = 0;
    // I4 split of the old loop= bucket: loopInst is the per-instance routing
    // walk plus the once-per-BLAS fill; loop= is now the persistent-bucket pass.
    int64_t mrg_loopInst = 0;
    // [Perf.Merge] mechanism counters for the unique-dynamic-BLAS loop: how many
    // are full-rebuilt this frame (build => createPooledBlas GPU alloc) vs refit
    // (update/BVH-refit) vs reused unchanged. Tells us whether dynBlas's 7-24ms is
    // allocation (build-heavy => fix BLAS persistence) or per-BLAS overhead
    // (reuse-heavy => cache the build-size query). No new log line; folded into the
    // existing throttled [Perf.Merge] emit.
    uint32_t mrgN_build = 0, mrgN_update = 0, mrgN_reuse = 0;
    auto markMrg = [&tMrg](int64_t& sink) {
      const auto now = std::chrono::steady_clock::now();
      sink = std::chrono::duration_cast<std::chrono::microseconds>(now - tMrg).count();
      tMrg = now;
    };

    auto& instances = instanceManager.getInstanceTable();
    const uint32_t currentFrame = m_device->getCurrentFrameId();

    // NV-DXVK: upstream's scene-generation fast path (skip the whole merge when
    // InstanceManager::getSceneGeneration() is unchanged) and its per-bucket
    // incremental cache are deliberately NOT used in this fork. Both are only
    // correct if every instance mutation calls notifySceneChanged(), and this
    // fork's instance layer mutates instances on paths upstream does not have
    // (fastInstanceUpdate, the sharded Phase2b apply, resident/held instances,
    // fanout splits). A missed bump there would reuse a stale BLAS/TLAS. The
    // equivalent saving comes from [Perf.MergeP] persistent buckets below, which
    // validate by content fingerprint instead of by a change counter, plus the
    // per-BLAS content-hash build skip in createBlasBuffersAndInstances.
    m_sceneUnchangedThisFrame = false;
    m_ommBindPending = false;
    m_lastProcessedGeneration = m_device->getCurrentFrameId();

    // The options the per-instance routing reads, once per merge.
    m_blasRouting.currentFrame = currentFrame;
    m_blasRouting.minPrimsInDynamicBlas = std::max(RtxOptions::minPrimsInDynamicBLAS(), 100u);
    m_blasRouting.maxPrimsInMergedBlas = RtxOptions::maxPrimsInMergedBLAS();
    m_blasRouting.separateChangingFrames = MergedBlasOptions::separateChangingFrames();
    m_blasRouting.newGeometryChangingFrames = MergedBlasOptions::newGeometryChangingFrames();
    m_blasRouting.persistStaticBlas = RtxOptions::persistStaticBlas();
    m_blasRouting.minimizeBlasMerging = RtxOptions::minimizeBlasMerging();
    m_blasRouting.forceMergeAllMeshes = RtxOptions::forceMergeAllMeshes();

    // Decide which geometries get a static BLAS before any instance is routed, so that all
    // instances of a geometry take the same route. This also starts a new m_scenePass, which
    // the GPU crash recorder keys its scene snapshot with: every frame is a new pass here.
    decideStaticBlasRouting(instances, currentFrame);

    // [SpawnGeomDiag.merge] Unconditional entry log so we can confirm the
    // running binary reaches this function. Past runs showed 0 [PI-route]
    // and 0 [PI-dispatch] entries despite SceneManager::prepareSceneData
    // logging that it had 100+ active instances; this isolates whether
    // the function is being called at all (vs being short-circuited
    // before it). Throttled to once per ~30 RT frames so the log stays
    // grep-friendly. instances.size() is BEFORE any merging — it's the
    // total RtInstance count handed to TLAS-build.
    {
      static uint32_t sMergeCallFrame = 0;
      if (RtxOptions::logGeomDiag() && (sMergeCallFrame++ % 30u) == 0) {
        Logger::info(str::format(
          "[SpawnGeomDiag.merge] frame=", m_device->getCurrentFrameId(),
          " mergeCallNum=", sMergeCallFrame,
          " instances=", instances.size()));
      }
    }

    // Allocate the transform buffer
    DxvkBufferCreateInfo info;
    // NV-DXVK [GpuScene]: TRANSFER_SRC so rtx.gpuScene.verify can read it back.
    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;

    info.size = align(instances.size() * sizeof(VkTransformMatrixKHR), kBufferAlignment);

    if (m_transformBuffer == nullptr || info.size > m_transformBuffer->info().size) {
      // TODO: allocate with some spare space to make reallocations less frequent
      m_transformBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Transform Buffer");
      m_transformBufferReplaced = true;
      Logger::debug("DxvkRaytrace: Vulkan Transform Buffer Realloc");
    }

    // NV-DXVK [Perf.Merge] 2026-12-19: RETAINED, not reallocated every frame.
    // At 5,600 instances these reserve ~270 KB + ~450 KB + ~45 KB and were freed
    // at scope exit. In the 18:23 run, after the process heap had ballooned,
    // setup= went 463 -> 5,000-8,400 us at the same instance count while the
    // loops between did not move, and merge= grew a ~3.1 ms gap over the sum of
    // its buckets -- time after the last mark, where these locals die.
    // Plain-old-data only, and dxvk-cs is the only caller.
    // FALSIFIER: if setup{alloc=} is ~0 and setup= is still in the thousands
    // after an alt-tab, the cost is in slots= or omm=, not here.
    const auto tSuAlloc = std::chrono::steady_clock::now();
    static std::vector<VkTransformMatrixKHR> instanceTransforms;
    static std::vector<VkAccelerationStructureBuildGeometryInfoKHR> blasToBuild;
    static std::vector<VkAccelerationStructureBuildRangeInfoKHR*> blasRangesToBuild;
    instanceTransforms.clear();
    blasToBuild.clear();
    blasRangesToBuild.clear();
    instanceTransforms.reserve(instances.size());
    blasToBuild.reserve(instances.size());
    blasRangesToBuild.reserve(instances.size());
    const int64_t mrg_suAlloc = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - tSuAlloc).count();

    // NV-DXVK [SpawnGeomDiag.ReorderedSize] Suspect: m_reorderedSurfaces is
    // cleared here; if the function that owns this clear is re-entered
    // multiple times per frame (or another path clears it between PI inserts
    // and readback), batches captured baseSurfaceIndex against a HIGH
    // m_reorderedSurfaces.size() but the readback sees a LOW size after the
    // later clear — explaining unmapped surfaceIndex values 8500-13000 even
    // though every PI BLAS has geometryCount=1. Logs the pre-clear size so
    // we can see how big the vector got before each clear; combined with the
    // post-insert peak (logged below) this exposes the multi-clear cycle.
    {
      static uint32_t s_clearLogN = 0;
      const uint32_t n = s_clearLogN++;
      if (RtxOptions::logGeomDiag() && (n < 200 || (n % 60u) == 0u)) {
        Logger::info(str::format(
          "[SpawnGeomDiag.ReorderedSize] clear#", n,
          " frameId=", m_device->getCurrentFrameId(),
          " preClearSize=", m_reorderedSurfaces.size(),
          " preClearSlotsPerType=[", m_pointInstancerSlotsPerType[0], ",",
                                      m_pointInstancerSlotsPerType[1], ",",
                                      m_pointInstancerSlotsPerType[2], "]"));
      }
    }
    // NV-DXVK [GpuScene] slice 8: m_reorderedSurfaces.clear() is GONE. A
    // surface's slot is no longer its position in this frame's array; it is
    // the base of a persistent run in m_surfaceSlots, kept across frames while
    // its key (instance cacheIdentity / bucket compat key) is acquired with the
    // same count. The owner table is rebuilt every walk -- it holds raw
    // RtInstance* and GC has just run, so a pointer carried over from last
    // frame could name a destroyed instance -- but the SLOTS persist, and the
    // run keys are integers, so nothing cross-frame can dangle.
    const auto tSuSlots = std::chrono::steady_clock::now();
    m_surfaceSlotsCompacted = m_surfaceSlots.beginFrame(RtxOptions::GpuScene::compactSlack());
    m_reorderedSurfaces.assign(m_surfaceSlots.highWater(), nullptr);
    m_reorderedSurfacesFirstIndexOffset.assign(m_surfaceSlots.highWater(), 0u);
    const int64_t mrg_suSlots = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - tSuSlots).count();
    if (++m_slotClaimWalk == 0u) {
      m_slotClaimWalk = 1u;
    }
    m_pointInstancerBatches.clear();
    m_activeDynamicBlases.clear();
    memset(m_pointInstancerSlotsPerType, 0, sizeof(m_pointInstancerSlotsPerType));

    // [BulkPush] reset per-frame tally; pushes from each of the 3 sites
    // (mask0bb, bucket, addBlas) get attributed to vsHash below.
    g_bulkPushTally.clear();
    // NV-DXVK debug: BLAS-BUILD-INPUT side tables cleared here (before pushes in this
    // function), not in buildBlases (which runs after pushes and would wipe them).
    m_debugBlasBuildEntries.clear();
    m_debugBlasBuildDstBlas.clear();

    // [SpawnGeomDiag.bisect] Bisect log — fires unconditionally on the
    // 1/30 throttle right before the existing [PI-route] block. If this
    // appears in the log but [PI-route] still doesn't, something inside
    // the [PI-route] block is silently aborting the call (likely a static
    // inline data-member access or a Logger::info code path that elides
    // the line). If this *also* doesn't appear, something between
    // [SpawnGeomDiag.merge] and here is bailing.
    {
      static uint32_t sBisect1 = 0;
      if (RtxOptions::logGeomDiag() && (sBisect1++ % 30u) == 0) {
        Logger::info(str::format(
          "[SpawnGeomDiag.bisect] preProbeB call=", sBisect1,
          " instances=", instances.size()));
      }
    }

    // NV-DXVK (debug probe B): emit previous frame's addBlas vs addPI routing counts,
    // then reset. Logs every frame so we see BSP-fanout survival across the session.
    {
      static uint32_t sProbeBFrame = 0;
      static uint32_t sProbeBLastLogFrame = 0xFFFFFFFFu;
      // NV-DXVK [perf]: gated on rtx.logGeomDiag. Note this one is EVERY frame,
      // not throttled. The counter resets below stay ungated so the tallies
      // remain correct whenever the probe is switched back on.
      if (RtxOptions::logGeomDiag() && sProbeBFrame != sProbeBLastLogFrame) {
        // Always log (lightweight, ~1 line per frame): addBlas count, PI count, total PI instances, bucket/instance totals.
        Logger::info(str::format(
          // [SpawnGeomDiag] renamed from [PI-route] so it bypasses the
          // log.cpp filter that drops "[PI-" without RTX_D3D11_DIAG=1.
          // Same content as before — addBlas/addPI counts per frame.
          "[SpawnGeomDiag.PIroute] frame=", sProbeBFrame,
          " addBlas=", s_probeB_addBlasCount,
          " addPI=", s_probeB_addPICount,
          " PI_instances=", s_probeB_addPIInstances,
          " totalRtInstances=", instances.size()));
        sProbeBLastLogFrame = sProbeBFrame;
      }
      ++sProbeBFrame;
      s_probeB_addBlasCount = 0;
      s_probeB_addPICount = 0;
      s_probeB_addPIInstances = 0;
    }
    // [SpawnGeomDiag.bisect] Second bisect — fires *after* the [PI-route]
    // block. If this fires but [PI-route] doesn't, the issue is isolated
    // to the [PI-route] Logger::info call itself (e.g. Logger::info elides
    // identical messages, or one of the s_probeB_* statics has a stale
    // address/linker conflict).
    {
      static uint32_t sBisect2 = 0;
      if (RtxOptions::logGeomDiag() && (sBisect2++ % 30u) == 0) {
        Logger::info(str::format(
          "[SpawnGeomDiag.bisect] postProbeB call=", sBisect2,
          " probeB=[blas=", s_probeB_addBlasCount,
          " pi=", s_probeB_addPICount,
          " piInst=", s_probeB_addPIInstances, "]"));
      }
    }

    // NV-DXVK (debug probe E): clear last frame's captured BLAS position buffer
    // ref so the readback path in dispatchPointInstancerCulling doesn't dereference
    // a stale Rc on a frame with zero PI batches.
    s_probeE_posBuffer    = nullptr;
    s_probeE_posSliceOff  = 0;
    s_probeE_posElemOff   = 0;
    s_probeE_posStride    = 0;
    s_probeE_vertexCount  = 0;
    s_probeE_posFormat    = VK_FORMAT_UNDEFINED;
    s_probeE_blasRef      = 0;
    s_probeF_baseSurfaceIndex = 0;
    s_probeF_valid = false;
    for (auto& instances : m_mergedInstances) {
      instances.clear();
    }
    for (auto& sources : m_mergedSources) {
      sources.clear();
    }

    if (instances.size() > CUSTOM_INDEX_SURFACE_MASK) {
      ONCE(Logger::err(str::format("DxvkRaytrace: instance count (", instances.size(),
        ") exceeds the maximum surface index (", CUSTOM_INDEX_SURFACE_MASK,
        ") representable in ", SURFACE_INDEX_BIT_COUNT, "-bit instanceCustomIndex field. "
        "Surfaces beyond the limit will alias index 0.")));
    }

    const auto tSuOmm = std::chrono::steady_clock::now();
    if (opacityMicromapManager) {
      opacityMicromapManager->onFrameStart(ctx);
      // If OMM options changed in a way that requires BLAS rebuilds (e.g. binding
      // toggled off/on), force all buckets dirty next iteration.
      if (opacityMicromapManager->consumeNeedsBlasRebuild()) {
        m_ommBindPending = true;
      }

      // usesOpacityMicromap() depends on candidate processing for the current
      // OMM generation. Run it before BLAS routing so OMM binding decisions are
      // made with current-frame eligibility.
      if (opacityMicromapManager->isActive()) {
        opacityMicromapManager->processOmmCandidates(instanceManager, textures);
      }
    }
    const int64_t mrg_suOmm = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - tSuOmm).count();

    // NV-DXVK [Perf.MergeP]: the buckets are now the PERSISTENT member --
    // on reuse frames they carry over untouched; on rebuild frames they are
    // cleared and repopulated exactly like the old per-frame local.
    std::vector<std::unique_ptr<BlasBucket>>& blasBuckets = m_persistBuckets;
    m_persistScratch.clear();

    // A BLAS of its own holds one build geometry, but an instance that binds opacity micromaps per billboard splits its geometry into one per billboard.
    // The instances share the build geometries of their BlasEntry, so all instances of such a geometry are merged, whatever their geometry flags.
    // This is decided before routing, so that the order of the instances does not matter.
    if (opacityMicromapManager && opacityMicromapManager->isActive()) {
      for (RtInstance* instance : instances) {
        if (instance->isHidden() || instance->isMarkedForGC() || instance->getVkInstance().mask == 0 || instance->getBillboardCount() == 0) {
          continue;
        }
        BlasEntry* blasEntry = instance->getBlas();
        if (usesSplitBillboardGeometry(*blasEntry, *instance, opacityMicromapManager)) {
          blasEntry->splitLayoutPass = m_scenePass;
        }
      }
    }

    size_t totalScratchMemory = 0;

    // NOTE: Would like to use the BLAS Linked instances here, but that misses viewmodel and virtual instances
    // The groups live in m_uniqueDynamicBlas: one per geometry and set of geometry flags, since a BLAS bakes the flags in.
    resetUniqueDynamicBlasGroups();

    // NV-DXVK debug: routing stats per frame for PI vs non-PI instances.
    struct RoutingStats {
      uint32_t total = 0;        uint32_t hidden = 0;       uint32_t mask0 = 0;
      uint32_t routedDynamic = 0; uint32_t routedMerged = 0; uint32_t earlyContinue = 0;
      uint32_t routedStaticPersist = 0; // subset of routedDynamic pulled in by rtx.persistStaticBlas
      uint32_t routedStaticBlas = 0;    // subset of routedDynamic on a compacted static BLAS (rtx.staticBlas)
    } piStats {}, normStats {};

    // NV-DXVK [SurfaceIndexStability]: build a stable iteration order so
    // that surfaceIndex (which is assigned per-frame from iteration
    // position via `m_reorderedSurfaces.size()`) stays consistent across
    // frames for the same logical entity.
    //
    // Without this sort, GC's swap+pop_back removal in InstanceManager::
    // garbageCollection reshuffles m_instances every frame as instances
    // retire — every instance AFTER a removal point shifts down by one,
    // and their surfaceIndex shifts with them. The GBuffer was painted
    // with last frame's surfaceIndex; this frame's read of that index
    // now resolves to a DIFFERENT instance (or no instance at all), which
    // appears as the "STALE" classification in [Coverage] UNMAPPED logs
    // and visually as large black/wrong rectangular blocks on whatever
    // the moved instance was rendering.
    //
    // Stable ordering: instances with stablePropId > 0 first, sorted by
    // propId, then instances with stablePropId == 0 in their original
    // order (preserving existing behavior for non-tagged geometry).
    //
    // - propId-tagged instances (sub-view content, bone-animated entities)
    //   sit at the low end of the surface table. Their relative order
    //   depends only on propId values, which are stable across frames
    //   per the SpatialMap dedup design.
    // - propId=0 instances (regular main-world geometry) sit after them.
    //   Reshuffles among them don't affect propId-tagged surfaceIndex
    //   because they're after the propId block.
    //
    // stable_sort preserves relative order for equal-propId entries
    // (including all propId=0 entries among themselves), so we don't
    // regress non-tagged behavior.
    //
    // Cost: O(N log N) per frame for N ~ a few thousand instances —
    // negligible vs the TLAS build that follows.
    // NV-DXVK [perf] 2026-08-08 (handoff d §3, merge loop): the ordering the
    // stable_sort produced is exactly [propId-tagged, sorted by propId,
    // ties in original order] ++ [untagged, original order] — and the tagged
    // population is ~63 instances of ~15.5k ([FindStage] withPropId). A full
    // stable_sort paid O(N log N) compares PLUS a temporary-buffer
    // allocation over all 15.5k pointers every frame to order 63 of them.
    // Replaced with a stable partition (one O(N) pass into two member
    // vectors, preserving relative order in each) and a sort of only the
    // tagged block. Byte-identical output order by construction; the
    // [SurfaceIndexStability] contract above is unchanged.
    //
    // NV-DXVK [GpuScene] slice 8: SUPERSEDED, and the partition + sort above is
    // DELETED. Both existed only to make an unstable thing -- a slot that was a
    // position in this frame's array -- look stable, and sec 5.1 said they
    // would fall out once slots were real. They are: a surface's slot is now
    // its persistent run in m_surfaceSlots, so iteration order no longer
    // decides any slot. The one place order still matters is INSIDE a merged
    // bucket (geometry index = slot offset), and that is fixed at the source:
    // m_persistScratch is sorted by instance cacheIdentity before the buckets
    // are compared or built, so bucket contents are independent of the
    // instance table's GC reshuffles, and a newly created instance (highest
    // cacheIdentity) lands at the END of its bucket instead of shifting it.
    const std::vector<RtInstance*>& sortedInstances = instances;

    // NV-DXVK [TlasCensus]: COMPLETE per-frame inventory of every instance that
    // reaches TLAS build — including point-instancer / fanout / sub-view content
    // that PassCensus (processSceneObject) never sees. This is the layer that
    // actually differs between view 1 and view 2 (geometry appearing in one and
    // missing in the other). Bucketed by (vsHash): how many instances, how many
    // are PI, how many are BUILT vs DROPPED (hidden or mask==0 -> not ray-traced),
    // total prims, OR of masks, and world-translation AABB. Flushed after the
    // loop (this loop IS one frame's TLAS build). Diff a view-1 frame against a
    // view-2 frame: a vsHash with builtN>0 in view 1 but builtN==0 (or absent)
    // in view 2 is the geometry that vanished; the reverse is what appeared.
    struct TcEntry {
      uint32_t total = 0, pi = 0, built = 0, droppedHidden = 0, droppedMask0 = 0;
      uint64_t prims = 0; uint32_t maskOr = 0;
      float mn[3] = { 1e30f, 1e30f, 1e30f };
      float mx[3] = { -1e30f, -1e30f, -1e30f };
      // NV-DXVK [TlasCensus] view1-vs-view2 tie-breakers. When origin, camFwd,
      // projection AND per-VS built/AABB/mask are all identical between a
      // sky-present (view1) and a black (view2) frame, the only thing left that
      // can make identical primary rays hit-vs-miss the same geometry is the
      // per-instance FACING / WINDING / category / mask-AND, none of which the
      // translation-only AABB or maskOr above can show. So also track:
      //  - flip:      # instances with isFrontFaceFlipped (FLIP_FACING bit)
      //  - vkFlagsOr/And: OR/AND of VkInstance.flags (bit0 FACING_CULL_DISABLE,
      //                   bit1 FLIP_FACING) — if cull-disable drops or facing
      //                   flips in view2, back-faces cull and rays pass through.
      //  - maskAnd:   AND of masks (catches a per-instance mask=0 that maskOr hides)
      //  - negDet:    # instances whose o2w 3x3 basis determinant is < 0
      //               (mirrored transform → winding flips → cull; the
      //               drawClockwise!=objectToWorldMirrored root, see backface-fix)
      //  - catOr:     OR of categoryFlags (sub-view / reproject category bits)
      uint32_t flip = 0, negDet = 0;
      uint32_t vkFlagsOr = 0, vkFlagsAnd = 0xFFFFFFFFu;
      uint32_t maskAnd = 0xFFu;
      uint64_t catOr = 0;
      // GROUND-TRUTH ray transform: VkInstance.transform is what the TLAS uses
      // for intersection (surface.objectToWorld logged in wMin/wMax may be
      // PRE-reproject — it reads z=1.5616e7 for the sub-view shell in BOTH
      // views). If the reprojected shell is placed NEAR in view1 (rays hit it,
      // finiteZ~12k) but FAR/degenerate in view2 (rays miss → black), the
      // translation and/or scale here differ even when wMin/wMax match.
      float vtMn[3] = { 1e30f, 1e30f, 1e30f };
      float vtMx[3] = { -1e30f, -1e30f, -1e30f };
      float scMn = 1e30f, scMx = -1e30f;  // column-0 basis length (uniform-scale proxy)
      // TRUE transformed geometry world-AABB (the translation AABB wMin/wMax is
      // useless for scale-1000 reprojected sub-views — it's just the instance
      // origin). This transforms the BLAS object-space bbox corners by o2w, so it
      // matches what [SkyTrace.topHitWorld] reports as the hit region — letting us
      // NAME which VS the sky backdrop is by AABB containment.
      float geomMn[3] = { 1e30f, 1e30f, 1e30f };
      float geomMx[3] = { -1e30f, -1e30f, -1e30f };
      // BLAS freshness — the 148-frame black LATCH points at a STALE cached BLAS
      // (built once, possibly degenerate, reused until a rebuild flips it). If
      // the backdrop's frameLastUpdated lags the current frame during black and
      // jumps to current at the sky-return frame, that's the root. dynNonNull
      // counts dynamic (rebuilt-each-frame) BLASes; a static cached BLAS has 0.
      uint32_t fluMn = 0xFFFFFFFFu, fluMx = 0;  // frameLastUpdated min/max
      uint32_t fcMn  = 0xFFFFFFFFu;             // earliest frameCreated
      uint32_t dynNonNull = 0;                  // # instances with a dynamic BLAS
    };
    std::unordered_map<uint64_t, TcEntry> tcMap;
    uint32_t tcTotalBuilt = 0;
    // NV-DXVK [perf]: read the option ONCE here, not per instance. The census
    // below runs inside the per-instance loop (~460 iterations/frame) and its
    // accumulation was measured at ~574 us/frame plus two steady_clock::now()
    // calls per instance for the mrg_census timer. With this false the whole
    // block, its timestamps, and the flush after the loop all fall away.
    const bool geomDiagOn = RtxOptions::logGeomDiag();

    // NV-DXVK [perf] 2026-08-08: routing-decision option reads hoisted out of
    // the per-instance loop below -- they were re-read for each of ~15k
    // instances per frame. Same pattern (and same reason) as geomDiagOn above.
    // They now live in m_blasRouting, filled at the top of this function, because
    // requestsOwnBlas reads them for decideStaticBlasRouting too.
    // NV-DXVK [perf] 2026-08-08e: same hoist, one straggler the 2026-08-08
    // pass missed -- this one was still re-read inside the loop for each of
    // ~15k instances per frame (the perfCullInstancesLargerThan block below).
    const float    mrgOptCullLargerThan  = RtxOptions::perfCullInstancesLargerThan();

    // NV-DXVK [SceneCull] ARCHITECTURE_OVERHAUL.md slice 9: the scene cull moved
    // to the GPU (rtx_scene_cull.h). The union-of-keeps loop that ran in the
    // instance loop below -- per RtInstance, 8 corner transforms, a clip-space
    // outcode, the keep terms and the solid-angle reject, zeroing the mask before
    // bucketing -- is DELETED. Its hoisted setup (options, camera, per-light
    // extrusions) is SceneCullPass::beginFrame, called here; its verdict is
    // scene_cull.slangh, run over every CPU-owned TLAS entry after the instance
    // upload (prepareSceneData) and over every PointInstancer instance by the PI
    // culling shader. The BLAS set, the bucket membership and the surface slots
    // no longer depend on the view. RtxOptions::SceneCull documents every term.
    m_sceneCull.beginFrame(ctx, cameraManager, currentFrame);
    g_propFadeCamera = cameraManager.getMainCamera().getPosition();

    markMrg(mrg_setup);
    for (RtInstance* instance : sortedInstances) {
      const bool isPi = (instance->surface.instancesToObject != nullptr);
      RoutingStats& s = isPi ? piStats : normStats;
      ++s.total;

      // [TlasCensus] accumulation — every instance, before any routing.
      const auto tCensus0 = geomDiagOn ? std::chrono::steady_clock::now()
                                      : std::chrono::steady_clock::time_point {};
      if (geomDiagOn) {
        BlasEntry* tcBe = instance->getBlas();
        if (tcBe != nullptr) {
          const uint64_t tcVs = static_cast<uint64_t>(
            tcBe->input.getTransformData().vertexShaderHash);
          const uint32_t tcMask = instance->getVkInstance().mask;
          const bool tcHidden = instance->isHidden();
          const bool tcBuilt = (!tcHidden && tcMask != 0u);
          TcEntry& te = tcMap[tcVs];
          te.total += 1;
          if (isPi) te.pi += 1;
          if (tcHidden) te.droppedHidden += 1;
          else if (tcMask == 0u) te.droppedMask0 += 1;
          if (tcBuilt) { te.built += 1; ++tcTotalBuilt; }
          te.prims += tcBe->modifiedGeometryData.calculatePrimitiveCount();
          te.maskOr |= tcMask;
          const auto& tcO2w = instance->surface.objectToWorld;
          for (int a = 0; a < 3; ++a) {
            const float t = tcO2w[3][a];
            te.mn[a] = std::min(te.mn[a], t);
            te.mx[a] = std::max(te.mx[a], t);
          }
          // Facing / winding / category tie-breakers (see TcEntry comment).
          const uint32_t tcVkFlags = instance->getVkInstance().flags;
          te.vkFlagsOr  |= tcVkFlags;
          te.vkFlagsAnd &= tcVkFlags;
          te.maskAnd    &= tcMask;
          if (instance->isFrontFaceFlipped) te.flip += 1;
          te.catOr |= static_cast<uint64_t>(instance->getCategoryFlags().raw());
          // o2w is column-major (tcO2w[col][row]); basis = columns 0,1,2.
          const float dt =
              tcO2w[0][0] * (tcO2w[1][1] * tcO2w[2][2] - tcO2w[1][2] * tcO2w[2][1])
            + tcO2w[0][1] * (tcO2w[1][2] * tcO2w[2][0] - tcO2w[1][0] * tcO2w[2][2])
            + tcO2w[0][2] * (tcO2w[1][0] * tcO2w[2][1] - tcO2w[1][1] * tcO2w[2][0]);
          if (dt < 0.0f) te.negDet += 1;
          // Ground-truth ray transform (VkTransformMatrixKHR: float[3][4], row-major;
          // matrix[r][3] = translation row r; column 0 = (m[0][0],m[1][0],m[2][0])).
          const auto& vt = instance->getVkInstance().transform.matrix;
          for (int r = 0; r < 3; ++r) {
            te.vtMn[r] = std::min(te.vtMn[r], vt[r][3]);
            te.vtMx[r] = std::max(te.vtMx[r], vt[r][3]);
          }
          // squared column-0 length (avoids a <cmath> dependency; a near shell
          // ~1 vs a reproject scale ~1000 still reads 1 vs ~1e6 here).
          const float scSq = vt[0][0] * vt[0][0] + vt[1][0] * vt[1][0] + vt[2][0] * vt[2][0];
          te.scMn = std::min(te.scMn, scSq);
          te.scMx = std::max(te.scMx, scSq);
          // True transformed geometry world-AABB: 8 object-bbox corners * o2w.
          const auto& bb = tcBe->input.getGeometryData().boundingBox;
          const float bx[2] = { bb.minPos.x, bb.maxPos.x };
          const float by[2] = { bb.minPos.y, bb.maxPos.y };
          const float bz[2] = { bb.minPos.z, bb.maxPos.z };
          for (int ci = 0; ci < 8; ++ci) {
            const float px = bx[(ci >> 0) & 1];
            const float py = by[(ci >> 1) & 1];
            const float pz = bz[(ci >> 2) & 1];
            const float wx = tcO2w[0][0]*px + tcO2w[1][0]*py + tcO2w[2][0]*pz + tcO2w[3][0];
            const float wy = tcO2w[0][1]*px + tcO2w[1][1]*py + tcO2w[2][1]*pz + tcO2w[3][1];
            const float wz = tcO2w[0][2]*px + tcO2w[1][2]*py + tcO2w[2][2]*pz + tcO2w[3][2];
            te.geomMn[0] = std::min(te.geomMn[0], wx); te.geomMx[0] = std::max(te.geomMx[0], wx);
            te.geomMn[1] = std::min(te.geomMn[1], wy); te.geomMx[1] = std::max(te.geomMx[1], wy);
            te.geomMn[2] = std::min(te.geomMn[2], wz); te.geomMx[2] = std::max(te.geomMx[2], wz);
          }
          // BLAS freshness (stale-cached-BLAS test for the black latch).
          te.fluMn = std::min(te.fluMn, tcBe->frameLastUpdated);
          te.fluMx = std::max(te.fluMx, tcBe->frameLastUpdated);
          te.fcMn  = std::min(te.fcMn,  tcBe->frameCreated);
          if (tcBe->getLastDynamicBlas() != nullptr) te.dynNonNull += 1;
        }
      }
      // Guarded: with geomDiagOn false, tCensus0 is a default-constructed
      // time_point and this subtraction would produce garbage, not zero.
      if (geomDiagOn) {
        mrg_census += std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - tCensus0).count();
      }

      // NV-DXVK TF2 VIEWMODEL TRACE: every RtInstance entering TLAS processing,
      // dumped before any filter/routing. Identifies per-instance VS hash +
      // hidden/mask state so we can pinpoint where the gun (ef94e6c7) drops
      // out. Throttled to ef94 draws so we don't flood with world geometry.
      {
        static uint32_t sInstLog = 0;
        BlasEntry* bentry = instance->getBlas();
        if (bentry && sInstLog < 100) {
          ++sInstLog;
          const XXH64_hash_t vsH = bentry->input.getTransformData().vertexShaderHash;
          const uint32_t vsHi = static_cast<uint32_t>(vsH >> 32);
          const uint32_t vsLo = static_cast<uint32_t>(vsH & 0xFFFFFFFFu);
          const auto& o2w = instance->surface.objectToWorld;
          const uint32_t primCount = bentry->modifiedGeometryData.calculatePrimitiveCount();
          const uint32_t numBones = bentry->input.getSkinningState().numBones;
          const uint32_t numBonesPerVert = bentry->input.getSkinningState().numBonesPerVertex;
          Logger::info(str::format(
            "[AccelMgr.instEnter] #", sInstLog,
            " vsHash=0x", std::hex, vsHi, vsLo, std::dec,
            " isPi=", (isPi ? 1 : 0),
            " mask=0x", std::hex, instance->getVkInstance().mask, std::dec,
            " hidden=", (instance->isHidden() ? 1 : 0),
            " prims=", primCount,
            " numBones=", numBones,
            " bpv=", numBonesPerVert,
            " linkedInstances=", bentry->getLinkedInstances().size(),
            " hasDynamicBlas=", (bentry->getLastDynamicBlas() != nullptr ? 1 : 0),
            " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")"));
        }
      }

      // [SpawnGeomDiag.Drop] Per-matHash log showing the EXACT reason
      // a draw is skipped at mergeInstancesIntoBlas. Once per
      // (vsHash, matHash, reason) tuple. Diff against
      // [SpawnGeomDiag.DrawIn] — every dropped matHash should have a
      // matching Drop entry here. If a matHash is in DrawIn but
      // appears in NEITHER DrawOut NOR Drop, the dropoff is even
      // earlier (e.g. submitDrawState's bufferCache overflow / sky
      // filter / replacement substitution).
      auto logDrop = [&](const char* reason) {
        // NV-DXVK [perf] 2026-08-08: gate the WORK, not just the line. This ran
        // for every hidden/mask0 instance every frame -- thousands of process-
        // global mutex acquires + set lookups per frame on dxvk-cs -- to decide
        // whether to emit a one-shot diagnostic. Same defect class as the
        // world-extent census (see rtx.logMapGate's note: the cost is cache-
        // coherence traffic, not arithmetic). geomDiagOn is the loop-hoisted
        // read of the same option that gates this probe's consumers.
        if (!geomDiagOn) return;
        BlasEntry* be = instance->getBlas();
        if (be == nullptr) return;
        const uint64_t vsHash = static_cast<uint64_t>(
          be->input.getTransformData().vertexShaderHash);
        const uint64_t matHash = static_cast<uint64_t>(
          be->input.getMaterialData().getHash());
        const uint64_t key = vsHash
          ^ ((matHash << 1) | (matHash >> 63))
          ^ (uint64_t(reason[0]) * 0x9e3779b1ull);
        static std::mutex sDropMu;
        static std::unordered_set<uint64_t> sDropSeen;
        bool first = false;
        {
          std::lock_guard<std::mutex> lk(sDropMu);
          first = sDropSeen.insert(key).second;
        }
        if (first) {
          const uint32_t primCount = be->buildRanges.empty() ? 0u
            : be->buildRanges[0].primitiveCount;
          Logger::info(str::format(
            "[SpawnGeomDiag.Drop] reason=", reason,
            " vsHash=0x", std::hex, vsHash, std::dec,
            " matHash=0x", std::hex, matHash, std::dec,
            " primCnt=", primCount,
            " vCnt=", be->modifiedGeometryData.vertexCount,
            " mask=0x", std::hex, instance->getVkInstance().mask, std::dec,
            " isHidden=", (instance->isHidden() ? 1 : 0),
            " matType=", static_cast<int>(instance->getMaterialType()),
            " isUnordered=", (instance->usesUnorderedApproximations() ? 1 : 0),
            " isViewMdl=", (instance->isViewModel() ? 1 : 0),
            " isVMRef=", (instance->isViewModelReference() ? 1 : 0),
            " isSubsurf=", (instance->isSubsurface() ? 1 : 0),
            " catRaw=0x", std::hex,
            static_cast<uint64_t>(instance->getCategoryFlags().raw()),
            std::dec));
        }
      };

      if (instance->isHidden()) {
        ++s.hidden;
        logDrop("hidden");
        continue;
      }

      // Skip instances that are pending GC — their m_linkedBlas may be dangling
      // (e.g. persistent renderer-created clones whose source BLAS was freed).
      if (instance->isMarkedForGC()) {
        continue;
      }

      // NV-DXVK [perf]: DIAGNOSTIC — remove instances whose world AABB is larger
      // than perfCullInstancesLargerThan, to test the TLAS fan-out theory head on.
      //
      // [Perf.TlasOverlap] shows a ray at the camera sitting inside ~45 instance
      // boxes, six of them map-spanning (diag 38k-43k, four sharing 42945.3
      // exactly). Forensics can establish that the fan-out exists but not that it
      // is what costs 140 ms. Taking the offenders out of ray visibility and
      // watching gb_primaryRays is the experiment that settles it: collapse
      // proves it, no movement refutes it and I stop pursuing the theory.
      //
      // Placed BEFORE the mask==0 check on purpose. Zeroing the mask further down
      // would not work for instances that get merged into a shared BLAS — their
      // geometry is baked into that BLAS and the bucket's mask is the OR of its
      // members, so a zeroed member stays visible. Setting it here routes culled
      // instances through the existing mask0 path, which already handles the OMM
      // and billboard bookkeeping correctly, so nothing downstream is disturbed.
      //
      // Geometry visibly disappears while this is set. Measurement knob, not a
      // fix — 0 disables it.
      {
        const float cullAbove = mrgOptCullLargerThan;
        const BlasEntry* cullBlas = (cullAbove > 0.0f) ? instance->getBlas() : nullptr;
        if (cullBlas != nullptr) {
          const auto& cullBox = cullBlas->input.getGeometryData().boundingBox;
          if (cullBox.isValid()) {
            const Matrix4 cullO2w = instance->getTransform();
            Vector3 lo { FLT_MAX, FLT_MAX, FLT_MAX };
            Vector3 hi { -FLT_MAX, -FLT_MAX, -FLT_MAX };
            for (uint32_t c = 0; c < 8; ++c) {
              const Vector3 corner {
                (c & 1u) ? cullBox.maxPos.x : cullBox.minPos.x,
                (c & 2u) ? cullBox.maxPos.y : cullBox.minPos.y,
                (c & 4u) ? cullBox.maxPos.z : cullBox.minPos.z,
              };
              const Vector4 w = cullO2w * Vector4(corner.x, corner.y, corner.z, 1.0f);
              lo.x = std::min(lo.x, w.x); hi.x = std::max(hi.x, w.x);
              lo.y = std::min(lo.y, w.y); hi.y = std::max(hi.y, w.y);
              lo.z = std::min(lo.z, w.z); hi.z = std::max(hi.z, w.z);
            }
            const float cullDiag = length(hi - lo);
            if (std::isfinite(cullDiag) && cullDiag > cullAbove) {
              instance->getVkInstance().mask = 0;
              std::lock_guard<std::mutex> lk(g_tlasOverlap.mu);
              ++g_tlasOverlap.culled;
            }
          }
        }
      }

      // NV-DXVK [SceneCull] slice 9: the per-instance cull that sat here (mask=0
      // before the mask==0 early-out below, so a culled instance left its
      // bucket) is DELETED -- see m_sceneCull.beginFrame above. The verdict runs
      // on the GPU per TLAS entry, where a culled entry keeps its BLAS, its
      // bucket and its surface slot.

      // If the instance has zero mask, do not build BLAS for it: no ray can intersect this instance.
      if (instance->getVkInstance().mask == 0) {
        ++s.mask0;
        logDrop("mask0");
        
        bool needsOpacityMicromap = instance->isViewModelReference() && opacityMicromapManager;
        bool hasBillboards = instance->getBillboardCount() > 0;

        // OMM requests and billboards need a valid surface.
        // Particles on the player model generate valid billboards but their geometric instance mask is set to 0.
        if (needsOpacityMicromap || hasBillboards) {
          const uint32_t slot = acquireSurfaceRun(
            SurfaceSlotTable::instanceRunKey(instance->getCacheIdentity()), 1u, instance, nullptr);
          if (slot != SurfaceSlotTable::kNoSlot) {
            instance->setSurfaceIndex(slot);
            tallyReorderedPush(instance, "mask0bb");
          }
        }

        continue;
      }

      // Find the blas entry for this instance early so we can check the dynamic/merged cache.
      BlasEntry* blasEntry = instance->getBlas();
      assert(blasEntry);

      // NV-DXVK [Perf.MergeP]: fillGeometryInfoFromBlasEntry used to run HERE
      // for every instance, before routing. It moved into the routing
      // branches: dynamic instances fill immediately (the dynBlas loop needs
      // buildGeometries this frame); merged instances fill in the deferred
      // [Perf.MergeP] pass after this loop -- and not at all on reuse frames,
      // where last frame's identical fill persists on the BlasEntry. The one
      // routing input that read the fill's output (buildGeometries.size() in
      // forceMergedBlas) is re-derived from the fill's own branch condition
      // below (mrgGeomCount), so routing is decided from the same facts.

      // NV-DXVK [perf]: WORLD-space instance extent census.
      //
      // [Perf.GpuPass] pins ~135 ms/frame on pt_gbuffer — primary ray casting
      // alone, which should be single-digit ms at ~1 MP on this hardware. PSR,
      // the indirect integrator, NRC and secondary bounces have each been ruled
      // out by A/B, so it is raw traversal, and traversal cost is set by the
      // TLAS.
      //
      // The earlier census in trackBlasBuildResources measured OBJECT-space BLAS
      // bounds and came back clean — but that cannot see the failure that
      // matters here: a BLAS with a sane 100-unit box, instanced through an
      // objectToWorld carrying a garbage scale, produces a world AABB spanning
      // the map. Every primary ray then descends into it. This codebase already
      // has a GARBAGE-O2W census and a finiteness/magnitude guard on that exact
      // transform, so it is a known failure mode here.
      //
      // Transform the 8 object-space corners and take the world min/max — the
      // same bound the TLAS builder sees.
      // NV-DXVK [perf]: the WHOLE census is gated on rtx.logGeomDiag, not just
      // the push_backs inside it.
      //
      // The gate below at the g_tlasOverlap block already said "both ends move
      // together", but it only ever wrapped the push_backs. Everything around
      // them ran on every instance of every frame regardless of the option:
      // the 8 corner transforms, the four atomic RMWs, and — the expensive one
      // — the g_worldExtents.topMu lock acquired PER INSTANCE to maintain a
      // top-3 list. [Perf.World] measures 8375 instances/frame reaching here,
      // so that is ~67k matrix-vector products and ~8.4k uncontended lock
      // round trips per frame, on dxvk-cs, which [Perf.CsSplit] shows at
      // busyPct=98.2 and is the thread the frame is currently sized by.
      //
      // This census was written to diagnose pt_gbuffer sitting at ~135 ms/frame
      // (see the comment below). That is resolved — [Perf.GpuPass] now reports
      // gb_primaryRays at ~3.2 ms — so the census is answering a closed
      // question at full per-frame cost. Gating it costs nothing: its only
      // consumer is the [Perf.World] emit, which is itself a diagnostic, and
      // turning rtx.logGeomDiag on restores both ends exactly as before.
      if (geomDiagOn) {
        const auto& objBox = blasEntry->input.getGeometryData().boundingBox;
        if (objBox.isValid()) {
          const Matrix4 o2w = instance->getTransform();

          Vector3 wMin { FLT_MAX, FLT_MAX, FLT_MAX };
          Vector3 wMax { -FLT_MAX, -FLT_MAX, -FLT_MAX };

          for (uint32_t c = 0; c < 8; ++c) {
            const Vector3 corner {
              (c & 1u) ? objBox.maxPos.x : objBox.minPos.x,
              (c & 2u) ? objBox.maxPos.y : objBox.minPos.y,
              (c & 4u) ? objBox.maxPos.z : objBox.minPos.z,
            };
            const Vector4 w = o2w * Vector4(corner.x, corner.y, corner.z, 1.0f);
            wMin.x = std::min(wMin.x, w.x); wMax.x = std::max(wMax.x, w.x);
            wMin.y = std::min(wMin.y, w.y); wMax.y = std::max(wMax.y, w.y);
            wMin.z = std::min(wMin.z, w.z); wMax.z = std::max(wMax.z, w.z);
          }

          const float wDiag = length(wMax - wMin);
          const float oDiag = length(objBox.maxPos - objBox.minPos);

          if (std::isfinite(wDiag)) {
            g_worldExtents.count.fetch_add(1, std::memory_order_relaxed);

            // Keep the box itself, not just its size — the overlap question
            // needs positions, which the diagonal histogram throws away.
            // Instances culled by perfCullInstancesLargerThan never reach here,
            // so the census always describes the TLAS that was actually built.
            //
            // NV-DXVK [perf]: gated on rtx.logGeomDiag (via geomDiagOn). This is
            // the PRODUCER for the [Perf.TlasOverlap] consumer in buildBlases,
            // and it runs per instance (~460x/frame): a mutex acquire plus six
            // vector push_backs each. Gating only the consumer would leave all
            // of that cost in the merge loop, so both ends move together.
            if (geomDiagOn) {
              std::lock_guard<std::mutex> lk(g_tlasOverlap.mu);
              g_tlasOverlap.mins.push_back(wMin);
              g_tlasOverlap.maxs.push_back(wMax);
              g_tlasOverlap.prims.push_back(blasPrimsForCensus(blasEntry));
              g_tlasOverlap.diags.push_back(wDiag);
              g_tlasOverlap.vsHashes.push_back(static_cast<uint64_t>(
                blasEntry->input.getTransformData().vertexShaderHash));
              g_tlasOverlap.matHashes.push_back(static_cast<uint64_t>(
                blasEntry->input.getMaterialData().getHash()));

              // Opacity as the traversal unit sees it: the instance's FORCE bits
              // override the geometry OPAQUE bit. Counted over every instance
              // reaching the TLAS, which is the sample [Perf.Tlas] was missing.
              const uint32_t iPrims = blasPrimsForCensus(blasEntry);
              const VkGeometryFlagsKHR gFlags = instance->getGeometryFlags();
              const VkGeometryInstanceFlagsKHR iFlags = instance->getVkInstance().flags;

              bool effOpaque;
              if (iFlags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
                effOpaque = true;
              else if (iFlags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR)
                effOpaque = false;
              else
                effOpaque = (gFlags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0;

              if (iFlags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR)
                ++g_tlasOverlap.allForceNoOpaque;

              ++g_tlasOverlap.allGeoms;
              g_tlasOverlap.allPrims += iPrims;
              if (effOpaque) {
                ++g_tlasOverlap.allOpaqueGeoms;
                g_tlasOverlap.allOpaquePrims += iPrims;
              } else {
                ++g_tlasOverlap.allAnyHitGeoms;
                g_tlasOverlap.allAnyHitPrims += iPrims;
              }
            }

            uint32_t bucket = 0;
            for (float t = 10.0f; bucket < 7u && wDiag >= t; t *= 10.0f)
              ++bucket;
            g_worldExtents.hist[bucket].fetch_add(1, std::memory_order_relaxed);

            // The ratio is the real tell: world extent far exceeding object
            // extent means the transform inflated it, not the geometry.
            const float inflate = (oDiag > 1e-6f) ? (wDiag / oDiag) : 0.0f;
            if (inflate > 100.0f)
              g_worldExtents.inflated.fetch_add(1, std::memory_order_relaxed);

            std::lock_guard<std::mutex> lk(g_worldExtents.topMu);
            for (int i = 0; i < 3; ++i) {
              if (wDiag > g_worldExtents.top[i].diag) {
                for (int j = 2; j > i; --j)
                  g_worldExtents.top[j] = g_worldExtents.top[j - 1];
                g_worldExtents.top[i] = { wDiag, oDiag, blasPrimsForCensus(blasEntry) };
                break;
              }
            }
          } else {
            g_worldExtents.nonFinite.fetch_add(1, std::memory_order_relaxed);
          }
        }
      }

      const uint32_t blasPrims = blasEntry->modifiedGeometryData.calculatePrimitiveCount();

      // NV-DXVK [Perf.MergeP]: the geometry count fillGeometryInfoFromBlasEntry
      // WOULD produce, derived from its own branch condition -- billboard-split
      // OMM instances get one geometry per billboard, everything else one.
      // Part of the persistent buckets' fingerprint below. (Routing reads the
      // same fact as BlasEntry::splitLayoutPass, decided per geometry above.)
      const bool mrgWillSplitBb = usesSplitBillboardGeometry(*blasEntry, *instance, opacityMicromapManager);
      const uint32_t mrgGeomCount = mrgWillSplitBb ? instance->getBillboardCount() : 1u;

      // A mesh that does not change gets a static BLAS, a single-geometry BLAS of its own.
      // decideStaticBlasRouting decides this per geometry, so that all its instances take the same route.
      // Everything else that gives a mesh a BLAS of its own is in requestsOwnBlas.
      const bool staticBlas = isStaticBlas(*blasEntry);
      if (staticBlas || requestsOwnBlas(*instance, *blasEntry)) {
        ++s.routedDynamic;
        if (staticBlas) ++s.routedStaticBlas;
        else if (persistsStaticBlas(*instance, *blasEntry)) ++s.routedStaticPersist;  // NV-DXVK: how many static meshes the persistStaticBlas gate kept out of the merged BLAS
        // NV-DXVK [Perf.MergeP]: dynamic instances fill here (moved from the
        // unconditional pre-routing site) -- the dynBlas loop below consumes
        // buildGeometries/buildRanges this frame. Same per-instance call the
        // old site made, so shared-BlasEntry linked instances refill exactly
        // as before.
        //
        // NV-DXVK [Perf.Merge] I4: ONLY THE PER-INSTANCE HALF HERE. The shared
        // BlasEntry half runs once per unique BLAS right after this loop, with
        // the instance that would have written it last -- see the split at
        // fillGeometryInfoFromBlasEntry.
        fillInstanceGeometryIndices(*instance, mrgWillSplitBb);
        // Since this loop is iterating over instances, and instances can share BLAS, we will build these later after identifying unique ones.
        const UniqueBlasKey uniqueBlasKey = { blasEntry, instance->getGeometryFlags() };
        auto uniqueBlasIter = m_uniqueDynamicBlasIndex.find(uniqueBlasKey);
        if (uniqueBlasIter == m_uniqueDynamicBlasIndex.end()) {
          const uint32_t uniqueBlasIdx = m_uniqueDynamicBlasCount++;
          uniqueBlasIter = m_uniqueDynamicBlasIndex.emplace(uniqueBlasKey, uniqueBlasIdx).first;

          if (uniqueBlasIdx == m_uniqueDynamicBlas.size()) {
            m_uniqueDynamicBlas.push_back({});
          }

          m_uniqueDynamicBlas[uniqueBlasIdx].blasEntry = blasEntry;
          m_uniqueDynamicBlas[uniqueBlasIdx].geometryFlags = uniqueBlasKey.geometryFlags;
          // ~29 instances a BLAS on average; size once rather than regrow.
          m_uniqueDynamicBlas[uniqueBlasIdx].instances.reserve(blasEntry->getLinkedInstances().size());
        }

        m_uniqueDynamicBlas[uniqueBlasIter->second].instances.push_back(instance);
      } else {
        ++s.routedMerged;

        // [SpawnGeomDiag.DrawOut] kind=merged — the merged-bucket
        // BLAS path doesn't call addBlas per-instance (multiple
        // RtInstances merge into one bucket → one TLAS entry), so
        // the addBlas-side DrawOut probe never fires for these
        // draws. Log here instead, once per (vsHash, matHash), so
        // every BSP-merged draw shows up in the DrawIn↔DrawOut
        // diff. Without this, ~half of draws appear "dropped" in
        // the diff when in reality they reached the merged path.
        //
        // NV-DXVK [perf] slice 0 (2026-09-12): gated on rtx.logGeomDiag with the
        // rest of the [SpawnGeomDiag] family. Ungated it took a process-global
        // mutex and an unordered_set insert for EVERY merged instance EVERY frame
        // on dxvk-cs to decide whether to print a one-shot line -- the same
        // defect class the 2026-08-08 pass fixed in logDrop one screen up.
        if (geomDiagOn) {
          BlasEntry* be = instance->getBlas();
          if (be != nullptr) {
            const uint64_t vsHash = static_cast<uint64_t>(
              be->input.getTransformData().vertexShaderHash);
            const uint64_t matHash = static_cast<uint64_t>(
              be->input.getMaterialData().getHash());
            const uint64_t key = vsHash ^ ((matHash << 1) | (matHash >> 63));
            static std::mutex sMergedOutMu;
            static std::unordered_set<uint64_t> sMergedOutSeen;
            bool first = false;
            {
              std::lock_guard<std::mutex> lk(sMergedOutMu);
              first = sMergedOutSeen.insert(key).second;
            }
            if (first) {
              const uint32_t primCount = be->buildRanges.empty() ? 0u
                : be->buildRanges[0].primitiveCount;
              const Matrix4& o2w = instance->surface.objectToWorld;
              Logger::info(str::format(
                "[SpawnGeomDiag.DrawOut] kind=merged"
                " vsHash=0x", std::hex, vsHash, std::dec,
                " matHash=0x", std::hex, matHash, std::dec,
                " primCnt=", primCount,
                " vCnt=", be->modifiedGeometryData.vertexCount,
                " linkedInstances=", be->getLinkedInstances().size(),
                " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")"));
            }
          }
        }

        // Make sure we don't double up on blas entries, this should only happen if theres a bug
        // TODO (REMIX-3996) will break the assumptions we make here about all instances in a BlasEntry having the same instancesToObject array
        assert(m_uniqueDynamicBlasIndex.find({ blasEntry, instance->getGeometryFlags() }) == m_uniqueDynamicBlasIndex.end());

        // Move the BLASes used by this geometry to the common pool.
        // This also ensures the dynamic blas resource that's still being used by previous TLAS is properly tracked for the next frame
        retireDynamicBlas(ctx, *blasEntry);

        // NV-DXVK [Perf.MergeP]: the per-frame merged work (geometry fill,
        // transform-slot address write, bucket append, resource tracking)
        // moved to the deferred pass right after this loop, where it is
        // SKIPPED wholesale when the sequence captured here matches the one
        // the persistent buckets were built from. The fingerprint hashes
        // every input that shapes this instance's bucket entry; any change
        // forces the full legacy re-derivation.
        {
          auto fpMix = [](uint64_t h, uint64_t v) -> uint64_t {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            return h;
          };
          const auto& mpVk = instance->getVkInstance();
          const auto& mpMg = blasEntry->modifiedGeometryData;
          uint64_t mpFp = 0x243f6a8885a308d3ull;
          // Bucket-compat fields (tryAddInstance's accept criteria).
          mpFp = fpMix(mpFp, mpVk.mask);
          mpFp = fpMix(mpFp, mpVk.flags);
          mpFp = fpMix(mpFp, mpVk.instanceShaderBindingTableRecordOffset);
          mpFp = fpMix(mpFp, mpVk.instanceCustomIndex & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK));
          mpFp = fpMix(mpFp, instance->usesUnorderedApproximations() ? 1u : 0u);
          mpFp = fpMix(mpFp, instance->isSubsurface() ? 1u : 0u);
          // fillGeometryInfoFromBlasEntry's inputs (geometry shape + addresses).
          mpFp = fpMix(mpFp, (uint64_t) instance->getGeometryFlags());
          mpFp = fpMix(mpFp, mrgWillSplitBb ? 1u : 0u);
          mpFp = fpMix(mpFp, mrgGeomCount);
          mpFp = fpMix(mpFp, instance->getBillboardCount());
          const bool mpUsesIdx = mpMg.usesIndices();
          mpFp = fpMix(mpFp, mpUsesIdx ? 1u : 0u);
          if (mpUsesIdx) {
            mpFp = fpMix(mpFp, (uint64_t) mpMg.indexBuffer.getDeviceAddress());
            mpFp = fpMix(mpFp, (uint64_t) mpMg.indexBuffer.indexType());
            mpFp = fpMix(mpFp, (uint64_t) mpMg.indexBuffer.stride());
          }
          mpFp = fpMix(mpFp, mpMg.indexCount);
          mpFp = fpMix(mpFp, (uint64_t) mpMg.positionBuffer.getDeviceAddress()
                             + mpMg.positionBuffer.offsetFromSlice());
          mpFp = fpMix(mpFp, (uint64_t) mpMg.positionBuffer.stride());
          mpFp = fpMix(mpFp, (uint64_t) mpMg.positionBuffer.vertexFormat());
          mpFp = fpMix(mpFp, mpMg.vertexCount);
          mpFp = fpMix(mpFp, blasPrims);
          const bool mpChanging = isMergedGeometryChanging(*instance, *blasEntry);
          mpFp = fpMix(mpFp, mpChanging ? 1u : 0u);
          m_persistScratch.push_back(MergePersistMember { instance, blasEntry, mpFp, mpChanging });
        }
      }
    }

    // NV-DXVK [Perf.Merge] I4: THE SHARED HALF, ONCE PER UNIQUE BLAS. The loop
    // above used to run the whole fill for every dynamic instance, rewriting
    // the same BlasEntry once per instance (->dyn=1425 over uniqueBlas=49), and
    // only the last write reached the dynBlas loop. Run it once, with that same
    // last instance -- the vector is still in push order here; the
    // cacheIdentity sort comes later -- and before the persistent-bucket pass,
    // so any merged fill of a shared entry still lands after this one, as it
    // did. (A geometry whose instances use several sets of geometry flags has a
    // group for each and is filled by each; the dynBlas loop sets the flags of
    // the group it builds.)
    for (uint32_t fillIdx = 0; fillIdx < m_uniqueDynamicBlasCount; ++fillIdx) {
      const UniqueBlasInstances& fillGroup = m_uniqueDynamicBlas[fillIdx];
      if (!fillGroup.instances.empty()) {
        fillGeometryInfoFromBlasEntry(*fillGroup.blasEntry, *fillGroup.instances.back(), opacityMicromapManager);
      }
    }
    markMrg(mrg_loopInst);

    // NV-DXVK [GpuScene] slice 8: the merged sequence in a table-order-free
    // order. See the note where the stable partition used to be. cacheIdentity
    // is unique per allocation, so the order is total and the sort need not be
    // stable.
    std::sort(m_persistScratch.begin(), m_persistScratch.end(),
      [](const MergePersistMember& a, const MergePersistMember& b) {
        return a.inst->getCacheIdentity() < b.inst->getCacheIdentity();
      });

    // ================================================================
    // NV-DXVK [Perf.MergeP] 2026-08-08f: PERSISTENT-BUCKET MERGE.
    // The merged population's bucket entries are a pure function of frozen
    // per-instance state: the BLAS-input caches are written once and then
    // held by kUpdateInstance, the vk-instance compat fields are stable,
    // and the transform-slot device address depends only on the member's
    // ordinal and the transform buffer -- both invariant while the sequence
    // is invariant. Legacy behavior re-derived and re-appended all of it
    // (~14k geometry structs into fresh buckets) every frame. Now:
    //   REUSE  -- this frame's merged sequence (inst ptr, blas ptr, fp) is
    //             identical to the captured one AND the epoch (routing
    //             options, OMM active, transform-buffer address) matches:
    //             keep the buckets; per-frame work = push fresh transform
    //             CONTENTS (the addresses baked into the persistent
    //             geometry copies still point at the same slots) + resource
    //             lifetime tracking + resetting the per-frame OMM binding
    //             state (buildBlases re-binds pNext every frame and does
    //             NOT clear a stale one -- a dangling pNext after OMM LRU
    //             eviction is the crash this reset prevents).
    //   REBUILD -- anything differs: clear and repopulate exactly like the
    //             legacy path, then capture the new sequence.
    // [SurfaceIndexStability]: on reuse frames the bucket-concat below
    // appends the SAME originalInstances arrays in the same order --
    // byte-identical surface order by construction. Sampled verify
    // (rtx.mergePersistentBucketsVerify) re-derives fresh buckets on every
    // 64th reuse frame and bit-compares; a mismatch adopts the fresh
    // result, disables persistence for the session, and logs VERIFY-FAIL.
    // Kill switch: rtx.mergePersistentBuckets=False.
    // ================================================================
    {
      auto epMix = [](uint64_t h, uint64_t v) -> uint64_t {
        h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        return h;
      };
      uint64_t mpEpoch = 0x452821e638d01377ull;
      mpEpoch = epMix(mpEpoch, m_blasRouting.minPrimsInDynamicBlas);
      mpEpoch = epMix(mpEpoch, m_blasRouting.maxPrimsInMergedBlas);
      mpEpoch = epMix(mpEpoch, m_blasRouting.persistStaticBlas ? 1u : 0u);
      mpEpoch = epMix(mpEpoch, m_blasRouting.minimizeBlasMerging ? 1u : 0u);
      mpEpoch = epMix(mpEpoch, m_blasRouting.forceMergeAllMeshes ? 1u : 0u);
      mpEpoch = epMix(mpEpoch, (opacityMicromapManager && opacityMicromapManager->isActive()) ? 1u : 0u);
      mpEpoch = epMix(mpEpoch, (uint64_t) m_transformBuffer->getDeviceAddress());

      const bool mpOn = RtxOptions::mergePersistentBuckets() && !m_persistQuarantined;
      bool mpReuse = mpOn && m_persistValid;
      if (mpReuse && mpEpoch != m_persistEpoch) {
        mpReuse = false;
        ++m_persistWhyEpoch;
      }
      if (mpReuse && m_persistScratch.size() != m_persistMembers.size()) {
        mpReuse = false;
        ++m_persistWhyCount;
      }
      if (mpReuse) {
        for (size_t i = 0; i < m_persistScratch.size(); ++i) {
          const MergePersistMember& a = m_persistScratch[i];
          const MergePersistMember& b = m_persistMembers[i];
          if (a.inst != b.inst || a.blas != b.blas || a.fp != b.fp) {
            mpReuse = false;
            ++m_persistWhySeq;
            break;
          }
        }
      }

      if (mpReuse) {
        ++m_persistReuseN;
        for (const MergePersistMember& m : m_persistScratch) {
          instanceTransforms.push_back(m.inst->getVkInstance().transform);
          trackBlasBuildResources(ctx, execBarriers, m.blas);
        }
        // Per-frame OMM binding state back to fresh-built shape (see header
        // comment: buildBlases writes pNext but never clears it).
        for (auto& mpB : blasBuckets) {
          mpB->hasOmmInstances = false;
          mpB->boundOmmBuffers.clear();
          for (auto& mpG : mpB->geometries) {
            mpG.geometry.triangles.pNext = nullptr;
          }
        }

        // Sampled verify: every 64th reuse frame, derive fresh buckets the
        // legacy way and bit-compare against the persistent state.
        if (RtxOptions::mergePersistentBucketsVerify() && (m_persistReuseN & 63u) == 0u) {
          ++m_persistVerifyN;
          std::vector<std::unique_ptr<BlasBucket>> vBuckets;
          vBuckets.reserve(blasBuckets.size());
          const VkDeviceAddress vBase = m_transformBuffer->getDeviceAddress();
          size_t vOrd = 0;
          for (const MergePersistMember& m : m_persistScratch) {
            fillGeometryInfoFromBlasEntry(*m.blas, *m.inst, opacityMicromapManager);
            const VkDeviceAddress vAddr = vBase + (vOrd++) * sizeof(VkTransformMatrixKHR);
            bool vMerged = false;
            for (auto& vB : vBuckets) {
              if (vB->isChanging == m.changing && vB->tryAddInstance(m.inst, vAddr)) { vMerged = true; break; }
            }
            if (!vMerged) {
              auto vNew = std::make_unique<BlasBucket>();
              vNew->isChanging = m.changing;
              vNew->tryAddInstance(m.inst, vAddr);
              vBuckets.push_back(std::move(vNew));
            }
          }
          auto vEq = [](const BlasBucket& a, const BlasBucket& b) -> bool {
            return a.geometries.size() == b.geometries.size()
                && (a.geometries.empty()
                    || std::memcmp(a.geometries.data(), b.geometries.data(),
                                   a.geometries.size() * sizeof(VkAccelerationStructureGeometryKHR)) == 0)
                && a.ranges.size() == b.ranges.size()
                && (a.ranges.empty()
                    || std::memcmp(a.ranges.data(), b.ranges.data(),
                                   a.ranges.size() * sizeof(VkAccelerationStructureBuildRangeInfoKHR)) == 0)
                && a.originalInstances == b.originalInstances
                && a.primitiveCounts == b.primitiveCounts
                && a.instanceBillboardIndices == b.instanceBillboardIndices
                && a.indexOffsets == b.indexOffsets
                && a.instanceMask == b.instanceMask
                && a.instanceShaderBindingTableRecordOffset == b.instanceShaderBindingTableRecordOffset
                && a.customIndexFlags == b.customIndexFlags
                && a.instanceFlags == b.instanceFlags
                && a.usesUnorderedApproximations == b.usesUnorderedApproximations
                && a.hasSssInstances == b.hasSssInstances
                && a.isChanging == b.isChanging;
          };
          bool vFail = (vBuckets.size() != blasBuckets.size());
          if (!vFail) {
            for (size_t i = 0; i < vBuckets.size(); ++i) {
              if (!vEq(*vBuckets[i], *blasBuckets[i])) { vFail = true; break; }
            }
          }
          if (vFail) {
            ++m_persistVerifyFailN;
            m_persistQuarantined = true;
            m_persistValid = false;
            Logger::warn(str::format(
              "[Perf.MergeP] VERIFY-FAIL f=", currentFrame,
              " buckets=", (uint32_t) blasBuckets.size(), "/", (uint32_t) vBuckets.size(),
              " members=", (uint32_t) m_persistScratch.size(),
              " -- persistent buckets disabled this session; fresh derivation adopted"));
            // The fresh derivation is authoritative for this frame.
            blasBuckets = std::move(vBuckets);
          }
        }
      } else {
        ++m_persistRebuildN;
        blasBuckets.clear();
        blasBuckets.reserve(m_persistScratch.size());
        const VkDeviceAddress mpBase = m_transformBuffer->getDeviceAddress();
        for (const MergePersistMember& m : m_persistScratch) {
          fillGeometryInfoFromBlasEntry(*m.blas, *m.inst, opacityMicromapManager);

          // Calculate the device address for the current instance's transform and write the transform data
          // TODO: only do this for non-identity transforms
          const VkDeviceAddress transformDeviceAddress =
            mpBase + instanceTransforms.size() * sizeof(VkTransformMatrixKHR);
          instanceTransforms.push_back(m.inst->getVkInstance().transform);

          // Try to merge the instance into one of the blasBuckets
          bool merged = false;
          for (auto& bucket : blasBuckets) {
            if (bucket->isChanging == m.changing && bucket->tryAddInstance(m.inst, transformDeviceAddress)) {
              merged = true;
              break;
            }
          }
          // The instance couldn't be merged into any bucket - make a new one
          if (!merged) {
            auto newBucket = std::make_unique<BlasBucket>();
            newBucket->isChanging = m.changing;
            merged = newBucket->tryAddInstance(m.inst, transformDeviceAddress);
            assert(merged);
            blasBuckets.push_back(std::move(newBucket));
          }

          // Track the lifetime and states of the source geometry buffers
          trackBlasBuildResources(ctx, execBarriers, m.blas);
        }
        // Capture the sequence the buckets were just built from.
        m_persistMembers.swap(m_persistScratch);
        m_persistEpoch = mpEpoch;
        m_persistValid = true;
      }
    }
    markMrg(mrg_loop);

    // NV-DXVK [SceneCull] slice 9: the [SceneCull] line is SceneCullPass::logStats,
    // read from the GPU's own verdict counters.

    // [TlasCensus] flush — one line per VS bucket for this frame's TLAS build.
    // Only real scene frames (>=100 built instances) to skip menu/load; cap 60
    // lines. builtN is the ray-traced count; dropH/dropM explain any vanished
    // geometry (hidden vs mask-zeroed). vs with builtN>0 in view1 / 0 in view2
    // (or vice versa) = the swapped sets the user sees.
    if (geomDiagOn && tcTotalBuilt >= 100u) {
      const uint32_t tcFrame = m_device->getCurrentFrameId();
      uint32_t tcPrinted = 0;
      for (const auto& kv : tcMap) {
        if (tcPrinted >= 60u) break;
        const TcEntry& te = kv.second;
        if (te.total < 2u) continue;  // skip singleton noise
        ++tcPrinted;
        Logger::info(str::format(
          "[TlasCensus] f=", tcFrame,
          " builtTotal=", tcTotalBuilt,
          " vs=0x", std::hex, kv.first, std::dec,
          " total=", te.total, " pi=", te.pi,
          " built=", te.built,
          " dropH=", te.droppedHidden, " dropM=", te.droppedMask0,
          " prims=", te.prims,
          " maskOr=0x", std::hex, te.maskOr, std::dec,
          " maskAnd=0x", std::hex, te.maskAnd, std::dec,
          " vkFlagsOr=0x", std::hex, te.vkFlagsOr, std::dec,
          " vkFlagsAnd=0x", std::hex, te.vkFlagsAnd, std::dec,
          " flip=", te.flip,
          " negDet=", te.negDet,
          " cat=0x", std::hex, te.catOr, std::dec,
          " wMin=(", te.mn[0], ",", te.mn[1], ",", te.mn[2], ")",
          " wMax=(", te.mx[0], ",", te.mx[1], ",", te.mx[2], ")",
          " vkXlateMin=(", te.vtMn[0], ",", te.vtMn[1], ",", te.vtMn[2], ")",
          " vkXlateMax=(", te.vtMx[0], ",", te.vtMx[1], ",", te.vtMx[2], ")",
          " vkScaleSq=[", te.scMn, ",", te.scMx, "]",
          " geomMin=(", te.geomMn[0], ",", te.geomMn[1], ",", te.geomMn[2], ")",
          " geomMax=(", te.geomMx[0], ",", te.geomMx[1], ",", te.geomMx[2], ")",
          " flu=[", te.fluMn, ",", te.fluMx, "] fc=", te.fcMn, " dyn=", te.dynNonNull));
      }
    }
    // NV-DXVK [Perf.Merge]: the [TlasCensus] flush above gets its own bucket
    // because it is a pure diagnostic that emits up to 60 str::format calls of
    // ~30 fields each, per frame. "[TlasCensus]" is in the log.cpp filtered-tag
    // list, so those strings were built at full cost and then dropped at emit —
    // the filter saves file I/O, not the formatting CPU. It used to land inside
    // mrg_dynBlas, indistinguishable from real BLAS work; measured at ~385 us
    // once separated. Now gated (with its per-instance accumulation) on
    // rtx.logGeomDiag, so tcFlush reads ~0 unless that option is on.
    markMrg(mrg_tcFlush);

    // NV-DXVK [GpuScene] G5 prerequisite: a STABLE m_mergedInstances order.
    // m_uniqueDynamicBlas is in first-seen order over the instance walk, and the walk
    // order changes whenever GC swap-pops m_instances -- so TLAS entry i named a
    // different object from frame to frame. A refit needs entry i to be the
    // same object, and the instance-buffer delta needs it for "unchanged" to
    // mean anything. Order instances by cacheIdentity (unique per allocation,
    // monotonic) and groups by their oldest instance: a settled scene keeps its
    // order, and new geometry lands at the end instead of shifting everything.
    // Sorting moves the groups, so m_uniqueDynamicBlasIndex is not read past here.
    const auto uniqueBlasBegin = m_uniqueDynamicBlas.begin();
    const auto uniqueBlasEnd = uniqueBlasBegin + m_uniqueDynamicBlasCount;
    for (auto groupIt = uniqueBlasBegin; groupIt != uniqueBlasEnd; ++groupIt) {
      std::sort(groupIt->instances.begin(), groupIt->instances.end(), [](const RtInstance* a, const RtInstance* b) {
        return a->getCacheIdentity() < b->getCacheIdentity();
      });
    }
    std::sort(uniqueBlasBegin, uniqueBlasEnd, [](const UniqueBlasInstances& a, const UniqueBlasInstances& b) {
      const uint64_t ka = a.instances.empty() ? UINT64_MAX : a.instances.front()->getCacheIdentity();
      const uint64_t kb = b.instances.empty() ? UINT64_MAX : b.instances.front()->getCacheIdentity();
      return ka < kb;
    });

    // The total size of the BLASes this frame compacted, checked against rtx.staticBlas.compactionBudgetMB.
    size_t compactedBytes = 0;
    // The size of the BLASes of this scene that wait for compaction, which the BLAS build budget limits.
    size_t uncompactedBytes = 0;

    // [OmmSwap]: how often a mesh in the scene loses, gains or changes its micromap. Each is a rebuild, and may show.
    static uint32_t ommLost = 0u, ommGained = 0u, ommChanged = 0u, ommNewCopies = 0u;
    static std::string ommWho;
    if ((currentFrame & 0xFFu) == 0u) {
      Logger::warn(str::format("[OmmSwap] per 256 frames: lost=", ommLost, " gained=", ommGained, " changed=", ommChanged,
        " new copies of a mesh with one=", ommNewCopies, ommWho));
      ommLost = ommGained = ommChanged = ommNewCopies = 0u;
      ommWho.clear();
    }

    // Build/Update the dynamic BLAS
    for (uint32_t uniqueBlasIdx = 0; uniqueBlasIdx < m_uniqueDynamicBlasCount; ++uniqueBlasIdx) {
      const UniqueBlasInstances& uniqueBlasEntry = m_uniqueDynamicBlas[uniqueBlasIdx];
      BlasEntry* blasEntry = uniqueBlasEntry.blasEntry;
      const std::vector<RtInstance*>& blasInstances = uniqueBlasEntry.instances;
      if (blasInstances.empty()) {
        continue;
      }
      assert(blasEntry->buildGeometries.size() == 1); // dynamic BLAS should always have this
      assert(blasEntry->buildRanges.size() == 1); // dynamic BLAS should always have this

      // The cached geometry info holds the flags of the instance that filled it last.
      // These instances share the BLAS of their geometry flags.
      blasEntry->buildGeometries[0].flags = uniqueBlasEntry.geometryFlags;
      BlasEntry::DynamicBlas& dynamicBlas = blasEntry->getDynamicBlas(uniqueBlasEntry.geometryFlags);

      bool forceRebuild = false;
      XXH64_hash_t boundOpacityMicromapHash = kEmptyHash;
      Rc<DxvkOpacityMicromap> boundOmmBuffer;
      if (opacityMicromapManager) {
        // A BLAS bakes in one opacity micromap, so all instances that share the BLAS must bind the same one.
        // Binding checks each instance's eligibility, so instances with the same micromap hash can still differ.
        // Note: since opacity micromaps for this frame are scheduled later
        //       this will only pickup Opacity Micromaps built in previous frames
        // Each new copy here is one that took the micromap off its mesh for a frame, before tryBindOpacityMicromap decided it.
        if (dynamicBlas.blas.ptr() && dynamicBlas.blas->hasOmmAttachments) {
          for (const RtInstance* instance : uniqueBlasEntry.instances) ommNewCopies += instance->isCreatedThisFrame(currentFrame) ? 1u : 0u;
        }
        boundOpacityMicromapHash = opacityMicromapManager->tryBindOpacityMicromap(ctx, *uniqueBlasEntry.instances[0], 0, blasEntry->buildGeometries[0], instanceManager, &boundOmmBuffer);
        for (uint32_t i = 1; i < uniqueBlasEntry.instances.size() && boundOmmBuffer.ptr(); i++) {
          VkAccelerationStructureGeometryKHR instanceGeometry = blasEntry->buildGeometries[0];
          Rc<DxvkOpacityMicromap> instanceOmmBuffer;
          opacityMicromapManager->tryBindOpacityMicromap(ctx, *uniqueBlasEntry.instances[i], 0, instanceGeometry, instanceManager, &instanceOmmBuffer);
          if (instanceOmmBuffer.ptr() != boundOmmBuffer.ptr()) {
            boundOpacityMicromapHash = kEmptyHash;
            boundOmmBuffer = nullptr;
            blasEntry->buildGeometries[0].geometry.triangles.pNext = nullptr;
          }
        }

        if (dynamicBlas.blas.ptr()) {
          // A previously built BLAS needs to be rebuild if a corresponding Opacity Micromap availability has changed
          forceRebuild = boundOpacityMicromapHash != dynamicBlas.blas->opacityMicromapSourceHash;
          if (forceRebuild) {
            const bool had = dynamicBlas.blas->opacityMicromapSourceHash != kEmptyHash;
            const bool has = boundOpacityMicromapHash != kEmptyHash;
            ++(had ? has ? ommChanged : ommLost : ommGained);
            if (had && ommWho.size() < 700u) {
              const RtInstance& first = *uniqueBlasEntry.instances[0];
              ommWho += str::format("\n  ", has ? "changed" : "lost", " f=", currentFrame, " mat=0x", std::hex, first.getMaterialHash(), std::dec,
                " copies=", uniqueBlasEntry.instances.size(), " uses=", OpacityMicromapManager::usesOpacityMicromap(first),
                " dissolve=", uint32_t(first.surface.alphaBlendDissolve), " listed=", first.surface.fadeDistance > 0.0f, " at ", first.surface.objectToWorld[3].xyz());
            }
          }
        }
      } else {
        // No OMM manager — clear any stale OMM binding from cached geometry data
        blasEntry->buildGeometries[0].geometry.triangles.pNext = nullptr;
      }

      // Rebuild when the bound micromap object is not the one pinned on the BLAS.
      // A cache item can be recreated with the same source hash.
      if (dynamicBlas.blas.ptr()) {
        const std::vector<Rc<DxvkOpacityMicromap>>& pinnedOmms = dynamicBlas.blas->getBoundOmms();
        const DxvkOpacityMicromap* pPinnedOmm = pinnedOmms.empty() ? nullptr : pinnedOmms.front().ptr();
        if (boundOmmBuffer.ptr() != pPinnedOmm) {
          forceRebuild = true;
        }
      }

      VkAccelerationStructureBuildGeometryInfoKHR buildInfo {};
      buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      // A static BLAS is built for trace speed and compaction, instead of fast builds and refits.
      const bool compact = isStaticBlas(*blasEntry) && blasEntry->input.getSkinningState().numBones == 0;
      buildInfo.flags = ownBlasBuildFlags(compact);
      buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      buildInfo.geometryCount = 1;
      buildInfo.pGeometries = blasEntry->buildGeometries.data();

      // Calculate the build sizes for this bucket
      // NV-DXVK [BlasSizeCache]: vkGetAccelerationStructureBuildSizesKHR is a
      // driver call that ran here for every unique dynamic BLAS every frame —
      // ~137 calls/frame, the bulk of [Perf.Merge] dynBlas (~38 ms/frame in
      // heavy scenes) — even though most entries are geometrically unchanged
      // (bReuse ~115/frame). The spec guarantees the result depends only on
      // counts/formats/flags (address members are ignored), so key a per-entry
      // cache on exactly those inputs and skip the driver call on match.
      VkAccelerationStructureBuildSizesInfoKHR sizeInfo {};
      sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      {
        const auto& tri = blasEntry->buildGeometries[0].geometry.triangles;
        uint64_t sizeKey = 0xcbf29ce484222325ull;  // FNV-1a over the size-relevant fields
        auto mix = [&sizeKey](uint64_t v) {
          sizeKey ^= v;
          sizeKey *= 1099511628211ull;
        };
        mix(blasEntry->buildRanges[0].primitiveCount);
        mix(uint64_t(tri.vertexFormat));
        mix(uint64_t(tri.vertexStride));
        mix(tri.maxVertex);
        mix(uint64_t(tri.indexType));
        // Spec exception: the NULL-ness of transformData (not its value) IS
        // examined by the size query — include it.
        mix(tri.transformData.deviceAddress != 0 ? 1u : 0u);
        mix(uint64_t(blasEntry->buildGeometries[0].flags));
        mix(uint64_t(blasEntry->buildGeometries[0].geometryType));
        mix(uint64_t(buildInfo.flags));
        // OMM binding changes the size requirements — fold the bound OMM
        // identity in so an OMM (re)bind forces a fresh query.
        mix(uint64_t(boundOpacityMicromapHash));
        if (sizeKey == 0) {
          sizeKey = 1;  // reserve 0 as "not cached"
        }

        if (blasEntry->blasSizeCacheKey == sizeKey) {
          sizeInfo = blasEntry->blasSizeCacheInfo;
        } else {
          m_device->vkd()->vkGetAccelerationStructureBuildSizesKHR(m_device->handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                                   &buildInfo, &blasEntry->buildRanges[0].primitiveCount, &sizeInfo);
          blasEntry->blasSizeCacheKey = sizeKey;
          blasEntry->blasSizeCacheInfo = sizeInfo;
        }
      }

      // Try to reuse our dynamic BLAS if it exists
      Rc<PooledBlas>& selectedBlas = dynamicBlas.blas;

      // Rebuild a BLAS whose flags changed, or whose size matches neither a fresh build nor its compacted copy.
      bool build = forceRebuild || !selectedBlas.ptr() || selectedBlas->buildInfo.flags != buildInfo.flags ||
                   (selectedBlas->accelStructure->info().size != sizeInfo.accelerationStructureSize &&
                    selectedBlas->accelStructure->info().size != selectedBlas->compactedSize);
      // NV-DXVK debug: force rebuild every frame (destructive, off by default).
      if constexpr (kEnableRtxDebugDestructiveProbes) {
        build = true;
      }

      // Validate that the selected blas is compatible with the current build info for update purposes
      bool update = blasEntry->frameLastUpdated == currentFrame;
      if (update && !build && !validateUpdateMode(selectedBlas->buildInfo, buildInfo)) {
        // If an update is requested but the BLAS is not compatible with the current build info then force a rebuild
        update = false;
        build = true;
      }

      // A geometry can change while all its instances are hidden, which leaves its BLAS without that change.
      if (!update && selectedBlas.ptr() && dynamicBlas.geometryFrame != blasEntry->frameLastUpdated) {
        build = true;
      }

      // [Perf.Merge] mechanism tally — build/update are final here.
      if (build)       ++mrgN_build;
      else if (update) ++mrgN_update;
      else             ++mrgN_reuse;

      // There is no such BLAS - create one
      if (build) {
        if (selectedBlas.ptr()) {
          // Move the BLAS used by this geometry to the common pool.
          // This also ensures the dynamic blas resource that's still being used by previous TLAS is properly tracked for the next frame
          m_blasPool.push_back(std::move(selectedBlas));
        }
        selectedBlas = createPooledBlas(sizeInfo.accelerationStructureSize, "BLAS Dynamic");

        // Pin the bound micromap for as long as this BLAS is alive.
        // Pins change only on a new BLAS, because a changed binding forces a rebuild and UPDATE excludes micromaps.
        selectedBlas->opacityMicromapSourceHash = boundOpacityMicromapHash;
        if (boundOmmBuffer.ptr()) {
          selectedBlas->setBoundOmms({ std::move(boundOmmBuffer) });
        }
      }

      assert(selectedBlas.ptr());
      selectedBlas->frameLastTouched = currentFrame;

      if (update || build) {
        if (update && !build) {
          buildInfo.srcAccelerationStructure = selectedBlas->accelStructure->getAccelStructure();
          buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        }
        // Use the selected BLAS for the build
        buildInfo.dstAccelerationStructure = selectedBlas->accelStructure->getAccelStructure();
        dynamicBlas.geometryFrame = blasEntry->frameLastUpdated;

        // Allocate a scratch buffer slice, sized for the mode of this build
        const VkDeviceSize scratchSize = buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? sizeInfo.updateScratchSize : sizeInfo.buildScratchSize;
        const size_t requiredScratchAllocSize = align(scratchSize + m_scratchAlignment, m_scratchAlignment);
        buildInfo.scratchData.deviceAddress = totalScratchMemory;
        totalScratchMemory += requiredScratchAllocSize;

        assert(buildInfo.scratchData.deviceAddress % m_scratchAlignment == 0); // Note: Required by the Vulkan specification.

        // Track the lifetime of the BLAS buffers
        ctx->getCommandList()->trackResource<DxvkAccess::Write>(selectedBlas->accelStructure);
        trackBoundOmms(ctx, *selectedBlas);

        // Put the BLAS into the build queue.
        // The build reads the BLAS's copy of the geometry, since a BLAS of other geometry flags changes the cached one before the builds run.
        copyAccelerationStructureBuildGeometryInfo(buildInfo, selectedBlas->buildInfo);
        blasToBuild.push_back(selectedBlas->buildInfo);
        blasRangesToBuild.push_back(&blasEntry->buildRanges[0]);
        // NV-DXVK debug: stash blasEntry + selectedBlas so we can read source buffers later.
        m_debugBlasBuildEntries.push_back(blasEntry);
        m_debugBlasBuildDstBlas.push_back(selectedBlas.ptr());

        selectedBlas->hasOmmAttachments = boundOpacityMicromapHash != kEmptyHash;
        onBlasBuild(*selectedBlas, buildInfo.flags);
      }

      // Compacts before adding the instances, so that they reference the compacted copy.
      compactBlas(ctx, *selectedBlas, compactedBytes);
      if (selectedBlas->awaitingCompaction) {
        uncompactedBytes += selectedBlas->accelStructure->info().size;
      }

      for (RtInstance* rtInstance : blasInstances) {
        // Append an instance of this merged BLAS to the merged instance list
        if (rtInstance->surface.instancesToObject == nullptr) {
          addBlas(rtInstance, *selectedBlas, nullptr);
          // NV-DXVK (debug probe B): count routing per frame.
          ++s_probeB_addBlasCount;
        } else {
          // NV-DXVK (debug probe C): bypass the GPU PointInstancer culling path and
          // expand into N CPU-side addBlas entries. Known-good path (bone characters
          // render via this). If BSP becomes visible with this, the bug is in the GPU
          // culling/surface-copy shader. If BSP still invisible, bug is earlier.
          constexpr bool kProbeC_BypassPI = false;
          if (kProbeC_BypassPI) {
            // Expand PI transforms into N CPU-side addBlas entries. We permanently
            // null instancesToObject on this RtInstance so ALL downstream passes
            // (uploadSurfaceData, surface-index mapping) treat each slot as a normal
            // non-PI surface. The local shared_ptr keeps storage alive for the
            // loop; the field is re-set next frame when the draw is resubmitted.
            const auto xformsPtr = rtInstance->surface.instancesToObject;
            rtInstance->surface.instancesToObject = nullptr;
            rtInstance->surface.surfaceIndexOfFirstInstance = SIZE_MAX;
            for (uint32_t i = 0; i < xformsPtr->size(); ++i) {
              addBlas(rtInstance, *selectedBlas, &(*xformsPtr)[i]);
            }
            ++s_probeB_addBlasCount;
            s_probeB_addPIInstances += static_cast<uint32_t>(xformsPtr->size());
          } else {
            addPointInstancerBlas(rtInstance, selectedBlas);
            // NV-DXVK (debug probe B): count routing per frame.
            ++s_probeB_addPICount;
            s_probeB_addPIInstances += static_cast<uint32_t>(rtInstance->surface.instancesToObject->size());
          }
        }
      }

      ctx->getCommandList()->trackResource<DxvkAccess::Read>(selectedBlas->accelStructure);
      trackBoundOmms(ctx, *selectedBlas);

      // Record this dynamic BLAS so the full-skip cache path can touch it to prevent GC
      m_activeDynamicBlases.push_back(selectedBlas);

      // Track the lifetime and states of the source geometry buffers
      trackBlasBuildResources(ctx, execBarriers, blasEntry);
    }
    m_uncompactedBlasBytes = uncompactedBytes;

    // A geometry keeps a BLAS for each set of geometry flags of its instances, so one whose instances stopped using some flags
    // would keep that BLAS, and the micromaps it pins, for as long as the geometry lives. Those go to the pool.
    for (uint32_t uniqueBlasIdx = 0; uniqueBlasIdx < m_uniqueDynamicBlasCount; ++uniqueBlasIdx) {
      const UniqueBlasInstances& uniqueBlasEntry = m_uniqueDynamicBlas[uniqueBlasIdx];
      if (uniqueBlasEntry.instances.size() != 0 && uniqueBlasEntry.blasEntry->dynamicBlases.size() > 1) {
        retireUnusedDynamicBlases(ctx, *uniqueBlasEntry.blasEntry, currentFrame);
      }
    }
    markMrg(mrg_dynBlas);

    // NV-DXVK debug: dump routing stats. Throttled to every ~10 RT-active frames.
    if constexpr (kEnableRtxDebugProbes) {
      static uint32_t s_routingStatsFrame = 0;
      if ((s_routingStatsFrame++ % 10u) == 0) {
        Logger::info(str::format(
          "[PI-routing] frame=", s_routingStatsFrame,
          " PI: total=", piStats.total, " hidden=", piStats.hidden, " mask0=", piStats.mask0,
          " →dynamic=", piStats.routedDynamic, " →merged=", piStats.routedMerged,
          " | NORM: total=", normStats.total, " hidden=", normStats.hidden, " mask0=", normStats.mask0,
          " →dynamic=", normStats.routedDynamic, " →merged=", normStats.routedMerged,
          " uniqueBlasSize=", m_uniqueDynamicBlasCount));
      }
    }

    // Copy the instance transform data to the device (only needed on full rebuild path;
    // dynamics-only path doesn't populate instanceTransforms for merged instances)
    if (instanceTransforms.size() > 0) {
      // NV-DXVK [GpuScene] slice 8: delta, not whole-table. The merged members
      // are in cacheIdentity order (see the m_persistScratch sort), so on a
      // settled scene element i is the same instance every frame and only a
      // moved instance's 48 bytes are sent. This is the transform half of sec
      // 2's "GPU SCENE: surfaces (delta), transforms (delta)".
      m_transformDelta.beginFrame(uint32_t(instanceTransforms.size()), m_transformBufferReplaced);
      m_transformBufferReplaced = false;
      for (uint32_t ti = 0; ti < uint32_t(instanceTransforms.size()); ++ti) {
        std::memcpy(m_transformDelta.scratch(), &instanceTransforms[ti], sizeof(VkTransformMatrixKHR));
        m_transformDelta.commit(ti);
      }
      m_transformDelta.upload(ctx.ptr(), m_transformBuffer);
      if (RtxOptions::GpuScene::verify()) {
        const uint32_t tfFrame = m_device->getCurrentFrameId();
        m_transformDelta.harvestVerify(tfFrame);
        if ((tfFrame % std::max(1u, RtxOptions::GpuScene::verifyInterval())) == 0u) {
          m_transformDelta.scheduleVerify(ctx.ptr(), m_device, m_transformBuffer, tfFrame);
        }
      }

      ctx->getCommandList()->trackResource<DxvkAccess::Write>(m_transformBuffer);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_transformBuffer);

      // Place a barrier on the transform buffer
      DxvkBufferSliceHandle transformBufferSlice;
      transformBufferSlice.handle = m_transformBuffer->getBufferRaw();
      execBarriers.accessBuffer(
        transformBufferSlice,
        m_transformBuffer->info().stages,
        m_transformBuffer->info().access,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        VK_ACCESS_SHADER_READ_BIT);
    }

    // Collect surfaces from this frame's buckets.
    //
    // NV-DXVK [GpuScene] slice 8: each bucket owns ONE contiguous run (the
    // merged BLAS addresses its surfaces as base + GeometryIndex()), keyed by
    // the bucket's compatibility key. tryAddInstance has no size cap, so there
    // is exactly one bucket per compatibility key and the key is a stable
    // identity across both reuse and rebuild frames.
    for (const auto& blasBucket : blasBuckets) {
      const uint32_t memberCount = static_cast<uint32_t>(blasBucket->originalInstances.size());
      if (memberCount == 0u) {
        blasBucket->reorderedSurfacesOffset = 0u;
        continue;
      }
      const uint64_t compat = bucketCompatKey(*blasBucket);

      const bool offsetsAligned = blasBucket->indexOffsets.size() == memberCount;
      const uint32_t base = acquireSurfaceRun(SurfaceSlotTable::bucketRunKey(compat), memberCount,
                                              nullptr, blasBucket->originalInstances.data(),
                                              offsetsAligned ? blasBucket->indexOffsets.data() : nullptr);
      if (base == SurfaceSlotTable::kNoSlot) {
        ONCE(Logger::err("[GpuScene] surface slot table is at SURFACE_INDEX_MAX_VALUE; a merged bucket has no surface range"));
        blasBucket->reorderedSurfacesOffset = 0u;
        continue;
      }
      blasBucket->reorderedSurfacesOffset = base;

      // [BulkPush] Per-instance tally before the bulk insert. The merged-
      // bucket path can dump many instances at once; we attribute each to
      // its vsHash so the top-N dump below can name the bulk source.
      for (RtInstance* inst : blasBucket->originalInstances) {
        tallyReorderedPush(inst, "bucket");
      }
    }

    // NV-DXVK [GpuScene]: every run this walk needs has been acquired. Free the
    // rest (evidence: this walk did not name them) and trim the high-water mark.
    m_surfaceSlots.endFrame();
    m_reorderedSurfaces.resize(m_surfaceSlots.highWater(), nullptr);
    m_reorderedSurfacesFirstIndexOffset.resize(m_surfaceSlots.highWater(), 0u);

    // Build prefix sum array
    // Collect primitive count for each surface object
    // Because we use exclusive prefix sum here, we add one more element to record the scene's total primitive count
    m_reorderedSurfacesPrimitiveIDPrefixSumLastFrame = m_reorderedSurfacesPrimitiveIDPrefixSum;
    m_reorderedSurfacesPrimitiveIDPrefixSum.resize(m_reorderedSurfaces.size() + 1);
    m_reorderedSurfacesPrimitiveIDPrefixSum[0] = 0;
    m_hasDecalSurfaces = false;
    for (uint32_t i = 0; i < m_reorderedSurfaces.size(); i++) {
      auto surface = m_reorderedSurfaces[i];
      int primitiveCount = 0;
      if (surface != nullptr) {  // [GpuScene] a hole contributes no primitives
        m_hasDecalSurfaces |= surface->surface.alphaState.isDecal;
        for (const auto& buildRange: surface->getBlas()->buildRanges) {
          primitiveCount += buildRange.primitiveCount;
        }
      }
      m_reorderedSurfacesPrimitiveIDPrefixSum[i + 1] = primitiveCount;
    }

    // Calculate exclusive prefix sum
    uint totalPrimitiveIDOffset = 0;
    for (uint32_t i = 0; i < m_reorderedSurfacesPrimitiveIDPrefixSum.size(); i++) {
      uint primitiveCount = m_reorderedSurfacesPrimitiveIDPrefixSum[i];
      m_reorderedSurfacesPrimitiveIDPrefixSum[i] += totalPrimitiveIDOffset;
      totalPrimitiveIDOffset += primitiveCount;
    }

    // Validate total primitive count against the engine-wide PRIMITIVE_INDEX_BIT_COUNT limit.
    if (totalPrimitiveIDOffset > PRIMITIVE_INDEX_MAX_VALUE) {
      ONCE(Logger::err(str::format("DxvkRaytrace: total primitive count (", totalPrimitiveIDOffset,
        ") exceeds the maximum primitive index (", PRIMITIVE_INDEX_MAX_VALUE,
        ") representable in ", PRIMITIVE_INDEX_BIT_COUNT, " bits. "
        "Downstream systems (NEE cache, prefix-sum lookups) may produce incorrect results.")));
    }

    // [BulkPush] End-of-merge dump. Fires only when the ordered-surface
    // table exceeds 1000 slots (the spike-frame threshold from
    // HANDOFF_TF2_SUBVIEW_STALE_PARTIAL.md). Lists the top 15 vertex
    // shaders by push count plus per-source-site tags so we can identify
    // which entity is responsible for the ~8500-slot expansions that
    // precede table-collapse stale events. `lastSite` is one of:
    //   mask0bb -> mask=0 + billboard/OMM rescue at line ~758
    //   bucket  -> merged-bucket originalInstances insert at line ~1091
    //   addBlas -> per-instance addBlas push at line ~1242
    {
      const size_t orderedSize = m_reorderedSurfaces.size();
      // NV-DXVK [perf]: gated with its producer. tallyReorderedPush has been
      // behind rtx.logGeomDiag since 2026-08-07, so ungated this dump sorted an
      // EMPTY tally and printed a "totalTallied=0" header every frame the table
      // held >1000 slots -- 946 lines in the 2026-09-12 run, all empty.
      if (geomDiagOn && orderedSize > 1000) {
        std::vector<std::pair<uint64_t, BulkPushStat>> ranked(
          g_bulkPushTally.begin(), g_bulkPushTally.end());
        std::sort(ranked.begin(), ranked.end(),
          [](const std::pair<uint64_t, BulkPushStat>& a,
             const std::pair<uint64_t, BulkPushStat>& b) {
            return a.second.pushes > b.second.pushes;
          });
        uint32_t totalTallied = 0;
        for (const auto& e : ranked) {
          totalTallied += e.second.pushes;
        }
        Logger::info(str::format(
          "[BulkPush] === frame=", m_device->getCurrentFrameId(),
          " orderedSize=", orderedSize,
          " totalTallied=", totalTallied,
          " uniqueVs=", ranked.size(),
          " (top 15 by push count) ==="));
        const size_t cap = ranked.size() < 15u ? ranked.size() : 15u;
        for (size_t i = 0; i < cap; ++i) {
          const auto& e = ranked[i];
          Logger::info(str::format(
            "[BulkPush]   vsHash=0x", std::hex, e.first, std::dec,
            " pushes=", e.second.pushes,
            " lastPrimCnt=", e.second.lastPrimCount,
            " lastSite=", e.second.lastSite));
        }
      }
    }

    markMrg(mrg_tail);
    buildBlases(ctx, execBarriers, cameraManager, opacityMicromapManager, instanceManager,
                textures, instances, blasBuckets, blasToBuild, blasRangesToBuild,
                instanceTransforms, totalScratchMemory);
    markMrg(mrg_buildBlases);

    // NV-DXVK [GpuScene] slice 8: structural gate, every frame while verify is on.
    if (RtxOptions::GpuScene::verify()) {
      verifyGpuSceneStructure();
    }

    // Save baseline counts (before billboards are appended in prepareSceneData),
    // which truncates back to them so billboard entries never accumulate.
    for (int t = 0; t < Tlas::Count; ++t) {
      m_mergedInstancesBaselineCount[t] = static_cast<uint32_t>(m_mergedInstances[t].size());
    }

    // [Perf.Merge] CPU sub-split (us). Gate and throttle are DELIBERATELY
    // identical to [Perf.PrepScene] in rtx_scene_manager.cpp, not offset from
    // it: mergeInstancesIntoBlas IS ps_merge, so emitting both on the same
    // frame makes the two lines cross-checkable — setup+loop+dynBlas+tail+
    // buildBlases here must add up to the merge= field there. If they diverge,
    // one of the two splits has a marker in the wrong place. That check is
    // worth more than dodging a bucket, and the %30==0 diags are still dodged
    // anyway (30 % 10 == 0, this fires at %10==5).
    //
    // Was rtx.logSurfaceCoverage, same trap as [Perf.PrepScene]: reading this
    // split cost ~104 ms/frame, so it only ever described a workload that does
    // not occur in normal play. census = TlasCensus per-instance diagnostic
    // cost within loop.
    if (RtxOptions::logPrepSceneSplit() && (m_device->getCurrentFrameId() % 10u) == 5u) {
      // NV-DXVK [Perf.Report]: merge is the biggest component of the serial
      // prepScene chunk, and loop is the biggest component of merge. Per-frame
      // microseconds on this line, so no frame divisor.
      perfreport::publish(perfreport::Slot::MergeLoopMs,     double(mrg_loop)        / 1000.0);
      perfreport::publish(perfreport::Slot::MergeDynBlasMs,  double(mrg_dynBlas)     / 1000.0);
      perfreport::publish(perfreport::Slot::MergeBuildBlasMs, double(mrg_buildBlases) / 1000.0);
      perfreport::publish(perfreport::Slot::MergeSetupMs,
        double(mrg_setup + mrg_tail + mrg_tcFlush) / 1000.0);

      Logger::warn(str::format("[Perf.Merge] frame=", m_device->getCurrentFrameId(),
        " setup=", mrg_setup,
        "{alloc=", mrg_suAlloc, " slots=", mrg_suSlots, " omm=", mrg_suOmm, "}",
        " loopInst=", mrg_loopInst, " loop=", mrg_loop, " (census=", mrg_census / 1000, ")",
        " tcFlush=", mrg_tcFlush,
        " dynBlas=", mrg_dynBlas, " tail=", mrg_tail, " buildBlases=", mrg_buildBlases,
        " inst=", instances.size(), " uniqueBlas=", m_uniqueDynamicBlasCount,
        " buckets=", blasBuckets.size(),
        " bBuild=", mrgN_build, " bUpdate=", mrgN_update, " bReuse=", mrgN_reuse,
        // [Perf.MergeP]: cumulative persistent-bucket health. mpReuse should
        // dominate mpRebuild at steady state; why{n,seq,ep} attribute the
        // rebuilds (membership count / sequence-or-fp / epoch-options);
        // vFAIL must stay 0.
        " mpReuse=", m_persistReuseN, " mpRebuild=", m_persistRebuildN,
        " why{n=", m_persistWhyCount, " seq=", m_persistWhySeq, " ep=", m_persistWhyEpoch, "}",
        " v=", m_persistVerifyN, "/FAIL=", m_persistVerifyFailN,
        " staticPersist=", (normStats.routedStaticPersist + piStats.routedStaticPersist),
        " staticBlas=", (normStats.routedStaticBlas + piStats.routedStaticBlas),
        " uncompactedMB=", (m_uncompactedBlasBytes >> 20),
        " →dyn=", (normStats.routedDynamic + piStats.routedDynamic),
        " →merged=", (normStats.routedMerged + piStats.routedMerged)));
    }
  }

  void AccelManager::addBlas(RtInstance* instance, const PooledBlas& blas, const Matrix4* instanceToObject) {
    // blas is one of this entry's own BLASes, the one of the instance's geometry flags.
    BlasEntry* blasEntry = instance->getBlas();

    // NV-DXVK [GpuScene] slice 8: the slot is this instance's persistent run,
    // not m_reorderedSurfaces.size(). Acquired first because the TLAS entry
    // below bakes it into instanceCustomIndex.
    const uint32_t surfaceSlot = acquireSurfaceRun(
      SurfaceSlotTable::instanceRunKey(instance->getCacheIdentity()), 1u, instance, nullptr);
    if (surfaceSlot == SurfaceSlotTable::kNoSlot) {
      ONCE(Logger::err("[GpuScene] surface slot table is at SURFACE_INDEX_MAX_VALUE; instance dropped from the TLAS"));
      return;
    }

    // [SpawnGeomDiag.DrawOut] Companion to [SpawnGeomDiag.DrawIn] in
    // submitDrawState — fires once per (vsHash, matHash) when a draw
    // makes it all the way through to the merged-bucket BLAS path
    // (this is the non-PI path; PI fanouts log via piAddEntry). Grep
    // both tags by matHash to find DrawIn entries with NO matching
    // DrawOut — those are the draws being silently dropped between
    // submitDrawState and addBlas.
    //
    // NV-DXVK [perf] slice 0: gated on rtx.logGeomDiag -- a mutex + set insert
    // per dynamic instance per frame otherwise. See the kind=merged twin.
    if (RtxOptions::logGeomDiag()) {
      const uint64_t vsHash = static_cast<uint64_t>(
        blasEntry->input.getTransformData().vertexShaderHash);
      const uint64_t matHash = static_cast<uint64_t>(
        blasEntry->input.getMaterialData().getHash());
      const uint64_t key = vsHash ^ ((matHash << 1) | (matHash >> 63));
      static std::mutex sDrawOutMu;
      static std::unordered_set<uint64_t> sDrawOutSeen;
      bool first = false;
      {
        std::lock_guard<std::mutex> lk(sDrawOutMu);
        first = sDrawOutSeen.insert(key).second;
      }
      if (first) {
        const uint32_t primCount = blasEntry->buildRanges.empty() ? 0u
          : blasEntry->buildRanges[0].primitiveCount;
        const Matrix4& o2w = instance->surface.objectToWorld;
        Logger::info(str::format(
          "[SpawnGeomDiag.DrawOut] kind=addBlas"
          " vsHash=0x", std::hex, vsHash, std::dec,
          " matHash=0x", std::hex, matHash, std::dec,
          " primCnt=", primCount,
          " vCnt=", blasEntry->modifiedGeometryData.vertexCount,
          " surfIdx=", surfaceSlot,
          " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")"));
      }
    }

    // Create an instance for this BLAS
    VkAccelerationStructureInstanceKHR blasInstance = instance->getVkInstance();
    blasInstance.accelerationStructureReference = blas.accelerationStructureReference;

    // A fading prop has to let shadow rays decide at every hit, also where it is solid.
    if (const float fade = instance->surface.fadeDistance * tf2::g_propFadeScale.load(std::memory_order_relaxed); fade > 0.0f) {
      const Matrix4& m = instance->surface.objectToWorld;
      if (lengthSqr(Vector3(m[3][0], m[3][1], m[3][2]) - g_propFadeCamera) > fade * fade) {
        blasInstance.flags = (blasInstance.flags & ~VkGeometryInstanceFlagsKHR(VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR))
                           | VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
      }
    }

    // NV-DXVK [FirstBakeHold — flicker fix]: while the entry's bake is still
    // source-pending (first bake raced the engine's in-flight source upload —
    // collapsed/garbage BLAS content), render the BLAS this instance migrated
    // FROM instead: one frame of the previous geometry beats one frame of
    // nothing (the single-frame whole-batch dropout). pendingSrcBake clears
    // when a bake lands with the source ready (s2s FIX B machinery), at which
    // point the stash is released and the new content takes over.
    if (instance->m_prevBlasKeepAlive.ptr() != nullptr) {
      if (RtxOptions::firstBakeHold()
          && blasEntry->modifiedGeometryData.pendingSrcBake
          && instance->m_prevBlasKeepAlive->accelerationStructureReference != 0) {
        blasInstance.accelerationStructureReference =
          instance->m_prevBlasKeepAlive->accelerationStructureReference;
        static uint32_t s_bakeHoldLog = 0;
        if (s_bakeHoldLog < 64u || (s_bakeHoldLog & 0xFFu) == 0u) {
          Logger::info(str::format(
            "[FirstBakeHold] f=", m_device->getCurrentFrameId(),
            " instId=", instance->getId(),
            " vs=0x", std::hex,
              uint64_t(blasEntry->input.getTransformData().vertexShaderHash), std::dec,
            " heldBlas=0x", std::hex, instance->m_prevBlasKeepAlive->accelerationStructureReference,
            " pendingBlas=0x", blas.accelerationStructureReference, std::dec));
        }
        ++s_bakeHoldLog;
      } else {
        instance->m_prevBlasKeepAlive = nullptr;
      }
    }
    blasInstance.instanceCustomIndex =
      (blasInstance.instanceCustomIndex & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK)) |
      (surfaceSlot & uint32_t(CUSTOM_INDEX_SURFACE_MASK));

    if (instanceToObject) {
      // The D3D matrix on input, needs to be transposed before feeding to the VK API (left/right handed conversion)
      // NOTE: VkTransformMatrixKHR is 4x3 matrix, and Matrix4 is 4x4
      const Matrix4 transform = transpose(instance->surface.objectToWorld * (*instanceToObject));
      memcpy(&blasInstance.transform, &transform, sizeof(VkTransformMatrixKHR));
    }

    // NV-DXVK TF2 VIEWMODEL TRACE: log every BLAS instance entering the TLAS
    // so we can find out whether the gun makes it this far. Throttled and
    // gated to VS_ef94e6c7 draws only (player body + gun) so the log stays
    // readable. Prints VS hash, instance mask, primitive count (so we can
    // distinguish the 6829-vert gun vs 40224-vert body), and the VkTransform
    // translation column (post-transpose → last column of the 3x4 matrix).
    {
      static uint32_t sTlasLog = 0;
      const XXH64_hash_t vsHash = blasEntry->input.getTransformData().vertexShaderHash;
      // ef94e6c7... is the first 32 bits; full hash is 64 bits. Match on
      // the upper 32 bits to identify the player-body shader regardless of
      // the variant-specific low bits.
      const uint32_t vsHashHi = static_cast<uint32_t>(vsHash >> 32);
      const bool isEf94 = (vsHashHi == 0xef94e6c7u);
      // Log for ALL skinned / small-prim draws (which matches gun + body
      // + a bunch of other things); widens the net so we don't silently
      // miss the gun due to a hash-comparison quirk.
      const uint32_t primCountForGate =
        (!blasEntry->buildRanges.empty()) ? blasEntry->buildRanges[0].primitiveCount : 0u;
      const bool interesting = isEf94 || (primCountForGate > 100 && primCountForGate < 20000);
      if (interesting && sTlasLog < 60) {
        ++sTlasLog;
        const auto& o2w = instance->surface.objectToWorld;
        // VkTransformMatrixKHR stores row-major 3×4 (rotation + translation
        // in last column). After the transpose above, blasInstance.transform
        // column 3 of each row is the world-space translation of this
        // instance — same convention Vulkan's ray pipeline uses.
        const float* tvals = reinterpret_cast<const float*>(&blasInstance.transform);
        const uint32_t primCount =
          (!blasEntry->buildRanges.empty()) ? blasEntry->buildRanges[0].primitiveCount : 0u;
        const uint32_t vkMask = blasInstance.mask;
        const uint32_t vkFlags = blasInstance.flags;
        Logger::info(str::format(
          "[AccelMgr.tlasAdd] #", sTlasLog,
          " vsHashHi=0x", std::hex, vsHashHi, std::dec,
          " mask=0x", std::hex, vkMask, std::dec,
          " flags=0x", std::hex, vkFlags, std::dec,
          " prims=", primCount,
          " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")",
          " vkT=(", tvals[3], ",", tvals[7], ",", tvals[11], ")",
          " tlas=", (instance->usesUnorderedApproximations() && RtxOptions::enableSeparateUnorderedApproximations())
                      ? "Unordered" : "Opaque",
          " surfIdx=", surfaceSlot));
      }
    }

    // Get the instance's flags and apply the objectToWorldMirrored flag.
    if (instance->isObjectToWorldMirrored()) {
      blasInstance.flags ^= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
    }

    // NV-DXVK [SceneCull] slice 9: every entry pushed with its source.
    const MergedEntrySource source { instance, blasEntry, nullptr };
    if (instance->usesUnorderedApproximations() && RtxOptions::enableSeparateUnorderedApproximations()) {
      m_mergedInstances[Tlas::Unordered].push_back(blasInstance);
      m_mergedSources[Tlas::Unordered].push_back(source);
    } else {
      m_mergedInstances[Tlas::Opaque].push_back(blasInstance);
      m_mergedSources[Tlas::Opaque].push_back(source);
      if (instance->isSubsurface()) {
        m_mergedInstances[Tlas::SSS].push_back(blasInstance);
        m_mergedSources[Tlas::SSS].push_back(source);
      }
    }

    // NV-DXVK [GpuScene]: the slot table entry was published by
    // acquireSurfaceRun at the top of this function.
    tallyReorderedPush(instance, "addBlas");
  }

  void AccelManager::createBlasBuffersAndInstances(Rc<DxvkContext> ctx, 
                                                   const std::vector<std::unique_ptr<BlasBucket>>& blasBuckets,
                                                   std::vector<VkAccelerationStructureBuildGeometryInfoKHR>& blasToBuild,
                                                   std::vector<VkAccelerationStructureBuildRangeInfoKHR*>& blasRangesToBuild,
                                                   size_t& totalScratchMemory) {

    const uint32_t currentFrame = m_device->getCurrentFrameId();
    ++m_mergedBlasStats.frames;

    struct BucketGeometryContentHashData {
      XXH64_hash_t vertexHash;
      XXH64_hash_t indexHash;
      XXH64_hash_t boneHash;
      VkTransformMatrixKHR transform;
      uint32_t primitiveCount;
      uint32_t pad;
    };
    std::vector<BucketGeometryContentHashData> contentHashData;

    // Create or find a matching BLAS for each bucket, then build it
    for (const auto& bucket : blasBuckets) {
      // Fill out the build info
      VkAccelerationStructureBuildGeometryInfoKHR buildInfo {};
      buildInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
      buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
      buildInfo.flags = accelerationStructureBuildQualityFlags();
      buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
      buildInfo.geometryCount = bucket->geometries.size();
      buildInfo.pGeometries = bucket->geometries.data();

      // NV-DXVK [GpuScene]: the bucket's pinned BLAS pair and cached size query
      // (see MergedBucketBlas in the header).
      // Two buckets on one key in one frame would fight over one pair and
      // allocate every frame; re-key the second deterministically, the way
      // SurfaceSlotTable::acquire does. tryAddInstance makes this unreachable
      // today -- it is here so that stays a correctness property.
      const uint64_t pinKey = bucketCompatKey(*bucket);
      MergedBucketBlas* pinEntry = &m_mergedBucketBlas[pinKey];
      for (uint64_t salt = 1; pinEntry->lastFrame == currentFrame; ++salt) {
        pinEntry = &m_mergedBucketBlas[pinKey ^ (salt * 0x9E3779B97F4A7C15ull)];
      }
      MergedBucketBlas& pin = *pinEntry;
      pin.lastFrame = currentFrame;
      ++m_mergedBlasStats.buckets;

      // Calculate the build sizes for this bucket.
      //
      // Cached on exactly the inputs the size query reads -- the [BlasSizeCache]
      // rule the dynamic path already uses, extended over every geometry: the
      // spec ignores address members, but the NULL-ness of transformData and
      // the whole opacity-micromap chain (usage counts decide the size) count.
      VkAccelerationStructureBuildSizesInfoKHR sizeInfo {};
      sizeInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
      {
        uint64_t sizeKey = 0xcbf29ce484222325ull;  // FNV-1a
        auto mix = [&sizeKey](uint64_t v) {
          sizeKey ^= v;
          sizeKey *= 1099511628211ull;
        };
        mix(uint64_t(buildInfo.flags));
        mix(bucket->geometries.size());
        for (size_t gi = 0; gi < bucket->geometries.size(); ++gi) {
          const VkAccelerationStructureGeometryKHR& geo = bucket->geometries[gi];
          mix(bucket->primitiveCounts[gi]);
          mix(uint64_t(geo.geometryType));
          mix(uint64_t(geo.flags));
          if (geo.geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR) {
            continue;
          }
          const VkAccelerationStructureGeometryTrianglesDataKHR& tri = geo.geometry.triangles;
          mix(uint64_t(tri.vertexFormat));
          mix(uint64_t(tri.vertexStride));
          mix(tri.maxVertex);
          mix(uint64_t(tri.indexType));
          mix(tri.transformData.deviceAddress != 0 ? 1u : 0u);
          for (const VkBaseInStructure* ext = reinterpret_cast<const VkBaseInStructure*>(tri.pNext);
               ext != nullptr; ext = ext->pNext) {
            mix(uint64_t(ext->sType));
            if (ext->sType != VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT) {
              continue;
            }
            const auto* omm = reinterpret_cast<const VkAccelerationStructureTrianglesOpacityMicromapEXT*>(ext);
            mix(uint64_t(omm->indexType));
            mix(uint64_t(reinterpret_cast<uintptr_t>(omm->micromap)));
            mix(omm->usageCountsCount);
            for (uint32_t u = 0; u < omm->usageCountsCount; ++u) {
              const VkMicromapUsageEXT* usage = omm->pUsageCounts != nullptr ? &omm->pUsageCounts[u]
                : (omm->ppUsageCounts != nullptr ? omm->ppUsageCounts[u] : nullptr);
              if (usage != nullptr) {
                mix(usage->count);
                mix(usage->subdivisionLevel);
                mix(usage->format);
              }
            }
          }
        }
        if (sizeKey == 0) {
          sizeKey = 1;  // reserve 0 as "not cached"
        }

        if (pin.sizeKey == sizeKey) {
          sizeInfo = pin.sizeInfo;
          ++m_mergedBlasStats.sizeHit;
        } else {
          m_device->vkd()->vkGetAccelerationStructureBuildSizesKHR(m_device->handle(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                                                   &buildInfo, bucket->primitiveCounts.data(), &sizeInfo);
          pin.sizeKey = sizeKey;
          pin.sizeInfo = sizeInfo;
        }
      }

      struct TopologyHashData {
        XXH64_hash_t previousHash;
        XXH64_hash_t indexHash;
        uint32_t primitiveOffset;
        uint32_t firstVertex;
      };

      XXH64_hash_t newTopologyHash = kEmptyHash;
      for (uint32_t geometryIndex = 0; geometryIndex < bucket->geometries.size(); ++geometryIndex) {
        const BlasEntry* blasEntry = bucket->originalInstances[geometryIndex]->getBlas();
        const TopologyHashData topologyHashData {
          newTopologyHash,
          blasEntry->modifiedGeometryData.hashes[HashComponents::Indices],
          bucket->ranges[geometryIndex].primitiveOffset,
          bucket->ranges[geometryIndex].firstVertex,
        };
        newTopologyHash = hashStructByMemory<TopologyHashData,
            &TopologyHashData::previousHash,
            &TopologyHashData::indexHash,
            &TopologyHashData::primitiveOffset,
            &TopologyHashData::firstVertex>(topologyHashData);
      }

      // NV-DXVK [GpuScene]: build into one of the bucket's own pinned BLASes.
      // Writable = not referenced by a TLAS that is still live: last frame's
      // with previous-TLAS on (+2), else the frame before (+1); the +1/+2 also
      // wraps a never-touched kInvalidFrameIndex to 0/1. Of the writable pins
      // take the most recently built -- its contents are the nearest to this
      // frame's, so it is the one whose topology/content hashes can let the
      // build UPDATE or skip.
      PooledBlas* selectedBlas = nullptr;
      {
        const VkDeviceSize need = sizeInfo.accelerationStructureSize;
        const uint32_t pad = 1u + (RtxOptions::enablePreviousTLAS() ? 1u : 0u);
        for (const Rc<PooledBlas>& pinned : pin.pinned) {
          if (pinned == nullptr || pinned->accelStructure->info().size < need ||
              pinned->frameLastTouched + pad > currentFrame) {
            continue;
          }
          if (selectedBlas == nullptr || pinned->frameLastTouched > selectedBlas->frameLastTouched) {
            selectedBlas = pinned.ptr();
          }
        }

        if (selectedBlas != nullptr) {
          ++m_mergedBlasStats.pinHit;
        } else {
          // Replace the least useful pin: an empty one, then one too small,
          // then the older. A replaced BLAS is still in m_blasPool, so a TLAS
          // that references it keeps it alive until the pool evicts it.
          auto keepRank = [&](const Rc<PooledBlas>& p) -> uint64_t {
            if (p == nullptr) {
              return 0ull;
            }
            const uint64_t fits = p->accelStructure->info().size >= need ? 2ull : 1ull;
            return (fits << 32) | uint64_t(p->frameLastTouched);
          };
          Rc<PooledBlas>& slot = keepRank(pin.pinned[0]) <= keepRank(pin.pinned[1]) ? pin.pinned[0] : pin.pinned[1];
          // A bucket that outgrew its BLAS is growing: leave 1/8 headroom so
          // the next few members do not each cost an allocation.
          const bool grew = (pin.pinned[0] != nullptr && pin.pinned[0]->accelStructure->info().size < need) ||
                            (pin.pinned[1] != nullptr && pin.pinned[1]->accelStructure->info().size < need);
          Rc<PooledBlas> newBlas = createPooledBlas(size_t(need + (grew ? need / 8 : 0)), "BLAS Merged");
          m_blasPool.push_back(newBlas);
          slot = newBlas;
          selectedBlas = newBlas.ptr();
          ++m_mergedBlasStats.created;
        }
      }

      // Must ensure that if we are updating an existing blas, rather than rebuilding, the blas is compatible with our new build info
      // Cannot update a blas that contains OMM instances, this leads to sporadic device lost errors
      const bool updateLayoutCompatible = selectedBlas &&
        validateUpdateMode(selectedBlas->buildInfo, buildInfo) &&
        selectedBlas->primitiveCounts == bucket->primitiveCounts;
      if (selectedBlas && updateLayoutCompatible && selectedBlas->topologyHash != kEmptyHash && selectedBlas->topologyHash != newTopologyHash) {
        static uint32_t s_topologyGuardLogCount = 0;
        if (s_topologyGuardLogCount++ < 16) {
          Logger::warn(str::format(
            "[UpstreamGuard.BLASTopology] Merged BLAS topology changed (old=", selectedBlas->topologyHash,
            ", new=", newTopologyHash, ", geometries=", bucket->geometries.size(), "); forcing BUILD."));
        }
      }
      if (!bucket->hasOmmInstances && updateLayoutCompatible && !selectedBlas->hasOmmAttachments &&
          selectedBlas->topologyHash == newTopologyHash) {
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      }

      assert(selectedBlas);
      selectedBlas->frameLastTouched = currentFrame;
      selectedBlas->topologyHash = newTopologyHash;

      // Record the assigned BLAS on the bucket so the per-bucket cache can capture it
      bucket->assignedBlas = selectedBlas;

      // Compute a content hash for this bucket's geometry to detect when the
      // merged BLAS can skip its GPU build entirely.  Uses the existing
      // content-based geometry hashes (vertex position, index, bone) from
      // the BlasEntry rather than device addresses, since double-buffered
      // vertex buffers can reuse the same address with different data.
      XXH64_hash_t newContentHash = kEmptyHash;
      {
        contentHashData.resize(bucket->geometries.size());
        if (!contentHashData.empty()) {
          std::memset(contentHashData.data(), 0, contentHashData.size() * sizeof(contentHashData[0]));
        }

        for (uint32_t gi = 0; gi < bucket->geometries.size(); ++gi) {
          const RtInstance* inst = bucket->originalInstances[gi];
          const BlasEntry* blasEntry = inst->getBlas();
          const auto& geoHashes = blasEntry->modifiedGeometryData.hashes;
          BucketGeometryContentHashData& hashData = contentHashData[gi];

          hashData.vertexHash = geoHashes[HashComponents::VertexPosition];
          hashData.indexHash = geoHashes[HashComponents::Indices];
          hashData.boneHash = blasEntry->modifiedGeometryData.lastBoneHash;
          hashData.transform = inst->getVkInstance().transform;
          hashData.primitiveCount = bucket->primitiveCounts[gi];
        }

        // Geometry order is part of the merged BLAS layout and affects primitive
        // to surface mapping, so include the bucket order in the content hash.
        if (!contentHashData.empty()) {
          newContentHash = hashStructArrayByMemory<BucketGeometryContentHashData,
              &BucketGeometryContentHashData::vertexHash,
              &BucketGeometryContentHashData::indexHash,
              &BucketGeometryContentHashData::boneHash,
              &BucketGeometryContentHashData::transform,
              &BucketGeometryContentHashData::primitiveCount,
              &BucketGeometryContentHashData::pad>(contentHashData.data(), contentHashData.size());
        }
      }

      const bool canSkipBuild = (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) &&
                                 (selectedBlas->contentHash == newContentHash) &&
                                 (newContentHash != kEmptyHash);
      selectedBlas->contentHash = newContentHash;
      if (canSkipBuild) {
        ++m_mergedBlasStats.skip;
      } else if (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
        ++m_mergedBlasStats.update;
      } else {
        ++m_mergedBlasStats.build;
      }

      if (!canSkipBuild) {
        // Use the selected BLAS for the build
        buildInfo.dstAccelerationStructure = selectedBlas->accelStructure->getAccelStructure();

        if (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
          // Set the src to the dst if we're updating
          buildInfo.srcAccelerationStructure = buildInfo.dstAccelerationStructure;
        }

        copyAccelerationStructureBuildGeometryInfo(buildInfo, selectedBlas->buildInfo);
        selectedBlas->primitiveCounts = bucket->primitiveCounts;
        selectedBlas->hasOmmAttachments = bucket->hasOmmInstances;

        // Pin the micromaps bound into this build for as long as this BLAS is alive.
        selectedBlas->setBoundOmms(std::move(bucket->boundOmmBuffers));

        // Allocate a scratch buffer slice, sized for the mode of this build
        const VkDeviceSize scratchSize = buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? sizeInfo.updateScratchSize : sizeInfo.buildScratchSize;
        const size_t requiredScratchAllocSize = align(scratchSize + m_scratchAlignment, m_scratchAlignment);
        buildInfo.scratchData.deviceAddress = totalScratchMemory;
        totalScratchMemory += requiredScratchAllocSize;

        assert(buildInfo.scratchData.deviceAddress % m_scratchAlignment == 0); // Note: Required by the Vulkan specification.

        // Track the lifetime of the BLAS buffers
        ctx->getCommandList()->trackResource<DxvkAccess::Write>(selectedBlas->accelStructure);
        trackBoundOmms(ctx, *selectedBlas);

        // Put the merged BLAS into the build queue
        blasToBuild.push_back(buildInfo);
        blasRangesToBuild.push_back(bucket->ranges.data());
      } else {
        // BLAS content is unchanged — skip the GPU build but still track the resource for read
        ctx->getCommandList()->trackResource<DxvkAccess::Read>(selectedBlas->accelStructure);
        trackBoundOmms(ctx, *selectedBlas);
      }

      // NV-DXVK [Perf.MergedBucket] — Target A instrument for the merged path.
      //
      // mode=SKIP is canSkipBuild above: the pinned BLAS already holds this
      // content and no GPU build was queued.
      //
      // changedGeo is the number of instances in this bucket whose BlasEntry
      // was re-cached this frame (frameLastUpdated == currentFrame, set by
      // processGeometryInfo on kUpdateBVH/KBuildBVH). Buckets can also change by
      // COMPOSITION (an instance entering or leaving), which changedGeo does
      // not capture — geoms/instances/prims are printed so a composition change
      // is visible as those counts moving.
      if (RtxOptions::logPrepSceneSplit() && (currentFrame % 10u) == 5u) {
        uint32_t changedGeo = 0, instCount = 0, prims = 0;
        for (const uint32_t c : bucket->primitiveCounts) {
          prims += c;
        }
        for (RtInstance* inst : bucket->originalInstances) {
          BlasEntry* be = (inst != nullptr) ? inst->getBlas() : nullptr;
          if (be == nullptr) {
            continue;
          }
          ++instCount;
          if (be->frameLastUpdated == currentFrame) {
            ++changedGeo;
          }
        }
        Logger::warn(str::format("[Perf.MergedBucket] frame=", currentFrame,
          " geoms=", bucket->geometries.size(),
          " instances=", instCount, " changedGeo=", changedGeo,
          " prims=", prims,
          " mode=", (canSkipBuild ? "SKIP"
                    : buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? "UPDATE" : "BUILD")));
      }
      // NV-DXVK debug: merged-bucket BLASes don't have a single owning blasEntry,
      // but readback only reads gi==0, so stash the FIRST originalInstance's BlasEntry
      // — it owns the position buffer that backs geometries[0]. Without this the
      // [SpawnGeomDiag.BBI-readback] log shows v0=(0,0,0) vtxBufUsage=0x0 for every
      // merged-bucket BLAS in frames where only merged-bucket BLASes are rebuilt
      // (observed in remix-dxvk.log lines 83569+ etc.) and we lose visibility into
      // what the BLAS builder actually consumed for non-PI floor batches.
      BlasEntry* mergedBucketEntry = bucket->originalInstances.empty()
        ? nullptr
        : bucket->originalInstances[0]->getBlas();
      m_debugBlasBuildEntries.push_back(mergedBucketEntry);
      m_debugBlasBuildDstBlas.push_back(selectedBlas);

      static float identityTransform[3][4] = {
        { 1.f, 0.f, 0.f, 0.f },
        { 0.f, 1.f, 0.f, 0.f },
        { 0.f, 0.f, 1.f, 0.f }
      };

      // Append an instance of this merged BLAS to the merged instance list
      VkAccelerationStructureInstanceKHR instance {};
      instance.accelerationStructureReference = selectedBlas->accelerationStructureReference;
      instance.flags = bucket->instanceFlags;
      instance.instanceShaderBindingTableRecordOffset = bucket->instanceShaderBindingTableRecordOffset;
      instance.mask = bucket->instanceMask;
      instance.instanceCustomIndex =
        (bucket->customIndexFlags & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK)) |
        (bucket->reorderedSurfacesOffset & uint32_t(CUSTOM_INDEX_SURFACE_MASK));
      memcpy(static_cast<void*>(&instance.transform.matrix[0][0]), &identityTransform[0][0], sizeof(VkTransformMatrixKHR));

      // NV-DXVK [SceneCull] slice 9: every entry pushed with its source.
      const MergedEntrySource source { nullptr, nullptr, bucket.get() };
      if (bucket->usesUnorderedApproximations && RtxOptions::enableSeparateUnorderedApproximations()) {
        m_mergedInstances[Tlas::Unordered].push_back(instance);
        m_mergedSources[Tlas::Unordered].push_back(source);
      } else {
        m_mergedInstances[Tlas::Opaque].push_back(instance);
        m_mergedSources[Tlas::Opaque].push_back(source);
        if (bucket->hasSssInstances) {
          m_mergedInstances[Tlas::SSS].push_back(instance);
          m_mergedSources[Tlas::SSS].push_back(source);
        }
      }

      // NV-DXVK [TlasMember]: §7 middle-branch probe for the s2s TRIM static
      // merged cluster (VS 0x29566a60 / 0x29a262d2). In the black ("View2")
      // frames the trims are BUILT + clean (SpikeRB) + their AABB covers the
      // view (TlasCensus geomMin/Max), yet the upward primary rays MISS. This
      // is the ONLY place the trims are added to a TLAS: they carry no
      // dynamicBlas (dyn=0 in TlasCensus), so they never reach the addBlas
      // dynamic path — they ride a merged BLAS bucket with an IDENTITY instance
      // transform (geometry baked world-space). The open question is whether
      // this static cluster actually lands in the OPAQUE TLAS the primary ray
      // traverses, with a valid BLAS reference and a primary-acceptable mask, or
      // flips to Unordered / mask 0 / a stale UPDATE-refit. Cross-ref by f=
      // against [SkyTrace.primaryMiss] (top=100% => black) and [SpikeRB].
      //
      // NV-DXVK [perf] slice 0: gated on rtx.logGeomDiag. Ungated, this walked
      // EVERY member of EVERY merged bucket every frame (getBlas + a VS compare
      // each) to look for two hard-coded trim shaders -- and printed nothing on
      // maps without them (0 [TlasMember] lines in the 2026-09-12 run).
      if (RtxOptions::logGeomDiag()) {
        // The static BSP merge groups MANY same-mask world geometries into one
        // bucket, so the trim is rarely originalInstances[0] — SCAN all of them
        // (this is how [SpikeRB] finds the trim: per-instance VS check).
        uint64_t tmVs = 0ull;       // first trim VS hash found in this bucket
        uint32_t tmTrimInst = 0u;   // # of trim instances merged into this bucket
        // Build-CONSUME side of the trim modifiedGeometryData (the SAME struct
        // [TrimCache] writes). Spot the corrupt vtxCount (garbage ~1.4M vs the
        // real ~546k) and capture mg/idxBuf identity to match [TrimCache] by
        // mg=/idxCacheBuf=: identity match + sane counts here, but [SpikeRB]
        // maxIdxVal=0 / huge maxEdge => missing GPU barrier; vtxOOR>0 or a
        // vtxCount that differs from [TrimCache]'s outVtx same frame =>
        // cross-thread race / torn read on the BlasEntry.
        uint32_t tmVtxMin = 0xFFFFFFFFu, tmVtxMax = 0u;
        uint32_t tmVtxOOR = 0u;            // # trim instances with vtxCount > 600000 (impossible for a sub-cluster)
        const void* tmSampleMg = nullptr;  // first trim instance's modifiedGeometryData address
        const void* tmSampleIdxBuf = nullptr;
        uint32_t tmSampleVtx = 0u, tmSampleIdx = 0u;
        for (RtInstance* oi : bucket->originalInstances) {
          BlasEntry* be = (oi != nullptr) ? oi->getBlas() : nullptr;
          if (be == nullptr) {
            continue;
          }
          const uint64_t vh = static_cast<uint64_t>(be->input.getTransformData().vertexShaderHash);
          if (vh == 0x29566a60d473af50ull || vh == 0x29a262d2e574b21cull) {
            if (tmVs == 0ull) {
              tmVs = vh;
            }
            ++tmTrimInst;
            const auto& mg = be->modifiedGeometryData;
            tmVtxMin = std::min(tmVtxMin, mg.vertexCount);
            tmVtxMax = std::max(tmVtxMax, mg.vertexCount);
            if (mg.vertexCount > 600000u) {
              ++tmVtxOOR;
            }
            if (tmSampleMg == nullptr) {
              tmSampleMg     = (const void*) &be->modifiedGeometryData;
              tmSampleIdxBuf = (const void*) (mg.indexBuffer.buffer() != nullptr ? mg.indexBuffer.buffer().ptr() : nullptr);
              tmSampleVtx    = mg.vertexCount;
              tmSampleIdx    = mg.indexCount;
            }
          }
        }
        if (tmVs != 0ull) {
          const bool tmUnord = bucket->usesUnorderedApproximations
                            && RtxOptions::enableSeparateUnorderedApproximations();
          const char* tmTlas = tmUnord ? "Unordered"
                             : (bucket->hasSssInstances ? "Opaque+SSS" : "Opaque");
          uint64_t tmPrims = 0;
          for (uint32_t pc : bucket->primitiveCounts) {
            tmPrims += pc;
          }
          Logger::info(str::format(
            "[TlasMember] f=", currentFrame,
            " tid=", std::this_thread::get_id(),
            " vs=0x", std::hex, tmVs, std::dec,
            " tlas=", tmTlas,
            " mask=0x", std::hex, uint32_t(bucket->instanceMask), std::dec,
            " flags=0x", std::hex, uint32_t(bucket->instanceFlags), std::dec,
            " unord=", (tmUnord ? 1 : 0),
            " sss=", (bucket->hasSssInstances ? 1 : 0),
            " trimInst=", tmTrimInst, "/", bucket->originalInstances.size(),
            " geoms=", bucket->geometries.size(),
            " prims=", tmPrims,
            " mgVtx=[", tmVtxMin, ",", tmVtxMax, "] vtxOOR=", tmVtxOOR,
            " mg=", tmSampleMg, " idxCacheBuf=", tmSampleIdxBuf,
            " sVtx=", tmSampleVtx, " sIdx=", tmSampleIdx,
            " asRef=0x", std::hex, selectedBlas->accelerationStructureReference, std::dec,
            " buildMode=", (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR ? "UPDATE" : "BUILD"),
            " asSize=", selectedBlas->accelStructure->info().size));
        }
      }
    }
  }

  // NV-DXVK [InstUpProbe]: state shared between prepareSceneData (CPU-truth
  // capture + deferred compare) and buildTlas (GPU snapshot recording). See
  // the rtx.debugInstanceUploadProbe option comment for the full rationale.
  // Ring of 4: slot N%4 is filled at frame N and harvested at frame N+4 —
  // by then the GPU has executed frame N's command stream (4 frames ≈ 400 ms
  // at TF2's ~10 fps; the ring never forces a sync).
  namespace {
    struct InstUpProbeSlot {
      bool cpuValid = false;     // cpuBytes hold frame `frameId`'s staged upload
      bool gpuRecorded = false;  // buildTlas recorded the staging copy for `frameId`
      uint32_t frameId = 0;
      uint32_t mergedCount[Tlas::Count] = {};   // instances captured per type (post-cap)
      uint32_t regionByteOff[Tlas::Count] = {}; // merged region offset inside m_vkInstanceBuffer
      uint32_t packedByteOff[Tlas::Count] = {}; // same data's offset inside cpuBytes/staging (PI gaps omitted)
      // NV-DXVK [InstUpProbe.pi]: the PointInstancer slot regions. In TF2 the
      // bulk of the built instances (~880 of 938) are PI slots written GPU-side
      // by the culling shader — including the dropout VS 0x29d5f7de (census
      // piMaskLive=258/259). There is no CPU truth for these bytes, so the
      // harvest validates them STRUCTURALLY (mask/blasRef/finite transform)
      // and diffs against the previous frame's snapshot instead of memcmp
      // against staged bytes.
      uint32_t piCount[Tlas::Count] = {};       // PI slots captured per type (post-cap)
      uint32_t piRegionByteOff[Tlas::Count] = {}; // PI region offset inside m_vkInstanceBuffer
      uint32_t piPackedByteOff[Tlas::Count] = {}; // offset inside staging (after the merged section)
      uint32_t piBytes = 0;                     // total PI bytes captured
      uint32_t truncated = 0;                   // instances dropped by the capture cap
      std::vector<uint8_t> cpuBytes;            // merged section only (the CPU truth)
      Rc<DxvkBuffer> staging;                   // [merged section][PI section]
    };
    constexpr uint32_t kInstUpProbeRing = 4;
    // 4096 × 64 B = 256 KB per slot, shared by merged + PI capture. Steady TF2
    // gameplay runs ~950 built instances, loading peaks ~2100 — the cap only
    // bites on pathological frames and truncation is reported, never silent.
    constexpr uint32_t kInstUpProbeMaxInstances = 4096;
    InstUpProbeSlot g_instUpProbe[kInstUpProbeRing];
    // Previous harvested frame's PI content for the temporal diff, keyed by
    // surfaceIndex (customIndex low 24 bits) → translation. Keyed, NOT
    // per-slot: the culling shader compacts slots through atomics, so slot
    // order is nondeterministic and a per-slot byte diff reads ~100% churn on
    // a still camera (measured: chgPrev 880/883 every frame). The surfIdx SET
    // and each surface's translation ARE stable frame to frame — a dropout
    // frame shows up as removed>0 (surfaces missing from the region entirely)
    // or a maxMove burst (present but with garbage transforms). Harvests come
    // out in frame order (slot N%4 harvested at frame N+4); the diff is gated
    // on frameId continuity (prevGap in the log line).
    std::unordered_map<uint32_t, std::array<float, 3>> g_instUpProbePrevPi;
    uint32_t g_instUpProbePrevPiFrame = 0;
  }

  void AccelManager::prepareSceneData(Rc<DxvkContext> ctx, DxvkBarrierSet& execBarriers, InstanceManager& instanceManager) {
    ScopedCpuProfileZone();

    // NV-DXVK [Perf.Accel]: CPU wall-time sub-split of this function.
    //
    // WHY. This function is the `accel` half of what [Perf.PrepScene] used to
    // report as one `accelLight` bucket at 4.8-5.3 ms/frame. That number was read
    // as "7% of the frame on a light stage with zero lights", but the bucket
    // spanned two managers and the light half was never separated out.
    //
    // The two buckets to read FIRST are tlasSet and instProbe. Both are
    // diagnostics, both default to TRUE (rtx.logTlasSet,
    // rtx.debugInstanceUploadProbe), and both do work proportional to the
    // instance count on EVERY frame: tlasSet std::sorts one entry per TLAS
    // instance (~9k+) and then copies the whole vector to keep it for next
    // frame's diff; instProbe maps a host-visible staging buffer and memcmps
    // 256 KB out of it, then memcpys 256 KB back in. Reads out of host-visible
    // memory run far below cached-RAM bandwidth, so that compare is not the
    // 20 us its byte count suggests.
    //
    // If those two own the bucket, the finding is the same one HANDOFF v3 sec 0c
    // paid for with rtx.perfGapSampler: a diagnostic that defaults on and eats
    // the stage it lives in. Confirm by measurement here, not by argument -- the
    // buckets are named separately precisely so the claim is falsifiable.
    //
    // Timestamps are unconditional (9 steady_clock::now() at ~41 ns is ~0.4 us
    // against a ~5 ms stage) so the gate can be flipped at runtime with no
    // rebuild, matching [Perf.PrepScene]. Emitted on the same gate and the same
    // frame throttle as [Perf.PrepScene] so the two lines are directly
    // cross-readable: the buckets below must sum to that line's `accel`.
    auto tAcc = std::chrono::steady_clock::now();
    int64_t acc_isect = 0, acc_billboard = 0, acc_size = 0, acc_alloc = 0,
            acc_upload = 0, acc_tlasSet = 0, acc_instProbe = 0, acc_tail = 0;
    auto markAcc = [&tAcc](int64_t& sink) {
      const auto now = std::chrono::steady_clock::now();
      sink = std::chrono::duration_cast<std::chrono::microseconds>(now - tAcc).count();
      tAcc = now;
    };

    // Truncate merged instances back to the baseline (removing any billboard
    // instances that were appended in a previous frame's prepareSceneData call).
    // This is necessary so that billboard entries are not accumulated
    // across frames; fresh billboards are appended below.
    for (int t = 0; t < Tlas::Count; ++t) {
      if (m_mergedInstances[t].size() > m_mergedInstancesBaselineCount[t]) {
        m_mergedInstances[t].resize(m_mergedInstancesBaselineCount[t]);
      }
      if (m_mergedSources[t].size() > m_mergedInstancesBaselineCount[t]) {
        m_mergedSources[t].resize(m_mergedInstancesBaselineCount[t]);
      }
    }

    bool haveInstances = false;
    for (const auto& instances : m_mergedInstances) {
      if (!instances.empty()) {
        haveInstances = true;
        break;
      }
    }

    if (!haveInstances && m_pointInstancerBatches.empty() && instanceManager.getBillboards().empty()) {
      return;
    }

    createAndBuildIntersectionBlas(ctx, execBarriers);
    markAcc(acc_isect);

    // Prepare billboard data and instances
    std::vector<MemoryBillboard> memoryBillboards;
    uint32_t numActiveBillboards = 0;

    // Check the enablement here - because the instance manager needs to run the billboard analysis all the time
    if (RtxOptions::enableBillboardOrientationCorrection()) {
      memoryBillboards.resize(instanceManager.getBillboards().size());
      uint32_t index = 0;

      for (const auto& billboard : instanceManager.getBillboards()) {
        if (billboard.instanceMask == 0 || !billboard.allowAsIntersectionPrimitive) {
          continue;
        }

        // Shader data
        MemoryBillboard& memory = memoryBillboards[index];
        memory.center = billboard.center;
        memory.surfaceIndexAndMaterialType =
          (billboard.instance->getSurfaceIndex() & CUSTOM_INDEX_SURFACE_MASK) |
          (((billboard.instance->getVkInstance().instanceCustomIndex >> CUSTOM_INDEX_MATERIAL_TYPE_BIT) & surfaceMaterialTypeMask) << CUSTOM_INDEX_MATERIAL_TYPE_BIT);
        assert(billboard.instance->getSurfaceIndex() <= SURFACE_INDEX_MAX_VALUE && "Billboard surfaceIndex exceeds SURFACE_INDEX_MAX_VALUE");
        memory.inverseHalfWidth = 2.f / billboard.width;
        memory.inverseHalfHeight = 2.f / billboard.height;
        memory.xAxis = billboard.xAxis;
        memory.yAxis = billboard.yAxis;
        memory.xAxisUV = billboard.xAxisUV;
        memory.yAxisUV = billboard.yAxisUV;
        memory.centerUV = billboard.centerUV;
        memory.vertexColor = billboard.vertexColor;
        memory.flags = 0;
        if (billboard.isBeam) {
          memory.flags |= billboardFlagIsBeam;
        }
        if (billboard.isCameraFacing) {
          memory.flags |= billboardFlagIsCameraFacing;
        }

        // TLAS instance
        VkAccelerationStructureInstanceKHR instance {};
        instance.accelerationStructureReference = m_intersectionBlas->accelerationStructureReference;
        instance.flags = 0;
        instance.instanceShaderBindingTableRecordOffset = 0;
        instance.mask = billboard.instanceMask;
        instance.instanceCustomIndex = index;

        Matrix4 transform;
        if (billboard.isBeam) {
          // Scale and orient the primitive so that its local X and Y axes match the billboard's X and Y axes,
          // and the Z axis is (obviously) orthogonal to those. Note that the beam is cylindrical, so its 'width'
          // applies to both the X and Z axes.
          transform[0] = Vector4(billboard.xAxis * billboard.width * 0.5f, 0.f);
          transform[1] = Vector4(billboard.yAxis * billboard.height * 0.5f, 0.f);
          transform[2] = Vector4(normalize(cross(billboard.xAxis, billboard.yAxis)) * billboard.width * 0.5f, 0.f);
        }
        else {
          // Note: to be fully conservative, the size of the intersection primitive should be equal to the diagonal
          // of the original particle, not its largest side. But the particle textures are usually round, so
          // the reduced size works well in practice and results in fewer unnecessary ray interactions.
          const float radius = std::max(billboard.width, billboard.height) * 0.5f;
          transform[0][0] = transform[1][1] = transform[2][2] = radius;
        }
        transform[3] = Vector4(billboard.center, 1.f);
        transform = transpose(transform);
        memcpy(instance.transform.matrix, &transform, sizeof(VkTransformMatrixKHR));

        m_mergedInstances[Tlas::Unordered].push_back(instance);
        // [SceneCull]: a billboard entry has no source and is never tested.
        m_mergedSources[Tlas::Unordered].push_back(MergedEntrySource {});
        billboard.instance->markTracedThroughBillboards();

        ++index;
      }

      numActiveBillboards = index;
    }
    markAcc(acc_billboard);

    // Allocate the instance buffer and copy its contents from host to device memory
    // STORAGE_BUFFER_BIT is required for the PointInstancer GPU culling compute shader
    // which writes VkAccelerationStructureInstanceKHR entries directly into this buffer.
    // NV-DXVK (debug probe D): TRANSFER_SRC_BIT added so readback copies are legal.
    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
               | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
               | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
               | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
    info.size = 0;

    // Vk instance buffer: normal instances + reserved PointInstancer slots per type
    for (int t = 0; t < Tlas::Count; ++t) {
      info.size += m_mergedInstances[t].size() + m_pointInstancerSlotsPerType[t];
    }
    info.size = align(info.size * sizeof(VkAccelerationStructureInstanceKHR), kBufferAlignment);

    // NV-DXVK [SpawnGeomDiag.InstBufStaleProbe]: detect frames where the
    // vkInstanceBuffer is REUSED at a size larger than this frame's actually-
    // written region. Buffer only grows (line above only allocates when
    // `info.size > existing size`); it's never shrunk and never zeroed. So if
    // a prior frame had a much larger PI slot count, that frame's
    // VkAccelerationStructureInstanceKHR entries past this frame's last write
    // remain in the buffer. The TLAS build is given numInstances =
    // mergedSize + slotsPerType (see prepareForBuildTlas, line ~104), so it
    // reads exactly that many entries — but if the previous frame's per-type
    // offsets didn't line up with this frame's (e.g. mergedSize[0] shrank
    // but slotsPerType[0] for THIS frame's PI writes lands at a different
    // offset), the builder reads stale prior-frame instance entries whose
    // customInstanceIndex points to surface slots that don't exist this
    // frame — matching the "huge unmapped surfaceIndex" symptom seen in the
    // coverage tool.
    //
    // Logs per build:
    //   thisFrameSlots = per-type slotsPerType (this frame)
    //   prevFrameSlots = per-type slotsPerType (prev frame)
    //   thisFrameMerged / prevFrameMerged = merged sizes
    //   bufBytesNow = current buffer size
    //   bytesWrittenThisFrame = (sum merged * 64) + (sum slotsPerType * 64)
    //   bufWasZeroed = false (we never zero — that's the candidate root cause)
    //   shrunk = 1 if any per-type slotsPerType shrunk vs prev frame
    {
      static uint32_t s_prevSlots[Tlas::Count] = {};
      static uint32_t s_prevMerged[Tlas::Count] = {};
      static uint32_t s_instBufFrame = 0;
      const uint32_t f = s_instBufFrame++;
      uint32_t thisMergedTotal = 0u;
      uint32_t thisSlotsTotal = 0u;
      bool shrunk = false;
      for (int t = 0; t < Tlas::Count; ++t) {
        thisMergedTotal += static_cast<uint32_t>(m_mergedInstances[t].size());
        thisSlotsTotal  += m_pointInstancerSlotsPerType[t];
        if (m_pointInstancerSlotsPerType[t] < s_prevSlots[t]) {
          shrunk = true;
        }
      }
      const uint32_t bufBytesNow = (m_vkInstanceBuffer == nullptr) ? 0u
        : static_cast<uint32_t>(m_vkInstanceBuffer->info().size);
      const uint32_t bytesWrittenThisFrame =
        (thisMergedTotal + thisSlotsTotal) * uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
      // Always log when shrinking (the interesting case); otherwise throttle.
      if (shrunk || (f % 60u) == 0u) {
        Logger::info(str::format(
          "[SpawnGeomDiag.InstBufStaleProbe] frame=", f,
          " thisFrameSlots=[", m_pointInstancerSlotsPerType[0], ",",
                                m_pointInstancerSlotsPerType[1], ",",
                                m_pointInstancerSlotsPerType[2], "]",
          " prevFrameSlots=[", s_prevSlots[0], ",", s_prevSlots[1], ",", s_prevSlots[2], "]",
          " thisFrameMerged=[", m_mergedInstances[0].size(), ",",
                                 m_mergedInstances[1].size(), ",",
                                 m_mergedInstances[2].size(), "]",
          " prevFrameMerged=[", s_prevMerged[0], ",", s_prevMerged[1], ",", s_prevMerged[2], "]",
          " bufBytesNow=", bufBytesNow,
          " bytesWrittenThisFrame=", bytesWrittenThisFrame,
          " staleBytes=", (bufBytesNow > bytesWrittenThisFrame ? bufBytesNow - bytesWrittenThisFrame : 0u),
          " bufWasZeroed=0",
          " shrunk=", (shrunk ? 1 : 0)));
      }
      for (int t = 0; t < Tlas::Count; ++t) {
        s_prevSlots[t]  = m_pointInstancerSlotsPerType[t];
        s_prevMerged[t] = static_cast<uint32_t>(m_mergedInstances[t].size());
      }
    }

    markAcc(acc_size);

    if ((m_vkInstanceBuffer == nullptr || info.size > m_vkInstanceBuffer->info().size) && info.size != 0) {
      m_vkInstanceBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Instance Buffer");
      m_instanceBufferReplaced = true;
      Logger::debug("DxvkRaytrace: Vulkan AS Instance Realloc");
    }

    // NV-DXVK [InstUpBarrier — flicker fix]: cross-frame WAR hazard on
    // m_vkInstanceBuffer. The TLAS build consumes this buffer via a raw
    // vkCmdBuildAccelerationStructuresKHR (see internalBuildTlas) whose input
    // READ is invisible to dxvk's barrier tracker — trackResource manages
    // lifetime only. So nothing orders LAST frame's build reads before THIS
    // frame's rewrite: writeToBuffer's isBufferDirty(slice, Write) flush
    // (added for the surface-table variant of this same hazard class,
    // dxvk_context.cpp ~3068) cannot see an untracked read, and the PI
    // culling dispatch's tracked barriers cannot either. On a GPU-backlogged
    // frame the copy engine / culling dispatch can execute while the previous
    // frame's build is still reading → that TLAS is built from torn instance
    // data → one PI batch (= one VS, a whole group of objects) vanishes for
    // exactly one frame and self-heals on the next build. This is consistent
    // with every [InstUpProbe]/[TlasBind]/census measurement: all inputs are
    // byte-clean at record time; the corruption is execution overlap.
    // Execution-only dependency (WAR needs no memory availability — src
    // access 0): all prior AS builds retire before this frame's transfer and
    // compute writes to the buffer begin. Covers both the writeToBuffer loop
    // below and dispatchPointInstancerCulling later this frame.
    if (RtxOptions::instanceBufferWarBarrier()) {
      ctx->emitMemoryBarrier(0,
        VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
        0,
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    markAcc(acc_alloc);

    // Write only the CPU-populated (normal) instance data.  PointInstancer
    // regions are left for the GPU culling shader to fill directly.
    //
    // NV-DXVK [GpuScene] G5: through a DeltaUploadTable, like the surface and
    // transform tables -- element i of each TLAS region is the same object from
    // frame to frame now that the emit order is stable (see the dynamic-BLAS
    // loop in mergeInstancesIntoBlas), so only changed entries are sent.
    // PointInstancer slots are GPU-owned: the mirror never vouches for them and
    // a coalesced region never spans one. The [InstUpBarrier] above still
    // orders last frame's (untracked) TLAS-build reads before these copies.
    //
    // Refit legality is decided here, where the CPU entries are final
    // (billboards included): a type may refit only if its region split is
    // unchanged and no entry changed its instance flags or its active status
    // (reference zero vs non-zero) since the build it would refit from.
    {
      uint32_t totalElements = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        totalElements += uint32_t(m_mergedInstances[t].size()) + m_pointInstancerSlotsPerType[t];
      }
      m_instanceDelta.beginFrame(totalElements, m_instanceBufferReplaced);
      m_instanceBufferReplaced = false;

      // NV-DXVK [SceneCull] slice 9: one cull record per CPU-owned entry, packed
      // in the same walk and the same order as the entries themselves.
      const bool sceneCullOn = m_sceneCull.enabled();
      uint32_t cullRecord = 0;
      uint32_t typeFirstRecord[Tlas::Count] = {};
      uint32_t typeBaseElement[Tlas::Count] = {};
      if (sceneCullOn) {
        uint32_t cullRecordCount = 0;
        for (int t = 0; t < Tlas::Count; ++t) {
          cullRecordCount += uint32_t(m_mergedInstances[t].size());
        }
        m_sceneCull.beginRecords(m_device, cullRecordCount);
      }

      uint32_t element = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        const std::vector<VkAccelerationStructureInstanceKHR>& insts = m_mergedInstances[t];
        std::vector<uint32_t>& sig = m_tlasInstSig[t];
        bool same = sig.size() == insts.size()
                 && m_tlasPiSlotsLast[t] == m_pointInstancerSlotsPerType[t];
        sig.resize(insts.size());
        typeFirstRecord[t] = cullRecord;
        typeBaseElement[t] = element;
        if (sceneCullOn && m_mergedSources[t].size() != insts.size()) {
          // An m_mergedInstances push without its source. The missing records
          // pack untested (kept) -- fail safe -- but the push site must be found.
          const size_t entryN = insts.size();
          const size_t sourceN = m_mergedSources[t].size();
          ONCE(Logger::err(str::format("[SceneCull] TLAS type ", t, " has ", entryN,
                                       " entries but ", sourceN, " sources")));
        }
        for (uint32_t i = 0; i < uint32_t(insts.size()); ++i) {
          const VkAccelerationStructureInstanceKHR& vi = insts[i];
          std::memcpy(m_instanceDelta.scratch(), &vi, sizeof(vi));
          m_instanceDelta.commit(element++);
          const uint32_t s = (uint32_t(vi.flags) << 1) | (vi.accelerationStructureReference != 0ull ? 1u : 0u);
          same = same && sig[i] == s;
          sig[i] = s;
          if (sceneCullOn) {
            SceneCullRecord record {};
            if (i < m_mergedSources[t].size()) {
              packSceneCullRecord(m_mergedSources[t][i], record);
            }
            m_sceneCull.commitRecord(cullRecord++, record);
          }
        }
        for (uint32_t i = 0; i < m_pointInstancerSlotsPerType[t]; ++i) {
          m_instanceDelta.gpuOwned(element++);
        }
        // The PointInstancer entries are GPU-written, so their layout and
        // flags are checked from the batch descriptors that drive the writes.
        uint64_t piSig = 0xcbf29ce484222325ull;
        for (const PointInstancerBatch& b : m_pointInstancerBatches) {
          if (b.tlasType != uint32_t(t)) {
            continue;
          }
          const uint64_t words[3] = {
            (uint64_t(b.firstIndexInType) << 32) | b.instanceCount,
            uint64_t(b.sbtOffsetAndFlags),
            b.blasReference != 0ull ? 1ull : 0ull };
          for (const uint64_t w : words) {
            piSig ^= w;
            piSig *= 1099511628211ull;
          }
        }
        same = same && m_tlasPiSigLast[t] == piSig;
        m_tlasPiSigLast[t] = piSig;
        m_tlasPiSlotsLast[t] = m_pointInstancerSlotsPerType[t];
        m_tlasTopologySame[t] = same;
      }

      m_instanceDelta.upload(ctx.ptr(), m_vkInstanceBuffer);
      if (RtxOptions::GpuScene::verify()) {
        const uint32_t ivFrame = m_device->getCurrentFrameId();
        m_instanceDelta.harvestVerify(ivFrame);
        if ((ivFrame % std::max(1u, RtxOptions::GpuScene::verifyInterval())) == 0u) {
          m_instanceDelta.scheduleVerify(ctx.ptr(), m_device, m_vkInstanceBuffer, ivFrame);
        }
      }

      // NV-DXVK [SceneCull] slice 9: the table is final and uploaded; the cull
      // pass copies it into the TLAS input with the verdict's masks. From here
      // on tlasInstanceBuffer() is that input, and the PI pass writes there.
      if (sceneCullOn) {
        uint32_t piInstances = 0;
        for (const PointInstancerBatch& b : m_pointInstancerBatches) {
          piInstances += b.instanceCount;
        }
        m_sceneCull.dispatch(ctx, m_device, m_vkInstanceBuffer, typeFirstRecord, typeBaseElement,
                             piInstances, m_device->getCurrentFrameId());
      }
    }
    markAcc(acc_upload);

    // NV-DXVK [TlasSet]: WHICH geometry is in the TLAS this frame, not how much.
    //
    // The symptom is that groups of meshes GO MISSING for seconds at a time with
    // the camera still. Every instrument built for it so far reports a COUNT --
    // [TlasBind] builtInstances is 938 on all 1128 steady-state frames of the
    // 22:19 run -- and a count cannot see the failure: one instance dropping out
    // while another appears holds the count perfectly still. That is not a
    // hypothetical, it is what the instance GC does (destroy + create in the same
    // frame), and it is exactly why "tlasInst 259 on every still frame" was read
    // as "the geometry is healthy" for several sessions.
    //
    // So identify each entry instead of counting it. Per instance the identity
    // that matters is WHICH MESH at WHICH PLACE: the BLAS device address plus the
    // transform's translation, quantised so float jitter (measured at 1/512 of a
    // world unit) cannot manufacture a difference. Those are folded into an
    // order-independent signature (xor AND sum -- xor alone cancels duplicate
    // pairs, sum alone is insensitive to some permutations) so a reordering of
    // the array is not mistaken for a content change.
    //
    // Then diff the multiset against the previous frame and report appeared /
    // vanished directly. vanished>0 with a still camera IS the artifact, caught
    // at the last point before the AS build, and [TlasSet.gone] names the mesh
    // and the world position of everything that left so it can be recognised on
    // screen rather than inferred.
    //
    // maskZero / blasNull are the two ways an entry can be present in the array
    // and still be skipped by the ray tracer, so they separate "it left the set"
    // from "it is in the set but disabled".
    //
    // Cost: one 64-bit hash per instance plus a sort of ~938 elements per frame,
    // no allocation after the first frames (the vectors keep their capacity), and
    // one log line. Emitted only when the TLAS is non-trivial, which skips menu
    // and loading frames the same way the project's gameplay predicate does.
    if (RtxOptions::logTlasSet()) {
      // Entries are kept whole, not just as a hash, so a vanished instance can be
      // reported by the mesh it referenced and the world position it stood at --
      // something that can actually be recognised on screen. Sorted by key so the
      // frame-to-frame diff is a linear merge.
      struct TlasEntry {
        uint64_t key;      // hash of (blasRef, quantised translation)
        uint64_t blasRef;
        float x, y, z;
        uint32_t mask;
        uint32_t flags;
        bool operator<(const TlasEntry& o) const { return key < o.key; }
      };

      static livestate::LiveCache<std::vector<TlasEntry>> s_prevSet[Tlas::Count];
      static livestate::LiveCache<std::vector<TlasEntry>> s_curSet;

      const uint32_t fid = m_device->getCurrentFrameId();

      for (int t = 0; t < Tlas::Count; ++t) {
        const auto& insts = m_mergedInstances[t];
        if (insts.size() < 32u && s_prevSet[t].empty()) {
          continue;  // near-empty TLAS: menu / loading, nothing to say
        }

        s_curSet.clear();
        s_curSet.reserve(insts.size());

        uint64_t setXor = 0ull, setSum = 0ull;
        uint32_t maskZero = 0u, blasNull = 0u, flagsOr = 0u;

        for (const VkAccelerationStructureInstanceKHR& inst : insts) {
          // Quantise translation to a whole world unit. 1/16 was used first and
          // is too fine: the measured placement jitter is 1/512 unit per frame
          // with the camera still, so any entry sitting near a bucket boundary
          // flips and reads as vanish+appear. A whole unit is far below anything
          // visible (a player is ~72 units) and 512x the jitter amplitude. The
          // residual is not zero - an entry parked exactly on a boundary still
          // flips - so a handful of paired appear/vanish per frame is noise, not
          // signal. Only an UNPAIRED loss means geometry left the set.
          const float px = inst.transform.matrix[0][3];
          const float py = inst.transform.matrix[1][3];
          const float pz = inst.transform.matrix[2][3];

          struct EntryKey {
            uint64_t blasRef;
            int64_t x, y, z;
          } key = {
            inst.accelerationStructureReference,
            int64_t(std::llround(px)),
            int64_t(std::llround(py)),
            int64_t(std::llround(pz)),
          };

          const uint64_t h = XXH3_64bits(&key, sizeof(key));
          s_curSet.push_back(TlasEntry {
            h, inst.accelerationStructureReference, px, py, pz,
            uint32_t(inst.mask), uint32_t(inst.flags) });

          setXor ^= h;
          setSum += h;

          if (inst.mask == 0u) {
            ++maskZero;
          }
          if (inst.accelerationStructureReference == 0ull) {
            ++blasNull;
          }
          flagsOr |= uint32_t(inst.flags);
        }

        std::sort(s_curSet.begin(), s_curSet.end());

        // Multiset difference against the previous frame. Counting MULTIPLICITY
        // matters: the same mesh placed twice must register as two entries, or
        // losing one of the pair is invisible.
        uint32_t appeared = 0u, vanished = 0u;
        uint32_t goneReported = 0u;
        const std::vector<TlasEntry>& prev = s_prevSet[t];
        const bool haveBaseline = !prev.empty();

        auto reportGone = [&](const TlasEntry& e) {
          if (!haveBaseline || goneReported >= 8u) {
            return;
          }
          ++goneReported;
          Logger::info(str::format(
            "[TlasSet.gone] f=", fid, " type=", t,
            " blasRef=0x", std::hex, e.blasRef, std::dec,
            " pos=(", e.x, ",", e.y, ",", e.z, ")",
            " mask=0x", std::hex, e.mask,
            " flags=0x", e.flags, std::dec));
        };

        {
          size_t i = 0, j = 0;
          while (i < prev.size() && j < s_curSet.size()) {
            if (prev[i].key < s_curSet[j].key) {
              ++vanished;
              reportGone(prev[i]);
              ++i;
            } else if (prev[i].key > s_curSet[j].key) {
              ++appeared;
              ++j;
            } else {
              ++i;
              ++j;
            }
          }
          for (; i < prev.size(); ++i) {
            ++vanished;
            reportGone(prev[i]);
          }
          appeared += uint32_t(s_curSet.size() - j);
        }

        // First frame for this type only establishes the baseline; diffing
        // against an empty set would report the whole scene as appearing.
        if (haveBaseline) {
          Logger::info(str::format(
            "[TlasSet] f=", fid, " type=", t,
            " n=", s_curSet.size(),
            " appeared=", appeared,
            " vanished=", vanished,
            " maskZero=", maskZero,
            " blasNull=", blasNull,
            " flagsOr=0x", std::hex, flagsOr, std::dec,
            " xor=0x", std::hex, setXor,
            " sum=0x", setSum, std::dec));
        }

        s_prevSet[t] = s_curSet;
      }

      // --- PointInstancer region -------------------------------------------
      //
      // The loop above covers m_mergedInstances only, which is 49 of the 938
      // TLAS entries on this map ([SpawnGeomDiag.TLASBuildCount] mergedSize=49
      // slotsForType=889). The other 889 are PointInstancer slots that the GPU
      // culling shader writes straight into m_vkInstanceBuffer, so they are
      // invisible to any hash of the CPU array -- and the OBJ capture already
      // established the flickering geometry is 100% "auto_b", i.e. exactly this
      // population. A TLAS-set probe that cannot see it is aimed at the wrong 5%.
      //
      // No readback is needed to answer "was it submitted": the CPU owns the
      // batch list, its BLAS references and its placements. What the CPU does not
      // own is the per-instance mask the culling shader writes -- so this measures
      // SUBMISSION, and the two outcomes are both decisive:
      //   a batch vanishing here  -> a whole group of objects stopped being
      //                              submitted, which is the reported symptom
      //                              ("groups of objects") at its source.
      //   the set stable while geometry is missing on screen -> submission is
      //                              complete and the loss is downstream: the
      //                              culling shader's mask, the BLAS the entry
      //                              points at, or traversal.
      //
      // Hashed per BATCH, not per instance, because the batch is the allocation
      // unit and therefore the unit that disappears together. Placements are
      // folded in (order-independently, quantised) so a batch that survives but
      // gets re-placed is not silently counted as unchanged.
      {
        struct PiEntry {
          uint64_t key;
          uint64_t placeFold;   // NOT part of key - see PiKey below
          uint64_t blasRef;
          float x, y, z;
          uint32_t instanceCount;
          uint32_t mask;
          bool operator<(const PiEntry& o) const { return key < o.key; }
        };

        static livestate::LiveCache<std::vector<PiEntry>> s_prevPi;
        static livestate::LiveCache<std::vector<PiEntry>> s_curPi;

        s_curPi.clear();
        s_curPi.reserve(m_pointInstancerBatches.size());

        uint64_t piXor = 0ull, piSum = 0ull;
        uint32_t piTotalInst = 0u, piMaskZero = 0u, piBlasNull = 0u, piNoXforms = 0u;

        for (const PointInstancerBatch& b : m_pointInstancerBatches) {
          const float ox = b.objectToWorld[3][0];
          const float oy = b.objectToWorld[3][1];
          const float oz = b.objectToWorld[3][2];

          // Order-independent fold of the batch's placements, quantised to
          // 1/16 unit like the merged path.
          uint64_t placeFold = 0ull;
          if (b.transforms != nullptr) {
            const size_t nXf = std::min<size_t>(b.transforms->size(), b.instanceCount);
            for (size_t k = 0; k < nXf; ++k) {
              const Matrix4& xf = (*b.transforms)[k];
              const int64_t q[3] = {
                int64_t(std::llround(xf[3][0] * 16.0f)),
                int64_t(std::llround(xf[3][1] * 16.0f)),
                int64_t(std::llround(xf[3][2] * 16.0f)),
              };
              placeFold ^= XXH3_64bits(q, sizeof(q));
            }
          } else {
            ++piNoXforms;
          }

          // IDENTITY DELIBERATELY EXCLUDES THE PLACEMENTS. The first version of
          // this probe folded them in and reported 93.6% of frames losing
          // batches -- entirely fabricated. [PIWatch] measured these placements
          // jittering by 1/512 world unit EVERY frame with the camera still, and
          // an xor-fold over a batch's instances flips if any ONE of them
          // straddles a quantisation bucket, so the 81-instance batches
          // "vanished" 639 times while their BLAS, o2w and instance count never
          // moved. No bucket size fixes that: the fold is the wrong shape for
          // identity. Presence is the question here; sub-unit jitter is not part
          // of it, and it is already measured by [PIWatch] placementMax.
          //
          // placeFold is still COMPUTED, and compared below only between entries
          // that already matched on identity, so placement movement is reported
          // as its own column instead of corrupting appeared/vanished.
          struct PiKey {
            uint64_t blasRef;
            int64_t ox, oy, oz;
            uint32_t instanceCount;
            uint32_t tlasType;
          } key = {
            b.blasReference,
            int64_t(std::llround(ox)),
            int64_t(std::llround(oy)),
            int64_t(std::llround(oz)),
            b.instanceCount, b.tlasType,
          };

          const uint64_t h = XXH3_64bits(&key, sizeof(key));
          s_curPi.push_back(PiEntry {
            h, placeFold, b.blasReference, ox, oy, oz, b.instanceCount, b.instanceMask });

          piXor ^= h;
          piSum += h;
          piTotalInst += b.instanceCount;
          if (b.instanceMask == 0u) {
            ++piMaskZero;
          }
          if (b.blasReference == 0ull) {
            ++piBlasNull;
          }
        }

        std::sort(s_curPi.begin(), s_curPi.end());

        uint32_t piAppeared = 0u, piVanished = 0u, piGoneReported = 0u;
        const bool piBaseline = !s_prevPi.empty();

        auto reportPiGone = [&](const PiEntry& e) {
          if (!piBaseline || piGoneReported >= 8u) {
            return;
          }
          ++piGoneReported;
          Logger::info(str::format(
            "[TlasSet.piGone] f=", fid,
            " blasRef=0x", std::hex, e.blasRef, std::dec,
            " o2wT=(", e.x, ",", e.y, ",", e.z, ")",
            " instances=", e.instanceCount,
            " mask=0x", std::hex, e.mask, std::dec));
        };

        uint32_t piPlaceChg = 0u;
        {
          size_t i = 0, j = 0;
          while (i < s_prevPi.size() && j < s_curPi.size()) {
            if (s_prevPi[i].key < s_curPi[j].key) {
              ++piVanished;
              reportPiGone(s_prevPi[i]);
              ++i;
            } else if (s_prevPi[i].key > s_curPi[j].key) {
              ++piAppeared;
              ++j;
            } else {
              // Same batch both frames: placement movement is reported here,
              // where it cannot be confused with the batch leaving the TLAS.
              if (s_prevPi[i].placeFold != s_curPi[j].placeFold) {
                ++piPlaceChg;
              }
              ++i;
              ++j;
            }
          }
          for (; i < s_prevPi.size(); ++i) {
            ++piVanished;
            reportPiGone(s_prevPi[i]);
          }
          piAppeared += uint32_t(s_curPi.size() - j);
        }

        if (piBaseline) {
          Logger::info(str::format(
            "[TlasSet.pi] f=", fid,
            " batches=", s_curPi.size(),
            " totalInst=", piTotalInst,
            " appeared=", piAppeared,
            " vanished=", piVanished,
            " placeChg=", piPlaceChg,
            " maskZero=", piMaskZero,
            " blasNull=", piBlasNull,
            " noXforms=", piNoXforms,
            " xor=0x", std::hex, piXor,
            " sum=0x", piSum, std::dec));
        }

        s_prevPi = s_curPi;
      }
    }
    markAcc(acc_tlasSet);

    // NV-DXVK [InstUpProbe]: harvest the ring slot this frame is about to
    // recycle (its GPU snapshot executed ~4 frames ago), then stage this
    // frame's exact upload bytes into it. buildTlas records the matching GPU
    // copy later this frame. See g_instUpProbe above / the option comment.
    if (RtxOptions::debugInstanceUploadProbe()) {
      constexpr uint32_t kInstSize = uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
      const uint32_t frameId = uint32_t(m_device->getCurrentFrameId());
      InstUpProbeSlot& slot = g_instUpProbe[frameId % kInstUpProbeRing];

      // 1) Compare the previous occupant: CPU truth vs what the TLAS build saw.
      if (slot.cpuValid && slot.gpuRecorded && slot.staging.ptr() != nullptr && !slot.cpuBytes.empty()) {
        const uint8_t* gpu = reinterpret_cast<const uint8_t*>(slot.staging->mapPtr(0));
        if (gpu != nullptr) {
          static uint32_t s_okStreak = 0;
          static uint32_t s_heartbeat = 0;
          const size_t total = slot.cpuBytes.size();
          if (std::memcmp(gpu, slot.cpuBytes.data(), total) == 0) {
            ++s_okStreak;
            if ((s_heartbeat++ % 10u) == 0u) {
              Logger::info(str::format(
                "[InstUpProbe] f=", slot.frameId, " cmp=OK bytes=", total,
                " merged=[", slot.mergedCount[0], ",", slot.mergedCount[1], ",", slot.mergedCount[2], "]",
                " trunc=", slot.truncated,
                " okStreak=", s_okStreak));
            }
          } else {
            // Divergence: the build consumed bytes that are not what the CPU
            // staged this frame. Dump enough to identify WHAT the garbage is
            // (stale prior frame? zeroes? other object's entry?) and WHERE
            // (contiguous range = single late/partial copy).
            s_okStreak = 0;
            size_t badBytes = 0;
            size_t firstBadOff = size_t(-1);
            for (size_t i = 0; i < total; ++i) {
              if (gpu[i] != slot.cpuBytes[i]) {
                if (firstBadOff == size_t(-1)) {
                  firstBadOff = i;
                }
                ++badBytes;
              }
            }
            Logger::warn(str::format(
              "[InstUpProbe] f=", slot.frameId, " cmp=MISMATCH badBytes=", badBytes,
              " firstBadOff=", firstBadOff,
              " totalBytes=", total,
              " merged=[", slot.mergedCount[0], ",", slot.mergedCount[1], ",", slot.mergedCount[2], "]",
              " trunc=", slot.truncated));
            for (int t = 0; t < Tlas::Count; ++t) {
              const uint32_t n = slot.mergedCount[t];
              uint32_t badInst = 0;
              uint32_t firstInst = UINT32_MAX;
              uint32_t lastInst = 0;
              uint32_t logged = 0;
              for (uint32_t e = 0; e < n; ++e) {
                const uint8_t* c = slot.cpuBytes.data() + slot.packedByteOff[t] + e * kInstSize;
                const uint8_t* g = gpu + slot.packedByteOff[t] + e * kInstSize;
                if (std::memcmp(c, g, kInstSize) == 0) {
                  continue;
                }
                ++badInst;
                if (firstInst == UINT32_MAX) {
                  firstInst = e;
                }
                lastInst = e;
                if (logged < 8u) {
                  ++logged;
                  float cT[12], gT[12];
                  std::memcpy(cT, c, sizeof(cT));
                  std::memcpy(gT, g, sizeof(gT));
                  uint32_t cIdx, gIdx;
                  uint64_t cRef, gRef;
                  std::memcpy(&cIdx, c + 48, 4);
                  std::memcpy(&gIdx, g + 48, 4);
                  std::memcpy(&cRef, c + 56, 8);
                  std::memcpy(&gRef, g + 56, 8);
                  Logger::warn(str::format(
                    "[InstUpProbe.bad] f=", slot.frameId, " type=", t, " inst=", e,
                    " cpuSurf=", (cIdx & 0x00FFFFFFu), " gpuSurf=", (gIdx & 0x00FFFFFFu),
                    " cpuMask=0x", std::hex, (cIdx >> 24), " gpuMask=0x", (gIdx >> 24),
                    " cpuBlas=0x", cRef, " gpuBlas=0x", gRef, std::dec,
                    " cpuT=(", cT[3], ",", cT[7], ",", cT[11], ")",
                    " gpuT=(", gT[3], ",", gT[7], ",", gT[11], ")"));
                }
              }
              if (badInst > 0) {
                Logger::warn(str::format(
                  "[InstUpProbe.badsum] f=", slot.frameId, " type=", t,
                  " badInst=", badInst, "/", n,
                  " first=", firstInst, " last=", lastInst,
                  " contiguous=", ((lastInst - firstInst + 1u) == badInst ? 1 : 0)));
              }
            }
          }

          // NV-DXVK [InstUpProbe.pi]: the PI slot regions — where the dropout
          // VS actually lives. GPU-written by the culling shader, so no CPU
          // truth exists; validate structurally and diff against the previous
          // harvested frame (camera-still scenes should be near-identical
          // frame to frame — a dropout frame should show a wave of zeroed or
          // rewritten slots). One line per frame, joinable against
          // [ResolveCensus] dropout frames.
          {
            uint32_t piSlots = 0;
            for (int t = 0; t < Tlas::Count; ++t) {
              piSlots += slot.piCount[t];
            }
            if (piSlots > 0) {
              const uint32_t piBase = uint32_t(slot.cpuBytes.size());
              const bool prevOk = (g_instUpProbePrevPiFrame + 1u == slot.frameId)
                               && !g_instUpProbePrevPi.empty();
              uint32_t maskLive = 0, maskZero = 0, blasRef0 = 0, nonFinite = 0;
              std::unordered_map<uint32_t, std::array<float, 3>> cur;
              cur.reserve(piSlots);
              for (uint32_t off = 0; off + kInstSize <= slot.piBytes; off += kInstSize) {
                const uint8_t* pI = gpu + piBase + off;
                uint32_t idxMask;
                uint64_t bRef;
                std::memcpy(&idxMask, pI + 48, 4);
                std::memcpy(&bRef, pI + 56, 8);
                const uint32_t mask = idxMask >> 24;
                if (mask == 0) {
                  ++maskZero;
                  continue;
                }
                ++maskLive;
                if (bRef == 0) {
                  ++blasRef0;
                }
                float tr[12];
                std::memcpy(tr, pI, sizeof(tr));
                for (int v = 0; v < 12; ++v) {
                  if (!std::isfinite(tr[v])) {
                    ++nonFinite;
                    break;
                  }
                }
                // Row-major 3x4: translation is elements 3, 7, 11.
                cur.emplace(idxMask & 0x00FFFFFFu,
                            std::array<float, 3> { tr[3], tr[7], tr[11] });
              }
              // Order-independent diff vs previous frame: which surfaces
              // vanished from the region, which appeared, which moved.
              uint32_t removed = 0, added = 0, moved = 0;
              float maxMove = 0.f;
              uint32_t rmSample[6];
              uint32_t rmSampleN = 0;
              if (prevOk) {
                for (const auto& kv : g_instUpProbePrevPi) {
                  const auto it = cur.find(kv.first);
                  if (it == cur.end()) {
                    ++removed;
                    if (rmSampleN < 6u) {
                      rmSample[rmSampleN++] = kv.first;
                    }
                    continue;
                  }
                  const float dx = it->second[0] - kv.second[0];
                  const float dy = it->second[1] - kv.second[1];
                  const float dz = it->second[2] - kv.second[2];
                  const float d2 = dx * dx + dy * dy + dz * dz;
                  if (d2 > 0.25f) {  // > 0.5 units — real motion, not jitter
                    ++moved;
                    if (d2 > maxMove) {
                      maxMove = d2;
                    }
                  }
                }
                for (const auto& kv : cur) {
                  if (g_instUpProbePrevPi.find(kv.first) == g_instUpProbePrevPi.end()) {
                    ++added;
                  }
                }
              }
              std::string rmStr;
              for (uint32_t r = 0; r < rmSampleN; ++r) {
                rmStr += (r ? "," : "");
                rmStr += std::to_string(rmSample[r]);
              }
              Logger::info(str::format(
                "[InstUpProbe.pi] f=", slot.frameId, " piSlots=", piSlots,
                " maskLive=", maskLive, " maskZero=", maskZero,
                " blasRef0=", blasRef0, " nonFinite=", nonFinite,
                " uniqSurf=", cur.size(),
                " removed=", removed, " added=", added,
                " moved=", moved, " maxMove=", std::sqrt(maxMove),
                " rmSurf=[", rmStr, "]",
                " prevGap=", (prevOk ? 0 : 1)));
              g_instUpProbePrevPi = std::move(cur);
              g_instUpProbePrevPiFrame = slot.frameId;
            }
          }
        }
        slot.cpuValid = false;
        slot.gpuRecorded = false;
      }

      // 2) Stage this frame's CPU truth. Skip menu/loading frames (few
      // instances, no flicker) so heartbeats reflect gameplay only.
      uint32_t totalInst = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        totalInst += uint32_t(m_mergedInstances[t].size());
      }
      if (totalInst >= 50u && m_vkInstanceBuffer != nullptr) {
        slot.truncated = 0;
        uint32_t capLeft = kInstUpProbeMaxInstances;
        uint32_t regionOff = 0;
        uint32_t packedOff = 0;
        for (int t = 0; t < Tlas::Count; ++t) {
          const uint32_t want = uint32_t(m_mergedInstances[t].size());
          const uint32_t take = std::min(want, capLeft);
          slot.truncated += want - take;
          capLeft -= take;
          slot.mergedCount[t] = take;
          slot.regionByteOff[t] = regionOff;
          slot.packedByteOff[t] = packedOff;
          packedOff += take * kInstSize;
          // Mirror the upload loop's offset math exactly: each type's region
          // is [merged instances][PI slots].
          regionOff += (want + m_pointInstancerSlotsPerType[t]) * kInstSize;
        }
        // PI slot regions: layout only (content is GPU-written later this
        // frame by the culling shader; buildTlas snapshots it post-culling).
        uint32_t piPacked = packedOff;
        for (int t = 0; t < Tlas::Count; ++t) {
          const uint32_t want = m_pointInstancerSlotsPerType[t];
          const uint32_t take = std::min(want, capLeft);
          slot.truncated += want - take;
          capLeft -= take;
          slot.piCount[t] = take;
          slot.piRegionByteOff[t] = slot.regionByteOff[t]
            + uint32_t(m_mergedInstances[t].size()) * kInstSize;
          slot.piPackedByteOff[t] = piPacked;
          piPacked += take * kInstSize;
        }
        slot.piBytes = piPacked - packedOff;
        slot.cpuBytes.resize(packedOff);
        for (int t = 0; t < Tlas::Count; ++t) {
          if (slot.mergedCount[t] > 0) {
            std::memcpy(slot.cpuBytes.data() + slot.packedByteOff[t],
                        m_mergedInstances[t].data(),
                        size_t(slot.mergedCount[t]) * kInstSize);
          }
        }
        slot.frameId = frameId;
        slot.cpuValid = true;
        slot.gpuRecorded = false;
      }
    }

    markAcc(acc_instProbe);

    // Vk billboard buffer
    if (numActiveBillboards) {
      info.size = align(numActiveBillboards * sizeof(MemoryBillboard), kBufferAlignment);
      if (info.size > 0 && (m_billboardsBuffer == nullptr || info.size > m_billboardsBuffer->info().size)) {
        m_billboardsBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Billboards Buffer");
      }

      // Write billboard data
      ctx->writeToBuffer(m_billboardsBuffer, 0, numActiveBillboards * sizeof(MemoryBillboard), memoryBillboards.data());
    }
    markAcc(acc_tail);

    // NV-DXVK [Perf.Accel]: same gate and same frame throttle as [Perf.PrepScene]
    // (rtx.logPrepSceneSplit, fid%10==5) so both lines describe the same frame and
    // these buckets can be checked against that line's `accel` directly.
    //
    // tlasSet and instProbe are the two diagnostic buckets. `instances` is here so
    // a bucket that scales with scene size is distinguishable from one that does
    // not -- a fixed cost and an O(n) cost look identical in a single sample.
    if (RtxOptions::logPrepSceneSplit() && (m_device->getCurrentFrameId() % 10u) == 5u) {
      uint32_t mergedTotal = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        mergedTotal += uint32_t(m_mergedInstances[t].size());
      }
      Logger::warn(str::format("[Perf.Accel] frame=", m_device->getCurrentFrameId(),
        " isect=", acc_isect, " billboard=", acc_billboard, " size=", acc_size,
        " alloc=", acc_alloc, " upload=", acc_upload,
        " tlasSet=", acc_tlasSet, " instProbe=", acc_instProbe, " tail=", acc_tail,
        " | instances=", mergedTotal,
        " tlasSetOn=", (RtxOptions::logTlasSet() ? 1 : 0),
        " instProbeOn=", (RtxOptions::debugInstanceUploadProbe() ? 1 : 0)));
    }
  }

  void AccelManager::dispatchPointInstancerCulling(Rc<DxvkContext> ctx, const CameraManager& cameraManager) {
    if (m_pointInstancerBatches.empty() || m_vkInstanceBuffer == nullptr) {
      return;
    }

    // Compute the byte offset for each TLAS type within m_vkInstanceBuffer.
    // Layout per type: [normal instances][PointInstancer instances]
    size_t typeBaseOffset[Tlas::Count] = {};
    for (size_t n = 1; n < Tlas::Count; ++n) {
      typeBaseOffset[n] = typeBaseOffset[n - 1]
                        + (m_mergedInstances[n - 1].size() + m_pointInstancerSlotsPerType[n - 1])
                        * sizeof(VkAccelerationStructureInstanceKHR);
    }

    // Resolve each batch's instanceBufferByteOffset.
    // PointInstancer slots sit after the normal instances within each type's region.
    // NV-DXVK [SceneCull] slice 9: and its verdict slots, which follow the CPU
    // entries' in the scene cull's verdict buffer (SceneCullPass::dispatch
    // sized it for exactly these batches).
    uint32_t cullVerdictNext = m_sceneCull.used() ? m_sceneCull.entryCount() : 0u;
    for (auto& batch : m_pointInstancerBatches) {
      batch.instanceBufferByteOffset = static_cast<uint32_t>(
        typeBaseOffset[batch.tlasType]
        + m_mergedInstances[batch.tlasType].size() * sizeof(VkAccelerationStructureInstanceKHR)
        + batch.firstIndexInType * sizeof(VkAccelerationStructureInstanceKHR));
      batch.cullVerdictBase = cullVerdictNext;
      cullVerdictNext += batch.instanceCount;

      // Match the CPU template even when a cached batch outlives its transform history
      if (const RtInstance* templateOwner = m_reorderedSurfaces[batch.baseSurfaceIndex]) {
        batch.prevObjectToWorld = templateOwner->surface.prevObjectToWorld;
      }
    }

    // ========================================================================
    // NV-DXVK [PIWatch] — EVERY-FRAME, CHANGE-ONLY point-instancer batch watch.
    // ========================================================================
    // WHY THIS EXISTS. The [SpawnGeomDiag.PI*] dumps below sample one frame in
    // N. A 2026-07-31 run produced 5054 inventory lines that were 100% uniform
    // — every field identical on every sampled frame — and that result cannot
    // be trusted, because the sampling stride was 30 and 30 is EVEN. Anything
    // with period 2, 3, 5, 6, 10 or 15 is observed at exactly the same phase
    // every time, and the pooled-BLAS rotation this is aimed at is described
    // as a strict 2-frame ping-pong. Perfect uniformity is what phase-locked
    // aliasing produces, so a periodic dump can never clear this artifact no
    // matter how many lines it emits.
    //
    // So this runs EVERY frame. Per-batch output is change-only, which is what
    // makes that affordable: the steady-state cost is one hash-map probe per
    // batch (~86/frame) and no I/O at all. The one-line [PIWatch] summary IS
    // emitted every frame on purpose — batches= and totalInst= form a raw
    // per-frame timeline, and a 2-frame oscillation is visible in that column
    // directly. Do not put a throttle on it; a throttle is how the last run
    // ended up unreadable.
    //
    // The artifact is "groups of objects flicker with the camera dead still".
    // A PI batch IS a group, so whatever produces the flicker has to show up
    // here as one of:
    //   [PIWatch.change]   a live batch's BLAS binding, geometry addresses,
    //                      surface slot or buffer offset changed between two
    //                      consecutive frames. The changed fields are printed
    //                      old->new, so the failing field is named outright.
    //   [PIWatch.vanish]   the batch stopped being submitted — its reserved
    //                      TLAS slots keep whatever was in them. This is the
    //                      most direct "group of objects disappears" mechanism
    //                      there is.
    //   [PIWatch.appear]   it came back.
    //   [PIWatch.MISMATCH] the live BLAS at blasReference was NOT built from
    //                      this batch's geometry (see geoMatch below).
    // If a full run is silent on all four with the flicker plainly on screen,
    // then the batch descriptors are genuinely stable and the fault is on the
    // GPU side of the dispatch — the culling shader's per-instance decisions —
    // which is a different instrument and a real elimination.
    //
    // geoMatch is the check the old primMatch was trying to be. primMatch
    // compared PooledBlas::primitiveCounts, which is only ever populated on
    // the merged-bucket path (:2261) — PI batches use dynamicBlas, so it was
    // empty and livePrim always read 0, making primMatch=0 on 100% of lines
    // regardless of health. geoMatch instead compares the vertex-buffer DEVICE
    // ADDRESS the live BLAS records in its own buildInfo against the address
    // this batch was built from, captured by value at addPointInstancerBlas.
    // Those are the same expression (:390 / :428), so they must be equal
    // unless the batch really is pointing at another mesh's BLAS.
    if (RtxOptions::logGeomDiag()) {
      const uint32_t curFrame = m_device->getCurrentFrameId();

      struct PIWatchState {
        uint64_t    blasRef;
        uint64_t    liveVtxAddr;
        uint64_t    liveIdxAddr;
        uint64_t    srcVtxAddr;
        const void* blasObj;
        uint32_t    liveMaxVtx;
        uint32_t    liveVStride;
        uint32_t    geomCount;
        uint32_t    srcVtx;
        uint32_t    baseSurf;
        uint32_t    count;
        uint32_t    byteOff;
        uint32_t    firstIdx;
        uint32_t    tlasType;
        uint32_t    mask;
        uint32_t    sbt;
        uint32_t    customIdx;
        uint32_t    frameLastTouched;
        uint32_t    asLive;
        uint32_t    hasLiveGeom;
        float       o2wX, o2wY, o2wZ;
        // Halves of the rejected content key, watched rather than keyed on.
        uint64_t    geoHash;
        uint64_t    xformSum;
        float       x0, y0, z0;      // translation of instance transform [0]
        // The source transform vector itself. Separates the two ways xformSum
        // can move: pointer STABLE + contents changing = the asset's
        // instancesToObject vector is being mutated in place; pointer CHANGING
        // = a fresh vector is built per frame. Different bugs, different fix
        // sites, and nothing else in the batch distinguishes them.
        const void* xformPtr;
        uint32_t    lastFrame;
      };

      static livestate::LiveCache<std::unordered_map<uint64_t, PIWatchState>> s_piWatch;
      static uint32_t s_piWatchLastRun  = 0;
      // SEPARATE budgets per event class, not one shared pool. In the 18:28
      // run a bad key produced 86 appears + 86 vanishes every frame, which ate
      // the entire shared 20k cap in ~115 frames and left only 137 change
      // lines — the change lines being the ones actually worth reading. A
      // storm in the noisiest class must not be able to starve the others.
      static uint32_t s_piWatchChangeLines   = 0;
      static uint32_t s_piWatchLifeLines     = 0;   // appear + vanish
      static uint32_t s_piWatchMismatchLines = 0;
      constexpr uint32_t kPiWatchChangeCap   = 20000u;
      constexpr uint32_t kPiWatchLifeCap     = 4000u;
      constexpr uint32_t kPiWatchMismatchCap = 4000u;

      // KEY: (vsHash, srcPrim, srcVtx, objectToWorld translation bits).
      //
      // Third attempt, and the reasoning for each rejection matters more than
      // the key itself:
      //  1. (vs, srcPrim, srcVtx) + ORDINAL — the ordinal came from position
      //     in m_pointInstancerBatches, so a reorder of that list (the very
      //     effect being measured) could hand a key to a different physical
      //     batch. Bounded (84 of 86 batches had a unique tuple) but an
      //     identity the measured effect can corrupt is not an identity.
      //  2. batch.debugBatchKey — content hash, ordering-independent, looked
      //     ideal. MEASURED 18:28: appeared=86 vanished=86 on EVERY frame
      //     while batches=86 and totalInst=889 never moved. The key itself
      //     changes per frame, so nothing ever matched and the real change
      //     data was crowded out. Rejected on evidence.
      //  3. this one. objectToWorld never appeared in ANY of the 18606 change
      //     events of the 17:51 run, so its translation is stable in practice
      //     and distinguishes duplicate meshes placed at different points —
      //     which is exactly what the ordinal was failing to do. Exact float
      //     bits, no quantisation, because the measurement says it does not
      //     drift.
      //
      // The components of attempt 2 are now WATCHED instead (geoHash,
      // xformSum), so this run reports which half of that hash was moving
      // rather than silently failing to match on it.
      //
      // Keys are unique within a frame for free: the dedup in
      // addPointInstancerBlas drops any batch whose content key already
      // appeared this frame, so duplicates never reach m_pointInstancerBatches.
      // KEY COLLISIONS. The 18:47 run reported batches=100 but tracked=94, so
      // 6 batches shared a key with another: same mesh, same objectToWorld,
      // different per-instance transform sets. Two batches ping-ponging
      // through one map slot fabricate exactly the signal being investigated —
      // large x0/y0/z0 jumps — and 6/100 is uncomfortably close to the 5% of
      // x0 deltas that exceeded 1.0 in that run. So collided batches are now
      // detected, counted, and EXCLUDED from change processing rather than
      // silently overwriting each other. The first batch to claim a key keeps
      // it; the rest are reported as [PIWatch.keycollide] and skipped.
      static std::unordered_set<uint64_t> s_piWatchSeen;
      s_piWatchSeen.clear();

      uint32_t nChanged = 0, nAppeared = 0, nVanished = 0, nMismatch = 0;
      // Per-frame aggregates. Counted for EVERY batch regardless of whether a
      // detail line was printed, so the summary stays complete after the
      // detail caps bite — the detail lines are a sample, these are not.
      uint32_t nCollide = 0, nXformSumChanged = 0, nGeoHashChanged = 0, nPlacementChanged = 0;
      float    maxPlacementDelta = 0.f;

      for (const auto& b : m_pointInstancerBatches) {
        // Computed once in addPointInstancerBlas so the readback-side
        // [PIGpuWatch] keys on exactly the same identity as this watch.
        const uint64_t key = b.debugStableKey;

        // First batch to claim a key owns it; any later batch with the same
        // key this frame is a collision and is skipped entirely, so it can
        // neither report a change nor overwrite the owner's state.
        if (!s_piWatchSeen.insert(key).second) {
          ++nCollide;
          if (s_piWatchLifeLines++ < kPiWatchLifeCap) {
            Logger::info(str::format(
              "[PIWatch.keycollide] f=", curFrame,
              " key=0x", std::hex, key, std::dec,
              " vs=0x", std::hex, b.debugVsHash, std::dec,
              " srcPrim=", b.debugSourcePrimCount,
              " srcVtx=", b.debugSourceVertexCount,
              " count=", b.instanceCount,
              " baseSurf=", b.baseSurfaceIndex,
              " o2wT=(", b.objectToWorld[3][0], ",",
                         b.objectToWorld[3][1], ",",
                         b.objectToWorld[3][2], ")"));
          }
          continue;
        }

        PIWatchState c {};
        c.blasRef    = b.blasReference;
        c.srcVtxAddr = b.debugSrcVtxAddr;
        c.srcVtx     = b.debugSourceVertexCount;
        c.baseSurf   = b.baseSurfaceIndex;
        c.count      = b.instanceCount;
        c.byteOff    = b.instanceBufferByteOffset;
        c.firstIdx   = b.firstIndexInType;
        c.tlasType   = b.tlasType;
        c.mask       = b.instanceMask;
        c.sbt        = b.sbtOffsetAndFlags;
        c.customIdx  = b.customIndexFlags;
        c.o2wX       = b.objectToWorld[3][0];
        c.o2wY       = b.objectToWorld[3][1];
        c.o2wZ       = b.objectToWorld[3][2];
        c.blasObj    = b.debugBlasRef.ptr();
        c.geoHash    = b.debugGeoHash;
        c.xformSum   = b.debugXformSum;
        c.x0         = b.debugFirstXform[0];
        c.y0         = b.debugFirstXform[1];
        c.z0         = b.debugFirstXform[2];
        c.xformPtr   = static_cast<const void*>(b.transforms.get());
        c.lastFrame  = curFrame;

        if (b.debugBlasRef != nullptr) {
          c.asLive           = (b.debugBlasRef->accelStructure != nullptr) ? 1u : 0u;
          c.frameLastTouched = b.debugBlasRef->frameLastTouched;

          const auto& binfo = b.debugBlasRef->buildInfo;
          c.geomCount = binfo.geometryCount;
          if (binfo.geometryCount > 0 && binfo.pGeometries != nullptr) {
            const auto& tri  = binfo.pGeometries[0].geometry.triangles;
            c.hasLiveGeom = 1u;
            c.liveVtxAddr = tri.vertexData.deviceAddress;
            c.liveIdxAddr = tri.indexData.deviceAddress;
            c.liveMaxVtx  = tri.maxVertex;
            c.liveVStride = uint32_t(tri.vertexStride);
          }
        }

        // The two content checks. Only meaningful once the live BLAS's
        // geometry description is actually readable.
        if (c.hasLiveGeom) {
          const bool geoMatch = (c.liveVtxAddr == c.srcVtxAddr);
          const bool vtxMatch = (c.liveMaxVtx + 1u == c.srcVtx);
          if (!geoMatch || !vtxMatch) {
            ++nMismatch;
            if (s_piWatchMismatchLines++ < kPiWatchMismatchCap) {
              Logger::info(str::format(
                "[PIWatch.MISMATCH] f=", curFrame,
                " key=0x", std::hex, key, std::dec,
                " vs=0x", std::hex, b.debugVsHash, std::dec,
                " geoMatch=", (geoMatch ? 1 : 0),
                " vtxMatch=", (vtxMatch ? 1 : 0),
                " srcVtxAddr=0x", std::hex, c.srcVtxAddr,
                " liveVtxAddr=0x", c.liveVtxAddr,
                // Index addresses are informational only: a non-indexed source
                // gives the BLAS indexData=0 while the capture still holds the
                // buffer's address, so a difference here is not by itself a
                // fault. Printed because when geoMatch DOES fire, knowing
                // whether the index buffer moved with the vertex buffer says
                // whether the batch got a whole different mesh or just a
                // re-pointed vertex range.
                " srcIdxAddr=0x", b.debugSrcIdxAddr,
                " liveIdxAddr=0x", c.liveIdxAddr, std::dec,
                " srcVtx=", c.srcVtx,
                " liveMaxVtx=", c.liveMaxVtx,
                " srcStride=", b.debugSrcVertexStride,
                " liveVStride=", c.liveVStride,
                " blasRef=0x", std::hex, c.blasRef, std::dec,
                " capturedAtFrame=", b.debugCaptureFrame,
                " count=", c.count,
                " baseSurf=", c.baseSurf));
            }
          }
        }

        auto it = s_piWatch.find(key);
        if (it == s_piWatch.end()) {
          ++nAppeared;
          // Startup churn is expected and uninteresting; only report a batch
          // appearing once the watch has a previous frame to compare against.
          if (s_piWatchLastRun != 0 && s_piWatchLifeLines++ < kPiWatchLifeCap) {
            Logger::info(str::format(
              "[PIWatch.appear] f=", curFrame,
              " key=0x", std::hex, key, std::dec,
              " vs=0x", std::hex, b.debugVsHash, std::dec,
              " srcPrim=", b.debugSourcePrimCount,
              " srcVtx=", c.srcVtx,
              " count=", c.count,
              " baseSurf=", c.baseSurf,
              " blasRef=0x", std::hex, c.blasRef, std::dec));
          }
          s_piWatch.emplace(key, c);
          continue;
        }

        PIWatchState& p = it->second;

        std::string diff;
        auto cmpU64 = [&diff](const char* name, uint64_t o, uint64_t n) {
          if (o != n)
            diff += str::format(" ", name, ":0x", std::hex, o, "->0x", n, std::dec);
        };
        auto cmpU32 = [&diff](const char* name, uint32_t o, uint32_t n) {
          if (o != n)
            diff += str::format(" ", name, ":", o, "->", n);
        };
        auto cmpPtr = [&diff](const char* name, const void* o, const void* n) {
          if (o != n)
            diff += str::format(" ", name, ":0x", std::hex, uint64_t(o), "->0x", uint64_t(n), std::dec);
        };
        auto cmpF = [&diff](const char* name, float o, float n) {
          if (o != n)
            diff += str::format(" ", name, ":", o, "->", n);
        };

        // Ordered most-diagnostic first, so the head of the line is the answer.
        cmpU64("blasRef",     p.blasRef,     c.blasRef);
        cmpU64("liveVtxAddr", p.liveVtxAddr, c.liveVtxAddr);
        cmpU64("liveIdxAddr", p.liveIdxAddr, c.liveIdxAddr);
        cmpU64("srcVtxAddr",  p.srcVtxAddr,  c.srcVtxAddr);
        cmpPtr("blasObj",     p.blasObj,     c.blasObj);
        cmpU32("liveMaxVtx",  p.liveMaxVtx,  c.liveMaxVtx);
        cmpU32("liveVStride", p.liveVStride, c.liveVStride);
        cmpU32("geomCount",   p.geomCount,   c.geomCount);
        cmpU32("hasLiveGeom", p.hasLiveGeom, c.hasLiveGeom);
        cmpU32("asLive",      p.asLive,      c.asLive);
        cmpU32("baseSurf",    p.baseSurf,    c.baseSurf);
        cmpU32("count",       p.count,       c.count);
        cmpU32("byteOff",     p.byteOff,     c.byteOff);
        cmpU32("firstIdx",    p.firstIdx,    c.firstIdx);
        cmpU32("tlasType",    p.tlasType,    c.tlasType);
        cmpU32("mask",        p.mask,        c.mask);
        cmpU32("sbt",         p.sbt,         c.sbt);
        cmpU32("customIdx",   p.customIdx,   c.customIdx);
        cmpF  ("o2wX",        p.o2wX,        c.o2wX);
        cmpF  ("o2wY",        p.o2wY,        c.o2wY);
        cmpF  ("o2wZ",        p.o2wZ,        c.o2wZ);
        // The two halves of the rejected content key. Exactly one of these
        // must be moving every frame — the 18:28 run proved their combination
        // does. geoHash moving means the source vertex data is being re-hashed
        // differently frame to frame; xformSum moving means the per-instance
        // PLACEMENTS are changing, which would be a direct visual mechanism
        // rather than a bookkeeping one. x0/y0/z0 show whether that is small
        // jitter or a wholesale move.
        cmpU64("geoHash",     p.geoHash,     c.geoHash);
        cmpU64("xformSum",    p.xformSum,    c.xformSum);
        cmpPtr("xformPtr",    p.xformPtr,    c.xformPtr);
        cmpF  ("x0",          p.x0,          c.x0);
        cmpF  ("y0",          p.y0,          c.y0);
        cmpF  ("z0",          p.z0,          c.z0);

        // Uncapped aggregates — counted for every batch whether or not the
        // detail line below survives the cap.
        if (p.xformSum != c.xformSum) ++nXformSumChanged;
        if (p.geoHash  != c.geoHash)  ++nGeoHashChanged;
        if (p.x0 != c.x0 || p.y0 != c.y0 || p.z0 != c.z0) {
          ++nPlacementChanged;
          const float dx = std::fabs(c.x0 - p.x0);
          const float dy = std::fabs(c.y0 - p.y0);
          const float dz = std::fabs(c.z0 - p.z0);
          maxPlacementDelta = std::max(maxPlacementDelta, std::max(dx, std::max(dy, dz)));
        }
        // frameLastTouched advancing every frame is NORMAL (the BLAS is in use);
        // it is only worth printing when it STOPS advancing, i.e. the batch is
        // pointing at a BLAS that nothing refreshed this frame.
        if (c.frameLastTouched != curFrame)
          diff += str::format(" STALE_BLAS frameLastTouched:", c.frameLastTouched,
                              " curFrame:", curFrame);
        // Gap since this batch was last submitted. 1 is contiguous.
        const uint32_t gap = curFrame - p.lastFrame;
        if (gap > 1)
          diff += str::format(" REAPPEARED_AFTER_GAP:", gap);

        if (!diff.empty()) {
          ++nChanged;
          if (s_piWatchChangeLines++ < kPiWatchChangeCap) {
            Logger::info(str::format(
              "[PIWatch.change] f=", curFrame,
              " key=0x", std::hex, key, std::dec,
              " vs=0x", std::hex, b.debugVsHash, std::dec,
              " srcPrim=", b.debugSourcePrimCount,
              " srcVtx=", c.srcVtx,
              " count=", c.count,
              " |", diff));
          }
        }

        p = c;
      }

      // Batches that were present last run and are not present now. Their
      // reserved TLAS slots are simply not written this frame.
      if (s_piWatchLastRun != 0) {
        for (auto it = s_piWatch.begin(); it != s_piWatch.end(); ) {
          if (it->second.lastFrame == curFrame) {
            ++it;
            continue;
          }
          ++nVanished;
          if (s_piWatchLifeLines++ < kPiWatchLifeCap) {
            Logger::info(str::format(
              "[PIWatch.vanish] f=", curFrame,
              " key=0x", std::hex, it->first, std::dec,
              " lastSeen=", it->second.lastFrame,
              " srcVtx=", it->second.srcVtx,
              " count=", it->second.count,
              " baseSurf=", it->second.baseSurf,
              " blasRef=0x", std::hex, it->second.blasRef, std::dec));
          }
          it = s_piWatch.erase(it);
        }
      }

      // EVERY FRAME, deliberately. batches= and totalInst= are the raw
      // per-frame timeline the flicker has to appear in if it is CPU-side at
      // all, and any throttle here re-creates the aliasing that made the last
      // run unreadable. One short line per frame.
      {
        uint32_t totalInst = 0;
        for (const auto& b : m_pointInstancerBatches)
          totalInst += b.instanceCount;
        // Camera position on the SAME line as the churn counts. Joining
        // [PIWatch] against [PIdispatch] to answer "was the camera moving?"
        // meant reconciling a per-frame series against a 1-in-31 one, which
        // can only ever say the camera was still across a 31-frame window.
        // The artifact is specified as happening with the camera DEAD STILL,
        // so that correlation has to be exact and per-frame.
        const Vector3 watchCamPos = cameraManager.getMainCamera().getPosition();
        Logger::info(str::format(
          "[PIWatch] f=", curFrame,
          " batches=", m_pointInstancerBatches.size(),
          " totalInst=", totalInst,
          " changed=", nChanged,
          " appeared=", nAppeared,
          " vanished=", nVanished,
          " mismatch=", nMismatch,
          " collide=", nCollide,
          // The live question: which half of the content identity moves, and
          // by how much. placementMax is in world units — sub-0.001 is float
          // jitter, hundreds is a wholesale relocation.
          " xformSumChg=", nXformSumChanged,
          " geoHashChg=", nGeoHashChanged,
          " placementChg=", nPlacementChanged,
          " placementMax=", maxPlacementDelta,
          " cam=(", watchCamPos.x, ",", watchCamPos.y, ",", watchCamPos.z, ")",
          " tracked=", s_piWatch.size(),
          " prevRun=", s_piWatchLastRun,
          // Per-class caps, so a storm in one class is visible as that
          // class capping rather than as silence everywhere.
          (s_piWatchChangeLines   >= kPiWatchChangeCap   ? " *CHANGECAP*"   : ""),
          (s_piWatchLifeLines     >= kPiWatchLifeCap     ? " *LIFECAP*"     : ""),
          (s_piWatchMismatchLines >= kPiWatchMismatchCap ? " *MISMATCHCAP*" : "")));
      }

      s_piWatchLastRun = curFrame;
    }

    // [SpawnGeomDiag.PIoffsets] Suspect 3: dump every batch's
    // (tlasType, m_mergedInstances size, slotsPerType, firstIdx,
    //  instBufOff, instCount, expEnd) so we can detect stale/wrong
    // byte-offset math against last frame's m_mergedInstances sizes.
    // The "first 27 of 81 visible, rest absent" pattern in batch 6
    // matches a per-batch byte-offset mismatch where the TLAS builder
    // reads valid bytes for the leading chunk but garbage past it —
    // the offset assignment above being driven by stale sizes is
    // exactly that kind of bug.
    //
    // [SpawnGeomDiag.PIoverlap] flags any pair of batches whose
    // [byteOff, byteOff + count*64) ranges intersect — overlap means
    // batch N's writes clobber batch M's, so M ends up with random
    // transforms and the TLAS sees the wrong AS reference for some
    // instances.
    {
      static uint32_t sPIOffsetsFrame = 0;
      // NV-DXVK [perf]: gated on rtx.logGeomDiag. Three loops over the batch
      // list, one of them O(n^2) pairwise, each iteration building a ~15-field
      // string that log.cpp then drops on the "[SpawnGeomDiag." filter.
      // NV-DXVK: stride is PRIME (was 30). 30 shares a factor with every small
      // period — a period-2 artifact is sampled at the identical phase every
      // single time, which is how a 5054-line run came back 100% uniform and
      // proved nothing. 31 is coprime with every period below it, so
      // successive samples walk through all phases instead of locking to one.
      // Applies to the periodic snapshot only; [PIWatch] above runs every frame.
      const bool dump = RtxOptions::logGeomDiag() && (sPIOffsetsFrame++ % 31u) == 0;
      if (dump) {
        const uint32_t bufSize = (m_vkInstanceBuffer == nullptr) ? 0u
                                 : static_cast<uint32_t>(m_vkInstanceBuffer->info().size);
        Logger::info(str::format(
          "[SpawnGeomDiag.PIoffsets.head] frame=", sPIOffsetsFrame,
          " batches=", m_pointInstancerBatches.size(),
          " vkInstBufSize=", bufSize,
          " mergedSizes=[", m_mergedInstances[0].size(), ",",
                            m_mergedInstances[1].size(), ",",
                            m_mergedInstances[2].size(), "]",
          " slotsPerType=[", m_pointInstancerSlotsPerType[0], ",",
                              m_pointInstancerSlotsPerType[1], ",",
                              m_pointInstancerSlotsPerType[2], "]"));
        for (size_t i = 0; i < m_pointInstancerBatches.size(); ++i) {
          const auto& b = m_pointInstancerBatches[i];
          const uint32_t mergedCount = static_cast<uint32_t>(m_mergedInstances[b.tlasType].size());
          const uint32_t slotsForType = m_pointInstancerSlotsPerType[b.tlasType];
          const uint32_t typeBase = static_cast<uint32_t>(typeBaseOffset[b.tlasType]);
          const uint32_t typeEndByte = typeBase + (mergedCount + slotsForType)
                                                  * uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
          const uint32_t expEnd = b.instanceBufferByteOffset
            + b.instanceCount * uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
          const bool offWithinType = (b.instanceBufferByteOffset >= typeBase)
                                  && (expEnd <= typeEndByte);
          Logger::info(str::format(
            "[SpawnGeomDiag.PIoffsets] bi=", i,
            " tlasType=", b.tlasType,
            " merged=", mergedCount,
            " slotsForType=", slotsForType,
            " firstIdxInType=", b.firstIndexInType,
            " instCount=", b.instanceCount,
            " byteOff=", b.instanceBufferByteOffset,
            " expEnd=", expEnd,
            " typeBase=", typeBase,
            " typeEnd=", typeEndByte,
            " withinType=", (offWithinType ? 1 : 0),
            " baseSurf=", b.baseSurfaceIndex));
        }
        // Pair-wise overlap check.
        for (size_t i = 0; i < m_pointInstancerBatches.size(); ++i) {
          const auto& a = m_pointInstancerBatches[i];
          const uint32_t aLo = a.instanceBufferByteOffset;
          const uint32_t aHi = aLo + a.instanceCount * uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
          for (size_t j = i + 1; j < m_pointInstancerBatches.size(); ++j) {
            const auto& bb = m_pointInstancerBatches[j];
            const uint32_t bLo = bb.instanceBufferByteOffset;
            const uint32_t bHi = bLo + bb.instanceCount * uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
            if (aLo < bHi && bLo < aHi) {
              Logger::info(str::format(
                "[SpawnGeomDiag.PIoverlap] i=", i, " j=", j,
                " aRange=[", aLo, ",", aHi, ")",
                " bRange=[", bLo, ",", bHi, ")",
                " aType=", a.tlasType, " bType=", bb.tlasType,
                " aCount=", a.instanceCount, " bCount=", bb.instanceCount));
            }
          }
        }

        // [SpawnGeomDiag.PIBatchInventory] Source-vs-BLAS fingerprint.
        // For each PI batch dump:
        //   - source vsHash + prim/vert counts (captured at addPI time)
        //   - batch.blasReference vs the live debugBlasRef state (handle,
        //     primitiveCounts[0], buildInfo geometry, frameLastTouched)
        //   - blasMatch flag = source primCount == live primitiveCounts[0]
        // The 81-instance "floor" batch's blasRef pointing to a 16-prim
        // BLAS (per [SpawnGeomDiag.BBI-readback] dstAs=0x4c9e2d700) shows
        // up here as `srcPrim=<large> livePrim=16 blasMatch=0` — directly
        // pinning the hypothesis that the BLAS pool returned the wrong
        // entry for this PI batch.
        for (size_t i = 0; i < m_pointInstancerBatches.size(); ++i) {
          const auto& b = m_pointInstancerBatches[i];
          const bool hasRc = b.debugBlasRef != nullptr;
          const uint64_t liveRef = hasRc ? b.debugBlasRef->accelerationStructureReference : 0;
          const bool refMatch = hasRc && (liveRef == b.blasReference);
          const bool asLive = hasRc && b.debugBlasRef->accelStructure != nullptr;
          uint32_t liveMaxVtx = 0;
          uint32_t liveVStride = 0;
          uint32_t frameLastTouched = 0xFFFFFFFFu;
          uint64_t liveVtxAddr = 0;
          bool hasLiveGeom = false;
          if (hasRc) {
            const auto& binfo = b.debugBlasRef->buildInfo;
            if (binfo.geometryCount > 0 && binfo.pGeometries != nullptr) {
              const auto& tri = binfo.pGeometries[0].geometry.triangles;
              hasLiveGeom = true;
              liveVtxAddr = tri.vertexData.deviceAddress;
              liveMaxVtx = tri.maxVertex;
              liveVStride = uint32_t(tri.vertexStride);
            }
            frameLastTouched = b.debugBlasRef->frameLastTouched;
          }
          // NV-DXVK: primMatch is GONE. It compared PooledBlas::primitiveCounts,
          // which is only ever assigned on the merged-bucket path (:2261) — PI
          // batches use dynamicBlas, so it was always empty, livePrim always
          // read 0, and primMatch read 0 on 100% of lines no matter what the
          // BLAS actually held. It looked like a permanent red flag and meant
          // nothing. geoMatch/vtxMatch are the equivalents with data behind
          // them: the vertex-buffer device address and vertex count the LIVE
          // BLAS records in its own buildInfo, against the ones this batch was
          // built from. See the [PIWatch] block above.
          const bool geoMatch = hasLiveGeom && (liveVtxAddr == b.debugSrcVtxAddr);
          const bool vtxMatch = hasLiveGeom && (liveMaxVtx + 1u == b.debugSourceVertexCount);
          Logger::info(str::format(
            "[SpawnGeomDiag.PIBatchInventory] bi=", i,
            " vsHash=0x", std::hex, b.debugVsHash, std::dec,
            " srcPrim=", b.debugSourcePrimCount,
            " srcVtx=", b.debugSourceVertexCount,
            " liveMaxVtx=", liveMaxVtx,
            " liveVStride=", liveVStride,
            " srcVtxAddr=0x", std::hex, b.debugSrcVtxAddr, std::dec,
            " liveVtxAddr=0x", std::hex, liveVtxAddr, std::dec,
            " hasLiveGeom=", (hasLiveGeom ? 1 : 0),
            " geoMatch=", (geoMatch ? 1 : 0),
            " vtxMatch=", (vtxMatch ? 1 : 0),
            " refMatch=", (refMatch ? 1 : 0),
            " asLive=", (asLive ? 1 : 0),
            " builtAtCap=", (b.debugAsBuiltAtCapture ? 1 : 0),
            " blasRef=0x", std::hex, b.blasReference, std::dec,
            " liveRef=0x", std::hex, liveRef, std::dec,
            " frameLastTouched=", frameLastTouched,
            " curFrame=", m_device->getCurrentFrameId(),
            " count=", b.instanceCount,
            " baseSurf=", b.baseSurfaceIndex));
        }
      }
    }

    // Dispatch the GPU culling compute shader via PointInstancerSystem
    RtxPointInstancerSystem& system = m_device->getCommon()->metaPointInstancerSystem();
    const Vector3 cameraPos = cameraManager.getMainCamera().getPosition();

    // NV-DXVK (debug probe A): summary log every ~60 frames showing whether PI dispatch runs.
    // [SpawnGeomDiag] renamed from [PI-dispatch] so it bypasses log.cpp's
    // "[PI-" filter (which drops it unless RTX_D3D11_DIAG=1 is set).
    // Drops the throttle to 1/30 to match the [SpawnGeomDiag.merge]
    // cadence so frame numbers line up across the diagnostic stream.
    {
      static uint32_t sDispatchFrame = 0;
      // NV-DXVK: prime stride, same phase-locking reason as [PIoffsets] above.
      if (RtxOptions::logGeomDiag() && (sDispatchFrame++ % 31u) == 0) {
        uint32_t totalInst = 0;
        for (const auto& b : m_pointInstancerBatches) totalInst += b.instanceCount;
        Logger::info(str::format(
          "[SpawnGeomDiag.PIdispatch] frame=", sDispatchFrame,
          " batches=", m_pointInstancerBatches.size(),
          " totalInstances=", totalInst,
          " slotsPerType=[", m_pointInstancerSlotsPerType[0], ",",
                              m_pointInstancerSlotsPerType[1], ",",
                              m_pointInstancerSlotsPerType[2], "]",
          " camPos=(", cameraPos.x, ",", cameraPos.y, ",", cameraPos.z, ")"));
      }
    }

    // NV-DXVK [PIWrite]: hand the culling pass the shared coverage buffer so it
    // can record, per surfaceIndex, what it wrote into each TLAS instance entry.
    // Same buffer and same index space [ResolveCensus] uses, so the two halves
    // land on one log line per VS per frame with no correlation step.
    //
    // NV-DXVK [SceneCull] slice 9: the entries go into the buffer the TLAS is
    // built from this frame (the scene cull's output when it ran), and the
    // shader applies the scene cull's verdict per instance.
    system.dispatchCulling(ctx, tlasInstanceBuffer(), m_surfaceBuffer, m_pointInstancerBatches, cameraPos,
                           m_device->getCommon()->getResources().getRaytracingOutput().m_surfaceCoverageBuffer,
                           m_sceneCull.pointInstancerBindings(ctx, m_device));

    // NV-DXVK debug: definitive test. Overwrite the FIRST PI batch's first slot in
    // m_vkInstanceBuffer with a copy of a known-working merged-Opaque instance entry,
    // but keep the original surface index so we can detect it in [VisibleSurf].
    // If VisibleSurf shows the PI surface index after this, the PI region IS reachable
    // and the bug is in the bytes written by the compute shader.
    // If VisibleSurf still doesn't show the PI surface index, the PI region of the TLAS
    // instance buffer is unreachable (offset/alignment/build-range issue).
    {
      static uint32_t s_overrideFrame = 0;
      const bool fire = ((s_overrideFrame++ % 60u) == 0)
                       && !m_pointInstancerBatches.empty()
                       && !m_mergedInstances[Tlas::Opaque].empty();
      (void)fire;
    }

    // [SpawnGeomDiag.TLASReadback] Suspect 2: GPU readback of the
    // ENTIRE largest PI batch's region of m_vkInstanceBuffer
    // (post-cull-shader). For each instance dump:
    //   - the 12 floats of VkTransformMatrixKHR (3x4 row-major)
    //   - customInstanceIndex (24 bits at byte 48)
    //   - mask (8 bits at byte 51)
    //   - sbtOffsetAndFlags (32 bits at byte 52)
    //   - accelerationStructureReference (uint64 at byte 56)
    // Cross-reference customInstanceIndex against
    //   expected = baseSurfaceIndex + instanceIdx
    // and translation against the CPU's i2o.T from
    // [SpawnGeomDiag.PIdump]. Either mismatch isolates the bug
    // to the cull-shader write (Suspect 2) vs the offset math
    // (Suspect 3). Replaces the older 4-entry [PI-readback]
    // probe — that was filter-dropped AND undersized to see the
    // visibility cutoff at instance 84 of batch 6 in the floor.
    if constexpr (kEnableRtxDebugProbes) {
      static constexpr uint32_t kRingSize = 3;
      static constexpr uint32_t kProbeBytesPerEntry = sizeof(VkAccelerationStructureInstanceKHR); // 64
      // Cap per dump. TF2 floor batch peaks ~462 instances; 512
      // covers it with margin. 512 * 64 = 32 KB per ring slot.
      static constexpr uint32_t kProbeMaxInstances = 512;
      static constexpr uint32_t kProbeMaxBytes = kProbeBytesPerEntry * kProbeMaxInstances;
      // Per-batch log volume cap. Logging 462 lines at 30-dispatch
      // throttle gives ~15 lines/sec sustained — fine for a
      // diagnostic. Keep separate from kProbeMaxInstances so we
      // can capture all bytes but throttle log volume independently.
      static constexpr uint32_t kProbeLogLines = 256;
      static Rc<DxvkBuffer> sStaging[kRingSize];
      static uint32_t sCaptureCount[kRingSize] = {};
      static uint32_t sCaptureBaseSurf[kRingSize] = {};
      static uint32_t sCaptureBatchIdxInType[kRingSize] = {};
      static uint32_t sCaptureTlasType[kRingSize] = {};
      static uint32_t sCaptureByteOff[kRingSize] = {};
      static uint64_t sCaptureBlasRef[kRingSize] = {};
      static bool sCaptureValid[kRingSize] = {};
      static uint32_t sProbeDFrame = 0;
      const uint32_t writeSlot = sProbeDFrame % kRingSize;
      const uint32_t readSlot  = (sProbeDFrame + 1) % kRingSize; // oldest of the ring

      // Lazily create the staging buffers (sized for the worst-case batch).
      for (uint32_t i = 0; i < kRingSize; ++i) {
        if (sStaging[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = kProbeMaxBytes;
          sStaging[i] = m_device->createBuffer(
            info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "[SpawnGeomDiag.TLASReadback] PI Instance Staging");
        }
      }

      // Throttle: one batch dump every 30 dispatches. Matches
      // [SpawnGeomDiag.PIdispatch]/[SpawnGeomDiag.PIdump] cadence.
      const bool logThisFrame = (sProbeDFrame % 30u == 0);
      if (sCaptureValid[readSlot] && logThisFrame) {
        const uint8_t* data = reinterpret_cast<const uint8_t*>(sStaging[readSlot]->mapPtr(0));
        if (data != nullptr) {
          const uint32_t n   = sCaptureCount[readSlot];
          const uint32_t base = sCaptureBaseSurf[readSlot];
          const uint64_t bRef = sCaptureBlasRef[readSlot];
          // One-line dump header so a single grep recovers
          // batch-level identity for the per-instance lines that follow.
          Logger::info(str::format(
            "[SpawnGeomDiag.TLASReadback.head] tlasType=", sCaptureTlasType[readSlot],
            " firstIdx=", sCaptureBatchIdxInType[readSlot],
            " baseSurf=", base,
            " count=", n,
            " byteOff=0x", std::hex, sCaptureByteOff[readSlot], std::dec,
            " blasRef=0x", std::hex, bRef, std::dec));
          const uint32_t toLog = std::min<uint32_t>(n, kProbeLogLines);
          uint32_t maskedOut = 0;
          uint32_t surfMismatches = 0;
          for (uint32_t e = 0; e < n; ++e) {
            const uint8_t* p = data + e * kProbeBytesPerEntry;
            float t[12];
            memcpy(t, p, sizeof(t));
            uint32_t customIdxAndMask, sbtAndFlags, blasRefLo, blasRefHi;
            memcpy(&customIdxAndMask, p + 48, 4);
            memcpy(&sbtAndFlags,      p + 52, 4);
            memcpy(&blasRefLo,        p + 56, 4);
            memcpy(&blasRefHi,        p + 60, 4);
            const uint32_t surfaceIdx = customIdxAndMask & 0x00FFFFFFu;
            const uint32_t mask       = (customIdxAndMask >> 24) & 0xFFu;
            const uint64_t entryBlasRef = (uint64_t(blasRefHi) << 32) | blasRefLo;
            const uint32_t expectedSurf = base + e;
            const bool surfOk = (surfaceIdx == expectedSurf);
            if (mask == 0) ++maskedOut;
            if (!surfOk) ++surfMismatches;
            if (e < toLog) {
              Logger::info(str::format(
                "[SpawnGeomDiag.TLASReadback] e=", e,
                " T=(", t[3], ",", t[7], ",", t[11], ")",
                " r0=(", t[0], ",", t[1], ",", t[2], ")",
                " r1=(", t[4], ",", t[5], ",", t[6], ")",
                " r2=(", t[8], ",", t[9], ",", t[10], ")",
                " surf=", surfaceIdx,
                " expSurf=", expectedSurf,
                " surfOk=", (surfOk ? 1 : 0),
                " mask=0x", std::hex, mask, std::dec,
                " sbtFlags=0x", std::hex, sbtAndFlags, std::dec,
                " blasRef=0x", std::hex, entryBlasRef, std::dec,
                " blasRefMatch=", (entryBlasRef == bRef ? 1 : 0)));
            }
          }
          // Tail summary lets us tell if catastrophic clobbering
          // happened at the end of the batch even when we capped
          // the per-line dump.
          Logger::info(str::format(
            "[SpawnGeomDiag.TLASReadback.tail] maskedOut=", maskedOut,
            "/", n,
            " surfMismatches=", surfMismatches));
        }
        sCaptureValid[readSlot] = false;
      }

      // Issue a GPU copy from m_vkInstanceBuffer into this frame's write slot.
      // Capture the LARGEST batch's region — most likely BSP floor.
      if (!m_pointInstancerBatches.empty()) {
        size_t largestIdx = 0;
        for (size_t i = 1; i < m_pointInstancerBatches.size(); ++i) {
          if (m_pointInstancerBatches[i].instanceCount > m_pointInstancerBatches[largestIdx].instanceCount) {
            largestIdx = i;
          }
        }
        const PointInstancerBatch& b0 = m_pointInstancerBatches[largestIdx];
        const uint32_t byteOff = b0.instanceBufferByteOffset;
        const uint32_t copyCount = std::min<uint32_t>(b0.instanceCount, kProbeMaxInstances);
        const uint32_t copyBytes = copyCount * kProbeBytesPerEntry;
        // [SceneCull] slice 9: the PI entries live in the TLAS input buffer.
        const Rc<DxvkBuffer>& piEntries = tlasInstanceBuffer();
        if (copyBytes > 0 && byteOff + copyBytes <= piEntries->info().size) {
          // Barrier: GPU culling writes (shader write) → transfer read.
          ctx->emitMemoryBarrier(0,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
          ctx->copyBuffer(sStaging[writeSlot], 0, piEntries, byteOff, copyBytes);
          sCaptureValid[writeSlot] = true;
          sCaptureCount[writeSlot] = copyCount;
          sCaptureBaseSurf[writeSlot] = b0.baseSurfaceIndex;
          sCaptureBatchIdxInType[writeSlot] = b0.firstIndexInType;
          sCaptureTlasType[writeSlot] = b0.tlasType;
          sCaptureByteOff[writeSlot] = byteOff;
          sCaptureBlasRef[writeSlot] = b0.blasReference;
        }
      }
      ++sProbeDFrame;
    }

    // [SpawnGeomDiag.ObjDump] On Ctrl+Shift+O, queue EVERY PI batch
    // and EVERY merged-bucket TLAS instance for individual OBJ dump.
    // Queue+ring design:
    //   - press → populate two queues with full per-task data (we
    //     capture Rc<DxvkBuffer> + offsets at queue time so the
    //     subsequent copies don't depend on BlasEntry lifetime)
    //   - each frame → drain ready ring slots (frame age >= 3) by
    //     writing local+world OBJ files; schedule up to
    //     kSchedulePerFrame fresh copies from the queue into free
    //     ring slots
    //   - each PI batch produces one pi_<vsHash>_<bi>_…_local.obj
    //     plus one _world.obj (world bakes objectToWorld * i2o[N]
    //     for each batch instance)
    //   - each merged TLAS instance (Opaque + Unordered + SSS)
    //     produces one merged_<vsHash>_<surfIdx>_…_local.obj plus
    //     one _world.obj (single-instance transform from
    //     RtInstance->surface.objectToWorld)
    // Press while a queue is non-empty: ignored with a log line so
    // the user can see why nothing fired.
    const bool objDumpRequested = RtxContext::consumeObjDumpRequest();

    // Shared per-task staging size and per-frame scheduling cap. 4 MB
    // is enough for typical BSP world chunks (~20K verts × 24 stride +
    // ~30K indices × 4 bytes). Tasks larger than this get truncated
    // (positions and indices proportionally) so even huge BLASes
    // produce a partial-but-readable OBJ. kSchedulePerFrame caps how
    // many GPU copies we issue per frame to avoid command-buffer
    // bloat when the user presses Ctrl+Shift+O on a scene with many
    // batches.
    {
      // Bumped from 4 MB → 16 MB so the largest realistic BSP
      // merged BLAS (s538 in the previous log was 261472 verts →
      // ~5.2 MB) fits without truncation. 3 ring slots × 16 MB ×
      // 2 kinds = 96 MB total host-visible staging — still bounded
      // and only allocated lazily on the first Ctrl+Shift+O press.
      static constexpr uint32_t kObjStagingBytes = 16u * 1024u * 1024u;
      static constexpr uint32_t kObjRingSize = 3;
      static constexpr uint32_t kSchedulePerFrame = 3;

      // Common per-slot meta. Used by both PI and merged drain paths.
      // For PI: instanceTransforms is the per-batch i2o list (one entry
      // per instance), worldRoot is batch.objectToWorld.
      // For merged: instanceTransforms is a single identity matrix and
      // worldRoot is the instance's surface.objectToWorld.
      struct ObjMeta {
        bool valid = false;
        bool isPi = false;
        uint32_t pendingFrame = 0;
        uint32_t vertexCount = 0;
        uint32_t primCount = 0;
        uint32_t srcVertexCount = 0;  // pre-truncation, for filename + diagnostics
        uint32_t srcPrimCount = 0;
        uint32_t vtxStride = 0;
        uint32_t indexBytes = 0; // 2 or 4
        uint64_t blasRef = 0;
        uint64_t vsHash = 0;
        // Identifier used in filenames:
        //   PI: batch index ("b<N>")
        //   Merged: surfaceIndex ("s<N>")
        uint32_t identifier = 0;
        uint32_t tlasType = 0;  // For merged: 0=Opaque, 1=Unordered, 2=SSS
        // Stable hash of the source material (texture + state combo).
        // This is the SAME hash mod authors use to identify materials
        // for replacement, so the user can grep OBJ filenames by the
        // material they recognize as "the floor" in their mod project.
        uint64_t materialHash = 0;
        // First-instance world translation (used for filename + a
        // distance-to-camera metric in the OBJ header) — gives a
        // human-readable spatial fingerprint of where this BLAS lives
        // in the spawn area.
        Vector3 worldAnchor;
        Matrix4 worldRoot;
        std::vector<Matrix4> instanceTransforms;
        Vector3 cameraPos;
      };

      // Per-task source data captured at queue time. Holds Rc<DxvkBuffer>
      // so the source position/index buffers stay alive even if the
      // BlasEntry is GCed before the task is scheduled. All metadata
      // needed to schedule the GPU copy + later write the OBJ files.
      struct ObjTask {
        bool isPi = false;
        Rc<DxvkBuffer> posBuf;
        VkDeviceSize posOff = 0;
        uint32_t vtxStride = 0;
        Rc<DxvkBuffer> idxBuf;
        VkDeviceSize idxOff = 0;
        uint32_t indexBytes = 0;
        uint32_t srcVertexCount = 0;
        uint32_t srcPrimCount = 0;
        uint64_t blasRef = 0;
        uint64_t vsHash = 0;
        uint32_t identifier = 0;
        uint32_t tlasType = 0;
        uint64_t materialHash = 0;
        Vector3 worldAnchor;
        Matrix4 worldRoot;
        std::vector<Matrix4> instanceTransforms;
        Vector3 cameraPos;
      };

      // Two completely independent rings + queues per the user's
      // separation requirement.
      static Rc<DxvkBuffer> sPiStaging[kObjRingSize];
      static Rc<DxvkBuffer> sMergedStaging[kObjRingSize];
      static ObjMeta sPiMeta[kObjRingSize];
      static ObjMeta sMergedMeta[kObjRingSize];
      static livestate::LiveCache<std::vector<ObjTask>> sPiQueue;
      static livestate::LiveCache<std::vector<ObjTask>> sMergedQueue;

      // Lazy-init staging buffers.
      for (uint32_t i = 0; i < kObjRingSize; ++i) {
        if (sPiStaging[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size = kObjStagingBytes;
          sPiStaging[i] = m_device->createBuffer(info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "[SpawnGeomDiag.PiObjDump] staging");
        }
        if (sMergedStaging[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size = kObjStagingBytes;
          sMergedStaging[i] = m_device->createBuffer(info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "[SpawnGeomDiag.MergedObjDump] staging");
        }
      }

      const uint32_t curFrame = m_device->getCurrentFrameId();

      // [SpawnGeomDiag.SceneObjDump] One unified world-space scene
      // OBJ that aggregates every PI batch (one `o` group per
      // instance) and every merged-bucket TLAS instance. Open this
      // single file in Blender to see EVERYTHING Remix is feeding the
      // TLAS as one mesh, lined up against the user's USD capture.
      // Each press starts a new file; appended to as drains complete
      // (so the file is always valid even mid-drain). Closed-out
      // (logged as complete) when both queues hit zero outstanding.
      static std::filesystem::path sSceneObjPath;
      static uint32_t sSceneVertexBase = 0;     // 0-indexed running vert offset
      static uint32_t sSceneObjectCount = 0;
      static uint32_t sSceneExpectedTasks = 0;
      static uint32_t sSceneDrainedTasks = 0;
      static bool sSceneActive = false;

      // [SpawnGeomDiag.AutoScene] Separate, CONTINUOUS scene file for the
      // automatic capture path. Kept distinct from the Ctrl+Shift+O session
      // above on purpose: that one is a snapshot with a completion count and
      // closes itself, whereas this one stays open for the whole run and is
      // appended to as new draws appear. Sharing state would make the
      // keypress session close early or never.
      static std::filesystem::path sAutoSceneObjPath;
      static uint32_t sAutoSceneVertexBase = 0;
      static uint32_t sAutoSceneObjectCount = 0;
      static bool sAutoSceneActive = false;
      // Held open for the life of the capture. Re-opening in append mode per
      // drain means the OS re-walks and re-seeks a file that grows into the
      // gigabytes, once per mesh — at unbounded meshes/frame that alone stalls
      // the frame for seconds. One handle, flushed per drain so the file is
      // still complete if the process dies.
      static std::ofstream sAutoSceneStream;

      // ============================================================
      // Common drain helper (writes OBJ files for one ready slot).
      // ============================================================
      // countScene: Ctrl+Shift+O drains participate in the scene-session
      // tally; the VS-filtered auto dumps below must NOT, or an auto drain
      // landing while a scene session is open would advance that session's
      // completion counter for work it never queued and close scene_full.obj
      // early. Existing call sites pass true and behave exactly as before.
      // perMeshFiles: write the per-mesh _local.obj / _world.obj pair. The
      // keypress paths want them (you press the key to inspect a few things).
      // The auto sweep must not: it drains hundreds of meshes and creating two
      // files apiece is the dominant cost in the frame — thousands of file
      // creations, each one a directory write plus an AV scan. The aggregated
      // scene file already contains every one of those meshes.
      auto drainSlot = [&](Rc<DxvkBuffer>& staging, ObjMeta& m, const char* tag, const char* prefix,
                           bool countScene, bool perMeshFiles = true) {
        // Count this drain attempt against the scene session BEFORE
        // any early-return so a failed-to-map staging buffer doesn't
        // stall the "scene complete" condition forever.
        const bool countTowardScene = sSceneActive && countScene;
        auto bumpSceneDrained = [&]() {
          if (countTowardScene) {
            ++sSceneDrainedTasks;
            if (sSceneDrainedTasks >= sSceneExpectedTasks && sSceneActive) {
              Logger::info(str::format(
                "[SpawnGeomDiag.SceneObjDump] scene complete: ",
                sSceneObjectCount, " objects, ",
                sSceneVertexBase, " verts total, file=\"",
                sSceneObjPath.string(), "\""));
              sSceneActive = false;
            }
          }
        };
        const uint8_t* data = reinterpret_cast<const uint8_t*>(staging->mapPtr(0));
        if (data == nullptr) {
          m.valid = false;
          bumpSceneDrained();
          return;
        }
        std::vector<Vector3> localVerts;
        localVerts.reserve(m.vertexCount);
        for (uint32_t v = 0; v < m.vertexCount; ++v) {
          const uint8_t* p = data + v * m.vtxStride;
          float x, y, z;
          memcpy(&x, p + 0, 4);
          memcpy(&y, p + 4, 4);
          memcpy(&z, p + 8, 4);
          localVerts.emplace_back(x, y, z);
        }
        // Decode raw tris, then FILTER any face whose indices reference
        // a vertex past the (possibly truncated) localVerts range.
        // Without this filter, truncated tasks produce OBJs with face
        // indices pointing past EOF — Blender silently drops the
        // entire mesh and the file appears geometry-less in the
        // viewport. The filter preserves whichever faces still have
        // all three corners inside the loaded vert window.
        std::vector<uint32_t> tris;
        tris.reserve(m.primCount * 3);
        const uint8_t* ip = data + m.vertexCount * m.vtxStride;
        const uint32_t loadedVertLimit = m.vertexCount;
        uint32_t droppedFaces = 0;
        for (uint32_t k = 0; k < m.primCount; ++k) {
          uint32_t idx[3] = {};
          for (uint32_t c = 0; c < 3; ++c) {
            const uint32_t off = (k * 3u + c) * m.indexBytes;
            if (m.indexBytes == 2) {
              uint16_t tmp;
              memcpy(&tmp, ip + off, 2);
              idx[c] = tmp;
            } else {
              memcpy(&idx[c], ip + off, 4);
            }
          }
          if (idx[0] >= loadedVertLimit || idx[1] >= loadedVertLimit || idx[2] >= loadedVertLimit) {
            ++droppedFaces;
            continue;
          }
          tris.push_back(idx[0]);
          tris.push_back(idx[1]);
          tris.push_back(idx[2]);
        }
        const uint32_t writtenPrimCount = static_cast<uint32_t>(tris.size() / 3);
        if (droppedFaces > 0) {
          Logger::info(str::format(
            "[", tag, "] dropped ", droppedFaces,
            " out-of-range face(s) for id=", m.identifier,
            " (truncation collateral; loadedVerts=", loadedVertLimit,
            " srcPrimCount=", m.srcPrimCount, ")"));
        }

        // Compute world-space AABB on-the-fly so the OBJ header
        // tells you EXACTLY where in the map this BLAS lives.
        // Walk every (verts × instance-transform) pair and accumulate
        // min/max. For huge meshes × many PI instances this is the
        // most expensive step in this whole path; cap reasonable.
        Vector3 worldMin( 1e30f,  1e30f,  1e30f);
        Vector3 worldMax(-1e30f, -1e30f, -1e30f);
        for (size_t inst = 0; inst < m.instanceTransforms.size(); ++inst) {
          const Matrix4 effective = m.worldRoot * m.instanceTransforms[inst];
          for (const auto& v : localVerts) {
            const Vector4 lh(v.x, v.y, v.z, 1.0f);
            const Vector4 wh = effective * lh;
            worldMin.x = std::min(worldMin.x, wh.x);
            worldMin.y = std::min(worldMin.y, wh.y);
            worldMin.z = std::min(worldMin.z, wh.z);
            worldMax.x = std::max(worldMax.x, wh.x);
            worldMax.y = std::max(worldMax.y, wh.y);
            worldMax.z = std::max(worldMax.z, wh.z);
          }
        }
        // For merged-bucket BSP, surface.objectToWorld is the
        // identity (the source verts are already in world space) so
        // worldAnchor as captured at queue time is (0,0,0). Replace
        // it with the AABB center now that we have real geometry —
        // otherwise the filename's "w0_0_0" suffix is useless for
        // identifying which BLAS sits where in the level.
        if (!m.isPi) {
          m.worldAnchor = Vector3(
            (worldMin.x + worldMax.x) * 0.5f,
            (worldMin.y + worldMax.y) * 0.5f,
            (worldMin.z + worldMax.z) * 0.5f);
        }

        // Compose output paths NOW (after worldAnchor potentially
        // updated). Filenames embed identifier + vsHash + matHash +
        // world coords so a single grep can pinpoint a BLAS.
        auto outDir = util::RtxFileSys::path(util::RtxFileSys::Captures);
        if (outDir.empty()) outDir = std::filesystem::path(".");
        const std::time_t t = std::time(nullptr);
        char tsBuf[32] = {};
        std::strftime(tsBuf, sizeof(tsBuf), "%Y%m%d_%H%M%S", std::localtime(&t));
        char hashBuf[32] = {};
        std::snprintf(hashBuf, sizeof(hashBuf), "%016llx",
          static_cast<unsigned long long>(m.vsHash));
        char blasRefBuf[32] = {};
        std::snprintf(blasRefBuf, sizeof(blasRefBuf), "%016llx",
          static_cast<unsigned long long>(m.blasRef));
        char matHashBuf[32] = {};
        std::snprintf(matHashBuf, sizeof(matHashBuf), "%016llx",
          static_cast<unsigned long long>(m.materialHash));
        const char idChar = m.isPi ? 'b' : 's';
        char worldBuf[64] = {};
        std::snprintf(worldBuf, sizeof(worldBuf), "w%d_%d_%d",
          static_cast<int>(m.worldAnchor.x),
          static_cast<int>(m.worldAnchor.y),
          static_cast<int>(m.worldAnchor.z));
        const std::string baseName = std::string(prefix) + "_"
          + "vs" + hashBuf + "_mat" + matHashBuf
          + "_" + idChar + std::to_string(m.identifier)
          + "_" + worldBuf
          + "_f" + std::to_string(m.pendingFrame) + "_" + tsBuf;
        const auto localPath = outDir / (baseName + "_local.obj");
        const auto worldPath = outDir / (baseName + "_world.obj");

        const Vector3 toCam(
          m.worldAnchor.x - m.cameraPos.x,
          m.worldAnchor.y - m.cameraPos.y,
          m.worldAnchor.z - m.cameraPos.z);
        const float distToCam = std::sqrt(
          toCam.x * toCam.x + toCam.y * toCam.y + toCam.z * toCam.z);

        if (auto local = perMeshFiles ? util::createDirectoriesAndOpenFile(localPath)
                                      : std::optional<std::ofstream>{}) {
          *local << "# [" << tag << "] local-space\n"
                 << "# vsHash=0x" << hashBuf
                 << " materialHash=0x" << matHashBuf
                 << " primCount=" << m.primCount
                 << " vertexCount=" << m.vertexCount
                 << " srcVertexCount=" << m.srcVertexCount
                 << " srcPrimCount=" << m.srcPrimCount
                 << " vtxStride=" << m.vtxStride
                 << " indexBytes=" << m.indexBytes
                 << " identifier=" << idChar << m.identifier
                 << " tlasType=" << m.tlasType
                 << " blasRef=0x" << blasRefBuf << "\n"
                 << "# worldAnchor=(" << m.worldAnchor.x << "," << m.worldAnchor.y << "," << m.worldAnchor.z << ")"
                 << " worldAABB=[(" << worldMin.x << "," << worldMin.y << "," << worldMin.z << ")"
                 << "..(" << worldMax.x << "," << worldMax.y << "," << worldMax.z << ")]"
                 << " camera=(" << m.cameraPos.x << "," << m.cameraPos.y << "," << m.cameraPos.z << ")"
                 << " distToCam=" << distToCam << "\n";
          for (const auto& v : localVerts) {
            *local << "v " << v.x << " " << v.y << " " << v.z << "\n";
          }
          for (uint32_t k = 0; k < writtenPrimCount; ++k) {
            const uint32_t a = tris[k * 3 + 0] + 1;
            const uint32_t b = tris[k * 3 + 1] + 1;
            const uint32_t c = tris[k * 3 + 2] + 1;
            *local << "f " << a << " " << b << " " << c << "\n";
          }
        }

        if (auto world = perMeshFiles ? util::createDirectoriesAndOpenFile(worldPath)
                                      : std::optional<std::ofstream>{}) {
          *world << "# [" << tag << "] world-space\n"
                 << "# vsHash=0x" << hashBuf
                 << " materialHash=0x" << matHashBuf
                 << " identifier=" << idChar << m.identifier
                 << " tlasType=" << m.tlasType
                 << " instanceCount=" << m.instanceTransforms.size()
                 << "\n"
                 << "# worldAnchor=(" << m.worldAnchor.x << "," << m.worldAnchor.y << "," << m.worldAnchor.z << ")"
                 << " worldAABB=[(" << worldMin.x << "," << worldMin.y << "," << worldMin.z << ")"
                 << "..(" << worldMax.x << "," << worldMax.y << "," << worldMax.z << ")]"
                 << " camera=(" << m.cameraPos.x << "," << m.cameraPos.y << "," << m.cameraPos.z << ")"
                 << " distToCam=" << distToCam << "\n";
          for (size_t inst = 0; inst < m.instanceTransforms.size(); ++inst) {
            const Matrix4 effective = m.worldRoot * m.instanceTransforms[inst];
            *world << "o instance_" << inst << "\n";
            for (const auto& v : localVerts) {
              const Vector4 lh(v.x, v.y, v.z, 1.0f);
              const Vector4 wh = effective * lh;
              *world << "v " << wh.x << " " << wh.y << " " << wh.z << "\n";
            }
            const uint32_t base = static_cast<uint32_t>(inst) * m.vertexCount + 1u;
            for (uint32_t k = 0; k < writtenPrimCount; ++k) {
              const uint32_t a = tris[k * 3 + 0] + base;
              const uint32_t b = tris[k * 3 + 1] + base;
              const uint32_t c = tris[k * 3 + 2] + base;
              *world << "f " << a << " " << b << " " << c << "\n";
            }
          }
        }

        // Append this BLAS's world-space geometry to the unified
        // scene OBJ. Each instance gets its own `o` group named with
        // identifier+vsHash+matHash+inst so the user can find it in
        // Blender's outliner. The shared sSceneVertexBase tracks
        // cumulative vertex count across all drained tasks so face
        // indices stay correct.
        // countScene selects which scene file this drain belongs to: the
        // Ctrl+Shift+O snapshot session, or the continuous auto-capture file.
        // Both use the identical `g` group naming so either imports the same
        // way; they simply must not share vertex bases or object counters.
        const bool sceneWanted = countScene ? sSceneActive : sAutoSceneActive;
        const std::filesystem::path& scenePathRef = countScene ? sSceneObjPath : sAutoSceneObjPath;
        uint32_t& sceneVertexBaseRef = countScene ? sSceneVertexBase : sAutoSceneVertexBase;
        uint32_t& sceneObjectCountRef = countScene ? sSceneObjectCount : sAutoSceneObjectCount;
        if (sceneWanted) {
          // Keypress path: short session, open per drain as before. Auto path:
          // one handle kept open across the whole run (see sAutoSceneStream).
          std::ofstream keypressScene;
          if (countScene) {
            keypressScene.open(scenePathRef, std::ios::app);
          } else if (!sAutoSceneStream.is_open()) {
            sAutoSceneStream.open(scenePathRef, std::ios::app);
          }
          std::ofstream& scene = countScene ? keypressScene : sAutoSceneStream;
          if (scene.is_open()) {
            for (size_t inst = 0; inst < m.instanceTransforms.size(); ++inst) {
              const Matrix4 effective = m.worldRoot * m.instanceTransforms[inst];
              // Use `g` (face group) instead of `o` (object) so the
              // entire scene imports as ONE Blender mesh. This avoids
              // per-`o` scoping quirks in some OBJ importers that
              // produced empty meshes when face indices crossed `o`
              // boundaries. Group names still let you select-by-group
              // in Blender's edit mode (Select → All by trait → Same
              // → Material/etc., or use the panel's "Group" filter).
              // A leading comment also makes filename-style grep work
              // on the scene file's text.
              // _v<verts>_p<prims> are in the name because they are RUN-STABLE
              // and the material hash is not: LegacyMaterialData's hash is
              // built from texture image hashes, and in this fork
              // DxvkImage::setHash is fed the image's own pointer
              // (d3d11_rtx.cpp ImgHashKey), so every mat hash changes on
              // restart. Measured: 0 of 628 materials shared between two runs.
              // Pick a group here, then trace it by vs + vertexCount, which
              // survive a restart; mat is still printed for within-run joins.
              scene << "# blas " << prefix << "_" << idChar << m.identifier
                    << "_vs" << hashBuf
                    << "_mat" << matHashBuf
                    << "_v" << m.srcVertexCount
                    << "_p" << m.srcPrimCount
                    << "_inst" << inst
                    << " worldAABB=[(" << worldMin.x << "," << worldMin.y << "," << worldMin.z
                    << ")..(" << worldMax.x << "," << worldMax.y << "," << worldMax.z << ")]"
                    << " distToCam=" << distToCam << "\n";
              scene << "g " << prefix << "_" << idChar << m.identifier
                    << "_vs" << hashBuf
                    << "_mat" << matHashBuf
                    << "_v" << m.srcVertexCount
                    << "_p" << m.srcPrimCount
                    << "_inst" << inst << "\n";
              for (const auto& v : localVerts) {
                const Vector4 lh(v.x, v.y, v.z, 1.0f);
                const Vector4 wh = effective * lh;
                scene << "v " << wh.x << " " << wh.y << " " << wh.z << "\n";
              }
              for (uint32_t k = 0; k < writtenPrimCount; ++k) {
                const uint32_t a = tris[k * 3 + 0] + sceneVertexBaseRef + 1;
                const uint32_t b = tris[k * 3 + 1] + sceneVertexBaseRef + 1;
                const uint32_t c = tris[k * 3 + 2] + sceneVertexBaseRef + 1;
                scene << "f " << a << " " << b << " " << c << "\n";
              }
              sceneVertexBaseRef += m.vertexCount;
              ++sceneObjectCountRef;
            }
            // Flush (not close) so a crash still leaves a loadable OBJ.
            scene.flush();
          }
          // Drain count + completion check moved to bumpSceneDrained
          // (called below) so early-return paths in drainSlot don't
          // bypass the scene-complete condition.
        }
        bumpSceneDrained();

        Logger::info(str::format(
          "[", tag, "] wrote OBJ pair frame=", m.pendingFrame,
          " vsHash=0x", std::hex, m.vsHash, std::dec,
          " mat=0x", std::hex, m.materialHash, std::dec,
          " verts=", m.vertexCount, "/", m.srcVertexCount,
          " prims=", m.primCount, "/", m.srcPrimCount,
          " instances=", m.instanceTransforms.size(),
          " id=", idChar, m.identifier,
          " worldAnchor=(", m.worldAnchor.x, ",", m.worldAnchor.y, ",", m.worldAnchor.z, ")",
          " worldAABB=[(", worldMin.x, ",", worldMin.y, ",", worldMin.z, ")",
          "..(", worldMax.x, ",", worldMax.y, ",", worldMax.z, ")]",
          " distToCam=", distToCam,
          " local=\"", (perMeshFiles ? localPath.string() : std::string("(scene-only)")), "\""));
        m.valid = false;
      };

      // ============================================================
      // Common scheduler helper (issues GPU copy for one task,
      // populating slot meta).
      // ============================================================
      // stagingBytes: capacity of the buffer being written into. The fixed
      // rings pass the default; the auto path allocates a buffer sized to the
      // individual mesh and passes that size, so truncation is computed
      // against the real capacity rather than the 16 MB worst case.
      // emitBarrier: the shader-write -> transfer-read barrier before the copy.
      // The rings issue at most 3 copies/frame so a barrier apiece is free. The
      // auto path issues one per mesh, so it emits a single barrier ahead of
      // the whole batch instead — identical masks, and every copy still sits
      // after it, so the ordering guarantee is unchanged.
      auto scheduleSlot = [&](Rc<DxvkBuffer>& staging, ObjMeta& m, const ObjTask& task, const char* tag,
                              uint32_t stagingBytes = kObjStagingBytes, bool emitBarrier = true) {
        uint32_t vBytes = task.srcVertexCount * task.vtxStride;
        uint32_t iBytes = task.srcPrimCount * 3u * task.indexBytes;
        uint32_t verts = task.srcVertexCount;
        uint32_t prims = task.srcPrimCount;
        if (task.posBuf == nullptr || task.idxBuf == nullptr || task.indexBytes == 0) {
          Logger::info(str::format(
            "[", tag, "] cannot schedule task id=", task.identifier,
            " posBuf=", (task.posBuf != nullptr ? 1 : 0),
            " idxBuf=", (task.idxBuf != nullptr ? 1 : 0),
            " indexBytes=", task.indexBytes));
          return false;
        }
        if (vBytes + iBytes > stagingBytes) {
          // Reserve up to 25% of staging for indices, rest for verts.
          const uint32_t maxIdxBytes = stagingBytes / 4u;
          prims = std::min<uint32_t>(task.srcPrimCount, maxIdxBytes / (3u * task.indexBytes));
          iBytes = prims * 3u * task.indexBytes;
          const uint32_t remaining = stagingBytes - iBytes;
          verts = std::min<uint32_t>(task.srcVertexCount, remaining / task.vtxStride);
          vBytes = verts * task.vtxStride;
          Logger::info(str::format(
            "[", tag, "] truncated task id=", task.identifier,
            ": ", task.srcVertexCount, "->", verts, " verts, ",
            task.srcPrimCount, "->", prims, " prims (cap=", stagingBytes, ")"));
        }
        if (emitBarrier) {
          ctx->emitMemoryBarrier(0,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
        }
        ctx->copyBuffer(staging, 0, task.posBuf, task.posOff, vBytes);
        ctx->copyBuffer(staging, vBytes, task.idxBuf, task.idxOff, iBytes);
        m.valid = true;
        m.isPi = task.isPi;
        m.pendingFrame = curFrame;
        m.vertexCount = verts;
        m.primCount = prims;
        m.srcVertexCount = task.srcVertexCount;
        m.srcPrimCount = task.srcPrimCount;
        m.vtxStride = task.vtxStride;
        m.indexBytes = task.indexBytes;
        m.blasRef = task.blasRef;
        m.vsHash = task.vsHash;
        m.identifier = task.identifier;
        m.tlasType = task.tlasType;
        m.materialHash = task.materialHash;
        m.worldAnchor = task.worldAnchor;
        m.worldRoot = task.worldRoot;
        m.instanceTransforms = task.instanceTransforms;
        m.cameraPos = task.cameraPos;
        Logger::info(str::format(
          "[", tag, "] scheduled task id=", task.identifier,
          " vsHash=0x", std::hex, m.vsHash, std::dec,
          " verts=", verts, "/", task.srcVertexCount,
          " prims=", prims, "/", task.srcPrimCount,
          " queueRemaining=after-this-pop"));
        return true;
      };

      // ============================================================
      // Scene-OBJ session bootstrap. Run BEFORE the per-kind queue
      // populations so we know the scene file path / expected task
      // count before any drain fires.
      // ============================================================
      if (objDumpRequested && (!sPiQueue.empty() || !sMergedQueue.empty())) {
        // A previous session is still draining. The per-kind blocks
        // below will log "queue not drained, ignoring" and refuse to
        // re-queue, so leave the scene file alone.
      } else if (objDumpRequested) {
        auto outDir = util::RtxFileSys::path(util::RtxFileSys::Captures);
        if (outDir.empty()) outDir = std::filesystem::path(".");
        const std::time_t t = std::time(nullptr);
        char tsBuf[32] = {};
        std::strftime(tsBuf, sizeof(tsBuf), "%Y%m%d_%H%M%S", std::localtime(&t));
        sSceneObjPath = outDir / (std::string("scene_full_f")
          + std::to_string(curFrame) + "_" + tsBuf + ".obj");
        sSceneVertexBase = 0;
        sSceneObjectCount = 0;
        sSceneDrainedTasks = 0;
        // Pre-count tasks below; we only know after queue population.
        sSceneExpectedTasks = 0;
        sSceneActive = true;
        // Open + write header. Truncates any existing file.
        if (auto init = util::createDirectoriesAndOpenFile(sSceneObjPath)) {
          *init << "# [SpawnGeomDiag.SceneObjDump] full-scene world-space dump\n"
                << "# camera=(" << cameraPos.x << "," << cameraPos.y << "," << cameraPos.z << ")\n"
                << "# frame=" << curFrame << " timestamp=" << tsBuf << "\n"
                << "# Open in Blender / MeshLab to see every PI batch + every\n"
                << "# merged-bucket TLAS instance Remix is sending to the\n"
                << "# acceleration structure builder. Each `o` group named with\n"
                << "# identifier_vsHash_matHash_inst so you can match against\n"
                << "# the per-batch / per-instance OBJ pairs in this directory.\n";
        }
        Logger::info(str::format(
          "[SpawnGeomDiag.SceneObjDump] opened scene file \"",
          sSceneObjPath.string(), "\" at frame=", curFrame));
      }

      // ============================================================
      // PI: drain ready slots, then schedule new tasks from sPiQueue.
      // ============================================================
      for (uint32_t s = 0; s < kObjRingSize; ++s) {
        ObjMeta& m = sPiMeta[s];
        if (!m.valid) continue;
        if (curFrame < m.pendingFrame + 3u) continue;
        drainSlot(sPiStaging[s], m, "SpawnGeomDiag.PiObjDump", "pi", true);
      }
      // Populate PI queue on press.
      if (objDumpRequested) {
        if (!sPiQueue.empty()) {
          Logger::info(str::format(
            "[SpawnGeomDiag.PiObjDump] queue not drained (",
            sPiQueue.size(), " tasks remaining), ignoring new request at frame=", curFrame));
        } else {
          for (size_t bi = 0; bi < m_pointInstancerBatches.size(); ++bi) {
            const auto& b = m_pointInstancerBatches[bi];
            if (b.debugSourceBlasEntry == nullptr) continue;
            if (b.transforms == nullptr) continue;
            const auto& pb = b.debugSourceBlasEntry->modifiedGeometryData.positionBuffer;
            const auto& ib = b.debugSourceBlasEntry->modifiedGeometryData.indexBuffer;
            if (pb.buffer() == nullptr || ib.buffer() == nullptr) continue;
            const uint32_t indexBytes = (ib.indexType() == VK_INDEX_TYPE_UINT32) ? 4u
                                       : (ib.indexType() == VK_INDEX_TYPE_UINT16) ? 2u : 0u;
            if (indexBytes == 0) continue;
            ObjTask task;
            task.isPi = true;
            task.posBuf = pb.buffer();
            task.posOff = pb.offsetFromSlice();
            task.vtxStride = static_cast<uint32_t>(pb.stride());
            task.idxBuf = ib.buffer();
            task.idxOff = ib.offsetFromSlice();
            task.indexBytes = indexBytes;
            task.srcVertexCount = b.debugSourceVertexCount;
            task.srcPrimCount = b.debugSourcePrimCount;
            task.blasRef = b.blasReference;
            task.vsHash = b.debugVsHash;
            task.identifier = static_cast<uint32_t>(bi);
            task.tlasType = b.tlasType;
            task.materialHash = static_cast<uint64_t>(
              b.debugSourceBlasEntry->input.getMaterialData().getHash());
            // PI worldAnchor = world-space translation of the FIRST
            // instance (objectToWorld * i2o[0]).T — gives a unique
            // spatial fingerprint per batch even when many batches
            // share the same vsHash.
            {
              const Matrix4 effective0 = b.objectToWorld * (*b.transforms)[0];
              task.worldAnchor = Vector3(effective0[3][0], effective0[3][1], effective0[3][2]);
            }
            task.worldRoot = b.objectToWorld;
            task.instanceTransforms = *b.transforms;
            task.cameraPos = cameraPos;
            sPiQueue.push_back(std::move(task));
          }
          Logger::info(str::format(
            "[SpawnGeomDiag.PiObjDump] queued ", sPiQueue.size(),
            " PI batch(es) at frame=", curFrame));
          // Lock in the PI side of the scene-session expected count
          // BEFORE PI scheduling pops anything from the queue.
          if (sSceneActive) {
            sSceneExpectedTasks += static_cast<uint32_t>(sPiQueue.size());
          }
        }
      }
      // Schedule up to kSchedulePerFrame PI tasks into free slots.
      {
        uint32_t scheduled = 0;
        for (uint32_t s = 0; s < kObjRingSize && scheduled < kSchedulePerFrame && !sPiQueue.empty(); ++s) {
          if (sPiMeta[s].valid) continue;
          if (scheduleSlot(sPiStaging[s], sPiMeta[s], sPiQueue.back(), "SpawnGeomDiag.PiObjDump")) {
            ++scheduled;
            sPiQueue.pop_back();
          } else {
            sPiQueue.pop_back();  // skip un-schedulable
          }
        }
      }

      // ============================================================
      // Merged: drain ready slots, then schedule from sMergedQueue.
      // ============================================================
      for (uint32_t s = 0; s < kObjRingSize; ++s) {
        ObjMeta& m = sMergedMeta[s];
        if (!m.valid) continue;
        if (curFrame < m.pendingFrame + 3u) continue;
        drainSlot(sMergedStaging[s], m, "SpawnGeomDiag.MergedObjDump", "merged", true);
      }
      // Populate merged queue on press — every instance of every TLAS type.
      if (objDumpRequested) {
        if (!sMergedQueue.empty()) {
          Logger::info(str::format(
            "[SpawnGeomDiag.MergedObjDump] queue not drained (",
            sMergedQueue.size(), " tasks remaining), ignoring new request at frame=", curFrame));
        } else {
          // FIX: previously iterated m_mergedInstances which has ONE
          // entry per merged-bucket BLAS (NOT per RtInstance). Each
          // merged bucket can contain MANY RtInstances with different
          // materials sharing a single BLAS — they all live in
          // m_reorderedSurfaces but only the bucket's first instance
          // was being dumped. Result: marble floor (and every other
          // non-first sub-instance of every merged bucket) was
          // silently absent from scene_full.obj.
          //
          // Now iterate m_reorderedSurfaces directly. Each entry is
          // ONE RtInstance with its own BlasEntry → its own per-
          // material geometry. Skip:
          //   - PI fanout instances (handled by the PI block above)
          //   - duplicate RtInstance pointers (split-billboard rangers
          //     can land the same RtInstance in m_reorderedSurfaces
          //     multiple times consecutively)
          std::unordered_set<RtInstance*> seenInst;
          for (size_t s = 0; s < m_reorderedSurfaces.size(); ++s) {
            RtInstance* inst = m_reorderedSurfaces[s];
            if (inst == nullptr) continue;
            // PI fanouts → covered by sPiQueue with their full instance
            // transform list. Skip here to avoid duplicate dumps.
            if (inst->surface.instancesToObject != nullptr) continue;
            if (!seenInst.insert(inst).second) continue;

            BlasEntry* blasEntry = inst->getBlas();
            if (blasEntry == nullptr) continue;
            const auto& pb = blasEntry->modifiedGeometryData.positionBuffer;
            const auto& ib = blasEntry->modifiedGeometryData.indexBuffer;
            if (pb.buffer() == nullptr || ib.buffer() == nullptr) continue;
            const uint32_t indexBytes = (ib.indexType() == VK_INDEX_TYPE_UINT32) ? 4u
                                       : (ib.indexType() == VK_INDEX_TYPE_UINT16) ? 2u : 0u;
            if (indexBytes == 0) continue;
            const uint32_t primCount = blasEntry->buildRanges.empty() ? 0u
              : blasEntry->buildRanges[0].primitiveCount;
            if (primCount == 0) continue;

            ObjTask task;
            task.isPi = false;
            task.posBuf = pb.buffer();
            task.posOff = pb.offsetFromSlice();
            task.vtxStride = static_cast<uint32_t>(pb.stride());
            task.idxBuf = ib.buffer();
            task.idxOff = ib.offsetFromSlice();
            task.indexBytes = indexBytes;
            task.srcVertexCount = blasEntry->modifiedGeometryData.vertexCount;
            task.srcPrimCount = primCount;
            task.blasRef = static_cast<uint64_t>(
              blasEntry->getLastDynamicBlas() != nullptr
                ? blasEntry->getLastDynamicBlas()->accelerationStructureReference : 0);
            task.vsHash = static_cast<uint64_t>(blasEntry->input.getTransformData().vertexShaderHash);
            task.identifier = static_cast<uint32_t>(s);
            // tlasType not directly available per-surface for merged
            // path; use Opaque as default — the OBJ header still
            // identifies the source via vsHash + matHash.
            task.tlasType = 0;
            task.materialHash = static_cast<uint64_t>(blasEntry->input.getMaterialData().getHash());
            {
              const Matrix4& o2w = inst->surface.objectToWorld;
              task.worldAnchor = Vector3(o2w[3][0], o2w[3][1], o2w[3][2]);
            }
            task.worldRoot = inst->surface.objectToWorld;
            task.instanceTransforms.resize(1);
            task.cameraPos = cameraPos;
            sMergedQueue.push_back(std::move(task));
          }
          Logger::info(str::format(
            "[SpawnGeomDiag.MergedObjDump] queued ", sMergedQueue.size(),
            " unique RtInstances from m_reorderedSurfaces (was: m_mergedInstances per-bucket)"
            " at frame=", curFrame));
          // Lock in the merged side of the scene-session expected
          // count BEFORE merged scheduling pops anything. The PI
          // contribution was already added after PI populate (above)
          // — additive so PI scheduling popping in between doesn't
          // disturb the count.
          if (sSceneActive) {
            sSceneExpectedTasks += static_cast<uint32_t>(sMergedQueue.size());
            Logger::info(str::format(
              "[SpawnGeomDiag.SceneObjDump] expecting ", sSceneExpectedTasks,
              " task(s) total"));
            if (sSceneExpectedTasks == 0) {
              // Nothing to dump; close the empty scene immediately.
              Logger::info(str::format(
                "[SpawnGeomDiag.SceneObjDump] scene complete (empty) file=\"",
                sSceneObjPath.string(), "\""));
              sSceneActive = false;
            }
          }
        }
      }
      // Schedule up to kSchedulePerFrame merged tasks into free slots.
      {
        uint32_t scheduled = 0;
        for (uint32_t s = 0; s < kObjRingSize && scheduled < kSchedulePerFrame && !sMergedQueue.empty(); ++s) {
          if (sMergedMeta[s].valid) continue;
          if (scheduleSlot(sMergedStaging[s], sMergedMeta[s], sMergedQueue.back(), "SpawnGeomDiag.MergedObjDump")) {
            ++scheduled;
            sMergedQueue.pop_back();
          } else {
            sMergedQueue.pop_back();
          }
        }
      }

      // ============================================================
      // [SpawnGeomDiag.AutoObjDump] VS-filtered automatic capture.
      //
      // Exists because Ctrl+Shift+O cannot catch geometry that is only
      // present for a frame or two: by the time a human reacts, the draw is
      // gone. Anything gated on rtx.debug.dumpVertexShaders is captured the
      // moment it appears instead.
      //
      // Critically this does NOT go through sMergedQueue. The keypress path
      // queues the whole scene and then issues only kSchedulePerFrame copies
      // per frame, so a task can be scheduled many frames after it was
      // queued. The Rc keeps the source buffer object alive across that gap,
      // but a pooled buffer that has since been recycled no longer holds the
      // geometry that was queued — you get a file full of someone else's
      // mesh. Here the GPU copy is issued in the SAME frame the geometry is
      // live, so only the readback is deferred; the bytes are frozen at copy
      // time and cannot be overwritten afterwards.
      //
      // Own ring, so a capture can never be starved by (or starve) an
      // in-flight Ctrl+Shift+O dump, and drains pass countScene=false so the
      // keypress path's scene_full.obj accounting is untouched.
      {
        const auto& autoVsSet = RtxOptions::dumpVertexShaders();
        const bool dumpAll = RtxOptions::dumpAllNewDraws();
        if (!autoVsSet.empty() || dumpAll) {
          // A fixed ring cannot satisfy "capture everything, however briefly it
          // exists". With N slots and a 3-frame readback latency the path can
          // absorb at most N meshes per 3 frames; a mesh that finds every slot
          // busy is only retried NEXT frame, which works for persistent
          // geometry and silently loses anything that lived for one frame.
          // That is why a 627-group sweep never captured VS_2904d2 (~19 frames)
          // while the targeted mode caught it fine.
          //
          // So there is no ring here. Every mesh that appears gets its own
          // staging buffer, sized to that mesh, and its copy is issued in the
          // same frame it is live — the frame budget is bytes, not slots, and
          // the byte cost of a real mesh (a few KB) is small enough that a
          // whole scene fits in one frame. Buffers are recycled through a
          // size-bucketed pool so this does not churn allocations.
          struct AutoCapture {
            Rc<DxvkBuffer> staging;
            uint32_t stagingBytes = 0;
            ObjMeta meta;
          };
          static livestate::LiveCache<std::vector<AutoCapture>> sAutoInFlight;
          static std::vector<std::pair<uint32_t, Rc<DxvkBuffer>>> sAutoPool;
          static uint64_t sAutoBytesAllocated = 0;
          static std::unordered_set<uint64_t> sAutoDumpedKeys;
          // Per source-mesh count of distinct placement variants captured by
          // the point-instancer sweep — the termination guarantee for batches
          // whose placement will not hold still.
          static std::unordered_map<uint64_t, uint32_t> sAutoPiVariants;
          static uint32_t sAutoDumpCount = 0;
          static uint32_t sAutoCapWarned = 0;
          // Only a disk/VRAM backstop for an unattended run, not a throughput
          // limit. Nothing is dropped for being "too late in the frame".
          const uint32_t kMaxAutoDumps = dumpAll ? 65536u : 4096u;
          // Host-visible staging held across the 3-frame readback window.
          // 256 MB is ~40k typical meshes in flight simultaneously; a frame
          // that somehow exceeds it defers the remainder to the next frame
          // (and says so) rather than dropping it.
          static constexpr uint64_t kAutoBytesBudget = 256ull * 1024ull * 1024ull;
          // 4 KB, not 64 KB: nearly every mesh here is a few KB, and a 64 KB
          // floor rounded them all up ~16x, burning the whole budget on a few
          // thousand small meshes and driving a host-visible allocation storm.
          static constexpr uint32_t kAutoMinBucket = 4u * 1024u;

          // Smallest power-of-two bucket that holds needBytes, clamped to the
          // 16 MB per-mesh cap (beyond that scheduleSlot truncates, as before).
          auto autoBucketFor = [](uint32_t needBytes) {
            uint32_t bucket = kAutoMinBucket;
            while (bucket < needBytes && bucket < kObjStagingBytes) {
              bucket <<= 1;
            }
            return bucket;
          };

          // Open the continuous scene file once, on the first capture attempt.
          if (!sAutoSceneActive) {
            const auto outDirScene = util::RtxFileSys::path(util::RtxFileSys::Captures);
            std::time_t tnow = std::time(nullptr);
            char tsScene[32] = {};
            std::strftime(tsScene, sizeof(tsScene), "%Y%m%d_%H%M%S", std::localtime(&tnow));
            sAutoSceneObjPath = outDirScene / (std::string("auto_scene_") + tsScene + ".obj");
            sAutoSceneVertexBase = 0;
            sAutoSceneObjectCount = 0;
            if (auto hdr = util::createDirectoriesAndOpenFile(sAutoSceneObjPath)) {
              *hdr << "# [SpawnGeomDiag.AutoScene] aggregated world-space scene\n"
                   << "# one 'g' group per distinct (vertexShader, material, mesh),"
                      " appended as each first appears\n"
                   << "# group name:"
                      " auto_<s|b><idx>_vs<vertexShaderHash>_mat<materialHash>"
                      "_v<vertexCount>_p<primCount>_inst<n>\n"
                   << "#   s = per-instance mesh, b = point-instancer batch"
                      " (inst<n> is the placement index within that batch)\n"
                   << "# To follow one of these at runtime, put its vs hash in"
                      " rtx.debug.traceVertexShaders and its v<count> in\n"
                   << "#   rtx.debug.traceVertexCounts — AS HEX. Hash-set"
                      " options parse base 16 always, so v632 must be\n"
                   << "#   written 0x278; pasting 632 silently matches nothing."
                      " Do NOT use the material\n"
                      " hash for that: it is derived from texture image\n"
                   << "#   hashes which in this fork include the image POINTER,"
                      " so it changes on every restart (measured: 0 of\n"
                   << "#   628 materials shared between two runs). mat is still"
                      " valid for joins WITHIN one run, e.g. against\n"
                   << "#   rtx-remix/onscreen_albedo_dump/manifest.txt.\n";
            }
            sAutoSceneActive = true;
            Logger::warn(str::format(
              "[AutoScene] opened \"", sAutoSceneObjPath.string(),
              "\" dumpAllNewDraws=", (dumpAll ? 1 : 0),
              " targetedVsCount=", autoVsSet.size()));
          }

          // Take a buffer for this mesh from the pool, or make one. bucket is
          // in/out: an oversized reuse reports its REAL capacity back, because
          // scheduleSlot computes truncation against it.
          auto acquireAutoStaging = [&](uint32_t& bucket) -> Rc<DxvkBuffer> {
            for (size_t i = 0; i < sAutoPool.size(); ++i) {
              if (sAutoPool[i].first != bucket) continue;
              Rc<DxvkBuffer> buf = sAutoPool[i].second;
              sAutoPool[i] = sAutoPool.back();
              sAutoPool.pop_back();
              return buf;
            }
            if (sAutoBytesAllocated + bucket > kAutoBytesBudget) {
              // At the cap the pool is all we have, and it is spread over size
              // classes — an exact-match-only policy strands a hundred 8 KB
              // buffers while a 4 KB request fails. Take the smallest pooled
              // buffer that fits instead. Without this the allocator hits the
              // budget and starts deferring meshes that the pool could serve.
              size_t best = sAutoPool.size();
              for (size_t i = 0; i < sAutoPool.size(); ++i) {
                if (sAutoPool[i].first < bucket) continue;
                if (best == sAutoPool.size() || sAutoPool[i].first < sAutoPool[best].first) {
                  best = i;
                }
              }
              if (best != sAutoPool.size()) {
                Rc<DxvkBuffer> buf = sAutoPool[best].second;
                bucket = sAutoPool[best].first;
                sAutoPool[best] = sAutoPool.back();
                sAutoPool.pop_back();
                return buf;
              }
              return Rc<DxvkBuffer>();
            }
            DxvkBufferCreateInfo info;
            info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
            info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
            info.size = bucket;
            // createBuffer THROWS on allocation failure, it does not return
            // null — an exhausted host-visible heap would otherwise take the
            // process down from inside a diagnostic. Degrade to "defer this
            // mesh" instead; the pool still has whatever is already allocated.
            Rc<DxvkBuffer> buf;
            try {
              buf = m_device->createBuffer(info,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                DxvkMemoryStats::Category::RTXBuffer,
                "[SpawnGeomDiag.AutoObjDump] staging");
            } catch (const DxvkError& e) {
              Logger::warn(str::format(
                "[AutoScene] staging allocation failed at ",
                (sAutoBytesAllocated >> 20), " MB: ", e.message()));
              return Rc<DxvkBuffer>();
            }
            if (buf.ptr() != nullptr) {
              sAutoBytesAllocated += bucket;
            }
            return buf;
          };

          // Drain first, so buffers freed this frame are reusable below.
          //
          // Capture and drain are paced separately ON PURPOSE. The copy must
          // happen in the frame the mesh is live or one-frame geometry is lost,
          // so copies are unbounded. Draining is just decode + file write of
          // bytes already frozen in staging — nothing expires, so it can be
          // spread over frames. Doing both unbounded is what stalled prepScene
          // for ~6.8 s/frame.
          // Budgeted in VERTICES WRITTEN, not tasks. A merged mesh writes its
          // vertices once; a point-instancer batch writes them once per
          // placement, so a 300-placement batch costs 300x a same-sized mesh.
          // A task count would let a handful of PI batches put millions of
          // lines through a single frame — the stall this pacing exists to
          // prevent. At least one task always drains, so one huge batch can
          // never wedge the queue.
          // 100k was too high: the scene write is one ostream << per float, so
          // 100k verts is ~300k formatting calls and measured ~400 ms/frame.
          // 25k keeps a drain frame near 100 ms worst case and still clears a
          // large backlog in a few seconds.
          static constexpr uint32_t kAutoDrainVertsPerFrame = 25000;
          uint32_t drainedVerts = 0;
          uint32_t drainedTasks = 0;
          for (size_t i = 0; i < sAutoInFlight.size(); ) {
            AutoCapture& cap = sAutoInFlight[i];
            if (cap.meta.valid && curFrame < cap.meta.pendingFrame + 3u) {
              ++i;
              continue;
            }
            if (drainedTasks != 0 && drainedVerts >= kAutoDrainVertsPerFrame) {
              break;
            }
            ++drainedTasks;
            drainedVerts += cap.meta.vertexCount *
              std::max<uint32_t>(1u, static_cast<uint32_t>(cap.meta.instanceTransforms.size()));
            if (cap.meta.valid) {
              drainSlot(cap.staging, cap.meta, "SpawnGeomDiag.AutoObjDump", "auto", false,
                        /*perMeshFiles*/ false);
            }
            sAutoPool.emplace_back(cap.stagingBytes, cap.staging);
            // Guard the self-move when draining the last element.
            if (i + 1 != sAutoInFlight.size()) {
              sAutoInFlight[i] = std::move(sAutoInFlight.back());
            }
            sAutoInFlight.pop_back();
          }

          uint32_t autoDeferredBytes = 0;   // wanted a copy, no budget left this frame
          uint32_t autoUncapturable = 0;    // no readable position/index source at all
          uint32_t autoSkippedPi = 0;       // routed to the PI batch sweep below
          bool autoBarrierEmitted = false;

          // Mixed rather than XOR-folded: a plain XOR of two 64-bit hashes
          // with two small counts collides easily, and a collision here is
          // indistinguishable from "that mesh never appeared" — the exact
          // failure mode this capture exists to rule out.
          auto mixKey = [](uint64_t h, uint64_t v) {
            h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 27; h *= 0x94d049bb133111ebull;
            return h ^ (h >> 31);
          };

          // One barrier ahead of the frame's whole batch of copies.
          auto emitAutoBarrierOnce = [&]() {
            if (autoBarrierEmitted) return;
            autoBarrierEmitted = true;
            ctx->emitMemoryBarrier(0,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_TRANSFER_READ_BIT);
          };

          std::unordered_set<RtInstance*> seenAuto;
          for (size_t s = 0; s < m_reorderedSurfaces.size() && sAutoDumpCount < kMaxAutoDumps; ++s) {
            RtInstance* inst = m_reorderedSurfaces[s];
            if (inst == nullptr) continue;
            // Point-instancer fanout is not expressible per-instance (the
            // placement list lives on the batch). Skipped HERE and picked up by
            // the batch sweep further down, so this counter is a routing tally,
            // not a miss.
            if (inst->surface.instancesToObject != nullptr) { ++autoSkippedPi; continue; }
            if (!seenAuto.insert(inst).second) continue;

            BlasEntry* blasEntry = inst->getBlas();
            if (blasEntry == nullptr) continue;
            const uint64_t vsH =
              static_cast<uint64_t>(blasEntry->input.getTransformData().vertexShaderHash);
            // dumpAllNewDraws widens the net to everything; the targeted set
            // keeps working exactly as before and is still honoured on its own.
            if (!dumpAll && autoVsSet.count(vsH) == 0) continue;

            // These are the only true misses left: geometry with no readable
            // position/index source. Counted and reported so "everything was
            // captured" is a measurement rather than an assumption.
            const auto& pb = blasEntry->modifiedGeometryData.positionBuffer;
            const auto& ib = blasEntry->modifiedGeometryData.indexBuffer;
            if (pb.buffer() == nullptr || ib.buffer() == nullptr) { ++autoUncapturable; continue; }
            const uint32_t indexBytes = (ib.indexType() == VK_INDEX_TYPE_UINT32) ? 4u
                                       : (ib.indexType() == VK_INDEX_TYPE_UINT16) ? 2u : 0u;
            if (indexBytes == 0) { ++autoUncapturable; continue; }
            const uint32_t primCount = blasEntry->buildRanges.empty() ? 0u
              : blasEntry->buildRanges[0].primitiveCount;
            if (primCount == 0) { ++autoUncapturable; continue; }

            const uint64_t matH =
              static_cast<uint64_t>(blasEntry->input.getMaterialData().getHash());
            const uint32_t vtxCount = blasEntry->modifiedGeometryData.vertexCount;

            // Identity is (material, vertexCount, primCount), NOT the BlasEntry
            // pointer: this VS is rebuilt into a fresh BlasEntry every frame and
            // pointers get recycled, so a pointer key would re-dump the same
            // mesh forever and a pointer-equality key would wrongly merge
            // different meshes. This keys on the mesh itself, so each distinct
            // sub-mesh is written once however many frames it flickers for.
            const uint64_t key = mixKey(mixKey(mixKey(vsH, matH), vtxCount), primCount);
            if (sAutoDumpedKeys.count(key) != 0) continue;

            ObjTask task;
            task.isPi = false;
            task.posBuf = pb.buffer();
            task.posOff = pb.offsetFromSlice();
            task.vtxStride = static_cast<uint32_t>(pb.stride());
            task.idxBuf = ib.buffer();
            task.idxOff = ib.offsetFromSlice();
            task.indexBytes = indexBytes;
            task.srcVertexCount = vtxCount;
            task.srcPrimCount = primCount;
            task.blasRef = static_cast<uint64_t>(
              blasEntry->getLastDynamicBlas() != nullptr
                ? blasEntry->getLastDynamicBlas()->accelerationStructureReference : 0);
            task.vsHash = vsH;
            task.identifier = static_cast<uint32_t>(s);
            task.tlasType = 0;
            task.materialHash = matH;
            {
              const Matrix4& o2w = inst->surface.objectToWorld;
              task.worldAnchor = Vector3(o2w[3][0], o2w[3][1], o2w[3][2]);
            }
            task.worldRoot = inst->surface.objectToWorld;
            task.instanceTransforms.resize(1);
            task.cameraPos = cameraPos;

            // Same-frame copy into a buffer sized for THIS mesh. No slot to
            // wait for, so a mesh that is only alive for one frame is still
            // copied during that frame. The key is only marked consumed on a
            // successful schedule, so anything deferred by the byte budget is
            // retried next frame instead of being lost.
            const uint32_t needBytes =
              vtxCount * static_cast<uint32_t>(pb.stride()) + primCount * 3u * indexBytes;
            uint32_t bucket = autoBucketFor(needBytes);
            Rc<DxvkBuffer> staging = acquireAutoStaging(bucket);
            if (staging.ptr() == nullptr) {
              ++autoDeferredBytes;
              continue;
            }

            emitAutoBarrierOnce();

            AutoCapture cap;
            cap.staging = staging;
            cap.stagingBytes = bucket;
            if (scheduleSlot(cap.staging, cap.meta, task, "SpawnGeomDiag.AutoObjDump", bucket,
                             /*emitBarrier*/ false)) {
              sAutoDumpedKeys.insert(key);
              ++sAutoDumpCount;
              sAutoInFlight.emplace_back(std::move(cap));
              Logger::info(str::format(
                "[SpawnGeomDiag.AutoObjDump] captured vs=0x", std::hex, vsH,
                " mat=0x", matH, std::dec,
                " verts=", vtxCount, " prims=", primCount,
                " surfIdx=", s, " frame=", curFrame,
                " (", sAutoDumpCount, "/", kMaxAutoDumps, ")"));
            } else {
              // Task was unschedulable (never the buffer's fault here) —
              // give the staging buffer straight back to the pool.
              sAutoPool.emplace_back(bucket, staging);
            }
          }

          // ----------------------------------------------------------
          // Point-instancer fanout.
          //
          // The per-instance walk above cannot express these: one RtInstance
          // stands in for a whole batch and the placement list lives on the
          // batch, not on the instance, so those instances were skipped and
          // merely counted. In this scene that was ~875 instances per frame
          // against ~1250 total — most of the scene never reached the OBJ,
          // which is why a group found in Blender could disagree with the
          // vertex shader that actually reaps.
          //
          // Source is m_pointInstancerBatches, the same data the Ctrl+Shift+O
          // pi path builds its tasks from. isPi=true makes drainSlot bake
          // objectToWorld * i2o[N] per instance, so every placement lands in
          // the scene file as its own group.
          uint32_t autoPiCaptured = 0;
          for (size_t bi = 0;
               bi < m_pointInstancerBatches.size() && sAutoDumpCount < kMaxAutoDumps; ++bi) {
            const auto& b = m_pointInstancerBatches[bi];
            if (b.debugSourceBlasEntry == nullptr || b.transforms == nullptr
                || b.transforms->empty()) {
              ++autoUncapturable;
              continue;
            }
            const uint64_t vsH = static_cast<uint64_t>(b.debugVsHash);
            if (!dumpAll && autoVsSet.count(vsH) == 0) continue;

            const auto& pb = b.debugSourceBlasEntry->modifiedGeometryData.positionBuffer;
            const auto& ib = b.debugSourceBlasEntry->modifiedGeometryData.indexBuffer;
            if (pb.buffer() == nullptr || ib.buffer() == nullptr) { ++autoUncapturable; continue; }
            const uint32_t indexBytes = (ib.indexType() == VK_INDEX_TYPE_UINT32) ? 4u
                                       : (ib.indexType() == VK_INDEX_TYPE_UINT16) ? 2u : 0u;
            if (indexBytes == 0) { ++autoUncapturable; continue; }
            if (b.debugSourcePrimCount == 0) { ++autoUncapturable; continue; }

            const uint64_t matH = static_cast<uint64_t>(
              b.debugSourceBlasEntry->input.getMaterialData().getHash());
            const Matrix4 effective0 = b.objectToWorld * (*b.transforms)[0];

            // Two batches can share one source mesh and scatter it over
            // different parts of the map, so the key carries placement as well
            // as mesh identity — but placement is the part that will not hold
            // still, and an unstable key means capturing the same batch
            // forever. Measured: 956 captures over ~210 frames against a steady
            // 86 batches, ~11x redundant, and the endless re-drain held
            // prepScene at ~400 ms/frame.
            //
            // Two things were wrong. Instance count is a per-frame property —
            // GPU culling changes it constantly — not identity, so it is out of
            // the key entirely. And a 1-unit anchor quantum re-keys anything
            // that so much as drifts; 64 units is coarse enough to ignore
            // jitter while still separating genuinely distinct clusters.
            const uint64_t meshKey = mixKey(mixKey(mixKey(vsH, matH),
                                                   b.debugSourceVertexCount),
                                            b.debugSourcePrimCount);
            auto quantAnchor = [](float v) {
              return static_cast<uint64_t>(static_cast<int64_t>(std::floor(v / 64.0f)));
            };
            uint64_t key = mixKey(meshKey, quantAnchor(effective0[3][0]));
            key = mixKey(key, quantAnchor(effective0[3][1]));
            key = mixKey(key, quantAnchor(effective0[3][2]));
            if (sAutoDumpedKeys.count(key) != 0) continue;

            // Backstop: even with a stable key, a genuinely roaming instancer
            // would mint a new cell every so often and capture forever. Cap the
            // distinct placement variants per source mesh so the sweep is
            // guaranteed to terminate. 8 keeps separate clusters of the same
            // asset while bounding the worst case.
            static constexpr uint32_t kMaxPiVariantsPerMesh = 8;
            uint32_t& variants = sAutoPiVariants[meshKey];
            if (variants >= kMaxPiVariantsPerMesh) {
              if (variants == kMaxPiVariantsPerMesh) {
                ++variants;  // log once, then stay quiet
                Logger::warn(str::format(
                  "[AutoScene] point-instancer mesh vs=0x", std::hex, vsH,
                  " mat=0x", matH, std::dec,
                  " hit the ", kMaxPiVariantsPerMesh,
                  "-placement cap — further placements of it are NOT captured"));
              }
              continue;
            }

            ObjTask task;
            task.isPi = true;
            task.posBuf = pb.buffer();
            task.posOff = pb.offsetFromSlice();
            task.vtxStride = static_cast<uint32_t>(pb.stride());
            task.idxBuf = ib.buffer();
            task.idxOff = ib.offsetFromSlice();
            task.indexBytes = indexBytes;
            task.srcVertexCount = b.debugSourceVertexCount;
            task.srcPrimCount = b.debugSourcePrimCount;
            task.blasRef = b.blasReference;
            task.vsHash = vsH;
            task.identifier = static_cast<uint32_t>(bi);
            task.tlasType = b.tlasType;
            task.materialHash = matH;
            task.worldAnchor =
              Vector3(effective0[3][0], effective0[3][1], effective0[3][2]);
            task.worldRoot = b.objectToWorld;
            task.instanceTransforms = *b.transforms;
            task.cameraPos = cameraPos;

            const uint32_t needBytes =
              b.debugSourceVertexCount * static_cast<uint32_t>(pb.stride())
              + b.debugSourcePrimCount * 3u * indexBytes;
            uint32_t bucket = autoBucketFor(needBytes);
            Rc<DxvkBuffer> staging = acquireAutoStaging(bucket);
            if (staging.ptr() == nullptr) {
              ++autoDeferredBytes;
              continue;
            }

            emitAutoBarrierOnce();

            AutoCapture cap;
            cap.staging = staging;
            cap.stagingBytes = bucket;
            if (scheduleSlot(cap.staging, cap.meta, task, "SpawnGeomDiag.AutoObjDump", bucket,
                             /*emitBarrier*/ false)) {
              sAutoDumpedKeys.insert(key);
              ++variants;
              ++sAutoDumpCount;
              ++autoPiCaptured;
              sAutoInFlight.emplace_back(std::move(cap));
            } else {
              sAutoPool.emplace_back(bucket, staging);
            }
          }
          if (autoPiCaptured != 0) {
            Logger::warn(str::format(
              "[AutoScene] frame=", curFrame,
              " capturedPointInstancerBatches=", autoPiCaptured,
              " (of ", m_pointInstancerBatches.size(), " batches this frame)"));
          }

          // Report anything this frame could NOT capture. "[SpawnGeomDiag." is
          // denylisted in log.cpp, so this has to use the [AutoScene] prefix
          // and Logger::warn to reach the log at all.
          // Throttled: some geometry has no mappable source every single
          // frame, and a per-frame warn at 60 fps would bury the log.
          static uint32_t sAutoLastMissReport = 0;
          if ((autoDeferredBytes != 0 || autoUncapturable != 0 || autoSkippedPi != 0) &&
              (sAutoLastMissReport == 0 || curFrame >= sAutoLastMissReport + 60u)) {
            sAutoLastMissReport = curFrame;
            Logger::warn(str::format(
              "[AutoScene] frame=", curFrame,
              " deferredNoBudget=", autoDeferredBytes,
              " unreadableSource=", autoUncapturable,
              " pointInstancerViaBatchSweep=", autoSkippedPi,
              " inFlight=", sAutoInFlight.size(),
              " stagingMB=", (sAutoBytesAllocated >> 20)));
          }
          if (sAutoDumpCount >= kMaxAutoDumps && sAutoCapWarned == 0) {
            sAutoCapWarned = 1;
            Logger::warn(str::format(
              "[AutoScene] capture cap reached (", kMaxAutoDumps,
              ") — further distinct meshes will NOT be captured"));
          }
        }
      }

      // ============================================================
      // [MeshTrace] — follow specific meshes frame by frame.
      //
      // Identity is (vertexShaderHash, vertexCount), because both survive a
      // restart. The material hash does NOT: it is built from texture image
      // hashes and DxvkImage::setHash is fed the image pointer in this fork
      // (d3d11_rtx.cpp ImgHashKey), so material hashes are regenerated every
      // launch — 0 of 628 shared between two runs of the same scene. A
      // mat-keyed trace could never fire on a hash read out of a previous
      // run's capture, which is exactly what happened the first time.
      //
      // A VS alone draws several unrelated meshes; adding vertexCount pins one
      // of them, and both numbers are printed in the auto_scene group names.
      // traceMaterials still works for within-run joins and ANDs with these.
      //
      // Because the key is material-independent, a material re-hash under a
      // stable mesh becomes visible as an event rather than as a spurious
      // disappearance — see MATERIAL REHASHED below. That is a direct test of
      // whether re-streamed textures are what breaks instance matching.
      //
      // m_reorderedSurfaces is the set actually handed to the TLAS this frame,
      // so absence from this walk IS the drop — no inference needed. That is
      // the question this answers that the OBJ cannot: the OBJ proves a mesh
      // existed at least once, this says which frames it existed in.
      {
        // One-shot. Two crashes so far produced nothing but a Windows event-log
        // entry; this makes the next one name its own faulting site.
        crashprobe::ensureInstalled();

        // Unconditional: if the option is cleared at runtime the block below
        // stops running, and a filter left armed would keep the submit threads
        // recording into tables nobody drains any more.
        meshtrace::refreshFilter();

        const auto& traceMats = RtxOptions::traceMaterials();
        const auto& traceVs = RtxOptions::traceVertexShaders();
        const auto& traceVc = RtxOptions::traceVertexCounts();
        if (!traceMats.empty() || !traceVs.empty() || !traceVc.empty()) {
          struct MatState {
            uint32_t lastSeenFrame = 0;
            uint32_t lastCount = 0;
            uint32_t lastDetailFrame = 0;
            uint64_t lastMat = 0;
            uint64_t lastVs = 0;
            uint32_t lastVerts = 0;
            // Last world position, quantised. A static prop that switches LOD
            // changes vertexCount, so it leaves this trace's (vs,vertexCount)
            // identity and reads as DROPPED + a separate first sighting even
            // though nothing disappeared. Position is what actually persists
            // across an LOD swap, so it is what distinguishes the two.
            uint64_t lastPosKey = 0;
            Vector3 lastPos;
            // Raw draw index count (input geometry, NOT the post-processed
            // BLAS prim count) — the only value that joins to the D3D11 side.
            uint32_t lastIndexCount = 0;
            bool everSeen = false;
          };
          static livestate::LiveCache<std::unordered_map<uint64_t, MatState>> sTraceState;
          static bool sTraceEverMatched = false;
          static uint32_t sTraceNoMatchReport = 0;
          std::unordered_map<uint64_t, uint32_t> seenThisFrame;
          // TLAS-side vertex total for the traced shaders, to subtract against
          // the submitted total the call-site census carries. Submission is
          // measured flat (still frames: median 1227 quads, p05-p95 1206-1355),
          // so a TLAS side that is NOT flat localises the loss inside Remix --
          // and unlike every per-identity count tried before it, a vertex total
          // cannot be moved by the batcher regrouping the same quads.
          uint64_t tlasTracedVerts = 0;
          uint32_t tlasTracedInstances = 0;
          std::unordered_map<uint64_t, uint64_t> matThisFrame;

          // Submission-side funnel for this frame (see rtx_mesh_trace.h).
          // Drained every frame whether or not anything matched, so a stale
          // frame's counts can never be attributed to the next one.
          meshtrace::Table funnel;
          meshtrace::snapshotAndClear(funnel);
          // Stage 0, keyed on (vs, primCount) — see rtx_mesh_trace.h.
          meshtrace::Table d3dDraws;
          meshtrace::snapshotDrawsAndClear(d3dDraws);
          // Game-side call-site census, drained on a DELIBERATE TWO-FRAME DELAY.
          //
          // Draining curFrame directly was wrong and the measurement said so:
          // tracedDraws averaged 12.3 while elsewhere averaged 22.5, and
          // 12.3 + 22.5 = 34.8 against tlasInst 34.3 -- i.e. the frame's draws
          // existed but were split across two buckets, because the submit
          // thread's stamp (g_remixFrameId, published at EndFrame) advances
          // partway through this thread's frame. Worse, retiring buckets at or
          // below the requested frame then DELETED the late arrivals before
          // they were ever counted: cumulative submit came out 22x under the
          // TLAS side. The draws were never missing, the drain was just early.
          //
          // Two frames back is past the point where any bucket can still
          // receive draws (held is measured at ~1.89 live buckets, so N-2 is
          // settled). The report is emitted under the frame it DESCRIBES, so
          // this line's f= is two behind the [MeshTrace] FRAME SUMMARY printed
          // in the same iteration -- join on the f= VALUE, not on adjacency.
          //
          // Completeness is verifiable rather than assumed: if the delay is
          // sufficient, tracedDraws on this line should now match tlasInst for
          // the same frame (~34), and elsewhere should fall to about one
          // frame's draws. If tracedDraws is still short, increase the delay.
          constexpr uint32_t kCallSiteDelay = 2u;

          // TLAS totals are computed for curFrame below, but the line reports
          // frame curFrame-2, so they have to be held. Small ring, indexed by
          // frame, with the frame stored so a stale slot can never be read as
          // current (a plain "previous value" variable would silently pair the
          // wrong frames whenever the counter skips).
          struct TlasSnap { uint32_t frame = UINT32_MAX; uint64_t verts = 0; uint32_t inst = 0; };
          static TlasSnap sTlasRing[8];

          const bool haveDelayed = (curFrame >= kCallSiteDelay);
          const uint32_t csFrame = haveDelayed ? (curFrame - kCallSiteDelay) : curFrame;
          meshtrace::CallSiteDrain callSiteDrain;
          if (haveDelayed) {
            meshtrace::drainCallSites(csFrame, callSiteDrain);
          }
          const meshtrace::CallSiteTable& callSites = callSiteDrain.rows;

          // Coincident-geometry detection. Two draws at the same world
          // position with the same vertex and primitive counts are the same
          // mesh submitted twice; observed on these shaders (surfIdx 797/812
          // and 798/818 at f=16005, identical pos/extent/v/p, different vs,
          // mat and BLAS). Two overlapping alpha surfaces z-fight, so this is
          // a candidate for the visible artifact in its own right.
          struct PlacementRec { uint64_t vs; uint64_t mat; uint32_t verts; uint32_t prims; size_t surf; };
          std::unordered_map<uint64_t, PlacementRec> placements;
          static std::unordered_set<uint64_t> sCoincidentReported;

          // Who is standing at each world cell this frame, regardless of which
          // mesh they are. Used to tell an LOD/mesh swap apart from a real
          // disappearance: same spot still occupied by a different mesh means
          // the object never went anywhere.
          std::unordered_map<uint64_t, std::vector<uint32_t>> occupantsByCell;
          auto posCellKey = [](const Vector3& p) {
            // 4-unit cells: tight enough that neighbouring props do not share
            // one, loose enough to survive sub-unit jitter between LODs.
            const int64_t x = static_cast<int64_t>(std::floor(p.x / 4.0f));
            const int64_t y = static_cast<int64_t>(std::floor(p.y / 4.0f));
            const int64_t z = static_cast<int64_t>(std::floor(p.z / 4.0f));
            uint64_t h = static_cast<uint64_t>(x) * 73856093ull
                       ^ static_cast<uint64_t>(y) * 19349663ull
                       ^ static_cast<uint64_t>(z) * 83492791ull;
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 27; h *= 0x94d049bb133111ebull;
            return h ^ (h >> 31);
          };

          // Heartbeat cadence for the position/scale lines. Transitions are
          // never throttled — those are the drop evidence.
          static constexpr uint32_t kTraceDetailEveryNFrames = 30;
          static constexpr uint32_t kTraceMaxDetailPerMat = 4;

          auto traceKey = [](uint64_t vs, uint32_t verts) {
            uint64_t h = vs ^ (0x9e3779b97f4a7c15ull + (uint64_t(verts) << 1));
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ull;
            h ^= h >> 27; h *= 0x94d049bb133111ebull;
            return h ^ (h >> 31);
          };

          // NV-DXVK 2026-07-30: occupancy MUST be gathered over EVERY instance,
          // not just the traced ones.
          //
          // Bug this fixes: occupantsByCell used to be filled inside the filtered
          // loop below, after the `traceVs` continue. So despite its comment
          // ("regardless of which mesh they are") it only ever contained the
          // traced shaders. Any prop replaced by geometry drawn with a DIFFERENT
          // vertex shader left the map empty at that cell and was counted as
          // trulyGone -- the exact LOD swap the swap-check exists to exclude.
          //
          // That is not hypothetical here: 0x29382bf838fda043 is the impostor-
          // card VS, i.e. the FAR-LOD form of props whose near LOD is drawn by
          // another shader. Every mesh<->impostor transition left the traced set
          // and scored as a drop. It plausibly accounts for much of the trulyGone
          // signal, and every engine-side probe (main pass, gather, prepass) came
          // back clean partly because for those meshes nothing was dropped.
          //
          // Tradeoff, stated: with all instances in the map, unrelated geometry
          // within the same 4-unit cell can now mask a REAL drop as a swap. 4
          // units is tight enough that this should be rare, and under-reporting a
          // drop is the safer error than manufacturing one -- a false drop sends
          // the investigation into the engine, as it just did.
          for (size_t s = 0; s < m_reorderedSurfaces.size(); ++s) {
            RtInstance* occInst = m_reorderedSurfaces[s];
            if (occInst == nullptr) continue;
            BlasEntry* occBlas = occInst->getBlas();
            if (occBlas == nullptr) continue;
            const Matrix4& occO2w = occInst->surface.objectToWorld;
            const Vector3 occPos(occO2w[3][0], occO2w[3][1], occO2w[3][2]);
            occupantsByCell[posCellKey(occPos)].push_back(
              occBlas->modifiedGeometryData.vertexCount);
          }

          for (size_t s = 0; s < m_reorderedSurfaces.size(); ++s) {
            RtInstance* inst = m_reorderedSurfaces[s];
            if (inst == nullptr) continue;
            BlasEntry* blasEntry = inst->getBlas();
            if (blasEntry == nullptr) continue;
            const uint64_t matH =
              static_cast<uint64_t>(blasEntry->input.getMaterialData().getHash());
            const uint64_t vsH =
              static_cast<uint64_t>(blasEntry->input.getTransformData().vertexShaderHash);
            const uint32_t vtxCount = blasEntry->modifiedGeometryData.vertexCount;

            // Empty sets are wildcards, so any one of the three can be used
            // alone and they narrow when combined.
            if (!traceVs.empty() && traceVs.count(vsH) == 0) continue;
            if (!traceVc.empty() && traceVc.count(static_cast<uint64_t>(vtxCount)) == 0) continue;
            if (!traceMats.empty() && traceMats.count(matH) == 0) continue;

            // Counted per INSTANCE, matching the submit side's per-DRAW count.
            // If Remix ever instances several draws onto one BlasEntry the two
            // stop being directly comparable, so tlasInst is printed alongside
            // and can be checked against the census's draw total rather than
            // the difference being read as loss.
            tlasTracedVerts += vtxCount;
            ++tlasTracedInstances;

            const uint64_t key = traceKey(vsH, vtxCount);
            const uint32_t nth = seenThisFrame[key]++;
            matThisFrame[key] = matH;
            sTraceEverMatched = true;
            MatState& st = sTraceState[key];
            st.lastVs = vsH;
            st.lastVerts = vtxCount;

            const Matrix4& o2w = inst->surface.objectToWorld;
            const Vector3 pos(o2w[3][0], o2w[3][1], o2w[3][2]);

            st.lastPosKey = posCellKey(pos);
            st.lastPos = pos;
            st.lastIndexCount = blasEntry->input.getGeometryData().indexCount;
            // (occupantsByCell is now filled by the unfiltered pass above -- it
            // must see every shader, not just the traced ones.)

            // Coincidence check runs for EVERY matched instance, ahead of the
            // heartbeat gate — a duplicate that only appears on non-detail
            // frames still matters. Reported once per pair.
            {
              const uint32_t primCountC = blasEntry->buildRanges.empty() ? 0u
                : blasEntry->buildRanges[0].primitiveCount;
              uint64_t pk = traceKey(
                static_cast<uint64_t>(static_cast<int64_t>(pos.x)) * 73856093ull
                ^ static_cast<uint64_t>(static_cast<int64_t>(pos.y)) * 19349663ull
                ^ static_cast<uint64_t>(static_cast<int64_t>(pos.z)) * 83492791ull,
                vtxCount);
              pk = traceKey(pk, primCountC);
              const auto ins = placements.emplace(
                pk, PlacementRec{ vsH, matH, vtxCount, primCountC, s });
              if (!ins.second) {
                const PlacementRec& prev = ins.first->second;
                // Same mesh at the same place from a different shader or
                // material — not simply the same instance seen twice.
                if ((prev.vs != vsH || prev.mat != matH)
                    && sCoincidentReported.insert(pk).second) {
                  Logger::warn(str::format(
                    "[MeshTrace] f=", curFrame,
                    " COINCIDENT DUPLICATE at pos=(", pos.x, ",", pos.y, ",", pos.z, ")",
                    " v", vtxCount, " p", primCountC,
                    " — surfIdx=", prev.surf, " vs=0x", std::hex, prev.vs,
                    " mat=0x", prev.mat, std::dec,
                    "  AND  surfIdx=", s, " vs=0x", std::hex, vsH,
                    " mat=0x", matH, std::dec,
                    " (two overlapping copies of one mesh)"));
                }
              }
            }

            const bool detailFrame =
              (st.lastDetailFrame == 0) ||
              (curFrame >= st.lastDetailFrame + kTraceDetailEveryNFrames);
            if (!detailFrame || nth >= kTraceMaxDetailPerMat) continue;

            // Column lengths are the per-axis scale baked into the transform.
            // Logged per axis, not as one number: a non-uniform or x1000
            // reprojection scale is exactly what distinguishes a world mesh
            // from a reprojected sub-view/3D-skybox one.
            const Vector3 scale(
              length(Vector3(o2w[0][0], o2w[0][1], o2w[0][2])),
              length(Vector3(o2w[1][0], o2w[1][1], o2w[1][2])),
              length(Vector3(o2w[2][0], o2w[2][1], o2w[2][2])));

            const AxisAlignedBoundingBox& obb =
              blasEntry->input.getGeometryData().boundingBox;
            const Vector3 objExtent = obb.isValid()
              ? Vector3(obb.maxPos.x - obb.minPos.x,
                        obb.maxPos.y - obb.minPos.y,
                        obb.maxPos.z - obb.minPos.z)
              : Vector3(0.0f, 0.0f, 0.0f);
            const Vector3 centroid = obb.getTransformedCentroid(o2w);
            const Vector3 toCam(centroid.x - cameraPos.x,
                                centroid.y - cameraPos.y,
                                centroid.z - cameraPos.z);
            const float distToCam = std::sqrt(
              toCam.x * toCam.x + toCam.y * toCam.y + toCam.z * toCam.z);

            const uint32_t primCount = blasEntry->buildRanges.empty() ? 0u
              : blasEntry->buildRanges[0].primitiveCount;

            // One stage-0 lookup, reused for both the count and its confidence.
            const meshtrace::DrawAttrib d3dAttr = meshtrace::lookupDraw(
              d3dDraws, meshtrace::makeKey(
                vsH, blasEntry->input.getGeometryData().indexCount));

            Logger::warn(str::format(
              "[MeshTrace] f=", curFrame,
              " vs=0x", std::hex, vsH,
              " mat=0x", matH,
              " propId=0x", static_cast<uint64_t>(inst->getStablePropId()), std::dec,
              " #", nth,
              " surfIdx=", s,
              " pos=(", pos.x, ",", pos.y, ",", pos.z, ")",
              " scale=(", scale.x, ",", scale.y, ",", scale.z, ")",
              " objExtent=(", objExtent.x, ",", objExtent.y, ",", objExtent.z, ")",
              " centroid=(", centroid.x, ",", centroid.y, ",", centroid.z, ")",
              " distToCam=", distToCam,
              " verts=", blasEntry->modifiedGeometryData.vertexCount,
              " prims=", primCount,
              // Control for the stage-0 join. The D3D11 side keys on
              // indexCount/3 and this side on buildRanges[0].primitiveCount;
              // if those ever disagree the join silently returns 0 and a
              // present mesh would look un-drawn. Printing it on frames where
              // the mesh IS present is what proves the join works, so a 0 on a
              // drop frame can be trusted to mean something.
              " idx=", blasEntry->input.getGeometryData().indexCount,
              // variants= is the attribution confidence for d3d11Draws, NOT a
              // second measurement. 1 means that key carried exactly one draw
              // range this frame, so the count is this mesh's. >1 means the
              // count is a SUM over that many distinct draws sharing
              // (vs, indexCount) and cannot be attributed to this mesh at all.
              // See rtx_mesh_trace.h Counts.
              " d3d11Draws=", d3dAttr.draws,
              " variants=", d3dAttr.variants, (d3dAttr.overflow ? "+" : ""),
              " blasPtr=0x", std::hex, reinterpret_cast<uintptr_t>(blasEntry), std::dec,
              " lastUpd=", inst->getFrameLastUpdated(),
              " age=", (curFrame - inst->getFrameLastUpdated()),
              " inFrustum=", (inst->censusInFrustum() ? 1 : 0),
              " ignAC=", (inst->testCategoryFlags(InstanceCategories::IgnoreAntiCulling) ? 1 : 0)));
          }

          uint32_t frameDropped = 0, frameAppeared = 0, frameSwapped = 0;
          static Vector3 sPrevCamPos { 0.0f, 0.0f, 0.0f };

          // Presence/absence pass. Walks every key EVER matched, not the option
          // set: with three AND-ed filters the expected set is a cross product
          // that cannot be enumerated, and a mesh only becomes interesting once
          // it has been seen at least once anyway.
          for (auto& entry : sTraceState) {
            MatState& st = entry.second;
            const auto it = seenThisFrame.find(entry.first);
            const uint32_t count = (it != seenThisFrame.end()) ? it->second : 0u;
            const uint64_t matNow = count > 0 ? matThisFrame[entry.first] : st.lastMat;

            auto ident = [&]() {
              return str::format(
                " vs=0x", std::hex, st.lastVs, std::dec, " v", st.lastVerts);
            };

            if (count > 0 && (st.lastDetailFrame == 0
                              || curFrame >= st.lastDetailFrame + kTraceDetailEveryNFrames)) {
              st.lastDetailFrame = curFrame;
            }

            // Submission-side counts for this same mesh identity this frame.
            const auto fIt = funnel.find(entry.first);
            const meshtrace::Counts* fc = (fIt != funnel.end()) ? &fIt->second : nullptr;
            // Stage-0 count plus the confidence in attributing it to THIS mesh.
            // variants>1 means (vs, indexCount) was shared by that many distinct
            // draw ranges this frame, so d3d11Draws is a sum and decides nothing
            // -- the state the 2026-07-30 "DISCARDED INSIDE" verdicts were in
            // without anyone being able to see it. See rtx_mesh_trace.h Counts.
            const meshtrace::DrawAttrib dAttr = meshtrace::lookupDraw(
              d3dDraws, meshtrace::makeKey(st.lastVs, st.lastIndexCount));
            auto funnelStr = [&]() {
              if (fc == nullptr) {
                // Nothing reached SceneManager — precisely the case where the
                // game-side count decides the verdict, so it must be shown.
                return str::format(
                  " d3d11Draws=", dAttr.draws,
                  " variants=", dAttr.variants, (dAttr.overflow ? "+" : ""),
                  (dAttr.attributable() ? "" : " *KEY-SHARED-VERDICT-UNSAFE*"),
                  " (idx", st.lastIndexCount, ") geoDeriv=0 batched=0 batchEmit=0 submitted=0");
              }
              return str::format(
                " d3d11Draws=", dAttr.draws,
                " variants=", dAttr.variants, (dAttr.overflow ? "+" : ""),
                (dAttr.attributable() ? "" : " *KEY-SHARED-VERDICT-UNSAFE*"),
                " (idx", st.lastIndexCount, ")",
                // geoDeriv/batched/batchEmit sit BEFORE submitted because that is
                // the real pipeline order under rtx.batchSubmitDrawStages.
                // geoDeriv is the earliest IDENTITY-keyed observation -- unlike
                // d3d11Draws it names a mesh, not a draw shape.
                " geoDeriv=", fc->stage[(size_t)meshtrace::Stage::GeometryDerived],
                " batched=", fc->stage[(size_t)meshtrace::Stage::Batched],
                " batchEmit=", fc->stage[(size_t)meshtrace::Stage::BatchEmitted],
                " submitted=", fc->stage[(size_t)meshtrace::Stage::Submitted],
                " procDcs=", fc->stage[(size_t)meshtrace::Stage::ProcessDcs],
                " blas=", fc->stage[(size_t)meshtrace::Stage::BlasReady],
                " instMade=", fc->stage[(size_t)meshtrace::Stage::InstanceMade],
                " instNull=", fc->stage[(size_t)meshtrace::Stage::InstanceNull]);
            };

            if (count == 0) {
              // Only the first frame of an absence is logged, plus the gap
              // length on return — a per-frame "still missing" line would bury
              // the transitions that matter.
              if (st.everSeen && st.lastCount != 0) {
                // Name the stage it died at instead of leaving "absent" to be
                // interpreted. This is the whole point of the funnel: the
                // per-shader [BulkPush] census can never attribute a loss to
                // one mesh, and two rounds were spent inferring around that.
                // The funnel only records for traceVertexShaders /
                // traceVertexCounts (it cannot filter on material — the whole
                // point is to follow a mesh whose material is re-keying). With
                // neither set there is no submission data, and reporting that
                // as "not submitted" would be a fabricated conclusion.
                const bool funnelActive = !traceVs.empty() || !traceVc.empty();

                // Stage 0: did the GAME issue a D3D11 draw for this mesh this
                // frame? Joined on (vs, primCount). This is what separates
                // "the engine stopped drawing it" from "d3d11_rtx discarded
                // it before Remix's scene ever saw it" — opposite fixes, and
                // the SceneManager-only funnel could not tell them apart.
                // NOTE: dAttr.draws is deliberately NOT consulted by the verdict
                // below -- it is shape-level, see the comment there. It is still
                // printed by funnelStr() as supporting information.

                // fc is null exactly when nothing reached SceneManager — the
                // case the stage-0 count exists to explain. Gating this on
                // fc != nullptr (as the first version did) skipped the d3d11
                // check on every interesting drop and mislabelled 22 lines
                // where the game demonstrably issued the draw.
                const uint32_t submittedN = (fc != nullptr)
                  ? fc->stage[(size_t)meshtrace::Stage::Submitted] : 0u;
                const char* verdict = funnelActive
                  ? "NOT SUBMITTED BY GAME"
                  : "submission unknown — set rtx.debug.traceVertexShaders to enable the funnel";
                if (funnelActive) {
                  if (submittedN == 0) {
                    // A stage-0 count names a draw SHAPE, not a mesh. When
                    // several distinct (firstIndex, baseVertex) ranges shared
                    // (vs, indexCount) this frame, a non-zero count does not
                    // establish that THIS mesh was drawn, so "DISCARDED INSIDE
                    // d3d11_rtx" is not earned -- and neither is its negation.
                    // Say so instead of picking one. On the 2026-07-30 log this
                    // is the state 15 of the 16 "DISCARDED" rows were in.
                    // Batch stages are consulted BEFORE blaming the d3d11_rtx
                    // filter cascade. Under rtx.batchSubmitDrawStages a draw
                    // reaches submitDrawState only via the arena, so "issued but
                    // not submitted" has three distinct causes that used to
                    // collapse into one wrong label.
                    const uint32_t batchedN = (fc != nullptr)
                      ? fc->stage[(size_t)meshtrace::Stage::Batched] : 0u;
                    const uint32_t batchEmitN = (fc != nullptr)
                      ? fc->stage[(size_t)meshtrace::Stage::BatchEmitted] : 0u;
                    // geoDerivN is IDENTITY-keyed (vs, vertexCount), so unlike
                    // d3d11Draws it IS allowed to decide. >0 with nothing
                    // downstream proves the draw existed and died inside the
                    // d3d11_rtx cascade; ==0 means nothing of this identity ever
                    // reached geometry derivation.
                    const uint32_t geoDerivN = (fc != nullptr)
                      ? fc->stage[(size_t)meshtrace::Stage::GeometryDerived] : 0u;
                    // MEASURED 2026-07-30 (13:43 run), correcting two verdicts
                    // that this code used to emit and that were both unsound:
                    //
                    // 1. "LOST IN BATCH ARENA" (batched>0, batchEmit==0) is NOT
                    //    a loss. Collect happens mid-frame on the game thread,
                    //    the flush at EndFrame, and the table is snapshotted per
                    //    frame by the CS thread, so the two stages can land in
                    //    different snapshots. All 7 such rows returned exactly
                    //    one frame later while [BatchSubmitDraw] kept draining
                    //    ~320 items every frame. It is a frame-attribution
                    //    straddle, so say that instead of blaming the arena.
                    //
                    // 2. d3d11Draws must NEVER decide this verdict. Stage 0 is
                    //    keyed on (vs, indexCount) -- a draw SHAPE. The funnel
                    //    stages are keyed on (vs, vertexCount), the SAME
                    //    identity the accel side uses. When a mesh stops being
                    //    drawn but a sibling prop of identical shape keeps
                    //    drawing, stage 0 reads 1 with variants==1 and the old
                    //    code upgraded that to "d3d11_rtx discarded it". That is
                    //    what produced 9 of the 12 such rows, none of which had
                    //    a reject line OR an early-return marker to support it.
                    //    variants==1 proves the key was not shared WITHIN the
                    //    frame; it does not prove the one draw under it was this
                    //    mesh. The funnel is authoritative; stage 0 is advisory.
                    if (batchedN > 0 && batchEmitN == 0) {
                      verdict = "IN FLIGHT (collected this frame; flush/snapshot straddles "
                                "the frame boundary -- expect it back next frame)";
                    } else if (batchedN > 0) {
                      verdict = "BATCH RE-EMITTED BUT NEVER REACHED submitDrawState "
                                "(lost in or before commitGeometryToRT)";
                    } else if (geoDerivN > 0) {
                      // Identity-confirmed: this mesh's draw reached geometry
                      // derivation in SubmitDraw, then never made the commit
                      // point. This is the ONLY sound form of the old
                      // "DISCARDED INSIDE d3d11_rtx" claim.
                      verdict = "DISCARDED INSIDE d3d11_rtx (identity-confirmed: reached "
                                "geometry derivation, never reached the commit point -- "
                                "REJECTED-IN-D3D11RTX on this frame names the filter)";
                    } else {
                      verdict = "NOT EMITTED FOR THIS MESH IDENTITY (never reached geometry "
                                "derivation in SubmitDraw; d3d11Draws is shape-level and "
                                "cannot contradict this -- a pre-derivation filter reject "
                                "would appear as REJECTED-IN-D3D11RTX on this frame)";
                    }
                  } else if (fc->stage[(size_t)meshtrace::Stage::ProcessDcs] == 0) {
                    verdict = "LOST IN submitDrawState (filtered before scene)";
                  } else if (fc->stage[(size_t)meshtrace::Stage::BlasReady] == 0) {
                    verdict = "LOST BEFORE BLAS";
                  } else if (fc->stage[(size_t)meshtrace::Stage::InstanceMade] == 0) {
                    verdict = "LOST IN processSceneObject (no RtInstance)";
                  } else {
                    verdict = "INSTANCE MADE BUT NOT IN TLAS (culled or reaped)";
                  }
                }
                // Is this mesh's last position still occupied by something?
                // If a different mesh now stands there, the object did not
                // disappear — it changed LOD, and this trace's identity simply
                // does not follow it across the vertexCount change. Calling
                // that a drop would be wrong, and it is the exact pattern seen
                // at f=13385 (7 "drops" against ~20 new vertex counts).
                // Only an occupant with a DIFFERENT vertex count indicates a
                // swap. These meshes have known coincident duplicates (two
                // shaders drawing one panel at one spot), so an occupant with
                // the SAME vertex count is the surviving twin, not a
                // replacement — counting it as an LOD swap would hide a real
                // disappearance behind its own duplicate.
                // DEGENERATE-CELL GUARD, added 2026-07-30.
                //
                // The swap inference assumes a 4-unit cell identifies ONE
                // object. That breaks completely for WORLD-BAKED geometry:
                // those meshes carry world position in their vertices and use
                // an IDENTITY objectToWorld, so pos is (0,0,0) for every one of
                // them and they all collapse into a single cell. Measured on
                // 0x28d6baea27b8c9e1 / 0x29a313c6eb4dcf88: >200 distinct vertex
                // counts in cell (0,0,0). The cell is then permanently occupied
                // by something with a different vertex count, so EVERY absence
                // reads as "REPLACED AT SAME POSITION" -- 16193 fake swaps and
                // only 2 drops, with real drops hidden among them.
                //
                // Making occupantsByCell global (same session) is what exposed
                // this: while it only held traced shaders the origin cell was
                // nearly empty, so the flaw was invisible rather than absent.
                // Both versions are wrong for world-baked meshes; this guard is
                // what actually fixes it.
                //
                // Two rejections, both meaning "position cannot answer this":
                //   - origin position: identity transform, no spatial identity
                //   - implausibly crowded cell: a real prop does not share its
                //     4-unit cell with dozens of different meshes
                // In those cases we do NOT claim a swap. Saying "gone" when we
                // cannot tell is the honest failure -- it sends someone to look,
                // whereas a false swap silently closes the question.
                const bool degeneratePos =
                  (std::fabs(st.lastPos.x) < 0.001f
                   && std::fabs(st.lastPos.y) < 0.001f
                   && std::fabs(st.lastPos.z) < 0.001f);
                constexpr size_t kMaxPlausibleOccupants = 8;

                std::string swapNote;
                const auto occIt = occupantsByCell.find(st.lastPosKey);
                if (degeneratePos) {
                  // no swapNote: counted as a drop, and the line says why
                } else if (occIt != occupantsByCell.end()
                           && occIt->second.size() > kMaxPlausibleOccupants) {
                  // no swapNote either -- cell is too crowded to mean anything
                } else if (occIt != occupantsByCell.end()) {
                  bool first = true;
                  for (const uint32_t occVerts : occIt->second) {
                    if (occVerts == st.lastVerts) continue;
                    swapNote += first ? " REPLACED AT SAME POSITION by v" : ",v";
                    swapNote += std::to_string(occVerts);
                    first = false;
                  }
                  if (!swapNote.empty()) {
                    swapNote += " (LOD/mesh swap — the object is still there)";
                  }
                }

                Logger::warn(str::format(
                  "[MeshTrace] f=", curFrame, ident(),
                  " pos=(", st.lastPos.x, ",", st.lastPos.y, ",", st.lastPos.z, ")",
                  (swapNote.empty()
                     ? (degeneratePos
                          ? " DROPPED — absent from TLAS (position is (0,0,0):"
                            " world-baked/identity transform, so the swap check"
                            " cannot apply — this may still be an LOD swap)"
                          : " DROPPED — absent from TLAS and its position is now EMPTY")
                     : " ABSENT but"),
                  swapNote.empty() ? std::string(" (had ") + std::to_string(st.lastCount)
                                     + " instance(s) at f=" + std::to_string(st.lastSeenFrame) + ") "
                                   : std::string(" "),
                  swapNote.empty() ? verdict : "",
                  swapNote,
                  funnelStr()));
                if (swapNote.empty()) { ++frameDropped; } else { ++frameSwapped; }
              }
            } else {
              if (st.everSeen && st.lastCount == 0) {
                Logger::warn(str::format(
                  "[MeshTrace] f=", curFrame, ident(),
                  " RETURNED after ", (curFrame - st.lastSeenFrame),
                  " frame(s) absent — ", count, " instance(s)"));
              } else if (st.everSeen && st.lastCount != count) {
                Logger::warn(str::format(
                  "[MeshTrace] f=", curFrame, ident(),
                  " count ", st.lastCount, " -> ", count));
              } else if (!st.everSeen) {
                ++frameAppeared;
                Logger::warn(str::format(
                  "[MeshTrace] f=", curFrame, ident(),
                  " first sighting — ", count, " instance(s) mat=0x",
                  std::hex, matNow, std::dec));
              }
              // The mesh held still but its material identity did not. If this
              // fires, a texture was re-streamed into a new allocation and the
              // pointer-derived image hash re-keyed the material underneath a
              // surface that never moved — the suspected cause of instances
              // being reaped at age=1 and rebuilt.
              if (st.everSeen && st.lastMat != 0 && matNow != st.lastMat) {
                // submitMat is the hash the DRAW carried this frame. If it
                // already equals the new value, the game/texture binding
                // produced a different material and Remix faithfully carried
                // it; if it still equals the OLD value, the re-key happened
                // downstream of submission and is Remix's own doing. That
                // splits the 143 present-and-rehashed cases without touching
                // a texture (getImageHash from a walk races streaming).
                const uint64_t submitMat = (fc != nullptr) ? fc->submitMat : 0ull;
                const char* origin = "origin=unknown(no submit record)";
                if (submitMat != 0) {
                  origin = (submitMat == matNow) ? "origin=SUBMISSION (draw carried the new hash)"
                                                 : "origin=DOWNSTREAM (draw still carried the old hash)";
                }
                Logger::warn(str::format(
                  "[MeshTrace] f=", curFrame, ident(),
                  " MATERIAL REHASHED 0x", std::hex, st.lastMat,
                  " -> 0x", matNow,
                  " submitMat=0x", submitMat, std::dec,
                  " ", origin,
                  " (same vs+vertexCount, mesh did not change)"));
              }
              st.lastMat = matNow;
              st.lastSeenFrame = curFrame;
              st.everSeen = true;
            }
            st.lastCount = count;
          }

          // Frame-level context for any frame that saw churn. A handful of
          // meshes going while dozens arrive is a scene/area change, not the
          // individual objects flickering — the two look identical one line at
          // a time, which is how f=13385 initially read as 7 drops.
          // Unconditional. The previous version only printed on frames that
          // already had churn, which made every sample look like a disturbed
          // frame — sceneInstances read as though it swung 637..2193 when the
          // unconditional [BulkPush] census shows a steady ~1200 with
          // occasional dips. A baseline you only sample during the anomaly is
          // not a baseline.
          {
            // Camera DIRECTION, not just position. Rotating the view in Source
            // leaves the eye origin bit-identical, so a pure turn is
            // indistinguishable from standing still in position data alone —
            // which is exactly the ambiguity left over from the last run: the
            // drops clustered 25x more densely while the origin was moving,
            // but the residual events during a "stationary" origin could be
            // turns and there was no way to tell. camDot is the cosine against
            // last frame's forward vector: 1.0 = not turning at all, and any
            // dip is a turn, in the same line as the drop counts.
            static Vector3 sPrevCamDir { 0.0f, 0.0f, 0.0f };
            const Vector3 camDir = cameraManager.getMainCamera().getDirection();
            // First frame has no previous direction, and a zero vector would
            // give camDot=0 — reading as a 90-degree turn when it only means
            // "no baseline yet". Report 1.0 (no turn) until there is one.
            const bool havePrevDir = (sPrevCamDir.x != 0.0f
                                   || sPrevCamDir.y != 0.0f
                                   || sPrevCamDir.z != 0.0f);
            const float camDot = havePrevDir
              ? (sPrevCamDir.x * camDir.x + sPrevCamDir.y * camDir.y + sPrevCamDir.z * camDir.z)
              : 1.0f;
            // Same first-frame trap: sPrevCamPos starts at the world origin,
            // so frame one would report the camera's whole distance from it
            // (~9000 units here) as movement.
            const Vector3 camDelta(
              cameraPos.x - sPrevCamPos.x, cameraPos.y - sPrevCamPos.y, cameraPos.z - sPrevCamPos.z);
            const float camMoved = havePrevDir ? length(camDelta) : 0.0f;
            sPrevCamDir = camDir;
            sPrevCamPos = cameraPos;

            Logger::warn(str::format(
              "[MeshTrace] f=", curFrame,
              " camDot=", camDot, " camMoved=", camMoved,
              " camDir=(", camDir.x, ",", camDir.y, ",", camDir.z, ")",
              " FRAME SUMMARY trulyGone=", frameDropped,
              " lodSwapped=", frameSwapped,
              " newlyAppeared=", frameAppeared,
              " tracedKeysPresent=", seenThisFrame.size(),
              " sceneInstances=", m_reorderedSurfaces.size()));
          }

          // NV-DXVK [MeshCallSite]: one line per frame, emitted next to FRAME
          // SUMMARY so the two join on f= without a window (window-joining this
          // log produced a confident wrong answer once already).
          //
          // Read it against FRAME SUMMARY's trulyGone on the SAME frame:
          //   draws holds steady while trulyGone spikes
          //       -> the game's submission path ran and omitted meshes
          //          individually. The decision is per-mesh inside client.dll,
          //          and the function owning retInner is the hook target.
          //   draws collapses with trulyGone
          //       -> the whole path was skipped. The decision is above this
          //          call site and hooking it would observe nothing.
          //
          // Emitted unconditionally while tracing is on, INCLUDING when the
          // table is empty -- "zero draws this frame" is the more interesting
          // of the two verdicts, and a suppressed line would look identical to
          // a frame that simply was not logged.
          {
            std::vector<const meshtrace::CallSiteCounts*> csRows;
            csRows.reserve(callSites.size());
            uint32_t csTotalDraws = 0;
            uint64_t csTotalVerts = 0;
            for (const auto& e : callSites) {
              csRows.push_back(&e.second);
              csTotalDraws += e.second.draws;
              csTotalVerts += e.second.verts;
            }
            // Descending by draws so the dominant path is always first and the
            // line stays comparable frame to frame; unordered_map order is not.
            std::sort(csRows.begin(), csRows.end(),
                      [](const meshtrace::CallSiteCounts* a,
                         const meshtrace::CallSiteCounts* b) {
                        if (a->draws != b->draws) return a->draws > b->draws;
                        if (a->retInner != b->retInner) return a->retInner < b->retInner;
                        return a->retOuter < b->retOuter;
                      });

            std::string csLine;
            csLine.reserve(256);
            for (const meshtrace::CallSiteCounts* r : csRows) {
              csLine += " | ";
              if (r->retInner == 0) {
                // Sentinels from d3d11_rtx.cpp; see rtx_mesh_trace.h.
                csLine += (r->retOuter == 0) ? "(stack-walk-empty)" : "(no-cli-frame)";
              } else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "cli+0x%llx<-cli+0x%llx",
                              static_cast<unsigned long long>(r->retInner),
                              static_cast<unsigned long long>(r->retOuter));
                csLine += buf;
              }
              csLine += " draws=" + std::to_string(r->draws);
              csLine += " meshes=" + std::to_string(r->meshIdCount);
              if (r->meshIdOverflow) {
                csLine += "+";   // distinct-mesh table was full; count is a floor
              }
            }
            // submitQuads vs tlasQuads is the whole point of the line. They are
            // vertex totals over the traced shaders on the same frame, one
            // measured at the draw call and one over the live TLAS instances,
            // so lostQuads is geometry the game handed us that is not in the
            // acceleration structure. Printed as a signed difference because
            // NEGATIVE is meaningful too -- more in the TLAS than was submitted
            // this frame means instances are persisting past their submission
            // (numFramesToKeepInstances is 1, so that would be a real finding
            // rather than a rounding artifact).
            // Publish THIS frame's TLAS totals, then read back the ones for the
            // frame the census line is actually describing.
            sTlasRing[curFrame % 8] = TlasSnap{ curFrame, tlasTracedVerts, tlasTracedInstances };
            const TlasSnap& snap = sTlasRing[csFrame % 8];
            const bool tlasPaired = (snap.frame == csFrame);

            const int64_t submitQuads = static_cast<int64_t>(csTotalVerts / 4u);
            // Only compare against the TLAS numbers for the SAME frame. If the
            // ring slot has been overwritten (counter skipped far enough to
            // wrap 8), report -1 rather than silently pairing two different
            // frames -- that mis-pairing is precisely what made the first two
            // versions of this line unreadable.
            const int64_t tlasQuads = tlasPaired
              ? static_cast<int64_t>(snap.verts / 4u) : -1;
            // ALIGNMENT DIAGNOSTICS -- read these before trusting lostQuads on
            // any single frame.
            //   bucketHit=1  the submit side stamped this exact frame; the
            //                quad numbers on this line describe one frame and
            //                lostQuads is meaningful per frame.
            //   bucketHit=0  the requested frame was not there. Combined with
            //                elsewhere= and held=/lo=/hi= this says HOW the two
            //                clocks differ (a steady one-frame lag shows up as
            //                bucketHit=0, elsewhere ~= one frame of draws, and
            //                hi = curFrame+1) instead of silently smearing
            //                draws across report lines the way the first
            //                version did.
            // Cumulative submit-vs-tlas stays valid either way: bucketing moves
            // draws between frames, it cannot create or destroy them.
            if (haveDelayed) {
              Logger::warn(str::format(
                "[MeshCallSite] f=", csFrame,
                " sites=", csRows.size(),
                " tracedDraws=", csTotalDraws,
                " submitQuads=", submitQuads,
                " tlasQuads=", tlasQuads,
                " lostQuads=", (tlasPaired ? (submitQuads - tlasQuads) : 0),
                " tlasInst=", (tlasPaired ? static_cast<int64_t>(snap.inst) : -1),
                " paired=", (tlasPaired ? 1 : 0),
                " bucketHit=", (callSiteDrain.framePresent ? 1 : 0),
                " held=", callSiteDrain.bucketsHeld,
                " lo=", callSiteDrain.minFrame,
                " hi=", callSiteDrain.maxFrame,
                " elsewhere=", callSiteDrain.drawsElsewhere,
                csLine.c_str()));
            }
          }

          // Meshes the game submitted that have NEVER reached the TLAS do not
          // exist in sTraceState, so the loop above cannot see them and they
          // would read as "filter matched nothing" — the most misleading
          // possible outcome. Report them from the funnel side instead.
          for (const auto& fEntry : funnel) {
            if (sTraceState.count(fEntry.first) != 0) continue;
            const meshtrace::Counts& fcn = fEntry.second;
            if (fcn.stage[(size_t)meshtrace::Stage::Submitted] == 0) continue;
            static std::unordered_set<uint64_t> sNeverInTlasReported;
            if (!sNeverInTlasReported.insert(fEntry.first).second) continue;
            const char* verdict =
              fcn.stage[(size_t)meshtrace::Stage::ProcessDcs] == 0
                ? "LOST IN submitDrawState (filtered before scene)"
              : fcn.stage[(size_t)meshtrace::Stage::BlasReady] == 0
                ? "LOST BEFORE BLAS"
              : fcn.stage[(size_t)meshtrace::Stage::InstanceMade] == 0
                ? "LOST IN processSceneObject (no RtInstance)"
                : "INSTANCE MADE BUT NEVER REACHED TLAS";
            Logger::warn(str::format(
              "[MeshTrace] f=", curFrame,
              " vs=0x", std::hex, fcn.vsHash, std::dec, " v", fcn.vertexCount,
              " SUBMITTED BUT NEVER IN TLAS — ", verdict,
              " geoDeriv=", fcn.stage[(size_t)meshtrace::Stage::GeometryDerived],
              " batched=", fcn.stage[(size_t)meshtrace::Stage::Batched],
              " batchEmit=", fcn.stage[(size_t)meshtrace::Stage::BatchEmitted],
              " submitted=", fcn.stage[(size_t)meshtrace::Stage::Submitted],
              " procDcs=", fcn.stage[(size_t)meshtrace::Stage::ProcessDcs],
              " blas=", fcn.stage[(size_t)meshtrace::Stage::BlasReady],
              " instMade=", fcn.stage[(size_t)meshtrace::Stage::InstanceMade],
              " instNull=", fcn.stage[(size_t)meshtrace::Stage::InstanceNull]));
          }

          // If a filter never matches anything, say so. Silence was read as
          // "the geometry is fine" once already; it actually meant the key
          // could not exist in this run.
          if (!sTraceEverMatched
              && (sTraceNoMatchReport == 0 || curFrame >= sTraceNoMatchReport + 300u)) {
            sTraceNoMatchReport = curFrame;
            Logger::warn(str::format(
              "[MeshTrace] f=", curFrame,
              " no instance has matched the trace filter yet"
              " (traceVertexShaders=", traceVs.size(),
              " traceVertexCounts=", traceVc.size(),
              " traceMaterials=", traceMats.size(),
              ") — note material hashes do NOT survive a restart"));
          }
        }
      }
    }
    // NV-DXVK (debug probe E): BLAS position buffer readback. Gated.
    if (kEnableRtxDebugProbes && s_probeE_posBuffer.ptr() != nullptr && s_probeE_vertexCount > 0) {
      static constexpr uint32_t kProbeERingSize = 3;
      static constexpr uint32_t kProbeEVerts    = 8;
      static Rc<DxvkBuffer> sStagingE[kProbeERingSize];
      static uint32_t sStagingEBytes[kProbeERingSize] = {};
      static uint32_t sStagingEStride[kProbeERingSize] = {};
      static uint32_t sStagingEVtxCount[kProbeERingSize] = {};
      static VkFormat sStagingEFmt[kProbeERingSize] = {};
      static uint64_t sStagingEBlasRef[kProbeERingSize] = {};
      static bool sStagingEValid[kProbeERingSize] = {};
      static uint32_t sProbeEFrame = 0;
      const uint32_t writeE = sProbeEFrame % kProbeERingSize;
      const uint32_t readE  = (sProbeEFrame + 1) % kProbeERingSize;

      const uint32_t copyVerts = std::min<uint32_t>(kProbeEVerts, s_probeE_vertexCount);
      const uint32_t copyBytes = copyVerts * s_probeE_posStride;

      // Lazy-allocate staging buffers (size enough for any probe).
      const uint32_t kMaxBytes = kProbeEVerts * 64; // 64 byte stride upper bound
      for (uint32_t i = 0; i < kProbeERingSize; ++i) {
        if (sStagingE[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = kMaxBytes;
          sStagingE[i] = m_device->createBuffer(
            info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "Probe E - PI BLAS Position Readback");
        }
      }

      // Read the oldest slot.
      const bool logE = (sProbeEFrame % 60 == 0);
      if (sStagingEValid[readE] && logE) {
        const uint8_t* data = reinterpret_cast<const uint8_t*>(sStagingE[readE]->mapPtr(0));
        if (data != nullptr) {
          const uint32_t verts = sStagingEBytes[readE] / std::max<uint32_t>(1u, sStagingEStride[readE]);
          for (uint32_t v = 0; v < verts; ++v) {
            const uint8_t* p = data + v * sStagingEStride[readE];
            float x, y, z;
            memcpy(&x, p + 0, 4);
            memcpy(&y, p + 4, 4);
            memcpy(&z, p + 8, 4);
            // Layout: pos float3 [0..11] | texcoord [12..19] | color0 [20..23]
            // When stride is 24, color0 sits at byte offset 20 as BGRA_UNORM8.
            // Decode whichever bytes exist at the end of the element.
            const uint32_t stride = sStagingEStride[readE];
            uint32_t col0 = 0;
            float tcU = 0.f, tcV = 0.f;
            if (stride >= 20) { memcpy(&tcU, p + 12, 4); memcpy(&tcV, p + 16, 4); }
            if (stride >= 24) { memcpy(&col0, p + 20, 4); }
            const uint8_t colB = uint8_t((col0 >>  0) & 0xFFu);
            const uint8_t colG = uint8_t((col0 >>  8) & 0xFFu);
            const uint8_t colR = uint8_t((col0 >> 16) & 0xFFu);
            const uint8_t colA = uint8_t((col0 >> 24) & 0xFFu);
            Logger::info(str::format(
              "[PI-vbreadback] blasRef=0x", std::hex, sStagingEBlasRef[readE], std::dec,
              " v=", v,
              " stride=", stride,
              " fmt=", uint32_t(sStagingEFmt[readE]),
              " vtxCount=", sStagingEVtxCount[readE],
              " pos=(", x, ",", y, ",", z, ")",
              " uv=(", tcU, ",", tcV, ")",
              " col0 BGRA=(", int(colB), ",", int(colG), ",", int(colR), ",", int(colA), ")",
              " col0raw=0x", std::hex, col0, std::dec));
          }
        }
        sStagingEValid[readE] = false;
      }

      // Issue copy from BLAS position buffer into write slot.
      if (copyBytes > 0 && copyBytes <= kMaxBytes) {
        const VkDeviceSize srcOffset = s_probeE_posSliceOff + s_probeE_posElemOff;
        if (srcOffset + copyBytes <= s_probeE_posBuffer->info().size) {
          // The BLAS position buffer is written by the interleaver compute pass
          // before BLAS build. Barrier: shader write → transfer read.
          ctx->emitMemoryBarrier(0,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
          ctx->copyBuffer(sStagingE[writeE], 0, s_probeE_posBuffer, srcOffset, copyBytes);
          sStagingEValid[writeE]    = true;
          sStagingEBytes[writeE]    = copyBytes;
          sStagingEStride[writeE]   = s_probeE_posStride;
          sStagingEVtxCount[writeE] = s_probeE_vertexCount;
          sStagingEFmt[writeE]      = s_probeE_posFormat;
          sStagingEBlasRef[writeE]  = s_probeE_blasRef;
        }
      }
      ++sProbeEFrame;
    }

    // NV-DXVK [SpikeRB] readback: copy the captured trim draw's PROCESSED
    // position+index bytes to host staging this frame, walk the triangles
    // when the slot comes back around (ring-2 ≈ 2 frames later), and report
    // the max OBJECT-SPACE edge. MangleProbe puts the submit-time data at
    // ≤~612u — razor edges here mean the processed copy diverged (the bug);
    // clean here exonerates the data and points downstream. See the capture
    // comment above fillGeometryInfoFromBlasEntry for the full split.
    //
    // NV-DXVK [perf]: gated on rtx.logGeomDiag. Measured as the only probe in
    // this entire function left running — every other one is behind
    // kEnableRtxDebugProbes or an objDump one-shot. Per frame it emitted a
    // barrier + two copyBuffers (~2.2 MB of vertices), mapped two staging
    // buffers, walked 4-8k triangles on the CPU, and wrote a ~30-field
    // Logger::warn to disk ([SpikeRB] is not in log.cpp's filter list). The
    // s2s mangle investigation this verified is closed.
    if (RtxOptions::logGeomDiag()) {
      static constexpr uint32_t kSrbRing       = 2;
      // NV-DXVK: raised from 2MB/512KB. The corrupt trim sub-draws have vtx up to
      // ~64k (and merged clusters far more); the old 52428-vtx cap (truncV=1) made
      // SpikeRB flag readback-tail indices as "oobIdx" — a cap artifact, NOT real
      // corruption — confusing the diagnosis. 16MB @ stride 48 = ~349k verts read
      // fully; 2MB idx = 524k u32. So copiedV==vtx for all individual sub-draws.
      static constexpr uint32_t kSrbMaxVtxByte = 16u * 1024u * 1024u;
      static constexpr uint32_t kSrbMaxIdxByte = 2u * 1024u * 1024u;
      static Rc<DxvkBuffer> sSrbVtxStg[kSrbRing];
      static Rc<DxvkBuffer> sSrbIdxStg[kSrbRing];
      struct SrbMeta {
        bool valid = false;
        uint32_t vtxBytes = 0, idxBytes = 0, vtxCount = 0, idxCount = 0;
        uint32_t stride = 0, drawId = 0; int isPick = 0;
        uint32_t frame = 0;  // captured frame — correlate against topMiss black/sky
        VkFormat fmt = VK_FORMAT_UNDEFINED; VkIndexType it = VK_INDEX_TYPE_UINT16;
        uint64_t vs = 0;
        uint32_t truncV = 0, truncI = 0;
        uint64_t mgIdxOff = 0, mgIdxFS = 0, srcIdxOff = 0, srcIdxFS = 0; int idxBufSame = 0;
        uint64_t idxAddr = 0, posAddr = 0;  // device addresses the BLAS reads
      };
      static SrbMeta sSrbMeta[kSrbRing];
      static uint32_t sSrbFrame = 0;
      const uint32_t wSrb = sSrbFrame % kSrbRing;
      const uint32_t rSrb = (sSrbFrame + 1) % kSrbRing;

      for (uint32_t i = 0; i < kSrbRing; ++i) {
        if (sSrbVtxStg[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = kSrbMaxVtxByte;
          sSrbVtxStg[i] = m_device->createBuffer(info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer, "SpikeRB vtx readback");
          info.size = kSrbMaxIdxByte;
          sSrbIdxStg[i] = m_device->createBuffer(info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer, "SpikeRB idx readback");
        }
      }

      // Read + analyze the oldest slot.
      if (sSrbMeta[rSrb].valid) {
        SrbMeta& M = sSrbMeta[rSrb];
        const uint8_t* vp = reinterpret_cast<const uint8_t*>(sSrbVtxStg[rSrb]->mapPtr(0));
        const uint8_t* ip = reinterpret_cast<const uint8_t*>(sSrbIdxStg[rSrb]->mapPtr(0));
        if (vp != nullptr && ip != nullptr && M.stride >= 12u
            && (M.fmt == VK_FORMAT_R32G32B32_SFLOAT || M.fmt == VK_FORMAT_R32G32B32A32_SFLOAT)) {
          const uint32_t vCopied = M.vtxBytes / M.stride;
          const uint32_t iStride = (M.it == VK_INDEX_TYPE_UINT32) ? 4u : 2u;
          const uint32_t iCopied = M.idxBytes / iStride;
          auto rdIdx = [&](uint32_t k) -> uint32_t {
            if (iStride == 4u) { uint32_t v; std::memcpy(&v, ip + size_t(k) * 4u, 4); return v; }
            uint16_t h; std::memcpy(&h, ip + size_t(k) * 2u, 2); return h;
          };
          auto rdPos = [&](uint32_t v, float out[3]) {
            std::memcpy(out, vp + size_t(v) * M.stride, 12);
          };
          float maxEdge = -1.f; uint32_t nHuge = 0, nOob = 0, walked = 0;
          uint32_t wi[3] = { 0, 0, 0 }; float wv[3][3] = {};
          uint32_t maxIdxVal = 0;  // highest index VALUE in the processed buffer
          for (uint32_t k = 0; k + 3 <= iCopied; k += 3) {
            const uint32_t a = rdIdx(k), b = rdIdx(k + 1), c = rdIdx(k + 2);
            if (a > maxIdxVal) maxIdxVal = a;
            if (b > maxIdxVal) maxIdxVal = b;
            if (c > maxIdxVal) maxIdxVal = c;
            if (a >= vCopied || b >= vCopied || c >= vCopied) { ++nOob; continue; }
            float pa[3], pb[3], pc[3];
            rdPos(a, pa); rdPos(b, pb); rdPos(c, pc);
            auto e = [](const float* u, const float* w) {
              return std::abs(u[0]-w[0]) + std::abs(u[1]-w[1]) + std::abs(u[2]-w[2]); };
            const float me = std::max(e(pa,pb), std::max(e(pb,pc), e(pc,pa)));
            ++walked;
            if (me > 2000.f) ++nHuge;
            if (me > maxEdge) {
              maxEdge = me;
              wi[0]=a; wi[1]=b; wi[2]=c;
              std::memcpy(wv[0], pa, 12); std::memcpy(wv[1], pb, 12); std::memcpy(wv[2], pc, 12);
            }
          }
          Logger::warn(str::format(
            "[SpikeRB] frame=", M.frame, " drawId=", M.drawId, " vs=0x", std::hex, M.vs, std::dec,
            " isPick=", M.isPick,
            " vtx=", M.vtxCount, " idx=", M.idxCount,
            " copiedV=", vCopied, " copiedI=", iCopied,
            " truncV=", M.truncV, " truncI=", M.truncI,
            " fmt=", uint32_t(M.fmt), " stride=", M.stride,
            " walked=", walked, " oobIdx=", nOob,
            " maxIdxVal=", maxIdxVal,
            " maxEdge=", maxEdge, " hugeTris=", nHuge,
            " worst i=[", wi[0], ",", wi[1], ",", wi[2], "]",
            " v0=(", wv[0][0], ",", wv[0][1], ",", wv[0][2], ")",
            " v1=(", wv[1][0], ",", wv[1][1], ",", wv[1][2], ")",
            " v2=(", wv[2][0], ",", wv[2][1], ",", wv[2][2], ")",
            // INDEX-OFFSET AUDIT: if mgIdxOff != srcIdxOff the BLAS reads the
            // wrong draw's indices from the shared cluster IB == the mangle.
            " | mgIdxOff=", M.mgIdxOff, " mgIdxFS=", M.mgIdxFS,
            " srcIdxOff=", M.srcIdxOff, " srcIdxFS=", M.srcIdxFS,
            " idxBufSame=", M.idxBufSame,
            " idxAddr=0x", std::hex, M.idxAddr, " posAddr=0x", M.posAddr, std::dec));
        } else if (vp != nullptr) {
          Logger::warn(str::format(
            "[SpikeRB] drawId=", sSrbMeta[rSrb].drawId,
            " unsupported fmt=", uint32_t(sSrbMeta[rSrb].fmt),
            " stride=", sSrbMeta[rSrb].stride, " (walk skipped)"));
        }
        sSrbMeta[rSrb].valid = false;
      }

      // Issue this frame's copy from the captured trim draw.
      if (s_srbPosBuf.ptr() != nullptr && s_srbVtxCount > 0 && s_srbIdxCount >= 3) {
        const uint32_t iStride  = (s_srbIdxType == VK_INDEX_TYPE_UINT32) ? 4u : 2u;
        const uint32_t vtxBytes = std::min<uint32_t>(s_srbVtxCount * s_srbPosStride, kSrbMaxVtxByte);
        const uint32_t idxBytes = std::min<uint32_t>(s_srbIdxCount * iStride, kSrbMaxIdxByte);
        if (s_srbPosOff + vtxBytes <= s_srbPosBuf->info().size
            && s_srbIdxBuf.ptr() != nullptr
            && s_srbIdxOff + idxBytes <= s_srbIdxBuf->info().size) {
          // Processed buffers are written by transfer (fast-path copy) or the
          // interleave compute pass — barrier both against our transfer read.
          ctx->emitMemoryBarrier(0,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
          ctx->copyBuffer(sSrbVtxStg[wSrb], 0, s_srbPosBuf, s_srbPosOff, vtxBytes);
          ctx->copyBuffer(sSrbIdxStg[wSrb], 0, s_srbIdxBuf, s_srbIdxOff, idxBytes);
          SrbMeta& W = sSrbMeta[wSrb];
          W.valid   = true;
          W.vtxBytes = vtxBytes; W.idxBytes = idxBytes;
          W.vtxCount = s_srbVtxCount; W.idxCount = s_srbIdxCount;
          W.stride = s_srbPosStride; W.fmt = s_srbPosFmt; W.it = s_srbIdxType;
          W.drawId = s_srbDrawId; W.vs = s_srbVs; W.isPick = s_srbIsPick; W.frame = s_srbCapFrame;
          W.truncV = (s_srbVtxCount * s_srbPosStride > kSrbMaxVtxByte) ? 1u : 0u;
          W.truncI = (s_srbIdxCount * iStride > kSrbMaxIdxByte) ? 1u : 0u;
          W.mgIdxOff = s_srbMgIdxOff; W.mgIdxFS = s_srbMgIdxFS;
          W.srcIdxOff = s_srbSrcIdxOff; W.srcIdxFS = s_srbSrcIdxFS;
          W.idxBufSame = s_srbIdxBufSame;
          W.idxAddr = s_srbIdxAddr; W.posAddr = s_srbPosAddr;
        }
        // Release the captured refs either way so a stale Rc never outlives
        // the frame (probe-E lesson at the top of this function).
        s_srbPosBuf = nullptr; s_srbIdxBuf = nullptr;
        s_srbVtxCount = 0; s_srbIdxCount = 0;
      }
      ++sSrbFrame;
    }

    // NV-DXVK (debug probe F): readback served its purpose. Was `if (false &&
    // ...)`; now on rtx.logGeomDiag with the rest of the geometry probes, so it
    // is restorable from rtx.conf instead of by editing this line.
    if (RtxOptions::logGeomDiag() && s_probeF_valid && m_surfaceBuffer != nullptr) {
      static constexpr uint32_t kProbeFRingSize = 3;
      static constexpr uint32_t kProbeFBytes    = 256; // kSurfaceGPUSize
      static Rc<DxvkBuffer> sStagingF[kProbeFRingSize];
      static uint32_t sStagingFBaseIdx[kProbeFRingSize] = {};
      static uint64_t sStagingFBlasRef[kProbeFRingSize] = {};
      static bool sStagingFValid[kProbeFRingSize] = {};
      static uint32_t sProbeFFrame = 0;
      const uint32_t writeF = sProbeFFrame % kProbeFRingSize;
      const uint32_t readF  = (sProbeFFrame + 1) % kProbeFRingSize;

      for (uint32_t i = 0; i < kProbeFRingSize; ++i) {
        if (sStagingF[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = kProbeFBytes;
          sStagingF[i] = m_device->createBuffer(
            info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "Probe F - PI Surface Template Readback");
        }
      }

      // Log once every ~120 dispatches.
      const bool logF = (sProbeFFrame % 60 == 0);
      if (sStagingFValid[readF] && logF) {
        const uint8_t* d = reinterpret_cast<const uint8_t*>(sStagingF[readF]->mapPtr(0));
        if (d != nullptr) {
          // Parse per RtSurface::writeGPUData layout:
          uint16_t positionBufferIndex, previousPositionBufferIndex, normalBufferIndex,
                   texcoordBufferIndex, indexBufferIndex, color0BufferIndex, flags0, packedHash;
          memcpy(&positionBufferIndex,         d + 0,  2);
          memcpy(&previousPositionBufferIndex, d + 2,  2);
          memcpy(&normalBufferIndex,           d + 4,  2);
          memcpy(&texcoordBufferIndex,         d + 6,  2);
          memcpy(&indexBufferIndex,            d + 8,  2);
          memcpy(&color0BufferIndex,           d + 10, 2);
          memcpy(&flags0,                      d + 12, 2);
          memcpy(&packedHash,                  d + 14, 2);
          uint32_t positionOffset, normalOffset, texcoordOffset, color0Offset, objectPickingValue;
          memcpy(&positionOffset,     d + 16, 4);
          memcpy(&normalOffset,       d + 20, 4);
          memcpy(&texcoordOffset,     d + 24, 4);
          memcpy(&color0Offset,       d + 28, 4);
          memcpy(&objectPickingValue, d + 32, 4);
          uint8_t positionStride = d[36];
          uint8_t normalStride   = d[37];
          uint8_t texcoordStride = d[38];
          uint8_t color0Stride   = d[39];
          // firstIndex is a 24-bit little-endian value packed with indexStride in the 4 bytes at offset 40.
          uint32_t firstIndex24  = d[40] | (uint32_t(d[41]) << 8) | (uint32_t(d[42]) << 16);
          uint8_t indexStride    = d[43];
          uint32_t flags1;
          memcpy(&flags1, d + 44, 4);
          Logger::info(str::format(
            "[PI-surf] blasRef=0x", std::hex, sStagingFBlasRef[readF], std::dec,
            " base=", sStagingFBaseIdx[readF],
            " posBufIdx=", positionBufferIndex,
            " prevPosBufIdx=", previousPositionBufferIndex,
            " nrmBufIdx=", normalBufferIndex,
            " tcBufIdx=", texcoordBufferIndex,
            " idxBufIdx=", indexBufferIndex,
            " col0BufIdx=", color0BufferIndex,
            " flags0=0x", std::hex, flags0, std::dec,
            " hash=0x", std::hex, packedHash, std::dec,
            " posOff=", positionOffset,
            " firstIdx=", firstIndex24,
            " strides(p,n,t,c,i)=", int(positionStride), ",", int(normalStride), ",",
                                     int(texcoordStride), ",", int(color0Stride), ",",
                                     int(indexStride),
            " flags1=0x", std::hex, flags1, std::dec));
        }
        sStagingFValid[readF] = false;
      }

      // Issue the readback copy.
      const VkDeviceSize srcOffset = VkDeviceSize(s_probeF_baseSurfaceIndex) * kProbeFBytes;
      if (srcOffset + kProbeFBytes <= m_surfaceBuffer->info().size) {
        // Barrier: compute writes (GPU culling copies template into per-instance
        // slots; it also reads the template) → transfer read. Same barrier as E.
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
        ctx->copyBuffer(sStagingF[writeF], 0, m_surfaceBuffer, srcOffset, kProbeFBytes);
        sStagingFValid[writeF]   = true;
        sStagingFBaseIdx[writeF] = s_probeF_baseSurfaceIndex;
        sStagingFBlasRef[writeF] = s_probeE_blasRef;
      }
      ++sProbeFFrame;
    }

    // NV-DXVK (debug probe G): read back the MATERIAL template from
    // surfaceMaterialBuffer at baseSurfaceIndex for the probeE/F batch (every
    // copy of the batch uses the template's material). Slots are
    // kSurfaceMaterialGPUSize apart. Opaque layout, in uint16 words, per
    // RtOpaqueSurfaceMaterial::writeGPUData:
    //   word 0 = flags (low byte = surfaceMaterialTypeX; upper bits = feature flags)
    //   word 1 = samplerIndex
    //   word 2 = albedoOpacityTextureIndex
    //   word 3 = secondaryTextureIndex
    //   words 4-7 = albedoOpacityConstant (rgba fp16)
    //   word 12 = emissiveColorTextureIndex
    //   words 16-18 = emissiveColorConstant (rgb fp16)
    //   word 19 = emissiveIntensity (fp16)
    //   word 20 = roughnessConstant (fp16)
    //   word 21 = metallicConstant (fp16)
    // NV-DXVK (debug probe G): material template readback served its purpose.
    // Was `if (false && ...)`; now on rtx.logGeomDiag, same as probe F.
    const Rc<DxvkBuffer> surfaceMaterialBuffer = m_device->getCommon()->getSceneManager().getSurfaceMaterialBuffer();
    if (RtxOptions::logGeomDiag() && s_probeF_valid && surfaceMaterialBuffer != nullptr) {
      static constexpr uint32_t kProbeGRingSize = 3;
      static constexpr uint32_t kProbeGBytes    = uint32_t(kSurfaceMaterialGPUSize);
      static Rc<DxvkBuffer> sStagingG[kProbeGRingSize];
      static uint32_t sStagingGBaseIdx[kProbeGRingSize] = {};
      static uint64_t sStagingGBlasRef[kProbeGRingSize] = {};
      static bool sStagingGValid[kProbeGRingSize] = {};
      static uint32_t sProbeGFrame = 0;
      const uint32_t writeG = sProbeGFrame % kProbeGRingSize;
      const uint32_t readG  = (sProbeGFrame + 1) % kProbeGRingSize;

      for (uint32_t i = 0; i < kProbeGRingSize; ++i) {
        if (sStagingG[i].ptr() == nullptr) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = kProbeGBytes;
          sStagingG[i] = m_device->createBuffer(
            info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "Probe G - PI Material Template Readback");
        }
      }

      const bool logG = (sProbeGFrame % 60 == 0);
      if (sStagingGValid[readG] && logG) {
        const uint8_t* d = reinterpret_cast<const uint8_t*>(sStagingG[readG]->mapPtr(0));
        if (d != nullptr) {
          auto halfToFloat = [](uint16_t h) -> float {
            // Standard IEEE half -> float conversion, no denorm special-case needed for sane values.
            const uint32_t sign = (h & 0x8000u) << 16;
            const uint32_t exp  = (h & 0x7C00u) >> 10;
            const uint32_t mant = (h & 0x03FFu);
            uint32_t bits;
            if (exp == 0) {
              bits = sign; // 0 or denorm -> treat as 0 for log brevity
              if (mant != 0) {
                // Normalize denorm
                int e = -14;
                uint32_t m = mant;
                while ((m & 0x0400u) == 0) { m <<= 1; --e; }
                m &= 0x03FFu;
                bits = sign | (uint32_t(e + 127) << 23) | (m << 13);
              }
            } else if (exp == 31) {
              bits = sign | 0x7F800000u | (mant << 13);
            } else {
              bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
            }
            float f;
            memcpy(&f, &bits, 4);
            return f;
          };
          uint16_t w[32];
          memcpy(w, d, 64);
          const uint32_t matType = (w[0] & 0x3);
          Logger::info(str::format(
            "[PI-mat] blasRef=0x", std::hex, sStagingGBlasRef[readG], std::dec,
            " base=", sStagingGBaseIdx[readG],
            " matType=", matType, " (0=opaque 1=translucent 2=rayportal)",
            " flags=0x", std::hex, w[0], std::dec,
            " samplerIdx=", w[1],
            " albedoTexIdx=", w[2],
            " secondaryTexIdx=", w[3],
            " albedoRGBA=(", halfToFloat(w[4]), ",", halfToFloat(w[5]), ",",
                              halfToFloat(w[6]), ",", halfToFloat(w[7]), ")",
            " emissiveTexIdx=", w[12],
            " emissiveRGB=(", halfToFloat(w[16]), ",", halfToFloat(w[17]), ",",
                               halfToFloat(w[18]), ")",
            " emissiveIntensity=", halfToFloat(w[19]),
            " roughness=", halfToFloat(w[20]),
            " metallic=", halfToFloat(w[21])));
        }
        sStagingGValid[readG] = false;
      }

      const VkDeviceSize srcOffsetG = VkDeviceSize(s_probeF_baseSurfaceIndex) * kProbeGBytes;
      if (srcOffsetG + kProbeGBytes <= surfaceMaterialBuffer->info().size) {
        // GPU culling shader copies material template into per-instance slots
        // before this point; also BLAS build reads from this buffer. Barrier:
        // compute/transfer write → transfer read.
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
        ctx->copyBuffer(sStagingG[writeG], 0, surfaceMaterialBuffer, srcOffsetG, kProbeGBytes);
        sStagingGValid[writeG]   = true;
        sStagingGBaseIdx[writeG] = s_probeF_baseSurfaceIndex;
        sStagingGBlasRef[writeG] = s_probeE_blasRef;
      }
      ++sProbeGFrame;
    }
  }

  void AccelManager::buildParticleSurfaceMapping(std::vector<uint32_t>& surfaceIndexMapping) {
    // Simplify syntax for accessing the persistent containers
    auto& surfaceInfoLists = buildParticleSurfaceMappingFuncState.surfaceInfoLists;
    uint32_t& currIndex = buildParticleSurfaceMappingFuncState.currIndex;
    uint32_t& prevIndex = buildParticleSurfaceMappingFuncState.prevIndex;

    // Build surface index mapping for particle objects.
    surfaceInfoLists[currIndex].resize(m_reorderedSurfaces.size());
    std::unordered_map<uint32_t, std::vector<int>> curMaterialHashToSurfaceMap;
    for (uint32_t surfaceIndex = 0; surfaceIndex < m_reorderedSurfaces.size(); surfaceIndex++) {
      if (m_reorderedSurfaces[surfaceIndex] == nullptr) {
        // [GpuScene] hole
        surfaceInfoLists[currIndex][surfaceIndex].surfaceMaterialIndex = kSurfaceInvalidSurfaceMaterialIndex;
        continue;
      }
      RtInstance& surface = *m_reorderedSurfaces[surfaceIndex];

      // Only record objects that use unordered approximations.
      // In some cases, objects with unorder resolve flag will generate a set of billboards, each one occupies one "Surface" entry
      // in the shaders' surface array. These entries has identical information except the "firstIndex" member.
      // See "fillGeometryInfoFromBlasEntry()" for more details in generating indexOffsets.
      // See "uploadSurfaceData()" for how the "firstIndex" is fed to the shaders surface array.
      if (surface.usesUnorderedApproximations() && m_reorderedSurfacesFirstIndexOffset[surfaceIndex] == 0) {
        const RasterGeometry& geometryData = surface.getBlas()->input.getGeometryData();

        // Need to find the closest object with the same material, so use material ID as hash value, and record bounding box's center.
        surfaceInfoLists[currIndex][surfaceIndex] = { 
          surface.surface.surfaceMaterialIndex,
          geometryData.boundingBox.getTransformedCentroid(surface.getTransform()) };

        if (surface.getBlas()->buildRanges.size() > 0 && surface.getBlas()->buildGeometries.size() > 0) {
          curMaterialHashToSurfaceMap[surface.surface.surfaceMaterialIndex].push_back(surfaceIndex);
        }
      } else {
        surfaceInfoLists[currIndex][surfaceIndex].surfaceMaterialIndex = kSurfaceInvalidSurfaceMaterialIndex;
      }
    }

    // Fix missed surface mapping by searching among objects with the same hash value, and choose the closest one.
    for (int i = 0; i < surfaceIndexMapping.size(); i++) {
      // Skip objects that have surface mapping
      if (surfaceIndexMapping[i] != SURFACE_INDEX_INVALID) {
        continue;
      }

      if (i >= surfaceInfoLists[prevIndex].size()) {
        continue;
      }

      // Skip objects with different materials
      auto lastInfo = surfaceInfoLists[prevIndex][i];
      auto pCandidateList = curMaterialHashToSurfaceMap.find(lastInfo.surfaceMaterialIndex);
      if (pCandidateList == curMaterialHashToSurfaceMap.end()) {
        continue;
      }

      auto& candidateList = pCandidateList->second;
      float minDistanceSq = FLT_MAX;
      int bestSurfaceID = -1;

      // Iterate through the candidate list and find the closest one
      for (int ithCandidate = 0; ithCandidate < candidateList.size(); ithCandidate++) {
        int curSurfaceID = candidateList[ithCandidate];
        RtInstance& surface = *m_reorderedSurfaces[curSurfaceID];
        if (surface.getBlas()->buildGeometries.size() == 0) {
          continue;
        }

        // Calculate bounding box centers' distance
        const RasterGeometry& geometryData = surface.getBlas()->input.getGeometryData();
        Vector3 center = geometryData.boundingBox.getTransformedCentroid(surface.getTransform());
        float distanceSq = lengthSqr(center - lastInfo.worldPosition);
        if (distanceSq < minDistanceSq) {
          minDistanceSq = distanceSq;
          bestSurfaceID = curSurfaceID;
        }
      }

      // Use the closest surface
      if (bestSurfaceID != -1) {
        surfaceIndexMapping[i] = bestSurfaceID;
      }
    }
    // Make current previous
    std::swap(currIndex, prevIndex);
  }

  // [Perf.BuildBlas] upload{} split, written by uploadSurfaceData and read by
  // the buildBlases emit on the same thread in the same frame (dxvk-cs only):
  // [0] pack loop us, [1] prev->current mapping loop us, [2] delta upload +
  // [StaleTape] + verify us, [3] live surfaces packed.
  static int64_t s_uploadSurfaceSplitUs[4] = {};

  // Returns whether an instance's previous transform is the one uploaded with it in the previous frame.
  // A view-model correction is recomputed from camera matrices, so a few ULPs of difference are allowed.
  static bool continuesUploadedTransform(const Matrix4& previousObjectToWorld, const Matrix4& uploadedObjectToWorld) {
    constexpr float kRelativeTolerance = 1e-6f;
    for (uint32_t column = 0; column < 4; ++column) {
      for (uint32_t row = 0; row < 4; ++row) {
        const float previous = previousObjectToWorld[column][row];
        const float uploaded = uploadedObjectToWorld[column][row];
        if (!(std::abs(previous - uploaded) <= kRelativeTolerance * std::max({ 1.f, std::abs(previous), std::abs(uploaded) }))) {
          return false;
        }
      }
    }
    return true;
  }

  void AccelManager::uploadSurfaceData(Rc<DxvkContext> ctx) {
    ScopedCpuProfileZone();

    // Rotate the eye projections at the first upload of a frame. Only those of the frame just before are a previous frame.
    auto& uploadedEyes = uploadSurfaceDataFuncState.uploadedEyes;
    auto& previousFrameUploadedEyes = uploadSurfaceDataFuncState.previousFrameUploadedEyes;
    const uint32_t currentFrame = m_device->getCurrentFrameId();
    if (uploadSurfaceDataFuncState.uploadedEyesFrame != currentFrame) {
      if (uploadSurfaceDataFuncState.uploadedEyesFrame + 1 == currentFrame) {
        std::swap(uploadedEyes, previousFrameUploadedEyes);
      } else {
        previousFrameUploadedEyes.clear();
      }
      uploadSurfaceDataFuncState.uploadedEyesFrame = currentFrame;
    }
    uploadedEyes.clear();

    if (m_reorderedSurfaces.empty()) {
      // NV-DXVK [CamProbe prevSurf]: the snapshot describes m_reorderedSurfaces,
      // so it must not outlive it on an early out.
      m_probePrevSurfaceSlot.clear();
      return;
    }

    // Simplify syntax for accessing the persistent containers
    auto& surfaceIndexMapping = uploadSurfaceDataFuncState.surfaceIndexMapping;
    auto& eyeData = uploadSurfaceDataFuncState.eyeData;
    eyeData.clear();

    // Eye history is only collected while the shaders use it, so turning it on again starts without history.
    const bool collectEyeHistory = RtxOptions::Eye::enable() && RtxOptions::Eye::enableMotionVectors();

    // Surface buffer. m_reorderedSurfaces is the SLOT table (slice 8), so its
    // size is the high-water mark and holes are nullptr.
    const uint32_t slotCount = static_cast<uint32_t>(m_reorderedSurfaces.size());
    const auto surfacesGPUSize = size_t(slotCount) * kSurfaceGPUSize;

    // Allocate the instance buffer and copy its contents from host to device memory
    // STORAGE_BUFFER_BIT is required for the GPU PointInstancer culling shader
    // which writes per-instance surface data (transforms) directly into this buffer.
    // NV-DXVK (debug probe F): TRANSFER_SRC_BIT added so readback copies are legal.
    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT
      | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
      | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
      | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    // NV-DXVK: declare the stages/access this buffer is ACTUALLY used with.
    // accessBuffer() takes buffer->info().stages/access as the destination
    // scope of the barrier recorded at each write site, so under-declaring them
    // narrows every barrier generated for this buffer. The surface table is not
    // transfer-write-only: the PointInstancer culling compute shader both reads
    // the template and writes the fanned-out slots
    // (point_instancer_culling.comp.slang:133/142/147), and the ray tracing
    // shaders read it for surface/material resolution every frame. RT stage was
    // missing entirely — compare the TLAS buffer at :7647, which declares it.
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
      | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    info.size = align(surfacesGPUSize, kBufferAlignment);
    if (m_surfaceBuffer == nullptr || info.size > m_surfaceBuffer->info().size) {
      m_surfaceBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Surface Buffer");
      m_surfaceBufferReplaced = true;
    }

    uint32_t maxPreviousSurfaceIndex = 0;

    // NV-DXVK [GpuScene] slice 8: THE OUTPUT TEST. Every live slot is packed
    // and compared against the delta mirror; only slots whose bytes differ are
    // sent (m_surfaceDelta.upload below). This replaced a whole-table pack into
    // a scratch vector and a whole-table upload every frame.
    m_surfaceDelta.beginFrame(slotCount, m_surfaceBufferReplaced);
    m_surfaceBufferReplaced = false;
    const uint64_t timeUs = GlobalTime::get().absoluteTimeUs();

    // NV-DXVK [StaleTape, 2026-08-21]: do the surfaces we are about to upload
    // still index buffers that exist? This is the acceptance gate for stable
    // buffer identity, and it is also where the buffer table learns which of its
    // slots are still referenced.
    //
    // WHAT IT USED TO CATCH. m_bufferCache was an append-only TAPE, cleared whole
    // at SceneManager::onFrameEnd every frame and rebuilt by updateBufferCache,
    // which runs only for geometry PROCESSED THIS FRAME. A buffer index was a
    // position in one frame's tape and meant nothing in the next one, so an
    // instance kept alive but not redrawn -- [ReapJoin] starved=, 227/frame in
    // the run that died -- re-uploaded its surface every frame carrying indices
    // from an older and possibly LONGER tape. Tape lengths swung 822 to 1508
    // ([MatChurn] bufSlots=/bufPeak=), so an index past the end was not
    // hypothetical: 1032 stale uploads over 70 frames, worst 691 slots past the
    // end. Past the end of the bindless array's written region is an undefined
    // descriptor (declared for kMaxBindlessResources with
    // VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT), which the hardware follows as
    // an arbitrary address -- the DMA page fault.
    //
    // WHAT IT CATCHES NOW. Slots are stable and are freed only on evidence, so
    // this should read zero. Two ways it can fail, counted apart because they
    // mean different things:
    //   oob   an index past the end of the table. Nothing hands these out any
    //         more, so a non-zero count means a surface is carrying an index
    //         from before a SceneManager::clear() renumbered everything.
    //   dead  an index inside the table pointing at a slot that was reclaimed.
    //         This is the one to watch: it means the reclaim sweep freed a slot
    //         while a live surface still referenced it, so the quiet-frame
    //         evidence was not sufficient. Left alone it becomes a live WRONG
    //         buffer as soon as the slot is handed to something else, which is
    //         silently wrong geometry with nothing else to catch it.
    //
    // No shader change and no GPU readback, which matters because the GPU-side
    // OOB probe answered a DIFFERENT question and read zero for a whole session:
    // [Coverage] OOBWhy counts an out-of-range SURFACE index, and this failure
    // produces none -- the surface index is perfectly valid, it is the BUFFER
    // index inside the surface that is stale.
    //
    // I7 -- SLICE 8 MUST NOT SHORTEN THIS. The reference marking below is the
    // evidence BufferSlotTable::reclaim() frees on (ARCHITECTURE_OVERHAUL sec
    // 0.1 item 4). The delta upload skips unchanged slots, but it does NOT skip
    // this: every live surface still marks all its buffer indices every frame,
    // from inside the same loop that packs it, so no delta decision can ever
    // starve the reclaim sweep of a reference.
    SceneManager& sceneManager = m_device->getCommon()->getSceneManager();
    const std::vector<RaytraceBuffer>& bufferTable = sceneManager.getBufferTable();
    const uint32_t tableCount = static_cast<uint32_t>(bufferTable.size());
    const uint32_t frameId = m_device->getCurrentFrameId();
    uint32_t staleSurfaces = 0;
    uint32_t maxBufferIndex = 0;
    uint32_t oobIndices = 0;
    uint32_t deadIndices = 0;
    uint32_t liveSurfaces = 0;

    // NV-DXVK [GpuScene] slice 8b: THE CHANGED-SLOT PREDICTOR -- no full pack.
    //
    // Slice 8's output test packed every live slot to find the ~13% whose bytes
    // moved (surf{chg=223/1707}, pack=354-365 us). A slot's device copy is a
    // pure function of its owner's RtSurface (fields + instancesToObject /
    // eyeParams pointees), the slot's firstIndex offset and the slot index, so
    // it can only move when one of those does. Proven unchanged, and KEPT
    // rather than packed, is a slot with:
    //   - the same owner object (cacheIdentity, unique per allocation -- no ABA)
    //   - the same firstIndex offset (bucket runs re-derive these)
    //   - a mirror that still vouches for the device copy (not replaced, not
    //     GPU-rewritten, not invalidated)
    //   - no PointInstancer run (the template is GPU-rewritten every frame)
    //   - an owner NOT stamped this frame. Every lifecycle path that updates an
    //     instance stamps it, because garbageCollection reaps anything that is
    //     not stamped: processDrawCallState, preserveInstance,
    //     ResidentScene::touch, the portal and view-model clones.
    //   - the same linked BLAS at the same surfaceInputGen, which catches the
    //     one writer that does NOT stamp: SceneManager::syncLinkedInstances.
    //
    // VERIFY FIRST, SKIP SECOND (I8). Under rtx.gpuScene.verify every slot is
    // still packed and the prediction is SCORED: a predicted-unchanged slot
    // whose bytes moved is a skipFail, billed to the 16-byte rows that moved.
    // With verify off, predicted-unchanged slots are kept, and every
    // kSurfacePackSampleInterval-th frame packs everything and scores it anyway.
    // Any skipFail quarantines skipping for the session -- the full pack that
    // found it has already corrected the device copy.
    constexpr bool     kSurfacePackChangedOnly     = true;
    constexpr uint32_t kSurfacePackSampleInterval = 64u;
    const bool gsVerifyOn = RtxOptions::GpuScene::verify();
    const bool sampleFrame = ((++m_surfPackFrame) % kSurfacePackSampleInterval) == 0u;
    // The prediction is computed whenever it can be scored; a quarantine only
    // stops it being ACTED on. Under verify nothing is skipped, so scoring after
    // a fail costs nothing and is the only way to see whether the fail repeats
    // and who it belongs to (2026-09-13 20:47: one event, 19 slots, rows 0x24,
    // then the first version stopped looking).
    const bool predictOn = kSurfacePackChangedOnly && (gsVerifyOn || !m_surfPack.quarantined);
    const bool skipArmed = predictOn && !m_surfPack.quarantined && !gsVerifyOn && !sampleFrame;
    const bool scoring   = predictOn && (gsVerifyOn || sampleFrame);
    std::string failDetail;
    uint32_t failDetailN = 0u;
    static uint32_t s_failEventsLogged = 0u;
    if (m_slotInputs.size() < slotCount) {
      m_slotInputs.resize(slotCount);
    }
    ++m_surfPack.frames;
    if (scoring) {
      ++m_surfPack.scored;
    }
    uint32_t frameSkipFail = 0u, frameFailRows = 0u, firstFailSlot = ~0u;

    // [StaleTape] + the reference observation, once per live surface. PI
    // duplicates carry the template's indices, so the template marks them.
    //
    // kSurfaceInvalidBufferIndex is the "not bound" sentinel and is never
    // dereferenced by the shader, so it must not count as stale.
    //
    // The VGUI trio is included even though it is bound on a handful of
    // surfaces: those slices come from the game's own dynamic SRVs, so they
    // are the ones that actually churn, and a slot nobody reports a
    // reference for is a slot the sweep will reclaim.
    auto observeRefs = [&](const auto& indices) {
        bool stale = false;
        for (const uint32_t idx : indices) {
          if (idx == kSurfaceInvalidBufferIndex) {
            continue;
          }
          maxBufferIndex = std::max(maxBufferIndex, idx);
          if (idx >= tableCount) {
            ++oobIndices;
            stale = true;
            continue;
          }
          if (!bufferTable[idx].defined()) {
            ++deadIndices;
            stale = true;
            continue;
          }
          // THE REFERENCE OBSERVATION. Every live surface reports here every
          // frame, packed or kept, so this is the complete set of slots in use,
          // and a slot that stops appearing has genuinely stopped being read --
          // which is what lets the reclaim sweep recycle it without guessing at
          // instance lifetimes. A KEPT slot reports the indices its device copy
          // holds (SurfaceSlotInputs::bufRefs), which is what the GPU reads.
          sceneManager.markBufferSlotReferenced(idx, frameId);
        }
        staleSurfaces += stale ? 1u : 0u;
    };

    // [Perf.BuildBlas] upload{} split: the pack loop, the previous->current
    // mapping loop, and everything else. Published through
    // s_uploadSurfaceSplitUs for the line in buildBlases, which runs this.
    const auto tUpPack0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < slotCount; ++i) {
      RtInstance* const currentInstancePtr = m_reorderedSurfaces[i];
      if (currentInstancePtr == nullptr) {
        continue;  // a hole: no run owns it and nothing references it
      }
      ++liveSurfaces;
      const auto& currentInstance = *currentInstancePtr;
      RtSurface& currentSurface = currentInstancePtr->surface;

      // For PointInstancer entries beyond the first, do nothing.  The GPU culling shader will
      // patch per-instance transforms and set per-instance customInstanceIndex later.
      const bool isPiRun = currentSurface.instancesToObject != nullptr && currentSurface.surfaceIndexOfFirstInstance != SIZE_MAX;
      if (isPiRun && i > currentSurface.surfaceIndexOfFirstInstance) {
        m_surfaceDelta.gpuOwned(i);
      } else {
        SurfaceSlotInputs& in = m_slotInputs[i];
        // An instance unlinked for GC may name a BlasEntry that no longer
        // exists, so it is never read through and the slot is packed.
        const BlasEntry* blas = currentInstance.isUnlinkedForGC() ? nullptr : currentInstance.getBlas();
        // Two inputs move without the owner being stamped, so their slots are
        // always packed: a scrolling texture's transform follows the clock, and
        // an eye's eyeDataIndex is its position in this frame's eye list.
        const bool unchanged = predictOn
            && !isPiRun
            && currentSurface.textureScrollSpeed == Vector2(0.f)
            && !currentSurface.eyeParams
            && blas != nullptr
            && m_surfaceDelta.vouches(i)
            && in.ownerIdent == currentInstance.getCacheIdentity()
            && in.firstIndexOffset == m_reorderedSurfacesFirstIndexOffset[i]
            && currentInstance.getFrameLastUpdated() != frameId
            && in.blas == blas
            && in.blasGen == blas->surfaceInputGen;
        if (unchanged) {
          ++m_surfPack.predicted;
        }

        if (unchanged && skipArmed) {
          m_surfaceDelta.keep(i);
          ++m_surfPack.skipped;
          observeRefs(in.bufRefs);
        } else {
          uint32_t eyeDataIndex = eyeDataIndexInvalid;
          if (currentSurface.eyeParams) {
            eyeDataIndex = static_cast<uint32_t>(eyeData.size());
            assert(eyeDataIndex < eyeDataIndexInvalid);
            const RtEyeParams& eyeParams = *currentSurface.eyeParams;
            // The entry starts zeroed, without a previous projection.
            EyeData& eye = eyeData.emplace_back();
            eye.origin = eyeParams.eyeballOrigin;
            eye.correctionIndex = eyeParams.eyeViewModelMode;
            eye.basisU = eyeParams.eyeRightU;
            eye.basisV = eyeParams.eyeUpV;

            if (collectEyeHistory) {
              // An instance keeps its cache identity for its lifetime. Without an eye in the previous frame there is no eye motion.
              const uint64_t cacheIdentity = currentInstance.getCacheIdentity();
              uploadedEyes[cacheIdentity] = UploadedEye { eyeParams, currentSurface.objectToWorld };
              const auto previous = previousFrameUploadedEyes.find(cacheIdentity);

              // A teleport or a repaired instance history moves the previous transform away from the uploaded one.
              // The saved projection is then in another space, so the eye gets no eye motion.
              if (previous != previousFrameUploadedEyes.end() &&
                  continuesUploadedTransform(currentSurface.prevObjectToWorld, previous->second.objectToWorld)) {
                const RtEyeParams& prevEyeParams = previous->second.params;
                eye.hasPreviousProjection = true;
                eye.previousOrigin = prevEyeParams.eyeballOrigin;
                eye.previousBasisU = prevEyeParams.eyeRightU;
                eye.previousBasisV = prevEyeParams.eyeUpV;
              }
            }
          }

          // Split instance geometry need to have their first index offset set in their corresponding surface instances
          std::size_t dataOffset = 0;
          currentSurface.firstIndex += m_reorderedSurfacesFirstIndexOffset[i];
          // The material table is laid out per surface, so the material index equals the surface index
          currentSurface.writeGPUData(m_surfaceDelta.scratch(), dataOffset, i, timeUs, i, eyeDataIndex);
          currentSurface.firstIndex -= m_reorderedSurfacesFirstIndexOffset[i];
          assert(dataOffset == kSurfaceGPUSize);

          // Surface::skipsBackFace (data13.z bit 28): a blended surface whose back the game never draws.
          // Shadow rays do not cull, so without it they count both faces of a pane. It is written here
          // because the culling lives on the instance, not on RtSurface.
          if (!currentSurface.alphaState.isBlendingDisabled && !currentSurface.alphaState.isFullyOpaque &&
              (currentInstance.getVkInstance().flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR) == 0) {
            constexpr size_t kTextureFlagsOffset = 13 * 16 + 8;
            uint32_t textureFlags;
            std::memcpy(&textureFlags, m_surfaceDelta.scratch() + kTextureFlagsOffset, sizeof(textureFlags));
            textureFlags |= 1u << 28;
            std::memcpy(m_surfaceDelta.scratch() + kTextureFlagsOffset, &textureFlags, sizeof(textureFlags));
          }

          // THE SCORE. `unchanged` implies the mirror vouched for this slot, so
          // comparing against it before commit overwrites it is exact.
          if (unchanged && scoring) {
            const uint8_t* was = m_surfaceDelta.mirrorAt(i);
            const uint8_t* now = m_surfaceDelta.scratch();
            uint32_t rows = 0u;
            for (uint32_t r = 0; r < uint32_t(kSurfaceGPUSize / 16); ++r) {
              if (std::memcmp(was + r * 16u, now + r * 16u, 16u) != 0) {
                rows |= 1u << r;
              }
            }
            if (rows != 0u) {
              if (frameSkipFail == 0u) {
                firstFailSlot = i;
              }
              ++frameSkipFail;
              frameFailRows |= rows;
              // ATTRIBUTION (rule 8): which fields moved and what owns the slot.
              // flags1 is bytes 44-47, objectPickingValue 32-35, prev
              // translation 84-95, current translation 164-175.
              if (failDetailN < 3u && s_failEventsLogged < 8u) {
                ++failDetailN;
                uint32_t f1Was = 0u, f1Now = 0u, pickWas = 0u, pickNow = 0u;
                float ptWas[3], ptNow[3], ctNow[3];
                std::memcpy(&f1Was, was + 44, 4);   std::memcpy(&f1Now, now + 44, 4);
                std::memcpy(&pickWas, was + 32, 4); std::memcpy(&pickNow, now + 32, 4);
                std::memcpy(ptWas, was + 84, 12);   std::memcpy(ptNow, now + 84, 12);
                std::memcpy(ctNow, now + 164, 12);
                const bool prevIsCur = std::memcmp(&currentSurface.prevObjectToWorld,
                                                   &currentSurface.objectToWorld, sizeof(Matrix4)) == 0;
                failDetail += str::format(
                  " [slot=", i, " rows=0x", std::hex, rows,
                  " flags1=0x", f1Was, "->0x", f1Now, std::dec,
                  " pick=", pickWas, "->", pickNow,
                  " prevT=(", ptWas[0], ",", ptWas[1], ",", ptWas[2], ")->(",
                    ptNow[0], ",", ptNow[1], ",", ptNow[2], ")",
                  " curT=(", ctNow[0], ",", ctNow[1], ",", ctNow[2], ")",
                  " prevIsCur=", (prevIsCur ? 1 : 0),
                  " age=", currentInstance.getFrameAge(),
                  " ownSlot=", (currentInstance.getSurfaceIndex() == i ? 1 : 0),
                  " offset=", m_reorderedSurfacesFirstIndexOffset[i],
                  " rend=", (currentInstance.isCreatedByRenderer() ? 1 : 0),
                  " vm=", (currentInstance.isViewModel() ? 1 : 0),
                  " cat=0x", std::hex, uint64_t(currentInstance.getCategoryFlags().raw()), std::dec,
                  " mask=0x", std::hex, uint32_t(currentInstance.getVkInstance().mask), std::dec,
                  " blas{touched=", blas->frameLastTouched, " updated=", blas->frameLastUpdated,
                  " linked=", blas->getLinkedInstances().size(),
                  " gen=", in.blasGen, "/", blas->surfaceInputGen, "}]");
              }
            }
          }

          // The PI template is written back by the culling shader (instance 0's
          // transform, in GPU float), so the mirror stops vouching for it.
          m_surfaceDelta.commit(i, isPiRun);

          const RtSurface& s = currentSurface;
          in.ownerIdent       = currentInstance.getCacheIdentity();
          in.blas             = blas;
          in.blasGen          = (blas != nullptr) ? blas->surfaceInputGen : 0u;
          in.firstIndexOffset = m_reorderedSurfacesFirstIndexOffset[i];
          in.bufRefs = {
            s.positionBufferIndex, s.previousPositionBufferIndex, s.normalBufferIndex,
            s.texcoordBufferIndex, s.color0BufferIndex, s.indexBufferIndex,
            static_cast<uint32_t>(s.vguiFontBoundsBufferIndex),
            static_cast<uint32_t>(s.vguiImgBoundsBufferIndex),
            static_cast<uint32_t>(s.vguiStylesBufferIndex),
            s.texcoordBoundsBufferIndex,
            static_cast<uint32_t>(s.particlePickingBufferIndex),
          };
          observeRefs(in.bufRefs);
        }
      }

      // Find the size of the surface mapping buffer
      // Skip SURFACE_INDEX_INVALID (new instances with no previous-frame data) to avoid
      // oversizing the mapping vector
      const uint32_t prevIdx = currentInstance.getPreviousSurfaceIndex();
      if (prevIdx != SURFACE_INDEX_INVALID) {
        maxPreviousSurfaceIndex = std::max(maxPreviousSurfaceIndex, prevIdx);
      }
    }

    const auto tUpPack1 = std::chrono::steady_clock::now();
    s_uploadSurfaceSplitUs[0] = std::chrono::duration_cast<std::chrono::microseconds>(tUpPack1 - tUpPack0).count();
    s_uploadSurfaceSplitUs[3] = liveSurfaces;

    // Slice 8b: a fail is a writer the predictor does not know about. Named by
    // slot and by 16-byte rows of RtSurface::writeGPUData's layout -- row 0
    // buffer indices + flags0 + geometry hash, 1-2 offsets / picking value /
    // strides / firstIndex / flags1, 3-5 prev transform, 6-7 normal matrix,
    // 8-10 transform, 11-12 texture transform, 13 spritesheet / tFactor /
    // texture ops, 14 clip plane or VGUI, 15 texcoord bounds or VGUI + eye
    // index + material index -- then quarantined.
    if (frameSkipFail != 0u) {
      m_surfPack.skipFail += frameSkipFail;
      m_surfPack.failRows |= frameFailRows;
      m_surfPack.quarantined = true;
      if (s_failEventsLogged < 8u) {
        ++s_failEventsLogged;
        const RtInstance* failInst = m_reorderedSurfaces[firstFailSlot];
        Logger::warn(str::format(
          "[GpuScene] SKIP-FAIL f=", frameId,
          " slots=", frameSkipFail, "/", liveSurfaces,
          " rows=0x", std::hex, frameFailRows, std::dec,
          " first{slot=", firstFailSlot,
          " lastUpdated=", (failInst != nullptr ? failInst->getFrameLastUpdated() : 0u),
          " created=", (failInst != nullptr && failInst->isCreatedThisFrame(frameId) ? 1 : 0), "}",
          " verify=", (gsVerifyOn ? 1 : 0),
          failDetail,
          "  <- predicted-unchanged surface slots whose bytes moved; skipping is quarantined"
          " for the session, scoring continues under verify (first 8 events logged)"));
      }
    }

    m_surfaceDelta.upload(ctx.ptr(), m_surfaceBuffer);

    // Silent when clean. A non-zero count is the defect, so it must not be
    // throttled away on the frame it first appears.
    if (staleSurfaces != 0) {
      Logger::warn(str::format(
        "[StaleTape] f=", frameId,
        " staleSurfaces=", staleSurfaces,
        "/", liveSurfaces,
        " oob=", oobIndices,
        " dead=", deadIndices,
        " maxBufferIndex=", maxBufferIndex,
        " tableCount=", tableCount,
        "  <- surfaces uploaded with buffer indices that name no live buffer"));
    }

    // [GpuScene] THE GATE: device buffer vs mirror, read back. See rtx.gpuScene.verify.
    if (RtxOptions::GpuScene::verify()) {
      m_surfaceDelta.harvestVerify(frameId);
      const uint32_t interval = std::max(1u, RtxOptions::GpuScene::verifyInterval());
      if ((frameId % interval) == 0u) {
        m_surfaceDelta.scheduleVerify(ctx.ptr(), m_device, m_surfaceBuffer, frameId);
      }
    }

    // The GPU's SharedSurfaceIndex texture may reference any surface index from the
    // previous frame.  Ensure the mapping covers at least the previous frame's surface
    // count so those GPU lookups read SURFACE_INDEX_INVALID rather than stale buffer data.
    auto& previousFrameSurfaceCount = uploadSurfaceDataFuncState.previousFrameSurfaceCount;
    if (previousFrameSurfaceCount > 0) {
      maxPreviousSurfaceIndex = std::max(maxPreviousSurfaceIndex, previousFrameSurfaceCount - 1);
    }
    previousFrameSurfaceCount = static_cast<uint32_t>(m_reorderedSurfaces.size());

    // NV-DXVK [SurfaceDelta]: probe REMOVED with slice 8 (2026-09-12). It
    // measured the delta-upload opportunity without changing what was uploaded
    // (one memcmp + one copy of the whole surface array per frame). Its reading
    // on a held scene -- changed=26/1897 (1%), slotChurn=1 -- is what cleared
    // slice 8 to be built; the [GpuScene] line now reports the same two
    // quantities (surf{chg=,up=} and runs{moved=}) off the live mechanism, and
    // rtx.logSurfaceDelta went with it. The [StaleTape] block that used to sit
    // here now runs inside the pack loop above.

    // Eye data, indexed by Surface::eyeDataIndex. The buffer is created with the first eye.
    if (!eyeData.empty()) {
      info.size = align(eyeData.size() * sizeof(EyeData), kBufferAlignment);
      if (m_eyeDataBuffer == nullptr || info.size > m_eyeDataBuffer->info().size) {
        m_eyeDataBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Eye Data Buffer");
      }
      ctx->writeToBuffer(m_eyeDataBuffer, 0, eyeData.size() * sizeof(EyeData), eyeData.data());
    }

    // Allocate and initialize the surface mapping buffer
    surfaceIndexMapping.resize(maxPreviousSurfaceIndex + 1);
    std::fill(surfaceIndexMapping.begin(), surfaceIndexMapping.end(), SURFACE_INDEX_INVALID);
    
    // NV-DXVK [CamProbe prevSurf]: sized and reset here, filled alongside
    // surfaceIndexMapping below. Assigned unconditionally so a frame that maps
    // nothing leaves every slot INVALID rather than last frame's answer - a
    // stale predecessor is worse than no predecessor, because it reads as a
    // successful link.
    m_probePrevSurfaceSlot.assign(m_reorderedSurfaces.size(), uint32_t(SURFACE_INDEX_INVALID));

    // Assign surface indices to instances that don't have one yet (i.e. those that
    // entered m_reorderedSurfaces via addBlas or bucket insertion rather than the
    // early setSurfaceIndex path for zero-mask OMM/billboard instances).
    // Also populate the previous-->current frame surface index mapping.
    const auto tUpMap0 = std::chrono::steady_clock::now();
    s_uploadSurfaceSplitUs[2] = std::chrono::duration_cast<std::chrono::microseconds>(tUpMap0 - tUpPack1).count();
    for (uint32_t surfaceIndex = 0; surfaceIndex < m_reorderedSurfaces.size(); surfaceIndex++) {
      if (m_reorderedSurfaces[surfaceIndex] == nullptr) {
        continue;  // [GpuScene] hole
      }
      RtInstance& surface = *m_reorderedSurfaces[surfaceIndex];

      if (surface.getSurfaceIndex() == SURFACE_INDEX_INVALID) {
        surface.setSurfaceIndex(surfaceIndex);

        // NV-DXVK: PointInstancer instances own a RANGE of surface slots, not
        // one. addPointInstancerBlas reserves instanceCount consecutive
        // entries all pointing at this same RtInstance (:7882) and the GPU
        // culling shader writes surfaceBuffer[baseSurfaceIndex + instanceIdx]
        // for each of them.
        //
        // This branch used to map ONLY the base slot. Since the enclosing
        // `getSurfaceIndex() == SURFACE_INDEX_INVALID` test is true only for
        // the FIRST of the N duplicate entries — setSurfaceIndex above clears
        // it for the rest — and the general mapping branch below explicitly
        // excludes PI (`!surface.surface.instancesToObject`), slots 1..N-1
        // received no previous->current entry at all. A 259-instance
        // PointInstancer got 17 mapping entries covering 259 slots.
        //
        // That is only harmless if base indices hold still, and they do not:
        // surfaceIndex is literally position in m_reorderedSurfaces (:7866),
        // the stability sort at :1083 orders only stablePropId != 0 instances
        // and leaves propId==0 in raw insertion order, and instance GC
        // reshuffles that order by swap+pop_back every frame. [PIWatch]
        // measured baseSurfaceIndex changing on 67-86 of 86 batches on EVERY
        // frame, 0 quiet frames in 2711 — one batch visited 30 distinct base
        // slots. So an unmapped previous index resolves to whatever object
        // occupies that absolute slot this frame, and because the batch is the
        // unit that moves, its whole instance range goes wrong together.
        //
        // Map the full range instead. Slot i corresponds to instanceIdx i in
        // both frames because instanceIdx is the index into the batch's
        // instancesToObject vector, which is owned by the replacement asset
        // and not rebuilt per frame.
        if (surface.surface.instancesToObject) {
          assert(surfaceIndex == surface.surface.surfaceIndexOfFirstInstance);

          // Count the slots actually reserved this frame. Taken from the
          // duplicate run in m_reorderedSurfaces rather than from
          // instancesToObject->size(), because addPointInstancerBlas CLAMPS
          // instanceCount when the range would cross SURFACE_INDEX_MAX_VALUE
          // (:7871) — trusting the transform count would walk past the end of
          // what was reserved.
          uint32_t curCount = 1;
          while (surfaceIndex + curCount < m_reorderedSurfaces.size()
              && m_reorderedSurfaces[surfaceIndex + curCount] == &surface) {
            ++curCount;
          }

          const uint32_t prevBase  = surface.getPreviousSurfaceIndex();
          const uint32_t prevCount = surface.getPreviousSurfaceCount();
          if (prevBase != SURFACE_INDEX_INVALID) {
            // If the batch changed size, only the overlap can be carried over;
            // the rest legitimately has no predecessor.
            const uint32_t n = std::min(prevCount, curCount);
            for (uint32_t i = 0; i < n; ++i) {
              const uint32_t from = prevBase + i;
              if (from < surfaceIndexMapping.size()) {
                surfaceIndexMapping[from] = surfaceIndex + i;
              }
              // NV-DXVK [CamProbe prevSurf]: the same link, stored forward so a
              // probe line keyed on the CURRENT slot can name its predecessor
              // without inverting the mapping. Per-slot, not per-batch: slot
              // surfaceIndex+i came from prevBase+i because i is the index into
              // instancesToObject, which the replacement asset owns and does not
              // rebuild per frame. Recording only the batch base here would
              // repeat the defect the range mapping above exists to fix.
              if (surfaceIndex + i < m_probePrevSurfaceSlot.size()) {
                m_probePrevSurfaceSlot[surfaceIndex + i] = from;
              }
            }
          }
          surface.setPreviousSurfaceIndex(surfaceIndex);
          surface.setPreviousSurfaceCount(curCount);
        }
      }

      if (surface.getBillboardCount() == 0 && !surface.surface.instancesToObject) {
        if (surface.getPreviousSurfaceIndex() != SURFACE_INDEX_INVALID) {
          surfaceIndexMapping[surface.getPreviousSurfaceIndex()] = surfaceIndex;
          // NV-DXVK [CamProbe prevSurf]: read before the overwrite on the very
          // next line - that call is what makes this value unrecoverable later.
          if (surfaceIndex < m_probePrevSurfaceSlot.size()) {
            m_probePrevSurfaceSlot[surfaceIndex] = surface.getPreviousSurfaceIndex();
          }
        }
        surface.setPreviousSurfaceIndex(surfaceIndex);
        // NV-DXVK: keep the count in step. A single-slot instance is the
        // default, but an RtInstance that was a PointInstancer on an earlier
        // frame would otherwise keep a stale multi-slot count and, if it went
        // back to being one, map a range it no longer owns.
        surface.setPreviousSurfaceCount(1);
      }
    }

    s_uploadSurfaceSplitUs[1] = std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::steady_clock::now() - tUpMap0).count();

    if (RtxOptions::trackParticleObjects()) {
      buildParticleSurfaceMapping(surfaceIndexMapping);
    }

    // Create and upload the primitive id prefix sum buffers.
    //
    // NV-DXVK [GpuScene] slice 8: SWAP, then send only what differs. The old
    // path re-uploaded BOTH arrays every frame, including last frame's array
    // into the second buffer -- which, after a swap, already holds it. Each
    // buffer's CPU twin (m_prefixSumHeld*) is compared before sending, so a
    // settled scene sends nothing, and a frame that skipped this function
    // (no surfaces) cannot leave the "last" buffer out of step: it is checked
    // against the array it must hold, not assumed.
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
    auto updatePrefixSumBuffer = [&info, this, ctx](const std::vector<uint32_t>& prefixSumList, Rc<DxvkBuffer>& prefixSumBuffer,
                                                    std::vector<uint32_t>& held) {
      info.size = std::max(prefixSumList.size(), 1llu) * sizeof(prefixSumList[0]);

      bool replaced = false;
      if (prefixSumBuffer == nullptr || info.size > prefixSumBuffer->info().size) {
        prefixSumBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Prefixsum Buffer");
        replaced = true;
      }

      if (prefixSumList.size() > 0 && (replaced || prefixSumList != held)) {
        ctx->writeToBuffer(prefixSumBuffer, 0, prefixSumList.size() * sizeof(prefixSumList[0]), prefixSumList.data());
        held = prefixSumList;
      }
    };

    std::swap(m_primitiveIDPrefixSumBuffer, m_primitiveIDPrefixSumBufferLastFrame);
    std::swap(m_prefixSumHeldCurrent, m_prefixSumHeldLast);
    updatePrefixSumBuffer(m_reorderedSurfacesPrimitiveIDPrefixSum, m_primitiveIDPrefixSumBuffer, m_prefixSumHeldCurrent);
    updatePrefixSumBuffer(m_reorderedSurfacesPrimitiveIDPrefixSumLastFrame, m_primitiveIDPrefixSumBufferLastFrame, m_prefixSumHeldLast);

    // Create and upload the surface mapping buffer. With persistent slots the
    // mapping is identity for everything that survived, so on a settled scene
    // it repeats exactly; an identical mapping is not re-sent.
    if (!surfaceIndexMapping.empty()) {
      info.size = align(surfaceIndexMapping.size() * sizeof(int), kBufferAlignment);
      bool replaced = false;
      if (m_surfaceMappingBuffer == nullptr || info.size > m_surfaceMappingBuffer->info().size) {
        m_surfaceMappingBuffer = m_device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXAccelerationStructure, "Surface Mapping Buffer");
        replaced = true;
      }

      auto& uploadedMapping = uploadSurfaceDataFuncState.uploadedSurfaceIndexMapping;
      if (replaced || surfaceIndexMapping != uploadedMapping) {
        ctx->writeToBuffer(m_surfaceMappingBuffer, 0, surfaceIndexMapping.size() * sizeof(surfaceIndexMapping[0]), surfaceIndexMapping.data());
        uploadedMapping = surfaceIndexMapping;
      }
    }
  }

  void AccelManager::buildBlases(Rc<DxvkContext> ctx,
                                 DxvkBarrierSet& execBarriers,
                                 const CameraManager& cameraManager,
                                 OpacityMicromapManager* opacityMicromapManager,
                                 const InstanceManager& instanceManager,
                                 const std::vector<TextureRef>& textures,
                                 const std::vector<RtInstance*>& instances,
                                 const std::vector<std::unique_ptr<BlasBucket>>& blasBuckets,
                                 std::vector<VkAccelerationStructureBuildGeometryInfoKHR>& blasToBuild,
                                 std::vector<VkAccelerationStructureBuildRangeInfoKHR*>& blasRangesToBuild,
                                 const std::vector<VkTransformMatrixKHR>& instanceTransforms,
                                 size_t& totalScratchMemory) {
    ScopedGpuProfileZone(ctx, "buildBLAS");

    // [Perf.BuildBlas] CPU wall-time sub-split. buildBlases is the largest leaf
    // of mergeInstancesIntoBlas (~6.2 ms, 45% of merge) and it spends that with
    // bBuild=0 — zero full BLAS rebuilds — so the cost is NOT acceleration
    // structure construction. Split it to find what it actually is. Same gate
    // and throttle as [Perf.PrepScene] / [Perf.Merge] so all three lines land on
    // the same frame and can be read together.
    auto tBb = std::chrono::steady_clock::now();
    int64_t bb_upload = 0, bb_omm = 0, bb_census = 0, bb_createBufs = 0,
            bb_scratch = 0, bb_build = 0;
    auto markBb = [&tBb](int64_t& sink) {
      const auto now = std::chrono::steady_clock::now();
      sink = std::chrono::duration_cast<std::chrono::microseconds>(now - tBb).count();
      tBb = now;
    };
    // Read the diagnostic switch once for the whole function.
    const bool geomDiagOn = RtxOptions::logGeomDiag();

    // Upload surfaces before opacity micromap generation which reads the surface data on the GPU
    uploadSurfaceData(ctx);
    markBb(bb_upload);

    // Clear any stale OMM bindings from cached geometry data.  This must happen
    // unconditionally because buildGeometries are cached across frames and the
    // bucket copies them via tryAddInstance — a stale pNext from a previous bind
    // would otherwise survive even when OMMs are completely disabled.
    for (auto& blasBucket : blasBuckets) {
      for (auto& geo : blasBucket->geometries) {
        geo.geometry.triangles.pNext = nullptr;
      }
    }

    // Build and bind opacity micromaps.
    // Baking reads the surface buffer, which a cleared scene does not have until a frame adds a surface.
    if (opacityMicromapManager && opacityMicromapManager->isActive() && m_surfaceBuffer != nullptr) {
      opacityMicromapManager->buildOpacityMicromaps(ctx, textures, cameraManager.getLastCameraCutFrameId());

      // Bind opacity micromaps
      for (auto& blasBucket : blasBuckets) {
        blasBucket->boundOmmBuffers.clear();
        for (uint32_t i = 0; i < blasBucket->geometries.size(); i++) {
          Rc<DxvkOpacityMicromap> boundOmmBuffer;
          auto ommSourceHash = opacityMicromapManager->tryBindOpacityMicromap(ctx, *blasBucket->originalInstances[i], blasBucket->instanceBillboardIndices[i],
                                                         blasBucket->geometries[i], instanceManager, &boundOmmBuffer);
          if (ommSourceHash != kEmptyHash) {
            blasBucket->hasOmmInstances = true;
          }
          if (boundOmmBuffer.ptr()) {
            blasBucket->boundOmmBuffers.emplace_back(std::move(boundOmmBuffer));
          }
        }
      }

      opacityMicromapManager->onBlasBuild(ctx);
    }
    markBb(bb_omm);

    // NV-DXVK [perf]: [Perf.Tlas] — how much of the scene the traversal unit has
    // to treat as NON-OPAQUE.
    //
    // Why this and not another option toggle: a non-opaque hit does not end
    // traversal. The hardware invokes an any-hit shader, that shader samples the
    // alpha texture, and if the texel is transparent traversal resumes from the
    // same point. That cost lives in traversal, which is precisely why it would
    // be invariant to every *shading*-side knob already tried (secondary bounces,
    // integrator, PSR, resolver interactions) — all of which were flat against a
    // 130 ms gb_primaryRays. An opacity micromap removes the invocation for
    // micro-triangles that are known fully-opaque or fully-transparent, so what
    // matters is not whether OMM is enabled but how many non-opaque PRIMITIVES
    // actually ended up with one bound.
    //
    // Counted in primitives, not instances: 400 instances says nothing about
    // traversal cost when one of them can hold 26k triangles.
    //
    // Effective opacity follows the Vulkan rule — the instance's FORCE_OPAQUE /
    // FORCE_NO_OPAQUE flags override the geometry's OPAQUE bit — because the
    // override is what the traversal unit actually sees, and this codebase sets
    // FORCE_NO_OPAQUE on several paths that also set the geometry OPAQUE bit
    // (clip planes, alpha-blended, unordered), so reading either one alone gives
    // the wrong answer.
    //
    // NV-DXVK [perf]: gated on rtx.logGeomDiag. Only the 5-second LOG was
    // throttled — the accumulation walked every bucket and every geometry in it
    // on every frame, inside the frame's largest CPU leaf.
    if (geomDiagOn) {
      struct TlasCensus {
        uint64_t frames = 0;
        uint64_t geoms = 0, prims = 0;
        uint64_t opaqueGeoms = 0, opaquePrims = 0;
        uint64_t anyHitGeoms = 0, anyHitPrims = 0;
        uint64_t ommGeoms = 0, ommPrims = 0;          // subset of anyHit* with an OMM bound
        uint64_t forcedNoOpaqueGeoms = 0;             // instance flag overrode an OPAQUE geometry
        uint64_t buckets = 0;
        std::chrono::steady_clock::time_point lastLog {};
      };
      static TlasCensus s_census;

      ++s_census.frames;
      s_census.buckets += blasBuckets.size();

      for (const auto& blasBucket : blasBuckets) {
        const size_t count = blasBucket->geometries.size();
        for (size_t i = 0; i < count; ++i) {
          const VkAccelerationStructureGeometryKHR& geo = blasBucket->geometries[i];
          if (geo.geometryType != VK_GEOMETRY_TYPE_TRIANGLES_KHR)
            continue;

          const uint32_t prims = (i < blasBucket->primitiveCounts.size())
            ? blasBucket->primitiveCounts[i] : 0u;

          VkGeometryInstanceFlagsKHR instFlags = 0;
          if (i < blasBucket->originalInstances.size() && blasBucket->originalInstances[i] != nullptr)
            instFlags = blasBucket->originalInstances[i]->getVkInstance().flags;

          const bool geomOpaque = (geo.flags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0;
          bool effectiveOpaque;
          if (instFlags & VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR)
            effectiveOpaque = true;
          else if (instFlags & VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR)
            effectiveOpaque = false;
          else
            effectiveOpaque = geomOpaque;

          if (geomOpaque && !effectiveOpaque)
            ++s_census.forcedNoOpaqueGeoms;

          ++s_census.geoms;
          s_census.prims += prims;

          if (effectiveOpaque) {
            ++s_census.opaqueGeoms;
            s_census.opaquePrims += prims;
          } else {
            ++s_census.anyHitGeoms;
            s_census.anyHitPrims += prims;

            // bindOpacityMicromap attaches the micromap by chaining a
            // VkAccelerationStructureTrianglesOpacityMicromapEXT onto the
            // triangles struct, so a non-null pNext IS the bound state. Reading
            // the enable option instead would report intent, not result.
            if (geo.geometry.triangles.pNext != nullptr) {
              ++s_census.ommGeoms;
              s_census.ommPrims += prims;
            }
          }
        }
      }

      const auto now = std::chrono::steady_clock::now();
      if (s_census.lastLog.time_since_epoch().count() == 0) {
        s_census.lastLog = now;
      } else if (now - s_census.lastLog >= std::chrono::seconds(5) && s_census.frames > 0) {
        s_census.lastLog = now;

        const double f = double(s_census.frames);
        const double anyHitPct = s_census.prims > 0
          ? 100.0 * double(s_census.anyHitPrims) / double(s_census.prims) : 0.0;
        const double ommCovPct = s_census.anyHitPrims > 0
          ? 100.0 * double(s_census.ommPrims) / double(s_census.anyHitPrims) : 0.0;

        Logger::warn(str::format(
          "[Perf.Tlas] perFrame buckets=", double(s_census.buckets) / f,
          " geoms=", double(s_census.geoms) / f,
          " prims=", double(s_census.prims) / f,
          " | opaque geoms=", double(s_census.opaqueGeoms) / f,
          " prims=", double(s_census.opaquePrims) / f,
          " | anyHit geoms=", double(s_census.anyHitGeoms) / f,
          " prims=", double(s_census.anyHitPrims) / f,
          " (", anyHitPct, "% of prims)",
          " | ommBound geoms=", double(s_census.ommGeoms) / f,
          " prims=", double(s_census.ommPrims) / f,
          " (", ommCovPct, "% of anyHit prims)",
          " | forcedNoOpaqueGeoms=", double(s_census.forcedNoOpaqueGeoms) / f,
          " ommOption=", RtxOptions::getEnableOpacityMicromap() ? 1 : 0,
          " ommSupported=", RtxOptions::getIsOpacityMicromapSupported() ? 1 : 0,
          " ommMgr=", (opacityMicromapManager == nullptr) ? "null"
                     : (opacityMicromapManager->isActive() ? "active" : "inactive"),
          " frames=", s_census.frames));

        s_census = TlasCensus { };
        s_census.lastLog = now;
      }
    }

    // NV-DXVK [perf]: [Perf.TlasOverlap] — see TlasOverlapCensus.
    //
    // Counts, for points along the camera's view ray, how many instance world
    // AABBs contain that point. A ray passing through a point must descend into
    // every instance whose box contains it, so this number is literally the
    // per-ray BLAS fan-out. If it comes back in the tens, primary-ray cost is
    // traversal fan-out and no shader change will touch it; if it comes back at
    // one or two, the TLAS is fine and the cost is inside the shader.
    //
    // Sampled along the view ray rather than at a single point because a ray
    // accumulates fan-out over its whole length, and the camera may sit outside
    // the big boxes while everything it looks at sits inside them.
    //
    // NV-DXVK [perf]: gated on rtx.logGeomDiag, together with its per-instance
    // producer in the merge loop. Ungated this ran 11 sample points x N instance
    // AABBs (~5,000 box tests) under a mutex, every frame.
    if (geomDiagOn) {
      std::lock_guard<std::mutex> lk(g_tlasOverlap.mu);
      const size_t n = g_tlasOverlap.mins.size();

      if (n > 0) {
        const RtCamera& cam = cameraManager.getMainCamera();
        const Vector3 origin = cam.getPosition();
        const Vector3 dir    = cam.getDirection();

        // Spread over the scene scale (widest instance is ~43k units), weighted
        // toward the near field where most visible geometry sits.
        static constexpr float kDistances[] = {
          0.0f, 50.0f, 100.0f, 250.0f, 500.0f, 1000.0f,
          2000.0f, 4000.0f, 8000.0f, 16000.0f, 32000.0f,
        };
        constexpr size_t kNumDistances = sizeof(kDistances) / sizeof(kDistances[0]);

        uint64_t atCamera = 0;
        uint64_t alongRay = 0;
        uint64_t maxHere  = 0;

        for (size_t d = 0; d < kNumDistances; ++d) {
          const Vector3 p {
            origin.x + dir.x * kDistances[d],
            origin.y + dir.y * kDistances[d],
            origin.z + dir.z * kDistances[d],
          };

          uint64_t contains = 0;
          for (size_t i = 0; i < n; ++i) {
            const Vector3& lo = g_tlasOverlap.mins[i];
            const Vector3& hi = g_tlasOverlap.maxs[i];
            if (p.x >= lo.x && p.x <= hi.x &&
                p.y >= lo.y && p.y <= hi.y &&
                p.z >= lo.z && p.z <= hi.z) {
              ++contains;
            }
          }

          if (d == 0)
            atCamera = contains;
          alongRay += contains;
          maxHere = std::max(maxHere, contains);
        }

        ++g_tlasOverlap.frames;
        g_tlasOverlap.sumAtCamera  += atCamera;
        g_tlasOverlap.sumAlongRay  += alongRay;
        g_tlasOverlap.raySamples   += kNumDistances;
        g_tlasOverlap.maxAnyPoint   = std::max(g_tlasOverlap.maxAnyPoint, maxHere);
        g_tlasOverlap.sumInstances += n;

        const auto now = std::chrono::steady_clock::now();
        if (g_tlasOverlap.lastLog.time_since_epoch().count() == 0) {
          g_tlasOverlap.lastLog = now;
        } else if (now - g_tlasOverlap.lastLog >= std::chrono::seconds(5)) {
          g_tlasOverlap.lastLog = now;
          const double ff = double(g_tlasOverlap.frames);

          // Name the offenders. Every box containing the camera is a BLAS every
          // primary ray must enter, so the total primitive count across that set
          // bounds how much geometry is reachable from the ray origin — and the
          // largest few say what KIND of geometry it is, which decides whether
          // the fix is spatial splitting, skybox handling, or the merge
          // heuristic. Runs once per 5 s, so the sort is free.
          struct Hit { uint32_t prims; float diag; uint64_t vs; uint64_t mat; };
          std::vector<Hit> hits;
          uint64_t hitPrims = 0;
          uint64_t totalPrims = 0;
          for (size_t i = 0; i < n; ++i) {
            totalPrims += g_tlasOverlap.prims[i];
            const Vector3& lo = g_tlasOverlap.mins[i];
            const Vector3& hi = g_tlasOverlap.maxs[i];
            if (origin.x >= lo.x && origin.x <= hi.x &&
                origin.y >= lo.y && origin.y <= hi.y &&
                origin.z >= lo.z && origin.z <= hi.z) {
              hits.push_back({ g_tlasOverlap.prims[i], g_tlasOverlap.diags[i],
                               g_tlasOverlap.vsHashes[i], g_tlasOverlap.matHashes[i] });
              hitPrims += g_tlasOverlap.prims[i];
            }
          }
          std::sort(hits.begin(), hits.end(),
                    [](const Hit& a, const Hit& b) { return a.prims > b.prims; });

          std::string top;
          for (size_t i = 0; i < hits.size() && i < 10; ++i)
            top += str::format(" (prims=", hits[i].prims, " diag=", hits[i].diag,
                               " vs=0x", std::hex, hits[i].vs,
                               " mat=0x", hits[i].mat, std::dec, ")");

          Logger::warn(str::format(
            "[Perf.TlasOverlap] perFrame instances=", double(g_tlasOverlap.sumInstances) / ff,
            " containAtCamera=", double(g_tlasOverlap.sumAtCamera) / ff,
            " meanAlongRay=", double(g_tlasOverlap.sumAlongRay) / double(g_tlasOverlap.raySamples),
            " maxAtAnyPoint=", g_tlasOverlap.maxAnyPoint,
            " | ALL-INSTANCE opacity: geoms=", double(g_tlasOverlap.allGeoms) / ff,
            " prims=", double(g_tlasOverlap.allPrims) / ff,
            " opaquePrims=", double(g_tlasOverlap.allOpaquePrims) / ff,
            " anyHitGeoms=", double(g_tlasOverlap.allAnyHitGeoms) / ff,
            " anyHitPrims=", double(g_tlasOverlap.allAnyHitPrims) / ff,
            " (", (g_tlasOverlap.allPrims > 0
                   ? 100.0 * double(g_tlasOverlap.allAnyHitPrims) / double(g_tlasOverlap.allPrims)
                   : 0.0), "% anyHit)",
            " forceNoOpaqueGeoms=", double(g_tlasOverlap.allForceNoOpaque) / ff,
            " | culledPerFrame=", double(g_tlasOverlap.culled) / ff,
            " cullAbove=", RtxOptions::perfCullInstancesLargerThan(),
            " | camReachablePrims=", hitPrims, "/", totalPrims,
            " (", (totalPrims > 0 ? 100.0 * double(hitPrims) / double(totalPrims) : 0.0), "%)",
            " topByPrims:", top,
            " | camPos=(", origin.x, ",", origin.y, ",", origin.z, ")",
            " frames=", g_tlasOverlap.frames));

          g_tlasOverlap.frames = 0;
          g_tlasOverlap.sumAtCamera = 0;
          g_tlasOverlap.sumAlongRay = 0;
          g_tlasOverlap.raySamples = 0;
          g_tlasOverlap.maxAnyPoint = 0;
          g_tlasOverlap.sumInstances = 0;
          g_tlasOverlap.culled = 0;
          g_tlasOverlap.allGeoms = g_tlasOverlap.allPrims = 0;
          g_tlasOverlap.allOpaqueGeoms = g_tlasOverlap.allOpaquePrims = 0;
          g_tlasOverlap.allAnyHitGeoms = g_tlasOverlap.allAnyHitPrims = 0;
          g_tlasOverlap.allForceNoOpaque = 0;
        }
      }
    }

    markBb(bb_census);

    // Blas buffers must be created after opacity micromaps were generated to calculate correct acceleration structure sizes
    createBlasBuffersAndInstances(ctx, blasBuckets, blasToBuild, blasRangesToBuild, totalScratchMemory);
    markBb(bb_createBufs);

    // Make sure we have enough scratch memory for this build job
    if (totalScratchMemory > 0) {
      m_scratchBuffer = getScratchMemory(align(totalScratchMemory, m_scratchAlignment));

      execBarriers.accessBuffer(
       m_scratchBuffer->getSliceHandle(),
       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
       VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_NV,
       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_NV);

      ctx->getCommandList()->trackResource<DxvkAccess::Write>(m_scratchBuffer);
    }

    // Execute all barriers generated to this point as part of:
    //  o mergeInstancesIntoBlas()
    //  o Opacity micromap generation above
    execBarriers.recordCommands(ctx->getCommandList());
    markBb(bb_scratch);

    // Build the BLASes
    if (!blasToBuild.empty()) {
      // Now apply the buffer offset to the scratch address we calculated earlier
      for (auto& desc : blasToBuild) {
        desc.scratchData.deviceAddress += m_scratchBuffer->getDeviceAddress();
      }
      assert(blasToBuild.size() == blasRangesToBuild.size());

      // NV-DXVK BLAS-BUILD-INPUT probe: comprehensive per-BLAS dump RIGHT before
      // vkCmdBuildAccelerationStructuresKHR — logs build inputs + schedules async
      // readback of first 64 vertex bytes + 24 index bytes so we can verify the
      // GPU actually sees real geometry at the device addresses being built.
      static uint32_t s_bbiFrame = 0;
      const uint32_t bbiFireIdx = s_bbiFrame++;
      const bool bbiFire = kEnableRtxDebugProbes && ((bbiFireIdx % 10u) == 0);
      // Hoisted so the post-build serialize-size probe block can reuse it.
      std::set<uint64_t> piRefs;
      if (bbiFire) {
        for (const auto& b : m_pointInstancerBatches) {
          piRefs.insert(b.blasReference);
        }
      }
      if (bbiFire) {

        // Static ring of staging buffers for async readback.
        constexpr uint32_t kMaxReadbacks = 16;        // log first 16 BLAS builds per fire
        constexpr uint32_t kVtxBytes = 96;            // 4 full vertices worth (24-byte stride typical)
        constexpr uint32_t kIdxBytes = 48;            // 16 indices worth (16-bit) or 12 (32-bit)
        constexpr uint32_t kReadbackSlotBytes = kVtxBytes + kIdxBytes;
        constexpr uint32_t kRingSize = 3;
        static Rc<DxvkBuffer> sBbiStaging[kRingSize];
        static bool           sBbiValid[kRingSize]    = {};
        static uint32_t       sBbiCount[kRingSize]    = {};
        // Per-BLAS meta captured at write-time, consumed at read-time.
        struct BbiMeta {
          uint64_t dstAsAddr;
          uint64_t vtxAddr;
          uint64_t idxAddr;
          uint32_t vtxStride;
          uint32_t vtxFormat;
          uint32_t iType;
          uint32_t maxVtx;
          uint32_t primCnt;
          uint32_t primOff;
          uint32_t geoFlags;
          uint64_t vtxBufDevAddr;
          uint64_t vtxBufSize;
          uint32_t vtxBufUsage;
          uint32_t vtxBufMemFlags;
          uint32_t vtxOffsetFromSlice;
          bool     isPi;
          bool     hasEntry;
          bool     addrWithinVtxBuf;
          // 0=ok, 1=noEntry, 2=noPosBuf, 3=addrOutsideBuf,
          // 4=noTransferSrc, 5=stagingOverflow.
          // Distinguishes the v0=(0,0,0) cases observed in the log
          // (frames 21:12:50, 21:12:53) so future runs say WHY readback
          // was skipped instead of silently emitting zeros.
          uint8_t  skipReason;
        };
        static BbiMeta sBbiMetas[kRingSize][kMaxReadbacks];

        const uint32_t writeSlot = s_bbiFrame % kRingSize;
        const uint32_t readSlot  = (s_bbiFrame + 1) % kRingSize;

        // Lazily create staging buffers.
        for (uint32_t i = 0; i < kRingSize; ++i) {
          if (sBbiStaging[i].ptr() == nullptr) {
            DxvkBufferCreateInfo info;
            info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
            info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
            info.size   = kReadbackSlotBytes * kMaxReadbacks;
            sBbiStaging[i] = m_device->createBuffer(info,
              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
              DxvkMemoryStats::Category::RTXBuffer,
              "BLAS-BUILD-INPUT Staging");
          }
        }

        // Barrier: any prior writer (interleaver compute, CPU transfer) of the source
        // vertex/index buffers → our transfer read.
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);

        // Log + schedule readback for each BLAS we're about to build.
        const size_t nBlas = std::min<size_t>(blasToBuild.size(), size_t(kMaxReadbacks));
        for (size_t bi = 0; bi < blasToBuild.size(); ++bi) {
          const auto& g = blasToBuild[bi];
          const auto* ranges = blasRangesToBuild[bi];
          BlasEntry*  entry = (bi < m_debugBlasBuildEntries.size()) ? m_debugBlasBuildEntries[bi] : nullptr;
          PooledBlas* dstBl = (bi < m_debugBlasBuildDstBlas.size()) ? m_debugBlasBuildDstBlas[bi] : nullptr;
          const uint64_t dstAsAddr = (dstBl != nullptr) ? dstBl->accelerationStructureReference : 0;
          const bool isPi = piRefs.count(dstAsAddr) > 0;

          for (uint32_t gi = 0; gi < g.geometryCount; ++gi) {
            const auto& tri = g.pGeometries[gi].geometry.triangles;
            const auto& r   = ranges[gi];
            const uint32_t iTypeBytes = (tri.indexType == VK_INDEX_TYPE_UINT32) ? 4u
                                       : (tri.indexType == VK_INDEX_TYPE_UINT16) ? 2u : 0u;
            const VkDeviceSize vtxEnd = tri.vertexData.deviceAddress
              + VkDeviceSize(tri.maxVertex + 1) * tri.vertexStride;
            const VkDeviceSize idxEnd = tri.indexData.deviceAddress
              + VkDeviceSize(r.primitiveCount) * 3u * iTypeBytes
              + VkDeviceSize(r.primitiveOffset);

            // Buffer-level state (only available for dynamic BLAS path via entry).
            uint64_t vtxBufAddr = 0, vtxBufSize = 0; uint32_t vtxBufUsage = 0, vtxBufMemFlags = 0, vtxOffsetFromSlice = 0;
            uint64_t idxBufAddr = 0, idxBufSize = 0; uint32_t idxBufUsage = 0, idxBufMemFlags = 0, idxOffsetFromSlice = 0;
            bool addrWithinVtxBuf = false, addrWithinIdxBuf = false;
            if (entry != nullptr) {
              const auto& pb = entry->modifiedGeometryData.positionBuffer;
              const auto& ib = entry->modifiedGeometryData.indexBuffer;
              if (pb.buffer() != nullptr) {
                vtxBufAddr         = pb.buffer()->getDeviceAddress();
                vtxBufSize         = pb.buffer()->info().size;
                vtxBufUsage        = pb.buffer()->info().usage;
                vtxBufMemFlags     = pb.buffer()->memFlags();
                vtxOffsetFromSlice = pb.offsetFromSlice();
                addrWithinVtxBuf   = (tri.vertexData.deviceAddress >= vtxBufAddr)
                                    && (tri.vertexData.deviceAddress + (tri.maxVertex + 1u) * tri.vertexStride <= vtxBufAddr + vtxBufSize);
              }
              if (ib.buffer() != nullptr) {
                idxBufAddr         = ib.buffer()->getDeviceAddress();
                idxBufSize         = ib.buffer()->info().size;
                idxBufUsage        = ib.buffer()->info().usage;
                idxBufMemFlags     = ib.buffer()->memFlags();
                idxOffsetFromSlice = ib.offsetFromSlice();
                addrWithinIdxBuf   = (tri.indexData.deviceAddress >= idxBufAddr)
                                    && (idxEnd <= idxBufAddr + idxBufSize);
              }
            }

            Logger::info(str::format(
              // [SpawnGeomDiag] renamed from [BBI] to bypass log.cpp's
              // "[BBI" filter. BLAS-build-input audit: each entry shows
              // the geometry's vertex/index device addresses, max vertex,
              // primitive count, vertex stride, etc — what the BLAS
              // builder actually receives.
              "[SpawnGeomDiag.BBI] bi=", bi, " gi=", gi, "/", g.geometryCount,
              " isPI=", (isPi ? 1 : 0), " hasEntry=", (entry != nullptr ? 1 : 0),
              " dstAsAddr=0x", std::hex, dstAsAddr, std::dec,
              " vtxAddr=0x", std::hex, tri.vertexData.deviceAddress,
              " vtxEnd=0x", vtxEnd,
              " idxAddr=0x", tri.indexData.deviceAddress,
              " idxEnd=0x", idxEnd, std::dec,
              " maxVtx=", tri.maxVertex, " primCnt=", r.primitiveCount, " primOff=", r.primitiveOffset,
              " vStride=", tri.vertexStride,
              " vFmt=", uint32_t(tri.vertexFormat),
              " iType=", uint32_t(tri.indexType),
              " geoFlags=0x", std::hex, uint32_t(g.pGeometries[gi].flags), std::dec,
              " | vtxBuf addr=0x", std::hex, vtxBufAddr,
              " size=", std::dec, vtxBufSize,
              " usage=0x", std::hex, vtxBufUsage,
              " memF=0x", vtxBufMemFlags, std::dec,
              " offFromSlice=", vtxOffsetFromSlice,
              " addrInBuf=", (addrWithinVtxBuf ? 1 : 0),
              " | idxBuf addr=0x", std::hex, idxBufAddr,
              " size=", std::dec, idxBufSize,
              " usage=0x", std::hex, idxBufUsage,
              " memF=0x", idxBufMemFlags, std::dec,
              " offFromSlice=", idxOffsetFromSlice,
              " addrInBuf=", (addrWithinIdxBuf ? 1 : 0)));

            // Schedule readback only on geo 0, and only if we have the owning buffers,
            // and only for first kMaxReadbacks BLASes. Track WHY a readback gets
            // skipped (see BbiMeta::skipReason) so the log distinguishes the
            // "merged-bucket no entry" case from "buffer disappeared" / "addr
            // outside buffer" — observed v0=(0,0,0) frames in remix-dxvk.log
            // were silently failing without indicating which gate fell.
            uint8_t skipReason = 0;
            if (gi == 0 && bi < nBlas) {
              if (entry == nullptr) {
                skipReason = 1; // noEntry
              } else {
                const auto& pb = entry->modifiedGeometryData.positionBuffer;
                const auto& ib = entry->modifiedGeometryData.indexBuffer;
                if (pb.buffer() == nullptr) {
                  skipReason = 2; // noPosBuf
                } else if (!addrWithinVtxBuf) {
                  skipReason = 3; // addrOutsideBuf
                } else if ((pb.buffer()->info().usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) == 0) {
                  skipReason = 4; // noTransferSrc
                } else {
                  const VkDeviceSize pbBaseOff = tri.vertexData.deviceAddress - vtxBufAddr;
                  const VkDeviceSize dstOff = bi * kReadbackSlotBytes;
                  if (pbBaseOff + kVtxBytes <= vtxBufSize && dstOff + kVtxBytes <= sBbiStaging[writeSlot]->info().size) {
                    ctx->copyBuffer(sBbiStaging[writeSlot], dstOff, pb.buffer(), pbBaseOff, kVtxBytes);
                  } else {
                    skipReason = 5; // stagingOverflow
                  }
                }
                if (ib.buffer() != nullptr && addrWithinIdxBuf
                    && (ib.buffer()->info().usage & VK_BUFFER_USAGE_TRANSFER_SRC_BIT) != 0) {
                  const VkDeviceSize ibBaseOff = tri.indexData.deviceAddress - idxBufAddr;
                  const VkDeviceSize dstOff = bi * kReadbackSlotBytes + kVtxBytes;
                  if (ibBaseOff + kIdxBytes <= idxBufSize && dstOff + kIdxBytes <= sBbiStaging[writeSlot]->info().size) {
                    ctx->copyBuffer(sBbiStaging[writeSlot], dstOff, ib.buffer(), ibBaseOff, kIdxBytes);
                  }
                }
              }
            }
            if (bi < kMaxReadbacks && gi == 0) {
              sBbiMetas[writeSlot][bi] = BbiMeta {
                dstAsAddr, tri.vertexData.deviceAddress, tri.indexData.deviceAddress,
                uint32_t(tri.vertexStride), uint32_t(tri.vertexFormat), uint32_t(tri.indexType),
                tri.maxVertex, r.primitiveCount, r.primitiveOffset,
                uint32_t(g.pGeometries[gi].flags),
                vtxBufAddr, vtxBufSize, vtxBufUsage, vtxBufMemFlags, vtxOffsetFromSlice,
                isPi, (entry != nullptr), addrWithinVtxBuf,
                skipReason
              };
            }
          }
        }
        sBbiValid[writeSlot] = true;
        sBbiCount[writeSlot] = uint32_t(nBlas);

        // Read back the OLDEST slot (written kRingSize-1 fires ago). Barrier the transfer first.
        if (sBbiValid[readSlot]) {
          // Need a transfer barrier so previous-fire's copies are visible to HOST.
          // The ring lag already covers in-flight GPU work, but emit for safety.
          const uint8_t* data = reinterpret_cast<const uint8_t*>(sBbiStaging[readSlot]->mapPtr(0));
          if (data != nullptr) {
            for (uint32_t i = 0; i < sBbiCount[readSlot]; ++i) {
              const auto& m = sBbiMetas[readSlot][i];
              const uint8_t* vp = data + i * kReadbackSlotBytes;
              const uint8_t* ip = vp + kVtxBytes;
              float vx0, vy0, vz0, vx1, vy1, vz1;
              memcpy(&vx0, vp + 0,  4); memcpy(&vy0, vp + 4,  4); memcpy(&vz0, vp + 8,  4);
              // Second vertex starts at stride bytes in (but we only captured kVtxBytes total; stride may skip UV/color).
              const uint32_t s = std::min<uint32_t>(m.vtxStride, kVtxBytes - 12);
              memcpy(&vx1, vp + s + 0, 4); memcpy(&vy1, vp + s + 4, 4); memcpy(&vz1, vp + s + 8, 4);
              uint32_t i0 = 0, i1 = 0, i2 = 0;
              if (m.iType == VK_INDEX_TYPE_UINT16) {
                uint16_t tmp[3] = {};
                memcpy(tmp, ip, 6);
                i0 = tmp[0]; i1 = tmp[1]; i2 = tmp[2];
              } else if (m.iType == VK_INDEX_TYPE_UINT32) {
                memcpy(&i0, ip + 0, 4); memcpy(&i1, ip + 4, 4); memcpy(&i2, ip + 8, 4);
              }
              // Map skipReason to a short string for the log.
              // 0=ok, 1=noEntry, 2=noPosBuf, 3=addrOutBuf, 4=noXferSrc, 5=stagingOvf
              const char* skipStr = "ok";
              switch (m.skipReason) {
                case 1: skipStr = "noEntry";    break;
                case 2: skipStr = "noPosBuf";   break;
                case 3: skipStr = "addrOutBuf"; break;
                case 4: skipStr = "noXferSrc";  break;
                case 5: skipStr = "stagingOvf"; break;
                default: break;
              }
              Logger::info(str::format(
                // [SpawnGeomDiag] renamed from [BBI-readback]. Reads the
                // first 12 bytes of the BLAS-input vertex buffer + first
                // index triple, post-build. If decoded vertices look
                // wrong (NaN, zero, or far from the matrix's world
                // anchor), the GPU interleaver wrote bad data.
                // skip=<reason> tells you WHY a v0=(0,0,0) entry shows
                // up (vs. the readback actually returning zeros).
                "[SpawnGeomDiag.BBI-readback] bi=", i,
                " isPI=", (m.isPi ? 1 : 0),
                " hasEntry=", (m.hasEntry ? 1 : 0),
                " skip=", skipStr,
                " dstAs=0x", std::hex, m.dstAsAddr, std::dec,
                " vtxAddr=0x", std::hex, m.vtxAddr, std::dec,
                " v0=(", vx0, ",", vy0, ",", vz0, ")",
                " v1=(", vx1, ",", vy1, ",", vz1, ")",
                " tri0=[", i0, ",", i1, ",", i2, "]",
                " maxVtx=", m.maxVtx, " primCnt=", m.primCnt,
                " vtxBufUsage=0x", std::hex, m.vtxBufUsage, std::dec,
                " addrInVtxBuf=", (m.addrWithinVtxBuf ? 1 : 0)));
            }
          }
          sBbiValid[readSlot] = false;
          sBbiCount[readSlot] = 0;
        }
      }

      // NV-DXVK [perf]: how much AS-build work actually goes to the GPU each
      // frame. [Perf.Gpu] shows fenceWaitMs ~340 of a ~350 ms frame, so the GPU
      // is the whole frame; the barrier count above hinted that far more BLAS
      // are being touched per frame (~351) than the scene contains (~165), and
      // rebuilding rather than reusing them would be a far bigger GPU cost than
      // the barriers themselves. Primitive totals separate "many tiny builds"
      // (per-build overhead) from "a few huge ones" (genuine geometry cost).
      // One line per 5 s.
      {
        static auto     s_lastBlasLog = dxvk::high_resolution_clock::now();
        static uint64_t s_builds = 0, s_prims = 0, s_frames = 0, s_updates = 0;

        uint64_t framePrims = 0, frameUpdates = 0;
        for (size_t i = 0; i < blasToBuild.size(); ++i) {
          framePrims += blasRangesToBuild[i]->primitiveCount;
          if (blasToBuild[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR)
            ++frameUpdates;
        }

        s_builds  += blasToBuild.size();
        s_prims   += framePrims;
        s_updates += frameUpdates;
        ++s_frames;

        const auto nowB = dxvk::high_resolution_clock::now();
        if (nowB - s_lastBlasLog >= std::chrono::seconds(5)) {
          s_lastBlasLog = nowB;
          const double f = double(s_frames);
          // BLAS extent census — see BlasExtentCensus. Diagonal histogram is in
          // log10 buckets (<10, <100, ... , >=1e7 units) so a pile of
          // world-spanning boxes is obvious at a glance, and the three widest
          // carry their primitive counts so slivers stand out from the
          // legitimately large sky dome.
          std::string    hist;
          const uint64_t censusSeen  = g_blasExtents.seen.exchange(0, std::memory_order_relaxed);
          const uint64_t censusValid = g_blasExtents.valid.exchange(0, std::memory_order_relaxed);
          for (uint32_t b = 0; b < 8; ++b) {
            const uint64_t n = g_blasExtents.hist[b].exchange(0, std::memory_order_relaxed);
            if (n != 0)
              hist += str::format(" 1e", b + 1, "=", double(n) / f);
          }

          std::string widest;
          {
            std::lock_guard<std::mutex> lk(g_blasExtents.topMu);
            for (const auto& t : g_blasExtents.top) {
              if (t.diag > 0.0f)
                widest += str::format(" (diag=", t.diag, " prims=", t.prims, ")");
            }
            for (auto& t : g_blasExtents.top)
              t = {};
          }

          Logger::warn(str::format(
            "[Perf.Blas] perFrame builds=", double(s_builds) / f,
            " updates=", double(s_updates) / f,
            " rebuilds=", double(s_builds - s_updates) / f,
            " prims=", double(s_prims) / f,
            " primsPerBuild=", (s_builds ? double(s_prims) / double(s_builds) : 0.0),
            " scratchMB=", double(m_scratchBuffer != nullptr ? m_scratchBuffer->info().size : 0) / (1024.0 * 1024.0),
            " framesSampled=", s_frames,
            " | blasSeen=", double(censusSeen) / f,
            " bboxValid=", double(censusValid) / f,
            " objDiagHist:", hist,
            " objWidest:", widest));

          // World-space instance extents — the bound the TLAS actually builds
          // from. inflated/nonFinite are the failure signals; the histogram and
          // widest entries name the offenders.
          // NV-DXVK [perf]: emit only when the producer actually collected.
          // The world-extent census in mergeInstancesIntoBlas is gated on
          // rtx.logGeomDiag; with it off wN is 0 and every field below would
          // print 0, which reads as "no instances reached the TLAS" — false and
          // alarming — rather than "not measured". Suppressing the line on an
          // empty census keeps it honest in both modes. See §4d of
          // PERF_INSTRUMENTATION_MAP: an absent line means check the gate.
          const uint64_t wN = g_worldExtents.count.exchange(0, std::memory_order_relaxed);
          if (wN != 0) {
            std::string wHist;
            for (uint32_t b = 0; b < 8; ++b) {
              const uint64_t n = g_worldExtents.hist[b].exchange(0, std::memory_order_relaxed);
              if (n != 0)
                wHist += str::format(" 1e", b + 1, "=", double(n) / f);
            }

            std::string wWidest;
            {
              std::lock_guard<std::mutex> lk(g_worldExtents.topMu);
              for (const auto& t : g_worldExtents.top) {
                if (t.diag > 0.0f)
                  wWidest += str::format(" (world=", t.diag, " obj=", t.objDiag,
                                         " x", (t.objDiag > 1e-6f ? t.diag / t.objDiag : 0.0f),
                                         " prims=", t.prims, ")");
              }
              for (auto& t : g_worldExtents.top)
                t = {};
            }

            Logger::warn(str::format(
              "[Perf.World] perFrame instances=", double(wN) / f,
              " inflated100x=", double(g_worldExtents.inflated.exchange(0, std::memory_order_relaxed)) / f,
              " nonFinite=", double(g_worldExtents.nonFinite.exchange(0, std::memory_order_relaxed)) / f,
              " worldDiagHist:", wHist,
              " widest:", wWidest));
          }
          s_builds = s_prims = s_updates = s_frames = 0;
        }
      }

      m_gpuCrashRecorder.recordBlasBuilds(
        m_device->getCurrentFrameId(),
        blasToBuild,
        blasRangesToBuild,
        m_transformBuffer != nullptr ? m_transformBuffer->getDeviceAddress() : 0,
        instanceTransforms);
      ctx->vkCmdBuildAccelerationStructuresKHR(blasToBuild.size(), blasToBuild.data(), blasRangesToBuild.data());

      execBarriers.accessBuffer(
       m_scratchBuffer->getSliceHandle(),
       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
       VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_NV,
       VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
       VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_NV);

      ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_scratchBuffer);

      // NV-DXVK BBI-SERIALSIZE probe: right after the build, query
      // VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR for each PI BLAS.
      // Tiny size (~48..64 bytes of header-only) indicates the build produced an empty AS
      // despite valid inputs. Large size confirms the AS has real geometry.
      if (bbiFire) {
        constexpr uint32_t kSerMaxQueries = 16;
        constexpr uint32_t kSerRing       = 3;
        static VkQueryPool sSerPool = VK_NULL_HANDLE;
        static bool        sSerValid[kSerRing] = {};
        static uint32_t    sSerCount[kSerRing] = {};
        struct SerMeta {
          uint64_t dstAsAddr;
          uint32_t primCnt;
          uint32_t maxVtx;
          uint32_t vStride;
        };
        static SerMeta     sSerMetas[kSerRing][kSerMaxQueries] = {};

        if (sSerPool == VK_NULL_HANDLE) {
          VkQueryPoolCreateInfo qpCI { VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
          qpCI.queryType  = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR;
          qpCI.queryCount = kSerMaxQueries * kSerRing;
          m_device->vkd()->vkCreateQueryPool(m_device->handle(), &qpCI, nullptr, &sSerPool);
        }

        const uint32_t serWrite = bbiFireIdx % kSerRing;
        const uint32_t serRead  = (bbiFireIdx + 1) % kSerRing;
        const uint32_t queryBase = serWrite * kSerMaxQueries;

        // Read OLDEST slot first (results from kSerRing-1 fires ago — should be ready).
        if (sSerValid[serRead]) {
          const uint32_t readBase = serRead * kSerMaxQueries;
          uint64_t results[kSerMaxQueries] = {};
          const VkResult qres = m_device->vkd()->vkGetQueryPoolResults(
            m_device->handle(), sSerPool, readBase, sSerCount[serRead],
            sizeof(results), results, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
          if (qres == VK_SUCCESS) {
            for (uint32_t i = 0; i < sSerCount[serRead]; ++i) {
              const auto& m = sSerMetas[serRead][i];
              // Header is ~VK_UUID_SIZE*2 + 16 = 48 bytes typically.
              // Empty AS ≈ 56 bytes (header only). Real AS >> header + vertex+tri data.
              Logger::info(str::format(
                // [SpawnGeomDiag] renamed from [BBI-serialsize]. Header
                // is ~48-56 bytes. serBytes near 56 means the AS is
                // empty despite primCount>0 — build silently dropped
                // geometry.
                "[SpawnGeomDiag.BBI-serialsize] i=", i,
                " dstAs=0x", std::hex, m.dstAsAddr, std::dec,
                " serBytes=", results[i],
                " primCnt=", m.primCnt,
                " maxVtx=", m.maxVtx,
                " vStride=", m.vStride,
                " (tiny=empty AS, large=real geom)"));
            }
          } else {
            Logger::warn(str::format("[SpawnGeomDiag.BBI-serialsize] vkGetQueryPoolResults failed: ", int(qres)));
          }
          sSerValid[serRead] = false;
          sSerCount[serRead] = 0;
        }

        // Reset the WRITE slot's queries (must happen before issuing new queries).
        ctx->getCommandList()->cmdResetQueryPool(sSerPool, queryBase, kSerMaxQueries);

        // Gather AS handles for PI BLASes (limit to kSerMaxQueries).
        std::vector<VkAccelerationStructureKHR> asHandles;
        asHandles.reserve(kSerMaxQueries);
        for (size_t bi = 0; bi < blasToBuild.size() && asHandles.size() < kSerMaxQueries; ++bi) {
          PooledBlas* dstBl = (bi < m_debugBlasBuildDstBlas.size()) ? m_debugBlasBuildDstBlas[bi] : nullptr;
          if (dstBl == nullptr) continue;
          if (piRefs.count(dstBl->accelerationStructureReference) == 0) continue;
          asHandles.push_back(dstBl->accelStructure->getAccelStructure());
          const uint32_t mi = uint32_t(asHandles.size() - 1);
          const auto& g = blasToBuild[bi];
          const auto* ranges = blasRangesToBuild[bi];
          sSerMetas[serWrite][mi] = SerMeta {
            dstBl->accelerationStructureReference,
            (g.geometryCount > 0 && ranges != nullptr) ? ranges[0].primitiveCount : 0u,
            (g.geometryCount > 0) ? g.pGeometries[0].geometry.triangles.maxVertex : 0u,
            (g.geometryCount > 0) ? uint32_t(g.pGeometries[0].geometry.triangles.vertexStride) : 0u
          };
        }

        if (!asHandles.empty()) {
          // The build's AS_WRITE writes are made visible to AS_READ (the query reads) by the
          // scratch-buffer execBarrier above, but emit an explicit memory barrier to be safe.
          ctx->emitMemoryBarrier(0,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
            VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
            VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
          ctx->vkCmdWriteAccelerationStructuresPropertiesKHR(
            uint32_t(asHandles.size()), asHandles.data(),
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
            sSerPool, queryBase);
          sSerValid[serWrite] = true;
          sSerCount[serWrite] = uint32_t(asHandles.size());
        }
      }
    }
    markBb(bb_build);

    // [Perf.BuildBlas] CPU sub-split (us). Same gate and %10==5 throttle as
    // [Perf.PrepScene] and [Perf.Merge], so all three print on the same frame:
    // upload+omm+census+createBufs+scratch+build must add up to the
    // buildBlases= field on the [Perf.Merge] line for that frame.
    //
    // What each bucket answers:
    //   upload     - uploadSurfaceData, the per-frame surface buffer write
    //   omm        - opacity micromap build + the per-geometry bind loop
    //   census     - the two [Perf.Tlas*] censuses; should read ~0 now they are
    //                behind rtx.logGeomDiag. If it does not, one is still live.
    //   createBufs - createBlasBuffersAndInstances: per-BLAS size queries and
    //                struct fill. With bBuild=0 this is the prime suspect, since
    //                it is the one stage that does per-BLAS work whether or not
    //                anything is actually rebuilt.
    //   scratch    - scratch allocation + execBarriers.recordCommands
    //   build      - the vkCmdBuildAccelerationStructuresKHR block
    if (RtxOptions::logPrepSceneSplit() && (m_device->getCurrentFrameId() % 10u) == 5u) {
      Logger::warn(str::format("[Perf.BuildBlas] frame=", m_device->getCurrentFrameId(),
        " upload=", bb_upload,
        "{pack=", s_uploadSurfaceSplitUs[0], " map=", s_uploadSurfaceSplitUs[1],
        " send=", s_uploadSurfaceSplitUs[2], " live=", s_uploadSurfaceSplitUs[3], "}",
        " omm=", bb_omm, " census=", bb_census,
        " createBufs=", bb_createBufs, " scratch=", bb_scratch, " build=", bb_build,
        " buckets=", blasBuckets.size(), " toBuild=", blasToBuild.size(),
        " geomDiag=", (geomDiagOn ? 1 : 0)));
    }
  }

  void AccelManager::releaseScratchMemory(Rc<DxvkContext> ctx) {
    m_scratchBuffer = nullptr;

    OpacityMicromapManager* opacityMicromapManager = ctx->getCommonObjects()->getSceneManager().getOpacityMicromapManager();
    if (opacityMicromapManager) {
      opacityMicromapManager->onFinishedBuilding();
    }
  }

  void AccelManager::retireBlas(const Rc<DxvkContext>& ctx, Rc<PooledBlas>&& blas) {
    // The pool's garbage collection can drop it in the same frame, so tracking keeps it alive for the frames in flight.
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blas->accelStructure);
    trackBoundOmms(ctx, *blas);
    m_blasPool.push_back(std::move(blas));
  }

  void AccelManager::retireDynamicBlas(const Rc<DxvkContext>& ctx, BlasEntry& blasEntry) {
    for (BlasEntry::DynamicBlas& dynamicBlas : blasEntry.dynamicBlases) {
      if (dynamicBlas.blas != nullptr) {
        retireBlas(ctx, std::move(dynamicBlas.blas));
      }
    }
    blasEntry.dynamicBlases.clear();
  }

  void AccelManager::retireUnusedDynamicBlases(const Rc<DxvkContext>& ctx, BlasEntry& blasEntry, uint32_t currentFrame) {
    // The dynamic BLAS loop touches the BLAS of every set of geometry flags that an instance uses.
    size_t keptCount = 0;
    for (size_t i = 0; i < blasEntry.dynamicBlases.size(); ++i) {
      BlasEntry::DynamicBlas& dynamicBlas = blasEntry.dynamicBlases[i];
      if (dynamicBlas.blas != nullptr && dynamicBlas.blas->frameLastTouched == currentFrame) {
        if (keptCount != i) {
          blasEntry.dynamicBlases[keptCount] = std::move(dynamicBlas);
        }
        ++keptCount;
      } else if (dynamicBlas.blas != nullptr) {
        retireBlas(ctx, std::move(dynamicBlas.blas));
      }
    }
    blasEntry.dynamicBlases.resize(keptCount);
  }

  void AccelManager::trackBlases(const Rc<DxvkContext>& ctx) {
    for (auto&& blas : m_blasPool) {
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(blas->accelStructure);
      trackBoundOmms(ctx, *blas);
    }

    // Keeps the BLASes that compaction replaced alive for two frames, since earlier TLASes still reference them.
    const uint32_t currentFrame = m_device->getCurrentFrameId();
    m_retiredBlas.erase(std::remove_if(m_retiredBlas.begin(), m_retiredBlas.end(), [&](const auto& retired) { return currentFrame > retired.second + 2; }),
                        m_retiredBlas.end());
    for (const auto& retired : m_retiredBlas) {
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(retired.first);
    }
  }

  void AccelManager::buildTlas(Rc<DxvkContext> ctx) {
    // BLAS and opacity micromap builds can run on frames without TLAS instances.
    if (m_vkInstanceBuffer == nullptr) {
      releaseScratchMemory(ctx);
      // The size query below does not run, so this frame's builds are not queried and stay uncompacted.
      for (const Rc<PooledBlas>& blas : m_compactionWrites) {
        blas->awaitingCompaction = false;
      }
      m_compactionWrites.clear();
      return;
    }

    m_gpuCrashRecorder.recordScene(
      m_device->getCurrentFrameId(),
      m_scenePass,
      m_reorderedSurfaces,
      m_blasPool,
      m_activeDynamicBlases);

    ScopedGpuProfileZone(ctx, "buildTLAS");

    // NV-DXVK [SpawnGeomDiag.ReorderedSize]: at buildTlas entry — the
    // m_reorderedSurfaces.size() value here is the AUTHORITATIVE "this
    // build's surface count" since this is right before the TLAS is built
    // and primary-ray surface indices are committed. Compared against the
    // peak post-insert size logged from addPointInstancerBlas, this tells
    // us whether the vector retains its peak (single build per frame, just
    // many small inserts → bug elsewhere) or shrinks back (multi-build per
    // frame → that's the architectural mismatch the orderedSize=129 vs
    // baseSurf=8500 observation points to).
    {
      static uint32_t s_btLogN = 0;
      const uint32_t n = s_btLogN++;
      if (n < 50u || (n % 60u) == 0u) {
        Logger::info(str::format(
          "[SpawnGeomDiag.ReorderedSize] buildTlas#", n,
          " frameId=", m_device->getCurrentFrameId(),
          " atBuildSize=", m_reorderedSurfaces.size(),
          " slotsPerType=[", m_pointInstancerSlotsPerType[0], ",",
                              m_pointInstancerSlotsPerType[1], ",",
                              m_pointInstancerSlotsPerType[2], "]",
          " mergedSizes=[", m_mergedInstances[0].size(), ",",
                              m_mergedInstances[1].size(), ",",
                              m_mergedInstances[2].size(), "]"));
      }
    }

    // NV-DXVK debug: validate that every PI batch's blasReference points to a
    // BLAS that's actually in m_blasPool right now. Stale refs => the BLAS got
    // freed/replaced between addPointInstancerBlas and buildTlas → primary rays
    // dereference dead AS handles → zero hits.
    {
      static uint32_t s_blasValidateFrame = 0;
      if (kEnableRtxDebugProbes && (s_blasValidateFrame++ % 60u) == 0) {
        std::set<uint64_t> poolRefs;
        for (const auto& blas : m_blasPool) {
          if (blas != nullptr && blas->accelerationStructureReference != 0) {
            poolRefs.insert(blas->accelerationStructureReference);
          }
        }
        Logger::info(str::format(
          "[PI-blas-validate] frame=", s_blasValidateFrame,
          " poolSize=", m_blasPool.size(),
          " uniqueRefsInPool=", poolRefs.size(),
          " piBatches=", m_pointInstancerBatches.size(),
          " mergedOpaque=", m_mergedInstances[Tlas::Opaque].size()));

        // PI batches: validate the ref against the strong-ref'd BLAS we captured.
        // - refMatches: captured ref still equals the live BLAS's ref (i.e. AS handle didn't move)
        // - asNonNull: the underlying VkAccelerationStructure is non-null right now
        // - builtAtCapture: was non-null when addPointInstancerBlas captured it
        uint32_t piRefMatches = 0, piRefMismatch = 0, piAsNull = 0, piNotBuiltAtCapture = 0;
        uint32_t logged = 0;
        for (size_t i = 0; i < m_pointInstancerBatches.size(); ++i) {
          const auto& b = m_pointInstancerBatches[i];
          const bool hasRc = b.debugBlasRef != nullptr;
          const uint64_t liveRef = hasRc ? b.debugBlasRef->accelerationStructureReference : 0;
          const bool refMatch = hasRc && liveRef == b.blasReference;
          const bool asLive = hasRc && b.debugBlasRef->accelStructure != nullptr;
          if (refMatch) ++piRefMatches; else ++piRefMismatch;
          if (!asLive) ++piAsNull;
          if (!b.debugAsBuiltAtCapture) ++piNotBuiltAtCapture;
          if (logged < 8) {
            ++logged;
            const uint32_t frameLastTouched = hasRc ? b.debugBlasRef->frameLastTouched : 0xFFFFFFFFu;
            const uint32_t curFrame = m_device->getCurrentFrameId();
            const auto& binfo = b.debugBlasRef->buildInfo;
            uint32_t geoMaxVtx = 0;
            uint32_t geoPrimCnt = 0;
            uint64_t geoVtxAddr = 0;
            uint64_t geoIdxAddr = 0;
            uint32_t geoVtxStride = 0;
            if (hasRc && binfo.geometryCount > 0 && binfo.pGeometries != nullptr) {
              const auto& tri = binfo.pGeometries[0].geometry.triangles;
              geoMaxVtx = tri.maxVertex;
              geoVtxStride = uint32_t(tri.vertexStride);
              geoVtxAddr = tri.vertexData.deviceAddress;
              geoIdxAddr = tri.indexData.deviceAddress;
              if (i < b.debugBlasRef->primitiveCounts.size()) {
                // primitiveCounts is per-geometry; first geo is at [0]
              }
              if (!b.debugBlasRef->primitiveCounts.empty()) {
                geoPrimCnt = b.debugBlasRef->primitiveCounts[0];
              }
            }
            Logger::info(str::format(
              "[PI-blas-validate]  PI batch=", i,
              " surfRange=[", b.baseSurfaceIndex, "..",
              b.baseSurfaceIndex + b.instanceCount - 1, "] count=", b.instanceCount,
              " ref=0x", std::hex, b.blasReference, std::dec,
              " refMatch=", (refMatch ? 1 : 0),
              " frameLastTouched=", frameLastTouched, "/", curFrame,
              " maxVtx=", geoMaxVtx,
              " primCnt=", geoPrimCnt,
              " vStride=", geoVtxStride,
              " vtxAddr=0x", std::hex, geoVtxAddr,
              " idxAddr=0x", geoIdxAddr, std::dec));
          }
        }
        // addBlas / merged Opaque sanity: check first 6 entries
        uint32_t mergedStale = 0, mergedValid = 0;
        const size_t mergedShow = std::min<size_t>(m_mergedInstances[Tlas::Opaque].size(), 6);
        for (size_t i = 0; i < m_mergedInstances[Tlas::Opaque].size(); ++i) {
          const uint64_t ref = m_mergedInstances[Tlas::Opaque][i].accelerationStructureReference;
          const bool inPool = poolRefs.count(ref) > 0;
          if (inPool) ++mergedValid; else ++mergedStale;
          if (i < mergedShow) {
            Logger::info(str::format(
              "[PI-blas-validate]  Merged[Opaque][", i, "]",
              " blasRef=0x", std::hex, ref, std::dec,
              " inPool=", (inPool ? "YES" : "NO"),
              " surfIdx=", (m_mergedInstances[Tlas::Opaque][i].instanceCustomIndex & CUSTOM_INDEX_SURFACE_MASK),
              " mask=0x", std::hex, uint32_t(m_mergedInstances[Tlas::Opaque][i].mask), std::dec));

            // NV-DXVK: dump WHICH RtInstance/BlasEntry owns this merged bucket.
            // The bucket's first surface index is the start offset into m_reorderedSurfaces.
            // Use that to pull the source RtInstance*, then its BlasEntry info.
            const uint32_t bucketStartSurf = m_mergedInstances[Tlas::Opaque][i].instanceCustomIndex & CUSTOM_INDEX_SURFACE_MASK;
            if (bucketStartSurf < m_reorderedSurfaces.size()) {
              RtInstance* srcInst = m_reorderedSurfaces[bucketStartSurf];
              BlasEntry* srcBlas = (srcInst != nullptr) ? srcInst->getBlas() : nullptr;
              const uint32_t srcVtxCount = (srcBlas != nullptr) ? srcBlas->modifiedGeometryData.vertexCount : 0;
              const uint32_t srcPrimCount = (srcBlas != nullptr) ? srcBlas->modifiedGeometryData.calculatePrimitiveCount() : 0;
              // Dump the source VS hash from the BlasEntry's input hashes.
              // input.getHash(HashComponents::VertexShader) would be ideal; fall back to
              // the full geometry hash if that accessor isn't available.
              uint64_t vsHash = 0;
              uint64_t geomHash = 0;
              if (srcBlas != nullptr) {
                geomHash = srcBlas->input.getHash(RtxOptions::geometryAssetHashRule());
                vsHash = srcBlas->input.getTransformData().vertexShaderHash;
              }
              // Dump the raw instance transform for big (BSP-scale) merged buckets so
              // we can see whether upstream already added camOrigin or not.
              if (srcBlas != nullptr && srcVtxCount > 10000) {
                const auto& t = m_mergedInstances[Tlas::Opaque][i].transform;
                Logger::info(str::format(
                  "[MergedBspXform] Merged[", i, "] vtx=", srcVtxCount,
                  " VS=0x", std::hex, vsHash, std::dec,
                  " r0=(", t.matrix[0][0], ",", t.matrix[0][1], ",", t.matrix[0][2], ") T0=", t.matrix[0][3],
                  " r1=(", t.matrix[1][0], ",", t.matrix[1][1], ",", t.matrix[1][2], ") T1=", t.matrix[1][3],
                  " r2=(", t.matrix[2][0], ",", t.matrix[2][1], ",", t.matrix[2][2], ") T2=", t.matrix[2][3]));
                // Also dump the source's surface.objectToWorld — what came from d3d11_rtx.cpp.
                const Matrix4& o2w = srcInst->surface.objectToWorld;
                Logger::info(str::format(
                  "[MergedBspXform] Merged[", i, "] surface.o2w",
                  " col0=(", o2w.data[0].x, ",", o2w.data[0].y, ",", o2w.data[0].z, ")",
                  " col1=(", o2w.data[1].x, ",", o2w.data[1].y, ",", o2w.data[1].z, ")",
                  " col2=(", o2w.data[2].x, ",", o2w.data[2].y, ",", o2w.data[2].z, ")",
                  " col3=(", o2w.data[3].x, ",", o2w.data[3].y, ",", o2w.data[3].z, ")"));
              }
              Logger::info(str::format(
                "[PI-blas-validate]  Merged[Opaque][", i, "] ownerInst=0x",
                std::hex, reinterpret_cast<uintptr_t>(srcInst),
                " blasEntry=0x", reinterpret_cast<uintptr_t>(srcBlas), std::dec,
                " vtxCount=", srcVtxCount,
                " primCount=", srcPrimCount,
                " firstSurf=", bucketStartSurf,
                " VS=0x", std::hex, vsHash,
                " geom=0x", geomHash, std::dec));
            }
          }
        }
        Logger::info(str::format(
          "[PI-blas-validate] SUMMARY piRefMatches=", piRefMatches,
          " piRefMismatch=", piRefMismatch,
          " piAsNull=", piAsNull,
          " piNotBuiltAtCapture=", piNotBuiltAtCapture,
          " mergedValid=", mergedValid, " mergedStale=", mergedStale));

        // NV-DXVK: at TLAS build time, recompute what the PI region offset SHOULD
        // be based on current m_mergedInstances size, and compare against what
        // dispatchCulling stored on each batch. If these mismatch the PI bytes
        // landed at the wrong location and TLAS will read merged data instead.
        const size_t kInstSize = sizeof(VkAccelerationStructureInstanceKHR);
        const VkDeviceSize bufSize = (m_vkInstanceBuffer != nullptr) ? m_vkInstanceBuffer->info().size : 0;
        const VkDeviceAddress bufAddr = (m_vkInstanceBuffer != nullptr) ? m_vkInstanceBuffer->getDeviceAddress() : 0;
        Logger::info(str::format(
          "[PI-blas-validate] BUF size=", bufSize,
          " addr=0x", std::hex, bufAddr, std::dec,
          " mergedSize[Opaque]=", m_mergedInstances[Tlas::Opaque].size(),
          " piSlots[Opaque]=", m_pointInstancerSlotsPerType[Tlas::Opaque],
          " mergedSize[Unord]=", m_mergedInstances[Tlas::Unordered].size(),
          " piSlots[Unord]=", m_pointInstancerSlotsPerType[Tlas::Unordered]));

        size_t typeBaseAtBuild[Tlas::Count] = {};
        for (size_t n = 1; n < Tlas::Count; ++n) {
          typeBaseAtBuild[n] = typeBaseAtBuild[n - 1]
            + (m_mergedInstances[n - 1].size() + m_pointInstancerSlotsPerType[n - 1]) * kInstSize;
        }
        uint32_t offsetMismatches = 0;
        for (size_t i = 0; i < std::min<size_t>(m_pointInstancerBatches.size(), 4); ++i) {
          const auto& b = m_pointInstancerBatches[i];
          const uint32_t expectedOff = uint32_t(typeBaseAtBuild[b.tlasType]
            + m_mergedInstances[b.tlasType].size() * kInstSize
            + b.firstIndexInType * kInstSize);
          if (expectedOff != b.instanceBufferByteOffset) ++offsetMismatches;
          Logger::info(str::format(
            "[PI-blas-validate] OFFSET batch=", i,
            " stored=", b.instanceBufferByteOffset,
            " expectedNow=", expectedOff,
            " match=", (expectedOff == b.instanceBufferByteOffset ? "YES" : "NO"),
            " withinBuf=", ((expectedOff + kInstSize) <= bufSize ? "YES" : "NO")));
        }
        Logger::info(str::format("[PI-blas-validate] offsetMismatches=", offsetMismatches));
      }
    }

    // Four barriers in one:
    // Accel build bit - to protect BLAS reads and scratch reuse by the TLAS build
    // Transfer bit - to protect from updateBuffer in prepareSceneData
    // Compute bit - to protect from GPU PointInstancer culling writes to instance, surface, and material buffers
    // RT shader read - make compute writes to surface/material buffers visible to ray tracing passes
    ctx->emitMemoryBarrier(0,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_READ_BIT);

    // The barrier above finishes this frame's BLAS builds, so their compacted sizes can be queried.
    queryCompactedSizes(ctx);

    trackBlases(ctx);

    // NV-DXVK [SceneCull] slice 9: both producers of the TLAS input have run --
    // stats every frame, the verify readback on verify frames. And the build's
    // read of the TLAS input is invisible to dxvk's tracker (raw vkCmdBuild),
    // so hold the buffer for this submission explicitly.
    if (m_sceneCull.used()) {
      uint32_t totalElements = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        totalElements += uint32_t(m_mergedInstances[t].size()) + m_pointInstancerSlotsPerType[t];
      }
      m_sceneCull.recordReadbacks(ctx, m_device, m_mergedInstances, m_pointInstancerBatches,
                                  totalElements, m_device->getCurrentFrameId());
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_sceneCull.culledBuffer());
    }

    // NV-DXVK debug: write override RIGHT BEFORE TLAS build so nothing can clobber it.
    {
      static uint32_t s_lateOverrideFrame = 0;
      const bool fire = kEnableRtxDebugDestructiveProbes
                       && ((s_lateOverrideFrame++ % 3u) == 0)
                       && !m_pointInstancerBatches.empty();
      if (fire && !m_mergedInstances[Tlas::Opaque].empty() && m_pointInstancerBatches.size() >= 2) {
        const PointInstancerBatch& slotA = m_pointInstancerBatches[0];
        const PointInstancerBatch& slotB = m_pointInstancerBatches[1];
        // Use merged[0]'s world-space translation — merged[0] is the viewmodel and is
        // confirmed in-view every frame (its surfaces 412-415 dominate VisibleSurf).
        // Placing our test instances there guarantees they're in the camera FOV.
        const auto& mergedXform = m_mergedInstances[Tlas::Opaque].front().transform;
        const float tx = mergedXform.matrix[0][3];
        const float ty = mergedXform.matrix[1][3];
        const float tz = mergedXform.matrix[2][3];
        // Identity side-by-side comparison, written into the PI REGION (does NOT touch
        // merged slots, so normal viewmodel keeps rendering). Two PI slots, same position,
        // both at identity rotation, different blasRefs + surface markers.
        //   PI batch[0] slot 0  → surf 777, PI's OWN blasRef          (tests PI BLAS geom)
        //   PI batch[1] slot 0  → surf 888, merged[0]'s blasRef       (tests known-good BLAS)
        // If 888 visible but 777 not → PI BLAS geom is broken at this position.
        // If both visible → PI BLAS works; normal-path transforms in compute are the bug.
        // If neither → position not in current view.
        auto makeIdentityInst = [&](uint64_t blasRef, uint32_t surfIdx) {
          VkAccelerationStructureInstanceKHR inst {};
          inst.transform.matrix[0][0] = 1.f; inst.transform.matrix[0][3] = tx;
          inst.transform.matrix[1][1] = 1.f; inst.transform.matrix[1][3] = ty;
          inst.transform.matrix[2][2] = 1.f; inst.transform.matrix[2][3] = tz;
          inst.accelerationStructureReference = blasRef;
          inst.instanceCustomIndex = (surfIdx & uint32_t(CUSTOM_INDEX_SURFACE_MASK));
          inst.mask = 0xFFu;
          inst.instanceShaderBindingTableRecordOffset = 0;
          inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
          return inst;
        };
        VkAccelerationStructureInstanceKHR overrideA = makeIdentityInst(slotA.blasReference, 777);
        const uint64_t mergedBlasRef = m_mergedInstances[Tlas::Opaque].front().accelerationStructureReference;
        VkAccelerationStructureInstanceKHR overrideB = makeIdentityInst(mergedBlasRef, 888);
        ctx->writeToBuffer(m_vkInstanceBuffer, slotA.instanceBufferByteOffset,
                           sizeof(VkAccelerationStructureInstanceKHR), &overrideA);
        ctx->writeToBuffer(m_vkInstanceBuffer, slotB.instanceBufferByteOffset,
                           sizeof(VkAccelerationStructureInstanceKHR), &overrideB);
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_TRANSFER_BIT,                       VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR, VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);
        Logger::info(str::format(
          "[PI-override-late] IDENTITY side-by-side frame=", s_lateOverrideFrame,
          " xlat=(", tx, ",", ty, ",", tz, ")",
          " PIblas=0x", std::hex, slotA.blasReference,
          " mergedBlas=0x", mergedBlasRef, std::dec,
          " slotA byteOff=", slotA.instanceBufferByteOffset,
          " slotB byteOff=", slotB.instanceBufferByteOffset,
          " (777=PI blas, 888=merged blas, both in PI region, merged untouched)"));
      }
    }

    // NV-DXVK [InstUpProbe]: record the GPU-side snapshot of the merged
    // instance regions this build is about to consume. Recorded in the SAME
    // command stream, immediately before the build commands, behind a barrier
    // covering both writers (the prepareSceneData staging copies and the PI
    // culling compute shader) — so the snapshot is byte-for-byte what
    // vkCmdBuildAccelerationStructuresKHR reads. The compare happens in
    // prepareSceneData when the ring slot is recycled 4 frames later.
    if (RtxOptions::debugInstanceUploadProbe()) {
      constexpr uint32_t kInstSize = uint32_t(sizeof(VkAccelerationStructureInstanceKHR));
      const uint32_t frameId = uint32_t(m_device->getCurrentFrameId());
      InstUpProbeSlot& slot = g_instUpProbe[frameId % kInstUpProbeRing];
      // Only snapshot when prepareSceneData staged THIS frame (skips menu
      // frames and any path where the upload didn't run).
      if (slot.cpuValid && slot.frameId == frameId && !slot.cpuBytes.empty()) {
        const VkDeviceSize needBytes = VkDeviceSize(slot.cpuBytes.size()) + slot.piBytes;
        if (slot.staging.ptr() == nullptr || slot.staging->info().size < needBytes) {
          DxvkBufferCreateInfo info;
          info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
          info.size   = align(std::max<VkDeviceSize>(needBytes,
                                                     kInstUpProbeMaxInstances * VkDeviceSize(kInstSize)),
                              kBufferAlignment);
          slot.staging = m_device->createBuffer(info,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            DxvkMemoryStats::Category::RTXBuffer,
            "[InstUpProbe] merged instance snapshot");
        }
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_ACCESS_TRANSFER_READ_BIT);
        bool recorded = true;
        for (int t = 0; t < Tlas::Count && recorded; ++t) {
          // Merged region (CPU truth exists — harvested via memcmp) and PI
          // region (GPU culling shader output — harvested structurally).
          const VkDeviceSize mBytes = VkDeviceSize(slot.mergedCount[t]) * kInstSize;
          const VkDeviceSize pBytes = VkDeviceSize(slot.piCount[t]) * kInstSize;
          if (mBytes > 0) {
            if (slot.regionByteOff[t] + mBytes > m_vkInstanceBuffer->info().size) {
              // Layout drifted between prepareSceneData and here — should be
              // impossible (nothing reallocs the buffer in between); log
              // rather than record a bogus snapshot.
              Logger::warn(str::format(
                "[InstUpProbe] f=", frameId, " snapshot SKIPPED: region ", t,
                " off=", slot.regionByteOff[t], "+", mBytes,
                " exceeds bufSize=", m_vkInstanceBuffer->info().size));
              recorded = false;
              break;
            }
            ctx->copyBuffer(slot.staging, slot.packedByteOff[t],
                            m_vkInstanceBuffer, slot.regionByteOff[t], mBytes);
          }
          if (pBytes > 0) {
            // [SceneCull] slice 9: the PI entries are written into the TLAS
            // input; the merged region above stays on the table (CPU truth).
            const Rc<DxvkBuffer>& piEntries = tlasInstanceBuffer();
            if (slot.piRegionByteOff[t] + pBytes > piEntries->info().size) {
              Logger::warn(str::format(
                "[InstUpProbe] f=", frameId, " snapshot SKIPPED: PI region ", t,
                " off=", slot.piRegionByteOff[t], "+", pBytes,
                " exceeds bufSize=", piEntries->info().size));
              recorded = false;
              break;
            }
            ctx->copyBuffer(slot.staging, slot.piPackedByteOff[t],
                            piEntries, slot.piRegionByteOff[t], pBytes);
          }
        }
        slot.gpuRecorded = recorded;
      }
    }

    size_t totalScratchSize = 0;
    internalBuildTlas<Tlas::Opaque>(ctx, totalScratchSize);
    internalBuildTlas<Tlas::Unordered>(ctx, totalScratchSize);
    // Only build TLAS for SSS when necessary
    const bool isBuildSssTlas = RtxOptions::SubsurfaceScattering::enableDiffusionProfile() && (m_mergedInstances[Tlas::SSS].size() + m_pointInstancerSlotsPerType[Tlas::SSS]) > 0;
    if (isBuildSssTlas) {
      internalBuildTlas<Tlas::SSS>(ctx, totalScratchSize);
    }

    ctx->emitMemoryBarrier(0,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
      VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
      VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

    releaseScratchMemory(ctx);
  }

  template<Tlas::Type type>
  void AccelManager::internalBuildTlas(Rc<DxvkContext> ctx, size_t& totalScratchSize) {
    static constexpr const char* names[] = { "TLAS_Opaque", "TLAS_NonOpaque", "TLAS_SSS" };
    ScopedGpuProfileZone(ctx, names[type]);
    VkBuildAccelerationStructureFlagsKHR flags = accelerationStructureBuildQualityFlags();
    // Without refits (below) the TLAS is built from scratch every frame and never updated, so it does not allow updates.
    if (RtxOptions::GpuScene::tlasRefitMaxFrames() == 0u) {
      flags &= ~VkBuildAccelerationStructureFlagsKHR(VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR);
    }

    const auto& vkd = m_device->vkd();

    // Create VkAccelerationStructureGeometryInstancesDataKHR
    // This wraps a device pointer to the above uploaded instances.
    VkAccelerationStructureGeometryInstancesDataKHR instancesVk { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR };
    instancesVk.arrayOfPointers = VK_FALSE;
    // NV-DXVK [SceneCull] slice 9: the scene cull's output when it ran this frame.
    instancesVk.data.deviceAddress = tlasInstanceBuffer()->getDeviceAddress();

    // Rewind address to tlas start (normal + PointInstancer slots per preceding type)
    VkDeviceSize instanceBufferOffset = 0;
    for (size_t n = 0; n < type; ++n) {
      instanceBufferOffset += (m_mergedInstances[n].size() + m_pointInstancerSlotsPerType[n]) * sizeof(VkAccelerationStructureInstanceKHR);
    }
    instancesVk.data.deviceAddress += instanceBufferOffset;

    // Put the above into a VkAccelerationStructureGeometryKHR. We need to put the
    // instances struct in a union and label it as instance data.
    VkAccelerationStructureGeometryKHR topASGeometry { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR };
    topASGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    topASGeometry.geometry.instances = instancesVk;

    // Find sizes
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR };
    buildInfo.flags = flags;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &topASGeometry;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;

    const uint32_t numInstances = uint32_t(m_mergedInstances[type].size() + m_pointInstancerSlotsPerType[type]);
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo { VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR };
    vkd->vkGetAccelerationStructureBuildSizesKHR(vkd->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &buildInfo, &numInstances, &sizeInfo);

    // Create TLAS
    Tlas& tlas = m_device->getCommon()->getResources().getTLAS(type);

    if (type == Tlas::Opaque) {
      std::swap(tlas.accelStructure, tlas.previousAccelStructure);
      // NV-DXVK [TlasOrphans]: the built-count travels with its buffer.
      std::swap(tlas.builtInstanceCount, tlas.previousBuiltInstanceCount);
    }

    // NV-DXVK [GpuScene] G5: the structure a refit would read -- the one built
    // LAST frame. Opaque swaps its pair every frame, so after the swap that is
    // previousAccelStructure; the other types rebuild in place.
    Rc<DxvkAccelStructure> refitSrc = (type == Tlas::Opaque) ? tlas.previousAccelStructure : tlas.accelStructure;
    const uint32_t refitSrcCount = (type == Tlas::Opaque) ? tlas.previousBuiltInstanceCount : tlas.builtInstanceCount;
    bool tlasReallocated = false;

    // NV-DXVK [AS-Shrink-Realloc]: also force a fresh AS object when the new
    // build's required size is less than half of the existing AS-backing
    // buffer. Why: the original condition was grow-only — once an AS object
    // had been sized for a large frame (e.g., 13451 instances → ~2.5 MB),
    // subsequent smaller builds (e.g., 58 instances → ~3 KB) reused that
    // oversized buffer. `vkCmdBuildAccelerationStructuresKHR(mode=REBUILD)`
    // is spec'd to replace AS contents, but in practice NVIDIA drivers leave
    // prior-build instance metadata accessible inside the oversized buffer,
    // and primary rays can hit those orphaned instances — producing
    // customInstanceIndex values from the old large build (8000-13000 range
    // observed) that the current frame's surface buffer no longer maps to.
    // The HighSurfaceIndexBySite probe traced 99.3% of the corruption hits
    // to resolve.slangh:406 (primary ray path), confirming the orphaned
    // instances are physically present in the bound Opaque TLAS. Forcing a
    // fresh AS object on >2x shrink eliminates the leak because the new AS
    // is built into freshly-allocated memory with no prior contents. Costs
    // one allocation per *significant* shrink (rare), not per frame, so
    // stable scenes pay nothing.
    const bool shrinkThresholdHit =
      tlas.accelStructure != nullptr
      && sizeInfo.accelerationStructureSize * VkDeviceSize(2)
         < tlas.accelStructure->info().size;
    // NV-DXVK [TlasOrphans] 2026-08-02, REVERTED same night: a fresh-AS-on-
    // any-count-shrink condition was added here on the orphaned-metadata
    // theory (see [AS-Shrink-Realloc] above) and REFUTED it: reallocations
    // went from rare to near-every-frame and the per-VS single-frame dropouts
    // went UP 16x (1.6% -> 26% of frames on vs 0x298e), while pre-fix data
    // already showed GROWTH frames — which always realloc — were the MOST
    // dropout-enriched (63%). Fresh AS memory therefore does not protect a
    // frame; the REALLOCATION EVENT ITSELF correlates with the dropout. Keep
    // the original conditions only, and log every realloc loudly (below) so
    // the realloc-frame <-> dropout-frame join can be made exactly.
    if (tlas.accelStructure == nullptr
        || sizeInfo.accelerationStructureSize > tlas.accelStructure->info().size
        || shrinkThresholdHit) {
      ScopedGpuProfileZone(ctx, "buildTLAS_createAccelStructure");
      DxvkBufferCreateInfo info;
      // NV-DXVK: SHADER_DEVICE_ADDRESS_BIT required so the AS-backing buffer
      // is eligible for vkGetAccelerationStructureDeviceAddressKHR (called
      // by RtxGlobalVolumetrics::dispatch / bindCommonRayTracingResources).
      // BLAS at line 367 already has this flag; TLAS was missing it,
      // causing per-frame validation errors and eventual debug-build crash.
      info.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
                 | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                 | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
      info.stages = VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
      info.access = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
      info.size = sizeInfo.accelerationStructureSize;

      tlas.accelStructure = m_device->createAccelStructure(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, names[type]);
      tlasReallocated = true;

      // NV-DXVK [TlasRealloc]: INFO, not debug — realloc frames are suspected
      // of being exactly the flicker's dropout frames (growth frames were 63%
      // dropouts pre-2026-08-02, and multiplying reallocs multiplied dropouts
      // 16x). Join this frame id against [ResolveCensus] ordSeen=0 lines: if
      // realloc frames == dropout frames, whatever consumes the AS object /
      // its address is one frame behind ONLY when the object changes, and
      // that consumer is the root of the whole geometry flicker.
      Logger::info(str::format("[TlasRealloc] f=", m_device->getCurrentFrameId(),
        " type=", uint32_t(type),
        " newSize=", sizeInfo.accelerationStructureSize,
        " numInstances=", numInstances,
        " shrink2x=", (shrinkThresholdHit ? 1 : 0)));
    }

    // NV-DXVK [TlasOrphans]: record what this buffer now contains (kept for
    // the realloc diagnostics even though the shrink condition was reverted).
    tlas.builtInstanceCount = numInstances;

    // NV-DXVK [GpuScene] G5: refit when it is legal and inside the cadence.
    // Legal = the structure built last frame exists, was built with these
    // flags (ALLOW_UPDATE among them) from the same instance count, and this
    // frame's entries keep the topology prepareSceneData checked -- region
    // split, flags and active status per entry, PointInstancer layout. A
    // reallocated destination is always rebuilt. The cadence bounds node
    // overlap: every rtx.gpuScene.tlasRefitMaxFrames refits, a full build.
    const uint32_t refitMax = RtxOptions::GpuScene::tlasRefitMaxFrames();
    const bool refitFlagsOk = (flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) != 0
                           && m_tlasLastFlags[type] == flags;
    const bool refitTopologyOk = refitSrc != nullptr && refitSrcCount == numInstances
                              && refitFlagsOk && m_tlasTopologySame[type];
    const bool refit = refitMax != 0u && !tlasReallocated && refitTopologyOk
                    && m_tlasRefitRun[type] < refitMax;
    if (refit) {
      ++m_tlasRefitRun[type];
      ++m_tlasRefitStats.refit;
    } else {
      m_tlasRefitRun[type] = 0u;
      ++m_tlasRefitStats.build;
      if (refitMax != 0u) {
        if (tlasReallocated) {
          ++m_tlasRefitStats.whyRealloc;
        } else if (!refitTopologyOk) {
          ++m_tlasRefitStats.whyTopology;
        } else {
          ++m_tlasRefitStats.whyCadence;
        }
      }
    }
    m_tlasLastFlags[type] = flags;

    // Allocate the scratch memory, we share the same buffer between all TLAS types, so just ensure we handle the offsetting correctly here.
    const VkDeviceSize scratchNeed = refit ? sizeInfo.updateScratchSize : sizeInfo.buildScratchSize;
    const size_t requiredScratchAllocSize = align(scratchNeed + m_scratchAlignment, m_scratchAlignment);
    buildInfo.scratchData.deviceAddress = getScratchMemory(totalScratchSize + requiredScratchAllocSize)->getDeviceAddress() + totalScratchSize;
    totalScratchSize += requiredScratchAllocSize;

    // Update build information
    buildInfo.mode = refit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                           : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = refit ? refitSrc->getAccelStructure() : VK_NULL_HANDLE;
    buildInfo.dstAccelerationStructure = tlas.accelStructure->getAccelStructure();
    if (refit) {
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(refitSrc);
    }

    assert(buildInfo.scratchData.deviceAddress % m_scratchAlignment == 0); // Note: Required by the Vulkan specification.

    // Build Offsets info: n instances
    VkAccelerationStructureBuildRangeInfoKHR        buildOffsetInfo { numInstances, 0, 0, 0 };
    const VkAccelerationStructureBuildRangeInfoKHR* pBuildOffsetInfo = &buildOffsetInfo;

    // [SpawnGeomDiag.TLASBuildCount] Suspect 3: log the
    // primitiveCount handed to the TLAS builder and the sum of
    // (mergedInstances + slotsPerType) for this type. If they
    // diverge, the TLAS is consuming trailing garbage past the
    // last real instance (random surface IDs) or it's truncating
    // before some real instances (visibility cutoff). Either is a
    // reason floor instances would go missing despite being in
    // m_pointInstancerBatches with valid byteOffsets. Throttle 1
    // dump per 30 builds per type so the cadence aligns with
    // [SpawnGeomDiag.PIoffsets] and [SpawnGeomDiag.PIdispatch].
    {
      static uint32_t sTlasBuildCountFrame[Tlas::Count] = {};
      const uint32_t f = sTlasBuildCountFrame[type]++;
      if ((f % 30u) == 0) {
        const uint32_t expectedFromState = uint32_t(
          m_mergedInstances[type].size() + m_pointInstancerSlotsPerType[type]);
        const bool mismatch = (numInstances != expectedFromState);
        Logger::info(str::format(
          "[SpawnGeomDiag.TLASBuildCount] tlasType=", uint32_t(type),
          " name=", names[type],
          " primitiveCount=", numInstances,
          " mergedSize=", m_mergedInstances[type].size(),
          " slotsForType=", m_pointInstancerSlotsPerType[type],
          " expected=", expectedFromState,
          " mismatch=", (mismatch ? 1 : 0)));
      }
    }

    // NV-DXVK [SpawnGeomDiag.TlasBuildCall]: log the actual TLAS build
    // command — confirms (or refutes) the "TLAS not being rebuilt" theory.
    // Captures: frame, TLAS type, numInstances handed to the builder, dst
    // and src AS handles (src=null means full rebuild, non-null = update),
    // and the AS-backing buffer size. If frame-to-frame these show the
    // BUILD is happening but numInstances is correct and src is null, the
    // TLAS rebuild theory is dead and the bug is in the input-data side
    // (vkInstanceBuffer entries) or in something reading prev-frame TLAS.
    //
    // NV-DXVK 2026-07-31: UN-THROTTLED (was `n < 50 || n % 30 == 0`) and put
    // behind rtx.logGeomDiag instead. The 1-in-30 sampling is blind to exactly
    // the pattern now under test: with the camera provably frozen for 784
    // frames, the flickering geometry alternates between rendering ~55000
    // pixels and ZERO, while the instance buffer feeding this build is correct
    // and complete on every one of those frames (slots=889, zeroMask=0,
    // badSurfIdx=0, and a single distinct world AABB across the whole run).
    //
    // Everything measured so far reads the INSTANCE BUFFER. Nothing has ever
    // verified the acceleration structure actually built from it, or that the
    // AS handed to the ray tracer is the one just built — and Opaque swaps
    // between two AS objects every frame (:7609). One line per build per frame
    // is what makes tlasObj/dstAS joinable against the per-frame [Coverage]
    // pixel count, the same join that just cleared the geometry path.
    {
      static uint32_t s_tlasBuildCallN[Tlas::Count] = {};
      const uint32_t n = s_tlasBuildCallN[type]++;
      if (RtxOptions::logGeomDiag()) {
        const VkAccelerationStructureKHR dstHandle = buildInfo.dstAccelerationStructure;
        const VkAccelerationStructureKHR srcHandle = buildInfo.srcAccelerationStructure;
        const VkDeviceSize asBufBytes = (tlas.accelStructure != nullptr)
          ? tlas.accelStructure->info().size : 0;
        Logger::info(str::format(
          "[SpawnGeomDiag.TlasBuildCall] frame=", m_device->getCurrentFrameId(),
          " type=", uint32_t(type), " name=", names[type], " call#", n,
          " numInstances=", numInstances,
          " dstAS=0x", std::hex, reinterpret_cast<uintptr_t>(dstHandle), std::dec,
          " srcAS=0x", std::hex, reinterpret_cast<uintptr_t>(srcHandle), std::dec,
          " mode=", (srcHandle == VK_NULL_HANDLE ? "REBUILD" : "UPDATE"),
          " asBufBytes=", asBufBytes,
          " tlasObj=0x", std::hex, reinterpret_cast<uintptr_t>(tlas.accelStructure.ptr()), std::dec,
          " prevTlasObj=0x", std::hex, reinterpret_cast<uintptr_t>(tlas.previousAccelStructure.ptr()), std::dec));
      }
    }

    // NV-DXVK [TlasBind]: record what is about to be built, unconditionally.
    // Four scalars, no allocation, no log — the cost is nil and it must be
    // present whenever the census runs rather than behind logGeomDiag, since
    // that option is off for census captures. Taken immediately before the
    // build command so dstHandle is the handle actually submitted.
    m_tlasBuildRecord[type].builtFrame   = m_device->getCurrentFrameId();
    m_tlasBuildRecord[type].dstHandle    = reinterpret_cast<uint64_t>(buildInfo.dstAccelerationStructure);
    m_tlasBuildRecord[type].tlasObj      = reinterpret_cast<uint64_t>(tlas.accelStructure.ptr());
    m_tlasBuildRecord[type].numInstances = numInstances;

    // Build the TLAS
    m_gpuCrashRecorder.recordTlasBuild(
      m_device->getCurrentFrameId(),
      type,
      buildInfo,
      buildOffsetInfo,
      m_mergedInstances[type],
      m_pointInstancerSlotsPerType[type],
      instancesVk.data.deviceAddress,
      instanceBufferOffset,
      tlas.accelStructure);
    ctx->getCommandList()->vkCmdBuildAccelerationStructuresKHR(1, &buildInfo, &pBuildOffsetInfo);

    ctx->getCommandList()->trackResource<DxvkAccess::Write>(tlas.accelStructure);
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(m_scratchBuffer);
  }

  // Check if the existing build geometry info for this blas is compatible with the new one for the purpose of updating rather than rebuilding
  bool AccelManager::validateUpdateMode(const VkAccelerationStructureBuildGeometryInfoKHR& oldInfo, const VkAccelerationStructureBuildGeometryInfoKHR& newInfo) {
    if (!(oldInfo.flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR)) {
      return false;
    }

    if (oldInfo.type != newInfo.type || oldInfo.flags != newInfo.flags || oldInfo.geometryCount != newInfo.geometryCount) {
      return false;
    }

    for (uint32_t i = 0; i < oldInfo.geometryCount; ++i) {
      const VkAccelerationStructureGeometryKHR* oldGeom = oldInfo.pGeometries ? &oldInfo.pGeometries[i] : oldInfo.ppGeometries[i];
      const VkAccelerationStructureGeometryKHR* newGeom = newInfo.pGeometries ? &newInfo.pGeometries[i] : newInfo.ppGeometries[i];

      if (oldGeom->geometryType != newGeom->geometryType || oldGeom->flags != newGeom->flags) {
        return false;
      }

      // Per validation layers we need to check attributes of geometry types
      switch (oldGeom->geometryType) {
      case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      {
        const auto& oldTriangles = oldGeom->geometry.triangles;
        const auto& newTriangles = newGeom->geometry.triangles;
        if (oldTriangles.vertexFormat != newTriangles.vertexFormat ||
            oldTriangles.indexType != newTriangles.indexType ||
            oldTriangles.maxVertex != newTriangles.maxVertex ||
            oldTriangles.vertexStride != newTriangles.vertexStride) {
          return false;
        }

        // An opacity micromap bound before or after the update requires a full build.
        // Updating a BLAS that contains opacity micromaps leads to sporadic device lost errors.
        if (oldTriangles.pNext != nullptr || newTriangles.pNext != nullptr) {
          return false;
        }
        break;
      }
      case VK_GEOMETRY_TYPE_AABBS_KHR:
      {
        const auto& oldAabbs = oldGeom->geometry.aabbs;
        const auto& newAabbs = newGeom->geometry.aabbs;
        if (oldAabbs.stride != newAabbs.stride) {
          return false;
        }
        break;
      }
      case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      {
        const auto& oldInstances = oldGeom->geometry.instances;
        const auto& newInstances = newGeom->geometry.instances;
        if (oldInstances.arrayOfPointers != newInstances.arrayOfPointers) {
          return false;
        }
        break;
      }
      default:
        return false;
      }
    }
    return true;
  }

  void AccelManager::addPointInstancerBlas(RtInstance* rtInstance, const Rc<PooledBlas>& blas) {
    BlasEntry* blasEntry = rtInstance->getBlas();

    // [SpawnGeomDiag.DrawOut] PI variant — same key/throttle scheme
    // as the addBlas DrawOut log. Once per (vsHash, matHash) for any
    // draw that reaches the PointInstancer BLAS path. Unlike
    // [SpawnGeomDiag.piAddEntry] which throttles 1/30 calls, this
    // captures the FIRST occurrence of every unique (vs,mat) tuple
    // so the DrawIn vs DrawOut diff is honest across both paths.
    //
    // NV-DXVK [perf] slice 0: this and the next three probes ([MtnPIAdd],
    // [SpawnGeomDiag.piAddEntry], [SpawnGeomDiag.PIBlasGeomCount]) ran on every
    // PointInstancer batch every frame -- two mutex + set inserts, a 1/30
    // str::format, and for the sky mountains up to 24 matrix products plus a
    // formatted line per batch per frame. All four are [SpawnGeomDiag]-family
    // forensics for closed investigations; gated on rtx.logGeomDiag.
    const bool piDiagOn = RtxOptions::logGeomDiag();
    if (piDiagOn) {
      const uint64_t vsHash = static_cast<uint64_t>(
        blasEntry->input.getTransformData().vertexShaderHash);
      const uint64_t matHash = static_cast<uint64_t>(
        blasEntry->input.getMaterialData().getHash());
      const uint64_t key = vsHash ^ ((matHash << 1) | (matHash >> 63));
      static std::mutex sPiOutMu;
      static std::unordered_set<uint64_t> sPiOutSeen;
      bool first = false;
      {
        std::lock_guard<std::mutex> lk(sPiOutMu);
        first = sPiOutSeen.insert(key).second;
      }
      if (first) {
        const uint32_t primCount = blasEntry->buildRanges.empty() ? 0u
          : blasEntry->buildRanges[0].primitiveCount;
        const auto* xforms = rtInstance->surface.instancesToObject.get();
        const uint32_t instCount = (xforms != nullptr)
          ? static_cast<uint32_t>(xforms->size()) : 0u;
        Logger::info(str::format(
          "[SpawnGeomDiag.DrawOut] kind=addPI"
          " vsHash=0x", std::hex, vsHash, std::dec,
          " matHash=0x", std::hex, matHash, std::dec,
          " primCnt=", primCount,
          " vCnt=", blasEntry->modifiedGeometryData.vertexCount,
          " instCount=", instCount));
      }
    }

    // This RtInstance is a PointInstancer — GPU-driven culling path.
    // Reserve N surface slots (one per instance) so each gets its own
    // surface/material ID in customInstanceIndex.  Only the first slot is
    // fully populated on the CPU; the GPU culling shader copies the template
    // surface data and patches per-instance transforms for the rest.
    const auto& transforms = rtInstance->surface.instancesToObject;
    uint32_t instanceCount = static_cast<uint32_t>(transforms->size());

    // NV-DXVK [MtnPIAdd]: full census of every sky-mountain PI batch, logged
    // EVERY frame (gameplay-gated, no frame sampling — the game runs at a
    // few FPS so any frame-modulo gate would almost never land). Each line
    // logs the batch's blasEntry/rtInstance pointers, instanceCount, and the
    // composed world translation of every fanned instance. Per frame we can
    // then count: number of PI batches per mountain VS, number of distinct
    // BLASes (distinct blasEntry ptr) and RtInstances (distinct rtInstance
    // ptr), total PI instances, and how many instances land on each of the
    // ~8 segment positions — i.e. exactly where and by how much the TLAS is
    // being over-instanced.
    if (piDiagOn) {
      const uint64_t vsHashMpi = static_cast<uint64_t>(
        blasEntry->input.getTransformData().vertexShaderHash);
      const bool isMtnVsMpi = (vsHashMpi == 0x2904d2163ef31a17ull)
                           || (vsHashMpi == 0x29146e1dd50b0314ull)
                           || (vsHashMpi == 0x28f7ffa90d189017ull);
      const bool gameplayMpi =
        tf2::g_engineHookCaptureCount.load(std::memory_order_relaxed) > 16u;
      const uint32_t frameMpi = m_device->getCurrentFrameId();
      if (isMtnVsMpi && gameplayMpi) {
        const Matrix4& o2wMpi = rtInstance->surface.objectToWorld;
        std::string tline;
        for (uint32_t i = 0; i < instanceCount && i < 24u; ++i) {
          const Matrix4 eff = o2wMpi * (*transforms)[i];
          tline += str::format(
            " [", i, "]=(", float(eff[3][0]), ",",
            float(eff[3][1]), ",", float(eff[3][2]), ")");
        }
        Logger::info(str::format(
          "[MtnPIAdd] f=", frameMpi,
          " vsHash=0x", std::hex, vsHashMpi, std::dec,
          " blasEntry=0x", std::hex,
            reinterpret_cast<uintptr_t>(blasEntry), std::dec,
          " rtInst=0x", std::hex,
            reinterpret_cast<uintptr_t>(rtInstance), std::dec,
          " instCount=", instanceCount,
          " o2wT=(", float(o2wMpi[3][0]), ",", float(o2wMpi[3][1]), ",",
            float(o2wMpi[3][2]), ")",
          " worldT:", tline));
      }
    }

    // [SpawnGeomDiag.piAddEntry] Unconditional throttled log so we can
    // confirm whether *any* fanout RtInstance reaches this function.
    // Prior runs showed 0 [AccelMgr.piAdd] entries; that log is gated to
    // VS_ef94e6c7 + 100<prims<20000 so it could simply not match TF2's
    // BSP fanout VS hashes. This entry log fires for every fanout add.
    // Includes baseSurfaceIndex (= m_reorderedSurfaces.size() at entry —
    // surfaceIndex assignment happens later) so the surface-ID range
    // covered by this batch is [base..base+instanceCount-1]; cross-
    // reference with [SpawnGeomDiag.VisibleSurf]'s top= list to see if
    // primary rays actually hit any of these IDs.
    // (slice 0: surfRange= predates persistent slots; the real base is logged
    // by [SpawnGeomDiag.ReorderedSize] insert# below.)
    if (piDiagOn) {
      static uint32_t sPiAddEntry = 0;
      if ((sPiAddEntry++ % 30u) == 0) {
        const XXH64_hash_t vsHash = blasEntry->input.getTransformData().vertexShaderHash;
        const uint32_t primCount =
          (!blasEntry->buildRanges.empty()) ? blasEntry->buildRanges[0].primitiveCount : 0u;
        const uint32_t base = static_cast<uint32_t>(m_reorderedSurfaces.size());
        const Matrix4& o2w = rtInstance->surface.objectToWorld;
        Vector3 firstPiT(0, 0, 0);
        if (instanceCount > 0) {
          const Matrix4 effective = o2w * (*transforms)[0];
          firstPiT = Vector3(effective[3][0], effective[3][1], effective[3][2]);
        }
        Logger::info(str::format(
          "[SpawnGeomDiag.piAddEntry] call=", sPiAddEntry,
          " vsHash=0x", std::hex, static_cast<uint64_t>(vsHash), std::dec,
          " instCount=", instanceCount,
          " primCount=", primCount,
          " surfRange=[", base, "..", base + instanceCount - 1, "]",
          " mask=0x", std::hex, rtInstance->getVkInstance().mask, std::dec,
          " flags=0x", std::hex, rtInstance->getVkInstance().flags, std::dec,
          " worldT0=(", firstPiT.x, ",", firstPiT.y, ",", firstPiT.z, ")"));
      }
    }

    // NV-DXVK [SpawnGeomDiag.PIBlasGeomCount]: confirm whether PI BLASes
    // are multi-geometry. If geometryCount > 1, the GPU's `surfaceIndex =
    // customInstanceIndex + geometryIndex` can spill past the slot range
    // we allocated (`instanceCount` entries), reading stale surface-buffer
    // data and producing the blot. Throttled to first-seen-per-VS so we
    // see each distinct PI BLAS variant exactly once without flooding.
    if (piDiagOn) {
      static std::mutex sPiGeomCountMu;
      static std::unordered_set<uint64_t> sPiGeomCountSeen;
      const uint64_t vsHashGc = static_cast<uint64_t>(
        blasEntry->input.getTransformData().vertexShaderHash);
      bool firstGc = false;
      {
        std::lock_guard<std::mutex> lk(sPiGeomCountMu);
        firstGc = sPiGeomCountSeen.insert(vsHashGc).second;
      }
      if (firstGc) {
        const uint32_t geometryCount = blas->buildInfo.geometryCount;
        const uint32_t primCountFirst = (blasEntry->buildRanges.empty()) ? 0u
          : blasEntry->buildRanges[0].primitiveCount;
        const uint32_t buildRangeCount = static_cast<uint32_t>(blasEntry->buildRanges.size());
        const uint32_t instCount = static_cast<uint32_t>(transforms->size());
        Logger::info(str::format(
          "[SpawnGeomDiag.PIBlasGeomCount] vsHash=0x", std::hex, vsHashGc, std::dec,
          " geometryCount=", geometryCount,
          " buildRangeCount=", buildRangeCount,
          " primCount[0]=", primCountFirst,
          " instCount=", instCount,
          " worstCaseSurfaceIndex=", geometryCount * instCount,
          " slotsActuallyAllocated=", instCount,
          " spillover=", (geometryCount > 1u ? (geometryCount * instCount - instCount) : 0u)));
      }
    }

    // NV-DXVK TF2 VIEWMODEL TRACE: mirror the addBlas logging for the PI
    // path. Throttled + gated to VS_ef94e6c7 (body + gun shader) so the log
    // stays readable. Lets us see whether the gun enters the TLAS via the
    // point-instancer pipeline instead of addBlas.
    {
      static uint32_t sPiLog = 0;
      const XXH64_hash_t vsHash = blasEntry->input.getTransformData().vertexShaderHash;
      const uint32_t vsHashHi = static_cast<uint32_t>(vsHash >> 32);
      const uint32_t primCountForPiGate =
        (!blasEntry->buildRanges.empty()) ? blasEntry->buildRanges[0].primitiveCount : 0u;
      const bool piInteresting =
        (vsHashHi == 0xef94e6c7u)
        || (primCountForPiGate > 100 && primCountForPiGate < 20000);
      if (piInteresting && sPiLog < 60) {
        ++sPiLog;
        const auto& o2w = rtInstance->surface.objectToWorld;
        const auto& vki = rtInstance->getVkInstance();
        const uint32_t primCount =
          (!blasEntry->buildRanges.empty()) ? blasEntry->buildRanges[0].primitiveCount : 0u;
        // Sample the first instance's PI transform to see what translation
        // goes on top of objectToWorld for instance 0. That's the actual
        // world position of the first rendered copy.
        Vector3 piT0(0, 0, 0);
        if (instanceCount > 0) {
          const Matrix4 effective = rtInstance->surface.objectToWorld * (*transforms)[0];
          piT0 = Vector3(effective[3][0], effective[3][1], effective[3][2]);
        }
        Logger::info(str::format(
          "[AccelMgr.piAdd] #", sPiLog,
          " vsHashHi=0x", std::hex, vsHashHi, std::dec,
          " mask=0x", std::hex, vki.mask, std::dec,
          " flags=0x", std::hex, vki.flags, std::dec,
          " prims=", primCount,
          " instCount=", instanceCount,
          " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")",
          " piT[0]=(", piT0.x, ",", piT0.y, ",", piT0.z, ")",
          " surfIdx=", m_reorderedSurfaces.size()));
      }
    }

    // NV-DXVK [PI dup-batch cull]: TF2's 3D-skybox submits each mountain
    // mesh redundantly — every redundant engine draw uses its own vertex/
    // index buffers, so it gets a distinct buffer-keyed propId that the
    // RtInstance spatial dedup cannot collapse. [MtnPIAdd] frame 1990
    // measured 18 PI batches for only 8 distinct segments — many batches
    // byte-identical — fanning out to ~46 TLAS instances (2-11x per
    // segment), which is the overlapping-mountains bug.
    //
    // A PI batch is fully described by its geometry plus the MULTISET of its
    // per-instance transforms: two batches with the same FullGeometryHash
    // and the same set of instancesToObject transforms produce identical
    // TLAS instances, so the second is pure duplication. The signature is
    // built order-independently (sum of per-instance hashes) because the
    // instance order within a batch does not affect what reaches the TLAS —
    // the redundant engine draws submit the same segments in varying order.
    // Drop any batch whose (geometryHash, transform-multiset) signature was
    // already emitted THIS frame. This is a general correctness rule — not a
    // per-shader allowlist — and is safe for all PI content: identical
    // geometry at an identical transform only needs to be raytraced once.
    // NV-DXVK [PIWatch]: hoisted out of the dedup block below, along with its
    // two components, so the batch can carry them. debugBatchKey turned out
    // NOT to be stable across frames (see PointInstancerBatch::debugBatchKey);
    // keeping the halves separate lets the watch report which one moves.
    XXH64_hash_t piBatchKey = 0;
    XXH64_hash_t piGeoHashOut = 0;
    XXH64_hash_t piXformSum = 0;
    {
      const XXH64_hash_t piGeoHash =
        blasEntry->input.getGeometryData().getHashForRule<rules::FullGeometryHash>();
      piGeoHashOut = piGeoHash;
      piBatchKey = piGeoHash;
      for (uint32_t pi = 0; pi < instanceCount; ++pi) {
        // Sum (not concatenate) so the key is independent of instance order;
        // sum (not XOR) so repeated identical transforms within a batch do
        // not cancel out.
        const XXH64_hash_t xh = XXH64(&(*transforms)[pi], sizeof(Matrix4), 0x9E3779B97F4A7C15ull);
        piBatchKey += xh;
        piXformSum += xh;
      }
      static uint32_t sPiDedupFrame = UINT32_MAX;
      static std::unordered_set<XXH64_hash_t> sPiDedupSeen;
      const uint32_t piDedupFrame = m_device->getCurrentFrameId();
      if (piDedupFrame != sPiDedupFrame) {
        sPiDedupFrame = piDedupFrame;
        sPiDedupSeen.clear();
      }
      if (!sPiDedupSeen.insert(piBatchKey).second) {
        // Identical PI batch already emitted this frame — skip the duplicate
        // so each segment reaches the TLAS exactly once. Mark the instance as
        // having no PI surface range (matches the SIZE_MAX sentinel used by
        // the CPU-expand bypass path above).
        rtInstance->surface.surfaceIndexOfFirstInstance = SIZE_MAX;
        return;
      }
    }

    // Reserve N surface entries — same RtInstance* for each, but each gets
    // a unique surfaceIndex.  The first entry is the "template" that
    // uploadSurfaceData writes fully; entries 1..N-1 are copies.
    //
    // NV-DXVK [GpuScene] slice 8: the N slots are ONE persistent run keyed by
    // this instance, so the batch's base holds still across frames instead of
    // being wherever the array had grown to ([PIWatch] measured the base moving
    // on 67-86 of 86 batches every frame). The run is refused rather than
    // clamped at SURFACE_INDEX_MAX_VALUE: a clamped batch would silently draw a
    // prefix of its placements, and the ceiling is ~2M slots against ~2k live.
    const uint32_t surfaceIndex = acquireSurfaceRun(
      SurfaceSlotTable::instanceRunKey(rtInstance->getCacheIdentity()), instanceCount, rtInstance, nullptr);
    if (surfaceIndex == SurfaceSlotTable::kNoSlot) {
      ONCE(Logger::err(str::format("DxvkRaytrace: PointInstancer needs ", instanceCount,
                                   " surface slots and the slot table is at SURFACE_INDEX_MAX_VALUE (",
                                   SURFACE_INDEX_MAX_VALUE, "); batch dropped.")));
      rtInstance->surface.surfaceIndexOfFirstInstance = SIZE_MAX;
      return;
    }

    rtInstance->surface.surfaceIndexOfFirstInstance = surfaceIndex;

    // [BulkPush] PI fanout — attribute all instanceCount slots to this
    // batch's vsHash in a single map update. Inline (rather than calling
    // tallyReorderedPush N times) because instanceCount can be in the
    // thousands and per-element calls would dominate frame cost.
    {
      const uint64_t vsHashBulk = static_cast<uint64_t>(
        blasEntry->input.getTransformData().vertexShaderHash);
      const uint32_t primCountBulk = blasEntry->buildRanges.empty() ? 0u
        : blasEntry->buildRanges[0].primitiveCount;
      auto& s = g_bulkPushTally[vsHashBulk];
      s.pushes += instanceCount;
      s.lastPrimCount = primCountBulk;
      s.lastSite = "PIfan";
    }

    // Determine TLAS type
    const bool isUnordered = rtInstance->usesUnorderedApproximations() &&
      RtxOptions::enableSeparateUnorderedApproximations();
    const auto primaryType = isUnordered ? Tlas::Unordered : Tlas::Opaque;

    // Reserve N slots for the GPU shader to fill — nothing pushed to m_mergedInstances
    const uint32_t firstIndexInType = m_pointInstancerSlotsPerType[primaryType];
    m_pointInstancerSlotsPerType[primaryType] += instanceCount;

    // Build upper bits for instanceCustomIndex
    const uint32_t upperBits = rtInstance->getVkInstance().instanceCustomIndex & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK);
    VkGeometryInstanceFlagsKHR flags = rtInstance->getVkInstance().flags;
    if (rtInstance->isObjectToWorldMirrored()) {
      flags ^= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
    }
    // NV-DXVK [rtx.piForceOpaque] DIAGNOSTIC A/B — see the option docs.
    //
    // Measured 22:10: these instances carry mask=0x8 and geoFlags=0x3 on every
    // frame (Or == And, so every instance agrees), i.e. neither FORCE_OPAQUE
    // (0x4) nor FORCE_NO_OPAQUE (0x8) is set. Opacity therefore falls through
    // to the BLAS geometry flags, and alpha-tested foliage carries
    // m_geometryFlags = 0 — so the any-hit shader runs on every hit and the
    // alpha test is live. It is the only per-frame variable left after the
    // buffer, BLAS, surfaces, surfaceIndex, world transform, AS build, AS bind
    // and traversal operands were all verified constant and correct.
    //
    // Setting this bit skips any-hit entirely, so a hit can no longer be
    // rejected by alpha. It flows straight through: the culling shader stores
    // cb.sbtOffsetAndFlags verbatim into the instance entry at byte 52
    // (point_instancer_culling.comp.slang:184).
    if (RtxOptions::piForceOpaque()) {
      flags |= VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
    }

    // Record batch for GPU dispatch
    PointInstancerBatch batch {};
    batch.transforms = transforms;
    batch.objectToWorld = rtInstance->surface.objectToWorld;
    batch.prevObjectToWorld = rtInstance->surface.prevObjectToWorld;
    batch.instanceCount = instanceCount;
    batch.baseSurfaceIndex = surfaceIndex;
    batch.customIndexFlags = upperBits;
    batch.instanceMask = rtInstance->getVkInstance().mask;
    batch.sbtOffsetAndFlags = (rtInstance->getVkInstance().instanceShaderBindingTableRecordOffset & 0x00FFFFFFu) | (static_cast<uint32_t>(flags) << 24);
    batch.blasReference = blas->accelerationStructureReference;
    batch.firstIndexInType = firstIndexInType;
    batch.tlasType = primaryType;
    batch.instanceBufferByteOffset = 0; // resolved before dispatch
    // NV-DXVK [SceneCull] slice 9: the scene cull verdict's per-instance inputs
    // -- the template BLAS's object box, which each instance's F places in the
    // world. No valid box: never tested (kept).
    {
      const AxisAlignedBoundingBox& piBox = blasEntry->input.getGeometryData().boundingBox;
      if (piBox.isValid()) {
        batch.cullBoxMin = piBox.minPos;
        batch.cullBoxMax = piBox.maxPos;
        batch.cullRecordFlags = SCENE_CULL_RECORD_TESTED
                              | (SceneCullPass::isSkinned(*blasEntry) ? SCENE_CULL_RECORD_SKINNED : 0u);
      }
      batch.cullVerdictBase = 0;  // resolved before dispatch
    }
    // NV-DXVK debug: hold a strong ref to the BLAS for validation at TLAS-build time
    batch.debugBlasRef = blas;
    batch.debugAsBuiltAtCapture = (blas->accelStructure != nullptr);
    // NV-DXVK [SpawnGeomDiag.PIBatchInventory]: source fingerprint —
    // the prim/vertex counts the batch was BUILT FROM. The dispatch
    // path compares these against the live BLAS at batch.blasReference
    // to flag mismatches (e.g. blasReference resolves to a 16-prim BLAS
    // when the source had 1700+ prims → the BLAS handle drifted).
    batch.debugVsHash = static_cast<uint64_t>(blasEntry->input.getTransformData().vertexShaderHash);
    batch.debugSourcePrimCount = blasEntry->buildRanges.empty() ? 0u
      : blasEntry->buildRanges[0].primitiveCount;
    batch.debugSourceVertexCount = blasEntry->modifiedGeometryData.vertexCount;
    batch.debugSourceBlasEntry = blasEntry;
    // NV-DXVK [PIWatch]: same expressions the BLAS builder uses at :388/:428,
    // so the live BLAS's triangle data can be compared against them directly.
    batch.debugSrcVtxAddr = blasEntry->modifiedGeometryData.positionBuffer.getDeviceAddress()
                          + blasEntry->modifiedGeometryData.positionBuffer.offsetFromSlice();
    batch.debugSrcIdxAddr = blasEntry->modifiedGeometryData.indexBuffer.getDeviceAddress();
    batch.debugSrcVertexStride = uint32_t(blasEntry->modifiedGeometryData.positionBuffer.stride());
    batch.debugCaptureFrame = m_device->getCurrentFrameId();
    batch.debugBatchKey = static_cast<uint64_t>(piBatchKey);
    batch.debugGeoHash  = static_cast<uint64_t>(piGeoHashOut);
    batch.debugXformSum = static_cast<uint64_t>(piXformSum);
    // MUST be set before debugStableKey below, which quantises it into the key.
    batch.debugFirstXform[0] = batch.debugFirstXform[1] = batch.debugFirstXform[2] = 0.f;
    if (transforms != nullptr && !transforms->empty()) {
      const Matrix4& m0 = (*transforms)[0];
      batch.debugFirstXform[0] = m0[3][0];
      batch.debugFirstXform[1] = m0[3][1];
      batch.debugFirstXform[2] = m0[3][2];
    }
    // The one cross-frame identity, computed here so [PIWatch] (CPU side) and
    // [PIGpuWatch] (readback side) key on exactly the same thing.
    //
    // MUST be recomputed on any copy of this batch that changes a keyed field
    // — see the SSS duplicate at the end of this function.
    {
      uint64_t sk = batch.debugVsHash;
      sk = (sk * 0x100000001b3ull) ^ uint64_t(batch.debugSourcePrimCount);
      sk = (sk * 0x100000001b3ull) ^ uint64_t(batch.debugSourceVertexCount);
      // tlasType, because the SSS path below pushes a COPY of this batch that
      // differs only in tlasType and firstIndexInType. Without this the copy
      // carries an identical key, and the two land in different TLAS regions —
      // so one map slot receives two different byte offsets and reports a
      // change every frame in both directions. Measured 20:32: that single
      // aliasing pair produced 6400 of 8162 [PIGpuWatch.change] lines, all of
      // them fictional.
      sk = (sk * 0x100000001b3ull) ^ uint64_t(batch.tlasType);
      uint32_t tb[3];
      const float tr[3] = { batch.objectToWorld[3][0],
                            batch.objectToWorld[3][1],
                            batch.objectToWorld[3][2] };
      std::memcpy(tb, tr, sizeof(tb));
      for (uint32_t i = 0; i < 3; ++i) {
        sk = (sk * 0x100000001b3ull) ^ uint64_t(tb[i]);
      }
      // Plus the batch's FIRST placement, QUANTISED to 4 world units.
      //
      // Mesh + objectToWorld is not unique: measured 20:32, two batches shared
      // a key and ping-ponged one map slot, producing 6400 of 8162 fake
      // blasRef transitions (the same key at two different byte offsets,
      // flipping A->B and B->A in one frame). Their first placements differ by
      // hundreds of units, so this separates them.
      //
      // Quantised because the raw placements jitter — measured at 1/512 of a
      // unit, so a 4-unit bucket is ~2000x the noise and cannot flicker
      // between buckets, while still resolving instancers that sit hundreds of
      // units apart. Exact bits would put the jitter straight into the key and
      // reproduce the debugBatchKey failure.
      for (uint32_t i = 0; i < 3; ++i) {
        const float q = std::floor(batch.debugFirstXform[i] * 0.25f);
        sk = (sk * 0x100000001b3ull) ^ uint64_t(static_cast<int64_t>(q));
      }
      batch.debugStableKey = sk;
    }
    m_pointInstancerBatches.push_back(batch);

    // NV-DXVK (debug probe E): capture the interleaved BLAS position buffer ref
    // for the PI batch with the LARGEST vertex count. This is almost certainly
    // the main-view BSP world geometry, which is the batch we actually care
    // about diagnosing. Resets at frame start in mergeInstancesIntoBlas; each
    // subsequent addPointInstancerBlas call compares and replaces if larger.
    if (blasEntry != nullptr) {
      const auto& geom = blasEntry->modifiedGeometryData;
      if (geom.vertexCount > s_probeE_vertexCount) {
        s_probeE_posBuffer    = geom.positionBuffer.buffer();
        s_probeE_posSliceOff  = geom.positionBuffer.offset();
        s_probeE_posElemOff   = geom.positionBuffer.offsetFromSlice();
        s_probeE_posStride    = geom.positionBuffer.stride();
        s_probeE_vertexCount  = geom.vertexCount;
        s_probeE_posFormat    = geom.positionBuffer.vertexFormat();
        s_probeE_blasRef      = batch.blasReference;
        s_probeF_baseSurfaceIndex = batch.baseSurfaceIndex;
        s_probeF_valid = true;
      }
    }

    // NV-DXVK (debug probe A): log first ~20 PI batches to confirm BSP reaches this path
    // with sane blasRef, mask, counts, and transforms. Remove once root cause is found.
    {
      static uint32_t sPiBatchLogCount = 0;
      if (sPiBatchLogCount < 20) {
        ++sPiBatchLogCount;
        const Matrix4& o2w = batch.objectToWorld;
        const float t0x = transforms->empty() ? 0.f : (*transforms)[0][3][0];
        const float t0y = transforms->empty() ? 0.f : (*transforms)[0][3][1];
        const float t0z = transforms->empty() ? 0.f : (*transforms)[0][3][2];
        // Include camera registration bits so we can see which cameras this
        // instance was seen with. Bits: 0=Main 1=ViewModel 2=Portal0 3=Portal1
        // 4=Sky 5=RenderToTexture 6=Unknown.
        uint32_t camBits = 0;
        for (uint32_t t = 0; t < CameraType::Count; ++t) {
          if (rtInstance->isCameraRegistered(static_cast<CameraType::Enum>(t))) {
            camBits |= (1u << t);
          }
        }
        Logger::info(str::format(
          "[PI-batch #", sPiBatchLogCount, "] blasRef=0x", std::hex, batch.blasReference, std::dec,
          " baseSurf=", batch.baseSurfaceIndex,
          " count=", batch.instanceCount,
          " mask=", uint32_t(batch.instanceMask),
          " tlasType=", uint32_t(batch.tlasType),
          " firstIdxInType=", batch.firstIndexInType,
          " camBits=0x", std::hex, camBits, std::dec,
          " seenMain=", (camBits & 1u) ? 1 : 0,
          " hidden=", rtInstance->isHidden() ? 1 : 0,
          " customIdxFlags=0x", std::hex, batch.customIndexFlags, std::dec,
          " sbtOffAndFlags=0x", std::hex, batch.sbtOffsetAndFlags, std::dec,
          " o2w.T=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")",
          " t0.T=(", t0x, ",", t0y, ",", t0z, ")"));
      }
    }

    // Also reserve SSS TLAS slots if needed
    if (!isUnordered && rtInstance->isSubsurface()) {
      PointInstancerBatch sssBatch = batch;
      sssBatch.firstIndexInType = m_pointInstancerSlotsPerType[Tlas::SSS];
      sssBatch.tlasType = Tlas::SSS;
      // This copy differs from its primary in a KEYED field, so the inherited
      // debugStableKey is wrong and must be re-derived. Re-mixing tlasType is
      // enough: it is the only keyed field that changed, and the mix is the
      // same FNV step used above, so primary and copy stay distinct and both
      // stay stable across frames.
      sssBatch.debugStableKey =
        (batch.debugStableKey * 0x100000001b3ull)
        ^ uint64_t(Tlas::SSS) ^ 0x5353535353535353ull;
      m_pointInstancerSlotsPerType[Tlas::SSS] += instanceCount;
      m_pointInstancerBatches.push_back(sssBatch);
    }
  }

}  // namespace dxvk
