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
#include "rtx_point_instancer_system.h"
#include "rtx_camera_manager.h"

#include "rtx_cb_types.h"
#include "../../util/util_global_time.h"
#include "rtx_matrix_helpers.h"
#include "rtx_skipping_writer.h"

#include "dxvk_scoped_annotation.h"
#include "rtx_options.h"
#include "rtx_crash_probe.h"

#include "rtx/pass/instance_definitions.h"
#include "rtx/concept/billboard.h"

#include "rtx/pass/common_binding_indices.h"

namespace dxvk {

  namespace tf2 {
    // How much further than normal the engine keeps its static props while the player zooms in. Read by nativePropGatherHook (d3d11_rtx.cpp).
    std::atomic<float> g_propFadeScale { 1.0f };
  }

  // Make this static and not a member of AccelManager to make it safe updating the count from ~PooledBlas()
  static int g_blasCount = 0;

  static Vector3 g_propFadeCamera;   // what RtSurface::fadeDistance is measured from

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
    }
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

  uint64_t AccelManager::bucketCompatKey(const BlasBucket& bucket) {
    BlasBucketKey key;
    key.instanceShaderBindingTableRecordOffset = bucket.instanceShaderBindingTableRecordOffset;
    key.customIndexFlags = bucket.customIndexFlags;
    key.instanceFlags = bucket.instanceFlags;
    key.instanceMask = bucket.instanceMask;
    key.usesUnorderedApproximations = bucket.usesUnorderedApproximations;
    key.isSubsurface = bucket.hasSssInstances;
    key.isChanging = bucket.isChanging;
    key.rigidGroup = bucket.rigidGroup;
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
      geometries[i].geometry.triangles.transformData.deviceAddress = rigidGroup == 0 ? transformDeviceAddress : 0;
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
    // Particle cards are made anew every frame, so they never settle.
    return instance.testCategoryFlags(InstanceCategories::Particle) ||
           instance.surface.objectToWorld != instance.surface.prevObjectToWorld ||
           m_blasRouting.currentFrame - blasEntry.frameLastUpdated < changingFrames;
  }

  // The parts of a ship are separate meshes with one transform. Merged with everything else, their motion refits
  // hundreds of thousands of triangles every frame. Each in a BLAS of its own, they overlap, and rays visit them all.
  void AccelManager::groupRigidMovers() {
    struct Group {
      uint64_t id = UINT64_MAX;  // the oldest member, since the transform changes every frame
      uint64_t triangles = 0;
    };
    std::unordered_map<XXH64_hash_t, Group> groups;
    const auto keyOf = [](const MergePersistMember& member) {
      const VkTransformMatrixKHR& transform = member.inst->getVkInstance().transform;
      return XXH3_64bits(&transform, sizeof(transform));
    };
    for (const MergePersistMember& member : m_persistScratch) {
      if (member.movesRigidly) {
        Group& group = groups[keyOf(member)];
        group.id = std::min(group.id, member.inst->getCacheIdentity() + 1);
        group.triangles += member.blas->modifiedGeometryData.calculatePrimitiveCount();
      }
    }
    if (groups.empty()) {
      return;
    }
    for (MergePersistMember& member : m_persistScratch) {
      if (member.movesRigidly) {
        const Group& group = groups[keyOf(member)];
        if (group.triangles >= m_blasRouting.minPrimsInDynamicBlas) {
          member.rigidGroup = group.id;
          // Its placement is new every frame, so it must not be in the buckets that are kept between frames.
          member.changing = true;
        }
      }
    }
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

    // This only reads, from memory spread over thousands of objects.
    m_routes.resize(instances.size());
    jobs::Counter routed;
    jobs::parallelFor("blas.route", jobs::Priority::CriticalPath, uint32_t(instances.size()), 128u, [&](uint32_t i) {
      const RtInstance& instance = *instances[i];
      m_routes[i] = instance.isHidden() || instance.isMarkedForGC() || instance.getVkInstance().mask == 0 ? Route::Skip
        : requestsOwnBlas(instance, *instance.getBlas()) ? Route::Own : Route::Merge;
    }, routed);
    jobs::flush(routed);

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
    for (size_t at = 0; at < instances.size(); ++at) {
      RtInstance* const instance = instances[at];
      if (m_routes[at] == Route::Skip) {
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
      blasEntry->staticBlasOwnRequested = blasEntry->staticBlasOwnRequested || m_routes[at] == Route::Own;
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

    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blasEntry->modifiedGeometryData.positionBuffer.buffer());
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(blasEntry->modifiedGeometryData.indexBuffer.buffer());

    // TDR-DIAG: log the source buffer info for each BLAS build's geometry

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

    // [Perf.Merge] CPU wall-time sub-split — find where mergeInstancesIntoBlas's
    // time goes (it ranges 17–150ms; the whole 60fps frame budget is 16.6ms).
    auto tMrg = std::chrono::steady_clock::now();
    int64_t mrg_setup = 0, mrg_loop = 0,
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

    for (auto& instances : m_mergedInstances) {
      instances.clear();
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

    // NV-DXVK [perf] 2026-08-08: routing-decision option reads hoisted out of
    // the per-instance loop below -- they were re-read for each of ~15k
    // instances per frame.
    // They now live in m_blasRouting, filled at the top of this function, because
    // requestsOwnBlas reads them for decideStaticBlasRouting too.
    // NV-DXVK [perf] 2026-08-08e: same hoist, one straggler the 2026-08-08
    // pass missed -- this one was still re-read inside the loop for each of
    // ~15k instances per frame (the perfCullInstancesLargerThan block below).
    const float    mrgOptCullLargerThan  = RtxOptions::perfCullInstancesLargerThan();

    g_propFadeCamera = cameraManager.getMainCamera().getPosition();

    markMrg(mrg_setup);
    size_t at = 0;
    for (RtInstance* instance : sortedInstances) {
      const Route route = m_routes[at++];

      if (instance->isHidden()) {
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
            }
          }
        }
      }

      // If the instance has zero mask, do not build BLAS for it: no ray can intersect this instance.
      if (instance->getVkInstance().mask == 0) {
        
        bool needsOpacityMicromap = instance->isViewModelReference() && opacityMicromapManager;
        bool hasBillboards = instance->getBillboardCount() > 0;

        // OMM requests and billboards need a valid surface.
        // Particles on the player model generate valid billboards but their geometric instance mask is set to 0.
        if (needsOpacityMicromap || hasBillboards) {
          const uint32_t slot = acquireSurfaceRun(
            SurfaceSlotTable::instanceRunKey(instance->getCacheIdentity()), 1u, instance, nullptr);
          if (slot != SurfaceSlotTable::kNoSlot) {
            instance->setSurfaceIndex(slot);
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
      // The routes were found before splitLayoutPass was, the only thing in requestsOwnBlas that has changed since.
      const bool ownBlas = blasEntry->splitLayoutPass == m_scenePass ? requestsOwnBlas(*instance, *blasEntry) : route == Route::Own;
      if (staticBlas || ownBlas) {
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
        // Nearly every geometry has one group, which is found without a lookup.
        if (blasEntry->ownBlasPass == m_scenePass && m_uniqueDynamicBlas[blasEntry->ownBlasGroup].geometryFlags == uniqueBlasKey.geometryFlags) {
          m_uniqueDynamicBlas[blasEntry->ownBlasGroup].instances.push_back(instance);
          continue;
        }
        auto uniqueBlasIter = m_uniqueDynamicBlasIndex.find(uniqueBlasKey);
        if (uniqueBlasIter == m_uniqueDynamicBlasIndex.end()) {
          const uint32_t uniqueBlasIdx = m_uniqueDynamicBlasCount++;
          uniqueBlasIter = m_uniqueDynamicBlasIndex.emplace(uniqueBlasKey, uniqueBlasIdx).first;

          if (uniqueBlasIdx == m_uniqueDynamicBlas.size()) {
            m_uniqueDynamicBlas.push_back({});
          }

          m_uniqueDynamicBlas[uniqueBlasIdx].sharesBlasEntry = blasEntry->ownBlasPass == m_scenePass;
          if (blasEntry->ownBlasPass != m_scenePass) {
            blasEntry->ownBlasPass = m_scenePass;
            blasEntry->ownBlasGroup = uniqueBlasIdx;
          }
          m_uniqueDynamicBlas[uniqueBlasIdx].blasEntry = blasEntry;
          m_uniqueDynamicBlas[uniqueBlasIdx].geometryFlags = uniqueBlasKey.geometryFlags;
          // ~29 instances a BLAS on average; size once rather than regrow.
          m_uniqueDynamicBlas[uniqueBlasIdx].instances.reserve(blasEntry->getLinkedInstances().size());
        }

        m_uniqueDynamicBlas[uniqueBlasIter->second].instances.push_back(instance);
      } else {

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
          // A mesh whose shape is settled and that moved a moment ago. The wait keeps a mesh that pauses from changing BLASes.
          constexpr uint32_t kSettleFrames = 60;
          if (instance->surface.objectToWorld != instance->surface.prevObjectToWorld) {
            blasEntry->frameLastMoved = currentFrame;
          }
          const bool movesRigidly = blasEntry->frameLastMoved != kInvalidFrameIndex &&
                                    currentFrame - blasEntry->frameLastMoved < kSettleFrames &&
                                    currentFrame - blasEntry->frameLastUpdated >= kSettleFrames &&
                                    blasEntry->input.getSkinningState().numBones == 0 &&
                                    !instance->isObjectToWorldMirrored() && !mrgWillSplitBb;
          m_persistScratch.push_back(MergePersistMember { instance, blasEntry, mpFp, mpChanging, movesRigidly });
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
    // The first group of every geometry side by side, then the others in order.
    const auto fill = [&](const UniqueBlasInstances& group) {
      if (!group.instances.empty()) {
        fillGeometryInfoFromBlasEntry(*group.blasEntry, *group.instances.back(), opacityMicromapManager);
      }
    };
    jobs::Counter filled;
    jobs::parallelFor("blas.fill", jobs::Priority::CriticalPath, m_uniqueDynamicBlasCount, 64u, [&](uint32_t i) {
      if (!m_uniqueDynamicBlas[i].sharesBlasEntry) {
        fill(m_uniqueDynamicBlas[i]);
      }
    }, filled);
    jobs::flush(filled);
    for (uint32_t i = 0; i < m_uniqueDynamicBlasCount; ++i) {
      if (m_uniqueDynamicBlas[i].sharesBlasEntry) {
        fill(m_uniqueDynamicBlas[i]);
      }
    }
    markMrg(mrg_loopInst);

    // NV-DXVK [GpuScene] slice 8: the merged sequence in a table-order-free
    // order. See the note where the stable partition used to be. cacheIdentity
    // is unique per allocation, so the order is total and the sort need not be
    // stable.
    groupRigidMovers();
    std::sort(m_persistScratch.begin(), m_persistScratch.end(),
      [](const MergePersistMember& a, const MergePersistMember& b) {
        return a.changing != b.changing ? b.changing : a.inst->getCacheIdentity() < b.inst->getCacheIdentity();
      });
    // What stands still comes first, so that its transforms and groups stay where they are whatever the rest does.
    const size_t stillCount = std::partition_point(m_persistScratch.begin(), m_persistScratch.end(),
      [](const MergePersistMember& m) { return !m.changing; }) - m_persistScratch.begin();

    // ================================================================
    // NV-DXVK [Perf.MergeP] 2026-08-08f: PERSISTENT-BUCKET MERGE.
    // The merged population's bucket entries are a pure function of frozen
    // per-instance state: the BLAS-input caches are written once and then
    // held by kUpdateInstance, the vk-instance compat fields are stable,
    // and the transform-slot device address depends only on the member's
    // ordinal and the transform buffer -- both invariant while the sequence
    // is invariant. Legacy behavior re-derived and re-appended all of it
    // (~14k geometry structs into fresh buckets) every frame. Now:
    //   REUSE  -- this frame's sequence of STILL members (inst ptr, blas ptr,
    //             fp) is identical to the captured one AND the epoch (routing
    //             options, OMM active, transform-buffer address) matches:
    //             keep the buckets; per-frame work = push fresh transform
    //             CONTENTS (the addresses baked into the persistent
    //             geometry copies still point at the same slots) + resource
    //             lifetime tracking + resetting the per-frame OMM binding
    //             state (buildBlases re-binds pNext every frame and does
    //             NOT clear a stale one -- a dangling pNext after OMM LRU
    //             eviction is the crash this reset prevents). The members
    //             that change are put into groups of their own every frame.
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
      if (mpReuse && stillCount != m_persistMembers.size()) {
        mpReuse = false;
        ++m_persistWhyCount;
      }
      if (mpReuse) {
        for (size_t i = 0; i < stillCount; ++i) {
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
        for (size_t i = 0; i < stillCount; ++i) {
          instanceTransforms.push_back(m_persistScratch[i].inst->getVkInstance().transform);
          trackBlasBuildResources(ctx, execBarriers, m_persistScratch[i].blas);
        }
        blasBuckets.erase(std::remove_if(blasBuckets.begin(), blasBuckets.end(),
          [](const std::unique_ptr<BlasBucket>& bucket) { return bucket->isChanging; }), blasBuckets.end());
        // Per-frame OMM binding state back to fresh-built shape (see header
        // comment: buildBlases writes pNext but never clears it).
        for (auto& mpB : blasBuckets) {
          mpB->hasOmmInstances = false;
          mpB->boundOmmBuffers.clear();
          for (auto& mpG : mpB->geometries) {
            mpG.geometry.triangles.pNext = nullptr;
          }
        }
      } else {
        ++m_persistRebuildN;
        blasBuckets.clear();
        blasBuckets.reserve(m_persistScratch.size());
        m_persistMembers.assign(m_persistScratch.begin(), m_persistScratch.begin() + stillCount);
        m_persistEpoch = mpEpoch;
        m_persistValid = true;
      }
      m_persistStillN = uint32_t(stillCount);

      const VkDeviceAddress mpBase = m_transformBuffer->getDeviceAddress();
      for (size_t i = mpReuse ? stillCount : 0; i < m_persistScratch.size(); ++i) {
        const MergePersistMember& m = m_persistScratch[i];
        fillGeometryInfoFromBlasEntry(*m.blas, *m.inst, opacityMicromapManager);

        // Calculate the device address for the current instance's transform and write the transform data
        // TODO: only do this for non-identity transforms
        const VkDeviceAddress transformDeviceAddress =
          mpBase + instanceTransforms.size() * sizeof(VkTransformMatrixKHR);
        instanceTransforms.push_back(m.inst->getVkInstance().transform);

        // Try to merge the instance into one of the blasBuckets
        bool merged = false;
        for (auto& bucket : blasBuckets) {
          if (bucket->isChanging == m.changing && bucket->rigidGroup == m.rigidGroup && bucket->tryAddInstance(m.inst, transformDeviceAddress)) {
            merged = true;
            break;
          }
        }
        // The instance couldn't be merged into any bucket - make a new one
        if (!merged) {
          auto newBucket = std::make_unique<BlasBucket>();
          newBucket->isChanging = m.changing;
          if (m.rigidGroup != 0) {
            newBucket->rigidGroup = m.rigidGroup;
            newBucket->placement = m.inst->getVkInstance().transform;
          }
          merged = newBucket->tryAddInstance(m.inst, transformDeviceAddress);
          assert(merged);
          blasBuckets.push_back(std::move(newBucket));
        }

        // Track the lifetime and states of the source geometry buffers
        trackBlasBuildResources(ctx, execBarriers, m.blas);
      }

      // Sampled verify: every 64th reuse frame, derive fresh buckets the
      // legacy way and bit-compare against the persistent state.
      if (mpReuse && RtxOptions::mergePersistentBucketsVerify() && (m_persistReuseN & 63u) == 0u) {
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
            if (vB->isChanging == m.changing && vB->rigidGroup == m.rigidGroup && vB->tryAddInstance(m.inst, vAddr)) { vMerged = true; break; }
          }
          if (!vMerged) {
            auto vNew = std::make_unique<BlasBucket>();
            vNew->isChanging = m.changing;
            if (m.rigidGroup != 0) {
              vNew->rigidGroup = m.rigidGroup;
              vNew->placement = m.inst->getVkInstance().transform;
            }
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
    }
    markMrg(mrg_loop);

    // NV-DXVK [Perf.Merge]: the [TlasCensus] flush above gets its own bucket
    // because it is a pure diagnostic that emits up to 60 str::format calls of
    // ~30 fields each, per frame. "[TlasCensus]" is in the log.cpp filtered-tag
    // list, so those strings were built at full cost and then dropped at emit —
    // the filter saves file I/O, not the formatting CPU. It used to land inside
    // mrg_dynBlas, indistinguishable from real BLAS work; measured at ~385 us
    // once separated. Now gated (with its per-instance accumulation) on
    // rtx.logGeomDiag, so tcFlush reads ~0 unless that option is on.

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
        } else {
          addPointInstancerBlas(rtInstance, selectedBlas);
        }
      }

      ctx->getCommandList()->trackResource<DxvkAccess::Read>(selectedBlas->accelStructure);
      trackBoundOmms(ctx, *selectedBlas);

      // Record this dynamic BLAS so the full-skip cache path can touch it to prevent GC
      m_activeDynamicBlases.push_back(selectedBlas);

      // Track the lifetime and states of the source geometry buffers. Only a build reads them here; for the shaders
      // SceneManager's buffer table keeps them.
      if (build || update) {
        trackBlasBuildResources(ctx, execBarriers, blasEntry);
      }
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
        double(mrg_setup + mrg_tail) / 1000.0);

      Logger::warn(str::format("[Perf.Merge] frame=", m_device->getCurrentFrameId(),
        " setup=", mrg_setup,
        "{alloc=", mrg_suAlloc, " slots=", mrg_suSlots, " omm=", mrg_suOmm, "}",
        " loopInst=", mrg_loopInst, " loop=", mrg_loop,
        " dynBlas=", mrg_dynBlas, " tail=", mrg_tail, " buildBlases=", mrg_buildBlases,
        " inst=", instances.size(), " uniqueBlas=", m_uniqueDynamicBlasCount,
        " buckets=", blasBuckets.size(),
        " bBuild=", mrgN_build, " bUpdate=", mrgN_update, " bReuse=", mrgN_reuse,
        // [Perf.MergeP]: cumulative persistent-bucket health. mpReuse should
        // dominate mpRebuild at steady state; why{n,seq,ep} attribute the
        // rebuilds (membership count / sequence-or-fp / epoch-options);
        // vFAIL must stay 0.
        " mpReuse=", m_persistReuseN, " mpRebuild=", m_persistRebuildN, " still=", m_persistStillN,
        " why{n=", m_persistWhyCount, " seq=", m_persistWhySeq, " ep=", m_persistWhyEpoch, "}",
        " v=", m_persistVerifyN, "/FAIL=", m_persistVerifyFailN,
        " uncompactedMB=", (m_uncompactedBlasBytes >> 20)));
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

    // Get the instance's flags and apply the objectToWorldMirrored flag.
    if (instance->isObjectToWorldMirrored()) {
      blasInstance.flags ^= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
    }

    if (instance->usesUnorderedApproximations() && RtxOptions::enableSeparateUnorderedApproximations()) {
      m_mergedInstances[Tlas::Unordered].push_back(blasInstance);
    } else {
      m_mergedInstances[Tlas::Opaque].push_back(blasInstance);
      if (instance->isSubsurface()) {
        m_mergedInstances[Tlas::SSS].push_back(blasInstance);
      }
    }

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
      buildInfo.flags = bucket->rigidGroup == 0
        ? accelerationStructureBuildQualityFlags()
        : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | additionalAccelerationStructureFlags();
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
      if (bucket->rigidGroup == 0 && !bucket->hasOmmInstances && updateLayoutCompatible && !selectedBlas->hasOmmAttachments &&
          selectedBlas->topologyHash == newTopologyHash) {
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      }

      assert(selectedBlas);
      const bool sameTopology = selectedBlas->topologyHash == newTopologyHash;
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
          if (bucket->rigidGroup == 0) {
            hashData.transform = inst->getVkInstance().transform;
          }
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

      const bool sameContent = sameTopology && newContentHash != kEmptyHash &&
                               selectedBlas->contentHash == newContentHash &&
                               selectedBlas->primitiveCounts == bucket->primitiveCounts;
      // A BLAS with micromaps or of a rigid group is never updated, but one that already holds these triangles with these micromaps can be kept.
      const auto holdsTheseMicromaps = [&]() {
        const VkAccelerationStructureBuildGeometryInfoKHR& held = selectedBlas->buildInfo;
        if (bucket->hasOmmInstances != selectedBlas->hasOmmAttachments || held.flags != buildInfo.flags ||
            held.pGeometries == nullptr || held.geometryCount != buildInfo.geometryCount ||
            selectedBlas->getBoundOmms() != bucket->boundOmmBuffers) {
          return false;
        }
        for (uint32_t i = 0; i < buildInfo.geometryCount; ++i) {
          if (held.pGeometries[i].flags != buildInfo.pGeometries[i].flags) {
            return false;
          }
        }
        return true;
      };
      const bool canSkipBuild = buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
        ? selectedBlas->contentHash == newContentHash && newContentHash != kEmptyHash
        : sameContent && holdsTheseMicromaps();
      selectedBlas->contentHash = newContentHash;
      if (canSkipBuild) {
        ++m_mergedBlasStats.skip;
      } else if (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
        ++m_mergedBlasStats.update;
      } else {
        ++m_mergedBlasStats.build;

        // Measures how much of the full build work repeats what the BLAS already holds.
        uint64_t triangles = 0;
        for (const uint32_t count : bucket->primitiveCounts) {
          triangles += count;
        }
        m_mergedBlasStats.buildTris += triangles;
        if (bucket->hasOmmInstances) {
          ++m_mergedBlasStats.ommBuild;
          if (sameContent && selectedBlas->hasOmmAttachments) {
            if (selectedBlas->getBoundOmms() == bucket->boundOmmBuffers) {
              ++m_mergedBlasStats.ommSame;
              m_mergedBlasStats.ommSameTris += triangles;
            } else {
              ++m_mergedBlasStats.ommRebound;
            }
          }
        }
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

      // Append an instance of this merged BLAS to the merged instance list
      VkAccelerationStructureInstanceKHR instance {};
      instance.accelerationStructureReference = selectedBlas->accelerationStructureReference;
      instance.flags = bucket->instanceFlags;
      instance.instanceShaderBindingTableRecordOffset = bucket->instanceShaderBindingTableRecordOffset;
      instance.mask = bucket->instanceMask;
      instance.instanceCustomIndex =
        (bucket->customIndexFlags & ~uint32_t(CUSTOM_INDEX_SURFACE_MASK)) |
        (bucket->reorderedSurfacesOffset & uint32_t(CUSTOM_INDEX_SURFACE_MASK));
      instance.transform = bucket->placement;

      if (bucket->usesUnorderedApproximations && RtxOptions::enableSeparateUnorderedApproximations()) {
        m_mergedInstances[Tlas::Unordered].push_back(instance);
      } else {
        m_mergedInstances[Tlas::Opaque].push_back(instance);
        if (bucket->hasSssInstances) {
          m_mergedInstances[Tlas::SSS].push_back(instance);
        }
      }

    }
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
    // Timestamps are unconditional (9 steady_clock::now() at ~41 ns is ~0.4 us
    // against a ~5 ms stage) so the gate can be flipped at runtime with no
    // rebuild, matching [Perf.PrepScene]. Emitted on the same gate and the same
    // frame throttle as [Perf.PrepScene] so the two lines are directly
    // cross-readable: the buckets below must sum to that line's `accel`.
    auto tAcc = std::chrono::steady_clock::now();
    int64_t acc_isect = 0, acc_billboard = 0, acc_size = 0, acc_alloc = 0,
            acc_upload = 0, acc_tail = 0;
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

      uint32_t element = 0;
      for (int t = 0; t < Tlas::Count; ++t) {
        const std::vector<VkAccelerationStructureInstanceKHR>& insts = m_mergedInstances[t];
        std::vector<uint32_t>& sig = m_tlasInstSig[t];
        bool same = sig.size() == insts.size()
                 && m_tlasPiSlotsLast[t] == m_pointInstancerSlotsPerType[t];
        sig.resize(insts.size());
        for (uint32_t i = 0; i < uint32_t(insts.size()); ++i) {
          const VkAccelerationStructureInstanceKHR& vi = insts[i];
          std::memcpy(m_instanceDelta.scratch(), &vi, sizeof(vi));
          m_instanceDelta.commit(element++);
          const uint32_t s = (uint32_t(vi.flags) << 1) | (vi.accelerationStructureReference != 0ull ? 1u : 0u);
          same = same && sig[i] == s;
          sig[i] = s;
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

    }
    markAcc(acc_upload);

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
    // `instances` is here so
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
        " tail=", acc_tail,
        " | instances=", mergedTotal));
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
    for (auto& batch : m_pointInstancerBatches) {
      batch.instanceBufferByteOffset = static_cast<uint32_t>(
        typeBaseOffset[batch.tlasType]
        + m_mergedInstances[batch.tlasType].size() * sizeof(VkAccelerationStructureInstanceKHR)
        + batch.firstIndexInType * sizeof(VkAccelerationStructureInstanceKHR));

      // Match the CPU template even when a cached batch outlives its transform history
      if (const RtInstance* templateOwner = m_reorderedSurfaces[batch.baseSurfaceIndex]) {
        batch.prevObjectToWorld = templateOwner->surface.prevObjectToWorld;
      }
    }

    // Dispatch the GPU culling compute shader via PointInstancerSystem
    RtxPointInstancerSystem& system = m_device->getCommon()->metaPointInstancerSystem();
    const Vector3 cameraPos = cameraManager.getMainCamera().getPosition();

    // NV-DXVK [PIWrite]: hand the culling pass the shared coverage buffer so it
    // can record, per surfaceIndex, what it wrote into each TLAS instance entry.
    // Same buffer and same index space [ResolveCensus] uses, so the two halves
    // land on one log line per VS per frame with no correlation step.
    system.dispatchCulling(ctx, m_vkInstanceBuffer, m_surfaceBuffer, m_pointInstancerBatches, cameraPos,
                           m_device->getCommon()->getResources().getRaytracingOutput().m_surfaceCoverageBuffer);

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
    // What packing found. Every group of slots has its own, and the groups are packed side by side.
    struct alignas(64) Tally {
      uint32_t staleSurfaces = 0, maxBufferIndex = 0, oobIndices = 0, deadIndices = 0, liveSurfaces = 0, maxPreviousSurfaceIndex = 0;
      uint32_t predicted = 0, skipped = 0, stored = 0;
      std::vector<uint32_t> changed;   // slots to upload
      std::vector<uint32_t> later;     // slots that have to be packed one after the other
    };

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
    //   - an owner not stamped since the frame BEFORE the pack: one stamped in
    //     the same frame may have been written after it. Every lifecycle path that
    //     updates an instance stamps it, because garbageCollection reaps anything
    //     that is not stamped: processDrawCallState, preserveInstance,
    //     ResidentScene::touch, the portal and view-model clones.
    //   - or an owner that is held, and was at the pack. It reads as stamped in
    //     every frame, but whoever holds it lets go before it changes.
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
    auto observeRefs = [&](const auto& indices, Tally& tally) {
        auto& [staleSurfaces, maxBufferIndex, oobIndices, deadIndices, liveSurfaces, maxPreviousSurfaceIndex, predicted, skipped, stored, changed, later] = tally;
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
    const auto packSlot = [&](uint32_t i, Tally& tally, bool sideBySide) {
      RtInstance* const currentInstancePtr = m_reorderedSurfaces[i];
      if (currentInstancePtr == nullptr) {
        return;  // a hole: no run owns it and nothing references it
      }
      // Eyes are numbered in slot order, an index offset is added to the instance itself for a moment, and a score is
      // logged: all of those one after the other.
      if (sideBySide && (scoring || currentInstancePtr->surface.eyeParams || m_reorderedSurfacesFirstIndexOffset[i] != 0u)) {
        tally.later.push_back(i);
        return;
      }
      ++tally.liveSurfaces;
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
            && (currentInstance.isHeld() ? in.packedHeld : currentInstance.getFrameLastUpdated() < in.packedFrame)
            && in.blas == blas
            && in.blasGen == blas->surfaceInputGen;
        if (unchanged) {
          ++tally.predicted;
        }

        if (unchanged && skipArmed) {
          ++tally.skipped;
          observeRefs(in.bufRefs, tally);
        } else {
          // Zeroed, because writeGPUPadding skips its bytes in a release build.
          alignas(16) uint8_t row[kSurfaceGPUSize] = {};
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
          if (!sideBySide) {
            currentSurface.firstIndex += m_reorderedSurfacesFirstIndexOffset[i];
          }
          // The material table is laid out per surface, so the material index equals the surface index
          currentSurface.writeGPUData(row, dataOffset, i, timeUs, i, eyeDataIndex);
          if (!sideBySide) {
            currentSurface.firstIndex -= m_reorderedSurfacesFirstIndexOffset[i];
          }
          assert(dataOffset == kSurfaceGPUSize);

          // Surface::skipsBackFace (data13.z bit 28): a blended surface whose back the game never draws.
          // Shadow rays do not cull, so without it they count both faces of a pane. It is written here
          // because the culling lives on the instance, not on RtSurface.
          if (!currentSurface.alphaState.isBlendingDisabled && !currentSurface.alphaState.isFullyOpaque &&
              (currentInstance.getVkInstance().flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR) == 0) {
            constexpr size_t kTextureFlagsOffset = 13 * 16 + 8;
            uint32_t textureFlags;
            std::memcpy(&textureFlags, row + kTextureFlagsOffset, sizeof(textureFlags));
            textureFlags |= 1u << 28;
            std::memcpy(row + kTextureFlagsOffset, &textureFlags, sizeof(textureFlags));
          }

          // THE SCORE. `unchanged` implies the mirror vouched for this slot, so
          // comparing against it before commit overwrites it is exact.
          if (unchanged && scoring) {
            const uint8_t* was = m_surfaceDelta.mirrorAt(i);
            const uint8_t* now = row;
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
                  " [slot=", i, " held=", (currentInstance.isHeld() ? 1 : 0), " buffers=", in.bufRefs[0], ",", in.bufRefs[1], ",", in.bufRefs[2], ",", in.bufRefs[3], "->",
                  currentSurface.positionBufferIndex, ",", currentSurface.previousPositionBufferIndex, ",", currentSurface.normalBufferIndex, ",", currentSurface.texcoordBufferIndex,
                  " rows=0x", std::hex, rows,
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
          ++tally.stored;
          if (m_surfaceDelta.store(i, row, isPiRun)) {
            tally.changed.push_back(i);
          }

          const RtSurface& s = currentSurface;
          in.ownerIdent       = currentInstance.getCacheIdentity();
          in.blas             = blas;
          in.blasGen          = (blas != nullptr) ? blas->surfaceInputGen : 0u;
          in.firstIndexOffset = m_reorderedSurfacesFirstIndexOffset[i];
          in.packedFrame      = frameId;
          in.packedHeld       = currentInstance.isHeld();
          in.bufRefs = {
            s.positionBufferIndex, s.previousPositionBufferIndex, s.normalBufferIndex,
            s.texcoordBufferIndex, s.color0BufferIndex, s.indexBufferIndex,
            static_cast<uint32_t>(s.vguiFontBoundsBufferIndex),
            static_cast<uint32_t>(s.vguiImgBoundsBufferIndex),
            static_cast<uint32_t>(s.vguiStylesBufferIndex),
            s.texcoordBoundsBufferIndex,
            static_cast<uint32_t>(s.particlePickingBufferIndex),
          };
          observeRefs(in.bufRefs, tally);
        }
      }

      // Find the size of the surface mapping buffer
      // Skip SURFACE_INDEX_INVALID (new instances with no previous-frame data) to avoid
      // oversizing the mapping vector
      const uint32_t prevIdx = currentInstance.getPreviousSurfaceIndex();
      if (prevIdx != SURFACE_INDEX_INVALID) {
        tally.maxPreviousSurfaceIndex = std::max(tally.maxPreviousSurfaceIndex, prevIdx);
      }
    };

    constexpr uint32_t kGroup = 256u;
    std::vector<Tally> tallies((slotCount + kGroup - 1u) / kGroup + 1u);   // the last one: slots packed one after the other
    {
      jobs::Counter packed;
      jobs::parallelFor("surfaces.pack", jobs::Priority::CriticalPath, uint32_t(tallies.size() - 1u), 1u, [&](uint32_t group) {
        for (uint32_t i = group * kGroup, end = std::min(slotCount, i + kGroup); i < end; ++i) {
          packSlot(i, tallies[group], true);
        }
      }, packed);
      jobs::flush(packed);
    }
    for (size_t group = 0; group + 1u < tallies.size(); ++group) {
      for (const uint32_t i : tallies[group].later) {
        packSlot(i, tallies.back(), false);
      }
    }
    uint32_t staleSurfaces = 0, maxBufferIndex = 0, oobIndices = 0, deadIndices = 0, liveSurfaces = 0;
    for (const Tally& tally : tallies) {
      staleSurfaces += tally.staleSurfaces;
      maxBufferIndex = std::max(maxBufferIndex, tally.maxBufferIndex);
      oobIndices += tally.oobIndices;
      deadIndices += tally.deadIndices;
      liveSurfaces += tally.liveSurfaces;
      maxPreviousSurfaceIndex = std::max(maxPreviousSurfaceIndex, tally.maxPreviousSurfaceIndex);
      m_surfPack.predicted += tally.predicted;
      m_surfPack.skipped += tally.skipped;
      m_surfaceDelta.addStored(tally.stored, tally.skipped, tally.changed);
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
    int64_t bb_upload = 0, bb_omm = 0, bb_createBufs = 0,
            bb_scratch = 0, bb_build = 0;
    auto markBb = [&tBb](int64_t& sink) {
      const auto now = std::chrono::steady_clock::now();
      sink = std::chrono::duration_cast<std::chrono::microseconds>(now - tBb).count();
      tBb = now;
    };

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
        " omm=", bb_omm,
        " createBufs=", bb_createBufs, " scratch=", bb_scratch, " build=", bb_build,
        " buckets=", blasBuckets.size(), " toBuild=", blasToBuild.size()));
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
    instancesVk.data.deviceAddress = m_vkInstanceBuffer->getDeviceAddress();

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

    // This RtInstance is a PointInstancer — GPU-driven culling path.
    // Reserve N surface slots (one per instance) so each gets its own
    // surface/material ID in customInstanceIndex.  Only the first slot is
    // fully populated on the CPU; the GPU culling shader copies the template
    // surface data and patches per-instance transforms for the rest.
    const auto& transforms = rtInstance->surface.instancesToObject;
    uint32_t instanceCount = static_cast<uint32_t>(transforms->size());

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
    XXH64_hash_t piBatchKey = 0;
    {
      const XXH64_hash_t piGeoHash =
        blasEntry->input.getGeometryData().getHashForRule<rules::FullGeometryHash>();
      piBatchKey = piGeoHash;
      for (uint32_t pi = 0; pi < instanceCount; ++pi) {
        // Sum (not concatenate) so the key is independent of instance order;
        // sum (not XOR) so repeated identical transforms within a batch do
        // not cancel out.
        const XXH64_hash_t xh = XXH64(&(*transforms)[pi], sizeof(Matrix4), 0x9E3779B97F4A7C15ull);
        piBatchKey += xh;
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
    // NV-DXVK [SpawnGeomDiag.PIBatchInventory]: source fingerprint —
    // the prim/vertex counts the batch was BUILT FROM. The dispatch
    // path compares these against the live BLAS at batch.blasReference
    // to flag mismatches (e.g. blasReference resolves to a 16-prim BLAS
    // when the source had 1700+ prims → the BLAS handle drifted).
    batch.debugVsHash = static_cast<uint64_t>(blasEntry->input.getTransformData().vertexShaderHash);
    batch.debugSourcePrimCount = blasEntry->buildRanges.empty() ? 0u
      : blasEntry->buildRanges[0].primitiveCount;
    batch.debugSourceVertexCount = blasEntry->modifiedGeometryData.vertexCount;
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
