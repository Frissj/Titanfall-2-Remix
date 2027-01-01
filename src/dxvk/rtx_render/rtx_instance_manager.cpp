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
#include <algorithm>
#include <assert.h>
#include <atomic>
#include <cstring>
#include <mutex>
#include <vector>
#include <unordered_set>
#include <unordered_map>
#include <algorithm>
// NV-DXVK [Perf.Report]: [Perf.SceneObj]'s four estMsPerFrame values feed the
// dxvk-cs half of the assembled breakdown.
#include "rtx_live_state.h"
#include "rtx_perf_report.h"
#include <chrono>
#include <map>

#include "rtx_context.h"
#include "rtx_scene_manager.h"
#include "rtx_asset_replacer.h"
#include "rtx_instance_manager.h"
#include "rtx_draw_call_cache.h"
#include "rtx_alpha_blend_dissolve.h"
#include "rtx_camera_manager.h"
#include "rtx_options.h"
// NV-DXVK [VsColor][perf]: for DebugView::debugViewIdx() and
// DEBUG_VIEW_VERTEX_SHADER_ID, used by vsDebugIdIsConsumed() below.
#include "rtx_debug_view.h"
#include "rtx_materials.h"
#include "rtx_ray_portal_manager.h"
#include "rtx_terrain_baker.h"

#include "rtx_cb_types.h"
#include "../../util/util_global_time.h"
#include "rtx_matrix_helpers.h"
#include "rtx_uv_distortion.h"
#include "dxvk_scoped_annotation.h"

#include "rtx/pass/common_binding_indices.h"
#include "rtx/concept/surface_material/surface_material_hitgroup.h"
#include "rtx/pass/instance_definitions.h"

namespace dxvk {

  namespace {
    std::atomic<uint64_t> s_nextRtInstanceCacheIdentity { 1 };

    uint64_t nextRtInstanceCacheIdentity() {
      return s_nextRtInstanceCacheIdentity.fetch_add(1, std::memory_order_relaxed);
    }

#ifndef NDEBUG
    constexpr int kDestroyedRtInstanceMemoryPattern = 0xDD;
#endif
  }
  
  // NV-DXVK [Phase2b]: the sharded-instance-phase context — see the declaration
  // comment in rtx_instance_manager.h and PHASE2B_IMPLEMENTATION_SPEC.md.
  thread_local ShardedInstancePhase t_shardPhase;

  // Forward decl for the engine-hook main-cam capture counter (defined in
  // rtx_camera_manager.cpp at dxvk::tf2 scope). Used as a gameplay-active
  // gate for the PropCensus probe so thread-local accumulators don't fill
  // with menu-phase noise.
  namespace tf2 {
    extern std::atomic<uint32_t> g_engineHookCaptureCount;

    extern std::atomic<bool> g_engineCullingOff;

  }

  // NV-DXVK [VsColor]: session-stable vertex-shader -> small-id table backing
  // RtSurface::vsDebugId and DEBUG_VIEW_VERTEX_SHADER_ID.
  //
  // Why session-stable rather than per-frame: the whole point is to watch one
  // object over time, so its colour must not move between frames. A per-frame
  // renumbering would repaint the scene every frame and be exactly as useless
  // as surfaceIndex is for cross-frame attribution.
  //
  // COST -- the note here used to read "one hash lookup per draw ... being
  // complete is already cheap". CORRECTED 2026-08-06: it is not per draw, it is
  // PER INSTANCE. The only caller is updateInstance, which [Perf.UpdInst]
  // measures at instPerFrame=16,209 against ~1,110 draws -- 14.6x the assumed
  // rate. And it is not a bare hash lookup: it takes a std::mutex and does a map
  // insert-or-find, every instance, every frame, forever.
  //
  // (Third time this exact error has appeared: rtx.perfSceneObjSplit was budgeted
  // per draw and billed per instance at 11x, and rtx.perfNonOpaqueCensus said
  // "once per second" while accumulating per instance. Anything reached from
  // updateInstance or processSceneObject is per INSTANCE. Count it that way.)
  //
  // Ids start at 1; 0 is reserved for "unassigned" and paints black -- which is
  // what vsDebugIdIsConsumed() below relies on to skip the work entirely.
  static uint16_t acquireVsDebugId(XXH64_hash_t vsHash) {
    if (vsHash == 0) {
      return 0;
    }

    static std::mutex sVsIdMu;
    static std::unordered_map<XXH64_hash_t, uint16_t> sVsIds;
    static uint16_t sNextVsId = 1;

    uint16_t assigned = 0;
    bool isNew = false;
    {
      std::lock_guard<std::mutex> g(sVsIdMu);
      // try_emplace, not emplace: emplace is specified to construct the
      // value_type before it can know whether the key is already present, so on
      // the steady-state path -- which is every call after the first few frames,
      // since this table stops growing at ~31 entries -- it can build and then
      // discard a node. try_emplace constructs nothing on a hit.
      auto [it, inserted] = sVsIds.try_emplace(vsHash, sNextVsId);
      if (inserted) {
        // The colour lattice holds 124 usable codes (see vsDebugIdToColor).
        // Saturate rather than wrap: a run that somehow exceeds it degrades
        // into "everything past 124 shares id 124" instead of silently
        // aliasing onto an already-legended colour, which would make the
        // legend quietly wrong rather than obviously incomplete.
        if (sNextVsId < 124) {
          ++sNextVsId;
        }
        isNew = true;
      }
      assigned = it->second;
    }

    if (isNew) {
      // Reproduce vsDebugIdToColor() from geometry_resolver.slangh exactly.
      // The 5-level lattice quantises to these values on both sides, so the
      // logged RGB is literally what the shader paints -- and, unlike the hue
      // sweep this replaced, a channel misread by up to ~30 still decodes to
      // the right id.
      static constexpr uint32_t kLevels[5] = { 0u, 64u, 128u, 191u, 255u };
      const uint32_t r = kLevels[assigned % 5];
      const uint32_t g = kLevels[(assigned / 5) % 5];
      const uint32_t b = kLevels[(assigned / 25) % 5];

      Logger::info(str::format(
        "[VsColor] id=", assigned,
        " vs=0x", std::hex, static_cast<uint64_t>(vsHash), std::dec,
        " rgb=(", r, ",", g, ",", b, ")",
        " — DEBUG_VIEW_VERTEX_SHADER_ID (861) paints this VS this colour;"
        " decode a screenshot by rounding each channel to {0,64,128,191,255}"
        " -> levels, then id = lr + 5*lg + 25*lb"));
    }

    return assigned;
  }

  // NV-DXVK [VsColor][perf]: is anything actually going to READ vsDebugId?
  //
  // It is a pure diagnostic value and it has exactly two consumers, both
  // switchable and both off in normal play:
  //   1. geometry_resolver.slangh, the DEBUG_VIEW_VERTEX_SHADER_ID case
  //      (rtx.debugView.debugViewIdx == 861), which paints the VS id as a colour.
  //   2. identExpectedOf() in rtx_context.cpp plus geometry_resolver.slangh's
  //      COVERAGE_OBS_IDENT_REGION packing, both reached only from
  //      dispatchTlasProbe, which early-returns unless rtx.logResolveCensus.
  // Nothing functional reads it. It rides in flags0 bits 5..15, and both the
  // C++ and slang sides already define 0 as "unassigned" (the shader paints
  // black for vsId == 0), so leaving it 0 is a defined state, not corruption.
  //
  // WHY THIS GATE EXISTS: acquireVsDebugId takes a mutex and does a map lookup,
  // and updateInstance calls it once per INSTANCE -- 16,209 times per frame by
  // [Perf.UpdInst]. That is a measurable slice of the `surf` stage spent
  // producing a number that, with both switches off, no code path ever reads.
  //
  // WHEN A SWITCH IS FLIPPED ON, ids repopulate on the next update rather than
  // instantly; [Perf.UpdInst] reports first=99%, so that is one frame.
  //
  // IF YOU ADD A THIRD CONSUMER OF vsDebugId, ADD IT HERE IN THE SAME COMMIT --
  // otherwise it will silently read 0 and you will be debugging the wrong thing.
  static bool vsDebugIdIsConsumed() {
    return DebugView::debugViewIdx() == DEBUG_VIEW_VERTEX_SHADER_ID
        || RtxOptions::logResolveCensus();
  }

  // NV-DXVK [VanishEdge]: Main-camera pose stashed by [CullCmp] (rtx_camera_manager.cpp),
  // read by the ship-vanish edge detector below.

  // NV-DXVK [MatchEligible] 2026-08-25: THE SCENE'S DEFINITION OF "THIS INSTANCE
  // IS A VALID MATCH FOR THIS DRAW", in one place, applied by every stage.
  //
  // WHY IT EXISTS. findSimilarInstance has three stages and until now only ONE
  // of them applied these clauses. getNearestData took them as a filter lambda;
  // getDataAtTransform -- which serves both the exact stage and the fanout
  // HISTORY stage -- takes no filter at all and returns whatever sits in the
  // hash slot. So whether a match was allowed depended on which stage happened
  // to find it, and the history stage, which is also the only stage that can
  // reach past uniqueObjectDistance, was the permissive one.
  //
  // WHAT THAT ADMITTED, measured on [PrevFarHit] over 1,792 frames with the
  // camera stationary (confirmed by the user, not inferred):
  //   * 13 of 73 steady-state far hits resolved onto an instance with a
  //     DIFFERENT MATERIAL. A prop does not change material by moving. The
  //     nearest stage rejects exactly this and the history stage did not.
  //   * every one of those 73 had the history's X-axis rotated away from the
  //     current one -- never below 10 degrees, mean 56, up to 137 -- while also
  //     1,000 to 6,000 units away. No prop rotates 56 degrees and travels
  //     thousands of units in one frame, so these are wrong-object matches, not
  //     fast movers.
  //
  // The clauses themselves are unchanged and are NOT new policy: they are the
  // three the nearest stage has always applied. This only stops one stage from
  // being exempt from them. Two verbatim copies already existed -- the filter
  // lambda and debugClosestPassingDistSqr's -- carrying a comment warning that
  // they must not drift; adding a third copy at the history stage would have
  // made that worse, so all of them now call this.
  static bool instanceIsEligibleMatch(const RtInstance* instance,
                                      const MaterialData& material,
                                      uint32_t currentFrameIdx) {
    return instance->getFrameLastUpdated() != currentFrameIdx
        && instance->getMaterialHash() == material.getHash()
        && !instance->getPrimInstanceOwner().isSubPrim();
  }

  // How far (squared) an object may have moved since the last frame and still be the same one. rtx.uniqueObjectDistance is in
  // the object's own units: the 3D skybox is drawn 1000 times its size, and in sp_s2s it passes by at 1,000 to 2,200 units a
  // frame. Held to 300, every piece of it was a new object in every frame, and the last 16 of each stayed in the scene.
  static float sameObjectReachSqr(const Matrix4& objectToWorld) {
    return RtxOptions::getUniqueObjectDistanceSqr() * std::max(1.0f, lengthSqr(objectToWorld[0].xyz()));
  }

  // Returns true when a transform has no projective part, so its upper 3x3 maps every direction the same way.
  static bool isOrdinaryTransform(const Matrix4d& m) {
    auto isCloseTo = [](auto a, auto b) {
      return std::abs(a - b) < 0.001;
    };
    return isCloseTo(m[0][3], 0.0)
      && isCloseTo(m[1][3], 0.0)
      && isCloseTo(m[2][3], 0.0)
      && isCloseTo(m[3][3], 1.0);
  }

  static bool isMirrorTransform(const Matrix4& m) {
    // Note: Identify if the winding is inverted by checking if the z axis is ever flipped relative to what it's expected to be for clockwise vertices in a lefthanded space
    // (x cross y) through the series of transformations
    Vector3 x(m[0].data), y(m[1].data), z(m[2].data);
    return dot(cross(x, y), z) < 0;
  }

  static uint32_t determineInstanceFlags(const DrawCallState& drawCall, const RtSurface& surface) {
    // [SpawnGeomDiag] TF2 floor backface fix:
    // Empirically, on this dxvk-remix-DX11 branch, BLAS source vertex
    // ordering for D3D11 draws is opposite Vulkan ray tracing's default
    // front-face interpretation. With CULL_BACK active, every BSP world
    // surface (floor, walls, props) was being culled by primary rays.
    //
    // Forcing TRIANGLE_FACING_CULL_DISABLE_BIT_KHR on merged-bucket TLAS
    // instances made geometry appear (both sides hit). Forcing
    // TRIANGLE_FLIP_FACING_BIT_KHR (so CCW = front) made geometry render
    // correctly in CULL_BACK. Both confirm BLAS winding interpretation needs
    // inversion vs the OLD `drawClockwise == worldToProjectionMirrored` rule.
    //
    // Old rule's failure mode: TF2 main camera's projection determinant was
    // positive (mirror=0). drawClockwise=1, mirror=0 -> 1==0 false -> no
    // FLIP. So under the main camera, BSP draws were never flipped. Floor
    // invisible. The condition must be inverted: FLIP when drawClockwise
    // disagrees with the (post-instance-transform) winding parity.
    //
    // Switching the mirror basis to objectToWorld didn't help in isolation
    // (BSP o2w is identity). What works is the inverse comparison: FLIP when
    // `drawClockwise != objectToWorldMirrored`. For TF2 BSP main camera
    // (drawClockwise=1, o2wMirror=0): 1 != 0 -> FLIP. Floor renders.
    // For mirrored instances (drawClockwise=1, o2wMirror=1): 1 != 1 -> no
    // FLIP, which is correct because the negative-scale o2w has already
    // reversed the apparent winding.
    //
    // NV-DXVK [fanout split]: read the winding basis off the SURFACE, not the
    // draw call. updateInstance has already written surface.objectToWorld from
    // the draw's transform by the time this runs, so for every ordinary draw the
    // two are the same matrix and this is a no-op. For a split fanout placement
    // they are NOT: the draw carries the batch's identity matrix while the
    // surface carries drawO2W * instancesToObject[i].
    //
    // DO NOT read this as "the split changes backface culling". It cannot: the
    // parity computed here enters the flag as (drawClockwise != basis), and
    // addBlas / addPointInstancerBlas then XOR FLIP_FACING again for a mirrored
    // instance, so the parity cancels and the rendered flag is drawClockwise
    // (^ the projection parity under tf2StableBackfaceCull) either way. The only
    // consumer that sees it uncancelled is RtInstance::isFrontFaceFlipped, which
    // feeds the USD game capturer. This reads the surface so that value describes
    // the prop rather than the batch; the [FanoutSplit] mir= counter reports how
    // many placements it differs for (mir=0 => literally identical behaviour).
    const Matrix4& objectToWorld = surface.objectToWorld;
    const bool objectToWorldMirrored = isMirrorTransform(objectToWorld);

    // Note: Vulkan ray tracing defaults to defining the front face based on clockwise vertex order when viewed from a left-handed coordinate system. The front face
    // should therefore be flipped if a counterclockwise ordering is used in this normal case, or the inverse logic if the BLAS instance transform inverts winding.
    // See: https://www.khronos.org/registry/vulkan/specs/1.1-khr-extensions/html/chap33.html#ray-traversal-culling-face
    const bool drawClockwise = drawCall.getGeometryData().frontFace == VkFrontFace::VK_FRONT_FACE_CLOCKWISE;

    uint32_t flags = 0;

    // NV-DXVK [tf2StableBackfaceCull]: by default the winding basis is the
    // objectToWorld mirror parity alone. That is unstable for sub-view
    // billboard/skinned cards whose o2w determinant sign flips as they reorient
    // (toggling which face is culled → a dark back face leaks in). When the
    // option is on, use the NET object->projection winding parity instead,
    // which is what the raster game culls on and is stable. det(o2w*w2p) sign
    // == det(o2w) XOR det(w2p), so this is identical to the current rule when
    // the projection is non-mirrored (w2pMirror=0) — all normal main-camera
    // geometry is unchanged; only mirrored/sub-view projections differ.
    bool windingMirrorBasis = objectToWorldMirrored;
    if (RtxOptions::tf2StableBackfaceCull()) {
      const Matrix4 worldToProjection =
        drawCall.getTransformData().viewToProjection * drawCall.getTransformData().worldToView;
      windingMirrorBasis = objectToWorldMirrored != isMirrorTransform(worldToProjection);
    }

    // Note: Flip front face by setting the front face to counterclockwise, which is the opposite of Vulkan ray tracing's clockwise default.
    if (drawClockwise != windingMirrorBasis)
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;

    if (!RtxOptions::enableCulling())
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;

    if (drawCall.testCategoryFlags(InstanceCategories::HairCards)) {
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }


    // This check can be overridden by replacement assets.
    if (drawCall.getMaterialData().blendMode.enableBlending && !surface.alphaState.isDecal && !drawCall.getGeometryData().forceCullBit)
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;

    // Disable culling for baked terrain instances when the option is enabled
    // Terrain with back face culling enabled may flicker in some circumstances.
    // Forcing the geometry to be double-sided fixes the flicker, but may be undesireable in some games.
    if (TerrainBaker::disableBackFaceCulling() && drawCall.testCategoryFlags(InstanceCategories::Terrain)) {
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }

    // NV-DXVK [sub-view skybox cull]: 3D-skybox geometry reprojected by
    // SetSkyCategoryFromCb2 is tagged IgnoreAntiCulling. It passes through a
    // 90-degree per-instance rotation + scale-1000 reproject, but the
    // FLIP_FACING decision above is computed from objectToWorld alone and
    // does not model the per-instance transform or the reproject — so opaque
    // (blend=0, cullMode=BACK) skybox mountains end up with inverted winding
    // and get fully backface-culled (invisible). Force them double-sided: a
    // skybox backdrop being double-sided is standard and harmless, and it
    // sidesteps the winding ambiguity entirely.
    if (drawCall.testCategoryFlags(InstanceCategories::IgnoreAntiCulling)) {
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }

    // NV-DXVK [flipSubViewSkyboxNormals]: the sub-view reproject submits 3D-skybox
    // geometry with INVERTED WINDING. These draws have no vertex-normal buffer
    // (confirmed via [FlipNormalDiag] hasNormalBuffer=0), so the shading normal is
    // the GEOMETRIC/face normal derived from winding — which therefore points the
    // wrong way (N·L<0 -> black despite unshadowed sun + valid albedo). Toggle the
    // FLIP_FACING bit to correct the winding so the geometric normal faces the sun.
    // (Culling is already disabled for this geometry, so this only affects the
    // shading-side front/back determination, not visibility.)
    if (RtxOptions::flipSubViewSkyboxNormals() &&
        (drawCall.getTransformData().isSubView || drawCall.getTransformData().isSubViewSkybox)) {
      flags ^= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
    }

    switch (drawCall.getCullMode()) {
    case VkCullModeFlagBits::VK_CULL_MODE_NONE:
      flags |= VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
      break;
    case VkCullModeFlagBits::VK_CULL_MODE_FRONT_BIT:
      // Note: Invert front face flag once more if front face culling is desired to make the current front face the backface (as we simply assume that any culling
      // desired will be backface via gl_RayFlagsCullBackFacingTrianglesEXT which helps simplify GPU-side logic).
      flags ^= VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR;
      break;
    case VkCullModeFlagBits::VK_CULL_MODE_BACK_BIT:
      // Default in shader (gl_RayFlagsCullBackFacingTrianglesEXT)
      break;
    case VkCullModeFlagBits::VK_CULL_MODE_FRONT_AND_BACK:
      assert(0); // this should already be filtered out up stack
      break;
    }

    // A dissolving surface is cut per pixel, so every hit must reach its material, including candidates on visibility rays.
    // The geometry flags alone cannot guarantee this: a BLAS built while the surface was fully opaque, or shared with other
    // instances, keeps VK_GEOMETRY_OPAQUE_BIT_KHR until its geometry is rebuilt.
    if (surface.alphaBlendDissolve != AlphaBlendDissolve::None) {
      flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    }

    return flags;
  }

  RtInstance::RtInstance(const uint64_t id, uint32_t instanceVectorId)
    : m_id(id)
    , m_instanceVectorId(instanceVectorId)
    , m_cacheIdentity(nextRtInstanceCacheIdentity())
    , m_surfaceIndex(SURFACE_INDEX_INVALID)
    , m_previousSurfaceIndex(SURFACE_INDEX_INVALID) { }

  // Makes a copy of an instance
  RtInstance::RtInstance(const RtInstance& src, uint64_t id, uint32_t instanceVectorId)
    : m_id(id)
    , m_instanceVectorId(instanceVectorId)
    , m_cacheIdentity(nextRtInstanceCacheIdentity())
    , m_surfaceIndex(SURFACE_INDEX_INVALID)
    , m_previousSurfaceIndex(SURFACE_INDEX_INVALID) {
    copyInstanceDataFrom(src);
  }

#ifndef NDEBUG
  void RtInstance::operator delete(void* ptr) noexcept {
    if (ptr != nullptr) {
      std::memset(ptr, kDestroyedRtInstanceMemoryPattern, sizeof(RtInstance));
    }

    ::operator delete(ptr);
  }

  void RtInstance::operator delete(void* ptr, std::size_t) noexcept {
    RtInstance::operator delete(ptr);
  }
#endif

  // Ensure copyInstanceDataFrom copies all needed members when size changes, and update the object size check.
  // Note: The object has a different size on Debug builds. 
  //       Checking the non-Debug flavors is good enough for the sake of convenience of tracking just a single size.
 #if defined(DEBUG_OPTIMIZED) || defined(NDEBUG)
  namespace {
    template<int RtInstanceSize> struct CheckRtInstanceSize {
      // The second line of the build error should contain the new size of RtInstance in the template argument, i.e. `dxvk::CheckRtInstanceSize<newSize>`
      // 768 -> 792 on 2026-07-26, the first time a non-Debug build compiled this.
      // Audited all members against the copy ctor and the skip list below it:
      // m_isSubsurface, m_stablePropId and isFrontFaceFlipped were in NEITHER.
      // m_stablePropId and isFrontFaceFlipped are now copied. m_isSubsurface is
      // NOT - copying it froze the game; see the long note in the copy ctor.
      //
      // 792 -> 800 on 2026-07-29: RtSurface gained uint16_t vsDebugId ([VsColor],
      // DEBUG_VIEW_VERTEX_SHADER_ID). No copy-ctor change was needed - the ctor
      // takes the whole surface by value via `surface(src.surface)`, so every
      // RtSurface member including this one is already carried to clones. The
      // GPU-side surface is NOT affected: vsDebugId is OR'd into the flags0 word
      // writeGPUData already emitted, so no extra bytes are uploaded per surface.
      //
      // 800 -> 808 on 2026-07-31: added uint32_t m_previousSurfaceCount, the
      // length of the surface-slot range this instance owned last frame. Only
      // 4 bytes of payload; the other 4 are alignment padding for the members
      // that follow it.
      // COPY CTOR: DONE - it is copied, deliberately and necessarily. It forms
      // a single logical value with m_previousSurfaceIndex (base + length of
      // the range), and a clone that inherited the base while defaulting the
      // length to 1 would map only the first slot of a PointInstancer range,
      // which is the precise bug the range mapping in AccelManager::
      // uploadSurfaceData was added to fix. The two must always travel
      // together - if you ever touch one, touch the other.
      //
      // 808 -> 816 on 2026-08-02: added Rc<PooledBlas> m_prevBlasKeepAlive
      // ([FirstBakeHold] — hold the previous BLAS across a relink whose
      // destination bake is still source-pending; the geometry-flicker fix).
      // COPY CTOR: DONE - clones inherit the hold (see the note in the init
      // list); a clone rendering the collapsed first bake is the artifact the
      // member exists to prevent.
      //
      // 816 -> 824 on 2026-08-07: added XXH64_hash_t m_instStateKey (handoff v5
      // sec 4c — ONE digest covering every input read by both the `surf` block and
      // the event-fanout gate of updateInstance, so each can be skipped when none
      // of them moved. This briefly went to 832 while those were two separate
      // keys; merging them removed the second word AND the second gather, which
      // was the whole cost.
      // COPY CTOR: DELIBERATELY NOT COPIED, and this is the safe direction rather
      // than an oversight. The ctor takes `surface(src.surface)` by value, so a
      // clone already holds the source's surface CONTENTS; leaving the key at
      // kEmptyHash means the clone's first updateInstance cannot match and runs
      // both full paths, re-deriving those contents and its material binding from
      // its own draw. Copying the key would do the opposite — assert that the
      // clone's surface and binding are already correct for a draw it has never
      // seen — which is exactly the false hit this key exists to prevent. The
      // binding half is the dangerous one: the symptom would be a stale material
      // INDEX, i.e. the clone rendering with another surface's textures.
      // 824 -> 832 on 2026-08-08: added uint8_t m_fastDrawBits (rtx.
      // fastInstanceUpdate — the per-draw flags-stage inputs the instance state
      // key does not cover: winding, RT-target, sub-view flags, projection
      // parity; captured at every full update, compared by the fast path).
      // 1 byte of payload; the rest is alignment padding.
      // COPY CTOR: DELIBERATELY NOT COPIED, same direction and same reasoning
      // as m_instStateKey directly above. A clone left at the 0xFF sentinel can
      // never match any real bit set, so its first updateInstance always runs
      // the full path and re-derives flags/mask from its own draw. Copying the
      // bits would assert the clone's retained vkInstance flags are correct for
      // a draw it has never seen — the exact false hit the byte exists to
      // prevent. The two members must keep the same policy: the fast path
      // requires BOTH the key and the bits to match, so an uncopied key already
      // forces the slow path; the sentinel makes the invariant local.
      // 944 -> 952 on 2026-08-18: added uint32_t m_spatialOpPendingFrame
      // ([Phase2b] — the frame id of the last DEFERRED spatial-map op recorded
      // for this instance during the sharded instance phase. onTransformChanged
      // reads it to detect that an earlier op of the SAME frame is still
      // pending, in which case its own key-unchanged skip test is unsound:
      // m_spatialCacheHash is not written until the ordered tail applies the
      // chain. Cleared by applyDeferredSpatialOp. 4 bytes of payload; the other
      // 4 are alignment padding.
      // COPY CTOR: DELIBERATELY NOT COPIED, and it must stay that way for as
      // long as m_spatialCacheHash is also not copied (see the skip list). The
      // pair is one value: where this instance currently sits in the SpatialMap,
      // and whether a write to that position is still queued. A clone sits
      // NOWHERE — it starts at kEmptyHash, is in no map, and no deferred op
      // names it, because ops are recorded against the instance pointer that
      // existed when the worker ran. Inheriting the source's pending-frame would
      // tell the clone's first onTransformChanged that a write it never queued
      // is still in flight (`chained`), forcing an unconditional record for a
      // hash it does not own. Left at kInvalidFrameIndex the clone takes the
      // ordinary first-use path: its key is kEmptyHash, so the key test fires on
      // its own merits and the op resolves as a plain insert. If you ever make
      // the copy ctor carry m_spatialCacheHash, carry this with it.
      // 952 -> 960 on 2026-08-20: added uint64_t m_residentKey
      // ([ResidentScene] — which resident record currently holds a raw pointer
      // to this instance, 0 for none; the back-pointer that makes
      // ResidentScene::invalidateFor O(1) and TOTAL).
      // COPY CTOR: DELIBERATELY NOT COPIED, for correctness. A resident record's instance
      // list is the exact output of one resolution pass, and createInstanceCopy
      // does not add the clone to it — so the clone is not a member of that
      // record. If it inherited the key, removeInstance(clone) would invalidate
      // a record the clone was never in, and the record's own back-pointer
      // cleanup would never reach the clone because it does not walk it.
      // A resident record is
      // designed to survive an UNBOUNDED number of frames without being
      // rebuilt — that is the entire point of residency — so a spurious
      // invalidation costs an unbounded skip window, and the instances it was
      // holding alive fall back to retiring on numFramesToKeepInstances with
      // nothing reporting why. Left at 0, a clone simply owns no record until
      // some draw genuinely resolves to it, which is the truth.
      // 968 -> 984 on 2026-09-12, upstream merge: + m_cacheIdentity,
      // m_emitterMotionState, m_blasDirty, m_billboardGeometryDirty (all
      // identity / lifecycle, deliberately not synced -- see the skip list in
      // copyInstanceDataFrom, which the copy ctor now uses); RtSurface lost
      // isInsideFrustum / ignoreTransparencyLayer, gained isPreservePath, and
      // instancesToObject + its owner collapsed into one shared_ptr.
      //
      // 984 -> 1056 on 2026-12-25, upstream merge: + m_isTracedThroughBillboards
      // (per-frame, not synced), + m_originalMeshHash, m_originalReplacementIndex
      // and m_originalMeshReplacements (set by the manager for renderer-created
      // clones, not synced); RtSurface gained the texcoord-bounds buffer, the
      // particle picking buffer, isSludge, alphaBlendDissolve, isViewModel,
      // isRaytracedRenderTargetScreenSpace, additiveBlend, eyeViewModelMode and
      // textureScrollSpeed, all carried by the whole-surface copy.
      // 1056 -> 1048 on 2026-12-26: m_batchRecordKey removed with the unused fanout batch records.
      // 1048 -> 1040 on 2026-12-29: m_claimStage and m_claimFrame removed with their probe.
      static_assert(RtInstanceSize == 936, "RtInstance size has changed.  Fix the copy constructor above this message, then update the expected size.");
    };
    CheckRtInstanceSize<sizeof(RtInstance)> _rtInstanceSizeTest;
  }
 #endif

  void RtInstance::setBlas(BlasEntry& blas) {
    m_linkedBlas = &blas;
    syncBufferIndicesFromBlas();
  }

  void RtInstance::syncBufferIndicesFromBlas() {
    if (m_linkedBlas == nullptr) {
      return;
    }
    const RaytraceGeometry& geo = m_linkedBlas->modifiedGeometryData;
    surface.positionBufferIndex = geo.positionBufferIndex;
    surface.positionOffset      = geo.positionBuffer.offsetFromSlice();
    surface.positionStride      = geo.positionBuffer.stride();
    surface.particlePickingBufferIndex = static_cast<uint16_t>(geo.particlePickingBufferIndex);
    surface.particlePickingPrimitivesPerParticle = geo.particlePickingPrimitivesPerParticle;
    surface.normalBufferIndex   = geo.normalBufferIndex;
    surface.normalOffset        = geo.normalBuffer.offsetFromSlice();
    surface.normalStride        = geo.normalBuffer.stride();
    surface.normalFormat        = geo.normalBuffer.vertexFormat();
    surface.color0BufferIndex   = geo.color0BufferIndex;
    surface.color0Offset        = geo.color0Buffer.offsetFromSlice();
    surface.color0Stride        = geo.color0Buffer.stride();
    surface.texcoordBoundsBufferIndex = geo.texcoordBoundsBufferIndex;
    surface.texcoordBoundsOffset = geo.texcoordBoundsBuffer.offsetFromSlice();
    surface.texcoordBoundsStride = geo.texcoordBoundsBuffer.stride();
    surface.texcoordBufferIndex = geo.texcoordBufferIndex;
    surface.texcoordOffset      = geo.texcoordBuffer.offsetFromSlice();
    surface.texcoordStride      = geo.texcoordBuffer.stride();
    surface.previousPositionBufferIndex = geo.previousPositionBufferIndex;
    surface.indexBufferIndex    = geo.indexBufferIndex;
    surface.indexStride         = geo.indexBuffer.stride();
  }

  void RtInstance::copyInstanceDataFrom(const RtInstance& src) {
    surface = src.surface;

    m_seenCameraTypes = src.m_seenCameraTypes;
    m_materialType = src.m_materialType;
    m_albedoOpacityTextureIndex = src.m_albedoOpacityTextureIndex;
    m_samplerIndex = src.m_samplerIndex;
    m_secondaryOpacityTextureIndex = src.m_secondaryOpacityTextureIndex;
    m_secondarySamplerIndex = src.m_secondarySamplerIndex;
    m_isAnimated = src.m_isAnimated;
    m_opacityMicromapInstanceData = src.m_opacityMicromapInstanceData;
    m_opacityMicromapInstanceData.resetCopiedRequestState();
    m_surfaceIndex = src.m_surfaceIndex;
    m_previousSurfaceIndex = src.m_previousSurfaceIndex;
    // NV-DXVK: must travel WITH m_previousSurfaceIndex — the two are one
    // value (base + length of the surface-slot range owned last frame). A copy
    // that inherited the base but reset the length to its default would map
    // only the first slot of a PointInstancer range for a frame, which is the
    // exact bug the range mapping in AccelManager was added to fix.
    m_previousSurfaceCount = src.m_previousSurfaceCount;
    m_isHidden = src.m_isHidden;
    m_isPlayerModel = src.m_isPlayerModel;
    m_isEngineListed = src.m_isEngineListed;
    m_isWorldSpaceUI = src.m_isWorldSpaceUI;
    m_isUnordered = src.m_isUnordered;
    m_isObjectToWorldMirrored = src.m_isObjectToWorldMirrored;
    m_linkedBlas = src.m_linkedBlas;
    m_materialHash = src.m_materialHash;
    m_materialDataHash = src.m_materialDataHash;

    // Clones have no ReplacementInstance of their own,
    // so they carry the reference's original mesh hash, replacement index and mesh replacements.
    const ReplacementInstance* pSrcReplacement = src.m_primInstanceOwner.getReplacementInstance();
    const bool srcHasOriginal = pSrcReplacement != nullptr && pSrcReplacement->originalMeshHash != kEmptyHash;
    m_originalMeshHash = srcHasOriginal ? pSrcReplacement->originalMeshHash : src.m_originalMeshHash;
    m_originalReplacementIndex = srcHasOriginal
      ? static_cast<uint32_t>(src.m_primInstanceOwner.getReplacementIndex())
      : src.m_originalReplacementIndex;
    m_originalMeshReplacements = pSrcReplacement != nullptr ? pSrcReplacement->activeReplacements : src.m_originalMeshReplacements;

    m_texcoordHash = src.m_texcoordHash;
    m_indexHash = src.m_indexHash;
    m_vkInstance = src.m_vkInstance;
    m_geometryFlags = src.m_geometryFlags;
    m_firstBillboard = src.m_firstBillboard;
    m_billboardCount = src.m_billboardCount;
    m_categoryFlags = src.m_categoryFlags;
    // NV-DXVK: m_stablePropId is the SpatialMap dedup key (see its declaration).
    // Left at 0 the clone falls back to XXH64(matrix), which is exactly the
    // drift-prone path the stable-prop ID was added to replace, and clones are
    // sub-view-reprojected content - the case it was added FOR.
    m_stablePropId = src.m_stablePropId;
    // NV-DXVK: mirrors the FLIP_FACING bit of m_vkInstance.flags (set from it at
    // updateInstance), and m_vkInstance IS copied - so leaving it behind would
    // make the clone internally inconsistent with its own flags.
    isFrontFaceFlipped = src.isFrontFaceFlipped;
    // NV-DXVK [FirstBakeHold]: clones inherit the hold. m_linkedBlas is copied
    // above, so the clone renders from the same (possibly still source-pending)
    // entry as its source — without the stash it would show the collapsed
    // first bake for a frame, the exact artifact the hold exists to prevent.
    // Rc copy just addrefs; the stamp site releases it per-instance once the
    // bake lands.
    m_prevBlasKeepAlive = src.m_prevBlasKeepAlive;

    // NV-DXVK [2026-07-26]: m_isSubsurface is skipped DELIBERATELY, and not
    // because it is harmless. It is a genuine divergence: createInstanceCopy
    // never calls updateInstance, so a clone of a subsurface instance reports
    // isSubsurface()==false and is routed as non-subsurface.
    //
    // Copying it was tried and FROZE THE GAME (hard GPU hang during load).
    // isSubsurface() does not merely report. It gates BLAS bucket
    // compatibility, pushes the instance into m_mergedInstances[Tlas::SSS], and
    // reserves an EXTRA PointInstancerBatch with tlasType=Tlas::SSS, bumping
    // m_pointInstancerSlotsPerType[Tlas::SSS]. That last one shifts every
    // per-type byte offset that dispatchPointInstancerCulling writes into
    // m_vkInstanceBuffer, so turning it on for clones corrupts AS instance data
    // unless the SSS slot accounting and TLAS build are verified to cover them.
    //
    // A KNOWN latent bug, not an oversight. Fixing it properly means auditing
    // the SSS region sizing in dispatchPointInstancerCulling FIRST and
    // confirming Tlas::SSS is actually built when clones land in it.

    // Intentionally NOT synced (identity / lifecycle / per-build state):
    //   m_id, m_instanceVectorId, m_cacheIdentity, m_isMarkedForGC, m_isTracedThroughBillboards, m_isUnlinkedForGC,
    //   m_isInsideFrustum, m_frameLastUpdated, m_frameCreated,
    //   m_isCreatedByRenderer, m_spatialCacheHash,
    //   OMM request registration state,
    //   m_primInstanceOwner, buildGeometries, buildRanges,
    //   billboardIndices, indexOffsets, m_blasDirty,
    //   m_billboardGeometryDirty, m_emitterMotionState,
    //   m_isSubsurface (see above),
    //   m_spatialOpPendingFrame (one value with m_spatialCacheHash),
    //   m_residentKey (record back-pointer; a copy is in no
    //     resident record, and an inherited key would invalidate a
    //     record the copy was never in -- see the size notes above),
    //   m_instStateKey, m_fastDrawBits
  }

  void RtInstance::updateFromReference(const RtInstance& src, const bool preserveTransforms) {
    // Optionally preserve the persistent instance's corrected transforms so that
    // callers that apply an absolute corrected transform afterward can detect
    // whether the transform actually changed between frames.
    const Matrix4 savedObjectToWorld = surface.objectToWorld;
    const Matrix4 savedPrevObjectToWorld = surface.prevObjectToWorld;
    const Matrix3 savedNormalObjectToWorld = surface.normalObjectToWorld;
    const VkTransformMatrixKHR savedVkTransform = m_vkInstance.transform;

    copyInstanceDataFrom(src);

    if (preserveTransforms) {
      // Restore transforms; the caller applies the corrected transform afterward.
      surface.objectToWorld = savedObjectToWorld;
      surface.prevObjectToWorld = savedPrevObjectToWorld;
      surface.normalObjectToWorld = savedNormalObjectToWorld;

      // Restore VK instance transform (was overwritten by the m_vkInstance copy above).
      m_vkInstance.transform = savedVkTransform;
    }

    // Clones are not linked into BlasEntry::m_linkedInstances (see createInstanceCopy), so
    // updateBufferCache's push never reaches them. Re-derive from the BLAS rather than relying on
    // the reference instance having been refreshed first.
    syncBufferIndicesFromBlas();

    // Mark dirty so the incremental BLAS cache treats this instance as changed.
    m_blasDirty = true;
    m_billboardGeometryDirty = true;
  }


  void RtInstance::onTransformChanged(const bool objectToWorldChanged, const SpatialKeyHint& keyHint) {

    // NV-DXVK [perf] handoff v5 sec 4b(a): TEST BEFORE RECOMPUTING -- using the
    // CALLER's knowledge, because this function has none of its own.
    // m_vkInstance.transform is a pure function of surface.objectToWorld (a
    // Matrix4 transpose plus a 48-byte memcpy), and move()/moveAgain() already
    // computed the byte-compare that decides it, for their own return value.
    // [MapGate] reports onTransformChanged=15441 per frame and [Perf.UpdInst]
    // reports xfChg=1% standing / 13-18% walking, so the write is landing on
    // bytes it does not change on 82-99% of those calls.
    //
    // This half is universally sound, unlike the spatial-map block below: it
    // reads nothing but surface.objectToWorld, so "the matrix is byte-identical"
    // is the whole precondition.
    if (objectToWorldChanged) {
      // The D3D matrix on input, needs to be transposed before feeding to the VK API (left/right handed conversion)
      // NOTE: VkTransformMatrixKHR is 4x3 matrix, and Matrix4 is 4x4
      const auto t = transpose(surface.objectToWorld);
      memcpy(&m_vkInstance.transform, &t, sizeof(VkTransformMatrixKHR));
    }

    if (!m_isCreatedByRenderer) {
      // NV-DXVK [perf] handoff v5 sec 4b(b): when m_stablePropId is non-zero the
      // spatial map is keyed on the PROPID, not on the transform -- SpatialMap
      // ::move takes overrideHash verbatim and never hashes the matrix in that
      // case. So m_spatialCacheHash == m_stablePropId proves both halves at once:
      // this instance is filed under its propId, and the map is already in sync.
      // move() would recompute the same key, compare equal, and return without
      // touching the map -- so everything between here and it is set up for a
      // call that does nothing: calcFirstInstanceObjectToWorld (a Matrix4
      // multiply whenever instancesToObject is set), getTransformedCentroid (an
      // AABB transform), and two accounting reads. Note this case needs no
      // transform test at all, precisely because the key does not depend on the
      // transform.
      //
      // NOT WIDENED to m_stablePropId == 0, and the blocking reason is NOT the
      // one v5 sec 4b gives (the transformHash++ collision path). It is simpler
      // and harder: there the key is XXH64(firstInstanceObjectToWorld), and
      // objectToWorldChanged == false does not prove that matrix is unchanged --
      // calcFirstInstanceObjectToWorld multiplies surface.objectToWorld by
      // (*surface.instancesToObject)[0], and those CONTENTS can change under a
      // stable pointer while objectToWorld stays byte-identical. Skipping on the
      // caller's memcmp would freeze an instanced prop at a stale key. Widening
      // needs the composed matrix compared, not the base one.
      //
      // STILL NOT WIDENED, and it never will be on this test -- but the work it
      // was trying to avoid is now avoided a different way. See the key/centroid
      // block below: rather than guess from the base matrix whether the key
      // changed, we compose the matrix, derive the key (which sec 4a's hash
      // threading made free), and compare the KEY. That is the comparison this
      // note says the widening needs, so the centroid no longer has to be
      // computed speculatively. The early return here remains worth keeping: it
      // is strictly cheaper still, skipping the compose as well.
      if (m_stablePropId != 0
          && m_spatialCacheHash == static_cast<XXH64_hash_t>(m_stablePropId)) {
        return;
      }

      // NOTE: This code would cache instances based on predicted position instead of current position, but in testing it fails too frequently
      // const Vector3 newPos = 2.f * surface.objectToWorld[3].xyz() - surface.prevObjectToWorld[3].xyz();

      // Cache based on current position. Pass m_stablePropId so sub-view-
      // reprojected content (where per-frame transform drift would defeat
      // matrix-bytes hashing) keeps a stable cache key tied to per-prop
      // identity. Default 0 = original matrix-hash behavior.
      const Matrix4 firstInstanceObjectToWorld = calcFirstInstanceObjectToWorld();

      // NV-DXVK [perf] handoff v7 sec 4a: discharge the precondition on the
      // caller's precomputed key. The hint carries the matrix it was hashed
      // over; this is the first point where the matrix that will actually be
      // hashed exists, so this is where the two get compared. Byte-identical
      // means XXH64 would return the hint's value, so passing it through is
      // observationally equivalent -- including for a collision-bumped entry,
      // whose stored key is hash+N while move() compares against the unbumped
      // hash exactly as before. Any mismatch (a WorldMatte offset, a differently
      // composed instancesToObject) falls through to hashing, which is the old
      // path with a memcmp in front of it.
      const bool hintUsable = keyHint.isUsable();
      const bool hintMatches =
        hintUsable
        && memcmp(keyHint.matrix->data, firstInstanceObjectToWorld.data, sizeof(Matrix4)) == 0;
      const XXH64_hash_t precomputedMatrixHash = hintMatches ? keyHint.hash : 0;


      // NV-DXVK [perf]: THE CENTROID IS NOW LAZY.
      //
      // move() reads `centroid` only on the re-file path -- it is forwarded to
      // the re-insert and touched nowhere else. Deriving it costs a load of
      // input.geometryData.boundingBox out of a large BlasEntry (m_linkedBlas
      // itself is hot, that field need not be) plus an AABB validity test and a
      // Matrix4 x Vector4. It was paid by every instance every frame.
      //
      // How often it is actually wanted: [SpatialMove] fires only when the key
      // changes, and its first-32-then-every-4096th throttle puts that at
      // roughly 290 of the 15,450 moves per frame -- about 2%. The other 98%
      // computed a world position that move() then ignored.
      //
      // What unblocked this is sec 4a. Deciding "did the key change?" used to
      // mean hashing the matrix, which is what the note above rejected -- paying
      // a hash to skip an AABB transform is not a trade. Now the hash is already
      // in hand from the lookup, so computeKey is a compare and a select.
      //
      // computeKey is SpatialMap's own, deliberately: this predicate must be the
      // same one move() applies internally. If it drifts, moved instances stop
      // being re-filed, and that neither faults nor logs -- it surfaces frames
      // later as dedup churn. Feeding move() the same precomputedMatrixHash then
      // makes its internal call free, so the key is derived twice but hashed at
      // most once.
      const XXH64_hash_t newKey = BlasEntry::InstanceMap::computeKey(
          firstInstanceObjectToWorld, m_stablePropId, precomputedMatrixHash);
      const Vector3 newPos = (newKey != m_spatialCacheHash)
        ? getBlas()->input.getGeometryData().boundingBox.getTransformedCentroid(firstInstanceObjectToWorld)
        : Vector3();


      // NV-DXVK [Phase2b]: on a worker during the sharded instance phase, the
      // spatial-map write is RECORDED, not applied. During that phase every
      // SpatialMap is read-only by contract — that is what makes the migration
      // path's cross-shard sibling reads (findSimilarInstance) safe without a
      // lock on this, the hot path. The ordered tail applies the op in arena
      // order via InstanceManager::applyDeferredSpatialOp. In allowMiss (tail)
      // mode the write runs INLINE — single-threaded, and later work in the
      // same tail item must see it (e.g. a later placement finding this one).
      if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
        // With an earlier op of this frame still pending, m_spatialCacheHash is
        // stale and the newKey comparison above proves nothing — record
        // unconditionally and let SpatialMap::move's own key compare decide at
        // apply time (it no-ops when the key is unchanged).
        const bool chained = (m_spatialOpPendingFrame == m_frameLastUpdated);
        if (newKey != m_spatialCacheHash || chained) {
          DeferredSpatialOp op;
          op.kind = DeferredSpatialOp::Kind::kMove;
          op.instance = this;
          op.targetBlas = m_linkedBlas;
          // Eager centroid on the chained path: the lazy derivation above keyed
          // off the stale hash, so newPos may be empty even though the
          // apply-time move will re-file and read it.
          op.centroid = (newKey != m_spatialCacheHash)
            ? newPos
            : getBlas()->input.getGeometryData().boundingBox.getTransformedCentroid(firstInstanceObjectToWorld);
          op.transform = firstInstanceObjectToWorld;
          op.stablePropId = m_stablePropId;
          op.precomputedMatrixHash = precomputedMatrixHash;
          t_shardPhase.info->spatialOps.push_back(op);
          m_spatialOpPendingFrame = m_frameLastUpdated;
        }
        return;
      }


      m_spatialCacheHash = m_linkedBlas->getSpatialMap().move(
          m_spatialCacheHash, newPos, firstInstanceObjectToWorld, this, m_stablePropId,
          precomputedMatrixHash, m_frameLastUpdated);

    }
  }

  bool RtInstance::teleport(const Matrix4& objectToWorld) {

    surface.objectToWorld = objectToWorld;
    surface.normalObjectToWorld = transpose(inverse(Matrix3(surface.objectToWorld)));
    surface.prevObjectToWorld = objectToWorld;
    if (!m_isCreatedByRenderer) {
      const Matrix4 firstInstanceObjectToWorld = calcFirstInstanceObjectToWorld();
      const Vector3 centroid = getBlas()->input.getGeometryData().boundingBox.getTransformedCentroid(firstInstanceObjectToWorld);
      // NV-DXVK [Phase2b]: defensive — teleport should not be reachable on a
      // worker (new instances are created in the ordered tail, in allowMiss
      // mode, where this runs inline; the portal path defers the whole draw),
      // but if a parallel-phase path does reach it, record the insert like the
      // move site does rather than mutate a map the phase declares read-only.
      if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
        DeferredSpatialOp op;
        op.kind = DeferredSpatialOp::Kind::kInsert;
        op.instance = this;
        op.targetBlas = m_linkedBlas;
        op.centroid = centroid;
        op.transform = firstInstanceObjectToWorld;
        op.stablePropId = m_stablePropId;
        t_shardPhase.info->spatialOps.push_back(op);
        m_spatialOpPendingFrame = m_frameLastUpdated;
      } else {
      // NV-DXVK [MapWrite]: see the note at the move() site in
      // onTransformChanged. teleport() is the OTHER way an entry enters the map,
      // and unlike move() it can seed a brand-new entry outright.
      // See the note at the move() site: log after the call so the resulting
      // cache key is available for an exact join against [MapDump2].
      m_spatialCacheHash = m_linkedBlas->getSpatialMap().insert(
          centroid, firstInstanceObjectToWorld, this, m_stablePropId);

      }  // NV-DXVK [Phase2b]: end of the deferred/inline insert split.
    }

    // The D3D matrix on input, needs to be transposed before feeding to the VK API (left/right handed conversion)
    // NOTE: VkTransformMatrixKHR is 4x3 matrix, and Matrix4 is 4x4
    const auto t = transpose(surface.objectToWorld);
    memcpy(&m_vkInstance.transform, &t, sizeof(VkTransformMatrixKHR));
    
    m_blasDirty = true;
    return false; // freshly teleported instances are always treated as still.
  }

  bool RtInstance::teleport(const Matrix4& objectToWorld, const Matrix4& prevObjectToWorld) {
    surface.objectToWorld = objectToWorld;
    surface.normalObjectToWorld = transpose(inverse(Matrix3(surface.objectToWorld)));
    surface.prevObjectToWorld = prevObjectToWorld;
    onTransformChanged();
    m_blasDirty = true;

    return memcmp(surface.prevObjectToWorld.data, surface.objectToWorld.data, sizeof(Matrix4)) != 0;
  }

  void RtInstance::teleportWithHistory(const Matrix4& oldToNew) {
    surface.objectToWorld = oldToNew * surface.objectToWorld;
    // Composed with the existing matrix, which a rigid part of a bone-driven replacement sets to turn normals as skinning does.
    surface.normalObjectToWorld = transpose(inverse(Matrix3(oldToNew))) * surface.normalObjectToWorld;
    surface.prevObjectToWorld = oldToNew * surface.prevObjectToWorld;
    onTransformChanged();
    m_blasDirty = true;

    if (surface.eyeParams) {
      // eyeParams are baked in world space (see RtEyeParams), so they follow the instance through the
      // portal too. Assumes oldToNew is rigid (rotation + translation only), true for every caller today.
      const Matrix3 oldToNewRotation(oldToNew);
      surface.eyeParams->eyeballOrigin = (oldToNew * Vector4(surface.eyeParams->eyeballOrigin, 1.0f)).xyz();
      surface.eyeParams->eyeRightU = oldToNewRotation * surface.eyeParams->eyeRightU;
      surface.eyeParams->eyeUpV = oldToNewRotation * surface.eyeParams->eyeUpV;
    }

    if (m_primInstanceOwner.isRoot(this)) {
      // this is the root of a replacement - need to update the transform history for all the instances in the replacement.
      for (size_t i = 0; i < m_primInstanceOwner.getReplacementInstance()->prims.size(); i++) {
        RtInstance* instance = m_primInstanceOwner.getReplacementInstance()->prims[i].getInstance();
        if (instance != nullptr && instance != this) {
          instance->teleportWithHistory(oldToNew);
        }
      }
    }
  }
  
  // NV-DXVK [perf]: TEST BEFORE RECOMPUTING.
  //
  // normalObjectToWorld is a pure function of objectToWorld, and the invariant
  // "normalObjectToWorld == transpose(inverse(Matrix3(objectToWorld)))" is held
  // by exactly five sites -- the three teleport overloads plus move/moveAgain --
  // each of which writes the two together. So when the incoming matrix is
  // byte-identical to the stored one, the recompute lands on the value that is
  // already there and skipping it is observationally equivalent.
  //
  // WHY IT MATTERS: inverse(Matrix3) is DOUBLE precision -- ~30 double
  // multiplies and a double divide, then 18 narrowing converts -- plus a Matrix3
  // construction and a transpose. move() runs once per INSTANCE per frame
  // (~16,100 by [Perf.UpdInst], first=99%), and that probe measures xfChg at
  // 6-18%. So on 82-94% of instances the old order computed the whole thing and
  // only afterwards discovered, via the memcmp it already had to do, that
  // nothing had moved. The comparison was always there; it was just downstream
  // of the work it could have skipped.
  //
  // The memcmp is over the full Matrix4 while the normal matrix depends only on
  // the upper 3x3. That is deliberately conservative: a translation-only change
  // recomputes unnecessarily, which is correct but not maximally lazy, and it
  // lets one comparison serve both this decision and the return value.
  //
  // NOW ALSO EXTENDED to onTransformChanged(), which takes the same flag -- see
  // the two notes at the top of that function. It splits in two: the
  // transpose+memcpy into m_vkInstance.transform is a pure function of
  // surface.objectToWorld and is skipped here on the same proof, while the
  // spatial-map block is skipped only on the m_stablePropId != 0 path, where the
  // map key does not depend on the transform at all. The m_stablePropId == 0
  // path still runs every frame: its key is XXH64(calcFirstInstanceObjectToWorld
  // ()), which composes objectToWorld with (*instancesToObject)[0], and this
  // memcmp says nothing about the latter.
  bool RtInstance::move(const Matrix4& objectToWorld, const SpatialKeyHint& keyHint) {
    // See the note below on why this comparison moved above the recompute.
    // The transform has changed even a tiny bit: the result feeds the 'isStatic'
    // surface flag, which the GPU uses to skip motion vector calculation. We need
    // nonzero motion vectors on objects moving even slightly to make RTXDI
    // temporal bias correction work. This comparison is not robust if the
    // transforms are reconstructed from baked object-to-view matrices, but it
    // works well e.g. in Portal. Even if it detects truly static objects as
    // moving, that's fine because that will only have a minor performance effect
    // of calculating extra motion vectors.
    const bool transformChanged =
      memcmp(surface.objectToWorld.data, objectToWorld.data, sizeof(Matrix4)) != 0;

    surface.prevObjectToWorld = surface.objectToWorld;
    surface.objectToWorld = objectToWorld;
    if (transformChanged) {
      surface.normalObjectToWorld = transpose(inverse(Matrix3(objectToWorld)));
    }
    onTransformChanged(transformChanged, keyHint);

    return transformChanged;
  }

  bool RtInstance::moveAgain(const Matrix4& objectToWorld, const SpatialKeyHint& keyHint) {
    // Note the two comparisons are against DIFFERENT references and both are
    // needed. The normal matrix depends on whether objectToWorld itself changed;
    // the return value is whether it differs from the frame's PREVIOUS transform,
    // which move() already advanced. They coincide in move() and do not here.
    const bool objectToWorldChanged =
      memcmp(surface.objectToWorld.data, objectToWorld.data, sizeof(Matrix4)) != 0;

    surface.objectToWorld = objectToWorld;
    if (objectToWorldChanged) {
      surface.normalObjectToWorld = transpose(inverse(Matrix3(objectToWorld)));
    }
    // Note this is objectToWorldChanged, NOT the return value below. The vk
    // transform tracks surface.objectToWorld, which is what this compare covers;
    // the return value asks a different question (against prevObjectToWorld).
    onTransformChanged(objectToWorldChanged, keyHint);

    // See comment in move()
    return memcmp(surface.prevObjectToWorld.data, surface.objectToWorld.data, sizeof(Matrix4)) != 0;
  }

  void RtInstance::setFrameCreated(const uint32_t frameIndex) {
    m_frameCreated = frameIndex;
  }

  // Sets frame id of last update, if this is the first time the frame id is set
  // instance's per frame state is reset as well
  // Returns true if this is the first update this frame
  bool RtInstance::setFrameLastUpdated(const uint32_t frameIndex) {
    if (m_frameLastUpdated != frameIndex) {
      m_seenCameraTypes.clrAll();
      m_isTracedThroughBillboards = false;

      m_frameLastUpdated = frameIndex;

      return true;
    }

    return false;
  }

  void RtInstance::markForGarbageCollection() const {
    m_isMarkedForGC = true;
  }

  void RtInstance::markAsUnlinkedFromBlasEntryForGarbageCollection() const {
    m_isUnlinkedForGC = true;
  }

  void RtInstance::markAsInsideFrustum() const {
    m_isInsideFrustum = true;
  }

  void RtInstance::markAsOutsideFrustum() const {
    m_isInsideFrustum = false;
  }

  bool RtInstance::registerCamera(CameraType::Enum cameraType, uint32_t frameIndex) {
    const bool settingNewCameraType = !m_seenCameraTypes.test(cameraType);

    if (settingNewCameraType)
      m_seenCameraTypes.set(cameraType);

    return settingNewCameraType;
  }

  bool RtInstance::isCameraRegistered(CameraType::Enum cameraType) const {
    return m_seenCameraTypes.test(cameraType);
  }

  void RtInstance::setCustomIndexBit(uint32_t oneBitMask, bool value) {
    m_vkInstance.instanceCustomIndex = setBit(m_vkInstance.instanceCustomIndex, value, oneBitMask);
  }

  bool RtInstance::getCustomIndexBit(uint32_t oneBitMask) const {
    return m_vkInstance.instanceCustomIndex & oneBitMask;
  }

  bool RtInstance::isOpaque() const {
    return getMaterialType() == MaterialDataType::Opaque;
  }

  bool RtInstance::isViewModel() const {
    return getCustomIndexBit(CUSTOM_INDEX_IS_VIEW_MODEL);
  }

  bool RtInstance::isViewModelNonReference() const {
    return m_vkInstance.mask != 0 && isViewModel();
  }

  bool RtInstance::isViewModelReference() const { 
    return m_vkInstance.mask == 0 && isViewModel();
    }

  bool RtInstance::isViewModelVirtual() const {
    return m_vkInstance.mask & OBJECT_MASK_VIEWMODEL_VIRTUAL;
  }

  bool RtInstance::isTraced() const {
    // Player-model instances with billboards have a geometric mask of 0, and rays hit only their billboards.
    return !m_isHidden && (m_vkInstance.mask != 0 || m_isTracedThroughBillboards);
  }
    
  std::string RtInstance::asJson(InstanceDetailLevel detail, AssetReplacer* pReplacer, int indentLevel) const {
    const bool standard = detail >= InstanceDetailLevel::Standard;
    const bool full = detail >= InstanceDetailLevel::Full;
    // Nested values sit one level deeper, and stay compact when the instance is.
    const int nested = indentLevel == str::kJsonCompact ? str::kJsonCompact : indentLevel + 1;
    const int nestedValue = nested == str::kJsonCompact ? str::kJsonCompact : nested + 1;

    // Returns a nested object, or the empty text that asJsonObject leaves out when the object has no members.
    const auto group = [nested](std::initializer_list<str::JsonMember> members) {
      std::string text = str::asJsonObject(members, nested);
      return text == "{}" ? std::string() : text;
    };

    // A replaced draw's BLAS carries the replacement's hashes, which match nothing outside the renderer.
    // The original identity recorded by the tracker is reported instead.
    // Renderer-created clones carry their reference's original mesh hash.
    // Untracked draws fall back to the BLAS hashes.
    const ReplacementInstance* pReplacement = m_primInstanceOwner.getReplacementInstance();
    const bool hasOriginal = pReplacement != nullptr && pReplacement->originalMeshHash != kEmptyHash;
    XXH64_hash_t meshHash = kEmptyHash;
    if (hasOriginal) {
      meshHash = pReplacement->originalMeshHash;
    } else if (m_originalMeshHash != kEmptyHash) {
      meshHash = m_originalMeshHash;
    } else if (m_linkedBlas != nullptr) {
      meshHash = m_linkedBlas->input.getHash(RtxOptions::geometryAssetHashRule());
    }
    const XXH64_hash_t materialHash = hasOriginal ? pReplacement->materialHash : m_materialDataHash;

    std::string replacement;
    if (pReplacer != nullptr) {
      // These are the mesh replacements the renderer drew, which a legacy hash or a variant may have selected,
      // so they are not looked up again by meshHash.
      const ReplacementBucket* pMeshReplacements = pReplacement != nullptr
        ? pReplacement->activeReplacements.get()
        : m_originalMeshReplacements.get();
      const bool replaced = pMeshReplacements != nullptr || pReplacer->getReplacementMaterial(materialHash) != nullptr;
      // The replacement index selects the entry of the mesh's replacement list that this instance draws.
      const uint32_t replacementIndex = hasOriginal
        ? static_cast<uint32_t>(m_primInstanceOwner.getReplacementIndex())
        : m_originalReplacementIndex;
      std::string primPath;
      if (pMeshReplacements != nullptr && replacementIndex < pMeshReplacements->replacements.size()
          && !pMeshReplacements->replacements[replacementIndex].primPath.empty()) {
        primPath = str::asJson(pMeshReplacements->replacements[replacementIndex].primPath);
      }
      replacement = group({
        { "replaced", str::asJson(replaced) },
        { "primPath", primPath },
      });
    }

    // An instance without geometry leaves out the texture hash and the counts.
    const bool hasGeometry = standard && m_linkedBlas != nullptr;

    // Lists the camera types that drew the instance this frame, in enum order.
    std::vector<const char*> cameras;
    for (uint32_t type = 0; type < CameraType::Count; ++type) {
      if (m_seenCameraTypes.test(static_cast<CameraType::Enum>(type))) {
        cameras.push_back(kCameraTypeNames[type]);
      }
    }

    // Lists only the first few entries, because a particle system can hold thousands.
    const auto firstEntries = [](const std::vector<uint32_t>& values) {
      constexpr size_t kMaxListed = 5;
      return std::vector<uint32_t>(values.begin(), values.begin() + std::min(values.size(), kMaxListed));
    };

    // asJsonObject leaves out a member whose value is this empty text.
    const std::string omitted;

    return str::asJsonObject({
      // Renderer-created instances carry kInvalidInstanceId, and the member is then omitted.
      // These include view models, player-model clones and ray-portal virtual instances.
      { "instanceId", m_id != kInvalidInstanceId ? str::asJson(m_id) : omitted },
      { "drawCallId", str::asJson(surface.objectPickingValue) },
      { "ageFrames", standard ? str::asJson(getFrameAge()) : omitted },
      { "vectorIndex", full ? str::asJson(m_instanceVectorId) : omitted },
      { "frames", full
        ? group({
            { "created", str::asJson(m_frameCreated) },
            { "lastUpdated", str::asJson(getFrameLastUpdated()) },
          })
        : omitted },
      // The previous values differ from the current ones when the game moved the instance since its previous update.
      // Skinned and vertex-shader animation leave them unchanged.
      { "transform", standard
        ? group({
            { "worldPosition", dxvk::asJson(getWorldPosition(), nestedValue) },
            { "prevWorldPosition", dxvk::asJson(getPrevTransform()[3].xyz(), nestedValue) },
            { "world", dxvk::asJson(getTransform(), nestedValue) },
            { "prevWorld", full ? dxvk::asJson(getPrevTransform(), nestedValue) : omitted },
          })
        : omitted },
      { "hashInfo", group({
          { "meshHash", str::asJsonHash(meshHash) },
          { "materialHash", str::asJsonHash(materialHash) },
          { "instanceMaterialHash", full ? str::asJsonHash(m_materialHash) : omitted },
          { "materialDataHash", full ? str::asJsonHash(m_materialDataHash) : omitted },
          { "texcoordHash", full ? str::asJsonHash(m_texcoordHash) : omitted },
          { "indexHash", full ? str::asJsonHash(m_indexHash) : omitted },
        }) },
      { "replacement", replacement },
      { "vulkan", full
        ? group({
            { "mask", str::asJson(static_cast<uint32_t>(m_vkInstance.mask)) },
            { "flags", str::asJson(static_cast<uint32_t>(m_vkInstance.flags)) },
            { "customIndex", str::asJson(static_cast<uint32_t>(m_vkInstance.instanceCustomIndex)) },
            { "sbtRecordOffset", str::asJson(static_cast<uint32_t>(m_vkInstance.instanceShaderBindingTableRecordOffset)) },
          })
        : omitted },
      { "material", standard
        ? group({
            { "alphaBlend", str::asJson(!surface.alphaState.isBlendingDisabled) },
            { "alphaTest", str::asJson(surface.alphaState.alphaTestType != AlphaTestType::kAlways) },
            { "type", full ? str::asJson(static_cast<uint32_t>(m_materialType)) : omitted },
            { "albedoOpacityTextureIndex", full ? str::asJson(m_albedoOpacityTextureIndex) : omitted },
            { "samplerIndex", full ? str::asJson(m_samplerIndex) : omitted },
            { "secondaryOpacityTextureIndex", full ? str::asJson(m_secondaryOpacityTextureIndex) : omitted },
            { "secondarySamplerIndex", full ? str::asJson(m_secondarySamplerIndex) : omitted },
          })
        : omitted },
      { "surface", full
        ? group({
            // An instance that is not in the frame's surfaces has no index.
            { "index", m_surfaceIndex != SURFACE_INDEX_INVALID ? str::asJson(m_surfaceIndex) : omitted },
            { "previousIndex", str::asJson(m_previousSurfaceIndex) },
          })
        : omitted },
      { "geometry", group({
          { "linkedBlas", standard ? str::asJson(m_linkedBlas != nullptr) : omitted },
          { "albedoTextureHash", hasGeometry
            ? str::asJsonHash(m_linkedBlas->input.getMaterialData().getColorTexture().getImageHash())
            : omitted },
          { "vertexCount", hasGeometry ? str::asJson(m_linkedBlas->modifiedGeometryData.vertexCount) : omitted },
          { "indexCount", hasGeometry ? str::asJson(m_linkedBlas->modifiedGeometryData.indexCount) : omitted },
          { "flags", full ? str::asJson(static_cast<uint32_t>(m_geometryFlags)) : omitted },
        }) },
      { "flags", group({
          { "hidden", str::asJson(m_isHidden) },
          { "traced", str::asJson(isTraced()) },
          { "isPlayerModel", standard ? str::asJson(m_isPlayerModel) : omitted },
          { "createdByRenderer", standard ? str::asJson(m_isCreatedByRenderer) : omitted },
          { "animated", standard ? str::asJson(isAnimated()) : omitted },
          { "isWorldSpaceUI", full ? str::asJson(m_isWorldSpaceUI) : omitted },
          { "isUnordered", full ? str::asJson(m_isUnordered) : omitted },
          { "isObjectToWorldMirrored", full ? str::asJson(m_isObjectToWorldMirrored) : omitted },
          { "isFrontFaceFlipped", full ? str::asJson(isFrontFaceFlipped) : omitted },
          { "isMarkedForGC", full ? str::asJson(m_isMarkedForGC) : omitted },
        }) },
      { "viewModel", standard
        ? group({
            { "isViewModel", str::asJson(isViewModel()) },
            { "isNonReference", full ? str::asJson(isViewModelNonReference()) : omitted },
            { "isReference", full ? str::asJson(isViewModelReference()) : omitted },
            { "isVirtual", full ? str::asJson(isViewModelVirtual()) : omitted },
          })
        : omitted },
      { "categoryFlags", standard ? str::asJson(m_categoryFlags.raw()) : omitted },
      { "cameras", standard ? str::asJson(cameras, nested) : omitted },
      { "billboards", full
        ? group({
            { "first", str::asJson(m_firstBillboard) },
            { "count", str::asJson(m_billboardCount) },
            { "indicesCount", str::asJson(billboardIndices.size()) },
            { "firstIndices", str::asJson(firstEntries(billboardIndices), nested) },
          })
        : omitted },
      { "indexOffsets", full
        ? group({
            { "count", str::asJson(indexOffsets.size()) },
            { "first", str::asJson(firstEntries(indexOffsets), nested) },
          })
        : omitted },
    }, indentLevel);
  }

  void RtInstance::printDebugInfo(AssetReplacer* pReplacer, InstanceDetailLevel detail) const {
#ifdef REMIX_DEVELOPMENT
    Logger::warn(asJson(detail, pReplacer, 0));

    // The BLAS, its draw call and the surface describe other objects, and print themselves.
    if (m_linkedBlas) {
      Logger::warn("=== BLAS Entry Debug Info ===");
      m_linkedBlas->printDebugInfo("(from RtInstance)");
      Logger::warn("=== End BLAS Entry Debug Info ===");
      
      // Print DrawCallState info
      Logger::warn("=== DrawCallState Debug Info ===");
      m_linkedBlas->input.printDebugInfo("(from RtInstance)");
      Logger::warn("=== End DrawCallState Debug Info ===");
    }
    
    // Print RtSurface info
    Logger::warn("=== RtSurface Debug Info ===");
    surface.printDebugInfo("(from RtInstance)");
    Logger::warn("=== End RtSurface Debug Info ===");
    
    Logger::warn("=== End RtInstance Debug Info ===");
#endif
}

  InstanceManager::InstanceManager(DxvkDevice* device, ResourceCache* pResourceCache)
    : CommonDeviceObject(device)
    , m_pResourceCache(pResourceCache) {
  }

  InstanceManager::~InstanceManager() {
#ifndef NDEBUG
    releaseDestroyedInstanceQuarantine();
#endif
  }

  void InstanceManager::removeEventHandler(void* eventHandlerOwnerAddress) {
    for (auto eventIter = m_eventHandlers.begin(); eventIter != m_eventHandlers.end(); eventIter++) {
      if (eventIter->eventHandlerOwnerAddress == eventHandlerOwnerAddress) {
        m_eventHandlers.erase(eventIter);
        break;
      }
    }
  }

  void InstanceManager::clear() {
    notifySceneChanged();

    for (RtInstance* instance : m_instances) {
      removeInstance(instance);
      destroyInstanceAllocation(instance);
    }

    m_instances.clear();
    // NV-DXVK [ResidentScene]: every instance the records referenced has just been deleted.
    // clear() is a level transition, and a resident record is by construction
    // the one thing in this file designed to outlive an unbounded number of
    // frames -- so it is the one thing that would otherwise carry pointers to
    // the previous level's freed instances into the next one. This is also the
    // point the seed pass (RESIDENT_SCENE_PLAN.md 0.0) is anchored to: the set
    // must be repopulated from the new level's draws, never inherited.
    m_residentScene.clear();
    m_viewModelCandidates.clear();
    m_playerModelInstances.clear();

    // Persistent maps contain pointers into m_instances which are now deleted.
    m_persistentViewModelInstances.clear();
    m_persistentVirtualViewModelInstances.clear();
    m_persistentPlayerModelClones.clear();
  }  

  void InstanceManager::cleanupPersistentMap(
      std::unordered_map<RtInstance*, RtInstance*>& map,
      const std::unordered_set<RtInstance*>& activeReferences) {
    for (auto it = map.begin(); it != map.end(); ) {
      if (activeReferences.find(it->first) == activeReferences.end()) {
        // Reference is gone — mark the derived instance for GC.
        it->second->markForGarbageCollection();
        it = map.erase(it);
      } else {
        ++it;
      }
    }
  }

  void InstanceManager::erasePersistentMapEntries(RtInstance* dying) {
    auto eraseFromMap = [dying](std::unordered_map<RtInstance*, RtInstance*>& map) {
      // Fast O(1) check: is the dying instance a key (reference) in the map?
      auto it = map.find(dying);
      if (it != map.end()) {
        // The reference is being GC'd — mark the derived instance for GC
        // so it doesn't survive with a dangling m_linkedBlas pointer.
        // (m_isCreatedByRenderer prevents timeout-based GC, so we must mark explicitly.)
        it->second->markForGarbageCollection();
        map.erase(it);
        return;
      }
      // Slower O(n) check: is the dying instance a value (derived) in the map?
      for (it = map.begin(); it != map.end(); ++it) {
        if (it->second == dying) {
          map.erase(it);
          return;
        }
      }
    };
    eraseFromMap(m_persistentViewModelInstances);
    eraseFromMap(m_persistentVirtualViewModelInstances);
    eraseFromMap(m_persistentPlayerModelClones);
  }

  void InstanceManager::eraseFrameListEntries(RtInstance* dying) {
    auto eraseFromList = [dying](std::vector<RtInstance*>& list) {
      list.erase(std::remove(list.begin(), list.end(), dying), list.end());
    };
    eraseFromList(m_viewModelCandidates);
    eraseFromList(m_playerModelInstances);
  }

#ifndef NDEBUG
  void InstanceManager::releaseDestroyedInstanceQuarantine() {
    while (!m_destroyedInstanceQuarantine.empty()) {
      ::operator delete(m_destroyedInstanceQuarantine.front());
      m_destroyedInstanceQuarantine.pop_front();
    }
  }
#endif

  void InstanceManager::destroyInstanceAllocation(RtInstance* instance) {
#ifndef NDEBUG
    instance->~RtInstance();
    std::memset(instance, kDestroyedRtInstanceMemoryPattern, sizeof(RtInstance));
    m_destroyedInstanceQuarantine.push_back(instance);
#else
    delete instance;
#endif
  }

  void InstanceManager::garbageCollection() {


    // Can be configured per game: 'rtx.numFramesToKeepInstances'
    const uint32_t numFramesToKeepInstances = RtxOptions::numFramesToKeepInstances();

    const uint32_t probeFrame     = m_device->getCurrentFrameId();



    // Remove instances past their lifetime or marked for GC explicitly
    const uint32_t currentFrame = m_device->getCurrentFrameId();






    const bool forceGarbageCollection = (m_instances.size() >= RtxOptions::AntiCulling::Object::numObjectsToKeep());
    for (uint32_t i = 0; i < m_instances.size();) {
      RtInstance*& pInstance = m_instances[i];
      assert(pInstance != nullptr);

      const bool enableGarbageCollection =
        !RtxOptions::AntiCulling::isObjectAntiCullingEnabled() || // It's always True if anti-culling is disabled
        tf2::g_engineCullingOff.load(std::memory_order_relaxed) || // nothing is culled, so undrawn means gone
        (pInstance->m_isInsideFrustum) ||
        // NV-DXVK: guarded for the reason [ReapBlasUAF] below documents -- an
        // unlinked-for-GC instance still points at the BlasEntry that
        // onSceneObjectDestroyed erased earlier in THIS SceneManager GC pass,
        // so the dereference reads freed memory. Reachable only with object
        // anti-culling ON, because the clause above it short-circuits when it
        // is off; that is why it has not fired, not because it is safe.
        // An unreadable BLAS counts as not-skinned, which is the conservative
        // side: such an instance is unlinked, so clauseMarked already removes
        // it and this term cannot change its fate.
        (!pInstance->isUnlinkedForGC() && pInstance->getBlas() != nullptr
         && pInstance->getBlas()->input.getSkinningState().numBones > 0) ||
        (pInstance->m_isAnimated) ||
        (pInstance->m_isEngineListed) ||
        (pInstance->m_isPlayerModel);


      // NV-DXVK [GC clause probe]: capture WHICH side of the OR fired and
      // whether this is a sub-view mountain instance. Lets us correlate
      // [Rm2904] entries that show "all conditions false" with the actual
      // GC-time evaluation.
      //
      // NV-DXVK [SubViewKeepLong]: instances tagged IgnoreAntiCulling
      // (TF2 3D-skybox sub-view content) get the longer
      // numFramesToKeepSubViewInstances grant. TF2's engine throttles
      // sub-view rendering — on frames where it doesn't redraw the sub-
      // view fan, those instances aren't touched. With the default
      // numFramesToKeepInstances=1, ONE skipped frame retires the entire
      // sub-view fan together; their ordered-surface slots get
      // reallocated; previous-frame GBuffer pixels referencing the now-
      // retired slots render with the wrong content (large black blocks
      // on mountains / dome). Verified via [Coverage] priorOwnerFrame
      // data: an entire 800k-pixel stale event traced to one frame
      // whose SubViewGateCounts showed 90 fewer candidates than steady
      // state. The longer keep absorbs engine LOD skips up to ~16 frames.
      //
      // NV-DXVK [PropIdKeepLong attempt reverted]: a previous version of
      // this gate extended the long keep to any instance with a non-zero
      // stablePropId. That made things WORSE for the path-10 bone-
      // instanced fanout (VS_2947c6 ~7787 PI slots/frame): its
      // MakeBoneStablePropId propId isn't actually stable across frames
      // (rolls at the i2o[0].T 1u rounding boundary or whenever the
      // engine rotates the per-instance buffer arena), so dedup misses
      // were creating new RtInstances each frame. With keepN=1 the old
      // ones retired fast; with keepN=16 they all stayed alive AND every
      // touched-this-frame instance still calls addPointInstancerBlas →
      // m_reorderedSurfaces doubled to 17155, every subsequent collapse
      // brought DOWN 17000 slots' worth of stale pixels instead of 8500.
      // The right fix lives at the propId producer (stabilize
      // MakeBoneStablePropId across the rolling input), not here. Until
      // that lands, keep the gate strict to IgnoreAntiCulling.
      // NV-DXVK [keepStablePropIdInstancesLong]: shadow-sourced fanout terrain
      // (VS_2947c6) is submitted only via TF2's spot-shadow pass; when that
      // pass culls it, it stops being submitted and would retire at the
      // default keepN=1. With a STABLE identity
      // (rtx.boneStablePropIdFanoutPositionOnly) the longer keep is safe and
      // retains it across the shadow-off frames. Continuously-submitted props
      // are unaffected (their keep window never elapses).
      const bool keepLongForProp =
        RtxOptions::keepStablePropIdInstancesLong()
        && pInstance->m_stablePropId != 0ull;
      const uint32_t instanceKeepN =
        (pInstance->testCategoryFlags(InstanceCategories::IgnoreAntiCulling) || keepLongForProp)
          ? RtxOptions::numFramesToKeepSubViewInstances()
          : numFramesToKeepInstances;

      // NV-DXVK [ResidentScene]: THE RESIDENCY CLAUSE. A SEPARATE clause beside
      // the one above, deliberately not folded into it.
      //
      // WHY NOT REUSE THE IgnoreAntiCulling GATE. Because this is not
      // anti-culling and must not become entangled with it. That category is a
      // per-material/per-content tag applied to TF2 sub-view (3D-skybox)
      // geometry; residency is a statement about an instance's IDENTITY being
      // stable and its record being live, which is orthogonal. Folding them
      // would mean a change to either one silently moves the other's
      // population, and it would put residency behind an anti-culling switch
      // that is explicitly out of scope for this work.
      //
      // WHY A KEEP OVERRIDE RATHER THAN A LONGER keepN. Because the whole point
      // is to stop lifetime being a function of frame age at all. keepFrames
      // defaults to 0 = unbounded: a resident instance is reaped when its
      // record is invalidated (source buffer destroyed, BLAS torn down, LRU
      // eviction), never because a draw failed to arrive. Absence of a draw is
      // what engine culling produces, and treating it as death is exactly the
      // defect residency exists to remove.
      //
      // NOT GATED ON verify, AND IT USED TO BE. The reason is measured rather
      // than argued: with the keep gated off during verification, an instance
      // that missed one frame retired on numFramesToKeepInstances, took its
      // record with it through invalidateFor, and the next frame's prediction
      // then scored a failure for a record that verification itself had
      // destroyed. [ResidentScene] read noRecLost=481 erased=481 never=0 -- one
      // hundred percent of missing records had been filed and then erased, none
      // was ever absent. So the old gating made FAIL measure how thoroughly the
      // keep was disabled, and required FAIL=0 before enabling it. Circular.
      //
      // WHAT verify STILL MEANS, and this is the distinction the old clause
      // blurred: verify governs the SKIP, which is a prediction being acted on.
      // The keep is not a prediction -- it is driven by whether a valid record
      // exists, which is a fact the CS side already holds. Holding an instance
      // alive cannot make anything on screen wrong in the way a wrongly skipped
      // draw can; the failure mode is retaining geometry too long, which is
      // visible in records=, liveInst= and m_reorderedSurfaces.
      //
      // THE trap 3 GUARD IS NOT verify, IT IS THE CEILING BELOW plus the key
      // stability reading. [ResidentGate] newKeys reads 14-32 per ten frames
      // standing still, so the identity is stable and the
      // [PropIdKeepLong attempt reverted] precondition does not hold here.
      // AND IT DOES NOT OVERRIDE forceGarbageCollection. That path is the
      // over-the-cap reap (numObjectsToKeep), i.e. the backstop against exactly
      // the runaway trap 3 describes -- an identity that churns mints a fresh
      // instance every frame, and if residency also made every one of them
      // unreapable the count would climb until the LRU noticed, with
      // m_reorderedSurfaces climbing with it. Residency defers ordinary
      // lifetime expiry; it does not get to defeat the ceiling.
      // THROUGH holdsInstance RATHER THAN find()+valid, so this clause and the
      // BLAS clause in SceneManager::garbageCollection ask the same question
      // through the same code. They were two separate reads of the record and
      // they had already drifted -- neither excluded skipUnsafe, which only
      // stopped mattering because the touch refused those records separately.
      bool residencyHolds = false;
      if (RtxOptions::ResidentScene::enable() && !forceGarbageCollection && !pInstance->m_isEngineListed) {
        residencyHolds = m_residentScene.holdsInstance(pInstance);
      }



      const bool clauseLifetime = (forceGarbageCollection || enableGarbageCollection) &&
                                  !residencyHolds &&
                                  (pInstance->m_frameLastUpdated + instanceKeepN <= currentFrame);
      const bool clauseMarked = pInstance->m_isMarkedForGC;
      const bool shouldRemove = clauseLifetime || clauseMarked;
      if (shouldRemove) {






        // Note: Pop and swap for performance, index not incremented to process swapped instance on next iteration
        removeInstance(pInstance);

        // If this instance is tracked in a persistent map (as key or value),
        // remove the entry so we don't leave a dangling pointer.
        erasePersistentMapEntries(pInstance);
        eraseFrameListEntries(pInstance);

        // NOTE: pInstance is now the (previously) last element
        std::swap(pInstance, m_instances.back());
        m_instances[i]->m_instanceVectorId = i;
        destroyInstanceAllocation(m_instances.back());
        m_instances.pop_back();
        continue;
      }
      ++i;
    }

    // After the instances: a record they were deleted from is erased here.
    m_residentScene.onFrameEnd(m_device->getCurrentFrameId());
  }

  void InstanceManager::onFrameEnd() {
    m_viewModelCandidates.clear();
    m_playerModelInstances.clear();
    resetSurfaceIndices();
    m_billboards.clear();
    // reset decal counter
    m_decalSortOrderCounter = 0;
  }

  // NV-DXVK [fanout split]: NEVER DERIVE A PROP IDENTITY FROM ITS CURRENT
  // TRANSFORM.
  //
  // Identity here comes from the ENGINE's own per-placement HISTORY, plumbed in as
  // DrawCallTransforms::prevInstancesToObject — the previous-frame matrix the game
  // stores at bytes 48..95 of each 208-byte g_modelInst entry, alongside the
  // current one it already reads.
  //
  // The distinction that makes it work: hashing the CURRENT transform asks "what
  // is at this position", which fails the instant a prop moves. The PREVIOUS
  // transform is the engine stating where THIS prop was last frame, and an
  // instance is filed in the SpatialMap under exactly that. So a prop that moves
  // 5000 units in one frame still resolves on the exact stage, instead of falling
  // through to a nearest-neighbour search bounded by rtx.uniqueObjectDistance
  // (300 units, and a per-FRAME budget — at 12 fps a ~3750 u/s speed limit, with
  // no velocity prediction and a wrong-neighbour failure mode).
  //
  // Measured 2026-08-05: bit-exact across f13072->13073->13074 on all three
  // translation components and the full basis, and [FanoutPrev] prevHit=215-260
  // per frame against prevMiss~0 — i.e. it resolves precisely the nInst-mtxStable
  // movers it is supposed to.
  //
  // AN ENGINE HANDLE WAS TRIED HERE AND IS GONE. charIdx (the per-instance vertex
  // attribute that selects the t31 matrix) looks like a prop handle and is not:
  // [T31Struct] measured the bound t31 buffer at 2..96 entries, so charIdx is an
  // array position inside a PER-DRAW scratch buffer, and the same value in two
  // draws names two unrelated props. Live, it merged ~6000 props/frame and dropped
  // sceneInstances from ~10400 to ~8170. Nor is a handle hiding elsewhere in the
  // stream: all 208 bytes were dumped — matrix, prev matrix, tint, a constant
  // uint, baked lighting, padding. There is no id field to find.
  //
  // Composites of (per-draw base, charIdx) are also dead, and specifically CANNOT
  // BE TESTED by a distinct-count gate: charIdx is already unique within a draw,
  // so any per-draw base makes the pair unique per placement by construction and
  // scores perfectly while proving nothing about frame-to-frame persistence.
  //
  // An earlier version of this file instead derived a stablePropId from the
  // placement's world translation rounded to 1 unit. It is gone, and nothing like
  // it should come back — the 2026-08-05 key bakeoff ([FanoutSplit] mtxStable /
  // basisStable / hybStable over 300 steady-state frames) settled it three ways:
  //
  //   * Rounded position MERGED REAL PROPS. 13 distinct placements shared a
  //     rounded position while their bases differed by 90-180 degrees (maxRot
  //     1.2-2.0 on a unit basis), so one prop of each pair was silently dropped —
  //     16/frame on the dominant fanout VS plus 10/frame on the next.
  //   * Rounding BOUGHT NOTHING for it. A hybrid key of rounded translation +
  //     exact basis scored identical stability AND identical distinct-value counts
  //     to the plain full matrix on every VS. The instability it was supposed to
  //     absorb is not sub-unit jitter at all.
  //   * That instability is GENUINE MOTION. ~233 placements/frame on the dominant
  //     VS move far enough to change their rounded position too, and they are
  //     already handled correctly by findSimilarInstance's nearest-neighbour
  //     stage — this architecture's designed mechanism for moving objects, and
  //     what every non-fanout object in the scene has always relied on. Were those
  //     movers losing identity, `created` would be ~233/frame; it is 5.4, which is
  //     the genuine rate of new props entering the batch.
  //
  // Any key derived from the CURRENT transform is stuck choosing between those two
  // failures, which is why the engine's history is used instead. The current
  // transform's bytes remain the primary key for STORING — that is what keeps a
  // stationary prop's key constant, and therefore SpatialMap::move() a no-op for
  // the ~95% of the population that holds still. Chaining the stored key to the
  // history instead would re-key every instance every frame and turn ~10400
  // no-ops into ~10400 erase+inserts, which is why the history is a second LOOKUP
  // and not a new store key.
  //
  // Before reintroducing any derived id here, re-run the bakeoff. A key must win
  // on BOTH stability (stable ~= nInst - newProp) and separation (distinct ==
  // mtxDistinct), and a candidate must be scored BEFORE it goes live — the charIdx
  // regression shipped because it went live first, and its 100% idStable was
  // meaningless on a key whose value space was 0..255.
  //


  RtInstance* InstanceManager::processSceneObject(
    const CameraManager& cameraManager, const RayPortalManager& rayPortalManager,
    BlasEntry& blas, const DrawCallState& drawCall, MaterialData& materialData, RtInstance* existingInstance) {
    // One placement, so "once per draw" and "once per instance" coincide here --
    // this call is not where the 15x lives (see DrawScopedState), but the state
    // has to be built somewhere and processSceneObjectImpl must not build it.
    const DrawScopedState drawState = computeDrawScopedState(blas, drawCall, materialData);
    return processSceneObjectImpl(cameraManager, rayPortalManager, blas, drawCall, materialData,
                                  existingInstance, nullptr, drawState);
  }

  void InstanceManager::processSceneObjectFanout(
    const CameraManager& cameraManager, const RayPortalManager& rayPortalManager,
    BlasEntry& blas, const DrawCallState& drawCall, MaterialData& materialData,
    std::vector<RtInstance*>& out_instances) {

    out_instances.clear();

    // NV-DXVK [perf] 2026-08-07: BUILT ONCE PER DRAW, ahead of the placement loop
    // -- this is the site the 15x lives at. Every placement below used to rebuild
    // both halves of this for itself: calculateAlphaState, and a state-key gather
    // that pointer-chases five draw-scoped objects. See DrawScopedState.
    const DrawScopedState drawState = computeDrawScopedState(blas, drawCall, materialData);

    const std::vector<Matrix4>* transforms = drawCall.getTransformData().instancesToObject.get();
    if (transforms == nullptr || transforms->empty()) {
      // Not actually a batch — fall back to the ordinary single-instance path so
      // this entry point is safe to call unconditionally.
      RtInstance* single = processSceneObjectImpl(cameraManager, rayPortalManager, blas, drawCall,
                                                  materialData, nullptr, nullptr, drawState);
      if (single != nullptr) {
        out_instances.push_back(single);
      }
      return;
    }

    const Matrix4& drawObjectToWorld = drawCall.getTransformData().objectToWorld;
    const uint32_t currentFrameIdx = m_device->getCurrentFrameId();
    out_instances.reserve(transforms->size());


    // The engine's per-placement HISTORY. Same re-check for the same reason: the
    // producer already length-gates it, and a desynced history would resolve a
    // placement onto a different prop's instance with full confidence.
    const std::vector<Matrix4>* prevTransforms = drawCall.getTransformData().prevInstancesToObject;
    if (prevTransforms != nullptr && prevTransforms->size() != transforms->size()) {
      ONCE(Logger::warn(str::format(
        "[FanoutSplit] prevInstancesToObject/instancesToObject length mismatch (",
        prevTransforms->size(), " vs ", transforms->size(),
        ") — ignoring engine history, keying on current transform only.")));
      prevTransforms = nullptr;
    }





    // NV-DXVK [perf] 2026-08-08e (CS pole, fanout wrapper): hoist the identity
    // test the composition comment below already documents. drawObjectToWorld
    // is identity on the path-10 fanout route, yet the loop paid a full
    // Matrix4 multiply per placement -- and a SECOND one per placement when
    // the engine history is present -- ~14.6k-29k 64-float multiplies per
    // frame on the dxvk-cs thread to multiply by one. Identity => the product
    // IS the placement matrix, bit-for-bit (copy, not recompute), so the
    // SpatialMap key contract ("reproduces last frame's composed matrix
    // bit-for-bit") is preserved exactly. A non-identity base (if that path
    // ever appears) takes the original multiply unchanged.
    const bool fanoutBaseIsIdentity = isIdentityExact(drawObjectToWorld);

    for (size_t placement = 0; placement < transforms->size(); ++placement) {
      FanoutSplit split;
      // Same composition RtSurface::writeGPUData applies for point-instancer slot
      // i, so the prop renders exactly where it did before the split.
      if (fanoutBaseIsIdentity) {
        split.objectToWorld = (*transforms)[placement];
      } else {
        split.objectToWorld = drawObjectToWorld * (*transforms)[placement];
      }

      if (const auto& fades = drawCall.getTransformData().instancesFadeDistance; fades != nullptr && placement < fades->size()) {
        split.fadeDistance = (*fades)[placement];
      }

      // Composed through the SAME drawObjectToWorld as the current transform, so
      // that for a stationary prop the product reproduces last frame's composed
      // matrix bit-for-bit and its hash is literally the key the instance was
      // filed under. (drawObjectToWorld is identity on this path — see the
      // path-10 site in d3d11_rtx — but composing it explicitly keeps the two
      // matrices in the same space if that ever changes.)
      if (prevTransforms != nullptr) {
        if (fanoutBaseIsIdentity) {
          split.prevObjectToWorld = (*prevTransforms)[placement];
        } else {
          split.prevObjectToWorld = drawObjectToWorld * (*prevTransforms)[placement];
        }
        split.hasPrevObjectToWorld = true;
      }


      RtInstance* instance = processSceneObjectImpl(cameraManager, rayPortalManager, blas, drawCall,
                                                    materialData, nullptr, &split, drawState);
      // NV-DXVK [Phase2b]: this placement's find missed on the worker — record
      // the index for the ordered tail (which re-runs exactly these placements
      // sequentially) and move on. The REFRESH below self-suppresses (short
      // out_instances) and the VERIFY is gated on deferredPlacements.empty(), so
      // the record machinery never sees the deliberately-incomplete list.
      if (inShardedInstancePhase() && t_shardPhase.deferredThisDraw) {
        t_shardPhase.deferredThisDraw = false;
        t_shardPhase.info->deferredPlacements.push_back(static_cast<uint32_t>(placement));
        continue;
      }
      if (instance == nullptr) {
        continue;
      }

      // Duplicate detection. findSimilarInstance's EXACT stage
      // (getDataAtTransform) returns a hit without testing m_frameLastUpdated, so
      // two placements sharing a propId WOULD both resolve to the same instance
      // and one prop would silently disappear. Scanning what this batch has
      // already produced is exact — unlike a frameLastUpdated test, it cannot be
      // confused by a legitimate second pass of the same batch in one frame.
      // Bounded by the batch size — measured at ~19-32 placements per draw, so
      // the scan is cheap even at 252 draws/frame.
      size_t duplicateOf = SIZE_MAX;
      for (size_t s = 0; s < out_instances.size(); ++s) {
        if (out_instances[s] == instance) {
          duplicateOf = s;
          break;
        }
      }
      if (duplicateOf != SIZE_MAX) {

        continue;
      }

      out_instances.push_back(instance);
    }

  }

  // NV-DXVK [Phase2b]: see the declaration comment. Runs in the ORDERED TAIL
  // only — the phase flag is off, so every path inside (migration, addInstance,
  // teleport, spatial-map writes) executes inline exactly like the legacy code.
  void InstanceManager::processDeferredFanoutPlacements(
    const CameraManager& cameraManager, const RayPortalManager& rayPortalManager,
    BlasEntry& blas, const DrawCallState& drawCall, MaterialData& materialData,
    const std::vector<uint32_t>& placements,
    std::vector<RtInstance*>& out_instances) {
    const std::vector<Matrix4>* transforms = drawCall.getTransformData().instancesToObject.get();
    if (transforms == nullptr || transforms->empty()) {
      return;
    }
    const std::vector<Matrix4>* prevTransforms = drawCall.getTransformData().prevInstancesToObject;
    if (prevTransforms != nullptr && prevTransforms->size() != transforms->size()) {
      prevTransforms = nullptr;
    }
    const Matrix4& drawObjectToWorld = drawCall.getTransformData().objectToWorld;
    // MUST match processSceneObjectFanout's composition bit-for-bit — the
    // SpatialMap key is hashed from the composed matrix bytes, so a differently
    // rounded product would file the instance under a key nothing else agrees
    // with. Same identity-exact rule, same multiply, same prev handling.
    const bool fanoutBaseIsIdentity = isIdentityExact(drawObjectToWorld);
    const DrawScopedState drawState = computeDrawScopedState(blas, drawCall, materialData);

    for (const uint32_t placement : placements) {
      if (placement >= transforms->size()) {
        continue;
      }
      FanoutSplit split;
      if (const auto& fades = drawCall.getTransformData().instancesFadeDistance; fades != nullptr && placement < fades->size()) {
        split.fadeDistance = (*fades)[placement];
      }
      if (fanoutBaseIsIdentity) {
        split.objectToWorld = (*transforms)[placement];
      } else {
        split.objectToWorld = drawObjectToWorld * (*transforms)[placement];
      }
      if (prevTransforms != nullptr) {
        if (fanoutBaseIsIdentity) {
          split.prevObjectToWorld = (*prevTransforms)[placement];
        } else {
          split.prevObjectToWorld = drawObjectToWorld * (*prevTransforms)[placement];
        }
        split.hasPrevObjectToWorld = true;
      }
      RtInstance* instance = processSceneObjectImpl(cameraManager, rayPortalManager, blas, drawCall,
                                                    materialData, nullptr, &split, drawState);
      if (instance != nullptr) {
        // Duplicate suppression mirrors the wrapper's collide scan: two
        // placements resolving to one instance must not double-register it.
        bool duplicate = false;
        for (const RtInstance* seen : out_instances) {
          if (seen == instance) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) {
          out_instances.push_back(instance);
        }
      }
    }
  }


  RtInstance* InstanceManager::processSceneObjectImpl(
    const CameraManager& cameraManager, const RayPortalManager& rayPortalManager,
    BlasEntry& blas, const DrawCallState& drawCall, MaterialData& materialData, RtInstance* existingInstance,
    const FanoutSplit* split, const DrawScopedState& drawState) {


    // If the RtInstance represents multiple instances, use the full transform of the first copy for the spatial map.
    // this prevents a bad de-duplication when the same replacement asset is used in multiple GeomPointInstancer prims.
    // NV-DXVK [fanout split]: a split placement is an ordinary single-placement
    // object — its own composed transform is the dedup key, not the batch leader's.
    Matrix4 firstInstanceObjectToWorld = split != nullptr
      ? split->objectToWorld
      : drawCall.getTransformData().calcFirstInstanceObjectToWorld();

    // NV-DXVK [fanout split]: a split placement always carries 0 here — the
    // codebase's "key on the composed matrix bytes" contract, which is exact for a
    // stationary prop. Motion is handled by the engine history instead (see
    // FanoutSplit::prevObjectToWorld), not by an override key.
    //
    // The batch's own propId must never be substituted: it names whichever prop is
    // element [0] today. See the note above processSceneObjectFanout.
    const uint64_t lookupStablePropId = split != nullptr
      ? split->stablePropId
      : drawCall.getTransformData().stablePropId;

    // If we already know which instance to use, just use that.
    RtInstance* currentInstance = existingInstance;

    // NV-DXVK [perf] handoff v7 sec 4a: XXH64(firstInstanceObjectToWorld) as
    // computed by findSimilarInstance's exact stage, forwarded to updateInstance
    // so the spatial-map write does not hash the same bytes again. Stays 0 when
    // the caller already knew the instance (no lookup ran) or when the lookup
    // keyed on a stablePropId, and 0 means "recompute", i.e. the old behaviour.
    XXH64_hash_t queryMatrixHash = 0;

    // Search for an existing instance matching our input
    if (currentInstance == nullptr) {
      // NV-DXVK [fanout prev-transform identity]: hand the engine's history down
      // so the exact stage gets a second, position-independent attempt before any
      // distance-based search is considered. A split placement has one, and so has
      // the only copy of a group: that is not split.
      const DrawCallTransforms& drawn = drawCall.getTransformData();
      const bool onlyCopy = split == nullptr && drawn.isFanoutBatch && drawn.prevInstancesToObject != nullptr && drawn.prevInstancesToObject->size() == 1u
        && drawn.instancesToObject != nullptr && drawn.instancesToObject->size() == 1u;
      const Matrix4 onlyCopyPrev = onlyCopy ? drawn.objectToWorld * (*drawn.prevInstancesToObject)[0] : Matrix4();
      const Matrix4* prevO2W = (split != nullptr && split->hasPrevObjectToWorld)
        ? &split->prevObjectToWorld
        : onlyCopy ? &onlyCopyPrev : nullptr;
      currentInstance = findSimilarInstance(blas, materialData, firstInstanceObjectToWorld, drawCall.cameraType, rayPortalManager, lookupStablePropId, prevO2W, &queryMatrixHash,
                                           drawCall.getTransformData().isEngineListed);

      // NV-DXVK [Phase2b]: findSimilarInstance raised the defer sentinel (full
      // miss, portal teleport, or migration candidate) — this draw/placement is
      // re-run by the ordered tail with the phase flag off. Skip mid/add/update
      // entirely: creating or updating anything here would double-run when the
      // tail replays it. The caller reads t_shardPhase.deferredThisDraw.
      if (inShardedInstancePhase() && t_shardPhase.deferredThisDraw) {
        return nullptr;
      }
    }


    // NV-DXVK [SubView phantom check]: per-VS-per-frame counters of
    // "found similar existing instance" vs "created new". If sub-view
    // VSes show new>0 in steady state after the smoothed-scale fix,
    // phantoms are still being spawned each frame and we need to look
    // at why findSimilarInstance is missing despite stable o2w.
    //
    // Note: this fires for ALL VSes, but the [SubViewVar] log already
    // identifies which hashes correspond to sub-view content — match
    // those hashes against this log's vs= field.
    const bool foundSimilar = (currentInstance != nullptr);



    if (currentInstance == nullptr) {
      // NV-DXVK [Phase2b]: catch-all — no worker may ever reach addInstance
      // (m_instances.push_back + m_nextInstanceId, the Sec-6 escape). The find
      // stage's own defer sites cover its normal miss paths; this covers every
      // OTHER way currentInstance can be null here (e.g. the
      // enableInstanceDebuggingTools early return, or a future null path).
      // allowMiss (the ordered tail) creates inline, as the legacy path does.
      if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
        t_shardPhase.deferredThisDraw = true;
        return nullptr;
      }
      // No existing match - so need to create one
      currentInstance = addInstance(blas);
    } else if (currentInstance->getBlas() != &blas) {
      // The BlasEntry changed — re-link the instance to the current one.
      // NV-DXVK [Phase2b]: re-linking mutates both BlasEntries' link sets, which
      // no worker may do; the ordered tail replays this draw with allowMiss set.
      if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
        t_shardPhase.deferredThisDraw = true;
        return nullptr;
      }
      // NV-DXVK: an instance unlinked for GC has already left its old BlasEntry,
      // which may be freed, so only a still-linked one is unlinked from it.
      // Re-linking makes the instance live again, so the unlink mark is cleared.
      if (!currentInstance->isUnlinkedForGC()) {
        BlasEntry* oldBlas = currentInstance->getBlas();
        if (oldBlas != nullptr) {
          oldBlas->unlinkInstance(currentInstance);
        }
      }
      currentInstance->m_isUnlinkedForGC = false;
      currentInstance->setBlas(blas);
      blas.linkInstance(currentInstance);
      currentInstance->m_blasDirty = true;
      notifySceneChanged();
    }


    // NV-DXVK [perf] handoff v7 sec 4a: firstInstanceObjectToWorld is a local of
    // this function and is never reassigned after the lookup, so the hint's
    // pointer stays valid for the whole of updateInstance.
    const SpatialKeyHint keyHint{ &firstInstanceObjectToWorld, queryMatrixHash };
    updateInstance(*currentInstance, cameraManager, blas, drawCall, materialData, drawState, split, keyHint);


    return currentInstance;
  }

  RtSurface::AlphaState InstanceManager::calculateAlphaState(const DrawCallState& drawCall, const MaterialData& materialData,
                                                             AlphaBlendDissolve alphaBlendDissolve) {
    RtSurface::AlphaState out{};

    // Handle Alpha State for non-Opaque materials

    if (materialData.getType() == MaterialDataType::Translucent) {
      // Note: Explicitly ensure translucent materials are not considered fully opaque (even though this is the
      // default in the alpha state).
      out.isFullyOpaque = false;

      return out;
    } else if (materialData.getType() != MaterialDataType::Opaque) {
      return out;
    }

    // Determine if the Legacy Alpha State should be used based on the material data
    // Note: The Material Data may be either Legacy or Opaque here, both use the Opaque Surface Material.

    const auto& opaqueMaterialData = materialData.getOpaqueMaterialData();

    const bool useLegacyAlphaState = opaqueMaterialData.getUseLegacyAlphaState();

    // Handle Alpha Test State

    // Note: Even if the Alpha Test enable flag is set, we consider it disabled if the actual test type is set to always.
    const bool forceCutoutAlphaTest = drawCall.testCategoryFlags(InstanceCategories::AlphaBlendToCutout);
    const bool forceHairCardAlphaTest = drawCall.testCategoryFlags(InstanceCategories::HairCards);
    const bool forceAlphaTest = forceCutoutAlphaTest || forceHairCardAlphaTest;
    const bool legacyAlphaTestEnabled = (AlphaTestType)drawCall.getMaterialData().alphaTestCompareOp != AlphaTestType::kAlways;
    const bool materialAlphaTestEnabled = opaqueMaterialData.getAlphaTestType() != AlphaTestType::kAlways;

    // Note: Use the Opaque Material Data's alpha test state information directly if requested,
    // otherwise derive the alpha test state from the drawcall (via its legacy material data).
    if (forceCutoutAlphaTest) {
      out.alphaTestType = AlphaTestType::kGreater;
      out.alphaTestReferenceValue = static_cast<uint8_t>(RtxOptions::forceCutoutAlpha() * 255.0);
    } else if (forceHairCardAlphaTest) {
      if (!useLegacyAlphaState && materialAlphaTestEnabled) {
        out.alphaTestType = opaqueMaterialData.getAlphaTestType();
        out.alphaTestReferenceValue = opaqueMaterialData.getAlphaTestReferenceValue();
      } else if (legacyAlphaTestEnabled) {
        out.alphaTestType = (AlphaTestType)drawCall.getMaterialData().alphaTestCompareOp;
        out.alphaTestReferenceValue = drawCall.getMaterialData().alphaTestReferenceValue;
      } else {
        out.alphaTestType = AlphaTestType::kGreater;
        out.alphaTestReferenceValue = static_cast<uint8_t>(RtxOptions::forceCutoutAlpha() * 255.0);
      }
    } else if (!useLegacyAlphaState) {
      out.alphaTestType = opaqueMaterialData.getAlphaTestType();
      out.alphaTestReferenceValue = opaqueMaterialData.getAlphaTestReferenceValue();
    } else if (legacyAlphaTestEnabled) {
      out.alphaTestType = (AlphaTestType)drawCall.getMaterialData().alphaTestCompareOp;
      out.alphaTestReferenceValue = drawCall.getMaterialData().alphaTestReferenceValue;
    }

    // Handle Alpha Blend State

    bool blendEnabled = false;
    BlendType blendType = BlendType::kColor;
    bool invertedBlend = false;
    bool attenuatesDestination = false;

    // Note: Use the Opaque Material Data's blend state information directly if requested,
    // otherwise derive the alpha blend state from the drawcall (via its legacy material data).
    if (forceAlphaTest) {
      blendEnabled = false;
    } else if (!useLegacyAlphaState) {
      blendEnabled = opaqueMaterialData.getBlendEnabled();
      blendType = opaqueMaterialData.getBlendType();
      invertedBlend = opaqueMaterialData.getInvertedBlend();
    } else if (drawCall.getMaterialData().blendMode.enableBlending) {
      const auto srcColorBlendFactor = drawCall.getMaterialData().blendMode.colorSrcFactor;
      const auto dstColorBlendFactor = drawCall.getMaterialData().blendMode.colorDstFactor;
      const auto colorBlendOp = drawCall.getMaterialData().blendMode.colorBlendOp;

      blendEnabled = true; // Note: Set to false later for cases which don't need it
      attenuatesDestination = dstColorBlendFactor != VkBlendFactor::VK_BLEND_FACTOR_ONE;

      if (colorBlendOp == VkBlendOp::VK_BLEND_OP_ADD) {
        if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ZERO) {
          // Opaque Alias
          blendEnabled = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_ALPHA && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
          // Standard Alpha Blending
          blendType = BlendType::kAlpha;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_ALPHA) {
          // Inverted Alpha Blending
          blendType = BlendType::kAlpha;
          invertedBlend = true;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_ALPHA && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE) {
          // Standard Emissive Alpha Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kAlphaEmissive : BlendType::kAlpha;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE) {
          // Inverted Emissive Alpha Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kAlphaEmissive : BlendType::kAlpha;
          invertedBlend = true;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_ALPHA) {
          // Standard Reverse Emissive Alpha Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kReverseAlphaEmissive : BlendType::kReverseAlpha;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) {
          // Premultiplied Alpha vs Inverted Reverse Emissive Alpha Blending
          const auto srcAlphaBlendFactor = drawCall.getMaterialData().blendMode.alphaSrcFactor;
          const auto dstAlphaBlendFactor = drawCall.getMaterialData().blendMode.alphaDstFactor;
          const auto alphaBlendOp = drawCall.getMaterialData().blendMode.alphaBlendOp;
          const auto colorWriteMask = drawCall.getMaterialData().blendMode.writeMask;
          const bool alphaWritesDisabled = (colorWriteMask & VK_COLOR_COMPONENT_A_BIT) == 0;

          // A genuine premultiplied-alpha draw composites the alpha channel
          // with the OVER operator too (not just color). There are two
          // algebraically-identical ways to spell that alpha OVER:
          //   a = src.a*1          + dst.a*(1-src.a)   [ONE, ONE_MINUS_SRC_ALPHA]
          //   a = src.a*(1-dst.a)  + dst.a*1           [ONE_MINUS_DST_ALPHA, ONE]
          // Either one means the draw is maintaining a correct framebuffer
          // alpha channel — i.e. it is doing real translucent compositing,
          // not a fire-and-forget additive glow. TF2's sky cloud billboards
          // use the second form; the original check only knew the first, so
          // the clouds fell through to the "inverted reverse emissive"
          // branch, were tagged emissive, and rendered as glowing rectangles.
          const bool alphaIsOverComposite =
            alphaBlendOp == VkBlendOp::VK_BLEND_OP_ADD &&
            ((srcAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE &&
              dstAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) ||
             (srcAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA &&
              dstAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE));

          const bool looksPremultiplied =
            (alphaBlendOp == VkBlendOp::VK_BLEND_OP_ADD &&
             srcAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE &&
             dstAlphaBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) ||
            alphaWritesDisabled;

          if (alphaIsOverComposite) {
            // Genuine premultiplied-alpha translucency — OVER on both color
            // and alpha. This is compositing, never emission, so classify it
            // as kAlpha even when emissive blend translation is enabled.
            // (Real additive glows use ONE,ONE or SRC_ALPHA,ONE and are
            // caught by the emissive branches above; they do not maintain an
            // OVER-composited alpha channel, so they never reach here.)
            blendType = BlendType::kAlpha;
            invertedBlend = false;
          } else if (looksPremultiplied) {
            // Premultiplied Alpha (ONE, ONE_MINUS_SRC_ALPHA)
            blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kAlphaEmissive : BlendType::kAlpha;
            invertedBlend = false;
          } else {
            // Inverted Reverse Emissive Alpha Blending
            blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kReverseAlphaEmissive : BlendType::kReverseAlpha;
            invertedBlend = true;
          }
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR) {
          // Standard Color Blending
          blendType = BlendType::kColor;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR) {
          // Inverted Color Blending
          blendType = BlendType::kColor;
          invertedBlend = true;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE) {
          // Standard Emissive Color Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kColorEmissive : BlendType::kColor;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE) {
          // Inverted Emissive Color Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kColorEmissive : BlendType::kColor;
          invertedBlend = true;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR) {
          // Standard Reverse Emissive Color Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kReverseColorEmissive : BlendType::kReverseColor;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR) {
          // Emissive Color Blending: Src + Dst*(1-SrcColor) — bright source is emissive, dark is transparent
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kColorEmissive : BlendType::kColor;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ONE) {
          // Emissive Blending
          blendType = RtxOptions::enableEmissiveBlendModeTranslation() ? BlendType::kEmissive : BlendType::kColor;
          invertedBlend = false;
        } else if (
          (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_DST_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ZERO) ||
          (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_ZERO && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR)
          ) {
          // Standard Multiplicative Blending
          blendType = BlendType::kMultiplicative;
          invertedBlend = false;
        } else if (srcColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_DST_COLOR && dstColorBlendFactor == VkBlendFactor::VK_BLEND_FACTOR_SRC_COLOR) {
          // Double Multiplicative Blending
          blendType = BlendType::kDoubleMultiplicative;
          invertedBlend = false;
        } else {
          blendEnabled = false;
        }
      } else {
        blendEnabled = false;
      }
    }

    // Special case for the player model eyes in Portal:
    // They are rendered with blending enabled but 1.0 is added to alpha from the texture.
    // Detect this case here and turn such geometry into non-alpha-blended, otherwise
    // the eyes end up in the unordered TLAS and are not rendered correctly.
    const auto& drawMaterialData = drawCall.getMaterialData();
    if (blendEnabled && blendType == BlendType::kAlpha && !invertedBlend &&
        drawMaterialData.textureAlphaOperation == DxvkRtTextureOperation::Add &&
        drawMaterialData.textureAlphaArg1Source == RtTextureArgSource::Texture &&
        drawMaterialData.textureAlphaArg2Source == RtTextureArgSource::TFactor &&
        (drawMaterialData.tFactor >> 24) == 0xff) {
      blendEnabled = false;
    }

    // Dissolved draw calls are alpha tested against noise, see AlphaBlendDissolvePattern, instead of blended or fully opaque.
    // A replacement dissolved by AlphaBlendDissolve::BlendedFade keeps its own blending on the pixels it keeps.
    const bool isDissolved = alphaBlendDissolve != AlphaBlendDissolve::None;

    if (isDissolved && alphaBlendDissolve != AlphaBlendDissolve::BlendedFade) {
      blendEnabled = false;
    }

    // TF2's sheets of running water (rtx_uv_distortion.h) are lit, rippled and mirror the room, but
    // are drawn blended. Blended surfaces get no reflections here, so only what is behind them
    // showed (2026-12-25, pebbles instead of the water wall in the training lobby).
    // ponytail: c_opacity (0.75 there) is dropped, so what is behind the water no longer shows through.
    if (blendEnabled && blendType == BlendType::kAlpha && !invertedBlend &&
        !drawMaterialData.hasScreenSpaceEmissive &&
        drawMaterialData.screenSpaceEmissiveMaskTexture.isValid() &&
        drawMaterialData.normalTexture.isValid()) {
      // A layer-blend sheet is clear except for its foam: what is behind it is most of the picture.
      const UvDistortion* const flow = UvDistortion::find(uint32_t(drawMaterialData.screenSpaceEmissiveUv1RotScaleX.x));
      // -4096 is glass and stickers (captureLitLayer in d3d11_rtx.cpp), not water.
      // -512 is frosted glass (captureLayerBlend there).
      // -8192 is a glowing layer such as embers on a wall (captureGlowLayer there).
      blendEnabled = flow != nullptr && (flow->intensity2[1] == -8192.0f || flow->intensity2[1] == -512.0f || flow->intensity2[1] == -1024.0f || flow->intensity2[1] == -4096.0f);
    }

    if (blendEnabled) {
      out.blendType = blendType;
      out.invertedBlend = invertedBlend;
      // Note: Emissive blend flag must match which blend types are expected to use emissive override in the shader to appear emissive.
      out.emissiveBlend = isBlendTypeEmissive(blendType);
      out.additiveBlend = isBlendTypeAdditive(blendType) && !attenuatesDestination;
      if (blendType == BlendType::kAlpha && !drawMaterialData.hasScreenSpaceEmissive && drawMaterialData.screenSpaceEmissiveMaskTexture.isValid()) {
        const UvDistortion* const sheet = UvDistortion::find(uint32_t(drawMaterialData.screenSpaceEmissiveUv1RotScaleX.x));
        out.isStillUnlitSheet = sheet != nullptr && sheet->intensity2[1] == -2048.0f && sheet->uv1T[0] == 0.0f && sheet->uv1T[1] == 0.0f;
      }

      // Handle Particle/Decal Flags
      // Note: Particles/Decals currently require blending be enabled, be it through the game's original draw call (if legacy alpha state is used),
      // or through the manually specified alpha state.

      // Note: Particles are differentiated from typical objects with opacity by labeling their source material textures as being particle textures.
      out.isParticle = drawCall.testCategoryFlags(InstanceCategories::Particle);
      out.isDecal = drawCall.testCategoryFlags(DECAL_CATEGORY_FLAGS);
    } else {
      out.invertedBlend = false;
      out.emissiveBlend = false;
    }
    
    // Set the fully opaque flag
    // Note: Fully opaque surfaces can only be signaled when no blending or alpha testing is done as well as no translucency material wise is used.
    // This is important for signaling when to not use the opacity channel in materials when it is not being used for anything.

    out.isFullyOpaque = !isDissolved && !blendEnabled && out.alphaTestType == AlphaTestType::kAlways; // use the blend/test type from the output, rather than legacy for this so replacements can override
    out.isBlendingDisabled = !blendEnabled;

    return out;
  }

  // NV-DXVK [perf] handoff v5 sec 4c: EXACT change-detector for the `surf` block
  // of updateInstance (~0.167 us/inst floor-corrected, ~2.6 ms/frame at 15,500
  // instances). That block is ~25 straight-line writes into currentInstance
  // .surface derived entirely from (drawCall, materialData, categoryFlags,
  // alphaState); with matChg=0% every frame, it rewrites the same bytes.
  //
  // DISCIPLINE (v5 sec 0a): a field read by the block but missing from this key is
  // a FALSE HIT -- one surface silently rendered with another draw's state. Every
  // entry below is therefore justified against what the block actually reads. If
  // you add a read to that block, add it here in the same commit.
  //
  // WHAT THE TWO MATERIAL HASHES DO AND DO NOT COVER -- both were verified, not
  // assumed:
  //   materialHash = MaterialData::getHash(). The generated updateCachedHash() in
  //     rtx_material_data.h is X_TEXTURES(WRITE_TEXTURE_HASH) +
  //     X_CONSTANTS(WRITE_CONSTANT_HASH), i.e. EVERY texture and EVERY constant of
  //     the render material. That covers SpriteSheetRows/Cols/FPS,
  //     UseLegacyAlphaState, IsUnlitOutput, Tf2SkyboxFog and
  //     SubsurfaceDiffusionProfile -- all of the block's materialData reads.
  //   legacyHash = LegacyMaterialData::getHash(). Its HashData (rtx_materials.h
  //     ~2215) is 11 texture hashes + all eight blendMode fields + the three
  //     alphaTest fields, and NOTHING ELSE. So the texture arg/op sources, the
  //     texture operations, tFactor, isTextureFactorBlend and
  //     isVertexColorBakedLighting are NOT covered by it and are keyed
  //     individually below. Keying on legacyHash alone would have been the exact
  //     sec 0a defect.
  //
  // NOT IN THE KEY, ON PURPOSE -- these are hoisted out of the guarded region at
  // the call site because they legitimately change every frame:
  //   drawCall.drawCallID   -> surface.objectPickingValue (per-frame draw counter)
  //   m_isInsideFrustum     -> surface.isInsideFrustum (moves with the camera)
  // and the m_isHidden promotions, which `entry` resets each frame.
  // NV-DXVK [perf] 2026-08-07: THE DRAW-SCOPED HALF OF THE INSTANCE STATE KEY.
  //
  // This used to be the whole key and ran once per INSTANCE. Every input it
  // reads is a property of the DRAW, the material, or the frame -- drawCall
  // (const), materialData (never mutated on this path), alphaState (a pure
  // function of those two), bindingEpoch (snapshotted once per frame in
  // SceneManager::onFrameEnd) and two option reads. The only input that varied
  // between the placements of a draw was categoryFlags, which now lives in
  // mixInstStateKey below.
  //
  // WHY THAT MATTERED. [Perf.SceneObj] callsPerFrame=15,665 against [ProcDCS]
  // draws=1,060: about 15 placements per draw, each repeating this identical
  // gather. And the gather IS the cost -- see the note below: it is the
  // SCATTERED READS across LegacyMaterialData, DrawCallTransforms, the
  // MaterialData variant, GeometryHashes and three samplers, all of them
  // draw-scoped objects. Process note #2 in the CPU handoff ("a probe billed per
  // DRAW but running per INSTANCE is off by ~15x") for the fifth time in this
  // file, and the first time on code that is not a probe.
  //
  // NOT A MEMO. There is no detector, no key on the memo, and nothing to miss:
  // the caller that owns the draw computes this once and hands it down. That is
  // the difference from the geometryAssetHash memo recorded further down, which
  // was measured and reverted -- it stayed inside the per-instance call and paid
  // a TLS guard per access to skip work smaller than the guard.
  //
  // The absolute key value is NOT preserved across this change and does not need
  // to be: the key is only ever compared against the same instance's key from
  // the previous frame, so the equivalence classes are what matter, and hashing
  // the draw digest with categoryFlags preserves them exactly. One frame of
  // "everything changed" on the first frame after the switch, then steady.
  static XXH64_hash_t computeDrawStateKey(const DrawCallState& drawCall,
                                          const MaterialData& materialData,
                                          const RtSurface::AlphaState& alphaState,
                                          AlphaBlendDissolve alphaBlendDissolve,
                                          bool vsDebugIdConsumed,
                                          uint64_t bindingEpoch) {
    const LegacyMaterialData& lm = drawCall.getMaterialData();

    // ONE KEY, TWO DECISIONS. This digest feeds BOTH the `surf` guard and the
    // `tail` event-fanout gate.
    //
    // WHY MERGED. Measured: with a key each, surf paid ~30 ns to skip ~25 ns of
    // writes -- a net LOSS (surf 0.211 baseline -> 0.250 at v1, -> 0.233 after the
    // key shrank) -- while tail paid ~30 ns to skip ~50 ns, a win. Sharing one
    // gather makes surf's share free: the union of both input sets costs barely
    // more to hash than either alone, because the cost here is the SCATTERED READS
    // (LegacyMaterialData, DrawCallTransforms, the MaterialData variant,
    // GeometryHashes, three samplers), not the hashing.
    //
    // SIZE. XXH3_64bits tiers at <=16, <=128, <=240 and >240 bytes. The original
    // 152-byte version sat in the <=240 tier and that WAS costing -- but the
    // boundary that matters is 128, not 64 (an earlier comment here said 64; that
    // was wrong). At 88 bytes this stays in the same <=128 tier a 56-byte key
    // would, so merging the tail fields in is very nearly free.
    //
    // The 48-byte eye texture transform is deliberately NOT here: eye draws never
    // skip (see the isEye escape at the call site), which costs nothing -- there
    // are a handful of them -- and keeps every other instance out of the next tier.
    struct InstStateKeyData {
      XXH64_hash_t materialHash;       // full render-material digest   (surf + tail)
      XXH64_hash_t legacyHash;         // 11 tex hashes + blend + alpha (surf)
      XXH64_hash_t geometryAssetHash;  // drawCall.getHash(rule)        (surf)
      uint64_t     vertexShaderHash;   // vsDebugId source              (surf)
      uint64_t     samplerOverride;    // createSurfaceMaterial inputs  (tail)
      uint64_t     drawSampler;        //                               (tail)
      uint64_t     drawSampler2;       //                               (tail)
      uint64_t     bindingEpoch;       // cache-slot recycling stamp    (tail)
      uint32_t     typeAndTexgen;      // materialType | texgenMode << 16
      uint32_t     tFactor;            //                               (surf)
      uint32_t     texArgOps;          // six arg/op enums, 5 bits each (surf)
      uint32_t     alphaAndMisc;       // alpha state + misc flag bits  (surf + tail)
      uint32_t     dissolveAndMisc;    // alphaAndMisc is full; the rest (surf)
      uint32_t     reserved;
    };
    // NOTE: categoryFlags is deliberately absent -- it is the one per-instance
    // input, and mixing it in here is what forced the whole gather to run per
    // instance. Anything you add to this struct MUST be draw-scoped; if it can
    // differ between two placements of one draw, it belongs in mixInstStateKey.
    static_assert(sizeof(InstStateKeyData) <= 128,
                  "InstStateKeyData must stay <=128 bytes to keep XXH3 off its "
                  "long-input path; if you must add a field, pack it into an "
                  "existing word.");
    // Same reasoning as LegacyMaterialData::updateCachedHash: memset the whole
    // object so trailing/interior padding is deterministic. Do NOT switch to an
    // aggregate initialiser -- that copies a temporary's padding and produced a
    // material hash that changed with the call path (see the note there).
    static_assert(alignof(InstStateKeyData) <= 8 && sizeof(InstStateKeyData) % 4 == 0);
    InstStateKeyData kd;
    std::memset(&kd, 0, sizeof(kd));

    kd.materialHash      = materialData.getHash();
    kd.legacyHash        = lm.getHash();
    // tail-only inputs: createSurfaceMaterial resolves a sampler from these three
    // pointers, and the binding epoch says whether any previously-handed-out cache
    // index could have been recycled since. See ResourceCache::getBindingEpoch().
    kd.samplerOverride   = reinterpret_cast<uint64_t>(materialData.getSamplerOverride().ptr());
    kd.drawSampler       = reinterpret_cast<uint64_t>(lm.getSampler().ptr());
    kd.drawSampler2      = reinterpret_cast<uint64_t>(lm.getSampler2().ptr());
    kd.bindingEpoch      = bindingEpoch;
    // surface.associatedGeometryHash is assigned from this exact expression, and
    // the rule is an RtxOption that the user can change at runtime, so the rule's
    // effect has to be baked in rather than assumed constant.
    //
    // NV-DXVK [perf] 2026-08-07 -- A SINGLE-ENTRY MEMO WAS TRIED HERE AND REVERTED.
    // MEASURED, so it is not re-attempted.
    //
    // The observation that motivated it is real and still stands:
    // GeometryHashes::getHashForRule(rule) dispatches to its precombined[] cache
    // for five known rules (rtx_hashing.h ~117), but the configured asset rule --
    // rtx.geometryAssetHashRuleString = "positions,indices,geometrydescriptor",
    // i.e. VertexPosition|Indices|GeometryDescriptor -- matches NONE of them
    // (TopologicalHash has no positions, VertexDataHash no indices or descriptor,
    // FullGeometryHash carries extras). So this call falls through to
    // getHashForRuleImpl, a 9-iteration loop with a chained XXH64 per selected
    // component, once per INSTANCE (~15,500/frame) against only ~1,060 draws.
    //
    // The memo keyed on the three selected component hashes plus legacyHash, which
    // is exact by construction, and consecutive instances of a fanout batch share a
    // draw so it should have hit ~93%. It still LOST: [Perf.SceneObj] update went
    // 9.52 -> 9.96 ms between two settled, exporter-free captures, and this was one
    // of only two changes inside updateInstance between them.
    //
    // WHY, most likely: `static thread_local` with a non-trivial initialiser is
    // dynamically initialised, so every access pays a TLS-init guard check on top
    // of three field loads and four compares -- more than the loop it skipped.
    // Same lesson as the surf guard: a detector that touches more memory than the
    // work it avoids cannot win, and the stage is the only thing that decides it.
    //
    // The real fix is upstream: give the configured asset rule a precombined slot
    // so this becomes an array read like the other five. Done -- see
    // GeometryHashes::precombine() / getHashForRule(). The memo below is retained
    // on top of it.
    {
      static constexpr uint32_t kMemoMask =
          (1u << static_cast<uint32_t>(HashComponents::VertexPosition))
        | (1u << static_cast<uint32_t>(HashComponents::Indices))
        | (1u << static_cast<uint32_t>(HashComponents::GeometryDescriptor));

      const HashRule& assetRule = RtxOptions::geometryAssetHashRule();

      if (assetRule.raw() != kMemoMask) {
        kd.geometryAssetHash = drawCall.getHash(assetRule);
      } else {
        const GeometryHashes& gh = drawCall.getGeometryData().hashes;
        const XXH64_hash_t hPos  = gh[HashComponents::VertexPosition];
        const XXH64_hash_t hIdx  = gh[HashComponents::Indices];
        const XXH64_hash_t hDesc = gh[HashComponents::GeometryDescriptor];

        // NV-DXVK [perf]: PLAIN STATICS, NOT thread_local-with-initialiser. The
        // first version used `static thread_local AssetHashMemo memo` with default
        // member initialisers, which makes it DYNAMICALLY initialised -- every
        // access pays a TLS-init guard check, and update measured 9.52 -> 9.96 ms.
        // Constant-initialised thread_local scalars need no guard: they land in
        // .tbss and cost one TLS base fetch shared by all five.
        static thread_local XXH64_hash_t memoPos    = 0;
        static thread_local XXH64_hash_t memoIdx    = 0;
        static thread_local XXH64_hash_t memoDesc   = 0;
        static thread_local XXH64_hash_t memoLegacy = 0;
        static thread_local XXH64_hash_t memoOut    = 0;
        static thread_local bool         memoValid  = false;

        if (memoValid && memoPos == hPos && memoIdx == hIdx
            && memoDesc == hDesc && memoLegacy == kd.legacyHash) {
          kd.geometryAssetHash = memoOut;
        } else {
          kd.geometryAssetHash = drawCall.getHash(assetRule);
          memoPos = hPos; memoIdx = hIdx; memoDesc = hDesc;
          memoLegacy = kd.legacyHash;
          memoOut = kd.geometryAssetHash;
          memoValid = true;
        }
      }
    }
    kd.vertexShaderHash  = static_cast<uint64_t>(drawCall.getTransformData().vertexShaderHash);
    kd.tFactor           = lm.tFactor;
    kd.typeAndTexgen     = static_cast<uint32_t>(materialData.getType())
                         | (static_cast<uint32_t>(drawCall.getTransformData().texgenMode) << 16);

    // Six enums, five bits each = 30 bits. RtTextureArgSource and
    // DxvkRtTextureOperation are both small enumerations; the masks are asserted
    // rather than assumed so a new enumerator cannot silently alias two states
    // into one key and serve a surface the wrong texture stage setup.
    auto arg5 = [](auto e) -> uint32_t {
      const uint32_t v = static_cast<uint32_t>(e);
      assert(v < 32u && "texture arg/op enum outgrew its 5-bit slot in SurfKeyData");
      return v & 0x1Fu;
    };
    kd.texArgOps         = (arg5(lm.textureColorArg1Source)      )
                         | (arg5(lm.textureColorArg2Source)  << 5)
                         | (arg5(lm.textureColorOperation)   << 10)
                         | (arg5(lm.textureAlphaArg1Source)  << 15)
                         | (arg5(lm.textureAlphaArg2Source)  << 20)
                         | (arg5(lm.textureAlphaOperation)   << 25);

    // alphaState is copied wholesale into surface.alphaState, so every field of it
    // is an input. Packed explicitly rather than memcmp'd so padding can never
    // silently widen the key.
    kd.alphaAndMisc      = (static_cast<uint32_t>(alphaState.alphaTestType)  & 0xFu)
                         | ((static_cast<uint32_t>(alphaState.alphaTestReferenceValue) & 0xFFu) << 4)
                         | ((static_cast<uint32_t>(alphaState.blendType)     & 0x1Fu) << 12)
                         | (alphaState.isBlendingDisabled ? 1u << 17 : 0u)
                         | (alphaState.isFullyOpaque      ? 1u << 18 : 0u)
                         | (alphaState.invertedBlend      ? 1u << 19 : 0u)
                         | (alphaState.emissiveBlend      ? 1u << 20 : 0u)
                         | (alphaState.isParticle         ? 1u << 21 : 0u)
                         | (alphaState.isDecal            ? 1u << 22 : 0u)
                         | (lm.isTextureFactorBlend       ? 1u << 23 : 0u)
                         | (lm.isVertexColorBakedLighting ? 1u << 24 : 0u)
                         // vsDebugId is written from acquireVsDebugId only when a
                         // consumer is on, and forced to 0 otherwise -- so the
                         // consumer state itself changes the written value.
                         | (vsDebugIdConsumed             ? 1u << 25 : 0u)
                         // Anti-culling decides whether surface.isInsideFrustum
                         // tracks the instance flag or is pinned true. The flag is
                         // written outside the guard, but the MODE still selects
                         // which of the two the block would write.
                         | (RtxOptions::AntiCulling::isObjectAntiCullingEnabled() ? 1u << 26 : 0u)
                         // NV-DXVK [perf] fastInstanceUpdate: the camera type was
                         // never keyed -- the Sky-camera hide and the ViewModel
                         // handling read it outside the surf guard every frame.
                         // The fast path retains those outcomes, so a camera-type
                         // change must break the key. Per instance the camera is
                         // stable frame-over-frame, so this does not reduce the
                         // existing surf/tail skip rates measurably.
                         | ((static_cast<uint32_t>(drawCall.cameraType) & 0xFu) << 27);

    // The texture scroll speed needs no word of its own: it is a constant of the
    // render material (materialHash) gated by texgenMode and a category flag.
    kd.dissolveAndMisc   = (static_cast<uint32_t>(alphaBlendDissolve) & 0xFFu)
                         | (alphaState.additiveBlend                    ? 1u << 8 : 0u)
                         | (drawCall.isRaytracedRenderTargetScreenSpace ? 1u << 9 : 0u)
                         | (alphaState.isStillUnlitSheet                ? 1u << 10 : 0u);

    return XXH3_64bits(&kd, sizeof(kd));
  }

  // NV-DXVK [perf] 2026-08-07: the per-instance half. Everything expensive was
  // already folded into drawStateKey by the caller that owns the draw; all that
  // is left is the one input that genuinely varies between placements.
  //
  // categoryFlags is not simply drawCall.getCategoryFlags(): updateInstance
  // OR-preserves a sticky IgnoreAntiCulling bit onto it, so two placements of the
  // same draw CAN legitimately differ here. That is precisely why it is mixed per
  // instance rather than hoisted with the rest.
  //
  // 16 bytes lands in XXH3's smallest input tier, and both operands are already
  // in registers -- no pointer chasing at all, which was the entire cost of the
  // draw-scoped half.
  static XXH64_hash_t mixInstStateKey(XXH64_hash_t drawStateKey,
                                      const CategoryFlags& categoryFlags) {
    struct InstMixData {
      XXH64_hash_t drawStateKey;
      uint32_t     categoryFlags;
      uint32_t     reserved;
    };
    static_assert(sizeof(InstMixData) == 16,
                  "InstMixData must stay in XXH3's <=16-byte tier.");
    // Same padding discipline as InstStateKeyData: memset rather than an
    // aggregate initialiser, so `reserved` and any interior padding are
    // deterministic and the digest cannot vary by call path.
    InstMixData md;
    std::memset(&md, 0, sizeof(md));
    md.drawStateKey  = drawStateKey;
    md.categoryFlags = static_cast<uint32_t>(categoryFlags.raw());
    return XXH3_64bits(&md, sizeof(md));
  }

  // NV-DXVK [perf] 2026-08-07: everything an instance needs from its draw call
  // that does not depend on which placement it is. Built once per draw by the
  // callers below and handed down through processSceneObjectImpl.
  //
  // alphaState is in here for the same reason as the key: calculateAlphaState is
  // a pure function of (drawCall, materialData), and it was being recomputed for
  // every placement so it could be copied wholesale into surface.alphaState.
  // NV-DXVK [perf] fastInstanceUpdate: FNV digest of every runtime option that
  // the fast path's SKIPPED region reads. The fast path retains last frame's
  // derived state (vkInstance flags, mask, hidden/fog outcomes, dev options),
  // which is only sound while these options hold the values that derived it.
  // Comparing the digest across frames turns "an option changed" into "one full
  // slow frame", with zero per-instance cost. If you add an option read to any
  // region the fast path skips (the surf switch, the xform block, the flags/mask
  // block, applyDeveloperOptions), it MUST be added here or be covered by the
  // instance state key.
  static uint64_t computeFastPathOptionsDigest() {
    uint64_t d = 0xcbf29ce484222325ull;
    auto mix = [&d](uint64_t v) {
      d = (d ^ v) * 0x100000001b3ull;
    };
    mix(RtxOptions::enableCulling() ? 1u : 0u);
    mix(RtxOptions::tf2StableBackfaceCull() ? 1u : 0u);
    mix(RtxOptions::enableTf2SkyboxCloudFog() ? 1u : 0u);
    mix(RtxOptions::enableSeparateUnorderedApproximations() ? 1u : 0u);
    mix(RtxOptions::getEnableOpacityMicromap() ? 1u : 0u);
    mix(RtxOptions::enableInstanceDebuggingTools() ? 1u : 0u);
    mix(RtxOptions::flipSubViewSkyboxNormals() ? 1u : 0u);
    mix(RtxOptions::AntiCulling::isObjectAntiCullingEnabled() ? 1u : 0u);
    {
      const float off = RtxOptions::worldSpaceUiBackgroundOffset();
      uint32_t bits;
      std::memcpy(&bits, &off, sizeof(bits));
      mix(bits);
    }
    return d;
  }

  bool InstanceManager::fastPathOptionsStable() const {
    const uint32_t fid = m_device->getCurrentFrameId();
    if (m_fastOptFrame.load(std::memory_order_acquire) != fid) {
      std::lock_guard<std::mutex> g(m_fastOptMutex);
      if (m_fastOptFrame.load(std::memory_order_relaxed) != fid) {
        const uint64_t d = computeFastPathOptionsDigest();
        // Stable only when this frame's digest equals the previous frame's --
        // the first frame after any change (including the very first frame)
        // runs fully slow, which re-derives everything under the new values.
        m_fastOptStable = (d == m_fastOptDigest) && (m_fastOptDigest != 0);
        m_fastOptDigest = d;
        m_fastOptFrame.store(fid, std::memory_order_release);
      }
    }
    // m_fastOptStable was written before the release-store the acquire above
    // synchronised with; racing threads at the frame boundary that lose the
    // lock race simply read the freshly published value.
    return m_fastOptStable;
  }

  InstanceManager::DrawScopedState InstanceManager::computeDrawScopedState(
      const BlasEntry& blas, const DrawCallState& drawCall, const MaterialData& materialData) const {
    DrawScopedState state;
    if (RtxOptions::enableAlphaBlendDissolve()) {
      state.alphaBlendDissolve = calculateAlphaBlendDissolve(drawCall, drawCall.isEye(), materialData);
    }
    state.alphaState = calculateAlphaState(drawCall, materialData, state.alphaBlendDissolve);
    {
      Vector2 textureScale(1.f);
      Vector2 textureOffset(0.f);
      float textureRotation = 0.f;

      // Animated water and camera-space-normal texgen use only the captured mapping.
      if (drawCall.getTransformData().texgenMode != TexGenMode::ViewNormals &&
          !drawCall.testCategoryFlags(InstanceCategories::AnimatedWater)) {
        materialData.getTextureTransformData(state.textureScrollSpeed, textureScale, textureOffset, textureRotation);
      }
      state.textureTransform = composeTextureTransform(drawCall.getTransformData().textureTransform,
                                                       textureScale, textureOffset, textureRotation);
    }
    // NV-DXVK [perf] 2026-08-07: resolved HERE rather than in every placement's
    // processInstanceBuffers. Safe because blas.modifiedGeometryData is written
    // only by SceneManager::processDrawCallState, which completes every write
    // before it calls into this manager -- so the binding cannot move under the
    // placement loop and needs no freshness key. Left default when the hoist is
    // off, and processInstanceBuffers then never reads it.
    if (RtxOptions::hoistSurfaceBufferBinding()) {
      state.buffers = resolveSurfaceBufferBinding(blas);
    }
    // Eye draws never take the skip (see the isEye escape at the consumer), so
    // there is nothing for a key to authorise and no reason to build one.
    state.keyEligible = !drawCall.isEye();
    state.stateKey = state.keyEligible
      ? computeDrawStateKey(drawCall, materialData, state.alphaState, state.alphaBlendDissolve,
                            vsDebugIdIsConsumed(), m_pResourceCache->getBindingEpoch())
      : kEmptyHash;

    // NV-DXVK [perf] fastInstanceUpdate: the draw-scoped inputs of the skipped
    // flags/mask stage that the state key does not cover. Compared against
    // RtInstance::m_fastDrawBits (stored at the last full update); any
    // difference forces the full path so determineInstanceFlags re-runs.
    {
      const auto& td = drawCall.getTransformData();
      uint8_t bits = 0;
      if (drawCall.getGeometryData().frontFace == VkFrontFace::VK_FRONT_FACE_CLOCKWISE) {
        bits |= 1u;
      }
      if (drawCall.isUsingRaytracedRenderTarget) {
        bits |= 2u;
      }
      if (td.isSubView) {
        bits |= 4u;
      }
      if (td.isSubViewSkybox) {
        bits |= 8u;
      }
      // Projection winding parity, only an input when tf2StableBackfaceCull is
      // on. det(v2p * w2v) sign == det(v2p) sign XOR det(w2v) sign, so the two
      // cheap 3x3 tests replace the 4x4 multiply determineInstanceFlags pays.
      // Used strictly as a change detector, so exact agreement with the flags
      // stage's own computation is not required -- only faithfulness to its
      // inputs, which sign-multiplicativity provides.
      if (RtxOptions::tf2StableBackfaceCull()
          && (isMirrorTransform(td.viewToProjection) != isMirrorTransform(td.worldToView))) {
        bits |= 16u;
      }
      state.fastDrawBits = bits;
    }
    state.fastPathAllowed = state.keyEligible
      && RtxOptions::fastInstanceUpdate()
      && !RtxOptions::enableInstanceDebuggingTools()
      && fastPathOptionsStable();
    return state;
  }

  void InstanceManager::mergeInstanceHeuristics(RtInstance& instanceToModify, const DrawCallState& drawCall, const RtSurface::AlphaState& alphaState) const {
    // "Opaqueness" takes priority!
    if (
      (alphaState.isFullyOpaque || alphaState.alphaTestType == AlphaTestType::kAlways) &&
      !(instanceToModify.surface.alphaState.isFullyOpaque || instanceToModify.surface.alphaState.alphaTestType == AlphaTestType::kAlways)
    ) {
      instanceToModify.surface.alphaState = alphaState;
    }

    // NOTE: In the future we could extend this with heuristics as needed...
  }

  RtInstance* InstanceManager::findSimilarInstance(BlasEntry& blas, const MaterialData& material, const Matrix4& firstInstanceObjectToWorld, CameraType::Enum cameraType, const RayPortalManager& rayPortalManager, uint64_t stablePropId, const Matrix4* prevObjectToWorld, XXH64_hash_t* outQueryMatrixHash,
                                                 bool isEngineListed) {
    // NV-DXVK [perf] handoff v7 sec 4a: cleared up front so every early return
    // below leaves it defined. The exact stage overwrites it unconditionally a
    // few dozen lines down, before any of them can be taken; 0 is the safe value
    // for the paths that bypass it entirely, since 0 means "hash it yourself".
    if (outQueryMatrixHash != nullptr) {
      *outQueryMatrixHash = 0;
    }

    // Disable temporal correlation between instances so that duplicate instances are not created
    // should a developer option change instance enough for it not to match anymore
    if (RtxOptions::enableInstanceDebuggingTools()) {
      return nullptr;
    }

    RtInstance* result = nullptr;

    const uint32_t currentFrameIdx = m_device->getCurrentFrameId();
    // NV-DXVK [perf] 2026-08-07: DECLARED here, ASSIGNED past the exact stage.
    // Computing it is a pointer chase into blas.input's geometry plus a matrix
    // transform of the bounding-box centroid, and nothing before the nearest stage
    // reads it -- the exact-hash lookup returns without touching it, and so does
    // the engine-history retry. With static=97% and addedPct=0 the exact stage
    // answers almost every call, so this was computed and discarded on the
    // overwhelming majority of instances.
    //
    // It cannot simply move inside the search block: that block closes before the
    // ray-portal virtual-instance code below, which reads worldPosition too. So the
    // declaration stays at function scope and the assignment sits at the one point
    // every surviving path passes through.
    //
    // INVARIANT, and the reason this is safe: the assignment is unconditional
    // within the search block, placed after both early returns. Any path that
    // reaches this variable's later uses has executed it. If you add an early exit
    // to the search block that falls through rather than returning, move the
    // assignment above it.
    Vector3 worldPosition;

    const float uniqueObjectDistanceSqr = RtxOptions::getUniqueObjectDistanceSqr();





    RtInstance* pSimilar = nullptr;
    float nearestDistSqr = FLT_MAX;


    // Search the BLAS for an instance matching ours
    {
      // Search for an exact match. stablePropId (passed in from the
      // caller's drawCall.transformData) overrides the matrix-bytes
      // cache key when non-zero — anchors dedup to per-prop identity.
      // NV-DXVK [perf] handoff v7 sec 4a: this is the one place the query matrix
      // is hashed, so it is the one place that can hand the hash onward. Written
      // whether or not the lookup hits: a nearest-stage or engine-class match
      // resolves to an instance that will still be re-filed under THIS matrix by
      // onTransformChanged, so the hash is just as reusable on a miss.
      result = const_cast<RtInstance*>(blas.getSpatialMap().getDataAtTransform(firstInstanceObjectToWorld, stablePropId, outQueryMatrixHash));
      if (result != nullptr) {
        return result;
      }

      if (prevObjectToWorld != nullptr && stablePropId == 0ull) {
        result = const_cast<RtInstance*>(blas.getSpatialMap().getDataAtTransform(*prevObjectToWorld, 0ull));

        // NV-DXVK [MatchEligible] 2026-08-25: THE HISTORY STAGE STOPS BEING
        // EXEMPT. Two rejections, and neither is new policy.
        //
        // ELIGIBILITY. instanceIsEligibleMatch is the predicate the nearest
        // stage has always applied; see its definition for why one stage being
        // exempt made the outcome depend on which stage ran first. Measured:
        // 13 of 73 steady-state far hits resolved onto an instance with a
        // DIFFERENT MATERIAL, which a prop cannot acquire by moving.
        //
        // REACH. The block above argues this stage should hit "at any speed,
        // with no distance tolerance", and that unbounded reach is what makes a
        // wrong history catastrophic instead of harmless. The argument assumed
        // hits past uniqueObjectDistance are fast movers. They are not, and that
        // is now measured rather than assumed: across 73 of 73 steady-state far
        // hits, WITH THE CAMERA CONFIRMED STATIONARY, the history's X-axis is
        // rotated away from the current one by NEVER LESS THAN 10 DEGREES --
        // mean 56, up to 137 -- while also sitting 1,000 to 6,000 units away.
        // Nothing rotates 56 degrees and travels thousands of units in one
        // frame. The exemption admits wrong matches only, and removing it costs
        // 0.06 rejections per frame against 111 legitimate prevHits.
        //
        // uniqueObjectDistance and not a new number: its own documentation is
        // this exact predicate, "the distance an object can move in a single
        // frame before it is no longer considered the same object", and every
        // other stage already trusts it.
        //
        // A REJECTED HISTORY IS A MISS, deliberately. It falls into the existing
        // miss path below, reaching the nearest search -- bounded, and now
        // filtered by the same predicate -- exactly as a miss always has, so the
        // miss count stays whole. The counters say WHY without disturbing that.
        //
        // PRE-REGISTERED, so it is not reinterpreted afterwards:
        //   prevRejFar > 0 and [ReFile] dR1k -> 0
        //       confirmed; the far hits were the wrong-object matches.
        //   prevRejFar large and prevHit falls with it
        //       this game DOES have props that outrun uniqueObjectDistance, the
        //       bound is wrong, and the fix is to derive it from frame time --
        //       not to restore the exemption.
        //   prevRejMat > 0 while dR1k stays
        //       the material mismatch and the far reach are separate faults.
        if (result != nullptr) {
          const Vector3 histDelta = firstInstanceObjectToWorld[3].xyz()
                                  - (*prevObjectToWorld)[3].xyz();
          // The engine's own list says for certain which one it is: a prop on a ship goes as fast as the ship.
          const bool withinReach = isEngineListed || lengthSqr(histDelta) <= sameObjectReachSqr(firstInstanceObjectToWorld);
          const bool eligible = instanceIsEligibleMatch(result, material, currentFrameIdx);
          // NV-DXVK [PrevFarHit] 2026-08-25: PRINT THE HISTORY THAT REACHED,
          // AT THE MOMENT IT REACHES.
          //
          // WHY THIS AND NOT ANOTHER PRODUCER DUMP. [T31Struct] sampled frames
          // 6378-6384 and burned its 240-line budget in seven frames, because
          // ~14 fanout VSes at 4 placements each spend it immediately. Every
          // [ReFile] dR1k event in that same log is at frame 6558 or later. So
          // the zero-basis history block that dump found is a LOAD-frame shape,
          // and reading it as the cause of a steady-state population was the
          // load-frame error this file already catalogues. fanoutZeroBasis12 is
          // still right -- a singular matrix is not a transform -- but it does
          // not address dR1k and this probe exists because nothing yet does.
          //
          // A HIT, NOT A MISS. The population characterised so far was
          // [FanoutPrevMiss], which is harmless: a missed history falls through
          // to the nearest search. dR1k counts RE-FILES, which require the
          // history to HIT, and only a hit can drag an instance across the map
          // and hand its surface a motion vector to match. Those are different
          // populations and conflating them is what sent the last two passes at
          // the wrong one.
          //
          // WHAT DECIDES IT, and it is basisSame rather than the distance:
          //   basisSame=1  the history is this prop's own orientation with a
          //                displaced translation -- so the translation is being
          //                corrupted (a rebase, a stale origin, a wrong space)
          //                and the fix is in how prev's translation is composed.
          //   basisSame=0  the history describes a DIFFERENT object. Then the
          //                engine's byte-48 block is not this placement's, and
          //                the fix is to stop trusting it, not to repair it.
          // Both full matrices are printed so that verdict can be re-derived
          // from the line rather than taken on trust.
          //
          // AND THE THREE FILTERS THIS STAGE DOES NOT APPLY. getDataAtTransform
          // is a raw hash lookup with no filter argument at all, while the
          // NEAREST stage below refuses an instance that (a) has already been
          // updated this frame, (b) carries a different material, or (c) is a
          // replacement sub-prim. Two of the three matching stages therefore
          // disagree about what a valid match is, and the history stage is the
          // permissive one. alreadyUpd= and matSame= report the first two at the
          // moment of the hit:
          //   alreadyUpd=1  this instance was already claimed THIS FRAME by
          //                 another placement, so the hit is taking it away from
          //                 an owner that is on screen right now. The nearest
          //                 stage would have refused it outright. That is a
          //                 defect in the stage, not in the engine's data.
          //   alreadyUpd=0  the instance was free. Then the history is merely
          //                 pointing somewhere far away and basisSame decides
          //                 whether it is a displaced translation or a different
          //                 object.
          // Do NOT act on either reading before this line has been read. The two
          // previous passes at this population each acted on an inference and
          // each was aimed at the wrong thing.
          //
          // UNCAPPED, and its placement is why that is safe: it now fires only
          // where the gate above REFUSED a history, which the measurements put
          // at ~0.06 per frame. rej= names which check refused it, so a run can
          // be split by cause without re-deriving it from the other fields.
          if (!eligible || !withinReach) {
            // REFUSED: fall into the miss path below, which reaches the nearest
            // search -- bounded, and filtered by the same predicate.
            result = nullptr;
          }
        }
        if (result != nullptr) {

          return result;
        }

      }

      // NV-DXVK [perf] 2026-08-07: the centroid is computed HERE, not at function
      // entry. Both exact stages have missed by this point, so every remaining path
      // -- the exact-miss probe, the nearest search, and the ray-portal code after
      // this block -- genuinely needs it. Instances that resolved exactly returned
      // above without paying for the geometry pointer chase or the transform.
      // Unconditional within this block by design; see the declaration's invariant.
      worldPosition =
        blas.input.getGeometryData().boundingBox.getTransformedCentroid(firstInstanceObjectToWorld);



      //
      // Not for an object out of the engine's own tables (DrawCallTransforms::isEngineListed):
      // it never moves, so without an exact match it is new to the scene. The closest match is another plant that still
      // stands, and taking its instance made that one vanish for a frame and this one slide over from its place
      // ([PropScene] 2026-12-26: 10 per frame while walking).
      result = isEngineListed ? nullptr : const_cast<RtInstance*>(blas.getSpatialMap().getNearestData(worldPosition, uniqueObjectDistanceSqr, nearestDistSqr,
        [&] (const RtInstance* instance) {
          return instanceIsEligibleMatch(instance, material, currentFrameIdx);
        }
      ));
      if (nearestDistSqr == 0.0f && result != nullptr) {
        // Not going to find anything closer
        return result;
      }
    }

    // For portal gun and other objects that were drawn in the ViewModel, need to check the
    // virtual version of the instance from previous frame.
    if (nearestDistSqr > 0.0f &&
        cameraType == CameraType::ViewModel && 
        RtxOptions::useRayPortalVirtualInstanceMatching() ) {
      const Matrix4* teleportMatrix = nullptr;
      for (const RtInstance* instance : blas.getLinkedInstances()) {
        if (instance->m_frameLastUpdated != currentFrameIdx - 1 || 
            instance->m_materialHash != material.getHash()) {
          continue;
        }
        
        // Compare against virtual position of a predicted instance's position in the current frame
        const Vector3& prevPrevInstanceWorldPosition = instance->getPrevWorldPosition();
        const Vector3& prevInstanceWorldPosition = instance->getWorldPosition();
        const Vector3 predictedInstanceWorldPosition = prevInstanceWorldPosition +
          (prevInstanceWorldPosition - prevPrevInstanceWorldPosition);
      
        // Check all portal pairs
        for (auto& rayPortalPair : rayPortalManager.getRayPortalPairInfos()) {
          if (rayPortalPair.has_value()) {
            for (uint32_t i = 0; i < 2; i++) {
              const auto& rayPortal = rayPortalPair->pairInfos[i];

              const Vector3 virtualPredictedInstanceWorldPosition =
                rayPortalManager.getVirtualPosition(predictedInstanceWorldPosition, rayPortal.portalToOpposingPortalDirection);

              // Distance of the object from the predicted virtual position of an instance
              const float virtualDistSqr = lengthSqr(virtualPredictedInstanceWorldPosition - worldPosition);

              // Is the instance is similar, and within range?  We already know the BLAS is shared, due to the for loop
              if (virtualDistSqr <= uniqueObjectDistanceSqr && virtualDistSqr < nearestDistSqr) {
                nearestDistSqr = virtualDistSqr;
                result = const_cast<RtInstance*>(instance);
                teleportMatrix = &rayPortal.portalToOpposingPortalDirection;
                if (virtualDistSqr == 0.0f) {
                  // Not going to find anything closer.
                  break;
                }
              }
            }
          }
        }
      }
      
      // If the match was against a virtual equivalent of the instance from previous frame,
      // update the instance's transform to that of the virtual one
      if (teleportMatrix) {
        // NV-DXVK [Phase2b]: teleportWithHistory rewrites transforms, moves the
        // spatial-map entry AND recurses over replacement prims that may live in
        // other shards' BLASes. Cold path (ViewModel through a portal) — defer
        // the whole draw to the ordered tail, which re-runs this find and
        // teleports inline (allowMiss).
        if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
          t_shardPhase.deferredThisDraw = true;
          return nullptr;
        }
        result->teleportWithHistory(*teleportMatrix);
      }
    }

    // A miss adds an instance, which touches the shared instance list, so a worker leaves it to the ordered tail.
    if (inShardedInstancePhase() && !t_shardPhase.allowMiss && result == nullptr) {
      t_shardPhase.deferredThisDraw = true;
      return nullptr;
    }

    return result;
  }

  RtInstance* InstanceManager::addInstance(BlasEntry& blas) {
    const uint32_t currentFrameIdx = m_device->getCurrentFrameId();

    notifySceneChanged();

    const uint32_t instanceIdx = m_instances.size();
    RtInstance* newInst = new RtInstance(m_nextInstanceId++, instanceIdx);
    m_instances.push_back(newInst);

    RtInstance* currentInstance = m_instances[instanceIdx];

    currentInstance->m_frameCreated = currentFrameIdx;
    
    // Set Instance Vulkan AS Instance information
    {
      currentInstance->m_vkInstance.mask = 0;
      currentInstance->m_vkInstance.flags = 0;
      currentInstance->m_vkInstance.instanceCustomIndex = 0;
      currentInstance->m_vkInstance.instanceShaderBindingTableRecordOffset = 0;
      currentInstance->setBlas(blas);
    }

    // Rest of the setup happens in updateInstance()

    // Notify events after instance has been added
    for (auto& event : m_eventHandlers)
      event.onInstanceAddedCallback(*currentInstance);

    return currentInstance;
  }

  // Creates a copy of an instance
  // If the copy is temporary and is not tracked via callbacks/externally, it doesn't need
  // a valid unique instance ID. In that case, set generateValidID to false to avoid overflowing the ID value
  RtInstance* InstanceManager::createInstanceCopy(const RtInstance& reference, bool generateValidID) {

    const uint32_t instanceIdx = m_instances.size();

    uint64_t id = generateValidID ? m_nextInstanceId++ : kInvalidInstanceId;
    RtInstance* newInstance = new RtInstance(reference, id, instanceIdx);
    newInstance->m_isCreatedByRenderer = true;
    m_instances.push_back(newInstance);
    notifySceneChanged();

    // Renderer-created clones (view model, player model, ray-portal virtual instances) deliberately
    // skip onInstanceAdded, so BlasEntry::linkInstance is never called for them and
    // updateBufferCache's propagation will not reach them. Derive the indices straight from the BLAS
    // instead of trusting the indices copied from the reference instance.
    newInstance->syncBufferIndicesFromBlas();

    return newInstance;
  }

  // NV-DXVK [perf] 2026-08-07: THE READ SIDE of processInstanceBuffers, split
  // out so it can run once per DRAW instead of once per INSTANCE.
  //
  // Every value here is a pure read of blas.modifiedGeometryData, so this is a
  // pure function of the BlasEntry. It is called from computeDrawScopedState
  // (default) or per instance when rtx.hoistSurfaceBufferBinding is off. See
  // that option for why per-draw is keyless and safe while a per-BLAS cache
  // keyed on frameLastUpdated is neither.
  InstanceManager::SurfaceBufferBinding InstanceManager::resolveSurfaceBufferBinding(const BlasEntry& blas) {
    SurfaceBufferBinding b;
    b.positionBufferIndex = blas.modifiedGeometryData.positionBufferIndex;
    b.positionOffset = blas.modifiedGeometryData.positionBuffer.offsetFromSlice();
    b.positionStride = blas.modifiedGeometryData.positionBuffer.stride();
    b.previousPositionBufferIndex = blas.modifiedGeometryData.previousPositionBufferIndex;
    b.normalBufferIndex = blas.modifiedGeometryData.normalBufferIndex;
    b.normalOffset = blas.modifiedGeometryData.normalBuffer.offsetFromSlice();
    b.normalStride = blas.modifiedGeometryData.normalBuffer.stride();
    b.normalFormat = blas.modifiedGeometryData.normalBuffer.vertexFormat();
    b.color0BufferIndex = blas.modifiedGeometryData.color0BufferIndex;
    b.color0Offset = blas.modifiedGeometryData.color0Buffer.offsetFromSlice();
    b.color0Stride = blas.modifiedGeometryData.color0Buffer.stride();
    b.texcoordBufferIndex = blas.modifiedGeometryData.texcoordBufferIndex;
    b.texcoordOffset = blas.modifiedGeometryData.texcoordBuffer.offsetFromSlice();
    b.texcoordStride = blas.modifiedGeometryData.texcoordBuffer.stride();
    b.texcoordBoundsBufferIndex = blas.modifiedGeometryData.texcoordBoundsBufferIndex;
    b.texcoordBoundsOffset = blas.modifiedGeometryData.texcoordBoundsBuffer.offsetFromSlice();
    b.texcoordBoundsStride = blas.modifiedGeometryData.texcoordBoundsBuffer.stride();
    b.particlePickingBufferIndex = static_cast<uint16_t>(blas.modifiedGeometryData.particlePickingBufferIndex);
    b.particlePickingPrimitivesPerParticle = blas.modifiedGeometryData.particlePickingPrimitivesPerParticle;
    b.indexBufferIndex = blas.modifiedGeometryData.indexBufferIndex;
    b.indexStride = blas.modifiedGeometryData.indexBuffer.stride();
    // NV-DXVK: derive texcoordEncoding from the BUFFER's actual vertex
    // format here — the ground truth of how the bytes are stored.
    // Previously the encoding was set later from
    // drawCall.getTransformData().texcoordEncoding (VS-ISGN-derived).
    // That broke when the same BLAS was referenced by draws of multiple
    // VS classes (geometry-hash dedup): the BLAS's texcoord buffer is
    // built from one VS's VB, but later draws with a different VS class
    // would overwrite the encoding to a value that doesn't match the
    // buffer. Probe 8 confirmed surfaces ending up with stride=20
    // (R32G32_FLOAT layout) AND encoding=1 (TF2BspUintPacked decode) —
    // an impossible combination producing 8000-range garbage UVs from
    // float-bit reinterpretation. Tying encoding to buffer.vertexFormat()
    // makes the two always consistent because they come from the same
    // source.
    const VkFormat tcFmt = blas.modifiedGeometryData.texcoordBuffer.defined()
        ? blas.modifiedGeometryData.texcoordBuffer.vertexFormat()
        : VK_FORMAT_UNDEFINED;
    b.texcoordEncoding =
        (tcFmt == VK_FORMAT_R32G32_UINT || tcFmt == VK_FORMAT_R32G32_SINT)
        ? RtSurface::TexcoordEncoding::TF2BspUintPacked
        : RtSurface::TexcoordEncoding::Float;
    // NV-DXVK: propagate lightmap-UV presence so surface_interaction can
    // read TEXCOORD1 from the second 8-byte slot the interleaver wrote
    // alongside TEXCOORD0. The flag is the single source of truth for
    // both the per-hit interpolation gate and the material code's
    // lightmap-sampler UV lookup.
    b.hasLightmap = blas.modifiedGeometryData.hasTexcoord1;
    // NV-DXVK: TF2 worldspace VGUI extras — the slang VGUI evaluator reads
    // 8 floats per vertex starting at element index vguiOffset. Both fields
    // were stamped by RtxGeometryUtils::processGeometryBuffers (slow path)
    // when input.vguiLayoutEnable was true; a non-VGUI surface sees
    // hasVgui=false and the dispatch in opaque_surface_material_interaction
    // is skipped.
    b.isVgui = blas.modifiedGeometryData.hasVgui;
    b.vguiOffset = blas.modifiedGeometryData.vguiOffset;
    // NV-DXVK: 3 VGUI structured-buffer bindless indices. Truncating to
    // uint16_t is safe because BindlessResourceManager::kMaxBindlessResources
    // is 64K (matches uint16_t range). kSurfaceInvalidBufferIndex (UINT32_MAX)
    // truncates to 0xFFFF, which the slang side compares against
    // BINDING_INDEX_INVALID(0xFFFF) — see surface_interaction.slangh:853 for
    // the same convention applied to indexBufferIndex.
    b.vguiFontBoundsBufferIndex =
        uint16_t(blas.modifiedGeometryData.vguiFontBoundsBufferIndex);
    b.vguiImgBoundsBufferIndex =
        uint16_t(blas.modifiedGeometryData.vguiImgBoundsBufferIndex);
    b.vguiStylesBufferIndex =
        uint16_t(blas.modifiedGeometryData.vguiStylesBufferIndex);
    return b;
  }

  // NV-DXVK [perf] 2026-08-07: THE WRITE SIDE. Unchanged in count and
  // destination -- every instance still gets every field written every frame.
  // Only the DERIVATION of the values moved (see resolveSurfaceBufferBinding).
  void InstanceManager::applySurfaceBufferBinding(const SurfaceBufferBinding& binding,
                                                  RtInstance& currentInstance) const {
    currentInstance.surface.positionBufferIndex = binding.positionBufferIndex;
    currentInstance.surface.positionOffset = binding.positionOffset;
    currentInstance.surface.positionStride = binding.positionStride;
    currentInstance.surface.previousPositionBufferIndex = binding.previousPositionBufferIndex;
    currentInstance.surface.normalBufferIndex = binding.normalBufferIndex;
    currentInstance.surface.normalOffset = binding.normalOffset;
    currentInstance.surface.normalStride = binding.normalStride;
    currentInstance.surface.normalFormat = binding.normalFormat;
    currentInstance.surface.color0BufferIndex = binding.color0BufferIndex;
    currentInstance.surface.color0Offset = binding.color0Offset;
    currentInstance.surface.color0Stride = binding.color0Stride;
    currentInstance.surface.texcoordBufferIndex = binding.texcoordBufferIndex;
    currentInstance.surface.texcoordOffset = binding.texcoordOffset;
    currentInstance.surface.texcoordStride = binding.texcoordStride;
    currentInstance.surface.texcoordEncoding = binding.texcoordEncoding;
    currentInstance.surface.texcoordBoundsBufferIndex = binding.texcoordBoundsBufferIndex;
    currentInstance.surface.texcoordBoundsOffset = binding.texcoordBoundsOffset;
    currentInstance.surface.texcoordBoundsStride = binding.texcoordBoundsStride;
    currentInstance.surface.particlePickingBufferIndex = binding.particlePickingBufferIndex;
    currentInstance.surface.particlePickingPrimitivesPerParticle = binding.particlePickingPrimitivesPerParticle;
    currentInstance.surface.indexBufferIndex = binding.indexBufferIndex;
    currentInstance.surface.indexStride = binding.indexStride;
    currentInstance.surface.hasLightmap = binding.hasLightmap;
    currentInstance.surface.isVgui = binding.isVgui;
    currentInstance.surface.vguiOffset = binding.vguiOffset;
    currentInstance.surface.vguiFontBoundsBufferIndex = binding.vguiFontBoundsBufferIndex;
    currentInstance.surface.vguiImgBoundsBufferIndex = binding.vguiImgBoundsBufferIndex;
    currentInstance.surface.vguiStylesBufferIndex = binding.vguiStylesBufferIndex;
  }

  // NV-DXVK [Phase2b]: ordered-tail application of a worker-recorded op. Reads
  // and writes m_spatialCacheHash HERE, at apply time, so multi-op chains on one
  // instance (move-then-move across cameras, migration erase-then-insert) resolve
  // exactly like the inline code did. Single-threaded by contract (the tail).
  void InstanceManager::applyDeferredSpatialOp(const DeferredSpatialOp& op) {
    RtInstance* inst = op.instance;
    if (op.kind != DeferredSpatialOp::Kind::kDecalOrder
        && (inst == nullptr || op.targetBlas == nullptr || inst->isUnlinkedForGC()
            || inst->getBlas() != op.targetBlas)) {
      // A map op is valid only while its target still owns the instance. This
      // guards the invariant at the single write gateway: violating it would
      // put the pointer in one map while destruction erases it from another.
      ONCE(Logger::err("[Shard2b] rejected deferred spatial op after BLAS ownership changed"));
      if (inst != nullptr)
        inst->m_spatialOpPendingFrame = kInvalidFrameIndex;
      return;
    }
    switch (op.kind) {
      case DeferredSpatialOp::Kind::kMove:
        inst->m_spatialCacheHash = op.targetBlas->getSpatialMap().move(
            inst->m_spatialCacheHash, op.centroid, op.transform, inst, op.stablePropId,
            op.precomputedMatrixHash, inst->m_frameLastUpdated);
        break;
      case DeferredSpatialOp::Kind::kInsert:
        inst->m_spatialCacheHash = op.targetBlas->getSpatialMap().insert(
            op.centroid, op.transform, inst, op.stablePropId);
        break;
      case DeferredSpatialOp::Kind::kDecalOrder:
        assignDecalSortOrder(*inst);
        break;
    }
    inst->m_spatialOpPendingFrame = kInvalidFrameIndex;
  }

  // NV-DXVK [Phase2b]: CS-record-step surface buffer rebind — same body as the
  // non-hoisted processInstanceBuffers path, reading the post-bake,
  // post-updateBufferCache BlasEntry directly. See the declaration comment.
  void InstanceManager::bindInstanceBuffersFromBlas(const BlasEntry& blas, RtInstance& instance) const {
    applySurfaceBufferBinding(resolveSurfaceBufferBinding(blas), instance);
  }

  // NV-DXVK [Phase2b]: CS-record-step billboard stage. The eligibility gate ran
  // (and passed) on the worker — this replays only the creation, whose buffer
  // reads are positional and whose m_billboards appends are CS-domain.
  bool InstanceManager::runBillboardStage(RtInstance& instance, const Vector3& cameraDir) {
    if (instance.testCategoryFlags(InstanceCategories::Beam)) {
      createBeams(instance);
    } else if (!instance.surface.alphaState.isDecal) {
      createBillboards(instance, cameraDir);
    }
    return instance.m_billboardCount != 0;
  }

  // NV-DXVK [Phase2b]: CS-record-step replay of the deferred OMM half of the
  // updateInstance event fanout. Selects handlers by the
  // skippableWhenNoPendingOmmWork contract — the same discriminator the worker
  // used to defer them — so a future third handler routes itself by what it
  // declared, not by name.
  void InstanceManager::fireDeferredOmmCallbacks(RtInstance& instance, const DrawCallState& drawCall,
                                                 const MaterialData& materialData, bool hasTransformChanged,
                                                 bool hasPreviousPositions, bool isFirstUpdateThisFrame) {
    for (auto& event : m_eventHandlers) {
      if (!event.skippableWhenNoPendingOmmWork) {
        continue;
      }
      event.onInstanceUpdatedCallback(instance, drawCall, &materialData, hasTransformChanged,
                                      hasPreviousPositions, isFirstUpdateThisFrame);
    }
  }

  void InstanceManager::processInstanceBuffers(const BlasEntry& blas, const DrawScopedState& drawState,
                                               RtInstance& currentInstance) const {
    // REBIND, NEVER SKIPPED. This is not a read the instance state key covers:
    // buffer identity is not an input to computeDrawStateKey, and
    // Map(WRITE_DISCARD) renames the slice on ~94% of draws, so geometry that
    // hashes identically lives in a different allocation every frame. See the
    // call site in updateInstance.
    if (RtxOptions::hoistSurfaceBufferBinding()) {
      applySurfaceBufferBinding(drawState.buffers, currentInstance);
    } else {
      applySurfaceBufferBinding(resolveSurfaceBufferBinding(blas), currentInstance);
    }

    // NV-DXVK [perf] 2026-08-07: THE THREE BLOCKS BELOW ARE GATED, AND TWO OF
    // THEM WERE NOT.
    //
    // They are first-sighting censuses: each keeps a static set of tuples it
    // has already logged and emits one line per new one. They saturate within
    // the first second of a run and then spend the rest of it re-proving that
    // they have nothing to say -- but the SET OPERATION runs regardless, once
    // per instance, ~15,500 times a frame on dxvk-cs. [TC1Surface] additionally
    // took a std::mutex on every one of those.
    //
    // That is the same shape as the accel manager's world-extent census
    // (unconditional per-instance std::mutex, 8,375x/frame), which cost ~4 ms.
    // It is NOT the shape of the relaxed-atomic counters gated the same day,
    // which returned zero -- see rtx.logSurfaceGeomDiag for why the two are
    // different by two orders of magnitude and must not be reasoned about
    // together.
    //
    // The gate wraps KEY CONSTRUCTION, MUTEX AND CONTAINER, not just the emit.
    // Gating only the Logger::info leaves the entire cost in place; that was
    // the defect in the world-extent census's own gate.
    if (!RtxOptions::logSurfaceGeomDiag()) {
      return;
    }

  }

  // Returns true if the instance was modified
  bool InstanceManager::applyDeveloperOptions(RtInstance& currentInstance, const DrawCallState& drawCall) {
    if (!RtxOptions::enableInstanceDebuggingTools()) {
      return false;
    }

    if ((
      currentInstance.m_instanceVectorId >= RtxOptions::instanceOverrideInstanceIdx() &&
      currentInstance.m_instanceVectorId < RtxOptions::instanceOverrideInstanceIdx() + RtxOptions::instanceOverrideInstanceIdxRange())) {

      if (RtxOptions::instanceOverrideSelectedInstancePrintMaterialHash())
        Logger::info(str::format("Draw Call Material Hash: ", drawCall.getMaterialData().getHash()));

      // Apply world offset
      Vector3 worldOffset = RtxOptions::instanceOverrideWorldOffset();
      currentInstance.teleportWithHistory(translationMatrix(worldOffset));
      notifySceneChanged();

      return true;
    }

    return false;
  }

  void InstanceManager::bindMaterial(RtInstance& instance, const RtSurfaceMaterial& material, const uint32_t indexInCache) {
    if (material.getType() == RtSurfaceMaterialType::Opaque) {
      instance.m_albedoOpacityTextureIndex = material.getOpaqueSurfaceMaterial().getAlbedoOpacityTextureIndex();
      instance.m_samplerIndex = material.getOpaqueSurfaceMaterial().getSamplerIndex();
    } else if (material.getType() == RtSurfaceMaterialType::RayPortal) {
      instance.m_albedoOpacityTextureIndex = material.getRayPortalSurfaceMaterial().getMaskTextureIndex();
      instance.m_samplerIndex = material.getRayPortalSurfaceMaterial().getSamplerIndex();
      instance.m_secondaryOpacityTextureIndex = material.getRayPortalSurfaceMaterial().getMaskTextureIndex2();
      instance.m_secondarySamplerIndex = material.getRayPortalSurfaceMaterial().getSamplerIndex2();
    }

    instance.m_vkInstance.instanceCustomIndex = (instance.m_vkInstance.instanceCustomIndex & ~(surfaceMaterialTypeMask << CUSTOM_INDEX_MATERIAL_TYPE_BIT));
    instance.m_vkInstance.instanceCustomIndex |= ((uint32_t)material.getType() << CUSTOM_INDEX_MATERIAL_TYPE_BIT);

    // Fetch the material from the cache.
    //
    // NV-DXVK [perf]: ResourceCache::find is an unordered_map lookup keyed on the
    // whole RtSurfaceMaterial, and this runs once per INSTANCE per frame
    // (~15,500x). The only caller has just come out of createSurfaceMaterial,
    // which resolved that exact index and hands it back through out_indexInCache
    // -- both refer to m_surfaceMaterialCache, so the lookup was re-deriving a
    // value the caller already held. Same shape as the other wins in the v5
    // handoff: not a faster lookup, no lookup.
    if (indexInCache != UINT32_MAX) {
      instance.surface.surfaceMaterialIndex = indexInCache;
    } else {
      m_pResourceCache->find(material, instance.surface.surfaceMaterialIndex);
    }
  }

  // Updates the state of the instance with the draw call inputs
  // It handles multiple draw calls called for a same instance within a frame
  // To be called on every draw call


  // NV-DXVK [Perf.FastInst]: exact counters for the rtx.fastInstanceUpdate path.
  // Relaxed atomics only -- the shape measured at ~zero cost, NOT the per-instance
  // mutex shape rtx.logMapGate's note documents at multiple ms. One warn line
  // every 300 frames, from whichever thread wins the CAS.
  namespace {
    enum FastInstReason : uint32_t {
      kFastNotAllowed  = 0,  // drawState.fastPathAllowed false (option off / eye / option-flip frame)
      kFastKeyMiss     = 1,  // instance state key mismatch (genuine state change or fresh instance)
      kFastCreated     = 2,  // first frame after creation (teleport path)
      kFastPop         = 3,  // excluded population (viewmodel/player/unordered/decal/skinned/portal/gun)
      kFastBitsMiss    = 4,  // per-draw fast bits changed (winding/parity/subview/rt-target)
      kFastXformMiss   = 5,  // objectToWorld bytes changed
      kFastSpatialMiss = 6,  // SpatialMap not provably in sync
      kFastMaskMiss    = 7,  // mask unreconstructable (was hidden, now visible)
      kFastReasonCount = 8
    };
  }

  // Flowing liquids move their texture and work out their opacity in the shader (rtx_uv_distortion.h);
  // a map baked from the texture's own alpha would freeze them solid. A function of its own because
  // an `if` in updateInstance renames its thread_locals, which a live patch cannot do.
  static CategoryFlags withoutBakedOpacity(CategoryFlags flags, bool isFlowingLiquid) {
    if (isFlowingLiquid) {
      flags.set(InstanceCategories::IgnoreOpacityMicromap);
    }
    return flags;
  }


  void InstanceManager::updateInstance(RtInstance& currentInstance,
                                       const CameraManager& cameraManager,
                                       const BlasEntry& blas,
                                       const DrawCallState& drawCall,
                                       MaterialData& materialData,
                                       const DrawScopedState& drawState,
                                       const FanoutSplit* split,
                                       const SpatialKeyHint& keyHint) {

    // NV-DXVK [Phase2b]: open this call's per-instance deferred-ops record. The
    // divergence sites below (buffer bind, billboard stage, OMM fanout) write
    // into it; the CS record step replays it after the bake. One entry per
    // updateInstance call keeps fanout placements' event args exact.
    if (inShardedInstancePhase()) {
      t_shardPhase.info->pendingOps.push_back(
          ShardedDrawInfo::PendingInstanceOps { &currentInstance });
      t_shardPhase.currentOps = &t_shardPhase.info->pendingOps.back();
    }
    // NV-DXVK [sticky IgnoreAntiCulling]: preserve IgnoreAntiCulling across
    // shader-variant draws that update the same RtInstance within a frame.
    // The mountain mesh is drawn with multiple d3d11 shader variants (e.g.
    // VS_c10aa, VS_2f543cd, VS_2904d2 SHA1 prefixes for the same logical
    // shader). Only the variants that pass SetSkyCategoryFromCb2's reproject
    // gate carry IgnoreAntiCulling on dcs; non-reproject variants arrive
    // with the flag unset, and an unconditional assignment would clobber
    // the flag that an earlier draw set this same frame. OR-preserving
    // means: once any draw this frame tagged the instance as sub-view,
    // it stays tagged for the whole frame's GC pass.
    const CategoryFlags prevFlags = currentInstance.m_categoryFlags;
    currentInstance.m_categoryFlags = withoutBakedOpacity(drawCall.getCategoryFlags(),
      !drawCall.getMaterialData().hasScreenSpaceEmissive && drawCall.getMaterialData().screenSpaceEmissiveMaskTexture.isValid() &&
      !drawState.alphaState.isStillUnlitSheet);   // its texture stands still, and where that is clear nothing shows
    if (prevFlags.test(InstanceCategories::IgnoreAntiCulling)) {
      currentInstance.m_categoryFlags.set(InstanceCategories::IgnoreAntiCulling);
    }

    // NV-DXVK [fanout split]: a split placement is a plain single-placement
    // surface. Clearing instancesToObject is what makes AccelManager take the
    // ordinary addBlas path instead of addPointInstancerBlas, and what makes
    // RtSurface::writeGPUData use surface.objectToWorld directly instead of
    // deriving a transform from (surfaceIndex - surfaceIndexOfFirstInstance).
    // surfaceIndexOfFirstInstance is reset alongside it so an RtInstance that was
    // a point instancer before the option was toggled cannot keep a stale base
    // slot; writeGPUData's PI branch needs BOTH to be set.
    currentInstance.surface.fadeDistance = split != nullptr ? split->fadeDistance : 0.0f;
    if (split != nullptr) {
      currentInstance.surface.instancesToObject = nullptr;
      currentInstance.surface.surfaceIndexOfFirstInstance = SIZE_MAX;
    } else if (currentInstance.surface.instancesToObject != drawCall.getTransformData().instancesToObject) {
      // shared_ptr: the RtInstance co-owns the transform vector, so it cannot
      // dangle once the draw-call source releases its reference. Compared first
      // so a steady-state draw does not pay the refcount round trip.
      currentInstance.surface.instancesToObject = drawCall.getTransformData().instancesToObject;
    }

    // NV-DXVK: flag sub-view (3D-skybox) geometry so WriteGPUData negates its
    // shading normal — corrects the reproject's inverted-winding normal flip that
    // leaves the distant mountains facing away from the sun (N·L<0 -> black).
    // Gate widened to isSubView OR isSubViewSkybox (the dome is tagged the latter
    // and may not carry isSubView at instance time).
    const bool svFlip = drawCall.getTransformData().isSubView || drawCall.getTransformData().isSubViewSkybox;
    currentInstance.surface.flipShadingNormal = RtxOptions::flipSubViewSkyboxNormals() && svFlip;

    // NV-DXVK [Stable prop ID]: mirror the drawCall's per-prop identity onto
    // the instance so subsequent spatial-map operations from onTransformChanged
    // and teleport (which see no drawCall reference) can use the same cache
    // key. ONLY OVERWRITE WHEN NON-ZERO — a non-reproject draw variant for
    // the same logical mountain arrives with stablePropId=0; clobbering the
    // existing non-zero value would erase the SpatialMap entry at the propId
    // slot (via move(oldHash=propIdA, overrideHash=0) → erase+insert at
    // matrix-hash slot), guaranteeing the next frame's propId lookup misses.
    //
    // NV-DXVK [fanout split]: mirror the SPLIT's identity, not the batch's.
    // Inheriting the batch id would be actively wrong — it names whichever prop
    // was element [0] when the draw was submitted, and it rolls every frame. 0
    // here means "no engine handle available", which leaves the instance on
    // matrix-bytes keying, matching what findSimilarInstance looked it up with.
    const uint64_t incomingStablePropId = split != nullptr
      ? split->stablePropId
      : drawCall.getTransformData().stablePropId;
    if (split != nullptr) {
      // Assign UNCONDITIONALLY for a split placement, including 0. The
      // non-zero-only guard above exists because a second, non-reproject draw
      // variant of the same mountain arrives with propId 0 and would erase a good
      // entry — that hazard does not exist here (a placement's id comes from one
      // source and does not vary between variants), and keeping a stale id after
      // the engine handles stopped being available would be strictly worse: the
      // instance would sit in the map under an id that findSimilarInstance is no
      // longer looking up with. m_stablePropId must always equal what the lookup
      // used, or the entry is orphaned until GC.
      currentInstance.m_stablePropId = incomingStablePropId;
    } else if (incomingStablePropId != 0) {
      currentInstance.m_stablePropId = incomingStablePropId;
    }

    // setFrameLastUpdated() must be called first as it resets instance's state on a first call in a frame
    const bool isFirstUpdateThisFrame = currentInstance.setFrameLastUpdated(m_device->getCurrentFrameId());

    // Full instance processing always goes through the dynamic draw path this frame.
    currentInstance.surface.isPreservePath = false;

    // These can change in the Runtime UI so need to check during update
    currentInstance.m_isHidden = currentInstance.testCategoryFlags(InstanceCategories::Hidden);
    currentInstance.m_isEngineListed = drawCall.getTransformData().isEngineListed;
    currentInstance.m_isPlayerModel = currentInstance.testCategoryFlags(InstanceCategories::ThirdPersonPlayerModel);
    currentInstance.m_isWorldSpaceUI = currentInstance.testCategoryFlags(InstanceCategories::WorldUI);

    // Hide the sky instance since it is not raytraced.
    // Sky mesh and material are only good for capture and replacement purposes.
    if (drawCall.cameraType == CameraType::Sky) {
      currentInstance.m_isHidden = true;
    }

    // Register camera
    bool isNewCameraSet = currentInstance.registerCamera(drawCall.cameraType, m_device->getCurrentFrameId());

    const bool overridePreviousCameraUpdate = isNewCameraSet &&
      (drawCall.cameraType == CameraType::Main ||
       // Don't overwrite transform from when the instance was seen with the main camera
       !currentInstance.isCameraRegistered(CameraType::Main));

    // NV-DXVK [perf] 2026-08-07: was calculateAlphaState(drawCall, materialData)
    // here, once per placement. It is a pure function of those two, neither of
    // which varies across a draw's placements, so it is now computed once per
    // draw in computeDrawScopedState. Bound by reference: it is copied wholesale
    // into surface.alphaState further down, and that copy is the only consumer
    // that needs its own storage.
    const RtSurface::AlphaState& alphaState = drawState.alphaState;
    bool hasTransformChanged = false;
    bool hasPreviousPositions = false;
    // NV-DXVK [perf] sec 4c: result of the single per-instance state-key compare,
    // set in the `surf` block below and read again by the event-fanout gate at the
    // bottom. Defaults false so any path that does not reach the compare (e.g.
    // !isFirstUpdateThisFrame with overridePreviousCameraUpdate) runs both blocks.
    bool instStateUnchanged = false;

    if (!isFirstUpdateThisFrame) {
      // This is probably the same instance, being drawn twice!  Merge it
      mergeInstanceHeuristics(currentInstance, drawCall, alphaState);
    }
    

    // NV-DXVK [perf] handoff v5 sec 4c -- THE `surf` SKIP WAS INVESTIGATED AND IS
    // NOT AVAILABLE. Recorded here so it is not re-attempted.
    //
    // 4c proposes an exact change-detector over this block's inputs, on the
    // grounds that it is gated on isFirstUpdateThisFrame (99%) with matChg=0%,
    // and that "its inputs are enumerable". The inputs are enumerable. The
    // block is not skippable anyway, for two structural reasons that no amount
    // of key-auditing fixes:
    //
    //   (1) IT IS NOT ASSIGNMENT-ONLY. It promotes currentInstance.m_isHidden in
    //       two places -- the matTf2Fog hide and the sourcePsWritesCoverageMask
    //       hide further down. `entry` RESETS m_isHidden every frame from the
    //       Hidden category flag, and `flags` later reads it to force the
    //       instance mask to 0. Skipping this block therefore un-hides the TF2
    //       fog-pipeline surfaces and the SV_Coverage sky overlay -- both
    //       previously-diagnosed visual bugs, silently reintroduced.
    //
    //   (2) ITS OUTPUT LEGITIMATELY CHANGES EVERY FRAME. surface.objectPickingValue
    //       is assigned drawCall.drawCallID, and that is a PER-FRAME draw counter
    //       (D3D11Rtx::m_drawCallID, reset by resetDrawCallID() and accumulated
    //       across deferred contexts each frame). So a "nothing changed" key is
    //       false by construction: include drawCallID and the detector never
    //       fires, exclude it and objectPickingValue freezes, breaking picking.
    //
    // Closing 4c for this stage means RESTRUCTURING it -- hoisting the two
    // m_isHidden promotions and the picking-value assignment out of the skipped
    // region -- not gating it. At 0.167 us/inst floor-corrected (~2.6 ms) that is
    // worth doing, but it is a redesign with its own verification, not the
    // key-audit 4c describes. The cheap wins inside the block (the two probe
    // latches below) were taken instead.
    //
    // Updates done only once a frame unless overriden due to an explicit state
    if (isFirstUpdateThisFrame || overridePreviousCameraUpdate) {

      if (isFirstUpdateThisFrame) {
        // NV-DXVK [perf] 2026-08-07 (v4): THE KEY TEST IS HOISTED ABOVE THIS
        // PREAMBLE. It used to sit ~55 lines below, so everything here ran on
        // every instance even when the guard then decided nothing had changed.
        //
        // WHY v1-v3 ALL FAILED (see the block below, kept intact): each tried to
        // make the KEY cheaper. The key is already down to a 16-byte hash of two
        // registers -- ~10 ns, ~0.15 ms/frame over 15.5k instances -- so it was
        // never the cost. [Perf.UpdInst] 18:37 measures `surf` at ~4.0 ms/frame
        // (probe-corrected) with surfSkip=99%, and that 4 ms is THIS preamble:
        // processInstanceBuffers plus four hash getters, on 99% of instances
        // (first=99%). matChg=0% in every capture ever taken, so the two
        // material hashes are recomputed 15.5k times a frame to produce a value
        // that has never once differed. The guard was simply a dozen lines too
        // late.
        //
        // SAFETY. Every read below is an input to computeDrawStateKey, so a
        // matching key proves each would reproduce its current value -- skipping
        // preserves the last-written m_materialHash / m_materialDataHash /
        // m_texcoordHash / m_indexHash rather than leaving them stale, because a
        // change in any of them changes the key and therefore cannot be skipped.
        //
        // hasMaterialChanged is the ONE exception and is NOT a pure function of
        // the key: it is an edge signal (old != new), so a frame that legitimately
        // set it true is followed by frames whose key matches. Leaving it latched
        // would report a material change every frame forever after. It is cleared
        // explicitly on the skip path. That asymmetry is why this is written as
        // if/else rather than an early-out around the block.
        const bool instKeyEligible = drawState.keyEligible;
        const XXH64_hash_t instStateKey = instKeyEligible
          ? mixInstStateKey(drawState.stateKey, currentInstance.m_categoryFlags)
          : kEmptyHash;
        instStateUnchanged = instKeyEligible && (instStateKey == currentInstance.m_instStateKey);
        currentInstance.m_instStateKey = instStateKey;

        // NV-DXVK [perf] fastInstanceUpdate -- THE DIRTY-LIST REALISATION of the
        // [Perf.UpdInst] REDUNDANT=97% finding (rtx.conf ~1690-1950). The visits
        // themselves cannot be avoided (the game re-draws everything), but a
        // visit whose EVERY input is provably unchanged can exit after the
        // handful of writes that are genuinely per-frame, instead of walking the
        // remaining ~600 lines of derivations, probe gates and flag routing to
        // rewrite identical bytes. The recorded stage baseline this attacks:
        // tail 4.0 + xform 3.7 + surf-residual + flags + entry probes.
        //
        // WHAT PROVES "UNCHANGED": the same m_instStateKey digest that already
        // authorises the surf/tail skips (now also carrying cameraType), PLUS
        // m_fastDrawBits for the unkeyed flags-stage inputs, PLUS a byte-compare
        // of the incoming objectToWorld, PLUS the SpatialMap sync proof (the
        // m_stablePropId caveat recorded in rtx.conf: a propId that moved while
        // the transform did not leaves the map on a stale key -- caught here
        // because entry's mirror already updated m_stablePropId, so the
        // cacheHash==propId test fails and the full path re-files). Runtime
        // option flips are handled by fastPathOptionsStable() forcing one full
        // frame. Populations with genuine per-frame side effects (viewmodel
        // candidate list, player-model list, billboard/beam regeneration, decal
        // sort order, skinned prev-positions, RayPortal, the [ZigGun] probe tag)
        // never take it.
        //
        // WHAT THE FAST PATH STILL DOES: everything the guards' own notes name
        // as per-frame -- the buffer rebind (slice renaming), liveness/camera
        // (already done in entry), picking value, isInsideFrustum, prev-transform
        // advance, textureTransform/clipPlane copies (present in no key), the
        // m_isHidden promotions (entry resets the flag every frame, so they must
        // re-apply), and the NON-skippable event handlers (OMM bookkeeping).
        if (drawState.fastPathAllowed) {
          const uint32_t fastFid = m_device->getCurrentFrameId();
          uint32_t fastReject = kFastReasonCount;   // sentinel: eligible so far
          if (!instStateUnchanged) {
            fastReject = kFastKeyMiss;
          } else if (currentInstance.isCreatedThisFrame(fastFid)) {
            fastReject = kFastCreated;
          } else if (drawCall.cameraType == CameraType::ViewModel
                     || currentInstance.m_isPlayerModel
                     || currentInstance.m_isUnordered
                     || currentInstance.surface.alphaState.isDecal
                     || materialData.getType() == MaterialDataType::RayPortal
                     || blas.modifiedGeometryData.previousPositionBuffer.defined()
                     // the [ZigGun] diagnostic re-tags its instance every frame
                     || drawCall.getTransformData().vertexShaderHash == 0x292b6ba0d1854f28ull) {
            fastReject = kFastPop;
          } else if (drawState.fastDrawBits != currentInstance.m_fastDrawBits) {
            fastReject = kFastBitsMiss;
          } else {
            const Matrix4& fastO2W = split != nullptr
              ? split->objectToWorld
              : drawCall.getTransformData().objectToWorld;
            if (memcmp(fastO2W.data, currentInstance.surface.objectToWorld.data, sizeof(Matrix4)) != 0) {
              // Also naturally catches the WorldMatte background-offset case:
              // the stored matrix carries the offset, the incoming one does not.
              fastReject = kFastXformMiss;
            } else {
              const bool spatialInSync = currentInstance.m_isCreatedByRenderer
                || (currentInstance.m_stablePropId != 0
                      ? currentInstance.m_spatialCacheHash == static_cast<XXH64_hash_t>(currentInstance.m_stablePropId)
                      // keyHint.hash is XXH64 of THIS frame's composed
                      // first-instance matrix (findSimilarInstance's exact
                      // stage), so equality with the stored cache key proves the
                      // map entry matches this frame's key -- including the
                      // instancesToObject[0] contents the base-matrix memcmp
                      // above cannot see. Collision-bumped entries never match
                      // and simply stay on the full path.
                      : (keyHint.isUsable() && keyHint.hash == currentInstance.m_spatialCacheHash));
              if (!spatialInSync) {
                fastReject = kFastSpatialMiss;
              }
            }
          }

          if (fastReject == kFastReasonCount) {
            // Re-derive the per-frame m_isHidden promotions. Entry already reset
            // the flag from the Hidden category and applied the Sky-camera hide;
            // the material-driven promotions live in the (skipped) switch below
            // and only ever promote to true, so re-running them here is exactly
            // the slow path's net effect. All writes in this block are values the
            // slow path would derive identically, so falling through to the full
            // path afterwards (the mask case below) is harmless.
            currentInstance.m_materialType = materialData.getType();
            bool fastHidden = currentInstance.m_isHidden;
            if (currentInstance.m_materialType == MaterialDataType::Opaque) {
              const auto& fastOmd = materialData.getOpaqueMaterialData();
              if (fastOmd.getIsUnlitOutput()) {
                currentInstance.surface.isMatte = true;
              }
              const bool fastIgnoreAC = currentInstance.testCategoryFlags(InstanceCategories::IgnoreAntiCulling);
              const bool fastTf2Fog = fastOmd.getTf2SkyboxFog();
              const bool fastFogEnabled = RtxOptions::enableTf2SkyboxCloudFog();
              currentInstance.surface.isTf2SkyboxFog = fastIgnoreAC && fastTf2Fog && fastFogEnabled;
              if (fastTf2Fog && !fastFogEnabled) {
                fastHidden = true;
              }
              if (drawCall.getMaterialData().sourcePsWritesCoverageMask) {
                fastHidden = true;
              }
              currentInstance.m_isSubsurface = fastOmd.getSubsurfaceDiffusionProfile();
            }
            if (fastHidden) {
              currentInstance.m_isHidden = true;
              currentInstance.m_vkInstance.mask = 0;
            } else if (currentInstance.m_vkInstance.mask == 0) {
              // Was hidden (or never masked), now visible: the mask bits must be
              // re-derived by the full routing chain -- retention cannot
              // reconstruct them from 0.
              fastReject = kFastMaskMiss;
            }
          }

          if (fastReject == kFastReasonCount) {
            // COMMIT the fast update: only the genuinely per-frame writes.
            // NV-DXVK [Phase2b]: on a worker the surface buffer binding is
            // deferred to the CS record step — the bake that decides which
            // bindless slots this geometry holds only runs there (see the spec
            // Sec 3.4).
            if (inShardedInstancePhase()) {
              t_shardPhase.currentOps->bindBuffers = true;
            } else {
              processInstanceBuffers(blas, drawState, currentInstance);
            }
            currentInstance.surface.hasMaterialChanged = false;
            currentInstance.surface.objectPickingValue = drawCall.drawCallID;
            // Advance transform history: cur is byte-identical to the incoming
            // matrix, so prev := cur is what move() would have produced, and the
            // vkInstance transform / normal matrix / mirror parity all retain.
            currentInstance.surface.prevObjectToWorld = currentInstance.surface.objectToWorld;
            currentInstance.surface.isStatic = true;   // !(xfChg || prevPos), both provably false
            currentInstance.surface.textureTransform = drawState.textureTransform;
            currentInstance.surface.isClipPlaneEnabled = drawCall.getTransformData().enableClipPlane;
            currentInstance.surface.clipPlane = drawCall.getTransformData().clipPlane;
            currentInstance.m_billboardCount = 0;

            // Same per-handler granularity as the tail gate below: only handlers
            // that opted in to being skippable are dropped; OMM's stays live.
            // NV-DXVK [perf] 2026-08-08 (handoff d §3, fast-path floor): OMM's
            // non-skippable handler reduced, for THIS population (binding
            // unchanged + frameAge != 0 -- kFastCreated rejected new
            // instances above), to `if (needsToCalculateNumTexelsPerMicro-
            // Triangle) calculate()`. That flag lives on the RtInstance, so
            // handlers that declared the skippableWhenNoPendingOmmWork
            // contract are skipped on a member load instead of paying the
            // std::function dispatch + profile zone ~14k times a frame.
            // The flag-set case still dispatches, so pending OMM work is
            // picked up on exactly the frame it would have been before.
            {
              const bool ommPendingWork = currentInstance
                .getOpacityMicromapInstanceData().hasPendingNumTexelsCalculation();
              // NV-DXVK [Phase2b]: the surviving handlers on this path are the
              // non-skippable ones — OMM. Its callback reads buffer contents
              // (texel calc) and writes unlocked OMM maps, both CS-domain, so on
              // a worker it is deferred to the CS record step with these args.
              if (inShardedInstancePhase()) {
                if (ommPendingWork) {
                  t_shardPhase.currentOps->omm = true;
                  t_shardPhase.currentOps->evHasTransformChanged = false;
                  t_shardPhase.currentOps->evHasPreviousPositions = false;
                  t_shardPhase.currentOps->evIsFirstUpdateThisFrame = true;
                }
              } else {
              for (auto& event : m_eventHandlers) {
                if (event.skippableWhenBindingUnchanged) {
                  continue;
                }
                if (event.skippableWhenNoPendingOmmWork && !ommPendingWork) {
                  continue;
                }
                event.onInstanceUpdatedCallback(currentInstance, drawCall, &materialData,
                                                /*hasTransformChanged*/ false,
                                                /*hasPreviousPositions*/ false,
                                                /*isFirstUpdateThisFrame*/ true);
              }
              }
            }

            return;
          }

        }

        // NEVER SKIPPED -- 2026-08-07, this froze the game when it was inside the
        // else below. processInstanceBuffers is not a read the key covers: it
        // REBINDS the instance to blas's buffers, and buffer identity is not an
        // input to computeDrawStateKey. Geometry hashes identically while living
        // in a different allocation every frame -- Map(WRITE_DISCARD) renames the
        // slice on ~94% of draws (see HANDOFF_T31_RESOLVED sec 2). Skipping it
        // left instances bound to the previous frame's freed slices.
        // The "every skipped read is a key input" argument does not reach this
        // call, and it must stay outside the guard.
        // NV-DXVK [Phase2b]: NOT skipped — DEFERRED to the CS record step, which
        // rebinds after this frame's bake has settled which slots the geometry
        // holds. The 2026-08-07 freeze was a skip with NO later rebind; the
        // deferred rebind still happens every frame, before prepareSceneData
        // consumes the surface.
        if (inShardedInstancePhase()) {
          t_shardPhase.currentOps->bindBuffers = true;
        } else {
          processInstanceBuffers(blas, drawState, currentInstance);
        }

        currentInstance.m_materialType = materialData.getType();

        if (instStateUnchanged) {
          // Edge signal, not state -- see the note above. Must not latch.
          currentInstance.surface.hasMaterialChanged = false;
        } else {

          const XXH64_hash_t materialInstanceHash = materialData.getHash();
          currentInstance.m_materialDataHash = drawCall.getMaterialData().getHash();
          currentInstance.surface.hasMaterialChanged = currentInstance.m_materialHash != kEmptyHash && currentInstance.m_materialHash != materialInstanceHash;
          currentInstance.m_materialHash = materialInstanceHash;

          currentInstance.m_texcoordHash = drawCall.getGeometryData().hashes[HashComponents::VertexTexcoord];
          currentInstance.m_indexHash = drawCall.getGeometryData().hashes[HashComponents::Indices];
        }

        // NV-DXVK [perf] handoff v5 sec 4c: THE `surf` SKIP.
        //
        // Everything from here to the vsDebugId assignment below derives purely
        // from (drawCall, materialData, m_categoryFlags, alphaState) and is
        // rewritten byte-identically every frame -- matChg=0% in every capture ever
        // taken. computeSurfStateKey() digests exactly those inputs; see the note
        // above it for what each entry is justified against, and in particular for
        // which fields the two material hashes do NOT cover (that was the sec 0a
        // defect and it is the thing to re-check if a surface ever renders with
        // another draw's state).
        //
        // Reads deliberately left OUTSIDE the guard because they genuinely change
        // per frame, so a skip must not freeze them:
        //   surface.objectPickingValue <- drawCall.drawCallID, a per-frame counter
        //   surface.isInsideFrustum    <- m_isInsideFrustum, moves with the camera
        // and the two m_isHidden promotions in the Opaque case further down, which
        // `entry` resets from the Hidden category flag every frame and `flags`
        // consumes. Those stay outside entirely.
        //
        // isEmissive/isMatte are RESETS paired with promotions that live outside
        // the guard (the switch below), so skipping is consistent in both
        // directions: the promotion re-applies every frame, and the reset re-runs
        // whenever the material identity that drives the promotion changes.
        //
        // MEASURED HISTORY, so the shape is not re-litigated. v1 of this guard was
        // a NET LOSS: surf 0.211 baseline -> 0.250 us/inst at surfSkip=99%. v2
        // shrank the key from 152 bytes and deleted four dead variant reads from
        // the switch below, reaching 0.233 -- better, still a loss. The cause was
        // never the hashing; it is that this block's ~25 writes go SEQUENTIALLY
        // into one hot RtSurface while any key must READ from four scattered
        // objects (LegacyMaterialData, DrawCallTransforms, the MaterialData
        // variant, GeometryHashes). A detector that touches more memory than the
        // work it skips cannot win on its own.
        //
        // v3 stops trying to make it win on its own: the key is SHARED with the
        // event-fanout gate at the bottom of this function, which saves ~50 ns of
        // real work per instance and was already paying for a near-identical
        // gather of its own. One digest, one scatter, two skips -- surf's share of
        // the detector is now marginal rather than the whole cost.
        // NV-DXVK [perf] 2026-08-07: the gather that used to sit here now runs
        // once per DRAW (computeDrawScopedState), and what is left per instance
        // is a 16-byte hash of two registers. See computeDrawStateKey for why the
        // split is sound -- every input except m_categoryFlags is draw-, material-
        // or frame-scoped, and m_categoryFlags is exactly what gets mixed in here.
        // NV-DXVK [perf] 2026-08-07 (v4): the key computation and the
        // instStateUnchanged decision that used to sit HERE are now hoisted to
        // the top of this `if (isFirstUpdateThisFrame)` block, above the
        // material/geometry-hash preamble they were always meant to guard. See
        // the long note up there for why. instKeyEligible / instStateKey /
        // instStateUnchanged are all still in scope at this point -- the hoist
        // moved them within the same block, it did not narrow their scope.
        //
        // Decided ONCE above, consumed twice: by this block and by the
        // event-fanout gate at the bottom of the function. The key covers the
        // union of both blocks' inputs, so one match authorises both skips --
        // and the fanout adds its own escapes (transform change, billboards,
        // RayPortal) on top, which are only known later, after the xform stage
        // has run.
        if (instStateUnchanged) {
        } else {

        // Surface meta data
        currentInstance.surface.isEmissive = false;
        currentInstance.surface.isMatte = false;
        currentInstance.surface.textureColorArg1Source = drawCall.getMaterialData().textureColorArg1Source;
        currentInstance.surface.textureColorArg2Source = drawCall.getMaterialData().textureColorArg2Source;
        currentInstance.surface.textureColorOperation = drawCall.getMaterialData().textureColorOperation;
        currentInstance.surface.textureAlphaArg1Source = drawCall.getMaterialData().textureAlphaArg1Source;
        currentInstance.surface.textureAlphaArg2Source = drawCall.getMaterialData().textureAlphaArg2Source;
        currentInstance.surface.textureAlphaOperation = drawCall.getMaterialData().textureAlphaOperation;
        currentInstance.surface.texgenMode = drawCall.getTransformData().texgenMode; // NOTE: Make it material data...
        // NV-DXVK: texcoordEncoding intentionally NOT set from drawCall
        // here. processInstanceBuffers() above derives it from the BLAS's
        // texcoord buffer.vertexFormat() — the only source consistent
        // with the actual buffer bytes. See the SurfaceEncMismatch fix
        // log in writeGPUData for the bug history. Per-draw assignment
        // here used to clobber the correct value when the same BLAS was
        // referenced by mixed-VS-class draws.
        currentInstance.surface.tFactor = drawCall.getMaterialData().tFactor;
        currentInstance.surface.alphaState = alphaState;

        currentInstance.surface.isAnimatedWater = currentInstance.testCategoryFlags(InstanceCategories::AnimatedWater);
        currentInstance.surface.isSkyCamera = currentInstance.testCategoryFlags(InstanceCategories::IgnoreAntiCulling);
        currentInstance.surface.isSludge = currentInstance.testCategoryFlags(InstanceCategories::Sludge);
        // The game keeps the front tenth of the depth range for the gun and the hands (see ownFovCamera in d3d11_rtx.cpp).
        currentInstance.surface.isViewModel = drawCall.maxZ < 0.99f;
        currentInstance.surface.associatedGeometryHash = drawCall.getHash(RtxOptions::geometryAssetHashRule());
        currentInstance.surface.isTextureFactorBlend = drawCall.getMaterialData().isTextureFactorBlend;
        currentInstance.surface.isVertexColorBakedLighting = drawCall.getMaterialData().isVertexColorBakedLighting;
        currentInstance.surface.isRaytracedRenderTargetScreenSpace = drawCall.isRaytracedRenderTargetScreenSpace;
        currentInstance.surface.isMotionBlurMaskOut = currentInstance.testCategoryFlags(InstanceCategories::IgnoreMotionBlur);

        // Note: Skip the spritesheet adjustment logic in the surface interaction when using Ray Portal materials as this logic
        // is done later in the Surface Material Interaction (and doing it in both places will just double up the animation).
        currentInstance.surface.skipSurfaceInteractionSpritesheetAdjustment = (currentInstance.m_materialType == MaterialDataType::RayPortal);
        currentInstance.surface.alphaBlendDissolve = drawState.alphaBlendDissolve;

        currentInstance.surface.blendModeState = drawCall.getMaterialData().blendMode;

        materialData.getSpriteSheetData(currentInstance.surface.spriteSheetRows, currentInstance.surface.spriteSheetCols, currentInstance.surface.spriteSheetFPS);
        currentInstance.surface.textureScrollSpeed = drawState.textureScrollSpeed;
        currentInstance.m_isAnimated = currentInstance.surface.spriteSheetFPS != 0 || currentInstance.surface.textureScrollSpeed != Vector2(0.f);
        // NV-DXVK [VsColor]: stamp the per-pixel vertex-shader identity. Taken
        // from the DRAW (not the linked BlasEntry): when several draws share a
        // BlasEntry the blas reports only whichever VS created it, which is the
        // exact aliasing that made every VS-gated probe in this investigation a
        // blind spot. The draw's own hash is what actually produced the pixel.
        // NV-DXVK [perf]: skipped entirely unless something reads it -- see
        // vsDebugIdIsConsumed(). This is once per INSTANCE, not once per draw.
        currentInstance.surface.vsDebugId =
          vsDebugIdIsConsumed()
            ? acquireVsDebugId(drawCall.getTransformData().vertexShaderHash)
            : uint16_t(0);

        }   // NV-DXVK [perf] sec 4c: end of the surf-state guard

        // NV-DXVK [perf] sec 4c: PER-FRAME, NEVER SKIPPED. Hoisted out of the
        // guard because their sources change every frame and a skip would freeze
        // them -- drawCallID is a per-frame draw counter (D3D11Rtx::m_drawCallID,
        // reset each frame). It is not in computeSurfStateKey by construction:
        // keying on it would make the key differ every frame and the guard would
        // never fire.
        currentInstance.surface.objectPickingValue = drawCall.drawCallID;

        // Note: Extract spritesheet information from the associated material data as it ends up stored in the Surface
        // not in the Surface Material like most material information.
        switch (materialData.getType()) {
        case MaterialDataType::Opaque:
        {
          // NV-DXVK [perf]: FOUR DEAD VARIANT ACCESSES REMOVED HERE.
          //
          // This case used to open by reading getSpriteSheetRows/Cols/FPS into
          // locals and getUseLegacyAlphaState() into another -- none of which was
          // ever read again. The spritesheet values were already written straight
          // into the surface by materialData.getSpriteSheetData() above (which
          // runs its own switch over the same type), so the material was being
          // asked for them twice and one copy thrown away; and the only
          // useLegacyAlphaState that matters is calculateAlphaState's own local.
          //
          // Each of those was a std::get<OpaqueMaterialData> into a 184-byte
          // variant alternative plus a getter, once per Opaque instance per frame
          // (~15,500). Deleting beats guarding: no key, no detector cost, no
          // correctness surface at all.

          // NV-DXVK: TF2 worldspace VGUI/HUD shaders are inherently unlit —
          // the PS writes the final composed UI color directly. Setting
          // surface.isMatte=true makes the slang shader zero out albedo
          // and baseReflectivity, leaving only the emissive contribution
          // (the picked color texture forwarded by LegacyMaterialData::
          // as<OpaqueMaterialData>()) so the UI texture is rendered as-is
          // without world lighting. Detection happens upstream in
          // d3d11_rtx.cpp::FillMaterialData via PS RDEF resource names.
          if (materialData.getOpaqueMaterialData().getIsUnlitOutput()) {
            currentInstance.surface.isMatte = true;
          }

          // NV-DXVK: TF2 3D-skybox cloud billboard handling. A cloud
          // billboard = an instance in the 3D skybox (IgnoreAntiCulling,
          // applied by SetSkyCategoryFromCb2) whose material is the
          // fog-synthesizing premultiplied uber shader (Tf2SkyboxFog). The
          // material flag alone is too broad — that PS family is also used
          // by playable-world smoke / effects / props — so it is ANDed with
          // the 3D-skybox category.
          //
          // Switched by rtx.enableTf2SkyboxCloudFog:
          //  - enabled:  flag Surface::isTf2SkyboxFog so the opaque material
          //              interaction reconstructs the game's fog-blend
          //              colour (the alpha-blend unlit-cloud composite keys
          //              off the same flag).
          //  - disabled: the cloud texture is a near-black coverage map with
          //              no colour of its own, so leaving the billboards in
          //              renders them solid black. Hide them entirely
          //              instead — m_isHidden forces the instance mask to 0
          //              (see below), so the rays miss them and the sky
          //              shows through cleanly.
          const bool ignoreAntiCullCat =
            currentInstance.testCategoryFlags(InstanceCategories::IgnoreAntiCulling);
          const bool matTf2Fog =
            materialData.getOpaqueMaterialData().getTf2SkyboxFog();
          const bool isTf2Cloud = ignoreAntiCullCat && matTf2Fog;
          const bool tf2CloudFogEnabled = RtxOptions::enableTf2SkyboxCloudFog();
          currentInstance.surface.isTf2SkyboxFog = isTf2Cloud && tf2CloudFogEnabled;
          // [TF2 fog-pipeline hide] When the user has fog reconstruction
          // disabled, we hide every surface tagged matTf2Fog — not just
          // the sub-view ones the original isTf2Cloud check caught.
          // Bisect data: with isTf2Cloud-only the hide-list correctly
          // dropped the four sub-view cloud VSes (0x2904, 0x290deec3,
          // 0x296dc3ae, 0x2a904f3d) but three MAIN-WORLD matTf2Fog
          // surfaces (0x29a262d2, 0x29566a60, 0x28d6a5dc) were left
          // visible — they render through the premult-encode bypass
          // without the fog reconstruction the original PS expected,
          // producing the dark sky-region corruption. Same intent as
          // the cloud hide: "we can't reconstruct the fog math, so
          // don't render the fog-dependent surface". The
          // IgnoreAntiCulling restriction in the original gate was
          // incidental to the cloud-billboard case and excluded
          // legitimate fog-pipeline targets that happen to live in
          // main-world coords.
          if (matTf2Fog && !tf2CloudFogEnabled) {
            currentInstance.m_isHidden = true;
          }


          // NV-DXVK [SV_Coverage hide]: PSes that write SV_Coverage
          // (oMask) implement smooth alpha via MSAA sub-pixel sample
          // masking. The path tracer can't honor oMask — full RGBA
          // hits every pixel, producing the visible BOXY corruption
          // in TF2's 3D-skybox (VS_95da0b01 + FS_e508ad41 = the
          // single-tri sky-noise overlay flooding the sky speckling
          // pattern the user reported). Hide unconditionally; there
          // is no path-tracer-compatible rendering of these draws.
          // Flag set in d3d11_rtx.cpp::FillMaterialData by walking
          // the PS OSGN for systemValueType == D3D_NAME_COVERAGE.
          if (drawCall.getMaterialData().sourcePsWritesCoverageMask) {
            currentInstance.m_isHidden = true;
          }



          currentInstance.m_isSubsurface = materialData.getOpaqueMaterialData().getSubsurfaceDiffusionProfile();

          break;
        }
        case MaterialDataType::Translucent:
          // NV-DXVK [perf]: same three dead reads as the Opaque case above, same
          // deletion. Kept as an explicit empty case rather than folded away
          // because /we4062 makes an unhandled enumerator a build error, and
          // because "this type needs nothing here" is worth stating.
          break;
        case MaterialDataType::RayPortal:
          // NV-DXVK [perf]: dead reads removed, see the Opaque case above.
          break;
        case MaterialDataType::Count:
        case MaterialDataType::Invalid:
          assert(0);
          break;
        }
      }

      if (drawCall.isEye()) {
        // Re-derived on every draw call this frame, since the game recomputes this data per eye pose.
        //
        // texTransform is the D3D9 texture-stage transform matrix, repurposed by the game as a vessel
        // to smuggle out eye data unrelated to any real texture transform (see DrawCallState::isEye()
        // for how this gets detected). Laid out row-major (texTransform.data[row], row 0-3; each row's
        // .x/.y/.z/.w are its 4 columns), the rows/columns mean:
        //  - data[0..2].x: eyeRightU, a world-space "right" basis direction for the eye's flat UV
        //    projection (see eye.slangh). Unnormalized; magnitude is inversely related to iris size.
        //  - data[0..2].y: eyeUpV, the corresponding "up" basis direction.
        //  - data[0..2].z: always (0, 0, 1) - fixed padding with no eye data, never used.
        //  - data[0..2].w: the game's own eye-origin field, expressed in this instance's local/bone
        //    space rather than world space.
        //  - data[3] (the whole last row): (u0, v0, 0, 1), the plane-equation constants pinning down
        //    where the eye center (UV 0.5, 0.5) lies along eyeRightU/eyeUpV: dot(origin, eyeRightU) =
        //    0.5 - u0, dot(origin, eyeUpV) = 0.5 - v0. This determines the eye center's position within
        //    the eyeRightU/eyeUpV plane, but not along their shared normal (eyeAxis below); eyeCalcNormalFrame
        //    (eye.slangh) only needs the former.
        const Matrix4& texTransform = drawCall.getTransformData().textureTransform;

        const Vector3 eyeRightU = Vector3{ texTransform.data[0].x, texTransform.data[1].x, texTransform.data[2].x };
        const Vector3 eyeUpV = Vector3{ texTransform.data[0].y, texTransform.data[1].y, texTransform.data[2].y };
        const Vector3 eyeAxis = cross(eyeRightU, eyeUpV);

        // Guard against a degenerate (zero or parallel) basis, which would otherwise divide by zero below.
        constexpr float kMinEyeBasisAreaSqr = 1e-8f;
        if (lengthSqr(eyeAxis) > kMinEyeBasisAreaSqr) {
          const Vector3 eyeAxisNormalized = eyeAxis / length(eyeAxis);

          // Third component (eyeballOrigin's depth along eyeAxis) is arbitrary; see the layout comment above.
          const Vector3 planeConstants = Vector3{ 0.5f - texTransform.data[3].x, 0.5f - texTransform.data[3].y, 0.0f };
          const Matrix3 basis(eyeRightU, eyeUpV, eyeAxisNormalized);

          RtEyeParams eyeParams{};
          eyeParams.eyeballOrigin = transpose(inverse(basis)) * planeConstants;
          eyeParams.eyeRightU = eyeRightU;
          eyeParams.eyeUpV = eyeUpV;
          currentInstance.surface.eyeParams = eyeParams;
        } else {
          currentInstance.surface.eyeParams.reset();
        }
      } else {
        currentInstance.surface.eyeParams.reset();
      }


      // Update transform
      {
        // Heuristic for MS5 - motion vectors on translucent surfaces cannot be trusted.  This will help with IQ, but need a longer term solution [TREX-634]
        const bool isMotionUnstable = currentInstance.m_materialType == MaterialDataType::Translucent
                                   || currentInstance.testCategoryFlags(InstanceCategories::Particle)
                                   || currentInstance.testCategoryFlags(InstanceCategories::WorldUI);

        // NV-DXVK [Phase2b]: on a worker the bake has not run yet (it records on
        // CS after the flush), so previousPositionBuffer still holds LAST frame's
        // state. Predict this frame's value from the geometry decision the shard
        // already made: kUpdateBVH always produces a previous-position buffer,
        // KBuildBVH always resets it, kUpdateInstance leaves it as-is. This is
        // exactly what processGeometryInfo's bake switch does to the field.
        //
        // previousPositionBuffer is only re-pointed at historyBuffer[1] on a
        // kUpdateBVH frame. On any later frame it still holds that older slice
        // (a kUpdateInstance frame, or a sibling draw's early-out), so it only
        // counts when the BlasEntry was updated THIS frame -- otherwise stale
        // vertices feed motion vectors (upstream fix).
        bool prevPosDefinedAfterBake = blas.modifiedGeometryData.previousPositionBuffer.defined()
                                    && blas.frameLastUpdated == m_device->getCurrentFrameId();
        if (inShardedInstancePhase() && t_shardPhase.info->geomResult >= 0) {
          const auto r = static_cast<SceneManager::ObjectCacheState>(t_shardPhase.info->geomResult);
          if (r == SceneManager::ObjectCacheState::kUpdateBVH) {
            prevPosDefinedAfterBake = true;
          } else if (r == SceneManager::ObjectCacheState::KBuildBVH) {
            prevPosDefinedAfterBake = false;
          }
        }
        hasPreviousPositions = prevPosDefinedAfterBake && !isMotionUnstable;
        const bool isFirstUpdateAfterCreation = currentInstance.isCreatedThisFrame(m_device->getCurrentFrameId()) && isFirstUpdateThisFrame;

        // Note: objectToView is aliased on updates, since findSimilarInstance() doesn't discern it
        // NV-DXVK [fanout split]: a split placement carries its own composed
        // transform (drawO2W * instancesToObject[i]); the draw call itself only
        // holds the batch-wide identity matrix, which would place every prop of
        // the batch at the world origin.
        Matrix4 objectToWorld = split != nullptr
          ? split->objectToWorld
          : drawCall.getTransformData().objectToWorld;

        // Hack for TREX-2272. In Portal, in the GLaDOS chamber, the monitors show a countdown timer with background, and the digits and background are coplanar.
        // We cannot reliably determine the digits material because it's a dynamic texture rendered by vgui that contains all kinds of UI things.
        // So instead of offsetting the digits or making them live in unordered TLAS (either of which would solve the problem), we offset the screen background backwards.
        const float worldSpaceUiBackgroundOffset = RtxOptions::worldSpaceUiBackgroundOffset();
        if (worldSpaceUiBackgroundOffset != 0.f && currentInstance.testCategoryFlags(InstanceCategories::WorldMatte)) {
          objectToWorld[3] += objectToWorld[2] * worldSpaceUiBackgroundOffset;
        }

        if (isFirstUpdateAfterCreation) {
          hasTransformChanged = currentInstance.teleport(objectToWorld);
        } else if (isFirstUpdateThisFrame) {
          // NV-DXVK [perf] handoff v7 sec 4a: keyHint carries this frame's
          // already-computed spatial key. teleport() above is deliberately left
          // out -- [MapGate] puts it at mapWrInsert=4/frame, so there is nothing
          // there to save, and insert()'s collision-bump loop would need the same
          // reasoning applied a second time for no measurable return.
          hasTransformChanged = currentInstance.move(objectToWorld, keyHint);
        } else {
          hasTransformChanged = currentInstance.moveAgain(objectToWorld, keyHint);
        }



        // A static part moved by a bone turns its normals as skinning would (see DrawCallTransforms::normalObjectToWorld)
        if (drawCall.getTransformData().normalObjectToWorld) {
          currentInstance.surface.normalObjectToWorld = *drawCall.getTransformData().normalObjectToWorld;
        }

        currentInstance.surface.textureTransform = drawState.textureTransform;

        currentInstance.surface.isStatic = !(hasTransformChanged || hasPreviousPositions) || currentInstance.m_materialType == MaterialDataType::RayPortal;

        currentInstance.surface.isClipPlaneEnabled = drawCall.getTransformData().enableClipPlane;
        currentInstance.surface.clipPlane = drawCall.getTransformData().clipPlane;

        // Apply developer options
        if (isFirstUpdateThisFrame)
          applyDeveloperOptions(currentInstance, drawCall);
      }
    }


    // We only have 1 hit shader.
    currentInstance.m_vkInstance.instanceShaderBindingTableRecordOffset = 0;

    // Update instance flags.
    // Note: this should happen on instance updates and not creation because the same geometry can be drawn
    // with different flags, and the instance manager can match an old instance of a geometry to a new one with different draw mode.
    currentInstance.m_vkInstance.flags = determineInstanceFlags(drawCall, currentInstance.surface);
    currentInstance.isFrontFaceFlipped = (currentInstance.m_vkInstance.flags & VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR) != 0;

    // Apply the decal sort index for this instance so we can approximate order correctness on the GPU in AHS
    if (currentInstance.surface.alphaState.isDecal) {
      // NV-DXVK [Phase2b]: m_decalSortOrderCounter is ORDER-SENSITIVE — its value
      // must reflect draw order, which the parallel shard phase does not have.
      // Defer to the ordered tail, which assigns in arena (= draw) order via
      // InstanceManager::assignDecalSortOrder, so the values match the
      // sequential path exactly instead of racing. Tail continuations
      // (allowMiss) assign inline — they already run in arena order.
      if (inShardedInstancePhase() && !t_shardPhase.allowMiss) {
        DeferredSpatialOp op;
        op.kind = DeferredSpatialOp::Kind::kDecalOrder;
        op.instance = &currentInstance;
        t_shardPhase.info->spatialOps.push_back(op);
      } else {
      currentInstance.surface.decalSortOrder = m_decalSortOrderCounter++;
#if !NDEBUG
      if (m_decalSortOrderCounter > 255) {
        ONCE(Logger::err("Too many decals in this scene to sort correctly, may see some decal corruption issues."));
      }
#endif
      }  // NV-DXVK [Phase2b]: end of the deferred/inline decal-order split.
    }


    // Update the geometry and instance flags
    if (currentInstance.isOpaque() && drawCall.isUsingRaytracedRenderTarget) {
      // render target texture - need this to be in the opaque pass, even if alphaState.isFullyOpaque is false.
      currentInstance.m_geometryFlags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    } else if (
      (!currentInstance.surface.alphaState.isFullyOpaque && currentInstance.surface.alphaState.isParticle) ||
      (currentInstance.surface.alphaState.isDecal) ||
      // Note: include alpha blended geometry on the player model into the unordered TLAS. This is hacky as there might be
      // suitable geometry outside of the player model, but we don't have a way to distinguish it from alpha blended geometry
      // that should be alpha tested instead, like some metallic stairs in Portal -- those should be resolved normally.
      (!currentInstance.surface.alphaState.isFullyOpaque && !currentInstance.surface.alphaState.isBlendingDisabled && currentInstance.m_isPlayerModel) ||
      currentInstance.surface.alphaState.emissiveBlend
    ) {
      currentInstance.m_geometryFlags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
      currentInstance.m_isUnordered = true;
      // Unordered resolve only accumulates via any-hits and ignores opaque hits, therefore force 
      // the opaque hits resolve via OMMs to be turned into any-hits.
      // Note: this has unexpected effect even with OMM off and results in minor visual changes in Portal MF A DLSS test
      currentInstance.m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    } else if (currentInstance.isOpaque() && !currentInstance.surface.alphaState.isFullyOpaque && currentInstance.surface.alphaState.isBlendingDisabled) {
      // A surface cut only by dissolve keeps the flags of its opaque state, so that a fade does not give its BLAS mixed flags
      // and does not blow up the merged BLAS. Its instance flags still send every hit to the dissolve
      // (see determineInstanceFlags), and it binds no opacity micromap.
      const bool cutOnlyByDissolve = currentInstance.surface.alphaBlendDissolve != AlphaBlendDissolve::None &&
                                     currentInstance.surface.alphaState.alphaTestType == AlphaTestType::kAlways;
      currentInstance.m_geometryFlags = cutOnlyByDissolve ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
      // An opacity micromap would turn the solid parts of a leaf into opaque hits, which the sky light rays that pass
      // through foliage (RAY_FLAG_CULL_NON_OPAQUE) can no longer skip. Its clear parts are still skipped by the hardware.
      currentInstance.m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    } else if (currentInstance.isOpaque() && !currentInstance.surface.alphaState.isFullyOpaque) {
      currentInstance.m_geometryFlags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
      // Treat all non-transparent hits as any-hits
      currentInstance.m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    } else if (currentInstance.m_materialType == MaterialDataType::Translucent) {
      currentInstance.m_geometryFlags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
    } else if (currentInstance.m_materialType == MaterialDataType::RayPortal) {
      currentInstance.m_geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    } else if (currentInstance.surface.isClipPlaneEnabled) {
      // Use non-opaque hits to process clip planes on visibility rays.
      // To handle cases when the same *static* object is used both with and without clip planes,
      // use the force bit to avoid BLAS confusion (because the geometry flags are baked into BLAS).
      currentInstance.m_geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;
      currentInstance.m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    } else {
      // All other fully opaques go to the primary TLAS as opaque.
      currentInstance.m_geometryFlags = VK_GEOMETRY_OPAQUE_BIT_KHR;
    }
    
    // Enable backface culling for Portals to avoid additional hits to the back of Portals
    if (currentInstance.m_materialType == MaterialDataType::RayPortal) {
      currentInstance.m_vkInstance.flags &= ~VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
    }

    // Update mask
    {
      uint mask = isFirstUpdateThisFrame ? 0 : currentInstance.m_vkInstance.mask;

      if (currentInstance.m_isPlayerModel && drawCall.cameraType != CameraType::ViewModel) {
        mask |= OBJECT_MASK_PLAYER_MODEL;
        // Lazy-clear stale instances if onFrameEnd() was skipped last frame (e.g. device loss on alt+tab)
        // NV-DXVK [Phase2b]: m_playerModelInstances is a global vector — a Sec-6
        // escape. Player-model draws are a handful per frame, so the lock is
        // cold; taking it around the lazy clear keeps the clear-then-push atomic.
        const uint32_t currentFrameId = m_device->getCurrentFrameId();
        const auto pushPlayerModel = [&]() {
          if (m_playerModelInstancesFrameId != currentFrameId) {
            m_playerModelInstances.clear();
            m_playerModelInstancesFrameId = currentFrameId;
          }
          m_playerModelInstances.push_back(&currentInstance);
        };
        if (inShardedInstancePhase()) {
          std::lock_guard<std::mutex> lock(m_shardEscapeMutex);
          pushPlayerModel();
        } else {
          pushPlayerModel();
        }
      } else {
        currentInstance.m_isPlayerModel = false;
        if (currentInstance.m_isUnordered && RtxOptions::enableSeparateUnorderedApproximations()) {
          if (currentInstance.surface.alphaState.isDecal) {
            mask = OBJECT_MASK_UNORDERED_ALL_BLENDED;
          } else {
            // Separate set of mask bits for the unordered TLAS
            // Only ever looked at, never a light: the painted 3D skybox, and the god rays and light sheets that the engine
            // adds to the finished picture (surfaceIsEngineAdditive in the shaders reads the same mark). Diffuse bounces
            // search the intersection primitive bits, so these have the geometry bit alone.
            const LegacyMaterialData& sheet = drawCall.getMaterialData();
            const bool isLookedAtOnly = drawCall.getTransformData().isSubViewSkybox ||
              (currentInstance.surface.alphaState.emissiveBlend
               && sheet.textureAlphaOperation == DxvkRtTextureOperation::SelectArg1
               && sheet.textureAlphaArg2Source == RtTextureArgSource::TFactor);
            if (currentInstance.surface.alphaState.emissiveBlend)
              mask |= isLookedAtOnly ? OBJECT_MASK_UNORDERED_EMISSIVE_GEOMETRY : OBJECT_MASK_UNORDERED_ALL_EMISSIVE;
            else
              mask |= isLookedAtOnly ? OBJECT_MASK_UNORDERED_BLENDED_GEOMETRY : OBJECT_MASK_UNORDERED_ALL_BLENDED;
          }
        }
        else {
          if (currentInstance.m_materialType == MaterialDataType::Translucent) {
            // Translucent material
            mask |= OBJECT_MASK_TRANSLUCENT;
          } else if (currentInstance.m_materialType == MaterialDataType::RayPortal) {
            // Portal
            mask |= OBJECT_MASK_PORTAL;
          } else {
            // The painted 3D skybox surrounds the whole map and never shadows it in the engine. Visibility rays always
            // leave out the portal bit, so this keeps the sky visible without every sun ray shading its cloud layers.
            mask |= drawCall.getTransformData().isSubViewSkybox ? OBJECT_MASK_PORTAL
              : currentInstance.surface.alphaState.isBlendingDisabled ? OBJECT_MASK_OPAQUE : OBJECT_MASK_ALPHA_BLEND;
          }
        }
      }

      if (currentInstance.m_isHidden)
        mask = 0;

      currentInstance.m_vkInstance.mask = mask;
    }

    currentInstance.m_isObjectToWorldMirrored = isMirrorTransform(currentInstance.surface.objectToWorld);

    bool billboardsGotGenerated = false;
    currentInstance.m_billboardCount = 0;
    
    if (drawCall.cameraType == CameraType::ViewModel && !currentInstance.m_isHidden && isFirstUpdateThisFrame) {
      // Lazy-clear stale candidates if onFrameEnd() was skipped last frame (e.g. device loss on alt+tab)
      // NV-DXVK [Phase2b]: m_viewModelCandidates is a global vector — Sec-6
      // escape, same treatment as m_playerModelInstances above. ViewModel draws
      // are a handful per frame; the lock is cold.
      const uint32_t currentFrameId = m_device->getCurrentFrameId();
      const auto pushVmCandidate = [&]() {
        if (m_viewModelCandidatesFrameId != currentFrameId) {
          m_viewModelCandidates.clear();
          m_viewModelCandidatesFrameId = currentFrameId;
        }
        m_viewModelCandidates.push_back(&currentInstance);
      };
      if (inShardedInstancePhase()) {
        std::lock_guard<std::mutex> lock(m_shardEscapeMutex);
        pushVmCandidate();
      } else {
        pushVmCandidate();
      }
    }



    if (RtxOptions::enableSeparateUnorderedApproximations() &&
        (drawCall.cameraType == CameraType::Main || drawCall.cameraType == CameraType::ViewModel) &&
        currentInstance.m_isUnordered &&
        !currentInstance.m_isHidden &&
        currentInstance.getVkInstance().mask != 0) {

      // NV-DXVK [Phase2b]: createBillboards reads MAPPED BUFFER CONTENTS (a
      // positional read — the physical slice a logical buffer resolves to is a
      // property of CS stream position) and both create paths append to the
      // CS-domain m_billboards vector. On a worker, record eligibility and let
      // the CS record step run InstanceManager::runBillboardStage after the
      // capture rebind, exactly where the read is well-defined today.
      // billboardsGotGenerated stays false here; the flush-side event gate below
      // substitutes the pending flag, and the CS side re-evaluates with the real
      // outcome before firing the deferred OMM callback.
      if (inShardedInstancePhase()) {
        t_shardPhase.currentOps->billboard = true;
      } else {
      if (currentInstance.testCategoryFlags(InstanceCategories::Beam)) {
        createBeams(currentInstance);
      } else if(!currentInstance.surface.alphaState.isDecal) {
        createBillboards(currentInstance, cameraManager.getMainCamera().getDirection(false));
      }

      billboardsGotGenerated = currentInstance.m_billboardCount != 0;
      }
    }






    // NV-DXVK [Phase2b]: on a worker the billboard stage was deferred, so
    // billboardsGotGenerated is structurally false. Substitute the pending flag
    // — the conservative "would have generated" — so the flush-side (SceneManager)
    // half of the fanout fires in the same cases as the sequential path. The
    // deferred (OMM) half is re-gated on the CS record step with the REAL
    // outcome of runBillboardStage, so over-prediction never reaches OMM.
    const bool billboardsPredicted = billboardsGotGenerated
      || (inShardedInstancePhase() && t_shardPhase.currentOps->billboard);

    // Updates done only once a frame unless overriden due to an explicit state
    if (isFirstUpdateThisFrame || overridePreviousCameraUpdate ||
        (billboardsPredicted && RtxOptions::getEnableOpacityMicromap())) {

      // NV-DXVK [perf] handoff v5 sec 4c: SKIP THE FANOUT ITSELF.
      //
      // The earlier 4c work memoized the CALLEE (createSurfaceMaterial) but still
      // made the CALL, ~15,500 times a frame through two std::function
      // indirections. What the two handlers actually produce for a settled
      // instance is a material index it already holds: m_surfaceMaterialCache is
      // never cleared per frame (only in SceneManager::clear(); [MatChurn] reports
      // matClear=0 and matNew=0 in every settled capture), so surfaceMaterialIndex
      // is stable across frames.
      //
      // The shared m_instStateKey covers what these handlers consume, because it
      // was WIDENED to do so: createSurfaceMaterial reads three sampler pointers
      // that the surf block does not, and those are carried in the key precisely
      // so one digest can authorise both skips. Reusing a surf-only key here would
      // have been a false hit of exactly the sec 0a kind.
      //
      // The binding epoch is the part that makes this sound across frames rather
      // than merely within one: see ResourceCache::getBindingEpoch(). Caching a
      // material index across frames is exactly what m_preCreationSurfaceMaterialMap
      // documents as unsafe, and the epoch is what re-establishes safety -- it
      // moves the moment either cache frees or clears a slot (inserts cannot move
      // an existing index, and including them made the gate never fire).
      //
      // ESCAPES -- conditions under which the fanout must run in full, because a
      // handler does per-frame work that has nothing to do with the material:
      //   hasTransformChanged / hasPreviousPositions -> GameCapturer update flags
      //   billboardsGotGenerated                     -> OMM builds on first sight
      //   RayPortal material                         -> processRayPortalData
      //
      // NOTE: "OMM is enabled" is deliberately NOT an escape. It was, in the first
      // version of this gate, and that was wrong: rtx.opacityMicromap.enable is ON
      // in this configuration ("[RTX] Opacity Micromap: enabled" in the log), so a
      // blanket OMM escape made fanoutMustRun unconditionally true and the gate
      // never fired once. OMM's own handler is instead marked NOT skippable via
      // InstanceEventHandler::skippableWhenBindingUnchanged, so it keeps seeing
      // every instance while SceneManager's handler -- the expensive one -- is
      // skipped. Per-handler is the correct granularity here; a global flag can
      // only ever be as permissive as its most demanding listener.
      const bool fanoutMustRun =
        hasTransformChanged || hasPreviousPositions || billboardsPredicted ||
        materialData.getType() == MaterialDataType::RayPortal;

      // NO SECOND KEY. instStateUnchanged was decided once in the `surf` block from
      // a digest covering the union of both blocks' inputs -- including the three
      // sampler pointers and the binding epoch that only this gate needs. Hashing
      // again here was the previous shape and it was pure waste: the cost of these
      // keys is the scattered reads, not the hash, and both gates read the same
      // objects. If the fanout is forced to run, the key stays as written above,
      // which is correct: this frame DID re-derive the binding, so next frame may
      // legitimately skip on it.
      const bool skipFanout = instStateUnchanged && !fanoutMustRun;


      // Inform the listeners. When the binding is provably unchanged only the
      // handlers that OPTED IN to being skippable are dropped; everything else
      // still sees every instance, so a listener that does per-frame work
      // unrelated to the material cannot be starved by this gate.
      // NV-DXVK [Phase2b]: on a worker the fanout splits by CONTRACT, not type:
      // handlers that declared skippableWhenNoPendingOmmWork (OMM — reads buffer
      // contents, writes unlocked CS-domain maps) are deferred to the CS record
      // step with these exact args; everything else (SceneManager — materials,
      // capturer, ray portals; internally Phase2b-aware) runs inline here.
      for (auto& event : m_eventHandlers) {
        if (skipFanout && event.skippableWhenBindingUnchanged) {
          continue;
        }
        if (inShardedInstancePhase() && event.skippableWhenNoPendingOmmWork) {
          t_shardPhase.currentOps->omm = true;
          t_shardPhase.currentOps->evHasTransformChanged = hasTransformChanged;
          t_shardPhase.currentOps->evHasPreviousPositions = hasPreviousPositions;
          t_shardPhase.currentOps->evIsFirstUpdateThisFrame = isFirstUpdateThisFrame;
          continue;
        }
        event.onInstanceUpdatedCallback(currentInstance, drawCall, &materialData, hasTransformChanged, hasPreviousPositions, isFirstUpdateThisFrame);
      }
    }


    // NV-DXVK [perf] fastInstanceUpdate: this full update derived flags/mask
    // from THIS draw's unkeyed inputs -- record them so next frame's fast check
    // can prove they have not moved. Written on every full path so the baseline
    // can never go stale.
    currentInstance.m_fastDrawBits = drawState.fastDrawBits;

  }

  void InstanceManager::registerViewModelCandidate(RtInstance& instance) {
    // Lazy-clear stale candidates if onFrameEnd() was skipped last frame (e.g. device loss on alt+tab).
    const uint32_t currentFrameId = m_device->getCurrentFrameId();
    if (m_viewModelCandidatesFrameId != currentFrameId) {
      m_viewModelCandidates.clear();
      m_viewModelCandidatesFrameId = currentFrameId;
    }
    m_viewModelCandidates.push_back(&instance);
  }

  void InstanceManager::registerPlayerModelInstance(RtInstance& instance) {
    // Lazy-clear stale instances if onFrameEnd() was skipped last frame (e.g. device loss on alt+tab).
    const uint32_t currentFrameId = m_device->getCurrentFrameId();
    if (m_playerModelInstancesFrameId != currentFrameId) {
      m_playerModelInstances.clear();
      m_playerModelInstancesFrameId = currentFrameId;
    }
    m_playerModelInstances.push_back(&instance);
  }

  void InstanceManager::preserveInstance(
      RtInstance& instance,
      const DrawCallState& drawCall,
      const MaterialData* materialData,
      bool hasTransformChanged,
      bool hasPreviousPositions,
      bool isFirstUpdateThisFrame,
      bool fireEvents) {
    // Camera registration. This is per-instance, so this detects the first time an instance
    // is drawn with a given camera each frame.
    const bool isNewCameraTypeThisFrame =
        instance.registerCamera(drawCall.cameraType, m_device->getCurrentFrameId());

    // Re-register view-model candidates every frame; m_viewModelCandidates is cleared in
    // onFrameEnd, and createViewModelInstances() iterates the list later in the frame.
    if (drawCall.cameraType == CameraType::ViewModel && !instance.isHidden() && isNewCameraTypeThisFrame) {
      registerViewModelCandidate(instance);
    }

    // Re-register player-model instances every frame. m_playerModelInstances is cleared
    // in onFrameEnd(), and filterPlayerModelInstances() / createPlayerModelVirtualInstances()
    // (run from SceneManager later in the frame) iterate this list to mask the geometric
    // instance and produce billboard intersection primitives + portal-space virtual clones.
    // Without this re-registration, the preserve path's player-model particles would lose
    // their billboard mask and never bind their cached OMM.
    if (instance.m_isPlayerModel && drawCall.cameraType != CameraType::ViewModel) {
      registerPlayerModelInstance(instance);
    }

    // Fire onInstanceUpdated so listeners with delayed per-instance work get a chance to run.
    // The OMM manager's needsToCalculateNumTexelsPerMicroTriangle path is only driven from
    // this callback, so without this dispatch instances that settle into the preserve path
    // before their OMM finishes baking would stall the OMM pipeline indefinitely.
    // hasTransformChanged / hasPreviousPositions default to false because on the preserve path
    // the RtInstance's transform and vertex buffers are reused as-is from the last dynamic update.
    if (fireEvents) {
      for (auto& event : m_eventHandlers) {
        event.onInstanceUpdatedCallback(instance, drawCall, materialData,
                                        hasTransformChanged, hasPreviousPositions, isFirstUpdateThisFrame);
      }
    }
  }

  void InstanceManager::removeInstance(RtInstance* instance) {

    // NV-DXVK [ResidentScene]: and drop any RESIDENT record holding this
    // pointer. Every path that destroys an instance passes through here. A resident record survives
    // an UNBOUNDED number of frames without being rebuilt, so a dangling RtInstance* left here would be
    // written through by the bulk stamp for as long as the record lives.
    // No-op when the instance has no resident references.
    m_residentScene.invalidateFor(instance);

    // Always clean up replacement instance references, even for renderer-created instances
    // to avoid use-after-free bugs in ReplacementInstance.prims
    instance->getPrimInstanceOwner().setReplacementInstance(nullptr, ReplacementInstance::kInvalidReplacementIndex, instance, PrimInstance::Type::Instance);
    
    // In these cases we skip calling onInstanceDestroyed:
    //   Some view model and player instances are created in the renderer and don't have onInstanceAdded called,
    //   so not call onInstanceDestroyed either.
    if (instance->m_isCreatedByRenderer) {
      return;
    }

    for (auto& event : m_eventHandlers) {
      event.onInstanceDestroyedCallback(*instance);
    }
  }

  RtInstance* InstanceManager::createViewModelInstance(Rc<DxvkContext> ctx,
                                                       const RtInstance& reference,
                                                       const Matrix4d& perspectiveCorrection,
                                                       const Matrix4d& prevPerspectiveCorrection) {

    const uint32_t frameId = m_device->getCurrentFrameId();

    // Try to reuse a persistent view model instance for this reference.
    RtInstance* viewModelInstance = nullptr;
    auto it = m_persistentViewModelInstances.find(const_cast<RtInstance*>(&reference));
    if (it != m_persistentViewModelInstances.end()) {
      // Existing persistent instance — sync surface/material data from the
      // reference while preserving the corrected transform for change detection.
      viewModelInstance = it->second;
      // NV-DXVK: take the reference's transforms too, exactly as a fresh copy
      // would. Every path below that corrects the transform sets both current
      // and previous explicitly (teleport); the ones that do not (geometry
      // fallback, perspective correction off) must see the reference's, not
      // whatever this instance was left with last frame.
      viewModelInstance->updateFromReference(reference, /* preserveTransforms = */ false);
      notifySceneChanged();
    } else {
      // First time seeing this reference — create a new persistent instance.
      const bool needValidGlobalInstanceId = false;
      viewModelInstance = createInstanceCopy(reference, needValidGlobalInstanceId);
      viewModelInstance->setFrameCreated(frameId);
      m_persistentViewModelInstances[const_cast<RtInstance*>(&reference)] = viewModelInstance;
    }

    // Keep the instance alive (prevent GC) and mark it as current.
    viewModelInstance->m_isMarkedForGC = false;
    viewModelInstance->setFrameLastUpdated(frameId);
    viewModelInstance->m_vkInstance.mask = OBJECT_MASK_VIEWMODEL;
    viewModelInstance->setCustomIndexBit(CUSTOM_INDEX_IS_VIEW_MODEL, true);
    viewModelInstance->surface.isViewModel = true;

    // NV-DXVK [zig-zag ROOT FIX]: for the TF2 engine-hook viewmodel the per-draw
    // o2w (reference.getTransform()) was sampled from the camera-manager Main on
    // the DRAW thread — a frame out of step with the perspectiveCorrection built
    // on the CS thread (proven: [ZigSync] renderCam lagged [ZigPC] mV2W_T by one
    // frame, so mainW2V*o2w != I and the residual sawtoothed into the horizontal
    // zig-zag). For the Main terms to cancel (clip = vmProj*scale*v) the o2w MUST
    // be the IDENTICAL matrix perspectiveCorrection used. Re-source it here from
    // the SAME camera-manager Main — same CS thread, same frame as the pc built
    // by the caller — and teleport the instance so the geometry-correction path
    // also renders with it. Gated to the engine-hook path so non-TF2 viewmodels
    // keep their real per-draw o2w.
    Matrix4 refXform = reference.getTransform();
    Matrix4 refPrevXform = reference.getPrevTransform();
    if (RtxOptions::useEngineHookMainCamera()) {
      const auto& mainCam =
        ctx->getCommonObjects()->getSceneManager().getCameraManager().getCamera(CameraType::Main);
      refXform = mainCam.getViewToWorld(false);
      refPrevXform = mainCam.getPreviousViewToWorld(false);
      viewModelInstance->teleport(refXform, refPrevXform);
    }

    if (RtxOptions::ViewModel::perspectiveCorrection()) {
      // A transform that looks "correct" only from a main camera's point of view
      const auto corrected = perspectiveCorrection * refXform;
      const auto prevCorrected = prevPerspectiveCorrection * refPrevXform;

      // If matrices are not convoluted, don't modify the vertex data: just set the transforms directly
      // [zig-zag FIX] GROUND TRUTH ([ZigNDC]): v0 IS the gun's world position
      // (v0-camMain=(0,0,-60)); mainW2V*v0 gives view-space pos with constant Y
      // but SAWTOOTHING X = the horizontal zig-zag. v0 lags because it's baked in
      // the ViewModel-camera frame, which phase-lags Main. The RT renders v0 as
      // world (instance transform is effectively ignored — proven: applying it
      // throws v0 14000u away yet the gun renders glued). So the fix must modify
      // v0, and we FORCE the geometry path to do so for the engine-hook viewmodel.
      if (isOrdinaryTransform(corrected) && isOrdinaryTransform(prevCorrected) && !RtxOptions::useEngineHookMainCamera()) {
        viewModelInstance->teleport(corrected, prevCorrected);

        // The correction C turns the normals of the reference by C^-T. The reference's own normal matrix is kept,
        // as it is not always the inverse transpose of its transform (see DrawCallTransforms::normalObjectToWorld).
        const Matrix3 eyeBasisCorrection = transpose(m_worldToViewModel);
        viewModelInstance->surface.normalObjectToWorld = eyeBasisCorrection * reference.surface.normalObjectToWorld;

        if (auto& eyeParams = viewModelInstance->surface.eyeParams) {
          // Eye UVs are world-space plane projections, so move their origin with the geometry
          // and transform U/V by the inverse transpose, without normalizing away iris scale.
          const Vector4d eyeOrigin(Vector3d(eyeParams->eyeballOrigin), 1.0);
          eyeParams->eyeballOrigin = Vector3((perspectiveCorrection * eyeOrigin).xyz());
          eyeParams->eyeRightU = eyeBasisCorrection * eyeParams->eyeRightU;
          eyeParams->eyeUpV = eyeBasisCorrection * eyeParams->eyeUpV;
          eyeParams->eyeViewModelMode = 1;
          if (!m_hasViewModelEyeCorrection) {
            m_eyeShadingToWorld[0] = Matrix3(perspectiveCorrection);
            m_eyeWorldToShading[0] = transpose(eyeBasisCorrection);
            m_hasViewModelEyeCorrection = true;
          }
        }
      } else {
        ONCE(Logger::info("[RTX-Compatibility-Info] Unexpected values in the perspective-corrected transform of a view model. Fallback to geometry modification"));

        // The geometry carries the correction, so the instance follows the reference's own transforms.
        // NV-DXVK: refXform, not reference.getTransform(): on the engine-hook path the reference's
        // matrix lags a frame (see [zig-zag ROOT FIX] above), and its normal matrix lags with it.
        viewModelInstance->teleport(refXform, refPrevXform);
        if (!RtxOptions::useEngineHookMainCamera()) {
          viewModelInstance->surface.normalObjectToWorld = reference.surface.normalObjectToWorld;
        }

        // Only need to run this on BVH op (maybe this could be moved to geometry processing?)
        if (viewModelInstance->getBlas()->frameLastUpdated == frameId) {
          Matrix4d instancePositionTransform;
          if (RtxOptions::useEngineHookMainCamera()) {
            // Reproject the lagging world verts so they are GLUED to the Main
            // camera: v_new = mainV2W * vmW2V * v. Then mainW2V*v_new = vmW2V*v =
            // the gun relative to its OWN (same-frame) bake camera = constant, no
            // lag. Verify: [ZigNDC] viewDirect.x must go flat (was -7..+68 sawtooth).
            auto& cm = ctx->getCommonObjects()->getSceneManager().getCameraManager();
            const Matrix4 mainV2W = cm.getCamera(CameraType::Main).getViewToWorld(false);
            const Matrix4 vmW2V   = cm.getCamera(CameraType::ViewModel).getWorldToView(false);
            instancePositionTransform = Matrix4d(mainV2W * vmW2V);
          } else {
            const auto worldToObject = inverse(refXform);
            instancePositionTransform = worldToObject * perspectiveCorrection * refXform;
          }

          ctx->getCommonObjects()->metaGeometryUtils().dispatchViewModelCorrection(ctx,
            viewModelInstance->getBlas()->modifiedGeometryData, instancePositionTransform);

          // [zig-zag FIX] the verts are now WORLD-space (reprojected onto Main).
          // The instance transform must be IDENTITY so the RT renders them as-is
          // instead of re-applying mainV2W (=refXform from line 2724), which would
          // re-displace the now-world geometry. This is the completing half of the
          // geometry-path fix.
          if (RtxOptions::useEngineHookMainCamera()) {
            viewModelInstance->teleport(Matrix4());
          }
        }
      }
    }



    // NV-DXVK [ZigVB]: ground-truth readback of the gun's final vertices, run
    // every frame regardless of teleport-vs-geometry path (unlike
    // dispatchViewModelCorrection which is gated by the BLAS-update). Also
    // reports whether the BLAS was rebuilt this frame.
    if (RtxOptions::useEngineHookMainCamera() && viewModelInstance->getBlas() != nullptr) {
      const uint32_t blasUpd =
        (viewModelInstance->getBlas()->frameLastUpdated == frameId) ? 1u : 0u;
      // [ZigNDC] pass the EXACT chain the ray tracer uses: the instance's final
      // objectToWorld (post-teleport) + the Main render camera's worldToView and
      // viewToProjection, so the readback can compute the gun's true on-screen NDC.
      const auto& ndcMainCam =
        ctx->getCommonObjects()->getSceneManager().getCameraManager().getCamera(CameraType::Main);
      ctx->getCommonObjects()->metaGeometryUtils().debugReadbackViewModelVerts(
        ctx, viewModelInstance->getBlas()->modifiedGeometryData, blasUpd,
        Matrix4(viewModelInstance->getTransform()),
        ndcMainCam.getWorldToView(false),
        ndcMainCam.getViewToProjection());
    }

    // ViewModel should never be considered static
    viewModelInstance->surface.isStatic = false;
    viewModelInstance->surface.isPreservePath = false;


    return viewModelInstance;
  }

  void InstanceManager::createViewModelInstances(Rc<DxvkContext> ctx,
                                                 const CameraManager& cameraManager,
                                                 const RayPortalManager& rayPortalManager) {
    ScopedGpuProfileZone(ctx, "ViewModel");
    m_hasViewModelEyeCorrection = false;
    m_viewModelDistanceScale = 1.0f;
    m_viewModelToWorld = Matrix3();
    m_worldToViewModel = Matrix3();

    auto cleanupAllPersistentViewModelInstances = [this]() {
      for (auto& [ref, inst] : m_persistentViewModelInstances) {
        inst->markForGarbageCollection();
      }
      m_persistentViewModelInstances.clear();
    };
    const uint32_t fid = m_device->getCurrentFrameId();
    const bool vmEnable = RtxOptions::ViewModel::enable();



    if (!vmEnable) {
      cleanupAllPersistentViewModelInstances();
      return;
    }

    if (!cameraManager.isCameraValid(CameraType::ViewModel)) {
      cleanupAllPersistentViewModelInstances();
      return;
    }

    // If the first person player model is enabled, hide the view model.
    if (RtxOptions::PlayerModel::enableInPrimarySpace()) {
      for (auto* candidateInstance : m_viewModelCandidates) {
        candidateInstance->m_vkInstance.mask = 0;
      }
      cleanupAllPersistentViewModelInstances();
      return;
    }

    const RtCamera& camera = cameraManager.getMainCamera();
    const RtCamera& viewModelCamera = cameraManager.getCamera(CameraType::ViewModel);

    // Use the FOV (XY scaling) from the view-model matrix and the near/far planes (ZW scaling) from the main matrix.
    // The view-model camera has different near/far planes, so if that projection matrix is used naively,
    // the gun ends up being scaled up by a factor of 7 or so (in Portal).
    const auto& mainProjectionMatrix = camera.getViewToProjection();
    auto viewModelProjectionMatrix = viewModelCamera.getViewToProjection();
    viewModelProjectionMatrix[2][2] = mainProjectionMatrix[2][2];
    viewModelProjectionMatrix[2][3] = mainProjectionMatrix[2][3];
    viewModelProjectionMatrix[3][2] = mainProjectionMatrix[3][2];

    const auto& mainPreviousProjectionMatrix = camera.getPreviousViewToProjection();
    auto previousViewModelProjectionMatrix = viewModelCamera.getPreviousViewToProjection();
    previousViewModelProjectionMatrix[2][2] = mainPreviousProjectionMatrix[2][2];
    previousViewModelProjectionMatrix[2][3] = mainPreviousProjectionMatrix[2][3];
    previousViewModelProjectionMatrix[3][2] = mainPreviousProjectionMatrix[3][2];

    // Apply an extra scaling matrix to the view-space positions of view model to make it less likely to interact with world geometry.
    Matrix4d scaleMatrix {};
    scaleMatrix[0][0] = scaleMatrix[1][1] = scaleMatrix[2][2] = RtxOptions::ViewModel::scale();
    scaleMatrix[3][3] = 1.0;

    // Compute the view-model perspective correction matrix.
    // This expression (read right-to-left) is a solution to the following equation:
    //   (mainProjection * mainView * objectToWorld) * transformedPosition = (viewModelProjection * viewModelView * objectToWorld) * position
    // where 'position' is the original vertex data supplied by the game, and 'transformedPosition' is what we need to compute in order to make
    // the view model project into the same screen positions using the main camera.
    // The 'objectToWorld' matrices are applied later, in createViewModelInstance, because they're different per-instance.
    // NV-DXVK [zig-zag fix pt2]: use the MAIN camera's (engine-locked, stable)
    // worldToView for the view part of the correction instead of the ViewModel
    // camera's. [ZigPC] proved vmW2V is stale (updates every ~3 frames, jumps
    // ~130u) while Main advances every frame; that fresh-vs-stale mismatch is
    // what makes pcT (and the gun) sawtooth ±60u. The viewmodel sits at the
    // SAME eye as Main (ZigCam/ZigPC: both at -25.60) so the view matrices
    // should be identical — only the projection (FOV/depth) legitimately
    // differs, and that is already handled by viewModelProjectionMatrix above.
    // Using the stable Main view makes the correction a stable similarity
    // transform (mainV2W * projRemap * mainW2V) instead of a stale-vs-fresh mix.
    const auto perspectiveCorrection = camera.getViewToWorld(false) * (camera.getProjectionToView() * viewModelProjectionMatrix * scaleMatrix) * camera.getWorldToView(false);
    const auto prevPerspectiveCorrection = camera.getPreviousViewToWorld(false) * (camera.getPreviousProjectionToView() * previousViewModelProjectionMatrix * scaleMatrix) * camera.getPreviousWorldToView(false);


    // NV-DXVK: the engine-hook view model is moved onto the Main camera by a rigid matrix in
    // createViewModelInstance, not by perspectiveCorrection, so its lighting frame is the identity.
    if (RtxOptions::ViewModel::perspectiveCorrection() && !RtxOptions::useEngineHookMainCamera()) {
      // The correction scales view-model geometry by the view-model scale and the FOV ratio, which can differ per axis.
      // The cube root of its determinant is the mean linear scale.
      const double correctionDeterminant = determinant(perspectiveCorrection);
      m_viewModelDistanceScale = static_cast<float>(std::cbrt(std::abs(correctionDeterminant)));

      // View-model surfaces are lit as the view-model camera sees them, see ViewModelArgs.
      // A projective or singular correction has no linear inverse, so the frame then stays the identity.
      if (isOrdinaryTransform(perspectiveCorrection) && std::isfinite(correctionDeterminant) && correctionDeterminant != 0.0) {
        m_viewModelToWorld = Matrix3(perspectiveCorrection);
        m_worldToViewModel = inverse(m_viewModelToWorld);
      }
    }

    // Create any valid view model instances from the list of candidates
    std::vector<RtInstance*> viewModelInstances;
    std::unordered_set<RtInstance*> activeViewModelReferences;
    for (auto* candidateInstance : m_viewModelCandidates) {

      // Valid view model instances must be associated only with the view model camera
      // Check: exactly one bit set (power-of-two check via raw bitmask)
      const auto seenMask = candidateInstance->m_seenCameraTypes.raw();
      if (seenMask == 0) { continue; }
      if ((seenMask & (seenMask - 1)) != 0) { continue; }

      // Hide the reference instance since we'll create a separate instance for the view model
      candidateInstance->m_vkInstance.mask = 0;

      // Tag the instance as ViewModel so it can be checked for it being a reference view model instance
      candidateInstance->setCustomIndexBit(CUSTOM_INDEX_IS_VIEW_MODEL, true);

      activeViewModelReferences.insert(candidateInstance);
      viewModelInstances.push_back(createViewModelInstance(ctx, *candidateInstance, perspectiveCorrection, prevPerspectiveCorrection));
    }

    // Mark persistent view model instances whose references have disappeared for GC.
    cleanupPersistentMap(m_persistentViewModelInstances, activeViewModelReferences);

    // Create virtual instances for the view model instances
    createRayPortalVirtualViewModelInstances(viewModelInstances, cameraManager, rayPortalManager);
  }

  static bool isInsidePlayerModel(const Vector3& playerModelPosition, const Vector3& instancePosition) {
    const Vector3 playerToInstance = instancePosition - playerModelPosition;
    const float horizontalDistance = length(Vector2(playerToInstance.x, playerToInstance.y));
    const float verticalDistance = fabs(playerToInstance.z);

    // Distance thresholds determined experimentally to match the portal gun held in player's hands
    // but not match the gun on the pedestals.
    const float maxHorizontalDistance = RtxOptions::PlayerModel::horizontalDetectionDistance();
    const float maxVerticalDistance = RtxOptions::PlayerModel::verticalDetectionDistance();

    return (horizontalDistance <= maxHorizontalDistance) && (verticalDistance <= maxVerticalDistance);
  }

  void InstanceManager::filterPlayerModelInstances(const Vector3& playerModelPosition, const RtInstance* bodyInstance) {
    for (size_t i = 0; i < m_playerModelInstances.size(); ++i) {
      RtInstance* instance = m_playerModelInstances[i];

      // Don't compare the body to itself.
      if (instance == bodyInstance)
        continue;

      if (instance->m_isUnordered) {
        // Particles don't have a valid position in the instance matrix and often combine many particles
        // in one instance. So we rely on the analysis done for billboard creation earlier and see if the billboards
        // intersect with the player model.

        // Start assuming that the instance is actually part of the player model.
        bool isPlayerModelInstance = true;

        if (instance->m_billboardCount > 0) {
          // Check if the billboards are used as intersection primitives. 
          // Note: If one billboard is used as an intersection primitive, all of them are
          if (m_billboards[instance->m_firstBillboard].allowAsIntersectionPrimitive) {
            // If there are billboards, look at their centers, and if any of them are outside of the player model
            // limits, consider the entire instance non-player-model.
            // Opposite approach is possible, too, not entirely sure what's better.
            for (uint32_t billboardIndex = 0; billboardIndex < instance->m_billboardCount; ++billboardIndex) {
              const IntersectionBillboard& billboard = m_billboards[billboardIndex + instance->m_firstBillboard];
              if (!isInsidePlayerModel(playerModelPosition, billboard.center)) {
                isPlayerModelInstance = false;
                break;
              }
            }
          }
        }

        if (isPlayerModelInstance) {
          if (instance->m_billboardCount > 0) {
            // If this instance contains particles and is part of the player model,
            // assign the PLAYER_MODEL mask to its billboards and hide the original instance.
            for (uint32_t billboardIndex = 0; billboardIndex < instance->m_billboardCount; ++billboardIndex) {
              IntersectionBillboard& billboard = m_billboards[billboardIndex + instance->m_firstBillboard];
              billboard.instanceMask = OBJECT_MASK_PLAYER_MODEL;
            }

            instance->getVkInstance().mask = 0;
          }
        } else {
          // Remove the instance from the list to avoid creating virtual instances for it.
          m_playerModelInstances.erase(m_playerModelInstances.begin() + i);
          --i;
        }
      } else {
        const Vector3 instancePosition = instance->getTransform()[3].xyz();

        if (!isInsidePlayerModel(playerModelPosition, instancePosition)) {
          // Note: just use the OPAQUE flag here, which works for Portal with current assets.
          // Might want to apply more complex logic if that is insufficient one day.
          instance->getVkInstance().mask = OBJECT_MASK_OPAQUE;

          // Remove this instance from the player model list.
          m_playerModelInstances.erase(m_playerModelInstances.begin() + i);
          --i;
        }
      }
    }
  }

  void InstanceManager::detectIfPlayerModelIsVirtual(
    const CameraManager& cameraManager,
    const RayPortalManager& rayPortalManager,
    const Vector3& playerModelPosition,
    bool* out_PlayerModelIsVirtual,
    const SingleRayPortalDirectionInfo** out_NearPortalInfo,
    const SingleRayPortalDirectionInfo** out_FarPortalInfo) const {
    auto& rayPortalPair = *rayPortalManager.getRayPortalPairInfos().begin();

    *out_PlayerModelIsVirtual = false;
    int portalIndexForVirtualInstances = -1;

    if (rayPortalPair.has_value()) {

      // Estimate the position of the player model's eyes (where the camera normally is), ignoring crouching.
      // Note that in Portal, the player model is always upright, even if the player is flying out of a floor portal upside down.
      // This makes the detection of whether the player model is virtual more robust.

      Vector3 playerModelEyePosition = playerModelPosition;
      playerModelEyePosition.z += RtxOptions::PlayerModel::eyeHeight();

      // Find the portal that is closest to the model

      float distanceOfModelPortal = FLT_MAX;
      int playerModelNearPortalIndex = 0;

      for (int portalIndex = 0; portalIndex < 2; ++portalIndex) {
        const RayPortalInfo& portalInfo = rayPortalPair->pairInfos[portalIndex].entryPortalInfo;
        const float distanceToModel = length(portalInfo.centroid - playerModelEyePosition);
        if (distanceToModel < distanceOfModelPortal) {
          distanceOfModelPortal = distanceToModel;
          playerModelNearPortalIndex = portalIndex;
        }
      }

      const Vector3& camPos = cameraManager.getCamera(CameraType::Main).getPosition(/* freecam = */ false);

      // Find the portal that the imaginary player (i.e. a blob around the camera, or camera volume) is currently intersecting

      uint32_t cameraVolumePortalIntersectionMask = 0;

      for (uint i = 0; i < 2; i++) {
        const auto& rayPortal = rayPortalPair->pairInfos[i];
        const Vector3 dirToPortalCentroid = rayPortal.entryPortalInfo.centroid - camPos;

        // Approximate the player collision model with this capsule-like shape
        const float maximumNormalDistance = lerp(RtxOptions::PlayerModel::intersectionCapsuleRadius(),
                                                 RtxOptions::PlayerModel::intersectionCapsuleHeight(),
                                                 clamp(rayPortal.entryPortalInfo.planeNormal.z, 0.f, 1.f));

        // Test if that shape intersects with the portal and if the camera is in front of it
        const float planeDistanceNormal = -dot(dirToPortalCentroid, rayPortal.entryPortalInfo.planeNormal);
        const float planeDistanceX = dot(dirToPortalCentroid, rayPortal.entryPortalInfo.planeBasis[0]);
        const float planeDistanceY = dot(dirToPortalCentroid, rayPortal.entryPortalInfo.planeBasis[1]);
        const bool cameraVolumeIntersectsPortal = 0.f < planeDistanceNormal && planeDistanceNormal < maximumNormalDistance
          && std::abs(planeDistanceX) < rayPortal.entryPortalInfo.planeHalfExtents.x
          && std::abs(planeDistanceY) < rayPortal.entryPortalInfo.planeHalfExtents.y;

        if (cameraVolumeIntersectsPortal) {
          portalIndexForVirtualInstances = i;
          cameraVolumePortalIntersectionMask |= (1 << i);
        }
      }

      // If the camera volume intersects exactly one portal, and the player model is closer to another portal,
      // that must mean the game is rendering the model at the other side of a portal (i.e. the player model is virtual/ghost).
      // This excludes the case when the camera intersects both portals.
      // De-virtualize the player model using the same portal that was used to virtualize it.
      const int playerModelFarPortalIndex = !playerModelNearPortalIndex;
      // Additional heuristic that tells if the player model eyes become closer to the camera if it's de-virtualized.
      // Fixes false virtual player model detections when there is one portal on a wall and another on the floor right next to it,
      // and you stand between these portals (see TREX-2254).
      const float playerModelEyeDistanceToCamera = length(playerModelEyePosition - camPos);
      const Vector3 devirtualizedPlayerModelEyePosition = (rayPortalPair->pairInfos[playerModelNearPortalIndex].portalToOpposingPortalDirection * Vector4(playerModelEyePosition, 1.f)).xyz();
      const float devirtualizedPlayerModelEyeDistanceToCamera = length(devirtualizedPlayerModelEyePosition - camPos);
      if (cameraVolumePortalIntersectionMask == (1 << playerModelFarPortalIndex) && devirtualizedPlayerModelEyeDistanceToCamera < playerModelEyeDistanceToCamera) {
        *out_PlayerModelIsVirtual = true;
        portalIndexForVirtualInstances = !portalIndexForVirtualInstances;
      }
      // In other (regular) situations, if the camera volume intersects at least one volume, make sure to use
      // the same portal for virtual player model as the one used for the virtual view model,
      // to avoid inconsistencies in tracing.
      else if (m_virtualInstancePortalIndex >= 0 && portalIndexForVirtualInstances >= 0) {
        portalIndexForVirtualInstances = m_virtualInstancePortalIndex;
      }
    }

    *out_NearPortalInfo = (portalIndexForVirtualInstances >= 0) ? &rayPortalPair->pairInfos[portalIndexForVirtualInstances] : nullptr;
    *out_FarPortalInfo = (portalIndexForVirtualInstances >= 0) ? &rayPortalPair->pairInfos[!portalIndexForVirtualInstances] : nullptr;
  }

  void InstanceManager::createPlayerModelVirtualInstances(Rc<DxvkContext> ctx, const CameraManager& cameraManager, const RayPortalManager& rayPortalManager) {
    auto cleanupAllPersistentPlayerModelClones = [this]() {
      for (auto& [ref, inst] : m_persistentPlayerModelClones) {
        inst->markForGarbageCollection();
      }
      m_persistentPlayerModelClones.clear();
    };

    if (m_playerModelInstances.empty()) {
      cleanupAllPersistentPlayerModelClones();
      return;
    }

    // Sometimes, the game renders the player model on the other side of the portal
    // that is closest to the camera. To detect that, we look at the model position.
    // Here, we also detect the instances of the portal gun that are rendered in the world
    // using the same mesh and texture as the held portal gun but should not be considered
    // a part of the player model. Those are detected by comparing their position to the body.
    
    // Find the instance marked with the "playerBody" material
    const RtInstance* bodyInstance = nullptr;
    for (RtInstance* instance : m_playerModelInstances) {
      if (instance->testCategoryFlags(InstanceCategories::ThirdPersonPlayerBody))
        bodyInstance = instance;
    }

    if (!bodyInstance) {
      cleanupAllPersistentPlayerModelClones();
      return;
    }

    // Get the position from the transform matrix - works for Portal
    Vector3 playerModelPosition = bodyInstance->getTransform()[3].xyz();

    // Detect instances that are too far away from the body, make them regular objects.
    // This fixes the guns placed on pedestals to be picked up.
    filterPlayerModelInstances(playerModelPosition, bodyInstance);

    // Detect if the player model rendered by the game is virtual or not
    bool playerModelIsVirtual = false;
    // Near portal is where the original instance is
    const SingleRayPortalDirectionInfo* nearPortalInfo = nullptr;
    // Far portal is where the cloned instance will be
    const SingleRayPortalDirectionInfo* farPortalInfo = nullptr;
    detectIfPlayerModelIsVirtual(cameraManager, rayPortalManager, playerModelPosition, &playerModelIsVirtual, &nearPortalInfo, &farPortalInfo);
        
    const uint32_t frameId = m_device->getCurrentFrameId();

    // Set up the math to offset the player model backwards if it's to be shown in primary space
    float backwardOffset = RtxOptions::PlayerModel::backwardOffset();

    const bool createVirtualInstances = RtxOptions::PlayerModel::enableVirtualInstances() && (nearPortalInfo != nullptr);

    // The loop below creates virtual instances and applies the offset. Exit if neither is necessary.
    if (!createVirtualInstances && backwardOffset == 0.f) {
      cleanupAllPersistentPlayerModelClones();
      return;
    }

    // Calculate the offset vector
    Vector3 backwardOffsetVector = cameraManager.getMainCamera().getHorizontalForwardDirection();
    backwardOffsetVector *= -backwardOffset;

    if (playerModelIsVirtual && farPortalInfo) {
      // Transform the offset vector into portal space
      backwardOffsetVector = (farPortalInfo->portalToOpposingPortalDirection * Vector4(backwardOffsetVector, 0.f)).xyz();
    }

    const Matrix4 backwardOffsetMatrix {
      Vector4{ 1.f, 0.f, 0.f, 0.f },
      Vector4{ 0.f, 1.f, 0.f, 0.f },
      Vector4{ 0.f, 0.f, 1.f, 0.f },
      Vector4(backwardOffsetVector, 1.f)
    };
    
    // Create or update virtual instances for player model instances that are close to portals.
    // Offset both real and virtual instances by backwardOffset units if enabled.
    std::unordered_set<RtInstance*> activePlayerModelReferences;
    for (RtInstance* originalInstance : m_playerModelInstances) {

      if (backwardOffset != 0.f) {
        // Offset the original instance
        originalInstance->teleportWithHistory(backwardOffsetMatrix);
        notifySceneChanged();

        // Offset the original instance particles
        for (uint32_t i = 0; i < originalInstance->m_billboardCount; ++i) {
          m_billboards[originalInstance->m_firstBillboard + i].center += backwardOffsetVector;
        }
      }

      if (!createVirtualInstances)
        continue;

      activePlayerModelReferences.insert(originalInstance);

      RtInstance* clonedInstance = nullptr;
      auto it = m_persistentPlayerModelClones.find(originalInstance);
      if (it != m_persistentPlayerModelClones.end()) {
        // Reuse existing persistent clone.
        clonedInstance = it->second;
        clonedInstance->updateFromReference(*originalInstance, /* preserveTransforms = */ false);
        notifySceneChanged();
      } else {
        // Create new persistent clone.
        const bool needValidGlobalInstanceId = false;
        clonedInstance = createInstanceCopy(*originalInstance, needValidGlobalInstanceId);
        clonedInstance->setFrameCreated(frameId);
        m_persistentPlayerModelClones[originalInstance] = clonedInstance;
      }

      clonedInstance->m_isMarkedForGC = false;
      clonedInstance->setFrameLastUpdated(frameId);

      // Compute the instance masks for both original and cloned instances.
      // When the original instance is real (which is the case normally), the cloned one is virtual and located on the other side of a portal.
      // When the original instance is virtual (rendered by the game on the other side of a portal), the cloned one is not.
      const uint32_t originalInstanceMask = playerModelIsVirtual ? OBJECT_MASK_PLAYER_MODEL_VIRTUAL : OBJECT_MASK_PLAYER_MODEL;
      const uint32_t clonedInstanceMask = playerModelIsVirtual ? OBJECT_MASK_PLAYER_MODEL : OBJECT_MASK_PLAYER_MODEL_VIRTUAL;

      if (originalInstance->m_billboardCount > 0) {
        // If this is a translucent instance with billboards, clone the billboards and hide the original instance.
        
        // Allocate some billboard entries first
        clonedInstance->m_firstBillboard = m_billboards.size();
        clonedInstance->m_billboardCount = originalInstance->m_billboardCount;
        m_billboards.resize(m_billboards.size() + originalInstance->m_billboardCount);

        // Copy the billboards to the new location and patch them
        for (uint32_t i = 0; i < originalInstance->m_billboardCount; ++i) {
          IntersectionBillboard* originalBillboard = &m_billboards[originalInstance->m_firstBillboard + i];
          IntersectionBillboard* clonedBillboard = &m_billboards[clonedInstance->m_firstBillboard + i];

          *clonedBillboard = *originalBillboard;
          clonedBillboard->instance = clonedInstance;

          // Update the instance masks of both instances
          originalBillboard->instanceMask = originalInstanceMask;
          clonedBillboard->instanceMask = clonedInstanceMask;

          // Update the center.
          // The orientation is irrelevant because the GPU will re-derive it for each ray.
          clonedBillboard->center = (nearPortalInfo->portalToOpposingPortalDirection * Vector4(originalBillboard->center, 1.0f)).xyz();
        }

        // Hide the geometric instances but keep them in the list so that surface data is generated for them.
        originalInstance->m_vkInstance.mask = 0;
        clonedInstance->m_vkInstance.mask = 0;
      }
      else {
        // Update the instance masks of both instances
        originalInstance->m_vkInstance.mask = originalInstanceMask;
        clonedInstance->m_vkInstance.mask = clonedInstanceMask;
      }
      
      // Update cloned instance transforms given the reference and the portal transform
      {
        clonedInstance->teleportWithHistory(nearPortalInfo->portalToOpposingPortalDirection);
      }

      // Use a clip plane to make sure that the cloned instance doesn't stick through a slab
      // that the other portal might be placed on.
      clonedInstance->surface.isClipPlaneEnabled = true;
      clonedInstance->surface.clipPlane = Vector4(farPortalInfo->entryPortalInfo.planeNormal,
        -dot(farPortalInfo->entryPortalInfo.planeNormal, farPortalInfo->entryPortalInfo.centroid));
      // Use the FORCE_NO_OPAQUE flag to enable any-hit processing in the visiblity rays for this clipped instance.
      clonedInstance->m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;

      // Same clip plane logic for the original instance, only using the near portal.
      originalInstance->surface.isClipPlaneEnabled = true;
      originalInstance->surface.clipPlane = Vector4(nearPortalInfo->entryPortalInfo.planeNormal,
        -dot(nearPortalInfo->entryPortalInfo.planeNormal, nearPortalInfo->entryPortalInfo.centroid));
      originalInstance->m_vkInstance.flags |= VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR;
    }

    // Mark persistent player model clones whose references have disappeared for GC.
    cleanupPersistentMap(m_persistentPlayerModelClones, activePlayerModelReferences);
  }

  void InstanceManager::findPortalForVirtualInstances(const CameraManager& cameraManager, const RayPortalManager& rayPortalManager) {
    m_virtualInstancePortalIndex = -1;

    // Virtual instances for the view model and the player model are generated for the closest portal to the camera.

    static_assert(maxRayPortalCount == 2);
    auto& rayPortalPair = *rayPortalManager.getRayPortalPairInfos().begin();

    if (!rayPortalPair.has_value())
      return;

    const Vector3& camPos = cameraManager.getCamera(CameraType::Main).getPosition(/* freecam = */ false);

    const float kMaxDistanceToPortal = RtxOptions::ViewModel::rangeMeters() * RtxOptions::getMeterToWorldUnitScale();

    // Find the closest valid portal to generate the instances for since we can generate 
    // virtual instances only for one of the portals due to instance mask bit allocation.
    // This will result in missing virtual viewModel geo for some corner cases, 
    // such as when portals are close to each other in a corner arrangement
    float minDistanceToPortal = FLT_MAX;

    for (uint i = 0; i < 2; i++) {
      const auto& rayPortal = rayPortalPair->pairInfos[i];
      const Vector3 dirToPortalCentroid = rayPortal.entryPortalInfo.centroid - camPos;
      const float distanceToPortal = length(dirToPortalCentroid);

      if (distanceToPortal <= kMaxDistanceToPortal &&
          distanceToPortal < minDistanceToPortal) {
        minDistanceToPortal = distanceToPortal;
        m_virtualInstancePortalIndex = rayPortal.entryPortalInfo.portalIndex;
      }
    }

  }

  void InstanceManager::createRayPortalVirtualViewModelInstances(const std::vector<RtInstance*>& viewModelReferenceInstances,
                                                                 const CameraManager& cameraManager,
                                                                 const RayPortalManager& rayPortalManager) {
    // Early out if there is no eligible portal
    if (m_virtualInstancePortalIndex < 0) {
      // No portal in range — clean up any leftover persistent virtual view model instances.
      for (auto& [ref, inst] : m_persistentVirtualViewModelInstances) {
        inst->markForGarbageCollection();
      }
      m_persistentVirtualViewModelInstances.clear();
      return;
    }

    if (rayPortalManager.getRayPortalPairInfos().empty()) {
      assert(!"There must be a portal pair in createRayPortalVirtualViewModelInstances if m_virtualInstancePortalIndex is defined");
      return;
    }

    if (!RtxOptions::ViewModel::enableVirtualInstances()) {
      // Feature disabled — clean up persistent instances.
      for (auto& [ref, inst] : m_persistentVirtualViewModelInstances) {
        inst->markForGarbageCollection();
      }
      m_persistentVirtualViewModelInstances.clear();
      return;
    }

    const SingleRayPortalDirectionInfo& closestPortalInfo = rayPortalManager.getRayPortalPairInfos()[0]->pairInfos[m_virtualInstancePortalIndex];
    
    const uint32_t frameId = m_device->getCurrentFrameId();

    if (m_hasViewModelEyeCorrection) {
      const Matrix3 portalRotation(closestPortalInfo.portalToOpposingPortalDirection);
      m_eyeShadingToWorld[1] = portalRotation * m_eyeShadingToWorld[0];
      m_eyeWorldToShading[1] = m_eyeWorldToShading[0] * transpose(portalRotation);
    }

    // Create or update virtual instances for view model instances that are close to portals
    std::unordered_set<RtInstance*> activeVirtualViewModelReferences;
    for (RtInstance* referenceInstance : viewModelReferenceInstances) {

      activeVirtualViewModelReferences.insert(referenceInstance);

      RtInstance* virtualInstance = nullptr;
      auto it = m_persistentVirtualViewModelInstances.find(referenceInstance);
      if (it != m_persistentVirtualViewModelInstances.end()) {
        // Reuse existing persistent instance.
        virtualInstance = it->second;
        virtualInstance->updateFromReference(*referenceInstance, /* preserveTransforms = */ false);
        notifySceneChanged();
      } else {
        // Create new persistent virtual instance.
        const bool needValidGlobalInstanceId = false;
        virtualInstance = createInstanceCopy(*referenceInstance, needValidGlobalInstanceId);
        virtualInstance->setFrameCreated(frameId);
        m_persistentVirtualViewModelInstances[referenceInstance] = virtualInstance;
      }

      virtualInstance->m_isMarkedForGC = false;
      virtualInstance->setFrameLastUpdated(frameId);

      // Virtual instances are to be visible only in their corresponding portal spaces
      static_assert(maxRayPortalCount == 2);
      virtualInstance->m_vkInstance.mask = OBJECT_MASK_VIEWMODEL_VIRTUAL;
    
      // Update virtual instance transforms given the reference and the portal transform
      {
        virtualInstance->teleportWithHistory(closestPortalInfo.portalToOpposingPortalDirection);
        if (virtualInstance->surface.eyeParams && virtualInstance->surface.eyeParams->eyeViewModelMode != 0) {
          virtualInstance->surface.eyeParams->eyeViewModelMode = 2;
        }
      }
    }

    // Mark persistent virtual view model instances whose references have disappeared for GC.
    cleanupPersistentMap(m_persistentVirtualViewModelInstances, activeVirtualViewModelReferences);
  }

  void InstanceManager::resetSurfaceIndices() {
    for (auto instance : m_instances)
      instance->m_surfaceIndex = SURFACE_INDEX_INVALID;
  }

  inline bool isFpSpecial(float x) {
    const uint32_t u = *(uint32_t*) &x;
    return (u & 0x7f800000) == 0x7f800000;
  }

  uint32_t InstanceManager::computeBillboardIntersectionPrimitiveMask(const RtInstance& instance) {
    // Player-model intersection primitives live in OBJECT_MASK_PLAYER_MODEL (and
    // OBJECT_MASK_PLAYER_MODEL_VIRTUAL on portal clones — overwritten later in
    // createPlayerModelVirtualInstances). See instance_definitions.h for the mask layout.
    if (instance.m_isPlayerModel) {
      return OBJECT_MASK_PLAYER_MODEL;
    }
    // Pick the _INTERSECTION_PRIMITIVE half of the BLENDED / EMISSIVE pair that matches
    // the instance's blend mode.
    if (instance.surface.alphaState.isDecal) {
      return OBJECT_MASK_UNORDERED_BLENDED_INTERSECTION_PRIMITIVE;
    }
    if (instance.surface.alphaState.emissiveBlend) {
      return OBJECT_MASK_UNORDERED_EMISSIVE_INTERSECTION_PRIMITIVE;
    }
    return OBJECT_MASK_UNORDERED_BLENDED_INTERSECTION_PRIMITIVE;
  }

  void InstanceManager::refreshBillboardsForCurrentFrame(RtInstance& currentInstance,
                                                         CameraType::Enum cameraType,
                                                         const Vector3& cameraViewDirection) {
    // m_billboards is cleared every frame in onFrameEnd, so reset the per-instance
    // count and let createBeams / createBillboards re-populate m_billboards and
    // re-stamp m_firstBillboard / m_billboardCount for this frame.
    const uint32_t previousBillboardCount = currentInstance.m_billboardCount;
    currentInstance.m_billboardCount = 0;

    // Note: instance.mask is not part of this guard. createBillboards() and createBeams()
    // intentionally clear bits from the mask (for player-model particles the mask ends up
    // at 0), so re-checking mask on the next frame would skip the very instances that
    // still need their billboards re-populated on the preserve path.
    if (!(RtxOptions::enableSeparateUnorderedApproximations() &&
          (cameraType == CameraType::Main || cameraType == CameraType::ViewModel) &&
          currentInstance.m_isUnordered &&
          !currentInstance.m_isHidden)) {
      return;
    }

    if (currentInstance.testCategoryFlags(InstanceCategories::Beam)) {
      createBeams(currentInstance);
    } else if (!currentInstance.surface.alphaState.isDecal) {
      createBillboards(currentInstance, cameraViewDirection);
    }

    if (currentInstance.m_billboardCount != previousBillboardCount) {
      currentInstance.m_blasDirty = true;
      currentInstance.m_billboardGeometryDirty = true;
    }
  }

  void InstanceManager::createBillboards(RtInstance& instance, const Vector3& cameraViewDirection)
  {
    const RasterGeometry& geometryData = instance.getBlas()->input.getGeometryData();

    constexpr uint32_t indicesPerQuad = 6;

    // Check if this is a supported geometry first
    if (geometryData.indexCount < indicesPerQuad || 
        (geometryData.indexCount % indicesPerQuad) != 0 ||
        geometryData.indexBuffer.indexType() != VK_INDEX_TYPE_UINT16 ||
        geometryData.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST)
      return;
    
    const GeometryBufferData bufferData(geometryData);

    // Check if the necessary buffers exist
    // Warning: do not generate billboards for instances without indices as other code sections using billboards expect indices to be present
    if (!bufferData.indexData || !bufferData.positionData || !bufferData.texcoordData)
      return;

    // The texcoords leave out the scroll offset, so that the opacity micromap hash stays stable
    // the same way it does for spritesheet animation. The offset is only added to the shaded UVs.
    const Matrix4& textureTransform = instance.surface.textureTransform;
    const bool hasNonIdentityTextureTransform = textureTransform != Matrix4();
    const Vector2 textureScrollOffset = instance.surface.getTextureScrollOffset(GlobalTime::get().absoluteTimeUs());
    bool bSuccess = true;
    bool areAllBillboardsValidIntersectionCandidates = true;
    uint32_t billboardCount = 0;
    instance.m_firstBillboard = m_billboards.size();

    const Matrix4 instanceTransform = instance.getTransform();

    // Go over all quads in this draw call.
    // Note: decals are often batched into a few draw calls, and we want to offset each decal separately.
    for (int indexOffset = 0; indexOffset + indicesPerQuad <= geometryData.indexCount; indexOffset += indicesPerQuad) {
      // Load indices for a quad
      uint16_t indices[indicesPerQuad];
      for (size_t idx = 0; idx < indicesPerQuad; ++idx) {
        indices[idx] = bufferData.getIndex(idx + indexOffset);
      }

      // Make sure that these indices follow a known quad pattern: A, B, C, A, C, D
      // If they don't, we can't process this "quad" - so, cancel the whole instance.
      if (indices[0] != indices[3] || indices[2] != indices[4]) {
        ONCE(Logger::info("[RTX] InstanceManager: detected unsupported quad index layout for billboard creation"));
        // This quad is incompatible altogether. Abort processing billboards for this instance and skip billboard processing for it
        bSuccess = false;
        break;
      }
      
      // Load data for a triangle
      Vector3 positions[3];
      Vector2 texcoords[4];
      uint8_t vertexOpacities8bit[4] = {};
      
      for (size_t idx = 0; idx < 3; ++idx) {
        const uint16_t currentIndex = indices[idx];

        Vector4 objectSpacePosition = Vector4(bufferData.getPosition(currentIndex), 1.0f);

        positions[idx] = (instanceTransform * objectSpacePosition).xyz();

        texcoords[idx] = bufferData.getTexCoord(currentIndex);

        if (hasNonIdentityTextureTransform) {
          texcoords[idx] = transformTexcoord(textureTransform, texcoords[idx]);
        }

        if (bufferData.vertexColorData)
          vertexOpacities8bit[idx] = bufferData.getVertexColor(indices[idx]) >> 24;
      }

      // Load one vertex color - assuming that the entire billboard uses the same color
      uint32_t vertexColor = ~0u;
      if (bufferData.vertexColorData)
        vertexColor = bufferData.getVertexColor(indices[0]);

      // Compute the normal
      const Vector3 xVector { positions[2] - positions[1] };
      const Vector3 yVector { positions[1] - positions[0] };
      const Vector3 center { (positions[2] + positions[0]) * 0.5f };

      IntersectionBillboard billboard;

      const bool centerIsSpecial = isFpSpecial(center.x) || isFpSpecial(center.y) || isFpSpecial(center.z);
      if (centerIsSpecial) {
        areAllBillboardsValidIntersectionCandidates = false;
      }

      const float xLength = length(xVector);
      const float yLength = length(yVector);
      const float dotAxes = dot(xVector, yVector) / (xLength * yLength);
      // Note: This could probably be handled in a better way (like skipping this quad) rather than just assigning
      // a fallback normal, but this is simple enough.
      const Vector3 normal = safeNormalize(cross(xVector, yVector), Vector3(0.0f, 0.0f, 1.0f));
      const float normalDotCamera = dot(normal, cameraViewDirection);

      // Limit the set of particles that are turned into intersection primitives:
      // - Must be roughly square
      const bool isSquare = xLength <= yLength * 1.5f && yLength <= xLength * 1.5f;
      // - The original quad must have perpendicular sides
      const bool hasPerpendicularSides = std::abs(dotAxes) < 0.01f;
      // - Must be in the camera view plane, i.e. only auto-oriented particles, not world-space ones
      //   (except player model particles, which are oriented towards the camera and not in the view plane)
      const bool isInViewPlane = std::abs(normalDotCamera) > 0.99f;
      // Assume that all billboards on the player model are camera facing
      const bool isCameraFacing = instance.m_isPlayerModel;
      if (!isSquare || !hasPerpendicularSides || !isInViewPlane && !isCameraFacing) {
        areAllBillboardsValidIntersectionCandidates = false;
      }

      const Vector2 xVectorUV { texcoords[2] - texcoords[1] };
      const Vector2 yVectorUV { texcoords[1] - texcoords[0] };
      const Vector2 centerUV { (texcoords[2] + texcoords[0]) * 0.5f + textureScrollOffset };

      // Fill in data for the quad's last/4th vertex
      texcoords[3] = bufferData.getTexCoord(indices[5]);
      if (bufferData.vertexColorData)
        vertexOpacities8bit[3] = bufferData.getVertexColor(indices[5]) >> 24;

      billboard.center = center;
      billboard.xAxis = xVector / xLength;
      billboard.width = xLength;
      billboard.yAxis = yVector / yLength;
      billboard.height = yLength;
      billboard.xAxisUV = xVectorUV * 0.5f;
      billboard.yAxisUV = yVectorUV * 0.5f;
      billboard.centerUV = centerUV;
      billboard.instance = &instance;
      billboard.vertexColor = vertexColor;
      billboard.instanceMask = computeBillboardIntersectionPrimitiveMask(instance);
      billboard.texCoordHash = XXH64(texcoords, sizeof(texcoords), kEmptyHash);
      billboard.vertexOpacityHash = XXH64(vertexOpacities8bit, sizeof(vertexOpacities8bit), kEmptyHash);
      billboard.allowAsIntersectionPrimitive = true;
      billboard.isBeam = false;
      billboard.isCameraFacing = isCameraFacing;
      m_billboards.push_back(billboard);
      ++billboardCount;
    }

    if (bSuccess) {
      instance.m_billboardCount = billboardCount;

      if (areAllBillboardsValidIntersectionCandidates) {
        // Update the instance mask to hide it from rays that look only for intersection billboards.
        instance.getVkInstance().mask &= OBJECT_MASK_UNORDERED_ALL_GEOMETRY;
      } else {
        // Disable the rest of the billboards as intersection primitives since only a single mask can be used
        // per instance
        for (uint32_t i = m_billboards.size() - instance.m_billboardCount; i < m_billboards.size(); i++) {
          IntersectionBillboard& billboard = m_billboards[i];
          billboard.allowAsIntersectionPrimitive = false;
        }
        // Triangle catches intersection-primitive rays as the fallback (since the billboards
        // can't this frame). OR in the matching _INTERSECTION_PRIMITIVE bits so the triangle
        // mask ends in the canonical "_GEOMETRY | _INTERSECTION_PRIMITIVE" state.
        instance.getVkInstance().mask |= computeBillboardIntersectionPrimitiveMask(instance);
      }
    } else {
      // Revert the billboards that were created successfully before the first failure,
      // because one of the failed to be created
      m_billboards.erase(m_billboards.end() - billboardCount, m_billboards.end());
    }
  }

  void InstanceManager::createBeams(RtInstance& instance) {
    const RasterGeometry& geometryData = instance.getBlas()->input.getGeometryData();

    // Check if this is a supported geometry first
    if (geometryData.indexCount < 4 ||
        (geometryData.indexCount % 2) != 0 ||
        geometryData.indexBuffer.indexType() != VK_INDEX_TYPE_UINT16 ||
        geometryData.topology != VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP)
      return;

    const GeometryBufferData bufferData(geometryData);

    // Check if the necessary buffers exist
    if (!bufferData.indexData || !bufferData.positionData || !bufferData.texcoordData)
      return;

    const Matrix4 textureTransform = instance.surface.getTextureTransform(GlobalTime::get().absoluteTimeUs());
    const bool hasNonIdentityTextureTransform = textureTransform != Matrix4();

    // Extract the beams from the triangle strip.
    // Start by loading the first 2 indices.
    uint16_t indices[4];
    indices[0] = bufferData.getIndex(0);
    indices[1] = bufferData.getIndex(1);

    for (int index = 2; index < geometryData.indexCount - 1; index += 2) {
      // When there are multiple beams packed into one triangle strip, they are separated
      // by a pair of repeating indices, such as: (0 1 2 3) 3 4 (4 5 6 7)
      // We want to keep looking at indices until either the end of the strip is reached,
      // or until we detect such a repeating pair. In the latter case, we skip the pair
      // at the end of this loop.
      const bool endOfStrip = index >= geometryData.indexCount - 2;
      const bool restart = !endOfStrip && (bufferData.getIndex(index + 1) == bufferData.getIndex(index + 2));

      if (!endOfStrip && !restart)
        continue;

      // Load the indices of the last 2 vertices of the beam.
      indices[2] = bufferData.getIndex(index);
      indices[3] = bufferData.getIndex(index + 1);

      // Load the source data for the 4 vertices that define our beam.
      Vector3 positions[4];
      Vector2 texcoords[4];
      for (int i = 0; i < 4; ++i) {
        positions[i] = bufferData.getPosition(indices[i]);
        texcoords[i] = bufferData.getTexCoord(indices[i]);
        if (hasNonIdentityTextureTransform) {
          texcoords[i] = transformTexcoord(textureTransform, texcoords[i]);
        }
      }

      // Load one vertex color - assuming that the entire beam uses the same color
      uint32_t vertexColor = ~0u;
      if (bufferData.vertexColorData)
        vertexColor = bufferData.getVertexColor(indices[0]);

      // Extract the beam cylinder axis, length and width from the vertices.
      // Note that the 4 vertices are not necessarily coplanar: the beam is tessellated
      // in the axial direction, and each segment is rotated separately to face the camera.
      // The vertices are laid out in a triangle strip order:
      //     0-2
      //  -- |/| --> axis
      //     1-3
      const Vector3 startPosition = (positions[0] + positions[1]) * 0.5f;
      const Vector3 endPosition = (positions[2] + positions[3]) * 0.5f;
      const float beamWidth = length(positions[1] - positions[0]);
      const float beamLength = length(endPosition - startPosition);

      // Fill out the billboard struct.
      IntersectionBillboard billboard;
      billboard.center = (startPosition + endPosition) * 0.5f;
      billboard.xAxis = normalize(positions[1] - positions[0]);
      billboard.width = beamWidth;
      billboard.yAxis = normalize(endPosition - startPosition);
      billboard.height = beamLength;
      billboard.xAxisUV = (texcoords[1] - texcoords[0]) * 0.5f;
      billboard.yAxisUV = (texcoords[2] - texcoords[0]) * 0.5f;
      billboard.centerUV = (texcoords[0] + texcoords[3]) * 0.5f;
      billboard.vertexColor = vertexColor;
      billboard.instanceMask = computeBillboardIntersectionPrimitiveMask(instance);
      billboard.instance = &instance;
      billboard.texCoordHash = 0;
      billboard.vertexOpacityHash = 0;
      billboard.allowAsIntersectionPrimitive = true;
      billboard.isBeam = true;
      billboard.isCameraFacing = false;
      m_billboards.push_back(billboard);

      // If there are enough vertices left in the strip to fit one more beam, after the separator pair,
      // skip the separator and load the first two indices of the next beam.
      if (geometryData.indexCount - static_cast<uint32_t>(index) >= 8) {
        index += 4;
        indices[0] = bufferData.getIndex(index);
        indices[1] = bufferData.getIndex(index + 1);
      }
    }

    instance.getVkInstance().mask &= OBJECT_MASK_UNORDERED_ALL_GEOMETRY;

    // Note: setting the instance's billboardCount to 0 here because we don't need either of the uses of that count:
    // - Beams cannot be parts of a player model;
    // - Beams should not be split into quads for OMM reuse.
    instance.m_billboardCount = 0;
  }

  const XXH64_hash_t RtInstance::calculateAntiCullingHash() const {
    if (RtxOptions::AntiCulling::isObjectAntiCullingEnabled()) {
      const Vector3 pos = getWorldPosition();
      const XXH64_hash_t posHash = XXH3_64bits(&pos, sizeof(pos));
      XXH64_hash_t antiCullingHash = XXH3_64bits_withSeed(&m_materialDataHash, sizeof(XXH64_hash_t), posHash);

      if (RtxOptions::AntiCulling::Object::hashInstanceWithBoundingBoxHash() &&
          RtxOptions::needsMeshBoundingBox()) {
        const AxisAlignedBoundingBox& boundingBox = getBlas()->input.getGeometryData().boundingBox;
        const XXH64_hash_t bboxHash = boundingBox.calculateHash();
        antiCullingHash = XXH3_64bits_withSeed(&bboxHash, sizeof(antiCullingHash), antiCullingHash);
      }
      return antiCullingHash;
    }

    return XXH64_hash_t();
  }
}  // namespace dxvk
