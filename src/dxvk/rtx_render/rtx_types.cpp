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
#include <algorithm>

#include "rtx_types.h"
#include "rtx_asset_replacer.h"
#include "rtx_options.h"
#include "rtx_terrain_baker.h"
#include "rtx_instance_manager.h"
#include "rtx_light_manager.h"
#include "graph/rtx_graph_instance.h"
#include "dxvk_scoped_annotation.h"

#include <mutex>
#include <unordered_set>
#include <cmath>

namespace dxvk {

  // NV-DXVK [BonePalOob probe]: see BonePalette::operator[] in rtx_types.h.
  std::atomic<uint64_t> g_bonePaletteOobReads { 0u };

  // Instance constructor, getter, and assignment operator
  PrimInstance::PrimInstance(RtInstance* instance) : m_type(Type::Instance) {
    m_ptr.instance = instance;
  }
  RtInstance* PrimInstance::getInstance() const {
    if (m_type != Type::Instance) {
      return nullptr;
    }
    return m_ptr.instance;
  }

  // Light constructor, getter, and assignment operator
  PrimInstance::PrimInstance(RtLight* light) : m_type(Type::Light) {
    m_ptr.light = light;
  }
  RtLight* PrimInstance::getLight() const {
    if (m_type != Type::Light) {
      return nullptr;
    }
    return m_ptr.light;
  }

  // Graph constructor, getter, and assignment operator
  PrimInstance::PrimInstance(GraphInstance* graph) : m_type(Type::Graph) {
    m_ptr.graph = graph;
  }
  GraphInstance* PrimInstance::getGraph() const {
    if (m_type != Type::Graph) {
      return nullptr;
    }
    return m_ptr.graph;
  }

  PrimInstance::Type PrimInstance::getType() const {
    if (m_ptr.untyped == nullptr) {
      return Type::None;
    }
    return m_type;
  }

  PrimInstance::PrimInstance(void* owner, Type type) : m_type(type) {
    m_ptr.untyped = owner;
  }

  void* PrimInstance::getUntyped() const {
    return m_ptr.untyped;
  }

  void PrimInstance::setReplacementInstance(ReplacementInstance* replacementInstance, size_t replacementIndex) {
    PrimInstanceOwner* prim = nullptr;
    if (m_type == Type::Instance) {
      prim = &m_ptr.instance->getPrimInstanceOwner();
    } else if (m_type == Type::Light) {
      prim = &m_ptr.light->getPrimInstanceOwner();
    } else if (m_type == Type::Graph) {
      prim = &m_ptr.graph->getPrimInstanceOwner();
    }

    if (prim) {
      prim->setReplacementInstance(replacementInstance, replacementIndex, m_ptr.untyped, m_type);
    }
  }

  std::ostream& operator << (std::ostream& os, PrimInstance::Type type) {
    switch (type) {
      ENUM_NAME(PrimInstance::Type::Instance);
      ENUM_NAME(PrimInstance::Type::Light);
      ENUM_NAME(PrimInstance::Type::Graph);
      ENUM_NAME(PrimInstance::Type::None);
    }
    return os << static_cast<uint8_t>(type);
  }

  std::ostream& operator << (std::ostream& os, FogMode mode) {
    switch (mode) {
      ENUM_NAME(FogMode::None);
      ENUM_NAME(FogMode::Exp);
      ENUM_NAME(FogMode::Exp2);
      ENUM_NAME(FogMode::Linear);
    }
    return os << static_cast<uint32_t>(mode);
  }

  ReplacementInstance::~ReplacementInstance() {
    clear();
  }

  void ReplacementInstance::clear() {
    // Mark all prim entities for GC and detach their back-pointers, then drop
    // the prim/root slots, the active-replacements tracking pointer, and the
    // cached aggregate bounding boxes so the RI is in a clean "no replacement
    // attached" state. setup() is the matching re-init.
    for (size_t i = 0; i < prims.size(); i++) {
      RtInstance* subInstance = prims[i].getInstance();
      if (subInstance) {
        subInstance->markForGarbageCollection();
      }
      GraphInstance* graphInstance = prims[i].getGraph();
      if (graphInstance) {
        graphInstance->removeInstance();
      }
      RtLight* light = prims[i].getLight();
      if (light) {
        light->markForGarbageCollection();
      }
      prims[i].setReplacementInstance(nullptr, kInvalidReplacementIndex);
    }
    prims.clear();
    root = PrimInstance();
    activeReplacements.reset();
    legacyMaterialIdentityHash = kEmptyHash;
    geometryBoundingBox.invalidate();
    lightBoundingBox.invalidate();
    boundingBoxDirty = true;
    dirtyFlags = kAllDirtyFlags;
  }

  ReplacementInstance::ReplacementInstance(const LookupKey& key, uint32_t newId, uint32_t frameId)
      : id(newId)
      , identityHash(key.identityHash)
      , spatialMapHash(key.spatialMapHash)
      , materialHash(key.materialHash)
      , originalMeshHash(key.originalMeshHash)
      , vertexPositionHash(key.vertexPositionHash)
      , centroid(key.worldPos)
      , prevCentroid(key.worldPos)
      , pose(key.pose.value_or(Pose { key.worldPos }))
      , frameCreated(frameId)
      , textureTransform(key.textureTransform)
      , texgenMode(key.texgenMode) {
    // No prior data to diff against; every field is effectively new. Set all
    // dirty bits so downstream update logic that gates individual steps on
    // specific bits runs the full update on the RI's first submission.
    dirtyFlags = kAllDirtyFlags;
  }

  void ReplacementInstance::setup(PrimInstance newRoot, size_t numPrims,
                                  std::shared_ptr<const ReplacementBucket> replacements) {
    clear();
    prims.resize(numPrims);
    root = newRoot;
    activeReplacements = std::move(replacements);
  }

  void ReplacementInstance::recalculateBoundingBox(
      const Matrix4& newObjectToWorld,
      const AxisAlignedBoundingBox* originalGeometryBBox) {
    objectToWorld = newObjectToWorld;

    if (!boundingBoxDirty) {
      return;
    }

    AxisAlignedBoundingBox geoBBox;
    AxisAlignedBoundingBox litBBox;

    if (activeReplacements == nullptr) {
      geoBBox = *originalGeometryBBox;
    } else {
      for (const auto& replacement : activeReplacements->replacements) {
        if (replacement.includeOriginal && originalGeometryBBox != nullptr) {
          geoBBox.unionWith(*originalGeometryBBox);
        } else if (replacement.type == AssetReplacement::eMesh && replacement.geometry != nullptr) {
          const AxisAlignedBoundingBox& srcBBox = replacement.geometry->data.boundingBox;
          if (srcBBox.isValid()) {
            const Vector3& mn = srcBBox.minPos;
            const Vector3& mx = srcBBox.maxPos;
            const Vector3 corners[8] = {
              Vector3(mn.x, mn.y, mn.z), Vector3(mx.x, mn.y, mn.z),
              Vector3(mn.x, mx.y, mn.z), Vector3(mn.x, mn.y, mx.z),
              Vector3(mx.x, mx.y, mn.z), Vector3(mn.x, mx.y, mx.z),
              Vector3(mx.x, mn.y, mx.z), Vector3(mx.x, mx.y, mx.z)
            };
            for (const Vector3& corner : corners) {
              const Vector3 transformed = (replacement.replacementToObject * Vector4(corner, 1.0f)).xyz();
              for (uint32_t j = 0; j < 3; j++) {
                geoBBox.minPos[j] = std::min(geoBBox.minPos[j], transformed[j]);
                geoBBox.maxPos[j] = std::max(geoBBox.maxPos[j], transformed[j]);
              }
            }
          }
        } else if (replacement.type == AssetReplacement::eLight && replacement.lightData.has_value()) {
          RtLight objectSpaceLight = replacement.lightData->toRtLight();
          const Vector3 pos = objectSpaceLight.getPosition();
          float lightRadius = 0.f;
          if (objectSpaceLight.getType() == RtLightType::Sphere) {
            lightRadius = objectSpaceLight.getSphereLight().getRadius();
          }
          for (uint32_t j = 0; j < 3; j++) {
            litBBox.minPos[j] = std::min(litBBox.minPos[j], pos[j] - lightRadius);
            litBBox.maxPos[j] = std::max(litBBox.maxPos[j], pos[j] + lightRadius);
          }
        }
      }
    }

    if (geoBBox.isValid()) {
      geometryBoundingBox = geoBBox;
    }
    if (litBBox.isValid()) {
      lightBoundingBox = litBBox;
    }
    boundingBoxDirty = false;
  }

  bool PrimInstanceOwner::isRoot(const void* owner) const {
    return m_replacementInstance != nullptr
      && m_replacementIndex != ReplacementInstance::kInvalidReplacementIndex
      && m_replacementInstance->root.getUntyped() == owner;
  }

  void PrimInstanceOwner::setReplacementInstance(ReplacementInstance* replacementInstance, size_t replacementIndex, void* owner, PrimInstance::Type type) {
    // No-op if already linked to the same slot
    if (m_replacementInstance == replacementInstance && m_replacementIndex == replacementIndex) {
      return;
    }

    // Unlink from current ReplacementInstance
    if (m_replacementInstance != nullptr &&
        m_replacementIndex < m_replacementInstance->prims.size()) {
      PrimInstance& currentSlot = m_replacementInstance->prims[m_replacementIndex];
      if (currentSlot.getUntyped() == owner) {
        currentSlot = PrimInstance();
      }
      if (m_replacementInstance->root.getUntyped() == owner) {
        m_replacementInstance->root = PrimInstance();
      }
    }

    // Link to new ReplacementInstance
    m_replacementInstance = replacementInstance;
    m_replacementIndex = replacementIndex;

    if (m_replacementInstance != nullptr &&
        m_replacementIndex < m_replacementInstance->prims.size()) {
      PrimInstance& targetSlot = m_replacementInstance->prims[m_replacementIndex];
      if (targetSlot.getUntyped() != nullptr && targetSlot.getUntyped() != owner) {
        targetSlot.setReplacementInstance(nullptr, ReplacementInstance::kInvalidReplacementIndex);
      }
      targetSlot = PrimInstance(owner, type);
    }
  }

  uint32_t RasterGeometry::calculatePrimitiveCount() const {
    const uint32_t elementCount = usesIndices() ? indexCount : vertexCount;
    switch (topology) {
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return elementCount / 3;

    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return elementCount >= 3
        ? elementCount - 2
        : 0;

    default:
      assert(!"Unsupported primitive topology");
      return UINT32_MAX;
    }
  }

  bool DrawCallState::finalizePendingFutures(const RtCamera* pLastCamera) {
    ScopedCpuProfileZone();
    // Geometry hashes are vital, and cannot be disabled, so its important we get valid data (hence the return type)
    const bool valid = finalizeGeometryHashes();
    if (valid) {
      // NV-DXVK [MatDefer]: resolve the deferred material compute BEFORE anything
      // consumer-side reads materialData. setupCategoriesForGeometry (below) and the
      // [SpawnGeomDiag.FinalCats] log both read getMaterialData().getColorTexture()/
      // getHash(); scene_manager::processDrawCallState reads the full material next.
      // No-op when the compute ran synchronously (invalid future).
      finalizeMaterialData();

      // Bounding boxes (if enabled) will be finalized here, default is FLT_MAX bounds
      finalizeGeometryBoundingBox();

      // Skinning processing will be finalized here, if object requires skinning
      finalizeSkinningData(pLastCamera);

      // Update any categories that require geometry hash
      setupCategoriesForGeometry();

      // [SpawnGeomDiag.FinalCats] At the end of finalisation, log the
      // category flags actually set on this DrawCallState along with
      // the source texture/material hash + vsHash so we can identify
      // every draw (especially the floor's draw) and see what
      // routing-altering tags it has BEFORE it reaches submitDrawState
      // / addBlas. Throttled to one log per (textureHash, vsHash)
      // tuple so log volume stays bounded.
      // NOTE: I'm intentionally NOT calling setupCategoriesForTexture()
      // here — that function is dead code in this branch (zero call
      // sites) and re-enabling it would change runtime semantics, not
      // just diagnostics. We surface the existing state instead.
      //
      // NV-DXVK [perf] slice 0 (2026-09-13): gated on rtx.logGeomDiag with the
      // rest of the [SpawnGeomDiag] family. Ungated it took a process-global
      // mutex, an unordered_set insert and a texture image hash on EVERY
      // finalize, forever, to decide whether to print a one-shot line -- and
      // since slice 6 finalize runs in the flush pre-pass on the frame thread,
      // the pole. Same defect class as the merged DrawOut probe.
      if (RtxOptions::logGeomDiag()) {
        const uint64_t textureHash = static_cast<uint64_t>(
          getMaterialData().getColorTexture().getImageHash());
        const uint64_t vsHi = static_cast<uint64_t>(
          getTransformData().vertexShaderHash);
        static std::mutex sFinalCatLogMu;
        static std::unordered_set<uint64_t> sFinalCatLogSeen;
        const uint64_t key = textureHash ^ (vsHi + 0x9e3779b97f4a7c15ull);
        bool first = false;
        {
          std::lock_guard<std::mutex> lk(sFinalCatLogMu);
          first = sFinalCatLogSeen.insert(key).second;
        }
        if (first) {
          std::string tags;
          auto add = [&](InstanceCategories c, const char* name) {
            if (categories.test(c)) { tags += name; tags += ","; }
          };
          add(InstanceCategories::Hidden,           "Hidden");
          add(InstanceCategories::Ignore,           "Ignore");
          add(InstanceCategories::Sky,              "Sky");
          add(InstanceCategories::Terrain,          "Terrain");
          add(InstanceCategories::Particle,         "Particle");
          add(InstanceCategories::WorldUI,          "WorldUI");
          add(InstanceCategories::WorldMatte,       "WorldMatte");
          add(InstanceCategories::DecalStatic,      "DecalStatic");
          add(InstanceCategories::DecalDynamic,     "DecalDynamic");
          add(InstanceCategories::DecalSingleOffset,"DecalSingleOffset");
          add(InstanceCategories::DecalNoOffset,    "DecalNoOffset");
          add(InstanceCategories::ThirdPersonPlayerModel, "PlayerModel");
          add(InstanceCategories::ThirdPersonPlayerBody,  "PlayerBody");
          add(InstanceCategories::Beam,             "Beam");
          add(InstanceCategories::ParticleEmitter,  "Emitter");
          add(InstanceCategories::AnimatedWater,    "AnimWater");
          add(InstanceCategories::IgnoreLights,         "IgnoreLights");
          add(InstanceCategories::IgnoreAlphaChannel,   "IgnoreAlpha");
          add(InstanceCategories::IgnoreBakedLighting,  "IgnoreBaked");
          add(InstanceCategories::IgnoreAntiCulling,    "IgnoreAntiCull");
          add(InstanceCategories::IgnoreMotionBlur,     "IgnoreMotionBlur");
          add(InstanceCategories::IgnoreOpacityMicromap,"IgnoreOMM");
          if (tags.empty()) tags = "none";
          else tags.pop_back();
          Logger::info(str::format(
            "[SpawnGeomDiag.FinalCats] textureHash=0x", std::hex, textureHash, std::dec,
            " vsHash=0x", std::hex, vsHi, std::dec,
            " primaryHash=0x", std::hex,
            static_cast<uint64_t>(getMaterialData().getHash()), std::dec,
            " cats=", tags));
        }
      }

      return true;
    }

    return false;
  }

  bool DrawCallState::isEye() const {
    if (RtxOptions::Eye::enable() && RtxOptions::Eye::assumeViewTexgenModeAsEye()) {
      return getTransformData().texgenMode == TexGenMode::ViewPositions;
    }
    return false;
  }

  bool DrawCallState::finalizeGeometryHashes() {
    // NV-DXVK [BatchSubmitDraw]: with rtx.batchHashes the hashes are computed in the
    // frame-end parallel-for (flushGeometryBatch) and written straight into
    // geometryData.hashes — there is no future to resolve. Accept that pre-computed
    // case; otherwise the future must be present (unchanged non-batch behaviour: an
    // absent future with an empty position hash means the hash job never ran → invalid).
    if (geometryData.futureGeometryHashes.valid()) {
      geometryData.hashes = geometryData.futureGeometryHashes.get();
    } else if (geometryData.hashes[HashComponents::VertexPosition] == kEmptyHash) {
      return false;
    }

    if (geometryData.hashes[HashComponents::VertexPosition] == kEmptyHash) {
      throw DxvkError("Position hash should never be empty");
    }

    // NV-DXVK [perf + correctness] 2026-08-07: build the precombined rule cache HERE.
    //
    // This is the one point on the D3D11 draw path where `hashes` becomes final --
    // either resolved from the future above or pre-computed by the batch path -- so
    // it is the only correct place to combine them.
    //
    // CORRECTNESS: precombine() previously had three callers (USD mods, the particle
    // system, the remix API) and none of them are on this path, so draw-path geometry
    // reached GeometryHashes::getHashForRule with precombined[] never written. The
    // constructor memsets `fields` only. Those getters returned the array
    // unconditionally, i.e. uninitialised memory used as a geometry identity.
    //
    // PERFORMANCE: this runs once per DRAW (~1,060/frame). getHashForRule is called
    // once per INSTANCE (~15,500/frame) -- notably by computeInstStateKey for the
    // asset hash -- and without a cache slot the configured rule fell through to the
    // 9-iteration generic combiner on every one of those calls. Passing the rule's
    // raw mask gives it slot 5, turning that into a compare plus an array read.
    // ~14.6x fewer combines, and the combine moves off the per-instance path.
    geometryData.hashes.precombine(RtxOptions::geometryAssetHashRule().raw());

    return true;
  }

  void DrawCallState::finalizeGeometryBoundingBox() {
    if (geometryData.futureBoundingBox.valid())
      geometryData.boundingBox = geometryData.futureBoundingBox.get();

    // [SpikeBBox] s2s hull-trim "spikes": the bbox future resolves HERE, AFTER
    // SubmitDraw — which is why d3d11_rtx's [SpikeGeo]/[PickGeo] saw it invalid.
    // dxvk computes this OBJECT-space bbox by reading the draw's actual verts, so
    // a spike vertex blows it out. Gated on the two spike VS hashes (0x29566a60
    // s2s_metal_trims_01, 0x29a262 s2s_wall_trim_03); deduped per drawCallID
    // (cap 64). bbExt huge => a spike vertex IS in the geometry; bbExt normal
    // (trim-piece sized) => the "spike" is shading, not geometry.
    {
      const uint64_t vs = static_cast<uint64_t>(transformData.vertexShaderHash);
      if ((vs == 0x29566a60d473af50ull || vs == 0x29a262d2e574b21cull)
          && geometryData.boundingBox.isValid()) {
        static std::mutex s_sbMu; static std::unordered_set<uint32_t> s_sbSeen;
        bool fresh = false;
        { std::lock_guard<std::mutex> g(s_sbMu);
          if (s_sbSeen.size() < 64u && s_sbSeen.insert(drawCallID).second) fresh = true; }
        if (fresh) {
          const auto& bb = geometryData.boundingBox;
          const Vector3 ext = bb.maxPos - bb.minPos;
          Logger::warn(str::format(
            "[SpikeBBox] drawId=", drawCallID, " VS=0x", std::hex, vs, std::dec,
            " verts=", geometryData.vertexCount,
            " bbExt=", (ext.x + ext.y + ext.z),
            " bbMin=(", bb.minPos.x, ",", bb.minPos.y, ",", bb.minPos.z, ")",
            " bbMax=(", bb.maxPos.x, ",", bb.maxPos.y, ",", bb.maxPos.z, ")"));
        }
      }
    }
  }

  void DrawCallState::finalizeMaterialData() {
    // NV-DXVK [MatDefer]: the worker started from a COPY of the synchronously
    // resolved materialData (textures/samplers/sourceIsUnlitUI/blendMode already
    // set) and filled in the compute-only fields, so overwriting the whole struct
    // is correct — the resolved fields round-trip unchanged. Nothing on the game
    // thread writes materialData between the resolve and EmitCs (audited: only
    // sourceIsUnlitUI/blendMode/colorTextures[0] are READ), so no write is lost.
    if (futureMaterialData.valid()) {
      materialData = *futureMaterialData.get();
    }
  }

  void DrawCallState::finalizeSkinningData(const RtCamera* pLastCamera) {
    // NV-DXVK start: Support both async (futureSkinningData) and pre-populated skinningData paths.
    // The D3D11 layer populates skinningData directly when capturing per-vertex bone data.
    if (futureSkinningData.valid()) {
      skinningData = futureSkinningData.get();
    }

    // NV-DXVK [SkinPlace]: the SAME 811-vtx mesh reaches the TLAS with
    // o2wT=(0,0,0) under one VS permutation and o2wT=camPos under another —
    // measured in one frame, same albedo hash, same PS:
    //   [SkyDiag] vs=0x29cb608ecc5f69fa ... v=811 i=3720 o2wT=(0,0,0)
    //   [SkyDiag] vs=0x28d6a40d7ef896e0 ... v=811 i=3720 o2wT=(-4087.5,11155.4,10112.8)
    // The camPos copy also carries propId=0x0 while the placed copy has a real
    // stable prop id. Reading the code alone cannot decide between the two live
    // candidates: (a) the decompose block below is skipped entirely so the raw
    // D3D11 objectToWorld survives, or (b) it runs but fusedMode != None, so
    // line "objectToView = worldToView" never executes and the inverse() does
    // not collapse to identity. Both produce exactly the observed values, so
    // this records the inputs AND the before/after matrices instead of
    // inferring the branch from arithmetic.
    //
    // Keyed on rtx.debug.dumpVertexShaders: costs nothing unless a hash is
    // listed, and is capped so a listed hash cannot flood the log. Pure
    // logging — no behaviour change.
    const bool skinPlaceLog =
      !RtxOptions::dumpVertexShaders().empty()
      && lookupHash(RtxOptions::dumpVertexShaders(), transformData.vertexShaderHash);
    const Matrix4 skinPlacePreO2w = transformData.objectToWorld;
    const Matrix4 skinPlacePreO2v = transformData.objectToView;
    const Matrix4 skinPlacePreW2v = transformData.worldToView;
    const bool skinPlaceEntered =
      (skinningData.numBones > 0 && geometryData.blendWeightBuffer.defined());
    const uint32_t skinPlacePreNumBones = skinningData.numBones;
    const uint32_t skinPlacePreBonesPerVtx = skinningData.numBonesPerVertex;
    const bool skinPlacePreBlendBuf = geometryData.blendWeightBuffer.defined();

    // Process skinning if we have bone data (from either path)
    if (skinningData.numBones > 0 && geometryData.blendWeightBuffer.defined()) {
      assert(skinningData.numBonesPerVertex <= 4);

      const auto fusedMode = RtxOptions::fusedWorldViewMode();
      // NV-DXVK [SkinDecomposeRevive] (a): the draw-camera decompose reads only
      // this draw's own matrices, so a null pLastCamera must not block it — it
      // is needed solely by the fallback below. pLastCamera is null on 100% of
      // TF2 skinned draws, so this gate made the whole block dead code. See
      // skinDecomposeRevive in rtx_options.h.
      const bool skinReviveDecompose =
        RtxOptions::skinDecomposeRevive() && RtxOptions::tf2SkinnedUseDrawCamera();
      if (RtxOptions::assumeWorldSpaceSkinnedBones()) {
        // Bones already carry world placement, so objectToWorld collapses to identity.
        if (likely(fusedMode == FusedWorldViewMode::None)) {
          transformData.objectToView = transformData.worldToView;
          transformData.objectToWorld = Matrix4();
        } else {
          transformData.objectToWorld = transformData.objectToView;
        }
      } else if (pLastCamera != nullptr || skinReviveDecompose) {
        // NV-DXVK [WidowBake]: save the draw's OWN worldToView before this
        // block overwrites it from pLastCamera (below). [WidowO2W] proved the
        // Widow leaves SubmitDraw with o2w=IDENTITY and a correct w2v, yet
        // [ShipBake] sees o2w teleported — because the rebuild here uses
        // pLastCamera, which on camera-motion frames is a STALE/WRONG camera.
        // This probe dumps the draw's own w2v vs pLastCamera's w2v vs the
        // resulting o2w, so we can confirm the mismatch at its injection point.
        const Matrix4 widowBakeDrawW2v = transformData.worldToView;
        // NV-DXVK [SkinDecomposeRevive] (b): when matrices are NOT fused,
        // objectToView already holds worldToView * objectToWorld (computed at
        // d3d11_rtx.cpp:13911-13913) and is correct. Overwriting it with
        // worldToView throws the object transform away and makes the decompose
        // below evaluate inverse(w2v) * w2v = identity, which would drop every
        // skinned mesh on the world origin the moment (a) lets it run. Leave it
        // alone so the decompose recovers inverse(w2v) * (w2v * o2w) = o2w.
        if (likely(fusedMode == FusedWorldViewMode::None)
            && !RtxOptions::skinDecomposeRevive()) {
          transformData.objectToView = transformData.worldToView;
          // Do not bother when transform is fused. Camera matrices are identity and so is worldToView.
        }
        bool usedDrawCamera = false;
        if (RtxOptions::tf2SkinnedUseDrawCamera()) {
          // NV-DXVK [StudioModelHook fix]: un-fuse the skinned objectToWorld
          // against the DRAW'S OWN worldToView — the camera this draw was
          // actually rendered with — instead of pLastCamera (the global last-
          // set / engine-hook Main). For normal titles the two are identical
          // so this is a no-op; under TF2's single-global engine-hook camera
          // they diverge and the Main-based decompose teleports the skinned
          // world-space BLAS (proven by [WidowCam]/[WidowBake]: the draw's own
          // camera isn't even registered as an RtCamera). Using the draw's own
          // camera is a mathematical identity — o2w = inverse(drawW2v) *
          // (drawW2v * trueWorld) = trueWorld — so the world placement is exact.
          //
          // SAFETY: inverse() of a degenerate/uninitialized worldToView (det~0)
          // yields NaN/inf. A NaN objectToWorld poisons the BLAS and triggers a
          // GPU device-loss (freeze/crash). So compute the candidate, and only
          // accept it if EVERY element is finite; otherwise fall through to the
          // pLastCamera path (which is always a valid camera → always finite).
          const Matrix4 candidateO2w =
            inverse(transformData.worldToView) * transformData.objectToView;
          bool finite = true;
          for (int c = 0; c < 4 && finite; ++c)
            for (int r = 0; r < 4 && finite; ++r)
              if (!std::isfinite(candidateO2w[c][r])) finite = false;
          if (finite) {
            transformData.objectToWorld = candidateO2w;
            // worldToView is left as the draw's own (NOT overwritten).
            usedDrawCamera = true;
          } else {
            // [StudioNaN] ROOT-CAUSE probe: the candidate o2w came out non-
            // finite. Dump the actual inputs so we can see WHY, not just THAT
            // it happened. Distinguishes the cases:
            //   w2vFinite=0            -> worldToView is ALREADY NaN (bug is
            //                            upstream in ExtractTransforms, not here)
            //   o2vFinite=0            -> objectToView is NaN (upstream)
            //   both finite, det3~0    -> worldToView is SINGULAR (rank-deficient
            //                            / all-zero rotation) -> inverse()=inf
            // Plus the draw identity (name/vtx/numBones/fusedMode) so we know
            // WHICH draws produce it. Capped at 30 distinct samples.
            static uint32_t s_studioNanN = 0;
            if (s_studioNanN < 30u) {
              ++s_studioNanN;
              const Matrix4& w2v = transformData.worldToView;
              const Matrix4& o2v = transformData.objectToView;
              auto isFin = [](const Matrix4& m) {
                for (int c = 0; c < 4; ++c)
                  for (int r = 0; r < 4; ++r)
                    if (!std::isfinite(m[c][r])) return false;
                return true; };
              // determinant of the 3x3 rotation block (columns 0,1,2)
              const Vector3 wc0(w2v[0][0], w2v[0][1], w2v[0][2]);
              const Vector3 wc1(w2v[1][0], w2v[1][1], w2v[1][2]);
              const Vector3 wc2(w2v[2][0], w2v[2][1], w2v[2][2]);
              const float det3 = dot(cross(wc0, wc1), wc2);
              Logger::warn(str::format(
                "[StudioNaN] n=", s_studioNanN,
                " name=", (studioModelName[0] ? studioModelName : "(none)"),
                " isWidow=", (isWidowModel ? 1 : 0),
                " vtx=", geometryData.vertexCount,
                " numBones=", skinningData.numBones,
                " fusedMode=", static_cast<uint32_t>(RtxOptions::fusedWorldViewMode()),
                " w2vFinite=", (isFin(w2v) ? 1 : 0),
                " o2vFinite=", (isFin(o2v) ? 1 : 0),
                " det3(w2v)=", det3,
                " w2vT=(", w2v[3][0], ",", w2v[3][1], ",", w2v[3][2], ")",
                " w2v_r0=(", w2v[0][0], ",", w2v[0][1], ",", w2v[0][2], ")",
                " w2v_r1=(", w2v[1][0], ",", w2v[1][1], ",", w2v[1][2], ")",
                " w2v_r2=(", w2v[2][0], ",", w2v[2][1], ",", w2v[2][2], ")"));
            }
          }
        }
        if (!usedDrawCamera) {
          // NV-DXVK [SkinDecomposeRevive]: the outer gate no longer guarantees a
          // non-null pLastCamera — the draw-camera path can now enter without
          // one. This fallback is the ONLY consumer of pLastCamera, so it must
          // null-check for itself; dereferencing here would be a hard crash on
          // every skinned draw. With no camera and no usable draw matrices there
          // is nothing to decompose against, so leave objectToWorld as it stands
          // rather than fabricating one.
          if (pLastCamera != nullptr) {
            transformData.objectToWorld = pLastCamera->getViewToWorld(false) * transformData.objectToView;
            transformData.worldToView = pLastCamera->getWorldToView(false);
          } else {
            ONCE(Logger::warn("[RTX-Compatibility-Warn] Cannot decompose the matrices for a skinned mesh because the camera is not set."));
          }
        }

        // NV-DXVK [WidowBake] consumer: raw per-call dump for the Widow
        // (by-model tag), capped to bound volume. drawW2vT = the draw's own
        // (correct) camera; camW2vT = pLastCamera (the camera actually used);
        // a mismatch IS the teleport. Requires rtx.tf2DetectWidow.
        if (isWidowModel) {
          static uint32_t s_widowBakeN = 0;
          if (s_widowBakeN < 240u) {
            ++s_widowBakeN;
            const Matrix4& o2w = transformData.objectToWorld;
            const Matrix4& o2v = transformData.objectToView;
            Logger::info(str::format(
              "[WidowBake] n=", s_widowBakeN,
              " name=", (studioModelName[0] ? studioModelName : "(none)"),
              " numBones=", skinningData.numBones,
              " drawW2vT=(", widowBakeDrawW2v[3][0], ",", widowBakeDrawW2v[3][1], ",", widowBakeDrawW2v[3][2], ")",
              " camW2vT=(", transformData.worldToView[3][0], ",", transformData.worldToView[3][1], ",", transformData.worldToView[3][2], ")",
              " o2vT=(", o2v[3][0], ",", o2v[3][1], ",", o2v[3][2], ")",
              " o2wT=(", o2w[3][0], ",", o2w[3][1], ",", o2w[3][2], ")"));
          }
        }
      } else {
        ONCE(Logger::warn("[RTX-Compatibility-Warn] Cannot decompose the matrices for a skinned mesh because the camera is not set."));
      }

      // In rare cases when the mesh is skinned but has only one active bone, skip the skinning pass
      // and bake that single bone into the objectToWorld/View matrices.
      if (skinningData.minBoneIndex + 1 == skinningData.numBones) {
        const Matrix4& skinningMatrix = skinningData.pBoneMatrices[skinningData.minBoneIndex];

        transformData.objectToWorld = transformData.objectToWorld * skinningMatrix;
        transformData.objectToView = transformData.objectToView * skinningMatrix;

        // boneHash stays stable across frames so DrawCallCache keeps pairing a draw with its own entry.
        // FullGeometryHash still separates submeshes, so a zero hash shares no BVH.
        skinningData.boneHash = 0;
        skinningData.numBones = 0;
        skinningData.numBonesPerVertex = 0;
      }

      // Store the numBonesPerVertex in the RasterGeometry as well to allow it to be overridden
      geometryData.numBonesPerVertex = skinningData.numBonesPerVertex;
    }

    // NV-DXVK [SkinPlace] consumer. Read it like this:
    //   entered=0                  -> the decompose never ran; postO2wT is the
    //                                 raw D3D11 transform. If that is camPos,
    //                                 the bug is upstream in the D3D11 layer
    //                                 and the skinning code is innocent.
    //   entered=1 && fusedMode=0   -> "objectToView = worldToView" DID run, so
    //                                 inverse(w2v)*o2v must collapse to
    //                                 identity. postO2wT=(0,0,0) confirms;
    //                                 anything else means o2w is rewritten
    //                                 after this function.
    //   entered=1 && fusedMode!=0  -> that assignment was skipped, o2v is the
    //                                 game's own, and postO2wT is whatever the
    //                                 un-fuse produced. camPos here means o2v
    //                                 came in as (near-)identity, i.e. the
    //                                 per-permutation transform extraction
    //                                 failed for this shader.
    // Compare a placed VS against a camera-welded one on the same mesh; the
    // single field that differs is the branch to fix.
    if (skinPlaceLog) {
      static std::atomic<uint32_t> s_skinPlaceN { 0u };
      if (s_skinPlaceN.fetch_add(1u, std::memory_order_relaxed) < 2000u) {
        const Matrix4& postO2w = transformData.objectToWorld;
        const Matrix4& postO2v = transformData.objectToView;
        const Matrix4& postW2v = transformData.worldToView;
        Logger::warn(str::format(
          "[SkinPlace] vs=0x", std::hex, transformData.vertexShaderHash, std::dec,
          " entered=", (skinPlaceEntered ? 1 : 0),
          " camSet=", (pLastCamera != nullptr ? 1 : 0),
          // NV-DXVK [SkinPlace] layer-1 field. worldToView arriving EXACTLY
          // identity is the origin of the whole failure: it makes objectToView
          // identity too (d3d11_rtx.cpp:13911-13913 only multiplies by w2v when
          // w2v is non-identity), and an all-identity pair is what lets the
          // pre-combined resolver fabricate an objectToWorld out of the camera.
          // m_lastWtvPathId is reset to 0 at the top of extraction and set by
          // whichever path succeeds (1,2,3,5..11); it is mirrored into
          // transformData.worldToViewPathId at d3d11_rtx.cpp:24995 but has
          // never been logged. wtvPath=0 here means NO extraction path fired at
          // all for this shader permutation -> the bug is in projection/camera
          // constant-buffer discovery, not in any transform math downstream.
          // A non-zero path with an identity result means that path ran and
          // produced identity, which points at the path itself.
          " wtvPath=", transformData.worldToViewPathId,
          " vtx=", geometryData.vertexCount,
          " preNumBones=", skinPlacePreNumBones,
          " preBonesPerVtx=", skinPlacePreBonesPerVtx,
          " preBlendWBuf=", (skinPlacePreBlendBuf ? 1 : 0),
          " fusedMode=", static_cast<uint32_t>(RtxOptions::fusedWorldViewMode()),
          " useDrawCam=", (RtxOptions::tf2SkinnedUseDrawCamera() ? 1 : 0),
          " preO2wT=(", skinPlacePreO2w[3][0], ",", skinPlacePreO2w[3][1], ",", skinPlacePreO2w[3][2], ")",
          " preO2vT=(", skinPlacePreO2v[3][0], ",", skinPlacePreO2v[3][1], ",", skinPlacePreO2v[3][2], ")",
          " preW2vT=(", skinPlacePreW2v[3][0], ",", skinPlacePreW2v[3][1], ",", skinPlacePreW2v[3][2], ")",
          " postO2wT=(", postO2w[3][0], ",", postO2w[3][1], ",", postO2w[3][2], ")",
          " postO2vT=(", postO2v[3][0], ",", postO2v[3][1], ",", postO2v[3][2], ")",
          " postW2vT=(", postW2v[3][0], ",", postW2v[3][1], ",", postW2v[3][2], ")",
          " o2vRot0=(", skinPlacePreO2v[0][0], ",", skinPlacePreO2v[0][1], ",", skinPlacePreO2v[0][2], ")"));
      }
    }
    // NV-DXVK end
  }

  void DrawCallState::setCategory(InstanceCategories category, bool doSet) {
    if (doSet) {
      categories.set(category);
    }
  }

  void DrawCallState::removeCategory(InstanceCategories category) {
    categories.clr(category);
  }

  void DrawCallState::setupCategoriesForTexture() {
    // One lock of the option mutex for all lookups instead of one per option.
    // The sets are read under it, so a resolve cannot reallocate them meanwhile.
    std::lock_guard<std::mutex> lock(RtxOptionImpl::getUpdateMutex());

    // TODO (REMIX-231): It would probably be much more efficient to use a map of texture hash to category flags, rather
    //                   than doing N lookups per texture hash for each category.
    const XXH64_hash_t& textureHash = materialData.getColorTexture().getImageHash();

    setCategory(InstanceCategories::WorldUI, lookupHash(RtxOptions::worldSpaceUiTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::WorldMatte, lookupHash(RtxOptions::worldSpaceUiBackgroundTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::Ignore, lookupHash(RtxOptions::ignoreTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::IgnoreLights, lookupHash(RtxOptions::ignoreLights.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::IgnoreAntiCulling, lookupHash(RtxOptions::antiCullingTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::IgnoreMotionBlur, lookupHash(RtxOptions::motionBlurMaskOutTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::IgnoreOpacityMicromap, lookupHash(RtxOptions::opacityMicromapIgnoreTextures.getValueNoLock(), textureHash) || isUsingRaytracedRenderTarget);
    setCategory(InstanceCategories::IgnoreAlphaChannel, lookupHash(RtxOptions::ignoreAlphaOnTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::IgnoreBakedLighting, lookupHash(RtxOptions::ignoreBakedLightingTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::Hidden, lookupHash(RtxOptions::hideInstanceTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::Particle, lookupHash(RtxOptions::particleTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::Beam, lookupHash(RtxOptions::beamTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::DecalStatic, lookupHash(RtxOptions::decalTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::DecalDynamic, lookupHash(RtxOptions::dynamicDecalTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::DecalSingleOffset, lookupHash(RtxOptions::singleOffsetDecalTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::DecalNoOffset, lookupHash(RtxOptions::nonOffsetDecalTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::AnimatedWater, lookupHash(RtxOptions::animatedWaterTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::Sludge, lookupHash(RtxOptions::sludgeTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::ThirdPersonPlayerModel, lookupHash(RtxOptions::playerModelTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::ThirdPersonPlayerBody, lookupHash(RtxOptions::playerModelBodyTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::Terrain, lookupHash(RtxOptions::terrainTextures.getValueNoLock(), textureHash));
    // NV-DXVK [EngineCam-Skybox]: respect the master kill-switch for Sky.
    // The texture-hash lookup path is independent of shouldBakeSky() and
    // would otherwise re-tag draws whose textures appear in the legacy
    // skyBoxTextures list (which Remix populates from rtx.conf or
    // captured-asset metadata). Gate it on the same option.
    setCategory(InstanceCategories::Sky,
                !RtxOptions::disableSkyTagging.getValueNoLock()
                && lookupHash(RtxOptions::skyBoxTextures.getValueNoLock(), textureHash));

    setCategory(InstanceCategories::ParticleEmitter, lookupHash(RtxOptions::particleEmitterTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::HairCards, lookupHash(RtxOptions::hairCardTextures.getValueNoLock(), textureHash));
    setCategory(InstanceCategories::SmoothNormals, lookupHash(RtxOptions::smoothNormalsTextures.getValueNoLock(), textureHash));

    // [SpawnGeomDiag.CatFlags] Log the texture-driven category result
    // ONCE per (textureHash, vsHash) tuple so we can correlate "the
    // missing floor" (worldspawn__008__world_vr_training_vr_marble_floor)
    // against whatever categorisation Remix is applying to its draw
    // calls. If the floor's draw call ends up with Hidden / Ignore /
    // WorldUI / Particle / Decal*, that's why it's absent from the
    // BLAS-stage scene OBJ — it was filtered out at categorisation
    // time before ever reaching addBlas / addPointInstancerBlas.
    {
      static std::mutex sCatLogMu;
      static std::unordered_set<uint64_t> sCatLogSeen;
      const uint64_t vsHi = static_cast<uint64_t>(
        getTransformData().vertexShaderHash);
      const uint64_t key =
        (static_cast<uint64_t>(textureHash) ^
         (vsHi + 0x9e3779b97f4a7c15ull));
      bool first = false;
      {
        std::lock_guard<std::mutex> lk(sCatLogMu);
        first = sCatLogSeen.insert(key).second;
      }
      if (first) {
        // Only flag the categories that would alter pipeline routing.
        const bool hidden  = categories.test(InstanceCategories::Hidden);
        const bool ignore  = categories.test(InstanceCategories::Ignore);
        const bool sky     = categories.test(InstanceCategories::Sky);
        const bool terrain = categories.test(InstanceCategories::Terrain);
        const bool particle= categories.test(InstanceCategories::Particle);
        const bool worldUi = categories.test(InstanceCategories::WorldUI);
        const bool worldMatte = categories.test(InstanceCategories::WorldMatte);
        const bool decalS  = categories.test(InstanceCategories::DecalStatic);
        const bool decalD  = categories.test(InstanceCategories::DecalDynamic);
        const bool decalSO = categories.test(InstanceCategories::DecalSingleOffset);
        const bool decalNO = categories.test(InstanceCategories::DecalNoOffset);
        const bool ppm     = categories.test(InstanceCategories::ThirdPersonPlayerModel);
        const bool ppb     = categories.test(InstanceCategories::ThirdPersonPlayerBody);
        const bool beam    = categories.test(InstanceCategories::Beam);
        const bool emitter = categories.test(InstanceCategories::ParticleEmitter);
        const bool animw   = categories.test(InstanceCategories::AnimatedWater);
        const bool ignoreA = categories.test(InstanceCategories::IgnoreAlphaChannel);
        const bool ignoreB = categories.test(InstanceCategories::IgnoreBakedLighting);
        const bool ignoreL = categories.test(InstanceCategories::IgnoreLights);
        // Build a compact comma-separated tag list of categories actually set.
        std::string tags;
        if (hidden)     tags += "Hidden,";
        if (ignore)     tags += "Ignore,";
        if (sky)        tags += "Sky,";
        if (terrain)    tags += "Terrain,";
        if (particle)   tags += "Particle,";
        if (worldUi)    tags += "WorldUI,";
        if (worldMatte) tags += "WorldMatte,";
        if (decalS)     tags += "DecalStatic,";
        if (decalD)     tags += "DecalDynamic,";
        if (decalSO)    tags += "DecalSingleOffset,";
        if (decalNO)    tags += "DecalNoOffset,";
        if (ppm)        tags += "PlayerModel,";
        if (ppb)        tags += "PlayerBody,";
        if (beam)       tags += "Beam,";
        if (emitter)    tags += "Emitter,";
        if (animw)      tags += "AnimWater,";
        if (ignoreA)    tags += "IgnoreAlpha,";
        if (ignoreB)    tags += "IgnoreBaked,";
        if (ignoreL)    tags += "IgnoreLights,";
        if (tags.empty()) tags = "none";
        else tags.pop_back(); // drop trailing comma
        Logger::info(str::format(
          "[SpawnGeomDiag.CatFlags] textureHash=0x", std::hex, textureHash, std::dec,
          " vsHash=0x", std::hex, vsHi, std::dec,
          " cats=", tags,
          " primaryHash=0x", std::hex,
          static_cast<uint64_t>(getMaterialData().getHash()), std::dec));
      }
    }
  }

  void DrawCallState::setupCategoriesForGeometry() {
    const XXH64_hash_t assetReplacementHash = getHash(RtxOptions::geometryAssetHashRule());
    // NV-DXVK [EngineCam-Skybox]: same kill-switch as the texture-hash
    // sky path above. Geometry-hash based skyBoxGeometries lookup is yet
    // another independent classifier that would otherwise re-tag draws.
    setCategory(InstanceCategories::Sky,
                !RtxOptions::disableSkyTagging()
                && lookupHash(RtxOptions::skyBoxGeometries(), assetReplacementHash));
    // NV-DXVK [debug.hideVertexShaders]: hide draws by VERTEX-SHADER hash.
    // Placed here (a LIVE category function) rather than in
    // setupCategoriesForTexture(), which is dead code in this branch
    // (zero call sites — see note at the finalize site ~line 289), which is
    // also why rtx.hideInstanceTextures is a no-op here. vertexShaderHash is
    // populated by finalize time (the [SpawnGeomDiag.FinalCats] log reads it
    // right after this call). Used to hide multi-material geometry no single
    // texture identifies (e.g. the misplaced sub-view BSP plane).
    const bool hiddenByVs =
        lookupHash(RtxOptions::hideVertexShaders(), transformData.vertexShaderHash);
    // NV-DXVK: also honor rtx.hideInstanceTextures HERE. The original
    // setupCategoriesForTexture() path that would apply it is dead code (zero
    // call sites — see note above), so without this the option is a silent
    // no-op. Match the albedo (colorTextures[0]) IMAGE hash — the same hash the
    // option is documented to key on, and the one the on-screen albedo dump
    // writes as <hash>_albedo.dds — so a single shared VS can no longer hide an
    // object; you hide exactly the texture you name.
    const auto& albedoTex = getMaterialData().getColorTexture();
    const bool hiddenByTex = albedoTex.isValid()
        && lookupHash(RtxOptions::hideInstanceTextures(), albedoTex.getImageHash());
    setCategory(InstanceCategories::Hidden, hiddenByVs || hiddenByTex);
  }

  static std::optional<Vector3> makeCameraPosition(const Matrix4& worldToView,
                                                   bool zWrite,
                                                   bool alphaBlend,
                                                   bool hasSkinning) {
    if (hasSkinning) {
      return std::nullopt;
    }
    // particles
    if (!zWrite && alphaBlend) {
      return std::nullopt;
    }
    // identity matrix
    if (isIdentityExact(worldToView)) {
      return std::nullopt;
    }

#define USE_TRUE_CAMERA_POSITION_FOR_COMPARISON 0

#if USE_TRUE_CAMERA_POSITION_FOR_COMPARISON
    return (inverse(worldToView))[3].xyz();
#else
    // as we compare the cameras relatively and don't need precise camera position:
    // just return a position-like vector, to avoid calculating heavy matrix inverse operation
    return worldToView[3].xyz();
#endif
  }

  static bool areCamerasClose(const Vector3& a, const Vector3& b) {
    const float distanceThreshold = RtxOptions::skyAutoDetectUniqueCameraDistance();
    return lengthSqr(a - b) < distanceThreshold * distanceThreshold;
  }

  bool checkSkyAutoDetect(bool depthTestEnable,
                          const std::optional<Vector3>& newCameraPos,
                          uint32_t prevFrameSeenCamerasCount,
                          const std::vector<Vector3>& seenCameraPositions) {

    if (RtxOptions::skyAutoDetect() != SkyAutoDetectMode::CameraPositionAndDepthFlags &&
        RtxOptions::skyAutoDetect() != SkyAutoDetectMode::CameraPosition) {
      return false;
    }
    const bool withDepthFlags = (RtxOptions::skyAutoDetect() == SkyAutoDetectMode::CameraPositionAndDepthFlags);


    const bool searchingForSkyCamera             = (seenCameraPositions.size() == 0);
    const bool skyFoundAndSearchingForMainCamera = (seenCameraPositions.size() == 1);
    const bool skyAndMainCameraFound             = (seenCameraPositions.size() >= 2);

    if (skyAndMainCameraFound) {
      // assume that subsequent draw calls can not be sky
      return false;
    }

    if (searchingForSkyCamera) {
      if (withDepthFlags) {
        // no depth test: frame starts with a sky
        // depth test: frame starts with a world, not a sky
        return !depthTestEnable;
      }
      // assume the first camera to be sky
      return true;
    }

    {
      // corner case: if there was no sky camera at all, fallback, but this would also
      // involve a one-frame (preceding to the current one) being rasterized (like a flicker)
      if (prevFrameSeenCamerasCount < 2) {
        if (withDepthFlags) {
          // no depth test: sky
          // depth test: world
          return !depthTestEnable;
        }
        // assume no sky
        return false;
      }
    }

    if (skyFoundAndSearchingForMainCamera) {
      // if draw call doesn't have a camera position
      if (!newCameraPos) {
        // it can't contain main camera, so assume that it's still a sky
        return true;
      }

      // if same as the existing sky camera
      if (areCamerasClose(seenCameraPositions[0], *newCameraPos)) {
        // still sky
        return true;
      }

      // found a new unique camera, which should be a main camera
      return false;
    }

    assert(0);
    return false;
  }

  enum class SkyDetectionSource {
    None,
    Explicit,   // minZ, texHash, geoHash, dcIdThreshold
    AutoDetect  // checkSkyAutoDetect
  };

  SkyDetectionSource shouldBakeSky(const DrawCallState& drawCallState,
                     bool hasSkinning,
                     uint32_t prevFrameSeenCamerasCount,
                     std::vector<Vector3>& seenCameraPositions) {
    // NV-DXVK [EngineCam-Skybox]: master kill-switch for sky tagging.
    // d3d11_rtx's SetSkyCategoryFromCb2 has its own gate on this option,
    // but there are FOUR independent sky-classification paths in remix
    // (cb2-origin / minZ-threshold / texture-hash / drawcall-id / camera-
    // position autoDetect) and the user's intent ("3D-skybox geometry
    // should reach TLAS as ray-traced content") requires ALL of them to
    // stand down. Returning None from this top-level function short-
    // circuits the call site in setupCategoriesForHeuristics, which
    // means setCategory(Sky, false) — no draw is tagged regardless of
    // which subclassifier would have triggered.
    //
    // Other sky-related machinery (Hillaire atmosphere, sun NEE, env_sky
    // cubemap sampling in shaders) keeps working — those pull from
    // [EngineSun] cb2 captures and don't depend on per-draw sky tags.
    if (RtxOptions::disableSkyTagging()) {
      return SkyDetectionSource::None;
    }

    const auto drawCallCameraPos =
      drawCallState.isDrawingToRaytracedRenderTarget
        ? std::optional<Vector3>{}
        : makeCameraPosition(
            drawCallState.getTransformData().worldToView,
            drawCallState.zWriteEnable,
            drawCallState.getMaterialData().blendMode.enableBlending,
            hasSkinning);

    auto l_addIfUnique = [&seenCameraPositions](const std::optional<Vector3>& newCameraPos) {
      if (!newCameraPos) {
        return;
      }
      for (const Vector3& seen : seenCameraPositions) {
        if (areCamerasClose(seen, *newCameraPos)) {
          return;
        }
      }
      seenCameraPositions.push_back(*newCameraPos);
    };
    l_addIfUnique(drawCallCameraPos);


    if (drawCallState.minZ >= RtxOptions::skyMinZThreshold()) {
      return SkyDetectionSource::Explicit;
    }

    // NOTE: we use color texture hash for sky detection, however the replacement is hashed with
    // the whole legacy material hash (which, as of 12/9/2022, equals to color texture hash). Adding a check just in case.
    assert(drawCallState.getMaterialData().getColorTexture().getImageHash() == drawCallState.getMaterialData().getHash() && "Texture or material hash method changed!");

    if (drawCallState.getMaterialData().usesTexture()) {
      if (lookupHash(RtxOptions::skyBoxTextures(), drawCallState.getMaterialData().getHash())) {
        return SkyDetectionSource::Explicit;
      }
    } else {
      if (drawCallState.drawCallID < RtxOptions::skyDrawcallIdThreshold()) {
        return SkyDetectionSource::Explicit;
      }
    }

    // don't track camera positions for Raytraced Render Targets, as they are a different camera position from main view
    const static auto renderTargetCameraPositions = std::vector<Vector3>{};

    if (checkSkyAutoDetect(drawCallState.zEnable,
                           drawCallCameraPos,
                           prevFrameSeenCamerasCount,
                           drawCallState.isDrawingToRaytracedRenderTarget ? renderTargetCameraPositions : seenCameraPositions)) {
      return SkyDetectionSource::AutoDetect;
    }

    return SkyDetectionSource::None;
  }

  bool shouldBakeTerrain(const DrawCallState& drawCallState) {
    if (!TerrainBaker::needsTerrainBaking())
      return false;

    return lookupHash(RtxOptions::terrainTextures(), drawCallState.getMaterialData().getHash());
  }

  void DrawCallState::setupCategoriesForHeuristics(uint32_t prevFrameSeenCamerasCount,
                                                   std::vector<Vector3>& seenCameraPositions) {
    const SkyDetectionSource skySource = shouldBakeSky(*this,
                                                       futureSkinningData.valid() || skinningData.numBones > 0,
                                                       prevFrameSeenCamerasCount,
                                                       seenCameraPositions);
    setCategory(InstanceCategories::Sky, skySource != SkyDetectionSource::None);
    skyAutoDetected = (skySource == SkyDetectionSource::AutoDetect);

    setCategory(InstanceCategories::Terrain, shouldBakeTerrain(*this));
  }

  BlasEntry::BlasEntry(const DrawCallState& input_)
    : input(input_), m_spatialMap(RtxOptions::uniqueObjectDistance() * 2.f) {
      if (RtxOptions::uniqueObjectDistance() <= 0.f) {
        ONCE(Logger::err("rtx.uniqueObjectDistance must be greater than 0."));
      }
    }

  void BlasEntry::unlinkInstance(RtInstance* instance) {
    instance->removeFromSpatialCache();
    if (m_linkedInstances.erase(instance) == 0) {
      ONCE(Logger::err("Tried to unlink an instance, which was never linked!"));
    }
  }

  void BlasEntry::rebuildSpatialMap() {
    m_spatialMap.rebuild(RtxOptions::uniqueObjectDistance() * 2.f);
  }

} // namespace dxvk
