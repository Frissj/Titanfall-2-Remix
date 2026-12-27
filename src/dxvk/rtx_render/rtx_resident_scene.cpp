#include "rtx_resident_scene.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iterator>
#include <mutex>
#include <unordered_set>
#include <utility>

#include "../../util/thread.h"

#include "rtx_instance_manager.h"
#include "rtx_options.h"
#include "../../util/log/log.h"
#include "../../util/util_string.h"

namespace dxvk {

  namespace tf2 {
    extern std::atomic<bool> g_engineCullingOff;   // rtx_camera_manager.cpp
  }

  std::atomic<uint32_t> g_sceneEpoch { 0u };

  namespace {
    struct SourceBufferDeaths {
      dxvk::mutex mutex;
      std::unordered_set<uint64_t> pending;
    };

    // LEAKED ON PURPOSE, and the reason is written into ~D3D11Buffer already:
    // buffer destructors run late in process teardown, after namespace-scope
    // objects in another translation unit have been destroyed, and that hazard
    // has bitten this tree once (the vanish_diag counter note). An allocation
    // that is never destroyed cannot be used after free. The function-local
    // static holding it is a plain pointer, so its own teardown is trivial.
    SourceBufferDeaths& sourceBufferDeaths() {
      static SourceBufferDeaths* s_deaths = new SourceBufferDeaths();
      return *s_deaths;
    }

    // Non-zero once any record has been built, i.e. once residency is genuinely
    // in use. ~D3D11Buffer runs on the game thread for every buffer the engine
    // frees, which during streaming is a hot path, so with residency off the
    // notice below must cost one relaxed load and nothing else -- no lock, no
    // allocation, no set insertion. Constant-initialised with a trivial
    // destructor, so it is readable at any point in the process's life.
    std::atomic<uint32_t> g_residentTracking { 0u };

    // Cumulative count of death notices that got past the armed guard, i.e.
    // buffers the engine actually freed while residency was live. Read against
    // Stats::sourceDestroyed to tell "the signal never arrives" from "the signal
    // arrives and never matches" -- see noteResidentSourceBufferDestroyed.
    std::atomic<uint32_t> g_srcDeathNotices { 0u };
  }

  void noteResidentSourceBufferDestroyed(uint64_t bufferPtr) {
    if (bufferPtr == 0ull || g_residentTracking.load(std::memory_order_relaxed) == 0u) {
      return;
    }
    SourceBufferDeaths& deaths = sourceBufferDeaths();
    std::lock_guard<dxvk::mutex> lock(deaths.mutex);
    // Bounded: if the drain has stopped happening (residency turned off with
    // records still standing, or a level teardown freeing everything at once)
    // this must not grow without limit. Dropping notices is safe in the only
    // direction that matters -- a missed death leaves a record standing until
    // the LRU takes it, where an unbounded set would be a memory leak.
    // COUNTED HERE, PAST THE ARMED GUARD, and that placement is the point.
    //
    // srcDied has read 0 for entire sessions and that single number cannot say
    // which of two opposite things is true: the destructor never runs for these
    // buffers, or it runs constantly and none of them belongs to a record. The
    // first would mean TF2 pools its geometry and never frees it, which makes
    // ~D3D11Buffer the wrong death signal for this engine entirely. The second
    // would mean the join is broken and is a bug to find.
    //
    // Past the g_residentTracking guard rather than before it, so a run with
    // residency off still pays nothing -- this is called for every buffer the
    // engine frees, which during streaming is a hot path. The guard is only
    // false before the first record exists, so nothing that matters is missed.
    g_srcDeathNotices.fetch_add(1u, std::memory_order_relaxed);
    if (deaths.pending.size() < 65536u) {
      deaths.pending.insert(bufferPtr);
    }
  }

  ResidentScene::Record* ResidentScene::find(uint64_t key) {
    if (key == 0ull) {
      return nullptr;
    }
    const auto it = m_records.find(key);
    return (it == m_records.end()) ? nullptr : &it->second;
  }

  const ResidentScene::Record* ResidentScene::find(uint64_t key) const {
    if (key == 0ull) {
      return nullptr;
    }
    const auto it = m_records.find(key);
    return (it == m_records.end()) ? nullptr : &it->second;
  }

  void ResidentScene::build(uint64_t key,
                            uint64_t srcGenHash,
                            uint64_t srcVertexBuffer,
                            uint64_t srcIndexBuffer,
                            uint32_t frame,
                            const std::vector<RtInstance*>& instances,
                            uint64_t engineHandle,
                            uint64_t xformHash) {
    if (key == 0ull) {
      // 0 is the "no record" sentinel on RtInstance::m_residentKey. A record under key 0 could never be
      // invalidated through the back-pointer, so it must not exist.
      return;
    }

    Record& rec = m_records[key];

    // Stable rebuilds do not need to churn the reverse index.
    if (rec.instances != instances) {
      detachRecord(key, rec);
      rec.instances.assign(instances.begin(), instances.end());
      for (RtInstance* inst : rec.instances) {
        if (inst != nullptr) {
          m_instanceRecords[inst].insert(key);
        }
      }
    }

    rec.srcGenHash = srcGenHash;
    rec.srcVertexBuffer = srcVertexBuffer;
    rec.srcIndexBuffer = srcIndexBuffer;
    rec.builtXformHash = xformHash;
    rec.frameLastSeen = frame;
    rec.frameLastBuilt = frame;
    rec.valid = true;
    // NV-DXVK slice 2: the handle that gives invalidateAbsent() authority over
    // this record. Only ever set, never cleared by a handle-less build -- see
    // the declaration.
    if (engineHandle != 0ull) {
      rec.engineHandle = engineHandle;
      m_handleKeys.insert(key);
    }

    // Arm the death notice. Doing it here rather than at construction means a
    // run with residency off never pays for it, and a run with residency on
    // starts paying exactly when there is something for it to protect. Monotonic
    // by design: it is a "has ever been used" flag, not a live count, because a
    // notice arriving after the last record was erased is harmless while one
    // suppressed before the next record is built is a ghost.
    g_residentTracking.store(1u, std::memory_order_relaxed);

    // Capture the camera set off the instances, for the touch to replay. Taken
    // here rather than passed in because this is the one place the answer is
    // known: the instances have just been through the full path, so their
    // m_seenCameraTypes is exactly what this draw registered.
    rec.cameraMask = 0u;
    rec.skipUnsafe = false;
    rec.unsafeWhy = 0u;
    rec.builtPosHash = 0ull;
    rec.builtBoneHash = 0ull;
    rec.builtBlas = nullptr;
    // Skinning shape of the baseline entry, for the bone clause's split.
    uint32_t builtBonesPerVertex = 0u;
    uint32_t builtBonesInUse = 0u;
    for (RtInstance* inst : rec.instances) {
      if (inst != nullptr) {
        inst->m_residentKey = key;
        rec.cameraMask |= inst->getSeenCameraMask();
        // See Record::skipUnsafe. The first three name per-frame work that hangs
        // off the instance rather than off the geometry, the transform or the
        // material, so the gate cannot speak for it.
        //
        // BLENDING IS THE FOURTH, AND IT IS A DIFFERENT ARGUMENT FROM THE OTHER
        // THREE. Those are excluded because something is rebuilt each frame that
        // a record does not hold. A blended surface is excluded because of what
        // it IS: its appearance is a function of the scene BEHIND it, and
        // residency by construction retains a sparse subset of the scene -- only
        // what has actually been drawn. So a held translucent surface composites
        // against whatever else happened to survive rather than against the
        // scene it was authored over, and the error grows the longer it is held.
        // An opaque surface has no such dependency, which is exactly why it is
        // safe to keep and a blended one is not.
        //
        // MEASURED, not anticipated. [HeldRaw] over 2136 held instances: 250
        // were blended with particle=0 decal=0 bb=0, so every existing test
        // passed them; 226 of those were under 100 triangles and 63 were single
        // quads, concentrated in three materials. They are the floating planes.
        //
        // This does over-exclude genuinely static translucent world geometry --
        // glass, for one -- and that is the right direction to be wrong in: such
        // geometry falls back to the pre-residency behaviour it has always had,
        // which is a cost in coverage rather than a visible defect. A narrower
        // test would need to distinguish static glass from effect geometry, and
        // nothing on the instance says which is which.
        //
        // One thing does: an object out of the engine's own tables (the level's
        // water, glass and light shafts) is fixed, is shown every frame, and is
        // never held without that, so there is no sparse scene behind it.
        const bool blended = !inst->surface.alphaState.isBlendingDisabled && !inst->m_isEngineListed;
        if (inst->getBillboardCount() != 0u
            || inst->getMaterialType() == MaterialDataType::RayPortal
            || inst->surface.alphaState.isDecal
            || blended) {
          rec.skipUnsafe = true;
          rec.unsafeWhy |= static_cast<uint8_t>(
              (inst->getBillboardCount() != 0u ? kWhyBillboard : 0u)
            | (inst->getMaterialType() == MaterialDataType::RayPortal ? kWhyPortal : 0u)
            | (inst->surface.alphaState.isDecal ? kWhyDecal : 0u)
            | (blended ? kWhyBlend : 0u));
        }
        // NV-DXVK slice 7: GPU-RESIDENT BONES, the skinned class the bone clause
        // below cannot see -- see UnsafeWhy::kWhyGpuBones. Measured by the serve
        // audit: every geom fail on a servable draw was boneBase.
        if (!inst->isUnlinkedForGC()) {
          if (const BlasEntry* blas = inst->getBlas()) {
            if (blas->input.getGeometryData().boneBaseBuffer.defined()) {
              rec.skipUnsafe = true;
              rec.unsafeWhy |= static_cast<uint8_t>(kWhyGpuBones);
            }
          }
        }
        // Baseline for [HeldRaw], off the first instance that has geometry AND
        // a live entry to read it from -- isUnlinkedForGC() means m_linkedBlas
        // still points at an erased BlasEntry, so getBlas() would hand back a
        // dangling pointer the null test cannot see. Skipping such an instance
        // simply moves the baseline to the next one; if none qualifies,
        // builtPosHash stays 0 and holdsInstance refuses the hold, which is the
        // direction this file already chose to be wrong in.
        if (rec.builtPosHash == 0ull && !inst->isUnlinkedForGC()) {
          if (const BlasEntry* blas = inst->getBlas()) {
            rec.builtPosHash = blas->modifiedGeometryData.hashes[HashComponents::VertexPosition];
            rec.builtBoneHash = blas->modifiedGeometryData.lastBoneHash;
            rec.builtBlas = static_cast<const void*>(blas);
            const SkinningData& skin = blas->input.getSkinningState();
            builtBonesPerVertex = blas->input.getGeometryData().numBonesPerVertex;
            builtBonesInUse = (skin.numBones > skin.minBoneIndex) ? (skin.numBones - skin.minBoneIndex) : 0u;
          }
        }
      }
    }

    // SKINNED GEOMETRY IS THE FIFTH UNSAFE CLASS, and it is the one the
    // [HeldRaw] block predicted would "announce itself as a visual bug rather
    // than as a counter".
    //
    // It did. Holding a skinned instance turns part of a mesh black: the
    // Titanfall viewmodel -- the weapon and the hands -- shaded correctly on one
    // side and black on the other for as long as the hold lasted, while every
    // residency counter read healthy.
    //
    // WHY THE OTHER FOUR TESTS CANNOT CATCH IT. A skinned mesh has no
    // billboards, is not a ray portal, is not a decal and is not blended, so it
    // passes all of skipUnsafe. Its positions are REGENERATED PER DRAW from the
    // bone palette, so a held instance that misses a draw renders whatever the
    // skinning pass last wrote into that buffer -- stale normals, hence a
    // shading artefact on part of the mesh rather than a missing object.
    //
    // AND WHY builtPosHash CANNOT CATCH IT EITHER, which is the part worth
    // reading twice. holdsInstance compares hashes[VertexPosition] against
    // builtPosHash and refuses when they differ. But that hash is written in
    // exactly one place, processGeometryInfo, and processGeometryInfo runs when
    // a DRAW ARRIVES. A held instance with no draw never updates it, so the
    // hash still matches the baseline while the buffer underneath has been
    // rewritten. The check passes precisely in the case that is unsafe.
    //
    // builtBoneHash was already captured above and was read by nothing. A
    // non-zero lastBoneHash is the tree's own definition of "this geometry is
    // bone-driven", used the same way by the [HeldRaw] bone= column.
    //
    // Disqualifying through skipUnsafe rather than a new flag is deliberate: it
    // is the existing meaning of "this record must not be held", and it also
    // stops the record being SERVED, which a skinned draw must not be either,
    // for the same reason.
    if (rec.builtBoneHash != 0ull) {
      rec.skipUnsafe = true;
      rec.unsafeWhy |= static_cast<uint8_t>(
          (builtBonesPerVertex == 0u) ? kWhyBonePv0
        : (builtBonesInUse <= 1u)     ? kWhyBoneRigid
                                      : kWhyBoneSkinned);
    }

    m_stats.built += 1;
  }

  uint8_t ResidentScene::unsafeWhy(uint64_t key) const {
    const Record* rec = find(key);
    return rec != nullptr ? rec->unsafeWhy : 0u;
  }

  ResidentScene::ServeVerdict ResidentScene::judge(const Record* rec, uint32_t frame, const ServeDraw& draw) {
    const uint64_t drawBoneHash = draw.boneHash;
    const Matrix4* drawO2w = draw.o2w;
    // A failed touch treated as a success is a SILENT RETIREMENT: the caller
    // would skip the full path believing the instances were kept alive, and they
    // would age out one frame later with nothing to catch it. So the caller acts
    // on the RETURN VALUE, not on its own prediction, and a miss simply commits
    // the draw in full -- the behaviour without residency.
    //
    // THE TWO MISSES ARE COUNTED APART BECAUSE ONLY ONE OF THEM IS A DEFECT.
    //
    //   unknown   no record under this key. Ordinary and self-correcting: the
    //             full path that follows builds one, and the next frame hits.
    //             It also covers the case that has no record BY DESIGN -- a draw
    //             that commits for a side effect and resolves to no instance at
    //             all never files one, and must never be skipped. A steady
    //             non-zero reading here is that population, not a fault.
    //   invalid   a record existed and was invalidated or emptied, which means
    //             an instance it named was destroyed. THIS is the one the plan's
    //             "touchMiss ~0" gate is about, and it wants finding.
    if (rec == nullptr) {
      return ServeVerdict::kUnknown;
    }
    if (!rec->valid || rec->instances.empty()) {
      return ServeVerdict::kInvalid;
    }
    // Billboards, ray portals and decals rebuild per-frame state that the gate's
    // three tests say nothing about -- see Record::skipUnsafe.
    //
    // Counted on their own so a scene reading touched=0 says WHY rather than
    // merely reading zero.
    //
    // NV-DXVK slice 7: EXCEPT A BONE-ONLY RECORD WHOSE GEOMETRY HOLDS THIS POSE.
    //
    // The bone clause exists for HOLDING: an instance kept alive with no draw
    // has no evidence of its pose, and renders whatever the skinning pass last
    // wrote. Serving is a different question, because a draw DID arrive and it
    // carries its pose. The gate cannot see that pose -- residentGeomGenFold
    // leaves the constant buffers out on purpose -- but the draw's own
    // SkinningData::boneHash is the palette hash processGeometryInfo stores as
    // lastBoneHash when it skins the entry. So if every instance's entry was
    // last skinned with exactly this palette, and the entry's position content
    // is still what the record was built against, the geometry already IS this
    // draw's output and re-running the skinning would reproduce it bit for bit.
    // Anything less -- another reason on the record, no palette on the draw, a
    // different lastBoneHash, a moved position hash -- stays kUnsafe.
    bool pose = false;
    if (rec->skipUnsafe) {
      const bool boneOnly = rec->unsafeWhy != 0u && (rec->unsafeWhy & ~kWhyBoneAny) == 0u;
      if (!boneOnly || drawBoneHash == 0ull) {
        return ServeVerdict::kUnsafe;
      }
      for (const RtInstance* inst : rec->instances) {
        if (inst == nullptr) {
          continue;
        }
        const BlasEntry* blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
        if (blas == nullptr || blas->modifiedGeometryData.lastBoneHash != drawBoneHash) {
          return ServeVerdict::kUnsafe;
        }
        if (static_cast<const void*>(blas) == rec->builtBlas
            && blas->modifiedGeometryData.hashes[HashComponents::VertexPosition] != rec->builtPosHash) {
          return ServeVerdict::kUnsafe;
        }
      }
      pose = true;
    }
    // NV-DXVK slice 7: THE INSTANCE MUST ALREADY BE WHERE THIS DRAW PUTS IT.
    //
    // The gate hashes objectToWorld byte-exact, but it hashes it in
    // SubmitDrawTail, and the transform is not final there: the 3D-skybox
    // sub-view reprojection (SetSkyCategoryFromCb2) multiplies T_reproject in
    // afterwards, and T_reproject follows the engine's per-frame sub_pos drift
    // -- deliberately, it is what pins those props at infinity as the camera
    // moves. So the gate reads "unchanged" for a prop the full path moves every
    // frame. Measured by the serve audit before this test existed: every o2w
    // fail was a single non-fanout instance whose transform differed from the
    // draw's by ~1 ULP before the full path (beforeNeDraw) and equalled it
    // after (afterNeDraw=0) -- camera sway on a held scene. With the camera
    // moving, a served skybox prop would slide.
    //
    // For one instance with no placement list the full path writes the draw's
    // objectToWorld straight onto the instance, so the output test is exact:
    // byte-equal, or the draw goes down the full path. Placement lists
    // compose per-placement transforms and are left to the audit.
    if (drawO2w != nullptr && draw.placements == nullptr
        && rec->instances.size() == 1u && rec->instances[0] != nullptr
        && memcmp(rec->instances[0]->surface.objectToWorld.data, drawO2w->data, sizeof(Matrix4)) != 0) {
      return ServeVerdict::kMoved;
    }
    // AND A FANOUT BY ITS OUTPUT TOO. The record does not say which instance
    // took which placement, but it does not need to: the full path writes each
    // placement's composed matrix onto exactly one instance, so the record's
    // instance transforms, as a MULTISET, must equal the draw's composed
    // placements -- same composition as the fanout loop, bit for bit (identity
    // base -> the placement itself, else o2w * placement). The input test below
    // cannot see a SECOND writer: measured, a fanout instance 1 ULP off every
    // one of its draw's placements before the full path and on one after
    // (inPb=0 inPa=1), with the placement bytes unchanged since the build. A
    // served record now renders exactly this draw's placements or is refused.
    if (drawO2w != nullptr && draw.placements != nullptr) {
      const bool identityBase = isIdentityExact(*drawO2w);
      uint64_t want = 0ull;
      for (const Matrix4& p : *draw.placements) {
        const Matrix4 composed = identityBase ? p : (*drawO2w * p);
        want += XXH64(&composed, sizeof(Matrix4), 0ull);
      }
      uint64_t have = 0ull;
      size_t nHave = 0;
      for (const RtInstance* inst : rec->instances) {
        if (inst == nullptr) {
          continue;
        }
        have += XXH64(&inst->surface.objectToWorld, sizeof(Matrix4), 0ull);
        ++nHave;
      }
      if (nHave != draw.placements->size() || have != want) {
        return ServeVerdict::kMoved;
      }
    }
    // AND FOR A FANOUT, THE INPUT RATHER THAN THE OUTPUT. Each instance is the
    // draw's transform times one placement, and the record does not say which
    // instance took which placement, so the output cannot be compared directly.
    // The inputs can: builtXformHash is the final objectToWorld plus the
    // placement bytes the instances were last written from. The gate compares
    // only the placement COUNT -- its own note names the bytes as the fix "if
    // held fanout geometry ever shows movement artefacts", and the serve audit
    // measured exactly that: after the transform test above, every remaining
    // o2w fail was a fanout (fan=55-145/window, maxDT to 0.13). Covers single
    // instances too, so a record the full path last wrote under another
    // transform can never be served even when its instance was moved since.
    if (draw.xformHash != 0ull && draw.xformHash != rec->builtXformHash) {
      return ServeVerdict::kMoved;
    }
    // NV-DXVK slice 7: AN ENTRY IN FIX-B RECOVERY IS RE-BAKED EVERY FRAME UNTIL
    // A CLEAN BAKE LANDS (computeGeometryCacheState's pendingSrcBake override)
    // -- its cached geometry is known to have been caught mid-upload. Serving
    // would skip the very re-bake that repairs it. Measured: the audit's only
    // geom fails were this.
    for (const RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      const BlasEntry* blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      // The instance must still wear this record's geometry. The engine cuts the same map
      // surfaces into different runs from frame to frame, and a shorter run takes the instance
      // over. When the full run came back it was served as unchanged on the shorter geometry,
      // and the rest of the floor was missing until something else changed.
      if (blas != nullptr && static_cast<const void*>(blas) != rec->builtBlas) {
        return ServeVerdict::kMoved;
      }
      if (blas != nullptr && blas->modifiedGeometryData.pendingSrcBake) {
        return ServeVerdict::kPendingBake;
      }
    }
    // NV-DXVK slice 7: AN ENTRY ALREADY TAKEN THIS FRAME IS NOT OURS TO SERVE.
    //
    // DrawCallCache::get's fallback pairs a draw with any same-bucket entry not
    // yet touched this frame, and processGeometryInfo may then re-bake it with
    // that draw's content. On CS the served draw's own touch() stamped its entry
    // at its position in the stream; the flush-side pre-pass runs every sharded
    // draw's cache lookup BEFORE any CS consume, so a draw earlier in the arena
    // can take the entry first. A record whose instance sits on such an entry
    // would stamp an instance whose geometry is now someone else's. Refused
    // here, so touch() only ever claims entries nobody has claimed, and once it
    // has, the fallback skips them for the rest of the frame.
    for (const RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      const BlasEntry* blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      if (blas != nullptr && blas->frameLastTouched == frame) {
        return ServeVerdict::kClaimed;
      }
    }
    // OPACITY MICROMAPS, PER INSTANCE RATHER THAN PER SWITCH.
    //
    // This used to refuse every record whenever micromaps were on, on the
    // premise that the micromap manager "keeps its per-instance bookkeeping on
    // the assumption that a live instance is updated every frame". With OMM on
    // by default that made the skip unreachable: touch() could never return
    // true, and nothing above it could be measured.
    //
    // The premise does not survive reading the handler. For an instance that
    // was not created this frame, OpacityMicromapManager::onInstanceUpdated is
    // a memory early-out, a staging arm that requires frameAge == 0, and
    // `if (needsToCalculateNumTexelsPerMicroTriangle) calculate()`. Nothing else.
    // The candidate walk reads the instance table, not the event, and the bake's
    // "kept around by other means" test reads frameLastUpdated, which the stamp
    // below sets. That is the contract the handler already declares as
    // skippableWhenNoPendingOmmWork, and the fast instance path already relies
    // on it: [Perf.FastInst] ommSkip= tracks fast= almost exactly.
    //
    // So refuse only an instance that still owes the handler work. The full
    // path delivers the event, the incremental calculation completes, the flag
    // clears, and the record serves from then on -- the same frame the fast
    // path would have picked the work up.
    if (RtxOptions::getEnableOpacityMicromap()) {
      for (const RtInstance* inst : rec->instances) {
        if (inst != nullptr
            && (inst->isCreatedThisFrame(frame)
                || inst->getOpacityMicromapInstanceData().hasPendingNumTexelsCalculation())) {
          return ServeVerdict::kOmmPending;
        }
      }
    }
    return pose ? ServeVerdict::kServablePose : ServeVerdict::kServable;
  }

  ResidentScene::ServeVerdict ResidentScene::probe(uint64_t key, uint32_t frame, const ServeDraw& draw) const {
    return judge(find(key), frame, draw);
  }

  uint64_t ResidentScene::ownerKey(const RtInstance* instance) {
    return instance != nullptr ? instance->m_residentKey : 0ull;
  }

  ResidentScene::ServeAudit ResidentScene::audit(uint64_t key) const {
    ServeAudit a;
    const Record* rec = find(key);
    if (rec == nullptr || !rec->valid) {
      return a;
    }
    for (const RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      const RtSurface& s = inst->surface;
      a.o2w = XXH64(&s.objectToWorld, sizeof(s.objectToWorld), a.o2w);
      a.tex = XXH64(&s.textureTransform, sizeof(s.textureTransform), a.tex);
      const uint32_t clipOn = s.isClipPlaneEnabled ? 1u : 0u;
      a.clip = XXH64(&clipOn, sizeof(clipOn), a.clip);
      a.clip = XXH64(&s.clipPlane, sizeof(s.clipPlane), a.clip);
      a.mat = XXH64(&s.surfaceMaterialIndex, sizeof(s.surfaceMaterialIndex), a.mat);
      const BlasEntry* blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      const uintptr_t blasAddr = reinterpret_cast<uintptr_t>(blas);
      a.geo = XXH64(&blasAddr, sizeof(blasAddr), a.geo);
      if (blas != nullptr) {
        const uint64_t posHash = blas->modifiedGeometryData.hashes[HashComponents::VertexPosition];
        const uint64_t boneHash = blas->modifiedGeometryData.lastBoneHash;
        a.geo = XXH64(&posHash, sizeof(posHash), a.geo);
        a.geo = XXH64(&boneHash, sizeof(boneHash), a.geo);
      }
      a.n += 1u;
    }
    return a;
  }

  ResidentScene::ServeVerdict ResidentScene::touch(uint64_t key, uint32_t frame, const ServeDraw& draw) {
    Record* rec = find(key);

    const ServeVerdict verdict = judge(rec, frame, draw);
    switch (verdict) {
    case ServeVerdict::kServable:
      break;
    case ServeVerdict::kServablePose:
      m_stats.touchedPose += 1;
      break;
    case ServeVerdict::kUnknown:
      m_stats.touchMissUnknown += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kInvalid:
      m_stats.touchMissInvalid += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kUnsafe:
      m_stats.touchMissUnsafe += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kOmmPending:
      m_stats.touchMissOmm += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kClaimed:
      m_stats.touchMissClaimed += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kMoved:
      m_stats.touchMissMoved += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kPendingBake:
      m_stats.touchMissPending += 1;
      m_stats.touchMiss += 1;
      return verdict;
    case ServeVerdict::kEffectLight:
    case ServeVerdict::kCount:
      // Not produced by judge(); here only so the switch is total.
      m_stats.touchMiss += 1;
      return verdict;
    }

    for (RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      // THE STAMP IS THE WHOLE MECHANISM. garbageCollection reaps on
      //   m_frameLastUpdated + instanceKeepN <= currentFrame
      // and nothing else, which is why keep-alive without reprocessing is
      // expressible at all.
      inst->setFrameLastUpdated(frame);

      // NV-DXVK slice 7: AND THE TRANSFORM HISTORY MUST CATCH UP.
      //
      // The gate proves objectToWorld equals what the record was built with, so
      // this frame's motion is zero -- but prevObjectToWorld still holds the
      // frame BEFORE the build. An instance served on the frame after it last
      // moved would carry that stale prev for as long as it kept being served,
      // i.e. a permanent non-zero motion vector on a still object. The full path
      // gets this from move() (prev := cur), the fast instance path from its
      // explicit history advance, and upstream's preserve path from exactly this
      // re-sync (SceneManager, "Re-sync on the first preserve frame").
      if (!inst->surface.isStatic) {
        inst->surface.prevObjectToWorld = inst->surface.objectToWorld;
        inst->surface.isStatic = true;
      }

      // AND THE CAMERA MUST BE RE-REGISTERED. setFrameLastUpdated() CLEARS
      // m_seenCameraTypes on the first stamp of a frame (see its body), so a
      // skip path that omits this silently loses the instance's camera set and
      // breaks portal / view-model logic downstream. Trap 1 in
      // RESIDENT_SCENE_PLAN.md.
      for (uint32_t c = 0; c < static_cast<uint32_t>(CameraType::Count); ++c) {
        if ((rec->cameraMask & (1u << c)) != 0u) {
          inst->registerCamera(static_cast<CameraType::Enum>(c), frame);
        }
      }

      // AND THE GEOMETRY HAS TO SURVIVE WITH THE INSTANCE, which is a second
      // lifetime the plan does not name and which would have defeated the whole
      // feature quietly.
      //
      // SceneManager::garbageCollection destroys a BlasEntry on
      //     frameLastTouched < currentFrame - numFramesToKeepGeometryData
      // and that field is stamped ONLY by processDrawCallState -- the path a
      // gate hit exists to skip. So a skipped draw leaves its geometry ageing,
      // the entry is destroyed a few frames later, onSceneObjectDestroyed marks
      // every linked instance for collection, and m_isMarkedForGC is not
      // something residency's keep clause overrides (deliberately: an instance
      // must not outlive its geometry). The instances would therefore retire on
      // schedule no matter how faithfully they were being stamped.
      //
      // Reached through the instance's own link rather than by holding a
      // BlasEntry* in the record: the entry can be destroyed while the record
      // lives, and a raw pointer here would be a second lifetime to police for
      // no benefit.
      //
      // AND m_linkedBlas IS NOT CLEARED WHEN THE INSTANCE IS UNLINKED, which is
      // the whole reason isUnlinkedForGC() is tested here.
      // markAsUnlinkedFromBlasEntryForGarbageCollection() sets that flag and
      // leaves m_linkedBlas pointing at the erased entry, so getBlas() returns a
      // DANGLING pointer that a null check cannot see -- and this site writes
      // through it, which is worse than the read that faulted at +0x278 in the
      // instance-manager reap walk. The flag is the only evidence available: it
      // is set in exactly one place and means "my entry is gone".
      //
      // Skipping the stamp is also the right ANSWER and not merely the safe one.
      // An unlinked instance has no geometry left to keep alive, and it is
      // already marked for collection -- which residency's keep clause
      // deliberately does not override, because an instance must not outlive its
      // geometry.
      BlasEntry* blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      if (blas != nullptr) {
        blas->frameLastTouched = frame;
      }
    }

    rec->frameLastSeen = frame;
    m_stats.touched += 1;
    m_stats.instancesStamped += static_cast<uint32_t>(rec->instances.size());
    return verdict;
  }

  bool ResidentScene::score(uint64_t key, const std::vector<RtInstance*>& produced, uint32_t ordinal) {
    m_stats.predicted += 1;

    const Record* rec = find(key);
    if (rec == nullptr || !rec->valid || rec->instances.empty()) {
      // The gate said "serve from the record" and there is no record to serve.
      // Counted apart because it is not the same finding as a record naming the
      // wrong instances, and it has two quite different causes:
      //
      //   the draw resolves to no instance at all -- it commits for a side
      //   effect rather than for geometry -- so nothing was ever filed. Benign,
      //   and the live path handles it by construction: touch() finds nothing
      //   and the draw commits in full.
      //
      //   the record was evicted or invalidated between the two frames. Read
      //   evicted= and wiped= on the same line before concluding anything: if
      //   those are moving, the cap is the story, not the key.
      //
      // Either way no amount of tightening the dirty test would change it, which
      // is why it is not folded in with the FAILs that do want that response.
      //
      // AND THE TWO ARE TOLD APART BY WHAT THE FULL PATH JUST PRODUCED, which
      // is the one piece of evidence that separates them and is already in hand.
      // An empty produced list means the draw resolves to nothing, so nothing
      // was ever filed and nothing ever will be -- processDrawCallState skips
      // build() on an empty list by design. That case is permanent and cannot
      // be driven to zero, so counting it inside the arming gate makes the gate
      // unsatisfiable. A non-empty produced list means a record DID exist at
      // some point and has gone missing, which is a real defect.
      if (produced.empty()) {
        m_stats.failNoRecEmpty += 1;
      } else {
        m_stats.failNoRecLost += 1;
        // AND WHICH KIND OF MISSING, because the two want opposite responses and
        // the difference is invisible from the count alone.
        //
        // A record that was FILED AND THEN ERASED cannot authorize a wrong
        // skip: touch() looks the key up again on the CS side, finds nothing and
        // returns false, so the draw commits in full. It therefore does not
        // belong in the correctness gate. It is still a lifetime/coverage
        // defect when it repeats in a held scene. The resident keep is active
        // during verification, so verification itself cannot explain it;
        // [ResidentInvalidate] and [RsLost] correlate the erased key with the
        // instance-side invalidation that removed it.
        //
        // A key that NEVER had a record is a real disagreement: the frame thread
        // says it judged this draw last frame, and the CS side never filed
        // anything for it. That one no amount of arming would fix.
        //
        // The tombstone map is what tells them apart -- see recordTombstone.
        const auto tomb = m_tombstones.find(key);
        if (tomb != m_tombstones.end()) {
          m_stats.failLostErased += 1;
          if (tomb->second.skipUnsafe) {
            m_stats.failLostErasedUnsafe += 1;
          }
        } else {
          m_stats.failLostNever += 1;
        }
        if (RtxOptions::ResidentScene::logStats()) {
          static std::atomic<uint32_t> sLostLines { 0u };
          const uint32_t line = sLostLines.fetch_add(1u, std::memory_order_relaxed);
          if (line < 512u || (line & 1023u) == 0u) {
            Logger::info(str::format(
              "[RsLost] key=0x", std::hex, key, std::dec,
              " ord=", ordinal,
              " prodN=", static_cast<uint32_t>(produced.size()),
              " erased=", (tomb != m_tombstones.end() ? 1 : 0),
              " unsafe=", (tomb != m_tombstones.end() && tomb->second.skipUnsafe ? 1 : 0),
              " tombFrame=", (tomb != m_tombstones.end() ? tomb->second.frame : 0u)));
          }
        }
      }
      m_stats.fail += 1;
      return false;
    }

    // ORDER MATTERS AND IS NOT INCIDENTAL. The list is the output of one
    // resolution pass, and a fanout draw's placements are positional -- entry i
    // is placement i. Two lists with the same members in a different order
    // describe two different assignments of placements to instances, so an
    // order-insensitive comparison would pass exactly the case that renders
    // every copy of a mesh at another copy's transform.
    //
    // A COUNT MISMATCH AND A MEMBER MISMATCH ARE DIFFERENT FINDINGS. The count
    // changing says this draw resolved to a different NUMBER of objects than the
    // one that filed the record, which is what happens when the occurrence
    // ordinal slides: engine culling removes copy 1 of a multi-copy identity and
    // copies 2 and 3 shift down onto records built for their neighbours. The
    // count matching while the members differ says the ordinal held and the
    // resolution still landed elsewhere, which the ordinal was introduced to
    // prevent and would mean it does not.
    if (rec->instances.size() != produced.size()) {
      m_stats.failSize += 1;
      m_stats.fail += 1;
      // WHICH WAY, because the two directions are different findings and only
      // one of them is a defect. See Stats::failSizeOver / failSizeUnder.
      if (rec->instances.size() > produced.size()) {
        m_stats.failSizeOver += 1;
      } else {
        m_stats.failSizeUnder += 1;
      }
      // NV-DXVK [RsFailSize]: the counter says HOW MANY size failures, and the
      // two things that decide what a size failure MEANS are not in it.
      //
      // THE SIGN. failSize covers both "the record names more than the draw
      // produced" and "fewer", and those are opposite defects -- a record left
      // holding objects that no longer resolve, versus a draw resolving to
      // objects the record never had. Summed into one counter they are
      // indistinguishable, and the comment above commits to a mechanism
      // (culling removes a copy, later copies shift down) that predicts one
      // sign and not the other.
      //
      // THE OVERLAP. The ordinal-slide story says the draw lands on a
      // NEIGHBOUR's instances, so produced should still be mostly drawn from
      // the same pool the record names. A resolution that went somewhere
      // unrelated shares nothing with it. Same count, same failure, completely
      // different cause, and overlap is what separates them. O(n*m) on a
      // failure path only, over lists the file already documents as a handful
      // of entries -- the same trade the permutation scan below makes.
      if (RtxOptions::ResidentScene::logStats()) {
        static std::atomic<uint32_t> sLines { 0 };
        constexpr uint32_t kMaxLines = 400;
        if (sLines.fetch_add(1, std::memory_order_relaxed) < kMaxLines) {
          uint32_t shared = 0;
          uint32_t fresh = 0;
          for (RtInstance* p : produced) {
            if (std::find(rec->instances.begin(), rec->instances.end(), p) != rec->instances.end()) {
              ++shared;
            }
            // RESPAWNED SINCE THE RECORD WAS BUILT. ord= established that these
            // failures are NOT key collisions -- 99% of them carry ord=0, so the
            // draw's identity is already unique. A uniquely identified draw that
            // resolves to instances the record does not name means the instance
            // set underneath changed, not that the key picked the wrong record.
            // An instance created after the record was last seen is exactly that:
            // the object was reaped and respawned, so the record names pointers
            // that no longer exist. High fresh= makes these failures entry churn
            // surfacing in residency rather than a residency defect.
            if (p->m_frameCreated > rec->frameLastSeen) {
              ++fresh;
            }
          }
          Logger::info(str::format(
            "[RsFailSize] key=0x", std::hex, key, std::dec,
            " ord=", ordinal,
            " recN=", static_cast<uint32_t>(rec->instances.size()),
            " prodN=", static_cast<uint32_t>(produced.size()),
            " delta=", static_cast<int32_t>(produced.size()) - static_cast<int32_t>(rec->instances.size()),
            " shared=", shared,
            " fresh=", fresh,
            " recLastSeen=", rec->frameLastSeen));
        }
      }
      return false;
    }
    for (size_t i = 0; i < produced.size(); ++i) {
      if (rec->instances[i] != produced[i]) {
        // A PERMUTATION AND A DIFFERENT SET ARE DIFFERENT FINDINGS, and only one
        // of them is a failure.
        //
        // Same instances in a different order means resolution is not
        // order-stable: two draws sharing one identity claimed each other's
        // instances this frame. A genuinely different set means the draw
        // resolved to objects the record never named, which is the serious
        // reading and the one that would keep the wrong geometry resident.
        //
        // O(n^2), and deliberately: this runs only on a failure, the lists are
        // a handful of entries, and a set allocation per failure would cost more
        // than the scan it replaces.
        bool permutation = true;
        for (RtInstance* p : produced) {
          if (std::find(rec->instances.begin(), rec->instances.end(), p) == rec->instances.end()) {
            permutation = false;
            break;
          }
        }
        if (permutation) {
          // A PERMUTATION IS NOT A FAILURE, BECAUSE OF WHAT touch() DOES WITH
          // THE LIST. It walks every entry and stamps it -- setFrameLastUpdated,
          // the camera replay, the BLAS frameLastTouched -- and reads position i
          // for nothing. The list is consumed as a SET, so a record naming the
          // same instances in a different order keeps exactly the right objects
          // alive.
          //
          // The comment above about placements being positional describes how
          // the list was PRODUCED, not how it is used, and applying it here made
          // score() stricter than the only consumer requires. Measured cost of
          // that strictness: 113 of 730 failures, 15%, none of which would have
          // kept a wrong object.
          //
          // STILL COUNTED, because the day a consumer does become positional
          // this is the number that says how often it would be wrong -- and
          // because unstable resolution order is worth knowing about on its own.
          m_stats.memberPerm += 1;
          return true;
        }
        m_stats.failMember += 1;
        m_stats.fail += 1;
        // NV-DXVK [RsFailMember]: same count, not a permutation -- so the draw
        // resolved to instances the record does not name. The counter cannot
        // say HOW far off, and the two ends of that range are different bugs.
        //
        // shared=0 means the resolution landed on a completely different set:
        // the key collided, or the identity behind it is not the one the record
        // was built for. 0<shared<n means the lists PARTIALLY agree, which is
        // the neighbour-bleed the ordinal was introduced to prevent and points
        // at the same mechanism [RsFailSize] is testing. firstBad says where
        // the two lists first diverge, so a list that agrees on a prefix and
        // then slides is visible as such rather than as a flat mismatch.
        if (RtxOptions::ResidentScene::logStats()) {
          static std::atomic<uint32_t> sLines { 0 };
          constexpr uint32_t kMaxLines = 400;
          if (sLines.fetch_add(1, std::memory_order_relaxed) < kMaxLines) {
            uint32_t shared = 0;
            uint32_t fresh = 0;
            for (RtInstance* p : produced) {
              if (std::find(rec->instances.begin(), rec->instances.end(), p) != rec->instances.end()) {
                ++shared;
              }
              // See the same field on [RsFailSize]: an instance created after
              // the record was last seen was respawned since, so the record
              // names pointers that are gone. That is entry churn showing up
              // here, not the residency key choosing wrongly.
              if (p->m_frameCreated > rec->frameLastSeen) {
                ++fresh;
              }
            }
            // WAS THE RECORD'S INSTANCE TAKEN, OR LEFT BEHIND? The two are
            // opposite findings and shared=/fresh= cannot tell them apart.
            //
            // Every one of these failures reaches here with the record VALID,
            // and invalidateFor is total -- an instance cannot be destroyed
            // without going through removeInstance, which invalidates in the
            // same call. So the instances the record names are all still ALIVE
            // while the draw resolved to different ones, and the question is
            // what happened to them this frame:
            //
            //   claimed   another draw updated it this frame. The record's
            //             instances still belong to something, so this is a
            //             re-batching or a key naming another object's record.
            //   unclaimed nothing updated it. The draw that owned it spent its
            //             resolution on a NEW instance instead -- a dedup miss
            //             in findSimilarInstance -- and this one now ages out
            //             while its replacement renders. That is the respawn
            //             verdict the reap census already names, arriving here
            //             through a different door.
            //
            // The current frame is taken off a produced instance rather than
            // passed in: those were resolved by the full path moments ago, so
            // their stamp IS this frame, and reading it costs no signature
            // change through a header three files include.
            const uint32_t curFrame = produced.empty()
              ? rec->frameLastSeen
              : produced[0]->getFrameLastUpdated();
            uint32_t recClaimed = 0;
            uint32_t recUnclaimed = 0;
            uint32_t recAgeMax = 0;
            for (const RtInstance* r : rec->instances) {
              if (r == nullptr) {
                continue;
              }
              const uint32_t upd = r->getFrameLastUpdated();
              if (upd == curFrame) {
                ++recClaimed;
              } else {
                ++recUnclaimed;
                if (curFrame > upd && (curFrame - upd) > recAgeMax) {
                  recAgeMax = curFrame - upd;
                }
              }
            }
            // WHICH DRAW, so the failing shaders can be named. Taken off a
            // PRODUCED instance: those were resolved by the full path moments
            // ago, so their entry is live -- unlike the record's, which is what
            // isUnlinkedForGC guards against elsewhere in this file. Guarded
            // anyway, because "freshly resolved" is an argument and the flag is
            // evidence.
            uint64_t vsHash = 0ull;
            // DID THE GEOMETRY ENTRY CHANGE UNDER THE DRAW? This is the test
            // that decides where the fix goes, and the record already carries
            // the evidence.
            //
            // A predictHit requires o2wMatch, so the transform behind these
            // draws is byte-identical to last frame's, and the material fold
            // matched too. A stable transform and a stable material that still
            // resolve to a DIFFERENT instance leaves the BlasEntry: if the draw
            // was re-batched onto a new entry, findSimilarInstance searches that
            // entry's linked instances, finds none, and mints a fresh one --
            // while the old instance sits unclaimed on the old entry and ages
            // out. That is entry churn arriving here rather than a residency
            // fault, and blasSame=0 is what says so.
            //
            // builtBlas is compared as a raw address and never dereferenced,
            // which is the contract it was stored under.
            int blasSame = -1;
            if (!produced.empty() && produced[0] != nullptr
                && !produced[0]->isUnlinkedForGC()) {
              if (const BlasEntry* pb = produced[0]->getBlas()) {
                vsHash = static_cast<uint64_t>(
                  pb->input.getTransformData().vertexShaderHash);
                blasSame = (rec->builtBlas == static_cast<const void*>(pb)) ? 1 : 0;
              }
            }
            Logger::info(str::format(
              "[RsFailMember] key=0x", std::hex, key,
              " vs=0x", vsHash, std::dec,
              " blasSame=", blasSame,
              " ord=", ordinal,
              " n=", static_cast<uint32_t>(produced.size()),
              " firstBad=", static_cast<uint32_t>(i),
              " shared=", shared,
              " fresh=", fresh,
              " curF=", curFrame,
              " recClaimed=", recClaimed,
              " recUnclaimed=", recUnclaimed,
              " recAgeMax=", recAgeMax,
              " recLastSeen=", rec->frameLastSeen));
          }
        }
        return false;
      }
    }
    return true;
  }

  bool ResidentScene::holdsInstance(const RtInstance* instance) const {
    if (instance == nullptr || instance->m_residentKey == 0ull) {
      return false;
    }
    if (tf2::g_engineCullingOff.load(std::memory_order_relaxed)) {
      return false;   // nothing is culled, so undrawn means gone
    }
    // AN INSTANCE WHOSE ENTRY IS ALREADY GONE CANNOT HOLD GEOMETRY ALIVE, and
    // asking further questions about it reads freed memory.
    //
    // This runs from blasEntryGarbageCollection, inside the same
    // SceneManager::garbageCollection pass that erases BlasEntries.
    // markAsUnlinkedFromBlasEntryForGarbageCollection() sets this flag and
    // leaves m_linkedBlas pointing at the erased entry, so the getBlas() below
    // can return a dangling pointer that survives a null test -- and the content
    // check dereferences it. The builtBlas comparison above it is NOT a guard
    // against that: it compares pointer VALUES, and a stale pointer compares
    // equal to the stale value the record recorded, so it passes exactly when it
    // should not.
    //
    // Refusing is also the right answer rather than merely the safe one. The
    // instance is already marked for collection, and residency's keep clause
    // deliberately does not override that, because an instance must not outlive
    // its geometry.
    if (instance->isUnlinkedForGC()) {
      return false;
    }
    const Record* rec = find(instance->m_residentKey);
    if (rec == nullptr || !rec->valid) {
      return false;
    }
    // skipUnsafe DISQUALIFIES A RECORD FROM HOLDING, not just from being
    // skipped, and the two were only ever the same question by accident.
    //
    // While the keep and the skip armed together, a skipUnsafe record was held
    // alive but its draw always arrived to rebuild the per-frame work -- the
    // billboard vector, the portal registration, the decal sort order -- so
    // holding it was harmless. Arming the keep on its own breaks that: the
    // instance survives a frame with no draw, and nothing reproduces any of it.
    // A held particle, beam or decal is then a frozen one, which is worse than
    // the retirement it was exempted from.
    //
    // OPACITY MICROMAPS ARE NOT TESTED HERE, AND touch() IS RIGHT TO TEST THEM.
    // The two are asking different questions and the option was briefly copied
    // across, which disabled the keep outright on any build where micromaps are
    // supported -- this one. Residency held nothing and liveInst sat at its
    // pre-residency baseline while every counter read healthy.
    //
    // The difference is what the game is doing. touch() stands in for a draw
    // that ARRIVED: the object is actively rendering, the micromap manager is
    // expecting the instance-update event, and suppressing it starves live
    // bookkeeping. The keep covers an object that got NO DRAW AT ALL, which
    // before residency was simply destroyed. Its manager state going stale is a
    // quality cost on an off-screen caster, and onInstanceDestroyed still fires
    // when the record finally ages out, so nothing is left dangling.
    //
    // skipUnsafe applies to both because it is not about the draw -- billboards,
    // beams, portals and decals are rebuilt from scratch each frame, so an
    // instance carrying one is wrong on screen whether it was skipped or merely
    // held.
    if (rec->skipUnsafe) {
      return false;
    }

    // AND THE GEOMETRY MUST STILL BE THE GEOMETRY THE RECORD WAS BUILT AGAINST.
    //
    // Holding an instance keeps its BLAS alive; it does NOT keep the BLAS's
    // vertex CONTENT from being rewritten. When the buffer behind it is reused
    // for another mesh, the held instance renders that mesh's vertices through
    // its own indices and transform, which on screen is a quad stretched into a
    // diagonal sliver.
    //
    // MEASURED. [HeldRaw] posMoved=1 on 90 of 1080 held instances, and the
    // population is completely uniform: every one is tri=4, one material, an
    // alpha-tested cutout, held between 10 and 450 frames. Small quads are the
    // ones that show it because a rewritten 8-vertex buffer produces a shape
    // with no resemblance to the original.
    //
    // THIS IS A CONTENT TEST, NOT A CLASS TEST, which is why it belongs here
    // rather than in skipUnsafe. skipUnsafe asks "what kind of thing is this",
    // and no answer to that question would have caught this: the geometry is
    // ordinary opaque cutout world geometry right up until its buffer is
    // recycled. Asking whether the content still matches is the only test that
    // catches a producer nobody has enumerated, and it self-corrects -- the next
    // draw rebuilds the record against the new content and holding resumes.
    // NO BASELINE MEANS NO HOLD. builtPosHash is 0 when the record's first
    // instance had no BLAS at build time, and the old form of this check skipped
    // validation entirely in that case -- so the records that could not be
    // verified were exactly the ones held unconditionally. Refusing is the safe
    // direction: the instance falls back to the lifetime it had before residency.
    if (rec->builtPosHash == 0ull) {
      return false;
    }
    // AND ONLY AGAINST THE ENTRY THE BASELINE CAME FROM. A record whose
    // instances span several BLASes would otherwise have one instance's hash
    // clear all of them, which validates every instance except the one it was
    // actually measured on.
    if (rec->builtBlas != static_cast<const void*>(instance->getBlas())) {
      return false;
    }
    {
      if (const BlasEntry* blas = instance->getBlas()) {
        // Baseline came from the record's first instance with geometry. For a
        // fanout record every placement shares one mesh, so one baseline is the
        // right one; if that ever stops being true the mismatch refuses the
        // hold, which is the safe direction -- the instance falls back to the
        // ordinary lifetime it had before residency.
        if (blas->modifiedGeometryData.hashes[HashComponents::VertexPosition] != rec->builtPosHash) {
          return false;
        }
      }
    }
    return true;
  }

  // ==========================================================================
  // NV-DXVK [ExistenceSource] slice 5b. See the block comment in the header.
  // ==========================================================================

  void EnumerationSource::beginFrame(uint32_t frame) {
    // Cleared, never accumulated. A union across frames would make "absent"
    // unreachable, and absent is the only question the list exists to answer.
    m_listed.clear();   // keeps capacity: no allocation in steady state
    m_sorted = true;
    m_frame = frame;
  }

  void EnumerationSource::note(uint64_t handle) {
    if (handle != 0ull) {
      m_listed.push_back(handle);
      m_sorted = false;
    }
  }

  void EnumerationSource::endFrame() {
    if (!m_sorted) {
      std::sort(m_listed.begin(), m_listed.end());
      m_listed.erase(std::unique(m_listed.begin(), m_listed.end()), m_listed.end());
      m_sorted = true;
    }
  }

  bool EnumerationSource::listed(uint64_t handle) const {
    if (handle == 0ull)
      return false;
    // A producer that skipped endFrame() still gets a correct answer.
    return m_sorted
      ? std::binary_search(m_listed.begin(), m_listed.end(), handle)
      : std::find(m_listed.begin(), m_listed.end(), handle) != m_listed.end();
  }

  void ExistenceSourcePromotion::observe(uint32_t listedCount) {
    if (m_lastCount == ~0u) {
      m_lastCount = listedCount;
      m_flatFrames = 1u;
      return;
    }

    if (listedCount == m_lastCount) {
      ++m_flatFrames;
      return;
    }

    // ANY movement resets the run to zero rather than decaying it. The camera
    // is fixed, so the true population cannot change; a count that moves is
    // culling leaking into the list, and one leak is enough to disqualify the
    // source. A decay would let a list that is mostly-flat accumulate its way
    // to promotion, which is exactly the "we believe it is pre-cull" judgement
    // this class exists to refuse.
    m_lastCount = listedCount;
    m_flatFrames = 0u;
    ++m_breaks;
  }

  void ExistenceSourcePromotion::reset() {
    m_lastCount = ~0u;
    m_flatFrames = 0u;
    m_breaks = 0u;
  }

  std::unique_ptr<ExistenceSource> ExistenceSourcePromotion::promote(const char* name) const {
    if (!flat()) {
      // No source rather than an unproven one. A caller that forgets to check
      // gets a null dereference on its own line instead of a silent scene
      // drain three subsystems away.
      Logger::warn(str::format(
        "[ExistenceSource] REFUSED to promote '", name,
        "' -- flatFrames=", m_flatFrames, "/", kRequiredFlatFrames,
        " breaks=", m_breaks,
        "  <- listed= is not flat under a fixed-position sweep, so this list is"
        " post-cull or unproven and may NOT be wired to invalidation"));
      return nullptr;
    }

    Logger::info(str::format(
      "[ExistenceSource] promoted '", name, "' after ", m_flatFrames,
      " flat frames, breaks=", m_breaks));
    return std::unique_ptr<ExistenceSource>(new ExistenceSource(name));
  }

  uint32_t ResidentScene::invalidateAbsent(const ExistenceSource& source, uint32_t frame) {
    uint32_t retired = 0u;
    uint32_t withHandle = 0u;

    // NV-DXVK I4: WALK THE RECORDS THAT CARRY A HANDLE, NOT EVERY RECORD. This
    // used to visit the whole store every frame to skip ~99% of it -- measured
    // absentSkipped=10765 of records=10835 -- which is O(scene) work that
    // decides nothing. m_handleKeys is exactly the set this source can name.
    for (auto hk = m_handleKeys.begin(); hk != m_handleKeys.end(); ) {
      const auto it = m_records.find(*hk);
      // Stale entry: the record was erased, or its handle was dropped.
      if (it == m_records.end() || it->second.engineHandle == 0ull) {
        hk = m_handleKeys.erase(hk);
        continue;
      }
      Record& rec = it->second;
      if (!rec.valid) {
        ++hk;
        continue;
      }

      // NO HANDLE, NO AUTHORITY. Not a retirement, not even a candidate --
      // this source cannot name the record, so it cannot have an opinion about
      // whether it is gone. Those records are no longer visited at all; the
      // no-op case stays visible AS a no-op through absentSkipped below, which
      // tracks the record count while this function provably has not touched
      // the scene.
      ++withHandle;

      if (source.listed(rec.engineHandle)) {
        // Present. sec 1.4: an enumeration is an ASSERTION that the object
        // exists, so this is a positive liveness statement and the record's
        // instances may be kept on it without a draw.
        rec.frameLastSeen = frame;
        ++hk;
        continue;
      }

      // Absent from a PROVEN pre-cull list. This is the only place in this file
      // where absence is allowed to mean death, and the parameter's type is
      // what makes that legal.
      rec.valid = false;
      m_invalidKeys.push_back(it->first);
      // The handle died with the object. A rebuild of this key is a new claim
      // and must bring its own handle; keeping the dead one would re-retire
      // every rebuild of a key the latch then misses.
      rec.engineHandle = 0ull;
      hk = m_handleKeys.erase(hk);

      detachRecord(it->first, rec);

      // Counted in BOTH places on purpose. invalidated= is "records that went
      // invalid this window, whatever did it" and is what the eviction and
      // churn columns are read against; absentRetired= is "records this path
      // killed" and is cumulative. Folding them would make it impossible to ask
      // whether a drain came from here or from instance destruction, which is
      // the first question to ask if the scene ever empties.
      m_stats.invalidated += 1;
      ++retired;
    }

    m_stats.absentRetired += retired;
    // Every valid record without a handle. onFrameEnd ran earlier in this same
    // GC pass and erased the invalid ones, so the store less the handle-bearing
    // valid records is that count without walking it.
    const uint32_t storeSize = static_cast<uint32_t>(m_records.size());
    m_stats.absentSkipped = storeSize > withHandle ? storeSize - withHandle : 0u;

    return retired;
  }

  void ResidentScene::invalidateFor(const RtInstance* instance) {
    if (instance == nullptr) {
      return;
    }
    const uint64_t lastKey = instance->m_residentKey;
    instance->m_residentKey = 0ull;
    const auto refs = m_instanceRecords.find(instance);
    if (refs == m_instanceRecords.end()) {
      return;
    }

    // Detaching records also edits the reverse index. Take this instance's
    // keys out first so those edits cannot invalidate our traversal.
    const auto keys = std::move(refs->second);
    m_instanceRecords.erase(refs);
    for (const uint64_t key : keys) {
      const auto it = m_records.find(key);
      if (it != m_records.end()) {
        if (it->second.valid) {
          if (RtxOptions::ResidentScene::logStats()) {
            static std::atomic<uint32_t> sInvalidateLines { 0u };
            const uint32_t line = sInvalidateLines.fetch_add(1u, std::memory_order_relaxed);
            if (line < 512u || (line & 1023u) == 0u) {
              const Record& rec = it->second;
              const bool unlinked = instance->isUnlinkedForGC();
              const BlasEntry* blas = unlinked ? nullptr : instance->getBlas();
              const bool blasSame = blas != nullptr
                && rec.builtBlas == static_cast<const void*>(blas);
              const bool posSame = blas != nullptr && rec.builtPosHash != 0ull
                && blas->modifiedGeometryData.hashes[HashComponents::VertexPosition]
                    == rec.builtPosHash;
              Logger::info(str::format(
                "[ResidentInvalidate] key=0x", std::hex, key, std::dec,
                " owner=0x", std::hex, lastKey, std::dec,
                " instId=", instance->getId(),
                " currentKey=", key == lastKey ? 1 : 0,
                " refs=", static_cast<uint32_t>(keys.size()),
                " skipUnsafe=", rec.skipUnsafe ? 1 : 0,
                " noBaseline=", rec.builtPosHash == 0ull ? 1 : 0,
                " unlinked=", unlinked ? 1 : 0,
                " marked=", instance->m_isMarkedForGC ? 1 : 0,
                " blasSame=", blasSame ? 1 : 0,
                " posSame=", posSame ? 1 : 0,
                " lastUpd=", instance->getFrameLastUpdated(),
                " recSeen=", rec.frameLastSeen,
                " recBuilt=", rec.frameLastBuilt));
            }
          }
          ++m_stats.invalidated;
          if (key != lastKey) {
            ++m_stats.invalidatedOtherKey;
          }
        }
        // A partial draw output cannot be replayed: retire the whole record.
        if (it->second.valid) {
          m_invalidKeys.push_back(key);
        }
        it->second.valid = false;
        detachRecord(key, it->second);
      }
    }
  }

  bool ResidentScene::hold(uint64_t key) {
    Record* const rec = find(key);
    if (rec == nullptr || !rec->valid || rec->instances.empty()) {
      return false;
    }
    if (!m_held.insert(key).second) {
      return true;
    }
    rec->frameLastSeen.hold();
    for (RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      inst->m_frameLastUpdated.hold();
      BlasEntry* const blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      if (blas != nullptr) {
        blas->frameLastTouched.hold();
      }
    }
    return true;
  }

  // Whoever calls it: the owner learns of it through takeLost(), and has forgotten the hold already if it asked itself.
  void ResidentScene::release(uint64_t key) {
    if (m_held.erase(key) == 0u) {
      return;
    }
    m_lost.push_back(key);
    Record* const rec = find(key);
    if (rec == nullptr) {
      return;
    }
    rec->frameLastSeen.release();
    for (RtInstance* inst : rec->instances) {
      if (inst == nullptr) {
        continue;
      }
      inst->m_frameLastUpdated.release();
      BlasEntry* const blas = inst->isUnlinkedForGC() ? nullptr : inst->getBlas();
      if (blas != nullptr) {
        blas->frameLastTouched.release();
      }
    }
  }

  void ResidentScene::detachRecord(uint64_t key, Record& record) {
    release(key);
    for (RtInstance* inst : record.instances) {
      if (inst == nullptr) {
        continue;
      }
      if (inst->m_residentKey == key) {
        inst->m_residentKey = 0ull;
      }
      const auto refs = m_instanceRecords.find(inst);
      if (refs != m_instanceRecords.end()) {
        refs->second.erase(key);
        if (refs->second.empty()) {
          m_instanceRecords.erase(refs);
        }
      }
    }
    record.instances.clear();
  }

  void ResidentScene::onFrameEnd(uint32_t frame) {
    m_stats.live = static_cast<uint32_t>(m_records.size());

    const uint32_t maxRecords = RtxOptions::ResidentScene::maxRecords();
    const uint32_t keepFrames = RtxOptions::ResidentScene::keepFrames();

    // THE DEATH SIGNAL. Take the buffers the engine freed since the last frame,
    // for pass 1 below to invalidate every record built from one of them.
    //
    // WHY THIS PASS EXISTS AT ALL: a resident instance is exempt from lifetime
    // expiry, which is right for world geometry and static props and wrong for
    // anything that can be destroyed. Without this, a killed entity's geometry
    // would keep casting shadows and appearing in reflections until its record
    // happened to be evicted. The engine freeing the vertex or index buffer IS
    // the object ceasing to exist, and it is the one part of an object's fate
    // DXVK observes directly.
    //
    // A SET AND NO INDEX FROM BUFFER TO RECORDS. Pass 1 below already walks
    // every record every frame, so the test rides along inside it: a pair of
    // lookups per record on the frames where anything died, and one empty()
    // check on every other frame. An index would be faster per death and would
    // have to be kept in step through build, invalidate, age-eviction and wipe
    // -- four places to keep consistent, to speed up a walk that is already
    // being paid for.
    //
    // NV-DXVK I4: THAT WALK IS NO LONGER PAID FOR EVERY FRAME, so the premise
    // above now holds only on the frames it runs. Pass 1 walks every record only
    // when something died (srcDrained= reads ~2 per SESSION), and erases the
    // queued invalid keys otherwise. The no-index trade is still the right one
    // at that death rate.
    std::unordered_set<uint64_t> dead;
    {
      SourceBufferDeaths& deaths = sourceBufferDeaths();
      std::lock_guard<dxvk::mutex> lock(deaths.mutex);
      dead.swap(deaths.pending);
    }
    // The three numbers that make srcDied readable, published together so they
    // cannot be read from different windows: notices ever received, buffers
    // drained this frame, and (below, as sourceDestroyed) records those buffers
    // actually matched.
    m_stats.srcNotices = g_srcDeathNotices.load(std::memory_order_relaxed);
    m_stats.srcDrained += static_cast<uint32_t>(dead.size());

    // Every way a record leaves the store: detach its back-pointers, remember
    // that it was filed, and drop it from the handle set.
    auto eraseRecord = [&](std::unordered_map<uint64_t, Record>::iterator it) {
      detachRecord(it->first, it->second);
      recordTombstone(it->first, frame, it->second.skipUnsafe);
      m_handleKeys.erase(it->first);
      m_stats.evicted += 1;
      return m_records.erase(it);
    };

    // Pass 1: erase records that were invalidated. They cannot serve, and
    // leaving them resident makes the map grow without bound in exactly the
    // scene where identity is churning -- i.e. the case we most need to see in
    // the stats rather than absorb silently.
    //
    // NV-DXVK I4: SIZED BY WHAT CHANGED. The walk below visited all ~10.8k
    // records every frame to find the few that went invalid -- [Perf.GcInst]
    // rs=1275us of CS time inside prepScene, while the GPU sat idle ~9 ms/frame
    // waiting for it. Every valid -> false transition queues its key in
    // m_invalidKeys, so the common frame erases exactly those. The full walk
    // stays for the two cases that must see every record: a source buffer
    // died (no buffer -> record index, see above), or the bisect-only
    // keepFrames age bound is set. Stats::invalidLeft is the falsifier.
    const bool fullSweep = !dead.empty() || keepFrames != 0u;
    if (!fullSweep) {
      for (const uint64_t key : m_invalidKeys) {
        const auto it = m_records.find(key);
        // Gone already (a duplicate queue entry), or rebuilt valid since.
        if (it != m_records.end() && !it->second.valid) {
          eraseRecord(it);
        }
      }
    } else {
      ++m_stats.sweepFull;
    }
    m_invalidKeys.clear();

    for (auto it = m_records.begin(); fullSweep && it != m_records.end(); ) {
      // The death signal, folded in. Invalidate rather than erase directly, so
      // that the back-pointer clearing below runs exactly once for every way a
      // record can leave -- a record erased without it leaves instances naming a
      // key that no longer exists, and that stale key collides with whatever
      // later hashes into the same slot.
      if (it->second.valid && !dead.empty()) {
        const Record& rec = it->second;
        const bool vbDead = rec.srcVertexBuffer != 0ull && dead.count(rec.srcVertexBuffer) != 0;
        const bool ibDead = rec.srcIndexBuffer != 0ull && dead.count(rec.srcIndexBuffer) != 0;
        if (vbDead || ibDead) {
          it->second.valid = false;
          m_stats.sourceDestroyed += 1;
        }
      }

      bool erase = !it->second.valid;

      // keepFrames is 0 = UNBOUNDED by design; residency ends lifetime-by-age
      // rather than lengthening it. Non-zero exists only to bisect a residency
      // bug against the old behaviour, so the age test is guarded on it.
      // keepFrames is 0 = UNBOUNDED by design; residency ends lifetime-by-age
      // rather than lengthening it. Non-zero exists only to bisect a residency
      // bug against the old behaviour, so the age test is guarded on it.
      //
      // DO NOT USE THIS TO BOUND GHOSTS. It is a single fixed age bound, which
      // the eviction note in pass 2 already identifies as the wrong shape, and a
      // measurement confirmed it: with keepFrames=600 the whole load-time cohort
      // aged out on one frame (evicted 25 -> 885 -> 694 while invalidated stayed
      // at ~20), liveInst fell 4144 -> 1200 and never recovered, because engine
      // culling means nothing redraws those objects. Bound the set with
      // maxRecords instead and let the age-rung LADDER below do it: that policy
      // is demand-driven, evicts least-recently-seen first, and stops the moment
      // it is under the cap, so a cohort drains gradually instead of falling off
      // a cliff.
      if (!erase && keepFrames != 0u
          && it->second.frameLastSeen != kInvalidFrameIndex
          && frame > it->second.frameLastSeen
          && (frame - it->second.frameLastSeen) > keepFrames) {
        erase = true;
      }

      if (erase) {
        it = eraseRecord(it);
      } else {
        ++it;
      }
    }

    // Pass 2: down to the ceiling, on the AGE-RUNG LADDER.
    //
    // SAME POLICY AS [Perf.SplitXf]'s evict{} and the [Perf.PushInst] age
    // sweep, copied rather than reinvented -- this tree has already worked out
    // what the alternatives cost:
    //
    //   a flat clear      destroys the long-lived entries that were about to
    //                     pay off along with the churn; the eviction policy
    //                     itself becomes the second-order loss.
    //   a std::sort LRU   O(n log n) per frame on the RT path, to produce an
    //                     ordering that age already gives for free.
    //   one fixed age     CANNOT FIRE at a high fill rate: by the time the cap
    //                     is reached the oldest entry is younger than the bound
    //                     and the test matches nothing. That is exactly how the
    //                     first split-transform sweep freed zero for weeks
    //                     while reading as a working policy.
    //
    // So ASK rather than assume: walk the ladder and stop at the first bound
    // that gets under the cap, keeping as much history as the cap can afford.
    // frameLastSeen is stamped on every build and every touch, so a record
    // serving each frame is permanently age 0-1 and survives every rung, while
    // a key minted once and abandoned ages without bound. Any rung separates
    // those two populations; the ladder only decides how much of the
    // recently-but-not-currently-used middle survives -- and that middle is the
    // culled-then-visible object this whole feature exists for.
    //
    // AND THE CEILING BEING HIT AT ALL IS THE FINDING. In a stationary scene it
    // means the KEY is churning (trap 3), not that the scene is large. Read
    // [ResidentGate] newKeys before touching maxRecords.
    // AND THE SWEEP IS BOUNDED BY THE OVERAGE, NOT BY THE RUNG. The rung says
    // WHICH records may go; the cap says HOW MANY. Without the size test in the
    // inner loop the first rung that fires removes EVERY record past it,
    // however far under the cap that lands -- and the paragraph above, which
    // claims the ladder "stops the moment it is under" and "cannot produce a
    // cliff", described that intent rather than the code.
    //
    // AN EVICTION HERE DESTROYS GEOMETRY, which is what makes the overshoot a
    // defect rather than a cache inefficiency. detachRecord() zeroes
    // m_residentKey, holdsInstance() then refuses, and with engine culling on
    // nothing redraws an off-screen object to rebuild the record -- so the
    // instances starve on numFramesToKeepInstances and do not come back.
    //
    // MEASURED, 2026-08-24, cap 12000:
    //   f=8214  records=12000  invalidated=0  evicted=0     liveInst=14057
    //   f=8216  [ReapJoin] removed=12265 starved=12265      liveInst=1790
    //   f=8224  records=5920   invalidated=0  evicted=6133  liveInst=1787
    // The store crossed the cap by about one record and lost 6,133, taking 87%
    // of the resident scene with it, permanently. invalidated=0 across the
    // window is what fixes the direction: the records went first and the
    // instances starved after, not the reverse.
    if (maxRecords != 0u && m_records.size() > maxRecords) {
      static constexpr uint32_t kAgeRungs[] = { 300u, 60u, 8u, 2u };
      for (uint32_t r = 0; r < std::size(kAgeRungs) && m_records.size() > maxRecords; ++r) {
        const uint32_t maxAge = kAgeRungs[r];
        for (auto it = m_records.begin();
             it != m_records.end() && m_records.size() > maxRecords; ) {
          if (it->second.frameLastSeen != kInvalidFrameIndex
              && frame > it->second.frameLastSeen
              && (frame - it->second.frameLastSeen) > maxAge) {
            it = eraseRecord(it);
          } else {
            ++it;
          }
        }
      }

      // Still over after the tightest rung means the cap's worth of records
      // were ALL touched within 2 frames -- a working set that genuinely
      // exceeds the cap rather than churn. A wipe is then the honest answer:
      // silently keeping an unbounded map would trade a frame-time bug for a
      // memory one. It does NOT cost "one frame of rebuilding", which is what
      // this said before the measurement above: only the records whose draws
      // arrive get rebuilt, and the off-screen set has no draw to rebuild it.
      // A wipe is the cliff at full width, so raise maxRecords rather than
      // letting it fire. m_stats.wiped reading
      // non-zero means maxRecords is too small for the scene, which is a
      // DIFFERENT finding from key churn and wants the opposite response.
      if (m_records.size() > maxRecords) {
        for (auto it = m_records.begin(); it != m_records.end(); ++it) {
          detachRecord(it->first, it->second);
        }
        m_stats.evicted += static_cast<uint32_t>(m_records.size());
        m_records.clear();
        m_handleKeys.clear();
        m_stats.wiped += 1;
        // NOT TOMBSTONED, and wiped= is what says so. A wipe erases the whole
        // store at once, so tombstoning it would mint one entry per record and
        // then answer "erased" for every key in the scene for the next few
        // frames -- a diagnostic loud enough to drown the finding it exists to
        // report. Read wiped= alongside failLostNever instead: a non-zero wipe
        // is the reason for the burst that follows it.
      }
    }

    // THE FALSIFIER for the queued sweep -- see Stats::invalidLeft. Every queued
    // key has just been processed, so no invalid record may remain. A full walk,
    // so it runs at the log cadence rather than every frame.
    if (RtxOptions::ResidentScene::logStats() && (frame % 300u) == 0u) {
      uint32_t left = 0u;
      for (const auto& kv : m_records) {
        if (!kv.second.valid) {
          ++left;
        }
      }
      m_stats.invalidLeft = left;
    }
  }

  void ResidentScene::recordTombstone(uint64_t key, uint32_t frame, bool skipUnsafe) {
    // Bounded for the same reason the buffer-death queue is: this fills fastest
    // in exactly the churning scene where it would hurt most, and dropping a
    // tombstone only costs the diagnostic its precision -- a dropped entry reads
    // as failLostNever, which is the conservative direction because it reports
    // the more serious of the two findings rather than the excusable one.
    if (m_tombstones.size() < 131072u) {
      m_tombstones[key] = Tombstone { frame, skipUnsafe };
    }
  }

  void ResidentScene::clear() {
    for (auto& [k, rec] : m_records) {
      detachRecord(k, rec);
    }
    assert(m_instanceRecords.empty());
    m_records.clear();
    m_tombstones.clear();
    m_invalidKeys.clear();
    m_handleKeys.clear();
  }

}
