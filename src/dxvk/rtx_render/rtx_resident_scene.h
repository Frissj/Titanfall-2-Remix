#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
#include <unordered_map>
#include <unordered_set>

#include "rtx_constants.h"
#include "../util/util_matrix.h"

namespace dxvk {

  class RtInstance;

  // Bumped by SceneManager::clear(), which is the tree's existing "the scene
  // this was all built from is gone" event -- a level change reaches it through
  // the camera-cut delayed clear, and a replacement reload reaches it directly.
  //
  // IT EXISTS FOR THE SEED PASS, and the seed pass is the reason residency is
  // invariant rather than view-history dependent. Residency can only ever hold
  // objects that were drawn at least once, so left alone the resident set is
  // "everything the player happened to look at" -- which grows under a
  // pitch-and-yaw sweep instead of staying flat, and fails the plan's own
  // acceptance gate. Seeding replaces that with one bounded unculled burst at
  // load, and this counter is how the frame thread learns a burst is due.
  //
  // An epoch rather than a flag: the frame thread compares against the value it
  // last acted on, so a clear that happens while it is not looking cannot be
  // missed, and two clears in quick succession arm the seed exactly once.
  extern std::atomic<uint32_t> g_sceneEpoch;

  // THE DEATH SIGNAL, and it is load-bearing rather than tidy.
  //
  // A resident instance is exempt from lifetime expiry: that is the entire
  // feature, and it is correct for world geometry and static props, which cannot
  // cease to exist while the level is loaded. It is WRONG for anything that can
  // be destroyed. Without a death signal a killed entity's geometry would stay
  // in the ray-traced scene, casting shadows and appearing in reflections, until
  // its record happened to be evicted -- a ghost, with nothing in the log to say
  // so, which is the worst shape of bug this feature could produce.
  //
  // The engine freeing an object's vertex or index buffer IS that object ceasing
  // to exist, and unlike anything else about the object's fate, DXVK observes it
  // directly: the D3D11Buffer is refcounted and its destructor runs. So this is
  // reported from ~D3D11Buffer, batched, and drained once per frame by
  // ResidentScene::onFrameEnd, which invalidates every record built from that
  // buffer. Their instances then retire on the ordinary lifetime clause.
  //
  // CALLED FROM A DESTRUCTOR, so it must be safe during process teardown and
  // must cost nothing when residency has never been armed -- see the body.
  void noteResidentSourceBufferDestroyed(uint64_t bufferPtr);

  // ==========================================================================
  // EXISTENCE AUTHORITY vs VISIBILITY OBSERVATION.
  // ARCHITECTURE_OVERHAUL.md sec 3.1, invariant I9, build-order slice 5b.
  //
  // THE HAZARD, AND IT IS THE ONE THAT CAN EMPTY THE SCENE.
  //
  // RESIDENT_SCENE_PLAN sec 7.3 measured sub_1801A8350's return as POST-CULL:
  // Gate 1, the view-direction-dependent leaf-frustum test, runs inside it, so
  // its output list is what survived culling. Section 7.5 slice D then
  // specifies that onFrameEnd "touches every record whose handle is listed,
  // draw or no draw, and ABSENT HANDLES INVALIDATE".
  //
  // Those two sentences in the same document are a scene-emptying bug. Wire
  // slice D to a post-cull list and every off-screen object is retired every
  // frame -- residency inverted into a faster version of the exact starvation
  // it was built to fix.
  //
  // AND IT WOULD NOT LOOK LIKE ONE. The drain happens through the RETIREMENT
  // path rather than the reap path, so [ReapJoin] starved= -- the plan's own
  // headline acceptance gate -- would read IMPROVED while the scene emptied.
  // A bug that makes its own detector read better is why this is a type and
  // not a comment.
  //
  // WHY A VERIFICATION STEP IS NOT SUFFICIENT. "We confirmed the list is
  // pre-cull" is a fact about one capture, on one map, at one position.
  // RESIDENT_SCENE_PLAN sec 0.0 already names a sixth cull with no flag at all
  // -- sub_1802EAD60's position-keyed area order list, 30 of 179 areas -- which
  // no configuration defeats and whose behaviour is not uniform across maps. A
  // discipline that has to be re-established per map is a discipline that will
  // be skipped once.
  //
  // SO THE DISTINCTION IS CARRIED BY THE TYPE:
  //
  //   ExistenceSource    may assert ALIVE   may assert DEAD    proven pre-cull
  //   VisibilitySource   may assert VISIBLE MAY NEVER say DEAD everything else
  //
  // invalidateAbsent() takes an ExistenceSource and nothing else, and
  // ExistenceSource has no public constructor. A post-cull list therefore
  // cannot reach the retirement path -- not "must not", CANNOT. This is the
  // sec 2.1 lesson applied again: find the place where the question answers
  // itself rather than writing a rule somebody has to remember.
  //
  // DO NOT DISCARD A POST-CULL SOURCE -- TYPE IT AND USE IT. A VisibilitySource
  // is the engine's own visibility answer, which is strictly better information
  // than sceneCull's frustum-and-light-influence test (sec 1.4: culled=0,
  // because lightAllKeep covers all 1298 off-screen instances). It is worth
  // having as a culling input. It is just not allowed to kill anything.
  // ==========================================================================
  class EnumerationSource {
  public:
    const char* name() const { return m_name; }

    // Start a frame's list. The previous frame's contents are dropped -- a
    // union across frames would make "absent" unreachable, which is the one
    // question the list exists to answer.
    void beginFrame(uint32_t frame);

    // The engine named this handle this frame.
    void note(uint64_t handle);

    // Close the frame's list: sort and dedupe so listed() is a binary search.
    void endFrame();

    bool listed(uint64_t handle) const;
    uint32_t listedCount() const { return static_cast<uint32_t>(m_listed.size()); }
    uint32_t frame() const { return m_frame; }

  protected:
    explicit EnumerationSource(const char* name) : m_name(name) { }

    const char* m_name = "";
    uint32_t m_frame = kInvalidFrameIndex;
    // NV-DXVK [perf] 2026-09-12: a flat vector, reused frame to frame. It was an
    // unordered_set rebuilt every frame -- one node freed and one allocated per
    // listed handle -- and [Perf.GcInst] billed RenderableEnum::update at
    // enum=1164-1244 us/frame for 1055 handles, the largest leaf of the CS gc.
    std::vector<uint64_t> m_listed;
    bool m_sorted = true;
  };

  // Post-cull, or pre-cull but unproven. Constructible by anyone, because the
  // safe classification must be the easy one.
  class VisibilitySource final : public EnumerationSource {
  public:
    explicit VisibilitySource(const char* name) : EnumerationSource(name) { }
  };

  // Proven pre-cull. The ONLY type invalidateAbsent() accepts.
  //
  // No public constructor and no conversion from VisibilitySource. The only way
  // to obtain one is promoteToExistenceSource(), which will not hand one back
  // until the flatness evidence has actually been collected -- so "we believe
  // this list is pre-cull" cannot be expressed in code, only "this list has
  // been measured flat for N frames".
  class ExistenceSource final : public EnumerationSource {
  public:
    ExistenceSource(const ExistenceSource&) = delete;
    ExistenceSource& operator=(const ExistenceSource&) = delete;

  private:
    explicit ExistenceSource(const char* name) : EnumerationSource(name) { }
    friend class ExistenceSourcePromotion;
  };

  // THE PROMOTION GATE, and it is the one slice B already has: listed= FLAT
  // across a fixed-position pitch-and-yaw sweep.
  //
  // A fixed camera position means the true object population cannot change, so
  // any movement in listedCount() is culling leaking into the list. Flat across
  // the sweep is therefore direct evidence the list is pre-cull; anything else
  // is direct evidence it is not. Until it passes ON THE MAP UNDER TEST the
  // source stays a VisibilitySource and residency keeps whatever liveness it
  // had.
  class ExistenceSourcePromotion {
  public:
    // Frames of unchanging listedCount required before promotion. Long enough
    // that a sweep genuinely covers pitch and yaw rather than a pause in the
    // middle of one.
    static constexpr uint32_t kRequiredFlatFrames = 600u;

    // Feed one frame's count while the camera sweeps from a FIXED POSITION.
    // Moving the camera invalidates the evidence, which is why this is fed by
    // the sweep harness rather than by the enumeration hook itself.
    void observe(uint32_t listedCount);

    bool flat() const { return m_flatFrames >= kRequiredFlatFrames; }
    uint32_t flatFrames() const { return m_flatFrames; }
    uint32_t breaks() const { return m_breaks; }

    // Hands back an ExistenceSource ONLY once flat() holds. Returns nullptr
    // otherwise, and a caller that does not check gets no source rather than an
    // unproven one.
    std::unique_ptr<ExistenceSource> promote(const char* name) const;

    void reset();

  private:
    uint32_t m_lastCount = ~0u;
    uint32_t m_flatFrames = 0u;
    uint32_t m_breaks = 0u;
  };

  // ==========================================================================
  // THE RESIDENT SCENE -- RT-SIDE HALF. See RESIDENT_SCENE_PLAN.md.
  //
  // WHAT THIS IS FOR. With engine culling back on (rtx.cullOff.enable=False) a
  // draw stops arriving for anything off-screen, and garbageCollection reaps on
  //     m_frameLastUpdated + instanceKeepN <= currentFrame
  // and nothing else -- so one missed frame retires the instance and the
  // geometry leaves the RT scene entirely, taking its shadow, its reflection
  // and its indirect contribution with it. Measurable today as
  // [ReapJoin] respawn=0 starved=1..22/frame, which is this file's own
  // definition of "the geometry received fewer draws than it had instances".
  //
  // Because reaping reads ONLY that frame id, "keep alive without reprocessing"
  // is expressible as a bulk frame-id stamp rather than a redesign of GC.
  //
  // NOT ANTI-CULLING. Nothing here reads or writes rtx.antiCulling.*,
  // AntiCulling::isObjectAntiCullingEnabled, or
  // InstanceCategories::IgnoreAntiCulling. The IgnoreAntiCulling long-keep
  // clause in garbageCollection is untouched; residency adds its own clause
  // beside it, keyed on m_residentKey.
  //
  // WHY TWO MAPS, ONE PER THREAD, AND NO LOCK. The decision ("is this draw
  // unchanged?") and the action ("keep its instances alive") happen on
  // different threads and need different data:
  //
  //   frame thread   D3D11Rtx::m_residentGate      key -> { folds, frameLastSeen }
  //                  Sees every draw. Owns the PREDICTION -- is this draw asking
  //                  for anything different from last frame. Never touches an
  //                  RtInstance: instances are CS/RT-owned and reading one from
  //                  the frame thread is the getImageHash / s_zigGunInstance race
  //                  class all over again.
  //
  //   RT / CS side   ResidentScene (this file)     key -> { instances, valid }
  //                  Owns the RtInstance* list, the stamp, and the DECISION.
  //                  A prediction is acted on only if a valid record is actually
  //                  found here, which is why a draw that commits for a side
  //                  effect and resolves to no instance can never be skipped.
  //
  // The two are joined only by a uint64 key travelling on the DrawCallState
  // through the existing EmitCs stream, so neither map is ever touched by two
  // threads and there is nothing to lock. The one piece of state that IS shared
  // across threads is the buffer-death queue behind
  // noteResidentSourceBufferDestroyed, which carries its own lock because it is
  // written from whichever thread happens to release a D3D11 buffer.
  //
  // Records cache raw RtInstance* across frames. One instance can occur in
  // several records, so its single m_residentKey cannot track their lifetime.
  // m_instanceRecords indexes every reference; removeInstance invalidates all
  // referring records before deleting the instance, without scanning the store.
  //
  // INVALIDATE THE WHOLE RECORD, NEVER ONE ELEMENT. The list is only meaningful
  // as the complete output of one resolution pass; a list with a hole in it
  // would stamp some of an object's instances and silently let the rest retire.
  // Cheap to rebuild, impossible to half-trust.
  // ==========================================================================
  class ResidentScene {
  public:
    struct Record {
      // The generation fold this record was last BUILT against. The frame
      // thread holds its own copy for the gate; this one exists so a rebuild
      // can be distinguished from a touch when reading the stats.
      uint64_t srcGenHash = 0ull;
      FrameStamp frameLastSeen;
      uint32_t frameLastBuilt = kInvalidFrameIndex;
      // Cleared by invalidateFor() / BLAS teardown. An invalid record is kept
      // (not erased) until the LRU takes it, so the frame thread's index and
      // this map cannot disagree about whether a key exists.
      bool valid = false;
      // THE CAMERA SET THE INSTANCES CARRIED WHEN THE RECORD WAS BUILT.
      //
      // setFrameLastUpdated() CLEARS m_seenCameraTypes on the first stamp of a
      // frame (trap 1), so the touch has to put it back or portal and view-model
      // logic silently loses the instance. The frame thread cannot supply it:
      // the camera is classified on the CS side from the DrawCallState, and the
      // gate deliberately runs before any of that exists. So the record carries
      // it, captured off the instances themselves at build time.
      //
      // Replaying the last known set is not an approximation of a better answer
      // -- it is the only answer there is. A draw that did not arrive cannot say
      // which camera it would have been classified under, and the instance is
      // being kept exactly as it last was.
      uint32_t cameraMask = 0u;
      // The engine buffers this record's draw was made of, as raw addresses
      // rather than references -- see noteResidentSourceBufferDestroyed. Holding
      // a reference would keep the very object alive whose death is the signal.
      // Both are kept because either one dying means the object is gone.
      uint64_t srcVertexBuffer = 0ull;
      uint64_t srcIndexBuffer = 0ull;
      // NOT EVERY DRAW IS SKIPPABLE, AND THE RECORD IS WHERE THAT IS DECIDED.
      //
      // The gate proves a draw is asking for the same GEOMETRY, TRANSFORM and
      // MATERIAL as last frame. That is not the same as proving the draw has
      // nothing else to do. Three things this tree rebuilds from scratch every
      // frame are attached to the instance rather than to any of those three,
      // so an instance carrying one of them must go down the full path however
      // unchanged its inputs are:
      //
      //   billboards   createBillboards / createBeams append into a per-frame
      //                vector that is cleared each frame, so a skipped particle
      //                or beam simply is not drawn.
      //   ray portals  processRayPortalData registers the portal each frame.
      //   decals       decalSortOrder is a per-frame counter that approximates
      //                draw order on the GPU; a stale one misorders the decal.
      //
      // A FOURTH WAS ADDED BY MEASUREMENT, and it is excluded for a different
      // reason than the three above:
      //
      //   blending on  a translucent surface's appearance is a function of the
      //                scene BEHIND it, and residency retains only the sparse
      //                subset of the scene that was actually drawn. Held
      //                translucent geometry therefore composites against
      //                whatever survived rather than against the scene it was
      //                authored over. Nothing is rebuilt per frame here -- the
      //                dependency is on the rest of the frame, which a record
      //                cannot hold by definition.
      //
      // Measured off the instances at build time rather than guessed from the
      // draw, and stored so the touch can refuse in O(1). This is the plan's own
      // Transient class, derived from what the instances turned out to be
      // instead of declared from what a shader looks like -- and the fourth
      // entry is what that design was FOR: it arrived as a visual bug, was named
      // by [HeldRaw] dumping properties rather than by a shader allowlist, and
      // cost one clause.
      bool skipUnsafe = false;
      // NV-DXVK slice 7: WHICH clauses set skipUnsafe, as UnsafeWhy bits.
      // Diagnostic only -- [ChangedSet] bills serve refusals to them, because
      // the clauses answer two different questions (may it be HELD without a
      // draw, may it be SERVED with one) and a flag cannot say which applies.
      uint8_t unsafeWhy = 0u;
      // DIAGNOSTIC BASELINE for [HeldRaw], captured off the first instance's
      // geometry at build time.
      //
      // The question they answer cannot be answered without a baseline: a held
      // instance keeps pointing at its BLAS, but nothing here proves the BLAS's
      // vertex CONTENT is still the content the record was built against. If
      // the geometry is regenerated each frame -- skinning being the obvious
      // case, since a skinned mesh's positions are produced per draw -- then a
      // held instance with no draw renders whatever was last written into that
      // buffer, which need not be its own mesh.
      //
      // builtBoneHash non-zero identifies the skinned case directly;
      // builtPosHash compared against the live hash catches any other producer
      // of the same failure without having to name it first.
      uint64_t builtPosHash = 0ull;
      uint64_t builtBoneHash = 0ull;
      // NV-DXVK slice 7: the transform INPUT the instances were last written
      // from -- XXH64 of the draw's final objectToWorld and, for a fanout, its
      // placement bytes (SceneManager's residentXformHash). A serve requires the
      // arriving draw to carry the same value; a served frame does not rebuild,
      // so by induction the instances always hold the current transform. See
      // judge().
      uint64_t builtXformHash = 0ull;
      // WHICH BlasEntry the baseline above was taken from. The content check is
      // only meaningful against that same entry: a record whose instances span
      // several BLASes would otherwise have one instance's hash validating all
      // of them, which passes every instance except the one it was measured on.
      // Held as a raw address for comparison only and never dereferenced.
      const void* builtBlas = nullptr;
      // NV-DXVK [ExistenceSource] slice 5b: the engine handle this record's
      // object was enumerated under, or 0 when none is known.
      //
      // 0 IS NOT "DEAD" AND MUST NEVER BE TREATED AS IT. Until sec 7 slice B
      // lands there is no handle producer at all, so every record carries 0 --
      // and invalidateAbsent() therefore skips every record, which is exactly
      // the right behaviour for a scene nothing can vouch for. A record with no
      // handle is OUTSIDE the enumeration's authority, which is a different
      // statement from being absent from its list.
      uint64_t engineHandle = 0ull;
      std::vector<RtInstance*> instances;
    };

    ResidentScene() = default;

    // -- record store, RT side only ------------------------------------------

    Record* find(uint64_t key);
    const Record* find(uint64_t key) const;

    // Replaces the record's instance list wholesale and stamps the back-pointer
    // on every instance in it. Called after a full-path draw resolves.
    //
    // Takes a const reference and copies into the record's existing vector
    // rather than taking ownership of a fresh one: this runs per full-path draw
    // (~538/frame today, and every draw while verify is on), and assigning into
    // the record reuses its capacity instead of allocating each time.
    //
    // engineHandle (slice 2): the registry-listed renderable the draw belongs
    // to, or 0. A non-zero handle is recorded and gives invalidateAbsent()
    // authority over the record; a 0 build leaves an existing handle in place --
    // a draw the latch missed does not revoke an identity another draw proved.
    void build(uint64_t key,
               uint64_t srcGenHash,
               uint64_t srcVertexBuffer,
               uint64_t srcIndexBuffer,
               uint32_t frame,
               const std::vector<RtInstance*>& instances,
               uint64_t engineHandle,
               uint64_t xformHash);

    // NV-DXVK slice 7: THE SERVE VERDICT. One rule, judge(), behind both the
    // stamping touch() and the const probe(), so the flush-side pre-pass
    // (SceneManager::processDeferredDrawBatch) and the CS skip can never
    // disagree about which draws are unchanged.
    //
    // The flush side may read and stamp the store because the caller drained
    // CS before the pre-pass runs -- the same strict alternation that lets the
    // pre-pass stamp BlasEntry::frameLastTouched.
    enum class ServeVerdict : uint8_t {
      kServable = 0,
      kServablePose, // bone-only unsafe, released by the pose test in judge()
      kUnknown,      // no record under this key
      kInvalid,      // invalidated or emptied -- an instance it named died
      kUnsafe,       // skipUnsafe: billboards, ray portals, decals, blending,
                     // or bone-driven with a pose the geometry does not hold
      kOmmPending,   // an instance still owes the OMM handler work; see judge()
      kClaimed,      // an instance's BlasEntry was already taken this frame
      kEffectLight,  // the material converts to a light -- a per-frame product
                     // (decided by SceneManager, which has the draw)
      kMoved,        // the draw's final objectToWorld is not the instance's
      kPendingBake,  // an entry is mid FIX-B recovery (pendingSrcBake)
      kCount
    };
    static bool served(ServeVerdict v) {
      return v == ServeVerdict::kServable || v == ServeVerdict::kServablePose;
    }

    // THE TOUCH. Keep-alive without reprocessing: stamps frameLastUpdated on
    // every instance in the record, replays the camera set the build captured,
    // re-syncs transform history, and stamps the geometry entry each instance
    // is linked to. Anything but served() means the caller MUST fall back to
    // the full path -- a failed touch that is treated as a success is a silent
    // retirement.
    //
    // What the arriving draw brings to the serve decision -- see judge().
    struct ServeDraw {
      uint64_t boneHash = 0ull;       // SkinningData::boneHash, 0 if none (pose test)
      const Matrix4* o2w = nullptr;   // the draw's FINAL objectToWorld
      const std::vector<Matrix4>* placements = nullptr;  // instancesToObject, or
                                      // nullptr when the draw has no placement list
      uint64_t xformHash = 0ull;      // final objectToWorld + placement bytes,
                                      // compared with Record::builtXformHash
    };
    ServeVerdict touch(uint64_t key, uint32_t frame, const ServeDraw& draw);
    ServeVerdict probe(uint64_t key, uint32_t frame, const ServeDraw& draw) const;

    // NV-DXVK: WHAT THE ENGINE LISTS STAYS WITHOUT BEING SHOWN AGAIN. A held record's instances and geometry count as
    // touched in every frame (FrameStamp) until it is released. Hold only what touch() has just served: that call leaves
    // the camera set and the transform history the way a still object needs them.
    // The owner releases it when the engine changes it, and it is released here when one of its instances dies or its
    // micromap arrives. Every key released goes to takeLost(): the owner then submits the object again if it still wants it.
    bool hold(uint64_t key);
    void release(uint64_t key);
    std::vector<uint64_t> takeLost() { return std::exchange(m_lost, {}); }
    const std::unordered_set<uint64_t>& held() const { return m_held; }

    // The record key that last BUILT with this instance (RtInstance::
    // m_residentKey). Diagnostic: an instance whose owner is not the record
    // being judged has a second writer.
    static uint64_t ownerKey(const RtInstance* instance);

    // NV-DXVK slice 7: THE SERVE AUDIT -- the output test the verify was
    // missing.
    //
    // score() asks whether the record names the instances the full path
    // produced. It cannot ask whether serving would have left those instances
    // AS the full path leaves them, and the gate's tests do not cover every
    // field the full path writes: the texture transform and clip plane come
    // straight off the draw, the material index comes through the instance
    // event, and the geometry decision can re-bake. So under verify the
    // pre-pass takes this snapshot before the shard runs and again after it;
    // any field that moved is a draw serving would have got wrong.
    //
    // Hashes per field over the record's instances, in record order.
    struct ServeAudit {
      uint64_t o2w  = 0ull;   // surface.objectToWorld
      uint64_t tex  = 0ull;   // surface.textureTransform
      uint64_t clip = 0ull;   // isClipPlaneEnabled + clipPlane
      uint64_t mat  = 0ull;   // surfaceMaterialIndex
      uint64_t geo  = 0ull;   // BlasEntry*, position hash, lastBoneHash
      uint32_t n    = 0u;     // instances hashed; 0 = no valid record
    };
    ServeAudit audit(uint64_t key) const;

    // The skipUnsafe split. The bone clause is split by skinning SHAPE, since
    // builtBoneHash is non-zero for any draw with a palette (numBones > 0):
    //   BonePv0      palette present, numBonesPerVertex == 0 -- no per-vertex
    //                weights, so nothing regenerates positions per draw
    //   BoneRigid    one bone in use -- a rigid transform of the whole mesh
    //   BoneSkinned  several bones with per-vertex weights -- real skinning
    //   GpuBones     the bone base is a GPU buffer (boneBaseBuffer): skinned
    //                every frame from bones the CPU cannot read, so boneHash is
    //                0, the bone clause never fires, and nothing can prove the
    //                pose -- computeGeometryCacheState forces kUpdateBVH for it
    //                every frame. Unsafe to hold AND to serve; not in BoneAny, so
    //                the pose test never releases it.
    enum UnsafeWhy : uint8_t {
      kWhyBillboard   = 1u << 0,
      kWhyPortal      = 1u << 1,
      kWhyDecal       = 1u << 2,
      kWhyBlend       = 1u << 3,
      kWhyBonePv0     = 1u << 4,
      kWhyBoneRigid   = 1u << 5,
      kWhyBoneSkinned = 1u << 6,
      kWhyGpuBones    = 1u << 7,
    };
    static constexpr uint8_t kWhyBoneAny = kWhyBonePv0 | kWhyBoneRigid | kWhyBoneSkinned;
    // 0 for an unknown key.
    uint8_t unsafeWhy(uint64_t key) const;

    // VERIFY SCORING. Answers the only question that matters while verify is on:
    // if the gate had skipped this draw, would the record it served have named
    // the instances the full path actually produced? Returns true when they
    // agree. A disagreement is a FAIL -- the touch would have kept the wrong
    // instances alive and let the right ones retire, which is the "resident but
    // not refreshed" failure with nothing else to catch it.
    bool score(uint64_t key, const std::vector<RtInstance*>& produced, uint32_t ordinal);

    // Is this instance currently held resident? O(1).
    //
    // THE GEOMETRY HAS TO OUTLIVE THE INSTANCE, and this is what lets the BLAS
    // garbage collector ask. rtx.numFramesToKeepBLAS is 1, so a BlasEntry is
    // destroyed the frame after its last draw -- and onSceneObjectDestroyed
    // marks every linked instance for collection, which residency's keep clause
    // deliberately does NOT override (an instance must not outlive its
    // geometry). Without this, an off-screen object would have its instances
    // faithfully exempted from lifetime expiry and then reaped anyway one frame
    // later, through the geometry, and residency would do nothing at all for the
    // case it exists for.
    bool holdsInstance(const RtInstance* instance) const;

    // Visits all records referring to this instance -- see the class comment.
    void invalidateFor(const RtInstance* instance);

    // NV-DXVK [ExistenceSource] slice 5b: RETIRE WHAT THE ENGINE NO LONGER
    // LISTS -- RESIDENT_SCENE_PLAN sec 7.5 slice D, with sec 3.1's type on it.
    //
    // Takes an ExistenceSource BY TYPE, not by convention. That is the entire
    // point of the parameter: a VisibilitySource will not convert, so the
    // scene-emptying wiring sec 3.1 describes DOES NOT COMPILE. If you are
    // holding a VisibilitySource and want to call this, the answer is not a
    // cast -- it is to run the fixed-position pitch-and-yaw sweep and promote
    // it through ExistenceSourcePromotion.
    //
    // Records with engineHandle == 0 are SKIPPED, not invalidated -- see the
    // field. That makes this a no-op today, which is correct: there is no
    // handle producer until sec 7 slice B, and a source that cannot identify a
    // record has no authority to retire it.
    //
    // Returns how many records were invalidated.
    uint32_t invalidateAbsent(const ExistenceSource& source, uint32_t frame);

    // Erases invalidated records, then evicts down to rtx.residentScene.maxRecords
    // on the age-rung ladder (the [Perf.SplitXf] evict{} policy -- see the body
    // for why a single fixed age bound cannot fire and a sort-LRU is wasted work).
    // Call once per frame from the RT side.
    void onFrameEnd(uint32_t frame);

    void clear();

    // -- stats ----------------------------------------------------------------

    struct Stats {
      uint32_t live       = 0;
      uint32_t built      = 0;   // full-path resolutions that (re)built a record
      uint32_t touched    = 0;   // gate hits that stamped without reprocessing
      uint32_t touchMiss  = 0;   // touch() returned false -- fell back to full path
      // The split that makes touchMiss readable -- see ResidentScene::touch.
      // unknown is ordinary and self-correcting, and also covers the draws that
      // have no record by design; invalid means a record's instance died and is
      // the one the acceptance gate is about.
      uint32_t touchMissUnknown = 0;
      uint32_t touchMissInvalid = 0;
      // Refused because the record's instances carry per-frame work the gate
      // cannot speak for -- billboards, ray portals or decals. Not a defect and
      // not self-correcting either: it is a permanent property of those draws.
      uint32_t touchMissUnsafe = 0;
      // Refused because an instance in the record still owes the OMM handler
      // work: created this frame, or a numTexelsPerMicroTriangle calculation
      // pending. Self-correcting -- the full path delivers the event, the
      // calculation completes, and the record serves once the flag clears.
      uint32_t touchMissOmm = 0;
      // Refused because an instance's BlasEntry was already taken this frame by
      // another draw, which may have re-baked it. See judge().
      uint32_t touchMissClaimed = 0;
      // Refused because the draw would move the instance (judge's transform
      // test), or because an entry is mid FIX-B recovery bake.
      uint32_t touchMissMoved = 0;
      uint32_t touchMissPending = 0;
      // Of touched: served through the pose test (bone-only records).
      uint32_t touchedPose = 0;
      uint32_t invalidated = 0;
      uint32_t invalidatedOtherKey = 0; // Records the single back-pointer missed.
      uint32_t evicted    = 0;
      // CUMULATIVE across the session and deliberately NOT reset with the rest:
      // a wipe that happens and then reads 0 by the time the line comes out is
      // how an eviction policy hides. Non-zero = maxRecords too small for the
      // scene, which is the OPPOSITE finding from key churn.
      uint32_t wiped      = 0;
      uint32_t instancesStamped = 0;
      // VERIFY TALLIES. predicted counts draws the frame-thread gate said it
      // could have skipped; fail counts those where the record disagreed with
      // what the full path actually resolved.
      //
      // THE ARMING GATE IS fail - failNoRecEmpty - failLostErased, NOT fail,
      // AND THE DIFFERENCE IS NOT A TOLERANCE. A draw that resolves to no
      // instance is never filed:
      // processDrawCallState skips build() on an empty list, deliberately,
      // because a record serving an empty touch reads as a hit and does nothing.
      // The inputs of such a draw are perfectly stable, so the gate predicts a
      // hit on it every frame and score() finds no record every frame. That
      // population -- the sky pass, the fog registration, the terrain bake --
      // contributes a fixed non-zero FAIL for as long as the level is loaded,
      // and no change to the key, the folds or the record store can move it.
      // Reading the unsplit total as the arming gate means waiting for a zero
      // that cannot arrive.
      //
      // So the four causes are counted apart, because they want four different
      // responses:
      //
      //   failNoRecEmpty  no record, and the full path produced no instances
      //                   either -- the side-effect class. BENIGN AND
      //                   PERMANENT: the live path already handles it, since
      //                   touch() finds nothing and the draw commits in full.
      //                   Expected steady and non-zero.
      //   failNoRecLost   no record, but the full path DID produce instances.
      //                   A record was filed and went away between the two
      //                   frames. Read evicted=, wiped= and invalidated= on the
      //                   same line first: if those are moving, the eviction
      //                   policy is the story rather than the key.
      //   failSize        a record was there and named a DIFFERENT NUMBER of
      //                   instances than the draw just produced. This is the
      //                   occurrence ordinal sliding when engine culling removes
      //                   one copy of a multi-copy identity (trap 2).
      //   failMember      same count, different instances, position for
      //                   position. The strictest failure, and the one the
      //                   ordinal exists to prevent.
      //
      // failLostNever, failSize and failMember are the disagreements the live
      // scene-side check cannot explain as a known fallback. Those must reach
      // zero across a full pitch-and-yaw sweep before verify goes off.
      uint32_t predicted  = 0;
      uint32_t fail       = 0;
      uint32_t failNoRecEmpty = 0;
      uint32_t failNoRecLost  = 0;
      uint32_t failSize       = 0;
      uint32_t failMember     = 0;
      // The two second-level splits, each answering a question its parent count
      // cannot -- see the bodies in score() for what each one implies.
      //
      // failLostErased is the one to read sceptically: it is the count of
      // records that were filed and then erased. The unsafe subset was
      // deliberately excluded from retention and cannot be a resident lifetime
      // failure; a safe erased record is the population that needs explaining.
      uint32_t failLostErased = 0;
      // Subset of failLostErased whose last record was deliberately excluded
      // from both hold and skip. These are ordinary unsafe-instance retirement,
      // not resident lifetime loss.
      uint32_t failLostErasedUnsafe = 0;
      uint32_t failLostNever  = 0;
      // AND THE SPLIT THAT DECIDES WHETHER failSize IS A FAILURE AT ALL.
      //
      // The paragraph above says failSize + failMember "would have kept the
      // wrong objects alive AND let the right ones retire". Those are two
      // different errors and failSize does not separate them, but the sign of
      // the count difference does, and touch() is what makes the sign mean
      // something: it stamps every instance the RECORD names.
      //
      //   failSizeOver   the record names MORE than the draw produced, so the
      //                  extra instances get stamped and survive a frame no
      //                  draw touched them. That is the FEATURE, stated in
      //                  rtx.residentScene.enable's own description, not a
      //                  defect -- unless the record belongs to another object,
      //                  which ord= and shared= are what rule out.
      //   failSizeUnder  the record names FEWER, so instances the draw DID
      //                  resolve to are never stamped -- and a gate hit skips
      //                  the full path, so nothing else stamps them either.
      //                  They age and retire. That is the real defect.
      //
      // COUNTED, NOT SUBTRACTED. realFail deliberately still includes both:
      // narrowing a correctness gate is how a gate gets met without the bug
      // being fixed. These exist so the decision to narrow it can be argued
      // from numbers, and so it is somebody's decision rather than a silent
      // redefinition. Measured 2026-08-23 before the split: 187 over against
      // 210 under, on failures that were 99% ord=0 and ~95% overlapping.
      uint32_t failSizeOver   = 0;
      uint32_t failSizeUnder  = 0;
      // NOT A FAILURE, and it is outside `fail` on purpose -- see score(). The
      // record named the same instances in a different order, and touch()
      // consumes the list as a set, so the right objects are kept alive. It is
      // reported because unstable resolution order is worth knowing about, and
      // because it is the number that would matter if a consumer ever became
      // positional.
      uint32_t memberPerm = 0;
      // Records retired because the engine freed the buffers they were built
      // from. CUMULATIVE, like wiped: this is the signal that keeps a destroyed
      // object from ghosting, and a policy that never fires needs to be visible
      // as never having fired rather than as a zero in the current window.
      uint32_t sourceDestroyed = 0;
      // THE TWO NUMBERS THAT MAKE sourceDestroyed READABLE. Alone it reads 0 for
      // two opposite reasons and cannot distinguish them:
      //
      //   srcNotices=0                   ~D3D11Buffer never runs for this
      //                                  geometry. TF2 pools and reuses its
      //                                  buffers, so the object dies and the
      //                                  buffer does not -- which makes buffer
      //                                  death the wrong death signal for this
      //                                  engine, not a broken one.
      //   srcNotices>0, srcDrained>0,    buffers die constantly and none of them
      //   sourceDestroyed=0              is one a record was built from. The
      //                                  join is broken and is a bug to find.
      //
      // Both CUMULATIVE, like wiped and sourceDestroyed: a policy that never
      // fires has to be visible as never having fired rather than as a zero in
      // the current window.
      uint32_t srcNotices = 0;
      uint32_t srcDrained = 0;
      // NV-DXVK [ExistenceSource] slice 5b. CUMULATIVE, same argument as wiped
      // and sourceDestroyed.
      //
      // WATCH THIS ONE HARDER THAN THE OTHERS. It is the counter for the only
      // path in this file that can empty the scene, and sec 3.1's whole point
      // is that the failure would make [ReapJoin] starved= read BETTER while it
      // happened. absentRetired climbing while starved= falls is that failure,
      // and it is the only place the two can be compared.
      //
      // absentSkipped is its denominator: records the source had no authority
      // over because they carry no engine handle. While it equals the record
      // count, invalidateAbsent is a no-op and cannot have done any harm.
      uint32_t absentRetired = 0;
      uint32_t absentSkipped = 0;
      // NV-DXVK I4 (ARCHITECTURE_OVERHAUL sec 3: work is sized by what changed).
      // onFrameEnd erases the records that went invalid since the last sweep --
      // m_invalidKeys -- instead of walking all ~10.8k records to find a handful.
      //
      // THE FALSIFIER: invalidLeft is a full-walk census of invalid records
      // still in the store right after a sweep, taken every 300 frames and kept
      // across windows. It must read 0. Anything else is a valid -> false site
      // that does not queue its key, and its records would never be erased.
      // sweepFull counts sweeps that still walked every record because a source
      // buffer died or keepFrames is set; per window, like the rest.
      uint32_t invalidLeft = 0;
      uint32_t sweepFull = 0;
    };

    const Stats& stats() const { return m_stats; }
    void resetStats() {
      const uint32_t keepWiped = m_stats.wiped;
      const uint32_t keepSourceDestroyed = m_stats.sourceDestroyed;
      const uint32_t keepSrcNotices = m_stats.srcNotices;
      const uint32_t keepSrcDrained = m_stats.srcDrained;
      const uint32_t keepAbsentRetired = m_stats.absentRetired;
      const uint32_t keepAbsentSkipped = m_stats.absentSkipped;
      const uint32_t keepInvalidLeft = m_stats.invalidLeft;
      m_stats = Stats();
      m_stats.invalidLeft = keepInvalidLeft;
      m_stats.wiped = keepWiped;
      m_stats.sourceDestroyed = keepSourceDestroyed;
      m_stats.srcNotices = keepSrcNotices;
      m_stats.srcDrained = keepSrcDrained;
      m_stats.absentRetired = keepAbsentRetired;
      m_stats.absentSkipped = keepAbsentSkipped;
    }

    size_t size() const { return m_records.size(); }

  private:
    // The one serve rule, shared by touch() and probe(). See touch() for why
    // each refusal exists.
    static ServeVerdict judge(const Record* rec, uint32_t frame, const ServeDraw& draw);

    // Records this store erased, and the frame it happened on. DIAGNOSTIC ONLY:
    // it exists so score() can tell "this key's record was filed and then went
    // away" from "this key never had a record", which are opposite findings that
    // the missing-record count alone reports identically.
    //
    // Kept for the session, within the hard cap in recordTombstone(). The gate
    // may admit gaps longer than one frame (8 by default, unbounded when
    // configured as 0), so expiring this history by age turns a known erasure
    // into a false "never". A rebuilt live record takes precedence in score().
    struct Tombstone {
      uint32_t frame = 0u;
      bool skipUnsafe = false;
    };
    void recordTombstone(uint64_t key, uint32_t frame, bool skipUnsafe);
    void detachRecord(uint64_t key, Record& record);

    std::unordered_map<uint64_t, Record> m_records;
    std::unordered_map<const RtInstance*, std::unordered_set<uint64_t>> m_instanceRecords;
    std::unordered_map<uint64_t, Tombstone> m_tombstones;
    // NV-DXVK I4: keys whose record went valid -> false since the last
    // onFrameEnd. Pushed by the two sites that invalidate outside the sweep
    // (invalidateFor, invalidateAbsent); onFrameEnd's own death test erases in
    // place. Drained by onFrameEnd. May hold a key twice or a key since rebuilt
    // -- the sweep re-checks both.
    std::vector<uint64_t> m_invalidKeys;
    // NV-DXVK I4: keys whose record carries an engine handle, i.e. everything
    // invalidateAbsent() has authority over. Maintained at build() and at every
    // erase; entries left stale by a handle cleared elsewhere are dropped by the
    // walk itself.
    std::unordered_set<uint64_t> m_handleKeys;
    std::unordered_set<uint64_t> m_held;   // keys of the held records
    std::vector<uint64_t> m_lost;          // held records that died, until takeLost()
    Stats m_stats;
  };

}
