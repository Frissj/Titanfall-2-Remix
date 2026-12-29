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

  // What each object resolved to, so that an unchanged one is kept instead of worked out again.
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

    // NV-DXVK: WHAT THE ENGINE LISTS STAYS WITHOUT BEING SHOWN AGAIN. A held record's instances and geometry count as
    // touched in every frame (FrameStamp) until it is released. Hold only what touch() has just served: that call leaves
    // the camera set and the transform history the way a still object needs them.
    // The owner releases it when the engine changes it, and it is released here when one of its instances dies or its
    // micromap arrives. Every key released goes to takeLost(): the owner then submits the object again if it still wants it.
    bool hold(uint64_t key);
    void release(uint64_t key);
    std::vector<uint64_t> takeLost() { return std::exchange(m_lost, {}); }
    const std::unordered_set<uint64_t>& held() const { return m_held; }

    // The key of the record that last built with this instance, or 0.
    static uint64_t ownerKey(const RtInstance* instance);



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


    // Erases invalidated records, then evicts down to rtx.residentScene.maxRecords
    // on the age-rung ladder (the [Perf.SplitXf] evict{} policy -- see the body
    // for why a single fixed age bound cannot fire and a sort-LRU is wasted work).
    // Call once per frame from the RT side.
    void onFrameEnd(uint32_t frame);

    void clear();

    // -- stats ----------------------------------------------------------------



    size_t size() const { return m_records.size(); }

  private:
    // The one serve rule, shared by touch() and probe(). See touch() for why
    // each refusal exists.
    static ServeVerdict judge(const Record* rec, uint32_t frame, const ServeDraw& draw);

    void detachRecord(uint64_t key, Record& record);
    void forgetSources(uint64_t key, Record& record);

    std::unordered_map<uint64_t, Record> m_records;
    std::unordered_map<const RtInstance*, std::unordered_set<uint64_t>> m_instanceRecords;
    // NV-DXVK I4: keys whose record went valid -> false since the last
    // onFrameEnd. Pushed by the two sites that invalidate outside the sweep
    // (invalidateFor, invalidateAbsent); onFrameEnd's own death test erases in
    // place. Drained by onFrameEnd. May hold a key twice or a key since rebuilt
    // -- the sweep re-checks both.
    std::vector<uint64_t> m_invalidKeys;
    std::unordered_map<uint64_t, std::unordered_set<uint64_t>> m_sources;   // buffer -> keys of the records built from it
    std::unordered_set<uint64_t> m_held;   // keys of the held records
    std::vector<uint64_t> m_lost;          // held records that died, until takeLost()
  };

}
