/*
* Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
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
#include <atomic>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <vector>

#include "util_matrix.h"
#include "util_vector.h"
#include "util_fast_cache.h"
#include "util_flat_cache.h"
#include "util_string.h"
#include "./log/log.h"

namespace dxvk {
  // A structure to allow for quickly returning data close to a specific position.
  // Multiple entries may share the same transform hash (e.g. distinct draw calls
  // at the same position). The cache uses a multimap so callers can iterate over
  // all colliding entries via a filter function.
  template<class T>
  class SpatialMap {
  private:
    struct Entry {
      const T* data;
      Vector3 centroid;
      // Hash requested by the caller before collision bumping. Multiple entries
      // at one transform share this value even though transformHash is unique.
      XXH64_hash_t lookupTransformHash;
      XXH64_hash_t transformHash;
      Entry() : data(nullptr), centroid(0.f), lookupTransformHash(0), transformHash(0) { }
      Entry(const T* data, const Vector3& centroid, XXH64_hash_t lookupTransformHash, XXH64_hash_t transformHash)
        : data(data), centroid(centroid), lookupTransformHash(lookupTransformHash), transformHash(transformHash) { }
      Entry(const Entry& other)
        : data(other.data), centroid(other.centroid), lookupTransformHash(other.lookupTransformHash), transformHash(other.transformHash) { }
      // Declaring the copy constructor above suppresses the implicit MOVE
      // assignment and deprecates the implicit copy assignment. The flat cache
      // below assigns entries when it back-shifts a probe run and when it
      // rehashes, so spell both out rather than lean on a deprecated implicit.
      Entry& operator=(const Entry& other) = default;
    };
    // NV-DXVK [perf] handoff v7 sec 4b: the exact-lookup cache is open-addressed
    // (see util_flat_cache.h for why). Deliberately scoped to SpatialMap: the
    // ~30 other fast_unordered_cache users are not lookup-bound and are left on
    // std::unordered_map.
    using Cache = fast_flat_cache<Entry>;
  public:
    // For callers that have no frame to report.
    static constexpr uint32_t kNoFrame = 0xFFFFFFFFu;

    // There was a record here of the last write to every key ([MapLedger]). It ran on every write with logging off, and
    // once full (65,536 keys, 15 s with moving ships) each write searched all of it: 36-50 ms a frame (2026-12-28).
    SpatialMap(float cellSize) : m_cellSize(cellSize) {
      if (m_cellSize <= 0) {
        ONCE(Logger::err("Invalid cell size in SpatialMap. cellSize must be greater than 0."));
        m_cellSize = 1.f;
      }
    }

    SpatialMap& operator=(SpatialMap&& other) {
      m_cellSize = other.m_cellSize;
      m_cells = std::move(other.m_cells);
      m_cache = std::move(other.m_cache);
      return *this;
    }

    // returns the data with an identical transform.
    // If overrideHash != 0, uses that as the cache key instead of XXH64
    // over the matrix bytes — enables identity-based dedup for content
    // whose per-frame matrix drift exceeds normal tolerance (e.g. sub-
    // view-reprojected mountains where the engine's input drift × scale
    // produces hundreds of units of main-world translation jitter even
    // though it's the same static prop). Caller MUST pass the same
    // overrideHash to insert/move/erase for the same prop, otherwise
    // entries leak.
    //
    // NV-DXVK [perf] handoff v7 sec 4a: outMatrixHash, when non-null, receives
    // the XXH64 this lookup just paid for, so the caller can hand it back to
    // move() instead of hashing the same 64 bytes a second time in the same
    // frame ([MapGate]: 15,447 move()s per frame against 15,488 lookups, and
    // for a static prop -- 97% of them -- it is the identical matrix).
    //
    // Writes 0 when an overrideHash was used, and that is not a detail: on that
    // path the key is the caller's propId, NOT a hash of the matrix bytes, so
    // feeding it to a matrix-keyed move() would file the entry under the wrong
    // key. 0 means "no reusable matrix hash", which makes every consumer fall
    // back to hashing.
    const T* getDataAtTransform(const Matrix4& transform, uint64_t overrideHash = 0,
                                XXH64_hash_t* outMatrixHash = nullptr) const {
      const bool useOverride = (overrideHash != 0);
      const XXH64_hash_t transformHash = useOverride
                                         ? static_cast<XXH64_hash_t>(overrideHash)
                                         : XXH64(&transform, sizeof(transform), 0);
      if (outMatrixHash != nullptr) {
        *outMatrixHash = useOverride ? 0 : transformHash;
      }
      const size_t slot = m_cache.findSlot(transformHash);
      if (slot != Cache::kInvalidSlot) {
        return m_cache.valueAt(slot).data;
      }
      return nullptr;
    }

    // Visits every entry with this exact transform. The flat cache collision-
    // bumps duplicate physical keys, so match the retained pre-bump hash inside
    // the query's spatial cell instead of assuming one key maps to one object.
    template<typename Visitor>
    void forEachAtTransform(const Vector3& centroid, const Matrix4& transform, Visitor&& visitor) const {
      const XXH64_hash_t lookupHash = XXH64(&transform, sizeof(transform), 0);
      const auto cell = m_cells.find(getCellPos(centroid));
      if (cell == m_cells.end()) {
        return;
      }
      for (const Entry& entry : cell->second) {
        if (entry.lookupTransformHash == lookupHash && visitor(entry.data)) {
          return;
        }
      }
    }

    // Returns the entry closest to `centroid` that passes the `filter` and is less than `sqrt(maxDistSqr)` units from `centroid`.
    // Of entries at the same distance, the one with the smallest `tieBreak` wins if it is given, else the first one found.
    const T* getNearestData(const Vector3& centroid, float maxDistSqr, float& nearestDistSqr, std::function<bool(const T*)> filter,
                            std::function<std::pair<float, float>(const T*)> tieBreak = nullptr) const {
      static const std::array kOffsets{
        Vector3i{0, 0, 0},
        Vector3i{0, 0, 1},
        Vector3i{0, 1, 0},
        Vector3i{0, 1, 1},
        Vector3i{1, 0, 0},
        Vector3i{1, 0, 1},
        Vector3i{1, 1, 0},
        Vector3i{1, 1, 1}
      };
      const Vector3 cellPosition = centroid / m_cellSize - Vector3(0.5f, 0.5f, 0.5f);
      const Vector3i floorPos(int(std::floor(cellPosition.x)), int(std::floor(cellPosition.y)), int(std::floor(cellPosition.z)));

      const T* nearestData = nullptr;
      nearestDistSqr = FLT_MAX;
      std::pair<float, float> nearestTieBreak { FLT_MAX, FLT_MAX };
      for (const Vector3i& offset : kOffsets) {
        auto cell = m_cells.find(floorPos + offset);
        if (cell == m_cells.end()) {
          continue;
        }
        for (const Entry& entry : cell->second) {
          if (!filter(entry.data)) {
            continue;
          }
          const float distSqr = lengthSqr(entry.centroid - centroid);
          if (tieBreak) {
            if (distSqr <= maxDistSqr && distSqr <= nearestDistSqr) {
              const std::pair<float, float> entryTieBreak = tieBreak(entry.data);
              if (distSqr < nearestDistSqr || entryTieBreak < nearestTieBreak) {
                nearestDistSqr = distSqr;
                nearestTieBreak = entryTieBreak;
                nearestData = entry.data;
              }
            }
            continue;
          }
          if (distSqr <= maxDistSqr && distSqr < nearestDistSqr) {
              nearestDistSqr = distSqr;
            if (nearestDistSqr == 0.0f) {
              return entry.data;
            }
            nearestData = entry.data;
          }
        }
      }
      return nearestData;
    }
    
    // overrideHash semantics match getDataAtTransform: when non-zero, used
    // as the cache key in place of XXH64(matrix). Caller must thread the
    // SAME overrideHash through subsequent move/erase for this entry.
    XXH64_hash_t insert(const Vector3& centroid, const Matrix4& transform, const T* data, uint64_t overrideHash = 0) {
      XXH64_hash_t transformHash = (overrideHash != 0)
                                   ? static_cast<XXH64_hash_t>(overrideHash)
                                   : XXH64(&transform, sizeof(transform), 0);
      // The key BEFORE any collision bump, because that is the key a future
      // lookup will form.
      const XXH64_hash_t lookupKey = transformHash;
      {
        // NV-DXVK [SpatialBump trace]: log every time we hit a collision
        // and bump the hash. With overrideHash (per-prop identity dedup),
        // this should be near-zero — collisions mean two different RtInst
        // ances tried to claim the same propId, and the second one ends
        // up at hash+N which no future lookup will ever query. That
        // orphans the bumped entry until GC. First 64 + every 1024th
        // bump fire so we get the cold-start picture without spam.
        bool bumpLogged = false;
        const XXH64_hash_t origHash = transformHash;
        while (m_cache.contains(transformHash)) {
          // Note: This can happen if an instance is moved to the same position as another existing instance.
          // It can cause a single frame of NaN, but shouldn't cause any crashes.
          // TODO(REMIX-4134): Once spatial map is used on draw calls and not rtInstances, it should be safe to restore the assert() below.
          if (!bumpLogged) {
            static thread_local uint64_t sBumpProbe = 0;
            if (sBumpProbe < 64 || (sBumpProbe & 0x3FF) == 0) {
              Logger::info(str::format(
                "[SpatialBump] #", sBumpProbe,
                " origHash=0x", std::hex, origHash, std::dec,
                " overrideUsed=", (overrideHash != 0 ? 1 : 0),
                " mapSize=", m_cache.size()));
            }
            sBumpProbe += 1;
            bumpLogged = true;
          }
          // assert(false);
          transformHash++;
        }
      }
      const bool success = m_cache.insert(transformHash, Entry(data, centroid, lookupKey, transformHash));
      if (!success) {
        ONCE(Logger::err("Failed to add entry in SpatialMap::insert()."));
        assert(false);
        return transformHash;
      }
      m_cells[getCellPos(centroid)].emplace_back(data, centroid, lookupKey, transformHash);
      return transformHash;
    }

    void erase(const XXH64_hash_t& transformHash, const T* expectedData) {
      XXH64_hash_t actualHash = transformHash;
      size_t slot = m_cache.findSlot(actualHash);

      // A cached key is only a hint when removing an object. If it is stale,
      // blindly erasing that slot can delete a different instance, while doing
      // nothing leaves this raw pointer in m_cells and turns the next nearest
      // lookup into a use-after-free. Repair the exceptional path by finding the
      // exact owner. The normal path remains one hash lookup.
      if (expectedData != nullptr
          && (slot == Cache::kInvalidSlot || m_cache.valueAt(slot).data != expectedData)) {
        bool foundOwner = false;
        m_cache.forEach([&](XXH64_hash_t key, const Entry& entry) {
          if (!foundOwner && entry.data == expectedData) {
            actualHash = key;
            foundOwner = true;
          }
        });
        slot = foundOwner ? m_cache.findSlot(actualHash) : Cache::kInvalidSlot;

      }

      if (slot != Cache::kInvalidSlot) {
        // NV-DXVK [SpatialErase]: log every erase. If a propId we expected
        // to stay alive gets erased between insertion and the next lookup,
        // it'll show up here. Rate-limited heavily (first 32 + every 4096th)
        // because erases fire frequently during normal scene churn.
        // Copied out before the erase: eraseAt() backward-shifts the probe run,
        // which can overwrite this slot's value in place.
        const Vector3 centroid = m_cache.valueAt(slot).centroid;
        eraseFromCell(centroid, actualHash, m_cache.valueAt(slot).data);
        m_cache.eraseAt(slot);
      } else {
        // Note: This can happen if a duplicate hash is encountered in the insert() call.
        // TODO(REMIX-4134): Once spatial map is used on draw calls and not rtInstances, it should be safe to restore the assert() below.
        ONCE(Logger::warn("Specified hash was missing in SpatialMap::erase()."));
        // assert(false);
      }
    }

  public:

    // The key an entry with this transform is (or would be) filed under.
    //
    // NV-DXVK [perf]: exposed because the caller now needs to know whether the
    // key changed BEFORE it decides how much work to do preparing the move --
    // see RtInstance::onTransformChanged, which skips computing the centroid
    // when it has not. Sharing one definition is the point: a caller that
    // reimplemented this rule and drifted from move() would silently stop
    // re-filing moved instances, which does not fault and does not log.
    //
    // Costs nothing when the caller already holds an overrideHash or a
    // precomputed matrix hash, which is why calling it and then letting move()
    // call it again is not a double hash.
    static XXH64_hash_t computeKey(const Matrix4& transform, uint64_t overrideHash,
                                   XXH64_hash_t precomputedMatrixHash) {
      return (overrideHash != 0)
             ? static_cast<XXH64_hash_t>(overrideHash)
             : (precomputedMatrixHash != 0)
               ? precomputedMatrixHash
               : XXH64(&transform, sizeof(transform), 0);
    }

    // NV-DXVK [perf] handoff v7 sec 4a: precomputedMatrixHash is XXH64 over
    // newTransform's bytes, already paid for by this frame's getDataAtTransform
    // lookup for the same object. 0 (the default) means "not available", which
    // is the original behaviour -- and because the value is exactly what this
    // function would have computed, the resulting key, the erase/insert decision
    // and every downstream lookup are bit-identical either way.
    //
    // The CALLER owns the precondition that the two matrices are the same bytes;
    // it is not checkable here (this function never sees the matrix the lookup
    // used). See RtInstance::onTransformChanged for how it is discharged.
    // Ignored entirely when overrideHash is set, since that path does not hash.
    //
    // `centroid` IS READ ONLY WHEN THE KEY CHANGES -- it is forwarded to the
    // re-insert below and touched nowhere else. Callers that can decide the key
    // ahead of time (via computeKey) are entitled to skip computing it and pass
    // a default; if that ever stops being true, fix those callers, because the
    // compiler will not.
    XXH64_hash_t move(const XXH64_hash_t& oldTransformHash, const Vector3& centroid, const Matrix4& newTransform, const T* data, uint64_t overrideHash = 0,
                      XXH64_hash_t precomputedMatrixHash = 0, uint32_t frame = kNoFrame) {
      const XXH64_hash_t transformHash = computeKey(newTransform, overrideHash, precomputedMatrixHash);

      if (oldTransformHash != transformHash) {
        erase(oldTransformHash, data);
        // insert() may collision-bump the requested key. The owner must retain
        // the key that was actually inserted; returning transformHash here left
        // a bumped raw pointer unreachable to its later erase, then deletion
        // turned that orphan into a SpatialMap use-after-free.
        return insert(centroid, newTransform, data, overrideHash);
      }
      return transformHash;
    }

    void rebuild(float cellSize) {
      m_cellSize = cellSize;
      m_cells.clear();
      m_cache.forEach([this](XXH64_hash_t, const Entry& entry) {
        m_cells[getCellPos(entry.centroid)].emplace_back(entry);
      });
    }

    // NV-DXVK DIAGNOSTIC: squared distance from `centroid` to the closest
    // CACHED entry, ignoring cell partitioning, radius and every filter.
    // Writes that entry's centroid to `outCentroid`. FLT_MAX when empty.
    //
    // Exists to separate two failure modes that look identical from the
    // outside when size() > 0 but getNearestData() returns nothing:
    //   - the entry really is far away (this returns a large distance), vs
    //   - the entry is right here but m_cells disagrees with m_cache, i.e.
    //     the cell bookkeeping is stale (this returns ~0).
    // O(size) — only call from a gated probe, never on the hot path.
    // outData receives the owning entry so the caller can identify WHO placed
    // it — the decisive question when the nearest cached entry turns out to be
    // tens of thousands of units away in a different coordinate space.
    float debugClosestCachedDistSqr(const Vector3& centroid, Vector3& outCentroid,
                                    const T** outData = nullptr) const {
      float best = FLT_MAX;
      m_cache.forEach([&](XXH64_hash_t, const Entry& entry) {
        const float d = lengthSqr(entry.centroid - centroid);
        if (d < best) {
          best = d;
          outCentroid = entry.centroid;
          if (outData != nullptr) {
            *outData = entry.data;
          }
        }
      });
      return best;
    }

    // NV-DXVK DIAGNOSTIC: enumerate every live cache entry as
    // (key, centroid, data). The 2026-07-29 keepN=4 run proved the misses are
    // NOT lifetime — maps held up to 13 live entries and lookups still failed
    // — so the remaining question is whether a wanted entry is filed under a
    // key the query never forms, or sits in a cell the query never visits.
    // Pair with debugCellPosOf() to answer both from one dump.
    // O(size) — probe only, never on the hot path.
    template <typename Fn>
    void debugForEachEntry(Fn&& fn) const {
      m_cache.forEach([&](XXH64_hash_t key, const Entry& entry) {
        fn(key, entry.centroid, entry.data);
      });
    }

    // The cell a position maps to — the SAME arithmetic getNearestData uses,
    // so a probe can compare an entry's cell against the query's cell rather
    // than re-deriving it (and risking a different rounding).
    Vector3i debugCellPosOf(const Vector3& position) const {
      return getCellPos(position);
    }

    float debugCellSize() const { return m_cellSize; }

    // NV-DXVK DIAGNOSTIC: total entries currently held in the cell grid.
    // Compare against size(): a mismatch is direct proof that m_cells and
    // m_cache have diverged.
    size_t debugCellEntryCount() const {
      size_t n = 0;
      for (const auto& cell : m_cells) {
        n += cell.second.size();
      }
      return n;
    }

    size_t size() const {
      return m_cache.size();
    }

    // NV-DXVK [MapChurn]: per-map lifetime counters, so a miss can be attributed
    // to the map LOSING an entry rather than to the cell scan failing to reach
    // it. [FindSim] read cacheNearestDistSqr=11068 on a miss -- the closest entry
    // in the WHOLE cache was 105 units away, with a 600 cell size and a 300
    // search radius, so the query's own instance was not in the map at all. What
    // removed it is the open question, and these answer it: `refiled` counts
    // move() calls that actually erased and re-inserted because the key changed,
    // which for a stationary prop should be zero.

    // NV-DXVK [ReFileJit]: the centroid an entry is currently filed at.
    //
    // Exists so the CALLER can decide whether a re-file was real motion before
    // it happens. The magnitude test lives naturally here -- move() holds both
    // centroids -- but the identity does not: SpatialMap is templated over T and
    // cannot ask an RtInstance for its shader hash or its prop id. Handing the
    // old centroid out lets onTransformChanged run the same test with the full
    // context attached, which is what turns "something jitters" into "this
    // object jitters".
    bool debugCentroidOf(XXH64_hash_t key, Vector3& outCentroid) const {
      const size_t slot = m_cache.findSlot(key);
      if (slot == Cache::kInvalidSlot) {
        return false;
      }
      outCentroid = m_cache.valueAt(slot).centroid;
      return true;
    }

    // Closest entry that PASSES `filter`, ignoring cells and radius entirely.
    // debugClosestCachedDistSqr ignores the filter as well, so it cannot separate
    // "the instance is gone" from "the instance is present but was already
    // claimed this frame" -- and those two want opposite fixes. This walks the
    // cache directly: disagreement with getNearestData is a cell-patch defect,
    // agreement means the entry really is absent.
    float debugClosestPassingDistSqr(const Vector3& centroid,
                                     const std::function<bool(const T*)>& filter,
                                     Vector3& outCentroid) const {
      float best = FLT_MAX;
      m_cache.forEach([&](XXH64_hash_t, const Entry& entry) {
        if (!filter(entry.data)) {
          return;
        }
        const float d = lengthSqr(entry.centroid - centroid);
        if (d < best) {
          best = d;
          outCentroid = entry.centroid;
        }
      });
      return best;
    }

  private:

    Vector3i getCellPos(const Vector3& position) const {
      const Vector3 scaledPos = position / m_cellSize;
      return Vector3i(int(std::floor(scaledPos.x)), int(std::floor(scaledPos.y)), int(std::floor(scaledPos.z))); 
    }

    void eraseFromCell(const Vector3& pos, XXH64_hash_t hash, const T* data) {
      auto cellIter = m_cells.find(getCellPos(pos));
      if (cellIter == m_cells.end()) {
        ONCE(Logger::err("Specified cell was already empty in SpatialMap::erase()."));
        assert(false);
        return;
      }

      std::vector<Entry>& cell = cellIter->second;
      for (auto iter = cell.begin(); iter != cell.end(); ++iter) {
        if (iter->transformHash == hash && iter->data == data) {
          if (cell.size() > 1) {
            std::swap(*iter, cell.back());
            cell.pop_back();
          } else {
            m_cells.erase(cellIter);
          }
          return;
        }
      }

      Logger::err("Couldn't find matching data in SpatialMap::erase().");
    }

    // [MapChurn] counters. Plain, not atomic: SpatialMap is already written
    // single-threaded by contract (Phase2b makes every map read-only on workers
    // and records writes instead), so an atomic would buy nothing and cost the
    // hot insert/erase path.

    float m_cellSize;
    // NV-DXVK [perf] handoff v7 sec 4b: m_cells is deliberately NOT flattened.
    // Only the ~370 lookups/frame that miss the exact stage ever reach it, so it
    // is not the cost, and it is keyed on Vector3i rather than a hash.
    fast_spatial_cache<std::vector<Entry>> m_cells;
    Cache m_cache;
  };
}
