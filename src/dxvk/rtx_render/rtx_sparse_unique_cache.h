/*
* Copyright (c) 2021-2022, NVIDIA CORPORATION. All rights reserved.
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

#include <vector>
#include <queue>
#include <unordered_map>

namespace dxvk 
{
/*
*  Sparse Unique (Object) Cache
* 
*  This is a high watermark unique object tracking container.  The idea is to 
*  efficiently store unique objects in a linear list, where each object owns 
*  a fixed index for it's tracking lifetime.
* 
*  For example:
*  { 0, 1, 2, 3, 4, ..., N }
* 
*  Remove any element, and a null element takes it's place:
*  { 0, 1, null, 3, 4, ..., N }
* 
*  All previous elements indices remain the same, the recently free'd  'null'
*  elements (2nd) index is added to a "free list", which implies this element 
*  should be repopulated next (FIFO) when a new tracking request comes in.
* 
*  This cache's storage high watermarks based on the total number of unique 
*  objects in the scene, and so is technically unbounded.
* 
*  This structure is particularly useful for tracking GPU objects, where persistent
*  indices for large, dynamic arrays are required.  e.g. bindless resources.
* 
*  NOTE: This object does no ref counting - its expected that the user supply T 
   as a ref-counted object if that behavior is desired.
*/
template<typename T, class HashFn, class KeyEqual = std::equal_to<T>>
struct SparseUniqueCache
{
public:
  SparseUniqueCache(SparseUniqueCache const&) = delete;
  SparseUniqueCache& operator=(SparseUniqueCache const&) = delete;

  SparseUniqueCache() {}
  ~SparseUniqueCache() {}

  void clear() {
    m_freeBuffers = {};
    m_objects.clear();
    m_generation.clear();
    m_bufferMap.clear();
    ++m_clearCount;
  }

  uint32_t track(const T& obj, std::function<T(const T&)> onFirstCache = [](const T& in) { return in; }) {
    uint32_t idx;
    if (!find(obj, idx)) {
      const T& objectToCache = onFirstCache(obj);
      if (!m_freeBuffers.empty()) {
        idx = m_freeBuffers.front();
        m_freeBuffers.pop();
        m_objects.at(idx) = objectToCache;
      } else {
        idx = m_objects.size();
        m_objects.push_back(objectToCache);
        m_generation.push_back(0u);
      }
      m_generation[idx] = ++m_generationCounter;
      m_bufferMap.insert({ objectToCache, idx });
      ++m_insertCount;
    }
    return idx;
  }

  bool find(const T& buf, uint32_t& outIdx) const {
    const auto& vtxBuffer = m_bufferMap.find(buf);
    if (vtxBuffer != m_bufferMap.end()) {
      outIdx = vtxBuffer->second;
      return true;
    }
    return false;
  }

  void free(const T& buf) {
    auto iter = m_bufferMap.find(buf);
    if (iter != m_bufferMap.end()) {
      m_objects.at(iter->second) = T();
      m_generation[iter->second] = ++m_generationCounter;
      m_freeBuffers.push(iter->second);
      m_bufferMap.erase(iter);
      ++m_freeCount;
    }
  }

  uint32_t getActiveCount() const { return m_objects.size() - m_freeBuffers.size(); }
  uint32_t getTotalCount() const { return m_objects.size(); }

  // NV-DXVK [MatChurn]: monotonic identity-churn counters.
  //
  // An INSERT here is the creation of a brand new identity: a hash the cache
  // has never seen, taking a fresh (or recycled) slot index. For the surface
  // material cache that means "a new material index appeared"; for the texture
  // cache, "a new bindless texture slot appeared". In a steady-state scene with
  // a still camera both should be flat - every draw's material/texture already
  // has an index and re-resolves to it. A continuously climbing insert count is
  // identity churn: the same real-world object is being given a new index each
  // frame, which is exactly what a pointer-derived hash does under streaming.
  //
  // Monotonic on purpose. The consumer diffs against its own previous sample,
  // so the counters never need to know about frame boundaries, and a reader
  // that misses a frame still gets a correct total rather than a lost delta.
  // clear() is counted separately so a scene reset is not misread as churn.
  uint64_t getInsertCount() const { return m_insertCount; }
  uint64_t getFreeCount() const { return m_freeCount; }
  uint64_t getClearCount() const { return m_clearCount; }

  T& at(const uint32_t i) { return m_objects[i]; }

  const std::vector<T>& getObjectTable() const { return m_objects; }
  std::vector<T>& getObjectTable() { return m_objects; }

  // NV-DXVK [GpuScene] slice 8b: which content index i holds. Changes whenever
  // track() fills or free() empties the index, and never repeats -- the counter
  // survives clear() -- so an equal value proves the same object without a
  // compare. Content written in place through at()/getObjectTable() is NOT
  // seen; a consumer relying on this must score it (see the surface-material
  // pack in SceneManager::prepareSceneData).
  uint32_t getGeneration(const uint32_t i) const { return i < m_generation.size() ? m_generation[i] : 0u; }

private:
  std::queue<uint32_t> m_freeBuffers;
  std::vector<T> m_objects;
  std::vector<uint32_t> m_generation;
  uint32_t m_generationCounter = 0;
  std::unordered_map<T, uint32_t, HashFn, KeyEqual> m_bufferMap;

  // NV-DXVK [MatChurn]: see getInsertCount(). Plain integers, not atomics -
  // this container has never been thread safe (no lock guards any of its
  // members), so its callers already serialise access.
  uint64_t m_insertCount = 0;
  uint64_t m_freeCount = 0;
  uint64_t m_clearCount = 0;
};

}  // namespace dxvk

