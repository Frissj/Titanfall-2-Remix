/*
* Copyright (c) 2021-2023, NVIDIA CORPORATION. All rights reserved.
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
#include "../../util/xxHash/xxhash.h"

namespace dxvk {
  static constexpr uint32_t kInvalidFrameIndex = UINT32_MAX;

  // NV-DXVK: the frame in which something was last seen. What the engine's own lists keep in the scene is held: it counts
  // as seen in every frame, by moving heldFrame on, so nothing has to visit it while it does not change.
  // Written while dxvk-cs is drained (SceneManager::processDeferredDrawBatch), like the stamps themselves.
  class FrameStamp {
  public:
    static inline uint32_t heldFrame = kInvalidFrameIndex;

    operator uint32_t() const { return held() ? heldFrame : m_frame; }
    FrameStamp& operator=(uint32_t frame) {
      if (!held()) m_frame = frame;
      return *this;
    }
    // By as many as want it: two objects may share a mesh. Each lets go for itself.
    bool held() const { return m_frame > kHeld && m_frame != kInvalidFrameIndex; }
    void hold() { m_frame = held() ? m_frame + 1u : kHeld + 1u; }
    void release() {
      if (held() && --m_frame == kHeld) m_frame = heldFrame;
    }

  private:
    static constexpr uint32_t kHeld = 0x80000000u;   // plus how many hold it
    uint32_t m_frame = kInvalidFrameIndex;
  };

  static constexpr uint64_t kInvalidInstanceId = UINT64_MAX;

  // Sentinel value representing a null hash
  static constexpr XXH64_hash_t kEmptyHash = 0;

  // Note: 0xFFFF used for inactive buffer and surface material index to indicate to the GPU that no buffer/material is in use
  // for a specific variable (as some are optional). Also used for debugging to provide wildly out of range values in case one is not set.
  constexpr static uint32_t kSurfaceInvalidBufferIndex = 0xFFFFu;
  constexpr static uint32_t kSurfaceInvalidSurfaceMaterialIndex = 0xFFFFu;

  // Limit for unique buffers minus some padding
  constexpr static uint32_t kBufferCacheLimit = kSurfaceInvalidBufferIndex - 10; 

} // namespace dxvk
