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
#include "rtx_dof.h"
#include "rtx_engine_post_state.h"

#include <algorithm>

namespace dxvk {
  DepthOfFieldArgs DxvkDepthOfField::getArgs(uint32_t imageWidth) {
    DepthOfFieldArgs args = {};
    const EnginePostState& eps = EnginePostState::get();
    if (!enable() || !(alwaysOn() || eps.dofActive.load(std::memory_order_relaxed))) {
      return args;
    }

    const float scale = std::max(0.0f, depthScale());
    args.nearRamp = { eps.dof[4] * scale, eps.dof[5] };
    args.farRamp = { eps.dof[6] * scale, eps.dof[7] };
    args.nearDepthEnd = scale > 0.0f ? eps.dof[0] / scale : 0.0f;
    // The gather radius follows the game's DoFBlurSmall downsample ratio (renderWidth / dofBlurSmallWidth) * the kernel
    // radius in that small texture. 4 until the texture has been seen.
    const uint32_t blurSmallWidth = eps.dofBlurSmallWidth.load(std::memory_order_relaxed);
    const float ratio = blurSmallWidth > 0u ? float(imageWidth) / float(blurSmallWidth) : 4.0f;
    args.maxBlurRadius = std::clamp(ratio * std::max(0.0f, blurKernelTexels()), 0.0f, 64.0f) * std::clamp(strength(), 0.0f, 1.0f);
    args.numTaps = uint32_t(std::clamp(numTaps(), 4, 64));
    return args;
  }
}
