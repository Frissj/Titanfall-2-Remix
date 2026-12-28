/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/tonemap/tonemapping.h"
#include "rtx/utility/color.slangh"
#include "rtx/utility/shared_constants.h"

// The game's color correction, as its final post shader does it: a 32^3 volume addressed by the
// tonemapped colour in sRGB, holding linear results. Only on the kinds of surface that were asked for.

[[vk::binding(ENGINE_COLORS_COLOR_INPUT_OUTPUT)]]
RWTexture2D<float4> InOutColor;

[[vk::binding(ENGINE_COLORS_VOLUME_INPUT)]]
Sampler3D<float4> EngineColorVolume;

// GeometryFlags of the primary surface, at the resolution before upscaling.
[[vk::binding(ENGINE_COLORS_SHARED_FLAGS_INPUT)]]
Texture2D<uint16_t> SharedFlags;

layout(push_constant)
ConstantBuffer<EngineColorsArgs> cb;

float isWanted(int2 pixel, int2 size)
{
  const uint flags = SharedFlags.Load(int3(clamp(pixel, int2(0), size - 1), 0));
  const uint group = GEOMETRY_FLAGS_IS_SKY_CAMERA(flags) ? engineColorsOnSky
                   : (flags & GEOMETRY_FLAGS_VIEW_MODEL) != 0 ? engineColorsOnGun
                   : engineColorsOnWorld;
  return (cb.groups & group) != 0 ? 1.0f : 0.0f;
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  uint2 size;
  InOutColor.GetDimensions(size.x, size.y);
  if (any(threadId >= size))
  {
    return;
  }

  uint2 flagsSize;
  SharedFlags.GetDimensions(flagsSize.x, flagsSize.y);

  // The camera moves by a part of a pixel every frame, and the upscaler takes that out of the picture: do so here too.
  const float2 at = (float2(threadId) + 0.5f) / float2(size) * float2(flagsSize) + cb.jitter - 0.5f;
  const int2 corner = int2(floor(at));
  const float2 part = at - float2(corner);
  const float wanted = lerp(
    lerp(isWanted(corner, int2(flagsSize)), isWanted(corner + int2(1, 0), int2(flagsSize)), part.x),
    lerp(isWanted(corner + int2(0, 1), int2(flagsSize)), isWanted(corner + int2(1, 1), int2(flagsSize)), part.x), part.y);
  if (wanted <= 0.0f)
  {
    return;
  }

  const float4 before = InOutColor[threadId];
  const float3 color = saturate(before.rgb);
  const float3 uvw = linearToSrgbExact(color) * (31.0f / 32.0f) + (0.5f / 32.0f);
  const float3 corrected = color * saturate(1.0f - cb.weight) + EngineColorVolume.SampleLevel(uvw, 0).rgb * cb.weight;

  InOutColor[threadId] = float4(saturate(lerp(before.rgb, corrected, wanted)), before.a);
}
