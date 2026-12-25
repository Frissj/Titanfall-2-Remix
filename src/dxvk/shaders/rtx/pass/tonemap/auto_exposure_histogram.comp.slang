/*
* Copyright (c) 2022-2024, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/tonemap/tonemapping.slangh"

// NV-DXVK: explicit vk::image_format for atomic op (InterlockedAdd).
[[vk::image_format("r32ui")]]
layout(binding = AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT)
RWTexture1D<uint> OutHistogram;

layout(binding = AUTO_EXPOSURE_COLOR_INPUT)
RWTexture2D<float4> InColorBuffer;

layout(push_constant)
ConstantBuffer<ToneMappingAutoExposureArgs> cb;

groupshared uint g_localData[EXPOSURE_HISTOGRAM_SIZE];

uint inputToHistogramBucket(const float3 inputColor)
{
  // NV-DXVK: in mean mode, weighted as in Titanfall 2's exposure_logluminance shader.
  const float inputLuminance = cb.averageMode == 0
    ? dot(inputColor, float3(0.299f, 0.587f, 0.114f))
    : calcBt709Luminance(inputColor);

  // Count nearly black pixels in the 0th bucket
  const float kEpsilon = 0.00001f;
  if (inputLuminance < kEpsilon)
  {
    return 0;
  }

  const float ev100 = calcLuminanceEV100(inputLuminance);
  
  const float normalizedEV = saturate((ev100 - cb.evMinValue) / cb.evRange);

  // Remap exposure to bucket (1, size-1)
  return uint(normalizedEVToHistogramOffset(normalizedEV));
}

float centerMeteringWeight(float2 screenUV, float aspect)
{
  if (!cb.enableCenterMetering)
  {
    return 1.f;
  }

  const float weight = saturate(length( (screenUV - vec2(0.5f)) / vec2(1.0f, aspect) ) / cb.centerMeteringSize);
  return lerp(1.0f, 0.0f, weight);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID, uint linearIndex : SV_GroupIndex)
{
  g_localData[linearIndex] = 0;
  
  GroupMemoryBarrierWithGroupSync();

  uint2 dimensions;
  InColorBuffer.GetDimensions(dimensions.x, dimensions.y);
  
  // Mean mode is Titanfall 2's rule: only the middle 80% counts (c_spotMeteringScreenRatio).
  const float2 fromCenter = abs((float2(threadId) + 0.5f) / float2(dimensions) - 0.5f);
  const bool counted = cb.averageMode != 0 || all(fromCenter <= 0.4f);

  if (all(threadId < dimensions) && counted)
  {
    const float3 inputColor = InColorBuffer[threadId].xyz;

    const float3 weightedColor = inputColor * centerMeteringWeight(float2(threadId)/dimensions, (float)dimensions.x/dimensions.y);

    const uint bucketIdx = inputToHistogramBucket(weightedColor);
    
    InterlockedAdd(g_localData[bucketIdx], 1);
  }

  GroupMemoryBarrierWithGroupSync();

  uint localBinValue = g_localData[linearIndex];
  if (localBinValue != 0)
  {
    InterlockedAdd(OutHistogram[linearIndex], localBinValue);
  }
}
