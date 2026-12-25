/*
* Gaussian blur between two sizes of the bloom pyramid, for the game's own glow
* (rtx_engine_bloom.h). The game blurs by 3.25 pixels at a quarter of the picture's size, and
* again at a sixteenth. Downsampling to half of that size has done part of it already; what is
* left is 1.43 pixels there.
*/
#include "rtx/pass/bloom/bloom.h"

layout(binding = BLOOM_ENGINE_BLUR_INPUT)
Sampler2D<float4> InColorBuffer;

layout(binding = BLOOM_ENGINE_BLUR_OUTPUT)
RWTexture2D<float4> OutColorBuffer;

layout(push_constant)
ConstantBuffer<BloomEngineBlurArgs> cb;

static const float kSigma = 1.43f;
static const int kRadius = 4;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 ipos : SV_DispatchThreadID)
{
  if (any(ipos >= cb.outputSize))
  {
    return;
  }

  const float2 uv = (float2(ipos) + 0.5f) * cb.outputSizeInverse;

  float3 sum = float3(0.0f);
  float weights = 0.0f;
  for (int y = -kRadius; y <= kRadius; ++y)
  {
    for (int x = -kRadius; x <= kRadius; ++x)
    {
      const float weight = exp(-float(x * x + y * y) / (2.0f * kSigma * kSigma));
      const float3 color = InColorBuffer.SampleLevel(uv + float2(x, y) * cb.inputSizeInverse, 0).rgb;
      sum += weight * (cb.square != 0 ? color * color : color);
      weights += weight;
    }
  }

  OutColorBuffer[ipos] = float4(sum / weights, 0.0f);
}
