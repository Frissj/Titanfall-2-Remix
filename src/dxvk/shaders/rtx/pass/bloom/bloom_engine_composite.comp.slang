/*
* Adds the game's own glow to the picture the way its final pass does (rtx_engine_bloom.h).
*/
#include "rtx/pass/bloom/bloom.h"

layout(binding = BLOOM_ENGINE_COMPOSITE_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> InOutColorBuffer;

layout(binding = BLOOM_ENGINE_COMPOSITE_BLOOM)
Sampler2D<float4> InBloomBuffer;

layout(binding = BLOOM_ENGINE_COMPOSITE_WIDE_BLOOM)
Sampler2D<float4> InWideBloomBuffer;

layout(push_constant)
ConstantBuffer<BloomEngineCompositeArgs> cb;

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 ipos : SV_DispatchThreadID)
{
  if (any(ipos >= cb.imageSize))
  {
    return;
  }

  const float2 uv = (float2(ipos) + 0.5f) * cb.imageSizeInverse;
  const float3 bloom = max(InBloomBuffer.SampleLevel(uv, 0).rgb, float3(0.0f));
  const float3 wide = max(InWideBloomBuffer.SampleLevel(uv, 0).rgb, float3(0.0f));
  const float4 color = InOutColorBuffer[ipos];

  if (any(isnan(color)) || any(isinf(color)))
  {
    return;
  }

  InOutColorBuffer[ipos] = float4(color.rgb
    + cb.amount * pow(bloom, float3(cb.exponent))
    + cb.wideAmount * pow(wide, float3(cb.wideExponent)), color.a);
}
