/*
* Bends the picture where the game drew heat haze.
*
* The game's haze shader outputs picture(bentUv) * tint and alpha-blends it. D3D11Rtx runs that
* shader twice with the picture swapped for a texture of its own coordinates, then for white
* (see captureHeatHaze in d3d11_rtx.cpp), so the blended results hold
*   HazeUv.rg   = sum of bentUv.xy * tint.rg * coverage
*   HazeTint    = sum of tint * coverage, and in alpha what is left of the background.
*/
#include "rtx/pass/post_fx/post_fx.h"

layout(binding = POST_FX_HEAT_HAZE_COLOR_INPUT)
Sampler2D InColor;

layout(binding = POST_FX_HEAT_HAZE_UV_INPUT)
Texture2D<float2> HazeUv;

layout(binding = POST_FX_HEAT_HAZE_TINT_INPUT)
Texture2D<float4> HazeTint;

layout(binding = POST_FX_HEAT_HAZE_DEPTH_INPUT)
Texture2D<float> HazeDepth;

layout(binding = POST_FX_HEAT_HAZE_PRIMARY_LINEAR_VIEW_Z_INPUT)
Texture2D<float> PrimaryLinearViewZ;

layout(binding = POST_FX_HEAT_HAZE_OUTPUT)
RWTexture2D<float4> OutColor;

layout(push_constant)
ConstantBuffer<PostFxHeatHazeArgs> cb;

float sceneDistance(const float2 uv)
{
  const float2 last = cb.viewZSize - 1.0f;
  return abs(PrimaryLinearViewZ.Load(int3(int2(clamp(uv * cb.viewZSize, float2(0.0f), last)), 0)));
}

[shader("compute")]
[numthreads(POST_FX_TILE_SIZE, POST_FX_TILE_SIZE, 1)]
void main(uint2 pixelPos : SV_DispatchThreadID)
{
  if (any(pixelPos >= cb.imageSize))
  {
    return;
  }

  const float2 uv = (float2(pixelPos) + 0.5f) * cb.invImageSize;
  float4 color = InColor.SampleLevel(uv, 0.0f);

  const int3 hazePixel = int3(int2(uv * cb.hazeSize), 0);
  const float4 tint = HazeTint.Load(hazePixel);

  if (tint.a < 1.0f)
  {
    const float hazeDistance = cb.zNear / max(cb.viewportMaxZ - HazeDepth.Load(hazePixel), 1e-7f);

    // The game's depth buffer is empty while Remix draws the world, so test against Remix's.
    if (hazeDistance <= sceneDistance(uv))
    {
      const float2 weightedUv = HazeUv.Load(hazePixel);
      float2 bentUv = all(tint.rg > 1e-4f) ? weightedUv / tint.rg : uv;

      // Do not pull in what stands in front of the haze, such as the weapon.
      if (sceneDistance(bentUv) < hazeDistance)
      {
        bentUv = uv;
      }

      color.rgb = InColor.SampleLevel(bentUv, 0.0f).rgb * tint.rgb + color.rgb * tint.a;
    }
  }

  OutColor[pixelPos] = color;
}
