/*
* The game's own distance fog, as its surface shaders apply it to their finished light
* (read out of FS_dc9fe386c04fec32cd31d3f21339b64a94998ba1).
*
*   k0 = density below the fog's bottom height, density above its top, top - bottom, most coverage
*   k1 = fog colour, offset added to the distance
*   k2 = colour added towards the sun, start of that
*   k3 = sun direction, scale of that
*   k4 = bottom height, top height, 1 / (top - bottom)
*/
#include "rtx/pass/post_fx/post_fx.h"
#include "rtx/utility/shared_constants.h"

layout(binding = POST_FX_ENGINE_FOG_PRIMARY_LINEAR_VIEW_Z_INPUT)
Texture2D<float> PrimaryLinearViewZ;

layout(binding = POST_FX_ENGINE_FOG_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> InOutColor;

layout(binding = POST_FX_ENGINE_FOG_SHARED_FLAGS_INPUT)
Texture2D<uint> SharedFlags;

layout(push_constant)
ConstantBuffer<PostFxEngineFogArgs> cb;

[shader("compute")]
[numthreads(POST_FX_TILE_SIZE, POST_FX_TILE_SIZE, 1)]
void main(uint2 pixelPos : SV_DispatchThreadID)
{
  uint2 imageSize;
  InOutColor.GetDimensions(imageSize.x, imageSize.y);
  if (any(pixelPos >= imageSize))
  {
    return;
  }

  uint2 viewZSize;
  PrimaryLinearViewZ.GetDimensions(viewZSize.x, viewZSize.y);

  const float2 uv = (float2(pixelPos) + 0.5f) / float2(imageSize);
  const int2 gbufferPos = int2(uv * float2(viewZSize));
  const float viewZ = abs(PrimaryLinearViewZ.Load(int3(gbufferPos, 0)));

  // What the 3D skybox's camera drew, and nothing at all, has that camera's fog, in a
  // dispatch of its own (rayDown.w = 1).
  const bool sky = viewZ >= cb.rayRight.w || (SharedFlags.Load(int3(gbufferPos, 0)) & GEOMETRY_FLAGS_SKY_CAMERA) != 0;
  if (sky != (cb.rayDown.w > 0.0f))
  {
    return;
  }

  const float eps = 1e-5f;
  const float3 ray = (cb.rayCorner.xyz + uv.x * cb.rayRight.xyz + uv.y * cb.rayDown.xyz) * viewZ;
  const float rayLength = length(ray);
  const float cameraHeight = cb.rayCorner.w;
  const float surfaceHeight = cameraHeight + ray.z;
  const float travelled = max(rayLength + cb.k1.w, eps);

  // How much of the way lies below the bottom, between the two heights, and above the top.
  const float high = max(surfaceHeight, cameraHeight);
  const float low = min(surfaceHeight, cameraHeight);
  const float2 share = saturate((cb.k4.xy - low) / max(high - low, eps));
  const float below = travelled * share.x;
  const float between = travelled * share.y - below;
  const float above = travelled - travelled * share.y;

  const float2 climb = saturate(float2(high - low, low - cb.k4.x) * cb.k4.z) * cb.k0.z;
  const float amount = (between * climb.x / travelled * 0.5f + climb.y + cb.k0.x) * between
                     + above * cb.k0.y + below * cb.k0.x;
  const float coverage = (1.0f - exp2(-amount)) * cb.k0.w;

  const float towardsSun = saturate((dot(cb.k3.xyz, ray / max(rayLength, eps)) - cb.k2.w) * cb.k3.w);
  const float3 fogColor = cb.k1.xyz + cb.k2.xyz * towardsSun * towardsSun;

  const float4 color = InOutColor[pixelPos];
  InOutColor[pixelPos] = float4(lerp(color.rgb, fogColor, coverage), color.a);
}
