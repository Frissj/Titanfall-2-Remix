/*
* Puts the game's own particle draws over the picture, and writes this frame's depth in the
* game's terms for the next frame's particles to be tested against (see rtx_game_particles.h).
*/
#include "rtx/pass/post_fx/post_fx.h"

layout(binding = POST_FX_GAME_PARTICLES_LAYER_INPUT)
Texture2D<float4> ParticleLayer;

layout(binding = POST_FX_GAME_PARTICLES_PRIMARY_LINEAR_VIEW_Z_INPUT)
Texture2D<float> PrimaryLinearViewZ;

layout(binding = POST_FX_GAME_PARTICLES_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> InOutColor;

layout(binding = POST_FX_GAME_PARTICLES_SCENE_DEPTH_OUTPUT)
RWTexture2D<float> SceneDepth;

layout(push_constant)
ConstantBuffer<PostFxGameParticlesArgs> cb;

[shader("compute")]
[numthreads(POST_FX_TILE_SIZE, POST_FX_TILE_SIZE, 1)]
void main(uint2 pixelPos : SV_DispatchThreadID)
{
  if (cb.hasParticles != 0 && all(pixelPos < cb.imageSize))
  {
    const float2 uv = (float2(pixelPos) + 0.5f) / float2(cb.imageSize);
    const float4 particles = ParticleLayer.Load(int3(int2(uv * float2(cb.layerSize)), 0));

    InOutColor[pixelPos] = float4(InOutColor[pixelPos].rgb * particles.a + particles.rgb, InOutColor[pixelPos].a);
  }

  if (all(pixelPos < cb.layerSize))
  {
    const float2 uv = (float2(pixelPos) + 0.5f) / float2(cb.layerSize);
    const float distance = abs(PrimaryLinearViewZ.Load(int3(int2(uv * float2(cb.viewZSize)), 0)));

    SceneDepth[pixelPos] = clamp(cb.viewportMaxZ - cb.zNear / max(distance, cb.zNear), 0.0f, 1.0f);
  }
}
