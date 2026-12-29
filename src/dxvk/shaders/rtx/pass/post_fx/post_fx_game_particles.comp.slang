/*
* Puts the game's own particle draws over the picture, and writes this frame's depth in the
* game's terms for the next frame's particles to be tested against (see rtx_game_particles.h).
*/
#include "rtx/pass/post_fx/post_fx.h"
#include "rtx/pass/post_fx/post_fx_motion_blur_geometry_flags.slangh"

layout(binding = POST_FX_GAME_PARTICLES_LAYER_INPUT)
Texture2D<float4> ParticleLayer;

layout(binding = POST_FX_GAME_PARTICLES_PRIMARY_LINEAR_VIEW_Z_INPUT)
Texture2D<float> PrimaryLinearViewZ;

layout(binding = POST_FX_GAME_PARTICLES_COLOR_INPUT_OUTPUT)
RWTexture2D<float4> InOutColor;

layout(binding = POST_FX_GAME_PARTICLES_SCENE_DEPTH_OUTPUT)
RWTexture2D<float> SceneDepth;

layout(binding = POST_FX_GAME_PARTICLES_PRIMARY_SURFACE_FLAGS_INPUT)
Texture2D<uint> PrimarySurfaceFlags;

layout(binding = POST_FX_GAME_PARTICLES_GUN_FLASH_INPUT)
Texture2D<float4> GunFlashLayer;

layout(binding = POST_FX_GAME_PARTICLES_GUN_SMOKE_INPUT)
Texture2D<float4> GunSmokeLayer;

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

    // The game's outline shader divides by the game's exposure. That is 0 until its clock has run, so a level that
    // starts paused gives black / 0 here: it blacked out every tile an outline touched.
    if (!any(isnan(particles)) && !any(isinf(particles)))
    {
      InOutColor[pixelPos] = float4(InOutColor[pixelPos].rgb * particles.a + particles.rgb, InOutColor[pixelPos].a);
    }
  }

  if ((cb.gunFlash > 0.0f || cb.gunSmokeDistance > 0.0f) && all(pixelPos < cb.imageSize))
  {
    const float2 uv = (float2(pixelPos) + 0.5f) / float2(cb.imageSize);
    const int3 scenePixel = int3(int2(uv * float2(cb.viewZSize)), 0);

    // Nothing but the gun can be in front of its effects: the game keeps the nearest depths for the two of them.
    const bool isGun = motionBlurSurfaceFlagsReadFromGBuffer(PrimarySurfaceFlags.Load(scenePixel)).isViewModel;
    const float distance = isGun ? abs(PrimaryLinearViewZ.Load(scenePixel)) : 1e30f;
    float3 color = InOutColor[pixelPos].rgb;

    if (distance >= cb.gunSmokeDistance && cb.gunSmokeDistance > 0.0f)
    {
      const float4 smoke = GunSmokeLayer.Load(int3(int2(uv * float2(cb.layerSize)), 0));
      color = color * smoke.a + smoke.rgb;
    }

    const float2 flashUv = cb.gunFlashMiddle + (uv - cb.gunFlashMiddle) / max(cb.gunFlashScale, 1.0f);

    if (distance >= cb.gunFlashDistance && cb.gunFlash > 0.0f && all(flashUv >= 0.0f) && all(flashUv < 1.0f))
    {
      const float4 flash = GunFlashLayer.Load(int3(int2(flashUv * float2(cb.layerSize)), 0));
      color = color * lerp(1.0f, flash.a, cb.gunFlash) + flash.rgb * cb.gunFlash;
    }

    InOutColor[pixelPos] = float4(color, InOutColor[pixelPos].a);
  }

  if (all(pixelPos < cb.layerSize))
  {
    const float2 uv = (float2(pixelPos) + 0.5f) / float2(cb.layerSize);
    const int3 scenePixel = int3(int2(uv * float2(cb.viewZSize)), 0);
    const float distance = abs(PrimaryLinearViewZ.Load(scenePixel));

    // The gun hides the back of its own muzzle flash only if both are in the gun camera's depths.
    const bool isGun = cb.gunViewportMaxZ > 0.0f && motionBlurSurfaceFlagsReadFromGBuffer(PrimarySurfaceFlags.Load(scenePixel)).isViewModel;
    const float zNear = isGun ? cb.gunZNear : cb.zNear;
    const float viewportMaxZ = isGun ? cb.gunViewportMaxZ : cb.viewportMaxZ;

    SceneDepth[pixelPos] = clamp(viewportMaxZ - zNear / max(distance, zNear), 0.0f, 1.0f);
  }
}
