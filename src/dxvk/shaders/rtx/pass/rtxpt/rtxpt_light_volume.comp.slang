// The light that smoke would scatter in each cell of the grid around the camera: sun, sky and lamps, each with a shadow
// ray, averaged over the last frames. The particle pass reads it, so that no card of smoke asks for light itself.
// ponytail: smoke does not shade itself or the scene, and the light that the ground throws up is left out.

#define RTXPT_SCENE_ONLY
#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/rtxpt/rtxpt_args.h"
#include "rtx/pass/rtxpt/rtxpt_lamp.slangh"
#include "rtx/pass/composite/engine_fog.slangh"
#include "rtx/pass/atmosphere/atmosphere_common.slangh"
#include "rtx/pass/instance_definitions.h"
#include "rtx/utility/math.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/surface_material/opaque_surface_material_blending.slangh"
#include "rtx/external/rtxpt/PathTracer/Utils/NoiseAndSequences.hlsli"

layout(binding = RTXPT_BINDING_CONSTANTS)
ConstantBuffer<RtxptArgs> args;

layout(binding = RTXPT_BINDING_LAMP_GRID)
StructuredBuffer<uint2> LampGrid;

layout(binding = RTXPT_BINDING_LIGHT_VOLUME)
RWStructuredBuffer<float4> LightVolume;          // light, and how many frames are in it; then as many cells again, of where it comes from

layout(binding = RTXPT_BINDING_LIGHT_VOLUME_HISTORY)
StructuredBuffer<float4> LightVolumeHistory;

#include "rtx/pass/rtxpt/rtxpt_bridge.slangh"

static uint s_seed;

float nextRandom()
{
  s_seed = Hash32(s_seed);
  return Hash32ToFloat(s_seed);
}

bool isOpen(const float3 origin, const float3 direction, const float distance, const uint flags)
{
  RayDesc ray;
  ray.Origin = origin;
  ray.Direction = direction;
  ray.TMin = 0.0f;
  ray.TMax = distance;
  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> query;
  query.TraceRayInline(topLevelAS, flags, OBJECT_MASK_OPAQUE, ray);
  while (query.Proceed())
  {
    if (alphaTestHit((query.CandidateInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CandidateGeometryIndex(), query.CandidatePrimitiveIndex(),
                     query.CandidateTriangleBarycentrics(), origin + direction * query.CandidateTriangleRayT(), nextRandom()))
    {
      query.CommitNonOpaqueTriangleHit();
    }
  }
  return query.CommittedStatus() == COMMITTED_NOTHING;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint cell : SV_DispatchThreadID)
{
  const uint width = RTXPT_LAMP_GRID_WIDTH;
  const uint level = cell / (width * width * width);
  const int3 coord = int3(uint3(cell, cell / width, cell / (width * width)) % width);
  const float cellSize = gridCellSize(level);
  const float3 center = gridCenter(args.cameraPosition, level);
  s_seed = Hash32Combine(Hash32(cell), args.frameIdx);

  // The grid moves by whole cells, so a cell's past is another cell, exactly.
  const int3 before = coord + int3(round((center - gridCenter(args.previousCameraPosition, level)) / cellSize));
  float4 history = float4(0.0f);
  float3 historyToward = float3(0.0f);
  if (args.lightVolumeHasHistory != 0 && all(before >= 0) && all(before < int(width)))
  {
    history = LightVolumeHistory[gridIndex(uint3(before), level)];
    historyToward = LightVolumeHistory[gridIndex(uint3(before), level) + RTXPT_LAMP_GRID_CELLS].xyz;
  }

  const float3 up = float3(0.0f, cb.isZUp ? 0.0f : 1.0f, cb.isZUp ? 1.0f : 0.0f);
  const bool hasSky = cb.skyMode == 1 || cb.skyMode == 2;
  const uint samples = history.w < 4.0f ? 4 : 1;
  float3 light = float3(0.0f);
  float3 toward = float3(0.0f);   // the directions to it, times its brightness
  for (uint i = 0; i < samples; i++)
  {
    const float3 position = center + (float3(coord) + float3(nextRandom(), nextRandom(), nextRandom()) - 0.5f * float(width)) * cellSize;

    if (hasSky)
    {
      const AtmosphereSunSample sun = sampleAtmosphereSunLight(position, up, cb.atmosphereArgs, cb.isZUp);
      if (sun.valid && isOpen(position, getJitteredSunDirection(sun.direction, sun.coneAngle, nextRandom(), nextRandom()), 1000000.0f, RAY_FLAG_NONE))
      {
        light += sun.radiance / pi;   // as a white wall facing it
        toward += sun.direction * calcBt709Luminance(sun.radiance / pi);
      }

      // The game's sky colour, which goes through leaves (nextHit in rtxpt_pathtrace.slang)
      const float z = 1.0f - 2.0f * nextRandom();
      const float angle = nextRandom() * twoPi;
      const float ring = sqrt(max(0.0f, 1.0f - z * z));
      const float3 toSky = float3(ring * cos(angle), ring * sin(angle), z);
      if (isOpen(position, toSky, 1000000.0f, RAY_FLAG_CULL_NON_OPAQUE))
      {
        light += cb.atmosphereArgs.skyTint;
        toward += toSky * calcBt709Luminance(cb.atmosphereArgs.skyTint);
      }
    }

    if (args.useLampGrid != 0)
    {
      const uint2 pick = LampGrid[cell * RTXPT_LAMP_GRID_SLOTS + min(uint(nextRandom() * RTXPT_LAMP_GRID_SLOTS), RTXPT_LAMP_GRID_SLOTS - 1)];
      const float3 toLamp = asfloat(lights[pick.x].data0.xyz) - position;
      const float distance = length(toLamp);
      const float chance = asfloat(pick.y);
      if (chance > 0.0f && distance > 1e-3f && isOpen(position, toLamp / distance, distance * 0.99f, RAY_FLAG_NONE))
      {
        const float3 lamp = lampLight(lights[pick.x], toLamp) / chance;
        light += lamp;
        toward += toLamp / distance * calcBt709Luminance(lamp);
      }
    }
  }

  const float frames = min(history.w + 1.0f, 32.0f);
  LightVolume[cell] = float4(lerp(history.rgb, light / float(samples), 1.0f / frames), frames);
  LightVolume[cell + RTXPT_LAMP_GRID_CELLS] = float4(lerp(historyToward, toward / float(samples), 1.0f / frames), 0.0f);
}
