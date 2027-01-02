#include "rtx/pass/rtxpt/rtxpt_particles.slangh"

// The light volume at the point, blended between the cells around it. Beyond the grid it is the nearest cell's.
float3 lightAt(const float3 position)
{
  const float3 camera = args.cameraPosition;
  const uint level = min(gridLevel(camera, position), RTXPT_LAMP_GRID_LEVELS - 1);
  const float3 at = (position - gridCenter(camera, level)) / gridCellSize(level) + 0.5f * float(RTXPT_LAMP_GRID_WIDTH) - 0.5f;
  const float3 corner = floor(at);
  const float3 part = at - corner;
  float3 light = float3(0.0f);
  for (uint i = 0; i < 8; i++)
  {
    const int3 step = int3(i & 1, (i >> 1) & 1, i >> 2);
    const float3 weight = lerp(1.0f - part, part, float3(step));
    const int3 coord = clamp(int3(corner) + step, int3(0), int3(RTXPT_LAMP_GRID_WIDTH - 1));
    light += LightVolume[gridIndex(uint3(coord), level)].rgb * (weight.x * weight.y * weight.z);
  }
  return light;
}

[shader("vertex")]
ParticleVertex main(uint vertexId : SV_VertexID)
{
  const Surface surface = surfaces[draw.surfaceIndex];
  const uint3 idx = triangleIndices(surface, vertexId / 3);
  const uint index = idx[vertexId % 3];

  float3 corners[3];
  for (uint i = 0; i < 3; i++)
  {
    corners[i] = mul(surface.objectToWorld,
                     float4(loadFloat3(surface.positionBufferIndex, (idx[i] * uint(surface.positionStride) + surface.positionOffset) / 4), 1.0f));
  }
  const float3 position = corners[vertexId % 3];

  ParticleVertex result;
  result.toPoint = position - args.cameraPosition;
  result.normal = safeNormalize(cross(corners[1] - corners[0], corners[2] - corners[0]), float3(0.0f, 0.0f, 1.0f));
  const float4 inView = mul(cb.camera.translatedWorldToView, float4(result.toPoint, 1.0f));
  result.position = mul(cb.camera.viewToProjection, inView);
  result.position.z = 0.5f * result.position.w;   // always between near and far; the pixel shader compares the distance
  result.uv = surface.texcoordBufferIndex != BINDING_INDEX_INVALID ? loadTexcoord(surface, index) : float2(0.0f);
  result.color = surface.color0BufferIndex != BINDING_INDEX_INVALID ? loadVertexColor(surface, index) : float4(1.0f);
  result.light = float4(lightAt(position), result.position.w);
  result.fog = gameFog(result.toPoint, surface.isSkyCamera);
  return result;
}
