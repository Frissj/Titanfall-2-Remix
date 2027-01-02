#include "rtx/pass/rtxpt/rtxpt_particles.slangh"
#include "rtx/pass/rtxpt/rtxpt_light_at.slangh"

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
