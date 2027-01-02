#include "rtx/pass/rtxpt/rtxpt_particles.slangh"
#include "rtx/pass/rtxpt/rtxpt_light_at.slangh"

// How far the ray gets, as a part of its length
float reach(const float3 position, const float3 direction, const float length)
{
  RayDesc ray;
  ray.Origin = position;
  ray.Direction = direction;
  ray.TMin = 0.5f;
  ray.TMax = length;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_NON_OPAQUE> query;
  query.TraceRayInline(topLevelAS, RAY_FLAG_NONE, OBJECT_MASK_OPAQUE, ray);
  query.Proceed();
  return query.CommittedStatus() == COMMITTED_NOTHING ? 1.0f : query.CommittedRayT() / length;
}

// A cell of the light volume is larger than a Titan's cockpit, so the light in it goes through the hull. Rays as long as a
// cell find what is that near to a surface: one to the light, and four for what comes from around. See lightOn.
float2 openTo(const float3 position, const float3 normal)
{
  float3 toward;
  lightAt(position, toward);
  const float length = gridCellSize(0);
  const float3 side = normalize(cross(normal, abs(normal.z) < 0.9f ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f)));
  const float3 other = cross(normal, side);
  const float around = reach(position, normalize(normal + side), length) + reach(position, normalize(normal - side), length)
                     + reach(position, normalize(normal + other), length) + reach(position, normalize(normal - other), length);
  return float2(dot(toward, normal) > 0.0f && reach(position, normalize(toward), length) == 1.0f ? 1.0f : 0.0f, 0.25f * around);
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
  if (surface.normalBufferIndex != BINDING_INDEX_INVALID && !surface.isParticle)
  {
    // The mesh's own, as the game's fades and light use, on the side that the triangle faces
    const float3 own = loadNormal(surface, index, result.normal);
    result.normal = dot(own, result.normal) < 0.0f ? -own : own;
  }
  const float4 inView = mul(cb.camera.translatedWorldToView, float4(result.toPoint, 1.0f));
  result.position = mul(cb.camera.viewToProjection, inView);
  result.position.z = 0.5f * result.position.w;   // always between near and far; the pixel shader compares the distance
  result.uv = surface.texcoordBufferIndex != BINDING_INDEX_INVALID ? loadTexcoord(surface, index) : float2(0.0f);
  result.color = surface.color0BufferIndex != BINDING_INDEX_INVALID ? loadVertexColor(surface, index) : float4(1.0f);
  result.light = float4(lightAt(position), result.position.w);
  result.open = surface.isParticle || gridLevel(args.cameraPosition, position) != 0
              ? float2(1.0f) : openTo(position, dot(result.normal, result.toPoint) > 0.0f ? -result.normal : result.normal);
  result.fog = gameFog(result.toPoint, surface.isSkyCamera);
  return result;
}
