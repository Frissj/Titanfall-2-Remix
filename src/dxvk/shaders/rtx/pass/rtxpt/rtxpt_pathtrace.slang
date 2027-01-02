// The whole RTXPT frame: primary ray, bounces, shadow rays and the guides for ray reconstruction, in one pass.
// The path loop is RTXPT's PathTracerSample.hlsl, with the hit shaded here in place of a hit shader.

//!variant rtxpt_pathtrace.rgen

//!variant rtxpt_pathtrace_ser.rgen
//!>       RT_SHADER_EXECUTION_REORDERING

//!variant rtxpt_pathtrace_cached.rgen
//!>       RTXPT_LIGHT_CACHE=2

//!variant rtxpt_pathtrace_ser_cached.rgen
//!>       RT_SHADER_EXECUTION_REORDERING
//!>       RTXPT_LIGHT_CACHE=2

//!variant rtxpt_light_cache_update.rgen
//!>       RTXPT_LIGHT_CACHE=1

//!end-variants

#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/rtxpt/rtxpt_args.h"
#include "rtx/pass/rtxpt/rtxpt_lamp.slangh"
#include "rtx/pass/composite/engine_fog.slangh"
#include "rtx/pass/atmosphere/atmosphere_common.slangh"
#include "rtx/pass/instance_definitions.h"
#include "rtx/utility/math.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/pass/post_fx/post_fx_motion_blur_geometry_flags.slangh"
#include "rtx/concept/camera/camera.slangh"
#include "rtx/concept/surface_material/opaque_surface_material_blending.slangh"

layout(binding = RTXPT_BINDING_SKY_PROBE)
SamplerCube<float3> SkyProbe;

layout(binding = RTXPT_BINDING_SKY_LIGHT)
Sampler2D<float4> SkyLight;

layout(rgba16f, binding = RTXPT_BINDING_COLOR_OUTPUT)
RWTexture2D<float4> ColorOutput;

layout(rg16f, binding = RTXPT_BINDING_MOTION_OUTPUT)
RWTexture2D<float2> MotionOutput;

layout(r32f, binding = RTXPT_BINDING_DEPTH_OUTPUT)
RWTexture2D<float> DepthOutput;

layout(rgb10_a2, binding = RTXPT_BINDING_ALBEDO_OUTPUT)
RWTexture2D<float4> AlbedoOutput;

layout(rgb10_a2, binding = RTXPT_BINDING_SPECULAR_OUTPUT)
RWTexture2D<float4> SpecularOutput;

layout(rgba16f, binding = RTXPT_BINDING_NORMAL_OUTPUT)
RWTexture2D<float4> NormalOutput;

layout(r8, binding = RTXPT_BINDING_ROUGHNESS_OUTPUT)
RWTexture2D<float> RoughnessOutput;

layout(r16f, binding = RTXPT_BINDING_DISOCCLUSION_OUTPUT)
RWTexture2D<float> DisocclusionOutput;

layout(r16ui, binding = RTXPT_BINDING_SHARED_FLAGS_OUTPUT)
RWTexture2D<uint16_t> SharedFlagsOutput;   // GEOMETRY_FLAGS_*, for the game's colour correction

layout(r8ui, binding = RTXPT_BINDING_SURFACE_FLAGS_OUTPUT)
RWTexture2D<uint> SurfaceFlagsOutput;      // for the gun's effects and the motion blur

layout(r32f, binding = RTXPT_BINDING_LINEAR_VIEW_Z)
RWTexture2D<float> LinearViewZOutput;      // for the particles and the post effects

layout(binding = RTXPT_BINDING_CONSTANTS)
ConstantBuffer<RtxptArgs> args;

layout(binding = RTXPT_BINDING_LAMP_GRID)
StructuredBuffer<uint2> LampGrid;

layout(binding = RTXPT_BINDING_LIGHT_VOLUME)
StructuredBuffer<float4> LightVolume;

#if RTXPT_LIGHT_CACHE
#include "sharc/include/SharcTypes.h"

layout(binding = RTXPT_BINDING_SHARC_HASH_ENTRIES)
RWStructuredBuffer<uint64_t> SharcHashEntriesBuffer;

layout(binding = RTXPT_BINDING_SHARC_ACCUMULATION)
RWStructuredBuffer<SharcAccumulationData> SharcAccumulationBuffer;

layout(binding = RTXPT_BINDING_SHARC_RESOLVED)
RWStructuredBuffer<SharcPackedData> SharcResolvedBuffer;

layout(binding = RTXPT_BINDING_SHARC_COUNTERS)
RWStructuredBuffer<uint> SharcUpdateCounters;

static uint s_surfacesHit = 0;
#endif

#include "rtx/pass/rtxpt/rtxpt_bridge.slangh"
#include "rtx/pass/rtxpt/rtxpt_light_at.slangh"

// What a reflection sees of the particles and see-through sheets in front of what it hits. The ray finds them in any
// order, so together they cover what they would in the right one, and show the average of their colours.
// ponytail: sheets that move or fade by formulas of their own (shields, unlit sheets) show their plain texture.
void crossSheets(inout PathState path, RayDesc ray, const float hitDistance)
{
  float3 lit = float3(0.0f);
  float3 glow = float3(0.0f);
  float cover = 0.0f;
  float through = 1.0f;
  float middle = 0.0f;
  const float firstDistance = length(ray.Origin - args.cameraPosition);

  ray.TMax = hitDistance;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_OPAQUE> query;
  query.TraceRayInline(unorderedTLAS, RAY_FLAG_NONE, OBJECT_MASK_UNORDERED_ALL_GEOMETRY, ray);
  for (uint left = 64; left > 0 && query.Proceed() && through > 0.01f; left--)
  {
    const Surface surface = surfaces[(query.CandidateInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CandidateGeometryIndex()];
    if (surface.isDecal)
    {
      continue;
    }
    const float distance = query.CandidateTriangleRayT();
    const uint primitiveIndex = query.CandidatePrimitiveIndex();
    const float2 barycentrics = query.CandidateTriangleBarycentrics();
    const OpaqueSurfaceMaterial material = reinterpret<OpaqueSurfaceMaterial>(surfaceMaterials[surface.surfaceMaterialIndex]);
    float3 body, own;
    float opacity;
    SubsurfaceMaterial layer2 = (SubsurfaceMaterial)0;
    if (materialHasLook(material))
    {
      layer2 = reinterpret<SubsurfaceMaterial>(surfaceMaterialExtensions[uint(material.cloudMaskTextureIndex)]);
    }
    if (float(layer2.maxSampleRadius) == -16384.0f)   // kFireCard in rtxpt_particles_fragment.frag.slang, where the formula is explained
    {
      const SubsurfaceMaterial layer1 = reinterpret<SubsurfaceMaterial>(surfaceMaterialExtensions[uint(material.screenSpaceEmissiveMaskTextureIndex)]);
      const SamplerState textureSampler = samplers[nonuniformEXT(uint(material.samplerIndex))];
      const uint3 idx = triangleIndices(surface, primitiveIndex);
      const float3 bary = float3(1.0f - barycentrics.x - barycentrics.y, barycentrics);
      // A buffer or texture that is not there must not be read: the GPU stops.
      if (surface.texcoordBufferIndex == BINDING_INDEX_INVALID || material.albedoOpacityTextureIndex == BINDING_INDEX_INVALID)
      {
        continue;
      }
      const float2 uv = loadTexcoord(surface, idx.x) * bary.x + loadTexcoord(surface, idx.y) * bary.y + loadTexcoord(surface, idx.z) * bary.z;
      float4 vertexColor = float4(1.0f);
      if (surface.color0BufferIndex != BINDING_INDEX_INVALID)
      {
        vertexColor = loadVertexColor(surface, idx.x) * bary.x + loadVertexColor(surface, idx.y) * bary.y + loadVertexColor(surface, idx.z) * bary.z;
      }
      float4 color = textures[nonuniformEXT(uint(material.albedoOpacityTextureIndex))].SampleLevel(textureSampler, uv, 1.0f);
      if (layer2.subsurfaceTransmittanceTextureIndex != BINDING_INDEX_INVALID)
      {
        color.rgb = textures[nonuniformEXT(uint(layer2.subsurfaceTransmittanceTextureIndex))].SampleLevel(textureSampler, float2(color.a), 0).rgb;
      }
      opacity = saturate(color.a * vertexColor.a);
      const float3 all = color.rgb * vertexColor.rgb * vertexColor.rgb * float3(layer1.volumetricAttenuationCoefficient);
      const bool additive = float(layer2.volumetricAnisotropy) > 0.0f;
      body = additive ? float3(0.0f) : all / max(max(all.r, max(all.g, all.b)), 1.0f);
      own = (all - body) * opacity;
      body *= opacity;
      opacity = additive ? 0.0f : opacity;
    }
    else
    {
      const GamePoint hit = loadPoint(surface, primitiveIndex, barycentrics, ray.Direction,
                                      2.0f * cb.screenSpacePixelSpreadHalfAngle * (firstDistance + distance), false);
      if (isClipped(surface, hit.position, 0.5f))
      {
        continue;
      }
      const GameMaterial found = loadMaterial(surface, hit);
      const bool isLight = surfaceIsEngineAdditive(surface) || surface.isAdditiveBlend || surface.isEmissiveBlend;
      body = isLight ? float3(0.0f) : found.albedo * found.colorOpacity;
      own = (found.emission + (isLight ? found.albedo : float3(0.0f))) * found.opacity;
      opacity = isLight ? 0.0f : found.opacity;
    }
    lit += body;
    glow += own;
    cover += opacity;
    middle += opacity * distance;
    through *= 1.0f - opacity;
  }

  if (cover == 0.0f && all(glow == 0.0f))
  {
    return;
  }
  float3 light = glow * sqrt(through);   // half of what covers is in front of it, on average
  if (cover > 0.0f)
  {
    light += lit * lightAt(ray.Origin + ray.Direction * (middle / cover)) * ((1.0f - through) / cover);
  }
  path.SetL(path.GetL() + float4(path.GetThp() * light, 0.0f));
  path.SetThp(path.GetThp() * through);
}

void nextHit(inout PathState path, const PathTracer::WorkingContext context)
{
  const RayDesc ray = path.getScatterRay().toRayDesc();
  // The 3D skybox's geometry is in the portal group, for the camera alone.
  const uint mask = s_isPrimaryRay ? OBJECT_MASK_OPAQUE | OBJECT_MASK_VIEWMODEL | OBJECT_MASK_PORTAL : OBJECT_MASK_OPAQUE;

  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
  // The game's sky light goes through leaves (see isEngineSkyLit in integrator_indirect.slangh).
  // ponytail: leaves right next to a surface do not shade it, which the game does on screen with HBAO.
  const float pdf = path.GetBsdfScatterPdf();
  s_seesEngineSky = !s_isPrimaryRay && (cb.skyMode == 1 || cb.skyMode == 2) && pdf > 0.0f && pdf <= 1.001f / K_PI;
  query.TraceRayInline(topLevelAS, s_seesEngineSky ? RAY_FLAG_CULL_NON_OPAQUE : RAY_FLAG_NONE, mask, ray);
  uint seed = Hash32Combine(Hash32(path.GetId()), cb.frameIdx * 64 + path.getVertexIndex() * 2);
  while (query.Proceed())
  {
    seed = Hash32(seed);
    if (alphaTestHit((query.CandidateInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CandidateGeometryIndex(), query.CandidatePrimitiveIndex(),
                     query.CandidateTriangleBarycentrics(), ray.Origin + ray.Direction * query.CandidateTriangleRayT(), Hash32ToFloat(seed)))
    {
      query.CommitNonOpaqueTriangleHit();
    }
  }

  // 10: a roughness of about 0.4. Whatever is rougher shows no smoke that anyone could tell.
  if (!RTXPT_SHARC_TRAIN && args.hasParticles != 0 && path.getVertexIndex() == 1 && (pdf == 0.0f || pdf > 10.0f))
  {
    crossSheets(path, ray, query.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? query.CommittedRayT() : ray.TMax);
  }

  if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
  {
    PathTracer::HandleMiss(path, ray.Origin, ray.Direction, kMaxRayTravel, context);
    return;
  }

  const float hitDistance = query.CommittedRayT();
  const float2 barycentrics = query.CommittedTriangleBarycentrics();
  const uint surfaceIndex = (query.CommittedInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CommittedGeometryIndex();
  const uint primitiveIndex = query.CommittedPrimitiveIndex();

  // A painted backdrop is the sky, and the sky's light is not the painting's.
  if (s_seesEngineSky && (reinterpret<OpaqueSurfaceMaterial>(surfaceMaterials[surfaces[surfaceIndex].surfaceMaterialIndex]).flags
                          & OPAQUE_SURFACE_MATERIAL_FLAG_BAKED_ALBEDO_AS_EMISSIVE) != 0)
  {
    PathTracer::HandleMiss(path, ray.Origin, ray.Direction, kMaxRayTravel, context);
    return;
  }

#ifdef RT_SHADER_EXECUTION_REORDERING
  if (path.hasFlag(PathFlags::enableThreadReorder))
  {
    ReorderThread(path.isTerminatingAtNextBounce() ? 1u : 0u, 1u);
  }
#endif

#if RTXPT_SHARC_TRAIN
  s_surfacesHit++;
#endif
  PathTracer::HandleHit(path, ray.Origin, ray.Direction, hitDistance, barycentrics, surfaceIndex, primitiveIndex, context);
}

[shader("raygeneration")]
void main()
{
#if RTXPT_SHARC_TRAIN
  if (any(DispatchRaysIndex().xy % args.lightCacheStep != 0))
  {
    return;
  }
  // One path for every block of pixels, through another pixel of it each frame
  const uint2 pixelPos = Sharc::calculateQueryPixelCoordinate(DispatchRaysIndex().xy, cb.sharcArgs);
#else
  const uint2 pixelPos = DispatchRaysIndex().xy;
#endif
  s_pixel = pixelPos;
  s_isPrimaryRay = true;
  s_sun.valid = false;
  if (cb.skyMode == 1 || cb.skyMode == 2)
  {
    s_sun = sampleAtmosphereSunLight(cameraGetWorldPosition(cb.camera), float3(0.0f, cb.isZUp ? 0.0f : 1.0f, cb.isZUp ? 1.0f : 0.0f),
                                     cb.atmosphereArgs, cb.isZUp);
  }

  PathState path = PathTracer::EmptyPathInitialize(pixelPos, 2.0f * cb.screenSpacePixelSpreadHalfAngle);
  const float3 direction = cameraPixelCoordinateToDirection(cb.camera, pixelPos).worldDirection;
  PathTracer::SetupPathPrimaryRay(path, Ray::make(cameraGetWorldPosition(cb.camera), direction));

  const PathTracer::WorkingContext context = Bridge::GetWorkingContext();
  PathTracer::StartPixel(path, context);

  while (path.isActive())
  {
    nextHit(path, context);
    s_isPrimaryRay = false;
  }

#if RTXPT_SHARC_TRAIN
  const uint records = WaveActiveSum(s_surfacesHit);
  const uint paths = WaveActiveCountBits(true);
  if (WaveIsFirstLane())
  {
    InterlockedAdd(SharcUpdateCounters[SHARC_UPDATE_COUNTER_RECORDS], records);
    InterlockedAdd(SharcUpdateCounters[SHARC_UPDATE_COUNTER_PATHS], paths);
  }
#endif

  // The game's fog in front of what the camera sees. ponytail: mirrors and bounces have none, as in the old renderer.
  path.SetL(float4(lerp(path.GetL().rgb, s_fog.rgb, s_fog.a), 1.0f));
  PathTracer::CommitPixel(path, context);
}
