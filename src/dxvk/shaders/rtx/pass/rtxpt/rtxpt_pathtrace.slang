// The whole RTXPT frame: primary ray, bounces, shadow rays and the guides for ray reconstruction, in one pass.
// The path loop is RTXPT's PathTracerSample.hlsl, with the hit shaded here in place of a hit shader.

//!variant rtxpt_pathtrace.rgen

//!variant rtxpt_pathtrace_ser.rgen
//!>       RT_SHADER_EXECUTION_REORDERING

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

#include "rtx/pass/rtxpt/rtxpt_bridge.slangh"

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

  PathTracer::HandleHit(path, ray.Origin, ray.Direction, hitDistance, barycentrics, surfaceIndex, primitiveIndex, context);
}

[shader("raygeneration")]
void main()
{
  const uint2 pixelPos = DispatchRaysIndex().xy;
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

  // The game's fog in front of what the camera sees. ponytail: mirrors and bounces have none, as in the old renderer.
  path.SetL(float4(lerp(path.GetL().rgb, s_fog.rgb, s_fog.a), 1.0f));
  PathTracer::CommitPixel(path, context);
}
