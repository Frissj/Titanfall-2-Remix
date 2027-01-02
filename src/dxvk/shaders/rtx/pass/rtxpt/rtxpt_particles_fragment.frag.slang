#include "rtx/pass/rtxpt/rtxpt_particles.slangh"
#include "rtx/pass/rtxpt/rtxpt_light_at.slangh"

layout(binding = RTXPT_BINDING_SKY_PROBE)
SamplerCube<float3> SkyProbe;

// The kinds of sheet, by the mark in their second extension. The formulas are those of
// opaque_surface_material_interaction.slangh, the fields are listed in rtx_uv_distortion.h.
static const float kFireCard = -16384.0f;
static const float kUnlitSheet = -2048.0f;
static const float kLitLayer = -4096.0f;
static const float kGlowLayer = -8192.0f;
static const float kShield = -32768.0f;
static const float kTwoTextures = -1536.0f;

// What a pixel of a sheet does to the picture.
struct Sheet
{
  float3 lit;      // what the light falls on, times the cover
  float3 glow;
  float cover;
};

float4 readOr(const uint index, const SamplerState textureSampler, const float2 uv, const float4 otherwise)
{
  return index != BINDING_INDEX_INVALID ? textures[index].Sample(textureSampler, uv) : otherwise;
}

// The coordinates of a distortion texture, which are relative to the mesh's own.
float2 layerCoordinates(const SubsurfaceMaterial layer, const float2 uv)
{
  return float2(dot(uv, float2(layer.volumetricAttenuationCoefficient.xy)),
                dot(uv, float2(layer.volumetricAttenuationCoefficient.z, layer.singleScatteringAlbedo.x)))
       + float2(layer.singleScatteringAlbedo.yz) * cb.screenSpaceEmissiveTime;
}

float2 layerOffset(const SubsurfaceMaterial layer, const SamplerState textureSampler, const float2 uv)
{
  return (readOr(uint(layer.subsurfaceTransmittanceTextureIndex), textureSampler, layerCoordinates(layer, uv), float4(0.5f)).xy * 2.0f - 1.0f)
       * float2(layer.volumetricAnisotropy, layer.maxSampleRadius);
}

float brightestOf(const float3 color) { return max(color.r, max(color.g, color.b)); }

float3 limitLight(const float3 color)
{
  const float most = max(cb.tf2FogMisc.y, 1.0f);   // c_maxLightingValue
  return color * (most / max(brightestOf(color), most));
}

// What glass mirrors: one ray, and the light volume at what it hits. Nothing here is random, so nothing needs a denoiser.
// ponytail: always sharp, and lit by the volume alone, so a mirrored wall has no sharp shadows and no reflections.
float3 mirrored(const float3 position, const float3 direction)
{
  RayDesc ray;
  ray.Origin = position;
  ray.Direction = direction;
  ray.TMin = 0.5f;
  ray.TMax = 1000000.0f;
  RayQuery<RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_CULL_BACK_FACING_TRIANGLES> query;
  query.TraceRayInline(topLevelAS, RAY_FLAG_NONE, OBJECT_MASK_OPAQUE, ray);
  while (query.Proceed())
  {
    if (alphaTestHit((query.CandidateInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CandidateGeometryIndex(), query.CandidatePrimitiveIndex(),
                     query.CandidateTriangleBarycentrics(), position + direction * query.CandidateTriangleRayT(), 0.5f))
    {
      query.CommitNonOpaqueTriangleHit();
    }
  }
  if (query.CommittedStatus() != COMMITTED_TRIANGLE_HIT)
  {
    return cb.skyBrightness * SkyProbe.SampleLevel(direction, 0);
  }
  const Surface surface = surfaces[(query.CommittedInstanceID() & CUSTOM_INDEX_SURFACE_MASK) + query.CommittedGeometryIndex()];
  const GamePoint hit = loadPoint(surface, query.CommittedPrimitiveIndex(), query.CommittedTriangleBarycentrics(), direction,
                                  2.0f * cb.screenSpacePixelSpreadHalfAngle * (length(position - args.cameraPosition) + query.CommittedRayT()), false);
  const GameMaterial found = loadMaterial(surface, hit);
  const float3 normal = dot(found.shadingNormal, direction) > 0.0f ? -found.shadingNormal : found.shadingNormal;
  return (found.albedo + found.specular) * lightOn(hit.position, normal, float2(1.0f)) + found.emission;
}

// Two glowing textures (TwoTextureLook in d3d11_rtx.cpp): a robot's weak points, and the third layer of an energy shield.
Sheet twoTextures(const Surface surface, const OpaqueSurfaceMaterial material, const SubsurfaceMaterial glow1, const SubsurfaceMaterial glow2,
                  const SamplerState textureSampler, const ParticleVertex input, const float edge)
{
  const float edge2 = edge * edge;
  const float2 fresnelScale = float2(glow2.volumetricAnisotropy, material.screenSpaceEmissiveTranslate.y);
  const float fresnel1 = float(glow2.singleScatteringAlbedo.z) + fresnelScale.x * edge2 * lerp(1.0f, edge2, float(glow1.volumetricAnisotropy));
  const float fresnel2 = float(material.screenSpaceEmissiveTranslate.x) + fresnelScale.y * edge2 * lerp(1.0f, edge2, float(glow1.maxSampleRadius));
  const uint mode = any(fresnelScale != 0.0f) ? 0u : uint(max(float(glow1.maxSampleRadius), 0.0f) + 0.5f);   // TwoTextureMode
  const bool covers = (mode & 4u) != 0u;
  const bool solid = (mode & 8u) != 0u;
  const float2 moveX = float2(material.screenSpaceEmissiveMatRow0);
  const float2 moveY = float2(material.screenSpaceEmissiveMatRow1);
  const float time = float(surface.tFactor >> 24) / 256.0f;

  // The second texture lies on the screen: its coordinates are pixels, over the height of the picture.
  float2 at = input.position.xy / float(cb.camera.resolution.y) * cb.upscaleFactor.y;
  float2 uv2 = float2(dot(at, moveX), dot(at, moveY) + time);
  if ((mode & 1u) != 0u)
  {
    // Or on the mesh. The first texture has moved from the mesh's own coordinates: go back to those.
    const float2x4 moved = surface.textureTransform;
    const float2 rowX = moved[0].xy;
    const float2 rowY = moved[1].xy;
    const float area = rowX.x * rowY.y - rowX.y * rowY.x;
    const float2 offset = (input.uv - float2(moved[0].z + moved[0].w, moved[1].z + moved[1].w)) * (abs(area) > 1e-6f ? 1.0f / area : 0.0f);
    at = float2(dot(offset, float2(rowY.y, -rowX.y)), dot(offset, float2(-rowY.x, rowX.x)));
    const float2 direction = (mode & 16u) == 0u ? float2(0.0f, 1.0f) : float2(1.0f, (mode & 32u) != 0u ? 1.0f : (mode & 64u) != 0u ? -1.0f : 0.0f);
    uv2 = float2(dot(at, moveX), dot(at, moveY)) + direction * (covers ? 0.0f : time);
  }
  const float4 first = readOr(uint(material.albedoOpacityTextureIndex), textureSampler, input.uv, float4(0.0f));
  const float4 second = readOr(uint(glow2.subsurfaceTransmittanceTextureIndex), textureSampler, uv2, float4(0.0f));
  const float3 layer1 = first.rgb * (solid ? 1.0f : first.a) * float3(glow1.volumetricAttenuationCoefficient);
  const float3 layer2 = second.rgb * (solid ? 1.0f : second.a) * float3(glow1.singleScatteringAlbedo);
  const float3 root = float3((surface.tFactor >> 16) & 0xFF, (surface.tFactor >> 8) & 0xFF, surface.tFactor & 0xFF) / 255.0f;
  const float3 sum = ((mode & 2u) != 0u ? layer1 * layer2 : layer1 * fresnel1 * fresnel1 + layer2 * fresnel2 * fresnel2) * (root * root * 50.0f);

  Sheet sheet;
  sheet.lit = float3(0.0f);
  sheet.glow = clamp(covers || solid ? sum : sum * brightestOf(sum), float3(0.0f), float3(5.0f));
  // The bright line where a shield meets the ground or a wall, as shieldEdgeGlow
  const float reach = float(glow2.singleScatteringAlbedo.x);
  if (reach > 0.0f)
  {
    const int2 pixel = clamp(int2(input.position.xy * cb.upscaleFactor + args.jitter), int2(0), int2(cb.camera.resolution) - 1);
    const float scene = abs(SceneViewZ.Load(int3(pixel, 0)));
    // Nothing for what is in front, which the edges of it would show (see visibility, and the margin there)
    const float behind = input.light.w < scene * 1.005f ? max(scene - input.light.w, 0.0f) : reach;
    sheet.glow += min(root * root * 25.0f * float3(glow2.volumetricAttenuationCoefficient)
                      * pow(1.0f - saturate(behind / reach), max(float(glow2.singleScatteringAlbedo.y), 1e-3f)), float3(5.0f));
  }
  sheet.cover = solid ? 1.0f : covers ? saturate(first.a * second.a * float(material.screenSpaceEmissiveTranslate.x) * float(surface.tFactor >> 24) / 255.0f) : 0.0f;
  return sheet;
}

// How much of the point is in front of the scene. A particle fades out just before it; a sheet may lie right on it.
// The scene is at the resolution before upscaling, so the answers of the four pixels around this one are blended, without
// the jitter (EngineColors does too).
float visibility(const float2 pixel, const float viewZ, const bool isParticle)
{
  const float2 at = pixel * cb.upscaleFactor + args.jitter - 0.5f;
  const int2 corner = int2(floor(at));
  const float2 part = at - float2(corner);
  const int2 last = int2(cb.camera.resolution) - 1;
  const float softness = uint16BitsToF32(cb.particleSoftnessFactor);
  float4 shown;
  for (uint i = 0; i < 4; i++)
  {
    const float scene = abs(SceneViewZ.Load(int3(clamp(corner + int2(i & 1, i >> 1), int2(0), last), 0)));
    shown[i] = isParticle ? saturate((scene - viewZ) / max(scene * softness, 1e-3f)) : viewZ < scene * 1.005f ? 1.0f : 0.0f;
  }
  return lerp(lerp(shown.x, shown.y, part.x), lerp(shown.z, shown.w, part.x), part.y);
}

[shader("fragment")]
float4 main(ParticleVertex input) : SV_Target0
{
  const Surface surface = surfaces[draw.surfaceIndex];
  const float shown = visibility(input.position.xy, input.light.w, surface.isParticle);
  // Behind the scene, and so are the neighbours that texture reads compare with.
  if (shown + abs(ddx_fine(shown)) + abs(ddy_fine(shown)) == 0.0f)
  {
    discard;   // and not a clear pixel: the blending costs more than this whole shader
  }
  const OpaqueSurfaceMaterial material = reinterpret<OpaqueSurfaceMaterial>(surfaceMaterials[surface.surfaceMaterialIndex]);
  const SamplerState textureSampler = samplers[uint(material.samplerIndex)];
  const bool hasLook = materialHasLook(material);
  SubsurfaceMaterial layer1 = (SubsurfaceMaterial)0;
  SubsurfaceMaterial layer2 = (SubsurfaceMaterial)0;
  if (hasLook)
  {
    layer1 = reinterpret<SubsurfaceMaterial>(surfaceMaterialExtensions[uint(material.screenSpaceEmissiveMaskTextureIndex)]);
    layer2 = reinterpret<SubsurfaceMaterial>(surfaceMaterialExtensions[uint(material.cloudMaskTextureIndex)]);
  }
  const float look = float(layer2.maxSampleRadius);
  float3 lightHere = input.light.rgb;
  const bool flows = hasLook && look > -512.0f;
  const bool isGlowSheet = flows && material.normalTextureIndex == BINDING_INDEX_INVALID && material.emissiveColorTextureIndex != BINDING_INDEX_INVALID;
  const float edge = saturate(1.0f - abs(dot(input.toPoint, normalize(input.normal))) / max(length(input.toPoint), 1e-3f));

  Sheet sheet = (Sheet)0;
  if (hasLook && look == kFireCard)
  {
    // A particle, as the game's sprite shaders and fireCardInteractionCreate: texture, or the ramp's colour at the
    // texture's alpha, times brightness and the point's colour squared, times both alphas. An additive card covers nothing.
    float4 color = readOr(uint(material.albedoOpacityTextureIndex), textureSampler, input.uv, float4(0.0f));
    if (layer2.subsurfaceTransmittanceTextureIndex != BINDING_INDEX_INVALID)
    {
      color.rgb = textures[uint(layer2.subsurfaceTransmittanceTextureIndex)].SampleLevel(textureSampler, float2(color.a), 0).rgb;
    }
    const float alpha = saturate(color.a * input.color.a);
    const float3 body = color.rgb * input.color.rgb * input.color.rgb * float3(layer1.volumetricAttenuationCoefficient);
    const bool additive = float(layer2.volumetricAnisotropy) > 0.0f;
    // Up to white it is smoke or dust, which the light falls on. What is brighter is its own light.
    const float3 smoke = additive ? float3(0.0f) : body / max(brightestOf(body), 1.0f);
    sheet.lit = smoke * alpha;
    sheet.glow = (body - smoke) * alpha;
    sheet.cover = additive ? 0.0f : alpha;
  }
  else if (hasLook && look == kTwoTextures)
  {
    sheet = twoTextures(surface, material, layer1, layer2, textureSampler, input, edge);
  }
  else
  {
    // Where each texture is read: this is applyUvDistortion, with the offsets of the kinds that flow.
    float2 uv = input.uv;
    float2 uv2 = input.uv;
    float mask = 1.0f;
    float3 glowMask = float3(1.0f);
    if (hasLook)
    {
      const float2 own = input.uv - float2(material.screenSpaceEmissiveTranslate);
      uv = own + float2(material.screenSpaceEmissiveTranslate) * cb.screenSpaceEmissiveTime;
      uv2 = layerCoordinates(layer2, own);
      if (look == kUnlitSheet || look == kLitLayer)
      {
        mask = readOr(uint(layer2.subsurfaceTransmittanceTextureIndex), textureSampler, uv2, float4(1.0f)).x
             * (look == kLitLayer && float(layer2.volumetricAnisotropy) > 0.0f ? input.color.a : 1.0f);
      }
      else
      {
        const float2 offset = layerOffset(layer1, textureSampler, own) + (flows ? layerOffset(layer2, textureSampler, own) : float2(0.0f));
        if (look == kShield)
        {
          // Its rows hold the edge fades. Its scales are in the matrices: uv1's is the inverse of the first layer's.
          const float2 meshX = float2(layer1.volumetricAttenuationCoefficient.xy);
          const float2 meshY = float2(layer1.volumetricAttenuationCoefficient.z, layer1.singleScatteringAlbedo.x);
          const float inverse = 1.0f / (meshX.x * meshY.y - meshX.y * meshY.x);
          const float2 uv1X = float2(meshY.y, -meshX.y) * inverse;
          const float2 uv1Y = float2(-meshY.x, meshX.x) * inverse;
          uv += offset * float2(uv1X.x, uv1Y.y);
          uv2 += offset * float2(dot(float2(layer2.volumetricAttenuationCoefficient.xy), float2(uv1X.x, uv1Y.x)),
                                 dot(float2(layer2.volumetricAttenuationCoefficient.z, layer2.singleScatteringAlbedo.x), float2(uv1X.y, uv1Y.y)));
          glowMask = readOr(uint(layer2.subsurfaceTransmittanceTextureIndex), textureSampler, uv2, float4(1.0f)).rgb;
        }
        else
        {
          uv += offset * float2(material.screenSpaceEmissiveMatRow0);
          if (look == kGlowLayer)
          {
            glowMask = readOr(uint(layer2.subsurfaceTransmittanceTextureIndex), textureSampler, uv, float4(1.0f)).rgb;
            uv = uv2;
            mask = readOr(uint(material.detailTextureIndex), textureSampler, uv, float4(1.0f)).x * (float(layer2.volumetricAnisotropy) > 0.0f ? input.color.a : 1.0f);
          }
        }
      }
    }

    GamePoint hit = (GamePoint)0;
    hit.position = args.cameraPosition + input.toPoint;
    hit.normal = normalize(input.normal);
    hit.faceNormal = hit.normal;
    hit.uv = uv;
    hit.gradientX = ddx(uv);
    hit.gradientY = ddy(uv);
    hit.vertexColor = input.color;
    if (isClipped(surface, hit.position, 0.5f))
    {
      discard;
    }

    if (surfaceIsEngineAdditive(surface) || look == kUnlitSheet || look == kShield || isGlowSheet)
    {
      // Sheets that the game does not light: body and glow, times an opacity with fades of its own.
      const float4 texel = readOr(uint(material.albedoOpacityTextureIndex), textureSampler, uv, float4(1.0f));
      // The engine's vertex colours are gamma encoded.
      float3 body = ((material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_ALBEDO_IS_SRGB) != 0 ? texel.rgb : gammaToLinear(texel.rgb))
                  * pow(max(input.color.rgb, 0.0f), float3(2.2f));
      const float4 factor = float4((surface.tFactor >> 16) & 0xFF, (surface.tFactor >> 8) & 0xFF, surface.tFactor & 0xFF, surface.tFactor >> 24) / 255.0f;
      float opacity = texel.a * input.color.a;
      float3 glow = float3(0.0f);
      if (material.emissiveIntensity != 0.0f && material.emissiveColorTextureIndex != BINDING_INDEX_INVALID
          && (material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_HAS_SCREEN_SPACE_EMISSIVE) == 0)
      {
        glow = textures[uint(material.emissiveColorTextureIndex)].Sample(textureSampler, look == kShield ? uv2 : uv).rgb;
        glow = ((material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_EMISSIVE_IS_SRGB) != 0 ? glow : gammaToLinear(glow)) * glowMask * float(material.emissiveIntensity);
        glow *= (material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_EMISSIVE_TINT_FROM_CONSTANT) != 0 ? float3(material.emissiveColorConstant) : float3(1.0f);
      }
      const bool glowFadesToo = (material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_ALPHA_MODULATE_EMISSIVE) != 0;

      if (surfaceIsEngineAdditive(surface))
      {
        // Light sheets and god rays: all light, no cover. A hologram has the same fades, but glows with its texture and with
        // lines that run over the screen (opaqueSurfaceMaterialInteractionCreate has the formula).
        if ((material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_HAS_SCREEN_SPACE_EMISSIVE) != 0 && material.emissiveColorTextureIndex != BINDING_INDEX_INVALID)
        {
          const float2 at = input.position.xy * cb.upscaleFactor / float2(cb.camera.resolution);
          const float2 lineUv = float2(dot(at, float2(material.screenSpaceEmissiveMatRow0)), dot(at, float2(material.screenSpaceEmissiveMatRow1)))
                              + float2(material.screenSpaceEmissiveTranslate) * cb.screenSpaceEmissiveTime;
          const float3 tint = (material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_EMISSIVE_TINT_FROM_CONSTANT) != 0 ? float3(material.emissiveColorConstant) : float3(1.0f);
          float3 lines = textures[uint(material.emissiveColorTextureIndex)].SampleLevel(textureSampler, lineUv, 0).rgb
                       * readOr(uint(material.screenSpaceEmissiveMaskTextureIndex), textureSampler, uv, float4(1.0f)).rgb;
          lines = (material.flags & OPAQUE_SURFACE_MATERIAL_FLAG_EMISSIVE_IS_SRGB) != 0 ? lines : gammaToLinear(lines);
          const float3 detail = readOr(uint(material.detailTextureIndex), textureSampler, uv, float4(0.5f)).rgb * 2.0f;
          body = limitLight(texel.rgb * detail * tint) + lines * tint * float(material.emissiveIntensity);
        }
        sheet.glow = body * (opacity * engineAdditiveFade(surface.tFactor, input.toPoint, hit.normal));
      }
      else if (look == kUnlitSheet)
      {
        const float edgeFade = max(0.0f, lerp(float(layer1.maxSampleRadius), float(layer2.volumetricAnisotropy), pow(edge, float(layer1.volumetricAnisotropy))));
        const float distanceFade = saturate(length(input.toPoint) * float(layer1.singleScatteringAlbedo.y) + float(layer1.singleScatteringAlbedo.z));
        opacity = saturate(opacity * mask * distanceFade * edgeFade * factor.a);
        sheet.glow = (limitLight(body * float3(layer1.volumetricAttenuationCoefficient) * factor.rgb) + glow) * opacity;
      }
      else if (look == kShield)
      {
        const float2 opacityFade = float2(material.screenSpaceEmissiveMatRow0);   // inner, outer
        const float2 glowFade = float2(material.screenSpaceEmissiveMatRow1);
        opacity *= readOr(uint(material.detailTextureIndex), textureSampler, uv, float4(1.0f)).x * factor.a
                 * max(0.0f, lerp(opacityFade.x, opacityFade.y, pow(edge, float(layer1.measurementDistance))));
        glow *= max(0.0f, lerp(glowFade.x, glowFade.y, pow(edge, float(layer2.measurementDistance))));
        sheet.glow = limitLight(body * factor.rgb * float(layer2.volumetricAnisotropy)) * opacity + glow * (glowFadesToo ? opacity : 1.0f);
      }
      else
      {
        opacity = saturate(opacity * readOr(uint(material.detailTextureIndex), textureSampler, uv, float4(1.0f)).x * factor.a);
        glow *= readOr(uint(material.metallicTextureIndex), textureSampler, uv, float4(1.0f)).rgb;
        sheet.glow = limitLight(body * factor.rgb) * opacity + glow * (glowFadesToo ? opacity : 1.0f);
      }
      sheet.cover = surfaceIsEngineAdditive(surface) || surface.isAdditiveBlend ? 0.0f : saturate(opacity);
    }
    else
    {
      // Anything else that blends, lit by the volume. What is smooth mirrors the scene, such as glass.
      const GameMaterial found = loadMaterial(surface, hit);
      const float3 toward = normalize(input.toPoint);
      const float3 normal = dot(found.shadingNormal, toward) > 0.0f ? -found.shadingNormal : found.shadingNormal;
      const float3 reflectance = (found.specular + (1.0f - found.specular) * pow(saturate(1.0f + dot(normal, toward)), 5.0f)) * (found.colorOpacity * mask * shown);
      if (!surface.isParticle)
      {
        lightHere = lightOn(hit.position, normal, input.open);   // of the side that is seen: light from behind does not show on it
      }
      sheet.lit = surface.isEmissiveBlend ? float3(0.0f) : found.albedo * (found.colorOpacity * mask);
      sheet.glow = (found.emission * glowMask + (surface.isEmissiveBlend ? found.albedo : float3(0.0f))) * (found.opacity * mask);
      sheet.cover = found.opacity * mask;
      if (!surface.isEmissiveBlend && !surface.isParticle && found.roughness < 0.4f && brightestOf(reflectance) > 1.0f / 255.0f)
      {
        sheet.glow += mirrored(hit.position, reflect(toward, normal)) * (reflectance / shown);
      }
    }
  }

  const float3 light = (sheet.lit * lightHere + sheet.glow) * (1.0f - input.fog.a) + input.fog.rgb * (input.fog.a * sheet.cover);
  const float4 result = float4(light, sheet.cover) * shown;
  if (all(result == 0.0f))
  {
    discard;
  }
  return result;
}
