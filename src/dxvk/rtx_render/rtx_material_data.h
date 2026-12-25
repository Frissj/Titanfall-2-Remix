/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

#include <bitset>

#include "../../lssusd/mdl_helpers.h"
// NV-DXVK: str::format, used by the generated debugHashInputs() below. Included
// explicitly rather than relying on rtx_texture.h/rtx_option.h pulling it in,
// so this header stays self-contained.
#include "../../util/util_string.h"

#include "../../lssusd/usd_include_begin.h"
#include <pxr/base/vt/value.h>
#include <pxr/usd/usd/tokens.h>
#include <pxr/usd/usd/prim.h>
#include "../../lssusd/usd_include_end.h"

// Note: These material ranges and defaults should be kept in sync with the MDL ranges to prevent mismatching between how data is clamped.

// clang-format off
#define LIST_TEXTURE_TRANSFORM_CONSTANTS(X) \
  X(TextureScrollRate,  texture_scroll_rate,  float,   -65504.f,         65504.f,         0.f) \
  X(TextureScrollAngle, texture_scroll_angle, float,   -65504.f,         65504.f,         0.f) \
  X(TextureScale,       texture_scale,        Vector2, Vector2(-65504.f), Vector2(65504.f), Vector2(1.f)) \
  X(TextureOffset,      texture_offset,       Vector2, Vector2(-65504.f), Vector2(65504.f), Vector2(0.f)) \
  X(TextureRotation,    texture_rotation,     float,   -65504.f,         65504.f,         0.f)

#define LIST_OPAQUE_MATERIAL_TEXTURES(X) \
  /*Parameter Name,                          USD Token String,                     Type,       UNUSED...   Default Value */ \
  X(AlbedoOpacityTexture,                    diffuse_texture,                      TextureRef, void, void, {}) \
  X(NormalTexture,                           normalmap_texture,                    TextureRef, void, void, {}) \
  X(TangentTexture,                          tangent_texture,                      TextureRef, void, void, {}) \
  X(HeightTexture,                           height_texture,                       TextureRef, void, void, {}) \
  X(RoughnessTexture,                        reflectionroughness_texture,          TextureRef, void, void, {}) \
  X(MetallicTexture,                         metallic_texture,                     TextureRef, void, void, {}) \
  X(EmissiveColorTexture,                    emissive_mask_texture,                TextureRef, void, void, {}) \
  X(SubsurfaceTransmittanceTexture,          subsurface_transmittance_texture,     TextureRef, void, void, {}) \
  X(SubsurfaceThicknessTexture,              subsurface_thickness_texture,         TextureRef, void, void, {}) \
  X(SubsurfaceSingleScatteringAlbedoTexture, subsurface_single_scattering_texture, TextureRef, void, void, {}) \
  X(SubsurfaceRadiusTexture,                 subsurface_radius_texture,            TextureRef, void, void, {}) \
  X(SecondaryTexture,                        secondary_texture,                    TextureRef, void, void, {}) \
  X(AmbientOcclusionTexture,                 ambient_occlusion_texture,            TextureRef, void, void, {}) \
  X(LightmapTexture,                         lightmap_texture,                     TextureRef, void, void, {}) \
  X(Lightmap2Texture,                        lightmap2_texture,                    TextureRef, void, void, {}) \
  X(DetailTexture,                           detail_texture,                       TextureRef, void, void, {}) \
  X(CloudMaskTexture,                        cloud_mask_texture,                   TextureRef, void, void, {}) \
  /* TF2 viewmodel screen-space scrolling overlay mask (= t17                  */ \
  /* emissiveMultiplyTexture in the original PS). Optional — masked variants  */ \
  /* multiply the screen-space emissive sample by this texture sampled at     */ \
  /* mesh UV; maskless variants leave it empty (mask treated as white).       */ \
  X(ScreenSpaceEmissiveMaskTexture,          screen_space_emissive_mask_texture,   TextureRef, void, void, {})


#define LIST_OPAQUE_MATERIAL_CONSTANTS(X) \
  /*Parameter Name,                   USD Token String,                       Type,           Min Value,                  Max Value,                 Default Value */ \
  X(AnisotropyConstant,               anisotropy,                             float,          0.f,                        1.f,                       0.f) \
  /* Note: Maximum clamped to float 16 max due to GPU encoding requirements. */ \
  X(EmissiveIntensity,                emissive_intensity,                     float,          0.f,                        65504.0f,                  40.f) \
  X(AlbedoConstant,                   diffuse_color_constant,                 Vector3,        Vector3(0.f),               Vector3(1.f),              Vector3(0.2f, 0.2f, 0.2f)) \
  X(OpacityConstant,                  opacity_constant,                       float,          0.f,                        1.f,                       1.f) \
  X(RoughnessConstant,                reflection_roughness_constant,          float,          0.f,                        1.f,                       .5f) \
  X(MetallicConstant,                 metallic_constant,                      float,          0.f,                        1.f,                       0.f) \
  X(EmissiveColorConstant,            emissive_color_constant,                Vector3,        Vector3(0.f),               Vector3(1.f),              Vector3(1.0f, 0.1f, 0.1f)) \
  X(EnableEmission,                   enable_emission,                        bool,           false,                      true,                      false) \
  /* Source/TF2 `c_useAlphaModulateEmissive` semantic. When true, the slang */ \
  /* shader multiplies emissiveRadiance by per-pixel albedo opacity to     */ \
  /* match the original PS's `emissive *= albedo.a` behaviour. Routed to   */ \
  /* the GPU via OPAQUE_SURFACE_MATERIAL_FLAG_ALPHA_MODULATE_EMISSIVE.     */ \
  X(AlphaModulateEmissive,            alpha_modulate_emissive,                bool,           false,                      true,                      false) \
  /* When true, the slang shader treats emissiveColorConstant as a per-    */ \
  /* draw tint (Source/TF2 c_emissiveTint) that MULTIPLIES the per-pixel   */ \
  /* emissive texture sample. When false (legacy default), constant is    */ \
  /* used only as a fallback when no emissive texture is bound. Routed via */ \
  /* OPAQUE_SURFACE_MATERIAL_FLAG_EMISSIVE_TINT_FROM_CONSTANT.             */ \
  X(EmissiveTintFromConstant,         emissive_tint_from_constant,            bool,           false,                      true,                      false) \
  X(SpriteSheetRows,                  sprite_sheet_rows,                      uint8_t,        0,                          255,                       0) \
  X(SpriteSheetCols,                  sprite_sheet_cols,                      uint8_t,        0,                          255,                       0) \
  X(SpriteSheetFPS,                   sprite_sheet_fps,                       uint8_t,        0,                          255,                       0) \
  X(EnableThinFilm,                   enable_thin_film,                       bool,           false,                      true,                      false) \
  X(AlphaIsThinFilmThickness,         thin_film_thickness_from_albedo_alpha,  bool,           false,                      true,                      false) \
  /* Note: Thickness cannot be 0 so should be kept above this minimum small value (though in practice it'll likely be   */ \
  /* quantized to 0 with values this small anyways, but it's good to be careful about it for potential future changes). */ \
  /* Note: Max thickness constant be less than the float 16 max due to float 16 usage on the GPU.                       */ \
  X(ThinFilmThicknessConstant,        thin_film_thickness_constant,           float,          .001f,                      OPAQUE_SURFACE_MATERIAL_THIN_FILM_MAX_THICKNESS, 200.f) \
  X(UseLegacyAlphaState,              use_legacy_alpha_state,                 bool,           false,                      true,                      true) \
  X(BlendEnabled,                     blend_enabled,                          bool,           false,                      true,                      false) \
  X(BlendType,                        blend_type,                             BlendType,      BlendType::kMinValue,       BlendType::kMaxValue,      BlendType::kAlpha) \
  X(InvertedBlend,                    inverted_blend,                         bool,           false,                      true,                      false) \
  X(AlphaTestType,                    alpha_test_type,                        AlphaTestType,  AlphaTestType::kMinValue,   AlphaTestType::kMaxValue,  AlphaTestType::kAlways) \
  X(AlphaTestReferenceValue,          alpha_test_reference_value,             uint8_t,        0,                          255,                       0) \
  /* Note: Maximum clamped to float 16 max due to GPU encoding requirements. */ \
  X(DisplaceIn,                       displace_in,                            float,          0.f,                        65504.0f,                  0.05f) \
  X(DisplaceOut,                      displace_out,                           float,          0.f,                        65504.0f,                  0.0f) \
  X(SubsurfaceTransmittanceColor,     subsurface_transmittance_color,         Vector3,        Vector3(0.f),               Vector3(1.f),              Vector3(0.5f, 0.5f, 0.5f)) \
  X(SubsurfaceMeasurementDistance,    subsurface_measurement_distance,        float,          0.f,                        65504.0f,                  0.f) \
  X(SubsurfaceSingleScatteringAlbedo, subsurface_single_scattering_albedo,    Vector3,        Vector3(0.f),               Vector3(1.f),              Vector3(0.5f, 0.5f, 0.5f)) \
  X(SubsurfaceVolumetricAnisotropy,   subsurface_volumetric_anisotropy,       float,          -1.f,                       1.f,                       0.f) \
  X(SubsurfaceDiffusionProfile,       subsurface_diffusion_profile,           bool,           false,                      true,                      false) \
  X(SubsurfaceRadius,                 subsurface_radius,                      Vector3,        Vector3(0.f),               Vector3(65504.f),          Vector3(0.5f, 0.5f, 0.5f)) \
  X(SubsurfaceRadiusScale,            subsurface_radius_scale,                float,          0.f,                        65504.0f,                  1.f) \
  X(SubsurfaceMaxSampleRadius,        subsurface_max_sample_radius,           float,          0.f,                        65504.0f,                  16.f) \
  /* Sampler State */ \
  X(FilterMode,                       filter_mode,                            uint8_t,        lss::Mdl::Filter::Nearest,  lss::Mdl::Filter::Linear,  lss::Mdl::Filter::Linear)  \
  X(WrapModeU,                        wrap_mode_u,                            uint8_t,        lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat) \
  X(WrapModeV,                        wrap_mode_v,                            uint8_t,        lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat) \
  /* TF2 worldspace VGUI/HUD shader marker — when true the surface is    */ \
  /* drawn isMatte=true and the picked color texture is forwarded as     */ \
  /* emissive, so the UI texture appears as composed by the original PS  */ \
  /* with no path-traced lighting applied. Detected via PS RDEF resource */ \
  /* names in d3d11_rtx.cpp::FillMaterialData (fontTexture +             */ \
  /* g_fontBounds + g_imgBounds — totally distinctive to VGUI).          */ \
  X(IsUnlitOutput,                    is_unlit_output,                        bool,           false,                      true,                      false) \
  /* TF2 viewmodel "screen-space scrolling overlay" emissive marker — set by */ \
  /* d3d11_rtx.cpp::FillMaterialData when the PS RDEF declares the          */ \
  /* signature for it. When true, the slang opaque material samples the     */ \
  /* emissive texture at a UV derived from SV_Position transformed by the   */ \
  /* per-material screen-UV matrix below. See OPAQUE_SURFACE_MATERIAL_FLAG_ */ \
  /* HAS_SCREEN_SPACE_EMISSIVE.                                             */ \
  X(HasScreenSpaceEmissive,           has_screen_space_emissive,              bool,           false,                      true,                      false) \
  /* The four floats of the 2x2 c_uv1RotScale matrix. Stored as two Vector2 */ \
  /* rows. Values are the raw c_uv1RotScaleX/Y read from CBufUberStatic at  */ \
  /* draw time. The slang shader folds in the per-frame                     */ \
  /* c_rcpRenderTargetSize on GPU.                                          */ \
  X(ScreenSpaceEmissiveMatRow0,       screen_space_emissive_mat_row0,         Vector2,        Vector2(-65504.f, -65504.f), Vector2(65504.f, 65504.f), Vector2(1.f, 0.f)) \
  X(ScreenSpaceEmissiveMatRow1,       screen_space_emissive_mat_row1,         Vector2,        Vector2(-65504.f, -65504.f), Vector2(65504.f, 65504.f), Vector2(0.f, 1.f)) \
  /* c_uv1Translate from CBufUberStatic. The slang shader scales by the     */ \
  /* per-frame engine animation scalar (= cb2[18].w in the original PS).    */ \
  X(ScreenSpaceEmissiveTranslate,     screen_space_emissive_translate,        Vector2,        Vector2(-65504.f, -65504.f), Vector2(65504.f, 65504.f), Vector2(0.f, 0.f)) \
  /* TF2 3D-skybox cloud billboard marker — set by                          */ \
  /* d3d11_rtx.cpp::FillMaterialData when the PS reads c_fogColorFactor AND  */ \
  /* the draw uses a premultiplied-OVER blend. When true the opaque surface  */ \
  /* material shader reconstructs the game's fog-blend synthesis (the cloud  */ \
  /* texture is a near-black coverage map; the visible colour is the fog).   */ \
  /* See OPAQUE_SURFACE_MATERIAL_FLAG_TF2_SKYBOX_FOG.                        */ \
  X(Tf2SkyboxFog,                     tf2_skybox_fog,                         bool,           false,                      true,                      false) \
  /* NV-DXVK: source D3D11 draw uses premultiplied alpha blending           */ \
  /* (BlendEnable=1, SrcBlend=ONE, DestBlend=INV_SRC_ALPHA). The albedo     */ \
  /* texture's RGB is already (color * alpha) so the slang shader must skip */ \
  /* the opacity-multiply inside albedoToAdjustedAlbedo / calcBaseReflect-  */ \
  /* ivity; otherwise soft cloud edges double-darken into noisy dark dots.  */ \
  /* See OPAQUE_SURFACE_MATERIAL_FLAG_ALBEDO_IS_PREMULTIPLIED.              */ \
  X(AlbedoIsPremultiplied,            albedo_is_premultiplied,                bool,           false,                      true,                      false) \
  X(EnableDLSSControlMask,           enable_dlss_control_mask,               bool,           false,                      true,                       true) \
  X(DLSSControlMaskIntensity,         dlss_control_mask_intensity,            float,          0.f,                        1.f,                        1.f) \
  X(DLSSControlMaskToneStrength,      dlss_control_mask_tone_strength,        float,          0.f,                        1.f,                        0.3f) \
  X(DLSSControlMaskStructuralStrength, dlss_control_mask_structural_strength, float,          0.f,                        1.f,                        0.7f) \
  LIST_TEXTURE_TRANSFORM_CONSTANTS(X)

#define LIST_OPAQUE_MATERIAL_PARAMS(X)\
  LIST_OPAQUE_MATERIAL_TEXTURES(X) \
  LIST_OPAQUE_MATERIAL_CONSTANTS(X)


#define LIST_TRANSLUCENT_MATERIAL_TEXTURES(X) \
  /*Parameter Name,       USD Token String,       Type,       UNUSED...   Default Value */ \
  X(NormalTexture,        normalmap_texture,      TextureRef, void, void, {}) \
  X(TransmittanceTexture, transmittance_texture,  TextureRef, void, void, {}) \
  X(EmissiveColorTexture, emissive_mask_texture,  TextureRef, void, void, {})

#define LIST_TRANSLUCENT_MATERIAL_CONSTANTS(X) \
  /* Note: IoR values less than 1 are physically impossible for typical translucent materials. */ \
  /* Note: 3 chosen due to virtually no physical materials having an IoR greater to this, and because this */ \
  /* is currently the maximum IoR value the GPU supports encoding of as well.                              */ \
  /*Parameter Name,                   USD Token String,                   Type,     Min Value,                  Max Value,                 Default Value */ \
  X(RefractiveIndex,                  ior_constant,                       float,    1.f,                        3.f,                       1.3f) \
  X(TransmittanceColor,               transmittance_color,                Vector3,  Vector3(0.f),               Vector3(1.f),              Vector3(0.97f, 0.97f, 0.97f)) \
  X(TransmittanceMeasurementDistance, transmittance_measurement_distance, float,    .001f,                      65504.0f,                  1.f) \
  X(EnableEmission,                   enable_emission,                    bool,     false,                      true,                      false) \
  /* Note: Maximum clamped to float 16 max due to GPU encoding requirements. */ \
  X(EmissiveIntensity,                emissive_intensity,                 float,    0.f,                        65504.0f,                  40.f) \
  X(EmissiveColorConstant,            emissive_color_constant,            Vector3,  Vector3(0.f),               Vector3(1.f),              Vector3(1.0f, 0.1f, 0.1f)) \
  X(SpriteSheetRows,                  sprite_sheet_rows,                  uint8_t,  0,                          255,                       0) \
  X(SpriteSheetCols,                  sprite_sheet_cols,                  uint8_t,  0,                          255,                       0) \
  X(SpriteSheetFPS,                   sprite_sheet_fps,                   uint8_t,  0,                          255,                       0) \
  X(EnableThinWalled,                 thin_walled,                        bool,     false,                      true,                      false) \
  /* Note: 0.001 to be safe around the minimum of float16 values, as well as due to the fact that we cut off */ \
  /* 2 bits of the value in some cases.                                                                      */ \
  /* Note: Maximum clamped to float 16 max due to GPU encoding requirements. */ \
  X(ThinWallThickness,                thin_wall_thickness,                float,    .001f,                      65504.0f,                  .001f) \
  X(EnableDiffuseLayer,               use_diffuse_layer,                  bool,     false,                      true,                      false) \
  /* Sampler State */ \
  X(FilterMode,                       filter_mode,                        uint8_t,  lss::Mdl::Filter::Nearest,  lss::Mdl::Filter::Linear,  lss::Mdl::Filter::Linear)  \
  X(WrapModeU,                        wrap_mode_u,                        uint8_t,  lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat) \
  X(WrapModeV,                        wrap_mode_v,                        uint8_t,  lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat) \
  LIST_TEXTURE_TRANSFORM_CONSTANTS(X)

#define LIST_TRANSLUCENT_MATERIAL_PARAMS(X)\
  LIST_TRANSLUCENT_MATERIAL_TEXTURES(X) \
  LIST_TRANSLUCENT_MATERIAL_CONSTANTS(X)


#define LIST_PORTAL_MATERIAL_TEXTURES(X) \
  /*Parameter Name, USD Token String,       Type,       UNUSED...   Default Value */ \
  X(MaskTexture,    emissive_mask_texture,  TextureRef, void, void, {}) \
  X(MaskTexture2,   unused_in_usd_so_dont,  TextureRef, void, void, {})

#define LIST_PORTAL_MATERIAL_CONSTANTS(X) \
  /*Parameter Name,     USD Token String,   Type,     Min Value,                  Max Value,                 Default Value */ \
  X(RayPortalIndex,     portal_index,       uint8_t,  0,                          255,                       0) \
  X(SpriteSheetRows,    sprite_sheet_rows,  uint8_t,  0,                          255,                       0) \
  X(SpriteSheetCols,    sprite_sheet_cols,  uint8_t,  0,                          255,                       0) \
  X(SpriteSheetFPS,     sprite_sheet_fps,   uint8_t,  0,                          255,                       0) \
  X(RotationSpeed,      rotation_speed,     float,    0.f,                        65504.0f,                  0.f) \
  X(EnableEmission,     enable_emission,    bool,     false,                      true,                      false) \
  X(EmissiveIntensity,  emissive_intensity, float,    0.f,                        65504.0f,                  40.f) \
    /* Sampler State */ \
  X(FilterMode,         filter_mode,        uint8_t,  lss::Mdl::Filter::Nearest,  lss::Mdl::Filter::Linear,  lss::Mdl::Filter::Linear) \
  X(WrapModeU,          wrap_mode_u,        uint8_t,  lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat) \
  X(WrapModeV,          wrap_mode_v,        uint8_t,  lss::Mdl::WrapMode::Clamp,  lss::Mdl::WrapMode::Clip,  lss::Mdl::WrapMode::Repeat)


#define LIST_PORTAL_MATERIAL_PARAMS(X)\
  LIST_PORTAL_MATERIAL_TEXTURES(X) \
  LIST_PORTAL_MATERIAL_CONSTANTS(X)
// clang-format on

#define WRITE_CTOR_ARGS(name, usd_attr, type, minVal, maxVal, defaultVal) \
      const type& name,

#define WRITE_CTOR_INIT(name, usd_attr, type, minVal, maxVal, defaultVal) \
      m_##name{name},

#define WRITE_CONSTANT_MEMBER_FUNC(name, usd_attr, type, minVal, maxVal, defaultVal) \
      type& get##name() { return m_##name; } \
      const type& get##name() const { return m_##name; } \
      void set##name(const type value) { set##name##Deferred(value); finalizeEdits(); } \
      /* NV-DXVK [perf]: writes the field and its dirty bit only - no sanitize, no */ \
      /* rehash. For builders that set many fields in a row. See finalizeEdits().  */ \
      void set##name##Deferred(const type value) { m_##name = value; m_dirty.set(size_t(DirtyFlags::k_##name)); } \
      static pxr::TfToken get##name##Token() { return pxr::TfToken("inputs:"#usd_attr); }

#define WRITE_TEXTURE_MEMBER_FUNC(name, usd_attr, type, minVal, maxVal, defaultVal) \
      type& get##name() { return m_##name; } \
      const type& get##name() const { return m_##name; } \
      void set##name(const type value) { set##name##Deferred(value); finalizeEdits(); } \
      /* NV-DXVK [perf]: writes the field and its dirty bit only - see above.      */ \
      void set##name##Deferred(const type value) { m_##name = value; m_dirty.set(size_t(DirtyFlags::k_##name)); } \
      static pxr::TfToken get##name##Token() { return pxr::TfToken("inputs:"#usd_attr); }

#define WRITE_CONSTANT_DESERIALIZER(name, usd_attr, type, minVal, maxVal, defaultVal) \
      if(shader.HasAttribute(get##name##Token())) { \
        target.m_dirty.set(size_t(DirtyFlags::k_##name)); \
        pxr::VtValue val; \
        shader.GetAttribute(get##name##Token()).Get(&val); \
        if(!val.IsEmpty()) \
          target.m_##name = val.UncheckedGet<type>(); \
      }

#define WRITE_TEXTURE_DESERIALIZER(name, usd_attr, type, minVal, maxVal, defaultVal) \
      if(shader.HasAttribute(get##name##Token())) { \
        target.m_dirty.set(size_t(DirtyFlags::k_##name)); \
        target.m_##name = TextureRef(getTexture(shader, get##name##Token())); \
      }

#define WRITE_PARAMETER_MERGE(name, usd_attr, type, minVal, maxVal, defaultVal) \
      if(!m_dirty.test(size_t(DirtyFlags::k_##name))) { \
        m_##name = input.m_##name; \
      }

#define WRITE_CONSTANT_RANGES(name, usd_attr, type, minVal, maxVal, defaultVal) \
      type Min##name = minVal; \
      type Max##name = maxVal;

#define WRITE_CONSTANT_SANITIZATION(name, usd_attr, type, minVal, maxVal, defaultVal) \
      m_##name = clamp(m_##name, ranges.Min##name, ranges.Max##name);

#define WRITE_TEXTURE_HASH(name, usd_attr, type, minVal, maxVal, defaultVal) \
      h += m_##name.getImageHash();

#define WRITE_CONSTANT_HASH(name, usd_attr, type, minVal, maxVal, defaultVal) \
      h = XXH64(&m_##name, sizeof(m_##name), h);

// NV-DXVK [MatMaps]: debug counterparts of the two hash writers above. They must
// stay next to them — a printer that drifts out of sync with the hash it claims
// to explain is worse than none, because it acquits the field that actually moved.
//
// Textures print getImageHash() with NO empty-guard, exactly as
// WRITE_TEXTURE_HASH consumes it, so the printed value is the value that fed the
// hash. (LegacyMaterialData::debugHashInputs uses a safeHash that maps empty->0
// while its own hash calls getImageHash() unguarded on slot 0 — do not copy that
// here.) getImageHash() is null-safe: no image view yields 0.
//
// Constants print a per-field XXH64 digest rather than the value. The constants
// are float / Vector3 / bool / uint8_t and a generic printer would need an
// operator<< for each; a digest needs none, and for the job at hand — diffing two
// frames of a stationary object to find which field moved — a digest is exactly
// as good as the value.
#define WRITE_TEXTURE_HASH_DEBUG(name, usd_attr, type, minVal, maxVal, defaultVal) \
      s += str::format(" ", #name, "=0x", std::hex,                                \
                       static_cast<uint64_t>(m_##name.getImageHash()), std::dec);

#define WRITE_CONSTANT_HASH_DEBUG(name, usd_attr, type, minVal, maxVal, defaultVal) \
      s += str::format(" ", #name, "=0x", std::hex,                                 \
                       static_cast<uint64_t>(XXH64(&m_##name, sizeof(m_##name), 0)), std::dec);

#define WRITE_PARAMETER_MEMBERS(name, usd_attr, type, minVal, maxVal, defaultVal) \
      type m_##name = defaultVal;

#define WRITE_DIRTY_FLAGS(name, usd_attr, type, minVal, maxVal, defaultVal) \
      k_##name,


#define REMIX_MATERIAL(name, X_CONSTANTS, X_TEXTURES, X_PARAMS)                                      \
struct name##Data {                                                                                  \
  /* Instantiates a material with all parameters set to default values */                            \
  name##Data() = default;                                                                            \
  /* Instantiates a material, must explicitly set all parameters */                                  \
  name##Data(                                                                                        \
    X_PARAMS(WRITE_CTOR_ARGS)                                                                        \
    uint64_t dirtyFlags = 0                                                                          \
  )                                                                                                  \
    : X_PARAMS(WRITE_CTOR_INIT)                                                                      \
    m_dirty {dirtyFlags}                                                                             \
  {                                                                                                  \
    sanitizeData();                                                                                  \
    /* Note: Called after data is sanitized to have the hashed value reflect the adjusted values. */ \
    updateCachedHash();                                                                              \
  }                                                                                                  \
                                                                                                     \
  X_CONSTANTS(WRITE_CONSTANT_MEMBER_FUNC)                                                            \
  X_TEXTURES(WRITE_TEXTURE_MEMBER_FUNC)                                                              \
                                                                                                     \
  template<typename F>                                                                               \
  static name##Data deserialize(const F& getTexture, const pxr::UsdPrim& shader) {                   \
    name##Data target;                                                                               \
    X_CONSTANTS(WRITE_CONSTANT_DESERIALIZER)                                                         \
    X_TEXTURES(WRITE_TEXTURE_DESERIALIZER)                                                           \
    target.sanitizeData();                                                                           \
    /* Note: Called after data is sanitized to have the hashed value reflect the adjusted values. */ \
    target.updateCachedHash();                                                                       \
    return target;                                                                                   \
  }                                                                                                  \
                                                                                                     \
  void merge(const name##Data& input)  {                                                             \
    X_PARAMS(WRITE_PARAMETER_MERGE)                                                                  \
    updateCachedHash();                                                                              \
  }                                                                                                  \
                                                                                                     \
  /* NV-DXVK [perf]: flushes a run of set*Deferred() writes.                                    */   \
  /*                                                                                            */   \
  /* Every generated set*() ends in sanitizeData() + updateCachedHash(), and BOTH walk every    */   \
  /* field                                                                                      */   \
  /* of the material: for the opaque material that is 18 TextureRef::getImageHash() calls (two  */   \
  /* pointer derefs into cold image memory apiece) plus 42 chained XXH64 calls, ~450ns a pass.  */   \
  /* A builder that sets ~18 fields therefore hashes the whole material ~18 times to produce    */   \
  /* one result. That is the 8us/call measured by [Perf.MatData] inside                         */   \
  /* LegacyMaterialData::as<OpaqueMaterialData>() - ~9 ms/frame, 12% of a TF2 frame.            */   \
  /*                                                                                            */   \
  /* set*Deferred() writes the field and its dirty bit and nothing else; one finalizeEdits() at */   \
  /* the end of the run yields a byte-identical material, because clamping is per-field and     */   \
  /* idempotent (the last write to a field is the one that survives, and every other field is   */   \
  /* re-clamped by the final pass anyway) and the cached hash depends only on the final field   */   \
  /* values. Call it once after the last set*Deferred(); a material left un-finalized keeps a   */   \
  /* stale getHash().                                                                           */   \
  void finalizeEdits() {                                                                             \
    sanitizeData();                                                                                  \
    updateCachedHash();                                                                              \
  }                                                                                                  \
                                                                                                     \
  const XXH64_hash_t getHash() const {                                                               \
    return m_cachedHash;                                                                             \
  }                                                                                                  \
                                                                                                     \
  void setSamplerOverride(const Rc<DxvkSampler>& sampler) {                                          \
    m_samplerOverride = sampler;                                                                     \
  }                                                                                                  \
                                                                                                     \
  const Rc<DxvkSampler>& getSamplerOverride() const {                                                \
    return m_samplerOverride;                                                                        \
  }                                                                                                  \
                                                                                                     \
  void setIgnoreAlphaChannel(const bool ignoreAlphaChannel) {                                        \
    m_ignoreAlphaChannelOverride = ignoreAlphaChannel;                                               \
  }                                                                                                  \
                                                                                                     \
  const bool getIgnoreAlphaChannel() const {                                                         \
    return m_ignoreAlphaChannelOverride;                                                             \
  }                                                                                                  \
                                                                                                     \
private:                                                                                             \
                                                                                                     \
  struct Ranges {                                                                                    \
    X_CONSTANTS(WRITE_CONSTANT_RANGES)                                                               \
  };                                                                                                 \
                                                                                                     \
  /* Note: Ensures the data falls within the desired valid ranges in */                              \
  /*       case its source was malformed (e.g. manual USD editing).  */                              \
  void sanitizeData() {                                                                              \
    constexpr Ranges ranges = {};                                                                    \
    X_CONSTANTS(WRITE_CONSTANT_SANITIZATION)                                                         \
    /* This matches the behavior of materials in toolkit */                                          \
    if (m_dirty.test(size_t(DirtyFlags::k_EnableEmission))) {                                        \
      m_dirty.set(size_t(DirtyFlags::k_EmissiveIntensity));                                          \
    }                                                                                                \
  }                                                                                                  \
                                                                                                     \
  void updateCachedHash() {                                                                          \
    XXH64_hash_t h = 0;                                                                              \
    X_TEXTURES(WRITE_TEXTURE_HASH)                                                                   \
    X_CONSTANTS(WRITE_CONSTANT_HASH)                                                                 \
    m_cachedHash = h;                                                                                \
  }                                                                                                  \
                                                                                                     \
public:                                                                                              \
  /* NV-DXVK [MatMaps]: every input updateCachedHash() consumes, in the same    */                   \
  /* order, each tagged with its field name. This exists because the composite  */                   \
  /* hash only ever says "something changed": a stationary TF2 object was       */                   \
  /* measured taking four distinct material hashes on four consecutive frames   */                   \
  /* (2026-08-05), which made findSimilarInstance's okMat clause reject the     */                   \
  /* one correct dedup candidate and respawn the instance every frame. Naming   */                   \
  /* the moving field is the whole job; a composite hash cannot do it.          */                   \
  /*                                                                            */                   \
  /* Cost is a string build per call, so call it from a first-sighting or       */                   \
  /* otherwise throttled site - never per draw.                                 */                   \
  std::string debugHashInputs() const {                                                              \
    std::string s;                                                                                   \
    X_TEXTURES(WRITE_TEXTURE_HASH_DEBUG)                                                             \
    X_CONSTANTS(WRITE_CONSTANT_HASH_DEBUG)                                                           \
    return s;                                                                                        \
  }                                                                                                  \
                                                                                                     \
private:                                                                                             \
                                                                                                     \
  X_PARAMS(WRITE_PARAMETER_MEMBERS)                                                                  \
                                                                                                     \
  enum class DirtyFlags : uint64_t {                                                                 \
    X_PARAMS(WRITE_DIRTY_FLAGS)                                                                      \
    k_Count                                                                                          \
  };                                                                                                 \
                                                                                                     \
  /* A bitset, as the opaque material has more parameters than fit in the 64 bits of Flags<>. */     \
  std::bitset<size_t(DirtyFlags::k_Count)> m_dirty { 0 };                                            \
  XXH64_hash_t m_cachedHash { 0 };                                                                   \
  Rc<DxvkSampler> m_samplerOverride = nullptr;                                                       \
  bool m_ignoreAlphaChannelOverride = false;                                                         \
};

namespace dxvk {
  REMIX_MATERIAL(OpaqueMaterial, LIST_OPAQUE_MATERIAL_CONSTANTS, LIST_OPAQUE_MATERIAL_TEXTURES, LIST_OPAQUE_MATERIAL_PARAMS)
  REMIX_MATERIAL(TranslucentMaterial, LIST_TRANSLUCENT_MATERIAL_CONSTANTS, LIST_TRANSLUCENT_MATERIAL_TEXTURES, LIST_TRANSLUCENT_MATERIAL_PARAMS)
  REMIX_MATERIAL(RayPortalMaterial, LIST_PORTAL_MATERIAL_CONSTANTS, LIST_PORTAL_MATERIAL_TEXTURES, LIST_PORTAL_MATERIAL_PARAMS)
}

#undef LIST_TEXTURE_TRANSFORM_CONSTANTS
#undef LIST_OPAQUE_MATERIAL_TEXTURES
#undef LIST_OPAQUE_MATERIAL_CONSTANTS
#undef LIST_OPAQUE_MATERIAL_PARAMS
#undef LIST_TRANSLUCENT_MATERIAL_TEXTURES
#undef LIST_TRANSLUCENT_MATERIAL_CONSTANTS
#undef LIST_TRANSLUCENT_MATERIAL_PARAMS
#undef LIST_PORTAL_MATERIAL_TEXTURES
#undef LIST_PORTAL_MATERIAL_CONSTANTS
#undef LIST_PORTAL_MATERIAL_PARAMS

#undef WRITE_CTOR_ARGS
#undef WRITE_CTOR_INIT
#undef WRITE_MEMBER_FUNC
#undef WRITE_CONSTANT_DESERIALIZER
#undef WRITE_TEXTURE_DESERIALIZER
#undef WRITE_PARAMETER_MERGE
#undef WRITE_CONSTANT_RANGES
#undef WRITE_CONSTANT_SANITIZATION
#undef WRITE_TEXTURE_HASH
#undef WRITE_CONSTANT_HASH
#undef WRITE_PARAMETER_MEMBERS
#undef WRITE_DIRTY_FLAGS

#undef REMIX_MATERIAL
