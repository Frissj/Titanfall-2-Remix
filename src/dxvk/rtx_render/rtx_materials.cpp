/*
* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_materials.h"

#include "rtx_options.h"
#include "../util/util_struct_hash.h"
#include "rtx_uv_distortion.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

namespace dxvk {

// ponytail: a linear search over a table that never forgets. A level has a handful of
// distorted materials; past 256 different ones the rest stay undistorted.
static std::array<UvDistortion, 256> g_uvDistortions;
static std::atomic<uint32_t> g_uvDistortionCount { 0 };
static std::mutex g_uvDistortionMutex;

uint32_t UvDistortion::add(const UvDistortion& params, bool& isNew) {
  isNew = false;
  const float* values = reinterpret_cast<const float*>(&params);
  for (size_t i = 0; i < sizeof(params) / sizeof(float); ++i) {
    if (!std::isfinite(values[i])) {
      return 0;
    }
  }
  if (params.intensity2[1] != -1536.0f && std::fabs(params.uv1X[0] * params.uv1Y[1] - params.uv1X[1] * params.uv1Y[0]) <= 1e-12f) {
    return 0;
  }
  std::lock_guard<std::mutex> lock(g_uvDistortionMutex);
  const uint32_t count = g_uvDistortionCount.load(std::memory_order_relaxed);
  for (uint32_t i = 0; i < count; ++i) {
    if (std::memcmp(&g_uvDistortions[i], &params, sizeof(params)) == 0) {
      return i + 1;
    }
  }
  if (count == g_uvDistortions.size()) {
    return 0;
  }
  g_uvDistortions[count] = params;
  g_uvDistortionCount.store(count + 1, std::memory_order_release);
  isNew = true;
  return count + 1;
}

const UvDistortion* UvDistortion::find(uint32_t id) {
  return id != 0 && id <= g_uvDistortionCount.load(std::memory_order_acquire) ? &g_uvDistortions[id - 1] : nullptr;
}

// The default legacy material is rebuilt after an option it reads changed.
// as() runs on the CS thread. This fork also applies option changes on the main thread, in Present.
static std::atomic<bool> s_defaultLegacyOpaqueMaterialChanged = true;

void LegacyMaterialDefaults::onDefaultChanged(DxvkDevice*) {
  s_defaultLegacyOpaqueMaterialChanged = true;
}

XXH64_hash_t LegacyMaterialData::computeIdentityHash() const {
  // Only fields consumed by determineMaterialData(), mergeLegacyMaterial(), and
  // InstanceManager surface alpha/blend setup. D3DMATERIAL9 constants, color-source
  // intermediates, texture slots, and alphaTestEnabled are excluded.
  struct LegacyMaterialIdentityHashData {
    XXH64_hash_t colorTextureHash0;
    XXH64_hash_t colorTextureHash1;
    XXH64_hash_t samplerHash0;
    XXH64_hash_t samplerHash1;
    uint32_t alphaTestCompareOp;
    uint32_t tFactor;
    uint32_t blendEnableBlending;
    uint32_t blendColorSrcFactor;
    uint32_t blendColorDstFactor;
    uint32_t blendColorBlendOp;
    uint32_t blendAlphaSrcFactor;
    uint32_t blendAlphaDstFactor;
    uint32_t blendAlphaBlendOp;
    uint32_t blendWriteMask;
    uint8_t alphaTestReferenceValue;
    uint8_t textureColorArg1Source;
    uint8_t textureColorArg2Source;
    uint8_t textureColorOperation;
    uint8_t textureAlphaArg1Source;
    uint8_t textureAlphaArg2Source;
    uint8_t textureAlphaOperation;
    uint8_t isTextureFactorBlend;
    uint8_t textureFactorFade;
    uint8_t isVertexColorBakedLighting;
    uint8_t padding[6];
  };

  LegacyMaterialIdentityHashData data{};
  data.colorTextureHash0 = colorTextures[0].getImageHash();
  data.colorTextureHash1 = colorTextures[1].getImageHash();
  data.samplerHash0 = samplers[0].ptr() != nullptr ? samplers[0]->info().calculateHash() : kEmptyHash;
  data.samplerHash1 = samplers[1].ptr() != nullptr ? samplers[1]->info().calculateHash() : kEmptyHash;
  data.alphaTestCompareOp = static_cast<uint32_t>(alphaTestCompareOp);
  data.tFactor = tFactor;
  data.blendEnableBlending = static_cast<uint32_t>(blendMode.enableBlending);
  data.blendColorSrcFactor = static_cast<uint32_t>(blendMode.colorSrcFactor);
  data.blendColorDstFactor = static_cast<uint32_t>(blendMode.colorDstFactor);
  data.blendColorBlendOp = static_cast<uint32_t>(blendMode.colorBlendOp);
  data.blendAlphaSrcFactor = static_cast<uint32_t>(blendMode.alphaSrcFactor);
  data.blendAlphaDstFactor = static_cast<uint32_t>(blendMode.alphaDstFactor);
  data.blendAlphaBlendOp = static_cast<uint32_t>(blendMode.alphaBlendOp);
  data.blendWriteMask = static_cast<uint32_t>(blendMode.writeMask);
  data.alphaTestReferenceValue = alphaTestReferenceValue;
  data.textureColorArg1Source = static_cast<uint8_t>(textureColorArg1Source);
  data.textureColorArg2Source = static_cast<uint8_t>(textureColorArg2Source);
  data.textureColorOperation = static_cast<uint8_t>(textureColorOperation);
  data.textureAlphaArg1Source = static_cast<uint8_t>(textureAlphaArg1Source);
  data.textureAlphaArg2Source = static_cast<uint8_t>(textureAlphaArg2Source);
  data.textureAlphaOperation = static_cast<uint8_t>(textureAlphaOperation);
  data.isTextureFactorBlend = isTextureFactorBlend ? 1u : 0u;
  data.textureFactorFade = static_cast<uint8_t>(textureFactorFade);
  data.isVertexColorBakedLighting = isVertexColorBakedLighting ? 1u : 0u;

  // NV-DXVK: fold in the inputs this fork's conversion reads on top of upstream's
  // (the PBR and TF2 aux textures, the emissive tint, the source* markers). Without
  // them the preserve path would keep a material whose tint or texture changed.
  const XXH64_hash_t conversionKey = getOpaqueConversionKey() ^ (sourcePsWritesCoverageMask ? 1ull : 0ull);

  return XXH64(&conversionKey, sizeof(conversionKey), hashStructByMemory<LegacyMaterialIdentityHashData,
      &LegacyMaterialIdentityHashData::colorTextureHash0,
      &LegacyMaterialIdentityHashData::colorTextureHash1,
      &LegacyMaterialIdentityHashData::samplerHash0,
      &LegacyMaterialIdentityHashData::samplerHash1,
      &LegacyMaterialIdentityHashData::alphaTestCompareOp,
      &LegacyMaterialIdentityHashData::tFactor,
      &LegacyMaterialIdentityHashData::blendEnableBlending,
      &LegacyMaterialIdentityHashData::blendColorSrcFactor,
      &LegacyMaterialIdentityHashData::blendColorDstFactor,
      &LegacyMaterialIdentityHashData::blendColorBlendOp,
      &LegacyMaterialIdentityHashData::blendAlphaSrcFactor,
      &LegacyMaterialIdentityHashData::blendAlphaDstFactor,
      &LegacyMaterialIdentityHashData::blendAlphaBlendOp,
      &LegacyMaterialIdentityHashData::blendWriteMask,
      &LegacyMaterialIdentityHashData::alphaTestReferenceValue,
      &LegacyMaterialIdentityHashData::textureColorArg1Source,
      &LegacyMaterialIdentityHashData::textureColorArg2Source,
      &LegacyMaterialIdentityHashData::textureColorOperation,
      &LegacyMaterialIdentityHashData::textureAlphaArg1Source,
      &LegacyMaterialIdentityHashData::textureAlphaArg2Source,
      &LegacyMaterialIdentityHashData::textureAlphaOperation,
      &LegacyMaterialIdentityHashData::isTextureFactorBlend,
      &LegacyMaterialIdentityHashData::textureFactorFade,
      &LegacyMaterialIdentityHashData::isVertexColorBakedLighting,
      &LegacyMaterialIdentityHashData::padding>(data));
}

bool getEnableDiffuseLayerOverrideHack() {
  return TranslucentMaterialOptions::enableDiffuseLayerOverride();
}

float getEmissiveIntensity() {
  return RtxOptions::emissiveIntensity();
}

float getDisplacementFactor() {
  return RtxOptions::Displacement::displacementFactor();
}

float getDisplacementInFactor() {
  return RtxOptions::Displacement::displacementFactor() * RtxOptions::Displacement::displacementInFactor();
}

float getDisplacementOutFactor() {
  return RtxOptions::Displacement::displacementFactor() * RtxOptions::Displacement::displacementOutFactor();
}

// NV-DXVK [perf]: every set*() on a generated material ends in sanitizeData() +
// updateCachedHash(), and both walk EVERY field of the material (18
// TextureRef::getImageHash() + 42 chained XXH64 for the opaque material). Setting
// N fields with set*() therefore hashes the whole material N times to produce one
// result. This builder and as<OpaqueMaterialData>() below both use the set*Deferred()
// form -- field + dirty bit only -- and pay for exactly one finalizeEdits() at the
// end. The material produced is byte-identical; see finalizeEdits() in
// rtx_material_data.h for why. Measured at 8us/call ([Perf.MatData]), ~9 ms of a
// 73.6 ms TF2 frame, because this runs once per no-replacement draw call.
dxvk::OpaqueMaterialData LegacyMaterialData::createDefault() {
  OpaqueMaterialData opaqueMat;
  opaqueMat.setAnisotropyConstantDeferred(LegacyMaterialDefaults::anisotropy());
  opaqueMat.setEmissiveIntensityDeferred(LegacyMaterialDefaults::emissiveIntensity());
  opaqueMat.setAlbedoConstantDeferred(LegacyMaterialDefaults::albedoConstant());
  opaqueMat.setOpacityConstantDeferred(LegacyMaterialDefaults::opacityConstant());
  opaqueMat.setRoughnessConstantDeferred(LegacyMaterialDefaults::roughnessConstant());
  opaqueMat.setMetallicConstantDeferred(LegacyMaterialDefaults::metallicConstant());
  opaqueMat.setEmissiveColorConstantDeferred(LegacyMaterialDefaults::emissiveColorConstant());
  opaqueMat.setEnableEmissionDeferred(LegacyMaterialDefaults::enableEmissive());
  opaqueMat.setEnableThinFilmDeferred(LegacyMaterialDefaults::enableThinFilm());
  opaqueMat.setAlphaIsThinFilmThicknessDeferred(LegacyMaterialDefaults::alphaIsThinFilmThickness());
  opaqueMat.setThinFilmThicknessConstantDeferred(LegacyMaterialDefaults::thinFilmThicknessConstant());
  // Finalize here rather than leaving it to the caller: createDefault() is a public
  // factory and must hand back a material whose getHash() is current. as<>() below
  // then does its own single finalizeEdits() after its own run of deferred writes,
  // so a conversion costs two full hash passes instead of the ~18 it used to.
  opaqueMat.finalizeEdits();
  return opaqueMat;
}

// NV-DXVK [perf]: see the declaration in rtx_materials.h for why getHash() cannot
// be used as the conversion key. Keep this in sync with as<OpaqueMaterialData>()
// below -- a field read there but missing here is a false cache hit, i.e. one
// draw silently rendered with another draw's material.
XXH64_hash_t LegacyMaterialData::getOpaqueConversionKey() const {
  // Texture identity, not texture content hash: getUniqueKey() is a plain member
  // read, while getImageHash() chases into the image object. Same uniqueKey means
  // the same underlying view (it is derived from the VkImageView handle), which is
  // all the conversion needs -- the converted material stores the TextureRef
  // itself, so streaming that swaps a mip view stays correct through a cache hit.
  auto texKey = [](const TextureRef& t) -> uint64_t {
    // getUniqueKey() asserts on an invalid ref, so gate on isValid() first.
    return t.isValid() ? static_cast<uint64_t>(t.getUniqueKey()) : 0ull;
  };

  struct KeyData {
    XXH64_hash_t legacyHash;
    uint64_t     texKeys[12];
    uint64_t     sampler;
    uint32_t     texEmptyMask;
    uint32_t     flags;
    float        emissiveTint[3];
    float        sseRow0[2];
    float        sseRow1[2];
    float        sseTranslate[2];
  };

  // memset, do NOT use an aggregate initialiser. KeyData has trailing padding and
  // this is hashed with sizeof(), so uninitialised padding would give one material
  // a different key on different calls -- the exact failure mode documented on
  // updateCachedHash() above, where a byte-for-byte identical material produced a
  // different hash depending on the call path.
  KeyData kd;
  std::memset(&kd, 0, sizeof(kd));
  static_assert(alignof(KeyData) <= 8 && sizeof(KeyData) % 4 == 0);

  // Covers the 11 texture content hashes plus blend and alpha-test state, and is
  // itself read by the conversion via lookupHash(ignoreAlphaOnTextures, getHash()).
  kd.legacyHash = m_cachedHash;

  // Order must match the texEmptyMask bit order below.
  const TextureRef* const texes[12] = {
    &colorTextures[0], &colorTextures[1], &normalTexture, &roughnessTexture,
    &metallicTexture,  &emissiveTexture,  &ambientOcclusionTexture,
    &lightmapTexture,  &lightmap2Texture, &detailTexture, &cloudMaskTexture,
    &screenSpaceEmissiveMaskTexture
  };
  for (uint32_t i = 0; i < 12; ++i) {
    kd.texKeys[i] = texKey(*texes[i]);
    // The conversion branches on isImageEmpty(), not just validity, so the key has
    // to carry it or a texture that streams in mid-scene would keep serving the
    // cached no-texture material.
    if (texes[i]->isImageEmpty()) {
      kd.texEmptyMask |= (1u << i);
    }
  }

  // Pointer identity is sound here: a cache entry holds an Rc to its sampler, so
  // that address cannot be recycled by a different sampler while the entry lives.
  kd.sampler = reinterpret_cast<uint64_t>(getSampler().ptr());

  kd.flags = (sourceUsesEmission               ? 1u << 0 : 0u)
           | (sourceAlphaModulatesEmissive     ? 1u << 1 : 0u)
           | (sourceIsUnlitUI                  ? 1u << 2 : 0u)
           | (sourceTf2FogCapable              ? 1u << 3 : 0u)
           | (sourceAlbedoIsPremultiplied      ? 1u << 4 : 0u)
           | (sourceForceIgnoreAlphaChannel    ? 1u << 5 : 0u)
           | (hasScreenSpaceEmissive           ? 1u << 6 : 0u);

  kd.emissiveTint[0] = sourceEmissiveTint.x;
  kd.emissiveTint[1] = sourceEmissiveTint.y;
  kd.emissiveTint[2] = sourceEmissiveTint.z;
  kd.sseRow0[0]      = screenSpaceEmissiveUv1RotScaleX.x;
  kd.sseRow0[1]      = screenSpaceEmissiveUv1RotScaleX.y;
  kd.sseRow1[0]      = screenSpaceEmissiveUv1RotScaleY.x;
  kd.sseRow1[1]      = screenSpaceEmissiveUv1RotScaleY.y;
  kd.sseTranslate[0] = screenSpaceEmissiveUv1Translate.x;
  kd.sseTranslate[1] = screenSpaceEmissiveUv1Translate.y;

  return XXH3_64bits(&kd, sizeof(kd));
}

template<> OpaqueMaterialData LegacyMaterialData::as() const {
  // Legacy materials have parameters that can directly carry over onto the opaque material.
  // NV-DXVK [perf]: this runs once per no-replacement draw, i.e. ~every TF2 draw, so it
  // makes exactly one full OpaqueMaterialData copy (a large struct holding ~18 TextureRefs).
  // createDefault() reads the options and hashes the material, so it runs only after one of its options changed
  static OpaqueMaterialData defaultLegacyOpaqueMaterial;
  if (s_defaultLegacyOpaqueMaterialChanged.exchange(false)) {
    defaultLegacyOpaqueMaterial = createDefault();
  }
  // Copy off the defaults, and make dynamic adjustments for the remaining params from this legacy material
  OpaqueMaterialData opaqueMat(defaultLegacyOpaqueMaterial);
  if (LegacyMaterialDefaults::useAlbedoTextureIfPresent()) {
    opaqueMat.setAlbedoOpacityTextureDeferred(getColorTexture());
  }
  if (getColorTexture2().isValid()) {
    opaqueMat.setSecondaryTextureDeferred(getColorTexture2());
  }
  // NV-DXVK: forward PBR maps discovered from the pixel-shader RDEF.
  // Populated by D3D11Rtx::FillMaterialData for games that name their SRVs
  // (e.g. Titanfall 2: albedoTexture/normalTexture/glossTexture/specTexture/
  // emissiveTexture at t0..t4). When empty, the opaque material falls back
  // to the rtx.legacyMaterial.* constants for that channel.
  if (normalTexture.isValid() && !normalTexture.isImageEmpty()) {
    opaqueMat.setNormalTextureDeferred(normalTexture);
  }
  if (roughnessTexture.isValid() && !roughnessTexture.isImageEmpty()) {
    opaqueMat.setRoughnessTextureDeferred(roughnessTexture);
  }
  if (metallicTexture.isValid() && !metallicTexture.isImageEmpty()) {
    opaqueMat.setMetallicTextureDeferred(metallicTexture);
  }
  // NV-DXVK: emission gated on the PS's own intent — the legacy classifier
  // forwards `emissiveTexture` (slot t4) for every Source PS that declares
  // it, but TF2 PSes only actually compute per-pixel emission when their
  // RDEF marks `CBufUberStatic.c_emissiveTint` as used (D3D_SVF_USED).
  // Reading that flag at FillMaterialData time and gating here means the
  // emissive map is wired into the BRDF only for materials whose original
  // shader was authored to be emissive — water/refract/decal layers that
  // happen to carry an emissive_texture binding stay non-emissive, killing
  // the "lighting bouncing off surfaces" bug that the blend-state-driven
  // promotion in rtx_instance_manager.cpp produced. Tint is forwarded
  // verbatim from the PS CB; alpha-modulate semantic is wired through to
  // the slang shader via setAlphaModulateEmissive (see flag bit
  // OPAQUE_SURFACE_MATERIAL_FLAG_ALPHA_MODULATE_EMISSIVE).
  if (sourceUsesEmission) {
    if (emissiveTexture.isValid() && !emissiveTexture.isImageEmpty()) {
      opaqueMat.setEmissiveColorTextureDeferred(emissiveTexture);
    }
    // The colour constant is cut at 1 and the game's tint is not (4 and 5 on embers), so the intensity
    // carries what is above 1. Game's c_emissiveTint=(1,1,1,_) is "use texture as-is", less is dimmed.
    const float strength = std::max(1.0f, std::max(sourceEmissiveTint.x, std::max(sourceEmissiveTint.y, sourceEmissiveTint.z)));
    opaqueMat.setEmissiveColorConstantDeferred(sourceEmissiveTint / strength);
    opaqueMat.setEnableEmissionDeferred(true);
    opaqueMat.setEmissiveIntensityDeferred(strength);
    opaqueMat.setAlphaModulateEmissiveDeferred(sourceAlphaModulatesEmissive);
    // NV-DXVK: signal the slang shader that emissiveColorConstant carries
    // a per-draw tint that must MULTIPLY the per-pixel emissive texture
    // sample (vs. the legacy overwrite-as-fallback semantic). Required for
    // exact PS fidelity on materials whose c_emissiveTint != (1,1,1).
    opaqueMat.setEmissiveTintFromConstantDeferred(true);
  }

  // NV-DXVK: TF2 worldspace VGUI/HUD shader handling. The original PS
  // composes its final color from font glyph + atlas + per-style buffers
  // and writes it to SV_Target with no lighting — so the path tracer must
  // render the surface unlit (isMatte=true via the GPU surface flag set
  // from rtx_instance_manager.cpp) AND output the picked color texture as
  // emissive radiance so the pixel is visible at all. Without this UI
  // panels otherwise appear pitch-black inside dark rooms because the only
  // light source the BRDF sees is the world's (very dim, post-fix).
  if (sourceIsUnlitUI) {
    if (getColorTexture().isValid() && !getColorTexture().isImageEmpty()) {
      opaqueMat.setEmissiveColorTextureDeferred(getColorTexture());
    }
    opaqueMat.setEmissiveColorConstantDeferred(Vector3(1.f, 1.f, 1.f));
    opaqueMat.setEnableEmissionDeferred(true);
    opaqueMat.setEmissiveIntensityDeferred(1.0f);
    // Tint = (1,1,1) and EmissiveTintFromConstant=true → slang multiplies
    // emissiveSample × (1,1,1) = emissiveSample (no tint shift), exactly
    // what the original PS produces.
    opaqueMat.setEmissiveTintFromConstantDeferred(true);
    // Routed to surface.isMatte at instance build time — see
    // rtx_instance_manager.cpp:appendInstance.
    opaqueMat.setIsUnlitOutputDeferred(true);
  }

  // NV-DXVK: TF2 3D-skybox cloud billboard — forward the fog-reconstruction
  // marker. d3d11_rtx.cpp::FillMaterialData set this when the PS reads
  // c_fogColorFactor and the draw is premultiplied-blended. The opaque
  // surface shader uses the resulting OPAQUE_SURFACE_MATERIAL_FLAG_TF2_
  // SKYBOX_FOG to rebuild the game's fog-blend synthesis from cb.tf2Fog*.
  // The tag hides the surface unless that rebuild is on, so only what cannot be drawn may carry it. Lit
  // surfaces (they have a normal map: decals, trims, water, signs) need no rebuild, the composite pass
  // fogs them. Unlit sheets have their own formula: captureUnlitSheet in d3d11_rtx.cpp, a UvDistortion entry.
  const bool hasUvDistortion = !hasScreenSpaceEmissive && screenSpaceEmissiveMaskTexture.isValid();
  if (sourceTf2FogCapable && !hasUvDistortion && !normalTexture.isValid()) {
    opaqueMat.setTf2SkyboxFogDeferred(true);
  }
  // NV-DXVK: premultiplied-alpha-blend source — forward the marker so the
  // GPU material gets OPAQUE_SURFACE_MATERIAL_FLAG_ALBEDO_IS_PREMULTIPLIED.
  // The slang shader then skips the opacity-multiply inside albedoToAdjusted-
  // Albedo / calcBaseReflectivity for these surfaces (their .rgb is already
  // premultiplied, multiplying again would double-darken soft edges).
  if (sourceAlbedoIsPremultiplied) {
    opaqueMat.setAlbedoIsPremultipliedDeferred(true);
  }
  if (ambientOcclusionTexture.isValid() && !ambientOcclusionTexture.isImageEmpty()) {
    opaqueMat.setAmbientOcclusionTextureDeferred(ambientOcclusionTexture);
  }
  if (lightmapTexture.isValid() && !lightmapTexture.isImageEmpty()) {
    opaqueMat.setLightmapTextureDeferred(lightmapTexture);
  }
  if (lightmap2Texture.isValid() && !lightmap2Texture.isImageEmpty()) {
    opaqueMat.setLightmap2TextureDeferred(lightmap2Texture);
  }
  if (detailTexture.isValid() && !detailTexture.isImageEmpty()) {
    opaqueMat.setDetailTextureDeferred(detailTexture);
  }
  if (cloudMaskTexture.isValid() && !cloudMaskTexture.isImageEmpty()) {
    opaqueMat.setCloudMaskTextureDeferred(cloudMaskTexture);
  }

  // NV-DXVK: forward the TF2 viewmodel "screen-space scrolling overlay"
  // emissive params to the slang material when FillMaterialData detected
  // the pattern. The slang shader uses these (gated by the
  // OPAQUE_SURFACE_MATERIAL_FLAG_HAS_SCREEN_SPACE_EMISSIVE flag bit) to
  // sample the emissive texture at SV_Position-derived UV instead of mesh
  // UV, and optionally multiplies by the mask texture sampled at mesh UV.
  // c_uv1RotScale and c_uv1Translate are the raw values from CBufUberStatic;
  // the per-frame engine animation scalar (c_rcpRenderTargetSize and the
  // per-frame translate scalar) get folded in on the slang side using its
  // existing camera-state binding.
  if (hasScreenSpaceEmissive) {
    opaqueMat.setHasScreenSpaceEmissiveDeferred(true);
    opaqueMat.setScreenSpaceEmissiveMatRow0Deferred(screenSpaceEmissiveUv1RotScaleX);
    opaqueMat.setScreenSpaceEmissiveMatRow1Deferred(screenSpaceEmissiveUv1RotScaleY);
    opaqueMat.setScreenSpaceEmissiveTranslateDeferred(screenSpaceEmissiveUv1Translate);
    if (screenSpaceEmissiveMaskTexture.isValid() && !screenSpaceEmissiveMaskTexture.isImageEmpty()) {
      opaqueMat.setScreenSpaceEmissiveMaskTextureDeferred(screenSpaceEmissiveMaskTexture);
    }
    // NV-DXVK: one-shot per-LegacyMaterialData log to confirm the
    // screen-space emissive flag actually flows from FillMaterialData
    // through to OpaqueMaterialData (and from there into the GPU material
    // via writeGPUData's OPAQUE_SURFACE_MATERIAL_FLAG_HAS_SCREEN_SPACE_
    // EMISSIVE bit). Hash-keyed so we don't spam per draw.
    static std::unordered_set<XXH64_hash_t> sSseConvLogged;
    static std::mutex sSseConvLoggedMu;
    bool firstConv = false;
    {
      std::lock_guard<std::mutex> lk(sSseConvLoggedMu);
      firstConv = sSseConvLogged.insert(getHash()).second;
    }
    if (firstConv) {
      Logger::info(str::format(
        "[ScreenSpaceEmissive.Conv] LegacyMaterialData hash=0x", std::hex, getHash(), std::dec,
        " → OpaqueMaterialData with HasScreenSpaceEmissive=true"
        " mat=(", screenSpaceEmissiveUv1RotScaleX.x, ",", screenSpaceEmissiveUv1RotScaleX.y,
        " | ", screenSpaceEmissiveUv1RotScaleY.x, ",", screenSpaceEmissiveUv1RotScaleY.y, ")",
        " trsl=(", screenSpaceEmissiveUv1Translate.x, ",", screenSpaceEmissiveUv1Translate.y, ")",
        " maskTexValid=", (screenSpaceEmissiveMaskTexture.isValid() && !screenSpaceEmissiveMaskTexture.isImageEmpty() ? 1 : 0)));
    }
  } else if (screenSpaceEmissiveMaskTexture.isValid() && !screenSpaceEmissiveMaskTexture.isImageEmpty()) {
    // [UvDistortion] see rtx_uv_distortion.h: .x is the table entry, the texture is
    // uvDistortionTexture (uvDistortion2Texture went through cloudMaskTexture above).
    opaqueMat.setScreenSpaceEmissiveMatRow0Deferred(screenSpaceEmissiveUv1RotScaleX);
    opaqueMat.setScreenSpaceEmissiveMaskTextureDeferred(screenSpaceEmissiveMaskTexture);
  }
  // Indicate that we have an exact sampler to use on this material, directly from game
  if (getSampler().ptr()) {
    opaqueMat.setSamplerOverride(getSampler());
  }
  // Ignore colormap alpha of legacy texture if tagged as 'ignoreAlphaOnTextures'
  bool ignoreAlphaChannel = LegacyMaterialDefaults::ignoreAlphaChannel();
  if (!ignoreAlphaChannel) {
    ignoreAlphaChannel = lookupHash(RtxOptions::ignoreAlphaOnTextures(), getHash());
  }
  // NV-DXVK: structural per-draw override from D3D11 state — set in
  // FillMaterialData when blend is disabled AND no alpha test fires.
  // For those surfaces the alpha channel is non-load-bearing; without
  // this override the sampled alpha leaks into opacity and
  // albedoToAdjustedAlbedo darkens encoded albedo, producing the
  // 0x2a729-class residual drift the previous-handoff fix left behind.
  // OR'd with the existing hash-allowlist path so manually-tagged
  // textures still win when applicable.
  if (sourceForceIgnoreAlphaChannel) {
    ignoreAlphaChannel = true;
  }
  opaqueMat.setIgnoreAlphaChannel(ignoreAlphaChannel);
  // Single flush for every set*Deferred() above. setSamplerOverride /
  // setIgnoreAlphaChannel are hand-written accessors that never touched the hash,
  // so their position relative to this call does not matter.
  opaqueMat.finalizeEdits();
  return opaqueMat;
}

template<> TranslucentMaterialData LegacyMaterialData::as() const {
  TranslucentMaterialData transluscentMat;
  if (getSampler().ptr()) {
    transluscentMat.setSamplerOverride(getSampler());
  }
  return transluscentMat;
}

template<> RayPortalMaterialData LegacyMaterialData::as() const {
  RayPortalMaterialData portalMat;
  portalMat.getMaskTexture() = getColorTexture();
  portalMat.getMaskTexture2() = getColorTexture2();
  portalMat.setEnableEmission(true);
  portalMat.setEmissiveIntensity(1.f);
  portalMat.setSpriteSheetCols(1);
  portalMat.setSpriteSheetRows(1);
  if (getSampler().ptr()) {
    portalMat.setSamplerOverride(getSampler());
  }
  return portalMat;
}


} // namespace dxvk
