#pragma once

#include <cstdint>

// NV-DXVK [UvDistortion]: the game's flowing liquids (uvDistortionTexture in the
// uber pixel shader, e.g. the red waste in the sewers). Read out of PS 0x2990747753939622:
//   uvN = dot(uv, c_uvNRotScaleX/Y) + c_uvNTranslate * c_gameTime        N = 1..3
//   d   = (uvDistortionTexture(uv3) * 2 - 1) * c_uvDistortionIntensity
//       + (uvDistortion2Texture(uv2) * 2 - 1) * c_uvDistortion2Intensity
//   albedo, normal, gloss at uv1 + d * (c_uv1RotScaleX.x, c_uv1RotScaleY.y)
//   spec                  at uv2 + d * (c_uv2RotScaleX.x, c_uv2RotScaleY.y)
//
// The parameters sit in a table and a material carries the entry's number in
// screenSpaceEmissiveUv1RotScaleX.x, which it does not otherwise use. No struct
// changes size, so this can be patched into a running game.
namespace dxvk {

  // The first 88 bytes of the game's CBufUberStatic, as they are.
  struct UvDistortion {
    float uv1X[2], uv1Y[2], uv1T[2];
    float uv2X[2], uv2Y[2], uv2T[2];
    float uv3X[2], uv3Y[2], uv3T[2];
    float intensity[2], intensity2[2];

    // A blended sheet with layerBlendTexture instead of a second distortion (PS 0f767d93, the
    // water on the lobby's text wall). intensity2 is then { c_layerBlendRamp, -1024 }, the
    // second texture is layerBlendTexture (at uv1 + d), every other map is read at uv2 + d, and
    //   opacity = albedo.a * c_opacity * (1 - saturate(ramp * (blend - 1) + (ramp + 1) * vertexAlpha))
    //
    // An unlit sheet (captureUnlitSheet in d3d11_rtx.cpp) has intensity2[1] = -2048 and no flow. The second
    // texture is opacityMultiplyTexture at uv2, or none. The rest is: uv3 relative to uv1 = the tint's
    // r, g, b; uv3T = distance fade scale, bias; intensity = edge fade exponent, inner; intensity2[0] = outer.
    // Inner and outer already contain c_opacity.
    //
    // A lit layer that glows through a moving mask (captureGlowLayer) has intensity2 = { 1 when the vertex
    // alpha counts, -8192 }. The second texture is emissiveMultiplyTexture at uv1 + d, uv2 and uv3 are the
    // mesh's own coordinates, where every other map is read, and the detail slot has opacityMultiplyTexture.
    //
    // A glow sheet (drawsGlowSheet) flows like a liquid, without a mark: it is the one kind with an
    // emissive texture and no normal map. opacityMultiplyTexture is in the detail slot and
    // emissiveMultiplyTexture in the metallic one, both at uv1 + d.

    // A fire card (readFireCards) is one of the game's particles, traced for its light only. intensity2 =
    // { 1 when additive, -16384 }, uv3 = the brightness as for an unlit sheet, and the second texture is
    // ColorRamp or none.

    // An energy shield (drawsShield) has intensity2 = { what c_albedoTint was divided by, -32768 }. The first
    // texture is uvDistortion2Texture at the mesh's own coordinates, the second emissiveMultiplyTexture at uv2 + d,
    // where the emissive texture is read too; opacityMultiplyTexture is in the detail slot, at uv1 + d. uv3 holds
    // the edge fades: uv3X = opacity exponent, inner; uv3Y = opacity outer, glow exponent; uv3T = glow inner, outer.

    // Two glowing textures (twoTextureDress; the formula is at TwoTextureLook) have intensity2 = { edge power, -1536 }
    // and no coordinates at uv1. uv1X, uv1Y, uv1T = the first layer's colour, then the second's, both times their opacity;
    // uv2X, uv2Y = the second texture's place on the screen; uv2T, uv3X[0] = the first fresnel's bias, scale, sharpness;
    // uv3X[1], uv3Y = the second's; uv3T, intensity = the edge's colour, then its reach.
    // With both scales 0, uv3Y[1] is a TwoTextureMode: 1 = uv2 is relative to the mesh's own coordinates, 2 = the layers
    // are multiplied, 4 = it covers what is behind it with the textures' opacity times uv3X[1], 8 = it is solid,
    // 16 = the second texture moves sideways, and 32 = down as fast, or 64 = up as fast.

    // Entry number of these parameters, 0 when the table is full or uv1 has no area.
    static uint32_t add(const UvDistortion& params, bool& isNew);
    // Entries never change once added, so the pointer stays valid. Null for 0.
    static const UvDistortion* find(uint32_t id);
  };
  static_assert(sizeof(UvDistortion) == 88);

}
