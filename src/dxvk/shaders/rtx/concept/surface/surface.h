/*
* Copyright (c) 2022-2023, NVIDIA CORPORATION. All rights reserved.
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

// Disable Slang warning about deprecation of inheritance in favor of composition
// struct Base { int a; };
// struct Inherited : public Base { int b; }; <- no more this
// struct Composed { Base base; int b; }; <- only this
#pragma warning(disable:30816)

#include "surface_shared.h"
#include "rtx/utility/packing.slangh"

// NV-DXVK [perf]: compile-time control over the per-pixel state carried in
// SurfaceInteraction.
//
// SurfaceInteraction lives across the whole material evaluation, so every member
// is live state the register allocator must keep. The primary-ray shader compiles
// to Register Count=255 (the hardware cap) and spills 144 B/thread, which pins it
// at roughly 8 warps/SM of 48. Measurements showed register pressure behaves as a
// cliff rather than a slope here: removing WBOIT left the count at 255 and bought
// nothing, while the POM + thin film removal reached 168 and bought 22%. So the
// only thing worth doing is taking out enough state at once to get under the cap,
// and the cheapest state to remove is the state that is not a rendering feature.
//
// REMIX_SI_DEBUG_FIELDS (default OFF) - pure instrumentation: the gradient path
// classifier used to colorize albedo on a debug view, and the clip-w / hit-world
// values captured for the per-pixel scene dump CSV. Disabling costs those two
// diagnostics and nothing that reaches a rendered frame.
//
// The VGUI members below (vguiSecondaryQuadPos / vguiGlyphDims /
// vguiPackedIndices / the two secondary-pos gradients) are ~10 more dwords of
// the same kind of always-allocated state, and they are the obvious next lever
// if this is not enough. They are deliberately NOT behind a flag yet: they are a
// live rendering feature with roughly 40 use sites, so guarding them is a real
// change rather than a one-line toggle, and a flag that does not compile when
// flipped is worse than no flag.
#ifndef REMIX_SI_DEBUG_FIELDS
#define REMIX_SI_DEBUG_FIELDS 0
#endif

struct Surface
{
  // Note: Currently aligned nicely to 240 bytes, avoid changing the size of this structure (as it will require
  // more 128 byte cachelines to be brought in for a single Surface read).
  u16vec4 data0a;
  u16vec4 data0b;
  uint4 data1;
  uint4 data2;
  uint4 data3;
  uint4 data4;
  uint4 data5;
  uint4 data6;
  uint4 data7;
  uint4 data8;
  uint4 data9;
  uint4 data10;
  uint4 data11;
  uint4 data12;
  uint4 data13;
  uint4 data14;
  uint4 data15;

  // flags and properties

  // Note: Potentially temporary flag for "fullbright" rendered things (e.g. the skybox) which should appear emissive-like.
  // This may be able to be determined by some sort of legacy render state in the future, but for now this flag can be used.
  property bool isEmissive
  {
    get { return packedFlagGet(data2.w, 1 << 0); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 0) : packedFlagUnset(data2.w, 1 << 0); }
  }

  // Note: Indicates that there are no opacity-related blend modes (or translucency) on the associated Surface Material.
  // This allows for optimizations in hit logic by being able to early out before expensive material decoding is done.
  property bool isFullyOpaque
  {
    get { return packedFlagGet(data2.w, 1 << 1); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 1) : packedFlagUnset(data2.w, 1 << 1); }
  }

  property bool isStatic
  {
    get { return packedFlagGet(data2.w, 1 << 2); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 2) : packedFlagUnset(data2.w, 1 << 2); }
  }

  property bool invertedBlend
  {
    get { return packedFlagGet(data2.w, 1 << 18); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 18) : packedFlagUnset(data2.w, 1 << 18);  }
  }

  property bool isBlendingDisabled
  {
    get { return packedFlagGet(data2.w, 1 << 19); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 19) : packedFlagUnset(data2.w, 1 << 19); }
  }

  // Note: Not to be confused with isEmissive, this flag indicates that an emissive blend mode is in use. This can be
  // calculated on the GPU if needed but since space is currently available in the MemorySurface struct it is fine to precompute.
  property bool isEmissiveBlend
  {
    get { return packedFlagGet(data2.w, 1 << 20); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 20) : packedFlagUnset(data2.w, 1 << 20);  }
  }

  property bool isParticle
  {
    get { return packedFlagGet(data2.w, 1 << 21); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 21)  : packedFlagUnset(data2.w, 1 << 21); }
  }

  property bool isDecal
  {
    get { return packedFlagGet(data2.w, 1 << 22); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 22) : packedFlagUnset(data2.w, 1 << 22); }
  }

  property bool hasMaterialChanged
  {
    get { return packedFlagGet(data2.w, 1 << 23); }
    set { data2.w = newValue ? packedFlagSet(data2.w,1 << 23) : packedFlagUnset(data2.w, 1 << 23); }
  }

  property bool isAnimatedWater
  {
    get { return packedFlagGet(data2.w, 1 << 24); }
    set { data2.w = newValue ? packedFlagSet(data2.w,1 << 24) : packedFlagUnset(data2.w, 1 << 24); }
  }

  property bool isClipPlaneEnabled
  {
    get { return packedFlagGet(data2.w, 1 << 25); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 25) : packedFlagUnset(data2.w, 1 << 25); }
  }

  property bool isMatte
  {
    get { return packedFlagGet(data2.w, 1 << 26); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 26) : packedFlagUnset(data2.w, 1 << 26); }
  }

  property bool isTextureFactorBlend
  {
    get { return packedFlagGet(data2.w, 1 << 27); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 27) : packedFlagUnset(data2.w, 1 << 27); }
  }

  property bool isMotionBlurMaskOut
  {
    get { return packedFlagGet(data2.w, 1 << 28); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 28) : packedFlagUnset(data2.w, 1 << 28); }
  }

  // Note: A flag to indicate that spritesheet adjustment shouldn't be done in the Surface Interaction, typically
  // because it will be done elsewhere for another reason (e.g. for the Ray Portal case where it is done in the Surface
  // Material Interaction instead).
  property bool skipSurfaceInteractionSpritesheetAdjustment
  {
    get { return packedFlagGet(data2.w, 1 << 29); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 29) : packedFlagUnset(data2.w, 1 << 29); }
  }

  // SceneManager preserve path (usePreservePath); not the same as motion-related isStatic.
  property bool isPreservePath
  {
    get { return packedFlagGet(data2.w, 1 << 30); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1 << 30) : packedFlagUnset(data2.w, 1 << 30); }
  }

  // Sludge floating on water (rtx.sludgeTextures), see water_sim_sludge.slangh.
  property bool isSludge
  {
    get { return packedFlagGet(data2.w, 1u << 31); }
    set { data2.w = newValue ? packedFlagSet(data2.w, 1u << 31) : packedFlagUnset(data2.w, 1u << 31); }
  }

  // Matrices

  property mat4x3 prevObjectToWorld
  {
    get 
    {
      const vec4 m0 = asfloat(data3);
      const vec4 m1 = asfloat(data4);
      const vec4 m2 = asfloat(data5);
      return transpose(mat3x4(
        m0.xyz,
        vec3(m0.w, m1.xy),
        vec3(m1.zw, m2.x),
        m2.yzw));
    }
    set 
    {
      mat3x4 transposed = transpose(newValue);
      data3 = asuint(vec4(transposed[0], transposed[1].x));
      data4 = asuint(vec4(transposed[1].yz, transposed[2].xy));
      data5 = asuint(vec4(transposed[2].z, transposed[3]));
    }
  }

  property mat3x3 normalObjectToWorld
  {
    get
    {
      const  vec4 m0 = asfloat(data6);
      const  vec4 m1 = asfloat(data7);
      const float m2 = asfloat(data13.w);
      return transpose(mat3x3(
        m0.xyz,
        vec3(m0.w, m1.xy),
        vec3(m1.zw, m2)));
    }
    set
    {
      mat3x3 transposed = transpose(newValue);
      data6 = asuint(vec4(transposed[0], transposed[1].x));
      data7 = asuint(vec4(transposed[1].yz, transposed[2].xy));
      data13.w = asuint(transposed[2].z);
    }
  }

  property mat4x3 objectToWorld
  {
    get 
    {
      const vec4 m0 = asfloat(data8);
      const vec4 m1 = asfloat(data9);
      const vec4 m2 = asfloat(data10);
      return transpose(mat3x4(
        m0.xyz,
        vec3(m0.w, m1.xy),
        vec3(m1.zw, m2.x),
        m2.yzw));
    }
    set 
    {
      mat3x4 transposed = transpose(newValue);
      data8 = asuint(vec4(transposed[0], transposed[1].x));
      data9 = asuint(vec4(transposed[1].yz, transposed[2].xy));
      data10 = asuint(vec4(transposed[2].z, transposed[3]));
    }
  }

  // Note: This is only a 4x2 matrix as currently our texture transform implementation only supports <= 2 elements, so the 3rd and 4th
  // elements this matrix may generate are currently never used (nor is the perspective division when projection is enabled, though this may
  // justify increasing this to a 4x3 matrix in the future for things projecting 3D coordinates down to 2D coordinates as this should be doable
  // to support).
  property mat4x2 textureTransform
  {
    get 
    {
      const vec4 m0 = asfloat(data11);
      const vec4 m1 = asfloat(data12);
      return mat4x2(m0, m1);
    }
    set 
    {
      data11 = asuint(newValue[0]);
      data12 = asuint(newValue[1]);
    }
  }

  // Buffers

  property uint16_t positionBufferIndex
  {
    get { return data0a.x; }
    set { data0a.x = newValue; }
  }

  property uint16_t previousPositionBufferIndex
  {
    get { return data0a.y; }
    set { data0a.y = newValue; }
  }

  property uint16_t normalBufferIndex
  {
    get { return data0a.z; }
    set { data0a.z = newValue; }
  }

  property uint16_t texcoordBufferIndex
  {
    get { return data0a.w; }
    set { data0a.w = newValue; }
  }

  property uint16_t indexBufferIndex
  {
    get { return data0b.x; }
    set { data0b.x = newValue; }
  }

  property uint16_t color0BufferIndex
  {
    get { return data0b.y; }
    set { data0b.y = newValue; }
  }

  property bool normalsEncoded
  {
    get { return packedFlagGet(data0b.z, 1 << 0); }
    set { data0b.z = newValue ? packedFlagSet(data0b.z, 1 << 0) : packedFlagUnset(data0b.z, 1 << 0); }
  }

  property bool isVertexColorBakedLighting
  {
    get { return packedFlagGet(data0b.z, 1 << 1); }
    set { data0b.z = newValue ? packedFlagSet(data0b.z, 1 << 1) : packedFlagUnset(data0b.z, 1 << 1); }
  }

  // NV-DXVK: lightmap UV (TEXCOORD1) presence. Lives in flags0 alongside
  // normalsEncoded and isVertexColorBakedLighting (the C++ writeGPUData
  // pack-site). When set, surface_interaction reads two extra floats from
  // the interleaved vertex buffer at offset (texcoordOffset + 8 bytes) and
  // stores them in surfaceInteraction.lightmapTextureCoordinates so the
  // opaque material's lightmap sampler can use them.
  property bool hasLightmap
  {
    get { return packedFlagGet(data0b.z, 1 << 2); }
    set { data0b.z = newValue ? packedFlagSet(data0b.z, 1 << 2) : packedFlagUnset(data0b.z, 1 << 2); }
  }

  // NV-DXVK: TF2 worldspace VGUI per-vertex extras present. When set, the
  // opaque material interaction dispatches the slang VGUI evaluator (the
  // SDF text / image / radial PS port) and skips the regular BRDF — see
  // opaque_surface_material_interaction.slangh's VGUI early-out.
  // Mirrored to RtSurface::isVgui (flags0 bit 3) on the C++ side.
  property bool isVgui
  {
    get { return packedFlagGet(data0b.z, 1 << 3); }
    set { data0b.z = newValue ? packedFlagSet(data0b.z, 1 << 3) : packedFlagUnset(data0b.z, 1 << 3); }
  }

  // NV-DXVK: TF2 3D-skybox cloud billboard. Set only when the instance is in
  // the 3D skybox (InstanceCategories::IgnoreAntiCulling) AND the material is
  // a fog-synthesizing premultiplied uber-shader — i.e. the cloud billboards
  // specifically, NOT every premultiplied fog material in the playable
  // world. The opaque material interaction reconstructs the game's fog-blend
  // synthesis for these; geometry_resolver marks their alpha-blend surface
  // unlit. Mirrored to RtSurface::isTf2SkyboxFog (flags0 bit 4) on the C++
  // side.
  property bool isTf2SkyboxFog
  {
    get { return packedFlagGet(data0b.z, 1 << 4); }
    set { data0b.z = newValue ? packedFlagSet(data0b.z, 1 << 4) : packedFlagUnset(data0b.z, 1 << 4); }
  }

  // NV-DXVK [VsColor]: session-stable small id for the draw's vertex shader,
  // living in the 11 spare high bits of flags0 (bits 0..4 are the booleans
  // above). Zero means "unassigned". Mirrored from RtSurface::vsDebugId on the
  // C++ side; DEBUG_VIEW_VERTEX_SHADER_ID turns it into a colour, and the
  // [VsColor] log maps each id back to its 64-bit VS hash.
  property uint16_t vsDebugId
  {
    get { return (uint16_t)(((uint)data0b.z >> 5) & 0x7FFu); }
    set { data0b.z = (uint16_t)(((uint)data0b.z & 0x1Fu) | (((uint)newValue & 0x7FFu) << 5)); }
  }

  property uint16_t hashPacked
  {
    get { return data0b.w; }
    set { data0b.w = newValue; }
  }

  // Lives in data13.z here, as this fork fills data0b.z.
  property bool hasParticleObjectPickingValues
  {
    get { return packedFlagGet(data13.z, 1 << 27); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 27) : packedFlagUnset(data13.z, 1 << 27); }
  }

  property uint positionOffset
  {
    get { return data1.x; }
    set { data1.x = newValue; }
  }

  property uint normalOffset
  {
    get { return data1.y; }
    set { data1.y = newValue; }
  }

  property uint texcoordOffset
  {
    get { return data1.z; }
    set { data1.z = newValue; }
  }

  property uint color0Offset
  {
    get { return data1.w; }
    set { data1.w = newValue; }
  }

  // Note: Position stride between current and previous position buffer
  property uint8_t positionStride
  {
    get { return (uint8_t)(data2.y & 0xFF); }
    set { data2.y = (data2.y & 0xFFFFFF00) | uint32_t(newValue & 0xFF); }
  }

  property uint8_t normalStride
  {
    get { return (uint8_t) (data2.y >> 8) & 0xFF; }
    set { data2.y = (data2.y & 0xFFFF00FF) | (uint32_t(newValue & 0xFF) << 8); }
  }

  property uint8_t texcoordStride
  {
    get { return (uint8_t) (data2.y >> 16) & 0xFF; }
    set { data2.y = (data2.y & 0xFF00FFFF) | (uint32_t(newValue & 0xFF) << 16); }
  }

  property uint8_t color0Stride
  {
    get { return (uint8_t) (data2.y >> 24) & 0xFF; }
    set { data2.y = (data2.y & 0x00FFFFFF) | (uint32_t(newValue & 0xFF) << 24); }
  }

  property uint texcoordBoundsOffset
  {
    get { return data15.x; }
    set { data15.x = newValue; }
  }

  property uint16_t texcoordBoundsBufferIndex
  {
    get { return uint16_t(data15.y); }
    set { data15.y = (data15.y & 0xFFFF0000u) | uint32_t(newValue); }
  }

  // Distance from the camera at which this Titanfall 2 static prop starts to fade out, see isSurfaceClipped. 0 when it does not fade.
  property float fadeDistance
  {
    get { return f16tof32(data15.y >> 16) * 16.0f; }   // stored at a sixteenth: a half float ends at 65504, and ships are seen from further away
  }

  property uint8_t texcoordBoundsStride
  {
    get { return uint8_t(data15.z & 0xFF); }
    set { data15.z = (data15.z & ~0xFFu) | uint32_t(newValue); }
  }

  // Index into the eyes buffer. Only meaningful when isEye.
  property uint eyeDataIndex
  {
    get { return data15.z >> eyeDataIndexShift; }
  }

  property uint firstIndex
  {
    get { return (data2.z & 0xFFFFFF); }
    set { data2.z = (data2.z & 0xFF000000) | (newValue & 0xFFFFFF); }
  }

  property uint8_t indexStride
  {
    get { return (uint8_t) (data2.z >> 24) & 0xFF; }
    set { data2.z = (data2.z & 0x00FFFFFF) | (uint32_t(newValue & 0xFF) << 24); }
  }

  // Sprite sheets

  property uint8_t spriteSheetRows
  {
    get { return uint8_t(data13.x & 0xFF); }
    set { data13.x = (data13.x & ~(0xFF << 0)) | uint32_t(newValue & 0xFF) << 0; }
  }

  property uint8_t spriteSheetCols
  {
    get { return uint8_t((data13.x >> 8) & 0xFF); }
    set { data13.x = (data13.x & ~(0xFF << 8)) | uint32_t(newValue & 0xFF) << 8; }
  }

  property uint8_t spriteSheetFPS
  {
    get { return uint8_t((data13.x >> 16) & 0xFF); }
    set { data13.x = (data13.x & ~(0xFF << 16)) | uint32_t(newValue & 0xFF) << 16; }
  }

  // Legacy pipeline

  property uint8_t alphaTestType
  {
    get { return uint8_t((data2.w >> 3) & alphaTestTypeMask); }
    set { data2.w = (data2.w & ~(alphaTestTypeMask << 3)) | ((newValue & alphaTestTypeMask) << 3); }
  }

  property float16_t alphaTestReferenceValue
  {
    get { return float16_t((uint8_t) ((data2.w >> 6) & 0xFFu)) / float16_t(0xFFu); }
    set
    {
      uint8_t v = uint8_t(float(newValue) * 0xFF);
      data2.w = (data2.w & ~(0xFF << 6)) | (v << 6); 
    }
  }

  property uint8_t blendType
  {
    get { return uint8_t((data2.w >> 14) & surfaceBlendTypeMask); }
    set { data2.w = (data2.w & ~(surfaceBlendTypeMask << 14)) | (uint32_t(newValue & surfaceBlendTypeMask) << 14); }
  }

  property uint8_t textureColorArg1Source
  {
    get { return uint8_t(data13.z & 0x3); }
    set { data13.z = (data13.z & ~0x3) | uint32_t(newValue & 0x3); }
  }

  property uint8_t textureColorArg2Source
  {
    get { return uint8_t((data13.z >> 2) & 0x3); }
    set { data13.z = (data13.z & ~(0x3 << 2)) | (uint32_t(newValue & 0x3) << 2); }
  }

  property uint8_t textureColorOperation
  {
    get { return uint8_t((data13.z >> 4) & 0x7); }
    set { data13.z = (data13.z & ~(0x7 << 4)) | (uint32_t(newValue & 0x7) << 4); }
  }

  property uint8_t textureAlphaArg1Source
  {
    get { return uint8_t((data13.z >> 7) & 0x3); }
    set { data13.z = (data13.z & ~(0x3 << 7)) | (uint32_t(newValue & 0x3) << 7); }
  }

  property uint8_t textureAlphaArg2Source
  {
    get { return uint8_t((data13.z >> 9) & 0x3); }
    set { data13.z = (data13.z & ~(0x3 << 9)) | (uint32_t(newValue & 0x3) << 9); }
  }

  property uint8_t textureAlphaOperation
  {
    get { return uint8_t((data13.z >> 11) & 0x7); }
    set { data13.z = (data13.z & ~(0x7 << 11)) | (uint32_t(newValue & 0x7) << 11); }
  }

  property uint8_t texcoordGenerationMode
  {
    get { return uint8_t((data13.z >> 17) & 0x3); }
    set { data13.z = (data13.z & ~(0x3 << 17)) | (uint32_t(newValue & 0x3) << 17); }
  }

  // NV-DXVK: how to interpret bytes loaded from the texcoord buffer.
  //   0 = Float passthrough (2x f32, the default for sane shaders).
  //   1 = TF2BspUintPacked — VS declares TEXCOORD0/1 as uint and bit-
  //       decodes them. Slangh applies the matching decode after the raw
  //       buffer fetch and before barycentric interpolation. Set on the
  //       CPU side from D3D11CommonShader::GetInputSemanticComponentType
  //       at BLAS-build time.
  property uint8_t texcoordEncoding
  {
    get { return uint8_t((data13.z >> 24) & 0x3); }
    set { data13.z = (data13.z & ~(0x3 << 24)) | (uint32_t(newValue & 0x3) << 24); }
  }

  // Drawn by the game's 3D skybox camera, which has a fog of its own. RtSurface::isSkyCamera.
  property bool isSkyCamera
  {
    get { return packedFlagGet(data13.z, 1 << 26); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 26) : packedFlagUnset(data13.z, 1 << 26); }
  }

  // Blended surface whose back face the game never draws. Set in AccelManager when surfaces are uploaded.
  property bool skipsBackFace
  {
    get { return packedFlagGet(data13.z, 1 << 28); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 28) : packedFlagUnset(data13.z, 1 << 28); }
  }

  property bool isEye
  {
    get { return packedFlagGet(data13.z, 1 << 14); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 14) : packedFlagUnset(data13.z, 1 << 14); }
  }

  property bool isRaytracedRenderTargetScreenSpace
  {
    get { return packedFlagGet(data13.z, 1 << 15); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 15) : packedFlagUnset(data13.z, 1 << 15); }
  }

  // Set on surfaces converted by rtx.enableAlphaBlendDissolve, see calculateAlphaBlendDissolve.
  property uint8_t alphaBlendDissolve
  {
    get { return uint8_t((data13.z >> alphaBlendDissolveShift) & alphaBlendDissolveMask); }
    set { data13.z = (data13.z & ~(alphaBlendDissolveMask << alphaBlendDissolveShift)) | (uint32_t(newValue & alphaBlendDissolveMask) << alphaBlendDissolveShift); }
  }

  // Set on view-model instances, which the view-model perspective correction shrinks around the camera
  // (see cb.viewModelDistanceScale).
  property bool isViewModel
  {
    get { return packedFlagGet(data13.z, 1 << 22); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 22) : packedFlagUnset(data13.z, 1 << 22); }
  }

  // Note: Indicates a blend whose destination factor is one, unlike premultiplied alpha, which shares its emissive blend type.
  property bool isAdditiveBlend
  {
    get { return packedFlagGet(data13.z, 1 << 23); }
    set { data13.z = newValue ? packedFlagSet(data13.z, 1 << 23) : packedFlagUnset(data13.z, 1 << 23); }
  }

  property uint tFactor
  {
    get { return data13.y; }
    set { data13.y = newValue; }
  }

  // Misc

  property vec4 clipPlane
  {
    get { return asfloat(data14); }
    set { data14 = asuint(newValue); }
  }

  property uint8_t decalSortOrder
  {
    get { return uint8_t((data13.x >> 24) & 0xFF); }
    set { data13.x = (data13.x & 0x00FFFFFF) | (uint32_t(newValue & 0xFF) << 24); }
  }

  property uint objectPickingValue
  {
    // A particle batch has no single owner without a primitive index.
    get { return hasParticleObjectPickingValues ? 0 : data2.x; }
    set { data2.x = newValue; }
  }

  // Generated particles use the picking word for their buffer index and triangle count.
  property uint16_t particlePickingBufferIndex
  {
    get { return uint16_t(data2.x); }
  }

  property uint16_t particlePickingPrimitivesPerParticle
  {
    get { return uint16_t(data2.x >> 16); }
  }

  // Index into the surfaceMaterials table.
  property uint surfaceMaterialIndex
  {
    get { return data15.w; }
    set { data15.w = newValue; }
  }

  // NV-DXVK: TF2 worldspace VGUI extras — element index (in float-units) of
  // the first VGUI per-vertex float in the interleaved buffer. Written by
  // RtSurface::writeGPUData into data14.x when isVgui, which aliases
  // clipPlane.x: a VGUI surface has no clip plane. The VGUI evaluator reads
  // (vguiOffset+0..3) as TC1.zw + TC2.xy and (vguiOffset+4..7) as
  // asfloat-packed int4 glyph/style/image indices.
  property uint vguiOffset
  {
    get { return data14.x; }
    set { data14.x = newValue; }
  }

  // NV-DXVK: bindless storage-buffer indices for the 3 VGUI structured
  // buffers. Aliased with texcoordBoundsOffset and texcoordBoundsBufferIndex,
  // so a reader of the texcoord bounds must check isVgui first. data15.x
  // carries (font in low 16 bits, img in high 16 bits); data15.y carries
  // (styles in low 16 bits, reserved high). Used by the slang VGUI
  // evaluator to read glyph metrics, image atlas regions, and style
  // (color/blend) records.
  property uint16_t vguiFontBoundsBufferIndex
  {
    get { return uint16_t(data15.x & 0xFFFFu); }
    set { data15.x = (data15.x & 0xFFFF0000u) | (uint(newValue) & 0xFFFFu); }
  }

  property uint16_t vguiImgBoundsBufferIndex
  {
    get { return uint16_t((data15.x >> 16) & 0xFFFFu); }
    set { data15.x = (data15.x & 0x0000FFFFu) | ((uint(newValue) & 0xFFFFu) << 16); }
  }

  property uint16_t vguiStylesBufferIndex
  {
    get { return uint16_t(data15.y & 0xFFFFu); }
    set { data15.y = (data15.y & 0xFFFF0000u) | (uint(newValue) & 0xFFFFu); }
  }
};

// Note: Minimal version of typical Surface Interaction for transmission across passes.
struct MinimalSurfaceInteraction
{
  vec3 position = 0..xxx;
  // Floating-point error of position representation in object space or world space, whichever is larger.
  // Used for calculating ray offsets.
  float positionError = 0.f;
  // TODO this could just be a `quaternion geometryTBN` 
  vec3 geometryNormal = 0.f;
  vec3 geometryTangent = 0.f;
  vec3 geometryBitangent = 0.f;
  float shadowTerminatorOffset = 0.f;

  // Surfaces created from gbuffer may not be valid (i.e. if this pixel was a ray miss)
  property bool isValid
  {
    get { return all(!isinf(position)); }
  }
};

struct SurfaceInteraction : MinimalSurfaceInteraction
{
  // NV-DXVK [EngineCutoutNormal]: the triangle's own viewer-facing normal, set only when
  // geometryNormal is an authored one that says nothing about the triangle's plane.
  vec3 cutoutFacingNormal = 0.f;
  // Raw AOVs retain the triangle normal before normal bending.
  vec3 triangleNormal = 0.f;

#ifdef GBUFFER_FEATURE_DEBUG_VIEW
#if GBUFFER_FEATURE_DEBUG_VIEW
  vec3 debugInterpolatedVertexNormal = 0.f;
#endif
#endif

  vec3 motion = 0..xxx;
  vec2 textureCoordinates = 0..xx;
  // NV-DXVK: TEXCOORD1 / lightmap UV interpolated to the hit. Only
  // meaningful when the originating surface has hasLightmap set; otherwise
  // it's left at zero and the material code falls back to textureCoordinates.
  vec2 lightmapTextureCoordinates = 0..xx;
  // NV-DXVK: TF2 worldspace VGUI per-vertex extras interpolated to the
  // hit. Only meaningful when the originating surface has isVgui set;
  // populated in surface_interaction.slangh during surfaceInteractionCreate.
  // The VGUI evaluator reads these instead of refetching from the BLAS
  // because opaqueSurfaceMaterialInteractionCreate doesn't carry the
  // RayInteraction (primitiveIndex / barycentrics) needed to redo the
  // fetch+interpolate pass at material time.
  //   vguiSecondaryQuadPos = TEXCOORD1.zw — secondary glyph pos / radial XY
  //   vguiGlyphDims        = TEXCOORD2.xy — glyph dimensions / scale
  //   vguiPackedIndices    = TEXCOORD3.xyzw int4 (asuint of asfloat-packed
  //                          ints from the BLAS storage). Constant across
  //                          a TF2 VGUI quad, so read from vertex 0 only.
  vec2 vguiSecondaryQuadPos = 0..xx;
  vec2 vguiGlyphDims = 0..xx;
  uint4 vguiPackedIndices = uint4(0u, 0u, 0u, 0u);
  // NV-DXVK: screen-space gradient of vguiSecondaryQuadPos (= TC1.zw).
  // Required by the VGUI evaluator's mode-1 box-edge falloff and the
  // mode-2 radial AA, both of which use ddx/ddy of the secondary quad
  // pos in the source PS asm (lines 358-359, 431-462 of FS_9b38c8e2).
  // Populated in surface_interaction.slangh by mapping textureGradientX/Y
  // through the per-triangle linear transform from primary UV deltas to
  // secondary UV deltas (M = B * A^-1).
  vec2 vguiSecondaryQuadPosGradX = 0..xx;
  vec2 vguiSecondaryQuadPosGradY = 0..xx;
  vec4 textureCoordinateBounds = 0..xxxx;
  vec2 textureGradientX = 0..xx;
  vec2 textureGradientY = 0..xx;
  vec3 rawTangent = 0.f;
  vec3 rawBitangent = 0.f;
  float rawTangentScale = 0.f;
  // Populated only for render-target motion, before material/POM tangent adjustments.
  vec3 previousTextureDpDu = 0.f;
  vec3 previousTextureDpDv = 0.f;
  bool previousTextureBasisValid = false;
  vec4 vertexColor = 0.0f;
  float triangleArea = 0.f;
  // NV-DXVK: debug — gradient-pipeline path code, written by
  // computeAnisotropicEllipseAxes. Used by the material code to
  // colorize albedo per path so we can see on screen which pixels take
  // which gradient code path. Values:
  //   0   = perspective math succeeded                 → GREEN
  //   1   = behind near plane (clip.w <= 1)            → ORANGE
  //   2   = sub-pixel screen-space det                 → YELLOW
  //   3   = interpInvW degenerate                      → CYAN
  //   4   = cap fired (>64) → cone-iso fallback        → RED
  //   5   = NaN/Inf                                    → MAGENTA
  //   10  = 1D-degenerate UV fallback (twoUVArea<1e-6) → BLUE
  //   255 = unset (no gradient computed yet)           → no override
#if REMIX_SI_DEBUG_FIELDS
  uint debugPathCode = 255;
  // NV-DXVK [VanishDiag-Shader]: extra diagnostic data captured by
  // computeAnisotropicEllipseAxes so the per-pixel scene_dump CSV can
  // tell us *why* pathCode=1 fired (which vertex / hit point was behind
  // near plane, and at what world position). Populated regardless of
  // success/failure path so we can diff success vs failure pixels.
  float dbgMinClipW = 0.0f;
  float dbgMaxClipW = 0.0f;
  vec3  dbgHitWorld = vec3(0.0f);
#endif
  // Distance along the view ray from the hit to the displaced surface (POM, or simulated water in the primary G-buffer pass).
  // Positive where it lies behind the mesh, 0 without one.
  float pomRayDistance = 0.f;
};

struct GBufferMemoryMinimalSurfaceInteraction
{
  vec4 encodedWorldPositionWorldTriangleTBN;
  float positionError;
};
