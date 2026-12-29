/*
* Copyright (c) 2021-2023, NVIDIA CORPORATION. All rights reserved.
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

#include "rtx_geometry_utils.h"
#include "dxvk_device.h"
#include "rtx_render/rtx_shader_manager.h"

#include <cstdlib>
#include <cstring>
#include <atomic>
#include <unordered_set>

#include <rtx_shaders/gen_tri_list_index_buffer.h>
#include <rtx_shaders/gpu_skinning.h>
#include <rtx_shaders/view_model_correction.h>
#include <rtx_shaders/bake_opacity_micromap.h>
#include <rtx_shaders/decode_and_add_opacity.h>
#include <rtx_shaders/interleave_geometry.h>
#include <rtx_shaders/smooth_normals.h>
#include "dxvk_scoped_annotation.h"

#include "rtx_context.h"
#include "rtx_options.h"

#include "rtx/pass/view_model/view_model_correction_binding_indices.h"
#include "rtx/pass/opacity_micromap/bake_opacity_micromap_binding_indices.h"
#include "rtx/pass/terrain_baking/decode_and_add_opacity_binding_indices.h"
#include "rtx/pass/gpu_skinning_binding_indices.h"
#include "rtx/pass/skinning.h"
#include "rtx/pass/smooth_normals_binding_indices.h"
#include "rtx/pass/smooth_normals.h"
#include "rtx/pass/gen_tri_list_index_buffer.h"
#include "rtx/pass/interleave_geometry_indices.h"
#include "rtx/pass/interleave_geometry.h"

namespace dxvk {
  // NV-DXVK: bumped to cover the full per-vertex output the interleaver can
  // emit:
  //   3 position
  // + 3 normal
  // + 2 texcoord (TC0 / primary glyph quad pos for VGUI)
  // + 2 lightmap UV (TC1 — when canPlumbLightmapUv())
  // + 1 color0
  // + 8 VGUI extras (TC1.zw secondaryQuadPos + TC2.xy glyphDims +
  //                  TC3 4×decoded indices, when vguiLayoutEnable)
  // + 2 texcoord bounds
  // = 21 floats.
  static constexpr uint32_t kMaxInterleavedComponents = 3 + 3 + 2 + 2 + 1 + 8 + 2;

  // Defined within an unnamed namespace to ensure unique definition across binary
  namespace {
    class GenTriListIndicesShader : public ManagedShader {
      SHADER_SOURCE(GenTriListIndicesShader, VK_SHADER_STAGE_COMPUTE_BIT, gen_tri_list_index_buffer)

      PUSH_CONSTANTS(GenTriListArgs)

      BEGIN_PARAMETER()
        RW_STRUCTURED_BUFFER(GEN_TRILIST_BINDING_OUTPUT)
        STRUCTURED_BUFFER(GEN_TRILIST_BINDING_INPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(GenTriListIndicesShader);

    class SkinningShader : public ManagedShader {
      SHADER_SOURCE(SkinningShader, VK_SHADER_STAGE_COMPUTE_BIT, gpu_skinning)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(BINDING_SKINNING_CONSTANTS)
        RW_STRUCTURED_BUFFER(BINDING_POSITION_OUTPUT)
        STRUCTURED_BUFFER(BINDING_POSITION_INPUT)
        STRUCTURED_BUFFER(BINDING_BLEND_WEIGHT_INPUT)
        STRUCTURED_BUFFER(BINDING_BLEND_INDICES_INPUT)
        RW_STRUCTURED_BUFFER(BINDING_NORMAL_OUTPUT)
        STRUCTURED_BUFFER(BINDING_NORMAL_INPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(SkinningShader);

    class ViewModelCorrectionShader : public ManagedShader {
      SHADER_SOURCE(ViewModelCorrectionShader, VK_SHADER_STAGE_COMPUTE_BIT, view_model_correction)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(BINDING_VMC_CONSTANTS)
        RW_STRUCTURED_BUFFER(BINDING_VMC_POSITION_INPUT_OUTPUT)
        RW_STRUCTURED_BUFFER(BINDING_VMC_NORMAL_INPUT_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(ViewModelCorrectionShader);

    class BakeOpacityMicromapShader : public ManagedShader {
      SHADER_SOURCE(BakeOpacityMicromapShader, VK_SHADER_STAGE_COMPUTE_BIT, bake_opacity_micromap)
      
      BINDLESS_ENABLED()

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(BINDING_BAKE_OPACITY_MICROMAP_TEXCOORD_INPUT) 
        SAMPLER2D(BINDING_BAKE_OPACITY_MICROMAP_OPACITY_INPUT)
        SAMPLER2D(BINDING_BAKE_OPACITY_MICROMAP_SECONDARY_OPACITY_INPUT)
        STRUCTURED_BUFFER(BINDING_BAKE_OPACITY_MICROMAP_BINDING_SURFACE_DATA_INPUT)
        CONSTANT_BUFFER(BINDING_BAKE_OPACITY_MICROMAP_CONSTANTS)
        RW_STRUCTURED_BUFFER(BINDING_BAKE_OPACITY_MICROMAP_ARRAY_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(BakeOpacityMicromapShader);

    class DecodeAndAddOpacityShader : public ManagedShader {
      SHADER_SOURCE(DecodeAndAddOpacityShader, VK_SHADER_STAGE_COMPUTE_BIT, decode_and_add_opacity)

      PUSH_CONSTANTS(DecodeAndAddOpacityArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(DECODE_AND_ADD_OPACITY_BINDING_TEXTURE_INPUT)
        TEXTURE2D(DECODE_AND_ADD_OPACITY_BINDING_ALBEDO_OPACITY_TEXTURE_INPUT)
        RW_TEXTURE2D(DECODE_AND_ADD_OPACITY_BINDING_TEXTURE_OUTPUT)
        SAMPLER(DECODE_AND_ADD_OPACITY_BINDING_LINEAR_SAMPLER)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(DecodeAndAddOpacityShader);

    class InterleaveGeometryShader : public ManagedShader {
      SHADER_SOURCE(InterleaveGeometryShader, VK_SHADER_STAGE_COMPUTE_BIT, interleave_geometry)

      PUSH_CONSTANTS(InterleaveGeometryArgs)

      BEGIN_PARAMETER()
      RW_STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_OUTPUT)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_POSITION_INPUT)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_NORMAL_INPUT)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD_INPUT)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_COLOR0_INPUT)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_BONE_MATRIX)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_BONE_INDEX)
      // NV-DXVK: BONE_WEIGHT was missing from the layout — the shader
      // declares srcBoneWeight at INTERLEAVE_GEOMETRY_BINDING_BONE_WEIGHT
      // but the pipeline had no matching descriptor slot, producing a
      // Vulkan "binding 4294967295 ... invalid" error at dispatch time
      // (srcBoneWeight's binding was UINT32_MAX because DXVK couldn't
      // find a layout entry for it). Left unfixed, this was the root
      // GPU-hang trigger observed with Aftermath crash dumps when extra
      // CS work (e.g. HUD-compositor blits) interacted with it.
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_BONE_WEIGHT)
      // NV-DXVK: TEXCOORD1 / lightmap UV input.
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD1_INPUT)
      // NV-DXVK: TF2 worldspace VGUI int4 stream (TEXCOORD3 per the D3D11
      // input layout). Bound only when args.flags &
      // INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE; placeholder buffer
      // otherwise, same pattern as TEXCOORD1.
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_VGUI_TEXCOORD3)
      // NV-DXVK: TF2 VGUI glyph dims (TEXCOORD2). Bound when VGUI flag set;
      // placeholder otherwise.
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_VGUI_GLYPH_DIMS)
      // NV-DXVK: per-instance bone-base buffer (COLOR1/I). GPU-side base read.
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_BONE_BASE)
      STRUCTURED_BUFFER(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD_BOUNDS_INPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(InterleaveGeometryShader);


    class SmoothNormalsShader : public ManagedShader {
      SHADER_SOURCE(SmoothNormalsShader, VK_SHADER_STAGE_COMPUTE_BIT, smooth_normals)

      PUSH_CONSTANTS(SmoothNormalsArgs)

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(SMOOTH_NORMALS_BINDING_POSITION_RO)
        RW_STRUCTURED_BUFFER(SMOOTH_NORMALS_BINDING_NORMAL_RW)
        STRUCTURED_BUFFER(SMOOTH_NORMALS_BINDING_INDEX_INPUT)
        RW_STRUCTURED_BUFFER(SMOOTH_NORMALS_BINDING_HASH_TABLE)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(SmoothNormalsShader);

    float calcUVTileSizeSqr(const Matrix4& objectToWorld, const uint8_t* pVertex, size_t vertexStride, const uint8_t* pTexcoord, size_t texcoordStride, uint32_t vertex1, uint32_t vertex2, uint32_t vertex3) {
      const Vector4 p1 = objectToWorld * Vector4(*reinterpret_cast<const Vector3* const>(pVertex + vertexStride * vertex1), 1.f);
      const Vector4 p2 = objectToWorld * Vector4(*reinterpret_cast<const Vector3* const>(pVertex + vertexStride * vertex2), 1.f);
      const Vector4 p3 = objectToWorld * Vector4(*reinterpret_cast<const Vector3* const>(pVertex + vertexStride * vertex3), 1.f);

      const Vector2& t1 = *reinterpret_cast<const Vector2* const>(pTexcoord + texcoordStride * vertex1);
      const Vector2& t2 = *reinterpret_cast<const Vector2* const>(pTexcoord + texcoordStride * vertex2);
      const Vector2& t3 = *reinterpret_cast<const Vector2* const>(pTexcoord + texcoordStride * vertex3);
      // UV tile size (squared)
      float len1Sqr = p1 != p2 ? lengthSqr(p1 - p2) / lengthSqr(t1 - t2) : 0.f;
      float len2Sqr = p1 != p3 ? lengthSqr(p1 - p3) / lengthSqr(t1 - t3) : 0.f;
      float len3Sqr = p2 != p3 ? lengthSqr(p2 - p3) / lengthSqr(t2 - t3) : 0.f;

      return std::max(len1Sqr, std::max(len2Sqr, len3Sqr));
    }


    float calcMaxUvTileSizeSqrIndexed(uint32_t indexCount, const Matrix4& objectToWorld, const uint8_t* pVertex, size_t vertexStride, const uint8_t* pTexcoord, size_t texcoordStride, const void* pIndexData, size_t indexStride) {
      float result = 0.f;
      if (indexStride == 2) {
        // 16 bit indices
        const uint16_t* pIndex = static_cast<const uint16_t*>(pIndexData);
        for (uint32_t i = 0; i < indexCount; i += 3) {
          uint32_t vertex1 = pIndex[i];
          uint32_t vertex2 = pIndex[i+1];
          uint32_t vertex3 = pIndex[i+2];

          result = std::max(result, calcUVTileSizeSqr(objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, vertex1, vertex2, vertex3));
        }
      } else if (indexStride == 4) {
        // 32 bit indices
        const uint32_t* pIndex = static_cast<const uint32_t*>(pIndexData);
        for (uint32_t i = 0; i + 2 < indexCount; i += 3) {
          uint32_t vertex1 = pIndex[i];
          uint32_t vertex2 = pIndex[i+1];
          uint32_t vertex3 = pIndex[i+2];

          result = std::max(result, calcUVTileSizeSqr(objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, vertex1, vertex2, vertex3));
        }
      } else {
        ONCE(Logger::err("calcMaxUvTileSizeSqrIndexed: invalid index stride"));
      }
      return result;
    }

    float calcMaxUvTileSizeSqrTriangles(uint32_t vertexCount, const Matrix4& objectToWorld, const uint8_t* pVertex, size_t vertexStride, const uint8_t* pTexcoord, size_t texcoordStride) {
      float result = 0.f;
      for (uint32_t i = 0; i < vertexCount; i += 3) {
        uint32_t vertex1 = i;
        uint32_t vertex2 = i+1;
        uint32_t vertex3 = i+2;

        result = std::max(result, calcUVTileSizeSqr(objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, vertex1, vertex2, vertex3));
      }
      return result;
    }

    float calcMaxUvTileSizeSqrTriangleStrip(uint32_t vertexCount, const Matrix4& objectToWorld, const uint8_t* pVertex, size_t vertexStride, const uint8_t* pTexcoord, size_t texcoordStride) {
      float result = 0.f;
      for (uint32_t i = 0; i + 2 < vertexCount; ++i) {
        uint32_t vertex1 = i;
        uint32_t vertex2 = i+1;
        uint32_t vertex3 = i+2;

        result = std::max(result, calcUVTileSizeSqr(objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, vertex1, vertex2, vertex3));
      }
      return result;
    }

    float calcMaxUvTileSizeSqrTriangleFan(uint32_t vertexCount, const Matrix4& objectToWorld, const uint8_t* pVertex, size_t vertexStride, const uint8_t* pTexcoord, size_t texcoordStride) {
      float result = 0.f;
      uint32_t vertex1 = 0;
      for (uint32_t i = 1; i + 1 < vertexCount; ++i) {
        uint32_t vertex2 = i+1;
        uint32_t vertex3 = i+2;

        result = std::max(result, calcUVTileSizeSqr(objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, vertex1, vertex2, vertex3));
      }
      return result;
    }
  }

  RtxGeometryUtils::RtxGeometryUtils(DxvkDevice* device) : CommonDeviceObject(device) {
    m_pCbData = std::make_unique<RtxStagingDataAlloc>(
      device,
      "RtxStagingDataAlloc: Geometry Utils CB",
      (VkMemoryPropertyFlagBits) (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT),
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

    m_pSmoothNormalsHashData = std::make_unique<RtxStagingDataAlloc>(
      device,
      "RtxStagingDataAlloc: Smooth Normals Hash Table",
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      (VkBufferUsageFlags) (VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT),
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);

    m_skinningContext = device->createContext();
  }

  RtxGeometryUtils::~RtxGeometryUtils() { }

  void RtxGeometryUtils::onDestroy() {
    m_pCbData = nullptr;
    m_pSmoothNormalsHashData = nullptr;
    m_skinningContext = nullptr;
  }

  void RtxGeometryUtils::dispatchSkinning(const DrawCallState& drawCallState,
                                          const RaytraceGeometry& geo) {
    const Rc<DxvkContext>& ctx = m_skinningContext;
    // Create command list for the initial skinning dispatch (e.g. The first frame we get skinning mesh draw calls)
    if (ctx->getCommandList() == nullptr) {
      ctx->beginRecording(ctx->getDevice()->createCommandList());
    }

    ScopedGpuProfileZone(ctx, "performSkinning");

    const auto normalVertexFormat = drawCallState.getGeometryData().normalBuffer.vertexFormat();

    SkinningArgs params {};

    // Note: VK_FORMAT_R32_UINT assumed to be 32 bit spherical octahedral normals.
    assert(normalVertexFormat == VK_FORMAT_R32G32B32_SFLOAT || normalVertexFormat == VK_FORMAT_R32G32B32A32_SFLOAT || normalVertexFormat == VK_FORMAT_R32_UINT);
    if (!drawCallState.getGeometryData().blendWeightBuffer.defined()) {
      ONCE(Logger::err(str::format(
        "[UpstreamGuard.Skinning] Skipping skinning draw with no blend-weight buffer: vertices=",
        drawCallState.getGeometryData().vertexCount, " bones=", drawCallState.getSkinningState().numBones,
        " bonesPerVertex=", drawCallState.getGeometryData().numBonesPerVertex,
        ". Inspect the source mesh/vertex declaration.")));
      return;
    }

    // NV-DXVK [SkinPalProbe]: this memcpy trusts numBones, but the CPU palette
    // is only materialised for the consumers that need it now. If this path
    // runs with a shorter/empty palette it copies garbage bones straight into
    // the skinning constants — which would look exactly like broken triangles.
    // Log loudly and copy only what actually exists rather than reading OOB.
    {
      const auto& skin = drawCallState.getSkinningState();
      const size_t haveBones = skin.pBoneMatrices.size();
      if (haveBones < skin.numBones) {
        ONCE(Logger::err(str::format(
          "[SkinPalProbe] dispatchSkinning ran with an UNDERSIZED bone palette:",
          " numBones=", skin.numBones, " paletteSize=", haveBones,
          " normalFmt=", uint32_t(normalVertexFormat),
          " numBonesPerVertex=", skin.numBonesPerVertex,
          " — the legacy skinning path IS live for this draw; the palette must"
          " be materialised for it (see needPalette in d3d11_rtx.cpp)")));
      }
      const size_t copyBones = std::min<size_t>(haveBones, skin.numBones);
      if (copyBones > 0) {
        memcpy(&params.bones[0], &skin.pBoneMatrices[0], sizeof(Matrix4) * copyBones);
      }
    }

    params.dstPositionStride = geo.positionBuffer.stride();
    params.dstPositionOffset = geo.positionBuffer.offsetFromSlice();
    params.dstNormalStride = geo.normalBuffer.stride();
    params.dstNormalOffset = geo.normalBuffer.offsetFromSlice();
    
    params.srcPositionStride = drawCallState.getGeometryData().positionBuffer.stride();
    params.srcPositionOffset = drawCallState.getGeometryData().positionBuffer.offsetFromSlice();
    params.srcNormalStride = drawCallState.getGeometryData().normalBuffer.stride();
    params.srcNormalOffset = drawCallState.getGeometryData().normalBuffer.offsetFromSlice();

    params.blendWeightStride = drawCallState.getGeometryData().blendWeightBuffer.stride();
    params.blendWeightOffset = drawCallState.getGeometryData().blendWeightBuffer.offsetFromSlice();
    params.blendIndicesStride = drawCallState.getGeometryData().blendIndicesBuffer.stride();
    params.blendIndicesOffset = drawCallState.getGeometryData().blendIndicesBuffer.offsetFromSlice();

    params.numVertices = geo.vertexCount;
    params.useIndices = drawCallState.getGeometryData().blendIndicesBuffer.defined() ? 1 : 0;
    params.numBones = drawCallState.getGeometryData().numBonesPerVertex;
    params.useOctahedralNormals = normalVertexFormat == VK_FORMAT_R32_UINT ? 1 : 0;

    // If we don't have a mappable vertex buffer then we need to do this on the GPU
    bool mustUseGPU = drawCallState.getGeometryData().positionBuffer.mapPtr() == nullptr;

    // At some point, its more efficient to do these calculations on the GPU, this limit is somewhat arbitrary however, and might require better tuning...
    const uint32_t kNumVerticesToProcessOnCPU = 256;

    // The early return above guarantees blendWeightBuffer is defined.
    // blendIndicesBuffer is optional, so it still needs its own check.
    const bool pendingGpuWrite = drawCallState.getGeometryData().positionBuffer.isPendingGpuWrite() ||
                                 drawCallState.getGeometryData().normalBuffer.isPendingGpuWrite() ||
                                 drawCallState.getGeometryData().blendWeightBuffer.isPendingGpuWrite() ||
                                 (drawCallState.getGeometryData().blendIndicesBuffer.defined() && drawCallState.getGeometryData().blendIndicesBuffer.isPendingGpuWrite());

    const bool useCPU = params.numVertices <= kNumVerticesToProcessOnCPU && !pendingGpuWrite && !mustUseGPU;

    if (!useCPU) {
      // Setting alignment to device limit minUniformBufferOffsetAlignment because the offset value should be its multiple.
      // See https://vulkan.lunarg.com/doc/view/1.2.189.2/windows/1.2-extensions/vkspec.html#VUID-VkWriteDescriptorSet-descriptorType-00327
      const auto& devInfo = ctx->getDevice()->properties().core.properties;
      VkDeviceSize alignment = devInfo.limits.minUniformBufferOffsetAlignment;

      DxvkBufferSlice cb = m_pCbData->alloc(alignment, sizeof(SkinningArgs));
      memcpy(cb.mapPtr(0), &params, sizeof(SkinningArgs));
      ctx->getCommandList()->trackResource<DxvkAccess::Write>(cb.buffer());

      ctx->bindResourceBuffer(BINDING_SKINNING_CONSTANTS, cb);
      ctx->bindResourceBuffer(BINDING_POSITION_OUTPUT, geo.positionBuffer);
      ctx->bindResourceBuffer(BINDING_POSITION_INPUT, drawCallState.getGeometryData().positionBuffer);
      ctx->bindResourceBuffer(BINDING_NORMAL_OUTPUT, geo.normalBuffer);
      ctx->bindResourceBuffer(BINDING_NORMAL_INPUT, drawCallState.getGeometryData().normalBuffer);
      ctx->bindResourceBuffer(BINDING_BLEND_WEIGHT_INPUT, drawCallState.getGeometryData().blendWeightBuffer);

      if (drawCallState.getGeometryData().blendIndicesBuffer.defined())
        ctx->bindResourceBuffer(BINDING_BLEND_INDICES_INPUT, drawCallState.getGeometryData().blendIndicesBuffer);

      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, SkinningShader::getShader());

      const VkExtent3D workgroups = util::computeBlockCount(VkExtent3D { params.numVertices, 1, 1 }, VkExtent3D { 128, 1, 1 });
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
      ctx->getCommandList()->trackResource<DxvkAccess::Read>(cb.buffer());

      // Bind empty resources to these bind points so device mem can be freed
      ctx->bindResourceBuffer(BINDING_POSITION_INPUT, {});
      ctx->bindResourceBuffer(BINDING_NORMAL_INPUT, {});
      ctx->bindResourceBuffer(BINDING_BLEND_WEIGHT_INPUT, {});
      ctx->bindResourceBuffer(BINDING_BLEND_INDICES_INPUT, {});
    } else {
      const float* srcPosition = reinterpret_cast<float*>(drawCallState.getGeometryData().positionBuffer.mapPtr(0));
      const float* srcNormal = reinterpret_cast<float*>(drawCallState.getGeometryData().normalBuffer.mapPtr(0));
      const float* srcBlendWeight = reinterpret_cast<float*>(drawCallState.getGeometryData().blendWeightBuffer.mapPtr(0));
      const uint8_t* srcBlendIndices = reinterpret_cast<uint8_t*>(drawCallState.getGeometryData().blendIndicesBuffer.mapPtr(0));

      // For CPU we are going to update a single entry at a time...
      params.dstPositionStride = 0;
      params.dstPositionOffset = 0;
      params.dstNormalStride = 0;
      params.dstNormalOffset = 0;

      float dstPosition[3];
      float dstNormal[3];

      for (uint32_t idx = 0; idx < params.numVertices; idx++) {
        skinning(idx, &dstPosition[0], &dstNormal[0], srcPosition, srcBlendWeight, srcBlendIndices, srcNormal, params);

        ctx->writeToBuffer(geo.positionBuffer.buffer(), geo.positionBuffer.offsetFromSlice() + idx * geo.positionBuffer.stride(), sizeof(dstPosition), &dstPosition[0]);
        const size_t normalSize = params.useOctahedralNormals ? sizeof(dstNormal[0]) : sizeof(dstNormal);
        ctx->writeToBuffer(geo.normalBuffer.buffer(), geo.normalBuffer.offsetFromSlice() + idx * geo.normalBuffer.stride(), normalSize, &dstNormal[0]);
      }
    }
    ++m_skinningCommands;
  }


  void RtxGeometryUtils::dispatchViewModelCorrection(
    Rc<DxvkContext> ctx,
    const RaytraceGeometry& geo,
    const Matrix4& positionTransform) const {

    // Fill out the arguments
    ViewModelCorrectionArgs args {};
    args.positionTransform = positionTransform;
    args.vectorTransform = transpose(inverse(positionTransform));
    args.positionStride = geo.positionBuffer.stride();
    args.positionOffset = geo.positionBuffer.offsetFromSlice();
    args.normalStride = geo.normalBuffer.defined() ? geo.normalBuffer.stride() : 0;
    args.normalOffset = geo.normalBuffer.defined() ? geo.normalBuffer.offsetFromSlice() : 0;
    args.numVertices = geo.vertexCount;

    // Upload the arguments into a buffer slice
    const auto& devInfo = ctx->getDevice()->properties().core.properties;
    VkDeviceSize alignment = devInfo.limits.minUniformBufferOffsetAlignment;

    DxvkBufferSlice cb = m_pCbData->alloc(alignment, sizeof(ViewModelCorrectionArgs));
    memcpy(cb.mapPtr(0), &args, sizeof(ViewModelCorrectionArgs));
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(cb.buffer());

    // Bind other resources
    ctx->bindResourceBuffer(BINDING_VMC_CONSTANTS, cb);
    ctx->bindResourceBuffer(BINDING_VMC_POSITION_INPUT_OUTPUT, geo.positionBuffer);
    ctx->bindResourceBuffer(BINDING_VMC_NORMAL_INPUT_OUTPUT, geo.normalBuffer.defined() ? geo.normalBuffer : geo.positionBuffer);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, ViewModelCorrectionShader::getShader());

    // Run the shader
    const VkExtent3D workgroups = util::computeBlockCount(VkExtent3D { args.numVertices, 1, 1 }, VkExtent3D { 128, 1, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);

    // Make sure the geom buffers are tracked for liveness
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(geo.positionBuffer.buffer());
    if (geo.normalBuffer.defined())
      ctx->getCommandList()->trackResource<DxvkAccess::Write>(geo.normalBuffer.buffer());
  }

  // NV-DXVK [ZigVB]: GROUND-TRUTH readback of a viewmodel geometry's final
  // vertices (geo.positionBuffer = exactly what the ray tracer consumes). A
  // fixed gun vertex is view-local, so while walking it should sit at a
  // near-constant position every frame. If it sawtooths horizontally the
  // zig-zag is in the bones/skinning (v); if smooth it is the placement.
  // blasUpdated tells us if the BLAS was rebuilt this frame — if the gun
  // geometry is cached/stale most frames then jumps, that alone explains
  // "jerks while moving, freezes when stopped". 1-frame-delayed via a 2-slot
  // host-visible ring (no GPU stall). Pattern from rtx_accel_manager probe-E.
  void RtxGeometryUtils::debugReadbackViewModelVerts(
    Rc<DxvkContext> ctx,
    const RaytraceGeometry& geo,
    uint32_t blasUpdated,
    const Matrix4& instanceObjectToWorld,
    const Matrix4& mainWorldToView,
    const Matrix4& mainViewToProjection) const {
    if (!geo.positionBuffer.defined() || geo.vertexCount == 0)
      return;

    const uint32_t fid = ctx->getDevice()->getCurrentFrameId();
    static uint32_t s_zvbLastFid = UINT32_MAX;
    if (fid == s_zvbLastFid)
      return; // first viewmodel of the frame only
    s_zvbLastFid = fid;

    static constexpr uint32_t kRing  = 2;
    static constexpr uint32_t kVerts = 4;
    static constexpr uint32_t kMaxBytes = kVerts * 64; // 64B stride upper bound
    static Rc<DxvkBuffer> s_zvb[kRing];
    static bool     s_zvbValid[kRing]  = { false, false };
    static uint32_t s_zvbStride[kRing] = { 0, 0 };
    static uint32_t s_zvbCount = 0;
    // [ZigNDC] frame-aligned render-chain matrices captured at copy time, so the
    // 1-frame-delayed vertex readback is projected with ITS OWN frame's transforms.
    static Matrix4 s_zvbXform[kRing];
    static Matrix4 s_zvbW2v[kRing];
    static Matrix4 s_zvbP2v[kRing];
    // [ZigVB] camMain eye captured at COPY time, so the delayed readback compares
    // verts to the camera from THEIR OWN frame (removes the stale-vs-live artifact).
    static Vector3 s_zvbCamEye[kRing];

    const uint32_t stride    = geo.positionBuffer.stride();
    const uint32_t copyVerts = std::min<uint32_t>(kVerts, geo.vertexCount);
    const uint32_t copyBytes = copyVerts * stride;
    const uint32_t w = s_zvbCount % kRing;
    const uint32_t r = (s_zvbCount + 1) % kRing;

    for (uint32_t i = 0; i < kRing; ++i) {
      if (s_zvb[i].ptr() == nullptr) {
        DxvkBufferCreateInfo info;
        info.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
        info.access = VK_ACCESS_TRANSFER_WRITE_BIT;
        info.size   = kMaxBytes;
        s_zvb[i] = ctx->getDevice()->createBuffer(
          info,
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
          DxvkMemoryStats::Category::RTXBuffer,
          "ZigVB viewmodel position readback");
      }
    }

    // Read the previous frame's slot (its copy has completed by now).
    if (s_zvbValid[r] && s_zvbStride[r] > 0) {
      const uint8_t* d = reinterpret_cast<const uint8_t*>(s_zvb[r]->mapPtr(0));
      if (d != nullptr) {
        float x0, y0, z0; memcpy(&x0, d + 0, 4); memcpy(&y0, d + 4, 4); memcpy(&z0, d + 8, 4);
        const uint8_t* p1 = d + s_zvbStride[r];
        float x1, y1, z1; memcpy(&x1, p1 + 0, 4); memcpy(&y1, p1 + 4, 4); memcpy(&z1, p1 + 8, 4);
        // Camera-manager Main world position THIS frame. If (gun_vert - camMain)
        // is a constant offset, the gun is glued to Main (placement fine →
        // divergence is render-side); if it sawtooths, the gun is placed by a
        // different camera than Main.
        // [ZigVB] FRAME-ALIGNED: v0 is the previous slot (frame r's copy), so
        // compare it to frame r's camera (captured at copy time), NOT the live
        // camera. The old code compared stale verts to the current camera, which
        // manufactured a 1-frame sawtooth equal to the camera's per-frame step.
        // After this, any remaining sawtooth in dY is a REAL geometric jump of the
        // gun relative to its own frame's camera.
        const float camX = s_zvbCamEye[r].x, camY = s_zvbCamEye[r].y, camZ = s_zvbCamEye[r].z;
        Logger::info(str::format(
          "[ZigVB] f=", fid, " blasUpd=", blasUpdated, " stride=", s_zvbStride[r],
          " v0=(", x0, ",", y0, ",", z0, ")",
          " camMain=(", camX, ",", camY, ",", camZ, ")",
          " dY=", (y0 - camY)));

        // [ZigNDC] THE TRUE ON-SCREEN POSITION. Push the readback vertex v0
        // through the EXACT chain the ray tracer/raster uses, with the matrices
        // captured the SAME frame v0 was copied (frame-aligned ring):
        //   world = instanceObjectToWorld * v0
        //   view  = mainWorldToView * world
        //   clip  = mainViewToProjection * view ; ndc = clip.xyz / clip.w
        // If ndc.x/ndc.y sawtooth during smooth motion, THAT is the visible
        // zig-zag, quantified on screen. A correct fix makes ndc constant.
        // (v0 is read as a column position [x,y,z,1]; our Matrix4 is row-stored
        // with translation in row [3], so we apply m as: out_j = sum_i v_i*m[i][j].)
        auto mul = [](const Matrix4& m, const float v[4], float out[4]) {
          for (int j = 0; j < 4; ++j)
            out[j] = v[0]*m[0][j] + v[1]*m[1][j] + v[2]*m[2][j] + v[3]*m[3][j];
        };
        // GROUND TRUTH: v0 - camMain = (0,0,-60) constant -> v0 IS the gun's
        // world position (~60u in front of the eye), placed with an IDENTITY
        // transform. So measure glued-ness DIRECTLY: project v0-as-world through
        // the Main camera. viewDirect should be CONSTANT (gun glued) if the bug
        // is gone, and SAWTOOTH if it's zig-zagging. (The earlier instance-xform
        // application threw it 14000u away -> that transform doesn't place the gun.)
        const float v0h[4] = { x0, y0, z0, 1.0f };
        // Two interpretations, since geometry space differs per instance:
        //  vdir   = mainW2V * v0            (correct if v0 is WORLD-baked, e.g. the
        //                                    3-vtx viewmodel decoy)
        //  vwo2w  = mainW2V * (o2w * v0)     (correct if v0 is LOCAL/object space,
        //                                    e.g. the Main gun instance)
        // Whichever yields a small, glued (constant) value is the gun's true
        // on-screen position; if THAT sawtooths, that's the zig-zag.
        float vdir[4], wpos[4], vwo2w[4];
        mul(s_zvbW2v[r], v0h, vdir);
        mul(s_zvbXform[r], v0h, wpos);
        mul(s_zvbW2v[r], wpos, vwo2w);
        const Matrix4& X = s_zvbXform[r];
        Logger::info(str::format(
          "[ZigNDC] f=", fid,
          " viewDirect=(", vdir[0], ",", vdir[1], ",", vdir[2], ")",
          " viewO2W=(", vwo2w[0], ",", vwo2w[1], ",", vwo2w[2], ")",
          " world=(", wpos[0], ",", wpos[1], ",", wpos[2], ")",
          " o2wT=(", X[3][0], ",", X[3][1], ",", X[3][2], ")"));
      }
      s_zvbValid[r] = false;
    }

    // Copy this frame's verts into the write slot.
    if (copyBytes > 0 && copyBytes <= kMaxBytes) {
      const VkDeviceSize srcOff = geo.positionBuffer.offsetFromSlice();
      if (srcOff + copyBytes <= geo.positionBuffer.buffer()->info().size) {
        // The skinning/correction compute pass wrote these; barrier write→read.
        ctx->emitMemoryBarrier(0,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        ctx->copyBuffer(s_zvb[w], 0, geo.positionBuffer.buffer(), srcOff, copyBytes);
        s_zvbValid[w]  = true;
        s_zvbStride[w] = stride;
        // Capture the render-chain matrices for THIS frame so next-frame readback
        // of these verts projects with their own frame's transforms ([ZigNDC]).
        s_zvbXform[w] = instanceObjectToWorld;
        s_zvbW2v[w]   = mainWorldToView;
        s_zvbP2v[w]   = mainViewToProjection;
        {
          const auto& mcCopy =
            ctx->getCommonObjects()->getSceneManager().getCameraManager().getCamera(CameraType::Main);
          const Matrix4 v2wCopy = mcCopy.getViewToWorld(false);
          s_zvbCamEye[w] = Vector3(v2wCopy[3][0], v2wCopy[3][1], v2wCopy[3][2]);
        }
      }
    }
    ++s_zvbCount;
  }

  // Calculates number of uTriangles to bake considering their triangle specific cost and an available budget.
  // Expects a bakeState with non-zero remaining micro triangles to be baked.
  // Returns values 1 or greater
  uint32_t RtxGeometryUtils::calculateNumMicroTrianglesToBake(
    const BakeOpacityMicromapState& bakeState,
    const BakeOpacityMicromapDesc& desc,
    // Alignment to which budget can be extended to if there are any remaining uTriangles to be baked in the last considered triangle
    const uint32_t allowedNumMicroTriangleAlignment,
    const float bakingWeightScale,
    // This budget is decreased by budget used up by the returned number of micro triangles to bake.
    // Expects a value 1 or greater
    uint32_t& availableBakingBudget) {

    uint32_t numMicroTrianglesToBake = 0;
    const uint32_t startTriangleIndex = bakeState.numMicroTrianglesBaked / desc.numMicroTrianglesPerTriangle;

    // Add uTriangles to bake from the remaining triangles in the geometry or until the baking budget limit is hit
    for (uint32_t triangleIndex = startTriangleIndex; triangleIndex < desc.numTriangles; triangleIndex++) {

      // Find number of uTriangles to bake for this triangle
      uint32_t numActiveMicroTriangles = desc.numMicroTrianglesPerTriangle;
      if (triangleIndex == startTriangleIndex && bakeState.numMicroTrianglesBaked > 0) {
        // Subtract previously baked uTriangles for this triangle
        numActiveMicroTriangles -= bakeState.numMicroTrianglesBaked 
                                 - startTriangleIndex * desc.numMicroTrianglesPerTriangle;
      }

      // Note: using floats below will result in some imprecisions, but the error should not 
      // make noticeable difference in the big picture and the floats are floor/ceil-ed such 
      // so as to not overshoot the budget

      // Calculate baking cost of a uTriangle for this triangle
      const float microTriangleCost = bakingWeightScale * 
        (1 +
         desc.numTexelsPerMicrotriangle[desc.triangleOffset + triangleIndex] * desc.costPerTexelTapPerMicroTriangleBudget);

      // Calculate baking cost of this triangle (i.e. including all of its remaining uTriangles that still need to be baked).
      // Note: take a ceil to overestimate rather than underestimate the cost
      const uint32_t weightedTriangleCost =
        static_cast<uint32_t>(
          std::min(
            ceil(numActiveMicroTriangles * microTriangleCost),
            static_cast<float>(UINT32_MAX)));

      // We have enough budget to bake uTriangles for (the rest of) the triangle
      if (weightedTriangleCost <= availableBakingBudget) {
        availableBakingBudget -= weightedTriangleCost;
        numMicroTrianglesToBake += numActiveMicroTriangles;
        continue;

      } else { // Not enough budget to bake all the uTriangles
        // Calculate how many uTriangles fit into the budget considering the alignment
        // Note: take a floor to underestimate number of uTriangles that fit
        const uint32_t maxNumMicroTrianglesWithinBakingBudgetAligned = 
          // Ensure aligning of values 1 or higher since 0 aligns with all values and thus would align to 0 which is undesired
          // as the current function's returned value is expected to be non 0
          align_safe(std::max(1u, static_cast<uint32_t>(floor(availableBakingBudget / microTriangleCost))), 
                     allowedNumMicroTriangleAlignment, 
                     UINT32_MAX);

        numMicroTrianglesToBake += std::min(numActiveMicroTriangles, maxNumMicroTrianglesWithinBakingBudgetAligned);

        // Simply nullify the budget, since it is too small for any other baking dispatch to be efficient
        availableBakingBudget = 0;

        break;
      }
    }

    return numMicroTrianglesToBake;
  }

  void RtxGeometryUtils::dispatchBakeOpacityMicromap(
    Rc<DxvkContext> ctx,
    const RtInstance& instance,
    const RaytraceGeometry& geo,
    const std::vector<TextureRef>& textures,
    const std::vector<Rc<DxvkSampler>>& samplers,
    const uint32_t albedoOpacityTextureIndex,
    const uint32_t samplerIndex,
    const uint32_t secondaryAlbedoOpacityTextureIndex,
    const uint32_t secondarySamplerIndex,
    const BakeOpacityMicromapDesc& desc,
    BakeOpacityMicromapState& bakeState,
    uint32_t& availableBakingBudget,
    Rc<DxvkBuffer> opacityMicromapBuffer) const {

    // Init textures
    const TextureRef& opacityTexture = textures[albedoOpacityTextureIndex];
    const TextureRef* secondaryOpacityTexture = nullptr;
    if (secondaryAlbedoOpacityTextureIndex != kSurfaceMaterialInvalidTextureIndex)
      secondaryOpacityTexture = &textures[secondaryAlbedoOpacityTextureIndex];

    VkExtent3D opacityTextureResolution = opacityTexture.getImageView()->imageInfo().extent;

    // Fill out the arguments
    BakeOpacityMicromapArgs args {};
    size_t surfaceWriteOffset = 0;
    // Time 0 bakes without the scroll offset, the same way spritesheet animation is not baked.
    RtSurface surface = instance.surface;
    surface.tFactor = desc.tFactor;
    surface.writeGPUData(&args.surface[0], surfaceWriteOffset, SIZE_MAX, 0);
    args.numTriangles = desc.numTriangles;
    args.numMicroTrianglesPerTriangle = desc.numMicroTrianglesPerTriangle;
    args.is2StateOMMFormat = desc.ommFormat == VK_OPACITY_MICROMAP_FORMAT_2_STATE_EXT;
    args.subdivisionLevel = desc.subdivisionLevel;
    args.texcoordOffset = geo.texcoordBuffer.offsetFromSlice();
    args.texcoordStride = geo.texcoordBuffer.stride();
    args.resolveTransparencyThreshold = desc.resolveTransparencyThreshold;
    args.resolveOpaquenessThreshold = desc.resolveOpaquenessThreshold;
    args.useConservativeEstimation = desc.useConservativeEstimation;
    args.isOpaqueMaterial = desc.materialType == MaterialDataType::Opaque;
    args.isRayPortalMaterial = desc.materialType == MaterialDataType::RayPortal;
    args.applyVertexAndTextureOperations = desc.applyVertexAndTextureOperations;
    args.numMicroTrianglesPerThread = args.is2StateOMMFormat ? 8 : 4;
    args.textureResolution = vec2 { static_cast<float>(opacityTextureResolution.width), static_cast<float>(opacityTextureResolution.height) };
    args.rcpTextureResolution = vec2 { 1.f / opacityTextureResolution.width, 1.f / opacityTextureResolution.height };
    args.conservativeEstimationMaxTexelTapsPerMicroTriangle = desc.conservativeEstimationMaxTexelTapsPerMicroTriangle;
    args.triangleOffset = desc.triangleOffset;

    // Init samplers
    Rc<DxvkSampler> opacitySampler;
    Rc<DxvkSampler> secondaryOpacitySampler;
    {
      const DxvkSamplerCreateInfo& samplerInfo = samplers[samplerIndex]->info();

      opacitySampler = device()->getCommon()->getResources().getSampler(
        VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
        samplerInfo.addressModeU, samplerInfo.addressModeV, samplerInfo.addressModeW,
        samplerInfo.borderColor);

      if (secondaryOpacityTexture) {
        const DxvkSamplerCreateInfo& secondarySamplerInfo = samplers[secondarySamplerIndex]->info();
          secondaryOpacitySampler = device()->getCommon()->getResources().getSampler(
          VK_FILTER_NEAREST, VK_SAMPLER_MIPMAP_MODE_NEAREST,
          secondarySamplerInfo.addressModeU, secondarySamplerInfo.addressModeV, secondarySamplerInfo.addressModeW,
          secondarySamplerInfo.borderColor);
      }
      else {
        secondaryOpacitySampler = opacitySampler;
      }
    }

    // Bind other resources
    ctx->bindResourceBuffer(BINDING_BAKE_OPACITY_MICROMAP_TEXCOORD_INPUT, geo.texcoordBuffer);
    ctx->bindResourceView(BINDING_BAKE_OPACITY_MICROMAP_OPACITY_INPUT, opacityTexture.getImageView(), nullptr);
    ctx->bindResourceSampler(BINDING_BAKE_OPACITY_MICROMAP_OPACITY_INPUT, opacitySampler);
    ctx->bindResourceView(BINDING_BAKE_OPACITY_MICROMAP_SECONDARY_OPACITY_INPUT,
                          secondaryOpacityTexture ? secondaryOpacityTexture->getImageView() : opacityTexture.getImageView(), nullptr);
    ctx->bindResourceSampler(BINDING_BAKE_OPACITY_MICROMAP_SECONDARY_OPACITY_INPUT, secondaryOpacitySampler);
    ctx->bindResourceBuffer(BINDING_BAKE_OPACITY_MICROMAP_BINDING_SURFACE_DATA_INPUT, DxvkBufferSlice());
    ctx->bindResourceBuffer(BINDING_BAKE_OPACITY_MICROMAP_ARRAY_OUTPUT,
                            DxvkBufferSlice(opacityMicromapBuffer, 0, opacityMicromapBuffer->info().size));

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, BakeOpacityMicromapShader::getShader());

    if (!bakeState.initialized) {
      // OpacityMicromapCacheItem limits the subdivision level so that this count fits in 32 bits.
      const uint64_t numMicroTrianglesToBake = static_cast<uint64_t>(args.numTriangles) * args.numMicroTrianglesPerTriangle;
      assert(numMicroTrianglesToBake <= UINT32_MAX);
      bakeState.numMicroTrianglesToBake = static_cast<uint32_t>(numMicroTrianglesToBake);
      bakeState.numMicroTrianglesBaked = 0;
      bakeState.initialized = true;
    }

    const uint32_t numMicroTrianglesPerWord = args.is2StateOMMFormat ? 32 : 16;
    const uint32_t kNumMicroTrianglesPerComputeBlock = BAKE_OPACITY_MICROMAP_NUM_THREAD_PER_COMPUTE_BLOCK * args.numMicroTrianglesPerThread;
    const VkPhysicalDeviceLimits& limits = device()->properties().core.properties.limits;
    // Workgroup count limit can be high (i.e. 2 Billion), so avoid overflowing uint32_t limit 
    const uint32_t maxThreadsPerDispatch = std::min(limits.maxComputeWorkGroupCount[0], UINT32_MAX / kNumMicroTrianglesPerComputeBlock) *
                                           kNumMicroTrianglesPerComputeBlock;
    const uint32_t maxThreadsPerDispatchAligned = alignDown(maxThreadsPerDispatch, numMicroTrianglesPerWord); // Align down so as not to overshoot the limits

    // Baking cost increases with opacity texture resolution, so scale up the baking cost accordingly
    const float kResolutionWeight = 0.05f;  // Selected empirically
    const float minResolutionToScale = 128; // Selected empirically
    const float avgTextureResolution = 0.5f * (args.textureResolution.x + args.textureResolution.y);
    const float bakingWeightScale = 
      avgTextureResolution > minResolutionToScale 
      ? 1 + kResolutionWeight * avgTextureResolution / minResolutionToScale
      : 1;

    // Align number of microtriangles to bake up to how many are packed into a single word
    const uint32_t numMicroTrianglesAlignment = numMicroTrianglesPerWord;
    const uint32_t numMicroTrianglesToBake =
      calculateNumMicroTrianglesToBake(bakeState, desc, numMicroTrianglesAlignment, bakingWeightScale, availableBakingBudget);

    // Calculate per dispatch counts
    const uint32_t numThreads = numMicroTrianglesToBake / args.numMicroTrianglesPerThread;
    const uint32_t numThreadsPerDispatch = std::min(numThreads, maxThreadsPerDispatchAligned);
    const uint32_t numDispatches = dxvk::util::ceilDivide(numThreads, numThreadsPerDispatch);
    const uint32_t baseThreadIndexOffset = bakeState.numMicroTrianglesBaked / args.numMicroTrianglesPerThread;

    for (uint32_t i = 0; i < numDispatches; i++) {
      const uint32_t dispatchThreadOffset = i * numThreadsPerDispatch;
      const uint32_t numActiveThreadsThisDispatch = std::min(numThreads - dispatchThreadOffset, numThreadsPerDispatch);

      args.threadIndexOffset = dispatchThreadOffset + baseThreadIndexOffset;
      args.numActiveThreads = numActiveThreadsThisDispatch;

      // Upload the arguments into a buffer slice
      const auto& devInfo = ctx->getDevice()->properties().core.properties;
      DxvkBufferSlice cb = m_pCbData->alloc(devInfo.limits.minUniformBufferOffsetAlignment, sizeof(BakeOpacityMicromapArgs));
      memcpy(cb.mapPtr(0), &args, sizeof(BakeOpacityMicromapArgs));
      ctx->getCommandList()->trackResource<DxvkAccess::Write>(cb.buffer());

      // Bind other resources
      ctx->bindResourceBuffer(BINDING_BAKE_OPACITY_MICROMAP_CONSTANTS, cb);

      // Run the shader
      const VkExtent3D workgroups = util::computeBlockCount(
        VkExtent3D { numActiveThreadsThisDispatch, 1, 1 },
        VkExtent3D { BAKE_OPACITY_MICROMAP_NUM_THREAD_PER_COMPUTE_BLOCK, 1, 1 });
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
    }

    bakeState.numMicroTrianglesBaked += numMicroTrianglesToBake;
    bakeState.numMicroTrianglesBakedInLastBake = numMicroTrianglesToBake;

    // Make sure the geom buffers are tracked for liveness
    ctx->getCommandList()->trackResource<DxvkAccess::Write>(opacityMicromapBuffer);
  }

  void RtxGeometryUtils::decodeAndAddOpacity(
      Rc<DxvkContext> ctx,
      const TextureRef& albedoOpacityTexture,
      const std::vector<TextureConversionInfo>& conversionInfos) {

    ScopedGpuProfileZone(ctx, "Decode And Add Opacity");

    Resources& resourceManager = ctx->getCommonObjects()->getResources();
    Rc<DxvkSampler> linearSampler = resourceManager.getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    // Bind resources
    ctx->bindResourceView(DECODE_AND_ADD_OPACITY_BINDING_ALBEDO_OPACITY_TEXTURE_INPUT, albedoOpacityTexture.getImageView(), nullptr);
    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, DecodeAndAddOpacityShader::getShader());
    ctx->bindResourceSampler(DECODE_AND_ADD_OPACITY_BINDING_LINEAR_SAMPLER, linearSampler);
    
    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

    for (uint32_t i = 0; i < conversionInfos.size(); i++) {
      const TextureConversionInfo& conversionInfo = conversionInfos[i];

      // Bind resources
      ctx->bindResourceView(DECODE_AND_ADD_OPACITY_BINDING_TEXTURE_INPUT, conversionInfo.sourceTexture->getImageView(), nullptr);
      ctx->bindResourceView(DECODE_AND_ADD_OPACITY_BINDING_TEXTURE_OUTPUT, conversionInfo.targetTexture.getImageView(), nullptr);

      // Fill out args
      DecodeAndAddOpacityArgs args {};
      args.textureType = conversionInfo.type;
      const VkExtent3D& extent = conversionInfo.targetTexture.getImageView()->imageInfo().extent;
      args.resolution = uint2(extent.width, extent.height);
      args.rcpResolution = float2(1.f / extent.width, 1.f / extent.height);
      args.normalIntensity = OpaqueMaterialOptions::normalIntensity();
      args.scale = conversionInfo.scale;
      args.offset = conversionInfo.offset;

      ctx->pushConstants(0, sizeof(args), &args);

      // Run the shader
      const VkExtent3D workgroups = util::computeBlockCount(extent, VkExtent3D { DECODE_AND_ADD_OPACITY_CS_DIMENSIONS });
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
    }
  }

  uint32_t RtxGeometryUtils::getOptimalTriangleListSize(const RasterGeometry& input) {
    const uint32_t primCount = (input.indexCount > 0) ? input.indexCount : input.vertexCount;
    assert(primCount > 0);
    switch (input.topology) {
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      return primCount;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      return (primCount - 2) * 3; // Conservative, assume no degenerates, no restart.  Actual returned in indexCountOut
    default:
      Logger::err("getTriangleListSize: unsupported topology");
      return 0;
    }
  }

  VkIndexType RtxGeometryUtils::getOptimalIndexFormat(uint32_t vertexCount) {
    assert(vertexCount > 0);
    // Generated triangle lists always use 32-bit indices — no vertex count
    // limitation on modern APIs.  The BLAS builder accepts both formats.
    return VK_INDEX_TYPE_UINT32;
  }

  RtxGeometryUtils::BlasInputLayout RtxGeometryUtils::getBlasInputLayout(const RasterGeometry& input, const RasterGeometry& vertexSource, bool forceNormals) {
    BlasInputLayout layout {};
    // NV-DXVK: !vguiLayoutEnable mirrors the gate in cacheVertexDataOnGPU below.
    // VGUI surfaces append 8 extra floats per vertex so the BLAS storage must be
    // sized at computeOptimalVertexStride (which honours vguiLayoutEnable), not the
    // source VB stride. Without this the buffer alloc uses the source stride while
    // the interleave dispatch writes at the larger stride → assertion fires at the
    // historyBuffer[0]->info().size check downstream.
    layout.verticesReadableInPlace = vertexSource.isVertexDataInterleaved() && vertexSource.areFormatsGpuFriendly()
      && !forceNormals && !vertexSource.vguiLayoutEnable;
    layout.indicesReadableInPlace = input.isTopologyRaytraceReady();
    // Vertices that cannot be read in place are interleaved into the optimal stride.
    layout.vertexStride = layout.verticesReadableInPlace ? vertexSource.positionBuffer.stride() : computeOptimalVertexStride(vertexSource, forceNormals);
    return layout;
  }

  uint32_t RtxGeometryUtils::getBlasIndexCount(const RasterGeometry& input, const BlasInputLayout& layout) {
    return layout.indicesReadableInPlace ? input.indexCount : getOptimalTriangleListSize(input);
  }

  VkIndexType RtxGeometryUtils::getBlasIndexType(const RasterGeometry& input, const BlasInputLayout& layout) {
    return layout.indicesReadableInPlace ? input.indexBuffer.indexType() : getOptimalIndexFormat(input.vertexCount);
  }

  size_t RtxGeometryUtils::getFirstBuildBufferBytes(const RasterGeometry& input, const BlasInputLayout& layout, bool readsPromotedGeometry) {
    size_t bytes = 0;
    if (firstBuildCopiesIndices(layout, readsPromotedGeometry)) {
      const size_t indexStride = getBlasIndexType(input, layout) == VK_INDEX_TYPE_UINT16 ? 2 : 4;
      bytes += align(size_t(getBlasIndexCount(input, layout)) * indexStride, CACHE_LINE_SIZE);
    }
    if (firstBuildCopiesVertices(layout, readsPromotedGeometry, false)) {
      bytes += align(size_t(input.vertexCount) * layout.vertexStride, CACHE_LINE_SIZE);
    }
    return bytes;
  }

  bool RtxGeometryUtils::cacheIndexDataOnGPU(const Rc<DxvkContext>& ctx, const RasterGeometry& input, RaytraceGeometry& output) {
    ScopedCpuProfileZone();
    // Handle index buffer replacement - since the BVH builder does not support legacy primitive topology
    if (input.isTopologyRaytraceReady()) {
      ctx->copyBuffer(output.indexCacheBuffer, 0, input.indexBuffer.buffer(), input.indexBuffer.offset() + input.indexBuffer.offsetFromSlice(), input.indexCount * input.indexBuffer.stride());
    } else {
      return RtxGeometryUtils::generateTriangleList(ctx, input, output.indexCacheBuffer);
    }
    return true;
  }

  bool RtxGeometryUtils::generateTriangleList(const Rc<DxvkContext>& ctx, const RasterGeometry& input, Rc<DxvkBuffer> output) {
    ScopedCpuProfileZone();

    const uint32_t indexCount = getOptimalTriangleListSize(input);
    const uint32_t primIterCount = indexCount / 3;

    // Always generate 32-bit indices — no vertex count limitation at
    // Vulkan/D3D11 feature level 10.0+.  The BVH builder accepts both
    // VK_INDEX_TYPE_UINT16 and VK_INDEX_TYPE_UINT32.
    const uint32_t indexStride = 4;

    assert(output->info().size == align(indexCount * indexStride, CACHE_LINE_SIZE));

    // Prepare shader arguments
    GenTriListArgs pushArgs = { };
    pushArgs.firstIndex = 0;
    pushArgs.primCount = primIterCount;
    pushArgs.topology = (uint32_t) input.topology;
    pushArgs.useIndexBuffer = (input.indexBuffer.defined() && input.indexCount > 0) ? 1 : 0;
    pushArgs.minVertex = 0;
    pushArgs.maxVertex = input.vertexCount - 1;
    pushArgs.inputIsU16 = (pushArgs.useIndexBuffer && input.indexBuffer.indexType() == VK_INDEX_TYPE_UINT16) ? 1 : 0;
    pushArgs._pad = 0;

    ctx->getCommonObjects()->metaGeometryUtils().dispatchGenTriList(ctx, pushArgs, DxvkBufferSlice(output), pushArgs.useIndexBuffer ? &input.indexBuffer : nullptr);

    if (indexCount % 3 != 0) {
      ONCE(Logger::err(str::format("Generating indices for a mesh which has non triangle topology: (indices%3) != 0, geometry hash = 0x", std::hex, input.getHashForRule(RtxOptions::geometryAssetHashRule()))));
      return false;
    }

    return true;
  }

  void RtxGeometryUtils::dispatchGenTriList(const Rc<DxvkContext>& ctx, const GenTriListArgs& cb, const DxvkBufferSlice& dstSlice, const RasterBuffer* srcBuffer) const {
    ScopedGpuProfileZone(ctx, "generateTriangleList");
    const uint32_t kNumTrianglesToProcessOnCPU = 512;
    bool useGPU = ((srcBuffer != nullptr) && (srcBuffer->isPendingGpuWrite())) || cb.primCount > kNumTrianglesToProcessOnCPU;

    // NV-DXVK: the CPU path below reads srcBuffer via mapPtr() to widen
    // 16-bit indices to 32-bit (line ~942). When the index buffer is on
    // VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT-only memory mapPtr() returns
    // nullptr and the widening loop deref-faults at i=0 — observed in
    // TF2 level-load as 0xC0000005 in rtx_geometry_utils.cpp:942 with
    // primCount=184 (well below the 512 CPU-path threshold). The GPU
    // path doesn't need a host mapping, so force it whenever the index
    // buffer can't be CPU-read.
    if (!useGPU && cb.useIndexBuffer != 0 && srcBuffer != nullptr && srcBuffer->mapPtr() == nullptr) {
      useGPU = true;
    }

    if (useGPU) {
      ctx->bindResourceBuffer(GEN_TRILIST_BINDING_OUTPUT, dstSlice);

      // NV-DXVK: source index buffer may have an unaligned offset
      // (e.g. 32766 bytes in TF2), which violates Vulkan's SSBO
      // minStorageBufferOffsetAlignment (16). Align down to 16 bytes
      // and absorb the delta into firstIndex so the shader reads the
      // same data. Only safe for inputIsU16=1 (16-bit indices) because
      // the delta is in uint16 elements; uint32 indices would require
      // the delta to be a multiple of 4 which may not hold.
      GenTriListArgs cbAdjusted = cb;
      if (srcBuffer != nullptr) {
        const VkDeviceSize rawOff = srcBuffer->offset();
        constexpr VkDeviceSize kAlign = 16;
        const VkDeviceSize alignedOff = rawOff & ~(kAlign - 1);
        const VkDeviceSize deltaBytes = rawOff - alignedOff;
        if (deltaBytes == 0) {
          ctx->bindResourceBuffer(GEN_TRILIST_BINDING_INPUT, *srcBuffer);
        } else if (cb.inputIsU16 != 0 && (deltaBytes % 2) == 0) {
          // 16-bit indices: shift firstIndex by deltaBytes/2 elements.
          cbAdjusted.firstIndex += static_cast<uint32_t>(deltaBytes / 2);
          ctx->bindResourceBuffer(GEN_TRILIST_BINDING_INPUT,
            DxvkBufferSlice(srcBuffer->buffer(), alignedOff,
                            srcBuffer->length() + deltaBytes));
        } else if (cb.inputIsU16 == 0 && (deltaBytes % 4) == 0) {
          // 32-bit indices: shift firstIndex by deltaBytes/4 elements.
          cbAdjusted.firstIndex += static_cast<uint32_t>(deltaBytes / 4);
          ctx->bindResourceBuffer(GEN_TRILIST_BINDING_INPUT,
            DxvkBufferSlice(srcBuffer->buffer(), alignedOff,
                            srcBuffer->length() + deltaBytes));
        } else {
          // Misaligned by an odd byte count we can't absorb. Still
          // bind but expect the driver to complain — lesser evil
          // than a crash.
          ctx->bindResourceBuffer(GEN_TRILIST_BINDING_INPUT, *srcBuffer);
        }
      }

      ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

      ctx->pushConstants(0, sizeof(GenTriListArgs), &cbAdjusted);

      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, GenTriListIndicesShader::getShader());

      const VkExtent3D workgroups = util::computeBlockCount(VkExtent3D { cb.primCount, 1, 1 }, VkExtent3D { 128, 1, 1 });
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
    } else {
      uint32_t dst[kNumTrianglesToProcessOnCPU * 3];

      // CPU path pre-widens 16-bit inputs so generateIndices sees uint32_t.
      uint32_t srcWidened[kNumTrianglesToProcessOnCPU * 3];
      const uint32_t* src = nullptr;

      GenTriListArgs cpuArgs = cb;
      cpuArgs.inputIsU16 = 0;  // Already widened on CPU side.

      if (cb.useIndexBuffer != 0) {
        const void* rawPtr = srcBuffer->mapPtr();
        if (srcBuffer->indexType() == VK_INDEX_TYPE_UINT32) {
          src = reinterpret_cast<const uint32_t*>(rawPtr);
        } else {
          const uint16_t* src16 = reinterpret_cast<const uint16_t*>(rawPtr);
          const uint32_t maxIdx = cb.primCount * 3 + cb.firstIndex;
          for (uint32_t i = 0; i < maxIdx; i++)
            srcWidened[i] = src16[i];
          src = srcWidened;
        }
      }

      for (uint32_t idx = 0; idx < cpuArgs.primCount; idx++) {
        generateIndices(idx, dst, src, cpuArgs);
      }

      ctx->writeToBuffer(dstSlice.buffer(), 0, cb.primCount * 3 * sizeof(uint32_t), dst);
    }
  }

  void RtxGeometryUtils::processGeometryBuffers(const InterleavedGeometryDescriptor& desc, RaytraceGeometry& output) {
    const DxvkBufferSlice targetSlice = DxvkBufferSlice(desc.buffer);

    output.positionBuffer = RaytraceBuffer(targetSlice, desc.positionOffset, desc.stride, VK_FORMAT_R32G32B32_SFLOAT);

    if (desc.hasNormals)
      output.normalBuffer = RaytraceBuffer(targetSlice, desc.normalOffset, desc.stride, VK_FORMAT_R32G32B32_SFLOAT);

    if (desc.hasTexcoord)
      output.texcoordBuffer = RaytraceBuffer(targetSlice, desc.texcoordOffset, desc.stride, VK_FORMAT_R32G32_SFLOAT);

    // NV-DXVK: propagate the lightmap UV slot so the instance manager can
    // set surface.hasLightmap. The lightmap floats live in the same buffer
    // (targetSlice) at desc.texcoord1Offset; surface_interaction reads
    // them at element index (texcoordElementIndex + 2).
    output.hasTexcoord1 = desc.hasTexcoord1;

    // NV-DXVK: VGUI extras. desc.vguiOffset is in BYTES; RaytraceGeometry's
    // vguiOffset is in FLOAT units (the slang surface decode reads the
    // interleaved buffer as a flat float stream, so a per-element index is
    // what it consumes). Divide by 4 here once.
    output.hasVgui = desc.hasVgui;
    output.vguiOffset = desc.hasVgui ? (desc.vguiOffset / sizeof(float)) : 0u;

    if (desc.hasColor0)
      output.color0Buffer = RaytraceBuffer(targetSlice, desc.color0Offset, desc.stride, VK_FORMAT_B8G8R8A8_UNORM);

    if (desc.hasTexcoordBounds) {
      output.texcoordBoundsBuffer = RaytraceBuffer(targetSlice, desc.texcoordBoundsOffset, desc.stride, VK_FORMAT_R16G16B16A16_SFLOAT);
    }
  }

  void RtxGeometryUtils::processGeometryBuffers(const RasterGeometry& input, RaytraceGeometry& output) {
    const DxvkBufferSlice slice = DxvkBufferSlice(output.historyBuffer[0]);

    output.positionBuffer = RaytraceBuffer(slice, input.positionBuffer.offsetFromSlice(), input.positionBuffer.stride(), input.positionBuffer.vertexFormat());

    if (input.normalBuffer.defined())
      output.normalBuffer = RaytraceBuffer(slice, input.normalBuffer.offsetFromSlice(), input.normalBuffer.stride(), input.normalBuffer.vertexFormat());

    if (input.texcoordBuffer.defined())
      output.texcoordBuffer = RaytraceBuffer(slice, input.texcoordBuffer.offsetFromSlice(), input.texcoordBuffer.stride(), input.texcoordBuffer.vertexFormat());

    // NV-DXVK: lightmap presence carried through the fast-path too. Note:
    // the fast path is only taken when texcoord0 is GPU-friendly (SFLOAT),
    // and we already force the slow path when texcoord1Buffer is defined
    // via areFormatsGpuFriendly(). So this branch effectively never fires
    // with hasTexcoord1=true today, but kept consistent for safety.
    output.hasTexcoord1 = input.canPlumbLightmapUv();

    if (input.color0Buffer.defined())
      output.color0Buffer = RaytraceBuffer(slice, input.color0Buffer.offsetFromSlice(), input.color0Buffer.stride(), input.color0Buffer.vertexFormat());

    if (input.texcoordBoundsBuffer.defined()) {
      output.texcoordBoundsBuffer = RaytraceBuffer(slice, input.texcoordBoundsBuffer.offsetFromSlice(), input.texcoordBoundsBuffer.stride(), input.texcoordBoundsBuffer.vertexFormat());
    }
  }

  size_t RtxGeometryUtils::computeOptimalVertexStride(const RasterGeometry& input, bool forceNormals) {
    // Calculate stride
    size_t stride = sizeof(float) * 3; // position is the minimum

    if (input.normalBuffer.defined() || forceNormals) {
      stride += sizeof(float) * 3;
    }

    if (input.texcoordBuffer.defined()) {
      stride += sizeof(float) * 2;
    }

    // NV-DXVK: lightmap UV slot. Gated on the unified canPlumbLightmapUv()
    // check so stride matches what the interleaver actually writes — see
    // RasterGeometry::canPlumbLightmapUv() for the layout-match conditions.
    if (input.canPlumbLightmapUv()) {
      stride += sizeof(float) * 2;
    }

    if (input.color0Buffer.defined()) {
      stride += sizeof(uint32_t);
    }

    // NV-DXVK: TF2 worldspace VGUI layout — 8 extra per-vertex floats
    // appended at the end:
    //   [+0..3] TEXCOORD1.zw + TEXCOORD2.xy (4 floats)
    //   [+4..7] TEXCOORD3.xyzw (int4 → 4 float bit-cast)
    // Surface-decode side (surface_interaction.slangh) reads these off the
    // back of the per-vertex output. See interleave_geometry.h for the
    // matching write order.
    if (input.vguiLayoutEnable) {
      stride += sizeof(float) * 8;
    }

    if (input.texcoordBoundsBuffer.defined()) {
      stride += sizeof(uint32_t) * 2;
    }

    assert(stride <= kMaxInterleavedComponents * sizeof(float) && "Maximum number of interleaved components needs update.");

    return stride;
  }

  void RtxGeometryUtils::cacheVertexDataOnGPU(const Rc<DxvkContext>& ctx, const RasterGeometry& input, RaytraceGeometry& output, bool forceNormals) {
    ScopedCpuProfileZone();
    // NV-DXVK TOMBSTONE (s2s hull mangle): a positionDataSnapshot consume-side was
    // added here to source BLAS positions from a CPU snapshot captured at SubmitDraw,
    // mirroring the indexDataSnapshot race fix. REFUTED — the s2s hull position VBs
    // are IMMUTABLE (usage=1) and non-mappable (mapPtr null), so there is no
    // dynamic-discard rename race to mitigate; the snapshot never fired on the hull.
    // The mangle enters on the OUTPUT side (this copy/interleave → BLAS build), e.g.
    // a missing compute→AS-build barrier or output-buffer reuse across draws — chase
    // that, not the source. See the matching tombstone in d3d11_rtx.cpp SubmitDraw.
    // NV-DXVK: VGUI surfaces MUST go through the slow path. The fast path
    // is a straight copyBuffer of the source VB — it preserves the source
    // layout exactly and never appends our 8-float VGUI extras at the
    // per-vertex tail. With vguiLayoutEnable+fast-path, output.vguiOffset
    // stays 0 (default), surface.vguiOffset reads as 0, the slang VGUI
    // evaluator pulls the position bytes as VGUI extras, and produces
    // garbage. Forcing the slow path runs interleaveGeometry which
    // honours INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE and appends
    // the VGUI block at the correct float offset.
    //
    // When forceNormals is set, we also can't use the fast path because
    // we need to change the vertex layout to include normal space.
    if (input.isVertexDataInterleaved() && input.areFormatsGpuFriendly()
        && !forceNormals && !input.vguiLayoutEnable) {
      const size_t vertexBufferSize = input.vertexCount * input.positionBuffer.stride();
      ctx->copyBuffer(output.historyBuffer[0], 0, input.positionBuffer.buffer(), input.positionBuffer.offset(), vertexBufferSize);

      processGeometryBuffers(input, output);
    } else {
      RtxGeometryUtils::InterleavedGeometryDescriptor interleaveResult;
      interleaveResult.buffer = output.historyBuffer[0];

      ctx->getCommonObjects()->metaGeometryUtils().interleaveGeometry(ctx, input, interleaveResult, forceNormals);

      processGeometryBuffers(interleaveResult, output);
    }
  }

  // Binds a game buffer to a shader. The game's meshes start anywhere, but a storage buffer must
  // start at a multiple of minStorageBufferOffsetAlignment (16). Returns how many 32-bit words
  // further on the data now starts, for the shader's offset.
  static uint32_t bindAligned(const Rc<DxvkContext>& ctx, uint32_t slot, const DxvkBufferSlice& slice) {
    const VkDeviceSize shift = slice.offset() & 15;
    ctx->bindResourceBuffer(slot, DxvkBufferSlice(slice.buffer(), slice.offset() - shift, slice.length() + shift));
    return uint32_t(shift / 4);
  }

  void RtxGeometryUtils::interleaveGeometry(
    const Rc<DxvkContext>& ctx,
    const RasterGeometry& input,
    InterleavedGeometryDescriptor& output,
    bool forceNormals) const {
    ScopedGpuProfileZone(ctx, "interleaveGeometry");
    // Required
    assert(input.positionBuffer.defined());

    // Calculate stride - when forceNormals is true, reserve space for normals even if input has none
    output.stride = computeOptimalVertexStride(input, forceNormals);
    
    assert(output.buffer->info().size == align(output.stride * input.vertexCount, CACHE_LINE_SIZE));

    bool mustUseGPU = input.positionBuffer.isPendingGpuWrite() || input.positionBuffer.mapPtr() == nullptr;

    // Interleave vertex data
    InterleaveGeometryArgs args;
    assert(input.positionBuffer.offsetFromSlice() % 4 == 0);
    args.positionOffset = input.positionBuffer.offsetFromSlice() / 4;
    args.positionStride = input.positionBuffer.stride() / 4;
    args.positionFormat = input.positionBuffer.vertexFormat();
    if (!interleaver::formatConversionFloatSupported(args.positionFormat)) {
      ONCE(Logger::err(str::format("[rtx-interleaver] Unsupported position buffer format (", args.positionFormat, ")")));
      return;
    }
    // NV-DXVK: hasNormals/hasTexcoord/hasColor0/hasBoneTransform/hasBoneWeights/
    // bonePerVertex were repacked into args.flags to fit the 128-byte push-
    // constant limit (DXVK MaxPushConstantSize). Locals carry the values
    // through the body; OR'd into args.flags at the bottom of this function.
    const bool hasNormals = input.normalBuffer.defined();
    if (hasNormals) {
      mustUseGPU |= input.normalBuffer.isPendingGpuWrite() || input.normalBuffer.mapPtr() == nullptr;
      assert(input.normalBuffer.offsetFromSlice() % 4 == 0);
      args.normalOffset = input.normalBuffer.offsetFromSlice() / 4;
      args.normalStride = input.normalBuffer.stride() / 4;
      args.normalFormat = input.normalBuffer.vertexFormat();
      if (!interleaver::formatConversionFloatSupported(args.normalFormat)) {
        ONCE(Logger::info(str::format("[rtx-interleaver] Unsupported normal buffer format (", args.normalFormat, "), skipping normals")));
      }
    }
    const bool hasTexcoord = input.texcoordBuffer.defined();
    if (hasTexcoord) {
      mustUseGPU |= input.texcoordBuffer.isPendingGpuWrite() || input.texcoordBuffer.mapPtr() == nullptr;
      assert(input.texcoordBuffer.offsetFromSlice() % 4 == 0);
      args.texcoordOffset = input.texcoordBuffer.offsetFromSlice() / 4;
      args.texcoordStride = input.texcoordBuffer.stride() / 4;
      args.texcoordFormat = input.texcoordBuffer.vertexFormat();
      if (!interleaver::formatConversionFloatSupported(args.texcoordFormat)) {
        ONCE(Logger::info(str::format("[rtx-interleaver] Unsupported texcoord buffer format (", args.texcoordFormat, "), skipping texcoord")));
      }
    }
    // NV-DXVK: TEXCOORD1 (lightmap UV). Gated on canPlumbLightmapUv() —
    // the unified decision used by computeOptimalVertexStride and
    // processGeometryBuffers as well.  TC1's own stride and format are
    // packed into texcoord1StrideFormat (low 16 = stride in uint32s, high
    // 16 = VkFormat); a value of 0 means "no lightmap this draw" and
    // replaces the dropped hasTexcoord1 bool (push-constant budget).
    args.texcoord1Offset = 0u;
    args.texcoord1StrideFormat = 0u;
    if (input.canPlumbLightmapUv()) {
      mustUseGPU |= input.texcoord1Buffer.isPendingGpuWrite() || input.texcoord1Buffer.mapPtr() == nullptr;
      assert(input.texcoord1Buffer.offsetFromSlice() % 4 == 0);
      args.texcoord1Offset = input.texcoord1Buffer.offsetFromSlice() / 4;

      const uint32_t tc1StrideU32 = input.texcoord1Buffer.stride() / 4;
      const uint32_t tc1Format = input.texcoord1Buffer.vertexFormat();
      // Pack: stride must fit in 16 bits (max stride 256kB / 4 = 64k
      // uint32s, far above any real value); VkFormat enum values are all
      // < 1000 so 16 bits is plenty.
      assert(tc1StrideU32 <= 0xFFFFu);
      assert(tc1Format     <= 0xFFFFu);
      args.texcoord1StrideFormat = (tc1Format << 16) | (tc1StrideU32 & 0xFFFFu);
    }

    const bool hasColor0 = input.color0Buffer.defined();
    // NV-DXVK: For R32G32_UINT positions, hijack the color0 slot to provide
    // uint-typed access to the position buffer.  Reading packed uint position
    // data through StructuredBuffer<float> corrupts NaN bit patterns (GPU
    // canonicalizes NaN on float load), breaking the 21/21/22-bit decode.
    // The color0 slot is StructuredBuffer<uint32_t> which preserves all bits.
    const bool posNeedsUintRead = (args.positionFormat == interleaver::SupportedVkFormats::VK_FORMAT_R32G32_UINT);
    if (posNeedsUintRead) {
      // The shader reads the position there with the position's own offset and stride. The colour
      // is read from the same binding when it is in the same vertex stream, which is where the
      // game keeps it: its alpha is what fades the edges of clouds and mist.
      // ponytail: a colour in a stream of its own stays white; it would need a second uint binding.
      const bool sharesStream = hasColor0 && input.positionBuffer.matches(input.color0Buffer);
      args.color0Offset = sharesStream ? input.color0Buffer.offsetFromSlice() / 4 : args.positionOffset;
      args.color0Stride = sharesStream ? input.color0Buffer.stride() / 4 : args.positionStride;
      args.color0Format = sharesStream ? input.color0Buffer.vertexFormat() : args.positionFormat;
      if (hasColor0 && !sharesStream)
        ONCE(Logger::warn("[rtx-interleaver] vertex colour is in a stream of its own next to a packed position, left white"));
      mustUseGPU = true;
    } else if (hasColor0) {
      mustUseGPU |= input.color0Buffer.isPendingGpuWrite() || input.color0Buffer.mapPtr() == nullptr;
      assert(input.color0Buffer.offsetFromSlice() % 4 == 0);
      args.color0Offset = input.color0Buffer.offsetFromSlice() / 4;
      args.color0Stride = input.color0Buffer.stride() / 4;
      args.color0Format = input.color0Buffer.vertexFormat();
      if (!interleaver::formatConversionUintSupported(args.color0Format)) {
        ONCE(Logger::info(str::format("[rtx-interleaver] Unsupported color0 buffer format (", args.color0Format, "), skipping color0")));
      }
    }
    args.texcoordBoundsOffset = 0;
    args.texcoordBoundsStrideFormat = 0;
    bool hasTexcoordBounds = input.texcoordBoundsBuffer.defined();
    if (hasTexcoordBounds) {
      mustUseGPU |= input.texcoordBoundsBuffer.isPendingGpuWrite() || input.texcoordBoundsBuffer.mapPtr() == nullptr;
      assert(input.texcoordBoundsBuffer.offsetFromSlice() % 4 == 0);
      const uint32_t texcoordBoundsFormat = input.texcoordBoundsBuffer.vertexFormat();
      if (texcoordBoundsFormat != VK_FORMAT_R16G16B16A16_SFLOAT) {
        ONCE(Logger::warn(str::format("[rtx-interleaver] Unsupported texcoord bounds buffer format (", texcoordBoundsFormat, "), skipping texcoord bounds")));
        hasTexcoordBounds = false;
      } else {
        const uint32_t texcoordBoundsStride = input.texcoordBoundsBuffer.stride() / 4;
        assert(texcoordBoundsStride <= 0xFFFF);
        args.texcoordBoundsOffset = input.texcoordBoundsBuffer.offsetFromSlice() / 4;
        args.texcoordBoundsStrideFormat = (texcoordBoundsFormat << 16) | texcoordBoundsStride;
      }
    }

    args.minVertexIndex = 0;
    assert(output.stride % 4 == 0);
    args.outputStride = output.stride / 4;
    args.vertexCount = input.vertexCount;
    // NV-DXVK: forceNormals + vguiLayoutEnable both live in args.flags now.
    // VGUI is wired in by D3D11Rtx::SubmitDraw setting input.vguiLayoutEnable
    // when LegacyMaterialData::sourceIsUnlitUI fires; see Step 2 of the
    // worldspace VGUI plumb (rtx_materials.h LegacyMaterialData
    // ::sourceIsUnlitUI → drawCallState → BLAS input).
    args.flags = 0u;
    if (forceNormals && !input.normalBuffer.defined()) {
      args.flags |= INTERLEAVE_GEOMETRY_FLAG_FORCE_NORMALS;
    }
    if (input.vguiLayoutEnable) {
      args.flags |= INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE;
      args.vguiTexcoord3Offset = input.vguiTexcoord3Offset;
      args.vguiTexcoord3Stride = input.vguiTexcoord3Stride;
      // NV-DXVK: TC3 element size detection. Real TF2 VGUI uses 8-byte
      // R16G16B16A16_SINT (4 × int16); the slang interleaver unpacks via
      // 2 × uint32 reads and sign-extends. Format check covers both signed
      // and unsigned 16-bit-int variants.
      if (input.vguiTexcoord3Buffer.defined()) {
        const VkFormat tc3Fmt = input.vguiTexcoord3Buffer.vertexFormat();
        if (tc3Fmt == VK_FORMAT_R16G16B16A16_SINT
         || tc3Fmt == VK_FORMAT_R16G16B16A16_UINT) {
          args.flags |= INTERLEAVE_GEOMETRY_FLAG_VGUI_TC3_IS_INT16;
        }
      }
      if (input.vguiGlyphDimsBuffer.defined()) {
        args.vguiGlyphDimsOffset = input.vguiGlyphDimsBuffer.offsetFromSlice();
        args.vguiGlyphDimsStride = input.vguiGlyphDimsBuffer.stride();
      } else {
        args.vguiGlyphDimsOffset = 0u;
        args.vguiGlyphDimsStride = 0u;
      }

      // NV-DXVK: VGUI interleaver dispatch diagnostic. One-shot per
      // (texcoordBuffer.format, vguiGlyphDimsBuffer.defined) tuple so we
      // see the args the GPU dispatch will actually run with — pinpoints
      // whether buffer routing reached the dispatch or whether the buffer
      // states got reset along the way.
      static std::unordered_set<uint64_t> sVguiInterleaveLogged;
      static std::mutex sVguiInterleaveMu;
      const uint64_t key =
          (uint64_t(args.texcoordFormat) & 0xFFFFu)
        | ((uint64_t(input.vguiGlyphDimsBuffer.defined() ? 1u : 0u)) << 16)
        | ((uint64_t(args.texcoordStride) & 0xFFu) << 24);
      bool first = false;
      {
        std::lock_guard<std::mutex> lk(sVguiInterleaveMu);
        first = sVguiInterleaveLogged.insert(key).second;
      }
      if (first) {
        Logger::info(str::format(
          "[VguiInterleave.Args]",
          " vertexCount=", input.vertexCount,
          " texcoord(used as primary quad pos):"
          " defined=", (input.texcoordBuffer.defined() ? 1 : 0),
          " fmt=", uint32_t(args.texcoordFormat),
          " strideFloats=", args.texcoordStride,
          " offsetFloats=", args.texcoordOffset,
          " | vguiTexcoord3:"
          " defined=", (input.vguiTexcoord3Buffer.defined() ? 1 : 0),
          " fmt=", (input.vguiTexcoord3Buffer.defined() ? uint32_t(input.vguiTexcoord3Buffer.vertexFormat()) : 0u),
          " offBytes=", args.vguiTexcoord3Offset,
          " strideBytes=", args.vguiTexcoord3Stride,
          " IS_INT16=", ((args.flags & INTERLEAVE_GEOMETRY_FLAG_VGUI_TC3_IS_INT16) != 0u ? 1 : 0),
          " | vguiGlyphDims:"
          " defined=", (input.vguiGlyphDimsBuffer.defined() ? 1 : 0),
          " fmt=", (input.vguiGlyphDimsBuffer.defined() ? uint32_t(input.vguiGlyphDimsBuffer.vertexFormat()) : 0u),
          " offBytes=", args.vguiGlyphDimsOffset,
          " strideBytes=", args.vguiGlyphDimsStride,
          " | outputStrideFloats=", args.outputStride,
          " | flags=0x", std::hex, args.flags, std::dec));
      }
    } else {
      args.vguiTexcoord3Offset = 0u;
      args.vguiTexcoord3Stride = 0u;
      args.vguiGlyphDimsOffset = 0u;
      args.vguiGlyphDimsStride = 0u;
    }
    const bool hasBoneTransform = input.boneMatrixBuffer.defined() && input.boneIndexBuffer.defined();
    args.boneIndexBase = input.boneIndexBase;  // per-instance skinning base (palette[BLENDINDICES + base])
    // NV-DXVK [GPU per-instance bone base]: when the draw carries a per-instance
    // COLOR1 base buffer, read the base GPU-side at boneBaseByteOffset (avoiding the
    // CPU dynamic-buffer rename race) instead of using the CPU-read boneIndexBase.
    const bool hasBoneBase = input.boneBaseBuffer.defined() && hasBoneTransform;
    args.boneBaseByteOffset = hasBoneBase ? input.boneBaseByteOffset : 0u;

    // NV-DXVK: defaults preserve legacy single-bone-per-draw skinning behavior.
    // For TF2 BSP / batched static props, RasterGeometry overrides these.
    const bool bonePerVertex = input.bonePerVertex;
    args.boneMatrixStride  = input.boneMatrixStrideBytes != 0 ? input.boneMatrixStrideBytes : 48u;
    args.boneIndexStride   = input.boneIndexStrideBytes  != 0 ? input.boneIndexStrideBytes  : 8u;
    args.boneIndexMask     = input.boneIndexMask         != 0 ? input.boneIndexMask         : 0xFFFFu;

    // NV-DXVK (TF2 skinned chars): weighted skinning params. When the input
    // provides a boneWeightBuffer and the bone index buffer is RGBA8_UINT
    // (fmt=41), the interleaver does Σ w_i × bone[idx_i] × pos.
    bool hasBoneWeights   = input.boneWeightBuffer.defined();
    args.boneWeightOffset = input.boneWeightBuffer.defined()
      ? input.boneWeightBuffer.offsetFromSlice() / 4u : 0u;
    args.boneWeightStride = input.boneWeightBuffer.defined()
      ? input.boneWeightBuffer.stride() / 4u : 0u;
    args.boneIndexOffsetUints = input.boneIndexBuffer.defined()
      ? input.boneIndexBuffer.offsetFromSlice() / 4u : 0u;
    if (hasBoneWeights && !hasBoneTransform) {
      // Safety: weighted skinning requires both index + weight streams AND
      // the matrix buffer. If any missing, fall back to plain.
      hasBoneWeights = false;
    }

    // NV-DXVK: pack the 6 booleans into args.flags (replacing the standalone
    // uint32 fields they used to occupy in InterleaveGeometryArgs). Combined
    // with FORCE_NORMALS / VGUI_LAYOUT_ENABLE set above, this produces the
    // final flags word the slang interleaver reads.
    if (hasNormals)        args.flags |= INTERLEAVE_GEOMETRY_FLAG_HAS_NORMALS;
    if (hasTexcoord)       args.flags |= INTERLEAVE_GEOMETRY_FLAG_HAS_TEXCOORD;
    if (hasColor0)         args.flags |= INTERLEAVE_GEOMETRY_FLAG_HAS_COLOR0;
    if (hasBoneTransform)  args.flags |= INTERLEAVE_GEOMETRY_FLAG_HAS_BONE_TRANSFORM;
    if (hasBoneWeights)    args.flags |= INTERLEAVE_GEOMETRY_FLAG_HAS_BONE_WEIGHTS;
    if (bonePerVertex)     args.flags |= INTERLEAVE_GEOMETRY_FLAG_BONE_PER_VERTEX;
    if (hasBoneBase)       args.flags |= INTERLEAVE_GEOMETRY_FLAG_BONE_BASE_FROM_BUFFER;

    // NV-DXVK DEBUG: Log interleaver dispatch info for bone draws
    if (hasBoneTransform) {
      static uint32_t sInterleaveDiag = 0;
      if (sInterleaveDiag < 10) {
        ++sInterleaveDiag;
        Logger::info(str::format(
          "[rtx-interleaver] Bone dispatch: fmt=", args.positionFormat,
          " stride=", args.positionStride, " off=", args.positionOffset,
          " verts=", input.vertexCount, " inst=", input.boneInstanceIndex,
          " color0=", hasColor0, " c0fmt=", args.color0Format,
          " c0stride=", args.color0Stride, " c0off=", args.color0Offset,
          " mustGPU=", mustUseGPU));
      }
    }

    // NV-DXVK: always use GPU path. The CPU optimization for small N has
    // multiple latent bugs (no bone transforms, no R32G32_UINT remap, depends
    // on CPU-mappable buffers) that silently produce zero/garbage geometry.
    // Per-dispatch overhead is small relative to debugging cost of two paths.
    // The CPU else-branch below still references kNumVerticesToProcessOnCPU as
    // a stack-array size — keep the constant defined even though that branch
    // is now dead.
    constexpr uint32_t kNumVerticesToProcessOnCPU = 1024;
    (void)kNumVerticesToProcessOnCPU;
    const bool useGPU = true;

    if (useGPU) {
      // DEBUG: log first N GPU interleave dispatches per session, broken down
      // by whether bone transform is being applied (skinning) or not (BSP).
      static uint32_t sInterleaveGpuBone = 0;
      static uint32_t sInterleaveGpuPlain = 0;
      uint32_t* counter = hasBoneTransform ? &sInterleaveGpuBone : &sInterleaveGpuPlain;
      if (*counter < 8) {
        ++(*counter);
        Logger::info(str::format(
          "[rtx-interleaver] GPU dispatch (",
          hasBoneTransform ? "bone" : "plain",
          "): posFmt=", args.positionFormat,
          " verts=", input.vertexCount,
          " posNeedsUintRead=", (args.positionFormat == interleaver::SupportedVkFormats::VK_FORMAT_R32G32_UINT) ? 1 : 0,
          " counts(bone=", sInterleaveGpuBone, " plain=", sInterleaveGpuPlain, ")"));
      }
      ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_OUTPUT, DxvkBufferSlice(output.buffer));

      args.positionOffset += bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_POSITION_INPUT, input.positionBuffer);
      if (hasNormals) {
        // NV-DXVK TF2: Vulkan SSBO bindings require pBufferInfo[i].offset to
        // be a multiple of minStorageBufferOffsetAlignment (16 on NV). TF2's
        // BSP world VBs have arbitrary IA-side byte offsets — same root cause
        // already handled for BONE_WEIGHT below. Pre-fix the NORMAL binding
        // wasn't reached for TF2 because hasNormals was false; with R32_UINT
        // normals now plumbed, an unaligned offset here corrupts the
        // descriptor → Aftermath GPU crash on first BLAS-build dispatch.
        // Align the binding offset DOWN to 16 and shift cb.normalOffset by
        // the delta so the shader reads the same element.
        const auto& nBuf = input.normalBuffer;
        const VkDeviceSize rawOff = nBuf.offset();
        constexpr VkDeviceSize kAlign = 16;
        const VkDeviceSize alignedOff = rawOff & ~(kAlign - 1);
        const VkDeviceSize deltaBytes = rawOff - alignedOff;
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_NORMAL_INPUT,
          DxvkBufferSlice(nBuf.buffer(), alignedOff, nBuf.length() + deltaBytes));
        args.normalOffset += static_cast<uint32_t>(deltaBytes / 4u);
      }
      if (hasTexcoord)
        args.texcoordOffset += bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_TEXCOORD_INPUT, input.texcoordBuffer);
      if (posNeedsUintRead) {
        // NV-DXVK: Bind position buffer to color0 slot for uint-typed access
        static uint32_t sBindLog = 0;
        if (sBindLog < 5) {
          ++sBindLog;
          Logger::info(str::format(
            "[interleaver] Color0 bind: posOff=", input.positionBuffer.offset(),
            " posLen=", input.positionBuffer.length(),
            " c0off=", args.color0Offset, " c0stride=", args.color0Stride,
            " posStride=", args.positionStride, " posOff=", args.positionOffset));
        }
        args.color0Offset += bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_COLOR0_INPUT, input.positionBuffer);
      } else if (hasColor0) {
        args.color0Offset += bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_COLOR0_INPUT, input.color0Buffer);
      }

      // NV-DXVK: Always bind bone slots (Vulkan requires all declared bindings bound).
      // For non-bone draws, bind the position buffer as a dummy placeholder.
      if (hasBoneTransform) {
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_MATRIX, input.boneMatrixBuffer);
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_INDEX, input.boneIndexBuffer);
      } else {
        bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_BONE_MATRIX, input.positionBuffer);
        bindAligned(ctx, INTERLEAVE_GEOMETRY_BINDING_BONE_INDEX, input.positionBuffer);
      }
      // NV-DXVK: bind bone-weight slot (required by shader layout even when
      // unused). Real stream for weighted skinning, position buffer as dummy
      // otherwise.
      if (hasBoneWeights && input.boneWeightBuffer.defined()) {
        // NV-DXVK: Vulkan SSBO bindings require pBufferInfo[i].offset to
        // be a multiple of minStorageBufferOffsetAlignment (typically
        // 16). TF2's bone-weight slice can have any byte offset (e.g.
        // 32766 observed in logs, triggering Aftermath GPU crash).
        // Align the binding offset DOWN to 16 bytes, then add the
        // delta to boneWeightOffset so the shader reads the same
        // element.
        const auto& bwBuf = input.boneWeightBuffer;
        const VkDeviceSize rawOff = bwBuf.offset();
        constexpr VkDeviceSize kAlign = 16; // minStorageBufferOffsetAlignment on most GPUs
        const VkDeviceSize alignedOff = rawOff & ~(kAlign - 1);
        const VkDeviceSize deltaBytes = rawOff - alignedOff;
        // Extend length by deltaBytes so the aligned slice still covers
        // the original range.
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_WEIGHT,
          DxvkBufferSlice(bwBuf.buffer(), alignedOff, bwBuf.length() + deltaBytes));
        // Shift the shader-side offset by deltaBytes/4 (uints) so the
        // math lands on the same data the original offset pointed to.
        args.boneWeightOffset += static_cast<uint32_t>(deltaBytes / 4u);
      } else {
        // Position buffer's offset may also be unaligned. Apply the
        // same alignment treatment; safe because this is a placeholder
        // — the shader never reads boneWeight when hasBoneWeights=0.
        const auto& pBuf = input.positionBuffer;
        const VkDeviceSize rawOff = pBuf.offset();
        constexpr VkDeviceSize kAlign = 16;
        const VkDeviceSize alignedOff = rawOff & ~(kAlign - 1);
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_WEIGHT,
          DxvkBufferSlice(pBuf.buffer(), alignedOff,
                          std::min<VkDeviceSize>(pBuf.length() + (rawOff - alignedOff), 16)));
      }

      // NV-DXVK: bind TEXCOORD1 / lightmap UV input. Vulkan SSBO bindings
      // require pBufferInfo[i].offset to be a multiple of
      // minStorageBufferOffsetAlignment (16 on every consumer GPU we
      // target). TF2's tc1 slice can land at any byte offset (5280,
      // 1936, etc. observed in [BIND-MISALIGNED] logs), triggering
      // GPU hang / undefined behavior when the descriptor update writes
      // a misaligned offset. Mirror the bone-weight binding's
      // alignment fix: align the binding's base down to 16, extend the
      // length to cover the original range, and shift args.texcoord1Offset
      // (in uint32s) by the delta so the shader reads the same element.
      // Placeholder branch (texcoord1StrideFormat == 0) gets the same
      // treatment because Vulkan validates all declared bindings.
      {
        constexpr VkDeviceSize kAlign = 16;
        const bool hasTc1 = (args.texcoord1StrideFormat != 0u);
        const auto& tc1Buf = hasTc1 ? input.texcoord1Buffer : input.positionBuffer;
        const VkDeviceSize rawOff = tc1Buf.offset();
        const VkDeviceSize alignedOff = rawOff & ~(kAlign - 1);
        const VkDeviceSize deltaBytes = rawOff - alignedOff;
        if (hasTc1) {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD1_INPUT,
            DxvkBufferSlice(tc1Buf.buffer(), alignedOff, tc1Buf.length() + deltaBytes));
          args.texcoord1Offset += static_cast<uint32_t>(deltaBytes / 4u);
        } else {
          // Placeholder: reuse position buffer at an aligned offset; shader
          // skips the read because texcoord1StrideFormat == 0.
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD1_INPUT,
            DxvkBufferSlice(tc1Buf.buffer(), alignedOff,
                            std::min<VkDeviceSize>(tc1Buf.length() + deltaBytes, 16)));
        }
      }

      // NV-DXVK: TF2 VGUI TEXCOORD3 (int4) input. Same alignment-handling
      // pattern as TEXCOORD1: when the layout flag is off, bind a
      // placeholder slice on the position buffer so the shader's declared
      // binding is satisfied (Vulkan validates all bindings even on the
      // unused branch).
      {
        constexpr VkDeviceSize kAlignVgui = 16;
        const bool hasVgui = (args.flags & INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE) != 0u;
        const auto& tc3Buf = (hasVgui && input.vguiTexcoord3Buffer.defined())
                             ? input.vguiTexcoord3Buffer : input.positionBuffer;
        const VkDeviceSize rawOff3 = tc3Buf.offset();
        const VkDeviceSize alignedOff3 = rawOff3 & ~(kAlignVgui - 1);
        const VkDeviceSize deltaBytes3 = rawOff3 - alignedOff3;
        if (hasVgui && input.vguiTexcoord3Buffer.defined()) {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_VGUI_TEXCOORD3,
            DxvkBufferSlice(tc3Buf.buffer(), alignedOff3,
                            tc3Buf.length() + deltaBytes3));
          args.vguiTexcoord3Offset += static_cast<uint32_t>(deltaBytes3);
        } else {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_VGUI_TEXCOORD3,
            DxvkBufferSlice(tc3Buf.buffer(), alignedOff3,
                            std::min<VkDeviceSize>(tc3Buf.length() + deltaBytes3, 16)));
        }
      }

      // NV-DXVK: TF2 VGUI TEXCOORD2 (glyph dims) — same alignment+placeholder
      // pattern as TEXCOORD3.
      {
        constexpr VkDeviceSize kAlignGd = 16;
        const bool hasVgui = (args.flags & INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE) != 0u;
        const auto& gdBuf = (hasVgui && input.vguiGlyphDimsBuffer.defined())
                            ? input.vguiGlyphDimsBuffer : input.positionBuffer;
        const VkDeviceSize rawOffGd = gdBuf.offset();
        const VkDeviceSize alignedOffGd = rawOffGd & ~(kAlignGd - 1);
        const VkDeviceSize deltaBytesGd = rawOffGd - alignedOffGd;
        if (hasVgui && input.vguiGlyphDimsBuffer.defined()) {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_VGUI_GLYPH_DIMS,
            DxvkBufferSlice(gdBuf.buffer(), alignedOffGd,
                            gdBuf.length() + deltaBytesGd));
          args.vguiGlyphDimsOffset += static_cast<uint32_t>(deltaBytesGd);
        } else {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_VGUI_GLYPH_DIMS,
            DxvkBufferSlice(gdBuf.buffer(), alignedOffGd,
                            std::min<VkDeviceSize>(gdBuf.length() + deltaBytesGd, 16)));
        }
      }

      // NV-DXVK [GPU per-instance bone base]: bind the COLOR1/I stream (or a
      // position-buffer placeholder when unused). Same SSBO 16-byte alignment fix
      // as the streams above — align the base down, then shift boneBaseByteOffset by
      // the delta (in BYTES) so the shader's loadUint16 still hits this instance's
      // COLOR1.y. Read only when INTERLEAVE_GEOMETRY_FLAG_BONE_BASE_FROM_BUFFER set.
      {
        constexpr VkDeviceSize kAlignBB = 16;
        const auto& bbBuf = hasBoneBase ? input.boneBaseBuffer : input.positionBuffer;
        const VkDeviceSize rawOffBB     = bbBuf.offset();
        const VkDeviceSize alignedOffBB = rawOffBB & ~(kAlignBB - 1);
        const VkDeviceSize deltaBytesBB = rawOffBB - alignedOffBB;
        if (hasBoneBase) {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_BASE,
            DxvkBufferSlice(bbBuf.buffer(), alignedOffBB, bbBuf.length() + deltaBytesBB));
          args.boneBaseByteOffset += static_cast<uint32_t>(deltaBytesBB);
        } else {
          ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_BONE_BASE,
            DxvkBufferSlice(bbBuf.buffer(), alignedOffBB,
                            std::min<VkDeviceSize>(bbBuf.length() + deltaBytesBB, 16)));
        }
      }

      if (hasTexcoordBounds) {
        ctx->bindResourceBuffer(INTERLEAVE_GEOMETRY_BINDING_TEXCOORD_BOUNDS_INPUT, input.texcoordBoundsBuffer);
      }

      ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

      ctx->pushConstants(0, sizeof(InterleaveGeometryArgs), &args);

      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, InterleaveGeometryShader::getShader());

      // [SpawnGeomDiag.Interleaver] Suspect 1: log wide-stride
      // (BSP stride>=24, i.e. positionStride>=6 dwords) GPU
      // interleave dispatches with the exact buffer/stride/offset
      // values the shader will see. Cross-reference vs the CPU's
      // [FloorTrace.aabb] for the same VS to spot any
      // posOff/posStride/color0Off mismatch that would scramble
      // the BLAS-input vertex layout for stride=24 BSP variants.
      // Cap at 256 per session — wide-stride dispatches are
      // bounded per map by the BSP material count.
      {
        static uint32_t sInterleaveWideStride = 0;
        if (args.positionStride >= 6u && sInterleaveWideStride < 256u) {
          ++sInterleaveWideStride;
          const uint32_t posBufOff = static_cast<uint32_t>(input.positionBuffer.offset());
          const uint32_t posBufLen = static_cast<uint32_t>(input.positionBuffer.length());
          const uint32_t posBufStrideBytes = static_cast<uint32_t>(input.positionBuffer.stride());
          const uint32_t color0BufOff = hasColor0 ? static_cast<uint32_t>(input.color0Buffer.offset()) : 0u;
          const uint32_t color0BufStrideBytes = hasColor0 ? static_cast<uint32_t>(input.color0Buffer.stride()) : 0u;
          Logger::info(str::format(
            "[SpawnGeomDiag.Interleaver] n=", sInterleaveWideStride,
            " posFmt=", uint32_t(args.positionFormat),
            " posStride_dw=", args.positionStride,
            " posOff_dw=", args.positionOffset,
            " color0Off_dw=", args.color0Offset,
            " color0Stride_dw=", args.color0Stride,
            " posNeedsUintRead=", (args.positionFormat == interleaver::SupportedVkFormats::VK_FORMAT_R32G32_UINT) ? 1 : 0,
            " hasColor0=", (hasColor0 ? 1 : 0),
            " hasNormals=", (hasNormals ? 1 : 0),
            " hasTexcoord=", (hasTexcoord ? 1 : 0),
            " hasBone=", (hasBoneTransform ? 1 : 0),
            " vCount=", input.vertexCount,
            " | posBuf bytes off=", posBufOff,
            " len=", posBufLen,
            " strideB=", posBufStrideBytes,
            " | color0Buf bytes off=", color0BufOff,
            " strideB=", color0BufStrideBytes,
            " | outStrideF=", args.outputStride,
            " flags=0x", std::hex, args.flags, std::dec));
        }
      }

      const VkExtent3D workgroups = util::computeBlockCount(VkExtent3D { input.vertexCount, 1, 1 }, VkExtent3D { 128, 1, 1 });
      ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);

    } else {
      float dst[kNumVerticesToProcessOnCPU * kMaxInterleavedComponents];

      GeometryBufferData inputData(input);

      // Don't need these in CPU path as GeometryBufferData handles the offset
      args.positionOffset = 0;
      args.normalOffset = 0;
      args.texcoordOffset = 0;
      args.color0Offset = 0;
      // NV-DXVK: CPU fallback path. The slang `interleave()` now also takes
      // a TEXCOORD1 (lightmap UV) source — for the CPU branch we don't
      // have one. Force texcoord1StrideFormat=0 (the off-sentinel that
      // replaces the dropped hasTexcoord1 bool); the gate inside
      // interleave() skips the read.
      args.texcoord1StrideFormat = 0;
      args.texcoord1Offset = 0;
      args.texcoordBoundsOffset = 0;

      // CPU path doesn't support bone transforms (GPU-only buffers).
      // Pass nullptr for bone buffers.
      // CPU path also doesn't capture the TEXCOORD3 SINT VGUI stream — clear
      // the flag bit so the slang gate at interleave_geometry.h:523 doesn't
      // try to read through nullVguiTexcoord3. Also clear the bone-related
      // flags since the bone buffers are nullptr — the slang gate would
      // otherwise dereference them.
      args.flags &= ~(INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE
                    | INTERLEAVE_GEOMETRY_FLAG_HAS_BONE_TRANSFORM
                    | INTERLEAVE_GEOMETRY_FLAG_HAS_BONE_WEIGHTS
                    | INTERLEAVE_GEOMETRY_FLAG_BONE_PER_VERTEX
                    | INTERLEAVE_GEOMETRY_FLAG_BONE_BASE_FROM_BUFFER);
      const float* nullBoneMatrix = nullptr;
      const uint32_t* nullBoneIndex = nullptr;
      const uint32_t* nullBoneWeight = nullptr;
      const float* nullTexcoord1 = nullptr;
      const uint32_t* nullVguiTexcoord3 = nullptr;
      const float* nullVguiGlyphDims = nullptr;
      const uint32_t* nullBoneBase = nullptr;  // CPU path: flag cleared, never read
      for (uint32_t i = 0; i < input.vertexCount; i++) {
        interleaver::interleave(i, dst, inputData.positionData, inputData.normalData, inputData.texcoordData, inputData.vertexColorData, nullBoneMatrix, nullBoneIndex, nullBoneWeight, nullTexcoord1, nullVguiTexcoord3, nullVguiGlyphDims, nullBoneBase, inputData.texcoordBoundsData, args);
      }

      ctx->writeToBuffer(output.buffer, 0, input.vertexCount * output.stride, dst);
    }

    uint32_t offset = 0;

    output.positionOffset = offset;
    offset += sizeof(float) * 3;

    if (input.normalBuffer.defined() || forceNormals) {
      output.hasNormals = true;
      output.normalOffset = offset;
      offset += sizeof(float) * 3;
    }

    if (input.texcoordBuffer.defined()) {
      output.hasTexcoord = true;
      output.texcoordOffset = offset;
      offset += sizeof(float) * 2;
    }

    // NV-DXVK: lightmap UV slot. Always immediately follows TEXCOORD0 in
    // the interleaved layout so surface_interaction can derive its
    // element index as (texcoordElementIndex + 2). Gated on the unified
    // canPlumbLightmapUv() check — when stride/format mismatch with
    // texcoord0 (or format isn't decode-able) we omit the slot entirely
    // so the shader's hasLightmap path stays off and doesn't read
    // uninitialized bytes at offset+8.
    if (input.canPlumbLightmapUv()) {
      output.hasTexcoord1 = true;
      output.texcoord1Offset = offset;
      offset += sizeof(float) * 2;
    }

    if (input.color0Buffer.defined()) {
      output.hasColor0 = true;
      output.color0Offset = offset;
      offset += sizeof(uint32_t);
    }

    // NV-DXVK: VGUI extras appended at the end of the per-vertex output by
    // interleave_geometry.h's INTERLEAVE_GEOMETRY_FLAG_VGUI_LAYOUT_ENABLE
    // block. Mirror the same gate (input.vguiLayoutEnable) and stride
    // contribution (8 floats) used in computeOptimalVertexStride and the
    // dispatchInterleaveGeometry flag-pack site.
    if (input.vguiLayoutEnable) {
      output.hasVgui = true;
      output.vguiOffset = offset;
      offset += sizeof(float) * 8;
    }

    if (hasTexcoordBounds) {
      output.hasTexcoordBounds = true;
      output.texcoordBoundsOffset = offset;
      offset += sizeof(uint32_t) * 2;
    }
  }

  float RtxGeometryUtils::computeMaxUVTileSize(const RasterGeometry& input, const Matrix4& objectToWorld) {
    ScopedCpuProfileZone();

    const void* pVertexData = input.positionBuffer.mapPtr((size_t)input.positionBuffer.offsetFromSlice());
    const uint32_t vertexCount = input.vertexCount;
    const size_t vertexStride = input.positionBuffer.stride();

    // R16G16_SFLOAT and other non-float32 texcoord formats cannot be safely read as Vector2 on the CPU.
    // The interleaver converts them to R32G32_SFLOAT on the GPU, but this function operates on raw
    // pre-interleave input geometry, so skip computation for unsupported formats.
    const VkFormat texFmt = input.texcoordBuffer.vertexFormat();
    if (texFmt != VK_FORMAT_R32G32_SFLOAT && texFmt != VK_FORMAT_R32G32B32_SFLOAT && texFmt != VK_FORMAT_R32G32B32A32_SFLOAT) {
      return NAN;
    }

    const void* pTexcoordData = input.texcoordBuffer.mapPtr((size_t)input.texcoordBuffer.offsetFromSlice());
    const size_t texcoordStride = input.texcoordBuffer.stride();

    const void* pIndexData = input.indexBuffer.mapPtr((size_t)input.indexBuffer.offsetFromSlice());
    const uint32_t indexCount = input.indexCount;
    const size_t indexStride = input.indexBuffer.stride();

    if (pVertexData == nullptr || pTexcoordData == nullptr) {
      return NAN;
    }

    float maxUvTileSizeSqr = 0.f;
    const uint8_t* pVertex = static_cast<const uint8_t*>(pVertexData);
    const uint8_t* pTexcoord = static_cast<const uint8_t*>(pTexcoordData);
    switch (input.topology) {
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST:
      if (input.indexCount > 0 && pIndexData != nullptr) {
        maxUvTileSizeSqr = calcMaxUvTileSizeSqrIndexed(indexCount, objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride, pIndexData, indexStride);
      } else {
        maxUvTileSizeSqr = calcMaxUvTileSizeSqrTriangles(vertexCount, objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride);
      }
      break;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP:
      maxUvTileSizeSqr = calcMaxUvTileSizeSqrTriangleStrip(vertexCount, objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride);
      break;
    case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
      maxUvTileSizeSqr = calcMaxUvTileSizeSqrTriangleFan(vertexCount, objectToWorld, pVertex, vertexStride, pTexcoord, texcoordStride);
      break;
    default:
      ONCE(Logger::err("computeMaxUVTileSize: unsupported topology"));
      return 0;
    }

    return std::sqrtf(maxUvTileSizeSqr);
  }

  void RtxGeometryUtils::dispatchSmoothNormals(const Rc<DxvkContext>& ctx, const RasterGeometry& input, RaytraceGeometry& geo) {
    ScopedGpuProfileZone(ctx, "smoothNormals");

    if (!geo.positionBuffer.defined() || !geo.indexBuffer.defined() || !geo.normalBuffer.defined()) {
      ONCE(Logger::warn("dispatchSmoothNormals: geometry missing required buffers (position, index, or normal)"));
      return;
    }

    const uint32_t numTriangles = geo.calculatePrimitiveCount();
    if (numTriangles == 0 || geo.vertexCount == 0) {
      return;
    }

    // Compute hash table size as next power-of-two >= numVertices * 4 (load factor < 0.25)
    uint32_t hashTableSize = std::max(geo.vertexCount * 4u, 256u);
    hashTableSize--;
    hashTableSize |= hashTableSize >> 1;
    hashTableSize |= hashTableSize >> 2;
    hashTableSize |= hashTableSize >> 4;
    hashTableSize |= hashTableSize >> 8;
    hashTableSize |= hashTableSize >> 16;
    hashTableSize++;

    SmoothNormalsArgs params {};
    params.indexStride = (geo.indexBuffer.indexType() == VK_INDEX_TYPE_UINT16) ? 2 : 4;
    params.numTriangles = numTriangles;
    params.numVertices = geo.vertexCount;
    params.useShortIndices = (geo.indexBuffer.indexType() == VK_INDEX_TYPE_UINT16) ? 1 : 0;
    params.phase = 0;
    params.hashTableSize = hashTableSize;

    assert(geo.vertexCount == input.vertexCount);

    // Decide whether to use the CPU path.  The input raster buffers must be host-visible
    // and not pending GPU write.  For small meshes the CPU path avoids GPU dispatch overhead.
    // NV-DXVK: it also reads positions as plain floats, which TF2's packed R32G32_UINT ones are not.
    const VkFormat positionFormat = input.positionBuffer.vertexFormat();
    const bool mustUseGPU = input.indexBuffer.mapPtr() == nullptr || input.positionBuffer.mapPtr() == nullptr
      || (positionFormat != VK_FORMAT_R32G32B32_SFLOAT && positionFormat != VK_FORMAT_R32G32B32A32_SFLOAT);
    const bool pendingGpuWrite = input.positionBuffer.isPendingGpuWrite() || input.indexBuffer.isPendingGpuWrite();

    const uint32_t kMaxTrianglesForCPU = 512;
    const bool useCPU = numTriangles <= kMaxTrianglesForCPU && !pendingGpuWrite && !mustUseGPU;

    if (useCPU) {
      // --- CPU path: uses the same shared functions as the GPU shader ---
      const float* srcPosition = reinterpret_cast<const float*>(input.positionBuffer.mapPtr(0));
      const uint32_t* srcIndex = reinterpret_cast<const uint32_t*>(input.indexBuffer.mapPtr(0));

      // Remap offsets to the raster input buffers
      params.positionOffset = input.positionBuffer.offsetFromSlice();
      params.positionStride = input.positionBuffer.stride();
      params.normalOffset = 0; // CPU output writes per-vertex via writeToBuffer, so offset/stride handled externally
      params.normalStride = 0; 
      params.indexOffset = input.indexBuffer.offsetFromSlice();

      // Allocate and zero the hash table on the CPU
      std::vector<int32_t> hashTable(hashTableSize * 4, 0);

      // Phase 1: Accumulate face normals (shared function)
      for (uint32_t tri = 0; tri < numTriangles; tri++) {
        smoothNormalsAccumulate(tri, srcPosition, srcIndex, hashTable.data(), params);
      }

      // Phase 2: Scatter & normalize — writes encoded normals to the GPU buffer
      float dstNormal;
      for (uint32_t v = 0; v < geo.vertexCount; v++) {
        smoothNormalsScatter(v, srcPosition, &dstNormal, hashTable.data(), params);
        ctx->writeToBuffer(geo.normalBuffer.buffer(), geo.normalBuffer.offsetFromSlice() + v * geo.normalBuffer.stride(), sizeof(dstNormal),  &dstNormal);
      }
    } else {
      // --- GPU path ---
      params.positionOffset = geo.positionBuffer.offsetFromSlice();
      params.positionStride = geo.positionBuffer.stride();
      params.normalOffset = geo.normalBuffer.offsetFromSlice();
      params.normalStride = geo.normalBuffer.stride();
      params.indexOffset = geo.indexBuffer.offsetFromSlice();

      // Sub-allocate from a pooled device-local buffer for the hash table (4 ints per entry: tag + 3 normal components)
      const VkDeviceSize hashBufSize = hashTableSize * 4 * sizeof(int);
      DxvkBufferSlice hashTableSlice = m_pSmoothNormalsHashData->alloc(16, hashBufSize);

      ctx->bindResourceBuffer(SMOOTH_NORMALS_BINDING_POSITION_RO, DxvkBufferSlice(geo.positionBuffer.buffer()));
      ctx->bindResourceBuffer(SMOOTH_NORMALS_BINDING_NORMAL_RW, DxvkBufferSlice(geo.normalBuffer.buffer()));
      ctx->bindResourceBuffer(SMOOTH_NORMALS_BINDING_INDEX_INPUT, DxvkBufferSlice(geo.indexBuffer.buffer()));
      ctx->bindResourceBuffer(SMOOTH_NORMALS_BINDING_HASH_TABLE, hashTableSlice);

      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, SmoothNormalsShader::getShader());
      ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

      const VkExtent3D vertexWorkgroups = util::computeBlockCount(VkExtent3D { params.numVertices, 1, 1 }, VkExtent3D { 128, 1, 1 });
      const VkExtent3D triangleWorkgroups = util::computeBlockCount(VkExtent3D { params.numTriangles, 1, 1 }, VkExtent3D { 128, 1, 1 });

      // Clear the hash table slice to zero using vkCmdFillBuffer
      ctx->clearBuffer(hashTableSlice.buffer(), hashTableSlice.offset(), hashBufSize, 0);

      // Phase 1: Accumulate area-weighted face normals into hash table by position
      params.phase = 1;
      ctx->pushConstants(0, sizeof(SmoothNormalsArgs), &params);
      ctx->dispatch(triangleWorkgroups.width, triangleWorkgroups.height, triangleWorkgroups.depth);

      // Phase 2: Each vertex reads its smoothed normal from hash table, normalizes, writes encoded output
      params.phase = 2;
      ctx->pushConstants(0, sizeof(SmoothNormalsArgs), &params);
      ctx->dispatch(vertexWorkgroups.width, vertexWorkgroups.height, vertexWorkgroups.depth);
    }

    // Smooth normals always outputs octahedral-encoded normals (single R32_UINT per vertex).
    // Update the buffer format metadata so downstream readers (surface_interaction, skinning)
    // correctly decode the normals.
    geo.normalBuffer.setVertexFormat(VK_FORMAT_R32_UINT);
  }
}
