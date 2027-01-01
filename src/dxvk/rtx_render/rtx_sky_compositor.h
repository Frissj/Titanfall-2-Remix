/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

#include <array>
#include <vector>

#include "../dxvk_buffer.h"
#include "../dxvk_constant_state.h"
#include "../../util/util_matrix.h"

#include "rtx_common_object.h"
#include "rtx_engine_fog.h"
#include "rtx_types.h"

namespace dxvk {

class RtxContext;
struct DomeLight;
struct ExternalDrawState;
struct MaterialData;
struct RtxSkyCompositorTestAccess;

// One solid of the game's 3D skybox that has its light painted in, such as the dome. Drawn into the sky probe, which lights
// the rays that never reach it: the path tracer shows it as geometry.
struct SkyModel {
  RasterBuffer positions, texcoords, colors, indices;   // colors: optional
  uint32_t indexCount = 0;
  Matrix4 objectToWorld, textureTransform;
  Rc<DxvkImageView> texture;
  // What the game's unlit shaders do besides; uvs in the texture's own coordinates, distances in the skybox's units:
  //   colour  = fog(texture * tint * vertex colour)
  //   opacity = texture.a * tint.a * vertex alpha * mask * saturate(distance * fade[0] + fade[1])
  //           * max(0, lerp(edge[1], edge[2], (1 - |N.V|)^edge[0]))
  Rc<DxvkImageView> mask;            // optional
  Vector4 tint { 1.f, 1.f, 1.f, 1.f };
  float maskUv[4] = { 1.f, 0.f, 0.f, 1.f }, maskMove[2] = {};   // the move is per second, as textureTransform's is
  float fade[2] = { 0.f, 1.f }, edge[3] = { 1.f, 1.f, 1.f };
  float fogColour = 1.f;             // how much of the fog's colour shows; none on what only adds light
  DxvkBlendMode blendMode;
  bool alphaTestEnabled = false;
  VkCompareOp alphaTestCompareOp = VK_COMPARE_OP_ALWAYS;
  uint8_t alphaTestReferenceValue = 0;
};

struct SkyMeshDraw {
  Matrix4 objectToWorld;
  DxvkBlendMode blendMode {
    VK_FALSE,
    VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_ZERO,
    VK_BLEND_OP_ADD,
    VK_BLEND_FACTOR_ONE,
    VK_BLEND_FACTOR_ZERO,
    VK_BLEND_OP_ADD,
    VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
  };
  const DxvkBufferSlice* vertexBuffer = nullptr;
  const DxvkBufferSlice* indexBuffer = nullptr;
  const MaterialData* material = nullptr;
  const SkyModel* model = nullptr;   // in place of the material
  const std::vector<Matrix4>* instancesToObject = nullptr;
  uint32_t vertexCount = 0;
  uint32_t vertexStride = 0;
  uint32_t indexStride = 4;
  uint32_t positionOffset = 0;
  uint32_t texcoordOffset = 0;
  uint32_t colorOffset = 0;
  VkCompareOp alphaTestCompareOp = VK_COMPARE_OP_ALWAYS;
  uint8_t alphaTestReferenceValue = 0;
  bool indexed = false;
  bool alphaTestEnabled = false;
  bool doubleSided = false;
};

class RtxSkyCompositor : public CommonDeviceObject {
public:
  explicit RtxSkyCompositor(DxvkDevice* device);

  void rasterizePrimarySkyMesh(
    RtxContext* ctx,
    const ExternalDrawState& skyDraw);
  void rasterizeSkyProbeSkyMesh(
    RtxContext* ctx,
    const ExternalDrawState& skyDraw);
  void rasterizeSkyMeshes(
    RtxContext* ctx,
    const std::vector<SkyMeshDraw>& skyDraws);
  void rasterizeDome(
    RtxContext* ctx,
    const DomeLight& dome);
  // Into some of the six faces, as seen from cameraPosition and through the game's fog.
  void rasterizeSkyModels(
    RtxContext* ctx,
    const std::vector<SkyModel>& models,
    const std::array<Rc<DxvkImageView>, 6>& targets,
    uint32_t firstFace,
    uint32_t faceCount,
    const Vector3& cameraPosition,
    const EngineFog::Params& fog,
    float gameTime);

private:
  friend struct RtxSkyCompositorTestAccess;

  std::vector<SkyMeshDraw> makeSkyMeshDraws(
    RtxContext* ctx,
    const ExternalDrawState& skyDraw);
  void createTransformBuffer(RtxContext* ctx, const std::vector<Matrix4>& transforms);
  void rasterizeSkyMeshesToTarget(
    RtxContext* ctx,
    const SkyMeshDraw* skyDraws,
    size_t skyDrawCount,
    const Rc<DxvkImageView>& projectedTarget = nullptr,
    const Matrix4* worldToProjection = nullptr,
    const EngineFog::Params* fog = nullptr);
  void rasterizeSkyProbeSkyMesh(
    RtxContext* ctx,
    const ExternalDrawState& skyDraw,
    const std::array<Rc<DxvkImageView>, 6>& targets);
  void rasterizeSkyProbeSkyMeshes(
    RtxContext* ctx,
    const SkyMeshDraw* skyDraws,
    size_t skyDrawCount,
    const std::array<Rc<DxvkImageView>, 6>& targets);
  void rasterizeDomeToTarget(
    RtxContext* ctx,
    const DomeLight& dome,
    const Rc<DxvkImageView>& output,
    const Matrix4& projectionToWorld,
    const Vector3& cameraPosition);

  Rc<DxvkBuffer> m_transformBuffer;
  float m_gameTime = 0.f;
};

}
