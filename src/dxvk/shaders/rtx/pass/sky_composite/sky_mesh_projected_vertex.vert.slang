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
#include "sky_mesh.h"
#include "rtx/utility/shader_types.slangh"

layout(binding = SKY_MESH_VERTEX_BUFFER)
ByteAddressBuffer Vertices;

layout(binding = SKY_MESH_INDEX_BUFFER)
ByteAddressBuffer Indices;

layout(binding = SKY_MESH_TRANSFORM_BUFFER)
StructuredBuffer<mat4> ObjectToProjectionTransforms;

layout(push_constant)
ConstantBuffer<SkyMeshArgs> cb;

[shader("vertex")]
float4 main(
  uint vertexId : SV_VertexID,
  uint instanceId : SV_InstanceID,
  out float2 texcoord : TEXCOORD0,
  out float3 ray : TEXCOORD1,
  out float4 color : COLOR0,
  out float2 rawTexcoord : TEXCOORD2) : SV_Position
{
  uint sourceVertex = vertexId;
  // Indexed draws read the vertex index from the index buffer.
  if (cb.drawParameters.y)
  {
    uint indexStride = cb.colorOffsetAndFlags.z;
    uint byteOffset = vertexId * indexStride;
    uint packedIndex = Indices.Load(byteOffset & ~3u);
    uint indexMask = indexStride == 1 ? 0xffu
      : (indexStride == 2 ? 0xffffu : 0xffffffffu);
    sourceVertex = (packedIndex >> ((byteOffset & 3u) * 8u)) & indexMask;
  }
  uint base = sourceVertex * cb.vertexParameters.y;

  uint3 rawPosition = Vertices.Load3(base + cb.vertexParameters.z);
  float3 objectPosition = asfloat(rawPosition);
  if ((cb.vertexFlags & 1) != 0)
  {
    objectPosition = float3(
      rawPosition.x & 0x1fffff,
      (rawPosition.x >> 21) | ((rawPosition.y & 0x3ff) << 11),
      rawPosition.y >> 10) / 1024.0 - float3(1024.0, 1024.0, 2048.0);
  }
  texcoord = asfloat(
    Vertices.Load2(base + cb.vertexParameters.w));
  color = cb.colorOffsetAndFlags.x == 0xffffffffu ? float4(1.0) : unpackUnorm4x8(
    Vertices.Load(base + cb.colorOffsetAndFlags.x)).bgra;
  if ((cb.vertexFlags & 2) != 0)
  {
    color = color.bgra;
  }
  rawTexcoord = texcoord;
  ray = float3(0.0);
  if (cb.fogRow != 0)
  {
    texcoord = float2(dot(texcoord, cb.uvTurn.xy), dot(texcoord, cb.uvTurn.zw)) + cb.uvMove;
    ray = mul(
      ObjectToProjectionTransforms[cb.drawParameters.x + 1],
      float4(objectPosition, 1.0)).xyz;
  }
  return mul(
    ObjectToProjectionTransforms[cb.drawParameters.x + instanceId],
    float4(objectPosition, 1.0));
}
