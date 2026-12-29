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
#include "rtx/pass/post_fx/post_fx.h"

// A sheet of the game's heat haze. Does what its vertex shaders for these do (69497667, 01531065, 8aaa3808 and the
// other 32 that go with a RefractTexture).

layout(binding = POST_FX_HAZE_SHEET_VERTICES)
ByteAddressBuffer Vertices;

layout(binding = POST_FX_HAZE_SHEET_INDICES)
ByteAddressBuffer Indices;

layout(binding = POST_FX_HAZE_SHEET_CONSTANTS)
StructuredBuffer<float4> Constants;

layout(push_constant)
ConstantBuffer<HazeSheetArgs> cb;

float3 transform(uint row, float3 p)
{
  const float4 q = float4(p, 1.0);
  return float3(dot(Constants[row], q), dot(Constants[row + 1], q), dot(Constants[row + 2], q));
}

[shader("vertex")]
float4 main(
  uint vertexId : SV_VertexID,
  out float4 texcoord : TEXCOORD0,
  out float4 color : COLOR0) : SV_Position
{
  const uint at = cb.firstIndex + vertexId;
  uint index;
  if (cb.indexStride == 2)
  {
    index = (Indices.Load((at >> 1) * 4) >> ((at & 1) * 16)) & 0xffff;
  }
  else
  {
    index = Indices.Load(at * 4);
  }
  const uint base = index * cb.vertexStride;

  float3 position;
  if ((cb.flags & HAZE_SHEET_PACKED_POSITIONS) != 0)
  {
    const uint2 raw = Vertices.Load2(base + cb.positionOffset);
    position = float3(raw.x & 0x1fffff, (raw.x >> 21) | ((raw.y & 0x3ff) << 11), raw.y >> 10) / 1024.0 - float3(1024.0, 1024.0, 2048.0);
  }
  else
  {
    position = asfloat(Vertices.Load3(base + cb.positionOffset));
  }

  // To the camera, which stands in the middle of the game's numbers.
  if ((cb.flags & HAZE_SHEET_BONES) != 0)
  {
    float2 weight;
    if ((cb.flags & HAZE_SHEET_PACKED_WEIGHTS) != 0)
    {
      const int raw = int(Vertices.Load(base + cb.weightOffset));
      weight = (float2((raw << 16) >> 16, raw >> 16) + 1.0) / 32768.0;
    }
    else
    {
      weight = asfloat(Vertices.Load2(base + cb.weightOffset));
    }
    const uint bones = Vertices.Load(base + cb.boneOffset);
    const uint first = cb.row + 20;
    position = transform(first + (bones & 0xff) * 3, position) * weight.x
             + transform(first + ((bones >> 8) & 0xff) * 3, position) * weight.y
             + transform(first + ((bones >> 16) & 0xff) * 3, position) * (1.0 - weight.x - weight.y)
             - Constants[cb.row + 4].xyz;
  }
  else
  {
    position = transform(cb.row + 5, position);
  }

  float2 uv;
  if ((cb.flags & HAZE_SHEET_PACKED_TEXCOORDS) != 0)
  {
    uv = float2(int2(Vertices.Load2(base + cb.texcoordOffset) >> 3) - 0x10000000) / 16384.0;
  }
  else
  {
    uv = asfloat(Vertices.Load2(base + cb.texcoordOffset));
  }
  const uint material = cb.row + 8;
  const float4 m0 = Constants[material], m1 = Constants[material + 1], m2 = Constants[material + 2];
  texcoord = float4(dot(uv, m0.xy) + m1.x, dot(uv, m0.zw) + m1.y, dot(uv, m1.zw) + m2.z, dot(uv, m2.xy) + m2.w);

  color = float4((Vertices.Load(base + cb.colorOffset) >> uint4(0, 8, 16, 24)) & 0xff) / 255.0;
  if ((cb.flags & HAZE_SHEET_SQUARED_COLORS) != 0)
  {
    color.rgb *= color.rgb * 4.0;
  }

  const float4 p = float4(position, 1.0);
  return float4(dot(Constants[cb.row], p), dot(Constants[cb.row + 1], p), dot(Constants[cb.row + 2], p), dot(Constants[cb.row + 3], p));
}
