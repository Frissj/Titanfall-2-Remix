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

// A sheet of the game's heat haze (PS 2abe8f9a, 5fccd04f, 6557a57e, 756ea2ec, 781115a5, 8dab3ea4, cad3b9c0, cbea8e28,
// d43520fb, f6d55bcf). Those draw the picture behind them, bent and tinted. This writes down where each pixel looks and its
// tint, and post_fx_heat_haze does the same to Remix's picture.
// Left out: the game's fog over the sheet, which Remix's picture already has, and the blur of c_halfPixelOffset, four looks
// about the same place.

layout(binding = POST_FX_HAZE_SHEET_CONSTANTS)
StructuredBuffer<float4> Constants;

layout(binding = POST_FX_HAZE_SHEET_NORMAL_0_INPUT)
Sampler2D<float4> Normal0;

layout(binding = POST_FX_HAZE_SHEET_NORMAL_1_INPUT)
Sampler2D<float4> Normal1;

layout(binding = POST_FX_HAZE_SHEET_OPACITY_INPUT)
Sampler2D<float4> Opacity;

layout(push_constant)
ConstantBuffer<HazeSheetArgs> cb;

struct FragmentOutput
{
  float4 uv : SV_Target0;     // times the tint, as one blend serves both
  float4 tint : SV_Target1;
};

[shader("fragment")]
FragmentOutput main(
  float4 pixel : SV_Position,
  float4 texcoord : TEXCOORD0,
  float4 color : COLOR0)
{
  const uint material = cb.row + 8;
  const float4 m3 = Constants[material + 3];   // c_refractTint, c_refractScale

  const float4 n0 = Normal0.Sample(texcoord.xy);
  float3 n = n0.xyz * Constants[material + 5].yzw + Constants[material + 6].xyz;
  if ((cb.flags & HAZE_SHEET_SECOND_NORMAL) != 0)
  {
    const float3 n1 = Normal1.Sample(texcoord.zw).xyz * Constants[material + 9].yzw + Constants[material + 10].xyz;
    n = float3(n.xy * n1.z + n1.xy * n.z, n.z * n1.z);
  }
  const float alpha = (cb.flags & HAZE_SHEET_OPACITY) != 0 ? Opacity.Sample(texcoord.xy).x : n0.a;

  const float2 bend = n.xy * (rsqrt(max(dot(n, n), 1e-12)) * alpha * m3.w * color.a);
  const float2 uv = saturate(pixel.xy * cb.invTargetSize + bend * cb.refractScale);
  const float3 tint = lerp(float3(1.0), m3.xyz * color.rgb, color.a);

  FragmentOutput output;
  output.uv = float4(uv * tint.rg, 0.0, alpha);
  output.tint = float4(tint, alpha);
  return output;
}
