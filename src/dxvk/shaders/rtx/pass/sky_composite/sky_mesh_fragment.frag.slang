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
#include "rtx/pass/composite/engine_fog.slangh"

layout(binding = SKY_MESH_ALBEDO_TEXTURE)
Sampler2D<float4> AlbedoTexture;

layout(binding = SKY_MESH_EMISSIVE_TEXTURE)
Sampler2D<float4> EmissiveTexture;

layout(binding = SKY_MESH_FOG_BUFFER)
ByteAddressBuffer Fog;

layout(push_constant)
ConstantBuffer<SkyMeshArgs> cb;

struct FragmentInput
{
  float4 position : SV_Position;
  float2 texcoord : TEXCOORD0;
  float3 ray : TEXCOORD1;
  float4 color : COLOR0;
  float2 rawTexcoord : TEXCOORD2;
};

bool passesAlphaTest(float alpha)
{
  if (!cb.drawParameters.z)
  {
    return true;
  }

  float reference = asfloat(cb.vertexParameters.x);
  switch (cb.drawParameters.w)
  {
  case 0: return false;
  case 1: return alpha < reference;
  case 2: return alpha == reference;
  case 3: return alpha <= reference;
  case 4: return alpha > reference;
  case 5: return alpha != reference;
  case 6: return alpha >= reference;
  default: return true;
  }
}

// The game's unlit shaders, as SkyModel (rtx_sky_compositor.h) has it.
float4 gameSky(FragmentInput input)
{
  const uint first = (cb.drawParameters.x + 2) * 4;
  const vec4 tint = asfloat(Fog.Load4(first * 16));
  const vec4 maskUv = asfloat(Fog.Load4((first + 1) * 16));
  const vec4 maskMove = asfloat(Fog.Load4((first + 2) * 16));
  const vec4 fade = asfloat(Fog.Load4((first + 3) * 16));
  const vec4 edge = asfloat(Fog.Load4((first + 4) * 16));

  const float4 albedo = AlbedoTexture.Sample(input.texcoord);
  const float2 maskAt = float2(dot(input.rawTexcoord, maskUv.xy), dot(input.rawTexcoord, maskUv.zw)) + maskMove.xy;
  const float mask = EmissiveTexture.Sample(maskAt).x;
  const float3 normal = cross(ddx(input.ray), ddy(input.ray));
  if (!passesAlphaTest(albedo.a))
  {
    discard;
  }

  const float distance = length(input.ray);
  const float facing = abs(dot(normal, input.ray)) / max(length(normal) * distance, 1e-20);
  const float alpha = albedo.a * tint.a * input.color.a * mask * saturate(distance * fade.x + fade.y)
    * max(0.0, lerp(edge.y, edge.z, pow(saturate(1.0 - facing), edge.x)));

  vec4 k[5];
  for (uint i = 0; i < 5; ++i)
  {
    k[i] = asfloat(Fog.Load4((cb.fogRow + i) * 16));
  }
  const vec4 fog = evalEngineFog(k[0], k[1], k[2], k[3], k[4], input.ray, 0.0);
  // The fog comes before the opacity: as thin as a cloud is, so thin is the fog on it.
  float3 color = albedo.rgb * tint.rgb * input.color.rgb;
  if (k[4].w > 0.0)   // c_maxLightingValue: the painted sun is brighter than the game lets it be
  {
    color *= k[4].w / max(k[4].w, max(color.r, max(color.g, color.b)));
  }
  color = lerp(color, fog.rgb * maskMove.z, fog.a);
  return float4(cb.colorOffsetAndFlags.y != 0 ? color * alpha : color, alpha);
}

[shader("fragment")]
float4 main(FragmentInput input) : SV_Target0
{
  if (cb.fogRow != 0)
  {
    return gameSky(input);
  }
  float4 albedo = AlbedoTexture.Sample(input.texcoord);
  float4 output = albedo * cb.albedoOpacity * input.color;
  if (!passesAlphaTest(output.a))
  {
    discard;
  }

  float3 emissiveColor =
    EmissiveTexture.Sample(input.texcoord).rgb *
    cb.emissiveColorAndIntensity.rgb;
  output.rgb +=
    emissiveColor *
    cb.emissiveColorAndIntensity.a *
    input.color.rgb;
  if (cb.colorOffsetAndFlags.y)
  {
    output.rgb *= output.a;
  }
  return output;
}
