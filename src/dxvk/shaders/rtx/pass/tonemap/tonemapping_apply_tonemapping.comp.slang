/*
* Copyright (c) 2022-2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx/pass/tonemap/tonemapping.slangh"
#include "rtx/pass/tonemap/tonemap_operators.slangh"
#include "rtx/pass/psdt/psdt_transform.slangh"
#include "rtx/utility/math.slangh"
#include "rtx/utility/color.slangh"
#include "rtx/utility/shared_constants.h"

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_COLOR_INPUT)]]
RWTexture2D<float4> InColorBuffer;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_TONE_CURVE_INPUT)]]
Sampler1D<float> InToneCurve;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_EXPOSURE_INPUT)]]
RWTexture1D<float> InExposure;

[[vk::binding(TONEMAPPING_APPLY_TONEMAPPING_COLOR_OUTPUT)]]
RWTexture2D<float4> OutColorBuffer;

// NV-DXVK [PSDT]: the three adaptation fields - body (the multi-scale
// adaptation pyramid), source (the glare kernel, per channel) and illuminant
// (the measured local white point) - plus the frame's AdaptationState. All
// mipped, all always bound; only read when the PerceptualTF2 operator is
// selected.
[[vk::binding(TONEMAPPING_APPLY_PSDT_FIELD_INPUT)]]
Sampler2D PsdtField;

[[vk::binding(TONEMAPPING_APPLY_PSDT_SOURCE_INPUT)]]
Sampler2D PsdtSource;

[[vk::binding(TONEMAPPING_APPLY_PSDT_ILLUM_INPUT)]]
Sampler2D PsdtIlluminant;

[[vk::binding(TONEMAPPING_APPLY_PSDT_STATE_INPUT)]]
RWTexture1D<float> PsdtState;

// The game's color correction, as its final post shader does it: a 32^3 volume addressed by the
// tonemapped colour in sRGB, holding linear results. Only on the kinds of surface that were asked for.
[[vk::binding(TONEMAPPING_APPLY_ENGINE_VOLUME_INPUT)]]
Sampler3D<float4> EngineColorVolume;

// GeometryFlags of the primary surface, at the resolution before upscaling.
[[vk::binding(TONEMAPPING_APPLY_SHARED_FLAGS_INPUT)]]
Texture2D<uint16_t> SharedFlags;

layout(push_constant)
ConstantBuffer<ToneMappingApplyToneMappingArgs> cb;

float lumaAverage(float3 color) 
{
  return dot(color, float3(1.f / 3.f));
}

float3 setSaturationAverage(float3 color, float saturation) 
{
  return mix(float3(lumaAverage(color)), color, saturation);
}

// Photographic Tone Reproduction for Digital Images
// http://www.cs.utah.edu/~reinhard/cdrom/tonemap.pdf
float3 reinhardToneMapper(float3 inputColor) 
{
  float inputLuminance = calcBt709Luminance(inputColor);
  
  // (Eq. 4) Scale the luminance down to compress bright highlights to representable LDR values
  float outputLuminance = inputLuminance / (1.0f + inputLuminance);
  
  // (Not Reinhard Operator) Make the curve S-shaped to boost shadow contrast
  // Should only activate when outputLuminance < e^gToneMappingShadowContrastEnd
  outputLuminance *= pow(min(1.0f, outputLuminance * exp(-cb.shadowContrastEnd)), cb.shadowContrast);
  
  // Apply output luminance to the input
  return inputColor * (outputLuminance / inputLuminance);  
}

// Heji and Burgess-Dawson tone curve, from
// http://filmicworlds.com/blog/filmic-tonemapping-operators/
float3 filmicToneMapper(float3 inputColor) 
{
  float3 x = max(float3(0), inputColor - float3(0.004));
  x = (x * (6.2f * x + 0.5f)) / (x * (6.2f * x + 1.7f) + 0.06f);
  
  return pow(x, float3(2.2));
}


// Dynamic tone mapper based on Eilertsen, Mantiuk, and Unger's paper
// *Real-time noise-aware tone mapping*. Applies a luminance-based tone 
// curve and then applies filmic saturation emulation.
float3 dynamicToneMapper(float3 inputColor) 
{
  // Calculate luminance of color, and avoid values that would result in computing the log of 0:
  float luminance = max(calcBt709Luminance(inputColor), exp2(cb.toneCurveMinStops));
  
  // Map to the space the tone curve uses:
  const float logLuminance = log2(luminance);
  const float biasedLuminance = (logLuminance - cb.toneCurveMinStops) / (cb.toneCurveMaxStops - cb.toneCurveMinStops);
  
  // We can now use the sampler to perform linear interpolation!
  // Note that we're doing this on a log-log chart of the tone curve.
  const float outLogLuminance = InToneCurve.SampleLevel(biasedLuminance, 0).r;  
  float outLuminance = exp2(outLogLuminance);
    
  // Apply the luminance shift to the color:
  float3 mappedColor = inputColor * outLuminance / luminance;
  
  return mappedColor;
}

float3 applyToneMapping(float3 color, uint2 pixelPosition)
{
  color *= getExposure(InExposure, cb.enableAutoExposure, cb.exposureFactor);

  if (cb.toneMappingEnabled != 0)
  {
    if (cb.tonemapOperator == tonemapOperatorPerceptualTF2)
    {
      // NV-DXVK [PSDT]: the Perceptual Scene Display Transform. Handled here
      // rather than in applyForkTonemap because it is not a pure function of
      // one pixel - it reads the frame's adaptation state and a multi-scale
      // adaptation field, which is the entire point of it. Colour grading,
      // sRGB and dither below still run; ACES finalize and the tuning-mode
      // split are bypassed exactly as for the other operators.
      const float2 uv = (float2(pixelPosition) + 0.5f) / float2(imageSize(InColorBuffer));
      color = psdtApply(color, uv, PsdtField, PsdtSource, PsdtIlluminant, PsdtState);
    }
    else if (cb.tonemapOperator != tonemapOperatorNone)
    {
      // NV-DXVK [tonemap operators]: a selected fork operator (Psycho17 / GT7 /
      // Hable / Reinhard / AgX) replaces Remix's native dynamic tone curve. The operator consumes
      // the post-exposure linear color and returns linear [0,1]; the color
      // grading + sRGB + dither stages below still run. finalizeWithACES and the
      // tuning-mode debug split are bypassed in operator mode.
      color = applyForkTonemap(cb.tonemapOperator, color);
    }
    else if (cb.debugMode == 0)
    {
      // Normal tone mapping
      color = dynamicToneMapper(color);

      if (cb.finalizeWithACES)
      {
        color = ACESFilm(color, cb.useLegacyACES);
      }
    }
    else
    {
      // Debug mode
      float2 texCoord = pixelPosition / float2(imageSize(InColorBuffer));
      
      // Show tonemapped result on one side of screen
      if (texCoord.x > 0.475f) 
      {
        color = dynamicToneMapper(color);
      }
      
      // Plot the tone curve
      float histogramValue = InToneCurve.SampleLevel(texCoord.x, 0).r;
      
      // Division by 15.5876 makes it so that the bottom of the screen corresponds to a value of 1/255 on an 8-bit sRGB monitor, 
      // and the top of the screen corresponds to a value of 255/255 
      const float curveScale = 0.5; // additional scale to display a wider range of curve values
      float plotValue = 1.0 + histogramValue * curveScale / 15.5876; // 15.5876 = log_2(255^2.2)
      plotValue = 1.0f - plotValue / 1.0;  // Reverse Y coordinate to plot from bottom-up of the image
      float width = 0.01f;
      
      if (texCoord.y >= plotValue - width/2 && texCoord.y <= plotValue + width/2) 
      {
        color = mix(color, float3(1.0f, 1.0f, 1.0f), 0.5f);
      }
    }
  }
  
  if (cb.colorGradingEnabled > 0)
  {
    color = colorGrading(color, cb.colorBalance, cb.contrast, cb.saturation);
  }

  // sRGB conversion and dithering are now performed by the final output pass,
  // which runs after all post-process effects (lens effects, etc.).
  return color;
}

float isWanted(int2 pixel, int2 size)
{
  const uint flags = SharedFlags.Load(int3(clamp(pixel, int2(0), size - 1), 0));
  const uint group = GEOMETRY_FLAGS_IS_SKY_CAMERA(flags) ? engineColorsOnSky
                   : (flags & GEOMETRY_FLAGS_VIEW_MODEL) != 0 ? engineColorsOnGun
                   : engineColorsOnWorld;
  return (cb.engineColors.groups & group) != 0 ? 1.0f : 0.0f;
}

float3 applyEngineColors(const float3 before, const uint2 threadId)
{
  if (cb.engineColors.weight <= 0.0f)
  {
    return before;
  }

  uint2 flagsSize;
  SharedFlags.GetDimensions(flagsSize.x, flagsSize.y);

  // The camera moves by a part of a pixel every frame, and the upscaler takes that out of the picture: do so here too.
  const float2 at = (float2(threadId) + 0.5f) / float2(imageSize(OutColorBuffer)) * float2(flagsSize) + cb.engineColors.jitter - 0.5f;
  const int2 corner = int2(floor(at));
  const float2 part = at - float2(corner);
  const float wanted = lerp(
    lerp(isWanted(corner, int2(flagsSize)), isWanted(corner + int2(1, 0), int2(flagsSize)), part.x),
    lerp(isWanted(corner + int2(0, 1), int2(flagsSize)), isWanted(corner + int2(1, 1), int2(flagsSize)), part.x), part.y);
  if (wanted <= 0.0f)
  {
    return before;
  }

  const float3 uvw = linearToSrgbExact(before) * (31.0f / 32.0f) + (0.5f / 32.0f);
  const float3 corrected = before * saturate(1.0f - cb.engineColors.weight) + EngineColorVolume.SampleLevel(uvw, 0).rgb * cb.engineColors.weight;
  return saturate(lerp(before, corrected, wanted));
}

[shader("compute")]
[numthreads(16, 16, 1)]
void main(uint2 threadId : SV_DispatchThreadID)
{
  uint width;
  uint height;
  OutColorBuffer.GetDimensions(width, height);
  if (threadId.x >= width || threadId.y >= height)
  {
    return;
  }

  float3 inputColor = imageLoad(InColorBuffer, threadId).xyz;

  float3 outputColor = applyToneMapping(inputColor, threadId);

  // clamp outputColor to avoid problems with NIS
  outputColor = saturate(outputColor);

  OutColorBuffer[threadId] = vec4(applyEngineColors(outputColor, threadId), 1.0f);
}