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
#pragma once

#include "rtx/pass/dof/dof.h"
#include "rtx/pass/srgb_dither/srgb_dither.h"

#define POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_INPUT           0
#define POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_FILTERED_OUTPUT 1

#define POST_FX_MOTION_BLUR_PRIMARY_SCREEN_SPACE_MOTION_INPUT 0
#define POST_FX_MOTION_BLUR_PRIMARY_SURFACE_FLAGS_INPUT       1
#define POST_FX_MOTION_BLUR_PRIMARY_LINEAR_VIEW_Z_INPUT       2
#define POST_FX_MOTION_BLUR_BLUE_NOISE_TEXTURE_INPUT          3
#define POST_FX_MOTION_BLUR_INPUT                             4
#define POST_FX_MOTION_BLUR_OUTPUT                            5
#define POST_FX_MOTION_BLUR_NEAREST_SAMPLER                   6
#define POST_FX_MOTION_BLUR_LINEAR_SAMPLER                    7

#define POST_FX_INPUT  0
#define POST_FX_OUTPUT 1
#define POST_FX_LENS_BLUE_NOISE_INPUT 2
#define POST_FX_LENS_VIEW_Z_INPUT 3

#define POST_FX_HIGHLIGHT_INPUT                       0
#define POST_FX_HIGHLIGHT_OBJECT_PICKING_INPUT        1
#define POST_FX_HIGHLIGHT_PRIMARY_LINEAR_VIEW_Z_INPUT 2
#define POST_FX_HIGHLIGHT_OUTPUT                      3
#define POST_FX_HIGHLIGHT_VALUES                      4

#define POST_FX_HEAT_HAZE_COLOR_INPUT                 0
#define POST_FX_HEAT_HAZE_UV_INPUT                    1
#define POST_FX_HEAT_HAZE_TINT_INPUT                  2
#define POST_FX_HEAT_HAZE_DEPTH_INPUT                 3
#define POST_FX_HEAT_HAZE_PRIMARY_LINEAR_VIEW_Z_INPUT 4
#define POST_FX_HEAT_HAZE_OUTPUT                      5

#define POST_FX_HAZE_SHEET_VERTICES       0
#define POST_FX_HAZE_SHEET_INDICES        1
#define POST_FX_HAZE_SHEET_CONSTANTS      2
#define POST_FX_HAZE_SHEET_NORMAL_0_INPUT 3
#define POST_FX_HAZE_SHEET_NORMAL_1_INPUT 4
#define POST_FX_HAZE_SHEET_OPACITY_INPUT  5

#define HAZE_SHEET_PACKED_POSITIONS   1   // 21, 21 and 22 bits
#define HAZE_SHEET_PACKED_TEXCOORDS   2
#define HAZE_SHEET_SQUARED_COLORS     4
#define HAZE_SHEET_BONES              8
#define HAZE_SHEET_PACKED_WEIGHTS    16
#define HAZE_SHEET_SECOND_NORMAL     32
#define HAZE_SHEET_OPACITY           64

#define POST_FX_GAME_PARTICLES_LAYER_INPUT                 0
#define POST_FX_GAME_PARTICLES_PRIMARY_LINEAR_VIEW_Z_INPUT 1
#define POST_FX_GAME_PARTICLES_COLOR_INPUT_OUTPUT          2
#define POST_FX_GAME_PARTICLES_SCENE_DEPTH_OUTPUT          3
#define POST_FX_GAME_PARTICLES_PRIMARY_SURFACE_FLAGS_INPUT 4
#define POST_FX_GAME_PARTICLES_GUN_FLASH_INPUT             5
#define POST_FX_GAME_PARTICLES_GUN_SMOKE_INPUT             6

#define POST_FX_TILE_SIZE 8

struct PostFxGameParticlesArgs {
  uint2 imageSize;
  uint2 layerSize;
  uint2 viewZSize;
  // The engine's own projection: linear depth = zNear / (viewportMaxZ - device depth).
  float zNear;
  float viewportMaxZ;
  uint  hasParticles;
  // The same for the gun's camera, which has the front tenth of the depth to itself. 0 until it was seen.
  float gunZNear;
  float gunViewportMaxZ;
  // The muzzle flash (GunEffectLayer): how much of it shows, how far ahead of the eye it is, and how much it is
  // spread about its middle on the screen.
  float  gunFlash;
  float  gunFlashDistance;
  float  gunFlashScale;
  float2 gunFlashMiddle;      // on an 8-byte boundary, as both compilers would have it
  float  gunSmokeDistance;    // the same for the gun's smoke; 0 when there is none
  float  pad;
};

struct HazeSheetArgs {
  uint   row;            // of its constants: camera (4) with its origin (1), place (3), CBufRefractStatic (12), bones
  uint   flags;          // HAZE_SHEET_*
  uint   indexStride;
  uint   vertexStride;
  uint   positionOffset;
  uint   texcoordOffset;
  uint   colorOffset;
  uint   weightOffset;
  uint   boneOffset;
  uint   firstIndex;
  float2 invTargetSize;
  float2 refractScale;   // from the game's target to the picture in it
};

struct PostFxHeatHazeArgs {
  uint2  imageSize;
  float2 invImageSize;
  float2 hazeSize;
  float2 viewZSize;
  // The engine's own projection: linear depth = zNear / (viewportMaxZ - device depth).
  float  zNear;
  float  viewportMaxZ;
};

struct PostFxArgs {
  // Display image information
  uint2  imageSize;
  float2 invImageSize;

  // Camera Resolution
  float2 invMainCameraResolution;
  float2 inputOverOutputViewSize;

  // Post Fx Attributes
  // Motion Blur
  uint   motionBlurSampleCount;
  float  blurDiameterFraction;
  bool   enableMotionBlurNoiseSample;
  float  motionBlurMinimumVelocityThresholdInPixel;

  float  exposureFraction;
  uint   frameIdx;

  float  motionBlurDynamicDeduction;
  bool   enableMotionBlurEmissive;
  float  jitterStrength;
  float  motionBlurDlfgDeduction;
};

// Depth of field, chromatic aberration, vignette, and the last step of the frame.
struct PostFxLensArgs {
  uint2  imageSize;
  float2 invImageSize;

  float2 chromaticAberrationScale;
  float  chromaticCenterAttenuationAmount;

  float  vignetteIntensity;
  float  vignetteRadius;
  float  vignetteSoftness;

  DepthOfFieldArgs dof;
  SRGBDitherArgs output;
};

struct PostFxMotionBlurPrefilterArgs {
  uint2 imageSize;
  int2  pixelStep;
};

#define POST_FX_HIGHLIGHTING_MAX_VALUES_POW 14
#define POST_FX_HIGHLIGHTING_MAX_VALUES     (1 << POST_FX_HIGHLIGHTING_MAX_VALUES_POW)
#define POST_FX_HIGHLIGHTING_INVALID_VALUE  0xFFFFFFFF

struct PostFxHighlightingArgs
{
  // Display image information
  uint2 imageSize;
  // If need to highlight an object under this pixel
  int2  pixel;
  // Highlighting params
  uint  desaturateNonHighlighted;
  float timeSinceStartMS;
  uint  highlightColorPacked;
  uint  valuesToHighlightCountPow;
  float missLinearViewZ;
};
