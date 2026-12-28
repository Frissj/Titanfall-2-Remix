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
#ifndef TONEMAPPING_H
#define TONEMAPPING_H

#include "rtx/utility/shader_types.h"

#define AUTO_EXPOSURE_HISTOGRAM_INPUT_OUTPUT              0
#define AUTO_EXPOSURE_EXPOSURE_INPUT_OUTPUT               1
#define AUTO_EXPOSURE_COLOR_INPUT                         2
#define AUTO_EXPOSURE_DEBUG_VIEW_OUTPUT                   3
#define AUTO_EXPOSURE_EC_INPUT                            4

#define TONEMAPPING_HISTOGRAM_COLOR_INPUT                 0
#define TONEMAPPING_HISTOGRAM_HISTOGRAM_INPUT_OUTPUT      1
#define TONEMAPPING_HISTOGRAM_EXPOSURE_INPUT              2

#define TONEMAPPING_TONE_CURVE_HISTOGRAM_INPUT_OUTPUT     0
#define TONEMAPPING_TONE_CURVE_TONE_CURVE_INPUT_OUTPUT    1

#define TONEMAPPING_APPLY_TONEMAPPING_COLOR_INPUT          0
#define TONEMAPPING_APPLY_TONEMAPPING_TONE_CURVE_INPUT     1
#define TONEMAPPING_APPLY_TONEMAPPING_EXPOSURE_INPUT       2
#define TONEMAPPING_APPLY_TONEMAPPING_COLOR_OUTPUT         3
// NV-DXVK [PSDT]: the Perceptual Scene Display Transform needs three inputs no
// per-pixel operator does - the multi-scale adaptation field, its chroma
// companion, and the frame's AdaptationState. They are bound unconditionally
// (the resources are a couple of hundred KiB and always exist) so the apply
// pipeline layout does not change with the operator selection.
#define TONEMAPPING_APPLY_PSDT_FIELD_INPUT                 4
#define TONEMAPPING_APPLY_PSDT_SOURCE_INPUT                5
#define TONEMAPPING_APPLY_PSDT_ILLUM_INPUT                 6
#define TONEMAPPING_APPLY_PSDT_STATE_INPUT                 7

#define ENGINE_COLORS_COLOR_INPUT_OUTPUT                   0
#define ENGINE_COLORS_VOLUME_INPUT                         1
#define ENGINE_COLORS_SHARED_FLAGS_INPUT                   2

#define TONEMAPPING_TONE_CURVE_SAMPLE_COUNT               256

#define EXPOSURE_HISTOGRAM_SIZE                           256

// Constants

static const uint32_t ditherModeNone = 0;
static const uint32_t ditherModeSpatialOnly = 1;
static const uint32_t ditherModeSpatialTemporal = 2;

// NV-DXVK [tonemap operators]: selector for the fork-ported operators. Mirrors
// the TonemapOperator enum in rtx_tone_mapping.h. None (0) keeps Remix's native
// dynamic (histogram tone-curve) tonemapper; any other value replaces it with
// the corresponding operator (see tonemap_operators.slangh). Numeric values are
// kept identical to the RemixProjGroup fork so the operator headers match.
static const uint32_t tonemapOperatorNone        = 0;
static const uint32_t tonemapOperatorHableFilmic = 3;  // Uncharted 2 filmic.
static const uint32_t tonemapOperatorPsycho17    = 6;  // renodx Psycho Test 17.
static const uint32_t tonemapOperatorGT7         = 7;  // Gran Turismo 7 (SDR, ICtCp).
// NV-DXVK [PSDT]: not a curve. A scene-adaptive display transform with its own
// analysis passes; see shaders/rtx/pass/psdt/psdt.h. It is dispatched from the
// apply shader directly rather than through applyForkTonemap, because it is
// not a pure function of one pixel.
static const uint32_t tonemapOperatorPerceptualTF2 = 8;
// NV-DXVK [tonemap operators]: two more controls. Numbered above PSDT rather
// than into the gaps at 1, 2, 4 and 5, which the RemixProjGroup fork has
// already assigned - keeping those free is what lets an operator header be
// dropped in from the fork without renumbering anything.
//
// These exist to be measured against, not to be used. Reinhard is the
// canonical "no shoulder, no colour management" baseline and AgX is the
// canonical "controlled path to white" one, so between them they bracket the
// two axes PSDT claims to improve on. A claim about a display transform that
// is only ever compared to its own predecessor is not worth much.
static const uint32_t tonemapOperatorReinhard = 9;
static const uint32_t tonemapOperatorAgX      = 10;
static const uint32_t tonemapOperatorTitanfall2 = 11; // The game's own curve.

// Constant buffers

struct ToneMappingAutoExposureArgs {
  uint numPixels;
  float autoExposureSpeed;
  float evMinValue;
  float evRange;

  uint debugMode;
  uint enableCenterMetering;
  float centerMeteringSize;
  uint averageMode; // 0 = Mean, 1 = Median

  uint useExposureCompensation;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct ToneMappingHistogramArgs {
  float toneCurveMinStops;
  float toneCurveMaxStops;
  uint enableAutoExposure;
  float exposureFactor;
};

struct ToneMappingCurveArgs {
  // Range [0, inf). Without further adjustments, the tone curve will try to fit the entire luminance of the scene into the range
  // [-dynamicRange, 0] in linear photographic stops. Higher values adjust for ambient monitor lighting; perfect conditions -> 17.587 stops.
  float dynamicRange;
  float shadowMinSlope;       // Range [0, inf). Forces the tone curve below a linear value of 0.18 to have at least this slope, making the tone darker.
  float shadowContrast;       // Range [0, inf). Additional gamma power to apply to the tone of the tone curve below shadowContrastEnd
  float shadowContrastEnd;    // Range (-inf, 0]. High endpoint for the shadow contrast effect in linear stops; values above this are unaffected

  float maxExposureIncrease;  // Range [0, inf). Forces the tone curve to not increase luminance values at any point more than this value
  float curveShift;           // Range [0, inf). Amount by which to shift the tone curve up or down. Nonzero values will cause additional clipping!
  uint needsReset;            // Invalidates tone curve history
  float toneCurveMinStops;
  
  float toneCurveMaxStops;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct ToneMappingApplyToneMappingArgs {
  uint toneMappingEnabled;
  uint debugMode; // If true shows from left to right: Reinhard (0-0.25), Heji Burgess-Dawson (0.25-0.5), and dynamic tone mappers (0.5-1) along with a tone curve on the same screen.
  uint enableAutoExposure;
  uint colorGradingEnabled;

  float shadowContrast;       // See ToneMappingCurveArgs
  float shadowContrastEnd;    // See ToneMappingCurveArgs
  float exposureFactor;
  float contrast;

  // Color grading
  vec3 colorBalance;
  float saturation;

  float toneCurveMinStops;
  float toneCurveMaxStops;
  uint finalizeWithACES;
  uint useLegacyACES;
  uint tonemapOperator; // NV-DXVK: one of tonemapOperator* (0 = native dynamic curve)
};

// What the game's color correction is applied to, see rtx.engineColorsOn.
static const uint32_t engineColorsOnSky   = 1;
static const uint32_t engineColorsOnGun   = 2;
static const uint32_t engineColorsOnWorld = 4;

struct EngineColorsArgs {
  vec2 jitter;   // Of the camera, in pixels before upscaling.
  float weight;  // Of the game's color correction volume.
  uint groups;   // engineColorsOn*
};

struct FastToneMappingArgs {
  uint enableAutoExposure;
  float exposureFactor;
  uint enableHighlightRecovery;
  uint pad0;

  // Highlight recovery (inverse tonemap): substitute the original HDR back in for pixels that were
  // very bright in HDR and land in the active curve's shoulder. Thresholds are smoothstep edges:
  //   .x/.y = exposed HDR max-channel preserve range
  //   .z/.w = exposed LDR max-channel shoulder range
  vec4 highlightRecoveryThresholds;
};


#endif  // TONEMAPPING_H