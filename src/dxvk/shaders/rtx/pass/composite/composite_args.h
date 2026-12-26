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

#include "rtx/utility/shader_types.h"
#include "rtx/pass/volume_args.h"
#include "rtx/pass/raytrace_args.h"
#include "rtx/algorithm/accumulate.h"
#include "rtx/pass/atmosphere/atmosphere_args.h"

#define DENOISER_MODE_OFF 0
#define DENOISER_MODE_RELAX 1
#define DENOISER_MODE_REBLUR 2

// The game's own distance fog, c_fogParams k0..k4: calculateEngineFog in composite.comp.slang.
struct EngineFogArgs {
  vec4 k0;
  vec4 k1;
  vec4 k2;
  vec4 k3;
  vec4 k4;
};

struct CompositeArgs {
  Camera camera;
  RayPortalHitInfo rayPortalHitInfos[maxRayPortalCount * 2];
  VolumeArgs volumeArgs;
  AccumulationArgs accumulationArgs;
  SparseRenderingArgs sparseRenderingArgs;
  ViewDistanceArgs viewDistanceArgs;
  // NV-DXVK [AerialPerspective]: atmosphere args + sky mode plumbed into
  // composite so the final radiance output gets distance-based haze.
  // skyMode mirrors the C++ enum (0=SkyboxRasterization, 1=PhysicalAtmosphere,
  // 2=Hybrid). AP only fires when skyMode != 0 AND
  // atmosphereArgs.aerialPerspectiveStrength > 0.
  AtmosphereArgs atmosphereArgs;

  // -- Struct objects should go above this line to preserve alignment --

  // Fog
  vec3 fogColor;
  uint fogMode;

  float fogScale;
  float fogEnd;
  float fogDensity;
  float maxFogDistance;

  vec4 debugKnob;

  uint usePostFilter;
  uint demodulateRoughness;
  float roughnessDemodulationOffset;

  // One of DENOISER_MODE constants, affects signal conversion
  uint primaryDirectDenoiser;
  uint primaryIndirectDenoiser;
  uint secondaryCombinedDenoiser;  
  uint enableRtxdi;

  float primaryDirectMissLinearViewZ;
  uint enableReSTIRGI;
  float pixelHighlightReuseStrength;
  uint debugViewIdx;

  uint8_t compositePrimaryDirectDiffuse;
  uint8_t compositePrimaryDirectSpecular;
  uint8_t compositePrimaryIndirectDiffuse;
  uint8_t compositePrimaryIndirectSpecular;
  uint8_t compositeSecondaryCombinedDiffuse;
  uint8_t compositeSecondaryCombinedSpecular;
  // The number of active Ray Portals (Used for Ray Portal sampling). Always <= RAY_PORTAL_MAX_COUNT
  uint8_t numActiveRayPortals;
  uint8_t pad0;

  uint enableSeparatedDenoisers;
  uint frameIdx;

  vec3 clearColorFinalColor;
  uint useRayReconstruction;

  uint enableStochasticAlphaBlend;
  uint stochasticAlphaBlendEnableFilter;
  uint stochasticAlphaBlendUseNeighborSearch;
  uint stochasticAlphaBlendSearchTheSameObject;

  uint stochasticAlphaBlendSearchIteration;
  float stochasticAlphaBlendInitialSearchRadius;
  float stochasticAlphaBlendRadiusExpandFactor;
  uint stochasticAlphaBlendShareNeighbors;

  float stochasticAlphaBlendNormalSimilarity;
  float stochasticAlphaBlendDepthDifference;
  float stochasticAlphaBlendPlanarDifference;
  uint stochasticAlphaBlendUseRadianceVolume;

  float stochasticAlphaBlendRadianceVolumeMultiplier;
  uint stochasticAlphaBlendDiscardBlackPixel;
  uint enhanceAlbedo;
  float skyBrightness;

  float alphaBlendSurfacePackMult; // for packing/unpacking hitT into Float16 in AlphaBlendSurface
  float postFilterThreshold;
  uint writeRayReconstructionHitDistance;
  uint timeSinceStartMS;

  uint enableDlssNrVolumetricControlMask;
  uint stochasticAlphaBlendAverageSearchMatches;
  uint skyUseProbeForPrimaryRays;
  uint skyMode; // NV-DXVK [AerialPerspective]: see atmosphereArgs

  uint isZUp;
  uint enableCoverageAov;
  uint writeColorBeforeTransparencyGuide;
  uint startInMediumMaterialIndex;

  // NV-DXVK [SkyMissMagentaProbe]: when non-zero, the composite shader
  // overrides the final colour of any pixel where primaryMiss == true
  // with a bright magenta (1,0,1). Used to diagnose whether the black
  // sky in TF2 is "miss shader runs and returns black" vs "no ray
  // misses; geometry occludes the sky region". If the screenshot shows
  // magenta where the black sky used to be, the bug is downstream of
  // the miss shader (sky source not populated). If the screenshot is
  // STILL black, no ray actually misses there → far-Z geometry is
  // occluding and the bug is in the sub-view extent / dome geo.
  uint           debugVisualizeMisses;
  uint           apPad0;
  uint           apPad1;
  uint           apPad2;
  uint           apPad3;   // C++ aligns the vec4s below to 16 bytes, the shader does not: keep them on 16 here

  // Last, so that a live patch and its shaders need not arrive together.
  EngineFogArgs engineFog;
  EngineFogArgs engineSkyFog;   // the 3D skybox camera's, with its heights relative to the camera
};
