// Adds up the fog's light from the camera to the far side of every froxel, once per froxel column, so that composite can
// read it in one go instead of marching the froxels for every pixel. Only for fog of one density in one volume: see
// integrateFog in composite.comp.slang.

//!variant volume_fog_total.comp
//!end-variants

#include "rtx/pass/common_bindings.slangh"
#include "rtx/pass/volumetrics/volume_integrate_binding_indices.h"

layout(rgba16f, binding = VOLUME_INTEGRATE_BINDING_PREV_ACCUMULATED_RADIANCE_INPUT_Y)
Texture3D<float4> RadianceY;
layout(rg16f, binding = VOLUME_INTEGRATE_BINDING_PREV_ACCUMULATED_RADIANCE_INPUT_CO_CG)
Texture3D<float2> RadianceCoCg;
layout(rgba16f, binding = VOLUME_INTEGRATE_BINDING_ACCUMULATED_RADIANCE_OUTPUT_Y)
RWTexture3D<float4> FogTotal;

#include "rtx/utility/common.slangh"
#include "rtx/utility/brdf.slangh"
#include "rtx/utility/froxel.slangh"
#include "rtx/utility/packing.slangh"
#include "rtx/concept/light/spherical_harmonics.slangh"

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint2 column : SV_DispatchThreadID)
{
  const VolumeArgs volumeArgs = cb.volumeArgs;
  if (any(column >= volumeArgs.froxelGridDimensions))
  {
    return;
  }

  const VolumeDefinitionCamera camera = volumeArgs.cameras[froxelVolumeMain];
  vec3 position = vec3(0.0f);
  vec3 total = vec3(0.0f);
  vec3 transmittance = vec3(1.0f);

  for (uint slice = 0; slice < volumeArgs.froxelDepthSlices; ++slice)
  {
    const vec3 farSide = froxelCoordinateToTranslatedWorldPosition(
      camera.projectionToTranslatedWorld, camera.viewToProjection, packedFlagGet(camera.flags, rightHandedFlag),
      volumeArgs.inverseFroxelGridDimensions, volumeArgs.froxelDepthSlices,
      volumeArgs.froxelDepthSliceDistributionExponent, volumeArgs.froxelMaxDistance, camera.nearPlane,
      vec3(vec2(column) + 0.5f, float(slice + 1u)));
    const vec3 stepVector = farSide - position;
    const float stepSize = length(stepVector);
    position = farSide;

    const SphericalHarmonic sh = HarmonicsHelpers::load3D<SphericalHarmonic>(RadianceY, RadianceCoCg, uint3(column, slice));
    const vec3 inScattering = sh.evaluateHenyeyGreenstein(stepVector / max(stepSize, 1e-6f), volumeArgs.volumetricFogAnisotropy)
      + volumeArgs.multiScatteringEstimate;

    // The light is even within a froxel, and the fog between it and the camera grows along the way.
    const vec3 stepTransmittance = evalBeerLambertAttenuation(volumeArgs.attenuationCoefficient, stepSize);
    const vec3 opticalDepth = volumeArgs.attenuationCoefficient * stepSize;
    const vec3 seen = select(opticalDepth > 1e-3f, (1.0f - stepTransmittance) / max(volumeArgs.attenuationCoefficient, 1e-20f), vec3(stepSize));
    total += inScattering * volumeArgs.scatteringCoefficient * transmittance * seen;
    transmittance *= stepTransmittance;

    FogTotal[uint3(column, slice)] = vec4(total, 1.0f);
  }
}
