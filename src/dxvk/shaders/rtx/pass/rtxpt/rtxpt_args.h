// The RTXPT renderer (rtx.integrateIndirectMode = RTXPT): NVIDIA's path tracer from
// shaders/rtx/external/rtxpt, run on our scene. Shared by the shader and rtx_rtxpt.cpp.
#pragma once

#include "rtx/utility/shader_types.h"
#include "rtx/pass/common_binding_indices.h"

#define RTXPT_BINDING_SKY_PROBE             (COMMON_MAX_BINDING + 1)
#define RTXPT_BINDING_SKY_LIGHT             (COMMON_MAX_BINDING + 2)
#define RTXPT_BINDING_COLOR_OUTPUT          (COMMON_MAX_BINDING + 3)
#define RTXPT_BINDING_MOTION_OUTPUT         (COMMON_MAX_BINDING + 4)
#define RTXPT_BINDING_DEPTH_OUTPUT          (COMMON_MAX_BINDING + 5)
#define RTXPT_BINDING_ALBEDO_OUTPUT         (COMMON_MAX_BINDING + 6)
#define RTXPT_BINDING_SPECULAR_OUTPUT       (COMMON_MAX_BINDING + 7)
#define RTXPT_BINDING_NORMAL_OUTPUT         (COMMON_MAX_BINDING + 8)
#define RTXPT_BINDING_ROUGHNESS_OUTPUT      (COMMON_MAX_BINDING + 9)
#define RTXPT_BINDING_DISOCCLUSION_OUTPUT   (COMMON_MAX_BINDING + 10)
#define RTXPT_BINDING_CONSTANTS             (COMMON_MAX_BINDING + 11)
#define RTXPT_BINDING_LAMP_GRID             (COMMON_MAX_BINDING + 12)
#define RTXPT_BINDING_SHARED_FLAGS_OUTPUT   (COMMON_MAX_BINDING + 13)
#define RTXPT_BINDING_LINEAR_VIEW_Z         (COMMON_MAX_BINDING + 14)
#define RTXPT_BINDING_LIGHT_VOLUME          (COMMON_MAX_BINDING + 15)
#define RTXPT_BINDING_LIGHT_VOLUME_HISTORY  (COMMON_MAX_BINDING + 16)
#define RTXPT_BINDING_SURFACE_FLAGS_OUTPUT  (COMMON_MAX_BINDING + 17)
#define RTXPT_BINDING_SHARC_HASH_ENTRIES    (COMMON_MAX_BINDING + 18)
#define RTXPT_BINDING_SHARC_ACCUMULATION    (COMMON_MAX_BINDING + 19)
#define RTXPT_BINDING_SHARC_RESOLVED        (COMMON_MAX_BINDING + 20)
#define RTXPT_BINDING_SHARC_COUNTERS        (COMMON_MAX_BINDING + 21)

// rtxpt_lamp_grid.comp.slang
#define RTXPT_LAMP_GRID_BINDING_CONSTANTS   0
#define RTXPT_LAMP_GRID_BINDING_LIGHTS      1
#define RTXPT_LAMP_GRID_BINDING_OUTPUT      2

// Four nested cubes of 16^3 cells around the camera, each four times as wide as the one inside it.
#define RTXPT_LAMP_GRID_LEVELS      4
#define RTXPT_LAMP_GRID_WIDTH       16
#define RTXPT_LAMP_GRID_CELLS       (RTXPT_LAMP_GRID_LEVELS * RTXPT_LAMP_GRID_WIDTH * RTXPT_LAMP_GRID_WIDTH * RTXPT_LAMP_GRID_WIDTH)
// The finer levels are filled by blocks of 4^3 cells, the coarsest by single cells.
#define RTXPT_LAMP_GRID_BLOCKS      (RTXPT_LAMP_GRID_CELLS / 64 * (RTXPT_LAMP_GRID_LEVELS - 1) / RTXPT_LAMP_GRID_LEVELS)
#define RTXPT_LAMP_GRID_GROUPS      (RTXPT_LAMP_GRID_BLOCKS + RTXPT_LAMP_GRID_CELLS / RTXPT_LAMP_GRID_LEVELS)
#define RTXPT_LAMP_GRID_SLOTS       16
#define RTXPT_LAMP_GRID_CELL_SIZE   64.0f   // of the smallest cells, in game units

struct RtxptArgs
{
  vec4 fog[5];      // EngineFog::Params
  vec4 skyFog[5];   // the 3D skybox camera's

  vec3 cameraPosition;
  uint lampOffset;  // the lamps in the light buffer

  vec3 previousCameraPosition;
  uint lightVolumeHasHistory;

  uint lampCount;
  uint bounceCount;
  uint diffuseBounceCount;
  uint lightCandidates;

  float fireflyThreshold;
  uint skyFromProbe;   // the camera sees the sky cube, not the game's sky picture
  uint useLampGrid;
  uint frameIdx;

  vec2 jitter;      // of the traced picture, in its pixels
  uint hasParticles;
  uint lightCacheStep;   // only every so many blocks across and down send a path into the light cache
};

// rtxpt_particles: one draw per mesh of cards
struct RtxptParticleArgs
{
  uint surfaceIndex;
};
