#pragma once

#include "rtx_resources.h"
#include "rtx_option.h"

namespace dxvk {

  class DxvkDevice;
  class DxvkPipelineManager;
  class RtxContext;
  class RtInstance;

  // NVIDIA's RTXPT path tracer on our scene (rtx.integrateIndirectMode = 4). One pass writes the picture and the
  // guides for Ray Reconstruction. It replaces every pass from the volumetrics to the composite.
  class RtxptPass : public CommonDeviceObject {
  public:
    explicit RtxptPass(DxvkDevice* device);

    // True while it is the chosen renderer.
    static bool isActive();

    void dispatch(RtxContext* ctx, const Resources::RaytracingOutput& rtOutput);
    // Draws the game's particles and see-through sheets over the upscaled picture, as triangles. No ray meets them.
    void drawParticles(RtxContext* ctx, const Resources::RaytracingOutput& rtOutput);
    void showImguiSettings();

    RTX_OPTION("rtx.rtxpt", uint32_t, bounceCount, 20, "RTXPT: the most bounces a path may take.");
    RTX_OPTION("rtx.rtxpt", uint32_t, diffuseBounceCount, 2, "RTXPT: the most rough bounces a path may take.");
    RTX_OPTION("rtx.rtxpt", uint32_t, lightCandidates, 5, "RTXPT: lamps compared at each hit before one gets a shadow ray.");
    RTX_OPTION("rtx.rtxpt", float, fireflyThreshold, 0.0f, "RTXPT: caps the brightness of a single bright sample. 0 turns it off.");
    RTX_OPTION("rtx.rtxpt", bool, lampGrid, true, "RTXPT: compares lamps that reach the lit spot, not any in the level. Less noise, same light.");
    RTX_OPTION("rtx.rtxpt", bool, gameFog, true, "RTXPT: the game's own distance fog, which is also most of the sky.");
    RTX_OPTION("rtx.rtxpt", bool, lightCache, true,
               "RTXPT: keeps the light that bounces around the level in a cache (SHaRC), filled by one path in every block of pixels.\n"
               "Rough bounces read it and stop, which makes closed rooms much cheaper. Its settings are in rtx.spatiallyHashedRadianceCache.");
    RTX_OPTION("rtx.rtxpt", float, lightCacheMinBounces, 1.0f,
               "RTXPT: how many surfaces light must bounce off, on average, before the light cache is used. Out in the open most\n"
               "light comes straight from the sky, and the cache costs more than it saves. 0 always uses it.");
    RTX_OPTION("rtx.rtxpt", uint32_t, lightCacheFrames, 30,
               "RTXPT: how many frames of light the cache averages. At 100 bounced light trails a changing lamp by over a second and\n"
               "walls drift twice as much as without the cache; at 10 they shimmer.");
    RTX_OPTION("rtx.rtxpt", bool, particles, true, "RTXPT: draws smoke, fire, sparks and light sheets over the picture.");
    RTX_OPTION("rtx.rtxpt", bool, particleReflections, true, "RTXPT: smooth surfaces mirror smoke, fire, sparks and light sheets.");

  private:
    Rc<DxvkBuffer> m_constants;
    Rc<DxvkBuffer> m_lampGrid;
    Rc<DxvkBuffer> m_lightVolume[2];        // this frame's first
    Vector3 m_lightVolumeCamera;
    uint32_t m_lightVolumeFrame = ~0u;      // when it was last filled
    float m_bounces = 0.0f;                 // surfaces hit after the first one, averaged over paths and frames
    bool m_usesLightCache = true;
    struct Sheet {
      float distance;
      uint32_t surface;
      uint32_t triangles;
    };
    std::vector<Sheet> m_sheets;   // by distance; kept for its memory
  };
}
