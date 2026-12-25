#pragma once

#include "../dxvk_buffer.h"
#include "../dxvk_image.h"

namespace dxvk {

  class DxvkContext;

  // The game's point-sprite particles (falling water, mist, dust). They reach D3D11 as points
  // that a geometry shader turns into cards, so there are no triangles to trace. The game's own
  // draws run into a layer instead, tested against Remix's depth, and the layer goes over the
  // finished scene before bloom and exposure, where the game blends them.
  // Written by gameParticleDraw in d3d11_rtx.cpp,read by DxvkPostFx. CS thread only, on both sides.
  struct GameParticles {
    Rc<DxvkImageView> layer;             // rgb = light added, a = how much of the scene is left
    Rc<DxvkImageView> sceneDepth;        // Remix's depth as the game would have stored it
    Rc<DxvkImageView> depthTarget;       // the same, as a depth buffer
    Rc<DxvkBuffer>    depthCopy;         // carries sceneDepth into depthTarget
    float zNear        = 0.0f;           // c_zNear
    float viewportMaxZ = 0.0f;           // c_viewportMaxZ
    bool  pending      = false;          // drawn since the last time it was applied

    // Makes the layer ready for a draw; clears it on the first one of a frame.
    void prepare(DxvkContext* ctx, VkExtent3D extent);

    static GameParticles& get();
  };

}
