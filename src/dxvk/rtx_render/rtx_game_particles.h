#pragma once

#include "../dxvk_buffer.h"
#include "../dxvk_image.h"

namespace dxvk {

  class DxvkContext;

  // A layer over the finished scene, before bloom and exposure, where the game blends its outlines (gameHighlightDraw in
  // d3d11_rtx.cpp), and the scene's depth for what the game still draws itself (D3D11Rtx::useSceneDepth). Read by
  // DxvkPostFx. CS thread only, on both sides. The game's particles used to go here too; those are traced now.
  struct GameParticles {
    Rc<DxvkImageView> layer;             // rgb = light added, a = how much of the scene is left
    Rc<DxvkImageView> sceneDepth;        // Remix's depth as the game would have stored it
    Rc<DxvkImageView> given, givenLayer; // to be sceneDepth and layer: shared with the D3D11 that draws the interface (D3D11Native)
    Rc<DxvkImageView> depthTarget;       // the same, as a depth buffer
    Rc<DxvkBuffer>    depthCopy;         // carries sceneDepth into depthTarget
    float zNear        = 0.0f;           // c_zNear
    float viewportMaxZ = 0.0f;           // c_viewportMaxZ
    bool  pending      = false;          // drawn since the last time it was applied
    bool  depthReady   = false;          // depthTarget has what sceneDepth has
    static float gunZNear;               // the same two for the gun's camera, 0 until it was seen
    static float gunViewportMaxZ;

    // Makes the layer ready for a draw; clears it on the first one of a frame.
    void prepare(DxvkContext* ctx, VkExtent3D extent);
    // The two depths alone: this frame's once it is traced, before that the last one's.
    void prepareDepth(DxvkContext* ctx, VkExtent3D extent);

    static GameParticles& get();
  };

  // One of the gun's own effects, out at the barrel.
  struct GunEffectDraw {
    float strength = 0.0f;               // light times area; 0 for smoke
    float distance = 0.0f;               // how far ahead of the eye it is; 0 for any other draw
    float u = 0.5f, v = 0.5f;            // its middle on the screen
  };

  // The gun's effects, on layers of their own. GameParticles' depth is a frame old, and recoil moves the gun far
  // enough in a frame that its old place cut a piece out of them; these are hidden by the gun as traced.
  // The flash also outlives its frame when frames are long: the game's is over in less time than one takes,
  // so it is only ever drawn newborn and small, if at all. CS thread only.
  struct GunEffectLayer {
    Rc<DxvkImageView> layer;             // as GameParticles::layer
    GunEffectDraw drawn;                 // its strongest draw, and the nearest distance
    uint32_t age     = UINT32_MAX;       // frames since it was drawn
    uint64_t drawnMs = 0;

    // Whether the draw belongs here; sparks that fly on after a flash are not part of it. Makes the layer ready.
    bool begin(DxvkContext* ctx, const GunEffectDraw& draw);
    // How much of it this frame shows, and grown by how much. Once per frame.
    float show(bool held, float& scale);

    static GunEffectLayer& flash();
    static GunEffectLayer& smoke();      // and those sparks
  };

}
