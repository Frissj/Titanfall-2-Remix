/*
* Copyright (c) 2023-2026, NVIDIA CORPORATION. All rights reserved.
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
#include "rtx_context.h"
#include "rtx_postFx.h"
#include "rtx_scene_manager.h"
#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_render/rtx_shader_manager.h"
#include "rtx/pass/post_fx/post_fx.h"

#include <rtx_shaders/post_fx.h>
#include "rtx_engine_post_state.h"
#include "rtx_game_particles.h"
#include "rtx_engine_fog.h"
#include <rtx_shaders/post_fx_game_particles.h>
#include <rtx_shaders/post_fx_heat_haze.h>
#include <rtx_shaders/post_fx_haze_sheet_vertex.h>
#include <rtx_shaders/post_fx_haze_sheet_fragment.h>
#include <rtx_shaders/post_fx_highlight.h>
#include <rtx_shaders/post_fx_motion_blur.h>
#include <rtx_shaders/post_fx_motion_blur_prefilter.h>
#include <pxr/base/arch/math.h>
#include "rtx_imgui.h"

#include "../util/util_global_time.h"

namespace dxvk {
  std::array<uint8_t, 3> g_customHighlightColor = { 118, 185, 0 };

  // Defined within an unnamed namespace to ensure unique definition across binary
  namespace {
    class PostFxShader : public ManagedShader
    {
      SHADER_SOURCE(PostFxShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx)

      PUSH_CONSTANTS(PostFxArgs)

      BEGIN_PARAMETER()
        SAMPLER2D(POST_FX_INPUT)
        RW_TEXTURE2D(POST_FX_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxShader);

    class PostFxHeatHazeShader : public ManagedShader
    {
      SHADER_SOURCE(PostFxHeatHazeShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx_heat_haze)

      PUSH_CONSTANTS(PostFxHeatHazeArgs)

      BEGIN_PARAMETER()
        SAMPLER2D(POST_FX_HEAT_HAZE_COLOR_INPUT)
        TEXTURE2D(POST_FX_HEAT_HAZE_UV_INPUT)
        TEXTURE2D(POST_FX_HEAT_HAZE_TINT_INPUT)
        TEXTURE2D(POST_FX_HEAT_HAZE_DEPTH_INPUT)
        TEXTURE2D(POST_FX_HEAT_HAZE_PRIMARY_LINEAR_VIEW_Z_INPUT)
        RW_TEXTURE2D(POST_FX_HEAT_HAZE_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxHeatHazeShader);

    class HazeSheetVertexShader : public ManagedShader
    {
      SHADER_SOURCE(HazeSheetVertexShader, VK_SHADER_STAGE_VERTEX_BIT, post_fx_haze_sheet_vertex)

      PUSH_CONSTANTS(HazeSheetArgs)

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(POST_FX_HAZE_SHEET_VERTICES)
        STRUCTURED_BUFFER(POST_FX_HAZE_SHEET_INDICES)
        STRUCTURED_BUFFER(POST_FX_HAZE_SHEET_CONSTANTS)
      END_PARAMETER()

      INTERFACE_OUTPUT_SLOTS(2);
    };

    class HazeSheetFragmentShader : public ManagedShader
    {
      SHADER_SOURCE(HazeSheetFragmentShader, VK_SHADER_STAGE_FRAGMENT_BIT, post_fx_haze_sheet_fragment)

      PUSH_CONSTANTS(HazeSheetArgs)

      BEGIN_PARAMETER()
        STRUCTURED_BUFFER(POST_FX_HAZE_SHEET_CONSTANTS)
        SAMPLER2D(POST_FX_HAZE_SHEET_NORMAL_0_INPUT)
        SAMPLER2D(POST_FX_HAZE_SHEET_NORMAL_1_INPUT)
        SAMPLER2D(POST_FX_HAZE_SHEET_OPACITY_INPUT)
      END_PARAMETER()

      INTERFACE_INPUT_SLOTS(2);
      INTERFACE_OUTPUT_SLOTS(2);
    };

    PREWARM_SHADER_PIPELINE(HazeSheetVertexShader);
    PREWARM_SHADER_PIPELINE(HazeSheetFragmentShader);

    class PostFxGameParticlesShader : public ManagedShader
    {
      SHADER_SOURCE(PostFxGameParticlesShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx_game_particles)

      PUSH_CONSTANTS(PostFxGameParticlesArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(POST_FX_GAME_PARTICLES_LAYER_INPUT)
        TEXTURE2D(POST_FX_GAME_PARTICLES_PRIMARY_LINEAR_VIEW_Z_INPUT)
        RW_TEXTURE2D(POST_FX_GAME_PARTICLES_COLOR_INPUT_OUTPUT)
        RW_TEXTURE2D(POST_FX_GAME_PARTICLES_SCENE_DEPTH_OUTPUT)
        TEXTURE2D(POST_FX_GAME_PARTICLES_PRIMARY_SURFACE_FLAGS_INPUT)
        TEXTURE2D(POST_FX_GAME_PARTICLES_GUN_FLASH_INPUT)
        TEXTURE2D(POST_FX_GAME_PARTICLES_GUN_SMOKE_INPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxGameParticlesShader);

    class PostFxMotionBlurShader : public ManagedShader
    {
      SHADER_SOURCE(PostFxMotionBlurShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx_motion_blur)

      PUSH_CONSTANTS(PostFxArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(POST_FX_MOTION_BLUR_PRIMARY_SCREEN_SPACE_MOTION_INPUT)
        TEXTURE2D(POST_FX_MOTION_BLUR_PRIMARY_SURFACE_FLAGS_INPUT)
        TEXTURE2D(POST_FX_MOTION_BLUR_PRIMARY_LINEAR_VIEW_Z_INPUT)
        TEXTURE2DARRAY(POST_FX_MOTION_BLUR_BLUE_NOISE_TEXTURE_INPUT)
        TEXTURE2D(POST_FX_MOTION_BLUR_INPUT)
        SAMPLER(POST_FX_MOTION_BLUR_NEAREST_SAMPLER)
        SAMPLER(POST_FX_MOTION_BLUR_LINEAR_SAMPLER)
        RW_TEXTURE2D(POST_FX_MOTION_BLUR_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxMotionBlurShader);

    class PostFxMotionBlurPrefilterShader : public ManagedShader
    {
      SHADER_SOURCE(PostFxMotionBlurPrefilterShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx_motion_blur_prefilter)

      PUSH_CONSTANTS(PostFxMotionBlurPrefilterArgs)

      BEGIN_PARAMETER()
        TEXTURE2D(POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_INPUT)
        RW_TEXTURE2D(POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_FILTERED_OUTPUT)
      END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxMotionBlurPrefilterShader);

    class PostFxHighlightShader : public ManagedShader {
      SHADER_SOURCE(PostFxHighlightShader, VK_SHADER_STAGE_COMPUTE_BIT, post_fx_highlight)

        PUSH_CONSTANTS(PostFxHighlightingArgs)

        BEGIN_PARAMETER()
        TEXTURE2D(POST_FX_HIGHLIGHT_INPUT)
        RW_TEXTURE2D(POST_FX_HIGHLIGHT_OBJECT_PICKING_INPUT)
        TEXTURE2D(POST_FX_HIGHLIGHT_PRIMARY_LINEAR_VIEW_Z_INPUT)
        RW_TEXTURE2D(POST_FX_HIGHLIGHT_OUTPUT)
        STRUCTURED_BUFFER(POST_FX_HIGHLIGHT_VALUES)
        END_PARAMETER()
    };

    PREWARM_SHADER_PIPELINE(PostFxHighlightShader);
  }

  DxvkPostFx::DxvkPostFx(DxvkDevice* device)
  : m_vkd(device->vkd())
  {
  }

  DxvkPostFx::~DxvkPostFx()
  {
  }

  void DxvkPostFx::showImguiSettings()
  {
    RemixGui::Checkbox("Motion / Lens Effects Enabled", &enableObject());
    RemixGui::SliderFloat("Color Inversion", &inversionAmountObject(), 0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    RemixGui::Combo("Color Inversion Mode", &inversionModeObject(), "Invert\0Threshold Invert\0");
    RemixGui::SliderFloat("Color Inversion Threshold", &inversionThresholdObject(), 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (enable())
    {
      RemixGui::Checkbox("Motion Blur Enabled", &enableMotionBlurObject());
      if (enableMotionBlur()) {
        RemixGui::Checkbox("Motion Blur Noise Sample Enabled", &enableMotionBlurNoiseSampleObject());
        RemixGui::Checkbox("Motion Blur Emissive Surface Enabled", &enableMotionBlurEmissiveObject());
        RemixGui::DragInt("Motion Blur Sample Count", &motionBlurSampleCountObject(), 0.1f, 1, 10, "%d", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Exposure Fraction", &exposureFractionObject(), 0.01f, 0.01f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Blur Diameter Fraction", &blurDiameterFractionObject(), 0.001f, 0.001f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Motion Blur Minimum Velocity Threshold (unit: pixel)", &motionBlurMinimumVelocityThresholdInPixelObject(), 0.01f, 0.01f, 3.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Motion Blur Dynamic Deduction", &motionBlurDynamicDeductionObject(), 0.001f, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Motion Blur Jitter Strength", &motionBlurJitterStrengthObject(), 0.001f, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
      }

      RemixGui::Checkbox("Chromatic Aberration Enabled", &enableChromaticAberrationObject());
      if (enableChromaticAberration()) {
        RemixGui::DragFloat("Fringe Intensity", &chromaticAberrationAmountObject(), 0.01f, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Fringe Center Attenuation Amount", &chromaticCenterAttenuationAmountObject(), 0.001f, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
      }

      RemixGui::Checkbox("Vignette Enabled", &enableVignetteObject());
      if (enableVignette()) {
        RemixGui::DragFloat("Vignette Intensity", &vignetteIntensityObject(), 0.01f, 0.0f, 5.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Vignette Radius", &vignetteRadiusObject(), 0.001f, 0.0f, 1.4f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        RemixGui::DragFloat("Vignette Softness", &vignetteSoftnessObject(), 0.001f, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
      }
    }
  }

  void dispatchMotionBlurPrefilterPass(
    Rc<RtxContext> ctx,
    const Resources::Resource& primarySurfaceFlags,
    const Resources::Resource& primarySurfaceFlagsFilteredOutput,
    const bool isVertical)
  {
    ScopedGpuProfileZone(ctx, "PostFx Motion Blur Prefilter");

    const VkExtent3D& inputSize = primarySurfaceFlags.image->info().extent;
    const VkExtent3D workgroups = util::computeBlockCount(inputSize, VkExtent3D { POST_FX_TILE_SIZE , POST_FX_TILE_SIZE, 1 });

    PostFxMotionBlurPrefilterArgs postFxMotionBlurPrefilterArgs = {};
    postFxMotionBlurPrefilterArgs.imageSize = { (uint) inputSize.width, (uint) inputSize.height };
    if (isVertical)
    {
      postFxMotionBlurPrefilterArgs.pixelStep = { 0, 1 };
    }
    else
    {
      postFxMotionBlurPrefilterArgs.pixelStep = { 1, 0 };
    }

    ctx->pushConstants(0, sizeof(PostFxMotionBlurPrefilterArgs), &postFxMotionBlurPrefilterArgs);

    ctx->bindResourceView(POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_INPUT, primarySurfaceFlags.view, nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_PREFILTER_PRIMARY_SURFACE_FLAGS_FILTERED_OUTPUT, primarySurfaceFlagsFilteredOutput.view, nullptr);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxMotionBlurPrefilterShader::getShader());

    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  void dispatchMotionBlurInternal(
    Rc<RtxContext> ctx,
    Rc<DxvkSampler> nearestSampler,
    Rc<DxvkSampler> linearSampler,
    const PostFxArgs& postFxArgs,
    const VkExtent3D& workgroups,
    const Resources::RaytracingOutput& rtOutput,
    const Resources::Resource& motionBlurInputTexture,
    const Resources::Resource& motionBlurOutputTexture)
  {
    ScopedGpuProfileZone(ctx, "PostFx Motion Blur");

    dispatchMotionBlurPrefilterPass(ctx,
                                    rtOutput.m_downscaled.primarySurfaceFlags,
                                    rtOutput.m_downscaled.primarySurfaceFlagsIntermediateTexture1.resource(Resources::AccessType::Write),
                                    false);

    dispatchMotionBlurPrefilterPass(ctx,
                                    rtOutput.m_downscaled.primarySurfaceFlagsIntermediateTexture1.resource(Resources::AccessType::Read),
                                    rtOutput.m_downscaled.primarySurfaceFlagsIntermediateTexture2.resource(Resources::AccessType::Write),
                                    true);

    ctx->pushConstants(0, sizeof(postFxArgs), &postFxArgs);

    ctx->bindResourceView(POST_FX_MOTION_BLUR_PRIMARY_SCREEN_SPACE_MOTION_INPUT, rtOutput.m_downscaled.primaryScreenSpaceMotionVector.view, nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_PRIMARY_SURFACE_FLAGS_INPUT, rtOutput.m_downscaled.primarySurfaceFlagsIntermediateTexture2.view(Resources::AccessType::Read), nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_PRIMARY_LINEAR_VIEW_Z_INPUT, rtOutput.m_downscaled.primaryLinearViewZ.view, nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_BLUE_NOISE_TEXTURE_INPUT, ctx->getResourceManager().getBlueNoiseTexture(ctx), nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_INPUT, motionBlurInputTexture.view, nullptr);
    ctx->bindResourceView(POST_FX_MOTION_BLUR_OUTPUT, motionBlurOutputTexture.view, nullptr);
    ctx->bindResourceSampler(POST_FX_MOTION_BLUR_NEAREST_SAMPLER, nearestSampler);
    ctx->bindResourceSampler(POST_FX_MOTION_BLUR_LINEAR_SAMPLER, linearSampler);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxMotionBlurShader::getShader());

    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  void dispatchPostLensEffects(
    Rc<DxvkContext> ctx,
    Rc<DxvkSampler> linearSampler,
    const PostFxArgs& postFxArgs,
    const VkExtent3D& workgroups,
    const Resources::Resource& postFxLensEffectInput,
    const Resources::Resource& postFxLensEffectOutput)
  {
    ScopedGpuProfileZone(ctx, "PostFx Lens Effect");

    ctx->pushConstants(0, sizeof(postFxArgs), &postFxArgs);

    ctx->bindResourceView(POST_FX_INPUT, postFxLensEffectInput.view, nullptr);
    ctx->bindResourceSampler(POST_FX_INPUT, linearSampler);
    ctx->bindResourceView(POST_FX_OUTPUT, postFxLensEffectOutput.view, nullptr);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxShader::getShader());

    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  namespace {
    // Simulate chromatic aberration offset scale by calculating the focal length differences of 3 Fraunhofer lines,
    // the wavelength of these lines are used for measuring chromatic aberrations
    // https://www.rp-photonics.com/chromatic_aberrations.html
    float2 calculateChromaticAberrationScale(const float chromaticAberrationAmount) {
      constexpr float lambdaC = 656.3f; // [nm] blue Fraunhofer F line from hydrogen
      constexpr float lambdaD = 589.2f; // [nm] orange Fraunhofer D line from sodium, in the region of maximum sensitivity of the human eye
      constexpr float lambdaF = 486.1f; // [nm] red Fraunhofer C line from hydrogen

      // https://www.rp-photonics.com/abbe_number.html
      constexpr float abbeNumber = 40.0f; // Use typical glass abbe number
      constexpr float focalD = 0.05f; // Use typical camera lens focal to represent focal of D line
      constexpr float fcFocalDiff = focalD / abbeNumber * 0.5f;

      const float2 scale = float2(fcFocalDiff * (lambdaC - lambdaD), fcFocalDiff * (lambdaD - lambdaF));

      return float2(scale.x * chromaticAberrationAmount, scale.y * chromaticAberrationAmount);
    }
  }

  HeatHaze& HeatHaze::get() {
    // Never destroyed: the views must not outlive the device at exit.
    static HeatHaze& s_haze = *new HeatHaze();
    return s_haze;
  }

  // One that is all of a picture, for drawing into and reading.
  static Rc<DxvkImageView> makeScreenView(DxvkContext* ctx, VkExtent3D extent, VkFormat format, VkImageUsageFlags usage, VkImageUsageFlags viewUsage, VkImageAspectFlags aspect, const char* name) {
    DxvkImageCreateInfo info;
    info.type        = VK_IMAGE_TYPE_2D;
    info.format      = format;
    info.flags       = 0;
    info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
    info.extent      = extent;
    info.numLayers   = 1;
    info.mipLevels   = 1;
    info.usage       = usage;
    info.stages      = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    info.access      = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    info.tiling      = VK_IMAGE_TILING_OPTIMAL;
    info.layout      = VK_IMAGE_LAYOUT_GENERAL;
    DxvkImageViewCreateInfo view;
    view.type      = VK_IMAGE_VIEW_TYPE_2D;
    view.format    = format;
    view.usage     = viewUsage;
    view.aspect    = aspect;
    view.minLevel  = 0;
    view.numLevels = 1;
    view.minLayer  = 0;
    view.numLayers = 1;
    const Rc<DxvkImage> image = ctx->getDevice()->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget, name);
    return ctx->getDevice()->createImageView(image, view);
  }

  float GameParticles::gunZNear = 0.0f;
  float GameParticles::gunViewportMaxZ = 0.0f;

  GameParticles& GameParticles::get() {
    // Never destroyed: the views must not outlive the device at exit.
    static GameParticles& s_particles = *new GameParticles();
    return s_particles;
  }

  void GameParticles::prepareDepth(DxvkContext* ctx, VkExtent3D extent) {
    extent.depth = 1;

    if (layer == nullptr || layer->imageInfo().extent.width != extent.width || layer->imageInfo().extent.height != extent.height) {
      const auto makeView = [&](auto... what) { return makeScreenView(ctx, extent, what...); };
      const VkImageUsageFlags target  = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      const VkImageUsageFlags storage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      const auto fits = [&](const Rc<DxvkImageView>& v) { return v != nullptr && v->imageInfo().extent.width == extent.width && v->imageInfo().extent.height == extent.height; };
      layer       = fits(givenLayer) ? givenLayer : makeView(VK_FORMAT_R16G16B16A16_SFLOAT, target, target, VK_IMAGE_ASPECT_COLOR_BIT, "game particles layer");
      sceneDepth  = fits(given) ? given : makeView(VK_FORMAT_R32_SFLOAT, storage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, storage, VK_IMAGE_ASPECT_COLOR_BIT, "game particles scene depth");
      depthTarget = makeView(VK_FORMAT_D32_SFLOAT, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK_IMAGE_ASPECT_DEPTH_BIT, "game particles depth");

      DxvkBufferCreateInfo info = {};
      info.size   = VkDeviceSize(extent.width) * extent.height * sizeof(float);
      info.usage  = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      depthCopy = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "game particles depth copy");

      // Nothing in front of the particles until the first frame has written its depth.
      VkClearColorValue farAway = {};
      farAway.float32[0] = 1.0f;
      ctx->clearColorImage(sceneDepth->image(), farAway, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 });
      pending = depthReady = false;
    }

    if (depthReady) {
      return;
    }
    depthReady = true;
    ctx->copyImageToBuffer(depthCopy, 0, 4u, 4u, sceneDepth->image(), { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 }, { 0, 0, 0 }, extent);
    ctx->copyBufferToImage(depthTarget->image(), { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 }, { 0, 0, 0 }, extent, depthCopy, 0, 4u, 4u);
  }

  void GameParticles::prepare(DxvkContext* ctx, VkExtent3D extent) {
    prepareDepth(ctx, extent);
    if (pending) {
      return;
    }
    pending = true;

    // The base class's clear: RtxContext's own takes every colour clear for the sky's.
    VkClearValue clear = {};
    clear.color.float32[3] = 1.0f;
    ctx->DxvkContext::clearRenderTarget(layer, VK_IMAGE_ASPECT_COLOR_BIT, clear);
  }

  GunEffectLayer& GunEffectLayer::flash() {
    static GunEffectLayer& s_flash = *new GunEffectLayer();   // never destroyed, as GameParticles
    return s_flash;
  }

  GunEffectLayer& GunEffectLayer::smoke() {
    static GunEffectLayer& s_smoke = *new GunEffectLayer();
    return s_smoke;
  }

  bool GunEffectLayer::begin(DxvkContext* ctx, const GunEffectDraw& draw) {
    // The sparks are gone within a second.
    if (this == &flash() && (draw.strength <= 0.0f
        || (GlobalTime::get().absoluteTimeMs() - drawnMs < 1000u && draw.strength < 0.3f * drawn.strength))) {
      return false;
    }

    const Rc<DxvkImageView>& model = GameParticles::get().layer;
    const bool isNew = layer == nullptr || layer->imageInfo().extent.width != model->imageInfo().extent.width
                    || layer->imageInfo().extent.height != model->imageInfo().extent.height;
    if (isNew) {
      DxvkImageCreateInfo own = model->imageInfo();
      own.sharing = DxvkSharedHandleInfo();
      layer = ctx->getDevice()->createImageView(
        ctx->getDevice()->createImage(own, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget, "gun flash layer"),
        model->info());
    }
    if (isNew || age != 0) {
      VkClearValue clear = {};
      clear.color.float32[3] = 1.0f;
      ctx->DxvkContext::clearRenderTarget(layer, VK_IMAGE_ASPECT_COLOR_BIT, clear);
      drawn = draw;
    }
    const float nearest = std::min(drawn.distance, draw.distance);
    if (draw.strength > drawn.strength) {
      drawn = draw;
    }
    drawn.distance = nearest;
    age = 0;
    drawnMs = GlobalTime::get().absoluteTimeMs();
    return true;
  }

  float GunEffectLayer::show(bool held, float& scale) {
    scale = 1.0f;
    if (layer == nullptr || age > (held ? 2u : 0u)) {
      return 0.0f;
    }
    // Held only where a frame takes longer than a flash lives, some 40 ms. It spreads and fades as the game's does.
    const uint64_t passedMs = GlobalTime::get().absoluteTimeMs() - drawnMs;
    const float shown = age == 0 ? 1.0f : passedMs >= 40u * age ? 1.0f - 0.3f * float(age) : 0.0f;
    scale += 0.5f * float(age);
    ++age;
    return shown;
  }

  static void applyGameParticles(Rc<RtxContext> ctx, const Resources::RaytracingOutput& rtOutput) {
    GameParticles& particles = GameParticles::get();
    if (particles.layer == nullptr) {
      return;
    }

    ScopedGpuProfileZone(ctx, "PostFx Game Particles");
    ctx->setFramePassStage(RtxFramePassStage::PostFX);

    const Resources::Resource& inOutColorTexture = rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D& imageSize = inOutColorTexture.image->info().extent;
    const VkExtent3D& layerSize = particles.layer->imageInfo().extent;
    const VkExtent3D& viewZSize = rtOutput.m_downscaled.primaryLinearViewZ.image->info().extent;

    PostFxGameParticlesArgs args = {};
    args.imageSize    = { imageSize.width, imageSize.height };
    args.layerSize    = { layerSize.width, layerSize.height };
    args.viewZSize    = { viewZSize.width, viewZSize.height };
    args.zNear        = particles.zNear;
    args.viewportMaxZ = particles.viewportMaxZ;
    args.hasParticles = particles.pending ? 1u : 0u;
    args.gunZNear        = GameParticles::gunZNear;
    args.gunViewportMaxZ = GameParticles::gunViewportMaxZ;
    GunEffectLayer& flash = GunEffectLayer::flash();
    GunEffectLayer& smoke = GunEffectLayer::smoke();
    float smokeScale;
    args.gunFlash         = flash.show(true, args.gunFlashScale);
    args.gunFlashDistance = flash.drawn.distance;
    args.gunFlashMiddle   = { flash.drawn.u, flash.drawn.v };
    args.gunSmokeDistance = smoke.show(false, smokeScale) > 0.0f ? smoke.drawn.distance : 0.0f;
    particles.pending = particles.depthReady = false;

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);

    ctx->bindResourceView(POST_FX_GAME_PARTICLES_LAYER_INPUT, particles.layer, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_PRIMARY_LINEAR_VIEW_Z_INPUT, rtOutput.m_downscaled.primaryLinearViewZ.view, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_COLOR_INPUT_OUTPUT, inOutColorTexture.view, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_SCENE_DEPTH_OUTPUT, particles.sceneDepth, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_PRIMARY_SURFACE_FLAGS_INPUT, rtOutput.m_downscaled.primarySurfaceFlags.view, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_GUN_FLASH_INPUT, flash.layer != nullptr ? flash.layer : particles.layer, nullptr);
    ctx->bindResourceView(POST_FX_GAME_PARTICLES_GUN_SMOKE_INPUT, smoke.layer != nullptr ? smoke.layer : particles.layer, nullptr);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxGameParticlesShader::getShader());

    const VkExtent3D covered = { std::max(imageSize.width, layerSize.width), std::max(imageSize.height, layerSize.height), 1 };
    const VkExtent3D workgroups = util::computeBlockCount(covered, VkExtent3D { POST_FX_TILE_SIZE, POST_FX_TILE_SIZE, 1 });
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);
  }

  EngineFog& EngineFog::get() {
    static EngineFog s_fog;
    return s_fog;
  }

  EngineFog& EngineFog::sky() {
    static EngineFog s_fog;
    return s_fog;
  }

  // Where the game's heat haze makes each pixel look, and with what tint (post_fx_haze_sheet_fragment).
  static void drawHazeSheets(RtxContext* ctx, const Rc<DxvkSampler>& sampler, HeatHaze& haze, VkExtent3D extent) {
    extent.depth = 1;
    if (haze.uv == nullptr || haze.uv->imageInfo().extent != extent) {
      const VkImageUsageFlags color = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      const VkImageUsageFlags depth = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      haze.uv    = makeScreenView(ctx, extent, VK_FORMAT_R32G32_SFLOAT,       color, color, VK_IMAGE_ASPECT_COLOR_BIT, "heat haze uv");
      haze.tint  = makeScreenView(ctx, extent, VK_FORMAT_R16G16B16A16_SFLOAT, color, color, VK_IMAGE_ASPECT_COLOR_BIT, "heat haze tint");
      haze.depth = makeScreenView(ctx, extent, VK_FORMAT_D32_SFLOAT,          depth, depth, VK_IMAGE_ASPECT_DEPTH_BIT, "heat haze depth");
    }

    std::vector<float> constants;
    haze.zNear = haze.viewportMaxZ = 0.0f;
    for (HazeDraw& draw : haze.draws) {
      draw.args.row = uint32_t(constants.size() / 4u);
      constants.insert(constants.end(), draw.constants.begin(), draw.constants.end());
      // The world camera's, not the gun's, which is squeezed into the front of the depth range.
      if (draw.viewportMaxZ > haze.viewportMaxZ) {
        haze.zNear        = draw.zNear;
        haze.viewportMaxZ = draw.viewportMaxZ;
      }
    }
    const VkDeviceSize size = constants.size() * sizeof(float);
    if (haze.constants == nullptr || haze.constants->info().size < size) {
      DxvkBufferCreateInfo info = {};
      info.size   = size * 2u;
      info.usage  = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
      info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
      haze.constants = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "heat haze constants");
    }
    ctx->writeToBuffer(haze.constants, 0, size, constants.data());
    ctx->emitMemoryBarrier(0, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);

    // The base class's clear: RtxContext's own takes every colour clear for the sky's.
    VkClearValue clear = {};
    ctx->DxvkContext::clearRenderTarget(haze.uv, VK_IMAGE_ASPECT_COLOR_BIT, clear);
    clear.color.float32[3] = 1.0f;
    ctx->DxvkContext::clearRenderTarget(haze.tint, VK_IMAGE_ASPECT_COLOR_BIT, clear);
    clear = {};
    clear.depthStencil.depth = 1.0f;
    ctx->DxvkContext::clearRenderTarget(haze.depth, VK_IMAGE_ASPECT_DEPTH_BIT, clear);

    DxvkRenderTargets targets;
    targets.color[0] = { haze.uv, VK_IMAGE_LAYOUT_GENERAL };
    targets.color[1] = { haze.tint, VK_IMAGE_LAYOUT_GENERAL };
    targets.depth    = { haze.depth, VK_IMAGE_LAYOUT_GENERAL };
    ctx->bindRenderTargets(targets);

    ctx->setInputAssemblyState({ VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE, 0 });
    ctx->setInputLayout(0, nullptr, 0, nullptr);
    DxvkMultisampleState multisample = {};
    multisample.sampleMask = 0xffffffff;
    ctx->setMultisampleState(multisample);
    ctx->setLogicOpState({ VK_FALSE, VK_LOGIC_OP_NO_OP });

    // The game's own colour blend; alpha keeps how much of the background is left.
    DxvkBlendMode blend = {};
    blend.enableBlending = VK_TRUE;
    blend.colorSrcFactor = VK_BLEND_FACTOR_SRC_ALPHA;
    blend.colorDstFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp   = VK_BLEND_OP_ADD;
    blend.alphaSrcFactor = VK_BLEND_FACTOR_ZERO;
    blend.alphaDstFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.alphaBlendOp   = VK_BLEND_OP_ADD;
    blend.writeMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    ctx->setBlendMode(0, blend);
    ctx->setBlendMode(1, blend);

    // ponytail: one depth per pixel, the last sheet drawn (the game sorts far to near).
    DxvkDepthStencilState depth = {};
    depth.enableDepthTest  = VK_TRUE;
    depth.enableDepthWrite = VK_TRUE;
    depth.depthCompareOp   = VK_COMPARE_OP_ALWAYS;
    ctx->setDepthStencilState(depth);

    ctx->bindShader(VK_SHADER_STAGE_VERTEX_BIT, HazeSheetVertexShader::getShader());
    ctx->bindShader(VK_SHADER_STAGE_FRAGMENT_BIT, HazeSheetFragmentShader::getShader());
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_GEOMETRY_BIT, nullptr);
    ctx->bindResourceBuffer(POST_FX_HAZE_SHEET_CONSTANTS, DxvkBufferSlice(haze.constants));
    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

    const Rc<DxvkSampler> repeat = ctx->getResourceManager().getSampler(
      VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT);
    const Rc<DxvkImageView> white = ctx->getResourceManager().getWhiteTexture(ctx);
    for (HazeDraw& draw : haze.draws) {
      const VkViewport viewport = { 0.0f, float(extent.height), float(extent.width), -float(extent.height), draw.minDepth, draw.maxDepth };
      const VkRect2D scissor = { { 0, 0 }, { extent.width, extent.height } };
      ctx->setViewports(1, &viewport, &scissor);
      DxvkRasterizerState raster = {};
      raster.depthClipEnable  = VK_TRUE;
      raster.polygonMode      = VK_POLYGON_MODE_FILL;
      raster.cullMode         = draw.cull;
      raster.frontFace        = draw.front;
      raster.sampleCount      = VK_SAMPLE_COUNT_1_BIT;
      raster.conservativeMode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
      ctx->setRasterizerState(raster);

      const Rc<DxvkImageView>* const pictures[3] = { &draw.normal[0], &draw.normal[1], &draw.opacity };
      for (uint32_t i = 0; i < 3u; ++i) {
        ctx->bindResourceView(POST_FX_HAZE_SHEET_NORMAL_0_INPUT + i, *pictures[i] != nullptr ? *pictures[i] : white, nullptr);
        ctx->bindResourceSampler(POST_FX_HAZE_SHEET_NORMAL_0_INPUT + i, repeat);
      }
      ctx->bindResourceBuffer(POST_FX_HAZE_SHEET_VERTICES, draw.vertices);
      ctx->bindResourceBuffer(POST_FX_HAZE_SHEET_INDICES, draw.indices);
      draw.args.invTargetSize = { 1.0f / float(extent.width), 1.0f / float(extent.height) };
      ctx->pushConstants(0, sizeof(draw.args), &draw.args);
      ctx->draw(draw.count, 1, 0, 0);
    }
    ctx->bindRenderTargets(DxvkRenderTargets());
  }

  void DxvkPostFx::dispatchHeatHaze(
    Rc<RtxContext> ctx,
    Rc<DxvkSampler> linearSampler,
    const Resources::RaytracingOutput& rtOutput)
  {
    // In the game's order: the fog is part of its surfaces (composite.comp.slang), the particles
    // go over those, and the haze bends it all.
    applyGameParticles(ctx, rtOutput);

    HeatHaze& haze = HeatHaze::get();
    if (haze.draws.empty()) {
      return;
    }

    ScopedGpuProfileZone(ctx, "PostFx Heat Haze");
    ctx->setFramePassStage(RtxFramePassStage::PostFX);
    drawHazeSheets(ctx.ptr(), linearSampler, haze, rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite).image->info().extent);
    haze.draws.clear();

    const Resources::Resource& inOutColorTexture = rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D& inputSize = inOutColorTexture.image->info().extent;
    const VkExtent3D& hazeSize = haze.uv->imageInfo().extent;
    const VkExtent3D& viewZSize = rtOutput.m_downscaled.primaryLinearViewZ.image->info().extent;
    const VkExtent3D workgroups = util::computeBlockCount(inputSize, VkExtent3D { POST_FX_TILE_SIZE , POST_FX_TILE_SIZE, 1 } );

    PostFxHeatHazeArgs args = {};
    args.imageSize = { (uint)inputSize.width, (uint)inputSize.height };
    args.invImageSize = { 1.0f / (float) inputSize.width, 1.0f / (float) inputSize.height };
    args.hazeSize = { (float) hazeSize.width, (float) hazeSize.height };
    args.viewZSize = { (float) viewZSize.width, (float) viewZSize.height };
    args.zNear = haze.zNear;
    args.viewportMaxZ = haze.viewportMaxZ;

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    ctx->pushConstants(0, sizeof(args), &args);

    ctx->bindResourceView(POST_FX_HEAT_HAZE_COLOR_INPUT, inOutColorTexture.view, nullptr);
    ctx->bindResourceSampler(POST_FX_HEAT_HAZE_COLOR_INPUT, linearSampler);
    ctx->bindResourceView(POST_FX_HEAT_HAZE_UV_INPUT, haze.uv, nullptr);
    ctx->bindResourceView(POST_FX_HEAT_HAZE_TINT_INPUT, haze.tint, nullptr);
    ctx->bindResourceView(POST_FX_HEAT_HAZE_DEPTH_INPUT, haze.depth, nullptr);
    ctx->bindResourceView(POST_FX_HEAT_HAZE_PRIMARY_LINEAR_VIEW_Z_INPUT, rtOutput.m_downscaled.primaryLinearViewZ.view, nullptr);
    ctx->bindResourceView(POST_FX_HEAT_HAZE_OUTPUT, rtOutput.m_postFxIntermediateTexture.view(Resources::AccessType::Write), nullptr);

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxHeatHazeShader::getShader());
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);

    ctx->copyImage(
      inOutColorTexture.image,
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      rtOutput.m_postFxIntermediateTexture.image(Resources::AccessType::Read),
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      inputSize);
  }

  void DxvkPostFx::dispatchMotionBlur(
    Rc<RtxContext> ctx,
    Rc<DxvkSampler> nearestSampler,
    Rc<DxvkSampler> linearSampler,
    const uvec2& mainCameraResolution,
    const uint32_t frameIdx,
    const Resources::RaytracingOutput& rtOutput,
    const bool cameraCutDetected)
  {
    if (!enable()) {
      return;
    }
    if (cameraCutDetected || !isMotionBlurEnabled()) {
      return;
    }

    assert(motionBlurSampleCount() <= 10);

    ScopedGpuProfileZone(ctx, "PostFx Motion Blur");
    ctx->setFramePassStage(RtxFramePassStage::PostFX);

    const Resources::Resource& inOutColorTexture = rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D& inputSize = inOutColorTexture.image->info().extent;
    const VkExtent3D workgroups = util::computeBlockCount(inputSize, VkExtent3D { POST_FX_TILE_SIZE , POST_FX_TILE_SIZE, 1 } );

    PostFxArgs postFxArgs = {};
    postFxArgs.imageSize = { (uint)inputSize.width, (uint)inputSize.height };
    postFxArgs.invImageSize = { 1.0f / (float) inputSize.width, 1.0f / (float) inputSize.height };
    postFxArgs.invMainCameraResolution = float2(1.0f / (float)mainCameraResolution.x, 1.0f / (float)mainCameraResolution.y);
    postFxArgs.inputOverOutputViewSize = float2((float)mainCameraResolution.x * postFxArgs.invImageSize.x, (float)mainCameraResolution.y * postFxArgs.invImageSize.y);
    postFxArgs.frameIdx = frameIdx;
    postFxArgs.enableMotionBlurNoiseSample = enableMotionBlurNoiseSample();
    postFxArgs.enableMotionBlurEmissive = enableMotionBlurEmissive();
    postFxArgs.motionBlurSampleCount = motionBlurSampleCount();
    postFxArgs.exposureFraction = exposureFraction();
    postFxArgs.blurDiameterFraction = blurDiameterFraction();
    postFxArgs.motionBlurMinimumVelocityThresholdInPixel = motionBlurMinimumVelocityThresholdInPixel();
    postFxArgs.motionBlurDynamicDeduction = motionBlurDynamicDeduction();
    postFxArgs.jitterStrength = motionBlurJitterStrength();
    postFxArgs.motionBlurDlfgDeduction = ctx->isDLFGEnabled() ?
      1.0f / static_cast<float>(ctx->dlfgInterpolatedFrameCount() + 1) : 1.0f;

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

    const Resources::Resource& postFxIntermediateTexture =
      rtOutput.m_postFxIntermediateTexture.resource(Resources::AccessType::Write);
    dispatchMotionBlurInternal(
      ctx,
      nearestSampler, linearSampler,
      postFxArgs,
      workgroups,
      rtOutput,
      inOutColorTexture, postFxIntermediateTexture);

    // Copy the blurred result back into the final output so downstream passes can read it.
    ctx->copyImage(
      inOutColorTexture.image,
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      rtOutput.m_postFxIntermediateTexture.image(Resources::AccessType::Read),
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      inputSize);
  }

  void DxvkPostFx::dispatchLensEffects(
    Rc<RtxContext> ctx,
    Rc<DxvkSampler> linearSampler,
    const uvec2& mainCameraResolution,
    const uint32_t frameIdx,
    const Resources::RaytracingOutput& rtOutput)
  {
    if (!enable()) {
      return;
    }
    if (!isChromaticAberrationEnabled() && !isVignetteEnabled()) {
      return;
    }

    ScopedGpuProfileZone(ctx, "PostFx Lens Effects");
    ctx->setFramePassStage(RtxFramePassStage::PostFX);

    const Resources::Resource& inOutColorTexture = rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D& inputSize = inOutColorTexture.image->info().extent;
    const VkExtent3D workgroups = util::computeBlockCount(inputSize, VkExtent3D { POST_FX_TILE_SIZE , POST_FX_TILE_SIZE, 1 } );

    PostFxArgs postFxArgs = {};
    postFxArgs.imageSize = { (uint)inputSize.width, (uint)inputSize.height };
    postFxArgs.invImageSize = { 1.0f / (float) inputSize.width, 1.0f / (float) inputSize.height };
    postFxArgs.invMainCameraResolution = float2(1.0f / (float)mainCameraResolution.x, 1.0f / (float)mainCameraResolution.y);
    postFxArgs.inputOverOutputViewSize = float2((float)mainCameraResolution.x * postFxArgs.invImageSize.x, (float)mainCameraResolution.y * postFxArgs.invImageSize.y);
    postFxArgs.frameIdx = frameIdx;
    postFxArgs.chromaticCenterAttenuationAmount = chromaticCenterAttenuationAmount();
    postFxArgs.chromaticAberrationScale = calculateChromaticAberrationScale(isChromaticAberrationEnabled() ? chromaticAberrationAmount() : 0.0f);
    postFxArgs.vignetteIntensity = isVignetteEnabled() ? vignetteIntensity() : 0.0f;
    postFxArgs.vignetteRadius = vignetteRadius();
    postFxArgs.vignetteSoftness = vignetteSoftness();

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);

    const Resources::Resource& postFxIntermediateTexture =
      rtOutput.m_postFxIntermediateTexture.resource(Resources::AccessType::Write);
    dispatchPostLensEffects(ctx, linearSampler, postFxArgs, workgroups,
                            inOutColorTexture, postFxIntermediateTexture);

    // The lens-effect shader uses a Sampler2D input and an RWTexture2D output. To keep the
    // input/output decoupled (and avoid sampling-while-writing hazards) we write into the
    // intermediate texture and copy it back into the final output.
    ctx->copyImage(
      inOutColorTexture.image,
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      rtOutput.m_postFxIntermediateTexture.image(Resources::AccessType::Read),
      { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
      { 0, 0, 0 },
      inputSize);
  }

  namespace {
    uint32_t bitCeilPow2(uint32_t v) {
      if (v == 0) {
        return 0;
      }

      // most significant bit
      unsigned long msb = 0;
      static_assert(sizeof(unsigned long) == sizeof(uint32_t));
      if (_BitScanReverse(&msb, v) == 0) {
        assert(0);
        return 0;
      }

      // if pow of 2, return itself
      if ((v & (v - 1)) == 0) {
        return msb;
      }
      return msb + 1;
    }

    uint32_t packColor(uint8_t r, uint8_t g, uint8_t  b) {
      return (r << 0) | (g << 8) | (b << 16);
    }
  }

  void DxvkPostFx::dispatchHighlighting(
    Rc<RtxContext> ctx,
    const Resources::RaytracingOutput& rtOutput,
    std::vector<uint32_t>&& objectPickingValuesToHighlight,
    const std::optional<Vector2i>& pixelToHighlight,
    HighlightColor color) {
    static_assert(sizeof(ObjectPickingValue) == sizeof(objectPickingValuesToHighlight[0]));
    if (!rtOutput.m_downscaled.primaryObjectPicking.isValid()) {
      return;
    }
    if (objectPickingValuesToHighlight.empty() && !pixelToHighlight) {
      return;
    }
    ScopedGpuProfileZone(ctx, "PostFx Highlight");

    const Resources::Resource& inOutColorTexture = rtOutput.m_downscaled.compositeOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D& inputSize = inOutColorTexture.image->info().extent;

    const auto workgroups = util::computeBlockCount(inputSize, VkExtent3D { POST_FX_TILE_SIZE , POST_FX_TILE_SIZE, 1 });

    uint32_t valuesToHighlightCountPow;
    {
      // deduplicate and sort to perform binary search in the shader
      std::vector<uint32_t>& sorted = objectPickingValuesToHighlight;
      {
        if (sorted.size() > POST_FX_HIGHLIGHTING_MAX_VALUES) {
          sorted.resize(POST_FX_HIGHLIGHTING_MAX_VALUES);
          ONCE(Logger::warn("Too many values to highlight, some objects will be omitted."));
        }
        auto newEnd = std::unique(sorted.begin(), sorted.end());
        sorted.erase(newEnd, sorted.end());
        std::sort(sorted.begin(), sorted.end());
      }

      valuesToHighlightCountPow = bitCeilPow2(static_cast<uint32_t>(sorted.size()));

      // fill invalid values as POST_FX_HIGHLIGHTING_INVALID_VALUE
      {
        const size_t validCount = sorted.size();
        sorted.resize(1 << valuesToHighlightCountPow);
        for (size_t i = validCount; i < sorted.size(); i++) {
          sorted[i] = POST_FX_HIGHLIGHTING_INVALID_VALUE;
        }
      }

      if (m_highlightingValues == nullptr) {
        auto info = DxvkBufferCreateInfo {};
        {
          info.usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
          info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
          info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
          info.size = align(POST_FX_HIGHLIGHTING_MAX_VALUES * sizeof(ObjectPickingValue), kBufferAlignment);
        }
        m_highlightingValues = ctx->getDevice()->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "Highlight Buffer");
      }

      if (!sorted.empty()) {
        ctx->writeToBuffer(m_highlightingValues, 0, sorted.size() * sizeof(ObjectPickingValue), sorted.data());
      }
    }

    auto args = PostFxHighlightingArgs {};
    {
      args.imageSize = { inputSize.width, inputSize.height };
      args.desaturateNonHighlighted = desaturateOthersOnHighlight() ? 1 : 0;
      args.timeSinceStartMS = (float)GlobalTime::get().absoluteTimeMs();
      args.pixel = pixelToHighlight ? int2 { pixelToHighlight->x, pixelToHighlight->y } : int2 { -1, -1 };
      args.highlightColorPacked =
        color == HighlightColor::World ? packColor(118, 185, 0) :
        color == HighlightColor::UI ? packColor(66, 150, 250) :
        color == HighlightColor::FromVariable ? packColor(g_customHighlightColor[0], g_customHighlightColor[1], g_customHighlightColor[2]) :
        packColor(255, 255, 255);
      args.valuesToHighlightCountPow = valuesToHighlightCountPow;
      args.missLinearViewZ = rtOutput.m_raytraceArgs.primaryDirectMissLinearViewZ;
    }

    ctx->pushConstants(0, sizeof(args), &args);

    const Resources::Resource* lastOutput =
      &rtOutput.m_postFxIntermediateTexture.resource(Resources::AccessType::Write);

    ctx->bindResourceView(POST_FX_HIGHLIGHT_INPUT, inOutColorTexture.view, nullptr);
    ctx->bindResourceView(POST_FX_HIGHLIGHT_OBJECT_PICKING_INPUT, rtOutput.m_downscaled.primaryObjectPicking.view, nullptr);
    ctx->bindResourceView(POST_FX_HIGHLIGHT_PRIMARY_LINEAR_VIEW_Z_INPUT, rtOutput.m_downscaled.primaryLinearViewZ.view, nullptr);
    ctx->bindResourceView(POST_FX_HIGHLIGHT_OUTPUT, lastOutput->view, nullptr);
    ctx->bindResourceBuffer(POST_FX_HIGHLIGHT_VALUES, DxvkBufferSlice(m_highlightingValues, 0, m_highlightingValues->info().size));

    ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, PostFxHighlightShader::getShader());
    ctx->dispatch(workgroups.width, workgroups.height, workgroups.depth);

    // Copy to the output texture if the final output is not the input texture
    if (lastOutput->image != inOutColorTexture.image) {
      ctx->copyImage(
        inOutColorTexture.image,
        { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        { 0, 0, 0 },
        rtOutput.m_postFxIntermediateTexture.image(Resources::AccessType::Read),
        { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        { 0, 0, 0 },
        inputSize);
    }
  }
}
