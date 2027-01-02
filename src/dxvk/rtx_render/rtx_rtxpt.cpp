#include "rtx_rtxpt.h"
#include "dxvk_device.h"
#include "dxvk_scoped_annotation.h"
#include "rtx_composite.h"
#include "rtx_context.h"
#include "rtx_engine_fog.h"
#include "rtx_imgui.h"
#include "rtx_options.h"
#include "rtx_shader_manager.h"
#include "rtx_spatially_hashed_radiance_cache.h"

#include "rtx/pass/rtxpt/rtxpt_args.h"

#include <rtx_shaders/rtxpt_lamp_grid.h>
#include <rtx_shaders/rtxpt_light_cache_update.h>
#include <rtx_shaders/rtxpt_light_volume.h>
#include <rtx_shaders/rtxpt_particles_fragment.h>
#include <rtx_shaders/rtxpt_particles_vertex.h>
#include <rtx_shaders/rtxpt_pathtrace.h>
#include <rtx_shaders/rtxpt_pathtrace_cached.h>
#include <rtx_shaders/rtxpt_pathtrace_ser.h>
#include <rtx_shaders/rtxpt_pathtrace_ser_cached.h>

namespace dxvk {

  namespace {
    class RtxptRayGenShader : public ManagedShader {
    public:
      BINDLESS_ENABLED()

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS

        CONSTANT_BUFFER(RTXPT_BINDING_CONSTANTS)
        STRUCTURED_BUFFER(RTXPT_BINDING_LAMP_GRID)
        STRUCTURED_BUFFER(RTXPT_BINDING_LIGHT_VOLUME)
        SAMPLERCUBE(RTXPT_BINDING_SKY_PROBE)
        SAMPLER2D(RTXPT_BINDING_SKY_LIGHT)

        RW_TEXTURE2D(RTXPT_BINDING_COLOR_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_MOTION_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_DEPTH_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_ALBEDO_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_SPECULAR_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_NORMAL_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_ROUGHNESS_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_DISOCCLUSION_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_SHARED_FLAGS_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_SURFACE_FLAGS_OUTPUT)
        RW_TEXTURE2D(RTXPT_BINDING_LINEAR_VIEW_Z)

        RW_STRUCTURED_BUFFER(RTXPT_BINDING_SHARC_HASH_ENTRIES)
        RW_STRUCTURED_BUFFER(RTXPT_BINDING_SHARC_ACCUMULATION)
        RW_STRUCTURED_BUFFER(RTXPT_BINDING_SHARC_RESOLVED)
        RW_STRUCTURED_BUFFER(RTXPT_BINDING_SHARC_COUNTERS)
      END_PARAMETER()
    };

    class RtxptLightVolumeShader : public ManagedShader {
      SHADER_SOURCE(RtxptLightVolumeShader, VK_SHADER_STAGE_COMPUTE_BIT, rtxpt_light_volume)
      BINDLESS_ENABLED()

      BEGIN_PARAMETER()
        COMMON_RAYTRACING_BINDINGS

        CONSTANT_BUFFER(RTXPT_BINDING_CONSTANTS)
        STRUCTURED_BUFFER(RTXPT_BINDING_LAMP_GRID)
        RW_STRUCTURED_BUFFER(RTXPT_BINDING_LIGHT_VOLUME)
        STRUCTURED_BUFFER(RTXPT_BINDING_LIGHT_VOLUME_HISTORY)
      END_PARAMETER()
    };

    #define RTXPT_PARTICLE_BINDINGS                               \
      BINDLESS_ENABLED()                                          \
      PUSH_CONSTANTS(RtxptParticleArgs)                           \
      BEGIN_PARAMETER()                                           \
        STRUCTURED_BUFFER(BINDING_SURFACE_DATA_BUFFER)            \
        STRUCTURED_BUFFER(BINDING_SURFACE_MATERIAL_DATA_BUFFER)   \
        STRUCTURED_BUFFER(BINDING_SURFACE_MATERIAL_EXT_DATA_BUFFER) \
        CONSTANT_BUFFER(BINDING_CONSTANTS)                        \
        CONSTANT_BUFFER(RTXPT_BINDING_CONSTANTS)                  \
        STRUCTURED_BUFFER(RTXPT_BINDING_LIGHT_VOLUME)             \
        TEXTURE2D(RTXPT_BINDING_LINEAR_VIEW_Z)                    \
        ACCELERATION_STRUCTURE(BINDING_ACCELERATION_STRUCTURE)    \
        SAMPLERCUBE(RTXPT_BINDING_SKY_PROBE)                      \
      END_PARAMETER()

    class RtxptParticleVertexShader : public ManagedShader {
      SHADER_SOURCE(RtxptParticleVertexShader, VK_SHADER_STAGE_VERTEX_BIT, rtxpt_particles_vertex)
      RTXPT_PARTICLE_BINDINGS
      INTERFACE_OUTPUT_SLOTS(0x7f);   // one bit per TEXCOORD
    };

    class RtxptParticleFragmentShader : public ManagedShader {
      SHADER_SOURCE(RtxptParticleFragmentShader, VK_SHADER_STAGE_FRAGMENT_BIT, rtxpt_particles_fragment)
      RTXPT_PARTICLE_BINDINGS
      INTERFACE_INPUT_SLOTS(0x7f);
      INTERFACE_OUTPUT_SLOTS(1);      // one bit per target
    };

    class RtxptLampGridShader : public ManagedShader {
      SHADER_SOURCE(RtxptLampGridShader, VK_SHADER_STAGE_COMPUTE_BIT, rtxpt_lamp_grid)

      BEGIN_PARAMETER()
        CONSTANT_BUFFER(RTXPT_LAMP_GRID_BINDING_CONSTANTS)
        STRUCTURED_BUFFER(RTXPT_LAMP_GRID_BINDING_LIGHTS)
        RW_STRUCTURED_BUFFER(RTXPT_LAMP_GRID_BINDING_OUTPUT)
      END_PARAMETER()
    };
  }

  RtxptPass::RtxptPass(DxvkDevice* device) : CommonDeviceObject(device) {
    DxvkBufferCreateInfo info;
    info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    info.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
    info.size = sizeof(RtxptArgs);
    m_constants = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "RTXPT constant buffer");

    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_RAY_TRACING_SHADER_BIT_KHR;
    info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    info.size = RTXPT_LAMP_GRID_CELLS * RTXPT_LAMP_GRID_SLOTS * 2 * sizeof(uint32_t);
    m_lampGrid = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "RTXPT lamp grid");

    info.stages |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
    info.size = RTXPT_LAMP_GRID_CELLS * 2 * sizeof(Vector4);
    for (Rc<DxvkBuffer>& volume : m_lightVolume) {
      volume = device->createBuffer(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "RTXPT light volume");
    }
  }

  bool RtxptPass::isActive() {
    return RtxOptions::integrateIndirectMode() == IntegrateIndirectMode::RTXPT;
  }

  void RtxptPass::dispatch(RtxContext* ctx, const Resources::RaytracingOutput& rtOutput) {
    ScopedGpuProfileZone(ctx, "RTXPT");
    ctx->setFramePassStage(RtxFramePassStage::IndirectIntegration);

    const auto& out = rtOutput.m_downscaled;
    const Rc<DxvkSampler> sampler = ctx->getResourceManager().getSampler(
      VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);

    SceneManager& scene = m_device->getCommon()->getSceneManager();
    const LightRangeInfo& lamps = rtOutput.m_raytraceArgs.lightRanges[lightTypeSphere];

    RtxptArgs args = {};
    if (gameFog()) {
      const EngineFog::Params fog = EngineFog::get().read();
      const EngineFog::Params skyFog = EngineFog::sky().read();
      static_assert(sizeof(args.fog) == sizeof(fog));
      memcpy(args.fog, &fog, sizeof(fog));
      memcpy(args.skyFog, &skyFog, sizeof(skyFog));
    }
    const uint32_t frame = m_device->getCurrentFrameId();
    args.cameraPosition = scene.getCamera().getPosition();
    args.previousCameraPosition = m_lightVolumeCamera;
    args.lightVolumeHasHistory = m_lightVolumeFrame + 1 == frame ? 1 : 0;
    float jitter[2];
    scene.getCamera().getJittering(jitter);
    args.jitter = vec2(jitter[0], jitter[1]);
    args.lampOffset = lamps.offset;
    args.lampCount = lamps.count;
    args.bounceCount = bounceCount();
    args.diffuseBounceCount = diffuseBounceCount();
    args.lightCandidates = lightCandidates();
    args.fireflyThreshold = fireflyThreshold();
    args.skyFromProbe = CompositePass::skyUseProbeForPrimaryRays() ? 1 : 0;
    args.useLampGrid = lampGrid() && lamps.count > 0 ? 1 : 0;
    args.frameIdx = frame;
    args.hasParticles = particles() && particleReflections() ? 1 : 0;

    // Whether the light cache pays. While it does not, one block in 16 counts, every 16th frame.
    SpatiallyHashedRadianceCache& sharc = m_device->getCommon()->metaSpatiallyHashedRadianceCache();
    if (const uint32_t paths = sharc.isActive() ? sharc.getNumberOfUpdatePaths() : 0) {
      m_bounces = lerp(m_bounces, float(sharc.getNumberOfUpdateRecords()) / paths - 1.0f, 0.2f);
    }
    m_usesLightCache = m_bounces >= lightCacheMinBounces() * (m_usesLightCache ? 0.8f : 1.0f);
    args.lightCacheStep = m_usesLightCache ? 1 : 4;
    if (frame % 300 == 0) {
      Logger::info(str::format("[RtxptLightCache] bounces=", m_bounces, " used=", m_usesLightCache));
    }
    ctx->updateBuffer(m_constants, 0, sizeof(args), &args);
    ctx->getCommandList()->trackResource<DxvkAccess::Read>(m_constants);

    if (args.useLampGrid) {
      ScopedGpuProfileZone(ctx, "RTXPT Lamp Grid");
      ctx->bindResourceBuffer(RTXPT_LAMP_GRID_BINDING_CONSTANTS, DxvkBufferSlice(m_constants));
      ctx->bindResourceBuffer(RTXPT_LAMP_GRID_BINDING_LIGHTS, DxvkBufferSlice(scene.getLightManager().getLightBuffer()));
      ctx->bindResourceBuffer(RTXPT_LAMP_GRID_BINDING_OUTPUT, DxvkBufferSlice(m_lampGrid));
      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, RtxptLampGridShader::getShader());
      ctx->dispatch(RTXPT_LAMP_GRID_GROUPS, 1, 1);
    }

    ctx->markGpuStage();   // the lamp grid

    ctx->bindCommonRayTracingResources(rtOutput);
    ctx->bindResourceBuffer(RTXPT_BINDING_CONSTANTS, DxvkBufferSlice(m_constants));
    ctx->bindResourceBuffer(RTXPT_BINDING_LAMP_GRID, DxvkBufferSlice(m_lampGrid));

    if (particles()) {
      ScopedGpuProfileZone(ctx, "RTXPT Light Volume");
      std::swap(m_lightVolume[0], m_lightVolume[1]);
      m_lightVolumeFrame = frame;
      m_lightVolumeCamera = scene.getCamera().getPosition();
      ctx->bindResourceBuffer(RTXPT_BINDING_LIGHT_VOLUME, DxvkBufferSlice(m_lightVolume[0]));
      ctx->bindResourceBuffer(RTXPT_BINDING_LIGHT_VOLUME_HISTORY, DxvkBufferSlice(m_lightVolume[1]));
      ctx->bindShader(VK_SHADER_STAGE_COMPUTE_BIT, RtxptLightVolumeShader::getShader());
      ctx->dispatch(RTXPT_LAMP_GRID_CELLS / 64, 1, 1);
    }

    ctx->markGpuStage();   // the light volume

    ctx->bindResourceBuffer(RTXPT_BINDING_LIGHT_VOLUME, DxvkBufferSlice(m_lightVolume[0]));
    ctx->bindResourceView(RTXPT_BINDING_SKY_PROBE, ctx->getResourceManager().getSkyProbe(ctx).view, nullptr);
    ctx->bindResourceSampler(RTXPT_BINDING_SKY_PROBE, sampler);
    ctx->bindResourceView(RTXPT_BINDING_SKY_LIGHT, ctx->getResourceManager().getSkyMatte(ctx).view, nullptr);
    ctx->bindResourceSampler(RTXPT_BINDING_SKY_LIGHT, sampler);

    ctx->bindResourceView(RTXPT_BINDING_COLOR_OUTPUT, out.compositeOutput.view(Resources::AccessType::Write), nullptr);
    ctx->bindResourceView(RTXPT_BINDING_MOTION_OUTPUT, out.primaryScreenSpaceMotionVectorDLSSRR.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_DEPTH_OUTPUT, out.primaryDepthDLSSRR.view(Resources::AccessType::Write), nullptr);
    ctx->bindResourceView(RTXPT_BINDING_ALBEDO_OUTPUT, out.primaryAlbedo.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_SPECULAR_OUTPUT, out.primarySpecularAlbedo.view(Resources::AccessType::Write), nullptr);
    ctx->bindResourceView(RTXPT_BINDING_NORMAL_OUTPUT, out.primaryWorldShadingNormalDLSSRR.view(Resources::AccessType::Write), nullptr);
    ctx->bindResourceView(RTXPT_BINDING_ROUGHNESS_OUTPUT, out.primaryPerceptualRoughness.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_DISOCCLUSION_OUTPUT, out.primaryDisocclusionThresholdMix.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_SHARED_FLAGS_OUTPUT, out.sharedFlags.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_SURFACE_FLAGS_OUTPUT, out.primarySurfaceFlags.view, nullptr);
    ctx->bindResourceView(RTXPT_BINDING_LINEAR_VIEW_Z, out.primaryLinearViewZ.view, nullptr);

    const auto bindRayGen = [&](const Rc<DxvkShader>& shader, const char* name) {
      DxvkRaytracingPipelineShaders shaders;
      shaders.addGeneralShader(shader);
      shaders.debugName = name;
      if (RtxOptions::getEnableOpacityMicromap()) {
        shaders.pipelineFlags |= VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT;
      }
      ctx->bindRaytracingPipelineShaders(shaders);
    };

    const bool cached = sharc.isActive() && m_usesLightCache;
    if (cached || (sharc.isActive() && frame % 16 == 0)) {
      ScopedGpuProfileZone(ctx, "RTXPT Light Cache");
      sharc.bindRtxptResources(*ctx);
      bindRayGen(GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, RtxptRayGenShader, rtxpt_light_cache_update), "RTXPT Light Cache");
      const VkExtent3D paths = sharc.calcRaytracingResolution(out.compositeOutputExtent, true);
      ctx->traceRays(paths.width, paths.height, 1);
      sharc.dispatch(*ctx, rtOutput);
      ctx->setFramePassStage(RtxFramePassStage::IndirectIntegration);
      ctx->bindCommonRayTracingResources(rtOutput);   // the cache's own pass used four of these slots
    }

    // The light cache's time ends here, so the next one is the path tracer alone.
    ctx->markGpuStageBeforeNextDispatch();

    if (RtxOptions::isShaderExecutionReorderingInPathtracerIntegrateIndirectEnabled()) {
      bindRayGen(cached ? GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, RtxptRayGenShader, rtxpt_pathtrace_ser_cached)
                        : GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, RtxptRayGenShader, rtxpt_pathtrace_ser), "RTXPT (SER)");
    } else {
      bindRayGen(cached ? GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, RtxptRayGenShader, rtxpt_pathtrace_cached)
                        : GET_SHADER_VARIANT(VK_SHADER_STAGE_RAYGEN_BIT_KHR, RtxptRayGenShader, rtxpt_pathtrace), "RTXPT");
    }

    ctx->traceRays(out.compositeOutputExtent.width, out.compositeOutputExtent.height, 1);
  }

  void RtxptPass::drawParticles(RtxContext* ctx, const Resources::RaytracingOutput& rtOutput) {
    SceneManager& scene = ctx->getSceneManager();
    if (!particles() || m_lightVolumeFrame != m_device->getCurrentFrameId()) {
      return;
    }

    // Far to near. ponytail: whole meshes by their middle; inside one the game's own order stays.
    const Vector3 camera = scene.getCamera().getPosition();
    const std::vector<RtInstance*>& instances = scene.getAccelManager().getOrderedInstances();
    m_sheets.clear();
    for (uint32_t i = 0; i < instances.size(); i++) {
      const RtInstance* const instance = instances[i];
      // The bits of what the camera sees, in the two acceleration structures.
      if (instance == nullptr || instance->surface.alphaState.isDecal ||
          (instance->getVkInstance().mask & (instance->usesUnorderedApproximations() ? OBJECT_MASK_UNORDERED_ALL_GEOMETRY : OBJECT_MASK_ALPHA_BLEND)) == 0) {
        continue;
      }
      // One that stands in many places has a surface for each.
      const RtSurface& surface = instance->surface;
      const size_t place = i - instance->getSurfaceIndex();
      const size_t places = surface.instancesToObject ? surface.instancesToObject->size() : 1;
      if (place >= places) {
        continue;
      }
      const Matrix4 toWorld = surface.instancesToObject ? surface.objectToWorld * (*surface.instancesToObject)[place] : instance->getTransform();
      const Vector3 center = instance->getBlas()->input.getGeometryData().boundingBox.getTransformedCentroid(toWorld);
      m_sheets.push_back({ lengthSqr(center - camera), i, instance->getBlas()->modifiedGeometryData.calculatePrimitiveCount() });
    }
    if (m_sheets.empty()) {
      return;
    }
    std::sort(m_sheets.begin(), m_sheets.end(), [](const auto& a, const auto& b) { return a.distance > b.distance; });

    ScopedGpuProfileZone(ctx, "RTXPT Particles");
    ctx->setFramePassStage(RtxFramePassStage::PostFX);

    // What the passes before wrote for compute and ray tracing shaders
    ctx->emitMemoryBarrier(0, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR);

    const Resources::Resource& target = rtOutput.m_finalOutput.resource(Resources::AccessType::ReadWrite);
    const VkExtent3D extent = target.image->info().extent;
    DxvkRenderTargets targets;
    targets.color[0] = { target.view, VK_IMAGE_LAYOUT_GENERAL };
    ctx->bindRenderTargets(targets);
    const VkViewport viewport = { 0.0f, float(extent.height), float(extent.width), -float(extent.height), 0.0f, 1.0f };
    const VkRect2D scissor = { { 0, 0 }, { extent.width, extent.height } };
    ctx->setViewports(1, &viewport, &scissor);

    ctx->setInputAssemblyState({ VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE, 0 });
    ctx->setInputLayout(0, nullptr, 0, nullptr);
    DxvkRasterizerState raster = {};
    raster.depthClipEnable  = VK_TRUE;
    raster.polygonMode      = VK_POLYGON_MODE_FILL;
    raster.cullMode         = VK_CULL_MODE_NONE;
    raster.frontFace        = VK_FRONT_FACE_CLOCKWISE;
    raster.sampleCount      = VK_SAMPLE_COUNT_1_BIT;
    raster.conservativeMode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
    ctx->setRasterizerState(raster);
    DxvkMultisampleState multisample = {};
    multisample.sampleMask = 0xffffffff;
    ctx->setMultisampleState(multisample);
    ctx->setLogicOpState({ VK_FALSE, VK_LOGIC_OP_NO_OP });
    ctx->setDepthStencilState(DxvkDepthStencilState {});

    // The shader has multiplied by the cover already, so one blend does both smoke and light.
    DxvkBlendMode blend = {};
    blend.enableBlending = VK_TRUE;
    blend.colorSrcFactor = VK_BLEND_FACTOR_ONE;
    blend.colorDstFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    blend.colorBlendOp   = VK_BLEND_OP_ADD;
    blend.alphaSrcFactor = VK_BLEND_FACTOR_ZERO;
    blend.alphaDstFactor = VK_BLEND_FACTOR_ONE;
    blend.alphaBlendOp   = VK_BLEND_OP_ADD;
    blend.writeMask      = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    ctx->setBlendMode(0, blend);

    ctx->bindShader(VK_SHADER_STAGE_VERTEX_BIT, RtxptParticleVertexShader::getShader());
    ctx->bindShader(VK_SHADER_STAGE_FRAGMENT_BIT, RtxptParticleFragmentShader::getShader());
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, nullptr);
    ctx->bindShader(VK_SHADER_STAGE_GEOMETRY_BIT, nullptr);

    ctx->bindResourceBuffer(BINDING_SURFACE_DATA_BUFFER, DxvkBufferSlice(scene.getSurfaceBuffer()));
    ctx->bindResourceBuffer(BINDING_SURFACE_MATERIAL_DATA_BUFFER, DxvkBufferSlice(scene.getSurfaceMaterialBuffer()));
    ctx->bindResourceBuffer(BINDING_SURFACE_MATERIAL_EXT_DATA_BUFFER, DxvkBufferSlice(scene.getSurfaceMaterialExtensionBuffer()));
    ctx->bindResourceBuffer(BINDING_CONSTANTS, DxvkBufferSlice(ctx->getResourceManager().getConstantsBuffer()));
    ctx->bindResourceBuffer(RTXPT_BINDING_CONSTANTS, DxvkBufferSlice(m_constants));
    ctx->bindResourceBuffer(RTXPT_BINDING_LIGHT_VOLUME, DxvkBufferSlice(m_lightVolume[0]));
    ctx->bindResourceView(RTXPT_BINDING_LINEAR_VIEW_Z, rtOutput.m_downscaled.primaryLinearViewZ.view, nullptr);
    // For what glass mirrors
    ctx->bindAccelerationStructure(BINDING_ACCELERATION_STRUCTURE, ctx->getResourceManager().getTLAS(Tlas::Opaque).accelStructure);
    ctx->bindResourceView(RTXPT_BINDING_SKY_PROBE, ctx->getResourceManager().getSkyProbe(ctx).view, nullptr);
    ctx->bindResourceSampler(RTXPT_BINDING_SKY_PROBE,
      ctx->getResourceManager().getSampler(VK_FILTER_LINEAR, VK_SAMPLER_MIPMAP_MODE_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE));

    ctx->setPushConstantBank(DxvkPushConstantBank::RTX);
    for (const Sheet& sheet : m_sheets) {
      const RtxptParticleArgs args = { sheet.surface };
      ctx->pushConstants(0, sizeof(args), &args);
      ctx->draw(sheet.triangles * 3, 1, 0, 0);
    }
  }

  void RtxptPass::showImguiSettings() {
    RemixGui::Checkbox("Particles", &particlesObject());
    RemixGui::Checkbox("Particles In Reflections", &particleReflectionsObject());
    RemixGui::DragInt("Bounces", &bounceCountObject(), 0.1f, 0, 30);
    RemixGui::DragInt("Rough Bounces", &diffuseBounceCountObject(), 0.1f, 0, 30);
    RemixGui::DragInt("Lamps Compared Per Hit", &lightCandidatesObject(), 0.1f, 1, 32);
    RemixGui::Checkbox("Nearby Lamps First", &lampGridObject());
    RemixGui::Checkbox("Light Cache", &lightCacheObject());
    RemixGui::DragFloat("Light Cache From This Many Bounces", &lightCacheMinBouncesObject(), 0.01f, 0.0f, 10.0f);
    RemixGui::Checkbox("Game Fog", &gameFogObject());
    RemixGui::DragFloat("Firefly Threshold", &fireflyThresholdObject(), 0.01f, 0.0f, 1000.0f);
  }
}
