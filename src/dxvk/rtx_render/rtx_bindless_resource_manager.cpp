/*
* Copyright (c) 2022-2023, NVIDIA CORPORATION. All rights reserved.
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

#include "../dxvk_device.h"
#include "../dxvk_context.h"
#include "rtx_scene_manager.h"
#include "rtx_resources.h"
#include "rtx_bindless_resource_manager.h"

#include "../shaders/rtx/pass/common_binding_indices.h"
#include "../dxvk_descriptor.h"

namespace dxvk {

  BindlessResourceManager::BindlessResourceManager(DxvkDevice* device)
  : CommonDeviceObject(device) { 
    for (int i = 0; i < kMaxFramesInFlight; i++) {
      m_tables[Table::Textures][i].reset(new BindlessTable(this));
      m_tables[Table::Buffers][i].reset(new BindlessTable(this));
      m_tables[Table::Samplers][i].reset(new BindlessTable(this));
    }

    createGlobalBindlessDescPool();
  }

  const Rc<vk::DeviceFn> BindlessResourceManager::BindlessTable::vkd() const {
    return m_pManager->m_device->vkd();
  }

  VkDescriptorSet BindlessResourceManager::getGlobalBindlessTableSet(Table type) const {
    if (m_frameLastUpdated != m_device->getCurrentFrameId())
      throw DxvkError("Getting bindless table before it's been updated for this frame!!");

    return m_tables[type][currentIdx()]->bindlessDescSet;
  }

  void BindlessResourceManager::updateTextureSlots(const std::vector<TextureRef>& textures) {
    TextureTableStats stats;
    std::string dropped;
    m_changedTextureSlots.clear();

    const size_t had = m_textureSlots.size();
    m_textureSlots.resize(std::max(had, textures.size()));
    for (size_t i = 0; i < m_textureSlots.size(); ++i) {
      DxvkImageView* const now = i < textures.size() ? textures[i].getImageView() : nullptr;
      DxvkImageView* const was = std::exchange(m_textureSlots[i].view, now);
      if (now == was) {
        continue;
      }
      m_changedTextureSlots.push_back(uint32_t(i));
      if (i >= std::min(had, textures.size())) {
        continue;
      }
      if (was == nullptr) {
        ++stats.recovered;
      } else if (now != nullptr) {
        ++stats.changed;
      } else if (++stats.dropped <= 8u) {
        dropped += str::format(dropped.empty() ? "" : ",", i);
      }
    }
    m_textureSlots.resize(textures.size());

    // A slot that falls back to the dummy shows as a flicker of everything that uses it.
    if (stats.dropped != 0u || stats.recovered != 0u) {
      Logger::info(str::format("[BindlessDrop] f=", m_device->getCurrentFrameId(), " slots=", textures.size(),
        " dropped=", stats.dropped, " recovered=", stats.recovered, " firstDropped=[", dropped, "]"));
    }

    stats.slots = uint32_t(textures.size());
    stats.grew = uint32_t(textures.size() - std::min(had, textures.size()));
    m_texTableStats = stats;
  }

  void BindlessResourceManager::writeSamplerDescriptorSet(const std::vector<Rc<DxvkSampler>>& samplers, const VkDescriptorImageInfo& dummyDescriptor) {
    const size_t numDescriptors = std::max((size_t) 1, samplers.size()); // Must always leave 1 to have a valid binding set
    assert(numDescriptors <= kMaxBindlessResources);

    std::vector<VkDescriptorImageInfo> descriptorInfos(numDescriptors, dummyDescriptor);
    for (size_t i = 0; i < samplers.size(); ++i) {
      if (samplers[i] != nullptr) {
        descriptorInfos[i].sampler = samplers[i]->handle();
        descriptorInfos[i].imageView = nullptr;
      }
    }

    // NV-DXVK [BindlessTail]: leave no undefined slot in the table.
    //
    // The write above covers [0, liveCount). The binding is declared for
    // kMaxBindlessResources slots with VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT
    // and the set is allocated once and never cleared, so before this every
    // slot past liveCount was either uninitialised descriptor memory or a
    // stale live descriptor from an earlier, larger frame. Reading one is
    // undefined behaviour, and on NVIDIA that means the hardware follows the
    // arbitrary 64-bit address it finds -- a DMA page fault that takes the
    // device down, not a wrong pixel. Nothing bounds the index on the way in
    // (BUFFER_ARRAY is a raw geometries[NonUniformResourceIndex(idx)][elem]),
    // and the index reaches the shader through grow-only buffers, so an index
    // from a larger era stays readable after the scene shrinks.
    //
    // Two distinct windows, closed two different ways:
    //   - never-written slots: one whole-table dummy fill, once per set. This
    //     is the expensive branch and it runs exactly once per table per
    //     frame-in-flight, at startup.
    //   - slots that WERE live and are now past the count: re-dummied on the
    //     frames where the count drops. Those hold descriptors whose buffers
    //     are no longer tracked (trackResource runs only for written slots),
    //     so they can point at freed and unmapped memory.
    //
    // This does not fix a stale index -- it makes the read defined, so an
    // out-of-range index samples the dummy and gets counted instead of
    // killing the device.
    BindlessTable* const table = m_tables[Table::Samplers][currentIdx()].get();

    // createLayout declares every table -- samplers included -- for
    // kMaxBindlessResources, so that is the count that has to be defined.
    // (kMaxBindlessSamplers exists in the header but is referenced nowhere.)
    const uint32_t liveCount = uint32_t(numDescriptors);
    const uint32_t writeCount = table->fullyInitialized
      ? std::max(liveCount, table->liveSlots)   // only re-cover a shrink
      : kMaxBindlessResources;                  // one-time: define everything

    // resize() fills the tail with the dummy; [0, liveCount) is already built.
    descriptorInfos.resize(writeCount, dummyDescriptor);

    VkWriteDescriptorSet descWrites;
    memset(&descWrites, 0, sizeof(descWrites));
    descWrites.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descWrites.descriptorCount = writeCount;
    descWrites.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    descWrites.pImageInfo = descriptorInfos.data();

    table->updateDescriptors(descWrites);

    // Only claim the table is initialised once a write actually landed --
    // updateDescriptors returns without writing if the set allocation failed.
    const bool wrote = (table->bindlessDescSet != VK_NULL_HANDLE);
    const uint32_t reDummied = (writeCount > liveCount) ? (writeCount - liveCount) : 0u;

    if (wrote) {
      const bool wasFirstWrite = !table->fullyInitialized;
      table->fullyInitialized = true;
      table->liveSlots = liveCount;

      TableStats& stats = m_tableStats[Table::Samplers];
      stats.live = liveCount;
      stats.peakLive = std::max(stats.peakLive, liveCount);
      // The one-time fill covers the whole table and would report a
      // meaningless ~64k "shrink"; only a real shrink is interesting.
      stats.reDummied = wasFirstWrite ? 0u : reDummied;
    }
  }

  bool BindlessResourceManager::prepareSceneData(
      const Rc<DxvkContext> ctx,
      const std::vector<TextureRef>& rtTextures,
      const std::vector<RaytraceBuffer>& rtBuffers,
      const std::vector<uint32_t>& updatedBufferSlots,
      const std::vector<Rc<DxvkSampler>>& samplers) {
    ScopedCpuProfileZone();
    if (m_frameLastUpdated == m_device->getCurrentFrameId()) {
      Logger::debug("Updating bindless tables multiple times per frame...");
      return false;
    }

    // Increment
    m_globalBindlessDescSetIdx = nextIdx();

    const VkDescriptorImageInfo dummyImage = m_device->getCommon()->dummyResources().imageViewDescriptor(VK_IMAGE_VIEW_TYPE_2D, true);
    const VkDescriptorBufferInfo dummyBuffer = m_device->getCommon()->dummyResources().bufferDescriptor();
    const VkDescriptorImageInfo dummySampler = m_device->getCommon()->dummyResources().samplerDescriptor();

    {
      ScopedCpuProfileZoneN("Bindless Textures");
      updateTextureSlots(rtTextures);
      m_textureMirror.update(m_textureSlots, m_changedTextureSlots, dummyImage);
      writeMirroredDescriptorSet<VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE>(Table::Textures, m_textureMirror, std::max(uint32_t(rtTextures.size()), 1u), dummyImage);
    }
    {
      ScopedCpuProfileZoneN("Bindless Buffers");
      m_bufferMirror.update(rtBuffers, updatedBufferSlots, dummyBuffer);
      trackRetiredResources(ctx);
      // Slot 0 is always live, the mirror keeps the dummy there for an empty table.
      writeMirroredDescriptorSet<VK_DESCRIPTOR_TYPE_STORAGE_BUFFER>(Table::Buffers, m_bufferMirror, std::max(static_cast<uint32_t>(rtBuffers.size()), 1u), dummyBuffer);
    }
    {
      ScopedCpuProfileZoneN("Bindless Samplers");
      writeSamplerDescriptorSet(samplers, dummySampler);
    }

    m_frameLastUpdated = m_device->getCurrentFrameId();
    return true;
  }

  void BindlessResourceManager::trackRetiredResources(const Rc<DxvkContext>& ctx) {
    for (auto& retired : { m_bufferMirror.takeRetired(), m_textureMirror.takeRetired() }) {
      if (!retired.empty()) {
        ctx->getCommandList()->trackResource<DxvkAccess::None>(Rc<DxvkResource>(new ResourceSnapshot(std::vector<Rc<DxvkResource>>(retired))));
      }
    }
  }

  template<VkDescriptorType Type, typename Mirror, typename Descriptor>
  void BindlessResourceManager::writeMirroredDescriptorSet(Table tableType, Mirror& mirror, uint32_t liveCount, const Descriptor& dummyDescriptor) {
    BindlessTable* const table = m_tables[tableType][currentIdx()].get();

    m_mirrorWrites.clear();
    const auto write = [this](uint32_t firstSlot, uint32_t count, const Descriptor* pDescriptors) {
      VkWriteDescriptorSet write = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET };
      write.dstArrayElement = firstSlot;
      write.descriptorCount = count;
      write.descriptorType = Type;
      if constexpr (std::is_same_v<Descriptor, VkDescriptorImageInfo>) {
        write.pImageInfo = pDescriptors;
      } else {
        write.pBufferInfo = pDescriptors;
      }
      m_mirrorWrites.push_back(write);
    };

    // NV-DXVK [BindlessTail]: leave no undefined slot in the table. Same two
    // windows as in writeSamplerDescriptorSet: the whole table once per set, then only
    // the slots that were live and are now past the count (a scene clear). The
    // mirror writes [0, liveCount), so these never overlap its writes.
    const uint32_t definedCount = table->fullyInitialized ? table->liveSlots : kMaxBindlessResources;
    std::vector<Descriptor> tail;
    if (definedCount > liveCount) {
      tail.assign(definedCount - liveCount, dummyDescriptor);
      write(liveCount, static_cast<uint32_t>(tail.size()), tail.data());
    }

    TableStats& stats = m_tableStats[tableType];
    stats.live = liveCount;
    stats.peakLive = std::max(stats.peakLive, liveCount);
    // The one-time fill is not a shrink, see writeSamplerDescriptorSet.
    stats.reDummied = table->fullyInitialized ? static_cast<uint32_t>(tail.size()) : 0u;

    mirror.takeWrites(currentIdx(), write);
    if (m_mirrorWrites.empty()) {
      return;
    }

    table->updateDescriptors(static_cast<uint32_t>(m_mirrorWrites.size()), m_mirrorWrites.data());
    table->fullyInitialized = true;
    table->liveSlots = liveCount;
  }

  void BindlessResourceManager::releaseBufferDescriptors(const Rc<DxvkContext>& ctx, bool gpuIdle) {
    m_bufferMirror.release();
    m_textureMirror.release();
    m_textureSlots.clear();

    if (gpuIdle) {
      m_bufferMirror.takeRetired();
      m_textureMirror.takeRetired();
    } else if (ctx != nullptr) {
      trackRetiredResources(ctx);
    }
  }

  BindlessResourceManager::BindlessTable::~BindlessTable() {
    if (layout != VK_NULL_HANDLE) {
      vkd()->vkDestroyDescriptorSetLayout(vkd()->device(), layout, nullptr);
    }
  }

  void BindlessResourceManager::BindlessTable::createLayout(const VkDescriptorType type) {
    assert(bindlessDescSet == nullptr); // can't update the layout if we already allocated a descriptor

    static const VkDescriptorBindingFlags flags = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

    VkDescriptorSetLayoutBinding binding;
    binding.descriptorType = type;
    binding.descriptorCount = kMaxBindlessResources;
    binding.binding = 0; // Tables always bound at 0
    binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT |
                          VK_SHADER_STAGE_VERTEX_BIT |
                          VK_SHADER_STAGE_FRAGMENT_BIT |
                          VK_SHADER_STAGE_RAYGEN_BIT_KHR | 
                          VK_SHADER_STAGE_ANY_HIT_BIT_KHR | 
                          VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR | 
                          VK_SHADER_STAGE_INTERSECTION_BIT_KHR | 
                          VK_SHADER_STAGE_CALLABLE_BIT_KHR | 
                          VK_SHADER_STAGE_MISS_BIT_KHR;
    binding.pImmutableSamplers = nullptr;

    VkDescriptorSetLayoutCreateInfo layoutInfo = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
    layoutInfo.bindingCount = 1;
    layoutInfo.pBindings = &binding;
    layoutInfo.flags = 0;

    VkDescriptorSetLayoutBindingFlagsCreateInfo extendedInfo { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO, nullptr };
    extendedInfo.bindingCount = 1;
    extendedInfo.pBindingFlags = &flags;

    layoutInfo.pNext = &extendedInfo;

    if (vkd()->vkCreateDescriptorSetLayout(m_pManager->m_device->vkd()->device(), &layoutInfo, nullptr, &layout) != VK_SUCCESS)
      throw DxvkError("BindlessTable: Failed to create descriptor set layout");
  }

  void BindlessResourceManager::BindlessTable::updateDescriptors(VkWriteDescriptorSet set) {
    updateDescriptors(1, &set);
  }

  void BindlessResourceManager::BindlessTable::updateDescriptors(uint32_t writeCount, VkWriteDescriptorSet* pWrites) {
    if (writeCount == 0 || pWrites == nullptr) {
      assert(false);
      return;
    }
    if (bindlessDescSet == nullptr) {
      // Allocate the descriptor set
      bindlessDescSet = m_pManager->m_globalBindlessPool[m_pManager->currentIdx()]->alloc(layout, "bindless descriptor set");
      if (bindlessDescSet == nullptr) {
        throw DxvkError(str::format("BindlessTable: failed to allocate a descriptor set for ", pWrites[0].descriptorCount, " ",
                                    (pWrites[0].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER) ? "buffers" : "textures"));
      }
    }

    for (uint32_t i = 0; i < writeCount; ++i) {
      pWrites[i].dstSet = bindlessDescSet;
    }

    vkd()->vkUpdateDescriptorSets(vkd()->device(), writeCount, pWrites, 0, nullptr);
  }

  void BindlessResourceManager::createGlobalBindlessDescPool() {
    // Create bindless descriptor pool
    static std::array<VkDescriptorPoolSize, Table::Count> pools = { {
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          kMaxBindlessResources * kMaxFramesInFlight },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         kMaxBindlessResources * kMaxFramesInFlight },
        { VK_DESCRIPTOR_TYPE_SAMPLER,                kMaxBindlessResources * kMaxFramesInFlight }
    } };

    VkDescriptorPoolCreateInfo info;
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.pNext = nullptr;
    info.flags = 0;
    info.maxSets = pools.size() * kMaxFramesInFlight;
    info.poolSizeCount = pools.size();
    info.pPoolSizes = pools.data();

    // Create the global pool
    for (uint32_t i = 0; i < kMaxFramesInFlight; i++) {
      // [DescPoolDiag] tag each frame's bindless pool individually so a
      // VK validation message referencing this pool's handle resolves to
      // a specific role+frame ("bindless-frame2" etc.). The bindless pool
      // intentionally serves only SAMPLED_IMAGE / STORAGE_BUFFER /
      // SAMPLER — any UNIFORM_BUFFER allocation against one of these is
      // a layout/pool routing bug.
      const std::string role = str::format("bindless-frame", i);
      m_globalBindlessPool[i] = new DxvkDescriptorPool(m_device->instance()->vki(), m_device->vkd(), info, role.c_str());
      m_tables[Table::Textures][i]->createLayout(VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
      m_tables[Table::Buffers][i]->createLayout(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      m_tables[Table::Samplers][i]->createLayout(VK_DESCRIPTOR_TYPE_SAMPLER);
    }
  }

} // namespace dxvk 