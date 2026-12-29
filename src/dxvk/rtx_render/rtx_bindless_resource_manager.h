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

#include <utility>
#include <vector>

#include "rtx_utils.h"
#include "rtx_common_object.h"
#include "rtx_bindless_buffer_mirror.h"

namespace dxvk {
  class DxvkDevice;
  class DxvkCommandList;

  class BindlessResourceManager : public CommonDeviceObject {
  public:
    friend struct BindlessTable;

    enum Table {
      Textures = 0,
      Buffers,
      Samplers,
      Count
    };

    static const uint32_t kMaxBindlessResources = 64 * 1024; // our indices are uint16_t...
    static const uint32_t kMaxBindlessSamplers = 2048; // this is the lowest max number of samplers our device base supports for remix (VkPhysicalDeviceLimits::maxDescriptorSetSamplers)

    BindlessResourceManager() = delete;

    explicit BindlessResourceManager(DxvkDevice* device);

    // Returns false when the tables were already updated this frame.
    // The updated buffer slots are then left unconsumed, and the caller has to pass them again.
    bool prepareSceneData(
      const Rc<DxvkContext> ctx,
      const std::vector<TextureRef>& rtTextures,
      const std::vector<RaytraceBuffer>& rtBuffers,
      const std::vector<uint32_t>& updatedBufferSlots,
      const std::vector<Rc<DxvkSampler>>& samplers);

    // Drops the CPU mirror of the buffer table, so the next update rewrites every slot.
    // The buffers the table kept alive are released right away when the GPU is idle.
    // Otherwise they are released once the context's current command list has finished.
    // Without a context, they are released with the command list of the next update.
    void releaseBufferDescriptors(const Rc<DxvkContext>& ctx, bool gpuIdle);

    VkDescriptorSet getGlobalBindlessTableSet(Table type) const;

    VkDescriptorSetLayout getGlobalBindlessTableLayout(Table type) const {
      return m_tables[type][currentIdx()]->layout;
    }

    // NV-DXVK [MatChurn]: what the last texture-table rebuild actually wrote.
    //
    // Every frame the whole texture table is rewritten from the texture cache's
    // object table, so "a descriptor write happened" says nothing on its own -
    // what matters is whether the CONTENT of a slot moved, because a material
    // holds a slot INDEX and samples whatever that slot points at this frame:
    //
    //   slots      table length (== texture cache total count).
    //   changed    slots whose VkImageView handle differs from last frame. A
    //              material referencing one of these samples a different image
    //              than it did last frame without anything about the material,
    //              the surface or the geometry having changed.
    //   dropped    slots that went from a real view to the DUMMY descriptor.
    //              Those surfaces sample the dummy for exactly this frame - a
    //              one-frame, whole-group albedo flicker.
    //   recovered  the reverse.
    //   grew       slots appended past last frame's table length (new textures).
    struct TextureTableStats {
      uint32_t slots = 0;
      uint32_t changed = 0;
      uint32_t dropped = 0;
      uint32_t recovered = 0;
      uint32_t grew = 0;
    };

    const TextureTableStats& getTextureTableStats() const { return m_texTableStats; }

    // NV-DXVK [BindlessTail]: the measurement the device-loss chain was missing.
    //
    // The buffer table's per-frame length was never recorded anywhere -- the
    // only bindless counter in the log ([MatChurn] blSlots) is the TEXTURE
    // table, which in TF2 only ever grows, so it cannot see the shrink that
    // opens the undefined window. These are per table, so `Buffers` shrinking
    // while `Textures` grows is visible as such.
    //
    //   live       real descriptors written this frame.
    //   peakLive   high-water of `live` since startup.
    //   reDummied  slots that held a live descriptor last cycle and are past
    //              this frame's count, so they were overwritten with the dummy.
    //              NON-ZERO IS THE SHRINK: before this fix those slots kept
    //              serving stale descriptors to any out-of-range index.
    //
    // NV-DXVK [stable buffer identity]: the BUFFER table's `live` no longer
    // collapses and rebuilds every frame, so its reDummied should now read 0.
    // Freeing a buffer slot leaves a HOLE rather than shortening the table, and
    // a hole takes the dummy through the ordinary per-slot write above, not
    // through the tail. The tail stays because it is the thing that makes an
    // out-of-range or freed index a defined read of a dummy buffer instead of a
    // device loss, and that is worth having whatever the table length does.
    struct TableStats {
      uint32_t live = 0;
      uint32_t peakLive = 0;
      uint32_t reDummied = 0;
    };

    const TableStats& getTableStats(Table type) const { return m_tableStats[type]; }

  private:

    struct BindlessTable {
      BindlessTable() = delete;

      BindlessTable(BindlessResourceManager* pManager)
        : m_pManager(pManager) { }
      ~BindlessTable();

      VkDescriptorSetLayout layout = VK_NULL_HANDLE;
      VkDescriptorSet bindlessDescSet = VK_NULL_HANDLE;

      // NV-DXVK [BindlessTail]: this set is declared for kMaxBindlessResources
      // slots, allocated ONCE, and never cleared -- but each frame only wrote
      // engineObjects.size() of them. Every slot past that was undefined
      // memory, and the binding carries VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
      // which makes reading one undefined behaviour rather than an error: the
      // hardware follows whatever 64-bit address the slot happens to hold.
      // That is a GPU page fault, not a wrong pixel.
      //
      // Nothing bounds the index on the way in -- BUFFER_ARRAY() is a raw
      // geometries[NonUniformResourceIndex(idx)][elem] -- and the index comes
      // from Surface data reached through a TLAS instance's customIndex, both
      // of which live in grow-only buffers. So when the scene shrinks, an
      // index from the larger era stays readable and lands in the tail.
      //
      //   fullyInitialized  every slot has been written at least once, so no
      //                     slot is undefined any more. Set by the one-time
      //                     whole-table dummy fill on the first update.
      //   liveSlots         slots this set last wrote with real descriptors.
      //                     Slots between a shrunk count and this still hold
      //                     the PREVIOUS cycle's live descriptors, which point
      //                     at buffers no longer tracked (trackResource runs
      //                     only for written slots) and therefore free to be
      //                     destroyed -- so they are re-dummied on shrink.
      bool fullyInitialized = false;
      uint32_t liveSlots = 0;

      void createLayout(const VkDescriptorType type);
      void updateDescriptors(VkWriteDescriptorSet set);
      void updateDescriptors(uint32_t writeCount, VkWriteDescriptorSet* pWrites);

    private:
      const Rc<vk::DeviceFn> vkd() const;

      BindlessResourceManager* m_pManager = nullptr;
    };

    // Persistent desc pool, our sets can be updated after bind (should be no need to reset this pool)
    Rc<DxvkDescriptorPool> m_globalBindlessPool[kMaxFramesInFlight];
    
    std::unique_ptr<BindlessTable> m_tables[Table::Count][kMaxFramesInFlight];

    // Keeps replaced buffers and images alive until the command lists that may still read them have finished.
    struct ResourceSnapshot : public DxvkResource {
      explicit ResourceSnapshot(std::vector<Rc<DxvkResource>>&& resources)
        : m_resources(std::move(resources)) { }

      const std::vector<Rc<DxvkResource>> m_resources;
    };

    struct BufferMirrorTraits {
      using Buffer = RaytraceBuffer;
      using Descriptor = VkDescriptorBufferInfo;
      using Resource = Rc<DxvkResource>;

      static Descriptor descriptor(const Buffer& buffer) { return buffer.getDescriptor().buffer; }
      static Resource resource(const Buffer& buffer) { return Resource(buffer.buffer().ptr()); }
      static bool isSameResource(const Resource& stored, const Buffer& buffer) { return stored.ptr() == buffer.buffer().ptr(); }
    };

    using BufferMirror = BindlessBufferMirror<BufferMirrorTraits>;

    // Each frame in flight owns a descriptor set, so the mirror queues every changed slot for each of them.
    BufferMirror m_bufferMirror { kMaxFramesInFlight, kMaxBindlessResources };
    std::vector<VkWriteDescriptorSet> m_mirrorWrites;

    struct TextureSlot {
      DxvkImageView* view = nullptr;
      bool defined() const { return view != nullptr; }
    };
    struct TextureMirrorTraits {
      using Buffer = TextureSlot;
      using Descriptor = VkDescriptorImageInfo;
      using Resource = Rc<DxvkResource>;

      static Descriptor descriptor(const Buffer& slot) { return { VK_NULL_HANDLE, slot.view->handle(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL }; }
      static Resource resource(const Buffer& slot) { return Resource(slot.view); }
      static bool isSameResource(const Resource& stored, const Buffer& slot) { return stored.ptr() == slot.view; }
    };

    BindlessBufferMirror<TextureMirrorTraits> m_textureMirror { kMaxFramesInFlight, kMaxBindlessResources };
    // What each slot shows. The mirror holds on to these views, so no other view can have the same address.
    std::vector<TextureSlot> m_textureSlots;
    std::vector<uint32_t> m_changedTextureSlots;

    uint32_t m_globalBindlessDescSetIdx = 0;
    uint32_t m_frameLastUpdated = UINT_MAX;

    TextureTableStats m_texTableStats;

    // NV-DXVK [BindlessTail]: see getTableStats.
    TableStats m_tableStats[Table::Count];


    uint32_t currentIdx() const {
      return m_globalBindlessDescSetIdx;
    }

    uint32_t nextIdx() const {
      return (m_globalBindlessDescSetIdx + 1) % kMaxFramesInFlight;
    }

    void createGlobalBindlessDescPool();

    void writeSamplerDescriptorSet(const std::vector<Rc<DxvkSampler>>& samplers, const VkDescriptorImageInfo& dummyDescriptor);

    // Finds the texture slots that show another view than last frame.
    void updateTextureSlots(const std::vector<TextureRef>& textures);

    void trackRetiredResources(const Rc<DxvkContext>& ctx);

    template<VkDescriptorType Type, typename Mirror, typename Descriptor>
    void writeMirroredDescriptorSet(Table tableType, Mirror& mirror, uint32_t liveCount, const Descriptor& dummyDescriptor);
  };
} // namespace dxvk 