#include "dxvk_shader.h"

#include <algorithm>
#include <unordered_map>
#include <unordered_set>
#include "dxvk_scoped_annotation.h"

// NV-DXVK start: Integrate Aftermath
#include "../util/util_aftermath.h"
// NV-DXVK end

namespace dxvk {
  
  DxvkShaderConstData::DxvkShaderConstData()
  : m_size(0), m_data(nullptr) {

  }


  DxvkShaderConstData::DxvkShaderConstData(
          size_t                dwordCount,
    const uint32_t*             dwordArray)
  : m_size(dwordCount), m_data(new uint32_t[dwordCount]) {
    for (size_t i = 0; i < dwordCount; i++)
      m_data[i] = dwordArray[i];
  }


  DxvkShaderConstData::DxvkShaderConstData(DxvkShaderConstData&& other)
  : m_size(other.m_size), m_data(other.m_data) {
    other.m_size = 0;
    other.m_data = nullptr;
  }


  DxvkShaderConstData& DxvkShaderConstData::operator = (DxvkShaderConstData&& other) {
    delete[] m_data;
    this->m_size = other.m_size;
    this->m_data = other.m_data;
    other.m_size = 0;
    other.m_data = nullptr;
    return *this;
  }


  DxvkShaderConstData::~DxvkShaderConstData() {
    delete[] m_data;
  }


  DxvkShaderModule::DxvkShaderModule()
  : m_vkd(nullptr), m_stage() {

  }


  DxvkShaderModule::DxvkShaderModule(DxvkShaderModule&& other)
  : m_vkd(std::move(other.m_vkd)) {
    this->m_stage = other.m_stage;
    other.m_stage = VkPipelineShaderStageCreateInfo();
  }


  // NV-DXVK: strip concrete OpTypeImage Format operands so storage-image
  // bindings match views of any underlying format. Remix binds image views
  // with the texture's native format (R16_SFLOAT, R8_UINT, R16G16B16A16_UNORM,
  // ...) while its shaders declare storage images with specific formats
  // (Rgba16f, R16f, R32ui, ...). The Vulkan validation layer flags this as
  // "undefined values to the whole image" (VUID) and on the hardware side the
  // writes are spec-UB that can TDR the device. Replacing the Format operand
  // with Unknown (0) + declaring StorageImageRead/WriteWithoutFormat
  // capabilities is the standard fix (see DXVK's own dxbc_compiler.cpp:969).
  // Both capabilities are already enabled by the D3D11 device init.
  //
  // Safety: we only insert the WithoutFormat capabilities if we actually
  // replaced at least one non-zero Image Format operand. Adding unused
  // capabilities to graphics shaders was previously correlated with TDRs
  // during pipeline compilation on some drivers — the gated insertion keeps
  // the patch a strict no-op for shaders that already declare Unknown
  // everywhere (which includes all DXVK DXBC-translated game VS/PS).
  static std::vector<uint32_t> patchSpirvImageFormats(const uint32_t* src, size_t wordCount) {
    std::vector<uint32_t> code(src, src + wordCount);
    if (code.size() < 5 || code[0] != 0x07230203u) {
      return code;
    }

    bool hasReadWithoutFmt  = false;
    bool hasWriteWithoutFmt = false;
    size_t capabilityInsertPos = 5;

    // First pass: track capability presence, find capability block end.
    for (size_t i = 5; i < code.size(); ) {
      const uint32_t w = code[i];
      const uint16_t op = uint16_t(w & 0xFFFFu);
      const uint16_t wc = uint16_t(w >> 16);
      if (wc == 0) break;
      if (op == 17u /* OpCapability */) {
        if (i + 1 < code.size()) {
          const uint32_t cap = code[i + 1];
          if (cap == spv::CapabilityStorageImageReadWithoutFormat)  hasReadWithoutFmt  = true;
          if (cap == spv::CapabilityStorageImageWriteWithoutFormat) hasWriteWithoutFmt = true;
        }
        capabilityInsertPos = i + wc;
      } else if (op == 14u || op == 15u || op == 16u || op == 25u) {
        break; // capability section ended
      }
      i += wc;
    }

    // Images used with atomics must keep their format, Vulkan allows no atomics on an unknown one.
    std::unordered_set<uint32_t> atomicImageTypes;
    {
      std::unordered_map<uint32_t, uint32_t> pointees;     // pointer type -> type it points to
      std::unordered_map<uint32_t, uint32_t> pointerTypes; // pointer -> its type
      for (size_t i = 5; i < code.size(); ) {
        const uint16_t op = uint16_t(code[i] & 0xFFFFu);
        const uint16_t wc = uint16_t(code[i] >> 16);
        if (wc == 0 || i + wc > code.size()) break;
        if (op == spv::OpTypePointer) {
          pointees[code[i + 1]] = code[i + 3];
        } else if (op == spv::OpVariable || op == spv::OpAccessChain || op == spv::OpInBoundsAccessChain || op == spv::OpFunctionParameter) {
          pointerTypes[code[i + 2]] = code[i + 1];
        } else if (op == spv::OpImageTexelPointer) {
          atomicImageTypes.insert(pointees[pointerTypes[code[i + 3]]]);
        }
        i += wc;
      }
    }

    // Second pass: overwrite Image Format operand (operand 8 of OpTypeImage)
    // when it is non-zero (i.e. declares a concrete format). Track whether
    // we actually changed anything so we know whether to insert capabilities.
    bool anyPatched = false;
    for (size_t i = 5; i < code.size(); ) {
      const uint32_t w = code[i];
      const uint16_t op = uint16_t(w & 0xFFFFu);
      const uint16_t wc = uint16_t(w >> 16);
      if (wc == 0) break;
      if (op == 25u /* OpTypeImage */ && wc >= 9 && i + 8 < code.size()) {
        const bool isStorageImage = code[i + 7] == 2u; // the Sampled operand
        if (isStorageImage && code[i + 8] != 0u && atomicImageTypes.count(code[i + 1]) == 0) {
          code[i + 8] = 0u; // ImageFormatUnknown
          anyPatched = true;
        }
      }
      i += wc;
    }

    // Only add WithoutFormat capabilities when we actually rewrote a format
    // operand. If the shader was already Unknown throughout, it doesn't need
    // the new capabilities and introducing them risks driver validation
    // surprises during pipeline compile.
    if (anyPatched) {
      std::vector<uint32_t> toInsert;
      if (!hasReadWithoutFmt)  { toInsert.push_back((2u << 16) | 17u); toInsert.push_back(spv::CapabilityStorageImageReadWithoutFormat); }
      if (!hasWriteWithoutFmt) { toInsert.push_back((2u << 16) | 17u); toInsert.push_back(spv::CapabilityStorageImageWriteWithoutFormat); }
      if (!toInsert.empty()) {
        code.insert(code.begin() + capabilityInsertPos, toInsert.begin(), toInsert.end());
      }

      // NV-DXVK: Deduplicate OpTypeImage declarations that became identical
      // after stripping their Format operand to Unknown. Two types that
      // previously differed only in format (e.g. Rgba16f vs R32ui) are now
      // byte-identical, violating SPIR-V's unique-type requirement. The
      // NVIDIA driver may compile the resulting invalid SPIR-V into a broken
      // pipeline that hangs the GPU during execution → TDR / DEVICE_LOST.
      //
      // Fix: collect all OpTypeImage instructions, detect duplicates by
      // comparing their operand words, keep the first occurrence and rewrite
      // all references to removed duplicates throughout the module.
      {
        // Collect OpTypeImage entries: (offset, resultId, signature)
        struct TypeImageEntry {
          size_t   offset;
          uint32_t resultId;
          std::vector<uint32_t> signature; // operands after result ID
        };
        std::vector<TypeImageEntry> typeImages;

        for (size_t i = 5; i < code.size(); ) {
          const uint32_t w = code[i];
          const uint16_t op = uint16_t(w & 0xFFFFu);
          const uint16_t wc = uint16_t(w >> 16);
          if (wc == 0) break;
          if (op == 25u /* OpTypeImage */ && wc >= 9) {
            TypeImageEntry e;
            e.offset   = i;
            e.resultId = code[i + 1];
            e.signature.assign(code.begin() + i + 2, code.begin() + i + wc);
            typeImages.push_back(std::move(e));
          }
          i += wc;
        }

        // Build remapping table: duplicate resultId → canonical resultId
        std::unordered_map<uint32_t, uint32_t> remap;
        std::vector<size_t> removeOffsets;

        for (size_t a = 0; a < typeImages.size(); ++a) {
          if (remap.count(typeImages[a].resultId)) continue; // already a dup
          for (size_t b = a + 1; b < typeImages.size(); ++b) {
            if (remap.count(typeImages[b].resultId)) continue;
            if (typeImages[a].signature == typeImages[b].signature) {
              remap[typeImages[b].resultId] = typeImages[a].resultId;
              removeOffsets.push_back(typeImages[b].offset);
            }
          }
        }

        if (!remap.empty()) {
          // Rewrite the references to the removed types, only in the words that can hold a type ID. Matching any
          // operand also hit plain numbers: it moved camera.resolution from byte 1344 to 1103, and the misaligned
          // read lost the GPU in ReSTIR GI (2026-12-26). 78 shaders had such a number changed.
          for (size_t i = 5; i < code.size(); ) {
            const uint32_t w = code[i];
            const uint16_t op = uint16_t(w & 0xFFFFu);
            const uint16_t wc = uint16_t(w >> 16);
            if (wc == 0) break;
            // The first operand is the result type, the result or the target of nearly every instruction.
            uint16_t first = 1;
            uint16_t end = 2;
            switch (op) {
            case 3u:   // OpSource
            case 4u:   // OpSourceExtension
            case 10u:  // OpExtension
            case 14u:  // OpMemoryModel
            case 15u:  // OpEntryPoint
            case 17u:  // OpCapability
            case 330u: // OpModuleProcessed
              end = 1; // a literal
              break;
            case 27u:  // OpTypeSampledImage
            case 28u:  // OpTypeArray, whose length is a constant's ID and never a type
            case 29u:  // OpTypeRuntimeArray
            case 30u:  // OpTypeStruct
            case 33u:  // OpTypeFunction
              first = 2;
              end = wc;
              break;
            case 32u:  // OpTypePointer, after its storage class
              first = 3;
              end = wc;
              break;
            }
            for (uint16_t k = first; k < std::min(end, wc) && (i + k) < code.size(); ++k) {
              auto it = remap.find(code[i + k]);
              if (it != remap.end())
                code[i + k] = it->second;
            }
            i += wc;
          }

          // Remove duplicate OpTypeImage instructions (iterate in reverse
          // so earlier offsets aren't invalidated by later erasures).
          std::sort(removeOffsets.begin(), removeOffsets.end(), std::greater<size_t>());
          for (size_t off : removeOffsets) {
            const uint16_t wc = uint16_t(code[off] >> 16);
            code.erase(code.begin() + off, code.begin() + off + wc);
          }
        }
      }
    }
    return code;
  }

  DxvkShaderModule::DxvkShaderModule(
    const Rc<vk::DeviceFn>&     vkd,
    const Rc<DxvkShader>&       shader,
    const SpirvCodeBuffer&      code)
  : m_vkd(vkd), m_stage() {
    ScopedCpuProfileZone();
    m_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    m_stage.pNext = nullptr;
    m_stage.flags = 0;
    m_stage.stage = shader->stage();
    m_stage.module = VK_NULL_HANDLE;
    m_stage.pName = "main";
    m_stage.pSpecializationInfo = nullptr;

    // NV-DXVK: patchSpirvImageFormats is a strict no-op for shaders that
    // already declare Unknown format (e.g. DXVK DXBC-translated D3D11 VS/PS).
    // It only modifies bytecode when a concrete Image Format operand is found,
    // and only then inserts the WithoutFormat capabilities. Safe to apply to
    // all shader stages.
    const std::vector<uint32_t> patched =
      patchSpirvImageFormats(code.data(), code.size() / sizeof(uint32_t));

    VkShaderModuleCreateInfo info;
    info.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.pNext    = nullptr;
    info.flags    = 0;
    info.codeSize = patched.size() * sizeof(uint32_t);
    info.pCode    = patched.data();

    // NV-DXVK start: Report the result of a failed shader module creation
    const VkResult result = m_vkd->vkCreateShaderModule(m_vkd->device(), &info, nullptr, &m_stage.module);

    if (result != VK_SUCCESS)
      throw DxvkError(str::format("DxvkShaderModule: Failed to create shader module ", shader->debugName(), ": ", result));
    // NV-DXVK end

    // NV-DXVK start: Integrate Aftermath
    // The patched code: a crash dump names a shader by the hash of what the driver was given.
    registerAftermathShader(patched.data(), info.codeSize, shader->debugName());
    // NV-DXVK end
  }
  
  
  DxvkShaderModule::~DxvkShaderModule() {
    if (m_vkd != nullptr) {
      m_vkd->vkDestroyShaderModule(
        m_vkd->device(), m_stage.module, nullptr);
    }
  }
  
  
  DxvkShaderModule& DxvkShaderModule::operator = (DxvkShaderModule&& other) {
    this->m_vkd   = std::move(other.m_vkd);
    this->m_stage = other.m_stage;
    other.m_stage = VkPipelineShaderStageCreateInfo();
    return *this;
  }


  DxvkShader::DxvkShader(
          VkShaderStageFlagBits   stage,
          uint32_t                slotCount,
    const DxvkResourceSlot*       slotInfos,
    const DxvkInterfaceSlots&     iface,
          SpirvCodeBuffer         code,
    const DxvkShaderOptions&      options,
          DxvkShaderConstData&&   constData)
  : m_stage(stage), m_code(code), m_interface(iface),
    m_options(options), m_constData(std::move(constData)) {
    // Write back resource slot infos
    for (uint32_t i = 0; i < slotCount; i++)
      m_slots.push_back(slotInfos[i]);
    
    // Gather the offsets where the binding IDs
    // are stored so we can quickly remap them.
    uint32_t o1VarId = 0;

    // The slot mapping is that of set 0. The bindless tables have sets of their own, where the binding is always 0.
    // Remapping those too only went well in shaders with something at slot 0; without, the driver crashed.
    std::vector<uint32_t> inOtherSets;
    for (auto ins : code) {
      if (ins.opCode() == spv::OpDecorate && ins.arg(2) == spv::DecorationDescriptorSet && ins.arg(3) != 0)
        inOtherSets.push_back(ins.arg(1));
    }

    for (auto ins : code) {
      if (ins.opCode() == spv::OpDecorate) {
        if ((ins.arg(2) == spv::DecorationBinding
          && std::find(inOtherSets.begin(), inOtherSets.end(), ins.arg(1)) == inOtherSets.end())
         || ins.arg(2) == spv::DecorationSpecId)
          m_idOffsets.push_back(ins.offset() + 3);
        
        if (ins.arg(2) == spv::DecorationLocation && ins.arg(3) == 1) {
          m_o1LocOffset = ins.offset() + 3;
          o1VarId = ins.arg(1);
        }
        
        if (ins.arg(2) == spv::DecorationIndex && ins.arg(1) == o1VarId)
          m_o1IdxOffset = ins.offset() + 3;
      }

      if (ins.opCode() == spv::OpExecutionMode) {
        if (ins.arg(2) == spv::ExecutionModeStencilRefReplacingEXT)
          m_flags.set(DxvkShaderFlag::ExportsStencilRef);

        if (ins.arg(2) == spv::ExecutionModeXfb)
          m_flags.set(DxvkShaderFlag::HasTransformFeedback);
      }

      if (ins.opCode() == spv::OpCapability) {
        if (ins.arg(1) == spv::CapabilitySampleRateShading)
          m_flags.set(DxvkShaderFlag::HasSampleRateShading);

        if (ins.arg(1) == spv::CapabilityShaderViewportIndexLayerEXT)
          m_flags.set(DxvkShaderFlag::ExportsViewportIndexLayerFromVertexStage);
      }
    }
  }
  
  
  DxvkShader::~DxvkShader() {
    
  }
  
  
  void DxvkShader::defineResourceSlots(
    DxvkDescriptorSlotMapping& mapping,
    VkShaderStageFlagBits stage) const {
    if (stage == VK_SHADER_STAGE_FLAG_BITS_MAX_ENUM)
      stage = m_stage;
    for (const auto& slot : m_slots)
      mapping.defineSlot(stage, slot);
    
    if (m_interface.pushConstSize) {
      mapping.definePushConstRange(stage,
        m_interface.pushConstOffset,
        m_interface.pushConstSize);
    }
  }
  
  
  DxvkShaderModule DxvkShader::createShaderModule(
    const Rc<vk::DeviceFn>&          vkd,
    const DxvkDescriptorSlotMapping& mapping,
    const DxvkShaderModuleCreateInfo& info) {
    SpirvCodeBuffer spirvCode = m_code.decompress();
    uint32_t* code = spirvCode.data();
    
    // Remap resource binding IDs
    for (uint32_t ofs : m_idOffsets) {
      if (code[ofs] < MaxNumResourceSlots)
        code[ofs] = mapping.getBindingId(code[ofs]);
    }

    // For dual-source blending we need to re-map
    // location 1, index 0 to location 0, index 1
    if (info.fsDualSrcBlend && m_o1IdxOffset && m_o1LocOffset)
      std::swap(code[m_o1IdxOffset], code[m_o1LocOffset]);
    
    // Replace undefined input variables with zero
    for (uint32_t u : bit::BitMask(info.undefinedInputs))
      eliminateInput(spirvCode, u);

    return DxvkShaderModule(vkd, this, spirvCode);
  }
  
  
  void DxvkShader::dump(std::ostream& outputStream) const {
    m_code.decompress().store(outputStream);
  }


  void DxvkShader::eliminateInput(SpirvCodeBuffer& code, uint32_t location) {
    struct SpirvTypeInfo {
      spv::Op           op            = spv::OpNop;
      uint32_t          baseTypeId    = 0;
      uint32_t          compositeSize = 0;
      spv::StorageClass storageClass  = spv::StorageClassMax;
    };

    std::unordered_map<uint32_t, SpirvTypeInfo> types;
    std::unordered_map<uint32_t, uint32_t>      constants;
    std::unordered_set<uint32_t>                candidates;

    // Find the input variable in question
    size_t   inputVarOffset = 0;
    uint32_t inputVarTypeId = 0;
    uint32_t inputVarId     = 0;

    for (auto ins : code) {
      if (ins.opCode() == spv::OpDecorate) {
        if (ins.arg(2) == spv::DecorationLocation
         && ins.arg(3) == location)
          candidates.insert(ins.arg(1));
      }

      if (ins.opCode() == spv::OpConstant)
        constants.insert({ ins.arg(2), ins.arg(3) });

      if (ins.opCode() == spv::OpTypeFloat || ins.opCode() == spv::OpTypeInt)
        types.insert({ ins.arg(1), { ins.opCode(), 0, ins.arg(2), spv::StorageClassMax }});

      if (ins.opCode() == spv::OpTypeVector)
        types.insert({ ins.arg(1), { ins.opCode(), ins.arg(2), ins.arg(3), spv::StorageClassMax }});

      if (ins.opCode() == spv::OpTypeArray) {
        auto constant = constants.find(ins.arg(3));
        if (constant == constants.end())
          continue;
        types.insert({ ins.arg(1), { ins.opCode(), ins.arg(2), constant->second, spv::StorageClassMax }});
      }

      if (ins.opCode() == spv::OpTypePointer)
        types.insert({ ins.arg(1), { ins.opCode(), ins.arg(3), 0, spv::StorageClass(ins.arg(2)) }});

      if (ins.opCode() == spv::OpVariable && spv::StorageClass(ins.arg(3)) == spv::StorageClassInput) {
        if (candidates.find(ins.arg(2)) != candidates.end()) {
          inputVarOffset = ins.offset();
          inputVarTypeId = ins.arg(1);
          inputVarId     = ins.arg(2);
          break;
        }
      }
    }

    if (!inputVarId)
      return;

    // Declare private pointer types
    auto pointerType = types.find(inputVarTypeId);
    if (pointerType == types.end())
      return;

    code.beginInsertion(inputVarOffset);
    std::vector<std::pair<uint32_t, SpirvTypeInfo>> privateTypes;

    for (auto p  = types.find(pointerType->second.baseTypeId);
              p != types.end();
              p  = types.find(p->second.baseTypeId)) {
      std::pair<uint32_t, SpirvTypeInfo> info = *p;
      info.first = 0;
      info.second.baseTypeId = p->first;
      info.second.storageClass = spv::StorageClassPrivate;

      for (auto t : types) {
        if (t.second.op           == info.second.op
         && t.second.baseTypeId   == info.second.baseTypeId
         && t.second.storageClass == info.second.storageClass)
          info.first = t.first;
      }

      if (!info.first) {
        info.first = code.allocId();

        code.putIns(spv::OpTypePointer, 4);
        code.putWord(info.first);
        code.putWord(info.second.storageClass);
        code.putWord(info.second.baseTypeId);
      }

      privateTypes.push_back(info);
    }

    // Define zero constants
    uint32_t constantId = 0;

    for (auto i = privateTypes.rbegin(); i != privateTypes.rend(); i++) {
      if (constantId) {
        uint32_t compositeSize = i->second.compositeSize;
        uint32_t compositeId   = code.allocId();

        code.putIns(spv::OpConstantComposite, 3 + compositeSize);
        code.putWord(i->second.baseTypeId);
        code.putWord(compositeId);

        for (uint32_t i = 0; i < compositeSize; i++)
          code.putWord(constantId);

        constantId = compositeId;
      } else {
        constantId = code.allocId();

        code.putIns(spv::OpConstant, 4);
        code.putWord(i->second.baseTypeId);
        code.putWord(constantId);
        code.putWord(0);
      }
    }

    // Erase and re-declare variable
    code.erase(4);

    code.putIns(spv::OpVariable, 5);
    code.putWord(privateTypes[0].first);
    code.putWord(inputVarId);
    code.putWord(spv::StorageClassPrivate);
    code.putWord(constantId);

    code.endInsertion();

    // Remove variable from interface list
    for (auto ins : code) {
      if (ins.opCode() == spv::OpEntryPoint) {
        uint32_t argIdx = 2 + code.strLen(ins.chr(2));

        while (argIdx < ins.length()) {
          if (ins.arg(argIdx) == inputVarId) {
            ins.setArg(0, spv::OpEntryPoint | ((ins.length() - 1) << spv::WordCountShift));

            code.beginInsertion(ins.offset() + argIdx);
            code.erase(1);
            code.endInsertion();
            break;
          }

          argIdx += 1;
        }
      }
    }

    // Remove location declarations
    for (auto ins : code) {
      if (ins.opCode() == spv::OpDecorate
       && ins.arg(2) == spv::DecorationLocation
       && ins.arg(1) == inputVarId) {
        code.beginInsertion(ins.offset());
        code.erase(4);
        code.endInsertion();
        break;
      }
    }

    // Fix up pointer types used in access chain instructions
    std::unordered_map<uint32_t, uint32_t> accessChainIds;

    for (auto ins : code) {
      if (ins.opCode() == spv::OpAccessChain
       || ins.opCode() == spv::OpInBoundsAccessChain) {
        uint32_t depth = ins.length() - 4;

        if (ins.arg(3) == inputVarId) {
          // Access chains accessing the variable directly
          ins.setArg(1, privateTypes.at(depth).first);
          accessChainIds.insert({ ins.arg(2), depth });
        } else {
          // Access chains derived from the variable
          auto entry = accessChainIds.find(ins.arg(2));
          if (entry != accessChainIds.end()) {
            depth += entry->second;
            ins.setArg(1, privateTypes.at(depth).first);
            accessChainIds.insert({ ins.arg(2), depth });
          }
        }
      }
    }
  }


  // NV-DXVK start: Hash the uncompressed SPIR-V, since the compressed payload does not keep word boundaries
  void DxvkShader::generateShaderKey(const SpirvCodeBuffer& code)
  {
    Sha1Hash hash = Sha1Hash::compute(code.data(), code.size());
    setShaderKey(DxvkShaderKey{ m_stage , hash });
  }
  // NV-DXVK end
  
}