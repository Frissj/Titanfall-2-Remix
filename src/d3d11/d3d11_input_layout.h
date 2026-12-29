#pragma once

#include "d3d11_device_child.h"

#include <vector>
#include <cstring>

namespace dxvk {
  
  class D3D11Device;

  // Per-element descriptor stored alongside vertex attribute data for RTX geometry routing.
  struct D3D11RtxSemantic {
    char     name[32];   // Upper-cased semantic name (POSITION, NORMAL, TEXCOORD, COLOR)
    uint32_t index;      // Semantic index
    uint32_t inputSlot;  // D3D11 vertex buffer input slot
    uint32_t byteOffset; // Byte offset within each vertex stride
    VkFormat format;     // Translated Vulkan vertex format
    bool     perInstance; // true if D3D11_INPUT_PER_INSTANCE_DATA
  };

  class D3D11InputLayout : public D3D11DeviceChild<ID3D11InputLayout> {
    
  public:
    
    D3D11InputLayout(
            D3D11Device*          pDevice,
            uint32_t              numAttributes,
      const DxvkVertexAttribute*  pAttributes,
            uint32_t              numBindings,
      const DxvkVertexBinding*    pBindings);
    
    ~D3D11InputLayout();

    // As the game described it, for D3D11Native.
    std::vector<D3D11_INPUT_ELEMENT_DESC> elements;   // their names are in the next one
    std::vector<std::string>              names;
    std::vector<uint8_t>                  signature;  // the vertex shader it was made for
    
    HRESULT STDMETHODCALLTYPE QueryInterface(
            REFIID                riid,
            void**                ppvObject) final;
    
    
    void SetRtxSemantics(std::vector<D3D11RtxSemantic>&& semantics) {
      m_rtxSemantics = std::move(semantics);
    }

    const std::vector<D3D11RtxSemantic>& GetRtxSemantics() const {
      return m_rtxSemantics;
    }
    
  private:
    
    std::vector<DxvkVertexAttribute> m_attributes;
    std::vector<DxvkVertexBinding>   m_bindings;
    std::vector<D3D11RtxSemantic>    m_rtxSemantics;
  };
  
}
