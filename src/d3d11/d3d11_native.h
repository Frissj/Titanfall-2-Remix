#pragma once

#include "d3d11_include.h"

#include <chrono>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "../dxvk/dxvk_device.h"

namespace dxvk {

  class D3D11Buffer;
  class D3D11CommonShader;
  class D3D11CommonTexture;
  class D3D11DepthStencilView;
  class D3D11DeviceContext;
  class D3D11RenderTargetView;
  class D3D11ShaderResourceView;

  // What Microsoft's D3D11 has of one of the game's buffers and textures. Made when it is first drawn with.
  struct NativeBuffer {
    Com<ID3D11Buffer> buffer;
    uint64_t gen = 0ull;                // of the mapped bytes it was filled from (D3D11Buffer::GetMapGeneration),
    UINT from = 0u, to = 0u;            // and which of them it has
    bool stale = true;                  // of one that is not mapped: the GPU wrote to it since
  };
  struct NativeTexture {
    Com<ID3D11Texture2D> texture;
    bool stale = true;
    bool shared = false;                // the same memory as the Vulkan image
    bool owned = false;                 // only the interface is drawn into it, so Vulkan's is not kept up
  };

  // The game's interface, drawn by Microsoft's own D3D11 instead of being translated to Vulkan. The back buffer and the
  // depth Remix made are shared between the two, and one side has them at a time: D3D11 waits for Vulkan's commands
  // before the first draw of the interface, and Vulkan waits for the interface before it goes on (giveBack).
  // Used under the immediate context's lock only, but for share and forget.
  class D3D11Native {
  public:
    struct Draw {
      bool indexed = false;
      UINT count = 0u, copies = 1u, start = 0u;
      INT  base = 0;
      UINT startInstance = 0u;
      bool outlines = false;            // of the game's outlines: into pictures of their own,
      UINT depthSlot = UINT_MAX;        // where their pixel shader reads the scene's depth, and
      bool overScene = false;           // or the last of them, which goes over Remix's (GameParticles::layer)
      bool traced = false;              // the scene is Remix's, so what the game makes a picture of it from is not there
    };
    // The scene's depth as the game would have made it, for what is hidden by the scene. No width: not needed.
    struct Depth { uint32_t width = 0u, height = 0u; float zNear = 0.0f, maxZ = 0.0f; };

    // Null when Windows' library does not work with this device. Then there is no interface.
    static D3D11Native* get(const Rc<DxvkDevice>& device);
    static D3D11Native* get() { return s_self; }

    // A texture both can use. The handle is for DxvkImageCreateInfo::sharing, and the caller's to close.
    HANDLE share(UINT width, UINT height, DXGI_FORMAT format, UINT bind, Com<ID3D11Texture2D>& texture);
    void adopt(const Rc<DxvkImage>& image);
    void forget(const Rc<DxvkImage>& image);

    // False: it is not drawn. Vulkan may only touch the shared images after giveBack.
    bool draw(D3D11DeviceContext* ctx, const Draw& d, const Depth& depth);
    void clear(D3D11DeviceContext* ctx, D3D11RenderTargetView* view, const FLOAT color[4]);
    void clear(D3D11DepthStencilView* view, UINT flags, FLOAT depth, UINT8 stencil);
    bool copy(D3D11DeviceContext* ctx, D3D11CommonTexture* to, const VkImageSubresourceLayers& toLayers, VkOffset3D at,
              D3D11CommonTexture* from, const VkImageSubresourceLayers& fromLayers, const D3D11_BOX& box);
    void makeMips(D3D11DeviceContext* ctx, D3D11ShaderResourceView* view);
    void giveBack(D3D11DeviceContext* ctx);
    bool hasImages() const { return m_ours; }
    // Whether anything went into the back buffer since the last time this was asked.
    bool takeScreenTouched() { return std::exchange(m_screenTouched, false); }

    // What the game changes of things it has drawn with. `known`: these bytes are the change.
    void updateBuffer(D3D11Buffer* buffer, UINT offset, UINT length, const void* known);
    void updateTexture(D3D11CommonTexture* texture, UINT subresource, const D3D11_BOX* box, const void* data, UINT rowPitch, UINT depthPitch);

  private:
    explicit D3D11Native(const Rc<DxvkDevice>& device);
    bool make(const Rc<DxvkDevice>& device);

    void take(D3D11DeviceContext* ctx);
    bool prepareDepth(D3D11DeviceContext* ctx, const Depth& depth);
    ID3D11Buffer* bufferOf(D3D11DeviceContext* ctx, D3D11Buffer* buffer, UINT from, UINT to);
    ID3D11Texture2D* textureOf(D3D11DeviceContext* ctx, D3D11CommonTexture* texture);
    ID3D11Texture2D* own(D3D11CommonTexture* texture);
    static bool drawnInto(const D3D11CommonTexture* texture);
    bool prepareLayer(D3D11DeviceContext* ctx, UINT width, UINT height);
    ID3D11RenderTargetView* targetOf(D3D11RenderTargetView* view);
    ID3D11DepthStencilView* depthOf(D3D11DepthStencilView* view);
    ID3D11ShaderResourceView* viewOf(D3D11DeviceContext* ctx, D3D11ShaderResourceView* view);
    bool refuse(const std::string& why);
    void report();

    static D3D11Native* s_self;

    Rc<DxvkImageView> import(VkFormat format, DXGI_FORMAT dxgi, UINT width, UINT height, VkImageUsageFlags usage, UINT bind, const char* name, Com<ID3D11Texture2D>& texture);

    Rc<DxvkDevice>               m_vk;
    Com<ID3D11Device5>           m_device;
    Com<ID3D11DeviceContext4>    m_context;
    Com<ID3D11Fence>             m_fence;
    VkSemaphore                  m_semaphore = VK_NULL_HANDLE;   // the same one
    uint64_t                     m_value = 0ull;
    bool                         m_ours = false;                 // D3D11 has the shared images
    bool                         m_screenTouched = false;

    std::mutex                   m_imageMutex;
    std::vector<Rc<DxvkImage>>   m_images;

    // Remix's depth: shared, and as a depth buffer.
    Com<ID3D11Texture2D>         m_depthShared, m_depth;
    Com<ID3D11DepthStencilView>  m_depthView;
    Com<ID3D11ShaderResourceView> m_depthRead;
    Rc<DxvkImageView>            m_depthImage, m_depthGiven;     // that Vulkan was last told of
    uint32_t                     m_depthWidth = 0u, m_depthHeight = 0u;
    bool                         m_depthReady = false;           // copied since D3D11 last got the images

    // The layer the outlines go over the scene with.
    Com<ID3D11Texture2D>         m_layerShared;
    Com<ID3D11RenderTargetView>  m_layerView;
    Com<ID3D11BlendState>        m_layerBlend;
    Rc<DxvkImageView>            m_layerImage;
    uint32_t                     m_layerFrame = 0u;              // that it was last cleared in

    std::vector<uint8_t>         m_bytes, m_indices;
    std::map<std::string, uint32_t> m_refused;                   // since the last report
    uint32_t                     m_drawn = 0u, m_turns = 0u, m_filled = 0u, m_passes = 0u;
    uint64_t                     m_sent = 0ull;
    std::chrono::steady_clock::time_point m_reported;
  };

}

void memcpyFromWC(void* dst, const void* src, size_t len);   // d3d11_rtx.cpp
