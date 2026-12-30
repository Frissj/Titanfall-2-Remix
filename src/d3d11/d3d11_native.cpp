#include "d3d11_native.h"

#include "d3d11_context.h"
#include "d3d11_context_imm.h"
#include "d3d11_device.h"

#include "../dxvk/dxvk_context.h"
#include "../dxvk/rtx_render/rtx_game_particles.h"
#include "../dxvk/rtx_render/rtx_nsight_capture.h"

namespace dxvk {

  D3D11Native* D3D11Native::s_self = nullptr;

  D3D11Native* D3D11Native::get(const Rc<DxvkDevice>& device) {
    // Never destroyed: at exit Windows' library may be gone before this one.
    static const bool s_tried = [&] {
      auto* const self = new D3D11Native(device);
      if (self->make(device)) s_self = self;
      return true;
    }();
    (void) s_tried;
    return s_self;
  }

  D3D11Native::D3D11Native(const Rc<DxvkDevice>& device)
  : m_vk(device) { }

  bool D3D11Native::make(const Rc<DxvkDevice>& device) {
    const auto fail = [](const std::string& why) {
      Logger::err("[NativeUi] Windows' own D3D11 is not used: " + why);
      return false;
    };
    // By their full paths: under their bare names both are this mod's.
    wchar_t folder[MAX_PATH] = {};
    GetSystemDirectoryW(folder, MAX_PATH);
    const auto load = [&](const wchar_t* name) {
      return LoadLibraryExW((std::wstring(folder) + L"\\" + name).c_str(), nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    };
    const HMODULE dxgi = load(L"dxgi.dll"), d3d11 = load(L"d3d11.dll");
    const auto makeFactory = dxgi != nullptr ? reinterpret_cast<HRESULT (WINAPI*)(REFIID, void**)>(GetProcAddress(dxgi, "CreateDXGIFactory1")) : nullptr;
    const auto create = d3d11 != nullptr ? reinterpret_cast<PFN_D3D11_CREATE_DEVICE>(GetProcAddress(d3d11, "D3D11CreateDevice")) : nullptr;
    if (makeFactory == nullptr || create == nullptr) return fail("no library");

    const auto& id = device->adapter()->devicePropertiesExt().coreDeviceId;
    Com<IDXGIFactory1> factory;
    if (!id.deviceLUIDValid || FAILED(makeFactory(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory)))) return fail("no factory");
    Com<IDXGIAdapter1> adapter;   // the one Vulkan runs on
    for (UINT i = 0; adapter == nullptr; ++i) {
      Com<IDXGIAdapter1> a;
      DXGI_ADAPTER_DESC1 desc = {};
      if (FAILED(factory->EnumAdapters1(i, &a))) return fail("no such adapter");
      if (SUCCEEDED(a->GetDesc1(&desc)) && std::memcmp(&desc.AdapterLuid, id.deviceLUID, VK_LUID_SIZE) == 0) adapter = a;
    }
    Com<ID3D11Device> d;
    Com<ID3D11DeviceContext> c;
    const D3D_FEATURE_LEVEL level = D3D_FEATURE_LEVEL_11_1;
    HRESULT hr = create(adapter.ptr(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT, &level, 1, D3D11_SDK_VERSION, &d, nullptr, &c);
    if (FAILED(hr)) return fail(str::format("no device, 0x", std::hex, uint32_t(hr)));
    HANDLE handle = nullptr;
    if (FAILED(d->QueryInterface(__uuidof(ID3D11Device5), reinterpret_cast<void**>(&m_device)))
        || FAILED(c->QueryInterface(__uuidof(ID3D11DeviceContext4), reinterpret_cast<void**>(&m_context)))
        || FAILED(m_device->CreateFence(0, D3D11_FENCE_FLAG_SHARED, __uuidof(ID3D11Fence), reinterpret_cast<void**>(&m_fence)))
        || FAILED(m_fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &handle)))
      return fail("no shared fence");

    const Rc<vk::DeviceFn> vkd = device->vkd();
    const auto import = reinterpret_cast<PFN_vkImportSemaphoreWin32HandleKHR>(vkd->sym("vkImportSemaphoreWin32HandleKHR"));
    VkSemaphoreTypeCreateInfo type { VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO };
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    const VkSemaphoreCreateInfo info { VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &type };
    VkResult vr = import != nullptr ? vkd->vkCreateSemaphore(vkd->device(), &info, nullptr, &m_semaphore) : VK_ERROR_EXTENSION_NOT_PRESENT;
    if (vr == VK_SUCCESS) {
      VkImportSemaphoreWin32HandleInfoKHR taken { VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_WIN32_HANDLE_INFO_KHR };
      taken.semaphore = m_semaphore;
      taken.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_D3D12_FENCE_BIT;
      taken.handle = handle;
      vr = import(vkd->device(), &taken);
    }
    CloseHandle(handle);
    if (vr != VK_SUCCESS) return fail(str::format("Vulkan does not take its fence, ", int(vr)));
    Logger::info("[NativeUi] the interface is drawn by Windows' own D3D11");
    return true;
  }

  HANDLE D3D11Native::share(UINT width, UINT height, DXGI_FORMAT format, UINT bind, Com<ID3D11Texture2D>& texture) {
    CD3D11_TEXTURE2D_DESC desc(format, width, height, 1, 1, bind);
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    Com<IDXGIResource1> resource;
    HANDLE handle = nullptr;
    HRESULT hr = m_device->CreateTexture2D(&desc, nullptr, &texture);
    if (SUCCEEDED(hr)) hr = texture->QueryInterface(__uuidof(IDXGIResource1), reinterpret_cast<void**>(&resource));
    if (SUCCEEDED(hr)) hr = resource->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &handle);
    if (SUCCEEDED(hr)) return handle;
    Logger::err(str::format("[NativeUi] no shared texture ", width, "x", height, " of format ", uint32_t(format), ", 0x", std::hex, uint32_t(hr)));
    texture = nullptr;
    return nullptr;
  }

  void D3D11Native::adopt(const Rc<DxvkImage>& image) {
    std::lock_guard<std::mutex> lock(m_imageMutex);
    m_images.push_back(image);
  }

  void D3D11Native::forget(const Rc<DxvkImage>& image) {
    std::lock_guard<std::mutex> lock(m_imageMutex);
    m_images.erase(std::remove(m_images.begin(), m_images.end(), image), m_images.end());
  }

  void D3D11Native::take(D3D11DeviceContext* ctx) {
    if (std::exchange(m_ours, true)) return;
    std::vector<Rc<DxvkImage>> images;
    {
      std::lock_guard<std::mutex> lock(m_imageMutex);
      images = m_images;
    }
    ctx->EmitCs([images = std::move(images), semaphore = m_semaphore, value = ++m_value](DxvkContext* c) {
      c->handOver(images, semaphore, value);
    });
    ctx->FlushCsChunk();
    m_context->Wait(m_fence.ptr(), m_value);
    m_depthReady = false;
    ++m_turns;
  }

  void D3D11Native::giveBack(D3D11DeviceContext* ctx) {
    if (!std::exchange(m_ours, false)) return;
    m_context->Signal(m_fence.ptr(), ++m_value);
    m_context->Flush();
    std::vector<Rc<DxvkImage>> images;
    {
      std::lock_guard<std::mutex> lock(m_imageMutex);
      images = m_images;
    }
    ctx->EmitCs([images = std::move(images), semaphore = m_semaphore, value = m_value, fence = m_fence](DxvkContext* c) {
      // Nsight's capture layer cannot see D3D11 signal the semaphore, so to it a wait for that never ends, and a capture
      // that holds one cannot be replayed. While it is attached the wait goes through D3D11, which it does not record.
      const bool waited = NsightGraphicsCapture::isAvailable() && SUCCEEDED(fence->SetEventOnCompletion(value, nullptr));
      c->takeBack(images, waited ? VK_NULL_HANDLE : semaphore, value);
    });
  }

  Rc<DxvkImageView> D3D11Native::import(VkFormat format, DXGI_FORMAT dxgi, UINT width, UINT height, VkImageUsageFlags usage, UINT bind, const char* name, Com<ID3D11Texture2D>& texture) {
    DxvkImageCreateInfo info;
    info.type = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.flags = 0;
    info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
    info.extent = { width, height, 1 };
    info.numLayers = info.mipLevels = 1;
    info.usage = usage;
    info.stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    info.access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.layout = VK_IMAGE_LAYOUT_GENERAL;
    info.sharing.mode = DxvkSharedHandleMode::Import;
    info.sharing.type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT;
    info.sharing.handle = share(width, height, dxgi, bind, texture);
    if (info.sharing.handle == nullptr) return nullptr;
    DxvkImageViewCreateInfo view;
    view.type = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.usage = usage & (VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    view.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    view.minLevel = view.minLayer = 0;
    view.numLevels = view.numLayers = 1;
    Rc<DxvkImageView> result;
    try {
      result = m_vk->createImageView(m_vk->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXRenderTarget, name), view);
      adopt(result->image());
    } catch (const DxvkError& e) {
      Logger::err("[NativeUi] " + e.message());
    }
    CloseHandle(info.sharing.handle);
    return result;
  }

  bool D3D11Native::prepareDepth(D3D11DeviceContext* ctx, const Depth& depth) {
    if (m_depthWidth != depth.width || m_depthHeight != depth.height) {
      giveBack(ctx);   // the set of shared images changes
      if (m_depthImage != nullptr) forget(m_depthImage->image());
      m_depthImage = nullptr;
      m_depthView = nullptr;
      m_depthRead = nullptr;
      m_depth = nullptr;
      m_depthWidth = depth.width;
      m_depthHeight = depth.height;
      const CD3D11_TEXTURE2D_DESC own(DXGI_FORMAT_R32_TYPELESS, depth.width, depth.height, 1, 1, D3D11_BIND_DEPTH_STENCIL);
      const CD3D11_DEPTH_STENCIL_VIEW_DESC view(D3D11_DSV_DIMENSION_TEXTURE2D, DXGI_FORMAT_D32_FLOAT);
      const Rc<DxvkImageView> image = import(VK_FORMAT_R32_SFLOAT, DXGI_FORMAT_R32_FLOAT, depth.width, depth.height,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS | D3D11_BIND_RENDER_TARGET, "shared scene depth", m_depthShared);
      if (image != nullptr && SUCCEEDED(m_device->CreateTexture2D(&own, nullptr, &m_depth)) && SUCCEEDED(m_device->CreateDepthStencilView(m_depth.ptr(), &view, &m_depthView))
          && SUCCEEDED(m_device->CreateShaderResourceView(m_depthShared.ptr(), nullptr, &m_depthRead)))
        m_depthImage = image;
    }
    if (m_depthImage == nullptr) return false;
    if (m_ours && m_depthReady) return true;
    // Vulkan clears a new image here, and that must have run before the depth is read. After that it only writes the depth
    // where it traces, which is over whenever D3D11 has the images.
    if (std::exchange(m_depthGiven, m_depthImage) != m_depthImage) giveBack(ctx);
    ctx->EmitCs([given = m_depthImage, depth](DxvkContext* c) {
      GameParticles& particles = GameParticles::get();
      if (particles.sceneDepth != given) {
        particles.given = given;
        particles.layer = nullptr;   // made anew, with this depth
      }
      particles.zNear = depth.zNear;
      particles.viewportMaxZ = depth.maxZ;
      particles.prepareDepth(c, { depth.width, depth.height, 1u });
    });
    take(ctx);
    m_context->CopyResource(m_depth.ptr(), m_depthShared.ptr());
    m_depthReady = true;
    return true;
  }

  bool D3D11Native::prepareLayer(D3D11DeviceContext* ctx, UINT width, UINT height) {
    if (m_layerImage == nullptr || m_layerImage->imageInfo().extent.width != width || m_layerImage->imageInfo().extent.height != height) {
      giveBack(ctx);
      if (m_layerImage != nullptr) forget(m_layerImage->image());
      m_layerView = nullptr;
      m_layerImage = import(VK_FORMAT_R16G16B16A16_SFLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT, width, height, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
        D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_RENDER_TARGET, "shared outlines", m_layerShared);
      if (m_layerImage == nullptr || FAILED(m_device->CreateRenderTargetView(m_layerShared.ptr(), nullptr, &m_layerView))) return false;
    }
    if (m_layerBlend == nullptr) {   // the layer's alpha is how much of the scene is left
      CD3D11_BLEND_DESC blend { CD3D11_DEFAULT() };
      auto& t = blend.RenderTarget[0];
      t.BlendEnable = TRUE;
      t.SrcBlend = D3D11_BLEND_ONE;
      t.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
      t.SrcBlendAlpha = D3D11_BLEND_ZERO;
      t.DestBlendAlpha = D3D11_BLEND_INV_SRC_ALPHA;
      if (FAILED(m_device->CreateBlendState(&blend, &m_layerBlend))) return false;
    }
    take(ctx);
    if (std::exchange(m_layerFrame, D3D11Rtx::gameFrame()) != D3D11Rtx::gameFrame()) {
      const FLOAT nothing[4] = { 0.0f, 0.0f, 0.0f, 1.0f };
      m_context->ClearRenderTargetView(m_layerView.ptr(), nothing);
      ctx->EmitCs([given = m_layerImage, width, height](DxvkContext* c) {
        GameParticles& particles = GameParticles::get();
        if (particles.layer != given) {
          particles.givenLayer = given;
          particles.layer = nullptr;
          particles.prepareDepth(c, { width, height, 1u });
        }
        particles.pending = true;
      });
    }
    return true;
  }

  ID3D11Buffer* D3D11Native::bufferOf(D3D11DeviceContext* ctx, D3D11Buffer* buffer, UINT from, UINT to) {
    NativeBuffer& native = buffer->native;
    const D3D11_BUFFER_DESC& theirs = *buffer->Desc();
    const bool constants = (theirs.BindFlags & D3D11_BIND_CONSTANT_BUFFER) != 0u;
    if (constants) { from = 0u; to = theirs.ByteWidth; }
    to = std::min(to, theirs.ByteWidth);
    if (native.buffer == nullptr) {
      D3D11_BUFFER_DESC desc = theirs;
      desc.Usage = D3D11_USAGE_DEFAULT;
      desc.CPUAccessFlags = 0u;
      desc.BindFlags &= D3D11_BIND_VERTEX_BUFFER | D3D11_BIND_INDEX_BUFFER | D3D11_BIND_CONSTANT_BUFFER | D3D11_BIND_SHADER_RESOURCE;
      desc.MiscFlags &= D3D11_RESOURCE_MISC_BUFFER_STRUCTURED | D3D11_RESOURCE_MISC_BUFFER_ALLOW_RAW_VIEWS;
      if (FAILED(m_device->CreateBuffer(&desc, nullptr, &native.buffer))) return nullptr;
    }
    const auto send = [&](const void* bytes) {
      const D3D11_BOX box = { from, 0u, 0u, to, 1u, 1u };
      m_context->UpdateSubresource(native.buffer.ptr(), 0u, constants ? nullptr : &box, bytes, 0u, 0u);
      m_sent += to - from;
    };
    if (buffer->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT) {
      const uint64_t gen = buffer->GetMapGeneration();
      if (from >= to || (!native.stale && native.gen == gen && from >= native.from && to <= native.to)) return native.buffer.ptr();
      m_bytes.resize(to - from);
      memcpyFromWC(m_bytes.data(), static_cast<const uint8_t*>(buffer->GetMappedSlice().mapPtr) + from, m_bytes.size());
      send(m_bytes.data());
      native.gen = gen;
      native.from = from;
      native.to = to;
      native.stale = false;
      return native.buffer.ptr();
    }
    if (!native.stale) return native.buffer.ptr();
    from = 0u;
    to = theirs.ByteWidth;
    if (buffer->GetImmutableData().size() == theirs.ByteWidth) {
      send(buffer->GetImmutableData().data());
    } else {
      // Only the GPU has it. Waiting for that is dear, but once: what the game changes later comes by updateBuffer.
      Com<ID3D11Device> device;
      ctx->GetDevice(&device);
      const CD3D11_BUFFER_DESC desc(theirs.ByteWidth, 0u, D3D11_USAGE_STAGING, D3D11_CPU_ACCESS_READ);
      Com<ID3D11Buffer> copy;
      D3D11_MAPPED_SUBRESOURCE mapped = {};
      if (FAILED(device->CreateBuffer(&desc, nullptr, &copy))) return nullptr;
      ctx->CopyResource(copy.ptr(), buffer);
      if (FAILED(ctx->Map(copy.ptr(), 0u, D3D11_MAP_READ, 0u, &mapped))) return nullptr;
      send(mapped.pData);
      ctx->Unmap(copy.ptr(), 0u);
      ++m_filled;
    }
    native.stale = false;
    return native.buffer.ptr();
  }

  ID3D11Texture2D* D3D11Native::textureOf(D3D11DeviceContext* ctx, D3D11CommonTexture* texture) {
    NativeTexture& native = texture->native;
    if (native.shared) take(ctx);
    if (native.shared || (native.texture != nullptr && !native.stale)) return native.texture.ptr();
    if (drawnInto(texture)) return own(texture);
    const D3D11_COMMON_TEXTURE_DESC& theirs = *texture->Desc();
    if (texture->GetDimension() != D3D11_RESOURCE_DIMENSION_TEXTURE2D || theirs.SampleDesc.Count != 1u) return nullptr;
    CD3D11_TEXTURE2D_DESC desc(theirs.Format, theirs.Width, theirs.Height, theirs.ArraySize, theirs.MipLevels, D3D11_BIND_SHADER_RESOURCE);
    desc.MiscFlags = theirs.MiscFlags & D3D11_RESOURCE_MISC_TEXTURECUBE;
    if (native.texture == nullptr && FAILED(m_device->CreateTexture2D(&desc, nullptr, &native.texture))) return nullptr;
    Com<ID3D11Device> device;
    ctx->GetDevice(&device);
    desc.Usage = D3D11_USAGE_STAGING;
    desc.BindFlags = desc.MiscFlags = 0u;
    desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
    Com<ID3D11Texture2D> copy;
    if (FAILED(device->CreateTexture2D(&desc, nullptr, &copy))) return nullptr;
    ctx->CopyResource(copy.ptr(), texture->GetInterface());
    for (UINT i = 0; i < texture->CountSubresources(); ++i) {
      D3D11_MAPPED_SUBRESOURCE mapped = {};
      if (FAILED(ctx->Map(copy.ptr(), i, D3D11_MAP_READ, 0u, &mapped))) return nullptr;
      m_context->UpdateSubresource(native.texture.ptr(), i, nullptr, mapped.pData, mapped.RowPitch, mapped.DepthPitch);
      ctx->Unmap(copy.ptr(), i);
    }
    ++m_filled;
    native.stale = false;
    return native.texture.ptr();
  }

  // Whether it is one of the game's pictures. Only what is drawn for the screen is drawn into those.
  bool D3D11Native::drawnInto(const D3D11CommonTexture* texture) {
    return (texture->Desc()->BindFlags & (D3D11_BIND_RENDER_TARGET | D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_UNORDERED_ACCESS)) != 0u;
  }

  ID3D11Texture2D* D3D11Native::own(D3D11CommonTexture* texture) {
    NativeTexture& native = texture->native;
    if (native.owned || native.shared) return native.texture.ptr();
    const D3D11_COMMON_TEXTURE_DESC& theirs = *texture->Desc();
    if (texture->GetDimension() != D3D11_RESOURCE_DIMENSION_TEXTURE2D || theirs.SampleDesc.Count != 1u) return nullptr;
    const CD3D11_TEXTURE2D_DESC desc(theirs.Format, theirs.Width, theirs.Height, theirs.ArraySize, theirs.MipLevels,
      theirs.BindFlags & (D3D11_BIND_RENDER_TARGET | D3D11_BIND_DEPTH_STENCIL | D3D11_BIND_SHADER_RESOURCE), D3D11_USAGE_DEFAULT, 0u, 1u, 0u,
      theirs.MiscFlags & (D3D11_RESOURCE_MISC_TEXTURECUBE | D3D11_RESOURCE_MISC_GENERATE_MIPS));
    native.texture = nullptr;
    if (FAILED(m_device->CreateTexture2D(&desc, nullptr, &native.texture))) return nullptr;
    native.owned = true;
    native.stale = false;
    return native.texture.ptr();
  }

  ID3D11DepthStencilView* D3D11Native::depthOf(D3D11DepthStencilView* view) {
    if (view->native == nullptr) {
      Com<ID3D11Resource> theirs;
      view->GetResource(&theirs);
      D3D11CommonTexture* const texture = GetCommonTexture(theirs.ptr());
      ID3D11Texture2D* const mine = texture != nullptr ? own(texture) : nullptr;
      D3D11_DEPTH_STENCIL_VIEW_DESC desc;
      view->GetDesc(&desc);
      const bool readOnly = std::exchange(desc.Flags, 0u) != 0u;
      Com<ID3D11DepthStencilView> made;
      if (mine == nullptr || FAILED(m_device->CreateDepthStencilView(mine, &desc, &made))) return nullptr;
      if (!readOnly) m_context->ClearDepthStencilView(made.ptr(), D3D11_CLEAR_DEPTH | D3D11_CLEAR_STENCIL, 1.0f, 0u);   // until the game clears it itself
      view->native = made.ptr();
    }
    return static_cast<ID3D11DepthStencilView*>(view->native.ptr());
  }

  void D3D11Native::clear(D3D11DepthStencilView* view, UINT flags, FLOAT depth, UINT8 stencil) {
    if (view->native != nullptr)
      m_context->ClearDepthStencilView(static_cast<ID3D11DepthStencilView*>(view->native.ptr()), flags, depth, stencil);
  }

  ID3D11ShaderResourceView* D3D11Native::viewOf(D3D11DeviceContext* ctx, D3D11ShaderResourceView* view) {
    Com<ID3D11Resource> theirs;
    view->GetResource(&theirs);
    D3D11_SHADER_RESOURCE_VIEW_DESC desc;
    view->GetDesc(&desc);
    ID3D11Resource* resource = nullptr;
    if (view->GetResourceType() == D3D11_RESOURCE_DIMENSION_BUFFER) {
      auto* const buffer = static_cast<D3D11Buffer*>(theirs.ptr());
      const UINT stride = buffer->Desc()->StructureByteStride;
      const bool structured = desc.ViewDimension == D3D11_SRV_DIMENSION_BUFFER && desc.Format == DXGI_FORMAT_UNKNOWN && stride != 0u;
      resource = structured ? bufferOf(ctx, buffer, desc.Buffer.FirstElement * stride, (desc.Buffer.FirstElement + desc.Buffer.NumElements) * stride)
                            : bufferOf(ctx, buffer, 0u, UINT_MAX);
    } else if (D3D11CommonTexture* const texture = GetCommonTexture(theirs.ptr())) {
      resource = textureOf(ctx, texture);
    }
    if (resource == nullptr) return nullptr;
    if (view->native == nullptr) {
      Com<ID3D11ShaderResourceView> made;
      if (FAILED(m_device->CreateShaderResourceView(resource, &desc, &made))) return nullptr;
      view->native = made.ptr();
    }
    return static_cast<ID3D11ShaderResourceView*>(view->native.ptr());
  }

  bool D3D11Native::refuse(const std::string& why) {
    ++m_refused[why];
    return false;
  }

  void D3D11Native::report() {
    const auto now = std::chrono::steady_clock::now();
    if (now - m_reported < std::chrono::seconds(10)) return;
    m_reported = now;
    std::string line = str::format("[NativeUi] draws=", std::exchange(m_drawn, 0u), " turns=", std::exchange(m_turns, 0u),
      " filled from the GPU=", std::exchange(m_filled, 0u), " KB sent=", std::exchange(m_sent, 0ull) / 1024u, " passes left out=", std::exchange(m_passes, 0u));
    for (const auto& [why, n] : m_refused) line += str::format(" | not drawn, ", why, "=", n);
    m_refused.clear();
    Logger::info(line);
  }

  ID3D11RenderTargetView* D3D11Native::targetOf(D3D11RenderTargetView* view) {
    if (view->native == nullptr) {
      Com<ID3D11Resource> theirs;
      view->GetResource(&theirs);
      D3D11CommonTexture* const texture = GetCommonTexture(theirs.ptr());
      ID3D11Texture2D* const mine = texture != nullptr ? own(texture) : nullptr;
      D3D11_RENDER_TARGET_VIEW_DESC desc;
      view->GetDesc(&desc);
      Com<ID3D11RenderTargetView> made;
      if (mine == nullptr || FAILED(m_device->CreateRenderTargetView(mine, &desc, &made))) return nullptr;
      if (texture->native.owned) {
        const FLOAT nothing[4] = {};
        m_context->ClearRenderTargetView(made.ptr(), nothing);   // until the game clears it itself
      }
      view->native = made.ptr();
    }
    return static_cast<ID3D11RenderTargetView*>(view->native.ptr());
  }

  void D3D11Native::clear(D3D11DeviceContext* ctx, D3D11RenderTargetView* view, const FLOAT color[4]) {
    Com<ID3D11Resource> theirs;
    view->GetResource(&theirs);
    D3D11CommonTexture* const texture = GetCommonTexture(theirs.ptr());
    if (texture == nullptr || !(texture->native.owned || texture->native.shared)) return;
    if (texture->native.shared) { take(ctx); m_screenTouched = true; }
    if (ID3D11RenderTargetView* const mine = targetOf(view)) m_context->ClearRenderTargetView(mine, color);
  }

  // True: nothing is left for Vulkan to copy.
  bool D3D11Native::copy(D3D11DeviceContext* ctx, D3D11CommonTexture* to, const VkImageSubresourceLayers& toLayers, VkOffset3D at,
                         D3D11CommonTexture* from, const VkImageSubresourceLayers& fromLayers, const D3D11_BOX& box) {
    if ((!drawnInto(to) && !drawnInto(from)) || to->Desc()->Usage == D3D11_USAGE_STAGING) {
      if (from->native.shared) giveBack(ctx);
      return false;
    }
    if (drawnInto(from) && !from->native.owned && !from->native.shared) return true;   // nothing was drawn into it
    ID3D11Texture2D* const source = textureOf(ctx, from);
    ID3D11Texture2D* const target = own(to);
    if (source == nullptr || target == nullptr) return true;
    if (to->native.shared) { take(ctx); m_screenTouched = true; }
    for (uint32_t i = 0; i < toLayers.layerCount; ++i)
      m_context->CopySubresourceRegion(target, D3D11CalcSubresource(toLayers.mipLevel, toLayers.baseArrayLayer + i, to->Desc()->MipLevels), at.x, at.y, at.z,
        source, D3D11CalcSubresource(fromLayers.mipLevel, fromLayers.baseArrayLayer + i, from->Desc()->MipLevels), &box);
    return true;
  }

  void D3D11Native::makeMips(D3D11DeviceContext* ctx, D3D11ShaderResourceView* view) {
    Com<ID3D11Resource> theirs;
    view->GetResource(&theirs);
    D3D11CommonTexture* const texture = GetCommonTexture(theirs.ptr());
    if (texture == nullptr || !texture->native.owned) return;
    if (ID3D11ShaderResourceView* const mine = viewOf(ctx, view)) m_context->GenerateMips(mine);
  }

  void D3D11Native::updateBuffer(D3D11Buffer* buffer, UINT offset, UINT length, const void* known) {
    NativeBuffer& native = buffer->native;
    if (native.buffer == nullptr || native.stale) return;
    const bool constants = (buffer->Desc()->BindFlags & D3D11_BIND_CONSTANT_BUFFER) != 0u;
    if (known == nullptr || (constants && length != buffer->Desc()->ByteWidth)) {
      native.stale = true;
      return;
    }
    const D3D11_BOX box = { offset, 0u, 0u, offset + length, 1u, 1u };
    m_context->UpdateSubresource(native.buffer.ptr(), 0u, constants ? nullptr : &box, known, 0u, 0u);
  }

  void D3D11Native::updateTexture(D3D11CommonTexture* texture, UINT subresource, const D3D11_BOX* box, const void* data, UINT rowPitch, UINT depthPitch) {
    NativeTexture& native = texture->native;
    if (native.texture == nullptr || native.stale || native.shared || (native.owned && data == nullptr)) return;
    if (data == nullptr) native.stale = true;
    else m_context->UpdateSubresource(native.texture.ptr(), subresource, box, data, rowPitch, depthPitch);
  }

  bool D3D11Native::draw(D3D11DeviceContext* ctx, const Draw& d, const Depth& depth) {
    report();
    const D3D11ContextState& st = ctx->m_state;
    if (st.vs.shader == nullptr || st.gs.shader != nullptr || st.hs.shader != nullptr || st.ds.shader != nullptr) return refuse("other stages");
    ID3D11RenderTargetView* targets[D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
    D3D11CommonTexture* screen = nullptr;
    bool shared = d.overScene, onScreen = false;
    for (size_t i = 0; i < st.om.renderTargetViews.size(); ++i) {
      D3D11RenderTargetView* const view = st.om.renderTargetViews[i].ptr();
      if (view == nullptr) continue;
      Com<ID3D11Resource> into;
      view->GetResource(&into);
      D3D11CommonTexture* const texture = GetCommonTexture(into.ptr());
      if (texture == nullptr) return refuse("a target it cannot have");
      if (screen == nullptr) screen = texture;
      onScreen |= texture->native.shared;
    }
    if (screen == nullptr) return refuse("no target");
    shared |= onScreen;
    // One that reads nothing at all fills a picture of the scene before the game draws into it, which it does not.
    if (d.traced && !shared && !d.outlines && d.count <= 6u && st.ps.shader != nullptr && st.ps.shader->GetCommonShader()->GetCbuffers().empty()
        && st.ps.shader->GetCommonShader()->GetResourceNamesAndSlots().empty() && st.rs.viewports[0].Width >= float(screen->Desc()->Width)
        && st.rs.viewports[0].Height >= float(screen->Desc()->Height)) { ++m_passes; return false; }
    // A pass of the scene's over the whole screen (ambient occlusion): it reads pictures that were never drawn.
    if (d.traced && !shared && !d.outlines && st.ps.shader != nullptr)
      for (const auto& [name, slot] : st.ps.shader->GetCommonShader()->GetResourceNamesAndSlots()) {
        D3D11ShaderResourceView* const view = slot < st.ps.shaderResources.views.size() ? st.ps.shaderResources.views[slot].ptr() : nullptr;
        if (view == nullptr || name.find("ampler") != std::string::npos || view->GetResourceType() == D3D11_RESOURCE_DIMENSION_BUFFER) continue;
        Com<ID3D11Resource> read;
        view->GetResource(&read);
        const D3D11CommonTexture* const texture = GetCommonTexture(read.ptr());
        if (drawnInto(texture) && !texture->native.shared && !texture->native.owned) { ++m_passes; return false; }
      }

    // Hidden by the scene, or by what else the interface drew into the game's depth.
    const D3D11DepthStencilState* const ds = st.om.dsState;
    const bool byScene = depth.width != 0u && !d.outlines && !d.overScene;
    ID3D11DepthStencilView* hidden = nullptr;
    if (byScene) {
      if (ds != nullptr && ds->Desc()->StencilEnable) return refuse("stencil");
    } else if (!d.overScene && st.om.depthStencilView != nullptr && (ds == nullptr || ds->Desc()->DepthEnable || ds->Desc()->StencilEnable)) {
      hidden = depthOf(st.om.depthStencilView.ptr());
      if (hidden == nullptr) return refuse("depth view");
    }

    // The game's objects, as Windows' library has them. Each is made once and kept by the game's.
    const D3D11CommonShader* const vsc = st.vs.shader->GetCommonShader();
    const D3D11CommonShader* const psc = st.ps.shader != nullptr ? st.ps.shader->GetCommonShader() : nullptr;
    if (st.vs.shader->native == nullptr) {
      Com<ID3D11VertexShader> made;
      if (FAILED(m_device->CreateVertexShader(vsc->GetBytecode().data(), vsc->GetBytecode().size(), nullptr, &made))) return refuse("vertex shader");
      st.vs.shader->native = made.ptr();
    }
    if (psc != nullptr && st.ps.shader->native == nullptr) {
      Com<ID3D11PixelShader> made;
      if (FAILED(m_device->CreatePixelShader(psc->GetBytecode().data(), psc->GetBytecode().size(), nullptr, &made))) return refuse("pixel shader");
      st.ps.shader->native = made.ptr();
    }
    D3D11InputLayout* const layout = st.ia.inputLayout.ptr();
    if (layout != nullptr && layout->native == nullptr) {
      std::vector<D3D11_INPUT_ELEMENT_DESC> elements = layout->elements;
      for (size_t i = 0; i < elements.size(); ++i) elements[i].SemanticName = layout->names[i].c_str();
      Com<ID3D11InputLayout> made;
      if (FAILED(m_device->CreateInputLayout(elements.data(), UINT(elements.size()), layout->signature.data(), layout->signature.size(), &made))) return refuse("input layout");
      layout->native = made.ptr();
    }
    if (d.overScene) {
      if (!prepareLayer(ctx, screen->Desc()->Width, screen->Desc()->Height)) return refuse("no shared layer");
      targets[0] = m_layerView.ptr();
    } else {
      for (size_t i = 0; i < st.om.renderTargetViews.size(); ++i)
        if (st.om.renderTargetViews[i] != nullptr && (targets[i] = targetOf(st.om.renderTargetViews[i].ptr())) == nullptr) return refuse("target");
    }
    if (st.om.cbState != nullptr && st.om.cbState->native == nullptr) {
      D3D11_BLEND_DESC1 desc;
      st.om.cbState->GetDesc1(&desc);
      Com<ID3D11BlendState1> made;
      if (FAILED(m_device->CreateBlendState1(&desc, &made))) return refuse("blend state");
      st.om.cbState->native = made.ptr();
    }
    if (st.om.dsState != nullptr && st.om.dsState->native == nullptr) {
      D3D11_DEPTH_STENCIL_DESC desc;
      st.om.dsState->GetDesc(&desc);
      Com<ID3D11DepthStencilState> made;
      if (FAILED(m_device->CreateDepthStencilState(&desc, &made))) return refuse("depth state");
      st.om.dsState->native = made.ptr();
    }
    if (st.rs.state != nullptr && st.rs.state->native == nullptr) {
      D3D11_RASTERIZER_DESC desc;
      st.rs.state->GetDesc(&desc);
      Com<ID3D11RasterizerState> made;
      if (FAILED(m_device->CreateRasterizerState(&desc, &made))) return refuse("rasterizer state");
      st.rs.state->native = made.ptr();
    }

    // What the shaders read.
    struct Stage {
      std::vector<std::tuple<UINT, ID3D11Buffer*, UINT, UINT>> constants;
      std::vector<std::pair<UINT, ID3D11ShaderResourceView*>> views;
      std::vector<std::pair<UINT, ID3D11SamplerState*>> samplers;
    } stages[2];
    const auto collect = [&](const D3D11CommonShader* shader, const auto& bound, Stage& out) -> std::string {
      for (const auto& [name, info] : shader->GetCbuffers()) {
        if (info.bindSlot >= bound.constantBuffers.size()) continue;
        const D3D11ConstantBufferBinding& cb = bound.constantBuffers[info.bindSlot];
        ID3D11Buffer* const native = cb.buffer != nullptr ? bufferOf(ctx, cb.buffer.ptr(), 0u, UINT_MAX) : nullptr;
        if (cb.buffer != nullptr && native == nullptr) return "constant buffer";
        out.constants.emplace_back(info.bindSlot, native, cb.constantOffset, cb.constantCount);
      }
      for (const auto& [name, slot] : shader->GetResourceNamesAndSlots()) {
        if (name.find("ampler") != std::string::npos || slot >= bound.shaderResources.views.size()) continue;
        if (shader == psc && slot == d.depthSlot) continue;
        D3D11ShaderResourceView* const view = bound.shaderResources.views[slot].ptr();
        ID3D11ShaderResourceView* const native = view != nullptr ? viewOf(ctx, view) : nullptr;
        if (view != nullptr && native == nullptr) {
          Com<ID3D11Resource> read;
          view->GetResource(&read);
          D3D11_SHADER_RESOURCE_VIEW_DESC desc;
          view->GetDesc(&desc);
          const D3D11CommonTexture* const texture = GetCommonTexture(read.ptr());
          return str::format(name, " as ", uint32_t(desc.ViewDimension), "/", uint32_t(desc.Format), texture != nullptr
            ? str::format(" of ", texture->Desc()->Width, "x", texture->Desc()->Height, "/", uint32_t(texture->Desc()->Format), " samples ", texture->Desc()->SampleDesc.Count, " bind ", texture->Desc()->BindFlags,
                " has it ", texture->native.texture != nullptr, " stale ", texture->native.stale)
            : str::format(" of ", static_cast<D3D11Buffer*>(read.ptr())->Desc()->ByteWidth, " bytes, elements ", desc.Buffer.FirstElement, "+", desc.Buffer.NumElements));
        }
        out.views.emplace_back(slot, native);
      }
      for (UINT i = 0; i < bound.samplers.size(); ++i) {
        D3D11SamplerState* const sampler = bound.samplers[i];
        if (sampler == nullptr) continue;
        if (sampler->native == nullptr) {
          D3D11_SAMPLER_DESC desc;
          sampler->GetDesc(&desc);
          Com<ID3D11SamplerState> made;
          if (FAILED(m_device->CreateSamplerState(&desc, &made))) return "sampler";
          sampler->native = made.ptr();
        }
        out.samplers.emplace_back(i, static_cast<ID3D11SamplerState*>(sampler->native.ptr()));
      }
      return {};
    };
    if (const std::string why = collect(vsc, st.vs, stages[0]); !why.empty()) return refuse(why);
    if (const std::string why = psc != nullptr ? collect(psc, st.ps, stages[1]) : std::string(); !why.empty()) return refuse(why);

    // The vertices. Of those the game writes anew for each draw, only what this one reads.
    int64_t first = d.start, last = int64_t(d.start) + d.count;
    ID3D11Buffer* indices = nullptr;
    if (d.indexed) {
      D3D11Buffer* const ib = st.ia.indexBuffer.buffer.ptr();
      if (ib == nullptr) return refuse("no indices");
      const UINT size = st.ia.indexBuffer.format == DXGI_FORMAT_R32_UINT ? 4u : 2u;
      const UINT from = st.ia.indexBuffer.offset + d.start * size, to = std::min(from + d.count * size, ib->Desc()->ByteWidth);
      indices = bufferOf(ctx, ib, from, to);
      if (indices == nullptr || from >= to) return refuse("index buffer");
      const uint8_t* const mapped = ib->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT ? static_cast<const uint8_t*>(ib->GetMappedSlice().mapPtr)
                                  : ib->GetImmutableData().size() == ib->Desc()->ByteWidth ? ib->GetImmutableData().data() : nullptr;
      first = 0;
      last = INT32_MAX;
      // Vertices that stay are there in full already: for an outline that was every index of a whole model, each frame.
      const bool anew = layout != nullptr && std::any_of(layout->elements.begin(), layout->elements.end(), [&](const D3D11_INPUT_ELEMENT_DESC& e) {
        D3D11Buffer* const vb = st.ia.vertexBuffers[e.InputSlot].buffer.ptr();
        return vb != nullptr && e.InputSlotClass != D3D11_INPUT_PER_INSTANCE_DATA && vb->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT;
      });
      if (mapped != nullptr && anew) {
        m_indices.resize(to - from);
        memcpyFromWC(m_indices.data(), mapped + from, m_indices.size());
        uint32_t least = UINT32_MAX, most = 0u;
        for (size_t i = 0; i + size <= m_indices.size(); i += size) {
          uint32_t v = 0u;
          std::memcpy(&v, m_indices.data() + i, size);
          if (v == (size == 4u ? UINT32_MAX : 0xFFFFu)) continue;   // starts a new strip
          least = std::min(least, v);
          most = std::max(most, v);
        }
        first = std::max<int64_t>(int64_t(least) + d.base, 0);
        last = std::max<int64_t>(int64_t(most) + d.base + 1, first);
      }
    }
    ID3D11Buffer* vertices[D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {};
    UINT strides[D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {}, offsets[D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT] = {};
    if (layout != nullptr)
      for (const D3D11_INPUT_ELEMENT_DESC& e : layout->elements) {
        const D3D11VertexBufferBinding& vb = st.ia.vertexBuffers[e.InputSlot];
        if (vb.buffer == nullptr || vertices[e.InputSlot] != nullptr) continue;
        const bool each = e.InputSlotClass == D3D11_INPUT_PER_INSTANCE_DATA;
        const int64_t a = each ? int64_t(d.startInstance) : first, b = each ? int64_t(d.startInstance) + d.copies : last;
        const int64_t size = vb.buffer->Desc()->ByteWidth;
        const int64_t from = vb.stride != 0u ? std::min(vb.offset + a * vb.stride, size) : 0, to = vb.stride != 0u ? std::min(vb.offset + b * vb.stride, size) : size;
        vertices[e.InputSlot] = bufferOf(ctx, vb.buffer.ptr(), UINT(from), UINT(to));
        if (vertices[e.InputSlot] == nullptr) return refuse("vertex buffer");
        strides[e.InputSlot] = vb.stride;
        offsets[e.InputSlot] = vb.offset;
      }

    if ((byScene || d.depthSlot != UINT_MAX) && !prepareDepth(ctx, depth)) return refuse("no shared depth");
    if (shared) take(ctx);
    m_screenTouched |= onScreen && !d.overScene;

    ID3D11DeviceContext4* const c = m_context.ptr();
    c->IASetInputLayout(layout != nullptr ? static_cast<ID3D11InputLayout*>(layout->native.ptr()) : nullptr);
    c->IASetPrimitiveTopology(st.ia.primitiveTopology);
    c->IASetVertexBuffers(0u, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT, vertices, strides, offsets);
    if (d.indexed) c->IASetIndexBuffer(indices, st.ia.indexBuffer.format, st.ia.indexBuffer.offset);
    // First: a picture still bound as the target of the draw before could not be read.
    c->OMSetRenderTargets(D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT, targets, byScene ? m_depthView.ptr() : hidden);
    c->VSSetShader(static_cast<ID3D11VertexShader*>(st.vs.shader->native.ptr()), nullptr, 0u);
    c->PSSetShader(psc != nullptr ? static_cast<ID3D11PixelShader*>(st.ps.shader->native.ptr()) : nullptr, nullptr, 0u);
    for (const auto& [slot, buffer, offset, count] : stages[0].constants) {
      if (offset != 0u) c->VSSetConstantBuffers1(slot, 1u, &buffer, &offset, &count);
      else c->VSSetConstantBuffers(slot, 1u, &buffer);
    }
    for (const auto& [slot, buffer, offset, count] : stages[1].constants) {
      if (offset != 0u) c->PSSetConstantBuffers1(slot, 1u, &buffer, &offset, &count);
      else c->PSSetConstantBuffers(slot, 1u, &buffer);
    }
    for (const auto& [slot, view] : stages[0].views) c->VSSetShaderResources(slot, 1u, &view);
    for (const auto& [slot, view] : stages[1].views) c->PSSetShaderResources(slot, 1u, &view);
    if (d.depthSlot != UINT_MAX) c->PSSetShaderResources(d.depthSlot, 1u, &m_depthRead);
    for (const auto& [slot, sampler] : stages[0].samplers) c->VSSetSamplers(slot, 1u, &sampler);
    for (const auto& [slot, sampler] : stages[1].samplers) c->PSSetSamplers(slot, 1u, &sampler);
    c->RSSetState(st.rs.state != nullptr ? static_cast<ID3D11RasterizerState*>(st.rs.state->native.ptr()) : nullptr);
    c->RSSetViewports(st.rs.numViewports, st.rs.viewports.data());
    c->RSSetScissorRects(st.rs.numScissors, st.rs.scissors.data());
    if (d.overScene) c->OMSetBlendState(m_layerBlend.ptr(), nullptr, UINT_MAX);
    else c->OMSetBlendState(st.om.cbState != nullptr ? static_cast<ID3D11BlendState1*>(st.om.cbState->native.ptr()) : nullptr, st.om.blendFactor, st.om.sampleMask);
    c->OMSetDepthStencilState(st.om.dsState != nullptr ? static_cast<ID3D11DepthStencilState*>(st.om.dsState->native.ptr()) : nullptr, st.om.stencilRef);
    if (d.indexed) c->DrawIndexedInstanced(d.count, d.copies, d.start, d.base, d.startInstance);
    else c->DrawInstanced(d.count, d.copies, d.start, d.startInstance);
    ++m_drawn;
    return true;
  }

}
