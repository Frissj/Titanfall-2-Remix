#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <new>
#include <thread>
#include <utility>
#include <vector>

// State that a live C++ patch may change the layout of. The reload point
// (D3D11SwapChain::RecycleReloadableState) destroys all of it with the old code,
// applies the patch, and builds it again with the new code.
//
//   ReloadBlock       one object at a fixed address with room to grow, so every
//                     reference and pointer to it stays valid across a rebuild.
//   LiveStaticBlock   the same, for an object with static storage.
//   LiveCache         a static container of structs. Emptied before the patch;
//                     the container itself never changes size, its elements may.
//   LiveTlsCache      the same, for a thread_local container. Only its own
//                     thread may empty it.
namespace dxvk::livestate {

  struct Entry {
    void* self;
    void (*reset)(void*);
    void (*create)(void*);     // null for a cache: emptying it is all there is to do
    std::thread::id owner;     // empty: shared, reset by the reload point
  };

  struct Registry {
    std::mutex mutex;
    std::vector<Entry> entries;
  };

  // Never freed: a thread_local cache unregisters whenever its thread ends.
  inline Registry& registry() {
    static Registry& s_registry = *new Registry();
    return s_registry;
  }

  inline void add(const Entry& entry) {
    std::lock_guard<std::mutex> lock(registry().mutex);
    registry().entries.push_back(entry);
  }

  inline void remove(void* self) {
    std::lock_guard<std::mutex> lock(registry().mutex);
    auto& v = registry().entries;
    v.erase(std::remove_if(v.begin(), v.end(), [self](const Entry& e) { return e.self == self; }), v.end());
  }

  // Runs on copies, so that what is destroyed may itself unregister.
  template<typename Pred, typename Fn>
  inline uint32_t forEach(Pred pred, Fn fn) {
    std::vector<Entry> v;
    {
      std::lock_guard<std::mutex> lock(registry().mutex);
      v = registry().entries;
    }
    uint32_t n = 0;
    for (const Entry& e : v) {
      if (pred(e)) {
        fn(e);
        ++n;
      }
    }
    return n;
  }

  // A PER-THREAD VARIABLE THAT CAN BE ADDED BY A LIVE PATCH, which a new
  // thread_local cannot: Live++ has no way to grow a running thread's TLS block.
  // Every one of these lives in one thread_local that has been there all along
  // (rtx_live_tweak.cpp). It costs a map lookup, so take the reference once per
  // call, and turn it into a plain thread_local at the next build if it is hot.
  //
  //   auto& seen = livestate::perThread<std::vector<Foo>>("myProbe.seen");
  //
  // Emptied at every reload on the frame and CS threads. On any other thread,
  // give it a new name when T changes.
  struct ThreadSlot {
    void* value = nullptr;
    void (*destroy)(void*) = nullptr;
    size_t size = 0;
  };
  ThreadSlot& threadSlot(const char* name);
  void clearThreadSlots();

  template<typename T>
  T& perThread(const char* name) {
    ThreadSlot& slot = threadSlot(name);
    // A slot of another size was made by an older version of T, which only that
    // version could destroy. It is leaked.
    if (slot.value == nullptr || slot.size != sizeof(T)) {
      slot.value = new T { };
      slot.destroy = [](void* p) { delete static_cast<T*>(p); };
      slot.size = sizeof(T);
    }
    return *static_cast<T*>(slot.value);
  }

  // The calling thread's own caches.
  inline uint32_t resetThread() {
    clearThreadSlots();
    return forEach([id = std::this_thread::get_id()](const Entry& e) { return e.owner == id; },
                   [](const Entry& e) { e.reset(e.self); });
  }

  // Everything shared. The caller has drained every thread that uses it.
  inline uint32_t resetShared() {
    return forEach([](const Entry& e) { return e.owner == std::thread::id(); },
                   [](const Entry& e) { e.reset(e.self); });
  }

  // After the patch: builds what resetShared destroyed.
  inline void createShared() {
    forEach([](const Entry& e) { return e.create != nullptr; },
            [](const Entry& e) { e.create(e.self); });
  }

  // destroy() and create() are not inlined: the reload point is on the stack
  // during the patch and keeps its old code, so it has to call out to reach the
  // patched constructor.
  template<typename T, size_t Spare>
  class ReloadBlock {
  public:
    template<typename... Args>
    explicit ReloadBlock(Args&&... args)
      : m_capacity(sizeof(T) + Spare)
      , m_memory(::operator new(m_capacity, std::align_val_t(kAlign))) {
      create(std::forward<Args>(args)...);
    }

    ~ReloadBlock() {
      destroy();
      ::operator delete(m_memory, std::align_val_t(kAlign));
    }

    ReloadBlock(const ReloadBlock&) = delete;
    ReloadBlock& operator=(const ReloadBlock&) = delete;

    T& get() { return *static_cast<T*>(m_memory); }

    // Set by create(), not sizeof here: the reload point keeps its old code
    // through the patch, and the compiler had folded the size into it.
    size_t size() const { return m_size; }

    template<typename... Args>
    __declspec(noinline) void create(Args&&... args) {
      // The address cannot change, so there is nothing to fall back to.
      if (sizeof(T) > m_capacity)
        throw std::bad_alloc();
      std::memset(m_memory, 0, m_capacity);   // so a field appended later reads as zero
      ::new (m_memory) T(std::forward<Args>(args)...);
      m_size = sizeof(T);
      m_alive = true;
    }

    __declspec(noinline) void destroy() {
      if (m_alive) {
        m_alive = false;
        get().~T();
      }
    }

  private:
    static constexpr size_t kAlign = std::max<size_t>(alignof(T), 64);
    size_t m_capacity;
    void* m_memory;
    size_t m_size = 0;
    bool m_alive = false;
  };

  template<typename T>
  class LiveStaticBlock {
  public:
    LiveStaticBlock() {
      add({ this, [](void* p) { static_cast<LiveStaticBlock*>(p)->m_block.destroy(); },
                  [](void* p) { static_cast<LiveStaticBlock*>(p)->m_block.create(); }, {} });
    }
    ~LiveStaticBlock() { remove(this); }

    T& get() { return m_block.get(); }

  private:
    ReloadBlock<T, 64 * 1024> m_block;
  };

  template<typename T, bool ThreadLocal>
  class BasicLiveCache : public T {
  public:
    BasicLiveCache() {
      add({ this, &reset, nullptr, ThreadLocal ? std::this_thread::get_id() : std::thread::id() });
    }
    ~BasicLiveCache() { remove(this); }

    BasicLiveCache(const BasicLiveCache&) = delete;
    BasicLiveCache& operator=(const BasicLiveCache& other) {
      T::operator=(static_cast<const T&>(other));
      return *this;
    }
    using T::operator=;

  private:
    static void reset(void* p) {
      T* const container = static_cast<BasicLiveCache*>(p);
      container->~T();
      ::new (static_cast<void*>(container)) T();
    }
  };

  template<typename T> using LiveCache = BasicLiveCache<T, false>;
  template<typename T> using LiveTlsCache = BasicLiveCache<T, true>;

}
