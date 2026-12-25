#pragma once

#include <atomic>
#include <cstddef>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <type_traits>
#include <utility>

// Room at the end of long-lived objects for fields added by a live C++ patch.
//
// These objects are held by the game or by the device and cannot be destroyed
// and rebuilt around a patch the way rtx_live_state.h does. Instead each one is
// allocated with spare zeroed bytes after it, so a field APPENDED to the end of
// the most derived class is already there, and reads as zero, in the objects
// that exist when the patch arrives. Its initialiser does not run for them, so
// the type must be valid when all zero: numbers, pointers, Rc, unique_ptr and
// vector are; the unordered containers are not (hold one by unique_ptr).
namespace dxvk::livetail {

  constexpr size_t kBytes = 256;

  inline void* allocate(size_t size) {
    void* p = ::operator new(size + kBytes);
    return std::memset(p, 0, size + kBytes);
  }

  inline void* allocate(size_t size, std::align_val_t alignment) {
    void* p = ::operator new(size + kBytes, alignment);
    return std::memset(p, 0, size + kBytes);
  }

  // A FIELD ADDED FROM OUTSIDE, for where appending does not reach: a base class
  // that others derive from, an object embedded in another (DxvkObjects,
  // D3D11Device), or a field whose type has to change. Works on any object.
  //
  //   auto& hits = livetail::attached<uint32_t>(this, "hits");
  //
  // The arguments after the name construct it on first use. It goes when an Rc
  // or COM object is freed; on anything else it lives as long as the process.
  // Give it a new name when T changes. It costs a lock and a map lookup: move it
  // into the class at the next build.
  struct AttachedValue {
    void* value = nullptr;
    void (*destroy)(void*) = nullptr;
  };

  struct AttachedStore {
    std::recursive_mutex mutex;   // constructing one value may attach another
    std::map<std::pair<void*, std::string>, AttachedValue> values;
    std::atomic<size_t> count { 0 };
  };

  // Never freed: objects are still being released during static destruction.
  inline AttachedStore& attachedStore() {
    static AttachedStore& s_store = *new AttachedStore();
    return s_store;
  }

  template<typename T, typename Obj, typename... Args>
  T& attached(Obj* object, const char* name, Args&&... args) {
    // The address the object was allocated at, whichever base we were given.
    void* key;
    if constexpr (std::is_polymorphic_v<Obj>)
      key = const_cast<void*>(dynamic_cast<const void*>(object));
    else
      key = const_cast<void*>(static_cast<const void*>(object));

    AttachedStore& store = attachedStore();
    std::lock_guard<std::recursive_mutex> lock(store.mutex);
    AttachedValue& v = store.values[{ key, name }];
    if (v.value == nullptr) {
      v.value = new T(std::forward<Args>(args)...);
      v.destroy = [](void* p) { delete static_cast<T*>(p); };
      store.count.store(store.values.size(), std::memory_order_release);
    }
    return *static_cast<T*>(v.value);
  }

  // Called for every Rc and COM object freed. One load until something is attached.
  inline void detachAll(void* object) {
    AttachedStore& store = attachedStore();
    if (store.count.load(std::memory_order_acquire) == 0)
      return;
    std::map<std::pair<void*, std::string>, AttachedValue> mine;
    {
      std::lock_guard<std::recursive_mutex> lock(store.mutex);
      auto it = store.values.lower_bound({ object, std::string() });
      while (it != store.values.end() && it->first.first == object)
        mine.insert(store.values.extract(it++));
      store.count.store(store.values.size(), std::memory_order_release);
    }
    // Outside the lock: a value may hold the last reference to another object.
    for (auto& kv : mine)
      if (kv.second.value != nullptr)
        kv.second.destroy(kv.second.value);
  }

  inline void free(void* p) {
    detachAll(p);
    ::operator delete(p);
  }

  inline void free(void* p, std::align_val_t alignment) {
    detachAll(p);
    ::operator delete(p, alignment);
  }

  // For a type that does not already allocate this way through its base class.
  template<typename T, typename... Args>
  std::unique_ptr<T> makeUnique(Args&&... args) {
    if constexpr (alignof(T) > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
      return std::make_unique<T>(std::forward<Args>(args)...);   // no tail
    } else {
      void* p = allocate(sizeof(T));
      try {
        return std::unique_ptr<T>(::new (p) T(std::forward<Args>(args)...));
      } catch (...) {
        ::operator delete(p);
        throw;
      }
    }
  }

}

// In a base class: every derived class allocated with new gets the tail.
#define DXVK_LIVE_TAIL_ALLOCATION                                                                              \
  static void* operator new(size_t size) { return ::dxvk::livetail::allocate(size); }                          \
  static void* operator new(size_t size, std::align_val_t a) { return ::dxvk::livetail::allocate(size, a); }   \
  static void* operator new(size_t, void* where) { return where; }                                             \
  static void operator delete(void* p) { ::dxvk::livetail::free(p); }                                          \
  static void operator delete(void* p, std::align_val_t a) { ::dxvk::livetail::free(p, a); }                   \
  static void operator delete(void*, void*) { }
