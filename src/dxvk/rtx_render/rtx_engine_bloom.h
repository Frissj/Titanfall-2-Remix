#pragma once

#include <mutex>

namespace dxvk {

  // How the game adds its glow in its final pass (CBufEnginePost):
  //   picture + amount * blurred^exponent + wideAmount * wideBlurred^wideExponent
  // The first is the whole picture blurred, the second the picture squared and blurred wider.
  // ponytail: its streak glow (light above 5, blurred sideways) is not shown; add it when a
  // level shows one.
  // Written by HarvestEnginePostAndForward on the game's threads, read by DxvkBloom.
  struct EngineBloom {
    struct Params { float amount = 0.0f, exponent = 1.0f, wideAmount = 0.0f, wideExponent = 1.0f; };

    void set(const Params& p) {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_params = p;
    }

    Params read() const {
      std::lock_guard<std::mutex> lock(m_mutex);
      return m_params;
    }

    static EngineBloom& get();   // rtx_bloom.cpp

  private:
    mutable std::mutex m_mutex;
    Params m_params;             // both amounts 0: Remix's own bloom
  };

}
