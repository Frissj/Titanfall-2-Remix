#pragma once

#include <mutex>

namespace dxvk {

  // The level's distance fog, c_fogParams k0..k4 as the main camera last had it. The game's
  // surface shaders apply it themselves; composite.comp.slang applies it to Remix's surfaces instead.
  // Written by captureEngineFog in d3d11_rtx.cpp on the game's threads, read on the CS thread.
  struct EngineFog {
    struct Params { float k[5][4]; };

    void set(const Params& p) {
      std::lock_guard<std::mutex> lock(m_mutex);
      m_params = p;
    }

    Params read() const {
      std::lock_guard<std::mutex> lock(m_mutex);
      return m_params;
    }

    static EngineFog& get();   // rtx_postFx.cpp
    // The 3D skybox's, with its heights relative to the camera. Written by captureSkyFog. Its last number, which the
    // fog does not use, is c_maxLightingValue: the most a colour of the sky may have. 0: unknown.
    static EngineFog& sky();

  private:
    mutable std::mutex m_mutex;
    Params m_params = {};      // k0.w, the most the fog may cover, is 0: no fog
  };

}
