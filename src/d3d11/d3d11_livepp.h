#pragma once

namespace dxvk::livepp {

  // Live C++ patching through Live++ (https://liveplusplus.tech). Compiled to
  // no-ops unless livepp_path.txt at the repo root names an installation; see
  // src/d3d11/meson.build.
  //
  // WHAT A PATCH MAY CHANGE, by where the data lives:
  //  - D3D11Rtx, SceneManager and everything it owns (instances, geometry
  //    entries, draw states, lights, materials), and the elements of any static
  //    wrapped by rtx_live_state.h: anything. The reload point rebuilds them.
  //  - Any Rc or COM object (RtxContext, DxvkBuffer, D3D11 buffers, textures,
  //    views, shaders, contexts, the swapchain), the render passes, Resources,
  //    ImGUI, RtxTextureManager and BindlessResourceManager: fields appended to
  //    the end of the most derived class, 256 bytes in all, of a type that is
  //    valid when zero. See util_live_tail.h.
  //  - A struct held directly in a static, state shared with the engine hooks
  //    included: anything, IF EVERY STATIC OF THAT TYPE IS RENAMED in the same
  //    patch. A renamed static is a new one with its own storage; the old one
  //    stays with the old code.
  //  - A per-thread variable: add livestate::perThread, never a thread_local.
  //    An `if` or `{}` above a thread_local in the same function renames it,
  //    which counts as adding one: put the new code in its own function.
  //    live_patch.py refuses such a patch.
  //    To change a struct held directly in a thread_local, move that variable
  //    to perThread in the same patch.
  //
  //  - Everything else, base classes, DxvkObjects and D3D11Device included: add
  //    the field with livetail::attached (util_live_tail.h).
  //
  // Outside the first group, do not remove, reorder or retype a field: stop
  // using it, add its replacement by one of the routes above, and tidy up at the
  // next build. Do not add a virtual function there either, since live objects
  // keep their old vtable; use a non-virtual one.
  //
  // Code that has already run is not run again: changes to startup, device
  // creation or hook installation reach the source but show at the next launch.
  // A function already on the stack keeps its old code until it is entered again.

  // Loads the agent and registers this DLL. Once, not from DllMain.
  void start();

  // Asks for modified files to be compiled. Returns at once; the game runs on
  // while it happens.
  void requestReload();

  // True once a patch is compiled and waiting to be applied.
  bool patchReady();

  // Applies the waiting patch and returns when it is in. The caller has drained
  // every thread that runs our code.
  void applyPatch();

}
