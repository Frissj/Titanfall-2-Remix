#pragma once

// NV-DXVK [tf2_engine_cvars]: write TF2 engine.dll ConVar values directly.
//
// Titanfall2 retail has no usable developer console, so the engine cvars
// that gate static prop visibility cannot be swept the normal way. They
// are, however, plain ConVar objects at fixed RVAs in engine.dll's .data,
// all registered with flags = 0 (no FCVAR_CHEAT, no FCVAR_DEVELOPMENTONLY),
// so writing them is just a memory store into an already-writable section.
//
// Layout verified from engine.dll's own ConVar constructor (sub_180416A40):
//   +0x18 m_pszName   +0x28 m_nFlags   +0x38 m_pParent (self for a root
//   cvar)   +0x58 m_fValue (float)   +0x5C m_nValue (int)
//
// Every write validates m_pszName against the expected string first, so a
// different engine.dll build fails closed (logs and skips) instead of
// corrupting whatever happens to live at that RVA.
namespace tf2_engine_cvars {

  // Values the caller wants written. -1 on any float means "leave that
  // engine cvar alone". Passed in rather than read from RtxOptions here so
  // this translation unit keeps zero dependency on the rtx headers — those
  // have an include-order requirement (dxvk_device.h must precede them; see
  // d3d11_rtx.cpp:531) that a small standalone file should not have to
  // satisfy just to read five floats.
  struct Overrides {
    bool  enabled                = false;
    float earlyDepthPrepass      = -1.0f;
    float earlyDepthPrepassDist  = -1.0f;
    float includeOpaques         = -1.0f;
    float includeOpaquesDist     = -1.0f;
    float drawDecalsInSortOrder  = -1.0f;
  };

  // Apply whatever rtx.conf currently asks for. Cheap and idempotent —
  // intended to be called once per engine frame so the values can be
  // swept at runtime via rtx.conf without a rebuild. Values are re-applied
  // every call because the engine resets cvars across map loads.
  void ApplyOverrides(const Overrides& overrides);

}  // namespace tf2_engine_cvars
