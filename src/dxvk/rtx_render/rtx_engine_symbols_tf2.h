/*
* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
*
* Permission is hereby granted, free of charge, to any person obtaining a
* copy of this software and associated documentation files (the "Software"),
* to deal in the Software without restriction, including without limitation
* the rights to use, copy, modify, merge, publish, distribute, sublicense,
* and/or sell copies of the Software, and to permit persons to whom the
* Software is furnished to do so, subject to the following conditions:
*
* The above copyright notice and this permission notice shall be included in
* all copies or substantial portions of the Software.
*
* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
* IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
* FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL
* THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
* LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
* FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
* DEALINGS IN THE SOFTWARE.
*/
#pragma once

// ============================================================================
// NV-DXVK [EngineSymbols] -- the Titanfall 2 symbol table.
//
// THIS FILE IS THE ONLY PLACE ALLOWED TO NAME A LOCATION IN A GAME MODULE.
// Everything else asks for a symbol by name. scripts-common/check_engine_rvas.py
// enforces that in CI.
//
// Each entry says HOW a thing is found on whatever build is actually running,
// never WHERE it lives on one particular build. In order of preference:
//
//   StringEnclosingFunction / StringAnchoredFunction
//       Anchored on a string literal. Strongest option available for code:
//       compiler output churns between builds (registers reallocated,
//       instructions reordered, inlining flipped), string literals do not.
//
//   Function / CodeSite / CallTarget / RipRelativeData
//       Masked byte signature. Exactly one match in .text or nothing.
//
//   pattern == nullptr
//       "Not re-established on this build." Resolves to 0, the dependent
//       feature disables itself and logs once. This is a DELIBERATE, VALID
//       state -- not a TODO to be papered over with an old RVA.
//
// -----------------------------------------------------------------------
// Why so many entries are currently unregistered
// -----------------------------------------------------------------------
// The RVAs these sites used to carry were reverse-engineered from a different
// compilation of client.dll than the one that ships with v2.0.11.0. Read back
// against the installed binary, every one of them lands mid-instruction:
//
//   site         old RVA      first bytes on v2.0.11.0    meaning
//   ---------------------------------------------------------------------
//   render list  0x1A8278     C1 E8 06 ...                shr eax, 6
//   gate call A  0x36E352     EC 30 49 ...                mid-instruction
//   gate call B  0x36E83E     01 00 4C ...                mid-instruction
//   gate call C  0x36E9CB     08 00 00 ...                mid-instruction
//   LodV10       0x26B21A     44 24 30 ...                mid-instruction
//   V9Probe      0x1A8657     48 C1 E8 06 ...             shr rax, 6
//   SetupBones   0xFE780      2B E0 83 ...                mid-instruction
//
// So these features were ALREADY dead: each one byte-checks its target and
// bails. Routing them through the resolver costs no working behaviour, makes
// the "off" state explicit and logged instead of silent, and removes the stale
// literals. When a site's identity is re-established on a build, fill in its
// signature here and it comes back everywhere at once.
//
// A signature is only worth registering when it is specific enough to be
// unambiguous. A thin one (say `33 D2 F6 46 24 0C` -- xor edx,edx; test) is
// NOT registered on purpose: the resolver fails safe on zero or multiple
// matches, but it cannot detect a single COINCIDENTAL match, and planting a
// mid-function detour on one would reproduce the original crash exactly.
// ============================================================================

#include "rtx_engine_symbols.h"

namespace dxvk {
  namespace tf2sym {

    using EngineSymbols::SymbolDesc;
    using EngineSymbols::SymbolKind;

    // ------------------------------------------------------------------
    // RESOLVED -- string-anchored, build-independent.
    // ------------------------------------------------------------------

    // C_BaseAnimating::SetupBones: the one function that fills the bone cache
    // (this+4472, count at +4496). The literal "SetupBonesOnBaseAnimating" is NOT
    // in it but in the pass that poses all entities at once by calling it; anchored
    // there, the hook refused the entry bytes and was never installed on the
    // shipped build (found 2026-12-24). Frame sizes are wildcarded; one match.
    inline const SymbolDesc kSetupBonesEntry {
      /* name         */ "client.C_BaseAnimating::SetupBones.entry",
      /* moduleName   */ "client.dll",
      /* pattern      */ "44 89 44 24 18 48 89 54 24 10 55 53 56 48 8D AC 24 ?? ?? ?? ??"
                         " B8 ?? ?? ?? ?? E8 ?? ?? ?? ?? 48 2B E0 83 B9 ?? ?? ?? ?? FF",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::Function,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // engine.dll's R_DrawWorldMeshes. Remix trampolines its entry to capture
    // the authoritative view-setup struct (rcx), which is what drives the Main
    // camera when RtxOptions::useEngineHookMainCamera is on.
    //
    // It uses the literal "R_DrawWorldMeshes" internally as a profiling scope
    // name, referenced from exactly one place, so we walk back from that
    // reference to the enclosing function entry.
    //
    // This is a load-bearing repair, not a safety change. The old hardcoded
    // RVA 0xB7DD0 is +0xE0 INSIDE sub_1800B7CF0 on the shipped build, so the
    // trampoline's 7-byte prologue check failed, the hook never installed,
    // g_engineMainW2v was never written, and Main had no camera source at all.
    // The real entry is 0xB7F80 and does begin with the expected
    // 48 8B C4 44 89 40 18.
    //
    // Note this function is SPLIT into chained .pdata chunks -- its first
    // chunk is 0x18 bytes and the literal sits in a later one -- which is why
    // the resolver follows UNW_FLAG_CHAININFO rather than trusting the
    // containing chunk's BeginAddress.
    inline const SymbolDesc kRDrawWorldMeshes {
      /* name         */ "engine.R_DrawWorldMeshes",
      /* moduleName   */ "engine.dll",
      /* pattern      */ nullptr,
      /* anchorString */ "R_DrawWorldMeshes",
      /* kind         */ SymbolKind::StringEnclosingFunction,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0x400,
      /* searchAfter  */ 0,
    };

    // ------------------------------------------------------------------
    // UNREGISTERED -- identity not re-established on the shipped build.
    // Each resolves to 0; its feature disables itself and logs once.
    // ------------------------------------------------------------------

    inline const SymbolDesc kPropCullSite {
      "engine.PropCull.target", "engine.dll", nullptr, nullptr,
      SymbolKind::Function, 0, 0, 0, 0, 0 };

    inline const SymbolDesc kVisibilityCounter {
      "engine.VisibilityCounter", "engine.dll", nullptr, nullptr,
      SymbolKind::RipRelativeData, 0, 0, 0, 0, 0 };

    inline const SymbolDesc kBucketSourceTable {
      "engine.BucketSourceTable", "engine.dll", nullptr, nullptr,
      SymbolKind::RipRelativeData, 0, 0, 0, 0, 0 };

    // engine.dll vertex-budget immediate (the 3.1M-vert cap raised to
    // 0x7FFFFFFF). Old RVA 0xB7100; the site verifies the immediate reads
    // 0x00300000 before writing, and on the shipped build it does not.
    inline const SymbolDesc kVertexBudgetCap {
      "engine.VertexBudgetImmediate", "engine.dll", nullptr, nullptr,
      SymbolKind::CodeSite, 0, 0, 0, 0, 0 };

    // engine.dll byte patches, both byte-verified before writing and both
    // stale on the shipped build (old RVAs 0x730DA, 0x1B32DF).
    inline const SymbolDesc kEntityMaskGate {
      "engine.EntityMaskGate.jz", "engine.dll", nullptr, nullptr,
      SymbolKind::CodeSite, 0, 0, 0, 0, 0 };
    inline const SymbolDesc kDispatchEntryE {
      "engine.DispatchEntryE.load", "engine.dll", nullptr, nullptr,
      SymbolKind::CodeSite, 0, 0, 0, 0, 0 };

    // ------------------------------------------------------------------
    // [ViewModelFx] The first-person weapon model and the effects on it (d3d11_rtx.cpp).
    // C_BaseViewModel::OnDataChanged (0x10F5F0). When the model is not the one of its last call, it
    // removes every effect on it. Its operands give all the offsets the hook needs.
    inline const SymbolDesc kViewModelDataChanged {
      "client.ViewModel.OnDataChanged", "client.dll",
      "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57 48 83 EC 20 48 8B D9 48 83 C1 ?? 8B FA"
      " E8 ?? ?? ?? ?? 8B F0 3B 83 ?? ?? ?? ?? 74 ?? 44 8B 83 ?? ?? ?? ?? 41 83 F8 FF 74 ??"
      " 41 0F B7 C8 81 F9 00 40 00 00 7D ?? 48 8B 05 ?? ?? ?? ?? 48 C1 E1 05 41 C1 E8 10"
      " 44 39 44 01 10 75 ?? 48 8B 44 01 08 48 85 C0 74 ?? 80 B8 ?? ?? ?? ?? 00 74 ??"
      " 48 8D 8B ?? ?? ?? ?? 33 D2 E8 ?? ?? ?? ?? 89 B3",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    // Bytes into it: operand or call.
    inline constexpr uint32_t kViewModelToEntity     = 0x1A;  // int8
    inline constexpr uint32_t kViewModelIndexCall    = 0x1D;  // call: model index of an entity
    inline constexpr uint32_t kViewModelLastIndex    = 0x26;
    inline constexpr uint32_t kViewModelWeapon       = 0x2F;
    inline constexpr uint32_t kViewModelEntityTable  = 0x48;  // rip-relative
    inline constexpr uint32_t kViewModelClearsFlag   = 0x67;  // in the weapon
    inline constexpr uint32_t kViewModelEffects      = 0x71;
    inline constexpr uint32_t kViewModelRemoveCall   = 0x77;  // call: kEffectsRemove

    // C_BaseViewModel::OnNewModel (0x10F770): called for every change of its model.
    inline const SymbolDesc kViewModelNewModel {
      "client.ViewModel.OnNewModel", "client.dll",
      "40 53 48 83 EC 30 8B 81 ?? ?? ?? ?? 48 89 6C 24 40 48 89 74 24 48 48 89 7C 24 50"
      " 4C 89 74 24 28 48 8B D9 4C 89 7C 24 20 83 F8 FF 74 ?? 0F B7 C8 81 F9 00 40 00 00 7D",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };

    // Removes one effect, or all for null, from an entity's list (0x27DA20). The pattern also pins
    // that list: entries at +0x10, their number at +0x28, 0x28 bytes each with the effect at +0x20.
    inline const SymbolDesc kEffectsRemove {
      "client.Effects.Remove", "client.dll",
      "40 53 48 83 EC 30 48 8B DA 48 85 D2 74 ?? 4C 63 49 28 33 D2 44 8B C2 4D 85 C9 0F 8E ?? ?? ?? ??"
      " 48 8B 41 10 48 83 C1 10 48 83 C0 20 0F 1F 40 00 48 39 18 74 ?? 49 FF C0 FF C2 48 83 C0 28",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };

    // [ChargeStart] Starts the charge of a weapon, such as the Titan's shield (0x5A2190): runs the script's
    // OnWeaponChargeBegin, sets the state and notes in the weapon that the script ran.
    inline const SymbolDesc kChargeStart {
      "client.Weapon.ChargeStart", "client.dll",
      "40 53 48 83 EC 20 48 8B D9 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 ?? 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ??"
      " 84 C0 74 ?? 80 BB ?? ?? ?? ?? 00 74 ?? 48 8B CB E8 ?? ?? ?? ?? 48 8B CB E8 ?? ?? ?? ?? 84 C0 0F 84 ?? ?? ?? ??"
      " 48 89 74 24 30 33 F6 48 89 7C 24 38 40 38 B3 ?? ?? ?? ?? 75 ?? 89 B3 ?? ?? ?? ?? 48 8B CB E8 ?? ?? ?? ??"
      " 83 BB ?? ?? ?? ?? 05",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    // Bytes into it: operand or call.
    inline constexpr uint32_t kChargeStartPrediction = 0x0C;  // rip-relative
    inline constexpr uint32_t kChargeStartPredicting = 0x10;  // call
    inline constexpr uint32_t kChargeStartFirstTime  = 0x20;  // call
    inline constexpr uint32_t kChargeStartRan        = 0x2B;  // in the weapon: the script ran
    inline constexpr uint32_t kChargeStartScript     = 0x3D;  // call
    inline constexpr uint32_t kChargeStartState      = 0x6F;  // in the weapon: 5 = charging

    // Cbuf_AddText(player, text, source): appends to a player's console commands, under the buffers' lock.
    inline const SymbolDesc kCbufAddText {
      "engine.Cbuf_AddText", "engine.dll",
      "48 89 5C 24 08 48 89 74 24 10 57 48 83 EC 20 48 63 D9 48 8D 0D ?? ?? ?? ?? 41 8B F8 48 8B F2 FF 15 ?? ?? ?? ??"
      " 48 8D 05 ?? ?? ?? ?? 48 8B CB 44 8B C7 48 8B D6 48 69 C9",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };

    // What a weapon does for each command of its player (0x59D1E0). The first 20 bytes are whole instructions.
    inline const SymbolDesc kWeaponPostFrame {
      "client.Weapon.PostFrame", "client.dll",
      "40 53 41 54 41 57 48 83 EC 60 45 33 FF 83 B9 ?? ?? ?? ?? 0C 0F 29 74 24 40 48 8B D9 75",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };

    // [ShieldFx] TEMPORARY, log only: the way from the weapon script to an effect. Each pattern starts at the
    // entry and pins whole instructions for the bytes that the detour moves.
    inline const SymbolDesc kShieldChargeBegin {   // 0x5A2380, runs the script's OnWeaponChargeBegin
      "client.Shield.ChargeBegin", "client.dll",
      "40 53 48 83 EC 70 48 83 B9 ?? ?? ?? ?? 00 48 8B D9 75 ?? B0 01 48 83 C4 70 5B C3",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    inline const SymbolDesc kShieldChargeEnd {     // 0x5A2740, runs OnWeaponChargeEnd
      "client.Shield.ChargeEnd", "client.dll",
      "40 53 48 83 EC 60 48 83 B9 ?? ?? ?? ?? 00 48 8B D9 74 ?? 8B 0D ?? ?? ?? ?? 83 F9 FF 74 ?? 48 8B 15 ?? ?? ?? ??"
      " 45 33 C0 E8 ?? ?? ?? ?? 8B C8 FF 15 ?? ?? ?? ?? 48 8B CB E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 33 D2 C6 44 24 ?? ??"
      " 48 89 54 24 ?? 44 8D 4A ?? 48 89 54 24 ?? 48 8B 93 ?? ?? ?? ?? 4C 8D 44 24 ?? C7 44 24 ?? ?? ?? ?? ??"
      " 48 89 44 24 ?? E8 ?? ?? ?? ?? 48 83 C4 60 5B C3 CC CC CC 48 89 5C 24",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    inline const SymbolDesc kShieldPlay {          // 0x589B10, the script's PlayWeaponEffect
      "client.Shield.Play", "client.dll",
      "48 89 5C 24 08 4C 89 4C 24 20 4C 89 44 24 18 48 89 54 24 10 55 56 57 41 54 41 55 41 56 41 57 48 81 EC F0 08 00 00",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    inline const SymbolDesc kShieldPlayAt {        // 0x58A3A0, the same once the attachment points are known
      "client.Shield.PlayAt", "client.dll",
      "44 89 4C 24 20 55 56 57 41 54 41 56 48 8D 6C 24 ?? 48 81 EC",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };
    inline const SymbolDesc kShieldMake {          // 0x127A50, makes the effect
      "client.Shield.Make", "client.dll",
      "48 8B C4 48 89 58 20 55 57 41 57 48 8B EC 48 83 EC 70 45 33 FF",
      nullptr, SymbolKind::Function, 0, 0, 0, 0, 0 };

    // Where SetWeaponModel asks "in prediction, and is this the first time?" (0xD3428).
    inline const SymbolDesc kPredictionAsk {
      "client.Prediction.Ask", "client.dll",
      "48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 ?? 48 8B 0D ?? ?? ?? ?? E8 ?? ?? ?? ?? 84 C0 74 ??"
      " 33 D2 48 8B CF E8 ?? ?? ?? ?? 48 85 F6 74 ?? 8B 46 08 89 87",
      nullptr, SymbolKind::CodeSite, 0, 0, 0, 0, 0 };
    inline constexpr uint32_t kPredictionObject        = 3;     // rip-relative
    inline constexpr uint32_t kPredictionActiveCall    = 7;
    inline constexpr uint32_t kPredictionFirstTimeCall = 0x17;

    // ------------------------------------------------------------------
    // [Join] QUEUED-DRAW HOOK in materialsystem_dx11.dll. REGISTERED 2026-09-06.
    //
    // These replace eight hardcoded `matsys + 0xRVA` literals. Read back
    // against the shipped v2.0.11.0 materialsystem_dx11.dll, the whole cluster
    // had moved by exactly +0xF0:
    //
    //   dispatcher   0x87F80 -> 0x88070
    //   allocator    0x87960 -> 0x87A50
    //   wrap sentry  0x872D0 -> 0x873C0
    //
    // AND THE DATA GLOBALS MOVED BY A DIFFERENT DELTA, +0x1040, because they
    // live in another section:
    //
    //   descriptor   0x1BBA040 -> 0x1BBB080
    //   readCursor   0x1BBA054 -> 0x1BBB094
    //
    // That difference is the whole argument for sec 2's "derive second
    // addresses out of the instruction stream". A single code delta applied to
    // the data addresses would have produced two plausible-looking pointers
    // into the wrong place, and the hook writes through them. So the two
    // globals below are decoded from the rip-relative operands of the very
    // instructions the dispatcher signature already verified, and cannot
    // disagree with the code they belong to.
    // ------------------------------------------------------------------

    // The queue dispatcher. Signature spans the load plus the whole 24-byte
    // body the installer memcmp()s, with only the three rip displacements
    // wildcarded -- unique in .text. Everything else the installer needs
    // (body/word/patch/resume) is a fixed offset INSIDE these verified bytes.
    inline const SymbolDesc kQueuedDrawDispatcher {
      /* name         */ "matsys.QueuedDraw.dispatcher",
      /* moduleName   */ "materialsystem_dx11.dll",
      /* pattern      */ "48 8B 05 ?? ?? ?? ?? 8B CA 83 C2 08 48 8B 3C 01"
                         " 48 8D 0D ?? ?? ?? ?? 89 15 ?? ?? ?? ?? FF D7",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::CodeSite,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // qword_181BBA040 -> the drained-queue descriptor, from `lea rcx, [rip+d]`
    // at dispatcher+0x10. Chained, so `48 8D 0D` only has to be unique inside
    // the dispatcher rather than across 1.8 MB of .text.
    inline const SymbolDesc kQueuedDrawDescriptor {
      /* name         */ "matsys.QueuedDraw.descriptor",
      /* moduleName   */ "materialsystem_dx11.dll",
      /* pattern      */ "48 8D 0D",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::RipRelativeData,
      /* addend       */ 0,
      /* dispOffset   */ 3,
      /* instrLength  */ 7,
      /* searchBefore */ 0,
      /* searchAfter  */ 0x20,
      /* base         */ &kQueuedDrawDispatcher,
    };

    // dword_181BBA054 -> the read cursor, from `mov [rip+d], edx` at
    // dispatcher+0x17. `FF D7` is carried along so the pattern clears the
    // chained specificity floor on concrete bytes rather than on length.
    inline const SymbolDesc kQueuedDrawReadCursor {
      /* name         */ "matsys.QueuedDraw.readCursor",
      /* moduleName   */ "materialsystem_dx11.dll",
      /* pattern      */ "89 15 ?? ?? ?? ?? FF D7",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::RipRelativeData,
      /* addend       */ 0,
      /* dispOffset   */ 2,
      /* instrLength  */ 6,
      /* searchBefore */ 0,
      /* searchAfter  */ 0x20,
      /* base         */ &kQueuedDrawDispatcher,
    };

    // The queue-record allocator. Its prologue is a stock MSVC register save
    // that occurs 442 times in this module, and is still ambiguous at 24 bytes
    // (27 hits). Uniqueness only arrives past it, at the counter load plus the
    // gs:[0x58] TLS access -- so the signature runs to 36 bytes and wildcards
    // the one displacement in it. THIS IS WHY THE 5-BYTE `48 89 5C 24 08` THE
    // INSTALLER VERIFIES IS NOT A LOCATOR: it is a check, not an identity.
    inline const SymbolDesc kQueuedDrawAlloc {
      /* name         */ "matsys.QueuedDraw.allocator",
      /* moduleName   */ "materialsystem_dx11.dll",
      /* pattern      */ "48 89 5C 24 08 48 89 6C 24 10 48 89 74 24 18 57"
                         " 41 56 41 57 48 83 EC 20 44 8B 0D ?? ?? ?? ??"
                         " 65 48 8B 04 25",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::CodeSite,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // The ring's wrap sentinel -- a 14-byte leaf, unique at its first 8 bytes,
    // taken whole so the signature ends on its own `retn`. CodeSite rather
    // than Function because a leaf this size carries no .pdata entry, and its
    // address is only ever compared, never called.
    inline const SymbolDesc kQueuedDrawWrapSentinel {
      /* name         */ "matsys.QueuedDraw.wrapSentinel",
      /* moduleName   */ "materialsystem_dx11.dll",
      /* pattern      */ "8B 51 14 48 8B 41 08 8B 14 02 89 51 14 C3",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::CodeSite,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // ------------------------------------------------------------------
    // NV-DXVK [WorldBatch] SECOND PRODUCER -- the depth-only world mesh pass.
    //
    // WHY THIS IS NOT A FOURTH CASE, which is what the handoff expected it to
    // be. [Join.who] bills 14% of dispatched records to engine.dll+0xb81e7, and
    // that site is this function's own queue-alloc call: sub_1800B81B0 defers
    // ITSELF, writing a 24-byte record { fn=sub_1800B81B0, a1, a2 } that the
    // render thread later re-invokes with the defer test false. So the 14% is
    // not a producer of many objects, it is one PASS -- and the pass turns out
    // to have exactly the shape the surface batch had:
    //
    //   walk a visibility BITMASK at a1+344200, one bit per world mesh
    //   -> 24-byte entry at *(qword_1807CB410+104) + 24*bitIndex
    //   -> uint16 at entry+14 = an INDEX into the persistent mesh table
    //      at *(qword_1807CB410+168)
    //
    // An index into a persistent table is the property that made the surface
    // set nameable, so the same key works here, and the set is available at the
    // function's own ENTRY -- the bitmask IS the set. That is why this is one
    // entry detour and not a hook in the inner loop.
    //
    // ANCHOR. The literal is passed to the profile-scope call at +0x106 and has
    // exactly ONE reference in the module, so findStringRefs' agreement rule is
    // satisfied by a single site with nothing to contradict it. 0x400 covers
    // the +0x106 walk-back with room to spare.
    inline const SymbolDesc kDepthOnlyWorldMeshes {
      /* name         */ "engine.DrawWorldMeshesDepthOnly",
      /* moduleName   */ "engine.dll",
      /* pattern      */ nullptr,
      /* anchorString */ "DrawWorldMeshesDepthOnly",
      /* kind         */ SymbolKind::StringEnclosingFunction,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0x400,
      /* searchAfter  */ 0,
    };

    // THE WORLD RENDER DATA the bitmask is sized against. Only one field is
    // wanted -- the dword at +8, the total world mesh count -- because the
    // detour has to know how many bitmask words to hash and the count is the
    // only thing that says.
    //
    // CHAINED, AND THE PATTERN IS DELIBERATELY LONGER THAN THE LOAD. A bare
    // `48 8B 05` is hopeless even inside one function; what makes this unique
    // is welding it to the round-up-to-qwords idiom that consumes it:
    //
    //   48 8B 05 ?? ?? ?? ??   mov rax, cs:<global>
    //   48 89 B4 24 ?? ?? ?? ??  mov [rsp+..], rsi     (register save, masked)
    //   8B 70 08               mov esi, [rax+8]        <- the count
    //   83 C6 3F               add esi, 3Fh
    //   48 C1 EE 06            shr rsi, 6              <- words = (count+63)/64
    //
    // The last three instructions are what make it a bitmask sizer rather than
    // any other global load, and they are bound to THIS global by the rax
    // dependency. The displacement itself is masked -- it is what we are
    // decoding, and baking it would be the stale-literal defect the queue
    // hook's verification arrays already demonstrated.
    //
    // searchBefore == 0 means "start AT the base symbol"; the load sits at
    // +0xC7, well inside the 0x4B1-byte body.
    inline const SymbolDesc kDepthOnlyWorldData {
      /* name         */ "engine.DrawWorldMeshesDepthOnly.worldData",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "48 8B 05 ?? ?? ?? ?? 48 89 B4 24 ?? ?? ?? ?? 8B 70 08 83 C6 3F 48 C1 EE 06",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::RipRelativeData,
      /* addend       */ 0,
      /* dispOffset   */ 3,
      /* instrLength  */ 7,
      /* searchBefore */ 0,
      /* searchAfter  */ 0x4C0,
      /* base         */ &kDepthOnlyWorldMeshes,
    };

    // THE WORLD'S VERTEX BUFFERS: a table of { format, vertex count, stride, id, ID3D11Buffer* }, 24 bytes each, by the
    // vertex type of a world material. Read out of the code that binds them, in WorldMeshListPass:
    //   lea r8, [rip+table] ; mov [rsp+38h], rdi ; movzx esi, word [r14-2] ; shl rsi, 5 ; add rsi, [rip+materials]
    // Not chained to that function: its entry is detoured. The bytes occur once in the module (2026-12-26).
    inline const SymbolDesc kWorldVertexBuffers {
      /* name         */ "engine.WorldVertexBuffers",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "4C 8D 05 ?? ?? ?? ?? 48 89 7C 24 38 90 41 0F B7 76 FE 48 C1 E6 05 48 03 35",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::RipRelativeData,
      /* addend       */ 0,
      /* dispOffset   */ 3,
      /* instrLength  */ 7,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // THE LEVEL'S MOVING PARTS (doors, lifts, ships): what IVRenderView::DrawBrushModel calls, with
    // (entity, its proxy, model, origin, angles, flags). It is the reader of r_drawbrushmodels.
    inline const SymbolDesc kDrawBrushModel {
      /* name         */ "engine.DrawBrushModel",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "48 89 5C 24 10 48 89 6C 24 18 56 48 83 EC 60 48 8B 05 ?? ?? ?? ?? 49 8B D8 48 8B F2 "
                         "83 78 5C 00 48 8B E9 0F 84 ?? ?? ?? ?? 48 8B 8C 24 90 00 00 00 4C 8D 44 24 30 49 8B D1 "
                         "48 89 7C 24 70 E8",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::Function,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // THE MOVING PARTS DRAWN FROM A LIST: (self, context, how many, list). An entry is 0x28 bytes, +0 its 3x4 matrix, +8 its
    // model. Called through a jump of its own in the interface. The bytes occur once in the module (2026-12-28).
    inline const SymbolDesc kDrawBrushModelList {
      /* name         */ "engine.DrawBrushModelList",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "4C 89 4C 24 20 44 89 44 24 18 48 89 4C 24 08 55 53 56 57 41 54 41 55 41 56 41 57 48 83 EC 78 "
                         "48 8D 6C 24 40 48 8B 02 4C 8B FA 33 D2 49 8B CF 49 8B F9 49 63 F0 C7 45 18 00 00 80 3F",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::Function,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // The call in it that makes a 3x4 matrix of (angles, origin, out).
    inline const SymbolDesc kAngleMatrix {
      /* name         */ "engine.AngleMatrix",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "E8 ?? ?? ?? ?? 48 8B 0D ?? ?? ?? ?? 48 8B 01 FF 90 B8 03 00 00 48 8D 54 24 30 48 8D 4C 24 20 "
                         "4C 8B C8 4C 8B C5 48 8B F8 E8",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::CallTarget,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // HOW MUCH NEARER THE ENGINE MEASURES ITS STATIC PROPS WHILE THE PLAYER ZOOMS IN: read by the prop gather
    // (GatherVisibleStaticProps) off the material system, whose global this is:
    //   mov rcx, [rip+materials] ; ... ; mov rax, [rcx] ; ... ; call [rax+158h] ; ... ; maxss xmm13, [rax+28h]
    // The slot and the offset stand in the pattern, so it only matches while both hold. Between them are the sites the
    // CullOff table patches, left open. The bytes occur once in the module (2026-12-26).
    inline const SymbolDesc kPropViewScale {
      /* name         */ "engine.PropViewScale",
      /* moduleName   */ "engine.dll",
      /* pattern      */ "48 8B 0D ?? ?? ?? ?? 44 0F 29 90 ?? ?? ?? ?? 44 0F 29 98 ?? ?? ?? ?? 44 0F 29 A0 ?? ?? ?? ?? "
                         "F3 44 0F 10 15 ?? ?? ?? ?? 44 0F 29 A8 ?? ?? ?? ?? 44 0F 29 B0 ?? ?? ?? ?? 44 0F 29 B8 ?? ?? ?? ?? "
                         "48 8B 05 ?? ?? ?? ?? F3 44 0F 10 58 ?? 48 8B 01 "
                         "?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? "
                         "?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? "
                         "FF 90 58 01 00 00 "
                         "?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? "
                         "?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? ?? "
                         "F3 44 0F 5F 68 28",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::RipRelativeData,
      /* addend       */ 0,
      /* dispOffset   */ 3,
      /* instrLength  */ 7,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };
    inline constexpr uint32_t kPropViewScaleSlot   = 0x158 / 8;
    inline constexpr uint32_t kPropViewScaleOffset = 0x28;

    // A moving part of a level (a ship) as the client has it: where its place stands, 3x4 by rows. Read in memory 2026-12-27
    // for 9 ships of sp_s2s. Only used where it gives a prop of that ship the very place the engine has for it.
    inline constexpr uint32_t kMoverPlaceOffset = 0x7F8;

    // The model renderer's settings for the next model (kStudioDrawModelExecute's first argument): 104 bytes at +8, which it
    // copies along with the call. In them at +0x38 the colour and opacity the game gives that one model. Read 2026-12-28.
    inline constexpr uint32_t kStudioSettingsOffset = 0x8;
    inline constexpr uint32_t kStudioColourInSettings = 0x38;

    inline const SymbolDesc kStudioDrawModelExecute {
      /* name         */ "studiorender.DrawModelExecute",
      /* moduleName   */ "studiorender.dll",
      /* pattern      */ "48 89 6C 24 10 48 89 74 24 18 57 41 56 41 57 48 81 EC ?? ?? ?? ?? "
                         "33 ED 4D 8B F9 49 8B F0 48 8B FA 4C 8B F1 48 85 D2 74 03 48 89 2A "
                         "49 39 28 0F 84 ?? ?? ?? ?? 49 8B 40 08 48 85 C0 0F 84 ?? ?? ?? ?? "
                         "39 68 04 0F 84 ?? ?? ?? ?? 48 39 68 08 0F 84 ?? ?? ?? ?? "
                         "48 8B 0D ?? ?? ?? ?? 48 89 9C 24 ?? ?? ?? ?? 48 8B 01 FF 90 B8 03 00 00",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::Function,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // THE MODEL-ARRAY ENQUEUE -- studiorender.dll sub_180013F30, the producer
    // [Join.who] bills 10% of the frame to as studiorender.dll+0x13f74.
    //
    // WHY THE ENQUEUE AND NOT THE TWO ENTRIES THAT CALL IT. The array path has
    // TWO entry points, sub_180015A60 and sub_180015C00, and they are byte-for-
    // byte identical clones -- same prologue, same queue-mode test, same
    // register allocation, differing only in rip-relative displacements and the
    // rel32 of the worker they pass. No masked signature can separate them, and
    // EngineSymbols correctly refuses a 2-match resolve, so anchoring either one
    // resolves to nothing. Their shared enqueue is a single function, is where
    // +0x13f74 actually lives (0x13F30 + 0x44 is the queue-alloc call's return
    // address), and covers both clones with one hook.
    //
    // ARGS AT ENTRY: rcx = the worker to replay, rdx = the render-info pointer,
    // r8 = the context transform block, r9d = COUNT, and the copied 32-byte
    // instance array as stack argument 5. Both count and array are therefore in
    // hand at the entry, which is what the key needs.
    //
    // DISCRIMINATOR: `mov edx, 90h` -- the 144-byte record size -- welded to
    // `mov r8d, 7` and the queue-alloc call. sub_180013D10, the OTHER enqueue,
    // queues a different size, so this cannot match it.
    inline const SymbolDesc kStudioArrayEnqueue {
      /* name         */ "studiorender.ModelArrayEnqueue",
      /* moduleName   */ "studiorender.dll",
      /* pattern      */ "48 89 5C 24 08 48 89 74 24 10 48 89 7C 24 18 55 41 56 41 57 "
                         "48 8D 6C 24 D1 48 81 EC ?? ?? ?? ?? 48 8B D9 49 8B F0 48 8B FA "
                         "48 8D 0D ?? ?? ?? ?? BA 90 00 00 00 41 B8 07 00 00 00 45 8B F9 "
                         "FF 15 ?? ?? ?? ??",
      /* anchorString */ nullptr,
      /* kind         */ SymbolKind::Function,
      /* addend       */ 0,
      /* dispOffset   */ 0,
      /* instrLength  */ 0,
      /* searchBefore */ 0,
      /* searchAfter  */ 0,
    };

    // ------------------------------------------------------------------
    // THE FRAME'S SHARED BONE BLOCK (growBoneBlock, d3d11_rtx.cpp).
    //
    // materialsystem_dx11 packs every model's bones for a frame into one buffer of
    // 8,192, and gives a model that does not fit slot 0: another model's bones.
    // `limit` is the allocator's compare. The two binds each index a table of views,
    // one per 16 bones, 512 per buffer, three buffers in rotation; the table and
    // buffer addresses are decoded from their operands. Offsets into these matches
    // are named in d3d11_rtx.cpp and lie inside the verified bytes.
    // ------------------------------------------------------------------
    inline const SymbolDesc kBoneBlockLimit {
      "matsys.boneBlock.limit", "materialsystem_dx11.dll",
      "41 81 F9 00 20 00 00 76 ?? 44 89 0D", nullptr, SymbolKind::CodeSite, 0 };
    inline const SymbolDesc kBoneBlockUpload {
      "matsys.boneBlock.upload", "materialsystem_dx11.dll",
      "49 8B 94 FF ?? ?? ?? ?? 48 89 44 24 20 41 FF 92 80 01 00 00", nullptr, SymbolKind::CodeSite, 0 };
    inline const SymbolDesc kBoneBlockBindStart {
      "matsys.boneBlock.bindStart", "materialsystem_dx11.dll",
      "49 C1 E9 04 B8 AB AA AA AA 49 81 C1 ?? ?? ?? ?? 48 8D 35 ?? ?? ?? ??"
      " 41 F7 E0 D1 EA 8D 04 52 44 2B C0 41 8B D0 48 C1 E2 09"
      " 4C 03 CA BA 1E 00 00 00 44 8D 42 E3 4E 8D 0C CE 41 FF 92 C8 00 00 00 44 8B 05 ?? ?? ?? ??"
      " 40 84 FF 48 8B 7C 24 38 B8 AB AA AA AA 74 03 41 FF C8"
      " 48 8B 0D ?? ?? ?? ?? 41 F7 E0 48 81 C6 ?? ?? ?? ?? 4C 8B 11 D1 EA 44 0F B7 CB 8D 04 52 49 C1 E9 04"
      " BA 20 00 00 00 44 2B C0 41 8B C0 44 8D 42 E1 48 C1 E0 09", nullptr, SymbolKind::CodeSite, 0 };
    inline const SymbolDesc kBoneBlockBindPalette {
      "matsys.boneBlock.bindPalette", "materialsystem_dx11.dll",
      "49 C1 E9 04 B8 AB AA AA AA 49 81 C1 ?? ?? ?? ?? 48 8D 35 ?? ?? ?? ??"
      " 41 F7 E0 D1 EA 8D 04 52 44 2B C0 41 8B D0 48 C1 E2 09"
      " 4C 03 CA BA 1E 00 00 00 44 8D 42 E3 4E 8D 0C CE 41 FF 92 C8 00 00 00 44 8B 05 ?? ?? ?? ??"
      " B8 AB AA AA AA 84 DB 74 03 41 FF C8"
      " 48 8B 0D ?? ?? ?? ?? 41 F7 E0 48 81 C6 ?? ?? ?? ?? 4C 8B 11 D1 EA 44 0F B7 CF 8D 04 52 49 C1 E9 04"
      " BA 20 00 00 00 44 2B C0 41 8B C0 44 8D 42 E1 48 C1 E0 09", nullptr, SymbolKind::CodeSite, 0 };

    // In the engine's gather of the visible props: where it leaves out one that has faded. Only its address is used.
    inline const SymbolDesc kPropFadeReject {
      "engine.cull.propFadeReject.1B2476", "engine.dll",
      "0F 2F D8 0F 87 ?? ?? ?? ?? 0F 2F DA 41 0F 28 F2", nullptr, SymbolKind::CodeSite, 3 };

    // Where the engine draws a range of the level's meshes (called by R_DrawWorldMeshes): the jump it takes when that is empty.
    inline const SymbolDesc kLevelDrawRange {
      "engine.level.drawRange.empty", "engine.dll",
      "8B 2C 86 8B 3C 9E 3B FD 0F 84 ?? ?? ?? ?? 48 8B 0D", nullptr, SymbolKind::CodeSite, 8 };

    // ------------------------------------------------------------------
    // THE ENGINE'S CULL BRANCHES, in the order of kCullOffSites (d3d11_rtx.cpp),
    // which holds the bytes and the reasoning for each. `addend` is the patched
    // instruction's offset inside the match. The name ends in the address those
    // notes use; it is a label, not a location.
    //
    // 2026-12-24: all of these were hardcoded RVAs from another client.dll, so
    // every patch failed its byte check and the game had been culling all along.
    // Same code, moved by +0x1A0 / +0xE0 (client) and +0x500 (engine).
    //
    // RESOLVE ALL OF THEM BEFORE PATCHING ANY: some patterns cover a
    // neighbouring site, which stops matching once that neighbour is patched.
    // ------------------------------------------------------------------
    inline const SymbolDesc kCullOffSymbols[] {
      // where the map says nothing can be seen from here
      { "client.cull.unseenLeaf.1A87AF", "client.dll",
        "FF 90 E8 00 00 00 85 C0 74 C5 42 F7 84 F3 ?? ?? ?? ?? 00 00 40 00", nullptr, SymbolKind::CodeSite, 8 },
      // frustum
      { "client.cull.frustumMainCall.1A883D", "client.dll",
        "EB 26 4D 8B C4 49 8B D5 48 8B CB E8 ?? ?? ?? ??", nullptr, SymbolKind::CodeSite, 11 },
      { "client.cull.frustumSimd.1A9DB4", "client.dll",
        "85 D2 0F 84 ?? ?? ?? ?? 41 8B C8 BA 01 00 00 00", nullptr, SymbolKind::CodeSite, 2 },
      { "client.cull.frustumScalar.1A9E9B", "client.dll",
        "75 C3 8B CF B8 01 00 00 00 48 D3 E0", nullptr, SymbolKind::CodeSite, 0 },
    };

  } // namespace tf2sym
} // namespace dxvk
