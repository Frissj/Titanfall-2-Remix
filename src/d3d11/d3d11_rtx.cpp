#include "d3d11_rtx.h"
#include <array>
#include <cfloat>
#include <deque>
#include <functional>
#include <queue>
#include <tuple>
#include <map>
#include <set>
#include <atomic>
#include <cstdio>
#include <cstdarg>   // NV-DXVK: perfAppend's va_list, for the clamped log builders
#include <cstdlib>   // NV-DXVK [Perf.WcCopy]: getenv/strtol for the kill switch
#include <string>

#include "d3d11_vanish_diag.h"
#include "tf2_engine_cvars.h"
#include <filesystem>
#include <set>
#include <sstream>
#include "../util/config/config.h"
#include "../util/util_env.h"
// NV-DXVK [Perf.CondWait]: cond_diag::drain for the per-thread condvar-block
// report emitted next to [Perf.Busy]. Included explicitly rather than relied
// on transitively through thread.h.
#include "../util/util_cond_diag.h"
// NV-DXVK [Perf.FmtSite]: fmt_diag::drain for the float-formatting call-site
// report emitted next to [Perf.WcCopy]. Reaches here transitively through
// util_string.h, but included explicitly like util_cond_diag.h above.
#include "../util/util_fmt_diag.h"
// NV-DXVK [Perf.Report]: most frame-thread instruments emit from this file, so
// most publish() calls live here too.
#include "../dxvk/rtx_render/rtx_perf_report.h"
#include "../dxvk/rtx_render/rtx_live_state.h"
// NV-DXVK [SubViewSkyTexDump]: AssetExporter::dumpImageToFile is called
// from DumpSubViewSkyTextures, so the complete type is needed here â€”
// dxvk_objects.h only forward-uses it through Lazy<AssetExporter>.
#include "../dxvk/rtx_render/rtx_asset_exporter.h"

#ifdef _WIN32
// RtlCaptureStackBackTrace â€” pulled in for the bone-diag stack trace below.
#  include <windows.h>
#endif
#include <chrono>
#include <fstream>
#include <mutex>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <smmintrin.h>  // NV-DXVK [WC staging]: _mm_stream_load_si128 (SSE4.1)
#include <intrin.h>     // NV-DXVK [Perf.WcCopy]: _ReturnAddress for call-site attribution
#include <tlhelp32.h>   // NV-DXVK [GapSampler]: module snapshot for RIP resolution
#include <thread>       // NV-DXVK [GapSampler]: the sampler thread

#include "../dxvk/dxvk_cs_cmd_probe.h"  // NV-DXVK [Perf.CsCmd]

// NV-DXVK [WC staging]: copy FROM write-combined (WC) mapped GPU memory into
// cached system memory. Plain memcpy reads WC with ordinary loads â€” every
// load is an uncached memory transaction, ~300 MB/s effective. movntdqa
// (streaming load) is the instruction Intel/AMD provide specifically for
// reading WC: it fills a whole 64-byte line-fill buffer per transaction and
// streams at multi-GB/s. Measured motivation: the per-draw index-snapshot
// memcpy alone was ~64 ms/frame in TF2 ([Perf.SubmitDraw] indexSnap).
// movntdqa requires 16-byte-ALIGNED source addresses, so the unaligned head
// and tail fall back to memcpy; destination alignment is irrelevant
// (_mm_storeu_si128). Only the SOURCE being WC matters â€” dst is normal heap.
// NV-DXVK [Perf.WcCopy] 2026-08-06: WHICH caller owns the WC-copy time?
//
// [GapSampler] puts 163-190 of ~1890 frame-thread samples (~10%, ~11 ms/frame)
// in memcpyFromWC's streaming loop, making it the hottest leaf in our code -
// but a leaf RIP names the callee, never the caller, and this function has a
// dozen call sites (index snapshots, bone palettes, cb staging, t31 instance
// buffers, sky snapshots). Reading the code did not settle which one dominates,
// and guessing has been wrong three times this session, so measure it.
//
// _ReturnAddress() is a single register read and this function is already
// moving bulk memory, so the accounting is free relative to what it measures.
// Direct-mapped, thread-local, no atomics on the hot path.
//
// LIMIT: if a call site gets memcpyFromWC inlined, _ReturnAddress() reports the
// enclosing function instead. The PDB shows the out-of-line body exists (that
// is the symbol the sampler names), so most sites report correctly, but treat
// the attribution as "which region", not a proof of a single line. Resolve the
// RVAs against public/bin/d3d11.pdb the usual way.
namespace {
  constexpr size_t kWcSiteEntries = 128;
  constexpr size_t kWcSiteProbe   = 4;
  struct WcSite { const void* ret = nullptr; uint64_t calls = 0; uint64_t bytes = 0; };
  thread_local WcSite t_wcSites[kWcSiteEntries] {};

  // Runtime kill switch, so this can be ruled out of a hang or a slowdown with
  // a launch-arg instead of a rebuild. Resolved at load time, NOT lazily:
  // getenv takes a CRT lock and memcpyFromWC runs on threads that hold DXVK
  // locks, so a first-use getenv here could invert lock order (see the
  // deadlock note in util_cond_diag.h - that mistake has already cost one
  // hang). Zero-initialised to false until dynamic init runs, which only ever
  // means "not counting yet".
  inline bool readWcDiagEnv() {
    const char* v = std::getenv("RTX_WCCOPY_DIAG");
    return (v == nullptr || v[0] == '\0') ? true : (std::strtol(v, nullptr, 10) != 0);
  }
  const bool g_wcDiagEnabled = readWcDiagEnv();

  // Bucketing detail that matters for the ANSWER, not just for tidiness: call
  // sites are return addresses inside one function's callers, so they cluster
  // in a narrow RVA range and hash to neighbouring slots. A plain direct-mapped
  // table would let two real sites land together and repeatedly evict each
  // other, and both would then under-report - silently corrupting the exact
  // measurement this exists to make. So: 128 slots, probe 4, and when all four
  // are taken evict the SMALLEST rather than whatever we landed on, which keeps
  // the heavy hitters (the only ones being ranked) stable.
  inline void wcNote(const void* ret, size_t len) {
    if (!g_wcDiagEnabled)
      return;
    const uintptr_t h    = reinterpret_cast<uintptr_t>(ret);
    const size_t    home = size_t((h ^ (h >> 7)) & (kWcSiteEntries - 1u));

    size_t victim    = home;
    uint64_t leastBy = ~0ull;

    for (size_t k = 0; k < kWcSiteProbe; ++k) {
      WcSite& c = t_wcSites[(home + k) & (kWcSiteEntries - 1u)];
      if (c.ret == ret) { c.calls += 1; c.bytes += len; return; }
      if (c.ret == nullptr) {
        c.ret = ret; c.calls = 1; c.bytes = len; return;
      }
      if (c.bytes < leastBy) { leastBy = c.bytes; victim = (home + k) & (kWcSiteEntries - 1u); }
    }

    WcSite& e = t_wcSites[victim];
    e.ret   = ret;
    e.calls = 1;
    e.bytes = len;
  }
}

void memcpyFromWC(void* dst, const void* src, size_t len) {
  wcNote(_ReturnAddress(), len);

  uint8_t* d = static_cast<uint8_t*>(dst);
  const uint8_t* s = static_cast<const uint8_t*>(src);

  // Unaligned head: copy bytes until src reaches 16-byte alignment.
  const size_t misalign = reinterpret_cast<uintptr_t>(s) & 15u;
  if (misalign != 0) {
    const size_t head = std::min<size_t>(16u - misalign, len);
    std::memcpy(d, s, head);
    d += head; s += head; len -= head;
  }

  // Streaming body: 64 bytes (4x movntdqa) per iteration â€” one full
  // line-fill buffer â€” then a 16-byte loop for the remainder.
  while (len >= 64) {
    const __m128i* sv = reinterpret_cast<const __m128i*>(s);
    const __m128i v0 = _mm_stream_load_si128(const_cast<__m128i*>(sv + 0));
    const __m128i v1 = _mm_stream_load_si128(const_cast<__m128i*>(sv + 1));
    const __m128i v2 = _mm_stream_load_si128(const_cast<__m128i*>(sv + 2));
    const __m128i v3 = _mm_stream_load_si128(const_cast<__m128i*>(sv + 3));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d) + 0, v0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d) + 1, v1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d) + 2, v2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d) + 3, v3);
    d += 64; s += 64; len -= 64;
  }
  while (len >= 16) {
    const __m128i v = _mm_stream_load_si128(
      const_cast<__m128i*>(reinterpret_cast<const __m128i*>(s)));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d), v);
    d += 16; s += 16; len -= 16;
  }

  // Unaligned tail.
  if (len != 0) {
    std::memcpy(d, s, len);
  }
}

// NV-DXVK [CbStage]: per-thread staged copies of mapped CONSTANT buffers.
// ExtractTransforms / the sky classifier read dozens of small fields out of
// mapped cb2/cb3 memory on EVERY draw â€” and those mappings are
// write-combined, where each scalar load is an uncached memory transaction
// (measured: [Perf.SubmitDraw] bt_extractXf ~52 ms/frame, spread across
// xt_srcFb / w2vw_cb3 / pv_validate / se2cb2). This cache stages a bound
// cbuffer into cached heap memory ONCE per content generation with a single
// streaming copy, so all subsequent field reads are ordinary cached loads.
//
// Safety: the cache key is (D3D11Buffer*, GetContentGeneration()). The
// generation is bumped on every Map(WRITE_DISCARD) â€” and DISCARD is the ONLY
// CPU write path D3D11 allows for dynamic constant buffers (11.0 has no
// NO_OVERWRITE or partial update for cbuffers), so an unchanged generation
// proves unchanged content. Do NOT use this for vertex/index/SRV buffers:
// those allow NO_OVERWRITE writes that do not bump the generation.
//
// cb2 is per-camera (one discard per frame, hundreds of draws) â†’ one staging
// copy serves the whole frame. cb3 is per-object (discards per draw) â†’ one
// 16-byte-wide streaming copy per draw replaces dozens of scattered uncached
// loads. Entries are a tiny linear-scan ring; consecutive draws bind the
// same few buffers so 8 entries cover the working set.
namespace {
  struct CbStageEntry {
    const void* buf = nullptr;   // D3D11Buffer* identity (never dereferenced on hit)
    uint64_t    gen = ~0ull;
    std::vector<uint8_t> bytes;
  };
  // NV-DXVK [Perf.CbStage] 2026-08-07: the ring is now sized at RUNTIME.
  // kCbStageEntriesMax is the storage; rtx.cbStageEntries picks how many of
  // those slots are searched and filled, so the "8 -> 32 and re-read the
  // counter" experiment is a console sweep inside ONE process rather than a
  // rebuild -- which also removes the between-run spread that has mis-sized
  // two measurements in this file already.
  //
  // Growing or shrinking the live count mid-run is safe: slots past the count
  // are simply not searched, a slot is only ever READ through a (buf, gen)
  // match, and the round-robin cursor is re-clamped before each insert.
  constexpr size_t      kCbStageEntriesMax = 32;
  std::atomic<uint32_t> g_cbStageEntries { 8 };     // refreshed once per report window
  constexpr size_t      kCbStageMaxBytes  = 64 * 1024;  // don't stage giant buffers

  // NV-DXVK [CbStage] 2026-08-08: the ring storage, factored out of
  // stagedCbBytes so the hit-only probe (stagedCbBytesIfHit below) scans the
  // SAME per-thread entries the stager fills -- a thread_local static declared
  // inside each function would be two distinct rings and the probe would never
  // hit.
  inline std::array<CbStageEntry, kCbStageEntriesMax>& cbStageRing() {
    static thread_local std::array<CbStageEntry, kCbStageEntriesMax> s_cbStage;
    return s_cbStage;
  }

  // NV-DXVK [Perf.CbStage] 2026-08-07: WHY is the hit rate ~0?
  //
  // [Perf.WcCopy] measured one frame-thread call site moving 6.31 KB on
  // essentially every call -- ~3.4 MB/frame, 91% of all write-combined reads
  // on the pole thread -- which is the shape of the whole-buffer staging copy
  // below running on EVERY call, i.e. a cache that never hits. Three mechanisms
  // fit that, they need OPPOSITE fixes, and guessing between them has already
  // cost one reverted change, so count the thing that separates them:
  //
  //   missGen HIGH -> the buffer is still resident but its generation moved
  //                   since we staged it. Map(WRITE_DISCARD) renames the slice
  //                   on ~94% of draws and DiscardSlice() bumps m_contentGen,
  //                   so the key can never repeat within a frame. The cache is
  //                   then UNFIXABLE as keyed, widening the ring does nothing,
  //                   and the fix is to stage only the bytes each consumer
  //                   actually reads. Same defect shape as the t31 buffer and
  //                   blasSizeCacheKey.
  //   missCap HIGH -> the buffer was evicted before it was asked for again.
  //                   Round-robin over 8 slots with 10+ call sites and several
  //                   distinct CBs thrashes. The fix is one constant:
  //                   rtx.cbStageEntries.
  //   missLen HIGH -> right buffer, right generation, stored copy too short.
  //                   A sizing bug, not a cache-policy question.
  //
  // dupSlots is the control on missCap: the insert path is round-robin with NO
  // dedupe, so one hot buffer can occupy several slots at once and shrink the
  // effective capacity below the nominal count. missCap high AND dupSlots high
  // means deduping the insert buys more than widening does.
  //
  // stagedMB is the other half and the one to read FIRST: if it lands near the
  // ~3.4 MB/frame that [Perf.WcCopy] bills to d3d11+0x35be35, then that address
  // IS this function -- the attribution the handoff flagged as inferred is then
  // settled by mechanism, with no symbol lookup.
  struct CbStageStat {
    uint64_t calls = 0, hits = 0;
    uint64_t missGen = 0, missCap = 0, missLen = 0;
    uint64_t bytesStaged = 0, bytesServed = 0;
    uint64_t dupSlots = 0, maxLen = 0;
  };
  thread_local CbStageStat t_cbStageStat {};

  // Per-caller split. Same table shape as wcNote (128-slot direct map, probe 4,
  // evict the smallest so the heavy hitters stay stable) and the SAME caveat:
  // if stagedCbBytes gets inlined into a call site, _ReturnAddress() names that
  // site's caller instead. Read it as "which region", not as a line number --
  // its job is to say which of the 30-odd call sites is worth narrowing, not to
  // pin a statement.
  constexpr size_t kCbSiteEntries = 64;
  constexpr size_t kCbSiteProbe   = 4;
  struct CbSite { const void* ret = nullptr; uint64_t calls = 0; uint64_t hits = 0; uint64_t staged = 0; };
  thread_local CbSite t_cbSites[kCbSiteEntries] {};

  inline void cbNote(const void* ret, size_t staged, bool hit) {
    const uintptr_t h    = reinterpret_cast<uintptr_t>(ret);
    const size_t    home = size_t((h ^ (h >> 7)) & (kCbSiteEntries - 1u));

    size_t   victim  = home;
    uint64_t leastBy = ~0ull;

    for (size_t k = 0; k < kCbSiteProbe; ++k) {
      CbSite& c = t_cbSites[(home + k) & (kCbSiteEntries - 1u)];
      if (c.ret == ret) {
        c.calls += 1; c.hits += hit ? 1u : 0u; c.staged += staged; return;
      }
      if (c.ret == nullptr) {
        c.ret = ret; c.calls = 1; c.hits = hit ? 1u : 0u; c.staged = staged; return;
      }
      if (c.staged < leastBy) { leastBy = c.staged; victim = (home + k) & (kCbSiteEntries - 1u); }
    }

    CbSite& e = t_cbSites[victim];
    e.ret = ret; e.calls = 1; e.hits = hit ? 1u : 0u; e.staged = staged;
  }
}

// Forward decl â€” memcpyFromWC is defined above this block's first use.
void memcpyFromWC(void* dst, const void* src, size_t len);

// Returns a cached-memory copy of `buffer`'s current mapped slice (and its
// length via lenOut), or nullptr when the buffer is unmapped / oversized â€”
// callers must fall back to their original direct-read path in that case.
template<typename D3D11BufferT>
static const uint8_t* stagedCbBytes(D3D11BufferT* buffer, size_t& lenOut) {
  lenOut = 0;
  if (buffer == nullptr) {
    return nullptr;
  }
  const auto mapped = buffer->GetMappedSlice();
  if (mapped.mapPtr == nullptr) {
    return nullptr;
  }
  const size_t len = std::min<size_t>(mapped.length, buffer->Desc()->ByteWidth);
  if (len == 0 || len > kCbStageMaxBytes) {
    return nullptr;
  }
  const uint64_t gen = buffer->GetContentGeneration();

  auto& s_cbStage = cbStageRing();
  static thread_local size_t s_cbStageNext = 0;

  // Live window into the fixed storage. Clamped here rather than at the store
  // so a bad rtx.cbStageEntries can never index past the array.
  size_t ways = size_t(g_cbStageEntries.load(std::memory_order_relaxed));
  if (ways == 0)                  ways = 1;
  if (ways > kCbStageEntriesMax)  ways = kCbStageEntriesMax;

  CbStageStat& st = t_cbStageStat;
  st.calls += 1;
  if (len > st.maxLen) {
    st.maxLen = len;
  }

  // Classify the miss WHILE scanning, so one pass answers both "did we have
  // this buffer at all" (capacity) and "did its content move" (generation).
  // Scanning past a same-buffer/different-generation entry is what the original
  // loop did too -- the ring is not deduped, so a later slot can still hold the
  // current generation.
  bool     sawBuf = false;
  bool     sawGen = false;
  uint32_t copies = 0;

  for (size_t i = 0; i < ways; ++i) {
    CbStageEntry& e = s_cbStage[i];
    if (e.buf != buffer) {
      continue;
    }
    sawBuf = true;
    ++copies;
    if (e.gen != gen) {
      continue;
    }
    sawGen = true;
    if (e.bytes.size() >= len) {
      st.hits += 1;
      st.bytesServed += len;
      cbNote(_ReturnAddress(), 0, true);
      lenOut = len;
      return e.bytes.data();
    }
  }

  if (copies > 1) {
    st.dupSlots += copies - 1;
  }
  if      (sawGen) st.missLen += 1;   // right content, stored copy too short
  else if (sawBuf) st.missGen += 1;   // resident, but the generation moved
  else             st.missCap += 1;   // not resident at all -- evicted or new
  st.bytesStaged += len;

  if (s_cbStageNext >= ways) {        // rtx.cbStageEntries may have shrunk
    s_cbStageNext = 0;
  }
  CbStageEntry& e = s_cbStage[s_cbStageNext];
  s_cbStageNext = (s_cbStageNext + 1) % ways;
  e.buf = buffer;
  e.gen = gen;
  if (e.bytes.size() < len) {
    e.bytes.resize(len);
  }
  memcpyFromWC(e.bytes.data(), mapped.mapPtr, len);
  cbNote(_ReturnAddress(), len, false);
  lenOut = len;
  return e.bytes.data();
}

// NV-DXVK [CbFieldMemo] 2026-08-06: (shader, cbuffer, field) memo for the
// per-draw RDEF field lookups. Introduced for the EngineSunCapture path and
// since adopted by CaptureSkyProbeCubeFromCb, which had the same raw-lookup
// defect - hence the general name.
//
// WHY. CaptureEngineSunFromCb has a once-per-frame success latch, but it arms
// ONLY after every read succeeds. Its three early-outs (!gotDir || !gotColor,
// magSq < 1e-6, colMag < 1e-3) return without arming it, and that is
// deliberate - a draw that cannot see the fields must not suppress a later
// draw that can, which is what preserves "latch even on the depth pre-pass".
// The consequence is that every draw BEFORE the first success - nearly all
// ~1200 of them, since most shaders never declare CBufCommonPerCamera - runs
// the full ~20-lookup gauntlet and fails. [GapSampler] measured 18% of the
// frame thread in exactly those lines (d3d11_rtx.cpp:35565/35567/35635), and
// FindCBField takes const std::string&, so each of those lookups
// heap-allocates a temp string and hashes two maps (see the C++20 TODO on
// D3D11CommonShader). This makes the retry ~free instead of removing it.
//
// Cannot reuse memoCamOriginLoc: its table is keyed on the shader ALONE
// because the field name is a constant of that memo. Here the name varies
// across c_sunDir, c_sunColor, c_skyColor, c_fogColorFactor,
// c_sunHighlightSize, c_maxLightingValue, c_envMapLightScale,
// c_forceExposure and c_fogParams, so the key must be the tuple.
//
// Names are keyed by literal POINTER, never by string compare - that is the
// whole point, since a string compare is what we are removing. Every call
// site passes the same literal every time so its address is stable; two
// unmerged literals with equal text simply occupy two entries, which is
// correct and only slightly less dense.
//
// WHAT IS CACHED, PRECISELY: the {slot, offset, size} LOCATION reflection
// reports for a field. That is a property of the compiled shader and fixed
// for its lifetime. NOT the value. The sun/sky/fog values are per-MAP
// constants and are still re-read from the mapped cbuffer on every capture,
// so a map change republishes new values on the next frame's capture exactly
// as before - this memo cannot freeze them.
//
// NEGATIVES ARE CACHED TOO, and that is most of the win: "this shader does
// not declare c_sunDir" is the answer for almost every draw, and it is
// currently the most expensive answer to recompute.
//
// Direct-mapped rather than the 8-way scan above: the working set here is
// (shaders in flight x ~9 fields x 2 stages), too big for a linear scan that
// runs 20 times per draw. A collision costs one re-resolve, never a wrong
// answer, because both key halves are compared on hit.
std::atomic<uint64_t> g_cbFieldMemoHits   { 0 };
std::atomic<uint64_t> g_cbFieldMemoMisses { 0 };

static constexpr size_t kCBFieldMemoEntries = 256;   // power of two

template<typename CommonShaderT>
static auto memoCBFieldLoc(const CommonShaderT* common,
                            const char* cbName,
                            const char* fieldName)
    -> decltype(common->FindCBField("", "")) {
  using LocT = decltype(common->FindCBField("", ""));
  struct Entry {
    const void* shader = nullptr;
    const char* cb     = nullptr;
    const char* field  = nullptr;
    LocT        val    {};
  };
  static thread_local Entry    s_tab[kCBFieldMemoEntries] {};
  static thread_local uint64_t s_epoch = 0;

  // Qualified: these memo helpers live at global scope (the file's first
  // `namespace dxvk` opens much further down), so the name would not resolve.
  const uint64_t epochNow = dxvk::g_shaderEpoch.load(std::memory_order_relaxed);
  if (epochNow != s_epoch) {
    for (size_t i = 0; i < kCBFieldMemoEntries; ++i)
      s_tab[i].shader = nullptr;
    s_epoch = epochNow;
  }

  const uintptr_t hs = reinterpret_cast<uintptr_t>(common)    >> 4;
  const uintptr_t hf = reinterpret_cast<uintptr_t>(fieldName) >> 2;
  Entry& e = s_tab[(hs * 0x9E3779B97F4A7C15ull ^ hf) & (kCBFieldMemoEntries - 1u)];

  if (e.shader == static_cast<const void*>(common)
   && e.cb     == cbName
   && e.field  == fieldName) {
    g_cbFieldMemoHits.fetch_add(1, std::memory_order_relaxed);
    return e.val;
  }

  g_cbFieldMemoMisses.fetch_add(1, std::memory_order_relaxed);
  LocT loc  = common->FindCBField(cbName, fieldName);
  e.shader  = common;
  e.cb      = cbName;
  e.field   = fieldName;
  e.val     = loc;
  return loc;
}

// NV-DXVK [ResSlotMemo] 2026-08-06: the FindResourceSlot twin of
// memoCBFieldLoc above. Same key shape (shader + literal name POINTER, never a
// string compare), same epoch guard, same direct-mapped table, same reason:
// FindResourceSlot takes `const std::string&`, so every call from a per-draw
// path heap-allocates a temp string and hashes the resource map.
//
// Its own table rather than a shared one with memoCBFieldLoc, because the
// value types differ (uint32_t slot vs a {slot,offset,size} location) and
// folding them would only halve the effective density of each.
//
// Same "location not value" rule applies: a resource's bind slot is a property
// of the compiled shader and fixed for its lifetime. The RESOURCE bound to that
// slot changes constantly and is still read live at every use site.
std::atomic<uint64_t> g_resSlotMemoHits   { 0 };
std::atomic<uint64_t> g_resSlotMemoMisses { 0 };

// NV-DXVK [EngineSun.why] 2026-08-06: CaptureEngineSunFromCb has NEVER
// published, in this session's log or any previous one — zero [EngineSun.
// publish] lines — while still costing 1.27 ms/frame (tc_sun_ns), because its
// once-per-frame latch arms only on success and it never succeeds. So it
// re-runs the full gauntlet on all ~1500 draws of every frame, forever, to
// produce nothing. The atmosphere has consequently never received engine sun
// data at all.
//
// Which of the seven early-outs fires has never been measured, and the
// candidates need completely different fixes: a field the shaders do not
// declare is a naming problem (rtx.atmosphere.dumpEngineSunCBFields), a null
// mapPtr is the device-local-cbuffer problem this codebase has hit repeatedly,
// and a zero magSq/colMag is a "we are reading the wrong draw" problem. One
// relaxed increment per draw on a path already costing 0.85 us/draw settles it
// in a single run instead of a guess.
enum SunWhy : uint32_t {
  kSunPublished = 0,  // reached publishEngineSunCapture
  kSunNoLoc,          // field not declared / bad slot / size < 12
  kSunNoCb,           // cb.buffer == nullptr
  kSunNoMap,          // GetMappedSlice().mapPtr == nullptr (device-local?)
  kSunRange,          // base + 12 > ByteWidth
  kSunNonFinite,      // NaN/Inf in the three floats
  kSunMagSq,          // direction is zero-length (depth/shadow pass pushes zeros)
  kSunColMag,         // colour is black
  kSunUnused,         // field declared but fxc marked it [unused] on this shader
  kSunWhyCount
};
std::atomic<uint64_t> g_sunWhy[kSunWhyCount] {};

static constexpr size_t kResSlotMemoEntries = 128;   // power of two

template<typename CommonShaderT>
static uint32_t memoResourceSlot(const CommonShaderT* common, const char* resName) {
  struct Entry {
    const void* shader = nullptr;
    const char* name   = nullptr;
    uint32_t    slot   = UINT32_MAX;
  };
  static thread_local Entry    s_tab[kResSlotMemoEntries] {};
  static thread_local uint64_t s_epoch = 0;

  // Qualified: these memo helpers live at global scope (the file's first
  // `namespace dxvk` opens much further down), so the name would not resolve.
  const uint64_t epochNow = dxvk::g_shaderEpoch.load(std::memory_order_relaxed);
  if (epochNow != s_epoch) {
    for (size_t i = 0; i < kResSlotMemoEntries; ++i)
      s_tab[i].shader = nullptr;
    s_epoch = epochNow;
  }

  const uintptr_t hs = reinterpret_cast<uintptr_t>(common)  >> 4;
  const uintptr_t hn = reinterpret_cast<uintptr_t>(resName) >> 2;
  Entry& e = s_tab[(hs * 0x9E3779B97F4A7C15ull ^ hn) & (kResSlotMemoEntries - 1u)];

  if (e.shader == static_cast<const void*>(common) && e.name == resName) {
    g_resSlotMemoHits.fetch_add(1, std::memory_order_relaxed);
    return e.slot;
  }

  g_resSlotMemoMisses.fetch_add(1, std::memory_order_relaxed);
  const uint32_t slot = common->FindResourceSlot(resName);
  e.shader = common;
  e.name   = resName;
  e.slot   = slot;
  return slot;
}

// NV-DXVK [SunLocMemo] 2026-08-06: resolve the ENTIRE sun read for a shader in
// one memo probe.
//
// The per-draw path used to call memoCBFieldLoc FOUR times (c_sunDir and
// c_sunColor, each tried on VS then PS) and then GetMappedSlice up to four
// times. But [EngineSun.zero] confirmed what the layout already implied: both
// fields live in the SAME cbuffer (CBufCommonPerCamera, dirSlot=2 colSlot=2),
// so one slot resolution and ONE mapped pointer serve both reads.
//
// This collapses that to a single 8-way probe returning both offsets plus a
// viability verdict, and lets a shader that cannot supply the sun bail before
// touching a constant buffer at all. Viability is the full test — both fields
// declared, >= 12 bytes, a legal slot, the same slot, and both marked
// D3D_SVF_USED — so a caller that gets viable==true needs no further checks
// beyond the buffer binding itself.
//
// Same epoch guard and same "location not value" rule as memoCBFieldLoc: the
// offsets are properties of the compiled shader, the VALUES are still read
// fresh from the mapped cbuffer on every capture.
struct SunFieldLocs {
  uint32_t slot      = UINT32_MAX;
  uint32_t dirOffset = 0;
  uint32_t colOffset = 0;
  bool     viable    = false;
  // Carried so the reject path can say WHY without a second, uncached
  // FindCBField — that lookup would run on the majority of draws (the
  // non-viable ones) and hand back the per-draw string-keyed cost this memo
  // exists to remove.
  bool     declared  = false;   // both fields present in RDEF, whatever their used flag
};

// DIRECT-MAPPED, 256 entries — NOT the 8-way scan used by memoModelInstSlot.
//
// NV-DXVK 2026-08-06: this was 8-way on its first version and it REGRESSED the
// sun path from 4.51 to 8.64 ms/frame. [Perf.PrepSplit] named it exactly:
// rdefMemo misses went 8,118 -> 36,046 per window while cbMemo (the 256-entry
// direct-mapped table this replaced) fell from 90,648 hits at 98.7% to nothing.
// Every miss here costs TWO string-keyed FindCBField calls, each of which
// heap-allocates a temp std::string and hashes two maps, so ~28k extra misses
// per window is ~56k extra RDEF lookups.
//
// The cause is the one memoCBFieldLoc's own comment already gives for choosing
// direct-mapped over the 8-way scan: TF2 keeps far more than eight shaders in
// flight, so an 8-entry round-robin table thrashes. The key here is the shader
// ALONE (the field names are constants of this memo), which is a smaller key
// space than memoCBFieldLoc's (shader x field) — 256 entries is ample.
//
// Counters are the cbField pair on purpose: this call replaced memoCBFieldLoc
// on the sun path, so cbMemo's hitPct stays directly comparable to the 98.7%
// baseline it used to report.
template<typename CommonShaderT>
static SunFieldLocs memoSunLocs(const CommonShaderT* common) {
  struct Entry {
    const void*  shader = nullptr;
    SunFieldLocs val    {};
  };
  static thread_local Entry    s_tab[kCBFieldMemoEntries] {};
  static thread_local uint64_t s_epoch = 0;

  if (common == nullptr) {
    return SunFieldLocs {};
  }

  const uint64_t epochNow = dxvk::g_shaderEpoch.load(std::memory_order_relaxed);
  if (epochNow != s_epoch) {
    for (size_t i = 0; i < kCBFieldMemoEntries; ++i)
      s_tab[i].shader = nullptr;
    s_epoch = epochNow;
  }

  const uintptr_t hs = reinterpret_cast<uintptr_t>(common) >> 4;
  Entry& e = s_tab[(hs * 0x9E3779B97F4A7C15ull >> 32) & (kCBFieldMemoEntries - 1u)];
  if (e.shader == static_cast<const void*>(common)) {
    g_cbFieldMemoHits.fetch_add(1, std::memory_order_relaxed);
    return e.val;
  }
  g_cbFieldMemoMisses.fetch_add(1, std::memory_order_relaxed);

  SunFieldLocs out;
  const auto dirLoc = common->FindCBField("CBufCommonPerCamera", "c_sunDir");
  const auto colLoc = common->FindCBField("CBufCommonPerCamera", "c_sunColor");
  out.declared = dirLoc.has_value() && colLoc.has_value();
  if (dirLoc.has_value() && colLoc.has_value()
      && dirLoc->size >= 12 && colLoc->size >= 12
      && dirLoc->slot == colLoc->slot
      && dirLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
      && dirLoc->used && colLoc->used) {
    out.slot      = dirLoc->slot;
    out.dirOffset = dirLoc->offset;
    out.colOffset = colLoc->offset;
    out.viable    = true;
  }

  e.shader = common;
  e.val    = out;
  return out;
}

// NV-DXVK [RdefCache]: same memo for the PS-side alpha-test lookup in
// FillMaterialData. Recovering TF2's in-shader clip() alpha test needs
// CBufUberStatic.c_alphaTestReference, and resolving it ran TWO string-keyed
// RDEF map lookups per draw (FindCBuffer + fields.find, each heap-allocating a
// temp std::string) on every draw that had not already picked up an alpha test
// from blend/stencil state â€” i.e. most draws. All of it is a pure function of
// the PS, so resolve once per shader.
struct AlphaTestRdefLoc {
  bool     valid    = false;  // field declared, used, and >= 4 bytes
  uint32_t bindSlot = UINT32_MAX;
  uint32_t offset   = 0;
  int      outcome  = 0;      // pre-computed static outcome (0/1/2), see call site
};

template<typename CommonShaderT>
static const AlphaTestRdefLoc& memoAlphaTestLoc(const CommonShaderT* common) {
  static thread_local const void* s_common = reinterpret_cast<const void*>(uintptr_t(-1));
  static thread_local AlphaTestRdefLoc s_loc {};
  if (static_cast<const void*>(common) != s_common) {
    s_common = common;
    s_loc = AlphaTestRdefLoc {};
    const auto* cbInfo = (common != nullptr) ? common->FindCBuffer("CBufUberStatic") : nullptr;
    if (cbInfo == nullptr
        || cbInfo->bindSlot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
      s_loc.outcome = 0;  // no cbInfo / bad slot
    } else {
      const auto fieldIt = cbInfo->fields.find("c_alphaTestReference");
      if (fieldIt == cbInfo->fields.end()) {
        s_loc.outcome = 1;  // field not declared
      } else if (!fieldIt->second.used || fieldIt->second.size < sizeof(float)) {
        s_loc.outcome = 2;  // declared but unused â€” would carry stale data
      } else {
        s_loc.valid    = true;
        s_loc.bindSlot = cbInfo->bindSlot;
        s_loc.offset   = fieldIt->second.offset;
      }
    }
  }
  return s_loc;
}

namespace dxvk { namespace tf2 {
  // NV-DXVK [EngineLightsCapture]: TF2's s_globalLights structured buffer
  // is DEVICE_LOCAL, so we mirror writes via the dxvk_context.cpp
  // copyBuffer/updateBuffer hooks. d3d11_rtx latches the buffer ptr the
  // first time it sees the SRV bound as s_globalLights, then the dumper
  // reads from g_lightBufferMirror.
  extern std::atomic<uintptr_t> g_lightBufferPtr;
  extern std::mutex             g_lightBufferMirrorMutex;
  extern std::vector<uint8_t>   g_lightBufferMirror;
  extern bool                   g_lightBufferMirrorPopulated;
  extern std::atomic<uint64_t>  g_lightBufferCopyWrites;
  extern std::atomic<uint64_t>  g_lightBufferUpdateWrites;
  extern std::atomic<uint64_t>  g_lightBufferTotalBytesWritten;
}}
// All bone-diag state lives in dxvk_bone_diag.h.
#include "../dxvk/dxvk_bone_diag.h"

// NV-DXVK [EngineSunCapture]: lightweight header (Vector3 + decls only).
// We deliberately do NOT include rtx_atmosphere.h here - that drags
// rtx_resources.h and the entire RT pipeline into d3d11.dll's TU,
// which broke engine init last time we tried it.
#include "../dxvk/rtx_render/rtx_engine_sun.h"

// NV-DXVK [pilot-eye-capture]: extern declarations of the atomic mirrors
// the d3d11 producer writes whenever the viewmodel-pass cb2 RDEF read
// produces a new c_cameraOrigin. Definitions live in rtx_camera_manager.cpp
// (libdxvk side) because the consumer (CameraManager::processCameraData)
// also lives there and the d3d11 â†’ dxvk link direction means dxvk can't
// pull symbols out of d3d11.
namespace dxvk { namespace tf2 {
  extern std::atomic<bool> g_engineCullingOff;
  extern std::atomic<float> g_pilotEyeX;
  extern std::atomic<float> g_pilotEyeY;
  extern std::atomic<float> g_pilotEyeZ;
  extern std::atomic<bool>  g_pilotEyeValid;
  // NV-DXVK [SkinAABB]: center-pixel VS hash published by PickRegion2
  // (rtx_context.cpp) each coverage readback; consumed by the [SkinAABB] probe
  // gate so it only fires on the skinned mesh under the crosshair. 0 = none.
  extern std::atomic<uint64_t> g_pickCenterVsHash;
  // NV-DXVK [PickDraw]: exact drawCallID of the dominant center-pick surface â€”
  // lets MangleProbe/SkinAABB flag the single sub-draw at the crosshair. 0 = none.
  extern std::atomic<uint32_t> g_pickCenterDrawId;
  // NV-DXVK [EngineCam]: d3d11 writes (EndFrame consumer); dxvk reads
  // (camera_manager per-draw suppression gate). Bumped on every successful
  // engine-derived Main camera forward; the per-draw gate suppresses
  // Main updates only when this is non-zero, so the system self-heals
  // if the trampoline never installs / never fires.
  extern std::atomic<uint32_t> g_engineHookCaptureCount;
  extern std::atomic<float> g_propFadeScale;
  // NV-DXVK [EngineCam-Skybox]: parallel to g_engineHookCaptureCount but
  // bumped from the 3D-skybox pass capture. Diagnostic-only for now.
  extern std::atomic<uint32_t> g_engineSkyHookCaptureCount;
}}

// Include dxvk_device.h before any rtx headers so that dxvk_buffer.h and
// sibling headers (included bare by rtx_utils.h) are already in the TU.
#include "../dxvk/dxvk_device.h"
// NV-DXVK [perf]: barrierstats, drained into [Perf.Barrier] in EndFrame.
#include "../dxvk/dxvk_barrier.h"

#include "d3d11_context.h"
#include "d3d11_context_imm.h"  // NV-DXVK [Phase2b]: SynchronizeCsThread — the flush-side CS drain
#include "d3d11_buffer.h"
#include "d3d11_input_layout.h"
#include "d3d11_device.h"
#include "d3d11_vs_classifier.h"
#include "d3d11_view_srv.h"
#include "d3d11_sampler.h"
#include "d3d11_depth_stencil.h"
#include "d3d11_blend.h"
#include "d3d11_rasterizer.h"

#include "../dxvk/rtx_render/rtx_context.h"
#include "../dxvk/rtx_render/rtx_options.h"
// NV-DXVK [EngineSymbols]: build-independent resolution for every reach into
// client.dll / engine.dll. rtx_engine_symbols_tf2.h is the ONLY place allowed
// to name a location in a game module; see scripts-common/check_engine_rvas.py.
#include "../dxvk/rtx_render/rtx_engine_symbols_tf2.h"
// NV-DXVK [tf2_options]: TF2-only options kept OFF the PCH. Must come after
// rtx_options.h (it needs rtx_option.h, and the rtx headers want
// dxvk_device.h first -- see the include-order note above).
#include "tf2_options.h"
// NV-DXVK [EngineLightsCapture]: RtxLegacyLight + light type enum.
#include "../dxvk/rtx_render/rtx_cb_types.h"
#include "../dxvk/rtx_render/rtx_point_instancer_system.h"
#include "../dxvk/rtx_render/rtx_materials.h"
#include "../dxvk/rtx_render/rtx_debug_view.h"
#include "../dxvk/rtx_render/rtx_camera.h"
#include "../dxvk/rtx_render/rtx_camera_manager.h"
#include "../dxvk/rtx_render/rtx_scene_manager.h"
#include "../dxvk/rtx_render/rtx_light_manager.h"
#include "../dxvk/rtx_render/rtx_bloom.h"
#include "../dxvk/rtx_render/rtx_engine_post_state.h"
#include "../dxvk/rtx_render/rtx_game_particles.h"
#include "../dxvk/rtx_render/rtx_engine_fog.h"
#include "../dxvk/rtx_render/rtx_sky_compositor.h"
#include "../dxvk/rtx_render/rtx_engine_bloom.h"
#include "../dxvk/rtx_render/rtx_uv_distortion.h"
#include "../dxvk/rtx_render/rtx_matrix_helpers.h"

#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>

// NV-DXVK: scene dumper. Writes per-instance world-space triangles to
// scene_dump.obj for offline inspection. Triggered automatically once the game
// has been rendering for >5 seconds. Currently focused on BSP-style
// (R32G32_UINT packed position + g_modelInst SRV) draws.
namespace SceneDump {
  static std::ofstream g_obj;
  static uint32_t      g_baseVtx       = 0;
  static uint32_t      g_objectsWritten = 0;
  static bool          g_done          = false;
  static std::chrono::steady_clock::time_point g_firstFrameTime;
  static bool          g_armed         = false;

  static const char* const kOutPath =
    "C:/Users/Friss/Downloads/Compressed/Titanfall-2-Digital-Deluxe-Edition-AnkerGames/Titanfall2/scene_dump.obj";

  static void armOnFirstGameplayFrame(uint32_t rawDraws) {
    if (g_done || g_armed) return;
    if (rawDraws < 50) return;  // skip menu frames
    g_firstFrameTime = std::chrono::steady_clock::now();
    g_armed = true;
  }
  static void open() {
    if (!g_obj.is_open()) {
      g_obj.open(kOutPath, std::ios::out | std::ios::trunc);
      if (g_obj.is_open()) {
        g_obj << "# Titanfall 2 BSP scene dump\n";
        dxvk::Logger::info(dxvk::str::format("[SceneDump] writing to ", kOutPath));
      } else {
        dxvk::Logger::err(dxvk::str::format("[SceneDump] FAILED to open ", kOutPath));
      }
    }
  }
  static void close() {
    if (g_obj.is_open()) {
      g_obj.close();
      g_done = true;
      dxvk::Logger::info(dxvk::str::format(
        "[SceneDump] done. ", g_objectsWritten, " objects, ", g_baseVtx, " vertices"));
    }
  }
}

namespace dxvk {

  // NV-DXVK [MatChurn]: defined in rtx_texture_manager.cpp, incremented at the
  // two FillMaterialData image-hash stamp sites in this file and read once per
  // frame by SceneManager. Declared the same way dxvk_imgui.cpp reaches
  // g_streamedTextures_budgetBytes.
  extern std::atomic<uint64_t> g_newGameImageHashStamps;

  // NV-DXVK [r8 histogram]: 256-entry frequency table indexed by the low
  // byte of `r8` (= a3, the flag word passed to R_DrawWorldMeshes). The
  // trampoline increments g_r8Histogram[r8 & 0xFF] on EVERY invocation â€”
  // unconditionally, BEFORE any of the 0x400/0x10 filter checks â€” so we
  // can see exactly which flag patterns the engine actually dispatches
  // for the current scene. Expected occupancy:
  //   bucket 0x03  : main world pass    (r8 == 0x403, low byte = 0x03)
  //   bucket 0x13  : 3D-skybox sub-view (r8 == 0x013, low byte = 0x13)
  // If 0x13 stays zero across many frames, the skybox sub-view's
  // R_DrawWorldMeshes call genuinely never fires (different code path
  // or stripped in this scene). If it's non-zero but the skybox capture
  // gate at the trampoline body still produces zero increments to
  // g_engineSkyFrame, the filter encoding is buggy.
  // Race tolerance: only the engine render thread writes (no lock
  // prefix needed); the EndFrame dumper on the d3d11 thread reads
  // without barriers. Occasional torn 32-bit reads are acceptable â€”
  // this is diagnostic-only, not a correctness path.
  volatile uint32_t g_r8Histogram[256] = { 0 };
  // NV-DXVK [Engine-derived sky/main cam origins]: published per-frame
  // by the EndFrame [EngineSky] consumer from the trampoline-captured
  // worldToView matrices. Read by SetSkyCategoryFromCb2 to override the
  // w2v-based mainGuard for sub-view draws â€” those have cb2.origin
  // matching skyCam (== these globals) but worldToView matching main
  // (because Source's 3D-skybox reuses the main view matrix with a
  // translation tweak, not a separate worldToView), so the existing
  // mainGuard rejects them and reproject never sees them. With these
  // globals + a cb2-vs-engineSkyOrigin check, we can force-tag those
  // draws as Sky regardless of what worldToView decodes to.
  // Validity bit goes to 1 after the first successful trampoline
  // capture + EndFrame consumer pass.
  volatile float    g_engineSkyCamOrigin[3]  = { 0.f, 0.f, 0.f };
  volatile float    g_engineMainCamOrigin[3] = { 0.f, 0.f, 0.f };
  volatile uint32_t g_engineSkyCamOriginValid = 0u;

  // NV-DXVK [Continuous skyCam derivation]: when the engine's sub-view
  // R_DrawWorldMeshes pass fires (trampoline captures fresh sky+main
  // cam pair from the same w2v), the relationship
  //     skyCam = skyMainAnchor + mainCam / scale
  // holds exactly (Source's sky_camera view position formula). The
  // anchor is constant per map (= sky_camera entity position in sub-
  // view world). We compute it inside the EngineSky consumer block as
  //     anchor = skyCam_fresh - mainCam_fresh / scale
  // and EMA-smooth across captures.
  //
  // The reproject math substitutes predicted_skyCam = mainCam/scale +
  // anchor into T_reproject.t = mainCam - scale * predicted_skyCam,
  // which simplifies to T_reproject.t = -scale * anchor â€” INDEPENDENT
  // of mainCam at draw time. That makes the reproject invariant to
  // skyCam staleness: when the engine fails to refresh cb2 for several
  // frames (~3 FPS scenes), T_reproject still uses the correct anchor
  // and the prop's main-world position stays locked. Previously the
  // stale g_engineSkyCamOrigin would lag behind moving mainCam â†’ T
  // would shift each frame â†’ mountains teleport when cb2 finally
  // refreshed â†’ user sees the "pause-then-large-jump-then-small-jump"
  // pattern.
  volatile float    g_engineSkyMainAnchor[3]  = { 0.f, 0.f, 0.f };
  volatile uint32_t g_engineSkyMainAnchorValid = 0u;

  // NV-DXVK [VanishDiag-A2Hook]: trampoline-captured per-frame state
  // from engine.dll!R_DrawWorldMeshes. The struct pointer (`a2`) is
  // saved into g_vanishDiagCapturedA2, and the first 8 qwords of the
  // dynamic bucket bitmask `[a2+0x54088]` are SNAPSHOTTED to
  // g_vanishDiagBitmaskSnap right at the call site â€” because by
  // EndFrame time the per-frame allocation may have been freed/reused
  // and reading [a2+0x54088] returns zeros. The trampoline does
  // `rep movsq` of 8 qwords from the live bitmask into the snapshot
  // every time R_DrawWorldMeshes is invoked. The EndFrame logger then
  // reads from the snapshot.
  volatile uint64_t g_vanishDiagCapturedA2 = 0;
  volatile uint64_t g_vanishDiagBitmaskSnap[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

  // NV-DXVK [VanishDiag-A3]: third arg of R_DrawWorldMeshes (the flag word
  // built by the caller â€” bits select per-pass filter, e.g. main vs shadow,
  // depth-only, etc.). The per-bucket filter inside R_DrawWorldMeshes builds
  // v7 from a3 bits; if a3 differs between visible and vanish frames, the
  // filter rejects different buckets even though the WorldVis bitmask is
  // identical. Captured each call; last-fire-wins.
  volatile uint32_t g_vanishDiagCapturedA3 = 0;

  // NV-DXVK [EngineCam]: trampoline-captured authoritative camera matrices
  // from engine.dll!R_DrawWorldMeshes' first arg (rcx = a1). a1 points into
  // client.dll's .data section at a view-setup struct that holds the engine's
  // ground-truth gameplay camera. Verified live in x64dbg 2026-05-16 (intro
  // scene): camera reconstructed from these floats matches the embedded view
  // origin to 4-decimal precision, decomposes to the player's gameplay
  // worldToView (not the bone-baked / scaled per-draw variants that
  // cls12Recon decomposes from cb2 VPs).
  //
  // Layout inside a1 (verified):
  //   a1 + 0x00  : Vec3 view origin in world (padded with -1.0)
  //   a1 + 0x10  : 3 x Vec4 basis-only rows (viewToWorld rotation)
  //   a1 + 0x40  : 4x4 row-major worldToView (affine, last row [0,0,0,1])
  //   a1 + 0x80  : 4x4 row-major viewToProjection WITH TAA sub-pixel jitter
  //   a1 + 0xC0  : 4x4 row-major worldToClip (= w2v Ã— v2p, cached)
  //   a1 + 0x100 : 4x4 row-major worldToView (duplicate copy)
  //   a1 + 0x140 : 4x4 row-major viewToProjection (un-jittered canonical)
  //   a1 + 0x1A0 : Vec3 view origin (padded with +1.0, shader campos form)
  //
  // We capture worldToView from +0x40 and viewToProjection from +0x140
  // (un-jittered) â€” we don't want the TAA jitter shaking Remix's Main camera
  // around between frames.
  //
  // Filter: r8 (a3 flag word) & 0x400 set = main world pass. The skybox
  // sub-view has r8 == 0x13 (no 0x400) and is correctly skipped because
  // the skybox is rendered at a scaled separate origin and we don't want
  // it driving Main. Filter is bit-level robust: only the main view gathers
  // shadow casters (bit 0x400), so even if water/CSM/depth-only passes fire
  // in other scenes, they won't have this bit set.
  //
  // Format: 16 floats stored in row-major order (engine's native layout).
  // EndFrame converts to dxvk Matrix4 (col-major) by transposing in the
  // consumer block. Frame counter is bumped after both matrices are written
  // (no fence needed on x86 TSO: stores aren't reordered).
  volatile float    g_engineMainW2v[16] = { 0 };
  volatile float    g_engineMainV2p[16] = { 0 };
  volatile uint32_t g_engineMainFrame   = 0;

  // NV-DXVK [CamGeoLatch]: pair the camera to the GEOMETRY, structurally.
  //
  // The problem this replaces: the three globals above are written by the
  // engine.dll trampoline on the engine's render thread, and were read by
  // the EndFrame consumer at a completely different point in the pipeline.
  // Two independent samples of two different clocks, with nothing pairing
  // them. Draws for Remix frame N are recorded while the engine is on some
  // engine frame E, then batched (rtx.batchSubmitDrawStages) and submitted
  // at EndFrame -- by which time the trampoline may have already written
  // engine frame E+1's camera over the top. Remix then renders frame N's
  // geometry through a camera the geometry never saw.
  //
  // Everything that MOVES is displaced by that gap: the viewmodel and the
  // moving platform both, which is why no viewmodel-side fix ever covered
  // it (confirmed on screen 2026-07-30 -- gun AND platform both zig-zag).
  // rtx.engineHookMainCameraFrameDelay cancelled it ON AVERAGE by reading
  // one frame stale, but a fixed offset is wrong whenever the engine does
  // not advance exactly one frame per Remix frame. Measured in the 15:36
  // log at remixFrame=5971: engine advanced 2, capture advanced 0. Rare
  // (handoff measured 3x+2 and 3x0 in 1532 frames) but unfixable by any
  // constant.
  //
  // The fix: latch the camera ONCE per Remix frame, at the first draw of
  // that frame -- i.e. at the moment the geometry starts being recorded --
  // and have the EndFrame consumer use the latched copy instead of
  // re-reading the live globals. The camera now travels with its own
  // geometry, so the pairing is structural rather than statistical, and it
  // self-corrects when the engine skips or doubles a frame.
  //
  // Threading: SubmitDraw can be entered from more than one thread. The
  // pending flag is a CAS so exactly one thread performs the snapshot; the
  // others see it already set and skip. Readers (the EndFrame consumer) check
  // the flag and fall back to the live globals if nothing latched (e.g. a
  // frame with no draws, or before the trampoline has ever fired).
  //
  // WHY A FLAG AND NOT A FRAME ID (v2, 2026-07-30): the first version keyed
  // this on m_device->getCurrentFrameId(), latching under the id current at
  // draw time and consuming only when the id still matched. MEASURED: it
  // almost never matched -- [EngineCamFrame] showed latch=0 on 9 of 11
  // consecutive frames, so the consumer silently fell back to the legacy live
  // read and the zig-zag was unchanged. The same log shows why: remixFrame
  // reads 11236 on two consecutive consumer invocations and 11237 never
  // appears at all, so that counter does not advance once per consume and is
  // not a usable key for pairing draws to a present.
  //
  // The flag has no such dependency. It means exactly "draws have been
  // recorded since the last time the camera was consumed", which is the real
  // condition we care about, and it stays correct however the frame counter
  // behaves.
  float              g_latchedMainW2v[16] = { 0 };
  float              g_latchedMainV2p[16] = { 0 };
  uint32_t           g_latchedEngineFrame = 0;
  std::atomic<bool>  g_latchPending{ false };

  // Snapshot the live engine camera at the first draw since the last consume.
  // Cheap after that: one acquire load (a plain mov on x86) and a branch.
  void latchEngineCameraForDraws() {
    if (g_latchPending.load(std::memory_order_acquire))
      return;

    bool expected = false;
    // Only the winner writes the matrices. A loser returning early is
    // correct: the winner is mid-snapshot of the same camera.
    if (!g_latchPending.compare_exchange_strong(
            expected, true,
            std::memory_order_acq_rel, std::memory_order_relaxed))
      return;

    // Read the engine frame id BEFORE and AFTER the matrices. If the
    // trampoline wrote between them we took a torn pair, so keep the
    // post-read id -- the matrices are then at worst one frame newer than
    // labelled, never a mix of two frames' rows silently labelled as one.
    const uint32_t before = g_engineMainFrame;
    for (int i = 0; i < 16; ++i) {
      g_latchedMainW2v[i] = g_engineMainW2v[i];
      g_latchedMainV2p[i] = g_engineMainV2p[i];
    }
    const uint32_t after = g_engineMainFrame;
    g_latchedEngineFrame = after;
    if (before != after) {
      // Re-read so the matrices match the id we just published.
      for (int i = 0; i < 16; ++i) {
        g_latchedMainW2v[i] = g_engineMainW2v[i];
        g_latchedMainV2p[i] = g_engineMainV2p[i];
      }
    }
  }

  // NV-DXVK [EngineCam-Skybox]: same layout/contract as the main-camera
  // capture above, but written by the trampoline when r8 matches the
  // 3D-skybox sub-view pattern instead of the main world pass:
  //
  //   main world : (r8 & 0x400) != 0     [shadow-caster-gather flag]
  //   3D skybox  : (r8 & 0x10) != 0
  //                AND (r8 & 0x400) == 0  [decals on sub-view, no shadows]
  //
  // Empirically verified in x64dbg 2026-05-16: TF2 intro fires R_DrawWorldMeshes
  // with two distinct flag patterns per frame:
  //   r8 == 0x403 â†’ main pass    (a1 = main view-setup global)
  //   r8 == 0x013 â†’ 3D-skybox    (a1 = skybox view-setup global, DIFFERENT pointer)
  //
  // Captured here as a pure diagnostic + future hook for feeding
  // CameraType::Sky / for selectively keeping 3D-skybox geometry in TLAS
  // (currently it's dropped because the sky-classifier latches its
  // worldToView-decoded origin and sky-tags every draw bound to that cb2).
  // Without this capture the only knowledge we have about the skybox
  // sub-view is what bubbles up through cb2 RDEF scans, which are
  // heuristic-prone (rejected by FanoutRejectNearAxis etc.); the engine
  // hook is ground truth.
  volatile float    g_engineSkyW2v[16] = { 0 };
  volatile float    g_engineSkyV2p[16] = { 0 };
  volatile uint32_t g_engineSkyFrame   = 0;

  // NV-DXVK [VanishDiag-BuildBatches]: snapshots from BuildWorldMeshBatches'
  // output (same WriterStruct as R_DrawWorldMeshes' a2). Captured by the
  // R_DrawWorldMeshes trampoline since it runs AFTER BuildWorldMeshBatches.
  //
  // Per-pass end indices: a2[+0..+12] are 4 u32 values written by
  // sub_1800B6FB0 â€” pass 0 end, pass 1 end, pass 2 end, pass 3 end. If
  // a bucket index exceeds the current pass's range, sub_1800B6FB0 advances
  // to the next pass; if it overflows pass 2 it drops the remaining buckets
  // (LABEL_24). Visible vs vanish diff in these values would indicate the
  // pass-range overflow drop path is the cull mechanism.
  //
  // Batch count: a2[+0x8010] = final number of batch entries written by
  // sub_1800B6FB0. If the visible frame produces N batches and the vanish
  // produces N-12, that's the smoking gun.
  volatile uint32_t g_buildBatchesPassEnds[4] = { 0, 0, 0, 0 };
  volatile uint32_t g_buildBatchesBatchCount = 0;

  volatile float    g_propCull_sceneScale = 0.0f;
  // 256-slot ring buffer. With the |camX|>4000 main-view filter, only
  // ~main-view-shaped sub_1801B2200 calls write here, so 256 slots covers
  // ~4 seconds of history at 60fps even with multiple main-view passes per
  // frame. That comfortably spans the user walking through a visibleâ†’vanish
  // transition, so a single P-press at the end captures both sides.
  // Each slot is 24 bytes so we can compute slot_addr via lea*3 + shl 3.
  // Trampoline: head++; slot = ring[head & 255]; write a1 + 4 floats.
#pragma pack(push, 1)
  struct PropCullSlot {
    uint64_t a1;          // +0
    float    sceneScale;  // +8
    float    camX;        // +12
    float    camY;        // +16
    float    camZ;        // +20
  };
#pragma pack(pop)
  static_assert(sizeof(PropCullSlot) == 24, "PropCullSlot must be 24 bytes for trampoline math");
  // NV-DXVK [VanishDiag-PropCullDecision]: per-prop cull DECISION snapshot,
  // captured by a trampoline at engine.dll RVA 0x1B2476 (the `ja â†’ loc_top`
  // after the `comiss xmm3, xmm0` distance/radius compare).
  //
  // At the hook point we have:
  //   r15d  = global prop index (= bucket*64 + bit)
  //   rbx   = pointer to prop struct (208 bytes)
  //   xmm3  = adj_distÂ²    = distÂ² Ã— (1/sceneScaleÂ²)
  //   xmm0  = thresh       = (max(1, render[+0x28]) Ã— prop[+0x40])Â²
  //                          Ã— ((zoom+1)Â² Ã— 0.996 âˆ’ 0.004)
  //   EFLAGS still set from the comiss compare; CF=0 && ZF=0 â†’ ja taken (cull)
  //
  // Slot is 32 bytes (power of two, fast lea+shl):
#pragma pack(push, 1)
  struct PropCullDecisionSlot {
    uint32_t propIdx;     // +0
    uint32_t cullFlag;    // +4   1 if culled (ja taken), 0 if kept
    float    adjDistSq;   // +8   xmm3
    float    thresh;      // +12  xmm0
    float    propX;       // +16  [rbx+0x34]
    float    propY;       // +20  [rbx+0x38]
    float    propZ;       // +24  [rbx+0x3C]
    float    propRadius;  // +28  [rbx+0x40]
  };
#pragma pack(pop)
  static_assert(sizeof(PropCullDecisionSlot) == 32,
                "PropCullDecisionSlot must be 32 bytes for trampoline math");
  // NV-DXVK [VanishDiag-DispatchDecision]: per-entry dispatcher decision
  // captured at engine.dll RVA 0x1B32ED â€” the `je 0x1801B35BE` after
  // `and esi, eax` (where eax=entry[+0xD], esi=entry[+0xE]^-1, so
  // skip when (entry[+0xD] & ~entry[+0xE]) == 0). This is the per-entry
  // filter inside sub_1801B31E0's iteration over view+0x8028. Captures
  // the entry's raw 16 bytes plus the skip decision so we can identify
  // which floor entries are being filtered out.
#pragma pack(push, 1)
  struct DispatchDecisionSlot {
    uint64_t modelPtr;     // +0   entry[0..7]
    uint64_t entryHi;      // +8   entry[8..F] (packed bytes/words including masks)
    uint64_t entryAddr;    // +16  &entry (= view + 0x8028 + idx*16)
    uint32_t skipFlag;     // +24  1 if engine would skip (je taken), 0 otherwise
    float    viewCamX;     // +28  view[+0x5003C] for filter verification
  };
#pragma pack(pop)
  static_assert(sizeof(DispatchDecisionSlot) == 32,
                "DispatchDecisionSlot must be 32 bytes for trampoline math");
  // NV-DXVK [VanishDiag-ForceBitmask]: when set to 1, the sub_1801B2200
  // hooks force the per-view bitmask reads to all-ones for main view.
  // Two hooks share this flag:
  //   1. Entry-time force-fill (writes 0xFF... to bitmask memory)
  //   2. Load-time OR -1 at 0x1B23D6 (overrides each `mov rdx,[rax+r8*8]`)
  // The load-time hook is the load-bearing one â€” it survives any code
  // between function entry and the bitmask read that might rewrite the
  // bitmask. OFF by default â€” when ON, force-fill exposes invalid prop
  // bits in the last (partial) word, corrupting the dispatch list and
  // breaking world geometry. The load-time hook now masks the last word
  // (skips the OR if r8 == wordCount-1) so partial-word slop is bounded
  // to that one word, but keep default OFF so normal gameplay isn't
  // affected unless the user explicitly enables via Home.
  volatile uint32_t g_forceMainViewBitmask = 1;  // v57: ON by default â€” body
                                                  // force-fill is the real fix.
                                                  // Home key still toggles it.

  // ================================================================
  // ENGINE PATCH TOGGLES â€” flip any to false to disable the patch.
  // All gating is compile-time (constexpr): zero runtime cost when on,
  // patch sites short-circuit before VirtualProtect when off. Original
  // engine.dll bytes are left untouched. Set the master kEnableEnginePatches
  // to false to turn EVERYTHING off in one go regardless of individual
  // toggles.
  // ================================================================
  namespace tf2patches {
    static constexpr bool kEnableEnginePatches      = false;  // master OFF â€” clean stock-engine baseline to isolate the
                                                              // DxvkMemoryAllocator OOM (191 MiB alloc failed w/ ~6.7 GB free,
                                                              // suspect = kPatchVertexBudget removing TF2's 3.1M-vert batch cap
                                                              // -> oversized world buffers). Disables ALL byte patches + all
                                                              // engine.dll/studiorender hooks (FloorFix, R_DrawWorldMeshes,
                                                              // decal render, Widow by-model gate). Set back to true to restore.

    // Static byte patches in engine.dll
    static constexpr bool kPatchVertexBudget        = true;  // +0xB7100  (3.1M-vert cap â†’ 0x7FFFFFFF)
    static constexpr bool kPatchEntityMaskGate      = true;  // +0x730DA  (jz â†’ nop, force OR)
    static constexpr bool kPatchDispatchEntryE      = true;  // +0x1B32DF (movzx â†’ xor esi,esi)

    // Trampolines in engine.dll â€” RE-ENABLED (restored to the pre-"Destructive
    // changes" state). These had been flipped off on the theory they caused a
    // ~74s dropship-scene crash; that attribution was wrong and the disabling
    // removed working functionality, so they are back on. Five of the six were
    // ONLY toggled off (their code is unchanged); kHookRDrawWorldMeshes also had
    // its main-camera capture converted to crash-safe absolute addressing, which
    // is kept (behaviour-equivalent, strictly safer).
    // OFF 2026-07-30: every one of these five feeds ONLY [VanishDiag] log
    // lines (g_b84c0_*, g_propCullDecisionRing*, g_dispatchDecisionRing*,
    // g_hits*) for the vanishing-floor world-geometry investigation. That
    // investigation is closed: its own force-fill probe showed the
    // [a2+0x54088] bitmask is not the cull mechanism, and the floor turned
    // out to be a studiorender.dll model rather than world geometry. They
    // also each emit RIP-relative disp32 stores to Remix-DLL globals, which
    // silently sign-wrap into unmapped memory whenever ASLR puts d3d11.dll
    // >2GB from the trampoline -- the crash caught in VS on 2026-07-30.
    // Turning them off removes both the dead work and that crash exposure.
    static constexpr bool kHookSubB2200             = false; // sub_1801B2200 (v58 FloorFix -- refuted, never restored the floor)
    static constexpr bool kHookRDrawWorldMeshes     = true;  // R_DrawWorldMeshes capture -- KEEP: main + skybox camera
    // Trampolines in studiorender.dll
    static constexpr bool kHookStudioModelDraw      = true;  // studiorender.dll sub_180011CB0 draw sites â€” by-model material-name capture (Widow gate)

    // All-on resolution: AND with master toggle for one-shot disable.
    template <bool individual>
    static constexpr bool kPatchActive = kEnableEnginePatches && individual;

    // NV-DXVK [sky hook bypass]: the R_DrawWorldMeshes trampoline also captures
    // the 3D-skybox view-projection (g_engineSkyW2v/V2p/Frame, written ~line
    // 30255) that the EndFrame [EngineSky] consumer reprojects the skybox from.
    // The sky needs this capture even while the master kEnableEnginePatches
    // baseline is OFF, so it gets its OWN gate that does NOT AND with the master
    // â€” controlled solely by the individual kHookRDrawWorldMeshes flag above.
    // Set kHookRDrawWorldMeshes to false to drop the sky capture too.
    static constexpr bool kSkyHookActive = kHookRDrawWorldMeshes;

    // NV-DXVK [floor-vis diagnostics] The R_DrawWorldMeshes trampoline used to
    // carry three more capture blocks behind kSkyHookActive: the [a2+0x54088]
    // WorldVis bitmask snapshot (step 2), the qword_192205120 snapshot (2b) and
    // the BuildWorldMeshBatches outputs (3c). All three write ONLY to globals
    // that nothing but a [VanishDiag] log line reads, for the same closed
    // investigation as the five hooks disabled above -- and step 2 is where the
    // 2026-07-30 crash actually landed. They are split onto their own flag so
    // the skybox camera capture, which genuinely needs kSkyHookActive, no
    // longer drags them in. Leave false unless that investigation is reopened.
    static constexpr bool kFloorVisDiagnostics = false;
  }

  // ================================================================
  // NV-DXVK [DiagLogGate] — master compile-time switch for per-frame /
  // per-draw DIAGNOSTIC logging in this file ([SubmitVtx], [ClientProbe]
  // value dumps, [VSHashFrame], [UVgate]/[UVx-gate], [r8Hist],
  // [EngineOriginSnap], [bob-bug], [IlAudit], the [D3D11Rtx] Track/BSP/
  // Bone/Layout/FanoutSubmit probes, ...). Because it is constexpr false,
  // the compiler dead-strips every gated block entirely: no str::format
  // string building, no map lookups, no data gathering — zero cost, same
  // as if the code were deleted. Flip to true to bring ALL of it back for
  // an investigation session.
  //
  // Functional work that happens to live next to a gated log (e.g. the
  // [ClientProbe] convar FORCE pokes) is NOT gated — only the logging is.
  // ================================================================
  static constexpr bool kDiagLogs = false;

  // ================================================================
  // NV-DXVK [StudioModelHook] â€” BY-MODEL gate for the Widow dropship.
  //
  // VERIFIED LIVE (x64dbg, 2026-06-06, this build):
  //   studiorender.dll!sub_180011CB0 is a multi-model sorted batch flusher.
  //   It issues D3D11 draws from two `call qword ptr [rax+550h]` sites:
  //     RVA 0x11E8B (in-loop flush) and RVA 0x12083 (final flush).
  //   At BOTH sites r15 = the current material object (callee-saved, held
  //   across the preceding material-bind vcall). Material layout:
  //     [+0x00] vtable, [+0x10] u64 name-hash,
  //     [+0x18] char* path (e.g. "models\\Weapons_R2\\titan_quad_rocket\\...",
  //             "world\\beacon\\padded_panel_construction_01"),
  //     [+0x20] char* skin ("default").
  //   The Widow's path contains "widow" (models\\vehicles_r2\\aircraft\\widow\\
  //   veh_air_widow_*) â†’ matched case-insensitively in SubmitDraw.
  //
  // The two trampolines write r15 into a capture slot IMMEDIATELY BEFORE each
  // draw vcall and zero it IMMEDIATELY AFTER, so the slot is non-zero ONLY
  // while a studiorender model draw is in flight (D3D11 draws originate
  // synchronously from inside [rax+550h], on this thread â€” proven by the
  // [VanishDiag-Stack-Auto] capture that resolved studiorender+0x11E91 as a
  // frame above the D3D11 draw). SubmitDraw therefore sees the correct
  // material for exactly the studiorender draws and g==0 for world/UI draws.
  //
  // The slot lives INSIDE the trampoline page (not a remix-DLL global) so the
  // stub's RIP-relative store is always in range regardless of module spacing
  // and clobbers no register. g_curStudioMaterialSlot points at that slot.
  // ================================================================
  volatile uint64_t* g_curStudioMaterialSlot = nullptr;

  // [StudioVcall] SESSION-K: split "studiorender never drew it" vs "drawn but dropped
  // before the consumer". g_studioVcallCounter lives in the trampoline page (page+8)
  // and the capture stub `inc`s it on EVERY studiorender draw vcall (total, all models).
  // g_studioConsumerCount is incremented in the d3d11 SubmitDraw consumer whenever a
  // studio draw is live (slot != 0). If the two per-frame deltas are EQUAL, no draw is
  // dropped between the vcall and the consumer => raw (widow draws) is authoritative:
  // raw=2 at the vanish means studiorender issued only 2 widow draws (the ridden ship
  // was NOT drawn â€” the LOD mesh-build emitted nothing). If vcalls > consumer, draws
  // are lost in the matsys path between studiorender and DXVK.
  volatile uint64_t* g_studioVcallCounter = nullptr;   // in trampoline page; inc'd by stub asm
  // ============================================================
  // [VQProbe] — who is calling VirtualQuery?
  //
  // 2026-08-06: [GapSampler] at 16-byte resolution put 58-70% of the present
  // thread's samples on ONE address — ntdll+0x1604c0 = ZwQueryVirtualMemory
  // +0x10, i.e. the `syscall` inside the VirtualQuery stub. VirtualQuery is a
  // full kernel transition that walks the VAD tree under the process address-
  // space lock; at tens of thousands of calls per frame it dominates the
  // frame, and it is CPU-busy time, which is why [Perf.Busy] reads 97% and
  // no D3D11-side timer sees it.
  //
  // RIP alone cannot name the CALLER (that needs a stack walk we will not do
  // from a sampling thread), so count at every guard we own. One relaxed
  // increment per call, flushed once per frame — cheap enough to leave in.
  // Read the [VQProbe] line: the site with tens of thousands per frame is
  // the one to cache or hoist.
  // ============================================================
  namespace vqprobe {
    enum Site : uint32_t {
      kStudioReadable = 0, kStudioExecutable, kDecalEngineRead, kDecalCvar,
      kWvReadable, kDecalIsReadable, kSiteCount
    };
    static const char* const kNames[kSiteCount] = {
      "studioMemReadable", "studioMemExecutable", "decalEngineRead",
      "decalCvarFloat", "wvReadable", "decalIsReadable"
    };
    std::atomic<uint32_t> g_counts[kSiteCount] = {};
    inline void hit(Site s) { g_counts[s].fetch_add(1u, std::memory_order_relaxed); }

    // 2026-08-06 round 2. The first census read 929 calls/frame from our
    // guards while [GapSampler] put ~55 ms/frame in the VirtualQuery syscall
    // — 60 us per call, which is absurd for a VAD lookup UNLESS the calls are
    // blocking on the process address-space lock, or the syscall has a
    // different caller entirely. Counting calls cannot separate those, so
    // measure the two things that can:
    //   g_vqSyscalls — calls that actually reached VirtualQuery (cache MISS),
    //                  vs the `hit` counters above which count entries.
    //   g_vqNanos    — wall time inside those syscalls. If this reads ~55 ms
    //                  per frame, our guard is the cost (and is being
    //                  lock-stalled); if it reads ~1 ms, the syscall belongs
    //                  to someone else and GapSampler's caller histogram
    //                  ([RSP] at the syscall) names them.
    std::atomic<uint32_t> g_vqSyscalls { 0 };
    std::atomic<uint64_t> g_vqNanos { 0 };

    // NV-DXVK [perf/VQCache] 2026-08-06: bumped once per frame from the same
    // EndFrame site that calls flushPerFrame(). studioMemReadable's region
    // cache clears on a change, which bounds how stale a cached region can be
    // to ONE FRAME. The previous single-entry cache had no bound at all: a
    // caller that kept hitting could ride a region result for the whole
    // session. This is the epoch, not the frame id, precisely so the cache
    // does not need to reach the device (it is a free function used from
    // worker threads that have no DxvkDevice in scope).
    std::atomic<uint32_t> g_vqEpoch { 0 };

    // Called once per frame from cullOffUpdate (EndFrame).
    inline void flushPerFrame() {
      // Bump BEFORE the perfGapSampler early-out below: the region cache's
      // staleness bound must hold whether or not the census is being logged.
      g_vqEpoch.fetch_add(1u, std::memory_order_relaxed);
      if (!RtxOptions::perfGapSampler())
        return;                                   // rides the same diagnostic flag
      uint32_t v[kSiteCount]; uint32_t total = 0;
      for (uint32_t i = 0; i < kSiteCount; ++i) {
        v[i] = g_counts[i].exchange(0u, std::memory_order_relaxed);
        total += v[i];
      }
      static uint32_t s_frames = 0;
      static uint32_t s_acc[kSiteCount] = {};
      static uint32_t s_accTotal = 0;
      for (uint32_t i = 0; i < kSiteCount; ++i) s_acc[i] += v[i];
      s_accTotal += total;
      if (++s_frames < 60u)
        return;                                   // one line per ~60 frames
      const uint32_t sysN  = g_vqSyscalls.exchange(0u, std::memory_order_relaxed);
      const uint64_t sysNs = g_vqNanos.exchange(0ull, std::memory_order_relaxed);
      std::ostringstream os;
      os << "[VQProbe] frames=" << s_frames << " vqPerFrame=" << (s_accTotal / s_frames)
         << " syscallsPerFrame=" << (sysN / s_frames)
         << " syscallUsPerFrame=" << (sysNs / 1000ull / s_frames)
         << " usPerSyscall=" << (sysN ? (sysNs / 1000.0 / sysN) : 0.0) << " |";
      for (uint32_t i = 0; i < kSiteCount; ++i)
        os << " " << kNames[i] << "=" << (s_acc[i] / s_frames);
      Logger::warn(os.str());
      s_frames = 0; s_accTotal = 0;
      for (uint32_t i = 0; i < kSiteCount; ++i) s_acc[i] = 0;
    }
  }

  // Return true iff [p, p+n) is entirely committed + readable (and not a
  // guard page). VirtualQuery-based guard â€” used before dereferencing an
  // engine pointer so a rotted offset / freed object can't fault us (the
  // session history is full of device-loss crashes from unchecked reads).
  // NV-DXVK [VQProbe]: instrumented — see the block above; VirtualQuery is a
  // syscall and this guard is called from per-draw paths.
  static bool studioMemReadable(const void* p, size_t n) {
    vqprobe::hit(vqprobe::kStudioReadable);
    // NV-DXVK [perf] 2026-08-06: N-way region cache. VirtualQuery is a
    // SYSCALL (ntdll!ZwQueryVirtualMemory — the [GapSampler] top hit at
    // 58-70% of the present thread), and this guard has 109 call sites, many
    // of them inside per-renderable loops that re-query the SAME committed
    // region thousands of times per frame. A VirtualQuery returns the whole
    // enclosing region, so one result answers every subsequent query inside
    // it; remembering regions turns a run of queries over one object (or one
    // heap block) into a pointer compare.
    //
    // WHY N-WAY AND NOT ONE ENTRY. The original cache held a single region,
    // which gives a 0% hit rate to any caller that ALTERNATES between two
    // regions — and studioReadMaterialName does that by construction: it
    // guards matPtr (engine object heap), then guards the name pointer read
    // out of it (string heap). Every call evicted the other's entry, so both
    // queries missed, every time. [VQProbe] measured the result directly:
    // 978 guard calls/frame, 384 of them reaching the syscall, 15.2 us per
    // syscall (not the ~1 us a VAD lookup costs — these block on the process
    // address-space lock, which the game's own streaming holds constantly) =
    // 5.86 ms/frame, ~15% of our whole CPU budget. Eight ways covers the
    // handful of distinct regions any one call site alternates across.
    //
    // SAFETY: a cached region can only go stale by becoming OPTIMISTIC if it
    // is decommitted between calls — the same window the un-cached form
    // already has (query, then deref). The table is thread_local (no lock, no
    // cross-thread view) and is CLEARED EVERY FRAME via vqprobe::g_vqEpoch,
    // which makes this strictly safer than the single-entry version it
    // replaces: that one was refreshed only on a miss, so a caller that kept
    // hitting could ride one region result indefinitely. Now nothing survives
    // a frame boundary.
    struct VqRegion { uintptr_t start, end; };
    // 32, was 8: a syscall costs ~74 us here (measured 2026-12-19, the walk is
    // over the whole region) against ~1 ns per way compared.
    static constexpr size_t kVqWays = 32;
    static thread_local VqRegion t_regions[kVqWays] {};
    static thread_local size_t   t_nextWay = 0;
    static thread_local uint32_t t_vqEpoch = UINT32_MAX;

    if (p == nullptr)
      return false;

    // Reject a wrapped half-open range before either the cache containment
    // test or the VirtualQuery result can mistake it for a small valid span.
    // This matters for guarded engine reads: a corrupt count can otherwise
    // turn an invalid high address plus a huge size into a low end address.
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    if (n > std::numeric_limits<uintptr_t>::max() - addr)
      return false;
    const uintptr_t spanEnd = addr + n;
    // Outside x64 user space nothing is ever readable: no syscall needed.
    if (addr < 0x10000ull || spanEnd > 0x7FFFFFFF0000ull)
      return false;

    const uint32_t vqEpochNow = vqprobe::g_vqEpoch.load(std::memory_order_relaxed);
    if (vqEpochNow != t_vqEpoch) {
      for (size_t i = 0; i < kVqWays; ++i)
        t_regions[i] = { 0, 0 };
      t_vqEpoch  = vqEpochNow;
      t_nextWay  = 0;
    }

    // Only committed+readable regions are ever stored (see the publish below),
    // so a containment hit IS the readable answer — there is no cached-reject
    // case to distinguish. Empty ways are {0,0} and can never contain a span
    // of non-zero length, so they need no separate validity flag.
    for (size_t i = 0; i < kVqWays; ++i) {
      if (addr >= t_regions[i].start && spanEnd <= t_regions[i].end)
        return true;
    }

    MEMORY_BASIC_INFORMATION mbi = {};
    // [VQProbe] timed syscall — see g_vqNanos.
    const auto vqT0 = std::chrono::steady_clock::now();
    const SIZE_T vqRet = VirtualQuery(p, &mbi, sizeof(mbi));
    vqprobe::g_vqNanos.fetch_add(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now() - vqT0).count()), std::memory_order_relaxed);
    vqprobe::g_vqSyscalls.fetch_add(1u, std::memory_order_relaxed);
    if (vqRet == 0)
      return false;
    if (mbi.State != MEM_COMMIT)
      return false;
    const DWORD readMask = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
                           PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                           PAGE_EXECUTE_WRITECOPY;
    if ((mbi.Protect & readMask) == 0)
      return false;
    if (mbi.Protect & PAGE_GUARD)
      return false;
    const uintptr_t a     = reinterpret_cast<uintptr_t>(p);
    const uintptr_t start = reinterpret_cast<uintptr_t>(mbi.BaseAddress);
    if (mbi.RegionSize > std::numeric_limits<uintptr_t>::max() - start)
      return false;
    const uintptr_t end   = start + mbi.RegionSize;
    // Publish the region for the cache above. Only committed+readable regions
    // are cached: every early return before this point is a REJECT, and
    // caching a reject would have to prove the whole span shares one region,
    // which it has not. Round-robin replacement — no recency policy, because
    // the working set here is a handful of long-lived regions per call site
    // and anything smarter would cost more than the compare it saves.
    t_regions[t_nextWay] = { start, end };
    t_nextWay = (t_nextWay + 1u) % kVqWays;
    return a >= start && spanEnd <= end;
  }

  // Copies engine memory, or returns false if any of it cannot be read. No system call: ReadProcessMemory and VirtualQuery
  // were 45% of the game's main thread, for some 400 models a frame (2026-12-29).
  static bool engineRead(const void* at, void* out, size_t bytes) {
    if (uintptr_t(at) <= 0xFFFF)
      return false;
    __try {
      std::memcpy(out, at, bytes);
    } __except (EXCEPTION_EXECUTE_HANDLER) {
      return false;
    }
    return true;
  }

  // Emit one material-capture stub for a studiorender draw vcall site and
  // patch the site to jump into it. callSiteVA must point at the 6-byte
  // `call qword ptr [rax+550h]` (FF 90 50 05 00 00). On success advances
  // `page` past the emitted stub and returns true. g_curStudioMaterialSlot
  // must already point at the in-page capture slot.
  //
  // Stub:
  //   mov  [rip+slot], r15            ; 4C 89 3D disp32  â€” capture material
  //   call qword ptr [rax+550h]       ; FF 90 50 05 00 00 â€” relocated original draw
  //   mov  qword ptr [rip+slot], 0    ; 48 C7 05 disp32 00000000 â€” clear
  //   jmp  rel32 â†’ callSiteVA+6        ; E9 disp32
  static bool studioEmitCaptureStub(uint8_t*& page, uintptr_t callSiteVA) {
    const uint8_t* cs = reinterpret_cast<const uint8_t*>(callSiteVA);
    if (!(cs[0] == 0xFF && cs[1] == 0x90 && cs[2] == 0x50 &&
          cs[3] == 0x05 && cs[4] == 0x00 && cs[5] == 0x00))
      return false;  // bytes don't match â€” abort this site

    const uintptr_t retVA = callSiteVA + 6;
    const uintptr_t slot  = reinterpret_cast<uintptr_t>(g_curStudioMaterialSlot);
    uint8_t* const  stub  = page;

    // RIP-relative disp is measured from the END of the instruction.
    auto ripDisp = [](uint8_t* insnEnd, uintptr_t tgt) -> int32_t {
      return static_cast<int32_t>(static_cast<intptr_t>(tgt) -
             static_cast<intptr_t>(reinterpret_cast<uintptr_t>(insnEnd)));
    };

    // 1. mov [rip+slot], r15      ; 4C 89 3D disp32  (disp end = field+4)
    *page++ = 0x4C; *page++ = 0x89; *page++ = 0x3D;
    { int32_t d = ripDisp(page + 4, slot); std::memcpy(page, &d, 4); page += 4; }

    // 1b. inc qword ptr [rip+vcallCounter] ; 48 FF 05 disp32 â€” count studio draw vcalls.
    //     Memory inc: clobbers no GPR, only flags â€” harmless here (the very next insn is
    //     a `call`, whose callee clobbers flags anyway, so nothing downstream relies on
    //     them). Skipped if the counter wasn't allocated.
    if (g_studioVcallCounter != nullptr) {
      const uintptr_t ctr = reinterpret_cast<uintptr_t>(g_studioVcallCounter);
      *page++ = 0x48; *page++ = 0xFF; *page++ = 0x05;
      { int32_t d = ripDisp(page + 4, ctr); std::memcpy(page, &d, 4); page += 4; }
    }

    // 2. call qword ptr [rax+550h] ; relocated original (no RIP component)
    *page++ = 0xFF; *page++ = 0x90; *page++ = 0x50; *page++ = 0x05; *page++ = 0x00; *page++ = 0x00;

    // 3. mov qword ptr [rip+slot], 0 ; 48 C7 05 disp32 imm32 (disp end = field+4+4)
    *page++ = 0x48; *page++ = 0xC7; *page++ = 0x05;
    { int32_t d = ripDisp(page + 8, slot); std::memcpy(page, &d, 4); page += 4; }
    { int32_t z = 0;                        std::memcpy(page, &z, 4); page += 4; }

    // 4. jmp rel32 â†’ retVA         ; E9 disp32 (disp end = field+4)
    *page++ = 0xE9;
    { int32_t d = ripDisp(page + 4, retVA); std::memcpy(page, &d, 4); page += 4; }

    // Patch the call site: E9 rel32 â†’ stub ; 90 (nop)   (6 bytes total)
    DWORD oldProtect = 0;
    if (!VirtualProtect(reinterpret_cast<LPVOID>(callSiteVA), 6,
                        PAGE_EXECUTE_READWRITE, &oldProtect))
      return false;
    uint8_t* w = reinterpret_cast<uint8_t*>(callSiteVA);
    w[0] = 0xE9;
    { int32_t d = static_cast<int32_t>(reinterpret_cast<intptr_t>(stub) -
                  static_cast<intptr_t>(callSiteVA + 5));
      std::memcpy(w + 1, &d, 4); }
    w[5] = 0x90;
    DWORD tmp = 0;
    VirtualProtect(reinterpret_cast<LPVOID>(callSiteVA), 6, oldProtect, &tmp);
    FlushInstructionCache(GetCurrentProcess(),
                          reinterpret_cast<LPVOID>(callSiteVA), 6);
    return true;
  }

  // Install the studiorender draw-site material-capture trampolines.
  // Returns true once installation has been ATTEMPTED (success or permanent
  // abort) so the caller stops retrying; returns false only while
  // studiorender.dll is not yet loaded (caller retries next frame).
  static bool studioInstallModelHook() {
    HMODULE sr = GetModuleHandleA("studiorender.dll");
    if (sr == nullptr)
      return false;  // not loaded yet â€” retry next frame

    const uintptr_t base    = reinterpret_cast<uintptr_t>(sr);
    const uintptr_t siteA   = base + 0x11E8B;  // in-loop draw vcall (synchronous path)
    const uintptr_t siteB   = base + 0x12083;  // final-flush draw vcall (synchronous path)
    // NV-DXVK: the DEFERRED-replay batch builder sub_1800124E0 issues the SAME
    // `call qword ptr [rax+550h]` draw vcall (FF 90 50 05 00 00) with r15 = the
    // material (mov r15,[rbx+10h]; rbx=record, +16=material) â€” byte- and
    // register-identical to the synchronous sites, verified by IDA disasm. The
    // ship draws ONLY through this path (nameWhy=3), so without these the
    // material slot stays 0 and the model is unnamed. Same capture stub.
    const uintptr_t siteC   = base + 0x1261E;  // sub_1800124E0 in-loop draw vcall (deferred)
    const uintptr_t siteD   = base + 0x127A6;  // sub_1800124E0 final-flush draw vcall (deferred)

    // Allocate a 4KB exec page within Â±2GB of the call sites (E9 jmps must
    // reach). Same downward-then-upward probe the engine hooks use.
    uint8_t* page = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && page == nullptr; step += 0x10000) {
      for (int dir = 0; dir < 2 && page == nullptr; ++dir) {
        void* hint  = reinterpret_cast<void*>(dir == 0 ? (siteA - step) : (siteA + step));
        void* alloc = VirtualAlloc(hint, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (alloc == nullptr)
          continue;
        intptr_t d = reinterpret_cast<intptr_t>(alloc) - static_cast<intptr_t>(siteA);
        if (d > -0x7FFF0000 && d < 0x7FFF0000)
          page = static_cast<uint8_t*>(alloc);
        else
          VirtualFree(alloc, 0, MEM_RELEASE);
      }
    }
    if (page == nullptr) {
      Logger::warn("[StudioModelHook] no trampoline page within +-2GB; abort");
      return true;  // permanent abort
    }

    // Reserve the first 16 bytes of the page: [0..7] = material capture slot,
    // [8..15] = the [StudioVcall] counter (inc'd by the stub). Stubs start after.
    g_curStudioMaterialSlot = reinterpret_cast<volatile uint64_t*>(page);
    *g_curStudioMaterialSlot = 0;
    g_studioVcallCounter = reinterpret_cast<volatile uint64_t*>(page + 8);
    *g_studioVcallCounter = 0;
    uint8_t* emit = page + 16;

    const bool okA = studioEmitCaptureStub(emit, siteA);
    const bool okB = studioEmitCaptureStub(emit, siteB);
    const bool okC = studioEmitCaptureStub(emit, siteC);
    const bool okD = studioEmitCaptureStub(emit, siteD);
    FlushInstructionCache(GetCurrentProcess(), page, 4096);

    Logger::warn(str::format(
      "[StudioModelHook] studiorender.dll base=0x", std::hex, base,
      " page=0x", reinterpret_cast<uintptr_t>(page),
      " slot=0x", reinterpret_cast<uintptr_t>(g_curStudioMaterialSlot),
      " siteA(0x", siteA, ")=", std::dec, okA ? "ok" : "BYTES-MISMATCH",
      std::hex, " siteB(0x", siteB, ")=", std::dec, okB ? "ok" : "BYTES-MISMATCH",
      std::hex, " siteC(0x", siteC, ")=", std::dec, okC ? "ok" : "BYTES-MISMATCH",
      std::hex, " siteD(0x", siteD, ")=", std::dec, okD ? "ok" : "BYTES-MISMATCH"));
    return true;  // attempted â€” stop retrying
  }

  // ============================================================
  // NV-DXVK [RenderListProbe]: does the dropship/cockpit renderable survive the
  // client.dll BuildRenderableRenderLists job, or is it culled there? Patches the
  // direct `call sub_1801A8350` inside the job (client.dll RVA 0x1A8278) to route
  // through renderListWrapper, which runs the original then walks the produced
  // renderable list (out = arg4 = this+0x1D8; ptrs at out+0x8000; count = return)
  // and classifies each renderable by MODEL NAME using the engine's OWN getters:
  //   model_t* = rend->vtable[8](rend)             IClientRenderable::GetModel
  //   idx      = modelinfo->vtable[2](mi, model)   IVModelInfo::GetModelIndex
  //   name     = modelinfo->vtable[1](mi, idx)     IVModelInfo::GetModelName
  // modelinfo singleton = engine.dll + 0x7D10D0. Verdicts cached per renderable
  // ptr so the (cross-module) getters run once per renderable, never per frame.
  // Logs [RenderListProbe] when the count of present dropship renderables changes.
  // Compare against [DropTrace]: dropship present in good view + absent in bad
  // view => culled IN this job (Gate-1 leaf frustum); present in both => the cull
  // is downstream of the job.
  //
  // SAFETY: every engine/client dereference is studioMemReadable-guarded (this
  // runs on a client worker thread). The call-site patch rewrites only the 4
  // rel32 bytes of an existing `call` (E8 kept), matching the runtime-patch
  // pattern the other engine hooks here already use.
  // ============================================================
  std::atomic<uint32_t> g_remixFrameId { 0 };   // published from EndFrame

  // What the queue runs when a record does not fit before its end: no record, only a jump to its start.
  static std::atomic<const void*> g_qWrapSentinel { nullptr };


  // The number of the model call a draw belongs to (NativeModelCalls), 0 for none. See qAllocWrapper.
  namespace studiocall {
    static thread_local uint32_t t_recording = 0u;   // inside the engine's own call
    static thread_local uint32_t t_replaying = 0u;   // inside a record it left in a queue
    static thread_local uint64_t t_lastRecord = 0u;  // where the call being recorded left its last one
    struct Shard {
      std::mutex mu;
      std::unordered_map<uint64_t, uint32_t> calls;   // by the record's address
    };
    static std::array<Shard, 16> g_shards;
    static Shard& shardOf(uint64_t record) { return g_shards[(record >> 6) & 15u]; }

    static uint32_t current() { return t_recording != 0u ? t_recording : t_replaying; }

    static void recorded(uint64_t record) {
      t_lastRecord = record;
      Shard& shard = shardOf(record);
      std::lock_guard<std::mutex> lk(shard.mu);
      if (t_recording != 0u)
        shard.calls[record] = t_recording;
      else if (!shard.calls.empty())
        shard.calls.erase(record);   // the queue used this place before
    }

    static uint32_t take(uint64_t record) {
      Shard& shard = shardOf(record);
      std::lock_guard<std::mutex> lk(shard.mu);
      const auto it = shard.calls.find(record);
      if (it == shard.calls.end())
        return 0u;
      const uint32_t call = it->second;
      shard.calls.erase(it);
      return call;
    }
  }



  // ============================================================
  // [SetupBoneMask] garbled-ship ROOT probe: ENTRY detour on
  // client.dll C_BaseAnimating::SetupBones (sub_1800FE780).
  //
  // Chain proven so far: studiorender forwards a client-supplied bone-matrix
  // pointer (sub_180013B30 replays *(cmd+128)); the bad bone 38 = frozen
  // model-LOCAL (19.08,8.47,25.74) is produced HERE, by SetupBones leaving it
  // out of the per-frame transform. SetupBones gates the transform on a
  // boneMask whose LOD bits are 0x3FC00 (BONE_USED_BY_VERTEX_LOD0..7); only
  // bones whose studiohdr flags intersect the mask are posed, the rest keep
  // their cached matrix3x4 at *(this+4472). The draw's mask arrives via VIRTUAL
  // dispatch (not statically resolvable) so we hook the function ENTRY to catch
  // every path (direct, vtable, and the sub_180112430 bone-merge override that
  // tail-calls it).
  //
  // We run the ORIGINAL first (so *(this+4472) holds the freshly-computed
  // bones), then gate on the corruption SIGNATURE (bone 38 ~origin AND control
  // bone 45 far) and log, for the ship only: model name, the boneMask (arg) +
  // the entity's cached accumulated mask *(this+4052), b38/b45, and bone 38's
  // studiohdr parent + flags + the parent's flags. That single line splits
  // hyp-A (mask drops 38's LOD bit) from hyp-B (38's parent excluded â†’ parent
  // identity â†’ 38 resolves to local). EVERY game deref is studioMemReadable-
  // guarded: a wrong offset prints "unreadable", never an AV (the live session
  // is fragile â€” a UAF/AV here ends debugging). Throttled hard.
  //
  // mstudiobone_t (Source layout, x64 same â€” all int indices, no pointers):
  //   parent @ +0x04, flags @ +0xA0, stride 0xD8.
  // studiohdr_t: name(char[64]) @ +0x0C, numbones @ +0x80, boneindex @ +0x84.
  // CStudioHdr* for the entity = *(this+4600) (decompile: v8=this-16; v10=v8[577]).
  // ============================================================
  using SetupBones_t = char (*)(__int64 thisptr, void* pBoneToWorld,
                                int nMaxBones, int boneMask, float curTime);
  static SetupBones_t g_setupBonesOrig = nullptr;   // -> trampoline (stolen prologue + jmp back)
  static uint8_t*     g_setupBonesPage = nullptr;
  // The engine poses only the bones that the level of detail it draws needs. Remix draws the finest one, whose other
  // bones then held whatever was there before: spikes across the screen. So any bone a vertex uses is posed.
  static char setupBonesWrapper(__int64 thisptr, void* pBoneToWorld,
                                int nMaxBones, int boneMask, float curTime) {
    constexpr int kBoneUsedByVertexMask = 0x0003FC00;
    if ((boneMask & kBoneUsedByVertexMask) != 0 && RtxOptions::tf2SetupBonesFullVertexMask())
      boneMask |= kBoneUsedByVertexMask;
    return g_setupBonesOrig(thisptr, pBoneToWorld, nMaxBones, boneMask, curTime);
  }
  static bool setupBonesInstallHook() {
    HMODULE cl = GetModuleHandleA("client.dll");
    if (cl == nullptr)
      return false;                                  // retry until client.dll is loaded

    const uintptr_t fn = EngineSymbols::resolve(tf2sym::kSetupBonesEntry);
    if (fn == 0)
      return true;                                   // disabled, logged once

    uint8_t* csb = reinterpret_cast<uint8_t*>(fn);
    if (!studioMemReadable(csb, 5))
      return false;
    // We steal the first instruction, so its ENCODING still has to be the one
    // we can relocate: 44 89 44 24 <disp8> (mov [rsp+disp8], r8d), a
    // self-contained rsp-relative 5-byte insn with no RIP fixups. The resolver
    // proves we are at a function entry; this proves the entry is stealable.
    if (!(csb[0] == 0x44 && csb[1] == 0x89 && csb[2] == 0x44 && csb[3] == 0x24)) {
      Logger::warn(str::format(
        "[SetupBoneMask] entry 0x", std::hex, fn, " does not start with a "
        "relocatable 5-byte spill: ",
        uint32_t(csb[0]), " ", uint32_t(csb[1]), " ", uint32_t(csb[2]), " ",
        uint32_t(csb[3]), std::dec, "; abort"));
      return true;                                   // permanent abort (don't retry)
    }
    const int stolenLen = 5;

    // 4KB exec page within +-2GB (E9 reach): [0..15] trampoline, [0x20..] island.
    uint8_t* page = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && page == nullptr; step += 0x10000)
      for (int dir = 0; dir < 2 && page == nullptr; ++dir) {
        void* hint  = reinterpret_cast<void*>(dir == 0 ? fn - step : fn + step);
        void* alloc = VirtualAlloc(hint, 4096, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (alloc == nullptr) continue;
        intptr_t d = reinterpret_cast<intptr_t>(alloc) - static_cast<intptr_t>(fn);
        if (d > -0x7FFF0000 && d < 0x7FFF0000) page = static_cast<uint8_t*>(alloc);
        else VirtualFree(alloc, 0, MEM_RELEASE);
      }
    if (page == nullptr) {
      Logger::warn("[SetupBoneMask] no trampoline page within +-2GB; abort");
      return true;
    }

    // Trampoline: stolen prologue bytes, then E9 -> fn+stolenLen (the original).
    uint8_t* tramp = page;
    std::memcpy(tramp, csb, stolenLen);
    tramp[stolenLen] = 0xE9;
    { int32_t d = static_cast<int32_t>(static_cast<intptr_t>(fn + stolenLen) -
                  static_cast<intptr_t>(reinterpret_cast<uintptr_t>(tramp) + stolenLen + 5));
      std::memcpy(tramp + stolenLen + 1, &d, 4); }
    g_setupBonesOrig = reinterpret_cast<SetupBones_t>(tramp);

    // Island: jmp qword ptr [rip+0]; dq setupBonesWrapper (reaches the remix DLL
    // even if it is >2GB from client.dll).
    uint8_t* island = page + 0x20;
    island[0] = 0xFF; island[1] = 0x25;
    { int32_t z = 0; std::memcpy(island + 2, &z, 4); }
    { uint64_t w = reinterpret_cast<uint64_t>(&setupBonesWrapper); std::memcpy(island + 6, &w, 8); }
    FlushInstructionCache(GetCurrentProcess(), page, 4096);

    // Patch fn[0..5): E9 rel32 -> island.
    DWORD op = 0;
    if (!VirtualProtect(csb, 5, PAGE_EXECUTE_READWRITE, &op)) {
      Logger::warn("[SetupBoneMask] VirtualProtect failed; abort");
      VirtualFree(page, 0, MEM_RELEASE);
      return true;
    }
    csb[0] = 0xE9;
    { int32_t d = static_cast<int32_t>(reinterpret_cast<intptr_t>(island) -
                  static_cast<intptr_t>(fn + 5));
      std::memcpy(csb + 1, &d, 4); }
    DWORD tmp = 0;
    VirtualProtect(csb, 5, op, &tmp);
    FlushInstructionCache(GetCurrentProcess(), csb, 5);
    g_setupBonesPage = page;
    Logger::warn(str::format(
      "[SetupBoneMask] installed: fn=0x", std::hex, fn,
      " tramp=0x", reinterpret_cast<uintptr_t>(tramp),
      " island=0x", reinterpret_cast<uintptr_t>(island), std::dec));
    return true;
  }

  // TOMBSTONE â€” palette-hash naming bridge (g_boneNameByHash + quantBoneHash),
  // REMOVED 2026-06-12. The idea was: hash the first bones' world translations
  // at a studiorender producer, stash the model name keyed by that hash, look it
  // up at [SkinAABB] by hashing dxvk's pBoneMatrices. It CANNOT work: the
  // producer P+16 is the FULL skeleton palette in skeleton order; the consumer
  // pBoneMatrices is the PER-MESH hardware-remapped SUBSET in mesh-local order.
  // 0 of 53x6343 hashes ever matched, for any model (the first-12 bones differ
  // structurally). See reference_palette_hash_bridge_dead. Deferred studio draws
  // are named by [MatBind] (matsys Bind slot-0x80). Do NOT re-add this.

  // ============================================================
  // TOMBSTONE â€” [DefName] Move A (studioDefNameWrapper/defNameInstallHook),
  // REMOVED 2026-06-12. It wrapped studiorender sub_1800124E0 (call-site
  // 0x1232F) to stash (quantBoneHash(P+16) -> material) into g_boneNameByHash.
  // DEAD for two independent reasons proven by [DefName] logs:
  //   1. sub_1800124E0 (Path A) is the DEPTH pass â€” every material through it is
  //      depth\... / code_private\depth_shadow; the ship's COLOR material is not
  //      here.
  //   2. Even on the color pass, the palette-hash bridge never correlates
  //      (producer = full skeleton palette, consumer = per-mesh remapped subset;
  //      0 of 53x6343 hashes matched). See reference_palette_hash_bridge_dead.
  // Naming is done by [MatBind] (matsys Bind slot-0x80). Do NOT re-add a
  // bone-palette-hash naming bridge on any studiorender path.
  // ============================================================

  // Per-thread draw counter, defined in d3d11_context.cpp. See the note there for
  // why this is thread-local rather than one of the g_d3d11Draw* globals.
  extern thread_local uint32_t t_d3d11DrawTls;

  // The one cull of the game's that is taken out: what is out of view among the objects that move. They are known by the
  // game drawing them, and out of view they still cast shadows, light and reflections. The level and its props come from
  // the engine's own lists, so the game may cull those as it likes.
  // The cull of the shadow views is the game's again: nothing is drawn for those (switchGameDrawing).
  // Two are in the cull functions themselves, which tables of pointers reach as well. All a function does is
  // clear bits of its caller's list, so jumping over that makes it do nothing. The bytes must match, or nothing is written.
  struct CullOffSite {
    uint8_t len;
    uint8_t orig[6], patch[6];
    const char* what;
  };
  static const CullOffSite kCullOffSites[] = {
    // The engine's list of all that moves, in the areas that can be seen or not. Those that can't are asked one by one whether
    // they are to be drawn all the same: now the answer is not looked at.
    { 2, { 0x74, 0xC5 }, { 0x90, 0x90 }, "the whole list: no jump over what stands where the map says nothing is seen" },
    { 5, { 0xE8, 0x2E, 0x14, 0x00, 0x00 }, { 0x0F, 0x1F, 0x44, 0x00, 0x00 }, "main view: no call of the cull" },
    { 6, { 0x0F, 0x84, 0x3C, 0xFF, 0xFF, 0xFF }, { 0xE9, 0x3D, 0xFF, 0xFF, 0xFF, 0x90 }, "four at a time: jz -> jmp over the bit clear" },
    { 2, { 0x75, 0xC3 }, { 0xEB, 0xC3 }, "one at a time: jnz -> jmp over the bit clear" },
  };
  static constexpr size_t kCullOffSiteCount = std::size(kCullOffSites);
  static_assert(std::size(tf2sym::kCullOffSymbols) == kCullOffSiteCount, "kCullOffSymbols must match kCullOffSites row for row");

  // Write `src` over the site. Caller has already decided direction; this only
  // does the verify + VirtualProtect + FlushInstructionCache dance.
  static bool cullOffWrite(uintptr_t addr, const uint8_t* expect, const uint8_t* src, uint32_t len) {
    if (!studioMemReadable(reinterpret_cast<void*>(addr), len))
      return false;
    if (std::memcmp(reinterpret_cast<const void*>(addr), expect, len) != 0)
      return false;
    DWORD op = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(addr), len, PAGE_EXECUTE_READWRITE, &op))
      return false;
    std::memcpy(reinterpret_cast<void*>(addr), src, len);
    DWORD tmp = 0;
    VirtualProtect(reinterpret_cast<void*>(addr), len, op, &tmp);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(addr), len);
    return true;
  }

  // ============================================================
  // [GapSampler] — RIP-histogram sampling profiler for the game's present
  // thread.
  //
  // WHY (2026-08-06): [Perf.Boundary]/[Perf.Gap] measure ~70 ms/frame of game
  // CPU AFTER Present exit and BEFORE the next D3D11 call, and the F8
  // [CullOffAB] A/B proved it INDEPENDENT of every cull site (abMode 0/1/2
  // all ~120 ms frames, afterQueryEnd ~70 ms in 6 chunks). No D3D11-side
  // timer can see into that gap — the thread is outside our layer — so
  // sample it: suspend the present thread every ~2 ms, read RIP, resume,
  // histogram by module+RVA. RVAs resolve directly in the client/engine IDBs
  // (preferred base 0x180000000: IDB addr = base + RVA).
  //
  // SAFETY RULES, each load-bearing:
  //  - NOTHING is allocated, formatted, or logged between Suspend and Resume.
  //    The suspended thread may hold the CRT heap lock or the logger mutex;
  //    touching either from here would deadlock the game. The only work in
  //    the suspended window is GetThreadContext into a stack CONTEXT.
  //  - The module snapshot (Toolhelp) is refreshed OUTSIDE the suspend, on
  //    this thread, at most every 10 s. client.dll can unload on quit — a
  //    stale snapshot mislabels at worst one flush window.
  //  - Sample cost on the target is two kernel transitions (~microseconds)
  //    every 2 ms: ~0.2% overhead, far under the noise floor.
  // ============================================================
  // NV-DXVK [CpuCalib]: forward declaration. The definition sits next to the
  // [Perf.SdThreads] stall math that first needed it (~line 8404); the census
  // below needs the same measured rate to turn cycles into milliseconds, and
  // this TU defines it later.
  static int64_t getCalibratedCyclesPerUs();

  // ============================================================
  // [ThreadCensus] - per-thread busy/blocked census for the WHOLE process.
  //
  // WHY (2026-08-06). [Perf.Busy] puts the presenting thread at 66.6 ms
  // BLOCKED of a 102.3 ms frame. [Perf.CondWait], which times the wait from
  // inside the wait, rules out every DXVK condition variable (<=0.13 ms/frame
  // across three builds). Only materialsystem_dx11.dll and tier0.dll import
  // SleepConditionVariableSRW (verified from their import tables). So the
  // frame thread is asleep on the ENGINE's condvar, waiting for engine
  // threads - and [GapSampler] only ever targets g_presentTid, so the other
  // side of that wait has never been measured.
  //
  // This deliberately answers a NARROWER question than a RIP histogram, and
  // one that has to come first: during those 66 ms, is any thread RUNNING?
  //   something pegged -> that thread is the critical path, and the sampler
  //                       should be pointed at it next
  //   nothing running  -> nobody is computing, so the frame is paced by a
  //                       wait chain or a throttle, and hunting for expensive
  //                       code anywhere is the wrong search entirely
  // Those two answers send the next session in opposite directions, which is
  // why this is worth its own instrument rather than another histogram.
  //
  // WHY CYCLES, NOT SAMPLES. QueryThreadCycleTime returns a CUMULATIVE
  // per-thread cycle count and needs no suspension, no stack walk and no
  // unwind data - it is a handle read. Deltas across a poll interval are
  // therefore EXACT rather than sampled: a thread that ran 3 ms in the
  // interval reports 3 ms whether we polled once or a thousand times. That is
  // why this can poll at 250 ms where the RIP sampler needs 2 ms, and why it
  // can cover every thread in the process at a cost that does not grow with
  // accuracy.
  //
  // SAFETY. Nothing here suspends a thread, so none of the SuspendThread
  // rules governing the sampler below apply. The only calls made against a
  // foreign thread are QueryThreadCycleTime, GetThreadDescription and
  // NtQueryInformationThread(ThreadQuerySetWin32StartAddress) - all read-only
  // and none of which block the target. Both of the latter two are resolved
  // by GetProcAddress and simply skipped if absent, so this cannot fail to
  // build or run on a machine that lacks them.
  //
  // UNITS: ms of CPU per SECOND of wall, per thread. Frame-count free, so the
  // sampler thread needs no access to the frame counter; 1000 ms/s is exactly
  // one core saturated.
  // ============================================================
  namespace {
    std::atomic<bool> g_gapSamplerStarted { false };

    constexpr uint32_t kCensusMaxThreads  = 192;
    constexpr uint64_t kCensusPollMs      = 250;
    // ThreadQuerySetWin32StartAddress. Names the DLL that OWNS a thread, which
    // is what distinguishes an engine worker from one of ours when the engine
    // has not set a thread description.
    constexpr ULONG    kThreadStartAddrInfo = 9;

    struct CensusThread {
      uint32_t  tid       = 0;
      HANDLE    h         = nullptr;
      uint64_t  lastCyc   = 0;
      uint64_t  accCyc    = 0;
      bool      haveLast  = false;
      // Sweep mark for the re-enumeration below. A real field rather than a
      // spare bit in tid: nothing documents the top bit of a Windows thread id
      // as free, and a census that silently dropped a thread would be
      // indistinguishable from one that found it idle - the exact confusion
      // this instrument exists to avoid.
      bool      alive     = false;
      uintptr_t startAddr = 0;
      char      name[40]  = {};
    };

    using PFN_GetThreadDescription = HRESULT (WINAPI*)(HANDLE, PWSTR*);
    using PFN_NtQueryInfoThread    = LONG (NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);

    // Resolved once on the sampler thread, never on a hot path.
    PFN_GetThreadDescription censusGetThreadDesc() {
      static const PFN_GetThreadDescription s_fn = []() -> PFN_GetThreadDescription {
        if (HMODULE k = GetModuleHandleA("kernel32.dll"))
          return reinterpret_cast<PFN_GetThreadDescription>(
            reinterpret_cast<void*>(GetProcAddress(k, "GetThreadDescription")));
        return nullptr;
      }();
      return s_fn;
    }

    // NV-DXVK [GapSampler]: resolve a thread by the name it registered with
    // SetThreadDescription (util_env.cpp setThreadName uses exactly that, which
    // is why "dxvk-cs" shows up in [ThreadCensus]). Substring, case-insensitive.
    //
    // BY NAME, NOT BY TID, on purpose: thread ids change every run, so a tid in
    // rtx.conf would silently sample an unrelated thread - or nothing - the next
    // time the game starts, and a RIP histogram of the wrong thread looks
    // exactly like a RIP histogram of the right one.
    //
    // Returns 0 if no thread matches, which the caller treats as "fall back to
    // the present thread" rather than "sample nothing": a typo'd name should
    // degrade to the old behaviour, and the target is printed on the
    // [GapSampler] line so a mismatch is visible rather than silent.
    uint32_t censusFindThreadByName(const char* want) {
      if (want == nullptr || want[0] == '\0')
        return 0;
      auto fnDesc = censusGetThreadDesc();
      if (fnDesc == nullptr)
        return 0;

      uint32_t   found  = 0;
      const DWORD ownPid = GetCurrentProcessId();
      HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
      if (snap == INVALID_HANDLE_VALUE)
        return 0;

      THREADENTRY32 te = {};
      te.dwSize = sizeof(te);
      if (Thread32First(snap, &te)) {
        do {
          if (te.th32OwnerProcessID != ownPid)
            continue;
          HANDLE h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, te.th32ThreadID);
          if (h == nullptr)
            continue;
          PWSTR desc = nullptr;
          if (SUCCEEDED(fnDesc(h, &desc)) && desc != nullptr) {
            char nm[64] = {};
            for (uint32_t i = 0; i < 63 && desc[i] != L'\0'; ++i)
              nm[i] = char(desc[i] & 0x7F);
            LocalFree(desc);
            // Case-insensitive substring, so "dxvk-cs" matches whatever
            // decoration a future DXVK might add around it.
            const size_t nl = strlen(nm), wl = strlen(want);
            if (wl != 0 && nl >= wl) {
              for (size_t s = 0; s + wl <= nl; ++s) {
                if (::_strnicmp(nm + s, want, wl) == 0) { found = te.th32ThreadID; break; }
              }
            }
          }
          CloseHandle(h);
          if (found != 0)
            break;
        } while (Thread32Next(snap, &te));
      }
      CloseHandle(snap);
      return found;
    }

    PFN_NtQueryInfoThread censusNtQueryInfoThread() {
      static const PFN_NtQueryInfoThread s_fn = []() -> PFN_NtQueryInfoThread {
        if (HMODULE n = GetModuleHandleA("ntdll.dll"))
          return reinterpret_cast<PFN_NtQueryInfoThread>(
            reinterpret_cast<void*>(GetProcAddress(n, "NtQueryInformationThread")));
        return nullptr;
      }();
      return s_fn;
    }

    void gapSamplerThread() {
      struct GapMod { uintptr_t base, end; char name[48]; };
      std::vector<GapMod>    gapMods;
      std::vector<uintptr_t> gapRips;
      std::vector<uintptr_t> gapCallers;    // [RSP] — the syscall stub's caller
      std::vector<uintptr_t> gapCallers2;   // one frame further — the real caller
      gapRips.reserve(8192);
      gapCallers.reserve(8192);
      gapCallers2.reserve(8192);
      uint64_t lastFlushMs = GetTickCount64(), lastModsMs = 0;
      HANDLE   hTarget = nullptr;
      uint32_t hTargetTid = 0;

      // [GapSampler] target resolution state. samplerNamedTid == 0 means "no
      // named target resolved", which the sampler reads as "use the present
      // thread" - the behaviour this instrument shipped with.
      uint32_t samplerNamedTid      = 0;
      uint64_t samplerTargetMs      = 0;
      char     samplerTargetName[64] = {};

      // [ThreadCensus] state. Owned entirely by this thread; no other thread
      // reads or writes it, so none of it needs synchronisation.
      std::vector<CensusThread> census;
      uint64_t censusLastPollMs  = 0;
      uint64_t censusLastEnumMs  = 0;
      uint64_t censusWindowMs    = GetTickCount64();

      for (;;) {
        ::Sleep(2);
        const bool sampOn   = RtxOptions::perfGapSampler();
        const bool censusOn = RtxOptions::perfThreadCensus();
        if (!sampOn && !censusOn) {
          ::Sleep(250);
          continue;
        }
        const uint64_t tickMs = GetTickCount64();

        // ---- [ThreadCensus] poll. No suspension; cycle deltas are exact. ----
        if (censusOn && tickMs - censusLastPollMs >= kCensusPollMs) {
          censusLastPollMs = tickMs;

          // Re-enumerate periodically: engine workers come and go, and a dead
          // tid whose handle still opens would otherwise keep reporting its
          // final delta forever. Threads created between enumerations are
          // simply picked up late; their first poll seeds lastCyc and
          // contributes nothing, which is why haveLast exists.
          if (census.empty() || tickMs - censusLastEnumMs > 2000) {
            censusLastEnumMs = tickMs;
            for (auto& t : census)
              t.alive = false;                  // cleared here, set by the sweep

            HANDLE tsnap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if (tsnap != INVALID_HANDLE_VALUE) {
              THREADENTRY32 te = {};
              te.dwSize = sizeof(te);
              const DWORD ownPid = GetCurrentProcessId();
              const DWORD selfTid = GetCurrentThreadId();
              if (Thread32First(tsnap, &te)) {
                do {
                  if (te.th32OwnerProcessID != ownPid)
                    continue;
                  if (te.th32ThreadID == selfTid)
                    continue;               // never census the sampler itself
                  bool found = false;
                  for (auto& t : census) {
                    if (t.tid == te.th32ThreadID) {
                      t.alive = true;
                      found = true;
                      break;
                    }
                  }
                  if (found || census.size() >= kCensusMaxThreads)
                    continue;

                  CensusThread nt = {};
                  nt.tid   = te.th32ThreadID;
                  nt.alive = true;
                  // LIMITED_INFORMATION is enough for QueryThreadCycleTime and
                  // GetThreadDescription and is always grantable within our own
                  // process; the start address needs the wider right, so try it
                  // first and fall back rather than losing the thread entirely.
                  nt.h = OpenThread(THREAD_QUERY_INFORMATION, FALSE, nt.tid);
                  const bool wide = nt.h != nullptr;
                  if (nt.h == nullptr)
                    nt.h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, FALSE, nt.tid);
                  if (nt.h == nullptr)
                    continue;

                  if (auto fnDesc = censusGetThreadDesc()) {
                    PWSTR desc = nullptr;
                    if (SUCCEEDED(fnDesc(nt.h, &desc)) && desc != nullptr) {
                      for (uint32_t i = 0; i < 39 && desc[i] != L'\0'; ++i)
                        nt.name[i] = char(desc[i] & 0x7F);
                      LocalFree(desc);
                    }
                  }
                  if (wide) {
                    if (auto fnQ = censusNtQueryInfoThread()) {
                      PVOID sa = nullptr;
                      if (fnQ(nt.h, kThreadStartAddrInfo, &sa, sizeof(sa), nullptr) >= 0)
                        nt.startAddr = uintptr_t(sa);
                    }
                  }
                  census.push_back(nt);
                } while (Thread32Next(tsnap, &te));
              }
              CloseHandle(tsnap);
            }

            // Drop threads that did not survive the sweep.
            for (size_t i = census.size(); i-- > 0; ) {
              if (!census[i].alive) {
                if (census[i].h != nullptr)
                  CloseHandle(census[i].h);
                census.erase(census.begin() + ptrdiff_t(i));
              }
            }
          }

          for (auto& t : census) {
            uint64_t c = 0;
            if (t.h == nullptr || !QueryThreadCycleTime(t.h, &c))
              continue;
            if (t.haveLast && c >= t.lastCyc)
              t.accCyc += c - t.lastCyc;
            t.lastCyc  = c;
            t.haveLast = true;
          }
        }

        // Re-resolve the sampler's target every 2s: the named thread may not
        // exist yet when the sampler starts (dxvk-cs is created with the
        // device), and it must not be cached across a device recreate.
        if (sampOn && tickMs - samplerTargetMs >= 2000) {
          samplerTargetMs = tickMs;
          const std::string want = RtxOptions::perfGapSamplerThread();
          samplerNamedTid = want.empty() ? 0u : censusFindThreadByName(want.c_str());
          for (uint32_t i = 0; i < 63 && i < want.size(); ++i)
            samplerTargetName[i] = want[i];
          samplerTargetName[std::min<size_t>(63, want.size())] = '\0';
        }

        if (sampOn) do {
        // A named target that resolved wins; otherwise fall back to the present
        // thread, which is both the original behaviour and the safe answer for
        // a name that matched nothing.
        const uint32_t tid = samplerNamedTid != 0
          ? samplerNamedTid
          : vanish_diag::g_presentTid.load(std::memory_order_relaxed);
        if (tid == 0 || tid == uint32_t(GetCurrentThreadId()))
          break;
        if (tid != hTargetTid) {
          if (hTarget != nullptr)
            CloseHandle(hTarget);
          hTarget = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, FALSE, tid);
          hTargetTid = tid;
        }
        if (hTarget == nullptr)
          break;

        // --- suspended window: context capture ONLY ---
        uintptr_t rip = 0, rsp = 0;
        if (SuspendThread(hTarget) != DWORD(-1)) {
          CONTEXT ctx = {};
          ctx.ContextFlags = CONTEXT_CONTROL;   // includes Rip and Rsp
          if (GetThreadContext(hTarget, &ctx)) {
            rip = uintptr_t(ctx.Rip);
            rsp = uintptr_t(ctx.Rsp);
          }
          ResumeThread(hTarget);
        }
        // --- end suspended window ---
        if (rip != 0 && gapRips.size() < 65536)
          gapRips.push_back(rip);

        // CALLER of a syscall. A Windows x64 syscall stub is
        //   mov r10,rcx / mov eax,SSN / test / jne / syscall / ret
        // and it never touches RSP, so while the thread is inside the
        // syscall [RSP] still holds the RETURN ADDRESS into whoever called
        // the stub — one 8-byte read names them, with no stack walk and no
        // unwind data. Detect "in a stub" by pattern rather than by address:
        // the two bytes at RIP-2 are 0F 05 (syscall) for the post-syscall
        // RIP, which is where a sampled in-kernel thread parks.
        // Read AFTER Resume: the memory is our own process and the frame is
        // still live (the syscall has not returned), so this needs no lock
        // and nothing is done inside the suspended window.
        if (rip > 2 && rsp != 0 && gapCallers.size() < 65536) {
          const uint8_t* pc = reinterpret_cast<const uint8_t*>(rip - 2);
          if (!IsBadReadPtr(pc, 2) && pc[0] == 0x0F && pc[1] == 0x05) {
            const uintptr_t* sp = reinterpret_cast<const uintptr_t*>(rsp);
            if (!IsBadReadPtr(sp, sizeof(uintptr_t)))
              gapCallers.push_back(*sp);
            // ONE FRAME FURTHER. [RSP] only names the stub's caller, which is
            // always the Win32 wrapper (KERNELBASE!VirtualQuery+0x30 was 94%
            // of samples) — that identifies the API, not the code paying for
            // it. The wrapper's own return address is somewhere in its frame,
            // so scan the next 64 stack slots and take the first value that
            // maps into a module OTHER than ntdll/KERNELBASE: that is the
            // application code that called VirtualQuery. Heuristic by nature
            // (a stale pointer in a dead slot can alias), but over thousands
            // of samples the real caller dominates the histogram, and every
            // read is a plain load from our own live stack — no unwind data,
            // no lock, nothing inside the suspended window.
            for (uint32_t s = 1; s <= 64; ++s) {
              const uintptr_t* slot = reinterpret_cast<const uintptr_t*>(rsp + s * sizeof(uintptr_t));
              if (IsBadReadPtr(slot, sizeof(uintptr_t)))
                break;
              const uintptr_t v = *slot;
              if (v < 0x10000)
                continue;
              const GapMod* m = nullptr;
              for (const auto& mm : gapMods) {
                if (v >= mm.base && v < mm.end) { m = &mm; break; }
              }
              if (m == nullptr)
                continue;
              if (::_stricmp(m->name, "ntdll.dll") == 0 || ::_stricmp(m->name, "KERNELBASE.dll") == 0)
                continue;                       // still inside the wrapper chain
              // MUST look like a RETURN address, i.e. be immediately preceded
              // by a call. Without this the scan reports whatever stale
              // pointer sits in a dead stack slot: the first run of this probe
              // put 75% on client.dll+0x1748000, which is not code at all —
              // it is the portal-table DATA region (qword_181748CF8 lives
              // there) and is page-aligned, the giveaway. Accept only the
              // three call encodings that can precede a return address:
              //   E8 rel32            -> 5 bytes back
              //   FF 15 disp32        -> 6 bytes back (call [rip+d])
              //   FF D0..D7 / 41 FF D*-> 2-3 bytes back (call reg)
              const uint8_t* r = reinterpret_cast<const uint8_t*>(v);
              if (IsBadReadPtr(r - 8, 8))
                continue;
              const bool isRet =
                   (r[-5] == 0xE8)
                || (r[-6] == 0xFF && r[-5] == 0x15)
                || (r[-2] == 0xFF && (r[-1] & 0xF8) == 0xD0)
                || (r[-3] == 0x41 && r[-2] == 0xFF && (r[-1] & 0xF8) == 0xD0);
              if (!isRet)
                continue;
              gapCallers2.push_back(v);
              break;
            }
          }
        }
        } while (false);   // end of the sampOn block

        const uint64_t nowMs = GetTickCount64();
        if (gapMods.empty() || nowMs - lastModsMs > 10000) {
          lastModsMs = nowMs;
          gapMods.clear();
          HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE, 0);
          if (snap != INVALID_HANDLE_VALUE) {
            MODULEENTRY32W me = {};
            me.dwSize = sizeof(me);
            if (Module32FirstW(snap, &me)) {
              do {
                GapMod m = {};
                m.base = uintptr_t(me.modBaseAddr);
                m.end  = m.base + me.modBaseSize;
                // narrow the wide module name, ASCII-only is fine for DLLs
                for (uint32_t i = 0; i < 47 && me.szModule[i] != L'\0'; ++i)
                  m.name[i] = char(me.szModule[i] & 0x7F);
                gapMods.push_back(m);
              } while (Module32NextW(snap, &me));
            }
            CloseHandle(snap);
          }
        }

        // The census emits even when the RIP sampler collected nothing (it is
        // valid to run the census alone), so the flush can no longer require a
        // non-empty gapRips - the sampler line guards on that itself below.
        if (nowMs - lastFlushMs >= 5000 && (!gapRips.empty() || censusOn)) {
          lastFlushMs = nowMs;
          if (!gapRips.empty()) {
          // Aggregate per module and per 16-byte RVA bucket. 2026-08-06: was
          // 256, which was too coarse at the top hit — ntdll's syscall stubs
          // are 16 bytes apart, so a 256-byte bucket merged ~16 DIFFERENT
          // syscalls into one line (the 69% bucket at ntdll+0x160400 spans
          // ZwCreateKey..NtOpenProcess and cannot name which). 16 bytes names
          // the stub exactly; resolve against the module's export table
          // (nearest export at or below the RVA).
          std::unordered_map<std::string, uint32_t> perMod;
          std::unordered_map<std::string, uint32_t> perBucket;
          uint32_t unknown = 0;
          for (const uintptr_t r : gapRips) {
            const GapMod* hit = nullptr;
            for (const auto& m : gapMods) {
              if (r >= m.base && r < m.end) { hit = &m; break; }
            }
            if (hit == nullptr) { ++unknown; continue; }
            perMod[hit->name] += 1;
            perBucket[str::format(hit->name, "+0x", std::hex, uintptr_t(r - hit->base) & ~uintptr_t(0xF))] += 1;
          }
          std::vector<std::pair<std::string, uint32_t>> mods(perMod.begin(), perMod.end());
          std::sort(mods.begin(), mods.end(), [](auto& a, auto& b) { return a.second > b.second; });
          std::vector<std::pair<std::string, uint32_t>> buckets(perBucket.begin(), perBucket.end());
          std::sort(buckets.begin(), buckets.end(), [](auto& a, auto& b) { return a.second > b.second; });

          // Syscall CALLERS — the line that names who is making the call.
          std::unordered_map<std::string, uint32_t> perCaller;
          for (const uintptr_t r : gapCallers) {
            const GapMod* hit = nullptr;
            for (const auto& m : gapMods) {
              if (r >= m.base && r < m.end) { hit = &m; break; }
            }
            perCaller[hit ? str::format(hit->name, "+0x", std::hex, uintptr_t(r - hit->base) & ~uintptr_t(0xF))
                          : std::string("<unmapped>")] += 1;
          }
          std::vector<std::pair<std::string, uint32_t>> callers(perCaller.begin(), perCaller.end());
          std::sort(callers.begin(), callers.end(), [](auto& a, auto& b) { return a.second > b.second; });

          std::unordered_map<std::string, uint32_t> perCaller2;
          for (const uintptr_t r : gapCallers2) {
            const GapMod* hit = nullptr;
            for (const auto& m : gapMods) {
              if (r >= m.base && r < m.end) { hit = &m; break; }
            }
            perCaller2[hit ? str::format(hit->name, "+0x", std::hex, uintptr_t(r - hit->base) & ~uintptr_t(0xF))
                           : std::string("<unmapped>")] += 1;
          }
          std::vector<std::pair<std::string, uint32_t>> callers2(perCaller2.begin(), perCaller2.end());
          std::sort(callers2.begin(), callers2.end(), [](auto& a, auto& b) { return a.second > b.second; });

          std::ostringstream line;
          // Name the TARGET on every line. Without it a histogram of dxvk-cs is
          // indistinguishable from one of the present thread, and the whole
          // point of retargeting is that they answer different questions.
          line << "[GapSampler] target="
               << (samplerNamedTid != 0
                     ? str::format(samplerTargetName, "(tid=", samplerNamedTid, ")")
                     : (samplerTargetName[0] != '\0'
                          ? str::format(samplerTargetName, "(NOT FOUND -> present)")
                          : std::string("present")))
               << " samples=" << gapRips.size() << " unknown=" << unknown << " mods:";
          for (size_t i = 0; i < mods.size() && i < 8; ++i)
            line << " " << mods[i].first << "=" << (mods[i].second * 100u) / uint32_t(gapRips.size()) << "%";
          line << " | top:";
          for (size_t i = 0; i < buckets.size() && i < 8; ++i)
            line << " " << buckets[i].first << "=" << buckets[i].second;
          line << " | syscallCallers(n=" << gapCallers.size() << "):";
          for (size_t i = 0; i < callers.size() && i < 5; ++i)
            line << " " << callers[i].first << "=" << callers[i].second;
          line << " | APPcallers(n=" << gapCallers2.size() << "):";
          for (size_t i = 0; i < callers2.size() && i < 10; ++i)
            line << " " << callers2[i].first << "=" << callers2[i].second;
          Logger::warn(line.str());
          gapRips.clear();
          gapCallers.clear();
          gapCallers2.clear();
          }   // end of the "sampler had samples" block

          // ---- [ThreadCensus] ----
          // Read busySum FIRST and read it against the frame time. It is the
          // total CPU the whole process actually executed, as a percentage of
          // ONE core. If the frame is ~102 ms and busySum is small, then no
          // thread is computing during the block and the frame is paced by a
          // wait chain or a throttle - in which case looking for expensive
          // code, anywhere, is the wrong search. If instead one thread sits
          // near 100%, that thread is the critical path and the RIP sampler
          // should be pointed at it next.
          if (censusOn && !census.empty()) {
            const uint64_t winMs = (nowMs > censusWindowMs) ? (nowMs - censusWindowMs) : 1u;
            censusWindowMs = nowMs;
            const int64_t cyPerUs = getCalibratedCyclesPerUs();
            const double  winUs   = double(winMs) * 1000.0;

            struct CensusRow { const CensusThread* t; uint64_t cyc; };
            std::vector<CensusRow> rows;
            rows.reserve(census.size());
            uint64_t totalCyc = 0;
            for (auto& t : census) {
              rows.push_back(CensusRow { &t, t.accCyc });
              totalCyc += t.accCyc;
              t.accCyc = 0;                 // per-window, like every other counter here
            }
            std::sort(rows.begin(), rows.end(),
              [](const CensusRow& a, const CensusRow& b) { return a.cyc > b.cyc; });

            auto pctOf = [cyPerUs, winUs](uint64_t cyc) -> double {
              return (cyPerUs > 0 && winUs > 0.0)
                ? (double(cyc) / double(cyPerUs)) * 100.0 / winUs
                : 0.0;
            };

            uint32_t active = 0;
            for (const auto& r : rows) {
              if (pctOf(r.cyc) >= 5.0)
                ++active;
            }

            const uint32_t presentTid =
              vanish_diag::g_presentTid.load(std::memory_order_relaxed);

            std::ostringstream cl;
            cl << "[ThreadCensus] window=" << winMs << "ms threads=" << census.size()
               << " active(>=5%)=" << active
               << " busySum=" << pctOf(totalCyc) << "%core | top:";
            for (size_t i = 0; i < rows.size() && i < 14; ++i) {
              const double pct = pctOf(rows[i].cyc);
              if (pct < 0.1 && i >= 4)
                break;                      // stop once the tail is all idle
              const CensusThread* t    = rows[i].t;
              const uint32_t      rtid = t->tid;
              // Name the thread by its description if the engine set one
              // (tier0 does), else by the module that OWNS it - which is the
              // distinction that matters here: an engine worker vs one of ours.
              std::string who;
              if (t->name[0] != '\0') {
                who = t->name;
              } else if (t->startAddr != 0) {
                const GapMod* hit = nullptr;
                for (const auto& m : gapMods) {
                  if (t->startAddr >= m.base && t->startAddr < m.end) { hit = &m; break; }
                }
                who = hit
                  ? str::format(hit->name, "+0x", std::hex, uintptr_t(t->startAddr - hit->base), std::dec)
                  : std::string("?");
              } else {
                who = "?";
              }
              cl << " " << rtid << "[" << who << "]"
                 << (rtid == presentTid ? "(PRESENT)" : "") << "=" << pct << "%";
            }
            Logger::warn(cl.str());
          }
        }
      }
    }
  }

  // Called once per frame from EndFrame. Reconciles the live patch state with the
  // options, so any flag can be flipped at runtime and the engine code follows.
  // THE FRAME'S SHARED BONE BLOCK, MADE BIGGER.
  //
  // The engine packs every model's bones for a frame into one 8,192-bone buffer and
  // gives a model that does not fit slot 0, i.e. some other model's bones. With
  // engine culling that never happens. With it off the training room asks for
  // 10,528, so the player's body, arms and gun, drawn last, were posed with
  // Lastimosa's skeleton. Give the engine a 32,768-bone buffer instead: the same
  // objects it creates itself, put in its own tables, plus a longer view table for
  // the two places that index it. A start slot is a uint16, so 65,535 is the ceiling.
  static constexpr uint32_t kBoneBlockOld   = 8192u;
  static constexpr uint32_t kBoneBlockBones = 32768u;
  static constexpr uint32_t kBoneBlockBytes = kBoneBlockBones * 48u;

  // True while the engine is using the bigger block. Called every frame from EndFrame,
  // the thread the engine binds and uploads on; past the first time it is one compare,
  // which also catches the engine re-creating its own buffers.
  static bool growBoneBlock(ID3D11DeviceContext* ctx) {
    constexpr uint32_t kViews    = kBoneBlockBones / 16u;   // per buffer, was 512
    constexpr uint32_t kOldViews = kBoneBlockOld / 16u;
    static ID3D11Buffer**             s_bufs   = nullptr;   // the engine's three buffers
    static ID3D11ShaderResourceView** s_oldTab = nullptr;   // the engine's view table
    static ID3D11ShaderResourceView** s_newTab = nullptr;
    static ID3D11Buffer*              s_mine   = nullptr;
    static bool                       s_failed = false;
    if (s_failed) return false;
    if (s_mine != nullptr && (s_bufs[0] == s_mine || s_bufs[0] == nullptr)) return true;

    static uintptr_t s_limit = 0, s_bind[2] = {};
    // Offsets into the two bind matches: view index, view shift, table address, shift.
    static constexpr uint32_t kIndex = 12u, kShift1 = 40u;
    static constexpr uint32_t kTable[2] = { 102u, 96u }, kShift2[2] = { 140u, 134u };
    auto fail = [](const char* why) {
      s_failed = true;
      Logger::warn(str::format("[BoneBlock] ", why, " -- the engine keeps its 8192-bone block"));
      return false;
    };
    auto i32 = [](uintptr_t at) { int32_t v; std::memcpy(&v, reinterpret_cast<const void*>(at), 4); return v; };
    if (s_bufs == nullptr) {
      EngineSymbols::ModuleView view;
      if (!EngineSymbols::queryModule("materialsystem_dx11.dll", view)) return false;   // retry next frame
      s_limit   = EngineSymbols::resolve(tf2sym::kBoneBlockLimit);
      s_bind[0] = EngineSymbols::resolve(tf2sym::kBoneBlockBindStart);
      s_bind[1] = EngineSymbols::resolve(tf2sym::kBoneBlockBindPalette);
      const uintptr_t upload = EngineSymbols::resolve(tf2sym::kBoneBlockUpload);
      if (!s_limit || !s_bind[0] || !s_bind[1] || !upload) return fail("engine code not found");
      // Both binds hold the globals' base in rsi, and name the table twice each.
      const uintptr_t base = s_bind[0] + 23u + i32(s_bind[0] + 19u);
      const uintptr_t tab  = base + i32(s_bind[0] + kTable[0]);
      if (base != s_bind[1] + 23u + i32(s_bind[1] + 19u) || tab != base + i32(s_bind[1] + kTable[1])
          || tab != base + intptr_t(i32(s_bind[0] + kIndex)) * 8 || tab != base + intptr_t(i32(s_bind[1] + kIndex)) * 8
          || (base & 7u) != 0 || !studioMemReadable(reinterpret_cast<void*>(tab), kOldViews * 3u * 8u)
          || !studioMemReadable(reinterpret_cast<void*>(base + i32(upload + 4u)), 24u))
        return fail("tables do not agree");
      s_bufs   = reinterpret_cast<ID3D11Buffer**>(base + i32(upload + 4u));
      s_oldTab = reinterpret_cast<ID3D11ShaderResourceView**>(tab);
    }
    if (!s_bufs[0] || !s_bufs[1] || !s_bufs[2]) return false;                           // not created yet

    D3D11_BUFFER_DESC desc = {};
    s_bufs[0]->GetDesc(&desc);
    if (desc.ByteWidth != kBoneBlockOld * 48u || desc.StructureByteStride != 48u) return fail("unexpected buffer");
    desc.ByteWidth = kBoneBlockBytes;
    Com<ID3D11Device> dev;
    ctx->GetDevice(&dev);
    Com<ID3D11Buffer> bufs[3];
    std::vector<Com<ID3D11ShaderResourceView>> views(kViews * 3u);
    for (uint32_t b = 0; b < 3u; ++b) {
      if (FAILED(dev->CreateBuffer(&desc, nullptr, &bufs[b]))) return fail("buffer not created");
      for (uint32_t v = 0; v < kViews; ++v) {
        D3D11_SHADER_RESOURCE_VIEW_DESC sd = {};                                         // as the engine makes them
        sd.ViewDimension       = D3D11_SRV_DIMENSION_BUFFER;
        sd.Buffer.FirstElement = v * 16u;
        sd.Buffer.NumElements  = kBoneBlockBones - v * 16u;
        if (FAILED(dev->CreateShaderResourceView(bufs[b].ptr(), &sd, &views[b * kViews + v]))) return fail("view not created");
      }
    }

    if (s_newTab == nullptr) {
      // The binds reach the table by a 32-bit distance, so it has to sit near the module.
      const uintptr_t base = s_bind[0] + 23u + i32(s_bind[0] + 19u);
      void* mem = nullptr;
      for (intptr_t step = 0x10000; step <= 0x40000000 && mem == nullptr; step += 0x10000)
        for (int dir = 0; dir < 2 && mem == nullptr; ++dir)
          mem = VirtualAlloc(reinterpret_cast<void*>(dir == 0 ? base - step : base + step), kViews * 3u * 8u,
                             MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
      const intptr_t dist = reinterpret_cast<intptr_t>(mem) - intptr_t(base);
      if (mem == nullptr || dist < -0x7FFF0000ll || dist > 0x7FFF0000ll) return fail("no memory near the module");
      s_newTab = static_cast<ID3D11ShaderResourceView**>(mem);
    }
    // The old objects are left alone, not released: Remix looks views up by address, so
    // a reused address would find the old answer. ponytail: 1.2 MB once per device.
    for (uint32_t i = 0; i < kViews * 3u; ++i) s_newTab[i] = views[i].ref();
    for (uint32_t b = 0; b < 3u; ++b) {
      s_bufs[b] = bufs[b].ref();
      for (uint32_t v = 0; v < kOldViews; ++v) s_oldTab[b * kOldViews + v] = views[b * kViews + v].ref();
    }
    s_mine = s_bufs[0];

    static bool s_patched = false;
    if (!s_patched) {
      const uintptr_t base = s_bind[0] + 23u + i32(s_bind[0] + 19u);
      const int32_t dist  = int32_t(reinterpret_cast<intptr_t>(s_newTab) - intptr_t(base));
      const int32_t index = dist / 8;
      const uint8_t shiftOld = 9u, shiftNew = 11u;
      static_assert(kViews == 1u << 11);
      auto put = [](uintptr_t at, const void* now, uint32_t len) {
        uint8_t was[4]; std::memcpy(was, reinterpret_cast<const void*>(at), len);
        return cullOffWrite(at, was, static_cast<const uint8_t*>(now), len);
      };
      bool ok = *reinterpret_cast<const uint8_t*>(s_bind[0] + kShift1) == shiftOld;
      for (uint32_t i = 0; i < 2u; ++i)
        ok = ok && put(s_bind[i] + kIndex, &index, 4u) && put(s_bind[i] + kShift1, &shiftNew, 1u)
                && put(s_bind[i] + kTable[i], &dist, 4u) && put(s_bind[i] + kShift2[i], &shiftNew, 1u);
      // The limit goes last: until then no start slot is past the old table's end.
      s_patched = ok && put(s_limit + 3u, &kBoneBlockBones, 4u);
      if (!s_patched) return fail("engine code not writable");
    }
    Logger::warn(str::format("[BoneBlock] the engine's bone block now holds ", kBoneBlockBones, " bones"));
    return true;
  }

  static void nativePropGatherInstall(uintptr_t site);

  static bool sceneNeedsNoDraws();   // it has the level, props and models from the engine

  // The passes of the game that only its own picture needs: the level itself, and in the sun's shadow maps and the depth
  // pass the level and the models. Not drawing them starts at the game, which then does not list, sort or record them either.
  // The game's own switches (console variables) do it, all but the level's: nothing reads r_drawworld.
  static void switchGameDrawing() {
    struct Switch { const char* name; int off; EngineSymbols::ConVarHandle at; int was = 0; };
    static Switch s_switches[] = { { "csm_world_shadows", 0 }, { "csm_renderable_shadows", 0 }, { "r_drawmodelsinzfill", 0 }, { "shadow_maxspotupdates", 0 } };
    static bool s_found = false, s_off = false;
    const bool off = sceneNeedsNoDraws();
    if (!std::exchange(s_found, true)) {
      EngineSymbols::ModuleView client;
      EngineSymbols::queryModule("client.dll", client);
      for (Switch& s : s_switches)
        Logger::info(str::format("[GameDraws] ", s.name, EngineSymbols::findConVar(client, s.name, s.at) ? str::format(" is ", *s.at.intValue) : std::string(" not found, left alone")));
    }
    if (off != s_off) {
      // The level: every range of its meshes is taken for an empty one. Leaving out R_DrawWorldMeshes as a whole hung the game:
      // it also starts the job that the next frame waits for, and keeps the textures streaming (2026-12-29).
      static const uintptr_t s_range = EngineSymbols::resolve(tf2sym::kLevelDrawRange);
      constexpr uint8_t kIfEmpty[] = { 0x0F, 0x84, 0xC7, 0x00, 0x00, 0x00 }, kAlways[] = { 0x90, 0xE9, 0xC7, 0x00, 0x00, 0x00 };
      const bool level = s_range != 0u && cullOffWrite(s_range, off ? kIfEmpty : kAlways, off ? kAlways : kIfEmpty, sizeof(kAlways));
      Logger::info(str::format("[GameDraws] ", off ? "off: the scene needs none" : "on", level ? "" : ", but for the level: not found or other bytes"));
    }
    for (Switch& s : s_switches) {
      if (!s.at.valid()) continue;
      if (off && *s.at.intValue != s.off) {
        s.was = *s.at.intValue;
        *s.at.intValue = s.off;
        *s.at.floatValue = float(s.off);
      } else if (!off && s_off) {
        *s.at.intValue = s.was;
        *s.at.floatValue = float(s.was);
      }
    }
    s_off = off;
  }

  static void cullOffUpdate() {
    // [GapSampler] lazy start — one detached thread for the process lifetime,
    // created the first time the option reads true so a False conf costs
    // nothing, not even the thread.
    // [ThreadCensus] shares that thread (it needs the same module snapshot and
    // the same 5s flush cadence), so either option is enough to start it; the
    // loop then re-reads both every tick and does only the work it is asked for.
    if ((RtxOptions::perfGapSampler() || RtxOptions::perfThreadCensus())
        && !g_gapSamplerStarted.exchange(true)) {
      std::thread(gapSamplerThread).detach();
    }
    // [VQProbe] per-frame VirtualQuery census — names the guard responsible
    // for the ZwQueryVirtualMemory syscall the sampler found.
    vqprobe::flushPerFrame();
    static uintptr_t s_at[kCullOffSiteCount] = {}, s_gather = 0;
    static bool s_resolved = false, s_applied[kCullOffSiteCount] = {}, s_failed[kCullOffSiteCount] = {};
    const bool want = RtxOptions::CullOff::enable();
    if (!s_resolved) {
      EngineSymbols::ModuleView view;
      if (!EngineSymbols::queryModule("client.dll", view) || !EngineSymbols::queryModule("engine.dll", view))
        return;   // not loaded yet
      // All are found before any is patched: some signatures cover a neighbour.
      for (size_t i = 0; i < kCullOffSiteCount; ++i)
        s_at[i] = EngineSymbols::resolve(tf2sym::kCullOffSymbols[i]);
      s_gather = EngineSymbols::resolve(tf2sym::kPropFadeReject);
      s_resolved = true;
    }
    nativePropGatherInstall(s_gather);
    switchGameDrawing();
    bool allOff = want;
    for (size_t i = 0; i < kCullOffSiteCount; ++i) {
      const CullOffSite& s = kCullOffSites[i];
      if (s_applied[i] != want && !s_failed[i]) {
        if (s_at[i] != 0 && cullOffWrite(s_at[i], want ? s.orig : s.patch, want ? s.patch : s.orig, s.len)) {
          s_applied[i] = want;
          Logger::warn(str::format("[CullOff] ", want ? "ON  " : "OFF ", tf2sym::kCullOffSymbols[i].name, " @0x", std::hex, s_at[i], std::dec, "  ", s.what));
        } else if (want) {
          s_failed[i] = true;
          Logger::warn(str::format("[CullOff] not found or other bytes: ", tf2sym::kCullOffSymbols[i].name));
        }
      }
      allOff = allOff && s_applied[i];
    }
    // Then an object that is not drawn is gone, and nothing may keep it: see g_engineCullingOff.
    tf2::g_engineCullingOff.store(allOff, std::memory_order_relaxed);
  }

  // The model draws reach D3D11 on another thread than the one that asked for them: the material system records them into
  // a queue per thread and runs them later. The place of a record in its queue is known on both sides, so it carries the
  // call's number across. Two patches, each one aligned store into code that is running:
  //   the queue's allocator, at its entry (its first instruction is 5 bytes and may stand anywhere);
  //   the loop that runs the records, two bytes into its body, where a jump fits inside one aligned 8-byte word.
  // The allocator leaves the write head past the record's 8-byte header; the loop's read cursor is there too when it
  // calls the record's helper. So base + head on one side is base + cursor on the other.
  using QAllocFn_t = void* (*)(void*, int, int);
  static QAllocFn_t g_qAllocTramp = nullptr;

  static void* qAllocWrapper(void* helper, int size, int align) {
    void* const desc = g_qAllocTramp ? g_qAllocTramp(helper, size, align) : nullptr;
    if (desc != nullptr) {
      const uint8_t* const d = static_cast<const uint8_t*>(desc);
      const uint64_t queueBase = *reinterpret_cast<const uint64_t*>(d + 0x08);
      if (queueBase != 0ull)
        studiocall::recorded(queueBase + *reinterpret_cast<const uint32_t*>(d + 0x10));
    }
    return desc;
  }

  static void placeParts(uint32_t call);

  // Around the record's own helper, on the thread that draws.
  static void joinReplayEnter(uint64_t recordAddr, const void* helper) {
    const bool wraps = helper == g_qWrapSentinel.load(std::memory_order_relaxed);   // no record, only the queue's end
    studiocall::t_replaying = wraps ? 0u : studiocall::take(recordAddr);
    placeParts(studiocall::t_replaying);
  }
  static void joinReplayLeave() {
    studiocall::t_replaying = 0u;
  }

  static bool queuedDrawInstallHook() {
    // RESOLVED, NOT HARDCODED. These were eight `matsys + 0xRVA` literals and
    // every one of them was stale on the shipped build -- the dispatcher had
    // moved +0xF0, which is what the "[Join] dispatcher body ... does not
    // match" refusal was reporting. The refusal worked; the addresses did not.
    //
    // THE TWO DATA GLOBALS ARE NOT DERIVED FROM THE CODE DELTA, and that is
    // deliberate: the code moved +0xF0 while the globals moved +0x1040,
    // because they are in a different section. Applying the code delta to them
    // would have produced two believable pointers into the wrong place, and
    // the island WRITES through readCursor. So each is decoded from the
    // rip-relative operand of an instruction the dispatcher signature has
    // already verified, and cannot drift away from the code that owns it.
    const uintptr_t dispBase   = EngineSymbols::resolve(tf2sym::kQueuedDrawDispatcher);
    const uintptr_t allocFn    = EngineSymbols::resolve(tf2sym::kQueuedDrawAlloc);
    const uintptr_t descriptor = EngineSymbols::resolve(tf2sym::kQueuedDrawDescriptor);
    const uintptr_t readCursor = EngineSymbols::resolve(tf2sym::kQueuedDrawReadCursor);
    const uintptr_t wrapSentry = EngineSymbols::resolve(tf2sym::kQueuedDrawWrapSentinel);
    if (dispBase == 0 || allocFn == 0 || descriptor == 0
     || readCursor == 0 || wrapSentry == 0)
      return true;                                  // disabled, logged once

    // Fixed offsets INSIDE the bytes the dispatcher signature covers, so they
    // cannot be individually stale: if any of them moved, the signature that
    // produced dispBase would not have matched in the first place.
    const uintptr_t dispBody   = dispBase + 0x07;   // mov ecx, edx
    const uintptr_t dispWord   = dispBase + 0x08;   // the aligned qword we store
    const uintptr_t dispPatch  = dispBase + 0x09;   // where the E9 goes
    const uintptr_t dispResume = dispBase + 0x1F;   // cmp rdi, rbp, after the call

    // VERIFY BEFORE WRITING, and verify the WHOLE body rather than the one byte
    // the patch lands on. Every rel32 in these bytes is internal to the module,
    // so they read the same at any load address and can be compared literally.
    // A mismatch means this is a different build of the DLL, and then every
    // offset here is a guess wearing a hex address.
    // THE DISPLACEMENTS ARE MASKED OUT, and the comment above used to be wrong
    // about why they could be compared literally. "Internal to the module, so
    // they read the same at any load address" is true and irrelevant: it says
    // nothing about a different BUILD. On the shipped one the code moved +0xF0
    // while the globals these three operands point at moved +0x1040, so every
    // displacement below differed and the memcmp refused a dispatcher that was
    // otherwise byte-identical.
    //
    // Masking them loses nothing. The displacements are no longer assumed --
    // they are DECODED, into kQueuedDrawDescriptor and kQueuedDrawReadCursor,
    // and the resolver has already proven each one lands inside the image. So
    // the opcodes are checked here and the operands are checked by resolution;
    // between them every byte is still accounted for.
    static const uint8_t kDispBaseLoad[7] = {
      0x48, 0x8B, 0x05, 0x00, 0x00, 0x00, 0x00,     // mov  rax, cs:<disp32>
    };
    static const uint8_t kDispBaseMask[7] = {
      0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
    };
    static const uint8_t kDispBody[24] = {
      0x8B, 0xCA,                                   // mov  ecx, edx
      0x83, 0xC2, 0x08,                             // add  edx, 8
      0x48, 0x8B, 0x3C, 0x01,                       // mov  rdi, [rcx+rax]
      0x48, 0x8D, 0x0D, 0x00, 0x00, 0x00, 0x00,     // lea  rcx, <disp32>
      0x89, 0x15, 0x00, 0x00, 0x00, 0x00,           // mov  cs:<disp32>, edx
      0xFF, 0xD7,                                   // call rdi
    };
    static const uint8_t kDispBodyMask[24] = {
      0xFF, 0xFF,
      0xFF, 0xFF, 0xFF,
      0xFF, 0xFF, 0xFF, 0xFF,
      0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
      0xFF, 0xFF, 0x00, 0x00, 0x00, 0x00,
      0xFF, 0xFF,
    };
    const auto maskedEq = [](const void* at, const uint8_t* want,
                             const uint8_t* mask, size_t n) {
      const uint8_t* p = reinterpret_cast<const uint8_t*>(at);
      for (size_t i = 0; i < n; ++i) {
        if ((p[i] & mask[i]) != (want[i] & mask[i]))
          return false;
      }
      return true;
    };
    static const uint8_t kAllocEntry[5] = {
      0x48, 0x89, 0x5C, 0x24, 0x08,                 // mov  [rsp+8], rbx
    };

    if (!maskedEq(reinterpret_cast<const void*>(dispBase), kDispBaseLoad,
                  kDispBaseMask, sizeof(kDispBaseLoad))
     || !maskedEq(reinterpret_cast<const void*>(dispBody), kDispBody,
                  kDispBodyMask, sizeof(kDispBody))) {
      Logger::warn("[Join] dispatcher body does not match the expected bytes; nothing patched");
      return true;
    }
    if (std::memcmp(reinterpret_cast<const void*>(allocFn), kAllocEntry, sizeof(kAllocEntry)) != 0) {
      Logger::warn("[Join] allocator entry does not match the expected bytes; nothing patched");
      return true;
    }
    // Both stores below are 8 bytes at a naturally aligned address, which is
    // what makes them atomic. Assert the alignment rather than assume it.
    if ((dispWord & 7u) != 0u || (allocFn & 7u) != 0u) {
      Logger::warn("[Join] patch words are not 8-byte aligned; nothing patched");
      return true;
    }

    // The ring's wrap sentinel, resolved above. Published before either patch
    // lands, so the very first dispatched record can already be classified.
    g_qWrapSentinel.store(reinterpret_cast<const void*>(wrapSentry),
                          std::memory_order_relaxed);

    uint8_t* island = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && island == nullptr; step += 0x10000)
      for (int dir = 0; dir < 2 && island == nullptr; ++dir) {
        void* hint = reinterpret_cast<void*>(dir == 0 ? allocFn - step : allocFn + step);
        void* a = VirtualAlloc(hint, 256, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (a == nullptr) continue;
        const intptr_t d = reinterpret_cast<intptr_t>(a) - static_cast<intptr_t>(allocFn);
        if (d > -0x7FFF0000 && d < 0x7FFF0000) island = static_cast<uint8_t*>(a);
        else VirtualFree(a, 0, MEM_RELEASE);
      }
    if (island == nullptr) { Logger::warn("[Join] no island within +-2GB; abort"); return true; }

    uint8_t* p = island;
    auto emit  = [&p](std::initializer_list<uint8_t> bytes) { for (uint8_t b : bytes) *p++ = b; };
    auto imm64 = [&p](uint64_t v) { std::memcpy(p, &v, sizeof(v)); p += sizeof(v); };

    // ---- the dispatcher island. -------------------------------------------
    // ENTRY STATE, inherited from the two instructions left in place above the
    // jump: rax = the queue base, rcx = rdx = the read cursor, and rsp is the
    // dispatcher's own frame, so [rsp, rsp+0x20) is ITS shadow space -- exactly
    // what the original `call rdi` handed the helper.
    //
    // THE 0x30 OF SCRATCH IS NOT DECORATION. rax and rdx have to survive a C
    // call that is free to clobber both, and they have to be restored because
    // the helper is entitled to the register state the original call site would
    // have given it. Saving them on the stack rather than in a global keeps
    // this correct if a second thread ever drains a queue here. The frame is
    // 0x30 so that rsp stays 16-byte aligned across the call and so that the
    // callee's shadow space at [rsp, rsp+0x20) cannot reach the saved values at
    // [rsp+0x20] and [rsp+0x28].
    uint8_t* const islandDisp = p;
    emit({0x48, 0x83, 0xEC, 0x30});             // sub  rsp, 30h
    emit({0x48, 0x89, 0x44, 0x24, 0x20});       // mov  [rsp+20h], rax     save queue base
    emit({0x83, 0xC2, 0x08});                   // add  edx, 8             cursor -> record body
    emit({0x48, 0x89, 0x54, 0x24, 0x28});       // mov  [rsp+28h], rdx     save it
    emit({0x48, 0x8B, 0x3C, 0x01});             // mov  rdi, [rcx+rax]     the record's helper
    emit({0x48, 0x8D, 0x0C, 0x10});             // lea  rcx, [rax+rdx]     arg1 = the record body
    emit({0x48, 0xB8}); imm64(readCursor);      // mov  rax, &dword_181BBA054
    emit({0x89, 0x10});                         // mov  [rax], edx         publish the cursor
    // arg2 = this record's helper, so noteReplay can tell the ring's wrap
    // sentinel -- which never passes through the allocator -- from a real miss.
    // AFTER the store above, which still needs edx.
    emit({0x48, 0x89, 0xFA});                   // mov  rdx, rdi
    emit({0x48, 0xB8}); imm64(reinterpret_cast<uint64_t>(&joinReplayEnter));
    emit({0xFF, 0xD0});                         // call rax
    emit({0x48, 0x8B, 0x44, 0x24, 0x20});       // mov  rax, [rsp+20h]     restore base
    emit({0x48, 0x8B, 0x54, 0x24, 0x28});       // mov  rdx, [rsp+28h]     restore cursor
    emit({0x48, 0x83, 0xC4, 0x30});             // add  rsp, 30h
    emit({0x48, 0xB9}); imm64(descriptor);      // mov  rcx, qword_181BBA040
    emit({0xFF, 0xD7});                         // call rdi                THE ORIGINAL CALL
    emit({0x48, 0xB8}); imm64(reinterpret_cast<uint64_t>(&joinReplayLeave));
    emit({0xFF, 0xD0});                         // call rax
    emit({0x48, 0xB8}); imm64(dispResume);      // mov  rax, matsys+0x87F9F
    emit({0xFF, 0xE0});                         // jmp  rax
    // rax is dead at 0x87F9F -- the dispatcher's next reads of it are writes
    // (`mov eax, esi`), and the helper's return value is never used -- so
    // clobbering it to jump back costs nothing. rdi, rbx, rbp and rsi are
    // non-volatile, so the two C calls preserve them and `cmp rdi, rbp` at the
    // resume point still compares what it did before.

    // ---- the allocator trampoline: its stolen first instruction, then back.
    // rax is undefined at a function's entry, so it is free to carry the jump.
    uint8_t* const islandTramp = p;
    emit({0x48, 0x89, 0x5C, 0x24, 0x08});       // mov  [rsp+8], rbx       stolen
    emit({0x48, 0xB8}); imm64(allocFn + 5);     // mov  rax, sub_180087960+5
    emit({0xFF, 0xE0});                         // jmp  rax

    // ---- the allocator's new entry: an absolute jump, because qAllocWrapper
    // is in our DLL and nothing bounds that to +-2GB of matsys.
    uint8_t* const islandAlloc = p;
    emit({0xFF, 0x25}); emit({0x00, 0x00, 0x00, 0x00});   // jmp [rip+0]
    imm64(reinterpret_cast<uint64_t>(&qAllocWrapper));

    FlushInstructionCache(GetCurrentProcess(), island, 256);
    g_qAllocTramp = reinterpret_cast<QAllocFn_t>(islandTramp);

    // ONE ALIGNED 8-BYTE STORE PER SITE, and this is why both patch shapes look
    // the way they do. The threads that execute these bytes are running while
    // we write them, and a five-byte memcpy can be observed half-written as an
    // instruction stream -- a crash with no diagnosis attached to it. A single
    // naturally-aligned 64-bit store cannot be torn.
    auto patchWord = [](uintptr_t addr, const uint8_t* bytes) -> bool {
      DWORD oldProt = 0;
      if (!VirtualProtect(reinterpret_cast<void*>(addr), 8, PAGE_EXECUTE_READWRITE, &oldProt))
        return false;
      LONG64 word = 0;
      std::memcpy(&word, bytes, sizeof(word));
      InterlockedExchange64(reinterpret_cast<volatile LONG64*>(addr), word);
      DWORD tmp = 0; VirtualProtect(reinterpret_cast<void*>(addr), 8, oldProt, &tmp);
      FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(addr), 8);
      return true;
    };

    // The allocator first, so that records are already being filed by the time
    // the dispatcher starts looking them up. The other order costs a frame of
    // misses that mean nothing.
    uint8_t allocWord[8];
    std::memcpy(allocWord, reinterpret_cast<const void*>(allocFn), sizeof(allocWord));
    const int32_t allocRel = static_cast<int32_t>(
      reinterpret_cast<intptr_t>(islandAlloc) - static_cast<intptr_t>(allocFn + 5));
    allocWord[0] = 0xE9;                        // jmp rel32, over bytes 0..4
    std::memcpy(allocWord + 1, &allocRel, 4);   // bytes 5..7 stay as they were:
                                                // the head of `mov [rsp+10h], rbp`
    const bool okAlloc = patchWord(allocFn, allocWord);

    // The dispatcher: byte 0 of the word is the CA of `mov ecx, edx` and must
    // survive; the jump goes in bytes 1..5; bytes 6..7 become int3 rather than
    // nop, so that a branch into them -- which IDA says cannot happen -- would
    // stop rather than fall into the original `call rdi` with wrong registers.
    uint8_t dispWordBytes[8];
    std::memcpy(dispWordBytes, reinterpret_cast<const void*>(dispWord), sizeof(dispWordBytes));
    const int32_t dispRel = static_cast<int32_t>(
      reinterpret_cast<intptr_t>(islandDisp) - static_cast<intptr_t>(dispPatch + 5));
    dispWordBytes[1] = 0xE9;
    std::memcpy(dispWordBytes + 2, &dispRel, 4);
    dispWordBytes[6] = 0xCC;
    dispWordBytes[7] = 0xCC;
    const bool okDisp = patchWord(dispWord, dispWordBytes);

    Logger::warn(str::format(
      "[Join] queue hook installed: alloc=", (okAlloc ? 1 : 0),
      " disp=", (okDisp ? 1 : 0),
      " island=0x", std::hex, reinterpret_cast<uintptr_t>(island),
      " allocFn=0x", allocFn, " dispatch=0x", dispPatch, std::dec,
      " | rec side covers every matsys queue allocation, disp side covers every dispatched record"));
    return true;
  }



  // ONE ENTRY DETOUR, AND IT NEEDS NO VTABLE AND NO CONTEXT POINTER.
  //
  // [De15] reaches this same function by swapping context vtable slot +0xB8,
  // which costs it two resolved symbols, a retry loop until the context is
  // constructed, and a check that the slot still holds what it expects. None of
  // that is needed here: sub_180015D10 has NO CALLERS -- it is reached only
  // through that slot -- so a detour on its ENTRY catches every dispatch by
  // construction, and client.dll never enters the picture.
  //
  // The prototype is [De15]'s, verified against the decompiled body: a1 = the
  // studio render context, a2 = DrawModelResults* (nullable), a3 =
  // DrawModelInfo_t*, a4 = the bone-to-world array, a5/a6 = stack arguments the
  // ABI places for us.
  using StudioDrawFn_t = void (*)(uint64_t, uint64_t, uint8_t*, uint64_t, int, uint32_t);
  static StudioDrawFn_t g_studioDrawTramp = nullptr;

  // The engine's own list of model instances, as it hands them to its model renderer: which entity each one is, and
  // where. A draw has only the places. Its order changes every frame, so the entity is what tells one falling rock's
  // last place from another's.
  //   list entry, 32 bytes:   +0 model, +16 instances, +24 how many
  //   instance, often 112 bytes (see notePlaces): +16 its place (a 3x4 matrix after 16 bytes), +64 the entity's number, which debris shares,
  //                           +72 the object itself: the same from frame to frame, and its own
  struct EnginePlaces {
    struct Track { uint32_t frame[4] = {}; Matrix4 at[4]; uint32_t n = 0u; };   // a ring of the last four frames
    std::mutex mu;
    std::unordered_map<uint64_t, Track> tracks;   // by model and object
    uint32_t noted = 0u, again = 0u, found = 0u, fresh = 0u, unknown = 0u;
  };
  static EnginePlaces g_enginePlaces;
  static uint32_t g_enginePlaceClashes = 0u;   // one object at two places in a frame: 0, or the identity is wrong

  struct NativeModelGroup;
  static void noteGroupModel(NativeModelGroup& group, const uint64_t entry[4], const uint8_t* instance);

  // `stride`: from one instance to the next, as the caller tells the engine. The renderer steps by it as well
  // (studiorender+0x11c4a, +0x11144), and it is not the same for all: small debris has another than the ships.
  static void notePlaces(uint32_t count, const uint8_t* entries, uint32_t stride, NativeModelGroup& group) {
    if (entries == nullptr || count > 4096u || stride < 24u || stride > 4096u)
      return;
    const uint32_t frame = g_engineMainFrame;
    std::vector<uint8_t> instances;
    std::lock_guard<std::mutex> lk(g_enginePlaces.mu);
    static uint32_t s_swept = 0u;
    if (frame - s_swept > 64u) {   // short-lived effects take a new number each
      s_swept = frame;
      for (auto t = g_enginePlaces.tracks.begin(); t != g_enginePlaces.tracks.end();)
        t = frame - t->second.frame[(t->second.n - 1u) % 4u] > 64u ? g_enginePlaces.tracks.erase(t) : std::next(t);
    }
    for (uint32_t i = 0; i < count; ++i) {
      uint64_t entry[4];
      if (!engineRead(entries + i * 32u, entry, sizeof(entry)))
        return;
      const uint32_t n = uint32_t(entry[3]);
      if (n == 0u || n > 4096u)
        continue;
      instances.resize(size_t(n) * stride);
      if (!engineRead(reinterpret_cast<const void*>(entry[2]), instances.data(), instances.size()))
        continue;
      static std::set<uint32_t> s_strides;   // under the lock
      if (s_strides.insert(stride).second)
        Logger::info(str::format("[NativeGroup] instances of ", stride, " bytes, first of ", entry[0] != 0ull ? reinterpret_cast<const char*>(entry[0]) + 16 : "?", " x", n));
      for (uint32_t k = 0; k < n; ++k) {
        // What a shorter instance does not have: no entity, and its own colour.
        uint8_t instance[112] = {};
        const std::array<float, 4> plain { 1.0f, 1.0f, 1.0f, 1.0f };
        std::memcpy(instance + 48, plain.data(), sizeof(plain));
        std::memcpy(instance, instances.data() + size_t(k) * stride, std::min(size_t(stride), sizeof(instance)));
        uint64_t place, entity;
        float m[12];
        std::memcpy(&place, instance + 16, sizeof(place));
        std::memcpy(&entity, instance + 72, sizeof(entity));
        if (!engineRead(reinterpret_cast<const uint8_t*>(place) + 16u, m, sizeof(m)))
          continue;
        noteGroupModel(group, entry, instance);
        if (entity == 0ull)   // nothing to know it by in the next frame
          continue;
        EnginePlaces::Track& t = g_enginePlaces.tracks[entry[0] * 0x9E3779B97F4A7C15ull + entity];
        const bool again = t.n != 0u && t.frame[(t.n - 1u) % 4u] == frame;   // another pass of the same frame
        const uint32_t at = (again ? t.n - 1u : t.n++) % 4u;
        g_enginePlaceClashes += again && lengthSqr(t.at[at][3].xyz() - Vector3(m[3], m[7], m[11])) > 0.01f ? 1u : 0u;
        t.frame[at] = frame;
        t.at[at] = Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f), Vector4(m[2], m[6], m[10], 0.0f), Vector4(m[3], m[7], m[11], 1.0f));
        ++(again ? g_enginePlaces.again : g_enginePlaces.noted);
      }
    }
  }

  // N5: one model as the engine hands it to its renderer. What the draws of it bind follows from this.
  //   a3, 48 bytes:  +0 studio header, +8 its meshes, +24 the entity, +34 skin, +36 body, +40 the entity's number, +42 detail level
  //   header:        +160 how many bones, +164 where: 244 bytes each, the bind matrix (3x4) at +120
  //                  +224 materials per skin, +232 the skin table (shorts), +236 body parts, +240 where (16 bytes each)
  //   meshes:        +0 first detail level, +4 one past the last, +8 a table per level, +20 how many bones the vertices
  //                  number, +24 which bones those are (bytes), +40 materials
  // The bones arrive 16 bytes into a4, in the world. A draw's palette is bone * bind matrix in the order of that list:
  // 2026-12-27, exactly so for every standing model.
  struct NativeModelCall {
    uint32_t number = 0u;
    const uint8_t* header = nullptr;
    const uint8_t* meshes = nullptr;
    uint64_t entity = 0ull;
    uint32_t entityNumber = 0u;
    uint32_t skin = 0u;
    uint32_t flags = 0u;
    uint32_t group = 0u;          // of the first of a group: how many calls it is, numbered on from here
    uint32_t body = 0u, level = 0u;   // which of each body part's models, and at which level of detail
    std::array<uint64_t, 4> over {};  // the settings behind the colour: materials that replace the model's own
    uint64_t key = 0ull;          // of all that decides how it is drawn, but for its colour and its bones
    std::vector<float> palette;   // 12 per bone
    std::array<float, 4> colour { 1.0f, 1.0f, 1.0f, 1.0f };   // the game's own for this one model, opacity last
  };
  struct NativeModelCalls {
    std::mutex mu;
    // Some 30 a frame, with groups some 400, and the draws follow within a few frames. Not an array: a live patch that
    // grows this struct by more than its spare 64 KB ends the game (2026-12-27).
    std::vector<NativeModelCall> ring = std::vector<NativeModelCall>(16384);
    uint32_t next = 0u;
  };
  static NativeModelCalls& nativeModelCalls() {
    static livestate::LiveStaticBlock<NativeModelCalls> s_calls;
    return s_calls.get();
  }

  // A model of an effect, such as an afterburner, has no object: its call names a record that is made anew every frame, with
  // rubbish for a number (2026-12-28: 1029 calls, 1029 objects). A real object starts with a pointer into the game's own code.
  static void keepRealEntity(NativeModelCall& c) {
    void* start = nullptr;
    void* module = nullptr;
    if (c.entity != 0ull && engineRead(reinterpret_cast<const void*>(c.entity), &start, sizeof(start)) && RtlPcToFileHeader(start, &module) != nullptr)
      return;
    c.entity = 0ull;
    c.entityNumber = 0u;
  }

  // `settings` has the materials that replace the model's own behind the colour.
  static uint64_t modelKey(const void* model, size_t size, const uint8_t* settings, uint32_t flags) {
    const size_t behind = tf2sym::kStudioColourInSettings + 4u * sizeof(float);
    return XXH3_64bits_withSeed(settings + behind, 104u - behind, XXH3_64bits_withSeed(model, size, flags));
  }

  // Its number, 0 if it has none. `settings`: the renderer's for this model (kStudioSettingsOffset).
  static uint32_t noteModelCall(const uint8_t* info, const uint8_t* bones, uint32_t flags, const uint8_t* settings) {
    if (info == nullptr || bones == nullptr)
      return 0u;
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    const auto num = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint32_t*>(p + offset); };
    const uint8_t* const header = at(info, 0);
    const uint8_t* const meshes = at(info, 8);
    if (header == nullptr || meshes == nullptr || num(meshes, 4) == 0u || at(meshes, 8) == nullptr)   // the engine draws nothing either
      return 0u;
    const uint32_t count = num(meshes, 20), boneCount = num(header, 160);
    const uint8_t* const list = at(meshes, 24);
    if (count == 0u || count > 256u || list == nullptr)
      return 0u;
    NativeModelCalls& mc = nativeModelCalls();
    std::lock_guard<std::mutex> lk(mc.mu);
    mc.next = (mc.next + 1u) & 0xFFFFu;
    if (mc.next == 0u) mc.next = 1u;
    NativeModelCall& c = mc.ring[mc.next % mc.ring.size()];
    c.number = mc.next;
    c.header = header;
    c.meshes = meshes;
    c.entity = *reinterpret_cast<const uint64_t*>(info + 24);
    c.entityNumber = *reinterpret_cast<const uint16_t*>(info + 40);
    c.skin = *reinterpret_cast<const uint16_t*>(info + 34);
    c.flags = flags;
    c.group = 0u;
    c.body = num(info, 36);
    c.level = info[42];
    std::memcpy(c.colour.data(), settings + tf2sym::kStudioColourInSettings, sizeof(c.colour));
    std::memcpy(c.over.data(), settings + tf2sym::kStudioColourInSettings + sizeof(c.colour), sizeof(c.over));
    c.key = modelKey(info, 48u, settings, flags);   // entity, skin, body, number and detail level are in it
    c.palette.resize(size_t(count) * 12u);
    for (uint32_t i = 0; i < count; ++i) {
      if (list[i] >= boneCount) {
        c.number = 0u;
        return 0u;
      }
      float b[12], p[12];
      std::memcpy(b, bones + 16u + size_t(list[i]) * 48u, sizeof(b));
      std::memcpy(p, header + num(header, 164) + size_t(list[i]) * 244u + 120u, sizeof(p));
      for (int r = 0; r < 3; ++r)
        for (int k = 0; k < 4; ++k)
          c.palette[size_t(i) * 12u + size_t(r) * 4u + size_t(k)] = b[r * 4] * p[k] + b[r * 4 + 1] * p[4 + k] + b[r * 4 + 2] * p[8 + k] + (k == 3 ? b[r * 4 + 3] : 0.0f);
    }
    return c.number;
  }

  // The same for models handed over in groups: an entry is (header, its meshes, instances, how many), an instance (112 bytes)
  // has +0 detail level, +4 body, +8 skin (+12 is never set nor read), +16 its bones, +48 its colour and opacity, +64 the entity's number, +72 the entity. These bones have the bind matrix in them already and
  // say themselves which of them the vertices use, in order: +0 how many (u16), +8 the list (bytes), +16 the matrices.
  struct NativeModelGroup { std::vector<NativeModelCall> models; };
  static void noteGroupModel(NativeModelGroup& group, const uint64_t entry[4], const uint8_t* instance) {
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    const auto num = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint32_t*>(p + offset); };
    const auto* const header = reinterpret_cast<const uint8_t*>(entry[0]);
    const auto* const meshes = reinterpret_cast<const uint8_t*>(entry[1]);
    if (header == nullptr || meshes == nullptr || num(meshes, 4) == 0u || at(meshes, 8) == nullptr)
      return;
    const uint8_t* const bones = at(instance, 16);
    uint8_t info[16] = {}, list[256];
    // A copy that is left out here has no object, and its draw is kept for all its copies. Say which, and why.
    const auto leftOut = [&](const char* why) {
      static std::chrono::steady_clock::time_point s_logged;   // notePlaces holds its lock
      if (std::chrono::steady_clock::now() - s_logged < std::chrono::seconds(1)) return;
      s_logged = std::chrono::steady_clock::now();
      Logger::warn(str::format("[NativeGroup] left out: ", reinterpret_cast<const char*>(header) + 16, " ", why, " of ", entry[3],
        " | bones=0x", std::hex, reinterpret_cast<uintptr_t>(bones), " first=0x", num(info, 0), ",0x", num(info, 4), " list=0x", reinterpret_cast<uintptr_t>(at(info, 8)),
        std::dec, " header bones=", num(header, 160), " mesh bones=", num(meshes, 20)));
    };
    if (!engineRead(bones, info, sizeof(info)))
      return leftOut("bones not readable");
    const uint32_t count = *reinterpret_cast<const uint16_t*>(info);
    if (count == 0u || count > sizeof(list) || !engineRead(at(info, 8), list, count))
      return leftOut("no list of bones");
    static std::vector<float> s_bones;   // notePlaces holds its lock
    s_bones.resize((size_t(*std::max_element(list, list + count)) + 1u) * 12u);
    if (!engineRead(bones + 16u, s_bones.data(), s_bones.size() * sizeof(float)))
      return leftOut("matrices not readable");
    group.models.emplace_back();
    NativeModelCall& c = group.models.back();
    c.header = header;
    c.meshes = meshes;
    std::memcpy(&c.entity, instance + 72, sizeof(c.entity));
    std::memcpy(&c.entityNumber, instance + 64, sizeof(c.entityNumber));
    keepRealEntity(c);
    c.level = num(instance, 0);
    c.body = num(instance, 4);
    std::memcpy(&c.skin, instance + 8, sizeof(c.skin));
    std::memcpy(c.colour.data(), instance + 48, sizeof(c.colour));
    const uint64_t name[6] = { entry[0], entry[1], c.entity, c.entityNumber, *reinterpret_cast<const uint64_t*>(instance), num(instance, 8) };
    c.key = XXH3_64bits(name, sizeof(name));   // studioArrayWrapper adds the rest
    if (c.skin >= num(header, 228)) c.skin = 0u;   // as the engine does
    c.palette.resize(size_t(count) * 12u);
    for (uint32_t i = 0; i < count; ++i)
      std::copy_n(s_bones.data() + size_t(list[i]) * 12u, 12, c.palette.data() + size_t(i) * 12u);
  }

  // The number of the first, 0 if there is none.
  static uint32_t noteModelGroup(NativeModelGroup& group) {
    NativeModelCalls& mc = nativeModelCalls();
    const uint32_t count = uint32_t(group.models.size());
    if (count == 0u || count > mc.ring.size() / 4u)
      return 0u;
    std::lock_guard<std::mutex> lk(mc.mu);
    if (mc.next + count > 0xFFFFu) mc.next = 0u;   // one after the other
    const uint32_t first = mc.next + 1u;
    for (NativeModelCall& c : group.models) {
      c.number = ++mc.next;
      mc.ring[c.number % mc.ring.size()] = std::move(c);
    }
    mc.ring[first % mc.ring.size()].group = count;
    return first;
  }

  // Puts our filter (runSingle, runGroup) in the place of the engine's worker in a record that was just made: its first
  // word is the worker, the next are the worker's arguments, and `check` is where one of those has to be `value`. The
  // queue is this thread's own, so nothing else can have taken the record's place yet.
  static void filterRecord(bool group, size_t check, uint64_t value);

  static void studioDrawWrapper(uint64_t a1, uint64_t a2, uint8_t* a3,
                                uint64_t a4, int a5, uint32_t a6) {
    const uint32_t call = noteModelCall(a3, reinterpret_cast<const uint8_t*>(a4), a6, reinterpret_cast<const uint8_t*>(a1) + tf2sym::kStudioSettingsOffset);
    const uint32_t outer = std::exchange(studiocall::t_recording, call);
    studiocall::t_lastRecord = 0u;
    if (g_studioDrawTramp != nullptr)
      g_studioDrawTramp(a1, a2, a3, a4, a5, a6);
    if (call != 0u)
      filterRecord(false, 0x10u, *reinterpret_cast<const uint64_t*>(a3));
    studiocall::t_recording = outer;
  }

  // The array entry. Same detour shape, different key source; see
  // studiomodel::noteArray and kStudioArrayEnqueue.
  // sub_180013F30(worker, renderInfo, transform, COUNT, copiedArray, a6, a7).
  // The span has to enclose the queue-alloc call at +0x44 so noteRecord picks
  // the key up, which is exactly what wrapping the whole function does.
  using StudioArrayFn_t = uint64_t (*)(uint64_t, uint64_t, void*, uint32_t,
                                       uint8_t*, uint32_t, uint32_t);
  static StudioArrayFn_t g_studioArrayTramp = nullptr;

  static uint64_t studioArrayWrapper(uint64_t a1, uint64_t a2, void* a3, uint32_t count,
                                     uint8_t* entries, uint32_t a6, uint32_t a7) {
    // a7, not a6: sub_180015A60(ctx, count, array, a4, a5) forwards a4/a5 to
    // sub_180013F30 as its sixth and seventh, so the flags word sits one
    // argument further out here than it does on the single-model path.
    NativeModelGroup group;
    notePlaces(count, entries, a6, group);
    for (NativeModelCall& c : group.models) {
      c.flags = a7;
      c.key = modelKey(&c.key, sizeof(c.key), static_cast<const uint8_t*>(a3), a7);
      std::memcpy(c.over.data(), static_cast<const uint8_t*>(a3) + tf2sym::kStudioColourInSettings + sizeof(c.colour), sizeof(c.over));
    }
    const uint32_t call = noteModelGroup(group);
    const uint32_t outer = std::exchange(studiocall::t_recording, call);
    studiocall::t_lastRecord = 0u;
    const uint64_t r = (g_studioArrayTramp != nullptr)
        ? g_studioArrayTramp(a1, a2, a3, count, entries, a6, a7) : 0ull;
    if (call != 0u)
      filterRecord(true, 0x80u, reinterpret_cast<uint64_t>(entries));
    studiocall::t_recording = outer;
    return r;
  }

  // ============================================================
  // Entry-detour displacement, for every `bytes[..] = 0xE9` installer below.
  //
  // A 5-byte `jmp rel32` reaches +-2GB and NOTHING here was checking that it
  // did. Every wrapper in this file lives in d3d11.dll; the patched entries
  // live in client.dll, engine.dll, materialsystem_dx11.dll and
  // studiorender.dll. The first three land within ~160MB of us and so the
  // displacement always fitted -- by luck of the loader, not by construction.
  // studiorender.dll does not: on 2026-09-08 ASLR put it at 0x7FFFCC3F0000
  // against d3d11.dll at 0x7FFF420E0000, 2.15GB above, and the displacement to
  // studioDrawWrapper (-2,313,062,453) overflowed int32 and truncated to
  // +0x762177CB. The entry at studiorender+0x15D10 became
  //     E9 CB 77 21 76    jmp 0x80004261D4E0
  // which has bit 47 set and bits 63:48 clear -- non-canonical, so the CPU
  // raises #GP and Windows reports it as the read that never happened:
  //     0xC0000005: Access violation reading location 0xFFFFFFFFFFFFFFFF
  // The intended target was 0x00007FFF4261D4E0. Identical low 32 bits; that is
  // the signature. It reproduced on some launches and not others because it is
  // purely where the loader put the two modules.
  //
  // The trampoline allocator above each call site already guarantees a 64-byte
  // PAGE_EXECUTE_READWRITE stub within +-2GB of fn, and uses at most 16 of
  // those bytes. So when the direct displacement does not fit, park a 14-byte
  // absolute jump in the stub's spare room at +32 and aim the entry there:
  //     FF 25 00 00 00 00        jmp qword ptr [rip+0]
  //     <8-byte absolute target>
  // The island is reachable by the same guarantee that made the trampoline
  // reachable, so the fallback cannot itself be out of range -- but it is
  // still checked, and a caller that gets false patches nothing.
  //
  // patchOff is where the E9 goes relative to fn (the word-aligned installers
  // patch at fn+lead, not fn).
  static bool hookEntryRel32(uintptr_t fn, uint32_t patchOff, void* wrapper,
                             uint8_t* tramp, int32_t& relOut) {
    const intptr_t from = static_cast<intptr_t>(fn + patchOff) + 5;
    intptr_t rel = reinterpret_cast<intptr_t>(wrapper) - from;
    if (rel < INT32_MIN || rel > INT32_MAX) {
      uint8_t* const island = tramp + 32;             // stub is 64B, tramp uses <=16
      island[0] = 0xFF;                               // jmp qword ptr [rip+0]
      island[1] = 0x25;
      std::memset(island + 2, 0, 4);
      std::memcpy(island + 6, &wrapper, sizeof(wrapper));
      FlushInstructionCache(GetCurrentProcess(), island, 16);
      rel = reinterpret_cast<intptr_t>(island) - from;
      if (rel < INT32_MIN || rel > INT32_MAX)
        return false;                                 // allocator guarantees this cannot happen
    }
    relOut = static_cast<int32_t>(rel);
    return true;
  }

  static bool studioArrayInstallHook() {
    const uintptr_t fn = EngineSymbols::resolve(tf2sym::kStudioArrayEnqueue);
    if (fn == 0)
      return true;                                   // disabled, logged once

    static const uint8_t kPro[5] = { 0x48, 0x89, 0x5C, 0x24, 0x08 };  // mov [rsp+8], rbx
    if (std::memcmp(reinterpret_cast<const void*>(fn), kPro, sizeof(kPro)) != 0) {
      Logger::warn("[StudioModel] array prologue does not match; nothing patched");
      return true;
    }
    if ((fn & 7u) != 0u) {
      Logger::warn("[StudioModel] array entry is not 8-byte aligned; nothing patched");
      return true;
    }

    uint8_t* tramp = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && tramp == nullptr; step += 0x10000)
      for (int dir = 0; dir < 2 && tramp == nullptr; ++dir) {
        void* hint = reinterpret_cast<void*>(dir == 0 ? fn - step : fn + step);
        void* a = VirtualAlloc(hint, 64, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (a == nullptr) continue;
        const intptr_t d = reinterpret_cast<intptr_t>(a) - static_cast<intptr_t>(fn);
        if (d > -0x7FF00000 && d < 0x7FF00000) tramp = static_cast<uint8_t*>(a);
        else VirtualFree(a, 0, MEM_RELEASE);
      }
    if (tramp == nullptr) {
      Logger::warn("[StudioModel] array: no trampoline within +-2GB; abort");
      return true;
    }

    std::memcpy(tramp, kPro, sizeof(kPro));
    const int32_t back = static_cast<int32_t>(
        static_cast<intptr_t>(fn + sizeof(kPro))
        - (reinterpret_cast<intptr_t>(tramp) + static_cast<intptr_t>(sizeof(kPro)) + 5));
    tramp[sizeof(kPro)] = 0xE9;
    std::memcpy(tramp + sizeof(kPro) + 1, &back, 4);
    FlushInstructionCache(GetCurrentProcess(), tramp, 64);
    g_studioArrayTramp = reinterpret_cast<StudioArrayFn_t>(tramp);

    uint8_t bytes[8];
    std::memcpy(bytes, reinterpret_cast<const void*>(fn), sizeof(bytes));
    int32_t rel = 0;
    if (!hookEntryRel32(fn, 0u, reinterpret_cast<void*>(&studioArrayWrapper), tramp, rel)) {
      Logger::warn("[StudioModel] array wrapper unreachable; nothing patched");
      g_studioArrayTramp = nullptr;
      VirtualFree(tramp, 0, MEM_RELEASE);
      return true;
    }
    bytes[0] = 0xE9;
    std::memcpy(bytes + 1, &rel, 4);

    DWORD oldProt = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(fn), 8, PAGE_EXECUTE_READWRITE, &oldProt)) {
      Logger::warn("[StudioModel] array VirtualProtect failed; nothing patched");
      g_studioArrayTramp = nullptr;
      VirtualFree(tramp, 0, MEM_RELEASE);
      return true;
    }
    LONG64 next = 0;
    std::memcpy(&next, bytes, sizeof(next));
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(fn), next);
    DWORD tmp = 0;
    VirtualProtect(reinterpret_cast<void*>(fn), 8, oldProt, &tmp);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(fn), 8);

    Logger::info(str::format(
        "[StudioModel] array hook installed: fn=0x", std::hex, fn,
        " tramp=0x", reinterpret_cast<uintptr_t>(tramp), std::dec,
        " | the model-array enqueue; covers both clone entries at once"));
    return true;
  }

  // The level's moving parts (doors, lifts, ships), noted as the engine hands them to its renderer.
  //   model: +320 the world's data, +328 its first surface there, +332 how many. Their vertices are around its own origin.
  struct NativePartNote {
    uint32_t first = 0u, count = 0u;
    std::array<std::array<float, 12>, 8> at {};   // its last places, each different from the one before: draws follow within a few frames
    uint32_t n = 0u;
    int number = 0;                               // of its model, "*N": the props that ride on it name it by this
    bool taken = false;                           // it has its records
  };
  struct NativePartNotes {
    std::mutex mu;
    std::map<std::pair<const uint8_t*, uint64_t>, NativePartNote> parts;   // by model and entity
    // The last times the engine handed parts over, each with their places. Its number goes with the engine's own records of it
    // (studiocall), from kFirst on: those of models are smaller.
    static constexpr uint32_t kFirst = 0x10000u;
    struct Call { uint32_t number = 0u; std::vector<std::pair<std::pair<const uint8_t*, uint64_t>, std::array<float, 12>>> places; };
    std::array<Call, 1024> calls;
    uint32_t made = 0u;
    Call& call() {
      Call& c = calls[++made % calls.size()];
      c.number = kFirst + made;
      c.places.clear();
      return c;
    }
  };
  static NativePartNotes& nativePartNotes() {
    static livestate::LiveStaticBlock<NativePartNotes> s_notes;
    return s_notes.get();
  }

  using BrushDrawFn_t = uint64_t (*)(uint64_t, uint64_t, const uint8_t*, const float*, const float*, uint32_t);
  static BrushDrawFn_t g_brushDrawTramp = nullptr;

  static uint64_t brushDrawWrapper(uint64_t entity, uint64_t proxy, const uint8_t* model, const float* origin, const float* angles, uint32_t flags) {
    using AngleMatrixFn_t = void (*)(const float*, const float*, float*);
    static const auto s_matrix = reinterpret_cast<AngleMatrixFn_t>(EngineSymbols::resolve(tf2sym::kAngleMatrix));
    uint32_t call = 0u;
    if (s_matrix != nullptr && model != nullptr && origin != nullptr && angles != nullptr) {
      alignas(16) float a[4] = { angles[0], angles[1], angles[2], 0.0f };
      alignas(16) std::array<float, 12> m;
      s_matrix(a, origin, m.data());
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      // One noted from the engine's list (brushListWrapper) has no entity, and stays that one: two would be shown twice.
      const std::pair<const uint8_t*, uint64_t> name { model, notes.parts.count({ model, 0ull }) != 0u ? 0ull : entity };
      NativePartNotes::Call& c = notes.call();
      c.places.push_back({ name, m });
      call = c.number;
      NativePartNote& p = notes.parts[name];
      std::memcpy(&p.first, model + 328, sizeof(p.first));
      std::memcpy(&p.count, model + 332, sizeof(p.count));
      p.number = model[4] == '*' ? std::atoi(reinterpret_cast<const char*>(model) + 5) : 0;
      if (p.n == 0u || p.at[(p.n - 1u) % p.at.size()] != m)
        p.at[p.n++ % p.at.size()] = m;
    }
    const uint32_t outer = std::exchange(studiocall::t_recording, call);
    const uint64_t r = g_brushDrawTramp(entity, proxy, model, origin, angles, flags);
    studiocall::t_recording = outer;
    return r;
  }

  // The same for the parts the engine draws from a list. An entry is 40 bytes: +0 its matrix, +8 its model.
  using BrushListFn_t = uint64_t (*)(uint64_t, uint64_t, int32_t, const uint8_t*);
  static BrushListFn_t g_brushListTramp = nullptr;

  static uint64_t brushListWrapper(uint64_t self, uint64_t context, int32_t count, const uint8_t* list) {
    uint32_t call = 0u;
    {
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      NativePartNotes::Call& c = notes.call();
      call = c.number;
      for (int32_t i = 0; list != nullptr && i < count; ++i) {
        const auto* const matrix = *reinterpret_cast<const float* const*>(list + size_t(i) * 40u);
        const auto* const model = *reinterpret_cast<const uint8_t* const*>(list + size_t(i) * 40u + 8u);
        if (matrix == nullptr || model == nullptr) continue;
        std::array<float, 12> m;
        std::memcpy(m.data(), matrix, sizeof(m));
        // Its entity is not here. A model of the level belongs to one, so if the other way has noted it, it is that one.
        auto p = notes.parts.lower_bound({ model, 0ull });
        if (p == notes.parts.end() || p->first.first != model)
          p = notes.parts.emplace(std::make_pair(model, 0ull), NativePartNote()).first;
        c.places.push_back({ p->first, m });
        NativePartNote& n = p->second;
        std::memcpy(&n.first, model + 328, sizeof(n.first));
        std::memcpy(&n.count, model + 332, sizeof(n.count));
        n.number = model[4] == '*' ? std::atoi(reinterpret_cast<const char*>(model) + 5) : 0;
        if (n.n == 0u || n.at[(n.n - 1u) % n.at.size()] != m)
          n.at[n.n++ % n.at.size()] = m;
      }
    }
    const uint32_t outer = std::exchange(studiocall::t_recording, call);
    const uint64_t r = g_brushListTramp(self, context, count, list);
    studiocall::t_recording = outer;
    return r;
  }

  static void brushDrawPatch(uintptr_t fn, const uint8_t (&kPro)[5], void* wrapper, void** original);

  // Once, when the other hooks go in.
  static void brushDrawInstallHook() {
    static bool s_done = false, s_listDone = false;   // apart: a live patch may bring the second one to a game that has the first
    if (s_listDone)
      return;
    s_listDone = true;
    // Each first instruction is whole, and may stand anywhere: mov [rsp+10h], rbx and mov [rsp+20h], r9.
    static const uint8_t kOne[5] = { 0x48, 0x89, 0x5C, 0x24, 0x10 }, kList[5] = { 0x4C, 0x89, 0x4C, 0x24, 0x20 };
    if (!std::exchange(s_done, true) && EngineSymbols::resolve(tf2sym::kAngleMatrix) != 0u)
      brushDrawPatch(EngineSymbols::resolve(tf2sym::kDrawBrushModel), kOne, reinterpret_cast<void*>(&brushDrawWrapper), reinterpret_cast<void**>(&g_brushDrawTramp));
    brushDrawPatch(EngineSymbols::resolve(tf2sym::kDrawBrushModelList), kList, reinterpret_cast<void*>(&brushListWrapper), reinterpret_cast<void**>(&g_brushListTramp));
  }

  static void brushDrawPatch(uintptr_t fn, const uint8_t (&kPro)[5], void* wrapper, void** original) {
    if (fn == 0u)
      return;                                        // the parts keep their draws; logged by the resolver
    if ((fn & 7u) != 0u || std::memcmp(reinterpret_cast<const void*>(fn), kPro, sizeof(kPro)) != 0) {
      Logger::warn("[NativeWorld] moving parts: unexpected entry, nothing patched");
      return;
    }
    uint8_t* tramp = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && tramp == nullptr; step += 0x10000)
      for (const intptr_t d : { -step, step })
        if (tramp == nullptr)
          tramp = static_cast<uint8_t*>(VirtualAlloc(reinterpret_cast<void*>(fn + d), 64, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
    int32_t rel = 0;
    DWORD oldProt = 0;
    if (tramp == nullptr || !hookEntryRel32(fn, 0u, wrapper, tramp, rel)
        || !VirtualProtect(reinterpret_cast<void*>(fn), 8, PAGE_EXECUTE_READWRITE, &oldProt)) {
      Logger::warn("[NativeWorld] moving parts: no hook, nothing patched");
      if (tramp != nullptr) VirtualFree(tramp, 0, MEM_RELEASE);
      return;
    }
    std::memcpy(tramp, kPro, sizeof(kPro));
    const int32_t back = int32_t(intptr_t(fn + sizeof(kPro)) - (reinterpret_cast<intptr_t>(tramp) + 10));
    tramp[5] = 0xE9;
    std::memcpy(tramp + 6, &back, 4);
    FlushInstructionCache(GetCurrentProcess(), tramp, 64);
    *original = tramp;
    uint8_t bytes[8];
    std::memcpy(bytes, reinterpret_cast<const void*>(fn), sizeof(bytes));
    bytes[0] = 0xE9;
    std::memcpy(bytes + 1, &rel, 4);
    LONG64 next = 0;
    std::memcpy(&next, bytes, sizeof(next));
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(fn), next);
    DWORD tmp = 0;
    VirtualProtect(reinterpret_cast<void*>(fn), 8, oldProt, &tmp);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(fn), 8);
    Logger::info("[NativeWorld] moving parts: hook installed");
  }

  static bool studioDrawInstallHook() {
    const uintptr_t fn = EngineSymbols::resolve(tf2sym::kStudioDrawModelExecute);
    if (fn == 0)
      return true;                                   // disabled, logged once

    // Five bytes, position-independent, and exactly the width of the jump --
    // `mov [rsp+10h], rbp`. Nothing has to be relocated and nothing is left
    // over, which is the cleanest steal any hook in this file gets.
    static const uint8_t kPro[5] = { 0x48, 0x89, 0x6C, 0x24, 0x10 };
    if (std::memcmp(reinterpret_cast<const void*>(fn), kPro, sizeof(kPro)) != 0) {
      Logger::warn("[StudioModel] prologue does not match; nothing patched");
      return true;
    }
    if ((fn & 7u) != 0u) {
      Logger::warn("[StudioModel] entry is not 8-byte aligned; nothing patched");
      return true;
    }

    uint8_t* tramp = nullptr;
    for (intptr_t step = 0x10000; step <= 0x40000000 && tramp == nullptr; step += 0x10000)
      for (int dir = 0; dir < 2 && tramp == nullptr; ++dir) {
        void* hint = reinterpret_cast<void*>(dir == 0 ? fn - step : fn + step);
        void* a = VirtualAlloc(hint, 64, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE);
        if (a == nullptr) continue;
        const intptr_t d = reinterpret_cast<intptr_t>(a) - static_cast<intptr_t>(fn);
        if (d > -0x7FF00000 && d < 0x7FF00000) tramp = static_cast<uint8_t*>(a);
        else VirtualFree(a, 0, MEM_RELEASE);
      }
    if (tramp == nullptr) {
      Logger::warn("[StudioModel] no trampoline within +-2GB; abort");
      return true;
    }

    std::memcpy(tramp, kPro, sizeof(kPro));
    const uintptr_t resume = fn + sizeof(kPro);
    const int32_t back = static_cast<int32_t>(
        static_cast<intptr_t>(resume) - (reinterpret_cast<intptr_t>(tramp) + 5 + 5));
    tramp[5] = 0xE9;
    std::memcpy(tramp + 6, &back, 4);
    FlushInstructionCache(GetCurrentProcess(), tramp, 64);

    g_studioDrawTramp = reinterpret_cast<StudioDrawFn_t>(tramp);

    uint8_t bytes[8];
    std::memcpy(bytes, reinterpret_cast<const void*>(fn), sizeof(bytes));
    int32_t rel = 0;
    if (!hookEntryRel32(fn, 0u, reinterpret_cast<void*>(&studioDrawWrapper), tramp, rel)) {
      Logger::warn("[StudioModel] wrapper unreachable; nothing patched");
      g_studioDrawTramp = nullptr;
      VirtualFree(tramp, 0, MEM_RELEASE);
      return true;
    }
    bytes[0] = 0xE9;
    std::memcpy(bytes + 1, &rel, 4);

    DWORD oldProt = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(fn), 8, PAGE_EXECUTE_READWRITE, &oldProt)) {
      Logger::warn("[StudioModel] VirtualProtect failed; nothing patched");
      g_studioDrawTramp = nullptr;
      VirtualFree(tramp, 0, MEM_RELEASE);
      return true;
    }
    LONG64 next = 0;
    std::memcpy(&next, bytes, sizeof(next));
    InterlockedExchange64(reinterpret_cast<volatile LONG64*>(fn), next);
    DWORD tmp = 0;
    VirtualProtect(reinterpret_cast<void*>(fn), 8, oldProt, &tmp);
    FlushInstructionCache(GetCurrentProcess(), reinterpret_cast<void*>(fn), 8);

    Logger::info(str::format(
        "[StudioModel] hook installed: fn=0x", std::hex, fn,
        " tramp=0x", reinterpret_cast<uintptr_t>(tramp), std::dec,
        " | model asset + client renderable is the identity for studio draws"));
    return true;
  }

  // NV-DXVK [VanishDiag-GlobalSnap]: parallel snapshot of engine.dll's
  // qword_192205120 (RVA 0x12205120) â€” the global "bucket dirty" bitmask
  // ORed by sub_1800B45D0 during BVH traversal. Comparing this against
  // g_vanishDiagBitmaskSnap tells us whether [a2+0x54088] is aliased to
  // qword_192205120 (same memory, just two views) or built independently
  // by an external caller (in which case we need to look elsewhere).
  volatile uint64_t g_vanishDiagGlobalSnap[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };

  // Map D3D11_BLEND â†’ VkBlendFactor.  Mirrors D3D11BlendState::DecodeBlendFactor
  // but kept local to avoid exposing internal statics.
  static VkBlendFactor mapD3D11Blend(D3D11_BLEND b, bool isAlpha) {
    switch (b) {
      case D3D11_BLEND_ZERO:              return VK_BLEND_FACTOR_ZERO;
      case D3D11_BLEND_ONE:               return VK_BLEND_FACTOR_ONE;
      case D3D11_BLEND_SRC_COLOR:         return VK_BLEND_FACTOR_SRC_COLOR;
      case D3D11_BLEND_INV_SRC_COLOR:     return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
      case D3D11_BLEND_SRC_ALPHA:         return VK_BLEND_FACTOR_SRC_ALPHA;
      case D3D11_BLEND_INV_SRC_ALPHA:     return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      case D3D11_BLEND_DEST_ALPHA:        return VK_BLEND_FACTOR_DST_ALPHA;
      case D3D11_BLEND_INV_DEST_ALPHA:    return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
      case D3D11_BLEND_DEST_COLOR:        return VK_BLEND_FACTOR_DST_COLOR;
      case D3D11_BLEND_INV_DEST_COLOR:    return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
      case D3D11_BLEND_SRC_ALPHA_SAT:     return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
      case D3D11_BLEND_BLEND_FACTOR:      return isAlpha ? VK_BLEND_FACTOR_CONSTANT_ALPHA : VK_BLEND_FACTOR_CONSTANT_COLOR;
      case D3D11_BLEND_INV_BLEND_FACTOR:  return isAlpha ? VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
      case D3D11_BLEND_SRC1_COLOR:        return VK_BLEND_FACTOR_SRC1_COLOR;
      case D3D11_BLEND_INV_SRC1_COLOR:    return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
      case D3D11_BLEND_SRC1_ALPHA:        return VK_BLEND_FACTOR_SRC1_ALPHA;
      case D3D11_BLEND_INV_SRC1_ALPHA:    return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
      default:                            return VK_BLEND_FACTOR_ONE;
    }
  }

  // Map D3D11_BLEND_OP â†’ VkBlendOp.
  static VkBlendOp mapD3D11BlendOp(D3D11_BLEND_OP op) {
    switch (op) {
      case D3D11_BLEND_OP_ADD:          return VK_BLEND_OP_ADD;
      case D3D11_BLEND_OP_SUBTRACT:     return VK_BLEND_OP_SUBTRACT;
      case D3D11_BLEND_OP_REV_SUBTRACT: return VK_BLEND_OP_REVERSE_SUBTRACT;
      case D3D11_BLEND_OP_MIN:          return VK_BLEND_OP_MIN;
      case D3D11_BLEND_OP_MAX:          return VK_BLEND_OP_MAX;
      default:                          return VK_BLEND_OP_ADD;
    }
  }

  D3D11Rtx::D3D11Rtx(D3D11DeviceContext* pContext)
    : m_context(pContext) { }

  D3D11Rtx::~D3D11Rtx() {
    if (m_startedJobs)
      jobs::stop();
  }

  Rc<DxvkSampler> D3D11Rtx::getDefaultSampler() const {
    if (m_defaultSampler == nullptr) {
      // NV-DXVK: default sampler for Remix fallback paths. The D3D11 spec
      // default (CLAMP_TO_EDGE) is wrong for world-surface sampling: Source
      // engine BSP stores UVs in world units (U=32.5, V=64.1 etc.), and
      // CLAMP collapses every sample to the edge texel â†’ flat colour on
      // every textured wall. REPEAT is the correct default for BSP/prop
      // content; UI/decal draws that actually need CLAMP will provide their
      // own sampler via PSSetSamplers, which we prefer when present.
      DxvkSamplerCreateInfo info;
      info.magFilter      = VK_FILTER_LINEAR;
      info.minFilter      = VK_FILTER_LINEAR;
      info.mipmapMode     = VK_SAMPLER_MIPMAP_MODE_LINEAR;
      info.mipmapLodBias  = 0.0f;
      info.mipmapLodMin   = -1000.0f;
      info.mipmapLodMax   =  1000.0f;
      info.useAnisotropy  = VK_FALSE;
      info.maxAnisotropy  = 1.0f;
      info.addressModeU   = VK_SAMPLER_ADDRESS_MODE_REPEAT;
      info.addressModeV   = VK_SAMPLER_ADDRESS_MODE_REPEAT;
      info.addressModeW   = VK_SAMPLER_ADDRESS_MODE_REPEAT;
      info.compareToDepth = VK_FALSE;
      info.compareOp      = VK_COMPARE_OP_NEVER;
      info.borderColor    = VkClearColorValue{};
      info.usePixelCoord  = VK_FALSE;
      m_defaultSampler = m_context->m_device->createSampler(info);
    }
    return m_defaultSampler;
  }

  void D3D11Rtx::Initialize() {
    if (!std::exchange(m_startedJobs, true)) {
      // Two threads are never ours: the game's own and the one that submits.
      const uint32_t cores = std::max(4u, std::thread::hardware_concurrency());
      const uint32_t workers = RtxOptions::Jobs::workers();
      jobs::start(workers != 0u ? std::min(workers, cores - 2u) : cores - 2u);
    }

    // --- D3D11 sensible defaults (Default layer = lowest priority) ---
    // Written to the Default layer so rtx.conf, user.conf, and all other
    // config layers override them naturally.  Without this, setDeferred()
    // writes to the Derived layer (priority 5) which stomps rtx.conf (priority 3)
    // and makes per-game config files useless.
    const RtxOptionLayer* defaults = RtxOptionLayer::getDefaultLayer();

    // FusedWorldViewMode: previously set to View here on the Default layer. That worked when
    // d3d11.dll's option storage was in the broken pre-Create() state (setDeferred no-opped) so
    // d3d11.dll's matrix-extraction code saw `None` while dxvk.dll saw `View`. Once we fixed the
    // option-population (Create(invokeCallbacks=false) populates d3d11.dll's storage too), both
    // DLLs saw `View`, but d3d11.dll's matrix-extraction was never updated to actually produce
    // fused matrices â€” it produced unfused, processCameraData rejected them all as Unknown,
    // camera became invalid, RT branch never ran.
    //
    // Fix: don't override the compile-time default. Both DLLs now read whatever
    // FusedWorldViewMode's RTX_OPTION default is (None â€” the unfused convention), which is what
    // d3d11.dll's matrix-extraction code already produces. processCameraData handles None as
    // the general case (the View/World cases are just compatibility hints).
    //   RtxOptions::fusedWorldViewModeObject().setDeferred(FusedWorldViewMode::View, defaults);

    // The engine's world is Z-up, always. This used to be guessed from the view
    // matrices, and the guess settled on Y-up: sampleAtmosphereSunLight then left
    // the sun direction unswizzled, 14 degrees above the horizon and turned into
    // the terrain, so the sun lit nothing.
    RtxOptions::zUpObject().setDeferred(true, defaults);

    // Anti-culling: D3D11 engines aggressively frustum-cull objects before
    // issuing draw calls.  Without anti-culling, off-screen objects vanish
    // from reflections, shadows, and GI.
    RtxOptions::AntiCulling::Object::enableObject().setDeferred(true, defaults);
    RtxOptions::AntiCulling::Object::enableHighPrecisionAntiCullingObject().setDeferred(true, defaults);
    RtxOptions::AntiCulling::Object::numObjectsToKeepObject().setDeferred(20000u, defaults);
    RtxOptions::AntiCulling::Object::fovScaleObject().setDeferred(2.0f, defaults);
    RtxOptions::AntiCulling::Object::farPlaneScaleObject().setDeferred(10.0f, defaults);
    RtxOptions::AntiCulling::Light::enableObject().setDeferred(true, defaults);

    // Use incoming vertex buffers directly (skip copy to staging â†’ saves VRAM + bandwidth).
    RtxOptions::useBuffersDirectlyObject().setDeferred(true, defaults);

    // --- Fallback lighting ---
    // D3D11 has no legacy lighting API â€” all lighting is shader-driven,
    // so Remix never receives explicit light definitions from the application.
    // Force the fallback light to Always so the scene is lit even if there are
    // no Remix USD light assets placed yet.  Use a bright distant light that
    // produces reasonable illumination for most indoor/outdoor scenes.
    LightManager::fallbackLightModeObject().setDeferred(LightManager::FallbackLightMode::Always, defaults);
    LightManager::fallbackLightTypeObject().setDeferred(LightManager::FallbackLightType::Sphere, defaults);
    // NV-DXVK: sphere-light fallback tuned for TF2 world-unit scale (1 unit
    // â‰ˆ 1 inch). Sphere is co-located at the camera so inverse-square
    // falloff is minimal across the player's immediate view â€” everywhere you
    // look gets lit. Large radius + high radiance compensates for the camera
    // being effectively inside the sphere (emission from the far side of
    // the sphere surface still reaches nearby geometry). Direction / angle
    // entries are kept for the Distant variant but ignored for Sphere.
    LightManager::fallbackLightRadianceObject().setDeferred(Vector3(500.0f, 500.0f, 500.0f), defaults);
    LightManager::fallbackLightRadiusObject().setDeferred(36.0f, defaults);
    LightManager::fallbackLightPositionOffsetObject().setDeferred(Vector3(0.0f, 0.0f, 0.0f), defaults);
    // NV-DXVK: suppress bloom halos on walls. Remix's default bloom threshold
    // (0.25 linear) was tuned for game outputs that already include bloom
    // baked in; Remix's fallback-lit pixels easily exceed it, producing
    // visible glow halos around lit walls. Raise threshold so only true
    // emissives (lightmaps, muzzle flashes, screens) trigger bloom.
    DxvkBloom::luminanceThresholdObject().setDeferred(5.0f, defaults);
    LightManager::fallbackLightDirectionObject().setDeferred(Vector3(-0.3f, -1.0f, 0.5f), defaults);
    LightManager::fallbackLightAngleObject().setDeferred(5.0f, defaults);

    // Start with the Remix developer menu visible so users can verify Remix is
    // active.  showUI has NoSave flag, so rtx.conf cannot override it through
    // the normal config layer path â€” setting it here on Default ensures the
    // menu is open on first frame.  Alt+X toggle still works (writes to Derived).
    RtxOptions::showUIObject().setDeferred(UIType::Advanced, defaults);
  }

  // The first 16 digits of a shader's SHA1 as a number, in the order they are written in.
  static XXH64_hash_t sha1HashPrefix64(const Sha1Hash& sha1) {
    auto bswap32 = [](uint32_t x) {
      return ((x >> 24) & 0x000000FFu)
           | ((x >>  8) & 0x0000FF00u)
           | ((x <<  8) & 0x00FF0000u)
           | ((x << 24) & 0xFF000000u);
    };
    const uint64_t high = bswap32(sha1.dword(0));
    const uint64_t low  = bswap32(sha1.dword(1));
    return (high << 32) | low;
  }

  // USE THIS, NOT `static thread_local`, INSIDE A LAMBDA. MSVC names a lambda by
  // a hash that changes when the file is edited, so a live patch sees its
  // thread_locals as new ones, which Live++ cannot add: the first patched draw
  // read 0x994f0 into a 0x28360-byte TLS block and crashed (2026-12-23). A
  // second variable of the same T needs its own Id.
  template<int Id, typename T>
  static T& lambdaTls() {
    static thread_local T value {};
    return value;
  }

  // Whether a shader died since the last call with this `seen`. A map keyed on shader addresses has to be
  // emptied then: a new shader can get a dead one's address, and would be served its entry.
  static bool shaderDied(uint64_t& seen) {
    const uint64_t now = g_shaderEpoch.load(std::memory_order_relaxed);
    if (seen == now)
      return false;
    seen = now;
    return true;
  }

  template<size_t NumRoles>
  struct PsRoleSlotsT {   // a lambda-local type would put the hash back in the name
    std::array<uint32_t, NumRoles> slots;
    std::vector<uint32_t> samplerSlots;
    std::vector<uint32_t> preferredSamplerSlots;
  };

  // ================================================================

  // The thread_local s_xfAbortLive / s_xfAbortCarrier that lived here are GONE.
  // Their writer is the chain worker and their reader is the frame thread, so
  // thread_local was never a storage class either of them could work under --
  // see s_xfAbortLiveA / s_xfAbortCarrierA for the atomics that replaced them.

  // NV-DXVK [CpuCalib]: measured cycles-per-microsecond for THIS machine.
  // The [Perf.SdThreads] stall computation previously hardcoded 5000
  // cycles/us (5 GHz) â€” wrong on this CPU, which inflates the apparent
  // stall (wall - cycles/rate) by whatever the assumption is off by.
  // Calibrate once with short busy-spins: QueryThreadCycleTime counts only
  // cycles the thread actually executed, so preemption during a spin can
  // only LOWER the measured ratio â€” taking the max over 8 spins converges
  // on the true sustained (boost) rate, which is also the rate SubmitDraw
  // runs at under load. One-time cost ~8 ms at first window emit.
  static int64_t getCalibratedCyclesPerUs() {
    static const int64_t s_cyclesPerUs = []() -> int64_t {
      int64_t best = 0;
      for (int i = 0; i < 8; ++i) {
        uint64_t c0 = 0, c1 = 0;
        QueryThreadCycleTime(GetCurrentThread(), &c0);
        const auto w0 = std::chrono::steady_clock::now();
        volatile uint64_t sink = 0;
        while (std::chrono::duration_cast<std::chrono::microseconds>(
                 std::chrono::steady_clock::now() - w0).count() < 1000) {
          sink += 1;
        }
        QueryThreadCycleTime(GetCurrentThread(), &c1);
        const int64_t us = std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - w0).count();
        if (us > 0) {
          const int64_t rate = int64_t(c1 - c0) / us;
          if (rate > best) {
            best = rate;
          }
        }
      }
      if (best <= 0) {
        best = 5000;  // calibration failed â€” keep the old assumption
      }
      Logger::info(str::format(
        "[Perf.CpuCalib] cyclesPerUs=", best,
        " (~", best / 1000, ".", (best % 1000) / 100, " GHz sustained;",
        " replaces the hardcoded 5000 in stall math)"));
      return best;
    }();
    return s_cyclesPerUs;
  }
  // Whether the draw's first render target is this image.
  static bool drawsInto(const D3D11ContextState& st, const Rc<DxvkImage>& image) {
    const auto* rtv = st.om.renderTargetViews[0].ptr();
    return rtv != nullptr && rtv->GetImageView() != nullptr && rtv->GetImageView()->image() == image;
  }

  // Whether a value locked for this map still holds. The 3D skybox's scale and
  // anchor are constants of a map, not of the session: a new map contradicts them
  // in every capture, and after `frames` of those in a row the lock is given up.
  static bool staysLocked(bool locked, uint32_t& agreeing, bool agrees, uint32_t frames) {
    if (!locked)
      return false;
    agreeing = agrees ? frames : agreeing - 1u;
    return agreeing != 0u;
  }

  // The game draws the gun, the hands and the gun's screen from the player's own camera but with a
  // field of view of their own, in the front tenth of the depth range. Where such a draw's shader
  // finds c_cameraOrigin and, right behind it, c_cameraRelativeToClip; nothing for other draws.
  // The inside of a cockpit, in the front twentieth, has a camera of its own altogether: see applyOwnCamera.
  static std::optional<D3D11CommonShader::CBFieldLoc> ownFovCamera(const D3D11VertexShader* vs, float maxDepth) {
    if (vs == nullptr || maxDepth >= 0.99f)
      return std::nullopt;
    const auto origin = vs->GetCommonShader()->FindCBField("CBufCommonPerCamera", "c_cameraOrigin");
    const auto clip = vs->GetCommonShader()->FindCBField("CBufCommonPerCamera", "c_cameraRelativeToClip");
    if (!origin || !clip || origin->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
        || clip->slot != origin->slot || clip->offset != origin->offset + 12)
      return std::nullopt;
    return origin;
  }

  // Widens such a draw across the view, about its own camera, by as much as its field of view is
  // narrower than the main one. Seen through the main camera it then covers the pixels it does in the game.
  // ponytail: the main field of view is last frame's, so a zoom is one frame late.
  static void applyOwnFov(DrawCallTransforms& transforms, const float* camera, const Matrix4d& mainProjection) {
    if (camera == nullptr)
      return;
    const Vector3d origin(camera[0], camera[1], camera[2]);
    Matrix4d widen;
    for (int axis = 0; axis < 2; ++axis) {   // the matrix's first two rows: right and up, times the zoom
      const float* row = camera + 3 + 4 * axis;
      const Vector3d direction(row[0], row[1], row[2]);
      const double zoom = length(direction);
      const double main = std::abs(double(mainProjection[axis][axis]));
      const double ratio = zoom / main;
      if (!std::isfinite(ratio) || ratio < 0.1 || ratio > 10.0)
        return;
      for (int c = 0; c < 3; ++c)
        for (int r = 0; r < 3; ++r)
          widen[c][r] += (ratio - 1.0) * direction[c] * direction[r] / (zoom * zoom);
    }
    for (int r = 0; r < 3; ++r)
      widen[3][r] = origin[r] - (widen[0][r] * origin[0] + widen[1][r] * origin[1] + widen[2][r] * origin[2]);
    transforms.objectToWorld = Matrix4(widen * Matrix4d(transforms.objectToWorld));
    transforms.objectToView = transforms.worldToView * transforms.objectToWorld;
  }

  // The cockpit is a small scene of its own near the map's origin, with its own camera, drawn over the picture.
  // Such a draw moves to where the frame's main camera sees it exactly as its own camera does: the same distance
  // ahead, and as far to the side as covers the same pixels.
  static void applyOwnCamera(DrawCallTransforms& transforms, const float* camera) {
    if (camera == nullptr)
      return;
    const float* w = g_latchedMainW2v;   // by rows, as is the projection; latched by this frame's first draw
    const float* p = g_latchedMainV2p;
    if (p[0] == 0.0f || p[5] == 0.0f || p[14] == 0.0f)
      return;
    // Its right, up and forward (each times its zoom), and the main camera's (each over its zoom).
    const float* from[3] = { camera + 3, camera + 7, camera + 15 };
    const float perZoom[3] = { 1.0f / p[0], 1.0f / p[5], p[14] };
    Matrix4d move;
    for (int c = 0; c < 3; ++c)
      for (int r = 0; r < 3; ++r) {
        move[c][r] = 0.0;
        for (int axis = 0; axis < 3; ++axis)
          move[c][r] += double(w[4 * axis + r]) * perZoom[axis] * from[axis][c];
      }
    for (int r = 0; r < 3; ++r)
      move[3][r] = -(double(w[r]) * w[3] + double(w[4 + r]) * w[7] + double(w[8 + r]) * w[11])
                 - (move[0][r] * camera[0] + move[1][r] * camera[1] + move[2][r] * camera[2]);
    transforms.objectToWorld = Matrix4(move * Matrix4d(transforms.objectToWorld));
    const auto fromRows = [](const float* m) {
      return Matrix4(m[0], m[4], m[8], m[12], m[1], m[5], m[9], m[13], m[2], m[6], m[10], m[14], m[3], m[7], m[11], m[15]);
    };
    transforms.worldToView = fromRows(w);
    transforms.viewToProjection = fromRows(p);
    transforms.objectToView = transforms.worldToView * transforms.objectToWorld;
  }

  // A draw in the front of the depth range: the gun or, in the front twentieth, the cockpit.
  static void placeNearDraw(DrawCallTransforms& transforms, const float* camera, float maxDepth, const Matrix4d& mainProjection, uint32_t count) {
    // The game shifts these cameras by part of a pixel each frame for its anti-aliasing, which leans right and up
    // towards forward. The main camera here has no such shift, so without taking it out the cockpit shakes.
    float steady[19];
    if (camera != nullptr) {
      std::copy_n(camera, 19, steady);
      camera = steady;
      const float* forward = steady + 15;
      for (float* axis : { steady + 3, steady + 7 }) {
        const float lean = axis[0] * forward[0] + axis[1] * forward[1] + axis[2] * forward[2];
        for (int i = 0; i < 3; ++i)
          axis[i] -= lean * forward[i];
      }
    }
    if (maxDepth > 0.08f)
      return applyOwnFov(transforms, camera, mainProjection);
    static std::atomic<uint32_t> s_logged { 0u };
    if (camera != nullptr && s_logged.fetch_add(1u) < 24u) {
      const auto& t = transforms.objectToWorld;
      Logger::info(str::format("[Cockpit] count=", count, " from=(", t[3][0], ",", t[3][1], ",", t[3][2], ") x=(", t[0][0], ",", t[0][1], ",", t[0][2],
        ") camera=(", camera[0], ",", camera[1], ",", camera[2], ") right=(", camera[3], ",", camera[4], ",", camera[5],
        ") up=(", camera[7], ",", camera[8], ",", camera[9], ") forward=(", camera[15], ",", camera[16], ",", camera[17],
        ") main zoom=", g_latchedMainV2p[0], ",", g_latchedMainV2p[5], ",", g_latchedMainV2p[14]));
    }
    applyOwnCamera(transforms, camera);
  }

  // Whether a camera is the 3D skybox's own (same 4 units as deriveSubViewFlags).
  static bool isSkyCamera(const float origin[3]) {
    float distSq = 0.0f;
    for (int i = 0; i < 3; ++i)
      distSq += (origin[i] - g_engineSkyCamOrigin[i]) * (origin[i] - g_engineSkyCamOrigin[i]);
    return g_engineSkyCamOriginValid != 0u && distSq < 4.0f * 4.0f;
  }

  // Whether a draw's surface has its light painted in: nothing for the game's lights to work on. True of the far
  // backdrops of the 3D skybox, its dome among them.
  static bool drawsPainted(const D3D11ContextState& st) {
    if (st.vs.shader == nullptr || st.ps.shader == nullptr || st.ia.inputLayout == nullptr)
      return false;
    const D3D11CommonShader* const vsc = st.vs.shader->GetCommonShader();
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    if (vsc == nullptr || psc == nullptr || vsc->WritesNonSystemColor() || !psc->HasColorOutput()
        || memoResourceSlot(psc, "s_globalLights") != UINT32_MAX)
      return false;
    for (const D3D11RtxSemantic& s : st.ia.inputLayout->GetRtxSemantics())
      if (!s.perInstance && s.index == 0u && std::strncmp(s.name, "NORMAL", 6) == 0)
        return false;
    return true;
  }

  // Whether this draw is the 3D skybox's dome. The main camera draws with the same shaders, so the draw's camera must be
  // the skybox's own.
  static bool psPerCameraFloats(const D3D11ContextState& st, const char* field, float* v, size_t count);
  static bool psPerCameraFloat(const D3D11ContextState& st, const char* field, float& v);
  static bool isSkyDome(const D3D11ContextState& st) {
    if ((g_vanishDiagCapturedA3 & 0x10u) == 0u)
      return false;
    float origin[3];
    // Without a camera it is a pass over the whole picture (blur, bloom). Those come after the sky and have the same traits:
    // taken for it, they put out its fog and were painted into the light it gives (2026-12-29).
    if (g_engineSkyCamOriginValid == 0u || st.ps.shader == nullptr || !psPerCameraFloats(st, "c_cameraOrigin", origin, 3) || !isSkyCamera(origin))
      return false;
    return drawsPainted(st);
  }

  static void captureEngineFog(const D3D11ContextState& st, uint32_t frame, const Vector3& main);
  static void captureSkyFog(const D3D11ContextState& st);
  static bool isOutlineLayer(const D3D11ContextState& st);
  static bool psIsSpriteCard(const D3D11PixelShader* ps);
  static bool psOnlyBendsBackground(const D3D11PixelShader* ps);
  static void noteHeldShield(const D3D11ContextState& st, D3D11BlendState* blend, uint32_t frame);

  // Shadow maps and depth passes: ray tracing needs none of them.
  static bool isDepthOnlyDraw(const D3D11ContextState& st) {
    if (st.ps.shader == nullptr)
      return true;
    for (const auto& rtv : st.om.renderTargetViews)
      if (rtv != nullptr)
        return false;
    return true;
  }

  static bool nativePropsSkipSingle(const D3D11ContextState& st, uint32_t frame, UINT startIndex, INT baseVertex, UINT startInstance = 0u);
  static bool nativePropsSkipBones(const D3D11ContextState& st, uint32_t frame, const std::vector<uint8_t>& boneList, UINT copies, UINT startInstance);
  static bool nativeMarkNote(const D3D11ContextState& st, uint32_t frame, UINT indexCount, UINT startIndex, INT baseVertex);
  static bool nativeGroupNote(const D3D11ContextState& st, uint32_t frame, UINT copies, UINT startInstance);
  static uint32_t g_heldShieldFrame = 0;   // the last one that drew a shield with the gun's camera; frame thread only
  static void setDrawState(D3D11Rtx* rtx, const D3D11ContextState& st);
  static bool cameraFloats(const D3D11ContextState& st, const char* field, float* v, size_t count);
  static void noteGameTime(const D3D11ContextState& st);   // water, shields and flames move by it
  static void modelIsListed();    // it is of a prop from the engine's list, or of a group of them
  static void modelNeedsDraws();   // the model call being drawn, if one is, has to be drawn every frame
  static UINT s_drawStartInstance = 0u;   // of the draw being looked at, if it is of a group
  static bool drawsInstance(const D3D11ContextState& st, float (&instance)[28], Vector3& where, UINT startInstance = 0u);

  // The 3D skybox's fog is only in the constants its dome is drawn with. The sky itself is drawn by RtxContext::drawSkyModels.
  static void noteSkyFog(const D3D11ContextState& st) {
    if (st.vs.shader == nullptr)
      return;
    if (!isSkyDome(st))
      return;
    // The dome goes into the HDR scene. HUD text and masks, drawn into 8-bit targets, have the same traits.
    const auto& target = st.om.renderTargetViews[0];
    const VkFormat format = target != nullptr && target->GetImageView() != nullptr ? target->GetImageView()->info().format : VK_FORMAT_UNDEFINED;
    if (format == VK_FORMAT_R16G16B16A16_SFLOAT || format == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
      captureSkyFog(st);
  }

  // The outlines are drawn before the game's final pass, by D3D11 as the HUD is. With the picture put in ahead of them,
  // where the last frame had it, D3D11 keeps the images until the HUD is done, and the GPU changes sides once.
  void D3D11Rtx::putPictureEarly() {
    D3D11Native* const native = D3D11Native::get();
    if (native == nullptr || native->hasImages() || m_pictureEarly != nullptr || m_compositeOutputLastFrame == nullptr || m_compositeOutputThisFrame != nullptr)
      return;
    m_pictureEarly = m_compositeOutputLastFrame;
    native->takeScreenTouched();
    m_context->EmitCs([dst = m_pictureEarly](DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->blitLastPictureToCompositeOut(dst);
    });
  }

  // Remix's picture replaces the game's own at the end of its post-processing, below the HUD.
  void D3D11Rtx::takePictureDraws() {
    const D3D11ContextState& st = m_context->m_state;
    // The last draw was the game's final pass: put our picture over its output, ahead of this draw of the HUD.
    if (m_compositeOutputPending != nullptr) {
      D3D11Native* const native = D3D11Native::get();
      const bool there = m_pictureEarly == m_compositeOutputPending && native != nullptr && !native->takeScreenTouched();
      if (native != nullptr && !there)
        native->giveBack(m_context);
      m_context->EmitCs([dst = std::exchange(m_compositeOutputPending, nullptr), there](DxvkContext* ctx) {
        auto* rtx = static_cast<RtxContext*>(ctx);
        if (!there)
          rtx->blitLastPictureToCompositeOut(dst);
        rtx->requestCompositeIntercept();
      });
    }
    // This one is it if its shader reads CBufEnginePost and it covers the whole of an 8-bit target.
    if (st.ps.shader != nullptr && st.ps.shader->GetCommonShader()->FindCBuffer("CBufEnginePost") != nullptr) {
      auto* const rtv = st.om.renderTargetViews[0].ptr();
      const Rc<DxvkImageView> view = rtv != nullptr ? rtv->GetImageView() : nullptr;
      if (view != nullptr && view->image() != nullptr && st.rs.numViewports > 0) {
        const auto& target = view->image()->info();
        const bool eightBit = target.format == VK_FORMAT_R8G8B8A8_SRGB || target.format == VK_FORMAT_R8G8B8A8_UNORM
                           || target.format == VK_FORMAT_B8G8R8A8_SRGB || target.format == VK_FORMAT_B8G8R8A8_UNORM;
        const D3D11_VIEWPORT& vp = st.rs.viewports[0];
        if (eightBit && target.extent.depth == 1 && std::abs(vp.Width - float(target.extent.width)) < 1.0f
            && std::abs(vp.Height - float(target.extent.height)) < 1.0f)
          m_compositeOutputPending = m_compositeOutputThisFrame = view->image();
      }
    }
  }

  // Whether a draw that no pass of the scene or the picture claims belongs to the HUD or a menu: its shader places
  // nothing in the world. The game's post-processing does not either, and is told by its quad over the whole screen.
  bool D3D11Rtx::drawsHud(const GameDraw& d) const {
    const D3D11ContextState& st = m_context->m_state;
    const D3D11InputLayout* const layout = st.ia.inputLayout.ptr();
    if (layout == nullptr || layout->GetRtxSemantics().empty())
      return true;
    const std::vector<D3D11RtxSemantic>& semantics = layout->GetRtxSemantics();
    const D3D11VsClassification::Kind kind = D3D11VsClassifier::classify(
      st.vs.shader != nullptr ? st.vs.shader->GetCommonShader() : nullptr, semantics).kind;
    if (kind != D3D11VsClassification::Kind::UI && kind != D3D11VsClassification::Kind::Unknown)
      return false;
    const D3D11RtxSemantic* position = nullptr;
    uint32_t perVertex = 0;
    bool coordinates = false;
    for (const D3D11RtxSemantic& s : semantics) {
      coordinates |= std::strncmp(s.name, "TEXCOORD", 8) == 0;
      if (s.perInstance)
        continue;
      ++perVertex;
      if (position == nullptr && s.index == 0u && std::strncmp(s.name, "POSITION", 8) == 0)
        position = &s;
    }
    if (position == nullptr || (position->format != VK_FORMAT_R32G32B32_SFLOAT && position->format != VK_FORMAT_R32G32B32A32_SFLOAT
        && position->format != VK_FORMAT_R16G16B16A16_SFLOAT && position->format != VK_FORMAT_R16G16B16_SFLOAT && position->format != VK_FORMAT_R32G32_UINT))
      return false;
    // Nothing but a place in the level: a depth pass.
    if (perVertex == 1u && !coordinates && position->inputSlot == 0u && position->byteOffset == 0u
        && (position->format == VK_FORMAT_R32G32_UINT || position->format == VK_FORMAT_R32G32B32_SFLOAT))
      return false;
    const auto& vb = st.ia.vertexBuffers[position->inputSlot];
    if (vb.buffer == nullptr || (d.indexed && st.ia.indexBuffer.buffer == nullptr))
      return false;
    if (d.count > 6u || position->format != VK_FORMAT_R32G32B32_SFLOAT)
      return true;
    const RasterBuffer corners(vb.buffer->GetBufferSlice(vb.offset), position->byteOffset, vb.stride, position->format);
    const auto* const p = reinterpret_cast<const float*>(corners.mapPtr(corners.offsetFromSlice()));
    return p == nullptr || std::abs(p[0]) > 1.5f || std::abs(p[1]) > 1.5f || std::abs(p[2]) > 1.0f;
  }

  D3D11Rtx::DrawUse D3D11Rtx::classifyDraw(const GameDraw& d) {
    const D3D11ContextState& st = m_context->m_state;
    const uint32_t frame = gameFrame();
    const bool depthOnly = isDepthOnlyDraw(st);
    setDrawState(this, st);
    if (depthOnly && m_compositeOutputPending == nullptr)
      return DrawUse::Unused;

    if (d.indexed && !depthOnly) {
      const bool known = nativePropsSkipBones(st, frame, m_fullBoneCache, d.copies, d.startInstance)
        || (d.copies > 1u ? nativeGroupNote(st, frame, d.copies, d.startInstance)
                          : nativePropsSkipSingle(st, frame, d.start, d.base, d.startInstance)
                              || (m_compositeOutputPending == nullptr && nativeMarkNote(st, frame, d.count, d.start, d.base)));
      if (known)
        return DrawUse::Scene;
    }

    latchEngineCameraForDraws();
    takePictureDraws();

    const bool points = st.ia.primitiveTopology == D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
    if (points && d.copies == 1u) {
      modelNeedsDraws();
      captureHeatHaze(d.indexed, d.count, d.start, d.base);   // particles
    }
    if (depthOnly || d.count < 3u || (st.ia.primitiveTopology != D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST
                                      && st.ia.primitiveTopology != D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP))
      return DrawUse::Unused;

    noteHeldShield(st, st.om.cbState, frame);
    const bool ownLayer = psOnlyBendsBackground(st.ps.shader.ptr()) || psIsSpriteCard(st.ps.shader.ptr());
    if (ownLayer || g_heldShieldFrame == frame)
      modelNeedsDraws();
    if (ownLayer && d.copies == 1u)
      captureHeatHaze(d.indexed, d.count, d.start, d.base);
    if ((ownLayer || RtxOptions::tf2DisableAlphaSurfaces()) && st.om.cbState != nullptr && st.om.cbState->Desc()->RenderTarget[0].BlendEnable)
      return DrawUse::Unused;

    if (d.count <= 6u && HarvestEnginePostAndForward())
      return DrawUse::Unused;
    const D3D11_DEPTH_STENCIL_DESC* const depth = st.om.dsState != nullptr ? st.om.dsState->Desc() : nullptr;
    // The game's ambient occlusion is made in layers of one picture. Nothing of the HUD is.
    const auto& target = st.om.renderTargetViews[0];
    if (target != nullptr && target->GetImageView() != nullptr && target->GetImageView()->imageInfo().numLayers > 1u)
      return DrawUse::Unused;
    const bool overAll = depth != nullptr && !depth->DepthEnable && depth->DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO && d.count <= 6u;
    const bool overPicture = m_compositeOutputThisFrame != nullptr && m_compositeOutputPending == nullptr && drawsInto(st, m_compositeOutputThisFrame);
    return overAll || overPicture || drawsHud(d) ? DrawUse::Screen : DrawUse::Unused;
  }

  // The game's own depth is never drawn while the scene is traced. What needs it gets Remix's: the outlines, and the panels
  // that hang in the level (nameplates, screens), which walls have to hide.
  static bool testsDepth(const D3D11ContextState& st) {
    const D3D11DepthStencilState* const ds = st.om.dsState;
    return st.om.depthStencilView != nullptr && (ds == nullptr || (ds->Desc()->DepthEnable && ds->Desc()->DepthFunc != D3D11_COMPARISON_ALWAYS));
  }

  // Something of the scene is in this view: a draw of it, or a model placed from its call. What comes once a frame is read
  // from the constants of the view.
  void D3D11Rtx::beginScene() {
    if (s_presentBlocked.load(std::memory_order_relaxed))
      return;
    const D3D11ContextState& st = m_context->m_state;
    const uint32_t frame = gameFrame();
    ++m_drawCallID;
    m_remixActiveThisFrame.store(true, std::memory_order_release);
    if (RtxOptions::useEngineSun())
      CaptureEngineSunFromCb();
    SubmitEngineLights();
    float at[3];
    if (!cameraFloats(st, "c_cameraOrigin", at, 3))
      return;
    const float maxDepth = st.rs.viewports[0].MaxDepth;
    // How the game's depth is made, for prepareDepth: the main camera's, not the gun's or the 3D sky's.
    if (maxDepth > 0.99f && !isSkyCamera(at)) {
      captureEngineFog(st, frame, m_lastFanoutCamOrigin);
      float zNear = 0.0f, maxZ = 0.0f;
      if (m_sceneDepthFrame != frame && cameraFloats(st, "c_zNear", &zNear, 1) && cameraFloats(st, "c_viewportMaxZ", &maxZ, 1) && zNear > 0.0f && maxZ > 0.0f) {
        m_sceneDepthFrame = frame;
        m_sceneNear = zNear;
        m_sceneMaxZ = maxZ;
        noteGameTime(st);
      }
    }
    // The pilot's eye, from what is drawn in the hand. Riding a Titan, the frame's camera is not where the pilot looks from.
    if (maxDepth <= 0.08f) {
      tf2::g_pilotEyeX.store(at[0], std::memory_order_relaxed);
      tf2::g_pilotEyeY.store(at[1], std::memory_order_relaxed);
      tf2::g_pilotEyeZ.store(at[2], std::memory_order_relaxed);
      tf2::g_pilotEyeValid.store(true, std::memory_order_relaxed);
    }
  }

  void D3D11Rtx::takeDraw(const GameDraw& d) {
    ++m_rawDrawCount;
    if (s_presentBlocked.load(std::memory_order_relaxed))
      return;
    D3D11Native* const native = m_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE ? D3D11Native::get() : nullptr;
    D3D11Native::Draw drawn { d.indexed, d.count, d.copies, d.start, d.base, d.startInstance };
    // The game's outlines: each such object is drawn into a picture of numbers, and passes over the screen, which read that
    // as idBuffer, make the lines (isOutlineLayer). Nothing outlined, nothing to do.
    const D3D11CommonShader* const psc = m_context->m_state.ps.shader != nullptr ? m_context->m_state.ps.shader->GetCommonShader() : nullptr;
    if (psc != nullptr && (m_remixActiveLastFrame || m_remixActiveThisFrame.load(std::memory_order_acquire))) {
      const bool object = psc->FindCBuffer("CBufHighlightGeometryDynamic") != nullptr;
      if (object) {
        modelNeedsDraws();
        if (!outlined())
          Logger::info(str::format("[Outlines] an object is outlined, f=", gameFrame()));
        m_outlinesFrame = gameFrame();
      }
      if (object || (d.count <= 6u && psc->FindResourceSlot("idBuffer") != UINT32_MAX)) {
        drawn.outlines = true;
        drawn.depthSlot = object ? UINT32_MAX : psc->FindResourceSlot("primaryDepthBuffer");
        if (native != nullptr && outlined() && (drawn.depthSlot == UINT32_MAX || m_sceneMaxZ > 0.0f)) {
          putPictureEarly();
          native->draw(m_context, drawn, { m_screenExtent.width, m_screenExtent.height, m_sceneNear, m_sceneMaxZ });
        }
        return;
      }
    }
    s_drawStartInstance = d.startInstance;
    const DrawUse use = classifyDraw(d);
    if (use == DrawUse::Screen)
      modelNeedsDraws();
    if (use == DrawUse::Scene) {
      beginScene();
    }
    // Before the first object of a frame, the frame before says whether this one is traced or is a menu. Shadow maps, the
    // game's depth pass and its ambient occlusion come there. The last is made of quads that look like the HUD's.
    const bool active = m_remixActiveThisFrame.load(std::memory_order_acquire);
    const bool early = !active && m_remixActiveLastFrame;
    const D3D11DepthStencilState* const depthState = m_context->m_state.om.dsState;
    const bool pass = use == DrawUse::Screen && early && d.count <= 6u && depthState != nullptr && !depthState->Desc()->DepthEnable;
    if (native == nullptr || pass || (use != DrawUse::Screen && (active || early)))
      return;
    D3D11Native::Depth sceneDepth;
    if (use == DrawUse::Screen && active && m_sceneMaxZ > 0.0f && testsDepth(m_context->m_state)) {
      const auto& target = m_context->m_state.om.renderTargetViews[0];
      const VkExtent3D size = target != nullptr && target->GetImageView() != nullptr ? target->GetImageView()->imageInfo().extent : VkExtent3D {};
      if (size.width == m_screenExtent.width && size.height == m_screenExtent.height)
        sceneDepth = { size.width, size.height, m_sceneNear, m_sceneMaxZ };
    }
    drawn.traced = active || early;
    native->draw(m_context, drawn, sceneDepth);
  }

  void D3D11Rtx::OnDraw(UINT vertexCount, UINT startVertex) {
    takeDraw(GameDraw { false, vertexCount, startVertex });
  }

  void D3D11Rtx::OnDrawIndexed(UINT indexCount, UINT startIndex, INT baseVertex) {
    if (!s_presentBlocked.load(std::memory_order_relaxed))
      noteSkyFog(m_context->m_state);
    takeDraw(GameDraw { true, indexCount, startIndex, baseVertex });
  }

  void D3D11Rtx::OnDrawInstanced(UINT vertexCountPerInstance, UINT instanceCount, UINT startVertex, UINT startInstance) {
    if ((m_remixActiveLastFrame || m_remixActiveThisFrame.load(std::memory_order_acquire)) && !s_presentBlocked.load(std::memory_order_relaxed)
        && isOutlineLayer(m_context->m_state)) {
      D3D11Native* const native = m_context->GetType() == D3D11_DEVICE_CONTEXT_IMMEDIATE ? D3D11Native::get() : nullptr;
      D3D11Native::Draw d { false, vertexCountPerInstance, instanceCount, startVertex, 0, startInstance };
      d.overScene = true;
      if (native != nullptr && outlined())   // else what it lays over the picture was not made
        native->draw(m_context, d, {});
      return;
    }
    takeDraw(GameDraw { false, vertexCountPerInstance, startVertex, 0, instanceCount, startInstance });
  }

  void D3D11Rtx::OnDrawIndexedInstanced(UINT indexCountPerInstance, UINT instanceCount, UINT startIndex, INT baseVertex, UINT startInstance) {
    takeDraw(GameDraw { true, indexCountPerInstance, startIndex, baseVertex, instanceCount, startInstance });
  }

  // [ViewModelFx]: the Titan's shield is an effect on the first-person weapon model. The game removes all
  // effects from that model at the first data update after it changed. When one long frame holds both the
  // switch to the shield and its start, the shield's own effect is there by then and went with them: the
  // shield worked but was not seen. So remove only what was on the model when the switch was made.
  struct ViewModelFx {
    void (*newModel)(uint8_t* entity) = nullptr;
    void (*dataChanged)(uint8_t* net, uint32_t type) = nullptr;
    int (*modelIndex)(uint8_t* entity) = nullptr;
    void (*removeEffect)(uint8_t* effects, void* effect) = nullptr;
    uint8_t (*predicting)(void* prediction) = nullptr;
    uint8_t (*firstTime)(void* prediction) = nullptr;
    void** prediction = nullptr;
    const uint8_t** entities = nullptr;
    int32_t toEntity = 0, lastIndex = 0, weapon = 0, clearsFlag = 0, effects = 0;
    // The last switch, and the effects that were on the model then. Only the game's main thread uses these.
    uint8_t* switchedNet = nullptr;
    uint32_t switchedTo = ~0u;
    std::vector<void*> before;
  };
  static ViewModelFx g_viewModelFx;

  // [ShieldFx]: TEMPORARY. While the shield key is watched: every effect made on the first-person model, and
  // every attachment point asked of it, with the caller in client.dll and whether the game was predicting.
  static std::atomic<int64_t> g_shieldWatchUntil { 0 };   // steady clock, ms
  static int (*g_shieldLookup)(void* self, const char* name) = nullptr;
  static uint8_t (*g_shieldAttachment)(void* self, int index, void* out) = nullptr;
  static void (*g_shieldFxMade)(void* self, const char* name, void* effect) = nullptr;

  static bool shieldWatched() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() < g_shieldWatchUntil.load(std::memory_order_relaxed);
  }

  static std::string shieldCallers() {
    void* frames[14] = {};
    const USHORT n = RtlCaptureStackBackTrace(2, 14, frames, nullptr);
    const uintptr_t client = reinterpret_cast<uintptr_t>(GetModuleHandleA("client.dll"));
    std::string text = str::format(" predicting=", uint32_t(g_viewModelFx.predicting(*g_viewModelFx.prediction)),
      " first=", uint32_t(g_viewModelFx.firstTime(*g_viewModelFx.prediction)), " from", std::hex);
    for (USHORT i = 0; i < n; ++i) {
      const uintptr_t at = reinterpret_cast<uintptr_t>(frames[i]) - client;
      if (at < 0x4000000) text += str::format(" ", std::hex, at, std::dec);
    }
    return text;
  }

  static int shieldLookup(void* self, const char* name) {
    const int index = g_shieldLookup(self, name);
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] asked point '", name != nullptr ? name : "", "' = ", index, shieldCallers()));
    return index;
  }

  static uint8_t shieldAttachment(void* self, int index, void* out) {
    const uint8_t ok = g_shieldAttachment(self, index, out);
    if ((ok & 1) == 0 && shieldWatched()) Logger::info(str::format("[ShieldFx] NO position for point ", index, shieldCallers()));
    return ok;
  }

  static void shieldFxMade(void* self, const char* name, void* effect) {
    g_shieldFxMade(self, name, effect);
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] made ", name != nullptr ? name : "?", shieldCallers()));
  }

  using ShieldCharge_t = int64_t (*)(uint8_t* weapon);
  using ShieldPlay_t = int64_t (*)(uint8_t* weapon, const char* view, const char* world, const char* point, int64_t flag, int64_t extra);
  using ShieldPlayAt_t = int64_t (*)(uint8_t* weapon, const char* view, const char* world, int64_t viewPoint, int64_t worldPoint, int64_t extra);
  using ShieldMake_t = int64_t (*)(const uint8_t* effect, uint64_t slot);
  static ShieldCharge_t g_shieldBegin = nullptr, g_shieldEnd = nullptr;
  static ShieldPlay_t g_shieldPlay = nullptr;
  static ShieldPlayAt_t g_shieldPlayAt = nullptr;
  static ShieldMake_t g_shieldMake = nullptr;

  static std::string shieldModelState() {
    uint32_t weapon = ~0u; int effects = -1;
    const uintptr_t net = reinterpret_cast<uintptr_t>(g_viewModelFx.switchedNet);
    SIZE_T got = 0;
    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(net + g_viewModelFx.weapon), &weapon, 4, &got);
    ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<const void*>(net + g_viewModelFx.effects + 0x28), &effects, 4, &got);
    return str::format(" model weapon=", std::hex, weapon, std::dec, " effects=", effects);
  }
  static uint32_t shieldHandle(const uint8_t* entity) { return entity != nullptr ? *reinterpret_cast<const uint32_t*>(entity + 8) : ~0u; }
  static const char* shieldText(const char* s) { return s != nullptr ? s : "-"; }

  static int64_t shieldBegin(uint8_t* weapon) {
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] script start of ", std::hex, shieldHandle(weapon), std::dec, shieldModelState(), shieldCallers()));
    const int64_t r = g_shieldBegin(weapon);
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] script start done, returned ", int32_t(r & 0xFF), shieldModelState()));
    return r;
  }
  static int64_t shieldEnd(uint8_t* weapon) {
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] script END of ", std::hex, shieldHandle(weapon), std::dec, shieldModelState(), shieldCallers()));
    return g_shieldEnd(weapon);
  }
  static int64_t shieldPlay(uint8_t* weapon, const char* view, const char* world, const char* point, int64_t flag, int64_t extra) {
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] play view='", shieldText(view), "' world='", shieldText(world), "' at '", shieldText(point),
      "' on ", std::hex, shieldHandle(weapon), std::dec, shieldModelState(), shieldCallers()));
    return g_shieldPlay(weapon, view, world, point, flag, extra);
  }
  static int64_t shieldPlayAt(uint8_t* weapon, const char* view, const char* world, int64_t viewPoint, int64_t worldPoint, int64_t extra) {
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] play at points view=", int32_t(viewPoint), " world=", int32_t(worldPoint)));
    return g_shieldPlayAt(weapon, view, world, viewPoint, worldPoint, extra);
  }
  static int64_t shieldMake(const uint8_t* effect, uint64_t slot) {
    const int64_t r = g_shieldMake(effect, slot);
    if (shieldWatched()) Logger::info(str::format("[ShieldFx] make effect ", *reinterpret_cast<const int32_t*>(effect + 108), " on ", std::hex,
      *reinterpret_cast<const uint32_t*>(effect + 52), std::dec, r != 0 ? " ok" : " REFUSED", shieldModelState()));
    return r;
  }

  // Entry detour: the first `bytes` bytes move to a page of their own, followed by a jump back.
  template<typename T>
  static void shieldDetourInto(T& original, const EngineSymbols::SymbolDesc& symbol, size_t bytes, T hook) {
    uint8_t* fn = reinterpret_cast<uint8_t*>(EngineSymbols::resolve(symbol));
    uint8_t* moved = fn == nullptr ? nullptr : static_cast<uint8_t*>(VirtualAlloc(nullptr, 64, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE));
    DWORD old = 0;
    if (moved == nullptr || !VirtualProtect(fn, bytes, PAGE_EXECUTE_READWRITE, &old)) {
      Logger::warn(str::format("[ShieldFx] no hook for ", symbol.name));
      return;
    }
    const auto jump = [](uint8_t* at, const void* to) {
      const uint8_t op[6] = { 0xFF, 0x25, 0, 0, 0, 0 };   // jmp [rip+0]
      std::memcpy(at, op, 6); std::memcpy(at + 6, &to, 8);
    };
    std::memcpy(moved, fn, bytes);
    jump(moved + bytes, fn + bytes);
    uint8_t patch[32];
    std::memset(patch, 0x90, sizeof(patch));
    jump(patch, reinterpret_cast<const void*>(hook));
    FlushInstructionCache(GetCurrentProcess(), moved, 64);
    original = reinterpret_cast<T>(moved);   // before the jump goes live
    std::memcpy(fn, patch, bytes);
    VirtualProtect(fn, bytes, old, &old);
    FlushInstructionCache(GetCurrentProcess(), fn, bytes);
  }

  static void shieldFxWatchInstall(uint8_t* entity) {
    static bool s_detours = false;   // apart from s_done: the model hooks below went in with an earlier live patch
    if (!std::exchange(s_detours, true)) {
      shieldDetourInto(g_shieldBegin, dxvk::tf2sym::kShieldChargeBegin, 14, &shieldBegin);
      shieldDetourInto(g_shieldEnd, dxvk::tf2sym::kShieldChargeEnd, 14, &shieldEnd);
      shieldDetourInto(g_shieldPlay, dxvk::tf2sym::kShieldPlay, 15, &shieldPlay);
      shieldDetourInto(g_shieldPlayAt, dxvk::tf2sym::kShieldPlayAt, 17, &shieldPlayAt);
      shieldDetourInto(g_shieldMake, dxvk::tf2sym::kShieldMake, 14, &shieldMake);
      Logger::info("[ShieldFx] script watching");
    }
    static bool s_done = false;
    if (std::exchange(s_done, true)) return;
    void** main = *reinterpret_cast<void***>(entity);              // ??_7C_BaseViewModel@@6B@
    void** renderable = *reinterpret_cast<void***>(entity + 16);   // ..._0
    g_shieldFxMade = reinterpret_cast<decltype(g_shieldFxMade)>(main[107]);
    g_shieldLookup = reinterpret_cast<decltype(g_shieldLookup)>(renderable[22]);
    g_shieldAttachment = reinterpret_cast<decltype(g_shieldAttachment)>(renderable[23]);
    const std::pair<void**, void*> slots[] = { { &main[107], reinterpret_cast<void*>(&shieldFxMade) },
      { &renderable[22], reinterpret_cast<void*>(&shieldLookup) }, { &renderable[23], reinterpret_cast<void*>(&shieldAttachment) } };
    for (const auto& s : slots) {
      DWORD old = 0;
      if (!VirtualProtect(s.first, sizeof(void*), PAGE_READWRITE, &old)) return;
      InterlockedExchangePointer(s.first, s.second);
      VirtualProtect(s.first, sizeof(void*), old, &old);
    }
    Logger::info("[ShieldFx] watching");
  }

  static void viewModelNewModel(uint8_t* entity) {
    ViewModelFx& fx = g_viewModelFx;
    shieldFxWatchInstall(entity);
    fx.newModel(entity);
    // A repeat of a predicted switch may already have the new weapon's effects on the model.
    if (!fx.predicting(*fx.prediction) || !fx.firstTime(*fx.prediction)) return;
    uint8_t* net = entity - fx.toEntity;
    fx.switchedNet = net;
    fx.switchedTo = *reinterpret_cast<const uint32_t*>(net + fx.weapon);
    fx.before.clear();
    const uint8_t* effects = net + fx.effects;
    const uint8_t* entries = *reinterpret_cast<const uint8_t* const*>(effects + 0x10);
    for (int i = 0; i < *reinterpret_cast<const int*>(effects + 0x28); ++i)
      fx.before.push_back(*reinterpret_cast<void* const*>(entries + size_t(i) * 0x28 + 0x20));
  }

  static void viewModelDataChanged(uint8_t* net, uint32_t type) {
    ViewModelFx& fx = g_viewModelFx;
    const int index = fx.modelIndex(net + fx.toEntity);
    int& last = *reinterpret_cast<int*>(net + fx.lastIndex);
    const uint32_t weapon = *reinterpret_cast<const uint32_t*>(net + fx.weapon);
    if (index != last) {
      uint8_t* effects = net + fx.effects;
      const int& count = *reinterpret_cast<const int*>(effects + 0x28);
      const int had = count;
      const bool ours = net == fx.switchedNet && weapon == fx.switchedTo && (weapon & 0xFFFFu) < 0x4000u;
      if (ours) {
        const uint8_t* entry = *fx.entities + size_t(weapon & 0xFFFFu) * 32;
        const uint8_t* object = *reinterpret_cast<const uint32_t*>(entry + 16) == weapon >> 16 ? *reinterpret_cast<const uint8_t* const*>(entry + 8) : nullptr;
        // ponytail: known by address; an effect removed since the switch whose memory the new one got is taken for the old.
        if (object != nullptr && object[fx.clearsFlag] != 0)
          for (void* effect : fx.before)
            if (effect != nullptr) fx.removeEffect(effects, effect);
        fx.before.clear();
        last = index;   // done, so the game does not remove the rest
      }
      if (had > 0)
        Logger::info(str::format("[ViewModelFx] weapon ", std::hex, weapon, " switched to ", fx.switchedTo, std::dec,
          ours ? ": kept " : ": left to the game ", count, " of ", had, " effects"));
    }
    fx.dataChanged(net, type);
  }

  // The one place in the read-only data that holds this function's address: its vtable slot.
  static void** onlyVtableSlot(const EngineSymbols::ModuleView& m, uintptr_t function) {
    void** found = nullptr;
    for (uintptr_t at = (m.rdataBegin + 7) & ~uintptr_t(7); at + 8 <= m.rdataEnd; at += 8) {
      if (*reinterpret_cast<const uintptr_t*>(at) != function) continue;
      if (found != nullptr) return nullptr;
      found = reinterpret_cast<void**>(at);
    }
    return found;
  }

  static void viewModelFxInstallHook() {
    static bool s_tried = false;
    if (s_tried) return;
    EngineSymbols::ModuleView client;
    if (!EngineSymbols::queryModule("client.dll", client)) return;
    s_tried = true;
    namespace sym = dxvk::tf2sym;
    const uintptr_t changed = EngineSymbols::resolve(sym::kViewModelDataChanged);
    const uintptr_t newModel = EngineSymbols::resolve(sym::kViewModelNewModel);
    const uintptr_t remove = EngineSymbols::resolve(sym::kEffectsRemove);
    const uintptr_t ask = EngineSymbols::resolve(sym::kPredictionAsk);
    if (changed == 0 || newModel == 0 || remove == 0 || ask == 0
        || !EngineSymbols::readable(reinterpret_cast<const void*>(client.rdataBegin), client.rdataEnd - client.rdataBegin)) {
      Logger::warn("[ViewModelFx] off: not found in this client.dll");
      return;
    }
    ViewModelFx fx;
    uintptr_t modelIndex = 0, removeCalled = 0, predicting = 0, firstTime = 0, prediction = 0, entities = 0;
    void** changedSlot = onlyVtableSlot(client, changed);
    void** newModelSlot = onlyVtableSlot(client, newModel);
    if (changedSlot == nullptr || newModelSlot == nullptr
        || !EngineSymbols::decodeRel32Target(client, changed + sym::kViewModelIndexCall, modelIndex)
        || !EngineSymbols::decodeRel32Target(client, changed + sym::kViewModelRemoveCall, removeCalled) || removeCalled != remove
        || !EngineSymbols::decodeRel32Target(client, ask + sym::kPredictionActiveCall, predicting)
        || !EngineSymbols::decodeRel32Target(client, ask + sym::kPredictionFirstTimeCall, firstTime)
        || !EngineSymbols::decodeRipRelative(client, ask + sym::kPredictionObject, ask + sym::kPredictionObject + 4, prediction)
        || !EngineSymbols::decodeRipRelative(client, changed + sym::kViewModelEntityTable, changed + sym::kViewModelEntityTable + 4, entities)) {
      Logger::warn("[ViewModelFx] off: the code found does not fit together");
      return;
    }
    const auto operand = [&](uint32_t at) { int32_t v = 0; std::memcpy(&v, reinterpret_cast<const void*>(changed + at), 4); return v; };
    fx.toEntity = *reinterpret_cast<const int8_t*>(changed + sym::kViewModelToEntity);
    fx.lastIndex = operand(sym::kViewModelLastIndex);
    fx.weapon = operand(sym::kViewModelWeapon);
    fx.clearsFlag = operand(sym::kViewModelClearsFlag);
    fx.effects = operand(sym::kViewModelEffects);
    fx.newModel = reinterpret_cast<decltype(fx.newModel)>(newModel);
    fx.dataChanged = reinterpret_cast<decltype(fx.dataChanged)>(changed);
    fx.modelIndex = reinterpret_cast<decltype(fx.modelIndex)>(modelIndex);
    fx.removeEffect = reinterpret_cast<decltype(fx.removeEffect)>(remove);
    fx.predicting = reinterpret_cast<decltype(fx.predicting)>(predicting);
    fx.firstTime = reinterpret_cast<decltype(fx.firstTime)>(firstTime);
    fx.prediction = reinterpret_cast<void**>(prediction);
    fx.entities = reinterpret_cast<const uint8_t**>(entities);
    g_viewModelFx = fx;
    // Without the first hook the second one does what the game did, so this order is safe.
    const std::pair<void**, void*> slots[] = {
      { changedSlot, reinterpret_cast<void*>(&viewModelDataChanged) }, { newModelSlot, reinterpret_cast<void*>(&viewModelNewModel) } };
    for (const auto& s : slots) {
      DWORD old = 0;
      if (!VirtualProtect(s.first, sizeof(void*), PAGE_READWRITE, &old)) {
        Logger::warn("[ViewModelFx] off: VirtualProtect failed");
        return;
      }
      InterlockedExchangePointer(s.first, s.second);
      VirtualProtect(s.first, sizeof(void*), old, &old);
    }
    Logger::info("[ViewModelFx] installed");
  }

  // [ChargeStart]: the Titan's shield is a weapon being charged, and its script makes what is seen of it when
  // the charge starts. The game runs that script when it predicts the start. At a low frame rate the server's
  // "is charging" can arrive first; the game then finds the charge running, never runs the script, and the
  // shield works unseen. So run the script for a charge that has started without it.
  struct ChargeStart {
    int64_t (*postFrame)(uint8_t* weapon, int64_t, int64_t, int64_t) = nullptr;
    int64_t (*runScript)(uint8_t* weapon) = nullptr;
    uint8_t (*predicting)(void* prediction) = nullptr;
    uint8_t (*firstTime)(void* prediction) = nullptr;
    void** prediction = nullptr;
    int32_t state = 0, ran = 0;
  };
  static ChargeStart g_chargeStart;

  static int64_t weaponPostFrame(uint8_t* weapon, int64_t a2, int64_t a3, int64_t a4) {
    const ChargeStart& c = g_chargeStart;
    if (*reinterpret_cast<const int32_t*>(weapon + c.state) == 5 && weapon[c.ran] == 0
        && c.predicting(*c.prediction) && c.firstTime(*c.prediction)) {
      weapon[c.ran] = 1;
      // The script also takes the charge's starting cost, which the server has taken already; its next update puts that right.
      c.runScript(weapon);
      Logger::info("[ChargeStart] the server started a charge first: ran its start script");
    }
    return c.postFrame(weapon, a2, a3, a4);
  }

  static void chargeStartInstallHook() {
    static bool s_tried = false;
    if (s_tried) return;
    EngineSymbols::ModuleView client;
    if (!EngineSymbols::queryModule("client.dll", client)) return;
    s_tried = true;
    namespace sym = dxvk::tf2sym;
    const uintptr_t start = EngineSymbols::resolve(sym::kChargeStart);
    uintptr_t script = 0, predicting = 0, firstTime = 0, prediction = 0;
    if (start == 0
        || !EngineSymbols::decodeRel32Target(client, start + sym::kChargeStartScript, script)
        || !EngineSymbols::decodeRel32Target(client, start + sym::kChargeStartPredicting, predicting)
        || !EngineSymbols::decodeRel32Target(client, start + sym::kChargeStartFirstTime, firstTime)
        || !EngineSymbols::decodeRipRelative(client, start + sym::kChargeStartPrediction, start + sym::kChargeStartPrediction + 4, prediction)) {
      Logger::warn("[ChargeStart] off: not found in this client.dll");
      return;
    }
    ChargeStart& c = g_chargeStart;
    c.runScript = reinterpret_cast<decltype(c.runScript)>(script);
    c.predicting = reinterpret_cast<decltype(c.predicting)>(predicting);
    c.firstTime = reinterpret_cast<decltype(c.firstTime)>(firstTime);
    c.prediction = reinterpret_cast<void**>(prediction);
    std::memcpy(&c.state, reinterpret_cast<const void*>(start + sym::kChargeStartState), 4);
    std::memcpy(&c.ran, reinterpret_cast<const void*>(start + sym::kChargeStartRan), 4);
    shieldDetourInto(c.postFrame, sym::kWeaponPostFrame, 20, &weaponPostFrame);
    if (c.postFrame != nullptr) Logger::info("[ChargeStart] installed");
  }

  void D3D11Rtx::SetPresentBlocked(bool blocked) {
    viewModelFxInstallHook();
    chargeStartInstallHook();
    if (s_presentBlocked.exchange(blocked, std::memory_order_relaxed) != blocked) {
      Logger::info(str::format("[NoPresentGate] ", blocked
        ? "no swap chain to present to: the game's draws are left out"
        : "presenting again: RT capture resumed"));
    }
  }

  // [NativeProps]: the engine's own static prop list, scored against the
  // transforms rebuilt from draws. READ ONLY; feeds nothing. The premise of the
  // native scene bridge is that this list is the truth, so `matched` near 100%
  // with ~0 error proves the layout and `unmatched` is what is not a static prop.
  //
  // Reached through the versioned interface StaticPropMgrClientNNN. Offsets are
  // relative to that object and come from CStaticPropMgr v5/v6 and the CStaticProp
  // constructor, both decompiled; they were checked from outside the process on
  // 28,808 props before this was written.
  struct NativeStaticProp {
    void*    vtable;           // CStaticProp
    uint8_t  pad8[44];
    float    origin[3];        // +52
    float    fadeDist;         // +64
    float    objectToWorld[12];// +68, row-major 3x4. With `mover`, its place on that
    uint8_t  pad116[4];
    const uint8_t* mover;      // +120, set for a prop that rides on a moving part of the level (a ship); +48 there: its number, u16
    void*    model;            // +128, model_t*; name at +4
    uint8_t  pad136[21];
    uint8_t  skin;             // +157
    uint8_t  pad158[50];
  };
  static_assert(sizeof(NativeStaticProp) == 208 && offsetof(NativeStaticProp, objectToWorld) == 68
             && offsetof(NativeStaticProp, mover) == 120 && offsetof(NativeStaticProp, model) == 128);

  // The engine's static prop manager, or null.
  static const uint8_t* staticPropManager(const EngineSymbols::ModuleView*& engine) {
    static EngineSymbols::ModuleView s_engine;
    static uint8_t* s_iface = nullptr;
    engine = &s_engine;
    if (s_iface == nullptr) {
      static uint32_t s_tries = 0;
      if (s_tries >= 8u || !EngineSymbols::queryModule("engine.dll", s_engine))
        return nullptr;
      ++s_tries;
      s_iface = static_cast<uint8_t*>(EngineSymbols::createInterface(s_engine, "StaticPropMgrClient", 1, 99));
      if (s_iface == nullptr) {
        Logger::warn("[NativeProps] StaticPropMgrClient not found; native props off");
        return nullptr;
      }
    }
    return EngineSymbols::readable(s_iface, 72) ? s_iface : nullptr;
  }

  static const NativeStaticProp* nativeStaticProps(int& count) {
    count = 0;
    const EngineSymbols::ModuleView* engine;
    const uint8_t* manager = staticPropManager(engine);
    if (manager == nullptr)
      return nullptr;
    const auto* props = *reinterpret_cast<const NativeStaticProp* const*>(manager + 40);
    const int n = *reinterpret_cast<const int*>(manager + 64);
    // A list that is not one: the first and last entries must be engine objects.
    if (props == nullptr || n <= 0 || n > 0xFFFF
        || !EngineSymbols::readable(props, sizeof(*props)) || !EngineSymbols::readable(props + n - 1, sizeof(*props))
        || !engine->containsRData(reinterpret_cast<uintptr_t>(props->vtable))
        || props[n - 1].vtable != props->vtable)
      return nullptr;
    count = n;
    return props;
  }

  // [PropList]: the engine's list of props to draw holds 16,320 and is filled in map
  // order. With culling off a big level fills it from the front and every later prop is
  // lost, however close (sp_training: 5,010, the lobby's plants among them). So before
  // the engine fills it, all but the 16,320 largest-looking props are taken off: fadeDist
  // grows with a prop's size, so distance / fadeDist ranks them, whichever way it looks.
  using PropGatherFn = void (*)(uint8_t* manager, uint8_t* view);
  static PropGatherFn s_propGatherOrig = nullptr;      // also: the hook is in

  // While the player zooms in, the engine measures every prop as nearer. Its gather takes the factor from the material
  // system, before the frame's first prop, and another from the view. The scene has to fade its props by the same.
  // The gather runs for other cameras too, and a frame or more ahead of its draws, so the last few are kept with the
  // camera each was for: nativePropsSubmit picks its own. The newest one, whosever it was, once let all 12,350 props of a
  // level in for a frame (2026-12-26).
  struct NativePropZooms {
    std::mutex mu;
    std::array<Vector4, 32> last {};   // camera, factor
    uint32_t n = 0u;
  };
  static NativePropZooms& nativePropZooms() {
    static livestate::LiveStaticBlock<NativePropZooms> s_zooms;
    return s_zooms.get();
  }
  static void nativePropZoomFor(const Vector3& cam) {
    NativePropZooms& z = nativePropZooms();
    std::lock_guard<std::mutex> lk(z.mu);
    const Vector4* mine = nullptr;
    for (uint32_t k = std::min(z.n, 32u); k-- > 0u && mine == nullptr;) {
      const Vector4& e = z.last[(z.n - std::min(z.n, 32u) + k) % 32u];
      if (lengthSqr(Vector3(e.x, e.y, e.z) - cam) < 1.0f) mine = &e;
    }
    if (mine == nullptr) return;   // keeps the last one
    static uint32_t s_logged = 0u;
    for (const Vector4& e : z.last) {
      if (e.w > 0.0f && std::abs(e.w - mine->w) > 0.05f * mine->w && s_logged < 40u) {
        ++s_logged;
        Logger::warn(str::format("[PropZoom] mine=", mine->w, " at ", cam, " | another gather: ", e.w, " at ", Vector3(e.x, e.y, e.z)));
      }
    }
    tf2::g_propFadeScale.store(mine->w, std::memory_order_relaxed);
  }

  static void nativePropZoom(const uint8_t* view) {
    static const uintptr_t s_global = EngineSymbols::resolve(tf2sym::kPropViewScale);
    static EngineSymbols::ModuleView s_materials;
    static const bool s_found = s_global != 0u && EngineSymbols::queryModule("materialsystem_dx11.dll", s_materials);
    const float* camera = reinterpret_cast<const float*>(view + 0x5003C);
    if (!s_found || isSkyCamera(camera))
      return;
    void* const materials = *reinterpret_cast<void* const*>(s_global);
    void* get = nullptr;
    if (!EngineSymbols::vtableSlot(s_materials, materials, tf2sym::kPropViewScaleSlot, get))
      return;
    const auto* info = reinterpret_cast<const uint8_t* (*)(void*)>(get)(materials);
    if (!EngineSymbols::readable(info, tf2sym::kPropViewScaleOffset + sizeof(float)))
      return;
    const float zoom = std::max(1.0f, *reinterpret_cast<const float*>(info + tf2sym::kPropViewScaleOffset)) * camera[3];
    if (zoom > 0.0f && std::isfinite(zoom)) {
      NativePropZooms& z = nativePropZooms();
      std::lock_guard<std::mutex> lk(z.mu);
      z.last[z.n++ % 32u] = Vector4(camera[0], camera[1], camera[2], zoom);
    }
  }

  // Where every ship is as the engine gathers its props. brushDrawWrapper has that too, but not for a ship whose own hull has
  // nothing to draw (two of sp_s2s's).
  static void nativeShipPlaces(const NativeStaticProp* props, int n) {
    static std::vector<std::pair<uint16_t, int>> s_ships;   // a ship's number, and the first prop on it
    static const NativeStaticProp* s_props = nullptr;
    static int s_count = 0;
    if (props == nullptr || n <= 0 || n > 0xFFFF)
      return;
    // The engine gathers for several views at once, each on a thread of its own.
    static std::mutex s_mu;
    std::lock_guard<std::mutex> shipsLock(s_mu);
    const auto numberOf = [&](int i) {
      uint16_t number = 0u;
      return props[i].mover != nullptr && engineRead(props[i].mover + 48, &number, sizeof(number)) ? number : uint16_t(0);
    };
    if (props != s_props || n != s_count
        || std::any_of(s_ships.begin(), s_ships.end(), [&](const auto& s) { return numberOf(s.second) != s.first; })) {
      s_props = props;
      s_count = n;
      s_ships.clear();
      for (int i = 0; i < n; ++i) {
        const uint16_t number = props[i].mover != nullptr ? numberOf(i) : uint16_t(0);
        if (number != 0u && std::none_of(s_ships.begin(), s_ships.end(), [&](const auto& s) { return s.first == number; }))
          s_ships.push_back({ number, i });
      }
    }
    for (const auto& ship : s_ships) {
      const NativeStaticProp& p = props[ship.second];
      const uint8_t* object = nullptr;
      std::array<float, 12> m;
      if (!engineRead(p.mover + 64, &object, sizeof(object)) || object == nullptr
          || !engineRead(object + tf2sym::kMoverPlaceOffset, m.data(), sizeof(m)))
        continue;
      bool fits = true;
      for (size_t r = 0; r < 3u && fits; ++r)
        fits = std::abs(m[r * 4u] * p.objectToWorld[3] + m[r * 4u + 1u] * p.objectToWorld[7] + m[r * 4u + 2u] * p.objectToWorld[11] + m[r * 4u + 3u] - p.origin[r]) < 0.05f;
      if (!fits)
        continue;
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      NativePartNote& note = notes.parts[{ nullptr, ship.first }];
      note.number = ship.first;
      note.taken = true;   // a place only, no hull
      if (note.n == 0u || note.at[(note.n - 1u) % note.at.size()] != m)
        note.at[note.n++ % note.at.size()] = m;
    }
  }

  static void nativePropGatherHook(uint8_t* manager, uint8_t* view) {
    nativePropZoom(view);
    constexpr size_t kListLimit = 0x3FC0u;             // where the engine's gather stops
    const auto* props = *reinterpret_cast<const NativeStaticProp* const*>(manager + 40);
    const int n = *reinterpret_cast<const int*>(manager + 64);
    if (props != nullptr && n > int(kListLimit) && n <= 0xFFFF) {
      // The view, as the gather reads it: camera, and one bit per prop.
      const float* c = reinterpret_cast<const float*>(view + 0x5003C);
      uint64_t* bits = reinterpret_cast<uint64_t*>(view) + 0xA811u + *reinterpret_cast<const uint32_t*>(view + 0x54070);
      const Vector3 cam(c[0], c[1], c[2]);
      std::vector<std::pair<float, int>> rank;
      rank.reserve(size_t(n));
      for (int i = 0; i < n; ++i)
        if (bits[i >> 6] & (1ull << (i & 63)))
          rank.emplace_back(length(Vector3(props[i].origin[0], props[i].origin[1], props[i].origin[2]) - cam)
                              / std::max(props[i].fadeDist, 1.0f), i);
      if (rank.size() > kListLimit) {
        std::nth_element(rank.begin(), rank.begin() + kListLimit, rank.end());
        for (size_t k = kListLimit; k < rank.size(); ++k)
          bits[rank[k].second >> 6] &= ~(1ull << (rank[k].second & 63));
      }
      static std::atomic<uint32_t> s_calls { 0u };
      if ((s_calls.fetch_add(1u, std::memory_order_relaxed) & 0xFFu) == 0u)
        Logger::warn(str::format("[PropList] props=", n, " wanted=", rank.size(), " limit=", kListLimit,
          " firstLeftOut=", rank.size() > kListLimit ? rank[kListLimit].first : 0.0f, " (1 = at its fade distance)"));
    }
    s_propGatherOrig(manager, view);
    nativeShipPlaces(props, n);
  }

  // `site` is an address inside the engine's gather, which the CullOff table already
  // found. Every caller goes through the StaticPropMgrClient slot whose function only
  // forwards to it: mov rcx, rdx; jmp gather.
  static void nativePropGatherInstall(uintptr_t site) {
    static bool s_done = false;
    if (s_done || site == 0)
      return;
    const EngineSymbols::ModuleView* engine;
    const uint8_t* manager = staticPropManager(engine);
    if (manager == nullptr)
      return;
    s_done = true;
    uintptr_t* const table = *reinterpret_cast<uintptr_t* const*>(manager);
    uintptr_t* slot = nullptr;
    uint32_t found = 0;
    for (uint32_t k = 0; k < 64u && EngineSymbols::readable(table + k, 8) && engine->containsCode(table[k]); ++k) {
      const uint8_t* f = reinterpret_cast<const uint8_t*>(table[k]);
      if (f[0] != 0x48 || f[1] != 0x8B || f[2] != 0xCA || f[3] != 0xE9)
        continue;
      const uintptr_t gather = table[k] + 8 + *reinterpret_cast<const int32_t*>(f + 4);
      if (!engine->containsCode(gather) || gather >= site || site - gather > 0x800u)
        continue;
      slot = table + k;
      ++found;
    }
    DWORD op = 0;
    if (found != 1u || !VirtualProtect(slot, 8, PAGE_READWRITE, &op)) {
      Logger::warn(str::format("[PropList] the engine's prop gather was not found (", found, "); its list can overflow"));
      return;
    }
    s_propGatherOrig = reinterpret_cast<PropGatherFn>(*slot);
    *slot = reinterpret_cast<uintptr_t>(&nativePropGatherHook);
    VirtualProtect(slot, 8, op, &op);
    Logger::warn("[PropList] the engine's prop list is filled largest-looking first");
  }

  // Whether a present without a new world render may reuse the last camera (cameraValid).
  // Not once its level is gone: that kept ray tracing on in the menu, which showed the flat
  // menu as objects in the old level. The camera is forgotten rather than skipped, so the
  // next level's loading screen does not bring it back.
  static bool keepEngineCamera(bool& cameraValid) {
    if (cameraValid) {
      // The engine holds no static props exactly while no level is loaded.
      const EngineSymbols::ModuleView* engine;
      const uint8_t* manager = staticPropManager(engine);
      if (manager != nullptr && *reinterpret_cast<void* const*>(manager + 40) == nullptr
          && *reinterpret_cast<const int*>(manager + 64) == 0) {
        cameraValid = false;
        Logger::info("[EngineCamDrop] level unloaded, camera dropped");
      }
    }
    return cameraValid;
  }

  // One draw's worth of a model, as the engine hands it to its own renderer:
  // CStudioRenderContext v25 (hdr, hwdata, skin, lod) fills these. The mesh
  // record holds the real D3D11 buffers. READ ONLY.
  struct NativeMeshRec {
    uint64_t vertexFormat;
    uint32_t unk8;
    uint16_t stride;           // +12
    uint16_t pad14;
    void*    vb;               // +16, ID3D11Buffer*
    uint32_t indexCount;       // +24
    uint32_t pad28;
    void*    ib;               // +32, ID3D11Buffer*, R16
    uint32_t stripCount, flags;
    void*    strips;
    uint32_t vertexCount;      // +56

    // The layouts solid models use: position (packed, or as floats), (two bone weights and four bone numbers,) packed
    // normal, (vertex colour,) texture coordinate.
    bool coloured() const { return (vertexFormat & 0x40ull) != 0ull; }
    bool packed() const { return (vertexFormat & 0x1ull) != 0ull; }
    bool skinned() const { return (vertexFormat & 0x30000ull) != 0ull; }
    uint32_t weightsAt() const { return packed() ? 8u : 12u; }
    uint32_t normalAt() const { return weightsAt() + (skinned() ? 8u : 0u); }
    // Unlit see-through ones (glows, clouds) have no normal.
    bool normals() const { return (vertexFormat & 0x200ull) != 0ull; }
    uint32_t colourAt() const { return normalAt() + (normals() ? 4u : 0u); }
    uint32_t uvAt() const { return colourAt() + (coloured() ? 4u : 0u); }
    // 0x2 adds nothing to the vertex: the shields' third layers have it (fx/xo_shield_wall_01, 24 bytes with a colour).
    // Nor does 0x4 without 0x200 (fx/xo_emp_field_inner_only, 20 bytes with a colour).
    bool known() const { return (vertexFormat & ~0x4043ull) == (skinned() ? 0x240030224ull : 0x240000224ull) && stride == uvAt() + 8u; }
    bool bare() const { return (vertexFormat & ~0x4047ull) == (skinned() ? 0x240030020ull : 0x240000020ull) && stride == uvAt() + 8u; }
  };
  struct NativeMeshEntry { void* material; void* lightmap; const NativeMeshRec* mesh; void* index; };
  struct NativeModelMeshes {
    std::vector<NativeMeshEntry> meshes;
    std::vector<int>   lods;     // detail level of each mesh
    int skins = 0;
  };

  static NativeModelMeshes nativeModelMeshes(const void* model, int skin = 0) {
    NativeModelMeshes out;
    static EngineSymbols::ModuleView s_dc, s_sr;
    static uint8_t* s_mdl = nullptr;
    static uint8_t* s_studio = nullptr;
    const auto slot = [](uint8_t* obj, const EngineSymbols::ModuleView& m, size_t i) -> void* {
      if (obj == nullptr || !EngineSymbols::readable(obj, 8)) return nullptr;
      void** vt = *reinterpret_cast<void***>(obj);
      if (!EngineSymbols::readable(vt + i, 8)) return nullptr;
      return m.containsCode(reinterpret_cast<uintptr_t>(vt[i])) ? vt[i] : nullptr;
    };
    static bool s_tried = false;
    if (!s_tried) {
      s_tried = true;
      if (EngineSymbols::queryModule("datacache.dll", s_dc))
        s_mdl = static_cast<uint8_t*>(EngineSymbols::createInterface(s_dc, "MDLCache", 4, 4));
      if (EngineSymbols::queryModule("studiorender.dll", s_sr))
        s_studio = static_cast<uint8_t*>(EngineSymbols::createInterface(s_sr, "VStudioRender", 26, 26));
      if (s_mdl == nullptr || s_studio == nullptr)
        Logger::warn(str::format("[NativeProps] mesh lists off: MDLCache004=", s_mdl != nullptr, " VStudioRender026=", s_studio != nullptr));
    }
    using GetData = uint8_t* (*)(void*, uint16_t);
    using GetMeshes = uint32_t (*)(void*, void*, void*, int, int, int, NativeMeshEntry*, int);
    const auto getHdr = reinterpret_cast<GetData>(slot(s_mdl, s_dc, 11));
    const auto getHw  = reinterpret_cast<GetData>(slot(s_mdl, s_dc, 12));
    const auto getMeshes = reinterpret_cast<GetMeshes>(slot(s_studio, s_sr, 25));
    const auto* m = static_cast<const uint8_t*>(model);
    if (!getHdr || !getHw || !getMeshes || !EngineSymbols::readable(m, 324) || *reinterpret_cast<const int*>(m + 272) != 3)
      return out;
    const uint16_t handle = *reinterpret_cast<const uint16_t*>(m + 320);
    uint8_t* hdr = getHdr(s_mdl, handle);
    uint8_t* hw  = getHw(s_mdl, handle);
    if (hdr == nullptr || hw == nullptr) return out;
    out.skins = *reinterpret_cast<const int*>(hdr + 228);
    NativeMeshEntry e[64];
    for (int lod = *reinterpret_cast<const int*>(hw); lod < *reinterpret_cast<const int*>(hw + 4) && lod < 8; ++lod) {
      // The 6th: which materials' meshes, by the pass they are drawn in. 1 is the solid ones, the other bits the see-through.
      const uint32_t n = getMeshes(s_studio, hdr, hw, skin, lod, 0xFFFF, e, 64);
      out.meshes.insert(out.meshes.end(), e, e + std::min(n, 64u));
      out.lods.resize(out.meshes.size(), lod);
    }
    return out;
  }

  // The engine cross-fades a model by swapping in a variant of its normal material that
  // also reads c_useDitherFade and drops pixels through SV_Coverage by the instance's own
  // fade value (g_modelInst +108). Same textures, same lighting: it is the object. Its
  // depth prepass has the same switch but shades nothing, so it never reads the light clamp.
  static bool isDitherFadeShading(const D3D11CommonShader* psc) {
    return psc != nullptr && psc->WritesCoverageMask()
        && psc->FindResourceSlot("g_modelInst") != UINT32_MAX
        && psc->ReadsCBField("CBufUberDynamic", "c_useDitherFade")
        && psc->ReadsCBField("CBufCommonPerCamera", "c_maxLightingValue");
  }

  // [NativeFeed]: static props placed from the engine's own list instead of from
  // what this view happened to draw, each from the engine's own mesh and material.
  struct NativePropOptions {
    RTX_OPTION("rtx", bool, nativeStaticProps, true,
               "TF2 only. Place every static prop from the engine's own list that is within its fade distance, at its best detail\n"
               "level, whether or not the view drew it. Off: only what the game drew.");
    RTX_OPTION("rtx", bool, skipKnownModels, true,
               "TF2 only. The game does not draw what the scene has from the engine itself: the level, models placed from their calls,\n"
               "and all of the depth pass and the sun's shadow maps. Off: it draws them, and the draws are dropped.");
  };

  // What the engine lists: every static prop, and which mesh each vertex buffer is.
  // Shared by the draw-side hook below and by nativePropsSubmit at the flush.
  struct NativeMaterial;
  struct DrawWorkItem;
  struct NativeFeed {
    struct Prop { Matrix4 m; Vector3 pos; float fade; int model; uint8_t skin; int ship; };   // with a ship, m and pos are on it
    // A moving part of the level that props ride on: 5,725 of sp_s2s's 6,551 do. The engine draws them at its place times theirs.
    struct Ship {
      int number = 0;                    // of its model, "*N"
      std::vector<int> props;
      std::array<float, 12> at {}, last {};   // its place, by rows; and when the scene last got its props
      uint32_t seen = 0u;                // the last pass that drew it or one of its props
      bool here = false;                 // its props were in the scene after the last pass
      static Matrix4 matrix(const std::array<float, 12>& m) {
        return Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f), Vector4(m[2], m[6], m[10], 0.0f), Vector4(m[3], m[7], m[11], 1.0f));
      }
    };
    struct Part { int model; int lod; int id; };
    // One (mesh, skin) of the level, made from the engine's own mesh and material. The scene gets it once and holds it
    // (SceneManager::holdResident). It is only worked on again when its places or its material change.
    struct Record {
      DrawParameters params;
      DrawCallState dcs;
      std::shared_ptr<NativeMaterial> material;
      uint64_t look = 0ull;              // of the material dcs was made with
      uint64_t vb = 0ull, ib = 0ull;     // the engine's buffers
      int model = -1;                    // of a prop's mesh
      uint8_t skin = 0u;
      int ship = -1;                     // whose props these are, -1: they stand still
      std::shared_ptr<const std::vector<Matrix4>> before;   // of a ship's: where they were last, in the order of `where`
      bool tried = false, usable = false;
      bool enrolled = false;             // in byKey and looks
      bool relist = false;               // a prop of it came or went in this frame
      bool moved = false;                // the scene has not seen `where` yet
      bool queued = false;               // in work
      bool held = false;                 // the scene keeps it by itself
      uint32_t sent = 0u;                // the last FramePacket it is in, until that one is answered. 0: none
      std::vector<int> placed;           // props in the scene, in list order
      std::shared_ptr<const std::vector<Matrix4>> where;   // null: not in the scene
      std::shared_ptr<const std::vector<float>> fades;     // the props' fade distances, in the same order
      std::shared_ptr<DrawWorkItem> kept;   // what the scene is shown in this frame
    };
    // A material of the engine, and the records made of it. The game swaps its textures and rewrites its constants.
    struct Look { std::shared_ptr<NativeMaterial> material; uint64_t look = 0ull; std::vector<Record*> users; };
    std::mutex mu;
    const NativeStaticProp* src = nullptr;
    int count = 0;
    float ends[6] = {};
    uint32_t frame = 0u;
    std::vector<Prop> props;
    std::vector<std::vector<int>> byModel;
    std::vector<std::vector<Part>> partsOf;                  // per model: its meshes, best detail level first
    std::vector<int> skinsOf;                                // per model: how many skins it has
    std::unordered_map<const void*, Part> parts;             // engine vertex buffer -> which mesh this is
    std::unordered_map<const DxvkBuffer*, Part> partsRt;     // the same, by the buffer a queued draw carries
    std::unordered_map<uint64_t, std::vector<int>> grid;
    mutable std::vector<Ship> ships;                         // a draw found by find() also says where its ship is
    std::vector<std::vector<int>> shipsOf;                   // per model: the ships that have it
    // The device's frame number moves on another thread, between a frame's draws and its flush. This one does not.
    uint32_t pass = 1u;                                      // moved on by nativePropsSubmit only
    std::vector<uint8_t> shown;                              // per prop: 1 while it is in the scene
    // By (model, skin), of its best detail level: 2 every mesh has a usable record, 1 some have, 0 none has. And by (mesh,
    // skin). A mesh without one does not keep the rest of its prop out: nothing else would show it (2026-12-29).
    std::map<std::pair<int, uint8_t>, uint8_t> whole;
    std::map<std::pair<int, uint8_t>, bool> usable;
    // Whether this draw of a prop is of something the scene has. Of a lower detail level only its kind is known: solid
    // ones are taken to be there.
    bool inScene(int prop, const Part& part, bool seeThrough) const {
      if (prop < 0) return false;
      const Prop& p = props[size_t(prop)];
      const auto w = whole.find({ p.model, p.skin });
      if (w == whole.end()) return false;
      if (part.lod != partsOf[size_t(p.model)].front().lod) return w->second > (seeThrough ? 1u : 0u);
      const auto u = usable.find({ part.id, p.skin });
      return u != usable.end() && u->second;
    }
    std::unordered_map<int, uint32_t> changes;               // props whose `shown` changed since the last log line
    std::map<std::tuple<int, uint8_t, int>, Record> records; // by (mesh, skin, ship)
    // Of these records and those of the level's surfaces:
    bool fresh = true;                                       // a new level: the scene must let go of the old one first
    std::vector<Record*> work;                               // what the scene does not hold yet
    size_t nHeld = 0u;                                       // how many it does
    uint32_t level = 0u;                                     // goes up when records are thrown away or start over
    uint32_t packets = 0u;                                   // the last one's number
    std::unordered_map<uint64_t, Record*> byKey;             // resident key -> record
    std::unordered_map<const void*, Look> looks;             // by the material's state words, which each has of its own
    // A prop's distance cannot reach the end of its fade before the camera has moved by the difference. `due` says how far
    // the camera will have travelled by then, so a camera that stands still looks at no prop at all.
    std::priority_queue<std::pair<double, int>, std::vector<std::pair<double, int>>, std::greater<std::pair<double, int>>> due;
    double travelled = 0.0;
    Vector3 lastCam;
    float gone = 0.0f;                                       // fade distance times this: out of the scene. 0: look at every prop
    DrawCallState viewer;                                    // a draw of nothing, that brings the frame's camera
    bool hasViewer = false;
    uint32_t nCov = 0, nNoRt = 0, nSkipped = 0;
    float viewW = 0.0f, viewH = 0.0f;                        // the size of the main picture,
    uint32_t viewPass = 0u;                                  // as of this pass

    static uint64_t key(int x, int y, int z) {
      return (uint64_t(uint32_t(x) & 0x1FFFFFu) << 42) | (uint64_t(uint32_t(y) & 0x1FFFFFu) << 21) | uint64_t(uint32_t(z) & 0x1FFFFFu);
    }

    void begin(uint32_t f) {
      if (f == frame)
        return;
      frame = f;
      int n = 0;
      const NativeStaticProp* s = nativeStaticProps(n);
      float e[6] = {};
      if (s != nullptr) {   // not `origin`: that moves with a ship
        for (int k = 0; k < 3; ++k) {
          e[k] = s[0].objectToWorld[k * 4 + 3];
          e[k + 3] = s[n - 1].objectToWorld[k * 4 + 3];
        }
      }
      if (s == src && n == count && std::memcmp(e, ends, sizeof(e)) == 0)
        return;
      src = s; count = n; std::memcpy(ends, e, sizeof(e));   // new level
      props.clear(); byModel.clear(); whole.clear(); usable.clear(); partsOf.clear(); skinsOf.clear(); parts.clear(); partsRt.clear(); grid.clear();
      ships.clear(); shipsOf.clear();
      ++level;
      work.clear(); byKey.clear(); looks.clear(); records.clear(); shown.clear(); changes.clear();
      fresh = true;
      std::unordered_map<const void*, int> index;
      int nextPart = 0;
      for (int i = 0; i < n; ++i) {
        const NativeStaticProp& p = s[i];
        const auto ins = index.emplace(p.model, int(byModel.size()));
        if (ins.second) {
          byModel.emplace_back();
          partsOf.emplace_back();
          shipsOf.emplace_back();
          const NativeModelMeshes mm = nativeModelMeshes(p.model);
          skinsOf.push_back(mm.skins);
          for (size_t k = 0; k < mm.meshes.size(); ++k) {
            const auto* vb = static_cast<ID3D11Buffer*>(mm.meshes[k].mesh->vb);
            if (vb == nullptr) continue;
            const Part part { ins.first->second, mm.lods[k], nextPart++ };
            partsOf.back().push_back(part);
            parts[vb] = part;
            partsRt[static_cast<const D3D11Buffer*>(vb)->GetBuffer().ptr()] = part;
          }
        }
        const float* m = p.objectToWorld;
        int ship = -1;
        if (p.mover != nullptr) {
          uint16_t number = 0u;
          std::memcpy(&number, p.mover + 48, sizeof(number));
          const auto known = std::find_if(ships.begin(), ships.end(), [&](const Ship& s) { return s.number == int(number); });
          ship = int(known - ships.begin());
          if (known == ships.end()) {
            ships.emplace_back();
            ships.back().number = number;
          }
          ships[size_t(ship)].props.push_back(i);
          std::vector<int>& of = shipsOf[size_t(ins.first->second)];
          if (std::find(of.begin(), of.end(), ship) == of.end()) of.push_back(ship);
        }
        byModel[size_t(ins.first->second)].push_back(i);
        props.push_back(Prop { Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f),
                                       Vector4(m[2], m[6], m[10], 0.0f), Vector4(m[3], m[7], m[11], 1.0f)),
                               Vector3(m[3], m[7], m[11]), p.fadeDist, ins.first->second, p.skin, ship });
        grid[key(int(std::floor(m[3])), int(std::floor(m[7])), int(std::floor(m[11])))].push_back(i);
      }
    }

    // The draw's own transforms carry ~0.0005 of camera rounding, so a position
    // on a cell edge can land next door.
    int find(int model, const Matrix4& t) const {
      // Where each place was found last time. A stale or colliding entry fails the test and is looked up again.
      static std::array<int, 1u << 15> s_last {};
      const auto cell = [](float v) { return uint32_t(int(std::floor(v * 4.0f + 0.5f))); };
      int& last = s_last[((cell(t[3][0]) * 73856093u ^ cell(t[3][1]) * 19349663u ^ cell(t[3][2]) * 83492791u ^ uint32_t(model) * 2654435761u) >> 7) & 0x7FFFu];
      if (size_t(last) < props.size() && isAt(props[size_t(last)], model, t))
        return last;
      const int i = search(model, t);
      last = i >= 0 ? i : last;
      return i >= 0 ? i : findOnShip(model, t);
    }

    // The engine draws a ship's props a few frames after it placed the ship, so they stand by one of its last places. The one
    // that fits is where this frame has the ship.
    int findOnShip(int model, const Matrix4& t) const {
      if (size_t(model) >= shipsOf.size() || shipsOf[size_t(model)].empty())
        return -1;
      const auto on = [&](Ship& s, const std::array<float, 12>& m) {
        const Vector3 d(t[3][0] - m[3], t[3][1] - m[7], t[3][2] - m[11]);
        Matrix4 local;
        for (int c = 0; c < 3; ++c)
          local[3][c] = d.x * m[size_t(c)] + d.y * m[size_t(c) + 4u] + d.z * m[size_t(c) + 8u];
        const int i = search(model, local, int(&s - ships.data()), 0.05f);
        if (i < 0) return -1;
        s.at = m;
        s.seen = pass;
        return i;
      };
      for (const int k : shipsOf[size_t(model)]) {
        Ship& s = ships[size_t(k)];
        if (s.seen != pass) continue;
        if (const int i = on(s, s.at); i >= 0) return i;
      }
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      for (const int k : shipsOf[size_t(model)]) {
        Ship& s = ships[size_t(k)];
        for (const auto& note : notes.parts) {
          const NativePartNote& p = note.second;
          if (p.number != s.number) continue;
          for (uint32_t back = 0; back < std::min<uint32_t>(p.n, uint32_t(p.at.size())); ++back)
            if (const int i = on(s, p.at[(p.n - 1u - back) % p.at.size()]); i >= 0) return i;
        }
      }
      return -1;
    }

    static bool isAt(const Prop& p, int model, const Matrix4& t, int ship = -1, float e = 0.01f) {
      return p.model == model && p.ship == ship && std::abs(p.pos.x - t[3][0]) < e && std::abs(p.pos.y - t[3][1]) < e && std::abs(p.pos.z - t[3][2]) < e;
    }

    int search(int model, const Matrix4& t, int ship = -1, float e = 0.01f) const {
      const int x0 = int(std::floor(t[3][0] - e)), x1 = int(std::floor(t[3][0] + e));
      const int y0 = int(std::floor(t[3][1] - e)), y1 = int(std::floor(t[3][1] + e));
      const int z0 = int(std::floor(t[3][2] - e)), z1 = int(std::floor(t[3][2] + e));
      for (int x = x0; x <= x1; ++x) for (int y = y0; y <= y1; ++y) for (int z = z0; z <= z1; ++z) {
        const auto it = grid.find(key(x, y, z));
        if (it == grid.end()) continue;
        for (int i : it->second)
          if (isAt(props[size_t(i)], model, t, ship, e))
            return i;
      }
      return -1;
    }

  };

  static NativeFeed& nativeFeed() {
    static livestate::LiveStaticBlock<NativeFeed> s_feed;
    return s_feed.get();
  }

  // Most frames start with draws that never reach SubmitDraw, where the frame's camera is noted. Noted later, it may be the
  // next frame's: the cockpit, placed by it, then shakes. The largest picture of a frame is the main one.
  static void nativeNoteView(NativeFeed& nf, const D3D11ContextState& st) {
    latchEngineCameraForDraws();
    const D3D11_VIEWPORT& vp = st.rs.viewports[0];
    if (std::exchange(nf.viewPass, nf.pass) == nf.pass && vp.Width * vp.Height <= nf.viewW * nf.viewH)
      return;
    nf.viewW = vp.Width;
    nf.viewH = vp.Height;
  }

  // N6: the frame's camera, from the engine. A draw's own constants give the same matrices, to the last digit (2026-12-27):
  // the view looks along its third axis, and the depth range is the one ExtractTransforms gives every draw.
  static bool nativeEngineView(const NativeFeed& nf, DrawCallTransforms& td) {
    const float* const w = g_latchedMainW2v;   // both by rows
    const float* const p = g_latchedMainV2p;
    if (p[0] == 0.0f || p[5] == 0.0f || nf.viewPass != nf.pass)   // or nothing of the world was drawn in this frame
      return false;
    constexpr float kDepth = 20000.0f / (20000.0f - 1.0f);
    td.worldToView = td.objectToView = Matrix4(Vector4(w[0], w[4], -w[8], 0.0f), Vector4(w[1], w[5], -w[9], 0.0f), Vector4(w[2], w[6], -w[10], 0.0f),
                                               Vector4(w[3], w[7], -w[11], 1.0f));
    td.viewToProjection = Matrix4(Vector4(p[0], 0.0f, 0.0f, 0.0f), Vector4(0.0f, p[5], 0.0f, 0.0f), Vector4(0.0f, 0.0f, kDepth, 1.0f), Vector4(0.0f, 0.0f, -kDepth, 0.0f));
    td.worldToViewPathId = 3;   // as from a draw's constants
    td.viewportWidth = nf.viewW;
    td.viewportHeight = nf.viewH;
    return true;
  }

  // True: the scene has every prop of this draw from its record (nativePropsSubmit), so the draw adds nothing.
  static bool nativePropsSkipDraw(NativeFeed& nf, const NativeFeed::Part& part, const std::vector<Matrix4>& tforms, const D3D11ContextState& st) {
    float origin[3];
    if (!psPerCameraFloats(st, "c_cameraOrigin", origin, 3) || isSkyCamera(origin))
      return false;
    const bool seeThrough = st.om.cbState != nullptr && st.om.cbState->Desc()->RenderTarget[0].BlendEnable;
    for (const Matrix4& t : tforms)
      if (!nf.inScene(nf.find(part.model, t), part, seeThrough))
        return false;
    modelIsListed();
    return true;
  }

  // The engine's own material (materialsystem_dx11, one object of 256 bytes each), found in memory 2026-12-26.
  // ARCHITECTURE_PLAN_3 N1: everything a draw's material is made of, without the draw. READ ONLY.
  struct NativeMaterial {
    const char* name = "";                       // +24
    const uint8_t* colourPass = nullptr;         // +72, the material the colour pass draws with; null: this one
    const uint32_t* state = nullptr;             // +80, blend of 4 targets, write mask, depth and raster flags
    const char* shaderName = "";                 // +144 -> +8
    ID3D11PixelShader* const* pixelShaders = nullptr;   // +144 -> +80 -> +16, 16 variants, every other pointer
    ID3D11VertexShader* const* vertexShaders = nullptr; // +144 -> +72 -> +16, the same way, 32 variants
    ID3D11Buffer* constants = nullptr;           // +216
    std::vector<ID3D11ShaderResourceView* const*> textures;   // +152, each texture's view at +288: streaming replaces it
    bool world = false;                          // drawn as part of the level, not as a model
    bool sky = false;                            // worn in the 3D sky, whose fades are measured in its own small units
    bool adds() const { return state[0] == 0xF0138086u; }                 // ONE + ONE
    bool blended() const { return state[0] == 0xF0138286u || adds(); }    // the first: ONE + INV_SRC_ALPHA
    std::array<float, 4> colour { 1.0f, 1.0f, 1.0f, 1.0f };   // not the material's: the game's own for the one model that wears it
    int pixelDrawn = -1, vertexDrawn = -1;       // the variants a model drawn by itself uses, as its draw has them
    Com<ID3D11ShaderResourceView> screenMask;    // of a Titan's windscreen: where it is clear. The engine binds it, no material has it
    int pixelVariant() const { return pixelDrawn >= 0 ? pixelDrawn : world ? 0 : pixelShaders[2 * 2] != nullptr ? 2 : 10; }
    // Which of its variants these are. False: neither the colour pass nor any other of this material.
    bool setDrawn(const ID3D11PixelShader* ps, const ID3D11VertexShader* vs) {
      pixelDrawn = vertexDrawn = -1;
      for (int i = 0; i < 16; ++i) if (pixelShaders[2 * i] == ps) { pixelDrawn = i; break; }
      for (int i = 0; i < 64; ++i) if (vertexShaders[i] == vs) { vertexDrawn = i; break; }
      return pixelDrawn >= 0 && vertexDrawn >= 0;
    }
  };
  static std::shared_ptr<NativeMaterial> nativeMaterial(const void* object) {
    if (object == nullptr) return nullptr;
    const auto result = std::make_shared<NativeMaterial>();
    NativeMaterial& out = *result;
    const auto* m = static_cast<const uint8_t*>(object);
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    if (!EngineSymbols::readable(m, 224)) return nullptr;
    const uint8_t* const shaders = at(m, 144);
    const auto* const list = reinterpret_cast<const uint8_t* const*>(at(m, 152));
    const intptr_t count = (at(m, 160) - at(m, 152)) / 8;
    if (count <= 0 || count > 32 || !EngineSymbols::readable(list, size_t(count) * 8u) || !EngineSymbols::readable(shaders, 88)
        || !EngineSymbols::readable(at(shaders, 80), 24) || !EngineSymbols::readable(at(at(shaders, 80), 16), 256)
        || !EngineSymbols::readable(at(shaders, 72), 24) || !EngineSymbols::readable(at(at(shaders, 72), 16), 512)) return nullptr;
    for (intptr_t i = 0; i < count; ++i) {
      if (list[i] != nullptr && !EngineSymbols::readable(list[i], 304)) return nullptr;
      out.textures.push_back(list[i] != nullptr ? reinterpret_cast<ID3D11ShaderResourceView* const*>(list[i] + 288) : nullptr);
    }
    out.name = reinterpret_cast<const char*>(at(m, 24));
    out.shaderName = reinterpret_cast<const char*>(at(shaders, 8));
    out.colourPass = at(m, 72);
    out.pixelShaders = reinterpret_cast<ID3D11PixelShader* const*>(at(at(shaders, 80), 16));
    out.vertexShaders = reinterpret_cast<ID3D11VertexShader* const*>(at(at(shaders, 72), 16));
    out.constants = reinterpret_cast<ID3D11Buffer*>(const_cast<uint8_t*>(at(m, 216)));
    out.state = reinterpret_cast<const uint32_t*>(m + 80);
    return result;
  }

  // The old kind of material (a .vmt with the shader UnlitTwoTexture) has no such object: the highlight of a robot's weak
  // points (models/titans/titan_ar_marker) and the third layer of an energy shield. What it is made of is taken from what
  // is bound at its draw. Read out of PS 68297464 and e270a2ff (blended ONE + ONE):
  //   x = (1 - |N.V|)^2, fresnel_i = bias_i + scale_i * x * lerp(1, x, sharpness_i)
  //   layer_i = texture_i * c_layerColor_i * fresnel_i       the second is read at the place on the screen
  //   sum = (layer_1.rgb * layer_1.a + layer_2.rgb * layer_2.a) * colour.rgb * 2 * colour.a
  //   light = sum * max(sum), and at most 5
  // and the shield's adds colour.rgb * colour.a * c_edgeConstants.rgb * .w * (1 - saturate(gap / reach))^power, where gap
  // is how far behind the shield the next solid thing is.
  // The game has 89 of these shaders, made of a few switches (2026-12-29):
  // - no fresnel; the second texture at coordinates of the mesh (c_base2* in the vertex shader) instead of the screen's
  // - layer_1 * layer_2 instead of the sum, then without the 2
  // - over what is behind it (ONE + INV_SRC_ALPHA) or solid: then light = sum, not sum * max(sum)
  // Not done: those that erode their edges (c_alphaErosionHardness), and a product with fresnel, which is taken for a sum.
  // "Basic" (PS 7e045d4e, a pane in the Titan's cockpit) is one texture times a colour. Solid, it goes in as a sum of one.
  // The texture factor has room for one number that says how far the second texture has moved. Down is where it goes unless
  // the mode says sideways too, by the same way or against it.
  enum TwoTextureMode : uint32_t { kSecondOnMesh = 1u, kProduct = 2u, kCovers = 4u, kSolid = 8u, kSideways = 16u, kDownToo = 32u, kUpToo = 64u };
  struct TwoTextureLook {
    struct Values {
      float layer1[4], layer2[4];
      float bias1, scale1, sharp1, bias2, scale2, sharp2;
      float moveX[2], moveY[2], move[2];
      float edge[4], reach, power;
      uint32_t mode;
      float first[6];      // c_base1TexCoordTransform: rotate and scale by rows, then where it has moved to
    };
    Values v {};
    Com<ID3D11PixelShader> ps;
    Com<ID3D11VertexShader> vs;
    Com<ID3D11ShaderResourceView> views[2];
    ID3D11PixelShader* pixelShaders[32] = {};     // laid out as the engine's own lists are
    ID3D11VertexShader* vertexShaders[64] = {};
    ID3D11ShaderResourceView* textures[2] = {};
    uint32_t slots[2] = {};
    uint32_t state[6] = {};
  };
  struct NativeTwoTexture : NativeMaterial { const TwoTextureLook* bound = nullptr; };
  using TwoTextureLooks = std::map<std::tuple<const void*, const void*, const void*>, TwoTextureLook>;   // material, shaders. Under nativeModelCalls().mu
  static TwoTextureLooks& twoTextureLooks() {
    static livestate::LiveStaticBlock<TwoTextureLooks> s_looks;
    return s_looks.get();
  }
  static constexpr char kTwoTextureName[] = "UnlitTwoTexture";
  static const TwoTextureLook* twoTextureOf(const NativeMaterial& m) {
    return m.shaderName == kTwoTextureName ? static_cast<const NativeTwoTexture&>(m).bound : nullptr;
  }
  // Which of them add their layers, by what their code does: the rest multiply them.
  static bool twoTextureAdds(const D3D11CommonShader* psc) {
    static const char* const s_adds[] = { "1ca1f1e8", "7202f2c0", "26b1854d", "276943f7", "ad1729c6", "68297464", "b6436dfb", "a4506ada", "cbf5c709", "e270a2ff" };
    const std::string key = psc->GetName();
    return std::any_of(std::begin(s_adds), std::end(s_adds), [&](const char* id) { return key.compare(3, 8, id) == 0; });
  }
  static bool drawsTwoTexture(const D3D11CommonShader* psc, bool seeThrough) {
    return psc->FindCBuffer("CBufUnlitTwoTexture") != nullptr || (!seeThrough && psc->FindCBuffer("CBufBasicStatic") != nullptr);
  }
  static void twoTextureNote(const D3D11ContextState& st, const void* material) {
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    const bool basic = psc->FindCBuffer("CBufUnlitTwoTexture") == nullptr;
    if (st.om.cbState == nullptr || psc->ReadsCBField("CBufUnlitTwoTexture", "c_alphaErosionHardness"))
      return;
    const auto& blend = st.om.cbState->Desc()->RenderTarget[0];
    const bool covers = blend.BlendEnable && blend.DestBlend == D3D11_BLEND_INV_SRC_ALPHA;
    if (blend.BlendEnable && (blend.SrcBlend != D3D11_BLEND_ONE || (!covers && blend.DestBlend != D3D11_BLEND_ONE)))
      return;
    const auto read = [&](const char* field, float* to, size_t count, size_t after = 0u) {
      const auto loc = psc->FindCBField("CBufUnlitTwoTexture", field);
      if (!loc || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const auto& cb = st.ps.constantBuffers[loc->slot];
      size_t size = 0;
      const uint8_t* bytes = cb.buffer != nullptr ? stagedCbBytes(cb.buffer.ptr(), size) : nullptr;
      if (bytes == nullptr && cb.buffer != nullptr) {
        bytes = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
        size = cb.buffer->Desc()->ByteWidth;
      }
      const size_t at = size_t(cb.constantOffset) * 16 + loc->offset + after;
      if (bytes == nullptr || at + count * sizeof(float) > size) return false;
      std::memcpy(to, bytes + at, count * sizeof(float));
      return std::all_of(to, to + count, [](float f) { return std::isfinite(f); });
    };
    TwoTextureLook::Values v {};
    v.moveX[0] = v.moveY[1] = 1.0f;
    if (basic)
      v.layer1[0] = v.layer1[1] = v.layer1[2] = v.layer1[3] = 1.0f;
    else if (!read("c_layerColor1", v.layer1, 4) || !read("c_layerColor2", v.layer2, 4)
        || !read("c_fresnelBias1", &v.bias1, 1) || !read("c_fresnelScale1", &v.scale1, 1) || !read("c_fresnelCurveSharpness1", &v.sharp1, 1)
        || !read("c_fresnelBias2", &v.bias2, 1) || !read("c_fresnelScale2", &v.scale2, 1) || !read("c_fresnelCurveSharpness2", &v.sharp2, 1)
        || !read("c_base2TexCoordTransformRotateX", v.moveX, 2) || !read("c_base2TexCoordTransformRotateY", v.moveY, 2)
        || !read("c_base2TexCoordTransformTranslate", v.move, 2))
      return;
    // Only the shield's shader looks at the depth behind it. The reach (a quarter of it) and the power come two rows after the edge's colour.
    if (psc->FindResourceSlot("DepthTexture") != UINT32_MAX && read("c_edgeConstants", v.edge, 4) && read("c_edgeConstants", &v.reach, 2, 32u) && v.reach > 0.0f)
      v.reach *= 4.0f;
    else
      v.edge[3] = v.reach = v.power = 0.0f;
    const uint32_t slots[2] = { psc->FindResourceSlot("BaseTexture"), psc->FindResourceSlot(basic ? "BaseTexture" : "BaseTexture2") };
    if (slots[0] >= 8u || slots[1] >= 8u)
      return;
    if (!psc->ReadsCBField("CBufUnlitTwoTexture", "c_fresnelBias1")) {
      v.bias1 = v.bias2 = 1.0f;
      v.scale1 = v.scale2 = v.sharp1 = v.sharp2 = 0.0f;
      const bool product = !basic && !twoTextureAdds(psc);
      if (covers && !product)
        return;
      v.mode = (basic || !psc->ReadsCBField("CBufUnlitTwoTexture", "c_base2TexCoordTransformRotateX") ? kSecondOnMesh : 0u)
             | (product ? kProduct : 0u) | (covers ? kCovers : 0u) | (!blend.BlendEnable ? kSolid : 0u);
      if (covers)
        v.bias2 = v.layer1[3] * v.layer2[3];   // what the opacity is times the two textures' and the colour's
      if (!blend.BlendEnable)
        v.layer1[3] = v.layer2[3] = 1.0f;
      if (product || basic)
        for (int i = 0; i < 3; ++i) v.layer1[i] *= 0.5f;   // twoTextureFactor has the sum's 2 in it
    } else if (blend.BlendEnable && !covers) {
      if (v.scale1 == 0.0f && v.scale2 == 0.0f) v.sharp1 = v.sharp2 = 0.0f;   // without a scale it says nothing, and the second says the mode
    } else {
      return;
    }
    auto* const ps = static_cast<ID3D11PixelShader*>(st.ps.shader.ptr());
    auto* const vs = static_cast<ID3D11VertexShader*>(st.vs.shader.ptr());
    TwoTextureLook& look = twoTextureLooks()[{ material, ps, vs }];
    if (basic || !read("c_base1TexCoordTransformRotateX", v.first, 6) || std::abs(v.first[0] * v.first[3] - v.first[1] * v.first[2]) < 1e-6f) {
      const float asIs[6] = { 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f };
      std::copy_n(asIs, 6, v.first);
    }
    for (int i = 4; i < 6; ++i) v.first[i] -= std::floor(v.first[i]);
    // Which way the second one moves. ponytail: two directions at two speeds would need a second number; it then only goes down.
    if ((v.mode & kSecondOnMesh) != 0u && look.ps != nullptr) {
      const auto gone = [&](int i) { const float d = v.move[i] - look.v.move[i]; return d - std::round(d); };
      const float x = gone(0), y = gone(1);
      const auto near0 = [](float f) { f -= std::round(f); return std::abs(f) < 1e-3f; };
      v.mode |= look.v.mode & (kSideways | kDownToo | kUpToo);
      if (std::abs(x) > 1e-5f && std::abs(x) < 0.4f) {
        v.mode &= ~(kSideways | kDownToo | kUpToo);
        if (std::abs(y) < 1e-5f) v.mode |= kSideways;
        else if (near0(v.move[0] - v.move[1])) v.mode |= kSideways | kDownToo;
        else if (near0(v.move[0] + v.move[1])) v.mode |= kSideways | kUpToo;
      }
    }
    if (look.ps == nullptr)
      Logger::warn(str::format("[TwoTexture] ps=", psc->GetName().substr(0, 11), " mode=", v.mode, " layers=", v.layer1[0], ",", v.layer1[1], ",", v.layer1[2], ",", v.layer1[3],
        "|", v.layer2[0], ",", v.layer2[1], ",", v.layer2[2], ",", v.layer2[3], " second at ", v.moveX[0], ",", v.moveX[1], "|", v.moveY[0], ",", v.moveY[1], "+", v.move[0], ",", v.move[1], " first at ", v.first[0], ",", v.first[1], "|", v.first[2], ",", v.first[3], "+", v.first[4], ",", v.first[5], " edge=", v.edge[0], ",", v.edge[1], ",", v.edge[2], ",", v.edge[3],
        " reach=", v.reach, " power=", v.power));
    look.v = v;
    look.ps = ps;
    look.vs = vs;
    look.pixelShaders[0] = ps;
    look.vertexShaders[0] = vs;
    look.state[0] = !blend.BlendEnable ? 0xF0138004u : covers ? 0xF0138286u : 0xF0138086u;
    look.state[5] = st.rs.state != nullptr && st.rs.state->Desc()->CullMode == D3D11_CULL_BACK ? 0x00040000u : 0u;
    for (int i = 0; i < 2; ++i) {
      look.slots[i] = slots[i];
      look.views[i] = static_cast<ID3D11ShaderResourceView*>(st.ps.shaderResources.views[slots[i]].ptr());
      look.textures[i] = look.views[i].ptr();
    }
  }
  static std::shared_ptr<NativeMaterial> twoTextureMaterial(const void* material, const void* ps, const void* vs) {
    TwoTextureLooks& looks = twoTextureLooks();
    const auto found = looks.find({ material, ps, vs });
    if (found == looks.end() || found->second.textures[0] == nullptr || found->second.textures[1] == nullptr) return nullptr;
    const TwoTextureLook& look = found->second;
    const auto m = std::make_shared<NativeTwoTexture>();
    m->bound = &look;
    m->name = m->shaderName = kTwoTextureName;
    m->state = look.state;
    m->pixelShaders = look.pixelShaders;
    m->vertexShaders = look.vertexShaders;
    m->textures.resize(std::max(look.slots[0], look.slots[1]) + 1u, nullptr);
    for (int i = 0; i < 2; ++i) m->textures[look.slots[i]] = &look.textures[i];
    return m;
  }

  // The material a mesh is drawn with, null if the mesh or the material cannot come from the engine. With shaders: of a
  // model drawn by itself, whose shaders must be this material's. Other ones are laid over it (a cloak, fire): that draw stays.
  // `bareSolid`: a solid mesh may lack normals.
  static std::shared_ptr<NativeMaterial> nativeMeshMaterial(const NativeMeshEntry& e, const ID3D11PixelShader* ps, const ID3D11VertexShader* vs, bool bareSolid = false) {
    if (e.mesh == nullptr || e.mesh->ib == nullptr || !(e.mesh->known() || e.mesh->bare())) return nullptr;
    std::shared_ptr<NativeMaterial> m = nativeMaterial(e.material);
    if (m != nullptr && m->colourPass != nullptr) m = nativeMaterial(m->colourPass);
    if (m == nullptr && ps != nullptr) m = twoTextureMaterial(e.material, ps, vs);
    // Of the listed props a solid one without normals may be the sky's dome (nativeSkyPropNote).
    if (m == nullptr || (ps == nullptr && !bareSolid && !e.mesh->known() && !m->blended())) return nullptr;
    return ps == nullptr || m->setDrawn(ps, vs) ? m : nullptr;
  }
  // What of a material is not as nativeMaterial wants it. For the log.
  static std::string nativeMaterialWhy(const void* object) {
    const auto* const m = static_cast<const uint8_t*>(object);
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    if (m == nullptr) return "none";
    if (!EngineSymbols::readable(m, 224)) return "the material itself";
    std::string why = EngineSymbols::readable(at(m, 24), 8) ? std::string(reinterpret_cast<const char*>(at(m, 24))) : std::string("no name");
    const uint8_t* const shaders = at(m, 144);
    if (!EngineSymbols::readable(shaders, 88)) return why + " has no shaders";
    if (EngineSymbols::readable(at(shaders, 8), 8)) why += str::format(" shader=", reinterpret_cast<const char*>(at(shaders, 8)));
    return why + str::format(" textures=", (at(m, 160) - at(m, 152)) / 8, " list=", EngineSymbols::readable(at(m, 152), 8), " pixel=", EngineSymbols::readable(at(shaders, 80), 24),
      " vertex=", EngineSymbols::readable(at(shaders, 72), 24), " colour pass=", at(m, 72) != nullptr, " blend=0x", std::hex, *reinterpret_cast<const uint32_t*>(m + 80));
  }
  // Why a mesh got no record. For the log.
  static std::string nativeMeshWhy(const NativeMeshEntry& e) {
    if (e.mesh == nullptr) return " mesh not found";
    const std::shared_ptr<NativeMaterial> m = nativeMaterial(e.material);
    if (!e.mesh->known() && !e.mesh->bare())
      return str::format(" vertex layout not known: format=0x", std::hex, e.mesh->vertexFormat, " stride=", std::dec, e.mesh->stride);
    return str::format(" | format=0x", std::hex, e.mesh->vertexFormat, " stride=", std::dec, e.mesh->stride, " vertices=", e.mesh->vertexCount,
      " indices=", e.mesh->ib != nullptr, m == nullptr ? " material not readable: " + nativeMaterialWhy(e.material)
        : str::format(" material=", m->name, " shader=", m->shaderName, " colour pass=", m->colourPass != nullptr, " blend=0x", std::hex, m->state[0],
            std::dec, " textures=", m->textures.size(), " shaders=", m->pixelShaders[4] != nullptr, m->pixelShaders[20] != nullptr));
  }

  // The engine's mesh and material for one part of a prop, in one skin.
  static NativeMeshEntry nativePropMesh(const NativeFeed& nf, const NativeFeed::Part& part, uint8_t skin) {
    const NativeModelMeshes mm = nativeModelMeshes(nf.src[nf.byModel[size_t(part.model)][0]].model, skin);
    const std::vector<NativeFeed::Part>& parts = nf.partsOf[size_t(part.model)];   // made from the same list, in its order
    size_t n = 0;
    for (const NativeMeshEntry& e : mm.meshes) {
      if (e.mesh->vb == nullptr) continue;
      if (n < parts.size() && parts[n].id == part.id) return e;
      ++n;
    }
    return NativeMeshEntry { };
  }

  // Everything of a material the game changes while a level runs: streaming swaps texture views, scripts write constants.
  static uint64_t nativeMaterialLook(const NativeMaterial& m) {
    const auto* const constants = static_cast<const D3D11Buffer*>(m.constants);
    uint64_t h = constants != nullptr ? constants->GetMapGeneration() + 1u : 1ull;
    if (m.colour != std::array<float, 4>{ 1.0f, 1.0f, 1.0f, 1.0f })
      h = XXH64(m.colour.data(), sizeof(m.colour), h);
    if (const TwoTextureLook* const two = twoTextureOf(m)) {
      TwoTextureLook::Values v = two->v;
      if (m.colour[3] <= 0.0f) v.move[0] = v.move[1] = v.first[4] = v.first[5] = 0.0f;   // it moves all the time, seen or not
      h = XXH64(&v, sizeof(v), h);
    }
    for (const auto* view : m.textures) {
      const void* const v = view != nullptr ? *view : nullptr;
      h = XXH64(&v, sizeof(v), h);
    }
    if (m.screenMask != nullptr) {
      const void* const v = m.screenMask.ptr();
      h = XXH64(&v, sizeof(v), h);
    }
    return h;
  }

  // True: the scene gets it from the feed, so the draw adds nothing.
  // Of models handed over in a group a draw may have some: `places` says where its copies are, and `part` which listed prop
  // has these vertices, if any.
  // `bones`: those places are of animated copies, each its first bone's.
  static bool nativeModelNote(const D3D11ContextState& st, const std::vector<Matrix4>* places = nullptr, const NativeFeed::Part* part = nullptr, bool bones = false);

  // The same for a draw of several copies without bones, which stand where the draw's own list of instances says.
  static bool nativeGroupNote(const D3D11ContextState& st, uint32_t frame, UINT copies, UINT startInstance) {
    if (copies < 2u || copies > 1024u || st.vs.shader == nullptr || st.ps.shader == nullptr || st.om.renderTargetViews[0] == nullptr
        || !NativePropOptions::nativeStaticProps())
      return false;
    static thread_local std::vector<Matrix4> s_group;
    s_group.resize(copies);
    for (UINT i = 0; i < copies; ++i) {
      float m[28];
      Vector3 at;
      if (!drawsInstance(st, m, at, startInstance + i))
        return false;
      s_group[i] = Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f), Vector4(m[2], m[6], m[10], 0.0f), Vector4(at.x, at.y, at.z, 1.0f));
    }
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    nf.begin(frame);
    const auto part = nf.parts.find(static_cast<ID3D11Buffer*>(st.ia.vertexBuffers[0].buffer.ptr()));
    // The engine also draws prop models as moving objects, in their own draws: those are not in the list.
    if (part == nf.parts.end() || nf.find(part->second.model, s_group[0]) < 0) {
      if (!nativeModelNote(st, &s_group, part != nf.parts.end() ? &part->second : nullptr))
        return false;
      nativeNoteView(nf, st);
      return true;
    }
    nativeNoteView(nf, st);
    // The engine draws a cutout prop in two halves: a prepass that only lays down the
    // cutout's depth (its shader outputs nothing), then the real material, shaded
    // where that depth landed. They are one object, and the prepass is not needed for it.
    const D3D11CommonShader* psc = st.ps.shader->GetCommonShader();
    if (psc == nullptr || !psc->HasColorOutput() || (psc->WritesCoverageMask() && !isDitherFadeShading(psc))) {
      ++nf.nCov;
      return true;
    }
    if (!nativePropsSkipDraw(nf, part->second, s_group, st) && !nativeModelNote(st, &s_group, &part->second))
      return false;
    ++nf.nSkipped;
    return true;
  }

  // N4: the level's world geometry as the engine keeps it, found in memory 2026-12-26. One set of tables per level,
  // never changed while it runs. READ ONLY.
  struct NativeWorldMesh {
    uint16_t flags;            // low 4 bits: vertex type
    uint16_t unknown;
    uint32_t firstIndex;
    uint16_t triangles;
    uint16_t firstVertex;      // from its sort's
    uint16_t lastVertex;       // from firstVertex
    uint16_t sort;
    const void* material;      // the same as its sort's
  };
  struct NativeWorldSort {     // one material on one lightmap page
    const void* material;
    int16_t lightmap, cubemap;
    uint32_t firstVertex, vertexCount;
    uint32_t type;
    uint32_t unknown[2];
  };
  struct NativeWorldVertices { uint64_t format; uint32_t count; uint16_t stride, id; ID3D11Buffer* buffer; };
  static_assert(sizeof(NativeWorldMesh) == 24 && sizeof(NativeWorldSort) == 32 && sizeof(NativeWorldVertices) == 24);

  struct NativeWorld {
    const NativeWorldMesh* meshes = nullptr;
    const uint16_t* indices = nullptr;
    const NativeWorldSort* sorts = nullptr;
    NativeWorldVertices vertices;               // of type 2, all but the next two
    NativeWorldVertices sheets;                 // of type 3: fog, light shafts, painted-on shade
    NativeWorldVertices unlit;                  // of type 1: plain black surfaces, hologram maps
    uint32_t drawnCount = 0u;                   // the solid ones, then decals, then see-through ones
    uint32_t allCount = 0u;                     // with a few special groups
  };
  static bool nativeWorld(NativeWorld& n) {
    const uintptr_t global = EngineSymbols::resolve(tf2sym::kDepthOnlyWorldData);
    const uintptr_t buffers = EngineSymbols::resolve(tf2sym::kWorldVertexBuffers);
    const uint8_t* data = nullptr;
    uint8_t head[176];
    if (global == 0u || buffers == 0u || !engineRead(reinterpret_cast<const void*>(global), &data, sizeof(data)) || !engineRead(data, head, sizeof(head)))
      return false;
    const auto pointer = [&](size_t at) { const uint8_t* p; std::memcpy(&p, head + at, sizeof(p)); return p; };
    std::memcpy(&n.drawnCount, head + 16, 4);
    std::memcpy(&n.allCount, head + 24, 4);
    n.meshes = reinterpret_cast<const NativeWorldMesh*>(pointer(104));
    n.indices = reinterpret_cast<const uint16_t*>(pointer(136));
    n.sorts = reinterpret_cast<const NativeWorldSort*>(pointer(168));
    return n.drawnCount != 0u && n.allCount >= n.drawnCount && n.allCount <= 0xFFFFFu
      && engineRead(reinterpret_cast<const NativeWorldVertices*>(buffers) + 2, &n.vertices, sizeof(n.vertices)) && n.vertices.buffer != nullptr
      && engineRead(reinterpret_cast<const NativeWorldVertices*>(buffers) + 3, &n.sheets, sizeof(n.sheets))
      && engineRead(reinterpret_cast<const NativeWorldVertices*>(buffers), &n.unlit, sizeof(n.unlit));
  }

  // One moving part of the level: its surfaces, one record per material, made when the engine first draws it.
  struct NativeWorldPart {
    const uint8_t* model = nullptr;
    uint64_t entity = 0ull;
    uint32_t first = 0u, count = 0u;            // surfaces
    std::deque<NativeFeed::Record> records;
    std::array<float, 12> at {}, last {};       // where it is, and was when the scene last got it
    bool seen = false;                          // drawn in this frame
  };

  // The world's solid surfaces, one record per material and cell of the level. Made once per level.
  struct NativeWorldFeed {
    std::deque<NativeWorldPart> parts;
    std::vector<uint16_t> partOf;               // by vertex: 1 + the first of `parts` that has it, 0 if none does
    std::vector<NativeWorldPart*> partsSeen;    // this frame's
    uint32_t partPlaced = 0u;                   // from the engine's own calls
    uint32_t partSkipped = 0u, partLost = 0u;   // draws of parts: not needed; of a place the engine did not give
    const void* meshes = nullptr;               // the engine's table these were made from
    Com<ID3D11Buffer> vertices;                 // the engine's vertex buffer its draws bind. Held: its address says which level this is
    Com<ID3D11Buffer> sheets, unlit;            // the same for these
    std::deque<NativeFeed::Record> records;
    std::vector<Com<ID3D11Buffer>> buffers;    // the records' own: the engine's indices come in the order it draws them
    std::unordered_map<const void*, NativeFeed::Record*> byConstants;   // a material's constant buffer -> one of its records
    std::set<std::pair<const void*, uint32_t>> draws;   // what a draw of these binds: constants, and the offset into the vertices
    std::vector<bool> inScene;                  // by vertex: the ordinary ones, the sheets', the unlit
    uint32_t sheetsFrom = 0u, unlitFrom = 0u;   // where in it those start
    uint32_t skipped = 0u, unread = 0u;
    float gameTime = 0.0f;
  };
  static NativeWorldFeed& nativeWorldFeed() {
    static livestate::LiveStaticBlock<NativeWorldFeed> s_feed;
    return s_feed.get();
  }

  // The first vertex a draw uses, UINT32_MAX if its indices cannot be read.
  static uint32_t drawsFirstVertex(const D3D11ContextState& st, UINT startIndex, INT baseVertex) {
    const auto& ib = st.ia.indexBuffer;
    const auto& vb = st.ia.vertexBuffers[0];
    if (ib.buffer == nullptr || vb.stride == 0u)
      return UINT32_MAX;
    const size_t size = ib.format == DXGI_FORMAT_R32_UINT ? 4 : 2, at = ib.offset + size_t(startIndex) * size;
    // What the game wrote this frame, or the copy kept of a buffer that never changes.
    const auto* data = reinterpret_cast<const uint8_t*>(ib.buffer->GetMappedSlice().mapPtr);
    if (data == nullptr && ib.buffer->GetImmutableData().size() >= ib.buffer->Desc()->ByteWidth)
      data = ib.buffer->GetImmutableData().data();
    if (data == nullptr || at + size > ib.buffer->Desc()->ByteWidth)
      return UINT32_MAX;
    uint32_t index = 0u;
    std::memcpy(&index, data + at, size);
    return index + uint32_t(baseVertex) + vb.offset / vb.stride;
  }

  // The engine's ModelInstance of a draw of one object: its place (rows, relative to the camera), the last one, its colour;
  // and where that is in the world.
  static bool drawsInstance(const D3D11ContextState& st, float (&instance)[28], Vector3& where, UINT startInstance) {
    const D3D11CommonShader* const vsc = st.vs.shader->GetCommonShader();
    const uint8_t* bytes = nullptr;
    size_t size = 0, offset = 0;
    if (const auto at = vsc->FindCBField("CBufModelInstance", "c_modelInst")) {
      if (at->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT)
        return false;
      const auto& cb = st.vs.constantBuffers[at->slot];
      bytes = cb.buffer != nullptr ? stagedCbBytes(cb.buffer.ptr(), size) : nullptr;
      if (bytes == nullptr && cb.buffer != nullptr) {
        bytes = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
        size = cb.buffer->Desc()->ByteWidth;
      }
      offset = size_t(cb.constantOffset) * 16 + at->offset;
    } else {
      // Made for groups: the first of COLOR1's numbers, one set per copy, says which entry of a list of 208 bytes each.
      const uint32_t slot = vsc->FindResourceSlot("g_modelInst");
      const D3D11InputLayout* const layout = st.ia.inputLayout.ptr();
      if (slot >= D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT || layout == nullptr)
        return false;
      const auto* const view = static_cast<const D3D11ShaderResourceView*>(static_cast<ID3D11ShaderResourceView*>(st.vs.shaderResources.views[slot].ptr()));
      if (view == nullptr || view->GetViewInfo().Dimension != D3D11_RESOURCE_DIMENSION_BUFFER)
        return false;
      auto* const list = static_cast<D3D11Buffer*>(view->GetViewInfo().pResource);
      for (const D3D11RtxSemantic& s : layout->GetRtxSemantics()) {
        if (!s.perInstance || s.index != 1u || std::strcmp(s.name, "COLOR") != 0 || s.format != VK_FORMAT_R16G16B16A16_UINT)
          continue;
        const auto& numbers = st.ia.vertexBuffers[s.inputSlot];
        if (numbers.buffer == nullptr)
          return false;
        const std::vector<uint8_t>& kept = numbers.buffer->GetImmutableData();
        const auto* const from = kept.empty() ? reinterpret_cast<const uint8_t*>(numbers.buffer->GetMappedSlice().mapPtr) : kept.data();
        const size_t at = size_t(numbers.offset) + size_t(startInstance) * numbers.stride + s.byteOffset;
        if (from == nullptr || at + 2u > (kept.empty() ? size_t(numbers.buffer->Desc()->ByteWidth) : kept.size()))
          return false;
        uint16_t number;
        std::memcpy(&number, from + at, sizeof(number));
        bytes = reinterpret_cast<const uint8_t*>(list->GetMappedSlice().mapPtr);
        size = list->Desc()->ByteWidth;
        offset = (size_t(view->Desc().Buffer.FirstElement) + number) * 208u;
        break;
      }
    }
    float camera[3];
    if (bytes == nullptr || offset + sizeof(instance) > size || !psPerCameraFloats(st, "c_cameraOrigin", camera, 3))
      return false;
    std::memcpy(instance, bytes + offset, sizeof(instance));
    where = Vector3(instance[3] + camera[0], instance[7] + camera[1], instance[11] + camera[2]);
    return true;
  }

  // True: this draw is of a moving part, at a place the engine gave for it, so the scene gets it from there.
  static bool nativePartNote(NativeWorldFeed& wf, const D3D11ContextState& st, uint32_t of) {
    float instance[28];
    Vector3 where;
    if (!drawsInstance(st, instance, where))
      return false;
    for (int i = 24; i < 28; ++i)   // a colour of its own, which only the draw has
      if (std::abs(instance[i] - 1.0f) > 1.0f / 512.0f) return false;
    NativePartNotes& notes = nativePartNotes();
    std::lock_guard<std::mutex> lk(notes.mu);
    for (NativeWorldPart& part : wf.parts) {
      if (part.first != wf.parts[of].first) continue;
      const auto note = notes.parts.find({ part.model, part.entity });
      if (note == notes.parts.end()) continue;
      const NativePartNote& p = note->second;
      for (uint32_t k = 0; k < std::min<uint32_t>(p.n, uint32_t(p.at.size())); ++k) {
        const std::array<float, 12>& m = p.at[(p.n - 1u - k) % p.at.size()];
        bool same = lengthSqr(Vector3(m[3], m[7], m[11]) - where) < 0.05f * 0.05f;
        for (int i = 0; i < 12 && same; ++i)
          same = (i & 3) == 3 || std::abs(m[i] - instance[i]) < 0.001f;
        if (!same) continue;
        part.at = m;
        if (!std::exchange(part.seen, true)) wf.partsSeen.push_back(&part);
        psPerCameraFloats(st, "c_gameTime", &wf.gameTime, 1);
        ++wf.partSkipped;
        return true;
      }
    }
    ++wf.partLost;
    return false;
  }

  // True: this draw is of level surfaces that are in the scene already.
  // Its first vertex says so for certain: no two of a level's meshes share one (map files of all 37 levels, 2026-12-27). Material
  // and offset do not: doors, lifts and whole ships, and the special groups such as light blockers, may have those of the world.
  static bool nativeWorldSkipDraw(const D3D11ContextState& st, UINT startIndex, INT baseVertex) {
    NativeWorldFeed& wf = nativeWorldFeed();
    const auto& vb = st.ia.vertexBuffers[0];
    auto* const from = static_cast<ID3D11Buffer*>(vb.buffer.ptr());
    if (from == nullptr || wf.vertices == nullptr || (from != wf.vertices.ptr() && from != wf.sheets.ptr() && from != wf.unlit.ptr()))
      return false;
    const D3D11CbufferInfo* const info = st.ps.shader->GetCommonShader()->FindCBuffer("CBufUberStatic");
    if (info == nullptr || info->bindSlot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT)
      return false;
    float origin[3];
    if (wf.draws.count({ static_cast<ID3D11Buffer*>(st.ps.constantBuffers[info->bindSlot].buffer.ptr()), uint32_t(vb.offset) }) == 0u
        || !psPerCameraFloats(st, "c_cameraOrigin", origin, 3) || isSkyCamera(origin))
      return false;
    const uint32_t first = drawsFirstVertex(st, startIndex, baseVertex);
    if (first == UINT32_MAX) {
      ++wf.unread;
      return false;
    }
    const size_t vertex = size_t(first) + (from == wf.sheets.ptr() ? wf.sheetsFrom : from == wf.unlit.ptr() ? wf.unlitFrom : 0u);
    if (vertex >= wf.inScene.size())
      return false;
    if (!wf.inScene[vertex])
      return wf.partOf[vertex] != 0u && nativePartNote(wf, st, wf.partOf[vertex] - 1u);
    psPerCameraFloats(st, "c_gameTime", &wf.gameTime, 1);   // water flows by it
    ++wf.skipped;
    return true;
  }

  // N5: the models the engine drew by themselves in this frame, each from its call (noteModelCall) and its own mesh and
  // material. A draw only says that this mesh of that call is in this frame's picture.
  struct NativeModelFeed {
    static constexpr int kModel = -2;   // Record::model of these: the scene never holds them by itself, they move
    struct Object {
      NativeFeed::Record record;
      NativeMeshEntry mesh {};
      ID3D11PixelShader* ps = nullptr;
      ID3D11VertexShader* vs = nullptr;
      uint64_t owner = 0ull;
      bool tried = false, usable = false, made = false;
      bool seeThrough = false;   // its material is,
      bool linear = false;       // and gets its call's colour made linear
      std::array<float, 4> tint { 1.0f, 1.0f, 1.0f, 1.0f };   // of a solid one: the colour its shader gets, for its glow
      std::array<float, 4> tintOf {};                         // the colour of the call that it came with, if
      bool tinted = false;
      bool sky = false;       // stands in the 3D skybox,
      bool painted = false;   // which the game does not light
      uint64_t pose = 0ull;   // hash of the last bones
      uint32_t call = 0u;     // the last one
      uint32_t unseen = 0u;   // frames since
      Vector3 at, step;       // where it is, and how far it went since the last call
      float maxDepth = 1.0f;  // below 1: the gun or the cockpit,
      float camera[19] = {};  // seen by this camera
      std::shared_ptr<const NativeModelCall> own;   // of a listed prop in the 3D skybox, which the engine draws without a call
      Com<ID3D11ShaderResourceView> screenMask;     // of a Titan's windscreen: see NativeMaterial
    };
    std::map<std::tuple<uint64_t, uint32_t, const void*, uint32_t, const void*, const void*>, Object> objects;   // entity, its number, header, skin, vertices, shader
    using Entry = decltype(objects)::value_type;
    // The ones without an entity that nearestEffect may choose from, by kind: of 1800 known ones it looked at all, for each
    // effect of a frame (2026-12-29: 5% of the thread).
    std::unordered_map<uint64_t, std::vector<Entry*>> recent;
    static uint64_t kindOf(const void* header, uint32_t skin, const void* vb, const void* ps) {
      const uint64_t of[] = { uint64_t(header), skin, uint64_t(vb), uint64_t(ps) };
      return XXH3_64bits(of, sizeof(of));
    }
    void noteRecent(Entry& o) {
      const auto& [entity, number, header, skin, vb, ps] = o.first;
      if (entity == 0ull && header != nullptr && o.second.unseen <= 2u) recent[kindOf(header, skin, vb, ps)].push_back(&o);
    }
    std::vector<Object*> seen;   // this frame's
    uint32_t effects = 0u;       // how many numbers were given to models without an entity
    uint32_t groupSkipped = 0u, groupKept = 0u, groupLost = 0u;   // draws of groups: not needed; of a mesh that needs its draw; with a copy not found
    std::string lostWhat;   // one such copy
    struct Sky { SkyModel model; uint64_t key = 0ull; uint32_t order = 0u, pass = 0u; bool listed = false; };
    std::map<uint64_t, Sky> skyParts;   // by residentKey: what of the 3D skybox lights the rays that never reach it, also while out of view
    std::vector<SkyModel> sky;       // the same for the render thread, in the order it is drawn,
    uint64_t skyKey = 0ull;          // hash of it
    bool skyChanged = false;         // the render thread does not have it yet
  };
  static NativeMeshEntry nativeModelMesh(const NativeModelCall& c, const ID3D11Buffer* vb);
  static NativeModelFeed& nativeModelFeed() {
    static livestate::LiveStaticBlock<NativeModelFeed> s_feed;
    return s_feed.get();
  }

  static bool drawsCockpitScreen(const D3D11CommonShader* psc);

  // Which one this is of the models that have no entity: the one of the same mesh that was last seen nearest to where this
  // one is, had it gone on as it went. A new number if none was near.
  // ponytail: two that cross within a frame may swap; both look the same, so only their motion is wrong for that frame.
  // `taken`: others that were chosen already.
  static std::pair<uint32_t, NativeModelFeed::Object*> nearestEffect(NativeModelFeed& mf, const NativeModelCall& c, const void* vb, const void* ps,
                                                                     const std::vector<std::pair<NativeModelFeed::Object*, uint32_t>>* taken = nullptr) {
    const Vector3 at(c.palette[3], c.palette[7], c.palette[11]);
    std::pair<uint32_t, NativeModelFeed::Object*> best { 0u, nullptr };
    float nearest = 512.0f * 512.0f;
    const auto kind = mf.recent.find(NativeModelFeed::kindOf(c.header, c.skin, vb, ps));
    if (kind == mf.recent.end()) return best;
    for (NativeModelFeed::Entry* const entry : kind->second) {
      auto& o = *entry;
      if (std::get<2>(o.first) != c.header || std::get<3>(o.first) != c.skin || std::get<4>(o.first) != vb || std::get<5>(o.first) != ps) continue;
      if (o.second.unseen == 0u) {   // this frame's
        if (o.second.call == c.number) return { std::get<1>(o.first), &o.second };   // another draw of the same one
        continue;
      }
      if (o.second.unseen > 2u || (taken != nullptr && std::any_of(taken->begin(), taken->end(), [&](const auto& t) { return t.first == &o.second; }))) continue;
      const float d = lengthSqr(o.second.at + o.second.step * float(o.second.unseen) - at);
      if (d < nearest) {
        nearest = d;
        best = { std::get<1>(o.first), &o.second };
      }
    }
    return best;
  }
  static uint32_t effectNumber(NativeModelFeed& mf, const NativeModelCall& c, const void* vb, const void* ps) {
    const uint32_t known = nearestEffect(mf, c, vb, ps).first;
    return known != 0u ? known : ++mf.effects;
  }

  // The colour of a call as the shaders of an energy shield get it: made linear by the engine, the opacity as it is.
  static std::array<float, 4> linearColour(const std::array<float, 4>& c) {
    return { std::pow(std::max(c[0], 0.0f), 2.2f), std::pow(std::max(c[1], 0.0f), 2.2f), std::pow(std::max(c[2], 0.0f), 2.2f), c[3] };
  }

  // True: this copy is drawn in the colour and opacity its call came with, or in that colour made linear. False too when it
  // cannot be read.
  static bool drawnInColour(const D3D11ContextState& st, UINT copy, bool group, const std::array<float, 4>& colour, bool& linear, std::array<float, 4>* actual = nullptr) {
    linear = false;
    float drawn[28];
    Vector3 where;
    if (!drawsInstance(st, drawn, where, copy)) {
      const auto loc = st.ps.shader->GetCommonShader()->FindCBField("CBufModelInstance", "c_modelInst");
      if (!loc)   // a single model whose shaders have no such colour looks the same in any
        return !group && !st.vs.shader->GetCommonShader()->FindCBField("CBufModelInstance", "c_modelInst");
      if (loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT)
        return false;
      // With bones the vertex shader needs no instance, but the pixel shader has it.
      const auto& cb = st.ps.constantBuffers[loc->slot];
      size_t size = 0;
      const uint8_t* bytes = cb.buffer != nullptr ? stagedCbBytes(cb.buffer.ptr(), size) : nullptr;
      if (bytes == nullptr && cb.buffer != nullptr) {
        bytes = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
        size = cb.buffer->Desc()->ByteWidth;
      }
      const size_t offset = size_t(cb.constantOffset) * 16 + loc->offset;
      if (bytes == nullptr || offset + sizeof(drawn) > size)
        return false;
      std::memcpy(drawn, bytes + offset, sizeof(drawn));
    }
    if (actual != nullptr)
      std::copy_n(drawn + 24, 4, actual->begin());
    const auto isDrawn = [&drawn](const std::array<float, 4>& c) {
      for (int i = 0; i < 4; ++i)
        if (!(std::abs(drawn[24 + i] - c[i]) < 1.0f / 512.0f))
          return false;
      return true;
    };
    if (isDrawn(colour))
      return true;
    return linear = isDrawn(linearColour(colour));
  }

  // The same for a see-through object, which keeps what it needs of the colour. One with two glowing textures goes by the draw
  // alone: a script changes its opacity after the call, as for the weak points of a stalker, shown only while aimed at.
  template<typename Object>
  static bool takesColour(const D3D11ContextState& st, UINT copy, bool group, const std::array<float, 4>& colour, bool twoTexture, Object& o) {
    if (!twoTexture)
      return drawnInColour(st, copy, group, colour, o.linear);
    o.tint = { 0.0f, 0.0f, 0.0f, -1.0f };
    const bool same = drawnInColour(st, copy, group, colour, o.linear, &o.tint);
    if (o.tint[3] >= 0.0f)
      return true;
    o.tint = colour;   // it has none, or it could not be read
    return same;
  }

  // Whether what this draws in the 3D skybox is painted, not lit. False: the skybox's place in the level is not known yet.
  static bool nativeSkyKind(const D3D11ContextState& st, bool& painted) {
    painted = drawsPainted(st);
    return g_engineSkyMainAnchorValid != 0u;
  }

  // True: a listed prop of the 3D skybox, such as the dome, that the scene gets from the engine's list. nativePropsSubmit
  // only places those of the world itself.
  static bool nativeSkyPropNote(const D3D11ContextState& st, const NativeFeed& nf, const NativeFeed::Part& part, const Matrix4& place) {
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    float origin[3];
    bool painted = false;
    if (psc == nullptr || !psc->HasColorOutput() || psc->WritesCoverageMask() || st.rs.viewports[0].MaxDepth < 0.99f
        || !psPerCameraFloats(st, "c_cameraOrigin", origin, 3) || !isSkyCamera(origin) || !nativeSkyKind(st, painted))
      return false;
    const int i = nf.find(part.model, place);
    if (i < 0 || nf.props[size_t(i)].ship >= 0)
      return false;
    const NativeFeed::Prop& p = nf.props[size_t(i)];
    NativeModelFeed& mf = nativeModelFeed();
    std::lock_guard<std::mutex> lk(nativeModelCalls().mu);
    auto* const vb = static_cast<ID3D11Buffer*>(st.ia.vertexBuffers[0].buffer.ptr());
    auto* const ps = static_cast<ID3D11PixelShader*>(st.ps.shader.ptr());
    NativeModelFeed::Object& o = mf.objects[{ 0ull, uint32_t(i), nullptr, uint32_t(p.skin), vb, ps }];
    if (!std::exchange(o.tried, true)) {
      o.ps = ps;
      o.vs = static_cast<ID3D11VertexShader*>(st.vs.shader.ptr());
      o.mesh = nativePropMesh(nf, part, p.skin);
      const auto material = nativeMeshMaterial(o.mesh, o.ps, o.vs);
      o.seeThrough = material != nullptr && material->blended();
      o.usable = material != nullptr;
      const uint64_t owner[3] = { 0x534B59ull, uint64_t(i), p.skin };
      o.owner = XXH64(owner, sizeof(owner), 0ull);
      auto call = std::make_shared<NativeModelCall>();
      for (int row = 0; row < 3; ++row)
        for (int c = 0; c < 4; ++c) call->palette.push_back(p.m[size_t(c)][row]);
      o.own = std::move(call);
      Logger::warn(str::format("[NativeModel] prop of the 3D skybox: ", static_cast<const char*>(nf.src[i].model) + 4, o.usable ? "" : " keeps its draws"));
    }
    if (!o.usable)
      return false;
    o.pose = o.unseen > 1u ? 0ull : o.pose;
    o.unseen = 0u;
    o.sky = true;
    o.painted = painted;
    mf.seen.push_back(&o);
    return true;
  }

  // What the draws of a call put in the scene when they last ran. While the call stays the same (NativeModelCall::key) they
  // would do so again, and the engine need not make them: most of its work for a model is binding and drawing it.
  struct ModelMemo {
    std::vector<NativeModelFeed::Object*> objects;
    std::vector<std::pair<const void*, const void*>> looks;   // vertices and pixel shader of each
    uint32_t ran = 0u, used = 0u;   // NativeFeed::pass
    bool pure = false;              // every one of its draws was one the scene does not need
    bool tinted = false;            // it glows in a colour that its draws brought: see tint
    std::array<float, 4> colour {}; // the call's, then
    bool listed = false;            // and one at least was of a prop that the scene has from the engine's list
    // How many frames that holds. One that shows nothing, such as for the game's own grid of lights, may start to: soon seen.
    uint32_t lasts() const { return !pure ? 0u : listed || !objects.empty() ? 16u : 4u; }
  };
  struct ModelRun {                 // the call whose draws are coming now. Only the thread that draws
    std::unordered_map<uint64_t, ModelMemo> memos;
    std::vector<ModelMemo*> mine;   // one per model of the call, none while no call runs
    uint32_t call = 0u;
    D3D11Rtx* rtx = nullptr;                    // of the context that draws, once it has,
    const D3D11ContextState* state = nullptr;   // and that context's
    uint32_t calls = 0u, placed = 0u, skipped = 0u, depth = 0u, fresh = 0u, due = 0u, impure = 0u, empty = 0u;   // for the log
    std::map<std::string, uint32_t> why;        // the draws that are needed. For the log
    void spoil(const char* reason) {
      if (mine.empty()) return;
      ++why[reason];
      for (ModelMemo* m : mine) m->pure = false;
    }
    // The draw brought the colour of o's glow. If it changes while the call's does not, only the draws know it.
    void tint(size_t k, NativeModelFeed::Object& o, const std::array<float, 4>& colour, const std::array<float, 4>& drawn, bool read) {
      if (k >= mine.size()) return;
      ModelMemo& m = *mine[k];
      if (!read) spoil("glow not readable");
      else if (o.tinted && o.tintOf == colour && o.tint != drawn) spoil("glow changes by itself");
      m.tinted = true;
      m.colour = colour;
      o.tinted = read;
      o.tintOf = colour;
    }
    void put(size_t k, NativeModelFeed::Object* o, const void* vb, const void* ps) {
      if (k >= mine.size()) return;
      ModelMemo& m = *mine[k];
      const std::pair<const void*, const void*> look { vb, ps };
      if (std::find(m.objects.begin(), m.objects.end(), o) == m.objects.end()) m.objects.push_back(o);
      if (std::find(m.looks.begin(), m.looks.end(), look) == m.looks.end()) m.looks.push_back(look);
    }
  };
  static ModelRun& modelRun() {
    static ModelRun s_run;
    return s_run;
  }

  static void modelNeedsDraws() {
    const D3D11ContextState* const st = modelRun().state;
    const auto* const ps = st != nullptr ? st->ps.shader.ptr() : nullptr;
    if (modelRun().mine.empty())
      return;
    std::string into;
    if (st != nullptr && st->om.renderTargetViews[0] != nullptr && st->om.renderTargetViews[0]->GetImageView() != nullptr) {
      const auto& target = st->om.renderTargetViews[0]->GetImageView()->imageInfo();
      into = str::format(" into ", target.extent.width, "x", target.extent.height, "/", uint32_t(target.format));
    }
    modelRun().spoil(str::format("not known: ps ", ps != nullptr ? ps->GetCommonShader()->GetName().substr(0, 11) : std::string("none"), into).c_str());
  }
  static void setDrawState(D3D11Rtx* rtx, const D3D11ContextState& st) {
    modelRun().rtx = rtx;
    modelRun().state = &st;
  }
  static bool sceneNeedsNoDraws() {
    return NativePropOptions::skipKnownModels() && NativePropOptions::nativeStaticProps() && !nativeFeed().props.empty() && !nativeWorldFeed().records.empty();
  }
  static void noteGameTime(const D3D11ContextState& st) {
    cameraFloats(st, "c_gameTime", &nativeWorldFeed().gameTime, 1);
  }
  static void modelIsListed() {
    for (ModelMemo* m : modelRun().mine) m->listed = true;
  }

  static bool nativeModelNote(const D3D11ContextState& st, const std::vector<Matrix4>* places, const NativeFeed::Part* part, bool bones) {
    const uint32_t call = studiocall::current();
    if (call == 0u || !NativePropOptions::nativeStaticProps() || nativeFeed().props.empty()   // without a level nothing is submitted
        || st.vs.shader == nullptr || st.ps.shader == nullptr || st.om.renderTargetViews[0] == nullptr)
      return false;
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    if (psc == nullptr || !psc->HasColorOutput())
      return false;
    // Covers samples by a mask, such as the one triangle of dev/empty_model. The scene hides what comes of it
    // (sourcePsWritesCoverageMask), so there is nothing to put there.
    if (psc->WritesCoverageMask() && !isDitherFadeShading(psc))
      return true;
    const bool seeThrough = st.om.cbState != nullptr && st.om.cbState->Desc()->RenderTarget[0].BlendEnable;
    NativeModelFeed& mf = nativeModelFeed();
    const float maxDepth = st.rs.viewports[0].MaxDepth;
    float camera[19] = {};   // the gun and the cockpit, in the front of the depth range, have cameras of their own
    bool sky = false, painted = false;
    if (maxDepth < 0.99f) {
      const auto at = ownFovCamera(st.vs.shader.ptr(), maxDepth);
      if (!at)
        return false;
      const auto& cb = st.vs.constantBuffers[at->slot];
      size_t size = 0;
      const uint8_t* bytes = cb.buffer != nullptr ? stagedCbBytes(cb.buffer.ptr(), size) : nullptr;
      if (bytes == nullptr && cb.buffer != nullptr) {
        bytes = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
        size = cb.buffer->Desc()->ByteWidth;
      }
      const size_t offset = size_t(cb.constantOffset) * 16 + at->offset;
      if (bytes == nullptr || offset + sizeof(camera) > size)
        return false;
      std::memcpy(camera, bytes + offset, sizeof(camera));
    } else {
      float origin[3];
      if (!psPerCameraFloats(st, "c_cameraOrigin", origin, 3))
        return false;
      sky = isSkyCamera(origin);
      if (sky) {
        if (!nativeSkyKind(st, painted))
          return false;
        part = nullptr;   // the listed props are those of the world itself
      }
    }
    auto* const vb = static_cast<ID3D11Buffer*>(st.ia.vertexBuffers[0].buffer.ptr());
    auto* const ps = static_cast<ID3D11PixelShader*>(st.ps.shader.ptr());
    auto* const vs = static_cast<ID3D11VertexShader*>(st.vs.shader.ptr());
    NativeModelCalls& mc = nativeModelCalls();
    std::lock_guard<std::mutex> lk(mc.mu);
    const NativeModelCall& first = mc.ring[call % mc.ring.size()];
    if (first.number != call)
      return false;
    const bool twoTexture = drawsTwoTexture(psc, seeThrough);
    const bool tinted = !seeThrough && psc->ReadsCBField("CBufModelInstance", "c_modelInst") && psc->FindResourceSlot("emissiveTexture") != UINT32_MAX;
    const auto objectOf = [&](const NativeModelCall& c) -> NativeModelFeed::Object& {
      const uint32_t number = c.entity != 0ull ? c.entityNumber : effectNumber(mf, c, vb, ps);
      const auto [entry, isNew] = mf.objects.try_emplace({ c.entity, number, c.header, c.skin, vb, ps });
      if (isNew) mf.noteRecent(*entry);
      NativeModelFeed::Object& o = entry->second;
      if (o.call != c.number) {
        const Vector3 at(c.palette[3], c.palette[7], c.palette[11]);
        o.step = o.tried ? (at - o.at) / float(std::max(o.unseen, 1u)) : Vector3();
        o.at = at;
        o.pose = o.unseen > 1u ? 0ull : o.pose;   // away for a frame: its draw may have changed what the scene has of it since
      }
      if (!o.tried) o.mesh = nativeModelMesh(c, vb);
      if (twoTexture && o.mesh.mesh != nullptr) twoTextureNote(st, o.mesh.material);
      if (!o.tried) {
        o.tried = true;
        o.ps = ps;
        o.vs = vs;
        const auto material = nativeMeshMaterial(o.mesh, ps, vs);
        o.seeThrough = material != nullptr && material->blended();
        o.usable = material != nullptr;
        const uint64_t owner[4] = { c.entity, number, reinterpret_cast<uint64_t>(c.header), c.skin };
        o.owner = XXH64(owner, sizeof(owner), 0ull);
        if (!o.usable) {
          static std::set<std::pair<const void*, uint32_t>> s_said;   // nativeModelCalls().mu is held
          // Of a group, several models can stand in one place, and this one's mesh be another's.
          if ((o.mesh.mesh != nullptr || first.group == 0u) && s_said.insert({ c.header, c.skin }).second)
            Logger::warn(str::format("[NativeModel] not in the scene: ", reinterpret_cast<const char*>(c.header) + 16, nativeMeshWhy(o.mesh),
              " a listed prop's=", nativeFeed().parts.count(vb), " drawn: bytes=", vb != nullptr ? static_cast<D3D11Buffer*>(vb)->Desc()->ByteWidth : 0u, " stride=", st.ia.vertexBuffers[0].stride,
              " usage=", vb != nullptr ? uint32_t(static_cast<D3D11Buffer*>(vb)->Desc()->Usage) : 0u, " levels=", *reinterpret_cast<const int32_t*>(c.meshes), "..", *reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(c.meshes) + 4),
              " ps=", psc->GetName().substr(0, 11), " blend drawn=", seeThrough));
        }
      }
      o.call = c.number;
      o.unseen = 0u;
      o.sky = sky;
      o.painted = painted;
      return o;
    };
    if (first.group == 0u) {
      if (places != nullptr && places->size() != 1u)
        return false;
      NativeModelFeed::Object& o = objectOf(first);
      if (!o.usable || o.seeThrough != seeThrough || (seeThrough && !takesColour(st, 0u, false, first.colour, twoTexture, o)))
        return false;
      if (seeThrough) psPerCameraFloats(st, "c_gameTime", &nativeWorldFeed().gameTime, 1);   // shields and flames move by it
      bool unused;
      if (tinted) {
        std::array<float, 4> drawn { 0.0f, 0.0f, 0.0f, -1.0f };
        drawnInColour(st, 0u, false, first.colour, unused, &drawn);
        modelRun().tint(0u, o, first.colour, drawn, drawn[3] >= 0.0f);
        if (drawn[3] >= 0.0f) o.tint = drawn;
      }
      o.maxDepth = maxDepth;
      std::copy_n(camera, 19, o.camera);
      // A Titan's windscreen is drawn solid: the mask that makes it clear is the engine's, not its material's.
      if (drawsCockpitScreen(psc))
        o.screenMask = static_cast<ID3D11ShaderResourceView*>(st.ps.shaderResources.views[psc->FindResourceSlot("CockpitScreenMaskTexture")].ptr());
      mf.seen.push_back(&o);
      if (maxDepth < 0.99f || twoTexture || o.screenMask != nullptr)   // these take more from the draw
        modelRun().spoil(maxDepth < 0.99f ? "in front" : twoTexture ? "two textures" : "windscreen");
      else modelRun().put(0u, &o, vb, ps);
      return true;
    }
    if (places == nullptr || maxDepth < 0.99f)
      return false;
    // Every copy in the draw has to be one of the group at that very place, or a listed prop that is in the scene.
    const NativeFeed& nf = nativeFeed();
    std::vector<NativeModelFeed::Object*> mine(places->size(), nullptr);
    for (uint32_t k = 0; k < first.group; ++k) {
      const NativeModelCall& c = mc.ring[(call + k) % mc.ring.size()];
      if (c.number != call + k)
        return false;
      const Vector3 at(c.palette[3], c.palette[7], c.palette[11]);
      for (size_t i = 0; i < mine.size(); ++i) {
        if (mine[i] != nullptr || lengthSqr((*places)[i][3].xyz() - at) > 0.05f * 0.05f)
          continue;
        if (part != nullptr && nf.find(part->model, (*places)[i]) >= 0)
          continue;
        // Two copies of one name in different places cannot both be shown.
        const auto known = mf.objects.find({ c.entity, c.entityNumber, c.header, c.skin, vb, ps });
        const NativeModelCall* const before = known != mf.objects.end() && known->second.unseen == 0u ? &mc.ring[known->second.call % mc.ring.size()] : nullptr;
        const bool twice = before != nullptr && before->number == known->second.call && before->number != c.number
          && (std::find(mine.begin(), mine.end(), &known->second) != mine.end()
              || (std::find(mf.seen.begin(), mf.seen.end(), &known->second) != mf.seen.end() && lengthSqr(Vector3(before->palette[3], before->palette[7], before->palette[11]) - at) > 0.05f * 0.05f));
        NativeModelFeed::Object& o = objectOf(c);
        if (o.mesh.mesh == nullptr)   // another model of the group, at the same place
          continue;
        if (!o.usable || (o.mesh.mesh->skinned() && !bones) || twice || o.seeThrough != seeThrough
            || (seeThrough && !takesColour(st, s_drawStartInstance + UINT(i), true, c.colour, twoTexture, o))) {
          ++mf.groupKept;
          return false;
        }
        bool unused;
        if (tinted) {
          std::array<float, 4> drawn { 0.0f, 0.0f, 0.0f, -1.0f };
          drawnInColour(st, s_drawStartInstance + UINT(i), true, c.colour, unused, &drawn);
          modelRun().tint(k, o, c.colour, drawn, drawn[3] >= 0.0f);
          if (drawn[3] >= 0.0f) o.tint = drawn;
        }
        mine[i] = &o;
        break;
      }
    }
    for (size_t i = 0; i < mine.size(); ++i) {
      if (mine[i] != nullptr)
        continue;
      const int prop = part != nullptr ? nf.find(part->model, (*places)[i]) : -1;
      if (prop < 0 || !nf.inScene(prop, *part, seeThrough)) {
        ++mf.groupLost;
        // Which calls the copies of this draw really came from: how far each is from the call the draw says it is of.
        static std::chrono::steady_clock::time_point s_lostLogged;
        if (std::chrono::steady_clock::now() - s_lostLogged > std::chrono::seconds(1)) {
          s_lostLogged = std::chrono::steady_clock::now();
          std::string from;
          for (size_t copy = 0; copy < mine.size() && copy < 16u; ++copy) {
            from += str::format(" ", copy, ":");
            size_t found = 0;
            for (const NativeModelCall& c : mc.ring) {
              if (c.number == 0u || found >= 4u) continue;
              for (size_t b = 0; b + 12u <= c.palette.size(); b += 12u) {
                if (lengthSqr((*places)[copy][3].xyz() - Vector3(c.palette[b + 3u], c.palette[b + 7u], c.palette[b + 11u])) > 0.05f * 0.05f)
                  continue;
                from += str::format(found++ != 0u ? "," : "", int32_t(c.number) - int32_t(call), "/bone", b / 12u, "of", c.palette.size() / 12u,
                  c.header == first.header ? "" : "(other model)");
                break;
              }
            }
            from += found == 0u ? "none" : "";
          }
          Logger::warn(str::format("[NativeMerge] call=", call, " group=", first.group, " newest=", mc.next, " copies=", mine.size(), " from calls", from));
        }
        if (mf.lostWhat.empty()) {
          const Vector3 at = (*places)[i][3].xyz();
          float nearest = FLT_MAX;
          for (uint32_t k = 0; k < first.group; ++k) {
            const std::vector<float>& p = mc.ring[(call + k) % mc.ring.size()].palette;
            nearest = std::min(nearest, length(Vector3(p[3], p[7], p[11]) - at));
          }
          mf.lostWhat = str::format(" e.g. copy ", i, " of ", mine.size(), " at ", at, ", the nearest of a group of ", first.group, " (", reinterpret_cast<const char*>(first.header) + 16, ") is ", nearest, " away, listed=", part != nullptr);
        }
        return false;
      }
    }
    for (NativeModelFeed::Object* const o : mine) {
      if (o == nullptr) {
        modelIsListed();
        continue;
      }
      o->maxDepth = 1.0f;
      mf.seen.push_back(o);
      modelRun().put(o->call - call, o, vb, ps);
    }
    if (twoTexture) modelRun().spoil("two textures");
    ++mf.groupSkipped;
    if (seeThrough) psPerCameraFloats(st, "c_gameTime", &nativeWorldFeed().gameTime, 1);
    return true;
  }

  // The moving parts of the level that the engine's record of this number is of, where that call put them.
  static void placeParts(uint32_t call) {
    ModelRun& run = modelRun();
    float origin[3];
    if (call < NativePartNotes::kFirst || run.state == nullptr || !NativePropOptions::nativeStaticProps()
        || !cameraFloats(*run.state, "c_cameraOrigin", origin, 3) || isSkyCamera(origin))
      return;
    bool any = false;
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> feed(nf.mu);
    nf.begin(D3D11Rtx::gameFrame());
    {
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      const NativePartNotes::Call& c = notes.calls[(call - NativePartNotes::kFirst) % notes.calls.size()];
      if (c.number != call)
        return;
      NativeWorldFeed& wf = nativeWorldFeed();
      for (const auto& [name, at] : c.places)
        for (NativeWorldPart& part : wf.parts) {
          if (part.model != name.first || part.entity != name.second || (part.seen && part.at == at)) continue;
          part.at = at;
          if (!std::exchange(part.seen, true)) wf.partsSeen.push_back(&part);
          ++wf.partPlaced;
          any = true;
        }
    }
    if (any) {   // for the first record of the call: the others find it placed
      nativeNoteView(nf, *run.state);
      run.rtx->beginScene();
    }
  }

  // True: all models of this call are in the scene without their draws.
  static const char* placeCalls(uint32_t call, uint32_t count);
  static bool modelsKnown(uint32_t call, uint32_t pass) {
    ModelRun& run = modelRun();
    NativeModelFeed& mf = nativeModelFeed();
    NativeModelCalls& mc = nativeModelCalls();
    std::lock_guard<std::mutex> lk(mc.mu);
    const NativeModelCall& first = mc.ring[call % mc.ring.size()];
    run.mine.clear();
    run.call = call;
    if (first.number != call)
      return false;
    ++run.calls;
    const uint32_t count = std::max(first.group, 1u);
    bool known = true;
    static std::vector<std::pair<NativeModelFeed::Object*, uint32_t>> s_here;   // the objects of these models, each with its call
    s_here.clear();
    for (uint32_t k = 0; k < count; ++k) {
      const NativeModelCall& c = mc.ring[(call + k) % mc.ring.size()];
      if (c.number != call + k) {
        run.mine.clear();
        return false;
      }
      // All of a kind that have no entity share one: what they look like. Which object each is is found again (nearestEffect).
      ModelMemo& m = run.memos[c.key];
      uint32_t& reason = m.ran == 0u ? run.fresh : !m.pure ? run.impure : m.objects.empty() ? run.empty : run.due;
      // One that ran in this very frame runs again: the frame's views may differ in what they show of it.
      if (known && (pass - m.ran >= m.lasts() || (m.tinted && m.colour != c.colour) || pass == m.ran)) {
        ++reason;
        known = false;
      }
      if (known && c.entity != 0ull) {
        for (NativeModelFeed::Object* const o : m.objects) s_here.push_back({ o, call + k });
      } else if (known) {
        for (const auto& [vb, ps] : m.looks) {
          NativeModelFeed::Object* const o = nearestEffect(mf, c, vb, ps, &s_here).second;
          if (o == nullptr) {
            ++run.fresh;
            known = false;
            break;
          }
          s_here.push_back({ o, call + k });
        }
      }
      m.used = pass;
      run.mine.push_back(&m);
    }
    if (!known) {
      for (uint32_t k = 0; k < count; ++k) {
        ModelMemo& m = *run.mine[k];
        if (m.ran == pass) continue;
        m.ran = pass;
        m.objects.clear();
        m.looks.clear();
        m.listed = m.tinted = false;
        m.pure = true;
      }
      if (const char* const why = placeCalls(call, count)) {
        ++run.why[str::format("call: ", why)];
        return false;
      }
      run.mine.clear();
      ++run.placed;
      return true;
    }
    for (const auto& [o, number] : s_here) {
      const NativeModelCall& c = mc.ring[number % mc.ring.size()];
      const Vector3 at(c.palette[3], c.palette[7], c.palette[11]);
      if (o->call != number) {
        o->step = (at - o->at) / float(std::max(o->unseen, 1u));
        o->at = at;
        o->pose = o->unseen > 1u ? 0ull : o->pose;
        o->call = number;
      }
      o->unseen = 0u;
      mf.seen.push_back(o);
    }
    run.mine.clear();
    ++run.skipped;
    return true;
  }

  // Around the engine's worker for a record, on the thread that draws. True: it need not run.
  static bool enterModel() {
    ModelRun& run = modelRun();
    run.mine.clear();
    const uint32_t call = studiocall::t_replaying;
    // Of what is drawn for its depth alone, the scene uses nothing (classifyDraw).
    if (run.state != nullptr && NativePropOptions::skipKnownModels()
        && std::none_of(run.state->om.renderTargetViews.begin(), run.state->om.renderTargetViews.end(), [](const auto& rtv) { return rtv != nullptr; })) {
      ++run.depth;
      return true;
    }
    if (call == 0u || !NativePropOptions::skipKnownModels() || !NativePropOptions::nativeStaticProps())
      return false;
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    nf.begin(D3D11Rtx::gameFrame());
    if (nf.props.empty() || !modelsKnown(call, nf.pass))
      return false;
    if (run.state != nullptr) {
      nativeNoteView(nf, *run.state);
      run.rtx->beginScene();
    }
    return true;
  }
  // The meshes a call draws, from the model itself: of each body part the model its body says, at the call's level.
  static void nativeCallMeshes(const NativeModelCall& c, std::vector<NativeMeshEntry>& out) {
    const auto num = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const int32_t*>(p + offset); };
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    const uint8_t* const h = c.header;
    const auto* const skins = reinterpret_cast<const int16_t*>(h + num(h, 232)) + size_t(c.skin) * size_t(num(h, 224));
    const auto* const materials = reinterpret_cast<void* const*>(at(c.meshes, 40));
    const int level = std::clamp(int(c.level), num(c.meshes, 0), num(c.meshes, 4) - 1);
    const uint8_t* const table = at(at(c.meshes, 8), size_t(level) * 16u);
    out.clear();
    for (int part = 0; part < num(h, 236); ++part) {
      const uint8_t* const body = h + num(h, 240) + part * 16;
      if (num(body, 4) <= 0) continue;
      const uint8_t* const model = body + num(body, 12) + (int(c.body) / std::max(num(body, 8), 1)) % num(body, 4) * 148;
      for (int k = 0; k < num(model, 72); ++k) {
        const uint8_t* const mesh = model + num(model, 76) + k * 116;
        const uint8_t* const data = table + num(mesh, 32) * 16;
        for (int n = 0; n < num(data, 0); ++n) {
          const auto* const rec = reinterpret_cast<const NativeMeshRec*>(at(data, 8) + n * 88);
          if (rec->vb != nullptr) out.push_back({ materials[skins[num(mesh, 0)]], nullptr, rec, nullptr });
        }
      }
    }
  }

  static void leaveModel() {
    modelRun().mine.clear();
  }

  // A value of the camera whose view is being drawn. The engine binds its constants once per view, so they are there before
  // the first draw of it, when the bound shader may still be of something else: hence the place, kept from one that names it.
  static bool cameraFloats(const D3D11ContextState& st, const char* field, float* v, size_t count) {
    static std::unordered_map<std::string, D3D11CommonShader::CBFieldLoc> s_at;   // the thread that draws only
    static const void* s_buffer = nullptr;
    if (st.ps.shader != nullptr) {
      if (const auto loc = st.ps.shader->GetCommonShader()->FindCBField("CBufCommonPerCamera", field);
          loc && loc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
        s_at[field] = *loc;
        s_buffer = st.ps.constantBuffers[loc->slot].buffer.ptr();
      }
    }
    const auto at = s_at.find(field);
    if (at == s_at.end()) return false;
    const auto& cb = st.ps.constantBuffers[at->second.slot];
    if (cb.buffer == nullptr || cb.buffer.ptr() != s_buffer) return false;
    size_t size = 0;
    const uint8_t* bytes = stagedCbBytes(cb.buffer.ptr(), size);
    if (bytes == nullptr) {
      bytes = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
      size = cb.buffer->Desc()->ByteWidth;
    }
    const size_t offset = size_t(cb.constantOffset) * 16 + at->second.offset;
    if (bytes == nullptr || offset + count * sizeof(float) > size) return false;
    std::memcpy(v, bytes + offset, count * sizeof(float));
    return std::all_of(v, v + count, [](float f) { return std::isfinite(f); });
  }

  // Puts the models of a call in the scene from the call itself: its meshes, materials and colour, and the camera of the view.
  // Null when all are, so the engine need not draw it. Otherwise why not, and nothing has been put there.
  // Checked against the draws in sp_tday 2026-12-29: the same meshes, detail level, depth range and sky for each of 60,000 calls.
  static const char* placeCalls(uint32_t call, uint32_t count) {
    struct Wanted { uint32_t k; NativeMeshEntry mesh; ID3D11PixelShader* ps; bool seeThrough, painted; float camera[19]; };
    static std::vector<Wanted> s_wanted;
    static std::vector<NativeMeshEntry> s_meshes;
    s_wanted.clear();
    ModelRun& run = modelRun();
    NativeModelFeed& mf = nativeModelFeed();
    const NativeFeed& nf = nativeFeed();
    NativeModelCalls& mc = nativeModelCalls();
    const D3D11ContextState* const st = run.state;
    float origin[3];
    if (st == nullptr || !cameraFloats(*st, "c_cameraOrigin", origin, 3)) return "no camera";
    const float maxDepth = st->rs.viewports[0].MaxDepth;
    const bool front = maxDepth < 0.99f, sky = !front && isSkyCamera(origin);
    if (sky && g_engineSkyMainAnchorValid == 0u) return "place of the sky not known";
    for (uint32_t k = 0; k < count; ++k) {
      const NativeModelCall& c = mc.ring[(call + k) % mc.ring.size()];
      const uint32_t kind = uint32_t(c.over[2]);   // 0: its own materials, 3: for its depth
      if (kind == 3u) continue;
      if (kind != 0u || c.over[0] != 0ull || c.over[1] != 0ull) return "other materials";
      nativeCallMeshes(c, s_meshes);
      Matrix4 place;
      place[3] = Vector4(c.palette[3], c.palette[7], c.palette[11], 1.0f);
      for (const NativeMeshEntry& e : s_meshes) {
        const auto material = nativeMeshMaterial(e, nullptr, nullptr, true);
        if (material == nullptr) return "old material";
        const bool seeThrough = material->blended();
        // An entity's solid and see-through calls give the same objects. Of what has none the second would be another object.
        if (c.entity == 0ull && (c.flags & (seeThrough ? 2u : 1u)) == 0u) continue;
        ID3D11PixelShader* const ps = material->pixelShaders[2 * material->pixelVariant()];
        if (ps == nullptr) return "no shader";
        const D3D11CommonShader* const psc = static_cast<D3D11PixelShader*>(ps)->GetCommonShader();
        if (psc == nullptr || !psc->HasColorOutput() || (psc->WritesCoverageMask() && !isDitherFadeShading(psc))) continue;   // as in nativeModelNote
        if (front && (drawsCockpitScreen(psc) || (seeThrough && psc->FindResourceSlot("uvDistortion2Texture") != UINT32_MAX)))
          return "windscreen or held shield";   // the first needs a mask that is bound for its draw, the second noteHeldShield
        const auto part = nf.parts.find(static_cast<ID3D11Buffer*>(e.mesh->vb));
        const int prop = part != nf.parts.end() ? nf.find(part->second.model, place) : -1;
        if (prop >= 0) {
          if (sky || !nf.inScene(prop, part->second, seeThrough)) return "listed prop";
          run.mine[k]->listed = true;
          continue;
        }
        Wanted w { k, e, ps, seeThrough, false, {} };
        auto* const vs = static_cast<D3D11VertexShader*>(material->vertexShaders[material->pixelVariant() == 2 ? 20 : 28]);
        if (sky) {
          w.painted = vs != nullptr && !vs->GetCommonShader()->WritesNonSystemColor() && psc->FindResourceSlot("s_globalLights") == UINT32_MAX && !e.mesh->normals();   // drawsPainted
        } else if (front) {
          const auto at = ownFovCamera(vs, maxDepth);
          if (!at || !cameraFloats(*st, "c_cameraOrigin", w.camera, 19)) return "in front, no camera";
        }
        s_wanted.push_back(w);
      }
    }
    if (std::any_of(s_wanted.begin(), s_wanted.end(), [](const Wanted& w) { return w.painted; }))
      captureSkyFog(*st);   // as noteSkyFog does for a draw
    for (const Wanted& w : s_wanted) {
      const NativeModelCall& c = mc.ring[(call + w.k) % mc.ring.size()];
      auto* const vb = static_cast<ID3D11Buffer*>(w.mesh.mesh->vb);
      const Vector3 at(c.palette[3], c.palette[7], c.palette[11]);
      uint64_t entity = c.entity;
      if (entity != 0ull) {   // two copies of one name in different places are two objects
        const auto known = mf.objects.find({ entity, c.entityNumber, c.header, c.skin, vb, w.ps });
        if (known != mf.objects.end() && known->second.unseen == 0u && known->second.call != c.number && lengthSqr(known->second.at - at) > 0.05f * 0.05f)
          entity = 0ull;
      }
      const uint32_t number = entity != 0ull ? c.entityNumber : effectNumber(mf, c, vb, w.ps);
      const auto [entry, isNew] = mf.objects.try_emplace({ entity, number, c.header, c.skin, vb, w.ps });
      if (isNew) mf.noteRecent(*entry);
      NativeModelFeed::Object& o = entry->second;
      if (o.call != c.number) {
        o.step = o.tried ? (at - o.at) / float(std::max(o.unseen, 1u)) : Vector3();
        o.at = at;
        o.pose = o.unseen > 1u ? 0ull : o.pose;
      }
      if (!std::exchange(o.tried, true)) {
        o.mesh = w.mesh;
        o.usable = true;
        const uint64_t owner[4] = { entity, number, reinterpret_cast<uint64_t>(c.header), c.skin };
        o.owner = XXH64(owner, sizeof(owner), 0ull);
      }
      o.seeThrough = w.seeThrough;
      o.linear = true;
      o.call = c.number;
      o.unseen = 0u;
      o.sky = sky;
      o.painted = w.painted;
      o.maxDepth = maxDepth;
      std::copy_n(w.camera, 19, o.camera);
      mf.seen.push_back(&o);
      run.put(w.k, &o, vb, w.ps);
    }
    if (front)   // its camera moves by itself, so it is placed anew every frame
      for (ModelMemo* const m : run.mine) m->pure = false;
    return nullptr;
  }

  static std::atomic<uint64_t> g_modelWorkers[4];   // the engine's own, by the filter that stands for each: 0 for single models
  static void runSingle(uint64_t renderer, uint8_t* model, uint8_t* settings, uint8_t* bones, uint32_t flags) {
    if (enterModel())
      return;
    reinterpret_cast<decltype(&runSingle)>(g_modelWorkers[0].load(std::memory_order_relaxed))(renderer, model, settings, bones, flags);
    leaveModel();
  }
  template<size_t kWorker>
  static void runGroup(uint64_t renderer, uint8_t* settings, uint32_t count, uint8_t* entries, uint32_t stride, uint32_t flags) {
    if (enterModel())
      return;
    reinterpret_cast<decltype(&runGroup<kWorker>)>(g_modelWorkers[kWorker].load(std::memory_order_relaxed))(renderer, settings, count, entries, stride, flags);
    leaveModel();
  }

  static void filterRecord(bool group, size_t check, uint64_t value) {
    const uint64_t record = studiocall::t_lastRecord;
    if (record == 0u || (record & 7u) != 0u || *reinterpret_cast<const uint64_t*>(record + check) != value)
      return;
    auto* const word = reinterpret_cast<std::atomic<uint64_t>*>(record);
    const uint64_t worker = word->load(std::memory_order_relaxed);
    static const uint64_t s_filters[4] = { reinterpret_cast<uint64_t>(&runSingle), reinterpret_cast<uint64_t>(&runGroup<1>),
                                           reinterpret_cast<uint64_t>(&runGroup<2>), reinterpret_cast<uint64_t>(&runGroup<3>) };
    for (size_t k = group ? 1u : 0u; k < (group ? 4u : 1u); ++k) {
      uint64_t known = g_modelWorkers[k].load(std::memory_order_relaxed);
      if (known == 0u && g_modelWorkers[k].compare_exchange_strong(known, worker)) {
        Logger::info(str::format("[ModelSkip] worker ", k, " is at 0x", std::hex, worker));
        known = worker;
      }
      if (known == worker) {
        word->store(s_filters[k], std::memory_order_release);
        return;
      }
    }
  }

  // The mesh of a model that has these vertices, at any level and in any body.
  static NativeMeshEntry nativeModelMesh(const NativeModelCall& c, const ID3D11Buffer* vb) {
    const auto num = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const int32_t*>(p + offset); };
    const auto at = [](const uint8_t* p, size_t offset) { return *reinterpret_cast<const uint8_t* const*>(p + offset); };
    const uint8_t* const h = c.header;
    const auto* const skins = reinterpret_cast<const int16_t*>(h + num(h, 232)) + size_t(c.skin) * size_t(num(h, 224));
    const uint8_t* const levels = at(c.meshes, 8);
    const auto* const materials = reinterpret_cast<void* const*>(at(c.meshes, 40));
    for (int part = 0; part < num(h, 236); ++part) {
      const uint8_t* const body = h + num(h, 240) + part * 16;
      const uint8_t* model = body + num(body, 12);
      for (int m = 0; m < num(body, 4); ++m, model += 148) {
        for (int k = 0; k < num(model, 72); ++k) {
          const uint8_t* const mesh = model + num(model, 76) + k * 116;
          for (int level = num(c.meshes, 0); level < num(c.meshes, 4); ++level) {
            const uint8_t* const data = at(levels, size_t(level) * 16u) + num(mesh, 32) * 16;
            for (int n = 0; n < num(data, 0); ++n) {
              const auto* const rec = reinterpret_cast<const NativeMeshRec*>(at(data, 8) + n * 88);
              if (rec->vb == vb)
                return NativeMeshEntry { materials[skins[num(mesh, 0)]], nullptr, rec, nullptr };
            }
          }
        }
      }
    }
    return NativeMeshEntry { };
  }
  // True: a listed prop the engine draws by itself, in the scene from its record already.
  static bool nativePropsSkipSingle(const D3D11ContextState& st, uint32_t frame, UINT startIndex, INT baseVertex, UINT startInstance) {
    if (st.vs.shader == nullptr || st.ps.shader == nullptr || st.om.renderTargetViews[0] == nullptr
        || !NativePropOptions::nativeStaticProps())
      return false;
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    if (nativeWorldSkipDraw(st, startIndex, baseVertex)) {
      nativeNoteView(nf, st);
      return true;
    }
    nf.begin(frame);
    if (nativeModelNote(st)) {
      nativeNoteView(nf, st);
      return true;
    }
    const auto part = nf.parts.find(static_cast<ID3D11Buffer*>(st.ia.vertexBuffers[0].buffer.ptr()));
    if (part == nf.parts.end() && studiocall::current() == 0u)
      return false;
    float instance[28];
    Vector3 where;
    if (!drawsInstance(st, instance, where, startInstance))
      return false;
    static std::vector<Matrix4> s_one(1);
    s_one[0][3] = Vector4(where.x, where.y, where.z, 1.0f);
    const NativeFeed::Part* const listed = part != nf.parts.end() ? &part->second : nullptr;
    if ((listed == nullptr || (!nativePropsSkipDraw(nf, *listed, s_one, st) && !nativeSkyPropNote(st, nf, *listed, s_one[0]))) && !nativeModelNote(st, &s_one, listed))
      return false;
    nativeNoteView(nf, st);
    ++nf.nSkipped;
    return true;
  }

  // The marks of shots and explosions: bullet holes, blood, scorch marks. The game cuts them out of the surface they land on
  // and keeps no model of them, so their triangles are read from the draw, once: a mark is an object of the scene like any
  // other from then on, lit by the path tracer, and only its place is looked at again.
  // ponytail: a mark is known by its triangles. One whose triangles change, such as on a body that moves, is a new object
  // in every frame it does; [NativeMark] counts them. Give those a name of their own if they flicker.
  struct NativeMark {
    struct Material : NativeMaterial {
      Com<ID3D11PixelShader> ps;
      Com<ID3D11VertexShader> vs;
      Com<ID3D11Buffer> constantsRef;
      std::array<Com<ID3D11ShaderResourceView>, 32> views;
      std::array<ID3D11ShaderResourceView*, 32> raw {};
      std::array<ID3D11PixelShader*, 32> psList {};
      std::array<ID3D11VertexShader*, 64> vsList {};
      std::array<uint32_t, 6> words {};
    };
    NativeFeed::Record record;
    std::shared_ptr<Material> material;
    Com<ID3D11Buffer> vb, ib;
    std::vector<uint8_t> vertices;   // both only until the record is made
    std::vector<uint32_t> indices;
    uint32_t stride = 0u, positionAt = 0u, normalAt = 0u, colourAt = 0u, uvAt = 0u;
    VkFormat normal = VK_FORMAT_UNDEFINED, colour = VK_FORMAT_UNDEFINED, uv = VK_FORMAT_UNDEFINED;
    std::array<float, 12> at {}, last {};
    uint32_t unseen = 0u;
    bool made = false, usable = false, seen = false, raised = false;
  };
  struct NativeMarkFeed {   // under nativeFeed().mu
    std::map<uint64_t, NativeMark> marks;
    std::vector<std::pair<uint64_t, NativeMark*>> seen;   // this frame's
    uint32_t drawn = 0u, fresh = 0u;                      // since the last log line
    std::map<std::string, uint32_t> left;                 // why others keep their draws
  };
  static NativeMarkFeed& nativeMarkFeed() {
    static livestate::LiveStaticBlock<NativeMarkFeed> s_feed;
    return s_feed.get();
  }
  static bool nativeMarkNote(const D3D11ContextState& st, uint32_t frame, UINT indexCount, UINT startIndex, INT baseVertex) {
    if (st.vs.shader == nullptr || st.ps.shader == nullptr || st.om.renderTargetViews[0] == nullptr || st.om.cbState == nullptr || st.ia.inputLayout == nullptr
        || st.ia.primitiveTopology != D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST || indexCount < 3u || indexCount > 30000u
        || st.rs.viewports[0].MaxDepth < 0.99f || !NativePropOptions::nativeStaticProps())
      return false;
    const auto& blend = st.om.cbState->Desc()->RenderTarget[0];
    const auto& ib = st.ia.indexBuffer;
    if (!blend.BlendEnable || blend.BlendOp != D3D11_BLEND_OP_ADD || blend.SrcBlend != D3D11_BLEND_ONE || blend.DestBlend != D3D11_BLEND_INV_SRC_ALPHA || ib.buffer == nullptr)
      return false;
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    const D3D11CbufferInfo* const info = psc->FindCBuffer("CBufUberStatic");
    if (info == nullptr || info->bindSlot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT || !psc->HasColorOutput() || psc->WritesCoverageMask()
        || psc->FindResourceSlot("albedoTexture") == UINT32_MAX || drawsCockpitScreen(psc))
      return false;
    const auto& vb = st.ia.vertexBuffers[0];
    auto* const constants = st.ps.constantBuffers[info->bindSlot].buffer.ptr();
    if (vb.buffer == nullptr || vb.buffer->Desc()->Usage != D3D11_USAGE_DYNAMIC || constants == nullptr || vb.stride == 0u)   // a model's or the level's own
      return false;

    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    if (nf.props.empty()) return false;   // without a level nothing is submitted
    nf.begin(frame);
    modelNeedsDraws();   // a mark is known by its draw alone
    NativeMarkFeed& mf = nativeMarkFeed();
    const auto leave = [&](const char* why) { ++mf.left[str::format(why, " ps=", psc->GetName().substr(0, 11), " stride=", vb.stride)]; return false; };
    float origin[3], instance[28];
    Vector3 where;
    if (!psPerCameraFloats(st, "c_cameraOrigin", origin, 3) || !drawsInstance(st, instance, where, 0u)) return leave("no place");
    if (isSkyCamera(origin)) return leave("in the 3D skybox");

    const D3D11RtxSemantic* position = nullptr, * normal = nullptr, * colour = nullptr, * uv = nullptr;
    for (const D3D11RtxSemantic& s : st.ia.inputLayout->GetRtxSemantics()) {
      if (s.perInstance) continue;
      if (std::strncmp(s.name, "BLEND", 5) == 0) return leave("has bones");
      const bool first = s.index == 0u && s.inputSlot == 0u;
      if (first && std::strncmp(s.name, "POSITION", 8) == 0) position = &s;
      else if (first && std::strncmp(s.name, "NORMAL", 6) == 0) normal = &s;
      else if (first && std::strncmp(s.name, "COLOR", 5) == 0) colour = &s;
      else if (first && std::strncmp(s.name, "TEXCOORD", 8) == 0) uv = &s;
    }
    if (position == nullptr || uv == nullptr || position->format != VK_FORMAT_R32G32B32_SFLOAT || position->byteOffset + 12u > vb.stride) return leave("vertices not understood");

    const auto bytesOf = [](D3D11Buffer* b) {
      const std::vector<uint8_t>& kept = b->GetImmutableData();
      return kept.size() >= b->Desc()->ByteWidth ? kept.data() : reinterpret_cast<const uint8_t*>(b->GetMappedSlice().mapPtr);
    };
    const uint8_t* const from = bytesOf(vb.buffer.ptr());
    const uint8_t* const numbers = bytesOf(ib.buffer.ptr());
    const size_t size = ib.format == DXGI_FORMAT_R32_UINT ? 4u : 2u, numbersAt = ib.offset + size_t(startIndex) * size;
    if (from == nullptr || numbers == nullptr || numbersAt + size_t(indexCount) * size > ib.buffer->Desc()->ByteWidth) return leave("not readable");
    static std::vector<uint32_t> s_indices;
    s_indices.assign(indexCount, 0u);
    uint32_t least = UINT32_MAX, most = 0u;
    for (UINT i = 0; i < indexCount; ++i) {
      std::memcpy(&s_indices[i], numbers + numbersAt + size_t(i) * size, size);
      least = std::min(least, s_indices[i]);
      most = std::max(most, s_indices[i]);
    }
    const int64_t firstVertex = int64_t(baseVertex) + least;
    const size_t count = size_t(most - least) + 1u, start = vb.offset + size_t(std::max<int64_t>(firstVertex, 0)) * vb.stride;
    if (firstVertex < 0 || count > 65536u || start + count * vb.stride > vb.buffer->Desc()->ByteWidth) return leave("not readable");
    for (uint32_t& i : s_indices) i -= least;
    static std::vector<uint8_t> s_vertices;   // read once: the game's memory may be slow to read
    s_vertices.assign(from + start, from + start + count * vb.stride);

    auto* const ps = static_cast<ID3D11PixelShader*>(st.ps.shader.ptr());
    auto* const vs = static_cast<ID3D11VertexShader*>(st.vs.shader.ptr());
    const uint64_t name[4] = { XXH3_64bits(s_vertices.data(), s_vertices.size()), XXH3_64bits(s_indices.data(), s_indices.size() * 4u),
      reinterpret_cast<uint64_t>(constants), reinterpret_cast<uint64_t>(ps) };
    const uint64_t key = XXH64(name, sizeof(name), 0ull);
    NativeMark& mark = mf.marks[key];
    if (mark.made && !mark.usable) return leave("no record");
    if (mark.material == nullptr) {
      ++mf.fresh;
      mark.vertices = s_vertices;
      mark.indices = s_indices;
      mark.stride = vb.stride;
      mark.positionAt = position->byteOffset;
      if (normal != nullptr) { mark.normalAt = normal->byteOffset; mark.normal = normal->format; }
      if (colour != nullptr) { mark.colourAt = colour->byteOffset; mark.colour = colour->format; }
      mark.uvAt = uv->byteOffset;
      mark.uv = uv->format;
      const auto* const raster = st.rs.state != nullptr ? st.rs.state->Desc() : nullptr;
      mark.raised = raster != nullptr && (raster->DepthBias < 0 || raster->SlopeScaledDepthBias < 0.0f);
      const auto m = mark.material = std::make_shared<NativeMark::Material>();
      m->ps = m->psList[0] = ps;
      m->vs = m->vsList[0] = vs;
      m->constantsRef = static_cast<ID3D11Buffer*>(constants);
      m->words[0] = 0xF0138286u;
      m->words[5] = raster != nullptr && raster->CullMode == D3D11_CULL_BACK ? 0x00040000u : 0u;
      m->name = "mark";
      m->state = m->words.data();
      m->pixelShaders = m->psList.data();
      m->vertexShaders = m->vsList.data();
      m->constants = m->constantsRef.ptr();
      m->pixelDrawn = m->vertexDrawn = 0;
      for (const auto& view : m->raw) m->textures.push_back(&view);
    }
    for (size_t i = 0; i < mark.material->raw.size(); ++i) {   // streaming replaces them
      if (mark.material->raw[i] == st.ps.shaderResources.views[i].ptr()) continue;
      mark.material->views[i] = static_cast<ID3D11ShaderResourceView*>(st.ps.shaderResources.views[i].ptr());
      mark.material->raw[i] = mark.material->views[i].ptr();
    }
    std::copy_n(instance + 24, 4, mark.material->colour.begin());
    std::copy_n(instance, 12, mark.at.begin());
    mark.at[3] = where.x; mark.at[7] = where.y; mark.at[11] = where.z;
    if (!std::exchange(mark.seen, true)) mf.seen.push_back({ key, &mark });
    ++mf.drawn;
    return true;
  }

  // The same for a draw of animated models of a group. `boneList` is a copy of the one list of all bones. The view of it starts
  // at a single model's bones; for several copies the shader adds the second of COLOR1's numbers, where each one's start.
  // The bones are in the world, so the first one says which model of the group it is.
  static bool nativePropsSkipBones(const D3D11ContextState& st, uint32_t frame, const std::vector<uint8_t>& boneList, UINT copies, UINT startInstance) {
    if (studiocall::current() == 0u || copies == 0u || copies > 1024u || st.vs.shader == nullptr || st.ps.shader == nullptr
        || st.om.renderTargetViews[0] == nullptr || st.ia.inputLayout == nullptr)
      return false;
    const uint32_t slot = st.vs.shader->GetCommonShader()->FindResourceSlot("g_boneMatrix");
    if (slot >= D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT)
      return false;
    const auto* const view = static_cast<const D3D11ShaderResourceView*>(static_cast<ID3D11ShaderResourceView*>(st.vs.shaderResources.views[slot].ptr()));
    if (view == nullptr || view->GetViewInfo().Dimension != D3D11_RESOURCE_DIMENSION_BUFFER)
      return false;
    const size_t start = view->Desc().Buffer.FirstElement;
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    nf.begin(frame);
    static std::vector<Matrix4> s_places;
    s_places.clear();
    const auto add = [&](size_t bone) {
      float m[12];
      if ((bone + 1u) * sizeof(m) > boneList.size())
        return false;
      std::memcpy(m, boneList.data() + bone * sizeof(m), sizeof(m));
      s_places.emplace_back();
      s_places.back()[3] = Vector4(m[3], m[7], m[11], 1.0f);
      return true;
    };
    bool ownStarts = false;
    for (const D3D11RtxSemantic& s : st.ia.inputLayout->GetRtxSemantics()) {
      if (!s.perInstance || s.index != 1u || std::strcmp(s.name, "COLOR") != 0 || s.format != VK_FORMAT_R16G16B16A16_UINT)
        continue;
      const auto& numbers = st.ia.vertexBuffers[s.inputSlot];
      if (numbers.buffer == nullptr)
        return false;
      const std::vector<uint8_t>& kept = numbers.buffer->GetImmutableData();
      const auto* const from = kept.empty() ? reinterpret_cast<const uint8_t*>(numbers.buffer->GetMappedSlice().mapPtr) : kept.data();
      const size_t size = kept.empty() ? size_t(numbers.buffer->Desc()->ByteWidth) : kept.size();
      for (UINT i = 0; i < copies; ++i) {
        const size_t at = size_t(numbers.offset) + size_t(startInstance + i) * numbers.stride + s.byteOffset + 2u;
        uint16_t first;
        if (from == nullptr || at + sizeof(first) > size)
          return false;
        std::memcpy(&first, from + at, sizeof(first));
        if (!add(start + first))
          return false;
      }
      ownStarts = true;
      break;
    }
    if (!ownStarts && (copies != 1u || !add(start)))
      return false;
    if (!nativeModelNote(st, &s_places, nullptr, true))
      return false;
    nativeNoteView(nf, st);
    ++nf.nSkipped;
    return true;
  }

  static GeometryHashes computeGeometryHashes(const RasterGeometry& geo, uint32_t vertexCount) {
    // The bytes of one vertex stream that this many vertices use, as far as the buffer holds them.
    const auto hashStream = [vertexCount](const RasterBuffer& buffer) -> XXH64_hash_t {
      const void* const data = buffer.defined() ? buffer.mapPtr(buffer.offsetFromSlice()) : nullptr;
      const size_t size = std::min(size_t(vertexCount) * buffer.stride(), size_t(buffer.length()));
      return data != nullptr && size != 0 ? XXH3_64bits_withSeed(data, size, 0) : kEmptyHash;
    };

    GeometryHashes hashes;
    const bool indexed = geo.indexBuffer.defined();
    hashes[HashComponents::GeometryDescriptor] =
      hashGeometryDescriptor(geo.indexCount, vertexCount, uint32_t(geo.indexBuffer.indexType()), uint32_t(geo.topology));
    hashes[HashComponents::VertexLayout] = hashVertexLayout(geo);
    hashes[HashComponents::VertexPosition] = hashStream(geo.positionBuffer);
    if (hashes[HashComponents::VertexPosition] == kEmptyHash) {
      // Not readable, so the buffer itself has to do.
      const uintptr_t name[2] = { reinterpret_cast<uintptr_t>(geo.positionBuffer.buffer().ptr()), geo.positionBuffer.offsetFromSlice() };
      hashes[HashComponents::VertexPosition] = XXH3_64bits(name, sizeof(name));
    } else {
      hashes[HashComponents::VertexTexcoord] = hashStream(geo.texcoordBuffer);
      if (const void* const indices = indexed ? geo.indexBuffer.mapPtr(0) : nullptr)
        hashes[HashComponents::Indices] =
          hashContiguousMemory(indices, std::min(size_t(geo.indexCount) * geo.indexBuffer.stride(), size_t(geo.indexBuffer.length())));
    }
    hashes.precombine();
    return hashes;
  }

  // NV-DXVK [MatDefer]: self-contained snapshot of the live D3D11 PS pipeline state
  // that FillMaterialData reads. A copy of D3D11ContextStatePS AddRefs the shader,
  // constant buffers and SRVs (all Com<>), so ps.shader / ps.shaderResources.views[]
  // / ps.constantBuffers[].constantOffset read identically on a worker thread.
  // Samplers are raw ptrs in the copy â€” kept alive by samplerRefs. Dynamic constant
  // buffers are Map(WRITE_DISCARD)-recycled, so GetMappedSlice() would return a
  // different slice on the worker: the mapPtr is captured here and the DxvkBuffer is
  // pinned (acquire Read) when deferred, exactly like ComputeGeometryHashes.
  struct MatSnapshot {
    D3D11ContextStatePS ps;
    std::array<Com<D3D11SamplerState>, D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT> samplerRefs = {};
    Com<D3D11BlendState>        omCbState;
    Com<D3D11DepthStencilState> omDsState;
    // NV-DXVK [MatDefer race fix] 2026-08-13: the VS, and the RESOLVED bound
    // render-target images.
    //
    // Both existed only as live m_context->m_state reads inside
    // FillMaterialData, which is exactly what this struct's header says must
    // not happen -- "the game thread mutates and would tear if read from the
    // worker". The RTV one was the serious case: it did not merely read the
    // Com<>, it DEREFERENCED it (rtv->GetImageView()->image()) on the worker
    // while the frame thread rebinds render targets, so the view could be
    // released between the null test and the deref. Same shape as the
    // getImageHash streaming race.
    //
    // Resolved HERE, on the frame thread, down to what the consumer actually
    // uses: an image identity to compare SRVs against, plus RT0's extent. The
    // Rc keeps each image alive to the worker, so the compare cannot alias a
    // recycled address. Typically 1-2 non-null slots, so this is 1-2 refcount
    // pairs per draw, not 8.
    Com<D3D11VertexShader>      vsShader;
    std::array<Rc<DxvkImage>, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> rtImages = {};
    uint32_t                    rt0Width  = 0;
    uint32_t                    rt0Height = 0;
    struct CbCap {
      const uint8_t* base      = nullptr;
      size_t         byteWidth = 0;
      // NV-DXVK [XfDefer] 2026-08-19e -- STEP 4: THE CONTENT GENERATION, taken
      // at the SAME INSTANT as base/byteWidth.
      //
      // Only the PsUvXform consumer reads it, and only to key its value cache.
      // It has to be captured rather than read on the worker: the Com<> the
      // snapshot holds keeps the D3D11Buffer ALIVE but not UNCHANGED, so
      // GetContentGeneration() off-thread returns the generation the frame
      // thread has since advanced to, while `base` still points at the pinned
      // bytes of the older one. Keying a cache with a generation that does not
      // describe the bytes being read is how a cache serves a wrong answer --
      // the exact failure the split-transform FAIL counter exists to catch.
      //
      // One extra load per bound PS cbuffer, on the frame thread, on routed
      // draws only. The loop that fills base/byteWidth already has `b` hot.
      uint64_t       gen       = 0;
    };
    std::array<CbCap, D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT> cb = {};
    SceneManager*   sceneManager = nullptr;
    Rc<DxvkSampler> defaultSampler;
    uint32_t        drawCallID    = 0;
    uint32_t        frameId       = 0;
    XXH64_hash_t    vsHash        = 0;
    XXH64_hash_t    psHash        = 0;
    // Where the engine's material says its main texture is read: 1 at uv1, which moves, 2 at the mesh's own coordinates. 0: a draw's, not known.
    uint8_t         albedoAt      = 0;
    uint8_t         cutout        = 0;   // the least opacity that shows, of a material whose depth pass alone cuts it out
    // Three more that only the engine's material says. Its glow takes the colour the game gives the one model that wears it
    // (PS 250e93ee: emissiveTexture * c_emissiveTint * c_modelInst.diffuseModulation), such as the lights on a robot.
    bool            glowTinted    = false;
    std::array<float, 4>  colour { 1.0f, 1.0f, 1.0f, 1.0f };
    const TwoTextureLook* twoTexture = nullptr;

    const uint8_t* cbBase(uint32_t slot) const { return slot < cb.size() ? cb[slot].base : nullptr; }
    size_t cbByteWidth(uint32_t slot) const { return slot < cb.size() ? cb[slot].byteWidth : 0; }
    uint64_t cbGen(uint32_t slot) const { return slot < cb.size() ? cb[slot].gen : 0; }
  };

  // One object on its way to the scene.
  struct DrawWorkItem {
    DrawParameters params;      // small POD passed to commitGeometryToRT
    DrawCallState  dcs;         // moved out of SubmitDraw at the commit point
    // What SceneManager::processDeferredDrawBatch worked out for it.
    ShardedDrawInfo p2b;

    DrawWorkItem() = default;
    DrawWorkItem(DrawWorkItem&&) = default;
    DrawWorkItem& operator=(DrawWorkItem&&) = default;
    DrawWorkItem(const DrawWorkItem&) = delete;
    DrawWorkItem& operator=(const DrawWorkItem&) = delete;
  };

  using NativeMaterialBuilder = std::function<bool(const NativeMaterial&, LegacyMaterialData&)>;

  // The part of a record that follows the material. Run again whenever nativeMaterialLook changes.
  static Matrix4 nativeTextureTransform(const NativeMaterial& m, const D3D11CommonShader* psc);
  static bool nativePropDress(NativeFeed::Record& r, const NativeMaterialBuilder& buildMaterial) {
    const NativeMaterial& m = *r.material;
    r.look = nativeMaterialLook(m);
    LegacyMaterialData material;
    if (!buildMaterial(m, material)) return false;
    r.dcs.modifyMaterialData() = std::move(material);
    const int variant = m.pixelVariant();
    const D3D11CommonShader* const psc = static_cast<D3D11PixelShader*>(m.pixelShaders[2 * variant])->GetCommonShader();
    DrawCallTransforms& td = r.dcs.modifyTransformData();
    td.pixelShaderHash = XXH64_hash_t(psc->GetHash());
    const int vertexVariant = m.vertexDrawn >= 0 ? m.vertexDrawn : variant == 2 ? 20 : 28;   // as seen on every draw: pixel variant 0 goes with 16, 2 with 20, 10 with 28
    if (!m.world && m.vertexShaders[vertexVariant] != nullptr)
      td.vertexShaderHash = XXH64_hash_t(static_cast<D3D11VertexShader*>(m.vertexShaders[vertexVariant])->GetCommonShader()->GetHash());
    r.dcs.modifyGeometryData().cullMode = (m.state[5] & 0x00040000u) != 0u ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    // The far mountains (uberUnlitCutUV21Samp2) repeat their texture twice in height. Their draws never told: they showed half of it, stretched.
    if (const TwoTextureLook* const two = twoTextureOf(m)) {
      const float* const f = two->v.first;
      td.textureTransform = Matrix4(Vector4(f[0], f[2], 0.0f, 0.0f), Vector4(f[1], f[3], 0.0f, 0.0f), Vector4(0.0f, 0.0f, 1.0f, 0.0f), Vector4(f[4], f[5], 0.0f, 1.0f));
    } else if (m.world || m.sky || m.blended()) td.textureTransform = nativeTextureTransform(m, psc);
    return true;
  }

  // N2: everything a draw of this mesh and skin would put in the scene, without the draw.
  // `id` and `owner` tell it from other records of the same mesh.
  static bool nativeMeshRecord(const NativeMeshEntry& e, uint64_t id, uint64_t owner, NativeFeed::Record& r,
                               const NativeMaterialBuilder& buildMaterial, const ID3D11PixelShader* ps = nullptr, const ID3D11VertexShader* vs = nullptr, bool bareSolid = false) {
    r.material = nativeMeshMaterial(e, ps, vs, bareSolid);
    if (r.material == nullptr) return false;
    const NativeMeshRec& mesh = *e.mesh;
    const bool coloured = mesh.coloured(), packed = mesh.packed(), skinned = mesh.skinned();
    const uint32_t weightsAt = mesh.weightsAt(), normalAt = mesh.normalAt(), uvAt = mesh.uvAt();

    auto* const vb = static_cast<D3D11Buffer*>(static_cast<ID3D11Buffer*>(mesh.vb));
    auto* const ib = static_cast<D3D11Buffer*>(static_cast<ID3D11Buffer*>(mesh.ib));
    r.vb = reinterpret_cast<uint64_t>(vb);
    r.ib = reinterpret_cast<uint64_t>(ib);
    const DxvkBufferSlice vertices = vb->GetBufferSlice(0);
    RasterGeometry& g = r.dcs.modifyGeometryData();
    g.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    g.frontFace = VK_FRONT_FACE_CLOCKWISE;
    g.forceCullBit = true;
    g.positionBuffer = RasterBuffer(vertices, 0u, mesh.stride, packed ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32B32_SFLOAT);
    g.normalBuffer = mesh.normals() ? RasterBuffer(vertices, normalAt, mesh.stride, VK_FORMAT_R32_UINT) : RasterBuffer();
    g.color0Buffer = coloured ? RasterBuffer(vertices, mesh.colourAt(), mesh.stride, VK_FORMAT_R8G8B8A8_UNORM) : RasterBuffer();
    g.texcoordBuffer = RasterBuffer(vertices, uvAt, mesh.stride, VK_FORMAT_R32G32_SFLOAT);
    g.indexBuffer = RasterBuffer(ib->GetBufferSlice(0), 0u, 2u, VK_INDEX_TYPE_UINT16);
    g.vertexCount = mesh.vertexCount;
    g.indexCount = mesh.indexCount;
    if (skinned) {
      g.numBonesPerVertex = 3u;
      g.blendWeightBuffer = g.boneWeightBuffer = RasterBuffer(vertices, weightsAt, mesh.stride, VK_FORMAT_R16G16_SINT);
      g.blendIndicesBuffer = g.boneIndexBuffer = RasterBuffer(vertices, weightsAt + 4u, mesh.stride, VK_FORMAT_R8G8B8A8_UINT);
      g.boneIndexStrideBytes = mesh.stride;
      g.boneIndexMask = 0xFFu;
      g.boneIndexComponentCount = 4u;
      g.bonePerVertex = true;
      g.boneMatrixStrideBytes = 48u;
    }
    r.params.instanceCount = 1;
    r.params.indexCount = mesh.indexCount;

    const std::vector<uint8_t>& kept = vb->GetImmutableData();
    const auto* const bytes = kept.empty() ? reinterpret_cast<const uint8_t*>(vb->GetBuffer()->mapPtr(0)) : kept.data();
    const size_t size = std::min<size_t>(vb->Desc()->ByteWidth, kept.empty() ? SIZE_MAX : kept.size());
    if (bytes == nullptr || mesh.vertexCount == 0u || size_t(mesh.vertexCount) * mesh.stride > size) return false;
    for (uint32_t i = 0; i < mesh.vertexCount; ++i) {
      uint32_t u[2];
      float p[3];
      std::memcpy(u, bytes + size_t(i) * mesh.stride, 8);
      std::memcpy(p, bytes + size_t(i) * mesh.stride, 12);
      if (packed) {
        p[0] = float(u[0] & 0x1FFFFFu) / 1024.0f - 1024.0f;
        p[1] = float((u[0] >> 21) | ((u[1] & 0x3FFu) << 11)) / 1024.0f - 1024.0f;
        p[2] = float(u[1] >> 10) / 1024.0f - 2048.0f;
      }
      for (int c = 0; c < 3; ++c) {
        g.boundingBox.minPos[c] = std::min(g.boundingBox.minPos[c], p[c]);
        g.boundingBox.maxPos[c] = std::max(g.boundingBox.maxPos[c], p[c]);
      }
    }
    g.hashes = computeGeometryHashes(g, mesh.vertexCount);

    DrawCallState& d = r.dcs;
    d.usesVertexShader = d.usesPixelShader = true;
    d.vertexShaderInfo = d.pixelShaderInfo = ShaderProgramInfo { 4, 0 };
    d.zEnable = true;
    d.zWriteEnable = !r.material->blended();
    d.cameraType = CameraType::Unknown;
    const uint64_t name[4] = { 0x4E50524F50ull, id, owner, r.vb };
    d.residentKey = d.residentIdentity = XXH64(name, sizeof(name), 0ull);
    d.residentSrcVertexBuffer = r.vb;
    d.residentSrcIndexBuffer = r.ib;
    DrawCallTransforms& td = d.modifyTransformData();
    td.isFanoutBatch = td.isEngineListed = true;
    return nativePropDress(r, buildMaterial);
  }

  // Goes in as a UvDistortion entry marked -1536; rtx_uv_distortion.h says what is where.
  static void captureTwoTexture(const TwoTextureLook& look, Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail) {
    const TwoTextureLook::Values& v = look.v;
    UvDistortion d = {};
    const float light1[3] = { v.layer1[0] * v.layer1[3], v.layer1[1] * v.layer1[3], v.layer1[2] * v.layer1[3] };
    const float light2[3] = { v.layer2[0] * v.layer2[3], v.layer2[1] * v.layer2[3], v.layer2[2] * v.layer2[3] };
    d.uv1X[0] = light1[0]; d.uv1X[1] = light1[1]; d.uv1Y[0] = light1[2];
    d.uv1Y[1] = light2[0]; d.uv1T[0] = light2[1]; d.uv1T[1] = light2[2];
    std::copy_n(v.moveX, 2, d.uv2X);
    std::copy_n(v.moveY, 2, d.uv2Y);
    d.uv2T[0] = v.bias1; d.uv2T[1] = v.scale1; d.uv3X[0] = v.sharp1;
    d.uv3X[1] = v.bias2; d.uv3Y[0] = v.scale2; d.uv3Y[1] = v.mode != 0u ? float(v.mode) : v.sharp2;
    d.uv3T[0] = v.edge[0] * v.edge[3]; d.uv3T[1] = v.edge[1] * v.edge[3]; d.intensity[0] = v.edge[2] * v.edge[3];
    d.intensity[1] = v.reach;
    d.intensity2[0] = v.power;
    d.intensity2[1] = -1536.0f;
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0u) return;
    entry = Vector2(float(id), 0.0f);
    const auto image = [&](int i) { return TextureRef(static_cast<D3D11ShaderResourceView*>(look.textures[i])->GetImageView()); };
    distortion = image(0);
    distortion2 = image(1);
    detail = TextureRef();
  }
  // What changes all the time goes in the texture factor: the table has no room for every step.
  // rgb = sqrt(colour * 2 * opacity / 50), each at most 5 in the game. a = how far the second texture has moved in height.
  static uint32_t twoTextureFactor(const TwoTextureLook& look, const std::array<float, 4>& colour) {
    const auto pack = [](float f) { return uint32_t(std::lround(std::clamp(std::isfinite(f) ? f : 0.0f, 0.0f, 1.0f) * 255.0f)); };
    const auto light = [&](int i) { return pack(std::sqrt(std::clamp(colour[i], 0.0f, 5.0f) * std::clamp(colour[3], 0.0f, 5.0f) * 2.0f / 50.0f)); };
    const float phase = look.v.move[(look.v.mode & kSideways) != 0u ? 0 : 1];
    // One that covers has its opacity there. ponytail: its second texture stands still.
    const uint32_t moved = (look.v.mode & kCovers) != 0u ? pack(colour[3]) : colour[3] > 0.0f ? uint32_t((phase - std::floor(phase)) * 256.0f) & 0xFFu : 0u;
    return (moved << 24) | (light(0) << 16) | (light(1) << 8) | light(2);
  }

  // N1: what a draw of this material would have bound, taken from the engine's object. `fill` (FillMaterialData) does the rest.
  template<typename Snapshot, typename Owner, typename Fill>
  static bool nativeMaterialBuild(const Owner* self, Fill fill, ID3D11DeviceContext* ctx, DxvkDevice* device, const Rc<DxvkSampler>& defaultSampler,
                                  const NativeMaterial& m, LegacyMaterialData& out) {
    static Com<ID3D11SamplerState> s_sampler;
    static Com<ID3D11BlendState> s_blend, s_over, s_add;
    static Com<ID3D11DepthStencilState> s_depth, s_test;
    if (s_test == nullptr) {
      Com<ID3D11Device> dev;
      ctx->GetDevice(&dev);
      D3D11_SAMPLER_DESC sampler = {};
      sampler.Filter = D3D11_FILTER_ANISOTROPIC;
      sampler.AddressU = sampler.AddressV = D3D11_TEXTURE_ADDRESS_WRAP;
      sampler.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
      sampler.MaxAnisotropy = 16;
      sampler.ComparisonFunc = D3D11_COMPARISON_NEVER;
      sampler.MaxLOD = D3D11_FLOAT32_MAX;
      CD3D11_BLEND_DESC blend { CD3D11_DEFAULT() };
      CD3D11_DEPTH_STENCIL_DESC depth { CD3D11_DEFAULT() };
      depth.DepthFunc = D3D11_COMPARISON_LESS_EQUAL;
      s_sampler = nullptr; s_blend = nullptr; s_depth = nullptr;
      if (FAILED(dev->CreateSamplerState(&sampler, &s_sampler)) || FAILED(dev->CreateBlendState(&blend, &s_blend))
          || FAILED(dev->CreateDepthStencilState(&depth, &s_depth))) return false;
      D3D11_RENDER_TARGET_BLEND_DESC& t = blend.RenderTarget[0];
      t.BlendEnable = TRUE;
      t.SrcBlend = D3D11_BLEND_ONE;
      t.DestBlend = D3D11_BLEND_INV_SRC_ALPHA;
      t.SrcBlendAlpha = D3D11_BLEND_INV_DEST_ALPHA;
      t.DestBlendAlpha = D3D11_BLEND_ONE;
      s_over = nullptr; s_add = nullptr;
      if (FAILED(dev->CreateBlendState(&blend, &s_over))) return false;
      t.DestBlend = D3D11_BLEND_ONE;
      depth.DepthWriteMask = D3D11_DEPTH_WRITE_MASK_ZERO;
      if (FAILED(dev->CreateBlendState(&blend, &s_add)) || FAILED(dev->CreateDepthStencilState(&depth, &s_test))) return false;
    }
    ID3D11PixelShader* const shader = m.pixelShaders[2 * m.pixelVariant()];
    if (shader == nullptr || (m.constants == nullptr && twoTextureOf(m) == nullptr)) return false;
    Snapshot snap;
    snap.ps.shader = static_cast<D3D11PixelShader*>(shader);
    const D3D11CommonShader* const psc = snap.ps.shader->GetCommonShader();
    for (size_t i = 0; i < m.textures.size(); ++i)
      if (m.textures[i] != nullptr) snap.ps.shaderResources.views[i] = static_cast<D3D11ShaderResourceView*>(*m.textures[i]);
    if (const uint32_t mask = m.screenMask != nullptr ? psc->FindResourceSlot("CockpitScreenMaskTexture") : UINT32_MAX;
        mask < snap.ps.shaderResources.views.size())
      snap.ps.shaderResources.views[mask] = static_cast<D3D11ShaderResourceView*>(m.screenMask.ptr());
    for (uint32_t i = 0; i < 3u; ++i) {
      snap.samplerRefs[i] = static_cast<D3D11SamplerState*>(s_sampler.ptr());
      snap.ps.samplers[i] = snap.samplerRefs[i].ptr();
    }
    snap.omCbState = static_cast<D3D11BlendState*>(m.adds() ? s_add.ptr() : m.blended() ? s_over.ptr() : s_blend.ptr());
    snap.omDsState = static_cast<D3D11DepthStencilState*>(m.blended() ? s_test.ptr() : s_depth.ptr());
    if (m.blended()) snap.vsShader = static_cast<D3D11VertexShader*>(m.vertexShaders[m.vertexDrawn >= 0 ? m.vertexDrawn : 16]);
    const D3D11CbufferInfo* const info = psc->FindCBuffer("CBufUberStatic");
    if (info != nullptr && info->bindSlot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
      auto* const constants = static_cast<D3D11Buffer*>(m.constants);
      auto& cb = snap.ps.constantBuffers[info->bindSlot];
      cb.buffer = constants;
      cb.constantCount = cb.constantBound = constants->Desc()->ByteWidth / 16u;
      snap.cb[info->bindSlot].base = reinterpret_cast<const uint8_t*>(constants->GetMappedSlice().mapPtr);
      snap.cb[info->bindSlot].byteWidth = constants->Desc()->ByteWidth;
      snap.cb[info->bindSlot].gen = constants->GetContentGeneration();
    }
    snap.albedoAt = nativeTextureTransform(m, psc) != Matrix4() ? 1u : 2u;
    // An unlit cutout's colour pass (uberUnlitCut, the far mountains) shades only where its depth pass left something, and does
    // not cut out itself: its shader never reads the reference, but the material has it.
    const auto reference = psc->FindCBField("CBufUberStatic", "c_alphaTestReference");
    if (info != nullptr && reference && std::strstr(m.shaderName, "UnlitCut") != nullptr && reference->slot == info->bindSlot
        && snap.cb[info->bindSlot].base != nullptr && reference->offset + 4u <= snap.cb[info->bindSlot].byteWidth) {
      float least = 0.0f;
      std::memcpy(&least, snap.cb[info->bindSlot].base + reference->offset, sizeof(least));
      if (least > 0.0f && least <= 1.0f) snap.cutout = uint8_t(std::lround(least * 255.0f));
    }
    float instance[52] = {};   // the engine's ModelInstance: two places, 3x4 each, then the colour
    std::copy(m.colour.begin(), m.colour.end(), instance + 24);
    const D3D11CbufferInfo* const model = psc->FindCBuffer("CBufModelInstance");
    if (model != nullptr && model->bindSlot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
      snap.cb[model->bindSlot].base = reinterpret_cast<const uint8_t*>(instance);
      snap.cb[model->bindSlot].byteWidth = sizeof(instance);
    }
    uint8_t perCamera[1024] = {};   // only where the sky's camera stands
    const auto eye = psc->FindCBField("CBufCommonPerCamera", "c_cameraOrigin");
    if (m.sky && eye && eye->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT && eye->offset + 12u <= sizeof(perCamera)) {
      const float origin[3] = { g_engineSkyCamOrigin[0], g_engineSkyCamOrigin[1], g_engineSkyCamOrigin[2] };
      std::memcpy(perCamera + eye->offset, origin, sizeof(origin));
      snap.cb[eye->slot].base = perCamera;
      snap.cb[eye->slot].byteWidth = eye->offset + 12u;
    }
    snap.sceneManager =&device->getCommon()->getSceneManager();
    snap.defaultSampler = defaultSampler;
    snap.frameId = D3D11Rtx::gameFrame();
    snap.psHash = sha1HashPrefix64(psc->GetKey().sha1());
    snap.twoTexture = twoTextureOf(m);
    snap.colour = m.colour;
    snap.glowTinted = std::strstr(m.shaderName, "ntcolme") != nullptr;   // "..EmitEntcolme.."
    (self->*fill)(out, snap);
    return true;
  }

  // The main texture may have coordinates of its own, which the material's constants scale and move, as flowing water has.
  // A shader set's name says so, "..UV2000011Samp222222": two coordinate sets, then the set of each texture. 0: as they are.
  static Matrix4 nativeTextureTransform(const NativeMaterial& m, const D3D11CommonShader* psc) {
    const char* const at = std::strstr(m.shaderName, "UV");
    if (at == nullptr || at[2] < '0' || at[2] > '9' || at[3] == '0') return Matrix4();
    float v[3][2];
    const char* const fields[3] = { "c_uv1RotScaleX", "c_uv1RotScaleY", "c_uv1Translate" };
    auto* const constants = static_cast<D3D11Buffer*>(m.constants);
    const auto* const base = reinterpret_cast<const uint8_t*>(constants->GetMappedSlice().mapPtr);
    for (int i = 0; i < 3; ++i) {
      const auto loc = psc->FindCBField("CBufUberStatic", fields[i]);
      if (!loc || !psc->ReadsCBField("CBufUberStatic", fields[i]) || base == nullptr || loc->offset + 8u > constants->Desc()->ByteWidth) return Matrix4();
      std::memcpy(v[i], base + loc->offset, 8);
      if (!std::isfinite(v[i][0]) || !std::isfinite(v[i][1])) return Matrix4();
    }
    if (std::fabs(v[0][0] * v[1][1] - v[0][1] * v[1][0]) <= 1e-12f) return Matrix4();
    return Matrix4(Vector4(v[0][0], v[1][0], 0.0f, 0.0f), Vector4(v[0][1], v[1][1], 0.0f, 0.0f), Vector4(0.0f, 0.0f, 1.0f, 0.0f), Vector4(v[2][0], v[2][1], 0.0f, 1.0f));
  }

  // N4: the level's surfaces, made into records once. A piece is one material in one cell: whole materials reach
  // across the level, and rays would have to look into all of them everywhere.
  // With a part: the surfaces of that one, which moves. A piece is one material of it.
  static void nativeWorldBuild(NativeWorldFeed& wf, const NativeWorld& w, ID3D11DeviceContext* ctx,
                               const NativeMaterialBuilder& buildMaterial, NativeWorldPart* part = nullptr) {
    constexpr float kCell = 4096.0f;
    if (part == nullptr) {
      wf = NativeWorldFeed();
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      notes.parts.clear();   // of the last level
    }
    wf.meshes = w.meshes;
    wf.vertices = w.vertices.buffer;
    wf.sheets = w.sheets.buffer;
    wf.unlit = w.unlit.buffer;
    const std::vector<uint8_t>& bytes = static_cast<D3D11Buffer*>(w.vertices.buffer)->GetImmutableData();
    // Position as floats, packed normal, colour, packed texture coordinate, lightmap coordinate. The other two are the same without the last.
    static const std::vector<uint8_t> s_none;
    const auto bytesOf = [](const NativeWorldVertices& v, uint64_t format) -> const std::vector<uint8_t>& {
      return v.buffer != nullptr && v.format == format && v.stride == 28u ? static_cast<D3D11Buffer*>(v.buffer)->GetImmutableData() : s_none;
    };
    const std::vector<uint8_t>& sheetBytes = bytesOf(w.sheets, 0x24000427Cull);
    const std::vector<uint8_t>& unlitBytes = bytesOf(w.unlit, 0x24000027Cull);
    // All numbered in one row.
    const uint32_t sheetsFrom = wf.sheetsFrom = w.vertices.count;
    const uint32_t unlitFrom = wf.unlitFrom = sheetsFrom + uint32_t(sheetBytes.size() / 28u);
    const uint32_t vertexCount = unlitFrom + uint32_t(unlitBytes.size() / 28u);
    if (w.vertices.format != 0x124000427Cull || w.vertices.stride != 32u || bytes.size() < size_t(w.vertices.count) * 32u
        || !EngineSymbols::readable(w.meshes + (part != nullptr ? part->first : 0u), size_t(part != nullptr ? part->count : w.allCount) * sizeof(NativeWorldMesh))) {
      Logger::warn(str::format("[NativeWorld] not used: format=0x", std::hex, w.vertices.format, std::dec, " stride=", w.vertices.stride, " count=", w.vertices.count));
      return;
    }
    if (part == nullptr) {
      wf.inScene.assign(vertexCount, false);
      wf.partOf.assign(vertexCount, uint16_t(0));
    }
    std::map<std::tuple<const void*, int, int, int>, std::vector<uint32_t>> pieces;   // of vertex numbers, three per triangle
    std::unordered_map<const void*, std::shared_ptr<NativeMaterial>> materials;
    std::unordered_map<const void*, std::set<uint32_t>> offsets;   // of a material's vertices, as its draws bind them
    const auto vertex = [&](uint32_t v) {
      return v < sheetsFrom ? bytes.data() + size_t(v) * 32u : v < unlitFrom ? sheetBytes.data() + size_t(v - sheetsFrom) * 28u : unlitBytes.data() + size_t(v - unlitFrom) * 28u;
    };
    const auto position = [&](uint32_t v) { float p[3]; std::memcpy(p, vertex(v), 12); return Vector3(p[0], p[1], p[2]); };
    uint32_t left = 0u;
    std::map<std::string, uint32_t> leftOf;   // the same, by what they are
    for (uint32_t i = 0; i < (part != nullptr ? part->count : w.drawnCount); ++i) {
      const NativeWorldMesh& mesh = w.meshes[(part != nullptr ? part->first : 0u) + i];
      const uint32_t type = mesh.flags & 15u;
      const auto leave = [&](const char* why) {
        ++left;
        const std::shared_ptr<NativeMaterial> m = nativeMaterial(mesh.material);
        const std::shared_ptr<NativeMaterial> c = m != nullptr && m->colourPass != nullptr ? nativeMaterial(m->colourPass) : m;
        ++leftOf[str::format(why, " ", m != nullptr ? m->name : "?", " ", c != nullptr ? c->shaderName : "?", " state=0x", std::hex,
          c != nullptr && c->state != nullptr ? c->state[0] : 0u, ",0x", c != nullptr && c->state != nullptr ? c->state[5] : 0u, " flags=0x", mesh.flags)];
      };
      if (type < 1u || type > 3u) { leave("vertices"); continue; }
      const auto known = materials.emplace(mesh.material, nullptr);
      if (known.second) {
        std::shared_ptr<NativeMaterial> m = nativeMaterial(mesh.material);
        if (m != nullptr && m->colourPass != nullptr) m = nativeMaterial(m->colourPass);
        if (m != nullptr && m->constants != nullptr && m->pixelShaders[0] != nullptr && (m->blended() || m->state[0] == 0xF0138004u)) {
          m->world = true;
          known.first->second = m;
        }
      }
      NativeWorldSort sort;
      const size_t count = size_t(mesh.triangles) * 3u;
      if (known.first->second == nullptr || !engineRead(w.sorts + mesh.sort, &sort, sizeof(sort)) || sort.material != mesh.material
          || !EngineSymbols::readable(w.indices + mesh.firstIndex, count * 2u)) { leave(known.first->second == nullptr ? "material" : "sort"); continue; }
      Vector3 lo(FLT_MAX, FLT_MAX, FLT_MAX), hi(-FLT_MAX, -FLT_MAX, -FLT_MAX);
      const uint32_t first = sort.firstVertex + (type == 2u ? 0u : type == 3u ? sheetsFrom : unlitFrom);
      const uint32_t end = type == 2u ? sheetsFrom : type == 3u ? unlitFrom : vertexCount;
      bool good = count != 0u;
      for (size_t k = 0; k < count && good; ++k) {
        const uint32_t v = first + w.indices[mesh.firstIndex + k];
        good = v < end;
        if (!good) break;
        const Vector3 p = position(v);
        for (int c = 0; c < 3; ++c) { lo[c] = std::min(lo[c], p[c]); hi[c] = std::max(hi[c], p[c]); }
      }
      if (!good) { leave("indices"); known.first->second = nullptr; continue; }   // then none of this material: a draw has many meshes
      offsets[mesh.material].insert(sort.firstVertex * (type == 2u ? 32u : 28u));
      const auto cell = [&](int c) { return part != nullptr ? 0 : int(std::floor((lo[c] + hi[c]) * 0.5f / kCell)); };
      std::vector<uint32_t>& piece = pieces[{ mesh.material, cell(0), cell(1), cell(2) }];
      for (size_t k = 0; k < count; ++k) piece.push_back(first + w.indices[mesh.firstIndex + k]);
    }
    Com<ID3D11Device> dev;
    ctx->GetDevice(&dev);
    const auto here = std::make_shared<const std::vector<Matrix4>>(1u, Matrix4());
    size_t triangles = 0u;
    for (const auto& piece : pieces) {
      if (materials[std::get<0>(piece.first)] == nullptr) continue;
      std::unordered_map<uint32_t, uint32_t> number;
      std::vector<uint8_t> vertices;
      std::vector<uint32_t> indices;
      indices.reserve(piece.second.size());
      AxisAlignedBoundingBox box;
      for (const uint32_t v : piece.second) {
        const auto n = number.emplace(v, uint32_t(number.size()));
        indices.push_back(n.first->second);
        if (!n.second) continue;
        vertices.insert(vertices.end(), vertex(v), vertex(v) + (v < sheetsFrom ? 32u : 28u));
        vertices.resize(number.size() * 32u);
        const Vector3 p = position(v);
        for (int c = 0; c < 3; ++c) { box.minPos[c] = std::min(box.minPos[c], p[c]); box.maxPos[c] = std::max(box.maxPos[c], p[c]); }
      }
      // The engine draws what is painted on a surface (decals, signs) with a depth bias, as some of it lies exactly on that
      // surface. A ray that finds both at one distance may take either, so here these stand out by a thirty-second of a unit:
      // over what a ray's origin is moved by (calculateRayOffset, 0.008 at the edge of the map). The front is the clockwise side.
      if ((materials[std::get<0>(piece.first)]->state[5] & 0x00100000u) != 0u) {
        std::vector<Vector3> out(number.size());
        for (size_t t = 0; t + 2 < indices.size(); t += 3) {
          const Vector3 a = position(piece.second[t]);
          const Vector3 n = cross(position(piece.second[t + 2]) - a, position(piece.second[t + 1]) - a);
          for (size_t k = 0; k < 3; ++k) out[indices[t + k]] += n;
        }
        for (size_t v = 0; v < out.size(); ++v) {
          const float size = length(out[v]);
          if (size <= 0.0f) continue;
          Vector3 p;
          std::memcpy(&p, vertices.data() + v * 32u, 12);
          p += out[v] * (0.03125f / size);
          std::memcpy(vertices.data() + v * 32u, &p, 12);
        }
        for (int c = 0; c < 3; ++c) { box.minPos[c] -= 0.03125f; box.maxPos[c] += 0.03125f; }
      }
      Com<ID3D11Buffer> vb, ib;
      CD3D11_BUFFER_DESC vd(UINT(vertices.size()), D3D11_BIND_VERTEX_BUFFER, D3D11_USAGE_IMMUTABLE), id(UINT(indices.size() * 4u), D3D11_BIND_INDEX_BUFFER, D3D11_USAGE_IMMUTABLE);
      const D3D11_SUBRESOURCE_DATA vdata = { vertices.data(), 0, 0 }, idata = { indices.data(), 0, 0 };
      if (FAILED(dev->CreateBuffer(&vd, &vdata, &vb)) || FAILED(dev->CreateBuffer(&id, &idata, &ib))) continue;
      std::deque<NativeFeed::Record>& records = part != nullptr ? part->records : wf.records;
      records.emplace_back();
      NativeFeed::Record& r = records.back();
      r.material = materials[std::get<0>(piece.first)];
      auto* const v11 = static_cast<D3D11Buffer*>(vb.ptr());
      auto* const i11 = static_cast<D3D11Buffer*>(ib.ptr());
      r.vb = reinterpret_cast<uint64_t>(v11);
      r.ib = reinterpret_cast<uint64_t>(i11);
      const DxvkBufferSlice slice = v11->GetBufferSlice(0);
      RasterGeometry& g = r.dcs.modifyGeometryData();
      g.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
      g.frontFace = VK_FRONT_FACE_CLOCKWISE;
      g.forceCullBit = true;
      g.positionBuffer = RasterBuffer(slice, 0u, 32u, VK_FORMAT_R32G32B32_SFLOAT);
      g.normalBuffer = RasterBuffer(slice, 12u, 32u, VK_FORMAT_R32_UINT);
      ID3D11VertexShader* const vs = r.material->vertexShaders[16];   // the one pixel variant 0 is drawn with
      if (vs == nullptr || static_cast<D3D11VertexShader*>(vs)->GetCommonShader()->GetInputSemanticComponentType("COLOR", 0) != D3D11CommonShader::InputCompType_Unknown)
        g.color0Buffer = RasterBuffer(slice, 16u, 32u, VK_FORMAT_R8G8B8A8_UNORM);
      g.texcoordBuffer = RasterBuffer(slice, 20u, 32u, VK_FORMAT_R32G32_UINT);
      g.indexBuffer = RasterBuffer(i11->GetBufferSlice(0), 0u, 4u, VK_INDEX_TYPE_UINT32);
      g.vertexCount = uint32_t(number.size());
      g.indexCount = r.params.indexCount = uint32_t(indices.size());
      g.boundingBox = box;
      r.params.instanceCount = 1;
      g.hashes = computeGeometryHashes(g, g.vertexCount);
      DrawCallState& d = r.dcs;
      d.usesVertexShader = d.usesPixelShader = true;
      d.vertexShaderInfo = d.pixelShaderInfo = ShaderProgramInfo { 4, 0 };
      d.zEnable = true;
      d.zWriteEnable = !r.material->blended();
      d.cameraType = CameraType::Unknown;
      const uint64_t name[5] = { 0x4E574F524Cull, XXH64(r.material->name, std::strlen(r.material->name), 0ull),
        uint64_t(uint32_t(std::get<1>(piece.first))) << 32 | uint32_t(std::get<2>(piece.first)), uint64_t(uint32_t(std::get<3>(piece.first))) << 32 | (part != nullptr ? part->first : 0u),
        part != nullptr ? part->entity : 0ull };
      d.residentKey = d.residentIdentity = XXH64(name, sizeof(name), 0ull);
      d.residentSrcVertexBuffer = r.vb;
      d.residentSrcIndexBuffer = r.ib;
      DrawCallTransforms& td = d.modifyTransformData();
      td.isFanoutBatch = td.isEngineListed = part == nullptr;
      td.texcoordEncoding = RtSurface::TexcoordEncoding::TF2BspUintPacked;
      if (part != nullptr) {
        r.model = NativeModelFeed::kModel;
        td.stablePropId = d.residentKey;
      } else {
        r.where = here;
      }
      r.usable = nativePropDress(r, buildMaterial);
      if (!r.usable) { records.pop_back(); continue; }
      for (const uint32_t v : piece.second) {
        if (part == nullptr) wf.inScene[v] = true;
        else if (wf.partOf[v] == 0u) wf.partOf[v] = uint16_t(wf.parts.size());
      }
      wf.buffers.push_back(vb);
      wf.buffers.push_back(ib);
      wf.byConstants[r.material->constants] = &r;
      triangles += indices.size() / 3u;
    }
    // A draw binds the constants of a material or of its colour pass.
    for (const auto& m : offsets) {
      const std::shared_ptr<NativeMaterial>& colour = materials[m.first];
      const std::shared_ptr<NativeMaterial> own = nativeMaterial(m.first);
      if (colour == nullptr || own == nullptr || wf.byConstants.count(colour->constants) == 0u) continue;
      for (const uint32_t offset : m.second) {
        wf.draws.insert({ colour->constants, offset });
        if (own->constants != nullptr) wf.draws.insert({ own->constants, offset });
      }
    }
    if (part != nullptr)
      Logger::warn(str::format("[NativeWorld] moving part ", wf.parts.size(), ": pieces=", part->records.size(), " triangles=", triangles, " surfaces=", part->first, "+", part->count, " left to their draws=", left));
    else
      Logger::warn(str::format("[NativeWorld] pieces=", wf.records.size(), " materials=", wf.byConstants.size(), " triangles=", triangles,
        " meshes=", w.drawnCount, " left to their draws=", left));
    for (const auto& l : leftOf)
      Logger::warn(str::format("[NativeWorld] left to its draws: ", l.second, "x ", l.first));
  }

  // N5: the models the engine drew by themselves in this frame. Compared with ~35 real draws a frame on 2026-12-27: the same
  // geometry, material and place each, and the same bones where a vertex uses them.
  // The painted part of the 3D skybox, for the sky probe. Kept until it changes.
  // What the shader of a painted part of the 3D skybox does with its material's constants (SkyModel). What a shader does not
  // read keeps the value that changes nothing.
  static void nativeSkyLook(const NativeMaterial& m, SkyModel& o) {
    const float none[4] = { 1.0f, 0.0f, 0.0f, 1.0f };
    o.mask = nullptr;
    o.tint = Vector4(1.0f);
    std::memcpy(o.maskUv, none, sizeof(o.maskUv));
    o.maskMove[0] = o.maskMove[1] = o.fade[0] = 0.0f;
    o.fade[1] = o.edge[0] = o.edge[1] = o.edge[2] = o.fogColour = 1.0f;
    ID3D11PixelShader* const shader = m.pixelShaders[2 * m.pixelVariant()];
    const D3D11CommonShader* const psc = shader != nullptr ? static_cast<D3D11PixelShader*>(shader)->GetCommonShader() : nullptr;
    auto* const constants = static_cast<D3D11Buffer*>(m.constants);
    if (psc == nullptr || constants == nullptr || psc->FindCBuffer("CBufUberStatic") == nullptr) return;
    const auto* const base = reinterpret_cast<const uint8_t*>(constants->GetMappedSlice().mapPtr);
    const auto get = [&](const char* field, float* to, size_t count) {
      const auto loc = psc->FindCBField("CBufUberStatic", field);
      if (!loc || !loc->used || base == nullptr || loc->offset + count * sizeof(float) > constants->Desc()->ByteWidth) return false;
      float v[4] = {};
      std::memcpy(v, base + loc->offset, count * sizeof(float));
      if (!std::all_of(v, v + count, [](float f) { return std::isfinite(f); })) return false;
      std::memcpy(to, v, count * sizeof(float));
      return true;
    };
    get("c_albedoTint", &o.tint[0], 3);
    get("c_opacity", &o.tint[3], 1);
    o.tint[3] *= m.colour[3];
    if (!get("c_fogColorFactor", &o.fogColour, 1)) o.fogColour = 0.0f;
    if (get("c_alphaDistanceFadeScale", &o.fade[0], 1)) get("c_alphaDistanceFadeBias", &o.fade[1], 1);
    if (get("c_alphaEdgeFadeExponent", &o.edge[0], 1)) { get("c_alphaEdgeFadeInner", &o.edge[1], 1); get("c_alphaEdgeFadeOuter", &o.edge[2], 1); }
    const uint32_t slot = psc->FindResourceSlot("opacityMultiplyTexture");
    if (slot >= m.textures.size() || m.textures[slot] == nullptr || *m.textures[slot] == nullptr) return;
    o.mask = static_cast<D3D11ShaderResourceView*>(*m.textures[slot])->GetImageView();
    for (const char* const set : { "2", "1" }) {   // coordinates of its own, or else those that turn and move
      const std::string name = str::format("c_uv", set);
      if (get((name + "RotScaleX").c_str(), &o.maskUv[0], 2) && get((name + "RotScaleY").c_str(), &o.maskUv[2], 2)) {
        get((name + "Translate").c_str(), o.maskMove, 2);
        break;
      }
    }
  }

  static void nativeSkyNote(NativeModelFeed& mf, const std::vector<std::pair<NativeModelFeed::Object*, const NativeModelCall*>>& show) {
    const uint32_t pass = nativeFeed().pass;
    uint32_t order = 0u;
    for (const auto& s : show) {
      if (!s.first->sky || !s.first->painted || s.first->record.kept == nullptr) continue;
      const DrawCallState& d = s.first->record.kept->dcs;
      const RasterGeometry& g = d.getGeometryData();
      const LegacyMaterialData& m = d.getMaterialData();
      NativeModelFeed::Sky& part = mf.skyParts[s.first->record.dcs.residentKey];
      part.order = order++;
      part.pass = pass;
      part.listed = s.first->own != nullptr;
      SkyModel& o = part.model;
      o.positions = g.positionBuffer;
      o.texcoords = g.texcoordBuffer;
      o.colors = g.color0Buffer;
      o.indices = g.indexBuffer;
      o.indexCount = g.indexCount;
      o.objectToWorld = d.getTransformData().objectToWorld;
      if (g.boneIndexBuffer.defined()) {
        // ponytail: drawn as one piece, by its first bone. One that moves its parts lights the scene from where they started.
        const float* const b = s.second->palette.data();
        o.objectToWorld = o.objectToWorld * Matrix4(Vector4(b[0], b[4], b[8], 0.0f), Vector4(b[1], b[5], b[9], 0.0f), Vector4(b[2], b[6], b[10], 0.0f), Vector4(b[3], b[7], b[11], 1.0f));      }
      o.textureTransform = d.getTransformData().textureTransform;
      o.texture = m.getColorTexture().getImageView();
      nativeSkyLook(*s.first->record.material, o);
      o.blendMode = m.blendMode;
      o.alphaTestEnabled = m.alphaTestEnabled;
      o.alphaTestCompareOp = m.alphaTestCompareOp;
      o.alphaTestReferenceValue = m.alphaTestReferenceValue;
      const uint64_t of[4] = { s.first->record.vb, reinterpret_cast<uint64_t>(o.texture.ptr()), m.tFactor, s.first->record.look };
      part.key = XXH3_64bits_withSeed(&o.textureTransform, sizeof(Matrix4), XXH3_64bits_withSeed(&o.objectToWorld, sizeof(Matrix4), XXH3_64bits(of, sizeof(of))));
    }
    for (auto p = mf.skyParts.begin(); p != mf.skyParts.end();)   // a listed prop stays until the level goes
      p = !p->second.listed && pass - p->second.pass > 256u ? mf.skyParts.erase(p) : std::next(p);
    std::vector<const NativeModelFeed::Sky*> parts;
    for (const auto& p : mf.skyParts) parts.push_back(&p.second);
    std::stable_sort(parts.begin(), parts.end(), [](const auto* a, const auto* b) { return a->order < b->order; });
    uint64_t key = 0ull;
    for (const auto* p : parts) key = XXH3_64bits_withSeed(&p->key, sizeof(p->key), key);
    if (std::exchange(mf.skyKey, key) == key) return;
    mf.sky.clear();
    for (const auto* p : parts) mf.sky.push_back(p->model);
    mf.skyChanged = true;
  }

  template<typename SetView>
  static void nativeModelsSubmit(uint32_t& id, bool log, const SetView& setView, const NativeMaterialBuilder& buildMaterial, void (*keepUnseen)(DrawCallState&), ID3D11DeviceContext* ctx, std::vector<NativeFeed::Record*>& native) {
    NativeModelFeed& mf = nativeModelFeed();
    NativeModelCalls& mc = nativeModelCalls();
    std::lock_guard<std::mutex> lk(mc.mu);
    uint32_t lost = 0u, failed = 0u;
    size_t bones = 0u;
    std::vector<std::pair<NativeModelFeed::Object*, const NativeModelCall*>> show;
    std::unordered_set<uint64_t> shown;   // a mesh the engine draws twice is one object
    std::string glows;                    // for the log: what glows in a colour of its own
    for (NativeModelFeed::Object* const o : mf.seen) {
      const NativeModelCall& c = o->own != nullptr ? *o->own : mc.ring[o->call % mc.ring.size()];
      if (c.number != o->call) { ++lost; continue; }
      NativeFeed::Record& r = o->record;
      if (!std::exchange(o->made, true)) {
        r.model = NativeModelFeed::kModel;
        o->usable = nativeMeshRecord(o->mesh, 0x4D4F44454Cull, o->owner, r, buildMaterial, o->ps, o->vs, o->ps == nullptr);
        r.dcs.modifyTransformData().isFanoutBatch = r.dcs.modifyTransformData().isEngineListed = false;
        r.dcs.modifyTransformData().stablePropId = r.dcs.residentKey;
        if (o->usable && o->sky) {   // seen by the sky's own camera, so what the main one sees says nothing
          r.dcs.modifyTransformData().isSubView = true;
          keepUnseen(r.dcs);
          r.material->sky = true;
          nativePropDress(r, buildMaterial);
        }
      }
      if (!o->usable) { ++failed; continue; }   // its draws come again from the next frame on
      if (!shown.insert(r.dcs.residentKey).second) continue;
      if (o->seeThrough) r.material->colour = twoTextureOf(*r.material) != nullptr ? o->tint : o->linear ? linearColour(c.colour) : c.colour;
      else if (std::strstr(r.material->shaderName, "ntcolme") != nullptr) {
        if (o->ps == nullptr) o->tint = linearColour(c.colour);   // placed from its call
        r.material->colour = { o->tint[0], o->tint[1], o->tint[2], 1.0f };
        if (log) glows += str::format("\n  glow of ", reinterpret_cast<const char*>(c.header) + 16, " ", r.material->name, " colour=", o->tint[0], ",", o->tint[1], ",", o->tint[2]);
      }
      r.material->screenMask = o->screenMask;
      if (nativeMaterialLook(*r.material) != r.look) o->pose = nativePropDress(r, buildMaterial) ? 0ull : o->pose;   // shown anew, even when it stands still
      bones += c.palette.size() / 12u;
      show.push_back({ o, &c });
    }
    const size_t drawn = mf.seen.size();
    mf.seen.clear();
    for (auto r = mf.recent.begin(); r != mf.recent.end();) {
      if (r->second.empty()) {   // none for a frame
        r = mf.recent.erase(r);
      } else {
        r->second.clear();
        ++r;
      }
    }
    for (auto o = mf.objects.begin(); o != mf.objects.end();)
      if (++o->second.unseen > 256u) {
        o = mf.objects.erase(o);
      } else {
        mf.noteRecent(*o);
        ++o;
      }
    ModelRun& run = modelRun();
    const uint32_t pass = nativeFeed().pass;
    if ((pass & 63u) == 0u)   // long before the objects they name go
      for (auto m = run.memos.begin(); m != run.memos.end();)
        m = pass - m->second.used > 64u ? run.memos.erase(m) : std::next(m);
    if (log) {
      Logger::warn(str::format("[ModelSkip] calls=", run.calls, " placed from the call=", run.placed, " as before=", run.skipped, " for depth alone=", run.depth, " | drawn: first time=", run.fresh, " due=", run.due, " needed=", run.impure,
        " nothing of it shown=", run.empty, " | known=", run.memos.size()));
      std::string why;
      for (const auto& [reason, n] : run.why) why += str::format(" | ", reason, "=", n);
      if (!why.empty()) Logger::warn(str::format("[ModelSkip] draws needed", why.substr(0, 900)));
      run.why.clear();
      run.calls = run.placed = run.skipped = run.depth = run.fresh = run.due = run.impure = run.empty = 0u;
    }

    Com<ID3D11Buffer> palettes;
    uint8_t* to = nullptr;
    if (!show.empty()) {
      Com<ID3D11Device> dev;
      ctx->GetDevice(&dev);
      const CD3D11_BUFFER_DESC desc(UINT(bones * 48u), D3D11_BIND_SHADER_RESOURCE, D3D11_USAGE_DYNAMIC, D3D11_CPU_ACCESS_WRITE, D3D11_RESOURCE_MISC_BUFFER_STRUCTURED, 48u);
      if (SUCCEEDED(dev->CreateBuffer(&desc, nullptr, &palettes)))
        to = reinterpret_cast<uint8_t*>(static_cast<D3D11Buffer*>(palettes.ptr())->GetBuffer()->mapPtr(0));
    }
    if (to == nullptr)
      show.clear();
    // The 3D skybox is a small copy of the far world. It is shown at its full size, about its anchor.
    const float skyScale = RtxOptions::skyReprojectScale();
    // The game works its anchor out anew each frame, and the last bits differ. At full size that moved every model there by
    // up to a thousandth of a unit, so all of them were sent again in each frame (2026-12-29).
    static float s_skyAt[3] = {};
    if (std::any_of(s_skyAt, s_skyAt + 3, [&](const float& f) { return !(std::abs(f + skyScale * g_engineSkyMainAnchor[&f - s_skyAt]) < 0.0625f); }))
      for (int i = 0; i < 3; ++i) s_skyAt[i] = -skyScale * g_engineSkyMainAnchor[i];
    const Matrix4 fullSize(Vector4(skyScale, 0.0f, 0.0f, 0.0f), Vector4(0.0f, skyScale, 0.0f, 0.0f), Vector4(0.0f, 0.0f, skyScale, 0.0f),
                           Vector4(s_skyAt[0], s_skyAt[1], s_skyAt[2], 1.0f));
    std::vector<size_t> places(show.size());   // of its bones among all
    size_t end = 0u;
    for (size_t i = 0; i < show.size(); ++i) {
      places[i] = end;
      end += show[i].second->palette.size() * sizeof(float);
    }
    const uint32_t firstId = id + 1u;
    id += uint32_t(show.size());
    jobs::Counter packed;
    jobs::parallelFor("models.pack", jobs::Priority::CriticalPath, uint32_t(show.size()), 16u, [&](uint32_t i) {
      const auto& s = show[i];
      const size_t at = places[i];
      NativeFeed::Record& r = s.first->record;
      const std::vector<float>& palette = s.second->palette;
      const float* const b = palette.data();
      const size_t bytes = palette.size() * sizeof(float);
      r.kept = std::make_shared<DrawWorkItem>();
      r.kept->params = r.params;
      r.kept->dcs = r.dcs;
      DrawCallState& d = r.kept->dcs;
      d.cameraType = CameraType::Unknown;
      d.drawCallID = firstId + i;
      d.residentGenHash = r.look;
      DrawCallTransforms& td = d.modifyTransformData();
      setView(td);
      RasterGeometry& g = d.modifyGeometryData();
      if (g.boneIndexBuffer.defined()) {   // after its bones a vertex is in the world
        std::memcpy(to + at, b, bytes);
        g.boneMatrixBuffer = RasterBuffer(static_cast<D3D11Buffer*>(palettes.ptr())->GetBufferSlice(at), 0u, 48u, VK_FORMAT_UNDEFINED);
        SkinningData& skin = d.getSkinningStateMutable();
        skin.numBones = uint32_t(palette.size() / 12u);
        skin.numBonesPerVertex = g.numBonesPerVertex;
        skin.boneHash = XXH3_64bits(b, bytes);
        if (s.first->sky) {
          td.objectToWorld = fullSize;
          td.objectToView = td.worldToView * td.objectToWorld;
        }
      } else {                             // its one bone is its place
        td.objectToWorld = Matrix4(Vector4(b[0], b[4], b[8], 0.0f), Vector4(b[1], b[5], b[9], 0.0f), Vector4(b[2], b[6], b[10], 0.0f), Vector4(b[3], b[7], b[11], 1.0f));
        if (s.first->sky) td.objectToWorld = fullSize * td.objectToWorld;
        td.objectToView = td.worldToView * td.objectToWorld;
      }
      td.isSubViewSkybox = s.first->painted;
      const uint64_t place = XXH3_64bits_withSeed(&td.objectToWorld, sizeof(Matrix4), XXH3_64bits(b, bytes) + (s.first->painted ? 1u : 0u));
      d.residentPredictHit = std::exchange(s.first->pose, place) == place;
      d.maxZ = s.first->maxDepth;
      if (d.maxZ < 0.99f) {
        placeNearDraw(td, s.first->camera, d.maxZ, Matrix4d(td.viewToProjection), 0u);
        setView(td);   // its place is now one the main camera sees
        td.objectToView = td.worldToView * td.objectToWorld;
        d.residentPredictHit = false;   // it goes along with the view, even when its bones stand still
      }
    }, packed);
    jobs::flush(packed);
    nativeSkyNote(mf, show);
    for (const auto& s : show)
      native.push_back(&s.first->record);
    if (log)
      Logger::warn(str::format("[NativeModel] draws skipped=", drawn, " shown=", show.size(), " known=", mf.objects.size(), " | call lost=", lost, " failed=", failed,
        " | of groups, since then: skipped=", std::exchange(mf.groupSkipped, 0u), " kept=", std::exchange(mf.groupKept, 0u), " not found=", std::exchange(mf.groupLost, 0u), std::exchange(mf.lostWhat, std::string()), glows));
  }

  // The marks drawn in this frame, each where the engine put it (nativeMarkNote).
  static bool nativeMarkRecord(NativeMark& mark, uint64_t key, const NativeMaterialBuilder& buildMaterial, ID3D11DeviceContext* ctx) {
    AxisAlignedBoundingBox box;
    const size_t count = mark.vertices.size() / mark.stride;
    const auto position = [&](size_t v) { Vector3 p; std::memcpy(&p, mark.vertices.data() + v * mark.stride + mark.positionAt, 12); return p; };
    if (mark.raised) {   // drawn over its surface by a depth bias: stands out a little, as the level's own do (nativeWorldBuild)
      std::vector<Vector3> out(count);
      for (size_t t = 0; t + 2 < mark.indices.size(); t += 3) {
        const Vector3 a = position(mark.indices[t]);
        const Vector3 n = cross(position(mark.indices[t + 2]) - a, position(mark.indices[t + 1]) - a);
        for (size_t k = 0; k < 3; ++k) out[mark.indices[t + k]] += n;
      }
      for (size_t v = 0; v < count; ++v) {
        const float size = length(out[v]);
        if (!(size > 0.0f)) continue;
        const Vector3 p = position(v) + out[v] * (0.03125f / size);
        std::memcpy(mark.vertices.data() + v * mark.stride + mark.positionAt, &p, 12);
      }
    }
    for (size_t v = 0; v < count; ++v) {
      const Vector3 p = position(v);
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
      for (int c = 0; c < 3; ++c) { box.minPos[c] = std::min(box.minPos[c], p[c]); box.maxPos[c] = std::max(box.maxPos[c], p[c]); }
    }
    Com<ID3D11Device> dev;
    ctx->GetDevice(&dev);
    CD3D11_BUFFER_DESC vd(UINT(mark.vertices.size()), D3D11_BIND_VERTEX_BUFFER, D3D11_USAGE_IMMUTABLE), id(UINT(mark.indices.size() * 4u), D3D11_BIND_INDEX_BUFFER, D3D11_USAGE_IMMUTABLE);
    const D3D11_SUBRESOURCE_DATA vdata = { mark.vertices.data(), 0, 0 }, idata = { mark.indices.data(), 0, 0 };
    if (FAILED(dev->CreateBuffer(&vd, &vdata, &mark.vb)) || FAILED(dev->CreateBuffer(&id, &idata, &mark.ib))) return false;
    auto* const vb = static_cast<D3D11Buffer*>(mark.vb.ptr());
    auto* const ib = static_cast<D3D11Buffer*>(mark.ib.ptr());
    NativeFeed::Record& r = mark.record;
    r.model = NativeModelFeed::kModel;
    r.material = mark.material;
    r.vb = reinterpret_cast<uint64_t>(vb);
    r.ib = reinterpret_cast<uint64_t>(ib);
    const DxvkBufferSlice slice = vb->GetBufferSlice(0);
    RasterGeometry& g = r.dcs.modifyGeometryData();
    g.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    g.frontFace = VK_FRONT_FACE_CLOCKWISE;
    g.forceCullBit = true;
    g.positionBuffer = RasterBuffer(slice, mark.positionAt, mark.stride, VK_FORMAT_R32G32B32_SFLOAT);
    if (mark.normal != VK_FORMAT_UNDEFINED) g.normalBuffer = RasterBuffer(slice, mark.normalAt, mark.stride, mark.normal);
    if (mark.colour != VK_FORMAT_UNDEFINED) g.color0Buffer = RasterBuffer(slice, mark.colourAt, mark.stride, mark.colour);
    g.texcoordBuffer = RasterBuffer(slice, mark.uvAt, mark.stride, mark.uv);
    g.indexBuffer = RasterBuffer(ib->GetBufferSlice(0), 0u, 4u, VK_INDEX_TYPE_UINT32);
    g.vertexCount = uint32_t(count);
    g.indexCount = r.params.indexCount = uint32_t(mark.indices.size());
    g.boundingBox = box;
    r.params.instanceCount = 1;
    g.hashes = computeGeometryHashes(g, g.vertexCount);
    DrawCallState& d = r.dcs;
    d.usesVertexShader = d.usesPixelShader = true;
    d.vertexShaderInfo = d.pixelShaderInfo = ShaderProgramInfo { 4, 0 };
    d.zEnable = true;
    d.zWriteEnable = false;
    d.cameraType = CameraType::Unknown;
    const uint64_t name[2] = { 0x4E4D41524Bull, key };
    d.residentKey = d.residentIdentity = XXH64(name, sizeof(name), 0ull);
    d.residentSrcVertexBuffer = r.vb;
    d.residentSrcIndexBuffer = r.ib;
    d.modifyTransformData().stablePropId = d.residentKey;
    mark.vertices = { };
    mark.indices = { };
    return nativePropDress(r, buildMaterial);
  }
  template<typename SetView>
  static void nativeMarksSubmit(uint32_t& id, bool log, const SetView& setView, const NativeMaterialBuilder& buildMaterial, ID3D11DeviceContext* ctx, std::vector<NativeFeed::Record*>& native) {
    NativeMarkFeed& mf = nativeMarkFeed();
    const size_t drawn = mf.seen.size();
    uint32_t failed = 0u;
    for (const auto& s : mf.seen) {
      NativeMark& mark = *s.second;
      mark.seen = false;
      const bool still = mark.unseen <= 1u && std::exchange(mark.last, mark.at) == mark.at;
      mark.last = mark.at;
      mark.unseen = 0u;
      if (!std::exchange(mark.made, true)) mark.usable = nativeMarkRecord(mark, s.first, buildMaterial, ctx);
      if (!mark.usable) { ++failed; continue; }   // its draws come again from the next frame on
      NativeFeed::Record& r = mark.record;
      const bool dressed = nativeMaterialLook(*r.material) != r.look;
      if (dressed && !nativePropDress(r, buildMaterial)) { ++failed; continue; }
      r.kept = std::make_shared<DrawWorkItem>();
      r.kept->params = r.params;
      r.kept->dcs = r.dcs;
      DrawCallState& d = r.kept->dcs;
      d.drawCallID = ++id;
      d.residentGenHash = r.look;
      d.residentPredictHit = still && !dressed;
      DrawCallTransforms& td = d.modifyTransformData();
      setView(td);
      const std::array<float, 12>& m = mark.at;
      td.objectToWorld = Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f), Vector4(m[2], m[6], m[10], 0.0f), Vector4(m[3], m[7], m[11], 1.0f));
      td.objectToView = td.worldToView * td.objectToWorld;
      native.push_back(&r);
    }
    mf.seen.clear();
    for (auto m = mf.marks.begin(); m != mf.marks.end();)
      m = ++m->second.unseen > 64u ? mf.marks.erase(m) : std::next(m);
    if (!log) return;
    std::string left;
    for (const auto& l : mf.left) left += str::format("\n  left to its draws: ", l.second, "x ", l.first);
    Logger::warn(str::format("[NativeMark] in this frame=", drawn, " failed=", failed, " known=", mf.marks.size(), " | since then: draws=", mf.drawn, " new=", mf.fresh, left));
    mf.drawn = mf.fresh = 0u;
    mf.left.clear();
  }

  // The moving parts of the level drawn in this frame, each where the engine put it. One drawn for the first time gets its
  // records here, and keeps its draws until then.
  template<typename SetView>
  static void nativePartsSubmit(NativeWorldFeed& wf, const NativeWorld& w, uint32_t& id, const SetView& setView, const NativeMaterialBuilder& buildMaterial,
                                ID3D11DeviceContext* ctx, std::vector<NativeFeed::Record*>& native) {
    if (w.meshes == nullptr || w.meshes != wf.meshes)
      return;
    for (NativeWorldPart* const part : wf.partsSeen) {
      part->seen = false;
      const bool still = std::exchange(part->last, part->at) == part->at;
      const std::array<float, 12>& m = part->at;
      for (NativeFeed::Record& r : part->records) {
        const bool dressed = nativeMaterialLook(*r.material) != r.look;
        if (dressed) nativePropDress(r, buildMaterial);
        r.kept = std::make_shared<DrawWorkItem>();
        r.kept->params = r.params;
        r.kept->dcs = r.dcs;
        DrawCallState& d = r.kept->dcs;
        d.drawCallID = ++id;
        d.residentGenHash = r.look;
        d.residentPredictHit = still && !dressed;
        DrawCallTransforms& td = d.modifyTransformData();
        setView(td);
        td.objectToWorld = Matrix4(Vector4(m[0], m[4], m[8], 0.0f), Vector4(m[1], m[5], m[9], 0.0f), Vector4(m[2], m[6], m[10], 0.0f), Vector4(m[3], m[7], m[11], 1.0f));
        td.objectToView = td.worldToView * td.objectToWorld;
        native.push_back(&r);
      }
    }
    wf.partsSeen.clear();
    std::deque<NativeWorldPart> fresh;
    {
      NativePartNotes& notes = nativePartNotes();
      std::lock_guard<std::mutex> lk(notes.mu);
      for (auto& p : notes.parts) {
        if (p.second.taken) continue;
        p.second.taken = true;
        if (p.second.count == 0u || p.second.count > 0xFFFFu || wf.parts.size() + fresh.size() >= 0xFFFFu) continue;
        fresh.emplace_back();
        fresh.back().model = p.first.first;
        fresh.back().entity = p.first.second;
        fresh.back().first = p.second.first;
        fresh.back().count = p.second.count;
      }
    }
    for (NativeWorldPart& p : fresh) {
      wf.parts.push_back(std::move(p));
      nativeWorldBuild(wf, w, ctx, buildMaterial, &wf.parts.back());
    }
  }

  // What one frame of the game gives the scene. Written by the game's thread, then the render thread's alone.
  struct D3D11Rtx::FramePacket {
    // What to do.
    std::vector<uint64_t> release;           // objects the scene must let go of first: they changed or left
    bool releaseAll = false;
    std::vector<std::shared_ptr<DrawWorkItem>> items;
    std::vector<std::shared_ptr<CardDraw>> cards;   // particles, by when they were drawn
    jobs::Counter cardsMade;
    DrawCallState viewer;                    // brings the camera
    bool hasViewer = false;
    float gameTime = 0.0f;
    // The answers, for nativeSettle. The game's thread may read them once `done` is set.
    std::vector<uint8_t> served;             // the scene had it, unchanged
    std::vector<uint8_t> held;               // and keeps it by itself from now on
    std::vector<uint64_t> lost;              // held ones it had to drop
    std::atomic<bool> done { false };
    // For the game's thread. The render thread must not follow these pointers.
    std::vector<NativeFeed::Record*> from;   // whose item it is, null for one that the scene never holds
    uint32_t level = 0u;                     // of NativeFeed: the records of another are gone
    uint32_t number = 0u;                    // see Record::sent
    int64_t listUs = 0, sceneUs = 0;
  };

  static void batchCards(RtxContext* ctx, D3D11Rtx::FramePacket& packet, std::vector<SceneManager::ShardedDrawBatchItem>& batch);
  static void commitCards(RtxContext* ctx, D3D11Rtx::FramePacket& packet);

  // The render thread's half: the scene is its own, so it needs no locks and nobody waits for it.
  static void renderFramePacket(RtxContext* ctx, D3D11Rtx::FramePacket& packet) {
    const auto t0 = std::chrono::steady_clock::now();
    SceneManager& scene = ctx->getCommonObjects()->getSceneManager();
    std::vector<SceneManager::ShardedDrawBatchItem> batch;
    batch.reserve(packet.items.size());
    for (const auto& item : packet.items)
      batch.push_back(SceneManager::ShardedDrawBatchItem { &item->dcs, &item->p2b });
    if (packet.gameTime != 0.0f)
      scene.setEngineGameTime(packet.gameTime);
    if (packet.releaseAll) {
      scene.releaseAllResident();
      scene.takeLostResident();
    }
    for (const uint64_t key : packet.release)
      scene.releaseResident(key);
    batchCards(ctx, packet, batch);
    // Also without an object: it keeps the held ones.
    scene.processDeferredDrawBatch(batch);
    if (packet.hasViewer)
      scene.getCameraManager().processCameraData(packet.viewer);
    packet.served.resize(packet.items.size());
    for (size_t i = 0; i < packet.items.size(); ++i) {
      DrawWorkItem& item = *packet.items[i];
      packet.served[i] = item.p2b.route == ShardedDrawInfo::Route::kResidentServed ? 1u : 0u;
      if (packet.served[i] == 0u)
        ctx->commitGeometryToRT(item.params, item.dcs, &item.p2b);
    }
    commitCards(ctx, packet);
    ctx->getCommonObjects()->metaGeometryUtils().flushInterleave(ctx);
    packet.lost = scene.takeLostResident();   // before the holds: a release above counts as lost too
    packet.held.resize(packet.items.size());
    for (size_t i = 0; i < packet.items.size(); ++i)
      packet.held[i] = packet.served[i] != 0u && packet.from[i] != nullptr && scene.holdResident(packet.items[i]->dcs.residentKey) ? 1u : 0u;
    scene.freeLater(std::make_shared<decltype(packet.items)>(std::move(packet.items)));
    packet.sceneUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    packet.done.store(true, std::memory_order_release);
  }

  // The answers of a finished packet. What the scene has already and found unchanged it holds from now on: it is not shown
  // again until it changes. A record that changed or was shown again since then waits for a later packet's answer.
  static void nativeSettle(const D3D11Rtx::FramePacket& packet, size_t inFlight) {
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    uint32_t changed = 0u;
    if (packet.level == nf.level) {
      for (const uint64_t key : packet.lost) {   // a freed buffer, or a cleared scene
        const auto r = nf.byKey.find(key);
        if (r == nf.byKey.end() || !r->second->held) continue;
        r->second->held = false;
        --nf.nHeld;
        if (r->second->where != nullptr && !std::exchange(r->second->queued, true)) nf.work.push_back(r->second);
      }
      for (size_t i = 0; i < packet.served.size(); ++i) {
        changed += packet.served[i] == 0u ? 1u : 0u;
        NativeFeed::Record* const r = packet.from[i];
        if (r == nullptr || r->sent != packet.number)
          continue;
        r->sent = 0u;
        if (packet.held[i] != 0u) {
          nf.nHeld += r->held ? 0u : 1u;
          r->held = true;
        }
        r->queued = !r->held;
      }
    }
    nf.work.erase(std::remove_if(nf.work.begin(), nf.work.end(), [](const NativeFeed::Record* r) { return !r->queued; }), nf.work.end());

    // [NativeCost]: x100 packets the render thread still had when the game was at its next. 0: the render thread is idle by then.
    static int64_t s_listUs = 0, s_sceneUs = 0;
    static uint32_t s_frames = 0, s_changed = 0;
    static size_t s_inFlight = 0;
    s_inFlight += inFlight;
    s_listUs += packet.listUs;
    s_sceneUs += packet.sceneUs;
    s_changed += changed;
    if (++s_frames < 256u)
      return;
    Logger::warn(str::format("[NativeCost] shown=", nf.nHeld + nf.work.size(), " held=", nf.nHeld, " changed=", s_changed, " in ", s_frames,
      " frames | per frame, game's thread: listUs=", s_listUs / s_frames, " | render thread: sceneUs=", s_sceneUs / s_frames,
      " | in flight x100=", s_inFlight * 100u / s_frames));
    static auto s_since = std::chrono::steady_clock::now();
    const auto now = std::chrono::steady_clock::now();
    jobs::logStats(std::chrono::duration<double>(now - std::exchange(s_since, now)).count(), s_frames);
    static bool s_tested = false;   // here, not at launch: live.conf is not read yet then
    if (RtxOptions::Jobs::selfTest() && !std::exchange(s_tested, true))
      jobs::selfTest();
    s_listUs = s_sceneUs = 0;
    s_frames = s_changed = 0;
    s_inFlight = 0;
  }

  // N2 and N3: every prop of the engine's list that has not faded out is in the scene from its own record, whether this
  // view needs it or not: a shadow or a reflection may. A draw of one adds nothing and is dropped.
  // Always at its best detail level. The engine swaps levels in one frame, and a player who walks about at such a distance
  // makes the prop pop to and fro (2026-12-26: 2,381 times in 25 s, a sign beside the player among them). Tracing the best
  // level costs little, and the scene is spared the swap: a new object without a past, and a new BLAS.
  static void nativePropsSubmit(uint32_t frame, const NativeMaterialBuilder& buildMaterial, void (*keepUnseen)(DrawCallState&),
                                ID3D11DeviceContext* ctx, D3D11Rtx::FramePacket& packet) {
    NativeFeed& nf = nativeFeed();
    std::lock_guard<std::mutex> lk(nf.mu);
    nf.begin(frame);
    if (!NativePropOptions::nativeStaticProps() || nf.props.empty()) {
      packet.releaseAll = true;
      nf.fresh = true;
      return;
    }

    const bool log = (nf.pass & 0xFFu) == 0u;
    NativeWorldFeed& wf = nativeWorldFeed();
    NativeWorld world;
    if (!nativeWorld(world)) {
      if (!wf.records.empty() || !wf.parts.empty()) nf.fresh = true;
      wf = NativeWorldFeed();   // between levels: its materials go with the level
    } else if (world.meshes != wf.meshes || world.vertices.buffer != wf.vertices.ptr()) {
      nativeWorldBuild(wf, world, ctx, buildMaterial);
      nf.fresh = true;
    }

    // The next frames show it to the scene, until the scene holds it.
    const auto queue = [&](NativeFeed::Record& r) {
      if (r.held || r.sent != 0u)   // one on its way there may be held by now
        packet.release.push_back(r.dcs.residentKey);
      nf.nHeld -= r.held ? 1u : 0u;
      r.held = false;
      r.sent = 0u;
      if (!r.queued) {
        r.queued = true;
        nf.work.push_back(&r);
      }
    };
    const auto enrol = [&](NativeFeed::Record& r) {
      r.enrolled = true;
      nf.byKey[r.dcs.residentKey] = &r;
      NativeFeed::Look& l = nf.looks[r.material->state];
      if (l.material == nullptr) {
        l.material = r.material;
        l.look = r.look;
      }
      l.users.push_back(&r);
    };
    if (nf.fresh) {
      nf.fresh = false;
      ++nf.level;   // packets still on their way name records that are gone or start over
      nativeModelFeed().seen.clear();
      nativeModelFeed().objects.clear();
      nativeModelFeed().recent.clear();
      nativeModelFeed().skyParts.clear();
      modelRun().memos.clear();
      packet.releaseAll = true;
      nf.work.clear(); nf.byKey.clear(); nf.looks.clear();
      nf.nHeld = 0u;
      nf.gone = 0.0f;   // look at every prop
      nf.shown.assign(nf.props.size(), uint8_t(0));
      for (NativeFeed::Ship& s : nf.ships) s.here = false;
      const auto forget = [](NativeFeed::Record& r) {
        r.enrolled = r.relist = r.moved = r.queued = r.held = false;
        r.sent = 0u;
        r.placed.clear();
        r.kept.reset();
      };
      for (auto& r : nf.records) {
        forget(r.second);
        r.second.where = nullptr;
      }
      for (NativeFeed::Record& r : wf.records) {
        forget(r);
        enrol(r);
        r.moved = true;
        queue(r);
      }
    }
    for (auto& l : nf.looks) {
      const uint64_t look = nativeMaterialLook(*l.second.material);
      if (look == l.second.look) continue;
      l.second.look = look;
      for (NativeFeed::Record* r : l.second.users)
        if (r->where != nullptr) queue(*r);
    }
    if (log) {
      EnginePlaces& ep = g_enginePlaces;
      std::lock_guard<std::mutex> lkPlaces(ep.mu);
      Logger::warn(str::format("[NativePlaces] objects=", ep.tracks.size(), " places noted=", ep.noted, " again in one frame=", ep.again, " elsewhere=", std::exchange(g_enginePlaceClashes, 0u),
        " | moving instances: named=", ep.found, " first seen=", ep.fresh, " not in the engine's list=", ep.unknown));
      ep.noted = ep.again = ep.found = ep.fresh = ep.unknown = 0u;
    }
    const auto recordOf = [&](const NativeFeed::Part& part, uint8_t skin, int ship) -> NativeFeed::Record& {
      NativeFeed::Record& r = nf.records[{ part.id, skin, ship }];
      if (!r.tried) {
        r.tried = true;
        r.model = part.model;
        r.skin = skin;
        r.ship = ship;
        // The dome has no mesh with normals. A strip of lights on a catwalk has none either, but the catwalk does.
        const std::vector<NativeFeed::Part>& parts = nf.partsOf[size_t(part.model)];
        const bool bareSolid = std::any_of(parts.begin(), parts.end(), [&](const NativeFeed::Part& other) {
          const NativeMeshEntry e = nativePropMesh(nf, other, skin);
          return e.mesh != nullptr && e.mesh->known();
        });
        r.usable = nativeMeshRecord(nativePropMesh(nf, part, skin), uint64_t(ship + 1) << 32 | uint32_t(part.id), skin, r, buildMaterial, nullptr, nullptr, bareSolid);
        if (!r.usable)   // the scene goes without it
          Logger::warn(str::format("[NativeFeed] no record: ", static_cast<const char*>(nf.src[nf.byModel[size_t(part.model)][0]].model) + 4, " lod=", part.lod, " skin=", uint32_t(skin),
            nativeMeshWhy(nativePropMesh(nf, part, skin))));
      }
      return r;
    };
    // How much of a prop has records (NativeFeed::whole).
    const auto isWhole = [&](const NativeFeed::Prop& p) {
      const auto w = nf.whole.emplace(std::make_pair(p.model, p.skin), uint8_t(2u));
      if (w.second) {
        const std::vector<NativeFeed::Part>& parts = nf.partsOf[size_t(p.model)];
        uint32_t with = 0u, without = 0u;
        for (const NativeFeed::Part& part : parts) {
          if (part.lod != parts.front().lod) continue;
          const bool usable = recordOf(part, p.skin, p.ship).usable;
          nf.usable[{ part.id, p.skin }] = usable;
          ++(usable ? with : without);
        }
        w.first->second = uint8_t(with == 0u ? 0u : without != 0u ? 1u : 2u);
      }
      return w.first->second;
    };

    std::vector<NativeFeed::Record*> native;
    uint32_t nLooked = 0, nMoved = 0, nDressed = 0;
    DrawCallTransforms view;
    const bool inView = nativeEngineView(nf, view);
    if (inView) {
      uint32_t id = 0u;
      const auto setView = [&view](DrawCallTransforms& td) {
        td.worldToView = td.objectToView = view.worldToView;
        td.viewToProjection = view.viewToProjection;
        td.worldToViewPathId = view.worldToViewPathId;
        td.viewportWidth = view.viewportWidth;
        td.viewportHeight = view.viewportHeight;
      };
      setView(nf.viewer.modifyTransformData());
      for (const NativeWorldPart* const part : wf.partsSeen) {   // the ships drawn in this frame, and where
        const int number = part->model[4] == '*' ? std::atoi(reinterpret_cast<const char*>(part->model) + 5) : 0;
        for (NativeFeed::Ship& s : nf.ships) {
          if (s.number != number) continue;
          s.at = part->at;
          s.seen = nf.pass;
        }
      }
      nativeModelsSubmit(id, log, setView, buildMaterial, keepUnseen, ctx, native);
      nativeMarksSubmit(id, log, setView, buildMaterial, ctx, native);
      nativePartsSubmit(wf, world, id, setView, buildMaterial, ctx, native);
      Vector3 cam;   // this frame's own: g_engineMainCamOrigin stands still while the 3D sky is out of view
      for (int c = 0; c < 3; ++c)
        cam[c] = -(view.worldToView[c][0] * view.worldToView[3][0] + view.worldToView[c][1] * view.worldToView[3][1] + view.worldToView[c][2] * view.worldToView[3][2]);
      // A prop has faded out at 1.1 times its fade distance (isSurfaceClipped), so it comes and goes unseen.
      nativePropZoomFor(cam);
      const float gone = 1.1f * tf2::g_propFadeScale.load(std::memory_order_relaxed);
      std::vector<int> look;   // props that may have come or gone
      const float went = length(cam - nf.lastCam);
      nf.lastCam = cam;
      if (std::isfinite(went)) nf.travelled += went;
      else nf.gone = 0.0f;   // a broken camera: look at every prop again, or none would ever be due
      if (gone != nf.gone) {
        nf.gone = gone;
        nf.due = {};
        look.resize(nf.props.size());
        for (size_t i = 0; i < look.size(); ++i) look[i] = int(i);
      }
      for (; !nf.due.empty() && nf.due.top().first <= nf.travelled; nf.due.pop())
        look.push_back(nf.due.top().second);
      nLooked = uint32_t(look.size());
      std::vector<NativeFeed::Record*> relist;
      // `moved`: it stands elsewhere than the scene has it.
      const auto show = [&](int i, bool in, bool moved) {
        const NativeFeed::Prop& p = nf.props[size_t(i)];
        if (nf.shown[size_t(i)] != uint8_t(in)) {
          nf.shown[size_t(i)] = uint8_t(in);
          ++nf.changes[i];
        } else if (!in || !moved) {
          return;
        }
        const std::vector<NativeFeed::Part>& parts = nf.partsOf[size_t(p.model)];
        for (const NativeFeed::Part& part : parts) {
          if (part.lod != parts.front().lod) continue;
          NativeFeed::Record& r = recordOf(part, p.skin, p.ship);
          if (!r.usable || r.relist) continue;
          r.relist = true;
          relist.push_back(&r);
        }
      };
      for (const int i : look) {
        const NativeFeed::Prop& p = nf.props[size_t(i)];
        if (p.ship >= 0 || nf.partsOf[size_t(p.model)].empty()) continue;
        const float left = p.fade * gone - length(p.pos - cam);
        nf.due.push({ nf.travelled + std::abs(double(left)), i });
        show(i, left > 0.0f && isWhole(p) != 0u, false);
      }
      // A ship's props are there while the ship is: in the frames that draw it, like its hull.
      for (NativeFeed::Ship& s : nf.ships) {
        const bool here = s.seen == nf.pass;
        const bool moved = here && s.at != s.last;
        if (here == s.here && !moved && went == 0.0f && look.empty()) continue;
        s.here = here;
        const Matrix4 at = NativeFeed::Ship::matrix(s.at);
        for (const int i : s.props) {
          const NativeFeed::Prop& p = nf.props[size_t(i)];
          if (nf.partsOf[size_t(p.model)].empty()) continue;
          show(i, here && p.fade * gone > length((at * p.m)[3].xyz() - cam) && isWhole(p) != 0u, moved);
        }
      }
      for (NativeFeed::Record* const r : relist) {
        r->relist = false;
        if (!r->enrolled) enrol(*r);
        std::vector<Matrix4> where, before;
        std::vector<float> fades;
        const NativeFeed::Ship* const ship = r->ship >= 0 ? &nf.ships[size_t(r->ship)] : nullptr;
        const Matrix4 now = ship != nullptr ? NativeFeed::Ship::matrix(ship->at) : Matrix4();
        const Matrix4 last = ship != nullptr ? NativeFeed::Ship::matrix(ship->last) : Matrix4();
        // The levels have props that stand twice in the same place. The scene makes one object of them, so it never had as
        // many as it was given, and took the whole record for changed in every frame.
        std::unordered_map<uint64_t, size_t> at;
        r->placed.clear();
        for (const int i : nf.byModel[size_t(r->model)]) {
          const NativeFeed::Prop& p = nf.props[size_t(i)];
          if (p.skin != r->skin || p.ship != r->ship || nf.shown[size_t(i)] == 0u) continue;
          const auto first = at.emplace(XXH64(&p.m, sizeof(p.m), 0ull), where.size());
          if (!first.second) {
            fades[first.first->second] = std::max(fades[first.first->second], p.fade);
            continue;
          }
          r->placed.push_back(i);
          where.push_back(ship != nullptr ? now * p.m : p.m);
          if (ship != nullptr) before.push_back(last * p.m);
          fades.push_back(p.fade);
        }
        queue(*r);   // lets go of it, also when nothing is left of it
        r->moved = true;
        r->where = where.empty() ? nullptr : std::make_shared<const std::vector<Matrix4>>(std::move(where));
        r->fades = fades.empty() ? nullptr : std::make_shared<const std::vector<float>>(std::move(fades));
        r->before = before.empty() ? nullptr : std::make_shared<const std::vector<Matrix4>>(std::move(before));
      }
      for (NativeFeed::Ship& s : nf.ships)
        if (s.here) s.last = s.at;
      nf.work.erase(std::remove_if(nf.work.begin(), nf.work.end(), [](NativeFeed::Record* r) {
        if (r->where == nullptr) r->queued = false;
        return !r->queued;
      }), nf.work.end());
      std::vector<uint8_t> fresh(nf.work.size());   // 1: moved, 2: dressed
      for (size_t i = 0; i < nf.work.size(); ++i) {
        NativeFeed::Record& r = *nf.work[i];
        if (nativeMaterialLook(*r.material) != r.look) {
          fresh[i] |= nativePropDress(r, buildMaterial) ? 2u : 0u;
          ++nDressed;
        }
        const bool moved = std::exchange(r.moved, false);
        fresh[i] |= moved ? 1u : 0u;
        nMoved += moved ? 1u : 0u;
      }
      const uint32_t firstId = id + 1u;
      id += uint32_t(nf.work.size());
      jobs::Counter packed;
      jobs::parallelFor("props.pack", jobs::Priority::CriticalPath, uint32_t(nf.work.size()), 16u, [&](uint32_t i) {
        NativeFeed::Record& r = *nf.work[i];
        r.kept = std::make_shared<DrawWorkItem>();
        r.kept->params = r.params;
        r.kept->dcs = r.dcs;
        DrawWorkItem& it = *r.kept;
        it.dcs.cameraType = CameraType::Unknown;
        it.dcs.drawCallID = firstId + i;
        it.dcs.residentGenHash = r.look;
        it.dcs.residentPredictHit = fresh[i] == 0u;   // the resident scene keeps it as it is
        DrawCallTransforms& td = it.dcs.modifyTransformData();
        setView(td);
        td.instancesToObject = r.where;
        td.prevInstancesToObjectOwner = (fresh[i] & 1u) != 0u && r.before != nullptr ? r.before : r.where;   // the scene finds each by it
        td.prevInstancesToObject = td.prevInstancesToObjectOwner.get();
        td.instancesFadeDistance = r.fades;
      }, packed);
      jobs::flush(packed);
      native.insert(native.end(), nf.work.begin(), nf.work.end());
      packet.viewer = nf.viewer;
      packet.hasViewer = true;
    }
    packet.level = nf.level;
    if (++nf.packets == 0u) ++nf.packets;   // 0 is "not on its way"
    packet.number = nf.packets;
    packet.gameTime = std::exchange(wf.gameTime, 0.0f);
    packet.items.reserve(native.size());
    packet.from.reserve(native.size());
    for (NativeFeed::Record* const r : native) {
      const bool holds = r->model != NativeModelFeed::kModel;
      packet.items.push_back(std::move(r->kept));
      packet.from.push_back(holds ? r : nullptr);
      if (holds) r->sent = packet.number;
    }
    if (log) {
      Logger::warn(str::format("[NativeWorld] pieces=", wf.records.size(), " engine draws skipped=", wf.skipped, " indices not readable=", wf.unread));
      Logger::warn(str::format("[NativeWorld] moving parts known=", wf.parts.size(), " placed from their calls=", wf.partPlaced, " engine draws skipped=", wf.partSkipped, " elsewhere=", wf.partLost));
      wf.partPlaced = wf.skipped = wf.unread = wf.partSkipped = wf.partLost = 0u;
    }
    if (log)
      Logger::warn(str::format("[NativeFeed] f=", frame, " zoom=", tf2::g_propFadeScale.load(std::memory_order_relaxed), " props=", nf.props.size(), " records=", nf.records.size(),
        " | held=", nf.nHeld, " shown to the scene=", native.size(), " moved=", nMoved, " dressed=", nDressed, " distances checked=", nLooked, " camera=", inView,
        " | engine draws skipped=", nf.nSkipped, " prepass=", nf.nCov, " noTarget=", nf.nNoRt,
        " | ships here=", std::count_if(nf.ships.begin(), nf.ships.end(), [](const NativeFeed::Ship& s) { return s.here; }), " of ", nf.ships.size(),
        " props on them=", std::count_if(nf.props.begin(), nf.props.end(), [&](const NativeFeed::Prop& p) { return p.ship >= 0 && nf.shown[size_t(&p - nf.props.data())] != 0u; })));
    nf.nCov = nf.nNoRt = nf.nSkipped = 0;
    if (log) {   // standing still, nothing may change: whatever does is what pops
      uint32_t total = 0, most = 0;
      int worst = -1;
      for (const auto& c : nf.changes) {
        total += c.second;
        if (c.second > most) { most = c.second; worst = c.first; }
      }
      if (worst >= 0)
        Logger::warn(str::format("[NativeFeed] changed: props=", nf.changes.size(), " times=", total, " most=", most, " ",
          static_cast<const char*>(nf.src[worst].model) + 4, " at ", nf.props[size_t(worst)].pos, " shown=", uint32_t(nf.shown[size_t(worst)])));
      nf.changes.clear();
    }
    nativeModelFeed().seen.clear();
    ++nf.pass;
  }

  // The frame's two stages. The game's thread reads the engine into a packet (nativePropsSubmit); the render thread then
  // updates the scene from it, on all workers, while the game is already at its next frame. Nobody waits here. Only the
  // render thread touches the scene: the game's wishes go there in the packet, and the answers come back in it when it is
  // done, a frame or two later.
  void D3D11Rtx::flushGeometryBatch() {
    if (!m_remixActiveThisFrame.load(std::memory_order_acquire)) {
      m_cardDraws.clear();
      return;
    }
    while (!m_framePackets.empty() && m_framePackets.front()->done.load(std::memory_order_acquire)) {
      nativeSettle(*m_framePackets.front(), m_framePackets.size() - 1u);
      m_framePackets.pop_front();
    }

    if (RtxOptions::Jobs::workers() != 0u)
      jobs::setWidth(RtxOptions::Jobs::workers());

    const auto t0 = std::chrono::steady_clock::now();
    const auto packet = std::make_shared<FramePacket>();
    nativePropsSubmit(gameFrame(),
      std::bind(&nativeMaterialBuild<MatSnapshot, D3D11Rtx, decltype(&D3D11Rtx::FillMaterialData)>, this, &D3D11Rtx::FillMaterialData, m_context,
                m_context->m_device.ptr(), getDefaultSampler(), std::placeholders::_1, std::placeholders::_2),
      [](DrawCallState& d) { d.setCategory(InstanceCategories::IgnoreAntiCulling, true); }, m_context, *packet);
    packet->listUs = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
    if (std::exchange(nativeModelFeed().skyChanged, false))
      m_context->EmitCs([sky = std::move(nativeModelFeed().sky)](DxvkContext* ctx) mutable { static_cast<RtxContext*>(ctx)->setSkyModels(std::move(sky)); });
    packet->cards = std::move(m_cardDraws);
    m_cardDraws.clear();
    // Not a job for each when it is drawn: waking a worker took this thread longer than the draw did.
    // Do not join draws that look the same into one mesh: 1 ms less here, but primary rays cost the GPU 0.5-1 ms more (2026-12-29).
    jobs::parallelFor("cards.make", jobs::Priority::RenderPath, uint32_t(packet->cards.size()), 8u,
      [packet = packet.get(), device = m_context->m_device.ptr()](uint32_t i) { makeCardDraw(*packet->cards[i], device); }, packet->cardsMade);
    m_framePackets.push_back(packet);
    m_context->EmitCs([packet](DxvkContext* ctx) {
      renderFramePacket(static_cast<RtxContext*>(ctx), *packet);
    });
  }

  // What the engine's own shaders do with two textures Remix would multiply into albedo
  // (read out of the shipped prop shaders, 2026-12-23):
  //   cloudMaskTexture  a moving cloud shadow. Sampled by WORLD position through
  //                     c_cloudRel* and multiplied into the sun's colour, never albedo.
  //   cavityTexture     on model shaders (g_modelInst) scales the specular term only. On
  //                     grass it averages 5% bright, so as albedo it painted it black.
  // World (BSP) shaders keep their cavity: they were read separately and do scale colour.
  // Free functions on purpose: a new block inside FillMaterialData can rename its
  // thread_locals, which a live patch cannot survive.
  static void dropNonAlbedoTextures(TextureRef& cloudMask, TextureRef& cavity, const D3D11CommonShader* psc) {
    if (psc == nullptr) return;
    if (cloudMask.isValid() && psc->ReadsCBField("CBufCommonPerCamera", "c_cloudRelConst"))
      cloudMask = TextureRef();
    if (cavity.isValid() && psc->FindResourceSlot("g_modelInst") != UINT32_MAX)
      cavity = TextureRef();
  }

  // A slot the shader does not declare still holds whatever an earlier draw bound.
  // Without reflection data, every slot is allowed.
  static bool psMaySample(const D3D11PixelShader* ps, uint32_t slot) {
    const D3D11CommonShader* cs = ps != nullptr ? ps->GetCommonShader() : nullptr;
    return cs == nullptr || cs->DeclaresResourceAtSlot(slot) || cs->GetResourceNamesAndSlots().empty();
  }

  // The engine's particle material, whether its cards arrive as points or as finished triangles.
  static bool psIsSpriteCard(const D3D11PixelShader* ps) {
    const D3D11CommonShader* cs = ps != nullptr ? ps->GetCommonShader() : nullptr;
    return cs != nullptr && cs->FindCBuffer("CBufSpriteCard") != nullptr;
  }

  // The game's heat haze: it samples the finished picture behind it (RefractTexture)
  // at an offset and outputs that, so it has no surface of its own. As geometry it
  // became a solid card (2026-12-24, dark squares in the sky). Refraction that also
  // tints or reflects is glass or water, and stays.
  // captureHeatHaze records how it bends the picture instead.
  static bool psOnlyBendsBackground(const D3D11PixelShader* ps) {
    const D3D11CommonShader* cs = ps != nullptr ? ps->GetCommonShader() : nullptr;
    return cs != nullptr
        && cs->FindResourceSlot("RefractTexture")     != UINT32_MAX
        && cs->FindResourceSlot("RefractTintTexture") == UINT32_MAX
        && cs->FindResourceSlot("EnvmapTexture")      == UINT32_MAX;
  }

  // Model shaders multiply the albedo sample by c_albedoTint, in linear space, which is
  // where the texture stage runs for sRGB textures. The stage would tint emissive as well,
  // which the engine does not, so materials with an emissive texture are left alone.
  // Returns the factor as packed ARGB; opaque white = no tint.
  template<typename Snap>
  static uint32_t engineAlbedoTint(const Snap& snap, const D3D11CommonShader* psc, bool hasEmissive) {
    // World shaders do the same (PS 53a4b67a). Those with no normal map are unlit and carry their tint elsewhere.
    if (psc == nullptr || hasEmissive || (psc->FindResourceSlot("g_modelInst") == UINT32_MAX
        && psc->FindResourceSlot("normalTexture") == UINT32_MAX)) return 0xFFFFFFFFu;
    const auto loc = psc->FindCBField("CBufUberStatic", "c_albedoTint");
    if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return 0xFFFFFFFFu;
    const uint8_t* base = snap.cbBase(loc->slot);
    const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
    float t[3];
    if (base == nullptr || at + sizeof(t) > snap.cbByteWidth(loc->slot)) return 0xFFFFFFFFu;
    std::memcpy(t, base + at, sizeof(t));
    uint32_t packed = 0xFFu;
    for (float c : t) {
      if (!(c >= 0.0f && c <= 1.0f)) return 0xFFFFFFFFu;   // the factor is 8-bit unorm; ponytail: tints above 1 are not applied
      packed = (packed << 8) | uint32_t(std::lround(c * 255.0f));
    }
    return packed;
  }

  // c_opacity of a running water sheet, in the alpha of the packed factor the surface carries.
  // opaque_surface_material_interaction.slangh reads it for that material only.
  template<typename Snap>
  static uint32_t withWaterOpacity(uint32_t factor, const Snap& snap, const D3D11CommonShader* psc) {
    if (psc == nullptr || (psc->FindResourceSlot("layerBlendTexture") == UINT32_MAX
        && (psc->FindResourceSlot("uvDistortionTexture") == UINT32_MAX || psc->FindResourceSlot("uvDistortion2Texture") == UINT32_MAX))) return factor;
    const auto loc = psc->FindCBField("CBufUberStatic", "c_opacity");
    if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return factor;
    const uint8_t* base = snap.cbBase(loc->slot);
    const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
    float v = 1.0f;
    if (base == nullptr || at + sizeof(float) > snap.cbByteWidth(loc->slot)) return factor;
    std::memcpy(&v, base + at, sizeof(float));
    return std::isfinite(v) ? (factor & 0x00FFFFFFu) | (uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 255.0f)) << 24) : factor;
  }

  // A blended surface that does not flow but has a layerBlendTexture (PS 278fe1da, the glowing trim
  // behind the lobby's START door). Same opacity as the layer-blend sheet in rtx_uv_distortion.h,
  // so it goes in as one with no flow. The entry also keeps it from being hidden as a sky cloud.
  template<typename Snap>
  static void captureLayerBlend(const Snap& snap, const D3D11CommonShader* psc,
                                Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail) {
    const auto ramp = psc->FindCBField("CBufUberStatic", "c_layerBlendRamp");
    if (!ramp || !ramp->used || ramp->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT || snap.omCbState == nullptr) return;
    D3D11_BLEND_DESC1 state = {};
    snap.omCbState->GetDesc1(&state);
    if (!state.RenderTarget[0].BlendEnable) return;
    const uint32_t slot = psc->FindResourceSlot("layerBlendTexture");
    auto* srv = slot < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[slot].ptr() : nullptr;
    if (srv == nullptr || srv->GetResourceType() != D3D11_RESOURCE_DIMENSION_TEXTURE2D) return;
    const uint8_t* base = snap.cbBase(ramp->slot);
    const size_t at = size_t(snap.ps.constantBuffers[ramp->slot].constantOffset) * 16 + ramp->offset;
    if (base == nullptr || at + sizeof(float) > snap.cbByteWidth(ramp->slot)) return;
    UvDistortion d = {};
    d.uv1X[0] = d.uv1Y[1] = d.uv2X[0] = d.uv2Y[1] = d.uv3X[0] = d.uv3Y[1] = 1.0f;
    std::memcpy(&d.intensity2[0], base + at, sizeof(float));
    // Frosted glass (PS 53a4b67a, e7c4234a, 32cc66ae) blends to a second albedo and has an opacity mask.
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* v = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return v != nullptr && v->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? v->GetImageView() : Rc<DxvkImageView>();
    };
    const Rc<DxvkImageView> mask = view("opacityMultiplyTexture");
    const Rc<DxvkImageView> albedo2 = view("albedo2Texture");
    const bool twoLayers = mask != nullptr && albedo2 != nullptr;
    d.intensity2[1] = twoLayers ? -512.0f : -1024.0f;
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion2 = TextureRef(srv->GetImageView());
    distortion = twoLayers ? TextureRef(mask) : distortion2;
    detail = twoLayers ? TextureRef(albedo2) : TextureRef();   // ponytail: its own detailTexture has no slot left
  }

  // The game's unlit blended sheets (clouds, mist, waterfalls, haze; PS 102b2a1d, 8bcd6129): no normal
  // map and no lights in the shader, which writes, blended ONE + INV_SRC_ALPHA,
  //   colour  = limit(albedo * c_albedoTint * vertexColour) + emissive
  //   opacity = albedo.a * opacityMultiplyTexture * vertexAlpha * c_opacity
  //           * saturate(distance * DistanceFadeScale + Bias) * max(0, lerp(Inner, Outer, (1-|N.V|)^Exponent))
  // Goes in as a UvDistortion entry marked -2048; rtx_uv_distortion.h says what is where.
  static bool drawsUnlitSheet(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    if (blend == nullptr || psc->FindResourceSlot("normalTexture") != UINT32_MAX
        || !psc->ReadsCBField("CBufUberStatic", "c_albedoTint")) return false;
    // Some take their coordinates as they come (PS 785e832d). Those look like the game's screen
    // and panel UI, which is the one kind that is never fogged.
    if (!psc->ReadsCBField("CBufUberStatic", "c_uv1RotScaleX") && !psc->ReadsCBField("CBufUberStatic", "c_fogColorFactor")) return false;
    D3D11_BLEND_DESC1 state = {};
    blend->GetDesc1(&state);
    const auto& rt = state.RenderTarget[0];
    return rt.BlendEnable && rt.SrcBlend == D3D11_BLEND_ONE && rt.DestBlend == D3D11_BLEND_INV_SRC_ALPHA;
  }

  // The same formula blended ONE + ONE, without fades: the flames of engines (PS e89bfdfa, 09e68729). Those with fades are
  // engineAdditiveFade's. The colour is read at the mesh's own coordinates and only the opacity mask at uv1, which makes the
  // flame flicker: it hardly changes across the flame, only with time.
  static bool drawsAdditiveSheet(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    if (psc == nullptr || blend == nullptr || psc->FindResourceSlot("albedoTexture") == UINT32_MAX
        || psc->FindResourceSlot("normalTexture") != UINT32_MAX || psc->FindResourceSlot("emissiveTexture") != UINT32_MAX
        || psc->FindResourceSlot("uvDistortionTexture") != UINT32_MAX || psc->FindResourceSlot("layerBlendTexture") != UINT32_MAX
        || !psc->ReadsCBField("CBufUberStatic", "c_albedoTint")
        || psc->ReadsCBField("CBufUberStatic", "c_alphaDistanceFadeScale") || psc->ReadsCBField("CBufUberStatic", "c_alphaEdgeFadeExponent")) return false;
    D3D11_BLEND_DESC1 state = {};
    blend->GetDesc1(&state);
    const auto& rt = state.RenderTarget[0];
    return rt.BlendEnable && rt.BlendOp == D3D11_BLEND_OP_ADD && rt.SrcBlend == D3D11_BLEND_ONE && rt.DestBlend == D3D11_BLEND_ONE;
  }

  template<typename Snap>
  static void captureUnlitSheet(const Snap& snap, const D3D11CommonShader* psc,
                                Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail) {
    const bool additive = drawsAdditiveSheet(psc, snap.omCbState.ptr());
    if (!additive && !drawsUnlitSheet(psc, snap.omCbState.ptr())) return;
    const bool scrolls = psc->ReadsCBField("CBufUberStatic", "c_uv1RotScaleX");
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    // False when the shader does not use the field, which keeps the neutral value.
    const auto get = [&](const char* field, float* dst, size_t count) {
      const auto loc = psc->FindCBField("CBufUberStatic", field);
      if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base == nullptr || at + count * sizeof(float) > snap.cbByteWidth(loc->slot)) return false;
      std::memcpy(dst, base + at, count * sizeof(float));
      return true;
    };
    const Rc<DxvkImageView> albedo = view("albedoTexture");
    const Rc<DxvkImageView> mask = view("opacityMultiplyTexture");
    UvDistortion d = {};
    float tint[3] = { 1.0f, 1.0f, 1.0f };
    float scale = 0.0f, bias = 1.0f, exponent = 1.0f, inner = 1.0f, outer = 1.0f, opacity = 1.0f;
    d.uv1X[0] = d.uv1Y[1] = 1.0f;
    if (albedo == nullptr || (scrolls && (!get("c_uv1RotScaleX", d.uv1X, 2) || !get("c_uv1RotScaleY", d.uv1Y, 2)))) return;
    get("c_uv1Translate", d.uv1T, 2);
    get("c_albedoTint", tint, 3);
    get("c_opacity", &opacity, 1);
    if (get("c_alphaDistanceFadeScale", &scale, 1)) {
      get("c_alphaDistanceFadeBias", &bias, 1);
      // The 3D skybox's distances are in its own small units; Remix draws it at full size.
      const auto loc = psc->FindCBField("CBufCommonPerCamera", "c_cameraOrigin");
      const uint8_t* base = loc && loc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT ? snap.cbBase(loc->slot) : nullptr;
      const size_t at = base != nullptr ? size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset : 0;
      float origin[3];
      if (base != nullptr && at + sizeof(origin) <= snap.cbByteWidth(loc->slot)) {
        std::memcpy(origin, base + at, sizeof(origin));
        if (isSkyCamera(origin))
          scale /= std::max(RtxOptions::skyReprojectScale(), 1e-3f);
      }
    }
    if (get("c_alphaEdgeFadeExponent", &exponent, 1)) { get("c_alphaEdgeFadeInner", &inner, 1); get("c_alphaEdgeFadeOuter", &outer, 1); }
    // The mask has coordinates of its own in some of them, and shares the albedo's in the rest.
    if (!get("c_uv2RotScaleX", d.uv2X, 2) || !get("c_uv2RotScaleY", d.uv2Y, 2) || !get("c_uv2Translate", d.uv2T, 2)) {
      std::memcpy(d.uv2X, d.uv1X, sizeof(d.uv1X));
      std::memcpy(d.uv2Y, d.uv1Y, sizeof(d.uv1Y));
      std::memcpy(d.uv2T, d.uv1T, sizeof(d.uv1T));
    }
    if (additive && snap.albedoAt != 1u) {
      d.uv1X[0] = d.uv1Y[1] = 1.0f;
      d.uv1X[1] = d.uv1Y[0] = d.uv1T[0] = d.uv1T[1] = 0.0f;
      // ponytail: some read the mask at the place on the screen, bent by uvDistortion2Texture. At the scales the game
      // gives them (0.001, 0.01) that moves it by 3 of the mask's 256 rows at most, so here it is the same all over.
      if (psc->FindResourceSlot("uvDistortion2Texture") != UINT32_MAX)
        d.uv2X[0] = d.uv2X[1] = d.uv2Y[0] = d.uv2Y[1] = 0.0f;
    }
    for (int i = 0; i < 2; ++i) {   // the shader is handed uv3 relative to uv1, which is then exactly the tint
      d.uv3X[i] = tint[0] * d.uv1X[i] + tint[1] * d.uv1Y[i];
      d.uv3Y[i] = tint[2] * d.uv1X[i];
    }
    d.uv3T[0] = scale;
    d.uv3T[1] = bias;
    d.intensity[0] = exponent;
    d.intensity[1] = inner * opacity;
    d.intensity2[0] = outer * opacity;
    d.intensity2[1] = -2048.0f;
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion = TextureRef(albedo);
    distortion2 = mask != nullptr ? TextureRef(mask) : TextureRef();
    detail = TextureRef();
    if (isNew)
      Logger::info(str::format("[UnlitSheet] #", id, " tint=", tint[0], ",", tint[1], ",", tint[2], " opacity=", opacity, " mask=", mask != nullptr ? 1 : 0,
        " distance=", scale, ",", bias, " edge=", exponent, ",", inner, ",", outer));
  }

  // The game's lit see-through surfaces: glass, stickers, stains (PS 73ebeb99, 4d68c89d, 280245a4). The
  // shader multiplies its finished lit colour by the opacity itself, then blends ONE + INV_SRC_ALPHA or ONE + ONE:
  //   opacity = albedo.a * opacityMultiplyTexture * vertexAlpha * c_opacity * c_modelInst.diffuseModulation.a
  // The last two go in the texture factor, the mask and the vertex alpha in a UvDistortion entry
  // marked -4096 that has no flow: intensity2[0] = 1 when the vertex alpha counts.
  //
  // The windscreen of a Titan (PS 347d3421) is a screen that shows the picture drawn so far. It is drawn solid, as
  //   lerp(picture, lit surface, CockpitScreenMaskTexture.x)
  // which is a lit layer with that mask for its opacity: clear when the screen is on (2026-12-26, a grey wall).
  // ponytail: the mask's other channels shake and split the picture while the screen starts up; not done.
  static bool drawsCockpitScreen(const D3D11CommonShader* psc) {
    return psc != nullptr && psc->FindResourceSlot("CockpitScreenTexture") != UINT32_MAX
        && psc->FindResourceSlot("CockpitScreenMaskTexture") != UINT32_MAX;
  }

  static bool drawsLitLayer(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    if (drawsCockpitScreen(psc))
      return true;
    if (psc == nullptr || blend == nullptr
        || psc->FindResourceSlot("normalTexture") == UINT32_MAX
        // With a glow mask only that mask flows: see captureGlowLayer.
        || (psc->FindResourceSlot("uvDistortionTexture") != UINT32_MAX && psc->FindResourceSlot("emissiveMultiplyTexture") == UINT32_MAX)
        || psc->FindResourceSlot("layerBlendTexture") != UINT32_MAX
        || !psc->ReadsCBField("CBufUberStatic", "c_opacity")) return false;
    D3D11_BLEND_DESC1 state = {};
    blend->GetDesc1(&state);
    const auto& rt = state.RenderTarget[0];
    // Additive ones with fades are engineAdditiveFade's.
    const bool fades = psc->ReadsCBField("CBufUberStatic", "c_alphaDistanceFadeScale")
                    || psc->ReadsCBField("CBufUberStatic", "c_alphaEdgeFadeExponent");
    return rt.BlendEnable && rt.BlendOp == D3D11_BLEND_OP_ADD && rt.SrcBlend == D3D11_BLEND_ONE
        && (rt.DestBlend == D3D11_BLEND_INV_SRC_ALPHA || (rt.DestBlend == D3D11_BLEND_ONE && !fades));
  }

  // c_opacity * diffuseModulation.a of a lit layer, 0..255.
  template<typename Snap>
  static uint32_t litLayerOpacity(const Snap& snap, const D3D11CommonShader* psc) {
    // Offset of the alpha in the engine's ModelInstance: two 3x4 matrices, then diffuseModulation.
    static constexpr size_t kModulationAlpha = 96 + 3 * sizeof(float);
    const auto get = [&](const char* cb, const char* field, size_t extra) {
      const auto loc = psc->FindCBField(cb, field);
      if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return 1.0f;
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset + extra;
      float v = 1.0f;
      if (base == nullptr || at + sizeof(v) > snap.cbByteWidth(loc->slot)) return 1.0f;
      std::memcpy(&v, base + at, sizeof(v));
      return std::isfinite(v) ? v : 1.0f;
    };
    const float opacity = get("CBufUberStatic", "c_opacity", 0) * get("CBufModelInstance", "c_modelInst", kModulationAlpha);
    return uint32_t(std::lround(std::clamp(opacity, 0.0f, 1.0f) * 255.0f));
  }

  template<typename Snap>
  static bool applyLitLayerOpacity(const Snap& snap, const D3D11CommonShader* psc, uint32_t& tFactor,
                                   RtTextureArgSource& alphaArg2, DxvkRtTextureOperation& alphaOp, bool& premultiplied) {
    if (!drawsLitLayer(psc, snap.omCbState.ptr())) return false;
    tFactor       = (tFactor & 0x00FFFFFFu) | (litLayerOpacity(snap, psc) << 24);
    alphaArg2     = RtTextureArgSource::TFactor;
    alphaOp       = DxvkRtTextureOperation::Modulate;
    premultiplied = false;   // the shader multiplies, not the texture
    return true;
  }

  // Remix makes ONE + ONE a light source, but a lit layer only reflects light. ponytail: as an
  // ordinary layer it also dims what is behind it by its opacity, which the game's does not.
  static void blendLitLayer(DxvkBlendMode& mode, const D3D11CommonShader* psc) {
    if (drawsCockpitScreen(psc)) {
      mode.enableBlending = true;
      mode.colorSrcFactor = VK_BLEND_FACTOR_SRC_ALPHA;
      mode.colorDstFactor = mode.alphaDstFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
      mode.alphaSrcFactor = VK_BLEND_FACTOR_ONE;
      mode.colorBlendOp   = mode.alphaBlendOp = VK_BLEND_OP_ADD;
      return;
    }
    if (mode.colorDstFactor != VK_BLEND_FACTOR_ONE) return;
    mode.colorDstFactor = mode.alphaDstFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    mode.alphaSrcFactor = VK_BLEND_FACTOR_ONE;
    mode.alphaBlendOp   = VK_BLEND_OP_ADD;
  }

  template<typename Snap>
  static void captureLitLayer(const Snap& snap, const D3D11CommonShader* psc,
                              Vector2& entry, TextureRef& distortion, TextureRef& distortion2) {
    if (!drawsLitLayer(psc, snap.omCbState.ptr())) return;
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    const Rc<DxvkImageView> albedo = view("albedoTexture");
    const Rc<DxvkImageView> mask = view(drawsCockpitScreen(psc) ? "CockpitScreenMaskTexture" : "opacityMultiplyTexture");
    // The pixel shaders only declare the colour when they use it.
    const bool vertexAlpha = psc->GetInputSemanticComponentType("COLOR", 0) != D3D11CommonShader::InputCompType_Unknown;
    // Where c_useAlphaModulateSpecular is 0 the shader divides its reflections by the opacity before it multiplies all by it:
    // clear glass (PS f20e4839) shines as strongly as solid glass.
    float modulated = 1.0f;
    const auto loc = psc->FindCBField("CBufUberStatic", "c_useAlphaModulateSpecular");
    if (loc && loc->used && loc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT && !drawsCockpitScreen(psc)) {
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base != nullptr && at + sizeof(modulated) <= snap.cbByteWidth(loc->slot)) std::memcpy(&modulated, base + at, sizeof(modulated));
    }
    const bool shines = modulated == 0.0f;
    if (albedo == nullptr || (mask == nullptr && !vertexAlpha && !shines)) return;
    // ponytail: the mask is read at the albedo's own coordinates, as in every lit shader seen.
    UvDistortion d = {};
    d.intensity[0] = shines ? 1.0f : 0.0f;
    d.uv1X[0] = d.uv1Y[1] = d.uv2X[0] = d.uv2Y[1] = d.uv3X[0] = d.uv3Y[1] = 1.0f;
    d.intensity2[0] = vertexAlpha ? 1.0f : 0.0f;
    d.intensity2[1] = -4096.0f;
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion = TextureRef(albedo);
    distortion2 = mask != nullptr ? TextureRef(mask) : TextureRef();
  }

  // A lit layer that glows through a moving mask: embers on burning walls (PS 1eadad2b, 11ce7b40, 19aa29e9).
  //   glow = emissiveTexture * c_emissiveTint * emissiveMultiplyTexture(uv1 + d), d from uvDistortionTexture
  // Every other map, d's own included, is read at the mesh's coordinates.
  static bool drawsGlowLayer(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    return psc != nullptr && psc->FindResourceSlot("emissiveTexture") != UINT32_MAX
        && psc->FindResourceSlot("emissiveMultiplyTexture") != UINT32_MAX
        && psc->ReadsCBField("CBufUberStatic", "c_uv1RotScaleX")
        && drawsLitLayer(psc, blend);
  }

  // An unlit flowing sheet that glows: flames as a mesh (PS 3c63b442). With every map at uv1 + d it writes
  //   opacity = albedo.a * opacityMultiplyTexture * vertexAlpha * c_opacity * diffuseModulation.a
  //   (limit(albedo * c_albedoTint * vertexColour * diffuseModulation)
  //     + emissiveTexture * emissiveMultiplyTexture * c_emissiveTint * diffuseModulation) * opacity
  static bool drawsGlowSheet(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    if (psc == nullptr || blend == nullptr
        || psc->FindResourceSlot("uvDistortionTexture") == UINT32_MAX
        || psc->FindResourceSlot("normalTexture") != UINT32_MAX
        || psc->FindResourceSlot("emissiveTexture") == UINT32_MAX
        || !psc->ReadsCBField("CBufUberStatic", "c_uvDistortionIntensity")
        // Those with fades are engineAdditiveFade's.
        || psc->ReadsCBField("CBufUberStatic", "c_alphaDistanceFadeScale")
        || psc->ReadsCBField("CBufUberStatic", "c_alphaEdgeFadeExponent")) return false;
    D3D11_BLEND_DESC1 state = {};
    blend->GetDesc1(&state);
    const auto& rt = state.RenderTarget[0];
    return rt.BlendEnable && rt.BlendOp == D3D11_BLEND_OP_ADD && rt.SrcBlend == D3D11_BLEND_ONE
        && (rt.DestBlend == D3D11_BLEND_INV_SRC_ALPHA || rt.DestBlend == D3D11_BLEND_ONE);
  }

  // An energy shield, and the screen inside a cockpit (PS 634e84cc). With d from uvDistortion2Texture at the mesh's
  // own coordinates, e = 1 - |N.V| and fade(x) = max(0, lerp(x inner, x outer, e^x exponent)) it writes
  //   opacity = albedo.a * opacityMultiplyTexture * vertexAlpha * c_opacity * diffuseModulation.a * fade(alphaEdgeFade)
  //   (limit(albedo * c_albedoTint * vertexColour * diffuseModulation)
  //     + emissiveTexture * emissiveMultiplyTexture * c_emissiveTint * diffuseModulation * fade(emissiveEdgeFade)) * opacity
  // Albedo and opacity mask are read at uv1 + d, the two glow maps at uv2 + d.
  // Taken for a hologram, its glow was laid over the screen without the mask and the fades: solid white (2026-12-26).
  static bool drawsShield(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    if (psc == nullptr || blend == nullptr
        || psc->FindResourceSlot("uvDistortion2Texture") == UINT32_MAX
        || psc->FindResourceSlot("uvDistortionTexture") != UINT32_MAX
        || psc->FindResourceSlot("normalTexture") != UINT32_MAX
        || psc->FindResourceSlot("emissiveTexture") == UINT32_MAX
        || !psc->ReadsCBField("CBufUberStatic", "c_uvDistortion2Intensity")
        || !psc->ReadsCBField("CBufUberStatic", "c_uv1RotScaleX")
        || !psc->ReadsCBField("CBufUberStatic", "c_uv2RotScaleX")
        || psc->ReadsCBField("CBufUberStatic", "c_alphaDistanceFadeScale")) return false;
    D3D11_BLEND_DESC1 state = {};
    blend->GetDesc1(&state);
    const auto& rt = state.RenderTarget[0];
    return rt.BlendEnable && rt.BlendOp == D3D11_BLEND_OP_ADD && rt.SrcBlend == D3D11_BLEND_ONE
        && (rt.DestBlend == D3D11_BLEND_INV_SRC_ALPHA || rt.DestBlend == D3D11_BLEND_ONE);
  }

  // Both kinds whose colours the material shader puts together itself.
  static bool drawsGlowSheetOrShield(const D3D11CommonShader* psc, D3D11BlendState* blend) {
    return drawsGlowSheet(psc, blend) || drawsShield(psc, blend);
  }

  // c_modelInst.diffuseModulation.rgb: the colour the game gives this one instance.
  template<typename Snap>
  static Vector3 instanceColor(const Snap& snap, const D3D11CommonShader* psc) {
    Vector3 color(1.0f);
    const auto loc = psc->FindCBField("CBufModelInstance", "c_modelInst");
    if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return color;
    const uint8_t* base = snap.cbBase(loc->slot);
    const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset + 96;   // two 3x4 matrices before it
    if (base == nullptr || at + sizeof(color) > snap.cbByteWidth(loc->slot)) return color;
    std::memcpy(&color, base + at, sizeof(color));
    return color;
  }

  // The same with its opacity.
  template<typename Snap>
  static Vector4 instanceModulation(const Snap& snap, const D3D11CommonShader* psc) {
    Vector4 color(1.0f, 1.0f, 1.0f, 1.0f);
    const auto loc = psc->FindCBField("CBufModelInstance", "c_modelInst");
    if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return color;
    const uint8_t* base = snap.cbBase(loc->slot);
    const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset + 96;
    if (base != nullptr && at + sizeof(color) <= snap.cbByteWidth(loc->slot)) std::memcpy(&color, base + at, sizeof(color));
    return color;
  }

  // What a shield's c_albedoTint is divided by, to fit in the 8 bits of the texture factor.
  static float shieldTintScale(const Vector3& tint) {
    const float brightest = std::max(tint.x, std::max(tint.y, tint.z));
    return std::isfinite(brightest) ? std::max(brightest, 1.0f) : 1.0f;
  }

  // The texture factor of a glow sheet: rgb = c_albedoTint * instance colour, a = c_opacity * instance alpha.
  template<typename Snap>
  static uint32_t glowSheetFactor(const Snap& snap, const D3D11CommonShader* psc) {
    Vector3 tint(1.0f);
    const auto loc = psc->FindCBField("CBufUberStatic", "c_albedoTint");
    if (loc && loc->used && loc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base != nullptr && at + sizeof(tint) <= snap.cbByteWidth(loc->slot))
        std::memcpy(&tint, base + at, sizeof(tint));
    }
    const Vector3 color = instanceColor(snap, psc);
    if (drawsShield(psc, snap.omCbState.ptr()))
      tint = tint / shieldTintScale(tint);   // captureShield passes the scale on
    // ponytail: 8 bits, so a tint above 1 is cut there; the glow's own tint is a float and is not.
    const auto pack = [](float v) { return uint32_t(std::lround(std::clamp(std::isfinite(v) ? v : 1.0f, 0.0f, 1.0f) * 255.0f)); };
    return (litLayerOpacity(snap, psc) << 24) | (pack(tint.x * color.x) << 16) | (pack(tint.y * color.y) << 8) | pack(tint.z * color.z);
  }

  // The material shader reads a glow sheet's factor itself, so the texture stage must not. An unlit sheet's is the colour
  // and opacity the game gives this one model: they fade, and the table of UvDistortion entries has no room for every step.
  template<typename Snap>
  static void applyGlowSheet(const Snap& snap, const D3D11CommonShader* psc, uint32_t& tFactor,
                             RtTextureArgSource& colorArg2, RtTextureArgSource& alphaArg2, const UvDistortion* entry) {
    if (snap.twoTexture != nullptr) {
      tFactor = twoTextureFactor(*snap.twoTexture, snap.colour);
      colorArg2 = alphaArg2 = RtTextureArgSource::None;
      return;
    }
    if ((entry != nullptr && entry->intensity2[1] == -2048.0f) || drawsAdditiveSheet(psc, snap.omCbState.ptr())) {
      const Vector4 c = instanceModulation(snap, psc);
      // ponytail: 8 bits, so a colour above 1 is cut there.
      const auto pack = [](float v) { return uint32_t(std::lround(std::clamp(std::isfinite(v) ? v : 1.0f, 0.0f, 1.0f) * 255.0f)); };
      tFactor = (pack(c.w) << 24) | (pack(c.x) << 16) | (pack(c.y) << 8) | pack(c.z);
      colorArg2 = alphaArg2 = RtTextureArgSource::None;
      return;
    }
    if (!drawsGlowSheetOrShield(psc, snap.omCbState.ptr())) return;
    tFactor = glowSheetFactor(snap, psc);
    colorArg2 = alphaArg2 = RtTextureArgSource::None;
  }

  // Goes in as a UvDistortion entry marked -32768; rtx_uv_distortion.h says what is where.
  template<typename Snap>
  static void captureShield(const Snap& snap, const D3D11CommonShader* psc,
                            Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail) {
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    // False when the shader does not use the field, which keeps the neutral value.
    const auto get = [&](const char* cb, const char* field, float* dst, size_t count) {
      const auto loc = psc->FindCBField(cb, field);
      if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base == nullptr || at + count * sizeof(float) > snap.cbByteWidth(loc->slot)) return false;
      std::memcpy(dst, base + at, count * sizeof(float));
      return true;
    };
    const Rc<DxvkImageView> flow = view("uvDistortion2Texture");
    const Rc<DxvkImageView> glowMask = view("emissiveMultiplyTexture");
    const Rc<DxvkImageView> opacityMask = view("opacityMultiplyTexture");
    UvDistortion d = {};
    if (flow == nullptr
        || !get("CBufUberStatic", "c_uv1RotScaleX", d.uv1X, 2) || !get("CBufUberStatic", "c_uv1RotScaleY", d.uv1Y, 2)
        || !get("CBufUberStatic", "c_uv2RotScaleX", d.uv2X, 2) || !get("CBufUberStatic", "c_uv2RotScaleY", d.uv2Y, 2)) return;
    get("CBufUberStatic", "c_uv1Translate", d.uv1T, 2);
    get("CBufUberStatic", "c_uv2Translate", d.uv2T, 2);
    get("CBufUberStatic", "c_uvDistortion2Intensity", d.intensity, 2);
    float alpha[3] = { 1.0f, 1.0f, 1.0f }, glow[3] = { 1.0f, 1.0f, 1.0f };   // exponent, inner, outer
    get("CBufUberStatic", "c_alphaEdgeFadeExponent", &alpha[0], 1);
    get("CBufUberStatic", "c_alphaEdgeFadeInner", &alpha[1], 1);
    get("CBufUberStatic", "c_alphaEdgeFadeOuter", &alpha[2], 1);
    get("CBufUberStatic", "c_emissiveEdgeFadeExponent", &glow[0], 1);
    get("CBufUberStatic", "c_emissiveEdgeFadeInner", &glow[1], 1);
    get("CBufUberStatic", "c_emissiveEdgeFadeOuter", &glow[2], 1);
    d.uv3X[0] = std::max(alpha[0], 0.0f); d.uv3X[1] = alpha[1]; d.uv3Y[0] = alpha[2];
    d.uv3Y[1] = std::max(glow[0], 0.0f);  d.uv3T[0] = glow[1];  d.uv3T[1] = glow[2];
    float tint[3] = { 1.0f, 1.0f, 1.0f };
    get("CBufUberStatic", "c_albedoTint", tint, 3);
    d.intensity2[0] = shieldTintScale(Vector3(tint[0], tint[1], tint[2]));
    d.intensity2[1] = -32768.0f;
    float now = 0.0f;
    if (snap.sceneManager != nullptr && get("CBufCommonPerCamera", "c_gameTime", &now, 1))
      snap.sceneManager->setEngineGameTime(now);
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion = TextureRef(flow);
    distortion2 = glowMask != nullptr ? TextureRef(glowMask) : TextureRef();
    detail = opacityMask != nullptr ? TextureRef(opacityMask) : TextureRef();
    if (isNew)
      Logger::info(str::format("[Shield] #", id, " tint scale=", d.intensity2[0], " opacity fade=", alpha[0], ",", alpha[1], ",", alpha[2],
        " glow fade=", glow[0], ",", glow[1], ",", glow[2], " masks=", opacityMask != nullptr ? 1 : 0, glowMask != nullptr ? 1 : 0));
  }

  // Goes in as a UvDistortion entry marked -8192; rtx_uv_distortion.h says what is where.
  template<typename Snap>
  static void captureGlowLayer(const Snap& snap, const D3D11CommonShader* psc,
                               Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail) {
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    const auto get = [&](const char* field, float* dst) {
      const auto loc = psc->FindCBField("CBufUberStatic", field);
      if (!loc || !loc->used || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base == nullptr || at + 2 * sizeof(float) > snap.cbByteWidth(loc->slot)) return false;
      std::memcpy(dst, base + at, 2 * sizeof(float));
      return true;
    };
    const Rc<DxvkImageView> glowMask = view("emissiveMultiplyTexture");
    const Rc<DxvkImageView> flow = view("uvDistortionTexture");
    const Rc<DxvkImageView> opacityMask = view("opacityMultiplyTexture");
    UvDistortion d = {};
    d.uv2X[0] = d.uv2Y[1] = d.uv3X[0] = d.uv3Y[1] = 1.0f;
    if (glowMask == nullptr || !get("c_uv1RotScaleX", d.uv1X) || !get("c_uv1RotScaleY", d.uv1Y)) return;
    get("c_uv1Translate", d.uv1T);
    if (flow != nullptr) get("c_uvDistortionIntensity", d.intensity);
    float now = 0.0f;
    const auto time = psc->FindCBField("CBufCommonPerCamera", "c_gameTime");
    const uint8_t* camera = time && time->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT ? snap.cbBase(time->slot) : nullptr;
    const size_t timeAt = camera != nullptr ? size_t(snap.ps.constantBuffers[time->slot].constantOffset) * 16 + time->offset : 0;
    if (snap.sceneManager != nullptr && camera != nullptr && timeAt + sizeof(now) <= snap.cbByteWidth(time->slot)) {
      std::memcpy(&now, camera + timeAt, sizeof(now));
      snap.sceneManager->setEngineGameTime(now);
    }
    // The pixel shaders only declare the colour when they use it.
    d.intensity2[0] = psc->GetInputSemanticComponentType("COLOR", 0) != D3D11CommonShader::InputCompType_Unknown ? 1.0f : 0.0f;
    d.intensity2[1] = -8192.0f;
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion = TextureRef(flow != nullptr ? flow : glowMask);   // without a flow its strength is 0
    distortion2 = TextureRef(glowMask);
    detail = opacityMask != nullptr ? TextureRef(opacityMask) : TextureRef();   // ponytail: its own detailTexture has no slot left
  }

  // The game's flowing liquids: see rtx_uv_distortion.h for what the shader does.
  template<typename Snap>
  static void captureUvDistortion(const Snap& snap, const D3D11CommonShader* psc,
                                  Vector2& entry, TextureRef& distortion, TextureRef& distortion2, TextureRef& detail, TextureRef& metallic) {
    if (psc == nullptr) return;
    if (snap.twoTexture != nullptr) {
      captureTwoTexture(*snap.twoTexture, entry, distortion, distortion2, detail);
      return;
    }
    if (drawsGlowLayer(psc, snap.omCbState.ptr())) {
      captureGlowLayer(snap, psc, entry, distortion, distortion2, detail);
      return;
    }
    if (drawsShield(psc, snap.omCbState.ptr())) {
      captureShield(snap, psc, entry, distortion, distortion2, detail);
      return;
    }
    const bool glowSheet = drawsGlowSheet(psc, snap.omCbState.ptr());
    if (!psc->ReadsCBField("CBufUberStatic", "c_uvDistortionIntensity")) {
      captureLitLayer(snap, psc, entry, distortion, distortion2);
      captureLayerBlend(snap, psc, entry, distortion, distortion2, detail);
      psc->FindResourceSlot("layerBlendTexture") == UINT32_MAX ? captureUnlitSheet(snap, psc, entry, distortion, distortion2, detail) : void();
      return;
    }
    const uint32_t slot  = psc->FindResourceSlot("uvDistortionTexture");
    const uint32_t slot2 = psc->FindResourceSlot("uvDistortion2Texture");
    const auto first = psc->FindCBField("CBufUberStatic", "c_uv1RotScaleX");
    const auto last  = psc->FindCBField("CBufUberStatic", "c_uvDistortion2Intensity");
    if (slot >= D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT || !first || !last
        || first->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
        || last->offset + 8 != first->offset + sizeof(UvDistortion)) return;

    const auto view = [&](uint32_t s) {
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? snap.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    const auto read = [&](uint32_t cb, size_t offset, void* dst, size_t size) {
      const uint8_t* base = snap.cbBase(cb);
      const size_t at = size_t(snap.ps.constantBuffers[cb].constantOffset) * 16 + offset;
      if (base == nullptr || at + size > snap.cbByteWidth(cb)) return false;
      std::memcpy(dst, base + at, size);
      return true;
    };

    const auto time = psc->FindCBField("CBufCommonPerCamera", "c_gameTime");
    float now = 0.0f;
    if (snap.sceneManager != nullptr && time && time->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
        && read(time->slot, time->offset, &now, sizeof(now)))
      snap.sceneManager->setEngineGameTime(now);

    UvDistortion d;
    const Rc<DxvkImageView> texture = view(slot);
    Rc<DxvkImageView> texture2 = view(slot2);
    if (texture == nullptr || !read(first->slot, first->offset, &d, sizeof(d))) return;
    // Without a third set of coordinates the distortions are read at uv2 and uv1.
    if (glowSheet && !psc->ReadsCBField("CBufUberStatic", "c_uv3RotScaleX")) {
      std::memcpy(d.uv3X, d.uv2X, sizeof(d.uv2X) * 3);
      std::memcpy(d.uv2X, d.uv1X, sizeof(d.uv1X) * 3);
    }
    // Blended only: an unblended shader mixes two sets of maps with it, which is something else.
    const auto ramp = psc->FindCBField("CBufUberStatic", "c_layerBlendRamp");
    D3D11_BLEND_DESC1 state = {};
    if (snap.omCbState != nullptr) snap.omCbState->GetDesc1(&state);
    if (texture2 == nullptr && ramp && ramp->used && state.RenderTarget[0].BlendEnable) {
      const Rc<DxvkImageView> blend = view(psc->FindResourceSlot("layerBlendTexture"));
      if (blend != nullptr && read(first->slot, ramp->offset, &d.intensity2[0], sizeof(float))) {
        d.intensity2[1] = -1024.0f;   // the mark for this kind, see rtx_uv_distortion.h
        texture2 = blend;
      }
    }
    bool isNew;
    const uint32_t id = UvDistortion::add(d, isNew);
    if (id == 0) return;
    entry = Vector2(float(id), 0.0f);
    distortion = TextureRef(texture);
    distortion2 = texture2 != nullptr ? TextureRef(texture2) : TextureRef();
    // The moving ripples. The shader reads the detail slot of a flowing surface as slopes, so it
    // must never hold a colour overlay. ponytail: none of the game's flowing shaders seen has one.
    const Rc<DxvkImageView> ripples = view(psc->FindResourceSlot("detailNormalTexture"));
    detail = ripples != nullptr ? TextureRef(ripples) : TextureRef();
    if (glowSheet) {
      // Its two masks take slots that nothing unlit uses.
      const Rc<DxvkImageView> opacityMask = view(psc->FindResourceSlot("opacityMultiplyTexture"));
      const Rc<DxvkImageView> glowMask = view(psc->FindResourceSlot("emissiveMultiplyTexture"));
      detail = opacityMask != nullptr ? TextureRef(opacityMask) : TextureRef();
      metallic = glowMask != nullptr ? TextureRef(glowMask) : TextureRef();
    }
    if (isNew)
      Logger::info(str::format("[UvDistortion] #", id,
        " uv1=(", d.uv1X[0], ",", d.uv1X[1], " ", d.uv1Y[0], ",", d.uv1Y[1], ") t=(", d.uv1T[0], ",", d.uv1T[1], ")",
        " uv2=(", d.uv2X[0], ",", d.uv2X[1], " ", d.uv2Y[0], ",", d.uv2Y[1], ") t=(", d.uv2T[0], ",", d.uv2T[1], ")",
        " uv3=(", d.uv3X[0], ",", d.uv3X[1], " ", d.uv3Y[0], ",", d.uv3Y[1], ") t=(", d.uv3T[0], ",", d.uv3T[1], ")",
        " intensity=(", d.intensity[0], ",", d.intensity[1], ") intensity2=(", d.intensity2[0], ",", d.intensity2[1], ")",
        " tex2=", texture2 != nullptr ? 1 : 0, " time=", now));
  }

  // Light sheets (CBufUberStatic alpha fades) and god rays (CBufBasicStatic c_godray*), both
  // blended ONE + ONE. Their pixels are colour * alpha * fade, where the fade is
  //   sheet:   saturate(dist * DistanceFadeScale + Bias) * lerp(Inner, Outer, (1-|N.V|)^Exponent)
  //   god ray: saturate((distance to the sheet's plane - MinFadeDist) * Scale)
  // Packs that for engineAdditiveFade in opaque_surface_material_blending.slangh. Bit 32 set =
  // this is one. ponytail: distances are 8-unit steps up to 8184, edge values 1/15 steps.
  template<typename Snap>
  static uint64_t engineAdditiveFade(const Snap& snap, const D3D11CommonShader* psc, const D3D11CommonShader* vsc) {
    if (psc == nullptr || vsc == nullptr || snap.omCbState == nullptr || drawsShield(psc, snap.omCbState.ptr())) return 0;
    const bool sheet = psc->ReadsCBField("CBufUberStatic", "c_alphaDistanceFadeScale")
                    || psc->ReadsCBField("CBufUberStatic", "c_alphaEdgeFadeExponent");
    const bool ray = !sheet && vsc->ReadsCBField("CBufBasicStatic", "c_godrayScale");
    // Any other Basic draw: the same colour * alpha, no fades (2026-12-24, dark streaks in the
    // sky: coverage averaging replaced the sky with the streak's dimmer light).
    // ponytail: c_modelInst.diffuseModulation is not applied; add it if such a draw is too bright.
    const bool basic = !sheet && !ray && psc->FindCBField("CBufBasicStatic", "c_godrayScale")
                    && psc->FindResourceSlot("BaseTexture") != UINT32_MAX;
    if (!sheet && !ray && !basic) return 0;
    D3D11_BLEND_DESC1 b;
    snap.omCbState->GetDesc1(&b);
    const auto& r = b.RenderTarget[0];
    if (!r.BlendEnable || r.SrcBlend != D3D11_BLEND_ONE || r.DestBlend != D3D11_BLEND_ONE) return 0;
    const auto get = [&](const char* cb, const char* field, float& v) {
      const auto loc = psc->FindCBField(cb, field);
      if (!loc || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const uint8_t* base = snap.cbBase(loc->slot);
      const size_t at = size_t(snap.ps.constantBuffers[loc->slot].constantOffset) * 16 + loc->offset;
      if (base == nullptr || at + sizeof(float) > snap.cbByteWidth(loc->slot)) return false;
      std::memcpy(&v, base + at, sizeof(float));
      return std::isfinite(v);
    };
    float scale = 0.0f, bias = 0.0f, exponent = 1.0f, inner = 1.0f, outer = 1.0f;
    if (sheet) {
      // The formula reads exponent, inner, outer as consecutive floats; a build that moved them is not understood.
      const auto e = psc->FindCBField("CBufUberStatic", "c_alphaEdgeFadeExponent");
      const auto i = psc->FindCBField("CBufUberStatic", "c_alphaEdgeFadeInner");
      const auto o = psc->FindCBField("CBufUberStatic", "c_alphaEdgeFadeOuter");
      if (!e || !i || !o || i->offset != e->offset + 4 || o->offset != i->offset + 4
          || !get("CBufUberStatic", "c_alphaDistanceFadeScale", scale) || !get("CBufUberStatic", "c_alphaDistanceFadeBias", bias)
          || !get("CBufUberStatic", "c_alphaEdgeFadeExponent", exponent)
          || !get("CBufUberStatic", "c_alphaEdgeFadeInner", inner) || !get("CBufUberStatic", "c_alphaEdgeFadeOuter", outer))
        return 0;
    } else if (ray) {
      float minDist = 0.0f;
      if (!get("CBufBasicStatic", "c_godrayMinFadeDist", minDist) || !get("CBufBasicStatic", "c_godrayScale", scale)) return 0;
      bias = -minDist * scale;
    }
    const auto dist = [](float v) { return uint32_t(std::lround(std::clamp(v, 0.0f, 8184.0f) / 8.0f)); };
    const auto unit = [](float v) { return uint32_t(std::lround(std::clamp(v, 0.0f, 1.0f) * 15.0f)); };
    const float kExponents[8] = { 0.25f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 8.0f };
    uint32_t e = 0;
    for (uint32_t k = 1; k < 8; ++k)
      if (std::abs(kExponents[k] - exponent) < std::abs(kExponents[e] - exponent)) e = k;
    const uint32_t start = scale != 0.0f ? dist(-bias / scale) : 0u;
    const uint32_t end   = scale != 0.0f ? dist((1.0f - bias) / scale) : 0u;
    const uint32_t packed = (ray ? 0x80000000u : 0u) | (start << 21) | (end << 11) | (unit(inner) << 7) | (unit(outer) << 3) | e;
    static std::mutex s_mu;
    static std::set<uint32_t> s_seen;
    {
      std::lock_guard<std::mutex> lk(s_mu);
      if (s_seen.size() < 64 && s_seen.insert(packed).second)
        Logger::warn(str::format("[EngineAdditive] ", ray ? "god ray" : sheet ? "sheet" : "basic", " fade ", start * 8, "..", end * 8, " exponent=", exponent, " inner=", inner, " outer=", outer));
    }
    return (1ull << 32) | packed;
  }

  void D3D11Rtx::FillMaterialData(LegacyMaterialData& mat, const MatSnapshot& snap) const {
    const auto& ps = snap.ps;
    uint32_t textureID = 0;
    struct PsFieldKey {
      const void* cs; const void* a; const void* b;
      bool operator==(const PsFieldKey& o) const { return cs == o.cs && a == o.a && b == o.b; }
    };
    struct PsFieldKeyHash {
      size_t operator()(const PsFieldKey& k) const {
        return (reinterpret_cast<size_t>(k.cs) * 1099511628211ull)
             ^ (reinterpret_cast<size_t>(k.a) << 1) ^ reinterpret_cast<size_t>(k.b);
      }
    };
    static thread_local std::unordered_map<PsFieldKey, std::optional<D3D11CommonShader::CBFieldLoc>, PsFieldKeyHash> sCbFieldMemo;
    static thread_local std::unordered_map<PsFieldKey, bool, PsFieldKeyHash> sCbUsedMemo;
    static thread_local std::unordered_map<PsFieldKey, uint32_t, PsFieldKeyHash> sResSlotMemo;
    if (shaderDied(lambdaTls<0, uint64_t>())) {
      sCbFieldMemo.clear();
      sCbUsedMemo.clear();
      sResSlotMemo.clear();
    }
    auto memoFindCBField = [](const D3D11CommonShader* csp, const char* cb, const char* field) {
      PsFieldKey k{ csp, cb, field };
      auto it = sCbFieldMemo.find(k);
      if (it != sCbFieldMemo.end()) return it->second;
      auto loc = csp->FindCBField(cb, field);
      if (sCbFieldMemo.size() >= 8192) sCbFieldMemo.clear();
      sCbFieldMemo.emplace(k, loc);
      return loc;
    };
    auto memoReadsCBField = [](const D3D11CommonShader* csp, const char* cb, const char* field) {
      PsFieldKey k{ csp, cb, field };
      auto it = sCbUsedMemo.find(k);
      if (it != sCbUsedMemo.end()) return it->second;
      bool used = csp->ReadsCBField(cb, field);
      if (sCbUsedMemo.size() >= 8192) sCbUsedMemo.clear();
      sCbUsedMemo.emplace(k, used);
      return used;
    };
    auto memoFindResourceSlot = [](const D3D11CommonShader* csp, const char* name) {
      PsFieldKey k{ csp, name, nullptr };
      auto it = sResSlotMemo.find(k);
      if (it != sResSlotMemo.end()) return it->second;
      uint32_t slot = csp->FindResourceSlot(name);
      if (sResSlotMemo.size() >= 8192) sResSlotMemo.clear();
      sResSlotMemo.emplace(k, slot);
      return slot;
    };

    // NV-DXVK [perf]: per-state-object decode cache for the OM blend/depth state.
    // D3D11 state objects are immutable after creation, so the few fields the
    // premult / cloud-fog gates read are a pure function of the state pointer. The
    // engine reuses a small fixed set of blend/depth states, so this turns the
    // per-draw `D3D11_BLEND_DESC1 bd = {}` (~300-byte zero-init) + virtual
    // GetDesc1 (~300-byte struct copy) + GetDesc into a single pointer-keyed probe
    // after warmup. Capped+cleared like the other caches to bound pointer reuse.
    struct BlendSig {
      bool           blendEnable;
      D3D11_BLEND    srcBlend, destBlend;
      D3D11_BLEND_OP blendOp;
      D3D11_BLEND    srcBlendAlpha, destBlendAlpha;
      D3D11_BLEND_OP blendOpAlpha;
      UINT8          writeMask;
      bool           alphaToCoverage;
    };
    struct DepthSig {
      bool                  depthWriteOff;
      bool                  stencilEnable;
      D3D11_COMPARISON_FUNC frontStencilFunc;
      UINT8                 stencilReadMask;
    };
    static thread_local livestate::LiveTlsCache<std::unordered_map<const D3D11BlendState*, BlendSig>> sBlendSigCache;
    static thread_local livestate::LiveTlsCache<std::unordered_map<const D3D11DepthStencilState*, DepthSig>> sDepthSigCache;
    auto blendSigOf = [](D3D11BlendState* bs) -> BlendSig {
      auto it = sBlendSigCache.find(bs);
      if (it != sBlendSigCache.end()) return it->second;
      D3D11_BLEND_DESC1 bd = {};
      bs->GetDesc1(&bd);
      const auto& rt0 = bd.RenderTarget[0];
      BlendSig s{ rt0.BlendEnable != FALSE, rt0.SrcBlend, rt0.DestBlend, rt0.BlendOp,
                  rt0.SrcBlendAlpha, rt0.DestBlendAlpha, rt0.BlendOpAlpha,
                  UINT8(rt0.RenderTargetWriteMask), bd.AlphaToCoverageEnable != FALSE };
      if (sBlendSigCache.size() >= 2048) sBlendSigCache.clear();
      sBlendSigCache.emplace(bs, s);
      return s;
    };
    auto depthSigOf = [](D3D11DepthStencilState* ds) -> DepthSig {
      auto it = sDepthSigCache.find(ds);
      if (it != sDepthSigCache.end()) return it->second;
      D3D11_DEPTH_STENCIL_DESC dsd = {};
      ds->GetDesc(&dsd);
      DepthSig s{ dsd.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ZERO,
                  dsd.StencilEnable != FALSE, dsd.FrontFace.StencilFunc,
                  UINT8(dsd.StencilReadMask) };
      if (sDepthSigCache.size() >= 2048) sDepthSigCache.clear();
      sDepthSigCache.emplace(ds, s);
      return s;
    };


    // NV-DXVK: PS-RDEF-driven PBR classification. The fork already parses
    // each shader's resource-definition chunk at creation (see
    // D3D11CommonShader::parseRdef). We ask the PS what names it assigns
    // to its SRV slots and route the matching bound textures into the
    // OpaqueMaterialData channels â€” no format heuristics required when
    // the game names its textures. Falls through to the scoring path below
    // for any slot that has no classification (UI, post-fx, debug draws).
    auto classifyFromRdef = [&]() -> bool {
      const auto* psShader = ps.shader.ptr();
      if (!psShader) return false;
      const auto* cs = psShader->GetCommonShader();
      if (!cs) return false;

      // Each entry: first matching name wins; list the most common alias
      // first to keep the hot path cheap. Source/Respawn engines prefer
      // the "*Texture" suffix (TF2 verified via fxc /dumpbin); add other
      // engines' conventions as needed.
      struct Role { const char* const names[8]; TextureRef* dst; Rc<DxvkSampler>* sampDst; uint32_t* slotDst; };
      TextureRef* albedoDst = &mat.colorTextures[0];
      uint32_t*   albedoSlot = &mat.colorTextureSlot[0];
      Rc<DxvkSampler>* albedoSamp = &mat.samplers[0];

      // NV-DXVK: TF2 shader naming â€” verified via fxc /dumpbin on
      // FS_7a6e4c57* (character), FS_1958793ac8a24933 (sprite card), and
      // FS_8dab3ea4d706d6a9 (refract). Source engine classic uses
      // "$basetexture"/"BaseTexture"; TF2's PBR-style shaders use
      // "albedoTexture"/"normalTexture"/"glossTexture"/"specTexture"/
      // "emissiveTexture". Sprite-card shaders and decals use
      // "BaseTexture"/"OpacityTexture". Refract uses "NormalTexture0".
      const Role roles[] = {
        { { "albedoTexture","albedoMap","diffuseTexture","diffuseMap","baseColorTexture","BaseTexture","$basetexture","fontTexture" }, albedoDst, albedoSamp, albedoSlot },
        // NV-DXVK: TF2 worldspace VGUI t1 â€” `materialTexture` is the icon /
        // image atlas the VGUI PS samples in mode 1 (`g_imgBounds[v2.x]`
        // remap into atlas UV). Routed to colorTextures[1] so it propagates
        // to OpaqueSurfaceMaterial::secondaryTextureIndex (the iris-texture
        // slot, which VGUI surfaces never use because they're disjoint
        // from eye materials). The slang VGUI evaluator reads it via that
        // index. Mode 0 (text) still uses albedoTexture (= fontTexture =
        // SDF font atlas).
        { { "materialTexture", nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr }, &mat.colorTextures[1], &mat.samplers[1], &mat.colorTextureSlot[1] },
        { { "normalTexture","normalTexture0","normalMap","bumpTexture","bumpMap","NormalTexture0","$bumpmap","$normalmap" }, &mat.normalTexture, &mat.normalSampler, nullptr },
        { { "glossTexture","glossMap","roughnessTexture","roughnessMap","GlossTexture","$phongexponenttexture", nullptr, nullptr }, &mat.roughnessTexture, &mat.roughnessSampler, nullptr },
        { { "specTexture","specMap","metallicTexture","metallicMap","SpecTexture","$envmapmask","$specmap", nullptr }, &mat.metallicTexture, &mat.metallicSampler, nullptr },
        { { "emissiveTexture","emissiveMap","selfIllumTexture","EmissiveTexture","$selfillummask", nullptr, nullptr, nullptr }, &mat.emissiveTexture, &mat.emissiveSampler, nullptr },
        // NV-DXVK: cavity / baked-AO map â€” grayscale multiplier applied to
        // albedo in opaque_surface_material_interaction.slangh. Covers TF2's
        // cavityTexture (FS_ac8c6ae6 at t12) and other engines' AO slot
        // conventions. Independent of normalTexture â€” both may coexist.
        { { "cavityTexture","cavityMap","aoTexture","ambientOcclusionTexture","occlusionTexture","$ambientoccltexture", nullptr, nullptr }, &mat.ambientOcclusionTexture, &mat.ambientOcclusionSampler, nullptr },
        // NV-DXVK: TF2 auxiliary BSP textures. lightmap{0,1} = baked static
        // GI (HDR range split across two textures); detailTexture = fine
        // brick/panel variation; cloudMaskTexture = large-scale tonal /
        // shadow banding. Each is optional; classifier only binds when
        // the PS RDEF names the slot.
        { { "lightmapTexture0","lightmapTexture","lightmap_texture","$lightmap", nullptr, nullptr, nullptr, nullptr }, &mat.lightmapTexture, &mat.lightmapSampler, nullptr },
        { { "lightmapTexture1","lightmap2Texture","lightmapBumpTexture", nullptr, nullptr, nullptr, nullptr, nullptr }, &mat.lightmap2Texture, &mat.lightmap2Sampler, nullptr },
        { { "detailTexture","detailMap","$detail","DetailTexture", nullptr, nullptr, nullptr, nullptr }, &mat.detailTexture, &mat.detailSampler, nullptr },
        { { "cloudMaskTexture","cloudMask","cloudShadowTexture","CloudMaskTexture", nullptr, nullptr, nullptr, nullptr }, &mat.cloudMaskTexture, &mat.cloudMaskSampler, nullptr },
      };

      // [Perf.FillMatCache] per-PS roleâ†’slot resolution cache. The per-role
      // name walk does up to 11 roles Ã— 8 name candidates = 88
      // unordered_map<string>::find() calls per draw. Per-PS-shader
      // result is deterministic (depends only on the shader's RDEF), so
      // resolve once per PS and remember.
      // Regression detector: hit-rate logged each [Perf.SubmitDraw] window.
      // Expect ~99% steady-state hit rate; drops indicate either PS churn
      // or invalidation issues (CommonShader pointer reuse).
      constexpr size_t kNumRoles = sizeof(roles) / sizeof(roles[0]);
      // NV-DXVK [perf]: also cache the RDEF-static sampler resolution per PS so
      // the per-draw pick stops rebuilding GetResourceNamesAndSlots + searching
      // names. samplerSlots = slots whose RDEF name contains "ampler" (stage-0
      // candidates, in RDEF order); preferredSamplerSlots = kPreferredSamplers
      // matches (stage-1, priority order). The wrap-mode check stays per-draw on
      // live sampler state, so this only removes redundant RDEF work â€” exact.
      using PsRoleSlots = PsRoleSlotsT<kNumRoles>;
      auto& sPsRoleSlotCache = lambdaTls<0, std::unordered_map<const D3D11CommonShader*, PsRoleSlots>>();
      if (shaderDied(lambdaTls<1, uint64_t>())) {
        sPsRoleSlotCache.clear();
      }
      const PsRoleSlots* cachedSlots = nullptr;
      auto rsIt = sPsRoleSlotCache.find(cs);
      if (rsIt != sPsRoleSlotCache.end()) {
        cachedSlots = &rsIt->second;
      } else {
        PsRoleSlots e;
        for (size_t ri = 0; ri < kNumRoles; ++ri) {
          uint32_t slot = UINT32_MAX;
          for (const char* name : roles[ri].names) {
            if (!name) break;
            uint32_t s = cs->FindResourceSlot(name);
            if (s != UINT32_MAX) { slot = s; break; }
          }
          e.slots[ri] = slot;
        }
        // NV-DXVK [perf]: resolve sampler candidates (RDEF-static) once per PS.
        {
          const auto& namedRes = cs->GetResourceNamesAndSlots();
          for (const auto& kv : namedRes) {
            if (kv.first.find("ampler") == std::string::npos) continue;
            if (kv.second >= D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) continue;
            e.samplerSlots.push_back(kv.second);
          }
          static const char* kPreferredSamplers[] = {
            "trilinearSampler","anisotropicSampler","bilinearSampler",
            "linearSampler","pointSampler","wrapSampler",
            "allSamplers[0]","allSamplers",
            "BaseTextureSampler","AlbedoSampler","DiffuseSampler"
          };
          for (const char* nm : kPreferredSamplers) {
            uint32_t s = cs->FindResourceSlot(nm);
            if (s != UINT32_MAX && s < D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT)
              e.preferredSamplerSlots.push_back(s);
          }
        }
        // Cap the cache; a shader-flush event will produce more uncacheable
        // misses than we'd like, but for normal play this is bounded.
        if (sPsRoleSlotCache.size() >= 2048) sPsRoleSlotCache.clear();
        cachedSlots = &sPsRoleSlotCache.emplace(cs, e).first->second;
      }

      bool anyAssigned = false;

      // NV-DXVK [perf]: the role-INDEPENDENT sampler pick (stage 0 wrap-aware
      // REPEAT + stage 1 preferred-name) was recomputed inside the per-role loop
      // ~11x/draw, each call rebuilding the whole RDEF resource-name vector via
      // GetResourceNamesAndSlots(). Its result depends only on the PS + bound
      // samplers, not the role, so hoist it to once/draw. Stage 2 (same-slot)
      // stays per-role below. Recomputed every draw (not cached per PS) so a
      // sampler rebind is always reflected â€” only the ~11x redundancy is removed.
      Rc<DxvkSampler> globalSamp;
      const char* globalSampName = nullptr;   // name unavailable on fast path; [SampPick] logs the slot
      uint32_t globalSampSlot = UINT32_MAX;
      int globalSampStage = -1;
      {
        // 0) wrap-aware: first cached candidate slot bound with U/V == REPEAT
        //    (candidate slots are RDEF-static; wrap mode read live per draw).
        for (uint32_t sslot : cachedSlots->samplerSlots) {
          D3D11SamplerState* samp = ps.samplers[sslot];
          if (!samp) continue;
          Rc<DxvkSampler> dvk = samp->GetDXVKSampler();
          if (dvk == nullptr) continue;
          const auto& sInfo = dvk->info();
          if (sInfo.addressModeU == VK_SAMPLER_ADDRESS_MODE_REPEAT &&
              sInfo.addressModeV == VK_SAMPLER_ADDRESS_MODE_REPEAT) {
            globalSamp = dvk;
            globalSampSlot = sslot;
            globalSampStage = 0;
            break;
          }
        }
        // 1) preferred-name fallback (cached stage-1 slots, priority order).
        if (globalSamp == nullptr) {
          for (uint32_t s : cachedSlots->preferredSamplerSlots) {
            D3D11SamplerState* samp = ps.samplers[s];
            if (!samp) continue;
            globalSamp = samp->GetDXVKSampler();
            globalSampSlot = s;
            globalSampStage = 1;
            break;
          }
        }
      }

      for (size_t ri = 0; ri < kNumRoles; ++ri) {
        const Role& r = roles[ri];
        uint32_t slot = cachedSlots->slots[ri];
        if (slot == UINT32_MAX) continue;
        if (slot >= D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT) continue;

        D3D11ShaderResourceView* srv = ps.shaderResources.views[slot].ptr();
        if (!srv || srv->GetResourceType() != D3D11_RESOURCE_DIMENSION_TEXTURE2D) continue;
        Rc<DxvkImageView> view = srv->GetImageView();
        if (view == nullptr) continue;

        // NV-DXVK: D3D11 runtime textures never have their hash set (only
        // the fork's white-texture stub calls DxvkImage::setHash). A zero
        // hash causes every LegacyMaterial to collide in
        // m_preCreationSurfaceMaterialMap, so all draws dedupe into one
        // cached surface material â€” producing a "flat single colour on
        // every wall" artifact. Stamp a stable per-image hash from the
        // Vulkan image handle + extent + format, so material dedup is
        // per-texture instead of collapsing everything to the first draw.
        DxvkImage* img = view->image().ptr();
        if (img && img->getHash() == 0) {
          struct ImgHashKey {
            uint64_t cookie;
            uint32_t width, height, depth;
            uint32_t format;
            uint32_t mipLevels;
          };
          const auto& info = img->info();
          // NV-DXVK [flicker fix A]: seeded with DxvkImage::cookie(), NOT the
          // object address. The allocator reuses addresses, so an address-seeded
          // stamp lets a new texture inherit a dead texture's material whenever
          // the two share extent/format/mips - see the comment on cookie().
          ImgHashKey k = {
            img->cookie(),
            info.extent.width, info.extent.height, info.extent.depth,
            uint32_t(info.format),
            info.mipLevels,
          };
          img->setHash(XXH3_64bits(&k, sizeof(k)));
          // NV-DXVK [MatChurn]: the key above starts with the DxvkImage POINTER,
          // so this branch firing means a texture object the material system has
          // never seen. The game's streaming layer recreates image objects for
          // textures that are already on screen, and each recreation lands here
          // and mints a fresh image hash - which propagates into a fresh
          // material hash and a fresh surface material index. Counting the
          // branch is the per-frame rate of that renaming.
          dxvk::g_newGameImageHashStamps.fetch_add(1, std::memory_order_relaxed);
        }

        *r.dst = TextureRef(view);
        // NV-DXVK: pick the correct sampler for this SRV. D3D11 decouples
        // texture slots from sampler slots â€” e.g. TF2's character PS has
        // shadowmapSampler at s0 (compare) and trilinearSampler at s1, with
        // albedoTexture at t0 but Sample() calls use s1. Naively using
        // ps.samplers[albedoSlot] lands on the compare sampler and sampling
        // returns garbage. Heuristic: if the same-slot sampler exists, check
        // whether the PS declares a "normal" sampler by name and prefer it;
        // fall back to same-slot sampler otherwise.
        // Start from the hoisted role-independent pick (stage 0/1 above).
        Rc<DxvkSampler> pickedSamp = globalSamp;
        const char* pickedFromName = globalSampName;
        uint32_t pickedFromSlot = globalSampSlot;
        int pickStage = globalSampStage; // 0=wrap-aware-REPEAT, 1=preferred-name, 2=same-slot, 3=default
        {
          // 2) Fall back to same-slot sampler if no named match.
          if (pickedSamp == nullptr && slot < D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) {
            D3D11SamplerState* samp = ps.samplers[slot];
            if (samp) {
              pickedSamp = samp->GetDXVKSampler();
              pickedFromSlot = slot;
              pickStage = 2;
            }
          }
          // 3) Final fallback: Remix default (REPEAT).
          if (pickedSamp == nullptr) {
            pickedSamp = getDefaultSampler();
            pickStage = 3;
          }
        }
        *r.sampDst = pickedSamp;
        if (r.slotDst) *r.slotDst = slot;
        anyAssigned = true;

      }
      return anyAssigned;
    };

    const bool rdefHit = classifyFromRdef();
    dropNonAlbedoTextures(mat.cloudMaskTexture, mat.ambientOcclusionTexture, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr);
    captureUvDistortion(snap, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr,
      mat.screenSpaceEmissiveUv1RotScaleX, mat.screenSpaceEmissiveMaskTexture, mat.cloudMaskTexture, mat.detailTexture, mat.metallicTexture);
    // NV-DXVK [MatDefer]: sourceIsUnlitUI + blendMode are pre-computed synchronously
    // at the SubmitDraw call site (hoistSyncMaterialFields) for the game thread; this
    // body re-derives them below (identical values), so nothing is needed here.

    // If RDEF populated the albedo (colorTextures[0]), we can skip the
    // scoring candidate search entirely â€” that was only there to guess
    // which SRV is the color texture. We still scan for logging when
    // diagnostics are active.
    const bool rdefAlbedoBound = mat.colorTextures[0].isValid() && !mat.colorTextures[0].isImageEmpty();

    // NV-DXVK: per-draw read of Source/TF2 emissive intent from the PS's
    // own CBuffer, replacing the blend-state heuristic in
    // rtx_instance_manager.cpp. The PS's RDEF (parsed at compile time in
    // D3D11CommonShader::parseRdef) marks `c_emissiveTint` as used iff the
    // shader actually computes per-pixel emission; we read the per-draw
    // value of the field directly from the bound CBuffer slice. Same for
    // `c_useAlphaModulateEmissive` which gates the `emissive *= albedo.a`
    // behaviour in the original PS â€” wired through to slang via the
    // OPAQUE_SURFACE_MATERIAL_FLAG_ALPHA_MODULATE_EMISSIVE flag bit.
    //
    // No emission is forwarded for materials whose PS does NOT mark these
    // fields used â€” that's the diff between water/refract/decal layers
    // (which carry an emissiveTexture binding but never sample emission)
    // and intentional muzzle-flash / sign / panel materials.
    {
      const auto* psShader = ps.shader.ptr();
      if (psShader) {
        const auto* cs = psShader->GetCommonShader();
        if (cs) {
          // NV-DXVK [perf]: per-PS fm_mid participation plan. The emissive/alpha,
          // cloud-fog, VGUI-triple and screen-space-emissive blocks below each ran
          // several RDEF lookups EVERY draw only to find â€” for the vast majority of
          // shaders â€” that the PS doesn't participate. Those predicates are pure
          // functions of the PS RDEF (static per shader), so resolve them once per
          // cs and gate each block on the cached flag: one map probe/draw instead
          // of ~15. Inner block logic is unchanged and each flag mirrors that
          // block's own work-or-skip predicate, so behaviour is identical. Matches
          // the sPsRoleSlotCache pattern (2048-cap clear bounds pointer reuse).
          struct FmMidPlan {
            bool emisParticipates;  // c_emissiveTint or c_useAlphaModulateEmissive used
            bool fogReads;          // c_fogColorFactor used (cloud-fog capture)
            bool vguiTriple;        // fontTexture + g_fontBounds + g_imgBounds present
            bool sseCandidate;      // screen-space-emissive RDEF signature present
          };
          static thread_local livestate::LiveTlsCache<std::unordered_map<const D3D11CommonShader*, FmMidPlan>> sFmMidPlanCache;
          if (shaderDied(lambdaTls<2, uint64_t>())) {
            sFmMidPlanCache.clear();
          }
          const FmMidPlan* fmPlan = nullptr;
          {
            auto fmpIt = sFmMidPlanCache.find(cs);
            if (fmpIt != sFmMidPlanCache.end()) {
              fmPlan = &fmpIt->second;
            } else {
              FmMidPlan p;
              const auto eTint = memoFindCBField(cs, "CBufUberStatic", "c_emissiveTint");
              const auto eMod  = memoFindCBField(cs, "CBufUberStatic", "c_useAlphaModulateEmissive");
              p.emisParticipates =
                  (eTint.has_value() && memoReadsCBField(cs, "CBufUberStatic", "c_emissiveTint"))
               || (eMod.has_value()  && memoReadsCBField(cs, "CBufUberStatic", "c_useAlphaModulateEmissive"));
              p.fogReads = memoReadsCBField(cs, "CBufUberStatic", "c_fogColorFactor");
              p.vguiTriple =
                   memoFindResourceSlot(cs, "fontTexture")  != UINT32_MAX
                && memoFindResourceSlot(cs, "g_fontBounds") != UINT32_MAX
                && memoFindResourceSlot(cs, "g_imgBounds")  != UINT32_MAX;
              const auto eRsx = memoFindCBField(cs, "CBufUberStatic", "c_uv1RotScaleX");
              const auto eRsy = memoFindCBField(cs, "CBufUberStatic", "c_uv1RotScaleY");
              const auto eTr  = memoFindCBField(cs, "CBufUberStatic", "c_uv1Translate");
              p.sseCandidate =
                   eRsx.has_value() && eRsy.has_value() && eTr.has_value()
                && memoReadsCBField(cs, "CBufUberStatic", "c_uv1RotScaleX")
                && memoReadsCBField(cs, "CBufUberStatic", "c_uv1RotScaleY")
                && memoReadsCBField(cs, "CBufUberStatic", "c_uv1Translate")
                && memoReadsCBField(cs, "CBufCommonPerCamera", "c_rcpRenderTargetSize")
                && eRsx->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;
              if (sFmMidPlanCache.size() >= 2048) sFmMidPlanCache.clear();
              fmPlan = &sFmMidPlanCache.emplace(cs, p).first->second;
            }
          }

          if (fmPlan->emisParticipates) {
          const auto tintLoc = memoFindCBField(cs, "CBufUberStatic", "c_emissiveTint");
          const bool tintUsed = memoReadsCBField(cs, "CBufUberStatic", "c_emissiveTint");
          if (tintLoc.has_value() && tintUsed
              && tintLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
              && tintLoc->size >= 12) {
            const auto& cbBinding = ps.constantBuffers[tintLoc->slot];
            const uint8_t* base = snap.cbBase(tintLoc->slot);
            if (base != nullptr) {
              const size_t bufLen = snap.cbByteWidth(tintLoc->slot);
              // cb.constantOffset is in 16-byte units (D3D11 binding granularity).
              const size_t cbBaseOff = size_t(cbBinding.constantOffset) * 16;
              if (base != nullptr && cbBaseOff + tintLoc->offset + 12 <= bufLen) {
                float tint[3] = { 0.f, 0.f, 0.f };
                std::memcpy(tint, base + cbBaseOff + tintLoc->offset, 12);
                mat.sourceEmissiveTint = Vector3(tint[0], tint[1], tint[2])
                  * (snap.glowTinted || drawsGlowSheetOrShield(cs, snap.omCbState.ptr()) ? instanceColor(snap, cs) : Vector3(1.0f));
                // Used flag plus non-zero magnitude â†’ material is genuinely
                // emissive. A `used=1, tint=(0,0,0)` material is one whose
                // PS reads the field but is currently configured dark (e.g.
                // an unlit panel state); leave emission off.
                const float tintMag2 = tint[0]*tint[0] + tint[1]*tint[1] + tint[2]*tint[2];
                if (tintMag2 > 1e-6f) {
                  mat.sourceUsesEmission = true;
                }
              }
            }
          }

          const auto modLoc = memoFindCBField(cs, "CBufUberStatic", "c_useAlphaModulateEmissive");
          const bool modUsed = memoReadsCBField(cs, "CBufUberStatic", "c_useAlphaModulateEmissive");
          if (modLoc.has_value() && modUsed
              && modLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
              && modLoc->size >= 4) {
            const auto& cbBinding = ps.constantBuffers[modLoc->slot];
            const uint8_t* base = snap.cbBase(modLoc->slot);
            if (base != nullptr) {
              const size_t bufLen = snap.cbByteWidth(modLoc->slot);
              const size_t cbBaseOff = size_t(cbBinding.constantOffset) * 16;
              if (base != nullptr && cbBaseOff + modLoc->offset + 4 <= bufLen) {
                float v = 0.f;
                std::memcpy(&v, base + cbBaseOff + modLoc->offset, 4);
                if (v != 0.f) {
                  mat.sourceAlphaModulatesEmissive = true;
                }
              }
            }
          }
          } // fmPlan->emisParticipates

          // NV-DXVK: premultiplied-alpha-blend detection for the encode
          // path. Set once here from the bound D3D11 blend state and used
          // ONLY to drive OPAQUE_SURFACE_MATERIAL_FLAG_ALBEDO_IS_PREMULTIPLIED
          // emission downstream. Source-driven from D3D state â€” no VS/PS
          // hash list. BlendOp=ADD is required so weird subtract variants
          // with ONE/INV_SRC_ALPHA don't accidentally match the encode
          // bypass. NOTE: the TF2 cloud-fog gate below uses its OWN looser
          // premultBlend local (no BlendOp check) to preserve pre-fix
          // hiding behavior for the InstanceCategories::Tf2Cloud path.
          // Don't try to consolidate â€” the two gates have intentionally
          // different semantics, and unifying them flipped some 3D-skybox
          // surfaces between hidden/visible (VanishDiag deficit jumped).
          // [PremultGate] Tighten with depthWrite==0. The blend signature
          // (ONE/INV_SRC_ALPHA/ADD) alone is too loose: Source/Source2 uses
          // it for both premultiplied-alpha cloud billboards AND for ship
          // decals / emissive overlays / panel-line layers on solid meshes.
          // The slang bypass below treats the encoded albedo as already-
          // premultiplied (no opacity multiply), which is wrong for the
          // ship-overlay case and visibly breaks an interactive nearby
          // ship in the user's scene.
          //
          // The engine's own distinction: translucent surfaces don't write
          // depth (so they don't occlude what's behind them), opaque/decal
          // layers on solid meshes do. Per the SkyMtnPsKey table in the
          // log every known TF2 cloud has depthWrite=0 and every solid
          // surface has depthWrite=1 â€” no ambiguity. Reading the D3D11
          // depth-stencil state is the same authoritative source the
          // alpha-test detection a few hundred lines below uses.
          {
            D3D11BlendState* bs = snap.omCbState.ptr();
            if (bs != nullptr) {
              const BlendSig sig = blendSigOf(bs);
              const bool premultBlendSig =
                sig.blendEnable
                && sig.srcBlend == D3D11_BLEND_ONE
                && sig.destBlend == D3D11_BLEND_INV_SRC_ALPHA
                && sig.blendOp == D3D11_BLEND_OP_ADD;

              bool depthWriteOff = false;
              D3D11DepthStencilState* dsForPremult = snap.omDsState.ptr();
              if (dsForPremult != nullptr) {
                depthWriteOff = depthSigOf(dsForPremult).depthWriteOff;
              } else {
                // No depth-stencil state bound = depth writes disabled
                // (D3D11 treats null as the "all defaults" state, but
                // for the premult-cloud case the calling code always
                // binds an explicit DS state; treat the null case as
                // "not a cloud" to stay conservative).
                depthWriteOff = false;
              }

              mat.sourceAlbedoIsPremultiplied = premultBlendSig && depthWriteOff;
            }
          }

          // [CloudFog] TF2 3D-skybox cloud fog reconstruction â€” capture.
          // The cloud-billboard PS synthesizes its colour by fog-blending:
          //   o0.rgb = lerp(albedo, fogColor * c_fogColorFactor, fogFactor)
          // with fogColor = c_fogParams.k2.xyz * sunAmount^2 + k1.xyz. Remix
          // cannot run that math, so it path-traces the near-black cloud
          // texture as albedo and the soft edges render black. Here we
          // capture the camera-global fog params (CBufCommonPerCamera
          // c_fogParams k0-k3 at offset 176 + c_maxLightingValue) and the
          // cloud material's c_fogColorFactor, stash them on SceneManager,
          // and flag the material so the opaque surface shader reconstructs
          // the blend. See HANDOFF_CLOUDS.md.
          //
          // Gate: PS reads c_fogColorFactor (a fog-synthesizing uber shader)
          // AND the draw uses a premultiplied-OVER blend (SrcBlend=ONE,
          // DestBlend=INV_SRC_ALPHA). The premult blend excludes opaque
          // world geometry (which must not be double-fogged) and
          // straight-alpha translucent models. NOTE: deliberately does
          // NOT check BlendOp == ADD â€” surfaces with non-ADD blend op but
          // ONE/INV_SRC_ALPHA matched this gate pre-fix and got the Tf2
          // flag; removing them flipped 3D-skybox visibility. Keep the
          // local premultBlend computation distinct from the encode-side
          // mat.sourceAlbedoIsPremultiplied above.
          {
            const bool psReadsFog = fmPlan->fogReads;
            bool premultBlend = false;
            if (psReadsFog) {
              D3D11BlendState* bs = snap.omCbState.ptr();
              if (bs) {
                const BlendSig sig = blendSigOf(bs);
                premultBlend = sig.blendEnable
                  && sig.srcBlend == D3D11_BLEND_ONE
                  && sig.destBlend == D3D11_BLEND_INV_SRC_ALPHA;
              }
            }
            if (psReadsFog && premultBlend) {
              // Flag the material â€” the opaque surface shader reconstructs
              // the fog blend for surfaces carrying this.
              mat.sourceTf2FogCapable = true;

              // c_fogParams is a struct (FogUnion); anchor the cbuffer slot
              // via the scalar c_maxLightingValue and read k0-k3 at the
              // engine-ABI offset 176 (verified from fxc /dumpbin RDEF).
              const auto mlLoc = memoFindCBField(cs, "CBufCommonPerCamera", "c_maxLightingValue");
              const auto fcfLoc = memoFindCBField(cs, "CBufUberStatic", "c_fogColorFactor");
              if (mlLoc.has_value() && fcfLoc.has_value()
                  && mlLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT
                  && fcfLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
                const auto& camCb = ps.constantBuffers[mlLoc->slot];
                const auto& uberCb = ps.constantBuffers[fcfLoc->slot];
                const uint8_t* camBase = snap.cbBase(mlLoc->slot);
                const uint8_t* uberBase = snap.cbBase(fcfLoc->slot);
                if (camBase != nullptr && uberBase != nullptr) {
                  const size_t camLen = snap.cbByteWidth(mlLoc->slot);
                  const size_t uberLen = snap.cbByteWidth(fcfLoc->slot);
                  const size_t camOff = size_t(camCb.constantOffset) * 16;
                  const size_t uberOff = size_t(uberCb.constantOffset) * 16;
                  constexpr size_t kFogParamsOffset = 176;  // c_fogParams.k0
                  if (camBase != nullptr && uberBase != nullptr
                      && camOff + kFogParamsOffset + 64 <= camLen
                      && camOff + mlLoc->offset + 4 <= camLen
                      && uberOff + fcfLoc->offset + 4 <= uberLen) {
                    float k[16];  // k0,k1,k2,k3 â€” four float4 vectors
                    std::memcpy(k, camBase + camOff + kFogParamsOffset, 64);
                    float maxLighting = 0.f, fogColorFactor = 0.f;
                    std::memcpy(&maxLighting, camBase + camOff + mlLoc->offset, 4);
                    std::memcpy(&fogColorFactor, uberBase + uberOff + fcfLoc->offset, 4);

                    // Only accept a fog capture with a real fog cap (k0.w).
                    // Some premultiplied fog-reading draws bind a
                    // CBufCommonPerCamera with c_fogParams all-zero (fog
                    // disabled / unset for that pass); last-writer-wins would
                    // let one of those clobber the real cloud fog and leave
                    // the shader with fogFactor=0 (no blend). The genuine
                    // cloud + world draws all carry k0.wâ‰ˆ0.2 with identical
                    // k1.xyz/k2/k3 â€” any of them gives the shader what it
                    // needs â€” so a simple k0.w>0 guard is the discriminator.
                    const bool fogValid = k[3] > 0.0f;
                    if (fogValid) {
                      dxvk::SceneManager::Tf2CloudFogParams fog;
                      fog.k1_k0w = Vector4(k[4], k[5], k[6], k[3]);     // k1.xyz, k0.w
                      fog.k2_k2w = Vector4(k[8], k[9], k[10], k[11]);   // k2.xyz, k2.w
                      fog.k3     = Vector4(k[12], k[13], k[14], k[15]); // k3 sun dir+scale
                      fog.misc   = Vector4(fogColorFactor, maxLighting, 1.0f, 0.0f);
                      m_context->m_device->getCommon()->getSceneManager()
                        .setTf2CloudFog(fog);
                    }

                  }
                }
              }
            }
          }

          // NV-DXVK: TF2 worldspace VGUI / HUD shader detection. These PSes
          // write the final composited UI color directly to SV_Target with
          // no lighting math â€” they're inherently unlit. Identifying them
          // by the presence of all three structured-buffer resources that
          // the VGUI atlas pipeline declares (fontTexture + g_fontBounds +
          // g_imgBounds) is unambiguous: no other TF2 shader binds that
          // combination. Confirmed via fxc /dumpbin on FS_9b38c8e2a0ceec15
          // and FS_8deb2867429f3da5 (the "P2016 / Precision semi-auto
          // pistol" UI label and the gauntlet stats panel).
          //
          // Routed through to the surface as `isMatte=true` plus emissive
          // forwarding of the picked color texture, so the path tracer
          // outputs the UI color directly without lighting it.
          if (fmPlan->vguiTriple) {
            mat.sourceIsUnlitUI = true;
          }

          // NV-DXVK [TF2 Basic/unlit family routing]: route a SOLID, OPAQUE,
          // depth-writing worldspace quad drawn by the unlit "Basic" cbuffer
          // family (CBufBasicStatic/Dynamic, NOT Uber) to the same matte +
          // emissive unlit path VGUI uses, so it shows its texture instead of a
          // black block. Engine signal: Basic = the simple UNLIT textured
          // family; it carries no surface normal, so path-tracing-lighting it
          // renders black (e.g. the Ark numeric panel). The glyph interleaver
          // is gated separately on a TEXCOORD3 stream Basic quads lack, so only
          // the emissive forward + isMatte apply (surface.isVgui stays false).
          //
          // SCOPE â€” opaque + depthWrite ONLY, and this is critical. The Basic
          // family ALSO covers high-volume ALPHA-BLENDED sprites / HUD /
          // dithered overlays (blendEnable=1, depthWrite=0). Routing ALL of
          // them to emissive turns thousands of surfaces into emissive meshes
          // and stalls/freezes scene build (observed). A solid world panel that
          // occludes (blendEnable=0 + depthWrite=1) is a tiny set, so gate on
          // that. Cheap checks (option, color texture, blend/depth) run BEFORE
          // the cbuffer-name lookups so the per-draw cost stays near zero.
          // Default OFF (rtx.tf2RouteBasicShadersUnlit) â€” opt-in via conf.
          if (!mat.sourceIsUnlitUI && RtxOptions::tf2RouteBasicShadersUnlit()
              && mat.getColorTexture().isValid()
              && !mat.getColorTexture().isImageEmpty()) {
            bool opaque = true, depthWrite = false;
            {
              D3D11BlendState* bs = snap.omCbState.ptr();
              if (bs != nullptr) {
                D3D11_BLEND_DESC1 bd = {};
                bs->GetDesc1(&bd);
                opaque = !bd.RenderTarget[0].BlendEnable;
              }
              D3D11DepthStencilState* ds = snap.omDsState.ptr();
              if (ds != nullptr) {
                D3D11_DEPTH_STENCIL_DESC dsd = {};
                ds->GetDesc(&dsd);
                depthWrite = (dsd.DepthWriteMask == D3D11_DEPTH_WRITE_MASK_ALL);
              }
            }
            if (opaque && depthWrite) {
              const bool psIsBasic =
                   cs->FindCBuffer("CBufBasicStatic")  != nullptr
                || cs->FindCBuffer("CBufBasicDynamic") != nullptr;
              const bool psIsUber =
                   cs->FindCBuffer("CBufUberStatic")  != nullptr
                || cs->FindCBuffer("CBufUberDynamic") != nullptr;
              if (psIsBasic && !psIsUber) {
                mat.sourceIsUnlitUI = true;  // the fix â€” unconditional

              }
            }
          }

          // NV-DXVK: TF2 viewmodel "screen-space scrolling overlay" pattern
          // detection. The original PS samples the emissive texture at a UV
          // derived from SV_Position (the pixel's screen coord) transformed
          // by c_uv1*, then multiplied by t17 (emissiveMultiplyTexture)
          // sampled at the mesh UV. Confirmed via fxc /dumpbin on PS
          // 0x7836c1dd4d5c885f / 0xea2b85b0f20fddf3 (asm lines 280-296):
          //   mul r3.xyzw, v4.xyxy, cb2[29].xxxy           ; r3 = SCREEN UV
          //   dp2 r0.z, r3.xy, cb0[0].xy / cb0[0].zw       ; Ã— c_uv1RotScale
          //   mad r4.x, cb0[1].x, cb2[18].w, r0.z          ; + c_uv1Translate Ã— time
          //   sample r4.xyz, r4.xyxx, t4.xyzw              ; emissiveTexture
          //   mul r4.xyz, r4.xyzx, cb0[10].xyzx            ; Ã— c_emissiveTint
          //   sample r5.xyz, v0.xyxx, t17.xyzw             ; emissiveMultiplyTexture
          //   mul r4.xyz, r4.xyzx, r5.xyzx                 ; Ã— mask
          //
          // Pattern signature for detection:
          //   1. PS reads c_uv1RotScaleX + c_uv1RotScaleY + c_uv1Translate
          //   2. PS has emissiveTexture bound (mat.emissiveTexture valid)
          //   3. PS RDEF declares an "emissiveMultiplyTexture" slot bound
          //
          // Phase-1 (this commit): detect-and-log only. Reads c_uv1*
          // values from CBufUberStatic, captures the emissiveMultiplyTexture
          // slot+hash, and sets the
          // OPAQUE_SURFACE_MATERIAL_FLAG_HAS_SCREEN_SPACE_EMISSIVE flag bit
          // on the material. GPU-side plumbing (per-material screen-UV
          // matrix + mask texture index + slang sampling) lands in the
          // Phase-2 follow-up that grows kSurfaceMaterialGPUSize.
          if (fmPlan->sseCandidate) {
            const auto rsxLoc = memoFindCBField(cs, "CBufUberStatic", "c_uv1RotScaleX");
            const auto rsyLoc = memoFindCBField(cs, "CBufUberStatic", "c_uv1RotScaleY");
            const auto trLoc  = memoFindCBField(cs, "CBufUberStatic", "c_uv1Translate");
            const bool rsxUsed = memoReadsCBField(cs, "CBufUberStatic", "c_uv1RotScaleX");
            const bool rsyUsed = memoReadsCBField(cs, "CBufUberStatic", "c_uv1RotScaleY");
            const bool trUsed  = memoReadsCBField(cs, "CBufUberStatic", "c_uv1Translate");
            // Smoking-gun signal that the PS computes a screen-space-derived
            // UV: it reads c_rcpRenderTargetSize (= cb2[29].xy). Mesh-UV-only
            // shaders never need (1/width, 1/height). Confirmed in
            // ps_ea2b85b0f20fddf3.asm line 57 (CBufCommonPerCamera offset 464
            // = cb2[29]).
            const bool rcpRtSizeUsed = memoReadsCBField(cs, "CBufCommonPerCamera", "c_rcpRenderTargetSize");
            // Mask texture is optional â€” the masked variant uses t17
            // emissiveMultiplyTexture (PS 0x7836c1dd4d5c885f); the
            // maskless variant has no such slot (PS 0xea2b85b0f20fddf3).
            // Both still produce the screen-space scrolling overlay.
            const uint32_t emissiveMaskSlot = memoFindResourceSlot(cs, "emissiveMultiplyTexture");
            const bool emissiveValid = mat.emissiveTexture.isValid() && !mat.emissiveTexture.isImageEmpty();
            const bool patternMatch =
                 emissiveValid
              && rsxLoc.has_value() && rsyLoc.has_value() && trLoc.has_value()
              && rsxUsed && rsyUsed && trUsed
              && rcpRtSizeUsed
              // These read it for the antialiasing's motion only; their glow is on the mesh.
              && !drawsGlowLayer(cs, snap.omCbState.ptr()) && !drawsGlowSheetOrShield(cs, snap.omCbState.ptr())
              && rsxLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT;

            if (patternMatch) {
              // Read the c_uv1* CB values (matrix row1, row2, translate).
              float uv1RotScaleX[2] = { 1.f, 0.f };
              float uv1RotScaleY[2] = { 0.f, 1.f };
              float uv1Translate[2] = { 0.f, 0.f };
              const auto& cbBinding = ps.constantBuffers[rsxLoc->slot];
              const uint8_t* base = snap.cbBase(rsxLoc->slot);
              if (base != nullptr) {
                const size_t bufLen = snap.cbByteWidth(rsxLoc->slot);
                const size_t cbBaseOff = size_t(cbBinding.constantOffset) * 16;
                auto readFloat2 = [&](const auto& loc, float out[2]) {
                  if (base != nullptr && loc->size >= 8 &&
                      cbBaseOff + loc->offset + 8 <= bufLen) {
                    std::memcpy(out, base + cbBaseOff + loc->offset, 8);
                  }
                };
                readFloat2(rsxLoc, uv1RotScaleX);
                readFloat2(rsyLoc, uv1RotScaleY);
                readFloat2(trLoc,  uv1Translate);
              }

              // NV-DXVK: read c_gameTime (CBufCommonPerCamera offset 300 =
              // cb2[18].w). The asm RDEF for both screen-space emissive PSes
              // explicitly names this float â€” `float c_gameTime; Offset: 300
              // Size: 4` â€” and uses it as a multiplier on c_uv1Translate (and
              // c_uv2Translate for the t14 detail path) to scroll the UV per
              // frame:
              //
              //   mad r4.x, cb0[1].x, cb2[18].w, r0.z   ; UV.x = dot + tx*t
              //   mad r4.y, cb0[1].y, cb2[18].w, r0.z   ; UV.y = dot + ty*t
              //
              // The Phase-2 slang hardcodes this scalar to 1.0 (see the
              // `// animScalar in the original PS comes from cb2[18].w` block
              // in opaque_surface_material_interaction.slangh). With t=1 the
              // pattern is frozen at game-time-one-second instead of scrolling.
              //
              // Log the live cbuffer value here so we can:
              //   (a) confirm c_gameTime is actually populated with a sane
              //       per-frame value (vs. zero / NaN / stale)
              //   (b) confirm c_uv1Translate is non-zero (otherwise the
              //       missing time scalar is visually moot)
              //   (c) compute the actual UV offset native applies vs. ours
              //       (translate Ã— t  vs.  translate Ã— 1.0)
              float gameTime = 0.f;
              uint32_t gameTimeSlot   = UINT32_MAX;
              uint32_t gameTimeOffset = UINT32_MAX;
              bool     gameTimeRead   = false;
              const auto gtLoc  = memoFindCBField(cs, "CBufCommonPerCamera", "c_gameTime");
              const bool gtUsed = memoReadsCBField(cs, "CBufCommonPerCamera", "c_gameTime");
              if (gtLoc.has_value() &&
                  gtLoc->slot < D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
                gameTimeSlot   = gtLoc->slot;
                gameTimeOffset = gtLoc->offset;
                const auto& gtBinding = ps.constantBuffers[gtLoc->slot];
                const uint8_t* base = snap.cbBase(gtLoc->slot);
                if (base != nullptr) {
                  const size_t bufLen = snap.cbByteWidth(gtLoc->slot);
                  const size_t cbBaseOff = size_t(gtBinding.constantOffset) * 16;
                  if (base != nullptr && gtLoc->size >= 4 &&
                      cbBaseOff + gtLoc->offset + 4 <= bufLen) {
                    std::memcpy(&gameTime, base + cbBaseOff + gtLoc->offset, 4);
                    gameTimeRead = true;
                  }
                }
              }

              // NV-DXVK: stash the captured c_gameTime on SceneManager so
              // RtxContext can plumb it into RaytraceArgs.screenSpaceEmissiveTime
              // each frame. The slang's screen-space emissive branch reads
              // that value and uses it as the per-frame multiplier on
              // c_uv1Translate (replacing the previous hardcoded 1.0). Last
              // writer wins â€” c_gameTime is per-frame-uniform on the engine
              // side, so any draw within the frame produces the same value.
              if (gameTimeRead) {
                m_context->m_device->getCommon()->getSceneManager()
                  .setEngineGameTime(gameTime);
              }

              // Capture the t17 (emissiveMultiplyTexture) bound SRV hash for
              // the log so we can verify which mask atlas the PS uses.
              // Also stash the TextureRef on mat so the slang material gets
              // a bindless texture index for it (used as the mask).
              uint64_t maskHash = 0;
              TextureRef maskTexRef;
              if (emissiveMaskSlot < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT) {
                D3D11ShaderResourceView* maskSrv =
                  ps.shaderResources.views[emissiveMaskSlot].ptr();
                if (maskSrv != nullptr) {
                  Rc<DxvkImageView> mview = maskSrv->GetImageView();
                  if (mview != nullptr && mview->image() != nullptr) {
                    maskHash = mview->image()->getHash();
                    maskTexRef = TextureRef(mview);
                  }
                }
              }

              // Stash the captured screen-space emissive params on the
              // LegacyMaterialData so the OpaqueMaterialData converter can
              // wire them through to the GPU material in Phase 2.
              mat.hasScreenSpaceEmissive = true;
              mat.screenSpaceEmissiveUv1RotScaleX = Vector2(uv1RotScaleX[0], uv1RotScaleX[1]);
              mat.screenSpaceEmissiveUv1RotScaleY = Vector2(uv1RotScaleY[0], uv1RotScaleY[1]);
              mat.screenSpaceEmissiveUv1Translate = Vector2(uv1Translate[0], uv1Translate[1]);
              mat.screenSpaceEmissiveMaskTextureSlot = uint16_t(emissiveMaskSlot);
              mat.screenSpaceEmissiveMaskTexture = maskTexRef;


            }
          }
        }
      }
    }


    auto isBlockCompressed = [](DXGI_FORMAT fmt) -> bool {
      return (fmt >= DXGI_FORMAT_BC1_TYPELESS && fmt <= DXGI_FORMAT_BC1_UNORM_SRGB)
          || (fmt >= DXGI_FORMAT_BC2_TYPELESS && fmt <= DXGI_FORMAT_BC2_UNORM_SRGB)
          || (fmt >= DXGI_FORMAT_BC3_TYPELESS && fmt <= DXGI_FORMAT_BC3_UNORM_SRGB)
          || (fmt >= DXGI_FORMAT_BC4_TYPELESS && fmt <= DXGI_FORMAT_BC4_SNORM)
          || (fmt >= DXGI_FORMAT_BC5_TYPELESS && fmt <= DXGI_FORMAT_BC5_SNORM)
          || (fmt >= DXGI_FORMAT_BC6H_TYPELESS && fmt <= DXGI_FORMAT_BC7_UNORM_SRGB);
    };

    // Collect currently-bound render target images AND their dimensions.
    // Only reject SRVs that point to images actively bound as RTs.
    // VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT is set on most D3D11 textures
    // (engines create them with BIND_RENDER_TARGET for mip gen, dynamic
    // updates, etc.), so the flag alone is NOT a reliable RT indicator.
    // NV-DXVK [MatDefer race fix]: was `m_context->m_state.om`, read and
    // dereferenced on the worker. See MatSnapshot::rtImages.
    // First pass: collect candidate textures with scoring.
    // Score: BC=+10, mips=+5, non-RT-sized=+3, lower slot=+1.
    // This replaces the old binary accept/reject that was too aggressive.
    struct TexCandidate {
      uint32_t slot;
      Rc<DxvkImageView> view;
      int score;
      bool isCurrentRT;
    };
    std::vector<TexCandidate> candidates;

    // NV-DXVK [perf]: when RDEF already bound the albedo (mat.colorTextures[0]),
    // the only consumers of the scored candidate list are the !rdefAlbedoBound
    // pick (skipped). So skip the ~128-slot gather + sort in
    // steady state, and always run it when RDEF produced no albedo
    // (UI/post-fx draws keep working as before).
    if (!rdefAlbedoBound) {
    // NV-DXVK [MatDefer race fix]: served from the snapshot, resolved on the
    // frame thread at capture. Identical values, no live deref on the worker.
    std::array<DxvkImage*, D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT> boundRTImages = {};
    for (uint32_t rt = 0; rt < D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT; ++rt)
      boundRTImages[rt] = snap.rtImages[rt].ptr();
    const uint32_t rtWidth  = snap.rt0Width;
    const uint32_t rtHeight = snap.rt0Height;

    for (uint32_t slot = 0; slot < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT; ++slot) {
      D3D11ShaderResourceView* srv = ps.shaderResources.views[slot].ptr();
      if (!srv || !psMaySample(ps.shader.ptr(), slot)) continue;
      if (srv->GetResourceType() != D3D11_RESOURCE_DIMENSION_TEXTURE2D) continue;

      Rc<DxvkImageView> view = srv->GetImageView();
      if (view == nullptr) continue;

      // NV-DXVK: stamp a stable per-image hash on the underlying DxvkImage so
      // LegacyMaterial dedup works. See equivalent block in the RDEF path
      // above for the rationale.
      {
        DxvkImage* img = view->image().ptr();
        if (img && img->getHash() == 0) {
          struct ImgHashKey {
            uint64_t cookie;
            uint32_t width, height, depth;
            uint32_t format;
            uint32_t mipLevels;
          };
          const auto& ii = img->info();
          // NV-DXVK [flicker fix A]: cookie, not address - see the other stamp
          // site and the comment on DxvkImage::cookie().
          ImgHashKey k = {
            img->cookie(),
            ii.extent.width, ii.extent.height, ii.extent.depth,
            uint32_t(ii.format), ii.mipLevels,
          };
          img->setHash(XXH3_64bits(&k, sizeof(k)));
          // NV-DXVK [MatChurn]: see the other stamp site above - one increment
          // per never-before-seen DxvkImage entering the RT material path.
          dxvk::g_newGameImageHashStamps.fetch_add(1, std::memory_order_relaxed);
        }
      }

      const auto& imgInfo = view->image()->info();
      D3D11_SHADER_RESOURCE_VIEW_DESC1 srvDesc = {};
      srv->GetDesc1(&srvDesc);
      const DXGI_FORMAT fmt = srvDesc.Format;
      const bool bc = isBlockCompressed(fmt);
      const bool hasMips = imgInfo.mipLevels > 1;

      DxvkImage* srvImage = view->image().ptr();
      bool isCurrentRT = false;
      for (uint32_t rt = 0; rt < D3D11_SIMULTANEOUS_RENDER_TARGET_COUNT; ++rt) {
        if (boundRTImages[rt] == srvImage) { isCurrentRT = true; break; }
      }

      // Skip tiny dummy textures (1x1 default white/black).
      if (imgInfo.extent.width <= 2 && imgInfo.extent.height <= 2) {
        continue;
      }

      // Check if texture dimensions match current render target (likely GBuffer/intermediate).
      const bool matchesRT = (rtWidth > 0 && rtHeight > 0
        && imgInfo.extent.width == rtWidth && imgInfo.extent.height == rtHeight);

      // NV-DXVK: classify format. Source-engine PBR material sets bind albedo
      // in slot 0 and additional data-maps (normal/spec/gloss/roughness) in
      // slots 1+. The old slot-based scoring put a normal map (BC5_UNORM,
      // fmt=83) into colorTextures[1], which Remix then passed to
      // setSecondaryTexture() â€” corrupting the visible color. Penalize
      // 1/2-channel "data" formats so they never outrank a real color
      // texture, and bonus SRGB formats that are almost always albedo.
      auto isDataOnlyFormat = [](DXGI_FORMAT f) -> bool {
        switch (f) {
          case DXGI_FORMAT_BC4_TYPELESS: case DXGI_FORMAT_BC4_UNORM: case DXGI_FORMAT_BC4_SNORM:
          case DXGI_FORMAT_BC5_TYPELESS: case DXGI_FORMAT_BC5_UNORM: case DXGI_FORMAT_BC5_SNORM:
          case DXGI_FORMAT_R8_UNORM:     case DXGI_FORMAT_R8_SNORM:
          case DXGI_FORMAT_R8G8_UNORM:   case DXGI_FORMAT_R8G8_SNORM:
          case DXGI_FORMAT_R16_UNORM:    case DXGI_FORMAT_R16_SNORM:
          case DXGI_FORMAT_R16G16_UNORM: case DXGI_FORMAT_R16G16_SNORM:
          case DXGI_FORMAT_R16G16_FLOAT: case DXGI_FORMAT_R16_FLOAT:
            return true;
          default: return false;
        }
      };
      auto isSrgbFormat = [](DXGI_FORMAT f) -> bool {
        switch (f) {
          case DXGI_FORMAT_BC1_UNORM_SRGB:
          case DXGI_FORMAT_BC2_UNORM_SRGB:
          case DXGI_FORMAT_BC3_UNORM_SRGB:
          case DXGI_FORMAT_BC7_UNORM_SRGB:
          case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
          case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
          case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
            return true;
          default: return false;
        }
      };
      const bool dataOnly = isDataOnlyFormat(fmt);
      const bool srgbColor = isSrgbFormat(fmt);

      int score = 0;
      if (bc)                       score += 10;  // Block-compressed = always content
      if (hasMips)                  score += 5;   // Mipmapped = likely content
      if (!matchesRT)               score += 3;   // Different size from RT = likely content
      if (!isCurrentRT)             score += 2;   // Not actively rendering to it
      if (srgbColor)                score += 8;   // SRGB â€” almost always an albedo/color texture
      if (dataOnly)                 score -= 30;  // Normal/spec/roughness must never beat color
      score += std::max(0, 16 - (int)slot);       // Prefer lower slots (albedo first)

      // Currently bound as active RT â†’ negative score (only use as absolute last resort)
      if (isCurrentRT) score = -10;


      candidates.push_back({ slot, std::move(view), score, isCurrentRT });
    }

    // Sort by score descending â€” best content textures first.
    std::sort(candidates.begin(), candidates.end(),
      [](const TexCandidate& a, const TexCandidate& b) { return a.score > b.score; });
    }

    // Pick up to kMaxSupportedTextures (or 1 if ignoreSecondaryTextures is set).
    // If all have negative scores (all are currently-bound RTs), accept the
    // least-bad one rather than submitting zero textures.
    // NV-DXVK: when the RDEF classifier already bound albedo, skip the
    // scoring-driven writes so we don't overwrite the named albedo with a
    // guess. Still run the candidate list if RDEF produced nothing, so
    // UI/post-fx draws (no named SRVs) keep working as before.
    const uint32_t maxTextures = RtxOptions::ignoreSecondaryTextures()
                                ? 1u : LegacyMaterialData::kMaxSupportedTextures;
    bool pickedAny = rdefAlbedoBound;
    if (rdefAlbedoBound) {
      textureID = mat.colorTextures[1].isValid() && !mat.colorTextures[1].isImageEmpty() ? 2u : 1u;
    }
    if (!rdefAlbedoBound) {
      for (auto& c : candidates) {
        if (textureID >= maxTextures) break;
        // Skip currently-bound RTs unless we have no other option.
        if (c.isCurrentRT && !candidates.empty() && candidates[0].score > 0)
          continue;

        mat.colorTextures[textureID] = TextureRef(std::move(c.view));
        mat.colorTextureSlot[textureID] = c.slot;

        if (c.slot < D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) {
          D3D11SamplerState* samp = ps.samplers[c.slot];
          mat.samplers[textureID] = samp ? samp->GetDXVKSampler() : getDefaultSampler();
        } else {
          mat.samplers[textureID] = getDefaultSampler();
        }

        pickedAny = true;
        ++textureID;
      }
    }

    // If nothing was picked and there are candidates, take the best one anyway.
    // Remix with a dubious texture is better than Remix with no texture at all.
    if (!pickedAny && !candidates.empty()) {
      auto& c = candidates[0];
      mat.colorTextures[0] = TextureRef(Rc<DxvkImageView>(c.view));
      mat.colorTextureSlot[0] = c.slot;
      if (c.slot < D3D11_COMMONSHADER_SAMPLER_SLOT_COUNT) {
        D3D11SamplerState* samp = ps.samplers[c.slot];
        mat.samplers[0] = samp ? samp->GetDXVKSampler() : getDefaultSampler();
      } else {
        mat.samplers[0] = getDefaultSampler();
      }
      textureID = 1;
    }


    // Material defaults for the Remix legacy material pipeline.
    // D3D11 bakes blending/alpha into immutable state objects â€” we extract
    // what we can from BlendState and DepthStencilState below.
    mat.textureColorArg1Source  = RtTextureArgSource::Texture;
    mat.textureColorArg2Source  = RtTextureArgSource::None;
    mat.textureColorOperation   = DxvkRtTextureOperation::Modulate;
    mat.textureAlphaArg1Source  = RtTextureArgSource::Texture;
    mat.textureAlphaArg2Source  = RtTextureArgSource::None;
    mat.textureAlphaOperation   = DxvkRtTextureOperation::SelectArg1;
    mat.tFactor                 = engineAlbedoTint(snap, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr, mat.emissiveTexture.isValid());
    mat.textureColorArg2Source  = mat.tFactor != 0xFFFFFFFFu ? RtTextureArgSource::TFactor : RtTextureArgSource::None;
    const uint64_t additiveFade = engineAdditiveFade(snap, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr,
      snap.vsShader != nullptr ? snap.vsShader->GetCommonShader() : nullptr);
    mat.textureAlphaArg2Source  = additiveFade != 0 ? RtTextureArgSource::TFactor : RtTextureArgSource::None;
    mat.textureColorArg2Source  = additiveFade != 0 ? RtTextureArgSource::None : mat.textureColorArg2Source;
    mat.tFactor                 = additiveFade != 0 ? uint32_t(additiveFade)
                                : withWaterOpacity(mat.tFactor, snap, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr);
    const bool litLayer = additiveFade == 0 && ps.shader != nullptr && applyLitLayerOpacity(snap, ps.shader->GetCommonShader(),
      mat.tFactor, mat.textureAlphaArg2Source, mat.textureAlphaOperation, mat.sourceAlbedoIsPremultiplied);
    applyGlowSheet(snap, ps.shader != nullptr ? ps.shader->GetCommonShader() : nullptr,
      mat.tFactor, mat.textureColorArg2Source, mat.textureAlphaArg2Source,
      mat.screenSpaceEmissiveMaskTexture.isValid() && !mat.hasScreenSpaceEmissive ? UvDistortion::find(uint32_t(mat.screenSpaceEmissiveUv1RotScaleX.x)) : nullptr);
    mat.diffuseColorSource     = RtTextureArgSource::None;
    mat.specularColorSource     = RtTextureArgSource::None;

    // --- Blend state ---
    D3D11BlendState* blendState = snap.omCbState.ptr();
    if (blendState) {
      // NV-DXVK [perf]: read the blend signature from the per-state-object cache
      // (the same one premult uses) instead of a per-draw GetDesc1 struct copy.
      const BlendSig bsig = blendSigOf(blendState);

      mat.blendMode.enableBlending = bsig.blendEnable;
      mat.blendMode.colorSrcFactor = mapD3D11Blend(bsig.srcBlend, false);
      mat.blendMode.colorDstFactor = mapD3D11Blend(bsig.destBlend, false);
      mat.blendMode.colorBlendOp   = mapD3D11BlendOp(bsig.blendOp);
      mat.blendMode.alphaSrcFactor = mapD3D11Blend(bsig.srcBlendAlpha, true);
      mat.blendMode.alphaDstFactor = mapD3D11Blend(bsig.destBlendAlpha, true);
      mat.blendMode.alphaBlendOp   = mapD3D11BlendOp(bsig.blendOpAlpha);
      mat.blendMode.writeMask      = bsig.writeMask;

      litLayer && !mat.emissiveTexture.isValid() ? blendLitLayer(mat.blendMode, ps.shader->GetCommonShader()) : void();

      // AlphaToCoverage = D3D11's cutout transparency (foliage, fences, hair).
      if (bsig.alphaToCoverage) {
        mat.alphaTestEnabled       = true;
        mat.alphaTestCompareOp     = VK_COMPARE_OP_GREATER;
        mat.alphaTestReferenceValue = 128;
      }
      // Note: mat.sourceAlbedoIsPremultiplied was already resolved earlier
      // (alongside the TF2 cloud-fog capture) from the same blend desc.
      // Both gates now read from that single field â€” no duplicate D3D read.
    }


    // --- Alpha test from depth-stencil state ---
    // Some engines use stencil ops to simulate alpha test; detect write-mask-zero
    // with stencil as a proxy for "discard if alpha < ref".
    D3D11DepthStencilState* dsState = snap.omDsState.ptr();
    if (dsState && !mat.alphaTestEnabled) {
      const DepthSig dsig = depthSigOf(dsState);
      if (dsig.stencilEnable && dsig.frontStencilFunc == D3D11_COMPARISON_LESS) {
        mat.alphaTestEnabled        = true;
        mat.alphaTestCompareOp      = VK_COMPARE_OP_GREATER;
        mat.alphaTestReferenceValue  = dsig.stencilReadMask;
      }
    }

    // --- Alpha test from in-shader clip() against c_alphaTestReference ---
    // Titanfall 2 (and Source-engine descendants generally) do cutout
    // transparency in the pixel shader via clip()/discard against the
    // c_alphaTestReference uber-static constant, not via any fixed-function
    // D3D11 state. AlphaToCoverageEnable is false and no stencil proxy is
    // bound for those draws, so the two checks above never fire â€” leaving
    // every foliage / fence / grate / chain-link material to reach the path
    // tracer as fully opaque (the cutout holes get filled in solid).
    //
    // Recover the real alpha test by reading the constant the shader itself
    // uses: look up c_alphaTestReference in the bound PS's CBufUberStatic
    // cbuffer, require D3DReflect to confirm the shader actually samples it
    // (the `used` flag â€” a declared-but-unused field would carry stale data
    // from a prior draw), then read the live per-draw value out of the
    // mapped cbuffer. The shader's clip keeps the pixel when alpha >= ref,
    // hence GREATER_OR_EQUAL.
    // No if here: a live patch must not move the thread_locals below into another scope.
    mat.alphaTestReferenceValue = snap.cutout != 0u ? snap.cutout : mat.alphaTestReferenceValue;
    mat.alphaTestCompareOp      = snap.cutout != 0u ? VK_COMPARE_OP_GREATER_OR_EQUAL : mat.alphaTestCompareOp;
    mat.alphaTestEnabled        = snap.cutout != 0u || mat.alphaTestEnabled;
    if (!mat.alphaTestEnabled) {
      const auto* psShader = ps.shader.ptr();
      const auto* cs = psShader ? psShader->GetCommonShader() : nullptr;
      // (the FindCBuffer that used to be here moved into memoAlphaTestLoc)

      // The memo holds where the shader keeps its reference value; only the value is read here.
      const AlphaTestRdefLoc& atcLoc = memoAlphaTestLoc(cs);
      const uint8_t* const base = atcLoc.valid ? snap.cbBase(atcLoc.bindSlot) : nullptr;
      const size_t at = atcLoc.valid ? size_t(ps.constantBuffers[atcLoc.bindSlot].constantOffset) * 16 + atcLoc.offset : 0u;
      float atcRef = 0.0f;
      if (base != nullptr && at + sizeof(float) <= snap.cbByteWidth(atcLoc.bindSlot))
        std::memcpy(&atcRef, base + at, sizeof(float));
      if (std::isfinite(atcRef) && atcRef > 0.0f && atcRef <= 1.0f) {
        mat.alphaTestEnabled        = true;
        mat.alphaTestCompareOp      = VK_COMPARE_OP_GREATER_OR_EQUAL;
        mat.alphaTestReferenceValue = static_cast<uint8_t>(std::lround(atcRef * 255.0f));
      }
    }

    // NV-DXVK [SV_Coverage hide gate]: PSes that write the programmable
    // MSAA sample mask (SV_Coverage / oMask) are doing sub-pixel
    // dithered alpha. Rasterization drops MSAA samples to fake smooth
    // transparency; ray tracing has no MSAA so the same shader writes
    // full RGBA on every pixel â€” producing the visible BOXY corruption
    // that floods the TF2 3D-skybox at the level intro. Path tracer
    // can't reconstruct the sample masking, so the right answer is to
    // hide the surface (rays pass through to atmosphere/miss). Plumbed
    // to instance_manager via mat.sourcePsWritesCoverageMask.
    {
      const auto psPtrCov = ps.shader.ptr();
      const D3D11CommonShader* psCommonCov =
        (psPtrCov != nullptr) ? psPtrCov->GetCommonShader() : nullptr;
      if (psCommonCov != nullptr && psCommonCov->WritesCoverageMask() && !isDitherFadeShading(psCommonCov)) {
        mat.sourcePsWritesCoverageMask = true;
      }
    }

    // NV-DXVK [IgnoreAlpha structural gate]: classify truly-opaque draws.
    // After the three alpha-test detection paths above have run (Alpha-
    // ToCoverage, depth-stencil proxy, in-shader clip() against
    // c_alphaTestReference), if NONE fired AND the draw has blend
    // disabled, the alpha channel of the bound texture is not load-
    // bearing for this surface. The PS either never samples .w (verified
    // for the 0x2a729 mountain VS â€” FS_44db6ff9 samples t0.xyz only and
    // hardcodes o0.w = 1.0) or uses it for math that we don't apply.
    // Without this override the sampled alpha leaks into Remix's
    // `opacity` field; calcOpaqueSurfaceMaterialOpacity should force
    // opacity = 1.0 via the isFullyOpaque short-circuit, but per the
    // [Coverage] OpacityLow region the path isn't firing for ~33k
    // pixels on this VS â€” likely because isFullyOpaque is computed
    // from a different code path (legacyAlphaState branch derives
    // alphaTestType per-draw and only treats kAlways as opaque). The
    // IGNORE_ALPHA_CHANNEL flag handles the bypass at the slang side
    // unconditionally.
    //
    // Risk: shaders that use alpha for something other than alpha-test
    // without setting blend would lose that alpha. Mitigated by the
    // alphaTestEnabled check â€” every alpha-tested PS (foliage, fences,
    // hair) has already been caught by the c_alphaTestReference probe
    // (outcome=6 in [AlphaTestDiag]), so they're excluded. The
    // remaining set is "blend off + no alpha-test", which by definition
    // doesn't use alpha for rendering.
    {
      D3D11BlendState* bsForAlpha = snap.omCbState.ptr();
      if (!mat.alphaTestEnabled && bsForAlpha != nullptr) {
        if (!blendSigOf(bsForAlpha).blendEnable) {
          mat.sourceForceIgnoreAlphaChannel = ps.shader == nullptr || !drawsCockpitScreen(ps.shader->GetCommonShader());
        }
      }
    }

    mat.updateCachedHash();
  }

  // Floats of the bound pixel shader's CBufCommonPerCamera, as the game last wrote them.
  static bool psPerCameraFloats(const D3D11ContextState& st, const char* field, float* v, size_t count) {
    const auto loc = st.ps.shader->GetCommonShader()->FindCBField("CBufCommonPerCamera", field);
    if (!loc || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
    const auto& cb = st.ps.constantBuffers[loc->slot];
    if (cb.buffer == nullptr) return false;
    size_t len = 0;
    const uint8_t* p = stagedCbBytes(cb.buffer.ptr(), len);
    if (p == nullptr) {
      p = reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr);
      len = cb.buffer->Desc()->ByteWidth;
    }
    const size_t at = size_t(cb.constantOffset) * 16 + loc->offset;
    if (p == nullptr || at + count * sizeof(float) > len) return false;
    std::memcpy(v, p + at, count * sizeof(float));
    for (size_t i = 0; i < count; ++i)
      if (!std::isfinite(v[i])) return false;
    return true;
  }

  static bool psPerCameraFloat(const D3D11ContextState& st, const char* field, float& v) {
    return psPerCameraFloats(st, field, &v, 1) && v > 0.0f;
  }

  // The 3D skybox's own distance fog, from the dome's draw. Its heights are kept relative to
  // that camera, which is not the one Remix looks through, and its lengths are brought to the
  // size Remix draws the skybox at.
  // ponytail: c_fogColorFactor is taken as 1, which it is on every dome seen.
  static void captureSkyFog(const D3D11ContextState& st) {
    float origin[3];
    EngineFog::Params fog = {};
    if (cameraFloats(st, "c_fogParams", &fog.k[0][0], 20) && cameraFloats(st, "c_cameraOrigin", origin, 3)) {
      const float scale = std::max(RtxOptions::skyReprojectScale(), 1e-3f);
      for (int i = 0; i < 3; ++i)
        fog.k[0][i] /= scale;                              // densities, per unit
      fog.k[1][3] *= scale;                                // offset of the distance
      fog.k[4][0] = (fog.k[4][0] - origin[2]) * scale;     // bottom, top
      fog.k[4][1] = (fog.k[4][1] - origin[2]) * scale;
      fog.k[4][2] /= scale;                                // 1 / (top - bottom)
    } else {
      fog = {};
    }
    if (!cameraFloats(st, "c_maxLightingValue", &fog.k[4][3], 1)) fog.k[4][3] = 0.0f;
    EngineFog::sky().set(fog);
  }

  // Keeps the main camera's distance fog for EngineFog, once per frame. The 3D skybox has a
  // camera and a fog of its own, so the draw's camera must stand where Remix's does.
  static void captureEngineFog(const D3D11ContextState& st, uint32_t frame, const Vector3& main) {
    static std::atomic<uint32_t> s_fogFrame { UINT32_MAX };
    if (s_fogFrame.load(std::memory_order_relaxed) == frame)
      return;
    float origin[3];
    EngineFog::Params fog;
    static_assert(sizeof(fog) == 20 * sizeof(float));
    if (!cameraFloats(st, "c_fogParams", &fog.k[0][0], 20) || !cameraFloats(st, "c_cameraOrigin", origin, 3))
      return;
    // ponytail: last frame's camera, so 128 units of slack; the skybox camera could pass within
    // that of its own origin. Compare fields of view as well if fog ever flickers.
    if (std::abs(origin[0] - main.x) + std::abs(origin[1] - main.y) + std::abs(origin[2] - main.z) > 128.0f)
      return;
    // Another camera stands in the same place with its fog off (k0 all 0), and which of the two
    // draws first changes from frame to frame: the fog flickered (2026-12-24). No fog is only
    // believed once nothing has had any for a while.
    static std::atomic<uint32_t> s_foggedFrame { 0u };
    if (fog.k[0][3] > 0.0f)
      s_foggedFrame.store(frame, std::memory_order_relaxed);
    else if (frame - s_foggedFrame.load(std::memory_order_relaxed) < 60u)
      return;
    s_fogFrame.store(frame, std::memory_order_relaxed);
    EngineFog::get().set(fog);

    static std::atomic<float> s_loggedColor { -1.0f };
    if (s_loggedColor.exchange(fog.k[1][0]) != fog.k[1][0]) {
      std::string o = "[EngineFog]";
      for (int i = 0; i < 5; ++i)
        o += str::format(" k", i, "=", fog.k[i][0], ",", fog.k[i][1], ",", fog.k[i][2], ",", fog.k[i][3]);
      Logger::info(o);
    }
  }

  // The outlines the game puts around objects it wants noticed, such as weapons to pick up. It draws them into pictures of
  // their own and lays those over the scene at the end (PS 4ef336e5, one card per tile of the screen). Remix's picture
  // replaces that scene, so they go into the layer over Remix's picture, as particles do.
  static bool isOutlineLayer(const D3D11ContextState& st) {
    const D3D11CommonShader* const psc = st.ps.shader != nullptr ? st.ps.shader->GetCommonShader() : nullptr;
    D3D11RenderTargetView* const rtv = st.om.renderTargetViews[0].ptr();
    if (psc == nullptr || psc->FindCBuffer("CBufHighlightPostProcessStatic") == nullptr || psc->FindResourceSlot("colorBuffer") == UINT32_MAX
        || rtv == nullptr || rtv->GetImageView() == nullptr
        || st.om.cbState == nullptr || !st.om.cbState->Desc()->RenderTarget[0].BlendEnable)
      return false;
    ONCE(Logger::warn(str::format("[GameHighlight] outlines are laid over the picture, the game's blend=", uint32_t(st.om.cbState->Desc()->RenderTarget[0].SrcBlend),
      ",", uint32_t(st.om.cbState->Desc()->RenderTarget[0].DestBlend))));
    return true;
  }

  // While a shield is held, what glows in the hand is the shield's: it runs for seconds, and as a muzzle flash it lit
  // the whole forest white (2026-12-26). The shield's own surface is in the scene and gives the light.

  static void noteHeldShield(const D3D11ContextState& st, D3D11BlendState* blend, uint32_t frame) {
    if (st.rs.viewports[0].MaxDepth < 1.0f && st.ps.shader != nullptr && drawsShield(st.ps.shader->GetCommonShader(), blend)) {
      static uint32_t s_since = 0;
      if (frame - g_heldShieldFrame > 3u) {
        Logger::info(str::format("[ShieldUp] game f=", frame, " last one f=", s_since, "..", g_heldShieldFrame));
        s_since = frame;
      }
      g_heldShieldFrame = frame;
    }
  }

  // The cards of one particle draw as triangles in the world, for the light they give: see captureFireLight.
  struct FireCards {
    struct Vertex { float position[3]; uint32_t color; float texcoord[2]; };
    std::vector<Vertex>   vertices;
    std::vector<uint32_t> indices;    // a list of triangles
    AxisAlignedBoundingBox bounds;
    float tint = 0.0f;                // c_overbrightFactor * c_intensity, and what the shaders multiply in themselves
    bool  additive = false;
    Rc<DxvkImageView> texture, ramp;  // BaseTexture; ColorRamp, or none
    Vector3 flash, flashAt;           // muzzle flash: light given times area, before the ramp's colour; and its middle
    GunEffectDraw gunEffect;          // the same for the picture, smoke included
  };

  // What a particle draw is to the rest of the scene, besides its picture.
  struct CardLight {
    std::vector<FireCards::Vertex> vertices;   // the same cards without the fade near the camera, when that differs
    bool glows = false;                        // gives light of its own
  };

  // All that a particle draw's cards are made of, copied while the draw is at hand. Making them is a job (makeCards).
  struct CardSource {
    struct Field { size_t at = SIZE_MAX; uint32_t stride = 0; VkFormat format = VK_FORMAT_UNDEFINED; };
    FireCards cards;            // the picture, how it blends, and a strip's triangles
    bool points = false;        // a card each, or else a strip along a curve
    bool sky    = false;        // stands in the 3D skybox
    bool gun    = false;        // drawn with the gun's camera
    bool shieldHeld = false;
    UINT count = 0;             // points, or a strip's vertices
    float model[12], camera[3], clip[16], crop[2] = { 1.0f, 1.0f }, limits[6] = {}, anchor[3] = {};
    Matrix4d worldProjection;
    std::array<Field, 8> fields;
    std::vector<uint8_t> bytes; // the vertices, as the game wrote them
  };

  // Vertex copies that are done with, for the next draws: a new one for each took the drawing thread longer than the copying.
  struct CardBytes {
    std::mutex mu;
    std::vector<std::vector<uint8_t>> free;
    std::vector<uint8_t> take() {
      std::lock_guard<std::mutex> lk(mu);
      if (free.empty()) return {};
      std::vector<uint8_t> bytes = std::move(free.back());
      free.pop_back();
      return bytes;
    }
    void give(std::vector<uint8_t>&& bytes) {
      bytes.clear();
      std::lock_guard<std::mutex> lk(mu);
      if (free.size() < 1024u) free.push_back(std::move(bytes));
    }
  };
  static CardBytes& cardBytes() { static CardBytes s_bytes; return s_bytes; }

  // Which test of readCards turned the last draw away. For noteCards. Frame thread only.
  static const char*& cardsRefused() { static const char* s_why = ""; return s_why; }

  // Does in numbers what the game's particle shaders do: a card per point (VS 06fb7b3b, 2bd8b716, 6adb6392 and their
  // geometry shader), or a strip along a curve for lightning and beams (VS 59360e9f). Null for anything else.
  // The game shrinks and fades a card that would fill the screen, to keep it out of the player's face. The camera sees
  // that; the light does not (light.vertices), because a fire must not go dark when walked up to.
  // The gun's effects, muzzle flash included, are drawn with a zoom of the gun's own. They are moved to where the
  // room's camera sees the same picture, as the gun itself is (perspectiveCorrection in rtx_instance_manager.cpp).
  // The 3D skybox's are brought to their full size, as its models are (nativeModelsSubmit).
  static std::shared_ptr<CardSource> readCards(const D3D11ContextState& st, D3D11BlendState* bs, bool indexed, UINT count, UINT start, INT base,
                                               const Matrix4d& worldProjection, bool shieldHeld) {
    const bool points = st.ia.primitiveTopology == D3D11_PRIMITIVE_TOPOLOGY_POINTLIST;
    const bool strip = st.ia.primitiveTopology == D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP;
    cardsRefused() = st.vs.shader == nullptr || st.ps.shader == nullptr ? "no shader" : bs == nullptr ? "no blend state"
      : st.ia.inputLayout == nullptr ? "no input layout" : st.om.depthStencilView == nullptr ? "no depth view" : "topology or count";
    if (st.vs.shader == nullptr || st.ps.shader == nullptr || bs == nullptr || st.ia.inputLayout == nullptr || st.om.depthStencilView == nullptr
        || points == indexed || (!points && !strip && st.ia.primitiveTopology != D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST) || count == 0 || count > 65536u)
      return nullptr;
    const D3D11CommonShader* vsc = st.vs.shader->GetCommonShader();
    const D3D11CommonShader* psc = st.ps.shader->GetCommonShader();
    const auto read = [](const auto& stage, const D3D11CommonShader* cs, const char* buffer, const char* field, float* dst, size_t n) {
      const auto loc = cs->FindCBField(buffer, field);
      if (!loc || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const auto& cb = stage.constantBuffers[loc->slot];
      if (cb.buffer == nullptr) return false;
      const auto mapped = cb.buffer->GetMappedSlice();
      const size_t at = size_t(cb.constantOffset) * 16 + loc->offset;
      if (mapped.mapPtr == nullptr || at + n * sizeof(float) > cb.buffer->Desc()->ByteWidth) return false;
      memcpyFromWC(dst, reinterpret_cast<const uint8_t*>(mapped.mapPtr) + at, n * sizeof(float));
      return true;
    };

    const auto source = std::make_shared<CardSource>();
    FireCards& cards = source->cards;
    // A point's radius over its distance: smallest, largest, where it starts to fade, where it is gone. Then the distance
    // where the far fade starts, and 1 / its length. One after the other in the buffer.
    float viewportMaxZ = 0.0f, overbright = 1.0f, intensity = 1.0f, additiveWeight = 0.0f;
    const auto& target = bs->Desc()->RenderTarget[0];
    cardsRefused() = "constants or blend";
    if (!read(st.vs, vsc, "CBufSpriteCard", points ? "c_sizeFactorMin" : "c_cropFactor", points ? source->limits : source->crop, points ? 6 : 2)
        || !read(st.vs, vsc, "CBufModelInstance", "c_modelInst", source->model, 12)
        || !read(st.vs, vsc, "CBufCommonPerCamera", "c_cameraOrigin", source->camera, 3)
        || !read(st.vs, vsc, "CBufCommonPerCamera", "c_cameraRelativeToClip", source->clip, 16)
        || !read(st.ps, psc, "CBufCommonPerCamera", "c_viewportMaxZ", &viewportMaxZ, 1)
        || !target.BlendEnable || target.BlendOp != D3D11_BLEND_OP_ADD
        || (target.DestBlend != D3D11_BLEND_ONE && target.DestBlend != D3D11_BLEND_INV_SRC_ALPHA))
      return nullptr;
    source->sky = isSkyCamera(source->camera);
    cardsRefused() = "sky anchor";
    if (source->sky && g_engineSkyMainAnchorValid == 0u)
      return nullptr;
    std::copy_n(&g_engineSkyMainAnchor[0], 3, source->anchor);
    source->gun = !source->sky && viewportMaxZ < 1.0f;   // the gun's camera has the front tenth of the depth to itself
    read(st.ps, psc, "CBufSpriteCard", "c_overbrightFactor", &overbright, 1);
    read(st.ps, psc, "CBufSpriteCard", "c_intensity", &intensity, 1);
    const auto view = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? st.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    cards.additive = bs->Desc()->RenderTarget[0].BlendEnable && bs->Desc()->RenderTarget[0].DestBlend == D3D11_BLEND_ONE;
    cards.texture = view("BaseTexture");
    cards.ramp = view("ColorRamp");
    cardsRefused() = "no BaseTexture";
    if (cards.texture == nullptr)
      return nullptr;
    cardsRefused() = "vertices";
    if (cards.additive && read(st.ps, psc, "CBufSpriteCard", "c_additiveBlendWeight", &additiveWeight, 1))
      intensity *= 1.0f + additiveWeight;
    cards.tint = overbright * intensity * 4.0f;   // the vertex shader's colour is the square of the point's, times 4

    // What the game wrote this frame, or the copy kept of a buffer that never changes.
    const auto readable = [](D3D11Buffer* buffer) -> const uint8_t* {
      if (buffer == nullptr) return nullptr;
      const void* mapped = buffer->GetMappedSlice().mapPtr;
      if (mapped != nullptr) return reinterpret_cast<const uint8_t*>(mapped);
      const auto& kept = buffer->GetImmutableData();
      return kept.size() >= buffer->Desc()->ByteWidth ? kept.data() : reinterpret_cast<const uint8_t*>(buffer->GetBuffer()->mapPtr(0));   // null in video memory
    };

    // The triangles of a strip, and which vertices they need.
    UINT first = start, vertexCount = count;
    if (indexed) {
      const auto& ib = st.ia.indexBuffer;
      const size_t size = ib.format == DXGI_FORMAT_R32_UINT ? 4 : 2;
      const uint8_t* const data = readable(ib.buffer.ptr());
      if (data == nullptr || ib.offset + (size_t(start) + count) * size > ib.buffer->Desc()->ByteWidth) {
        ONCE(Logger::warn(str::format("[FireLight] indices of a strip not readable, usage=", ib.buffer != nullptr ? uint32_t(ib.buffer->Desc()->Usage) : 99u,
          " bytes=", ib.buffer != nullptr ? ib.buffer->Desc()->ByteWidth : 0u, " start=", start, " count=", count)));
        return nullptr;
      }
      static thread_local std::vector<uint8_t> bytes;
      bytes.resize(count * size);
      memcpyFromWC(bytes.data(), data + ib.offset + size_t(start) * size, bytes.size());
      const uint32_t cut = size == 4 ? UINT32_MAX : 0xFFFFu;
      uint32_t last[2] = { cut, cut }, lowest = UINT32_MAX, highest = 0;
      for (UINT i = 0; i < count; ++i) {
        uint32_t index = 0;
        std::memcpy(&index, &bytes[i * size], size);
        if (index != cut) { lowest = std::min(lowest, index); highest = std::max(highest, index); }
        if (!strip) { cards.indices.push_back(index); continue; }
        // Which way round does not matter: both sides glow.
        if (index != cut && last[0] != cut && last[1] != cut && index != last[0] && index != last[1] && last[0] != last[1])
          cards.indices.insert(cards.indices.end(), { last[0], last[1], index });
        last[0] = index == cut ? cut : last[1];
        last[1] = index;
      }
      if (cards.indices.size() < 3 || highest - lowest >= 65536u || int64_t(base) + lowest < 0)
        return nullptr;
      cards.indices.resize(cards.indices.size() / 3 * 3);
      for (uint32_t& index : cards.indices) index -= lowest;
      first = UINT(base + int64_t(lowest));
      vertexCount = highest - lowest + 1;
    }

    // A point: position, colour, one frame's corners, the next frame's, { blend, spin, radius, flip }, and in some an
    // opacity more (VS 2bd8b716).
    // A strip, in the shader's own order: { along, across, along the picture }, first colour, four points of the
    // curve with their widths, the picture's corners, last colour.
    const auto& semantics = st.ia.inputLayout->GetRtxSemantics();
    std::array<size_t, D3D11_IA_VERTEX_INPUT_RESOURCE_SLOT_COUNT> copied;
    copied.fill(SIZE_MAX);
    uint32_t order = 0;
    for (const auto& s : semantics) {
      const bool texcoord = std::strcmp(s.name, "TEXCOORD") == 0;
      const uint32_t field = !points ? order++ : std::strcmp(s.name, "POSITION") == 0 && s.index == 0 ? 0u : std::strcmp(s.name, "COLOR") == 0 && s.index == 0 ? 1u
                           : texcoord && s.index < 4 ? 2u + s.index : 8u;
      if (field >= 8u || s.perInstance || s.inputSlot >= std::min(st.ia.vertexBuffers.size(), copied.size())) continue;
      const auto& vb = st.ia.vertexBuffers[s.inputSlot];
      const uint8_t* const data = vb.stride != 0 ? readable(vb.buffer.ptr()) : nullptr;
      if (data == nullptr || size_t(vb.offset) + (size_t(first) + vertexCount) * vb.stride > vb.buffer->Desc()->ByteWidth) continue;
      size_t& at = copied[s.inputSlot];
      if (at == SIZE_MAX) {
        if (source->bytes.capacity() == 0u) source->bytes = cardBytes().take();
        at = source->bytes.size();
        source->bytes.resize(at + size_t(vertexCount) * vb.stride);
        memcpyFromWC(source->bytes.data() + at, data + vb.offset + size_t(first) * vb.stride, size_t(vertexCount) * vb.stride);
      }
      source->fields[field] = { at + s.byteOffset, vb.stride, s.format };
    }
    source->points = points;
    source->shieldHeld = shieldHeld;
    source->count = vertexCount;
    source->worldProjection = worldProjection;
    return source;
  }

  // Where a particle's picture has anything in it, so that its card need not reach over the empty border. A ray pays for
  // every card it crosses, and it crosses about seven per pixel where a battle is on.
  struct CardPicture {
    uint32_t width = 0, height = 0;
    std::vector<uint32_t> covers, glows;   // texels above and left of a corner that cover, or give light; (width + 1) by (height + 1)

    // How far the card must reach, -1 to 1 each way: { left, right, top, bottom } along the corners' su and sv.
    // margin: texels to keep around what is found. False when there is nothing in this frame of the picture.
    bool reach(bool byLight, const float (&frame)[4], float margin, float (&range)[4]) const {
      const std::vector<uint32_t>& sums = byLight ? glows : covers;
      const float u0 = std::min(frame[0], frame[2]), u1 = std::max(frame[0], frame[2]), v0 = std::min(frame[1], frame[3]), v1 = std::max(frame[1], frame[3]);
      if (!(u0 >= 0.0f && v0 >= 0.0f && u1 <= 1.0f && v1 <= 1.0f && u1 > u0 && v1 > v0))
        return true;   // repeats the picture
      const uint32_t left = uint32_t(u0 * width), right  = std::min(uint32_t(std::ceil(u1 * width)),  width);
      const uint32_t top  = uint32_t(v0 * height), bottom = std::min(uint32_t(std::ceil(v1 * height)), height);
      const auto empty = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        const size_t row = width + 1u;
        return sums[y1 * row + x1] + sums[y0 * row + x0] == sums[y0 * row + x1] + sums[y1 * row + x0];
      };
      if (empty(left, top, right, bottom))
        return false;
      // The furthest that each side can come in with nothing behind it.
      const auto furthest = [](uint32_t length, const auto& emptyFor) {
        uint32_t low = 0u, high = length;
        while (low < high) {
          const uint32_t middle = (low + high + 1u) / 2u;
          if (emptyFor(middle)) low = middle; else high = middle - 1u;
        }
        return float(low);
      };
      const float fromLeft   = furthest(right - left, [&](uint32_t n) { return empty(left, top, left + n, bottom); });
      const float fromRight  = furthest(right - left, [&](uint32_t n) { return empty(right - n, top, right, bottom); });
      const float fromTop    = furthest(bottom - top, [&](uint32_t n) { return empty(left, top, right, top + n); });
      const float fromBottom = furthest(bottom - top, [&](uint32_t n) { return empty(left, bottom - n, right, bottom); });
      const float su0 = std::max((left + fromLeft - margin) / width, u0),   su1 = std::min((right - fromRight + margin) / width, u1);
      const float sv0 = std::max((top + fromTop - margin) / height, v0),    sv1 = std::min((bottom - fromBottom + margin) / height, v1);
      // The corner at 1 has frame[0] and frame[1], the one at -1 frame[2] and frame[3].
      const auto along = [](float x, float from, float to) { return std::clamp(2.0f * (x - from) / (to - from) - 1.0f, -1.0f, 1.0f); };
      const float a = along(su0, frame[2], frame[0]), b = along(su1, frame[2], frame[0]);
      const float c = along(sv0, frame[3], frame[1]), d = along(sv1, frame[3], frame[1]);
      range[0] = std::min(a, b); range[1] = std::max(a, b);
      range[2] = std::min(c, d); range[3] = std::max(c, d);
      return true;
    }
  };

  struct CardPictures {
    std::mutex lock;
    std::unordered_map<const DxvkImage*, std::shared_ptr<const CardPicture>> ready;
    std::shared_ptr<const CardPicture> find(const Rc<DxvkImageView>& view) {
      std::lock_guard<std::mutex> guard(lock);
      const auto found = view != nullptr ? ready.find(view->image().ptr()) : ready.end();
      return found != ready.end() ? found->second : nullptr;
    }
  };
  static CardPictures& cardPictures() {
    static CardPictures s_pictures;
    return s_pictures;
  }

  // Fetches the picture for the cards to come: copied once, at 256 texels or less, and read some frames later. CS thread only.
  static void takeCardPicture(DxvkContext* ctx, const Rc<DxvkImageView>& view) {
    struct Copy { Rc<DxvkImage> source; Rc<DxvkBuffer> buffer; VkExtent3D extent = {}; uint32_t asked = 0, used = 0; bool done = false; };
    static std::map<const DxvkImage*, Copy>& s_copies = *new std::map<const DxvkImage*, Copy>();   // must not outlive the device at exit
    static uint32_t s_frame = 0, s_copied = 0, s_swept = 0;
    const uint32_t frame = ctx->getDevice()->getCurrentFrameId();
    if (frame != s_frame) {
      s_frame = frame;
      s_copied = 0;
    }
    if (frame - s_swept >= 256u) {
      s_swept = frame;
      std::lock_guard<std::mutex> guard(cardPictures().lock);
      for (auto it = s_copies.begin(); it != s_copies.end();) {
        if (frame - it->second.used < 1024u) { ++it; continue; }
        cardPictures().ready.erase(it->first);
        it = s_copies.erase(it);
      }
    }
    if (view == nullptr)
      return;
    const Rc<DxvkImage>& source = view->image();
    const auto known = s_copies.find(source.ptr());
    if (known == s_copies.end()) {
      if (s_copied >= 4u)
        return;
      Copy copy;
      copy.source = source;   // held, so that the pointer stays this image's
      copy.asked = copy.used = frame;
      uint32_t level = 0u;
      while (level + 1u < source->info().mipLevels && std::max(source->mipLevelExtent(level).width, source->mipLevelExtent(level).height) > 256u)
        ++level;
      copy.extent = source->mipLevelExtent(level);
      // One that is drawn to changes. One that is large and has no smaller one is not worth it.
      if (source->info().type != VK_IMAGE_TYPE_2D || source->info().sampleCount != VK_SAMPLE_COUNT_1_BIT || (source->info().usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)
          || std::max(copy.extent.width, copy.extent.height) > 1024u) {
        copy.done = true;
        Logger::info(str::format("[CardPicture] refused ", source->info().extent.width, "x", source->info().extent.height, " levels=", source->info().mipLevels,
          " format=", uint32_t(source->info().format), " usage=0x", std::hex, uint32_t(source->info().usage), std::dec));
        s_copies.emplace(source.ptr(), std::move(copy));
        return;
      }
      ++s_copied;
      DxvkImageCreateInfo info = {};
      info.type        = VK_IMAGE_TYPE_2D;
      info.format      = VK_FORMAT_R32G32B32A32_SFLOAT;
      info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      info.extent      = copy.extent;
      info.numLayers   = 1;
      info.mipLevels   = 1;
      info.usage       = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      info.stages      = VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access      = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      info.tiling      = VK_IMAGE_TILING_OPTIMAL;
      info.layout      = VK_IMAGE_LAYOUT_GENERAL;
      const Rc<DxvkImage> plain = ctx->getDevice()->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "card picture");
      DxvkBufferCreateInfo bufferInfo = {};
      bufferInfo.size   = VkDeviceSize(copy.extent.width) * copy.extent.height * 16u;
      bufferInfo.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bufferInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
      bufferInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
      copy.buffer = ctx->getDevice()->createBuffer(bufferInfo,
        VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), DxvkMemoryStats::Category::RTXBuffer, "card picture copy");
      VkImageBlit region = {};
      region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, level, view->info().minLayer, 1 };
      region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
      region.srcOffsets[1] = region.dstOffsets[1] = { int32_t(copy.extent.width), int32_t(copy.extent.height), 1 };
      ctx->blitImage(plain, VkComponentMapping(), source, VkComponentMapping(), region, VK_FILTER_NEAREST);
      ctx->copyImageToBuffer(copy.buffer, 0, 16u, 16u, plain, region.dstSubresource, { 0, 0, 0 }, copy.extent);
      s_copies.emplace(source.ptr(), std::move(copy));
      return;
    }

    Copy& copy = known->second;
    copy.used = frame;
    if (copy.done || frame - copy.asked < 4u || copy.buffer->isInUse())
      return;
    copy.done = true;
    std::vector<float> texels(size_t(copy.extent.width) * copy.extent.height * 4u);
    memcpyFromWC(texels.data(), copy.buffer->mapPtr(0), texels.size() * sizeof(float));
    copy.buffer = nullptr;
    const auto picture = std::make_shared<CardPicture>();
    picture->width = copy.extent.width;
    picture->height = copy.extent.height;
    const size_t row = picture->width + 1u;
    picture->covers.resize(row * (picture->height + 1u));
    picture->glows.resize(row * (picture->height + 1u));
    for (size_t y = 0; y < picture->height; ++y) {
      uint32_t covers = 0u, glows = 0u;
      for (size_t x = 0; x < picture->width; ++x) {
        // As the shaders see it: smoke is often a single channel that the view reads as opacity.
        const float* const raw = &texels[(y * picture->width + x) * 4u];
        const VkComponentMapping& from = view->info().swizzle;
        const auto channel = [raw](VkComponentSwizzle s, int own) {
          return s == VK_COMPONENT_SWIZZLE_ZERO ? 0.0f : s == VK_COMPONENT_SWIZZLE_ONE ? 1.0f
               : raw[s == VK_COMPONENT_SWIZZLE_IDENTITY ? own : int(s) - int(VK_COMPONENT_SWIZZLE_R)];
        };
        const float t[4] = { channel(from.r, 0), channel(from.g, 1), channel(from.b, 2), channel(from.a, 3) };
        covers += t[3] > 1.0f / 1024.0f ? 1u : 0u;
        glows  += std::max(t[0], std::max(t[1], t[2])) * t[3] > 1.0e-4f ? 1u : 0u;
        picture->covers[(y + 1u) * row + x + 1u] = picture->covers[y * row + x + 1u] + covers;
        picture->glows [(y + 1u) * row + x + 1u] = picture->glows [y * row + x + 1u] + glows;
      }
    }
    Logger::info(str::format("[CardPicture] ", source->info().extent.width, "x", source->info().extent.height, " read at ", picture->width, "x", picture->height,
      " format=", uint32_t(source->info().format), " of 100 texels ", 100u * picture->covers.back() / (picture->width * picture->height), " cover and ",
      100u * picture->glows.back() / (picture->width * picture->height), " glow"));
    // Nothing at all in it means that it was not there yet, not that the game draws nothing.
    if (picture->covers.back() == 0u)
      return;
    // Opacity alone: the colour comes from the ramp or the point.
    if (picture->glows.back() == 0u)
      picture->glows = picture->covers;
    std::lock_guard<std::mutex> guard(cardPictures().lock);
    cardPictures().ready[source.ptr()] = picture;
  }

  // What noteCards prints of the cards the workers made, by the screen they cover, which is what a ray pays for: all, those
  // left out because their opacity rounds to nothing, those at 2 of 255 or less, and what CardPicture cut away.
  struct CardCounts { std::atomic<uint32_t> made { 0u }, clear { 0u }, faint { 0u }, cut { 0u }; };
  static CardCounts& cardCounts() {
    static CardCounts s_counts;
    return s_counts;
  }

  static void makeCards(CardSource& source, CardLight& light) {
    FireCards& cards = source.cards;
    const bool points = source.points, gun = source.gun;
    const UINT count = source.count;
    const float (&model)[12] = source.model, (&camera)[3] = source.camera, (&clip)[16] = source.clip, (&crop)[2] = source.crop, (&limits)[6] = source.limits;
    const auto& fields = source.fields;
    const auto decode = [&source](const CardSource::Field& f, UINT i, float (&v)[4]) {
      const size_t size = f.format == VK_FORMAT_R32G32B32A32_SFLOAT ? 16 : f.format == VK_FORMAT_R32G32B32_SFLOAT ? 12
                        : f.format == VK_FORMAT_R32G32_SFLOAT ? 8 : f.format == VK_FORMAT_R8G8B8A8_UNORM || f.format == VK_FORMAT_R32_SFLOAT ? 4 : 0;
      if (f.at == SIZE_MAX || size == 0 || f.at + size_t(i) * f.stride + size > source.bytes.size()) return false;
      const uint8_t* const bytes = source.bytes.data() + f.at + size_t(i) * f.stride;
      if (f.format == VK_FORMAT_R8G8B8A8_UNORM) for (int c = 0; c < 4; ++c) v[c] = bytes[c] / 255.0f;
      else std::memcpy(v, bytes, size);
      return true;
    };

    const Vector3 right = normalize(Vector3(clip[0], clip[1], clip[2])), up = normalize(Vector3(clip[4], clip[5], clip[6]));
    const Vector3 forward = normalize(Vector3(clip[12], clip[13], clip[14]));
    float p[4] = {}, c[4] = {}, uv[4] = {}, uvNext[4] = {}, shape[4] = {}, brightest = 0.0f;
    bool faded = false;
    const auto byte = [](float x) { return uint32_t(std::clamp(x, 0.0f, 1.0f) * 255.0f + 0.5f); };
    const auto add = [&](const Vector3& q, float r, float g, float b, float a, float u, float v) {
      cards.vertices.push_back({ { q.x, q.y, q.z }, byte(b) | byte(g) << 8 | byte(r) << 16 | byte(a) << 24, { u, v } });
      for (int axis = 0; axis < 3; ++axis) {
        cards.bounds.minPos[axis] = std::min(cards.bounds.minPos[axis], q[axis]);
        cards.bounds.maxPos[axis] = std::max(cards.bounds.maxPos[axis], q[axis]);
      }
    };
    const auto toWorld = [&](const Vector3& q) {
      return Vector3(model[0] * q.x + model[1] * q.y + model[2]  * q.z + model[3]  + camera[0],
                     model[4] * q.x + model[5] * q.y + model[6]  * q.z + model[7]  + camera[1],
                     model[8] * q.x + model[9] * q.y + model[10] * q.z + model[11] + camera[2]);
    };
    cards.vertices.reserve(points ? size_t(count) * 4 : size_t(count));
    // The muzzle flash's light goes by the size of its cards, so those keep theirs.
    const std::shared_ptr<const CardPicture> picture = points && !gun ? cardPictures().find(cards.texture) : nullptr;

    for (UINT i = 0; !points && i < count; ++i) {
      float where[4] = {}, curve[4][4], end[4];
      if (!decode(fields[0], i, where) || !decode(fields[1], i, c) || !decode(fields[2], i, curve[0]) || !decode(fields[3], i, curve[1])
          || !decode(fields[4], i, curve[2]) || !decode(fields[5], i, curve[3]) || !decode(fields[6], i, uv) || !decode(fields[7], i, end)) {
        ONCE(Logger::warn("[FireLight] strip not readable"));
        cards.vertices.clear();
        return;
      }
      // The game's curve through the middle two of the four points (centripetal Catmull-Rom), width included.
      const float t = where[0];
      float step[3] = {}, at[4], slope[4];
      for (int s = 0; s < 3; ++s) {
        for (int k = 0; k < 4; ++k) step[s] += (curve[s + 1][k] - curve[s][k]) * (curve[s + 1][k] - curve[s][k]);
        step[s] = std::pow(step[s], 0.25f) + 0.001f;
      }
      for (int k = 0; k < 4; ++k) {
        const float d0 = curve[1][k] - curve[0][k], d1 = curve[2][k] - curve[1][k], d2 = curve[3][k] - curve[2][k];
        const float m1 = step[1] * (d0 / step[0] - (d0 + d1) / (step[0] + step[1])) + d1;
        const float m2 = step[1] * (d2 / step[2] - (d1 + d2) / (step[1] + step[2])) + d1;
        const float a = m1 + m2 - 2.0f * d1, b = 3.0f * d1 - 2.0f * m1 - m2;
        at[k] = ((a * t + b) * t + m1) * t + curve[1][k];
        slope[k] = (3.0f * a * t + 2.0f * b) * t + m1;
      }
      const Vector3 middle(at[0], at[1], at[2]);
      const Vector3 side = cross(middle - Vector3(camera[0], camera[1], camera[2]), Vector3(slope[0], slope[1], slope[2]));
      const float reach = length(side);
      const float width = (where[1] - 0.5f) * at[3] * (1.0f + t * (crop[1] - 1.0f));
      // The first colour is squared and times 4 as a point's is; the last one is not. Kept as the root of a quarter.
      float color[3];
      for (int k = 0; k < 3; ++k) color[k] = std::sqrt(std::max(c[k] * c[k] * (1.0f - t) + end[k] * 0.25f * t, 0.0f));
      const float strongest = std::max(color[0], std::max(color[1], color[2]));
      brightest = std::max(brightest, strongest * strongest * cards.tint);
      // Some go far above what the vertex can hold (24 for a ribbon of fire). Keep the colour, not a cut-off white.
      for (int k = 0; k < 3; ++k) color[k] /= std::max(strongest, 1.0f);
      add(toWorld(reach > 0.0f ? middle + side * (width / reach) : middle), color[0], color[1], color[2],
          (c[3] + (end[3] - c[3]) * t) * (1.0f + t * (crop[0] - 1.0f)), uv[2] + (uv[0] - uv[2]) * where[1], uv[1] + (uv[3] - uv[1]) * where[2]);
    }

    // As the camera sees them; then as light, if that differs and anyone asks. Both make the same cards in the same order.
    const float zoomRight = length(Vector3(clip[0], clip[1], clip[2])), zoomUp = length(Vector3(clip[4], clip[5], clip[6]));
    uint32_t made = 0u, clear = 0u, faint = 0u, cut = 0u;   // the threads share cardCounts: once per draw, not per card
    cards.indices.reserve(points ? size_t(count) * 6 : 0u);
    for (const bool seen : { true, false }) {
    if (!seen) {
      if (!points || !faded || source.sky || !(gun || brightest > 1.05f)) break;
      light.vertices.swap(cards.vertices);   // add() fills cards.vertices: swapped back below
      cards.vertices.reserve(light.vertices.size());
    }
    for (UINT i = 0; points && i < count; ++i) {
      if (!decode(fields[0], i, p) || !decode(fields[1], i, c) || !decode(fields[2], i, uv) || !decode(fields[3], i, uvNext) || !decode(fields[4], i, shape)) {
        ONCE(Logger::warn("[FireLight] points not readable"));
        cards.vertices.clear();
        return;
      }
      float extra[4] = { 1.0f };
      decode(fields[5], i, extra);
      const float radius = shape[2], opacity = c[3] * extra[0];
      const float strongest = std::max(c[0], std::max(c[1], c[2]));
      if (!(radius > 0.0f) || !(opacity > 0.0f) || (cards.additive && !(strongest > 0.0f))) continue;
      const Vector3 at = toWorld(Vector3(p[0], p[1], p[2]));
      const float distance = length(at - Vector3(camera[0], camera[1], camera[2]));
      const float farFade = 1.0f - std::clamp((distance - limits[4]) * limits[5], 0.0f, 1.0f);
      if (!(farFade > 0.0f)) continue;
      const float wide = std::max(radius, limits[0] * distance);
      const float nearFade = wide <= limits[2] * distance ? 1.0f
        : 1.0f - std::clamp((wide - limits[2] * distance) / std::max((limits[3] - limits[2]) * distance, 1e-6f), 0.0f, 1.0f);
      brightest = std::max(brightest, strongest * strongest * cards.tint * farFade);
      faded |= nearFade < 0.99f;
      const float cw = std::cos(shape[3]), sw = std::sin(shape[3]), cy = std::cos(shape[1]), sy = std::sin(shape[1]);
      const Vector3 u = right * (-cw * cy) - up * sy + forward * (sw * cy);
      const Vector3 v = right * (-cw * sy) + up * cy + forward * (sw * sy);
      // The game mixes two frames of the picture. Here each is a card of its own, with its share of the opacity.
      const float share = std::memcmp(uv, uvNext, sizeof(uv)) == 0 ? 0.0f : std::clamp(shape[0], 0.0f, 1.0f);
      // How much of the screen the card covers, in 1/10000, for noteCards. The turn of the card is left out.
      uint32_t screenArea = 0u;
      const Vector3 toCard = at - Vector3(camera[0], camera[1], camera[2]);
      const float depth = dot(toCard, forward);
      if (seen && depth > 1.0f && nearFade > 0.0f && !source.sky) {
        const float zoomX = zoomRight / depth, zoomY = zoomUp / depth;
        const float size = std::min(wide, limits[1] * distance), x = dot(toCard, right) * zoomX, y = dot(toCard, up) * zoomY;
        const float across  = std::min(x + size * zoomX, 1.0f) - std::max(x - size * zoomX, -1.0f);
        const float upwards = std::min(y + size * zoomY, 1.0f) - std::max(y - size * zoomY, -1.0f);
        if (across > 0.0f && upwards > 0.0f) screenArea = uint32_t(across * upwards * 2500.0f + 0.5f);
      }
      for (int next = 0; next < 2; ++next) {
        const float weight = next == 0 ? 1.0f - share : share;
        if (weight < 1.0f / 255.0f) continue;
        const float (&frame)[4] = next == 0 ? uv : uvNext;
        const uint32_t alpha = byte(opacity * farFade * nearFade * weight);
        made += screenArea;
        if (alpha == 0u) clear += screenArea;
        if (alpha <= 2u) faint += screenArea;
        if (byte(opacity * farFade * weight) == 0u) continue;
        float range[4] = { -1.0f, 1.0f, -1.0f, 1.0f };
        if (picture != nullptr) {
          // A small card is read from a smaller picture, whose texels reach further. 800: pixels up the screen, about.
          const float pixels = wide * zoomUp / std::max(distance, 1.0f) * 800.0f;
          const float texels = std::max(std::abs(frame[0] - frame[2]) * picture->width, std::abs(frame[1] - frame[3]) * picture->height);
          if (!picture->reach(cards.additive && cards.ramp == nullptr, frame, 1.0f + std::ceil(texels / std::max(pixels, 1.0f)), range)) {
            cut += screenArea;
            continue;
          }
          cut += uint32_t(float(screenArea) * (1.0f - 0.25f * (range[1] - range[0]) * (range[3] - range[2])));
        }
        if (seen)
          for (const uint32_t corner : { 0u, 1u, 2u, 0u, 2u, 3u })
            cards.indices.push_back(uint32_t(cards.vertices.size()) + corner);
        // The game fades a card's colour as well as its opacity; colours are kept as roots.
        const float fade = seen ? farFade * nearFade : farFade, size = !seen ? wide : nearFade > 0.0f ? std::min(wide, limits[1] * distance) : 0.0f;
        const float root = std::sqrt(fade);
        for (int corner = 0; corner < 4; ++corner) {
          const float su = range[corner == 1 || corner == 2 ? 1 : 0], sv = range[corner >= 2 ? 3 : 2];
          add(at + (u * su + v * sv) * size, c[0] * root, c[1] * root, c[2] * root, opacity * fade * weight,
            frame[2] + (frame[0] - frame[2]) * (0.5f + 0.5f * su), frame[3] + (frame[1] - frame[3]) * (0.5f + 0.5f * sv));
        }
      }
    }
    if (!seen)
      light.vertices.swap(cards.vertices);
    }
    if (made != 0u) {
      cardCounts().made.fetch_add(made, std::memory_order_relaxed);
      cardCounts().clear.fetch_add(clear, std::memory_order_relaxed);
      cardCounts().faint.fetch_add(faint, std::memory_order_relaxed);
      cardCounts().cut.fetch_add(cut, std::memory_order_relaxed);
    }

    if (source.sky && !cards.vertices.empty()) {
      const float scale = RtxOptions::skyReprojectScale();
      light.vertices.clear();   // only ever looked at
      cards.bounds = AxisAlignedBoundingBox();
      for (auto& vertex : cards.vertices)
        for (int axis = 0; axis < 3; ++axis) {
          vertex.position[axis] = (vertex.position[axis] - source.anchor[axis]) * scale;
          cards.bounds.minPos[axis] = std::min(cards.bounds.minPos[axis], vertex.position[axis]);
          cards.bounds.maxPos[axis] = std::max(cards.bounds.maxPos[axis], vertex.position[axis]);
        }
    }

    if (gun && !cards.vertices.empty()) {
      const float across = length(Vector3(clip[0], clip[1], clip[2])) / std::max(std::abs(float(source.worldProjection[0][0])), 1e-3f);
      const float upward = length(Vector3(clip[4], clip[5], clip[6])) / std::max(std::abs(float(source.worldProjection[1][1])), 1e-3f);
      const Vector3 eye(camera[0], camera[1], camera[2]);
      cards.bounds = AxisAlignedBoundingBox();
      for (auto* const list : { &cards.vertices, &light.vertices })
      for (auto& vertex : *list) {
        const Vector3 seen = Vector3(vertex.position[0], vertex.position[1], vertex.position[2]) - eye;
        const Vector3 q = eye + right * (dot(seen, right) * across) + up * (dot(seen, up) * upward) + forward * dot(seen, forward);
        for (int axis = 0; axis < 3; ++axis) {
          vertex.position[axis] = q[axis];
          cards.bounds.minPos[axis] = std::min(cards.bounds.minPos[axis], q[axis]);
          cards.bounds.maxPos[axis] = std::max(cards.bounds.maxPos[axis], q[axis]);
        }
      }
      const std::vector<FireCards::Vertex>& lamp = light.vertices.empty() ? cards.vertices : light.vertices;

      // What adds light out at the barrel is the muzzle flash, and so is a streak leaving it. Blended points are smoke.
      // ponytail: 18 units ahead is past the wrist and short of every barrel. An effect held further out than that
      // counts as a flash too; the attachment the game puts an effect on would tell, but it does not reach D3D11.
      float total = 0.0f;
      for (size_t i = 0; i + 2 < cards.indices.size(); i += 3) {
        Vector3 corner[3], given;
        for (int k = 0; k < 3; ++k) {
          const FireCards::Vertex& vertex = lamp[cards.indices[i + k]];
          corner[k] = Vector3(vertex.position[0], vertex.position[1], vertex.position[2]);
          const Vector3 color = Vector3(float(vertex.color >> 16 & 255u), float(vertex.color >> 8 & 255u), float(vertex.color & 255u)) / 255.0f;
          given += color * color * (float(vertex.color >> 24) / 255.0f * cards.tint / 3.0f);
        }
        const Vector3 middle = (corner[0] + corner[1] + corner[2]) / 3.0f;
        if (dot(middle - eye, forward) < 18.0f) continue;
        const float area = 0.5f * length(cross(corner[1] - corner[0], corner[2] - corner[0]));
        const float weight = area * std::max(given.x, std::max(given.y, given.z));
        if ((cards.additive || !points) && !source.shieldHeld) cards.flash += given * area;
        cards.flashAt += middle * weight;
        total += weight;
      }
      // A little ahead, clear of the barrel's own walls.
      if (total > 0.0f) {
        cards.flashAt = cards.flashAt / total;
        const Vector3 seen = cards.flashAt - eye;
        cards.gunEffect.strength = std::max(cards.flash.x, std::max(cards.flash.y, cards.flash.z));
        cards.gunEffect.distance = dot(seen, forward);
        cards.gunEffect.u = 0.5f + 0.5f * dot(seen, right) * std::abs(float(source.worldProjection[0][0])) / cards.gunEffect.distance;
        cards.gunEffect.v = 0.5f - 0.5f * dot(seen, up) * std::abs(float(source.worldProjection[1][1])) / cards.gunEffect.distance;
        cards.flashAt += forward * 2.0f;
      }
    }

    // Light of its own: more than white paper gives back (a point's 128 of 255 is white). The rest is smoke, or
    // the glare around a lamp that is in the scene already.
    const bool glows = brightest > 1.05f;
    light.glows = glows && !(gun && source.shieldHeld);
    if (!light.glows)
      light.vertices.clear();
  }

  // The colour a particle's ColorRamp glows in: its brighter parts count for more. Nothing for the few frames
  // that the copy takes to come back from video memory. CS thread only.
  static std::optional<Vector3> rampColour(DxvkContext* ctx, const Rc<DxvkImageView>& ramp) {
    constexpr uint32_t kSize = 8;
    struct Copy { Rc<DxvkImage> source; Rc<DxvkBuffer> buffer; uint32_t frame = 0; std::optional<Vector3> colour; };
    static std::map<const DxvkImage*, Copy>& s_copies = *new std::map<const DxvkImage*, Copy>();   // must not outlive the device at exit
    const Rc<DxvkImage>& source = ramp->image();
    const uint32_t frame = ctx->getDevice()->getCurrentFrameId();
    Copy& copy = s_copies[source.ptr()];
    if (copy.source == nullptr) {
      copy.source = source;   // held, so that the pointer stays this image's
      copy.frame = frame;
      DxvkImageCreateInfo info = {};
      info.type        = VK_IMAGE_TYPE_2D;
      info.format      = VK_FORMAT_R8G8B8A8_UNORM;
      info.sampleCount = VK_SAMPLE_COUNT_1_BIT;
      info.extent      = { kSize, kSize, 1 };
      info.numLayers   = 1;
      info.mipLevels   = 1;
      info.usage       = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
      info.stages      = VK_PIPELINE_STAGE_TRANSFER_BIT;
      info.access      = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
      info.tiling      = VK_IMAGE_TILING_OPTIMAL;
      info.layout      = VK_IMAGE_LAYOUT_GENERAL;
      const Rc<DxvkImage> shrunk = ctx->getDevice()->createImage(info, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, DxvkMemoryStats::Category::RTXBuffer, "ramp colour");
      DxvkBufferCreateInfo bufferInfo = {};
      bufferInfo.size   = kSize * kSize * 4;
      bufferInfo.usage  = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
      bufferInfo.stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
      bufferInfo.access = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
      copy.buffer = ctx->getDevice()->createBuffer(bufferInfo,
        VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), DxvkMemoryStats::Category::RTXBuffer, "ramp colour copy");

      const VkImageSubresourceLayers layer = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
      const VkExtent3D extent = source->info().extent;
      VkImageBlit region = {};
      region.srcSubresource = region.dstSubresource = layer;
      region.srcOffsets[1] = { int32_t(extent.width), int32_t(extent.height), 1 };
      region.dstOffsets[1] = { int32_t(kSize), int32_t(kSize), 1 };
      ctx->blitImage(shrunk, VkComponentMapping(), source, VkComponentMapping(), region, VK_FILTER_LINEAR);
      ctx->copyImageToBuffer(copy.buffer, 0, 4u, 4u, shrunk, layer, { 0, 0, 0 }, { kSize, kSize, 1 });
    } else if (!copy.colour && frame - copy.frame >= 4u && !copy.buffer->isInUse()) {
      // The blit turns an sRGB image into plain numbers; an image only viewed as sRGB still has to be.
      const bool encoded = !imageFormatInfo(source->info().format)->flags.test(DxvkFormatFlag::ColorSpaceSrgb)
                        &&  imageFormatInfo(ramp->info().format)->flags.test(DxvkFormatFlag::ColorSpaceSrgb);
      uint8_t pixels[kSize * kSize * 4];
      memcpyFromWC(pixels, copy.buffer->mapPtr(0), sizeof(pixels));
      Vector3 sum;
      float total = 0.0f;
      for (uint32_t i = 0; i < kSize * kSize; ++i) {
        Vector3 c = Vector3(float(pixels[i * 4]), float(pixels[i * 4 + 1]), float(pixels[i * 4 + 2])) / 255.0f;
        if (encoded) c = Vector3(std::pow(c.x, 2.2f), std::pow(c.y, 2.2f), std::pow(c.z, 2.2f));
        const float brightest = std::max(c.x, std::max(c.y, c.z));
        sum += c * brightest;
        total += brightest;
      }
      copy.colour = total > 0.0f ? sum / total : Vector3(1.0f);
      Logger::info(str::format("[GunFlash] ramp ", source->info().extent.width, "x", source->info().extent.height, " colour=", copy.colour->x, ",", copy.colour->y, ",", copy.colour->z));
    }
    return copy.colour;
  }

  // The muzzle flash lights the room. Its cards are too small and too short-lived for a ray to find by chance,
  // so a lamp stands at the barrel for as long as they are drawn. CS thread only.
  static void lightMuzzleFlash(DxvkContext* ctx, const Vector3& flash, const Vector3& at, const Rc<DxvkImageView>& ramp, XXH64_hash_t id) {
    // A burning powder charge outshines its picture by far. At 2500 a wall within reach went white and the
    // flash could not be seen against it.
    constexpr float kRadius = 1.5f, kGain = 400.0f;
    const std::optional<Vector3> tint = ramp != nullptr ? rampColour(ctx, ramp) : Vector3(1.0f);
    if (!tint)
      return;
    const Vector3 power = flash * *tint;
    static uint32_t s_loggedFrame = 0;   // at most one line every eight frames
    if (ctx->getDevice()->getCurrentFrameId() - s_loggedFrame >= 8u && (s_loggedFrame = ctx->getDevice()->getCurrentFrameId(), true))
      Logger::info(str::format("[GunFlash] f=", ctx->getDevice()->getCurrentFrameId(), " power=", power.x, ",", power.y, ",", power.z, " at=", at.x, ",", at.y, ",", at.z));
    RtLight light(RtSphereLight(at, power * (kGain / (3.14159265f * kRadius * kRadius)), kRadius, RtLightShaping(), 1.0f, id));
    light.isDynamic = true;   // gone within three frames of the last flash
    static_cast<RtxContext*>(ctx)->getSceneManager().getLightManager().addLight(light, RtLightAntiCullingType::Ignore);
  }

  // Counts the particle draws, and names every shader whose cards could not be put into the scene. Frame thread only.
  static void noteCards(const D3D11ContextState& st, bool shown, size_t cards) {
    static uint32_t s_draws = 0, s_cards = 0, s_lost = 0;
    static std::map<std::string, uint32_t> s_lostBy;
    static std::chrono::steady_clock::time_point s_since = std::chrono::steady_clock::now();
    ++s_draws;
    s_cards += uint32_t(cards);
    if (!shown) {
      ++s_lost;
      D3D11BlendState* const bs = st.om.cbState;
      const auto* const target = bs != nullptr ? &bs->Desc()->RenderTarget[0] : nullptr;
      ++s_lostBy[str::format("why=", cardsRefused(), " vs=", st.vs.shader != nullptr ? st.vs.shader->GetCommonShader()->GetName() : "none",
        " ps=", st.ps.shader != nullptr ? st.ps.shader->GetCommonShader()->GetName() : "none", " topology=", uint32_t(st.ia.primitiveTopology),
        " blend=", target != nullptr && target->BlendEnable ? str::format(uint32_t(target->SrcBlend), ",", uint32_t(target->DestBlend), ",", uint32_t(target->BlendOp)) : "off")];
    }
    const auto now = std::chrono::steady_clock::now();
    if (now - s_since < std::chrono::seconds(10))
      return;
    s_since = now;
    Logger::info(str::format("[Particles] in 10 s: draws=", std::exchange(s_draws, 0u), " cards=", std::exchange(s_cards, 0u), " not shown=", std::exchange(s_lost, 0u),
      " | in 1/10000 of the screen: made=", cardCounts().made.exchange(0u), " clear=", cardCounts().clear.exchange(0u), " faint=", cardCounts().faint.exchange(0u), " cut=", cardCounts().cut.exchange(0u)));
    for (const auto& lost : s_lostBy)
      Logger::warn(str::format("[Particles]   not shown ", lost.second, "x ", lost.first));
    s_lostBy.clear();
  }

  static void submitCards(DxvkContext* ctx, DrawCallState& card) {
    SceneManager& scene = static_cast<RtxContext*>(ctx)->getSceneManager();
    DrawCallTransforms& transforms = card.modifyTransformData();
    transforms.viewToProjection = scene.getCamera().getViewToProjection();
    transforms.worldToView = transforms.objectToView = scene.getCamera().getWorldToView();
    scene.submitDrawState(ctx, card, nullptr);
  }

  // The muzzle flash as last drawn. The game's is over in some 40 ms, less than a long frame takes, so that it would only
  // ever be seen newborn and small, if at all. It stays for up to two frames more, where frames are that long.
  // CS thread only.
  struct HeldFlash {
    std::vector<DrawCallState> cards;
    float    strength = 0.0f;
    uint32_t frame    = 0;
    std::chrono::steady_clock::time_point drawn;
  };
  static HeldFlash& heldFlash() {
    static HeldFlash& s_held = *new HeldFlash();   // must not outlive the device at exit
    return s_held;
  }

  // Whether this is the flash itself, not the sparks that fly on after it: those are gone within a second.
  static bool noteMuzzleFlash(DxvkContext* ctx, float strength, const DrawCallState& card) {
    HeldFlash& held = heldFlash();
    const auto now = std::chrono::steady_clock::now();
    if (now - held.drawn < std::chrono::seconds(1) && strength < 0.3f * held.strength)
      return false;
    const uint32_t frame = ctx->getDevice()->getCurrentFrameId();
    if (frame != held.frame) {
      held.cards.clear();
      held.strength = 0.0f;
    }
    held.cards.push_back(card);
    held.strength = std::max(held.strength, strength);
    held.frame = frame;
    held.drawn = now;
    return true;
  }

  // Once per frame, after all its draws.
  // ponytail: held where it was in the world, at full strength; moved along with the gun if a fast turn shows it.
  static void showHeldFlash(DxvkContext* ctx) {
    HeldFlash& held = heldFlash();
    const uint32_t age = ctx->getDevice()->getCurrentFrameId() - held.frame;
    if (held.cards.empty() || age == 0u)
      return;
    if (age > 2u || std::chrono::steady_clock::now() - held.drawn < std::chrono::milliseconds(40 * age)) {
      held.cards.clear();
      return;
    }
    for (DrawCallState& card : held.cards)
      submitCards(ctx, card);
  }

  // One particle draw on its way into the scene. Made by a worker (makeCardDraw).
  struct CardDraw {
    std::shared_ptr<CardSource> source;
    Rc<DxvkSampler> sampler;
    CardLight light;
    DrawCallState seen, lit;     // the cards as the camera sees them, and as they light the scene when that differs
    ShardedDrawInfo seenInfo, litInfo;
    bool shown = false;
  };

  // The particles go into the scene in the same batch as everything else. Those of the 3D skybox are none of its business.
  static void batchCards(RtxContext* ctx, D3D11Rtx::FramePacket& packet, std::vector<SceneManager::ShardedDrawBatchItem>& batch) {
    const RtCamera& camera = ctx->getCommonObjects()->getSceneManager().getCamera();
    const DrawCallTransforms& viewer = packet.viewer.getTransformData();
    const Matrix4 worldToView = packet.hasViewer ? viewer.worldToView : Matrix4(camera.getWorldToView());
    const Matrix4 viewToProjection = packet.hasViewer ? viewer.viewToProjection : Matrix4(camera.getViewToProjection());
    jobs::flush(packet.cardsMade);
    for (const auto& draw : packet.cards) {
      if (!draw->shown || draw->source->sky)
        continue;
      const auto add = [&](DrawCallState& cards, ShardedDrawInfo& info) {
        DrawCallTransforms& transforms = cards.modifyTransformData();
        transforms.viewToProjection = viewToProjection;
        transforms.worldToView = transforms.objectToView = worldToView;
        // Without a viewport the camera check takes them for a shadow or a menu, and they are put in one by one.
        transforms.viewportWidth = viewer.viewportWidth;
        transforms.viewportHeight = viewer.viewportHeight;
        batch.push_back(SceneManager::ShardedDrawBatchItem { &cards, &info });
      };
      add(draw->seen, draw->seenInfo);
      if (!draw->light.vertices.empty())
        add(draw->lit, draw->litInfo);
    }
  }

  static void commitCards(RtxContext* ctx, D3D11Rtx::FramePacket& packet) {
    for (const auto& draw : packet.cards) {
      if (draw->source->points && !draw->source->gun)
        takeCardPicture(ctx, draw->source->cards.texture);
      if (!draw->shown)
        continue;
      const FireCards& cards = draw->source->cards;
      if (draw->source->sky) {
        submitCards(ctx, draw->seen);
      } else {
        DrawParameters params;
        params.instanceCount = 1;
        params.indexCount = uint32_t(cards.indices.size());
        ctx->commitGeometryToRT(params, draw->seen, &draw->seenInfo);
        if (!draw->light.vertices.empty())
          ctx->commitGeometryToRT(params, draw->lit, &draw->litInfo);
      }
      if (cards.gunEffect.strength > 0.0f && noteMuzzleFlash(ctx, cards.gunEffect.strength, draw->seen))
        lightMuzzleFlash(ctx, cards.flash, cards.flashAt, cards.ramp, XXH64_hash_t(reinterpret_cast<uintptr_t>(cards.texture.ptr())));
    }
    showHeldFlash(ctx);
    ctx->getCommonObjects()->getSceneManager().freeLater(std::make_shared<decltype(packet.cards)>(std::move(packet.cards)));
  }

  // onlyLight: seen by bounces and reflections, not by the camera (the player model's mask).
  DrawCallState D3D11Rtx::cardDrawState(const CardDraw& draw, DxvkDevice* device, uint32_t lookId, bool onlyLight) {
    const FireCards& cards = draw.source->cards;
    const CardLight& light = draw.light;
    const std::vector<FireCards::Vertex>& cardVertices = onlyLight ? light.vertices : cards.vertices;
    const bool onlySeen = !onlyLight && (!light.glows || !light.vertices.empty());
    LegacyMaterialData mat;
    mat.colorTextures[0] = TextureRef(cards.texture);
    mat.samplers[0] = draw.sampler;
    mat.screenSpaceEmissiveUv1RotScaleX = Vector2(float(lookId), 0.0f);
    mat.screenSpaceEmissiveMaskTexture = TextureRef(cards.texture);
    mat.cloudMaskTexture = cards.ramp != nullptr ? TextureRef(cards.ramp) : TextureRef();
    mat.blendMode.enableBlending = VK_TRUE;
    // Bounces look for light in additive cards and in premultiplied ones. Smoke is neither: plain alpha.
    const bool smoke = !cards.additive && !light.glows;
    mat.blendMode.colorSrcFactor = cards.additive || smoke ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
    mat.blendMode.colorDstFactor = cards.additive ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    mat.blendMode.colorBlendOp = VK_BLEND_OP_ADD;
    mat.blendMode.alphaSrcFactor = VK_BLEND_FACTOR_ONE;    // with no alpha written: premultiplied, and not plain
    mat.blendMode.alphaDstFactor = VK_BLEND_FACTOR_ZERO;
    mat.blendMode.alphaBlendOp = VK_BLEND_OP_ADD;
    mat.blendMode.writeMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    // The mark of what the camera and mirrors see and bounces do not (isLookedAtOnly in rtx_instance_manager.cpp).
    mat.textureAlphaOperation  = onlySeen ? DxvkRtTextureOperation::SelectArg1 : mat.textureAlphaOperation;
    mat.textureAlphaArg2Source = onlySeen ? RtTextureArgSource::TFactor : mat.textureAlphaArg2Source;
    mat.isVertexColorBakedLighting = false;
    mat.updateCachedHash();

    const size_t vertexBytes = cardVertices.size() * sizeof(FireCards::Vertex), indexBytes = cards.indices.size() * sizeof(uint32_t);
    DxvkBufferCreateInfo info = {};
    info.size   = vertexBytes + indexBytes;
    info.usage  = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    info.stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    info.access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    const Rc<DxvkBuffer> buffer = device->createBuffer(info,
      VkMemoryPropertyFlags(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT), DxvkMemoryStats::Category::RTXBuffer, "fire light cards");
    std::memcpy(buffer->mapPtr(0), cardVertices.data(), vertexBytes);
    std::memcpy(buffer->mapPtr(vertexBytes), cards.indices.data(), indexBytes);

    DrawCallState card;
    RasterGeometry& geometry = card.geometryData;
    const DxvkBufferSlice vertices(buffer, 0, vertexBytes), indices(buffer, vertexBytes, indexBytes);
    geometry.indexBuffer    = RasterBuffer(indices, 0, sizeof(uint32_t), VK_INDEX_TYPE_UINT32);
    geometry.positionBuffer = RasterBuffer(vertices, offsetof(FireCards::Vertex, position), sizeof(FireCards::Vertex), VK_FORMAT_R32G32B32_SFLOAT);
    geometry.color0Buffer   = RasterBuffer(vertices, offsetof(FireCards::Vertex, color), sizeof(FireCards::Vertex), VK_FORMAT_B8G8R8A8_UNORM);
    geometry.texcoordBuffer = RasterBuffer(vertices, offsetof(FireCards::Vertex, texcoord), sizeof(FireCards::Vertex), VK_FORMAT_R32G32_SFLOAT);
    geometry.indexCount  = uint32_t(cards.indices.size());
    geometry.vertexCount = uint32_t(cardVertices.size());
    geometry.topology  = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    geometry.cullMode  = VK_CULL_MODE_NONE;
    geometry.frontFace = VK_FRONT_FACE_CLOCKWISE;
    geometry.boundingBox = cards.bounds;
    // The same triangles with the same look are the same mesh, moved.
    geometry.hashes[HashComponents::Indices] = XXH3_64bits_withSeed(cards.indices.data(), indexBytes, mat.getHash());
    geometry.hashes[HashComponents::VertexPosition] = XXH3_64bits(cardVertices.data(), vertexBytes);
    geometry.hashes.precombine(RtxOptions::geometryAssetHashRule().raw());
    card.materialData = mat;
    card.transformData.isSubViewSkybox = draw.source->sky;
    card.categories.set(InstanceCategories::Particle);
    if (onlyLight)
      card.categories.set(InstanceCategories::ThirdPersonPlayerModel);
    return card;
  }

  void D3D11Rtx::makeCardDraw(CardDraw& draw, DxvkDevice* device) {
    makeCards(*draw.source, draw.light);
    cardBytes().give(std::move(draw.source->bytes));
    const FireCards& cards = draw.source->cards;
    if (cards.vertices.empty())
      return;
    // The particle shader's numbers for the ray tracer: only the brightness, and which way the cards blend.
    UvDistortion look = {};
    look.uv1X[0] = look.uv1Y[1] = look.uv2X[0] = look.uv2Y[1] = 1.0f;
    look.uv3X[0] = look.uv3X[1] = look.uv3Y[0] = cards.tint;
    look.intensity2[0] = cards.additive ? 1.0f : 0.0f;
    look.intensity2[1] = -16384.0f;
    bool isNew;
    const uint32_t lookId = UvDistortion::add(look, isNew);
    if (lookId == 0)
      return;
    draw.seen = cardDrawState(draw, device, lookId, false);
    if (!draw.light.vertices.empty())
      draw.lit = cardDrawState(draw, device, lookId, true);
    draw.shown = true;
  }

  // What HazeDraw needs of a draw of the game's heat haze. Its shaders and their constants were read on 2026-12-29: see
  // post_fx_haze_sheet_vertex and _fragment.
  static bool readHaze(const D3D11ContextState& st, const std::vector<uint8_t>& boneList, bool indexed, UINT count, UINT start, INT base, HazeDraw& haze) {
    const D3D11CommonShader* const vsc = st.vs.shader->GetCommonShader();
    const D3D11CommonShader* const psc = st.ps.shader->GetCommonShader();
    if (!indexed || st.ia.primitiveTopology != D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST || st.ia.inputLayout == nullptr || st.ia.indexBuffer.buffer == nullptr || base < 0)
      return false;
    const auto constants = [&haze](const auto& stage, const D3D11CommonShader* cs, const char* name, size_t at, size_t rows) {
      const D3D11CbufferInfo* const info = cs->FindCBuffer(name);
      if (info == nullptr || info->bindSlot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) return false;
      const auto& cb = stage.constantBuffers[info->bindSlot];
      if (cb.buffer == nullptr) return false;
      const std::vector<uint8_t>& kept = cb.buffer->GetImmutableData();
      const uint8_t* const from = kept.empty() ? reinterpret_cast<const uint8_t*>(cb.buffer->GetMappedSlice().mapPtr) : kept.data();
      const size_t size = kept.empty() ? size_t(cb.buffer->Desc()->ByteWidth) : kept.size();
      at += size_t(cb.constantOffset) * 16u;
      if (from == nullptr || at + rows * 16u > size) return false;
      const size_t to = haze.constants.size();
      haze.constants.resize(to + rows * 4u);
      memcpyFromWC(haze.constants.data() + to, from + at, rows * 16u);
      return true;
    };

    haze.args.vertexStride = st.ia.vertexBuffers[0].stride;
    uint32_t found = 0u;
    for (const D3D11RtxSemantic& s : st.ia.inputLayout->GetRtxSemantics()) {
      if (s.inputSlot != 0u || s.perInstance || s.index != 0u) continue;
      const auto take = [&](const char* name, uint32_t& offset, uint32_t bit, VkFormat plain, VkFormat packed, uint32_t flag) {
        if (std::strcmp(s.name, name) != 0 || (s.format != plain && s.format != packed)) return;
        offset = s.byteOffset;
        found |= bit;
        if (s.format == packed) haze.args.flags |= flag;
      };
      take("POSITION",     haze.args.positionOffset, 1u,  VK_FORMAT_R32G32B32_SFLOAT, VK_FORMAT_R32G32_UINT,   HAZE_SHEET_PACKED_POSITIONS);
      take("TEXCOORD",     haze.args.texcoordOffset, 2u,  VK_FORMAT_R32G32_SFLOAT,    VK_FORMAT_R32G32_UINT,   HAZE_SHEET_PACKED_TEXCOORDS);
      take("COLOR",        haze.args.colorOffset,    4u,  VK_FORMAT_R8G8B8A8_UNORM,   VK_FORMAT_UNDEFINED,     0u);
      take("BLENDWEIGHT",  haze.args.weightOffset,   8u,  VK_FORMAT_R32G32_SFLOAT,    VK_FORMAT_R16G16_SINT,   HAZE_SHEET_PACKED_WEIGHTS);
      take("BLENDINDICES", haze.args.boneOffset,     16u, VK_FORMAT_R8G8B8A8_UINT,    VK_FORMAT_UNDEFINED,     0u);
    }
    const uint32_t boneSlot = vsc->FindResourceSlot("g_boneMatrix");
    const bool bones = boneSlot < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT;
    if ((found & 7u) != 7u || (bones && found != 31u) || st.ia.vertexBuffers[0].buffer == nullptr)
      return false;

    // Rows 0 to 3, 4, 5 to 7 and 8 to 19 (HazeSheetArgs::row).
    if (!constants(st.vs, vsc, "CBufCommonPerCamera", 16u, 4u))
      return false;
    float origin[4] = {};
    if (!psPerCameraFloats(st, "c_cameraOrigin", origin, 3))
      return false;
    haze.constants.insert(haze.constants.end(), origin, origin + 4);
    if (bones)
      haze.constants.resize(haze.constants.size() + 12u);
    else if (!constants(st.vs, vsc, "CBufModelInstance", 0u, 3u))
      return false;
    if (!constants(st.ps, psc, "CBufRefractStatic", 0u, 12u))
      return false;
    if (bones) {
      const auto* const view = static_cast<const D3D11ShaderResourceView*>(static_cast<ID3D11ShaderResourceView*>(st.vs.shaderResources.views[boneSlot].ptr()));
      if (view == nullptr || view->GetViewInfo().Dimension != D3D11_RESOURCE_DIMENSION_BUFFER)
        return false;
      const size_t at = size_t(view->Desc().Buffer.FirstElement) * 48u;
      if (at + 48u > boneList.size())
        return false;
      const size_t bytes = std::min<size_t>(boneList.size() - at, 256u * 48u) / 48u * 48u;
      const size_t to = haze.constants.size();
      haze.constants.resize(to + bytes / sizeof(float));
      std::memcpy(haze.constants.data() + to, boneList.data() + at, bytes);
      haze.args.flags |= HAZE_SHEET_BONES;
    }
    if (vsc->SquaresColor())
      haze.args.flags |= HAZE_SHEET_SQUARED_COLORS;

    const auto picture = [&](const char* name) {
      const uint32_t s = psc->FindResourceSlot(name);
      auto* const srv = s < D3D11_COMMONSHADER_INPUT_RESOURCE_SLOT_COUNT ? st.ps.shaderResources.views[s].ptr() : nullptr;
      return srv != nullptr && srv->GetResourceType() == D3D11_RESOURCE_DIMENSION_TEXTURE2D ? srv->GetImageView() : Rc<DxvkImageView>();
    };
    haze.normal[0] = picture("NormalTexture0");
    haze.normal[1] = picture("NormalTexture1");
    haze.opacity = picture("OpacityTexture");
    if (haze.normal[0] == nullptr)
      return false;
    if (haze.normal[1] != nullptr) haze.args.flags |= HAZE_SHEET_SECOND_NORMAL;
    if (haze.opacity != nullptr) haze.args.flags |= HAZE_SHEET_OPACITY;

    const auto& ib = st.ia.indexBuffer;
    const auto& vb = st.ia.vertexBuffers[0];
    haze.args.indexStride = ib.format == DXGI_FORMAT_R32_UINT ? 4u : 2u;
    const VkDeviceSize firstIndex = VkDeviceSize(ib.offset) + VkDeviceSize(start) * haze.args.indexStride;
    const VkDeviceSize firstVertex = VkDeviceSize(vb.offset) + VkDeviceSize(base) * vb.stride;
    if (firstIndex + VkDeviceSize(count) * haze.args.indexStride > ib.buffer->Desc()->ByteWidth || firstVertex >= vb.buffer->Desc()->ByteWidth)
      return false;
    // A storage buffer starts at a multiple of 16 bytes at least; what is left goes into the offsets.
    const VkDeviceSize vertexRest = firstVertex & 255u, indexRest = firstIndex & 255u;
    haze.vertices = vb.buffer->GetBufferSlice(firstVertex - vertexRest);
    haze.indices = ib.buffer->GetBufferSlice(firstIndex - indexRest);
    haze.args.firstIndex = uint32_t(indexRest / haze.args.indexStride);
    for (uint32_t* const offset : { &haze.args.positionOffset, &haze.args.texcoordOffset, &haze.args.colorOffset, &haze.args.weightOffset, &haze.args.boneOffset })
      *offset += uint32_t(vertexRest);
    haze.count = count;
    if (st.rs.state != nullptr) {
      const auto* const raster = st.rs.state->Desc();
      haze.cull = raster->CullMode == D3D11_CULL_BACK ? VK_CULL_MODE_BACK_BIT : raster->CullMode == D3D11_CULL_FRONT ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_NONE;
      haze.front = raster->FrontCounterClockwise ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    } else {
      haze.cull = VK_CULL_MODE_BACK_BIT;
    }
    haze.minDepth = st.rs.viewports[0].MinDepth;
    haze.maxDepth = st.rs.viewports[0].MaxDepth;
    return true;
  }

  // The game's haze shader outputs picture(bentUv) * tint, alpha-blended. Remix does that to its own picture
  // (DxvkPostFx::dispatchHeatHaze).
  // Particles come through here as well. They go into the traced scene as cards: what glows is light there, and
  // the rest is lit by the froxels (evaluateOpaqueApproximations in resolve.slangh).
  void D3D11Rtx::captureHeatHaze(bool indexed, UINT count, UINT start, INT base) {
    const auto& st = m_context->m_state;
    // Counts how much of a glare's middle is seen, into a picture of its own (PS 5f459319). Nothing of it shows.
    if (st.om.depthStencilView == nullptr && st.ps.shader->GetCommonShader()->FindResourceSlot("depthTexture") != UINT32_MAX)
      return;
    if (st.ia.primitiveTopology == D3D11_PRIMITIVE_TOPOLOGY_POINTLIST || psIsSpriteCard(st.ps.shader.ptr())) {
      // The game's zoom of the main camera, for cards drawn with the gun's.
      Matrix4d zoom;
      zoom[0][0] = g_latchedMainV2p[0];
      zoom[1][1] = g_latchedMainV2p[5];
      const auto draw = std::make_shared<CardDraw>();
      draw->source = readCards(st, st.om.cbState, indexed, count, start, base, zoom,
        g_heldShieldFrame != 0 && uint32_t(gameFrame()) - g_heldShieldFrame <= 2u);
      noteCards(st, draw->source != nullptr, count);
      if (draw->source == nullptr)
        return;
      draw->sampler = getDefaultSampler();
      m_cardDraws.push_back(draw);
      return;
    }

    const D3D11CommonShader* psc = st.ps.shader->GetCommonShader();
    const uint32_t slot = psc->FindResourceSlot("RefractTexture");
    D3D11RenderTargetView* rtv = st.om.renderTargetViews[0].ptr();
    if (slot >= st.ps.shaderResources.views.size() || rtv == nullptr
        || rtv->GetImageView()->imageInfo().sampleCount != VK_SAMPLE_COUNT_1_BIT)
      return;
    D3D11BlendState* bs = st.om.cbState;
    if (bs == nullptr || !bs->Desc()->RenderTarget[0].BlendEnable
        || bs->Desc()->RenderTarget[0].SrcBlend  != D3D11_BLEND_SRC_ALPHA
        || bs->Desc()->RenderTarget[0].DestBlend != D3D11_BLEND_INV_SRC_ALPHA)
      return;

    float zNear = 0.0f, viewportMaxZ = 0.0f;
    if (!psPerCameraFloat(st, "c_zNear", zNear) || !psPerCameraFloat(st, "c_viewportMaxZ", viewportMaxZ)) {
      ONCE(Logger::warn("[HeatHaze] camera depth constants not found, haze not shown"));
      return;
    }
    HazeDraw haze;
    haze.zNear = zNear;
    haze.viewportMaxZ = viewportMaxZ;
    if (!readHaze(st, m_fullBoneCache, indexed, count, start, base, haze)) {
      static std::set<std::pair<const void*, const void*>> s_said;
      if (s_said.insert({ st.vs.shader.ptr(), st.ps.shader.ptr() }).second)
        Logger::warn(str::format("[HeatHaze] not shown: vs=", st.vs.shader->GetCommonShader()->GetName().substr(0, 11), " ps=", psc->GetName().substr(0, 11),
          " indexed=", indexed, " topology=", uint32_t(st.ia.primitiveTopology)));
      return;
    }
    const auto size = rtv->GetImageView()->mipLevelExtent(0);
    haze.args.refractScale = { float(size.width) / std::max(st.rs.viewports[0].Width, 1.0f), float(size.height) / std::max(st.rs.viewports[0].Height, 1.0f) };
    m_context->EmitCs([haze = std::move(haze)] (DxvkContext*) mutable {
      auto& draws = HeatHaze::get().draws;
      if (draws.size() < 1024u)   // nobody takes them while no scene is traced
        draws.push_back(std::move(haze));
    });
  }

  // NV-DXVK [engine-post forward]: detect the host game's final post-process
  // composite draw (Source/Titanfall2 â€” the fullscreen quad that binds
  // CBufEnginePost and samples FBTexture/bloom/DoF/CoC/color-correction), and
  // forward its parameters into Remix's post pipeline rather than letting it
  // inject as a flat grey fullscreen surface.
  //
  //  - Bloom is driven directly via Remix's native DxvkBloom options (setDeferred
  //    on the Derived layer so it wins over rtx.conf and is re-applied each frame).
  //  - Tonemap (ported filmic curve), color-correction (3D LUT) and DoF (Route B)
  //    params are stashed in EnginePostState for their GPU passes to consume.
  //
  // Returns true when the draw was identified and consumed (caller must drop it).
  bool D3D11Rtx::HarvestEnginePostAndForward() {
    if (!RtxOptions::enginePostForward()) {
      return false;
    }

    // Verification trackers (diagnostic only; benign if raced across threads).
    static uint64_t s_lastSeenFrame   = 0;  // last frame the post draw matched
    static uint64_t s_lastNotSeenWarn = 0;  // throttle for the "not detecting" warn
    static bool     s_everSeen        = false; // suppress the warn until 1st detect
    const uint64_t frameNow = gameFrame();

    // CBufEnginePost is exactly 304 bytes (verified by RDEF reflection of the
    // Titanfall2 post FS). Match structurally on size â€” not a shader-hash
    // allowlist â€” so it survives shader recompiles. CBufCommonPerCamera (the
    // only other cbuffer this PS binds) is 576 bytes, so the size is unambiguous.
    constexpr uint32_t kEnginePostCbBytes = 304u;
    const uint8_t* cbBytes = nullptr;
    for (uint32_t slot = 0; slot < 14u; ++slot) {
      const auto& cb = m_context->m_state.ps.constantBuffers[slot];
      if (cb.buffer == nullptr) {
        continue;
      }
      const uint32_t bw = cb.buffer->Desc()->ByteWidth;
      const size_t base = static_cast<size_t>(cb.constantOffset) * 16;
      if (base >= bw || (bw - base) != kEnginePostCbBytes) {
        continue;
      }
      const auto map = cb.buffer->GetMappedSlice();
      const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
      if (p == nullptr) {
        continue;
      }
      cbBytes = p + base;
      break;
    }
    if (cbBytes == nullptr) {
      // Visibility: the gate is on but we have not matched the post cbuffer for
      // a while. Only warn AFTER detection has succeeded at least once â€” i.e. a
      // previously-working detector has stopped (meaningful). Stays silent through
      // menu/load before the post pass ever runs, so no startup spam.
      if (s_everSeen && frameNow - s_lastSeenFrame >= 5 && frameNow - s_lastNotSeenWarn >= 5) {
        s_lastNotSeenWarn = frameNow;
        Logger::info(str::format(
          "[EnginePost] gate ON but no CBufEnginePost(304B) draw matched in the last 5 frames"
          " (last seen f=", s_lastSeenFrame, ", now f=", frameNow,
          "). Detection not firing â€” check the post pass still binds a 304B cbuffer."));
      }
      return false; // not the engine post pass â€” leave the draw alone
    }
    s_lastSeenFrame = frameNow;
    s_everSeen = true;

    auto f32 = [cbBytes](uint32_t off) -> float {
      float v;
      std::memcpy(&v, cbBytes + off, sizeof(float));
      return v;
    };

    // Per-frame runtime overrides go on the Derived layer (highest priority,
    // same layer Alt+X toggles use) so they win over rtx.conf and are refreshed
    // every frame the host post pass runs.
    const RtxOptionLayer* runtime = RtxOptionLayer::getDerivedLayer();

    // --- Bloom (Route A, native Remix bloom). ---
    if (RtxOptions::enginePostForwardBloom()) {
      const float bloom       = f32(0);    // c_bloomAmount       @0
      const float wideBloom   = f32(172);  // c_wideBloomAmount   @172
      const float streakBloom = f32(180);  // c_streakBloomAmount @180
      float total = 0.0f;
      if (std::isfinite(bloom))       total += std::max(0.0f, bloom);
      if (std::isfinite(wideBloom))   total += std::max(0.0f, wideBloom);
      if (std::isfinite(streakBloom)) total += std::max(0.0f, streakBloom);
      EngineBloom::Params glow { bloom, f32(168), wideBloom, f32(176) };   // exponents: c_bloomExponentPost, c_wideBloomExponentPost
      if (!std::isfinite(glow.amount + glow.exponent + glow.wideAmount + glow.wideExponent) || glow.exponent <= 0.0f || glow.wideExponent <= 0.0f)
        glow = {};
      EngineBloom::get().set(glow);
      DxvkBloom::enableObject().setDeferred(total > 0.0f, runtime);
      if (total > 0.0f) {
        DxvkBloom::burnIntensityObject().setDeferred(total, runtime);
        // The game applied its own threshold in the raster framebuffer; on
        // Remix's HDR output we want the forwarded contribution, so use the
        // stock bloom threshold rather than the wall-halo-suppression value
        // installed at init.
        DxvkBloom::luminanceThresholdObject().setDeferred(0.25f, runtime);
      }
    }

    // --- Tonemap / Color-correct / DoF params â†’ shared state for GPU passes. ---
    EnginePostState& eps = EnginePostState::get();

    eps.tonemapToe      = f32(208);  // c_debugTonemapToe        @208
    eps.tonemapMid1     = f32(212);  // c_debugTonemapMid1       @212
    eps.tonemapMid2     = f32(216);  // c_debugTonemapMid2       @216
    eps.tonemapShoulder = f32(220);  // c_debugTonemapShoulder   @220
    eps.tonemapTweaks   = f32(200) != 0.0f; // c_debugTonemapEnableTweaks @200
    eps.tonemapDisabled = f32(204) != 0.0f; // c_debugTonemapDisable      @204
    eps.tonemapActive.store(
      RtxOptions::enginePostForwardTonemap() && !eps.tonemapDisabled
        && std::isfinite(eps.tonemapShoulder) && std::isfinite(eps.tonemapToe),
      std::memory_order_relaxed);

    eps.ccWeights[0] = f32(32);  // c_colorCorrectionVolumeWeights @32
    eps.ccWeights[1] = f32(36);
    eps.ccWeights[2] = f32(40);
    eps.fadeToBlack  = f32(28);  // c_fadeToBlackFactor @28
    {
      Rc<DxvkImageView> volume;
      const auto& views = m_context->m_state.ps.shaderResources.views;
      if (3u < views.size() && views[3].ptr() != nullptr) {
        volume = views[3]->GetImageView();
        if (volume != nullptr && volume->info().type != VK_IMAGE_VIEW_TYPE_3D)
          volume = nullptr;
      }
      eps.setCcVolume(volume);
    }
    eps.ccActive.store(
      RtxOptions::enginePostForwardColorCorrect()
        && (eps.ccWeights[0] + eps.ccWeights[1] + eps.ccWeights[2]) > 0.0f,
      std::memory_order_relaxed);

    bool dofNonZero = false;
    for (uint32_t i = 0; i < 8u; ++i) {
      eps.dof[i] = f32(272 + i * 4); // c_dof[8] @272
      if (std::isfinite(eps.dof[i]) && eps.dof[i] != 0.0f) {
        dofNonZero = true;
      }
    }
    eps.dofActive.store(RtxOptions::enginePostForwardDof() && dofNonZero,
                        std::memory_order_relaxed);

    // The game encodes DoF blur strength as the resolution of DoFBlurSmallTexture
    // (PS SRV slot t10 on this composite draw), not as a radius. Harvest its width
    // so the DoF pass can derive its gather radius from the downsample ratio
    // (renderWidth / dofBlurSmallWidth) instead of a fixed pixel count.
    {
      const auto& psSrvs = m_context->m_state.ps.shaderResources.views;
      if (10u < psSrvs.size()) {
        const auto* srv = psSrvs[10].ptr();
        if (srv != nullptr) {
          const Rc<DxvkImageView> v = srv->GetImageView();
          if (v != nullptr && v->image() != nullptr) {
            eps.dofBlurSmallWidth.store(v->image()->info().extent.width,
                                        std::memory_order_relaxed);
          }
        }
      }
    }

    eps.writtenFrame.store(frameNow, std::memory_order_release);

    return true; // draw consumed â€” caller drops it (do not inject as geometry)
  }

  // ================================================================
  // NV-DXVK [Perf.StageDep] 2026-08-09 -- the carrier hash, the name resolver
  // and the per-draw guard. Declared next to the counters above; defined here
  // because the accumulators and s_xtReplayStats must all be in scope.
  // ================================================================

  // THE CARRIER LIST IS THE LOAD-BEARING PART OF THIS PROBE. Anything
  // cross-draw that is missing from it is invisible to the census, and a stage
  // that only writes a missing field will read as clean. Every field here is
  // one a LATER draw can observe -- per-draw scratch is deliberately excluded,
  // because a stage rewriting scratch creates no ordering dependency.
  // NV-DXVK [DrawSnapshot] 2026-08-10: carrierFingerprint() -- the folded
  // single-hash variant of this list -- was DELETED here, not left unused.
  // DrawSnapshot now keeps the groups apart (DrawSnapshot::carrierGrp), so the
  // fold had no remaining caller, and a second way to hash the same carriers
  // is precisely the "two lists to keep in sync" hazard this function's own
  // contract warns about: the survivor would have gone stale the first time a
  // group was added. Compare per group; do not reintroduce a fold.

  namespace {
  }

  // Read at eleven sites in the moved half. `static const` with a lambda
  // initialiser is a magic static: initialised once, thread-safely, on first
  // use, exactly as it was inside the function.
  static const bool s_d3d11DiagEnabled = []() {
    const char* v = std::getenv("RTX_D3D11_DIAG");
    return v != nullptr && v[0] == '1';
  }();

  // ==========================================================================
  // THE RESIDENT SCENE -- FRAME-THREAD HALF. See d3d11_rtx.h for why this is a
  // separate map from the RT-side record store, and RESIDENT_SCENE_PLAN.md for
  // the design.
  // ==========================================================================

  // NV-DXVK [EngineSunCapture]: probe the bound shaders' cbuffers for the
  // game's per-frame sun direction and colour, and publish the values for
  // RtxAtmosphere to consume. See rtx_atmosphere.h for the snapshot
  // protocol and rtx_options.h (rtx.atmosphere.useEngineSun + friends)
  // for the user-facing toggles.
  //
  // Discovery flow:
  //   1) If rtx.atmosphere.engineSunDirField/engineSunColorField are set,
  //      look up exactly those names across every cbuffer the bound VS
  //      and PS declare (via D3D11CommonShader::FindCBuffer + fields).
  //   2) Otherwise iterate a short candidate list of common Source-engine
  //      sun-shaped names. The first match latches into a per-D3D11Rtx
  //      (cb name, field name) pair so subsequent draws are O(1) lookups.
  //   3) If rtx.atmosphere.dumpEngineSunCBFields is on, every newly-seen
  //      (cbName, fieldName) tuple is logged once. This is how the user
  //      finds the actual TF2 field name when the candidate list misses.
  //
  // Cost per draw with a latched pair: two FindCBField hashmap probes +
  // two memcpy(12) reads from the mapped cbuffer. Cheap enough to call
  // in the main draw fanout path next to SetSkyCategoryFromCb2.
  bool D3D11Rtx::CaptureEngineSunFromCb() {
    // NV-DXVK [perf, tail_capture]: once-per-frame success latch. This
    // function was measured at ~60 ms/frame â€” it ran for EVERY draw, and
    // each run does ~16 string-keyed FindCBField lookups plus a dozen
    // small reads of mapped (write-combined, uncached) cbuffer memory.
    // The values it captures are per-MAP constants (sun dir/color, sky
    // tint, fog params) published to a single last-write-wins global
    // snapshot â€” one successful capture per frame is exactly as good as
    // thousands. Draws that fail the field/zero checks keep retrying
    // until one succeeds, so the "latch even on depth pre-pass" behavior
    // is preserved; only the redundant re-captures after the first
    // success are skipped. The discovery dumps (dumpEngineSunCBFields /
    // dumpEngineSunCBValues) intentionally bypass the latch â€” they exist
    // to sample MANY draws.
    static std::atomic<uint32_t> s_sunCapturedFrame{ UINT32_MAX };
    const uint32_t sunFrameNow = gameFrame();
    const bool sunDiscoveryDumpsOn =
      RtxOptions::dumpEngineSunCBFields() || RtxOptions::dumpEngineSunCBValues();
    if (!sunDiscoveryDumpsOn
        && s_sunCapturedFrame.load(std::memory_order_relaxed) == sunFrameNow) {
      return true;
    }

    // Pull both VS and PS â€” TF2 ships per-pixel sun lighting in PS, but
    // some passes upload the same struct to a VS cb (shadow cascade
    // builders, decal projector, etc.). Read whichever has the field.
    auto vsPtr = m_context->m_state.vs.shader.ptr();
    auto psPtr = m_context->m_state.ps.shader.ptr();
    const D3D11CommonShader* vsCommon = (vsPtr != nullptr) ? vsPtr->GetCommonShader() : nullptr;
    const D3D11CommonShader* psCommon = (psPtr != nullptr) ? psPtr->GetCommonShader() : nullptr;

    // Optional one-shot per-(cb,field) dump so the user can discover TF2's
    // actual sun field name. Throttled both at the draw level (1/64) AND
    // at the per-tuple log level (static dedup set). Without the draw-level
    // throttle this took a global mutex + 3 string allocs per field per
    // draw and tanked TF2 to ~1fps even though the actual log lines were
    // bounded by the dedup set. Don't remove the throttle.
    bool runFieldsDump = false;
    if (RtxOptions::dumpEngineSunCBFields()) {
      static std::atomic<uint32_t> sFldDrawCounter{ 0 };
      const uint32_t fn = sFldDrawCounter.fetch_add(1, std::memory_order_relaxed);
      runFieldsDump = ((fn & 63u) == 0u);
    }
    if (runFieldsDump) {
      static std::mutex sDumpMtx;
      static std::unordered_set<std::string> sDumpedTuples;
      auto dumpShader = [&](const D3D11CommonShader* common, const char* tag) {
        if (!common) return;
        for (const auto& [cbName, slot] : common->GetCBufferNamesAndSlots()) {
          const auto* cb = common->FindCBuffer(cbName);
          if (!cb) continue;
          for (const auto& [fieldName, f] : cb->fields) {
            const std::string key = std::string(tag) + "|" + cbName + "|" + fieldName;
            std::lock_guard<std::mutex> lk(sDumpMtx);
            if (sDumpedTuples.insert(key).second) {
              Logger::info(str::format(
                "[EngineSun.dump] stage=", tag,
                " cb=\"", cbName, "\" slot=", slot,
                " field=\"", fieldName, "\"",
                " off=", f.offset, " size=", f.size,
                " used=", (f.used ? 1 : 0)));
            }
          }
        }
      };
      dumpShader(vsCommon, "VS");
      dumpShader(psCommon, "PS");
    }

    // NV-DXVK [EngineSunCapture]: live value dumper. The names-only dump
    // above tells you what fields exist; this tells you what's IN them so
    // you can pick out the sun without RenderDoc/PIX. For every vec3/vec4-
    // sized field on the bound shaders, accumulate (minMag, maxMag, last
    // sample, sample count) across draws. Periodically log a summary with
    // a heuristic classification:
    //   DIRECTION_LIKELY = magnitude consistently ~1.0 over many samples
    //                      (sun direction, normal, etc.)
    //   COLOR_LIKELY     = all components positive, magnitude > 0.05,
    //                      max component <= 8.0 (RGB illuminance)
    //   OTHER            = neither â€” matrices, scalars-in-vec3, junk
    //
    // Walk into a sunlit area, pan the camera around for ~30 seconds, then
    // grep the remix-dxvk log for "DIRECTION_LIKELY" and "COLOR_LIKELY".
    // The matching field name plugs straight into engineSunDirField /
    // engineSunColorField.
    // Throttle the value walk to ~1 in 64 draws so 10k draws/frame
    // doesn't melt the CPU on the cbuffer scan. Stats still converge
    // in seconds because we just need ~8 samples per field to classify.
    bool runValueDump = false;
    if (RtxOptions::dumpEngineSunCBValues()) {
      static std::atomic<uint32_t> sValDrawCounter{ 0 };
      const uint32_t dn = sValDrawCounter.fetch_add(1, std::memory_order_relaxed);
      runValueDump = ((dn & 63u) == 0u);
    }
    if (runValueDump) {
      struct FieldStats {
        float    minMag    = std::numeric_limits<float>::max();
        float    maxMag    = 0.0f;
        float    lastX = 0, lastY = 0, lastZ = 0;
        float    minR = std::numeric_limits<float>::max(), minG = minR, minB = minR;
        float    maxR = -std::numeric_limits<float>::max(), maxG = maxR, maxB = maxR;
        uint32_t samples         = 0;
        uint64_t lastLoggedFrame = 0;
        uint32_t sizeBytes       = 0;
      };
      static std::mutex sValMtx;
      static livestate::LiveCache<std::unordered_map<std::string, FieldStats>> sStats;

      const uint64_t curFrame = gameFrame();
      const uint32_t logEveryN = std::max<uint32_t>(1u,
        RtxOptions::dumpEngineSunValuesEveryNFrames());

      auto dumpShaderValues = [&](const D3D11CommonShader* common,
                                  const char* tag, char stageChar) {
        if (!common) return;
        const auto& cbs = (stageChar == 'V')
          ? m_context->m_state.vs.constantBuffers
          : m_context->m_state.ps.constantBuffers;
        for (const auto& [cbName, slot] : common->GetCBufferNamesAndSlots()) {
          if (slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) continue;
          const auto* cb = common->FindCBuffer(cbName);
          if (!cb) continue;
          const auto& binding = cbs[slot];
          if (binding.buffer == nullptr) continue;
          const auto map = binding.buffer->GetMappedSlice();
          const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
          if (p == nullptr) continue;
          const size_t bufSize = binding.buffer->Desc()->ByteWidth;
          const size_t baseOff = static_cast<size_t>(binding.constantOffset) * 16;

          for (const auto& [fieldName, f] : cb->fields) {
            // Only vec3 (12) and vec4 (16) candidates. Larger sizes are
            // matrices / arrays â€” they're not the sun even if a stride-
            // misaligned read would parse them as one.
            if (f.size != 12 && f.size != 16) continue;
            const size_t fullOff = baseOff + f.offset;
            if (fullOff + 12 > bufSize) continue;
            float vx, vy, vz;
            std::memcpy(&vx, p + fullOff + 0, 4);
            std::memcpy(&vy, p + fullOff + 4, 4);
            std::memcpy(&vz, p + fullOff + 8, 4);
            if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz)) continue;

            const std::string key = std::string(tag) + "|" + cbName + "|" + fieldName;
            std::lock_guard<std::mutex> lk(sValMtx);
            FieldStats& s = sStats[key];
            s.sizeBytes = f.size;
            const float mag = std::sqrt(vx*vx + vy*vy + vz*vz);
            if (mag < s.minMag) s.minMag = mag;
            if (mag > s.maxMag) s.maxMag = mag;
            if (vx < s.minR) s.minR = vx; if (vx > s.maxR) s.maxR = vx;
            if (vy < s.minG) s.minG = vy; if (vy > s.maxG) s.maxG = vy;
            if (vz < s.minB) s.minB = vz; if (vz > s.maxB) s.maxB = vz;
            s.lastX = vx; s.lastY = vy; s.lastZ = vz;
            ++s.samples;

            // Throttle log to once per logEveryN frames per (stage,cb,field)
            // tuple. After ~8 samples we have enough variance to classify.
            if (s.samples >= 8 && curFrame >= s.lastLoggedFrame + logEveryN) {
              s.lastLoggedFrame = curFrame;
              const bool dirLikely =
                s.maxMag <= 1.10f && s.minMag >= 0.90f && s.maxMag > 0.0f;
              const bool colorLikely = !dirLikely
                && s.minR >= -0.01f && s.minG >= -0.01f && s.minB >= -0.01f
                && s.maxR <= 8.0f   && s.maxG <= 8.0f   && s.maxB <= 8.0f
                && s.maxMag >= 0.05f;
              const char* verdict =
                dirLikely   ? "DIRECTION_LIKELY" :
                colorLikely ? "COLOR_LIKELY"     : "OTHER";
              Logger::info(str::format(
                "[EngineSun.values] ", verdict,
                " stage=", tag, " cb=\"", cbName, "\" field=\"", fieldName, "\"",
                " size=", f.size,
                " last=(", s.lastX, ",", s.lastY, ",", s.lastZ, ")",
                " mag[min,max]=[", s.minMag, ",", s.maxMag, "]",
                " R[min,max]=[", s.minR, ",", s.maxR, "]",
                " G[min,max]=[", s.minG, ",", s.maxG, "]",
                " B[min,max]=[", s.minB, ",", s.maxB, "]",
                " n=", s.samples));
            }
          }
        }
      };
      dumpShaderValues(vsCommon, "VS", 'V');
      dumpShaderValues(psCommon, "PS", 'P');
    }

    // NV-DXVK [EngineSunCapture]: real read + publish. Field names
    // confirmed from the dump diagnostics:
    //   CBufCommonPerCamera.c_sunDir   off=288 vec3
    //   CBufCommonPerCamera.c_sunColor off=276 vec3
    // Both fields exist on every shader that binds CBufCommonPerCamera
    // (cb2). We read whichever stage exposes them - VS preferred so the
    // values latch even when only the depth pre-pass is bound.
    // [EngineSun.why] records WHICH gate rejected, so the per-window histogram
    // can name the reason this capture has never once succeeded. Last writer
    // wins: the reads are tried VS-then-PS, so this ends up holding the reason
    // the final attempt failed, which is the one that mattered.
    uint32_t sunWhy = kSunNoLoc;
    auto readSunVec3 = [&](const D3D11CommonShader* common,
                           const auto& cbs,
                           const char* fieldName,
                           Vector3& out) -> bool {
      if (!common) { sunWhy = kSunNoLoc; return false; }
      // [SunMemo]: location only - the value below is still read fresh from
      // the mapped cbuffer every capture, so per-map sun/sky/fog changes
      // still republish. See memoCBFieldLoc.
      auto loc = memoCBFieldLoc(common, "CBufCommonPerCamera", fieldName);
      if (!loc.has_value() || loc->size < 12
          || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
        sunWhy = kSunNoLoc;
        return false;
      }
      // NV-DXVK [EngineSun D3D_SVF_USED] 2026-08-06: require that the shader
      // we are reading from ACTUALLY CONSUMES the field.
      //
      // [EngineSun.zero] measured dirUsed=0 colUsed=0 on the shader this
      // capture had been reading from every draw: it consumes NEITHER field.
      // RDEF lists every DECLARED field regardless of usage, so the location
      // resolved fine and the read "succeeded" — c_sunDir even returned a
      // clean unit vector (0.379294, 0.340452, 0.860365), magnitude 0.99997,
      // which is why the magSq gate never once fired and the failure looked
      // like a colour-only problem. It was not: BOTH values came from a
      // shader that never reads them, so neither was authoritative and the
      // zero colour is simply what those bytes hold.
      //
      // This is the same defect D3D11CommonShader::ReadsCBField was written
      // for (see its comment, and the FS_7a6e4c5725a53e07 c_uv1RotScale case
      // that destroyed character UVs). FindCBField dropped the flag, so this
      // caller could not see it; CBFieldLoc now carries it.
      //
      // Consequence to expect: if NO bound shader ever reads these fields,
      // this capture correctly stops publishing and [EngineSun.why] reads
      // unused=100%. That is the ANSWER, not a regression — it means TF2's
      // sun colour must be sourced from wherever it is actually consumed, and
      // it is strictly better than publishing a value we cannot trust. It also
      // makes the reject cheap: it lands before GetMappedSlice and the
      // write-combined reads, which is most of tc_sun's per-draw cost.
      if (!loc->used) {
        sunWhy = kSunUnused;
        return false;
      }
      const auto& cb = cbs[loc->slot];
      if (cb.buffer == nullptr) { sunWhy = kSunNoCb; return false; }
      const auto map = cb.buffer->GetMappedSlice();
      const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
      if (p == nullptr) { sunWhy = kSunNoMap; return false; }
      const size_t base = static_cast<size_t>(cb.constantOffset) * 16 + loc->offset;
      if (base + 12 > cb.buffer->Desc()->ByteWidth) { sunWhy = kSunRange; return false; }
      const float* fp = reinterpret_cast<const float*>(p + base);
      if (!std::isfinite(fp[0]) || !std::isfinite(fp[1]) || !std::isfinite(fp[2])) {
        sunWhy = kSunNonFinite;
        return false;
      }
      out = Vector3 { fp[0], fp[1], fp[2] };
      return true;
    };

    // NV-DXVK [SunLocMemo] 2026-08-06: single-probe read of BOTH fields.
    //
    // This replaced four memoCBFieldLoc probes and up to four GetMappedSlice
    // calls per draw. c_sunDir and c_sunColor live in the same cbuffer — the
    // [EngineSun.zero] capture confirmed dirSlot=2 colSlot=2 — so one slot
    // resolution and ONE mapped pointer serve both reads, and memoSunLocs
    // folds declared/size/slot/D3D_SVF_USED into one cached verdict.
    //
    // A shader that cannot supply the sun (the overwhelming majority) now costs
    // exactly one 8-way memo hit and returns before touching a constant buffer.
    // The reads for a viable shader are two 12-byte loads off one pointer
    // instead of two independent map-and-read sequences.
    //
    // VS is still preferred over PS so the values latch even when only the
    // depth pre-pass is bound — same precedence as the four-call version, just
    // resolved per stage instead of per field. Both fields must come from the
    // SAME stage now, which is a correctness improvement: the old code could
    // pair a direction read from the VS with a colour read from the PS, i.e.
    // two different cbuffers, and call the result one coherent sun.
    Vector3 dir{}, color{};
    bool dirFromVs = false, colFromVs = false;
    bool gotSun = false;

    auto readSunPair = [&](const D3D11CommonShader* common,
                           const auto& cbs, bool isVs) -> bool {
      const SunFieldLocs locs = memoSunLocs(common);
      if (!locs.viable) {
        // Distinguish "field absent" from "present but fxc marked it unused" —
        // completely different fixes — using the flag the memo already carries,
        // so this costs nothing beyond the probe we have already done.
        sunWhy = locs.declared ? kSunUnused : kSunNoLoc;
        return false;
      }
      const auto& cb = cbs[locs.slot];
      if (cb.buffer == nullptr) { sunWhy = kSunNoCb; return false; }
      const auto map = cb.buffer->GetMappedSlice();
      const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
      if (p == nullptr) { sunWhy = kSunNoMap; return false; }
      const size_t cbBase   = static_cast<size_t>(cb.constantOffset) * 16;
      const size_t dirBase  = cbBase + locs.dirOffset;
      const size_t colBase  = cbBase + locs.colOffset;
      const uint32_t byteWidth = cb.buffer->Desc()->ByteWidth;
      if (dirBase + 12 > byteWidth || colBase + 12 > byteWidth) {
        sunWhy = kSunRange;
        return false;
      }
      const float* fd = reinterpret_cast<const float*>(p + dirBase);
      const float* fc = reinterpret_cast<const float*>(p + colBase);
      if (!std::isfinite(fd[0]) || !std::isfinite(fd[1]) || !std::isfinite(fd[2])
       || !std::isfinite(fc[0]) || !std::isfinite(fc[1]) || !std::isfinite(fc[2])) {
        sunWhy = kSunNonFinite;
        return false;
      }
      dir   = Vector3 { fd[0], fd[1], fd[2] };
      color = Vector3 { fc[0], fc[1], fc[2] };
      dirFromVs = colFromVs = isVs;
      return true;
    };

    // A model placed from its call has no shader bound that names the sun: then by one that did, if the camera's constants
    // are where that one had them.
    const auto& psConstants = m_context->m_state.ps.constantBuffers;
    static Com<D3D11PixelShader> s_sunShader;
    static const void* s_sunBuffer = nullptr;
    if (psCommon != nullptr && memoSunLocs(psCommon).viable) {
      s_sunShader = psPtr;
      s_sunBuffer = psConstants[memoSunLocs(psCommon).slot].buffer.ptr();
    } else if (s_sunShader != nullptr && psConstants[memoSunLocs(s_sunShader->GetCommonShader()).slot].buffer.ptr() == s_sunBuffer) {
      psCommon = s_sunShader->GetCommonShader();
    }
    gotSun = readSunPair(vsCommon, m_context->m_state.vs.constantBuffers, true);
    if (!gotSun) {
      gotSun = readSunPair(psCommon, psConstants, false);
    }
    if (!gotSun) {
      g_sunWhy[sunWhy].fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    // NV-DXVK [SunLatch] 2026-08-06: arm the once-per-frame latch HERE, on an
    // AUTHORITATIVE READ — not on a successful publish at the tail.
    //
    // This is the structural cost of this function, and it is much larger than
    // the per-draw work. The latch used to arm only after the content checks
    // (magSq / colMag) passed, so a frame in which the cbuffer legitimately
    // holds a zero sun colour NEVER armed it, and all ~870 draws/frame that
    // reach this point re-did the whole gauntlet — memo probe, GetMappedSlice,
    // two write-combined 12-byte reads — to arrive at the same answer 870 times.
    // [EngineSun.why] shows exactly that shape: colMag=44644 per window with
    // published=0.
    //
    // WHY THIS IS CORRECT AND NOT A "GIVE UP AFTER N TRIES" HEURISTIC. The
    // retry existed because a draw that CANNOT SEE the fields must not suppress
    // a later draw that can. That distinction is now made precisely, one step
    // earlier, by memoSunLocs' viability verdict (declared + sized + same slot +
    // D3D_SVF_USED) plus the bound/mapped checks. Reaching this line means a
    // shader that genuinely CONSUMES both fields handed us finite values out of
    // its live cbuffer — that is not a failed attempt, it is THE answer for this
    // frame. The values are per-MAP constants, so every other draw this frame
    // reading the same cbuffer necessarily agrees; asking 869 more times cannot
    // change it.
    //
    // The content checks below therefore now decide whether to PUBLISH, which
    // is what they were always for, rather than whether to RETRY, which they
    // were never suited to.
    //
    // EXPOSURE, stated: the first authoritative read of a frame wins. If that
    // draw's cbuffer holds invalid content, this frame publishes nothing and the
    // next frame tries again — self-correcting, because the capture re-runs
    // every frame and a one-frame delay in a per-map constant is invisible. The
    // [EngineSun.why] histogram makes it observable if it ever happens: a frame
    // that latches on bad content still increments magSq or colMag.
    s_sunCapturedFrame.store(sunFrameNow, std::memory_order_relaxed);

    // NV-DXVK [perf] 2026-08-06: the two validity rejections below are
    // HOISTED from the tail of this function.
    //
    // They used to run only after every remaining field had been read, and
    // those fields live in mapped WRITE-COMBINED cbuffer memory - uncached
    // reads at roughly 300 MB/s, which is what this function's header comment
    // means by "a dozen small reads of mapped cbuffer memory". The draws that
    // fail here are the COMMON case, not the rare one: TF2's depth-only and
    // shadow-cascade passes DECLARE CBufCommonPerCamera but push zeros into
    // it (see the c_sunColor note below), so they reached the tail having
    // already paid for c_skyColor, c_fogColorFactor, three floats,
    // c_forceExposure and the 32-byte c_fogParams blob - then threw it away.
    // Because the once-per-frame latch arms only on SUCCESS, that repeated on
    // every draw until a good one latched. [GapSampler] put 18% of the frame
    // thread in exactly those read lines.
    //
    // This is a pure reordering. Both paths return false without publishing
    // and without side effects - everything between here and the tail only
    // writes function-local values - so no caller can distinguish the two
    // orders, and the retry-until-success behaviour the latch depends on is
    // untouched.

    // Reject zero-direction draws (uninitialised cbuffer state on certain
    // pre-game-load passes). Magnitude should be ~1.0 in steady state.
    const float magSq = dir.x*dir.x + dir.y*dir.y + dir.z*dir.z;
    if (magSq < 1e-6f) {
      g_sunWhy[kSunMagSq].fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    // Reject zero-colour reads. Some shader stages declare c_sunColor
    // in RDEF but TF2 doesn't push the value for those passes
    // (depth-only, shadow cascade, pre-game-load). Capturing zero and
    // propagating it into Hillaire's sun illuminance blacks out all
    // atmospheric scattering and breaks the path tracer downstream.
    // Wait for a draw whose cbuffer actually has the sun colour.
    const float colMag = color.x + color.y + color.z;
    if (colMag < 1e-3f) {
      g_sunWhy[kSunColMag].fetch_add(1, std::memory_order_relaxed);
      // NV-DXVK [EngineSun.zero] 2026-08-06: [EngineSun.why] came back
      // colMag=100%, every other gate 0 — including magSq, which is tested
      // FIRST. So c_sunDir reads a valid non-zero direction on every draw while
      // c_sunColor reads black on every draw. That kills the "depth/shadow
      // passes push zeros" explanation this function assumes (those would zero
      // BOTH and trip magSq), and it kills "wrong field names" (noLoc=0).
      //
      // The remaining candidate has a precedent in this tree: D3D11CommonShader
      // documents that RDEF lists every DECLARED field regardless of usage, and
      // that reading a field fxc marked [unused] picks up whatever is in the
      // buffer (see the FS_7a6e4c5725a53e07 c_uv1RotScale case). FindCBField
      // returns only {slot,offset,size} and DROPS that flag; ReadsCBField is
      // the accessor that keeps it. If c_sunColor is declared-but-unused on
      // these shaders, TF2 never uploads it and the bytes are legitimately
      // zero — in which case the fix is to find the shader that DOES read it,
      // not to keep sampling this one.
      //
      // One line per distinct VS, hard-capped, gameplay-gated. Prints the USED
      // flags beside the values so the answer is unambiguous either way.
      static std::atomic<uint32_t> sZeroN { 0 };
      if (sZeroN.load(std::memory_order_relaxed) < 12u
          && dxvk::tf2::g_engineHookCaptureCount.load(std::memory_order_relaxed) > 16u) {
        const D3D11CommonShader* dirSh = dirFromVs ? vsCommon : psCommon;
        const D3D11CommonShader* colSh = colFromVs ? vsCommon : psCommon;
        // Explicit type, not auto: the ternary's other arm is std::nullopt_t,
        // and naming the optional keeps the common type unambiguous.
        std::optional<D3D11CommonShader::CBFieldLoc> dirLoc, colLoc;
        if (dirSh) dirLoc = dirSh->FindCBField("CBufCommonPerCamera", "c_sunDir");
        if (colSh) colLoc = colSh->FindCBField("CBufCommonPerCamera", "c_sunColor");
        sZeroN.fetch_add(1, std::memory_order_relaxed);
        Logger::info(str::format(
          "[EngineSun.zero]",
          " dirStage=",  (dirFromVs ? "VS" : "PS"),
          " colStage=",  (colFromVs ? "VS" : "PS"),
          " dirUsed=",   (dirSh && dirSh->ReadsCBField("CBufCommonPerCamera", "c_sunDir")   ? 1 : 0),
          " colUsed=",   (colSh && colSh->ReadsCBField("CBufCommonPerCamera", "c_sunColor") ? 1 : 0),
          " dir=(", dir.x, ",", dir.y, ",", dir.z, ")",
          " col=(", color.x, ",", color.y, ",", color.z, ")",
          " dirOff=",  (dirLoc.has_value() ? int(dirLoc->offset) : -1),
          " dirSlot=", (dirLoc.has_value() ? int(dirLoc->slot)   : -1),
          " colOff=",  (colLoc.has_value() ? int(colLoc->offset) : -1),
          " colSlot=", (colLoc.has_value() ? int(colLoc->slot)   : -1)));
      }
      return false;
    }

    // c_skyColor (off=256) â€” per-map sky tint the TF2 sky shader
    // multiplies its skybox cubemap by. Carries the artist's overall
    // sky tint independent of the cubemap content. Falls back to
    // (1,1,1) if the field isn't reflected on this draw's shader,
    // which keeps Hillaire IBL at physics-only output.
    Vector3 skyColor { 1.0f, 1.0f, 1.0f };
    if (!readSunVec3(vsCommon, m_context->m_state.vs.constantBuffers,
                     "c_skyColor", skyColor)) {
      readSunVec3(psCommon, m_context->m_state.ps.constantBuffers,
                  "c_skyColor", skyColor);
    }

    // [SkyTune] c_fogColorFactor (vec3) â€” extra fog colour multiplier.
    Vector3 fogColorFactor { 1.0f, 1.0f, 1.0f };
    if (!readSunVec3(vsCommon, m_context->m_state.vs.constantBuffers,
                     "c_fogColorFactor", fogColorFactor)) {
      readSunVec3(psCommon, m_context->m_state.ps.constantBuffers,
                  "c_fogColorFactor", fogColorFactor);
    }

    // c_forceExposure / c_fogParams are read AFTER readSunFloat is
    // defined further below.

    // Extra single-float fields in the same cbuffer. RDEF gives us
    // their offsets via FindCBField; readSunFloat does the same
    // bind-resolve + bounds-check as readSunVec3 but for size 4.
    auto readSunFloat = [&](const D3D11CommonShader* common,
                            const auto& cbs,
                            const char* fieldName,
                            float& out) -> bool {
      if (!common) return false;
      auto loc = memoCBFieldLoc(common, "CBufCommonPerCamera", fieldName);
      if (!loc.has_value() || loc->size < 4
          || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
        return false;
      }
      const auto& cb = cbs[loc->slot];
      if (cb.buffer == nullptr) return false;
      const auto map = cb.buffer->GetMappedSlice();
      const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
      if (p == nullptr) return false;
      const size_t base = static_cast<size_t>(cb.constantOffset) * 16 + loc->offset;
      if (base + 4 > cb.buffer->Desc()->ByteWidth) return false;
      float v;
      std::memcpy(&v, p + base, 4);
      if (!std::isfinite(v)) return false;
      out = v;
      return true;
    };

    float sunHighlightSize = 0.0f;
    float maxLightingValue = 0.0f;
    float envMapLightScale = 1.0f;
    if (!readSunFloat(vsCommon, m_context->m_state.vs.constantBuffers,
                      "c_sunHighlightSize", sunHighlightSize)) {
      readSunFloat(psCommon, m_context->m_state.ps.constantBuffers,
                   "c_sunHighlightSize", sunHighlightSize);
    }
    if (!readSunFloat(vsCommon, m_context->m_state.vs.constantBuffers,
                      "c_maxLightingValue", maxLightingValue)) {
      readSunFloat(psCommon, m_context->m_state.ps.constantBuffers,
                   "c_maxLightingValue", maxLightingValue);
    }
    if (!readSunFloat(vsCommon, m_context->m_state.vs.constantBuffers,
                      "c_envMapLightScale", envMapLightScale)) {
      readSunFloat(psCommon, m_context->m_state.ps.constantBuffers,
                   "c_envMapLightScale", envMapLightScale);
    }

    // [SkyTune] c_forceExposure (float) â€” when nonzero, per-map
    // exposure override.
    float forceExposure = 0.0f;
    if (!readSunFloat(vsCommon, m_context->m_state.vs.constantBuffers,
                      "c_forceExposure", forceExposure)) {
      readSunFloat(psCommon, m_context->m_state.ps.constantBuffers,
                   "c_forceExposure", forceExposure);
    }

    // [SkyTune] c_fogParams (FogUnion, 32 bytes = 8 floats). Read as
    // a raw blob because the union's inner fields aren't reflected by
    // name. Atmosphere consumer interprets the layout (fogParam0 = vec4
    // colour+param, fogParam1 = vec4 dist params).
    float fogParam0[4] = { 1.0f, 1.0f, 1.0f, 0.0f };
    float fogParam1[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    auto readFogBlob = [&](const D3D11CommonShader* common,
                           const auto& cbs) -> bool {
      if (!common) return false;
      auto loc = memoCBFieldLoc(common, "CBufCommonPerCamera", "c_fogParams");
      if (!loc.has_value() || loc->size < 32
          || loc->slot >= D3D11_COMMONSHADER_CONSTANT_BUFFER_API_SLOT_COUNT) {
        return false;
      }
      const auto& cb = cbs[loc->slot];
      if (cb.buffer == nullptr) return false;
      const auto map = cb.buffer->GetMappedSlice();
      const uint8_t* p = reinterpret_cast<const uint8_t*>(map.mapPtr);
      if (p == nullptr) return false;
      const size_t base = static_cast<size_t>(cb.constantOffset) * 16 + loc->offset;
      if (base + 32 > cb.buffer->Desc()->ByteWidth) return false;
      std::memcpy(fogParam0, p + base,      16);
      std::memcpy(fogParam1, p + base + 16, 16);
      // NaN check on each component
      for (int i = 0; i < 4; ++i) {
        if (!std::isfinite(fogParam0[i]) || !std::isfinite(fogParam1[i])) {
          return false;
        }
      }
      return true;
    };
    if (!readFogBlob(vsCommon, m_context->m_state.vs.constantBuffers)) {
      readFogBlob(psCommon, m_context->m_state.ps.constantBuffers);
    }

    // (magSq / colMag rejections were here; hoisted to directly after the
    // c_sunDir + c_sunColor reads above so a rejected draw stops before the
    // remaining write-combined cbuffer reads. See the note at the hoist.)

    EngineSunSnapshot snap;
    snap.worldDirection   = dir;
    snap.colorLinear      = color;
    snap.sunHighlightSize = sunHighlightSize;
    snap.maxLightingValue = maxLightingValue;
    snap.envMapLightScale = envMapLightScale;
    snap.skyColor         = skyColor;
    snap.fogColorFactor   = fogColorFactor;
    snap.forceExposure    = forceExposure;
    std::memcpy(snap.fogParam0, fogParam0, 16);
    std::memcpy(snap.fogParam1, fogParam1, 16);
    snap.frameId          = gameFrame();
    snap.valid            = true;
    g_sunWhy[kSunPublished].fetch_add(1, std::memory_order_relaxed);
    publishEngineSunCapture(snap);

    // NV-DXVK [SunLatch]: already armed at the authoritative-read point above,
    // which is the earliest place the answer for this frame is known. Kept as a
    // harmless idempotent store so the publish path still reads as self-contained
    // if the arming point is ever moved back.
    s_sunCapturedFrame.store(sunFrameNow, std::memory_order_relaxed);

    // Throttled confirmation log. Includes ALL captured fields so each
    // line confirms the full snapshot is flowing end-to-end.
    static std::atomic<uint64_t> sPubN{ 0 };
    const uint64_t pn = sPubN.fetch_add(1, std::memory_order_relaxed);
    if ((pn & 0x3FFu) == 0u) {
      Logger::info(str::format(
        "[EngineSun.publish] n=", pn,
        " frame=", snap.frameId,
        " dir=(", dir.x, ",", dir.y, ",", dir.z, ")",
        " color=(", color.x, ",", color.y, ",", color.z, ")",
        " sunHighlightSize=", sunHighlightSize,
        " maxLightingValue=", maxLightingValue,
        " envMapLightScale=", envMapLightScale,
        " skyColor=(", skyColor.x, ",", skyColor.y, ",", skyColor.z, ")",
        " fogColorFactor=(", fogColorFactor.x, ",", fogColorFactor.y, ",", fogColorFactor.z, ")",
        " forceExposure=", forceExposure,
        " fogParam0=(", fogParam0[0], ",", fogParam0[1], ",", fogParam0[2], ",", fogParam0[3], ")",
        " fogParam1=(", fogParam1[0], ",", fogParam1[1], ",", fogParam1[2], ",", fogParam1[3], ")"));
    }
    return true;
  }

  // NV-DXVK [EngineLightsCapture]: Tier 2 commit. Walk the mirrored
  // s_globalLights buffer once per frame, convert each populated entry
  // to an RtxLegacyLight, and route through RtxContext::addLights ->
  // SceneManager::addLight -> LightData::tryCreate -> LightManager.
  // That's the same pipeline DX9 fixed-function lights take, so all
  // existing anti-culling / light matching / RTXDI behavior applies
  // automatically.
  //
  // Layout decoded from the dump:
  //   v0.xyz = colour RGB (HDR pre-scaled)
  //   v0.w   = shadow map index (int32)
  //   v1.xyz = world position
  //   v1.w   = invRangeSquared  (range = 1/sqrt(v1.w))
  //   v3.xyz = principal direction (only meaningful for type=2 spots,
  //            type=1/3 carry a constant encoding axis here)
  //   v3.w   = light type (int32):
  //              0 mode-A: sun cascade entry (v1.xyz is unit dir, skip)
  //              0 mode-B: ambient point   - submit as Point
  //              1: shadow point/spot      - submit as Point for now
  //              2: arena spot              - submit as Spot
  //              3: projector               - submit as Point for now
  //              (v3/v4/v5 cone semantics for t1/t3 still being decoded)
  //   v4/v5  = projection axes for type=2 (cone shape)
  //
  // The engine's lamps, from the copy of the light buffer the game filled for this frame. A job.
  static void readEngineLamps(const Vector3& eye, const EngineSunSnapshot& sun, std::vector<RtxLegacyLight>& lights) {
    const float colourScale = RtxOptions::engineLightIntensityScale();
    const Vector3 mainSun = safeNormalize(sun.worldDirection, Vector3(0.0f, 0.0f, 1.0f));
    std::vector<RtxLegacyLight> fillSuns;

    std::lock_guard<std::mutex> lk(tf2::g_lightBufferMirrorMutex);
    if (!tf2::g_lightBufferMirrorPopulated) return;
    const size_t count = tf2::g_lightBufferMirror.size() / 112;
    for (size_t i = 0; i < count; ++i) {
      const uint8_t* const entry = tf2::g_lightBufferMirror.data() + i * 112;
      // Most slots are unused and all zero.
      uint64_t raw[14], anyBits = 0;
      std::memcpy(raw, entry, sizeof(raw));
      for (const uint64_t w : raw) anyBits |= w;
      if (anyBits == 0) continue;
      float f[28];
      std::memcpy(f, raw, sizeof(f));

      // GROUND TRUTH from FS_e94c24674c shader disassembly:
      //   struct HardwareLight {
      //     float3 color;              // off  0   (f[0..2])
      //     int    shadowIndex;        // off 12   (f[3]  bit-cast int) 16384=no shadow
      //     float3 pos;                // off 16   (f[4..6])
      //     float  rcpMaxRadius;       // off 28   (f[7])   = 1/range
      //     float3 spotDir;            // off 32   (f[8..10])
      //     float  spotBias;           // off 44   (f[11])
      //     float  spotExpSel;         // off 48   (f[12])
      //     float  attenLinear;        // off 52   (f[13])
      //     float  attenQuadratic;     // off 56   (f[14])
      //     int    shdFlags;           // off 60   (f[15] bit-cast int)
      //     float3 spotAxisX;          // off 64   (f[16..18])  perpendicular to spotDir
      //     float  rcpMaxRadiusSq;     // off 76   (f[19])  = 1/range^2 precomputed
      //     float3 spotAxisY;          // off 80   (f[20..22])
      //     float  emitterRadius;      // off 92   (f[23])  physical disc radius
      //     float  specularIntensity;  // off 96   (f[24])
      //     float  highlightSize;      // off 100  (f[25])
      //     int    isSun;              // off 104  (f[26] bit-cast int)
      //     int    isRealTime;         // off 108  (f[27] bit-cast int)
      //   };

      // Reject all-zero / denormal-junk entries (unused buffer slots).
      // As bits: without the sign, a larger number is a larger magnitude, and infinity and NaN come last.
      int32_t bits[28], largest = 0, tiny = 0;
      const float tinyValue = 1e-20f;
      std::memcpy(bits, f, sizeof(bits));
      std::memcpy(&tiny, &tinyValue, sizeof(tiny));
      for (int j = 0; j < 28; ++j) largest = std::max(largest, bits[j] & 0x7FFFFFFF);
      if (largest <= tiny || largest >= 0x7F800000) continue;

      int32_t shadowIndex, shdFlagsI, isSun, realTime;
      std::memcpy(&shadowIndex, &f[3], 4);
      std::memcpy(&shdFlagsI, &f[15], 4);
      std::memcpy(&isSun, &f[26], 4);
      std::memcpy(&realTime, &f[27], 4);

      // The atmosphere owns the sun in c_sunDir. A level can have a second one (a forest: toward (-0.12,-0.18,0.98),
      // colour (3.1,3.2,4.0) beside a sun of 8). The engine shades it as albedo * colour * N.L, and a distant light
      // of radiance R does the same with R, so the colour goes in as it is. Shadow cascades repeat a sun.
      if (isSun != 0) {
        const Vector3 toSun(f[4], f[5], f[6]);
        const float size = length(toSun);
        const bool known = std::any_of(fillSuns.begin(), fillSuns.end(), [&](const RtxLegacyLight& s) {
          return lengthSqr(Vector3(s.Direction.x, s.Direction.y, s.Direction.z) + toSun) < 1e-4f; });
        if (!sun.valid || size <= 0.9f || size >= 1.1f || known || dot(toSun, mainSun) > 0.999f) continue;
        RtxLegacyLight fill = {};
        fill.Type      = RtxLegacyLightType_Directional;
        fill.Diffuse   = Vector4(f[0], f[1], f[2], 1.0f);
        fill.Direction = Vector4(-f[4], -f[5], -f[6], 0.0f);
        fill.forceHash = (uint64_t(i) + 1ull) * 0x9E3779B97F4A7C15ull;
        fillSuns.push_back(fill);
        continue;
      }
      if (f[4] * f[4] + f[5] * f[5] + f[6] * f[6] < 1e-6f) continue;   // a slot without a place

      RtxLegacyLight L = {};
      // Not clamped to c_maxLightingValue: an inverse-square lamp carries a colour
      // like 100,000 that is divided by the distance squared.
      L.Diffuse  = Vector4(f[0] * colourScale, f[1] * colourScale, f[2] * colourScale, 1.0f);
      L.Specular = Vector4(f[24], f[24], f[24], 0.0f);  // specularIntensity (uniform)
      L.Ambient  = Vector4(0.0f, 0.0f, 0.0f, 0.0f);
      L.Position = Vector4(f[4], f[5], f[6], 1.0f);

      // Range from rcpMaxRadius (1/range). Guard against zero/NaN.
      float range = 4000.0f;
      if (f[7] > 1e-12f && std::isfinite(f[7])) {
        range = 1.0f / f[7];
      }
      L.Range = range;
      L.Falloff      = 1.0f;
      // The fade, exactly as the lit pixel shader has it. shdFlags bit 0 picks
      // inverse square, else 1 + attenLinear*r + attenQuadratic*r^2 with
      // r = distance / range; bit 1 adds the spot cone. Approximating it with a
      // plain inverse-square light made a lamp 12x too bright at half its range
      // and never let it end, which whited out the training room (2026-12-24).
      L.Fade.mode      = RtLampFade::Enabled
                       | ((shdFlagsI & 1) != 0 ? RtLampFade::InverseSquare : 0u)
                       | ((shdFlagsI & 2) != 0 ? RtLampFade::Spot : 0u);
      L.Fade.toLamp    = Vector3(f[8], f[9], f[10]);
      L.Fade.spotBias  = f[11];
      L.Fade.spotCurve = f[12];
      L.Fade.range     = range;
      L.Fade.linear    = f[13];
      L.Fade.quadratic = f[14];
      L.Fade.specular  = std::isfinite(f[24]) ? std::clamp(f[24], 0.0f, 1000.0f) : 1.0f;
      // shadowIndex 16384 = no shadow map: the game lets such a lamp shine through walls, and places
      // them behind walls on purpose. A lamp that is not real time had its shadows baked, so it keeps them.
      L.Fade.castsShadows = shadowIndex != 16384 || realTime == 0 || !RtxOptions::engineLampShadowFlags();

      // emitterRadius (off 92, f[23]) â€” physical light source size.
      // For a path tracer this controls soft-shadow penumbra width
      // (the wider the emitter, the softer the shadow). Plumbing it
      // through RtxLegacyLight overrides the global fixed radius in
      // createFromPointSpot. Guard against zero-magnitude or NaN.
      if (std::isfinite(f[23]) && f[23] > 0.0f) {
        L.EmitterRadius = f[23];
      } else {
        L.EmitterRadius = 0.0f;  // fall back to global default
      }

      // Spot direction is at v2.xyz (offset 32). For pure point lights this is
      // (0,0,0); for spots it points TO the lamp, scaled by the cone's sharpness.
      // The cone the renderer uses is L.Fade; Direction, Phi and Theta below only
      // reach the log and the light debug view.
      const float spotDirMag = std::sqrt(f[8]*f[8] + f[9]*f[9] + f[10]*f[10]);
      const bool hasSpotDir = (spotDirMag > 0.5f);

      if (hasSpotDir) {
        // Spotlight. spotAxisX (off 64) and spotAxisY (off 80) are
        // perpendicular to spotDir at unit distance - their magnitude
        // encodes the cone half-tangent.
        L.Type = RtxLegacyLightType_Spot;
        const float invDir = -1.0f / spotDirMag;   // the way it shines
        L.Direction = Vector4(f[8] * invDir, f[9] * invDir,
                              f[10] * invDir, 0.0f);
        const float axMag = std::sqrt(f[16]*f[16] + f[17]*f[17] + f[18]*f[18]);
        const float ayMag = std::sqrt(f[20]*f[20] + f[21]*f[21] + f[22]*f[22]);
        const float coneTan = std::max(0.05f, 0.5f * (axMag + ayMag));
        const float halfOuter = std::atan(coneTan);
        // Phi/Theta follow D3D9 convention: FULL cone angle in
        // RADIANS, not cos(halfAngle). createFromPointSpot does
        // m_ConeAngleRadians = light.Phi / 2.0f.
        L.Phi = 2.0f * halfOuter;

        // Inner cone derived from TF2's attenLinear (off 52, f[13])
        // and attenQuadratic (off 56, f[14]). Per the disassembled
        // shader at lines 537-540 these aren't distance-attenuation
        // coefficients - they shape the cone EDGE falloff via:
        //   r15.y = (1/sqrt(NdotCone)) * attenLinear + attenQuadratic
        //   falloff = NdotCone^2 * r15.y + 1
        // Larger |attenLinear| => softer edge. The "natural" magnitude
        // we observed (1.95) maps to a fairly soft transition (~30%
        // of the cone width). Convert that to inner-cone ratio via:
        //   innerRatio = 1 - clamp(|attenLinear| * 0.15, 0.05, 0.5)
        // so default values give an artist-tuned soft edge instead
        // of our previous fixed 0.85.
        float innerRatio = 0.85f;
        if (std::isfinite(f[13])) {
          const float al = std::abs(f[13]);
          innerRatio = 1.0f - std::min(0.5f, std::max(0.05f, al * 0.15f));
        }
        L.Theta = 2.0f * halfOuter * innerRatio;

        // spotExpSel (off 48, f[12]) -> RtLightShaping.focusExponent
        // via L.Falloff. The shader uses this as the cone-curve
        // exponent select, exactly what focusExponent does.
        if (std::isfinite(f[12]) && f[12] > 0.0f && f[12] < 64.0f) {
          L.Falloff = f[12];
        } else {
          L.Falloff = 1.0f;
        }
      } else {
        // Pure point / omni light. spotDir is zero so no orientation.
        L.Type = RtxLegacyLightType_Point;
        L.Direction = Vector4(0.0f, 0.0f, 1.0f, 0.0f);
      }

      // A lamp keeps its slot while it moves, so the slot says which lamp it is. Never 0, which means unknown.
      L.forceHash = (uint64_t(i) + 1ull) * 0x9E3779B97F4A7C15ull;
      lights.push_back(L);
    }

    const uint32_t most = RtxOptions::engineLightSubmitMaxCount();   // 0: all
    if (most != 0u && lights.size() > most) {
      const auto distance = [&](const RtxLegacyLight& l) { return lengthSqr(Vector3(l.Position.x, l.Position.y, l.Position.z) - eye); };
      std::nth_element(lights.begin(), lights.begin() + most, lights.end(),
        [&](const RtxLegacyLight& x, const RtxLegacyLight& y) { return distance(x) < distance(y); });
      lights.resize(most);
    }
    lights.insert(lights.end(), fillSuns.begin(), fillSuns.end());
  }

  void D3D11Rtx::SubmitEngineLights() {
    if (!RtxOptions::submitEngineLights() || tf2::g_lightBufferPtr.load(std::memory_order_relaxed) == 0u) return;
    static uint64_t s_frame = 0;   // called for every draw, and only the first in a frame counts
    if (s_frame == gameFrame()) return;
    s_frame = gameFrame();

    struct Lamps { Vector3 eye; EngineSunSnapshot sun; std::vector<RtxLegacyLight> lights; jobs::Counter read; };
    const auto lamps = std::make_shared<Lamps>();
    if (m_hasFanoutCamOrigin) lamps->eye = m_lastFanoutCamOrigin;
    lamps->sun = fetchEngineSunCapture();
    jobs::run("lights.read", jobs::Priority::RenderPath,
      [lamps = lamps.get()] { readEngineLamps(lamps->eye, lamps->sun, lamps->lights); }, lamps->read);
    m_context->EmitCs([lamps](DxvkContext* ctx) {
      if (!jobs::flush(lamps->read))
        return;
      static_cast<RtxContext*>(ctx)->addLights(lamps->lights.data(), uint32_t(lamps->lights.size()));
    });
  }

  // Keeps the bone matrices the game uploads. nativePropsSkipBones reads them.
  void D3D11Rtx::noteBones(const void* data, size_t size, size_t offset, size_t bufferSize) {
    if ((bufferSize != kBoneBlockOld * 48u && bufferSize != kBoneBlockBytes) || size < 48u || offset >= bufferSize)
      return;
    if (m_fullBoneCache.size() < bufferSize)
      m_fullBoneCache.resize(bufferSize, 0);
    std::memcpy(m_fullBoneCache.data() + offset, data, std::min(size, bufferSize - offset));
  }

  void D3D11Rtx::EndFrame(const Rc<DxvkImage>& backbuffer) {
    // [Perf.D3D11Rtx] top-level d3d11.dll-side per-frame wall time. EndFrame holds all the
    // main-thread bookkeeping plus a CS-thread EmitCs at the bottom. The CS lambda is async
    // (executes later on the CS thread), so we time only the main-thread synchronous portion
    // here. The OnDraw* accumulators (s_perfSubmitDraw*) cover the per-draw cost separately.
    const auto tEndFrameStart = std::chrono::steady_clock::now();

    if (D3D11Native* const native = D3D11Native::get())
      native->giveBack(m_context);

    // NV-DXVK [Perf.Report]: the report's frame clock and its emit trigger.
    // Placed at the very top of EndFrame on the frame thread, which is the one
    // place in the codebase guaranteed to run exactly once per presented frame.
    // Cost when rtx.perfReportFrames is 0 (the default): one relaxed increment
    // and one option read.
    perfreport::onFrameEnd(0u);

    // NV-DXVK [perf]: mark this as the frame-owning thread so vanish_diag's
    // ScopedCall only times entry points reached from here. Most of those live
    // in the templated common context and are also hit by the game's deferred
    // worker threads; blending their time in would make [Perf.Entry] unusable
    // for comparison against [Perf.Busy], which measures this thread alone.
    vanish_diag::t_isFrameThread = true;

    // NV-DXVK [StallWatch]: publish this thread's id and start the watchdog.
    // Done HERE because this is the one place that already knows which thread
    // owns the frame, and because the watchdog needs a thread id it can open a
    // handle on -- the heartbeat store in the ScopedCall constructor cannot do
    // it without dragging windows.h into that header.
    //
    // WHY A SEPARATE THREAD IS THE ONLY THING THAT CAN SEE THIS. The freezes
    // read afterGetData=12028ms in [Perf.Gap] with [Perf.SyncSite] bursts=0
    // through every one of them: the game is not spinning inside D3D11, it has
    // LEFT and not come back. Nothing inside this DLL runs during that window,
    // so no amount of instrumentation on our own entry points can say where it
    // went. An outside observer sampling the stalled thread can.
    if (vanish_diag::g_stallThreadId.load(std::memory_order_relaxed) == 0u) {
      vanish_diag::g_stallThreadId.store(::GetCurrentThreadId(), std::memory_order_relaxed);
      vanish_diag::stallWatchStart();
    }

    // NV-DXVK [BatchSubmitDraw]: drain the per-frame collect arena FIRST, before any of
    // EndFrame's own EmitCs work (engine-camera update, tail injectRTX). This guarantees
    // every geometry commit collected this frame is emitted â€” in original draw order â€”
    // ahead of injectRTX, matching the ordering the per-draw path produced. No-op when
    // batching is off or the arena is empty.
    flushGeometryBatch();

    // NV-DXVK [EngineCam] consumer: if the R_DrawWorldMeshes trampoline
    // captured fresh main-pass camera matrices this frame, forward them to
    // the SceneManager's CameraManager via processExternalCamera. This is
    // the AUTHORITATIVE source of Main when RtxOptions::useEngineHookMainCamera
    // is on â€” the per-draw classifier in rtx_camera_manager skips Main
    // updates in that mode, so the only thing setting Main is this once-
    // per-frame consumer.
    //
    // The CS-thread EmitCs lambda runs in FIFO order after this frame's
    // per-draw work, but before NEXT frame's per-draw work, so by the time
    // any next-frame OnDraw* fires, Main is already updated with this
    // frame's engine-derived pose. That's a 1-frame lag (we use frame N's
    // engine matrices for frame N+1's geometry classification), which is
    // acceptable because:
    //   - Source's view-setup matrices are computed BEFORE the engine
    //     submits world-geometry draws, so frame N's R_DrawWorldMeshes
    //     matrix IS frame N's gameplay camera.
    //   - frame N+1's actual rendering happens after we've already pushed
    //     frame N's matrix to CS; the lambda is what makes that frame's
    //     Main valid in time for its draws.
    //
    // Matrix conversion: engine stores 16 floats row-major. dxvk's Matrix4
    // is column-major (data[col][row] = math[row][col]; see decode at
    // rtx_camera_manager.cpp line 745). We transpose during the load.
    if (RtxOptions::useEngineHookMainCamera()) {
      // NV-DXVK [CamGeoLatch]: consume the camera that was latched with THIS
      // frame's geometry (at its first SubmitDraw) rather than re-reading the
      // live globals, which by now may hold a newer engine frame's pose than
      // the geometry we are about to submit was recorded under. See the long
      // comment at the g_latched* declarations for why the old fixed-offset
      // compensation could not be correct on every frame.
      //
      // Falls back to the live globals when this frame never latched: a frame
      // with no draws at all, or before the trampoline has ever fired. That
      // fallback is exactly the legacy behaviour, so the worst case here is
      // no worse than before.
      float latchW2v[16];
      float latchV2p[16];
      uint32_t latchEngFrame = 0;

      const bool haveLatch =
        RtxOptions::useCamGeoLatch()
        && g_latchPending.load(std::memory_order_acquire);

      if (haveLatch) {
        // Copy out BEFORE disarming. Once disarmed, the next draw is free to
        // overwrite the snapshot, and that draw can be on another thread.
        for (int i = 0; i < 16; ++i) {
          latchW2v[i] = g_latchedMainW2v[i];
          latchV2p[i] = g_latchedMainV2p[i];
        }
        latchEngFrame = g_latchedEngineFrame;
        // Re-arm: the next draw recorded after this present starts a fresh
        // frame's snapshot. This is what makes the flag mean "draws recorded
        // since the last consume".
        g_latchPending.store(false, std::memory_order_release);
      }

      const uint32_t curEngineFrame =
        haveLatch ? latchEngFrame : g_engineMainFrame;

      // NV-DXVK [EngineCamFrame] per-frame trace. The corruption under
      // investigation is a transient over the first ~10-20s of a level
      // (constant intensity, then stops, restarts on level reload, only
      // with useEngineHookMainCamera on). To find what flips at the moment
      // it stops we need EVERY early frame logged â€” not the first-64 sample
      // the [EngineCam] block below takes. Logs the engine-hook camera pose
      // + projection + counters every EndFrame. Capped at 6000 lines so a
      // long session doesn't grow the log without bound; 6000 frames covers
      // many minutes even at this build's framerate.
      //
      // Gameplay gate: pre-gameplay the camera matrix is all zeros so every
      // line was "camPos=(-0,-0,-0) fwd=(0,0,0) w2vT=(0,0,0)" â€” useless and
      // burning 1315 lines per menu session in the captured log. Same gate
      // used by rtx_instance_manager.cpp:648 / rtx_scene_manager.cpp:207.
      {
        // NV-DXVK [Perf] 2026-08-08: gated on rtx.logEngineCamFrame. The 6000-line
        // self-cap bounds the LOG size, not the per-frame cost -- until the cap is
        // reached this formats ~14 floats and writes a line on the frame thread
        // every single frame, and there was no way to stop it short of a rebuild.
        const bool inGameplayEcf =
          RtxOptions::logEngineCamFrame() &&
          tf2::g_engineHookCaptureCount.load(std::memory_order_relaxed) > 16u;
        static uint32_t s_ecfCount        = 0;
        static uint32_t s_ecfLastEngFrame = 0xFFFFFFFFu;
        if (inGameplayEcf && s_ecfCount < 6000u) {
          ++s_ecfCount;
          float w[16], p[16];
          for (int i = 0; i < 16; ++i) {
            w[i] = g_engineMainW2v[i];
            p[i] = g_engineMainV2p[i];
          }
          // camPos = -R^T . t  (same recovery convention as [EngineCam]).
          const float tx = w[3], ty = w[7], tz = w[11];
          const float cx = -(w[0]*tx + w[4]*ty + w[8]*tz);
          const float cy = -(w[1]*tx + w[5]*ty + w[9]*tz);
          const float cz = -(w[2]*tx + w[6]*ty + w[10]*tz);
          const uint32_t engAdvanced =
            (curEngineFrame != s_ecfLastEngFrame) ? 1u : 0u;
          s_ecfLastEngFrame = curEngineFrame;
          Logger::warn(str::format(
            "[EngineCamFrame] remixFrame=", gameFrame(),
            " engFrame=", curEngineFrame,
            " engAdvanced=", engAdvanced,
            // [CamGeoLatch] latch=1 means this frame used the camera latched
            // with its own geometry. liveEf is what the OLD code would have
            // consumed instead; liveEf != engFrame is a frame where the two
            // clocks had drifted apart and the fix actually did something.
            " latch=", haveLatch ? 1 : 0,
            " liveEf=", g_engineMainFrame,
            " captureCount=", dxvk::tf2::g_engineHookCaptureCount.load(std::memory_order_relaxed),
            " camPos=(", cx, ",", cy, ",", cz, ")",
            " fwd=(", w[8], ",", w[9], ",", w[10], ")",
            " w2vT=(", tx, ",", ty, ",", tz, ")",
            " proj=(", p[0], ",", p[5], ",", p[10], ",", p[11], ")"));
        }
      }

      if (curEngineFrame != m_lastConsumedEngineMainFrame && curEngineFrame != 0) {
        // NV-DXVK [tf2_engine_cvars]: re-apply the static-prop ConVar
        // overrides once per DISTINCT engine frame. This branch is already
        // the once-per-engine-frame point, and re-applying (rather than
        // writing once at startup) means the values are sweepable live from
        // rtx.conf and survive the engine resetting cvars across map loads.
        // No-ops entirely unless rtx.tf2StaticPropCvarOverride is True.
        {
          // Tf2Options, not RtxOptions -- these live in tf2_options.h to keep
          // them off the PCH. Same rtx.conf keys either way.
          tf2_engine_cvars::Overrides ov;
          ov.enabled = Tf2Options::tf2StaticPropCvarOverride();
          ov.earlyDepthPrepass =
            Tf2Options::tf2StaticPropEarlyDepthPrepass();
          ov.earlyDepthPrepassDist =
            Tf2Options::tf2StaticPropEarlyDepthPrepassDist();
          ov.includeOpaques =
            Tf2Options::tf2StaticPropIncludeOpaques();
          ov.includeOpaquesDist =
            Tf2Options::tf2StaticPropIncludeOpaquesDist();
          ov.drawDecalsInSortOrder =
            Tf2Options::tf2StaticPropDrawDecalsInSortOrder();
          tf2_engine_cvars::ApplyOverrides(ov);
        }

        // Snapshot the engine's row-major floats locally before constructing
        // the lambda. Holding pointers into volatile globals across the
        // EmitCs boundary would let a future trampoline fire mutate the
        // matrices while the lambda is in flight.
        // [CamGeoLatch] Prefer the geometry-paired snapshot. haveLatch means
        // this frame's first SubmitDraw captured the camera the draws were
        // recorded under; that is the whole point of the fix. Only fall back
        // to the live globals when no draw latched this frame.
        float engineW2v[16];
        float engineV2p[16];
        if (haveLatch) {
          // Local copies taken above, before the latch was disarmed.
          for (int i = 0; i < 16; ++i) {
            engineW2v[i] = latchW2v[i];
            engineV2p[i] = latchV2p[i];
          }
        } else {
          for (int i = 0; i < 16; ++i) {
            engineW2v[i] = g_engineMainW2v[i];
            engineV2p[i] = g_engineMainV2p[i];
          }
        }

        // NV-DXVK [CamGeoLatch]: engineW2v/engineV2p above are already the
        // pose paired with THIS frame's geometry, so there is nothing to
        // phase-correct here -- just feed them through.
        //
        // This replaced [zigzag fix B], an 8-deep ring that fed Main a capture
        // engineHookMainCameraFrameDelay engine-frames behind the newest.
        // That cancelled the camera/geometry mismatch on average rather than
        // removing it, so it could not be right on frames where the engine did
        // not advance exactly once per Remix frame. Measured after the latch
        // landed: liveEf != engFrame on 1552 of 1555 frames, i.e. the old
        // consumer was reading a different engine frame's camera than the
        // geometry essentially always -- which is why a constant 1 appeared to
        // work, and why the handful of frames it did not are unfixable by any
        // constant. Ring, option and delay cache all deleted 2026-07-30.
        //
        // Still cached, for the no-advance branch below: the pose we actually
        // consumed, so a present with no new world render re-feeds exactly
        // what the advance branch last used.
        float selW2v[16];
        float selV2p[16];
        for (int i = 0; i < 16; ++i) {
          selW2v[i] = engineW2v[i];
          selV2p[i] = engineV2p[i];
          m_engineCamLastConsumedW2v[i] = engineW2v[i];
          m_engineCamLastConsumedV2p[i] = engineV2p[i];
        }
        m_engineCamLastConsumedValid = true;

        // Row-major engine â†’ column-major dxvk transpose. Built via the
        // 16-arg Matrix4 constructor which stores its args sequentially
        // into data[0..3]: data[c] = (arg4c, arg4c+1, arg4c+2, arg4c+3).
        // For col-major we want data[c] = column c of the math matrix =
        // (math[0][c], math[1][c], math[2][c], math[3][c]) =
        // (engineRowMaj[0*4+c], engineRowMaj[1*4+c], engineRowMaj[2*4+c],
        //  engineRowMaj[3*4+c]).
        // NV-DXVK: RH->LH convert of Main was TESTED and reverted â€” it is
        // image-preserving for the world and cancels in the viewmodel pipeline
        // (screen = vmProj*scale*v), so it had no visible effect. Plain
        // transpose restored.
        // [zigzag fix B] Feed Main the DELAYED capture (selW2v/selV2p), not the
        // live one, so its pose matches the geometry of the same engine frame.
        const Matrix4 w2v(
          selW2v[0],  selW2v[4],  selW2v[8],  selW2v[12],
          selW2v[1],  selW2v[5],  selW2v[9],  selW2v[13],
          selW2v[2],  selW2v[6],  selW2v[10], selW2v[14],
          selW2v[3],  selW2v[7],  selW2v[11], selW2v[15]);
        const Matrix4 v2p(
          selV2p[0],  selV2p[4],  selV2p[8],  selV2p[12],
          selV2p[1],  selV2p[5],  selV2p[9],  selV2p[13],
          selV2p[2],  selV2p[6],  selV2p[10], selV2p[14],
          selV2p[3],  selV2p[7],  selV2p[11], selV2p[15]);


        m_context->EmitCs([w2v, v2p](DxvkContext* ctx) {
          RtxContext* rtx = static_cast<RtxContext*>(ctx);
          auto& camMgr = rtx->getCommonObjects()->getSceneManager().getCameraManager();
          camMgr.processExternalCamera(CameraType::Main, w2v, v2p);
          // Mark Main as classifier-set so downstream gates (e.g. the
          // FoV-based ViewModel inference at rtx_camera_manager.cpp:308,
          // and d3d11_rtx's TLAS-coherence filter at line ~11885) trust
          // Main's pose. Without this they treat Main as safety-net /
          // stale and ignore it. We use the CS-thread's current frame id
          // so isMainSetByClassifier matches Main's actual update frame.
          camMgr.noteMainSetByClassifier(rtx->getDevice()->getCurrentFrameId());
        });

        // Tell camera_manager the engine-hook path is alive. Done OUTSIDE
        // the EmitCs lambda so the per-draw suppression gate observes
        // the flip on the same frame the matrix is actually forwarded,
        // not whatever frame the CS thread happens to drain the lambda
        // on. We use a counter rather than a bool so it's visibly
        // increasing in any future log dump.
        dxvk::tf2::g_engineHookCaptureCount.fetch_add(1, std::memory_order_relaxed);

        // NV-DXVK [EngineCam-Skybox] consumer: parallel to the main consumer
        // above. The trampoline writes g_engineSky{W2v,V2p,Frame} when it
        // sees the r8 == 0x13 skybox sub-view pattern. We log first 64
        // captures with recovered camera origin so the user can compare
        // against the [EngineCam] main captures to confirm the trampoline
        // sees both passes and the matrices are sensible.
        //
        // We DO NOT currently feed Remix's CameraType::Sky here â€” the
        // existing sky path (rasterized skybox via SkyMode::Hybrid, plus
        // Hillaire atmosphere) drives sky rendering, and naively forwarding
        // the engine matrix could cause that path to render twice or wrong.
        // This is diagnostic-only until we decide what to do with the
        // sky-tagged-vs-TLAS-geometry question.
        const uint32_t curEngineSkyFrame = g_engineSkyFrame;
        if (curEngineSkyFrame != m_lastConsumedEngineSkyFrame && curEngineSkyFrame != 0) {
          float engineSkyW2v[16];
          float engineSkyV2p[16];
          for (int i = 0; i < 16; ++i) {
            engineSkyW2v[i] = g_engineSkyW2v[i];
            engineSkyV2p[i] = g_engineSkyV2p[i];
          }

          // Always decompose both origins so the scale-derivation path
          // below has consistent inputs every frame, not just the first
          // 64 (which were the original log-limit).
          const float stx = engineSkyW2v[3];
          const float sty = engineSkyW2v[7];
          const float stz = engineSkyW2v[11];
          const float scx = -(engineSkyW2v[0]*stx + engineSkyW2v[4]*sty + engineSkyW2v[8]*stz);
          const float scy = -(engineSkyW2v[1]*stx + engineSkyW2v[5]*sty + engineSkyW2v[9]*stz);
          const float scz = -(engineSkyW2v[2]*stx + engineSkyW2v[6]*sty + engineSkyW2v[10]*stz);
          const float mtx = engineW2v[3];
          const float mty = engineW2v[7];
          const float mtz = engineW2v[11];
          const float mcx = -(engineW2v[0]*mtx + engineW2v[4]*mty + engineW2v[8]*mtz);
          const float mcy = -(engineW2v[1]*mtx + engineW2v[5]*mty + engineW2v[9]*mtz);
          const float mcz = -(engineW2v[2]*mtx + engineW2v[6]*mty + engineW2v[10]*mtz);

          // Publish both origins so SetSkyCategoryFromCb2 (running per
          // draw on subsequent frames) can compare cb2.origin against
          // the live engine-captured sky-cam origin and force-tag
          // matches as Sky â€” bypassing the w2v-based mainGuard that
          // otherwise rejects sub-view draws (their w2v IS main's view
          // matrix with a Source-engine 3D-skybox translation offset).
          // Write origins BEFORE the valid bit so any reader seeing
          // valid=1 reads consistent (last frame's) origin data. Race
          // tolerance: torn reads of the float triplet are acceptable
          // for a per-frame diagnostic / classifier hint â€” values
          // change by at most ~10u/frame and the threshold check below
          // uses a tolerance much larger than that.
          g_engineSkyCamOrigin[0]  = scx;
          g_engineSkyCamOrigin[1]  = scy;
          g_engineSkyCamOrigin[2]  = scz;
          g_engineMainCamOrigin[0] = mcx;
          g_engineMainCamOrigin[1] = mcy;
          g_engineMainCamOrigin[2] = mcz;
          g_engineSkyCamOriginValid = 1u;

          // NV-DXVK [SkyReproject scale derivation]: the Source 3D-skybox
          // scale factor for this map = Î”(mainOrigin) / Î”(skyOrigin) over
          // consecutive frames. Derivation rationale: Source's sky_camera
          // view position is computed each frame as
          //   skyViewOrigin = skyCamAnchor + mainOrigin / scale
          // where skyCamAnchor is the fixed sky_camera entity position in
          // sub-view world. The anchor cancels out under inter-frame
          // subtraction, leaving a clean ratio. For TF2 intro this is
          // ~1000 (not the 16 that more common Source maps use, and not
          // the 16 that the rtx_sky.h reprojection path assumed by
          // default â€” which is why the prior session's reproject ended
          // up with clouds occluding the viewmodel at ~80u from camera
          // instead of ~5000u).
          //
          // Why X/Y are read separately (and Y is preferred): the player
          // is moving in Y in the intro scene, so Î”(mainOrigin.y) is
          // ~10u/frame while Î”(mainOrigin.x) is essentially zero. A
          // ratio of two near-zero deltas is dominated by floating-point
          // noise. We pick whichever axis has the larger Î”(main) for
          // this frame.
          //
          // Hold-last: when player is stationary (all Î” < threshold),
          // re-use the previous derived scale. Prevents the value from
          // collapsing to garbage during a pause-screen / cutscene.
          {
            thread_local bool   sHavePrev      = false;
            thread_local float  sPrevMcx       = 0.f;
            thread_local float  sPrevMcy       = 0.f;
            thread_local float  sPrevScx       = 0.f;
            thread_local float  sPrevScy       = 0.f;
            thread_local bool   sHaveSmoothed  = false;
            thread_local float  sSmoothedScale = 0.f;

            // NOTE: everything from here to the near-plane block below now
            // describes the FALLBACK derivation, kept for maps where the
            // sky_camera does track the player. The primary source is the
            // projection near-plane ratio â€” see the block just above rawScale.
            //
            // Source 3D-skybox relationship:
            //   skyViewOrigin = skyCamAnchor + mainOrigin / scale
            // For TF2 intro, skyCamAnchor.y â‰ˆ 0 (sky_camera entity is at
            // y=0 in sub-view world), so we can derive scale directly as
            //   scale â‰ˆ mainOrigin.y / skyOrigin.y
            // This INSTANTANEOUS ratio is much more stable than the
            // motion-based Î”main/Î”sky ratio used previously â€” that one
            // amplifies single-frame float noise into 0.5-unit scale
            // jitter, which combined with skyCam.z â‰ˆ -15606 produces
            // ~5500 unit jumps in t_reproject.z per frame and overwhelms
            // Remix's 300u instance-dedup threshold (â†’ phantom mountains
            // frozen at previous-frame reprojected positions).
            //
            // Y axis is preferred over X because the player has large
            // |Y| (~12000u) versus small |X| (~25u). The ratio at Y is
            // 1000.0 Â± 0.001 (effectively noise-free); at X it's
            // dominated by the constant skyCamAnchor.x = -0.026 offset
            // and becomes useless.
            //
            // Final smoothing: EMA over ~20 frames (Î±=0.05) kills the
            // last residue of per-frame noise. Snap-init on first valid
            // raw value so we don't ramp from the default 16 over many
            // frames at startup.
            // NV-DXVK [near-plane scale, 2026-07-29]: PRIMARY source is now
            // the ratio of the two engine-captured projection near planes,
            // not the camera-origin ratio below.
            //
            // Source scales the 3D-skybox projection's near/far planes by
            // 1/sky3d_scale so depth precision matches the shrunken sub-view
            // geometry, so the factor is sitting in the projection matrices
            // verbatim:
            //   mainProjNear = -7      (engineV2p[11])
            //   skyProjNear  = -0.007  (engineSkyV2p[11])   â†’ scale = 1000
            // The block below already predicted exactly this ("skyProjNear
            // should be â‰ˆ -0.007 (1000x smaller than main's -7)") but derived
            // the number a different way.
            //
            // WHY THE ORIGIN RATIO FAILS HERE. It assumes skyCamAnchor.y â‰ˆ 0
            // so that scale â‰ˆ mainOrigin.y / skyOrigin.y. On this level the
            // sky_camera sits at a fixed authored position and does NOT track
            // the player: skyOrigin is byte-identical (-13099.5,-13019.2,
            // -11392.2) across all 297 captured frames. That gives
            //   mcy/scy = -3237.77 / -13019.2 = 0.249
            // which the `rawScale >= 2.0f` guard rejects, and the motion
            // fallback needs |Î”skycam.y| >= 0.001 while Î” is exactly 0. Both
            // paths therefore yield nothing, [SkyReprojectLock] never fires,
            // and skyReprojectScale stays at whatever rtx.conf last saved â€”
            // 1, i.e. no scaling at all.
            //
            // The near-plane ratio has none of those dependencies: it needs
            // no camera motion, no anchor assumption, and is available on the
            // very first frame both projections are captured.
            float rawScale = 0.f;
            {
              const float mainNear = engineV2p[11];
              const float skyNear  = engineSkyV2p[11];
              if (std::isfinite(mainNear) && std::isfinite(skyNear)
                  && std::abs(skyNear) > 1e-9f) {
                const float nearRatio = mainNear / skyNear;
                // Same sanity window the consumer below applies, checked here
                // so a garbage projection falls through to the origin paths
                // rather than poisoning the EMA.
                if (std::isfinite(nearRatio) && nearRatio >= 2.0f && nearRatio <= 100000.0f) {
                  rawScale = nearRatio;
                }
              }
            }
            // Origin-derived fallbacks, reached only when the near-plane
            // ratio produced nothing usable.
            if (rawScale == 0.f) {
              if (std::abs(scy) > 1.0f && std::isfinite(scy) && std::isfinite(mcy)) {
                rawScale = mcy / scy;
              } else if (sHavePrev) {
                // Motion ratio, if the direct origin ratio is unusable
                // (player crossing through the Y=0 region).
                const float dmy = mcy - sPrevMcy;
                const float dsy = scy - sPrevScy;
                if (std::abs(dsy) >= 0.001f && std::abs(dmy) >= 0.1f) {
                  rawScale = dmy / dsy;
                }
              }
            }

            if (std::isfinite(rawScale) && rawScale >= 2.0f && rawScale <= 100000.0f) {
              // NV-DXVK [Scale lock]: once EMA has converged (raw stays
              // within Îµ of smoothed for N consecutive samples), freeze
              // the value. Source's sky3d_scale is a per-map constant
              // (1000 for TF2 intro), so further EMA mixing only adds
              // float noise that breaks dedup. Observed in log: after
              // ~12 frames of stable scale, a slightly-off raw sample
              // shifted smoothed scale by ~0.3, which fanned out per-
              // prop deltas of thousands of units and broke dedup for
              // all 48 instances simultaneously.
              thread_local uint32_t sScaleStableCount = 0;
              thread_local bool     sScaleLocked     = false;
              constexpr float       kScaleLockEps    = 0.5f;
              constexpr uint32_t    kScaleLockFrames = 16;
              const bool scaleHolds = staysLocked(sScaleLocked, sScaleStableCount,
                std::abs(rawScale - sSmoothedScale) < 0.01f * sSmoothedScale, kScaleLockFrames);
              sHaveSmoothed = sHaveSmoothed && (scaleHolds || !sScaleLocked);
              sScaleLocked  = scaleHolds;

              if (!sScaleLocked) {
                if (!sHaveSmoothed) {
                  // Snap-init: don't ramp from 16 (the default for
                  // RtxOptions::skyReprojectScale).
                  sSmoothedScale = rawScale;
                  sHaveSmoothed = true;
                } else {
                  constexpr float kAlpha = 0.05f;
                  sSmoothedScale = kAlpha * rawScale + (1.0f - kAlpha) * sSmoothedScale;
                }
                if (std::abs(rawScale - sSmoothedScale) < kScaleLockEps) {
                  sScaleStableCount += 1;
                  if (sScaleStableCount >= kScaleLockFrames) {
                    sScaleLocked = true;
                    Logger::info(str::format(
                      "[SkyReprojectLock] scale locked at ", sSmoothedScale,
                      " after ", kScaleLockFrames, " stable samples"));
                  }
                } else {
                  sScaleStableCount = 0;
                }
                // Push smoothed scale into RtxOptions so SetSkyCategoryFromCb2
                // reads a temporally-stable value when building T_reproject.
                RtxOptions::skyReprojectScaleObject().setDeferred(sSmoothedScale);
              }
              // After lock, sSmoothedScale stays at its converged value
              // and no further setDeferred calls are needed (the prior
              // value persists in RtxOptions).

              // NV-DXVK [skyMainAnchor derivation]: with a valid scale,
              // compute the constant offset between skyCam and mainCam/scale.
              // Both (scx,scy,scz) and (mcx,mcy,mcz) come from the SAME
              // captured w2v pair this frame, so the relationship is
              // coherent (no cross-frame staleness mixed in here). EMA-
              // smooth, then LOCK once converged for the same reason as
              // scale â€” sky_camera entity position is a per-map constant.
              const float rawAnchorX = scx - mcx / sSmoothedScale;
              const float rawAnchorY = scy - mcy / sSmoothedScale;
              const float rawAnchorZ = scz - mcz / sSmoothedScale;
              if (std::isfinite(rawAnchorX) && std::isfinite(rawAnchorY) && std::isfinite(rawAnchorZ)) {
                thread_local bool     sHaveAnchor       = false;
                thread_local float    sSmoothedAx       = 0.f;
                thread_local float    sSmoothedAy       = 0.f;
                thread_local float    sSmoothedAz       = 0.f;
                thread_local uint32_t sAnchorStableCount = 0;
                thread_local bool     sAnchorLocked     = false;
                constexpr float       kAnchorLockEps    = 0.05f;
                constexpr uint32_t    kAnchorLockFrames = 16;
                // One sky unit is far above the capture's noise and far below the distance between two maps' skies.
                const bool anchorHolds = staysLocked(sAnchorLocked, sAnchorStableCount,
                  std::abs(rawAnchorX - sSmoothedAx) < 1.0f && std::abs(rawAnchorY - sSmoothedAy) < 1.0f && std::abs(rawAnchorZ - sSmoothedAz) < 1.0f,
                  kAnchorLockFrames);
                sHaveAnchor   = sHaveAnchor && (anchorHolds || !sAnchorLocked);
                sAnchorLocked = anchorHolds;

                if (!sAnchorLocked) {
                  if (!sHaveAnchor) {
                    sSmoothedAx = rawAnchorX;
                    sSmoothedAy = rawAnchorY;
                    sSmoothedAz = rawAnchorZ;
                    sHaveAnchor = true;
                  } else {
                    constexpr float kAnchorAlpha = 0.1f;
                    sSmoothedAx = kAnchorAlpha * rawAnchorX + (1.0f - kAnchorAlpha) * sSmoothedAx;
                    sSmoothedAy = kAnchorAlpha * rawAnchorY + (1.0f - kAnchorAlpha) * sSmoothedAy;
                    sSmoothedAz = kAnchorAlpha * rawAnchorZ + (1.0f - kAnchorAlpha) * sSmoothedAz;
                  }
                  const bool stableX = std::abs(rawAnchorX - sSmoothedAx) < kAnchorLockEps;
                  const bool stableY = std::abs(rawAnchorY - sSmoothedAy) < kAnchorLockEps;
                  const bool stableZ = std::abs(rawAnchorZ - sSmoothedAz) < kAnchorLockEps;
                  if (stableX && stableY && stableZ) {
                    sAnchorStableCount += 1;
                    if (sAnchorStableCount >= kAnchorLockFrames) {
                      sAnchorLocked = true;
                      Logger::info(str::format(
                        "[SkyReprojectLock] anchor locked at (",
                        sSmoothedAx, ",", sSmoothedAy, ",", sSmoothedAz,
                        ") after ", kAnchorLockFrames, " stable samples"));
                    }
                  } else {
                    sAnchorStableCount = 0;
                  }
                  g_engineSkyMainAnchor[0] = sSmoothedAx;
                  g_engineSkyMainAnchor[1] = sSmoothedAy;
                  g_engineSkyMainAnchor[2] = sSmoothedAz;
                  g_engineSkyMainAnchorValid = 1u;
                }
                // After lock, anchor globals stay at converged value.
              }
            }
            sPrevMcx = mcx; sPrevMcy = mcy;
            sPrevScx = scx; sPrevScy = scy;
            sHavePrev = true;
          }

          static std::atomic<uint32_t> sSkyLogN{0};
          const uint32_t skyN = sSkyLogN.fetch_add(1, std::memory_order_relaxed);
          if (skyN < 64) {
            // Distance to current main camera so it's obvious in the log
            // that the skybox view is at a SEPARATE origin (not just main
            // with a different matrix). For TF2 intro: skybox at
            // ~(-0.026,-15.19,-15605.8), main at ~(-25.6,-15189.3,10240.4),
            // separation ~30000u.
            const float dx = scx - mcx, dy = scy - mcy, dz = scz - mcz;
            const float skyMainSeparation = std::sqrt(dx*dx + dy*dy + dz*dz);

            Logger::info(str::format(
              "[EngineSky] n=", skyN,
              " skyFrame=", curEngineSkyFrame,
              " mainFrame=", curEngineFrame,
              " skyOrigin=(", scx, ",", scy, ",", scz, ")",
              " mainOrigin=(", mcx, ",", mcy, ",", mcz, ")",
              " separation=", skyMainSeparation,
              " skyProjSx=", engineSkyV2p[0],
              " skyProjSy=", engineSkyV2p[5],
              " skyProjNear=", engineSkyV2p[11],
              " mainProjNear=", engineV2p[11],
              " reprojScale=", RtxOptions::skyReprojectScale()));
            // Sanity expectation in the log:
            //   skyProjNear should be â‰ˆ -0.007 (1000x smaller than main's -7)
            //   for the classic Source-engine 3D-skybox scaled near plane.
            //   reprojScale should converge to that same factor (~1000 for TF2)
            //   after the first frame where the player moves enough to make
            //   the Î”(origin) ratio meaningful.
          }

          dxvk::tf2::g_engineSkyHookCaptureCount.fetch_add(1, std::memory_order_relaxed);
          m_lastConsumedEngineSkyFrame = curEngineSkyFrame;
        }

        // NV-DXVK [EngineCam-Fanout]: also publish the engine-derived camera
        // origin into the fanout-cached origin used by BSP fan-out and the
        // various "last-resort fallback" paths in OnDraw*. Without this,
        // m_lastFanoutCamOrigin stays at (0,0,0) because the cb2 RDEF
        // scanner in OnDraw* only finds the SKYBOX cb2 in TF2's intro
        // (origin at -0.026,-15.19,-15605.8) which [FanoutRejectNearAxis]
        // correctly rejects on 2-of-3-axes-near-zero grounds. Engine-hook
        // gives us the real main camera origin every frame â€” strictly
        // higher quality than the cb2 RDEF scan â€” so publish it here.
        //
        // Origin is computed the same way as the [EngineCam] log above:
        // c = -R^T Â· t where R is the 3x3 rotation of worldToView (in
        // row-major: engine_w2v[0..2,4..6,8..10]) and t is the translation
        // column (engine_w2v[3,7,11]).
        //
        // We write on the d3d11 thread (same thread as the cb2 RDEF
        // scanner that also writes m_lastFanoutCamOrigin in OnDraw*), so
        // no synchronization is needed.
        {
          const float tx = engineW2v[3];
          const float ty = engineW2v[7];
          const float tz = engineW2v[11];
          const float cx = -(engineW2v[0]*tx + engineW2v[4]*ty + engineW2v[8]*tz);
          const float cy = -(engineW2v[1]*tx + engineW2v[5]*ty + engineW2v[9]*tz);
          const float cz = -(engineW2v[2]*tx + engineW2v[6]*ty + engineW2v[10]*tz);
          m_lastFanoutCamOrigin = Vector3(cx, cy, cz);
          m_hasFanoutCamOrigin  = true;
        }

        m_lastConsumedEngineMainFrame = curEngineFrame;
      } else if (keepEngineCamera(m_engineCamLastConsumedValid)) {
        // NV-DXVK [EngineCam-NoAdvance]: the engine produced no new world
        // draw since our last consume (the [EngineCamFrame] trace shows
        // engAdvanced=0 here), yet Remix still presented this frame. The
        // engine's world-render counter and Remix's present counter are NOT
        // 1:1 â€” engFrame can advance by 0 or 2 between presents â€” so this is
        // routine, not an error. The correct camera for a present with no new
        // world render is the PREVIOUS one: nothing in the world moved.
        //
        // The old code did nothing on these frames, so Main's
        // m_frameLastTouched fell one frame behind, isValid() returned false,
        // and rtx_context's zero-tolerance invalid-scene path
        // (sceneKeepAliveFrames defaults to 0) called SceneManager::clear()
        // mid-gameplay â€” destroying all BLAS instances + SpatialMaps. The
        // transient garbage during the rebuild is the flickering triangles /
        // black boxes. Re-feed the cached engine matrices so Main is stamped
        // valid for this frame and the clear never fires. Reusing an
        // identical matrix is safe: processExternalCamera already receives a
        // near-identical matrix every frame when the player stands still.
        //
        // [CamGeoLatch] Re-feed the pose the advance branch last CONSUMED (not
        // the live g_engineMainW2v), so a no-advance present keeps Main exactly
        // where the advance branch put it â€” no phase jump between advance and
        // no-advance frames. Falls back to live only before the first advance
        // has ever run.
        float engineW2v[16];
        float engineV2p[16];
        if (m_engineCamLastConsumedValid) {
          for (int i = 0; i < 16; ++i) {
            engineW2v[i] = m_engineCamLastConsumedW2v[i];
            engineV2p[i] = m_engineCamLastConsumedV2p[i];
          }
        } else {
          for (int i = 0; i < 16; ++i) {
            engineW2v[i] = g_engineMainW2v[i];
            engineV2p[i] = g_engineMainV2p[i];
          }
        }
        // (RH->LH convert tested & reverted â€” see primary consumer note above.)
        const Matrix4 w2v(
          engineW2v[0],  engineW2v[4],  engineW2v[8],  engineW2v[12],
          engineW2v[1],  engineW2v[5],  engineW2v[9],  engineW2v[13],
          engineW2v[2],  engineW2v[6],  engineW2v[10], engineW2v[14],
          engineW2v[3],  engineW2v[7],  engineW2v[11], engineW2v[15]);
        const Matrix4 v2p(
          engineV2p[0],  engineV2p[4],  engineV2p[8],  engineV2p[12],
          engineV2p[1],  engineV2p[5],  engineV2p[9],  engineV2p[13],
          engineV2p[2],  engineV2p[6],  engineV2p[10], engineV2p[14],
          engineV2p[3],  engineV2p[7],  engineV2p[11], engineV2p[15]);
        m_context->EmitCs([w2v, v2p](DxvkContext* ctx) {
          RtxContext* rtx = static_cast<RtxContext*>(ctx);
          auto& camMgr = rtx->getCommonObjects()->getSceneManager().getCameraManager();
          camMgr.processExternalCamera(CameraType::Main, w2v, v2p);
          camMgr.noteMainSetByClassifier(rtx->getDevice()->getCurrentFrameId());
        });
      }
    }

    const uint32_t raw = m_rawDrawCount;
    {
      {
        // NV-DXVK [VanishDiag-A2Hook]: g_vanishDiagCapturedA2 is the
        // namespace-scope global declared near the top of this file
        // â€” readable from rtx_context.cpp's F11 scene_dump path.
        static HMODULE s_msdx11 = nullptr;
        static bool    s_inited = false;
        if (!s_inited) {
          s_inited = true;
          s_msdx11 = GetModuleHandleA("materialsystem_dx11.dll");
          if (s_msdx11 != nullptr) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(s_msdx11);
            Logger::warn(str::format(
              "[TF2Probe] materialsystem_dx11.dll @ 0x", std::hex, base, std::dec));
            auto applyInt = [&](const char* env, uintptr_t off, const char* lbl) {
              const char* v = std::getenv(env);
              if (v == nullptr) return;
              const int32_t iv = std::atoi(v);
              *reinterpret_cast<int32_t*>(base + off) = iv;
              Logger::warn(str::format("[TF2Probe] FORCE ", lbl, " -> ", iv));
            };
            auto applyFloat = [&](const char* env, uintptr_t off, const char* lbl) {
              const char* v = std::getenv(env);
              if (v == nullptr) return;
              const float fv = std::strtof(v, nullptr);
              *reinterpret_cast<float*>(base + off) = fv;
              Logger::warn(str::format("[TF2Probe] FORCE ", lbl, " -> ", fv));
            };
            applyInt   ("RTX_TF2_STREAM_MODE",        0x1BBCBB4, "stream_mode");
            applyInt   ("RTX_TF2_STREAM_BIAS",        0x1BBCBB8, "stream_bias");
            applyFloat ("RTX_TF2_STREAM_BUCKET_BIAS", 0x1BBCBBC, "stream_bsp_bucket_bias");
            applyFloat ("RTX_TF2_STREAM_DIST_SCALE",  0x1BBCBC0, "stream_bsp_dist_scale");
          } else {
            Logger::warn("[TF2Probe] materialsystem_dx11.dll NOT FOUND");
          }
        }

        // NV-DXVK [VanishDiag-EnginePatch]: patch the per-frame world-mesh
        // batch vertex budget in engine.dll. IDA on Titanfall2's engine.dll
        // shows BuildWorldMeshBatches (sub_1800B6FB0) has a hardcoded cap:
        //   1800B70FF: cmp eax, 300000h        ; 3,145,728 vertices/call
        //   1800B7104: ja  cleanup             ; bail when accumulated > cap
        // v4 (the accumulated count) persists across calls via a static.
        // At low frame rates the engine doesn't re-invoke this job often
        // enough to drain the visibility bitmask before R_DrawWorldMeshes
        // runs â€” surfaces beyond the 3.1M-vert budget never make it into
        // the mesh batches and silently vanish. Symptom: per-VS-hash
        // entire-family drops in [VanishDiag] (e.g. VS=0x28f7ff base=13
        // cur=0). Patching the immediate to 0x7FFFFFFF removes the cap.
        //
        // Bytes at 0x1800B70FF: 3D 00 00 30 00 = cmp eax, 0x00300000
        // The 4-byte immediate starts at 0x1800B7100 (engine.dll RVA 0xB7100).
        {
          static HMODULE s_engine = nullptr;
          static bool    s_enginePatched = false;
          if (!tf2patches::kPatchActive<tf2patches::kPatchVertexBudget>)
            s_enginePatched = true;
          if (!s_enginePatched) {
            s_engine = GetModuleHandleA("engine.dll");
            if (s_engine != nullptr) {
              const uintptr_t patchAddr =
                EngineSymbols::resolve(tf2sym::kVertexBudgetCap);
              // Verify we're patching the expected immediate before writing.
              const uint32_t observed = patchAddr != 0
                ? *reinterpret_cast<const uint32_t*>(patchAddr) : 0u;
              if (patchAddr != 0 && observed == 0x00300000u) {
                DWORD oldProtect = 0;
                if (VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 4,
                                   PAGE_EXECUTE_READWRITE, &oldProtect)) {
                  *reinterpret_cast<uint32_t*>(patchAddr) = 0x7FFFFFFFu;
                  DWORD tmp = 0;
                  VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 4,
                                 oldProtect, &tmp);
                  FlushInstructionCache(GetCurrentProcess(),
                                        reinterpret_cast<LPVOID>(patchAddr), 4);
                  s_enginePatched = true;
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll â€” PATCHED BuildWorldMeshBatches "
                    "vertex budget 0x00300000 -> 0x7FFFFFFF at 0x",
                    std::hex, patchAddr, std::dec));
                } else {
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll: VirtualProtect FAILED at 0x",
                    std::hex, patchAddr, std::dec));
                  s_enginePatched = true;  // don't keep retrying
                }
              } else {
                Logger::warn(str::format(
                  "[TF2Probe] engine.dll: unexpected bytes at 0x",
                  std::hex, patchAddr, " â€” observed 0x", observed,
                  " (expected 0x00300000), aborting patch", std::dec));
                s_enginePatched = true;  // don't retry on wrong bytes
              }
            }
            // If engine.dll not loaded yet, retry next frame.
          }
        }

        // NV-DXVK [VanishDiag-EntityGate]: patch the per-frame visibility
        // entity-mask gate in engine.dll. x64dbg HW-write trace on the
        // bucket-bitmask traced back to engine's per-frame "active VIS
        // entity mask" at runtime addr [g+0]; bits in that mask are SET
        // by entity-registration code at engine RVA 0x730DA, but ONLY
        // when a flag at [global+0x5C] is non-zero:
        //
        //   eng+0x730D6   cmp [rcx+0x5C], r14d   ; r14 = 0
        //   eng+0x730DA   jz  +0xF               ; â† 74 0F: skip OR if gate==0
        //   eng+0x730DC   mov ecx, esi
        //   eng+0x730DE   mov eax, 0x01
        //   eng+0x730E3   shl eax, cl
        //   eng+0x730E5   or  [active_mask], eax ; SET entity's bit
        //
        // When the engine registers an entity while the gate is 0, that
        // entity's bit is never OR'd into the active mask â†’ the per-frame
        // visibility loop never iterates that entity â†’ its visible
        // buckets are never marked â†’ R_DrawWorldMeshes silently skips
        // every surface that entity covers â†’ user-visible "floor
        // disappears". Different player positions hit different gate
        // states, hence the position-dependent vanish.
        //
        // Patch: replace the JZ (74 0F) at engine RVA 0x730DA with two
        // NOPs (90 90). Every entity registration now sets its bit
        // unconditionally â€” matches the user's "if it would contribute,
        // we don't cull it" criterion exactly.
        {
          static bool s_entityGatePatched = false;
          if (!tf2patches::kPatchActive<tf2patches::kPatchEntityMaskGate>)
            s_entityGatePatched = true;
          if (!s_entityGatePatched) {
            HMODULE eng = GetModuleHandleA("engine.dll");
            if (eng != nullptr) {
              const uintptr_t patchAddr =
                EngineSymbols::resolve(tf2sym::kEntityMaskGate);
              const uint16_t observed = patchAddr != 0
                ? *reinterpret_cast<const uint16_t*>(patchAddr) : 0u;
              if (patchAddr != 0 && observed == 0x0F74u) {  // bytes 74 0F = jz +0xF
                DWORD oldProtect = 0;
                if (VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 2,
                                   PAGE_EXECUTE_READWRITE, &oldProtect)) {
                  *reinterpret_cast<uint16_t*>(patchAddr) = 0x9090u;  // nop nop
                  DWORD tmp = 0;
                  VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 2,
                                 oldProtect, &tmp);
                  FlushInstructionCache(GetCurrentProcess(),
                                        reinterpret_cast<LPVOID>(patchAddr), 2);
                  s_entityGatePatched = true;
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll: PATCHED entity-mask gate JZ "
                    "(74 0F -> 90 90) at 0x", std::hex, patchAddr, std::dec,
                    " â€” entity bits now set unconditionally; surfaces no "
                    "longer vanish from gate-induced cull"));
                } else {
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll: VirtualProtect FAILED for "
                    "entity-gate patch at 0x", std::hex, patchAddr, std::dec));
                  s_entityGatePatched = true;
                }
              } else {
                Logger::warn(str::format(
                  "[TF2Probe] engine.dll: unexpected entity-gate bytes "
                  "at 0x", std::hex, patchAddr, " â€” observed 0x", observed,
                  " (expected 0x0F74), aborting patch", std::dec));
                s_entityGatePatched = true;
              }
            }
            // engine.dll not loaded yet â†’ retry next frame.
          }
        }

        // NV-DXVK [VanishDiag-DispatchEntryE-Force0]: STATIC PATCH that
        // replaces the dispatcher's read of entry[+0xE] with `xor esi,esi`
        // (force E = 0). Eliminates the floor-vanish bug at zero runtime
        // cost.
        //
        // Discovered via IDA decompile of sub_1801B31E0 + observed v12
        // dispatch-hook fix:
        //   v14 = entry[+0xD] & (v11 ^ entry[+0xE])
        //   if (v14 == 0) skip entry
        //   Two passes with v11 = -1 (pass 1) and v11 = 0 (pass 2). Pass 1
        //   processes "kept and not in fade band". Pass 2 processes "kept
        //   and in fade band".
        //
        // Bug: entry[+0xE] is occasionally read with stale "all bits set"
        // state (race vs. sub_1801B2200 producer thread). With stale E:
        //   pass 1: D & ~E = D & ~D = 0 â†’ SKIP (bug â€” floor missing)
        //   pass 2: D & E  = D & D  = D â†’ process (but pass 2 is fade-blend
        //                                        only, doesn't cover the
        //                                        full-quality draws lost in
        //                                        pass 1)
        //
        // Forcing E = 0 makes:
        //   pass 1: D & ~0 = D â†’ process (skip only when D == 0, the
        //                                  legitimate "no parts enabled" case)
        //   pass 2: D & 0  = 0 â†’ ALWAYS SKIP â†’ no fade-blend rendering
        //
        // Side effect: distant props that should fade-blend now pop in
        // hard at the cull radius. Cosmetic; not user-reported as an
        // issue, and a small price for permanent geo correctness.
        //
        // Patch: 5 bytes at engine RVA 0x1B32DF.
        //   was: 41 0F B6 76 0E   (movzx esi, byte ptr [r14+0xE])
        //   new: 33 F6 90 90 90   (xor esi, esi  +  3 nops)
        {
          static bool s_dispatchEntryEForcePatched = false;
          if (!tf2patches::kPatchActive<tf2patches::kPatchDispatchEntryE>)
            s_dispatchEntryEForcePatched = true;
          if (!s_dispatchEntryEForcePatched) {
            HMODULE eng = GetModuleHandleA("engine.dll");
            if (eng != nullptr) {
              const uintptr_t patchAddr =
                EngineSymbols::resolve(tf2sym::kDispatchEntryE);
              const uint8_t* p = reinterpret_cast<const uint8_t*>(patchAddr);
              if (patchAddr != 0 &&
                  p[0] == 0x41 && p[1] == 0x0F && p[2] == 0xB6 &&
                  p[3] == 0x76 && p[4] == 0x0E) {
                DWORD oldProtect = 0;
                if (VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 5,
                                   PAGE_EXECUTE_READWRITE, &oldProtect)) {
                  uint8_t* tp = reinterpret_cast<uint8_t*>(patchAddr);
                  tp[0] = 0x33; tp[1] = 0xF6;        // xor esi, esi
                  tp[2] = 0x90; tp[3] = 0x90; tp[4] = 0x90;  // nop * 3
                  DWORD tmp = 0;
                  VirtualProtect(reinterpret_cast<LPVOID>(patchAddr), 5,
                                 oldProtect, &tmp);
                  FlushInstructionCache(GetCurrentProcess(),
                                        reinterpret_cast<LPVOID>(patchAddr), 5);
                  s_dispatchEntryEForcePatched = true;
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll: PATCHED dispatcher entry[+0xE] "
                    "read (movzx â†’ xor esi,esi + nops) at 0x",
                    std::hex, patchAddr, std::dec,
                    " â€” pass1 always processes when D != 0; pass2 is no-op; "
                    "floor stays drawn through stale-E races; ZERO per-call cost"));
                } else {
                  Logger::warn(str::format(
                    "[TF2Probe] engine.dll: VirtualProtect FAILED for "
                    "dispatch-entryE-force patch at 0x", std::hex, patchAddr,
                    std::dec));
                  s_dispatchEntryEForcePatched = true;
                }
              } else {
                Logger::warn(str::format(
                  "[TF2Probe] engine.dll: unexpected dispatch-entryE bytes "
                  "at 0x", std::hex, patchAddr, " â€” observed ",
                  uint32_t(p[0]), " ", uint32_t(p[1]), " ", uint32_t(p[2]),
                  " ", uint32_t(p[3]), " ", uint32_t(p[4]),
                  " (expected 41 0F B6 76 0E), aborting patch", std::dec));
                s_dispatchEntryEForcePatched = true;
              }
            }
          }
        }

        // [VanishDiag-PropDistanceCull NOP probe REMOVED â€” crashed at startup
        //  because it bypasses safety bounds on the visible-prop output
        //  arrays and triggers a 1.0/(radiusÂ² Ã— zoomÂ² - radiusÂ²) divide-by-
        //  zero when zoom=0. Need a softer probe: log sceneScale + scale
        //  values to confirm they're wrong (Remix-bug hypothesis), then
        //  patch the SCALE input rather than the cull JA.]

        // NV-DXVK [VanishDiag-A2Hook]: install a trampoline at engine.dll
        // R_DrawWorldMeshes that captures its 'a2' parameter (rdx, the
        // per-frame world-render struct) into a Remix global so we can
        // read the bitmask `[a2+0x54088]` each frame from the diag block
        // below. The previous round of fixes assumed the cull lived in
        // the entity mask â€” runtime sampling proved that mask is 0x01 at
        // BOTH visible and vanished positions, so the differentiator is
        // somewhere else. With a2 captured we can definitively diff the
        // bucket bitmask between visible and vanished frames and trace
        // the actual cause from there.
        //
        // Hook layout:
        //   target+0..6:  48 8B C4 44 89 40 18  ; mov rax,rsp; mov [rax+18],r8d
        // We replace those 7 bytes with:
        //   E9 NN NN NN NN 90 90                ; jmp rel32 â†’ trampoline; nop nop
        // Trampoline:
        //   48 8B C4 44 89 40 18                ; original 7 bytes
        //   48 89 15 NN NN NN NN                ; mov [rip+disp32], rdx (save a2)
        //   E9 NN NN NN NN                       ; jmp rel32 back to target+7
        {
          static bool s_a2HookInstalled = false;
          // NV-DXVK [EngineCam]: install the hook if EITHER the legacy
          // VanishDiag path is requested via the master engine-patches
          // toggle, OR the new engine-hook main-camera path is requested
          // via RtxOptions::useEngineHookMainCamera. The latter is the
          // important one for routine TF2 use â€” the master toggle was
          // OFF in the shipped config, which silently disabled the
          // trampoline and caused a black screen when the per-draw
          // classifier suppression activated with no replacement source
          // for Main. Decoupling here keeps the engine-hook self-
          // contained: enabling the RtxOption is sufficient.
          const bool wantHook =
              tf2patches::kSkyHookActive
           || RtxOptions::useEngineHookMainCamera();
          if (!wantHook)
            s_a2HookInstalled = true;
          if (!s_a2HookInstalled) {
            HMODULE eng = GetModuleHandleA("engine.dll");
            // R_DrawWorldMeshes, located through the "R_DrawWorldMeshes"
            // profiling literal it uses rather than by RVA. The old 0xB7DD0
            // is +0xE0 INSIDE sub_1800B7CF0 on the shipped build, so this
            // hook never installed -- which is why Main had no camera.
            const uintptr_t target =
              EngineSymbols::resolve(tf2sym::kRDrawWorldMeshes);
            if (eng != nullptr && target != 0) {
              const uintptr_t engBase = reinterpret_cast<uintptr_t>(eng);
              (void)engBase;
              const uint8_t* tgt = reinterpret_cast<const uint8_t*>(target);
              // The resolver proves this is a function entry; this proves the
              // entry is still the 7-byte shape the trampoline relocates.
              if (tgt[0] == 0x48 && tgt[1] == 0x8B && tgt[2] == 0xC4 &&
                  tgt[3] == 0x44 && tgt[4] == 0x89 && tgt[5] == 0x40 &&
                  tgt[6] == 0x18) {
                // Allocate a 4KB executable trampoline near the target so
                // the rel32 jmps reach. Step in 64KB increments downward
                // first, then upward, until VirtualAlloc succeeds and the
                // returned address is within Â±0x7FFF0000 of target.
                uint8_t* tramp = nullptr;
                for (intptr_t step = 0x10000; step <= 0x40000000 && tramp == nullptr;
                     step += 0x10000) {
                  // Try below target.
                  void* hint = reinterpret_cast<void*>(target - step);
                  void* alloc = VirtualAlloc(hint, 4096,
                                             MEM_RESERVE | MEM_COMMIT,
                                             PAGE_EXECUTE_READWRITE);
                  if (alloc != nullptr) {
                    intptr_t d = reinterpret_cast<intptr_t>(alloc) -
                                 static_cast<intptr_t>(target);
                    if (d > -0x7FFF0000 && d < 0x7FFF0000) {
                      tramp = static_cast<uint8_t*>(alloc);
                      break;
                    }
                    VirtualFree(alloc, 0, MEM_RELEASE);
                  }
                  // Try above target.
                  hint = reinterpret_cast<void*>(target + step);
                  alloc = VirtualAlloc(hint, 4096,
                                       MEM_RESERVE | MEM_COMMIT,
                                       PAGE_EXECUTE_READWRITE);
                  if (alloc != nullptr) {
                    intptr_t d = reinterpret_cast<intptr_t>(alloc) -
                                 static_cast<intptr_t>(target);
                    if (d > -0x7FFF0000 && d < 0x7FFF0000) {
                      tramp = static_cast<uint8_t*>(alloc);
                      break;
                    }
                    VirtualFree(alloc, 0, MEM_RELEASE);
                  }
                }

                if (tramp != nullptr) {
                  uint8_t* p = tramp;

                  // Trampoline layout:
                  //   1. Save volatile regs we'll clobber.
                  //   2. Snapshot bitmask: rep movsq 8 qwords from
                  //      [rdx+0x54088] to g_vanishDiagBitmaskSnap.
                  //   3. mov [rip+disp32], rdx  â€” save a2 to our global.
                  //   4. Restore regs.
                  //   5. Run original 7 bytes from target's prolog.
                  //   6. jmp rel32 back to target+7.
                  //
                  // We clobber rax, rcx, rsi, rdi, r10, r11 + flags.
                  // r10/r11 are caller-clobber under Windows x64 ABI.
                  // rax/rcx/rsi/rdi are also caller-clobber. The
                  // function's first instruction was `mov rax, rsp`
                  // which is ABOUT to overwrite rax anyway. We
                  // push/pop everything to be safe across calls.

                  // 1. push rax, rcx, rsi, rdi, r10, r11
                  *p++ = 0x50;                         // push rax
                  *p++ = 0x51;                         // push rcx
                  *p++ = 0x56;                         // push rsi
                  *p++ = 0x57;                         // push rdi
                  *p++ = 0x41; *p++ = 0x52;            // push r10
                  *p++ = 0x41; *p++ = 0x53;            // push r11

                  // 2. OR-accumulate first 8 qwords of [rdx+0x54088]
                  //    into g_vanishDiagBitmaskSnap. Multiple calls per
                  //    frame to R_DrawWorldMeshes (main + shadow + portal
                  //    passes) â€” overwriting via rep movsq lets the last
                  //    pass's empty bitmask wipe out the main view's
                  //    bits. OR-ing accumulates all calls across the
                  //    frame; EndFrame reads then resets to 0.
                  //
                  //    Loop unrolled (8 iterations Ã— 9 bytes each = 72 bytes):
                  //      mov rax, [rdx + 0x54088 + i*8]   ; 7 bytes
                  //      or  [r11 + i*8], rax             ; 4 bytes
                  //    r11 is loaded once with the snapshot base as a 64-bit
                  //    immediate (10 bytes), so the block is 10 + 8*11 = 98
                  //    bytes and, unlike a disp32, is ASLR-independent.
                  // GATED (steps 2 & 2b): this VanishDiag bitmask/global snapshot
                  // dereferences a2 ([rdx+0x54088]); at ~74s in the dropship scene
                  // a2 is a bad pointer â†’ the trampoline faults (THE crash, IP at
                  // this capture region).
                  //
                  // CORRECTED 2026-07-30, from a live VS break on the fault:
                  // a2 is FINE. rdx was 0x4BC1D360 and the [rdx+0x54088] load
                  // COMPLETED, delivering 0 into rax. The faulting instruction
                  // is the NEXT one -- the `or [rip+disp32], rax` STORE -- at
                  // trampoline offset +0x0F. Its disp32 to a Remix-DLL global
                  // sign-wrapped: the true distance was +0x985D899A (2.38GB,
                  // over the +2GB disp32 limit), so the CPU sign-extended it to
                  // -0x67A27666 and the store went to 0x7FFB64BA89B0, which
                  // VirtualQuery confirms is MEM_FREE. Intended target
                  // 0x7FFC64BA89B0 is d3d11.dll+0x96E89B0, COMMIT/READWRITE.
                  // Now fixed by absolute addressing below, so the "bad a2"
                  // reasoning no longer applies to this gate.
                  //
                  // It's leftover floor diagnostics; the
                  // engine-main-camera capture below (steps 3+) does NOT need it,
                  // so only emit it when the diagnostic flag is on.
                  if (tf2patches::kFloorVisDiagnostics) {
                  // ABSOLUTE addressing for the destination (same reason as
                  // step 3): a RIP-relative disp32 to a Remix-DLL global
                  // silently sign-wraps when ASLR puts d3d11.dll >2GB from
                  // this trampoline, turning the store into a write to
                  // unmapped memory. r11 is pushed at the top of the
                  // trampoline, so it is free scratch here.
                  //   mov r11, imm64(&g_vanishDiagBitmaskSnap[0])   49 BB imm64
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a =
                      reinterpret_cast<uint64_t>(&g_vanishDiagBitmaskSnap[0]);
                    std::memcpy(p, &a, 8); p += 8; }
                  for (int i = 0; i < 8; ++i) {
                    // mov rax, [rdx + (0x54088 + i*8)]
                    //   48 8B 82 disp32
                    *p++ = 0x48; *p++ = 0x8B; *p++ = 0x82;
                    {
                      const int32_t off = 0x54088 + i * 8;
                      std::memcpy(p, &off, 4); p += 4;
                    }
                    // or [r11 + i*8], rax
                    //   49 09 43 disp8  (REX.W|REX.B; ModRM mod=01 reg=rax rm=r11)
                    // i*8 maxes at 56, so disp8 always suffices.
                    *p++ = 0x49; *p++ = 0x09; *p++ = 0x43;
                    *p++ = static_cast<uint8_t>(
                        i * sizeof(g_vanishDiagBitmaskSnap[0]));
                  }

                  // 2b. OR-accumulate first 8 qwords of qword_192205120
                  //     (engine.dll RVA 0x12205120) into g_vanishDiagGlobalSnap.
                  //     Both source and destination are within Â±2GB of the
                  //     trampoline page -- WRONG for the destination, and that
                  //     was the crash. Only the SOURCE (in engine.dll) is in
                  //     range by construction. The DESTINATION is a Remix-DLL
                  //     global, and ASLR can put d3d11.dll >2GB from this
                  //     trampoline, where a disp32 sign-wraps into unmapped
                  //     memory. The destination therefore uses ABSOLUTE
                  //     addressing via r11 (as step 3) and only the source
                  //     stays RIP-relative.
                  //   mov r11, imm64(&g_vanishDiagGlobalSnap[0])   49 BB imm64
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a =
                      reinterpret_cast<uint64_t>(&g_vanishDiagGlobalSnap[0]);
                    std::memcpy(p, &a, 8); p += 8; }
                  for (int i = 0; i < 8; ++i) {
                    // mov rax, [rip + disp32]   ; src = engBase + 0x12205120 + i*8
                    //   48 8B 05 disp32  (engine.dll target: always in range)
                    *p++ = 0x48; *p++ = 0x8B; *p++ = 0x05;
                    {
                      const uintptr_t srcAddr =
                        EngineSymbols::resolve(tf2sym::kBucketSourceTable)
                        + static_cast<uintptr_t>(i) * 8;
                      const int32_t disp = static_cast<int32_t>(
                        static_cast<intptr_t>(srcAddr) -
                        static_cast<intptr_t>(reinterpret_cast<uintptr_t>(p + 4)));
                      std::memcpy(p, &disp, 4); p += 4;
                    }
                    // or [r11 + i*8], rax       ; dst = &g_vanishDiagGlobalSnap[i]
                    //   49 09 43 disp8
                    *p++ = 0x49; *p++ = 0x09; *p++ = 0x43;
                    *p++ = static_cast<uint8_t>(
                        i * sizeof(g_vanishDiagGlobalSnap[0]));
                  }

                  }  // end kFloorVisDiagnostics (steps 2 & 2b bitmask/global snapshot)

                  // 3. save a2 to our global â€” ABSOLUTE addressing. RIP-relative
                  //    disp32 to a Remix-DLL global OVERFLOWS to a non-canonical
                  //    address when ASLR puts d3d11.dll >2GB from this trampoline
                  //    (THE crash: #GP / "-1" read). r11 is free (pushed at top).
                  //   mov r11, imm64(&g_vanishDiagCapturedA2)   49 BB imm64
                  //   mov [r11], rdx                            49 89 13
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a = reinterpret_cast<uint64_t>(&g_vanishDiagCapturedA2);
                    std::memcpy(p, &a, 8); p += 8; }
                  *p++ = 0x49; *p++ = 0x89; *p++ = 0x13;

                  // 3b. save a3 (flag word) to global â€” ABSOLUTE (see step 3).
                  //   mov r11, imm64(&g_vanishDiagCapturedA3)   49 BB imm64
                  //   mov [r11], r8d                            45 89 03
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a = reinterpret_cast<uint64_t>(&g_vanishDiagCapturedA3);
                    std::memcpy(p, &a, 8); p += 8; }
                  *p++ = 0x45; *p++ = 0x89; *p++ = 0x03;

                  // 3b-hist. [r8 histogram] Unconditional bucket increment.
                  //   r9d = r8d & 0xFF
                  //   ++ g_r8Histogram[r9d]
                  // Placed BEFORE both filter blocks so we count every
                  // R_DrawWorldMeshes invocation â€” main, skybox, water,
                  // depth-only, anything. Used to verify whether the
                  // skybox sub-view (r8 == 0x13) actually fires.
                  // Choice of r9: r9 is in the caller's volatile-clobber
                  // set (Win64 ABI) so we don't need to push/pop. r10/r11
                  // are also volatile but r10/r11 are already in use by
                  // the surrounding capture blocks (r10 holds a1 copy).
                  {
                    // mov r9d, r8d        ; 45 89 C1  (3 bytes)
                    *p++ = 0x45; *p++ = 0x89; *p++ = 0xC1;

                    // and r9d, 0xFF       ; 41 81 E1 FF 00 00 00  (7 bytes)
                    *p++ = 0x41; *p++ = 0x81; *p++ = 0xE1;
                    {
                      const int32_t imm = 0xFF;
                      std::memcpy(p, &imm, 4); p += 4;
                    }

                    // mov rax, imm64(&g_r8Histogram[0])  ; ABSOLUTE (48 B8 imm64, 10 bytes)
                    //   RIP-relative lea would overflow >2GB to the Remix DLL.
                    *p++ = 0x48; *p++ = 0xB8;
                    {
                      const uint64_t addr =
                        reinterpret_cast<uint64_t>(&g_r8Histogram[0]);
                      std::memcpy(p, &addr, 8); p += 8;
                    }

                    // inc dword ptr [rax + r9*4]  ; 42 FF 04 88  (4 bytes)
                    // REX byte 0x42 sets REX.X=1 for the SIB index r9.
                    // SIB byte 0x88: scale=10b (Ã—4), index=001 (low 3 bits
                    // of r9), base=000 (rax). ModR/M byte 0x04: mod=00,
                    // reg=000 (/0 for INC), r/m=100 (use SIB).
                    *p++ = 0x42; *p++ = 0xFF; *p++ = 0x04; *p++ = 0x88;
                  }

                  // 3b'. [EngineCam] Camera snapshot â€” only on the main world
                  //      pass (r8 & 0x400, the shadow-caster-gather flag).
                  //
                  //      At trampoline entry rcx still holds the original a1
                  //      (push rcx at the top doesn't modify it). rep movsd
                  //      clobbers rcx, so we COPY a1 to r10 first (r10 was
                  //      pushed at the top, restoring at the bottom is safe).
                  //
                  //      Body (45 bytes) reads:
                  //        worldToView      : 64B from [r10+0x40]  â†’ g_engineMainW2v
                  //        viewToProjection : 64B from [r10+0x140] â†’ g_engineMainV2p
                  //      Then `inc dword ptr [rip+g_engineMainFrame]` signals
                  //      fresh data to the EndFrame consumer. Order matters:
                  //      matrices first, counter last. x86 TSO guarantees no
                  //      store reordering, so EndFrame seeing the new counter
                  //      implies it can read the matching matrices.
                  //
                  //      Filter rationale (verified via x64dbg session
                  //      2026-05-16): only the main world pass has bit 0x400
                  //      set in r8. The 3D-skybox sub-view has r8 == 0x13 (no
                  //      0x400) and is correctly skipped â€” its camera matrix
                  //      is at a scaled separate origin we DON'T want driving
                  //      Remix's Main. Any future water/CSM passes likewise
                  //      won't have 0x400 and will be filtered out.
                  {
                    // mov r10, rcx         ; 49 89 CA  (3 bytes)
                    *p++ = 0x49; *p++ = 0x89; *p++ = 0xCA;

                    // test r8d, 0x400      ; 41 F7 C0 00 04 00 00  (7 bytes)
                    *p++ = 0x41; *p++ = 0xF7; *p++ = 0xC0;
                    {
                      const int32_t imm = 0x400;
                      std::memcpy(p, &imm, 4); p += 4;
                    }

                    // jz over the body. Body is now 58 bytes (was 45) because the
                    // RIP-relative leas to the Remix-DLL camera globals are replaced
                    // with absolute mov reg,imm64 (they overflow >2GB â†’ crash).
                    //   new body = 4+10+5+2+7+10+5+2+13 = 58 = 0x3A
                    *p++ = 0x74; *p++ = 0x3A;

                    // ---- begin if-true body (58 bytes, ABSOLUTE-addressed) ----

                    // lea rsi, [r10 + 0x40]   ; 49 8D 72 40  (4)
                    *p++ = 0x49; *p++ = 0x8D; *p++ = 0x72; *p++ = 0x40;

                    // mov rdi, imm64(&g_engineMainW2v)  ; 48 BF imm64  (10)
                    *p++ = 0x48; *p++ = 0xBF;
                    { const uint64_t a = reinterpret_cast<uint64_t>(&g_engineMainW2v[0]);
                      std::memcpy(p, &a, 8); p += 8; }

                    // mov ecx, 16           ; B9 10 00 00 00  (5)
                    *p++ = 0xB9;
                    { const int32_t v = 16; std::memcpy(p, &v, 4); p += 4; }

                    // rep movsd             ; F3 A5  (2)
                    *p++ = 0xF3; *p++ = 0xA5;

                    // lea rsi, [r10 + 0x140]  ; 49 8D B2 40 01 00 00  (7)
                    *p++ = 0x49; *p++ = 0x8D; *p++ = 0xB2;
                    { const int32_t off = 0x140; std::memcpy(p, &off, 4); p += 4; }

                    // mov rdi, imm64(&g_engineMainV2p)  ; 48 BF imm64  (10)
                    *p++ = 0x48; *p++ = 0xBF;
                    { const uint64_t a = reinterpret_cast<uint64_t>(&g_engineMainV2p[0]);
                      std::memcpy(p, &a, 8); p += 8; }

                    // mov ecx, 16           ; B9 10 00 00 00  (5)
                    *p++ = 0xB9;
                    { const int32_t v = 16; std::memcpy(p, &v, 4); p += 4; }

                    // rep movsd             ; F3 A5  (2)
                    *p++ = 0xF3; *p++ = 0xA5;

                    // inc dword ptr [&g_engineMainFrame] â€” ABSOLUTE  (10+3 = 13)
                    //   mov r11, imm64   ; 49 BB imm64
                    //   inc dword [r11]  ; 41 FF 03   (32-bit inc, REX.B for r11)
                    // Single-writer (this render-thread trampoline); aligned dword
                    // store is atomic for the EndFrame reader.
                    *p++ = 0x49; *p++ = 0xBB;
                    { const uint64_t a = reinterpret_cast<uint64_t>(&g_engineMainFrame);
                      std::memcpy(p, &a, 8); p += 8; }
                    *p++ = 0x41; *p++ = 0xFF; *p++ = 0x03;

                    // ---- end if-true body ----
                    // After this block: rsi, rdi, rcx are clobbered; r10 was
                    // already a pushed/saved register. All four are restored
                    // by the trampoline's final pops.
                  }

                  // GATED (3b'' skybox capture + 3c BuildWorldMeshBatches capture
                  // below): these still emit RIP-relative disp32 stores/leas to
                  // Remix-DLL globals (g_engineSky*, g_buildBatches*). When ASLR puts
                  // d3d11.dll >2GB from this trampoline the disp32 OVERFLOWS to a
                  // non-canonical address â†’ #GP reported as a "-1 read" â€” THE crash
                  // (faulting IP was the `mov [rip+disp32],rax` to g_buildBatchesPassEnds).
                  // RESOLVED 2026-07-30. The two blocks are now split by what
                  // they are actually for:
                  //   3b'' is the SKYBOX CAMERA capture, a real feature the
                  //        [EngineSky] reprojection consumes, so it stays on
                  //        kSkyHookActive -- and its stores/leas are converted
                  //        to absolute mov reg,imm64, so the >2GB overflow
                  //        described above can no longer happen.
                  //   3c   is floor [VanishDiag] logging only, so it moved to
                  //        kFloorVisDiagnostics (default false) and is simply
                  //        not emitted any more.
                  if (tf2patches::kSkyHookActive) {

                  // 3b''. [EngineCam-Skybox] mirror of the main-pass snapshot
                  //       for the 3D-skybox sub-view. Filter: r8 has the 0x10
                  //       bit set AND the 0x400 bit clear. The 0x400 bit
                  //       gates the main-only shadow-caster pass, so its
                  //       absence in combination with 0x10 uniquely
                  //       identifies the skybox sub-view's R_DrawWorldMeshes
                  //       call (r8 == 0x13 empirically in TF2 intro).
                  //
                  //       Implementation: two-stage gate. First test 0x10
                  //       (cheap reject for non-decals calls). If set, test
                  //       0x400 â€” if ALSO set, this is the main pass with
                  //       decals, NOT skybox; skip. Otherwise capture into
                  //       g_engineSky{W2v,V2p,Frame}.
                  //
                  //       Note: r10 from the main block above may still hold
                  //       the previous-pass a1 (a copy of rcx made in the
                  //       main block before rep movsd zeroed rcx). For the
                  //       skybox block we re-copy from rcx â€” except rcx is
                  //       0 here from the rep movsd. Use the stack slot
                  //       where rcx was pushed (rsp + 24 after the 3 pushes
                  //       and various intermediate pushes â€” error-prone).
                  //
                  //       Simpler: load r10 from [rsp+24] which is where rcx
                  //       was pushed at the top of the trampoline. Stack
                  //       layout at this point (top to bottom):
                  //         r11  -> [rsp+0]
                  //         r10  -> [rsp+8]
                  //         rdi  -> [rsp+16]
                  //         rsi  -> [rsp+24]
                  //         rcx  -> [rsp+32]   â† original a1 saved here
                  //         rax  -> [rsp+40]
                  //       (Push order: rax, rcx, rsi, rdi, r10, r11 â€” rax
                  //       deepest, r11 shallowest.)
                  //
                  //       So `mov r10, [rsp + 32]` restores a1 for the skybox
                  //       reads. Encoding: 4C 8B 54 24 20.
                  {
                    // mov r10, [rsp + 32]    ; 4C 8B 54 24 20  (5 bytes)
                    *p++ = 0x4C; *p++ = 0x8B; *p++ = 0x54; *p++ = 0x24; *p++ = 0x20;

                    // test r8d, 0x10         ; 41 F7 C0 imm32   (7 bytes)
                    *p++ = 0x41; *p++ = 0xF7; *p++ = 0xC0;
                    {
                      const int32_t imm = 0x10;
                      std::memcpy(p, &imm, 4); p += 4;
                    }

                    // jz over-everything-below  ; 74 NN  (2 bytes)
                    // Displacement is BACK-PATCHED once the body has been
                    // emitted, so it can never desync from the body's real
                    // size. (It was previously a hand-counted literal, which
                    // silently goes stale the moment the body changes -- and
                    // the body just changed, growing 45 -> 58 bytes.)
                    *p++ = 0x74;
                    uint8_t* skyJzDisp = p++;

                    // test r8d, 0x400        ; 41 F7 C0 imm32   (7 bytes)
                    // If set, this is the main pass with decals â€” NOT skybox.
                    *p++ = 0x41; *p++ = 0xF7; *p++ = 0xC0;
                    {
                      const int32_t imm = 0x400;
                      std::memcpy(p, &imm, 4); p += 4;
                    }

                    // jnz skip-body          ; 75 NN  (2 bytes)
                    // Back-patched, same reason as the jz above.
                    *p++ = 0x75;
                    uint8_t* skyJnzDisp = p++;

                    // ---- begin skybox capture body (58 bytes, ABSOLUTE) ----
                    //   4+10+5+2+7+10+5+2+13 = 58, same shape as the
                    //   main-camera body above.

                    // lea rsi, [r10 + 0x40]   ; 49 8D 72 40  (4 bytes)
                    *p++ = 0x49; *p++ = 0x8D; *p++ = 0x72; *p++ = 0x40;

                    // mov rdi, imm64(&g_engineSkyW2v)  ; 48 BF imm64  (10 bytes)
                    // ABSOLUTE: the RIP-relative lea it replaces overflows
                    // disp32 when d3d11.dll lands >2GB away (see step 3).
                    *p++ = 0x48; *p++ = 0xBF;
                    { const uint64_t a =
                        reinterpret_cast<uint64_t>(&g_engineSkyW2v[0]);
                      std::memcpy(p, &a, 8); p += 8; }

                    // mov ecx, 16             ; B9 10 00 00 00  (5 bytes)
                    *p++ = 0xB9;
                    {
                      const int32_t v = 16;
                      std::memcpy(p, &v, 4); p += 4;
                    }

                    // rep movsd               ; F3 A5  (2 bytes)
                    *p++ = 0xF3; *p++ = 0xA5;

                    // lea rsi, [r10 + 0x140]  ; 49 8D B2 40 01 00 00  (7 bytes)
                    *p++ = 0x49; *p++ = 0x8D; *p++ = 0xB2;
                    {
                      const int32_t off = 0x140;
                      std::memcpy(p, &off, 4); p += 4;
                    }

                    // mov rdi, imm64(&g_engineSkyV2p)  ; 48 BF imm64  (10 bytes)
                    // ABSOLUTE, same reason as g_engineSkyW2v above.
                    *p++ = 0x48; *p++ = 0xBF;
                    { const uint64_t a =
                        reinterpret_cast<uint64_t>(&g_engineSkyV2p[0]);
                      std::memcpy(p, &a, 8); p += 8; }

                    // mov ecx, 16             ; B9 10 00 00 00  (5 bytes)
                    *p++ = 0xB9;
                    {
                      const int32_t v = 16;
                      std::memcpy(p, &v, 4); p += 4;
                    }

                    // rep movsd               ; F3 A5  (2 bytes)
                    *p++ = 0xF3; *p++ = 0xA5;

                    // inc dword ptr [&g_engineSkyFrame] -- ABSOLUTE  (10+3 = 13)
                    //   mov r11, imm64   ; 49 BB imm64
                    //   inc dword [r11]  ; 41 FF 03
                    // Matrices are stored before this counter; x86 TSO keeps
                    // that order, so the EndFrame reader seeing the new
                    // counter implies the matching matrices are visible.
                    *p++ = 0x49; *p++ = 0xBB;
                    { const uint64_t a =
                        reinterpret_cast<uint64_t>(&g_engineSkyFrame);
                      std::memcpy(p, &a, 8); p += 8; }
                    *p++ = 0x41; *p++ = 0xFF; *p++ = 0x03;

                    // ---- end skybox capture body (58 bytes) ----
                    // Back-patch both forward rel8 jumps now that the body's
                    // real length is known. jnz skips the body (58); jz skips
                    // test+jnz+body (67). Both well inside rel8's +127.
                    *skyJnzDisp = static_cast<uint8_t>(p - (skyJnzDisp + 1));
                    *skyJzDisp  = static_cast<uint8_t>(p - (skyJzDisp + 1));
                  }

                  }  // end kSkyHookActive (3b'' skybox camera capture)

                  if (tf2patches::kFloorVisDiagnostics) {

                  // 3c. Capture BuildWorldMeshBatches outputs from a2 (rdx):
                  //     a2[+0..+8]  â†’ g_buildBatchesPassEnds[0..1] (qword copy)
                  //     a2[+8..+16] â†’ g_buildBatchesPassEnds[2..3] (qword copy)
                  //     a2[+0x8010] â†’ g_buildBatchesBatchCount (dword)

                  // ABSOLUTE addressing throughout (see step 3): every
                  // destination here is a Remix-DLL global, unreachable by a
                  // disp32 when ASLR puts d3d11.dll >2GB from the trampoline.
                  //   mov r11, imm64(&g_buildBatchesPassEnds[0])  49 BB imm64
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a =
                      reinterpret_cast<uint64_t>(&g_buildBatchesPassEnds[0]);
                    std::memcpy(p, &a, 8); p += 8; }

                  // mov rax, [rdx + 0]                       ; 48 8B 02
                  *p++ = 0x48; *p++ = 0x8B; *p++ = 0x02;
                  // mov [r11], rax                           ; 49 89 03
                  *p++ = 0x49; *p++ = 0x89; *p++ = 0x03;

                  // mov rax, [rdx + 8]                       ; 48 8B 42 08
                  *p++ = 0x48; *p++ = 0x8B; *p++ = 0x42; *p++ = 0x08;
                  // mov [r11 + 8], rax                       ; 49 89 43 disp8
                  // disp8 is DERIVED as the byte distance from passEnds[0] to
                  // passEnds[2] (two uint32 elements = 8) rather than hard-coded,
                  // so it follows the array's element type.
                  *p++ = 0x49; *p++ = 0x89; *p++ = 0x43;
                  *p++ = static_cast<uint8_t>(
                      reinterpret_cast<uintptr_t>(&g_buildBatchesPassEnds[2]) -
                      reinterpret_cast<uintptr_t>(&g_buildBatchesPassEnds[0]));

                  // mov eax, [rdx + 0x8010]                  ; 8B 82 disp32
                  *p++ = 0x8B; *p++ = 0x82;
                  {
                    const int32_t off = 0x8010;
                    std::memcpy(p, &off, 4); p += 4;
                  }
                  // g_buildBatchesBatchCount is a separate global, so r11 is
                  // reloaded. This does not disturb eax, loaded just above.
                  //   mov r11, imm64(&g_buildBatchesBatchCount)  49 BB imm64
                  *p++ = 0x49; *p++ = 0xBB;
                  { const uint64_t a =
                      reinterpret_cast<uint64_t>(&g_buildBatchesBatchCount);
                    std::memcpy(p, &a, 8); p += 8; }
                  // mov [r11], eax                           ; 41 89 03
                  *p++ = 0x41; *p++ = 0x89; *p++ = 0x03;
                  }  // end kFloorVisDiagnostics (3c BuildWorldMeshBatches capture)

                  // [VanishDiag-Probe-Force* probes removed â€” both single-bit
                  //  bucket-401 force and full all-ones force-fill failed to
                  //  restore the floor. This proves the WorldVis bitmask
                  //  `[a2+0x54088]` is NOT the cull mechanism in this scene.
                  //  The cull is downstream of R_DrawWorldMeshes' bucket loop.]

                  // 4. pop r11, r10, rdi, rsi, rcx, rax  (reverse order)
                  *p++ = 0x41; *p++ = 0x5B;            // pop r11
                  *p++ = 0x41; *p++ = 0x5A;            // pop r10
                  *p++ = 0x5F;                         // pop rdi
                  *p++ = 0x5E;                         // pop rsi
                  *p++ = 0x59;                         // pop rcx
                  *p++ = 0x58;                         // pop rax

                  // 5. Replicate target's first 7 bytes.
                  std::memcpy(p, reinterpret_cast<const void*>(target), 7);
                  p += 7;

                  // 6. jmp rel32 back to target+7.
                  *p++ = 0xE9;
                  {
                    const int32_t backDisp = static_cast<int32_t>(
                      static_cast<intptr_t>(target + 7) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(p + 4)));
                    std::memcpy(p, &backDisp, 4);
                    p += 4;
                  }

                  // 4. Patch target's first 7 bytes:
                  //      E9 NN NN NN NN 90 90  (jmp rel32 â†’ tramp; nop; nop)
                  DWORD oldProtect = 0;
                  if (VirtualProtect(reinterpret_cast<LPVOID>(target), 7,
                                     PAGE_EXECUTE_READWRITE, &oldProtect)) {
                    uint8_t* tp = reinterpret_cast<uint8_t*>(target);
                    tp[0] = 0xE9;
                    const int32_t fwdDisp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(tramp) -
                      static_cast<intptr_t>(target + 5));
                    std::memcpy(tp + 1, &fwdDisp, 4);
                    tp[5] = 0x90;
                    tp[6] = 0x90;
                    DWORD tmp = 0;
                    VirtualProtect(reinterpret_cast<LPVOID>(target), 7,
                                   oldProtect, &tmp);
                    FlushInstructionCache(GetCurrentProcess(),
                                          reinterpret_cast<LPVOID>(target), 7);
                    s_a2HookInstalled = true;
                    Logger::warn(str::format(
                      "[TF2Probe] R_DrawWorldMeshes hook installed: "
                      "target=0x", std::hex, target,
                      " trampoline=0x", reinterpret_cast<uintptr_t>(tramp),
                      " a2_global=0x", reinterpret_cast<uintptr_t>(&g_vanishDiagCapturedA2),
                      std::dec));
                  } else {
                    Logger::warn(str::format(
                      "[TF2Probe] VirtualProtect failed at target 0x",
                      std::hex, target, std::dec, " â€” abort hook"));
                    VirtualFree(tramp, 0, MEM_RELEASE);
                    s_a2HookInstalled = true;  // don't retry
                  }
                } else {
                  Logger::warn("[TF2Probe] R_DrawWorldMeshes hook: "
                               "no trampoline alloc within Â±2GB; abort");
                  s_a2HookInstalled = true;
                }
              } else {
                Logger::warn(str::format(
                  "[TF2Probe] R_DrawWorldMeshes prolog mismatch at 0x",
                  std::hex, target, std::dec,
                  " â€” bytes ", uint32_t(tgt[0]), " ", uint32_t(tgt[1]), " ",
                  uint32_t(tgt[2]), " ... â€” abort hook"));
                s_a2HookInstalled = true;
              }
            }
            // engine.dll not loaded yet â†’ retry next frame
          }
        }

        // NV-DXVK [StudioModelHook]: install the studiorender.dll draw-site
        // material-capture trampolines (BY-MODEL Widow gate). Retries each
        // frame until studiorender.dll is loaded, then installs once.
        // See studioInstallModelHook / studioEmitCaptureStub above and the
        // SubmitDraw consumer ([StudioModelHook] consumer).
        {
          static bool s_studioModelHookInstalled = false;
          if (!tf2patches::kPatchActive<tf2patches::kHookStudioModelDraw>)
            s_studioModelHookInstalled = true;
          if (!s_studioModelHookInstalled) {
            if (studioInstallModelHook())
              s_studioModelHookInstalled = true;
          }
        }

        // NV-DXVK [BuildStamp]: one-shot marker so we can confirm a NEW build
        // actually loaded (compile-time __DATE__/__TIME__ â€” changes every compile).
        // If this timestamp isn't newer than your last run, the new DLL did NOT
        // deploy (stale binary).
        {
          static bool s_buildStamped = false;
          if (!s_buildStamped) {
            s_buildStamped = true;
            Logger::warn("[BuildStamp] d3d11.dll compiled " __DATE__ " " __TIME__);
          }
        }

        // NV-DXVK [RenderListProbe]: publish the current frame id (so the
        // worker-thread BuildRenderableRenderLists hook can stamp its log lines
        // for [DropTrace] correlation) and install the call-site hook once
        // client.dll + engine.dll are loaded. See renderListInstallHook above.
        if (m_context != nullptr && m_context->m_device != nullptr)
          g_remixFrameId.store(gameFrame(),
                               std::memory_order_relaxed);
        {
          // What each game module resolved to, once per session: after a game patch this is the whole diagnosis.
          static uint32_t s_symbolReportDelay = 240;   // ~4s: let hooks settle
          if (s_symbolReportDelay > 0 && --s_symbolReportDelay == 0)
            EngineSymbols::dumpReport();

          static bool s_setupBones = false;
          if (!s_setupBones)
            s_setupBones = setupBonesInstallHook();

          // The queue is patched while its threads run, so only once a level is drawing.
          if (tf2::g_engineHookCaptureCount.load(std::memory_order_relaxed) > 16u) {
            static const bool s_studioDraw  = studioDrawInstallHook();
            static const bool s_studioArray = studioArrayInstallHook();
            static const bool s_queue       = queuedDrawInstallHook();
            (void) s_studioDraw; (void) s_studioArray; (void) s_queue;
            brushDrawInstallHook();
          }

          cullOffUpdate();
          growBoneBlock(m_context);
        }

        // NV-DXVK [VanishDiag-PropCullHook]: trampoline at sub_1801B2200
        // (engine.dll RVA 0x1B2200) â€” static-prop visibility gatherer.
        // Captures sceneScale (a1+0x50048) and camera (a1+0x4FFDC..+E4)
        // at function entry. These feed the prop distance-cull formula.
        //
        // Original prolog (8 bytes):
        //   48 8B C4 53 55 57 41 55
        //   = mov rax,rsp; push rbx; push rbp; push rdi; push r13
        // Replace with E9 NN NN NN NN 90 90 90 (jmp + 3 nops).
        //
        // Trampoline:
        //   48 89 0D disp32              ; mov [rip+disp32], rcx (a1)
        //   8B 81 disp32                 ; mov eax, [rcx+0x50048]   (sceneScale)
        //   89 05 disp32                 ; mov [rip+disp32], eax
        //   8B 81 disp32                 ; mov eax, [rcx+0x4FFDC]   (camX)
        //   89 05 disp32                 ; mov [rip+disp32], eax
        //   8B 81 disp32                 ; mov eax, [rcx+0x4FFE0]   (camY)
        //   89 05 disp32                 ; mov [rip+disp32], eax
        //   8B 81 disp32                 ; mov eax, [rcx+0x4FFE4]   (camZ)
        //   89 05 disp32                 ; mov [rip+disp32], eax
        //   F0 FF 05 disp32              ; lock inc dword [rip+disp32]
        //   48 8B C4 53 55 57 41 55      ; replicated prolog (8 bytes)
        //   E9 NN NN NN NN               ; jmp rel32 â†’ target+8
        //
        // rax is volatile; the function's first instruction was `mov rax, rsp`
        // which we replicate AFTER our captures, so rax-clobber is safe.
        {
          // RE-ENABLED with plain 32-bit `mov` instead of `movss` for the
          // float reads. The previous SSE-based version crashed pre-gameplay;
          // the floats are stored as their u32 bit patterns, decoded back to
          // float at log time via memcpy.
          // v28: RE-ENABLED. v26 (entry hook on, dispatch off) was the
          // last known-working config. v27 (mfence-only at producer
          // prologue) did NOT fix the floor â€” proves the load-bearing
          // mechanism is more specific than a memory barrier. Likely
          // the entry hook's xadd RMW + ring stores trigger cache
          // coherency that resolves whatever race is happening. Cost
          // ~5 hits/frame Ã— ~80 cycles = ~0.4Âµs/frame.
          static bool s_propCullHookInstalled = false;
          if (!tf2patches::kPatchActive<tf2patches::kHookSubB2200>)
            s_propCullHookInstalled = true;
          if (!s_propCullHookInstalled) {
            HMODULE eng = GetModuleHandleA("engine.dll");
            if (eng != nullptr) {
              const uintptr_t engBase = reinterpret_cast<uintptr_t>(eng);
              const uintptr_t target  = EngineSymbols::resolve(tf2sym::kPropCullSite);
              const uint8_t* tgt      = reinterpret_cast<const uint8_t*>(target);
              if (target != 0 && tgt[0] == 0x48 && tgt[1] == 0x8B && tgt[2] == 0xC4 &&
                  tgt[3] == 0x53 && tgt[4] == 0x55 && tgt[5] == 0x57 &&
                  tgt[6] == 0x41 && tgt[7] == 0x55) {
                uint8_t* tramp = nullptr;
                for (intptr_t step = 0x10000; step <= 0x40000000 && tramp == nullptr;
                     step += 0x10000) {
                  void* hint = reinterpret_cast<void*>(target - step);
                  void* alloc = VirtualAlloc(hint, 4096,
                                             MEM_RESERVE | MEM_COMMIT,
                                             PAGE_EXECUTE_READWRITE);
                  if (alloc != nullptr) {
                    intptr_t d = reinterpret_cast<intptr_t>(alloc) -
                                 static_cast<intptr_t>(target);
                    if (d > -0x7FFF0000 && d < 0x7FFF0000) {
                      tramp = static_cast<uint8_t*>(alloc);
                      break;
                    }
                    VirtualFree(alloc, 0, MEM_RELEASE);
                  }
                  hint = reinterpret_cast<void*>(target + step);
                  alloc = VirtualAlloc(hint, 4096,
                                       MEM_RESERVE | MEM_COMMIT,
                                       PAGE_EXECUTE_READWRITE);
                  if (alloc != nullptr) {
                    intptr_t d = reinterpret_cast<intptr_t>(alloc) -
                                 static_cast<intptr_t>(target);
                    if (d > -0x7FFF0000 && d < 0x7FFF0000) {
                      tramp = static_cast<uint8_t*>(alloc);
                      break;
                    }
                    VirtualFree(alloc, 0, MEM_RELEASE);
                  }
                }

                if (tramp != nullptr) {
                  uint8_t* p = tramp;
                  auto emitRipDisp = [&p](void* addr) {
                    const int32_t disp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(addr) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(p + 4)));
                    std::memcpy(p, &disp, 4); p += 4;
                  };

                  // Trampoline writes to ring[(head++) & 15]. Slot is 24 bytes.
                  // Plan:
                  //   push rax / rcx / rdx
                  //   atomic head++ â†’ eax (post-inc)
                  //   slot_offset = (eax & 15) * 24  via lea+shl trick (Ã—3 then Ã—8)
                  //   rax = ring_base + slot_offset
                  //   rcx (caller) is preserved (saved as 2nd push, [rsp+8])
                  //   read original rcx into rdx  (= a1 of sub_1801B2200)
                  //   *(uint64_t*)(rax + 0)  = rdx
                  //   *(float*)(rax + 8..20) = movss from [rdx + offsets]
                  //   pop rdx / rcx / rax
                  //   replicate prolog
                  //   jmp back

                  // v33 BISECT: removed `inc dword [rip+g_hitsEntryHook]`
                  // (the v17 hit counter, 6 bytes RMW). Tests whether
                  // the RMW on the counter was the load-bearing piece.

                  // v46: starting from v33-WORKING baseline, removing ONLY
                  // the `xor eax, eax + 10 nops` (12 bytes total).
                  // Everything else from v33 is preserved.
                  //
                  // v47 attempt: removed second `mov rdx, [rsp+8]` â†’
                  // CRASH before gameplay even starts. Toggle was
                  // logged at 0 throughout, so the gated body never
                  // ran. Either the [rsp+8] read itself has a side
                  // effect (store-forward interaction with whatever
                  // engine wrote to that stack slot) or trampoline
                  // length/alignment matters.
                  //
                  // v48 = v46 with `and eax, 0xFF` (5 bytes, reg-only)
                  // REPLACED BY 5 NOPs. Same length, same alignment,
                  // no memory access removed. If v48 crashes too â†’
                  // any disturbance to the post-filter block is fatal
                  // (uninvestigable by ablation). If v48 works â†’ the
                  // and-eax is dead and we can next try replacing the
                  // second [rsp+8] read with 5 NOPs (preserving length)
                  // to isolate the read's side effect from alignment.

                  // push rax; push rcx; push rdx
                  *p++ = 0x50;
                  *p++ = 0x51;
                  *p++ = 0x52;

                  // [Filter] mov rax, [rsp+8]; mov ecx, [rax+0x5003C];
                  // and; cmp; jb skip
                  *p++ = 0x48; *p++ = 0x8B; *p++ = 0x44; *p++ = 0x24; *p++ = 0x08;
                  *p++ = 0x8B; *p++ = 0x88;
                  { int32_t off = 0x5003C; std::memcpy(p, &off, 4); p += 4; }
                  *p++ = 0x81; *p++ = 0xE1;
                  *p++ = 0xFF; *p++ = 0xFF; *p++ = 0xFF; *p++ = 0x7F;
                  *p++ = 0x81; *p++ = 0xF9;
                  *p++ = 0x00; *p++ = 0x00; *p++ = 0x7A; *p++ = 0x45;
                  *p++ = 0x0F; *p++ = 0x82;
                  uint8_t* jbDispAddr = p;
                  *p++ = 0x00; *p++ = 0x00; *p++ = 0x00; *p++ = 0x00;

                  // v46: REMOVED `xor eax, eax + 10 nops` (12 bytes)

                  // v48 confirmed `and eax, 0xFF` is dead (5 NOPs in its place
                  // worked). v49 keeps that NOP-out and ALSO swaps the second
                  // `mov rdx, [rsp+8]` for 5 NOPs (preserving length). If v49
                  // works, length is what mattered for v47, not the read.
                  // If v49 crashes, the read itself has a side effect.
                  *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90;
                  // lea edx, [rax+2*rax]; shl edx, 3
                  *p++ = 0x8D; *p++ = 0x14; *p++ = 0x40;
                  *p++ = 0xC1; *p++ = 0xE2; *p++ = 0x03;
                  // v51: REPLACED `movabs rax, &g_propCullRing[0]` (10 bytes)
                  // with 10 NOPs (same length). Tests whether the 64-bit
                  // immediate load itself is load-bearing â€” same family as
                  // the second [rsp+8] read.
                  *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90;
                  *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90; *p++ = 0x90;
                  // add rax, rdx
                  *p++ = 0x48; *p++ = 0x01; *p++ = 0xD0;
                  // v49 confirmed: NOP-replacing the second `mov rdx,[rsp+8]`
                  // crashes before gameplay (same length, same alignment as v46).
                  // Therefore the read itself is load-bearing â€” likely via a
                  // store-forwarding interaction with the prior `push rcx`.
                  // Restored to keep v48-equivalent (only `and eax,0xFF` NOPed).
                  // mov rdx, [rsp+8]
                  *p++ = 0x48; *p++ = 0x8B; *p++ = 0x54; *p++ = 0x24; *p++ = 0x08;

                  // v57: emitRipDisp computes disp = addr - (p+4) which is
                  // correct only when disp32 is the last field. For
                  // `cmp [rip+disp32], imm8`, RIP-at-decode = p+5 (after the
                  // imm8 byte), so the correct disp = addr - (p+5). The
                  // bugged form read &g_forceMainViewBitmask+1 instead, and
                  // the v46 fix relied on that off-by-one address happening
                  // to be non-zero so the body would run. Now corrected;
                  // toggle init flipped to 1 so body still runs by default.
                  *p++ = 0x83; *p++ = 0x3D;
                  {
                    const int32_t disp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(&g_forceMainViewBitmask) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(p + 4 + 1)));
                    std::memcpy(p, &disp, 4); p += 4;
                  }
                  *p++ = 0x00;
                  *p++ = 0x0F; *p++ = 0x84;
                  uint8_t* jzForceDispAddr = p;
                  *p++ = 0x00; *p++ = 0x00; *p++ = 0x00; *p++ = 0x00;

                  // body (gated off, never executes when toggle=0)
                  *p++ = 0x8B; *p++ = 0x8A;
                  { int32_t off = 0x54070; std::memcpy(p, &off, 4); p += 4; }
                  *p++ = 0x48; *p++ = 0x81; *p++ = 0xC1;
                  { int32_t off = 0xA811; std::memcpy(p, &off, 4); p += 4; }
                  *p++ = 0x48; *p++ = 0x8D; *p++ = 0x0C; *p++ = 0xCA;
                  *p++ = 0x48; *p++ = 0x83; *p++ = 0xCA; *p++ = 0xFF;
                  *p++ = 0x8B; *p++ = 0x05;             // mov eax, [rip+globalCount]
                  emitRipDisp((void*)(EngineSymbols::resolve(tf2sym::kVisibilityCounter)));
                  *p++ = 0x83; *p++ = 0xC0; *p++ = 0x3F; // add eax, 0x3F
                  *p++ = 0xC1; *p++ = 0xE8; *p++ = 0x06; // shr eax, 6  â†’ wordCount
                  // v57: extra `dec eax` so we skip the LAST word. The
                  // last word covers prop indices wordCount*64-63..globalCount-1
                  // plus phantom slots above globalCount. Force-filling it
                  // makes the engine try to render those non-existent props
                  // â†’ flickering material-less geo. Skipping it costs at
                  // most the up-to-63 real props in that word, which the
                  // engine's normal logic can still handle.
                  *p++ = 0xFF; *p++ = 0xC8;             // dec eax (skip last word)
                  *p++ = 0x85; *p++ = 0xC0;             // test eax, eax
                  *p++ = 0x74; *p++ = 0x0A;             // jz done (+10)
                  *p++ = 0xFF; *p++ = 0xC8;             // loop: dec eax
                  *p++ = 0x48; *p++ = 0x89; *p++ = 0x14; *p++ = 0xC1; // mov [rcx+rax*8], rdx
                  *p++ = 0x85; *p++ = 0xC0;             // test eax, eax
                  *p++ = 0x75; *p++ = 0xF6;             // jne loop (-10)

                  // NV-DXVK [FloorFix v58]: the loop above fills words
                  // [0..lastWordIdx-1] but SKIPS the last word, leaving the
                  // up-to-63 REAL props in it (indices lastWordIdx*64 ..
                  // globalCount-1) un-forced. A static prop in that last word â€”
                  // confirmed: beacon world\\padded_panel_construction_01, the
                  // "vanishing floor" (prop is in word 102 of 103 at count=6551)
                  // â€” therefore stays subject to the engine's frustum vis, which
                  // at ~1fps culls it on camera rotation even while on-screen.
                  // Fix: OR the last word's VALID bits only â€” mask =
                  // (1<<(count&63))-1, or -1 when count%64==0 â€” so the real
                  // last-word props are forced visible WITHOUT setting the
                  // phantom slots above globalCount (which is what the v57 skip
                  // was guarding against). rcx still = bitmask base here; rax/
                  // rcx/rdx are restored by the pops below.
                  *p++ = 0x8B; *p++ = 0x05;             // mov eax, [rip+globalCount]
                  emitRipDisp((void*)(EngineSymbols::resolve(tf2sym::kVisibilityCounter)));
                  *p++ = 0x89; *p++ = 0xC2;             // mov edx, eax
                  *p++ = 0x83; *p++ = 0xE2; *p++ = 0x3F; // and edx, 0x3F   (count & 63)
                  *p++ = 0x83; *p++ = 0xC0; *p++ = 0x3F; // add eax, 0x3F
                  *p++ = 0xC1; *p++ = 0xE8; *p++ = 0x06; // shr eax, 6      (wordCount)
                  *p++ = 0xFF; *p++ = 0xC8;             // dec eax         (lastWordIdx)
                  *p++ = 0x48; *p++ = 0x8D; *p++ = 0x04; *p++ = 0xC1; // lea rax, [rcx+rax*8]
                  *p++ = 0x89; *p++ = 0xD1;             // mov ecx, edx    (cl = count&63)
                  *p++ = 0x48; *p++ = 0xC7; *p++ = 0xC2; *p++ = 0x01; *p++ = 0x00; *p++ = 0x00; *p++ = 0x00; // mov rdx, 1
                  *p++ = 0x48; *p++ = 0xD3; *p++ = 0xE2; // shl rdx, cl
                  *p++ = 0x48; *p++ = 0xFF; *p++ = 0xCA; // dec rdx        (mask=(1<<n)-1)
                  *p++ = 0x84; *p++ = 0xC9;             // test cl, cl
                  *p++ = 0x75; *p++ = 0x04;             // jnz +4 (use computed mask)
                  *p++ = 0x48; *p++ = 0x83; *p++ = 0xCA; *p++ = 0xFF; // or rdx, -1 (count%64==0 â†’ full word)
                  *p++ = 0x48; *p++ = 0x09; *p++ = 0x10; // or [rax], rdx

                  // skip_force back-patch
                  {
                    const int32_t jzDisp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(p) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(jzForceDispAddr + 4)));
                    std::memcpy(jzForceDispAddr, &jzDisp, 4);
                  }

                  // skip back-patch (filter jb)
                  {
                    const int32_t jbDisp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(p) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(jbDispAddr + 4)));
                    std::memcpy(jbDispAddr, &jbDisp, 4);
                  }

                  // pop rdx; pop rcx; pop rax
                  *p++ = 0x5A;
                  *p++ = 0x59;
                  *p++ = 0x58;

                  // Replicated 8 bytes: mov rax,rsp; push rbx; push rbp; push rdi; push r13
                  *p++ = 0x48; *p++ = 0x8B; *p++ = 0xC4;
                  *p++ = 0x53;
                  *p++ = 0x55;
                  *p++ = 0x57;
                  *p++ = 0x41; *p++ = 0x55;

                  // jmp rel32 â†’ target + 8
                  *p++ = 0xE9;
                  {
                    const int32_t backDisp = static_cast<int32_t>(
                      static_cast<intptr_t>(target + 8) -
                      static_cast<intptr_t>(reinterpret_cast<uintptr_t>(p + 4)));
                    std::memcpy(p, &backDisp, 4);
                    p += 4;
                  }

                  // Patch 8 bytes at target: E9 NN NN NN NN + 3 nops
                  DWORD oldProtect = 0;
                  if (VirtualProtect(reinterpret_cast<LPVOID>(target), 8,
                                     PAGE_EXECUTE_READWRITE, &oldProtect)) {
                    uint8_t* tp = reinterpret_cast<uint8_t*>(target);
                    tp[0] = 0xE9;
                    const int32_t fwdDisp = static_cast<int32_t>(
                      reinterpret_cast<intptr_t>(tramp) -
                      static_cast<intptr_t>(target + 5));
                    std::memcpy(tp + 1, &fwdDisp, 4);
                    tp[5] = 0x90; tp[6] = 0x90; tp[7] = 0x90;
                    DWORD tmp = 0;
                    VirtualProtect(reinterpret_cast<LPVOID>(target), 8,
                                   oldProtect, &tmp);
                    FlushInstructionCache(GetCurrentProcess(),
                                          reinterpret_cast<LPVOID>(target), 8);
                    s_propCullHookInstalled = true;
                    Logger::warn(str::format(
                      "[TF2Probe] sub_1801B2200 hook installed (v58: last word VALID bits filled, fixes padded_panel floor despawn): "
                      "target=0x", std::hex, target,
                      " trampoline=0x", reinterpret_cast<uintptr_t>(tramp),
                      " sceneScale_global=0x", reinterpret_cast<uintptr_t>(&g_propCull_sceneScale),
                      std::dec));
                  } else {
                    Logger::warn(str::format(
                      "[TF2Probe] sub_1801B2200: VirtualProtect failed at 0x",
                      std::hex, target, std::dec));
                    VirtualFree(tramp, 0, MEM_RELEASE);
                    s_propCullHookInstalled = true;
                  }
                } else {
                  Logger::warn("[TF2Probe] sub_1801B2200 hook: no trampoline alloc within Â±2GB");
                  s_propCullHookInstalled = true;
                }
              } else {
                Logger::warn(str::format(
                  "[TF2Probe] sub_1801B2200 prolog mismatch at 0x",
                  std::hex, target, std::dec,
                  " â€” bytes ", uint32_t(tgt[0]), " ", uint32_t(tgt[1]), " ",
                  uint32_t(tgt[2]), " ", uint32_t(tgt[3]), " ",
                  uint32_t(tgt[4]), " ", uint32_t(tgt[5]), " ",
                  uint32_t(tgt[6]), " ", uint32_t(tgt[7]),
                  " â€” abort (expected 48 8B C4 53 55 57 41 55)"));
                s_propCullHookInstalled = true;
              }
            }
            // engine.dll not loaded yet â†’ retry next frame
          }
        }
      }

      // NV-DXVK [ClientProbe]: client.dll convar pokes for the floor-vanish
      // investigation. Same pattern as [TF2Probe] but targets client.dll.
      // Source-style ConVars store the parsed value at struct+0x58 (m_fValue,
      // float) and struct+0x5C (m_nValue, int). GetInt() and GetBool() read
      // m_nValue, GetFloat() reads m_fValue, so we write BOTH on every poke.
      //
      // RVAs from IDA on client.dll (image base 0x180000000):
      //   pvs_extraCull              struct=0x1748BB0  (default "1")
      //   pvs_drawPortals            struct=0x1748A90  (default "0")
      //   r_farz                     struct=0x216FAA0  (default "-1" = use fog ctrl)
      //   model_defaultFadeDistMin   struct=0xFB3270   (default "400" world units)
      //   model_defaultFadeDistScale struct=0xFB31B0   (default "40")
      //
      // THE TWO FADE RVAs ARE CORRECT — verified 2026-08-04 against client.dll's
      // IDB: sub_1808611B0 constructs "model_defaultFadeDistScale" ("40") at
      // 0xFB31B0 and sub_180861170 constructs "model_defaultFadeDistMin" ("400")
      // at 0xFB3270. (An earlier note here called them suspect because engine.dll
      // registers same-named ConVars of its own; both modules do, independently.)
      //
      // WHAT THEY ACTUALLY GOVERN, and why they are still the wrong lever:
      // client.dll's copies are read at 0x1A92AA / 0x1A92DD — inside
      // sub_1801A90E0, i.e. the RENDERABLE distance fade that CullOff sites
      // 0x1A93B2 / 0x1A9419 already patch. They do NOT reach static props;
      // engine.dll's separate copies feed that path (see the kCullOffStaticPropFade
      // site comment and CULLING_BIBLE.md §0.2b).
      //
      // So for either geometry class the corresponding cullOff flag is strictly
      // better than the ConVar, because the ConVar only widens the fade distance
      // while the byte patch removes the reject outright — including for models
      // that carry an AUTHORED fade distance, which bypasses the ConVars entirely.
      //
      // REAL FRAGILITY, independent of all the above: every reader in both
      // modules goes through the parent pointer,
      //   *(float*)(*(void**)(obj + 0x38) + 0x58)
      // (m_pParent, self-assigned in the ConVar ctor and re-pointed when a second
      // module registers the same name). This code writes obj+0x58 DIRECTLY, so
      // it only takes effect while the object is still its own parent. Prefer the
      // ResolveAndVerify pattern in tf2_engine_cvars.cpp — it
      // strcmp-checks obj+0x18 against the expected name and writes through the
      // parent — over this table for anything that has to actually land.
      //
      // Env-var overrides (set before launching TF2):
      //   RTX_TF2_PVS_EXTRACULL=0           force off the client-side PVS cull
      //   RTX_TF2_PVS_DRAWPORTALS=1         draw portal vis debug
      //   RTX_TF2_FARZ=99999                push far clip far away
      //   RTX_TF2_FADE_DIST_MIN=99999       disable static-prop fade min
      //   RTX_TF2_FADE_DIST_SCALE=9999      disable static-prop fade scale
      // Forces are applied once at first frame after the dll is found, then
      // re-asserted every frame (in case the engine re-parses the convar
      // string for any reason).
      {
        static HMODULE s_client = nullptr;
        static bool    s_clientInited = false;
        struct CvOverride {
          const char* env;
          uintptr_t   structRva;
          const char* lbl;
          bool        haveValue;
          float       fv;
          int32_t     iv;
        };
        // Static so values latch once at first read of the env var.
        static CvOverride s_overrides[] = {
          // REVERTED to env-var-only. The earlier hardcodes were chasing a
          // cull that turned out not to exist â€” the floor "vanish" is a
          // shading bug (pathCode=1 cone-iso fallback in surface_interaction
          // .slangh), confirmed by scene_dump showing 0 pathCode=255 pixels
          // and 155k pathCode=1 pixels concentrated on a single texIdx.
          // Convar overrides left available via env var so we can re-enable
          // selectively if needed for future investigation.
          { "RTX_TF2_PVS_EXTRACULL",       0x1748BB0, "pvs_extraCull",              false, 0.f, 0 },
          { "RTX_TF2_PVS_YIELD",           0x11FBE30, "pvs_yield",                  false, 0.f, 0 },
          { "RTX_TF2_PVS_WORK_THRESHOLD",  0x1748C40, "pvs_addWorkItemsThreshold",  false, 0.f, 0 },
          { "RTX_TF2_PVS_DEBUG",           0x1748A00, "pvs_debug",                  false, 0.f, 0 },
          { "RTX_TF2_PVS_DRAWPORTALS",     0x1748A90, "pvs_drawPortals",            false, 0.f, 0 },
          { "RTX_TF2_FARZ",                0x216FAA0, "r_farz",                     false, 0.f, 0 },
          // RVAs verified against client.dll's IDB. These are the RENDERABLE-fade
          // copies (read by sub_1801A90E0); static props use engine.dll's copies.
          // Written direct, not through m_pParent — see the block comment.
          { "RTX_TF2_FADE_DIST_MIN",       0x0FB3270, "model_defaultFadeDistMin",   false, 0.f, 0 },
          { "RTX_TF2_FADE_DIST_SCALE",     0x0FB31B0, "model_defaultFadeDistScale", false, 0.f, 0 },
          { "RTX_TF2_DRAW_ALL_RENDERABLES", 0xEA9D40, "r_drawallrenderables",       false, 0.f, 0 },
        };
        constexpr uintptr_t kFValueOff = 0x58;
        constexpr uintptr_t kNValueOff = 0x5C;

        if (!s_clientInited) {
          s_clientInited = true;
          s_client = GetModuleHandleA("client.dll");
          if (s_client != nullptr) {
            const uintptr_t base = reinterpret_cast<uintptr_t>(s_client);
            Logger::warn(str::format(
              "[ClientProbe] client.dll @ 0x", std::hex, base, std::dec));
            // Read env vars once, latch parsed values, log what we'll force.
            for (auto& ov : s_overrides) {
              const char* v = std::getenv(ov.env);
              if (v == nullptr) continue;
              ov.fv = std::strtof(v, nullptr);
              ov.iv = static_cast<int32_t>(ov.fv);
              ov.haveValue = true;
              Logger::warn(str::format(
                "[ClientProbe] FORCE ", ov.lbl, " -> ", ov.fv, " (int ", ov.iv, ")"));
            }
          } else {
            Logger::warn("[ClientProbe] client.dll NOT FOUND (will retry next frame)");
            s_clientInited = false;  // retry: client.dll may load late
          }
        }

        // Re-assert every frame. Cheap and defends against any engine code
        // that might re-parse a ConVar's string value back into m_nValue /
        // m_fValue (e.g. via a Set("...") call).
        if (s_client != nullptr) {
          const uintptr_t base = reinterpret_cast<uintptr_t>(s_client);
          for (const auto& ov : s_overrides) {
            if (!ov.haveValue) continue;
            *reinterpret_cast<float*  >(base + ov.structRva + kFValueOff) = ov.fv;
            *reinterpret_cast<int32_t*>(base + ov.structRva + kNValueOff) = ov.iv;
          }

          // Per-frame readout of the live values so we can confirm the
          // overrides are sticking (and see what defaults look like when
          // not overridden).
          static bool sLoggedClientValues = false;
          static uint32_t sFrameSinceProbe = 0;
          ++sFrameSinceProbe;
          // Log once at startup, then every 240 frames so the file doesn't
          // grow without bound.
          if (kDiagLogs && (!sLoggedClientValues || (sFrameSinceProbe % 240u) == 0u)) {
            sLoggedClientValues = true;
            for (const auto& ov : s_overrides) {
              const float curF = *reinterpret_cast<const float*  >(base + ov.structRva + kFValueOff);
              const int32_t curI = *reinterpret_cast<const int32_t*>(base + ov.structRva + kNValueOff);
              Logger::warn(str::format(
                "[ClientProbe] ", ov.lbl, " m_fValue=", curF, " m_nValue=", curI,
                ov.haveValue ? " (FORCED)" : ""));
            }
          }
        }
      }
    }

    // NV-DXVK: arm/finalize the scene dumper.
    SceneDump::armOnFirstGameplayFrame(raw);

    if (SceneDump::g_obj.is_open() && !SceneDump::g_done) {
      // Closes after the dump frame ends.
      SceneDump::close();
    }
    m_drawCallID = 0;
    m_rawDrawCount = 0;
    m_screenExtent = backbuffer->info().extent;
    m_remixActiveLastFrame = m_remixActiveThisFrame.exchange(false, std::memory_order_acq_rel);
    m_context->EmitCs([backbuffer](DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->endFrame(0, backbuffer, true);
    });
    // v4: drop any composite-output target that didn't get consumed
    // (no post-composite draw happened this frame). Avoids dangling
    // ref across frames.
    m_compositeOutputPending = nullptr;
    m_compositeOutputLastFrame = std::exchange(m_compositeOutputThisFrame, nullptr);
    m_pictureEarly = nullptr;
  }

  void D3D11Rtx::OnPresent(const Rc<DxvkImage>& swapchainImage) {
    m_context->EmitCs([swapchainImage](DxvkContext* ctx) {
      RtxContext* rtx = static_cast<RtxContext*>(ctx);
      rtx->onPresent(swapchainImage);
    });
  }

}
