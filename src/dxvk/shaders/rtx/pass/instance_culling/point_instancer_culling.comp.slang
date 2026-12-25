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

// GPU compute shader for radius-based culling of USD PointInstancer instances.
//
// Visible instances get a complete VkAccelerationStructureInstanceKHR entry.
// Inactive entries only need the null BLAS reference
//
// Each PointInstancer instance gets its own surface entry so that it can have a
// unique surface ID in the customInstanceIndex field.  The CPU reserves N contiguous
// surface slots and populates only the first (the "template").  This shader copies
// the template surface to each instance's slot and patches per-instance
// objectToWorld/prevObjectToWorld/normalObjectToWorld transforms.  The copies keep
// the template's surfaceMaterialIndex, so material slots are not duplicated.
//
// Culled instances get a null BLAS reference which the builder ignores
// Their surfaces don't need to be written because rays cannot hit them
// The only exception is that a non-updating NEE cache could potentially read them
// so in that case write all the surfaces

#include "rtx/pass/instance_culling/point_instancer_culling_bindings.slangh"

// Size of VkAccelerationStructureInstanceKHR in bytes
static const uint kVkAccelInstanceSize = 64;

[shader("compute")]
[numthreads(POINT_INSTANCER_CULLING_THREAD_GROUP_SIZE, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint3 groupThreadId : SV_GroupThreadID) {
  // One dispatch culls all batches: each batch owns consecutive workgroups, and a table gives each workgroup its batch
  const PointInstancerCullingConstants cb = batches[workgroupBatches[groupId.x]];

  // The last workgroup of a batch has threads past its instances
  uint instanceIdx = (groupId.x - cb.firstWorkgroup) * POINT_INSTANCER_CULLING_THREAD_GROUP_SIZE + groupThreadId.x;
  if (instanceIdx >= cb.totalInstanceCount) {
    return;
  }

  // NV-DXVK: layout-agnostic matrix multiply.
  // HLSL/Slang's `M[r][c]` returns the math element at row r, column c regardless of
  // storage layout. Doing the 4x4 multiply element-by-element eliminates any chance
  // of Slang's storage-layout assumption disagreeing with CPU Matrix4 column-major.
  // (Empirically Slang reads CPU's column-major Matrix4 storage with correct
  // math semantics for both push-constant cb.objectToWorld AND structured-
  // buffer inputTransforms — verified by [SpawnGeomDiag.PIdump] dumps showing
  // sensible orthogonal/rotation columns.)
  // Read the instance-to-object transform (column-major float4x4)
  float4x4 instanceToObject = inputTransforms[cb.firstTransform + instanceIdx];

  // Extract all elements via [row][col] (math convention).
  const float o00 = cb.objectToWorld[0][0], o01 = cb.objectToWorld[0][1], o02 = cb.objectToWorld[0][2], o03 = cb.objectToWorld[0][3];
  const float o10 = cb.objectToWorld[1][0], o11 = cb.objectToWorld[1][1], o12 = cb.objectToWorld[1][2], o13 = cb.objectToWorld[1][3];
  const float o20 = cb.objectToWorld[2][0], o21 = cb.objectToWorld[2][1], o22 = cb.objectToWorld[2][2], o23 = cb.objectToWorld[2][3];
  const float o30 = cb.objectToWorld[3][0], o31 = cb.objectToWorld[3][1], o32 = cb.objectToWorld[3][2], o33 = cb.objectToWorld[3][3];
  const float i00 = instanceToObject[0][0], i01 = instanceToObject[0][1], i02 = instanceToObject[0][2], i03 = instanceToObject[0][3];
  const float i10 = instanceToObject[1][0], i11 = instanceToObject[1][1], i12 = instanceToObject[1][2], i13 = instanceToObject[1][3];
  const float i20 = instanceToObject[2][0], i21 = instanceToObject[2][1], i22 = instanceToObject[2][2], i23 = instanceToObject[2][3];
  const float i30 = instanceToObject[3][0], i31 = instanceToObject[3][1], i32 = instanceToObject[3][2], i33 = instanceToObject[3][3];

  // F = O * I — full 4x4 math product. Per-instance rotation/scale from
  // i2o (t31) is preserved end-to-end. Earlier this site ran a debug
  // experiment that forced i2o → translation-only, which collapsed BSP
  // tile orientations to identity and made tiles with non-axis-aligned
  // authored rotation render edge-on (most floor instances ended up
  // invisible — see [SpawnGeomDiag.PIdump]/[SpawnGeomDiag.VisibleSurf]
  // correlation showing 0/14, 4/9, 13/81 visibility for floor batches).
  // Reverted to the proper math product.
  const float f00 = o00*i00 + o01*i10 + o02*i20 + o03*i30;
  const float f01 = o00*i01 + o01*i11 + o02*i21 + o03*i31;
  const float f02 = o00*i02 + o01*i12 + o02*i22 + o03*i32;
  const float f03 = o00*i03 + o01*i13 + o02*i23 + o03*i33;
  const float f10 = o10*i00 + o11*i10 + o12*i20 + o13*i30;
  const float f11 = o10*i01 + o11*i11 + o12*i21 + o13*i31;
  const float f12 = o10*i02 + o11*i12 + o12*i22 + o13*i32;
  const float f13 = o10*i03 + o11*i13 + o12*i23 + o13*i33;
  const float f20 = o20*i00 + o21*i10 + o22*i20 + o23*i30;
  const float f21 = o20*i01 + o21*i11 + o22*i21 + o23*i31;
  const float f22 = o20*i02 + o21*i12 + o22*i22 + o23*i32;
  const float f23 = o20*i03 + o21*i13 + o22*i23 + o23*i33;
  // Row 3 of result is (0,0,0,1) for affine; not needed for VkTransformMatrixKHR.

  // Retain fullTransform for surface/normal writes below (unchanged semantics).
  float4x4 fullTransform = float4x4(
    float4(f00, f01, f02, f03),
    float4(f10, f11, f12, f13),
    float4(f20, f21, f22, f23),
    float4(0.0f, 0.0f, 0.0f, 1.0f));
  // Note: float4x4 ctor in HLSL/Slang takes rows in order, so M[0]=(f00..f03) row 0.

  // World translation = (f03, f13, f23) for affine — column 3 of math matrix.
  float3 worldPos = float3(f03, f13, f23);

  // Squared-distance cull (avoid sqrt in the common rejection case)
  float3 delta    = worldPos - cb.cameraPosition;
  float  distSq   = dot(delta, delta);
  float  radiusSq = cb.cullingRadius * cb.cullingRadius;

  bool visible = (distSq <= radiusSq);

  // Optional density fade: stochastically reject instances in the fade region.
  if (visible && cb.fadeStartRadius > 0.0 && distSq > cb.fadeStartRadius * cb.fadeStartRadius && cb.cullingRadius > cb.fadeStartRadius) {
    float dist       = sqrt(distSq);
    float fadeRange  = cb.cullingRadius - cb.fadeStartRadius;
    float fadeFactor = (dist - cb.fadeStartRadius) / fadeRange; // 0..1

    // Deterministic hash-based rejection (stable per instance, no flickering)
    uint  hash   = instanceIdx * 2654435761u; // Knuth multiplicative hash
    float rand01 = float(hash & 0xFFFFu) / 65535.0;

    if (rand01 < fadeFactor) {
      visible = false;
    }
  }

  // NV-DXVK [SceneCull] slice 9: the scene cull's verdict for this instance --
  // the same function the scene-cull pass runs over every CPU-owned TLAS entry,
  // over the template BLAS's object box under this instance's F. It replaces
  // the CPU loop's per-RtInstance test, which judged a whole batch by the
  // template box under the batch objectToWorld and so could not see where the
  // instances actually are. Inert unless rtx.sceneCull.enable (flags carry no
  // ACTIVE bit, the verdict reads UNTESTED).
  const uint sceneVerdict = sceneCullVerdict(float4(f00, f01, f02, f03), float4(f10, f11, f12, f13),
                                             float4(f20, f21, f22, f23),
                                             cb.sceneCullBoxMin, cb.sceneCullBoxMax,
                                             cb.sceneCullRecordFlags, cb.instanceMask);
  if (sceneCullVerdictCulls(sceneVerdict)) {
    visible = false;
  }
  if ((sceneCull.flags & SCENE_CULL_FLAG_ACTIVE) != 0u) {
    const uint verdictIdx = cb.sceneCullVerdictBase + instanceIdx;
    if (verdictIdx < sceneCull.verdictCount) {
      sceneCullVerdicts[verdictIdx] = sceneVerdict;
    }
    InterlockedAdd(sceneCullStats[SCENE_CULL_STATS_PI_BASE + sceneVerdict], 1u);
  }

  uint mask = visible ? cb.instanceMask : 0;

  const bool skipSurfaceWrites = (cb.flags & POINT_INSTANCER_CULLING_FLAG_SKIP_SURFACE_WRITES) != 0;
  const bool writeCulledSurfaces = (cb.flags & POINT_INSTANCER_CULLING_FLAG_WRITE_CULLED_SURFACES) != 0;

  // We need to write the first instance surface because it gets mapped across frames
  const bool writeSurface = !skipSurfaceWrites && (visible || instanceIdx == 0 || writeCulledSurfaces);

  // === Per-instance surface data: copy template and patch transforms ===

  if (writeSurface) {
    // per-instance surface index = baseSurfaceIndex + instanceIdx
    // Copy the template surface and then write instance transforms
    Surface surface = surfaceBuffer[cb.baseSurfaceIndex];

    float4x4 prevFull = mul(cb.prevObjectToWorld, instanceToObject);
    float3x3 normalMat = transpose(inverse((float3x3)fullTransform));

    surface.objectToWorld       = (mat4x3)fullTransform;
    surface.prevObjectToWorld   = (mat4x3)prevFull;
    surface.normalObjectToWorld = normalMat;

    surfaceBuffer[cb.baseSurfaceIndex + instanceIdx] = surface;
  }

  uint byteOffset = cb.instanceBufferOffset + instanceIdx * kVkAccelInstanceSize;

  // We still need to write the culled entries because the entry positions will move every frame
  // A null BLAS reference makes the instance inactive so the builder ignores the rest of the entry
  // Write the null references into the instance buffer at the offsets
  if (!visible) {
    instanceBuffer.Store(byteOffset + 48, 0u); // see below: instanceCustomIndex:24 | mask:8
    instanceBuffer.Store(byteOffset + 56, 0u); // see below: accelerationStructureReference (uint64LE)
    instanceBuffer.Store(byteOffset + 60, 0u);

    // Only the write census below still has to see a culled entry.
    if (cb.enableWriteCensus == 0) {
      return;
    }
  }

  uint perInstanceSurfaceIndex = cb.baseSurfaceIndex + instanceIdx;

  if (visible) {
  // VkTransformMatrixKHR is a 3x4 ROW-major matrix (3 rows, 4 cols, translation in col 3).
  // In HLSL/Slang, fullTransform[i] returns row i of the math matrix.
  // For a column-major affine matrix (project convention, see rtx_materials.h:177),
  // row i = (M(i,0), M(i,1), M(i,2), M(i,3)) — exactly what VkTransformMatrixKHR row i
  // needs. Write rows directly. The CPU transpose at rtx_accel_manager.cpp:835 reorders
  // BYTES (col-major→row-major) for memcpy; in the shader, accessing fullTransform[i]
  // already gives the math row, so no transpose is needed here.

  // Write VkTransformMatrixKHR rows from the explicit math elements computed above.
  // VkTransformMatrixKHR row i = (M[i][0], M[i][1], M[i][2], M[i][3]).
  // Row 0
  instanceBuffer.Store(byteOffset +  0, asuint(f00));
  instanceBuffer.Store(byteOffset +  4, asuint(f01));
  instanceBuffer.Store(byteOffset +  8, asuint(f02));
  instanceBuffer.Store(byteOffset + 12, asuint(f03));
  // Row 1
  instanceBuffer.Store(byteOffset + 16, asuint(f10));
  instanceBuffer.Store(byteOffset + 20, asuint(f11));
  instanceBuffer.Store(byteOffset + 24, asuint(f12));
  instanceBuffer.Store(byteOffset + 28, asuint(f13));
  // Row 2
  instanceBuffer.Store(byteOffset + 32, asuint(f20));
  instanceBuffer.Store(byteOffset + 36, asuint(f21));
  instanceBuffer.Store(byteOffset + 40, asuint(f22));
  instanceBuffer.Store(byteOffset + 44, asuint(f23));

  // instanceCustomIndex:24 | mask:8 — each instance gets its own surface index
  uint customIndexAndMask = (cb.customIndexFlags | (perInstanceSurfaceIndex & CUSTOM_INDEX_SURFACE_MASK)) | (mask << 24);
  instanceBuffer.Store(byteOffset + 48, customIndexAndMask);

  // instanceShaderBindingTableRecordOffset:24 | flags:8
  instanceBuffer.Store(byteOffset + 52, cb.sbtOffsetAndFlags);

  // accelerationStructureReference (uint64LE)
  instanceBuffer.Store(byteOffset + 56, cb.blasRefLo);
  instanceBuffer.Store(byteOffset + 60, cb.blasRefHi);
  }

  // NV-DXVK [PIWrite]: record what this thread actually wrote, keyed by the
  // SAME surfaceIndex [ResolveCensus] uses. Placed here, after every Store, so
  // it describes the entry that exists rather than the intent that produced it.
  //
  // Reading it against a NOTRAVERSED census line:
  //   piMaskPlus1 == 0  -> this shader never ran for that slot this frame. The
  //                        entry is whatever the CPU placeholder left, which is
  //                        mask=0 (see rtx_point_instancer_system.h step 1), so
  //                        the geometry is invisible because the dispatch that
  //                        was supposed to fill it did not happen. That is a
  //                        CPU-side batching bug, not a traversal one.
  //   piMaskPlus1 == 1  -> it ran and wrote mask 0. With culling force-disabled
  //                        the only way to get there is a non-finite distSq, so
  //                        check the DIST_NONFINITE flag next.
  //   piMaskPlus1 >  1  -> the entry has a live mask, so the instance IS in the
  //                        TLAS and the ray still missed it: look at BLASLO
  //                        (zero/stale acceleration structure) and at the
  //                        transform, not at masking.
  if (cb.enableWriteCensus != 0 && perInstanceSurfaceIndex < uint(COVERAGE_SURFACE_SLOTS))
  {
    const bool distFinite = !isnan(distSq) && !isinf(distSq);
    const bool posFinite  = !any(isnan(worldPos)) && !any(isinf(worldPos));

    uint flags = 0u;
    if (!distFinite)                        { flags |= COVERAGE_PIW_FLAG_DIST_NONFINITE; }
    if (!posFinite)                         { flags |= COVERAGE_PIW_FLAG_POS_NONFINITE; }
    if ((cb.blasRefLo | cb.blasRefHi) == 0) { flags |= COVERAGE_PIW_FLAG_BLASREF_ZERO; }
    if (mask != 0)                          { flags |= COVERAGE_PIW_FLAG_VISIBLE; }

    // 0xFFFFFFFF rather than 0 for a non-finite distance: 0 is a legitimate
    // reading (instance at the camera) and must not be confusable with garbage.
    const uint distOut = distFinite ? uint(min(sqrt(distSq), 4.0e9f)) : 0xFFFFFFFFu;

    InterlockedMax(SurfaceCoverageBuffer[COVERAGE_PIW_MASK_REGION   * uint(COVERAGE_SURFACE_SLOTS) + perInstanceSurfaceIndex], mask + 1u);
    InterlockedOr (SurfaceCoverageBuffer[COVERAGE_PIW_FLAGS_REGION  * uint(COVERAGE_SURFACE_SLOTS) + perInstanceSurfaceIndex], flags);
    InterlockedMax(SurfaceCoverageBuffer[COVERAGE_PIW_DIST_REGION   * uint(COVERAGE_SURFACE_SLOTS) + perInstanceSurfaceIndex], distOut);
    InterlockedMax(SurfaceCoverageBuffer[COVERAGE_PIW_BLASLO_REGION * uint(COVERAGE_SURFACE_SLOTS) + perInstanceSurfaceIndex], cb.blasRefLo);
  }
}
