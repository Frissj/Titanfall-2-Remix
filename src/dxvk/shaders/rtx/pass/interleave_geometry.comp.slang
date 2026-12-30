// NV-DXVK: touched to force slang recompile after interleave_geometry.h
// weight-clamp + zero-bone-gap-skip fix for TF2 skinned character spikes.
// v2: tightened validity check (all 3 rows unit-len + translation bounds)
//     and bone-0 fallback for vertices where all 3 weighted bones invalid.
// v3: SENTINEL diagnostic — verts with any invalid bone output at (+1e6,0,0)
//     so we can visually confirm the validity check is firing correctly.
// v4: UNIVERSAL fix — cluster-distance check. Reject bones whose T is >400
//     units from the centroid of the vertex's 3 bones. Catches foreign-
//     character bones sharing the t30 buffer without per-character tuning.
// v5: RIGOROUS rotation matrix check — reject bones whose 3 rows aren't
//     unit-length AND mutually perpendicular. Catches uninitialized gap-
//     slot garbage without heuristics, since random bit patterns almost
//     never produce a valid orthonormal rotation.
// v6: SCALE-TOLERANT rotation check — TF2 uses scaled bones for stretchy
//     animations. Check cross(r0,r1) is parallel to r2 with consistent
//     scale across rows (allows any S in [0.1, 10]). Plus bone-0 fallback
//     so invalid-pose verts collapse to character root, not bind pose.
/*
* Copyright (c) 2021-2024, NVIDIA CORPORATION. All rights reserved.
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
#include "interleave_geometry_indices.h"
#include "interleave_geometry.h"

// One dispatch for all the meshes of a batch. The table has their buffers as addresses. Both tables and some of the
// streams are in system memory, so a group mostly waits: with a dispatch per mesh hardly any two waited at the same time.
layout(binding = INTERLEAVE_GEOMETRY_BINDING_DRAWS)
StructuredBuffer<InterleaveGeometryDraw> draws;

layout(binding = INTERLEAVE_GEOMETRY_BINDING_GROUPS)
StructuredBuffer<InterleaveGeometryGroup> groups;

layout(push_constant)
ConstantBuffer<InterleaveGeometryPush> push;

[shader("compute")]
[numthreads(INTERLEAVE_GEOMETRY_GROUP_SIZE, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint thread : SV_GroupIndex)
{
  const InterleaveGeometryGroup group = groups[push.firstGroup + groupId.x];
  const uint idx = group.firstVertex + thread;
  const InterleaveGeometryDraw draw = draws[group.draw];
  if (idx >= draw.args.vertexCount)
  {
    return;
  }

  interleaver::interleave(idx, draw.output, draw.position, draw.normal, draw.texcoord, draw.color0, draw.boneMatrix, draw.boneIndex, draw.boneWeight, draw.texcoord1, draw.vguiTexcoord3, draw.vguiGlyphDims, draw.boneBase, draw.texcoordBounds, draw.args);
}
