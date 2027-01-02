// Fills each cell of the lamp grid with lamps drawn by how much light they can bring there, and the chance of each.
// A hit then picks any slot of its cell. The chances are exact, so the grid changes the noise and not the light.

#include "rtx/pass/rtxpt/rtxpt_args.h"
#include "rtx/pass/rtxpt/rtxpt_lamp.slangh"
#include "rtx/external/rtxpt/PathTracer/Utils/NoiseAndSequences.hlsli"

layout(binding = RTXPT_LAMP_GRID_BINDING_CONSTANTS)
ConstantBuffer<RtxptArgs> args;

layout(binding = RTXPT_LAMP_GRID_BINDING_LIGHTS)
StructuredBuffer<MemoryPolymorphicLight> lights;

layout(binding = RTXPT_LAMP_GRID_BINDING_OUTPUT)
RWStructuredBuffer<uint2> LampGrid;

// About how much light the lamp brings to the cell. 0 only if it reaches no point of it.
// Not the most it can bring to any point: next to a lamp that is thousands of times what the others bring, so one lamp behind
// a wall took all slots of its cell and left the cell black.
float lampWeight(const uint lamp, const float3 cellCenter, const float cellRadius)
{
  const MemoryPolymorphicLight light = lights[args.lampOffset + lamp];
  const uint mode = lampMode(light);
  const float3 toLamp = asfloat(light.data0.xyz) - cellCenter;
  const float distance2 = dot(toLamp, toLamp);
  const float away = sqrt(distance2);
  const float near = max(away - cellRadius, 0.0f);
  if (mode == 0 || near >= lampRange(light))
  {
    return 0.0f;
  }
  float fade = lampFade(light, near * near);
  if ((mode & 2) != 0)
  {
    // One over the squared distance, whose average in a ball around the lamp is that at a third of the squared radius
    fade *= (near * near + 1.0f) / (max(distance2, cellRadius * cellRadius / 3.0f) + 1.0f);
  }
  if ((mode & 4) != 0 && away > cellRadius)
  {
    // The spot of lampLight, at the point of the cell that is nearest to its axis
    const float3 axis = asfloat(light.data2.xyz);
    const float steep = length(axis);
    const float cosine = clamp(dot(axis, toLamp) / max(steep * away, 1e-6f), -1.0f, 1.0f);
    const float sineCell = cellRadius / away;
    const float cosineCell = sqrt(1.0f - sineCell * sineCell);
    const float best = cosine >= cosineCell ? 1.0f : cosine * cosineCell + sqrt(1.0f - cosine * cosine) * sineCell;
    const float spot = saturate(asfloat(light.data2.w) + steep * best);
    if (spot == 0.0f)
    {
      return 0.0f;
    }
    fade *= spot + f16tof32(light.data3.x >> 16) * (spot * spot - spot);
  }
  // The small part keeps a lamp whose fade is not at its highest at the near point.
  return dot(logLuv32ToRadiance(light.data1.x), float3(0.2126f, 0.7152f, 0.0722f)) * (max(fade, 0.0f) + 1e-6f);
}

// The lamps that reach this group's block of 4^3 cells. ponytail: lamps beyond 4096 in one block are left out.
#define MAX_BLOCK_LAMPS 4096
groupshared uint s_lampCount;
groupshared uint s_lamps[MAX_BLOCK_LAMPS];

// For one cell of the coarsest level. Those see almost every lamp in the level, so a whole group shares the work:
// 64 such cells in one group took 0.65 ms, because the GPU waited for a few very long loops.
groupshared float s_sums[64];
groupshared uint2 s_picks[RTXPT_LAMP_GRID_SLOTS];

void fillFarCell(const uint cellInLevel, const uint thread)
{
  const uint width = RTXPT_LAMP_GRID_WIDTH;
  const uint level = RTXPT_LAMP_GRID_LEVELS - 1;
  const uint3 coord = uint3(cellInLevel, cellInLevel / width, cellInLevel / (width * width)) % width;
  const uint cell = gridIndex(coord, level);
  const float cellSize = gridCellSize(level);
  const float3 cellCenter = gridCenter(args.cameraPosition, level) + (float3(coord) + 0.5f - 0.5f * float(width)) * cellSize;
  const float cellRadius = cellSize * 0.8661f;

  float sum = 0.0f;
  for (uint i = thread; i < args.lampCount; i += 64)
  {
    sum += lampWeight(i, cellCenter, cellRadius);
  }
  s_sums[thread] = sum;
  if (thread < RTXPT_LAMP_GRID_SLOTS)
  {
    s_picks[thread] = uint2(args.lampOffset, 0);
  }
  GroupMemoryBarrierWithGroupSync();

  // The lamps of the threads before this one come before its own. The marks are those of main.
  float total = 0.0f;
  float before = 0.0f;
  for (uint i = 0; i < 64; i++)
  {
    before = i == thread ? total : before;
    total += s_sums[i];
  }
  if (s_sums[thread] > 0.0f)
  {
    const float offset = Hash32ToFloat(Hash32Combine(Hash32(cell), args.frameIdx));
    uint slot = 0;
    while (slot < RTXPT_LAMP_GRID_SLOTS && (float(slot) + offset) * total < before * float(RTXPT_LAMP_GRID_SLOTS))
    {
      slot++;
    }
    for (uint i = thread; i < args.lampCount && slot < RTXPT_LAMP_GRID_SLOTS; i += 64)
    {
      const float weight = lampWeight(i, cellCenter, cellRadius);
      before += weight;
      while (slot < RTXPT_LAMP_GRID_SLOTS && (float(slot) + offset) * total < before * float(RTXPT_LAMP_GRID_SLOTS))
      {
        s_picks[slot] = uint2(args.lampOffset + i, asuint(weight / total));
        slot++;
      }
    }
  }
  GroupMemoryBarrierWithGroupSync();
  if (thread < RTXPT_LAMP_GRID_SLOTS)
  {
    LampGrid[cell * RTXPT_LAMP_GRID_SLOTS + thread] = s_picks[thread];
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint groupIndex : SV_GroupID, uint thread : SV_GroupIndex)
{
  const uint width = RTXPT_LAMP_GRID_WIDTH;
  const uint blocks = width / 4;
  const uint level = groupIndex / (blocks * blocks * blocks);
  if (level >= RTXPT_LAMP_GRID_LEVELS - 1)
  {
    fillFarCell(groupIndex - RTXPT_LAMP_GRID_BLOCKS, thread);
    return;
  }
  const float cellSize = gridCellSize(level);
  const float3 center = gridCenter(args.cameraPosition, level);
  const uint3 block = uint3(groupIndex, groupIndex / blocks, groupIndex / (blocks * blocks)) % blocks;
  const uint3 coord = block * 4 + uint3(thread, thread / 4, thread / 16) % 4;
  const uint cell = gridIndex(coord, level);
  const float3 blockCenter = center + (float3(block * 4) + 2.0f - 0.5f * float(width)) * cellSize;
  const float3 cellCenter = center + (float3(coord) + 0.5f - 0.5f * float(width)) * cellSize;
  const float cellRadius = cellSize * 0.8661f;

  if (thread == 0)
  {
    s_lampCount = 0;
  }
  GroupMemoryBarrierWithGroupSync();
  for (uint i = thread; i < args.lampCount; i += 64)
  {
    if (lampWeight(i, blockCenter, cellRadius * 4.0f) > 0.0f)
    {
      uint slot;
      InterlockedAdd(s_lampCount, 1, slot);
      if (slot < MAX_BLOCK_LAMPS)
      {
        s_lamps[slot] = i;
      }
    }
  }
  GroupMemoryBarrierWithGroupSync();
  const uint lampCount = min(s_lampCount, MAX_BLOCK_LAMPS);

  float total = 0.0f;
  for (uint i = 0; i < lampCount; i++)
  {
    total += lampWeight(s_lamps[i], cellCenter, cellRadius);
  }

  // Evenly spaced marks along the weights, all moved by one random amount.
  const float offset = Hash32ToFloat(Hash32Combine(Hash32(cell), args.frameIdx));
  float sum = 0.0f;
  uint slot = 0;
  for (uint i = 0; i < lampCount && slot < RTXPT_LAMP_GRID_SLOTS && total > 0.0f; i++)
  {
    const float weight = lampWeight(s_lamps[i], cellCenter, cellRadius);
    sum += weight;
    while (slot < RTXPT_LAMP_GRID_SLOTS && (float(slot) + offset) * total < sum * float(RTXPT_LAMP_GRID_SLOTS))
    {
      LampGrid[cell * RTXPT_LAMP_GRID_SLOTS + slot] = uint2(args.lampOffset + s_lamps[i], asuint(weight / total));
      slot++;
    }
  }
  for (; slot < RTXPT_LAMP_GRID_SLOTS; slot++)
  {
    LampGrid[cell * RTXPT_LAMP_GRID_SLOTS + slot] = uint2(args.lampOffset, 0);
  }
}
