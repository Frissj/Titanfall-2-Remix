/*
* Copyright (c) 2021-2026, NVIDIA CORPORATION. All rights reserved.
*
* SPDX-License-Identifier: MIT
*/
#pragma once

#include <memory>

#include "rtx_types.h"

// Reads the game's meshes from the game's own buffers.
//
// Remix reads a draw's vertices and indices at the end of the frame, after the game may already
// have overwritten them. The game does so rarely: nearly every mesh is uploaded once and drawn for
// minutes. So a draw only announces what it will read. A copy is made when the game is about to
// overwrite a range that is still to be read, just before the write, and only of that range.
//
// Everything but isProtected() runs in the order of the command stream, which is the one place
// where draws, uploads and the command lists of other threads appear in the order they happen in.
namespace dxvk::geometrysource {

  struct Range {
    Rc<DxvkBuffer> buf;
    VkDeviceSize   off = 0;
    VkDeviceSize   len = 0;
    int8_t         vtxGroup = -1;   // GeometryCapture::vertex index, or -1 for the indices
  };

  // Keeps a range as it is now for this draw, until release().
  void protect(DxvkContext* ctx, uint32_t frameId, const std::shared_ptr<RasterGeometry::GeometryCapture>& draw, const Range& range);

  // Whether a write to the buffer has to call saveBeforeWrite() first.
  bool isProtected(const Rc<DxvkBuffer>& buffer);

  // Copies what the write would destroy. Not inside a render pass.
  void saveBeforeWrite(DxvkContext* ctx, const Rc<DxvkBuffer>& buffer, VkDeviceSize offset, VkDeviceSize size);

  // Makes this frame's uploads visible to Remix's reads. Once per frame is enough.
  void makeUploadsReadable(DxvkContext* ctx, uint32_t frameId);

  // The frame's meshes have been read.
  void release();

}
