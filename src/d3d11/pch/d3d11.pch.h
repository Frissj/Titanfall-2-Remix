#pragma once

// Precompiled header of the D3D11 front end. Only renderer headers that are also in
// ../../dxvk/pch/dxvk.pch.h belong here. A D3D11 header would make every live patch
// that touches it need a full build, see refuse_changed_shared_headers in live_patch.py.

#include "../../dxvk/dxvk_device.h"
#include "../../dxvk/dxvk_objects.h"
#include "../../dxvk/rtx_render/rtx_options.h"
#include "../../dxvk/rtx_render/rtx_types.h"
#include "../../dxvk/rtx_render/rtx_materials.h"
