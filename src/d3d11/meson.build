d3d11_res = wrc_generator.process('version.rc')

dxgi_common_src = [
  '../dxgi/dxgi_format.cpp',
  '../dxgi/dxgi_monitor.cpp',
  '../dxgi/dxgi_swapchain.cpp',
]

d3d11_src = [
  'd3d11_annotation.cpp',
  'd3d11_blend.cpp',
  'd3d11_buffer.cpp',
  'd3d11_class_linkage.cpp',
  'd3d11_cmdlist.cpp',
  'd3d11_context.cpp',
  'd3d11_context_def.cpp',
  'd3d11_context_ext.cpp',
  'd3d11_context_imm.cpp',
  'd3d11_cuda.cpp',
  'd3d11_depth_stencil.cpp',
  'd3d11_device.cpp',
  'd3d11_gdi.cpp',
  'd3d11_initializer.cpp',
  'd3d11_input_layout.cpp',
  'd3d11_interop.cpp',
  'd3d11_options.cpp',
  'd3d11_query.cpp',
  'd3d11_rasterizer.cpp',
  'd3d11_resource.cpp',
  'd3d11_rtx.cpp',
  'd3d11_sampler.cpp',
  'd3d11_shader.cpp',
  'd3d11_vs_classifier.cpp',
  'd3d11_state.cpp',
  'd3d11_state_object.cpp',
  'd3d11_swapchain.cpp',
  'd3d11_texture.cpp',
  'd3d11_util.cpp',
  'd3d11_video.cpp',
  'd3d11_view_dsv.cpp',
  'd3d11_view_rtv.cpp',
  'd3d11_view_srv.cpp',
  'd3d11_view_uav.cpp',
]

# Built into the DLL itself, without the precompiled header: the entry points, and
# files that do not include the renderer.
d3d11_dll_src = [
  'd3d11_enums.cpp',
  'd3d11_main.cpp',
  'd3d11_multithread.cpp',
  'tf2_engine_cvars.cpp',
]

d3d11_shaders = files([
  'shaders/d3d11_video_blit_frag.frag',
  'shaders/d3d11_video_blit_vert.vert',
])

d3d11_rtx_include_path = include_directories('../dxvk', '../../public/include')

# Live C++ patching (d3d11_livepp.h). On when livepp_path.txt at the repo root,
# which is git-ignored, holds the path of a Live++ installation. A file and not a
# meson option: build-remixDx11-release.bat wipes the build directory when
# `meson configure` rejects an option it does not know yet.
#
# Its own static library so that the define rebuilds one file, not all of d3d11.
# The link flags are the ones Live++ documents; x64 needs no compiler flag
# beyond the /Zi a release build already has.
livepp_args = []
livepp_inc = []
livepp_link_args = []
livepp_path_file = meson.project_source_root() / 'livepp_path.txt'
if dxvk_is_msvc and fs.is_file(livepp_path_file)
  livepp_path = fs.read(livepp_path_file).strip()
  if not fs.is_file(livepp_path / 'API/x64/LPP_API_x64_CPP.h')
    error('livepp_path.txt does not name a Live++ installation: ' + livepp_path)
  endif
  livepp_args = [ '-DREMIX_LIVEPP_PATH=L"' + livepp_path + '"' ]
  livepp_inc = [ include_directories(livepp_path / 'API/x64') ]
  # These override the /OPT:REF and /OPT:ICF from the release flags, hence
  # /WX:NO. /DEBUG without /OPT:REF turns incremental linking on, hence the
  # explicit /INCREMENTAL:NO.
  livepp_link_args = [ '/DEBUG:FULL', '/FUNCTIONPADMIN', '/OPT:NOREF', '/OPT:NOICF', '/INCREMENTAL:NO', '/WX:NO' ]
  message('Live++ code patching enabled: ' + livepp_path)
endif

d3d11_livepp_lib = static_library('d3d11_livepp', 'd3d11_livepp.cpp',
  cpp_args            : livepp_args,
  include_directories : [ dxvk_include_path ] + livepp_inc,
  override_options    : ['cpp_std='+dxvk_cpp_std])

# A library of its own because of the precompiled header. With one, all files of a
# target write their debug info to the PDB named after the target, and for the DLL
# that is the d3d11.pdb the linker writes too.
d3d11_core_lib = static_library('d3d11_core', d3d11_src,
    glsl_generator.process(d3d11_shaders),
  # /bigobj: d3d11_rtx.cpp has accumulated enough TF2 diagnostic /
  # camera-hook / VGUI infrastructure to exceed MSVC's default 65535
  # COFF-section limit per object file. /bigobj raises the cap. MSVC-
  # only flag; gated on the compiler argument syntax so a non-MSVC
  # build (clang-cl / mingw) wouldn't see an unknown flag.
  cpp_args            : meson.get_compiler('cpp').get_argument_syntax() == 'msvc' ? ['/bigobj'] : [],
  cpp_pch             : ['pch/d3d11.pch.h'],
  dependencies        : [ lib_dxgi, dxbc_dep, dxvk_dep, aftermath_dep ],
  include_directories : [ dxvk_include_path, dxvk_shader_include_path, usd_include_paths, d3d11_rtx_include_path ],
  override_options    : ['cpp_std='+dxvk_cpp_std])

d3d11_dll = shared_library('d3d11'+dll_ext, dxgi_common_src + d3d11_dll_src,
    d3d11_res, rtx_shaders_resource,
  name_prefix         : '',
  link_args           : [ usd_plugin_delay_load_args, '/DEPENDENTLOADFLAG:0x1100' ] + livepp_link_args,
  link_whole          : [ d3d11_core_lib ],
  link_with           : [ d3d11_livepp_lib ],
  dependencies        : [ lib_dxgi, dxbc_dep, dxvk_dep, aftermath_dep ],
  include_directories : [ dxvk_include_path, dxvk_shader_include_path, usd_include_paths, d3d11_rtx_include_path ],
  install             : true,
  vs_module_defs      : 'd3d11'+def_spec_ext,
  override_options    : ['cpp_std='+dxvk_cpp_std])

d3d11_dep = declare_dependency(
  link_with           : [ d3d11_dll ],
  include_directories : [ dxvk_include_path ])
