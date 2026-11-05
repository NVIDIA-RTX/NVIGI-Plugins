# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Component packaging configuration for Stable Diffusion GGML plugins
# This file is imported by tools/packaging/package.py
# Component platforms default to win-x64; extend when adding targets (see ALL_PLATFORMS).

def get_components(externals):
    """
    Returns component definitions for this plugin.
    Args:
        externals: dict of external package definitions from main package.py (includes DEFAULT_COMPONENT_PLATFORMS, ALL_PLATFORMS).
    """
    # Vulkan and D3D12 are disabled for ARM64 in premake.lua.
    supported_platforms = externals['ALL_PLATFORMS']

    d3d12dlls = externals['d3d12dlls']
    
    sd_ext = [{"dep":"stable-diffusion-cpp", "target":"win-x64", "path":"external/stable_diffusion_cpp",
               "name":"sdcpp", "version":"41ede19_x64-windows", "host_platform":"windows-x86_64"},
 # NV_ARM64_BEGIN              
               {"dep":"stable-diffusion-cpp-arm64", "target":"win-arm64", "path":"external/stable_diffusion_cpp-arm64",
         "name":"sdcpp", "version":"41ede19_arm64-windows","host_platform":"windows-x86_64"},
# NV_ARM64_END
]

    sd_d3d12_ext = [{"dep":"stable-diffusion-cpp-d3d12", "target":"win-x64", "path":"external/stable_diffusion_cpp_d3d12",
                     "name":"sdcpp", "version":"41ede19_x64-windows_d3d12", "host_platform":"windows-x86_64"},
                     
                     # NV_ARM64_BEGIN
                     {"dep":"stable-diffusion-cpp-d3d12-arm64", "target":"win-arm64", "path":"external/stable_diffusion_cpp_d3d12-arm64",
                     "name":"sdcpp", "version":"41ede19_arm64-windows_d3d12", "host_platform":"windows-x86_64"},
                     # NV_ARM64_END 
                     ]

    nvapi_ext = [
        {"dep":"nvapi", "target":"all", "path":"external/nvapi",
         "name":"nvapi", "version":"r615-dev","host_platform":"windows-x86_64"}
    ]

    components = {
        'sd.ggml.cuda': {
            'platforms': externals['ALL_PLATFORMS'],
            'sharedlib': ['nvigi.plugin.sd.ggml.cuda'],
            'includes': ['source/plugins/nvigi.sd/nvigi_sd.h'],
            'sources': ['plugins/nvigi.sd/nvigi_sd.h', 'plugins/nvigi.sd/ggml', 'shared'],
            'externals': [externals['nlohmann_json_ext'], sd_ext, externals['cuda_ext']],
            'premake': 'source/plugins/nvigi.sd/ggml/premake.lua',
            'models': ['nvigi.plugin.sd.ggml'],
        },
        'sd.ggml.vk': {
            'platforms': supported_platforms,
            'sharedlib': ['nvigi.plugin.sd.ggml.vk'],
            'includes': ['source/plugins/nvigi.sd/nvigi_sd.h'],
            'sources': ['plugins/nvigi.sd/nvigi_sd.h', 'plugins/nvigi.sd/ggml'],
            'externals': [externals['vulkan_ext'], externals['nlohmann_json_ext'], sd_ext],
            'premake': 'source/plugins/nvigi.sd/ggml/premake.lua',
            'models': ['nvigi.plugin.sd.ggml'],
        },
        'sd.ggml.d3d12': {
            'platforms': supported_platforms,
            '3rdparty': d3d12dlls,
            'sharedlib': ['nvigi.plugin.sd.ggml.d3d12'],
            'includes': ['source/plugins/nvigi.sd/nvigi_sd.h'],
            'sources': ['plugins/nvigi.sd/nvigi_sd.h', 'plugins/nvigi.sd/ggml'],
            'externals': [externals['nlohmann_json_ext'], sd_ext, externals['agility_sdk_ext']],
            'externals_private': [externals['agility_sdk_redist_ext'], sd_d3d12_ext, nvapi_ext, externals['dxc_redist_ext']],
            'premake': 'source/plugins/nvigi.sd/ggml/premake.lua',
            'models': ['nvigi.plugin.sd.ggml'],
        }
    }
    
    return components
