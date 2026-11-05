# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Component packaging configuration for the Stable Diffusion 3D sample."""


def get_components(externals):
    supported_platforms = externals['ALL_PLATFORMS']

    donut_prebuilt_ext = [
        {"dep": "donut_prebuilt", "target": "win-x64", "path": "external/donut",
         "name": "donut-prebuild-x86-x64", "version": "aa8412f-20250811_2",
         "host_platform": "windows-x86_64"},
# NV_ARM64_BEGIN
        {"dep": "donut_prebuilt_arm64", "target": "win-arm64", "path": "external/donut_arm64",
         "name": "donut-prebuild-x86-x66-arm64", "version": "aa8412f-20250811",
         "host_platform": "windows-x86_64"},
# NV_ARM64_END
    ]

    components = {
        '3d.sd': {
            'platforms': supported_platforms,
            'exes': ['nvigi.3d.sd'],
            'bin_extras': [('shaders', 'shaders')],
            'sources': [
                'samples/nvigi.3d.sd',
                'samples/shared/cxx_wrappers/core.hpp',
                'samples/shared/cxx_wrappers/d3d12.hpp',
                'samples/shared/cxx_wrappers/vulkan.hpp',
                'samples/shared/cxx_wrappers/sd/sd.hpp',
                'samples/nvigi.3d/src/NVIGISample.h',
                'samples/nvigi.3d/src/NVIGISample.cpp',
                'samples/nvigi.3d/src/RenderTargets.h',
                'samples/nvigi.3d/src/UIData.h',
                'samples/nvigi.3d/src/Vram.hpp',
                'samples/nvigi.3d/src/DeviceManagerOverride',
                'shared/nvigi_vulkan_occupancy_priority.h',
            ],
            'externals': [donut_prebuilt_ext, externals['nvtx_ext']],
            'premake': 'source/samples/nvigi.3d.sd/premake.lua',
            # Reuse the same Sponza scene and other renderer data as nvigi.3d.
            'data': ['nvigi.3d'],
        }
    }

    return components
