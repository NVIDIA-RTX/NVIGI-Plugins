# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#

# Component packaging configuration for TTS Chatterbox plugins
# This file is imported by tools/packaging/package.py
# CUDA/Vulkan/D3D12 components target ALL_PLATFORMS (win-x64 + win-arm64); arm64 rows are
# stripped for public builds via the NV_ARM64_BEGIN/END markers below.

def get_components(externals):
    """
    Returns component definitions for this plugin.
    Args:
        externals: dict of external package definitions from main package.py (includes DEFAULT_COMPONENT_PLATFORMS, ALL_PLATFORMS).
    """
    supported_platforms = externals['ALL_PLATFORMS']

    cuptiDlls = externals['cuptiDlls']
    cudaDlls = externals['cudaDlls']
    d3d12dlls = externals['d3d12dlls']
    agilityDlls = externals['agilityDlls']

    # Packman rows for this plugin family.
    chatterbox_cpp_ext = [
        {"dep":"chatterbox_cpp_win64", "target":"win-x64", "path":"external/chatterbox",
         "name":"chatterbox_cpp_win64", "version":"1c2698df", "host_platform":"windows-x86_64"},
# NV_ARM64_BEGIN
        {"dep":"chatterbox_cpp_win64", "target":"win-arm64", "path":"external/chatterbox-arm64",
         "name":"chatterbox_cpp_win_arm64", "version":"e24dc21f", "host_platform":"windows-x86_64"},
# NV_ARM64_END
    ]

    chatterbox_d3d12_ext = [
        {"dep":"chatterbox_d3d12_win64", "target":"win-x64", "path":"external/chatterbox-d3d12",
         "name":"chatterbox_d3d12_win64", "version":"1c2698df", "host_platform":"windows-x86_64"},
# NV_ARM64_BEGIN
        {"dep":"chatterbox_d3d12_win64", "target":"win-arm64", "path":"external/chatterbox-d3d12-arm64",
         "name":"chatterbox_d3d12_win_arm64", "version":"e24dc21f", "host_platform":"windows-x86_64"},
# NV_ARM64_END
    ]

    # nvapi (D3D12 backend dispatches CUDA via NvAPI_D3D12_*); matches the row in nvigi.gpt/ggml/package.py.
    nvapi_ext = [
        {"dep":"nvapi", "target":"win-x64", "path":"external/nvapi",
         "name":"nvapi", "version":"r575-public-windows-x86_64", "host_platform":"windows-x86_64"},
# NV_ARM64_BEGIN
        # dep name/path must match nvigi.gpt/ggml/package.py exactly; the generator
        # aborts if two different deps resolve to the same linkPath (external/nvapi-arm64).
        {"dep":"nvapi_arm64", "target":"win-arm64", "path":"external/nvapi-arm64",
         "name":"nvapi_internal_x64_aarch64", "version":"580.87", "host_platform":"windows-x86_64"},
# NV_ARM64_END
    ]

    chatterbox_tts_dlls_cuda = {'win-x64': cuptiDlls['win-x64'] + cudaDlls['win-x64'],
# NV_ARM64_BEGIN
        'win-arm64': cuptiDlls['win-arm64'] + cudaDlls['win-arm64'],
# NV_ARM64_END
    }

    INCLUDES = ['source/plugins/nvigi.tts/nvigi_tts_chatterbox.h']
    SOURCES = ['plugins/nvigi.tts/nvigi_tts_chatterbox.h', 'plugins/nvigi.tts/chatterbox']
    MODELS = ['nvigi.plugin.tts.chatterbox-ggml']
    DATA = ['nvigi.tts/chatterbox/spk_emb',
            'nvigi.tts/chatterbox/voice_cloning']
    # Turbo (English) and Multilingual (23 langs).
    PUBLIC_MODELS = ['{019BD494-0D97-7223-B9D5-C9286933B8B7}', '{A60EB5CF-9551-4B86-865B-CDC3CDBE61C4}']
    PREMAKE = 'source/plugins/nvigi.tts/chatterbox/premake.lua'

    components = {
        'tts.chatterbox-ggml.cuda': {
            'platforms': supported_platforms,
            '3rdparty': chatterbox_tts_dlls_cuda,
            'sharedlib': ['nvigi.plugin.tts.chatterbox-ggml.cuda'],
            'includes': INCLUDES,
            'sources': SOURCES,
            'models': MODELS,
            'data': DATA,
            'public_models': PUBLIC_MODELS,
            'externals': [externals['nlohmann_json_ext'], externals['cuda_ext'], externals['cig_scheduler_settings_ext'], chatterbox_cpp_ext, externals['nvtx_ext']],
            'premake': PREMAKE,
        },
        'tts.chatterbox-ggml.vk': {
            'platforms': supported_platforms,
            'sharedlib': ['nvigi.plugin.tts.chatterbox-ggml.vk'],
            'includes': INCLUDES,
            'sources': SOURCES,
            'models': MODELS,
            'data': DATA,
            'public_models': PUBLIC_MODELS,
            'externals': [externals['nlohmann_json_ext'], externals['vulkan_ext'], chatterbox_cpp_ext, externals['nvtx_ext']],
            'premake': PREMAKE,
        },
        'tts.chatterbox-ggml.d3d12': {
            'platforms': supported_platforms,
            '3rdparty': d3d12dlls,
            '3rdparty_private': agilityDlls,
            'sharedlib': ['nvigi.plugin.tts.chatterbox-ggml.d3d12'],
            'includes': INCLUDES,
            'sources': SOURCES,
            'models': MODELS,
            'data': DATA,
            'public_models': PUBLIC_MODELS,
            'externals': [externals['nlohmann_json_ext'], externals['agility_sdk_ext'], externals['nvtx_ext']],
            'externals_private': [externals['agility_sdk_redist_ext'], nvapi_ext, externals['dxc_redist_ext'], chatterbox_d3d12_ext],
            'premake': PREMAKE,
        },
    }

    return components
