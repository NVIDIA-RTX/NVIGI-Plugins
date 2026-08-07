-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

group "plugins/sd"

local external_dir_sd = externaldir .. "stable_diffusion_cpp"

project "nvigi.plugin.sd.ggml.cuda"
    if premakeX64Targets() then
        filter { "platforms:x64" }
            kind "SharedLib"
        filter {}
    end

    pluginBasicSetup("sd/ggml")
    
    defines {
        "GGML_USE_CUDA=1",
        "GGML_USE_CUBLAS=1"
    }

    vectorextensions "AVX2"
    
    files {
        "../*.h",
        "*.h",
        "*.cpp"
    }
    
    includedirs {
        external_dir_sd .. "/include",
        external_dir_sd .. "/ggml/include",
        externaldir .. "cuda/include",
        coresdkdir .. "source/utils/nvigi.ai",
        coresdkdir .. "source/plugins/nvigi.hwi/cuda",
        ROOT .. "source/plugins/nvigi.sd/"
    }
    
    vpaths { ["impl"] = {"../*.h", "./*.h", "./*.cpp" }}

    -- some 3rd party libs (ggml) do not compile without it in production mode when security flags are set
    filter {"system:windows","configurations:Production"}
        defines {"_SILENCE_ALL_CXX17_DEPRECATION_WARNINGS"} 
    filter{}

    filter {"system:windows"}
        libdirs {
            external_dir_sd .. "/cuda/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}",
            externaldir .. "cuda/lib/x64"
        }

        links {"cuda.lib", "cublas.lib"}

        links {
            "stable-diffusion.lib",
            "ggml.lib",
            "ggml-base.lib",
            "ggml-cpu.lib",
            "ggml-cuda.lib"
        }
    filter {}
    
    add_cuda_dependencies()

project "nvigi.plugin.sd.ggml.vk"
    if premakeX64Targets() then
        filter { "platforms:x64" }
            kind "SharedLib"
        filter {}
    end

    pluginBasicSetup("sd/ggml")
    
    defines {
        "GGML_USE_VULKAN=1"
    }

    vectorextensions "AVX2"
    
    files {
        "../*.h",
        "*.h",
        "*.cpp"
    }
    
    includedirs {
        external_dir_sd .. "/include",
        external_dir_sd .. "/ggml/include",
        coresdkdir .. "source/utils/nvigi.ai",
        ROOT .. "source/plugins/nvigi.sd/",
        externaldir .. "vulkanSDK/include"
    }
    
    vpaths { ["impl"] = {"../*.h", "./*.h", "./*.cpp" }}

    -- some 3rd party libs (ggml) do not compile without it in production mode when security flags are set
    filter {"system:windows","configurations:Production"}
        defines {"_SILENCE_ALL_CXX17_DEPRECATION_WARNINGS"} 
    filter{}

    filter {"system:windows"}
        libdirs {
            externaldir .. "vulkanSDK/Lib",
            external_dir_sd .. "/vulkan/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}"
        }
        links {
            "stable-diffusion.lib",
            "ggml.lib",
            "ggml-base.lib",
            "ggml-cpu.lib",
            "ggml-vulkan.lib",
            "vulkan-1.lib"
        }
    filter {}

