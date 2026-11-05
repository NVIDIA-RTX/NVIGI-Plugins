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
-- NV_ARM64_BEGIN
	if _OPTIONS["arm64"] ~= nil then
		filter { "platforms:ARM64" }
			kind "SharedLib"
		filter {}
	end
-- NV_ARM64_END

    pluginBasicSetup("sd/ggml")
    
    defines {
        "GGML_USE_CUDA=1",
        "GGML_USE_CUBLAS=1"
    }

    filter { "platforms:x64" }
        vectorextensions "AVX2"
        includedirs {
            external_dir_sd .. "/include",
            external_dir_sd .. "/ggml/include"
        }
    filter {}

-- NV_ARM64_BEGIN
    filter { "platforms:ARM64" }
        includedirs {
            externaldir .. "stable_diffusion_cpp-arm64/include",
            externaldir .. "stable_diffusion_cpp-arm64/ggml/include"
        }
    filter {}
-- NV_ARM64_END
    
    files {
        "../*.h",
        "*.h",
        "*.cpp"
    }
    
    includedirs {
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

    filter {"system:windows", "platforms:x64"}
        libdirs {
            external_dir_sd .. "/cuda/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}",
            externaldir .. "cuda/lib/x64"
        }
    filter {}

-- NV_ARM64_BEGIN
    filter {"system:windows", "platforms:ARM64"}
        libdirs {
            externaldir .. "stable_diffusion_cpp-arm64/cuda/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}",
            externaldir .. "cuda/lib/arm64"
        }
        -- The ARM64 GGML libraries require the LLVM OpenMP runtime.
        links { "libomp.lib" }
    filter {}
-- NV_ARM64_END

    filter {"system:windows"}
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

-- NV_ARM64_BEGIN
	if _OPTIONS["arm64"] ~= nil then
		filter { "platforms:ARM64" }
			kind "SharedLib"
		filter {}
	end
-- NV_ARM64_END

    pluginBasicSetup("sd/ggml")
    
    defines {
        "GGML_USE_VULKAN=1"
    }

    filter {"system:windows", "platforms:x64"}
        vectorextensions "AVX2"
    filter{}
    
    files {
        "../*.h",
        "*.h",
        "*.cpp"
    }
    
-- NV_ARM64_BEGIN
    filter { "platforms:ARM64" }
        includedirs {
            externaldir .. "stable_diffusion_cpp-arm64/include",
            externaldir .. "stable_diffusion_cpp-arm64/ggml/include"
        }
    filter {}
-- NV_ARM64_END

    filter { "platforms:x64" }
        includedirs {
            external_dir_sd .. "/include",
            external_dir_sd .. "/ggml/include",
        }
    filter {}

    includedirs {
        coresdkdir .. "source/utils/nvigi.ai",
        ROOT .. "source/plugins/nvigi.sd/",
        externaldir .. "vulkanSDK/include"
    }
    
    vpaths { ["impl"] = {"../*.h", "./*.h", "./*.cpp" }}

    -- some 3rd party libs (ggml) do not compile without it in production mode when security flags are set
    filter {"system:windows","configurations:Production"}
        defines {"_SILENCE_ALL_CXX17_DEPRECATION_WARNINGS"} 
    filter{}

    filter {"system:windows", "platforms:x64"}
        libdirs {
            externaldir .. "vulkanSDK/Lib",
            external_dir_sd .. "/vulkan/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}"
        }
    filter {}

-- NV_ARM64_BEGIN
    filter {"system:windows", "platforms:ARM64"}
        libdirs {
            externaldir .. "stable_diffusion_cpp-arm64/vulkan/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug\", \"NotDebug\")}",
            externaldir .. "vulkanSDK/Lib-ARM64"
        }
        -- The ARM64 GGML libraries require the LLVM OpenMP runtime.
        links { "libomp.lib" }
    filter {}
-- NV_ARM64_END

    filter {"system:windows"}
        links {
            "stable-diffusion.lib",
            "ggml.lib",
            "ggml-base.lib",
            "ggml-cpu.lib",
            "ggml-vulkan.lib",
            "vulkan-1.lib"
        }
    filter {}

