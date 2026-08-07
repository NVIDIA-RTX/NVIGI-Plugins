-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

group "plugins/tts"

-- ============================================================================
-- CUDA Backend
-- ============================================================================
project "nvigi.plugin.tts.chatterbox-ggml.cuda"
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
	targetdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.buildcfg}_%{cfg.platform}")
	objdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.buildcfg}_%{cfg.platform}")		
	pluginBasicSetup("tts/chatterbox")

	files { 
		"./**.h",
		"./**.cpp",
		"./**.hh",
		"./**.cc",
	}
	defines {
		"GGML_USE_CUDA=1",
	}

	vpaths { ["impl"] = {"./**.h", "./**.cpp", "./**.hh", "./**.cc"}}
	
	includedirs {coresdkdir .. "source/utils/nvigi.ai"}
	includedirs {ROOT .. "source/plugins/nvigi.tts/chatterbox"}

	filter {"system:windows", "platforms:x64"}
		includedirs {
			externaldir .. "chatterbox/include",
			externaldir .. "cuda/include/nvtx3",
			externaldir .. "cuda/include",
		}
		libdirs {
			externaldir .."cuda//lib/x64",
			externaldir .."chatterbox/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug/gpu\", \"RelWithDebInfo/gpu\")}",
		}
		links { "cuda.lib", "cudart.lib", "cublas.lib"}
	filter {}

-- NV_ARM64_BEGIN
	filter { "platforms:ARM64" }
		includedirs {
			externaldir .. "chatterbox-arm64/include",
			externaldir .. "cuda-arm64/include/nvtx3",
			externaldir .. "cuda-arm64/include",
		}
		libdirs {
			externaldir .."cuda-arm64/lib/arm64",
			externaldir .."chatterbox-arm64/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug/gpu\", \"RelWithDebInfo/gpu\")}",
		}
		links { "cuda.lib", "cudart.lib", "cublas.lib"}
	filter {}
-- NV_ARM64_END

	links { 
		"chatterbox.lib",
		"common.lib",
		"cpp-httplib.lib",
		"ggml.lib",
		"ggml-base.lib",
		"ggml-cuda.lib",
		"ggml-cpu.lib",
		"llama.lib",
	}

-- ============================================================================
-- Vulkan Backend
-- Uses ggml_set_vk_params() to inject app's Vulkan context for CIG support
-- ============================================================================
project "nvigi.plugin.tts.chatterbox-ggml.vk"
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
	targetdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.buildcfg}_%{cfg.platform}")
	objdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.buildcfg}_%{cfg.platform}")		
	pluginBasicSetup("tts/chatterbox")

	files { 
		"./**.h",
		"./**.cpp",
		"./**.hh",
		"./**.cc",
	}
	defines {
		"GGML_USE_VULKAN=1",
	}

	vpaths { ["impl"] = {"./**.h", "./**.cpp", "./**.hh", "./**.cc"}}
	
	includedirs {coresdkdir .. "source/utils/nvigi.ai"}
	includedirs {ROOT .. "source/plugins/nvigi.tts/chatterbox"}

	filter {"system:windows", "platforms:x64"}
		includedirs {
			externaldir .. "chatterbox/include",
			externaldir .. "vulkanSDK/include",
		}
		libdirs {
			externaldir .."vulkanSDK/Lib",
			externaldir .."chatterbox/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug/vk\", \"RelWithDebInfo/vk\")}",
		}
		links { "vulkan-1.lib"}
	filter {}

-- NV_ARM64_BEGIN
	filter { "system:windows", "platforms:ARM64" }
		includedirs {
			externaldir .. "chatterbox-arm64/include",
			externaldir .. "vulkanSDK/include",
		}
		libdirs {
			externaldir .. "vulkanSDK/Lib-ARM64",
			externaldir .. "chatterbox-arm64/lib/".."%{iif(cfg.buildcfg:startswith(\"Debug\"), \"Debug/vk\", \"RelWithDebInfo/vk\")}",
		}
		links { "vulkan-1.lib"}
	filter {}
-- NV_ARM64_END

	links { 
		"chatterbox.lib",
		"common.lib",
		"cpp-httplib.lib",
		"ggml.lib",
		"ggml-base.lib",
		"ggml-vulkan.lib",
		"ggml-cpu.lib",
		"llama.lib",
	}

-- ============================================================================
-- D3D12 Backend (Windows only)
-- Shares DX context with application, supports global scheduling priority
-- ============================================================================

group ""
