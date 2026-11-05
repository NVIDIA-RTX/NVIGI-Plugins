-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

if os.istarget("windows") then

group "samples"

-- donut_dir = ROOT.."source/samples/nvigi.3d/opt-local-donut/_package/donut"
donut_dir = externaldir.."donut"
-- NV_ARM64_BEGIN
donut_dir_arm64 = externaldir.."donut_arm64"
-- NV_ARM64_END
local corePath = _SCRIPT_DIR

project "nvigi.3d"
	if premakeX64Targets() then
		filter { "platforms:x64" }
			kind "WindowedApp"
		filter {}
	end
-- NV_ARM64_BEGIN
	if _OPTIONS["arm64"] ~= nil then
		filter { "platforms:ARM64" }
			kind "WindowedApp"
		filter {}
	end
-- NV_ARM64_END

	targetdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.platform}/%{cfg.buildcfg}")
	objdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.platform}/%{cfg.buildcfg}")
	
	dependson {"gitVersion"}

	--floatingpoint "Fast"

	files {
		"./src/**.h",
		"./src/Vram.hpp",
		"./src/**.cpp",
		"./src/**.rc",
		coresdkdir .. "source/utils/**.h",
		-- Shared wrapper headers
		ROOT .. "source/samples/shared/cxx_wrappers/**.hpp",
	}

	defines {
		"USE_DX12",
		"USE_VULKAN",
		"NOMINMAX",
		"DONUT_WITH_DX11",
		"DONUT_WITH_DX12",
		"DONUT_WITH_VULKAN",
		"VK_USE_PLATFORM_WIN32_KHR",
		"DONUT_WITH_AFTERMATH=0",
		"DONUT_WITH_STREAMLINE=0",
		"MINMAX",
		"_CRT_SECURE_NO_WARNINGS",
		"DONUT_WITH_LZ4",
		"DONUT_WITH_MINIZ",
		"MINIZ_STATIC_DEFINE",
		"DONUT_WITH_TASKFLOW",
		"DONUT_WITH_TINYEXR",
		"DONUT_WITH_STATIC_SHADERS=0"
	}

	filter {"configurations:Debug"}
		defines {
			"_ITERATOR_DEBUG_LEVEL=1"
		}
	filter {}

	includedirs {coresdkdir .. "source/core/nvigi.api", coresdkdir .. "source/utils/nvigi.ai"}
	-- allows the sample to compile using include directives that match a packaged SDK
	includedirs {
		ROOT .. "source/plugins/nvigi.asr",
		ROOT .. "source/plugins/nvigi.gpt",
		ROOT .. "source/plugins/nvigi.tts",
		ROOT .. "source/shared",   -- vendor-neutral SDK headers (nvigi_perf.h, ...)
		ROOT .. "nvigi_core/source/plugins/nvigi.hwi/cuda",
		ROOT .. "nvigi_core/source/plugins/nvigi.hwi/common",
		-- Shared wrappers directory
		ROOT .. "source/samples/shared"
	}

	filter { "platforms:x64" }
		includedirs {
			donut_dir.."/include",
			donut_dir.."/nvrhi/include",
			donut_dir.."/thirdparty/glfw/include",
			donut_dir.."/thirdparty/imgui",
			donut_dir.."/thirdparty/taskflow",
			donut_dir.."/nvrhi/thirdparty/DirectX-Headers/include",
			donut_dir.."/nvrhi/thirdparty/Vulkan-Headers/include"
		}

		libdirs {
			donut_dir.."/%{cfg.buildcfg}",
			donut_dir.."/nvrhi/%{cfg.buildcfg}",
			donut_dir.."/thirdparty/%{cfg.buildcfg}",
			donut_dir.."/thirdparty/glfw/src/%{cfg.buildcfg}",
			donut_dir.."/thirdparty/miniz/%{cfg.buildcfg}",
			donut_dir.."/thirdparty/jsoncpp/src/lib_json/%{cfg.buildcfg}",
			donut_dir.."/ShaderMake/%{cfg.buildcfg}",
		}
	filter {}

	-- NV_ARM64_BEGIN
	filter { "platforms:ARM64" }
		includedirs {
			donut_dir_arm64.."/include",
			donut_dir_arm64.."/nvrhi/include",
			donut_dir_arm64.."/thirdparty/glfw/include",
			donut_dir_arm64.."/thirdparty/imgui",
			donut_dir_arm64.."/thirdparty/taskflow",
			donut_dir_arm64.."/nvrhi/thirdparty/DirectX-Headers/include",
			donut_dir_arm64.."/nvrhi/thirdparty/Vulkan-Headers/include"
		}

		libdirs {
			donut_dir_arm64.."/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/nvrhi/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/thirdparty/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/thirdparty/glfw/src/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/thirdparty/miniz/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/thirdparty/jsoncpp/src/lib_json/%{cfg.buildcfg}_%{cfg.platform}",
			donut_dir_arm64.."/ShaderMake/%{cfg.buildcfg}_%{cfg.platform}",
		}
	filter {}
	-- NV_ARM64_END

	links { 
		"donut_core.lib",
		"donut_render.lib",
		"donut_app.lib",
		"donut_engine.lib",
		"nvrhi.lib", 
		"nvrhi_d3d11.lib", 
		"nvrhi_d3d12.lib", 
		"nvrhi_vk.lib",
		"ShaderMakeBlob",
		"glfw3",
		"jsoncpp",
		"miniz",
		"imgui",
		"lz4",
		"dxgi",
		"dxguid",
		"d3d11",
		"d3d12"
	}
	filter {"system:windows"}
		vpaths { ["impl"] = {"./src/**.h","./src/**.cpp", }}
		vpaths { ["utils"] = {ROOT .. "source/utils/**.h",ROOT .. "source/utils/**.cpp", }}
		vpaths { ["shared"] = {ROOT .. "source/samples/shared/cxx_wrappers/**.hpp"}}
		links { "dsound.lib", "winmm.lib" }
	filter {}

	filter { "platforms:x64" }
		postbuildcommands {
		  '{COPYDIR} %{donut_dir}/shaders %{cfg.buildtarget.directory}/shaders',
		  '{COPYDIR} %{ROOT}/data/nvigi.test/nvigi.tts/chatterbox/spk_emb %{cfg.buildtarget.directory}/spk_emb'
		}
	filter {}
-- NV_ARM64_BEGIN
	filter { "platforms:ARM64" }
		postbuildcommands {
		  '{COPYDIR} %{donut_dir_arm64}/shaders %{cfg.buildtarget.directory}/shaders',
		  '{COPYDIR} %{ROOT}/data/nvigi.test/nvigi.tts/chatterbox/spk_emb %{cfg.buildtarget.directory}/spk_emb'
		}
	filter {}
-- NV_ARM64_END

group ""

end
