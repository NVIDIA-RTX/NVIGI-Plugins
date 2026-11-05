-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

if os.istarget("windows") then

group "samples"

local donut_dir = externaldir .. "donut"
-- NV_ARM64_BEGIN
local donut_dir_arm64 = externaldir.."donut_arm64"
-- NV_ARM64_END
local sample_dir = _SCRIPT_DIR
local shared_3d_src = ROOT .. "source/samples/nvigi.3d/src/"

project "nvigi.3d.sd"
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

	dependson { "gitVersion" }

	-- Keep the SD experience in this sample while compiling the generic Donut host
	-- directly from nvigi.3d. Do not pull in its main, UI, or NVIGI context.
	files {
		sample_dir .. "/src/**.h",
		sample_dir .. "/src/**.cpp",
		sample_dir .. "/src/**.rc",
		shared_3d_src .. "NVIGISample.h",
		shared_3d_src .. "NVIGISample.cpp",
		shared_3d_src .. "RenderTargets.h",
		shared_3d_src .. "UIData.h",
		shared_3d_src .. "Vram.hpp",
		shared_3d_src .. "DeviceManagerOverride/**.cpp",
		coresdkdir .. "source/utils/**.h",
		ROOT .. "source/samples/shared/cxx_wrappers/core.hpp",
		ROOT .. "source/samples/shared/cxx_wrappers/d3d12.hpp",
		ROOT .. "source/samples/shared/cxx_wrappers/vulkan.hpp",
		ROOT .. "source/samples/shared/cxx_wrappers/sd/sd.hpp",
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

	filter { "configurations:Debug" }
		defines { "_ITERATOR_DEBUG_LEVEL=1" }
	filter {}

	includedirs {
		sample_dir .. "/src",
		sample_dir .. "/src/external",
		shared_3d_src,
		ROOT .. "source/samples/shared",
		coresdkdir .. "source/core/nvigi.api",
		coresdkdir .. "source/utils/nvigi.ai",
		ROOT .. "source/plugins/nvigi.sd",
		ROOT .. "nvigi_core/source/plugins/nvigi.hwi/cuda",
		ROOT .. "nvigi_core/source/plugins/nvigi.hwi/common",
		ROOT,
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

	filter { "system:windows" }
		vpaths {
			["impl"] = { sample_dir .. "/src/**.h", sample_dir .. "/src/**.cpp" },
			["shared 3d"] = {
				shared_3d_src .. "NVIGISample.h",
				shared_3d_src .. "NVIGISample.cpp",
				shared_3d_src .. "RenderTargets.h",
				shared_3d_src .. "UIData.h",
				shared_3d_src .. "DeviceManagerOverride/**.cpp",
			},
			["utils"] = { ROOT .. "source/utils/**.h", ROOT .. "source/utils/**.cpp" },
			["shared"] = {
				ROOT .. "source/samples/shared/cxx_wrappers/core.hpp",
				ROOT .. "source/samples/shared/cxx_wrappers/d3d12.hpp",
				ROOT .. "source/samples/shared/cxx_wrappers/vulkan.hpp",
				ROOT .. "source/samples/shared/cxx_wrappers/sd/sd.hpp",
			},
		}
		links { "winmm.lib" }
	filter {}

	-- Donut ships the runtime D3D12 and Vulkan shader trees together.
	filter { "platforms:x64" }
		postbuildcommands {
			'{COPYDIR} ' .. donut_dir .. '/shaders %{cfg.buildtarget.directory}/shaders'
		}
	filter {}
-- NV_ARM64_BEGIN
	filter { "platforms:ARM64" }
		postbuildcommands {
			'{COPYDIR} ' .. donut_dir_arm64 .. '/shaders %{cfg.buildtarget.directory}/shaders'
		}
	filter {}
-- NV_ARM64_END

group ""

end
