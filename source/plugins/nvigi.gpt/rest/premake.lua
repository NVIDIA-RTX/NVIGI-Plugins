-- SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

group "plugins/gpt"

project "nvigi.plugin.gpt.cloud.rest"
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
		
	pluginBasicSetup("gpt/rest")
	
	files {
		"../*.h",
		"./*.h",
		"./*.cpp"	
	}

	vpaths { ["impl"] = {"../*.h", "./*.h", "./*.cpp" }}
		

group ""