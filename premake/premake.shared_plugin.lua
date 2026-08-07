-- SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: MIT

function pluginBasicSetupInternal(name, sdk)
	targetdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.platform}/%{cfg.buildcfg}")
	objdir (ROOT .. "_artifacts/%{prj.name}/%{cfg.platform}/%{cfg.buildcfg}")

	files { 
		coresdkdir .. "source/core/nvigi.api/**.h",
		coresdkdir .. "source/core/nvigi.log/**.h",				
		coresdkdir .. "source/core/nvigi.types/**.h",		
		coresdkdir .. "source/core/nvigi.file/**.h",
		coresdkdir .. "source/core/nvigi.file/**.cpp",
		coresdkdir .. "source/core/nvigi.extra/**.h",		
		coresdkdir .. "source/core/nvigi.plugin/**.h",
		coresdkdir .. "source/core/nvigi.plugin/**.cpp",
		coresdkdir .. "source/utils/**.h",		
		ROOT .. "source/plugins/nvigi."..name.."/versions.h",
		ROOT .. "source/plugins/nvigi."..name.."/resource.h",
		ROOT .. "source/plugins/nvigi."..name.."/premake.lua",
		ROOT .. "source/plugins/nvigi."..name.."/package.py",
	}
		
	includedirs 
	{ 
		coresdkdir .. "source/core/nvigi.api", 
		coresdkdir .. "source/utils/nvigi.ai"
	}

	dependson {"gitVersion"}

	filter {"system:windows"}	
		files {	ROOT .. "source/plugins/nvigi."..name.."/**.rc"}
		vpaths { ["api"] = {coresdkdir .. "source/core/nvigi.api/**.h"}}
		vpaths { ["types"] = {coresdkdir .. "source/core/nvigi.types/**.h"}}
		vpaths { ["log"] = {coresdkdir .. "source/core/nvigi.log/**.h",coresdkdir .. "source/core/nvigi.log/**.cpp"}}	
		vpaths { ["utils/ai"] = {coresdkdir .. "source/utils/nvigi.ai/*.h"}}	
		vpaths { ["utils/dsound"] = {coresdkdir .. "source/utils/nvigi.dsound/*.h"}}	
		vpaths { ["file"] = {coresdkdir .. "source/core/nvigi.file/**.h", coresdkdir .. "source/core/nvigi.file/**.cpp"}}	
		vpaths { ["extra"] = {coresdkdir .. "source/core/nvigi.extra/**.h"}}		
		vpaths { ["plugin"] = {coresdkdir .. "source/core/nvigi.plugin/**.h",coresdkdir .. "source/core/nvigi.plugin/**.cpp"}}	
		vpaths { ["version"] = {coresdkdir .. "source/plugins/nvigi."..name.."/resource.h",ROOT .. "source/plugins/nvigi."..name.."/versions.h",ROOT .. "source/plugins/nvigi."..name.."/**.rc"}}
		vpaths {["premake"] = {ROOT .. "source/plugins/nvigi."..name.."/premake.lua"}}
		vpaths {["package"] = {ROOT .. "source/plugins/nvigi."..name.."/package.py"}}

		-- Delay load nvcuda.dll if project name contains "cuda" or "trt" so we do not report "errors" on non-nvidia platforms
		pname = project().name:lower()
		if string.find(pname, "cuda") or string.find(pname, "trt") then
			links { "delayimp.lib" }
			linkoptions { "/DELAYLOAD:nvcuda.dll" }
        end
	    -- NOTE: moved the warning section after the files setup because filter was messing up inclusion of *.rc
		
		-- disable warnings coming from external source code
		externalincludedirs { ROOT .. "source/plugins/nvigi."..name.."/external" }
		-- Apply settings to suppress warnings for external files
		filter { "files:external/**.cpp or files:**/external/**.cpp or files:external/**.c or files:**/external/**.c or files:**/external/**.cc or files:external/**.cc or files:**/external/**.cu or files:external/**.cu" }
			warnings "Off"
	filter {}
end

function pluginBasicSetupSDK(name)
	pluginBasicSetupInternal(name, True)
end

function pluginBasicSetup(name)
	pluginBasicSetupInternal(name, False)
end
