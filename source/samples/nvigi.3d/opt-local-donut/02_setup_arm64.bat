:: SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
:: SPDX-License-Identifier: MIT

if exist "tools\cmake-windows-x86_64\bin\cmake.exe" (
    set CMAKE_LOCAL=tools\cmake-windows-x86_64\bin\cmake.exe 
) else (
    set CMAKE_LOCAL=cmake
)

if exist project.xml call .\tools\packman\packman.cmd pull -p windows-x86_64 project.xml

%CMAKE_LOCAL% %* -S . -A arm64 -B _build -DDONUT_WITH_VULKAN=ON -DVULKAN_SDK=%~dp0\\external\\vulkanSDK -DDXC_SPIRV_PATH=%~dp0\\external\\vulkanSDK\\bin\\dxc.exe
