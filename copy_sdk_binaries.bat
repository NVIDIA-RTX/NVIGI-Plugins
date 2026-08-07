:: SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
:: SPDX-License-Identifier: MIT

echo off
set Cfg=Release
set Plat=x64
:loop
IF NOT "%1"=="" (
    IF "%1"=="Release" (
        SET Cfg=Release
    ) ELSE IF "%1"=="-Release" (
        SET Cfg=Release
    ) ELSE IF "%1"=="-release" (
        SET Cfg=Release
    ) ELSE IF "%1"=="Debug" (
        SET Cfg=Debug
    ) ELSE IF "%1"=="-Debug" (
        SET Cfg=Debug
    ) ELSE IF "%1"=="-debug" (
        SET Cfg=Debug
    ) ELSE IF "%1"=="Production" (
        SET Cfg=Production
    ) ELSE IF "%1"=="-Production" (
        SET Cfg=Production
    ) ELSE IF "%1"=="-production" (
        SET Cfg=Production
    ) ELSE IF "%1"=="-x64" (
        SET Plat=x64
REM NV_ARM64_BEGIN
    ) ELSE IF "%1"=="-arm64" (
        SET Plat=arm64
REM NV_ARM64_END
    ) ELSE (
        REM Unrecognized switch, print error message and exit
        echo Error: Unrecognized switch: %1
        exit /b 1
    )
    SHIFT
    GOTO :loop
)

pushd %~dp0
if not exist "bin\%Plat%\%Cfg%" mkdir bin\%Plat%\%Cfg%

REM nvigi_core layout: platform/config e.g. out\%Plat%\%Cfg% or bin\%Plat%\%Cfg%
if exist "nvigi_core\out\%Plat%\%Cfg%\" (
    copy /Y nvigi_core\out\%Plat%\%Cfg%\*.dll bin\%Plat%\%Cfg%\
) else (
    copy /Y nvigi_core\bin\%Plat%\%Cfg%\*.dll bin\%Plat%\%Cfg%\
)

for /D %%b in ("_artifacts\*") do (
    for %%c in ("%%~b\%Plat%\%Cfg%\*.dll") do (
        echo COPYING %%c to bin\%Plat%\%Cfg%\
        copy %%c bin\%Plat%\%Cfg%\
    )
    for %%c in ("%%~b\%Plat%\%Cfg%\*.exe") do (
        echo COPYING %%c to bin\%Plat%\%Cfg%\
        copy %%c bin\%Plat%\%Cfg%\
    )
)

REM Custom for nvigi.3d
robocopy /s _artifacts\nvigi.3d\%Plat%\%Cfg%\shaders bin\%Plat%\%Cfg%\shaders
robocopy /s _artifacts\nvigi.3d\%Plat%\%Cfg%\spk_emb bin\%Plat%\%Cfg%\spk_emb

if exist "_artifacts\nvigi.3d.sd\%Plat%\%Cfg%\shaders\" (
    robocopy /s _artifacts\nvigi.3d.sd\%Plat%\%Cfg%\shaders bin\%Plat%\%Cfg%\shaders
)

if not exist "source\plugins" goto :errororend

echo Copying Plugin Headers
if not exist "include" mkdir include
pushd source\plugins
for /R %%f in (nvigi_*.h) do (
    echo COPYING %%f to include
        copy %%f ..\..\include\
    )
)
popd


:errororend
popd
echo "Copy was attempted for %Plat%\%Cfg%"
