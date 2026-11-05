:: SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
:: SPDX-License-Identifier: MIT

@echo off
setlocal

if exist .\_project\vs2022\nvigi.sln (
    rem find VS 2022
    for /f "usebackq tokens=1* delims=: " %%i in (`.\tools\vswhere.exe -version [17^,18^) -requires Microsoft.VisualStudio.Workload.NativeDesktop`) do (
        if /i "%%i"=="installationPath" (
            set VS_PATH=%%j
            GOTO :found_vs
        )
    )
    rem Try looking for VS Build Tools 2022
    for /f "usebackq tokens=1* delims=: " %%i in (`.\tools\vswhere.exe -products * -version [17^,18^) -requires Microsoft.VisualStudio.Workload.VCTools -requires Microsoft.VisualStudio.Workload.MSBuildTools`) do (
        if /i "%%i"=="installationPath" (
            set VS_PATH=%%j
            GOTO :found_vs
        )
    )
) else if exist .\_project\vs2019\nvigi.sln (
    rem find VS 2019
    for /f "usebackq tokens=1* delims=: " %%i in (`.\tools\vswhere.exe -version [16^,17^) -requires Microsoft.VisualStudio.Workload.NativeDesktop `) do (
        if /i "%%i"=="installationPath" (
            set VS_PATH=%%j
            GOTO :found_vs
        )
    )
    rem Try looking for VS Build Tools 2019
    for /f "usebackq tokens=1* delims=: " %%i in (`.\tools\vswhere.exe -products * -version [16^,17^) -requires Microsoft.VisualStudio.Workload.VCTools -requires Microsoft.VisualStudio.Workload.MSBuildTools`) do (
        if /i "%%i"=="installationPath" (
            set VS_PATH=%%j
            GOTO :found_vs
        )
    )
) else (
    rem find VS 2017
    for /f "usebackq tokens=1* delims=: " %%i in (`.\tools\vswhere.exe -version [15^,16^) -requires Microsoft.VisualStudio.Workload.NativeDesktop`) do (
        if /i "%%i"=="installationPath" (
            set VS_PATH=%%j
            GOTO :found_vs
        )
    )
)
:found_vs

echo off
set cfg=Debug
set bld=Clean,Build

:loop
IF NOT "%1"=="" (
    IF "%1"=="-fast" (
        set bld=Build
    )
    IF "%1"=="-Debug" (
        SET cfg=Debug
    )
    IF "%1"=="-debug" (
        SET cfg=Debug
    )
    IF "%1"=="-Release" (
        SET cfg=Release
    )
    IF "%1"=="-release" (
        SET cfg=Release
    )
    IF "%1"=="-Production" (
        SET cfg=Production
    )    
    IF "%1"=="-production" (
        SET cfg=Production
    )    
    SHIFT
    GOTO :loop
)

if not exist "%VS_PATH%" (
    echo "%VS_PATH%" not found. Is Visual Studio installed? && goto :ErrorExit
)

for /f "delims=" %%F in ('dir /b /s "%VS_PATH%\vsdevcmd.bat" 2^>nul') do set VSDEVCMD_PATH=%%F
echo ********Executing %VSDEVCMD_PATH%********
if not defined VSDEVCMD_PATH (
    echo ERROR: Visual Studio Developer Command Prompt script not found.
    exit /b 1
)
call "%VSDEVCMD_PATH%"
if errorlevel 1 (
    echo ERROR: Visual Studio environment setup failed.
    exit /b 1
)
goto :SetVSEnvFinished

:ErrorExit
exit /b 1

:SetVSEnvFinished

if exist .\_project\vs2022\nvigi.sln (
    msbuild .\_project\vs2022\nvigi.sln /m /t:%bld% /property:Configuration=%cfg%
) else if exist .\_project\vs2019\nvigi.sln (
    msbuild .\_project\vs2019\nvigi.sln /m /t:%bld% /property:Configuration=%cfg%
) else (
    msbuild .\_project\vs2017\nvigi.sln /m /t:%bld% /property:Configuration=%cfg%
)

if errorlevel 1 (
    echo ERROR: Plugins build failed.
    exit /b 1
)

exit /b 0
