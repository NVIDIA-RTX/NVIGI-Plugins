:: SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
:: SPDX-License-Identifier: MIT

@echo off
setlocal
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
    SHIFT /1
    GOTO :loop
)

REM This helper is shipped at the package root and also runs from SDK scripts/.
set "SdkRoot=%~dp0"
for %%D in ("%~dp0.") do if /I "%%~nxD"=="scripts" set "SdkRoot=%~dp0.."
pushd "%SdkRoot%"
if errorlevel 1 exit /b 1
set "Destination=bin\%Plat%\%Cfg%"
if not exist "%Destination%\" mkdir "%Destination%"
if errorlevel 1 goto :failed

REM Core may be supplied in an out or bin layout.
set "CoreBinaries=nvigi_core\bin\%Plat%\%Cfg%"
if exist "nvigi_core\out\%Plat%\%Cfg%\" set "CoreBinaries=nvigi_core\out\%Plat%\%Cfg%"
if not exist "%CoreBinaries%\*.dll" (
    echo ERROR: No Core DLLs found in "%CoreBinaries%". Build Core first.
    goto :failed
)
for %%F in ("%CoreBinaries%\*.dll") do (
    call :copyFile "%%~F" "%Destination%"
    if errorlevel 1 goto :failed
)
set "CopiedArtifact="
for /D %%B in ("_artifacts\*") do (
    for %%F in ("%%~B\%Plat%\%Cfg%\*.dll" "%%~B\%Plat%\%Cfg%\*.exe") do (
        if exist "%%~F" (
            call :copyFile "%%~F" "%Destination%"
            if errorlevel 1 goto :failed
            set "CopiedArtifact=1"
        )
    )
)
if not defined CopiedArtifact (
    echo ERROR: No built Plugins or sample binaries found for %Plat%\%Cfg%.
    goto :failed
)

call :copyDirectory "_artifacts\nvigi.3d\%Plat%\%Cfg%\shaders" "%Destination%\shaders"
if errorlevel 1 goto :failed
call :copyDirectory "_artifacts\nvigi.3d\%Plat%\%Cfg%\spk_emb" "%Destination%\spk_emb"
if errorlevel 1 goto :failed
if exist "_artifacts\nvigi.3d.sd\%Plat%\%Cfg%\shaders\" (
    call :copyDirectory "_artifacts\nvigi.3d.sd\%Plat%\%Cfg%\shaders" "%Destination%\shaders"
    if errorlevel 1 goto :failed
)

if exist "source\plugins\" (
    if not exist "include\" mkdir "include"
    if errorlevel 1 goto :failed
    for /R "source\plugins" %%F in (nvigi_*.h) do (
        call :copyFile "%%~F" "include"
        if errorlevel 1 goto :failed
    )
)
echo Copy completed for %Plat%\%Cfg%.
popd
exit /b 0

:copyFile
copy /Y "%~1" "%~2\"
if errorlevel 1 (
    echo ERROR: Failed to copy "%~1" to "%~2".
    exit /b 1
)
exit /b 0

:copyDirectory
if not exist "%~1\" (
    echo ERROR: Required sample directory is missing: "%~1".
    exit /b 1
)
robocopy "%~1" "%~2" /s /r:0 /w:0
REM Robocopy returns 0-7 on success, including files copied or already present.
if errorlevel 8 (
    echo ERROR: Failed to copy directory "%~1" to "%~2".
    exit /b 1
)
exit /b 0

:failed
echo ERROR: SDK copy failed for %Plat%\%Cfg%. Stopping.
popd
exit /b 1
