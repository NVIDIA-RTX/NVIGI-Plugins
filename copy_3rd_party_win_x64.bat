@echo off
setlocal
set "Cfg=%~1"
if "%Cfg%" NEQ "Release" (
    if "%Cfg%" NEQ "Debug" (
        if "%Cfg%" NEQ "Production" (
            echo ERROR: Specify Release, Debug or Production.
            exit /b 1
        )
    )
)
pushd "%~dp0"
if errorlevel 1 exit /b 1

REM Check every runtime before copying any files.
if not exist "external\zlib\debug\bin\zlibd1.dll" (
    echo ERROR: Required runtime file is unavailable: "external\zlib\debug\bin\zlibd1.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\zlib\bin\zlib1.dll" (
    echo ERROR: Required runtime file is unavailable: "external\zlib\bin\zlib1.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\extras\CUPTI\lib\x64\cupti64_2026.3.0.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\extras\CUPTI\lib\x64\cupti64_2026.3.0.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cig_scheduler_settings\bin\Release_x64\cig_scheduler_settings.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cig_scheduler_settings\bin\Release_x64\cig_scheduler_settings.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\bin\x64\cublas64_13.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\bin\x64\cublas64_13.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\bin\x64\cublasLt64_13.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\bin\x64\cublasLt64_13.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\bin\x64\cudart64_13.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\bin\x64\cudart64_13.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\bin\x64\nvrtc64_130_0.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\bin\x64\nvrtc64_130_0.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\cuda\bin\x64\nvrtc-builtins64_134.dll" (
    echo ERROR: Required runtime file is unavailable: "external\cuda\bin\x64\nvrtc-builtins64_134.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\dxc-redist\bin\x64\dxcompiler.dll" (
    echo ERROR: Required runtime file is unavailable: "external\dxc-redist\bin\x64\dxcompiler.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\dxc-redist\bin\x64\dxil.dll" (
    echo ERROR: Required runtime file is unavailable: "external\dxc-redist\bin\x64\dxil.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\agility-sdk-redist\build\native\bin\x64\D3D12Core.dll" (
    echo ERROR: Required runtime file is unavailable: "external\agility-sdk-redist\build\native\bin\x64\D3D12Core.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
if not exist "external\agility-sdk-redist\build\native\bin\x64\d3d12SDKLayers.dll" (
    echo ERROR: Required runtime file is unavailable: "external\agility-sdk-redist\build\native\bin\x64\d3d12SDKLayers.dll"
    echo Public setup does not download the DXC or Agility redistributables.
    echo Supply the missing file at the indicated source path, then rerun this script.
    echo Obtain DXC and Agility runtimes from your licensed NVIGI binary SDK or their distributors.
    goto :failed
)
call :copyFile "external\zlib\debug\bin\zlibd1.dll" "bin\x64\%Cfg%" "zlibd1.dll"
if errorlevel 1 goto :failed
call :copyFile "external\zlib\bin\zlib1.dll" "bin\x64\%Cfg%" "zlib1.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\extras\CUPTI\lib\x64\cupti64_2026.3.0.dll" "bin\x64\%Cfg%" "cupti64_2026.3.0.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cig_scheduler_settings\bin\Release_x64\cig_scheduler_settings.dll" "bin\x64\%Cfg%" "cig_scheduler_settings.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\bin\x64\cublas64_13.dll" "bin\x64\%Cfg%" "cublas64_13.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\bin\x64\cublasLt64_13.dll" "bin\x64\%Cfg%" "cublasLt64_13.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\bin\x64\cudart64_13.dll" "bin\x64\%Cfg%" "cudart64_13.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\bin\x64\nvrtc64_130_0.dll" "bin\x64\%Cfg%" "nvrtc64_130_0.dll"
if errorlevel 1 goto :failed
call :copyFile "external\cuda\bin\x64\nvrtc-builtins64_134.dll" "bin\x64\%Cfg%" "nvrtc-builtins64_134.dll"
if errorlevel 1 goto :failed
call :copyFile "external\dxc-redist\bin\x64\dxcompiler.dll" "bin\x64\%Cfg%" "dxcompiler.dll"
if errorlevel 1 goto :failed
call :copyFile "external\dxc-redist\bin\x64\dxil.dll" "bin\x64\%Cfg%" "dxil.dll"
if errorlevel 1 goto :failed
call :copyFile "external\agility-sdk-redist\build\native\bin\x64\D3D12Core.dll" "bin\x64\%Cfg%\D3D12" "D3D12Core.dll"
if errorlevel 1 goto :failed
call :copyFile "external\agility-sdk-redist\build\native\bin\x64\d3d12SDKLayers.dll" "bin\x64\%Cfg%\D3D12" "d3d12SDKLayers.dll"
if errorlevel 1 goto :failed
popd
exit /b 0

:copyFile
if not exist "%~2\" mkdir "%~2"
if errorlevel 1 (
    echo ERROR: Cannot create "%~2".
    exit /b 1
)
copy /Y "%~1" "%~2\%~3"
if errorlevel 1 (
    echo ERROR: Failed to copy "%~1" to "%~2\%~3".
    exit /b 1
)
exit /b 0

:failed
popd
exit /b 1
