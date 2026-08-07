# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# PowerShell script to set up virtual environment for extract_conds.py

$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPath = Join-Path $ScriptDir "venv"
$PythonDir = Join-Path $ScriptDir "python311"
$PythonExe = Join-Path $PythonDir "python.exe"
$PythonUrl = "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
$PythonZip = Join-Path $env:TEMP "python-3.11.9-embed-amd64.zip"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

Set-Location $ScriptDir

function Install-Python311 {
    Write-Host "Python 3.11 not found. Installing embedded Python 3.11.9..." -ForegroundColor Yellow
    
    # Download Python embeddable package
    Write-Host "Downloading Python 3.11.9..."
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    Invoke-WebRequest -Uri $PythonUrl -OutFile $PythonZip
    
    # Extract
    Write-Host "Extracting Python..."
    if (Test-Path $PythonDir) {
        Remove-Item -Recurse -Force $PythonDir
    }
    Expand-Archive -Path $PythonZip -DestinationPath $PythonDir -Force
    Remove-Item $PythonZip -Force
    
    # Enable pip by modifying python311._pth
    $pthFile = Join-Path $PythonDir "python311._pth"
    if (Test-Path $pthFile) {
        $content = Get-Content $pthFile
        $content = $content -replace '#import site', 'import site'
        Set-Content $pthFile $content
    }
    
    # Install pip
    Write-Host "Installing pip..."
    $getPipPath = Join-Path $env:TEMP "get-pip.py"
    Invoke-WebRequest -Uri $GetPipUrl -OutFile $getPipPath
    & $PythonExe $getPipPath --no-warn-script-location
    Remove-Item $getPipPath -Force
    
    Write-Host "Python 3.11.9 installed successfully." -ForegroundColor Green
}

# Check if local Python 3.11 exists, otherwise check system Python
$UseLocalPython = $false
if (Test-Path $PythonExe) {
    $UseLocalPython = $true
    Write-Host "Using local Python 3.11 from $PythonDir"
} else {
    # Check system Python
    try {
        $pyVersion = python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>&1
        if ([version]$pyVersion -eq [version]"3.11") {
            Write-Host "Using system Python 3.11"
            $PythonExe = "python"
        } else {
            Write-Host "System Python is $pyVersion (need 3.11)" -ForegroundColor Yellow
            Install-Python311
            $UseLocalPython = $true
        }
    } catch {
        Write-Host "System Python not found" -ForegroundColor Yellow
        Install-Python311
        $UseLocalPython = $true
    }
}
# Upgrade pip and install virtualenv
Write-Host "Installing virtualenv..." -ForegroundColor Cyan
& $PythonExe -m pip install --upgrade pip setuptools wheel virtualenv

# Create virtual environment if it doesn't exist
$VenvPythonExe = Join-Path $VenvPath "Scripts\python.exe"
$VenvActivate = Join-Path $VenvPath "Scripts\Activate.ps1"

if (-not (Test-Path $VenvPath)) {
    Write-Host "Creating virtual environment at $VenvPath..." -ForegroundColor Cyan
    & $PythonExe -m virtualenv $VenvPath
} else {
    Write-Host "Virtual environment already exists at $VenvPath" -ForegroundColor Green
}

# Activate the virtual environment
Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& $VenvActivate

# Install requirements in the virtual environment
Write-Host "Installing requirements in virtual environment..." -ForegroundColor Cyan
& $VenvPythonExe -m pip install --upgrade pip setuptools wheel
& $VenvPythonExe -m pip install -r "requirements.txt"

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "To activate the virtual environment in the future, run:" -ForegroundColor Yellow
Write-Host "    .\venv\Scripts\Activate.ps1" -ForegroundColor White
Write-Host "Then run: python get_voice_embeddings.py --help" -ForegroundColor Yellow