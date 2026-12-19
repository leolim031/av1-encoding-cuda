# Dot-source this to get MSVC, CUDA, CMake, Ninja and Perl on PATH:
#   . scripts\env.ps1
# Visual Studio or CUDA somewhere else: set AV1C_VCVARS (path of vcvars64.bat)
# or AV1C_CUDA (root of the CUDA toolkit) before running it.
$ErrorActionPreference = 'Stop'
$script:Av1cRoot = Split-Path -Parent $PSScriptRoot

if (-not $env:AV1C_ENV_READY) {
    $vcvars = if ($env:AV1C_VCVARS) { $env:AV1C_VCVARS } else {
        'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
    }
    if (-not (Test-Path -LiteralPath $vcvars)) { throw "vcvars64.bat not found: $vcvars (set AV1C_VCVARS)" }
    # vcvars64 calls vswhere, which lives in the VS Installer folder.
    $env:PATH += ';C:\Program Files (x86)\Microsoft Visual Studio\Installer'
    cmd /c "`"$vcvars`" >nul && set" | ForEach-Object {
        if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "Env:$($matches[1])" -Value $matches[2] }
    }
    $env:CUDA_PATH = if ($env:AV1C_CUDA) { $env:AV1C_CUDA } else {
        'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8'
    }
    if (-not (Test-Path -LiteralPath "$env:CUDA_PATH\bin\nvcc.exe")) { throw "nvcc not found under $env:CUDA_PATH (set AV1C_CUDA)" }
    $env:PATH = "$Av1cRoot\.venv\Scripts;$env:CUDA_PATH\bin;$env:PATH;C:\Program Files\Git\usr\bin"
    $env:AV1C_ENV_READY = '1'
}
