# Builds tools/me_bench with nvcc + MSVC (no CMake needed).
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$vcvars = 'C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat'
$nvcc = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvcc.exe'
$out = Join-Path $root 'build'
New-Item -ItemType Directory -Force $out | Out-Null

# vcvars64 calls vswhere, which lives in the VS Installer folder.
$env:PATH += ';C:\Program Files (x86)\Microsoft Visual Studio\Installer'

$src = Join-Path $root 'tools\me_bench\me_bench.cu'
$exe = Join-Path $out 'me_bench.exe'
cmd /c "`"$vcvars`" >nul && `"$nvcc`" -O3 -arch=native -o `"$exe`" `"$src`""
if ($LASTEXITCODE -ne 0) { throw "nvcc failed with exit code $LASTEXITCODE" }
Write-Host "built $exe"
