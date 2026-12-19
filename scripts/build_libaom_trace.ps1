# Builds the reference decoder with a symbol trace (build\libaom\aomdec.exe),
# for finding the first symbol where a stream and a decoder disagree.
#
#   . scripts\env.ps1
#   scripts\build_libaom_trace.ps1
#
# Clones libaom into third_party\libaom at the commit the patch was made for
# and applies tools\libaom_trace.patch, unless the folder is already there.
# The decoder then writes every symbol it reads to the file named by the
# AV1C_TRACE environment variable; `av1cuda --trace FILE` writes the encoder's.
param([string]$BuildDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'build\libaom'))
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$src = Join-Path $root 'third_party\libaom'
$commit = '2abb93db87890e4659b4556d7664e98ebeef694d'
if (-not (Test-Path -LiteralPath (Join-Path $src '.git'))) {
  git clone https://aomedia.googlesource.com/aom $src
  if ($LASTEXITCODE) { throw 'git clone failed' }
  git -C $src checkout --detach $commit
  if ($LASTEXITCODE) { throw "no such commit: $commit" }
  git -C $src apply (Join-Path $root 'tools\libaom_trace.patch')
  if ($LASTEXITCODE) { throw 'the trace patch does not apply' }
}
cmake -S $src -B $BuildDir -G Ninja -DCMAKE_BUILD_TYPE=Release -DAOM_TARGET_CPU=generic `
  -DCONFIG_AV1_ENCODER=0 -DENABLE_DOCS=0 -DENABLE_TESTS=0 -DENABLE_TOOLS=0 -DENABLE_EXAMPLES=1
if ($LASTEXITCODE) { throw 'cmake configure failed' }
cmake --build $BuildDir --target aomdec
if ($LASTEXITCODE) { throw 'build failed' }
"built $(Join-Path $BuildDir 'aomdec.exe')"