# Downloads the Xiph test clips that the tests use into testdata\ (2.7 GB).
#
#   scripts\fetch_testdata.ps1           all four clips
#   scripts\fetch_testdata.ps1 -Small    the two CIF clips only (65 MB)
param(
  [switch]$Small,
  [string]$Dir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'testdata')
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $Dir | Out-Null
$clips = @('foreman_cif', 'bus_cif')
if (-not $Small) { $clips += 'pedestrian_area_1080p25', 'crowd_run_1080p50' }
foreach ($clip in $clips) {
  $out = Join-Path $Dir "$clip.y4m"
  if (Test-Path -LiteralPath $out) { "have $clip.y4m"; continue }
  "get  $clip.y4m"
  curl.exe -L --fail --progress-bar -o "$out.part" "https://media.xiph.org/video/derf/y4m/$clip.y4m"
  if ($LASTEXITCODE) { throw "download failed: $clip.y4m" }
  Move-Item -LiteralPath "$out.part" -Destination $out
}