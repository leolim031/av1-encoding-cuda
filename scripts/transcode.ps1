# Transcodes the video of a file to AV1 with av1cuda and copies its audio:
# ffmpeg decodes into a pipe, av1cuda encodes on the GPU, ffmpeg muxes.
#
#   scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
#   scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Q 120
#
# The video becomes 8-bit 4:2:0 at a constant frame rate. -EncoderArgs passes
# more options to av1cuda (see `av1cuda` without arguments).
param(
  [Parameter(Mandatory)][string]$In,
  [Parameter(Mandatory)][string]$Out,
  [int]$Bitrate = 0,   # kbit/s on average; 0: constant quantizer -Q
  [int]$Q = 120,       # quantizer index 1..255 (lower is better and larger)
  [int]$Keyint = 250,
  [string]$Ffmpeg = 'ffmpeg',
  [string]$Encoder = (Join-Path $PSScriptRoot '..\build\av1cuda\av1cuda.exe'),
  [string[]]$EncoderArgs = @()
)
$ErrorActionPreference = 'Stop'
if (-not (Test-Path -LiteralPath $In)) { throw "no such file: $In" }
if (-not (Test-Path -LiteralPath $Encoder)) { throw "av1cuda is not built: $Encoder" }
$Encoder = (Resolve-Path -LiteralPath $Encoder).Path
$In = (Resolve-Path -LiteralPath $In).Path
$ffprobe = if ($Ffmpeg -match 'ffmpeg(\.exe)?$') { $Ffmpeg -replace 'ffmpeg(\.exe)?$', 'ffprobe$1' } else { 'ffprobe' }

# The pipe carries samples only: the colour description goes from the source
# to the container. The samples are converted to limited range.
$tags = @('-color_range', 'tv')
$probe = & $ffprobe -v error -select_streams v:0 -show_entries stream=color_space,color_transfer,color_primaries -of default=nw=1 $In
foreach ($line in $probe) {
  $k, $v = $line -split '=', 2
  if (-not $v -or $v -eq 'unknown' -or $v -eq 'reserved') { continue }
  switch ($k) {
    'color_space' { $tags += '-colorspace', $v }
    'color_transfer' { $tags += '-color_trc', $v }
    'color_primaries' { $tags += '-color_primaries', $v }
  }
}

$rate = if ($Bitrate -gt 0) { "--bitrate $Bitrate" } else { "--q $Q" }
$decode = "`"$Ffmpeg`" -v error -i `"$In`" -map 0:v:0 -an -sn -pix_fmt yuv420p -fps_mode cfr -f yuv4mpegpipe -"
$encode = "`"$Encoder`" -i - -o - --gpu --no-psnr $rate --keyint $Keyint $($EncoderArgs -join ' ')"
$mux = "`"$Ffmpeg`" -v error -y -f ivf -i - -i `"$In`" -map 0:v:0 -map 1:a? -c copy $($tags -join ' ') `"$Out`""
# cmd runs the pipeline: it passes bytes between the programs untouched.
$watch = [Diagnostics.Stopwatch]::StartNew()
cmd /d /s /c "`"$decode | $encode | $mux`""
if ($LASTEXITCODE -ne 0) { throw "transcode failed (exit code $LASTEXITCODE)" }
$seconds = $watch.Elapsed.TotalSeconds
$size = (Get-Item -LiteralPath $Out).Length
"{0}: {1:N1} MB in {2:N1} s" -f $Out, ($size / 1MB), $seconds
