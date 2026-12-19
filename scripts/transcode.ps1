# Transcodes the video of a file to AV1 with av1cuda and copies its audio.
#
#   scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Bitrate 6000
#   scripts\transcode.ps1 -In movie.mp4 -Out movie_av1.mkv -Q 120
#
# H.264 and HEVC video that is 8-bit 4:2:0, progressive and of constant frame
# rate is decoded by the GPU (NVDEC) and never leaves its memory: ffmpeg only
# takes the stream out of the file. Any other video is decoded by ffmpeg into
# a pipe and becomes 8-bit 4:2:0 at a constant frame rate. -Decode ffmpeg
# always takes that way, -Decode nvdec fails instead of falling back to it.
# -EncoderArgs passes more options to av1cuda (see `av1cuda` without arguments).
param(
  [Parameter(Mandatory)][string]$In,
  [Parameter(Mandatory)][string]$Out,
  [int]$Bitrate = 0,   # kbit/s on average; 0: constant quantizer -Q
  [int]$Q = 120,       # quantizer index 1..255 (lower is better and larger)
  [int]$Keyint = 250,
  [ValidateSet('auto', 'nvdec', 'ffmpeg')][string]$Decode = 'auto',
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

$video = @{}
$entries = 'stream=codec_name,pix_fmt,field_order,r_frame_rate,avg_frame_rate,color_range,color_space,color_transfer,color_primaries'
foreach ($line in (& $ffprobe -v error -select_streams v:0 -show_entries $entries -of default=nw=1 $In)) {
  $k, $v = $line -split '=', 2
  if ($v -and $v -ne 'unknown' -and $v -ne 'reserved') { $video[$k] = $v }
}
function Rate([string]$r) {
  $n, $d = $r -split '/', 2
  if (-not $d) { $d = 1 }
  if ([double]$d -gt 0) { [double]$n / [double]$d } else { 0 }
}

# What the GPU can decode into its own memory for av1cuda.
$codec = $video['codec_name']
$fps = Rate $video['r_frame_rate']
$average = Rate $video['avg_frame_rate']
$why = if ($codec -notin 'h264', 'hevc') { "the video is $codec" }
  elseif ($video['pix_fmt'] -notin 'yuv420p', 'yuvj420p') { "the video is $($video['pix_fmt'])" }
  elseif ($video['field_order'] -and $video['field_order'] -ne 'progressive') { 'the video is interlaced' }
  elseif ($fps -le 0 -or $average -le 0 -or [math]::Abs($fps - $average) -gt 0.005 * $fps) { 'the frame rate is not constant' }
if ($Decode -eq 'nvdec' -and $why) { throw "NVDEC cannot be used: $why" }
$nvdec = $Decode -ne 'ffmpeg' -and -not $why

# The streams carry samples only: the colour description goes from the source
# to the container. ffmpeg converts the samples to limited range, NVDEC
# leaves them as they are.
$colour = @()
foreach ($t in @('color_space', '-colorspace'), @('color_transfer', '-color_trc'), @('color_primaries', '-color_primaries')) {
  if ($video[$t[0]]) { $colour += $t[1], $video[$t[0]] }
}
$full = $video['color_range'] -eq 'pc' -or $video['pix_fmt'] -eq 'yuvj420p'

$rate = if ($Bitrate -gt 0) { "--bitrate $Bitrate" } else { "--q $Q" }
function Transcode([bool]$onGpu) {
  if ($onGpu) {
    $decode = "`"$Ffmpeg`" -v error -i `"$In`" -map 0:v:0 -c:v copy -bsf:v ${codec}_mp4toannexb -f $codec -"
    $source = "--nvdec $codec --fps $($video['r_frame_rate'])"
    $range = if ($full) { 'pc' } else { 'tv' }
  } else {
    $decode = "`"$Ffmpeg`" -v error -i `"$In`" -map 0:v:0 -an -sn -pix_fmt yuv420p -fps_mode cfr -f yuv4mpegpipe -"
    $source = ''
    $range = 'tv'
  }
  $encode = "`"$Encoder`" -i - -o - --gpu --no-psnr $source $rate --keyint $Keyint $($EncoderArgs -join ' ')"
  $mux = "`"$Ffmpeg`" -v error -y -f ivf -i - -i `"$In`" -map 0:v:0 -map 1:a? -c copy -color_range $range $($colour -join ' ') `"$Out`""
  # cmd runs the pipeline: it passes bytes between the programs untouched.
  cmd /d /s /c "`"$decode | $encode | $mux`""
  $LASTEXITCODE -eq 0
}

$watch = [Diagnostics.Stopwatch]::StartNew()
$done = Transcode $nvdec
if (-not $done -and $nvdec -and $Decode -eq 'auto') {
  Write-Warning 'decoding on the GPU failed; decoding with ffmpeg instead'
  $nvdec = $false
  $watch.Restart()
  $done = Transcode $false
}
if (-not $done) { throw 'transcode failed' }
$seconds = $watch.Elapsed.TotalSeconds
$size = (Get-Item -LiteralPath $Out).Length
"{0}: {1:N1} MB in {2:N1} s, decoded by {3}" -f $Out, ($size / 1MB), $seconds, $(if ($nvdec) { 'the GPU' } else { 'ffmpeg' })
