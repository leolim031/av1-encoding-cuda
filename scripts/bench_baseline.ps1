# Baseline speed of the encoders already on this machine, for comparison with
# the CUDA encoder. Prints fps and bitrate per encoder for each input clip.
#
#   scripts\bench_baseline.ps1 -Clips a.y4m,b.y4m [-OutDir work\baseline\out]
param(
    [Parameter(Mandatory)] [string[]] $Clips,
    [string] $OutDir = (Join-Path (Split-Path -Parent $PSScriptRoot) 'work\baseline\out')
)
$ErrorActionPreference = 'Stop'
New-Item -ItemType Directory -Force $OutDir | Out-Null

$configs = @(
    @{ name = 'hevc_nvenc p1';    ext = 'mkv'; args = @('-c:v', 'hevc_nvenc', '-preset', 'p1', '-rc', 'constqp', '-qp', '28') },
    @{ name = 'hevc_nvenc p5';    ext = 'mkv'; args = @('-c:v', 'hevc_nvenc', '-preset', 'p5', '-rc', 'constqp', '-qp', '28') },
    @{ name = 'av1_nvenc p1';     ext = 'mkv'; args = @('-c:v', 'av1_nvenc', '-preset', 'p1') },
    @{ name = 'libsvtav1 p12';    ext = 'mkv'; args = @('-c:v', 'libsvtav1', '-preset', '12', '-crf', '35') },
    @{ name = 'libsvtav1 p10';    ext = 'mkv'; args = @('-c:v', 'libsvtav1', '-preset', '10', '-crf', '35') },
    @{ name = 'libsvtav1 p8';     ext = 'mkv'; args = @('-c:v', 'libsvtav1', '-preset', '8', '-crf', '35') },
    @{ name = 'libsvtav1 p6';     ext = 'mkv'; args = @('-c:v', 'libsvtav1', '-preset', '6', '-crf', '35') }
)

function Invoke-Ffmpeg([string[]] $ffArgs) {
    $psi = [Diagnostics.ProcessStartInfo]::new('ffmpeg')
    foreach ($a in $ffArgs) { $psi.ArgumentList.Add($a) }
    $psi.RedirectStandardError = $true
    $psi.UseShellExecute = $false
    $p = [Diagnostics.Process]::Start($psi)
    $err = $p.StandardError.ReadToEnd()
    $p.WaitForExit()
    [pscustomobject]@{ Code = $p.ExitCode; Log = $err }
}

# fps from ffmpeg's -benchmark wall time. The progress line's own fps field
# reads 0 on short runs, so it is not used.
function Get-LastFps([string] $log) {
    $f = [regex]::Matches($log, 'frame=\s*(\d+)')
    $t = [regex]::Match($log, 'rtime=([\d.]+)s')
    if ($f.Count -eq 0 -or -not $t.Success) { return $null }
    $frames = [int]$f[$f.Count - 1].Groups[1].Value
    [pscustomobject]@{ Frames = $frames; Fps = $frames / [double]$t.Groups[1].Value }
}

foreach ($clip in $Clips) {
    $info = (ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate -of csv=p=0 $clip) -split ','
    $rate = [double]($info[2] -split '/')[0] / [double]($info[2] -split '/')[1]
    "`n== {0}  {1}x{2} @ {3:N0} fps ==" -f (Split-Path -Leaf $clip), $info[0], $info[1], $rate

    # Reading the raw clip is the speed ceiling for every encoder below.
    $r = Invoke-Ffmpeg @('-hide_banner', '-benchmark', '-y', '-i', $clip, '-f', 'null', '-')
    $read = Get-LastFps $r.Log
    "{0,-16} {1,8:N0} fps  (ceiling)" -f 'read only', $read.Fps

    foreach ($c in $configs) {
        $out = Join-Path $OutDir (($c.name -replace '\s', '_') + '.' + $c.ext)
        $r = Invoke-Ffmpeg (@('-hide_banner', '-benchmark', '-y', '-i', $clip) + $c.args + @('-an', $out))
        $s = Get-LastFps $r.Log
        if ($r.Code -ne 0 -or -not $s) {
            $why = ($r.Log -split "`n" | Where-Object { $_ -match 'not support|No capable|Error|error' } | Select-Object -First 1)
            "{0,-16} FAILED  {1}" -f $c.name, "$why".Trim()
            continue
        }
        $mbps = (Get-Item $out).Length * 8 / ($s.Frames / $rate) / 1e6
        "{0,-16} {1,8:N0} fps  {2,7:N2} Mbps" -f $c.name, $s.Fps, $mbps
    }
}
