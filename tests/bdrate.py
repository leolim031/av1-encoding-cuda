"""Rate/quality comparison of av1cuda against the AV1 encoders in ffmpeg.

Encodes a clip at several quantizers with each encoder, decodes every stream
with libdav1d, measures PSNR-Y against the source and prints the rate points
and the BD-rate of av1cuda relative to each reference encoder (positive means
av1cuda needs more bits for the same PSNR).

Usage:
  python tests/bdrate.py CLIP.y4m [--frames N] [--intra] [--refs svt10,svt8]
                         [--ours "extra av1cuda options"] [--qs 60,90,...]
Temporary files go to work/bdrate and are removed afterwards.
"""
import argparse
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ENC = ROOT / "build" / "av1cuda" / "av1cuda.exe"
WORK = ROOT / "work" / "bdrate"

# name -> (ffmpeg encoder options, quality option, quality values)
REFS = {
    "svt12": (["-c:v", "libsvtav1", "-preset", "12"], "-crf", [20, 27, 34, 41, 48, 55]),
    "svt10": (["-c:v", "libsvtav1", "-preset", "10"], "-crf", [20, 27, 34, 41, 48, 55]),
    "svt8": (["-c:v", "libsvtav1", "-preset", "8"], "-crf", [20, 27, 34, 41, 48, 55]),
    "aom6": (["-c:v", "libaom-av1", "-cpu-used", "6", "-row-mt", "1", "-b:v", "0"], "-crf",
             [20, 27, 34, 41, 48, 55]),
    "hevc_nvenc": (["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp"], "-qp",
                   [20, 24, 28, 32, 36, 40]),
}


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout + r.stderr


def y4m_info(path):
    with open(path, "rb") as f:
        head = f.readline().decode("ascii", "replace")
    w = int(re.search(r" W(\d+)", head).group(1))
    h = int(re.search(r" H(\d+)", head).group(1))
    num, den = re.search(r" F(\d+):(\d+)", head).groups()
    return w, h, int(num) / int(den)


def psnr_y(src_yuv, dec_yuv, w, h, frames):
    frame_bytes = w * h * 3 // 2
    a = np.memmap(src_yuv, dtype=np.uint8, mode="r")
    b = np.memmap(dec_yuv, dtype=np.uint8, mode="r")
    n = min(frames, len(a) // frame_bytes, len(b) // frame_bytes)
    vals = []
    for i in range(n):
        ya = a[i * frame_bytes:i * frame_bytes + w * h].astype(np.int32)
        yb = b[i * frame_bytes:i * frame_bytes + w * h].astype(np.int32)
        mse = float(np.mean((ya - yb) ** 2))
        vals.append(99.0 if mse == 0 else 10 * np.log10(255 * 255 / mse))
    return float(np.mean(vals)), n


def decode(stream, out):
    run(["ffmpeg", "-v", "error", "-y", "-c:v", "libdav1d" if stream.suffix == ".ivf" else "hevc",
         "-i", stream, "-f", "rawvideo", "-pix_fmt", "yuv420p", out])


def bd_rate(ref, test):
    """Bjontegaard delta rate in percent; points are (kbps, psnr)."""
    r1, p1 = np.log([p[0] for p in ref]), np.array([p[1] for p in ref])
    r2, p2 = np.log([p[0] for p in test]), np.array([p[1] for p in test])
    lo, hi = max(p1.min(), p2.min()), min(p1.max(), p2.max())
    if hi <= lo:
        return float("nan")
    f1, f2 = np.polyfit(p1, r1, 3), np.polyfit(p2, r2, 3)
    i1, i2 = np.polyint(f1), np.polyint(f2)
    a1 = (np.polyval(i1, hi) - np.polyval(i1, lo)) / (hi - lo)
    a2 = (np.polyval(i2, hi) - np.polyval(i2, lo)) / (hi - lo)
    return float((np.exp(a2 - a1) - 1) * 100)


def bd_rate_linear(ref, test, cap=None):
    """bd_rate with straight lines between the points instead of a cubic fit,
    ignoring points above cap: for a metric that saturates, such as VMAF."""
    def curve(pts):
        out = []
        for q, r in sorted((p[1], np.log(p[0])) for p in pts if cap is None or p[1] <= cap):
            if not out or q > out[-1][0] + 1e-9:
                out.append((q, r))
        return np.array([p[0] for p in out]), np.array([p[1] for p in out])

    q1, r1 = curve(ref)
    q2, r2 = curve(test)
    if len(q1) < 2 or len(q2) < 2:
        return float("nan")
    lo, hi = max(q1[0], q2[0]), min(q1[-1], q2[-1])
    if hi <= lo:
        return float("nan")
    q = np.linspace(lo, hi, 401)
    d = np.interp(q, q2, r2) - np.interp(q, q1, r1)
    return float((np.exp((d[0] / 2 + d[1:-1].sum() + d[-1] / 2) / (len(d) - 1)) - 1) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--intra", action="store_true", help="all key frames")
    ap.add_argument("--refs", default="svt10,svt8")
    ap.add_argument("--ours", default="", help="extra av1cuda options")
    ap.add_argument("--qs", default="50,80,110,140,170,200")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    clip = Path(args.clip)
    w, h, fps = y4m_info(clip)
    WORK.mkdir(parents=True, exist_ok=True)
    src = WORK / "src.yuv"
    run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-frames:v", args.frames, "-f", "rawvideo",
         "-pix_fmt", "yuv420p", src])
    dec = WORK / "dec.yuv"
    curves = {}

    pts = []
    for q in [int(v) for v in args.qs.split(",")]:
        ivf = WORK / "ours.ivf"
        cmd = [ENC, "-i", clip, "-o", ivf, "--frames", args.frames, "--q", q] + args.ours.split()
        if args.intra:
            cmd += ["--keyint", 1]
        t0 = time.perf_counter()
        run(cmd)
        dt = time.perf_counter() - t0
        decode(ivf, dec)
        psnr, n = psnr_y(src, dec, w, h, args.frames)
        kbps = ivf.stat().st_size * 8 * fps / n / 1000
        pts.append((kbps, psnr))
        print(f"av1cuda q{q:<4} {kbps:10.1f} kbps  {psnr:6.3f} dB  {n / dt:7.1f} fps")
    curves["av1cuda"] = pts

    for name in [r for r in args.refs.split(",") if r]:
        opts, qopt, qvals = REFS[name]
        pts = []
        for qv in qvals:
            out = WORK / ("ref.mkv" if "hevc" in name else "ref.ivf")
            cmd = ["ffmpeg", "-hide_banner", "-y", "-benchmark", "-i", clip, "-frames:v", args.frames]
            cmd += opts + [qopt, qv]
            if args.intra:
                cmd += ["-g", 1]
            else:
                cmd += ["-g", 9999]
            cmd += [out]
            log = run(cmd)
            rt = re.search(r"rtime=([\d.]+)s", log)
            decode(out, dec)
            psnr, n = psnr_y(src, dec, w, h, args.frames)
            kbps = out.stat().st_size * 8 * fps / n / 1000
            pts.append((kbps, psnr))
            speed = n / float(rt.group(1)) if rt else 0
            print(f"{name:<8}{qopt[1:]}{qv:<4} {kbps:10.1f} kbps  {psnr:6.3f} dB  {speed:7.1f} fps")
        curves[name] = pts

    print()
    for name, pts in curves.items():
        if name != "av1cuda":
            print(f"BD-rate av1cuda vs {name}: {bd_rate(pts, curves['av1cuda']):+.1f}%")
    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
