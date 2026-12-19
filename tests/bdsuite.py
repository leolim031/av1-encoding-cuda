"""BD-rate of av1cuda over a set of clips, for tuning.

Encodes every clip at several quantizers with av1cuda (PSNR-Y as the encoder
reports it, which the conformance test ties to the decoders) and compares the
curve with reference encoders in ffmpeg and with earlier av1cuda runs.

Usage:
  python tests/bdsuite.py [--ours "extra av1cuda options"] [--label NAME]
                          [--base NAME] [--clips ped,crowd] [--refs svt10,hevc_nvenc]
                          [--frames 60] [--qs 60,90,...]

--label stores the curves of this run under NAME; --base prints the BD-rate
against a stored run. Reference curves and derived clips are cached in
work/bdsuite (delete the directory to rebuild them).
Run it with the system Python (needs numpy), not the project's venv.
"""
import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
import bdrate  # noqa: E402

ENC = ROOT / "build" / "av1cuda" / "av1cuda.exe"
WORK = ROOT / "work" / "bdsuite"
DATA = ROOT / "testdata"

# name -> (source, ffmpeg options that derive the clip, or None to use the source)
CLIPS = {
    "ped": (DATA / "pedestrian_area_1080p25.y4m", None),
    "crowd": (DATA / "crowd_run_1080p50.y4m", None),
    "foreman": (DATA / "foreman_cif.y4m", None),
    "bus": (DATA / "bus_cif.y4m", None),
    "ped720": (DATA / "pedestrian_area_1080p25.y4m",
               ["-vf", "select=gte(n\\,200),scale=1280:720:flags=lanczos"]),
    "crowd720": (DATA / "crowd_run_1080p50.y4m",
                 ["-vf", "select=gte(n\\,250),scale=1280:720:flags=lanczos"]),
}

REFS = {
    "svt10": (["-c:v", "libsvtav1", "-preset", "10"], "-crf", [20, 27, 34, 41, 48, 55]),
    "svt12": (["-c:v", "libsvtav1", "-preset", "12"], "-crf", [20, 27, 34, 41, 48, 55]),
    # The card's own HEVC encoder: default B-frames, and P frames only.
    "hevc_nvenc": (["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp"], "-qp",
                   [20, 24, 28, 32, 36, 40]),
    "hevc_nvenc_p": (["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-bf", "0"], "-qp",
                     [20, 24, 28, 32, 36, 40]),
    "h264_nvenc_p": (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-bf", "0"], "-qp",
                     [22, 26, 30, 34, 38, 42]),
}


def clip_path(name, frames):
    source, derive = CLIPS[name]
    if derive is None:
        return source
    out = WORK / f"{name}_{frames}.y4m"
    if not out.exists():
        bdrate.run(["ffmpeg", "-v", "error", "-y", "-i", source] + derive +
                   ["-frames:v", frames, "-pix_fmt", "yuv420p", out])
    return out


def tiles_for(width):
    return [] if width <= 640 else (["--tile-cols-log2", 2, "--tile-rows-log2", 1] if width <= 1280
                                    else ["--tile-cols-log2", 3, "--tile-rows-log2", 2])


def ours_point(clip, frames, q, extra, tag):
    w, h, fps = bdrate.y4m_info(clip)
    ivf = WORK / f"ours_{tag}.ivf"
    cmd = [ENC, "-i", clip, "-o", ivf, "--frames", frames, "--q", q, "--gpu", "--threads", 16]
    out = bdrate.run(cmd + tiles_for(w) + extra)
    m = re.search(r"kbps ([\d.]+)\s+psnr_y ([\d.]+)", out)
    if not m:
        raise RuntimeError(f"no result from {' '.join(str(c) for c in cmd + tiles_for(w) + extra)}:\n{out}")
    return float(m.group(1)), float(m.group(2))


def ref_curve(name, ref, clip, frames, cache):
    key = f"{ref}/{name}/{frames}"
    if key in cache:
        return cache[key]
    w, h, fps = bdrate.y4m_info(clip)
    src, dec = WORK / "src.yuv", WORK / "dec.yuv"
    bdrate.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-frames:v", frames, "-f", "rawvideo",
                "-pix_fmt", "yuv420p", src])
    opts, qopt, qvals = REFS[ref]
    pts = []
    for qv in qvals:
        out = WORK / ("ref.mkv" if "nvenc" in ref else "ref.ivf")
        bdrate.run(["ffmpeg", "-hide_banner", "-y", "-i", clip, "-frames:v", frames] + opts +
                   [qopt, qv, "-g", 9999, out])
        if out.suffix == ".ivf":
            bdrate.decode(out, dec)
        else:
            bdrate.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-f", "rawvideo", "-pix_fmt",
                        "yuv420p", dec])
        psnr, n = bdrate.psnr_y(src, dec, w, h, frames)
        pts.append((out.stat().st_size * 8 * fps / n / 1000, psnr))
    cache[key] = pts
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--clips", default=",".join(CLIPS))
    ap.add_argument("--refs", default="svt10,hevc_nvenc,hevc_nvenc_p")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--qs", default="60,90,120,150,180,210")
    ap.add_argument("--points", action="store_true", help="print the rate points")
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    cache_file = WORK / "curves.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    names = [c for c in args.clips.split(",") if c]
    refs = [r for r in args.refs.split(",") if r]
    qs = [int(v) for v in args.qs.split(",")]
    extra = args.ours.split()

    clips = {n: clip_path(n, args.frames) for n in names}
    jobs = [(n, q) for n in names for q in qs]
    with ThreadPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(lambda j: ours_point(clips[j[0]], args.frames, j[1], extra,
                                                 f"{j[0]}_{j[1]}"), jobs))
    ours = {n: [res[i] for i, j in enumerate(jobs) if j[0] == n] for n in names}
    for f in WORK.glob("ours_*.ivf"):
        f.unlink()

    cols = refs + ([args.base] if args.base else [])
    print(f"{'clip':<10}" + "".join(f"{c:>14}" for c in cols))
    sums = [0.0] * len(cols)
    for n in names:
        row = []
        for r in refs:
            row.append(bdrate.bd_rate(ref_curve(n, r, clips[n], args.frames, cache), ours[n]))
        if args.base:
            row.append(bdrate.bd_rate(cache[f"ours:{args.base}/{n}/{args.frames}"], ours[n]))
        for i, v in enumerate(row):
            sums[i] += v
        print(f"{n:<10}" + "".join(f"{v:>+13.1f}%" for v in row))
        if args.points:
            print("          " + "  ".join(f"{k:.0f}k/{p:.2f}" for k, p in ours[n]))
        if args.label:
            cache[f"ours:{args.label}/{n}/{args.frames}"] = ours[n]
    print(f"{'mean':<10}" + "".join(f"{s / len(names):>+13.1f}%" for s in sums))
    for f in (WORK / "src.yuv", WORK / "dec.yuv", WORK / "ref.ivf", WORK / "ref.mkv"):
        if f.exists():
            f.unlink()
    cache_file.write_text(json.dumps(cache))
    return 0


if __name__ == "__main__":
    sys.exit(main())
