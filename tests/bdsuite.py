"""BD-rate of av1cuda over a set of clips, for tuning and for comparisons.

Encodes every clip at several quantizers with av1cuda (PSNR-Y as the encoder
reports it, which the conformance test ties to the decoders) and compares the
curve with reference encoders in ffmpeg and with earlier av1cuda runs.

Usage:
  python tests/bdsuite.py [--ours "extra av1cuda options"] [--label NAME]
                          [--base NAME] [--clips ped,crowd] [--refs svt10,hevc_nvenc]
                          [--frames 60] [--qs 60,90,...] [--vmaf] [--anchor REF]

--label stores the curves of this run under NAME; --base prints the BD-rate
against a stored run. --vmaf also measures VMAF (default model) for every
stream and prints a second table. --anchor REF[,REF] prints every encoder,
av1cuda included, against those references instead of av1cuda against each.
Reference curves and derived clips are cached in work/bdsuite (delete the
directory to rebuild them).
Run it with the system Python (needs numpy), not the project's venv.
"""
import argparse
import json
import re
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

SVT_CRF = [20, 27, 34, 41, 48, 55]
X26X_CRF = [19, 23, 27, 31, 35, 39]
NV_QP = [20, 24, 28, 32, 36, 40]
NV_H264_QP = [22, 26, 30, 34, 38, 42]

# name -> (ffmpeg encoder options, quality option, quality values)
REFS = {
    "svt12": (["-c:v", "libsvtav1", "-preset", "12"], "-crf", SVT_CRF),
    "svt10": (["-c:v", "libsvtav1", "-preset", "10"], "-crf", SVT_CRF),
    "svt8": (["-c:v", "libsvtav1", "-preset", "8"], "-crf", SVT_CRF),
    "svt6": (["-c:v", "libsvtav1", "-preset", "6"], "-crf", SVT_CRF),
    "svt4": (["-c:v", "libsvtav1", "-preset", "4"], "-crf", SVT_CRF),
    "x264_medium": (["-c:v", "libx264", "-preset", "medium"], "-crf", X26X_CRF),
    "x265_medium": (["-c:v", "libx265", "-preset", "medium"], "-crf", X26X_CRF),
    # The card's own encoders. Plain name: the preset's default, 3 B-frames;
    # _p: P frames only; _p7: slowest preset; _p7b5: 5 B-frames, each one a
    # reference; _p7cq: the encoder's own rate control (constant quality VBR).
    "hevc_nvenc": (["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp"], "-qp", NV_QP),
    "hevc_nvenc_p": (["-c:v", "hevc_nvenc", "-preset", "p5", "-rc", "constqp", "-bf", "0"], "-qp",
                     NV_QP),
    "hevc_nvenc_p7": (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "constqp",
                       "-bf", "3", "-b_ref_mode", "middle"], "-qp", NV_QP),
    "hevc_nvenc_p7b5": (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "constqp",
                         "-bf", "5", "-b_ref_mode", "each"], "-qp", NV_QP),
    "hevc_nvenc_p7cq": (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr",
                         "-b:v", "0", "-bf", "3", "-b_ref_mode", "middle"], "-cq",
                        [22, 26, 30, 34, 38, 42]),
    # Everything the card offers for quality: 5 B-frames, lookahead, two passes.
    "hevc_nvenc_uhq": (["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "uhq", "-rc", "vbr",
                        "-b:v", "0", "-multipass", "fullres", "-rc-lookahead", "32",
                        "-b_ref_mode", "each"], "-cq", [22, 26, 30, 34, 38, 42]),
    "h264_nvenc": (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp"], "-qp", NV_H264_QP),
    "h264_nvenc_p": (["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "constqp", "-bf", "0"], "-qp",
                     NV_H264_QP),
    "h264_nvenc_p7": (["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "constqp",
                       "-bf", "3", "-b_ref_mode", "middle"], "-qp", NV_H264_QP),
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


def raw_source(name, clip, frames):
    out = WORK / f"src_{name}_{frames}.yuv"
    if not out.exists():
        bdrate.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-frames:v", frames, "-f", "rawvideo",
                    "-pix_fmt", "yuv420p", out])
    return out


def vmaf(src, dec, w, h, frames):
    raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", 25]
    out = bdrate.run(["ffmpeg", "-hide_banner"] + raw + ["-i", dec] + raw + ["-i", src] +
                     ["-frames:v", frames, "-lavfi", "libvmaf=n_threads=8", "-f", "null", "-"])
    return float(re.search(r"VMAF score: ([\d.]+)", out).group(1))


def tiles_for(width):
    return [] if width <= 640 else (["--tile-cols-log2", 2, "--tile-rows-log2", 1] if width <= 1280
                                    else ["--tile-cols-log2", 3, "--tile-rows-log2", 2])


def ours_point(name, clip, src, frames, q, extra, with_vmaf):
    w, h, fps = bdrate.y4m_info(clip)
    ivf = WORK / f"ours_{name}_{q}.ivf"
    cmd = [ENC, "-i", clip, "-o", ivf, "--frames", frames, "--q", q, "--gpu", "--threads", 16]
    out = bdrate.run(cmd + tiles_for(w) + extra)
    m = re.search(r"kbps ([\d.]+)\s+psnr_y ([\d.]+)", out)
    if not m:
        raise RuntimeError(f"no result from {' '.join(str(c) for c in cmd + tiles_for(w) + extra)}:\n{out}")
    point = [float(m.group(1)), float(m.group(2))]
    if with_vmaf:
        dec = WORK / f"ours_{name}_{q}.yuv"
        bdrate.decode(ivf, dec)
        point.append(vmaf(src, dec, w, h, frames))
        dec.unlink()
    ivf.unlink()
    return point


def ref_curve(name, ref, clip, src, frames, cache, with_vmaf):
    key = f"{ref}/{name}/{frames}"
    if key in cache and (not with_vmaf or len(cache[key][0]) > 2):
        return cache[key]
    w, h, fps = bdrate.y4m_info(clip)
    dec = WORK / "dec.yuv"
    opts, qopt, qvals = REFS[ref]
    pts = []
    for qv in qvals:
        out = WORK / ("ref.ivf" if "svt" in ref or "aom" in ref else "ref.mkv")
        bdrate.run(["ffmpeg", "-hide_banner", "-y", "-i", clip, "-frames:v", frames] + opts +
                   [qopt, qv, "-g", 9999, out])
        if out.suffix == ".ivf":
            bdrate.decode(out, dec)
        else:
            bdrate.run(["ffmpeg", "-v", "error", "-y", "-i", out, "-f", "rawvideo", "-pix_fmt",
                        "yuv420p", dec])
        psnr, n = bdrate.psnr_y(src, dec, w, h, frames)
        point = [out.stat().st_size * 8 * fps / n / 1000, psnr]
        if with_vmaf:
            point.append(vmaf(src, dec, w, h, frames))
        pts.append(point)
        out.unlink()
    dec.unlink()
    cache[key] = pts
    return pts


def table(title, names, cols, rows):
    print(title)
    print(f"{'clip':<10}" + "".join(f"{c:>16}" for c in cols))
    for n in names:
        print(f"{n:<10}" + "".join(f"{v:>+15.1f}%" for v in rows[n]))
    print(f"{'mean':<10}" + "".join(f"{sum(rows[n][i] for n in names) / len(names):>+15.1f}%"
                                    for i in range(len(cols))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--base", default="")
    ap.add_argument("--clips", default=",".join(CLIPS))
    ap.add_argument("--refs", default="svt10,hevc_nvenc,hevc_nvenc_p")
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--qs", default="60,90,120,150,180,210")
    ap.add_argument("--vmaf", action="store_true", help="measure VMAF too")
    ap.add_argument("--anchor", default="", help="print every encoder against these references")
    ap.add_argument("--points", action="store_true", help="print the rate points")
    ap.add_argument("--enc", default="", help="the av1cuda executable to measure (default: the build)")
    args = ap.parse_args()
    if args.enc:
        global ENC
        ENC = Path(args.enc).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    cache_file = WORK / "curves.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    names = [c for c in args.clips.split(",") if c]
    refs = [r for r in args.refs.split(",") if r]
    anchors = [a for a in args.anchor.split(",") if a]
    refs += [a for a in anchors if a not in refs]
    qs = [int(v) for v in args.qs.split(",")]
    extra = args.ours.split()

    clips = {n: clip_path(n, args.frames) for n in names}
    srcs = {n: raw_source(n, clips[n], args.frames) for n in names}
    jobs = [(n, q) for n in names for q in qs]
    with ThreadPoolExecutor(max_workers=3) as pool:
        res = list(pool.map(lambda j: ours_point(j[0], clips[j[0]], srcs[j[0]], args.frames, j[1],
                                                 extra, args.vmaf), jobs))
    curves = {"av1cuda": {n: [res[i] for i, j in enumerate(jobs) if j[0] == n] for n in names}}
    if args.label:
        for n in names:
            cache[f"ours:{args.label}/{n}/{args.frames}"] = curves["av1cuda"][n]
    for r in refs:
        curves[r] = {}
        for n in names:
            curves[r][n] = ref_curve(n, r, clips[n], srcs[n], args.frames, cache, args.vmaf)
            cache_file.write_text(json.dumps(cache))
    if args.base:
        curves[args.base] = {n: cache[f"ours:{args.base}/{n}/{args.frames}"] for n in names}

    # Each metric is a column of the rate points: 1 is PSNR-Y, 2 is VMAF. VMAF
    # saturates near 100, so its curves are compared below 99 and without a fit.
    for metric, col in [("PSNR-Y", 1)] + ([("VMAF", 2)] if args.vmaf else []):
        def bd(ref, test, n):
            a = [(p[0], p[col]) for p in curves[ref][n]]
            b = [(p[0], p[col]) for p in curves[test][n]]
            return bdrate.bd_rate(a, b) if col == 1 else bdrate.bd_rate_linear(a, b, 99)
        for anchor in anchors:
            cols = [c for c in curves if c != anchor]
            rows = {n: [bd(anchor, c, n) for c in cols] for n in names}
            table(f"{metric}: bitrate for the same quality, relative to {anchor}", names, cols, rows)
        if not anchors:
            cols = [c for c in curves if c != "av1cuda"]
            rows = {n: [bd(c, "av1cuda", n) for c in cols] for n in names}
            table(f"{metric}: bitrate of av1cuda for the same quality, relative to each", names, cols,
                  rows)
    if args.points:
        for n in names:
            print(n + "  " + "  ".join(f"{p[0]:.0f}k/{p[1]:.2f}" + (f"/{p[2]:.1f}" if len(p) > 2 else "")
                                      for p in curves["av1cuda"][n]))
    for f in srcs.values():
        f.unlink()
    cache_file.write_text(json.dumps(cache))
    return 0


if __name__ == "__main__":
    sys.exit(main())
