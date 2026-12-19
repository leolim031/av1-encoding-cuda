"""Bitstream conformance test: encodes clips with many option sets and checks
that ffmpeg's libdav1d and libaom-av1 decoders both reproduce the encoder's own
reconstruction bit for bit.

Usage: python tests/conformance.py [--quick] [--keep]
Temporary files go to work/conformance and are removed afterwards.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENC = ROOT / "build" / "av1cuda" / "av1cuda.exe"
WORK = ROOT / "work" / "conformance"


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(str(c) for c in cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_clip(name, source, vf, frames):
    """Derives a test clip from a source clip with an ffmpeg filter."""
    out = WORK / f"{name}.y4m"
    if not out.exists():
        run(["ffmpeg", "-v", "error", "-y", "-i", source, "-vf", vf, "-frames:v", frames,
             "-pix_fmt", "yuv420p", out])
    return out


EXTRA = []


def check(clip, opts, frames, label):
    ivf, recon = WORK / "t.ivf", WORK / "recon.yuv"
    out = run([ENC, "-i", clip, "-o", ivf, "--recon", recon, "--frames", frames] + opts + EXTRA)
    want = md5(recon)
    ok = True
    for dec in ("libdav1d", "libaom-av1"):
        yuv = WORK / f"{dec}.yuv"
        try:
            run(["ffmpeg", "-v", "error", "-y", "-c:v", dec, "-i", ivf, "-f", "rawvideo",
                 "-pix_fmt", "yuv420p", yuv])
            got = md5(yuv) if yuv.stat().st_size == recon.stat().st_size else "size differs"
        except RuntimeError as e:
            got = "decode error: " + str(e).strip().splitlines()[-1][:120]
        if got != want:
            ok = False
            print(f"  MISMATCH {dec}: {got}")
    print(f"{'ok  ' if ok else 'FAIL'} {label:<46} {out.strip()}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small subset")
    ap.add_argument("--keep", action="store_true", help="keep work/conformance")
    ap.add_argument("--gpu", action="store_true",
                    help="inter frames on the GPU, each one compared with the CPU reference")
    args = ap.parse_args()
    if args.gpu:
        EXTRA.append("--gpu-check")
    WORK.mkdir(parents=True, exist_ok=True)
    foreman = ROOT / "testdata" / "foreman_cif.y4m"
    ped = ROOT / "testdata" / "pedestrian_area_1080p25.y4m"

    bus = ROOT / "testdata" / "bus_cif.y4m"
    crowd = ROOT / "testdata" / "crowd_run_1080p50.y4m"
    clips = {
        "cif": foreman,
        "bus": bus,
        "odd351x287": make_clip("odd351x287", foreman, "crop=351:287:0:0:exact=1", 6),
        "tiny72x40": make_clip("tiny72x40", foreman, "crop=72:40:100:100", 6),
        "w8x8": make_clip("w8x8", foreman, "crop=8:8:100:100", 6),
        "w130x66": make_clip("w130x66", foreman, "crop=130:66:60:60", 6),
        # Five frames of the face, then the building site: a scene change.
        "cut": make_clip("cut", foreman, "select='lt(n,5)+gte(n,285)',setpts=N/FRAME_RATE/TB", 14),
    }
    if not args.quick:
        clips["1080p"] = ped
        clips["crowd"] = crowd

    # Key frames only.
    intra = []
    for bs in (8, 16, 32, 64):
        intra.append(("cif", ["--partition", "fixed", "--min-block", bs, "--max-block", bs,
                              "--intra-modes", 0], 2, f"fixed {bs} dc"))
    for q in (1, 20, 60, 120, 200, 255):
        intra.append(("cif", ["--q", q], 2, f"variance q{q}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        intra.append((name, ["--q", 80], 3, f"{name} q80"))
        intra.append((name, ["--q", 40, "--fuzz", 7], 3, f"{name} fuzz"))
    for seed in range(1, 4 if args.quick else 13):
        intra.append(("cif", ["--q", 10 + seed * 19, "--fuzz", seed], 2, f"cif fuzz seed {seed}"))
    intra.append(("cif", ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4], 2,
                  "cif 2x2 tiles"))
    intra.append(("cif", ["--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 8, "--fuzz", 3],
                  2, "cif 4x4 tiles fuzz"))
    if not args.quick:
        intra.append(("1080p", ["--q", 100], 2, "1080p q100"))
        intra.append(("1080p", ["--q", 60, "--fuzz", 5], 2, "1080p fuzz"))
        intra.append(("1080p", ["--q", 140, "--tile-cols-log2", 2, "--tile-rows-log2", 2,
                                "--threads", 16], 2, "1080p 4x4 tiles"))
        intra.append(("1080p", ["--q", 30, "--tile-cols-log2", 3, "--tile-rows-log2", 1,
                                "--threads", 16, "--fuzz", 9], 2, "1080p 8x2 tiles fuzz"))
    cases = [(c, ["--keyint", 1] + o, f, "intra " + l) for c, o, f, l in intra]

    # One key frame followed by inter frames, unless --keyint says otherwise.
    for q in (1, 20, 60, 120, 200, 255):
        cases.append(("cif", ["--q", q], 6, f"inter q{q}"))
    for q in (40, 160):
        cases.append(("bus", ["--q", q, "--threads", 8], 8, f"inter bus q{q}"))
    for bs in (8, 16, 32, 64):
        cases.append(("bus", ["--min-block", bs, "--max-block", bs], 4, f"inter fixed {bs}"))
    cases.append(("cif", ["--keyint", 3], 8, "inter keyint 3"))
    cases.append(("cif", ["--keyint", 0, "--fuzz", 21], 8, "inter keyint 0 fuzz"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--q", 80], 6, f"inter {name} q80"))
        cases.append((name, ["--q", 40, "--fuzz", 7], 6, f"inter {name} fuzz"))
    for seed in range(1, 4 if args.quick else 13):
        cases.append(("cif", ["--q", 10 + seed * 19, "--fuzz", seed], 5, f"inter fuzz seed {seed}"))
    cases.append(("bus", ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4], 5,
                  "inter 2x2 tiles"))
    cases.append(("cif", ["--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 8, "--fuzz", 3],
                  5, "inter 4x4 tiles fuzz"))
    # Tools of inter frames switched off or turned up, rate control, scene change.
    cases.append(("cif", ["--deblock", 0], 6, "inter no deblocking"))
    cases.append(("cif", ["--deblock", 3, "--q", 200], 6, "inter strong deblocking"))
    cases.append(("bus", ["--wide-range", 0, "--spread-passes", 0, "--share-passes", 0], 5,
                  "inter plain search"))
    cases.append(("bus", ["--wide-range", 24, "--spread-passes", 3], 5, "inter wide search"))
    cases.append(("cif", ["--cdf-update", 0], 6, "inter default cdfs"))
    cases.append(("cif", ["--key-q-offset", 0, "--keyint", 4], 9, "inter key q offset 0"))
    cases.append(("cif", ["--bitrate", 300], 14, "inter bitrate 300"))
    cases.append(("bus", ["--bitrate", 120, "--threads", 8], 14, "inter bus bitrate 120"))
    cases.append(("cut", ["--q", 120], 14, "inter scene change"))
    cases.append(("cut", ["--bitrate", 200, "--scenecut", 0], 14, "inter scene change ignored"))
    if not args.quick:
        cases.append(("1080p", ["--q", 120, "--tile-cols-log2", 0, "--tile-rows-log2", 0], 4,
                      "inter 1080p one tile"))
        cases.append(("1080p", ["--bitrate", 2500, "--threads", 16], 8, "inter 1080p bitrate"))
        cases.append(("1080p", ["--q", 100, "--threads", 16], 4, "inter 1080p q100"))
        cases.append(("crowd", ["--q", 80, "--threads", 16], 4, "inter crowd q80"))
        cases.append(("1080p", ["--q", 60, "--fuzz", 5, "--threads", 16], 3, "inter 1080p fuzz"))
        cases.append(("crowd", ["--q", 140, "--tile-cols-log2", 2, "--tile-rows-log2", 2,
                                "--threads", 16], 4, "inter crowd 4x4 tiles"))
        cases.append(("1080p", ["--q", 30, "--tile-cols-log2", 3, "--tile-rows-log2", 1,
                                "--threads", 16, "--fuzz", 9], 3, "inter 1080p 8x2 tiles fuzz"))

    failed = 0
    for clip, opts, frames, label in cases:
        if not check(clips[clip], opts, frames, label):
            failed += 1
    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    print(f"\n{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
