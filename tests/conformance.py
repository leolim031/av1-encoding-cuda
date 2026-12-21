"""Bitstream conformance test: encodes clips with many option sets and checks
that ffmpeg's libdav1d and libaom-av1 decoders both reproduce the encoder's own
reconstruction bit for bit. With --gpu it also feeds H.264 and HEVC streams
through the hardware decoder (--nvdec) and checks that the result is the one
the decoded frames give as a y4m file.

Usage: python tests/conformance.py [--quick] [--keep] [--gpu]
Temporary files go to work/conformance and are removed afterwards.
"""
import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

# Every tool at once, those too that no preset turns on: the search in the
# second reference and the decisions the entropy coder makes on the CPU.
ALL_TOOLS = ["--cdef", 1, "--cdef-bits", 2, "--refs", 2, "--bframes", 7, "--intra-in-inter", 1,
             "--intra-rounds", 3, "--intra-waves", 15, "--rd-decide", 15, "--leaf-light", 0,
             "--ref2-search", 1, "--share-passes", 4, "--b-share-passes", 2, "--b-pyramid", 1,
             "--b-scene-max", "1e9", "--key-rd", 8, "--intra-rd", 3, "--intra-rd-lambda", "0.10",
             "--inter-rd", 2, "--obmc", 1, "--rect", 2, "--masked-comp", 2, "--filter-intra", 1,
             "--lf-search", 1, "--top-range", 16, "--intra-rdoq", 1, "--intra-tx-search", 1, "--cfl", 1,
             "--inter-rdoq", 1, "--sb-q", 1, "--sb-q-analysis", 1, "--lookahead", 16, "--ref-mvs", 1,
             "--restoration", 1, "--tx-types", 5, "--inter-tx-rd", 2, "--tx-1d", 2, "--interp", 4,
             "--interp-search", 2, "--interp-bias", 8, "--hp-mv", 128, "--hp-bias", 1,
             "--tile-cols-log2", 0, "--tile-rows-log2", 0, "--key-tile-cols-log2", -2,
             "--key-tile-rows-log2", -2]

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
ALWAYS = []  # --extra: options of every encode


def check(clip, opts, frames, label):
    ivf, recon = WORK / "t.ivf", WORK / "recon.yuv"
    out = run([ENC, "-i", clip, "-o", ivf, "--recon", recon, "--frames", frames] + opts + EXTRA + ALWAYS)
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


def check_nvdec(source, codec, opts, frames, label):
    """Encodes `source` as H.264 or HEVC; that stream decoded by the GPU must
    give the bytes that its frames give as a y4m file, both when every frame
    is compared with the CPU and when the encoder runs a frame ahead of its
    output (which changes what the rate control decides)."""
    stream, y4m = WORK / f"nv.{codec}", WORK / "nv.y4m"
    lib = ["-c:v", "libx264"] if codec == "h264" else ["-c:v", "libx265", "-x265-params", "log-level=error"]
    run(["ffmpeg", "-v", "error", "-y", "-i", source, "-frames:v", frames] + lib +
        ["-preset", "fast", "-bf", 2, "-f", codec, stream])
    run(["ffmpeg", "-v", "error", "-y", "-i", stream, y4m])
    ok = check(y4m, opts, frames, label)
    for name, mode in (("checked", EXTRA), ("a frame ahead", ["--gpu", "--no-psnr"])):
        ivf, ref = WORK / "nv.ivf", WORK / "nv_ref.ivf"
        try:
            run([ENC, "-i", y4m, "-o", ref] + opts + mode + ALWAYS)
            run([ENC, "-i", stream, "--nvdec", codec, "-o", ivf] + opts + mode + ALWAYS)
            got = "" if md5(ivf) == md5(ref) else "the streams differ"
        except RuntimeError as e:
            got = str(e).strip().splitlines()[-1][:120]
        if got:
            ok = False
            print(f"  MISMATCH nvdec {name}: {got}")
    return ok


def check_parallel(clip, opts, frames, segment, label):
    """--parallel must write the bytes of one encoder that starts every
    segment with a key frame, and those must pass check()."""
    key = ["--keyint", segment, "--scenecut", 0]
    ok = check(clip, opts + key, frames, label)
    ivf, par = WORK / "t.ivf", WORK / "p.ivf"
    run([ENC, "-i", clip, "-o", par, "--frames", frames, "--parallel", 3, "--segment", segment] +
        opts + key + [e for e in EXTRA if e != "--gpu-check"] + (["--gpu"] if EXTRA else []) + ALWAYS)
    if md5(par) != md5(ivf):
        ok = False
        print(f"  MISMATCH {label}: --parallel writes other bytes")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small subset")
    ap.add_argument("--keep", action="store_true", help="keep work/conformance")
    ap.add_argument("--only", default="", help="run the cases whose name contains this")
    ap.add_argument("--gpu", action="store_true",
                    help="inter frames on the GPU, each one compared with the CPU reference")
    ap.add_argument("--extra", default="", help="options added to every encode, to test a tool everywhere")
    ap.add_argument("--enc", default="", help="the encoder to test, in place of build/av1cuda/av1cuda.exe")
    args = ap.parse_args()
    if args.enc:
        global ENC
        ENC = Path(args.enc).resolve()
    ALWAYS.extend(args.extra.split())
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
        # One row of restoration units over two rows of superblocks.
        "w200x80": make_clip("w200x80", foreman, "crop=200:80:40:100", 6),
        # Five frames of the face, then the building site: a scene change.
        "cut": make_clip("cut", foreman, "select='lt(n,5)+gte(n,285)',setpts=N/FRAME_RATE/TB", 14),
        # Every frame two or three times.
        "dup": make_clip("dup", foreman, "fps=75", 20),
        # More frames than order hints count before they start again.
        "long96x64": make_clip("long96x64", foreman, "crop=96:64:120:100", 280),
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
    # Frames identical to the one before them.
    cases.append(("dup", ["--q", 100], 20, "repeated frames"))
    cases.append(("dup", ["--q", 100, "--keyint", 4], 20, "repeated frames keyint 4"))
    cases.append(("dup", ["--bitrate", 200, "--threads", 4], 20, "repeated frames bitrate 200"))
    cases.append(("dup", ["--q", 100, "--repeat", 0], 20, "repeated frames coded"))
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

    # CDEF: strengths, damping, several strength sets, with the filter off.
    for fixed in ("0,0,0,0", "15,4,15,4", "1,0,0,0", "0,1,0,0", "0,0,7,2", "6,2,0,0", "0,0,0,4",
                  "3,1,9,0"):
        cases.append(("cif", ["--q", 150, "--cdef-fixed", fixed], 5, f"cdef fixed {fixed}"))
    for damping in (3, 4, 5, 6):
        cases.append(("bus", ["--q", 170, "--cdef-damping", damping, "--cdef-fixed", "9,2,5,1"], 4,
                      f"cdef damping {damping}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--q", 140, "--cdef-fixed", "11,4,8,2"], 6, f"cdef {name} strong"))
        cases.append((name, ["--q", 180, "--cdef-bits", 2, "--cdef-strength", 2], 6, f"cdef {name} 4 sets"))
        cases.append((name, ["--q", 90, "--cdef-bits", 3, "--fuzz", 11], 6, f"cdef {name} 8 sets fuzz"))
    for bits in (1, 2, 3):
        cases.append(("cif", ["--q", 60 + 50 * bits, "--cdef-bits", bits], 6, f"cdef {1 << bits} sets"))
        cases.append(("bus", ["--q", 230 - 40 * bits, "--cdef-bits", bits, "--tile-cols-log2", 1,
                              "--tile-rows-log2", 1, "--threads", 4], 5, f"cdef {1 << bits} sets 2x2 tiles"))
    cases.append(("cif", ["--q", 200, "--cdef-strength", 3, "--keyint", 3], 8, "cdef strong keyint 3"))
    cases.append(("cif", ["--q", 255, "--cdef-bits", 3, "--cdef-strength", 2], 6, "cdef q255 8 sets"))
    cases.append(("cif", ["--q", 20, "--cdef-fixed", "4,1,4,1", "--cdef-bits", 1], 6, "cdef q20"))
    cases.append(("cif", ["--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 8, "--fuzz", 3,
                          "--cdef-bits", 2, "--cdef-strength", 2.5], 5, "cdef 4x4 tiles fuzz 4 sets"))
    cases.append(("cif", ["--bitrate", 300, "--cdef-bits", 2], 14, "cdef bitrate 300 4 sets"))
    cases.append(("cut", ["--q", 160, "--cdef-bits", 1], 14, "cdef scene change 2 sets"))
    cases.append(("cif", ["--q", 120, "--cdef-bits", 0], 6, "cdef one set"))
    cases.append(("bus", ["--q", 200, "--cdef-bits", 0, "--threads", 8], 6, "cdef bus one set"))
    cases.append(("cif", ["--cdef", 0], 6, "cdef off"))
    cases.append(("cif", ["--cdef", 0, "--keyint", 1, "--fuzz", 4], 3, "cdef off intra fuzz"))
    cases.append(("cif", ["--deblock", 0, "--q", 180, "--cdef-strength", 2], 6, "cdef without deblocking"))
    for seed in (31, 32, 33):
        cases.append(("cif", ["--q", 40 + seed, "--fuzz", seed, "--cdef-bits", seed % 4,
                              "--cdef-fixed", f"{seed % 16},{seed % 3},{seed % 7},{seed % 5 % 3}"], 5,
                      f"cdef fuzz seed {seed}"))
    if not args.quick:
        cases.append(("1080p", ["--q", 150, "--threads", 16, "--cdef-bits", 2], 4, "cdef 1080p 4 sets"))
        cases.append(("crowd", ["--q", 190, "--threads", 16, "--cdef-strength", 2], 4, "cdef crowd strong"))
        cases.append(("1080p", ["--q", 60, "--fuzz", 5, "--threads", 16, "--cdef-bits", 3,
                                "--cdef-fixed", "7,2,5,1"], 3, "cdef 1080p fuzz 8 sets"))
    # Intra blocks in inter frames: forced (about one block in N), chosen by
    # the encoder, with the limits of the trials, and switched off.
    for q, force in ((1, 1), (60, 1), (120, 2), (200, 5), (255, 1), (255, 3)):
        cases.append(("cif", ["--q", q, "--intra-force", force], 6, f"intra blocks q{q} one in {force}"))
    for bs in (8, 16, 32, 64):
        cases.append(("bus", ["--min-block", bs, "--max-block", bs, "--intra-force", 2, "--q", 100], 4,
                      f"intra blocks fixed {bs}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--q", 100, "--intra-force", 1], 6, f"intra blocks {name} all"))
        cases.append((name, ["--q", 140, "--intra-force", 3, "--cdef-bits", 2], 6, f"intra blocks {name} one in 3"))
        cases.append((name, ["--q", 60], 6, f"intra blocks {name} chosen"))
    cases.append(("bus", ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--intra-force", 2],
                  5, "intra blocks 2x2 tiles"))
    cases.append(("cif", ["--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 8, "--intra-force", 1,
                          "--q", 90], 5, "intra blocks 4x4 tiles all"))
    for rounds, waves in ((1, 15), (4, 15), (2, 1), (3, 2)):
        cases.append(("bus", ["--q", 110, "--intra-force", 2, "--intra-rounds", rounds, "--intra-waves", waves],
                      5, f"intra blocks {rounds} rounds {waves} waves"))
        cases.append(("cif", ["--q", 150, "--intra-rounds", rounds, "--intra-waves", waves], 6,
                      f"intra blocks chosen {rounds} rounds {waves} waves"))
    for bs in (8, 16, 32):
        cases.append(("cif", ["--q", 130, "--intra-max-block", bs], 6, f"intra blocks chosen up to {bs}"))
    cases.append(("cif", ["--deblock", 0, "--intra-force", 2], 6, "intra blocks without deblocking"))
    cases.append(("cif", ["--cdef", 0, "--intra-force", 2, "--q", 180], 6, "intra blocks without cdef"))
    cases.append(("cif", ["--intra-in-inter", 0], 6, "intra blocks off"))
    cases.append(("cif", ["--intra-in-inter", 0, "--fuzz", 17], 5, "intra blocks off fuzz"))
    cases.append(("cif", ["--bitrate", 300, "--intra-gate", 2], 14, "intra blocks bitrate 300"))
    cases.append(("cut", ["--q", 140, "--keyint", 5], 14, "intra blocks scene change keyint 5"))
    cases.append(("dup", ["--q", 120, "--intra-force", 4], 12, "intra blocks repeated frames"))
    if not args.quick:
        cases.append(("1080p", ["--q", 120, "--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 16,
                                "--intra-force", 2], 3, "intra blocks 1080p 4x4 tiles"))
        cases.append(("1080p", ["--q", 150, "--threads", 16], 5, "intra blocks 1080p chosen"))
        cases.append(("crowd", ["--q", 170, "--threads", 16], 4, "intra blocks crowd chosen"))
        cases.append(("1080p", ["--q", 80, "--threads", 16, "--intra-force", 1], 3, "intra blocks 1080p all"))
    # Quantization: rounding offsets, transform blocks zeroed by their cost.
    for lo, hi, zero in ((43, 43, 0), (0, 0, 0), (128, 255, 0), (70, 96, 0.5), (20, 200, 2), (255, 0, 0.03)):
        cases.append(("cif", ["--q", 110, "--inter-round", lo, "--inter-round-high", hi, "--rd-zero", zero], 6,
                      f"quantization round {lo} {hi} zeroing {zero}"))
    cases.append(("bus", ["--q", 30, "--rd-zero", 1.5, "--fuzz", 23], 5, "quantization zeroing fuzz q30"))
    cases.append(("bus", ["--q", 240, "--rd-zero", 0.3, "--intra-force", 3, "--min-block", 64], 5,
                  "quantization zeroing 64x64 blocks"))
    cases.append(("w130x66", ["--q", 150, "--rd-zero", 0.4, "--max-block", 8], 6, "quantization zeroing 8x8 blocks"))
    # B frames: frames coded after the frame that follows them, from that and
    # the one before; their blocks choose one of the two or the mean of both.
    for n in (1, 2, 3):
        cases.append(("cif", ["--bframes", n, "--q", 40 + 50 * n], 10, f"b frames {n}"))
        cases.append(("bus", ["--bframes", n, "--q", 200 - 40 * n, "--keyint", 7], 16, f"b frames {n} keyint 7"))
        cases.append(("cif", ["--bframes", n, "--q", 30 * n, "--fuzz", 50 + n], 8, f"b frames {n} fuzz"))
    for seed in (61, 62, 63, 64, 65, 66):
        cases.append(("bus", ["--bframes", 1 + seed % 3, "--q", 2 * seed, "--fuzz", seed,
                              "--min-block", (8, 8, 16)[seed % 3]], 7, f"b frames fuzz seed {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--bframes", 2, "--q", 110], 9, f"b frames {name}"))
        cases.append((name, ["--bframes", 1, "--q", 70, "--fuzz", 71], 7, f"b frames {name} fuzz"))
    cases.append(("cif", ["--bframes", 2, "--b-compound", 0, "--q", 120], 9, "b frames one reference a block"))
    cases.append(("cif", ["--bframes", 2, "--refs", 1, "--q", 120], 9, "b frames without long-term reference"))
    cases.append(("cif", ["--bframes", 2, "--intra-in-inter", 0, "--cdef", 0, "--q", 150], 9, "b frames plain"))
    cases.append(("cif", ["--bframes", 1, "--intra-force", 2, "--q", 90], 8, "b frames intra blocks"))
    cases.append(("cif", ["--bframes", 2, "--b-q-offset", 0, "--b-comp-bias", -20, "--q", 100], 9,
                  "b frames mostly compound"))
    cases.append(("bus", ["--bframes", 3, "--b-scene-max", 0.23, "--q", 130], 20, "b frames gated by content"))
    cases.append(("bus", ["--bframes", 2, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--fuzz", 81], 7, "b frames 2x2 tiles fuzz"))
    cases.append(("cif", ["--bframes", 2, "--bitrate", 300], 20, "b frames bitrate 300"))
    cases.append(("cut", ["--bframes", 2, "--q", 120], 14, "b frames scene change"))
    cases.append(("dup", ["--bframes", 2, "--q", 100], 20, "b frames repeated frames"))
    cases.append(("dup", ["--bframes", 1, "--bitrate", 200, "--keyint", 6], 20, "b frames repeated frames bitrate"))
    cases.append(("cif", ["--bframes", 3, "--cdf-update", 0, "--q", 140], 9, "b frames default cdfs"))
    if not args.quick:
        cases.append(("1080p", ["--bframes", 2, "--q", 130, "--threads", 16], 7, "b frames 1080p"))
        cases.append(("crowd", ["--bframes", 1, "--q", 90, "--threads", 16, "--fuzz", 91], 5, "b frames crowd fuzz"))
        cases.append(("1080p", ["--bframes", 3, "--bitrate", 2500, "--threads", 16], 9, "b frames 1080p bitrate"))
    # Two references: the frame before and a long-term one, which is the last
    # key frame or a frame that replaced it.
    for q in (1, 60, 150, 255):
        cases.append(("cif", ["--refs", 2, "--q", q], 8, f"two references q{q}"))
    for interval, offset in ((1, 0), (2, -30), (3, 20), (5, -60)):
        cases.append(("bus", ["--refs", 2, "--q", 120, "--gold-interval", interval, "--gold-q-offset", offset],
                      9, f"two references replaced every {interval}"))
    for seed in (41, 42, 43, 44):
        cases.append(("cif", ["--refs", 2, "--q", 20 + seed, "--fuzz", seed, "--gold-interval", seed % 4],
                      7, f"two references fuzz seed {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--refs", 2, "--q", 90, "--gold-interval", 3], 8, f"two references {name}"))
        cases.append((name, ["--refs", 2, "--q", 50, "--fuzz", 13, "--intra-force", 3], 6,
                      f"two references {name} fuzz"))
    cases.append(("bus", ["--refs", 2, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--gold-interval", 2, "--fuzz", 6], 6, "two references 2x2 tiles fuzz"))
    cases.append(("cif", ["--refs", 2, "--ref2-bias", 0, "--q", 130, "--intra-force", 4], 8,
                  "two references no bias with intra blocks"))
    cases.append(("cif", ["--refs", 2, "--keyint", 4, "--gold-interval", 3], 12, "two references keyint 4"))
    cases.append(("cif", ["--refs", 2, "--bitrate", 300, "--gold-interval", 4, "--gold-q-offset", -30], 14,
                  "two references bitrate 300"))
    cases.append(("cut", ["--refs", 2, "--q", 130, "--gold-interval", 3], 14, "two references scene change"))
    cases.append(("dup", ["--refs", 2, "--q", 110, "--gold-interval", 2], 20, "two references repeated frames"))
    cases.append(("dup", ["--refs", 2, "--q", 110, "--gold-interval", 1, "--keyint", 7], 20,
                  "two references repeated frames keyint 7"))
    cases.append(("cif", ["--refs", 2, "--cdef", 0, "--deblock", 0, "--intra-in-inter", 0, "--gold-interval", 2],
                  8, "two references no filters"))
    if not args.quick:
        cases.append(("1080p", ["--refs", 2, "--q", 130, "--threads", 16, "--gold-interval", 2], 6,
                      "two references 1080p"))
        cases.append(("crowd", ["--refs", 2, "--q", 170, "--threads", 16, "--fuzz", 8], 4,
                      "two references crowd fuzz"))
    # Decisions of inter frames by what a choice costs to code (--rd-decide), a
    # motion search in the second reference, sharing of vector pairs in B frames.
    for bits in (1, 2, 4, 8, 15):
        cases.append(("cif", ["--rd-decide", bits, "--q", 60 + 12 * bits], 8, f"cost decisions {bits}"))
        cases.append(("bus", ["--rd-decide", bits, "--q", 200 - 9 * bits, "--bframes", 0], 6,
                      f"cost decisions {bits}, no b frames"))
    best = ["--rd-decide", 15, "--ref2-search", 1, "--b-share-passes", 2]
    cases.append(("bus", best + ["--q", 130, "--gold-interval", 3], 9, "cost decisions with second search"))
    cases.append(("bus", best + ["--q", 100, "--bframes", 2], 10, "cost decisions 2 b frames"))
    cases.append(("bus", best + ["--q", 70, "--fuzz", 31], 7, "cost decisions fuzz"))
    cases.append(("cif", best + ["--q", 160, "--intra-force", 2, "--cdef-bits", 2], 7, "cost decisions intra blocks"))
    cases.append(("cif", best + ["--mode-lambda", 0.3, "--mode-block-bits", 0, "--q", 110], 7,
                  "cost decisions strong lambda"))
    cases.append(("cif", best + ["--mode-lambda", 0.01, "--mode-block-bits", 20, "--q", 220], 7,
                  "cost decisions weak lambda"))
    cases.append(("cif", ["--ref2-search", 1, "--bframes", 0, "--q", 90], 8, "second search alone"))
    cases.append(("cif", ["--ref2-search", 1, "--refs", 1, "--bframes", 2, "--q", 140], 9,
                  "second search without long-term reference"))
    cases.append(("cif", ["--b-share-passes", 3, "--bframes", 1, "--q", 150], 9, "vector pairs shared"))
    cases.append(("bus", best + ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--q", 120], 7,
                  "cost decisions 2x2 tiles"))
    cases.append(("bus", best + ["--min-block", 16, "--max-block", 32, "--q", 90], 6, "cost decisions 16 to 32"))
    cases.append(("cif", best + ["--bitrate", 300], 14, "cost decisions bitrate 300"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, best + ["--q", 100], 9, f"cost decisions {name}"))
    # Key frames decided by rate and distortion, and their own tiles.
    for n, q in ((1, 20), (3, 120), (8, 220), (3, 1), (2, 255)):
        cases.append(("cif", ["--keyint", 1, "--key-rd", n, "--q", q], 2, f"key rd {n} q{q}"))
    cases.append(("bus", ["--keyint", 1, "--key-rd", 3, "--key-satd", 0, "--key-rd-prune", 0], 2, "key rd by sad"))
    cases.append(("bus", ["--keyint", 1, "--key-rd", 4, "--key-round", 60, "--key-lambda", 0.3, "--q", 150], 2,
                  "key rd rounding 60"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--intra-modes", 1, "--adst", 0], 2, "key rd few modes"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--min-block", 16, "--max-block", 32], 2, "key rd 16 to 32"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--partition", "fixed", "--max-block", 16], 2,
                  "key rd fixed partition"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--fuzz", 5], 2, "key rd fuzz"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--cdef", 0, "--deblock", 0], 2, "key rd no filters"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--tile-cols-log2", 1, "--tile-rows-log2", 1,
                          "--threads", 4], 2, "key rd 2x2 tiles"))
    cases.append(("cif", ["--key-rd", 3, "--key-tile-cols-log2", 1, "--key-tile-rows-log2", 1, "--threads", 4,
                          "--tile-cols-log2", 0, "--tile-rows-log2", 0, "--keyint", 4, "--q", 130], 10,
                  "key rd own tiles keyint 4"))
    cases.append(("bus", ["--key-tile-cols-log2", 0, "--key-tile-rows-log2", 0, "--tile-cols-log2", 1,
                          "--tile-rows-log2", 1, "--threads", 4, "--keyint", 3], 7, "key frames one tile"))
    cases.append(("cut", ["--key-rd", 3, "--q", 140], 14, "key rd scene change"))

    # Inter frames whose intra blocks the entropy coder decides.
    for n in (1, 2, 3):
        for q in (60, 140, 210):
            cases.append(("cif", ["--intra-rd", n, "--bframes", 3, "--q", q], 10, f"intra rd {n} q{q}"))
    cases.append(("bus", ["--intra-rd", 3, "--q", 120, "--threads", 1], 8, "intra rd one thread"))
    cases.append(("bus", ["--intra-rd", 3, "--q", 120, "--tile-cols-log2", 1, "--tile-rows-log2", 1,
                          "--threads", 4], 8, "intra rd 2x2 tiles"))
    cases.append(("bus", ["--intra-rd", 3, "--q", 120, "--tile-cols-log2", 0, "--tile-rows-log2", 0], 8,
                  "intra rd one tile"))
    cases.append(("cif", ["--intra-rd", 3, "--cdef", 0, "--deblock", 0], 8, "intra rd no filters"))
    cases.append(("cif", ["--intra-rd", 3, "--restoration", 1, "--bframes", 3], 10, "intra rd restoration"))
    cases.append(("cif", ["--intra-rd", 3, "--min-block", 16, "--max-block", 32], 8, "intra rd 16 to 32"))
    cases.append(("cif", ["--intra-rd", 3, "--intra-rd-min", 16, "--intra-rd-split", 4, "--intra-rd-modes", 6,
                          "--intra-rd-lambda", 0.2, "--intra-rd-prune", 1.1], 8, "intra rd limits"))
    cases.append(("bus", ["--intra-rd", 2, "--bframes", 7, "--skip-mode", 1, "--q", 170], 18,
                  "intra rd pyramid skip mode"))
    cases.append(("cif", ["--intra-rd", 3, "--bitrate", 300], 12, "intra rd bitrate"))
    cases.append(("cut", ["--intra-rd", 3, "--q", 140, "--bframes", 3], 14, "intra rd scene change"))
    cases.append(("cif", ["--intra-rd", 3, "--intra-in-inter", 0], 6, "intra rd without gpu intra"))

    # What the CPU does for the blocks it codes itself: levels by rate and
    # distortion, luma transform types by trial, chroma from luma; and the
    # levels of inter blocks chosen again.
    rd = ["--intra-rdoq", 1, "--intra-tx-search", 1, "--cfl", 1]
    for q in (40, 110, 190):
        cases.append(("cif", ["--keyint", 1, "--key-rd", 4, "--q", q] + rd, 3, f"cpu tools key frames q{q}"))
        cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--bframes", 3, "--tx-types", 4, "--q", q] + rd, 10,
                      f"cpu tools inter q{q}"))
    cases.append(("cif", ["--keyint", 1, "--q", 90] + rd, 3, "cpu tools without key rd"))
    for q in (30, 120, 220):
        cases.append(("cif", ["--keyint", 2, "--intra-rdoq", 0, "--q", q], 4, f"key frames fixed rounding q{q}"))
    cases.append(("bus", [*ALL_TOOLS, "--intra-rdoq", 0, "--inter-rdoq", 0, "--q", 110], 10,
                  "all tools fixed rounding"))
    # Transform types and sizes of inter blocks chosen again on the CPU.
    for n in (1, 2):
        for q in (50, 130, 200):
            cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", n, "--tx-types", 5,
                                  "--bframes", 3, "--q", q], 10, f"inter tx rd {n} q{q}"))
        cases.append(("cif", ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", n, "--tx-type-fuzz", 77,
                              "--q", 90], 8, f"inter tx rd {n} random types"))
        cases.append(("cif", ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", n, "--tx-types", 4,
                              "--sb-q-fuzz", 40, "--q", 110], 8, f"inter tx rd {n} superblock quantizers"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", 2, "--tx-types", 5, "--q", 70], 6,
                      f"inter tx rd {name}"))
    cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", 2, "--tx-types", 5,
                          "--min-block", 64, "--max-block", 64, "--q", 100], 6, "inter tx rd 64x64 blocks"))
    cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--inter-tx-rd", 2, "--tx-types", 5,
                          "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--q", 100], 8,
                  "inter tx rd 2x2 tiles"))
    for seed in (1, 2, 3, 4):
        cases.append(("cif", ["--keyint", 1, "--cfl", 1, "--q", 20 + seed * 40, "--fuzz", seed], 3, f"cfl fuzz seed {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--keyint", 3, "--key-rd", 3, "--intra-rd", 3, "--inter-rdoq", 1, "--q", 80] + rd, 6,
                      f"cpu tools {name}"))
        cases.append((name, ["--keyint", 1, "--cfl", 1, "--fuzz", 11], 3, f"cfl fuzz {name}"))
    cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 3, "--intra-rdoq", 3, "--q", 150], 8, "rdoq with heavy bits"))
    cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--tx-type-fuzz", 77, "--q", 100], 8,
                  "inter rdoq random transform types"))
    cases.append(("cif", ["--intra-rd", 3, "--inter-rdoq", 1, "--sb-q-fuzz", 40, "--q", 120] + rd, 8,
                  "cpu tools superblock quantizers"))
    cases.append(("bus", ["--intra-rd", 3, "--inter-rdoq", 1, "--tile-cols-log2", 1, "--tile-rows-log2", 1,
                          "--threads", 4, "--q", 90] + rd, 8, "cpu tools 2x2 tiles"))
    cases.append(("bus", [*ALL_TOOLS, "--q", 110, "--simd", 0], 10, "all tools without simd"))
    cases.append(("bus", [*ALL_TOOLS, "--q", 110, "--intra-rdoq-trials", 0, "--intra-rd-near", 1.2,
                          "--intra-rd-exit", 2], 10, "all tools trial limits"))
    # Inter blocks the entropy coder decides by the bits it writes: it predicts
    # them on the CPU. With blocks that blend with their neighbours' vectors,
    # blocks cut in two (--rect-bias makes more of them), one-dimensional
    # transform types, and pairs of references blended by a mask.
    ird = [*ALL_TOOLS, "--inter-rd", 2, "--obmc", 0, "--rect", 0, "--tx-1d", 0, "--masked-comp", 0]
    full = [*ALL_TOOLS, "--inter-rd", 2, "--obmc", 1, "--rect", 2, "--tx-1d", 2, "--masked-comp", 2]
    for q in (40, 110, 190):
        cases.append(("bus", ird + ["--q", q], 10, f"inter rd q{q}"))
        cases.append(("bus", ird + ["--obmc", 1, "--q", q], 10, f"inter rd obmc q{q}"))
        cases.append(("bus", ird + ["--rect", 2, "--rect-bias", 0.6, "--q", q], 10, f"inter rd rect q{q}"))
        cases.append(("bus", ird + ["--rect", 1, "--tx-1d", 2, "--rect-bias", 0.7, "--q", q], 10,
                      f"inter rd rect 1d types q{q}"))
        cases.append(("bus", ird + ["--masked-comp", 2, "--bframes", 7, "--q", q], 12, f"inter rd masks q{q}"))
        cases.append(("cif", full + ["--q", q], 10, f"inter rd all q{q}"))
        cases.append(("bus", full + ["--bframes", 7, "--rect-bias", 0.8, "--q", q], 12, f"inter rd all b7 q{q}"))
    cases.append(("bus", ird + ["--inter-rd", 1, "--q", 120], 10, "inter rd anchors only"))
    for n in (0, 1):
        cases.append(("bus", ird + ["--inter-rd-search", n, "--obmc", 1, "--q", 120], 10, f"inter rd search {n}"))
    cases.append(("bus", ird + ["--inter-rd-gate", 4, "--q", 150], 10, "inter rd gate 4"))
    cases.append(("bus", ird + ["--p-compound", 1, "--masked-comp", 2, "--obmc", 1, "--q", 100], 10,
                  "inter rd pairs in anchors"))
    cases.append(("bus", ird + ["--tx-1d", 1, "--q", 90], 10, "inter rd 1d dct"))
    cases.append(("bus", ird + ["--masked-comp", 1, "--rect", 2, "--rect-bias", 0.6, "--q", 130], 10,
                  "inter rd masks by difference"))
    cases.append(("bus", full + ["--p-lambda", 0.7, "--bref-lambda", 1.5, "--b-lambda", 2, "--q", 120], 10,
                  "inter rd lambdas"))
    cases.append(("bus", full + ["--rect-bias", 0.6, "--simd", 0, "--q", 110], 8, "inter rd all without simd"))
    cases.append(("bus", full + ["--rect-bias", 0.6, "--threads", 1, "--q", 140], 8, "inter rd all one thread"))
    cases.append(("bus", full + ["--rect-bias", 0.6, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                                 "--q", 100], 8, "inter rd all 2x2 tiles"))
    cases.append(("bus", full + ["--rect-bias", 0.6, "--tile-cols-log2", 0, "--tile-rows-log2", 0, "--q", 100], 8,
                  "inter rd all one tile"))
    cases.append(("cif", full + ["--bitrate", 300], 12, "inter rd all bitrate"))
    cases.append(("cut", full + ["--q", 140, "--bframes", 7], 16, "inter rd all scene change"))
    cases.append(("cif", full + ["--cdef", 0, "--deblock", 0, "--restoration", 0], 8, "inter rd all no filters"))
    cases.append(("cif", full + ["--min-block", 16, "--max-block", 32, "--rect-bias", 0.6], 8, "inter rd all 16 to 32"))
    cases.append(("cif", full + ["--skip-mode", 1, "--bframes", 7, "--q", 170], 16, "inter rd all skip mode"))
    cases.append(("cif", full + ["--sb-q-fuzz", 40, "--rect-bias", 0.7, "--q", 120], 8, "inter rd all q per superblock"))
    cases.append(("bus", full + ["--tx-type-fuzz", 77, "--rect-bias", 0.7, "--q", 100], 8, "inter rd all fuzzed types"))
    for seed in (201, 202, 203):
        cases.append(("bus", full + ["--q", 20 + (seed - 200) * 55, "--fuzz", seed, "--rect-bias", 0.6], 8,
                      f"inter rd all fuzz seed {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, full + ["--rect-bias", 0.6, "--q", 80], 8, f"inter rd all {name}"))
    # Intra blocks the CPU makes with the recursive filters and with filtered
    # edges; deblocking levels chosen by trial; a wider search of the top level.
    it = ["--filter-intra", 1, "--intra-edge", 1]
    for q in (40, 110, 190):
        cases.append(("cif", ["--keyint", 1, "--q", q, "--filter-intra", 1], 3, f"filter intra key frames q{q}"))
        cases.append(("cif", ["--keyint", 1, "--q", q, "--intra-edge", 1], 3, f"intra edge key frames q{q}"))
        cases.append(("bus", ["--keyint", 1, "--key-rd", 4, "--q", q] + rd + it, 3, f"intra tools key rd q{q}"))
        cases.append(("bus", full + it + ["--lf-search", 1, "--top-range", 16, "--q", q], 10, f"intra tools all q{q}"))
        cases.append(("cif", [*ALL_TOOLS, "--lf-search", 1, "--q", q, "--keyint", 6], 10, f"lf search q{q}"))
    for seed in (301, 302, 303):
        cases.append(("bus", ["--keyint", 2, "--q", 30 + (seed - 300) * 50, "--fuzz", seed] + it, 4,
                      f"intra tools fuzz seed {seed}"))
        cases.append(("bus", full + it + ["--q", 50 + (seed - 300) * 40, "--fuzz", seed], 8,
                      f"intra tools all fuzz seed {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--keyint", 3, "--key-rd", 3, "--q", 80, "--lf-search", 1] + rd + it, 6,
                      f"intra tools {name}"))
        cases.append((name, full + it + ["--lf-search", 1, "--top-range", 24, "--q", 100], 8, f"intra tools all {name}"))
    for n in (1, 2):
        cases.append(("bus", [*ALL_TOOLS, "--intra-rd", n, "--q", 140] + it, 10, f"intra tools intra rd {n}"))
        cases.append(("bus", [*ALL_TOOLS, "--intra-rd", n, "--intra-in-inter", 0, "--q", 140], 10,
                      f"intra rd {n} without gpu intra"))
    cases.append(("bus", ["--q", 120] + it, 8, "intra tools default preset"))
    cases.append(("bus", ["--q", 120, "--top-range", 24, "--wide-range", 24], 8, "top range 24"))
    cases.append(("cif", ["--q", 120, "--top-range", 1], 6, "top range 1"))
    cases.append(("bus", full + it + ["--lf-search", 1, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                                      "--q", 100], 8, "intra tools all 2x2 tiles"))
    cases.append(("bus", full + it + ["--lf-search", 1, "--deblock", 0, "--q", 100], 8, "lf search without deblocking"))
    cases.append(("bus", full + it + ["--lf-search", 1, "--deblock", 3, "--q", 220], 8, "lf search strong deblocking"))
    cases.append(("cut", full + it + ["--lf-search", 1, "--bitrate", 250], 16, "intra tools all bitrate"))
    if not args.quick:
        cases.append(("1080p", full + it + ["--lf-search", 1, "--top-range", 16, "--q", 130, "--bframes", 7], 9,
                      "intra tools all 1080p"))
        cases.append(("crowd", ["--keyint", 1, "--key-rd", 8, "--q", 90] + rd + it, 2, "intra tools crowd key frames"))
    if not args.quick:
        cases.append(("1080p", full + ["--rect-bias", 0.7, "--q", 130, "--bframes", 7], 9, "inter rd all 1080p"))
        cases.append(("crowd", full + ["--rect-bias", 0.7, "--q", 60], 5, "inter rd all crowd q60"))
        cases.append(("crowd", full + ["--q", 200, "--simd", 0], 5, "inter rd all crowd q200 without simd"))
    if not args.quick:
        cases.append(("1080p", [*ALL_TOOLS, "--q", 130, "--simd", 0], 5, "all tools 1080p without simd"))
        cases.append(("crowd", [*ALL_TOOLS, "--q", 60, "--keyint", 2], 4, "all tools crowd q60 keyint 2"))
    cases.append(("cif", ["--key-rd", 3, "--bitrate", 300, "--keyint", 5], 14, "key rd bitrate 300"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--keyint", 2, "--key-rd", 3, "--q", 90, "--key-tile-cols-log2", -2,
                             "--key-tile-rows-log2", -2], 4, f"key rd {name}"))
    # A pyramid of B frames: of three in a row the middle one is coded first,
    # hidden, and the other two refer to it.
    pyramid = ["--bframes", 3, "--b-pyramid", 1]
    for q in (30, 120, 230):
        cases.append(("cif", pyramid + ["--q", q, "--b-scene-max", 9], 14, f"pyramid q{q}"))
    cases.append(("bus", pyramid + ["--q", 140, "--keyint", 7, "--b-scene-max", 9], 18, "pyramid keyint 7"))
    cases.append(("bus", pyramid + ["--q", 110], 14, "pyramid gated by content"))
    for seed in (101, 102, 103):
        cases.append(("bus", pyramid + ["--q", seed, "--fuzz", seed, "--b-scene-max", 9], 10,
                      f"pyramid fuzz seed {seed}"))
    cases.append(("cif", pyramid + ["--b-mid-q-offset", 0, "--b-q-offset", 0, "--b-scene-max", 9], 10,
                  "pyramid no offsets"))
    cases.append(("cif", pyramid + ["--b-mid-q-offset", 60, "--b-q-offset", 90, "--q", 150, "--b-scene-max", 9],
                  10, "pyramid large offsets"))
    cases.append(("cif", pyramid + ["--refs", 1, "--q", 130, "--b-scene-max", 9], 10,
                  "pyramid without long-term reference"))
    cases.append(("cif", pyramid + ["--gold-interval", 2, "--q", 100, "--b-scene-max", 9], 14,
                  "pyramid long-term reference every 2"))
    cases.append(("cif", pyramid + ["--b-compound", 0, "--cdf-update", 0, "--b-scene-max", 9], 10,
                  "pyramid default cdfs"))
    cases.append(("cif", pyramid + ["--intra-force", 2, "--cdef-bits", 2, "--b-scene-max", 9], 10,
                  "pyramid intra blocks"))
    cases.append(("bus", pyramid + ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--fuzz", 111,
                                    "--b-scene-max", 9], 10, "pyramid 2x2 tiles fuzz"))
    cases.append(("cif", pyramid + ["--bitrate", 300, "--b-scene-max", 9], 22, "pyramid bitrate 300"))
    cases.append(("cut", pyramid + ["--q", 120, "--b-scene-max", 9], 14, "pyramid scene change"))
    cases.append(("dup", pyramid + ["--q", 100, "--b-scene-max", 9], 20, "pyramid repeated frames"))
    cases.append(("dup", pyramid + ["--bitrate", 200, "--keyint", 6, "--b-scene-max", 9], 20,
                  "pyramid repeated frames bitrate"))
    cases.append(("dup", pyramid + ["--q", 100, "--repeat", 0, "--b-scene-max", 9], 20,
                  "pyramid repeated frames coded"))
    cases.append(("bus", pyramid + best + ["--q", 150, "--b-scene-max", 9], 14, "pyramid cost decisions"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, pyramid + ["--q", 110, "--b-scene-max", 9], 10, f"pyramid {name}"))
    # Deeper pyramids: 7 and 15 B frames in a row, and what is left of a
    # group before a key frame or at the end.
    for n, frames in ((7, 18), (15, 34), (5, 14), (4, 12), (10, 24)):
        deep = ["--bframes", n, "--b-pyramid", 1, "--b-scene-max", 9]
        cases.append(("cif", deep + ["--q", 60 + 10 * n], frames, f"deep pyramid {n}"))
        cases.append(("bus", deep + ["--q", 200 - 8 * n, "--fuzz", 120 + n], frames - 5, f"deep pyramid {n} fuzz"))
        cases.append(("bus", deep + ["--q", 130, "--keyint", n + 4], frames + 3, f"deep pyramid {n} keyint"))
    deep = ["--bframes", 7, "--b-pyramid", 1, "--b-scene-max", 9]
    cases.append(("bus", deep + ["--q", 110], 20, "deep pyramid gated by content"))
    cases.append(("cif", deep + ["--bitrate", 300], 30, "deep pyramid bitrate 300"))
    cases.append(("cut", deep + ["--q", 120], 14, "deep pyramid scene change"))
    cases.append(("dup", deep + ["--q", 100], 20, "deep pyramid repeated frames"))
    cases.append(("dup", deep + ["--bitrate", 200, "--keyint", 11], 20, "deep pyramid repeated frames bitrate"))
    cases.append(("dup", ["--bframes", 15, "--b-pyramid", 1, "--q", 120, "--lookahead", 6, "--b-scene-max", 9], 20,
                  "deep pyramid 15 repeated frames lookahead"))
    cases.append(("cif", deep + ["--refs", 1, "--q", 130], 12, "deep pyramid without long-term reference"))
    cases.append(("cif", deep + ["--gold-interval", 3, "--q", 100], 20, "deep pyramid long-term reference every 3"))
    cases.append(("cif", deep + ["--b-compound", 0, "--cdf-update", 0], 12, "deep pyramid one reference a block"))
    cases.append(("bus", deep + ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--fuzz", 131],
                  12, "deep pyramid 2x2 tiles fuzz"))
    cases.append(("bus", deep + best + ["--q", 150], 14, "deep pyramid cost decisions"))
    cases.append(("bus", [*ALL_TOOLS, "--bframes", 7, "--q", 130], 20, "deep pyramid all tools"))
    cases.append(("bus", [*ALL_TOOLS, "--bframes", 15, "--bitrate", 200], 36, "deep pyramid 15 all tools bitrate"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, deep + ["--q", 110], 6, f"deep pyramid {name}"))
    # Order hints, and what needs them: skip mode blocks and the motion field.
    cases.append(("cif", ["--order-hint", 1, "--q", 100, "--bframes", 0], 8, "order hints no b frames"))
    cases.append(("bus", ["--order-hint", 1, "--q", 120, "--bframes", 2, "--keyint", 7], 16, "order hints b frames"))
    cases.append(("long96x64", ["--order-hint", 1, "--skip-mode", 1, "--ref-mvs", 1, "--q", 110, "--keyint", 0,
                                "--scenecut", 0] + pyramid + ["--b-scene-max", 9], 280, "order hints start again"))
    cases.append(("long96x64", ["--ref-mvs", 1, "--q", 90, "--keyint", 0, "--scenecut", 0, "--bframes", 0,
                                "--gold-interval", 40], 270, "order hints start again, far long-term reference"))
    for n in (1, 2, 3):
        cases.append(("bus", ["--skip-mode", 1, "--bframes", n, "--q", 80 + 40 * n], 10, f"skip mode {n} b frames"))
        cases.append(("cif", ["--skip-mode", 1, "--bframes", n, "--q", 60 * n, "--fuzz", 140 + n], 9,
                      f"skip mode {n} b frames fuzz"))
    for q in (40, 130, 220):
        cases.append(("cif", pyramid + ["--skip-mode", 1, "--q", q, "--b-scene-max", 9], 14, f"skip mode pyramid q{q}"))
    cases.append(("bus", deep + ["--skip-mode", 1, "--q", 150], 18, "skip mode deep pyramid"))
    cases.append(("bus", ["--skip-mode", 1, "--bframes", 2, "--b-compound", 0, "--q", 120], 9,
                  "skip mode without compound blocks"))
    cases.append(("bus", ["--skip-mode", 1, "--bframes", 2, "--refs", 1, "--q", 120], 9,
                  "skip mode without long-term reference"))
    cases.append(("dup", pyramid + ["--skip-mode", 1, "--q", 110, "--b-scene-max", 9], 20, "skip mode repeated frames"))
    cases.append(("bus", pyramid + ["--skip-mode", 1, "--sb-q", 1, "--lookahead", 6, "--cdef-bits", 2, "--q", 140],
                  14, "skip mode quantizer per superblock"))
    mf = ["--ref-mvs", 1]
    for n in (0, 1, 2, 3):
        cases.append(("bus", mf + ["--bframes", n, "--q", 90 + 30 * n], 10, f"motion field {n} b frames"))
        cases.append(("cif", mf + ["--bframes", n, "--q", 50 + 50 * n, "--fuzz", 150 + n], 9,
                      f"motion field {n} b frames fuzz"))
        cases.append(("bus", mf + ["--bframes", n, "--q", 140, "--keyint", 5 + n, "--gold-interval", 3], 14,
                      f"motion field {n} b frames keyint"))
    for q in (30, 120, 230):
        cases.append(("bus", mf + pyramid + ["--q", q, "--b-scene-max", 9], 14, f"motion field pyramid q{q}"))
    for seed in (161, 162, 163):
        cases.append(("bus", mf + deep + ["--skip-mode", 1, "--q", seed, "--fuzz", seed], 14,
                      f"motion field deep pyramid fuzz seed {seed}"))
    cases.append(("bus", mf + ["--bframes", 15, "--b-pyramid", 1, "--b-scene-max", 9, "--q", 120], 34,
                  "motion field deep pyramid 15"))
    cases.append(("cif", mf + ["--refs", 1, "--bframes", 2, "--q", 120], 10, "motion field without long-term reference"))
    cases.append(("cif", mf + ["--refs", 1, "--bframes", 0, "--q", 120], 8, "motion field one reference"))
    cases.append(("cif", mf + ["--cdf-update", 0, "--bframes", 2, "--q", 120], 10, "motion field default cdfs"))
    cases.append(("cif", mf + ["--b-compound", 0, "--bframes", 3, "--q", 140], 10, "motion field one reference a block"))
    cases.append(("cif", mf + ["--intra-force", 2, "--bframes", 2, "--q", 100], 9, "motion field intra blocks"))
    cases.append(("cif", mf + ["--intra-in-inter", 0, "--cdef", 0, "--bframes", 1, "--q", 150], 9, "motion field plain"))
    cases.append(("bus", mf + ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--bframes", 2,
                               "--q", 110], 10, "motion field 2x2 tiles"))
    cases.append(("cif", mf + ["--bitrate", 300, "--bframes", 2], 20, "motion field bitrate 300"))
    cases.append(("cut", mf + pyramid + ["--q", 120, "--b-scene-max", 9], 14, "motion field scene change"))
    cases.append(("dup", mf + pyramid + ["--q", 100, "--b-scene-max", 9], 20, "motion field repeated frames"))
    cases.append(("dup", mf + ["--bframes", 1, "--bitrate", 200, "--keyint", 6], 20,
                  "motion field repeated frames bitrate"))
    cases.append(("bus", mf + best + ["--bframes", 2, "--q", 130], 10, "motion field cost decisions"))
    cases.append(("bus", mf + [*ALL_TOOLS, "--skip-mode", 1, "--q", 120], 18, "motion field all tools"))
    cases.append(("bus", mf + [*ALL_TOOLS, "--skip-mode", 1, "--bframes", 7, "--bitrate", 150], 26,
                  "motion field all tools deep pyramid bitrate"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, mf + pyramid + ["--skip-mode", 1, "--q", 100, "--b-scene-max", 9], 6,
                      f"motion field {name}"))
        cases.append((name, mf + ["--bframes", 0, "--q", 80, "--fuzz", 170], 6, f"motion field {name} fuzz"))
    # All of the above together.
    for q in (40, 130, 220):
        cases.append(("cif", [*ALL_TOOLS, "--q", q], 14, f"all tools q{q}"))
    cases.append(("bus", [*ALL_TOOLS, "--bitrate", 150], 22, "all tools bitrate 150"))
    cases.append(("bus", [*ALL_TOOLS, "--q", 120, "--keyint", 6], 16, "all tools keyint 6"))
    cases.append(("cut", [*ALL_TOOLS, "--q", 140], 14, "all tools scene change"))
    cases.append(("dup", [*ALL_TOOLS, "--q", 110], 20, "all tools repeated frames"))
    cases.append(("bus", [*ALL_TOOLS, "--q", 90, "--threads", 1], 10, "all tools one thread"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, [*ALL_TOOLS, "--q", 100], 10, f"all tools {name}"))
    # The two presets for small files.
    for preset in ("small", "smallest"):
        for q in (40, 130, 220):
            cases.append(("cif", ["--preset", preset, "--q", q], 14, f"preset {preset} q{q}"))
        cases.append(("bus", ["--preset", preset, "--bitrate", 150], 22, f"preset {preset} bitrate 150"))
        cases.append(("bus", ["--preset", preset, "--q", 120, "--keyint", 6], 16, f"preset {preset} keyint 6"))
        cases.append(("cut", ["--preset", preset, "--q", 140], 14, f"preset {preset} scene change"))
        cases.append(("dup", ["--preset", preset, "--q", 110], 20, f"preset {preset} repeated frames"))
        cases.append(("bus", ["--preset", preset, "--q", 90, "--threads", 1], 10, f"preset {preset} one thread"))
        cases.append(("bus", ["--preset", preset, "--q", 100, "--simd", 0], 10, f"preset {preset} without simd"))
        for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
            cases.append((name, ["--preset", preset, "--q", 100], 10, f"preset {preset} {name}"))
    cases.append(("bus", ["--preset", "smallest", "--leaf-light", 0, "--q", 120], 12,
                  "preset smallest every frame alike"))
    cases.append(("bus", pyramid + ["--leaf-light", 1, "--rd-decide", 15, "--q", 110], 12, "leaf frames light"))
    cases.append(("bus", ["--bframes", 7, "--b-pyramid", 1, "--leaf-light", 1, "--rd-decide", 6, "--q", 140], 18,
                  "leaf frames light deep pyramid"))
    # Quantizers per superblock, at random.
    sbq = "superblock quantizers"
    cases.append(("cif", ["--keyint", 1, "--sb-q-fuzz", 40, "--q", 120], 3, f"{sbq} key frames"))
    cases.append(("cif", ["--keyint", 1, "--key-rd", 3, "--sb-q-fuzz", 60, "--q", 100], 3, f"{sbq} key rd"))
    cases.append(("cif", ["--keyint", 1, "--fuzz", 9, "--sb-q-fuzz", 90, "--sb-q-res", 0, "--q", 128], 3,
                  f"{sbq} key frames fuzz"))
    for res in range(4):
        cases.append(("bus", ["--sb-q-fuzz", 30 + 20 * res, "--sb-q-res", res, "--q", 50 + 50 * res], 8,
                      f"{sbq} resolution {res}"))
    cases.append(("cif", ["--sb-q-fuzz", 60, "--q", 3], 6, f"{sbq} q3"))
    cases.append(("cif", ["--sb-q-fuzz", 60, "--q", 251, "--sb-q-res", 1], 6, f"{sbq} q251"))
    cases.append(("bus", ["--fuzz", 5, "--sb-q-fuzz", 120, "--sb-q-res", 0, "--q", 128], 8, f"{sbq} fuzz"))
    cases.append(("bus", ["--fuzz", 6, "--sb-q-fuzz", 40, "--q", 90, "--intra-force", 5], 8,
                  f"{sbq} fuzz intra blocks"))
    cases.append(("bus", ["--sb-q-fuzz", 40, "--q", 140, "--tile-cols-log2", 1, "--tile-rows-log2", 1,
                          "--threads", 4], 8, f"{sbq} tiles"))
    cases.append(("bus", ["--sb-q-fuzz", 30, "--bitrate", 200], 14, f"{sbq} bitrate"))
    cases.append(("bus", ["--sb-q-fuzz", 50, "--q", 150, "--bframes", 0, "--refs", 2, "--cdef-bits", 2], 8,
                  f"{sbq} no b frames"))
    cases.append(("bus", ["--sb-q-fuzz", 30, "--q", 170, "--rd-zero", 0, "--tx-select", 0], 6,
                  f"{sbq} plain quantization"))
    for q in (60, 150):
        cases.append(("bus", [*ALL_TOOLS, "--sb-q-fuzz", 40, "--q", q], 14, f"{sbq} all tools q{q}"))
    cases.append(("cut", [*ALL_TOOLS, "--sb-q-fuzz", 40, "--q", 120], 14, f"{sbq} scene change"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, [*ALL_TOOLS, "--sb-q-fuzz", 50, "--q", 100], 10, f"{sbq} {name}"))
    # A lookahead, and the quantizers it decides.
    la = "lookahead"
    cases.append(("bus", ["--lookahead", 5, "--q", 120], 14, f"{la} 5"))
    cases.append(("bus", ["--lookahead", 3, "--bframes", 0, "--q", 120], 10, f"{la} no b frames"))
    cases.append(("dup", ["--lookahead", 6, "--bframes", 3, "--q", 110], 20, f"{la} repeated frames"))
    cases.append(("dup", ["--lookahead", 4, "--bframes", 0, "--q", 110], 20,
                  f"{la} repeated frames no b frames"))
    cases.append(("cut", ["--lookahead", 8, "--bframes", 2, "--q", 120], 14, f"{la} scene change"))
    cases.append(("bus", ["--lookahead", 20, "--q", 130], 9, f"{la} longer than the clip"))
    cases.append(("bus", ["--lookahead", 4, "--bitrate", 200, "--keyint", 7], 16, f"{la} bitrate keyint 7"))
    cases.append(("bus", ["--lookahead", 12, "--bframes", 3, "--keyint", 6, "--q", 120], 18,
                  f"{la} key frames in the end"))
    cases.append(("bus", ["--sb-q", 1, "--lookahead", 6, "--q", 120], 14, f"{sbq} by lookahead"))
    cases.append(("bus", ["--sb-q", 1, "--q", 140, "--bframes", 3, "--b-pyramid", 1], 12,
                  f"{sbq} without lookahead"))
    cases.append(("cut", ["--sb-q", 1, "--lookahead", 8, "--q", 100, "--sb-q-strength", 3, "--sb-q-res", 0],
                  14, f"{sbq} strong"))
    cases.append(("dup", ["--sb-q", 1, "--lookahead", 5, "--q", 130], 20, f"{sbq} repeated frames"))
    cases.append(("cif", ["--sb-q", 1, "--lookahead", 4, "--keyint", 5, "--key-rd", 3, "--bitrate", 300], 15,
                  f"{sbq} key rd bitrate"))
    cases.append(("cif", ["--sb-q", 1, "--lookahead", 3, "--scenecut", 0, "--bframes", 0], 8,
                  f"{sbq} no scene detection"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--sb-q", 1, "--lookahead", 4, "--q", 100], 6, f"{sbq} by lookahead {name}"))
    # The analysis of the lookahead at 1/2 size (--sb-q-analysis), and the
    # temporal filter of key frames and anchors.
    lan = "lookahead analysis"
    sa = ["--sb-q", 1, "--sb-q-analysis"]
    cases.append(("bus", sa + [1, "--lookahead", 6, "--q", 120], 14, f"{lan} 1"))
    cases.append(("bus", sa + [2, "--lookahead", 8, "--bframes", 3, "--b-pyramid", 1, "--q", 140], 16,
                  f"{lan} 2 pyramid"))
    cases.append(("bus", sa + [1, "--lookahead", 3, "--bframes", 0, "--q", 120], 10, f"{lan} no b frames"))
    cases.append(("bus", sa + [1, "--bframes", 2, "--q", 120], 12, f"{lan} without lookahead"))
    cases.append(("dup", sa + [2, "--lookahead", 6, "--bframes", 3, "--b-pyramid", 1, "--q", 110], 20,
                  f"{lan} repeated frames"))
    cases.append(("cut", [*ALL_TOOLS, "--sb-q-analysis", 2, "--q", 120], 14, f"{lan} scene change"))
    cases.append(("bus", sa + [1, "--lookahead", 20, "--q", 130], 9, f"{lan} longer than the clip"))
    cases.append(("bus", sa + [2, "--lookahead", 5, "--bitrate", 200, "--keyint", 7], 16, f"{lan} bitrate keyint 7"))
    cases.append(("cif", sa + [1, "--lookahead", 4, "--scenecut", 0, "--refs", 1, "--sb-q-strength", 3,
                               "--sb-q-res", 0, "--q", 90], 10, f"{lan} strong"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, [*ALL_TOOLS, "--sb-q-analysis", 2, "--q", 100], 6, f"{lan} {name}"))
    tf = "temporal filter"
    cases.append(("bus", ["--tf", 2, "--q", 120], 14, f"{tf} 2"))
    cases.append(("bus", ["--tf", 3, "--bframes", 0, "--q", 120], 10, f"{tf} no b frames"))
    cases.append(("bus", ["--tf", 1, "--lookahead", 4, "--bframes", 3, "--b-pyramid", 1, "--q", 150], 16,
                  f"{tf} pyramid"))
    cases.append(("dup", ["--tf", 2, "--lookahead", 4, "--q", 110], 20, f"{tf} repeated frames"))
    cases.append(("cut", [*ALL_TOOLS, "--tf", 2, "--q", 120], 14, f"{tf} scene change"))
    cases.append(("bus", ["--tf", 2, "--lookahead", 3, "--bitrate", 200, "--keyint", 7], 16, f"{tf} bitrate keyint 7"))
    cases.append(("bus", ["--tf", 2, "--tf-strength", 3, "--q", 220], 8, f"{tf} strong"))
    cases.append(("cif", ["--tf", 2, "--keyint", 1, "--key-rd", 3, "--q", 100], 4, f"{tf} key frames"))
    cases.append(("bus", [*ALL_TOOLS, "--tf", 2, "--sb-q-analysis", 2, "--q", 60], 14, f"{tf} all tools q60"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, [*ALL_TOOLS, "--tf", 2, "--sb-q-analysis", 1, "--q", 100], 6, f"{tf} {name}"))
    if not args.quick:
        cases.append(("1080p", [*ALL_TOOLS, "--sb-q-analysis", 2, "--tf", 2, "--q", 150], 10,
                      f"{tf} {lan} 1080p"))
        cases.append(("crowd", [*ALL_TOOLS, "--sb-q-analysis", 1, "--tf", 3, "--bitrate", 6000], 10,
                      f"{tf} {lan} crowd bitrate"))
    # Interpolation filters: forced for every block, chosen by the frame, by
    # every block (is_filter_switchable), at random per block.
    filt = "interpolation filters"
    for f in range(4):
        cases.append(("cif", ["--interp", f, "--q", 50 + 40 * f], 6, f"{filt} forced {f}"))
        cases.append(("bus", ["--interp", f, "--q", 160 - 30 * f, "--bframes", 2, "--refs", 2], 9,
                      f"{filt} forced {f} b frames"))
        cases.append(("bus", ["--interp", f, *ALL_TOOLS, "--q", 120], 10, f"{filt} forced {f} all tools"))
        cases.append(("cif", ["--interp", f, "--fuzz", 40 + f, "--q", 70], 5, f"{filt} forced {f} fuzz"))
    for mode in (-1, 4, -2):
        cases.append(("cif", ["--interp", mode, "--q", 100], 8, f"{filt} mode {mode}"))
        cases.append(("bus", ["--interp", mode, *ALL_TOOLS, "--q", 150], 14, f"{filt} mode {mode} all tools"))
        cases.append(("bus", ["--interp", mode, "--fuzz", 60 - mode, "--bframes", 1, "--q", 90], 7,
                      f"{filt} mode {mode} fuzz"))
        cases.append(("cif", ["--interp", mode, "--bitrate", 300, "--bframes", 2], 14, f"{filt} mode {mode} bitrate"))
    cases.append(("bus", ["--interp", -2, "--interp-bias", 0, "--q", 60, "--rd-decide", 15], 8,
                  f"{filt} either no bias"))
    rnd = ["--interp-fuzz", 1]
    for q in (20, 130, 240):
        cases.append(("cif", rnd + ["--q", q], 6, f"{filt} random q{q}"))
    cases.append(("bus", rnd + ["--fuzz", 71, "--q", 80], 6, f"{filt} random fuzz"))
    cases.append(("bus", rnd + ["--intra-force", 2, "--q", 110], 6, f"{filt} random intra blocks"))
    cases.append(("cif", rnd + ["--refs", 2, "--gold-interval", 2, "--bframes", 0, "--q", 100], 8,
                  f"{filt} random two references"))
    cases.append(("bus", rnd + pyramid + best + ["--q", 140, "--b-scene-max", 9], 14, f"{filt} random pyramid"))
    cases.append(("bus", rnd + ["--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4, "--q", 120], 6,
                  f"{filt} random 2x2 tiles"))
    cases.append(("cif", rnd + ["--bitrate", 300, "--bframes", 3], 14, f"{filt} random bitrate"))
    cases.append(("cut", rnd + ["--q", 120], 14, f"{filt} random scene change"))
    cases.append(("bus", rnd + [*ALL_TOOLS, "--q", 100], 14, f"{filt} random all tools"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--interp", 2, "--q", 60, "--bframes", 2], 8, f"{filt} sharp {name}"))
        cases.append((name, rnd + ["--q", 90, "--fuzz", 77], 6, f"{filt} random {name} fuzz"))
        cases.append((name, ["--interp", -2, *ALL_TOOLS, "--q", 110], 10, f"{filt} either {name} all tools"))
    # 1/8-sample motion vectors: in every inter frame, or in those below a
    # quantizer (which the rate control moves across).
    hp = "eighth sample vectors"
    for q in (1, 40, 120, 220):
        cases.append(("cif", ["--hp-mv", 256, "--q", q], 6, f"{hp} q{q}"))
    for seed in (121, 122, 123):
        cases.append(("bus", ["--hp-mv", 256, "--fuzz", seed, "--bframes", seed % 4, "--q", seed - 60], 7,
                      f"{hp} fuzz seed {seed}"))
    cases.append(("cif", ["--hp-mv", 256, "--fuzz", 124, "--refs", 2, "--gold-interval", 2, "--bframes", 0], 7,
                  f"{hp} fuzz two references"))
    cases.append(("bus", ["--hp-mv", 256, *ALL_TOOLS, "--q", 100], 14, f"{hp} all tools"))
    cases.append(("bus", ["--hp-mv", 256] + pyramid + best + ["--q", 60, "--b-scene-max", 9], 14, f"{hp} pyramid"))
    cases.append(("cif", ["--hp-mv", 120, "--bitrate", 600, "--bframes", 2], 20, f"{hp} below q120 bitrate"))
    cases.append(("cif", ["--hp-mv", 90, "--bframes", 3, "--q", 70, "--b-pyramid", 1, "--b-scene-max", 9], 14,
                  f"{hp} below q90 pyramid"))
    cases.append(("bus", ["--hp-mv", 256, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--intra-force", 3, "--q", 80], 6, f"{hp} 2x2 tiles intra blocks"))
    cases.append(("bus", ["--hp-mv", 256, "--interp-fuzz", 1, "--fuzz", 125, "--q", 90], 6, f"{hp} random filters fuzz"))
    cases.append(("bus", ["--hp-mv", 256, "--interp", -2, *ALL_TOOLS, "--q", 70], 10, f"{hp} filters chosen"))
    cases.append(("cut", ["--hp-mv", 256, "--q", 110], 14, f"{hp} scene change"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--hp-mv", 256, "--q", 50, "--bframes", 2], 8, f"{hp} {name}"))
        cases.append((name, ["--hp-mv", 256, "--fuzz", 126, "--interp-fuzz", 1, "--q", 80], 6, f"{hp} {name} fuzz"))
    # The motion decisions made with another filter than EIGHTTAP, then chosen.
    fs = "filter of the search"
    for s, mode in ((1, -1), (2, -2), (3, 4), (2, 4)):
        cases.append(("bus", ["--interp", mode, "--interp-search", s, "--interp-bias", 4, *ALL_TOOLS,
                              "--q", 90 + 20 * s], 10, f"{fs} {s} mode {mode} all tools"))
        cases.append(("odd351x287", ["--interp", mode, "--interp-search", s, "--hp-mv", 128, "--hp-bias", 1,
                                     "--bframes", 2, "--q", 100], 8, f"{fs} {s} mode {mode} eighths odd"))
    if not args.quick:
        cases.append(("1080p", ["--interp", -2, "--interp-search", 2, "--interp-bias", 4, "--hp-mv", 128,
                                "--hp-bias", 1, *ALL_TOOLS, "--q", 110], 8, f"{fs} 1080p all tools"))
    if not args.quick:
        cases.append(("1080p", ["--hp-mv", 256, *ALL_TOOLS, "--q", 100], 8, f"{hp} 1080p all tools"))
        cases.append(("crowd", ["--hp-mv", 256, "--fuzz", 127, "--threads", 16, "--q", 60], 4, f"{hp} crowd fuzz"))
    if not args.quick:
        cases.append(("1080p", ["--interp", -2, *ALL_TOOLS, "--q", 140], 8, f"{filt} 1080p all tools"))
        cases.append(("crowd", rnd + ["--q", 120, "--threads", 16], 4, f"{filt} random crowd"))
        cases.append(("1080p", ["--interp", 2, "--q", 100, "--threads", 16, "--bframes", 2], 6, f"{filt} sharp 1080p"))
    if not args.quick:
        cases.append(("1080p", [*ALL_TOOLS, "--sb-q-fuzz", 40, "--q", 140], 8, f"{sbq} 1080p"))
        cases.append(("crowd", ["--sb-q-fuzz", 60, "--q", 170, "--threads", 16], 6, f"{sbq} crowd"))
        cases.append(("1080p", ["--keyint", 1, "--key-rd", 3, "--q", 120, "--threads", 16], 2, "key rd 1080p"))
        cases.append(("crowd", ["--keyint", 1, "--key-rd", 3, "--q", 160, "--key-tile-cols-log2", -2,
                                "--key-tile-rows-log2", -2, "--threads", 16], 2, "key rd crowd few tiles"))
        cases.append(("1080p", best + ["--q", 140, "--threads", 16], 5, "cost decisions 1080p"))
        cases.append(("crowd", best + ["--q", 180, "--threads", 16, "--bframes", 2], 5, "cost decisions crowd"))
        cases.append(("1080p", pyramid + ["--q", 150, "--threads", 16, "--b-scene-max", 9], 10, "pyramid 1080p"))
        for preset in ("small", "smallest"):
            cases.append(("1080p", ["--preset", preset, "--q", 150], 12, f"preset {preset} 1080p"))
            cases.append(("crowd", ["--preset", preset, "--bitrate", 6000], 12, f"preset {preset} crowd bitrate"))
        cases.append(("1080p", [*ALL_TOOLS, "--q", 150], 10, "all tools 1080p"))
        cases.append(("crowd", [*ALL_TOOLS, "--bitrate", 6000], 10, "all tools crowd bitrate"))
        cases.append(("1080p", [*ALL_TOOLS, "--bframes", 7, "--q", 150], 12, "deep pyramid 1080p"))
        cases.append(("crowd", [*ALL_TOOLS, "--bframes", 15, "--ref-mvs", 1, "--skip-mode", 1, "--q", 170],
                      18, "motion field deep pyramid crowd"))
        cases.append(("1080p", mf + [*ALL_TOOLS, "--skip-mode", 1, "--q", 140], 10, "motion field 1080p"))
        cases.append(("crowd", mf + ["--q", 120, "--threads", 16, "--fuzz", 171], 6, "motion field crowd fuzz"))
    # Loop restoration: random types, unit sizes and parameters (--lr-fuzz),
    # then the units the search chooses.
    lr = "restoration"
    for seed in range(1, 4 if args.quick else 9):
        cases.append(("cif", ["--keyint", 1, "--lr-fuzz", seed, "--q", 20 + 25 * seed], 3, f"{lr} fuzz key frames {seed}"))
        cases.append(("bus", ["--lr-fuzz", seed, "--q", 40 + 20 * seed, "--bframes", seed % 4], 8,
                      f"{lr} fuzz inter {seed}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66", "w200x80"):
        cases.append((name, ["--lr-fuzz", 3, "--q", 90], 6, f"{lr} fuzz {name}"))
        cases.append((name, ["--lr-fuzz", 7, "--q", 150, "--keyint", 1], 3, f"{lr} fuzz {name} key frames"))
        cases.append((name, ["--restoration", 1, "--q", 120], 6, f"{lr} {name}"))
    cases.append(("cif", ["--lr-fuzz", 11, "--tile-cols-log2", 2, "--tile-rows-log2", 2, "--threads", 8,
                          "--key-tile-cols-log2", 1, "--key-tile-rows-log2", 0], 6, f"{lr} fuzz 4x4 tiles"))
    cases.append(("bus", ["--lr-fuzz", 12, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--fuzz", 5], 6, f"{lr} fuzz 2x2 tiles block fuzz"))
    cases.append(("cif", ["--lr-fuzz", 13, "--cdef", 0], 6, f"{lr} fuzz without cdef"))
    cases.append(("cif", ["--lr-fuzz", 14, "--deblock", 0, "--cdef-strength", 2], 6, f"{lr} fuzz without deblocking"))
    cases.append(("cif", ["--lr-fuzz", 15, "--cdef", 0, "--deblock", 0], 6, f"{lr} fuzz without other filters"))
    cases.append(("cif", ["--lr-fuzz", 16, "--key-rd", 3, "--keyint", 3], 7, f"{lr} fuzz key rd"))
    cases.append(("cif", ["--lr-fuzz", 17, "--bitrate", 300], 14, f"{lr} fuzz bitrate 300"))
    cases.append(("cut", ["--lr-fuzz", 18, "--q", 120], 14, f"{lr} fuzz scene change"))
    cases.append(("dup", ["--lr-fuzz", 19, "--q", 100, "--bframes", 2], 20, f"{lr} fuzz repeated frames"))
    cases.append(("cif", ["--lr-fuzz", 20, "--refs", 2, "--gold-interval", 2, "--bframes", 0], 10,
                  f"{lr} fuzz long-term reference"))
    cases.append(("bus", pyramid + ["--lr-fuzz", 21, "--q", 130, "--b-scene-max", 9], 12, f"{lr} fuzz pyramid"))
    cases.append(("bus", [*ALL_TOOLS, "--lr-fuzz", 22, "--q", 120], 12, f"{lr} fuzz all tools"))
    cases.append(("cif", ["--lr-fuzz", 23, "--sb-q-fuzz", 40, "--q", 110], 6, f"{lr} fuzz superblock quantizers"))
    for mode in (1, 2, 3):
        for unit in (64, 128, 256):
            cases.append(("bus", ["--restoration", mode, "--lr-unit", unit, "--lr-uv-shift", unit // 128 % 2,
                                  "--q", 60 + unit // 2], 6, f"{lr} {mode} unit {unit}"))
    cases.append(("cif", ["--restoration", 1, "--keyint", 1, "--q", 140], 3, f"{lr} key frames"))
    cases.append(("cif", ["--restoration", 1, "--q", 30, "--lr-lambda", 0], 6, f"{lr} no weight of bits"))
    cases.append(("cif", ["--restoration", 1, "--q", 230, "--lr-lambda", 2], 6, f"{lr} heavy bits"))
    cases.append(("bus", ["--restoration", 1, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--q", 100], 6, f"{lr} 2x2 tiles"))
    cases.append(("cif", ["--restoration", 1, "--cdef", 0, "--q", 150], 6, f"{lr} without cdef"))
    cases.append(("cif", ["--restoration", 1, "--bitrate", 300], 14, f"{lr} bitrate 300"))
    cases.append(("bus", [*ALL_TOOLS, "--restoration", 1, "--q", 120], 12, f"{lr} all tools"))
    cases.append(("cut", [*ALL_TOOLS, "--restoration", 1, "--q", 140], 14, f"{lr} all tools scene change"))
    cases.append(("dup", ["--restoration", 1, "--q", 110, "--bframes", 3], 20, f"{lr} repeated frames"))
    if not args.quick:
        cases.append(("1080p", ["--lr-fuzz", 31, "--q", 120, "--threads", 16], 4, f"{lr} fuzz 1080p"))
        cases.append(("1080p", [*ALL_TOOLS, "--restoration", 1, "--q", 150], 6, f"{lr} all tools 1080p"))
        cases.append(("crowd", ["--restoration", 1, "--lr-unit", 128, "--q", 170, "--threads", 16], 4,
                      f"{lr} crowd"))
    # Transform types of inter blocks (reduced_tx_set 0). Every type forced
    # wherever its set allows it, on random block and transform sizes (with
    # intra blocks among them); random types with other tools; the decision.
    txt = "transform types"
    for t in range(1, 17):
        cases.append(("cif", ["--tx-type-fuzz", t, "--fuzz", 30 + t, "--q", 40 + 12 * t], 4, f"{txt} forced {t - 1}"))
    for t in (10, 11, 13, 15, 16):  # the one-dimensional classes on the decided block sizes
        cases.append(("bus", ["--tx-type-fuzz", t, "--q", 90, "--bframes", 0], 4, f"{txt} forced {t - 1} decided"))
    for q in (1, 255):
        cases.append(("cif", ["--tx-type-fuzz", 100 + q, "--fuzz", 3, "--q", q], 5, f"{txt} random q{q}"))
    for name in ("odd351x287", "tiny72x40", "w8x8", "w130x66"):
        cases.append((name, ["--tx-type-fuzz", 77, "--fuzz", 7, "--q", 60], 6, f"{txt} random {name}"))
        cases.append((name, ["--tx-types", 4, "--q", 90], 6, f"{txt} decided {name}"))
    cases.append(("bus", ["--tx-type-fuzz", 41, "--tile-cols-log2", 1, "--tile-rows-log2", 1, "--threads", 4,
                          "--q", 120], 6, f"{txt} random 2x2 tiles"))
    cases.append(("cif", ["--tx-type-fuzz", 42, "--bitrate", 300], 14, f"{txt} random bitrate"))
    cases.append(("bus", ["--tx-type-fuzz", 43, "--fuzz", 5, "--sb-q-fuzz", 60, "--sb-q-res", 0, "--q", 128], 8,
                  f"{txt} random superblock quantizers"))
    cases.append(("cif", ["--tx-type-fuzz", 44, "--intra-force", 3, "--q", 110], 6, f"{txt} random intra blocks"))
    cases.append(("cif", pyramid + ["--tx-type-fuzz", 45, "--q", 140, "--b-scene-max", 9], 10,
                  f"{txt} random pyramid compound"))
    cases.append(("cif", ["--keyint", 1, "--tx-type-fuzz", 46, "--q", 70], 2, f"{txt} key frames"))
    cases.append(("cif", ["--keyint", 1, "--tx-type-fuzz", 47, "--fuzz", 8, "--q", 50], 2, f"{txt} key frames fuzz"))
    cases.append(("cif", ["--keyint", 1, "--tx-types", 4, "--key-rd", 3, "--q", 90], 2, f"{txt} key frames key rd"))
    for level in (1, 2, 3, 4, 5):
        cases.append(("cif", ["--tx-types", level, "--q", 60 + 30 * level], 6, f"{txt} level {level}"))
        cases.append(("bus", ["--tx-types", level, "--q", 150, "--bframes", 0, "--tx-select", 2], 5,
                      f"{txt} level {level} smallest transforms"))
    cases.append(("bus", ["--tx-types", 4, "--q", 1], 4, f"{txt} q1"))
    cases.append(("bus", ["--tx-types", 4, "--q", 255], 6, f"{txt} q255"))
    cases.append(("bus", ["--tx-types", 4, "--bitrate", 200, "--keyint", 7], 16, f"{txt} bitrate keyint 7"))
    cases.append(("bus", ["--tx-types", 4, "--tile-cols-log2", 2, "--tile-rows-log2", 1, "--threads", 8,
                          "--q", 100], 6, f"{txt} 4x2 tiles"))
    cases.append(("cut", ["--tx-types", 4, "--q", 120], 14, f"{txt} scene change"))
    cases.append(("bus", ["--tx-types", 4, "--sb-q-fuzz", 50, "--q", 140], 8, f"{txt} superblock quantizers"))
    for q in (40, 130, 220):
        cases.append(("cif", [*ALL_TOOLS, "--tx-types", 4, "--q", q], 14, f"{txt} all tools q{q}"))
    cases.append(("bus", [*ALL_TOOLS, "--tx-types", 4, "--bitrate", 150], 22, f"{txt} all tools bitrate"))
    cases.append(("dup", [*ALL_TOOLS, "--tx-types", 2, "--q", 110], 20, f"{txt} all tools repeated frames"))
    for name in ("odd351x287", "w8x8"):
        cases.append((name, [*ALL_TOOLS, "--tx-types", 4, "--q", 100], 10, f"{txt} all tools {name}"))
    if not args.quick:
        cases.append(("1080p", [*ALL_TOOLS, "--tx-types", 4, "--q", 150], 6, f"{txt} all tools 1080p"))
        cases.append(("crowd", ["--tx-type-fuzz", 48, "--q", 90, "--threads", 16], 4, f"{txt} random crowd"))
        cases.append(("1080p", ["--tx-types", 4, "--bitrate", 2500, "--threads", 16], 6, f"{txt} 1080p bitrate"))
    parallel = [("cif", ["--q", 150, "--cdef-bits", 2, "--threads", 6], 12, 4, "cdef parallel segments"),
                ("bus", ["--refs", 2, "--q", 140, "--gold-interval", 3, "--threads", 6], 12, 4,
                 "two references parallel segments"),
                ("bus", ["--q", 130, "--intra-gate", 2, "--threads", 6], 12, 4, "intra blocks parallel segments"),
                ("bus", ["--q", 110, "--bframes", 2, "--threads", 6], 14, 5, "b frames parallel segments"),
                ("bus", [*ALL_TOOLS, "--q", 130, "--threads", 6], 18, 6, "all tools parallel segments"),
                ("bus", ["--sb-q", 1, "--lookahead", 9, "--bframes", 2, "--q", 120, "--threads", 6], 15, 5,
                 "lookahead parallel segments"),
                ("bus", [*ALL_TOOLS, "--bframes", 7, "--ref-mvs", 1, "--skip-mode", 1, "--q", 130,
                         "--threads", 6], 27, 9, "motion field deep pyramid parallel segments"),
                ("bus", ["--restoration", 1, "--q", 120, "--threads", 6], 12, 4, "restoration parallel segments"),
                ("bus", [*ALL_TOOLS, "--sb-q-analysis", 2, "--q", 130, "--threads", 6], 18, 6,
                 "lookahead analysis parallel segments"),
                ("bus", ["--tf", 2, "--sb-q", 1, "--sb-q-analysis", 1, "--lookahead", 9, "--bframes", 2, "--q", 120,
                         "--threads", 6], 15, 5, "temporal filter parallel segments")]
    parallel = [p for p in parallel if args.only in p[-1]]

    # B frames are on by default. The inter cases that do not say how many
    # (ALL_TOOLS does not count as saying it) run a second time without them.
    def own(o):
        n = len(ALL_TOOLS)
        for i in range(len(o) - n + 1):
            if o[i:i + n] == ALL_TOOLS:
                return o[:i] + o[i + n:]
        return o
    cases += [(c, o + ["--bframes", 0], f, l + ", no b frames") for c, o, f, l in cases
              if "--bframes" not in own(o) and o[:2] != ["--keyint", 1]
              and l.startswith(("inter", "two references", "repeated", "quantization", "intra blocks"))]

    cases = [c for c in cases if args.only in c[-1]]
    failed = 0
    for clip, opts, frames, label in cases:
        if not check(clips[clip], opts, frames, label):
            failed += 1
    # Input from the hardware decoder.
    nvdec = []
    if args.gpu:
        nvdec.append(("cif", "h264", ["--q", 80], 12, "nvdec h264 q80"))
        nvdec.append(("cif", "hevc", ["--q", 120, "--keyint", 5], 12, "nvdec hevc keyint 5"))
        nvdec.append(("dup", "h264", ["--bitrate", 200], 20, "nvdec h264 repeated frames"))
        nvdec.append(("cut", "hevc", ["--q", 100], 14, "nvdec hevc scene change"))
        nvdec.append(("w130x66", "h264", ["--q", 60], 6, "nvdec h264 130x66"))
        nvdec.append(("cif", "h264", ["--q", 100, "--bframes", 1], 13, "nvdec h264 b frames 1"))
        nvdec.append(("dup", "hevc", ["--q", 90, "--bframes", 3, "--keyint", 9], 20, "nvdec hevc b frames 3"))
        nvdec.append(("cut", "h264", ["--bitrate", 250, "--bframes", 2], 14, "nvdec h264 b frames bitrate"))
        nvdec.append(("dup", "hevc", ["--q", 110, "--refs", 2, "--gold-interval", 3], 16,
                      "nvdec hevc two references"))
        nvdec.append(("cif", "h264", [*ALL_TOOLS, "--q", 120], 14, "nvdec h264 all tools"))
        nvdec.append(("dup", "hevc", ["--sb-q", 1, "--lookahead", 6, "--q", 100], 20,
                      "nvdec hevc lookahead repeated frames"))
        nvdec.append(("cif", "h264", ["--restoration", 1, "--q", 110], 12, "nvdec h264 restoration"))
        nvdec.append(("cif", "hevc", ["--lr-fuzz", 42, "--q", 90], 12, "nvdec hevc restoration fuzz"))
        nvdec.append(("dup", "hevc", [*ALL_TOOLS, "--sb-q-analysis", 2, "--tf", 2, "--q", 100], 20,
                      "nvdec hevc lookahead analysis temporal filter"))
        nvdec.append(("cut", "h264", ["--tf", 2, "--bframes", 0, "--q", 110], 14, "nvdec h264 temporal filter"))
        if not args.quick:
            nvdec.append(("1080p", "h264", ["--q", 120, "--threads", 16], 8, "nvdec h264 1080p"))
            nvdec.append(("crowd", "hevc", ["--bitrate", 4000, "--threads", 16], 8, "nvdec hevc 1080p"))
    nvdec = [n for n in nvdec if args.only in n[-1]]
    for clip, codec, opts, frames, label in nvdec:
        if not check_nvdec(clips[clip], codec, opts, frames, label):
            failed += 1
    cases += nvdec
    for clip, opts, frames, segment, label in parallel:
        if not check_parallel(clips[clip], opts, frames, segment, label):
            failed += 1
    cases += parallel
    if not args.keep:
        shutil.rmtree(WORK, ignore_errors=True)
    print(f"\n{len(cases) - failed}/{len(cases)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
