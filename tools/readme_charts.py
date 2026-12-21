"""Writes the charts of the README as SVG files, one per colour scheme.

    python tools/readme_charts.py

The numbers are measurements: the speeds are the table of
docs/gpu-performance.md (whole process), the rate points are a run of
`tests/bdsuite.py --points` (60 frames, PSNR of the luma plane). The two
plain-language charts at the top of the READMEs (time, size; one per
language) take their numbers from the tables of docs/comparison.md.
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
FONT = ("-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans','PingFang SC','Microsoft YaHei',"
        "'Noto Sans CJK SC',Helvetica,Arial,sans-serif")

# Colours per scheme: surface (the page behind the picture), inks, chart
# chrome and one colour per encoder family.
THEMES = {
    "light": dict(surface="#ffffff", text="#1f2328", muted="#59636e", grid="#e7e7e7", axis="#c2c2c2",
                  ours="#257de0", nvenc="#f47230", svt="#00b894", cpu="#8250df", est="#8c959f"),
    "dark": dict(surface="#0d1117", text="#f0f6fc", muted="#9198a1", grid="#30363d", axis="#474747",
                 ours="#338ced", nvenc="#e76624", svt="#00a888", cpu="#a371f7", est="#6e7681"),
}

# Whole-process frames per second of docs/comparison.md (speed table):
# 1080p is the mean of pedestrian_area and crowd_run, 4K is crowd_run upscaled.
# The charts show the seconds one minute of 30 fps video takes (1800 frames).
FPS = {
    "ours": ((240 + 243) / 2, 80),
    "ours_smallest": ((154 + 132) / 2, 44),
    "nvenc": ((264 + 269) / 2, 67),
    "svt10": ((239 + 170) / 2, 29),
    "svt8": ((142 + 81) / 2, 23),
    "x265": ((64 + 48) / 2, 14),
}

# Size at the same VMAF (4 HD clips, 60 frames), x264 medium = 100. From the
# BD-rates of av1cuda against each encoder in docs/comparison.md: the default
# preset is -2.1% against x264 medium, so an encoder X is 97.9 / (1 + d_X).
# --preset smallest is measured against x264 medium itself (-12.1%). So is the
# configuration with every tool on (-42.8%, 57.2; no preset, not in the chart),
# and the slow presets of SVT-AV1 are measured against that one. The native AV1
# of RTX 40/50 is the estimate of that page: 57.2 is between 25% and 18% less
# than it.
SIZE_ROWS = [  # key, kind, value or (low, high)
    ("h264_nvenc", "nvenc", 97.9 / 0.907),
    ("x264", "cpu", 100.0),
    ("ours", "ours", 97.9),
    ("nvenc", "nvenc", 97.9 / 1.113),
    ("ours_smallest", "ours", 100 * (1 - 0.121)),
    ("x265", "cpu", 97.9 / 1.178),
    ("svt10", "svt", 97.9 / 1.196),
    ("rtx40", "est", (57.2 / 0.82, 57.2 / 0.75)),
    ("svt8", "svt", 57.2 / 0.800),
    ("svt6", "svt", 57.2 / 0.926),
    ("svt4", "svt", 57.2 / 1.047),
]

TEXT = {
    "en": dict(
        time_title="How long one minute of video takes to encode",
        time_sub="Seconds for 1,800 frames (one minute at 30 fps) · RTX 3090 Ti + 16-core Ryzen 9 5950X · shorter is better",
        size_title="How big the file is at the same picture quality",
        size_sub="Same VMAF, H.264 (x264 medium) = 100 · 4 HD clips · shorter is better",
        sec="s", est_note="estimate from public data",
        names=dict(ours="av1cuda", ours_smallest="av1cuda smallest", nvenc="hevc_nvenc p5", svt10="SVT-AV1 preset 10",
                   svt8="SVT-AV1 preset 8", svt6="SVT-AV1 preset 6", svt4="SVT-AV1 preset 4", x265="x265 medium", x264="x264 medium", h264_nvenc="h264_nvenc p7",
                   rtx40="RTX 40/50 AV1 hardware"),
        notes=dict(ours="AV1 · CUDA on the GPU", ours_smallest="AV1 · smallest files", nvenc="HEVC · hardware encoder",
                   svt10="AV1 · CPU", svt8="AV1 · CPU, slower", svt6="AV1 · CPU, slower still", svt4="AV1 · CPU, slowest here",
                   x265="HEVC · CPU", x264="H.264 · CPU",
                   h264_nvenc="H.264 · hardware encoder", rtx40="AV1 · not on this machine"),
    ),
    "zh": dict(
        time_title="编 1 分钟视频要多久",
        time_sub="1800 帧（30 帧/秒的 1 分钟）用的秒数 · RTX 3090 Ti + 16 核 Ryzen 9 5950X · 越短越好",
        size_title="同样画质，文件有多大",
        size_sub="同 VMAF，H.264（x264 medium）= 100 · 4 个高清片段 · 越短越好",
        sec=" 秒", est_note="按公开数据推算",
        names=dict(ours="av1cuda", ours_smallest="av1cuda smallest", nvenc="hevc_nvenc p5", svt10="SVT-AV1 preset 10",
                   svt8="SVT-AV1 preset 8", svt6="SVT-AV1 preset 6", svt4="SVT-AV1 preset 4", x265="x265 medium", x264="x264 medium", h264_nvenc="h264_nvenc p7",
                   rtx40="RTX 40/50 硬件 AV1"),
        notes=dict(ours="AV1 · 显卡 CUDA 计算", ours_smallest="AV1 · 文件最小的档", nvenc="HEVC · 显卡硬件编码",
                   svt10="AV1 · CPU", svt8="AV1 · CPU，更慢的档", svt6="AV1 · CPU，再慢一档", svt4="AV1 · CPU，这里最慢的档",
                   x265="HEVC · CPU", x264="H.264 · CPU",
                   h264_nvenc="H.264 · 显卡硬件编码", rtx40="AV1 · 这台机器没有"),
    ),
}
TIME_ORDER = [("nvenc", "nvenc"), ("ours", "ours"), ("svt10", "svt"), ("ours_smallest", "ours"), ("svt8", "svt"), ("x265", "cpu")]

# Frames per second from start to exit of the process, file reading and
# writing included. 1080p: pedestrian_area, crowd_run, mandelbrot with noise.
# 4K: mandelbrot with noise, crowd_run upscaled. av1cuda: its default preset
# (balanced) and the preset with the fewest tools.
SPEED = [
    ("1080p", "mean of 3 clips", [0, 200, 400, 600], [
        ("hevc_nvenc p1", "HEVC, hardware", "nvenc", (644 + 546 + 578) / 3),
        ("av1cuda fastest", "AV1, CUDA, fewest tools", "ours", (285 + 289 + 290) / 3),
        ("hevc_nvenc p5", "HEVC, hardware", "nvenc", (273 + 268 + 277) / 3),
        ("av1cuda", "AV1, CUDA, default", "ours", (240 + 243 + 250) / 3),
        ("SVT-AV1 preset 12", "AV1, 16-core CPU", "svt", (263 + 191 + 260) / 3),
    ]),
    ("4K", "mean of 2 clips", [0, 50, 100, 150], [
        ("hevc_nvenc p1", "HEVC, hardware", "nvenc", (176 + 148) / 2),
        ("av1cuda fastest", "AV1, CUDA, fewest tools", "ours", (94 + 90) / 2),
        ("av1cuda", "AV1, CUDA, default", "ours", (94 + 80) / 2),
        ("hevc_nvenc p5", "HEVC, hardware", "nvenc", (71 + 65) / 2),
        ("SVT-AV1 preset 12", "AV1, 16-core CPU", "svt", (47 + 30) / 2),
    ]),
]

# (kbit/s, PSNR-Y in dB), six quality points per encoder.
RD = [
    ("crowd_run 1080p50", [5, 10, 20, 50, 100], [26, 30, 34, 38, 42], {
        "ours": [(103147, 38.81), (61903, 36.64), (35306, 34.33), (19090, 31.81), (9621, 29.18), (4486, 26.59)],
        "nvenc": [(145853, 40.86), (84526, 38.25), (47137, 35.80), (27317, 33.44), (16021, 31.22), (9230, 28.95)],
        "svt": [(107093, 37.83), (71904, 36.19), (43082, 34.25), (24044, 32.17), (12746, 30.04), (6322, 28.00)],
    }),
    ("pedestrian_area 1080p25", [1, 2, 5, 10], [32, 36, 40, 44], {
        "ours": [(13380, 42.57), (7217, 41.67), (4231, 40.49), (2440, 38.87), (1381, 36.84), (782, 34.49)],
        "nvenc": [(17122, 43.67), (7545, 42.33), (4025, 41.07), (2407, 39.64), (1539, 38.11), (1013, 36.37)],
        "svt": [(8605, 41.72), (5066, 40.98), (3095, 39.94), (1911, 38.64), (1178, 37.10), (717, 35.46)],
    }),
]
RD_NAMES = [("ours", "av1cuda"), ("nvenc", "hevc_nvenc p5, no B-frames"), ("svt", "SVT-AV1 preset 10")]

# Chinese for the strings of the speed and rate-distortion charts (*-zh-*.svg).
ZH = {
    "Encoding speed, frames per second": "编码速度，每秒帧数",
    "RTX 3090 Ti + Ryzen 9 5950X · whole process, file reading and writing included":
        "RTX 3090 Ti + Ryzen 9 5950X · 整个进程，含读写文件",
    "mean of 3 clips": "3 个片段的平均", "mean of 2 clips": "2 个片段的平均",
    "HEVC, hardware": "HEVC，硬件编码", "AV1, CUDA, fewest tools": "AV1，CUDA，工具最少",
    "AV1, CUDA, default": "AV1，CUDA，默认预设", "AV1, 16-core CPU": "AV1，16 核 CPU",
    "Encoding speed of av1cuda, hevc_nvenc and SVT-AV1 at 1080p and 4K": "av1cuda、hevc_nvenc 和 SVT-AV1 在 1080p 和 4K 的编码速度",
    "Quality against bitrate": "画质与码率",
    "60 frames · PSNR of the luma plane in dB · higher and further left is better": "60 帧 · 亮度 PSNR（dB）· 越靠左上越好",
    "Rate-distortion curves of av1cuda, hevc_nvenc and SVT-AV1 on two 1080p clips": "av1cuda、hevc_nvenc 和 SVT-AV1 在两个 1080p 片段上的码率与画质曲线",
    "hevc_nvenc p5, no B-frames": "hevc_nvenc p5，无 B 帧",
    "bitrate, Mbit/s (log scale)": "码率，Mbit/s（对数刻度）",
}


def tr(text, lang):
    return ZH.get(text, text) if lang == "zh" else text


def text_width(text, size=12):
    """Rough width of a label: CJK characters are about one em, the rest about 0.56 em."""
    return sum(size if ord(c) > 0x2e80 else size * 0.56 for c in text)


class Svg:
    def __init__(self, w, h, theme, title):
        self.t = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" font-family="{FONT}">',
            f"<title>{title}</title>",
            f'<rect width="{w}" height="{h}" rx="6" fill="{theme["surface"]}"/>',
        ]

    def text(self, x, y, s, size=12, ink="text", anchor="start", weight=400):
        self.parts.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{self.t[ink]}" text-anchor="{anchor}" '
            f'font-weight="{weight}">{s}</text>')

    def line(self, x1, y1, x2, y2, ink, width=1):
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{self.t[ink]}" '
            f'stroke-width="{width}"/>')

    def add(self, s):
        self.parts.append(s)

    def marker(self, x, y, kind, ink):
        ring = f'fill="{self.t[ink]}" stroke="{self.t["surface"]}" stroke-width="2"'
        if kind == "ours":
            self.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" {ring}/>')
        elif kind == "nvenc":
            self.add(f'<rect x="{x - 4.5:.1f}" y="{y - 4.5:.1f}" width="9" height="9" {ring}/>')
        else:
            self.add(f'<path d="M{x:.1f},{y - 6:.1f} l6,6 l-6,6 l-6,-6 Z" {ring}/>')

    def save(self, name):
        (OUT / name).write_text("\n".join(self.parts + ["</svg>"]) + "\n", encoding="utf-8")


def speed(scheme, lang):
    t = THEMES[scheme]
    label_w, bar_w, pitch, top = 138, 196, 42, 100
    s = Svg(860, top + pitch * max(len(rows) for _, _, _, rows in SPEED) + 36, t,
            tr("Encoding speed of av1cuda, hevc_nvenc and SVT-AV1 at 1080p and 4K", lang))
    s.text(12, 24, tr("Encoding speed, frames per second", lang), 15, weight=600)
    s.text(12, 44, tr("RTX 3090 Ti + Ryzen 9 5950X · whole process, file reading and writing included", lang), 12, "muted")
    for p, (name, note, ticks, rows) in enumerate(SPEED):
        x0 = 12 + p * 432
        bx = x0 + label_w + 12
        scale = bar_w / (ticks[-1] * 1.08)
        bottom = top + pitch * len(rows) - 8
        s.text(x0, 80, name, 13, weight=600)
        s.text(x0 + (46 if name == "1080p" else 26), 80, tr(note, lang), 12, "muted")
        for v in ticks:
            x = bx + v * scale
            if v:
                s.line(x, top - 6, x, bottom, "grid")
            s.text(x, bottom + 18, str(v), 11, "muted", "middle")
        for i, (label, kind_note, kind, fps) in enumerate(rows):
            y = top + i * pitch
            s.text(x0 + label_w, y + 9, label, 12.5, anchor="end", weight=700 if kind == "ours" else 400)
            s.text(x0 + label_w, y + 24, tr(kind_note, lang), 11, "muted", "end")
            w, h = fps * scale, 18
            s.add(f'<path d="M{bx:.1f},{y + 3} h{w - 4:.1f} q4,0 4,4 v{h - 8} q0,4 -4,4 h{-(w - 4):.1f} Z" '
                  f'fill="{t[kind]}"/>')
            s.text(bx + w + 8, y + 17, f"{fps:.0f}", 12.5, weight=700 if kind == "ours" else 400)
        s.line(bx, top - 6, bx, bottom, "axis")
    s.save(f"speed-{scheme}.svg" if lang == "en" else f"speed-zh-{scheme}.svg")


def rd(scheme, lang):
    t = THEMES[scheme]
    s = Svg(860, 404, t, tr("Rate-distortion curves of av1cuda, hevc_nvenc and SVT-AV1 on two 1080p clips", lang))
    s.text(12, 24, tr("Quality against bitrate", lang), 15, weight=600)
    s.text(12, 44, tr("60 frames · PSNR of the luma plane in dB · higher and further left is better", lang), 12, "muted")
    x = 12
    for kind, name in RD_NAMES:
        s.line(x, 68, x + 26, 68, kind, 2)
        s.marker(x + 13, 68, kind, kind)
        s.text(x + 34, 72, tr(name, lang), 12)
        x += 34 + text_width(tr(name, lang)) + 26
    pw, ph, top = 352, 236, 118
    for p, (clip, xticks, yticks, series) in enumerate(RD):
        x0 = 44 + p * 432
        lo = min(k for pts in series.values() for k, _ in pts) / 1000 / 1.25
        hi = max(k for pts in series.values() for k, _ in pts) / 1000 * 1.25
        ylo, yhi = yticks[0] - 1, yticks[-1]

        def px(mbps):
            return x0 + pw * math.log(mbps / lo) / math.log(hi / lo)

        def py(db):
            return top + ph * (yhi - db) / (yhi - ylo)

        s.text(x0, top - 16, clip, 13, weight=600)
        for v in yticks:
            s.line(x0, py(v), x0 + pw, py(v), "grid")
            s.text(x0 - 8, py(v) + 4, str(v), 11, "muted", "end")
        for v in xticks:
            s.line(px(v), top + ph, px(v), top + ph + 5, "axis")
            s.text(px(v), top + ph + 20, str(v), 11, "muted", "middle")
        s.line(x0, top + ph, x0 + pw, top + ph, "axis")
        s.text(x0 + pw, top + ph + 38, tr("bitrate, Mbit/s (log scale)", lang), 11, "muted", "end")
        for kind in ("svt", "nvenc", "ours"):
            pts = [(px(k / 1000), py(d)) for k, d in series[kind]]
            path = " ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b) in enumerate(pts))
            s.add(f'<path d="{path}" fill="none" stroke="{t[kind]}" stroke-width="2" stroke-linejoin="round" '
                  f'stroke-linecap="round"/>')
            for a, b in pts:
                s.marker(a, b, kind, kind)
        a, b = px(series["ours"][-1][0] / 1000), py(series["ours"][-1][1])
        s.text(a + 12, b + 17, "av1cuda", 12, weight=700)
    s.save(f"rd-{scheme}.svg" if lang == "en" else f"rd-zh-{scheme}.svg")


def bar(s, x, y, w, h, fill, dashed=False):
    """A horizontal bar with a rounded right end."""
    r = min(4, w / 2)
    d = f"M{x:.1f},{y:.1f} h{w - r:.1f} q{r:.1f},0 {r:.1f},{r:.1f} v{h - 2 * r:.1f} q0,{r:.1f} {-r:.1f},{r:.1f} h{-(w - r):.1f} Z"
    if dashed:
        s.add(f'<path d="{d}" fill="{fill}" fill-opacity="0.25" stroke="{fill}" stroke-width="1.5" '
              f'stroke-dasharray="4 3"/>')
    else:
        s.add(f'<path d="{d}" fill="{fill}"/>')


def hbars(s, x0, top, label_w, bar_w, ticks, rows, fmt):
    """rows: (name, note, kind, value or (low, high)); returns the bottom."""
    pitch = 42
    bx = x0 + label_w + 12
    vmax = max(v[1] if isinstance(v, tuple) else v for *_, v in rows)
    scale = bar_w / (max(ticks[-1], vmax) * 1.04)
    bottom = top + pitch * len(rows) - 8
    for v in ticks:
        if v:
            s.line(bx + v * scale, top - 6, bx + v * scale, bottom, "grid")
        s.text(bx + v * scale, bottom + 18, str(v), 11, "muted", "middle")
    for i, (name, note, kind, v) in enumerate(rows):
        y = top + i * pitch
        bold = 700 if kind == "ours" else 400
        s.text(x0 + label_w, y + 9, name, 12.5, anchor="end", weight=bold)
        s.text(x0 + label_w, y + 24, note, 11, "muted", "end")
        if isinstance(v, tuple):
            bar(s, bx, y + 3, v[1] * scale, 18, s.t[kind], dashed=True)
            s.text(bx + v[1] * scale + 8, y + 17, f"≈ {v[0]:.0f}–{v[1]:.0f}", 12.5)
        else:
            bar(s, bx, y + 3, v * scale, 18, s.t[kind])
            s.text(bx + v * scale + 8, y + 17, fmt(v), 12.5, weight=bold)
    s.line(bx, top - 6, bx, bottom, "axis")
    return bottom


def time_chart(scheme, lang):
    t, tx = THEMES[scheme], TEXT[lang]
    s = Svg(860, 100 + 42 * len(TIME_ORDER) + 36, t, tx["time_title"])
    s.text(12, 24, tx["time_title"], 15, weight=600)
    s.text(12, 44, tx["time_sub"], 12, "muted")
    for p, (res, ticks) in enumerate((("1080p", [0, 10, 20, 30]), ("4K", [0, 40, 80, 120]))):
        x0 = 12 + p * 432
        s.text(x0, 80, res, 13, weight=600)
        rows = [(tx["names"][k], tx["notes"][k], kind, 1800 / FPS[k][p]) for k, kind in TIME_ORDER]
        hbars(s, x0, 100, 150, 196, ticks, rows, lambda v: f"{v:.0f}{tx['sec']}")
    s.save(f"time-{lang}-{scheme}.svg")


def size_chart(scheme, lang):
    t, tx = THEMES[scheme], TEXT[lang]
    s = Svg(860, 80 + 42 * len(SIZE_ROWS) + 36, t, tx["size_title"])
    s.text(12, 24, tx["size_title"], 15, weight=600)
    s.text(12, 44, tx["size_sub"], 12, "muted")
    rows = [(tx["names"][k], tx["est_note"] if kind == "est" else tx["notes"][k], kind, v) for k, kind, v in SIZE_ROWS]
    hbars(s, 12, 80, 190, 560, [0, 25, 50, 75, 100], rows, lambda v: f"{v:.0f}")
    s.save(f"size-{lang}-{scheme}.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for scheme in THEMES:
        for lang in TEXT:
            speed(scheme, lang)
            rd(scheme, lang)
            time_chart(scheme, lang)
            size_chart(scheme, lang)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
