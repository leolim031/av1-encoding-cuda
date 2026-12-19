"""Writes the charts of the README as SVG files, one per colour scheme.

    python tools/readme_charts.py

The numbers are measurements: the speeds are the table of
docs/gpu-performance.md (whole process), the rate points are a run of
`tests/bdsuite.py --points` (60 frames, PSNR of the luma plane).
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "images"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI','Noto Sans',Helvetica,Arial,sans-serif"

# Colours per scheme: surface (the page behind the picture), inks, chart
# chrome and one colour per encoder family.
THEMES = {
    "light": dict(surface="#ffffff", text="#1f2328", muted="#59636e", grid="#e7e7e7", axis="#c2c2c2",
                  ours="#257de0", nvenc="#f47230", svt="#00b894"),
    "dark": dict(surface="#0d1117", text="#f0f6fc", muted="#9198a1", grid="#30363d", axis="#474747",
                 ours="#338ced", nvenc="#e76624", svt="#00a888"),
}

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
        "ours": [(103184, 38.81), (62043, 36.64), (35426, 34.32), (19193, 31.81), (9696, 29.18), (4533, 26.61)],
        "nvenc": [(145853, 40.86), (84526, 38.25), (47137, 35.80), (27317, 33.44), (16021, 31.22), (9230, 28.95)],
        "svt": [(107093, 37.83), (71904, 36.19), (43082, 34.25), (24044, 32.17), (12746, 30.04), (6322, 28.00)],
    }),
    ("pedestrian_area 1080p25", [1, 2, 5, 10], [32, 36, 40, 44], {
        "ours": [(13497, 42.56), (7324, 41.67), (4264, 40.50), (2452, 38.88), (1388, 36.86), (788, 34.51)],
        "nvenc": [(17122, 43.67), (7545, 42.33), (4025, 41.07), (2407, 39.64), (1539, 38.11), (1013, 36.37)],
        "svt": [(8605, 41.72), (5066, 40.98), (3095, 39.94), (1911, 38.64), (1178, 37.10), (717, 35.46)],
    }),
]
RD_NAMES = [("ours", "av1cuda"), ("nvenc", "hevc_nvenc p5, no B-frames"), ("svt", "SVT-AV1 preset 10")]


class Svg:
    def __init__(self, w, h, theme, title):
        self.t = theme
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" font-family="{FONT}">',
            f"<title>{title}</title>",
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


def speed(scheme):
    t = THEMES[scheme]
    label_w, bar_w, pitch, top = 138, 196, 42, 100
    s = Svg(860, top + pitch * max(len(rows) for _, _, _, rows in SPEED) + 36, t,
            "Encoding speed of av1cuda, hevc_nvenc and SVT-AV1 at 1080p and 4K")
    s.text(12, 24, "Encoding speed, frames per second", 15, weight=600)
    s.text(12, 44, "RTX 3090 Ti + Ryzen 9 5950X · whole process, file reading and writing included", 12, "muted")
    for p, (name, note, ticks, rows) in enumerate(SPEED):
        x0 = 12 + p * 432
        bx = x0 + label_w + 12
        scale = bar_w / (ticks[-1] * 1.08)
        bottom = top + pitch * len(rows) - 8
        s.text(x0, 80, name, 13, weight=600)
        s.text(x0 + (46 if name == "1080p" else 26), 80, note, 12, "muted")
        for v in ticks:
            x = bx + v * scale
            if v:
                s.line(x, top - 6, x, bottom, "grid")
            s.text(x, bottom + 18, str(v), 11, "muted", "middle")
        for i, (label, kind_note, kind, fps) in enumerate(rows):
            y = top + i * pitch
            s.text(x0 + label_w, y + 9, label, 12.5, anchor="end", weight=700 if kind == "ours" else 400)
            s.text(x0 + label_w, y + 24, kind_note, 11, "muted", "end")
            w, h = fps * scale, 18
            s.add(f'<path d="M{bx:.1f},{y + 3} h{w - 4:.1f} q4,0 4,4 v{h - 8} q0,4 -4,4 h{-(w - 4):.1f} Z" '
                  f'fill="{t[kind]}"/>')
            s.text(bx + w + 8, y + 17, f"{fps:.0f}", 12.5, weight=700 if kind == "ours" else 400)
        s.line(bx, top - 6, bx, bottom, "axis")
    s.save(f"speed-{scheme}.svg")


def rd(scheme):
    t = THEMES[scheme]
    s = Svg(860, 404, t, "Rate-distortion curves of av1cuda, hevc_nvenc and SVT-AV1 on two 1080p clips")
    s.text(12, 24, "Quality against bitrate", 15, weight=600)
    s.text(12, 44, "60 frames · PSNR of the luma plane in dB · higher and further left is better", 12, "muted")
    x = 12
    for kind, name in RD_NAMES:
        s.line(x, 68, x + 26, 68, kind, 2)
        s.marker(x + 13, 68, kind, kind)
        s.text(x + 34, 72, name, 12)
        x += 34 + len(name) * 6.7 + 26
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
        s.text(x0 + pw, top + ph + 38, "bitrate, Mbit/s (log scale)", 11, "muted", "end")
        for kind in ("svt", "nvenc", "ours"):
            pts = [(px(k / 1000), py(d)) for k, d in series[kind]]
            path = " ".join(f"{'M' if i == 0 else 'L'}{a:.1f},{b:.1f}" for i, (a, b) in enumerate(pts))
            s.add(f'<path d="{path}" fill="none" stroke="{t[kind]}" stroke-width="2" stroke-linejoin="round" '
                  f'stroke-linecap="round"/>')
            for a, b in pts:
                s.marker(a, b, kind, kind)
        a, b = px(series["ours"][-1][0] / 1000), py(series["ours"][-1][1])
        s.text(a + 12, b + 17, "av1cuda", 12, weight=700)
    s.save(f"rd-{scheme}.svg")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for scheme in THEMES:
        speed(scheme)
        rd(scheme)
    print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.svg"))))
