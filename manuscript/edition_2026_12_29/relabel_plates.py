"""Plates 1 to 6 with errors as a share of the scan radius instead of pixels.

The curves are not touched. Input: the December 25 plates in manuscript/edition/figures. The labels
under the panels are painted over and written again in the same font, size, color and place. The
percentages come from research/full18/units_2026_12_30/drawing_percent.json, rounded up, because
they are upper bounds.

    python -B relabel_plates.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "edition" / "figures"
PERCENT = json.loads((HERE.parents[1] / "research" / "full18" / "units_2026_12_30" / "drawing_percent.json").read_text(encoding="utf-8"))
FONT = {False: "C:/Windows/Fonts/times.ttf", True: "C:/Windows/Fonts/timesbd.ttf"}


def label_boxes(img):
    """Bounding boxes of the text under the panels: rows of ink between y0 and y1 for each column."""
    dark = np.asarray(img.convert("RGB")).min(axis=2) < 200
    return dark


def text_box(dark, cx, cy, half_w, half_h):
    region = dark[cy - half_h: cy + half_h, cx - half_w: cx + half_w]
    ys, xs = np.where(region)
    assert len(ys), "no text found near (%d, %d)" % (cx, cy)
    return cx - half_w + xs.min(), cy - half_h + ys.min(), cx - half_w + xs.max() + 1, cy - half_h + ys.max() + 1


def ink(img, box):
    """Color of the text: the most common of its darkest pixels."""
    a = np.asarray(img.convert("RGB").crop(box)).reshape(-1, 3)
    d = a[a.sum(axis=1) <= np.percentile(a.sum(axis=1), 6)]
    values, counts = np.unique(d, axis=0, return_counts=True)
    return tuple(int(v) for v in values[counts.argmax()])


def fitted_font(old_text, width, bold):
    for size in range(20, 120):
        f = ImageFont.truetype(FONT[bold], size)
        left, _, right, _ = f.getbbox(old_text)
        if right - left >= width:
            return f
    raise ValueError("font size not found")


def rewrite(img, dark, cx, cy, old_text, new_text, bold, half_w, half_h=44):
    box = text_box(dark, cx, cy, half_w, half_h)
    color = ink(img, box)
    font = fitted_font(old_text, box[2] - box[0], bold)
    draw = ImageDraw.Draw(img)
    draw.rectangle((box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6), fill="white")
    draw.text(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2), new_text, font=font, fill=color, anchor="mm")
    return box, font.size


def main():
    old = json.loads((HERE.parent / "edition" / "data" / "constant_fit_intervals.json").read_text(encoding="utf-8"))["panels"]
    for name, group in (("plate01_D_all.png", "D"), ("plate03_S_all.png", "S"), ("plate05_T_all.png", "T")):
        img = Image.open(OLD / name).convert("RGB")
        dark = label_boxes(img)
        W, H = img.size
        for i in range(4):
            tag = group + str(i + 1)
            b = old[tag]["best"]
            radius = b["limit_px"] / 0.05
            scale = b["h_px"][1] / b["metric"]["hausdorff_mm"][1]
            rms_px = b["metric"]["rms_points_mm"][1] * scale
            cy = round(H * (0.2653 + 0.2378 * i))
            was = "RMS \u2264 %.3f px" % rms_px, "H \u2264 %.3f px  (%.2f%%)" % (b["h_px"][1], 100 * b["h_px"][1] / radius)
            now = "RMS \u2264 %.2f%%" % PERCENT[tag]["rms_upper"], "H \u2264 %.2f%%" % PERCENT[tag]["h_upper"]
            for cx, o, n in ((0.5, was[0], now[0]), (0.8275, was[1], now[1])):
                box, size = rewrite(img, dark, round(W * cx), cy, o, n, False, round(W * 0.15))
                print(name, tag, "%-28s -> %-16s font %d at %s" % (o, n, size, box))
        img.save(HERE / "figures" / name, dpi=(400, 400))
    counts = dict(line.replace(chr(34), "").split(",")[:2] for line in (HERE.parent / "edition" / "data" / "constant_and_programmed.csv").read_text().splitlines()[1:])
    for name, group in (("plate02_D_all.png", "D"), ("plate04_S_all.png", "S"), ("plate06_T_all.png", "T")):
        img = Image.open(OLD / name).convert("RGB")
        dark = label_boxes(img)
        W, H = img.size
        for i in range(4):
            tag = group + str(i + 1)
            count = format(int(counts[tag]), ",")
            o, n = "%s   \u00b7   %s pixels" % (tag, count), "%s   \u00b7   %s points" % (tag, count)
            box, size = rewrite(img, dark, round(W * 0.1725), round(H * (0.2605 + 0.2378 * i)), o, n, True, round(W * 0.15))
            print(name, tag, "%-28s -> %-28s font %d at %s" % (o, n, size, box))
        img.save(HERE / "figures" / name, dpi=(360, 360))


if __name__ == "__main__":
    main()
