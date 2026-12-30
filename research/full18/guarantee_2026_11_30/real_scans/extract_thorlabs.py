"""Read the four measured scans out of Figure 10 of the Thorlabs application note.

Source: resources/References/Thorlabs_Risley_Prism_Scanner_App_Note.pdf (Revision 1), page 18,
Figure 10: "patterns generated with the dual wedge scanner that were measured with a beam
profiler". The bench (section 5.1 of the note): a 635 nm source, two PS810-A wedges in PRM1Z8
rotation mounts, a BS106-VIS beam profiler.

The figure is stored in the PDF as drawing commands, not as a picture. Every measured point is a
small filled red circle. This script takes the centre of each circle, in the order in which the
circles are stored, and converts page coordinates to millimetres with the tick marks of the axes
(ticks every 0.5 mm from -3.5 to 3.5). Nothing is fitted and nothing is smoothed.

Resolution: the PDF stores coordinates on a grid of 0.06 point; one millimetre is 25.66 points, so
a circle centre is known to about 0.0012 mm (half a grid step), and the scale to about 0.03 percent.

The note does not print the clock of the recordings. The points are written here with their index
only; solve_scan.py attaches a clock (see README.md in this folder).

    python -B extract_thorlabs.py
"""
import csv
import json
from pathlib import Path

import fitz
import numpy as np

HERE = Path(__file__).resolve().parent
PDF = HERE.parents[3] / "resources" / "References" / "Thorlabs_Risley_Prism_Scanner_App_Note.pdf"
PAGE = 17                                   # zero based: printed page 18
PANELS = {                                  # name: (title in the note, page rectangle x0, x1, y0, y1)
    "limacon_1_2": ("Limacon, relative speeds 1 and 2", 90, 300, 180, 380),
    "rose_1_10": ("Relative speeds 1 and 10", 330, 560, 180, 380),
    "trifolium_1_m2": ("Trifolium, relative speeds 1 and -2", 90, 300, 420, 620),
    "rose_1_m10": ("Relative speeds 1 and -10", 330, 560, 420, 620),
}
TICKS_MM = np.arange(-3.5, 3.51, 0.5)


def main():
    page = fitz.open(PDF)[PAGE]
    drawings = page.get_drawings()
    markers, ticks_v, ticks_h = [], [], []
    for order, d in enumerate(drawings):
        items = d["items"]
        if d.get("type") == "fs" and d.get("fill") == (1.0, 0.0, 0.0) and all(it[0] == "c" for it in items):
            r = d["rect"]
            markers.append((order, 0.5 * (r.x0 + r.x1), 0.5 * (r.y0 + r.y1)))
        elif d.get("type") == "s" and d.get("color") == (0.0, 0.0, 0.0) and len(items) == 1 and items[0][0] == "l":
            p, q = items[0][1], items[0][2]
            if p.x == q.x and abs(p.y - q.y) < 8:
                ticks_v.append((p.x, 0.5 * (p.y + q.y)))          # tick of an x axis
            elif p.y == q.y and abs(p.x - q.x) < 8:
                ticks_h.append((0.5 * (p.x + q.x), p.y))          # tick of a y axis
    markers, ticks_v, ticks_h = np.array(markers), np.array(ticks_v), np.array(ticks_h)
    summary = {}
    for name, (title, x0, x1, y0, y1) in PANELS.items():
        inside = lambda a: (a[:, -2] > x0) & (a[:, -2] < x1) & (a[:, -1] > y0) & (a[:, -1] < y1)
        tx = np.sort(ticks_v[inside(ticks_v)][:, 0])
        ty = np.sort(ticks_h[inside(ticks_h)][:, 1])
        assert len(tx) == len(TICKS_MM) and len(ty) == len(TICKS_MM), (name, len(tx), len(ty))
        # least squares line through the 15 ticks of each axis
        sx, ox = np.polyfit(TICKS_MM, tx, 1)
        sy, oy = np.polyfit(TICKS_MM, ty[::-1], 1)                # the page y axis points down
        mk = markers[inside(markers)]
        mk = mk[np.argsort(mk[:, 0])]                             # stored order
        x_mm = (mk[:, 1] - ox) / sx
        y_mm = (mk[:, 2] - oy) / sy
        step = np.hypot(np.diff(x_mm), np.diff(y_mm))
        with open(HERE / f"thorlabs_fig10_{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["index", "x_mm", "y_mm"])
            for i, (x, y) in enumerate(zip(x_mm, y_mm)):
                w.writerow([i, "%.4f" % x, "%.4f" % y])
        summary[name] = dict(title=title, points=int(len(mk)), points_per_mm_x=float(sx), points_per_mm_y=float(-sy),
                             tick_misfit_points=float(max(np.max(abs(np.polyval([sx, ox], TICKS_MM) - tx)),
                                                          np.max(abs(np.polyval([sy, oy], TICKS_MM) - ty[::-1])))),
                             step_mm_median=float(np.median(step)), step_mm_max=float(step.max()),
                             x_range_mm=[float(x_mm.min()), float(x_mm.max())],
                             y_range_mm=[float(y_mm.min()), float(y_mm.max())])
        print("%-15s %5d points, scale %.3f and %.3f points per mm, ticks off the line by at most %.3f point; "
              "step between stored neighbours: median %.3f mm, largest %.3f mm"
              % (name, len(mk), sx, -sy, summary[name]["tick_misfit_points"], np.median(step), step.max()))
    (HERE / "thorlabs_fig10_extraction.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
