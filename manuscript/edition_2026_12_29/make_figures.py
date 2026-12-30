"""Figures 2 and 4 to 9 and Plates 7 to 10 with pure numbers on every axis.

Lengths are in prism thicknesses and rates in turns per exposure. The published Thorlabs scans are
measured in units of their own outer radius. Everything is drawn from stored results.

    python -B make_figures.py            all of them
    python -B make_figures.py 2 7        only these figure numbers (plates are p7 to p10)
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import json
import sys
from fractions import Fraction as Q
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FULL24 = ROOT / "research" / "full24"
OLD18 = ROOT / "archive" / "full18"
FULL18 = OLD18 / "research" / "full18"
UNITS = FULL24 / "units_2026_12_30"
RUN = FULL24 / "recover24_2026_12_29"
DATA = ROOT / "manuscript" / "edition" / "data"
OUT = HERE / "figures"
for folder in (UNITS, RUN, OLD18):
    sys.path.insert(0, str(folder))

INK, TEAL, ORANGE, SLATE, GRID, RULE = "#173854", "#00796D", "#BF4921", "#506B80", "#E3ECF0", "#A6BECA"
plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 8.5, "axes.edgecolor": RULE,
                     "axes.linewidth": 0.6, "xtick.color": SLATE, "ytick.color": SLATE, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "axes.labelcolor": INK, "text.color": INK, "pdf.fonttype": 42})
LONG = 3.0                                                # thickness used in the runs (mm)
MICRON = 1 / 3000                                         # one micrometre in thicknesses


def open_axes(*axes):
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)


def save(fig, name, dpi=400):
    fig.savefig(OUT / name, dpi=dpi)
    plt.close(fig)
    print("wrote", name, flush=True)


# ------------------------------------------------------------------------------------------ Figure 2

def figure2():
    sys.path.insert(0, str(FULL18 / "blind_full_prior_2026_12_01"))
    import realistic
    realistic.GLASS = (1.45, 1.55)                        # the range of the run with seed 20261210
    realistic.use_realistic_ranges()
    stored = json.loads((FULL18 / "blind_full_prior_2026_12_01" / "realistic_results_20261210.json").read_text(encoding="utf-8"))["rows"][20]
    for index, nat, x, data, _ in realistic.scans(20261210, 21):
        pass
    assert index == 20 and np.allclose(nat, stored["truth"], atol=1e-12)
    z = data[:, 0] + 1j * data[:, 1]
    best = realistic.finder.two_wedge_fit(z, data.ravel(), -1.6422, -0.6512, iterations=400)
    window = np.hanning(200)
    f = np.linspace(-0.175, 0.175, 7001)                  # turns per exposure
    kernel = np.exp(-2j * np.pi * np.outer(f, np.arange(200))) * window / window.sum()
    first, rest = abs(kernel @ (z - z.mean())) / LONG, abs(kernel @ best[1]) / LONG
    weak = nat[1] / 20
    top = int(np.argmax(rest))
    print("   record 20: weak rotor at %.5f turns per exposure, wedge %.5f deg; residual peak %.3e at %.5f" % (weak, nat[4], rest[top], f[top]))
    fig, axes = plt.subplots(2, 1, figsize=(5.56, 3.45), sharex=True, gridspec_kw=dict(height_ratios=[1.12, 1], hspace=0.42))
    a, b = axes
    a.semilogy(f, first, color=INK, lw=0.8)
    a.set_ylim(3e-7, 30)
    a.set_yticks([1e-6, 1e-4, 1e-2, 1])
    a.set_title("(a)   Observed trace", loc="left", fontsize=8.8, fontweight="bold")
    for rate, dx, dy in ((nat[0] / 20, -0.052, 0.9), (nat[2] / 20, 0.030, 0.9)):
        k = int(np.argmin(abs(f - rate)))
        a.annotate("%.4f" % rate if rate >= 0 else "\u2212%.4f" % -rate, xy=(rate, first[k]), xytext=(rate + dx, first[k] * dy), fontsize=7.8, va="center",
                   ha="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
    a.annotate("Weak rotor at +%.5f" % weak, xy=(weak, 0.35), xytext=(weak + 0.03, 0.35), color=ORANGE, fontsize=7.8, va="center",
               arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.6))
    a.text(0.985, 0.90, "Log scale", transform=a.transAxes, ha="right", va="center", color=SLATE, fontsize=7.5)
    b.plot(f, 1000 * rest, color=TEAL, lw=0.9)
    b.plot(f[top], 1000 * rest[top], "o", color=TEAL, ms=4)
    b.annotate("%.2f \u00d7 10$^{-3}$ at +%.5f" % (1000 * rest[top], f[top]), xy=(f[top], 1000 * rest[top]), xytext=(f[top] + 0.03, 1000 * rest[top] * 0.94),
               color=TEAL, fontsize=7.8, va="center", arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.6))
    b.set_ylim(0, 6.8)
    b.set_yticks([0, 2, 4, 6])
    b.set_title("(b)   Residual after a two-wedge fit", loc="left", fontsize=8.8, fontweight="bold")
    b.set_xlabel("Signed frequency (turns per exposure)")
    b.set_xlim(-0.175, 0.175)
    b.set_xticks([-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15])
    a.set_ylabel("Amplitude")
    b.set_ylabel("Amplitude (10$^{-3}$)")
    for ax in axes:
        ax.axvline(weak, color=ORANGE, lw=0.8, ls=(0, (4, 2)), zorder=1)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    open_axes(a, b)
    fig.align_ylabels(axes)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.93, bottom=0.115)
    save(fig, "fig02_weak_rotor.png")


# ------------------------------------------------------------------------------------- Figures 4 and 5

def experiment():
    summary = json.loads((RUN / "summary24_20261230.json").read_text(encoding="utf-8"))
    rows = []
    for p in range(4):
        rows += json.loads((RUN / f"realistic24_results_20261230_part{p}of4.json").read_text(encoding="utf-8"))["rows"]
    return summary, {r["index"]: r for r in rows}


def figure4():
    summary, _ = experiment()
    solved = [r for r in summary["rows"] if r["solved"]]
    flagged = set(summary["flagged"])
    fig, axes = plt.subplots(1, 2, figsize=(5.56, 2.75))
    for ax, key, factor, title, unit, word in ((axes[0], "face_deg", 1, "(a)   Face tilt", "Largest face tilt error (\u00b0)", "%.3g\u00b0"),
                                               (axes[1], "screen_mm", 1 / LONG, "(b)   Screen distance", "Absolute distance error", "%.3g")):
        for group, color, marker, size in ((False, TEAL, "o", 9), (True, ORANGE, "^", 12)):
            pts = [(1000 * r["bound_um"] * MICRON, factor * r["kinds"][key]) for r in solved if (r["index"] in flagged) == group]
            ax.scatter(*zip(*pts), s=size, c=color, marker=marker, linewidths=0, alpha=0.9, zorder=3)
        top = max(solved, key=lambda r: r["kinds"][key])
        ax.annotate(word % (factor * top["kinds"][key]), xy=(1000 * top["bound_um"] * MICRON, factor * top["kinds"][key]), xytext=(-42, -2),
                    textcoords="offset points", fontsize=7.5, arrowprops=dict(arrowstyle="-", color=INK, lw=0.5))
        ax.set_yscale("log")
        ax.set_ylabel(unit)
        ax.grid(True, color=GRID, lw=0.5, zorder=0)
        ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
    open_axes(*axes)
    fig.supxlabel("Upper bound on maximum coordinate error (10$^{-3}$)", fontsize=8.5, y=0.105)
    n = len(flagged)
    handles = [plt.Line2D([], [], marker="^", color=ORANGE, ls="", ms=5), plt.Line2D([], [], marker="o", color=TEAL, ls="", ms=4.5)]
    fig.legend(handles, ["Face tilt error > 0.30\u00b0 or index error > 0.05 (%d)" % n, "Other fits (%d)" % (len(solved) - n)], loc="lower center",
               ncol=2, frameon=False, fontsize=7.8, labelcolor=INK, handletextpad=0.3, columnspacing=2.2, bbox_to_anchor=(0.5, -0.015))
    fig.subplots_adjust(left=0.10, right=0.985, top=0.90, bottom=0.25, wspace=0.34)
    save(fig, "fig04_fit_errors.png")


def figure5():
    import model24
    summary, rows = experiment()
    r = rows[summary["pair"]]
    data = np.array(r["data_um"], float) / 1000
    a, b = np.array(r["truth"]), np.array(r["found"])
    fa, fb = model24.forward(a).reshape(200, 2), model24.forward(b).reshape(200, 2)
    worst = lambda u, v: np.sort(np.max(abs(u - v), axis=1)) * 1000 / LONG
    fig, axes = plt.subplots(1, 2, figsize=(5.56, 2.6))
    ax = axes[0]
    ax.scatter(*(data / LONG).T, s=5, c=INK, linewidths=0, zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Horizontal position")
    ax.set_ylabel("Vertical position")
    ax.set_title("(a)   Simulated positions", loc="left", fontsize=8.5, fontweight="bold")
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    ax = axes[1]
    rank = np.arange(1, 201)
    ax.plot(rank, worst(fa, data), color=TEAL, lw=1.3, label="Model A,  $d$ = %.2f" % (a[18] / LONG))
    ax.plot(rank, worst(fb, data), color=ORANGE, lw=1.1, ls="--", label="Model B,  $d$ = %.2f" % (b[18] / LONG))
    ax.plot(rank, worst(fa, fb), color=INK, lw=1.1, ls="-.", label="A versus B")
    ax.axhline(10 / 3, color=SLATE, lw=0.6, ls=(0, (4, 3)))
    ax.text(200, 3.42, "Tolerance 1/300", ha="right", va="bottom", color=SLATE, fontsize=7)
    ax.set_xlim(1, 200)
    ax.set_ylim(0, 3.85)
    ax.set_xlabel("Rank among 200 observations")
    ax.set_ylabel("Upper bound (10$^{-3}$)")
    ax.set_title("(b)   Coordinate errors by rank", loc="left", fontsize=8.5, fontweight="bold")
    ax.legend(loc="upper left", bbox_to_anchor=(0.02, 0.84), fontsize=7, frameon=False, handlelength=2.6, borderaxespad=0.0)
    ax.grid(True, color=GRID, lw=0.5, zorder=0)
    open_axes(*axes)
    fig.subplots_adjust(left=0.09, right=0.975, top=0.90, bottom=0.17, wspace=0.30)
    save(fig, "fig05_pair.png")


# ------------------------------------------------------------------------ Figures 6 and 7, Plates 7 to 10

def thorlabs():
    from research.full18.geometric_inverse_2026_12_22.shape import snell
    R = json.loads((UNITS / "thorlabs_radius.json").read_text(encoding="utf-8"))["radius_mm"]
    rows = json.loads((FULL18 / "geometric_inverse_2026_12_22" / "common.json").read_text(encoding="utf-8"))["rows"]
    points = list(csv.DictReader((DATA / "Thorlabs.csv").read_text().splitlines()))
    out = {}
    for tag, row in rows.items():
        t = tag[:2]
        mine = [p for p in points if p["panel"] == t]
        shift = np.array(row["shift"], float)
        curve = snell.forward(row["x"], np.linspace(0, 1, 32769)) + shift
        out[t] = dict(xy=np.array([[float(p["x_mm"]), float(p["y_mm"])] for p in mine]) / R,
                      miss=np.array([float(p["independent_um"]) for p in mine]) / 1000 / R, curve=curve / R,
                      reverse=float(np.mean([float(Q(v)) for v in row["cloud"]["curve_to_points_mm"]])) / R,
                      ratio=int(round(row["x"][0] / row["x"][1])))
    return out


def signed(v):
    return ("+" if v > 0 else "\u2212") + str(abs(v))


def pct(v, k=2):
    return ("%%.%df" % k) % (100 * v) + "%"


def figure6():
    scans = thorlabs()
    fig = plt.figure(figsize=(4.9, 8.38))
    fig.text(0.215, 0.984, "Thorlabs", ha="center", va="center", fontsize=15, fontweight="bold", color=ORANGE)
    fig.text(0.785, 0.984, "Our reconstruction", ha="center", va="center", fontsize=15, fontweight="bold", color=TEAL)
    fig.text(0.215, 0.961, "Measured positions", ha="center", va="center", fontsize=10, color=SLATE)
    fig.text(0.785, 0.961, "Fitted trajectory", ha="center", va="center", fontsize=10, color=SLATE)
    fig.add_artist(plt.Line2D((0.01, 0.99), (0.945, 0.945), color=INK, lw=0.8))
    for i, (tag, s) in enumerate(scans.items()):
        bottom = 0.945 - 0.2275 * (i + 1) + 0.008
        for left, kind in ((0.03, 0), (0.60, 1)):
            ax = fig.add_axes([left, bottom, 0.37, 0.37 * 4.9 / 8.38])
            ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal")
            for g in np.arange(-3, 4) / 3:
                ax.axhline(g, color=RULE if g == 0 else GRID, lw=0.6, zorder=0)
                ax.axvline(g, color=RULE if g == 0 else GRID, lw=0.6, zorder=0)
            ax.axis("off")
            if kind == 0:
                ax.scatter(*s["xy"].T, s=2.6, c=ORANGE, linewidths=0, zorder=3)
            else:
                ax.plot(*s["curve"].T, color=TEAL, lw=0.9, zorder=3)
        middle = bottom + 0.108
        fig.text(0.5, middle + 0.052, tag, ha="center", va="center", fontsize=12, fontweight="bold")
        fig.text(0.5, middle + 0.020, "Speed ratio", ha="center", va="center", fontsize=10, color=SLATE)
        fig.text(0.5, middle - 0.001, signed(s["ratio"]), ha="center", va="center", fontsize=13, fontweight="bold")
        fig.text(0.5, middle - 0.034, "RMS error", ha="center", va="center", fontsize=10, color=SLATE)
        fig.text(0.5, middle - 0.055, pct(np.sqrt(np.mean(s["miss"] ** 2))), ha="center", va="center", fontsize=12, fontweight="bold")
        if i < 3:
            fig.add_artist(plt.Line2D((0.01, 0.99), (bottom - 0.007,) * 2, color=GRID, lw=0.7))
    fig.text(0.5, 0.012, "Unit: outer radius of the scan. Each grid square is one third of it.", ha="center", va="center", fontsize=9.5, color=SLATE)
    save(fig, "fig06_Thorlabs_pair.pdf")


def figure7():
    scans = thorlabs()
    fig, ax = plt.subplots(figsize=(5.56, 2.6))
    for i, (tag, s) in enumerate(scans.items()):
        order = np.argsort(s["miss"])
        spread = ((np.arange(len(order)) * 0.6180339887) % 1.0 - 0.5) * 0.40
        y = 3 - i
        ax.scatter(100 * s["miss"][order], y + 0.17 + spread, s=4, c=TEAL, alpha=0.35, linewidths=0, zorder=3)
        rms, worst, back = np.sqrt(np.mean(s["miss"] ** 2)), s["miss"].max(), s["reverse"]
        for v, marker, color, size in ((rms, "D", INK, 17), (worst, "o", TEAL, 20), (back, "^", ORANGE, 20)):
            ax.scatter(100 * v, y - 0.22, s=size, c=color, marker=marker, linewidths=0, zorder=4)
            left = marker == "^" and tag == "T1"
            ax.annotate(("%.2f" if v < 0.02 else "%.1f") % (100 * v), xy=(100 * v, y - 0.22), xytext=(-6 if left else 6, 0), textcoords="offset points",
                        va="center", ha="right" if left else "left", color=color, fontsize=7.8)
        ax.axhline(y - 0.5, color=GRID, lw=0.6, zorder=0)
    ax.set_yticks([3, 2, 1, 0], list(scans), fontweight="bold")
    ax.tick_params(axis="y", length=0, labelcolor=INK, labelsize=8.5)
    ax.set_ylim(-0.5, 3.55)
    ax.set_xlim(-0.05, 6.8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_xlabel("Distance (% of the scan radius)")
    open_axes(ax)
    ax.spines["left"].set_visible(False)
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=k) for m, c, k in (("D", INK, 4), ("o", TEAL, 4.5), ("^", ORANGE, 4.5))]
    fig.legend(handles, ["RMS distance", "Forward maximum", "Reverse maximum"], loc="upper center", ncol=3, frameon=False, fontsize=8,
               labelcolor=INK, handletextpad=0.4, columnspacing=1.8, bbox_to_anchor=(0.52, 1.01))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.90, bottom=0.15)
    save(fig, "fig07_Thorlabs_residuals.png")


NAMES = {"T1": "Lima\u00e7on", "T2": "Nine-lobed rose", "T3": "Trifolium", "T4": "Eleven-lobed rose"}


def plate(number):
    tag = {7: "T1", 8: "T2", 9: "T3", 10: "T4"}[number]
    s = thorlabs()[tag]
    xy, curve, dots = s["xy"], s["curve"], (13 if len(s["xy"]) < 200 else 9)
    fig = plt.figure(figsize=(6.35, 8.5))
    W, Hh = 6.35, 8.5
    fig.text(0.021, 0.977, "%s    %s" % (tag, NAMES[tag]), fontsize=18, fontweight="bold", va="center")
    fig.text(0.979, 0.976, "Speed ratio " + signed(s["ratio"]), fontsize=13.5, fontweight="bold", va="center", ha="right")
    fig.text(0.021, 0.941, "Thorlabs, Fig. 10", fontsize=11.5, color=SLATE, va="center")
    fig.text(0.979, 0.941, "%d distinct profiler centers" % len(xy), fontsize=11.5, color=SLATE, va="center", ha="right")
    rule = lambda y, x0=0.02, x1=0.98: fig.add_artist(plt.Line2D((x0, x1), (y, y), color=RULE, lw=0.7))
    rule(0.916)

    def frame(left, bottom, width, ticks, lim=1.13):
        ax = fig.add_axes([left, bottom, width, width * W / Hh])
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal")
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.tick_params(labelsize=9.5, labelcolor=INK, color=RULE, length=3)
        for t in ticks:
            ax.axhline(t, color=RULE if t == 0 else GRID, lw=0.7, zorder=0)
            ax.axvline(t, color=RULE if t == 0 else GRID, lw=0.7, zorder=0)
        for side in ax.spines.values():
            side.set(color="#8FA9B8", linewidth=0.8)
        return ax

    top = frame(0.062, 0.560, 0.41, [-1, 0, 1])
    top.scatter(*xy.T, s=dots, c=ORANGE, linewidths=0, zorder=3)
    fig.text(0.267, 0.889, "Measured centers", fontsize=12.5, fontweight="bold", color=ORANGE, ha="center", va="center")
    other = frame(0.560, 0.560, 0.41, [-1, 0, 1])
    other.plot(*curve.T, color=INK, lw=1.2, zorder=3)
    fig.text(0.765, 0.889, "Fitted trajectory", fontsize=12.5, fontweight="bold", ha="center", va="center")
    fig.text(0.5, 0.515, "Unit: outer radius of the scan     \u00b7     Shared two-wedge fit", fontsize=11, color=SLATE, ha="center", va="center")
    rule(0.489)
    fig.text(0.062, 0.459, "Overlay", fontsize=14, fontweight="bold", va="center")
    big = frame(0.062, 0.037, 0.525, [-1, -0.5, 0, 0.5, 1])
    big.set_xticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
    big.set_yticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
    big.plot(*curve.T, color=INK, lw=1.2, zorder=3)
    big.scatter(*xy.T, s=dots + 3, c=ORANGE, linewidths=0.35, edgecolors="white", zorder=4)
    k = int(np.argmax(s["miss"]))
    near = curve[int(np.argmin(np.linalg.norm(curve - xy[k], axis=1)))]
    mid, half = 0.5 * (xy[k] + near), 0.08
    big.add_patch(Rectangle(mid - half, 2 * half, 2 * half, fill=False, ec=TEAL, lw=1.4, zorder=5))
    box = fig.add_axes([0.396, 0.4525, 0.017, 0.017 * W / Hh])
    box.set(xticks=[], yticks=[])
    for side in box.spines.values():
        side.set(color=TEAL, linewidth=1.3)
    fig.text(0.587, 0.459, "Enlarged region", fontsize=11.5, color=TEAL, ha="right", va="center")
    fig.text(0.640, 0.459, "Largest forward distance", fontsize=13, fontweight="bold", color=TEAL, va="center")
    zoom = fig.add_axes([0.640, 0.180, 0.338, 0.338 * W / Hh])
    zoom.set(xlim=(mid[0] - half, mid[0] + half), ylim=(mid[1] - half, mid[1] + half), xticks=[], yticks=[])
    for side in zoom.spines.values():
        side.set(color=TEAL, linewidth=1.2)
    zoom.plot(*curve.T, color=INK, lw=1.3, zorder=2)
    zoom.scatter(*xy.T, s=20, c=ORANGE, linewidths=0.35, edgecolors="white", zorder=3)
    zoom.plot(*np.array([xy[k], near]).T, color=TEAL, lw=1.8, zorder=4)
    zoom.scatter(*xy[k], s=36, c=ORANGE, linewidths=0, zorder=5)
    zoom.scatter(*near, s=24, c=INK, linewidths=0.5, edgecolors="white", zorder=5)
    x0, y0 = mid[0] - 0.9 * half, mid[1] - 0.9 * half
    zoom.plot([x0, x0 + 0.03], [y0, y0], color=INK, lw=1.2, marker="|", ms=5, zorder=6)
    zoom.text(x0 + 0.015, y0 + 0.006, "3%", ha="center", va="bottom", fontsize=9.5, zorder=6,
              bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))
    rms = np.sqrt(np.mean(s["miss"] ** 2))
    for y, name, v, color in ((0.146, "Forward max.", pct(s["miss"][k]), TEAL), (0.097, "RMS distance", pct(rms), INK), (0.048, "Reverse max.", pct(s["reverse"]), INK)):
        fig.text(0.640, y, name, fontsize=11.5, color=color, va="center")
        fig.text(0.978, y, v, fontsize=12.5, fontweight="bold", color=color, va="center", ha="right")
    rule(0.1215, 0.640, 0.978)
    rule(0.0725, 0.640, 0.978)
    save(fig, {7: "plate07_T1.png", 8: "plate08_T2.png", 9: "plate09_T3.png", 10: "plate10_T4.png"}[number], dpi=320)


# ------------------------------------------------------------------------------------- Figures 8 and 9

def figure8():
    d = json.loads((UNITS / "figure8.json").read_text(encoding="utf-8"))
    v = np.array(d["rows"])
    fig, axes = plt.subplots(1, 2, figsize=(5.56, 2.85))
    a, b = axes
    a.loglog(v[:, 0], v[:, 2], color=TEAL, lw=1.4, label="200 spots")
    a.loglog(v[:, 0], v[:, 1], color=INK, lw=1.4, ls="--", label="17 spots")
    a.set_title("(a)   Weakest joint response", loc="left", fontsize=8.8, fontweight="bold")
    b.loglog(v[:, 0], v[:, 3], color=INK, lw=1.4, label="Speed")
    b.loglog(v[:, 0], v[:, 4], color=ORANGE, lw=1.4, ls="--", label="Phase")
    b.loglog(v[:, 0], v[:, 5], color=TEAL, lw=1.4, ls="-.", label="Index")
    b.set_title("(b)   Third wedge, 17 spots", loc="left", fontsize=8.8, fontweight="bold")
    for ax in axes:
        ax.set_xticks([1e-6, 1e-4, 1e-2, 1, 10], ["10$^{-6}$", "10$^{-4}$", "0.01", "1", "10"])
        ax.minorticks_off()
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=1.0, edgecolor="white", facecolor="white", handlelength=2.8,
                  labelcolor=INK, borderaxespad=0.1, borderpad=0.2)
    a.set_ylim(top=a.get_ylim()[1] * 6)
    b.set_ylim(top=b.get_ylim()[1] * 20)
    a.set_ylabel("RMS coordinate response")
    open_axes(*axes)
    fig.supxlabel("Third wedge angle (\u00b0)", fontsize=8.5, y=0.015)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.92, bottom=0.175, wspace=0.26)
    save(fig, "fig08_conditioning.png")


def figure9():
    import model24
    import sensitivity as s
    low = s.to24(s.chart18())[0]
    high = low.copy()
    low[0], high[0] = 0.1, 5.1
    f = lambda v, t: model24.forward_batch((v * s.TO_MODEL)[None, :], times=np.asarray(t, float) / 20)[:, 0].reshape(-1, 2)[:, 0] / LONG
    fig, axes = plt.subplots(2, 1, figsize=(5.56, 3.45), gridspec_kw=dict(hspace=0.52))
    for ax, (t0, t1), title, letter in ((axes[0], (0, 3), "One reading per exposure", "(a)"), (axes[1], (0.95, 1.15), "An additional reading at 1.05", "(b)")):
        t = np.linspace(t0, t1, 4001)
        ax.plot(t, f(high, t), color=ORANGE, lw=0.9, label="5.1 turns", zorder=2)
        ax.plot(t, f(low, t), color=TEAL, lw=1.5, label="0.1 turns", zorder=3)
        ax.set_title(letter + "   " + title, loc="left", fontsize=8.8, fontweight="bold")
        ax.set_ylabel("Screen $x$")
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    a, b = axes
    ticks = np.arange(4)
    a.axvspan(0.95, 1.15, color="#E3ECF0", zorder=0, lw=0)
    for k in ticks:
        a.axvline(k, color=RULE, lw=0.6, ls="--", zorder=1)
    a.scatter(ticks, f(low, ticks), s=20, c=INK, edgecolors="white", linewidths=0.6, zorder=5, label="Shared spots", clip_on=False)
    a.set_xlim(-0.02, 3.02)
    a.set_xticks(np.arange(0, 3.1, 0.5))
    a.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=7.6, frameon=False, labelcolor=INK, columnspacing=1.4, handlelength=1.8,
             handletextpad=0.5, borderaxespad=0.0)
    b.axvline(1, color=RULE, lw=0.6, ls="--", zorder=1)
    b.scatter([1], f(low, [1]), s=20, c=INK, edgecolors="white", linewidths=0.6, zorder=5)
    y1, y2 = f(low, [1.05])[0], f(high, [1.05])[0]
    b.scatter([1.05], [y1], s=18, c=TEAL, marker="s", linewidths=0, zorder=5)
    b.scatter([1.05], [y2], s=18, c=ORANGE, marker="s", linewidths=0, zorder=5)
    b.annotate("", xy=(1.05, y1 - 0.35), xytext=(1.05, y2 + 0.35), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.9))
    b.text(1.054, 0.5 * (y1 + y2), "%.3f" % abs(y1 - y2), fontsize=8.2, fontweight="bold", va="center")
    b.text(1.05, y1 + 0.7, "%.3f" % y1, color=TEAL, fontsize=7.8, ha="center", va="bottom")
    b.text(1.044, y2 - 0.4, "%.3f" % y2, color=ORANGE, fontsize=7.8, ha="right", va="center")
    b.set_xlim(0.95, 1.15)
    b.set_xticks([0.95, 1.0, 1.05, 1.1, 1.15])
    b.set_xlabel("Time (exposures)")
    b.set_ylim(1.0, 15.5)
    open_axes(a, b)
    fig.subplots_adjust(left=0.085, right=0.972, top=0.92, bottom=0.115)
    save(fig, "fig09_alias.png")


ALL = {"2": figure2, "4": figure4, "5": figure5, "6": figure6, "7": figure7, "8": figure8, "9": figure9,
       "p7": lambda: plate(7), "p8": lambda: plate(8), "p9": lambda: plate(9), "p10": lambda: plate(10)}

if __name__ == "__main__":
    np.seterr(all="ignore")
    for name in sys.argv[1:] or list(ALL):
        ALL[name]()
