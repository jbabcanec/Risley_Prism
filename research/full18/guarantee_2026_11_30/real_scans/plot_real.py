"""Figure for the measured scans: the spots, the curve of the setting found, and the error per spot.

Reads real_results.json (written by run_real.py). Colours: slots 1 and 2 of the validated default
palette of the charting guidance (blue for measured spots, orange for the setting found).

    python -B plot_real.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import certified                                                  # noqa: E402
import chart                                                      # noqa: E402
import solve_scan                                                 # noqa: E402

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE = "#2a78d6", "#eb6834"
TITLES = {"limacon_1_2": "Limaçon (speeds 1 and 2)", "trifolium_1_m2": "Trifolium (speeds 1 and -2)",
          "rose_1_m10": "Rose (speeds 1 and -10)", "rose_1_10": "Rose (speeds 1 and 10)"}


def main():
    results = json.loads((HERE / "real_results.json").read_text(encoding="utf-8"))
    names = [n for n in TITLES if n in results and results[n].get("chart")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, len(names), figsize=(4.3 * len(names), 7.3), facecolor=SURFACE,
                             gridspec_kw=dict(height_ratios=[2.15, 1.2]))
    axes = np.asarray(axes).reshape(2, len(names))
    for col, name in enumerate(names):
        entry = results[name]
        times, spots, _ = solve_scan.load_scan(HERE / f"thorlabs_fig10_{name}.csv", dt=entry["dt"],
                                               rows="0:%d" % (entry["rows"][1] + 1), skip=entry["rows"][0])
        clock = certified.Clock(times)
        x = np.array(entry["chart"])
        dense = chart.trace(x, np.linspace(-1, 1, 6000))
        err = 1000 * np.max(abs(chart.trace(x, clock.tau) - spots), axis=1)
        top, low = axes[0, col], axes[1, col]
        for ax in (top, low):
            ax.set_facecolor(SURFACE)
            ax.grid(True, color=GRID, linewidth=1)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        many = len(times) > 300
        top.plot(dense[:, 0], dense[:, 1], color=ORANGE, linewidth=1.2 if many else 2, solid_capstyle="round", zorder=2)
        top.plot(spots[:, 0], spots[:, 1], linestyle="none", marker="o", markersize=3.0 if many else 5.6,
                 markerfacecolor=BLUE, markeredgecolor=SURFACE, markeredgewidth=0.5 if many else 1.0, zorder=3)
        top.set_aspect("equal")
        top.set_xlim(-3.6, 3.6)
        top.set_ylim(-3.6, 3.6)
        top.set_xlabel("x (mm)")
        if col == 0:
            top.set_ylabel("y (mm)")
        top.set_title("%s\n%d spots" % (TITLES[name], len(times)), fontsize=11, color=INK, loc="left")
        low.vlines(np.arange(len(err)), 0, err, color=INK2, linewidth=0.6 if many else 1.2)
        hi, lo = 1000 * entry["hi_mm"], 1000 * entry["lo_mm"]
        low.axhline(hi, color=INK, linewidth=1)
        low.set_ylim(0, hi * 1.32)
        low.set_xlim(-2, len(err) + 1)
        low.text(0.02, 0.97, "worst spot %.1f µm; proved: no setting below %.1f µm" % (hi, lo), transform=low.transAxes,
                 va="top", ha="left", fontsize=9, color=INK)
        low.set_xlabel("spot number")
        if col == 0:
            low.set_ylabel("largest coordinate error (µm)")
    handles = [plt.Line2D([], [], linestyle="none", marker="o", markersize=6, markerfacecolor=BLUE, markeredgecolor=SURFACE,
                          label="measured spot (beam profiler, from the note)"),
               plt.Line2D([], [], color=ORANGE, linewidth=2, label="path of the setting the solver found")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.2)
    fig.savefig(HERE / "real_scans_fit.png", dpi=110, facecolor=SURFACE)
    print("wrote real_scans_fit.png for", names)


if __name__ == "__main__":
    main()
