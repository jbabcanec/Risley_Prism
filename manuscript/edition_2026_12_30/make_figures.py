"""Figures of the December 30 edition, as vector PDF in figures/.

    python -B make_figures.py            all figures
    python -B make_figures.py 2 5        only figures 2 and 5
    python -B make_figures.py --png DIR  also a PNG of each figure for inspection

Every number comes from the JSON files of research/full24/optics_paper_2026_12_30. Figure 1 traces its own ray.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, FancyArrowPatch, Polygon

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "research" / "full24" / "optics_paper_2026_12_30"
sys.path.insert(0, str(DATA))
import trace  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, HAIR = "#191919", "#666666", "#e4e4e4"
GLASS = "#e3eefb"
FULL, COLUMN = 7.0, 3.375                                  # widths in the paper, in inches
PNG = None

plt.rcParams.update({
    "font.family": "Arial", "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.edgecolor": SOFT, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "text.color": INK, "xtick.color": SOFT, "ytick.color": SOFT, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "grid.color": HAIR, "grid.linewidth": 0.5, "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.facecolor": "white"})


def load(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def save(fig, name):
    fig.savefig(HERE / "figures" / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": "make_figures.py"})
    if PNG:
        fig.savefig(Path(PNG) / f"{name}.png", dpi=220)
    plt.close(fig)
    print("figures/%s.pdf" % name)


def letter(ax, text, x=0.0, y=1.02):
    ax.text(x, y, f"({text})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left", fontsize=8)


def fig1():
    """Meridional section of the scanner with a traced ray, and the slopes of one prism as vectors."""
    a, b, n = [-0.12, 0.10, -0.06], [0.20, -0.15, 0.08], [1.50, 1.52, 1.50]
    g, d, slope, offset = 5 / 3, 20 / 3, 0.030, -2 / 3
    x = np.zeros(24)
    x[3:9:2], x[9:15:2], x[15:18], x[18:24] = a, b, n, [d, g, slope, 0, offset, 0]
    faces = []
    X, _ = trace.spots(x, [0.0], faces=faces)
    vertices = [0, 1, 1 + g, 2 + g, 2 + 2 * g, 3 + 2 * g]
    slopes = [v for pair in zip(a, b) for v in pair]
    points = [(-trace.L0, offset)] + [(c + s * f[1][0, 0].real, f[1][0, 0].real) for c, s, f in zip(vertices, slopes, faces)] + [(vertices[-1] + d, X[0, 0].real)]
    print("   screen intercept of the drawn ray %.3f thicknesses" % X[0, 0].real)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 1.60), gridspec_kw={"width_ratios": [4.1, 1], "wspace": 0.02})
    ax.set_anchor("S")
    bx.set_anchor("S")
    half = 1.35
    screen = vertices[-1] + d
    for j in range(3):
        ca, cb = vertices[2 * j], vertices[2 * j + 1]
        ax.add_patch(Polygon([(ca - a[j] * half, -half), (ca + a[j] * half, half), (cb + b[j] * half, half), (cb - b[j] * half, -half)], closed=True, facecolor=GLASS, edgecolor=INK, lw=0.8))
        mid = (ca + cb) / 2
        ax.text(mid, half + 0.13, f"prism {j + 1}", ha="center", va="bottom")
        ax.text(mid, 0.78, rf"$n_{j + 1}$", ha="center", va="center", fontsize=9)
        ax.text(ca - a[j] * half - 0.08, -half + 0.12, rf"$a_{j + 1}$", ha="right", va="bottom", fontsize=9)
        ax.text(cb - b[j] * half + 0.10, -half + 0.12, rf"$b_{j + 1}$", ha="left", va="bottom", fontsize=9)
        ax.add_patch(FancyArrowPatch((cb + b[j] * half + 0.10, 0.86), (cb + b[j] * half + 0.10, 0.22), connectionstyle="arc3,rad=-0.6", arrowstyle="-|>", mutation_scale=6, lw=0.8, color=SOFT))
        ax.text(cb + b[j] * half + 0.36, 0.60, rf"$N_{j + 1}$", ha="left", va="center", fontsize=9)
    ax.plot([-trace.L0 - 0.35, screen + 0.35], [0, 0], color=SOFT, lw=0.6, ls=(0, (6, 3)))
    ax.text(screen - 1.0, -0.1, "rotation axis", color=SOFT, ha="right", va="top")
    ax.plot([-trace.L0] * 2, [-half, half], color=SOFT, lw=0.6)
    ax.plot([screen] * 2, [-half, half], color=INK, lw=2)
    ax.text(screen, half + 0.13, "screen", ha="center", va="bottom")
    ax.text(-trace.L0, half + 0.13, "reference\nplane", ha="center", va="bottom", linespacing=1.0)
    ax.plot(*zip(*points), color=ORANGE, lw=1.6, solid_joinstyle="round")
    ax.plot(*points[-1], "o", color=ORANGE, ms=4.5, mec="white", mew=0.6)
    ax.annotate("", xy=(-trace.L0 - 0.14, offset), xytext=(-trace.L0 - 0.14, 0), arrowprops=dict(arrowstyle="<->", lw=0.6, color=INK, shrinkA=0, shrinkB=0, mutation_scale=6))
    ax.text(-trace.L0 - 0.24, offset / 2, r"$p_0$", ha="right", va="center", fontsize=9)
    ax.text(-1.0, offset + 0.08, r"$s_0$", ha="center", va="bottom", fontsize=9)
    ax.text(screen + 0.16, points[-1][1], r"$F(t)$", ha="left", va="center", fontsize=9)
    marks = [-trace.L0] + vertices + [screen]
    base = -half - 0.40
    for u, v, name in zip(marks[:-1], marks[1:], [r"$L_0$", "1", r"$g$", "1", r"$g$", "1", r"$d$"]):
        ax.annotate("", xy=(u, base), xytext=(v, base), arrowprops=dict(arrowstyle="<->", lw=0.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=6))
        ax.text((u + v) / 2, base - 0.1, name, ha="center", va="top", fontsize=9)
    for m in marks:
        ax.plot([m, m], [base - 0.07, -half - 0.12], color=SOFT, lw=0.4)
    ax.set_xlim(-trace.L0 - 1.0, screen + 0.95)
    ax.set_ylim(base - 0.48, half + 0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.0, 0.985, "(a)", fontweight="bold", va="top", fontsize=8)

    p, q = np.array([-0.050, 0.075]), np.array([0.115, 0.055])
    lim = 0.165
    bx.axhline(0, color=SOFT, lw=0.5)
    bx.plot([0, 0], [-0.082, lim], color=SOFT, lw=0.5)
    for start, end, color, width in (((0, 0), p, BLUE, 1.4), ((0, 0), q, BLUE, 1.4), (p, q, ORANGE, 1.8)):
        bx.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=8, lw=width, color=color, shrinkA=0, shrinkB=0))
    bx.text(p[0] - 0.008, p[1] - 0.004, r"$a_j$", ha="right", va="center", fontsize=9)
    bx.text(q[0] + 0.004, q[1] - 0.012, r"$b_j$", ha="left", va="top", fontsize=9)
    bx.text(0.045, 0.081, r"$w_j=b_j-a_j$", ha="center", va="bottom", fontsize=9, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    bx.add_patch(Arc((0, 0), 0.18, 0.18, theta1=215, theta2=325, color=SOFT, lw=0.8))
    angle = np.radians(325)
    tip = 0.09 * np.array([np.cos(angle), np.sin(angle)])
    along = np.array([-np.sin(angle), np.cos(angle)])
    bx.add_patch(FancyArrowPatch(tip - 0.004 * along, tip + 0.010 * along, arrowstyle="-|>", mutation_scale=7, lw=0.6, color=SOFT, shrinkA=0, shrinkB=0))
    bx.text(0.0, -0.098, r"$2\pi N_jt$", ha="center", va="top", fontsize=9)
    bx.text(lim, -0.006, "$x$ slope", ha="right", va="top", fontsize=7, color=SOFT)
    bx.text(0.006, lim + 0.005, "$y$ slope", ha="left", va="top", fontsize=7, color=SOFT)
    bx.set_xlim(-lim + 0.02, lim)
    bx.set_ylim(-0.135, lim + 0.01)
    bx.set_aspect("equal")
    bx.axis("off")
    fig.text(0.805, 0.985, "(b)", fontweight="bold", va="top", fontsize=8)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.99, bottom=0.0)
    save(fig, "fig1")


def fig2():
    """The reference scan and its spectrum."""
    d = load("lines.json")
    scan = np.array(d["scan"]).reshape(-1, 2)
    level = np.sqrt(2) * d["eps"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.65), gridspec_kw={"width_ratios": [1, 1.95], "wspace": 0.2})
    t = np.arange(0, 199.001, 0.05)
    X, Y = trace.spots(trace.REFERENCE, t)
    ax.plot(X[:, 0], Y[:, 0], color="#bcd6f4", lw=0.45)
    ax.plot(*scan.T, "o", ms=2.1, color=BLUE, mew=0)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (thicknesses)")
    ax.set_ylabel("$y$ (thicknesses)", labelpad=1)
    ax.set_xticks([-10, 0, 10])
    ax.set_yticks([-10, 0, 10])
    ax.grid(True)
    letter(ax, "a")

    rows = [r for r in d["rows"] if r["amplitude"] > level]
    bx.semilogy(d["frequency"], d["spectrum"], color=BLUE, lw=0.8)
    first = [r for r in rows if sum(abs(k) for k in r["line"]) <= 1 and sum(r["line"]) >= 0]
    small = [r for r in rows if r not in first]
    bx.plot([r["frequency"] for r in first], [r["amplitude"] for r in first], "o", color=ORANGE, ms=5.2, mec="white", mew=0.6)
    bx.plot([r["frequency"] for r in small], [r["formula"] for r in small], "D", color=AQUA, ms=4, mec="white", mew=0.5)
    bx.axhline(level, color=SOFT, lw=1.0, ls=(0, (4, 2.5)))
    bx.text(-0.495, level * 1.12, "largest effect of\nthe position errors", ha="left", va="bottom", color=INK, fontsize=6.8, linespacing=1.05)
    names = {(1, 0, 0): "$N_1$", (0, 1, 0): "$N_2$", (0, 0, 1): "$N_3$", (0, 0, 0): "0"}
    for r in first:
        k = tuple(r["line"])
        bx.text(r["frequency"] + (0.0 if k != (0, 0, 1) else 0.0), r["amplitude"] * 1.45, names[k], ha="center", va="bottom", fontsize=7.8)
    call = {(-1, 2, 0): ("$2N_2-N_1$", -0.29, 0.22), (2, -1, 0): ("$2N_1-N_2$", 0.30, 0.075), (-1, 1, 0): ("$N_2-N_1$", -0.36, 0.045), (1, -1, 1): ("$N_1-N_2+N_3$", 0.31, 0.24)}
    for r in small:
        k = tuple(r["line"])
        if k in call:
            name, x, y = call[k]
            bx.annotate(name, xy=(r["frequency"], r["formula"] * 1.12), xytext=(x, y), fontsize=7, ha="center", va="bottom",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=SOFT, shrinkA=0, shrinkB=2))
    bx.set_xlim(-0.5, 0.5)
    bx.set_ylim(4e-5, 25)
    bx.set_xlabel("rate (turns per exposure)")
    bx.set_ylabel("amplitude (thicknesses)", labelpad=1)
    bx.grid(True, axis="y")
    bx.legend([Line2D([], [], color=BLUE, lw=1), Line2D([], [], marker="o", ls="", color=ORANGE, ms=5), Line2D([], [], marker="D", ls="", color=AQUA, ms=4)],
              ["spectrum of the scan", "center and circles", "smaller lines, Eq. (7)"], loc="upper left", bbox_to_anchor=(0.0, 1.11), ncol=3, columnspacing=1.2, handletextpad=0.5, borderpad=0)
    letter(bx, "b", x=-0.105)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.905, bottom=0.135)
    save(fig, "fig2")


def fig3():
    """Two scanners with the same twelve positions."""
    d = load("shared_positions.json")
    t, gap = np.array(d["t"]), np.array(d["distance"])
    P = np.array(d["path1"])
    stop = 17.0
    keep = t <= stop
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.3), gridspec_kw={"width_ratios": [1, 2.2], "wspace": 0.2})
    ax.plot(P[0, keep], P[1, keep], color=BLUE, lw=0.9)
    whole = np.isclose(t, np.round(t)) & keep
    shared = whole & (t < 11.5)
    ax.plot(P[0, shared], P[1, shared], "o", color=ORANGE, ms=5, mec="white", mew=0.6)
    ax.plot(P[0, whole & ~shared], P[1, whole & ~shared], "s", color=AQUA, ms=4.4, mec="white", mew=0.6)
    for k in (0, 11, 12, 17):
        i = np.argmin(abs(t - k))
        dx, dy = {0: (6, 0), 11: (6, 2), 12: (7, -1), 17: (0, 8)}[k]
        ax.annotate(str(k), xy=(P[0, i], P[1, i]), xytext=(dx, dy), textcoords="offset points", ha="center", va="center", fontsize=6.8)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (thicknesses)")
    ax.set_ylabel("$y$ (thicknesses)", labelpad=1)
    ax.set_xticks([-10, 0, 10])
    ax.set_yticks([-10, 0, 10])
    ax.set_xlim(-14, 15)
    ax.grid(True)
    letter(ax, "a")
    floor = 1e-7
    bx.semilogy(t[keep], np.maximum(gap[keep], floor), color=BLUE, lw=1.1)
    bx.plot(t[shared], np.full(shared.sum(), floor), "o", color=ORANGE, ms=5, mec="white", mew=0.6, clip_on=False, zorder=5)
    bx.plot(t[whole & ~shared], gap[whole & ~shared], "s", color=AQUA, ms=4.6, mec="white", mew=0.6, zorder=5)
    bx.set_ylim(floor, 0.08)
    bx.set_xlim(-0.4, stop + 0.4)
    bx.set_xticks(range(0, 18, 1))
    bx.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
    bx.set_ylim(floor, 0.1)
    bx.set_yticklabels(["0", "$10^{-5}$", "$10^{-3}$", "$10^{-1}$"])
    bx.set_xlabel("time (exposures)")
    bx.set_ylabel("distance between spots", labelpad=1)
    bx.grid(True, axis="y")
    bx.legend([Line2D([], [], marker="o", ls="", color=ORANGE, ms=5), Line2D([], [], marker="s", ls="", color=AQUA, ms=4.6)],
              ["the same position in both scanners", "different positions"], loc="upper left", bbox_to_anchor=(0.02, 1.0), handletextpad=0.4)
    letter(bx, "b", x=-0.105)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.915, bottom=0.155)
    save(fig, "fig3")


def fig4():
    """Blind test: what the accepted fits recover."""
    d = load("blind_errors.json")
    f = {k: np.array(v) for k, v in d["fits"].items()}
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.4), gridspec_kw={"width_ratios": [1, 1, 1.35], "wspace": 0.33})
    for ax, true, fit, lim, ticks, name in ((axes[0], "bend_true", "bend_fit", (0, 0.33), [0, 0.1, 0.2, 0.3], r"deviation $|\delta_j|$ (rad)"),
                                           (axes[1], "index_true", "index_fit", (1.445, 1.555), [1.45, 1.50, 1.55], r"index $n_j$")):
        ax.plot(lim, lim, color=SOFT, lw=0.8, ls=(0, (4, 2.5)))
        ax.plot(f[true], f[fit], "o", ms=2.5, color=BLUE, mew=0, alpha=0.55)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_aspect("equal")
        ax.grid(True)
        ax.set_xlabel("true " + name)
        ax.set_ylabel("fitted " + name.replace(" (rad)", ""), labelpad=2)
    ax = axes[2]
    n0, n1, w0, w1, q0, q1 = (f[k] for k in ("index_true", "index_fit", "wedge_true", "wedge_fit", "bend_true", "bend_fit"))
    errors = load("blind_errors.json")["relative"]
    for key, color, style, name, (tx, ty, ha) in (("bend", BLUE, "-", "deviation $\\delta_j$", (3.2e-5, 0.62, "left")), ("wedge", ORANGE, (0, (5, 1.6)), "wedge $w_j$", (5.4e-2, 0.60, "left"))):
        v = np.sort(errors[key])
        ax.semilogx(v, np.arange(1, len(v) + 1) / len(v), color=color, lw=1.6, ls=style)
        ax.text(tx, ty, name, ha=ha, va="center", fontsize=7.5)
    ax.set_xlim(1e-5, 1)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xticks([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1])
    ax.grid(True)
    ax.set_xlabel("relative error of the fitted vector")
    ax.set_ylabel("share of the prisms", labelpad=2)
    for ax, k in zip(axes, "abc"):
        letter(ax, k, x=-0.02)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.93, bottom=0.15)
    save(fig, "fig4")


def fig5():
    """The four measured scans of the Thorlabs bench with the curves of one model."""
    import thorlabs
    u, order = thorlabs.stored()
    unit = thorlabs.THICK / thorlabs.RADIUS
    fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.98), sharey=True, gridspec_kw={"wspace": 0.06})
    s = 2 * np.pi * np.arange(8001) / 8000
    result = load("thorlabs.json")[f"catalogue_{order}"]
    for ax, (name, ratio, points), k in zip(axes, thorlabs.scans(), "abcd"):
        X, Y = thorlabs.curve(u, s, (1, ratio) if order == 0 else (ratio, 1))
        ax.plot(X[:, 0] * unit, Y[:, 0] * unit, color=ORANGE, lw=0.7, zorder=2)
        ax.plot(*(points.T * unit), "o", ms=1.7 if len(points) > 300 else 2.4, color=BLUE, mew=0, zorder=3)
        ax.set_xlim(-1.12, 1.12)
        ax.set_ylim(-1.12, 1.12)
        ax.set_aspect("equal")
        ax.set_xticks([-1, 0, 1])
        ax.set_yticks([-1, 0, 1])
        ax.grid(True)
        ax.text(0.0, 1.03, f"({k})", transform=ax.transAxes, fontweight="bold", va="bottom", fontsize=8)
        ax.text(1.0, 1.03, "$N_2/N_1=%s$" % str(ratio).replace("-", "-"), transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5)
        ax.set_xlabel("$x$ (scan radii)", labelpad=1)
        print("   ", name, "RMS %.2f percent" % result[name]["rms"])
    axes[0].set_ylabel("$y$ (scan radii)", labelpad=0)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.91, bottom=0.16)
    save(fig, "fig5")


def fig6():
    """Error amplification of the three indices against the tilt of the beam."""
    d = load("tilt.json")
    fig, axes = plt.subplots(2, 1, figsize=(COLUMN, 3.9), sharex=True, gridspec_kw={"hspace": 0.13, "height_ratios": [1.25, 1]})
    series = (("1 at the first vertex", BLUE, "o", "1"), ("2 at the first vertex", ORANGE, "s", "2"), ("4 at the first vertex", AQUA, "D", "4"))
    ax = axes[0]
    for key, color, mark, name in series:
        r = np.array(d[key], float)
        use = r[:, 0] >= 0.99
        ax.semilogy(r[use, 0], r[use, 5], color=color, lw=0.9, ls=(0, (4, 2)))
        ax.semilogy(r[:, 0], r[:, 1], color=color, lw=1.4, marker=mark, ms=4.6, mec="white", mew=0.5)
    ax.set_ylim(40, 4000)
    ax.set_yticks([100, 300, 1000, 3000])
    ax.set_yticklabels(["100", "300", "1000", "3000"])
    ax.set_ylabel("amplification, index $n_1$", labelpad=2)
    handles = [Line2D([], [], color=c, lw=1.4, marker=m, ms=4.6, mec="white", mew=0.5) for _, c, m, _ in series] + [Line2D([], [], color=SOFT, lw=0.9, ls=(0, (4, 2)))]
    ax.legend(handles, ["beam 1 from the axis", "2 from the axis", "4 from the axis", "Eq. (12)"], loc="upper right", ncol=2, columnspacing=1.0, handletextpad=0.5, labelspacing=0.3, borderpad=0.1)
    bx = axes[1]
    for key, color, mark, name in (series[0], series[2]):
        r = np.array(d[key], float)
        for col, style in ((2, "-"), (3, (0, (1.2, 1.2)))):
            bx.semilogy(r[:, 0], r[:, col], color=color, lw=1.4, ls=style, marker=mark, ms=3.8, mec="white", mew=0.4)
    bx.set_ylim(20, 700)
    bx.set_yticks([30, 100, 300])
    bx.set_yticklabels(["30", "100", "300"])
    bx.set_xlim(-0.3, 12.3)
    bx.set_ylabel("amplification, $n_2$ and $n_3$", labelpad=2)
    bx.set_xlabel("tilt of the incident beam (degrees)")
    bx.legend([Line2D([], [], color=INK, lw=1.4), Line2D([], [], color=INK, lw=1.4, ls=(0, (1.2, 1.2)))], ["$n_2$", "$n_3$"], loc="upper right", ncol=2, borderpad=0.1)
    for a, k in zip(axes, "ab"):
        a.grid(True, axis="y")
        a.text(-0.155, 1.0, f"({k})", transform=a.transAxes, fontweight="bold", va="top", fontsize=8)
    fig.subplots_adjust(left=0.135, right=0.99, top=0.985, bottom=0.095)
    save(fig, "fig6")


def fig7():
    """Pointing error over all rotor angles against the coverage of the scan."""
    d = load("prediction.json")
    r = np.array(d["rows"])
    grid, turns = r[:, 1], r[:, 7]
    fig, ax = plt.subplots(figsize=(COLUMN, 2.35))
    ax.axhline(1 / 300, color=SOFT, lw=1.0, ls=(0, (4, 2.5)))
    ax.text(22, 1 / 300 * 1.12, "tolerance of the fit, 1/300", ha="right", va="bottom", fontsize=6.8)
    good = grid <= 1 / 300
    ax.loglog(turns[good], grid[good], "o", color=BLUE, ms=4, mec="white", mew=0.4)
    ax.loglog(turns[~good], grid[~good], "s", color=ORANGE, ms=4.4, mec="white", mew=0.4)
    ax.set_xlabel("turns of the slowest prism or pair during the scan")
    ax.set_ylabel("largest pointing error (thicknesses)", labelpad=2)
    ax.set_xlim(0.025, 25)
    ax.set_ylim(2e-4, 0.5)
    ax.set_xticks([0.03, 0.1, 0.3, 1, 3, 10])
    ax.set_xticklabels(["0.03", "0.1", "0.3", "1", "3", "10"])
    ax.grid(True)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.98, bottom=0.165)
    save(fig, "fig7")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--png" in args:
        k = args.index("--png")
        PNG = args[k + 1]
        del args[k:k + 2]
    for k in args or "1234567":
        globals()["fig" + k]()
