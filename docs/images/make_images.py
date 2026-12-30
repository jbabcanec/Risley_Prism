"""Draw the pictures of the README and of docs/method.md, once for light and once for dark pages.

Run from the root: python -B docs/images/make_images.py   (needs matplotlib)
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
SOLVER = HERE.parents[1] / "research/full18/solver24_2026_12_30"
sys.path.insert(0, str(SOLVER))
from risley.model import spots                            # noqa: E402

SETUP = np.array(list(json.loads((SOLVER / "examples" / "truth.json").read_text(encoding="utf-8"))["exact.csv and noisy.csv"].values()))
THEMES = {
    "light": dict(page="#ffffff", ink="#1f2d3d", soft="#5b6b7b", grid="#e4eaef", glass="#d6ece9", edge="#1f8a80", beam="#c8472b", dots="#1f2d3d", map=("#9fc9d8", "#1c5d85")),
    "dark": dict(page="#0d1117", ink="#e6edf3", soft="#9aa7b4", grid="#222b35", glass="#143c3a", edge="#4fc3b5", beam="#ff8a65", dots="#ffffff", map=("#1f4e63", "#6cc4e8")),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def side_view(ax, c):
    """Three wedges in a plane that contains the axis, with one traced ray."""
    into, out, glass, gap, screen = (-0.20, 0.17, -0.10), (0.28, -0.24, 0.11), 1.5, 1.7, 6.2
    x, z, angle = -0.55, -1.9, 0.04
    path = [(z, x)]
    q, Z, vertex, tall = np.sin(angle), np.cos(angle), 0.0, 1.25
    for j in range(3):
        corners = [(vertex + s * y, y) for s, y in ((into[j], -tall), (into[j], tall))] + [(vertex + 1 + s * y, y) for s, y in ((out[j], tall), (out[j], -tall))]
        ax.add_patch(Polygon(corners, closed=True, facecolor=c["glass"], edgecolor=c["edge"], lw=1.4, joinstyle="round", zorder=2))
        ax.text(vertex + 0.5, tall + 0.22, "prism %d" % (j + 1), color=c["soft"], ha="center", va="bottom", fontsize=9.5)
        for slope, plane, change in ((into[j], vertex, glass ** 2 - 1), (out[j], vertex + 1, 1 - glass ** 2)):
            r = q / Z
            step = (plane - z + slope * x) / (1 - slope * r)
            x, z = x + step * r, z + step
            path.append((z, x))
            P = Z - slope * q
            kick = change / (P + np.sqrt(P * P + (1 + slope ** 2) * change))
            q, Z = q - kick * slope, Z + kick
        vertex += 1 + (gap if j < 2 else screen)
    path.append((vertex, x + (vertex - z) * q / Z))
    ax.plot([-2.1, vertex + 0.25], [0, 0], color=c["soft"], lw=0.8, ls=(0, (5, 4)), zorder=1)
    ax.plot(*np.array(path).T, color=c["beam"], lw=2.0, zorder=3, solid_joinstyle="round")
    ax.plot(*path[-1], "o", color=c["beam"], ms=6, zorder=4)
    ax.plot([vertex, vertex], [-1.75, 2.1], color=c["ink"], lw=2.4, zorder=2, solid_capstyle="round")
    ax.text(vertex, -1.9, "screen", color=c["soft"], ha="center", va="top", fontsize=9.5)
    ax.text(-1.95, -0.83, "laser", color=c["soft"], ha="left", va="center", fontsize=9.5)
    # a turning arrow on the first axis
    turn = np.linspace(-0.9, 0.9, 40) * np.pi / 2
    for j in range(3):
        cx = 0.5 + j * (1 + gap)
        ax.annotate("", xy=(cx + 0.30 * np.sin(turn[-1]), -1.72 - 0.10 * np.cos(turn[-1])), xytext=(cx + 0.30 * np.sin(turn[0]), -1.72 - 0.10 * np.cos(turn[0])),
                    arrowprops=dict(arrowstyle="->", color=c["soft"], lw=1.1, connectionstyle="arc3,rad=0.55" if j != 1 else "arc3,rad=-0.55"))
    ax.set(xlim=(-2.2, vertex + 0.6), ylim=(-2.3, 2.3), aspect="equal")
    ax.axis("off")


def pattern(ax, c):
    t = np.linspace(0, 200, 24001)
    path = spots(SETUP, t)
    shade = matplotlib.colors.LinearSegmentedColormap.from_list("t", c["map"])
    ax.add_collection(LineCollection(np.stack([path[:-1], path[1:]], axis=1), colors=shade(t[:-1] / 200), lw=0.7, zorder=2, alpha=0.9))
    ax.plot(*spots(SETUP, np.arange(200)).T, "o", color=c["dots"], ms=2.3, zorder=3, mew=0)
    ax.set_aspect("equal")
    m = path.mean(axis=0)
    r = 1.06 * np.max(np.linalg.norm(path - m, axis=1))
    ax.set(xlim=(m[0] - r, m[0] + r), ylim=(m[1] - r, m[1] + r))
    ax.axis("off")


def overview(name, c):
    fig = plt.figure(figsize=(12, 4.3), facecolor=c["page"])
    a = fig.add_axes([0.01, 0.11, 0.61, 0.87])
    b = fig.add_axes([0.65, 0.115, 0.335, 0.87])
    side_view(a, c)
    pattern(b, c)
    fig.text(0.315, 0.04, "Three spinning wedges bend a laser onto a screen", ha="center", color=c["ink"], fontsize=11.5)
    fig.text(0.8175, 0.04, "200 spots of the pattern they draw", ha="center", color=c["ink"], fontsize=11.5)
    fig.savefig(HERE / f"overview-{name}.png", dpi=150, facecolor=c["page"])
    plt.close(fig)


def layers(name, c):
    """Lines of the example scan over the full turn of all three prisms, by size."""
    size = 16
    angle = np.arange(size) / size
    a, b, d = np.meshgrid(angle, angle, angle, indexing="ij")
    from risley.model import trace
    batch = np.repeat(SETUP[None, :], size ** 3, axis=0)
    for j, turn in enumerate((a, b, d)):
        e = np.exp(2j * np.pi * turn.ravel())
        for base in (3 + 2 * j, 9 + 2 * j):
            s = (SETUP[base] + 1j * SETUP[base + 1]) * e
            batch[:, base], batch[:, base + 1] = s.real, s.imag
    p = trace(batch, [0])[0]
    line = abs(np.fft.fftn((p[0] + 1j * p[1]).reshape(size, size, size))) / size ** 3
    lines = {tuple(k if k < size // 2 else k - size for k in m): line[m] for m in np.ndindex(line.shape)}
    center = lines.pop((0, 0, 0))
    ranked = sorted(lines.items(), key=lambda kv: -kv[1])[:40]
    fig = plt.figure(figsize=(12, 4.1), facecolor=c["page"])
    ax = fig.add_axes([0.075, 0.17, 0.91, 0.73], facecolor=c["page"])
    x = np.arange(1, len(ranked) + 1)
    v = np.array([s for _, s in ranked])
    ax.vlines(x, 1e-4, v, color=[c["beam"]] * 3 + [c["edge"]] * (len(v) - 3), lw=6)
    ax.set_yscale("log")
    ax.set(ylim=(3e-4, 14), xlim=(0.3, len(v) + 0.7))
    ax.axhline(1.65e-3, color=c["soft"], lw=1, ls=(0, (5, 4)))
    ax.text(len(v) + 0.6, 1.85e-3, "size of the errors in examples/noisy.csv", color=c["soft"], ha="right", va="bottom", fontsize=9.5)
    ax.text(3.8, 4.6, "three circles: speeds, bends and center, 11 numbers", color=c["beam"], va="center", fontsize=11)
    ax.text(22.5, 0.05, "small lines: how each wedge is shared by its faces,\nscreen distance, gap and beam position, 10 numbers", color=c["edge"], va="center", fontsize=11)
    ax.set_xlabel("lines of the pattern, largest first", color=c["ink"])
    ax.set_ylabel("size in prism thicknesses", color=c["ink"])
    ax.tick_params(colors=c["soft"])
    ax.grid(axis="y", color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(c["soft"])
    fig.savefig(HERE / f"layers-{name}.png", dpi=150, facecolor=c["page"])
    plt.close(fig)
    return center, ranked


if __name__ == "__main__":
    for theme, colors in THEMES.items():
        overview(theme, colors)
        center, ranked = layers(theme, colors)
    print("center %.3f" % center)
    print("  ".join("%s %.4g" % kv for kv in ranked[:26]))
