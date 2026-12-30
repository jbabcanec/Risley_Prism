"""Figure 1 of the December 29 edition: three general wedges in a meridional section.

Run from this folder: python -B make_fig01.py
The ray is traced with the independent six-surface code of the audit folder, so the
drawing shows a real path. Every prism has both faces tilted.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research" / "full18" / "audit_2026_12_29"))
from wedge import spot_wedges  # noqa: E402

plt.rcParams.update({"font.family": "Times New Roman", "mathtext.fontset": "stix", "font.size": 9})
INK, GLASS, EDGE, BEAM, SLATE = "#173854", "#DDF0ED", "#00796D", "#BF4921", "#506B80"

H, L0, G, D = 3.0, 6.0, 5.0, 20.0
SA = [-0.12, 0.10, -0.06]          # entrance slopes in the drawing plane
SB = [0.20, -0.15, 0.08]           # exit slopes
N = [1.50, 1.52, 1.50]
B, S0 = -2.0, 0.030

W = [0.0] * 24
for j in range(3):
    W[3 + 2 * j], W[9 + 2 * j], W[15 + j] = SA[j], SB[j], N[j]
W[18], W[19], W[20], W[22] = D, G, S0, B
detail = []
y = spot_wedges(W, 0.0, h=(H, H, H), L0=L0, detail=detail)
pts = [(-L0, B)] + [(d["z"], d["x"][0]) for d in detail]
zs = 3 * H + 2 * G + D
pts.append((zs, y[0]))

fig, (ax, bx) = plt.subplots(2, 1, figsize=(5.56, 4.5), gridspec_kw={"height_ratios": [1.0, 1.15]})

# A. the chain
half = 3.6
vertices = []
z = 0.0
for j in range(3):
    ca, cb = z, z + H
    poly = [(ca + SA[j] * -half, -half), (ca + SA[j] * half, half), (cb + SB[j] * half, half), (cb + SB[j] * -half, -half)]
    ax.add_patch(Polygon(poly, closed=True, facecolor=GLASS, edgecolor=EDGE, lw=0.9))
    ax.text((ca + cb) / 2, half + 0.9, rf"$n_{j + 1}$", color=EDGE, ha="center")
    ax.text(ca - 0.55, -half - 1.0, rf"$\sigma^a_{j + 1}$", color=EDGE, ha="center", fontsize=8)
    ax.text(cb + 0.55, -half - 1.0, rf"$\sigma^b_{j + 1}$", color=EDGE, ha="center", fontsize=8)
    vertices += [ca, cb]
    z = cb + G
ax.axhline(0, color=SLATE, lw=0.6, ls=(0, (5, 3)))
ax.plot([zs, zs], [-half, half], color=INK, lw=1.8)
ax.text(zs, half + 0.9, "Screen", ha="center", color=INK)
ax.plot([-L0, -L0], [-half, half], color="#A6BECA", lw=0.6)
ax.text(-L0, half + 0.9, "Launch plane", ha="center", color=INK)
ax.plot([p[0] for p in pts], [p[1] for p in pts], color=BEAM, lw=1.4, solid_joinstyle="round")
ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color=BEAM, ms=2.6)
marks = [-L0] + vertices + [zs]
labels = [r"$L_0$", r"$h_1$", r"$g$", r"$h_2$", r"$g$", r"$h_3$", r"$d$"]
yb = -half - 2.6
for a, b_, lab in zip(marks[:-1], marks[1:], labels):
    ax.annotate("", xy=(a, yb), xytext=(b_, yb), arrowprops=dict(arrowstyle="<->", color=INK, lw=0.5))
    ax.text((a + b_) / 2, yb - 1.1, lab, ha="center", color=INK)
for m in marks:
    ax.plot([m, m], [yb - 0.3, -half - 0.2], color="#A6BECA", lw=0.5)
ax.text(-L0 - 0.8, B, r"$b$", ha="right", va="center", color=INK)
ax.text(-9.5, half + 2.3, "A", color=EDGE, fontweight="bold")
ax.text(-7.5, half + 2.3, "Three wedges with both faces tilted, and one screen", color=INK, fontweight="bold")
ax.set_xlim(-10, zs + 2)
ax.set_ylim(-half - 4.6, half + 3.2)
ax.set_aspect("equal")
ax.axis("off")

# B. one face
s, n_a, n_b = 0.45, 1.5, 1.0
zc = 0.0
xx = [-2.2, 2.2]
bx.add_patch(Polygon([(-4.2, -2.2), (zc + s * -2.2, -2.2), (zc + s * 2.2, 2.2), (-4.2, 2.2)], closed=True,
                     facecolor=GLASS, edgecolor="none"))
bx.plot([zc + s * v for v in xx], xx, color=EDGE, lw=1.1)
q_in, Z_in = 0.10, (n_a ** 2 - 0.10 ** 2) ** 0.5
P = Z_in - s * q_in
Dd = 1 + s * s
E = (P * P + Dd * (n_b ** 2 - n_a ** 2)) ** 0.5
mu = (n_b ** 2 - n_a ** 2) / (P + E)
q_out, Z_out = q_in - mu * s, Z_in + mu
x0 = 0.3
z0 = zc + s * x0
bx.annotate("", xy=(z0, x0), xytext=(z0 - 2.6, x0 - 2.6 * q_in / Z_in), arrowprops=dict(arrowstyle="-", color=BEAM, lw=1.4))
bx.annotate("", xy=(z0 + 3.2, x0 + 3.2 * q_out / Z_out), xytext=(z0, x0), arrowprops=dict(arrowstyle="->", color=BEAM, lw=1.4))
nn = (1 + s * s) ** 0.5
bx.plot([z0 - 1.6 / nn, z0 + 1.9 / nn], [x0 + 1.6 * s / nn, x0 - 1.9 * s / nn], color=SLATE, lw=0.7, ls=(0, (5, 3)))
bx.text(z0 + 2.05 / nn, x0 - 2.05 * s / nn - 0.25, r"normal $(-s,\,1)$", color=SLATE, fontsize=8)
bx.text(z0 - 2.9, x0 - 2.6 * q_in / Z_in - 0.45, r"$(q,\,Z)$, length $m_a$", color=BEAM, fontsize=8)
bx.text(z0 + 1.3, x0 + 3.2 * q_out / Z_out + 0.25, r"$(q-\mu s,\ Z+\mu)$, length $m_b$", color=BEAM, fontsize=8)
bx.text(zc + s * -2.2 + 0.3, -2.1, r"face $z=c+s\cdot x$", color=EDGE, fontsize=8)
bx.text(-3.9, 1.7, r"index $m_a$", color=EDGE, fontsize=8)
bx.text(4.3, 0.1, r"index $m_b$", color=SLATE, fontsize=8)
bx.text(-5.45, 2.75, "B", color=EDGE, fontweight="bold")
bx.text(-4.9, 2.75, "Refraction at a face", color=INK, fontweight="bold")
bx.text(-4.2, -3.05, r"$P=Z-s\cdot q,\quad E=\sqrt{P^2+(1+s^2)(m_b^2-m_a^2)},\quad \mu=(m_b^2-m_a^2)/(P+E)$",
        color=INK, fontsize=8.5)
bx.set_xlim(-5.6, 7.2)
bx.set_ylim(-3.4, 3.2)
bx.set_aspect("equal")
bx.axis("off")

fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01, hspace=0.02)
out = Path(__file__).resolve().parent / "figures" / "fig01_geometry.png"
fig.savefig(out, dpi=400)
print("screen intercept (mm)", y[0], y[1])
print("hit points (z, x):", [(round(a, 4), round(b, 4)) for a, b in pts])
