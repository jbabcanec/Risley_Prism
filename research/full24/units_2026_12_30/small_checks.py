"""Small checks behind the scale-free text.

1. The model gives the same record, in thicknesses, for any thickness and any frame rate.
2. Strobed sampling with rates inside the window: 1/5, 2/5, -1/5 turns per exposure (period 5).
3. The 282 matrices of Figure 8 against an independent vector ray trace.
4. A rotor on off-grid times: 0.1 against 5.1 turns per exposure at 1.05 exposures (Figure 9).

    python -B small_checks.py
"""
import importlib.util
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

import sensitivity as s
import model24

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_2026_12_29"))
from stack import MP                                      # noqa: E402
import wedge                                              # noqa: E402


def one_scale():
    mp.mp.dps = 40
    print("1. scale: the 60-digit tracer of the audit folder at three thicknesses and frame rates")
    x = [mp.mpf(v) for v in ("0.065", "-0.095", "0.035", "0.020", "0.035", "-0.030", "0.015", "0.025", "-0.020", "0.205", "0.080",
                             "0.110", "-0.120", "0.150", "0.095", "1.475", "1.525", "1.500")]
    x += [mp.mpf(125) / 3, mp.mpf(8) / 3, mp.mpf("0.0175"), mp.mpf("-0.0262"), mp.mpf(2) / 3, mp.mpf(-1)]
    first = None
    for thickness, rate in ((3, 20), (1, 1), (mp.mpf("0.0254"), 1000)):
        y = list(x)
        for i in (0, 1, 2):
            y[i] = x[i] * rate
        for i in (18, 19, 22, 23):
            y[i] = x[i] * thickness
        wedge.H, wedge.L0 = thickness, 2 * thickness
        out = []
        for k in range(23):
            p = trace(y, mp.mpf(k) / rate, thickness)
            out += [p[0] / thickness, p[1] / thickness]
        if first is None:
            first = out
        print("   thickness %s, %s exposures per unit of time: largest difference from the first %s"
              % (mp.nstr(thickness, 4), mp.nstr(mp.mpf(rate), 4), mp.nstr(max(abs(a - b) for a, b in zip(out, first)), 3)))


def trace(x, t, h):
    """Independent straightforward tracer, any thickness h, reference distance 2 h."""
    L0 = 2 * h
    z = mp.mpf(-L0)
    norm = mp.sqrt(1 + x[20] ** 2 + x[21] ** 2)
    d = [x[20] / norm, x[21] / norm, 1 / norm]
    p = [x[22], x[23]]
    index, vertex = mp.mpf(1), mp.mpf(0)
    for j in range(3):
        c, sn = mp.cos(2 * mp.pi * x[j] * t), mp.sin(2 * mp.pi * x[j] * t)
        for face in range(2):
            b = 3 + 2 * j if face == 0 else 9 + 2 * j
            sx, sy = c * x[b] - sn * x[b + 1], sn * x[b] + c * x[b + 1]
            top = vertex if face == 0 else vertex + h
            after = x[15 + j] if face == 0 else mp.mpf(1)
            tau = (top - z + sx * p[0] + sy * p[1]) / (d[2] - sx * d[0] - sy * d[1])
            p, z = [p[0] + tau * d[0], p[1] + tau * d[1]], z + tau * d[2]
            m = mp.sqrt(1 + sx ** 2 + sy ** 2)
            normal = [-sx / m, -sy / m, 1 / m]
            cosine = sum(a * b for a, b in zip(d, normal))
            ratio = index / after
            root = mp.sqrt(1 - ratio ** 2 * (1 - cosine ** 2))
            d = [ratio * a + (root - ratio * cosine) * b for a, b in zip(d, normal)]
            index = after
        vertex += h + (x[19] if j < 2 else x[18])
    tau = (vertex - z) / d[2]
    return [p[0] + tau * d[0], p[1] + tau * d[1]]


def strobe():
    mp.mp.dps = 50
    step = mp.mpf(10) ** -30
    x = s.REFERENCE.copy()
    x[0:3] = 0.2, 0.4, -0.2
    cols = []
    for j in range(24):
        y = [mp.mpf(float(v)) for v in x * s.TO_MODEL]
        y[0], y[1], y[2] = mp.mpf(4), mp.mpf(8), mp.mpf(-4)
        y[j] = mp.mpc(y[j], step)
        col = []
        for k in range(23):
            p = wedge.spot_wedges(y, mp.mpf(k) / 20, ops=MP, check=False)
            col += [mp.im(p[0]) / step, mp.im(p[1]) / step]
        n = mp.sqrt(sum(v * v for v in col))
        cols.append([v / n for v in col])
    sv = sorted([abs(v) for v in mp.svd_r(mp.matrix(cols).T, compute_uv=False)], reverse=True)
    rank = sum(1 for v in sv if v / sv[0] > mp.mpf(10) ** -25)
    print("\n2. rates 1/5, 2/5, -1/5: rank %d of 24 with 23 exposures (bound 2 Q + 3 = 13), light passes: %s"
          % (rank, model24.is_physical(x * s.TO_MODEL)))


def figure8():
    spec = importlib.util.spec_from_file_location("alias", HERE.parent.parent.parent / "manuscript" / "edition" / "checks" / "plot_alias.py")
    source = Path(spec.origin).read_text(encoding="utf-8").split("def spots(")[0]          # the tracer only, not the plot
    space = {}
    exec(compile(source, "plot_alias tracer", "exec"), space)
    worst = 0.0
    for a in np.logspace(-6, 1, 141):
        c = s.chart18(third=a)
        for m in (17, 200):
            ours = s.L18(c, m)
            z = c + 1e-22j * np.eye(18)
            v = np.zeros((18, 18), dtype=complex)
            v[:, 0:3], v[:, 3:6], v[:, 6:9] = z[:, 0:3] * 20, np.tan(z[:, 3:6]), z[:, 6:9] / (2 * np.pi)
            v[:, 9:12], v[:, 12], v[:, 13] = z[:, 9:12], z[:, 12] * 3, z[:, 13] * 3
            v[:, 14:16], v[:, 16:18] = np.tan(z[:, 14:16]), z[:, 16:18] * 3
            p = space["trace"](v, np.arange(m) / 20)                                       # 18 x m x 2
            theirs = (p.imag / 1e-22 / 3).transpose(1, 2, 0).reshape(2 * m, 18) / np.sqrt(2 * m)
            worst = max(worst, np.linalg.norm(ours - theirs) / np.linalg.norm(theirs))
    print("\n3. 282 matrices of Figure 8 against the independent vector trace: largest relative Frobenius difference %.2g" % worst)


def alias():
    x = s.to24(s.chart18())[0]
    y = x.copy()
    x[0], y[0] = 0.1, 5.1
    f = lambda v, t: model24.forward_batch((v * s.TO_MODEL)[None, :], times=np.asarray(t) / 20)[:, 0].reshape(-1, 2) / 3
    on = np.max(abs(f(x, [0, 1, 2, 3]) - f(y, [0, 1, 2, 3])))
    a, b = f(x, [1.05])[0, 0], f(y, [1.05])[0, 0]
    print("\n4. rates 0.1 and 5.1: on the grid the spots differ by %.2g; at 1.05 exposures x = %.4f and %.4f, difference %.4f" % (on, a, b, abs(a - b)))


if __name__ == "__main__":
    np.seterr(all="ignore")
    one_scale()
    strobe()
    figure8()
    alias()
