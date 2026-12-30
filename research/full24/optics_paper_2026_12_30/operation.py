"""Operating limits for the reference scan, and the start-up of the motors in the measured scans.

Limits: how much timing error, angle error, exposure blur and servo lag move a spot by the coordinate
error level 0.00183. First-order estimates from the exact amplitudes of the three circles, checked
against the exact ray trace.

Start-up: for the two measured scans with a speed ratio of 2 the fitted model gives the angle of the slow
wedge at every printed marker, in printed order. The markers are equally spaced in time only by assumption.

    python -B operation.py
"""
import csv

import numpy as np

import thorlabs
import trace
from trace import REFERENCE

EPS = 5.5 / 3000


def limits():
    import json
    rows = json.loads((trace.HERE / "lines.json").read_text(encoding="utf-8"))["rows"]
    A = np.array([next(r["amplitude"] for r in rows if tuple(r["line"]) == k) for k in ((1, 0, 0), (0, 1, 0), (0, 0, 1))])
    N = np.abs(REFERENCE[:3])
    print("circle radii", A.round(4), " rates", N)
    speed = 2 * np.pi * np.sum(N * A)
    print("largest speed of the spot, first order: %.3f thicknesses per exposure interval" % speed)
    t = np.arange(0, 200, 0.002)
    X, Y = trace.spots(REFERENCE, t)
    v = np.hypot(np.gradient(X[:, 0], t), np.gradient(Y[:, 0], t)).max()
    print("largest speed on the exact path of 200 exposures: %.3f" % v)
    print("timing error that moves the spot by 0.00183: %.2e of the exposure interval" % (EPS / speed))
    print("angle error of one rotor that moves the spot by 0.00183 (deg):", np.degrees(EPS / A).round(4))
    blur = np.sqrt(6 * EPS / A) / np.pi
    print("turn during one exposure at which the blur factor changes a circle by 0.00183:", blur.round(4), " in degrees:", (360 * blur).round(2))
    exact = [abs(a * (1 - np.sinc(b))) for a, b in zip(A, blur)]
    print("   change of the circle with the exact factor sin(pi u) / (pi u):", np.round(exact, 5))
    tau = 1.0
    lag = 2 * np.pi * N * tau * A
    print("first-order servo with a time constant of one exposure: lag moves the spots by", lag.round(3), "; waiting time in time constants until 0.00183:", np.log(lag.sum() / EPS).round(2))
    e = EPS * 2 ** 0.5
    print("relative error of a circle from the position errors: %.1e to %.1e" % (e / A.max(), e / A.min()))
    print("rate error from phases 100 exposures apart: %.1e turns per exposure" % (np.arcsin(e / A.min()) / (np.pi * 100)))


def startup():
    u, order = thorlabs.stored()
    for name, ratio, file in thorlabs.FILES:
        if abs(ratio) != 2:
            continue
        with open(thorlabs.FOLDER / file, newline="") as f:
            points = np.array([(float(r["x_mm"]), float(r["y_mm"])) for r in csv.DictReader(f)]) / thorlabs.THICK
        s, _ = thorlabs.nearest(u, points, (1, ratio) if order == 0 else (ratio, 1))
        step = np.degrees((np.diff(s) + np.pi) % (2 * np.pi) - np.pi)
        if np.median(step) < 0:
            step = -step
        steady = np.median(step[30:])
        print("scan %-5s steps of the slow wedge in degrees, first 20: %s" % (name, " ".join("%.2f" % v for v in step[:20])))
        print("            steady step %.3f, spread between the 10th and 90th percentile after marker 30: %.3f to %.3f" % (steady, *np.percentile(step[30:], (10, 90))))
        slow = np.nonzero(step < 0.9 * steady)[0]
        print("            last of the leading markers with a step below 90 percent of the steady one: %d" % next((k for k in range(len(step)) if (step[k:k + 5] >= 0.9 * steady).all()), -1))


if __name__ == "__main__":
    limits()
    startup()
