"""model24.forward against two independent tracers, and its Jacobian against differences.

1. audit_2026_12_29/wedge.py (six-surface tracer in one laboratory frame, written separately)
   on random general wedges, at 60 digits.
2. feasibility_2026_11_18/blind_fit.py (the 18-number model of the December 25 edition) on
   random square-entrance setups.
3. Complex-step Jacobian against central differences.

    python -B check_model24.py
"""
import sys
from pathlib import Path

import mpmath as mp
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "audit_2026_12_29"))
sys.path.insert(0, str(HERE.parent / "feasibility_2026_11_18"))
import blind_fit                                          # noqa: E402
import model24                                            # noqa: E402
from stack import MP                                      # noqa: E402
from wedge import spot_wedges                             # noqa: E402

rng = np.random.default_rng(1)
T18 = np.tan(np.deg2rad(18))


def draw_general():
    while True:
        x = np.zeros(24)
        x[0:3] = rng.uniform(-3.5, 3.5, 3)
        tilt = np.tan(np.deg2rad(rng.uniform(0, 18, 6)))
        az = rng.uniform(0, 2 * np.pi, 6)
        x[3:15] = np.c_[tilt * np.cos(az), tilt * np.sin(az)].ravel()
        x[15:18] = rng.uniform(1.45, 1.55, 3)
        x[18], x[19] = rng.uniform(50, 200), rng.uniform(2, 15)
        x[20:22] = np.tan(np.deg2rad(rng.uniform(-2, 2, 2)))
        x[22:24] = rng.uniform(-5, 5, 2)
        if model24.is_physical(x):
            return x


worst = 0.0
mp.mp.dps = 60
for _ in range(20):
    x = draw_general()
    fast = model24.forward(x).reshape(-1, 2)
    for k in rng.choice(200, 8, replace=False):
        ref = spot_wedges([mp.mpf(float(v)) for v in x], mp.mpf(int(k)) / 20, ops=MP, check=True)
        worst = max(worst, abs(float(ref[0]) - fast[k, 0]), abs(float(ref[1]) - fast[k, 1]))
print("1. general wedges, 20 setups x 8 times: largest difference from the independent tracer %.2e mm" % worst)

worst = 0.0
for _ in range(50):
    x18 = np.r_[rng.uniform(-3.5, 3.5, 3), rng.uniform(-T18, T18, 3), rng.uniform(-np.pi, np.pi, 3), rng.uniform(1.45, 1.55, 3),
                rng.uniform(50, 200), rng.uniform(2, 15), np.tan(np.deg2rad(rng.uniform(-2, 2, 2))), rng.uniform(-5, 5, 2)]
    old, ok = blind_fit.forward_batch(x18[None, :], check_physical=True)
    if not ok[0]:
        continue
    worst = max(worst, float(np.max(abs(old[:, 0] - model24.forward(model24.from18(x18))))))
print("2. square entrance faces, against the 18-number model: largest difference %.2e mm" % worst)

worst = 0.0
for _ in range(5):
    x = draw_general()
    J = model24.jacobian(x)
    for i in range(24):
        h = 1e-6 * max(1.0, abs(x[i]))
        e = np.zeros(24)
        e[i] = h
        fd = (model24.forward(x + e) - model24.forward(x - e)) / (2 * h)
        worst = max(worst, float(np.max(abs(fd - J[:, i])) / max(1.0, np.max(abs(J[:, i])))))
print("3. Jacobian against central differences: largest relative difference %.2e" % worst)
