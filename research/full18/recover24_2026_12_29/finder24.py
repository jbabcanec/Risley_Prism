"""Blind search for all 24 numbers of three general wedges.

Input: 200 spots at 20 per second and a tolerance. Told in addition: prism thickness 3 mm, the
offset reference 6 mm before the first vertex, and the limits of the search class in
checker24.py. Not told: any of the 24 numbers, the order of the prisms, which faces are tilted.
Output: a setup that the exact checker accepts, or None.

How it works, in the order of the December 1 finder for 18 numbers:
  1. Speeds. The frozen readers of blind_full_prior_2026_12_01/finder.py propose signed speed
     triples from the spectrum of the scan. They are imported and not changed.
  2. Start. To first order a general wedge acts through its wedge vector (exit slope minus
     entrance slope), so the three tones of the scan give the three wedge vectors once a glass
     index and the distances are guessed. Each start uses one of five guesses for those, one of
     the six prism orders, and one of two ways to share the wedge vector between the two faces
     (all on the exit face, or half on each).
  3. Fit. Least squares on the full ray trace in all 24 numbers from every start, the best few
     continued, then the largest error pushed down with linear programs.
  4. Decision. Only the exact checker decides.

    python -B finder24.py SCAN.json
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
from fractions import Fraction as Q
import itertools
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import least_squares, linprog

HERE = Path(__file__).resolve().parent
FULL18 = HERE.parent
sys.path.insert(0, str(FULL18 / "blind_full_prior_2026_12_01"))
sys.path.insert(0, str(FULL18 / "feasibility_2026_11_18"))
import blind_fit                                         # noqa: E402
import finder as finder18                                # noqa: E402
import checker24                                         # noqa: E402
import model24                                           # noqa: E402

TIMES = model24.TIMES
T_FACE = float(checker24.TAN_FACE) * (1 - 1e-9)
T_TILT = float(checker24.TAN_TILT) * (1 - 1e-9)
LOW = np.array([-3.4999] * 3 + [-T_FACE] * 12 + [1.45 + 1e-9] * 3 + [50, 2, -T_TILT, -T_TILT, -5, -5])
HIGH = np.array([3.4999] * 3 + [T_FACE] * 12 + [1.55 - 1e-9] * 3 + [200, 15, T_TILT, T_TILT, 5, 5])
# starting guesses for glass, screen distance and gap (those of realistic.py)
NOMINAL = ((1.50, 125.0, 8.5), (1.50, 80.0, 5.0), (1.50, 170.0, 12.0), (1.47, 125.0, 12.0), (1.53, 100.0, 4.0))
# share of the wedge vector put on the entrance face at the start
SPLITS = (0.0, 0.5)


def use_search_ranges():
    """Limits for the frozen speed readers, which fit two wedges of the 18-number model.
    A general wedge can be twice as strong as one face allows, so the wedge slope limit is wider."""
    blind_fit.LOW[0:3], blind_fit.HIGH[0:3] = -3.4999, 3.4999
    blind_fit.LOW[3:6], blind_fit.HIGH[3:6] = -0.7, 0.7
    blind_fit.LOW[6:9], blind_fit.HIGH[6:9] = -np.pi / 2 - 0.02, np.pi / 2 + 0.02
    blind_fit.LOW[9:12], blind_fit.HIGH[9:12] = 1.45 + 1e-9, 1.55 - 1e-9
    blind_fit.LOW[14:16], blind_fit.HIGH[14:16] = -T_TILT, T_TILT
    finder18.NOMINAL = NOMINAL


def starting_point(dc, freq, amplitude, order, nominal, split):
    index, d, g = nominal
    j = list(order)
    lever = d + np.array([2, 1, 0]) * (g + 3)
    wedge = amplitude[j] / ((index - 1) * lever)          # complex wedge vectors in beam order
    a, b = -split * wedge, (1 - split) * wedge
    beam = np.array([dc.real, dc.imag]) / (6 + 9 / index + 2 * g + d)
    x = np.r_[freq[j], np.c_[a.real, a.imag].ravel(), np.c_[b.real, b.imag].ravel(), [index] * 3, d, g, beam, 0.0, 0.0]
    return np.clip(x, LOW + 1e-8, HIGH - 1e-8)


def tighten_max_error(x, data, steps=10, local=False):
    """Use the local Jacobian to minimize the largest of all 400 absolute errors."""
    r = model24.forward(x) - data
    for _ in range(steps):
        scale = max(np.max(abs(r)), 1e-14)
        j = model24.jacobian(x)
        cols = np.maximum(np.max(abs(j), axis=0), 1e-12)
        a = j / cols
        lhs = np.column_stack([np.vstack([a, -a]), -np.ones(2 * len(r))])
        best, best_x, best_r = scale, x, r
        widths = (.1, .01, .001, .0001, .00001) if local else (1.,)
        for width in widths:
            native = width * (HIGH - LOW)
            lo = np.maximum(LOW - x, -native) * cols / scale
            hi = np.minimum(HIGH - x, native) * cols / scale
            lp = linprog(np.r_[np.zeros(model24.NP), 1], A_ub=lhs, b_ub=np.r_[-r, r] / scale,
                         bounds=list(zip(lo, hi)) + [(0, None)], method="highs", options={"time_limit": 20})
            if not lp.success:
                continue
            step = lp.x[:model24.NP] * scale / cols
            for backtrack in (1., .5, .25, .125, .0625):
                trial = np.clip(x + backtrack * step, LOW, HIGH)
                new = model24.forward(trial) - data
                value = np.max(abs(new))
                if value < best:
                    best_x, best_r, best = trial, new, value
                    break
        if best_x is x:
            break
        x, r = best_x, best_r
    return x


def optical_fit(z, target, speeds, epsilon, polish=6):
    """One speed proposal through the optical fit. Returns (setup or None, best largest error)."""
    modes = finder18.tones(z, speeds)
    starts = [starting_point(*modes, order, nominal, split) for split in SPLITS for nominal in NOMINAL
              for order in itertools.permutations(range(3))]

    def fit(x, iterations):
        return least_squares(lambda t: model24.forward(t) - target, x, jac=model24.jacobian, bounds=(LOW, HIGH),
                             x_scale="jac", max_nfev=iterations, ftol=5e-14, xtol=5e-14, gtol=1e-13).x

    ranked = []
    for i, start in enumerate(starts):
        try:
            candidate = fit(start, 40)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        worst = float(np.max(abs(model24.forward(candidate) - target)))
        if np.isfinite(worst):
            ranked.append((worst, i, candidate))
    ranked.sort(key=lambda item: item[0])
    chosen = []
    for item in ranked:                                   # the best few that are different fits
        if all(np.max(abs(item[2] - c[2]) / (HIGH - LOW)) > 1e-3 for c in chosen):
            chosen.append(item)
        if len(chosen) == polish:
            break
    best = None
    for _, i, seed in chosen:
        try:
            candidate = tighten_max_error(fit(seed, 850), target)
            worst = float(np.max(abs(model24.forward(candidate) - target)))
            if epsilon < worst <= 20 * epsilon:
                candidate = tighten_max_error(candidate, target, local=True)
                worst = float(np.max(abs(model24.forward(candidate) - target)))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        physical = model24.is_physical(candidate)
        if physical and (best is None or worst < best[0]):
            best = (worst, candidate)
        if worst <= epsilon and physical:
            return candidate, worst
    return None, (best[0] if best else None)


def recover(data, epsilon=Q(1, 100), say=None, seconds=None, pairs=None):
    """data: 200 x 2 array in mm. Returns (checked answer or None, report).

    pairs: the scan as exact fractions for the checker. By default the scan is on the 1 um grid."""
    data = np.asarray(data, float)
    if pairs is None:
        pairs = [(Q(int(round(1000 * a)), 1000), Q(int(round(1000 * b)), 1000)) for a, b in data]
    use_search_ranges()
    start = time.perf_counter()
    report = dict(tried=[])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        z = data[:, 0] + 1j * data[:, 1]
        target = data.ravel()
        for name, speeds in finder18.proposal_stream(data, z, target):
            if seconds is not None and time.perf_counter() - start > seconds:
                report["stopped"] = "time limit"
                break
            x, worst = optical_fit(z, target, speeds, float(epsilon))
            entry = dict(reader=name, speeds=np.round(np.sort(speeds), 4).tolist(), best_error_mm=worst)
            report["tried"].append(entry)
            if say:
                say(entry)
            if x is None:
                continue
            checked = checker24.check(pairs, epsilon, x)
            entry["exact_check"] = checked["status"]
            if checked["status"] == "YES":
                report.update(seconds=round(time.perf_counter() - start, 1), reader=name, x=x.tolist(),
                              max_error_mm=checked["max_error_mm"])
                return dict(checked, x=x.tolist()), report
    report["seconds"] = round(time.perf_counter() - start, 1)
    return None, report


if __name__ == "__main__":
    import json
    record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    obs = np.array([[float(Q(a)), float(Q(b))] for a, b in record["observations"]])
    answer, rep = recover(obs, Q(record.get("epsilon", "1/100")), say=print)
    print(json.dumps(answer, indent=1))
    print("seconds", rep["seconds"])
