"""Pointing predicted by the accepted fits of the December 29 blind test at rotor angles outside the scan.

For each of the 193 accepted fits the exact ray trace of the fit is compared with that of the generating
setup on a grid of 24 x 24 x 24 rotor angles, all equally spaced over a full turn and shifted by half a
step so that no angle is favored. Both setups get the same rotor angles, measured from the start of the
scan. No search is run. Records without an accepted fit are skipped.

    python -B prediction.py        writes prediction.json
"""
import json

import numpy as np

import trace
from trace import HERE

SOURCE = HERE.parent / "recover24_2026_12_29"
SIDE = 24
TOL = 1 / 300                                              # tolerance of the search per coordinate


def pure(v):
    """Stored numbers use the thickness 3 and 20 exposures per second."""
    v = np.array(v, float)
    v[:3] /= 20
    v[[18, 19, 22, 23]] /= 3
    return v


def grid():
    a = 2 * np.pi * (np.arange(SIDE) + 0.5) / SIDE
    return [g.ravel()[:, None] for g in np.meshgrid(a, a, a, indexing="ij")]


def passes(x, angles):
    faces = []
    X, Y = trace.spots(x, np.zeros(SIDE ** 3), angles=angles, faces=faces)
    good = np.ones(SIDE ** 3, bool)
    for tests, _, _ in faces:
        for v in tests:
            good &= np.broadcast_to((np.real(v) > 0) & (np.imag(v) == 0), (SIDE ** 3, 1))[:, 0]
    return X[:, 0], Y[:, 0], good


PAIRS = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, -1, 0), (1, 0, -1), (0, 1, -1))


def coverage(rates):
    """Turns made during the 200 exposures by the slowest prism, or by one prism relative to another if that
    is less. Below one turn the scan leaves out a part of the rotor angles."""
    turns = [200 * abs(float(np.dot(k, rates))) for k in PAIRS]
    i = int(np.argmin(turns))
    return turns[i], PAIRS[i]


def main():
    rows = []
    for part in range(4):
        rows += json.loads((SOURCE / f"realistic24_results_20261230_part{part}of4.json").read_text(encoding="utf-8"))["rows"]
    angles = grid()
    t = np.arange(200)
    out, lines, blocked = [], [], 0
    with np.errstate(all="ignore"):
        for r in rows:
            if not r["solved"]:
                continue
            truth, fit = pure(r["truth"]), pure(r["found"])
            scan = np.max(np.abs(trace.record(truth, t) - trace.record(fit, t)))
            X, Y, ok = passes(truth, angles)
            U, V, ok2 = passes(fit, angles)
            both = ok & ok2
            blocked += int((~ok).any())
            e = np.maximum(np.abs(X - U), np.abs(Y - V))[both].real
            size = np.hypot(X - X[both].mean(), Y - Y[both].mean())[both].real.max()
            turns = coverage(truth[:3])
            lines.append(turns[1])
            out.append([float(scan), float(e.max()), float(np.median(e)), float(size), float(ok.mean()), float((ok != ok2).mean()), float(np.abs(fit[15:18] - truth[15:18]).max()), float(turns[0])])
    out = np.array(out)
    print("accepted fits:", len(out), "  rotor angles per fit:", SIDE ** 3)
    print("setups whose light is blocked at some rotor angles:", blocked, "; compared only where both setups pass the light")
    print("largest share of angles at which one setup passes the light and the other does not: %.2e" % out[:, 5].max())
    for name, k in (("largest coordinate difference on the 200 exposures", 0), ("largest coordinate difference on the angle grid", 1), ("median coordinate difference on the angle grid", 2)):
        v = np.sort(out[:, k])
        print("%-52s median %.5f   90 percent %.5f   largest %.5f" % (name, np.median(v), np.percentile(v, 90), v[-1]))
    rel = np.sort(out[:, 1] / out[:, 3])
    print("largest difference divided by the radius of the field     median %.2e   90 percent %.2e   largest %.2e" % (np.median(rel), np.percentile(rel, 90), rel[-1]))
    ratio = np.sort(out[:, 1] / out[:, 0])
    print("grid difference divided by scan difference                median %.2f   90 percent %.2f   largest %.2f" % (np.median(ratio), np.percentile(ratio, 90), ratio[-1]))
    print("fits within the tolerance 1/300 at every grid angle: %d of %d" % ((out[:, 1] <= TOL).sum(), len(out)))
    far = out[:, 6] > 0.05
    print("fits with an index off by more than 0.05: %d, largest difference on the grid among them %.5f, median %.5f" % (far.sum(), out[far, 1].max(), np.median(out[far, 1])))
    print("turns: the smallest number of turns made during the scan by a prism, or by one prism relative to another")
    order = np.argsort(-out[:, 1])
    print("   fits with the largest differences on the grid:")
    for i in order[:14]:
        print("      grid %.5f   scan %.5f   turns %.3f   rate or difference of rates %s" % (out[i, 1], out[i, 0], out[i, 7], lines[i]))
    for low, high in ((0, 0.5), (0.5, 1), (1, 2), (2, 5), (5, np.inf), (0.5, np.inf)):
        k = (out[:, 7] >= low) & (out[:, 7] < high)
        if k.any():
            print("   turns %4.1f to %4.1f: %3d fits, grid difference median %.5f, largest %.5f, beyond 1/300: %d" % (low, high, k.sum(), np.median(out[k, 1]), out[k, 1].max(), (out[k, 1] > TOL).sum()))
    trace.save("prediction.json", dict(columns=["scan", "grid", "grid_median", "field_radius", "share_passing", "share_differing", "index_error", "turns"], rows=out.tolist()))


if __name__ == "__main__":
    main()
