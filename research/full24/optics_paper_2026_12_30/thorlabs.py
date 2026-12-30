"""One optical model for the four measured two-wedge scans, with the wedges mounted as on the bench.

Data: the printed marker centers of Fig. 10 of the Thorlabs application note "Risley Prism Scanner", read
from the PDF on December 1 (archive/full18/.../guarantee_2026_11_30/real_scans). No times are printed.
Bench (section 5.1 of the note): 635 nm laser, two PS810-A wedges with their flat faces toward each other.
So the first wedge has a tilted entrance and a square exit, the second a square entrance and a tilted exit.
Catalogue values: wedge 3 deg 53 min, N-BK7, index 1.5151 at 635 nm, center thickness 3.86 mm (edge 3 mm,
diameter 25.4 mm). That thickness is the unit of length here.

Shared by all four scans: start angles of the two wedges, screen distance, gap and position of the printed
origin, six numbers. The beam runs along the axis unless a line of the output says that it is free. Only the
two signed speeds differ. The misfit of a marker is its distance to the continuous curve, so no exposure
time is assumed.

    python -B thorlabs.py asbuilt     catalogue wedges as mounted, both motor assignments, then with fewer and
                                      with more free numbers
    python -B thorlabs.py wedge       misfit against an imposed wedge angle
    python -B thorlabs.py gap         misfit against an imposed gap, catalogue wedges
    python -B thorlabs.py holdout     fit to three scans, prediction of the fourth
    python -B thorlabs.py swapped     the other motor assignment from more starts, catalogue and freed wedges
    python -B thorlabs.py lines       lines of the fitted model beyond first order, against the scatter
    python -B thorlabs.py home        start angles against the documented home position, with their response
"""
import csv
import sys

import numpy as np
from scipy.spatial import cKDTree

import trace
from trace import HERE

FOLDER = HERE.parents[2] / "archive" / "full18" / "research" / "full18" / "guarantee_2026_11_30" / "real_scans"
FILES = [("1:2", 2, "thorlabs_fig10_limacon_1_2.csv"), ("1:10", 10, "thorlabs_fig10_rose_1_10.csv"),
         ("1:-2", -2, "thorlabs_fig10_trifolium_1_m2.csv"), ("1:-10", -10, "thorlabs_fig10_rose_1_m10.csv")]
THICK = 3.86                                              # mm, center of a PS810-A wedge
RADIUS = 3.12                                             # mm, printed radius of the scans
WEDGE, GLASS = np.tan(np.radians(3 + 53 / 60)), 1.5151
#          start angles   screen gap  beam slope  beam offset  origin     wedge factors 1, 2
START = np.array([0.0, 0.0, 11.0, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
LOW = np.array([-np.inf, -np.inf, 2.0, 0.05, -0.02, -0.02, -0.3, -0.3, -0.05, -0.05, 0.2, 0.2])
HIGH = np.array([np.inf, np.inf, 60.0, 4.0, 0.02, 0.02, 0.3, 0.3, 0.05, 0.05, 2.0, 2.0])
SIZE = np.array([1.0, 1.0, 10.0, 1.0, 0.01, 0.01, 0.1, 0.1, 0.02, 0.02, 0.3, 0.3])


def scans():
    out = []
    for name, ratio, file in FILES:
        with open(FOLDER / file, newline="") as f:
            points = [(float(r["x_mm"]), float(r["y_mm"])) for r in csv.DictReader(f)]
        out.append((name, ratio, np.array(sorted(set(points))) / THICK))
    return out


def curve(u, s, speeds):
    """Spot for the unknowns u (rows of a batch) when the slow wedge has turned by the angle s."""
    u = np.atleast_2d(u)
    x = np.zeros((len(u), 18), dtype=u.dtype)
    x[:, 2], x[:, 8] = -WEDGE * u[:, 10], WEDGE * u[:, 11]     # entrance slope of wedge 1, exit slope of wedge 2
    x[:, 10:12] = GLASS
    x[:, 12], x[:, 13] = u[:, 2], u[:, 3]
    x[:, 14:18] = u[:, 4:8]
    angles = [speeds[0] * s[:, None] + u[:, 0], speeds[1] * s[:, None] + u[:, 1]]
    X, Y = trace.spots(x, np.zeros(len(s)), m=2, l0=0.0, angles=angles)
    return X + u[:, 8], Y + u[:, 9]


def nearest(u, points, speeds, samples=20000):
    s = 2 * np.pi * np.arange(samples) / samples
    X, Y = curve(u, s, speeds)
    _, k = cKDTree(np.c_[X, Y]).query(points)
    s = s[k]
    for _ in range(4):                                    # Newton steps for the foot of the perpendicular
        h = 1e-5
        P = [np.c_[tuple(c[:, 0] for c in curve(u, s + e, speeds))] for e in (-h, 0, h)]
        d1, d2 = (P[2] - P[0]) / (2 * h), (P[2] - 2 * P[1] + P[0]) / h ** 2
        r = P[1] - points
        slope, bend = np.sum(r * d1, axis=1), np.sum(d1 * d1 + r * d2, axis=1)
        s = s - np.where(bend > 0, np.clip(slope / np.where(bend > 0, bend, 1), -5e-4, 5e-4), 0)
    X, Y = curve(u, s, speeds)
    return s, np.c_[X[:, 0], Y[:, 0]] - points


def residuals(u, data, order, free):
    r, J = [], []
    for _, ratio, points in data:
        speeds = (1, ratio) if order == 0 else (ratio, 1)
        s, diff = nearest(u, points, speeds)
        X, Y = curve(np.tile(u, (len(free) + 1, 1)) + 1e-30j * np.vstack((np.zeros(12), np.eye(12)[free])), s, speeds)
        dX, dY = X.imag[:, 1:] / 1e-30, Y.imag[:, 1:] / 1e-30
        a, b = curve(u, s + 1e-6, speeds), curve(u, s - 1e-6, speeds)
        tx, ty = a[0][:, 0] - b[0][:, 0], a[1][:, 0] - b[1][:, 0]
        size = np.hypot(tx, ty)
        nx, ny = -ty / size, tx / size
        r.append(diff[:, 0] * nx + diff[:, 1] * ny)
        J.append(dX * nx[:, None] + dY * ny[:, None])
    return np.concatenate(r), np.vstack(J)


def fit(u, data, order, free, steps=40):
    free = np.array(free)
    u = u.copy()
    r, J = residuals(u, data, order, free)
    lam = 1e-3
    for _ in range(steps):
        A, slope = J * SIZE[free], J.T @ r
        held = ((u[free] <= LOW[free]) & (slope > 0)) | ((u[free] >= HIGH[free]) & (slope < 0))
        A[:, held] = 0                                    # an unknown pressed against its limit stays there
        for _ in range(8):
            step = np.linalg.solve(A.T @ A + lam * len(r) * 1e-4 * np.eye(len(free)), -A.T @ r) * SIZE[free]
            v = u.copy()
            v[free] = np.clip(u[free] + step, LOW[free], HIGH[free])
            r2, J2 = residuals(v, data, order, free)
            if r2 @ r2 < r @ r:
                break
            lam *= 6
        else:
            break
        done = (r @ r - r2 @ r2) < 1e-10 * (r @ r)
        u, r, J, lam = v, r2, J2, lam / 5
        if done:
            break
    return u, float(np.sqrt(np.mean(r * r)))


def best_fit(data, order, free, u0=START, tries=3):
    """The start angle of the curve parameter is free in every scan, so only two start angles matter.
    They are first tried on a grid with everything else at its starting value."""
    grid = 2 * np.pi * np.arange(12) / 12
    thin = [(n, k, p[:: max(1, len(p) // 60)]) for n, k, p in data]
    trials = []
    for a in grid:
        for b in grid:
            u = u0.copy()
            u[:2] = a, b
            e = 0
            for _, ratio, points in thin:
                speeds = (1, ratio) if order == 0 else (ratio, 1)
                s = 2 * np.pi * np.arange(1500) / 1500
                X, Y = curve(u, s, speeds)
                e += np.sum(cKDTree(np.c_[X, Y]).query(points)[0] ** 2)
            trials.append((e, a, b))
    trials.sort()
    best = None
    for _, a, b in trials[:tries]:
        u = u0.copy()
        u[:2] = a, b
        got = fit(u, data, order, [0, 1, 2, 8, 9], 12)
        got = fit(got[0], data, order, free)
        if best is None or got[1] < best[1]:
            best = got
    return best


def report(u, data, order, label):
    out, forward = {}, []
    for name, ratio, points in data:
        speeds = (1, ratio) if order == 0 else (ratio, 1)
        _, diff = nearest(u, points, speeds, 60000)
        f = np.hypot(*diff.T) * THICK / RADIUS * 100
        s = 2 * np.pi * np.arange(200000) / 200000
        X, Y = curve(u, s, speeds)
        back = cKDTree(points).query(np.c_[X, Y])[0].max() * THICK / RADIUS * 100
        forward.append(f)
        out[name] = dict(points=len(points), rms=float(np.sqrt(np.mean(f * f))), median=float(np.median(f)), forward=float(f.max()), reverse=float(back))
        print("   %-6s %4d markers   RMS %.3f   median %.3f   largest %.3f   curve to nearest marker %.3f   (percent of the scan radius)" % (name, len(points), out[name]["rms"], out[name]["median"], f.max(), back))
    f = np.concatenate(forward)
    out["all"] = dict(points=len(f), rms=float(np.sqrt(np.mean(f * f))), median=float(np.median(f)), forward=float(f.max()),
                      within1=float(np.mean(f <= 1) * 100), within2=float(np.mean(f <= 2) * 100))
    print("   all    %4d markers   RMS %.3f   median %.3f   largest %.3f   within 1 percent: %.1f %%   within 2 percent: %.1f %%   [%s]" % (len(f), out["all"]["rms"], out["all"]["median"], f.max(), out["all"]["within1"], out["all"]["within2"], label))
    return out


def show(u):
    print("   start angles %.2f %.2f deg, screen %.3f, gap %.3f, beam slope %.5f %.5f, offset %.4f %.4f, origin %.4f %.4f, wedge factors %.4f %.4f"
          % (*np.degrees(u[:2]) % 360, *u[2:]))
    print("   lever arms in scan radii: %.2f %.2f; wedges %.3f and %.3f deg"
          % ((u[2] + u[3] + 2 / GLASS) * THICK / RADIUS, u[2] * THICK / RADIUS, *np.degrees(np.arctan(WEDGE * u[10:12]))))


BASE = [0, 1, 2, 3, 8, 9]
BEAM = [4, 5, 6, 7]


def asbuilt():
    data = scans()
    result = {}
    best = None
    for order in (0, 1):
        u, rms = best_fit(data, order, BASE)
        print("catalogue wedges as mounted, faster motor on wedge %d" % (2 - order))
        show(u)
        result[f"catalogue_{order}"] = dict(u=u.tolist(), **report(u, data, order, "catalogue"))
        if best is None or rms < best[1]:
            best = (u, rms, order)
    u, _, order = best
    for key, free, text in (("printed_origin", [0, 1, 2, 3], "origin as printed, so four free numbers"),
                            ("beam", BASE + BEAM, "slope and offset of the beam freed, ten numbers"),
                            ("free", BASE + [10, 11], "wedge angles freed, eight numbers")):
        w = u.copy()
        if key == "printed_origin":
            w[8:10] = 0
        v, _ = fit(w, data, order, free)
        print("%s, faster motor on wedge %d" % (text, 2 - order))
        show(v)
        result[key] = dict(u=v.tolist(), order=order, **report(v, data, order, key))
    result["order"] = order
    result["scale"] = dict(thickness=THICK, radius=RADIUS)
    trace.save("thorlabs.json", result)


def stored():
    import json
    d = json.loads((HERE / "thorlabs.json").read_text(encoding="utf-8"))
    return np.array(d[f"catalogue_{d['order']}"]["u"]), d["order"]


def wedge():
    data = scans()
    u, order = stored()
    rows = []
    for direction in (np.arange(1.0, 1.41, 0.1), np.arange(0.9, 0.39, -0.1)):
        v = u.copy()
        for f in direction:
            v[2] = v[2] * (v[10] / f)                     # the lever arm takes up the change at first order
            v[10] = v[11] = f
            v, rms = fit(v, data, order, BASE)
            rows.append([float(f), 100 * rms * THICK / RADIUS, v[2], v[3]])
            print("wedge factor %.1f (%.2f deg): RMS %.4f percent of the scan radius, screen %.2f, gap %.2f" % (f, np.degrees(np.arctan(f * WEDGE)), rows[-1][1], v[2], v[3]), flush=True)
    rows.sort()
    trace.save("thorlabs_wedge.json", rows)


def swapped():
    data = scans()
    _, order = stored()
    u, rms = best_fit(data, 1 - order, BASE, tries=12)
    print("faster motor on wedge %d, catalogue wedges, best of 12 starts" % (1 + order))
    show(u)
    out = dict(catalogue=report(u, data, 1 - order, "catalogue"))
    v = u.copy()
    v[10:12] = (0.92, 1.0) if order == 0 else (1.0, 0.92)
    v, rms = best_fit(data, 1 - order, BASE + [10, 11], u0=np.r_[START[:10], v[10:12]], tries=6)
    print("faster motor on wedge %d, wedge angles freed" % (1 + order))
    show(v)
    out["free"] = report(v, data, 1 - order, "free wedges")
    trace.save("thorlabs_swapped.json", out)


def lines():
    u, order = stored()
    size = 24
    a = 2 * np.pi * np.arange(size) / size
    t1, t2 = (g.ravel() for g in np.meshgrid(a, a, indexing="ij"))
    x = np.zeros((1, 18))
    x[:, 2], x[:, 8], x[:, 10:12] = -WEDGE, WEDGE, GLASS
    x[:, 12:14], x[:, 14:18] = u[2:4], u[4:8]
    X, Y = trace.spots(x, np.zeros(size * size), m=2, l0=0.0, angles=[t1[:, None], t2[:, None]])
    c = np.fft.fft2((X + 1j * Y).reshape(size, size)) / size ** 2
    rows = []
    for k in np.ndindex(size, size):
        m = tuple(q if q < size // 2 else q - size for q in k)
        rows.append((abs(c[k]) * THICK / RADIUS * 100, m))
    rows.sort(reverse=True)
    print("lines of the fitted model, wedge 1 and wedge 2, amplitude in percent of the scan radius")
    for amp, m in rows[:12]:
        print("   (%2d, %2d)   %.4f" % (*m, amp))
    print("bend of one wedge (n - 1) tan(wedge) = %.4f; half its square = %.2e" % ((GLASS - 1) * WEDGE, ((GLASS - 1) * WEDGE) ** 2 / 2))
    silicon = 2.48 * np.tan(np.radians(7))
    print("a 7 degree silicon wedge, index 3.48: bend %.3f, half its square %.3f" % (silicon, silicon ** 2 / 2))


def home():
    """Adding a quarter turn to wedge 1 and a half turn to wedge 2 changes none of the four curves,
    because every speed ratio is 2 more than a multiple of 4. So the angles are known up to that."""
    data = scans()
    u, order = stored()
    slow, fast = np.degrees(u[:2]) % 360
    choices = [((slow + 90 * k) % 360, (fast + 180 * k) % 360) for k in range(4)]
    print("start angles that give the same four curves (deg from the horizontal axis):", "  ".join("(%.1f, %.1f)" % c for c in choices))
    near = min(choices, key=lambda c: max(abs(c[0] - 90), abs(c[1] - 90)))
    print("the note sets both home positions where the spot is highest, 90 deg; nearest choice: %.1f and %.1f" % near)
    for k in (0, 1):
        for sign in (-1, 1):
            v = u.copy()
            v[k] += sign * np.radians(2)
            v, rms = fit(v, data, order, [q for q in BASE if q != k])
            print("   start angle of wedge %d moved by %+d deg, the rest refitted: RMS %.3f percent" % (k + 1, 2 * sign, 100 * rms * THICK / RADIUS))
    trace.save("thorlabs_home.json", dict(choices=choices, nearest=near))


def gap():
    data = scans()
    u, order = stored()
    rows = []
    for g in (0.05, 0.5, 1.0, 2.0, 3.0, 4.0):
        u[3] = g
        u, rms = fit(u, data, order, [k for k in BASE if k != 3])
        rows.append([g, 100 * rms * THICK / RADIUS, u[2]])
        print("gap %.2f thicknesses: RMS %.4f percent of the scan radius, screen %.2f" % tuple(rows[-1]), flush=True)
    trace.save("thorlabs_gap.json", rows)


def holdout():
    data = scans()
    u, order = stored()
    all_f = []
    for k in range(4):
        v, _ = fit(u, [d for i, d in enumerate(data) if i != k], order, BASE)
        name, ratio, points = data[k]
        _, diff = nearest(v, points, (1, ratio) if order == 0 else (ratio, 1), 60000)
        f = np.hypot(*diff.T) * THICK / RADIUS * 100
        all_f.append(f)
        print("scan %-6s predicted from the other three: RMS %.3f, largest %.3f percent of the scan radius" % (name, np.sqrt(np.mean(f * f)), f.max()))
    f = np.concatenate(all_f)
    print("all four predictions: RMS %.3f, largest %.3f" % (np.sqrt(np.mean(f * f)), f.max()))


if __name__ == "__main__":
    {"asbuilt": asbuilt, "wedge": wedge, "gap": gap, "holdout": holdout, "swapped": swapped, "lines": lines, "home": home}[sys.argv[1]]()
