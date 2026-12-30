"""Blind recovery of all 18 numbers over the whole original prior.

Input: 200 spots on the original clock and a tolerance. Nothing else.
Output: a setting (all 18 numbers) that the exact checker accepts, or None.

What is new against feasibility_2026_11_18/blind_fit.py: the first step. That finder read the
three wedge speeds as the three largest peaks of the spectrum, and when that reading was wrong
nothing after it could succeed. Here the speeds are proposed by several independent readers and
each proposal goes through the same optical fit; the exact checker decides. A wrong proposal
costs time and cannot produce a wrong answer.

    python -B finder.py SCAN.json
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
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "feasibility_2026_11_18"))
sys.path.insert(0, str(ROOT))
import blind_fit                                         # noqa: E402
import witness                                           # noqa: E402
from risley_lattice.spectral import extract_speeds       # noqa: E402

TIMES = blind_fit.TIMES


def tones(z, speeds):
    """Constant and the three tones at given signed speeds, by least squares."""
    basis = np.exp(2j * np.pi * TIMES[:, None] * np.r_[0.0, speeds])
    w = np.linalg.lstsq(basis, z, rcond=1e-10)[0]
    return w[0], np.asarray(speeds, float), w[1:4]


def line_list(z, count=12):
    """The strongest lines of the scan, found one at a time; after each new line all line
    frequencies are refined together. Returns signed frequencies and sizes."""
    freqs = np.fft.fftfreq(8192, 0.05)
    window = np.hanning(len(z))
    lines, weights = [], None
    resid = z - z.mean()

    def fit(f):
        basis = np.exp(2j * np.pi * TIMES[:, None] * np.r_[0.0, f])
        w = np.linalg.lstsq(basis, z, rcond=1e-9)[0]
        return basis @ w - z, w

    for _ in range(count):
        spec = abs(np.fft.fft(window * resid, 8192))
        spec[abs(freqs) > 3.6] = 0.0
        lines.append(float(freqs[int(np.argmax(spec))]))
        try:
            sol = least_squares(lambda f: np.r_[fit(f)[0].real, fit(f)[0].imag], np.array(lines), max_nfev=25,
                                bounds=(-3.7, 3.7))
            lines = list(sol.x)
        except (ValueError, np.linalg.LinAlgError):
            pass
        r, weights = fit(np.array(lines))
        resid = -r
    return np.array(lines), abs(weights[1:])


_MODES = np.array([m for m in itertools.product(range(-3, 4), repeat=3) if 0 < sum(map(abs, m)) <= 3])


def lattice_misfit(z, gens):
    """How badly the scan is described by whole-number combinations (up to order three) of
    three candidate speeds. Small for the true speeds; a cheap test, no optics."""
    f = _MODES @ np.asarray(gens, float)
    f = np.unique(np.round(np.r_[0.0, f], 4))
    basis = np.exp(2j * np.pi * TIMES[:, None] * f)
    w = np.linalg.lstsq(basis, z, rcond=1e-8)[0]
    return float(np.sqrt(np.mean(abs(basis @ w - z) ** 2)))


_PAIR_MODES = np.array([m for m in itertools.product(range(-6, 7), repeat=2) if sum(map(abs, m)) <= 6])
_THIRD_MODES = np.array([(i, j, s) for i in range(-2, 3) for j in range(-2, 3) for s in (-1, 1) if abs(i) + abs(j) <= 2])


def third_speed_scan(z, a, b, keep=5, step=0.004):
    """Two strong speeds a and b are held. Everything they can produce up to sixth order is
    taken out of the scan; what is left is scanned for a third speed c whose own line and
    simplest combinations with a and b explain most of it. Returns the best few c."""
    f2 = np.unique(np.round(_PAIR_MODES @ np.array([a, b]), 5))
    q, _ = np.linalg.qr(np.exp(2j * np.pi * TIMES[:, None] * f2))
    rest = z - q @ (q.conj().T @ z)
    grid = np.arange(-3.5, 3.5 + step / 2, step)
    left = np.empty(len(grid))
    for k, c in enumerate(grid):
        f3 = _THIRD_MODES @ np.array([a, b, c])
        cols = np.exp(2j * np.pi * TIMES[:, None] * f3)
        cols = cols - q @ (q.conj().T @ cols)
        w = np.linalg.lstsq(cols, rest, rcond=1e-6)[0]
        left[k] = np.sqrt(np.mean(abs(rest - cols @ w) ** 2))
    dips = [i for i in range(1, len(grid) - 1) if left[i] <= left[i - 1] and left[i] <= left[i + 1]]
    dips.sort(key=lambda i: left[i])
    out = []
    for i in dips:
        c = float(grid[i])
        if min(abs(c - a), abs(c - b)) < 0.02 or any(abs(c - o) < 0.03 for o in out):
            continue
        out.append(c)
        if len(out) == keep:
            break
    return out


def lattice_triples(z, keep=6, pool=7):
    """Speed triples from the strongest lines of the scan. Returns three lists:
    the three strongest signed lines themselves; the best triples among the strong lines and
    their mirror images, ranked by lattice misfit; and completions of the best pair of speeds by
    a third speed that is a simple combination of the two (a wedge at the same rate as another,
    at the opposite rate, or standing still has no line of its own)."""
    lines, sizes = line_list(z)
    order = np.argsort(-sizes)
    strong = []
    for f in lines[order]:
        if 0.012 <= abs(f) <= 3.5 and all(abs(f - c) > 0.006 for c in strong):
            strong.append(float(f))
    first = [np.array(strong[:3])] if len(strong) >= 3 else []
    cands = []
    for f in strong:
        for g in (f, -f):
            if all(abs(g - c) > 0.006 for c in cands):
                cands.append(float(g))
        if len(cands) >= 2 * pool:
            break
    scored = []
    for trio in itertools.combinations(cands, 3):
        try:
            scored.append((lattice_misfit(z, trio), trio))
        except np.linalg.LinAlgError:
            continue
    scored.sort(key=lambda item: item[0])
    ranked = [np.array(trio) for _, trio in scored[:keep]]
    completions = []
    if len(strong) >= 2:
        a, b = strong[0], strong[1]
        # A weak wedge between two strong ones: its own line is buried under their combination
        # lines. Hold the two strong speeds and scan the third over the whole motor range; the
        # lattice misfit dips where the third speed is.
        for c in third_speed_scan(z, a, b):
            completions.append(np.array([a, b, c]))
        for c in (-a, -b, a, b, 0.0, a - b, b - a, a + b, -a - b, 2 * a, 2 * b, -2 * a, -2 * b):
            if abs(c) <= 3.5:
                completions.append(np.array([a, b, c]))
    return first, ranked, completions


def speed_proposals(data):
    """Signed speed triples from independent readers, most reliable first, without repeats.
    (All at once; recover() uses proposal_stream, which also subtracts the strong wedges.)"""
    z = data[:, 0] + 1j * data[:, 1]
    out = list(itertools.islice(proposal_stream(data, z, None), 40))
    return z, out


def two_wedge_fit(z, target, a, b, iterations=80):
    """Fit the full optical model with only two wedges turning, at speeds near a and b, the third
    element flat. Returns the residual of the best fit (complex, data minus model).

    The strong wedges and all their combination lines are then explained by the physics, and
    what is left shows the third wedge even when its own line is far below their combination
    lines, or close to one of them."""
    basis = np.exp(2j * np.pi * TIMES[:, None] * np.array([0.0, a, b]))
    w = np.linalg.lstsq(basis, z, rcond=1e-10)[0]
    best = None
    for flat in range(3):
        others = [j for j in range(3) if j != flat]
        for pos in (others, others[::-1]):
            for index, d, g in NOMINAL[:2]:
                n = float(np.clip(index, blind_fit.LOW[9] + 1e-8, blind_fit.HIGH[9] - 1e-8))
                x = np.zeros(18)
                for k, p in enumerate(pos):
                    amp = w[1 + k]
                    sign = 1.0 if np.cos(np.angle(amp)) >= 0 else -1.0
                    x[p] = (a, b)[k]
                    x[6 + p] = np.angle(sign * amp)
                    x[3 + p] = sign * abs(amp) / ((n - 1) * (d + (2 - p) * (g + 3)))
                x[9:12] = n
                x[12], x[13] = d, g
                x[14], x[15] = w[0].real / (6 + 9 / n + 2 * g + d), w[0].imag / (6 + 9 / n + 2 * g + d)
                low, high = blind_fit.LOW.copy(), blind_fit.HIGH.copy()
                for i in (flat, 3 + flat, 6 + flat):
                    low[i], high[i] = -1e-9, 1e-9
                x = np.clip(x, low + 1e-10, high - 1e-10)
                x[[flat, 3 + flat, 6 + flat]] = 0.0
                try:
                    fit = least_squares(lambda t: blind_fit.forward(t) - target, x, jac=blind_fit.jacobian, bounds=(low, high),
                                        x_scale="jac", max_nfev=iterations, ftol=1e-12, xtol=1e-12, gtol=1e-12).x
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    continue
                r = (target - blind_fit.forward(fit)).reshape(-1, 2)
                score = float(np.sqrt(np.mean(r ** 2)))
                if np.isfinite(score) and (best is None or score < best[0]):
                    best = (score, r[:, 0] + 1j * r[:, 1], fit)
    return best


def pair_misfit(z, a, b):
    """What is left of the scan after everything two speeds a and b can produce, up to sixth
    order, is taken out (root mean square, mm). Small when a and b are two of the wedge speeds."""
    f2 = np.unique(np.round(_PAIR_MODES @ np.array([a, b]), 5))
    basis = np.exp(2j * np.pi * TIMES[:, None] * f2)
    w = np.linalg.lstsq(basis, z, rcond=1e-8)[0]
    return float(np.sqrt(np.mean(abs(z - basis @ w) ** 2)))


def proposal_stream(data, z, target, pairs_to_subtract=5, max_subtractions=10):
    """Speed triples in the order they are tried. First the readers that need no optics. Then,
    for the pairs of strong speeds that explain most of the scan, the third speed read from what
    is left after the two wedges are fitted with the full optics and subtracted. Then the
    remaining line triples and completions. Without repeats."""
    seen = []

    def fresh(speeds):
        if speeds is None or len(speeds) != 3 or not np.all(np.isfinite(speeds)) or np.max(abs(np.asarray(speeds))) > 3.5:
            return False
        s = np.sort(np.asarray(speeds, float))
        if any(np.all(abs(s - p) < 5e-4) for p in seen):
            return False
        seen.append(s)
        return True

    tier1 = []
    for frontend in ("fft", "pencil"):
        try:
            speeds, _ = extract_speeds(data, 0.05, n_gen=3, frontend=frontend)
        except Exception:
            speeds = None
        tier1.append(("lattice " + frontend, speeds))
    modes = blind_fit.spectrum(z)
    tier1.append(("three largest peaks", None if modes is None else modes[1]))
    try:
        first, ranked, completions = lattice_triples(z)
    except (ValueError, np.linalg.LinAlgError):
        first, ranked, completions = [], [], []
    for trio in first:
        tier1.append(("three strongest signed lines", trio))
    for name, speeds in tier1:
        if fresh(speeds):
            yield name, np.asarray(speeds, float)

    # pairs of strong speeds: every pair among the strongest signed lines and among the triples
    # above, ranked by how much of the scan the two of them explain
    strong = []
    try:
        lines, sizes = line_list(z, count=10)
        for f in lines[np.argsort(-sizes)]:
            if 0.004 <= abs(f) <= 3.5 and all(abs(f - c) > 2e-3 for c in strong):
                strong.append(float(f))
    except (ValueError, np.linalg.LinAlgError):
        pass
    candidates = [(strong[i], strong[j]) for i in range(min(6, len(strong))) for j in range(i + 1, min(6, len(strong)))]
    candidates += [tuple(np.asarray(s)[[i, j]]) for _, s in tier1 if s is not None and len(s) == 3
                   for i, j in ((0, 1), (0, 2), (1, 2))]
    pairs = []
    for p in candidates:
        p = tuple(sorted(float(v) for v in p))
        if abs(p[0] - p[1]) > 2e-3 and all(abs(p[0] - q[0]) > 2e-3 or abs(p[1] - q[1]) > 2e-3 for q in pairs):
            pairs.append(p)
    scored = []
    for a, b in pairs:
        try:
            scored.append((pair_misfit(z, a, b), (a, b)))
        except np.linalg.LinAlgError:
            continue
    scored.sort(key=lambda item: item[0])
    if target is not None:
        # Subtract the best pair, read the third speed from what is left, then put the new speed
        # together with each of the two and subtract those pairs too, always the pair that explains
        # most of the scan first. The three speeds can come together over several rounds even when
        # no single pair of readers' lines holds two of them.
        queue = list(scored[:pairs_to_subtract])
        done = []

        def known(p):
            return any(abs(p[0] - q[0]) <= 2e-3 and abs(p[1] - q[1]) <= 2e-3 for q in done + [item[1] for item in queue])

        rounds = 0
        while queue and rounds < max_subtractions:
            queue.sort(key=lambda item: item[0])
            _, (a, b) = queue.pop(0)
            done.append((a, b))
            rounds += 1
            best = two_wedge_fit(z, target, a, b)
            if best is None:
                continue
            lines, sizes = line_list(best[1], count=4)
            for c in lines[np.argsort(-sizes)][:3]:
                c = float(c)
                if fresh((a, b, c)):
                    yield "two wedges subtracted", np.array([a, b, c])
                for p in ((a, c), (b, c)):
                    p = tuple(sorted(p))
                    if abs(p[0] - p[1]) > 2e-3 and 0.004 <= min(abs(p[0]), abs(p[1])) and not known(p):
                        try:
                            queue.append((pair_misfit(z, *p), p))
                        except np.linalg.LinAlgError:
                            pass
    for trio in ranked:
        if fresh(trio):
            yield "line triples", trio
    for trio in completions:
        if fresh(trio):
            yield "pair plus a combination", trio


# starting guesses for glass, screen distance and gap; the first is the one blind_fit used
NOMINAL = ((1.55, 125.0, 8.5), (1.40, 90.0, 5.0), (1.70, 165.0, 12.0), (1.45, 165.0, 8.5), (1.65, 85.0, 8.5))


def starting_point(dc, freq, amplitude, order, nominal):
    """As blind_fit.starting_point, with the nominal glass, distance and gap as arguments."""
    index, d, g = nominal
    n = np.full(3, index)
    phases = np.angle(amplitude)
    sign = np.where(np.cos(phases) >= 0, 1.0, -1.0)
    phases = np.angle(sign * amplitude)
    j = list(order)
    slopes = sign[j] * abs(amplitude[j]) / ((n - 1) * (d + np.array([2, 1, 0]) * (g + 3)))
    beam = np.array([dc.real, dc.imag]) / (6 + 9 / n.mean() + 2 * g + d)
    x = np.r_[freq[j], slopes, phases[j], n, d, g, beam, 0.0, 0.0]
    return np.clip(x, blind_fit.LOW + 1e-8, blind_fit.HIGH - 1e-8)


def optical_fit(z, target, speeds, epsilon, polish=6, keep_best=False):
    """One speed proposal through the optical fit: six wedge orders times several starting
    guesses for glass and distances, a short least squares fit of all 18 numbers from each, the
    best few continued to the end, then the largest error pushed down with linear programs.
    keep_best: return the best setting found and its largest error even if it misses epsilon
    (for measured scans, where the best possible match is the question)."""
    modes = tones(z, speeds)
    starts = [starting_point(*modes, order, nominal) for nominal in NOMINAL for order in itertools.permutations(range(3))]

    def fit(x, iterations):
        return least_squares(lambda t: blind_fit.forward(t) - target, x, jac=blind_fit.jacobian,
                             bounds=(blind_fit.LOW, blind_fit.HIGH), x_scale="jac", max_nfev=iterations,
                             ftol=5e-14, xtol=5e-14, gtol=1e-13).x

    ranked = []
    for i, start in enumerate(starts):
        try:
            candidate = fit(start, 40)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        worst = float(np.max(abs(blind_fit.forward(candidate) - target)))
        if np.isfinite(worst):
            ranked.append((worst, i, candidate))
    ranked.sort(key=lambda item: item[0])
    chosen = []
    for item in ranked:                                   # the best few that are different fits
        if all(np.max(abs(item[2] - c[2]) / (blind_fit.HIGH - blind_fit.LOW)) > 1e-3 for c in chosen):
            chosen.append(item)
        if len(chosen) == polish:
            break
    best = None
    for _, i, seed in chosen:
        try:
            candidate = blind_fit.tighten_max_error(fit(seed, 850), target)
            worst = float(np.max(abs(blind_fit.forward(candidate) - target)))
            if epsilon < worst <= 20 * epsilon:
                candidate = blind_fit.tighten_max_error(candidate, target, local=True)
                worst = float(np.max(abs(blind_fit.forward(candidate) - target)))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        _, physical = blind_fit.forward_batch(candidate[None, :], check_physical=True)
        if physical[0] and (best is None or worst < best[0]):
            best = (worst, candidate)
        if worst <= epsilon and physical[0]:
            return candidate, worst
    if keep_best and best is not None:
        return best[1], best[0]
    return None, (best[0] if best else None)


def plain_chart(x):
    """The setting in the exact chart of the tracer (as blind_fit.chart), every number exactly the
    double it is, nothing clipped."""
    out = {}
    for j in range(3):
        out[f"v{j+1}"] = str(Q.from_float(float(np.tan(np.pi * x[j] / 20))))
        out[f"r{j+1}"] = str(Q.from_float(float(x[j + 3])))
        out[f"p{j+1}"] = str(Q.from_float(float(np.tan(x[j + 6] / 2))))
        out[f"n{j+1}"] = str(Q.from_float(float(x[j + 9])))
    out.update({k: str(Q.from_float(float(v))) for k, v in zip(("d", "g", "tx", "ty", "bx", "by"), x[12:])})
    return out


def recover(data, epsilon=Q(1, 100), say=None, exact=True, checker=None, seconds=None):
    """data: 200 x 2 array in mm. Returns (answer or None, report).

    exact=False skips the exact checker (which enforces the original prior, start angles within
    18 degrees) and accepts a setting whose largest error in double precision is at most the
    tolerance minus 0.1 um and whose beam passes all three wedges at every exposure. Used only
    for the test with free start angles."""
    data = np.asarray(data, float)
    pairs = [(Q(int(round(1000 * a)), 1000), Q(int(round(1000 * b)), 1000)) for a, b in data]
    start = time.perf_counter()
    report = dict(tried=[])
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        z = data[:, 0] + 1j * data[:, 1]
        target = data.ravel()
        for name, speeds in proposal_stream(data, z, target):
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
            if not exact:
                if worst <= float(epsilon) - 1e-4:
                    report.update(seconds=round(time.perf_counter() - start, 1), reader=name, x=x.tolist(),
                                  max_error_mm=worst)
                    return dict(status="YES", check="double precision only", x=x.tolist()), report
                continue
            # blind_fit.chart clips the glass index to the original prior 1.3 to 1.8; a supplied
            # checker has its own ranges, so the setting is written out without clipping
            checked = checker(pairs, epsilon, plain_chart(x)) if checker else witness.check(pairs, epsilon, blind_fit.chart(x))
            entry["exact_check"] = checked["status"]
            if checked["status"] == "YES":
                report.update(seconds=round(time.perf_counter() - start, 1), reader=name, x=x.tolist(),
                              max_error_mm=checked["max_error_display"])
                return checked, report
    report["seconds"] = round(time.perf_counter() - start, 1)
    return None, report


if __name__ == "__main__":
    import json
    record = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    obs = np.array([[float(Q(a)), float(Q(b))] for a, b in record["observations"]])
    answer, rep = recover(obs, Q(record.get("epsilon", "1/100")), say=print)
    print(json.dumps(answer["scanner_native_approximate"] if answer else None, indent=1))
    print("seconds", rep["seconds"])
