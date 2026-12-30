"""Blind proposals for one physical scanner from its coupled-vector workpiece.

Search is heuristic. A caller must verify the returned chart with the exact
physical tracer and the original per-coordinate measurement allowance.
"""

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.signal import find_peaks
from contextlib import nullcontext

try:
    from threadpoolctl import threadpool_limits
except ImportError:
    threadpool_limits = None


TIMES = np.arange(200) / 20
SLOPE = np.tan(np.deg2rad(18))
PHASE = np.deg2rad(18)
BEAM = np.tan(np.deg2rad(25))
LOW = np.array([-3.5]*3 + [-SLOPE]*3 + [-PHASE]*3 + [1.3]*3 +
               [50, 2, -BEAM, -BEAM, -5, -5])
HIGH = np.array([3.5]*3 + [SLOPE]*3 + [PHASE]*3 + [1.8]*3 +
                [200, 15, BEAM, BEAM, 5, 5])


def forward_batch(parameters, check_physical=False, times=TIMES):
    """Screen hits for a batch of scanner vectors, also valid for complex steps.

    The clipped root is used only to keep numerical proposals finite outside
    the transmitted branch. It cannot validate a physical system.
    """
    p = parameters.T
    tx, ty = p[14], p[15]
    z = 1/np.sqrt(1 + tx*tx + ty*ty)
    qx, qy = z*tx, z*ty
    x, y = p[16] + 6*tx, p[17] + 6*ty
    physical = np.ones(len(parameters), dtype=bool) if check_physical else None
    for j in range(3):
        angle = 2*np.pi*times[:,None]*p[j] + p[j+6]
        ux, uy = p[j+3]*np.cos(angle), p[j+3]*np.sin(angle)
        n = p[j+9]
        h = np.sqrt(n*n - qx*qx - qy*qy)
        entry_normal = h - ux*qx - uy*qy
        discr = entry_normal**2 - (1 + p[j+3]**2)*(n*n-1)
        root = np.sqrt(np.where(discr.real < 1e-10, 1e-10, discr))
        jump = (n*n-1) / (entry_normal + root)
        dx, dy = qx + jump*ux, qy + jump*uy
        dz = h-jump
        internal = h*(3 + ux*x + uy*y)/entry_normal
        remaining = 3 + (p[12] if j == 2 else p[13]) - internal
        if check_physical:
            guards = ((entry_normal > 0) & (discr >= 1e-10) & (dz > 0)
                      & (internal > 0) & (remaining > 0))
            physical &= np.all(guards, axis=0)
        x = x + internal*qx/h + remaining*dx/dz
        y = y + internal*qy/h + remaining*dy/dz
        qx, qy = dx, dy
    screen = np.stack((x,y), axis=1).reshape(2*len(times), -1)
    return (screen, physical) if check_physical else screen


def forward(x):
    return forward_batch(x[None,:])[:,0]


def jacobian(x):
    return forward_batch(x + 1e-22j*np.eye(18)).imag / 1e-22


def spectrum(z):
    """Fit both polarizations of three tones, then read their signed modes."""
    tapered = np.hanning(len(z))*(z-z.mean())
    amplitude = abs(np.fft.fft(tapered, 8192))
    frequencies = np.fft.fftfreq(len(amplitude), 1/20)
    peaks = find_peaks(amplitude)[0]
    peaks = sorted(peaks[np.abs(frequencies[peaks]) <= 3.5],
                   key=lambda i: -amplitude[i])
    seeds = []
    for i in peaks:
        candidate = abs(frequencies[i])
        if all(abs(candidate - f) > 0.12 for f in seeds):
            seeds.append(candidate)
        if len(seeds) == 3:
            break
    if len(seeds) != 3:
        return None

    def modes(freq):
        basis = np.exp(2j*np.pi*TIMES[:,None]*np.r_[0, freq, -freq])
        weights = np.linalg.lstsq(basis, z, rcond=1e-12)[0]
        return basis @ weights-z, weights

    def residual(freq):
        r, _ = modes(freq)
        return np.r_[r.real, r.imag]

    freq = least_squares(residual, seeds, bounds=(0,3.5), max_nfev=100).x
    _, a = modes(freq)
    use_positive = abs(a[1:4]) >= abs(a[4:])
    return a[0], np.where(use_positive, freq, -freq), np.where(use_positive,a[1:4],a[4:])


def starting_point(dc, freq, amplitude, order):
    d, g = 125., 8.5
    n = np.full(3, 1.55)
    phases = np.angle(amplitude)
    sign = np.where(np.cos(phases) >= 0, 1., -1.)
    phases = np.angle(sign * amplitude)
    j = list(order)
    slopes = (sign[j] * abs(amplitude[j]) /
              ((n-1)*(d + np.array([2,1,0])*(g+3))))
    beam = np.array([dc.real,dc.imag]) / (6 + 9/n.mean() + 2*g + d)
    x = np.r_[freq[j], slopes, phases[j], n, d, g, beam, 0., 0.]
    return np.clip(x, LOW+1e-8, HIGH-1e-8)


def tighten_max_error(x, data, steps=10, local=False):
    """Use the local Jacobian to minimize the largest of all 400 absolute errors."""
    r = forward(x)-data
    for _ in range(steps):
        scale = max(np.max(abs(r)), 1e-14)
        j = jacobian(x)
        cols = np.maximum(np.max(abs(j), axis=0), 1e-12)
        a = j/cols
        lhs = np.column_stack([np.vstack([a,-a]), -np.ones(2*len(r))])
        best = scale
        best_x, best_r = x, r
        # On weakly excited records the linear problem can ask for a large
        # physical change along a nearly invisible direction. Bound the step
        # in native units and always assess it on the nonlinear trace.
        widths = (.1, .01, .001, .0001, .00001) if local else (1.,)
        for width in widths:
            width_native = width*(HIGH-LOW)
            lo = np.maximum(LOW-x, -width_native)*cols/scale
            hi = np.minimum(HIGH-x, width_native)*cols/scale
            limits = list(zip(lo,hi)) + [(0,None)]
            lp = linprog(np.r_[np.zeros(18), 1], A_ub=lhs, b_ub=np.r_[-r,r]/scale,
                         bounds=limits, method="highs")
            if not lp.success:
                continue
            step = lp.x[:18]*scale/cols
            for backtrack in (1., .5, .25, .125, .0625):
                trial = np.clip(x+backtrack*step, LOW, HIGH)
                new = forward(trial)-data
                value = np.max(abs(new))
                if value < best:
                    best_x, best_r, best = trial, new, value
                    break
        if best_x is x:
            break
        x, r = best_x, best_r
    return x


def chart(x):
    def rational(value):
        return str(Fraction.from_float(float(value)))
    out = {}
    for j in range(3):
        out[f"v{j+1}"] = rational(np.tan(np.pi*x[j]/20))
        out[f"r{j+1}"] = rational(x[j+3])
        out[f"p{j+1}"] = rational(np.tan(x[j+6]/2))
        # Store the exact decimal prior faces even when a numerical step lands
        # on their nearest binary64 representation.
        index = max(Fraction(13,10), min(Fraction(9,5), Fraction.from_float(float(x[j+9]))))
        out[f"n{j+1}"] = str(index)
    out.update({k:rational(v) for k,v in zip(("d","g","tx","ty","bx","by"),x[12:])})
    return out


def _search(observations, epsilon, progress):
    data = np.asarray(observations, dtype=float)
    if data.shape != (200, 2) or not np.isfinite(data).all():
        raise ValueError("expected 200 finite planar observations")
    modes = spectrum(data[:,0] + 1j*data[:,1])
    if modes is None:
        return None
    target = data.ravel()
    starts = [starting_point(*modes, order) for order in itertools.permutations(range(3))]
    if progress:
        progress("signed spectral seed", modes[1].tolist())

    def fit(x, iterations):
        return least_squares(lambda t: forward(t)-target, x, jac=jacobian,
                             bounds=(LOW,HIGH), x_scale="jac", max_nfev=iterations,
                             ftol=5e-14, xtol=5e-14, gtol=1e-13).x

    ranked = []
    for i, start in enumerate(starts):
        try:
            candidate = fit(start, 60)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        worst = np.max(abs(forward(candidate)-target))
        ranked.append((worst, i, candidate))
        if progress:
            progress("order screen", (i, float(worst)))
    for _, i, seed in sorted(ranked, key=lambda item:item[0]):
        try:
            candidate = tighten_max_error(fit(seed, 850), target)
            worst = np.max(abs(forward(candidate)-target))
            if epsilon < worst <= 20*epsilon:
                candidate = tighten_max_error(candidate, target, local=True)
                worst = np.max(abs(forward(candidate)-target))
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
        if progress:
            progress("order polish", (i, float(worst)))
        if worst <= epsilon:
            _, physical = forward_batch(candidate[None,:], check_physical=True)
            if physical[0]:
                return chart(candidate)
    return None


def propose(observations, epsilon, progress=None):
    """Return one unchecked rational chart, or None if the search found no fit."""
    if not np.isfinite(float(epsilon)) or float(epsilon) < 0:
        raise ValueError("expected a finite nonnegative hard error")
    threads = threadpool_limits(limits=1) if threadpool_limits else nullcontext()
    with threads, np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        return _search(observations, float(epsilon), progress)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"global_2026_11_18"))
    from screen_record import read_scan
    app = argparse.ArgumentParser(description=__doc__)
    app.add_argument("record", type=Path)
    app.add_argument("--epsilon", type=Fraction)
    app.add_argument("--output", type=Path)
    args = app.parse_args()
    obs, allowance = read_scan(args.record, args.epsilon)
    proposal = propose(obs, allowance, lambda label, val: print(label, val, flush=True))
    if proposal is not None:
        encoded = json.dumps(proposal, indent=2) + chr(10)
        if args.output is not None:
            args.output.write_text(encoded, encoding="ascii")
        else:
            print(encoded)
