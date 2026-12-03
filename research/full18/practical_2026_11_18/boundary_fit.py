"""Observation-only 18-coordinate proposals on a 200-point timed record.

Order screening uses a dispersed subset. Every stopping criterion and every
accepted minimax step uses all 400 coordinate errors. The public certificate
checker must replay the final rational chart before reporting YES.
"""

from contextlib import nullcontext
from itertools import permutations
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares, linprog

FEASIBILITY = Path(__file__).resolve().parents[1] / "feasibility_2026_11_18"
sys.path.insert(0, str(FEASIBILITY))
from blind_fit import (HIGH, LOW, TIMES, chart, forward_batch,
                       spectrum, starting_point, threadpool_limits)


def pencil_modes(z, times):
    """Estimate signed, potentially closely spaced tones at several pencil ranks."""
    size = len(z)//2
    hankel = np.lib.stride_tricks.sliding_window_view(z, size)
    left, singular, right = np.linalg.svd(hankel[:-1], full_matrices=False)
    high = min(32, np.count_nonzero(singular > singular[0]*1e-12))
    if high < 3:
        return []
    projected = left[:,:high].conj().T @ hankel[1:] @ right[:high].conj().T
    modes = []
    for rank in sorted({min(high, r) for r in (5, 10, 18, 32)}):
        poles = np.linalg.eigvals(projected[:rank,:rank]/singular[None,:rank])
        frequencies = np.angle(poles)/(2*np.pi*(times[1]-times[0]))
        usable = (np.abs(np.log(np.maximum(abs(poles), 1e-100))) < .035)
        usable &= (abs(frequencies) > 1e-6) & (abs(frequencies) <= 3.51)
        frequencies = frequencies[usable]
        if len(frequencies) < 3:
            continue
        basis = np.exp(2j*np.pi*times[:,None]*np.r_[0.,frequencies])
        coeff = np.linalg.lstsq(basis, z, rcond=1e-9)[0]
        choice = np.argsort(-abs(coeff[1:]))[:3]
        f = np.clip(frequencies[choice], -3.5, 3.5)
        # Do not merge opposite directions. Repeated frequencies can describe
        # several physical rotors, so failure to resolve three tones is benign.
        if any(max(abs(np.sort(f)-np.sort(previous[1]))) < .002 for previous in modes):
            continue
        picked = np.exp(2j*np.pi*times[:,None]*np.r_[0., f])
        coef = np.linalg.lstsq(picked, z, rcond=1e-10)[0]
        modes.append((coef[0], f, coef[1:]))
    return modes


def nonuniform_modes(z, times):
    """Fit a free constant and three signed complex exponentials on the real clock."""
    span = times[-1]-times[0]
    if span <= 0:
        return None
    elapsed = times-times[0]
    count = int(np.clip(np.ceil(56*span)+1, 201, 8193))
    grid = np.linspace(-3.5, 3.5, count)
    atoms = np.exp(2j*np.pi*elapsed[:,None]*grid)
    centered = atoms-atoms.mean(axis=0)
    norms = np.maximum(np.linalg.norm(centered,axis=0), 1e-20)
    residual = z-z.mean()
    chosen = []
    for _ in range(3):
        corr = abs(centered.conj().T @ residual)/norms
        corr[abs(grid)*span < .025] = 0
        for f in chosen:
            corr[abs(grid-f)*span < .45] = 0
        if max(corr) == 0:
            return None
        chosen.append(grid[np.argmax(corr)])
        design = np.exp(2j*np.pi*elapsed[:,None]*np.r_[0.,chosen])
        residual = z-design@np.linalg.lstsq(design, z, rcond=1e-12)[0]
    def regress(f):
        design = np.exp(2j*np.pi*elapsed[:,None]*np.r_[0.,f])
        coef = np.linalg.lstsq(design, z, rcond=1e-11)[0]
        return design@coef-z, coef
    def objective(f):
        r, _ = regress(f)
        return np.r_[r.real,r.imag]
    freq = least_squares(objective, chosen, bounds=(-3.5,3.5), max_nfev=45).x
    _, weights = regress(freq)
    return weights[0], freq, weights[1:]*np.exp(-2j*np.pi*times[0]*freq)


def spectral_modes(data, times):
    z = data[:,0]+1j*data[:,1]
    h = (times[-1]-times[0])/(len(times)-1)
    uniform = h > 0 and np.max(abs(np.diff(times)-h)) < 5e-6*h
    pencil = pencil_modes(z, times) if uniform else []
    fourier = spectrum(z) if np.array_equal(times,TIMES) else nonuniform_modes(z,times)
    candidates = ([] if fourier is None else [fourier]) + pencil
    modes = []
    seen = []
    for dc, freq, amplitude in candidates:
        if any(np.max(abs(np.sort(freq)-other)) < .001 for other in seen):
            continue
        seen.append(np.sort(freq))
        modes.append((dc,freq,amplitude))
    return modes


def shared_starts(modes, data, times):
    """Seed two-frequency strata with every singleton position in the stack."""
    z = data[:,0]+1j*data[:,1]
    seen = []
    for _, freq, amplitude in modes:
        select = np.argsort(-abs(amplitude))
        select = [j for j in select if abs(freq[j])*(times[-1]-times[0]) > .02][:2]
        if len(select) != 2:
            continue
        f = freq[select]
        if any(max(abs(np.sort(f)-s)) < .002 for s in seen):
            continue
        seen.append(np.sort(f))
        basis = np.exp(2j*np.pi*times[:,None]*np.r_[0.,f])
        dc, *a = np.linalg.lstsq(basis, z, rcond=1e-11)[0]
        for repeated in (0,1):
            fr = [f[repeated], f[repeated], f[1-repeated]]
            # Opposed phasor contributions can arise from opposite signed
            # wedges on the same angular speed.
            # A nearly cancelled resultant has no lower bound on either
            # individual amplitude. Also probe a fixed interior wedge scale.
            direction = 1. if a[repeated].real >= 0 else -1.
            partial = [.5*a[repeated], 1.5*a[repeated],
                       direction*8*np.exp(.12j), -direction*8*np.exp(-.12j)]
            for component in partial:
                amp = np.array([component, a[repeated]-component, a[1-repeated]])
                # Equal speeds allow different wedge amplitudes and material
                # ordering. Their two physical placements must both be tried.
                orders = ((0,1,2),(0,2,1),(2,0,1)) if amp[0]==amp[1] else permutations(range(3))
                for order in orders:
                    tied = order.index(0), order.index(1)
                    yield starting_point(dc,np.array(fr),amp,order), tied


def wall_proxy(data, times, eps):
    """Estimate which band walls are active from smooth temporal predictions.

    This only changes proposals. Near-wall noise is one way for many of the
    400 rows to be active. Verification always uses the original data.
    """
    span = times[-1]-times[0]
    if eps <= 0 or span <= 0:
        return None
    t = 2*(times-times[0])/span-1
    design = np.polynomial.chebyshev.chebvander(t, min(36, len(np.unique(t))-1))
    quality, best = .31, None
    for degree in (6,9,13,18,25,36):
        basis = design[:,:degree+1]
        residual = data-basis@np.linalg.lstsq(basis,data,rcond=1e-10)[0]
        gap = np.quantile(abs(abs(residual)/eps-1), .85)
        if gap < quality and np.quantile(abs(residual)/eps,.02) > .3:
            quality = gap
            best = data-np.sign(residual)*eps
    return best


def lattice_walls(modes, data, times, eps):
    """Project a two-speed trial onto its integer frequency lattice.

    Refraction creates sums and differences of the rotor frequencies. A
    finite trigonometric fit can estimate the active wall signs. The finite
    truncation supplies no necessary condition or certificate.
    """
    if eps <= 0 or not modes:
        return None
    elapsed = times-times[0]
    z = data[:,0]+1j*data[:,1]
    best = None
    best_metric = float("inf")
    for _, f, amp in modes:
        ids = [i for i in np.argsort(-abs(amp)) if abs(f[i])*elapsed[-1] > .04][:2]
        if len(ids) != 2:
            continue
        seed = f[ids]
        integer = np.array([(i,j) for i in range(-4,5) for j in range(-4,5)
                            if abs(i)+abs(j)<=4])
        def model(freq, observations, weights=1.):
            design = np.exp(2j*np.pi*elapsed[:,None]*(integer@freq))
            weights = np.broadcast_to(weights, observations.shape)
            return design @ np.linalg.lstsq(design*weights[:,None],observations*weights,rcond=1e-10)[0]
        def residual(freq, observations, weights):
            r = (model(freq,observations,weights)-observations)*weights
            return np.r_[r.real,r.imag]
        freq = least_squares(residual,seed,args=(z,1.),bounds=(-3.5,3.5),max_nfev=12).x
        prediction = model(freq,z)
        for _ in range(4):
            outside = z-prediction
            clean = z-eps*(np.sign(outside.real)+1j*np.sign(outside.imag))
            weights = np.minimum(1.,.15*eps/np.maximum(abs(clean-prediction),1e-25))
            freq = least_squares(residual,freq,args=(clean,weights),
                                 bounds=(-3.5,3.5),max_nfev=8).x
            prediction = model(freq,clean,weights)
        miss = np.r_[abs((clean-prediction).real),abs((clean-prediction).imag)]/eps
        metric = float(np.quantile(miss,.90))
        if metric < best_metric and np.quantile(miss,.98)<.65:
            best_metric = metric
            best = np.column_stack((clean.real,clean.imag))
    return best if best_metric < .35 else None


OFFSETS = 1e-22j*np.eye(18)


def fit_rows(x, data, times, rows, evaluations, tied=None, *, wall_signs=None, robust_scale=None):
    times = times[rows]
    target = data[rows].ravel()
    free = np.arange(18) if tied is None else np.delete(np.arange(18), tied[1])
    def expand(v):
        if tied is None:
            return v
        a = np.empty(18)
        a[free] = v
        a[tied[1]] = a[tied[0]]
        return a
    def residual(a):
        error = forward_batch(expand(a)[None,:], times=times)[:,0]-target
        if wall_signs is not None:
            error = error-wall_signs*(wall_signs@error/len(error))
        return error
    def derivative(v):
        j = forward_batch(expand(v)+OFFSETS, times=times).imag/1e-22
        if tied is not None:
            j[:,tied[0]] += j[:,tied[1]]
        if wall_signs is not None:
            j = j-wall_signs[:,None]*(wall_signs@j/len(j))
        return j[:,free]
    solve = least_squares(residual, x[free], jac=derivative, bounds=(LOW[free], HIGH[free]),
                         x_scale="jac", max_nfev=evaluations,
                         loss="linear" if robust_scale is None else "soft_l1",
                         f_scale=1. if robust_scale is None else robust_scale,
                         ftol=5e-14, xtol=5e-14, gtol=1e-13)
    return expand(solve.x)


def wall_polish(x, data, times, eps, tied):
    """Jointly fit the active-wall radius and scanner; independently re-score."""
    if eps <= 0:
        return x
    target = data.ravel()
    rows = np.arange(len(times))
    for _ in range(4):
        r = forward_batch(x[None,:],times=times)[:,0]-target
        magnitude = abs(r)
        if max(magnitude) <= eps:
            break
        variation = abs(magnitude-np.median(magnitude))
        if (np.median(magnitude) < .4*eps or np.quantile(variation,.75) > .6*eps):
            break
        signs = np.where(r>=0.,1.,-1.)
        # Misassigned signs can be identified on the next iteration. Suppress
        # large wrong-wall residuals until the fitted signs agree throughout.
        robust = .04*eps if max(variation) > .45*eps else None
        trial = fit_rows(x,data,times,rows,420,tied,wall_signs=signs,robust_scale=robust)
        actual = forward_batch(trial[None,:],times=times)[:,0]-target
        if max(abs(actual)) >= max(magnitude):
            break
        x = trial
    return x


def minimax(x, data, target=0., steps=24, times=TIMES):
    """Precondition the linear minimax update and generate violated data rows."""
    def residual_at(a):
        return forward_batch(a[None,:], times=times)[:,0]-data
    residual = residual_at(x)
    trust = .05
    ranges = HIGH-LOW
    for _ in range(steps):
        scale = float(np.max(abs(residual)))
        if scale <= target or scale <= 1e-15:
            break
        j = (forward_batch(x+OFFSETS, times=times).imag/1e-22)*ranges
        left, singular, right = np.linalg.svd(j, full_matrices=False)
        if singular[0] == 0:
            break
        stabilized = np.maximum(singular, 1e-10*singular[0])
        transform = right.T/stabilized
        design = left*(singular/stabilized)
        scaled_resid = residual/scale
        change = scale*transform
        bound_scale = np.maximum(abs(change).max(axis=1), 1e-16)
        upper = np.minimum(trust, (HIGH-x)/ranges)/bound_scale
        lower = np.minimum(trust, (x-LOW)/ranges)/bound_scale
        physical = change/bound_scale[:,None]
        cap = np.column_stack([np.vstack([physical,-physical]),np.zeros(36)])
        worst = np.argsort(-abs(scaled_resid))
        active = worst[:32]
        step = None
        for _ in range(14):
            mat = design[active]
            obs = scaled_resid[active]
            rows = np.column_stack([np.vstack([mat,-mat]),-np.ones(2*len(mat))])
            answer = linprog(np.r_[np.zeros(18), 1.], A_ub=np.vstack([rows, cap]),
                             b_ub=np.r_[-obs,obs,upper,lower],
                             bounds=[(None,None)]*18+[(0,None)], method="highs")
            if not answer.success:
                break
            projected = abs(scaled_resid + design @ answer.x[:18])
            worst_pred = float(max(projected))
            step = ranges*(change @ answer.x[:18])
            violated = np.flatnonzero(projected > answer.x[-1]+1e-7)
            if not len(violated):
                break
            worst_new = violated[np.argsort(-projected[violated])[:24]]
            expanded = np.union1d(active, worst_new)
            if len(expanded) == len(active):
                break
            active = expanded
        if step is None or worst_pred >= 1.0-2e-10:
            break
        accepted = False
        for alpha in (1.,.5,.25,.125,.0625):
            trial = np.clip(x+alpha*step, LOW, HIGH)
            errors = residual_at(trial)
            measured = float(np.max(abs(errors)))
            if measured < scale:
                x, residual = trial, errors
                ratio = (1-measured/scale)/(alpha*(1-worst_pred))
                trust = min(.3, trust*1.7) if ratio > .7 and alpha == 1 else trust*.7
                accepted = True
                break
        if not accepted:
            trust /= 8
        if trust < 5e-13:
            break
    return x


def propose(observations, epsilon, progress=None, *, times=TIMES, allow_slow=True):
    """Return an unchecked rational candidate; all eighteen parameters may move."""
    data = np.asarray(observations, dtype=float)
    times = np.asarray(times, dtype=float)
    tol = float(epsilon)
    if (times.shape != (200,) or not np.isfinite(times).all() or data.shape != (200,2)
            or not np.isfinite(data).all() or not np.isfinite(tol) or tol < 0):
        raise ValueError("expected 200 finite positions and a nonnegative tolerance")
    if not np.any(data != data[0]):
        return None
    order = np.argsort(times, kind="stable")
    data, times = data[order], times[order]
    # A coprime stride spreads the screening rows through the record. The
    # order is sorted before tracing; all 200 times are used for scoring.
    small = np.sort((np.arange(41)*67)%200)
    medium = np.sort((np.arange(83)*67)%200)
    full = np.arange(200)
    target = data.ravel()
    def score(x):
        return float(max(abs(forward_batch(x[None,:], times=times)[:,0]-target)))
    def candidate(x):
        if score(x) <= tol:
            _, good = forward_batch(x[None,:], check_physical=True, times=times)
            if good[0]:
                return chart(x)
        return None
    limits = threadpool_limits(limits=1) if threadpool_limits else nullcontext()
    def search(starts, fitted_data):
        ranked = []
        for start,tied in starts:
            try:
                x = fit_rows(start, fitted_data, times, small, 35, tied)
                ranked.append((score(x),x,tied))
                if result := candidate(x):
                    return result
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
        ranked.sort(key=lambda item:item[0])
        finalists = []
        for _, start, tied in ranked[:8]:
            try:
                x = fit_rows(start, fitted_data, times, medium, 95, tied)
                finalists.append((score(x), x, tied))
                if result := candidate(x):
                    return result
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
        for _, start, tied in sorted(finalists, key=lambda item:item[0])[:4]:
            try:
                x = fit_rows(start, fitted_data, times, full, 650, tied)
                if result := candidate(x):
                    return result
                x = wall_polish(x,data,times,tol,tied)
                if result := candidate(x):
                    return result
                x = minimax(x, target, target=tol*(1-2e-8), times=times)
                x = wall_polish(x,data,times,tol,None)
                if progress:
                    progress("all-row minimax", score(x))
                if result := candidate(x):
                    return result
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
        return None
    with limits, np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        if allow_slow:
            from boundary_fit_slow import propose as slow_proposal
            try:
                if result := slow_proposal(data,tol,times=times):
                    return result
            except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                pass
        proxy = wall_proxy(data,times,tol)
        for fitting in ([proxy, data] if proxy is not None else [data]):
            modes = spectral_modes(fitting,times)
            free = ((starting_point(dc, f, a, order),None) for dc,f,a in modes
                    for order in permutations(range(3)))
            if result := search(free, fitting):
                return result
            if fitting is data and proxy is None:
                deconvolved = lattice_walls(modes,data,times,tol)
                if deconvolved is not None:
                    if result := search(shared_starts(modes,deconvolved,times), deconvolved):
                        return result
            if result := search(shared_starts(modes,fitting,times), fitting):
                return result
    return None
