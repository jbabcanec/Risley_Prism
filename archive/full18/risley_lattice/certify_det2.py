"""SECOND-ORDER deterministic certificates (worst-case, zero statistics).
Same assumptions as certify_det (A-data, A-fp, A-libm, A-blas, certified
physical branch margins over the box); a sharper argument.

Why a second order is needed (measured on the battery, 2026-09-06). The
first-order certificate encloses the Jacobian over the box X and bounds
the contraction defect by |C| |J_rad|. That product of absolute values
discards the cancellation encoded in C J(x) = I: when the Jacobian
variation across X is mostly "J times a small relative deformation", the
true defect C dJ is tiny while |C||dJ| is up to kappa ~ 5e5 times larger
(3e2-1e4 measured). A second loss: the defect was measured in the plain
max-row-sum norm although the box is anisotropic over ten orders of
magnitude; the correct contraction norm for a box with radii r is the
r-weighted one, beta_r = max_j sum_k K_jk r_k / r_j (any positive diagonal
weighting is admissible in the Neumann/Banach argument -- Lean
enclosure_bound is norm-generic).

Mathematics. Scaled error delta = (theta - x)/RG, box B = {|delta| <= r}.
Let J = dF/dtheta_s at x (true; fp enclosure (Jsm, Jsr)), C any matrix
(pinv of Jsm), E0 = C J - I. Let H_mid be ANY reference matrix for the
scaled Hessian (the fp midpoint of the point run) and H_rad a certified
bound on |H(zeta) - H_mid| for every zeta in B (box run of forward_iv2;
midpoints are radius-independent so both runs share H_mid exactly).

For x in B, the mean-value theorem on each gradient component gives
    d_k f_i(x) = d_k f_i(0) + sum_l x_l H_mid,ikl + rho_ik(x),
    |rho_ik(x)| <= sum_l |x_l| H_rad,ikl.                              (1)

ENCLOSURE. If theta* in B and |y - F(theta*)| <= eta: integrating (1)
along [0, delta*],
    F(theta*) - F(x) = J delta* + 1/2 Q(delta*) + rho^,
    Q_i = sum_kl delta*_k delta*_l H_mid,ikl,
    |rho^_i| <= 1/2 sum_k |delta*_k| sum_l |delta*_l| H_rad,ikl,
so with num = |C(F(x)-y)| + eta rowsum|C| and G_jkl = sum_i C_ji H_mid,ikl
(an EXACT product -- A-blas rounding only; this is where the cancellation
is kept):
    |delta*| <= Phi(|delta*|),
    Phi(d) = num + |E0| d + 1/2 (|G|[d] + |C| (H_rad[d])) d,          (2)
where |G|[d]_jk = sum_l |G_jkl| d_l and (H_rad[d])_ik = sum_l H_rad,ikl d_l.
Phi is monotone. With K(r) = |E0| + |G|[r] + |C|(H_rad[r]) one has
Phi(d) <= num + K d for d <= r, so if the LINEAR map has its fixed point
d_lin = (I-K)^-1 num <= r (exists when beta_r(K) < 1), then |delta*| <=
d_lin and the downward iteration d <- Phi(d) from d_lin yields valid,
ever tighter bounds (every iterate valid: |delta*| <= Phi(|delta*|) <=
Phi(d) <= d).

INJECTIVITY (exclusion box). For a, b in B, integrating (1) along [b, a]
with m = (delta_a + delta_b)/2, |m| <= r:
    F(a) - F(b) = (J + H_mid[m] + rho-bar) (delta_a - delta_b),
    |rho-bar_ik| <= sum_l r_l H_rad,ikl,
so F(a) = F(b) forces |Delta| <= K(r) |Delta| with the same K, and
beta_r(K) < 1 forces Delta = 0: no second explanation of the data in B.

Everything else (eps-inflation search, exclusion chain, eta*, dichotomy,
constructive ambiguity) is unchanged: the search is heuristic, the rigor
lives in the final evaluated (r, K, d) triple.
"""
import numpy as np

from .ivx import MarginError, mm_slop, rnd, U, _up
from .model import DT, N_PAR, RG
from .fmodel import forward_iv2

INFLATE = 3.0
GROW = 5.0
R_MIN = 1e-13
R_MAX = 0.25
_KU = 1.0 + 4.0 * N_PAR * U          # rounding cover for an 18-term sum


def beta_weighted(Kmat, r):
    """Contraction bound in the r-weighted max norm (certified upward)."""
    return float(_up(np.max((Kmat * r[None, :]).sum(axis=1) / r)
                     * (1.0 + 64.0 * U)))


def _finite_scalar(value, name, *, positive=False):
    """Validate a real scalar before numerical work or interval arithmetic."""
    raw = np.asarray(value)
    if raw.ndim != 0 or raw.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a finite real scalar')
    value = float(raw)
    if not np.isfinite(value) or (value <= 0 if positive else value < 0):
        qualifier = 'positive' if positive else 'nonnegative'
        raise ValueError(f'{name} must be a finite {qualifier} real scalar')
    return value


def _validated_inputs(x18, pattern, smask, time_limit):
    """Bind both point and box evaluations to one explicit sampled record."""
    if np.iscomplexobj(x18) or np.iscomplexobj(pattern):
        raise ValueError('Center and pattern must be real')
    try:
        x18 = np.array(x18, dtype=np.float64, copy=True)
        pattern = np.asarray(pattern, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError('Expected a finite 18-vector and finite (n, 2) pattern') from error
    if x18.shape != (N_PAR,) or not np.isfinite(x18).all():
        raise ValueError('Center must be a finite 18-vector')
    if (pattern.ndim != 2 or pattern.shape[1] != 2 or len(pattern) == 0
            or not np.isfinite(pattern).all()):
        raise ValueError('Pattern must be a nonempty finite (n, 2) array')
    n_points = len(pattern)
    if smask is None:
        smask = np.ones(n_points, dtype=bool)
    else:
        raw_mask = np.asarray(smask)
        if (raw_mask.shape != (n_points,) or raw_mask.dtype.kind not in 'biuf'
                or not np.isfinite(raw_mask).all()
                or not np.isin(raw_mask, (0, 1)).all()):
            raise ValueError('Sample mask must have shape (n,) and boolean or 0/1 values')
        smask = raw_mask.astype(bool, copy=True)
        if not smask.any():
            raise ValueError('Sample mask must retain at least one observation')
    duration = n_points * DT if time_limit is None else time_limit
    duration = _finite_scalar(duration, 'time_limit', positive=True)
    step = duration / n_points
    if not np.isfinite(step) or step <= 0:
        raise ValueError('Sample spacing must be finite and positive')
    times = np.arange(0, duration, step)[:n_points]
    if len(times) != n_points or not np.isfinite(times).all():
        raise ValueError('time_limit does not produce the requested finite sample grid')
    grid = {'n_points': n_points, 'time_limit': duration, 'dt': step,
            'start_time': 0.0, 'last_sample_time': float(times[-1]),
            'timestamp_convention': 'numpy.arange(0, time_limit, time_limit/n_points)[:n_points]'}
    scope = {'total_samples': n_points, 'retained_samples': int(smask.sum()),
             'all_samples': bool(smask.all()),
             'retained_indices': np.flatnonzero(smask).tolist(),
             'claim': 'retained sampled observations only'}
    return x18, pattern, smask, grid, scope


def _with_scope(core, result):
    """Report the exact grid and mask without strengthening a local claim."""
    result['grid'] = dict(core['grid'])
    result['sample_scope'] = dict(core['sample_scope'])
    result['sample_scope']['retained_indices'] = list(core['sample_scope']['retained_indices'])
    return result


def _core2(x18, pattern, smask, preconditioner='pinv', *, time_limit=None):
    """eta-independent quantities from the point run: preconditioner,
    residual term, E0, and the exact product G = C H_mid."""
    x18, pattern, smask, grid, scope = _validated_inputs(x18, pattern, smask, time_limit)
    y = pattern.reshape(-1).astype(np.float64)
    mkeep = int(2 * smask.sum())
    try:
        Fm, Fr, Jm, Jr, Hm, Hr, _ = forward_iv2(
            x18, np.zeros(N_PAR), n_points=grid['n_points'],
            time_limit=grid['time_limit'], smask=smask)
    except MarginError as e:
        return {'err': f'point-run margin: {e}', 'grid': grid, 'sample_scope': scope}
    rmask = np.repeat(smask, 2)
    rm = (Fm - y)[rmask]
    rr = rnd(rm, Fr[rmask])
    Jsm = Jm[rmask] * RG[None, :]
    Jsr = Jr[rmask] * RG[None, :]
    preconditioner_info=None
    if isinstance(preconditioner,str) and preconditioner=='pinv':
        C = np.linalg.pinv(Jsm)
    elif isinstance(preconditioner,str) and preconditioner=='minimax':
        from .minimax import minimax_left_inverse
        C,_,preconditioner_info=minimax_left_inverse(Jsm)
    else:
        C=np.asarray(preconditioner,dtype=float)
        if C.shape!=(N_PAR,mkeep) or not np.isfinite(C).all():
            raise ValueError('Invalid certificate preconditioner')
    Cabs = np.abs(C)
    mk = 1.0 + 4.0 * mkeep * U
    l1C = _up(Cabs.sum(axis=1) * mk)
    base = _up(np.abs(C @ rm) + mm_slop(Cabs, np.abs(rm), mkeep)
               + Cabs @ rr * mk)
    Em = C @ Jsm - np.eye(N_PAR)
    E0 = _up(np.abs(Em) + Cabs @ Jsr * mk + mm_slop(Cabs, np.abs(Jsm), mkeep)
             + 8.0 * U * (np.abs(Em) + 1.0))
    S2 = RG[None, :, None] * RG[None, None, :]
    Hs = Hm[rmask] * S2                                  # reference matrix
    Hs_abs = np.abs(Hs)
    M = Hs.shape[0]
    G = (C @ Hs.reshape(M, N_PAR * N_PAR)).reshape(N_PAR, N_PAR, N_PAR)
    Gabs = _up(np.abs(G) + mm_slop(Cabs, Hs_abs.reshape(M, -1), mkeep)
               .reshape(N_PAR, N_PAR, N_PAR))
    return {'C': C, 'Cabs': Cabs, 'l1C': l1C, 'base': base, 'E0': E0,
            'Gabs': Gabs, 'Hs_abs': Hs_abs, 'S2': S2, 'mkeep': mkeep,
            'rmask': rmask, 'smask': smask, 'x18': np.asarray(x18, float),
            'preconditioner_info':preconditioner_info,
            'grid': grid, 'sample_scope': scope}


def _box_K(core, r):
    """Contraction matrix K(r) = |E0| + |G|[r] + |C|(H_rad[r]) on the box
    with scaled radii r, its weighted beta, the box Hessian radius (for the
    quadratic tightening) and the certified margins. Raises MarginError."""
    x18, smask = core['x18'], core['smask']
    _, _, _, _, _, Hr, marg = forward_iv2(
        x18, np.asarray(r) * RG, n_points=core['grid']['n_points'],
        time_limit=core['grid']['time_limit'], smask=smask)
    Hs_rad = _up(Hr[core['rmask']] * core['S2'] * (1.0 + 4.0 * U)
                 + 4.0 * U * core['Hs_abs'])
    Hrr = _up((Hs_rad @ r) * _KU)                        # (M, K)
    P = _up(core['Cabs'] @ Hrr * (1.0 + 4.0 * core['mkeep'] * U))
    Gr = _up((core['Gabs'] @ r) * _KU)                   # (K, K)
    Kmat = _up(core['E0'] + Gr + P)
    return Kmat, beta_weighted(Kmat, r), Hs_rad, marg


def _dlin(num, Kmat, beta_r, r):
    """Fixed point of the linear map d = num + K d, iterated downward from
    the r-weighted uniform bound (every iterate valid)."""
    top = _up(float(np.max(num / r)) / (1.0 - beta_r))
    d = _up(r * top)
    for _ in range(60):
        d = _up((num + (Kmat @ d) * (1.0 + 80.0 * U)) * (1.0 + 8.0 * U))
    return d


def _phi(core, num, d, Hs_rad):
    """One certified (upward-rounded) application of the quadratic
    enclosure map Phi of eq. (2)."""
    Cabs, Gabs, E0 = core['Cabs'], core['Gabs'], core['E0']
    mk = 1.0 + 4.0 * core['mkeep'] * U
    Gd = _up((Gabs @ d) * _KU)
    Pd = _up(Cabs @ _up((Hs_rad @ d) * _KU) * mk)
    return _up((num + (E0 @ d) * (1.0 + 80.0 * U)
                + 0.5 * ((Gd + Pd) @ d) * (1.0 + 80.0 * U))
               * (1.0 + 8.0 * U))


def _tighten(core, num, d, Hs_rad):
    """Downward iteration of Phi from a valid start d (Phi(d) <= d)."""
    for _ in range(60):
        d_new = np.minimum(d, _phi(core, num, d, Hs_rad))   # both valid
        if np.all(d_new >= d * (1.0 - 1e-6)):
            return d_new
        d = d_new
    return d


def _eval_box(core, r):
    """Certified box evaluation, or None if a physical margin fails."""
    try:
        Kmat, beta_r, Hs_rad, marg = _box_K(core, r)
    except MarginError:
        return None
    return {'K': Kmat, 'beta_r': beta_r, 'Hs_rad': Hs_rad, 'marg': marg}


def _certify_at2(core, eta, grow=True, r_seed=None):
    """Closed second-order certificate at data-error level eta, or
    ok=False. The SEARCH (eps-inflation seeded by the decoupled enclosure,
    grown by the image Phi(r), shrunk when the nonlinear part alone
    exceeds the box) is heuristic; the rigor is the final evaluated
    (r, K, d) triple: Phi(r) <= r closes the enclosure, beta_r(K) < 1
    gives injectivity. grow=False skips the exclusion chain."""
    num = _up(core['base'] + eta * core['l1C'])
    f = INFLATE
    r = np.maximum(f * num, R_MIN)
    if r_seed is not None:                   # search hint only
        r = np.maximum(np.maximum(r_seed, R_MIN), 1.05 * num)
        f = 1.2
    closed = None
    last_excess = float('nan')
    for _ in range(40):
        ev = _eval_box(core, r)
        if ev is None:                            # margin: box too big
            r = r * 0.5
            f = 1.0 + (f - 1.0) * 0.5
            continue
        phi_r = _phi(core, num, r, ev['Hs_rad'])
        if np.all(phi_r <= r):
            d = _tighten(core, num, phi_r, ev['Hs_rad'])
            closed = (r, d, ev)
            break
        excess = float(np.max((phi_r - num) / r))
        last_excess = excess
        if excess >= 1.0:                          # beyond the fold
            r = r * 0.6
            f = 1.0 + (f - 1.0) * 0.5
        else:
            r = np.maximum(r, f * phi_r)
            f = 1.0 + (f - 1.0) * 0.7
    if closed is None:
        return _with_scope(core, {'ok': False, 'eta': eta, 'order': 2,
                'reason': 'second-order certificate cannot close at the '
                          f'eta-implied uncertainty scale (last nonlinear '
                          f'excess {last_excess:.2f})'})
    r_x, d_tight, ev = closed
    r_close = r_x.copy()                  # the box with Phi(r) <= r
    # injectivity: on the closing box, else on the tight enclosure box
    beta_x, marg_x = ev['beta_r'], ev['marg']
    if beta_x >= 1.0:
        ev_d = _eval_box(core, np.maximum(d_tight, R_MIN))
        if ev_d is None or ev_d['beta_r'] >= 1.0:
            return _with_scope(core, {'ok': True, 'r_x': None, 'r_close': r_close,
                    'rho_inj': 0.0, 'beta': beta_x, 'b': _up(d_tight * RG),
                    'b_scaled': d_tight, 'closed': True,
                    'injective': False, 'margins': marg_x, 'eta': eta,
                    'order': 2,
                    'reason': 'enclosure only: no contractive box'})
        r_x, beta_x, marg_x = np.maximum(d_tight, R_MIN),             ev_d['beta_r'], ev_d['marg']
    if grow:
        r_prev = r_x
        while float(np.max(r_prev)) < R_MAX:
            r_try = GROW * r_prev
            ev = _eval_box(core, r_try)
            if ev is None or ev['beta_r'] >= 1.0:
                break
            if not np.all(_phi(core, num, r_try, ev['Hs_rad']) <= r_prev):
                break
            r_x, beta_x, marg_x = r_try, ev['beta_r'], ev['marg']
            r_prev = r_try
    return _with_scope(core, {'ok': True, 'r_x': r_x, 'r_close': r_close,
            'rho_inj': float(np.min(r_x)), 'beta': beta_x,
            'b': _up(d_tight * RG), 'b_scaled': d_tight, 'closed': True,
            'injective': True, 'margins': marg_x, 'eta': eta, 'order': 2,
            'reason': ''})


def certify_det2(x18, pattern, eta, smask=None, *, preconditioner='pinv',
                 time_limit=None):
    """Second-order deterministic per-parameter bounds + certified
    exclusion box at data-error level eta. Same return dict as
    certify_det (plus order=2). Optional preconditioner='minimax' proposes
    an L1-optimal inverse for bounded noise. Its finite solver error is
    validated through E0 just like any other approximate inverse; the
    original pseudoinverse remains the default.

    Samples use the forward model's zero-origin uniform arange grid, with
    duration time_limit (default len(pattern)*DT, i.e. the 20 Hz clock).
    Returned grid/sample_scope metadata also accompanies a failed check.
    Bounds remain conditional on a compatible truth lying in the certified
    box; a closing check does not establish global recovery or existence."""
    eta = _finite_scalar(eta, 'eta')
    core = _core2(x18, pattern, smask, preconditioner=preconditioner,
                  time_limit=time_limit)
    if 'err' in core:
        return _with_scope(core, {'ok': False, 'reason': core['err'], 'eta': eta, 'order': 2})
    return _certify_at2(core, eta)


def _validated_search_bounds(lo, hi, steps):
    lo = _finite_scalar(lo, 'lo', positive=True)
    hi = _finite_scalar(hi, 'hi', positive=True)
    if hi < lo or not np.isfinite(hi / lo):
        raise ValueError('Search requires lo <= hi and a finite hi/lo ratio')
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or steps < 0:
        raise ValueError('steps must be a nonnegative integer')
    return lo, hi, int(steps)


def bisect_eta2(core, lo=1e-12, hi=1e-1, steps=12, grow=True):
    """Certified geometric bisection of the largest closing data-error
    level. Each probe is an independent certificate; the previous closing
    box, rescaled, seeds the next probe's search (hint only).
    Returns (eta, cert) of the largest closing probe, or (None, fail)."""
    lo, hi, steps = _validated_search_bounds(lo, hi, steps)
    c_lo = _certify_at2(core, lo, grow=grow)
    if not c_lo['ok']:
        return None, c_lo
    best = (lo, c_lo)
    seed = c_lo['r_close'] * (hi / lo)
    c_hi = _certify_at2(core, hi, grow=grow, r_seed=seed)
    if c_hi['ok']:
        return hi, c_hi
    a, b = lo, hi
    for _ in range(steps):
        product = a * b
        m = (float(np.sqrt(product)) if np.isfinite(product) and product > 0
             else float(np.exp((np.log(a) + np.log(b)) / 2)))
        seed = best[1]['r_close'] * (m / best[0])
        c_m = _certify_at2(core, m, grow=grow, r_seed=seed)
        if c_m['ok']:
            a, best = m, (m, c_m)
        else:
            b = m
    return best


def certify_eta_max2(x18, pattern, smask=None, lo=1e-12, hi=1e-1,
                     steps=12, *, preconditioner='pinv', time_limit=None):
    """Search for a large confirmed data-error level eta* (second-order).
    Every probe independently verified. Returns (eta_star, cert) or
    (None, failure_dict). Search failure is not an upper bound on what
    another box/preconditioner or proof could certify. The sample grid and
    local scope are the same as certify_det2; 0 < lo <= hi and integer
    steps >= 0 are required."""
    lo, hi, steps = _validated_search_bounds(lo, hi, steps)
    core = _core2(x18, pattern, smask, preconditioner=preconditioner,
                  time_limit=time_limit)
    if 'err' in core:
        return None, _with_scope(core, {'ok': False, 'reason': core['err'], 'order': 2})
    return bisect_eta2(core, lo, hi, steps, grow=True)
