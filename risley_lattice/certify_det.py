"""DETERMINISTIC certificates: worst-case, analytically derived, zero
statistics. Replaces the 3-sigma/Fisher machinery of certify.py with a
validated-numerics argument. Every quantity below is a certified outward
bound under the stated deterministic assumptions (ivx module docstring:
A-fp, A-libm, A-blas) plus ONE physical assumption:

  A-data  per-sample data error is bounded: |y_i - F_i(theta*)| <= eta on
          every retained sample (sensor quantization/calibration for real
          data; the certified arithmetic floor of the generator for
          synthetic data). No distribution is assumed -- eta is a hard
          worst-case bound.

Mathematics (exact, proof in the paper's rewritten error section):

  Let X = { theta : |theta_j - x18_j| <= r_j * RG_j } (an ANISOTROPIC box,
  scaled radii r_j) and let [J](X) be a certified interval enclosure of
  the Jacobian over X (fmodel.forward_iv, row-wise mean-value theorem).
  Pick ANY matrix C (here: pinv of the scaled midpoint Jacobian -- C
  needs no rigor of its own). Write E = C [J_s](X) - I, an interval
  matrix with certified magnitude bound |E| <= Eabs,
  beta = || Eabs ||_inf.

  (i)  INJECTIVITY. If beta < 1 then F restricted to the retained samples
       is injective on X: for a != b in X, row-wise MVT gives
       F(a) - F(b) = Jt (a - b) with Jt in [J](X); C Jt = I + E is
       invertible, so F(a) = F(b) forces a = b. Consequence: the data
       admits NO second explanation inside X -- a certified exclusion
       zone of scaled radius rho around the estimate.

  (ii) ENCLOSURE. If additionally theta* in X, then with r = F(x18) - y
       (certified interval) and |eps| <= eta:
           delta_s = -C(r + eps) - E delta_s   (scaled error vector)
       hence componentwise
           |delta_s| <= num + Eabs |delta_s|,
           num = |C r| + eta * rowsum|C|,
       and any d >= num + Eabs d is a valid componentwise bound. Iterating
       downward from the uniform bound max(num)/(1-beta) gives tight
       per-parameter deterministic bounds b = d * RG. No probability: the
       bound holds for EVERY noise realization within eta, EVERY point of
       the enclosure -- coverage is 1 by construction, or an assumption is
       false.

  (iii) DICHOTOMY. Unconditionally: either |x18 - theta*| <= b
       componentwise, or theta* lies outside X -- i.e. every alternative
       explanation differs by more than r_j*RG_j in some parameter, which
       is exactly the quantitative ambiguity statement the failure
       certificates exhibit constructively (certify_ambiguity).

  (iv) BOX SHAPING AND CHAINING. The box shape is found by eps-inflation
       (r proportional to the enclosure d itself: tiny radii along the
       t-amplified speed directions, large along the weak d_W/gap
       directions) -- the SEARCH for r is heuristic, the rigor lives
       entirely in the final evaluated (r, d, beta) triple. The exclusion
       box is then grown outward in a verified chain: if X(r') with
       r' > r certifies d' <= r componentwise, then theta* in X(r')
       implies theta* in X(r), so the tight bounds d apply under the
       larger hypothesis. certify_det reports the largest chained
       exclusion box r_x and the tightest chained bounds b.

  The certificate is path-independent: nothing above references how x18
  was produced.
"""
import numpy as np

from .ivx import MarginError, mm_slop, rnd, U, _up
from .model import N_PAR, RG
from .fmodel import forward_iv

def _residual_interval(x18, y, smask):
    Fm, Fr, Jm, Jr, marg = forward_iv(x18, np.zeros(N_PAR), smask=smask)
    rmask = np.repeat(smask, 2)
    rm = (Fm - y)[rmask]
    rr = rnd(rm, Fr[rmask])
    return rm, rr, Jm[rmask], marg


def _box_E(C, Cabs, x18, r_scaled, smask, mkeep):
    """Certified Eabs >= |C [J_s](X) - I| elementwise over the anisotropic
    box with scaled radii r_scaled (vector or scalar). Raises MarginError
    if a branch assumption fails over X."""
    _, _, Jm, Jr, marg = forward_iv(x18, np.asarray(r_scaled) * RG,
                                    smask=smask)
    rmask = np.repeat(smask, 2)
    Jsm = Jm[rmask] * RG[None, :]
    Jsr = Jr[rmask] * RG[None, :]
    Em = C @ Jsm - np.eye(N_PAR)
    Eabs = _up((np.abs(Em)
                + Cabs @ Jsr * (1.0 + 4.0 * mkeep * U)
                + mm_slop(Cabs, np.abs(Jsm), mkeep)
                + 8.0 * U * (np.abs(Em) + 1.0)))
    beta = float(_up(np.max(Eabs.sum(axis=1)) * (1.0 + 64.0 * U)))
    return Eabs, beta, marg


def _dbound(num, Eabs, beta):
    """Componentwise bound: smallest verified d with d >= num + Eabs d,
    iterated downward from the uniform bound (every iterate is valid)."""
    rho_hat = _up(float(np.max(num)) / (1.0 - beta))
    d = np.full(N_PAR, rho_hat)
    for _ in range(60):
        d = _up((num + (Eabs @ d) * (1.0 + 80.0 * U)) * (1.0 + 8.0 * U))
    return d


INFLATE = 3.0          # eps-inflation factor (search heuristic only)
GROW = 5.0             # exclusion-box growth factor per chain step
R_MIN = 1e-13          # scaled radius floor (avoid degenerate boxes)
R_MAX = 3e-3           # scaled radius cap for the exclusion chain


def _try_box(C, Cabs, num, x18, r, smask, mkeep):
    """Evaluate one certified (r, d, beta, margins) triple; None if the
    box is not contractive or a branch margin fails over it."""
    try:
        Eabs, beta, marg = _box_E(C, Cabs, x18, r, smask, mkeep)
    except MarginError:
        return None
    if beta >= 1.0:
        return None
    return _dbound(num, Eabs, beta), beta, marg


def _certify_core(x18, pattern, smask):
    """Precompute everything eta-independent (point run, preconditioner,
    residual term). Returns a dict, or {'err': reason}."""
    y = pattern.reshape(-1).astype(np.float64)
    smask = np.asarray(smask, dtype=bool)
    mkeep = int(2 * smask.sum())
    try:
        rm, rr, Jm0, _ = _residual_interval(x18, y, smask)
    except MarginError as e:
        return {'err': f'point-run margin: {e}'}
    C = np.linalg.pinv(Jm0 * RG[None, :])
    Cabs = np.abs(C)
    l1C = _up(Cabs.sum(axis=1) * (1.0 + 4.0 * mkeep * U))
    base = _up(np.abs(C @ rm) + mm_slop(Cabs, np.abs(rm), mkeep)
               + Cabs @ rr * (1.0 + 4.0 * mkeep * U))
    return {'C': C, 'Cabs': Cabs, 'l1C': l1C, 'base': base,
            'mkeep': mkeep, 'smask': smask, 'x18': np.asarray(x18, float)}


def _certify_at(core, eta, grow=True):
    """Closed certificate at data-error level eta, or ok=False.
    grow=False skips the exclusion-chain growth and reports the beta of
    the tight closing box (used by the hardware formula sheet, where the
    grown box's near-limit beta would poison the affine eta* model).

    eps-inflation seeded by the DECOUPLED enclosure num, which already
    has the correct anisotropy (tiny along the t-amplified speeds, wide
    along weak d_W/gap directions); a uniform seed poisons the speed
    components through the E-coupled fixed point and never closes.
    Monotone per-component growth; back off and dampen if the box loses
    contraction. The search is heuristic -- rigor lives in the final
    evaluated triple."""
    C, Cabs, mkeep = core['C'], core['Cabs'], core['mkeep']
    x18, smask = core['x18'], core['smask']
    num = _up(core['base'] + eta * core['l1C'])
    d, beta, marg = num, float('nan'), None
    closed = None
    f = INFLATE
    r = np.maximum(f * num, R_MIN)
    for _ in range(24):
        got = _try_box(C, Cabs, num, x18, r, smask, mkeep)
        if got is None:
            r = r * 0.5                       # overshot: back off, dampen
            f = 1.2
            continue
        d, beta, marg = got
        if np.all(d <= r):
            closed = (r, d, beta, marg)
            break
        r = np.maximum(r, f * d)
    if closed is None:
        return {'ok': False, 'eta': eta,
                'reason': 'nonlinearity at the eta-implied uncertainty '
                          f'scale (last beta {beta:.2f}): deterministic '
                          'linearized certificate cannot close'}

    # verified chain: grow the exclusion box while its enclosure still
    # lands inside the previous box (so the tight bounds keep applying)
    r_x, d_tight, beta_x, marg_x = closed
    if not grow:
        return {'ok': True, 'r_x': r_x, 'rho_inj': float(np.min(r_x)),
                'beta': beta_x, 'b': d_tight * RG, 'b_scaled': d_tight,
                'closed': True, 'margins': marg_x, 'eta': eta,
                'reason': ''}
    r_prev = r_x
    while float(np.max(r_prev)) < R_MAX:
        r_try = GROW * r_prev
        got = _try_box(C, Cabs, num, x18, r_try, smask, core['mkeep'])
        if got is None or not np.all(got[0] <= r_prev):
            break
        r_x, beta_x, marg_x = r_try, got[1], got[2]
        r_prev = r_try
    return {'ok': True, 'r_x': r_x, 'rho_inj': float(np.min(r_x)),
            'beta': beta_x, 'b': d_tight * RG, 'b_scaled': d_tight,
            'closed': True, 'margins': marg_x, 'eta': eta, 'reason': ''}


def certify_det(x18, pattern, eta, smask=None):
    """Deterministic per-parameter bounds + certified exclusion box at
    data-error level eta (assumption A-data).

    Returns dict:
      ok        closed certificate established
      r_x       scaled radii of the largest chained exclusion box: no
                second explanation of the data exists within
                x18 +- r_x*RG (componentwise), certified
      rho_inj   min(r_x): the weakest scaled exclusion radius
      beta      contraction bound on the exclusion box
      b         per-parameter ABSOLUTE bounds, valid whenever theta* lies
                in the exclusion box (chained to the tightest closed box)
      b_scaled  b / RG
      closed    True for every ok certificate (enclosure inside its box)
      margins   certified physical branch margins over the exclusion box
      eta       the assumed data-error bound (echo)
      reason    on ok=False, why
    """
    if smask is None:
        smask = np.ones(len(pattern), dtype=bool)
    core = _certify_core(x18, pattern, smask)
    if 'err' in core:
        return {'ok': False, 'reason': core['err'], 'eta': eta}
    return _certify_at(core, eta)


def certify_eta_max(x18, pattern, smask=None, lo=1e-12, hi=1e-5, steps=10):
    """Bisect for the largest data-error level the deterministic
    certificate can close at -- the linearization-validity noise
    threshold eta* of this instance. Every probe is independently
    verified, so the returned (eta_star, cert) pair is rigorous even
    though the bracketing search is heuristic.

    Returns (eta_star, cert_at_eta_star) or (None, failure_dict)."""
    if smask is None:
        smask = np.ones(len(pattern), dtype=bool)
    core = _certify_core(x18, pattern, smask)
    if 'err' in core:
        return None, {'ok': False, 'reason': core['err']}
    best = None
    c_lo = _certify_at(core, lo)
    if not c_lo['ok']:
        return None, c_lo
    best = (lo, c_lo)
    c_hi = _certify_at(core, hi)
    if c_hi['ok']:
        return hi, c_hi
    a, b = lo, hi
    for _ in range(steps):
        m = np.sqrt(a * b)              # geometric bisection
        c_m = _certify_at(core, m)
        if c_m['ok']:
            a, best = m, (m, c_m)
        else:
            b = m
    return best


def certify_ambiguity(theta_alt, pattern, eta, smask=None):
    """Constructive non-identifiability: certify that theta_alt reproduces
    the retained data within eta. If it does, NO method can distinguish
    the generating system from theta_alt at data-error level eta -- a
    deterministic impossibility statement (the alternative may be found by
    any means; only this certified inequality matters).

    Returns (ambiguous, certified_sup_deviation)."""
    y = pattern.reshape(-1).astype(np.float64)
    n_pts = len(pattern)
    if smask is None:
        smask = np.ones(n_pts, dtype=bool)
    smask = np.asarray(smask, dtype=bool)
    try:
        Fm, Fr, _, _, _ = forward_iv(theta_alt, np.zeros(N_PAR),
                                     smask=smask)
    except MarginError as e:
        return False, float('inf')
    rmask = np.repeat(smask, 2)
    dev = _up(np.abs((Fm - y)[rmask]) + Fr[rmask])
    sup = float(np.max(dev))
    return sup <= eta, sup


def data_floor(theta_true, pattern, smask=None):
    """Certified bound on |y - F(theta_true)| over retained samples: the
    measured arithmetic floor of the data generator, used to VALIDATE an
    assumed eta on synthetic batteries (never to replace the assumption)."""
    y = pattern.reshape(-1).astype(np.float64)
    n_pts = len(pattern)
    if smask is None:
        smask = np.ones(n_pts, dtype=bool)
    smask = np.asarray(smask, dtype=bool)
    Fm, Fr, _, _, _ = forward_iv(theta_true, np.zeros(N_PAR), smask=smask)
    rmask = np.repeat(smask, 2)
    return float(np.max(_up(np.abs((Fm - y)[rmask]) + Fr[rmask])))
