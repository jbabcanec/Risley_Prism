"""Legacy hardware diagnostics, not a decision for an actual observation.

hardware_verdict always returns UNRESOLVED. Historical SOLVED/IMPOSSIBLE
labels conflated conditional local bounds, common-data minimax constructions,
and full-prior decisions for the supplied record. Their numeric formulas are
retained for comparison, with those scopes explicitly separated.

A local affine sheet b(eps)=(A+eps*B)*RG bounds compatible truths only when
they lie in its certified local box. It does not exclude exterior branches
or prove compatibility. A caller-supplied sheet is not authenticated here.

A two-point minimax construction with |F(a)-F(b)|<=2*eps concerns a common
observation such as (F(a)+F(b))/2. It does not show that both endpoints are
within eps of the actual supplied record. Actual-record impossibility needs
both endpoints independently checked against that record and a native
coordinate separation greater than twice its requested tolerance.

The legacy pair frontier additionally has an unresolved factor-two derivation
issue (experiments/ANALYTIC_IMPOSSIBILITY_MAP.md, section 5.5), lacks a checked
full displacement path and is only a screening proposal. Equal speeds alone
give no impossibility result. The directional floors also remain proposals
until their endpoints are replayed with outward-rounded point checks.

The combined legacy map supports only the original 200-sample, zero-origin
10-second arange grid. Its tol is a scalar FRACTION OF EACH PARAMETER RANGE,
not a common native tolerance of .001. Suggested observation times remain
heuristics and require a newly evaluated record. No coupled-vector or
between-sample physical claim is made.
"""
import numpy as np

from .ivx import MarginError, _up, U
from .model import N_PAR, NAMES, LO, HI, RG, T_OBS, T_PTS
from .fmodel import forward_iv
from .certify_det import (_certify_core, _certify_at, _box_E,
                          certify_ambiguity)

BETA_TARGET = 0.9          # contraction level eta*_pred aims for


def _legacy_grid(T=T_OBS, smask=None, pattern=None):
    """Refuse a clock that the legacy directional forward calls do not use."""
    if np.ndim(T) != 0 or not np.isfinite(T) or float(T) != T_OBS:
        raise ValueError('Legacy hardware diagnostics support only 200 samples over 10 seconds')
    if pattern is not None:
        if np.iscomplexobj(pattern):
            raise ValueError('Observations must be real')
        pattern = np.asarray(pattern, dtype=float)
        if pattern.shape != (T_PTS, 2) or not np.isfinite(pattern).all():
            raise ValueError('Legacy hardware diagnostics require a finite (200, 2) record')
    if smask is not None:
        mask = np.asarray(smask)
        if (mask.shape != (T_PTS,) or mask.dtype.kind not in 'biuf'
                or not np.isfinite(mask).all() or not np.isin(mask, (0, 1)).all()
                or not mask.any()):
            raise ValueError('Legacy hardware mask must retain samples in a boolean (200,) mask')


# ------------------------------------------------------- direction gains
def direction_gain(x18, v, s_max, smask=None):
    """Legacy directional-gain proposal from an interval Jacobian box.

    The historical floating contraction is preserved for comparison. Replay
    endpoint compatibility with the point verifier before deriving a decision;
    this helper does not authenticate a full two-point certificate.
    """
    _legacy_grid(smask=smask)
    v = np.asarray(v, dtype=np.float64)
    radii = np.abs(v) * float(s_max)
    Fm, Fr, Jm, Jr, _ = forward_iv(x18, radii,
                                   smask=smask if smask is not None
                                   else None)
    if smask is not None:
        keep = np.repeat(np.asarray(smask, bool), 2)
        Jm, Jr = Jm[keep], Jr[keep]
    g_rows = np.abs(Jm @ v) + Jr @ np.abs(v)
    return float(_up(np.max(g_rows) * (1.0 + 4.0 * N_PAR * U)))


def _safe_gain(x18, v, span, smask):
    """direction_gain, or None if a physical branch margin fails over
    the box (the segment leaves the certifiable region)."""
    try:
        return direction_gain(x18, v, span, smask)
    except MarginError:
        return None


def _two_point_floor(x18, v, eps, smask, s_probe):
    """Largest certified s with s*g <= 2 eps, where g is evaluated on a
    box CONTAINING the [0, s] segment (validity requires s <= evaluated
    span).  A span limited by a physical branch margin still yields a
    valid (conservative) floor -- the two-point argument simply stops
    at the largest evaluable box.  Gives the minimax floor
    err >= s|v|/2 along v.  Returns (s, g)."""
    span = max(s_probe, 1e-15)
    g = _safe_gain(x18, v, span, smask)
    while g is None and span > 1e-14:
        span *= 0.25
        g = _safe_gain(x18, v, span, smask)
    if g is None:
        return 0.0, np.inf
    for _ in range(5):
        s = 2.0 * eps / g
        if s <= span:
            if s < 0.25 * span:          # tighten on the shorter box
                g2 = _safe_gain(x18, v, s, smask)
                if g2 is not None:
                    return min(2.0 * eps / g2, s), g2
            return s, g
        new_span = _clip_span(x18, v, 2.0 * s)
        if new_span <= span * (1.0 + 1e-9):
            return span, g               # limited by the parameter box
        g2 = _safe_gain(x18, v, new_span, smask)
        if g2 is None:
            return span, g               # limited by a physical margin
        span, g = new_span, g2
    return min(2.0 * eps / g, span), g


def _clip_span(x18, v, s):
    """Shrink s so x18 + s v stays inside the parameter box."""
    with np.errstate(divide='ignore', invalid='ignore'):
        up = np.where(v > 0, (HI - x18) / v, np.inf)
        dn = np.where(v < 0, (LO - x18) / v, np.inf)
    return float(min(s, np.min(np.where(np.isfinite(up), up, np.inf)),
                     np.min(np.where(np.isfinite(dn), dn, np.inf))))


def minimax_floors(x18, eps, smask=None, T=T_OBS):
    """Legacy common-data minimax proposals, not actual-record obstructions.

    Returns dict name -> (floor, description). Native units apply except
    the explicitly scaled weak-direction entry. Recheck concrete endpoints
    before using any value as impossibility evidence. Only the legacy grid
    is supported; T is not an independent clock override.
    """
    _legacy_grid(T, smask)
    out = {}
    for i in range(3):
        # phase-compensated speed direction: delta ang = 2 pi d (t-T/2)
        v = np.zeros(N_PAR)
        v[i] = 1.0
        v[6 + i] = -180.0 * T                      # ay in degrees
        s_probe = min(2e-4, _clip_span(x18, v, 2e-4))
        s, g = _two_point_floor(x18, v, eps, smask, s_probe)
        s = min(s, _clip_span(x18, v, s))
        out[f'N{i+1}'] = (0.5 * s, 'speed, phase-compensated')
        # pure phase
        vp = np.zeros(N_PAR); vp[6 + i] = 1.0
        sp, _ = _two_point_floor(x18, vp, eps, smask,
                                 min(1e-2, _clip_span(x18, vp, 1e-2)))
        out[f'ay{i+1}'] = (0.5 * min(sp, _clip_span(x18, vp, sp)),
                           'wedge orientation')
        # pure tilt
        vt = np.zeros(N_PAR); vt[3 + i] = 1.0
        st, _ = _two_point_floor(x18, vt, eps, smask,
                                 min(1e-2, _clip_span(x18, vt, 1e-2)))
        out[f'ax{i+1}'] = (0.5 * min(st, _clip_span(x18, vt, st)),
                           'wedge magnitude')
    # weak geometry direction (scaled SVD)
    _, _, Jm, _, _ = forward_iv(x18, np.zeros(N_PAR), smask=smask)
    if smask is not None:
        Jm = Jm[np.repeat(np.asarray(smask, bool), 2)]
    _, _, Vt = np.linalg.svd(Jm * RG[None, :], full_matrices=False)
    v_weak = Vt[-1] * RG                           # raw units
    sw, _ = _two_point_floor(x18, v_weak, eps, smask,
                             min(1e-3, _clip_span(x18, v_weak, 1e-3)))
    sw = min(sw, _clip_span(x18, v_weak, sw))
    j_dom = int(np.argmax(np.abs(Vt[-1])))
    out['weak-dir'] = (0.5 * sw * float(np.max(np.abs(Vt[-1]))),
                       f'geometry trade, SCALED units '
                       f'(dominant: {NAMES[j_dom]})')
    return out


def pair_merge_frontier(x18, eps, smask=None, T=T_OBS):
    """Legacy numerical pair screen, not a resolvability theorem.

    g_infeasible and T_hw retain their historical numeric definitions only.
    `resolvable` is a deprecated threshold comparison, None at exact
    collisions; neither boolean value proves identifiability. A zero-gap
    pair never supplies an obstruction through this screen.
    """
    _legacy_grid(T, smask)
    W = np.empty(3)
    for i in range(3):
        v = np.zeros(N_PAR); v[6 + i] = 1.0
        W[i] = direction_gain(x18, v, 1e-3, smask) * 180.0 / np.pi
    out = {}
    for i in range(3):
        for j in range(i + 1, 3):
            hw = W[i] * W[j] / (W[i] + W[j])
            g_min = 2.0 * eps / (np.pi * T * hw)
            g_act = min(abs(x18[i] - x18[j]), abs(x18[i] + x18[j]))
            T_hw = 2.0 * eps / (np.pi * g_act * hw) if g_act > 0 else np.inf
            out[f'N{i+1}N{j+1}'] = {'g_infeasible': float(g_min),
                                    'g_actual': float(g_act),
                                    'T_hw': float(T_hw),
                                    'resolvable': None if g_act == 0 else bool(g_act > g_min),
                                    'screen_triggered': bool(eps > 0 and 0 < g_act <= g_min),
                                    'exact_collision': bool(g_act == 0),
                                    'scope': 'legacy threshold proposal; not an actual-record obstruction'}
    return out


def confusable_witness(x18, pattern, eps, smask=None, T=T_OBS):
    """Legacy alternative-deviation probe; not an impossibility certificate.

    Returns (delta_N, sup_deviation, within_2eps). The final boolean checks
    only the alternative against the supplied pattern at allowance 2*eps;
    it does not check both endpoints at eps or parameter separation.
    """
    _legacy_grid(T, smask, pattern)
    v = np.zeros(N_PAR)
    v[0] = 1.0
    v[6] = -180.0 * T
    s_probe = min(2e-4, _clip_span(x18, v, 2e-4))
    s, g = _two_point_floor(x18, v, eps, smask, s_probe)
    s = min(s, _clip_span(x18, v, s))
    x_alt = x18 + s * v
    x_alt[6 + 0] = (x_alt[6] + 180.0) % 360.0 - 180.0   # wrap phase deg
    # certify the deviation of the constructed pair against the pattern
    _, sup = certify_ambiguity(x_alt, pattern, np.inf, smask)
    return float(s), float(sup), bool(sup <= 2.0 * eps)


# ------------------------------------------------- affine bound sheet
def _fix(base_vec, Eabs, beta):
    """Certified componentwise fixed point x >= base + Eabs x (monotone
    downward iteration from the uniform bound; every iterate valid)."""
    top = _up(float(np.max(base_vec)) / (1.0 - beta))
    x = np.full(N_PAR, top)
    for _ in range(60):
        x = _up((base_vec + (Eabs @ x) * (1.0 + 80.0 * U))
                * (1.0 + 8.0 * U))
    return x


def formula_sheet(x18, pattern, smask=None, beta_target=BETA_TARGET):
    """The ANALYTIC error map of one instance:
      eta*      largest confirmed data-error level (closed-form
                predictor beta(eps) = beta0 + s eps -> one confirming
                certified evaluation; no search),
      A, B      certified coefficient vectors of the affine bound sheet
                b_i(eps) = (A_i + eps B_i) RG_i, valid for ALL
                eps <= eta*.
    Returns dict or {'ok': False, reason}."""
    if smask is None:
        smask = np.ones(len(pattern), dtype=bool)
    core = _certify_core(x18, pattern, smask)
    if 'err' in core:
        return {'ok': False, 'reason': core['err']}

    # two certified probes along the nu-ray -> affine beta model
    # (grow=False: the tight closing box's beta, not the grown
    # exclusion box's near-limit beta)
    e1 = 1e-11
    c1 = _certify_at(core, e1, grow=False)
    if not c1['ok']:
        return {'ok': False,
                'reason': f'not certifiable even at eps={e1:.0e}'}
    e2 = 8.0 * e1
    c2 = _certify_at(core, e2, grow=False)
    if not c2['ok']:
        eta_conf, cert = e1, c1
    else:
        b1, b2 = c1['beta'], c2['beta']
        slope = max((b2 - b1) / (e2 - e1), 1e-3 * b2 / e2)
        beta0 = max(b1 - slope * e1, 0.0)
        eta_pred = (beta_target - beta0) / slope
        cert = _certify_at(core, eta_pred, grow=False)   # confirmation
        if cert['ok']:
            eta_conf = eta_pred
        else:                                    # predictor overshot:
            eta_pred /= 4.0                      # one backoff, still no
            cert = _certify_at(core, eta_pred, grow=False)
            if not cert['ok']:
                eta_conf, cert = e2, c2
            else:
                eta_conf = eta_pred

    # affine sheet on the CONFIRMED box: d(eps) <= A + eps B
    r_conf = cert['r_x']
    Eabs, beta, marg = _box_E(core['C'], core['Cabs'], core['x18'],
                              r_conf, core['smask'], core['mkeep'])
    A = _fix(core['base'], Eabs, beta)
    B = _fix(core['l1C'], Eabs, beta)
    return {'ok': True, 'eta_star': float(eta_conf), 'A': A, 'B': B,
            'beta': float(beta), 'r_x': r_conf, 'margins': marg,
            'floors_l1C': core['l1C'], 'scope': 'conditional_local_bound',
            'condition': 'compatible truth lies in the returned local box',
            'global_accuracy': 'unresolved'}


def formula_sheet2(x18, pattern, smask=None, lo=1e-12, hi=1e-1, steps=12,
                   *, preconditioner='pinv'):
    """SECOND-ORDER analytic error map of one instance (the default since
    2026-09-06; see certify_det2 for the mathematics).

      eta*      largest confirmed data-error level, by certified geometric
                bisection (every probe independently rigorous);
      A, B      certified coefficient vectors of the affine bound sheet
                b_i(eps) = (A_i + eps B_i) RG_i, valid for ALL eps <= eta*.

    Sheet argument. On the closing box r (Phi(r) <= r at eta*), the
    quadratic enclosure map is dominated on [0, r] by the LINEAR map
    d -> num(eps) + K_half d,  K_half = |E0| + 1/2 (|G|[r] + |C| H_rad[r]),
    and num(eps) + K_half r = Phi_eps(r) <= Phi_eta*(r) <= r for every
    eps <= eta*, so the linear map keeps [0, r] invariant, its fixed
    point exists and is affine in eps: A = fix(base), B = fix(l1C).
    Returns dict or {'ok': False, reason}."""
    from .certify_det2 import _core2, bisect_eta2, _box_K, _dlin
    if smask is None:
        smask = np.ones(len(pattern), dtype=bool)
    core = _core2(x18, pattern, smask,preconditioner=preconditioner)
    if 'err' in core:
        return {'ok': False, 'reason': core['err']}
    eta_conf, cert = bisect_eta2(core, lo, hi, steps, grow=False)
    if eta_conf is None:
        return {'ok': False,
                'reason': f'not certifiable even at eps={lo:.0e}'}
    return _sheet_from_cert2(core,eta_conf,cert)


def formula_sheet2_at(x18,pattern,eta,smask=None,*,preconditioner='pinv'):
    """Certify an affine accuracy sheet at a supplied noise ceiling.

    Avoids a fresh noise-ceiling search when an appropriate target is known.
    The ceiling is independently checked, not presumed from a stored run.
    """
    from .certify_det2 import _core2,_certify_at2
    if np.ndim(eta)!=0 or not np.isfinite(eta) or eta<0:
        raise ValueError('eta must be a finite nonnegative noise ceiling')
    if smask is None:smask=np.ones(len(pattern),bool)
    core=_core2(x18,pattern,smask,preconditioner=preconditioner)
    if 'err' in core:return {'ok':False,'reason':core['err']}
    cert=_certify_at2(core,eta,grow=False)
    if not cert['ok']:return cert
    return _sheet_from_cert2(core,eta,cert)


def _sheet_from_cert2(core,eta_conf,cert):
    from .certify_det2 import _box_K,_dlin
    r = cert['r_close']
    Kfull, _, Hs_rad, marg = _box_K(core, r)
    Gr = _up((core['Gabs'] @ r) * (1.0 + 4.0 * N_PAR * U))
    P = _up(core['Cabs'] @ _up((Hs_rad @ r) * (1.0 + 4.0 * N_PAR * U))
            * (1.0 + 4.0 * core['mkeep'] * U))
    K_half = _up(core['E0'] + 0.5 * (Gr + P))
    from .certify_det2 import beta_weighted
    beta_h = beta_weighted(K_half, r)
    if beta_h >= 1.0:                     # cannot happen when Phi(r) <= r
        return {'ok': False, 'reason': 'sheet contraction failed'}
    A = _dlin(core['base'], K_half, beta_h, r)
    B = _dlin(core['l1C'], K_half, beta_h, r)
    return {'ok': True, 'eta_star': float(eta_conf), 'A': A, 'B': B,
            'beta': float(beta_h), 'r_x': r, 'margins': marg,
            'floors_l1C': core['l1C'], 'order': 2,
            'scope': 'conditional_local_bound',
            'condition': 'compatible truth lies in the returned local box',
            'global_accuracy': 'unresolved',
            'grid': core.get('grid'), 'sample_scope': core.get('sample_scope')}


def hardware_verdict(x18, pattern, eps_hw, smask=None, T=T_OBS,
                     tol=None, order=2, sheet=None, *, preconditioner='pinv'):
    """Return legacy diagnostics with actual-record verdict UNRESOLVED.

    A local sheet never proves a full-prior SOLVED outcome, and the minimax
    proposals never prove IMPOSSIBLE for this actual record. Supplied sheets
    retain numerical comparison utility but have no verified input binding.
    No caller flag can upgrade either scope to a global decision.

    tol is a scalar fraction of each native parameter range, default .001;
    it is NOT the requirement of .001 in each native coordinate. Only a
    finite (200, 2) record on the original zero-origin 10 s grid is supported.
    Historical status-count scripts must use the explicit assessments below.
    """
    if tol is None:
        tol = 1e-3
    if np.ndim(eps_hw)!=0 or not np.isfinite(eps_hw) or eps_hw<0:
        raise ValueError('eps_hw must be a finite nonnegative data-error bound')
    if np.ndim(tol)!=0 or not np.isfinite(tol) or tol<=0:
        raise ValueError('tol must be a finite positive scaled accuracy target')
    _legacy_grid(T, smask, pattern)
    pattern = np.asarray(pattern, dtype=float)
    if np.iscomplexobj(x18):
        raise ValueError('Parameters must be real')
    x18 = np.asarray(x18, dtype=float)
    if (x18.shape != (N_PAR,) or not np.isfinite(x18).all()
            or np.any(x18 < LO) or np.any(x18 > HI)):
        raise ValueError('Expected a finite in-prior 18-vector')
    if order not in (1, 2):
        raise ValueError('order must be 1 or 2')
    supplied_sheet = sheet is not None
    if sheet is None:
        sheet = (formula_sheet2(x18,pattern,smask,preconditioner=preconditioner)
                 if order==2 else formula_sheet(x18,pattern,smask))
    if not isinstance(sheet, dict) or type(sheet.get('ok')) is not bool:
        raise ValueError('Sheet must be a mapping with a boolean ok field')
    if sheet['ok']:
        A, B = np.asarray(sheet.get('A')), np.asarray(sheet.get('B'))
        if (np.iscomplexobj(A) or np.iscomplexobj(B)
                or A.shape != (N_PAR,) or B.shape != (N_PAR,)):
            raise ValueError('Sheet A and B must be finite nonnegative real 18-vectors')
        A, B = A.astype(float), B.astype(float)
        if not np.isfinite(A).all() or not np.isfinite(B).all() or np.any(A < 0) or np.any(B < 0):
            raise ValueError('Sheet A and B must be finite nonnegative real 18-vectors')
        ceiling = sheet.get('eta_star')
        if np.ndim(ceiling) != 0 or not np.isfinite(ceiling) or ceiling <= 0:
            raise ValueError('Sheet eta_star must be finite and positive')
    else:
        A = B = None
    count = T_PTS if smask is None else int(np.asarray(smask, dtype=bool).sum())
    result = dict(verdict='UNRESOLVED', global_accuracy='unresolved',
        actual_record_decision='UNRESOLVED', model='independent_axis',
        scope='legacy diagnostics; no full-prior actual-record decision',
        scaled_tolerance=float(tol), parameter_ranges=RG.copy(),
        tolerance_meaning='tol times each parameter range; not uniform native .001',
        grid=dict(n_samples=T_PTS, time_limit=T_OBS, start_time=0.0,
                  timestamp_convention='numpy.arange(0, 10, 10/200)[:200]'),
        retained_samples=count, all_samples=count == T_PTS,
        sheet_source='caller_supplied_unverified' if supplied_sheet else 'computed_here',
        sheet_input_binding_verified=not supplied_sheet,
        local_condition='compatible truth lies in the local certificate box',
        minimax_scope='constructed common observation; not the supplied record',
        pair_scope='legacy threshold proposal; derivation and endpoint proof incomplete',
        T_prescribe=None, T_prescribe_is_heuristic=True)
    try:
        pairs = pair_merge_frontier(x18, eps_hw, smask, T)
        floors = minimax_floors(x18, eps_hw, smask, T)
    except (MarginError, ZeroDivisionError, FloatingPointError, np.linalg.LinAlgError) as error:
        result.update(pairs={}, floors={}, assessment='diagnostic_unresolved',
                      why='Legacy directional diagnostic could not be evaluated', reason=str(error))
        return result
    result.update(pairs=pairs, floors=floors,
                  pair_screens=[name for name, value in pairs.items() if value['screen_triggered']])
    over = {k: f / RG[NAMES.index(k)] for k, (f, _) in floors.items()
            if k in NAMES and f / RG[NAMES.index(k)] > tol}
    if 'weak-dir' in floors and floors['weak-dir'][0] > tol:
        over['weak-dir'] = floors['weak-dir'][0]
    result['minimax_proposals_over_scaled_target'] = over
    if sheet['ok'] and eps_hw <= sheet['eta_star']:
        scaled=_up((A+eps_hw*B)*(1+8*U))
        b = _up(scaled*RG)
        within = bool(np.all(scaled<=tol))
        result.update(bounds=b, formula='b_i = (A_i + eps B_i) RG_i',
            A=A, B=B, eta_star=sheet['eta_star'],
            sheet_prediction_within_scaled_target=within,
            assessment=('unverified_sheet_prediction' if supplied_sheet else 'conditional_local_bound'),
            accuracy_unproven=[NAMES[j] for j in np.flatnonzero(scaled>tol)],
            why='Local or supplied sheet values do not exclude compatible systems elsewhere in the prior')
        return result
    finite_times = [value['T_hw'] for value in pairs.values()
                    if not value['exact_collision'] and np.isfinite(value['T_hw'])]
    Tmax = max(finite_times + [T])
    scale = eps_hw / sheet['eta_star'] if sheet['ok'] else np.inf
    result.update(assessment='no_local_bound_at_requested_error',
        why=(f"eps={eps_hw:.1e} above the locally confirmed sheet ceiling "
             f"{sheet['eta_star']:.1e}" if sheet['ok'] else sheet.get('reason', 'No local sheet')),
        T_prescribe=float(T*scale) if np.isfinite(scale) else float(Tmax))
    return result
