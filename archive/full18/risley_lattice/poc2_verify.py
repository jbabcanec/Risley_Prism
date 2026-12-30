"""Outward interval values and derivatives for the two-prism optical map.

verify_candidate proves point compatibility only. box_enclosure supplies
the derivatives used by poc2_bounds to certify a declared hardware regime.
The arithmetic uses ivx's A-fp and A-libm assumptions.
Sample times are the exact rational k/20. No statistical model is used.
"""
import numpy as np
from fractions import Fraction
from .ivx import IvDual, MarginError, U, rnd, _up
from .poc2 import LO, HI


def _axis_enclosures(theta, count=200, radii=None, order=0):
    """Shared optical graph for point and first/second-order box enclosures."""
    v = np.asarray(theta, float)
    if v.shape != (14,) or not np.isfinite(v).all() or np.any(v < LO) or np.any(v > HI):
        raise ValueError('candidate must lie in the native 14-coordinate box')
    if count < 1:
        raise ValueError('positive sample count required')
    radii = np.zeros(14) if radii is None else np.asarray(radii, float)
    if radii.shape != (14,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('fourteen finite nonnegative radii required')
    for c, r, lo, hi in zip(v, radii, LO, HI):
        cc, rr = Fraction(float(c)), Fraction(float(r))
        if cc-rr < Fraction(float(lo)) or cc+rr > Fraction(float(hi)):
            raise ValueError('declared hardware box extends outside native prior')
    if order not in (0, 1, 2):
        raise ValueError('order must be 0, 1 or 2')
    if order == 2:
        from .ivx2 import IvDual2
        cls = IvDual2
    else:
        cls = IvDual
    dimension = 14 if order else 0
    const = lambda value, rad=0.: cls.const(value, dimension, rad)
    pv = ([cls.param(v[j], radii[j], j, dimension) for j in range(14)]
          if order else [const(x, r) for x, r in zip(v, radii)])
    deg = const(np.pi/180, 4*U*abs(np.pi/180))
    twopi = const(2*np.pi, 4*U*abs(2*np.pi))
    times = const(np.arange(count))/20
    sines, cosines = [], []
    for i in range(2):
        angle = twopi*pv[i]*times+deg*pv[4+i]
        if np.max(_up(abs(angle.vm)+angle.vr)) > 1e4:
            raise ValueError('phase exceeds the declared ivx libm range')
        wedge = (pv[2+i]*deg).sin()
        cosines.append(wedge*angle.cos())
        sines.append(wedge*angle.sin())
    axes = []
    margins = {'tir': np.inf, 'forward': np.inf, 'face': np.inf, 'graze': np.inf}

    def guard(value, name):
        lower = float(np.min(value.lower()))
        margins[name] = min(margins[name], lower)
        if lower <= 0:
            raise MarginError(name, lower)
        return value

    for axis, tilts in enumerate((cosines, sines)):
        tangent = (pv[10+axis]*deg).tan()
        position = pv[12+axis]+6*tangent
        for i in range(2):
            incoming = tangent/(1+tangent.sq()).sqrt()
            B = (pv[6+i].sq()-incoming.sq()).sqrt()
            s = tilts[i]
            w = (1-s.sq()).sqrt()
            q = incoming*w+B*s
            R = guard(1-q.sq(), 'tir').sqrt()
            outgoing = q*w-R*s
            vertical = guard(R*w+q*s, 'forward')
            face = guard(B*w-incoming*s, 'face')
            guard(R/(w*vertical), 'graze')
            tangent = outgoing/vertical
            ell = B*R/(vertical*face)
            distance = pv[9] if i == 0 else pv[8]
            position = ell*(position+3*incoming/B)+distance*tangent
        axes.append(position)
    return axes, margins


def point_enclosure(theta, count=200):
    axes, margins = _axis_enclosures(theta, count)
    midpoint = np.column_stack([x.vm for x in axes])
    radius = np.column_stack([x.vr for x in axes])
    return midpoint, radius, margins


def box_enclosure(theta, radii, count=200, order=2):
    """Value/Jacobian/Hessian enclosures for every point of a native box."""
    axes, margins = _axis_enclosures(theta, count, radii, order)
    result = {'F': np.column_stack([x.vm for x in axes]).ravel(),
              'Fr': np.column_stack([x.vr for x in axes]).ravel(),
              'margins': margins}
    if order:
        result['J'] = np.stack([x.gm.T for x in axes], axis=1).reshape(2*count, 14)
        result['Jr'] = np.stack([x.gr.T for x in axes], axis=1).reshape(2*count, 14)
    if order == 2:
        from .ivx2 import unpack
        result['H'] = np.stack([np.moveaxis(unpack(x.hm, 14), 2, 0)
                                for x in axes], axis=1).reshape(2*count, 14, 14)
        result['Hr'] = np.stack([np.moveaxis(unpack(x.hr, 14), 2, 0)
                                 for x in axes], axis=1).reshape(2*count, 14, 14)
    return result


def verify_candidate(theta, pattern, eta):
    y = np.asarray(pattern, float)
    if y.ndim != 2 or y.shape[1] != 2 or not np.isfinite(y).all():
        raise ValueError('finite (K,2) observations required')
    if not np.isfinite(eta) or eta < 0:
        raise ValueError('finite nonnegative allowance required')
    result = dict(scope='candidate_compatibility_only',
                  parameter_accuracy_certified=False,
                  arithmetic_assumptions=['ivx:A-fp', 'ivx:A-libm'], eta=float(eta))
    try:
        midpoint, radius, margins = point_enclosure(theta, len(y))
        residual = midpoint-y
        radius = rnd(residual, radius)
        bound = float(np.max(_up(abs(residual)+radius)))
        result.update(verified=bound <= eta, residual_upper=bound,
                      max_enclosure_radius=float(np.max(radius)), margins=margins)
    except (MarginError, ValueError) as exc:
        result.update(verified=False, reason=str(exc))
    return result
