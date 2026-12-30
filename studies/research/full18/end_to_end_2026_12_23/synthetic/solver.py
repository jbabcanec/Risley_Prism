"""Bounded inverse for unordered calibrated planar coordinates.

Each call uses only xy in mm and an error allowance. A scanner has one to
three active slots, constant signed speeds, one unbroken positive-duration
window, and one common translation. See README.md for the decision scope.
"""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction as Q
import json
from math import lcm
from pathlib import Path

from research.full18.count_frontier_2026_12_23.boundary import diameter, width
from research.full18.count_frontier_2026_12_23.rank import field_svd
from research.full18.next_2026_12_23.exact.compare import pair_sign
from research.full18.realizability_2026_12_22.engine.problem import encode, read_json
from research.full18.window_inverse_2026_12_22 import convexity, extent, hull, inverse, solve
from research.full18.window_inverse_2026_12_22 import verify as window
from . import annulus, programmed


def curvature_bound():
    """An upper bound on one-active radius of curvature in mm."""
    convexity.check()
    z = convexity.bounds()
    g, j = z['g'], z['j']
    if not (z['lower'] > Q('.819') and g.value < Q('1.576')
            and g.first < Q('.217') and g.second < Q('.236')
            and j.first < Q('.739') and j.second < Q('.787')):
        raise ArithmeticError('unexpected gain bounds')
    if not 239*Q('.325')*Q('.55') < 43:
        raise ArithmeticError('unexpected optical scale')
    for t in range(815, 1580, 5):
        x = Q(t, 1000)
        det = (x-Q('.037'))*(x-Q('.276'))-Q('.255')*Q('.474')
        v2 = Q('.255')**2+(x+Q('.005')+Q('.037'))**2
        if det <= 0 or 43**2*v2**3 >= (105*det)**2:
            raise ArithmeticError('insufficient curvature bound')
    return Q(105)


def _flat_obstruction(p, e):
    """A long, nearly straight chord or three forced collinear contacts."""
    if len(p) < 3:
        return None

    def side(seq):
        v = []
        for x in seq:
            while len(v) >= 2 and diameter.area(v[-2], v[-1], x) <= 0:
                v.pop()
            v.append(x)
        return v[:-1]

    border = side(p)+side(reversed(p))
    if len(border) == 2:
        gaps = [i for i, (a, b) in enumerate(zip(p, p[1:]))
                if diameter.dist2(a, b) == 4*e*e]
        if len(gaps) >= 3:
            convexity.check()
            return dict(kind='collinear_tangencies', gaps=gaps[:3])
    R = Q(105)
    if e >= R:
        return None
    for a, b in zip(border, border[1:]+border[:1]):
        h2 = diameter.dist2(a, b)/4
        if h2 <= 4*R*e:
            continue
        mid = tuple((x+y)/2 for x, y in zip(a, b))
        near = min(p, key=lambda v: diameter.dist2(mid, v))
        d = field_svd.sqrt_bound(diameter.dist2(mid, near), True)
        if h2+max(Q(0), R-e-d)**2 > (R+e)**2:
            return dict(kind='curvature', radius_mm=str(curvature_bound()),
                        triple=[list(map(str, v)) for v in (a, b, near)])


def _grid(p):
    scale = 1
    for x, y in p:
        scale = lcm(scale, x.denominator, y.denominator)
        if scale.bit_length() > 2048:
            return None
    return [(int(x*scale), int(y*scale)) for x, y in p], Q(1, scale)


def lower_bound(p, e):
    """Exact necessary tests only. Four means impossible through three slots."""
    if not solve._connected(p, e):
        return 4, dict(kind='disconnected_disks')
    a, b = diameter.farthest(p)
    d2 = diameter.dist2(a, b)
    pair = [list(map(str, q)) for q in (a, b)]
    if d2 > (2*(extent.radius(3)+e))**2:
        return 4, dict(kind='diameter_3', pair=pair, radius_mm=str(extent.radius(3)))
    # The stronger enclosure can exclude via three noncollinear points.
    evidence = extent.exclude(p, e, 3)
    if evidence:
        return 4, dict(kind='enclosure_3', proof=evidence)
    if pair_sign(a, b, e) > 0:
        width.check()
        return 3, dict(kind='sharp_diameter_2', pair=pair)
    evidence = extent.exclude(p, e, 2)
    if evidence:
        return 3, dict(kind='enclosure_2', proof=evidence)
    # Closure Section 5.1, one kick, after removing common launch drift.
    if d2 > (2*239*Q('.196')+2*e)**2:
        return 2, dict(kind='diameter_1', pair=pair)
    grid = _grid(p)
    if grid:
        z, pitch = grid
        stats = field_svd.moments(z)
        depth = pitch*stats['depth_lower']
        if depth > 2*e:
            if field_svd.exclude(z, pitch, e) < 2:
                raise ArithmeticError('inconsistent singular-value lower bound')
            return 2, dict(kind='svd_depth', depth_lower_mm=str(depth))
    evidence = hull.exclude(p, e)
    if evidence:
        return 2, dict(kind='hull_depth', proof=evidence)
    evidence = _flat_obstruction(p, e)
    if evidence:
        return 2, evidence
    if grid and len(p) >= 4:
        evidence = annulus.exclude(*grid, e)
        if evidence:
            return 2, evidence
    evidence = extent.exclude(p, e, 1)
    if evidence:
        return 2, dict(kind='enclosure_1', proof=evidence)
    return 1, None


def _circle(p, e, lower):
    """Propose a circular arc using co-rotation. All settings are rechecked."""
    import numpy as np
    from research.full18.realizability_2026_12_22.engine import fit
    from research.full18.window_inverse_2026_12_22 import propose

    if len(p) < 3:
        return None
    x0, y0 = p[0]
    rows = np.asarray([(x-x0, y-y0) for x, y in p], float)
    base = rows.mean(axis=0)
    a = rows-base
    A = np.column_stack((2*a, np.ones(len(p))))
    center = np.linalg.lstsq(A, (a*a).sum(axis=1), rcond=None)[0][:2]+base
    rays = rows-center
    radii = np.linalg.norm(rays, axis=1)
    radius = .5*(radii.max()+radii.min())
    if radius <= 0 or radii.max()-radii.min() > 2*float(e):
        return None
    angles = np.sort(np.arctan2(rays[:, 1], rays[:, 0])/(2*np.pi))
    steps = np.diff(np.r_[angles, angles[0]+1])
    j = int(np.argmax(steps))
    phase = angles[(j+1) % len(p)]
    sweep = 1-steps[j]
    shift = [Q(str(float(t)))+origin for t, origin in zip(center, p[0])]
    for k in range(lower, 4):
        x = np.zeros(18)
        x[9:12] = 1
        x[9:9+k] = 1.55
        x[12:14] = (200, 15)

        def r(tangent):
            x[3:3+k] = tangent
            return fit.forward(x, np.asarray([0.]))[0, 0]

        lo, hi = 0., .3249
        if r(hi)+float(e) < radii.max():
            continue
        for _ in range(45):
            mid = (lo+hi)/2
            if r(mid) < radius:
                lo = mid
            else:
                hi = mid
        r(hi)
        x[:k] = sweep
        x[6:6+k] = phase
        w = propose._proof(p, e, x, shift)
        if w:
            return dict(w, kind='continuous_v1')


def _split_counter(p, e):
    """Try splitting a strong rotating harmonic across two co-rotating slots."""
    import numpy as np
    from research.full18.window_inverse_2026_12_22 import propose

    if len(p) < 12:
        return None
    x0, y0 = p[0]
    rows = np.asarray([(x-x0, y-y0) for x, y in p], float)
    base = rows.mean(axis=0)
    z = propose._z(rows-base)
    y = z[np.argsort(np.angle(z))]
    t = np.arange(len(y))/len(y)
    q = np.exp(-2j*np.pi*t)
    main, other = (y*q).mean(), (y*q.conj()).mean()
    if min(abs(main), abs(other)) < .03*max(abs(y)):
        return None
    if np.linalg.norm(y-main*q.conj()-other*q) > .3*np.linalg.norm(y):
        return None
    for j in range(3):
        x = np.zeros(18)
        x[9:12] = 1.535
        x[12:14] = 190, 10
        x[:3] = 1
        x[j] = -1
        x[6:9] = np.angle(main)/(2*np.pi)
        x[6+j] = np.angle(other)/(2*np.pi)
        amp = np.full(3, abs(main)/2)
        amp[j] = abs(other)
        x[3:6] = np.minimum(.324, .90*amp/.54/np.array([223, 212, 201]))
        score, u, offset = propose._fit(y, t, x, 3, float(e))
        if u is not None and score < float(e):
            b = base+[offset.real, offset.imag]
            shift = [Q(str(float(a)))+origin for a, origin in zip(b, p[0])]
            w = propose._proof(p, e, u, shift)
            if w:
                return dict(w, kind='continuous_v1')


def _discover(p, e, lower, search):
    if lower == 1:
        w = extent.stationary(p, e)
        if w:
            return w
    if not e or lower == 4 or search == 'bounds':
        return None
    from research.full18.window_inverse_2026_12_22 import propose
    import numpy as np
    # Float proposals never enter a decision without a separate rational replay.
    try:
        candidate = _circle(p, e, lower)
    except (ArithmeticError, ValueError, np.linalg.LinAlgError):
        candidate = None
    if candidate is not None or search == 'arc':
        return candidate
    from .search import polar_fit, radial_fit
    try:
        polar = polar_fit(p, e, lower)
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
        polar = None
    if polar and polar['count'] == lower:
        return polar
    try:
        w = propose.recover(p, e, cap=4, width=1)
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
        w = dict(status='UNKNOWN')
    if w['status'] == 'FEASIBLE':
        if polar and polar['count'] < w['count']:
            return polar
        return dict(w, kind='continuous_v1')
    if polar:
        return polar
    try:
        return _split_counter(p, e) or radial_fit(p, e)
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError):
        return None


def _result(header, lower, no, w, model='constant'):
    if model not in ('constant', 'extended'):
        raise ValueError('unknown model')
    kind = ('bounded_unordered_window_v2' if model == 'constant'
            else 'bounded_unordered_plus_programmed_three_v1')
    header = dict(header, format=kind)
    return inverse._result(header, lower, no, w)


def extend(points, eps, constant):
    """Lift an independently rechecked constant-rate receipt to the union."""
    if not replay(points, eps, constant):
        raise ValueError('a matching constant-speed result is required')
    p, e, h = inverse._setup(points, eps)
    lo = constant['lower_count'] or 4
    w = constant['witness']
    if w is None and lo <= 3:
        w = programmed.witness(p, e)
    return _result(h, lo, constant['exclusion'], w, 'extended')


def recover(points, eps, search='full', model='constant'):
    if search not in ('bounds', 'arc', 'full'):
        raise ValueError('unknown search policy')
    p, e, h = inverse._setup(points, eps)
    lo, no = lower_bound(p, e)
    w = _discover(p, e, lo, search)
    if w is not None and not inverse._check_upper(p, e, w):
        raise ArithmeticError('candidate failed independent replay')
    if model == 'extended' and w is None and lo <= 3:
        w = programmed.witness(p, e)
    return _result(h, lo, no, w, model)


def _receipt_types(value):
    """Receipts contain JSON objects, arrays, exact integer fields and text."""
    if type(value) is dict:
        return all(type(key) is str and _receipt_types(v) for key, v in value.items())
    if type(value) is list:
        return all(_receipt_types(v) for v in value)
    return value is None or type(value) in (str, int, bool)


def _continuous_witness(p, e, w):
    """Only the settings, duration and translation are free certificate inputs."""
    settings = w['settings']
    shift = w['translation_mm']
    if (type(settings) is not list or len(settings) != 18 or
            type(shift) is not list or len(shift) != 2 or
            any(type(v) is not str for v in settings+shift+[w['duration_s']])):
        return None
    x = list(map(Q, settings))
    a, b = map(Q, shift)
    duration = Q(w['duration_s'])
    count = solve._active(x)
    if not 1 <= count <= 3:
        return None
    local = [(u-a, v-b) for u, v in p]
    proof = window.certify(local, e, x, duration)
    if proof is None:
        return None
    return dict(kind='continuous_v1', count=count, status='FEASIBLE',
                duration_s=str(duration), settings=list(map(str, x)),
                translation_mm=[str(a), str(b)], proof=proof, upper_mm=proof['upper_mm'])


def replay(points, eps, result, model='constant'):
    """Verify all claimed bounds, with no optical fit or assumed count."""
    try:
        if type(result) is not dict or not _receipt_types(result):
            return False
        p, e, h = inverse._setup(points, eps)
        lo, no = lower_bound(p, e)
        claim = result['witness']
        w = None
        if claim is not None:
            if claim['kind'] == programmed.KIND and model == 'extended':
                w = programmed.witness(p, e)
            elif claim['kind'] == 'stationary_v1':
                w = extent.stationary(p, e)
            elif claim['kind'] == 'continuous_v1':
                w = _continuous_witness(p, e, claim)
            if w is None:
                return False
        # Rebuild from known fields only. Canonical JSON distinguishes
        # booleans from equal-valued integers and binds every nested key.
        return encode(result) == encode(_result(h, lo, no, w, model))
    except (KeyError, TypeError, ValueError, IndexError, AttributeError,
            ArithmeticError, RecursionError):
        return False


def load(path):
    if path.suffix.lower() == '.json':
        return read_json(path, decimal=True)
    if path.suffix.lower() != '.csv':
        raise ValueError('use an array of coordinate pairs in JSON or two-column CSV')
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.reader(stream))
    if rows and tuple(t.strip().lower() for t in rows[0]) in (('x', 'y'), ('x_mm', 'y_mm')):
        rows = rows[1:]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cloud', type=Path)
    parser.add_argument('--eps', required=True, help='Hausdorff allowance in mm')
    parser.add_argument('--search', choices=('bounds', 'arc', 'full'), default='full')
    parser.add_argument('--model', choices=('constant', 'extended'), default='constant',
                        help='extended also permits the fixed ideal three-motor controller')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--out', type=Path, help='write a new JSON receipt')
    group.add_argument('--replay', type=Path, help='check an existing JSON receipt')
    args = parser.parse_args()
    p = load(args.cloud)
    if args.replay:
        result = read_json(args.replay)
        if not replay(p, args.eps, result, model=args.model):
            raise SystemExit('Receipt rejected')
        print('Recomputed bounds.', result['status'])
        return
    result = recover(p, args.eps, args.search, args.model)
    if args.out:
        with args.out.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
            f.write('\n')
        print(result['status'], result['lower_count'], result['upper_count'])
    else:
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
