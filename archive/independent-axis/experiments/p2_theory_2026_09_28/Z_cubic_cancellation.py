"""Exact continuum proof for an explicit three-prism cancellation.

No sampled scan, optical solver, or probabilistic statement is used.
Integer interval AD bounds a univariate second derivative on a full cover.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path
import json
import sympy as sp
from T_scale_invariant_inverse import Interval as I, SCALE
from X_short_record_obstruction import direction_bounds
from W_two_window_record import build_budget


@dataclass(frozen=True)
class D2:
    v: I
    d: I
    h: I

    @staticmethod
    def lift(x):
        return x if isinstance(x, D2) else D2(I.lift(x), I.lift(0), I.lift(0))

    def __add__(a, b):
        b = D2.lift(b)
        return D2(a.v+b.v, a.d+b.d, a.h+b.h)

    __radd__ = __add__

    def __neg__(a):
        return D2(-a.v, -a.d, -a.h)

    def __sub__(a, b):
        return a + -D2.lift(b)

    def __rsub__(a, b):
        return D2.lift(b) + -a

    def __mul__(a, b):
        b = D2.lift(b)
        return D2(a.v*b.v, a.d*b.v+a.v*b.d,
                  a.h*b.v+2*a.d*b.d+a.v*b.h)

    __rmul__ = __mul__

    def sqrt(a):
        v = a.v.sqrt()
        d = a.d/(2*v)
        h = (a.h-2*d*d)/(2*v)
        return D2(v, d, h)


def polynomial(n):
    return 2125*n**3-4250*n**2+2125*n-468


def root_and_wedge():
    lo, hi = Q(1397043823592, 10**12), Q(1397043823593, 10**12)
    assert polynomial(lo) < 0 < polynomial(hi)
    assert Q(13, 10) < lo < hi < Q(7, 5)
    # p'(n)=2125(n-1)(3n-1)>0 for n>1: this isolates its only root there.
    n = I(I.lift(lo).lo, I.lift(hi).hi)
    A = -I.lift(Q(3, 50))/(n-1)
    assert A.within(Q(-1, 5), Q(-1, 10))
    assert I.lift(5).sqrt().lo > 2*SCALE
    return n, A, (lo, hi)


def symbolic_cancellation():
    n, a, L, C, u = sp.symbols('n a L C u', positive=True)
    # The unsquared Snell identity expanded through degree three.
    incoming = L*u+C*u**3
    s = a*u
    w = 1-s*s/2
    B = n-incoming*incoming/(2*n)
    q = incoming*w+B*s
    R = 1-q*q/2
    outgoing = sp.expand(q*w-R*s)
    cubic = sp.expand(outgoing).coeff(u, 3)
    assert sp.factor(cubic-C-(n-1)*a*(L+n*a)**2/(2*n)) == 0
    r = sp.Rational(13, 10)
    first = sp.Rational(1, 10)
    L2 = 2*(r-1)*first
    C2 = (r-1)*first*((r*first)**2+((r-1)*first+r*first)**2)/(2*r)
    assert L2 == sp.Rational(3, 50) and C2 == sp.Rational(51, 104000)
    last = -L2/(n-1)
    C3 = sp.factor(C2+(n-1)*last*(L2+n*last)**2/(2*n))
    assert sp.factor(C3-polynomial(n)*sp.Rational(3, 13000000)/(n*(n-1)**2)) == 0
    return {'linear_after_two': str(L2), 'cubic_after_two': str(C2),
            'cubic_after_three': str(C3)}


def normalized_direction(z, nlast, Alast):
    """r_i(z) with sin(theta_i(u))=u*r_i(u^2), exactly."""
    r = D2.lift(0)
    for n, A in ((I.lift(Q(13, 10)), I.lift(Q(1, 10))),
                 (I.lift(Q(13, 10)), I.lift(Q(1, 10))), (nlast, Alast)):
        # a=u*r, s=u*A. Factoring u avoids dividing an interval by zero.
        w = (1-z*D2.lift(A*A)).sqrt()
        B = (D2.lift(n*n)-z*r*r).sqrt()
        q = r*w+B*D2.lift(A)
        R = (1-z*q*q).sqrt()
        r = q*w-R*D2.lift(A)
    return r


def curvature_cover(n, A):
    count = 64
    leaves = []
    for k in range(count):
        # Complete regular rational partition, with outward endpoints.
        interval = I(I.lift(Q(k, count)).lo, I.lift(Q(k+1, count)).hi)
        jet = normalized_direction(D2(interval, I.lift(1), I.lift(0)), n, A)
        leaves.append(jet.h.magnitude())
    worst = max(leaves)
    print('second derivative upper display only', float(worst))
    assert worst < Q(1, 1000000)
    # r(0)=r'(0)=0, so |r(z)|<=sup|r''| z^2/2.
    sine_bound = Q(1, 2000000)
    tangent_bound = Q(1, 1999999)
    assert sine_bound*sine_bound < 1
    assert sine_bound*sine_bound < tangent_bound*tangent_bound*(1-sine_bound*sine_bound)
    return {'partition_intervals': count, 'partition': '[k/64,(k+1)/64], k=0,...,63',
            'second_derivative_upper': str(worst),
            'second_derivative_declared_bound': '1/1000000',
            'exit_sine_bound': str(sine_bound), 'exit_tangent_bound': str(tangent_bound),
            'cell_second_derivative_bounds': list(map(str, leaves))}, tangent_bound


def main():
    identity = symbolic_cancellation()
    n, A, root_interval = root_and_wedge()
    cover, tangent = curvature_cover(n, A)
    gains = direction_bounds()
    budget = build_budget()
    order = budget['truth_relation_order_Q']
    delta = Q(budget['truth_minimum_alias_separation_Hz'])
    radius = Q(1, 100*order)
    fraction = 26*delta*order**2/radius
    assert fraction == Q(13, 50) < 1
    horizon = Q(199, 20)
    distance_gap = Q(3, 1000)
    error = distance_gap/2*(tangent+2*Q(22, 7)*horizon*radius*sum(gains))
    assert error < Q(1, 10**8)
    rounded_error = error + Q(1, 2*10**8)
    assert rounded_error < Q(1, 10**8)
    report = {'status': 'PROVED_EXPLICIT_CONTINUOUS_TIME_OBSTRUCTION',
              'glass_first_two': ['13/10', '13/10'],
              'glass_last_definition': 'unique n>1 root of 2125 n^3-4250 n^2+2125 n-468=0',
              'glass_last_isolating_interval': list(map(str, root_interval)),
              'wedge_sines_first_two': ['1/10', '1/10'],
              'wedge_sine_last_definition': '-3/(50*(n3-1))',
              'wedge_sine_last_interval': [str(Q(A.lo, SCALE)), str(Q(A.hi, SCALE))],
              'symbolic_cancellation': identity, 'continuum_certificate': cover,
              'source_angles_positions_and_phases': 'all zero',
              'gap': 5, 'workpiece_distances': ['100', '100003/1000'],
              'speed_cube_center_Hz': ['1', '1', '1'], 'speed_cube_radius_Hz': str(radius),
              'speed_guard_order': order, 'speed_guard_delta': str(delta),
              'cube_fraction_excluded_at_most': str(fraction),
              'horizon_seconds': str(horizon), 'per_axis_noise_allowance': '1/100000000',
              'midpoint_observation_error_upper': str(error),
              'nearest_1e_minus_8_rounding_error_upper': str(rounded_error),
              'minimax_workpiece_distance_error_at_least': '3/2000',
              'scope': 'Both systems can have the same rationally independent speeds satisfying W guard; entire continuous interval, not only 200 timestamps.',
              'sampled_scan_or_solver_run': False,
              'display_only': {'glass_last': float((root_interval[0]+root_interval[1])/2),
                  'wedge_last': float(Q(A.lo, SCALE)), 'midpoint_error_upper': float(error),
                  'rounded_observation_error_upper': float(rounded_error)}}
    path = Path('experiments/results/p3_broad_2026_10_01/cubic_cancellation.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report['display_only'], indent=2))
    print(path)


if __name__ == '__main__':
    main()
