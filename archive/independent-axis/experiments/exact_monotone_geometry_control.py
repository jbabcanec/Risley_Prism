"""Exact geometry-polytope/lever controls; no optical records or scans."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from itertools import product
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
if hasattr(sys, 'set_int_max_str_digits'):
    sys.set_int_max_str_digits(0)

from risley_lattice.broad_wedge_geometry import geometry_wedge_gain_box
from risley_lattice.broad_wedge_geometry_monotone import geometry_monotone_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable


def split_weights(value, lo, hi):
    if lo == hi:
        assert value == lo
        return (F(1), F(0))
    assert lo <= value <= hi
    return ((hi-value)/(hi-lo), (value-lo)/(hi-lo))


def polytope_controls():
    dbox, gbox, pbox = (F(50), F(200)), (F(2), F(15)), (F(-5), F(5))
    rbox = (1/dbox[1], 1/dbox[0])
    vertices = tuple((rr, rr*gg, rr*pp)
                     for rr, gg, pp in product(rbox, gbox, pbox))
    checks = 0
    for d, g, p in product((F(50), F(75), F(123), F(200)),
                           (F(2), F(21, 4), F(15)),
                           (F(-5), F(0), F(7, 3), F(5))):
        r = 1/d
        weights = tuple(wr*wg*wp for wr, wg, wp in product(
            split_weights(r, *rbox), split_weights(g, *gbox),
            split_weights(p, *pbox)))
        assert min(weights) >= 0 and sum(weights) == 1
        point = (r, r*g, r*p)
        assert tuple(sum(w*x[j] for w, x in zip(weights, vertices))
                     for j in range(3)) == point
        # Test arbitrary signed affine numerators, not just positive gains.
        for coeff in ((F(-3), F(7), F(11), F(-2)),
                      (F(1), F(-300), F(8), F(31))):
            numerator = lambda x: coeff[0]+sum(a*b for a, b in zip(coeff[1:], x))
            for lever in (0, 1, 2):
                values = tuple(numerator(x)/(1+lever*x[1]) for x in vertices)
                value = numerator(point)/(1+lever*point[1])
                ratio_weights = tuple(w*(1+lever*x[1])/(1+lever*point[1])
                                      for w, x in zip(weights, vertices))
                assert min(ratio_weights) >= 0 and sum(ratio_weights) == 1
                assert value == sum(w*y for w, y in zip(ratio_weights, values))
                assert min(values) <= value <= max(values)
                checks += 1
    assert split_weights(F(6), F(6), F(6)) == (1, 0)
    return dict(exact_native_polytope_vertices=vertices,
                exact_barycentric_ratio_checks=checks,
                degenerate_coordinate_convention_checked=True)


def symbolic_controls():
    import sympy as sp
    lam = sp.symbols('lambda0:8')
    nn = sp.symbols('N0:8')
    ll = sp.symbols('L0:8', positive=True)
    den = sum(a*b for a, b in zip(lam, ll))
    assert sp.cancel(sum(w*n for w, n in zip(lam, nn))/den
        -sum(w*l/den*(n/l) for w, l, n in zip(lam, ll, nn))) == 0
    r, v, z = sp.symbols('r v z')
    p = z+sp.Symbol('initial_tangent')*6*r
    sensitivities = [sp.Integer(0)]*3
    angles = [sp.Integer(0)]*3
    numerators = None
    for j, length in enumerate((v, v, sp.Integer(1))):
        m, tg, tout, ma, vin, trans, ownang, contact, vsq = sp.symbols(
            'm%d tg%d tout%d ma%d vin%d trans%d ownang%d contact%d vsq%d' % ((j,)*9))
        glassder = sp.Symbol('glassder%d' % j)
        Q = p+3*r*tg
        small = (3*r*m*glassder+Q*ma)*vin
        next_a, next_p, nums = [], [], []
        for i in range(3):
            own = int(i == j)
            aa = trans*angles[i]+own*ownang
            ep = m*sensitivities[i]+small*angles[i]
            ct = own*Q*contact*ownang
            next_a.append(aa)
            next_p.append(ep+(length*aa-ct)/vsq)
            nums.append(vsq*ep+aa-ct)
        p = m*Q+length*tout
        angles, sensitivities, numerators = next_a, next_p, nums
        assert sp.Poly(p, r, v, z).total_degree() <= 1
        assert all(sp.Poly(expr, r, v, z).total_degree() <= 1 for expr in sensitivities)
    assert all(sp.Poly(expr, r, v, z).total_degree() <= 1 for expr in numerators)
    assert all(sp.expand(num-vsq*der) == 0
               for num, der in zip(numerators, sensitivities))
    n, lever, cx, cy = sp.symbols('n lever cx cy', positive=True)
    assert sp.cancel(((n*n-1)*lever*cy)/((n*n-1)*lever*cx)-cy/cx) == 0
    return dict(general_ratio_barycentric_identity=True,
                three_stage_geometry_and_sensitivity_affinity=True,
                final_unit_length_numerator_identity=True,
                same_hardware_glass_and_lever_center_cancellation=True)


def kernel_flat_control(kernel=geometry_wedge_gain_box):
    n = (F(13, 10), F(3, 2), F(9, 5))
    dbox, gbox = (F(50), F(200)), (F(2), F(15))
    result = kernel(tuple((x, x) for x in n), dbox, gbox,
        (0, 0), 0, source_interval=(0, 0), bits=128)
    expected = [[] for _ in range(3)]
    for d, g in product(dbox, gbox):
        levers = (1+2*g/d, 1+g/d, F(1))
        plate = (3/(d*n[1])+3/(d*n[2]), 3/(d*n[2]), F(0))
        for i in range(3):
            expected[i].append((levers[i]+plate[i])/((n[i]+1)*levers[i]))
    for pair, values in zip(result['angle_flattened_wedge_gain_intervals'], expected):
        assert pair[0] <= min(values) <= max(values) <= pair[1]
        assert max(min(values)-pair[0], pair[1]-max(values)) < F(1, 10**32)
    assert result['angle_flattened_source_gain_interval'] == (1, 1)
    assert result['angle_flattening_denominator_interval'] == (1, 1)
    return dict(broad_geometry_normal_flat_exact_extrema=tuple(
        (min(values), max(values)) for values in expected),
        returned_gain_intervals=result['angle_flattened_wedge_gain_intervals'],
        exact_normalized_source_gain_one=True,
        minimum_physical_margin=result['minimum_physical_margin'])


def main():
    report = dict(status='PASS', geometry=polytope_controls(), symbolic=symbolic_controls(),
        kernel=kernel_flat_control(), combined_kernel=kernel_flat_control(geometry_monotone_wedge_gain_box),
        optical_record_evaluations=0,
        entire_large_angle_hardware_cover_proved=False,
        scope='Geometry affinity and positive-lever vertex bounds; independent kernel read-through and flat algebra control.')
    sources = ('experiments/exact_monotone_geometry_control.py',
               'risley_lattice/broad_wedge_geometry.py',
               'risley_lattice/broad_wedge_geometry_monotone.py',
               'risley_lattice/monotone_prism_bounds.py',
               'risley_lattice/validated_arithmetic.py')
    report['source_sha256'] = {path: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                             for path in sources}
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/exact_monotone_geometry.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable(report), indent=2)+'\n', encoding='utf-8')
    print('PASS: geometry/lever exact controls; no optical records; '+str(output))


if __name__ == '__main__':
    main()
