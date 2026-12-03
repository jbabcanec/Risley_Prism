"""Symbolic interface identities and exact derivative boxes; no optical data."""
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
from risley_lattice.broad_wedge_inverse import direct_wedge_gain_box
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.validated_arithmetic import DyadicContext


def symbolic_interface_controls():
    import sympy as sp
    a, s, n = sp.symbols('a s n', real=True)
    B, c = sp.sqrt(n*n-a*a), sp.sqrt(1-s*s)
    q, T = a*c+B*s, B*c-a*s
    R = sp.sqrt(1-q*q)
    U, V = q*c-R*s, q*s+R*c
    D = (n*n-1)/(T+R)
    M = B*R/(V*T)
    Vin = sp.sqrt(1-a*a)
    contact = B/T*(s+q*R*V/T)
    Ma = -s*D/(B*V*T)*(T+q*q/R+q*U*T/(R*V)+q*q/T)
    ratio = 1+s*D*(U+a)/(V*(Vin+V))
    equations = (
        U-a-s*D,
        M-(1-s*q*D/(V*T)),
        sp.diff(U, a)-(1+s*q*D/(B*R)),
        sp.diff(U, s)-D*(1+s*q/(c*R)),
        sp.diff(M, a)-Ma,
        sp.diff(M, s)+contact*sp.diff(U/V, s),
        Vin/V-ratio,
        sp.diff(U/V, a)*Vin**3-(1+s*q*D/(B*R))*ratio**3,
    )
    # Choose exact rational q,T,R,s,c; their inverse rotation gives a,B.
    # These are local algebra fixtures, not complete prism traces.
    fixtures = []
    for sign in (-1, 1):
        for ss, cc in ((sp.Rational(20, 101), sp.Rational(99, 101)), (sp.Rational(0), sp.Rational(1))):
            aa = sign*(sp.Rational(4, 5)*cc-sp.Rational(3, 2)*ss)
            fixtures.append({a: aa, s: sign*ss, n: sp.Rational(17, 10)})
        fixtures.append({a: -sign*sp.Rational(9, 10), s: sign*sp.Rational(3, 5), n: sp.Rational(3, 2)})
    for point in fixtures:
        for expression in equations:
            assert sp.simplify(expression.subs(point)) == 0
    # Centered position and angle-gain cancellation are independent of
    # Snell: verify the chain rule over freely symbolic local derivatives.
    x, x0, h, tg, tg0, mm, ll, tt, tt0 = sp.symbols('x x0 h tg tg0 m l t t0')
    centered = mm*(x-x0)+(mm-1)*(x0+h*tg0)+mm*h*(tg-tg0)+ll*(tt-tt0)
    assert sp.expand(centered-((x+h*tg)*mm+ll*tt-(x0+h*tg0+ll*tt0))) == 0
    u, v, e, theta, ep = sp.symbols('u v e theta ep')
    denominator = v*v+(u+v*e)**2
    assert sp.expand(denominator-(1+2*u*v*e+v*v*e*e)).subs(u*u, 1-v*v).expand() == 0
    # d[tan(theta)+e]/[1+(tan(theta)+e)^2]
    assert sp.cancel((theta/v**2+ep)/(1+(u/v+e)**2)-(theta+v*v*ep)/denominator) == 0
    return dict(exact_interface_identity_count=len(equations)*len(fixtures),
        exact_centering_and_angle_cancellation_controls=3,
        complete_optical_traces_evaluated=0)


def flat_controls():
    glasses = (F(13, 10), F(3, 2), F(1.8))
    d, g = F(100), F(6)
    expected = ((glasses[0]-1)*(d+2*g+3/glasses[1]+3/glasses[2])/d,
                (glasses[1]-1)*(d+g+3/glasses[2])/d, glasses[2]-1)
    raw = direct_wedge_gain_box(tuple((v, v) for v in glasses), (d, d),
        (g, g), (0, 0), 0, source_interval=(0, 0), distance_normalized=False)
    normalized = direct_wedge_gain_box(tuple((v, v) for v in glasses), (d, d),
        (g, g), (0, 0), 0, source_interval=(0, 0))
    glass_normalized = direct_wedge_gain_box(tuple((v, v) for v in glasses), (d, d),
        (g, g), (0, 0), 0, source_interval=(0, 0), glass_gain_normalized=True)
    for row, values in ((raw['effective_wedge_gain_intervals'], tuple(d*v for v in expected)),
                        (normalized['effective_wedge_gain_intervals'], expected),
                        (normalized['angle_flattened_wedge_gain_intervals'], expected)):
        for (lo, hi), value in zip(row, values):
            assert lo <= value <= hi and hi-lo < F(1, 10**30)
    assert normalized['source_gain_interval'] == (1, 1)
    assert normalized['angle_flattened_source_gain_interval'] == (1, 1)
    assert normalized['angle_flattening_denominator_interval'] == (1, 1)
    for field in ('effective_wedge_gain_intervals', 'angle_flattened_wedge_gain_intervals'):
        for (lo, hi), gain, glass in zip(glass_normalized[field], expected, glasses):
            value = gain/(glass*glass-1)
            assert lo <= value <= hi and hi-lo < F(1, 10**30)
    assert glass_normalized['source_gain_interval'] == (1, 1)
    assert glass_normalized['angle_flattened_source_gain_interval'] == (1, 1)
    return dict(exact_flat_normal_wedge_gains=expected,
                raw_distance_and_angle_scalings_checked=True,
                own_glass_factor_removed_before_propagation_checked=True,
                source_gain_exactly_one=True)


def state_box_control():
    ctx = DyadicContext(128)
    sine5, _ = ctx.sincos_turns(F(5, 360))
    sine25, _ = ctx.sincos_turns(F(25, 360))
    a = F(7, 80)
    assert sine5.upper < a
    kwargs = dict(glass_intervals=((F(1.8), F(1.8)),)*3,
        distance_interval=(100, 100), gap_interval=(6, 6),
        beam_sine_interval=(sine25.lower, sine25.upper), wedge_sine_upper=a,
        source_interval=(-5, 5))
    whole = direct_wedge_gain_box(**kwargs)
    cells = tuple(product(((-a, F(0)), (F(0), a)), repeat=3))
    bounds = [direct_wedge_gain_box(**kwargs, effective_wedge_intervals=cell) for cell in cells]
    gains = tuple((min(row['angle_flattened_wedge_gain_intervals'][i][0] for row in bounds),
                   max(row['angle_flattened_wedge_gain_intervals'][i][1] for row in bounds)) for i in range(3))
    source = (min(row['angle_flattened_source_gain_interval'][0] for row in bounds),
              max(row['angle_flattened_source_gain_interval'][1] for row in bounds))
    for inner, outer in zip(gains, whole['angle_flattened_wedge_gain_intervals']):
        assert outer[0] <= inner[0] <= inner[1] <= outer[1]
    assert whole['angle_flattened_source_gain_interval'][0] <= source[0] <= source[1] <= whole['angle_flattened_source_gain_interval'][1]
    # This plugs derivative boxes into the separately proved joint-source
    # sampling formula. It is one hardware-fiber diagnostic, not a cover.
    rel = tuple((hi-lo)/(hi+lo) for lo, hi in gains)
    c0, radius = (source[0]+source[1])/2, (source[1]-source[0])/2
    gamma, rms2 = F(18, 25), F(211, 400)
    q2 = (2/gamma)*rms2*sum((r*r for r in rel), F(0))/(1-radius*radius/(gamma*c0*c0))
    assert q2 < F(9, 10)**2
    return dict(wedge_sine_upper=a, certified_angle_degrees_at_least=5,
        sine_of_five_degrees_upper=sine5.upper, complete_state_cell_count=8,
        state_cells=cells, angle_gain_union=gains, angle_source_gain_union=source,
        joint_source_formula_squared_q=q2,
        minimum_physical_margin=min(row['minimum_physical_margin'] for row in bounds),
        only_declared_hardware_fiber_covered=True,
        full_hardware_cover_or_recovery_proved=False,
        optical_record_evaluations=0)


def main():
    symbolic, flat, state = symbolic_interface_controls(), flat_controls(), state_box_control()
    paths = [Path(__file__), ROOT/'risley_lattice/broad_wedge_inverse.py',
        ROOT/'risley_lattice/validated_arithmetic.py']
    result = dict(status='PASS', symbolic=symbolic, flat=flat,
        five_degree_complete_state_box_diagnostic=state,
        independent_recurrence_audit=dict(status='PASS', auditor='harmonic_physical_init',
            scope='centered position and air differences, angular sensitivity, contact term, tangent conversion, p/d source normalization',
            independent_general_identity_proof='EXACT_MONOTONE_WEDGE_KERNEL_AUDIT_2026_09_22.md'),
        exact_chain_rule_not_Taylor_remainder=True,
        generic_native_rotors_supported_by_effective_state_enclosure=True,
        sampling_contraction_theorem_supplied_separately=True,
        global_hardware_cover_supplied_separately=True,
        physical_inverse_executed=False, optical_record_evaluations=0,
        hashes={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    output = ROOT/'experiments/results/constructive_turbo_2026_09_22/broad_wedge_inverse.json'
    output.write_text(json.dumps(serializable(result), indent=2)+'\n')
    print(json.dumps(dict(status='PASS', exact_interface_identity_checks=symbolic['exact_interface_identity_count'],
        complete_state_cells=8, squared_q_upper=float(state['joint_source_formula_squared_q']),
        minimum_margin=float(state['minimum_physical_margin']), optical_record_evaluations=0)))


if __name__ == '__main__':
    main()
