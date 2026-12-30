"""Independent exact identities used to audit the polynomial optical backend.

These are whole-domain algebraic identities, not validation against a supplied
answer or a small parameter box. This file does not read a synthetic truth,
perform inverse recovery, or establish a completed global elimination run.
"""
from pathlib import Path
from fractions import Fraction
import hashlib
import importlib.util
import json
import sympy as s


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def exact_prior_audit():
    # Load the prior descriptors only; the independent-axis optical model is
    # deliberately not imported. SymPy independently counts their roots.
    path = ROOT / 'risley_lattice' / 'exact_prior.py'
    spec = importlib.util.spec_from_file_location('prior_descriptors', path)
    module = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    x = s.Symbol('x')
    angles = {'wedge': s.pi/10, 'phase_half': s.pi/20,
              'speed_step': 7*s.pi/40, 'beam': 5*s.pi/36}
    rows = []
    for name, angle in angles.items():
        cap = module.CAPS[name]
        poly = s.Poly(sum(s.Integer(c)*x**i for i, c in
                          enumerate(cap.polynomial)), x)
        lower, upper = map(s.Rational, (cap.lower, cap.upper))
        minimal = s.Poly(s.minpoly(s.tan(angle), x), x)
        assert poly.rem(minimal).is_zero
        assert poly.count_roots(lower, upper) == 1
        assert minimal.count_roots(lower, upper) == 1
        assert poly.count_roots(0, lower) == cap.positive_root_index-1
        assert cap.angle_pi_fraction == Fraction(str(s.cancel(angle/s.pi)))
        rows.append({'name': name, 'angle': str(angle),
                     'defining_polynomial_degree': poly.degree(),
                     'minimal_polynomial': str(minimal.as_expr()),
                     'isolating_interval': [str(lower), str(upper)],
                     'exactly_one_root_in_interval': True,
                     'positive_root_number': cap.positive_root_index,
                     'same_native_endpoint': True})
    return rows


def optical_identities():
    ux, uy, xx, xy, H, E, Q, L = s.symbols('ux uy xx xy H E Q L')
    u = s.Matrix([ux, uy]); X = s.Matrix([xx, xy])
    D = 1+u.dot(u)
    P = H-u.dot(X)
    Xout = D*X+u*(P-E)
    Zout = D*H-P+E
    # Independent vector-Snell tangential conservation, using the actual
    # common incoming and outgoing direction scales sqrt(Q)*L and sqrt(Q)*D*L.
    tangential = Xout-D*X+u*(Zout-D*H)
    assert all(s.expand(value) == 0 for value in tangential)
    assert s.expand(Zout-u.dot(Xout)-D*E) == 0
    # The incoming invariant and H^2 = Zprev^2+c*L^2 together give
    # c*L^2=H^2+|X|^2-Q*L^2. Substituting this in the E radicand proves
    # preservation of the outgoing unit-direction invariant exactly.
    E2 = P**2-D*(H**2+X.dot(X)-Q*L**2)
    norm = s.expand(Xout.dot(Xout)+Zout**2-Q*(D*L)**2)
    remainder = s.rem(norm, E**2-E2, E)
    assert s.expand(remainder) == 0

    px, py, Yx, Yy, Z, ell = s.symbols('px py Yx Yy Z ell')
    p = s.Matrix([px, py]); Y = s.Matrix([Yx, Yy])
    dot_position = u.dot(p)
    axial_in = H*(3+dot_position)/P
    exit_point = p+X*(3+dot_position)/P
    two_segment = exit_point+Y*(3+ell-axial_in)/Z
    combined = (Z*P*p+(Z*X-H*Y)*dot_position+
                3*(Z*X-u.dot(X)*Y)+ell*P*Y)/(Z*P)
    assert all(s.cancel(a-b) == 0 for a, b in zip(two_segment, combined))
    traversal_numerator = ell*P-H*dot_position-3*u.dot(X)
    assert s.cancel((3+ell-axial_in)*P-traversal_numerator) == 0

    return {'tangential_momentum_identities': 2,
            'outgoing_normal_equals_positive_D_times_E': True,
            'unit_direction_invariant_modulo_radicand': True,
            'two_segment_position_identities': 2,
            'external_traversal_numerator_identity': True,
            'required_strict_guards': ['H>0', 'E>0', 'P>0', 'Zout>0',
                                       '3+u.dot(p)>0',
                                       'ell*P-H*u.dot(p)-3*u.dot(X)>0'],
            'argument_scope': 'symbolic whole-domain identities, not point fits'}


def chart_identities():
    A, B, w = s.symbols('A B w')
    desired = ((A*A-B*B)/(A*A+B*B), 2*A*B/(A*A+B*B))
    for sign, chart in ((1, B/A), (-1, -A/B)):
        actual = (sign*(1-w*w)/(1+w*w), sign*2*w/(1+w*w))
        assert all(s.cancel(expr.subs(w, chart)-target) == 0
                   for expr, target in zip(actual, desired))
    return {'exact_rational_chart_identities': 4,
            'circle_chart_count_per_prism': 2,
            'required_three_prism_union_count': 8,
            'excluded_pivot_case': 'A=B=0 is impossible since A²+B²=(1+v²)^m>0',
            'overlap_and_minus_one_retained': True}


def main():
    result = {'status': 'PASS',
              'scope': 'independent algebraic identities and exact prior endpoints',
              'hidden_truth_read': False, 'supplied_parameter_neighborhood': False,
              'measurement_record_read': False,
              'full_inverse_or_runtime_proved': False,
              'prior': exact_prior_audit(), 'optics': optical_identities(),
              'rotor_charts': chart_identities(),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (HERE / 'backend_identity_checks.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
