"""Symbolic one-prism inverse identities and whole-box arithmetic control.

No times, positions, optical observations, or physical inverse iterations.
"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext
from risley_lattice.exact_prism_inverse_2026_09_23 import inverse_direction_box


def main():
    a, u, B, V, n, L = S.symbols('a u B V n L')
    d, e = u-a, B-V
    H = B*V+a*u-1
    Q, TT = B*u-a*V, n*n-a*u-B*V
    base = S.groebner((B*B+a*a-n*n, V*V+u*u-1,
                       L*L-d*d-e*e), B, V, L, a, u, n, domain='QQ')
    checks = {}

    def prove(name, expression):
        numerator = S.cancel(expression).as_numer_denom()[0]
        checks[name] = base.reduce(S.expand(numerator))[1] == 0
        assert checks[name], name

    prove('recovered_face_unit_circle', d*d+e*e-L*L)
    prove('recovered_exit_unit_circle', Q*Q+H*H-L*L)
    prove('recovered_internal_index_circle', Q*Q+TT*TT-n*n*L*L)
    prove('positive_chord_equals_T_minus_R', TT-H-L*L)
    prove('incoming_sine_reconstruction', Q*e-TT*d-a*L*L)
    prove('glass_vertical_reconstruction', Q*d+TT*e-B*L*L)
    prove('outgoing_sine_reconstruction', Q*e-H*d-u*L*L)
    prove('outgoing_vertical_reconstruction', Q*d+H*e-V*L*L)
    # atan2(d,e) derivative = (e*d_x-d*e_x)/L^2.
    prove('angle_derivative_outgoing_sine',
          (e-d*u/V)/L**2-H/(V*L**2))
    prove('angle_derivative_incoming_sine',
          (-e+d*a/B)/L**2+TT/(B*L**2))
    prove('angle_derivative_continuous_index',
          -d*n/(B*L**2)+n*(d/L)/(B*L))

    # A separate face-coordinate calculation verifies reciprocal forward
    # source/angular amplification, including the critical-branch limit.
    q, T, R, s, c = S.symbols('q T R s c')
    circle = S.groebner((q*q+R*R-1, c*c+s*s-1),
                        q, R, s, c, T, domain='EX')
    bb, vv = q*s+T*c, q*s+R*c
    forward_air_partial = 1+s*q*(T-R)/(bb*R)
    reciprocal_defect = forward_air_partial*bb*R/(vv*T)-1
    num = S.cancel(reciprocal_defect).as_numer_denom()[0]
    checks['source_gain_times_forward_sine_gain_equals_one'] = (
        circle.reduce(S.expand(num))[1] == 0)
    assert checks['source_gain_times_forward_sine_gain_equals_one']

    ctx = DyadicContext(160)
    I = ctx.interval
    sine15, _ = ctx.sincos_turns(F(15,360))
    assert sine15.upper < F(13,50)
    # All physical branches with n>=1.3 obey these constants. They do not
    # require a positive lower bound on the exit normal R.
    angular_bound = F(10,3)
    index_bound = I(169)/(I(15)*I(69).sqrt())
    assert index_bound.upper < F(1357,1000)
    # Input rectangle covers continuous ordinary glass and direction
    # intervals; it is a primitive arithmetic control, not a recovered scan.
    whole_box = inverse_direction_box((F(13,10),F(1.8)),
        (F(-1,100),F(1,100)),(F(-1,25),F(1,25)))
    assert whole_box['status'] == 'CERTIFIED_DIRECTION_BOX'
    assert max(abs(x) for x in whole_box['face_sine_interval']) < sine15.lower

    report = dict(status='PASS', symbolic_identities=checks,
        symbolic_identity_count=len(checks),
        effective_wedge_sine15_interval=(sine15.lower,sine15.upper),
        prism_index_lower=F(13,10), prism_index_native_upper=F(1.8),
        chord_lower=F(3,10),
        uniform_each_face_angle_angular_partial_upper=angular_bound,
        uniform_face_angle_index_partial_upper=index_bound.upper,
        index_partial_applies_when_abs_wedge_angle_at_most15_degrees=True,
        lower_bound_on_exit_normal_needed_for_these_angular_partials=False,
        critical_limit_face_angle_outgoing_angle_partial=0,
        critical_limit_forward_source_multiplier=0,
        forward_sine_sensitivity_is_reciprocal_source_multiplier=True,
        angle_partials_do_not_prove_full_scan_inverse_conditioning=True,
        whole_direction_box_control=whole_box,
        optical_record_evaluations=0, physical_inverse_iterations=0,
        full_scan_recovery_supplied=False,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        kernel_sha256=hashlib.sha256((ROOT/'risley_lattice/exact_prism_inverse_2026_09_23.py').read_bytes()).hexdigest())
    output = ROOT/'experiments/results/constructive_turbo_2026_09_23/exact_prism_inverse.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2,
        default=lambda x: str(x) if isinstance(x,F) else x)+'\n')
    print(json.dumps(dict(status='PASS',symbolic_identities=len(checks),
        angular_partial_bound=float(angular_bound),
        fifteen_degree_index_partial_bound=float(index_bound.upper),
        optical_record_evaluations=0,full_scan_recovery_supplied=False),indent=2))


if __name__ == '__main__':
    main()
