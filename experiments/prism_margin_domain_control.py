"""Symbolic boundary algebra and whole-box controls; no optical records."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[key] = '1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
import sympy as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.constructive_error_budget import serializable
from risley_lattice.prism_margin_domain import (
    common_margin_face_intervals, amplitude_interval_from_face_interval)
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    a, B, q, D, n = sp.symbols('a B q D n', real=True)
    algebra = sp.groebner([B*B+a*a-n*n, D*D+q*q-n*n], B,D,n,a,q)
    S, C = B*q-a*D, a*q+B*D
    equations = {
        'unit_boundary': S*S+C*C-n**4,
        'q_reconstruction': a*C+B*S-q*n*n,
        'T_reconstruction': B*C-a*S-D*n*n,
    }
    for name, expression in equations.items():
        assert algebra.reduce(sp.expand(expression))[1] == 0, name
    # Whole-domain branch inequalities, not tested optical instances.
    assert F(100,169) < F(3,4)  # asin(1/n)<pi/3.
    assert F(1,9) < F(3,4)     # face cap < folded endpoint sine.
    assert F(69,100) > F(16,25)
    assert F(8,9) > F(196,225)
    assert F(4,5)*F(14,15)-F(1,3) == F(31,75) > 0
    ctx = DyadicContext(160)
    assert ctx.sincos_turns(F(15,360))[0].upper < F(13,50)
    assert ctx.sincos_turns(F(18,360))[0].upper < F(1,3)
    assert ctx.sincos_turns(F(25,360))[0].upper < F(3,7)
    assert ctx.sincos_turns(F(25,360))[0].upper < F(17,40)
    indices = (F(13,10), F(1.8))

    initial = common_margin_face_intervals((-F(3,7),F(3,7)), indices,
        F(13,50), F(1,100))
    assert initial['universal_safe_face_interval'] == (-F(13,50),F(13,50))
    strong_initial = common_margin_face_intervals((-F(17,40),F(17,40)), indices,
        F(13,50), F(1,4))
    assert strong_initial['universal_safe_face_interval'] == (-F(13,50),F(13,50))
    # Exact angle transfers telescope the source gain. These constants
    # cover the entire 15-degree, common-delta=.01 branch, not a record.
    nmax = F(1.8)
    first_angle_gain, later_angle_gain = F(177,100), F(167,20)
    assert (nmax*nmax-1+F(1,4))/(nmax*nmax*F(1,4)) < first_angle_gain**2
    assert (nmax*nmax-1+F(1,100))/(nmax*nmax*F(1,100)) < later_angle_gain**2
    assert 1-F(17,40)**2 > F(9,10)**2
    source_error_factor = first_angle_gain*later_angle_gain**2/F(9,10)
    assert source_error_factor < 138
    broad = common_margin_face_intervals((-F(1,2),F(1,2)), indices,
        F(13,50), F(19,100))
    L, U = broad['universal_safe_face_interval']
    assert -F(13,50) < L < 0 < U < F(13,50)
    assert L == -U
    assert broad['possible_face_outer_interval'] == (-F(13,50),F(13,50))
    boundary = common_margin_face_intervals((-F(9,10),F(9,10)), indices,
        F(13,50), F(19,100))
    assert boundary['universal_safe_face_interval'] == (F(0),F(0))

    interval = (-F(1,10),F(1,5))
    assert amplitude_interval_from_face_interval(interval,F(1,2),F(1,3)) == (-F(1,5),F(1,3))
    assert amplitude_interval_from_face_interval(interval,-F(1,2),F(1,3)) == (-F(1,3),F(1,5))
    assert amplitude_interval_from_face_interval(interval,0,F(1,3)) == (-F(1,3),F(1,3))
    assert amplitude_interval_from_face_interval((F(1,10),F(1,5)),0,F(1,3)) is None
    report = dict(status='PASS', symbolic_boundary_identities=list(equations),
        face_sine_cap_one_third_contains_native_eighteen_degrees=True,
        whole_initial_beam_and_glass_box=initial,
        first_prism_quarter_margin=strong_initial,
        common_one_percent_margin_source_bound=dict(
            first_angular_transfer_upper=first_angle_gain,
            each_later_angular_transfer_upper=later_angle_gain,
            source_gain_lower=1/source_error_factor,
            feasible_source_interval_midpoint_error_factor=source_error_factor,
            all_other_parameters_must_be_fixed_correctly=True,
            common_exit_margin_squared=F(1,100),
            source_ambiguity_width_factor=2*source_error_factor,
            no_full_hardware_noise_claim=True),
        nontrivial_common_margin_box=broad, boundary_box=boundary,
        native_glass_upper_exact=F(1.8),
        negative_and_zero_rotor_pullbacks_checked=True,
        incoming_margin_hypothesis_is_required=True,
        optical_observation_arrays_evaluated=0, inverse_iterations_executed=0,
        no_inverse_convergence_or_full_recovery_claim=True)
    paths=(Path(__file__), ROOT/'risley_lattice/prism_margin_domain.py',
        ROOT/'risley_lattice/validated_arithmetic.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in paths}
    out=ROOT/'experiments/results/constructive_turbo_2026_09_23/prism_margin_domain.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(serializable(report),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',symbolic_identities=len(equations),
        first_prism_retains_full_fifteen_degree_range=True,
        conditional_source_error_factor=float(source_error_factor),
        nontrivial_safe_face_interval=[float(L),float(U)],optical_records=0)))


if __name__ == '__main__':
    main()
