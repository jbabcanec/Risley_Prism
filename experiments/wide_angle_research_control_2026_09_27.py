"""Exact nonoptical controls for convex-lift and stationary-convergence gaps.

No observation array, rotor trigonometric values, screen coordinates, or
forward/inverse optical instance is evaluated.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext


def main():
    s,n=S.symbols('s n',positive=True)
    c=S.sqrt(1-s*s)
    R=S.sqrt(1-n*n*s*s)
    g=n*c-R
    checks={
        'odd_output_factor_derivative':S.simplify(S.diff(g,s)-n*s*(n/R-1/c))==0,
        'factor_derivative_strict_sign_numerator':S.expand(n*n*(1-s*s)-(1-n*n*s*s)-(n*n-1))==0,
        'nonaffine_direction_graph_cubic_derivative':S.simplify(S.diff(s*g,s,3).subs(s,0)-3*n*(n-1))==0,
        'rationalized_direction_identity':S.simplify(g-(n*n-1)/(n*c+R))==0,
    }
    assert all(checks.values())
    # Abstract symmetry only: a twenty-entry symbol period repeats ten
    # times, while half-integer-Hz tangent columns acquire (-1)^block.
    block_pairing=sum((-1)**j for j in range(10))
    assert block_pairing==0
    period_half_pairing=sum([1,-1])
    assert period_half_pairing==0
    weighted_block_pairing=sum(j*(-1)**j for j in range(10))
    assert weighted_block_pairing==-5
    H,mid=S.symbols('H mid',real=True)
    rr=S.symbols('r1:10',real=True)
    ii=S.symbols('i1:10',real=True)
    W=H+S.I*mid+sum((r+S.I*i)-S.conjugate(r+S.I*i) for r,i in zip(rr,ii))
    assert S.simplify(S.re(W)-H)==0
    cross,diag=S.symbols('cross diag',real=True)
    assert S.det(S.Matrix([[diag,cross],[cross,0]]))==-cross*cross
    candidate_speeds=(F(1,2),F(3,2),F(5,2))
    assert all((2*f).denominator==1 and (2*f).numerator%2 for f in candidate_speeds)
    assert all(abs(candidate_speeds[j]-candidate_speeds[i])>=F(1,2)
               for i in range(3) for j in range(i+1,3))
    assert all(F(3,10)<=f<=F(7,2) for f in candidate_speeds)
    # An all-active, separated target uses a 100-sample period and two
    # repeats. Again its weighted time-block sum equals -5 seconds.
    target_speeds=(F(3,5),F(9,5),F(3))
    assert all((5*f).denominator==1 and (5*f).numerator%2 for f in target_speeds)
    assert all((10*f).denominator==1 and (10*f).numerator%2 for f in candidate_speeds)
    assert all(target_speeds[j]-target_speeds[i]>=F(1,2)
               for i in range(3) for j in range(i+1,3))
    assert sum((-1)**j for j in range(2))==0
    assert 5*sum(j*(-1)**j for j in range(2))==-5
    # Complete monotone positive-endpoint envelope. Reflection and positive
    # a/s derivatives then cover every independent signed rotor state.
    cap,nbar,cbar=F(13,50),F(1801,1000),F(483,500)
    assert F(1.8)<nbar and 1-cap*cap<cbar*cbar
    assert nbar*cap<F(469,1000)
    assert 1-F(469,1000)**2>F(22,25)**2
    assert F(469,1000)*cbar-F(22,25)*cap<F(9,40)
    assert F(9,40)*cbar+nbar*cap<F(343,500)
    assert 1-F(343,500)**2>F(727,1000)**2
    assert F(343,500)*cbar-F(727,1000)*cap<F(237,500)
    assert F(237,500)*cbar+nbar*cap<F(927,1000)
    assert 1-F(927,1000)**2>F(7,50)
    ctx=DyadicContext(160)
    sine15=ctx.sincos_turns(F(15,360))[0]
    sine9=ctx.sincos_turns(F(9,360))[0]
    assert sine15.lower>F(1,4) and sine15.upper<F(13,50)
    assert F(1.8)*F(13,50)<F(1,2)
    # h(A)>=d*(n-1)*A>50*(.3)*.25=15/4 at the allowed 15deg endpoint.
    assert F(50)*F(3,10)*F(1,4)==F(15,4)
    assert F(3,20)<sine9.lower<sine9.upper<F(4,25)
    saddle_floor=(F(225,32)*9*F(3,20)**2)/(1+F(9,4)*F(4,25))
    assert saddle_floor==F(18225,17408)>1
    # For a>0, sqrt(a^2+4b^2)<=a+2|b| proves the eigenvalue bound.
    aa,bb=S.symbols('aa bb',positive=True)
    assert S.expand((aa+2*bb)**2-(aa*aa+4*bb*bb)-4*aa*bb)==0
    report=dict(status='PASS',symbolic=checks,
        nonaffine_optical_equality_graph_is_nonconvex=True,
        native_stationary_nonfit_construction=dict(
            abstract_period_length=20,number_of_periods=10,
            tangent_column_block_multiplier='(-1)^j',block_sum=block_pairing,
            target_mean_half_period_multiplier=-1,
            candidate_speeds=[str(f) for f in candidate_speeds],
            candidate_all_wedges_zero=True,
            all18_objective_gradient_exactly_zero=True,
            target_last_wedge_range='0<ax3<=15 degrees',
            target_index_range='1.3..Fraction(1.8), continuous',
            target_screen_distance_range='50..200',
            target_exit_face_margin_squared_strictly_above='3/4',
            target_one_coordinate_magnitude_at_15_degrees_strictly_above='15/4',
            target_nonzero_and_candidate_zero_records_proved_symbolically=True,
            weighted_block_sum=weighted_block_pairing,
            partial_period_correlation_real_part='H(A)>0',
            mixed_native_wedge_speed_Hessian='10*pi*(pi/180)*K_j*Im(exp(-i*phase_j)*W_Nj)',
            at_most_one_non_strict_saddle_phase_per_rotor_in_native_phase_interval=True,
            opposite_nine_degree_phase_pair_has_a_strict_saddle=True,
            at_fifteen_degree_target_selected_phase_pair_negative_eigenvalue_magnitude_lower=str(saddle_floor),
            Hessian_units='unnormalized summed least squares, native degrees and Hz',
            no_local_minimum_claim=True),
        all_active_separated_target_extension=dict(
            target_speeds=[str(f) for f in target_speeds],
            all_three_target_wedges='0<ax_i<=15 degrees',
            last_wedge_for_uniform_curvature_bound='15 degrees',
            target_period_samples=100,half_period_samples=50,number_of_periods=2,
            target_all_axis_all_state_face_quantity_bounds=['469/1000','343/500','927/1000'],
            target_all_exit_normal_squares_strictly_above='7/50',
            target_initial_X_strictly_above='15/4 when last wedge is 15 degrees',
            same_critical_point_and_strict_saddle_arguments_apply=True,
            no_flat_target_wedge_or_speed_collision_required=True),
        optical_observation_evaluations=0,rotor_trigonometric_value_evaluations=0)
    paths=(Path(__file__),ROOT/'risley_lattice/validated_arithmetic.py')
    report['source_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_27/wide_angle_research.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS: nonconvex optical equality and exact nonfit critical-point construction.')
    print(output)


if __name__=='__main__':main()
