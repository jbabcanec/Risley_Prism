"""Rational feature-profile and native-index symmetry controls; no optics."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
from fractions import Fraction as F
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import sympy as S
from risley_lattice.feature_profile_residual import (
    projected_profile_sup_bound,projected_profile_rms_factor,normal_cone_ellipse_gain)
from risley_lattice.constructive_error_budget import serializable


def main():
    # F(z)=(z,z), P=(1,0), E=(1,0)^T. This is a scalar feature control,
    # not an optical observation. Its second-axis factor2 is sharp.
    linear=projected_profile_sup_bound(contraction=0,feature_noise_gain=1,
        complement_noise_row_gains=(0,1),complement_derivative_row_norms=(0,1),
        lifting_row_norms=(1,0),full_derivative_row_norms=(1,1),input_error=F(1,8),
        iterations=1,feature_diameter=2)
    assert linear['per_axis_exact_fixed_point_noise_factors']==(1,2)
    assert linear['per_axis_full_record_residual_upper'][1]==F(1,4)
    rms=projected_profile_rms_factor(contraction=0,extractor_norm=1,
        lifting_norm=1,complement_derivative_norm=1)
    assert rms['squared_noise_factor_upper']==2
    orthogonal=projected_profile_rms_factor(contraction=0,extractor_norm=1,
        lifting_norm=1,complement_derivative_norm=0)
    assert orthogonal['squared_noise_factor_upper']==1
    # Nonlinear rational control, including adversarial noise that puts the
    # projected fixed point on the boundary of K=[-1,1].
    nonlinear=[]
    for eta in (F(1,8),F(2)):
        z=F(1)
        for j in range(9):
            bound=projected_profile_sup_bound(contraction=F(1,4),feature_noise_gain=1,
                complement_noise_row_gains=(0,1),complement_derivative_row_norms=(0,1),
                lifting_row_norms=(1,0),full_derivative_row_norms=(F(5,4),1),
                input_error=eta,iterations=j,feature_diameter=2)
            actual=(abs(eta-z-z*z/8),abs(-eta-z))
            assert all(x<=b for x,b in zip(actual,bound['per_axis_full_record_residual_upper']))
            if j<8:z=min(F(1),max(F(-1),eta-z*z/8))
        nonlinear.append(dict(input_error=eta,final_point=z,bound=bound))
    # Exact finite-index facts for the physical factor-two construction.
    # At .5Hz and dt1/20, rotor phase is k/40 turns. No optical values are
    # formed; the quarter turn is an index permutation of native200.
    assert all((k-10)%40==((k-10)%200)%40 for k in range(200))
    assert all((k+20)%40==(k%40+20)%40 for k in range(200))
    assert sorted((k-10)%200 for k in range(200))==list(range(200))
    x=S.symbols('x');cyclo=S.Poly(S.cyclotomic_poly(200,x),x)
    for m in (5,12,27):
        polynomial=S.Poly(sum(x**((m*k)%200) for k in range(200)),x)
        assert polynomial.rem(cyclo).is_zero
    speeds=(F(27,10),F(6,5),F(1,2))
    assert min(map(abs,speeds))>=F(3,10) and max(map(abs,speeds))<=F(7,2)
    assert min(abs(a-b) for i,a in enumerate(speeds) for b in speeds[:i])>=F(1,2)
    n=F(3,2);a=F(1,80);d=F(100)
    # sqrt(1-s²)>=1-|s| and sqrt(1-n²s²)>=1-n|s| prove a
    # positive denominator and outgoing sine below1 on the whole interval.
    denominator_lower=n*(1-a)+(1-n*a)
    outgoing_upper=(n*n-1)*a/denominator_lower
    assert denominator_lower>0 and outgoing_upper<1 and 1-n*n*a*a>0
    endpoint_amplitude_lower=d*(n-1)*a
    assert endpoint_amplitude_lower==F(5,8)>F(1,100000)
    report=dict(status='PASS',linear_profile=linear,linear_rms_factor=rms,
        orthogonal_linear_rms_factor=orthogonal,nonlinear_boundary_controls=nonlinear,
        physical_obstruction_native_speeds=speeds,
        native_quarter_turn_permutation_exact=True,odd_half_turn_pairing_exact=True,
        native_constant_sine_orthogonality_exact=True,
        last_wedge_endpoint_amplitude_lower=endpoint_amplitude_lower,
        outgoing_sine_uniform_upper=outgoing_upper,
        physical_profile_factor_two_obstruction_uses_no_record_values=True,
        outer_seven_coordinate_search_solved=False,optical_record_evaluations=0)
    files=('risley_lattice/feature_profile_residual.py','experiments/feature_profile_residual_control.py')
    report['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    out=ROOT/'experiments/results/constructive_turbo_2026_09_22/feature_profile_residual.json'
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',sharp_sup_factor=2,native_permutation_proved=True,
                         projected_boundary_controls=True,optical_record_evaluations=0)))


if __name__=='__main__':main()
