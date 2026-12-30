"""Independent scalar/box AD controls; never optical observation arrays."""
import os
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_name]='1'
from pathlib import Path
import sys,json,hashlib
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import sympy as S
from risley_lattice.validated_arithmetic import DyadicContext,Dyadic
from risley_lattice.affine_validated_arithmetic import ArithmeticDual
from risley_lattice.physical_feature_bounds import DualSeries,uniform_linear_defect_derivatives
from risley_lattice.global_hardware_tail import broad_hardware_box,uniform_hardware_tail


def main():
    ctx=DyadicContext(160);I=ctx.interval
    coerce=lambda x:x if isinstance(x,Dyadic) else I(x)
    const=lambda x:ArithmeticDual.constant(x,2,coerce)
    order=4
    p=DualSeries([const(0)]*(order+1))
    aa=p.constant(ArithmeticDual.parameter(F(1,2),0,2,coerce))
    bb=p.constant(ArithmeticDual.parameter(F(-1,2),1,2,coerce))
    a,b,t=S.symbols('a b t')
    expression=S.sqrt(4+a*t+b*t*t)/(3-a*t+b*t*t)
    exact_checks=0
    def scalar_series(center):
        tau=DualSeries([const(center),const(1)]+[const(0)]*(order-1))
        return (4+aa*tau+bb*tau*tau).sqrt()/(3-aa*tau+bb*tau*tau)
    whole=scalar_series(I(0,1))
    for center in (0,1):
        observed=scalar_series(center)
        for j in range(order+1):
            symbolic=S.diff(expression,t,j)/S.factorial(j)
            tests=[symbolic,S.diff(symbolic,a),S.diff(symbolic,b)]
            for target,value,global_value in zip(tests,
                    [observed.coefficients[j].v]+list(observed.coefficients[j].d),
                    [whole.coefficients[j].v]+list(whole.coefficients[j].d)):
                exact=S.simplify(target.subs({a:S.Rational(1,2),b:S.Rational(-1,2),t:center}))
                assert exact.is_Rational
                rational=F(int(S.numer(exact)),int(S.denom(exact)))
                assert value.lower<=rational<=value.upper
                assert global_value.lower<=rational<=global_value.upper
                exact_checks+=1
    # A direct polynomial remainder checks the coefficient/factorial
    # convention after physical-parameter differentiation at interval tau0.
    tau=DualSeries([const(I(0,1)),const(1)]+[const(0)]*(order-1))
    polynomial=aa*tau*tau+aa*aa*tau*tau*tau
    second=polynomial.coefficients[2]
    assert second.v.lower<=F(3,4)<=second.v.upper  # F(1)-P1
    assert second.d[0].lower<=2<=second.d[0].upper  # d/da(F(1)-P1)

    # With no selected gradients, dual and existing scalar Taylor value
    # paths must give the identical rigorous remainder on the broad box.
    broad=broad_hardware_box(bits=160)
    dual=uniform_linear_defect_derivatives(broad,differentiated_coordinates=(),degree=3)
    scalar=uniform_hardware_tail(broad,polynomial_degree=3)
    assert dual['value_remainder_upper']==tuple(scalar['per_axis_remainder_upper'])
    assert dual['physical_margins']==scalar['physical_margins']

    # On the zero-wedge face, F-P1 and ALL physical first derivatives
    # vanish. This is an interval-box identity, including unknown beams.
    zero=broad_hardware_box(bits=160)
    zero[:3]=[I(0)]*3
    boundary=uniform_linear_defect_derivatives(zero,differentiated_coordinates=tuple(range(12)),degree=1)
    assert boundary['value_remainder_upper']==(0,0)
    assert all(value==0 for axis in boundary['derivative_remainder_upper'] for value in axis)
    assert boundary['minimum_physical_margin']>0

    # P0 removes the constant only. At zero wedges and normal incidence,
    # d_A(F-P0) is the usual linear gain, not an epsilon-scaled derivative.
    shape=[I(x) for x in (0,0,0,F(3,2),F(3,2),F(3,2),100,6,0,0,0,0)]
    first=uniform_linear_defect_derivatives(shape,differentiated_coordinates=(0,1,2,8,9),degree=0)
    for axis in first['derivative_remainder_upper']:
        for bound,exact in zip(axis[:3],(58,54,50)):
            assert exact<=bound<exact+F(1,10**40)
        assert axis[3:]==(0,0)
    report=dict(status='PASS',scalar_exact_value_derivative_checks=exact_checks,
        scalar_sqrt_reciprocal_and_mixed_derivatives=True,
        parameter_derivative_remainder_normalization=True,
        broad_scalar_value_tail_parity=True,physical_margin_parity=True,
        zero_wedge_all12_linear_defect_derivatives_vanish=True,
        actual_wedge_linear_gains_checked=(58,54,50),
        no_missing_wedge_scale_or_factorial=True,
        scope='Independent DualSeries algebra and whole-box controls, not a recovery guarantee',
        optical_record_evaluations=0)
    files=('risley_lattice/physical_feature_bounds.py',
           'risley_lattice/affine_validated_arithmetic.py',
           'risley_lattice/global_hardware_tail.py',
           'experiments/physical_feature_bounds_audit_control.py')
    report['source_sha256']={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
    output=ROOT/'experiments/results/constructive_turbo_2026_09_22/physical_feature_bounds_audit.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status='PASS',exact_scalar_checks=exact_checks,
        zero_wedge_all12=True,value_tail_parity=True,optical_record_evaluations=0)))


if __name__=='__main__':
    main()
