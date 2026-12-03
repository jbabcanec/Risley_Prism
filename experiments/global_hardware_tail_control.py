"""Broad BOX Taylor envelopes only. No sampled physical observations."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.set_int_max_str_digits(0)
from risley_lattice.global_hardware_tail import (
    broad_hardware_box,normal_observable_box,uniform_hardware_tail,
    surrogate_compatibility_bound,_axis_with_margins)
from risley_lattice.validated_arithmetic import DyadicContext,_FormalSeries,physical_axis_formula
from risley_lattice.constructive_error_budget import serializable


def main():
    ctx=DyadicContext(128)
    sine25,_=ctx.sincos_turns(F(25,360))
    assert sine25.upper<F(43,100)
    cases=[]
    for maximum,degree in ((F(1,80),6),(F(1,80),8),(F(1,40),10)):
        box=broad_hardware_box(maximum)
        row=uniform_hardware_tail(box,polynomial_degree=degree)
        row['family']='full glass, geometry, sources and beams; bounded wedge sines'
        row['wedge_sine_upper']=maximum
        assert row['minimum_physical_margin']>0
        cases.append(row)
    assert cases[0]['maximum_remainder_upper']<F(542,10**8)
    assert cases[1]['maximum_remainder_upper']<F(582,10**10)
    assert cases[2]['maximum_remainder_upper']<F(517,10**8)
    # Broad normal observable family, not a physical data example. All glass
    # and geometry coordinates vary independently across the original prior.
    leading=(F(927,3200),F(863,2048),-F(5,16))
    normal=[]
    for degree in (6,8):
        row=uniform_hardware_tail(normal_observable_box(leading),polynomial_degree=degree)
        row['family']='full normal-beam hardware with fixed leading coefficients'
        normal.append(row)
    assert normal[0]['maximum_remainder_upper']<F(1962,10**9)
    assert normal[1]['maximum_remainder_upper']<F(151,10**10)
    # Box-expression parity against the preexisting exact Snell formula;
    # this is an interval coefficient calculation, never a time-grid call.
    degree=7;I=ctx.interval;p=_FormalSeries([I(0)]*(degree+1))
    shape=[p.constant(x) for x in broad_hardware_box()]
    rotors=[p.constant(I(-1,1)) for _ in range(3)]
    tau=_FormalSeries([I(0,1),I(1)]+[I(0)]*(degree-1))
    left=_axis_with_margins(shape,rotors,tau,0,{})
    right=physical_axis_formula(shape,rotors,tau,0)
    assert [(x.lo,x.hi) for x in left.coefficients]==[(x.lo,x.hi) for x in right.coefficients]
    rt=cases[1]['maximum_remainder_upper']
    conditional=surrogate_compatibility_bound(F(1,100000),rt,rt,fit_gap=F(1,10**8))
    assert conditional<F(1013,10**8)
    report=dict(status='PASS',broad_box_cases=cases,normal_observable_cases=normal,
                source_axis_expression_parity=True,beam_prior_covered=True,
                conditional_physical_surrogate_minimax_output_bound=conditional,
                conditional_bound_requires_unsolved_physical_manifold_minimax=True,
                this_is_not_a_recovery_certificate=True,optical_record_evaluations=0)
    paths=['risley_lattice/global_hardware_tail.py','risley_lattice/validated_arithmetic.py',
           'experiments/global_hardware_tail_control.py']
    report['source_sha256']={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths}
    out=ROOT/'experiments/results/constructive_turbo_2026_09_22/global_hardware_tail.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(serializable(report),indent=2)+'\n')
    print(json.dumps(dict(status='PASS',broad_tails=[float(x['maximum_remainder_upper']) for x in cases],
        normal_tails=[float(x['maximum_remainder_upper']) for x in normal],
        conditional_output_bound=float(conditional),optical_record_evaluations=0)))


if __name__=='__main__':main()
