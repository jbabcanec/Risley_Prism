"""A priori angular branch envelopes at five and ten degree wedge scales.

Only three scalar direction-envelope inequalities are propagated. There
are no sample times, positions, optical records or recovery trials.
"""
from fractions import Fraction as F
from pathlib import Path
import sys, json, hashlib
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.validated_arithmetic import DyadicContext


def envelope(wedge_sine, *, bits=160):
    ctx=DyadicContext(bits);I=ctx.interval
    nlo,nhi=F(13,10),F(1.8)
    n=I(nhi);a,_=ctx.sincos_turns(F(25,360))
    s=I(*wedge_sine);c=(1-s*s).sqrt()
    rows=[]
    for index in range(3):
        # This lower bound holds throughout the incoming symmetric domain,
        # so q is increasing in both incoming direction and effective tilt.
        internal_lower=(I(nlo*nlo-a.upper*a.upper).sqrt()*c-a.upper*s).lower
        assert internal_lower>0
        B=(n*n-a*a).sqrt();q=a*c+B*s;T=B*c-a*s
        row=dict(prism=index+1,incoming_absolute_sine_upper=a.upper,
                 universal_internal_normal_lower=internal_lower,
                 aligned_q_interval=(q.lower,q.upper))
        if q.lower>1:
            row['aligned_corner_TIR_proved']=True
            rows.append(row)
            return dict(transmission_proved=False,aligned_TIR_counterexample=True,
                        rows=rows,coordinate_records_evaluated=0)
        assert q.upper<1
        R=(1-q*q).sqrt()
        outgoing=a+s*(n*n-1)/(T+R)
        assert outgoing.upper<1
        row.update(uniform_exit_TIR_margin_lower=1-q.upper*q.upper,
                   outgoing_absolute_sine_upper=outgoing.upper,
                   uniform_outgoing_vertical_squared_lower=1-outgoing.upper*outgoing.upper)
        rows.append(row);a=outgoing
    return dict(transmission_proved=True,aligned_TIR_counterexample=False,
                rows=rows,coordinate_records_evaluated=0)


def main():
    ctx=DyadicContext(160)
    sine5,_=ctx.sincos_turns(F(5,360))
    a=F(7,80)
    assert sine5.upper<a
    five=envelope((a,a))
    assert five['transmission_proved']
    assert min(row['uniform_exit_TIR_margin_lower'] for row in five['rows'])>F(47,100)
    sine10,_=ctx.sincos_turns(F(10,360))
    ten=envelope((sine10.lower,sine10.upper))
    assert ten['aligned_TIR_counterexample']
    assert ten['rows'][-1]['aligned_q_interval'][0]>F(1047,1000)
    report=dict(status='PASS',
        mathematical_scope='Analytic monotone angular envelopes, not optical coordinate evaluation',
        glass_prior=(F(13,10),F(1.8)),beam_angle_absolute_upper_degrees=25,
        five_degree_effective_sine_cube=a,
        five_degree_all_direction_branches=five,
        ten_degree_aligned_direction_counterexample=ten,
        branch_monotonicity_requires_positive_internal_normal=True,
        monotonicity_proof_in_note='paper/EXACT_MONOTONE_WEDGE_BRANCH_2026_09_22.md',
        distance_gap_and_source_do_not_enter_direction_envelope=True,
        all_five_degree_wedge_recovery_proved=False,
        ten_degree_physical_margin_subfamilies_not_excluded=True,
        optical_sample_arrays_evaluated=0,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target=ROOT/'experiments/results/constructive_turbo_2026_09_22/exact_monotone_wedge_branch.json'
    target.write_text(json.dumps(report,indent=2,default=lambda v:str(v) if isinstance(v,F) else v)+'\n')
    print(json.dumps(dict(status='PASS',
        five_degree_minimum_TIR_margin=float(min(row['uniform_exit_TIR_margin_lower'] for row in five['rows'])),
        five_degree_final_direction_sine_upper=float(five['rows'][-1]['outgoing_absolute_sine_upper']),
        ten_degree_third_q_lower=float(ten['rows'][-1]['aligned_q_interval'][0]),
        optical_sample_arrays_evaluated=0),indent=2))


if __name__=='__main__':main()
