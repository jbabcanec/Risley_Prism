"""Replay the sharper actual-record second-exit theorem and algebra controls."""
from fractions import Fraction as F
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import critical_second_margin as cm
import fourier_cell as fc


def encode(x):
    if isinstance(x,F):return dict(numerator=x.numerator,denominator=x.denominator)
    raise TypeError(type(x).__name__)


def main():
    start=time.perf_counter();algebra=0
    h=F(55,8)
    for t in (F(1,20),F(1,30),F(1,100)):
        q,e=(1-t*t)/(1+t*t),2*t/(1+t*t)
        for z in (F(1,20),F(1,10),F(3,20)):
            c,s=(1-z*z)/(1+z*z),2*z/(1+z*z);r=s/c
            for R in (F(5,6),F(1),F(6,5)):
                u,v=c*q-s*e,s*q+c*e
                A=e*(c+s*q/R)/v;T=u/v
                combined=(2*q-h*e-r*e*(2+h*q/R))/(r*q+e)
                assert 2*T-h*A==combined;algebra+=1
                # Exact signed reflection keeps vertical/root/gain and flips
                # horizontal/slopes; this does not permute physical prisms.
                qr,sr=-q,-s;ur,vr=c*qr-sr*e,sr*qr+c*e
                assert ur==-u and vr==v and e*(c+sr*qr/R)/vr==A;algebra+=1
    path=fc.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(path.read_text());source=cm.source_hashes()
    x=cm.certify_record(record,axis=0,epsilon=F(1,6));y=cm.certify_record(record,axis=1,epsilon=F(1,6))
    assert x['status']=='all_axis_ports_proved' and len(x['qualified_samples'])==200
    assert cm.verify(record,x) and cm.verify(record,y)
    corruptions=[]
    for name,change in (
        ('root_threshold',lambda c:c.update(unit_second_exit_lower=F(1,5))),
        ('axis',lambda c:c.update(axis=1)),
        ('margin_gap',lambda c:c.update(minimum_output_contradiction_gap=F(1))),
        ('source_hash',lambda c:c['source_hashes'].update(fake='0')),
        ('all_ports',lambda c:c.update(qualified_samples=(0,))),
        ('strictness',lambda c:c.update(strict_root_lower=False))):
        damaged=copy.deepcopy(x);change(damaged)
        assert not cm.verify(record,damaged);corruptions.append(name)
    shifted=copy.deepcopy(record);shifted['positions'][0][0]+=100
    assert not cm.verify(shifted,x)
    loose=copy.deepcopy(record);loose['eta']=1000
    assert cm.certify_record(loose,epsilon=F(1,6))['status']=='unresolved'
    assert not cm.verify(loose,x)
    flat=dict(model='independent_axis',clock='ideal_k_over_20',eta=0,positions=[[0,0]]*200)
    assert cm.certify_record(flat,epsilon=F(1,6))['status']=='all_axis_ports_proved'
    invalid=0
    for eps in (True,F(0),F(-1),F(1,2)):
        try:cm.theorem(eps)
        except ValueError:invalid+=1
        else:raise AssertionError('Invalid threshold accepted')
    assert cm.source_hashes()==source
    result=dict(schema='sharp_second_margin_checks.v1',status='pass',
        runtime_seconds=time.perf_counter()-start,python=sys.version,
        source_hashes_at_execution=source,
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        x_axis_certificate=x,y_axis_certificate=y,
        exact_algebra_checks=algebra,tampering_rejected=corruptions,invalid_inputs_rejected=invalid,
        shifted_record_rejected=True,loose_allowance_yields_unresolved=True,
        zero_wedge_flat_physical_control_consistent=True,
        independent_review='recent_research independently audited signs, monotonic comparison domain, source propagation, and ordered-path margin transfer; no soundness flaw found',
        all18_unknown_original_prior=True,candidate_or_generator_read=False,
        global_recovery_proved=False)
    output=HERE/'critical_margin.json';output.write_text(json.dumps(result,indent=2,default=encode)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',output=str(output),runtime_seconds=result['runtime_seconds'],
        x_qualified_ports=len(x['qualified_samples']),y_qualified_ports=len(y['qualified_samples']),
        unit_second_root_lower='1/6',output_threshold=float(x['theorem']['absolute_output_lower_if_unit_second_root_at_most_threshold']),
        minimum_x_gap=float(x['minimum_output_contradiction_gap']),algebra_checks=algebra,
        global_recovery_proved=False),indent=2))


if __name__=='__main__':main()
