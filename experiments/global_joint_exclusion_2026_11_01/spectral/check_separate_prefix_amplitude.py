"""Exact replay and controls for separate-prefix amplitude necessities."""
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json
from pathlib import Path
import sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import separate_prefix_amplitude as sp


def main():
    started=time.perf_counter();record_path=sp.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());proof=sp.derive(record);prior=proof['original_prior']
    assert sp.verify(record,proof)
    assert {(p['sample'],p['axis']) for p in proof['ports']}=={(k,a) for k in range(200) for a in (0,1)}
    assert sp.output_upper((F(0),)*4,prior)==5*sp.G**3
    from rotor_amplitude_cuts import output_upper as uniform_upper
    for z in (F(1,20),F(1,10),F(3,10),F(1,2)):
        assert sp.output_upper((z,)*4,prior)<=uniform_upper(z)
    negative=sp.output_upper((F(-1,5),)*4,prior,details=True)
    assert tuple(p['distance_endpoint'] for p in negative['stages'])==(F(2),F(2),F(50))
    strongly_negative=sp.output_upper((F(-9,10),)*4,prior,details=True)
    assert all(p['argument_upper']<0 and p['nonnegative_source_upper']==0 for p in strongly_negative['stages'])
    # Every emitted numerical contradiction is recomputed using the complete
    # four-stage threshold recurrence, independently of the bisection shortcut.
    for p in proof['ports']:
        fresh=sp.output_upper(p['thresholds'],prior,bits=proof['bits'])
        assert fresh==p['proved_output_upper'] and fresh<p['record_reflected_lower']
        assert p['exact_contradiction_gap']==p['record_reflected_lower']-fresh
    tamper=[]
    for kind in ('threshold','axis','sample','output_upper','source','original_prior'):
        damaged=deepcopy(proof)
        if kind=='threshold':
            p=damaged['ports'][0];p['thresholds']=p['thresholds'][:3]+(p['thresholds'][3]+F(1,4096),)
        elif kind=='axis':damaged['ports'][0]['axis']=1-damaged['ports'][0]['axis']
        elif kind=='sample':damaged['ports'][0]['sample']+=1
        elif kind=='output_upper':damaged['ports'][0]['proved_output_upper']-=1
        elif kind=='source':damaged['source_hashes']['fake']='0'*64
        else:damaged['original_prior']=damaged['original_prior'][:-1]
        assert not sp.verify(record,damaged);tamper.append(kind)
    changed=deepcopy(record);changed['eta']=record['eta']*2
    assert not sp.verify(changed,proof)
    invalid=0
    for caps in ((F(1),)*4,(F(-1),)*4,(F(0),)*3,(True,F(0),F(0),F(0))):
        try:sp.output_upper(caps,prior)
        except (ValueError,TypeError):invalid+=1
        else:raise AssertionError('Invalid threshold caps accepted')

    # A native box with strictly positive beam_y, full native phases and speeds
    # separated from zero and both signed-collision bands. It demonstrates a
    # stronger SAME-PORT necessity, not feasibility of the box or survival of
    # all other constraints in the global solver.
    box=list(prior)
    box[0]=(F(123,200),F(127,200));box[1]=(F(223,200),F(227,200));box[2]=(F(323,200),F(327,200))
    box[3]=(F(17),F(18));box[4]=box[5]=(F(-18),F(-17))
    box[9]=(prior[9][0],F(33,25));box[10]=box[11]=(F(89,50),prior[10][1]);box[15]=(F(8),F(9));box=tuple(box)
    values=sp.cell_prefix_enclosure(box,40,1,1)
    chosen=next(p for p in proof['ports'] if p['sample']==40 and p['axis']==1 and p['template_index']==3)
    rejection_margin=min(z-upper for z,(_,upper) in zip(chosen['thresholds'],values));assert rejection_margin>0
    old_margin=max(lo for lo,_ in values)-chosen['old_uniform_threshold'];assert old_margin>0
    assert box[6:9]==prior[6:9]
    for j in range(3):
        assert box[j][0]>F(1,10)
        for k in range(j+1,3):
            assert box[k][0]-box[j][1]>F(1,10) and box[j][0]+box[k][0]>F(1,10)
    native_control=dict(sample=40,axis=1,sign=1,cell=box,prefix_intervals=values,
        thresholds=chosen['thresholds'],new_cut_strict_rejection_margin=rejection_margin,
        old_same_port_cut_strict_retention_margin=old_margin,full_native_phases=True,
        positive_beam_y=True,away_from_zero_and_signed_collisions_by_more_than=F(1,10),
        survival_of_other_constraints_or_physical_existence_claimed=False)
    # Save the derived certificate BEFORE reading the independently fitted
    # record-only candidate used solely as a retention control.
    output=HERE/'separate_prefix_certificate.json'
    output.write_text(json.dumps(sp.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert sp.verify(record,json.loads(output.read_text()))
    candidate_path=sp.ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters']
    point=tuple((sp.q(v),sp.q(v)) for v in candidate);cache={};minimum=None
    for p in proof['ports']:
        key=p['sample'],p['axis'],p['sign']
        if key not in cache:cache[key]=sp.cell_prefix_enclosure(point,*key)
        margin=max(lo-z for (lo,_),z in zip(cache[key],p['thresholds']))
        assert margin>0
        minimum=margin if minimum is None else min(minimum,margin)
    controls=dict(status='pass',source_hashes_at_execution=proof['source_hashes'],
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        certificate_file_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        record_file_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        exact_and_serialized_replays_passed=True,ports_recomputed=len(proof['ports']),
        unique_sample_axis_ports=len(cache),templates=len(sp.HEADS),
        uniform_comparison_controls=5,negative_distance_and_source_controls=2,
        tampering_rejected=tamper,changed_eta_rejected=True,invalid_caps_rejected=invalid,
        native_stronger_cut_control=native_control,
        candidate_used_only_for_retention=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        candidate_all_tuple_retention_count=len(proof['ports']),candidate_minimum_strict_margin=minimum,
        runtime_seconds=time.perf_counter()-started,python=sys.version,global_recovery_proved=False)
    target=HERE/'separate_prefix_controls.json';target.write_text(json.dumps(sp.plain(controls),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',certificate=str(output),controls=str(target),ports=len(proof['ports']),
        positive_beam_native_box_rejection_margin=float(rejection_margin),old_same_port_retention_margin=float(old_margin),
        candidate_minimum_margin=float(minimum),runtime_seconds=controls['runtime_seconds'],global_recovery_proved=False),indent=2),flush=True)


if __name__=='__main__':main()
