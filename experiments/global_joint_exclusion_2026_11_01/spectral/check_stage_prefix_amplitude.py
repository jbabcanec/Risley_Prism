"""Replay, gain improvement, positive-beam control and point retention."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys,time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import stage_prefix_amplitude as sp


def main():
    start=time.perf_counter();record_path=sp.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());proof=sp.derive(record);prior=proof['original_prior'];gs=proof['gain_caps']
    assert sp.verify(record,proof)
    # Public foundation copies cannot poison the private proved state.
    modified,_=sp.foundations();modified['gain_closed_uppers']=(F(0),)*3
    assert sp.digest(sp.derive(record))==sp.digest(proof)
    old_common=sp.old.prefix.derive(record);old_map={(p['sample'],p['axis'],p['sign']):p for p in old_common['ports']}
    common={};improvements=[]
    for p in proof['ports']:
        fresh=sp.output_upper(p['thresholds'],prior,gs,bits=proof['bits'])
        assert fresh==p['proved_output_upper'] and fresh<p['record_reflected_lower']
        assert p['exact_contradiction_gap']==p['record_reflected_lower']-fresh
        if p['kind']=='terminal_pair':
            assert p['active_prefix_indices']==(2,3) and p['thresholds'][:2]==(F(17,40),F(4,5))
        else:
            assert p['active_prefix_indices']==(0,1,2,3);common[p['sample'],p['axis'],p['sign']]=p
    for key,p in old_map.items():
        assert key in common and common[key]['thresholds'][0]>=p['threshold']
        improvements.append(common[key]['thresholds'][0]-p['threshold'])
    assert min(improvements)>0 and proof['common_ports']>len(old_map)
    K=gs[0]*gs[1]*gs[2]
    assert sp.output_upper((F(0),)*4,prior,gs)==5*K
    negative=sp.output_upper((F(-1,5),)*4,prior,gs,details=True)
    assert tuple(r['distance_endpoint'] for r in negative['stages'])==(F(2),F(2),F(50))
    tamper=[]
    for field in ('gain_caps','clip_caps','active_indices','threshold','source'):
        bad=deepcopy(proof)
        if field=='gain_caps':bad['gain_caps']=(F(1),)*3
        elif field=='clip_caps':bad['clip_caps']=(None,F(1,2),F(1,2),None)
        elif field=='active_indices':
            p=next(p for p in bad['ports'] if p['kind']=='terminal_pair');p['active_prefix_indices']=(0,1,2,3)
        elif field=='threshold':bad['ports'][0]['thresholds']=(F(0),)*4
        else:bad['source_hashes']['fake']='0'*64
        assert not sp.verify(record,bad);tamper.append(field)
    changed=deepcopy(record);changed['eta']*=2
    assert not sp.verify(changed,proof)

    # A data-selected high-Y sample and a fixed native cancellation box.
    # Speeds are chosen by a quarter-turn phase at this sample, never by fit.
    k=max(range(1,len(record['positions'])),key=lambda j:record['positions'][j][1])
    m=(F(3,5)*k/20-F(1,4)).__ceil__();radius=F(1,10000)
    box=list(prior)
    for j in range(3):
        center=F(20,k)*(m+j+F(1,4));box[j]=(center-radius,center+radius)
        box[6+j]=(F(-2),F(2))
    box[3]=(F(17),F(18));box[4]=box[5]=(F(-18),F(-17))
    box[9]=(prior[9][0],F(33,25));box[10]=box[11]=(F(89,50),prior[10][1]);box[15]=(F(15),F(16));box=tuple(box)
    raw=sp.old.cell_prefix_enclosure(box,k,1,1);clipped=sp.clipped_prefix_enclosure(box,k,1,1)
    assert raw==clipped  # Neither physical cap is active on this control box.
    old_separate=sp.old.derive(record);legacy_rows=[p for p in old_separate['ports'] if p['sample']==k and p['axis']==1]
    old_margins=[max(lo-z for (lo,_),z in zip(raw,p['thresholds'])) for p in legacy_rows]
    assert old_margins and min(old_margins)>0
    old_uniform=old_map[k,1,1];assert max(v[0] for v in raw)>old_uniform['threshold']
    rejections=[]
    for p in proof['ports']:
        if p['sample']==k and p['axis']==1:
            gap=min(p['thresholds'][j]-clipped[j][1] for j in p['active_prefix_indices'])
            if gap>0:rejections.append(dict(template_index=p['template_index'],kind=p['kind'],
                thresholds=p['thresholds'],active_prefix_indices=p['active_prefix_indices'],strict_rejection_gap=gap))
    assert rejections
    assert all(F(1,10)<box[j][0] and box[j][1]<F(7,2) for j in range(3))
    assert all(box[j+1][0]-box[j][1]>F(1,10) for j in range(2))
    native_control=dict(sample=k,axis=1,sign=1,cell=box,prefix_intervals=clipped,
        old_same_port_separate_rows_strictly_retained=len(legacy_rows),old_minimum_strict_retention_margin=min(old_margins),
        new_rejections=rejections,positive_beam_y=True,away_from_zero_and_signed_speed_collisions=True,
        surviving_other_constraints_or_physical_existence_claimed=False)
    # Save before opening the record-only candidate retained solely as a check.
    output=HERE/'stage_prefix_certificate.json';output.write_text(json.dumps(sp.plain(proof),indent=2)+'\n',encoding='utf-8')
    assert sp.verify(record,json.loads(output.read_text()))
    candidate_path=sp.ROOT/'experiments/global_recovery_2026_11_01/discovery/candidate.json'
    theta=json.loads(candidate_path.read_text())['result']['parameters'];point=tuple((sp.q(v),sp.q(v)) for v in theta)
    cache={};minimum=None
    for p in proof['ports']:
        key=p['sample'],p['axis'],p['sign']
        if key not in cache:cache[key]=sp.clipped_prefix_enclosure(point,*key)
        margin=max(cache[key][j][0]-p['thresholds'][j] for j in p['active_prefix_indices'])
        assert margin>0;minimum=margin if minimum is None else min(minimum,margin)
    result=dict(status='pass',source_hashes_at_execution=proof['source_hashes'],
        check_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        certificate_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        gain_caps=gs,common_ports=proof['common_ports'],terminal_pair_ports=proof['terminal_pair_ports'],
        old_common_ports=len(old_map),all_old_common_thresholds_strictly_improved=True,
        minimum_old_common_threshold_increase=min(improvements),maximum_old_common_threshold_increase=max(improvements),
        new_common_ports=proof['common_ports']-len(old_map),all_full_recurrences_recomputed=len(proof['ports']),
        exact_and_serialized_replays_passed=True,public_foundation_cache_mutation_rejected=True,
        tampering_rejected=tamper,changed_eta_rejected=True,native_positive_beam_stronger_cut_control=native_control,
        candidate_used_only_for_retention=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        candidate_retained_cuts=len(proof['ports']),candidate_minimum_strict_margin=minimum,
        runtime_seconds=time.perf_counter()-start,python=sys.version,global_recovery_proved=False)
    target=HERE/'stage_prefix_controls.json';target.write_text(json.dumps(sp.plain(result),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='pass',certificate=str(output),controls=str(target),common_ports=proof['common_ports'],
        pair_ports=proof['terminal_pair_ports'],old_common_ports=len(old_map),new_native_control_sample=k,
        new_native_control_gap=float(max(r['strict_rejection_gap'] for r in rejections)),
        candidate_minimum_margin=float(minimum),runtime_seconds=result['runtime_seconds']),indent=2),flush=True)


if __name__=='__main__':main()
