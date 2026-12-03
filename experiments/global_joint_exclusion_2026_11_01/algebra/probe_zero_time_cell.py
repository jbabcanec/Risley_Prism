"""Matched255-cell exact monotone t0 comparison; fixed frontier, bounded work."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,json,time
from zero_time_cell import HERE,ROOT,ZeroTimeCellContractor,plain,digest
from zero_time_beam_bound import ZeroTimeBeamContractor

def volume(box):return prod((F(hi)-F(lo) for lo,hi in box),start=F(1))

def main():
    overall=time.monotonic();discovery=ROOT/'experiments/global_recovery_2026_11_01/discovery';ibex=HERE.parent/'ibex'
    record_path=discovery/'record.json';record=json.loads(record_path.read_text())
    selection_path=ibex/'early_probe_selection.json';baseline_path=ibex/'early_probe_sparse12.json'
    selected=json.loads(selection_path.read_text())['cells']
    baseline=json.loads(baseline_path.read_text())['result']['events']
    assert len(selected)==len(baseline)==255 and [v['id'] for v in selected]==[v['id'] for v in baseline]
    engine=ZeroTimeCellContractor(record,bits=80);global_cut=ZeroTimeBeamContractor(record)
    candidate_path=discovery/'candidate.json'
    candidate=json.loads(candidate_path.read_text())['result']['parameters']
    point=engine.enclose([(F(v),F(v)) for v in candidate],details=True)
    assert not point['incompatible']
    rows=[];totals=dict(hc4=F(0),global_beam_only=F(0),monotone=F(0));weighted=dict(totals)
    changed=dict(hc4=0,global_beam_only=0,monotone=0);excluded=dict(changed);extra_changes=0
    start=time.monotonic()
    for src,old in zip(selected,baseline):
        box=engine.cell(src['box']);v=volume(box)
        known=global_cut.contract(box)
        result=engine.contract(box,bisections=3,max_evaluations=96)
        afters=dict(hc4=None if old['empty'] else old['contracted'],global_beam_only=known['after'],monotone=result['after'])
        for key,after in afters.items():
            if after is None:excluded[key]+=1;ratio=F(0)
            else:
                after=tuple(tuple(map(F,p)) for p in after);ratio=volume(after)/v
                changed[key]+=after!=box
            totals[key]+=ratio;weighted[key]+=v*ratio
        if result['after']!=known['after']:extra_changes+=1
        rows.append(dict(id=src['id'],input=box,global_beam_only=known,result=result))
    query_seconds=time.monotonic()-start
    # Replay the entire fixed sample independently; no source mutation permitted.
    replay_start=time.monotonic()
    assert all(engine.verify_contraction(row['result'],expected_cell=row['input']) for row in rows)
    replay_seconds=time.monotonic()-replay_start
    tamper=[]
    for mode in ('binding','after','input'):
        report=deepcopy(rows[0]['result']);expected=rows[0]['input']
        if mode=='binding':report['certificate_binding']='bad'
        elif mode=='after':report['after']=None
        else:
            expected=list(expected);expected[0]=(F(0),F(1))
        assert not engine.verify_contraction(report,expected_cell=expected);tamper.append(mode)
    summary=dict(record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        hc4_baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        source_binding=engine.binding,source_sha256=hashlib.sha256((HERE/'zero_time_cell.py').read_bytes()).hexdigest(),
        fixed_cells=255,query_seconds=query_seconds,exact_replay_seconds=replay_seconds,
        changed_cells=changed,excluded_cells=excluded,per_cell_remaining_ratio_sums=totals,
        weighted_remaining_native_volume=weighted,
        cells_changed_beyond_global_beam_bound=extra_changes,
        exact_replay_all_passed=True,tamper_controls=tamper,point_control=point,
        candidate_used_only_for_retention_control=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        truth_read=False,original_full_prior_cells_only=True,all_other_frontier_cells_retained=True,
        global_recovery_proved=False,overall_seconds=time.monotonic()-overall)
    for name,value in (('zero_time_cell_probe.json',summary),('zero_time_cell_events.json',dict(rows=rows))):
        path=HERE/name
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(plain(value),indent=2)+'\n')
    print(json.dumps(plain({k:v for k,v in summary.items() if k not in ('point_control','weighted_remaining_native_volume')})),flush=True)

if __name__=='__main__':main()
