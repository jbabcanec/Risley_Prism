"""Exact trigger controls and bounded scan of the existing saved frontier."""
import os
for _name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[_name]='1'
from bisect import bisect_left
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
import conditional_signed_cone as m


def main():
    started=time.perf_counter();record_path=m.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=m.Oracle(record)
    source=m.HERE.parent/'ibex/t0beam_sweep_verified.json';cover=json.loads(source.read_text())
    old_cells=new_cells=old_rows=new_rows=0;best=None;example=None;examined=0
    values,indices=engine.sorted_values[1,1]
    for row in cover['frontier']:
        cell=tuple(tuple(F(float.fromhex(v)) for v in pair) for pair in row['box_hex'])
        bound=engine.floor(cell,1,1);examined+=1
        if bound is None:continue
        old=bisect_left(values,bound['baseline_output_lower']);new=bisect_left(values,bound['conditional_output_lower'])
        assert new>=old
        old_cells+=bool(old);new_cells+=bool(new);old_rows+=old;new_rows+=new
        improvement=bound['conditional_output_lower']-bound['baseline_output_lower']
        if best is None or improvement>best:best=improvement
        if new>old and example is None:example=dict(id=row['id'],certificate=engine.build(cell))
    assert example is not None and engine.verify(example['certificate']['cell'],example['certificate'])
    tamper=[]
    for name in ('floor','sample','cell','source'):
        bad=deepcopy(example['certificate'])
        if name=='floor':bad['triggers'][0]['conditional_output_lower']+=1
        elif name=='sample':bad['triggers'][0]['sample']+=1
        elif name=='cell':bad['cell']=bad['cell'][:-1]
        else:bad['source_hashes']['invented']='0'*64
        assert not engine.verify(example['certificate']['cell'],bad);tamper.append(name)
    changed=deepcopy(record);changed['eta']*=2
    assert not m.Oracle(changed).verify(example['certificate']['cell'],example['certificate'])
    # Save observation/cell-only theorem evidence before the candidate control.
    evidence=m.HERE/'conditional_cone_example.json'
    if evidence.exists():raise FileExistsError(evidence)
    evidence.write_text(json.dumps(m.plain(example),indent=2)+'\n',encoding='utf-8')
    saved=json.loads(evidence.read_text())
    assert engine.verify(saved['certificate']['cell'],saved['certificate'])
    candidate_path=record_path.with_name('candidate.json');theta=tuple(map(F,json.loads(candidate_path.read_text())['result']['parameters']))
    point=tuple((v,v) for v in theta);candidate=engine.build(point);ctx=m.DyadicContext(128)
    wedges=[ctx.sincos_turns(theta[3+j]/360)[0] for j in range(3)];checked=0
    for trigger in candidate['triggers']:
        signs=[]
        for j in range(3):
            sn,cs=ctx.sincos_turns(theta[j]*F(trigger['sample'],20)+theta[6+j]/360)
            face=trigger['sign']*wedges[j]*(cs if trigger['axis']==0 else sn)
            signs.append(face.upper<0)
        assert any(signs);checked+=1
    result=dict(status='pass',source_hashes=engine.sources,
        check_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        input_cover_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        exact_frontier_cells_examined=examined,
        positive_Y_baseline_triggered_cells=old_cells,positive_Y_baseline_trigger_rows=old_rows,
        positive_Y_strengthened_triggered_cells=new_cells,positive_Y_strengthened_trigger_rows=new_rows,
        maximum_output_floor_improvement=best,example_file_sha256=hashlib.sha256(evidence.read_bytes()).hexdigest(),
        exact_and_serialized_replays=True,tampering_rejected=tamper,changed_eta_rejected=True,
        candidate_used_only_for_retention=True,candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        candidate_trigger_rows_retained=checked,truth_read=False,
        geometric_volume_excluded_by_this_check=0,global_recovery_proved=False,
        seconds=time.perf_counter()-started)
    out=m.HERE/'conditional_cone_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(m.plain(result),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(m.plain(result),indent=2),flush=True)


if __name__=='__main__':main()
