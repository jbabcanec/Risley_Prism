"""Replay all255 saved cells with the explicit broader physical-domain guard."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
from zero_time_cell_guarded import HERE,ZeroTimeCellContractor,comparison_domain_proof,plain,digest
ROOT=HERE.parents[2]

def main():
    start=time.monotonic();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=ZeroTimeCellContractor(record,bits=80)
    prior_path=HERE/'zero_time_cell_events.json';rows=json.loads(prior_path.read_text())['rows']
    count=0;cuts=0
    for row in rows:
        expected=deepcopy(row['result']);expected['certificate_binding']=engine.binding
        fresh=engine.contract(row['input'],bisections=3,max_evaluations=96)
        assert digest(fresh)==digest(expected)
        count+=1;cuts+=len(fresh['cuts'])
    guard_refused=[]
    for values in ((F(71,100),0,F(3,2)),(0,F(11,100),F(3,2)),(0,0,F(2))):
        try:engine._ray_point(*values)
        except ValueError:guard_refused.append(values)
        else:raise AssertionError('Unproved comparison domain accepted')
    assert count==255 and len(guard_refused)==3
    report=dict(record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        previous_events_sha256=hashlib.sha256(prior_path.read_bytes()).hexdigest(),
        previous_source_sha256=hashlib.sha256((HERE/'zero_time_cell.py').read_bytes()).hexdigest(),
        guarded_source_sha256=hashlib.sha256((HERE/'zero_time_cell_guarded.py').read_bytes()).hexdigest(),
        previous_binding=engine.previous_binding,guarded_binding=engine.binding,
        exact_comparison_domain=engine.comparison_domain,
        exact_replayed_cells=count,replayed_recorded_cuts=cuts,
        all_original_contractions_bitwise_identical=True,all_comparison_corners_in_proved_domain=True,
        negative_controls=guard_refused,elapsed_seconds=time.monotonic()-start,
        candidate_read=False,truth_read=False,global_recovery_proved=False)
    path=HERE/'zero_time_cell_guard_replay.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(plain(report),indent=2)+'\n')
    print(json.dumps(plain(report)),flush=True)

if __name__=='__main__':main()
