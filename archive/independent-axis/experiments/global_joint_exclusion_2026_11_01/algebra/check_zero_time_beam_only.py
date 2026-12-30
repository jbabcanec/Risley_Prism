"""Matched cheaper beam-only shaving control for the native C++ port."""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,time
from zero_time_cell_guarded import HERE,ZeroTimeCellContractor,plain,digest
ROOT=HERE.parents[2]

def main():
    start=time.monotonic();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());engine=ZeroTimeCellContractor(record,bits=80)
    original_path=HERE/'zero_time_cell_events.json';original=json.loads(original_path.read_text())['rows']
    rows=[];counts=[]
    for row in original:
        result=engine.contract(row['input'],bisections=3,max_evaluations=8,variables=(15,))
        assert digest(result['after'])==digest(row['result']['after'])
        assert engine.verify_contraction(result,expected_cell=row['input'])
        rows.append(dict(id=row['id'],input=row['input'],result=result));counts.append(result['evaluations'])
    output=dict(record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        original_probe_events_sha256=hashlib.sha256(original_path.read_bytes()).hexdigest(),
        guarded_source_sha256=hashlib.sha256((HERE/'zero_time_cell_guarded.py').read_bytes()).hexdigest(),
        guarded_binding=engine.binding,fixed_cells=len(rows),variables=(15,),bisections=3,
        after_boxes_identical_to_13_coordinate_probe=True,all_exact_replays_passed=True,
        total_oracle_calls=sum(counts),max_oracle_calls_per_cell=max(counts),
        elapsed_seconds_including_replay=time.monotonic()-start,rows=rows,
        candidate_read=False,truth_read=False,global_recovery_proved=False)
    path=HERE/'zero_time_cell_beam_only.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(plain(output),indent=2)+'\n')
    print(json.dumps(plain({k:v for k,v in output.items() if k!='rows'})))

if __name__=='__main__':main()
