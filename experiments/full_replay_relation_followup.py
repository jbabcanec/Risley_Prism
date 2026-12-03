"""Separate frozen relation-refinement pass over failed population replay rows.

With --follow this is a consumer in the running local experiment: it processes
new failures until the producer completes, or exits after an hour without new
input. It never changes the producer's evidence or running solver.
"""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[name]='1'
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]


def rows(path):
    if not path.exists():return []
    # A concurrently written final line is not a completed checkpoint yet.
    with path.open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.endswith('\n')]


def atomic(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2))
    os.replace(tmp,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--follow',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    base=ROOT/'experiments/results/lisa_2026_09_10';producer=base/'full_replay_v1'
    known=base/'closure_summary.cases.jsonl'
    args.output.mkdir(parents=True,exist_ok=True);snapshot=args.output/'source_snapshot'
    manifest_path=args.output/'manifest.json';data=args.output/'cases.jsonl'
    producer_hash=hashlib.sha256((producer/'manifest.json').read_bytes()).hexdigest()
    if not args.resume:
        if manifest_path.exists() or data.exists():raise ValueError('Existing output; use --resume')
        (snapshot/'risley_lattice').mkdir(parents=True,exist_ok=False)
        (snapshot/'reverse_problem_v2').mkdir()
        for p in (ROOT/'risley_lattice').glob('*.py'):shutil.copy2(p,snapshot/'risley_lattice'/p.name)
        shutil.copy2(ROOT/'reverse_problem_v2/core.py',snapshot/'reverse_problem_v2/core.py')
        shutil.copy2(Path(__file__),snapshot/Path(__file__).name)
        manifest=dict(producer_manifest_sha256=producer_hash,
            sources={str(p.relative_to(snapshot)):hashlib.sha256(p.read_bytes()).hexdigest() for p in snapshot.rglob('*.py')},
            scope='Adaptive separate pass: near-relation fit and unrestricted release; original frozen failures preserved',
            native_tolerance=.001,pid=os.getpid())
        atomic(manifest_path,manifest)
    else:
        manifest=json.loads(manifest_path.read_text())
        assert manifest['producer_manifest_sha256']==producer_hash
        for p,h in manifest['sources'].items():assert hashlib.sha256((snapshot/p).read_bytes()).hexdigest()==h
    sys.path.insert(0,str(snapshot.resolve()))
    if (ROOT/'.codex-deps').is_dir():sys.path.insert(0,str(ROOT/'.codex-deps'))
    import numpy as np
    from risley_lattice.model import case_at,vec2pat
    from risley_lattice.relation_refinement import polish_near_relation
    from risley_lattice.fmodel import forward_point
    import risley_lattice.relation_refinement as module
    assert Path(module.__file__).resolve().is_relative_to(snapshot.resolve())
    completed=rows(data);done={r['case'] for r in completed}
    assert len(completed)==len(done)
    prior=sum(r['recovered'] for r in rows(known));last_count=-1;last_input=time.monotonic()
    with data.open('a',encoding='utf-8') as out:
        while True:
            original=rows(producer/'cases.jsonl')
            if len(original)!=last_count:last_input=time.monotonic();last_count=len(original)
            pending=[r for r in original if not r['recovered'] and r['case'] not in done]
            for row in pending:
                start=time.perf_counter();result=dict(case=row['case'],original_error=row.get('error'),
                    original_row_sha256=hashlib.sha256(json.dumps(row,sort_keys=True).encode()).hexdigest())
                try:
                    if row.get('x18') is None:raise ValueError('No original estimate to refine')
                    truth=case_at(row['case'],row['seed0']);y=vec2pat(truth,1600,80.)
                    x,mse,info=polish_near_relation(np.array(row['x18']),y)
                    _,_,physical=forward_point(x,1600,80.)
                    error=float(np.max(abs(x-truth)))
                    replay=float(np.mean((vec2pat(x,1600,80.)-y)**2))
                    assert np.isclose(replay,mse,rtol=1e-10,atol=1e-28)
                    result.update(x18=x.tolist(),mse=replay,error=error,recovered=error<.001,
                        physical_margins=physical,info=info)
                except Exception as exc:result.update(recovered=False,runtime_error=repr(exc))
                result['seconds']=time.perf_counter()-start
                out.write(json.dumps(result)+'\n');out.flush()
                completed.append(result);done.add(row['case'])
                print(json.dumps({k:v for k,v in result.items() if k not in ('x18','info')}),flush=True)
            status=json.loads((producer/'summary.json').read_text())
            repaired=sum(r['recovered'] for r in completed)
            raw_failures=sum(not r['recovered'] for r in original)
            summary=dict(producer_completed=len(original),producer_recovered=len(original)-raw_failures,
                original_failures=raw_failures,followup_attempted=len(completed),followup_recovered=repaired,
                still_requires_diagnosis=raw_failures-repaired,
                combined_recovered=prior+len(original)-raw_failures+repaired,
                population_remaining=15368-len(original),producer_complete=status['complete'],
                followup_current=True,pid=os.getpid())
            atomic(args.output/'summary.json',summary)
            if status['complete']:
                # The producer can complete between reading its rows and status.
                if len(original)==status['completed']:break
                continue
            if not args.follow:break
            if time.monotonic()-last_input>3600:
                summary.update(followup_current=False,exit_reason='No new input for one hour; resume supported')
                atomic(args.output/'summary.json',summary);break
            time.sleep(15)


if __name__=='__main__':main()
