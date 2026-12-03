"""Checkpointed frozen-source replay of all remaining admissible failures.

Known development recoveries are reused with their saved evidence. Each remaining
case runs the observation-only campaign policy; truth is used to generate its
synthetic observations and to score the returned estimate. The source snapshot
is imported by workers, so later development does not change a running campaign.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUNTIME={}


def rows(path):
    with Path(path).open(encoding='utf-8') as f:return [json.loads(line) for line in f]


def initialize(snapshot,deps):
    sys.path.insert(0,str(snapshot))
    if Path(deps).is_dir():sys.path.insert(0,str(deps))
    import numpy as np
    from risley_lattice.model import case_at,vec2pat
    from risley_lattice.recovery_campaign import recover_campaign
    import risley_lattice.recovery_campaign as module
    assert Path(module.__file__).resolve().is_relative_to(Path(snapshot).resolve())
    RUNTIME.update(np=np,case_at=case_at,vec2pat=vec2pat,recover=recover_campaign)


def evaluate(row):
    start=time.perf_counter();case=row['case'];np=RUNTIME['np']
    result=dict(case=case,seed0=row['seed0'])
    try:
        truth=RUNTIME['case_at'](case,row['seed0']);y=RUNTIME['vec2pat'](truth,1600,80.)
        initial=row['trail'][-1]['x18']
        x,mse,info=RUNTIME['recover'](y,initial=initial)
        error=None if x is None else float(np.max(abs(x-truth)))
        result.update(x18=None if x is None else x.tolist(),mse=mse,error=error,
            recovered=bool(error is not None and error<1e-3),info=info)
        if x is not None:
            replay=float(np.mean((RUNTIME['vec2pat'](x,1600,80.)-y)**2))
            assert np.isclose(replay,mse,rtol=1e-10,atol=1e-28),'Residual replay mismatch'
            result['replayed_mse']=replay
    except Exception as exc:result.update(runtime_error=repr(exc),recovered=False)
    result['seconds']=time.perf_counter()-start
    return result


def atomic_json(path,data):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(data,indent=2),encoding='utf-8')
    os.replace(temporary,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=6);p.add_argument('--resume',action='store_true')
    p.add_argument('--pilot',type=int,default=0)
    a=p.parse_args();base=ROOT/'experiments/results/lisa_2026_09_10'
    proof=base/'classification_all/cases.jsonl';known=base/'closure_summary.cases.jsonl'
    valid={r['case'] for r in rows(proof) if r['physical']['status']=='certified_admissible'}
    preverified={r['case'] for r in rows(known) if r['recovered'] and r['physical']['status']=='certified_admissible'}
    selected=[r for r in rows(a.input) if r['case'] in valid-preverified]
    selected.sort(key=lambda r:hashlib.sha256(f"full-replay-v1:{r['seed0']}:{r['case']}".encode()).hexdigest())
    if a.pilot:selected=selected[:a.pilot]
    a.output.mkdir(parents=True,exist_ok=True);snapshot=a.output/'source_snapshot'
    manifest_path=a.output/'manifest.json';data_path=a.output/'cases.jsonl'
    if not a.resume:
        if manifest_path.exists() or data_path.exists():raise ValueError('Existing output; use --resume')
        (snapshot/'risley_lattice').mkdir(parents=True,exist_ok=False)
        (snapshot/'reverse_problem_v2').mkdir()
        for source in (ROOT/'risley_lattice').glob('*.py'):
            shutil.copy2(source,snapshot/'risley_lattice'/source.name)
        shutil.copy2(ROOT/'reverse_problem_v2/core.py',snapshot/'reverse_problem_v2/core.py')
        shutil.copy2(Path(__file__),snapshot/'full_recovery_campaign.py')
        manifest=dict(cases=[r['case'] for r in selected],expected=len(selected),preverified=len(preverified),
            admissible_total=len(valid),physical_exclusions=2643,workers=a.workers,pilot=a.pilot,
            input_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
            prior_evidence_sha256=hashlib.sha256(known.read_bytes()).hexdigest(),
            source_hashes={str(f.relative_to(snapshot)):hashlib.sha256(f.read_bytes()).hexdigest() for f in snapshot.rglob('*.py')},
            native_tolerance=.001,n_points=1600,T=80.,noise='Original noiseless synthetic observations',
            scope='Remaining cases: one frozen observation-only policy; 391 prior adaptive recoveries kept separate',
            python=sys.version,source_snapshot=str(snapshot.resolve()))
        atomic_json(manifest_path,manifest);completed=[]
    else:
        manifest=json.loads(manifest_path.read_text());completed=rows(data_path) if data_path.exists() else []
        assert manifest['cases']==[r['case'] for r in selected]
        assert manifest['input_sha256']==hashlib.sha256(a.input.read_bytes()).hexdigest()
        assert manifest['prior_evidence_sha256']==hashlib.sha256(known.read_bytes()).hexdigest()
        for f,digest in manifest['source_hashes'].items():assert hashlib.sha256((snapshot/f).read_bytes()).hexdigest()==digest
    done={r['case'] for r in completed};assert len(done)==len(completed)
    counts=Counter(completed=len(completed),recovered=sum(r['recovered'] for r in completed),
        runtime_errors=sum('runtime_error' in r for r in completed))
    remaining=[r for r in selected if r['case'] not in done];start=time.perf_counter()
    def report():
        summary=dict(counts,expected=len(selected),queue_remaining=len(selected)-counts['completed'],
            known_prior_recoveries=len(preverified),combined_recovered=len(preverified)+counts['recovered'],
            needs_followup=counts['completed']-counts['recovered'],complete=counts['completed']==len(selected),
            current_session_seconds=time.perf_counter()-start,pid=os.getpid(),source_snapshot=str(snapshot.resolve()))
        atomic_json(a.output/'summary.json',summary);print(json.dumps(summary),flush=True)
    report()
    with data_path.open('a',encoding='utf-8') as out,ProcessPoolExecutor(max_workers=a.workers,
            initializer=initialize,initargs=(str(snapshot.resolve()),str(ROOT/'.codex-deps'))) as pool:
        futures=[pool.submit(evaluate,r) for r in remaining]
        for future in as_completed(futures):
            r=future.result();out.write(json.dumps(r)+'\n');out.flush()
            counts['completed']+=1;counts['recovered']+=r['recovered'];counts['runtime_errors']+='runtime_error' in r
            if counts['completed']%10==0 or counts['completed']==len(selected):report()
    report()


if __name__=='__main__':main()
