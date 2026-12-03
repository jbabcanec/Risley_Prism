"""One predeclared archived-case test with an isolated observation-only worker.

The 90-second worker cap does not authorize a population run. Simulation truth
generates the synthetic observation once and scores the saved answer only;
the worker input contains exactly x0 and observations, never truth.
"""
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import argparse,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.codex-deps'))
import numpy as np
FOLDER=ROOT/'experiments/results/full18_target_2026_09_16'
ARCHIVE=Path('C:/Users/josep/.codex/visualizations/2026/09/15/01a0a318-de6d-7990-bd5a-b7352ee3b92f/lisa-raw-audit/unresolved_cases.jsonl')
CASE=320811


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def clean(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,np.generic):return value.item()
    raise TypeError(type(value).__name__)


def save(path,value):
    # Checkpoints replace only this experiment's own output, preserving all
    # prior archive evidence. Avoid Dropbox rename/replace metadata failures.
    Path(path).write_text(json.dumps(value,indent=2,default=clean,allow_nan=False)+'\n',encoding='utf-8')


def prepare():
    from risley_lattice.model import case_at,vec2pat
    manifest_path=FOLDER/f'{CASE}.manifest.json'
    if manifest_path.exists():raise FileExistsError('Predeclared input already exists; no implicit rerun')
    with ARCHIVE.open(encoding='utf-8') as stream:
        row=next(json.loads(line) for line in stream if json.loads(line)['case']==CASE)
    truth=case_at(CASE,row['seed0'])
    x0=np.asarray(row['trail'][-1]['x18'],dtype=np.float64)
    y=vec2pat(truth,1600,80.)
    input_path=FOLDER/f'{CASE}.inputs.npz';np.savez(input_path,x0=x0,observations=y)
    truth_path=FOLDER/f'{CASE}.truth.json'
    save(truth_path,dict(case=CASE,seed0=row['seed0'],truth_native=truth.tolist()))
    manifest=dict(case=CASE,seed0=row['seed0'],input_npz=input_path.name,input_npz_sha256=digest(input_path),
        arrays={name:dict(sha256=hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
                          shape=list(array.shape),dtype=str(array.dtype)) for name,array in [('x0',x0),('observations',y)]},
        truth_file=truth_path.name,truth_sha256=digest(truth_path),original_archived_mse=row['trail'][-1]['mse'],
        original_archived_error=row['trail'][-1]['err'],source_member=row.get('source_member'),
        source_line=row.get('source_line'),archive_source=str(ARCHIVE),
        n_points=1600,time_limit=80.,native_tolerance=.001,
        worker_hard_wall_seconds=90,worker_computation_budget_seconds=75,
        selection='One previously unprocessed archived weak-prism speed failure; selected development case, not a held-out rate',
        protocol='Physical weak-prism dictionary, <=1121 signed-frequency grid, <=5 scalar refinements/candidates; all18 release via existing exact-model completion',
        observation_provenance='Regenerated synthetic observation with current case_at/vec2pat; original cloud observation array/revision unavailable',
        truth_enters_worker=False,source_hashes={p:digest(ROOT/p) for p in
            ['risley_lattice/model.py','reverse_problem_v2/core.py','experiments/full18_targeted_recovery.py']})
    save(manifest_path,manifest)
    return manifest,truth


def worker():
    from risley_lattice.model import LO,HI,vec2pat
    from risley_lattice.physical_weak_dictionary import physical_weak_dictionary
    from risley_lattice.precision import polish_extended
    from risley_lattice.fmodel import forward_point
    from risley_lattice.ivx import MarginError
    start=time.monotonic()
    inputs=np.load(FOLDER/f'{CASE}.inputs.npz',allow_pickle=False)
    if set(inputs.files)!={'x0','observations'}:raise ValueError('Worker input contract')
    x0=inputs['x0'];y=inputs['observations'];stages=[];best=None;score=None;physical=None
    result_path=FOLDER/f'{CASE}.solver.json'
    source_paths=['risley_lattice/physical_weak_dictionary.py','risley_lattice/separable.py',
                  'risley_lattice/precision.py','risley_lattice/solve.py','risley_lattice/fmodel.py',
                  'experiments/full18_targeted_recovery.py']
    source_hashes={p:digest(ROOT/p) for p in source_paths}
    def checkpoint(complete=False,reason=None,**extra):
        payload=dict(case=CASE,seed0=424242,x18=None if best is None else best.tolist(),mse=score,
                     physical=physical,stages=stages,seconds=time.monotonic()-start,
                     complete=complete,reason=reason,source_hashes=source_hashes,
                     all18_released=True,truth_read_by_worker=False,**extra)
        save(result_path,payload)
    def consider(x,tag,info=None):
        nonlocal best,score,physical
        rec=dict(stage=tag,seconds=time.monotonic()-start,info=info)
        if x is None or not np.isfinite(x).all() or np.any(x<LO) or np.any(x>HI):
            rec['reason']='Invalid candidate';stages.append(rec);checkpoint();return
        mse=float(np.mean((vec2pat(x,1600,80.)-y)**2));rec['unmasked_canonical_mse']=mse
        try:
            _,_,margins=forward_point(x,1600,80.)
            valid=dict(status='certified_admissible',n_points=1600,retained_samples=1600,
                       all_samples=True,margins=margins)
            rec['physical']=valid
            if score is None or mse<score:best=np.asarray(x).copy();score=mse;physical=valid
        except MarginError as exc:rec['physical']=dict(status='refused',reason=str(exc))
        stages.append(rec);checkpoint()
        print(json.dumps(dict(stage=tag,mse=mse,seconds=time.monotonic()-start)),flush=True)
    consider(x0,'archive-estimate')
    candidates,info=physical_weak_dictionary(x0,y,max_grid=1121,max_refine=5)
    stages.append(dict(stage='physical-dictionary',seconds=time.monotonic()-start,info=info))
    checkpoint()
    print(json.dumps(dict(stage='dictionary-complete',candidates=len(candidates),seconds=time.monotonic()-start)),flush=True)
    for i,candidate in enumerate(candidates[:5]):
        if time.monotonic()-start>75:break
        try:
            x=np.asarray(candidate,float)
            fitted,_,fit_info=polish_extended(x,y,max_nfev=600,prefix_points=200)
            consider(fitted,f'dictionary-candidate-{i}/all18',fit_info)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError) as exc:
            stages.append(dict(stage=f'dictionary-candidate-{i}/all18',reason=repr(exc)));checkpoint()
        if score is not None and score<1e-23:break
    checkpoint(True,'bounded candidate protocol completed')


def main():
    manifest,truth=prepare();start=time.monotonic()
    options={'creationflags':subprocess.CREATE_NO_WINDOW} if os.name=='nt' else {}
    child=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker'],cwd=ROOT,
                           stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,encoding='utf-8',**options)
    timed_out=False
    try:stdout,stderr=child.communicate(timeout=90)
    except subprocess.TimeoutExpired:
        timed_out=True;child.kill();stdout,stderr=child.communicate()
    print(stdout,end='');print(stderr,end='',file=sys.stderr)
    solver_path=FOLDER/f'{CASE}.solver.json'
    solver=json.loads(solver_path.read_text()) if solver_path.exists() else {}
    x=solver.get('x18');errors=None if x is None else np.abs(np.asarray(x)-truth)
    physical=solver.get('physical') or {}
    valid=(physical.get('status')=='certified_admissible' and physical.get('all_samples') is True
           and physical.get('retained_samples')==1600)
    result=dict(case=CASE,seed0=manifest['seed0'],truth_native=truth.tolist(),x18=x,
        error_vector=None if errors is None else errors.tolist(),
        max_native_error=None if errors is None else float(errors.max()),native_tolerance=.001,
        recovered=bool(errors is not None and errors.max()<.001 and valid),
        physical=physical,mse=solver.get('mse'),seconds=time.monotonic()-start,
        worker_timed_out=timed_out,worker_exit_code=child.returncode,worker_stderr=stderr,
        inputs_npz=manifest['input_npz'],input_npz_sha256=manifest['input_npz_sha256'],
        solver_file=solver_path.name,solver_sha256=digest(solver_path) if solver_path.exists() else None,
        manifest_file=f'{CASE}.manifest.json',manifest_sha256=digest(FOLDER/f'{CASE}.manifest.json'),
        truth_file=manifest['truth_file'],truth_sha256=manifest['truth_sha256'],
        scope='Full18 numerical recovery on one regenerated archived case; not global uniqueness or population rate')
    save(FOLDER/f'{CASE}.result.json',result)
    print(json.dumps({k:result[k] for k in ('case','recovered','max_native_error','mse','seconds','worker_timed_out')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    if parser.parse_args().worker:worker()
    else:main()
