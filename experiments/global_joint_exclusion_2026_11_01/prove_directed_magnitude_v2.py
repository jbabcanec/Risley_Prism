"""Compose versioned stronger optical caps without altering completed evidence."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import argparse,hashlib,json,os,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(ROOT),str(HERE/'algebra'),str(HERE/'spectral'),str(HERE/'ibex')]
import directed_output_magnitude_v2 as gate


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    for name in ('first','second','third','output'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--recheck-positive',action='store_true')
    args=parser.parse_args();paths=tuple(p.resolve() for p in (args.first,args.second,args.third))
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if any((out/name).exists() for name in ('optical_certificate.json','summary.json')):
        raise FileExistsError('Completed optical artifacts are immutable')
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());certificates=tuple(json.loads(p.read_text()) for p in paths)
    original_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
    print('Verifying all three upper caps and composing the directed optical bound.',flush=True)
    start=time.perf_counter();proof=gate.derive(record,certificates,recheck_positive=args.recheck_positive)
    elapsed=time.perf_counter()-start
    caps=tuple(map(F,proof['partial_caps']))
    if not all(v<=old for v,old in zip(caps,(4096,1024,1024))) or caps==(F(4096),F(1024),F(1024)):
        raise ValueError('This successor must improve at least one original cap without weakening another')
    if original_hashes!={str(p.relative_to(ROOT)):sha(p) for p in paths}:raise ValueError('Upper certificates changed during replay')
    rejected=[]
    for name in ('global_promotion','changed_cap','changed_strip','changed_prior','changed_qualification'):
        bad=deepcopy(proof)
        if name=='global_promotion':bad['global_recovery_proved']=True
        elif name=='changed_cap':bad['partial_caps'][0]='1'
        elif name=='changed_strip':bad['output_strip_abs_upper']='1000'
        elif name=='changed_prior':bad['original_prior'][0][0]='0'
        else:bad['qualified_samples_by_axis'][0]['qualified_samples'].pop()
        if gate.verify(record,certificates,bad):raise AssertionError('Accepted '+name)
        rejected.append(name)
    for face in range(3):
        bad=deepcopy(certificates);bad[face]['complete']=False
        if gate.verify(record,bad,proof):raise AssertionError('Accepted incomplete upper cover')
        rejected.append('incomplete_face_'+str(face))
    if gate.verify(record,certificates[:2],proof):raise AssertionError('Accepted missing cap')
    rejected.append('missing_face')
    saved_sha=gate.POSITIVE_SHA
    try:
        gate.POSITIVE_SHA='0'*64
        if gate.verify(record,certificates,proof):raise AssertionError('Accepted changed completed positive receipt')
    finally:gate.POSITIVE_SHA=saved_sha
    rejected.append('changed_positive_receipt_on_warm_cache')
    returned=gate.derive(record,certificates);returned['partial_caps'].clear()
    if not gate.verify(record,certificates,proof):raise AssertionError('Returned-object mutation poisoned cache')
    (out/'optical_certificate.json').write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8')
    summary=dict(status='COMPLETE_STRONGER_DIRECTED_OPTICAL_BOUND',record_sha256=sha(record_path),
        partial_certificate_sha256=original_hashes,
        ordered_partial_certificate_paths=[str(p.relative_to(ROOT)) for p in paths],
        optical_certificate_sha256=sha(out/'optical_certificate.json'),
        gate_source_sha256=sha(Path(gate.__file__)),runner_source_sha256=sha(Path(__file__)),
        partial_caps=proof['partial_caps'],composition_verification_seconds=elapsed,
        positive_order_receipt_sha256=gate.POSITIVE_SHA,
        previous_complete_positive_replay_reused_with_current_transitive_bindings=True,
        complete_positive_verifier_invoked=args.recheck_positive,
        new_upper_caps_verified_by_strict_adapters=True,
        controls_rejected=rejected,returned_mutation_isolated=True,
        unknown_native_parameters=18,original_broad_priors_retained=True,
        native_cells_excluded_here=0,global_recovery_proved=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
