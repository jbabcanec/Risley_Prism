"""Cold complete optical proof replay followed by exact native-cell exclusions."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json,os,sys,time,struct
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
if sys.version_info[:2]==(3,12):sys.path.insert(0,str(ROOT/'.codex-deps'))
sys.path[:0]=[str(ROOT),str(HERE/'algebra'),str(HERE/'spectral'),str(HERE/'ibex')]
import directed_output_magnitude as gate
import directed_rotor_magnitude as rotor
from check_sampled_sign_cones import decode


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());out=HERE/'algebra/directed_magnitude_proved';out.mkdir(exist_ok=True)
    paths=(HERE/'ibex/first_face_upper4096/certificate.json',
           HERE/'algebra/second_pointwise_partial_upper_checkpoint_03.json',
           HERE/'algebra/third_pointwise_partial_upper_certificate.json')
    certificates=tuple(json.loads(p.read_text()) for p in paths)
    input_path=HERE/'algebra/directed_magnitude_batch_input.json';selection=decode(json.loads(input_path.read_text()))
    if (out/'optical_certificate.json').exists() or (out/'batch_certificate.json').exists():raise FileExistsError('Do not overwrite completed proof artifacts')
    cube=HERE/'ibex/pair_order/cube_1_100_qualified/cube.bin';keys=set()
    # Reconstruct every original .01-Hz category, preserving optical order.
    with cube.open('rb') as f:
        M,P=struct.unpack('<II',f.read(8));assert (M,P)==(1400,22750);W=(M+63)//64
        for cell in selection['cells']:
            key=[]
            for (lo,hi),sign in zip(cell['speed_intervals'],cell['wedge_signs']):
                lo,hi=F(lo),F(hi);i=(lo+F(7,2))*100
                if i.denominator!=1 or hi-lo!=F(1,100) or not 0<=i<700 or sign not in (-1,1):raise ValueError('Not an original grid/sign cell')
                key.append(int(i)+(700 if sign==1 else 0))
            key=tuple(key)
            if key in keys:raise ValueError('Duplicate native region would inflate the exclusion count')
            keys.add(key);i,j,k=key;f.seek(8+8*((i*M+j)*W+k//64))
            if (struct.unpack('<Q',f.read(8))[0]>>(k%64))&1:raise ValueError('Selected cell was already order-excluded')
    print('Replaying three complete upper caps and all three positive-partial proofs.',flush=True)
    start=time.perf_counter();theorem=gate.derive(record,certificates)
    if tuple(map(F,theorem['partial_caps']))!=(F(4096),F(1024),F(1024)):raise ValueError('Unexpected optical cap scope')
    optical_seconds=time.perf_counter()-start
    (out/'optical_certificate.json').write_text(json.dumps(theorem,indent=2)+'\n',encoding='utf-8')
    print('Complete optical composition passed; checking1198 distinct retained native cells.',flush=True)
    start=time.perf_counter();batch=rotor.certify_batch(record,selection['cells'],certificates,theorem)
    batch_seconds=time.perf_counter()-start
    if batch['exact_excluded_count']!=978 or batch['explicit_retained_count']!=220:raise ValueError('Exact batch differs from conditional diagnostic')
    (out/'batch_certificate.json').write_text(json.dumps(gate.plain(batch),indent=2)+'\n',encoding='utf-8')
    rejected=[]
    bad=deepcopy(theorem);bad['global_recovery_proved']=True
    if gate.verify(record,certificates,bad):raise AssertionError('False global promotion accepted')
    rejected.append('false_global_promotion')
    bad=deepcopy(theorem);bad['partial_caps'][0]='1'
    if gate.verify(record,certificates,bad):raise AssertionError('Changed derivative cap accepted')
    rejected.append('changed_proved_cap')
    bad=deepcopy(certificates);bad[1]['complete']=False
    if gate.verify(record,bad,theorem):raise AssertionError('Partial cover accepted')
    rejected.append('incomplete_second_cap')
    if gate.verify(record,certificates[:2],theorem):raise AssertionError('Dropped face accepted')
    rejected.append('missing_face')
    returned=gate.derive(record,certificates);returned['partial_caps'].clear()
    if not gate.verify(record,certificates,theorem):raise AssertionError('Returned mutation poisoned proof cache')
    summary=dict(status='CERTIFIED_NATIVE_MAGNITUDE_EXCLUSIONS',record_sha256=sha(record_path),
        partial_certificate_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        input_sha256=sha(input_path),original_order_cube_sha256=sha(cube),
        optical_certificate_sha256=sha(out/'optical_certificate.json'),batch_certificate_sha256=sha(out/'batch_certificate.json'),
        proof_gate_sha256=sha(Path(gate.__file__)),rotor_kernel_sha256=sha(Path(rotor.__file__)),
        runner_sha256=sha(Path(__file__)),unique_original_grid_cells_checked=len(keys),
        distinct_excluded_cells=978,distinct_retained_cells=220,
        partial_caps=theorem['partial_caps'],optical_replay_seconds=optical_seconds,exact_batch_seconds=batch_seconds,
        original_broad_hardware_and_phase_priors_retained=True,unknown_native_parameters=18,
        all_unselected_cells_retained=True,controls_rejected=rejected,returned_mutation_isolated=True,
        no_population_extrapolation=True,global_recovery_proved=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
