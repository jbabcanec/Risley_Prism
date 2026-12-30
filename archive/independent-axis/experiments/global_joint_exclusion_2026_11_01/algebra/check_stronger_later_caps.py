"""Complete replay and refusal controls for the two chosen stronger later caps."""
from pathlib import Path
from copy import deepcopy
import hashlib,json,sys,time
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT))
import later_partial_upper_768_v3_certificate as second
import later_partial_upper_512_v2_certificate as third


def main():
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    start=time.perf_counter();results=[]
    for module,name in ((second,'second_partial_upper_768_v3_certificate.json'),
                        (third,'third_partial_upper_512_v2_checkpoint_01.json')):
        path=HERE/name;certificate=json.loads(path.read_text())
        assert module.verify(record,certificate)
        rejected=[]
        for case in ('completion','pending','wrong_cap','wrong_prior','wrong_coordinate','global_promotion',
                     'source_binding','drop_terminal','forged_terminal_arithmetic'):
            bad=deepcopy(certificate)
            if case=='completion':bad['complete']=False
            elif case=='pending':bad['pending_cells']=1
            elif case=='wrong_cap':bad['uniform_partial_upper']='1'
            elif case=='wrong_prior':bad['original_prior'][0][0]='0'
            elif case=='wrong_coordinate':bad['derivative_coordinate']='face_angle'
            elif case=='global_promotion':bad['global_recovery_proved']=True
            elif case=='source_binding':bad['source_hashes'][next(iter(bad['source_hashes']))]='0'*64
            elif case=='drop_terminal':bad['rows'].pop()
            else:
                row=next(r for r in bad['rows'] if r['kind']=='bounded')
                row['partial_upper']='-1'
            assert not module.verify(record,bad),case
            rejected.append(case)
        results.append(dict(certificate=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            adapter_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            terminal_leaves=certificate['bounded_leaves']+certificate['impossible_leaves'],
            cap=certificate['uniform_partial_upper'],full_serialized_replay=True,rejected=rejected))
    result=dict(status='PASS',certificates=results,seconds=time.perf_counter()-start,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),global_recovery_proved=False)
    path=HERE/'stronger_later_caps_controls.json'
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
