"""Compose completed512/384/256 lemmas and test the full closure cache."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,json,time,hashlib
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),str(HERE/'algebra'),str(HERE/'spectral'),str(HERE/'ibex')]
import directed_output_magnitude_v6 as upper
import directed_signed_output_magnitude_v4 as signed
import first_face_upper_v7_certificate as first
from native_direction_caps import digest


def main():
    record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    out=HERE/'algebra/joint_later_cap_composition_controls.json'
    if out.exists():raise FileExistsError(out)
    started=time.perf_counter();print('cold_complete_dependency_closure',flush=True)
    with patch.object(first,'derive',side_effect=AssertionError('Unchanged first leaves replayed')), \
         patch.object(first,'verify',side_effect=AssertionError('Unchanged first leaves replayed')), \
         patch.object(upper.second.kernel,'enclosure',side_effect=AssertionError('Completed second leaves replayed')), \
         patch.object(upper.third.kernel,'enclosure',side_effect=AssertionError('Completed third leaves replayed')):
        a=upper.derive(record);b=signed.derive(record)
        print('new_optical_compositions_ready',round(time.perf_counter()-started,3),flush=True)
        assert upper.verify(record,json.loads(json.dumps(a))) and signed.verify(record,json.loads(json.dumps(b)))
        rejected=[]
        for module,proof in ((upper,a),(signed,b)):
            for field,value in (('global_recovery_proved',True),('partial_caps',['512','512','256']),('original_prior',[]),('output_strip_abs_upper','1')):
                bad=deepcopy(proof);bad[field]=value;assert not module.verify(record,bad);rejected.append(module.__name__+':'+field)
            bad=module.derive(record);bad['source_hashes'].clear();assert digest(module.derive(record))==digest(proof)
        closure=upper.current_context(record)['closure'];actual_sha=upper.completed.sha
        for relative in ('algebra/later_partial_lower_v1.py','algebra/record_order_certificate.py','ibex/first_face_upper_v7/cover60.jsonl',
                         'algebra/second_partial_Q2.py','algebra/upstream_two_prism_position.py'):
            target=(HERE/relative).resolve();name=str(target.relative_to(ROOT));assert name in closure
            def changed(path):return '0'*64 if Path(path).resolve()==target else actual_sha(path)
            with patch.object(upper.completed,'sha',side_effect=changed):
                assert not upper.verify(record,a) and not signed.verify(record,b)
            assert upper.verify(record,a) and signed.verify(record,b)
            rejected.append('warm_descendant_mutation:'+relative)
    summaries=[]
    for name,proof,module in (('directed_magnitude_v6_proved',a,upper),('directed_signed_magnitude_v4_proved',b,signed)):
        directory=HERE/'algebra'/name
        if directory.exists():raise FileExistsError(directory)
        directory.mkdir();path=directory/'optical_certificate.json';path.write_text(json.dumps(proof,indent=2)+'\n')
        summary=dict(status='PASS',certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),gate_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
            complete_dependency_closure_checked=True,all_completed_pointwise_leaf_replays_forbidden=True,global_recovery_proved=False)
        (directory/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');summaries.append(summary)
    result=dict(status='PASS',certificates=summaries,closure_files=len(closure),negative_controls=rejected,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),serialized_proofs_verified=True,
        returned_cache_mutations_isolated=True,second_and_third_and_first_completed_leaves_not_repeated=True,
        seconds=time.perf_counter()-started,global_recovery_proved=False)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
