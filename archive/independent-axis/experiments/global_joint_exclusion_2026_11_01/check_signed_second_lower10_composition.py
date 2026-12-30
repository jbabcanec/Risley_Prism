"""Completed lower10 composition controls, including warm hidden dependencies."""
from pathlib import Path
from copy import deepcopy
from unittest.mock import patch
import sys,json,time
BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'algebra')]
import risley_lattice.validated_arithmetic
import directed_signed_output_magnitude_v6 as gate
from native_direction_caps import plain,digest


def main():
    start=time.perf_counter();record=json.loads((ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    output=BASE/'algebra/directed_signed_magnitude_v6_proved'
    if output.exists():raise FileExistsError(output)
    # The pinned completed receipts have already freshly replayed every leaf.
    # The composition must check their current closure without redoing them.
    with patch.object(gate.lower_gate.kernel,'enclosure',side_effect=AssertionError('Repeated completed lower leaf arithmetic')):
        proof=gate.derive(record);assert gate.verify(record,proof)
    assert proof['partial_caps']==['512','384','256'] and proof['partial_lowers']==['0','10','10']
    key,ctx=gate.current_key(record);rejected=[]
    for name,mutate in (
        ('invented_second_lower',lambda q:q['partial_lowers'].__setitem__(1,'11')),
        ('changed_upper',lambda q:q['partial_caps'].__setitem__(0,'511')),
        ('different_original_prior',lambda q:q['original_prior'][0].__setitem__(0,'-3')),
        ('false_global_claim',lambda q:q.__setitem__('global_recovery_proved',True)),
        ('missing_lower_partition',lambda q:q.__setitem__('complete_second_lower_partition_rechecked',False)),
        ('missing_source',lambda q:q['source_hashes'].pop(next(iter(q['source_hashes']))))):
        q=deepcopy(proof);mutate(q);assert not gate.verify(record,q);rejected.append(name)
    sha=gate.completed.sha
    for relative in ('algebra/second_partial_lower10_hybrid.py','algebra/second_partial_Q2.py',
        'algebra/later_partial_lower_v1.py','algebra/upstream_two_prism_position.py',
        'algebra/second_partial_lower10_hybrid_05.json','ibex/first_face_upper_v7/cover60.jsonl'):
        target=(BASE/relative).resolve()
        assert str(target.relative_to(ROOT)) in ctx['closure']
        def changed(path):return '0'*64 if Path(path).resolve()==target else sha(path)
        with patch.object(gate.completed,'sha',side_effect=changed):
            try:gate.current_key(record)
            except ValueError:pass
            else:raise AssertionError('Warm changed dependency accepted: '+relative)
        rejected.append('warm_changed_dependency:'+relative)
    copy=gate.derive(record);copy['partial_lowers'][1]='99';assert gate.derive(record)['partial_lowers'][1]=='10'
    exposed=gate.current_key(record)[1];exposed['closure'].clear();assert gate.current_key(record)[0]==key
    output.mkdir();certificate=output/'optical_certificate.json';certificate.write_text(json.dumps(proof,indent=2)+'\n')
    assert gate.verify(record,json.loads(certificate.read_text()))
    controls=dict(status='PASS',certificate_sha256=sha(certificate),source_sha256=sha(__file__),gate_sha256=sha(gate.__file__),
        completed_second_lower_sha256=gate.LOWER_SHA,completed_second_lower_controls_sha256=gate.CONTROLS_SHA,
        complete_native_domain_and_partition_rechecked=True,full_current_dependency_files=len(ctx['closure']),
        warm_dependency_fault_injection_rejected=True,returned_cache_mutations_rejected=True,
        completed_leaf_arithmetic_not_repeated=True,negative_controls=rejected,seconds=time.perf_counter()-start,
        global_recovery_proved=False)
    (output/'controls.json').write_text(json.dumps(controls,indent=2)+'\n');print(json.dumps(controls),flush=True)


if __name__=='__main__':main()
