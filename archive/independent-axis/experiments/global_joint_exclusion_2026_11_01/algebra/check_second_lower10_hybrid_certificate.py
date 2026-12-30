"""Fresh complete replay, then structural controls using that replay's values."""
from pathlib import Path
from fractions import Fraction as F
from copy import deepcopy
from unittest.mock import patch
import argparse,json,time,hashlib
import second_partial_lower10_hybrid_certificate as gate
from native_direction_caps import ROOT,plain,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--certificate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());proof=json.loads(a.certificate.read_text());values={};original=gate.kernel.enclosure
    def fresh(box,face,R,*,bits):
        result=original(box,face,R,bits=bits);key=(box,face,R,bits)
        if key in values and digest(values[key])!=digest(result):raise AssertionError('Non-deterministic exact leaf')
        values[key]=deepcopy(result);return result
    with patch.object(gate.kernel,'enclosure',side_effect=fresh):assert gate.verify(record,proof)
    fresh_seconds=time.perf_counter()-started
    assert len(values)==proof['bounded_leaves']+proof['impossible_leaves']
    def replayed(box,face,R,*,bits):return deepcopy(values[(box,face,R,bits)])
    rejected=[]
    def reject(name,bad,changed_record=None):
        assert not gate.verify(record if changed_record is None else changed_record,bad),name
        rejected.append(name)
    with patch.object(gate.kernel,'enclosure',side_effect=replayed):
        q=deepcopy(proof);q['complete']=False;reject('partial_status',q)
        q=deepcopy(proof);q['pending_cells']=1;reject('pending_count',q)
        q=deepcopy(proof);q['global_recovery_proved']=True;reject('false_global_claim',q)
        q=deepcopy(proof);q['uniform_partial_bound_proved']=False;reject('missing_complete_replay',q)
        q=deepcopy(proof);q['original_prior'][0][0]='-3';reject('narrowed_original_prior',q)
        q=deepcopy(proof);name=next(iter(q['source_hashes']));q['source_hashes'][name]='0'*64;reject('changed_source_binding',q)
        q=deepcopy(proof);q['rows'][0]['midpoint']=q['rows'][0]['cell'][q['rows'][0]['dimension']][0];reject('split_at_boundary',q)
        q=deepcopy(proof);leaf=next(r for r in q['rows'] if r['kind']=='bounded');leaf['partial_lower']='0';reject('false_lower_leaf',q)
        q=deepcopy(proof);q['rows']=q['rows'][:-1];reject('missing_terminal_region',q)
        q=deepcopy(proof);q['bounded_leaves']+=1;reject('false_terminal_count',q)
    original_basis=gate.basis(record,proof['face_index'],proof['bits'],proof['uniform_partial_lower'])
    assert all(digest(proof[k])==digest(v) for k,v in original_basis.items())
    result=dict(status='PASS',certificate_sha256=hashlib.sha256(a.certificate.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        gate_sha256=hashlib.sha256(Path(gate.__file__).read_bytes()).hexdigest(),
        kernel_adapter_sha256=hashlib.sha256(Path(gate.kernel.__file__).read_bytes()).hexdigest(),
        serialized_complete_proof_freshly_replayed=True,terminal_leaves_freshly_replayed=len(values),fresh_replay_seconds=fresh_seconds,
        negative_controls=rejected,cached_arithmetic_used_only_after_fresh_complete_replay_for_structural_tamper_controls=True,
        all_current_source_and_domain_bindings_rechecked=True,seconds=time.perf_counter()-started,global_recovery_proved=False)
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()

