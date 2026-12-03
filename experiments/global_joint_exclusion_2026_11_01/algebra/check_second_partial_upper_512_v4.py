"""Complete-only second512 v4 proof replay and fail-closed controls."""
from pathlib import Path
from copy import deepcopy
from fractions import Fraction as F
import hashlib,json,time
import later_partial_upper_512_v4_certificate as gate
from native_direction_caps import ROOT,HERE,plain


def main():
    started=time.monotonic();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    record=json.loads(record_path.read_text());path=HERE/'second_partial_upper_512_v4_checkpoint_01.json'
    cert=json.loads(path.read_text());assert cert['face_index']==1 and cert['uniform_partial_upper']=='512'
    replay=time.monotonic();assert gate.verify(record,cert);seconds=time.monotonic()-replay
    first_leaf=next(j for j,r in enumerate(cert['rows']) if r['kind']!='split')
    rejected=[]
    for kind in ('partial','pending_count','pending_payload','bound_flag','replay_flag','scope','source','target','wrong_face','leaf_bound','leaf_cell','drop_leaf','duplicate_leaf','split_midpoint'):
        bad=deepcopy(cert)
        if kind=='partial':bad['complete']=False
        elif kind=='pending_count':bad['pending_cells']=1
        elif kind=='pending_payload':bad['pending']=[dict(path='uncovered',cell=bad['auxiliary_domain'])]
        elif kind=='bound_flag':bad['uniform_partial_bound_proved']=False
        elif kind=='replay_flag':bad['every_terminal_leaf_arithmetic_replayed']=False
        elif kind=='scope':bad['all_physical_scalar_states_in_output_strip']=False
        elif kind=='source':bad['source_hashes']['fake']='0'*64
        elif kind=='target':bad['uniform_partial_upper']='511'
        elif kind=='wrong_face':bad['face_index']=2
        elif kind=='leaf_bound':
            row=bad['rows'][first_leaf];row['kind']='bounded';row['partial_upper']='0'
        elif kind=='leaf_cell':bad['rows'][first_leaf]['cell'][0][0]='-1'
        elif kind=='drop_leaf':bad['rows'].pop(first_leaf)
        elif kind=='duplicate_leaf':bad['rows'].insert(first_leaf,deepcopy(bad['rows'][first_leaf]))
        else:bad['rows'][0]['midpoint']=str(F(bad['rows'][0]['midpoint'])+F(1,3))
        assert not gate.verify(record,bad),kind;rejected.append(kind)
    changed=deepcopy(record);changed['eta']=str(F(record['eta'])+F(1,10**7))
    assert not gate.verify(changed,cert);rejected.append('changed_record_eta')
    result=dict(status='PASS_COMPLETE_SECOND512_V4',certificate_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),
        schema=cert['schema'],face_index=1,uniform_partial_upper='512',visited_nodes=cert['visited_nodes'],
        exact_terminal_leaves_replayed=cert['bounded_leaves']+cert['impossible_leaves'],pending_cells=cert['pending_cells'],
        serialized_complete_proof_replay_seconds=seconds,tampering_rejected=rejected,
        source_hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(gate.__file__),Path(gate.kernel.__file__),Path(gate.kernel.upstream.__file__))},
        previous_proof_sources_unchanged=True,composition_into_active_gate_performed=False,global_recovery_proved=False,
        total_seconds=time.monotonic()-started)
    out=HERE/'second_partial_upper_512_v4_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(plain(result),indent=2)+'\n');print(json.dumps(plain(result)),flush=True)


if __name__=='__main__':main()
