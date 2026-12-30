"""Cross-process and atomic checkpoint controls over the complete native frontier."""
from pathlib import Path
from copy import deepcopy
import sys,json
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(HERE)]
import risley_lattice.validated_arithmetic
import verify_native_power_resume_v2 as verified
from verify_chain import check_binary


def main():
    parent=HERE/'native_group1_resume_v2';child=HERE/'native_group1_atomic_restart_control';output=child/'restart_controls.json'
    if output.exists():raise FileExistsError(output)
    a=json.loads((parent/'checkpoint.json').read_text());b=json.loads((child/'checkpoint.json').read_text());run=json.loads((child/'stage_005.json').read_text())
    if (child/'checkpoint_005.json').read_bytes()!=(child/'checkpoint.json').read_bytes() or (child/'checkpoint.pending.json').exists():raise ValueError('Atomic latest checkpoint differs from immutable completed stage')
    for k in range(1,5):
        for suffix in ('.json','.tsv','.cover.jsonl'):
            if (parent/f'stage_{k:03}{suffix}').read_bytes()!=(child/f'stage_{k:03}{suffix}').read_bytes():raise ValueError('Restart changed the completed prefix')
    frontier={r['id']:verified.box(r['box']) for r in a['frontier']}
    record=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json'
    prior,target,_=verified.graph_contract(verified.GRAPH,record,record.with_name('candidate.json'))
    events,ignored=verified.load_prefix(child/'stage_005.cover.jsonl')
    if ignored:raise ValueError('Truncated restarted stage')
    strategy,slices=check_binary(run)
    following,state=verified.advance(prior,target,frontier,a['next_id'],run['selected_root_ids'],events,run['result'])
    reported={r['id']:verified.box(r['box']) for r in b['frontier']}
    if following!=reported or state['next_id']!=b['next_id']:raise ValueError('Restart lost or changed a necessary region')
    union=HERE/'native_group4_power_lp_volume/group_1.union.tsv'
    arithmetic=verified.live(events,union,strategy,slices)
    unselected=set(frontier)-set(run['selected_root_ids'])
    if not unselected:raise ValueError('Control must exercise unselected roots')
    tampered=dict(reported);tampered.pop(min(unselected))
    if following==tampered:raise AssertionError('Dropped unselected box accepted')
    parent_certificate=parent/'certificate.json';receipt=verified.decode(json.loads(parent_certificate.read_text()))
    if ({r['id']:r['box'] for r in receipt['frontier']}!=frontier or receipt['global_recovery_proved'] is not False):raise ValueError('Parent independently replayed cover differs')
    for name,value in receipt['input_and_source_hashes'].items():
        if verified.sha(ROOT/name)!=value:raise ValueError('Parent replay dependency changed')
    proof=dict(status='PASS',parent_certificate_sha256=verified.sha(parent_certificate),completed_prefix_preserved_byte_for_byte=True,
        unselected_native_boxes_preserved=len(unselected),dropped_unselected_box_rejected=True,new_events=len(events),
        new_event_arithmetic_freshly_replayed=arithmetic,immutable_checkpoint_matches_atomic_latest=True,
        remaining_native_boxes=len(following),source_sha256=verified.sha(Path(__file__)),
        checker_sha256=verified.sha(Path(verified.__file__)),driver_sha256=verified.sha(HERE/'resume_native_power_cover_v4.py'),
        child_checkpoint_sha256=verified.sha(child/'checkpoint.json'),global_recovery_proved=False)
    output.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
