"""Small adversarial controls for the independent integer/phase proof checker."""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import verify_global_magnitude_phase_scan as checker


def run():
    m=checker.M;high=m**3-1
    keys=np.array([0,1,high],dtype='<u4')
    removed=np.array([[0,p,0] for p in range(8)]+[[1,3,0],[high,7,0]],dtype='<u4')
    remaining=np.array([[1,255^(1<<3)],[high,127]],dtype='<u4')
    partition,indices,counts=checker.phase_partition(keys,removed,remaining)
    assert partition['input_phase_cells']==24 and partition['removed_phase_cells']==10
    assert partition['remaining_phase_cells']==14 and partition['fully_removed_native_cells']==1
    assert high*8+7>2**32 and list(counts)==[8,1,1]
    rejected=[]
    def refuse(name,r=removed,s=remaining):
        try:checker.phase_partition(keys,r,s)
        except ValueError:rejected.append(name)
        else:raise AssertionError('Accepted invalid phase partition: '+name)
    changed=removed.copy();changed[-1]=changed[-2];refuse('duplicate_removal',changed)
    changed=removed.copy();changed[-1,0]=2;refuse('key_outside_predecessor',changed)
    changed=removed.copy();changed[-1,1]=8;refuse('phase_index8',changed)
    changed=remaining.copy();changed[0,1]=256;refuse('mask_outside8bits',s=changed)
    changed=remaining.copy();changed[0,1]=0;refuse('zero_retained_mask',s=changed)
    changed=remaining.copy();changed[1,0]=changed[0,0];refuse('repeated_native_key',s=changed)
    refuse('missing_label',removed[:-1])
    changed=remaining.copy();changed[0,1]=255^(1<<4);refuse('same_count_wrong_mask_overlap',s=changed)
    tables=checker.BASE/'algebra/directed_magnitude_tables'
    sine=np.fromfile(tables/'sin4000_i64le.bin',dtype='<i8').reshape(4000,2)
    rows=np.fromfile(tables/'rows_i64le.bin',dtype='<i8').reshape(-1,5)
    real=np.fromfile(checker.BASE/'ibex/global_magnitude/phase30.removed.bin',dtype='<u4',count=3).reshape(1,3)
    actual=checker.witness_replay(sine,rows,real,int(real[0,2])+1)
    assert actual[0]==1 and actual[1]>0
    cost=checker.phase_face_upper(sine,rows[0]);index=int(np.argmax(cost[0]))
    forged=np.array([[((index*m)+index)*m+index,0,0]],dtype='<u4')
    assert 6144*int(cost[0,index])>=int(rows[0,4])
    try:checker.witness_replay(sine,rows,forged,1)
    except ValueError:rejected.append('false_strict_magnitude_witness')
    else:raise AssertionError('Forged witness accepted')
    report=dict(schema='independent_magnitude_phase_checker_controls.v1',status='PASS',
        positive_controls=['mixed_phase_masks_complete_cover','uint64_labels_above2^32','real_strict_integer_witness'],
        rejected_controls=rejected,source_hashes={str(p.relative_to(checker.ROOT)):checker.sha(p) for p in
            (Path(__file__),Path(checker.__file__),Path(checker.ancestor.__file__))},
        frozen_artifacts_unchanged=True,proof_scope='checker branch and tamper controls; full scientific evidence is the separately replayed scan certificate',
        global_recovery_proved=False)
    return report


if __name__=='__main__':
    result=run();output=HERE/'magnitude_phase_replay_controls.json'
    if output.exists():raise FileExistsError(output)
    output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'positive':len(result['positive_controls']),'rejected':len(result['rejected_controls'])}))
