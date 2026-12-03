"""Adversarial controls for continuation of a nonuniform phase-mask cover."""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_phase_resume as checker


def run():
    high=checker.M**3-1
    prior=np.array([[0,5],[high,129]],dtype='<u4')
    removed=np.array([[0,0,0],[high,7,0]],dtype='<u4')
    remaining=np.array([[0,4],[high,1]],dtype='<u4')
    result,indices,fully=checker.partition(prior,removed,remaining)
    assert result['input_phase_cells']==4 and result['remaining_phase_cells']==2 and not fully.any()
    assert high*8+7>2**32
    result2,_,fully2=checker.partition(prior,np.array([[0,0,0],[0,2,1]],dtype='<u4'),np.array([[high,129]],dtype='<u4'))
    assert result2['fully_removed_native_cells']==1 and list(fully2)==[True,False]
    rejected=[]
    def refuse(name,r=removed,s=remaining):
        try:checker.partition(prior,r,s)
        except ValueError:rejected.append(name)
        else:raise AssertionError('Accepted invalid mask continuation: '+name)
    bad=removed.copy();bad[0,1]=1;refuse('removed_absent_predecessor_phase',bad)
    bad=remaining.copy();bad[0,1]=2;refuse('retained_added_predecessor_phase',s=bad)
    bad=removed.copy();bad[1]=bad[0];refuse('duplicate_removed_phase',bad)
    bad=remaining.copy();bad[0,1]=5;refuse('overlapping_removed_and_retained_phase',s=bad)
    refuse('missing_phase',removed[:-1])
    bad=removed.copy();bad[0,0]=1;refuse('unknown_predecessor_key',bad)
    bad=remaining.copy();bad[0,1]=0;refuse('empty_retained_mask',s=bad)
    bad=removed.copy();bad[0,1]=8;refuse('invalid_phase_index',bad)
    table_dir=checker.BASE/'algebra/directed_magnitude_tables'
    table=np.fromfile(table_dir/'sin4000_i64le.bin',dtype='<i8').reshape(4000,2)
    rows=np.fromfile(table_dir/'rows_i64le.bin',dtype='<i8').reshape(-1,5)
    actual=np.fromfile(checker.BASE/'ibex/global_magnitude/phase30.removed.bin',dtype='<u4',count=3).reshape(1,3)
    assert checker.replay(table,rows,actual,int(actual[0,2])+1,(2048,512,512))[0]==1
    cost=checker.phase.phase_face_upper(table,rows[0]);index=int(np.argmax(cost[0]));key=(index*checker.M+index)*checker.M+index
    false=np.array([[key,0,0]],dtype='<u4')
    try:checker.replay(table,rows,false,1,(2048,512,512))
    except ValueError:rejected.append('false_strict_weighted_witness')
    else:raise AssertionError('Accepted false weighted witness')
    try:checker.replay(table,rows,actual,int(actual[0,2])+1,(4097,512,512))
    except ValueError:rejected.append('cap_outside_integer_overflow_contract')
    else:raise AssertionError('Accepted unsupported cap')
    return dict(schema='independent_magnitude_phase_continuation_controls.v1',status='PASS',
        positive_controls=['nonuniform_predecessor_masks','whole_native_removal','uint64_labels','exact_weighted_witness'],
        rejected_controls=rejected,source_hashes={str(p.relative_to(checker.ROOT)):checker.sha(p) for p in
            (Path(__file__),Path(checker.__file__),Path(checker.phase.__file__),Path(checker.ancestor.__file__))},
        scientific_proof_scope='Checker controls only; new optical caps require their separate complete theorem',
        global_recovery_proved=False)


if __name__=='__main__':
    output=HERE/'magnitude_phase_resume_controls.json'
    if output.exists():raise FileExistsError(output)
    result=run();output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'positive':len(result['positive_controls']),'rejected':len(result['rejected_controls'])}))
