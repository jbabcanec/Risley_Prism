"""Small independent .005Hz arithmetic/coverage tests, without optical claims."""
from pathlib import Path
from fractions import Fraction as F
import sys,json
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_fine_scan as checker


def load_removed(path):
    raw=np.fromfile(path,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False))
    return np.column_stack((raw['key'],raw['phase'],raw['row'])).astype(np.uint64)


def load_remaining(path):
    raw=np.fromfile(path,dtype=np.dtype([('key','<u8'),('mask','<u4')],align=False))
    return np.column_stack((raw['key'],raw['mask'])).astype(np.uint64)


def run():
    directory=checker.BASE/'ibex/global_magnitude/fine_controls'
    prior=np.fromfile(directory/'parent_states.bin',dtype='<u4').reshape(-1,2)
    zero=load_remaining(directory/'zero.remaining.bin')
    zeros,_,_=checker.partition(prior,np.empty((0,3),dtype=np.uint64),zero)
    assert zeros['input_native_cells']==8*len(prior) and len(zero)==8*len(prior)
    removed=load_removed(directory/'conditional_parity.removed.bin');remaining=load_remaining(directory/'conditional_parity.remaining.bin')
    checked,_,_=checker.partition(prior,removed,remaining)
    tables=checker.BASE/'algebra';sine=np.fromfile(tables/'directed_magnitude_tables_8000/sin8000_i64le.bin',dtype='<i8').reshape(8000,2)
    rows=np.fromfile(tables/'directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    witnesses=checker.replay(sine,rows,removed,16,(1024,512,512))
    assert witnesses[0]==451
    for n in range(-350,350):
        original=(F(n,100),F(n+1,100));left=(F(2*n,200),F(2*n+1,200));right=(F(2*n+1,200),F(2*n+2,200))
        assert original[0]==left[0] and left[1]==right[0] and right[1]==original[1]
    high=checker.M**3-1;p=np.array([[high,5]],dtype='<u4')
    retained=np.array([[high*8+child,5] for child in range(8)],dtype=np.uint64)
    checker.partition(p,np.empty((0,3),dtype=np.uint64),retained)
    assert int(retained[-1,0])*8+2>2**32
    rejected=[]
    for name,bad in [('missing_speed_child',retained[:-1]),('duplicate_speed_child',np.vstack((retained[:-1],retained[-2]))),
                     ('added_phase',retained.copy()),('unknown_parent',retained.copy())]:
        if name=='added_phase':bad[0,1]=6
        if name=='unknown_parent':bad[0,0]=(high-1)*8
        try:checker.partition(p,np.empty((0,3),dtype=np.uint64),bad)
        except ValueError:rejected.append(name)
        else:raise AssertionError('Invalid fine cover accepted: '+name)
    false=np.array([[checker.M**3*8,0,0]],dtype=np.uint64)
    try:checker.partition(p,false,retained)
    except ValueError:rejected.append('fine_key_outside_original_prior')
    else:raise AssertionError('Out of domain fine key accepted')
    return dict(schema='independent_fine_magnitude_checker_controls.v1',status='PASS',conditional_witnesses_replayed=451,
        zero_row_all8children=True,all700closed_one_dimensional_covers_checked=True,uint64_wire_roundtrip=True,
        conditional_partition=checked,rejected_controls=rejected,
        source_hashes={str(f.relative_to(checker.ROOT)):checker.sha(f) for f in (Path(__file__),Path(checker.__file__))},
        actual_new_optical_caps_proved_here=False,actual_new_exclusions_proved=False,global_recovery_proved=False)


if __name__=='__main__':
    result=run();out=HERE/'magnitude_fine_replay_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':result['status'],'conditional_witnesses':451,'rejected':len(result['rejected_controls'])}))
