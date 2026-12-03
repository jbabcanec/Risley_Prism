"""Independent quarter arithmetic, closed-cover and mask-bit63 controls."""
from pathlib import Path
import json,sys
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import verify_magnitude_phase_quarters as checker


def load_prior(path):
    a=np.fromfile(path,dtype=np.dtype([('key','<u8'),('mask','<u4')],align=False))
    return np.column_stack((a['key'],a['mask'])).astype(np.uint64)


def load_removed(path):
    a=np.fromfile(path,dtype=np.dtype([('key','<u8'),('phase','<u4'),('row','<u4')],align=False))
    return np.column_stack((a['key'],a['phase'],a['row'])).astype(np.uint64)


def run():
    folder=checker.BASE/'ibex/global_magnitude/quarter_controls';prior=load_prior(folder/'fine_states.bin')
    zero=np.fromfile(folder/'zero.remaining.bin',dtype='<u8').reshape(-1,2)
    full,_,_=checker.partition(prior,np.empty((0,3),dtype=np.uint64),zero)
    assert np.any(zero[:,1]&np.uint64(1<<63))
    removed=load_removed(folder/'parity.removed.bin');remaining=np.fromfile(folder/'parity.remaining.bin',dtype='<u8').reshape(-1,2)
    part,_,_=checker.partition(prior,removed,remaining)
    tables=checker.BASE/'algebra';sine=np.fromfile(tables/'directed_magnitude_tables_8000/sin8000_i64le.bin',dtype='<i8').reshape(8000,2)
    rows=np.fromfile(tables/'directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    assert checker.replay(sine,rows,removed,16,(1024,512,512))[0]==65
    for half in range(8):
        values=[q for q in range(64) if checker.parent_half(q)==half]
        assert len(values)==8
        for j in range(3):
            choices=sorted({(q>>(2*j))&3 for q in values});base=2*((half>>j)&1)
            assert choices==[base,base+1]
            assert (-18+9*choices[0],-18+9*(choices[1]+1))==(-18+18*((half>>j)&1),18*((half>>j)&1))
    high=8*checker.M**3-1;custom=np.array([[high,128]],dtype=np.uint64)
    allowed=sum(1<<q for q in range(64) if checker.parent_half(q)==7)
    good=np.array([[high,allowed]],dtype=np.uint64)
    checker.partition(custom,np.empty((0,3),dtype=np.uint64),good)
    assert int(checker.popcount64(good[:,1])[0])==8 and high*64+63>2**32
    rejected=[]
    cases={
        'missing_quarter':(np.empty((0,3),dtype=np.uint64),np.array([[high,allowed^(1<<63)]],dtype=np.uint64)),
        'added_absent_half':(np.empty((0,3),dtype=np.uint64),np.array([[high,allowed|1]],dtype=np.uint64)),
        'removed_absent_half':(np.array([[high,0,0]],dtype=np.uint64),np.array([[high,allowed^(1<<63)]],dtype=np.uint64)),
        'duplicate_quarter':(np.array([[high,63,0],[high,63,0]],dtype=np.uint64),np.array([[high,allowed^(1<<63)^(1<<62)]],dtype=np.uint64)),
        'phase64':(np.array([[high,64,0]],dtype=np.uint64),np.array([[high,allowed^(1<<63)]],dtype=np.uint64)),
        'unknown_parent_key':(np.array([[high-1,63,0]],dtype=np.uint64),np.array([[high,allowed^(1<<63)]],dtype=np.uint64)),
    }
    for name,(r,s) in cases.items():
        try:checker.partition(custom,r,s)
        except ValueError:rejected.append(name)
        else:raise AssertionError('Invalid quarter cover accepted: '+name)
    return dict(schema='independent_phase_quarter_checker_controls.v1',status='PASS',conditional_witnesses_replayed=65,
        all8closed_children_per_half_checked=True,mask_bit63_preserved=True,uint64_labels_above2pow32=True,
        zero_partition=full,conditional_partition=part,rejected_controls=rejected,
        source_hashes={str(p.relative_to(checker.ROOT)):checker.sha(p) for p in (Path(__file__),Path(checker.__file__))},
        actual_frontier_scan_replayed_here=False,global_recovery_proved=False)


if __name__=='__main__':
    report=run();out=HERE/'magnitude_phase_quarter_controls.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':report['status'],'witnesses':65,'rejected':len(report['rejected_controls'])}))
