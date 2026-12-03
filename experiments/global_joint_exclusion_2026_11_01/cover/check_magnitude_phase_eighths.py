"""Exact sparse phase-child, integer-witness and immutable-table controls."""
from pathlib import Path
from fractions import Fraction as F
from unittest.mock import patch
import json,time
import numpy as np
import verify_magnitude_phase_eighths as v
from check_magnitude_speed_depth2 import scalar_sine

def scalar_cost(table,row,n,p,wedge):
    axis,k,l,sign,_=map(int,row);shift=4000 if axis else 0
    a=scalar_sine(table,(k+l)*n-800+200*p+shift,(k+l)*(n+1)-600+200*p+shift)
    b=scalar_sine(table,(k-l)*n,(k-l)*(n+1));values=[(2 if axis else -2)*x*y for x in a for y in b]
    low=min(values)//v.Q;high=-((-max(values))//v.Q)
    upper=max(0,high if sign*wedge>0 else -low)
    return -((-int(table[800,1])*upper)//v.Q)

def run():
    started=time.perf_counter();table_path=v.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin'
    table=np.fromfile(table_path,dtype='<i8').reshape(16000,2)
    rows=np.fromfile(v.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    primitive=0
    for index in (0,1,11,100,499,1000,8000,16000,22000,22749):
        vector=v.costs(table,rows[index])
        for n in (-1400,-700,-1,0,1399):
            for p in range(8):
                for wedge in (-1,1):
                    j=n+1400+(2800 if wedge==1 else 0)
                    assert int(vector[p,j])==scalar_cost(table,rows[index],n,p,wedge);primitive+=1
    counts=[0]*64
    for p in range(512):
        digits=(p&7,(p>>3)&7,(p>>6)&7);q=(digits[0]//2)+4*(digits[1]//2)+16*(digits[2]//2)
        assert int(v.parent_quarter(p))==q;counts[q]+=1
        for d in digits:
            lo,hi=F(-18)+F(9,2)*d,F(-18)+F(9,2)*(d+1)
            assert F(-18)+9*(d//2)<=lo<hi<=F(-18)+9*(d//2+1)
    assert counts==[8]*64
    for q in range(4):
        assert F(-18)+F(9,2)*(2*q)==F(-18)+9*q
        assert F(-18)+F(9,2)*(2*q+2)==F(-18)+9*(q+1)
    before=np.array([[0,1|(1<<63)],[64*v.M**3-1,1<<63]],dtype=np.uint64)
    remaining=np.array([(int(key),p) for key,mask in before for p in range(512) if int(mask)&(1<<int(v.parent_quarter(p)))],dtype=np.uint64)
    empty=np.zeros((0,3),dtype=np.uint64);count,_,_=v.partition(before,empty,remaining)
    assert count['input_phase_cells']==24 and count['remaining_native_cells']==2
    removed=np.array([[0,0,0]],dtype=np.uint64);mixed=remaining[1:]
    count,_,_=v.partition(before,removed,mixed);assert count['remaining_phase_cells']==23
    bad=[]
    def reject(name,r,s):
        try:v.partition(before,r,s)
        except ValueError:bad.append(name)
        else:raise AssertionError('Accepted '+name)
    reject('missing_child',empty,mixed)
    reject('duplicate_child',np.vstack((removed,removed)),mixed)
    reject('absent_parent_quarter',np.array([[0,2,0]],dtype=np.uint64),mixed)
    reject('phase512',np.array([[0,512,0]],dtype=np.uint64),mixed)
    reject('unordered_survivors',empty,remaining[::-1])
    extra=remaining.copy();extra[-1,0]=np.uint64(64*v.M**3);reject('out_of_domain_key',empty,extra)
    record=json.loads((v.ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json').read_text())
    proof=json.loads((v.BASE/'algebra/directed_magnitude_v3_proved/optical_certificate.json').read_text())
    pred=json.loads((v.BASE/'ibex/global_magnitude/depth2_full.independent.json').read_text())
    _,_,receipt=v.tables(record,proof,pred)
    original=v.sha
    with patch.object(v,'sha',lambda p:'0'*64 if Path(p).resolve()==table_path.resolve() else original(p)):
        try:v.tables(record,proof,pred)
        except ValueError:bad.append('changed_reused_sine_bytes')
        else:raise AssertionError('Changed table bytes accepted')
    return dict(status='PASS',source_sha256=v.sha(Path(v.__file__)),table_receipt_dependency=receipt,
        exact_scalar_primitive_comparisons=primitive,all512_parent_quarter_mappings=True,
        all64_closed_quarter_cells_covered_by8_children=True,high_uint64_keys_and_phase511=True,
        tamper_controls=bad,actual_exclusions_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-started)

if __name__=='__main__':
    path=Path(__file__).with_name('magnitude_phase_eighth_controls.json')
    if path.exists():raise FileExistsError(path)
    report=run();path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','exact_scalar_primitive_comparisons','tamper_controls','seconds')}),flush=True)
