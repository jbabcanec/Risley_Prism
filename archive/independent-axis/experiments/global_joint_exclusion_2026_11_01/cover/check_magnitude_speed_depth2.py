"""Exact depth2 mapping/partition/primitive controls, independent of C++ search."""
from pathlib import Path
from fractions import Fraction as F
import hashlib,json,time
import numpy as np
import verify_magnitude_speed_depth2 as v

def scalar_sine(table,lo,hi):
    if hi-lo>=16000:return -v.Q,v.Q
    low=min(int(table[lo%16000,0]),int(table[hi%16000,0]));high=max(int(table[lo%16000,1]),int(table[hi%16000,1]))
    if -(-(lo-4000)//16000)<=(hi-4000)//16000:high=v.Q
    if -(-(lo-12000)//16000)<=(hi-12000)//16000:low=-v.Q
    return low,high

def scalar_cost(table,row,n,quarter,wedge):
    axis,k,l,sign,_=map(int,row);shift=4000 if axis else 0
    a=scalar_sine(table,(k+l)*n-800+quarter*400+shift,(k+l)*(n+1)-400+quarter*400+shift)
    b=scalar_sine(table,(k-l)*n,(k-l)*(n+1));products=[x*y for x in a for y in b]
    direct=[(2 if axis else -2)*x for x in products]
    low=min(direct)//v.Q;high=-((-max(direct))//v.Q)
    upper=max(0,high if sign*wedge>0 else -low)
    return -((-int(table[800,1])*upper)//v.Q)

def run():
    started=time.perf_counter();sine_path=v.BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin'
    table=np.fromfile(sine_path,dtype='<i8').reshape(16000,2)
    rows=np.fromfile(v.BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    primitive=0
    for index in (0,1,11,100,499,1000,8000,16000,22000,22749):
        row=rows[index];vector=v.costs(table,row)
        for n in (-1400,-1399,-701,-700,-1,0,1,699,700,1399):
            for quarter in range(4):
                for wedge in (-1,1):
                    j=n+1400+(2800 if wedge==1 else 0)
                    assert int(vector[quarter,j])==scalar_cost(table,row,n,quarter,wedge);primitive+=1
    extremes=0
    for lo,hi in ((-32001,-1),(-16001,-16000),(-12001,-12000),(-4000,-4000),(-1,1),(0,16000),(3999,4000),(4000,4001),(11999,12000),(15999,16001)):
        a,b=v.sine(table,np.array([lo],dtype=np.int64),np.array([hi],dtype=np.int64))
        assert (int(a[0]),int(b[0]))==scalar_sine(table,lo,hi);extremes+=1
    splits=0
    for n in range(-700,700):
        parent=(F(n,200),F(n+1,200));a=(F(2*n,400),F(2*n+1,400));b=(F(2*n+1,400),F(2*n+2,400))
        assert a[0]==parent[0] and a[1]==b[0] and b[1]==parent[1];splits+=1
    mappings=0
    for root in (0,1,699,700,1399,1400**3-1):
        cats=(root//1400**2,(root//1400)%1400,root%1400)
        for old in range(8):
            for new in range(8):
                key=root*64+old*8+new;actual=tuple(int(a[0]) for a in v.coordinates(np.array([key],dtype=np.uint64)))
                expected=tuple((c//700)*2800+4*(c%700)+2*((old>>j)&1)+((new>>j)&1) for j,c in enumerate(cats))
                assert actual==expected;mappings+=1
    prior=np.array([[0,1|(1<<63)],[8*v.M**3-1,(1<<63)]],dtype=np.uint64)
    remaining=np.array([(int(key)*8+c,int(mask)) for key,mask in prior for c in range(8)],dtype=np.uint64)
    removed=np.zeros((0,3),dtype=np.uint64)
    counts,_,_=v.partition(prior,removed,remaining);assert counts['input_phase_cells']==24 and counts['remaining_phase_cells']==24
    mixed=remaining.copy();mixed[0,1]=np.uint64(1<<63);gone=np.array([[0,0,0]],dtype=np.uint64)
    counts,_,_=v.partition(prior,gone,mixed);assert counts['remaining_phase_cells']==23
    failures=[]
    def reject(name,r,s):
        try:v.partition(prior,r,s)
        except ValueError:failures.append(name)
        else:raise AssertionError('Accepted '+name)
    reject('missing_speed_child',removed,remaining[1:])
    extra=remaining.copy();extra[0,1]|=np.uint64(2);reject('added_absent_phase',removed,extra)
    reject('duplicate_removed_label',np.vstack((gone,gone)),mixed)
    reject('phase64',np.array([[0,64,0]],dtype=np.uint64),mixed)
    extra=remaining.copy();extra[-1,0]=np.uint64(64*v.M**3);reject('out_of_domain_key',removed,extra)
    reject('removed_phase_not_parent',np.array([[0,1,0]],dtype=np.uint64),mixed)
    return dict(status='PASS',source_sha256=v.sha(Path(v.__file__)),sine_table_sha256=v.sha(sine_path),
        exact_scalar_primitive_comparisons=primitive,signed_periodic_extrema_controls=extremes,
        complete_one_dimensional_closed_splits=splits,physical_coordinate_mappings=mappings,
        high_uint64_label_and_mask63_controls=True,partition_tamper_controls=failures,
        actual_exclusions_proved=False,global_recovery_proved=False,seconds=time.perf_counter()-started)

if __name__=='__main__':
    path=Path(__file__).with_name('magnitude_speed_depth2_controls.json')
    if path.exists():raise FileExistsError(path)
    report=run();path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report),flush=True)
