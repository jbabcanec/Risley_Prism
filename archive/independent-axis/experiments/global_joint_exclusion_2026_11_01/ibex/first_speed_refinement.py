"""Bisect only the first speed interval; every other unknown remains free."""
from pathlib import Path
import sys,json
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(BASE/'algebra'),str(HERE)]
import risley_lattice.validated_arithmetic
import current_phase16_context as parent
import phase16_amplitude as previous
import directed_magnitude_fixed_tables_32000 as table_gate
import numpy as np
signed=parent.signed;Q=signed.Q
TABLE_SHA='4af33dd3a92a8ea0cebf27096295e7dc9ffec810e3d206b55983bbaaf367d87d'
TABLE_CONTROLS_SHA='3c7e78d4c51cd7cb14b90aff1247a66e483faf768cd224314e818ad078f7f21d'


def table_context(record):
    directory=BASE/'algebra/directed_magnitude_tables_32000';meta_path=directory/'certificate.json';controls_path=directory/'controls.json'
    if signed.sha(meta_path)!=TABLE_SHA or signed.sha(controls_path)!=TABLE_CONTROLS_SHA:raise ValueError('Changed independently replayed refined table')
    meta=json.loads(meta_path.read_text());control=json.loads(controls_path.read_text());table_path=directory/'sin32000_i64le.bin'
    control_source=BASE/'algebra/check_directed_magnitude_tables_32000.py'
    if (control['status']!='PASS' or control['certificate_sha256']!=TABLE_SHA or control['independent_replay_bits']!=192 or
        control['independently_checked_sine_intervals']!=32000 or control['source_sha256']!=signed.sha(control_source) or
        control['table_source_sha256']!=signed.sha(Path(table_gate.__file__))):raise ValueError('Different completed refined-table replay')
    table=np.fromfile(table_path,dtype='<i8').reshape(32000,2)
    if table_gate.digest(meta)!=table_gate.digest(table_gate.metadata(record,tuple(tuple(map(int,r)) for r in table))):raise ValueError('Different table native scope or record')
    bindings=dict(meta['source_hashes'])
    for p in (meta_path,controls_path,table_path,control_source,Path(__file__)):
        bindings[str(p.relative_to(ROOT))]=signed.sha(p)
    parent.completed.check(bindings)
    return table,bindings


def expand(states):
    children=np.repeat(states,2);bits=np.tile(np.asarray([0,1],dtype=np.uint64),len(states))
    children['key']=children['key']*np.uint64(2)+bits
    code=children['key']*np.uint64(4096)+children['phase'];order=np.argsort(code,kind='stable');children=children[order]
    if np.any(np.diff(code[order])==0):raise ValueError('Repeated first-speed child')
    parent_code=states['key']*np.uint64(4096)+states['phase']
    coarse=(children['key']//np.uint64(2))*np.uint64(4096)+children['phase'];at=np.searchsorted(parent_code,coarse)
    if np.any(at>=len(states)) or np.any(parent_code[at]!=coarse) or np.any(np.bincount(at,minlength=len(states))!=2):raise ValueError('Missing closed speed child')
    for j in range(3):
        for field in ('a'+str(j),'b'+str(j)):
            if not np.array_equal(children[field],states[field][at]):raise ValueError('Inherited speed-child amplitude changed')
    return children


def sine(table,lo,hi):
    if np.any(lo>hi):raise ValueError('Reversed refined rotor interval')
    lower=np.minimum(table[lo%32000,0],table[hi%32000,0]);upper=np.maximum(table[lo%32000,1],table[hi%32000,1])
    upper=np.where(-np.floor_divide(-(lo-8000),32000)<=np.floor_divide(hi-8000,32000),Q,upper)
    lower=np.where(-np.floor_divide(-(lo-24000),32000)<=np.floor_divide(hi-24000,32000),-Q,lower)
    return np.where(hi-lo>=32000,-Q,lower),np.where(hi-lo>=32000,Q,upper)


def coefficients(table,row,keys,phases,uppers,lowers):
    axis,k,l,sign,_=map(int,row);original=signed.phase.prior.coordinates(keys//np.uint64(2));result=[]
    bit=(keys%np.uint64(2)).astype(np.int64)
    for j,index in enumerate(original):
        n=2*((index%2800).astype(np.int64)-1400)+(bit if j==0 else 0);width=1 if j==0 else 2
        p=((phases>>(4*j))&15).astype(np.int64);offset=-1600+200*p+(8000 if axis else 0)
        al,ah=sine(table,(k+l)*n+offset,(k+l)*(n+width)+offset+200)
        bl,bh=sine(table,(k-l)*n,(k-l)*(n+width))
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));a=product.min(axis=0);b=product.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*b,Q);rh=-np.floor_divide(2*a,Q)
        else:rl=np.floor_divide(2*a,Q);rh=-np.floor_divide(-2*b,Q)
        orientation=np.where(index>=2800,sign,-sign);h=np.where(orientation==1,rh,-rl)
        if np.any(h < -2*Q) or np.any(h > 2*Q):raise ValueError('Refined first-speed rotor outside global range')
        result.append(np.where(h>=0,uppers[j]*h,lowers[j]*h))
    return np.stack(result,axis=1)


def main():
    output=HERE/'global_magnitude/first_speed_phase16_inherited.bin';manifest=output.with_suffix('.json')
    if output.exists() or manifest.exists():raise FileExistsError(output)
    ctx=parent.context();table,bindings=table_context(ctx['record']);states=expand(ctx['states']);states.tofile(output)
    # Exact integer grid: [2n,2n+2] = [2n,2n+1] union [2n+1,2n+2].
    result=dict(schema='exact_first_speed_bisection_inherited_partition.v1',parent_receipt_sha256=parent.SCAN_SHA,
        parent_state_sha256=signed.sha(ctx['state_path']),parent_labels=len(ctx['states']),child_labels=len(states),
        closed_children_per_parent=2,refined_speed_axis=0,native_speed_widths=['1/800','1/400','1/400'],
        key_encoding='parent_depth2_native_key*2+first_speed_child_bit',phase_bins_per_prism=16,
        inherited_amplitudes_copied_byte_for_byte=True,full_closed_parent_union_preserved=True,
        table_certificate_sha256=TABLE_SHA,table_controls_sha256=TABLE_CONTROLS_SHA,
        no_native_region_excluded_here=True,all18_original_priors_preserved=True,global_recovery_proved=False,
        output_sha256=signed.sha(output),source_sha256=signed.sha(Path(__file__)),
        input_and_source_hashes=dict(ctx['bindings'],**bindings))
    parent.completed.check(result['input_and_source_hashes'])
    manifest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='input_and_source_hashes'}),flush=True)


if __name__=='__main__':main()
