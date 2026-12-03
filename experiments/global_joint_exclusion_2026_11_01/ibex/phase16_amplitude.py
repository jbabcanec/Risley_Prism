"""Exact closed subdivision of each retained phase cube into eight children."""
from pathlib import Path
import sys, json, hashlib
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(HERE)]
import risley_lattice.validated_arithmetic
import current_amplitude_resume_context as parent
import verify_signed_amplitude_v6 as signed
import numpy as np


def coarsen(phases):
    return ((phases&15)//2)+((((phases>>4)&15)//2)<<3)+((((phases>>8)&15)//2)<<6)


def expand(states):
    children=np.repeat(states,8);bits=np.tile(np.arange(8,dtype=np.uint32),len(states))
    p=children['phase'].copy()
    children['phase']=2*(p&7)+(bits&1)+((2*((p>>3)&7)+((bits>>1)&1))<<4)+((2*((p>>6)&7)+((bits>>2)&1))<<8)
    codes=children['key']*np.uint64(4096)+children['phase'];order=np.argsort(codes,kind='stable');children=children[order]
    if np.any(np.diff(codes[order])==0):raise ValueError('Repeated phase child')
    old_codes=states['key']*np.uint64(512)+states['phase']
    coarse_codes=children['key']*np.uint64(512)+coarsen(children['phase'])
    at=np.searchsorted(old_codes,coarse_codes)
    if np.any(at>=len(states)) or np.any(old_codes[at]!=coarse_codes) or np.any(np.bincount(at,minlength=len(states))!=8):raise ValueError('Incomplete phase parent partition')
    for j in range(3):
        for field in ('a'+str(j),'b'+str(j)):
            if not np.array_equal(children[field],states[field][at]):raise ValueError('Child amplitude changed without proof')
    return children


def coefficients(table,row,keys,phases,uppers,lowers):
    axis,k,l,sign,_=map(int,row);indices=signed.phase.prior.coordinates(keys);result=[];Q=signed.Q
    for j,index in enumerate(indices):
        n=(index%2800).astype(np.int64)-1400;p=((phases>>(4*j))&15).astype(np.int64)
        offset=-800+100*p+(4000 if axis else 0)
        al,ah=signed.phase.prior.sine(table,(k+l)*n+offset,(k+l)*(n+1)+offset+100)
        bl,bh=signed.phase.prior.sine(table,(k-l)*n,(k-l)*(n+1))
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));a=product.min(axis=0);b=product.max(axis=0)
        if axis==0:rl=np.floor_divide(-2*b,Q);rh=-np.floor_divide(2*a,Q)
        else:rl=np.floor_divide(2*a,Q);rh=-np.floor_divide(-2*b,Q)
        orientation=np.where(index>=2800,sign,-sign);h=np.where(orientation==1,rh,-rl)
        if np.any(h < -2*Q) or np.any(h > 2*Q):raise ValueError('Refined rotor outside global range')
        result.append(np.where(h>=0,uppers[j]*h,lowers[j]*h))
    return np.stack(result,axis=1)


def main():
    output=HERE/'global_magnitude/phase16_lower10_inherited.bin';manifest=output.with_suffix('.json')
    if output.exists() or manifest.exists():raise FileExistsError(output)
    ctx=parent.context();states=expand(ctx['states']);states.tofile(output)
    # Each old 4.5 degree closed interval is the union of two 2.25 degree
    # closed intervals. Tensoring the three exact bisections gives all eight.
    for old in range(8):
        a,b=-800+200*old,-600+200*old;mid=(a+b)//2
        if (a,mid,b)!=(-800+100*(2*old),-700+100*(2*old),-700+100*(2*old+1)):
            raise ArithmeticError('Phase subdivision gap')
    parent.completed.check(ctx['bindings'])
    result=dict(schema='exact_phase_eighth_to_sixteenth_inherited_partition.v1',
        parent_receipt_sha256=parent.SCAN_SHA,parent_state_sha256=signed.sha(ctx['state_path']),
        parent_labels=len(ctx['states']),child_labels=len(states),closed_children_per_parent=8,
        parent_phase_bits_per_prism=3,child_phase_bits_per_prism=4,
        phase_table_period=16000,old_phase_step=200,new_phase_step=100,
        inherited_amplitudes_copied_byte_for_byte=True,full_closed_parent_union_preserved=True,
        no_native_region_excluded_here=True,global_recovery_proved=False,
        output_sha256=signed.sha(output),source_sha256=signed.sha(Path(__file__)),input_and_source_hashes=ctx['bindings'])
    manifest.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='input_and_source_hashes'}),flush=True)


if __name__=='__main__':main()
