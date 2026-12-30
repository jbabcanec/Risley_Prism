"""Conditional exclusion potential of finite secant caps on retained cells.

Floating trigonometric ranges and HYPOTHETICAL coefficient bounds only.
This script removes no cells. Full native phase and wedge-magnitude ranges
are included in each tested speed/sign bin. It never reads a fitted model.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import hashlib,json,struct,time
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def sin_range(lo,hi):
    lower=np.minimum(np.sin(lo),np.sin(hi));upper=np.maximum(np.sin(lo),np.sin(hi))
    upper=np.where(np.ceil((lo-np.pi/2)/(2*np.pi))<=np.floor((hi-np.pi/2)/(2*np.pi)),1,upper)
    lower=np.where(np.ceil((lo+np.pi/2)/(2*np.pi))<=np.floor((hi+np.pi/2)/(2*np.pi)),-1,lower)
    return lower,upper


def rotor_difference(lo,hi,k,l):
    dl,dh=sin_range(np.pi*(k-l)*lo/20,np.pi*(k-l)*hi/20)
    sl,sh=sin_range(np.pi*(k+l)*lo/20-np.pi/10,np.pi*(k+l)*hi/20+np.pi/10)
    products=np.stack((dl*sl,dl*sh,dh*sl,dh*sh))
    return -2*np.max(products,axis=0),-2*np.min(products,axis=0)


if __name__=='__main__':
    started=time.perf_counter();record_path=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json';record=json.loads(record_path.read_text())
    data=np.array(record['positions'])[:,0];k,l=np.tril_indices(len(data),-1);dy=data[k]-data[l];sign=np.sign(dy)
    gap=np.abs(dy)-2*record['eta'];keep=gap>0;k,l,sign,gap=(v[keep] for v in (k,l,sign,gap))
    folder=HERE.parent/'ibex/pair_order/cube_1_100_qualified';cube_path=folder/'cube.bin'
    with cube_path.open('rb') as f:M,done=struct.unpack('<II',f.read(8))
    n=M//2;W=(M+63)//64;cube=np.memmap(cube_path,dtype='<u8',mode='r',offset=8,shape=(M,M,W))
    rng=np.random.default_rng(20261101);selected=[];attempts=0
    # Balanced deterministic sample of first-pair near-collision families.
    while len(selected)<1200 and attempts<20000:
        i=int(rng.integers(n));third=int(rng.integers(n));sigma=1 if attempts%2==0 else -1;j=i if sigma==1 else n-1-i
        wedges=(-1,1,1 if attempts%4<2 else -1);ids=[v+(n if s>0 else 0) for v,s in zip((i,j,third),wedges)]
        attempts+=1
        if (int(cube[ids[0],ids[1],ids[2]//64])>>(ids[2]%64))&1:continue
        selected.append((i,j,third,wedges,sigma))
    S=np.sin(np.pi/10);reports=[];caps=(256,384,512,768,1024,2048)
    directed_counts={str(cap):0 for cap in caps};absolute_counts={str(cap):0 for cap in caps}
    for i,j,h,wedges,sigma in selected:
        positive=[];absolute=[]
        for index,wedge in zip((i,j,h),wedges):
            lo=-3.5+index*.01;hi=lo+.01;a,b=rotor_difference(lo,hi,k,l)
            positive.append(S*np.maximum(np.where(sign*wedge>0,b,-a),0))
            absolute.append(S*np.maximum(np.abs(a),np.abs(b)))
        denom=np.sum(positive,axis=0);absolute_denom=np.sum(absolute,axis=0)
        ratios=np.divide(gap,denom,out=np.full_like(gap,np.inf),where=denom>0)
        absolute_ratio=np.max(gap/absolute_denom);best=int(np.argmax(ratios));required=float(ratios[best])
        for cap in caps:directed_counts[str(cap)]+=int(required>cap);absolute_counts[str(cap)]+=int(absolute_ratio>cap)
        reports.append(dict(speed_bins=[i,j,h],wedge_signs=wedges,sigma=sigma,largest_required_common_positive_secant_cap=required,
            largest_required_common_absolute_secant_cap=float(absolute_ratio),witness_pair=[int(k[best]),int(l[best])],
            observed_gap=float(gap[best]),positive_face_change_sum_upper=float(denom[best])))
    values=np.array([r['largest_required_common_positive_secant_cap'] for r in reports]);top=sorted(reports,key=lambda r:-r['largest_required_common_positive_secant_cap'])[:20]
    result=dict(status='CONDITIONAL_NUMERICAL_DIAGNOSTIC_ONLY',tested_retained_cells=len(selected),attempts=attempts,
        sample_scope='Deterministic first-pair same/mirrored-speed bins with opposing wedges; not a population sample',
        required_uniform_positive_secant_cap_quantiles={str(q):float(np.quantile(values,q)) for q in (0,.25,.5,.75,.9,.99,1)},
        conditional_exclusions_if_0_le_Wi_le_cap_proved=directed_counts,
        conditional_exclusions_if_abs_Wi_le_cap_proved=absolute_counts,top_witnesses=top,
        full_native_phase_and_wedge_magnitudes_included=True,floating_trig_enclosures_not_certificates=True,
        record_sha256=hashlib.sha256(record_path.read_bytes()).hexdigest(),cube_sha256=hashlib.sha256(cube_path.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seconds=time.perf_counter()-started,
        no_coefficient_caps_proved=True,no_native_region_excluded=True,candidate_fit_or_truth_read=False,global_recovery_proved=False)
    out=HERE/'secant_magnitude_grid_probe.json'
    if out.exists():raise FileExistsError(out)
    out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='top_witnesses'}),flush=True)
