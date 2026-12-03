"""Conditional exact-integer pair-order masks; NOT a recovery certificate.

The output-order monotonicity theorem is not assumed established here. All
reported exclusions are conditional diagnostics and cannot promote a cover.
Native phases retain their full[-18,18] prior; all8 wedge sign orthants remain.
"""
from amplitude_phase import ROOT,HERE,RECORD,F,save,sc,encode
from pathlib import Path
from itertools import product
from functools import lru_cache
import argparse,hashlib,json,time
import numpy as np

def make_pairs(record):
    y=tuple(tuple(map(F,row)) for row in record['positions']);eta=F(record['eta']);rows=[]
    for k in range(1,len(y)):
        for l in range(k):
            for axis in (0,1):
                delta=y[k][axis]-y[l][axis]
                if abs(delta)>2*eta:rows.append((k,l,axis,1 if delta>0 else -1,abs(delta)))
    return [r[:4] for r in sorted(rows,key=lambda r:(-r[4],r[2],r[0],r[1]))]

def masks(record,step):
    n=F(7)/step
    if n.denominator!=1 or not 1<=n<=1024:raise ValueError('Step must divide7;1..1024 bins')
    n=int(n);a,b=step.numerator,step.denominator;den=80*b;rows=make_pairs(record);m=len(rows)
    if 2*len(record['positions'])*(7*b+2*n*a)+den>=2**62:raise ValueError('Integer sign endpoint overflow')
    data=np.asarray(rows,dtype=np.int64);diff=(data[:,0]-data[:,1])[None,:];summ=(data[:,0]+data[:,1])[None,:]
    shift=np.where(data[:,2]==1,den//4,0)[None,:]
    coefficient_positive=(data[:,3]*np.where(data[:,2]==1,1,-1)>0)[None,:]
    wrong={1:np.empty((n,m),dtype=bool),-1:np.empty((n,m),dtype=bool)}
    def flags(lo,hi):
        positive=hi<=(lo//den)*den+den//2
        negative=hi<=((lo-den//2)//den)*den+den
        zero=(lo==hi)&(lo%(den//2)==0)
        return positive,negative,zero
    for start in range(0,n,32):
        ids=np.arange(start,min(n,start+32),dtype=np.int64)[:,None]
        lo=-7*b+2*a*ids;hi=lo+2*a
        dp,dn,dz=flags(diff*lo,diff*hi)
        sp,sn,sz=flags(summ*lo+shift-den//20,summ*hi+shift+den//20)
        nonpositive=(dp&sn)|(dn&sp)|dz|sz
        nonnegative=(dp&sp)|(dn&sn)|dz|sz
        wrong[1][start:start+len(ids)]=np.where(coefficient_positive,nonpositive,nonnegative)
        wrong[-1][start:start+len(ids)]=np.where(coefficient_positive,nonnegative,nonpositive)
    # Independent scalar rational replay of sampled mask entries.
    seed=20261101;checks=0
    for _ in range(2048):
        seed=(1664525*seed+1013904223)%2**32;i=seed%n
        seed=(1664525*seed+1013904223)%2**32;p=seed%m
        k,l,axis,obs=rows[p];lo=F(-7,2)+i*step;hi=lo+step
        dl,dh=F(k-l,40)*lo,F(k-l,40)*hi
        shiftq=F(1,4) if axis==1 else F(0)
        sl,sh=F(k+l,40)*lo-F(1,20)+shiftq,F(k+l,40)*hi+F(1,20)+shiftq
        df,sf=sc.sine_signs(dl,dh),sc.sine_signs(sl,sh)
        zero=(dl==dh and (2*dl).denominator==1) or (sl==sh and (2*sl).denominator==1)
        for wedge in (-1,1):
            sign=obs*wedge*(1 if axis==1 else -1)
            expected=zero or (((df&1) and (sf&2)) or ((df&2) and (sf&1)) if sign>0 else ((df&1) and (sf&1)) or ((df&2) and (sf&2)))
            assert bool(wrong[wedge][i,p])==bool(expected);checks+=1
    rowbits={s:[int.from_bytes(v.tobytes(),'little') for v in np.packbits(wrong[s],axis=1,bitorder='little')] for s in (-1,1)}
    third={s:[int.from_bytes(v.tobytes(),'little') for v in np.packbits(wrong[s],axis=0,bitorder='little').T] for s in (-1,1)}
    return rows,rowbits,third,checks,n

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--step',default='0.05');ap.add_argument('--seconds',type=float,default=30)
    ap.add_argument('--assume-monotone-for-diagnostic',action='store_true');args=ap.parse_args()
    if not args.assume_monotone_for_diagnostic:raise ValueError('Unproved monotonicity acknowledgement required')
    step=F(args.step);out=HERE/'pair_order'/f'step_{step.numerator}_{step.denominator}';out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():raise FileExistsError(out/'summary.json')
    record=json.loads(RECORD.read_text());sc.SignConeOracle(record);start=time.perf_counter()
    pairs,rowbits,third,checks,n=masks(record,step);built=time.perf_counter();allbits=(1<<n)-1;bytes_per=(n+7)//8
    @lru_cache(maxsize=4096)
    def union(sign,common):
        value=0
        while common and value!=allbits:
            low=common&-common;common-=low;value|=third[sign][low.bit_length()-1]
        return value
    reports=[];count=processed=0;deadline=built+args.seconds
    for branch,wedges in enumerate(product((-1,1),repeat=3)):
        packed=np.zeros((n,n,bytes_per),dtype=np.uint8);branch_count=branch_pairs=0
        for i in range(n):
            for j in range(n):
                if time.perf_counter()>=deadline:break
                result=union(wedges[2],rowbits[wedges[0]][i]&rowbits[wedges[1]][j])
                packed[i,j,:]=np.frombuffer(result.to_bytes(bytes_per,'little'),dtype=np.uint8)
                branch_count+=result.bit_count();branch_pairs+=1
            if time.perf_counter()>=deadline:break
        path=out/f'branch_{branch}.npz';np.savez_compressed(path,excluded_third_bins=packed)
        reports.append(dict(wedge_signs=wedges,processed_first_second_pairs=branch_pairs,excluded_triples=branch_count,
            mask_sha256=hashlib.sha256(packed.tobytes()).hexdigest(),file_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        count+=branch_count;processed+=branch_pairs
        print(json.dumps(dict(branch=branch,pairs=branch_pairs,excluded=branch_count,seconds=time.perf_counter()-built)),flush=True)
        if time.perf_counter()>=deadline:break
    summary=dict(assumption='UNPROVED_FACE_MONOTONICITY',monotonicity_proved=False,exclusion_certificate_allowed=False,
        step=step,bins=n,pair_rows=len(pairs),scalar_exact_controls=checks,mask_build_seconds=built-start,
        query_seconds=time.perf_counter()-built,query_budget_seconds=args.seconds,branches=reports,
        processed_first_second_pairs=processed,complete_grid=processed==8*n*n,
        conditional_excluded_triples=count,all_grid_triples=8*n**3,
        conditional_excluded_native_prior_volume_fraction=F(count,8*n**3),
        all_unprocessed_and_unexcluded_cells_retained=True,phase_prior=[-18,18],ordered_prisms_preserved=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),record_sha256=hashlib.sha256(RECORD.read_bytes()).hexdigest(),
        candidate_or_generator_read=False,no_actual_frontier_cells_removed=True,global_recovery_proved=False)
    save(out/'pairs.json',pairs);save(out/'summary.json',summary);print(json.dumps(summary,default=encode),flush=True)

if __name__=='__main__':main()
