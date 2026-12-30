"""Combine necessary signed rows; exact rational duals prove contradictions.

Three continuous amplitude unknowns are shared by all selected observation
differences. Floating ranking and LP status only propose short witnesses.
Every accepted witness is recomputed with the independent integer rotor
implementation and exact rational bounded-domain dual arithmetic.
"""
from pathlib import Path
from fractions import Fraction as F
import argparse,json,time,sys,math,warnings,os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]
sys.path[:0]=[str(ROOT),str(BASE/'cover'),str(HERE)]
import risley_lattice.validated_arithmetic
import current_second_lower10_context as current
import verify_signed_amplitude_v6 as signed
import linear_probe as lp
from check_sampled_sign_cones import encode
import numpy as np


def all_coefficients(table,rows,key,phase,uppers=(512,384,256),lowers=(0,10,10)):
    indices=[int(v[0]) for v in signed.phase.prior.coordinates(np.asarray([key],dtype=np.uint64))]
    axis,k,l,sign,threshold=rows.T;output=[];Q=signed.Q
    for j,index in enumerate(indices):
        n=index%2800-1400;p=(phase>>(3*j))&7;offset=-800+200*p+4000*axis
        al,ah=signed.phase.prior.sine(table,(k+l)*n+offset,(k+l)*(n+1)+offset+200)
        bl,bh=signed.phase.prior.sine(table,(k-l)*n,(k-l)*(n+1))
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));a=product.min(axis=0);b=product.max(axis=0)
        rl=np.where(axis==0,np.floor_divide(-2*b,Q),np.floor_divide(2*a,Q))
        rh=np.where(axis==0,-np.floor_divide(2*a,Q),-np.floor_divide(-2*b,Q))
        orientation=sign*(1 if index>=2800 else -1);h=np.where(orientation==1,rh,-rl)
        output.append(np.where(h>=0,uppers[j]*h,lowers[j]*h))
    return np.stack(output,axis=1)


def exact_row(table,rows,key,phase,ri):
    c=signed.coefficients(table,rows[ri],np.asarray([key],dtype=np.uint64),
        np.asarray([phase],dtype=np.uint32),(512,384,256),(0,10,10))[0]
    return dict(coefficients=[(j,-F(int(c[j]),signed.Q)) for j in range(3)],rhs=-F(int(rows[ri,4]),signed.Q))


def propose(table,rows,state,count):
    key,phase=int(state['key']),int(state['phase']);c=all_coefficients(table,rows,key,phase)
    bounds=tuple((F(int(state['a'+str(j)]),signed.Q),F(int(state['b'+str(j)]),signed.Q)) for j in range(3))
    lo=np.asarray([float(v[0]) for v in bounds]);hi=np.asarray([float(v[1]) for v in bounds]);cf=c.astype(float)/signed.Q
    slack=np.sum(cf*np.where(cf>=0,hi,lo),axis=1)-rows[:,4].astype(float)/signed.Q
    width=np.sum(np.abs(cf)*(hi-lo),axis=1)
    ranking=np.argsort(slack/np.maximum(width,1e-15),kind='stable')
    selected=list(map(int,ranking[:count//2]))
    for axis in (0,1):
        selected.extend(map(int,[v for v in ranking if rows[v,0]==axis][:count//4]))
    selected=list(dict.fromkeys(selected))
    for ri in ranking:
        if len(selected)>=count:break
        if int(ri) not in selected:selected.append(int(ri))
    necessary=[dict(coefficients=[(j,-F(int(c[i,j]),signed.Q)) for j in range(3)],rhs=-F(int(rows[i,4]),signed.Q)) for i in selected]
    result=lp.search(necessary,bounds,2)
    if not result['exact_dual']['infeasibility_proved']:
        return dict(native_key=key,phase=phase,status='UNRESOLVED',phase_one=result['numerical_phase_one_optimum'])
    active=result['exact_dual']['active_weights'];original_indices=[selected[i] for i,w in active]
    independently_recomputed=[exact_row(table,rows,key,phase,ri) for ri in original_indices]
    certificate=lp.dual.exact_certificate(independently_recomputed,bounds,[w for i,w in active])
    if not lp.dual.verify(independently_recomputed,bounds,certificate):raise ArithmeticError('Short exact joint witness failed independent rotor recomputation')
    return dict(native_key=key,phase=phase,status='EXACT_JOINT_AMPLITUDE_EXCLUSION',
                observation_row_indices=original_indices,amplitude_bounds=bounds,certificate=certificate)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--labels',type=int,default=128);ap.add_argument('--rows',type=int,default=256)
    ap.add_argument('--offset',type=int,default=0);ap.add_argument('--selection',choices=('spread','consecutive'),default='spread')
    args=ap.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    if not 1<=args.labels<=4096 or not 8<=args.rows<=2048 or args.rows%4:raise ValueError('Bounded joint-row probe required')
    started=time.perf_counter();ctx=current.context();states=ctx['states']
    table=np.fromfile(BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    rows=np.fromfile(BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    if args.selection=='spread':ids=np.unique(np.linspace(args.offset,len(states)-1,args.labels,dtype=int))
    else:ids=np.arange(args.offset,min(args.offset+args.labels,len(states)))
    if len(ids)==0 or min(ids)<0 or max(ids)>=len(states):raise ValueError('Invalid deterministic label selection')
    reports=[]
    for i,at in enumerate(ids):
        result=propose(table,rows,states[at],args.rows);result['parent_index']=int(at);reports.append(result)
        if (i+1)%32==0:print(json.dumps(dict(processed=i+1,excluded=sum(v['status']=='EXACT_JOINT_AMPLITUDE_EXCLUSION' for v in reports))),flush=True)
    current.completed.check(ctx['bindings'])
    proof=dict(schema='signed_joint_amplitude_dual_proposals.v1',parent_receipt_sha256=current.SCAN_SHA,
        reports=reports,input_and_source_hashes=dict(ctx['bindings']),selected_rows_per_label=args.rows,
        all_other_labels_retained=True,independent_cover_replay_still_required=True,
        no_native_unknown_fixed=True,original_priors_unchanged=True,candidate_or_truth_read=False,
        global_recovery_proved=False,seconds=time.perf_counter()-started)
    for path in (Path(__file__),Path(lp.__file__),Path(lp.dual.__file__)):
        proof['input_and_source_hashes'][str(path.relative_to(ROOT))]=signed.sha(path)
    args.output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    print(json.dumps(dict(processed=len(reports),excluded=sum(v['status']=='EXACT_JOINT_AMPLITUDE_EXCLUSION' for v in reports),seconds=proof['seconds'])),flush=True)


if __name__=='__main__':main()
