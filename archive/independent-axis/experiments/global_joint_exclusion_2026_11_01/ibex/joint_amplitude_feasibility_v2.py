"""Exact-dual proposals for joint second/third amplitude feasibility.

Every first-amplitude coefficient is nonnegative. Replacing that amplitude
by its proved upper bound is therefore a necessary relaxation, leaving a
two-variable linear feasibility problem. Numerical results only propose
short exact dual witnesses; an independent cover consumer must accept them.
"""
from pathlib import Path
from fractions import Fraction as F
import sys,json,time,argparse,math
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import risley_lattice.validated_arithmetic
import current_second_lower_context as current
import verify_signed_amplitude_v5 as signed
import linear_probe as lp
from check_sampled_sign_cones import encode
import numpy as np

HERE=Path(__file__).resolve().parent;BASE=HERE.parent;ROOT=BASE.parents[1]


def all_coefficients(table,rows,key,phase):
    """Vectorize over observations, rather than repeatedly over one label."""
    axis,k,l,sign,_=rows.T;coordinates=signed.phase.prior.coordinates(np.array([key],dtype=np.uint64));out=[];Q=signed.Q
    for j,coordinate in enumerate(coordinates):
        index=int(coordinate[0]);n=index%2800-1400;p=(phase>>(3*j))&7
        offset=-800+200*p+4000*axis
        al,ah=signed.phase.prior.sine(table,(k+l)*n+offset,(k+l)*(n+1)+offset+200)
        bl,bh=signed.phase.prior.sine(table,(k-l)*n,(k-l)*(n+1))
        product=np.stack((al*bl,al*bh,ah*bl,ah*bh));a=product.min(axis=0);b=product.max(axis=0)
        lower=np.where(axis==0,np.floor_divide(-2*b,Q),np.floor_divide(2*a,Q))
        upper=np.where(axis==0,-np.floor_divide(2*a,Q),-np.floor_divide(-2*b,Q))
        orientation=sign*(1 if index>=2800 else -1);h=np.where(orientation==1,upper,-lower)
        out.append(np.where(h>=0,(512,384,256)[j]*h,(0,1,10)[j]*h))
    result=np.stack(out,axis=1)
    if np.any(result[:,0]<0):raise ValueError('First amplitude cannot be fixed at upper support')
    return result


def necessary_rows(indices,coefficients,observations,state):
    Q=signed.Q;hi1=int(state['b0']);result=[]
    for index in indices:
        c=tuple(map(int,coefficients[index]));rhs=int(observations[index,4])*Q
        if c[0]<0:raise ValueError('Wrong first-amplitude support sign')
        result.append(dict(coefficients=[(0,F(-c[1],Q)),(1,F(-c[2],Q))],rhs=F(c[0]*hi1-rhs,Q*Q),
            rule='completed_signed_row_with_first_amplitude_upper_support'))
    bounds=tuple((F(int(state['a'+str(j)]),Q),F(int(state['b'+str(j)]),Q)) for j in (1,2))
    return result,bounds


def proposal_indices(coefficients,observations,state,count=64):
    # Floating scores are only an untrusted selection heuristic. Each chosen
    # row is reconstructed with exact integers before any dual can be valid.
    c=coefficients.astype(float);lo=np.array([int(state['a'+str(j)]) for j in range(3)],float)
    hi=np.array([int(state['b'+str(j)]) for j in range(3)],float)
    support=np.sum(c*np.where(c>=0,hi,lo),axis=1);rhs=observations[:,4].astype(float)*signed.Q
    width=np.sum(np.abs(c[:,1:])*(hi-lo)[1:],axis=1)
    score=(support-rhs)/np.maximum(width,1.)
    choices=set(map(int,np.argsort(score,kind='stable')[:count]))
    for mask in (coefficients[:,1]<0,coefficients[:,2]<0,observations[:,0]==1):
        available=np.flatnonzero(mask);order=available[np.argsort(score[available],kind='stable')[:8]];choices.update(map(int,order))
    return sorted(choices)


def cutting_search(coefficients,observations,state):
    import warnings
    from scipy.optimize import linprog,OptimizeWarning
    indices=proposal_indices(coefficients,observations,state);result=None
    for iteration in range(10):
        indices_used=list(indices);rows,bounds=necessary_rows(indices_used,coefficients,observations,state)
        A=np.zeros((len(rows),3));rhs=np.zeros(len(rows))
        for i,row in enumerate(rows):
            for j,c in row['coefficients']:A[i,j]=float(c)
            A[i,2]=-1;rhs[i]=float(row['rhs'])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            proposal=linprog([0.,0.,1.],A_ub=A,b_ub=rhs,bounds=[tuple(map(float,b)) for b in bounds]+[(0,None)],
                method='highs',options=dict(time_limit=1.,threads=1,parallel=False,presolve=True,
                primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-9))
        marginals=getattr(getattr(proposal,'ineqlin',None),'marginals',None)
        weights=[F(0)]*len(rows)
        if marginals is not None and len(marginals)==len(rows):weights=[F(max(0.,-float(v))) if math.isfinite(float(v)) else F(0) for v in marginals]
        certificate=lp.dual.exact_certificate(rows,bounds,weights)
        result=dict(numerical_status=int(proposal.status),numerical_phase_one_optimum=None if proposal.fun is None else float(proposal.fun),
            exact_dual=certificate,cutting_iterations=iteration+1,all_observation_rows_examined_for_separation=False)
        if certificate['infeasibility_proved'] or proposal.x is None:break
        point=np.asarray(proposal.x[:2]);c=coefficients.astype(float)
        residual=(observations[:,4].astype(float)*signed.Q-c[:,0]*int(state['b0']))/signed.Q**2-c[:,1:]@point/signed.Q
        residual[np.asarray(indices,dtype=int)]=-np.inf
        violated=np.flatnonzero(residual>0)
        result['all_observation_rows_examined_for_separation']=True
        if not len(violated):break
        scale=np.maximum(np.max(np.abs(c[:,1:]),axis=1)/signed.Q,1.)
        ranked=violated[np.argsort(-(residual[violated]/scale[violated]),kind='stable')[:32]]
        indices=sorted(set(indices)|set(map(int,ranked)))
    # If the last allowed iteration adds rows, reconstruct ONLY the rows
    # actually used by that last solve and its exact certificate.
    return rows,bounds,result,indices_used


def main():
    p=argparse.ArgumentParser();p.add_argument('--count',type=int,default=64);p.add_argument('--seconds',type=float,default=45)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if not 1<=a.count<=4096 or not 0<a.seconds<=120:raise ValueError('Bounded pilot required')
    ctx=current.context();states=ctx['states'];initial=ctx['dependency_binding']
    excluded={(r['native_key'],r['phase']) for r in ctx['native']['excluded_labels']}
    eligible=[i for i,s in enumerate(states) if (int(s['key']),int(s['phase'])) not in excluded]
    eligible.sort(key=lambda i:((int(states[i]['b1'])-int(states[i]['a1']))*(int(states[i]['b2'])-int(states[i]['a2'])),int(states[i]['key']),int(states[i]['phase'])))
    chosen=eligible[:a.count]
    table=np.fromfile(BASE/'algebra/directed_magnitude_tables_16000/sin16000_i64le.bin',dtype='<i8').reshape(16000,2)
    observations=np.fromfile(BASE/'algebra/directed_magnitude_tables/rows_i64le.bin',dtype='<i8').reshape(-1,5)
    start=time.perf_counter();results=[];witnesses=[]
    for i in chosen:
        if time.perf_counter()-start>a.seconds:break
        state=states[i];key,phase=int(state['key']),int(state['phase'])
        coefficients=all_coefficients(table,observations,key,phase);rows,bounds,result,indices=cutting_search(coefficients,observations,state)
        info=dict(native_key=key,phase=phase,row_count=len(rows),numerical_status=result['numerical_status'],
            numerical_phase_one=result['numerical_phase_one_optimum'],cutting_iterations=result['cutting_iterations'],all_rows_examined=result['all_observation_rows_examined_for_separation'],exact_exclusion=result['exact_dual']['infeasibility_proved'])
        results.append(info)
        if info['exact_exclusion']:
            active=result['exact_dual']['active_weights'];small_rows=[rows[j] for j,w in active];weights=[w for j,w in active]
            certificate=lp.dual.exact_certificate(small_rows,bounds,weights)
            if not lp.dual.verify(small_rows,bounds,certificate):raise AssertionError('Compressed exact dual failed')
            witnesses.append(dict(native_key=key,phase=phase,observation_rows=[indices[j] for j,w in active],certificate=certificate))
        if len(results)%64==0:print(json.dumps(dict(processed=len(results),proposed_exact_exclusions=len(witnesses),seconds=time.perf_counter()-start)),flush=True)
    if current.context()['dependency_binding']!=initial:raise ValueError('Current proof closure changed')
    proof=dict(schema='joint_second_third_amplitude_dual_proposals.v2',dependency_binding=initial,input_and_source_hashes=ctx['bindings'],
        source_sha256=current.completed.sha(__file__),selected_limit=a.count,processed=len(results),results=results,witnesses=witnesses,
        selection_rule='smallest final amplitude2/amplitude3 width product; native6 exclusions skipped; exact key/phase ties',
        first_amplitude_only_replaced_by_necessary_upper_support=True,original_native_unknowns=18,
        final_independent_cover_consumer_required=True,global_recovery_proved=False,seconds=time.perf_counter()-start)
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(proof,default=encode,indent=2)+'\n')
    print(json.dumps(dict(processed=len(results),proposed_exact_exclusions=len(witnesses),seconds=proof['seconds'])),flush=True)


if __name__=='__main__':main()
