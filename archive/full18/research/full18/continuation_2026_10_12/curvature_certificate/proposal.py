"""Propose frozen projection matrices; float diagnostics are not certificates."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse
import json
from pathlib import Path
import time
import itertools
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import bmat,csr_matrix,eye
from optical_float import optical,center,COORDS,SCALE

ROOT=Path(__file__).resolve().parent

def metrics(C,J,H,eta):
    PH=np.einsum('ak,kij->aij',C,H)
    noise=np.sum(np.abs(C),axis=1)*eta
    curv=np.sum(np.abs(PH),axis=(1,2))
    return {'eta':eta,'defect_inf':float(np.max(np.sum(np.abs(C@J-np.eye(18)),axis=1))),
            'noise_rows':noise.tolist(),'center_curvature_rows':curv.tolist(),
            'center_selfmap_rows':(noise+.5*curv).tolist(),
            'noise_max':float(noise.max()),'center_curvature_max':float(curv.max()),
            'center_selfmap_max':float((noise+.5*curv).max())}


def lp_projection(J,H,eta,weight,third=None,extra=None,third_weight=None,extra_weight=None,rows=None,sample_penalty=None,checkpoint=None):
    """Minimize eta*||c||1 + weight*sum_ij|c H_ij| under c J=e_a.

    Column whitening of J and scaling d=eta*c avoid tiny LP tolerances.
    The upper-triangular Hessian entries receive their exact multiplicity.
    """
    U,s,Vt=np.linalg.svd(J,full_matrices=False)
    W=Vt.T/s
    rhs=eta*W
    i,j=np.triu_indices(18)
    B=H[:,i,j]*(np.where(i==j,1,2)[None,:])*weight/eta
    if third is not None:
        triples=list(itertools.combinations_with_replacement(range(18),3))
        cols=[]
        for triple in triples:
            perms=set(itertools.permutations(triple))
            cols.append(sum(third[:,a,b,c] for a,b,c in perms))
        tw=weight if third_weight is None else third_weight
        B=np.column_stack([B,np.stack(cols,axis=1)*tw/eta])
    if extra is not None:
        ew=weight if extra_weight is None else extra_weight
        B=np.column_stack([B,extra*ew/eta])
    # Suppress analytically zero pure-geometry Hessians and negligible entries.
    keep=np.max(np.abs(B),axis=0)>1e-15;B=B[:,keep]
    m=400;p=B.shape[1]
    I=eye(m,format='csr');T=eye(p,format='csr')
    inequalities=bmat([[I,-I,None],[-I,-I,None],
                       [csr_matrix(B.T),None,-T],[-csr_matrix(B.T),None,-T]],format='csr')
    equality=bmat([[csr_matrix(U.T),None,None]],format='csr')
    # bmat cannot infer widths of all-None cols; explicitly horizontally stack.
    from scipy.sparse import hstack
    equality=hstack([csr_matrix(U.T),csr_matrix((18,m+p))],format='csr')
    noise_weights=np.ones(m) if sample_penalty is None else 1+np.asarray(sample_penalty)/eta
    objective=np.r_[np.zeros(m),noise_weights,np.ones(p)]
    bounds=[(None,None)]*m+[(0,None)]*(m+p)
    C=[]
    chosen=list(range(18)) if rows is None else list(rows)
    for a in chosen:
        result=linprog(objective,A_ub=inequalities,b_ub=np.zeros(2*m+2*p),
                       A_eq=equality,b_eq=rhs[a],bounds=bounds,method='highs',
                       options={'dual_feasibility_tolerance':1e-9,
                                'primal_feasibility_tolerance':1e-9})
        if not result.success:raise RuntimeError((a,result.message))
        C.append(result.x[:m]/eta)
        print('LP row',a,COORDS[a],result.fun,flush=True)
        if checkpoint is not None:
            interim=np.array(C)
            interim+=(np.eye(18)[chosen[:len(C)]]-interim@J)@((Vt.T/s)@U.T)
            np.savez_compressed(checkpoint,C=interim,rows=np.array(chosen[:len(C)]))
    C=np.array(C)
    # Restore tiny floating equality drift. Still only a numerical proposal.
    if rows is None:C=np.linalg.solve(C@J,C)
    else:C+=(np.eye(18)[chosen]-C@J)@((Vt.T/s)@U.T)
    return C


def finite_difference_third(h=.01):
    """Fourth-order finite differences solely for proposing fixed C."""
    theta=center();T=[]
    for j in range(18):
        e=np.eye(18)[j]*SCALE*h
        h1=optical(theta+e)[2];hm1=optical(theta-e)[2]
        h2=optical(theta+2*e)[2];hm2=optical(theta-2*e)[2]
        T.append((hm2-8*hm1+8*h1-h2)/(12*h))
    T=np.stack(T,axis=-1)
    # Respect exact derivative symmetry when constructing a numerical proposal.
    return sum(T.transpose((0,)+tuple(i+1 for i in p))
               for p in itertools.permutations(range(3)))/6


def finite_difference_speed_fourth(h=.1):
    """Return Taylor coefficients for quadratic speed variation of Hessian.

    The first three columns of x are the original unchanged native speeds.
    Uses fourth-order five-point directional differences; only a proposal.
    """
    theta=center();H0=optical(theta)[2]
    def second(direction):
        e=SCALE*h*direction
        hp=optical(theta+e)[2];hm=optical(theta-e)[2]
        hpp=optical(theta+2*e)[2];hmm=optical(theta-2*e)[2]
        return (-hpp+16*hp-30*H0+16*hm-hmm)/(12*h*h)
    directions=np.eye(18)[:3]
    diagonals=[second(e) for e in directions]
    pair_coefficients=[]
    for i,j in itertools.combinations_with_replacement(range(3),2):
        value=diagonals[i]*.5 if i==j else (second(directions[i]+directions[j])-diagonals[i]-diagonals[j])*.5
        pair_coefficients.append(value)
    # shape sample, Hessian-row, Hessian-column, speed-monomial
    return np.stack(pair_coefficients,axis=-1)


def probe_projection(C,seed=1012,random_corners=6):
    """Fixed proof-design probes, not enclosure or optical recovery trials."""
    theta=center();F0=optical(theta)[0];rng=np.random.default_rng(seed)
    points=[np.r_[bits,np.zeros(15)]
            for bits in itertools.product([-1,1],repeat=3)]
    points += [rng.choice([-1,1],18) for _ in range(random_corners)]
    records=[]
    for x in points:
        F,J,H=optical(theta+SCALE*x)
        ph=np.einsum('ak,kij->aij',C,H)
        records.append({'x':x.tolist(),
                        'projected_curvature_rows':np.sum(abs(ph),axis=(1,2)).tolist(),
                        'jacobian_defect_rows':np.sum(abs(np.eye(18)-C@J),axis=1).tolist(),
                        'nominal_map':(x+C@(F0-F)).tolist()})
    return {'scope':'Floating proof-design probes only; no box coverage or recovery trial',
            'seed':seed,'records':records}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--lp',action='store_true')
    ap.add_argument('--eta',type=float,default=1e-8)
    ap.add_argument('--weight',type=float,default=.5)
    ap.add_argument('--third',action='store_true')
    args=ap.parse_args();start=time.time()
    F,J,H=optical();U,s,Vt=np.linalg.svd(J,full_matrices=False)
    C=(Vt.T/s)@U.T
    out={'kind':'floating-proposal-only','native_center':center().tolist(),
         'native_halfwidth':SCALE,'coordinate_order':COORDS,
         'singular_values':s.tolist(),'condition':float(s[0]/s[-1]),
         'pseudoinverse':metrics(C,J,H,args.eta)}
    arrays={'F':F,'J':J,'H':H,'C_pinv':C,'center':center()}
    print(json.dumps(out,indent=2),flush=True)
    if args.lp:
        third=finite_difference_third() if args.third else None
        if third is not None:arrays['T_fd']=third
        C=lp_projection(J,H,args.eta,args.weight,third)
        out['lp_weight']=args.weight
        out['lp']=metrics(C,J,H,args.eta);arrays['C_lp']=C
        print(json.dumps(out['lp'],indent=2),flush=True)
    out['elapsed_seconds']=time.time()-start
    name='proposal_lp_third' if args.third else ('proposal_lp' if args.lp else 'proposal_pinv')
    np.savez(ROOT/(name+'.npz'),**arrays)
    (ROOT/(name+'.json')).write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
