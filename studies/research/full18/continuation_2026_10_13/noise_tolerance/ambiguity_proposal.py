"""Bounded deterministic small-noise ambiguity proposals, not proof arithmetic."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
from pathlib import Path
import json
import sys
import numpy as np
from scipy.optimize import linprog, least_squares

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'global_exclusion'))
from structural_rivals import center,forward,COORDS


def proposed(target,d_displacement,coordinate=17,initial=None):
    theta0=center()
    native=theta0.copy()
    native[coordinate]+=d_displacement
    free=np.array([i for i in range(18) if i!=coordinate])
    def fun(u):
        x=native.copy();x[free]+=u*.001
        f,j,_=forward(x)
        return (f-target)*1e7,j[:,free]*1e4
    fitted=least_squares(lambda u:fun(u)[0],np.zeros(17) if initial is None else initial[free],jac=lambda u:fun(u)[1],
                         bounds=(-4,4),ftol=1e-12,xtol=1e-12,gtol=1e-12,max_nfev=80)
    native[free]+=fitted.x*.001
    history=[]
    # Sequential minimax linearizations. Eight fixed steps, no large search.
    for iteration in range(8):
        f,j,_=forward(native);r=(f-target)*1e7
        a=j[:,free]*1e4
        rows=np.r_[np.c_[a,-np.ones(400)],np.c_[-a,-np.ones(400)]]
        bounds=[(-.01,.01)]*17+[(0,None)]
        lp=linprog(np.r_[np.zeros(17),1],A_ub=rows,b_ub=np.r_[-r,r],bounds=bounds,
                   method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        if not lp.success:break
        candidate=native.copy();candidate[free]+=lp.x[:17]*.001
        fnew,_,_=forward(candidate)
        history.append({'iteration':iteration,'old_residual':float(max(abs(f-target))),
                        'new_residual':float(max(abs(fnew-target))), 'lp_residual':float(lp.fun/1e7)})
        if max(abs(fnew-target)) < max(abs(f-target)):native=candidate
    f,_,guards=forward(native)
    return {'theta':native.tolist(),'coordinate':int(coordinate),'displacement_requested':d_displacement,
            'displacement':(native-theta0).tolist(),'floating_residual_inf':float(max(abs(f-target))),
            'floating_guards':guards,'history':history,'least_squares_nfev':fitted.nfev}


def main():
    target,j,_=forward(center())
    out={'status':'FLOATING_PROPOSALS_ONLY','coordinates':COORDS,'proposals':[]}
    aa=j*100
    a=np.r_[np.c_[aa,-np.ones(400)],np.c_[-aa,-np.ones(400)]]
    rows=[]
    for i in range(18):
        bounds=[(-4,4)]*18+[(0,None)];bounds[i]=(1,1)
        lp=linprog(np.r_[np.zeros(18),1],A_ub=a,b_ub=np.zeros(800),bounds=bounds,
                   method='highs',options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        assert lp.success
        rows.append({'coordinate':i,'name':COORDS[i],'residual_linearized':lp.fun/1e5,'direction':lp.x[:18].tolist()})
    out['linear_minimax_proposals']=rows
    best=min(rows,key=lambda r:r['residual_linearized'])
    print('best linear',best,flush=True)
    for disp in [.001001,-.001001,.002001,-.002001]:
        row=proposed(target,disp,best['coordinate'],np.array(best['direction'])*disp/.001)
        out['proposals'].append(row)
        print(disp,row['floating_residual_inf'],flush=True)
    (ROOT/'ambiguity_proposals.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
