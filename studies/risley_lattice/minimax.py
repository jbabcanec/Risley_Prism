"""Worst-case (L-infinity data noise) linear inverse proposals.

The LP only chooses a preconditioner / witness direction. All guarantees
must be supplied by interval evaluation afterwards; solver tolerances do
not enter a certificate as presumed mathematical equalities.
"""
import numpy as np
from scipy.optimize import linprog


def minimax_left_inverse(jacobian):
    """Minimize each inverse row's L1 norm subject to C J = I.

    A pseudoinverse minimizes L2 noise amplification. For a hard independent
    componentwise data-error bound, the relevant amplification is L1.
    QR preconditions the constraints without changing the exact LP. Return
    the floating candidate C, dual parameter directions, and diagnostics.
    J is the Jacobian with respect to box-scaled physical parameters.
    """
    J=np.asarray(jacobian,dtype=float)
    if J.ndim!=2 or J.shape[0]<J.shape[1] or not np.isfinite(J).all():
        raise ValueError('Expected a finite tall full-column-rank Jacobian')
    Q,R=np.linalg.qr(J,mode='reduced')
    if np.linalg.matrix_rank(R)!=J.shape[1]:
        raise ValueError('Numerically rank-deficient Jacobian')
    inverse_R=np.linalg.solve(R,np.eye(R.shape[0]))
    baseline=inverse_R@Q.T
    A=np.column_stack((Q.T,-Q.T))
    objective=np.ones(A.shape[1])
    rows=[];directions=[];records=[]
    for j in range(J.shape[1]):
        scale=np.sum(np.abs(baseline[j]))
        rhs=inverse_R[j]/scale
        result=linprog(objective,A_eq=A,b_eq=rhs,bounds=(0,None),method='highs',
            options={'primal_feasibility_tolerance':1e-9,
                     'dual_feasibility_tolerance':1e-9})
        if result.success:
            c=scale*(result.x[:len(J)]-result.x[len(J):])
            dual=inverse_R@np.asarray(result.eqlin.marginals)
        else:
            c=baseline[j].copy();dual=np.zeros(J.shape[1])
        rows.append(c);directions.append(dual)
        records.append(dict(parameter=j,lp_success=bool(result.success),
            noise_gain=float(np.sum(abs(c))),baseline_gain=float(scale)))
    C=np.asarray(rows)
    return C,np.asarray(directions),dict(rows=records,
        midpoint_left_inverse_defect=float(np.max(abs(C@J-np.eye(J.shape[1])))),
        numerical_lp_only=True)


def coordinate_witnesses(x18, directions, eta, smask=None, *, steps=8, pattern=None):
    """Certified two-point lower bounds for ALL physical coordinates.

    LP duals propose directions only. Symmetric endpoints stay in LO..HI;
    their exact-model data separation is bounded by interval evaluations.
    A feasible pair with distance <= 2 eta gives a minimax coordinate floor
    equal to half its parameter separation for some possible observation.
    With pattern supplied, BOTH endpoints must additionally be certified
    consistent with that actual observation within eta. Otherwise this
    is only a model-family minimax construction.
    """
    from .model import LO,HI,RG,N_PAR,T_PTS
    from .fmodel import forward_iv
    from .ivx import MarginError,msub,ihi,ilo
    if not np.isfinite(eta) or eta<=0:
        raise ValueError('eta must be finite and positive')
    x=np.asarray(x18,dtype=float)
    ds=np.asarray(directions,dtype=float)
    if x.shape!=(N_PAR,) or ds.shape!=(N_PAR,N_PAR) or not np.isfinite(x).all() or not np.isfinite(ds).all():
        raise ValueError('Invalid reference or witness directions')
    if np.any(x<LO) or np.any(x>HI):
        raise ValueError('Reference outside the model box')
    mask=np.ones(T_PTS,dtype=bool) if smask is None else np.asarray(smask,dtype=bool)
    if mask.shape!=(T_PTS,) or not mask.any():
        raise ValueError('This witness protocol requires the standard sample grid and a nonempty mask')
    y=None if pattern is None else np.asarray(pattern,dtype=float)
    if y is not None and (y.shape!=(T_PTS,2) or not np.isfinite(y).all()):
        raise ValueError('Invalid standard-grid observation')
    keep=np.repeat(mask,2)
    records=[]
    for j,d in enumerate(ds):
        raw=d*RG
        with np.errstate(divide='ignore',invalid='ignore'):
            room=np.minimum(HI-x,x-LO)/np.abs(raw)
        room=np.where(raw==0,np.inf,room)
        cap=float(np.min(room))
        def trial(scale):
            a=x-scale*raw;b=x+scale*raw
            if np.any(a<LO) or np.any(a>HI) or np.any(b<LO) or np.any(b>HI):
                return None
            try:
                fa,ra,_,_,ma=forward_iv(a,np.zeros(N_PAR),smask=mask)
                fb,rb,_,_,mb=forward_iv(b,np.zeros(N_PAR),smask=mask)
            except MarginError:
                return None
            dm,dr=msub(fb[keep],rb[keep],fa[keep],ra[keep])
            upper=float(np.max(ihi(np.abs(dm),dr)))
            if upper>np.nextafter(2*eta,-np.inf):
                return None
            observation_sup=None
            if y is not None:
                am,ar=msub(fa[keep],ra[keep],y.ravel()[keep],0.)
                bm,br=msub(fb[keep],rb[keep],y.ravel()[keep],0.)
                observation_sup=[float(np.max(ihi(np.abs(am),ar))),
                                 float(np.max(ihi(np.abs(bm),br)))]
                if max(observation_sup)>eta:return None
            pm,pr=msub(b,0.,a,0.)
            lower=np.maximum(0.,ilo(np.abs(pm),pr))
            lower=np.maximum(0.,np.nextafter(.5*lower,-np.inf))
            return dict(parameter=j,floor=float(lower[j]),
                separation_upper=upper,minus=a.tolist(),plus=b.tolist(),
                both_fit_observation=y is not None,observation_sup=observation_sup,
                scale=float(scale),margins={key:min(ma[key],mb[key]) for key in ma})
        if not np.any(raw) or cap<=0:
            records.append(dict(parameter=j,floor=0.,certified_pair=False));continue
        hi=min(2*eta,np.nextafter(cap,0.));lo=0.;best=None
        for _ in range(steps):
            mid=(lo+hi)/2
            got=trial(mid)
            if got is None: hi=mid
            else: lo=mid;best=got
        if best is None: records.append(dict(parameter=j,floor=0.,certified_pair=False))
        else:
            best['certified_pair']=True;records.append(best)
    return dict(eta=float(eta),coordinates=records,
        scope=('actual-data consistent parameter pairs' if y is not None else
               'local model-family minimax floors; not actual-data ambiguity'),
        arithmetic_assumptions='ivx A-fp and A-libm')
