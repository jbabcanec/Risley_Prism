"""Versioned later-face enclosure using exact upstream two-prism correlation.

The frozen v1 kernel remains an independent upper bound. Here the same output
band also contracts the three affine geometry coordinates. For the last face,
eliminating Z from Y=A*Z+d*T and W=K*(d-C*Z) gives the exact identity

 W=(n^2-1)/(c*E^2*(D+E)*v*D)
       * [d*(c*D+q*E*u)-Y*(s*D+q*E*v)].

Only outward interval intersections and minima of independently valid upper
bounds are used. The new positive gain bounds are uniform on the same strip.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import pointwise_partial_upper as old
import pointwise_gain_lowers as lower
import upstream_position_correlation_v2 as upstream
import upstream_two_prism_position as second_upstream
from native_direction_caps import ROOT, digest

air=old.air


def foundations(record,face,*,bits=80,target=F(512)):
    result=old.foundations(record,face,bits=bits,target=target)
    proof=lower.derive(record)
    if proof['output_strip_abs_upper']!=result['output_strip_abs_upper'] or proof['original_prior']!=result['original_prior']:
        raise ValueError('Gain lower bounds use another domain')
    result['source_hashes'].update(proof['source_hashes'])
    result['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['gain_lower_proof_binding']=digest(proof)
    result['gain_closed_lowers']=proof['lower_gain_bounds']
    result['geometry_contraction_passes']=2
    correlated=upstream.derive(record)
    if correlated['original_prior']!=result['original_prior'] or correlated['output_strip_abs_upper']!=result['output_strip_abs_upper']:
        raise ValueError('Upstream correlation uses another original domain')
    result['source_hashes'].update(correlated['source_hashes'])
    result['upstream_correlation_binding']=digest(correlated)
    second=second_upstream.derive(record)
    if second['original_prior']!=result['original_prior'] or second['output_strip_abs_upper']!=result['output_strip_abs_upper']:
        raise ValueError('Second upstream correlation uses another original domain')
    result['source_hashes'].update(second['source_hashes'])
    result['second_upstream_correlation_binding']=digest(second)
    return result


def enclosure(cell,face,R,*,bits=80):
    I=old.DyadicContext(bits).interval;square=air.square;meet=air.intersect
    try:
        if face==1:
            x,y,z,n,N=[I(*p) for p in cell]
            a=air.stage(x,y,n,F(1,6),F(16,15),F(7,25))
            b=air.stage(y,z,N,F(2,5),F(6,5),F(7,20))
            a['A']=meet(a['A'],I(lower.LOWERS[1],F(16,15)))
            b['A']=meet(b['A'],I(lower.LOWERS[2],F(6,5)))
            T1=x/(1-square(x)).sqrt();T2=a['T'];A2=a['A'];A3=b['A'];T3=b['T']
            kap=square(n)-1
            K=a['v']*kap*b['D']/(a['c']*a['E']*(a['D']+a['E'])*b['B']*b['E']*square(b['v']))
            KK=meet(K*b['K'],kap*b['B']*b['E']/(a['c']*a['E']*(a['D']+a['E'])*b['D']*square(a['v'])*b['v']))
            KR=meet(K*b['R'],3*a['v']*kap*square(N)*b['E']/(a['c']*a['E']*(a['D']+a['E'])*square(b['B'])*b['D']*b['v']))
            KJ=K*b['J'];Qcap=F(181,20)
            yc=(A3*A2,A3*(A2*T1+T2),T3);y0=3*A3*(A2*a['glass']+b['glass'])
            def objective(lam):
                CJ=KJ-lam*A3;CQ=A2*CJ-KK*a['C']
                CG=KK+CQ*T1+CJ*T2;CD=K-lam*T3
                constant=3*CQ*a['glass']+3*CJ*b['glass']+KR
                return (CQ,CG,CD),constant
        elif face==2:
            x,z,N=[I(*p) for p in cell]
            b=air.stage(x,z,N,F(2,5),F(6,5),F(7,20))
            b['A']=meet(b['A'],I(lower.LOWERS[2],F(6,5)))
            T2=x/(1-square(x)).sqrt();A3=b['A'];T3=b['T'];Qcap=F(67,2)
            K=(square(N)-1)/(b['c']*b['E']*(b['D']+b['E'])*square(b['v']))
            yc=(A3,A3*T2,T3);y0=3*A3*b['glass']
            def objective(lam):
                CQ=-K*b['C']-lam*A3;CD=K-lam*T3
                return (CQ,CQ*T2,CD),3*CQ*b['glass']
        else:raise ValueError('Wrong face')
        boxes=[I(-Qcap,Qcap),I(2,15),I(50,200)]
        if face==1:boxes[0]=meet(boxes[0],upstream.enclosure(x))
        else:boxes[0]=meet(boxes[0],second_upstream.enclosure(x))
        Y=y0+sum((c*z for c,z in zip(yc,boxes)),I(0))
        if Y.lower>R or Y.upper<-R:
            return dict(kind='output_strip_impossible',output_interval=(Y.lower,Y.upper))
        observed=I(-R,R)
        for _ in range(2):
            for j,c in enumerate(yc):
                if c.lower<=0<=c.upper:continue
                other=y0+sum((yc[k]*boxes[k] for k in range(3) if k!=j),I(0))
                boxes[j]=meet(boxes[j],(observed-other)/c)
        wc,_=objective(F(0));lambdas={F(0)}
        for w,y in zip(wc,yc):
            if y.midpoint:
                lam=w.midpoint/y.midpoint
                if abs(lam)<=1000000:lambdas.add(F(round(16*lam),16))
        best=None;chosen=None
        for lam in sorted(lambdas):
            coefficients,constant=objective(lam)
            upper=abs(lam)*R+(constant+sum((c*z for c,z in zip(coefficients,boxes)),I(0))).upper
            if best is None or upper<best:best,chosen=upper,lam
        route='contracted_affine_output_dual'
        if face==2:
            H=(square(N)-1)/(b['c']*square(b['E'])*(b['D']+b['E'])*b['v']*b['D'])
            aa=b['c']*b['D']+b['q']*b['E']*b['u']
            bb=b['s']*b['D']+b['q']*b['E']*b['v']
            eliminated=(H*(boxes[2]*aa-observed*bb)).upper
            if eliminated<best:best,chosen,route=eliminated,None,'exact_terminal_output_elimination'
        return dict(kind='bounded',partial_upper=best,dual_lambda=chosen,bound_route=route,
            contracted_geometry=tuple((z.lower,z.upper) for z in boxes))
    except air.base.Nonphysical as error:
        return dict(kind='nonphysical',reason=str(error))
