"""Exact second projected-face derivative in correlated Qbar2 coordinates.

Qbar2=A2*(Qbar1+gap*T1+3*glass2). With the stage derivatives of the
audited lower-v1 kernel, KJ=K*J3, KK=K*K3, KR=K*R3,
 H=KJ-KK*C2/A2,
 W=H*Qbar2+(KK+KJ*T2)*gap+K*screen+3*KJ*glass3+KR,
 Y=A3*Qbar2+A3*T2*gap+T3*screen+3*A3*glass3.
All native source/gap/screen/index ranges remain represented. Two inverse
position correlations and the observed output strip impose necessary cuts.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import later_partial_lower_v1 as base
import upstream_two_prism_position as upstream

old=base.old;air=base.air


def foundations(record,face=1,*,bits=96,target=F(10)):
    if face!=1:raise ValueError('Second face required')
    result=base.foundations(record,face,bits=bits,target=target)
    proof=upstream.derive(record)
    if proof['original_prior']!=result['original_prior'] or proof['output_strip_abs_upper']!=result['output_strip_abs_upper']:
        raise ValueError('Different Qbar2 native domain')
    result['source_hashes'].update(proof['source_hashes'])
    result['source_hashes'][str(Path(__file__).relative_to(base.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['schema']='second_partial_correlated_Qbar2_foundation.v1'
    result['Qbar2_proof_binding']=base.digest(proof)
    result['geometry_coordinates']=('Qbar2','gap','screen')
    return result


def enclosure(cell,face,R,*,bits=96):
    if face!=1:raise ValueError('Second face required')
    I=old.DyadicContext(bits).interval;square=air.square;meet=air.intersect
    try:
        x,y,z,n,N=[I(*p) for p in cell]
        correlation=upstream.details(y)
        x=meet(x,correlation['incoming_first_ray'])
        a=air.stage(x,y,n,F(1,6),F(16,15),F(7,25))
        b=air.stage(y,z,N,F(2,5),F(6,5),F(7,20))
        a['A']=meet(a['A'],I(base.lower.LOWERS[1],F(16,15)))
        b['A']=meet(b['A'],I(base.lower.LOWERS[2],F(6,5)))
        T1=x/(1-square(x)).sqrt();T2=a['T'];T3=b['T'];A2=a['A'];A3=b['A']
        kap=square(n)-1
        K=a['v']*kap*b['D']/(a['c']*a['E']*(a['D']+a['E'])*b['B']*b['E']*square(b['v']))
        KK=meet(K*b['K'],kap*b['B']*b['E']/(a['c']*a['E']*(a['D']+a['E'])*b['D']*square(a['v'])*b['v']))
        KR=meet(K*b['R'],3*a['v']*kap*square(N)*b['E']/(a['c']*a['E']*(a['D']+a['E'])*square(b['B'])*b['D']*b['v']))
        KJ=K*b['J'];C_over_A=a['C']/A2;H=KJ-KK*C_over_A
        Q2=meet(correlation['Qbar2'],A2*(base.upstream.enclosure(x)+I(2,15)*T1+3*a['glass']))
        boxes=[Q2,I(2,15),I(50,200)]
        yc=(A3,A3*T2,T3);y0=3*A3*b['glass'];observed=I(-R,R)
        output=y0+sum((c*v for c,v in zip(yc,boxes)),I(0))
        if output.lower>R or output.upper<-R:return dict(kind='output_strip_impossible',output_interval=(output.lower,output.upper))
        for _ in range(2):
            for j,c in enumerate(yc):
                if c.lower<=0<=c.upper:continue
                other=y0+sum((yc[k]*boxes[k] for k in range(3) if k!=j),I(0))
                boxes[j]=meet(boxes[j],(observed-other)/c)
        wc=(H,KK+KJ*T2,K);proposals={F(0)}
        for w,yc_j in zip(wc,yc):
            if yc_j.midpoint:
                lam=w.midpoint/yc_j.midpoint
                if abs(lam)<=1000000:proposals.add(F(round(16*lam),16))
        best_lower=None;best_upper=None;lower_route=upper_route=None
        for lam in sorted(proposals):
            C=KJ-lam*A3
            expression=((H-lam*A3)*boxes[0]+(KK+C*T2)*boxes[1]
                        +(K-lam*T3)*boxes[2]+3*C*b['glass']+KR)
            lo=expression.lower-abs(lam)*R;hi=expression.upper+abs(lam)*R
            if best_lower is None or lo>best_lower:best_lower,lower_route=lo,('constant_output_dual',lam)
            if best_upper is None or hi<best_upper:best_upper,upper_route=hi,('constant_output_dual',lam)
        rho=H/A3
        eliminated=KK*(1+C_over_A*T2)*boxes[1]+(K-rho*T3)*boxes[2]+3*KK*C_over_A*b['glass']+KR+rho*observed
        if eliminated.lower>best_lower:best_lower,lower_route=eliminated.lower,('exact_Qbar2_elimination',None)
        if eliminated.upper<best_upper:best_upper,upper_route=eliminated.upper,('exact_Qbar2_elimination',None)
        return dict(kind='bounded',partial_lower=best_lower,partial_upper=best_upper,
            bound_route=lower_route,upper_bound_route=upper_route,
            contracted_geometry=tuple((v.lower,v.upper) for v in boxes),geometry_coordinates=('Qbar2','gap','screen'))
    except air.base.Nonphysical as error:return dict(kind='nonphysical',reason=str(error))
