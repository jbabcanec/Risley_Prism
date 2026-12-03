"""First projected-face partial in the native correlated Qbar2 coordinate.

The previously audited first-face coefficients are exact pointwise affine
identities. Substitute Qbar2=A2*A1*Q0+A2*gap*T1+3*A2*glass2, where
Q0=source+6*T0+3*glass1. Then

 W=H*Qbar2+G*gap+factor*screen+C,
 H=fJ32/A2-fK32*C1/(A1*A2),
 G=fK32*(1+C1*T1/A1)+fK3+fJ3*T2,
 C=3*fK32*C1/A1*glass2+3*fJ3*glass3+fKR+fR3.

The same output is Y=A3*Qbar2+A3*T2*gap+T3*screen+3*A3*glass3.
All nuisance coordinates retain their full original ranges. Necessary inverse
ray contractions and Qbar2(u2) only remove combinations no native state can
realize. Ray-dependent output multipliers are exact pointwise identities, not
statistical regression or assumed parameter independence.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'spectral'))
import first_face_output_upper_v7 as old
import upstream_two_prism_position as upstream

ROOT=old.ROOT;rays=old.rays;DyadicContext=old.DyadicContext
square=old.square;intersect=old.intersect;digest=old.digest

def raw_foundations(record,bits=128):
    proof=old.foundations(record,bits)
    correlated=upstream.derive(record)
    if correlated['original_prior']!=proof['original_prior'] or correlated['output_strip_abs_upper']!=proof['output_radius']:
        raise ValueError('Qbar2 proof uses another original prior/output strip')
    proof['source_hashes'].update(correlated['source_hashes'])
    proof['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof['upstream_two_prism_binding']=digest(correlated)
    proof['affine_geometry_coordinate']='Qbar2=A2*(A1*Q0+gap*T1+3*glass2)'
    proof['inverse_two_prism_contracted_before_stage_enclosures']=True
    proof['ray_dependent_Qbar2_elimination']=True
    return proof

def raw_enclosure(cell,radius,bits=96,target=F(1),proposal_lambdas=()):
    I=DyadicContext(bits).interval
    x,u1,u2,u3,n1,n2,n3=[I(*p) for p in cell]
    cube=lambda v:v*v*v
    try:
        second=upstream.details(u2)
        u1=intersect(u1,second['incoming_first_ray'])
        u2=intersect(u2,second['outgoing_second_ray'])
        first=old.upstream.details(u1)
        x=intersect(x,first['incoming_beam_sine'])
        u1=intersect(u1,first['outgoing_first_ray'])
        r1=old.old.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))
        r2=old.old.stage(u1,u2,n2,F(1,6),F(16,15),F(7,25))
        r3=old.old.stage(u2,u3,n3,F(2,5),F(6,5),F(7,20))
        A1,A2,A3=r1['A'],r2['A'],r3['A']
        T1,T2,T3=r1['T'],r2['T'],r3['T']
        offset=6*x/(1-square(x)).sqrt()+3*r1['glass']
        Q2=intersect(second['Qbar2'],A2*(A1*(I(-5,5)+offset)+I(2,15)*T1+3*r2['glass']))
        geometry=[Q2,I(2,15),I(50,200)]
        coefficients=(A3,A3*T2,T3);output_constant=3*A3*r3['glass']
        observed=I(-radius,radius)
        output=output_constant+sum((c*v for c,v in zip(coefficients,geometry)),I(0))
        if output.lower>radius or output.upper<-radius:
            return dict(kind='output_infeasible',output_enclosure=(output.lower,output.upper))
        for _ in range(2):
            for j,c in enumerate(coefficients):
                if c.lower<=0<=c.upper:continue
                other=output_constant+sum((coefficients[k]*geometry[k] for k in range(3) if k!=j),I(0))
                geometry[j]=intersect(geometry[j],(observed-other)/c)
        gap1=intersect(r1['D']-r1['E'],I(n1.lower-1,(square(n1)-1).sqrt().upper))
        F0=r1['v']*gap1/(r1['c']*r1['E'])
        factor=F0/(A2*A3*cube(r3['v']))
        fK32=F0*A2*A3/cube(r1['v'])
        fK3=F0*A3/(A2*cube(r2['v']))
        def JA(r,n):
            direct=r['J']/(r['A']*cube(r['v']))
            reduced=-r['s']*(square(n)-1)*(square(r['q'])/(r['B']*r['E']*r['v']*square(r['D']))
                +r['c']/(r['B']*r['E']*square(r['v'])*(r['D']+r['E'])))
            return intersect(direct,reduced)
        JA2,JA3=JA(r2,n2),JA(r3,n3)
        fJ32=F0*(A3*JA2+JA3)
        fJ3=F0*JA3/A2
        fKR=intersect(fK3*r2['R'],F0*A3*3*square(n2)*r2['E']/(square(r2['B'])*r2['D']*r2['v']))
        fR3=intersect(factor*r3['R'],F0*3*square(n3)*r3['E']/(A2*square(r3['B'])*r3['D']*r3['v']))
        B=fK32*r1['C']/A1
        H=(fJ32-B)/A2
        leading_gap=fK32+B*T1+fK3
        G=leading_gap+fJ3*T2
        constant2=3*B*r2['glass']+fKR+fR3
        proposals={F(0),*(F(v) for v in proposal_lambdas)}
        for w,y in zip((H,G,factor),coefficients):
            if y.midpoint:
                lam=w.midpoint/y.midpoint
                if abs(lam)<=1000000:proposals.add(F(round(16*lam),16))
        best=None;chosen=None;route='constant_Qbar2_output_dual';plain_lower=None
        for lam in sorted(proposals):
            reduced3=fJ3-lam*A3
            expression=((H-lam*A3)*geometry[0]+(leading_gap+reduced3*T2)*geometry[1]
                +(factor-lam*T3)*geometry[2]+constant2+3*reduced3*r3['glass'])
            lower=expression.lower-abs(lam)*radius
            if lam==0:plain_lower=lower
            if best is None or lower>best:best,chosen=lower,lam
        rho=H/A3
        reduced3=fJ3-H
        eliminated=((leading_gap+reduced3*T2)*geometry[1]+(factor-rho*T3)*geometry[2]
            +constant2+3*reduced3*r3['glass']+rho*observed).lower
        if eliminated>best:best,chosen,route=eliminated,None,'ray_dependent_Qbar2_elimination'
        if T3.lower>0 or T3.upper<0:
            rho=factor/T3;reduced3=fJ3-rho*A3
            eliminated=((H-rho*A3)*geometry[0]+(leading_gap+reduced3*T2)*geometry[1]
                +constant2+3*reduced3*r3['glass']+rho*observed).lower
            if eliminated>best:best,chosen,route=eliminated,None,'ray_dependent_screen_elimination'
        return dict(kind='proved_lower' if best>=target else 'unresolved',derivative_lower=best,
            unconditioned_support_lower=plain_lower,dual_lambda=chosen,target=target,bound_route=route,
            geometry_coordinates=('Qbar2','gap','screen'),contracted_geometry=tuple((v.lower,v.upper) for v in geometry))
    except rays.base.Nonphysical as error:
        return dict(kind='nonphysical',reason=str(error))


def foundations(record,face=0,*,bits=96,target=F(1)):
    if face!=0 or F(target)<=0:raise ValueError('Positive first-face lower required')
    proof=raw_foundations(record,bits)
    proof.update(schema='first_Qbar2_partial_lower_foundation.v1',face_index=0,bits=bits,
        auxiliary_domain=rays.domain(bits),output_strip_abs_upper=proof['output_radius'],uniform_partial_lower=F(target))
    return proof


def enclosure(cell,face,R,*,bits=96):
    if face!=0:raise ValueError('First face required')
    result=raw_enclosure(cell,R,bits=bits)
    if result['kind']=='nonphysical':return result
    if result['kind']=='output_infeasible':return dict(kind='output_strip_impossible',output_interval=result['output_enclosure'])
    value=result.pop('derivative_lower');result.pop('kind')
    return dict(kind='bounded',partial_lower=value,**result)
