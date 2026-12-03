"""Second-face lower support with exact upstream-position elimination.

For the unchanged v1 derivative/output identities, put
 H = K*J3 - K*K3*C2/A2, rho=H/A3.
Subtracting rho*Y from W cancels Qbar1 AND its dependent gap/glass terms:
 W = K*K3*(1+C2*T2/A2)*gap + (K-rho*T3)*screen
     + 3*K*K3*C2/A2*glass3 + K*R3 + rho*Y.
The multiplier is ray dependent; this is an algebraic identity evaluated
over the whole box, not an optimization multiplier chosen independently
of the ray. Intersecting existing bounds preserves the original domain.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import later_partial_lower_v1 as base

old=base.old; air=base.air


def foundations(record,face,*,bits=80,target=F(1)):
    result=base.foundations(record,face,bits=bits,target=target)
    result['source_hashes'][str(Path(__file__).relative_to(base.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['schema']='pointwise_scalar_partial_lower_foundation.v2'
    result['second_face_exact_Qbar1_elimination']=True
    return result


def enclosure(cell,face,R,*,bits=80):
    result=base.enclosure(cell,face,R,bits=bits)
    if face!=1 or result['kind']!='bounded':return result
    I=old.DyadicContext(bits).interval;square=air.square;meet=air.intersect
    try:
        x,y,z,n,N=[I(*p) for p in cell]
        a=air.stage(x,y,n,F(1,6),F(16,15),F(7,25))
        b=air.stage(y,z,N,F(2,5),F(6,5),F(7,20))
        a['A']=meet(a['A'],I(base.lower.LOWERS[1],F(16,15)))
        b['A']=meet(b['A'],I(base.lower.LOWERS[2],F(6,5)))
        kap=square(n)-1
        K=a['v']*kap*b['D']/(a['c']*a['E']*(a['D']+a['E'])*b['B']*b['E']*square(b['v']))
        KK=meet(K*b['K'],kap*b['B']*b['E']/(a['c']*a['E']*(a['D']+a['E'])*b['D']*square(a['v'])*b['v']))
        KR=meet(K*b['R'],3*a['v']*kap*square(N)*b['E']/(a['c']*a['E']*(a['D']+a['E'])*square(b['B'])*b['D']*b['v']))
        C_over_A=a['C']/a['A'];H=K*b['J']-KK*C_over_A;rho=H/b['A']
        boxes=[I(*p) for p in result['contracted_geometry']]
        support=(KK*(1+C_over_A*a['T'])*boxes[1]+(K-rho*b['T'])*boxes[2]
                 +3*KK*C_over_A*b['glass']+KR+rho*I(-R,R)).lower
        if support>result['partial_lower']:
            result=dict(result,partial_lower=support,dual_lambda=None,bound_route='exact_upstream_position_elimination')
        return result
    except air.base.Nonphysical as error:
        return dict(kind='nonphysical',reason=str(error))
