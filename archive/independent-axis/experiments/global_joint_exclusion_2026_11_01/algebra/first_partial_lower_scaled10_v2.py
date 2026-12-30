"""Retain H cancellation while also enclosing its positive scale pointwise."""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import first_partial_lower_scaled10 as previous
scaled=previous.previous;q2=scaled.q2;rays=q2.rays


def foundations(record,face=0,*,bits=96,target=F(10)):
    proof=previous.foundations(record,face,bits=bits,target=target)
    proof['source_hashes'][str(Path(__file__).relative_to(scaled.ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof['pointwise_positive_scale_lower_route']=dict(
        identity='W=H3*v1*(D1-E1)/(c1*E1*A2*A3*v3^3)',
        factor_reenclosed_from_same_native_ray_box=True,
        scaled_H_positive_before_multiplication=True,old_global_factor_floor_retained=True)
    return proof


def positive_scale(cell,*,bits=96):
    I=q2.DyadicContext(bits).interval
    x,u1,u2,u3,n1,n2,n3=[I(*p) for p in cell]
    r1=q2.old.old.stage(x,u1,n1,F(3,10),F(41,40),F(3,5))
    r2=q2.old.old.stage(u1,u2,n2,F(1,6),F(16,15),F(7,25))
    r3=q2.old.old.stage(u2,u3,n3,F(2,5),F(6,5),F(7,20))
    gap=q2.intersect(r1['D']-r1['E'],I(n1.lower-1,(q2.square(n1)-1).sqrt().upper))
    v=r3['v']
    return r1['v']*gap/(r1['c']*r1['E']*r2['A']*r3['A']*v*v*v)


def enclosure(cell,face,R,*,bits=96):
    old=previous.enclosure(cell,face,R,bits=bits)
    if old['kind']!='bounded' or old['partial_lower']>=10:return old
    H=scaled.scaled_enclosure(cell,bits=bits)
    if H['kind']!='bounded':return old
    try:
        factor=positive_scale(cell,bits=bits)
        lower=max(H['positive_scale_lower'],factor.lower)
        value=lower*H['scaled_derivative_lower']
        if value>old['partial_lower']:
            return dict(kind='bounded',partial_lower=value,scaled_derivative_lower=H['scaled_derivative_lower'],
                positive_scale_lower=lower,pointwise_scale_lower=factor.lower,scaled_H_route=True,pointwise_scale_route=True)
        return old
    except rays.base.Nonphysical as error:return dict(kind='nonphysical',reason=str(error),pointwise_scale_route=True)
