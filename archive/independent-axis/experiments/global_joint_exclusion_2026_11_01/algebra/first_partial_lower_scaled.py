"""Recover a native first-face lower from the cancellation-preserving H chart.

The existing exact transport identity is W = F0*H3/(A2*A3*v3^3),
F0=v1*(D1-E1)/(c1*E1). On the original qualified physical domain,
D1-E1>=n1-1, c1*E1<=1, A2<=16/15, A3<=6/5. Thus the positive
factor is >= v1_lower*(n1_lower-1)/((32/25)*v3_upper^3) >=9/64.
Multiplication by this LOWER factor is used only when H3_lower>0.
Old completed hybrid leaves return unchanged, preserving prior evidence.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import first_partial_lower_hybrid as previous
q2=previous.q2;rays=q2.rays;ROOT=q2.ROOT


def foundations(record,face=0,*,bits=96,target=F(1)):
    proof=previous.foundations(record,face,bits=bits,target=target)
    if min(a for a,b in proof['original_prior'][9:12])<F(13,10):raise ValueError('Original index floor changed')
    proof['source_hashes'][str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    proof['scaled_H_lower_route']=dict(identity='partial=F0*H3/(A2*A3*v3^3)',
        F0='v1*(D1-E1)/(c1*E1)',physical_gap_lower='D1-E1>=n1-1',
        first_vertical_lower=F(3,5),normal_cosine_root_product_upper=F(1),
        later_gain_product_upper=F(32,25),global_positive_scale_lower=F(9,64),
        cell_scale_lower='v1_lower*(n1_lower-1)/((32/25)*v3_upper^3)',
        positive_scaled_lower_required=True)
    return proof


def scaled_enclosure(cell,*,bits=96):
    result=rays.enclosure(cell,bits)
    if result['kind']=='nonphysical':return dict(result,scaled_H_route=True)
    H=result['scaled_derivative_lower']
    if H<=0:return dict(kind='no_positive_scaled_lower',scaled_derivative_lower=H)
    I=q2.DyadicContext(bits).interval
    u1=I(*cell[1]);u3=I(*cell[3]);n1=I(*cell[4])
    v1=(1-q2.square(u1)).sqrt();v3=(1-q2.square(u3)).sqrt()
    factor=max(v1.lower,F(3,5))*(n1.lower-1)/(F(32,25)*min(v3.upper,F(1))**3)
    if factor<F(9,64):raise ArithmeticError('Original positive scale floor changed')
    return dict(kind='bounded',partial_lower=factor*H,scaled_derivative_lower=H,
        positive_scale_lower=factor,scaled_H_route=True)


def enclosure(cell,face,R,*,bits=96):
    old=previous.enclosure(cell,face,R,bits=bits)
    if old['kind']!='bounded' or old['partial_lower']>=1:return old
    new=scaled_enclosure(cell,bits=bits)
    if new['kind']=='nonphysical':return new
    if new['kind']=='bounded' and new['partial_lower']>old['partial_lower']:return new
    return old
