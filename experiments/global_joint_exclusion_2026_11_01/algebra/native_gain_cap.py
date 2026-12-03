"""Exact global A<6/5 transfer-gain bound on the original native prior.

Normalized optics: q is the glass tangential ray at the tilted exit,
D=sqrt(n*n-q*q), E=sqrt(1-q*q), c=cos(phi), s=sin(phi).
The transfer gain is A=E*(c*D+s*q)/(D*(c*E+s*q)). For s*q>=0,
0<=A<=1. A physical E=0 endpoint also gives A=0, not an omitted branch.

For s*q<0 reflect q>=0,s<=0 and let m=abs(tan(phi)). Then
A=(1-m*q/D)/(1-m*q/E). Both denominators are positive. A increases q:
b=q/E>=a=q/D, b'=1/E**3>=a'=n*n/D**3, so the logarithmic derivative
m*(b'/(1-m*b)-a'/(1-m*a)) is nonnegative. Also
x=(q+m*D)/sqrt(1+m*m) increases q on this prior. Thus the algebraic
incoming limit x=1 bounds every actual input |x|<1.

At that limit put B=sqrt(n*n-1), h=2*B+m*(1-B*B). Then
q=(1-m*B)/sqrt(1+m*m), D=(B+m)/sqrt(1+m*m),
E=sqrt(m*h)/sqrt(1+m*m). The limit is transmitted and forward for m>0;
E**2-m*m*q*q=m*B*(2-m*B)>0. The m=0 case has A=1 separately.

Rationalization removes the small-root difference entirely:
A=[h+sqrt(m*h)*(1-m*B)]/[(B+m)*(2-m*B)], because
h-m*(1-m*B)**2=B*(1+m*m)*(2-m*B)>0.
For G=6/5, certify R=G*(B+m)*(2-m*B)-h>0 and
P=R*R-m*h*(1-m*B)**2>0. A complete adaptive rational rectangle cover
certifies these polynomial inequalities; no numerical optimization is used.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
from native_direction_caps import ROOT,HERE,plain,digest
from risley_lattice.exact_prior import export_prior
from risley_lattice.validated_arithmetic import DyadicContext

G=F(6,5)
DOMAIN=((F(83,100),F(3,2)),(F(0),F(13,40)))


def sources():
    paths=(Path(__file__),HERE/'native_direction_caps.py',ROOT/'risley_lattice/exact_prior.py',
        ROOT/'risley_lattice/validated_arithmetic.py',ROOT/'risley_lattice/fmodel.py',
        ROOT/'paper/RAY_TRANSFER_ELIMINATION.md',ROOT/'paper/OPTICAL_SHARED_CUT_2026_09_27.md')
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def polynomial_enclosure(cell,bits):
    I=DyadicContext(bits).interval;B=I(*cell[0]);m=I(*cell[1])
    h=2*B+m*(1-B*B)
    R=G*(B+m)*(2-m*B)-h
    P=R*R-m*h*(1-m*B)*(1-m*B)
    return dict(h_lower=h.lower,R_lower=R.lower,P_lower=P.lower)


def cover(*,bits=128,max_nodes=4095):
    stack=[('',DOMAIN)];rows=[]
    while stack:
        if len(rows)>=max_nodes:raise ValueError('Incomplete gain cover: node budget exhausted')
        path,cell=stack.pop();bound=polynomial_enclosure(cell,bits)
        row=dict(path=path,cell=cell,**bound)
        if min(bound.values())>0:
            row['kind']='proved';rows.append(row);continue
        dimension=max(range(2),key=lambda j:(cell[j][1]-cell[j][0])/(DOMAIN[j][1]-DOMAIN[j][0]))
        lo,hi=cell[dimension];mid=(lo+hi)/2
        left,right=list(cell),list(cell);left[dimension]=(lo,mid);right[dimension]=(mid,hi)
        row.update(kind='split',dimension=dimension,midpoint=mid);rows.append(row)
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return tuple(rows)


def verify_partition(rows):
    pending={'':DOMAIN};leaves=0;area=F(0)
    for row in rows:
        path=row['path']
        if path not in pending:raise ValueError('Missing or repeated gain parent')
        cell=pending.pop(path)
        actual=tuple(tuple(F(v) for v in pair) for pair in row['cell'])
        if actual!=cell:raise ValueError('Gain partition changed its parent cell')
        if row['kind']=='proved':
            if min(F(row[k]) for k in ('h_lower','R_lower','P_lower'))<=0:raise ValueError('Unproved gain leaf')
            leaves+=1;area+=(cell[0][1]-cell[0][0])*(cell[1][1]-cell[1][0]);continue
        if row['kind']!='split':raise ValueError('Unknown gain partition operation')
        j=row['dimension'];mid=F(row['midpoint'])
        if type(j) is not int or j not in (0,1) or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid gain split')
        left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
    if pending:raise ValueError('Incomplete gain partition')
    expected=(DOMAIN[0][1]-DOMAIN[0][0])*(DOMAIN[1][1]-DOMAIN[1][0])
    if area!=expected:raise ValueError('Gain rectangle area changed')
    return dict(leaves=leaves,exact_area=area,complete=True)


def derive(*,bits=128):
    if type(bits) is not int or not 64<=bits<=512:raise ValueError('64..512 exact dyadic bits required')
    prior=tuple(tuple(F(*v) for v in row['native_interval']) for row in export_prior()['coordinates'])
    if prior[3:6]!=((-F(18),F(18)),)*3:raise ValueError('Original native wedge prior changed')
    blo,bhi=DOMAIN[0];mlo,mhi=DOMAIN[1]
    for nlo,nhi in prior[9:12]:
        if not 1<nlo<=nhi or not blo*blo<=nlo*nlo-1<=nhi*nhi-1<=bhi*bhi:
            raise ValueError('Glass contrast outside proved outer rectangle')
    ctx=DyadicContext(bits);s,c=ctx.sincos_turns(F(18,360));slope=(s/c).upper
    if not 0<slope<mhi or not mhi<blo or not mhi*bhi<1:raise ValueError('Face/comparison monotonicity hypotheses failed')
    h_lower=2*blo+mhi*(1-bhi*bhi)
    denominator_lower=blo*(2-mhi*bhi)
    if min(h_lower,denominator_lower)<=0:raise ValueError('Rationalized endpoint branch failed')
    rows=cover(bits=bits);partition=verify_partition(rows);leaves=[r for r in rows if r['kind']=='proved']
    return dict(format='native_independent_axis_global_transfer_gain_v1',model='independent_axis',
        scope='all prisms, both independent axes, every time, original native18 prior',bits=bits,
        original_prior=prior,source_hashes=sources(),gain_strict_upper=G,gain_closed_upper=G,
        outer_contrast_and_face_slope_domain=DOMAIN,native_abs_face_slope_upper=slope,
        global_h_lower=h_lower,global_rational_denominator_lower=denominator_lower,
        q_comparison_derivative_numerator_lower=1-mhi/blo,
        branch_split='s*q>=0 gives A<=1; s*q<0 uses the rationalized x->1 comparison; E=0 gives A=0',
        algebraic_incoming_boundary_is_not_a_physical_witness=True,
        rationalized_gain='(h+sqrt(m*h)*(1-m*B))/((B+m)*(2-m*B))',
        polynomial_conditions='h>0,R>0,R^2-m*h*(1-m*B)^2>0; R=(6/5)*(B+m)*(2-m*B)-h',
        cover_rows=rows,partition=partition,visited_nodes=len(rows),proved_leaves=len(leaves),
        smallest_leaf_R_lower=min(r['R_lower'] for r in leaves),
        smallest_leaf_P_lower=min(r['P_lower'] for r in leaves),
        all_critical_and_zero_face_cases_retained=True,travel_sign_assumption_added=False,
        data_evaluated=False,candidate_read=False,truth_read=False,all18_native_parameters_free=True,
        global_recovery_proved=False)


def verify(certificate):
    try:
        verify_partition(certificate['cover_rows'])
        return digest(derive(bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def gain_cap(certificate):
    if not verify(certificate):raise ValueError('Changed gain source/prior/certificate')
    return F(certificate['gain_closed_upper'])
