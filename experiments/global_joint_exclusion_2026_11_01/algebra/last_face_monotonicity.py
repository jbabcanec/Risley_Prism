"""Global positivity of the third projected-face output partial.

Fix the other hardware and the first two faces. Let x be the incoming unit
horizontal ray, B=sqrt(n²-x²), s=sin(phi), c=sqrt(1-s²),
q=c*x+s*B, D=c*B-s*x, E=sqrt(1-q²), u=c*q-s*E, v=s*q+c*E.
For T=u/v, T_phi=(D/E-1)/v²>0 on the strict transmitted branch.
The derivative of Y=A*(P2+3*x/B)+d*T is

 Y_phi/T_phi = d-C*(P2+3*x/B),
 C=B*(s*D+q*E*v)/D².

Write P2=Q+gap*x/sqrt(1-x²). The source-bound stage gain/direction
theorems give |Q|<67/2. Thus a sufficient upper bound for the subtracted
term is (67/2)|C|+15*max(C*x/sqrt(1-x²),0)+3*C*x/B.
A complete exact3D interval cover proves this upper is<50<=d. Reflection
allows x>=0; C and x both reverse signs, so the expression is invariant.

This proves the LAST face partial only. Earlier-face partials and their
complete temporal-order inference are not asserted by this certificate.
Critical closure comparisons follow by continuity, not by a finite
derivative claim at E=0. Positive forwardness remains a model premise.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib
import native_stage_gain_caps as gains
import native_direction_caps as direction
from native_direction_caps import HERE,ROOT,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext


def square(value):
    a,b=value.lower,value.upper
    return value.context.interval(0 if a<=0<=b else min(a*a,b*b),max(a*a,b*b))


def enclosure(cell,bits):
    I=DyadicContext(bits).interval;x,s,n=[I(*pair) for pair in cell]
    c=(1-square(s)).sqrt();B=(square(n)-square(x)).sqrt();rawq=x*c+s*B
    if rawq.lower>1 or rawq.upper<-1:return dict(kind='nonphysical',reason='normal_transmission',q_interval=(rawq.lower,rawq.upper))
    q=I(max(F(-1),rawq.lower),min(F(1),rawq.upper))
    E=(1-square(q)).sqrt();D=(square(n)-square(q)).sqrt();rawv=s*q+c*E
    if rawv.upper<=0:return dict(kind='nonphysical',reason='positive_forwardness',v_interval=(rawv.lower,rawv.upper))
    v=I(max(F(0),rawv.lower),min(F(1),rawv.upper))
    C=B*(s*D+q*E*v)/square(D);cx=C*x;vin=(1-square(x)).sqrt()
    upper=F(67,2)*max(abs(C.lower),abs(C.upper))+15*max(F(0),(cx/vin).upper)+3*(cx/B).upper
    return dict(kind='bounded',subtracted_term_upper=upper,C_interval=(C.lower,C.upper))


def cover(domain,bits):
    stack=[('',domain)];rows=[]
    while stack:
        if len(rows)>=8191:raise ValueError('Incomplete last-face derivative cover')
        path,cell=stack.pop();bound=enclosure(cell,bits);row=dict(path=path,cell=cell,**bound)
        if bound['kind']=='nonphysical' or bound['subtracted_term_upper']<50:
            if bound['kind']=='bounded':row['kind']='positive_derivative'
            rows.append(row);continue
        j=max(range(3),key=lambda i:(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
        left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        row.update(kind='split',dimension=j,midpoint=mid);rows.append(row)
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return tuple(rows)


def verify_partition(rows,domain):
    domain=tuple(tuple(F(v) for v in p) for p in domain);pending={'':domain};counts={'positive_derivative':0,'nonphysical':0};volume=F(0)
    for row in rows:
        path=row['path']
        if path not in pending:raise ValueError('Missing or duplicate derivative parent')
        cell=pending.pop(path)
        if tuple(tuple(F(v) for v in p) for p in row['cell'])!=cell:raise ValueError('Changed derivative parent')
        kind=row['kind']
        if kind in counts:
            if kind=='positive_derivative' and F(row['subtracted_term_upper'])>=50:raise ValueError('Derivative leaf does not close')
            counts[kind]+=1;volume+=prod(b-a for a,b in cell);continue
        if kind!='split':raise ValueError('Unknown derivative cover operation')
        j=row['dimension'];mid=F(row['midpoint'])
        if type(j) is not int or not 0<=j<3 or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid derivative split')
        left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
    if pending or volume!=prod(b-a for a,b in domain):raise ValueError('Incomplete derivative partition')
    return dict(**counts,exact_volume=volume,complete=True)


def derive(*,bits=128):
    if type(bits) is not int or not 64<=bits<=512:raise ValueError('64..512 dyadic bits required')
    foundation=gains.derive(bits=bits);ray=direction.derive(bits=bits);prior=foundation['original_prior']
    if prior[12][0]!=50 or prior[13][1]!=15:raise ValueError('Original geometry bound changed')
    ctx=DyadicContext(bits);I=ctx.interval;sn,cs=ctx.sincos_turns(F(25,360))
    source=max(abs(x) for pair in prior[16:18] for x in pair)
    g1=(sn/(I(prior[9][0]**2)-sn*sn).sqrt()).upper
    P1=foundation['gain_closed_uppers'][0]*(source+6*(sn/cs).upper+3*g1)+15*F(4,3)
    g2=(I(F(4,5))/I(prior[10][0]**2-F(16,25)).sqrt()).upper
    Q=foundation['gain_closed_uppers'][1]*(P1+3*g2)
    if not Q<F(67,2):raise ValueError('Upstream source decomposition bound failed')
    cap=ray['second']['strict_outgoing_abs_cap'];S=ctx.sincos_turns(F(18,360))[0].upper
    domain=((F(0),cap),(-S,S),prior[11]);rows=cover(domain,bits);partition=verify_partition(rows,domain)
    upper=max(r['subtracted_term_upper'] for r in rows if r['kind']=='positive_derivative')
    hashes=dict(foundation['source_hashes']);hashes.update(ray['source_hashes'])
    hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(format='global_native_third_face_monotonicity_v1',model='independent_axis',bits=bits,
        original_prior=prior,source_hashes=hashes,stage_gain_binding=digest(foundation),direction_binding=digest(ray),
        first_position_abs_upper=P1,second_incoming_glass_slope_abs=g2,
        upstream_Q_abs_upper=Q,rounded_upstream_Q_abs_upper=F(67,2),exact_upstream_Q_gap=F(67,2)-Q,
        reflected_parameter_domain=domain,cover_rows=rows,partition=partition,visited_nodes=len(rows),
        maximum_subtracted_term_upper=upper,uniform_scaled_derivative_lower=50-upper,
        derivative_identity='dY/dphi3 = ((D/E-1)/v^2)*(d-C*(P2+3*x/B))',
        physical_quantity_definitions='x=incoming horizontal; B=sqrt(n^2-x^2); q=c*x+s*B; D=sqrt(n^2-q^2); E=sqrt(1-q^2); v=s*q+c*E',
        strictly_positive_partials=('third_face_angle','third_projected_face_sine'),
        earlier_face_partials_proved=False,temporal_order_disjunction_proved=False,
        strict_transmission_derivative=True,critical_closure_handled_only_by_continuity=True,
        all18_native_parameters_free=True,data_evaluated=False,candidate_read=False,truth_read=False,
        global_recovery_proved=False)


def verify(certificate):
    try:
        verify_partition(certificate['cover_rows'],certificate['reflected_parameter_domain'])
        return digest(derive(bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
