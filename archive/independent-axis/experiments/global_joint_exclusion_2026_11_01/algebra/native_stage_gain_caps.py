"""Stronger first/second gain bounds from independently proved ray caps.

The amplifying-branch comparison in native_gain_cap increases with incoming
x. At x=X<1 put B=sqrt(n*n-X*X), Q=X-m*B, H=1+m*m-Q*Q.
If Q<=0, no actual amplifying state with x<=X exists. Otherwise

 A(X)=B*(1+m*m)*sqrt(H)/((B+m*X)*(sqrt(H)-m*Q)).

The endpoint is transmitted/forward: 0<Q<=X<1 and
H-m*m*Q*Q=(1+m*m)*(1-Q*Q)>0. For a proposed G>1 let
R=(G-1)*B+m*(G*X-m*B). Then A(X)<G follows from R>0 and
R*R*H-G*G*(B+m*X)**2*m*m*Q*Q>0. All tests are exact outward
polynomial enclosures on a complete rational rectangle partition.

The first X=17/40 encloses sin25; the second X=4/5 comes from the
independent all-time first outgoing direction theorem. No record is used.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib
import native_gain_cap as global_gain
import native_direction_caps as direction
from native_direction_caps import HERE,ROOT,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext

SPECS=((F(17,40),((F(6,5),F(7,4)),(F(0),F(13,40))),F(41,40)),
       (F(4,5),((F(1),F(13,8)),(F(0),F(13,40))),F(16,15)))


def enclosure(cell,X,G,bits):
    I=DyadicContext(bits).interval;B=I(*cell[0]);m=I(*cell[1])
    Q=X-m*B;H=1+m*m-Q*Q
    R=(G-1)*B+m*(G*X-m*B)
    P=R*R*H-G*G*(B+m*X)*(B+m*X)*m*m*Q*Q
    return dict(Q_upper=Q.upper,H_lower=H.lower,R_lower=R.lower,P_lower=P.lower)


def cover(X,domain,G,bits):
    stack=[('',domain)];rows=[]
    while stack:
        if len(rows)>=16383:raise ValueError('Incomplete stage-gain cover')
        path,cell=stack.pop();bound=enclosure(cell,X,G,bits);row=dict(path=path,cell=cell,**bound)
        if bound['Q_upper']<=0:row['kind']='nonamplifying';rows.append(row);continue
        if min(bound[k] for k in ('H_lower','R_lower','P_lower'))>0:
            row['kind']='proved';rows.append(row);continue
        j=max(range(2),key=lambda i:(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=(cell[j][0]+cell[j][1])/2;left,right=list(cell),list(cell)
        left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        row.update(kind='split',dimension=j,midpoint=mid);rows.append(row)
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    return tuple(rows)


def verify_partition(rows,domain):
    domain=tuple(tuple(F(v) for v in pair) for pair in domain);pending={'':domain};counts={'proved':0,'nonamplifying':0}
    area=F(0)
    for row in rows:
        path=row['path']
        if path not in pending:raise ValueError('Lost or repeated stage-gain parent')
        cell=pending.pop(path)
        if tuple(tuple(F(v) for v in pair) for pair in row['cell'])!=cell:raise ValueError('Changed stage-gain cell')
        kind=row['kind']
        if kind in counts:
            if kind=='nonamplifying' and F(row['Q_upper'])>0:raise ValueError('Unproved nonamplifying leaf')
            if kind=='proved' and min(F(row[k]) for k in ('H_lower','R_lower','P_lower'))<=0:raise ValueError('Unproved stage-gain leaf')
            counts[kind]+=1;area+=(cell[0][1]-cell[0][0])*(cell[1][1]-cell[1][0]);continue
        if kind!='split':raise ValueError('Unknown stage-gain operation')
        j=row['dimension'];mid=F(row['midpoint'])
        if type(j) is not int or j not in (0,1) or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid stage-gain split')
        left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        pending[path+'0']=tuple(left);pending[path+'1']=tuple(right)
    if pending or area!=(domain[0][1]-domain[0][0])*(domain[1][1]-domain[1][0]):raise ValueError('Incomplete stage-gain partition')
    return dict(**counts,exact_area=area,complete=True)


def derive(*,bits=128):
    if type(bits) is not int or not 64<=bits<=512:raise ValueError('64..512 dyadic bits required')
    basic=global_gain.derive(bits=bits);ray=direction.derive(bits=bits)
    if basic['original_prior']!=ray['original_prior']:raise ValueError('Prior identity mismatch')
    prior=basic['original_prior'];stages=[]
    for j,(X,domain,G) in enumerate(SPECS):
        actual_cap=ray['first']['incoming_abs'] if j==0 else ray['first']['strict_outgoing_abs_cap']
        if actual_cap>X:raise ValueError('Incoming direction cap does not imply comparison')
        nlo,nhi=prior[9+j];blo,bhi=domain[0]
        if not blo*blo<=nlo*nlo-X*X<=nhi*nhi-X*X<=bhi*bhi:raise ValueError('Native index left stage rectangle')
        rows=cover(X,domain,G,bits);partition=verify_partition(rows,domain)
        proved=[r for r in rows if r['kind']=='proved']
        stages.append(dict(prism=j,incoming_horizontal_abs_comparison=X,
            actual_incoming_cap=actual_cap,comparison_B_definition='sqrt(ng^2-X^2)',
            native_index_interval=prior[9+j],outer_B_and_face_slope_domain=domain,
            gain_strict_upper=G,gain_closed_upper=G,cover_rows=rows,partition=partition,
            visited_nodes=len(rows),smallest_leaf_R_lower=min(r['R_lower'] for r in proved),
            smallest_leaf_P_lower=min(r['P_lower'] for r in proved)))
    hashes=dict(basic['source_hashes']);hashes.update(ray['source_hashes'])
    hashes[str(Path(__file__).relative_to(ROOT))]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return dict(format='native_independent_axis_stage_transfer_gains_v1',model='independent_axis',bits=bits,
        scope='both axes at every time, physical prism order, original native18 prior',
        original_prior=prior,source_hashes=hashes,global_gain_certificate_binding=digest(basic),
        direction_certificate_binding=digest(ray),stages=tuple(stages),
        gain_closed_uppers=(F(41,40),F(16,15),F(6,5)),three_gain_product=F(164,125),
        all_critical_and_zero_face_cases_retained=True,travel_sign_assumption_added=False,
        data_evaluated=False,candidate_read=False,truth_read=False,all18_native_parameters_free=True,
        global_recovery_proved=False)


def verify(certificate):
    try:
        for row in certificate['stages']:verify_partition(row['cover_rows'],row['outer_B_and_face_slope_domain'])
        return digest(derive(bits=certificate['bits']))==digest(certificate)
    except (ValueError,TypeError,KeyError,ArithmeticError):return False


def gain_caps(certificate):
    if not verify(certificate):raise ValueError('Changed stage-gain certificate/source/prior')
    return tuple(F(v) for v in certificate['gain_closed_uppers'])
