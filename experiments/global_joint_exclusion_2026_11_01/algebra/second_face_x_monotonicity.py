"""Recorded exact air-chart cover for actual-X second-face monotonicity.

This is conditional on the source-bound root/direction margins inherited by
the order box between two comparable compatible X observations. It is not a
global native monotonicity claim. Every pending region is retained; a result
is a derivative proof only when all leaves are closed and replayed.
"""
from fractions import Fraction as F
from pathlib import Path
from math import prod
import hashlib,time
import comparison_direction_caps as comparison
import native_stage_gain_caps as stages
import second_face_air_probe as kernel
from native_direction_caps import HERE,ROOT,plain,digest
from risley_lattice.validated_arithmetic import DyadicContext


def foundations(record,bits):
    if type(bits) is not int or not 64<=bits<=256:raise ValueError('64..256 exact dyadic bits required')
    proof=comparison.derive(record,bits=128);gain=stages.derive(bits=128);prior=proof['original_prior']
    if prior!=gain['original_prior']:raise ValueError('Original-prior identity changed')
    I=DyadicContext(128).interval;sn,cs=DyadicContext(128).sincos_turns(F(25,360))
    source=max(abs(v) for pair in prior[16:18] for v in pair)
    glass=(sn/(I(prior[9][0]**2)-sn*sn).sqrt()).upper
    Q=F(41,40)*(source+6*(sn/cs).upper+3*glass)
    if not Q<F(181,20):raise ValueError('Upstream source argument does not fit rounded cap')
    domain=((F(0),F(4,5)),(F(-24,25),F(24,25)),(F(-15,16),F(15,16)),prior[10],prior[11])
    hashes=dict(proof['source_hashes']);hashes.update(gain['source_hashes'])
    for path in (Path(__file__),Path(kernel.__file__)):
        hashes[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(format='actual_X_second_face_air_cover_v1',model='independent_axis',bits=bits,
        record_binding=digest(record),comparison_margin_binding=digest(proof),stage_gain_binding=digest(gain),
        original_prior=prior,source_hashes=hashes,air_chart_domain=domain,
        upstream_source_argument_abs_upper=Q,rounded_source_argument_abs_upper=F(181,20),
        root_floors=(F(1,6),F(2,5)),outgoing_abs_caps=(F(4,5),F(24,25),F(15,16)),
        variables=('first_outgoing_horizontal','second_outgoing_horizontal','third_outgoing_horizontal','ng2','ng3'),
        normalized_derivative='H3=(dY/dx3)*v3^3 along a second-face perturbation',
        only_comparable_actual_X_endpoints_and_their_order_boxes=True,
        unrestricted_native_monotonicity_proved=False,earlier_first_face_partial_proved=False,
        temporal_order_disjunction_proved=False,global_recovery_proved=False,
        candidate_read=False,truth_read=False)
    result['proof_binding']=digest(result)
    return result


def decode_cell(value):return tuple(tuple(F(v) for v in pair) for pair in value)


def audit(report,*,arithmetic=True):
    domain=decode_cell(report['air_chart_domain']);pending={'':domain};positive=nonphysical=0;closed=F(0);smallest=None
    for row in report['rows']:
        path=row['path']
        if path not in pending:raise ValueError('Missing or repeated second-face parent')
        cell=pending.pop(path)
        if decode_cell(row['cell'])!=cell:raise ValueError('Changed second-face parent box')
        kind=row['kind']
        if kind=='split':
            j=row['dimension'];mid=F(row['midpoint'])
            if type(j) is not int or not 0<=j<5 or not cell[j][0]<mid<cell[j][1]:raise ValueError('Invalid second-face split')
            left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
            pending[path+'0']=tuple(left);pending[path+'1']=tuple(right);continue
        if kind not in ('positive_derivative','nonphysical'):raise ValueError('Unknown second-face leaf')
        if arithmetic:
            bound=kernel.enclosure(cell,report['bits'])
            if kind=='nonphysical' and bound is not None:raise ValueError('Changed physical rejection')
            if kind=='positive_derivative' and (bound is None or bound<=0 or bound!=F(row['lower'])):raise ValueError('Second-face derivative arithmetic did not replay')
        if kind=='positive_derivative':
            lower=F(row['lower'])
            if lower<=0:raise ValueError('Nonpositive derivative leaf')
            positive+=1;smallest=lower if smallest is None else min(smallest,lower)
        else:nonphysical+=1
        closed+=prod(b-a for a,b in cell)
    reported={row['path']:decode_cell(row['cell']) for row in report['pending']}
    if len(reported)!=len(report['pending']) or pending!=reported:raise ValueError('Pending second-face region dropped or changed')
    total=prod(b-a for a,b in domain)
    if closed+sum((prod(b-a for a,b in c) for c in pending.values()),F(0))!=total:raise ValueError('Second-face exact volume mismatch')
    expected=dict(visited_nodes=len(report['rows']),positive_leaves=positive,nonphysical_leaves=nonphysical,
        pending_count=len(pending),complete=not pending,closed_auxiliary_fraction=closed/total,
        smallest_positive_lower=smallest)
    for key,value in expected.items():
        saved=report[key]
        if key in ('closed_auxiliary_fraction','smallest_positive_lower') and saved is not None:saved=F(saved)
        if saved!=value:raise ValueError('Second-face cover counter changed: '+key)
    return pending,expected


def build(record,*,bits=80,max_nodes=65535,seconds=55,resume=None):
    base=foundations(record,bits);domain=base['air_chart_domain']
    if resume is None:rows=[];stack=[('',domain)]
    else:
        for key,value in base.items():
            if digest(resume[key])!=digest(value):raise ValueError('Second-face checkpoint source/data changed')
        audit(resume,arithmetic=False)
        rows=list(resume['rows']);stack=[(r['path'],decode_cell(r['cell'])) for r in resume['pending']]
    started=time.perf_counter();added=0
    while stack and added<max_nodes and time.perf_counter()-started<seconds:
        path,cell=stack.pop();value=kernel.enclosure(cell,bits);added+=1
        row=dict(path=path,cell=cell)
        if value is None:row['kind']='nonphysical';rows.append(row);continue
        if value>0:row.update(kind='positive_derivative',lower=value);rows.append(row);continue
        j=max(range(5),key=lambda i:(2,2,2,1,1)[i]*(cell[i][1]-cell[i][0])/(domain[i][1]-domain[i][0]))
        mid=sum(cell[j])/2;left,right=list(cell),list(cell);left[j]=(cell[j][0],mid);right[j]=(mid,cell[j][1])
        row.update(kind='split',dimension=j,midpoint=mid);rows.append(row)
        stack.extend(((path+'1',tuple(right)),(path+'0',tuple(left))))
    leaves=[r for r in rows if r['kind']!='split'];positive=[r for r in leaves if r['kind']=='positive_derivative']
    closed=sum((prod(b-a for a,b in decode_cell(r['cell'])) for r in leaves),F(0));total=prod(b-a for a,b in domain)
    result=dict(base,rows=rows,pending=[dict(path=path,cell=cell) for path,cell in stack],
        visited_nodes=len(rows),positive_leaves=len(positive),nonphysical_leaves=len(leaves)-len(positive),
        pending_count=len(stack),complete=not stack,closed_auxiliary_fraction=closed/total,
        smallest_positive_lower=min((F(r['lower']) for r in positive),default=None),
        status='COMPLETE_DERIVATIVE_COVER' if not stack else 'PARTIAL_DERIVATIVE_COVER',
        new_nodes=added,last_build_seconds=time.perf_counter()-started,
        arithmetic_replayed=False,second_face_positive_on_actual_X_order_boxes=False)
    audit(result,arithmetic=False)
    return result


def verify(record,report):
    try:
        base=foundations(record,report['bits'])
        if any(digest(report[k])!=digest(v) for k,v in base.items()):return False
        audit(report,arithmetic=True)
        if report['status']!=('COMPLETE_DERIVATIVE_COVER' if report['complete'] else 'PARTIAL_DERIVATIVE_COVER'):return False
        return True
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
