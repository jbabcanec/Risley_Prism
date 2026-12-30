"""Generic exact order-hull consequences for the conditional 15-degree theorem.

Input rectangles are caller-owned bound premises on ONE common candidate set.
Replay validates their rational consequences, NOT their optical provenance.
No optical source, rotor evaluator or observation generator is imported.
"""
from fractions import Fraction as F

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish

LOWER = F(1,3125)
SCHEMA = 'fifteen_degree_order_hull_v17'


def _interval(value, lower=None, upper=None):
    if type(value) not in (tuple,list) or len(value)!=2:
        raise ValueError('exact interval pair required')
    lo,hi=map(_q,value)
    if lo>hi or (lower is not None and lo<lower) or (upper is not None and hi>upper):
        raise ValueError('invalid interval')
    return lo,hi


def _rows(row_keys):
    keys=tuple(row_keys)
    if not keys or any(type(k) is not str or not k for k in keys) or len(set(keys))!=len(keys):
        raise ValueError('distinct nonempty generic row names required')
    return keys


def _index(value,n):
    if type(value) is not int or not 0<=value<n:
        raise ValueError('exact in-range row index required')
    return value


def _cap(value):
    if type(value) is not int or value<0:
        raise ValueError('nonnegative exact integer budget required')
    return value


def _triples(values,n):
    return tuple(tuple(_index(i,n) for i in entry) if type(entry) in (tuple,list)
                 and len(entry)==3 else _bad('membership triples required') for entry in values)


def _bad(message):
    raise ValueError(message)


def _pairs(values,n):
    return tuple(tuple(_index(i,n) for i in entry) if type(entry) in (tuple,list)
                 and len(entry)==2 else _bad('directed order pairs required') for entry in values)


def _boxes(values,n,low,high):
    if len(values)!=n:
        raise ValueError('one feature box per row required')
    result=[]
    for row in values:
        if row is None:
            result.append(None)
        elif type(row) in (tuple,list) and len(row)==3:
            result.append(tuple(None if x is None else _interval(x,low,high) for x in row))
        else:
            raise ValueError('three coordinates or missing row required')
    return tuple(result)


def _output_bounds(values,n):
    if len(values)!=n:
        raise ValueError('one model-output interval or missing bound per row required')
    return tuple(None if v is None else _interval(v) for v in values)


def _base(context):
    return dict(schema=SCHEMA,context=context,context_sha256=_digest(context),
        premise_scope='one data-compatible subset, same axis and physical candidate',
        caller_bound_provenance_verified=False,optical_source_binding_verified=False,
        optical_realizability_proved=False,full18_recovery_proved=False)


def _derive(context,gap,product_gap):
    """The two gap callbacks are exact consequences of the declared rectangles."""
    n=len(context['row_keys']);cap=context['max_witnesses']
    memberships=context['memberships'];edges=context['edges']
    model=context['model_output_bounds'];dlo=context['distance_bounds'][0]
    threshold=dlo/14-F(17501,25984)
    anchors=tuple(i for i,v in enumerate(model) if v is not None and max(abs(v[0]),abs(v[1]))<=threshold)
    out=_base(context)
    out.update(anchor_rows=anchors,distance_band=threshold,lower_response=LOWER)
    if len(memberships)+len(edges)>cap:
        return _finish(dict(out,status='unresolved',reason='witness_limit',
            member_rows=(),membership_witnesses=(),edge_witnesses=(),
            missing_memberships=memberships,missing_edges=edges,costs=None,
            all_requested_witnesses_verified=False))
    members=set(anchors);member_proofs=[];missing_memberships=[]
    for query,lo,hi in memberships:
        left=gap(lo,query);right=gap(query,hi)
        # Only actual output-certified anchors authorize a containing rectangle.
        if lo not in anchors or hi not in anchors or left is None or right is None:
            missing_memberships.append((query,lo,hi));continue
        if min(left)<0 or min(right)<0:
            missing_memberships.append((query,lo,hi));continue
        members.add(query)
        member_proofs.append(dict(query=query,lower_anchor=lo,upper_anchor=hi,
                                 lower_gaps=left,upper_gaps=right))
    costs=[[None]*n for _ in range(n)]
    for i in range(n):costs[i][i]=F(0)
    edge_proofs=[];missing_edges=[]
    for lo,hi in edges:
        delta=gap(lo,hi)
        if lo not in members or hi not in members or delta is None or min(delta)<0:
            missing_edges.append((lo,hi));continue
        cost=-LOWER*dlo*sum(delta,F(0))
        old=costs[lo][hi]
        costs[lo][hi]=cost if old is None else min(old,cost)
        coeff=product_gap(lo,hi)
        edge_proofs.append(dict(lower_row=lo,upper_row=hi,feature_gap_lower=delta,
                               cost_upper=cost,product_coefficients=coeff))
    complete=not missing_memberships and not missing_edges
    return _finish(dict(out,status='necessary_costs' if complete else 'unresolved',
        reason=None if complete else 'missing_complete_order_witness',
        member_rows=tuple(sorted(members)),membership_witnesses=tuple(member_proofs),
        edge_witnesses=tuple(edge_proofs),missing_memberships=tuple(missing_memberships),
        missing_edges=tuple(missing_edges),costs=tuple(map(tuple,costs)),
        all_requested_witnesses_verified=complete))


def interval_order_hull(row_keys,feature_boxes,model_output_bounds,distance_bounds,
                        memberships=(),edges=(),*,max_witnesses=100000,context_tag=''):
    """Derive conditional costs from complete interval order witnesses.

    memberships are (query, lower ACTUAL anchor, upper ACTUAL anchor).
    edges are (lower row, upper row), producing F_lower-F_upper<=cost.
    Missing bounds/orders yield unresolved with only proved partial costs.
    The feature intervals must enclose three effective-sine coordinates.
    Physical native-angle/branch/source/frame premises are external.
    """
    keys=_rows(row_keys);n=len(keys)
    boxes=_boxes(feature_boxes,n,-F(13,50),F(13,50))
    model=_output_bounds(model_output_bounds,n)
    dist=_interval(distance_bounds,F(50),F(200))
    if type(context_tag) is not str:raise ValueError('string context tag required')
    context=dict(kind='interval',row_keys=keys,feature_boxes=boxes,
        model_output_bounds=model,distance_bounds=dist,memberships=_triples(memberships,n),
        edges=_pairs(edges,n),max_witnesses=_cap(max_witnesses),context_tag=context_tag)
    def gap(lo,hi):
        if lo==hi:return (F(0),)*3
        if boxes[lo] is None or boxes[hi] is None:return None
        if any(a is None or b is None for a,b in zip(boxes[lo],boxes[hi])):return None
        return tuple(b[0]-a[1] for a,b in zip(boxes[lo],boxes[hi]))
    return _derive(context,gap,lambda lo,hi:None)


def factored_order_hull(row_keys,amplitude_bounds,oriented_rotor_boxes,
                       model_output_bounds,distance_bounds,memberships=(),edges=(),
                       *,max_witnesses=100000,context_tag=''):
    """Shared nonnegative a_j and oriented factors v_kj: s_kj=a_j*v_kj.

    In a physical sign branch a_j=abs(A_j), v_kj=sign(A_j)*u_kj.
    No branch may be omitted by an external full-prior application. The
    normalized rotor enclosures and native sign branch require source proof.
    Product coefficients retain q_j=d*a_j instead of independent d/a hulls.
    """
    keys=_rows(row_keys);n=len(keys)
    if type(amplitude_bounds) not in (tuple,list) or len(amplitude_bounds)!=3:
        raise ValueError('three shared nonnegative amplitude bounds required')
    amp=tuple(_interval(v,F(0),F(13,50)) for v in amplitude_bounds)
    rotor=_boxes(oriented_rotor_boxes,n,F(-1),F(1))
    model=_output_bounds(model_output_bounds,n);dist=_interval(distance_bounds,F(50),F(200))
    if type(context_tag) is not str:raise ValueError('string context tag required')
    context=dict(kind='factored',row_keys=keys,amplitude_bounds=amp,oriented_rotor_boxes=rotor,
        model_output_bounds=model,distance_bounds=dist,memberships=_triples(memberships,n),
        edges=_pairs(edges,n),max_witnesses=_cap(max_witnesses),context_tag=context_tag)
    def rotor_gap(lo,hi):
        result=[]
        for j in range(3):
            if lo==hi or amp[j][1]==0:result.append(F(0));continue
            if rotor[lo] is None or rotor[hi] is None or rotor[lo][j] is None or rotor[hi][j] is None:return None
            value=rotor[hi][j][0]-rotor[lo][j][1]
            if value<0:return None
            result.append(value)
        return tuple(result)
    def gap(lo,hi):
        delta=rotor_gap(lo,hi)
        return None if delta is None else tuple(a[0]*v for a,v in zip(amp,delta))
    def product_gap(lo,hi):
        delta=rotor_gap(lo,hi)
        return None if delta is None else tuple(LOWER*v for v in delta)
    return _derive(context,gap,product_gap)


def contrast_product_certificate(row_keys,amplitude_bounds,oriented_rotor_boxes,
        model_output_bounds,distance_bounds,memberships,edges,multipliers,target_weights,
        *,max_witnesses=100000,context_tag=''):
    """Verify a nonnegative dual giving sum w_j*d*a_j <= contrast_upper.

    A positive proved amplitude floor can then bound distance. Merely nonzero
    amplitudes with zero lower endpoints cannot. No LP proposer is trusted.
    """
    hull=factored_order_hull(row_keys,amplitude_bounds,oriented_rotor_boxes,
        model_output_bounds,distance_bounds,memberships,edges,
        max_witnesses=max_witnesses,context_tag=context_tag)
    lam=tuple(map(_q,multipliers));weights=tuple(map(_q,target_weights))
    if len(lam)!=len(hull['context']['edges']) or len(weights)!=3 or min(lam,default=F(0))<0 or min(weights)<0:
        raise ValueError('aligned nonnegative exact multipliers and three weights required')
    ctx=dict(hull_context=hull['context'],multipliers=lam,target_weights=weights)
    out=_base(ctx);out['schema']=SCHEMA+'.product_contrast'
    out.update(hull_certificate=hull,weighted_product_upper=None,distance_upper=None,
               excluded_necessary_relaxation=False,geometry_recovered=False)
    if hull['costs'] is None:
        return _finish(dict(out,status='unresolved',reason='hull_budget'))
    proofs={(v['lower_row'],v['upper_row']):v for v in hull['edge_witnesses']}
    total=[F(0)]*3;rhs=F(0);used=[]
    for edge,weight in zip(hull['context']['edges'],lam):
        if weight==0:continue
        proof=proofs.get(edge)
        lo,hi=edge;bounds=hull['context']['model_output_bounds']
        if proof is None or proof['product_coefficients'] is None or bounds[lo] is None or bounds[hi] is None:
            return _finish(dict(out,status='unresolved',reason='missing_used_contrast_witness'))
        coefficients=proof['product_coefficients']
        total=[x+weight*y for x,y in zip(total,coefficients)]
        contrast=bounds[hi][1]-bounds[lo][0]
        rhs+=weight*contrast
        used.append(dict(edge=edge,multiplier=weight,contrast_upper=contrast,coefficients=coefficients))
    if any(x<y for x,y in zip(total,weights)):
        return _finish(dict(out,status='unresolved',reason='dual_does_not_dominate_target',
                            accumulated_coefficients=tuple(total),used_contrasts=tuple(used)))
    amp=hull['context']['amplitude_bounds'];dlo,dhi=hull['context']['distance_bounds']
    amplitude_floor=sum((w*a[0] for w,a in zip(weights,amp)),F(0))
    necessary_min=dlo*amplitude_floor
    excluded=rhs<necessary_min
    distance_upper=None if amplitude_floor==0 else min(dhi,rhs/amplitude_floor)
    return _finish(dict(out,status='infeasible_necessary_relaxation' if excluded else 'necessary_product_bound',
        reason=None,accumulated_coefficients=tuple(total),used_contrasts=tuple(used),
        weighted_product_upper=rhs,weighted_amplitude_floor=amplitude_floor,
        necessary_product_lower=necessary_min,distance_upper=distance_upper,
        excluded_necessary_relaxation=excluded))


def _verify(builder,args,proof,kwargs):
    try:
        if type(proof) is not dict:return False
        return _digest(builder(*args,**kwargs))==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,AttributeError):
        return False


def verify_interval_order_hull(row_keys,feature_boxes,model_output_bounds,distance_bounds,
        memberships,edges,proof,**kwargs):
    return _verify(interval_order_hull,(row_keys,feature_boxes,model_output_bounds,
                   distance_bounds,memberships,edges),proof,kwargs)


def verify_factored_order_hull(row_keys,amplitude_bounds,oriented_rotor_boxes,
        model_output_bounds,distance_bounds,memberships,edges,proof,**kwargs):
    return _verify(factored_order_hull,(row_keys,amplitude_bounds,oriented_rotor_boxes,
                   model_output_bounds,distance_bounds,memberships,edges),proof,kwargs)


def verify_contrast_product_certificate(row_keys,amplitude_bounds,oriented_rotor_boxes,
        model_output_bounds,distance_bounds,memberships,edges,multipliers,target_weights,
        proof,**kwargs):
    return _verify(contrast_product_certificate,(row_keys,amplitude_bounds,oriented_rotor_boxes,
                   model_output_bounds,distance_bounds,memberships,edges,multipliers,target_weights),
                   proof,kwargs)
