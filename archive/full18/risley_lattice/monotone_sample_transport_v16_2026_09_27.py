"""Exact finite monotone-response relaxations and shared deterministic noise.

Generic rational algebra only. No optical source or evaluator is imported.
All costs are upper bounds for F_i-F_j, in the same units as the values.
"""
from fractions import Fraction as F

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish


def _base(schema, context):
    return dict(schema=schema, context=context, context_sha256=_digest(context),
                cost_bound_provenance_verified=False, source_binding_verified=False,
                optical_realizability_proved=False, full18_recovery_proved=False)


def _cap(x):
    if type(x) is not int or x < 0:
        raise ValueError('nonnegative integer budget required')
    return x


def _matrix(costs):
    rows=tuple(tuple(None if q is None else _q(q) for q in row) for row in costs)
    if not rows or any(len(row)!=len(rows) for row in rows):
        raise ValueError('nonempty square cost table required')
    return rows


def slope_box_costs(points, lower, upper):
    """Exact support costs; a mathematical feature cloud, not an optical one."""
    points=tuple(tuple(map(_q,p)) for p in points)
    lower,upper=tuple(map(_q,lower)),tuple(map(_q,upper))
    if not points or not lower or len(lower)!=len(upper) or any(
            len(p)!=len(lower) for p in points) or any(
            a<0 or a>b for a,b in zip(lower,upper)):
        raise ValueError('consistent nonnegative slope box and points required')
    return tuple(tuple(sum((b*(x-y) if x>=y else a*(x-y)
                            for x,y,a,b in zip(p,q,lower,upper)),F(0))
                       for q in points) for p in points)


def cone_extension_value(query, points, upper_values, lower, upper):
    """Evaluate min_j upper_j+support_K(query-point_j) at a generic query."""
    points=tuple(tuple(map(_q,p)) for p in points)
    vals=tuple(map(_q,upper_values));query=tuple(map(_q,query))
    if len(vals)!=len(points):
        raise ValueError('one upper endpoint per feature point required')
    costs=slope_box_costs((query,)+points,lower,upper)
    return min(v+costs[0][j+1] for j,v in enumerate(vals))


def directed_interval_feasibility(costs, sample_intervals, *, max_relaxations=1000000):
    """Exact finite difference-constraint feasibility, with a complete cap refusal.

    None means no supplied directed edge. A feasible potential is a witness
    for this finite relaxation only. No optical existence is inferred.
    """
    costs=_matrix(costs);n=len(costs);cap=_cap(max_relaxations)
    intervals=tuple(tuple(map(_q,p)) for p in sample_intervals)
    if len(intervals)!=n or any(len(p)!=2 or p[0]>p[1] for p in intervals):
        raise ValueError('ordered finite sample intervals required')
    out=_base('directed_interval_feasibility_v16',dict(
        costs=costs,sample_intervals=intervals,max_relaxations=cap))
    dist=[list(row) for row in costs]
    for i in range(n):
        dist[i][i]=min(F(0),dist[i][i]) if dist[i][i] is not None else F(0)
    work=0
    for k in range(n):
        for i in range(n):
            if dist[i][k] is None:continue
            for j in range(n):
                if dist[k][j] is None:continue
                if work>=cap:
                    return _finish(dict(out,status='unresolved',reason='relaxation_limit',
                                        feasible=None,values=None,closure=None,work=work))
                work+=1;candidate=dist[i][k]+dist[k][j]
                if dist[i][j] is None or candidate<dist[i][j]:dist[i][j]=candidate
        negative=next((i for i in range(n) if dist[i][i]<0),None)
        if negative is not None:
            return _finish(dict(out,status='infeasible_relaxation',reason='negative_cycle',
                                feasible=False,values=None,closure=tuple(map(tuple,dist)),
                                negative_diagonal=negative,work=work))
    values=tuple(min(intervals[j][1]+dist[i][j] for j in range(n)
                     if dist[i][j] is not None) for i in range(n))
    bad=next((i for i in range(n) if values[i]<intervals[i][0]),None)
    if bad is not None:
        return _finish(dict(out,status='infeasible_relaxation',reason='interval_separation',
                            feasible=False,values=None,closure=tuple(map(tuple,dist)),
                            separated_row=bad,attainable_upper=values[bad],work=work))
    assert all(intervals[i][0]<=values[i]<=intervals[i][1] for i in range(n))
    assert all(costs[i][j] is None or values[i]-values[j]<=costs[i][j]
               for i in range(n) for j in range(n))
    return _finish(dict(out,status='feasible_relaxation',feasible=True,values=values,
                        closure=tuple(map(tuple,dist)),work=work))


def _flows(flows,n):
    ans=[]
    for entry in flows:
        if len(entry)!=3:raise ValueError('flow triples required')
        i,j,a=entry
        if type(i) is not int or type(j) is not int or not (0<=i<n and 0<=j<n):
            raise ValueError('flow indices must identify retained rows')
        a=_q(a)
        if a<0:raise ValueError('nonnegative flow required')
        ans.append((i,j,a))
    return tuple(ans)


def aggregate_flow_noise_certificate(flows,total_cost_upper,values,rms_error,
                                     sample_count,*,max_edges=1000000):
    """Verify a strict RMS dual gate from an independently bounded aggregate.

    The rows must be distinct entries from ONE axis of the original record.
    sample_count is that original record length, even for a selected subset.
    Aggregate optical/source provenance is deliberately not claimed.
    """
    vals=tuple(map(_q,values));n=len(vals);cap=_cap(max_edges)
    if not n or type(sample_count) is not int or sample_count<n:
        raise ValueError('original sample count must cover the nonempty selected rows')
    flows=_flows(flows,n);cost=_q(total_cost_upper);eta=_q(rms_error)
    if eta<0:raise ValueError('nonnegative RMS allowance required')
    out=_base('aggregate_flow_noise_certificate_v16',dict(flows=flows,
        total_cost_upper=cost,values=vals,rms_error=eta,sample_count=sample_count,
        max_edges=cap))
    if len(flows)>cap:
        return _finish(dict(out,status='unresolved',reason='edge_limit',excluded=False,
                            divergence=None,gap=None,noise_squared=None))
    div=[F(0)]*n
    for i,j,a in flows:div[i]+=a;div[j]-=a
    assert sum(div,F(0))==0
    functional=sum((a*v for a,v in zip(div,vals)),F(0))
    norm2=sum((a*a for a in div),F(0));gap=functional-cost
    noise2=sample_count*eta*eta*norm2
    excluded=gap>0 and gap*gap>noise2
    return _finish(dict(out,status='strict_dual_exclusion' if excluded else 'unresolved',
                        excluded=excluded,divergence=tuple(div),functional=functional,
                        divergence_squared_norm=norm2,gap=gap,noise_squared=noise2,
                        total_bound_provenance=False,physical_existence_proved=False))


def flow_noise_certificate(costs,flows,values,rms_error,sample_count,*,max_edges=1000000):
    """Sum valid edge costs before the ONE shared-RMS noise charge."""
    costs=_matrix(costs);vals=tuple(map(_q,values))
    if len(vals)!=len(costs):raise ValueError('cost/value row count mismatch')
    flows=_flows(flows,len(vals));total=F(0)
    for i,j,a in flows:
        if a and costs[i][j] is None:raise ValueError('positive flow needs an upper edge cost')
        if a:total+=a*costs[i][j]
    inner=aggregate_flow_noise_certificate(flows,total,vals,rms_error,sample_count,
                                           max_edges=max_edges)
    return _finish(dict(_base('flow_noise_certificate_v16',dict(costs=costs,flows=flows,
        values=vals,rms_error=_q(rms_error),sample_count=sample_count,max_edges=max_edges)),
        aggregate_certificate=inner,total_cost_upper=total,excluded=inner['excluded'],
        status=inner['status']))


def _verify(builder,args,proof,kwargs):
    try:return _digest(builder(*args,**kwargs))==_digest(proof)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError):return False


def verify_directed_interval_feasibility(costs,sample_intervals,proof,**kwargs):
    return _verify(directed_interval_feasibility,(costs,sample_intervals),proof,kwargs)


def verify_aggregate_flow_noise_certificate(flows,total_cost_upper,values,rms_error,
                                            sample_count,proof,**kwargs):
    return _verify(aggregate_flow_noise_certificate,
                   (flows,total_cost_upper,values,rms_error,sample_count),proof,kwargs)


def verify_flow_noise_certificate(costs,flows,values,rms_error,sample_count,proof,**kwargs):
    return _verify(flow_noise_certificate,(costs,flows,values,rms_error,sample_count),proof,kwargs)
