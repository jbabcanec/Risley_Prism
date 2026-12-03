"""Source-bound interval affine fibers with a finite exact minimax LP oracle.

The four affine hardware coordinates remain unknown. No optical evaluation is
performed. Exact Bland dictionary simplex only processes rational affine rows;
all reported bounds are replayed against freshly constructed actual rows.
"""
from fractions import Fraction as F
from itertools import product
import hashlib
import json

from .poly_dual import exact_rational as q,verify_bound
from .algebraic_graph import Polynomial as P
from .reduced_transfer_graph import ReducedTransferGraph,build_reduced_transfer_graph
from .output_geometry_bridge_2026_09_27 import _fingerprint,_output_port,_range,_source_cell

AFFINE=(12,13,16,17)
SCHEMA='risley.interval_affine_fiber_profile.v1'


def _digest(value):
    def encode(v):
        if isinstance(v,F):return [v.numerator,v.denominator]
        if isinstance(v,dict):return {str(k):encode(a) for k,a in sorted(v.items())}
        if isinstance(v,(list,tuple)):return [encode(a) for a in v]
        return v
    return hashlib.sha256(json.dumps(encode(value),sort_keys=True,separators=(',',':')).encode()).hexdigest()


def interval_affine_problem(beta,matrix,targets,affine_bounds,allowances=None,*,row_ids=None):
    """Declare an abstract interval family; floats mean exact stored binary values.

    Coefficient intervals must already be sound. A coefficient choice C fixes
    one beta and four entries per row. The profile is min_l max_i(|F_i-y_i|-eta_i)_+.
    No physical meaning is inferred for this abstract declaration.
    """
    b=tuple(tuple(map(q,p)) for p in beta)
    A=tuple(tuple(tuple(map(q,p)) for p in row) for row in matrix)
    y=tuple(map(q,targets));box=tuple(tuple(map(q,p)) for p in affine_bounds)
    eta=(F(0),)*len(y) if allowances is None else tuple(map(q,allowances))
    if (not y or len(b)!=len(y) or len(A)!=len(y) or len(eta)!=len(y) or len(box)!=4 or
        any(len(row)!=4 for row in A) or any(e<0 for e in eta)):
        raise ValueError('Four affine coordinates and aligned nonempty rows/noise allowances required')
    if any(len(p)!=2 or p[0]>p[1] for p in b+box+tuple(p for row in A for p in row)):
        raise ValueError('Ordered finite coefficient and affine intervals required')
    ids=tuple(str(i) for i in range(len(y))) if row_ids is None else tuple(row_ids)
    if len(ids)!=len(y) or any(not isinstance(v,str) for v in ids) or len(set(ids))!=len(ids):
        raise ValueError('Distinct string row identifiers required')
    data=dict(beta=b,matrix=A,targets=y,allowances=eta,affine_bounds=box,row_ids=ids)
    return dict(data,fingerprint=_digest(data),scope='abstract interval affine family',physical_existence_proved=False)


def _problem(problem):
    return interval_affine_problem(problem['beta'],problem['matrix'],problem['targets'],
        problem['affine_bounds'],problem['allowances'],row_ids=problem['row_ids'])


def _sign_boxes(bounds):
    choices=[]
    for lo,hi in bounds:
        if lo<0<hi:choices.append(((-1,(lo,F(0))),(1,(F(0),hi))))
        elif hi<=0 and lo<0:choices.append(((-1,(lo,hi)),))
        else:choices.append(((1,(lo,hi)),))
    return tuple((tuple(v[0] for v in branch),tuple(v[1] for v in branch)) for branch in product(*choices))


def _lp(problem,signs,box,variant):
    rows=[];rhs=[]
    uncertainty=-1 if variant=='optimistic' else 1
    if variant not in ('optimistic','robust'):raise ValueError('Unknown LP variant')
    for beta,A,y,eta in zip(problem['beta'],problem['matrix'],problem['targets'],problem['allowances']):
        bm,br=(beta[0]+beta[1])/2,(beta[1]-beta[0])/2
        mid=tuple((lo+hi)/2 for lo,hi in A);rad=tuple((hi-lo)/2 for lo,hi in A)
        for sign in (1,-1):
            row=tuple(sign*a+uncertainty*r*s for a,r,s in zip(mid,rad,signs))+(-F(1),)
            rows.append(row);rhs.append(sign*(y-bm)+eta-uncertainty*br)
    lower=tuple(p[0] for p in box)
    cap=max([F(0)]+[sum((a*x for a,x in zip(row[:4],lower)),F(0))-b for row,b in zip(rows,rhs)])
    return dict(rows=tuple(rows),rhs=tuple(rhs),bounds=box+((F(0),cap),),variant=variant,signs=signs)


def _primal(lp,point):
    point=tuple(map(q,point))
    if (len(point)!=5 or any(not lo<=v<=hi for v,(lo,hi) in zip(point,lp['bounds'])) or
        any(sum((a*x for a,x in zip(row,point)),F(0))>b for row,b in zip(lp['rows'],lp['rhs']))):
        raise ValueError('Primal is not feasible for the actual rebuilt LP')
    return point


def _dual_lower(lp,multipliers):
    mu=tuple(map(q,multipliers))
    if len(mu)!=len(lp['rows']) or any(v<0 for v in mu):
        raise ValueError('Aligned nonnegative dual multipliers required')
    proof=verify_bound({4:1},(),(),[dict(enumerate(row)) for row in lp['rows']],lp['rhs'],
                       lp['bounds'],(),mu,sense='lower',include_witness=False)
    return max(F(0),q(proof['exact_bound']))


def _uniform_upper(problem,point):
    point=tuple(map(q,point))
    if len(point)!=4 or any(not lo<=v<=hi for v,(lo,hi) in zip(point,problem['affine_bounds'])):
        raise ValueError('Affine upper witness must be in the full declared box')
    upper=F(0)
    for beta,row,y,eta in zip(problem['beta'],problem['matrix'],problem['targets'],problem['allowances']):
        lo,hi=beta
        for (a,b),x in zip(row,point):
            lo+=min(a*x,b*x);hi+=max(a*x,b*x)
        upper=max(upper,abs(lo-y)-eta,abs(hi-y)-eta)
    return upper


def _simplex(lp,*,max_pivots,max_rational_bits):
    """Exact primal-feasible Bland dictionary; only five nonbasic columns.

    Let l=L+delta and rho=cap-v. All variables delta,v are nonnegative.
    At zero the raw affine inequalities and finite upper bounds have nonnegative
    slack, so no floating phase-I or rank assumption is needed.
    """
    lower=[a for a,b in lp['bounds'][:4]];width=[b-a for a,b in lp['bounds'][:4]]
    cap=lp['bounds'][4][1]
    raw=[tuple(row[:4])+(F(1),) for row in lp['rows']]
    right=[b+cap-sum((a*x for a,x in zip(row[:4],lower)),F(0)) for row,b in zip(lp['rows'],lp['rhs'])]
    for j,span in enumerate(width+[cap]):
        raw.append(tuple(F(int(k==j)) for k in range(5)));right.append(span)
    if any(v<0 for v in right):raise AssertionError('The explicit initial dictionary must be feasible')
    rows=[{j:a for j,a in enumerate(row) if a} for row in raw]
    basis=list(range(5,5+len(rows)));nonbasic=set(range(5));objective={4:F(1)}
    constant=F(0);pivots=0;termination='optimal' if cap==0 else None

    def within_bits(values):
        return all(max(v.numerator.bit_length(),v.denominator.bit_length())<=max_rational_bits for v in values)

    if termination is None and not within_bits(right+[a for row in rows for a in row.values()]):
        termination='rational_bit_limit'
    while termination is None:
        entering=min((j for j,c in objective.items() if c>0),default=None)
        if entering is None:termination='optimal';break
        if pivots>=max_pivots:termination='pivot_limit';break
        candidates=[(right[i]/rows[i][entering],basis[i],i) for i in range(len(rows)) if rows[i].get(entering,F(0))>0]
        if not candidates:termination='unresolved_unbounded_dictionary';break
        _,leaving,k=min(candidates)
        pivot=rows[k][entering]
        new_rhs=right[k]/pivot
        pivot_row={j:a/pivot for j,a in rows[k].items() if j!=entering}
        pivot_row[leaving]=1/pivot
        new_rows=[];new_right=[]
        for i,row in enumerate(rows):
            if i==k:new_rows.append(pivot_row);new_right.append(new_rhs);continue
            factor=row.get(entering,F(0));out={j:a for j,a in row.items() if j!=entering}
            for j,a in pivot_row.items():out[j]=out.get(j,F(0))-factor*a
            new_rows.append({j:a for j,a in out.items() if a});new_right.append(right[i]-factor*new_rhs)
        gain=objective[entering]
        new_objective={j:a for j,a in objective.items() if j!=entering}
        for j,a in pivot_row.items():new_objective[j]=new_objective.get(j,F(0))-gain*a
        new_objective={j:a for j,a in new_objective.items() if a};new_constant=constant+gain*new_rhs
        values=new_right+[new_constant]+list(new_objective.values())+[a for row in new_rows for a in row.values()]
        if not within_bits(values):termination='rational_bit_limit';break
        if any(v<0 for v in new_right):raise AssertionError('An exact feasible pivot became infeasible')
        rows,right,objective,constant=new_rows,new_right,new_objective,new_constant
        basis[k]=entering;nonbasic.remove(entering);nonbasic.add(leaving);pivots+=1
    values=[F(0)]*5
    for i,j in enumerate(basis):
        if j<5:values[j]=right[i]
    primal=tuple(a+b for a,b in zip(lower,values[:4]))+(cap-values[4],)
    primal=_primal(lp,primal)
    # Any clipped multipliers remain valid via exact box residual correction.
    mu=tuple(max(F(0),-objective.get(5+i,F(0))) for i in range(len(lp['rows'])))
    bound=_dual_lower(lp,mu)
    if termination=='optimal' and bound!=primal[4]:
        # A completed result needs an independently verified zero duality gap.
        termination='unresolved_duality_gap'
    return dict(primal=primal,multipliers=mu,lower=bound,pivots=pivots,termination=termination)


def _replay(problem,records,baseline):
    branches=_sign_boxes(problem['affine_bounds'])
    if len(records)!=2*len(branches):raise ValueError('Every sign/variant branch must remain represented')
    lower=[];witness=tuple(map(q,baseline));upper=_uniform_upper(problem,witness)
    for i,(signs,box) in enumerate(branches):
        for offset,variant in enumerate(('optimistic','robust')):
            rec=records[2*i+offset]
            if tuple(rec['signs'])!=signs or rec['variant']!=variant:
                raise ValueError('Branch order or sign coverage changed')
            lp=_lp(problem,signs,box,variant)
            if rec.get('primal') is None:
                if rec.get('multipliers') is not None:raise ValueError('Unfinished branch cannot carry an unchecked dual')
                bound=F(0)
            else:
                primal=_primal(lp,rec['primal']);bound=_dual_lower(lp,rec['multipliers'])
                if bound>primal[4]:raise ValueError('Verified lower bound exceeds a feasible primal')
                if 'lower' in rec and q(rec['lower'])!=bound:raise ValueError('Reported branch dual bound changed')
                candidate=_uniform_upper(problem,primal[:4])
                if candidate<upper:upper,witness=candidate,primal[:4]
            if variant=='optimistic':lower.append(bound)
    return min(lower),upper,witness


def profile_interval_fiber(problem,*,max_total_pivots=256,max_rational_bits=4096,max_rows=2000,max_sign_branches=16):
    """Certify a profile range over EVERY coefficient choice in an interval box.

    lower>0 excludes deterministic-noise compatibility for that whole family.
    An upper bound is not physical existence. All four affine coordinates and
    every sign branch remain represented, even after resource exhaustion.
    """
    problem=_problem(problem)
    if any(type(v) is not int or v<0 for v in (max_total_pivots,max_rational_bits,max_rows,max_sign_branches)) or max_rational_bits<1:
        raise ValueError('Nonnegative resource caps and positive rational bit cap required')
    branches=_sign_boxes(problem['affine_bounds']);records=[];used=0;limits=[]
    baseline=tuple((lo+hi)/2 for lo,hi in problem['affine_bounds'])
    capped=len(branches)>max_sign_branches or 2*len(problem['targets'])>max_rows
    if capped:limits.append('construction_cap')
    for signs,box in branches:
        for variant in ('optimistic','robust'):
            rec=dict(signs=signs,variant=variant,primal=None,multipliers=None,termination='not_processed',pivots=0)
            if not capped:
                lp=_lp(problem,signs,box,variant)
                proposal=_simplex(lp,max_pivots=max_total_pivots-used,max_rational_bits=max_rational_bits)
                used+=proposal['pivots'];rec.update(proposal)
                if proposal['termination']!='optimal':limits.append(proposal['termination'])
            records.append(rec)
    lower,upper,witness=_replay(problem,records,baseline)
    return dict(schema=SCHEMA,problem_fingerprint=problem['fingerprint'],baseline=baseline,branches=tuple(records),
        lower_bound=lower,upper_bound=upper,upper_affine_witness=witness,gap=upper-lower,
        status='excluded' if lower>0 else 'unresolved',
        termination='exact_profile' if lower==upper else ('resource_limit' if limits else 'interval_coefficient_gap'),
        resource_limits=tuple(sorted(set(limits))),pivots=used,sign_branch_count=len(branches),
        all_affine_sign_branches_retained=True,affine_bounds=problem['affine_bounds'],affine_parameters_fixed=0,
        bounds_for_every_coefficient_choice=True,physical_existence_proved=False,optical_forward_calls=0,
        optical_record_evaluations=0,actual_optical_graph_contracted=False)


def verify_interval_fiber_profile(problem,certificate):
    """Bind actual interval rows/data and replay BOTH primal and dual witnesses."""
    try:
        actual=_problem(problem)
        if certificate['schema']!=SCHEMA or certificate['problem_fingerprint']!=actual['fingerprint']:return False
        lower,upper,witness=_replay(actual,certificate['branches'],certificate['baseline'])
        return (q(certificate['lower_bound'])==lower and q(certificate['upper_bound'])==upper and
                tuple(map(q,certificate['upper_affine_witness']))==witness and
                tuple(tuple(map(q,p)) for p in certificate['affine_bounds'])==actual['affine_bounds'] and
                certificate['physical_existence_proved'] is False and
                certificate['all_affine_sign_branches_retained'] is True and
                certificate['bounds_for_every_coefficient_choice'] is True and
                (certificate['termination']=='exact_profile')==(lower==upper) and
                q(certificate['gap'])==upper-lower and certificate['status']==('excluded' if lower>0 else 'unresolved'))
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):
        return False


def graph_affine_coefficients(graph,bounds=None,*,row_keys=None,max_rational_bits=16384):
    """Bind coefficient intervals to actual canonical output equations; no data.

    Every canonical source constraint must remain; added constraints may narrow
    the source. The profile upper concerns the output formula with the full
    declared affine box, not feasibility of arbitrary additional constraints.
    """
    cell=_source_cell(graph,bounds)
    reference=build_reduced_transfer_graph(graph.n_samples)
    if (graph.dt!=reference.dt or graph.variable_names[:len(reference.variable_names)]!=reference.variable_names or
        graph.priors!=reference.priors):raise ValueError('Canonical physical source/prior contract required')
    current=tuple(graph.equalities)+tuple(graph.inequalities)
    if len({c.label for c in current})!=len(current):raise ValueError('Unique source constraint labels required')
    by_label={c.label:c for c in current}
    for c in reference.equalities+reference.inequalities:
        other=by_label.get(c.label)
        if other is None or other.relation!=c.relation or other.polynomial.terms!=c.polynomial.terms:
            raise ValueError('Canonical source equation/guard changed: '+c.label)
    for j,pair in enumerate(cell[:len(reference.variable_names)]):
        if not reference.rational_bounds[j][0]<=pair[0]<=pair[1]<=reference.rational_bounds[j][1]:
            raise ValueError('Cell leaves the canonical outer bounds')
    keys=tuple((a,k) for k in range(graph.n_samples) for a in (0,1)) if row_keys is None else tuple(tuple(v) for v in row_keys)
    if (not keys or len(set(keys))!=len(keys) or any(len(v)!=2 or any(type(i) is not int for i in v) or
        v[0] not in (0,1) or not 0<=v[1]<graph.n_samples for v in keys)):
        raise ValueError('Distinct valid axis/sample rows required')
    source=_fingerprint(graph);index={name:j for j,name in enumerate(graph.variable_names)}
    beta=[];matrix=[]
    for axis,k in keys:
        port=_output_port(graph,axis,k,index,by_label)
        beta.append(_range(6*port['K']*P.variable(14+axis)+3*port['H'],cell,max_rational_bits))
        coefficients=(port['T'],port['J'],port['K'] if axis==0 else P.constant(0),port['K'] if axis==1 else P.constant(0))
        matrix.append(tuple(_range(p,cell,max_rational_bits) for p in coefficients))
    if _fingerprint(graph)!=source:raise ValueError('Source changed during coefficient extraction')
    return dict(beta=tuple(beta),matrix=tuple(matrix),affine_bounds=tuple(cell[j] for j in AFFINE),
        row_ids=tuple(f'axis{a}:sample{k}' for a,k in keys),row_keys=keys,source_fingerprint=source,source_cell=cell,
        retained_physical_indices=tuple(range(18)),affine_indices=AFFINE,
        nonlinear_indices=tuple(j for j in range(18) if j not in AFFINE),
        interval_enclosures_for_every_source_solution=True,coefficient_rank_assumed=False,
        divides_by_source_gain=False,optical_records_instantiated=0,optical_states_evaluated=0,
        physical_existence_proved=False)


def verify_graph_affine_coefficients(graph,bounds,enclosure):
    try:
        actual=graph_affine_coefficients(graph,bounds,row_keys=enclosure['row_keys'])
        fields=('beta','matrix','affine_bounds','row_ids','source_fingerprint','source_cell',
                'retained_physical_indices','affine_indices','nonlinear_indices',
                'interval_enclosures_for_every_source_solution','coefficient_rank_assumed',
                'divides_by_source_gain','optical_records_instantiated','optical_states_evaluated',
                'physical_existence_proved')
        return all(actual[k]==enclosure[k] for k in fields)
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False


def profile_graph_fiber(graph,bounds,targets,allowances=None,*,row_keys=None,**limits):
    """Optional data-binding entry point; never called on optical data by controls."""
    source=graph_affine_coefficients(graph,bounds,row_keys=row_keys)
    problem=interval_affine_problem(source['beta'],source['matrix'],targets,source['affine_bounds'],allowances,row_ids=source['row_ids'])
    return dict(source=source,profile=profile_interval_fiber(problem,**limits),scope='source-bound output-formula family only')


def verify_graph_fiber_profile(graph,bounds,targets,allowances,certificate,*,row_keys=None):
    """Bind the caller's actual data-to-row mapping, defaulting to ALL rows."""
    try:
        source=certificate['source']
        if not verify_graph_affine_coefficients(graph,bounds,source):return False
        actual=graph_affine_coefficients(graph,bounds,row_keys=row_keys)
        if actual['row_keys']!=tuple(tuple(v) for v in source['row_keys']):return False
        problem=interval_affine_problem(actual['beta'],actual['matrix'],targets,actual['affine_bounds'],allowances,row_ids=actual['row_ids'])
        return verify_interval_fiber_profile(problem,certificate['profile'])
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError):return False
