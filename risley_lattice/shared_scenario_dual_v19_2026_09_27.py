"""One rational row dual for a finite family of generic scenario boxes.

Numerical LP output is an untrusted proposal. Exact replay proves only the
declared finite-scenario support separation. A fresh complete source/cell
certificate is mandatory for any optical use. No optical API is called here.
"""
from fractions import Fraction as F
from math import isfinite, isqrt

from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, _finish
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum

SCHEMA = 'risley.shared_scenario_dual.v19'


def _pair(value):
    if type(value) not in (tuple,list) or len(value)!=2:
        raise ValueError('Exact closed interval required')
    lo,hi=map(_q,value)
    if lo>hi:raise ValueError('Reversed interval')
    return lo,hi


def scenario_problem(row_ids,row_keys,values,scenarios,*,sample_count,axis_rms,
                     zero_axis_mass=(True,True)):
    """Bind finite row-box scenarios and the ORIGINAL two-axis noise contract.

    scenarios=((scenario_id, ((lo_i,hi_i),...)),...). Row boxes may represent
    complete affine corners at proposed nonlinear scenarios; their cover of
    any continuous source cell is neither asserted nor inferred.

    Zero mass permits a free common baseline on the corresponding axis.
    Without that requirement every unknown baseline must already be included
    in each declared row box. Scenario origins remain caller declarations.
    """
    ids=tuple(row_ids);keys=tuple(tuple(v) for v in row_keys)
    y=tuple(map(_q,values));eta=tuple(map(_q,axis_rms));zero=tuple(zero_axis_mass)
    if not ids or any(type(v) is not str or not v for v in ids) or len(set(ids))!=len(ids):
        raise ValueError('Distinct nonempty string row IDs required')
    if type(sample_count) is not int or sample_count<1:
        raise ValueError('Positive original sample count required')
    if len(keys)!=len(ids) or len(y)!=len(ids) or len(set(keys))!=len(keys):
        raise ValueError('Distinct aligned original row keys and data required')
    if any(len(v)!=2 or type(v[0]) is not int or not 0<=v[0]<sample_count or
           type(v[1]) is not int or v[1] not in (0,1) for v in keys):
        raise ValueError('Actual sample/axis keys required')
    if len(eta)!=2 or min(eta)<0 or len(zero)!=2 or any(type(v) is not bool for v in zero):
        raise ValueError('Two exact nonnegative RMS allowances and Boolean mass flags required')
    ss=[]
    for item in scenarios:
        if type(item) not in (tuple,list) or len(item)!=2:
            raise ValueError('Scenario ID and row intervals required')
        name,intervals=item
        if type(name) is not str or not name or name in {v[0] for v in ss}:
            raise ValueError('Distinct nonempty scenario IDs required')
        intervals=tuple(_pair(v) for v in intervals)
        if len(intervals)!=len(ids):raise ValueError('Every scenario must retain every selected row')
        ss.append((name,intervals))
    if not ss:raise ValueError('A nonempty finite scenario family is required')
    return dict(schema=SCHEMA+'.problem',row_ids=ids,row_keys=keys,values=y,
        scenarios=tuple(ss),sample_count=sample_count,axis_rms=eta,zero_axis_mass=zero,
        scenario_source_binding_verified=False,whole_cell_coverage_proved=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False)


def _problem(problem):
    actual=scenario_problem(problem['row_ids'],problem['row_keys'],problem['values'],problem['scenarios'],
        sample_count=problem['sample_count'],axis_rms=problem['axis_rms'],
        zero_axis_mass=problem['zero_axis_mass'])
    if actual!=problem or _digest(actual)!=_digest(problem):
        raise ValueError('Problem differs from fresh canonical declaration')
    return actual


def _weights(problem,row_weights):
    weights=tuple(map(_q,row_weights))
    if len(weights)!=len(problem['row_ids']):raise ValueError('One exact weight per original row required')
    masses=tuple(sum((w for w,(_,a) in zip(weights,problem['row_keys']) if a==axis),F(0)) for axis in (0,1))
    if any(required and mass for required,mass in zip(problem['zero_axis_mass'],masses)):
        raise ValueError('Free baseline requires exact zero axis mass')
    return weights,masses


def certify_shared_dual(problem,row_weights):
    """Exact finite-family proof; it NEVER declares a whole-cell exclusion."""
    p=_problem(problem);weights,masses=_weights(p,row_weights)
    supports=tuple((name,sum((max(w*lo,w*hi) for w,(lo,hi) in zip(weights,box)),F(0)))
                   for name,box in p['scenarios'])
    worst=max(v for _,v in supports)
    pairing=sum((w*y for w,y in zip(weights,p['values'])),F(0))
    gap=pairing-worst
    noise=tuple(p['sample_count']*p['axis_rms'][axis]**2*
                sum((w*w for w,(_,a) in zip(weights,p['row_keys']) if a==axis),F(0))
                for axis in (0,1))
    separated=_strict_radical_sum(gap,*noise)
    return _finish(dict(schema=SCHEMA+'.certificate',problem_sha256=_digest(p),
        proposal=dict(row_ids=p['row_ids'],row_weights=weights),axis_masses=masses,
        scenario_supports=supports,worst_scenario_support=worst,data_pairing=pairing,
        gap=gap,separate_axis_noise_squared=noise,
        status='finite_scenarios_separated' if separated else 'unresolved',
        finite_scenario_separation_proved=separated,one_dual_shared_by_every_scenario=True,
        scenario_source_binding_verified=False,whole_cell_coverage_proved=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,exact_optimality_proved=False,
        fresh_whole_cell_certificate_required=True))


def verify_shared_dual(problem,certificate):
    try:
        p=_problem(problem);proposal=certificate['proposal']
        if type(proposal) is not dict or set(proposal)!= {'row_ids','row_weights'}:
            return False
        if proposal['row_ids']!=p['row_ids'] or _digest(proposal['row_ids'])!=_digest(p['row_ids']):
            return False
        actual=certify_shared_dual(p,proposal['row_weights'])
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def _sqrt_upper(value,bits):
    """Dyadic rational upper square root, certified by integer arithmetic."""
    value=_q(value)
    if value<0:raise ValueError('Nonnegative root input required')
    scale=1<<bits
    root=isqrt((value.numerator*scale*scale)//value.denominator)
    if root*root*value.denominator<value.numerator*scale*scale:root+=1
    return F(root,scale)


def shared_scenario_lp(problem,*,sqrt_bits=64,max_variables=100000,max_constraints=250000,
                       max_nonzeros=2000000):
    """Exact sparse LP specification for one common signed row dual.

    Variables: lambda[m], t_x,t_y, delta, z[scenario,row].
    Each support epigraph shares lambda. The conservative noise penalty is
    sum eta_a*sqrt(N*m_a)_upper*t_a, with |lambda_i|<=t_axis and t_x+t_y<=1.
    Exact certificate replay uses the sharper Euclidean support instead.
    """
    p=_problem(problem)
    for value in (sqrt_bits,max_variables,max_constraints,max_nonzeros):
        if type(value) is not int or value<0:raise ValueError('Nonnegative integer resource caps required')
    if sqrt_bits>4096:raise ValueError('Square-root precision limit exceeded')
    m=len(p['row_ids']);s=len(p['scenarios']);n=m+3+s*m
    counts=tuple(sum(a==axis for _,a in p['row_keys']) for axis in (0,1))
    # Exact counts are known before allocating the sparse matrix.
    nrows=2*m+1+s*(2*m+1)
    nequalities=sum(bool(p['zero_axis_mass'][a] and counts[a]) for a in (0,1))
    nonzero_upper=4*m+2+s*(6*m+3)+m
    out=dict(schema=SCHEMA+'.lp',status='unresolved',problem_sha256=_digest(p),
        variable_count=n,inequality_count=nrows,equality_count=nequalities,
        settings=dict(sqrt_bits=sqrt_bits,max_variables=max_variables,max_constraints=max_constraints,max_nonzeros=max_nonzeros))
    if n>max_variables or nrows+nequalities>max_constraints or nonzero_upper>max_nonzeros:
        return dict(out,reason='lp_resource_limit')
    noise=tuple(p['axis_rms'][a]*_sqrt_upper(F(p['sample_count']*counts[a]),sqrt_bits) for a in (0,1))
    rows=[];rhs=[];equalities=[]
    def add(entries,bound=0):
        packed={}
        for index,value in entries:packed[index]=packed.get(index,F(0))+F(value)
        rows.append(tuple((i,v) for i,v in sorted(packed.items()) if v));rhs.append(F(bound))
    for i,(_,axis) in enumerate(p['row_keys']):
        add(((i,1),(m+axis,-1)));add(((i,-1),(m+axis,-1)))
    add(((m,1),(m+1,1)),1)
    for axis in (0,1):
        if p['zero_axis_mass'][axis] and counts[axis]:
            equalities.append(tuple((i,F(1)) for i,(_,a) in enumerate(p['row_keys']) if a==axis))
    for scenario,(_,box) in enumerate(p['scenarios']):
        zs=[]
        for i,(lo,hi) in enumerate(box):
            z=m+3+scenario*m+i;zs.append((z,1))
            add(((i,lo),(z,-1)));add(((i,hi),(z,-1)))
        add([(m+2,1),(m,noise[0]),(m+1,noise[1])]+
            [(i,-value) for i,value in enumerate(p['values'])]+zs)
    if len(rows)!=nrows or len(equalities)!=nequalities:raise ArithmeticError('LP dimension inconsistency')
    return dict(out,status='ready',reason=None,rows=tuple(rows),rhs=tuple(rhs),
        equality_rows=tuple(equalities),equality_rhs=(F(0),)*len(equalities),
        bounds=((None,None),)*m+tuple((F(0),F(1) if counts[a] else F(0)) for a in (0,1))+
            ((None,None),)*(1+s*m),objective_index=m+2,
        row_weight_count=m,axis_selected_counts=counts,conservative_noise_coefficients=noise,
        finite_scenario_optimization_only=True)


def _default_proposer(lp,time_limit):
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n=lp['variable_count']
    def matrix(rows):
        data=[];rr=[];cc=[]
        for i,row in enumerate(rows):
            for j,value in row:rr.append(i);cc.append(j);data.append(float(value))
        return coo_matrix((data,(rr,cc)),shape=(len(rows),n)).tocsr()
    objective=np.zeros(n);objective[lp['objective_index']]=-1
    result=linprog(objective,A_ub=matrix(lp['rows']),b_ub=[float(v) for v in lp['rhs']],
        A_eq=matrix(lp['equality_rows']) if lp['equality_rows'] else None,
        b_eq=[float(v) for v in lp['equality_rhs']] if lp['equality_rows'] else None,
        bounds=lp['bounds'],method='highs',options={'time_limit':time_limit})
    return dict(status=int(result.status),x=result.x,message=str(result.message))


def _rationalize(problem,raw,bits):
    """Ignore proposed intercepts, exactly restore masses, normalize only scale."""
    m=len(problem['row_ids']);raw=tuple(raw)
    if len(raw)<m:raise ValueError('Proposal omits row weights')
    scale=1<<bits;weights=[]
    for v in raw[:m]:
        if type(v) is bool:raise ValueError('Boolean solver weight')
        if type(v) in (int,F):number=F(v)
        else:
            number=float(v)
            if not isfinite(number):raise ValueError('Nonfinite solver weight')
            number=F(number)
        weights.append(F(round(number*scale),scale))
    for axis in (0,1):
        indices=tuple(i for i,(_,a) in enumerate(problem['row_keys']) if a==axis)
        if indices and problem['zero_axis_mass'][axis]:
            mean=sum((weights[i] for i in indices),F(0))/len(indices)
            for i in indices:weights[i]-=mean
    norm=sum((max((abs(weights[i]) for i,(_,a) in enumerate(problem['row_keys']) if a==axis),default=F(0))
              for axis in (0,1)),F(0))
    if norm>1:weights=[v/norm for v in weights]
    return tuple(weights)


def propose_shared_dual(problem,*,weight_bits=40,sqrt_bits=64,time_limit=10,
                        max_variables=100000,max_constraints=250000,max_nonzeros=2000000,
                        proposer=None):
    """LP proposes ONE lambda; all validity comes from exact fresh replay.

    Custom proposer(lp) is an explicitly untrusted test/solver interface.
    Its status, support variables, objective and claimed gap are never proof.
    A failed or capped proposal gives unresolved, never a feasibility verdict.
    """
    p=_problem(problem)
    if type(weight_bits) is not int or not 0<=weight_bits<=4096:raise ValueError('Bounded integer rationalization precision required')
    if type(time_limit) not in (int,float) or not isfinite(time_limit) or time_limit<=0:
        raise ValueError('Positive finite proposal time limit required')
    lp=shared_scenario_lp(p,sqrt_bits=sqrt_bits,max_variables=max_variables,
        max_constraints=max_constraints,max_nonzeros=max_nonzeros)
    out=dict(schema=SCHEMA+'.proposal_result',status='unresolved',problem_sha256=_digest(p),
        proposal=None,certificate=None,lp=lp,solver_status=None,reason=lp.get('reason'),
        whole_cell_coverage_proved=False,actual_optical_exclusion_proved=False,
        physical_existence_proved=False,full18_recovery_proved=False,
        fresh_whole_cell_certificate_required=True)
    if lp['status']!='ready':return out
    try:
        candidate=_default_proposer(lp,time_limit) if proposer is None else proposer(lp)
        if type(candidate) is not dict or candidate.get('x') is None:
            out['reason']='no_solver_vector';return out
        out['solver_status']=str(candidate.get('status','unspecified'))
        weights=_rationalize(p,candidate['x'],weight_bits)
        certificate=certify_shared_dual(p,weights)
        out.update(status=certificate['status'],proposal=certificate['proposal'],certificate=certificate,
            reason='exact_finite_scenario_separation' if certificate['finite_scenario_separation_proved'] else 'no_strict_verified_finite_gap')
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,OverflowError,RuntimeError,ImportError) as error:
        out['reason']='proposal_unresolved: '+str(error)
    return out
