"""Complete declared fixed-feature convex RMS relaxation and exact witnesses.

Generic only: no optical inputs, source proof or physical feasibility follows
from caller-supplied features/couplings. Numerical LP output proposes alpha;
fresh exact replay combines all constraints before charging two RMS budgets.
"""
from fractions import Fraction as F
from math import isfinite

from .partial_generator_catalog_v14_2026_09_27 import _q,_digest,_finish
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum
from .rotor_product_support_v19_2026_09_27 import product_vertices
from .shared_scenario_dual_v19_2026_09_27 import _sqrt_upper

SCHEMA='risley.coupled_rotor_profile.v20'


def _pair(v):
    if type(v) not in (tuple,list) or len(v)!=2:raise ValueError('Exact interval required')
    lo,hi=map(_q,v)
    if lo>hi:raise ValueError('Reversed interval')
    return lo,hi


def coupled_profile_problem(row_ids,row_keys,features,lower_rows,upper_rows,values,*,
        distance_interval,amplitude_intervals,sample_count,axis_rms,row_constraints=(),
        baseline_intervals=(None,None)):
    """Declare one polyhedron in shared x=(d,r1,r2,r3), B=(Bx,By), F.

    Every row feature has three signed fixed components. Gains may vary
    independently inside declared boxes; r_j=d*amplitude_j is shared by rows.
    row_constraints=(id, coefficients_on_F, lower_or_None, upper_or_None).
    Their actual optical validity is an explicit external obligation.
    """
    ids=tuple(row_ids);keys=tuple(tuple(v) for v in row_keys);y=tuple(map(_q,values))
    if not ids or any(type(v) is not str or not v for v in ids) or len(set(ids))!=len(ids):raise ValueError('Distinct string row IDs required')
    if type(sample_count) is not int or sample_count<1:raise ValueError('Positive original sample count required')
    m=len(ids)
    if len(keys)!=m or len(y)!=m or len(set(keys))!=m or any(len(v)!=2 or type(v[0]) is not int or not 0<=v[0]<sample_count or type(v[1]) is not int or v[1] not in (0,1) for v in keys):raise ValueError('Distinct aligned original sample/axis keys required')
    f=tuple(tuple(map(_q,v)) for v in features);lo=tuple(tuple(map(_q,v)) for v in lower_rows);hi=tuple(tuple(map(_q,v)) for v in upper_rows)
    if len(f)!=m or len(lo)!=m or len(hi)!=m or any(len(v)!=3 for v in f+lo+hi) or any(a>b for aa,bb in zip(lo,hi) for a,b in zip(aa,bb)):raise ValueError('Three aligned fixed feature/gain entries per row required')
    eta=tuple(map(_q,axis_rms));bases=tuple(None if v is None else _pair(v) for v in baseline_intervals)
    if len(eta)!=2 or min(eta)<0 or len(bases)!=2:raise ValueError('Two baseline domains and nonnegative RMS allowances required')
    distance=_pair(distance_interval);amps=tuple(_pair(v) for v in amplitude_intervals)
    vertices=product_vertices(distance,amps)
    rows=[];repair=[None,None]
    def add(name,c,b,a,rhs):
        rows.append(dict(id=name,product_coefficients=tuple(map(F,c)),baseline_coefficients=tuple(map(F,b)),row_coefficients=tuple(map(F,a)),rhs=F(rhs)))
    for i,(name,(_,axis),feature,low,high) in enumerate(zip(ids,keys,f,lo,hi)):
        lower=tuple(min(a*x,b*x) for a,b,x in zip(low,high,feature))
        upper=tuple(max(a*x,b*x) for a,b,x in zip(low,high,feature))
        e=[F(0)]*m;e[i]=1;unit=[F(0)]*2;unit[axis]=1
        plus=len(rows);add('row:'+name+':upper',(0,)+tuple(-v for v in upper),tuple(-v for v in unit),e,0)
        minus=len(rows);add('row:'+name+':lower',(0,)+lower,unit,tuple(-v for v in e),0)
        if repair[axis] is None:repair[axis]=(plus,minus)
    couplings=[]
    for item in row_constraints:
        if type(item) not in (tuple,list) or len(item)!=4:raise ValueError('ID, row coefficients, lower and upper required')
        name,coefficients,left,right=item
        if type(name) is not str or not name or name in {v[0] for v in couplings}:raise ValueError('Distinct coupling IDs required')
        coefficients=tuple(map(_q,coefficients));left=None if left is None else _q(left);right=None if right is None else _q(right)
        if len(coefficients)!=m or (left is None and right is None) or (left is not None and right is not None and left>right):raise ValueError('Ordered coupling bounds required')
        couplings.append((name,coefficients,left,right))
        if right is not None:add('coupling:'+name+':upper',(0,)*4,(0,0),coefficients,right)
        if left is not None:add('coupling:'+name+':lower',(0,)*4,(0,0),tuple(-v for v in coefficients),-left)
    for axis,interval in enumerate(bases):
        if interval is None:continue
        unit=[F(0)]*2;unit[axis]=1
        upper_index=len(rows);add('baseline:'+str(axis)+':upper',(0,)*4,unit,(0,)*m,interval[1])
        lower_index=len(rows);add('baseline:'+str(axis)+':lower',(0,)*4,tuple(-v for v in unit),(0,)*m,-interval[0])
        if repair[axis] is None:repair[axis]=(lower_index,upper_index)
    return dict(schema=SCHEMA+'.problem',row_ids=ids,row_keys=keys,features=f,lower_rows=lo,upper_rows=hi,values=y,
        distance_interval=distance,amplitude_intervals=amps,product_vertices=vertices,
        sample_count=sample_count,axis_rms=eta,baseline_intervals=bases,row_constraints=tuple(couplings),
        inequalities=tuple(rows),baseline_repair_rows=tuple(repair),
        feature_source_binding_verified=False,coupling_source_binding_verified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False)


def _problem(p):
    actual=coupled_profile_problem(p['row_ids'],p['row_keys'],p['features'],p['lower_rows'],p['upper_rows'],p['values'],
        distance_interval=p['distance_interval'],amplitude_intervals=p['amplitude_intervals'],sample_count=p['sample_count'],
        axis_rms=p['axis_rms'],row_constraints=p['row_constraints'],baseline_intervals=p['baseline_intervals'])
    if actual!=p or _digest(actual)!=_digest(p):raise ValueError('Problem differs from fresh declaration')
    return actual


def _scope():
    return dict(feature_source_binding_verified=False,coupling_source_binding_verified=False,
        actual_optical_exclusion_proved=False,physical_existence_proved=False,full18_recovery_proved=False)


def certify_coupled_dual(problem,multipliers,*,profile_threshold=0):
    """Exact weak dual with product residual support and ONE combined row dual.

    For each inequality C*x+G*B+A*F<=b, alpha>=0 and G^Talpha=0 imply
    lambda*F <= alpha*b + support_product(-C^Talpha), lambda=A^Talpha.
    This remains valid for singular/empty/zero-noise declared relaxations.
    """
    p=_problem(problem);alpha=tuple(map(_q,multipliers));threshold=_q(profile_threshold)
    if len(alpha)!=len(p['inequalities']) or min(alpha,default=F(0))<0 or threshold<0:raise ValueError('Aligned nonnegative multipliers and profile threshold required')
    def combine(key,length):return tuple(sum((v*r[key][i] for v,r in zip(alpha,p['inequalities'])),F(0)) for i in range(length))
    baseline=combine('baseline_coefficients',2)
    if baseline!=(0,0):raise ValueError('Unbounded baseline coefficients must cancel exactly')
    coefficients=combine('product_coefficients',4);weights=combine('row_coefficients',len(p['row_ids']))
    rhs=sum((v*r['rhs'] for v,r in zip(alpha,p['inequalities'])),F(0))
    corner_values=tuple(-sum(c*x for c,x in zip(coefficients,vertex)) for vertex in p['product_vertices'])
    bound=rhs+max(corner_values);pairing=sum(w*y for w,y in zip(weights,p['values']));gap=pairing-bound
    noise=tuple(p['sample_count']*(p['axis_rms'][axis]+threshold)**2*
        sum((w*w for w,(_,a) in zip(weights,p['row_keys']) if a==axis),F(0)) for axis in (0,1))
    excluded=_strict_radical_sum(gap,*noise)
    return _finish(dict(schema=SCHEMA+'.dual',problem_sha256=_digest(p),multipliers=alpha,profile_threshold=threshold,
        row_ids=p['row_ids'],row_weights=weights,baseline_coefficients=baseline,product_coefficients=coefficients,
        weighted_rhs=rhs,product_corner_supports=corner_values,support_upper=bound,data_pairing=pairing,gap=gap,
        separate_axis_noise_squared=noise,status='relaxation_excluded' if excluded else 'unresolved',
        relaxation_excluded=excluded,profile_strict_lower_bound=threshold if excluded else None,
        linear_relaxation_empty_proved=all(w==0 for w in weights) and bound<0,
        one_shared_original_RMS_budget_per_axis=True,exact_optimality_proved=False,**_scope()))


def verify_coupled_dual(problem,certificate,*,profile_threshold=0):
    try:
        actual=certify_coupled_dual(problem,certificate['multipliers'],profile_threshold=profile_threshold)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def certify_relaxed_witness(problem,products,baselines,fitted,*,profile_slack=0):
    """Exact primal bound for the DECLARED relaxation, never physical existence."""
    p=_problem(problem);x=tuple(map(_q,products));B=tuple(map(_q,baselines));f=tuple(map(_q,fitted));slack=_q(profile_slack)
    if len(x)!=4 or len(B)!=2 or len(f)!=len(p['row_ids']) or slack<0:raise ValueError('Aligned exact primal point and nonnegative profile slack required')
    feasible=p['distance_interval'][0]<=x[0]<=p['distance_interval'][1] and all(lo*x[0]<=r<=hi*x[0] for r,(lo,hi) in zip(x[1:],p['amplitude_intervals']))
    linear=tuple(sum(a*v for a,v in zip(r['product_coefficients'],x))+sum(a*v for a,v in zip(r['baseline_coefficients'],B))+
                 sum(a*v for a,v in zip(r['row_coefficients'],f))-r['rhs'] for r in p['inequalities'])
    errors=tuple(sum(((v-y)**2 for v,y,(_,a) in zip(f,p['values'],p['row_keys']) if a==axis),F(0)) for axis in (0,1))
    budgets=tuple(p['sample_count']*(eta+slack)**2 for eta in p['axis_rms'])
    valid=feasible and max(linear,default=F(0))<=0 and all(e<=b for e,b in zip(errors,budgets))
    return _finish(dict(schema=SCHEMA+'.primal',problem_sha256=_digest(p),products=x,baselines=B,fitted=f,profile_slack=slack,
        product_membership_verified=feasible,linear_residuals=linear,separate_axis_squared_errors=errors,separate_axis_squared_budgets=budgets,
        status='relaxation_upper_bound' if valid else 'unresolved',relaxation_witness_verified=valid,
        relaxation_compatible=valid and slack==0,profile_upper_bound=slack if valid else None,**_scope()))


def verify_relaxed_witness(problem,certificate,*,profile_slack=0):
    try:
        actual=certify_relaxed_witness(problem,certificate['products'],certificate['baselines'],certificate['fitted'],profile_slack=profile_slack)
        return actual==certificate and _digest(actual)==_digest(certificate)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def coupled_dual_lp(problem,*,profile_threshold=0,sqrt_bits=64,max_variables=10000,max_constraints=10000,max_nonzeros=2000000):
    """Sparse conservative proposal LP over shared inequality multipliers.

    Exact SOCP separation is complete in theory; this infinity-norm noise
    majorant is merely a practical proposal and is not claimed complete.
    """
    p=_problem(problem);threshold=_q(profile_threshold)
    if threshold<0:raise ValueError('Nonnegative profile threshold required')
    for v in (sqrt_bits,max_variables,max_constraints,max_nonzeros):
        if type(v) is not int or v<0:raise ValueError('Nonnegative integer caps required')
    if sqrt_bits>4096:raise ValueError('Root precision cap exceeded')
    m=len(p['row_ids']);r=len(p['inequalities']);n=r+4;counts=tuple(sum(a==axis for _,a in p['row_keys']) for axis in (0,1))
    out=dict(schema=SCHEMA+'.lp',status='unresolved',reason=None,problem_sha256=_digest(p),variable_count=n,
        settings=dict(profile_threshold=threshold,sqrt_bits=sqrt_bits,max_variables=max_variables,max_constraints=max_constraints,max_nonzeros=max_nonzeros))
    if n>max_variables or 2*m+20>max_constraints or (2*m+20)*(r+4)>max_nonzeros:return dict(out,reason='lp_resource_limit')
    noise=tuple((p['axis_rms'][a]+threshold)*_sqrt_upper(F(p['sample_count']*counts[a]),sqrt_bits) for a in (0,1))
    rows=[];rhs=[]
    def add(entries,bound=0):
        packed={}
        for i,v in entries:packed[i]=packed.get(i,F(0))+F(v)
        rows.append(tuple((i,v) for i,v in sorted(packed.items()) if v));rhs.append(F(bound))
    for i,(_,axis) in enumerate(p['row_keys']):
        column=tuple((j,row['row_coefficients'][i]) for j,row in enumerate(p['inequalities']))
        add(column+((r+axis,-1),));add(tuple((j,-v) for j,v in column)+((r+axis,-1),))
    for vertex in p['product_vertices']:
        add(tuple((j,-sum(c*x for c,x in zip(row['product_coefficients'],vertex))) for j,row in enumerate(p['inequalities']))+((r+2,-1),))
    add(tuple((j,1) for j in range(r)),1)
    add(tuple((j,row['rhs']-sum(a*y for a,y in zip(row['row_coefficients'],p['values']))) for j,row in enumerate(p['inequalities']))+
        ((r,noise[0]),(r+1,noise[1]),(r+2,1),(r+3,1)))
    equalities=tuple(tuple((j,row['baseline_coefficients'][a]) for j,row in enumerate(p['inequalities']) if row['baseline_coefficients'][a]) for a in (0,1))
    equalities=tuple(v for v in equalities if v)
    maximum=max((abs(v) for row in p['inequalities'] for v in row['row_coefficients']),default=F(0))
    return dict(out,status='ready',rows=tuple(rows),rhs=tuple(rhs),equality_rows=equalities,equality_rhs=(F(0),)*len(equalities),
        bounds=((F(0),None),)*r+((F(0),maximum),)*2+((None,None),)*2,objective_index=r+3,multiplier_count=r,
        conservative_noise_coefficients=noise,inequality_count=len(rows),equality_count=len(equalities))


def _repair(p,raw,bits):
    raw=tuple(raw);r=len(p['inequalities'])
    if len(raw)<r:raise ValueError('Missing proposed multipliers')
    scale=1<<bits;alpha=[]
    for v in raw[:r]:
        if type(v) is bool:raise ValueError('Boolean proposed multiplier')
        if type(v) in (int,F):v=F(v)
        else:
            v=float(v)
            if not isfinite(v):raise ValueError('Nonfinite proposed multiplier')
            v=F(v)
        alpha.append(max(F(0),F(round(v*scale),scale)))
    for axis in (0,1):
        coefficient=sum(v*row['baseline_coefficients'][axis] for v,row in zip(alpha,p['inequalities']))
        if coefficient:
            pair=p['baseline_repair_rows'][axis]
            if pair is None:raise ValueError('No exact baseline repair row')
            # pair[0] has baseline coefficient -1; pair[1] has +1.
            alpha[pair[0] if coefficient>0 else pair[1]]+=abs(coefficient)
    mass=sum(alpha,F(0))
    if mass>1:alpha=[v/mass for v in alpha]
    return tuple(alpha)


def propose_coupled_dual(problem,*,profile_threshold=0,weight_bits=40,sqrt_bits=64,time_limit=10,
        max_variables=10000,max_constraints=10000,max_nonzeros=2000000,proposer=None):
    p=_problem(problem)
    if type(weight_bits) is not int or not 0<=weight_bits<=4096:raise ValueError('Bounded integer rounding precision required')
    if type(time_limit) not in (int,float) or not isfinite(time_limit) or time_limit<=0:raise ValueError('Positive finite time limit required')
    lp=coupled_dual_lp(p,profile_threshold=profile_threshold,sqrt_bits=sqrt_bits,max_variables=max_variables,max_constraints=max_constraints,max_nonzeros=max_nonzeros)
    out=dict(schema=SCHEMA+'.proposal',status='unresolved',reason=lp['reason'],lp=lp,multipliers=None,certificate=None,
        solver_status=None,finite_proposal_complete=False,**_scope())
    if lp['status']!='ready':return out
    try:
        if proposer is None:
            from .shared_scenario_dual_v19_2026_09_27 import _default_proposer
            result=_default_proposer(lp,time_limit)
        else:result=proposer(lp)
        if type(result) is not dict or result.get('x') is None:return dict(out,reason='no_solver_vector')
        alpha=_repair(p,result['x'],weight_bits)
        certificate=certify_coupled_dual(p,alpha,profile_threshold=profile_threshold)
        out.update(status=certificate['status'],reason='exact_shared_RMS_gap' if certificate['relaxation_excluded'] else 'no_strict_verified_gap',
            multipliers=alpha,certificate=certificate,solver_status=str(result.get('status','unspecified')))
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError,RuntimeError,ImportError) as error:out['reason']='proposal_unresolved: '+str(error)
    return out
