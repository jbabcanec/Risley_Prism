"""Generic exact alias projection of a generator-conditioned coefficient ellipsoid.

No optical evaluator or sampling matrix is imported. A frequency chart declares
N/20 = offset + directions*xi. Equal characters are grouped identically for
every xi; additional aliases at special xi remain possible. Physical source,
class-statistic and remainder provenance are separate unverified obligations.
"""
from fractions import Fraction as F
from itertools import product
from .partial_generator_catalog_v14_2026_09_27 import _q, _digest, sqrt_upper

ORIGIN=(0,0,0)
GENERATORS=((1,0,0),(0,1,0),(0,0,1))
PHASE_COS_LOWER=F(19,20)
PHASE_SIN_UPPER=F(11,35)


def _pair(pair):
    if type(pair) not in (tuple,list) or len(pair)!=2:
        raise ValueError('interval pair required')
    lo,hi=map(_q,pair)
    if lo>hi:raise ValueError('reversed interval')
    return (lo,hi)


def _rect(rect):
    if type(rect) not in (tuple,list) or len(rect)!=2:
        raise ValueError('real and imaginary intervals required')
    return tuple(_pair(pair) for pair in rect)


def _z(value):
    if type(value) in (int,F):return (_q(value),F(0))
    if type(value) not in (tuple,list) or len(value)!=2:
        raise ValueError('rational complex scalar required')
    return tuple(map(_q,value))


def _finish(result):
    result['certificate_sha256']=_digest(result)
    return result


def alias_projection(labels, *, offset, directions, energy_weights=(1,1,1),
                     sample_count=200, sample_rate=20, max_labels=10000):
    """Compile symbolic equal-character groups, not optical numerical columns."""
    if type(labels) not in (tuple,list) or not labels:
        raise ValueError('nonempty finite label sequence required')
    modes=[]
    for mode in labels:
        if type(mode) not in (tuple,list) or len(mode)!=3 or any(type(v) is not int for v in mode):
            raise ValueError('three integer coordinates per mode required')
        modes.append(tuple(mode))
    if len(set(modes))!=len(modes):raise ValueError('duplicate mode')
    modes=tuple(sorted(modes))
    if not {ORIGIN,*GENERATORS}<=set(modes):
        raise ValueError('DC and all three generator labels must be retained')
    b=tuple(map(_q,offset)); B=tuple(tuple(map(_q,row)) for row in directions)
    weights=tuple(map(_q,energy_weights));fs=_q(sample_rate)
    if len(b)!=3 or len(B)!=3 or len({len(row) for row in B})!=1:
        raise ValueError('three chart rows with equal column counts required')
    if len(weights)!=3 or min(weights)<=0:
        raise ValueError('strictly positive derivative-energy weights required')
    if type(sample_count) is not int or sample_count<1 or fs<=0:
        raise ValueError('positive exact grid declaration required')
    if type(max_labels) is not int or max_labels<0:
        raise ValueError('nonnegative label cap required')
    context=dict(labels=modes,offset=b,directions=B,energy_weights=weights,
                 sample_count=sample_count,sample_rate=fs,max_labels=max_labels)
    result=dict(schema='alias-energy-projection-v15',context=context,
                context_sha256=_digest(context),source_binding_verified=False,
                numerical_optical_columns_evaluated=False,additional_aliases_allowed=True,
                coefficient_relaxation_only=True)
    if len(modes)>max_labels:
        return _finish(dict(result,status='unresolved',reason='label resource cap; original branch retained',classes=None))
    grouped={}
    for mode in modes:
        key=(sum(F(v)*q for v,q in zip(mode,b))%1,
             tuple(sum(F(mode[i])*B[i][j] for i in range(3)) for j in range(len(B[0]))))
        grouped.setdefault(key,[]).append(mode)
    classes=[]
    for key in sorted(grouped):
        members=tuple(grouped[key]); nuisance=tuple(m for m in members if m not in (ORIGIN,*GENERATORS))
        q=tuple(sum(weights[j]*m[j]*m[j] for j in range(3)) for m in nuisance)
        assert all(v>0 for v in q)
        classes.append(dict(character_offset=key[0],character_directions=key[1],members=members,
                            generators=tuple(j for j,m in enumerate(GENERATORS) if m in members),
                            contains_dc=ORIGIN in members,nuisance_modes=nuisance,
                            nuisance_weights=q,inverse_weight_sum=sum((1/v for v in q),F(0))))
    result.update(status='compiled_symbolic_quotient',classes=tuple(classes),
                  grouping_is_complete_for_all_chart_points=False,
                  reason='equal symbolic characters grouped; no distinct-column or recovery assertion')
    return _finish(result)


def verify_alias_projection(projection):
    try:
        c=projection['context'];expected=alias_projection(c['labels'],**{key:value for key,value in c.items() if key!='labels'})
        return projection==expected and _digest(projection)==_digest(expected)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def _ready(projection):
    if not verify_alias_projection(projection) or projection['status']!='compiled_symbolic_quotient':
        raise ValueError('fresh ready symbolic alias projection required')
    return projection['classes']


def minimum_alias_energy(projection, residual_class_sums):
    """Exact minimum weighted coefficient energy for fixed complex class sums.

    Zero inverse-weight classes require a zero nuisance sum. The optimizer is
    a witness only in the relaxed coefficient ellipsoid, not an optical system.
    """
    classes=_ready(projection); h=tuple(map(_z,residual_class_sums))
    if len(h)!=len(classes):raise ValueError('one residual sum per class required')
    result=dict(schema='minimum-alias-energy-v15',projection_sha256=projection['certificate_sha256'],
                residual_class_sums=h,source_binding_verified=False,optical_realizability_proved=False)
    if any(not c['inverse_weight_sum'] and z!=(F(0),F(0)) for c,z in zip(classes,h)):
        return _finish(dict(result,status='infeasible_relaxed_sums',reason='nonzero sum in empty nuisance class'))
    coefficients=[];energy=F(0)
    for c,z in zip(classes,h):
        H=c['inverse_weight_sum']
        if not H:continue
        energy+=(z[0]*z[0]+z[1]*z[1])/H
        for mode,Q in zip(c['nuisance_modes'],c['nuisance_weights']):
            coefficients.append((mode,(z[0]/(H*Q),z[1]/(H*Q))))
    return _finish(dict(result,status='exact_relaxed_minimum',minimum_energy=energy,
                        minimizing_nuisance_coefficients=tuple(coefficients)))


def _subtract_rect(left,right):
    return tuple((a[0]-b[1],a[1]-b[0]) for a,b in zip(left,right))


def _norm_lower(rect):
    return sum(max(F(0),lo,-hi)**2 for lo,hi in rect)


def signed_generator_cover(projection, class_sum_rectangles, magnitude_intervals,
                           *, energy_upper, dc_rectangle=None):
    """Retain all eight closed wedge-sign sectors compatible with a relaxation.

    None class rectangles are unobserved, not zero. Unknown DC skips its class.
    Magnitude bounds and class rectangles must be separately source certified.
    All native phase offsets remain free inside +/-18 degrees.
    """
    classes=_ready(projection)
    sums=tuple(None if r is None else _rect(r) for r in class_sum_rectangles)
    g=tuple(_pair(pair) for pair in magnitude_intervals)
    budget=_q(energy_upper);dc=None if dc_rectangle is None else _rect(dc_rectangle)
    if len(sums)!=len(classes) or len(g)!=3 or any(lo<0 for lo,hi in g) or budget<0:
        raise ValueError('class dimensions, three nonnegative magnitudes and nonnegative energy required')
    branches=[]
    for signs in product((-1,1),repeat=3):
        generator=[]
        for sign,(lo,hi) in zip(signs,g):
            real=(PHASE_COS_LOWER*lo,hi) if sign==1 else (-hi,-PHASE_COS_LOWER*lo)
            generator.append((real,(-PHASE_SIN_UPPER*hi,PHASE_SIN_UPPER*hi)))
        lower=F(0);impossible=False;rows=[]
        for index,(c,S) in enumerate(zip(classes,sums)):
            if S is None or (c['contains_dc'] and dc is None):
                rows.append(dict(class_index=index,status='unobserved_or_unbounded_dc',energy_lower=F(0)))
                continue
            residual=S
            if c['contains_dc']:residual=_subtract_rect(residual,dc)
            for j in c['generators']:residual=_subtract_rect(residual,generator[j])
            r2=_norm_lower(residual);H=c['inverse_weight_sum']
            if H:
                cost=r2/H;lower+=cost
            else:
                cost=F(0);impossible=impossible or r2>0
            rows.append(dict(class_index=index,status='checked',residual_rectangle=residual,
                             squared_modulus_lower=r2,energy_lower=cost,empty_nuisance_conflict=not H and r2>0))
        branches.append(dict(wedge_signs=signs,energy_lower=lower,
                             status='excluded_relaxation' if impossible or lower>budget else 'retained',
                             class_checks=tuple(rows)))
    retained=tuple(b['wedge_signs'] for b in branches if b['status']=='retained')
    return _finish(dict(schema='signed-alias-generator-cover-v15',projection_sha256=projection['certificate_sha256'],
        class_sum_rectangles=sums,magnitude_intervals=g,energy_upper=budget,dc_rectangle=dc,
        branches=tuple(branches),retained_sign_sectors=retained,
        status='conditional_exclusion' if not retained else 'conditional_candidate_cover',
        native_phase_degrees=(-18,18),phase_cos_lower=PHASE_COS_LOWER,phase_sin_upper=PHASE_SIN_UPPER,
        zero_wedges_retained_in_closed_sectors=True,physical_prism_order_retained=True,
        all18_unknown_coordinates_retained=True,source_binding_verified=False,
        actual_optical_exclusion_proved=False))


def same_sign_class_cap(projection,class_index,wedge_signs,*,class_without_dc_amplitude_upper,
                        energy_upper,bits=64):
    """Bound the SUM of generator magnitudes only in a common-sign alias class.

    The class amplitude premise is after subtracting its DC term when present;
    None explicitly refuses an unavailable bound. No individual cancellation is
    ignored. A common positive d gives d*sum|A_j| <= (400/3)*sum g_j.
    """
    classes=_ready(projection)
    if type(class_index) is not int or not 0<=class_index<len(classes):raise ValueError('valid class index required')
    signs=tuple(wedge_signs)
    if len(signs)!=3 or any(type(s) is not int or s not in (-1,1) for s in signs):raise ValueError('three closed wedge signs required')
    cap=None if class_without_dc_amplitude_upper is None else _q(class_without_dc_amplitude_upper)
    budget=_q(energy_upper)
    if (cap is not None and cap<0) or budget<0:raise ValueError('nonnegative bounds required')
    sqrt_upper(0,bits)
    c=classes[class_index];ids=c['generators']
    result=dict(schema='same-sign-alias-cap-v15',projection_sha256=projection['certificate_sha256'],
                class_index=class_index,wedge_signs=signs,class_without_dc_amplitude_upper=cap,
                energy_upper=budget,bits=bits,source_binding_verified=False,
                actual_optical_recovery_proved=False)
    if cap is None or not ids or len({signs[j] for j in ids})!=1:
        return _finish(dict(result,status='unresolved',reason='missing DC-adjusted cap, no generator, or mixed generator signs'))
    nuisance=sqrt_upper(budget*c['inverse_weight_sum'],bits)
    upper=(cap+nuisance)/PHASE_COS_LOWER
    return _finish(dict(result,status='conditional_sum_cap',generator_indices=ids,
                        nuisance_amplitude_upper=nuisance,generator_magnitude_sum_upper=upper,
                        distance_times_sine_sum_upper=F(400,3)*upper,
                        zero_wedges_allowed=True,individual_generator_frequencies_identified=False))


def verify_signed_generator_cover(projection,sums,magnitudes,certificate,**kwargs):
    try:
        expected=signed_generator_cover(projection,sums,magnitudes,**kwargs)
        return certificate==expected and _digest(certificate)==_digest(expected)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def verify_same_sign_class_cap(projection,index,signs,certificate,**kwargs):
    try:
        expected=same_sign_class_cap(projection,index,signs,**kwargs)
        return certificate==expected and _digest(certificate)==_digest(expected)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False


def _mul(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def _add(a,b):return (a[0]+b[0],a[1]+b[1])
def _conj(a):return (a[0],-a[1])
def _square_abs(a):return a[0]*a[0]+a[1]*a[1]


def _power(a,n):
    if n<0:a=_conj(a);n=-n
    answer=(F(1),F(0))
    while n:
        if n%2:answer=_mul(answer,a)
        a=_mul(a,a);n//=2
    return answer


def _scaled(pair,scalar):
    values=(pair[0]*scalar,pair[1]*scalar)
    return (min(values),max(values))


def _multiply_rect(z,rect):
    r0,r1=_scaled(rect[0],z[0]),_scaled(rect[1],-z[1])
    i0,i1=_scaled(rect[0],z[1]),_scaled(rect[1],z[0])
    return ((r0[0]+r1[0],r0[1]+r1[1]),(i0[0]+i1[0],i0[1]+i1[1]))


def finite_grid_dual_gate(projection,base_characters,functional,statistic_rectangle,
                         generator_rectangles,*,energy_upper,error_norm_upper,
                         dc_rectangle=None,bits=64,max_operations=1000000):
    """Recompute a generic exact finite-grid dual; no separation or class inversion.

    Base characters are three supplied rational complex unit scalars, not
    inferred optical frequencies. Every declared grouping is verified at them.
    Statistic encloses w*y. The error norm contains the finite record remainder
    and measurement error exactly once. Optical chart/data provenance is false.
    """
    classes=_ready(projection);characters=tuple(map(_z,base_characters))
    w=tuple(map(_z,functional));S=_rect(statistic_rectangle)
    generators=tuple(map(_rect,generator_rectangles))
    budget,error=map(_q,(energy_upper,error_norm_upper))
    dc=None if dc_rectangle is None else _rect(dc_rectangle)
    if len(characters)!=3 or any(_square_abs(z)!=1 for z in characters):raise ValueError('three exact unit characters required')
    if len(w)!=projection['context']['sample_count'] or len(generators)!=3 or min(budget,error)<0:
        raise ValueError('full declared sample count, three generators and nonnegative budgets required')
    if type(max_operations) is not int or max_operations<0:raise ValueError('nonnegative operation cap required')
    sqrt_upper(0,bits)
    result=dict(schema='finite-grid-alias-energy-dual-v15',projection_sha256=projection['certificate_sha256'],
        base_characters=characters,functional=w,statistic_rectangle=S,generator_rectangles=generators,
        energy_upper=budget,error_norm_upper=error,dc_rectangle=dc,bits=bits,max_operations=max_operations,
        full_declared_grid_retained=True,source_binding_verified=False,optical_frequency_assignment_verified=False,
        actual_optical_exclusion_proved=False)
    work=len(classes)*(len(w)+2)+sum(sum(max(1,abs(x).bit_length()) for x in m) for m in projection['context']['labels'])
    if work>max_operations:
        return _finish(dict(result,status='unresolved',reason='generic character work cap; branch retained'))
    mu=[];alias_ok=True
    for c in classes:
        nodes=[]
        for m in c['members']:
            node=(F(1),F(0))
            for z,power in zip(characters,m):node=_mul(node,_power(z,power))
            nodes.append(node)
        alias_ok=alias_ok and len(set(nodes))==1
        node=nodes[0];value=(F(0),F(0))
        for weight in reversed(w):value=_add(_mul(value,node),_conj(weight))
        mu.append(value)
    if not alias_ok:
        return _finish(dict(result,status='unresolved',reason='declared alias grouping fails for supplied generic characters'))
    residual=S;dc_unknown=False
    for c,value in zip(classes,mu):
        for j in c['generators']:residual=_subtract_rect(residual,_multiply_rect(value,generators[j]))
        if c['contains_dc'] and value!=(F(0),F(0)):
            if dc is None:dc_unknown=True
            else:residual=_subtract_rect(residual,_multiply_rect(value,dc))
    result.update(class_functional_values=tuple(mu),actual_character_grouping_verified=True)
    if dc_unknown:
        return _finish(dict(result,status='unresolved',reason='uncancelled DC has no bound'))
    kernel=sum(c['inverse_weight_sum']*_square_abs(value) for c,value in zip(classes,mu))
    coefficient_radius=sqrt_upper(budget*kernel,bits)
    error_radius=sqrt_upper(sum(_square_abs(z) for z in w),bits)*error
    radius=coefficient_radius+error_radius;lower=_norm_lower(residual)
    return _finish(dict(result,status='conditional_exclusion' if lower>radius*radius else 'retained',
        residual_statistic_rectangle=residual,squared_statistic_lower=lower,
        alias_kernel=kernel,coefficient_radius_upper=coefficient_radius,
        error_radius_upper=error_radius,total_radius_upper=radius,
        squared_strict_margin=lower-radius*radius,
        reason='finite-grid weighted coefficient inequality, without a frame inverse'))


def verify_finite_grid_dual_gate(projection,characters,functional,statistic,generators,certificate,**kwargs):
    try:
        expected=finite_grid_dual_gate(projection,characters,functional,statistic,generators,**kwargs)
        return certificate==expected and _digest(certificate)==_digest(expected)
    except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return False
