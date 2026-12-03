"""Independent rational alias-energy audit; no optical imports or values."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import alias_energy_quotient_v15_2026_09_27 as k

ZERO=(F(0),F(0))
ONE=(F(1),F(0))
def add(a,b):return (a[0]+b[0],a[1]+b[1])
def sub(a,b):return (a[0]-b[0],a[1]-b[1])
def mul(a,b):return (a[0]*b[0]-a[1]*b[1],a[0]*b[1]+a[1]*b[0])
def conj(a):return (a[0],-a[1])
def norm(a):return a[0]*a[0]+a[1]*a[1]
def scale(a,t):return (a[0]*t,a[1]*t)
def power(a,n):
    if n<0:a=conj(a);n=-n
    result=ONE
    for _ in range(n):result=mul(result,a)
    return result
def point(a):
    if type(a) in (int,F):a=(F(a),F(0))
    return ((a[0],a[0]),(a[1],a[1]))
def csums(xs):
    result=ZERO
    for x in xs:result=add(result,x)
    return result
def qweight(m):return F(m[0]*m[0]+3*m[1]*m[1]+5*m[2]*m[2])


def main():
    checks=[]
    def check(name,ok):
        assert ok,name
        checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    labels=tuple(m for m in product(range(-2,3),repeat=3) if sum(map(abs,m))<=2)
    args=dict(offset=(0,0,0),directions=((1,),(1,),(2,)),energy_weights=(1,3,5))
    p=k.alias_projection(labels,**args)
    classes=p['classes'];by_mode={m:i for i,c in enumerate(classes) for m in c['members']}
    check('distinct rational chart compiles',p['status']=='compiled_symbolic_quotient')
    check('generic projection replay',k.verify_alias_projection(p))
    check('all classes independently reconstructed by integer linear form',all(
        c['character_directions']==(F(m[0]+m[1]+2*m[2]),) for c in classes for m in c['members']))
    check('exact class membership partition preserved',sorted(m for c in classes for m in c['members'])==sorted(labels))
    check('three generator identities retained in unknown ordering',by_mode[(1,0,0)]==by_mode[(0,1,0)]!=by_mode[(0,0,1)])
    check('DC collisions retain nuisance coefficients',len(classes[by_mode[k.ORIGIN]]['nuisance_modes'])>0)
    check('independent nuisance weights and reciprocal sums',all(c['nuisance_weights']==tuple(qweight(m) for m in c['nuisance_modes']) and c['inverse_weight_sum']==sum((1/qweight(m) for m in c['nuisance_modes']),F(0)) for c in classes))

    # Verify the minimizing lift and the exact orthogonal decomposition of
    # energy for arbitrary zero-sum perturbations, not only a feasibility test.
    decomposition_cases=0
    for seed in range(1,9):
        sums=tuple((F(seed+i,13),F(2*seed-i,17)) if c['nuisance_modes'] else ZERO for i,c in enumerate(classes))
        cert=k.minimum_alias_energy(p,sums);coef=dict(cert['minimizing_nuisance_coefficients'])
        check('minimum lift has correct class sums '+str(seed),all(csums(coef[m] for m in c['nuisance_modes'])==z for c,z in zip(classes,sums)))
        energy=sum((qweight(m)*norm(z) for m,z in coef.items()),F(0))
        check('minimum objective independently matches '+str(seed),energy==cert['minimum_energy']==sum((norm(z)/c['inverse_weight_sum'] for c,z in zip(classes,sums) if c['inverse_weight_sum']),F(0)))
        changed=dict(coef);extra=F(0)
        for c in classes:
            ms=c['nuisance_modes']
            if len(ms)<2:continue
            shifts=[(F(seed+j,19),F(seed-j,23)) for j in range(len(ms)-1)]
            shifts.append(scale(csums(shifts),-1))
            for m,t in zip(ms,shifts):changed[m]=add(changed[m],t);extra+=qweight(m)*norm(t)
            decomposition_cases+=1
        changed_energy=sum((qweight(m)*norm(z) for m,z in changed.items()),F(0))
        assert changed_energy==energy+extra and all(csums(changed[m] for m in c['nuisance_modes'])==z for c,z in zip(classes,sums))
    check('zero-sum perturbations satisfy exact Pythagorean energy identity',decomposition_cases>0)

    target=by_mode[(1,0,0)];H=classes[target]['inverse_weight_sum']
    assert H>0
    rectangles=[None]*len(classes);rectangles[target]=point(0)
    magnitudes=((F(2),F(2)),(F(2),F(2)),(F(0),F(0)))
    cover=k.signed_generator_cover(p,rectangles,magnitudes,energy_upper=0)
    check('opposite signs survive an exactly canceled class',set(cover['retained_sign_sectors'])=={s for s in product((-1,1),repeat=3) if s[0]!=s[1]})
    check('zero third generator is in both closed sectors',{s[2] for s in cover['retained_sign_sectors']}=={-1,1})
    check('candidate union fresh replay',k.verify_signed_generator_cover(p,rectangles,magnitudes,cover,energy_upper=0))
    none=[None]*len(classes)
    check('unknown statistics retain all eight sectors',len(k.signed_generator_cover(p,none,magnitudes,energy_upper=0)['retained_sign_sectors'])==8)
    empty=k.alias_projection((k.ORIGIN,)+k.GENERATORS,**args)
    missing=[ZERO]*len(empty['classes']);missing[0]=(F(1),F(0))
    check('empty nuisance class refuses nonzero fixed sum',k.minimum_alias_energy(empty,missing)['status']=='infeasible_relaxed_sums')
    a=k.same_sign_class_cap(p,target,(1,1,-1),class_without_dc_amplitude_upper=0,energy_upper=H)
    check('same-sign sum uses shared energy and exact square root',a['nuisance_amplitude_upper']==H and a['generator_magnitude_sum_upper']==H/F(19,20))
    check('distance-sine conversion uses common positive distance',a['distance_times_sine_sum_upper']==F(400,3)*H/F(19,20))
    check('mixed sign cap never bounds canceled magnitudes',k.same_sign_class_cap(p,target,(1,-1,1),class_without_dc_amplitude_upper=0,energy_upper=0)['status']=='unresolved')
    check('absent DC-adjusted magnitude cap remains unresolved',k.same_sign_class_cap(p,target,(1,1,1),class_without_dc_amplitude_upper=None,energy_upper=0)['status']=='unresolved')

    # Unequal generator phases represented by rational unit scalars strictly
    # inside the native sector. Generate generic coefficient tuples, not optics.
    phase=(F(99,101),F(20,101));sector_cases=0
    for signs in product((-1,1),repeat=3):
        mags=(F(2,3),F(5,7),F(0))
        generator=tuple(scale(phase,sgn*g) for sgn,g in zip(signs,mags))
        nuisance={m:(F(sum(m)+2,31),F(m[0]-m[2],37)) for m in labels if m not in (k.ORIGIN,*k.GENERATORS)}
        B=sum((qweight(m)*norm(z) for m,z in nuisance.items()),F(0));dc=(F(7,11),-F(2,13))
        data=[]
        for c in classes:
            total=csums(nuisance[m] for m in c['nuisance_modes'])
            total=add(total,csums(generator[j] for j in c['generators']))
            if c['contains_dc']:total=add(total,dc)
            data.append(point(total))
        feasible=k.signed_generator_cover(p,data,tuple((g,g) for g in mags),energy_upper=B,dc_rectangle=point(dc))
        assert signs in feasible['retained_sign_sectors'];sector_cases+=1
    check('all eight true signed generic coefficient tuples retained',sector_cases==8)

    # Non-root-of-unity rational characters, with full200 original functional
    # length. A separate direct-power engine reconstructs each moment.
    z=(F(3,5),F(4,5));characters=(z,z,power(z,2))
    w=tuple((F((j%5)-2,600),F((j%3)-1,700)) for j in range(200))
    coefficients={m:(F(sum((i+1)*v for i,v in enumerate(m)),100),F(m[0]-m[1],130)) for m in labels}
    coefficients[k.ORIGIN]=(F(9,7),-F(3,11))
    node={m:power(z,m[0]+m[1]+2*m[2]) for m in labels}
    moment={m:csums(mul(conj(weight),power(node[m],t)) for t,weight in enumerate(w)) for m in labels}
    statistic=csums(mul(moment[m],coef) for m,coef in coefficients.items())
    B=sum((qweight(m)*norm(coef) for m,coef in coefficients.items() if m not in (k.ORIGIN,*k.GENERATORS)),F(0))
    generators=tuple(point(coefficients[m]) for m in k.GENERATORS)
    kw=dict(energy_upper=B,error_norm_upper=0,dc_rectangle=point(coefficients[k.ORIGIN]),bits=96)
    dual=k.finite_grid_dual_gate(p,characters,w,point(statistic),generators,**kw)
    check('nonperiodic rational-unit full200 gate retains true polynomial',dual['status']=='retained')
    check('all200 moments independently rebuilt',dual['class_functional_values']==tuple(moment[c['members'][0]] for c in classes))
    kernel=sum((norm(moment[m])/qweight(m) for m in labels if m not in (k.ORIGIN,*k.GENERATORS)),F(0))
    check('alias kernel equals independent original-label sum',kernel==dual['alias_kernel'])
    check('outward coefficient radius independently squares above bound',dual['coefficient_radius_upper']**2>=B*kernel)
    check('full200 gate fresh exact replay',k.verify_finite_grid_dual_gate(p,characters,w,point(statistic),generators,dual,**kw))
    check('actual chart and optical data provenance remain unverified',not dual['source_binding_verified'] and not dual['optical_frequency_assignment_verified'] and not dual['actual_optical_exclusion_proved'])

    unitrow=(ONE,)+(ZERO,)*199;G=(point(0),)*3
    equality=k.finite_grid_dual_gate(p,characters,unitrow,point(F(1,3)),G,energy_upper=0,error_norm_upper=F(1,3),dc_rectangle=point(0))
    strict=k.finite_grid_dual_gate(p,characters,unitrow,point(F(1,3)+F(1,100)),G,energy_upper=0,error_norm_upper=F(1,3),dc_rectangle=point(0))
    check('strict comparison retains exact error boundary',equality['status']=='retained' and equality['squared_strict_margin']==0)
    check('strict positive margin excludes only coefficient relaxation',strict['status']=='conditional_exclusion' and strict['squared_strict_margin']>0 and not strict['actual_optical_exclusion_proved'])
    check('uncanceled unknown DC refuses',k.finite_grid_dual_gate(p,characters,unitrow,point(1),G,energy_upper=0,error_norm_upper=0)['status']=='unresolved')
    check('grouping incompatible with characters refuses',k.finite_grid_dual_gate(p,(z,conj(z),power(z,2)),unitrow,point(1),G,energy_upper=0,error_norm_upper=0,dc_rectangle=point(0))['status']=='unresolved')
    check('exhausted functional work retains unresolved branch',k.finite_grid_dual_gate(p,characters,unitrow,point(1),G,energy_upper=0,error_norm_upper=0,max_operations=0)['status']=='unresolved')
    check('shortened original grid refused',refuses(lambda:k.finite_grid_dual_gate(p,characters,unitrow[:-1],point(1),G,energy_upper=0,error_norm_upper=0)))
    check('nonunit characters refused',refuses(lambda:k.finite_grid_dual_gate(p,((1,1),z,power(z,2)),unitrow,point(1),G,energy_upper=0,error_norm_upper=0)))
    check('negative energy refused',refuses(lambda:k.signed_generator_cover(p,none,magnitudes,energy_upper=-1)))
    check('zero energy weight refused',refuses(lambda:k.alias_projection(labels,**dict(args,energy_weights=(1,0,1)))) )
    check('finite label cap yields unresolved projection',k.alias_projection(labels,**args,max_labels=2)['status']=='unresolved')
    check('duplicate labels refused',refuses(lambda:k.alias_projection(labels+(labels[0],),**args)))
    for name,value in (('additional_aliases_allowed',1),('source_binding_verified',True)):
        bad=deepcopy(p);bad[name]=value
        check('typed/context corruption refused '+name,not k.verify_alias_projection(bad))
    bad=deepcopy(dual);bad['alias_kernel']+=1
    check('altered original-label kernel rejected',not k.verify_finite_grid_dual_gate(p,characters,w,point(statistic),generators,bad,**kw))
    bad=deepcopy(cover);bad['retained_sign_sectors']=()
    check('deleted compatible branches rejected',not k.verify_signed_generator_cover(p,rectangles,magnitudes,bad,energy_upper=0))
    check('native phase rational sector constants independent',F(2329,2450)>F(19,20) and 1-F(11,35)**2/2==F(2329,2450) and F(22,7)/10==F(11,35))
    check('two-axis RMS to complex200 norm has exact factor20',2*200==20**2)

    paths=('risley_lattice/alias_energy_quotient_v15_2026_09_27.py',
        'paper/ALIAS_ENERGY_QUOTIENT_V15_2026_09_27.md',
        'experiments/alias_energy_quotient_v15_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/alias_energy_quotient_v15.json',
        'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md',
        'risley_lattice/model.py','reverse_problem_v2/core.py',
        'paper/ALIAS_ENERGY_QUOTIENT_INDEPENDENT_AUDIT_V15_2026_09_27.md',
        'experiments/alias_energy_quotient_independent_audit_v15_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        independent_energy_decompositions=decomposition_cases,true_sign_sector_cases=sector_cases,
        rational_unit_functional_length=200,rational_unit_has_nonzero_real_and_imaginary_parts=True,
        optical_states=0,optical_records=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        source_binding_verified=False,full18_inverse_proved=False,
        source_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths})
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/alias_energy_quotient_independent_audit_v15.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),energy_decompositions=decomposition_cases,sign_sectors=sector_cases)))


if __name__=='__main__':main()
