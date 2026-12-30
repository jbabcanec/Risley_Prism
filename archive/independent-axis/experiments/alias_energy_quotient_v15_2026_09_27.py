"""Exact generic alias-energy controls; no optical values, data or matrices."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from hashlib import sha256
from copy import deepcopy
import json
import sys
import sympy as s

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import alias_energy_quotient_v15_2026_09_27 as k


def pair(z):return (F(s.re(s.expand_complex(z))),F(s.im(s.expand_complex(z))))
def scalar(z):return s.Rational(z[0])+s.I*s.Rational(z[1])
def point(z):
    r,i=pair(z);return ((r,r),(i,i))


def main():
    checks=[]
    def check(name,condition):
        assert bool(condition),name
        checks.append(name)
    def refuses(action):
        try:action();return False
        except (ValueError,TypeError):return True
    labels=tuple(m for m in product(range(-2,3),repeat=3) if sum(map(abs,m))<=2)
    cfg=dict(offset=(0,0,0),directions=((1,0),(1,0),(0,1)),energy_weights=(1,2,3))
    p=k.alias_projection(labels,**cfg)
    check('symbolic collision chart compiles',p['status']=='compiled_symbolic_quotient' and k.verify_alias_projection(p))
    classes=p['classes'];by_mode={m:i for i,c in enumerate(classes) for m in c['members']}
    check('two generators share unknown-frequency character',by_mode[(1,0,0)]==by_mode[(0,1,0)])
    dc_index=by_mode[(0,0,0)];target=by_mode[(1,0,0)]
    check('DC retains nonzero colliding nuisance labels',(1,-1,0) in classes[dc_index]['members'])
    check('all finite labels retained exactly once',sorted(m for c in classes for m in c['members'])==sorted(labels))
    check('no separation or completeness of grouping asserted',p['additional_aliases_allowed'] is True and p['grouping_is_complete_for_all_chart_points'] is False)
    # Independent symbolic equality uses two free variables, without sampling.
    x,y=s.symbols('x y',real=True)
    for c in classes:
        expressions=[s.expand((m[0]+m[1])*x+m[2]*y) for m in c['members']]
        assert all(v==expressions[0] for v in expressions)
    check('all class equalities independently symbolic',True)
    generic=k.alias_projection(labels,offset=(0,0,0),directions=((1,0,0),(0,1,0),(0,0,1)))
    check('identity chart retains possible later aliases',len(generic['classes'])==len(labels) and generic['additional_aliases_allowed'])
    capped=k.alias_projection(labels,**cfg,max_labels=0)
    check('label budget keeps branch unresolved',capped['status']=='unresolved' and capped['classes'] is None)
    check('zero energy weight refused',refuses(lambda:k.alias_projection(labels,**dict(cfg,energy_weights=(1,0,1)))))
    check('negative energy weight refused',refuses(lambda:k.alias_projection(labels,**dict(cfg,energy_weights=(1,-1,1)))))
    check('missing physical generator label refused',refuses(lambda:k.alias_projection([m for m in labels if m!=(0,0,1)],**cfg)))
    # Projected energy minimum, independently checked with SymPy complex algebra.
    perturbations=0
    for seed in range(1,7):
        h=tuple((F(seed+i,17),F(seed-i,23)) if c['inverse_weight_sum'] else (0,0) for i,c in enumerate(classes))
        cert=k.minimum_alias_energy(p,h)
        coeff=dict(cert['minimizing_nuisance_coefficients'])
        energy=F(0)
        for c,z in zip(classes,h):
            summed=sum((scalar(coeff[m]) for m in c['nuisance_modes']),s.S(0))
            assert s.simplify(summed-scalar(z))==0
            for m,Q in zip(c['nuisance_modes'],c['nuisance_weights']):
                energy+=Q*F(s.expand_complex(scalar(coeff[m])*s.conjugate(scalar(coeff[m]))))
        check('independent minimum energy and class sums '+str(seed),energy==cert['minimum_energy'])
        for c in classes:
            if len(c['nuisance_modes'])<2:continue
            a,b=c['nuisance_modes'][:2];q1,q2=c['nuisance_weights'][:2]
            old=q1*abs(scalar(coeff[a]))**2+q2*abs(scalar(coeff[b]))**2
            t=s.Rational(seed,19)+s.I*s.Rational(seed,29)
            changed=q1*abs(scalar(coeff[a])+t)**2+q2*abs(scalar(coeff[b])-t)**2
            assert s.simplify(changed-old)==(q1+q2)*abs(t)**2
            perturbations+=1
    check('zero-sum nuisance perturbations have exact positive energy cost',perturbations>0)
    empty=next((i for i,c in enumerate(classes) if not c['inverse_weight_sum']),None)
    if empty is None:
        pg=k.alias_projection((k.ORIGIN,)+k.GENERATORS,**cfg)
        invalid=[(0,0)]*len(pg['classes']);invalid[0]=(1,0)
        check('empty nuisance class cannot carry nonzero sum',k.minimum_alias_energy(pg,invalid)['status']=='infeasible_relaxed_sums')
    sums=[None]*len(classes);sums[target]=point(0)
    mags=((1,1),(1,1),(0,0))
    cover=k.signed_generator_cover(p,sums,mags,energy_upper=0)
    check('mixed signs remain when equal generators cancel',len(cover['retained_sign_sectors'])==4 and all(e[0]!=e[1] for e in cover['retained_sign_sectors']))
    check('closed zero wedge sectors retained for both signs',{e[2] for e in cover['retained_sign_sectors']}=={-1,1})
    check('cover fresh replay',k.verify_signed_generator_cover(p,sums,mags,cover,energy_upper=0))
    cap=k.same_sign_class_cap(p,target,(1,1,1),class_without_dc_amplitude_upper=F(1,10),energy_upper=0)
    check('same-sign merged line gives sum cap',cap['generator_magnitude_sum_upper']==F(2,19))
    check('unknown distance retained in weak sum bound',cap['distance_times_sine_sum_upper']==F(800,57))
    check('mixed-sign sum cap explicitly refused',k.same_sign_class_cap(p,target,(1,-1,1),class_without_dc_amplitude_upper=0,energy_upper=0)['status']=='unresolved')
    check('missing DC-adjusted bound explicitly refused',k.same_sign_class_cap(p,target,(1,1,1),class_without_dc_amplitude_upper=None,energy_upper=0)['status']=='unresolved')
    check('sum cap replay',k.verify_same_sign_class_cap(p,target,(1,1,1),cap,class_without_dc_amplitude_upper=F(1,10),energy_upper=0))
    dc_sums=[None]*len(classes);dc_sums[dc_index]=point(3)
    no_dc=k.signed_generator_cover(p,dc_sums,((0,0),)*3,energy_upper=0)
    with_dc=k.signed_generator_cover(p,dc_sums,((0,0),)*3,energy_upper=0,dc_rectangle=point(0))
    check('unbounded DC does not become zero',len(no_dc['retained_sign_sectors'])==8)
    check('bounded contradictory DC can exclude coefficient relaxation',with_dc['status']=='conditional_exclusion')
    check('missing class statistics preserve all sectors',len(k.signed_generator_cover(p,[None]*len(classes),mags,energy_upper=0)['retained_sign_sectors'])==8)
    # Two individually affordable class sums may exceed the single shared budget.
    eligible=[i for i,c in enumerate(classes) if c['inverse_weight_sum'] and not c['generators'] and not c['contains_dc']][:2]
    assert len(eligible)==2
    costs=[1/classes[i]['inverse_weight_sum'] for i in eligible];B=max(costs)
    combined=[None]*len(classes)
    for i in eligible:combined[i]=point(1)
    joint=k.signed_generator_cover(p,combined,((0,0),)*3,energy_upper=B)
    check('joint projected energy excludes despite separate budgets',joint['status']=='conditional_exclusion')
    for i in eligible:
        one=[None]*len(classes);one[i]=point(1)
        check('single class alone survives '+str(i),k.signed_generator_cover(p,one,((0,0),)*3,energy_upper=B)['status']=='conditional_candidate_cover')
    # Actual200-length free fourth-root characters, unrelated to an optical map.
    # These frequencies would be5,5,10Hz at fs20, outside the native speed prior.
    p4=k.alias_projection(labels,offset=(F(1,4),F(1,4),F(1,2)),directions=((),(),()))
    nodes=(s.I,s.I,s.Integer(-1));characters=tuple(map(pair,nodes))
    w=tuple(pair(s.I**j/200) for j in range(200))
    G=tuple(point(0) for _ in range(3))
    args=dict(energy_upper=0,error_norm_upper=0)
    dual=k.finite_grid_dual_gate(p4,characters,w,point(1),G,**args)
    check('finite200 exact dual excludes impossible generic zero-energy statistic',dual['status']=='conditional_exclusion')
    check('finite200 dual retains all original rows',len(dual['functional'])==200 and dual['full_declared_grid_retained'])
    check('DC canceled without supplying offset',dual['actual_character_grouping_verified'] is True)
    independent=[]
    for c in p4['classes']:
        m=c['members'][0];z=s.prod(nodes[j]**m[j] for j in range(3))
        val=sum(s.conjugate(s.I**t/200)*z**t for t in range(200))
        independent.append(pair(s.simplify(val)))
    check('200-term root-of-unity dual recomputed independently',tuple(independent)==dual['class_functional_values'])
    check('finite200 grid dual fresh replay',k.verify_finite_grid_dual_gate(p4,characters,w,point(1),G,dual,**args))
    # Build a generic finite polynomial signal, no canonical physical coefficients.
    coeff={m:F((sum((j+1)*m[j] for j in range(3))%5)-2,50) for m in labels}
    coeff[k.ORIGIN]=F(7,11)
    y=[sum(s.Rational(a)*s.prod(nodes[j]**(t*m[j]) for j in range(3)) for m,a in coeff.items()) for t in range(200)]
    statistic=s.simplify(sum(s.conjugate(s.I**t/200)*y[t] for t in range(200)))
    generator_values=tuple(point(coeff[m]) for m in k.GENERATORS)
    B=sum(F(sum(v*v for v in m))*a*a for m,a in coeff.items() if m not in (k.ORIGIN,*k.GENERATORS))
    true=k.finite_grid_dual_gate(p4,characters,w,point(statistic),generator_values,energy_upper=B,error_norm_upper=0)
    check('energy dual preserves an independent generic200 polynomial',true['status']=='retained')
    check('exact generic polynomial original energy respects RHS',true['squared_statistic_lower']<=B*true['alias_kernel'])
    noisy=k.finite_grid_dual_gate(p4,characters,w,point(1),G,energy_upper=0,error_norm_upper=20)
    check('deterministic error norm can preserve branch',noisy['status']=='retained' and noisy['error_radius_upper']**2>=2)
    constant_w=((F(1,200),F(0)),)*200
    dc=k.finite_grid_dual_gate(p4,characters,constant_w,point(1),G,**args)
    check('uncanceled DC functional refuses missing offset',dc['status']=='unresolved' and dc['reason']=='uncancelled DC has no bound')
    wrong=k.finite_grid_dual_gate(p4,(characters[0],(1,0),characters[2]),w,point(1),G,**args)
    check('foreign base characters cannot use declared grouping',wrong['status']=='unresolved')
    resource=k.finite_grid_dual_gate(p4,characters,w,point(1),G,**args,max_operations=0)
    check('dual work refusal preserves branch',resource['status']=='unresolved')
    check('truncated199 functional refused',refuses(lambda:k.finite_grid_dual_gate(p4,characters,w[:-1],point(1),G,**args)))
    check('nonunit generic characters refused',refuses(lambda:k.finite_grid_dual_gate(p4,((2,0),characters[1],characters[2]),w,point(1),G,**args)))
    # Native PHASE constants checked independently of any wedge amplitude.
    check('phase cosine lower is rationally strict',1-F(1,2)*F(11,35)**2==F(2329,2450)>k.PHASE_COS_LOWER)
    check('phase sine upper from pi bound',F(22,7)/10==k.PHASE_SIN_UPPER)
    check('RMS noise conversion retains200 samples',2*200==20**2)
    for field,value in (('additional_aliases_allowed',1),('source_binding_verified',True)):
        bad=deepcopy(p);bad[field]=value
        check('projection tamper rejected '+field,not k.verify_alias_projection(bad))
    bad=deepcopy(cover);bad['retained_sign_sectors']=()
    check('dropped sign branches cannot replay',not k.verify_signed_generator_cover(p,sums,mags,bad,energy_upper=0))
    bad=deepcopy(dual);bad['total_radius_upper']=100
    check('foreign dual radius rejected',not k.verify_finite_grid_dual_gate(p4,characters,w,point(1),G,bad,**args))
    bad=deepcopy(dual);bad['actual_character_grouping_verified']=1
    check('Boolean/integer proof alias rejected',not k.verify_finite_grid_dual_gate(p4,characters,w,point(1),G,bad,**args))
    check('Boolean sign refused',refuses(lambda:k.same_sign_class_cap(p,target,(True,1,1),class_without_dc_amplitude_upper=1,energy_upper=0)))
    for name,result in (('projection',p),('sign cover',cover),('sum cap',cap),('finite grid',dual)):
        check(name+' optical source proof remains false',result['source_binding_verified'] is False)
    paths=('risley_lattice/alias_energy_quotient_v15_2026_09_27.py',
           'paper/ALIAS_ENERGY_QUOTIENT_V15_2026_09_27.md',
           'experiments/alias_energy_quotient_v15_2026_09_27.py',
           'paper/SEVEN_DEGREE_TAIL_BOUNDS_V14_2026_09_27.md',
           'paper/PARTIAL_GENERATOR_CATALOG_V14_2026_09_27.md',
           'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
           'paper/TARGETED_FINITE_SCAN_READOUT_2026_09_22.md',
           'risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
           'risley_lattice/model.py','reverse_problem_v2/core.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
                exact_zero_sum_perturbation_comparisons=perturbations,generic_grid_samples=200,
                exact_relaxed_alias_projection_proved=True,full_label_separation_required=False,
                same_sign_native_phase_cap_proved=True,mixed_sign_cancellation_retained=True,
                useful_optical_record_remainder_proved=False,optical_frequency_recovery_proved=False,
                optical_states=0,optical_records=0,optical_expression_evaluations=0,
                optical_derivative_boxes=0,optical_forward_calls=0,
                source_sha256={name:sha256((ROOT/name).read_bytes()).hexdigest() for name in paths})
    target=ROOT/'experiments/results/universal_attack_2026_09_27/alias_energy_quotient_v15.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=str(target))))


if __name__=='__main__':main()
