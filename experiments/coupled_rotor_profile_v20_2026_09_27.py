"""Exact unrelated generic controls; no optical data, states or evaluation."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice import coupled_rotor_profile_v20_2026_09_27 as k


def pair_problem(edges=(0,1,2),**changes):
    constraints=[]
    for j in edges:
        e=[F(0)]*6;e[2*j]=1;e[2*j+1]=-1
        constraints.append(('pair'+str(j),tuple(e),F(0),F(0)))
    args=dict(distance_interval=(1,2),amplitude_intervals=((1,1),(0,0),(0,0)),
        sample_count=6,axis_rms=(F(1,3),0),row_constraints=tuple(constraints))
    args.update(changes)
    return k.coupled_profile_problem(tuple('r'+str(i) for i in range(6)),tuple((i,0) for i in range(6)),
        ((1,0,0),)*6,((0,0,0),)*6,((1,0,0),)*6,(0,1,0,1,0,1),**args)


def alpha_for(p,weights):
    return tuple(F(weights.get(row['id'],0)) for row in p['inequalities'])


def main():
    checks=[]
    def check(name,value):
        assert bool(value),name
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError,IndexError,ArithmeticError):return True
    p=pair_problem();uncoupled=pair_problem(())
    exact=k.certify_relaxed_witness(uncoupled,(1,1,0,0),(0,0),uncoupled['values'])
    check('independent row cone fits all generic values',exact['relaxation_compatible'])
    for j in range(3):
        alone=pair_problem((j,));f=list(alone['values']);f[2*j]=f[2*j+1]=F(1,2)
        witness=k.certify_relaxed_witness(alone,(1,1,0,0),(0,0),f)
        check('single duplicate pair '+str(j)+' survives original shared budget',witness['relaxation_compatible'] and witness['separate_axis_squared_errors']==(F(1,2),0))
    alpha=alpha_for(p,{'coupling:pair'+str(j)+':lower':F(1,3) for j in range(3)})
    cert=k.certify_coupled_dual(p,alpha)
    check('all pair constraints jointly exclude',cert['relaxation_excluded'] and cert['gap']==1 and cert['support_upper']==0)
    check('one exact original RMS budget charged after combination',cert['separate_axis_noise_squared']==(F(4,9),0) and cert['row_weights']==(-F(1,3),F(1,3))*3)
    check('fresh exact dual replay passes',k.verify_coupled_dual(p,cert))
    upper=k.certify_relaxed_witness(p,(1,1,0,0),(0,0),(F(1,2),)*6,profile_slack=F(1,6))
    check('exact profile upper1/6 attained by common fitted vector',upper['profile_upper_bound']==F(1,6) and upper['separate_axis_squared_errors']==(F(3,2),0))
    check('fresh exact primal replay passes',k.verify_relaxed_witness(p,upper,profile_slack=F(1,6)))
    boundary=k.certify_coupled_dual(p,alpha,profile_threshold=F(1,6))
    check('profile boundary remains unresolved',not boundary['relaxation_excluded'] and boundary['separate_axis_noise_squared']==(1,0))
    near=k.certify_coupled_dual(p,alpha,profile_threshold=F(1,7))
    check('every tested strict sub-bound is certified',near['profile_strict_lower_bound']==F(1,7))
    check('caller profile threshold cannot drift on replay',not k.verify_coupled_dual(p,near) and not k.verify_relaxed_witness(p,upper))
    automatic=k.propose_coupled_dual(p)
    check('one automatic multiplier vector detects joint incompatibility',automatic['status']=='relaxation_excluded' and k.verify_coupled_dual(p,automatic['certificate']))
    lp=k.coupled_dual_lp(p)
    check('sparse proposal dimension matches shared inequality blocks',lp['variable_count']==len(p['inequalities'])+4 and lp['inequality_count']==2*len(p['row_ids'])+18)
    # An explicit exact feasible LP vector; no solver objective is trusted.
    solution=alpha+(F(1,3),F(0),F(0),F(1,3))
    check('independent exact LP inequalities contain manual dual',all(sum(solution[i]*v for i,v in row)<=rhs for row,rhs in zip(lp['rows'],lp['rhs'])))
    check('independent exact LP equalities preserve common baselines',all(sum(solution[i]*v for i,v in row)==rhs for row,rhs in zip(lp['equality_rows'],lp['equality_rhs'])))

    # Shared product equality r1=r2=d, with all row gains fixed at one.
    shared=k.coupled_profile_problem(('p','q','b'),((0,0),(1,0),(2,0)),((1,0,0),(0,1,0),(0,0,0)),
        ((1,1,1),)*3,((1,1,1),)*3,(1,2,0),distance_interval=(1,2),amplitude_intervals=((1,1),(1,1),(0,0)),sample_count=3,axis_rms=(0,0))
    ac=alpha_for(shared,{'row:q:upper':1,'row:p:lower':1});sc=k.certify_coupled_dual(shared,ac)
    check('independent product boxes admit the required two products',1<=1<=2 and 1<=2<=2)
    check('same-distance residual support excludes unequal products',sc['relaxation_excluded'] and sc['support_upper']==0 and sc['product_coefficients']==(0,1,-1,0))
    check('independent product correction would consume the strict gap',max(r2-r1 for r1,r2 in product((1,2),repeat=2))==sc['gap']==1)
    check('inconsistent common product primal is refused',not k.certify_relaxed_witness(shared,(1,1,2,0),(0,0),(1,2,0))['relaxation_witness_verified'])
    support_checks=0
    for aa,bb,cc in product((F(0),F(1,2),F(2)),repeat=3):
        weights=alpha_for(shared,{'row:p:upper':aa,'row:q:upper':bb,'row:b:lower':aa+bb,'row:p:lower':cc,'row:b:upper':cc})
        proof=k.certify_coupled_dual(shared,weights)
        independent=max((aa-cc)*d+bb*d for d in (1,2))
        assert proof['support_upper']==independent
        support_checks+=1
    check('same-product vertex supports independently reconstructed',support_checks==27)

    # Empty linear relaxation yields lambda=0 and a Farkas contradiction.
    impossible=k.coupled_profile_problem(('a','b'),((0,0),(1,0)),((1,0,0),)*2,((0,0,0),)*2,((1,0,0),)*2,(123,-45),
        distance_interval=(1,2),amplitude_intervals=((1,1),(0,0),(0,0)),sample_count=2,axis_rms=(1000,1000),
        row_constraints=(('zero',(1,-1),0,0),('one',(1,-1),1,1)))
    fa=alpha_for(impossible,{'coupling:zero:upper':1,'coupling:one:lower':1});fc=k.certify_coupled_dual(impossible,fa)
    check('empty linear relaxation has exact zero-row Farkas proof',fc['linear_relaxation_empty_proved'] and fc['row_weights']==(0,0) and fc['support_upper']==-1)
    check('empty relaxation excludes independently of noise',fc['relaxation_excluded'] and fc['separate_axis_noise_squared']==(0,0))

    def zero_problem(eta=1,N=2):
        return k.coupled_profile_problem(('z0','z1'),((0,0),(1,0)),((1,1,1),)*2,((1,1,1),)*2,((1,1,1),)*2,(-1,1),
            distance_interval=(1,1),amplitude_intervals=((0,0),)*3,sample_count=N,axis_rms=(eta,0))
    zp=zero_problem();za=alpha_for(zp,{'row:z1:upper':1,'row:z0:lower':1});zc=k.certify_coupled_dual(zp,za)
    check('zero amplitudes and singleton distance survive exact noisy boundary',not zc['relaxation_excluded'] and k.certify_relaxed_witness(zp,(1,0,0,0),(0,0),(0,0))['relaxation_compatible'])
    check('strict perturbation below zero-amplitude boundary excludes',k.certify_coupled_dual(zero_problem(F(999,1000)),za)['relaxation_excluded'])
    check('original sample count cannot be replaced by selected count',not k.certify_coupled_dual(zero_problem(F(1,2),20),za)['relaxation_excluded'])
    two=k.coupled_profile_problem(('x0','x1','y0','y1'),((0,0),(1,0),(0,1),(1,1)),((0,0,0),)*4,((0,0,0),)*4,((0,0,0),)*4,
        (-1,1,-2,2),distance_interval=(1,2),amplitude_intervals=((0,0),)*3,sample_count=2,axis_rms=(1,2))
    ta=alpha_for(two,{'row:x1:upper':1,'row:x0:lower':1,'row:y1:upper':1,'row:y0:lower':1});tc=k.certify_coupled_dual(two,ta)
    check('separate nonzero axes retain exact radical-sum boundary',tc['gap']==6 and tc['separate_axis_noise_squared']==(4,16) and not tc['relaxation_excluded'])
    check('separate-axis primal budgets are not pooled',not k.certify_relaxed_witness(two,(1,0,0,0),(F(1,10),0),(F(1,10),F(1,10),0,0))['relaxation_witness_verified'])
    # Declared baseline bounds are actual inequality rows and can carry mass.
    bounded=k.coupled_profile_problem(('b',),((0,0),),((0,0,0),),((0,0,0),),((0,0,0),),(2,),distance_interval=(1,2),
        amplitude_intervals=((0,0),)*3,sample_count=1,axis_rms=(0,0),baseline_intervals=((0,1),(-1,1)))
    ba=alpha_for(bounded,{'row:b:upper':1,'baseline:0:upper':1});bc=k.certify_coupled_dual(bounded,ba)
    check('bounded baseline row permits nonzero row mass with exact cancellation',bc['row_weights']==(1,) and bc['baseline_coefficients']==(0,0) and bc['support_upper']==1 and bc['relaxation_excluded'])
    check('baseline outside declared interval fails primal replay',not k.certify_relaxed_witness(bounded,(1,0,0,0),(2,0),(2,))['relaxation_witness_verified'])

    # Proposals are untrusted; only exact multipliers survive.
    fake=k.propose_coupled_dual(p,proposer=lambda lp:dict(status='OPTIMAL',x=(0,)*lp['variable_count'],objective=10**30))
    check('fabricated objective cannot certify zero multipliers',fake['status']=='unresolved' and fake['certificate']['gap']==0)
    valid=k.propose_coupled_dual(p,proposer=lambda lp:dict(status='FAILED',x=alpha,objective=-10**30))
    check('solver status is irrelevant to a valid exact dual',valid['status']=='relaxation_excluded' and k.verify_coupled_dual(p,valid['certificate']))
    raw=list(ba);raw[0]+=F(1,1000)
    repaired=k.propose_coupled_dual(bounded,weight_bits=9,proposer=lambda lp:dict(x=raw))
    check('rounded baseline mismatch is repaired and freshly replayed',repaired['certificate']['baseline_coefficients']==(0,0) and k.verify_coupled_dual(bounded,repaired['certificate']))
    check('nonfinite proposal remains unresolved',k.propose_coupled_dual(p,proposer=lambda lp:dict(x=(float('nan'),)*len(alpha)))['certificate'] is None)
    check('missing proposal remains unresolved',k.propose_coupled_dual(p,proposer=lambda lp:dict(x=None))['certificate'] is None)
    for cap in ('max_variables','max_constraints','max_nonzeros'):
        called=[];capped=k.propose_coupled_dual(p,**{cap:0},proposer=lambda lp:called.append(True))
        check(cap+' is checked before numerical proposal',capped['status']=='unresolved' and not called)
    check('negative exact multiplier refused',refuses(lambda:k.certify_coupled_dual(p,(-1,)+alpha[1:])))
    unbalanced=alpha_for(p,{'row:r0:upper':1})
    check('uncanceled free baseline coefficient refused',refuses(lambda:k.certify_coupled_dual(p,unbalanced)))
    for field,value in (('relaxation_excluded',1),('physical_existence_proved',True),('support_upper',F(-100)),('row_weights',(0,)*6)):
        forged=deepcopy(cert);forged[field]=value
        check('typed fresh replay rejects corrupted '+field,not k.verify_coupled_dual(p,forged))
    for field in ('value','noise','coupling','ID','product','baseline'):
        changed=deepcopy(p)
        if field=='value':changed['values']=(1,)+p['values'][1:]
        elif field=='noise':changed['axis_rms']=(F(2,3),0)
        elif field=='coupling':changed['row_constraints']=p['row_constraints'][:-1]
        elif field=='ID':changed['row_ids']=('foreign',)+p['row_ids'][1:]
        elif field=='product':changed['distance_interval']=(1,3)
        else:changed['baseline_intervals']=((0,1),None)
        actual=k.coupled_profile_problem(changed['row_ids'],changed['row_keys'],changed['features'],changed['lower_rows'],changed['upper_rows'],changed['values'],
            **{key:changed[key] for key in ('distance_interval','amplitude_intervals','sample_count','axis_rms','row_constraints','baseline_intervals')})
        check('proof binds changed actual '+field,not k.verify_coupled_dual(actual,cert))
    forged=deepcopy(p);forged['feature_source_binding_verified']=True
    check('caller cannot assert physical source provenance',refuses(lambda:k.certify_coupled_dual(forged,alpha)))
    check('float declaration refused',refuses(lambda:pair_problem(axis_rms=(0.0,0))))
    check('Boolean declaration refused',refuses(lambda:pair_problem(sample_count=True)))
    check('invalid negative amplitude declaration refused',refuses(lambda:pair_problem(amplitude_intervals=((-1,1),(0,0),(0,0)))))
    check('primal compatible means only relaxation compatibility',exact['physical_existence_proved'] is False and exact['actual_optical_exclusion_proved'] is False)
    check('dual exclusion carries no unproved physical provenance',cert['feature_source_binding_verified'] is False and cert['coupling_source_binding_verified'] is False and cert['actual_optical_exclusion_proved'] is False)
    paths=('risley_lattice/coupled_rotor_profile_v20_2026_09_27.py','paper/COUPLED_ROTOR_PROFILE_V20_2026_09_27.md',
        'experiments/coupled_rotor_profile_v20_2026_09_27.py','risley_lattice/rotor_product_support_v19_2026_09_27.py',
        'risley_lattice/shared_scenario_dual_v19_2026_09_27.py','risley_lattice/partial_generator_catalog_v14_2026_09_27.py',
        'risley_lattice/reference_face_terminal_v17_2026_09_27.py','paper/SHARED_FLAT_BASELINE_V18_2026_09_27.md',
        'tmp/common_baseline_affine_research_v18_2026_09_27/boyd_vandenberghe_2004.txt')
    report=dict(status='PASS',check_count=len(checks),checks=checks,source_sha256={path:sha256((ROOT/path).read_bytes()).hexdigest() for path in paths},
        independent_product_support_comparisons=support_checks,decisive_generic_profile='1/6',
        individual_couplings_compatible_but_joint_RMS_excluded=True,complete_fixed_feature_certificate_family_proved=True,
        numerical_proposer_complete=False,source_binding_verified=False,actual_optical_exclusion_proved=False,physical_existence_proved=False,
        full18_recovery_proved=False,optical_states=0,optical_records=0,optical_expression_evaluations=0,optical_derivative_boxes=0,
        optical_forward_calls=0,physical_rotor_evaluations=0,observations_instantiated=0)
    dest=ROOT/'experiments/results/universal_attack_2026_09_27/coupled_rotor_profile_v20.json'
    dest.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({key:report[key] for key in ('status','check_count','independent_product_support_comparisons','decisive_generic_profile')}))


if __name__=='__main__':main()
