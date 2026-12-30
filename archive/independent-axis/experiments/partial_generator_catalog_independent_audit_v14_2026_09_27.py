"""Independent generic catalog/frame/functional audit; no optical imports."""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations,product
import importlib.util
import json
from pathlib import Path
import sympy as S

ROOT=Path(__file__).resolve().parents[1]
MODULE='risley_lattice/partial_generator_catalog_v14_2026_09_27.py'


def pair(x):
    x=S.expand_complex(x)
    return F(S.re(x)),F(S.im(x))


def matrix(a):return tuple(tuple(pair(a[i,j]) for j in range(a.cols)) for i in range(a.rows))


def main():
    spec=importlib.util.spec_from_file_location('independent_partial_catalog',ROOT/MODULE)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    checks=[]
    def check(label,value):
        assert bool(value),label
        checks.append(label)
    def raises(call):
        try:call()
        except (ValueError,TypeError):return True
        return False

    # Non-Fourier, rectangular complex matrix. All principal minors give an
    # independent PSD decision, rather than replaying the kernel elimination.
    V=S.Matrix([[1,S.I,0],[0,1,S.Rational(1,2)],[0,0,1],[1,-S.I,0],[0,1,-S.Rational(1,2)]])
    T=S.Matrix([[1,S.I/2,0],[0,1,S.Rational(1,3)],[0,0,1]])
    W=V*T
    check('independent rectangular complex Gram exact',V.conjugate().T*V==S.diag(2,4,S.Rational(3,2)))
    gram=W.conjugate().T*W
    for floor in (F(1,16),F(1,4),F(1),F(3,2),F(3)):
        H=gram-S.Rational(floor)*S.eye(3)
        principal=[H.extract(indices,indices).det() for length in range(1,4) for indices in combinations(range(3),length)]
        valid=all(value>=0 for value in principal)
        args=dict(residual_energy_upper=F(2,7),error_energy_upper=F(1,11),transport_energy_upper=F(1,13),frame_squared_lower=floor)
        cert=m.residual_frame_cap(matrix(W),**args)
        check('all-principal-minor comparison '+str(floor),(cert['status']=='certified_generic_bound')==valid)
        check('actual complex frame replay '+str(floor),m.verify_residual_frame_cap(matrix(W),cert,**args))
        if valid:check('frame amplitude bound squared safe '+str(floor),floor*cert['amplitude_upper']**2>=(F(2,7)+F(1,11)+F(1,13))**2)
    zero_pivot=m.residual_frame_cap(((1,0),(0,1),(0,1)),residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=1)
    check('legitimate zero Schur pivot retained',zero_pivot['status']=='certified_generic_bound' and zero_pivot['schur_pivots']==(0,1))
    bad_pivot=m.residual_frame_cap(((1,1),(0,1)),residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=1)
    check('zero diagonal with nonzero Hermitian row refused',bad_pivot['status']=='unresolved')
    args=dict(residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=F(1,16))
    check('zero frame work budget has no amplitude claim','amplitude_upper' not in m.residual_frame_cap(matrix(W),**dict(args,max_work=0)))
    check('more columns than samples refuses positive frame',m.residual_frame_cap(((1,0,1),(0,1,1)),**args)['status']=='unresolved')
    proof=m.residual_frame_cap(matrix(W),**args)
    forged=deepcopy(proof);forged['source_binding_verified']=0
    check('strict typed replay rejects Boolean integer alias',not m.verify_residual_frame_cap(matrix(W),forged,**args))
    wrong=matrix(W+S.ones(5,3))
    check('foreign actual matrix cannot reuse frame proof',not m.verify_residual_frame_cap(wrong,proof,**args))

    # Complex target functional, with two exactly aliased nuisance columns.
    target=S.Matrix([1,S.I,1]);nuisance=S.Matrix([1,0,-1])
    A=target.row_join(nuisance).row_join(nuisance);w=target/3
    a=S.Rational(2,7)-S.I*S.Rational(3,11)
    r=A*S.Matrix([a,19,-19])
    kwargs=dict(generator=0,error_energy_upper=0)
    selected=m.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,r)),**kwargs)
    exact2=F(4,49)+F(9,121)
    check('complex conjugate functional normalizes target',selected['column_correlations']==((1,0),(0,0),(0,0)))
    check('aliased nuisances need no caps when annihilated',selected['status']=='certified_generic_bound')
    check('irrational target magnitude bound rounds outward',selected['amplitude_upper']**2>=exact2)
    check('outward functional bound remains sharp',selected['amplitude_upper']**2-exact2<F(1,2**55))
    check('functional proof actual inputs replay',m.verify_functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,r)),selected,**kwargs))
    wa=nuisance/2
    alias=m.functional_missing_cap(matrix(A),tuple(map(pair,wa)),(0,0,0),generator=1,error_energy_upper=0)
    check('target alias refuses uncapped cancellation',alias['reason']=='uncapped nuisance leakage')
    bounded=m.functional_missing_cap(matrix(A),tuple(map(pair,wa)),(0,0,0),generator=1,error_energy_upper=0,coefficient_uppers=(None,None,5))
    check('residual nuisance cap charged exactly',bounded['amplitude_upper']==5)
    check('zero residual permits opposite large alias coefficients',A*S.Matrix([0,37,-37])==S.zeros(3,1))
    noisy=m.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,r)),generator=0,error_energy_upper=F(1,9))
    check('functional noise uses norm not squared norm',noisy['error_term']**2>=F(1,243))
    check('zero target correlation refuses any cap',m.functional_missing_cap(matrix(A),tuple(map(pair,wa)),tuple(map(pair,r)),generator=0,error_energy_upper=0)['status']=='unresolved')
    check('functional budget leaves no amplitude upper','amplitude_upper' not in m.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,r)),generator=0,error_energy_upper=0,max_work=0))
    for i in range(1,31):
        rad=F(i,17);upper=m.sqrt_upper(rad,13)
        assert upper*upper>=rad and (upper-F(1,2**13))**2<rad
    check('thirty independent outward dyadic radical tests',True)

    # Distinct degree-three integer label model, not rotor or optical data.
    degree=3;fs=F(1009);frequencies=(F(1),F(7),F(49));eps=F(1,32)
    labels=tuple(sorted(v for v in product(range(-3,4),repeat=3) if sum(map(abs,v))<=3))
    basis=((1,0,0),(0,1,0),(0,0,1));amps=(F(9),F(4),F(1,200))
    freq=lambda v:sum(F(a)*b for a,b in zip(v,frequencies))
    dist=lambda a,b:min((a-b)%fs,(b-a)%fs)
    separation=min(dist(freq(a),freq(b)) for i,a in enumerate(labels) for b in labels[i+1:])
    check('all63 abstract labels separated exactly',len(labels)==63 and separation==1)
    def magnitude(v):
        if v==(0,0,0):return F(20)
        if v in basis:return amps[basis.index(v)]
        return min(amps[j] for j in range(3) if v[j])/4
    def row(v):
        index=labels.index(v)
        return (str(v),freq(v)+F(index%3-1)*eps/2,magnitude(v),magnitude(v))
    common=dict(degree=3,separation=separation,frequency_error=eps,sample_rate=fs,
        frequency_prior=(-60,60),distance_prior=(75,250))
    coverage=0
    for mask,pattern,budget in product(range(8),range(4),(0,100000)):
        kept=[v for i,v in enumerate(labels) if (v in basis and mask&(1<<basis.index(v))) or (v not in basis and i%4==pattern)]
        gamma=max([amps[j] for j in range(3) if not(mask&(1<<j))]+[F(0)])
        catalog=tuple(row(v) for v in kept)
        c=m.select_partial_generators(catalog,**common,missing_generator_upper=gamma,max_combinations=budget)
        chosen={item['id'] for item in c['selections']}
        alternatives={item['id'] for item in c['candidate_cover']['detected_alternatives']}
        assert chosen<=set(map(str,basis))
        for j,v in enumerate(basis):
            assert str(v) in chosen or str(v) in alternatives or amps[j]<=gamma
        assert c['candidate_cover']['selected_assignments']=='all injections into the three physical prism slots'
        assert c['physical_order_identified'] is False
        coverage+=1
    check('64 distinct partial catalog/budget covers retain every generator',coverage==64)
    empty=m.select_partial_generators([],**common,missing_generator_upper=0)
    check('zero missing cap forces zero wedge but retains speed prior',empty['candidate_cover']['weak_branch']['absolute_sine_upper']==0 and empty['candidate_cover']['weak_branch']['frequency_prior']==(-60,60))
    gamma=F(1,200)
    weak=m.select_partial_generators([],**common,missing_generator_upper=gamma)['candidate_cover']['weak_branch']
    check('weak branch retains distance weighted correlation',weak['weighted_sine_upper']==F(2,3) and weak['absolute_sine_upper']==F(2,225))
    for changed in (dict(missing_generator_upper=None),dict(missing_generator_upper=0,separation=0),dict(missing_generator_upper=0,separation=F(1,4))):
        out=m.select_partial_generators([],**dict(common,**changed))
        check('missing/alias/boundary premise keeps unrestricted branch '+str(len(checks)),out['status']=='unresolved' and out['candidate_cover']['unrestricted_all_three'])
    boundary=(('edge',F(1),(1-m.GAP)*gamma,(1-m.GAP)*gamma),)
    bc=m.select_partial_generators(boundary,**common,missing_generator_upper=gamma)
    check('strict amplitude equality retained without selection',len(bc['selections'])==0)
    lifted=m.select_partial_generators((('lift',F(1008),1,1),),**dict(common,frequency_prior=(-3,3)),missing_generator_upper=0)
    check('negative native frequency lift has both error endpoints',lifted['selections'][0]['native_frequency_intervals']==((-F(33,32),-F(31,32)),))
    check('physical ordering never silently canonicalized',lifted['physical_order_identified'] is False)
    cert=m.select_partial_generators((row(basis[0]),),**common,missing_generator_upper=4)
    forged=deepcopy(cert);forged['candidate_cover']['weak_branch']['absolute_sine_upper']=0
    forged['certificate_sha256']=m._digest({k:v for k,v in forged.items() if k!='certificate_sha256'})
    check('self-hashed missing branch corruption rejected',not m.verify_partial_generator_selection((row(basis[0]),),forged,**common,missing_generator_upper=4))
    check('changed missing cap cannot reuse selection',not m.verify_partial_generator_selection((row(basis[0]),),cert,**common,missing_generator_upper=3))
    for label,call in (
        ('float norm',lambda:m.residual_frame_cap(((1,),),residual_energy_upper=0.5,error_energy_upper=0,frame_squared_lower=1)),
        ('nonpositive frame',lambda:m.residual_frame_cap(((1,),),residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=0)),
        ('negative nuisance cap',lambda:m.functional_missing_cap(((1,1),),(1,),(0,),generator=0,error_energy_upper=0,coefficient_uppers=(None,-1))),
        ('Boolean generator',lambda:m.functional_missing_cap(((1,),),(1,),(0,),generator=True,error_energy_upper=0)),
        ('duplicate IDs',lambda:m.select_partial_generators((('x',1,1,1),('x',2,1,1)),**common,missing_generator_upper=0))):
        check('malformed input refused '+label,raises(call))
    check('all three interfaces leave optical source unverified',proof['source_binding_verified'] is False and selected['source_binding_verified'] is False and cert['source_binding_verified'] is False)
    paths=(MODULE,'paper/PARTIAL_GENERATOR_CATALOG_V14_2026_09_27.md',
        'experiments/partial_generator_catalog_v14_2026_09_27.py',
        'experiments/results/universal_attack_2026_09_27/partial_generator_catalog_v14.json',
        'paper/PARTIAL_GENERATOR_CATALOG_INDEPENDENT_AUDIT_V14_2026_09_27.md',
        'experiments/partial_generator_catalog_independent_audit_v14_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        distinct_partial_cover_comparisons=coverage,independent_radical_tests=30,
        optical_records=0,optical_states=0,optical_expression_evaluations=0,
        optical_derivative_boxes=0,optical_forward_calls=0,observations_instantiated=0,
        actual_optical_recovery_proved=False,
        source_sha256={p:sha256((ROOT/p).read_bytes()).hexdigest() for p in paths})
    out=ROOT/'experiments/results/universal_attack_2026_09_27/partial_generator_catalog_independent_audit_v14.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),partial_covers=coverage)))


if __name__=='__main__':main()
