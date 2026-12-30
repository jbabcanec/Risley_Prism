"""Exact abstract v14 controls. No optical import, state, record or evaluator."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from copy import deepcopy
import hashlib
import importlib.util
import json
import sympy as s

ROOT = Path(__file__).resolve().parents[1]
MODULE = 'risley_lattice/partial_generator_catalog_v14_2026_09_27.py'
NOTE = 'paper/PARTIAL_GENERATOR_CATALOG_V14_2026_09_27.md'


def pair(z):
    z = s.expand_complex(z)
    return (F(s.re(z)), F(s.im(z)))


def matrix(a):
    return tuple(tuple(pair(a[i,j]) for j in range(a.cols)) for i in range(a.rows))


def main():
    spec = importlib.util.spec_from_file_location('partial_catalog_v14', ROOT/MODULE)
    k = importlib.util.module_from_spec(spec); spec.loader.exec_module(k)
    checks = []
    def check(name, value):
        assert bool(value), name
        checks.append(name)

    # Generic fourth-root dictionary, not an optical record or rotor fixture.
    V = s.Matrix(4, 4, lambda row,col: s.I**(row*col))
    check('four generic columns have exact Gram 4I', V.conjugate().T*V == 4*s.eye(4))
    args = dict(residual_energy_upper=F(1,50), error_energy_upper=0,
                frame_squared_lower=4)
    cert = k.residual_frame_cap(matrix(V), **args)
    check('residual frame uses n=q, not n>=2q', cert['amplitude_upper'] == F(1,100))
    check('zero Schur pivots allowed at exact frame floor', cert['schur_pivots'] == (0,0,0,0))
    check('frame certificate replays', k.verify_residual_frame_cap(matrix(V), cert, **args))
    b = s.Matrix([0,0,s.Rational(1,100),0]); r = V*b
    check('exact missing coefficient attains frame bound', (r.conjugate().T*r)[0] == s.Rational(1,2500))
    check('overstated frame floor refused', k.residual_frame_cap(matrix(V), **dict(args,frame_squared_lower=5))['status']=='unresolved')
    check('frame work cap refusal', k.residual_frame_cap(matrix(V), **dict(args,max_work=0))['status']=='unresolved')
    check('transport is charged once', k.residual_frame_cap(matrix(V), **dict(args,transport_energy_upper=F(1,50)))['amplitude_upper']==F(1,50))
    check('frame source proof explicitly absent', cert['source_binding_verified'] is False)
    # Independent exact non-orthogonal matrices: determinant/eigenvalue premises
    # use Sylvester's criterion in SymPy, independently of the kernel's Schur code.
    for shift in range(1,7):
        W = V*s.diag(1,s.Rational(shift+1,shift),1,2)
        gram = W.conjugate().T*W - 3*s.eye(4)
        check(f'independent positive leading minors {shift}', all(gram[:j,:j].det()>0 for j in range(1,5)))
        c = k.residual_frame_cap(matrix(W), residual_energy_upper=1,error_energy_upper=F(1,10),frame_squared_lower=3)
        check(f'frame squared cap exact safe {shift}', c['amplitude_upper']**2*3 >= F(121,100))
    # Non-diagonal complex Gram exercises conjugation and Schur updates.
    T = s.Matrix([[1,s.I,0,0],[0,1,s.Rational(1,3),0],[0,0,1,s.I/4],[0,0,0,1]])
    W = V*T
    gram = W.conjugate().T*W-s.Rational(1,4)*s.eye(4)
    check('complex non-diagonal Gram independently positive', all(gram[:j,:j].det()>0 for j in range(1,5)))
    check('complex Schur replay accepts independent premise', k.residual_frame_cap(matrix(W),residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=F(1,4))['status']=='certified_generic_bound')
    check('overcomplete retained family refused', k.residual_frame_cap(matrix(V.row_join(V[:,0])),**args)['reason']=='more retained columns than samples')

    # Nuisance aliases can coexist with an isolated target coefficient.
    A = V[:,0].row_join(V[:,1]).row_join(V[:,1])
    coeff = s.Matrix([s.Rational(3,100),7,-7]); residual = A*coeff
    w = V[:,0]/4
    fargs = dict(generator=0,error_energy_upper=0)
    fcert = k.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,residual)),**fargs)
    check('nuisance alias full Gram is singular', (A.conjugate().T*A).det()==0)
    check('nuisance alias rejects positive full frame', k.residual_frame_cap(matrix(A),residual_energy_upper=1,error_energy_upper=0,frame_squared_lower=F(1,10))['status']=='unresolved')
    check('selective functional survives nuisance alias', fcert['amplitude_upper']**2>=F(9,10000) and fcert['amplitude_upper']<F(31,1000))
    check('functional annihilates both aliased nuisance columns', fcert['column_correlations']==((F(1),F(0)),(F(0),F(0)),(F(0),F(0))))
    check('functional exact replay', k.verify_functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,residual)),fcert,**fargs))
    badw = V[:,1]/4
    bad = k.functional_missing_cap(matrix(A),tuple(map(pair,badw)),tuple(map(pair,residual)),generator=1,error_energy_upper=0)
    check('alias involving generator refuses uncapped leakage',bad['reason']=='uncapped nuisance leakage')
    check('alias pair permits arbitrary canceling amplitudes',A*s.Matrix([0,11,-11])==s.zeros(4,1))
    zero = k.functional_missing_cap(matrix(A),(0,0,0,0),tuple(map(pair,residual)),generator=0,error_energy_upper=0)
    check('zero functional explicitly refuses',zero['reason']=='zero generator response in functional')
    # Correlated leakage and error, independently reconstruct the triangle bound.
    w = (V[:,0]+V[:,1]/2)/4
    coeff = s.Matrix([s.Rational(1,8),s.Rational(-1,5),s.Rational(1,7)])
    residual = A*coeff
    lcert = k.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,residual)),
                                    generator=0,error_energy_upper=F(1,100),coefficient_uppers=(None,F(1,5),F(1,7)))
    check('leakage bound contains true coefficient',lcert['amplitude_upper']>=F(1,8))
    check('leakage term separately exact upper',lcert['leakage_term']>=F(6,35))
    check('functional resource refusal retains unknown cap', k.functional_missing_cap(matrix(A),tuple(map(pair,w)),tuple(map(pair,residual)),generator=0,error_energy_upper=0,max_work=0)['status']=='unresolved')
    check('positive dyadic radical rounds outward', all(k.sqrt_upper(F(i,13),17)**2>=F(i,13) for i in range(50)))

    degree=2; frequencies=(F(17),F(-4),F(1)); fs=F(127)
    labels=sorted(m for m in product(range(-2,3),repeat=3) if sum(map(abs,m))<=degree)
    basis=((1,0,0),(0,1,0),(0,0,1))
    freq=lambda m:sum(F(a)*b for a,b in zip(m,frequencies))
    dist=lambda a,b:min((a-b)%fs,(b-a)%fs)
    check('generic full label separation, including unobserved modes',min(dist(freq(a),freq(b)) for i,a in enumerate(labels) for b in labels[i+1:])==1)
    amplitudes=(F(5),F(2),F(1,100))
    magnitude=lambda m: F(9) if m==(0,0,0) else amplitudes[basis.index(m)] if m in basis else min(amplitudes[j] for j in range(3) if m[j])/3
    make=lambda m:(str(m),freq(m),magnitude(m),magnitude(m))
    kwargs=dict(degree=degree,separation=1,frequency_error=0,sample_rate=fs,frequency_prior=(-20,20),missing_generator_upper=F(1,100))
    partial=[make(m) for m in ((0,0,0),basis[0],basis[1],(2,0,0),(-1,0,0),(1,1,0),(0,0,-1))]
    pc=k.select_partial_generators(partial,**kwargs)
    check('incomplete catalog selects two strong generators',tuple(x['id'] for x in pc['selections'])==tuple(map(str,basis[:2])) and len(partial)<len(labels))
    check('missing third generator retains unrestricted speed',pc['candidate_cover']['weak_branch']['frequency_prior']==(-20,20))
    check('weak wedge bound keeps d correlation',pc['candidate_cover']['weak_branch']['weighted_sine_upper']==F(4,3))
    check('full distance prior induces safe sine cap',pc['candidate_cover']['weak_branch']['absolute_sine_upper']==F(2,75))
    check('every physical slot assignment retained',pc['candidate_cover']['selected_assignments']=='all injections into the three physical prism slots')
    check('partial catalog replay',k.verify_partial_generator_selection(partial,pc,**kwargs))
    allgen=k.select_partial_generators(partial+[make(basis[2])],**dict(kwargs,missing_generator_upper=0))
    check('three selected despite absent harmonic lines',allgen['status']=='conditional_complete')
    check('selected order remains physically unassigned',allgen['physical_order_identified'] is False)
    z=k.select_partial_generators([],**dict(kwargs,missing_generator_upper=0))
    check('empty zero-cap catalog gives zero wedges, not frequencies',z['candidate_cover']['weak_branch']['absolute_sine_upper']==0 and z['candidate_cover']['unselected_slots']==3)
    for modifier in (dict(missing_generator_upper=None),dict(separation=0),dict(frequency_error=F(1,6))):
        out=k.select_partial_generators(partial,**dict(kwargs,**modifier))
        check('unproved premise retains all native coordinates '+str(modifier),out['status']=='unresolved' and out['candidate_cover']['unrestricted_all_three'])
    capped=k.select_partial_generators(partial,**dict(kwargs,max_combinations=0))
    check('combination budget keeps unpruned alternatives',len(capped['selections'])==1 and any(x['id']==str((-1,0,0)) for x in capped['candidate_cover']['detected_alternatives']))
    boundary=[('edge',F(1),(1-k.GAP)*F(1,10),(1-k.GAP)*F(1,10))]
    tied=k.select_partial_generators(boundary,**dict(kwargs,missing_generator_upper=F(1,10)))
    check('strict amplitude equality survives',not tied['selections'])
    # All generator-presence patterns, with independently varied harmonic omissions.
    coverage_cases=0
    for mask in range(8):
        for pattern in range(3):
            kept=[m for i,m in enumerate(labels) if (m in basis and mask&(1<<basis.index(m))) or (m not in basis and i%3==pattern)]
            gamma=max([amplitudes[j] for j in range(3) if not(mask&(1<<j))]+[F(0)])
            out=k.select_partial_generators([make(m) for m in kept],**dict(kwargs,missing_generator_upper=gamma))
            chosen={x['id'] for x in out['selections']}
            alternatives={x['id'] for x in out['candidate_cover']['detected_alternatives']}
            assert chosen <= set(map(str,basis))
            assert all(str(m) in chosen or str(m) in alternatives or amplitudes[j]<=gamma for j,m in enumerate(basis))
            coverage_cases+=1
    check('24 independently enumerated partial-support covers preserve generators',coverage_cases==24)
    # A frequency interval crossing the sample period retains its native lift.
    lifted=k.select_partial_generators([('negative',F(127)-F(3,2),1,1)],**dict(kwargs,frequency_error=F(1,1000),missing_generator_upper=0))
    check('negative sampled frequency native lift retained',lifted['selections'][0]['native_frequency_intervals']==((F(-1501,1000),F(-1499,1000)),))
    for label,original,verify in (
        ('catalog',pc,lambda c:k.verify_partial_generator_selection(partial,c,**kwargs)),
        ('frame',cert,lambda c:k.verify_residual_frame_cap(matrix(V),c,**args)),
        ('functional',fcert,lambda c:k.verify_functional_missing_cap(matrix(A),tuple(map(pair,V[:,0]/4)),tuple(map(pair,A*s.Matrix([s.Rational(3,100),7,-7]))),c,**fargs))):
        forged=deepcopy(original);forged['source_binding_verified']=True
        check(label+' provenance forgery rejected',not verify(forged))
        forged=deepcopy(original);forged['context_sha256']='foreign'
        check(label+' context hash corruption rejected',not verify(forged))
    check('different residual cap replay rejected',not k.verify_residual_frame_cap(matrix(V),cert,**dict(args,residual_energy_upper=F(1,40))))
    for name,action in [
        ('Boolean degree',lambda:k.select_partial_generators([],**dict(kwargs,degree=True))),
        ('Boolean missing cap',lambda:k.select_partial_generators([],**dict(kwargs,missing_generator_upper=False))),
        ('float residual',lambda:k.residual_frame_cap(matrix(V),**dict(args,residual_energy_upper=0.02))),
        ('Boolean generator',lambda:k.functional_missing_cap(matrix(A),(1,1,1,1),(1,1,1,1),generator=True,error_energy_upper=0)),
    ]:
        try:action();valid=False
        except ValueError:valid=True
        check(name+' rejected',valid)
    check('order4 fits conditional residual frame budget',F(4*4**3+6*4**2+8*4+3,3)==129 and 129<=200<258)
    check('order5 full Gram cannot be positive on200 rows',F(4*5**3+6*5**2+8*5+3,3)==231>200)
    paths=[MODULE,NOTE,'experiments/partial_generator_catalog_v14_2026_09_27.py',
           'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
           'paper/FULL18_FINITE_RECORD_RESEARCH_2026_09_27.md',
           'experiments/results/universal_attack_2026_09_27/research/1408.1681_clean.txt']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
                partial_support_cover_comparisons=coverage_cases,
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                optical_states=0,optical_records=0,optical_expression_evaluations=0,
                optical_derivative_boxes=0,optical_forward_calls=0,
                scope='Generic exact matrices, rational partial catalogs and scalar counting only; all optical source and tail premises remain unverified.')
    out=ROOT/'experiments/results/universal_attack_2026_09_27/partial_generator_catalog_v14.json'
    out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(status='PASS',check_count=len(checks),report=str(out))))


if __name__=='__main__':main()
