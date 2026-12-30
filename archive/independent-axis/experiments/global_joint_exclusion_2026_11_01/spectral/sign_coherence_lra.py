"""Exact six-variable phase/speed coherence of sampled cone necessities.

The test keeps one original native wedge/beam sign orthant and a declared
speed/phase box. Every observation that contradicts a common signed optical
cone requires at least one strictly opposite rotor factor. Strict sine/cosine
signs are unions of open rational half-turn bands. The resulting QF_LRA
formula uses only the three speeds and three phases. All other unknown native
coordinates remain free. SAT is only satisfaction of necessary conditions.
UNSAT excludes the declared native18 cell, conditional on the trusted exact
Z3 backend; it is not an independently checked formal proof.
"""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import hashlib
import sys
import time

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
import sampled_sign_cones as sc
import fourier_cell as fc
from risley_lattice.exact_real_backend import _load_z3


@lru_cache(maxsize=1)
def backend():
    z3=_load_z3();dll=fc.ROOT/'.codex-deps/z3_exact/z3/lib/libz3.dll'
    return z3,dict(name='Z3',version=z3.get_version_string(),
        dll_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
        exact_linear_real_arithmetic=True,independent_proof_checker=False)


def sources():
    return dict(**sc.sources(),**{str(p.relative_to(fc.ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (Path(__file__),fc.ROOT/'risley_lattice/exact_real_backend.py')})


def strict_bands(lo,hi,sign):
    """All open signed half-turn intervals intersecting closed[lo,hi]."""
    lo,hi=map(fc.q,(lo,hi))
    if lo>hi or sign not in (-1,1):raise ValueError('Ordered interval and signed factor required')
    offset=F(0) if sign==1 else F(1,2)
    return tuple((F(m)+offset,F(m)+offset+F(1,2))
        for m in range(lo.__floor__()-1,hi.__floor__()+2)
        if hi>F(m)+offset and lo<F(m)+offset+F(1,2))


def _native_sign(interval):
    lo,hi=interval
    if lo>=0:return 1
    if hi<=0:return -1
    raise ValueError('A declared closed wedge/beam sign orthant is required')


def build(engine,cell):
    z3,_=backend();box=engine.cell(cell)
    wedges=tuple(_native_sign(box[3+j]) for j in range(3))
    beams=tuple(_native_sign(box[14+a]) for a in range(2))
    N=('N1','N2','N3');phase=('ay1','ay2','ay3');names=N+phase
    def rat(x):
        numerator=str(x.numerator) if x.numerator>=0 else f'(- {-x.numerator})'
        return numerator if x.denominator==1 else f'(/ {numerator} {x.denominator})'
    def conjunction(terms):
        return 'true' if not terms else terms[0] if len(terms)==1 else '(and '+' '.join(terms)+')'
    def disjunction(terms):
        if 'true' in terms:return 'true'
        terms=[t for t in terms if t!='false']
        return 'false' if not terms else terms[0] if len(terms)==1 else '(or '+' '.join(terms)+')'
    commands=['(set-logic QF_LRA)']+[f'(declare-const {name} Real)' for name in names]
    for variable,(lo,hi) in zip(names,box[:3]+box[6:9]):
        commands.extend((f'(assert (>= {variable} {rat(lo)}))',f'(assert (<= {variable} {rat(hi)}))'))
    clauses=[];true_rows=0;false_rows=0;terms_count=0
    for axis in (0,1):
        mask=engine.trigger[axis,beams[axis]]
        while mask:
            bit=mask&-mask;k=bit.bit_length()-1;mask-=bit
            alternatives=[];bands_by_prism=[]
            shift=F(1,4) if axis==0 else F(0)
            for j in range(3):
                lo=F(k,20)*box[j][0]+box[6+j][0]/360+shift
                hi=F(k,20)*box[j][1]+box[6+j][1]/360+shift
                opposite=-beams[axis]*wedges[j]
                bands=strict_bands(lo,hi,opposite);bands_by_prism.append(bands)
                variable=f'(+ (* {rat(F(k,20))} {N[j]}) (* (/ 1 360) {phase[j]}) {rat(shift)})'
                disj=[]
                for lower,upper in bands:
                    constraints=[]
                    if lo<=lower:constraints.append(f'(> {variable} {rat(lower)})')
                    if hi>=upper:constraints.append(f'(< {variable} {rat(upper)})')
                    disj.append(conjunction(constraints))
                alternatives.append(disjunction(disj));terms_count+=len(disj)
            clause=disjunction(alternatives)
            if clause=='true':true_rows+=1
            else:
                commands.append(f'(assert {clause})')
                clauses.append(dict(axis=axis,sample_index=k,opposite_rotor_signs=tuple(-beams[axis]*w for w in wedges),
                    open_bands_by_prism=tuple(bands_by_prism)))
                if clause=='false':false_rows+=1
    # Manual canonical serialization avoids Z3 AST-number-dependent names and
    # Boolean reordering. Only rational linear forms and strict bands appear.
    payload='\n'.join(commands)+'\n';query=payload+'(check-sat)\n'
    solver=z3.SolverFor('QF_LRA');solver.from_string(payload)
    return solver,query,dict(cell=box,certificate_binding=engine.binding,
        wedge_signs=wedges,beam_signs=beams,real_variables=names,
        retained_nontrivial_sample_clauses=tuple(clauses),constant_true_sample_clauses=true_rows,
        constant_false_sample_clauses=false_rows,half_period_terms=terms_count,
        query_sha256=hashlib.sha256(query.encode()).hexdigest(),source_hashes=sources())


def decide(engine,cell,*,timeout_ms=1000):
    if type(timeout_ms) is not int or timeout_ms<=0:raise ValueError('Positive finite timeout required')
    z3,identity=backend();t=time.perf_counter();solver,query,meta=build(engine,cell)
    build_seconds=time.perf_counter()-t;solver.set(timeout=timeout_ms)
    t=time.perf_counter();answer=solver.check();solve_seconds=time.perf_counter()-t
    status='excluded' if answer==z3.unsat else 'necessary_conditions_satisfiable' if answer==z3.sat else 'unresolved'
    model=None
    if answer==z3.sat:
        m=solver.model();model={name:str(m.eval(z3.Real(name),model_completion=True)) for name in meta['real_variables']}
    report=dict(format='sampled_sign_coherence_qf_lra.v1',status=status,scope=meta,
        backend=identity,timeout_ms=timeout_ms,build_seconds=build_seconds,solve_seconds=solve_seconds,
        backend_answer=str(answer),unknown_reason=solver.reason_unknown() if answer==z3.unknown else None,
        necessary_condition_model=model,all_other_native_coordinates_retained=True,
        candidate_or_generator_read=False,global_recovery_proved=False)
    return report,query


def replay_exclusion(engine,report,*,expected_cell,timeout_ms=1000):
    """Fresh exact-solver replay, binding the caller's requested native cell."""
    try:
        expected=engine.cell(expected_cell)
        if report['status']!='excluded' or fc.digest(expected)!=fc.digest(report['scope']['cell']):return False
        solver,query,scope=build(engine,expected)
        if fc.digest(scope)!=fc.digest(report['scope']) or fc.digest(backend()[1])!=fc.digest(report['backend']):return False
        solver.set(timeout=timeout_ms)
        return solver.check()==backend()[0].unsat
    except (ValueError,TypeError,KeyError,ArithmeticError):return False
