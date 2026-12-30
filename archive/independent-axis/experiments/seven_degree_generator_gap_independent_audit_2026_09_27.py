"""Independent generic polynomial/catalog audit, with no optical imports."""
from pathlib import Path
from fractions import Fraction as F
from itertools import product
from math import comb
from copy import deepcopy
import hashlib
import importlib.util
import json
import sympy as s

ROOT=Path(__file__).resolve().parents[1]
MODULE='risley_lattice/finite_generator_catalog_2026_09_27.py'


def axis_coefficients(polynomial, amplitudes, sine=False):
    result={}
    for power,scalar in polynomial.items():
        degree=sum(power)
        for backward in product(*(range(p+1) for p in power)):
            label=tuple(p-2*b for p,b in zip(power,backward))
            value=s.Rational(scalar)
            for p,b,A in zip(power,backward,amplitudes):
                value*=comb(p,b)*s.Rational(A)**p/2**p
            if sine:
                value*=(-1)**sum(backward)/s.I**degree
            result[label]=s.simplify(result.get(label,0)+value)
    return result


def main():
    spec=importlib.util.spec_from_file_location('independent_catalog',ROOT/MODULE)
    kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
    checks=[]
    def check(label,condition):
        assert bool(condition),label
        checks.append(label)

    # These unrelated monotone polynomial maps are not the optical model.
    for index,(first,second,bx,by) in enumerate([
        (F(1,3),F(2,5),F(1,7),-F(1,8)),
        (-F(1,3),F(2,5),F(1,7),-F(1,8)),
        (F(3,4),-F(1,2),-F(2,9),F(1,3)),
        (-F(3,4),-F(1,2),-F(2,9),F(1,3)),
        (F(1,8),F(1),F(1,2),F(1,11)),
        (-F(1,8),F(1),F(1,2),F(1,11)),
    ]):
        lower=F(2,7)
        # Derivative in s1 >=lower on [-1,1]^2, despite signed quadratic terms.
        px={(1,0):lower+2*abs(bx)+F(1,5),(2,0):bx,(3,0):F(2,3),(1,2):F(1,4)}
        py={(1,0):lower+2*abs(by)+F(3,7),(2,0):by,(3,0):F(1,3),(1,2):F(5,8)}
        xc=axis_coefficients(px,(first,second))
        yc=axis_coefficients(py,(first,second),True)
        coeff={m:s.simplify(xc.get(m,0)+s.I*yc.get(m,0)) for m in set(xc)|set(yc)}
        gen=coeff[(1,0)]
        check(f'generic first coefficient has signed wedge sign {index}',gen*first>0)
        remaining=abs(gen)-s.Rational(lower*abs(first))
        check(f'generic residual first magnitude nonnegative {index}',remaining>=0)
        check(f'generic every involving mode obeys subtracted gap {index}',all(
            s.simplify(remaining**2-s.expand_complex(value*s.conjugate(value)))>=0
            for m,value in coeff.items() if m[0] and m!=(1,0)))
        px_sub=dict(px);py_sub=dict(py)
        px_sub[(1,0)]-=lower;py_sub[(1,0)]-=lower
        rx=axis_coefficients(px_sub,(first,second))
        ry=axis_coefficients(py_sub,(first,second),True)
        check(f'negative generator unchanged by paired linear subtraction {index}',
              s.simplify(rx.get((-1,0),0)+s.I*ry.get((-1,0),0)-coeff[(-1,0)])==0)
    phase=s.symbols('phase',real=True)
    check('arbitrary initial phase keeps coefficient magnitude',
          s.simplify(s.exp(s.I*phase)*s.conjugate(s.exp(s.I*phase)))==1)
    check('physical uniform relative constant',min(F(3,400*u) for u in (49,44,56))==kernel.GAP)

    # Distinct abstract design from the author control; not native rotor coordinates.
    degree=2;fs=F(127);generators=(F(17),F(-4),F(1));eps=F(1,1000)
    basis=((1,0,0),(0,1,0),(0,0,1))
    labels=sorted(m for m in product(range(-2,3),repeat=3) if sum(map(abs,m))<=2)
    freq=lambda m:sum(F(a)*b for a,b in zip(m,generators))
    distance=lambda a,b:min((a-b)%fs,(b-a)%fs)
    delta=min(distance(freq(a),freq(b)) for i,a in enumerate(labels) for b in labels[i+1:])
    check('independent full degree-two alias gap',delta==1 and len(labels)==25)
    magnitudes=(F(5),F(5),F(1,8));rows=[];true_by_id={}
    for i,m in enumerate(labels):
        if m==(0,0,0):amplitude=F(9)
        elif m in basis:amplitude=magnitudes[basis.index(m)]
        else:amplitude=min(magnitudes[j] for j in range(3) if m[j])/3
        offset=(eps if i%2 else -eps)+fs*((i%5)-2)
        error=F(1,10**7)
        rows.append((f'generic-{i}',freq(m)+offset,max(F(0),amplitude-2*error),amplitude+2*error))
        true_by_id[rows[-1][0]]=m
    settings=dict(degree=degree,separation=delta,frequency_error=eps,sample_rate=fs)
    result=kernel.select_generators(rows,**settings)
    check('wrapped noisy generic catalog conditionally completes',result['status']=='conditional_complete')
    check('unordered selected labels exactly the three positive lattice generators',
          {true_by_id[x['id']] for x in result['selections']}==set(basis))
    check('exact caller-bound replay passes',kernel.verify_generator_selection(rows,result,**settings))
    relation_checks=0
    for stage in (1,2):
        selected=result['selections'][:stage]
        axes={true_by_id[x['id']].index(1) for x in selected}
        combos=[sum(c[j]*selected[j]['frequency'] for j in range(stage))
                for c in product(range(-degree,degree+1),repeat=stage)
                if sum(map(abs,c))<=degree]
        for row in rows:
            m=true_by_id[row[0]]
            expected=all(m[j]==0 for j in range(3) if j not in axes)
            got=any(distance(row[1],v)<=(degree+1)*eps for v in combos)
            assert got==expected
            relation_checks+=1
    check('independent hidden-label pruning oracle',relation_checks==50)

    # Detected-peak spacing alone misses a zero-coefficient alias label.
    hidden_g=(F(1),F(2),F(7))
    hidden_freq=lambda m:sum(F(a)*b for a,b in zip(m,hidden_g))
    detected=(F(1),F(2),F(7))
    check('detected frequencies can be separated while complete label ball aliases',
          min(abs(a-b) for i,a in enumerate(detected) for b in detected[i+1:])==1
          and hidden_freq((2,0,0))==hidden_freq((0,1,0)))
    check('strict separation boundary retained',kernel.select_generators(rows,**dict(settings,frequency_error=F(1,6)))['status']=='unresolved')
    check('combination cap retains unresolved result',kernel.select_generators(rows,**settings,max_combinations=1)['status']=='unresolved')
    check('unverified optical and order claims remain false',result['source_binding_verified'] is False
          and result['physical_order_identified'] is False and result['actual_optical_recovery_proved'] is False)
    for field,value in [('source_binding_verified',0),('relative_gap',F(1,8)),('status','complete')]:
        bad=deepcopy(result);bad[field]=value
        check('corrupt result rejected '+field,not kernel.verify_generator_selection(rows,bad,**settings))
    for key,value in [('degree',3),('separation',F(1,2)),('frequency_error',F(1,2000)),('sample_rate',F(131))]:
        check('changed caller premise rejected '+key,not kernel.verify_generator_selection(rows,result,**dict(settings,**{key:value})))
    modified=list(rows);modified[0]=(rows[0][0],rows[0][1]+F(1,17),*rows[0][2:])
    check('changed caller catalog rejected',not kernel.verify_generator_selection(modified,result,**settings))
    malformed=list(rows);malformed[0]=(rows[0][0],True,*rows[0][2:])
    check('boolean numeric input rejected',not kernel.verify_generator_selection(malformed,result,**settings))

    paths=[MODULE,'paper/SEVEN_DEGREE_GENERATOR_GAP_2026_09_27.md',
           'experiments/seven_degree_generator_gap_2026_09_27.py',
           'experiments/results/universal_attack_2026_09_27/seven_degree_generator_gap.json',
           'paper/SEVEN_DEGREE_GENERATOR_GAP_INDEPENDENT_AUDIT_2026_09_27.md',
           'experiments/seven_degree_generator_gap_independent_audit_2026_09_27.py']
    report=dict(status='PASS',check_count=len(checks),checks=checks,
                source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in paths},
                generic_monotone_polynomial_pairs=6,independent_pruning_comparisons=relation_checks,
                optical_states=0,optical_records=0,optical_expression_evaluations=0,
                optical_derivative_boxes=0,optical_forward_calls=0,optical_observations_instantiated=0,
                defects_found=[],optical_catalog_certified=False,
                scope='Independent physical proof/source review and generic exact polynomial/catalog controls only.')
    target=ROOT/'experiments/results/universal_attack_2026_09_27/seven_degree_generator_gap_independent_audit.json'
    target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(f'PASS {len(checks)}; no optical execution')


if __name__=='__main__':main()
