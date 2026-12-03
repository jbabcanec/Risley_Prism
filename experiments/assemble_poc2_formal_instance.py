"""Assemble a closed Lean recovery theorem from generated optical evidence.

No result from this untrusted producer is a theorem until Lean accepts it.
"""
from __future__ import annotations
import json
import argparse
import hashlib
from fractions import Fraction as Q
from pathlib import Path
from lean_optical_producer import ROOT,rat,ceil,ball,Ball


def vector(items): return '!['+', '.join(items)+']'
def write(name,lines,prefix='P2Seven'):
    name=name.replace('P2Seven',prefix)
    content=('\n'.join(lines)+'\n').replace('P2Seven',prefix)
    (ROOT/'formal'/'Risley'/(name+'.lean')).write_text(content,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=ROOT/'experiments/results/lean_2026_09_29/p2_seven_instance.json')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text())
    prefix=data.get('prefix','P2Seven')
    records=data['records']; C=[[Q(c)for c in row]for row in data['C']]
    n=len(data['hardware']['center']); P=(n-6)//4
    if P<1 or n!=4*P+6 or len(C)!=n:
        raise ValueError('Expected the ordered 4P+6 physical parameter layout.')
    m=len(records)
    B=[[Q(b)for b in row]for row in data['B']]; eta=Q(data['noise'])
    rounding=list(map(Q,data['rounding']))
    M=10**14; E=10**12
    forcing=[ceil((sum(map(abs,row))*eta+rounding[i])*E)for i,row in enumerate(C)]
    errors=[[ceil(Q(r)*E)for r in data['hardware']['radii']]]
    for _ in range(100):
        errors.append([ceil(sum(B[i][j]*errors[-1][j]for j in range(n)))+forcing[i]for i in range(n)])
        if max(errors[-1])<=E//1000:break
    if max(errors[-1])>E//1000:
        raise ArithmeticError('Rounded integer budget does not reach the target.')
    N=len(errors)-1
    name='P2SevenData'; ns='Risley.P2Seven'
    opening=['namespace '+ns,'open Risley.OpticalExpr Risley.OpticalEnclosure Risley.RationalEnclosure',
        'open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery',
        'open scoped BigOperators','set_option maxRecDepth 100000','set_option maxHeartbeats 0']
    lines=['import Risley.CertifiedRecovery','import Risley.IntegerBudget',
           'import Mathlib.Tactic.FinCases','import Mathlib.Data.Fin.VecNotation']+opening+[
        f'def hardwareBox : Fin {n} → Ball := '+vector([ball(Ball(Q(c),Q(r))) for c,r in zip(data['hardware']['center'],data['hardware']['radii'])]),
        f'def coefficientMatrix : Fin {n} → Fin {m} → ℚ := '+vector([vector(list(map(rat,row)))for row in C]),
        f'def centerJacobian : Fin {m} → Fin {n} → Ball := '+vector([vector([ball(Ball(*map(Q,b)))for b in item['point']['gradient']])for item in records]),
        f'def hessianBounds : Fin {m} → Fin {n} → Fin {n} → Ball := '+vector([vector([vector([ball(Ball(*map(Q,b)))for b in row])for row in item['box']['hessian']])for item in records]),
        f'def roundingBudget : Fin {n} → ℚ := '+vector(list(map(rat,rounding))),
        'def noiseAllowance : ℚ := '+rat(eta),
        f'def integerBudget : IntegerBudget {n} {N} where',f'  matrixScale := {M}',f'  errorScale := {E}',
        '  matrix := '+vector([vector([str(int(b*M))for b in row])for row in B]),
        '  forcing := '+vector(list(map(str,forcing))),
        '  errors := '+vector([vector(list(map(str,row)))for row in errors]),
        '  targetNumerator := 1','  targetDenominator := 1000',
        'theorem integer_budget_valid : integerBudget.Valid := by decide +kernel',
        'theorem rounding_nonnegative : ∀ i, 0 ≤ roundingBudget i := by decide +kernel',
        'theorem radii_valid : ∀ i, 0 ≤ (hardwareBox i).rad := by decide +kernel',
        'theorem initial_valid : ∀ i, (hardwareBox i).rad ≤ integerBudget.toBudget.errors 0 i := by decide +kernel',
        'theorem forcing_valid : ∀ i, (∑ a, |coefficientMatrix i a|) * noiseAllowance + roundingBudget i ≤ integerBudget.toBudget.forcing i := by decide +kernel',
        'end '+ns]
    if data.get('native_prior',{}).get('contained'):
        native=data['native_prior']
        lines[-1:-1]=[
            f'def nativeLower : Fin {n} → ℚ := '+vector([rat(Q(x))for x in native['lower']]),
            f'def nativeUpper : Fin {n} → ℚ := '+vector([rat(Q(x))for x in native['upper']]),
            'theorem native_box_rational : ∀ i, nativeLower i ≤ (hardwareBox i).mid - (hardwareBox i).rad ∧ (hardwareBox i).mid + (hardwareBox i).rad ≤ nativeUpper i := by decide +kernel']
    write('P2SevenNumbers',lines,prefix)
    header=['import Risley.P2SevenNumbers']
    for item in records:
        header.extend('import Risley.'+item[k]['module'] for k in ('box','point'))
    lines=header+opening+[
        f'def data : Data {n} {m} {N} where',
        '  box := hardwareBox',
        '  expressions := '+vector([f'Risley.PrismChain.axisExpr {P} {item["sample"]} ⟨{item["axis"]}, by decide⟩'for item in records]),
        '  values := '+vector([item['box']['module']+f'.b{item["box"]["root"]}'for item in records]),
        '  gradient := '+vector([item['box']['module']+'.gradientBalls'for item in records]),
        '  pointGradient := centerJacobian',
        '  hessian := hessianBounds',
        '  preconditioner := coefficientMatrix',
        '  budget := integerBudget.toBudget',
        '  noise := noiseAllowance','  rounding := roundingBudget']
    for field,kind,indices in [('optical','box',''),('gradient','box','j'),('pointGradient','point','j'),('hessian','box','j k')]:
        if not indices:
            statement='∀ a, Certified data.box (data.expressions a) (data.values a)'
            ref='optical_enclosure'
        elif field=='hessian':
            statement='∀ a j k, Certified data.box (((data.expressions a).diff j).diff k) (data.hessian a j k)'
            ref='hessian_enclosures'
        else:
            box='(pointBox data.box)' if field=='pointGradient' else 'data.box'
            statement=f'∀ a j, Certified {box} ((data.expressions a).diff j) (data.{field} a j)'
            ref='gradient_enclosures'
        lines += [f'theorem {field}_valid : {statement} := by']
        if field=='pointGradient':
            lines += [f'  have hb : pointBox data.box = {records[0]["point"]["module"]}.box := by',
                      '    funext i', '    fin_cases i <;> with_unfolding_all rfl', '  rw [hb]']
        lines += [f'  intro a {indices}', '  fin_cases a']
        for item in records:lines += [f'  · exact {item[kind]["module"]}.{ref} {indices}']
    lines += ['end '+ns]
    write(name,lines,prefix)
    for i in range(n):
        write(f'P2SevenMatrix{i:02d}',[f'import Risley.P2SevenNumbers','namespace '+ns,
            'open Risley.OpticalRecovery',f'set_option maxRecDepth {100000 if n<=14 else 1000000}','set_option maxHeartbeats 0',
            f'theorem matrix_row_{i} : ∀ j, slopeBound hardwareBox coefficientMatrix centerJacobian hessianBounds ⟨{i}, by decide⟩ j ≤ integerBudget.toBudget.matrix ⟨{i}, by decide⟩ j := by decide +kernel',
            'end '+ns],prefix)
    lines=[f'import Risley.P2SevenMatrix{i:02d}' for i in range(n)]+[f'import Risley.{name}','namespace '+ns,
        'open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery',
        'theorem valid : Valid data where','  radii := radii_valid','  optical := optical_valid',
        '  gradient := gradient_valid','  pointGradient := pointGradient_valid','  hessian := hessian_valid',
        '  initial := initial_valid','  forcing := forcing_valid',
        '  budget := integerBudget.toBudget_valid integer_budget_valid',
        '  matrix := by','    intro i','    fin_cases i']
    lines += [f'    · exact matrix_row_{i}'for i in range(n)]
    lines += [f'theorem recovery (y : Vec {m}) (θ : Vec {n})',
              '    (truth_in_hardware_box : θ ∈ Domain data.box)',
              f'    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ({rat(eta)} : ℝ)) :',
              f'    ∀ i, |run data y {N} i - θ i| ≤ (1/1000 : ℝ) := by',
              f'  have hn : (data.noise : ℝ) = ({rat(eta)} : ℝ) := by norm_num [data, noiseAllowance]',
              '  have result := valid.exact_recovery rounding_nonnegative y θ truth_in_hardware_box',
              '    (by intro a; rw [hn]; exact bounded_noise a)',
              '  intro i',
              '  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by',
              '    norm_num [data, IntegerBudget.toBudget, integerBudget]',
              '  simpa only [ht] using result i',
              '#check recovery','#print axioms recovery',
              f'def selectObservations (y : Fin 200 → Fin 2 → ℝ) : Vec {m} := '+vector([
                  f'y ⟨{item["sample"]}, by decide⟩ ⟨{item["axis"]}, by decide⟩'for item in records]),
              f'theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec {n})',
              '    (truth_in_hardware_box : θ ∈ Domain data.box)',
              f'    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis {P} k.val a θ| ≤',
              f'      ({rat(eta)} : ℝ)) : ∀ i, |run data (selectObservations y) {N} i - θ i| ≤ (1/1000 : ℝ) := by',
              '  apply recovery (selectObservations y) θ truth_in_hardware_box',
              '  intro a', '  fin_cases a']
    lines += [f'  · exact bounded_noise ⟨{item["sample"]}, by decide⟩ ⟨{item["axis"]}, by decide⟩'for item in records]
    lines += ['#check recovery_from_200','#print axioms recovery_from_200']
    if data.get('native_prior',{}).get('contained'):
        lines += [f'theorem native_hardware_box (θ : Vec {n}) (h : θ ∈ Domain data.box) :',
            '    ∀ i, (nativeLower i : ℝ) ≤ θ i ∧ θ i ≤ (nativeUpper i : ℝ) := by',
            '  have hb := (domain_iff data.box θ).mp h','  intro i',
            '  have hl : (nativeLower i : ℝ) ≤ lower data.box i := by',
            '    change (nativeLower i : ℝ) ≤ ((hardwareBox i).mid : ℝ) - ((hardwareBox i).rad : ℝ)',
            '    exact_mod_cast (native_box_rational i).1',
            '  have hu : upper data.box i ≤ (nativeUpper i : ℝ) := by',
            '    change ((hardwareBox i).mid : ℝ) + ((hardwareBox i).rad : ℝ) ≤ (nativeUpper i : ℝ)',
            '    exact_mod_cast (native_box_rational i).2',
            '  exact ⟨hl.trans (hb i).1, (hb i).2.trans hu⟩',
            '#print axioms native_hardware_box']
    for j in range(P,2*P):
        c,r=Q(data['hardware']['center'][j]),Q(data['hardware']['radii'][j])
        if c+r==18:
            lines += [f'theorem wedge_upper_boundary_{j} : upper data.box ⟨{j}, by decide⟩ = (18 : ℝ) := by',
                      '  norm_num [upper, data, hardwareBox]']
        if c-r==-18:
            lines += [f'theorem wedge_lower_boundary_{j} : lower data.box ⟨{j}, by decide⟩ = (-18 : ℝ) := by',
                      '  norm_num [lower, data, hardwareBox]']
    lines += ['end '+ns]
    write('P2SevenRecovery',lines,prefix)
    generated=[prefix+suffix for suffix in ('Numbers','Data','Recovery')]+[
        prefix+f'Matrix{i:02d}'for i in range(n)]
    manifest=dict(instance_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest(),
        sources={module:hashlib.sha256((ROOT/'formal/Risley'/(module+'.lean')).read_bytes()).hexdigest()
                 for module in generated})
    (ROOT/'experiments/results/lean_2026_09_29'/(prefix+'_assembly.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(dict(status='GENERATED_NOT_YET_LEAN_CHECKED',iterations=N,max_error_num=max(errors[-1]),error_denominator=E)))


if __name__=='__main__':main()
