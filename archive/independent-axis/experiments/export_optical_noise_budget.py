"""Reuse a closed optical/matrix proof with a new checked noise/step budget.

No optical enclosure or preconditioner changes. The final theorem imports
the original recovery proof and checks only the new finite error table.
"""
import argparse
import hashlib
import json
from pathlib import Path
from fractions import Fraction as Q
from lean_optical_producer import ROOT,ceil,rat


def vec(items):return '!['+', '.join(items)+']'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,required=True)
    parser.add_argument('--noise',required=True)
    parser.add_argument('--suffix',default='Operational')
    args=parser.parse_args()
    instance=json.loads(args.instance.read_text());base=instance.get('prefix','P2Seven')
    name=base+args.suffix;ns='Risley.'+name;bns='Risley.'+base
    n=len(instance['C']);m=len(instance['records']);P=(n-6)//4;E=10**12
    eta=Q(args.noise)
    if eta<0:raise ValueError('Noise must be nonnegative.')
    B=[[Q(v)for v in row]for row in instance['B']]
    C=[[Q(v)for v in row]for row in instance['C']]
    forcing=[ceil((sum(map(abs,C[i]))*eta+Q(instance['rounding'][i]))*E)for i in range(n)]
    errors=[[ceil(Q(v)*E)for v in instance['hardware']['radii']]]
    for _ in range(100):
        errors.append([ceil(sum(B[i][j]*errors[-1][j]for j in range(n)))+forcing[i]for i in range(n)])
        if max(errors[-1])<=E//1000:break
    if max(errors[-1])>E//1000:raise ArithmeticError('This sufficient noise budget does not close.')
    N=len(errors)-1
    lines=[f'import Risley.{base}Recovery','namespace '+ns,
           'open Risley.UniformRecovery Risley.OpticalRecovery Risley.CertifiedRecovery',
           'open scoped BigOperators','set_option maxRecDepth 1000000','set_option maxHeartbeats 0',
           f'def integerBudget : IntegerBudget {n} {N} where',
           f'  matrixScale := {bns}.integerBudget.matrixScale',
           f'  errorScale := {bns}.integerBudget.errorScale',
           f'  matrix := {bns}.integerBudget.matrix',
           '  forcing := '+vec(list(map(str,forcing))),
           '  errors := '+vec([vec(list(map(str,row)))for row in errors]),
           '  targetNumerator := 1','  targetDenominator := 1000',
           'theorem budget_valid : integerBudget.Valid := by decide +kernel',
           f'def data : Data {n} {m} {N} where']
    for field in ('box','expressions','values','gradient','pointGradient','hessian','preconditioner','rounding'):
        lines += [f'  {field} := {bns}.data.{field}']
    lines += ['  budget := integerBudget.toBudget','  noise := '+rat(eta),
              'theorem valid : Valid data where']
    for field in ('radii','optical','gradient','pointGradient','hessian','matrix'):
        lines += [f'  {field} := {bns}.valid.{field}']
    lines += ['  initial := by decide +kernel','  forcing := by decide +kernel',
              '  budget := integerBudget.toBudget_valid budget_valid',
              f'theorem recovery (y : Vec {m}) (θ : Vec {n})',
              '    (truth_in_hardware_box : θ ∈ Domain data.box)',
              f'    (bounded_noise : ∀ a, |y a - forward data.expressions θ a| ≤ ({rat(eta)} : ℝ)) :',
              f'    ∀ i, |run data y {N} i - θ i| ≤ (1/1000 : ℝ) := by',
              f'  have hn : (data.noise : ℝ) = ({rat(eta)} : ℝ) := by norm_num [data]',
              f'  have result := valid.exact_recovery {bns}.rounding_nonnegative y θ truth_in_hardware_box',
              '    (by intro a; rw [hn]; exact bounded_noise a)',
              '  intro i','  have ht : (data.budget.target i : ℝ) = (1/1000 : ℝ) := by',
              '    norm_num [data, IntegerBudget.toBudget, integerBudget]',
              '  simpa only [ht] using result i',
              '#check recovery','#print axioms recovery',
              f'theorem recovery_from_200 (y : Fin 200 → Fin 2 → ℝ) (θ : Vec {n})',
              '    (truth_in_hardware_box : θ ∈ Domain data.box)',
              f'    (bounded_noise : ∀ k a, |y k a - Risley.PrismChain.forwardAxis {P} k.val a θ| ≤',
              f'      ({rat(eta)} : ℝ)) :',
              f'    ∀ i, |run data ({bns}.selectObservations y) {N} i - θ i| ≤ (1/1000 : ℝ) := by',
              f'  apply recovery ({bns}.selectObservations y) θ truth_in_hardware_box',
              '  intro a','  fin_cases a']
    lines += [f'  · exact bounded_noise ⟨{r["sample"]}, by decide⟩ ⟨{r["axis"]}, by decide⟩'for r in instance['records']]
    lines += ['#check recovery_from_200','#print axioms recovery_from_200','end '+ns]
    path=ROOT/'formal/Risley'/(name+'.lean');path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    facade=ROOT/'formal/Risley'/(name+'Recovery.lean')
    facade.write_text(f'import Risley.{name}\nnamespace {ns}\ndef noiseAllowance : ℚ := data.noise\nend {ns}\n',encoding='utf-8')
    operational=dict(instance,prefix=name,noise=str(eta),iterations=N,
                     forcing=[str(Q(v,E))for v in forcing],
                     errors=[[str(Q(v,E))for v in row]for row in errors],
                     status='GENERATED_NOT_YET_LEAN_CHECKED',reused_optical_base=base)
    operational_path=ROOT/'experiments/results/lean_2026_09_29'/(name+'_instance.json')
    operational_path.write_text(json.dumps(operational,indent=2)+'\n')
    manifest=dict(status='GENERATED_NOT_YET_LEAN_CHECKED',module=name,base=base,
                  instance_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest(),
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  facade_sha256=hashlib.sha256(facade.read_bytes()).hexdigest(),
                  operational_instance=str(operational_path.relative_to(ROOT)),
                  operational_instance_sha256=hashlib.sha256(operational_path.read_bytes()).hexdigest(),
                  noise=str(eta),iterations=N,maximum_error_numerator=max(errors[-1]),
                  error_denominator=E,target='1/1000')
    (ROOT/'experiments/results/lean_2026_09_29'/(name+'_assembly.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest))


if __name__=='__main__':main()
