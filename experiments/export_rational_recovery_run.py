"""Produce Lean proofs for all optical evaluations in an exact rational run.

Shared graphs group every observation at one iterate, avoiding duplicate
elementary-function certificates. The producer is untrusted until Lean passes.
"""
import argparse
import json
import hashlib
from pathlib import Path
from lean_optical_producer import ROOT,Q,Ball,Graph,emit,rat


def vec(items):return '!['+', '.join(items)+']'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    directory=ROOT/'experiments/results/lean_2026_09_29'
    parser.add_argument('--instance',type=Path,default=directory/'p2_seven_instance.json')
    parser.add_argument('--run',type=Path,default=directory/'rational_run.json')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text());run=json.loads(args.run.read_text())
    prefix=data.get('prefix','P2Seven');m=len(data['records']);n=len(data['hardware']['center']);P=(n-6)//4
    N=run['iterations'];modules=[]
    input_points=run['points'][:N]+([run['self_check']['truth']]if 'self_check'in run else [])
    for k,point_values in enumerate(input_points):
        g=Graph([Ball(Q(x),Q(0))for x in point_values])
        roots=[g.axis(P,item['sample'],item['axis'])for item in data['records']]
        actual=[[str(g.nodes[a].ball.mid),str(g.nodes[a].ball.rad)]for a in roots]
        if k<N and actual!=run['values'][k]:raise ValueError('recomputed optical trace differs from recorded run')
        name=prefix+(f'RunStep{k:02d}'if k<N else 'RunTruth');modules.append(name)
        path=ROOT/'formal/Risley'/(name+'.lean');first=data['records'][0]
        emit(g,P,first['sample'],first['axis'],roots[0],0,path,6000)
        parts=sorted(path.parent.glob(name+'Part*.lean'));last=parts[-1]
        extra=[f'def expressions : Fin {m} → Expr {n} := '+vec([
            f'Risley.PrismChain.axisExpr {P} {item["sample"]} ⟨{item["axis"]}, by decide⟩'for item in data['records']]),
            f'def values : Fin {m} → Ball := '+vec([f'b{a}'for a in roots])]
        for a,(item,root)in enumerate(zip(data['records'],roots)):
            extra += [f'theorem model_{a} : e{root} = Risley.PrismChain.axisExpr {P} {item["sample"]} ⟨{item["axis"]}, by decide⟩ := by with_unfolding_all rfl',
                f'theorem output_{a} : Certified box (expressions ⟨{a}, by decide⟩) (values ⟨{a}, by decide⟩) := by',
                f'  change Certified box (Risley.PrismChain.axisExpr {P} {item["sample"]} ⟨{item["axis"]}, by decide⟩) b{root}',
                f'  rw [← model_{a}]; exact h{root}']
        extra += ['theorem outputs : ∀ a, Certified box (expressions a) (values a) := by',
                  '  intro a','  fin_cases a']+[f'  · exact output_{a}'for a in range(m)]
        content=last.read_text(encoding='utf-8').replace('end Risley.'+name,
            '\n'.join(extra)+'\nend Risley.'+name)
        last.write_text(content,encoding='utf-8')
        print('GENERATED',name,'nodes',len(g.nodes),'trig',len(g.trigs),flush=True)
    ns='Risley.'+prefix+'Computed'
    lines=['import Risley.RationalStep',f'import Risley.{prefix}Recovery']+[
        'import Risley.'+module for module in modules]+['namespace '+ns,
        'open Risley.UniformRecovery Risley.OpticalRecovery Risley.RationalStep',
        'open Risley.OpticalEnclosure', 'open scoped BigOperators',
        'set_option maxRecDepth 100000','set_option maxHeartbeats 0',
        f'def run : Run Risley.{prefix}.data where',
        '  observations := '+vec([rat(Q(v))for v in run['observations']]),
        '  points := '+vec([vec([rat(Q(v))for v in row])for row in run['points']]),
        '  values := '+vec([f'Risley.{name}.values'for name in modules[:N]]),
        'theorem run_valid : run.Valid where',
        '  initial := by decide +kernel','  membership := by decide +kernel',
        '  equation := by','    intro k','    funext i',
        '    fin_cases k <;> fin_cases i <;> decide +kernel',
        '  precision := by decide +kernel',
        '  optical := by','    intro k a','    fin_cases k']
    for k,name in enumerate(modules[:N]):
        lines += [f'    · have hb : point (run.points (⟨{k}, by decide⟩ : Fin {N}).castSucc) = Risley.{name}.box := by',
                  '        funext i','        fin_cases i <;> with_unfolding_all rfl',
                  f'      rw [hb]; exact Risley.{name}.outputs a']
    lines += [f'theorem computed_recovery (θ : Vec {n})',
        f'    (truth_in_hardware_box : θ ∈ Domain Risley.{prefix}.data.box)',
        f'    (bounded_noise : ∀ a, |(run.observations a : ℝ)-forward Risley.{prefix}.data.expressions θ a| ≤',
        f'      ({rat(Q(data["noise"]))} : ℝ)) :',
        f'    ∀ i, |(run.points (Fin.last {N}) i : ℝ)-θ i| ≤ (1/1000 : ℝ) := by',
        f'  have hn : (Risley.{prefix}.data.noise : ℝ) = ({rat(Q(data["noise"]))} : ℝ) := by',
        f'    norm_num [Risley.{prefix}.data, Risley.{prefix}.noiseAllowance]',
        f'  have result := Run.Valid.recovery Risley.{prefix}.valid run_valid θ truth_in_hardware_box',
        '    (by intro a; rw [hn]; exact bounded_noise a)',
        '  intro i',f'  have ht : (Risley.{prefix}.data.budget.target i : ℝ) = (1/1000 : ℝ) := by',
        f'    norm_num [Risley.{prefix}.data, IntegerBudget.toBudget, Risley.{prefix}.integerBudget]',
        '  simpa only [ht] using result i', '#print axioms computed_recovery']
    if 'self_check'in run:
        truth_module='Risley.'+prefix+'RunTruth'
        base='Risley.'+prefix
        lines += [f'def truth : Vec {n} := center {truth_module}.box',
            f'theorem truth_mem : truth ∈ Domain {base}.data.box := by',
            f'  have h : ∀ i, |({truth_module}.box i).mid - ({base}.data.box i).mid| ≤ ({base}.data.box i).rad := by decide +kernel',
            '  intro i',f'  change |(({truth_module}.box i).mid : ℝ) - (({base}.data.box i).mid : ℝ)| ≤ (({base}.data.box i).rad : ℝ)',
            '  exact_mod_cast h i',
            f'theorem noise_fit : ∀ a, |(run.observations a : ℝ)-forward {base}.data.expressions truth a| ≤ ({base}.data.noise : ℝ) := by',
            f'  have hn : ∀ a, |run.observations a - ({truth_module}.values a).mid| + ({truth_module}.values a).rad ≤ {base}.data.noise := by decide +kernel',
            '  intro a',
            f'  have hv := (({truth_module}.outputs a).sound truth (center_mem {truth_module}.box (by decide +kernel))).2',
            f'  change |forward {base}.data.expressions truth a - (({truth_module}.values a).mid : ℝ)| ≤ (({truth_module}.values a).rad : ℝ) at hv',
            f'  have hnr : |(run.observations a : ℝ) - (({truth_module}.values a).mid : ℝ)| + (({truth_module}.values a).rad : ℝ) ≤ ({base}.data.noise : ℝ) := by exact_mod_cast hn a',
            f'  have ht := abs_sub_le (run.observations a : ℝ) (({truth_module}.values a).mid : ℝ) (forward {base}.data.expressions truth a)',
            f'  rw [abs_sub_comm (({truth_module}.values a).mid : ℝ)] at ht',
            '  linarith',
            f'theorem actual_accuracy : ∀ i, |(run.points (Fin.last {N}) i : ℝ)-truth i| ≤ (1/1000 : ℝ) := by',
            f'  have result := Run.Valid.recovery {base}.valid run_valid truth truth_mem noise_fit',
            '  intro i',f'  have ht : ({base}.data.budget.target i : ℝ) = (1/1000 : ℝ) := by',
            f'    norm_num [{base}.data, IntegerBudget.toBudget, {base}.integerBudget]',
            '  simpa only [ht] using result i','#print axioms actual_accuracy']
    lines += ['end '+ns]
    (ROOT/'formal/Risley'/(prefix+'Computed.lean')).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (directory/(prefix+'_run_modules.json')).write_text(json.dumps(modules,indent=2)+'\n')
    sources=[path for module in modules+[prefix+'Computed']
             for path in sorted((ROOT/'formal/Risley').glob(module+'Part*.lean'))+
             [ROOT/'formal/Risley'/(module+'.lean')]]
    manifest=dict(instance_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest(),
                  run_sha256=hashlib.sha256(args.run.read_bytes()).hexdigest(),
                  sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in sources})
    (directory/(prefix+'_run_assembly.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print('GENERATED_NOT_YET_LEAN_CHECKED',flush=True)


if __name__=='__main__':main()
