"""Materialize separate, small kernel proofs connecting the field literals."""
from pathlib import Path
from fractions import Fraction as Q
import re,sys
HERE=Path(__file__).resolve().parent

def create():
    rules=[]
    tags=[]
    for block in (HERE/'Panels.lean').read_text(encoding='utf-8').split('def run')[1:]:
        tag=block[:2]
        tags.append(tag)
        data=block.splitlines()
        scaled=int(data[1].split()[4])
        q=Q(scaled,10**30)
        keys=data[8].strip()
        rules.append(f"""theorem rule_{tag} (ok : run{tag}.audit = true) : run{tag}.Complete := by
  apply run{tag}.certified pts{tag} ({q}) _ _ (fun sub he budget p cov =>
    field_{tag} sub he budget p cov) ok
  · rw [show run{tag}.four = {keys} from rfl]
    intro i
    fin_cases i <;> norm_num [toSpot,iScale,pts{tag}]
  · rw [show run{tag}.radiusSq = {scaled} from rfl]
    norm_num [iScale]
""")
    assert tags==[c+str(k) for c in 'DST' for k in range(1,5)]
    printAx=lambda p:''.join(f'#print axioms PhaseScan.{p}_{t}\n' for t in tags)
    generic='import Complete\nimport Field\nimport Panels\n\nnamespace PhaseScan\n\n'
    generic+='\n'.join(rules)+'\nend PhaseScan\n\n'+printAx('rule')
    results='import PanelRules\nimport Numerics\n\nnamespace PhaseScan\n\n'
    results+=''.join(f'theorem verified_{t} : run{t}.Complete := rule_{t} numeric_{t}\n' for t in tags)
    results+='\nend PhaseScan\n\n'+printAx('verified')
    for file,text in [('PanelRules.lean',generic),('Results.lean',results)]:
        path=HERE/file
        if '--write' in sys.argv: path.write_bytes(text.encode())
        if path.read_bytes()!=text.encode(): raise ValueError(file)
    print('PASS regenerated 12 field implications and result theorems')
if __name__=='__main__': create()
