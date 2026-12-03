"""Synchronize and check the reusable recovery proof, outside Dropbox."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
BUILD=Path('C:/Users/josep/lean/risley')
MODULES=['UniformRecovery','DerivativeBridge','SecondOrderBridge','RationalEnclosure',
         'TrigTrace','OpticalExpr','OpticalEnclosure','PrismChain','RationalBudget',
         'IntegerBudget','OpticalRecovery','CertifiedRecovery','RationalStep','CheckerControls']


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    sources=[]
    for name in MODULES:
        path=ROOT/'formal'/'Risley'/(name+'.lean')
        target=BUILD/'Risley'/path.name
        shutil.copy2(path,target)
        sources.append(dict(module=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            source_copy_matches=target.read_bytes()==path.read_bytes()))
    shutil.copy2(ROOT/'formal/Risley.lean',BUILD/'Risley.lean')
    start=time.time()
    run=subprocess.run(['lake','build','Risley.RationalStep','Risley.PrismChain','Risley.CheckerControls'],
                       cwd=BUILD,capture_output=True,text=True,encoding='utf-8',errors='replace')
    log=run.stdout+run.stderr
    result_dir=ROOT/'experiments/results/lean_2026_09_29';result_dir.mkdir(parents=True,exist_ok=True)
    (result_dir/'recovery_core.log').write_text(log,encoding='utf-8')
    result=dict(exit_code=run.returncode,seconds=round(time.time()-start,3),sources=sources,
                rejected_axiom_found=any(word in log for word in ['sorryAx','Lean.ofReduceBool']))
    (result_dir/'recovery_core.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='sources'}),flush=True)
    if run.returncode:print(log[-7000:])
    raise SystemExit(run.returncode or result['rejected_axiom_found'])


if __name__=='__main__':main()
