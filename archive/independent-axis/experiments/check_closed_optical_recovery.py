"""Check the final recovery theorem only after all concrete premises passed.

The optional wait coordinates compiler processes in this active task. It does
not create a scheduled task or treat elapsed time as successful verification.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
EVIDENCE=ROOT/'experiments/results/lean_2026_09_29'


def passed(module):
    report=EVIDENCE/(module+'.json')
    if not report.exists():return False
    try:entries=json.loads(report.read_text())
    except json.JSONDecodeError:return False
    files=sorted((ROOT/'formal/Risley').glob(module+'Part*.lean'))+[ROOT/'formal/Risley'/(module+'.lean')]
    if len(entries)!=len(files):return False
    return all(item['exit_code']==0 and item['source_copy_matches']
               and not item.get('rejected_axiom_found',False)
               and item.get('dependencies_unchanged',True)
               and item['sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
               for item,path in zip(entries,files))


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=EVIDENCE/'p2_seven_instance.json')
    parser.add_argument('--wait',action='store_true')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text());prefix=data.get('prefix','P2Seven')
    manifest=json.loads((EVIDENCE/(prefix+'_assembly.json')).read_text())
    if manifest['instance_sha256']!=hashlib.sha256(args.instance.read_bytes()).hexdigest():
        raise SystemExit('The instance changed after proof-source generation.')
    for module,digest in manifest['sources'].items():
        if digest!=hashlib.sha256((ROOT/'formal/Risley'/(module+'.lean')).read_bytes()).hexdigest():
            raise SystemExit('A generated proof source changed after assembly: '+module)
    modules=[prefix+'Numbers']+[prefix+f'Matrix{i:02d}'for i in range(len(data['C']))]
    modules += [item[k]['module']for item in data['records']for k in ('box','point')]
    previous=None
    while True:
        pending=[module for module in modules if not passed(module)]
        if not pending:break
        if pending!=previous:print(json.dumps(dict(pending=len(pending),modules=pending[:8],
                                                  additional_pending=max(0,len(pending)-8))),flush=True)
        if not args.wait:raise SystemExit('Prerequisite proofs are incomplete.')
        previous=pending
        time.sleep(10)
    for suffix in ('Data','Recovery'):
        result=subprocess.run([sys.executable,str(ROOT/'experiments/check_lean_generated.py'),
                               prefix+suffix,'--memory','8192'],cwd=ROOT)
        if result.returncode:raise SystemExit(result.returncode)
    log=(EVIDENCE/(prefix+'Recovery.log')).read_text(encoding='utf-8')
    if 'depends on axioms: [propext, Classical.choice, Quot.sound]'not in log:
        raise SystemExit('Final theorem axiom audit did not match the expected foundations.')
    result=dict(status='LEAN_KERNEL_CHECKED_RECOVERY',prefix=prefix,
                instance_sha256=hashlib.sha256(args.instance.read_bytes()).hexdigest(),
                final_source_sha256=hashlib.sha256((ROOT/'formal/Risley'/(prefix+'Recovery.lean')).read_bytes()).hexdigest(),
                checked_premise_modules=modules,axioms=['propext','Classical.choice','Quot.sound'],
                noise=data['noise'],iterations=data['iterations'],target='1/1000',
                scope='every truth in the declared box and every componentwise bounded observation error',
                implementation_scope='exact projected algorithm; separate rational-step soundness theorem')
    (EVIDENCE/(prefix+'_closed.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
