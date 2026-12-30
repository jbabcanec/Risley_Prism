"""Audit a compiled concrete rational run and its exact input/source binding."""
import argparse
import hashlib
import json
from pathlib import Path
from check_closed_optical_recovery import ROOT, EVIDENCE, passed


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--instance',type=Path,default=EVIDENCE/'p2_seven_instance.json')
    parser.add_argument('--run',type=Path,default=EVIDENCE/'rational_run.json')
    args=parser.parse_args()
    data=json.loads(args.instance.read_text());prefix=data.get('prefix','P2Seven')
    run=json.loads(args.run.read_text())
    manifest=json.loads((EVIDENCE/(prefix+'_run_assembly.json')).read_text())
    if manifest['instance_sha256']!=digest(args.instance) or manifest['run_sha256']!=digest(args.run):
        raise SystemExit('Run inputs changed after proof generation.')
    for path,sha in manifest['sources'].items():
        if digest(ROOT/path)!=sha:raise SystemExit('Proof source changed: '+path)
    closed=json.loads((EVIDENCE/(prefix+'_closed.json')).read_text())
    if closed['instance_sha256']!=digest(args.instance):
        raise SystemExit('Universal theorem was checked against a different instance.')
    modules=json.loads((EVIDENCE/(prefix+'_run_modules.json')).read_text())
    for module in modules+[prefix+'Computed',prefix+'Recovery']:
        if not passed(module):raise SystemExit('Incomplete kernel evidence: '+module)
    log=(EVIDENCE/(prefix+'Computed.log')).read_text(encoding='utf-8')
    theorems=['computed_recovery']+(['actual_accuracy']if 'self_check'in run else [])
    for theorem in theorems:
        expected="'Risley."+prefix+'Computed.'+theorem+"' depends on axioms: [propext, Classical.choice, Quot.sound]"
        if expected not in log:raise SystemExit('Missing axiom audit: '+theorem)
    report=dict(status='LEAN_KERNEL_CHECKED_RATIONAL_RUN',prefix=prefix,
                instance_sha256=digest(args.instance),run_sha256=digest(args.run),
                final_source_sha256=digest(ROOT/'formal/Risley'/(prefix+'Computed.lean')),
                axioms=['propext','Classical.choice','Quot.sound'],
                theorems=theorems,iterations=run['iterations'],target='1/1000',
                compatible_truth_scope='every hardware in the declared box fitting these observations within the declared noise',
                control_truth_and_noise_also_proved='self_check'in run)
    (EVIDENCE/(prefix+'_computed_closed.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
