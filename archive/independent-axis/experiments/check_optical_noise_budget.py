"""Audit a compiled noise-budget corollary and bind its runnable instance."""
import argparse
import hashlib
import json
from check_closed_optical_recovery import ROOT,EVIDENCE,passed


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('module')
    args=parser.parse_args();module=args.module
    manifest=json.loads((EVIDENCE/(module+'_assembly.json')).read_text());base=manifest['base']
    original=json.loads((EVIDENCE/(base+'_closed.json')).read_text())
    if original['instance_sha256']!=manifest['instance_sha256']:
        raise SystemExit('The imported theorem and base input do not match.')
    instance=ROOT/manifest['operational_instance']
    if sha(instance)!=manifest['operational_instance_sha256']:
        raise SystemExit('The runnable instance changed after proof generation.')
    for name,key in [(module,'source_sha256'),(module+'Recovery','facade_sha256')]:
        if sha(ROOT/'formal/Risley'/(name+'.lean'))!=manifest[key] or not passed(name):
            raise SystemExit('Missing matching kernel evidence: '+name)
    if not passed(base+'Recovery'):raise SystemExit('The imported recovery proof changed.')
    log=(EVIDENCE/(module+'.log')).read_text(encoding='utf-8')
    for theorem in ('recovery','recovery_from_200'):
        expected=f"'Risley.{module}.{theorem}' depends on axioms: [propext, Classical.choice, Quot.sound]"
        if expected not in log:raise SystemExit('Axiom audit did not match: '+theorem)
    result=dict(status='LEAN_KERNEL_CHECKED_RECOVERY',prefix=module,base=base,
                instance_sha256=sha(instance),final_source_sha256=manifest['source_sha256'],
                facade_source_sha256=manifest['facade_sha256'],
                noise=manifest['noise'],iterations=manifest['iterations'],target=manifest['target'],
                axioms=['propext','Classical.choice','Quot.sound'],
                scope='every truth in the unchanged declared hardware box and every bounded noise vector',
                implementation_scope='exact projected algorithm, reusing the fully checked optical and matrix bounds')
    (EVIDENCE/(module+'_closed.json')).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':main()
