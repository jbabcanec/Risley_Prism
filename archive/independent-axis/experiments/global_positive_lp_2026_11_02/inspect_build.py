"""Build and bind full-record global LP components; never optimize them."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice.global_positive_lp import prepare_global_positive_lp
from risley_lattice.model import LO,HI


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',type=Path,default=ROOT/'experiments/global_recovery_2026_11_01/discovery/record.json')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--build',action='store_true',help='Compile every component, without solving')
    parser.add_argument('--without-temporal',action='store_true',help='Explicit structural diagnostic: omit redundant temporal overlay')
    parser.add_argument('--without-minors',action='store_true',help='Explicit structural diagnostic: omit redundant shared-factor minors')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite an existing receipt')
    wire = args.record.read_bytes(); record = json.loads(wire)
    if (record['model'] != 'independent_axis' or record['clock'] != 'ideal_k_over_20'
            or record['n_samples'] != 200 or record['prior_lower'] != LO.tolist()
            or record['prior_upper'] != HI.tolist()):
        raise ValueError('Expected the full200 independent-axis original-prior record')
    started = time.monotonic()
    plan = prepare_global_positive_lp(record['positions'],eta=record['eta'])
    print(json.dumps(dict(phase='prepared',components=plan.component_count,
                         elapsed_seconds=time.monotonic()-started)),flush=True)
    audits = []
    if args.build:
        for index in range(plan.component_count):
            began = time.monotonic()
            graph,lp,audit = plan.build_component(index,with_temporal=not args.without_temporal,
                                                append_minors=not args.without_minors)
            audit['construction_seconds'] = time.monotonic()-began
            audits.append(audit)
            print(json.dumps(dict(phase='built',component=index,lp=audit['lp'],
                construction_seconds=audit['construction_seconds'])),flush=True)
            del graph,lp
    result = dict(status='BUILT_NOT_SOLVED' if args.build else 'INSPECTED_NOT_SOLVED',
        record_sha256=hashlib.sha256(wire).hexdigest(),record_path=str(args.record.resolve()),
        plan=plan.inspection,component_builds=audits,all_components_built=len(audits)==plan.component_count,
        total_seconds=time.monotonic()-started,optimizer_calls=0,smt_calls=0,
        physical_feasibility_proved=False,requested_accuracy_proved=False,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps(dict(status=result['status'],components=plan.component_count,
                         built=len(audits),total_seconds=result['total_seconds'])),flush=True)


if __name__ == '__main__':
    main()
