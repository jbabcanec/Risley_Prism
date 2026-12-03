"""Decision integration controls; never supply truth to the inverse search."""
import os
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
if '--local-deps' in sys.argv:
    sys.path.insert(0, str(ROOT/'.codex-deps'))
import numpy as np
import scipy
from risley_lattice.decision import decide18
from risley_lattice.decision_clock import rational_times, certify_actual_pair_ideal
from risley_lattice.model import LO, HI, battery_cases, vec2pat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local-deps', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--blind', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Refusing to overwrite prior evidence')
    tests, details = {}, {}
    mid, rad = rational_times(1600)
    tests['exact_clock_contains_every_rational_time'] = all(
        Fraction.from_float(float(m))-Fraction.from_float(float(r)) <= Fraction(k,20)
        <= Fraction.from_float(float(m))+Fraction.from_float(float(r))
        for k,(m,r) in enumerate(zip(mid,rad)))
    y = np.zeros((200,2))
    broad = decide18(y,eta=1e-8,tolerance=1000.,fit_seconds=1.,ambiguity_seconds=2.,global_seconds=1)
    details['whole_prior_positive_control'] = broad
    tests['positive_requires_compatible_point_and_whole_prior'] = (
        broad['status']=='SOLVED' and broad['parameters'] is not None
        and broad['stages']['global']['evidence']=='entire_original_prior_within_tolerance')
    flat = decide18(y,eta=1e-8,fit_seconds=1.,ambiguity_seconds=3.,global_seconds=1)
    details['automatic_flat_ambiguity'] = flat
    tests['flat_record_automatic_negative'] = flat['status']=='NOT_RECOVERABLE' and flat['parameters'] is None
    a,b = flat['ambiguity_endpoints']
    displaced = certify_actual_pair_ideal(a,b,y+.1,eta=1e-8,tolerance=.001)
    tests['witness_not_reused_for_another_record'] = not displaced['actual_accuracy_impossible']
    loose = certify_actual_pair_ideal(a,b,y,eta=1e-8,tolerance=1000.)
    tests['witness_not_reused_for_another_accuracy'] = not loose['actual_accuracy_impossible']
    x=(LO+HI)/2; x[3:9]=0.; x[14:18]=0.
    b=x.copy(); b[0]=.002
    equal = certify_actual_pair_ideal(x,b,y,eta=1e-8,tolerance=.001)
    tests['twice_tolerance_equality_is_not_impossible'] = not equal['actual_accuracy_impossible']
    truth = battery_cases(n=1)[0]
    target = vec2pat(truth)
    timeout = decide18(target,eta=1e-8,fit_seconds=.001,ambiguity_seconds=1.,global_seconds=1)
    details['fit_timeout'] = timeout
    tests['fit_timeout_stays_unresolved'] = timeout['status']=='UNRESOLVED' and timeout['can_recover'] is None
    if args.blind:
        # The truth only generates the observations. No candidate argument is supplied.
        blind = decide18(target,eta=1e-5,fit_seconds=60.,ambiguity_seconds=10.,global_seconds=2)
        details['blind_battery_case_1'] = blind
        tests['blind_run_has_honest_decision'] = blind['status'] in ('SOLVED','NOT_RECOVERABLE','UNRESOLVED')
        if blind['status']=='NOT_RECOVERABLE':
            a,b=blind['ambiguity_endpoints']
            tests['blind_negative_replays'] = certify_actual_pair_ideal(a,b,target,
                eta=1e-5,tolerance=.001)['actual_accuracy_impossible']
    rejected=0
    for change in ({'eta':-1}, {'eta':True}, {'eta':np.nan}, {'eta':1j},
                   {'tolerance':0}, {'tolerance':np.ones(17)}, {'tolerance':True},
                   {'tolerance':1j}, {'candidate':np.zeros(18)},
                   {'fit_seconds':0}, {'ambiguity_seconds':False},
                   {'global_seconds':0}, {'global_seconds':1.5}, {'global_seconds':61}):
        options=dict(eta=1e-8); options.update(change)
        try:
            decide18(y,**options)
        except (ValueError, TypeError):
            rejected+=1
    tests['invalid_inputs_rejected'] = rejected==14
    report=dict(tests=tests,all_passed=all(tests.values()),details=details,
        truth_usage='generation only; no inverse initialization, prior restriction or stopping rule',
        positive_control_scope='broad tolerance covering full prior; not a narrow optical exclusion result',
        runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__),
        source_hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
            ('risley_lattice/decision.py','risley_lattice/decision_clock.py',
             'risley_lattice/ambiguity_search.py','risley_lattice/global_decision.py')})
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
    print(json.dumps(dict(tests=tests,all_passed=report['all_passed'],
        outcomes={k:v.get('status') for k,v in details.items()},output=str(args.output)),indent=2))
    if not report['all_passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
