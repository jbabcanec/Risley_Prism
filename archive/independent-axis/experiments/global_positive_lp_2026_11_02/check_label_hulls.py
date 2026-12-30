"""Replay the complete retained-label projection; no new optical cases/solves."""
import argparse
from fractions import Fraction as F
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from risley_lattice import recoverability_label_hulls as hulls
from risley_lattice import recoverability_prior_cuts as cuts


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('Refusing to overwrite proof controls')
    checks={};start=time.monotonic()
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks[name]=True
    def reject(name,call):
        try:call()
        except (TypeError,ValueError):checks[name]=True
        else:raise AssertionError('Accepted '+name)
    record=json.loads(cuts.RECORD.read_text())
    with patch('subprocess.Popen',side_effect=AssertionError('Unexpected backend launch')), \
         patch('scipy.optimize.linprog',side_effect=AssertionError('Unexpected optimization')):
        prepared=cuts.prepare_necessary_speed_cuts(record['positions'],eta=F(record['eta']))
        result=hulls.project_assignment_hulls(prepared)
        check('all432554 labels freshly projected',result['status']=='APPLIED'
              and result['retained_labels_projected']==432554 and result['all_labels_covered_exactly_once'])
        check('all433 dependencies reauthenticated',result['dependencies_checked']==433)
        check('fresh exact angle grid replay',result['exact_grid_freshly_replayed'])
        check('continuous physical angles retained',result['native_angles_remain_continuous'])
        check('nonzero original components',result['all_label_minimum_abs_wedge_exact']==[[79,128],[105,128],[157,128]]
              and result['zero_amplitude_lower_bound_label_counts']==[0,0,0])
        check('input binding exact',result['input_binding']==prepared.evidence['input_binding']
              and result['input_sha256']==prepared.evidence['input_sha256'])
        check('six complete assignment counts',[r['retained_labels'] for r in result['assignments']]
              ==[82304,78126,65588,65970,68859,71707])
        wedges=[((-18,F(-79,128)),(F(377,128),18),(-18,F(-317,128))),
                ((-18,F(-79,128)),(-18,F(-53,32)),(F(567,128),18)),
                ((F(143,64),18),(-18,F(-105,128)),(-18,F(-317,128))),
                ((F(285,128),18),(-18,F(-215,128)),(-18,F(-157,128))),
                ((-18,F(-159,128)),(-18,F(-105,128)),(F(567,128),18)),
                ((-18,F(-161,128)),(F(377,128),18),(-18,F(-157,128)))]
        phases=[((-18,18),(F(-27,2),18),(-18,F(27,2))),
                ((-18,18),(-18,F(63,4)),(F(-45,4),18)),
                ((F(-45,4),18),(-18,18),(-18,F(27,2))),
                ((F(-45,4),18),(-18,F(27,2)),(-18,18)),
                ((-18,F(63,4)),(-18,18),(-9,18)),
                ((-18,F(63,4)),(F(-45,4),18),(-18,18))]
        for index,row in enumerate(result['assignments']):
            actual=tuple(tuple(F(*v) for v in pair) for pair in row['native_wedge_bounds_exact'])
            phase=tuple(tuple(F(*v) for v in pair) for pair in row['native_phase_bounds_exact'])
            check('exact projected wedges '+str(index),actual==wedges[index])
            check('exact projected phases '+str(index),phase==phases[index])
            check('strict data-derived amplitude floors '+str(index),all(not lo<=0<=hi for lo,hi in actual))
            check('native prior still encloses projected angles '+str(index),
                  all(-18<=lo<=hi<=18 for lo,hi in actual+phase))
        check('no physical feasibility or recovery claim',not result['physical_feasibility_proved']
              and not result['requested_accuracy_proved'])
        reject('imported output not authentication',lambda:hulls.project_assignment_hulls(result))
        reject('duck typed snapshot rejected',lambda:hulls.project_assignment_hulls(SimpleNamespace(evidence=prepared.evidence)))
        # Exercise warm verifier cache: explicit fresh replay must still occur.
        angles=importlib.import_module('native_amplitude_angles_v2')
        with patch.object(angles,'verify',return_value=False):
            reject('warm cache cannot bypass fresh grid replay',lambda:hulls.project_assignment_hulls(prepared))
        actual_sha=hulls.evidence.sha
        grid_path=hulls.evidence.BASE/'algebra/native_amplitude_angle_grid_v2.json'
        with patch.object(hulls.evidence,'sha',side_effect=lambda path:'0'*64 if Path(path)==grid_path else actual_sha(path)):
            reject('changed transitive dependency rejected',lambda:hulls.project_assignment_hulls(prepared))
        read_bytes=Path.read_bytes
        state_path=hulls.evidence.RECEIPT.with_name('signed_first_speed_half_01.remaining.bin')
        with patch.object(Path,'read_bytes',lambda path:read_bytes(path)[:-60] if path==state_path else read_bytes(path)):
            reject('state changed after dependency audit rejected',lambda:hulls.project_assignment_hulls(prepared))
        raw=hulls._read_bound(state_path,prepared.evidence['dependency_hashes'])
        import numpy as np
        state=np.frombuffer(raw,dtype=cuts.STATE_DTYPE)
        altered=prepared.evidence;altered['joint_assignments'][0]['retained_labels']-=1
        reject('component count change rejected',lambda:hulls._assignment_membership(state,altered))
        altered=prepared.evidence;altered['joint_assignments'].pop()
        reject('missing assignment rejected',lambda:hulls._assignment_membership(state,altered))
        outside=cuts.prepare_necessary_speed_cuts(record['positions'],eta=F(record['eta'])+F(1,10**100))
        no_hull=hulls.project_assignment_hulls(outside)
        check('outside proved transfer no hull applied',no_hull['status']=='NOT_APPLICABLE' and not no_hull['assignments'])
    report=dict(status='PASS',check_count=len(checks),checks=checks,projection=result,
        elapsed_seconds=time.monotonic()-start,optimizer_calls=0,optical_forward_calls=0,
        source_sha256=hashlib.sha256(Path(hulls.__file__).read_bytes()).hexdigest(),
        test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(report,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({k:report[k] for k in ('status','check_count','elapsed_seconds','optimizer_calls','optical_forward_calls')}),flush=True)


if __name__=='__main__':main()
