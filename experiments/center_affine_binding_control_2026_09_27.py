"""Generic affine cap arithmetic and fail-closed source guards; no optics."""
from fractions import Fraction as F
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.affine_fiber_profile_2026_09_27 import interval_affine_problem
from risley_lattice import center_affine_binding_2026_09_27 as binding
from risley_lattice import center_extension_compiler_2026_09_27 as compiler


def main():
    checks=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def refuses(call):
        try:call();return False
        except (ValueError,TypeError,KeyError):return True
    Z=((50,200),(2,15),(-5,5),(-5,5));zero=((0,0),)*4
    p=interval_affine_problem(((0,0),)*2,(zero,zero),(-50,2),Z,(F(1),F(3)))
    proof=binding.compatibility_amplitude_premise(p,data_radius=F(511,10),profile_threshold=F(1,10))
    check('unequal exact row allowances plus threshold retained',proof['effective_row_tolerances']==(F(11,10),F(31,10)))
    check('cap uses maximum absolute coordinate with error',proof['sufficient_compatible_output_cap']==F(511,10))
    check('cap equality is accepted',proof['data_cap_verified'] and proof['data_radius']==F(511,10))
    check('one-sided negative target handled by absolute value',proof['sufficient_compatible_output_cap']>50)
    check('cap does not prove physical existence or supplied noise',proof['physical_existence_proved'] is False and proof['measurement_or_storage_error_bound_verified'] is False)
    check('larger threshold requires a new cap',refuses(lambda:binding.compatibility_amplitude_premise(p,data_radius=F(511,10),profile_threshold=F(1,5))))
    check('amplitude threshold endpoint refused',refuses(lambda:binding.compatibility_amplitude_premise(p,data_radius=binding.SECOND_THRESHOLD)))
    check('negative cap refused',refuses(lambda:binding.compatibility_amplitude_premise(p,data_radius=-1)))
    check('negative excess threshold refused',refuses(lambda:binding.compatibility_amplitude_premise(p,profile_threshold=-1)))
    changed=interval_affine_problem(p['beta'],p['matrix'],(-51,2),Z,p['allowances'])
    check('changed targets affect cap',refuses(lambda:binding.compatibility_amplitude_premise(changed,data_radius=51)))
    unbounded=interval_affine_problem(p['beta'],p['matrix'],(-1000,2),Z,p['allowances'])
    universal=binding.compatibility_amplitude_premise(unbounded)
    check('universal mode imposes no moderate-output restriction',universal['data_radius'] is None and universal['sufficient_compatible_output_cap']==1001)
    check('universal mode does not claim data cap checked',universal['data_cap_verified'] is False)
    # If residual_i<=eta_i+t, triangle inequality supplies the cap. This
    # scalar boundary identity is not a record or physical model evaluation.
    check('triangle allowance identity includes threshold exactly once',abs(F(-50))+F(1)+F(1,10)==proof['sufficient_compatible_output_cap'])
    forbidden=AssertionError('No numerical optical evaluation is authorized')
    with patch.object(compiler,'evaluate_dag',side_effect=forbidden),\
         patch.object(compiler,'verify_evaluation',side_effect=forbidden):
        check('unresolved enclosure cannot bind an affine data problem',refuses(lambda:
            binding.extension_affine_problem(None,{},dict(status='unresolved'),p['targets'],p['allowances'])))
        check('malformed binding proof fails closed',not binding.verify_extension_affine_problem(None,{}, {},p['targets']))
        check('malformed combined profile proof fails closed',not binding.verify_extension_profile(None,{}, {},p['targets'],{}))
    files=('risley_lattice/center_affine_binding_2026_09_27.py',
        'paper/CENTER_AFFINE_BINDING_2026_09_27.md',
        'experiments/center_affine_binding_control_2026_09_27.py',
        'risley_lattice/center_extension_compiler_2026_09_27.py',
        'risley_lattice/profile_accuracy_bridge_2026_09_27.py',
        'risley_lattice/affine_fiber_profile_2026_09_27.py')
    report=dict(status='PASS',check_count=len(checks),checks=checks,
        optical_expression_evaluations=0,optical_observations=0,optical_states=0,
        actual_optical_graph_contractions=0,physical_existence_proved=False,
        positive_optical_adapter_execution=False,
        source_sha256={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files})
    output=ROOT/'experiments/results/universal_attack_2026_09_27/center_affine_binding_control.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',checks=len(checks),report=str(output))))


if __name__=='__main__':main()
