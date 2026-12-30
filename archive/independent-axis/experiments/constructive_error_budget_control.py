"""Finite rotor/shape/arithmetic budget composition; no optical records."""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'

import json
import sys
from fractions import Fraction as F
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.constructive_tolerance_bridge import certify_fixed_rotor_shape_map
from risley_lattice.constructive_error_budget import (finite_iteration_budget,
                                                     outward,serializable)


def main():
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    broad=json.loads(source.read_text())['startup_boxes'][-1]['certificate']
    cases=[]
    for epsilon in (F(1,16),F(1,1024),F(1,4096)):
        cert=certify_fixed_rotor_shape_map(broad['center'],broad['radii'],
                                         broad['left_inverse_binary'],float(epsilon),
                                         estimated_speed_radius_hz=outward(F(1,2000)))
        eta=F(1,10**12)*(16*epsilon)**3
        rotor_lipschitz=max(sum(map(F,row)) for row in cert['tail']['rotor_state_derivative_abs_bound'])
        # Allocate one eighth of eta separately to phase and speed mismatch.
        phase_error=eta/(8*rotor_lipschitz)
        speed_error=eta/(8*8*F(199,40)*rotor_lipschitz)
        args=dict(measurement_error=eta,speed_error_hz=[speed_error]*3,
                  midpoint_phase_error_rad=[phase_error]*3,iterations=28,
                  update_roundoff_weighted=F(1,10**7))
        budget=finite_iteration_budget(cert,**args)
        assert budget['certified']
        assert budget['max_native_error']<F(1,1000)
        assert not budget['blind_end_to_end_recovery_certified']
        assert budget['rotor_transfer']['position_error']<=eta/4
        unsafe=dict(args,speed_error_hz=[F(1,100)]*3)
        assert not finite_iteration_budget(cert,**unsafe)['certified']
        initial=dict(args,iterations=0)
        assert not finite_iteration_budget(cert,**initial)['certified']
        cases.append(dict(epsilon_exact=str(epsilon),projection_certificate=cert,
                          budget=serializable(budget)))
    report=dict(scope='Conditional all18 finite error budget; rotor/shape entry and update bound are explicit hypotheses',
                optical_record_evaluations=0,blind_end_to_end_recovery_certified=False,
                negative_controls=['large rotor errors refused','zero iterations insufficient'],
                cases=cases)
    output=ROOT/'experiments/results/constructive_tolerances_2026_09_22/error_budget.json'
    output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=[dict(epsilon=c['epsilon_exact'],
                                     q=c['projection_certificate']['complete_shape_map_contraction_upper'],
                                     max_error=c['budget']['max_native_error']['upper'],
                                     rotor_speed_error=c['budget']['rotor_transfer']['speed_error_hz'][0]['lower'],
                                     rotor_phase_error_rad=c['budget']['rotor_transfer']['midpoint_phase_error_rad'][0]['lower'],
                                     measurement_error=c['budget']['total_record_discrepancy']['upper'])
                                for c in cases],output=str(output)),indent=2))


if __name__=='__main__':
    main()
