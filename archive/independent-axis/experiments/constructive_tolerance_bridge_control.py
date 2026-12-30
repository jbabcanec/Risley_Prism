"""Compose validated physical derivatives, without optical record trials."""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[_key]='1'

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from risley_lattice.constructive_tolerance_bridge import (certify_fixed_rotor_shape_map,
                                                         inner_family_accuracy_bound)
from risley_lattice.constructive_tail_bounds import timestamp_error_bound
from risley_lattice.ivx import mdiv,ilo


def main():
    source=ROOT/'experiments/results/quadratic_physical_2026_09_22/physical_jet_tolerance.json'
    source_data=json.loads(source.read_text(encoding='utf-8'))
    fine=source_data['certificate']
    broad=source_data['startup_boxes'][-1]['certificate']
    requested_noise=Fraction(1,10**12)
    noise_upper=float(np.nextafter(float(requested_noise),np.inf))
    assert Fraction(noise_upper)>=requested_noise
    cases=[]
    # Fixed, declared scales: include an inconclusive case rather than hiding
    # that the simple absolute-value tail bound does not close at larger A.
    for label,certificate,scales in [('fine',fine,[.125,.0625,.03125]),
                                     ('broader',broad,[.0625,.0078125])]:
        for epsilon in scales:
            result=certify_fixed_rotor_shape_map(certificate['center'],certificate['radii'],
                                                certificate['left_inverse_binary'],epsilon)
            result['box_label']=label
            speed_upper=np.nextafter(np.array([3.1,1.2,.1]),np.inf)
            assert all(Fraction(float(b))>=n for b,n in zip(speed_upper,[Fraction(31,10),Fraction(6,5),Fraction(1,10)]))
            result['timestamp_1ns_transfer']=timestamp_error_bound(result['tail'],speed_upper,1e-9)
            eta=result['nominal_record_noise_eta_max']
            velocity=max(item['velocity_abs_bound'] for item in result['timestamp_1ns_transfer'])
            result['clock_only_eta_budget_seconds']=max(0.,float(ilo(*mdiv(eta,0.,velocity,0.))))
            result['inner_family_accuracy_at_1e_12']=inner_family_accuracy_bound(result,noise_upper)
            result['inner_family_accuracy_at_1e_12']['requested_noise_exact']=str(requested_noise)
            cases.append(result)
    fine_large,fine_good=cases[:2]
    assert not fine_large['contraction_certified']
    assert fine_good['contraction_certified'] and fine_good['complete_shape_map_contraction_upper']<.326
    assert fine_good['nominal_record_noise_eta_max']>0
    assert max(fine_good['native_shape_radius_bounds'])<=.0005
    assert all(c['tail']['physical_margins']['exit_TIR_margin']>0 for c in cases)
    broad_good=cases[3]['inner_family_accuracy_at_1e_12']
    assert broad_good['certified']
    assert all(Fraction(float(error))<Fraction(1,1000) for error in broad_good['native_shape_error_bounds'])
    report=dict(scope='Conditional fixed-rotor physical-shape tolerance certificate, not blindfull18 recovery',
                inputs='Saved coefficient boxes/preconditioners are proposals; each is independently interval-recertified here',
                source_coefficient_certificate=str(source.relative_to(ROOT)),
                optical_record_evaluations=0,coefficient_and_interval_box_evaluations_only=True,
                cases=cases,blind_full18_tolerance_closed=False,
                remaining=['data-only rotor basin entry','rotor-estimation perturbations in complete map',
                           'algebraic preseed entry into physical correction box',
                           'finite-precision model/projection/correction error budget',
                           'actual optical observation compatibility'])
    output=ROOT/'experiments/results/constructive_tolerances_2026_09_22/bridge.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(cases=[dict(box=c['box_label'],epsilon=c['epsilon'],q=c['complete_shape_map_contraction_upper'],eta=c['nominal_record_noise_eta_max'],clock_only_seconds=c['clock_only_eta_budget_seconds'],inner_family=c['inner_family_accuracy_at_1e_12']) for c in cases],output=str(output)),indent=2))


if __name__=='__main__':
    main()
