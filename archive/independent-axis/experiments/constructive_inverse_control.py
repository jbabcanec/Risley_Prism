"""Full18 data-only construction on declared polynomial fixtures, NOT optics.

No archived inputs or optical forward calls.  The target is a degree-four
polynomial in rotor states, with exact-formula cubic physical coefficients
and deliberately unrelated quartic nuisance.  A separate degree-five nuisance
checks approximate-inverse correction without claiming optical performance.
"""
from __future__ import annotations

import os
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[_key] = '1'

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from risley_lattice.constructive_inverse import (seed_constructive, evaluate_chart,
    correct_constructive, enclosure_compatibility, correction_coordinates,
    native_coordinates, ConstructiveError, ConstructiveCandidate)
from risley_lattice.physical_jet import (physical_cubic_jet, native_to_shape,
                                        shape_to_native, CUBIC_POWERS)


def polynomial_fixture(parameters, *, fifth_order=False):
    """Explicit mathematical polynomial; this is NOT the optical forward map."""
    shape=native_to_shape(parameters)
    coefficients=physical_cubic_jet(shape)
    angles=2*np.pi*np.arange(200)[:,None]*.05*parameters[:3]+np.deg2rad(parameters[6:9])
    y=np.zeros((200,2))
    for axis,states in enumerate((np.cos(angles),np.sin(angles))):
        E=np.column_stack([np.prod(states**p,axis=1) for p in CUBIC_POWERS])
        y[:,axis]=E@coefficients[axis]
        # Arbitrary quartic nuisance, entirely represented by projection.
        y[:,axis] += .2*shape[6]*shape[0]**4*states[:,0]**4
        y[:,axis] -= .3*shape[7]*shape[0]**2*shape[1]**2*states[:,0]**2*states[:,1]**2
        if fifth_order:
            # Smooth artificial omitted term: nonzero defect and its correction.
            y[:,axis] += .01*shape[6]*shape[0]**5*states[:,0]**5
    return y


def main():
    shape=np.array([.1,.125,-1/12,1.4,1.5,1.6,100.,6.,0.,0.,.0002,-.0001])
    truth=shape_to_native(shape,np.array([3.1,1.2,.1]),np.array([7.,-6.,11.]))
    assert np.max(np.abs(native_coordinates(correction_coordinates(truth))-truth))<1e-12
    target=polynomial_fixture(truth)
    seeds,diagnostics=seed_constructive(target,jet_degree=3)
    assert seeds,diagnostics
    discrepancies=[float(np.max(np.abs(c.parameters-truth))) for c in seeds]
    best=min(seeds,key=lambda candidate:float(np.max(np.abs(polynomial_fixture(candidate.parameters)-target))))
    assert min(discrepancies)<2e-6,discrepancies
    repeated,repeat_info=evaluate_chart(target,best.chart)
    fixed_error=float(np.max(np.abs(repeated-best.parameters)))
    assert fixed_error<2e-6,fixed_error
    # Full-record stopping is enforced even when an inverse correction is small.
    exact_runs=correct_constructive(target,seeds,forward=polynomial_fixture,
                                    max_rounds=2,residual_tolerance=1e-9)
    exact_run=min(exact_runs,key=lambda run:run['history'][-1]['residual_inf'] if run['history'] else np.inf)
    assert exact_run['status']=='NUMERICAL_RESIDUAL_MET',exact_run
    changed=best.parameters.copy();changed[12]+=.001
    stale=ConstructiveCandidate(changed,best.chart,dict(status='CONTROL_STALE_SEED'))
    refreshed=correct_constructive(target,[stale],forward=polynomial_fixture,
                                   max_rounds=0,residual_tolerance=1e-9)
    assert refreshed[0]['status']=='NUMERICAL_RESIDUAL_MET'
    assert np.max(np.abs(refreshed[0]['parameters']-truth))<2e-6
    # These are arithmetic controls of the checker; no optical point is traced.
    assert enclosure_compatibility([1.],[.01],[1.],.02)['compatible']
    assert enclosure_compatibility([1.],[.01],[1.1],.02)['status']=='INCOMPATIBLE_POINT'
    assert enclosure_compatibility([1.],[.02],[1.01],.01)['status']=='UNRESOLVED_POINT'
    report=dict(scope='200-point degree4 polynomial fixture, no optical observations or recovery',
                unknowns=18,source_positions=[0.,0.],beam_sines=shape[-2:].tolist(),
                cubic_source_independent_preseed=True,truth_passed_to_inverse=False,
                proposal_count=len(seeds),best_native_parameter_error=min(discrepancies),
                fixed_chart_repeat_error=fixed_error,
                exact_polynomial_run_status=exact_run['status'],
                exact_polynomial_residual_inf=exact_run['history'][-1]['residual_inf'],
                pure_enclosure_comparison_checks=True,
                correction_recomputes_same_chart_target=True,
                physical_validity_checked=False,accuracy_certified=False)
    # This omitted-term test intentionally uses the SAME fixed fixture family.
    # It is a mathematical correction control, not an additional optical trial.
    perturbed=polynomial_fixture(truth,fifth_order=True)
    biased_seeds,biased_info=seed_constructive(perturbed,jet_degree=3)
    assert biased_seeds,biased_info
    biased_errors=[float(np.max(np.abs(c.parameters-truth))) for c in biased_seeds]
    runs=correct_constructive(perturbed,biased_seeds,
                             forward=lambda v:polynomial_fixture(v,fifth_order=True),
                             max_rounds=6,residual_tolerance=1e-9)
    run=min(runs,key=lambda run:run['history'][-1]['residual_inf'] if run['history'] else np.inf)
    corrected_error=float(np.max(np.abs(run['parameters']-truth)))
    report['omitted_degree5_control']=dict(initial_native_error=min(biased_errors),
                                          corrected_native_error=corrected_error,
                                          status=run['status'],
                                          residual_history=[h['residual_inf'] for h in run['history']])
    assert run['status']=='NUMERICAL_RESIDUAL_MET',report['omitted_degree5_control']
    assert corrected_error<2e-6,report['omitted_degree5_control']
    output=Path(__file__).resolve().parent/'results'/'quadratic_physical_2026_09_22'/'constructive_inverse.json'
    output.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
