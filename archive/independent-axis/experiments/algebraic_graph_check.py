"""Bounded encoding/parity checks; no inverse solver or recovery campaign.

Five fixed systems, 40 samples each, two encodings, one zero-wedge invariance
control and one rejected square-root branch. Hard wall-clock budget 180 s.
Exact polynomial structure and floating-point witness diagnostics are reported
separately. Run with the bundled Python 3.12 runtime from the repository root.
"""
import os
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys
import json
import time
import hashlib
import threading
from pathlib import Path
from fractions import Fraction

START = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'experiments/results/algebraic_2026_09_16/graph_check.json'
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'.codex-deps'))


def expired():
    print('Hard 180-second graph-check budget exceeded',file=sys.stderr,flush=True)
    os._exit(124)


WATCHDOG = threading.Timer(180.,expired)
WATCHDOG.daemon = True
WATCHDOG.start()

import numpy as np
from risley_lattice.algebraic_graph import build_graph
from risley_lattice.fmodel import forward_point
from risley_lattice.model import LO, HI, vec2pat


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    decimal_step = build_graph(1,dt=.05).dt
    binary_step = build_graph(1,dt=Fraction.from_float(.05)).dt
    assert decimal_step == Fraction(1,20)
    assert binary_step == Fraction.from_float(.05) and binary_step != decimal_step
    fraction_record = lambda value: [value.numerator,value.denominator]
    glass_endpoint_controls = []
    for index in range(9,12):
        lo_float,hi_float = Fraction.from_float(float(LO[index])),Fraction.from_float(float(HI[index]))
        lo_difference,hi_difference = lo_float-Fraction(13,10),hi_float-Fraction(9,5)
        assert lo_difference > 0 and hi_difference > 0
        glass_endpoint_controls.append(dict(native_coordinate=index,
            graph_lower=[13,10],graph_upper=[9,5],
            binary64_model_lower=fraction_record(lo_float),
            binary64_model_upper=fraction_record(hi_float),
            model_minus_graph_lower=fraction_record(lo_difference),
            model_minus_graph_upper=fraction_record(hi_difference),
            binary64_upper_outside_exact_graph_prior=True))
    base = np.array([2.7,-1.2,.45,8.,-6.,10.,3.,-5.,7.,1.47,1.58,1.66,
                     120.,6.,1.,-2.,.5,-.4])
    zero = base.copy();zero[3] = 0.
    repeated = base.copy();repeated[:3] = [2.7,.45,.45]
    opposite = base.copy();opposite[:3] = [2.7,-.45,.45]
    saved_path = ROOT/'experiments/results/lisa_2026_09_10/curved_ambiguity_723421.json'
    saved = np.array(json.loads(saved_path.read_text(encoding='utf-8'))['a'])
    cases = [('fixed_regular',base),('zero_first_wedge',zero),
             ('exact_same_signed_collision',repeated),('exact_opposite_signed_collision',opposite),
             ('723421_saved_ambiguity_endpoint_a',saved)]
    graphs = {str(mode):build_graph(40,quadratic_rotors=mode) for mode in (False,True)}
    stats = []
    for mode in (False,True):
        for count in (1,4,40):
            graph = graphs[str(mode)] if count==40 else build_graph(count,quadratic_rotors=mode)
            stat = graph.statistics()
            assert stat['physical_variables']==18
            assert stat['maximum_degree']==(2 if mode else 3)
            assert len(graph.operations)==stat['auxiliary_variables']
            assert len(set(graph.variable_names))==stat['variables']
            assert all(isinstance(c,Fraction) for item in graph.equalities+graph.inequalities
                       for c in item.polynomial.terms.values())
            stat['exact_structure_sha256'] = hashlib.sha256(json.dumps(
                graph.export_structure(),sort_keys=True,separators=(',',':')).encode()).hexdigest()
            stats.append(stat)
    comparisons = []
    cached = {}
    for label,theta in cases:
        f,r,margins = forward_point(theta,n_points=40,time_limit=2.)
        canonical = vec2pat(theta,n_points=40,time_limit=2.)
        mode_results = {}
        outputs = {}
        for mode,graph in graphs.items():
            witness = graph.witness_from_theta(theta)
            diagnostic = graph.evaluate(witness)
            output = graph.output(witness)
            scale = max(1.,float(np.max(abs(f))))
            assert diagnostic['max_scaled_equality_residual'] < 1e-12, diagnostic
            assert not diagnostic['failed_branches'], diagnostic
            assert diagnostic['numeric_prior_violation'] < 1e-13, diagnostic
            model_difference = float(np.max(abs(output.ravel()-f)))
            assert model_difference < 1e-9*scale, (label,mode,model_difference)
            mode_results[mode] = dict(diagnostic=diagnostic,
                sup_difference_from_interval_model_midpoint=model_difference,
                sup_difference_from_canonical=float(np.max(abs(output-canonical))))
            outputs[mode] = output
            cached[(label,mode)] = witness
        comparisons.append(dict(case=label,theta_native=theta.tolist(),samples=40,
            graph_modes=mode_results,
            sup_difference_between_graph_encodings=float(np.max(abs(outputs['False']-outputs['True']))),
            interval_model_value_radius_max=float(np.max(r)),
            canonical_vs_interval_midpoint_sup=float(np.max(abs(canonical.ravel()-f))),
            interval_model_physical_margins=margins,
            scope='Numerical encoding/parity check; no parameter recovery or exact-root certificate'))
    graph = graphs['True']
    altered_zero = zero.copy();altered_zero[0]=-3.1;altered_zero[6]=-17.
    altered = graph.output(graph.witness_from_theta(altered_zero))
    original = graph.output(cached[('zero_first_wedge','True')])
    zero_difference = float(np.max(abs(altered-original)))
    assert zero_difference==0., zero_difference
    changed = cached[('fixed_regular','True')].copy()
    chi_name = 'ray_0_0_0_chi'
    chi_index = graph.variable_names.index(chi_name)
    changed[chi_index] *= -1
    rejected = graph.evaluate(changed)
    root_constraint = next(c for c in graph.equalities if c.label==chi_name+':root')
    assert chi_name+':positive' in rejected['failed_branches']
    root_residual = abs(root_constraint.polynomial.evaluate(changed))
    assert root_residual < 1e-14
    rational_data = np.array([[Fraction(1,3),Fraction(-2,7)] for _ in range(40)],dtype=object)
    data_constraints = graph.observation_constraints(rational_data,Fraction(1,100))
    assert len(data_constraints)==160
    assert data_constraints[0].polynomial.terms[()] == -Fraction(1,3)+Fraction(1,100)
    assert all(c.relation=='ge' and c.polynomial.degree==1 for c in data_constraints)
    timestamps = np.arange(0.,2.,2./40)[:40]
    timing_errors = [abs(Fraction.from_float(float(value))-Fraction(k,20))
                     for k,value in enumerate(timestamps)]
    worst_timing = max(timing_errors)
    sources = ['risley_lattice/algebraic_graph.py','experiments/algebraic_graph_check.py',
               'risley_lattice/fmodel.py','risley_lattice/ivx.py','risley_lattice/model.py',
               'reverse_problem_v2/core.py']
    result = dict(ok=True,elapsed_seconds=time.perf_counter()-START,hard_budget_seconds=180,
        python=sys.version,numpy=np.__version__,blas_threads=1,
        graph_statistics=stats,comparisons=comparisons,
        zero_wedge_speed_phase_invariance_sup=zero_difference,
        negative_root_control=dict(root_equation_absolute_residual=root_residual,
            rejected_by_positive_branch=True,failed_branches=rejected['failed_branches']),
        rational_observation_constraints=dict(count=len(data_constraints),
            exact_fraction_inputs_preserved=True,degree=1),
        timing_contract=dict(graph='Exact rational t_k=k/20',reference='fmodel np.arange(0,2,.05)',
            decimal_float_argument_maps_to=fraction_record(decimal_step),
            explicit_binary_fraction_argument_maps_to=fraction_record(binary_step),
            exact_step_difference=fraction_record(binary_step-decimal_step),
            maximum_exact_timestamp_difference=[worst_timing.numerator,worst_timing.denominator],
            maximum_exact_timestamp_difference_as_float=float(worst_timing),
            timing_error_allowance_certified=False),
        glass_prior_contract=dict(graph='Exact rational 13/10 <= n_i <= 9/5',
            model='Stored binary64 LO/HI endpoints differ from the exact decimal endpoints',
            exact_endpoint_controls=glass_endpoint_controls,
            floating_witness_diagnostics_do_not_certify_exact_endpoint_membership=True),
        source_sha256={name:sha(ROOT/name) for name in sources},
        saved_witness_input_sha256=sha(saved_path),
        scope=dict(polynomial_supports_and_coefficients='Exact rational structural encoding',
            algebraic_prior_endpoints='Exact symbolic descriptors; root isolation not implemented',
            witness_and_residuals='Floating-point diagnostic calculations, not certified exact roots',
            physical_parity_reference='Existing interval model, sharing its arithmetic assumptions',
            recovery_runs=0,population_runs=0,new_inverse_solver=False))
    assert result['elapsed_seconds']<180
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(ok=True,seconds=result['elapsed_seconds'],cases=len(cases),samples_per_case=40,
        cubic_graph=graphs['False'].statistics(),quadratic_graph=graphs['True'].statistics(),
        result=str(OUTPUT)),indent=2))


if __name__=='__main__':
    try:
        main()
    finally:
        WATCHDOG.cancel()
