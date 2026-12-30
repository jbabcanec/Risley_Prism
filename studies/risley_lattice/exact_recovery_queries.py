"""Executable full18 feasibility and quantified native-accuracy questions.

Builds exact polynomial real formulas; never invokes the forward simulator.
The bounded classifier can return unresolved. A compatible fit alone is never
reported as recovery, and an empty fiber never supplies a vacuous guarantee.
"""
import hashlib
import importlib.util
from pathlib import Path
import sys


def _load(name):
    key = '_exact_recovery_'+name
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).with_name(name+'.py'))
        module = importlib.util.module_from_spec(spec); sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


def build_queries(indices, tolerances, *, observations=None, eta=None, strict=True):
    """Return compatibility and exists-center/forall-truth SMT-LIB programs.

    Observations/eta may stay symbolic for export and parsing. The classifier
    below requires supplied exact data. Center variables are free existential
    reals; every competing physical vector AND its trace auxiliaries are bound
    by the universal quantifier. Exact shared constants remain outside it.
    """
    graph = _load('exact_smt_graph'); native = _load('exact_native_accuracy')
    indices = tuple(indices); tolerances = tuple(tolerances)
    center = graph.export_graph(indices, prefix='estimate_', observations=observations, eta=eta)
    truth = graph.export_graph(indices, prefix='truth_', observations=observations, eta=eta)
    prior = center['metadata']['coordinate_prior']
    accuracy = native.accuracy_relation(prior, tolerances,
                truth['metadata']['physical_symbol_mapping'], center['metadata']['physical_symbol_mapping'],
                strict=strict, prefix='native_accuracy')
    if set(center['shared_variables']) != set(truth['shared_variables']):
        raise AssertionError('Both optical instances must share coefficient symbols')
    declarations = center['declarations']+[f'(declare-fun {name} () Real)' for name in accuracy['declarations']]
    bound_names = truth['quantified_instance_variables']
    if set(bound_names) & set(center['quantified_instance_variables']+center['shared_variables']+accuracy['declarations']):
        raise AssertionError('Quantified competitor symbols must have distinct scope')
    quantified = '(forall ('+' '.join(f'({name} Real)' for name in bound_names)+') '+\
                 f'(=> {truth["body_with_local_definitions"]} {accuracy["expression"]}))'
    center_assertion = f'(assert (and {center["body_with_local_definitions"]} {quantified}))'
    feasibility_text = '\n'.join(['(set-logic QF_NRA)']+center['declarations']+
                                  center['definitions']+center['assertions'])+'\n'
    accuracy_text = '\n'.join(['(set-logic NRA)']+declarations+
                             [f'(assert {expression})' for expression in accuracy['assertions']]+
                             [center_assertion])+'\n'
    root = Path(__file__).resolve().parents[1]
    source_names = ['risley_lattice/exact_recovery_queries.py', 'risley_lattice/exact_smt_graph.py',
                    'risley_lattice/exact_native_accuracy.py', 'risley_lattice/exact_prior.py']
    metadata = dict(format='full18-exact-recovery-queries-v1', physical_unknowns=18,
                    sample_indices=list(indices), exact_uniform_dt=[1, 20], strict_native_accuracy=strict,
                    compatible_estimate_required=True, coordinate_prior=prior,
                    native_accuracy_coordinates=accuracy['coordinates'],
                    exact_tangent_constant_count=len(accuracy['constants']),
                    exact_tangent_constant_and_auxiliary_variables=len(accuracy['declarations']),
                    universally_quantified_physical_variables=18,
                    universally_quantified_trace_auxiliaries=len(truth['auxiliary_variables']),
                    auxiliary_variables_not_eliminated=True,
                    input_data_bound=observations is not None and eta is not None,
                    free_observation_or_allowance_symbols=center['metadata']['observations_are_symbolic'] or
                                                          center['metadata']['allowance_is_symbolic'],
                    feasibility_smtlib_bytes=len(feasibility_text.encode()),
                    accuracy_smtlib_bytes=len(accuracy_text.encode()),
                    feasibility_sha256=hashlib.sha256(feasibility_text.encode()).hexdigest(),
                    accuracy_sha256=hashlib.sha256(accuracy_text.encode()).hexdigest(),
                    source_hashes={name: hashlib.sha256((root/name).read_bytes()).hexdigest() for name in source_names},
                    backend_invocations=0, optical_forward_evaluations=0, archive_records_read=0,
                    classification_not_executed=True)
    return dict(feasibility_smt2=feasibility_text, accuracy_smt2=accuracy_text,
                estimate_names=center['physical_variables'],
                estimate_mapping=center['metadata']['physical_symbol_mapping'],
                truth_names=truth['physical_variables'], accuracy_constants=accuracy['constants'],
                metadata=metadata)


def classify_exact_data(indices, observations, eta, tolerances, *, strict=True,
                        timeout_ms=10000, memory_mb=512, hard_wall_seconds=20):
    """Bounded exact-solver classification; no inverse decision runs on import.

    A SAT quantified formula supplies an accurate compatible transformed vector.
    Its native coordinates are the exact inverse-tangent expressions in the
    prior. UNSAT is trusted Z3 output, not an independently checked certificate.
    UNKNOWN/unavailable/invalid results are never promoted to an obstruction.
    """
    if observations is None or eta is None:
        raise ValueError('Classification requires exact supplied observations and allowance')
    queries = build_queries(indices, tolerances, observations=observations, eta=eta, strict=strict)
    backend = _load('exact_real_backend')
    controls = dict(timeout_ms=timeout_ms, memory_mb=memory_mb, hard_wall_seconds=hard_wall_seconds)
    feasible = backend.solve_smt2(queries['feasibility_smt2'], logic='QF_NRA',
                                 model_names=queries['estimate_names'], **controls)
    executed_metadata = dict(queries['metadata'], classification_not_executed=False, backend_invocations=1)
    answer = dict(query_metadata=executed_metadata, feasibility=feasible,
                  independent_certificate=False, accuracy_claimed=False)
    if feasible['status'] == 'unsat':
        return dict(answer, status='inconsistent', evidence='Trusted exact-solver UNSAT for compatibility')
    if feasible['status'] != 'sat':
        return dict(answer, status='unresolved', stage='compatibility')
    center = backend.solve_smt2(queries['accuracy_smt2'], logic='NRA',
                               model_names=queries['estimate_names'], **controls)
    executed_metadata['backend_invocations'] = 2
    answer['accuracy_decision'] = center
    if center['status'] == 'unsat':
        return dict(answer, status='accuracy_impossible_for_compatible_estimate',
                    evidence='Compatibility SAT and quantified-center UNSAT under trusted exact solver')
    if center['status'] != 'sat':
        return dict(answer, status='unresolved', stage='quantified_accuracy')
    required = set(queries['estimate_names'])
    if set(center.get('model', {})) != required:
        return dict(answer, status='unresolved', stage='exact_model_extraction')
    answer['accuracy_claimed'] = True
    answer['estimate_transformed'] = {name: center['model'][mapped]
                                      for name, mapped in queries['estimate_mapping'].items()}
    answer['native_coordinate_interpretation'] = {
        'N_i': '20*atan(h_i)/pi', 'ax_i': '180*atan(a_i)/pi',
        'ay_i': '360*atan(p_i)/pi', 'bm_ax': '180*atan(b_x)/pi',
        'bm_ay': '180*atan(b_y)/pi', 'remaining_seven_coordinates': 'identity'}
    return dict(answer, status='accurate_compatible_estimate',
                evidence='Trusted exact-solver SAT for compatible estimate and universal native-accuracy formula')
