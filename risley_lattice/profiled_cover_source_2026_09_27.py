"""Bind a profiled fourteen-coordinate cover to the actual optical source.

Compilation is symbolic and instantiates no observations. Numerical cover
entry points are for subsequent use; optical controls do not execute them.
"""
from copy import deepcopy
from .affine_fiber_profile_2026_09_27 import _digest
from .center_extension_compiler_2026_09_27 import (
    compile_center_extension, _inputs, NATIVE_AFFINE_BOX)
from .output_transmission_margins_2026_09_27 import _fingerprint
from .optical_cofactor_2026_09_27 import _record_context
from .poly_dual import exact_rational as rational

SCHEMA = 'risley.profiled_cover_source.v1'


def compile_profiled_cover_source(graph, *, row_keys=None, data_radius=None,
                                  profile_threshold=0, max_nodes=250000):
    meta = dict(optical_records_instantiated=0, optical_expression_evaluations=0,
                physical_state_evaluations=0, optical_forward_calls=0,
                optical_contractor_visits=0, physical_existence_proved=False)
    try:
        threshold = rational(profile_threshold)
        if threshold < 0:
            raise ValueError('Nonnegative profile threshold required')
        source = compile_center_extension(graph, row_keys=row_keys,
                                          data_radius=data_radius, max_nodes=max_nodes)
        if source['status'] != 'ready':
            return dict(meta, status='unresolved', reason=source['reason'], source=None)
        d = source['declaration']
        declaration = dict(schema=SCHEMA, source_fingerprint=d['source_fingerprint'],
            source_dag_fingerprint=d['dag_fingerprint'],
            row_keys=d['row_keys'], row_bindings=d['row_bindings'],
            row_outputs=tuple((b['beta'], b['matrix']) for b in d['row_bindings']),
            input_names=d['input_names'], input_bounds=d['input_bounds'],
            nonlinear_indices=d['nonlinear_indices'], affine_indices=d['affine_indices'],
            affine_bounds=NATIVE_AFFINE_BOX,
            source_affine_bounds=d['source_affine_bounds'],
            data_radius=d['data_radius'], profile_threshold=threshold,
            all18_parameters_retained=True, full_native_affine_box_retained=True,
            sample_count=d['sample_count'], rational_sample_step=d['rational_sample_step'],
            physical_existence_proved=False, native_angular_membership_proved=False,
            data_cap_verified=False, targets_instantiated=False,
            optical_numerical_cover_executed=False,
            source_restrictions_not_certified_by_formula_upper=True,
            positive_gap_termination_scope='chosen continuous extension profile; physical-domain classification remains separate')
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Source changed during cover compilation')
        return dict(meta, status='ready', reason=None, source=source,
                    declaration=declaration, settings=dict(max_nodes=max_nodes),
                    fingerprint=_digest(declaration))
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as error:
        return dict(meta, status='unresolved', reason=str(error), source=None)


def verify_profiled_cover_source(graph, compiled, *, row_keys=None, data_radius=None,
                                 profile_threshold=0):
    try:
        actual = compile_profiled_cover_source(graph, row_keys=row_keys,
            data_radius=data_radius, profile_threshold=profile_threshold,
            **compiled['settings'])
        return actual['status'] == 'ready' and compiled == actual
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def _bound_context(graph, compiled, targets, allowances, initial_inputs, row_keys,
                   data_radius, profile_threshold):
    """Bind actual observations for numerical use; not a symbolic-only helper."""
    if not verify_profiled_cover_source(graph, compiled, row_keys=row_keys,
            data_radius=data_radius, profile_threshold=profile_threshold):
        raise ValueError('Actual optical cover source did not verify')
    d = compiled['declaration']
    root_box = dict(zip(d['input_names'], d['input_bounds']))
    inputs = _inputs(compiled['source'], root_box if initial_inputs is None else initial_inputs)
    record = _record_context(targets, allowances, len(d['row_keys']), data_radius, profile_threshold)
    return dict(inputs=inputs, record=record,
                full_declared_nonlinear_box=inputs == root_box,
                source_tag=compiled['fingerprint'])


def _arguments(compiled, context):
    d, record = compiled['declaration'], context['record']
    return (compiled['source']['dag'], context['inputs'], d['row_outputs'],
            record['targets'], record['allowances'], d['affine_bounds'])


def _wrap(graph, compiled, context, state, settings):
    from .profiled_cover_2026_09_27 import verify_cover
    threshold = context['record']['profile_threshold']
    if not verify_cover(*_arguments(compiled, context), state,
            profile_threshold=threshold, settings=settings, source_tag=context['source_tag']):
        raise ValueError('Actual profiled cover does not replay')
    if _fingerprint(graph) != compiled['declaration']['source_fingerprint']:
        raise ValueError('Optical source changed during covering')
    excluded = state['all_cells_excluded'] is True
    return dict(schema=SCHEMA+'.checkpoint', status=state['status'],
        compiled=compiled, context=context, cover=state,
        settings=deepcopy(state['context']['settings']),
        source_compatible_exclusion_proved=excluded,
        full_declared_source_exclusion_proved=excluded and context['full_declared_nonlinear_box'],
        exclusion_scope='exact-grid closed transmitted source solutions in the declared nonlinear root box at the selected rows and effective tolerances',
        coverage_complete=state['coverage_complete'],
        physical_existence_proved=False, native_angular_membership_proved=False,
        physical_upper_fit_proved=False, unique_recovery_proved=False,
        original_domain_classification_supplied=False,
        source_restrictions_not_certified_by_formula_upper=True,
        additional_spatial_error_charged=0)


def start_optical_profiled_cover(graph, targets, allowances=None, *, initial_inputs=None,
        row_keys=None, data_radius=None, profile_threshold=0, settings=None,
        compiled=None, max_nodes=250000):
    """Bind a numerical record and create its source-bound root cover.

    The underlying start operation performs no DAG evaluation, but this API
    instantiates an optical data context and is not called by symbolic controls.
    """
    from .profiled_cover_2026_09_27 import start_cover
    if compiled is None:
        compiled = compile_profiled_cover_source(graph, row_keys=row_keys,
            data_radius=data_radius, profile_threshold=profile_threshold, max_nodes=max_nodes)
    context = _bound_context(graph, compiled, targets, allowances, initial_inputs,
                             row_keys, data_radius, profile_threshold)
    state = start_cover(*_arguments(compiled, context), profile_threshold=profile_threshold,
                        settings=settings, source_tag=context['source_tag'])
    return _wrap(graph, compiled, context, state, settings)


def verify_optical_profiled_cover(graph, targets, proof, allowances=None, *,
        initial_inputs=None, row_keys=None, data_radius=None, profile_threshold=0,
        settings=None):
    """Replay every actual source/data binding, proof event and remaining leaf.

    This may evaluate optical expressions from a nonempty event log. It is
    source-reviewed only in the present optical controls.
    """
    try:
        compiled = proof['compiled']
        context = _bound_context(graph, compiled, targets, allowances, initial_inputs,
                                 row_keys, data_radius, profile_threshold)
        return proof == _wrap(graph, compiled, context, proof['cover'], settings)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def advance_optical_profiled_cover(graph, targets, proof, allowances=None, *,
        max_steps, initial_inputs=None, row_keys=None, data_radius=None,
        profile_threshold=0, settings=None):
    """Bounded numerical optical covering; unexecuted in source-only controls."""
    from .profiled_cover_2026_09_27 import advance_cover
    if not verify_optical_profiled_cover(graph, targets, proof, allowances,
            initial_inputs=initial_inputs, row_keys=row_keys, data_radius=data_radius,
            profile_threshold=profile_threshold, settings=settings):
        raise ValueError('Source-bound optical checkpoint does not verify')
    compiled, context = proof['compiled'], proof['context']
    state = advance_cover(*_arguments(compiled, context), proof['cover'],
        max_steps=max_steps, profile_threshold=profile_threshold, settings=settings,
        source_tag=context['source_tag'])
    return _wrap(graph, compiled, context, state, settings)
