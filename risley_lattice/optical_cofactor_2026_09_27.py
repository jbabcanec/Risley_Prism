"""Source-bound cofactor programs with uninstantiated observation parameters.

Compilation is symbolic. Numerical enclosure and replay entry points are
provided but are not executed by this phase's optical source controls.
"""
from fractions import Fraction as F

from .affine_fiber_profile_2026_09_27 import _digest
from .center_expression_arithmetic_2026_09_27 import evaluate_dag
from .center_extension_compiler_2026_09_27 import (
    compile_center_extension, _inputs, NATIVE_AFFINE_BOX)
from .cofactor_expression_2026_09_27 import compile_cofactor_program
from .output_transmission_refinement_2026_09_27 import SECOND_THRESHOLD
from .output_transmission_margins_2026_09_27 import _fingerprint
from .poly_dual import exact_rational as rational

SCHEMA = 'risley.optical_cofactor.v1'
POSITIVE = 'cofactor:positive_surplus'
NEGATIVE = 'cofactor:negative_surplus'


def _record_context(targets, allowances, count, data_radius, threshold):
    """Validate rational data; this helper alone has no optical interpretation."""
    target = tuple(rational(v) for v in targets)
    allowance = (tuple(F(0) for _ in target) if allowances is None else
                 tuple(rational(v) for v in allowances))
    t = rational(threshold)
    if len(target) != count or len(allowance) != count or not count:
        raise ValueError('Targets and allowances must match the selected optical rows')
    if t < 0 or any(e < 0 for e in allowance):
        raise ValueError('Nonnegative row allowances and profile threshold required')
    effective = tuple(e + t for e in allowance)
    required = max(abs(y) + e for y, e in zip(target, effective))
    radius = None if data_radius is None else rational(data_radius)
    if radius is not None and (not 0 <= radius < SECOND_THRESHOLD or required > radius):
        raise ValueError('Data radius fails the actual compatible-output cap')
    return dict(targets=target, allowances=allowance, profile_threshold=t,
                effective_row_tolerances=effective,
                required_compatible_output_cap=required, data_radius=radius,
                data_cap_verified=radius is not None,
                measurement_or_storage_error_bound_verified=False,
                original_coordinate_frame_required=True)


def compile_optical_cofactor(graph, support, *, row_keys=None, data_radius=None,
                             profile_threshold=0, max_nodes=250000, max_terms=4096,
                             max_source_terms=256, max_polynomial_operations=200000,
                             max_rational_bits=16384):
    """Compile a selected circuit; no numerical observations are supplied.

    The first m augmented rows are caller-ordered optical rows. The final
    four are the full native affine-prior bands, never widened by threshold.
    """
    meta = dict(optical_records_instantiated=0, optical_expression_evaluations=0,
                physical_state_evaluations=0, optical_forward_calls=0,
                optical_contractor_visits=0, physical_existence_proved=False)
    settings = dict(max_nodes=max_nodes, max_terms=max_terms,
                    max_source_terms=max_source_terms,
                    max_polynomial_operations=max_polynomial_operations,
                    max_rational_bits=max_rational_bits)
    try:
        threshold = rational(profile_threshold)
        if threshold < 0:
            raise ValueError('Nonnegative profile threshold required')
        source = compile_center_extension(graph, row_keys=row_keys,
                                          data_radius=data_radius, max_nodes=max_nodes)
        if source['status'] != 'ready':
            return dict(meta, status='unresolved', reason='source:' + source['reason'],
                        program=None)
        d = source['declaration']
        rows = tuple((b['beta'], b['matrix']) for b in d['row_bindings'])
        support = tuple(support)
        program = compile_cofactor_program(source['dag'], rows, None, None,
            NATIVE_AFFINE_BOX, support, formal_data=True,
            profile_threshold=threshold, **settings)
        if program['status'] != 'ready':
            return dict(meta, status='unresolved', reason='cofactor:' + program['reason'],
                        program=None)
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Optical source changed during cofactor compilation')
        count = len(rows)
        identities = tuple(dict(kind='optical', row_key=key, row_id=b['row_id'],
                                actual_output_index=b['actual_output_index'])
                           for key, b in zip(d['row_keys'], d['row_bindings'])) + tuple(
            dict(kind='native_prior', affine_coordinate=j,
                 bounds=NATIVE_AFFINE_BOX[j]) for j in range(4))
        declaration = dict(schema=SCHEMA, source_fingerprint=d['source_fingerprint'],
            row_keys=d['row_keys'], row_outputs=rows, affine_bounds=NATIVE_AFFINE_BOX,
            augmented_row_bindings=identities,
            support=support, support_bindings=tuple(identities[j] for j in support),
            input_names=d['input_names'], input_bounds=d['input_bounds'],
            data_radius=d['data_radius'], profile_threshold=threshold,
            formal_target_names=tuple(f'cofactor:target:{i}' for i in range(count)),
            formal_allowance_names=tuple(f'cofactor:allowance:{i}' for i in range(count)),
            optical_records_instantiated=0, data_cap_verified=False,
            signed_surplus_outputs=(POSITIVE, NEGATIVE),
            all18_parameters_retained=True, full_native_affine_box_retained=True,
            source_extra_constraints_retained_for_exclusion=True,
            selected_support_completeness_claimed=False,
            physical_existence_proved=False, native_angular_membership_proved=False)
        return dict(meta, status='ready', reason=None, settings=settings,
                    source=source, program=program, declaration=declaration,
                    fingerprint=_digest(declaration))
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError) as error:
        return dict(meta, status='unresolved', reason=str(error), program=None)


def verify_optical_cofactor(graph, compiled, support, *, row_keys=None,
                            data_radius=None, profile_threshold=0):
    """Reconstruct against caller-owned source, support, rows, mode and threshold."""
    try:
        actual = compile_optical_cofactor(graph, support, row_keys=row_keys,
            data_radius=data_radius, profile_threshold=profile_threshold,
            **compiled['settings'])
        return actual['status'] == 'ready' and compiled == actual
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def enclose_optical_cofactor(graph, inputs, targets, support, allowances=None, *,
                            row_keys=None, data_radius=None, profile_threshold=0,
                            compiled=None, bits=128, max_nodes=250000, max_terms=4096,
                            max_source_terms=256, max_polynomial_operations=200000,
                            max_rational_bits=16384, max_operations=1000000):
    """Numerical entry point: verified whole-cell correlated scalar exclusion.

    This evaluates optical expressions and is not called by the symbolic
    controls. Failed preparation/arithmetic never supplies an exclusion.
    """
    try:
        if compiled is None:
            compiled = compile_optical_cofactor(graph, support, row_keys=row_keys,
                data_radius=data_radius, profile_threshold=profile_threshold,
                max_nodes=max_nodes, max_terms=max_terms,
                max_source_terms=max_source_terms,
                max_polynomial_operations=max_polynomial_operations,
                max_rational_bits=max_rational_bits)
        if not verify_optical_cofactor(graph, compiled, support, row_keys=row_keys,
                data_radius=data_radius, profile_threshold=profile_threshold):
            raise ValueError('Actual optical cofactor source did not verify')
        d = compiled['declaration']
        box = _inputs(compiled['source'], inputs)
        record = _record_context(targets, allowances, len(d['row_keys']),
                                  data_radius, profile_threshold)
        all_inputs = dict(box)
        all_inputs.update(zip(d['formal_target_names'], record['targets']))
        all_inputs.update(zip(d['formal_allowance_names'], record['allowances']))
        evaluation = evaluate_dag(compiled['program']['dag'], all_inputs, bits=bits,
            max_nodes=max_nodes, max_operations=max_operations,
            max_rational_bits=max_rational_bits, include_trace=True)
        if evaluation['status'] != 'ready':
            return dict(status='unresolved', reason=evaluation['reason'],
                        source_compatible_exclusion_proved=False,
                        physical_existence_proved=False)
        signed = tuple(evaluation['output_intervals'][name] for name in (POSITIVE, NEGATIVE))
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Optical source changed during cofactor enclosure')
        excluded = any(lo > 0 for lo, hi in signed)
        return dict(status='ready', compiled=compiled, inputs=box,
            record=record, evaluation=evaluation, signed_surplus_intervals=signed,
            source_compatible_exclusion_proved=excluded,
            verdict='excluded_at_declared_row_tolerances' if excluded else 'unresolved',
            exclusion_scope='exact-grid closed transmitted source solutions in the declared nonlinear box at selected rows and effective tolerances',
            selected_support_completeness_claimed=False,
            physical_existence_proved=False, native_angular_membership_proved=False,
            physical_upper_fit_proved=False, additional_spatial_error_charged=F(0))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(status='unresolved', reason=str(error),
                    source_compatible_exclusion_proved=False,
                    physical_existence_proved=False)


def verify_optical_cofactor_enclosure(graph, inputs, targets, support, proof,
                                      allowances=None, *, row_keys=None,
                                      data_radius=None, profile_threshold=0, bits=None):
    """Numerically replay the full optical source, data and scalar certificate."""
    try:
        settings = proof['evaluation']['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = enclose_optical_cofactor(graph, inputs, targets, support, allowances,
            row_keys=row_keys, data_radius=data_radius, profile_threshold=profile_threshold,
            compiled=proof['compiled'], bits=settings['bits'],
            max_nodes=settings['max_nodes'], max_operations=settings['max_operations'],
            max_rational_bits=settings['max_rational_bits'])
        return actual['status'] == 'ready' and proof == actual
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False
