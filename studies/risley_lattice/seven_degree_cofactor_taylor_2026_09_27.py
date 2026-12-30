"""Actual unclipped source binding for a selected seven-degree Taylor gate.

Source compilation is symbolic. Numerical entry points are provided for later
use and are not executed on optical data in this research phase.
"""
from .seven_degree_coefficients_2026_09_27 import (
    compile_seven_degree_coefficients, coefficient_input_box)
from .cofactor_expression_2026_09_27 import compile_cofactor_program, _hash
from .cofactor_taylor_2026_09_27 import enclose_cofactor_taylor, SELECTED_OUTPUTS
from .optical_cofactor_2026_09_27 import _record_context
from .output_transmission_margins_2026_09_27 import _fingerprint
from .affine_fiber_profile_2026_09_27 import _digest
from .poly_dual import exact_rational as rational

SCHEMA = 'risley.seven_degree_cofactor_taylor.v1'


def compile_seven_degree_cofactor_taylor(graph, support, *, row_keys=None,
        profile_threshold=0, max_nodes=250000, max_terms=4096,
        max_source_terms=4, max_polynomial_operations=200000,
        max_rational_bits=16384, max_degree=64):
    """Bind original coefficients and formal data without assigning observations."""
    meta = dict(optical_records_instantiated=0, optical_expression_evaluations=0,
        physical_state_evaluations=0, optical_forward_calls=0,
        optical_contractor_visits=0, physical_existence_proved=False)
    settings = dict(max_nodes=max_nodes, max_terms=max_terms,
        max_source_terms=max_source_terms, max_polynomial_operations=max_polynomial_operations,
        max_rational_bits=max_rational_bits, max_degree=max_degree)
    try:
        threshold = rational(profile_threshold)
        if threshold < 0:
            raise ValueError('Nonnegative profile threshold required')
        source = compile_seven_degree_coefficients(graph, row_keys=row_keys, max_nodes=max_nodes)
        if source['status'] != 'ready':
            return dict(meta, status='unresolved', reason='source:'+source['reason'], program=None)
        d = source['declaration']
        selected = tuple(support)
        program = compile_cofactor_program(source['dag'], d['row_outputs'], None, None,
            d['affine_bounds'], selected, profile_threshold=threshold, formal_data=True, **settings)
        if program['status'] != 'ready':
            return dict(meta, status='unresolved', reason='cofactor:'+program['reason'], program=None)
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Optical source changed during symbolic Taylor compilation')
        rows = tuple(dict(kind='optical', row_key=key, actual_output_index=b['actual_output_index'])
                     for key, b in zip(d['row_keys'], d['row_bindings'])) + tuple(
            dict(kind='native_prior', affine_coordinate=j, bounds=bounds)
            for j, bounds in enumerate(d['affine_bounds']))
        declaration = dict(schema=SCHEMA, source_fingerprint=d['source_fingerprint'],
            coefficient_fingerprint=source['fingerprint'], row_keys=d['row_keys'],
            row_outputs=d['row_outputs'], augmented_row_bindings=rows,
            support=selected, support_bindings=tuple(rows[j] for j in selected),
            input_names=d['input_names'], input_bounds=d['input_bounds'],
            source_nonlinear_bounds=d['source_nonlinear_bounds'],
            affine_bounds=d['affine_bounds'], source_affine_bounds=d['source_affine_bounds'],
            formal_target_names=program['context']['formal_target_inputs'],
            formal_allowance_names=program['context']['formal_allowance_inputs'],
            profile_threshold=threshold, selected_smooth_outputs=SELECTED_OUTPUTS,
            original_coefficients_unclipped=True, formal_data_uninstantiated=True,
            all18_parameters_retained=True, full_native_affine_box_retained=True,
            restricted_seven_degree_intersection_only=True, full_prior_coverage_proved=False,
            domain_outside_intersection_must_remain_unresolved=True,
            original_domain_bounds_are_not_interval_evaluation=True,
            numerical_Taylor_success_proved=False, physical_existence_proved=False,
            native_angular_membership_proved=False, source_extra_constraints_not_certified_by_upper=True,
            selected_support_completeness_claimed=False)
        return dict(meta, status='ready', reason=None, source=source, program=program,
            settings=settings, declaration=declaration, fingerprint=_digest(declaration))
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(meta, status='unresolved', reason=str(error), program=None)


def verify_seven_degree_cofactor_taylor(graph, compiled, support, *, row_keys=None,
                                       profile_threshold=0):
    try:
        fresh = compile_seven_degree_cofactor_taylor(graph, support, row_keys=row_keys,
            profile_threshold=profile_threshold, **compiled['settings'])
        return fresh['status'] == 'ready' and fresh == compiled and _hash(fresh) == _hash(compiled)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False


def enclose_seven_degree_cofactor_taylor(graph, inputs, targets, support,
        allowances=None, *, row_keys=None, profile_threshold=0, compiled=None,
        center=None, bits=128, max_nodes=250000, max_operations=1000000,
        max_rational_bits=16384, max_jet_entries=2000000, corner_cuts=True,
        max_terms=4096, max_source_terms=4, max_polynomial_operations=200000,
        max_degree=64):
    """Numerical optical gate; deliberately unexecuted by source-only controls."""
    try:
        if compiled is None:
            compiled = compile_seven_degree_cofactor_taylor(graph, support,
                row_keys=row_keys, profile_threshold=profile_threshold,
                max_nodes=max_nodes, max_terms=max_terms, max_source_terms=max_source_terms,
                max_polynomial_operations=max_polynomial_operations,
                max_rational_bits=max_rational_bits, max_degree=max_degree)
        if not verify_seven_degree_cofactor_taylor(graph, compiled, support,
                row_keys=row_keys, profile_threshold=profile_threshold):
            raise ValueError('Actual seven-degree Taylor source did not verify')
        d = compiled['declaration']
        box = coefficient_input_box(compiled['source'], inputs)
        record = _record_context(targets, allowances, len(d['row_keys']), None, profile_threshold)
        full_box = dict(box)
        full_box.update(zip(d['formal_target_names'], record['targets']))
        full_box.update(zip(d['formal_allowance_names'], record['allowances']))
        full_center = None
        if center is not None:
            center_box = coefficient_input_box(compiled['source'], center)
            if any(lo != hi or not box[name][0] <= lo <= box[name][1]
                   for name, (lo, hi) in center_box.items()):
                raise ValueError('Taylor center must be one exact point inside the actual box')
            full_center = {name: lo for name, (lo, hi) in center_box.items()}
            full_center.update(zip(d['formal_target_names'], record['targets']))
            full_center.update(zip(d['formal_allowance_names'], record['allowances']))
        gate = enclose_cofactor_taylor(compiled['source']['dag'], full_box,
            d['row_outputs'], None, None, d['affine_bounds'], d['support'],
            compiled=compiled['program'], formal_data=True,
            profile_threshold=profile_threshold, center=full_center, bits=bits,
            max_nodes=max_nodes, max_operations=max_operations,
            max_rational_bits=max_rational_bits, max_jet_entries=max_jet_entries,
            corner_cuts=corner_cuts, max_terms=max_terms, max_source_terms=max_source_terms,
            max_polynomial_operations=max_polynomial_operations, max_degree=max_degree)
        if _fingerprint(graph) != d['source_fingerprint']:
            raise ValueError('Optical source changed during numerical Taylor enclosure')
        excluded = gate['whole_cell_exclusion_proved'] is True
        return dict(schema=SCHEMA+'.enclosure', status=gate['status'], reason=gate['reason'],
            compiled=compiled, inputs=box, record=record, gate=gate,
            source_compatible_exclusion_proved=excluded,
            exclusion_scope='exact-grid source solutions in the declared seven-degree input cell at the selected effective row tolerances',
            full_prior_coverage_proved=False, domain_outside_intersection_must_remain_unresolved=True,
            physical_existence_proved=False, physical_upper_fit_proved=False,
            native_angular_membership_proved=False, unique_recovery_proved=False,
            additional_spatial_error_charged=0)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(status='unresolved', reason=str(error),
            source_compatible_exclusion_proved=False, physical_existence_proved=False,
            full_prior_coverage_proved=False)


def verify_seven_degree_cofactor_taylor_enclosure(graph, inputs, targets, support,
        proof, allowances=None, *, row_keys=None, profile_threshold=0, center=None, bits=None):
    try:
        settings = proof['gate']['settings']
        if bits is not None and (type(bits) is not int or bits != settings['bits']):
            return False
        actual = enclose_seven_degree_cofactor_taylor(graph, inputs, targets,
            support, allowances, row_keys=row_keys, profile_threshold=profile_threshold,
            center=center, compiled=proof['compiled'], **settings)
        return actual == proof and _hash(actual) == _hash(proof)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False
