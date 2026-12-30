"""Whole-cell Taylor exclusion from the actual collected cofactor program.

The original source domain remains mandatory. Only C and its five cofactors
are differentiated; absolute-value error bands need no smoothness claim.
This module has no optical model or observation construction of its own.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import cofactor_expression_2026_09_27 as cofactor
from . import smooth_dag_taylor_2026_09_27 as smooth

SCHEMA = 'risley.cofactor_taylor.v1'
SELECTED_OUTPUTS = (cofactor.OUTPUT_NAMES['center'],) + cofactor.OUTPUT_NAMES['cofactors']


def _band_radii(program, box):
    context = program['context']
    m = context['optical_row_count']
    if context['formal_data']:
        names = context['formal_target_inputs'] + context['formal_allowance_inputs']
        if any(box[name][0] != box[name][1] for name in names):
            raise ValueError('Formal targets and allowances must be exact singleton inputs')
        allowances = tuple(box[name][0] for name in context['formal_allowance_inputs'])
        if any(value < 0 for value in allowances):
            raise ValueError('Formal allowances must be nonnegative')
    else:
        allowances = context['allowances']
    return tuple(allowances[i] + context['profile_threshold'] if i < m else
                 (context['affine_box'][i-m][1] - context['affine_box'][i-m][0])/2
                 for i in context['support'])


def enclose_cofactor_taylor(dag, inputs, row_outputs, targets, allowances,
        affine_box, support, *, profile_threshold=0, formal_data=False,
        compiled=None, center=None, bits=128, max_nodes=250000,
        max_operations=1000000, max_rational_bits=16384,
        max_jet_entries=2000000, corner_cuts=True,
        max_terms=4096, max_source_terms=256,
        max_polynomial_operations=200000, max_degree=64):
    """Enclose both cofactor orientations; strict positivity alone excludes.

    A formal-data program is allowed, but actual target/allowance inputs must
    be singletons. Varying original coordinates are never omitted from Taylor
    remainder bounds. No determinant or cofactor norm is divided out.
    """
    settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
        max_rational_bits=max_rational_bits, max_jet_entries=max_jet_entries,
        corner_cuts=corner_cuts, max_terms=max_terms,
        max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations, max_degree=max_degree)
    result = dict(schema=SCHEMA, status='unresolved', verdict='unresolved',
        reason=None, settings=settings, compiled=None, taylor=None,
        selected_output_names=SELECTED_OUTPUTS, selected_band_radii=None,
        cofactor_absolute_upper=None, band_error_upper=None,
        signed_surplus_lower=None, whole_cell_exclusion_proved=False,
        physical_existence_proved=False, feasibility_proved=False,
        optical_source_binding_verified=False, selected_support_only=True,
        selected_support_completeness_claimed=False,
        all_four_affine_coordinates_retained=True,
        original_source_domain_required=True, extra_spatial_error=F(0))
    try:
        if compiled is None:
            compiled = cofactor.compile_cofactor_program(dag, row_outputs,
                targets, allowances, affine_box, support,
                profile_threshold=profile_threshold, formal_data=formal_data,
                max_nodes=max_nodes, max_terms=max_terms,
                max_source_terms=max_source_terms,
                max_polynomial_operations=max_polynomial_operations,
                max_rational_bits=max_rational_bits, max_degree=max_degree)
        if not cofactor.verify_cofactor_program(dag, row_outputs, targets,
                allowances, affine_box, support, compiled,
                profile_threshold=profile_threshold, formal_data=formal_data):
            raise ValueError('Actual cofactor source, rows, data or priors did not replay')
        result['compiled'] = compiled
        if compiled['status'] != 'ready':
            result['reason'] = 'cofactor_compile:' + compiled['reason']
            return result
        box = arithmetic._input_box(compiled['dag'], inputs)
        radii = _band_radii(compiled, box)
        result['selected_band_radii'] = radii
        proof = smooth.enclose_taylor(compiled['dag'], box,
            output_names=SELECTED_OUTPUTS,
            coordinates=compiled['context']['source_input_names'],
            center=center, bits=bits, max_nodes=max_nodes,
            max_operations=max_operations, max_rational_bits=max_rational_bits,
            max_jet_entries=max_jet_entries, corner_cuts=corner_cuts)
        result['taylor'] = proof
        if proof['status'] != 'ready':
            result['reason'] = 'taylor:' + proof['reason']
            return result
        intervals = {name: proof['output_enclosures'][name]['intersection_interval']
                     for name in SELECTED_OUTPUTS}
        absolute = tuple(max(abs(lo), abs(hi)) for lo, hi in
                         (intervals[name] for name in cofactor.OUTPUT_NAMES['cofactors']))
        error = sum((radius*bound for radius, bound in zip(radii, absolute)), F(0))
        lo, hi = intervals[cofactor.OUTPUT_NAMES['center']]
        signed = (lo-error, -hi-error)
        excluded = any(value > 0 for value in signed)
        result.update(status='ready', verdict='excluded' if excluded else 'unresolved',
            reason=None if excluded else 'selected_support_has_no_strict_Taylor_margin',
            cofactor_absolute_upper=absolute, band_error_upper=error,
            signed_surplus_lower=signed, whole_cell_exclusion_proved=excluded)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError) as error:
        result.update(reason=str(error), whole_cell_exclusion_proved=False)
    return result


def verify_cofactor_taylor(dag, inputs, row_outputs, targets, allowances,
        affine_box, support, certificate, *, profile_threshold=0,
        formal_data=False, center=None, bits=None):
    """Rebuild source, exact context and every outward Taylor enclosure."""
    try:
        settings = certificate['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = enclose_cofactor_taylor(dag, inputs, row_outputs, targets,
            allowances, affine_box, support, profile_threshold=profile_threshold,
            formal_data=formal_data, center=center,
            compiled=certificate['compiled'], **settings)
        return cofactor._hash(actual) == cofactor._hash(certificate)
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError):
        return False
