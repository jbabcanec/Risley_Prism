"""One bounded generic support-proposal and whole-cell cofactor attempt.

This is not an optical source adapter or a complete subdivision algorithm.
Rational midpoint coefficients suggest a support; only the freshly compiled
and enclosed actual whole-cell expression may authorize exclusion.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import cofactor_expression_2026_09_27 as cofactor
from .cofactor_support_2026_09_27 import propose_support


def cofactor_cell_attempt(dag, inputs, row_outputs, targets, allowances, affine_box, *,
                         profile_threshold=0, proposal_inputs=None, bits=128,
                         max_nodes=250000, max_operations=1000000,
                         max_rational_bits=16384, max_pivots=1000,
                         max_eliminations=2000, max_terms=4096,
                         max_source_terms=256, max_polynomial_operations=200000,
                         prefer_optical_padding=True):
    rows = tuple(row_outputs)
    m = len(rows)
    source, context = cofactor._context(dag, rows, targets, allowances, affine_box,
        (0, m, m+1, m+2, m+3), profile_threshold, False)
    box = arithmetic._input_box(source, inputs)
    point = ({name: (lo+hi)/2 for name, (lo, hi) in box.items()} if proposal_inputs is None
             else proposal_inputs)
    point_box = arithmetic._input_box(source, point)
    if any(lo != hi or not box[name][0] <= lo <= box[name][1]
           for name, (lo, hi) in point_box.items()):
        raise ValueError('A single exact proposal point inside the actual input box is required')
    point = {name: lo for name, (lo, hi) in point_box.items()}
    settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
        max_rational_bits=max_rational_bits, max_pivots=max_pivots,
        max_eliminations=max_eliminations, max_terms=max_terms,
        max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations,
        prefer_optical_padding=prefer_optical_padding)
    result = dict(schema='risley.generic_cofactor_cell_attempt.v1',
        source_dag_fingerprint=arithmetic.dag_fingerprint(source),
        context=context,
        inputs=box, proposal_inputs=point, settings=settings,
        status='unresolved', verdict='unresolved', whole_cell_exclusion_proved=False,
        physical_existence_proved=False, optical_source_binding_verified=False,
        selected_support_completeness_claimed=False,
        proposal_coefficients_are_rational_surrogates=True,
        proposal_evaluation=None, proposal=None, whole_cell_evaluation=None)
    numeric = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
                   max_rational_bits=max_rational_bits)
    evaluated = arithmetic.evaluate_dag(source, point, **numeric)
    result['proposal_evaluation'] = evaluated
    if evaluated['status'] != 'ready':
        result['reason'] = 'proposal_arithmetic:' + evaluated['reason']
        return result
    out = evaluated['output_intervals']
    midpoint = lambda name: sum(out[name], F(0))/2
    matrix = tuple(tuple(midpoint(name) for name in A) for beta, A in context['row_outputs'])
    centers = tuple(y-midpoint(beta) for y, (beta, A) in
                    zip(context['targets'], context['row_outputs']))
    radii = tuple(e+context['profile_threshold'] for e in context['allowances'])
    proposal = propose_support(matrix, centers, radii, context['affine_box'],
        max_pivots=max_pivots, max_eliminations=max_eliminations,
        max_rational_bits=max_rational_bits, prefer_optical_padding=prefer_optical_padding)
    result['proposal'] = proposal
    if proposal['status'] != 'support_found':
        result['reason'] = 'support_proposal:' + proposal['reason']
        return result
    support = proposal['compression']['separator']['support']
    compiled = cofactor.compile_cofactor_program(source, context['row_outputs'],
        context['targets'], context['allowances'], context['affine_box'], support,
        profile_threshold=profile_threshold, max_nodes=max_nodes,
        max_terms=max_terms, max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations,
        max_rational_bits=max_rational_bits)
    whole = cofactor.evaluate_cofactor_program(source, box, context['row_outputs'],
        context['targets'], context['allowances'], context['affine_box'], support,
        compiled=compiled, profile_threshold=profile_threshold, **numeric)
    result['whole_cell_evaluation'] = whole
    excluded = whole['status'] == 'ready' and whole['verdict'] == 'excluded'
    result.update(status=whole['status'], verdict='excluded' if excluded else 'unresolved',
                  whole_cell_exclusion_proved=excluded,
                  reason=whole['reason'] if whole['reason'] is not None else
                         (None if excluded else 'selected_support_has_no_strict_whole_cell_margin'))
    return result


def verify_cofactor_cell_attempt(dag, inputs, row_outputs, targets, allowances,
                                affine_box, proof, *, profile_threshold=0,
                                proposal_inputs=None, bits=None):
    try:
        settings = proof['settings']
        if bits is not None and (type(bits) is not int or settings['bits'] != bits):
            return False
        actual = cofactor_cell_attempt(dag, inputs, row_outputs, targets, allowances,
            affine_box, profile_threshold=profile_threshold,
            proposal_inputs=proposal_inputs, **settings)
        return proof == actual
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False
