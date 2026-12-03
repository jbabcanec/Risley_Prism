"""Whole-shared-cell terminal tubes with exact Fenchel/rotor certificates.

This is a generic constrained-expression certificate, not an optical inverse.
The caller still has to associate the declared centers, distances, slopes and
zero equations with every optical candidate. No physical data API is present.
"""
from fractions import Fraction as F

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import cofactor_expression_2026_09_27 as collection
from . import rotor_bernstein_2026_09_27 as rotor

SCHEMA = 'risley.terminal_tube.v17'
GROUPED = 'terminal_tube:grouped'
COLLECTED = 'terminal_tube:collected'


def _q(value):
    return partial._q(value)


def _pair(value):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError('An exact rational endpoint pair is required')
    lo, hi = map(_q, value)
    if lo > hi:
        raise ValueError('Reversed interval')
    return lo, hi


def restricted_projection(attainable_interval, attainable_closed,
                          working_interval, observation):
    """Exact projection onto the closure of a restricted interval image.

    The endpoints must describe the actual interval image, not merely an
    enclosure. Open image endpoints are retained as limits, not physical roots.
    This arithmetic helper does not verify that source association.
    """
    lo, hi = _pair(attainable_interval)
    a, b = _pair(working_interval)
    y = _q(observation)
    closed = tuple(attainable_closed)
    if len(closed) != 2 or any(type(v) is not bool for v in closed):
        raise ValueError('Two exact endpoint-inclusion flags required')
    left, right = max(lo, a), min(hi, b)
    included_left = left > lo or closed[0]
    included_right = right < hi or closed[1]
    empty = lo == hi and not all(closed)
    empty = empty or left > right or (left == right and not (included_left and included_right))
    out = dict(schema=SCHEMA+'.projection', status='empty' if empty else 'projected',
               attainable_interval=(lo, hi), attainable_closed=closed,
               working_interval=(a, b), observation=y,
               actual_attainable_range_verified=False,
               physical_root_existence_proved=False)
    if empty:
        return out
    r = min(max(y, left), right)
    attained = not ((r == left and not included_left) or (r == right and not included_right))
    out.update(restricted_interval=(left, right),
               restricted_closed=(included_left, included_right),
               projected_output=r, distance=abs(y-r),
               projection_is_attained=attained,
               limiting_inverse_center_allowed=not attained)
    return out


def rms_working_band_guard(observation, working_interval, original_sample_count,
                          axis_rms):
    """Check [y-sqrt(N)*eta,y+sqrt(N)*eta] lies in the closed working band."""
    y = _q(observation)
    lo, hi = _pair(working_interval)
    eta = _q(axis_rms)
    if type(original_sample_count) is not int or original_sample_count < 1 or eta < 0:
        raise ValueError('Positive original sample count and nonnegative RMS required')
    energy = original_sample_count*eta*eta
    covered = lo <= y <= hi and (y-lo)**2 >= energy and (hi-y)**2 >= energy
    return dict(schema=SCHEMA+'.working_band', covered=covered,
                observation=y, working_interval=(lo, hi),
                original_sample_count=original_sample_count, axis_rms=eta,
                coordinate_squared_allowance=energy,
                band_is_inside_strict_monotonicity_domain_verified=False)


def _context(source, rows, dual, original_sample_count, axis_rms, axis_multipliers,
             radius2, speed_interval, graph_equalities, graph_multipliers):
    if type(original_sample_count) is not int or original_sample_count < 1:
        raise ValueError('Positive exact original sample count required')
    eta = tuple(map(_q, axis_rms))
    gamma = tuple(map(_q, axis_multipliers))
    if len(eta) != 2 or len(gamma) != 2 or any(v < 0 for v in eta+gamma):
        raise ValueError('Two nonnegative axis RMS values and multipliers required')
    if not any(gamma):
        raise ValueError('At least one axis multiplier must be positive')
    radius2 = _q(radius2)
    if radius2 < 0:
        raise ValueError('Nonnegative squared amplitude cap required')
    interval = _pair(speed_interval)
    outputs = dict(source.outputs)
    result = []
    keys = set()
    for row in rows:
        if not isinstance(row, (tuple, list)) or len(row) != 5:
            raise ValueError('Rows are (sample, axis, center_output, distance_output, slope_lower)')
        k, axis, center, distance, slope = row
        slope = _q(slope)
        if type(k) is not int or not 0 <= k < original_sample_count or type(axis) is not int or axis not in (0, 1):
            raise ValueError('Actual sample/axis indices must be distinct and in range')
        if (k, axis) in keys:
            raise ValueError('Repeated sample/axis would duplicate its RMS budget')
        keys.add((k, axis))
        if any(type(name) is not str or name not in outputs for name in (center, distance)) or slope <= 0:
            raise ValueError('Actual center/distance outputs and strictly positive slope required')
        result.append((k, axis, center, distance, slope))
    result = tuple(result)
    v = tuple(map(_q, dual))
    if not result or len(v) != len(result):
        raise ValueError('At least one aligned row and dual component required')
    for row, weight in zip(result, v):
        if gamma[row[1]] == 0 and weight:
            raise ValueError('A zero axis multiplier requires zero dual on that axis')
    equalities = tuple(graph_equalities)
    multipliers = tuple(map(_q, graph_multipliers))
    if len(equalities) != len(multipliers) or len(set(equalities)) != len(equalities):
        raise ValueError('Distinct graph equality outputs and aligned multipliers required')
    if any(type(name) is not str or name not in outputs for name in equalities):
        raise ValueError('Every zero graph equation must bind an actual output')
    return dict(rows=result, dual=v, original_sample_count=original_sample_count,
                axis_rms=eta, axis_multipliers=gamma, radius2=radius2,
                speed_interval=interval, graph_equalities=equalities,
                graph_multipliers=multipliers)


def compile_terminal_tube(dag, rows, dual, *, original_sample_count,
                          axis_rms, axis_multipliers=(1, 1), radius2,
                          speed_interval, graph_equalities=(), graph_multipliers=(),
                          max_nodes=350000, max_terms=8192, max_source_terms=256,
                          max_polynomial_operations=300000, max_rational_bits=16384,
                          max_degree=64):
    """Compile the jointly dependent Fenchel term plus declared zero equations.

    Source collection is exact polynomial/atom algebra. Full source operation
    domains survive cancellation. Collection cap failure leaves the COMPLETE
    grouped expression available; it never produces a partial functional.
    """
    source = arithmetic._normalize_dag(dag)
    context = _context(source, rows, dual, original_sample_count, axis_rms,
                       axis_multipliers, radius2, speed_interval,
                       graph_equalities, graph_multipliers)
    opts = collection._settings(max_nodes, max_terms, max_source_terms,
                                max_polynomial_operations, max_rational_bits, max_degree)
    out = dict(schema=SCHEMA+'.program', status='unresolved', reason=None, dag=None,
               context=context, settings=opts,
               source_dag_fingerprint=arithmetic.dag_fingerprint(source),
               collection_status='unresolved', collection_reason=None,
               optical_source_binding_verified=False, projection_premise_verified=False,
               physical_existence_proved=False)
    try:
        outputs = dict(source.outputs)
        if GROUPED in outputs or COLLECTED in outputs:
            raise ValueError('Reserved tube output collision')
        builder = corners._Builder(source, max_nodes)
        total = builder.constant(0)
        for row, v in zip(context['rows'], context['dual']):
            k, axis, center, distance, slope = row
            gamma = context['axis_multipliers'][axis]
            if gamma:
                c = arithmetic.Expr(builder, outputs[center])
                delta = arithmetic.Expr(builder, outputs[distance])
                total = total+gamma*delta.square()-2*v*c-v*v/(gamma*slope*slope)
        for name, weight in zip(context['graph_equalities'], context['graph_multipliers']):
            total = total+weight*arithmetic.Expr(builder, outputs[name])
        grouped = builder.freeze(tuple((name, arithmetic.Expr(builder, index))
                                       for name, index in source.outputs)+((GROUPED, total),))
        out.update(grouped_dag=grouped)
        engine = collection._PolynomialEngine(opts)
        program = grouped
        try:
            cache = engine.source_polynomials(grouped.nodes, (total.index,))
            polynomial = cache[total.index]
            emitter = collection._Emitter(grouped.nodes, opts)
            index = emitter.polynomial(polynomial)
            program = arithmetic._normalize_dag(arithmetic.ExpressionDAG(
                tuple(emitter.nodes), grouped.input_names, grouped.outputs+((COLLECTED, index),)))
            out.update(collection_status='ready', collected_polynomial=tuple(sorted(polynomial.items())))
        except collection._Limit as error:
            out['collection_reason'] = str(error)
        out.update(status='ready', dag=program, node_count=len(program.nodes),
                   original_prefix_retained=True,
                   available_outputs=tuple(name for name in (GROUPED, COLLECTED) if name in dict(program.outputs)),
                   source_atom_fallbacks=tuple(engine.fallbacks),
                   polynomial_operations=engine.operations,
                   dag_fingerprint=arithmetic.dag_fingerprint(program))
    except (ValueError, TypeError, KeyError, ArithmeticError, collection._Limit) as error:
        out['reason'] = str(error)
    return out


def certify_terminal_tube(dag, inputs, rows, dual, *, original_sample_count,
                         axis_rms, axis_multipliers=(1, 1), radius2,
                         speed_interval, graph_equalities=(), graph_multipliers=(),
                         bits=128, max_nodes=350000, max_operations=700000,
                         max_rational_bits=16384, max_terms=8192, max_source_terms=256,
                         max_polynomial_operations=300000, max_degree=64,
                         rotor_max_degree=64, rotor_subdivision_depth=2, sqrt_bits=80):
    """Exclude the abstract tube graph over the ENTIRE supplied shared box.

    A retained/unresolved box is never called feasible. No observation,
    physical range, inverse center or source association is inferred here.
    """
    source = arithmetic._normalize_dag(dag)
    box = partial._box(source, inputs)
    settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
                    max_rational_bits=max_rational_bits, max_terms=max_terms,
                    max_source_terms=max_source_terms,
                    max_polynomial_operations=max_polynomial_operations,
                    max_degree=max_degree, rotor_max_degree=rotor_max_degree,
                    rotor_subdivision_depth=rotor_subdivision_depth, sqrt_bits=sqrt_bits)
    program = compile_terminal_tube(source, rows, dual,
        original_sample_count=original_sample_count, axis_rms=axis_rms,
        axis_multipliers=axis_multipliers, radius2=radius2, speed_interval=speed_interval,
        graph_equalities=graph_equalities, graph_multipliers=graph_multipliers,
        max_nodes=max_nodes, max_terms=max_terms, max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations,
        max_rational_bits=max_rational_bits, max_degree=max_degree)
    out = dict(schema=SCHEMA+'.certificate', status='unresolved', reason=program['reason'],
               settings=settings, inputs=box, program=program, evaluation=None,
               rotor_cut=None, excluded=False, tube_graph_incompatibility_proved=False,
               whole_shared_box=True, fixed_upstream_point_required=False,
               original_sample_count=original_sample_count,
               optical_source_binding_verified=False, projection_premise_verified=False,
               slope_premise_verified=False, original_candidate_coverage_verified=False,
               optical_exclusion_proved=False, physical_existence_proved=False,
               full18_recovery_proved=False)
    if program['status'] != 'ready':
        return out
    evaluation = arithmetic.evaluate_dag(program['dag'], box, bits=bits,
        max_nodes=max_nodes, max_operations=max_operations,
        max_rational_bits=max_rational_bits, include_trace=False)
    out['evaluation'] = evaluation
    if evaluation['status'] != 'ready':
        out['reason'] = evaluation['reason']
        return out
    context = program['context']
    # Nonnegativity is checked on the whole box, never merely on a point.
    distances = tuple((name, evaluation['output_intervals'][name])
                      for k, axis, center, name, slope in context['rows'])
    if any(interval[0] < 0 for name, interval in distances):
        out['reason'] = 'projection_distance_nonnegativity_unresolved'
        return out
    candidates = tuple((evaluation['output_intervals'][name][0], name)
                       for name in program['available_outputs'])
    joint_lower, selected = max(candidates)
    vectors = {}
    for row, value in zip(context['rows'], context['dual']):
        k, axis = row[:2]
        vector = vectors.setdefault(k, [F(0), F(0)])
        vector[axis] += value
    normal_rows = tuple((k, v[0], v[1], F(0)) for k, v in sorted(vectors.items()))
    multipliers = tuple((i, F(1)) for i in range(len(normal_rows)))
    cut = rotor.supported_rhs_cut(normal_rows, context['radius2'], context['speed_interval'],
        multipliers, sqrt_bits=sqrt_bits, max_degree=rotor_max_degree,
        subdivision_depth=rotor_subdivision_depth, max_rational_bits=max_rational_bits)
    lower = joint_lower+2*cut['lower']
    budget = original_sample_count*sum(g*e*e for g, e in zip(
        context['axis_multipliers'], context['axis_rms']))
    excluded = lower > budget
    out.update(status='excluded' if excluded else 'unresolved',
               reason=None if excluded else 'strict_budget_gap_not_proved',
               projection_distance_intervals=distances,
               joint_functional_lower=joint_lower, selected_variant=selected,
               rotor_rows=normal_rows, rotor_multipliers=multipliers, rotor_cut=cut,
               weighted_residual_energy_lower=lower, weighted_rms_energy_budget=budget,
               strict_energy_gap=lower-budget, excluded=excluded,
               tube_graph_incompatibility_proved=excluded,
               generic_expression_enclosure_verified=True,
               graph_zero_premises=context['graph_equalities'])
    return out


def verify_terminal_tube(dag, inputs, rows, dual, certificate, *, original_sample_count,
                         axis_rms, axis_multipliers=(1, 1), radius2,
                         speed_interval, graph_equalities=(), graph_multipliers=()):
    """Replay actual expressions, domain, row association, budgets and all caps."""
    try:
        actual = certify_terminal_tube(dag, inputs, rows, dual,
            original_sample_count=original_sample_count, axis_rms=axis_rms,
            axis_multipliers=axis_multipliers, radius2=radius2,
            speed_interval=speed_interval, graph_equalities=graph_equalities,
            graph_multipliers=graph_multipliers, **certificate['settings'])
        return actual == certificate and corners._digest(actual) == corners._digest(certificate)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False
