"""Positive-distance support with complete four-affine corner upper bounds.

Only the generic entry points are exercised numerically in author controls.
Original-source compilation is symbolic; the optical numerical wrapper is
implemented for later use and is deliberately never executed here.
"""
from fractions import Fraction as F

from .partial_generator_catalog_v14_2026_09_27 import _q
from .reference_face_terminal_v17_2026_09_27 import _strict_radical_sum
from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import partial_inner_minorant_v13_2026_09_27 as partial
from . import affine_corner_minorant_v14_2026_09_27 as corners
from . import joint_row_minorant_v15_2026_09_27 as collection
from . import flat_terminal_reference_source_v18_2026_09_27 as flat
from . import shared_flat_baseline_v18_2026_09_27 as baseline

SCHEMA = 'risley.affine_baseline_support.v19'
SUPPORT = 'affine_baseline_v19:support'
AFFINE = ('d_W', 'gap', 'source_x', 'source_y')
DIRECT_LOWER = (F(59, 200), F(6, 25), F(8337, 88000))
UPPER = (F(11, 2), F(11, 2), F(6))


def _same(actual, certificate):
    return actual == certificate and corners._digest(actual) == corners._digest(certificate)


def _context(source, rows, beam_outputs, plate_outputs, dual, lower_rows, upper_rows,
             affine_names, row_ids):
    names = corners._names(affine_names, source.input_names, 4)
    outputs = dict(source.outputs)
    beams, plates = tuple(beam_outputs), tuple(plate_outputs)
    if any(len(v) != 2 or any(type(n) is not str or n not in outputs for n in v) for v in (beams, plates)):
        raise ValueError('Two actual beam and plate outputs required')
    rr = []
    for row in rows:
        if type(row) not in (tuple, list) or len(row) != 3:
            raise ValueError('Sample, axis and xi output names required')
        sample, axis, features = row
        features = tuple(features)
        if type(sample) is not int or sample < 0 or type(axis) is not int or axis not in (0, 1):
            raise ValueError('Exact nonnegative sample and axis identifiers required')
        if not features or any(type(n) is not str or n not in outputs for n in features):
            raise ValueError('Actual xi output names required')
        rr.append((sample, axis, features))
    rr, ids = tuple(rr), tuple(row_ids)
    weights = tuple(map(_q, dual))
    lower = tuple(tuple(map(_q, row)) for row in lower_rows)
    upper = tuple(tuple(map(_q, row)) for row in upper_rows)
    if (not rr or len(rr) > 400 or len({(k, a) for k, a, _ in rr}) != len(rr)
            or len(ids) != len(rr) or len(set(ids)) != len(ids)
            or any(type(n) is not str or not n for n in ids)
            or not len(rr) == len(weights) == len(lower) == len(upper)):
        raise ValueError('One to400 distinct aligned rows, IDs, weights and gain boxes required')
    if any(len(ns) != len(lo) or len(lo) != len(hi) or any(a > b for a, b in zip(lo, hi))
           for (_, _, ns), lo, hi in zip(rr, lower, upper)):
        raise ValueError('Aligned ordered gain endpoints required')
    # A single structural pass authenticates q-only dependence, without values.
    tainted = []
    for node in source.nodes:
        tainted.append((node.op == 'input' and node.value in names) or any(tainted[j] for j in node.args))
    used = beams + plates + tuple(n for _, _, ns in rr for n in ns)
    if any(tainted[outputs[n]] for n in used):
        raise ValueError('Beam, plate and xi outputs must be independent of all four affine inputs')
    return dict(rows=rr, row_ids=ids, beam_outputs=beams, plate_outputs=plates,
                dual=weights, lower_rows=lower, upper_rows=upper, affine_names=names)


def compile_affine_baseline_support(dag, rows, beam_outputs, plate_outputs, dual,
        lower_rows, upper_rows, *, affine_names, row_ids, branch_choices=None,
        max_nodes=650000, max_terms=8192, max_source_terms=256,
        max_polynomial_operations=1500000, max_rational_bits=16384, max_degree=64):
    """Compile grouped and collected affine support; no cell is evaluated.

    Nonzero branch choices are conditional proposals here. Only the certifier
    below authorizes them from fresh whole-box xi enclosures. Zero keeps max.
    """
    source = arithmetic._normalize_dag(dag)
    context = _context(source, rows, beam_outputs, plate_outputs, dual,
                       lower_rows, upper_rows, affine_names, row_ids)
    rr = context['rows']
    choices = tuple((0,) * len(ns) for _, _, ns in rr) if branch_choices is None else tuple(tuple(v) for v in branch_choices)
    if len(choices) != len(rr) or any(len(v) != len(ns) or any(type(s) is not int or s not in (-1, 0, 1) for s in v)
                                    for v, (_, _, ns) in zip(choices, rr)):
        raise ValueError('Exact aligned max-branch choices required')
    settings = dict(max_nodes=max_nodes, max_terms=max_terms, max_source_terms=max_source_terms,
                    max_polynomial_operations=max_polynomial_operations,
                    max_rational_bits=max_rational_bits, max_degree=max_degree)
    out = dict(schema=SCHEMA+'.program', status='unresolved', reason=None, dag=None,
        context=context, branch_choices=choices, branch_choices_verified=False,
        source_dag_fingerprint=arithmetic.dag_fingerprint(source), settings=settings,
        source_binding_verified=False, physical_existence_proved=False)
    try:
        if type(max_nodes) is not int or max_nodes < 0:
            raise ValueError('Nonnegative node cap required')
        if SUPPORT in dict(source.outputs):
            raise ValueError('Reserved support output collision')
        b = corners._Builder(source, max_nodes)
        outputs = {name: arithmetic.Expr(b, j) for name, j in source.outputs}
        leaves = {node.value: arithmetic.Expr(b, j) for j, node in enumerate(source.nodes) if node.op == 'input'}
        d, g, px, py = (leaves[n] for n in context['affine_names'])
        masses = tuple(sum((v for v, (_, a, _) in zip(context['dual'], rr) if a == axis), F(0)) for axis in (0, 1))
        total, support = b.constant(0), b.constant(0)
        for axis, mass in enumerate(masses):
            if mass:
                total = total + mass * ((px, py)[axis] + (6 + 2*g + d) * outputs[context['beam_outputs'][axis]]
                                      + outputs[context['plate_outputs'][axis]])
        for (_, _, ns), weight, lo, hi, signs in zip(rr, context['dual'], context['lower_rows'], context['upper_rows'], choices):
            for name, low, high, sign in zip(ns, lo, hi, signs):
                value = weight * outputs[name]
                if sign == 1 or low == high:
                    term = high * value
                elif sign == -1:
                    term = low * value
                else:
                    term = b.maximum(low * value, high * value)
                support = support + term
        outputs[SUPPORT] = total + d * support
        grouped = b.freeze(outputs)
        compiled = collection.compile_weighted_rows(grouped, row_outputs=(SUPPORT,), row_weights=(F(1),), **settings)
        if compiled['status'] != 'ready':
            raise ArithmeticError(compiled['reason'])
        out.update(status='ready', dag=compiled['dag'], collection=compiled, baseline_masses=masses,
                   original_prefix_retained=True, structurally_affine=True,
                   positive_distance_required=True, node_count=len(compiled['dag'].nodes))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as error:
        out['reason'] = str(error)
    return out


def _max_choices(context, evaluation):
    choices = []
    for (_, _, names), weight in zip(context['rows'], context['dual']):
        row = []
        for name in names:
            lo, hi = evaluation['output_intervals'][name]
            lo, hi = min(weight*lo, weight*hi), max(weight*lo, weight*hi)
            row.append(1 if lo >= 0 else -1 if hi <= 0 else 0)
        choices.append(tuple(row))
    return tuple(choices)


def certify_affine_baseline_support(dag, inputs, rows, beam_outputs, plate_outputs, dual,
        lower_rows, upper_rows, values, *, affine_names, row_ids, sample_count, axis_rms,
        bits=128, max_nodes=650000, max_operations=2500000, max_rational_bits=16384,
        max_corner_calls=32, max_terms=8192, max_source_terms=256,
        max_polynomial_operations=1500000, max_degree=64):
    """Fresh whole-source domains/signs, then complete16 upper corners per form."""
    source = arithmetic._normalize_dag(dag)
    box = partial._box(source, inputs)
    context = _context(source, rows, beam_outputs, plate_outputs, dual,
                       lower_rows, upper_rows, affine_names, row_ids)
    y, eta = tuple(map(_q, values)), tuple(map(_q, axis_rms))
    if type(sample_count) is not int or sample_count < 1 or any(k >= sample_count for k, _, _ in context['rows']):
        raise ValueError('Original sample count required')
    if len(y) != len(context['rows']) or len(eta) != 2 or min(eta) < 0:
        raise ValueError('Aligned exact responses and separate nonnegative axis RMS budgets required')
    if type(max_corner_calls) is not int or max_corner_calls < 0:
        raise ValueError('Nonnegative all-corner resource budget required')
    settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
        max_rational_bits=max_rational_bits, max_corner_calls=max_corner_calls,
        max_terms=max_terms, max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations, max_degree=max_degree)
    out = dict(schema=SCHEMA+'.certificate', status='unresolved', reason=None, excluded=False,
        context=context, inputs=box, values=y, sample_count=sample_count, axis_rms=eta,
        settings=settings, source_dag_fingerprint=arithmetic.dag_fingerprint(source),
        source_evaluation=None, program=None, variants=(), corner_calls=0,
        source_binding_verified=False, row_qualification_verified=False,
        actual_optical_exclusion_proved=False, full18_recovery_proved=False)
    if box[context['affine_names'][0]][0] <= 0:
        out['reason'] = 'positive_distance_unverified'
        return out
    value_settings = dict(bits=bits, max_nodes=max_nodes, max_operations=max_operations,
                          max_rational_bits=max_rational_bits)
    evaluation = arithmetic.evaluate_dag(source, box, include_trace=False, **value_settings)
    out['source_evaluation'] = evaluation
    if evaluation['status'] != 'ready':
        out['reason'] = 'source_domain_or_resource:'+str(evaluation['reason'])
        return out
    choices = _max_choices(context, evaluation)
    program = compile_affine_baseline_support(source, rows, beam_outputs, plate_outputs, dual,
        lower_rows, upper_rows, affine_names=affine_names, row_ids=row_ids, branch_choices=choices,
        max_nodes=max_nodes, max_terms=max_terms, max_source_terms=max_source_terms,
        max_polynomial_operations=max_polynomial_operations, max_rational_bits=max_rational_bits,
        max_degree=max_degree)
    out.update(program=program, verified_branch_choices=choices)
    if program['status'] != 'ready':
        out['reason'] = program['reason']
        return out
    compiled = program['collection']
    variants, accepted, spent = [], [], 0
    names = context['affine_names']
    for name in compiled['available_outputs']:
        record = dict(output_name=name, status='unresolved', reason=None,
                      program=None, evaluation=None, corner_upper_bounds=None)
        if spent + 16 > max_corner_calls:
            record['reason'] = 'incomplete_all16_corner_budget'
            variants.append(record)
            continue
        variant = compiled['factored_dag'] if name == collection.FACTORED else compiled['dag']
        corners_program = corners.compile_affine_corner_program(variant, output_name=name,
            affine_names=names, affine_box={n: box[n] for n in names},
            retained_affine_names=names[2:], max_nodes=max_nodes)
        record['program'] = corners_program
        if corners_program['status'] != 'ready':
            record['reason'] = corners_program['reason']
            variants.append(record)
            continue
        bindings = corners_program['declaration']['corner_bindings']
        if len(bindings) != 16:
            raise ArithmeticError('Incomplete canonical corner program')
        spent += 16
        proof = arithmetic.evaluate_dag(corners_program['dag'], box, include_trace=False, **value_settings)
        record['evaluation'] = proof
        if proof['status'] == 'ready':
            upper = tuple(proof['output_intervals'][v['output_name']][1] for v in bindings)
            record.update(status='ready', corner_upper_bounds=upper, support_upper=max(upper))
            accepted.append((max(upper), name))
        else:
            record['reason'] = proof['reason']
        variants.append(record)
    out.update(variants=tuple(variants), corner_calls=spent)
    if not accepted:
        out['reason'] = 'no_complete_whole_cell_corner_bound'
        return out
    upper, chosen = min(accepted)
    gap = sum((v*t for v, t in zip(context['dual'], y)), F(0)) - upper
    noise = tuple(sample_count * eta[axis]**2 * sum((v*v for v, (_, a, _) in zip(context['dual'], context['rows']) if a == axis), F(0)) for axis in (0, 1))
    excluded = _strict_radical_sum(gap, *noise)
    out.update(status='excluded' if excluded else 'unresolved', excluded=excluded,
        reason='strict_separate_axis_RMS_gap' if excluded else 'no_strict_gap',
        support_upper=upper, selected_variant=chosen, gap=gap,
        separate_axis_noise_squared=noise, enclosure_provenance_verified=True,
        generic_row_cone_incompatibility_proved=excluded)
    return out


def verify_affine_baseline_support(dag, inputs, rows, beam_outputs, plate_outputs, dual,
        lower_rows, upper_rows, values, certificate, *, affine_names, row_ids, sample_count, axis_rms):
    try:
        actual = certify_affine_baseline_support(dag, inputs, rows, beam_outputs, plate_outputs, dual,
            lower_rows, upper_rows, values, affine_names=affine_names, row_ids=row_ids,
            sample_count=sample_count, axis_rms=axis_rms, **certificate['settings'])
        return _same(actual, certificate)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False


def _proposal(row_ids, proposal):
    ids = tuple(row_ids)
    if type(proposal) is not dict or tuple(proposal.get('row_ids', ())) != ids or any(type(v) is not str for v in proposal['row_ids']):
        raise ValueError('Proposal must bind the actual ordered row IDs')
    weights = tuple(map(_q, proposal['row_weights']))
    if len(weights) != len(ids):
        raise ValueError('Exactly one shared row-weight vector required')
    return weights


def certify_affine_baseline_proposal(dag, inputs, rows, beam_outputs, plate_outputs,
        lower_rows, upper_rows, values, proposal, *, row_ids, **settings):
    """Only exact row IDs and weights are consumed; proposal objectives ignored."""
    return certify_affine_baseline_support(dag, inputs, rows, beam_outputs, plate_outputs,
        _proposal(row_ids, proposal), lower_rows, upper_rows, values, row_ids=row_ids, **settings)


def verify_affine_baseline_proposal(dag, inputs, rows, beam_outputs, plate_outputs,
        lower_rows, upper_rows, values, proposal, certificate, *, row_ids,
        affine_names, sample_count, axis_rms):
    try:
        return verify_affine_baseline_support(dag, inputs, rows, beam_outputs, plate_outputs,
            _proposal(row_ids, proposal), lower_rows, upper_rows, values, certificate,
            row_ids=row_ids, affine_names=affine_names, sample_count=sample_count, axis_rms=axis_rms)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False


def compile_affine_baseline_source(graph, *, row_keys=None, max_nodes=650000):
    """Authenticate the original18 source, retain its full guarded prefix.

    Append direct xi=A*u, beam tangents and plate terms, without target values.
    This is symbolic only; original physical constraints remain obligations.
    """
    from .output_transmission_margins_2026_09_27 import _fingerprint
    out = dict(schema=SCHEMA+'.source', status='unresolved', reason=None, dag=None,
        row_qualification_verified=False, actual_optical_exclusion_proved=False,
        full18_recovery_proved=False, optical_expression_evaluations=0,
        optical_forward_calls=0, observations_instantiated=0)
    try:
        carrier = flat.compile_flat_terminal_reference(graph, row_keys=row_keys, max_nodes=max_nodes)
        if carrier['status'] != 'ready':
            raise ValueError('Original source:'+str(carrier['reason']))
        cd = carrier['declaration'];keys = cd['row_keys'];source = carrier['dag']
        b = corners._Builder(source, max_nodes)
        physical = {node.value: arithmetic.Expr(b, j) for j, node in enumerate(source.nodes) if node.op == 'input'}
        outputs = {n: arithmetic.Expr(b, j) for n, j in source.outputs}
        beams, plates = [], []
        for axis in (0, 1):
            beam = physical['b_x' if axis == 0 else 'b_y']
            sine = beam / (1 + beam.square()).sqrt()
            plate = b.constant(0)
            for j in range(1, 4):
                plate = plate + 3*sine/(physical['n'+str(j)].square()-sine.square()).sqrt()
            beam_name, plate_name = f'affine_baseline_v19:beam:{axis}', f'affine_baseline_v19:plate:{axis}'
            outputs[beam_name] = beam;outputs[plate_name] = plate
            beams.append(beam_name);plates.append(plate_name)
        maximum = max(k for k, _ in keys)
        selected = set(keys)
        for j in range(1, 4):
            wedge, h, p = (physical[prefix+str(j)] for prefix in ('a', 'h', 'p'))
            amplitude = wedge/(1+wedge.square()).sqrt()
            C, S = (1-p.square())/(1+p.square()), 2*p/(1+p.square())
            co, si = (1-h.square())/(1+h.square()), 2*h/(1+h.square())
            for k in range(maximum+1):
                if k:
                    C, S = co*C-si*S, si*C+co*S
                    C, S = b.clip(C, -1, 1), b.clip(S, -1, 1)
                for axis, u in ((0, C), (1, S)):
                    if (k, axis) in selected:
                        outputs[f'affine_baseline_v19:xi:{k}:{axis}:{j}'] = amplitude*u
        dag = b.freeze(outputs)
        rows = tuple((k, axis, tuple(f'affine_baseline_v19:xi:{k}:{axis}:{j}' for j in range(1, 4))) for k, axis in keys)
        ids = tuple(f'{k}:{axis}' for k, axis in keys)
        # Structural validation uses no numerical values or observations.
        _context(dag, rows, beams, plates, (F(1),)*len(rows),
                 (DIRECT_LOWER,)*len(rows), (UPPER,)*len(rows), AFFINE, ids)
        if dag.input_names != flat.INPUT_NAMES or dag.nodes[:len(source.nodes)] != source.nodes:
            raise ValueError('Original input or operation prefix changed')
        declaration = dict(source_fingerprint=cd['source_fingerprint'], input_names=flat.INPUT_NAMES,
            candidate_input_bounds=cd['candidate_input_bounds'], native_outer_input_bounds=cd['native_outer_input_bounds'],
            row_keys=keys, row_ids=ids, rows=rows, beam_outputs=tuple(beams), plate_outputs=tuple(plates),
            affine_names=AFFINE, original_row_bindings=cd['row_bindings'], sample_count=graph.n_samples,
            sample_step=graph.dt, original_prefix_nodes=len(source.nodes),
            original_domains_retained=True, all18_coordinates_retained=True,
            exact_feature_factorization='d_W*xi; xi=sin(wedge)*unit_rotor',
            baseline_formula='p+(6+2*gap+d_W)*beam_tangent+3*beam_sine*sum(1/sqrt(n_j^2-beam_sine^2))',
            direct_small_output_lower=DIRECT_LOWER, upper=UPPER,
            source_formula_row_clock_binding_verified=True,
            original_candidate_constraints_remain_obligations=True,
            every_used_row_requires_direct_fifteen_degree_output_qualification=True,
            inherited_row_qualification_integrated=False, arbitrary_mixed_pair_path_assumed=False,
            row_qualification_verified=False, actual_optical_exclusion_proved=False,
            dag_fingerprint=arithmetic.dag_fingerprint(dag))
        if _fingerprint(graph) != cd['source_fingerprint']:
            raise ValueError('Source changed during compilation')
        out.update(status='ready', dag=dag, carrier=carrier, declaration=declaration,
            settings=dict(max_nodes=max_nodes), node_count=len(dag.nodes),
            fingerprint=corners._digest(declaration))
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as error:
        out['reason'] = str(error)
    return out


def verify_affine_baseline_source(graph, compiled, *, row_keys=None):
    try:
        actual = compile_affine_baseline_source(graph, row_keys=row_keys, **compiled['settings'])
        return actual['status'] == 'ready' and _same(actual, compiled)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False


def certify_affine_baseline_source(graph, compiled, inputs, targets, proposal, *, axis_rms, **settings):
    """Future numerical optical API: intentionally NEVER executed by controls."""
    from .output_transmission_margins_2026_09_27 import _fingerprint
    keys = compiled['declaration']['row_keys']
    if not verify_affine_baseline_source(graph, compiled, row_keys=keys):
        raise ValueError('Actual original source replay failed')
    d = compiled['declaration']
    box = flat.candidate_input_box(compiled['carrier'], inputs)
    if (type(targets) is not dict or set(targets) != set(keys)
            or any(type(k) is not tuple or len(k) != 2 or any(type(v) is not int for v in k) for k in targets)):
        raise ValueError('Exact selected original target mapping required')
    values = tuple(_q(targets[k]) for k in keys)
    weights = _proposal(d['row_ids'], proposal)
    guard = baseline.direct_row_qualification(box, values, d['rows'], sample_count=d['sample_count'], axis_rms=axis_rms)
    out = dict(schema=SCHEMA+'.source_certificate', status='unresolved', excluded=False,
        source_fingerprint=d['source_fingerprint'], source_program_fingerprint=compiled['fingerprint'],
        inputs=box, row_keys=keys, row_ids=d['row_ids'], values=values, dual=weights,
        axis_rms=tuple(map(_q, axis_rms)), qualification=guard, proof=None,
        settings=settings, physical_existence_proved=False, full18_recovery_proved=False,
        actual_source_and_clock_binding_verified=True, actual_optical_exclusion_proved=False)
    if not guard['qualified']:
        out['reason'] = 'direct_same_row_qualification_unresolved'
        return out
    proof = certify_affine_baseline_support(compiled['dag'], box, d['rows'], d['beam_outputs'],
        d['plate_outputs'], weights, (DIRECT_LOWER,)*len(keys), (UPPER,)*len(keys), values,
        affine_names=AFFINE, row_ids=d['row_ids'], sample_count=d['sample_count'], axis_rms=axis_rms, **settings)
    if _fingerprint(graph) != d['source_fingerprint']:
        raise ValueError('Original source changed during certification')
    out.update(status=proof['status'], reason=proof['reason'], excluded=proof['excluded'], proof=proof,
               actual_optical_exclusion_proved=proof['excluded'])
    return out


def verify_affine_baseline_source_certificate(graph, compiled, inputs, targets, proposal, certificate, *, axis_rms):
    try:
        actual = certify_affine_baseline_source(graph, compiled, inputs, targets, proposal,
                                               axis_rms=axis_rms, **certificate['settings'])
        return _same(actual, certificate)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False
