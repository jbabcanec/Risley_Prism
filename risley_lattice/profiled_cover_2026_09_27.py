"""Replayable exact coverage and fair traversal of generic affine-DAG cells.

Only strictly verified whole-cell lower bounds remove leaves. This module
does not establish optical agreement, physical existence, or a positive gap.
The event log is deliberately replayed before resumption; resource failures
are retained, and upper witnesses never remove a cell.
"""
from copy import deepcopy
from fractions import Fraction as F
import json

from . import center_expression_arithmetic_2026_09_27 as arithmetic
from . import affine_fiber_profile_2026_09_27 as fiber
from . import profile_accuracy_bridge_2026_09_27 as bridge
from . import cofactor_cell_pipeline_2026_09_27 as cofactor
from .poly_dual import exact_rational as q

SCHEMA = 'risley.profiled_cover.v1'
DEFAULT_SETTINGS = dict(bits=64, precision_increment=16,
    max_nodes=250000, max_operations=1000000, max_rational_bits=4096,
    max_total_pivots=64, lp_max_rational_bits=4096,
    max_rows=2000, max_sign_branches=16, cofactor_settings=None)
COFACTOR_DEFAULTS = dict(bits=64, max_nodes=250000, max_operations=1000000,
    max_rational_bits=4096, max_pivots=64, max_eliminations=2000,
    max_terms=4096, max_source_terms=256, max_polynomial_operations=200000,
    prefer_optical_padding=True)


def _settings(settings):
    supplied = {} if settings is None else dict(settings)
    if set(supplied)-set(DEFAULT_SETTINGS):
        raise ValueError('Unknown cover setting')
    result = dict(DEFAULT_SETTINGS, **supplied)
    for name, value in result.items():
        if name != 'cofactor_settings' and (type(value) is not int or value < 0):
            raise ValueError('Resource settings must be nonnegative integers')
    if result['bits'] < 32 or result['precision_increment'] < 1:
        raise ValueError('At least 32 bits and a positive precision increment are required')
    if result['max_rational_bits'] < 1 or result['lp_max_rational_bits'] < 1:
        raise ValueError('Positive rational bit caps are required')
    selected = result['cofactor_settings']
    if selected is not None:
        if not isinstance(selected, dict) or set(selected)-set(COFACTOR_DEFAULTS):
            raise ValueError('Unknown bounded cofactor setting')
        selected = dict(COFACTOR_DEFAULTS, **selected)
        for name, value in selected.items():
            if name == 'prefer_optical_padding':
                if type(value) is not bool:
                    raise ValueError('Padding preference must be Boolean')
            elif type(value) is not int or value < 0:
                raise ValueError('Cofactor resource settings must be nonnegative integers')
        if selected['bits'] < 32 or selected['max_rational_bits'] < 1:
            raise ValueError('Invalid cofactor precision')
        result['cofactor_settings'] = selected
    return result


def _context(dag, inputs, row_outputs, targets, allowances, affine_box,
             profile_threshold, settings, source_tag):
    source = arithmetic._normalize_dag(dag)
    box = arithmetic._input_box(source, inputs)
    rows = tuple((beta, tuple(A)) for beta, A in row_outputs)
    names = {name for name, _ in source.outputs}
    if not rows or any(len(A) != 4 or any(not isinstance(name, str) or name not in names
        for name in (beta,)+A) for beta, A in rows):
        raise ValueError('Each row needs one beta and four existing DAG outputs')
    zeros = ((F(0), F(0)),)*len(rows)
    p = fiber.interval_affine_problem(zeros, ((zeros[0],)*4,)*len(rows),
        targets, affine_box, allowances)
    threshold = q(profile_threshold)
    if threshold < 0 or (source_tag is not None and not isinstance(source_tag, str)):
        raise ValueError('Nonnegative threshold and optional string source tag required')
    context = dict(dag_fingerprint=arithmetic.dag_fingerprint(source), inputs=box,
        row_outputs=rows, targets=p['targets'], allowances=p['allowances'],
        affine_box=p['affine_bounds'], profile_threshold=threshold,
        settings=_settings(settings), source_tag=source_tag)
    context['fingerprint'] = arithmetic._digest(context)
    return source, context


def _grow(base, level):
    # Unlike base*2**level, this schedule escapes a user-supplied zero cap.
    return (base+1)*(1 << level)-1


def _arithmetic_settings(context, node):
    s = context['settings']; level = node['depth']+node['precision_round']
    return dict(bits=s['bits']+s['precision_increment']*level,
        **{key: _grow(s[key], level) for key in
           ('max_nodes', 'max_operations', 'max_rational_bits')})


def _lp_settings(context, node):
    s = context['settings']; level = node['lp_round']
    return dict(max_total_pivots=_grow(s['max_total_pivots'], level),
        max_rational_bits=_grow(s['lp_max_rational_bits'], level),
        max_rows=_grow(s['max_rows'], level),
        max_sign_branches=_grow(s['max_sign_branches'], level))


def _node(path, box, context):
    return dict(path=path, box=deepcopy(box), depth=len(path),
        phase='cofactor' if context['settings']['cofactor_settings'] is not None else 'arithmetic',
        precision_round=0, lp_round=0, frozen_rows=None, last_lp=None,
        status='pending', split=None, exclusion=None)


def _engine(context):
    return dict(nodes={'': _node('', context['inputs'], context)}, pending=[''])


def _split_coordinate(context, node):
    widths = {name: hi-lo for name, (lo, hi) in context['inputs'].items()}
    eligible = [name for name, (lo, hi) in node['box'].items() if lo < hi]
    if not eligible:
        return None
    # Ties use caller/DAG input order, never a numerical sensitivity proposal.
    return max(eligible, key=lambda name:
        (node['box'][name][1]-node['box'][name][0])/widths[name])


def _split_or_refine(engine, context, node):
    name = _split_coordinate(context, node)
    if name is None:
        node.update(phase='arithmetic', precision_round=node['precision_round']+1,
                    lp_round=0, frozen_rows=None, last_lp=None)
        engine['pending'].append(node['path'])
        return
    lo, hi = node['box'][name]; mid = (lo+hi)/2
    left, right = deepcopy(node['box']), deepcopy(node['box'])
    left[name], right[name] = (lo, mid), (mid, hi)
    paths = (node['path']+'0', node['path']+'1')
    # Construct BOTH children before the parent becomes a split node.
    children = (_node(paths[0], left, context), _node(paths[1], right, context))
    for path, child in zip(paths, children):
        child['precision_round'] = node['precision_round']
        engine['nodes'][path] = child
    node.update(status='split', split=dict(coordinate=name, midpoint=mid, children=paths))
    engine['pending'].extend(paths)


def _retry_arithmetic(engine, node):
    node['precision_round'] += 1
    engine['pending'].append(node['path'])


def _proposal(source, context, node):
    phase = node['phase']
    if phase == 'arithmetic':
        return arithmetic.evaluate_dag(source, node['box'], **_arithmetic_settings(context, node))
    if phase == 'lp':
        return fiber.profile_interval_fiber(node['frozen_rows']['problem'],
                                            **_lp_settings(context, node))
    return cofactor.cofactor_cell_attempt(source, node['box'], context['row_outputs'],
        context['targets'], context['allowances'], context['affine_box'],
        profile_threshold=context['profile_threshold'],
        **context['settings']['cofactor_settings'])


def _transition(source, context, engine, event):
    if not engine['pending']:
        raise ValueError('An exhausted cover has no next event')
    path = engine['pending'][0]; node = engine['nodes'][path]
    if event['path'] != path or event['phase'] != node['phase']:
        raise ValueError('Event does not service the actual FIFO head')
    result, failure = event['result'], event['failure']
    if failure is not None:
        if not isinstance(failure, str) or result is not None:
            raise ValueError('A failure cannot carry a usable result')
        # Failure text is diagnostic, never proof. Fabricating a failure can
        # only retain/refine cells; liveness assumes eventual successful calls.
        engine['pending'].pop(0)
        if node['phase'] == 'cofactor':
            node['phase'] = 'arithmetic'; engine['pending'].append(path)
        elif node['phase'] == 'arithmetic':
            _retry_arithmetic(engine, node)
        else:
            node['lp_round'] += 1; engine['pending'].append(path)
        return
    phase = node['phase']
    if phase == 'arithmetic':
        settings = _arithmetic_settings(context, node)
        if result['settings'] != dict(settings, include_trace=True) or not arithmetic.verify_evaluation(
                source, node['box'], result, bits=settings['bits']):
            raise ValueError('Arithmetic proposal does not replay against this cell and schedule')
        rows = None if result['status'] != 'ready' else bridge.problem_from_evaluation(
            source, node['box'], result, context['row_outputs'], context['targets'],
            context['affine_box'], context['allowances'], bits=settings['bits'])
        engine['pending'].pop(0)
        if rows is None:
            if result['reason'] in ('node_limit', 'operation_limit', 'rational_bit_limit'):
                _retry_arithmetic(engine, node)
            else:
                _split_or_refine(engine, context, node)
        else:
            node.update(phase='lp', frozen_rows=rows, lp_round=0)
            engine['pending'].append(path)
    elif phase == 'lp':
        problem = node['frozen_rows']['problem']
        accuracy = bridge.certify_profile_accuracy(problem, result,
            profile_threshold=context['profile_threshold'])
        engine['pending'].pop(0); node['last_lp'] = deepcopy(result)
        if accuracy['cell_profile_lower'] > context['profile_threshold']:
            node.update(status='excluded', exclusion=dict(kind='interval_lp', accuracy=accuracy))
        elif accuracy['actual_verified_gap'] <= (
                accuracy['coefficient_accuracy']['coefficient_diameter']+
                F(1, 1 << (node['depth']+node['precision_round']))):
            _split_or_refine(engine, context, node)
        else:
            node['lp_round'] += 1; engine['pending'].append(path)
    else:
        if result['settings'] != context['settings']['cofactor_settings'] or not cofactor.verify_cofactor_cell_attempt(
                source, node['box'], context['row_outputs'], context['targets'],
                context['allowances'], context['affine_box'], result,
                profile_threshold=context['profile_threshold']):
            raise ValueError('Whole-cell cofactor proposal does not replay against this cell')
        engine['pending'].pop(0)
        if result['whole_cell_exclusion_proved'] is True:
            node.update(status='excluded', exclusion=dict(kind='cofactor', certificate=deepcopy(result)))
        else:
            node['phase'] = 'arithmetic'; engine['pending'].append(path)


def _snapshot(context, engine, events):
    nodes = engine['nodes']; pending = tuple(engine['pending'])
    return dict(schema=SCHEMA, context=deepcopy(context), events=tuple(deepcopy(events)),
        nodes=deepcopy(nodes), pending=pending, steps=len(events),
        split_count=sum(node['status']=='split' for node in nodes.values()),
        excluded_count=sum(node['status']=='excluded' for node in nodes.values()),
        pending_count=len(pending), all_cells_excluded=not pending,
        coverage_complete=True, physical_existence_proved=False,
        positive_gap_assumed_or_proved=False,
        optical_source_binding_verified=False,
        status='all_cells_excluded' if not pending else 'unresolved')


def _replay(source, context, state):
    if state['schema'] != SCHEMA or state['context'] != context:
        raise ValueError('Resume source, data, box, threshold, or settings changed')
    engine = _engine(context)
    for event in state['events']:
        _transition(source, context, engine, event)
    actual = _snapshot(context, engine, state['events'])
    if state != actual:
        raise ValueError('Stored tree, frontier, diagnostics, or proof differs from replay')
    return engine


def start_cover(dag, inputs, row_outputs, targets, allowances, affine_box, *,
                profile_threshold=0, settings=None, source_tag=None):
    """Create a complete one-cell cover without evaluating the supplied DAG."""
    _, context = _context(dag, inputs, row_outputs, targets, allowances,
                         affine_box, profile_threshold, settings, source_tag)
    return _snapshot(context, _engine(context), ())


def verify_cover(dag, inputs, row_outputs, targets, allowances, affine_box, state, *,
                 profile_threshold=0, settings=None, source_tag=None):
    """Freshly replay actual source/data and every split/exclusion/pending task."""
    try:
        source, context = _context(dag, inputs, row_outputs, targets, allowances,
                                  affine_box, profile_threshold, settings, source_tag)
        _replay(source, context, state)
        return True
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError):
        return False


def advance_cover(dag, inputs, row_outputs, targets, allowances, affine_box, state, *,
                  max_steps, profile_threshold=0, settings=None, source_tag=None):
    """Service at most max_steps FIFO quanta; return every unresolved leaf.

    Repeated calls must supply the same caller-owned context and settings.
    The work limit is a quantum count, not a wall-clock/memory guarantee.
    Each proposal is checked before it affects coverage. Invalid proposals
    become harmless failure events. Certified arithmetic domain failures
    refine; resource failures retry the same cell with larger caps. LP
    failures retain the identical frozen coefficient problem and grow caps.
    """
    if type(max_steps) is not int or max_steps < 0:
        raise ValueError('max_steps must be a nonnegative integer')
    source, context = _context(dag, inputs, row_outputs, targets, allowances,
                              affine_box, profile_threshold, settings, source_tag)
    engine = _replay(source, context, state)
    events = list(deepcopy(state['events']))
    for _ in range(max_steps):
        if not engine['pending']:
            break
        path = engine['pending'][0]; node = engine['nodes'][path]
        event = dict(path=path, phase=node['phase'], result=None, failure=None)
        try:
            event['result'] = _proposal(source, context, node)
            candidate = deepcopy(engine)
            _transition(source, context, candidate, event)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError,
                ArithmeticError, RuntimeError, MemoryError) as exc:
            event.update(result=None, failure=type(exc).__name__+': '+str(exc))
            candidate = deepcopy(engine)
            _transition(source, context, candidate, event)
        engine = candidate; events.append(event)
    return _snapshot(context, engine, events)


def encode_checkpoint(state):
    """Exact JSON transport; this is serialization, not certificate validation."""
    def encode(value):
        if isinstance(value, F):
            return ['fraction', str(value.numerator), str(value.denominator)]
        if isinstance(value, arithmetic.ExpressionDAG):
            return ['dag', encode(arithmetic._dag_data(arithmetic._normalize_dag(value)))]
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError('Checkpoint dictionary keys must be strings')
            return ['dict', [[key, encode(item)] for key, item in value.items()]]
        if isinstance(value, tuple):
            return ['tuple', [encode(item) for item in value]]
        if isinstance(value, list):
            return ['list', [encode(item) for item in value]]
        if value is None or type(value) in (str, int, bool):
            return ['scalar', value]
        raise ValueError('Unsupported checkpoint value')
    return json.dumps(encode(state), separators=(',', ':'), allow_nan=False)


def decode_checkpoint(text):
    """Decode exact values; callers must verify_cover before trusting/resuming."""
    def decode(value):
        if not isinstance(value, list) or not value:
            raise ValueError('Invalid checkpoint encoding')
        tag = value[0]
        if tag == 'dag' and len(value) == 2:
            data = decode(value[1])
            if not isinstance(data, dict) or set(data) != {'nodes', 'input_names', 'outputs'}:
                raise ValueError('Invalid checkpoint DAG')
            dag = arithmetic.ExpressionDAG(tuple(arithmetic.Node(*node) for node in data['nodes']),
                                           data['input_names'], data['outputs'])
            return arithmetic._normalize_dag(dag)
        if tag == 'fraction' and len(value) == 3 and all(type(v) is str for v in value[1:]):
            result = F(int(value[1]), int(value[2]))
            if str(result.numerator) != value[1] or str(result.denominator) != value[2]:
                raise ValueError('Noncanonical rational checkpoint value')
            return result
        if tag == 'scalar' and len(value) == 2 and (
                value[1] is None or type(value[1]) in (str, int, bool)):
            return value[1]
        if tag in ('list', 'tuple', 'dict') and len(value) == 2 and isinstance(value[1], list):
            if tag != 'dict':
                items = [decode(item) for item in value[1]]
                return tuple(items) if tag == 'tuple' else items
            result = {}
            for pair in value[1]:
                if not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or pair[0] in result:
                    raise ValueError('Invalid or duplicate checkpoint key')
                result[pair[0]] = decode(pair[1])
            return result
        raise ValueError('Invalid checkpoint tag or shape')
    return decode(json.loads(text))
