"""Sound rational relaxations of full-prior independent-axis exterior queries.

The optical equations and every strict physical guard come from the existing
exact exporter. An optional equivalent shared-rotor rewrite avoids high powers.
Only the coordinate prior and candidate accuracy predicates are relaxed: prior
caps round OUTWARD; the transformed accuracy window rounds INWARD. Thus every
original-prior physical competitor outside the requested
native window satisfies the relaxed query. UNSAT excludes that exterior (or
the selected coordinate side); SAT is only a relaxation witness. No candidate
existence or global SOLVED verdict is supplied by this module.
"""
from fractions import Fraction as F
from functools import lru_cache
import hashlib
from pathlib import Path

from . import exact_native_accuracy as native
from . import exact_smt_graph as optical
from . import exact_real_backend as backend
from .exact_prior import export_prior
from .global_decision import GRID, MODEL, _inputs, _pair


def _exact(value):
    return native.exact(value)


@lru_cache(maxsize=256)
def tangent_bounds(angle, bits=48):
    """Rational dyadic enclosure of tan(pi*angle), proved by Taylor bounds.

    This does not assert an algebraic equation or use a floating transcendental
    approximation. Endpoints are safe inclusive bounds. Width is at most 2^-bits.
    """
    angle = _exact(angle)
    if type(bits) is not int or not 8 <= bits <= 512:
        raise ValueError('bits must be an integer from 8 through 512')
    if not -F(1, 2) < angle < F(1, 2):
        raise ValueError('Tangent chart requires -1/2 < angle/pi < 1/2')
    if angle == 0:
        return F(0), F(0)
    if angle < 0:
        lo, hi = tangent_bounds(-angle, bits)
        return -hi, -lo
    terms = 4
    scale = 1 << (bits+2)
    while terms <= 512:
        pl, pu = native.pi_bounds(terms)
        al, au = angle*pl, angle*pu
        if au < pl/2:
            sl, _ = native._trig_bounds(al, terms)
            _, su = native._trig_bounds(au, terms)
            cl, _ = native._trig_bounds(au, terms, cosine=True)
            _, cu = native._trig_bounds(al, terms, cosine=True)
            if sl > 0 and cl > 0:
                lo = F((sl/cu*scale).__floor__(), scale)
                hi = F((su/cl*scale).__ceil__(), scale)
                if hi-lo <= F(1, 1 << bits):
                    return lo, hi
        terms *= 2
    raise RuntimeError('Rational tangent enclosure exceeded its term budget')


def native_bounds(index, value, bits=48):
    """Transform one native rational with a rigorously enclosing interval."""
    if type(index) is not int or not 0 <= index < 18:
        raise ValueError('Coordinate index must be an integer in [0,18)')
    value = _exact(value)
    divisor = 20 if index < 3 else 180 if index < 6 or index in (14, 15) else 360 if index < 9 else None
    return tangent_bounds(value/divisor, bits) if divisor else (value, value)


def rational_prior_bounds(bits=48):
    """An OUTER rational transformed box containing the whole original prior."""
    result = []
    for row in export_prior()['coordinates']:
        lo, hi = (F(*q) for q in row['native_interval'])
        result.append((native_bounds(row['index'], lo, bits)[0],
                       native_bounds(row['index'], hi, bits)[1]))
    return tuple(result)


def _source_hashes():
    directory = Path(__file__).resolve().parent
    names = ('exterior_relaxation', 'global_decision', 'exact_native_accuracy',
             'exact_prior', 'exact_smt_graph', 'exact_real_backend')
    return {f'risley_lattice/{n}.py': hashlib.sha256((directory/f'{n}.py').read_bytes()).hexdigest()
            for n in names}


def _shared_rotors(meta, bounds):
    """Exact normalized chart rotations, shared across the requested times.

    C+h*S=1 and S=h*(1+C) uniquely give cos/sin(2*atan(h));
    1+h^2 is positive. Binary angle addition then gives the exact k-step
    rotation without expanding (1+i*h)^(2*k). No physical branch is selected.
    """
    prefix = meta['instance_prefix']+'normalized_'
    declarations, assertions = [], []
    mapping = meta['physical_symbol_mapping']
    def pair(name):
        values = prefix+name+'_c', prefix+name+'_s'
        declarations.extend(f'(declare-fun {v} () Real)' for v in values)
        return values
    def circle(values):
        c,s=values
        assertions.append(f'(assert (= (+ (* {c} {c}) (* {s} {s})) 1))')
        for v in values:
            assertions.extend((f'(assert (>= {v} (- 1)))',f'(assert (<= {v} 1))'))
    def chart(name, variable, radius):
        c,s=pair(name)
        assertions.extend((f'(assert (= (+ {c} (* {variable} {s})) 1))',
                           f'(assert (= {s} (* {variable} (+ 1 {c}))))'))
        circle((c,s))
        lower=(1-radius*radius)/(1+radius*radius)
        assertions.append(f'(assert (>= {c} {native.rational(lower)}))')
        return c,s
    def multiply(name, left, right):
        c,s=pair(name)
        a,b=left;d,e=right
        assertions.extend((f'(assert (= {c} (- (* {a} {d}) (* {b} {e}))))',
                           f'(assert (= {s} (+ (* {a} {e}) (* {b} {d}))))'))
        circle((c,s))
        return c,s
    for prism in range(1,4):
        h,p,a=(mapping[f'{v}{prism}'] for v in ('h','p','a'))
        step=chart(f'step_{prism}',h,max(abs(v) for v in bounds[prism-1]))
        phase=chart(f'phase_{prism}',p,max(abs(v) for v in bounds[prism+5]))
        powers={0:('1','0'),1:step}
        def power(k):
            if k not in powers:
                half=power(k//2)
                square=multiply(f'power_{prism}_{k}_square',half,half)
                powers[k]=multiply(f'power_{prism}_{k}',square,step) if k%2 else square
            return powers[k]
        for row in meta['records']:
            k=row['index']
            total=phase if k==0 else multiply(f'angle_{prism}_{k}',phase,power(k))
            u,w=row['rotor_coordinates'][prism-1]
            assertions.extend((f'(assert (= {u} (* {a} {total[0]})))',
                               f'(assert (= {w} (* {a} {total[1]})))',
                               f'(assert (= (+ (* {u} {u}) (* {w} {w})) (* {a} {a})))'))
    return declarations,assertions


def _relaxed_graph(graph, bounds, lift_definitions, shared_rotors):
    """Replace coordinate caps and optionally the equivalent rotor encoding."""
    meta = graph['metadata']
    removed = {name for name, role in meta['declarations'].items()
               if role == 'shared_algebraic_prior_constant'}
    declarations = [f'(declare-fun {name} () Real)' for name in meta['declarations'] if name not in removed]
    assertions, retained_labels, removed_labels, replaced_rotors = [], [], [], []
    required = set()
    cap_labels = {name+':'+suffix for name in ('wedge','phase_half','speed_step','beam')
                  for suffix in ('defining_polynomial','isolating_lower','isolating_upper')}
    for row in meta['constraints']:
        label = row['label']
        if label in cap_labels or label.endswith((':prior_lower', ':prior_upper')):
            removed_labels.append(label)
        elif shared_rotors and (label.endswith(':rotor') or label.startswith('rotor_denominator_')):
            replaced_rotors.append(label)
        else:
            assertions.append(f'(assert {row["smt_expression"]})')
            retained_labels.append(label)
            required.update((row['left'],row['right']))
    if len(removed_labels) != 4*3+18*2:
        raise AssertionError('Unexpected prior-constraint structure; refusing unsound filtering')
    if shared_rotors and len(replaced_rotors) != 9*len(meta['records']):
        raise AssertionError('Unexpected rotor-constraint structure')
    # Prune definitions no longer used by any retained optical constraint.
    # Otherwise lifting would accidentally restore discarded high-degree rotors.
    for row in reversed(meta['definitions']):
        if row['name'] in required:
            required.update(row['children'])
    definitions,lifted=[],[]
    for row in meta['definitions']:
        if row['name'] not in required:
            continue
        if any(child in removed for child in row['children']):
            raise AssertionError('Retained optical expression depends on removed cap')
        if lift_definitions:
            declarations.append(f'(declare-fun {row["name"]} () Real)')
            lifted.append(f'(assert (= {row["name"]} {row["smt_body"]}))')
        else:
            definitions.append(f'(define-fun {row["name"]} () Real {row["smt_body"]})')
    if shared_rotors:
        rotor_declarations,rotor_assertions=_shared_rotors(meta,bounds)
        declarations.extend(rotor_declarations)
        assertions.extend(rotor_assertions)
    mapping = meta['physical_symbol_mapping']
    for row, (lo, hi) in zip(meta['coordinate_prior']['coordinates'], bounds):
        name = mapping[row['transformed_name']]
        assertions.extend((f'(assert (>= {name} {native.rational(lo)}))',
                           f'(assert (<= {name} {native.rational(hi)}))'))
    text = '\n'.join(declarations+definitions+lifted+assertions)
    # Exact exporter uses cap_ exclusively for original algebraic prior roots.
    if 'cap_' in text:
        raise AssertionError('An algebraic prior constant escaped the rational relaxation')
    return declarations+definitions+lifted+assertions, dict(
        removed_original_prior_constraints=removed_labels,
        retained_optical_constraint_labels=retained_labels,
        optical_constraints_unchanged=True,
        original_rotor_constraints_replaced=replaced_rotors,
        exact_normalized_shared_rotors=shared_rotors,
        algebraic_cap_symbols_removed=4,
        named_definitions_lifted_to_equalities=bool(lift_definitions),
        declarations=len(declarations), definitions=len(definitions),
        assertions=len(lifted)+len(assertions))


def build_relaxed_exterior_query(observations, *, eta, candidate, tolerance,
        sample_indices=None, exterior_sample_indices=None, side=None, bits=48,
        grid=GRID, lift_definitions=False, shared_rotors=False):
    """Build an enlarged full-prior competitor problem, with no backend call.

    ``side=None`` means the union of all active coordinate sides. A pair
    ``(coordinate_index, 'lower'|'upper')`` selects one complete side. Candidate
    +/- tolerance define only the excluded exterior, never the input prior.
    All numeric inputs must be exact integers/Fractions, including observations.
    """
    if type(lift_definitions) is not bool or type(shared_rotors) is not bool:
        raise TypeError('lift_definitions and shared_rotors must be boolean')
    context = _inputs(observations, eta, candidate, tolerance, sample_indices,
                      exterior_sample_indices, grid)
    if side is not None and (not isinstance(side, (tuple, list)) or len(side) != 2
            or type(side[0]) is not int or not 0 <= side[0] < 18
            or side[1] not in ('lower', 'upper')):
        raise ValueError('side must be None or (coordinate index, lower/upper)')
    side = None if side is None else tuple(side)
    prior_bounds = rational_prior_bounds(bits)
    graph = optical.export_graph(context['exterior'], prefix='relaxed_',
        observations={k:context['record'][k] for k in context['exterior']}, eta=context['eta'])
    if graph['metadata']['coordinate_prior'] != context['prior']:
        raise AssertionError('Original-prior source binding changed')
    lines, audit = _relaxed_graph(graph, prior_bounds, lift_definitions, shared_rotors)
    mapping = graph['metadata']['physical_symbol_mapping']
    clauses, predicates = [], []
    for j, (x, tau, row) in enumerate(zip(context['candidate'], context['tolerance'], context['prior']['coordinates'])):
        lo, hi = (F(*q) for q in row['native_interval'])
        name = mapping[row['transformed_name']]
        for direction, value, active, op, endpoint in (
                ('lower', x-tau, x-tau > lo, '<', 1),
                ('upper', x+tau, x+tau < hi, '>', 0)):
            if not active or (side is not None and side != (j, direction)):
                continue
            enclosure = native_bounds(j, value, bits)
            threshold = enclosure[endpoint]
            clauses.append(f'({op} {name} {native.rational(threshold)})')
            predicates.append(dict(coordinate=j, native_name=row['native_name'],
                direction=direction, original_strict_native_threshold=_pair(value),
                transformed_threshold_enclosure=[_pair(q) for q in enclosure],
                relaxed_strict_transformed_threshold=_pair(threshold),
                implication='Every original native exterior point satisfies this relaxed predicate'))
    extra = 'false' if not clauses else clauses[0] if len(clauses) == 1 else '(or '+' '.join(clauses)+')'
    text = '\n'.join(['(set-logic QF_NRA)']+lines+[f'(assert {extra})'])+'\n'
    binding = dict(context['binding'], relaxation_bits=bits, selected_side=side,
                   lift_definitions=lift_definitions, shared_rotors=shared_rotors)
    return dict(smt2=text, model_names=graph['physical_variables'],
        query_sha256=hashlib.sha256(text.encode()).hexdigest(), input_binding=binding,
        original_input_sha256=context['input_sha256'], source_hashes=_source_hashes(),
        graph_source_hashes=graph['metadata']['source_hashes'],
        model=MODEL, clock=GRID, full_original_prior=True, physical_unknowns=18,
        prior_relaxation='outward rational transformed caps',
        exterior_relaxation='exterior of inward rational transformed accuracy window',
        rational_prior_bounds=[[_pair(lo),_pair(hi)] for lo,hi in prior_bounds],
        native_exterior_sides=predicates, empty_selected_exterior=not predicates,
        prior_containment_only=not predicates and side is None,
        sample_indices=list(context['exterior']), graph_audit=audit,
        interpretation='UNSAT excludes the selected original native exterior; SAT is relaxation-only')


def exclude_relaxed_exterior(observations, *, timeout_ms=5000, memory_mb=512,
        hard_wall_seconds=10, **kwargs):
    """Bounded exclusion only. Never promotes a fit or a SAT relaxation to proof."""
    query = build_relaxed_exterior_query(observations, **kwargs)
    if query['empty_selected_exterior']:
        result = dict(status='unsat', method='exact_native_prior_containment' if
                      query['prior_containment_only'] else 'selected_native_side_outside_prior')
    else:
        result = backend.solve_smt2(query['smt2'], logic='QF_NRA', model_names=query['model_names'],
            timeout_ms=timeout_ms, memory_mb=memory_mb, hard_wall_seconds=hard_wall_seconds)
    return dict(status='excluded' if result['status'] == 'unsat' else 'unresolved',
        original_native_exterior_excluded=result['status'] == 'unsat',
        candidate_compatibility_checked=False, global_recovery_proved=False,
        backend=result, query={k:v for k,v in query.items() if k != 'smt2'})
