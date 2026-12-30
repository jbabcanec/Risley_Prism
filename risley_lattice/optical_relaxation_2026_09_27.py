"""Source-bound composition of necessary optical quadratic constraints.

This is symbolic compilation, not a contractor or a physical-state evaluator.
All original constraints, unknown coordinates and native priors survive.
Local envelopes live only on the returned, explicitly bounded graph.
"""
from copy import deepcopy
from fractions import Fraction as F

from .optical_margin_sharpening_2026_09_27 import build_outer_margin_overlay
from .optical_cone_envelopes_2026_09_27 import build_envelopes
from .optical_shared_energy_graph_2026_09_27 import build_shared_energy_graph
from .output_geometry_bridge_2026_09_27 import build_output_geometry_bridge, _fingerprint


def _cell(graph, bounds):
    bounds = graph.rational_bounds if bounds is None else bounds
    count = len(graph.variable_names)
    if len(bounds) != count:
        raise ValueError('One exact interval per original coordinate required')
    result = []
    for j in range(count):
        pair = bounds[j]
        if len(pair) != 2 or any(isinstance(x, bool) or not isinstance(x, (int, F)) for x in pair):
            raise ValueError('Exact integer/Fraction bounds required')
        lo, hi = map(F, pair)
        a, b = graph.rational_bounds[j]
        if not a <= lo <= hi <= b:
            raise ValueError('Cell must be contained in the source graph bounds')
        result.append((lo, hi))
    return tuple(result)


def compile_optical_relaxation(graph, bounds=None, *, cone_port_limit=64,
        energy_ports=(), energy_pairs=(), output_pairs=(), output_pivots=(),
        max_energy_ports=96, max_energy_pairs=512, max_output_pairs=16,
        max_output_pivots=8, max_syzygies=128, sqrt_bits=80):
    """Compile selected layers without observations, LP or graph propagation.

    An omitted/capped cone port omits a necessary cut, never a physical branch.
    Exceeded energy/geometry caps return unresolved and no replacement graph.
    The caller must retain the original graph when compilation is unresolved.
    """
    metadata = dict(optical_record_evaluations=0, physical_state_evaluations=0,
        optical_forward_calls=0, optical_contractor_visits=0,
        physical_existence_claimed=False, full18_recovery_claimed=False)
    try:
        source = _fingerprint(graph)
        cell = _cell(graph, bounds)
        options = dict(cone_port_limit=cone_port_limit,
            energy_ports=tuple(tuple(p) for p in energy_ports),
            energy_pairs=tuple(tuple(p) for p in energy_pairs),
            output_pairs=tuple(tuple(p) for p in output_pairs),
            output_pivots=tuple(tuple(p) for p in output_pivots),
            max_energy_ports=max_energy_ports, max_energy_pairs=max_energy_pairs,
            max_output_pairs=max_output_pairs, max_output_pivots=max_output_pivots,
            max_syzygies=max_syzygies, sqrt_bits=sqrt_bits)
        # The margin adapter checks every original equation, guard, prior and
        # bound. Output coordinate metadata is additionally source-checked here.
        overlay = build_outer_margin_overlay(graph, cell)
        if overlay['status'] != 'ready':
            return dict(metadata, status=overlay['status'], graph=None,
                reason=overlay.get('reason', 'incompatible_prior_derived_auxiliary_bound'),
                source_fingerprint=source, source_cell=cell, options=options)
        index = {name: j for j, name in enumerate(graph.variable_names)}
        expected_outputs = [[index[f'output_{axis}_{k}_y'] for axis in range(2)]
                            for k in range(graph.n_samples)]
        if tuple(map(tuple, graph.output_indices)) != tuple(map(tuple, expected_outputs)):
            raise ValueError('Output index/name metadata changed')
        constraints = tuple(graph.equalities) + tuple(graph.inequalities)
        if len({c.label for c in constraints}) != len(constraints):
            raise ValueError('Unique original constraint labels required')
        enriched = deepcopy(graph)
        enriched.rational_bounds = dict(overlay['bounds'])
        enriched.inequalities.extend(overlay['extra_constraints'])
        cones = build_envelopes(enriched, sqrt_bits=sqrt_bits, port_limit=cone_port_limit)
        if cones['rejected_ports']:
            raise ValueError('Selected source cone port rejected')
        enriched.inequalities.extend(cones['constraints'])
        stage_counts = dict(margin_inequalities=len(overlay['extra_constraints']),
            cone_inequalities=len(cones['constraints']),
            cone_ports=cones['selected_ports'], all_cone_ports=cones['recognized_ports'],
            local_corner_envelopes=len(cones['local_certificates']),
            energy_variables=0, energy_inequalities=0, output_variables=0,
            output_equalities=0, output_inequalities=0)
        if options['energy_ports']:
            energy = build_shared_energy_graph(enriched, ports=options['energy_ports'],
                pairs=options['energy_pairs'], max_ports=max_energy_ports, max_pairs=max_energy_pairs)
            if energy['status'] != 'ready':
                return dict(metadata, status='unresolved', reason='energy: '+energy['reason'], graph=None)
            enriched = energy['graph']
            stage_counts.update(energy_variables=energy['added_variables'],
                energy_inequalities=energy['added_inequalities'])
        elif options['energy_pairs']:
            raise ValueError('Energy pairs require selected energy ports')
        if options['output_pairs']:
            bridge = build_output_geometry_bridge(enriched, pairs=options['output_pairs'],
                pivots=options['output_pivots'], max_pairs=max_output_pairs,
                max_pivots=max_output_pivots, max_syzygies=max_syzygies)
            if bridge['status'] != 'ready':
                return dict(metadata, status='unresolved', reason='output: '+bridge['reason'], graph=None)
            enriched = bridge['graph']
            stage_counts.update(output_variables=bridge['added_variables'],
                output_equalities=bridge['added_equalities'], output_inequalities=bridge['added_inequalities'])
        elif options['output_pivots']:
            raise ValueError('Output pivots require selected output pairs')
        all_constraints = tuple(enriched.equalities) + tuple(enriched.inequalities)
        if len({c.label for c in all_constraints}) != len(all_constraints):
            raise ValueError('Derived constraint namespace collision')
        if max(c.polynomial.degree for c in all_constraints) > 2:
            raise ValueError('Quadratic source and extension required')
        if _fingerprint(graph) != source:
            raise ValueError('Source graph changed during compilation')
        return dict(metadata, status='ready', reason='necessary_bounded_optical_extension',
            graph=enriched, source_fingerprint=source, source_cell=cell, options=options,
            extended_fingerprint=_fingerprint(enriched), stage_counts=stage_counts,
            retained_physical_coordinates=18, original_constraints_retained=True,
            original_priors_retained=True, physical_parameters_fixed=0,
            zero_wedges_and_zero_determinants_retained=True,
            corner_envelopes_scoped_to_returned_bounds=True,
            native18_25_descriptor_applied=False)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(metadata, status='unresolved', reason=str(error), graph=None)


def verify_optical_relaxation(graph, bounds, certificate):
    """Reconstruct all layers; claimed statistics/proof flags are not authority."""
    try:
        if certificate['status'] != 'ready' or _fingerprint(graph) != certificate['source_fingerprint']:
            return False
        cell = _cell(graph, bounds)
        if cell != certificate['source_cell']:
            return False
        rebuilt = compile_optical_relaxation(graph, cell, **certificate['options'])
        return (rebuilt['status'] == 'ready' and
            rebuilt['extended_fingerprint'] == certificate['extended_fingerprint'] and
            _fingerprint(certificate['graph']) == rebuilt['extended_fingerprint'])
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, ArithmeticError):
        return False


def relaxation_for_cell(graph, bounds, certificate):
    """Attach only on a full-coordinate subcell; never transfer to its hull."""
    metadata = dict(optical_record_evaluations=0, physical_state_evaluations=0,
        optical_contractor_visits=0, physical_existence_claimed=False)
    try:
        if not verify_optical_relaxation(graph, certificate['source_cell'], certificate):
            raise ValueError('Invalid compiled extension')
        target = _cell(graph, bounds)
        if any(not a <= lo <= hi <= b for (lo, hi), (a, b) in zip(target, certificate['source_cell'])):
            raise ValueError('Target is outside the complete source cell')
        extended = deepcopy(certificate['graph'])
        for j, (lo, hi) in enumerate(target):
            a, b = extended.rational_bounds[j]
            if max(a, lo) > min(b, hi):
                return dict(metadata, status='excluded', graph=None, reason='derived_auxiliary_bound')
            extended.rational_bounds[j] = (max(a, lo), min(b, hi))
        return dict(metadata, status='ready', graph=extended,
            bounds=tuple(extended.rational_bounds[j] for j in range(len(extended.variable_names))))
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, ArithmeticError) as error:
        return dict(metadata, status='unresolved', graph=None, reason=str(error))
