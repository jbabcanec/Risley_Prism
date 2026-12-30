"""Shared-glass/wedge cuts from paired-axis deflection-energy envelopes.

No optical observations or state values are evaluated. The caller supplies a
sound whole graph cell. Exact direction identities and root/branch bounds are
checked before extracting interval enclosures of paired-axis differences.
Every returned cut is necessary on that cell, including zero wedges and the
closed transmitted boundary. It is not a physical feasibility certificate.
"""
from fractions import Fraction as F
import hashlib
import json

from .algebraic_graph import Polynomial as P, Constraint
from .reduced_transfer_graph import ReducedTransferGraph

SCHEMA = 'risley.shared_deflection_energy.v1'
PHYSICAL = ('h1', 'h2', 'h3', 'a1', 'a2', 'a3', 'p1', 'p2', 'p3',
            'n1', 'n2', 'n3', 'd_W', 'gap', 'b_x', 'b_y', 'source_x', 'source_y')


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact integer/Fraction bounds required')
    return F(value)


def _box(graph, bounds):
    pairs = [bounds[i] for i in range(len(graph.variable_names))] if isinstance(bounds, dict) else list(bounds)
    if len(pairs) != len(graph.variable_names):
        raise ValueError('One full-cell interval per graph coordinate required')
    box = tuple(tuple(_q(value) for value in pair) for pair in pairs)
    if any(len(pair) != 2 or pair[0] > pair[1] for pair in box):
        raise ValueError('Ordered finite interval pairs required')
    for i, (lo, hi) in enumerate(box):
        gl, gu = map(_q, graph.rational_bounds[i])
        if not gl <= lo <= hi <= gu:
            raise ValueError('Cell leaves the declared graph outer bounds')
    return box


def _linear_range(polynomial, box):
    lo = hi = F(0)
    for monomial, coefficient in polynomial.terms.items():
        if not monomial:
            lo += coefficient; hi += coefficient
        elif len(monomial) == 1:
            a, b = box[monomial[0]]
            lo += min(coefficient*a, coefficient*b)
            hi += max(coefficient*a, coefficient*b)
        else:
            raise ValueError('Expected an exact linear direction difference')
    return lo, hi


def _square(pair):
    a, b = pair
    return (F(0) if a <= 0 <= b else min(a*a, b*b), max(a*a, b*b))


def hardware_energy_constraints(n_index, a2_index, kappa_index, energy_intervals, *, label='shared_energy'):
    """Algebraic kernel; caller proves the paired-axis energy hypotheses.

    For every supplied interval e_k in [l_k,u_k], the theorem assumes
    (n-1)^2*a2/(1+a2)<=e_k<=(n^2-1)*a2/(1+a2), n>1,a2>=0,
    and kappa=n^2-1. No interval-overlap assumption across samples is made.
    """
    if len({n_index, a2_index, kappa_index}) != 3 or any(
            type(i) is not int or i < 0 for i in (n_index, a2_index, kappa_index)):
        raise ValueError('Distinct nonnegative shared coordinate indices required')
    intervals = tuple(tuple(_q(value) for value in pair) for pair in energy_intervals)
    if not intervals or any(len(pair) != 2 or not 0 <= pair[0] <= pair[1] for pair in intervals):
        raise ValueError('Nonempty nonnegative energy intervals required')
    lower, upper = max(pair[0] for pair in intervals), min(pair[1] for pair in intervals)
    n, a2, kappa = map(P.variable, (n_index, a2_index, kappa_index))
    constraints = (
        Constraint(label+':wedge_upper', upper*(1+a2)-a2*(kappa-2*n+2), 'ge'),
        Constraint(label+':wedge_lower', a2*kappa-lower*(1+a2), 'ge'),
        Constraint(label+':material', upper*(n+1)-lower*(n-1), 'ge'),
    )
    return dict(constraints=constraints, maximum_energy_lower=lower,
                minimum_energy_upper=upper,
                energy_intervals=intervals, no_sample_energy_equality_assumed=True)


def _fingerprint(graph):
    data = dict(names=tuple(graph.variable_names), physical=tuple(graph.physical_names),
        samples=graph.n_samples, dt=str(graph.dt),
        priors=[(p.variable, p.lower.kind, str(p.lower.value), p.lower.sign,
                 p.upper.kind, str(p.upper.value), p.upper.sign) for p in graph.priors],
        bounds=[(i, str(lo), str(hi)) for i, (lo, hi) in sorted(graph.rational_bounds.items())],
        constraints=[(c.label, c.relation, [(m, str(a)) for m, a in sorted(c.polynomial.terms.items())])
                     for c in tuple(graph.equalities)+tuple(graph.inequalities)])
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def shared_optical_energy_cuts(graph, bounds, *, prism_index=0, sample_indices=None):
    """Build three cell-local shared-coordinate cuts after exact source checks."""
    try:
        if not isinstance(graph, ReducedTransferGraph):
            raise ValueError('Only the reduced transfer graph is recognized')
        names = tuple(graph.variable_names)
        if names[:18] != PHYSICAL or tuple(graph.physical_names) != PHYSICAL or len(set(names)) != len(names):
            raise ValueError('Original eighteen-coordinate physical order required')
        if type(prism_index) is not int or not 0 <= prism_index < 3:
            raise ValueError('Physical prism index 0,1,2 required')
        samples = tuple(range(graph.n_samples)) if sample_indices is None else tuple(sample_indices)
        if not samples or len(set(samples)) != len(samples) or any(
                type(k) is not int or not 0 <= k < graph.n_samples for k in samples):
            raise ValueError('Distinct valid sample indices required')
        box = _box(graph, bounds)
        index = {name: i for i, name in enumerate(names)}
        equalities = {}
        for constraint in graph.equalities:
            if constraint.label in equalities:
                raise ValueError('Duplicate source equality labels')
            equalities[constraint.label] = constraint
        checked = []
        def var(name):
            return P.variable(index[name])
        def identity(label, expected):
            c = equalities[label]
            if c.relation != 'eq' or c.polynomial.terms != expected.terms:
                raise ValueError('Unrecognized source identity: '+label)
            checked.append(label)
        def lower(name, threshold, strict=False):
            value = box[index[name]][0]
            if (value <= threshold) if strict else (value < threshold):
                raise ValueError('Unproved root/branch lower bound: '+name)

        i = prism_index
        a, n = var(f'a{i+1}'), var(f'n{i+1}')
        aa, kappa, rho = [var(f'{stem}_{i}') for stem in ('a2', 'kappa', 'rho')]
        lower(f'n{i+1}', F(1), True)
        lower(f'a2_{i}', F(0))
        identity(f'a2_{i}:value', aa-a*a)
        identity(f'kappa_{i}:value', kappa-n*n+1)
        identity(f'rho_{i}:value', rho-(1+aa)*kappa)
        energies, ports = [], []
        for sample in samples:
            U, W = var(f'U_{i}_{sample}'), var(f'W_{i}_{sample}')
            identity(f'rotor_norm_{i}_{sample}', U*U+W*W-aa)
            differences = []
            block_ports = []
            for axis in (0, 1):
                prefix = f'prism_{axis}_{sample}_{i}'
                incoming_name = f'beam_X_{axis}' if i == 0 else f'prism_{axis}_{sample}_{i-1}_u'
                incoming = var(incoming_name)
                Q, B, u, t, C, D, E = [var(prefix+'_'+suffix) for suffix in ('Q', 'B', 'u', 't', 'C', 'D', 'E')]
                V, secondary = (U, W) if axis == 0 else (W, U)
                identity(prefix+'_Q:root', Q*Q-1-secondary*secondary)
                identity(prefix+'_B:root', B*B-n*n+incoming*incoming)
                identity(prefix+'_C:value', C-B+t)
                identity(prefix+'_D:value', D-Q*B+V*incoming)
                identity(prefix+'_E:value', E-Q*t+V*u)
                identity(prefix+':tangential', Q*(u-incoming)-V*C)
                identity(prefix+':unit', u*u+t*t-1)
                identity(prefix+':shared_invariant', D*D-E*E-rho)
                identity(prefix+':gain_invariant', Q*(D-E)-(1+aa)*C)
                for suffix in ('Q', 'B', 't', 'D'):
                    lower(prefix+'_'+suffix, F(0), True)
                lower(prefix+'_E', F(0))
                difference = _linear_range(u-incoming, box)
                differences.append(_square(difference))
                block_ports.append(dict(axis=axis, incoming=index[incoming_name],
                                        outgoing=index[prefix+'_u'], difference_interval=difference))
            energies.append(tuple(sum(pair[j] for pair in differences) for j in (0, 1)))
            ports.append(tuple(block_ports))
        kernel = hardware_energy_constraints(index[f'n{i+1}'], index[f'a2_{i}'], index[f'kappa_{i}'],
            energies, label=f'prism_{i}:shared_deflection_energy')
        return dict(status='ready', schema=SCHEMA, prism_index=i, sample_indices=samples,
            source_variable_names=names, source_fingerprint=_fingerprint(graph), source_cell=box,
            verified_source_identities=tuple(checked), paired_axis_ports=tuple(ports),
            shared_indices=tuple(range(18)), graph_variable_count=len(names),
            local_to_source_cell=True, zero_wedge_branch_retained=True,
            critical_transmission_closure_retained=True, glass_fixed=False,
            optical_record_evaluations=0, physical_state_evaluations=0,
            full18_recovery_supplied=False, **kernel)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError) as error:
        return dict(status='unresolved', reason=str(error), constraints=(),
                    optical_record_evaluations=0, physical_state_evaluations=0,
                    full18_recovery_supplied=False)


def constraints_for_cell(graph, bounds, certificate):
    """Rebuild the certificate and retain it only on its source cell/subsets.

    Reported cuts are never trusted. Corrupt energy aggregates, source identity
    bindings or exported polynomial coefficients are rejected. A hull leaving
    the original source cell must obtain a new certificate.
    """
    try:
        if certificate['status'] != 'ready' or certificate['schema'] != SCHEMA:
            return None
        if _fingerprint(graph) != certificate['source_fingerprint']:
            return None
        target = _box(graph, bounds)
        source = certificate['source_cell']
        if len(target) != len(source) or any(not lo <= a <= b <= hi
                                             for (lo, hi), (a, b) in zip(source, target)):
            return None
        rebuilt = shared_optical_energy_cuts(graph, source, prism_index=certificate['prism_index'],
                                            sample_indices=certificate['sample_indices'])
        if rebuilt['status'] != 'ready':
            return None
        keys = ('source_variable_names', 'source_fingerprint', 'verified_source_identities',
                'paired_axis_ports', 'maximum_energy_lower', 'minimum_energy_upper', 'energy_intervals')
        if any(rebuilt[key] != certificate[key] for key in keys):
            return None
        claimed = certificate['constraints']
        if len(claimed) != len(rebuilt['constraints']) or any(
                a.label != b.label or a.relation != b.relation or a.polynomial.terms != b.polynomial.terms
                for a, b in zip(claimed, rebuilt['constraints'])):
            return None
        return rebuilt['constraints']
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        return None
