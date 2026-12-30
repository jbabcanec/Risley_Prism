"""Independent exact audit of the shared-energy graph, without optical states."""
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import hashlib
import json
import sys

import sympy as S

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from risley_lattice.algebraic_graph import Polynomial as P, Constraint
from risley_lattice.reduced_transfer_graph import build_reduced_transfer_graph
from risley_lattice.optical_shared_cut_2026_09_27 import shared_optical_energy_cuts
from risley_lattice.optical_shared_energy_graph_2026_09_27 import (
    build_shared_energy_graph as build, verify_shared_energy_graph as verify,
    energy_graph_for_cell as attach, _fingerprint)


def main():
    checks = []

    def check(label, result):
        assert result, label
        checks.append(label)

    # Free polynomial variables only: no point on an optical graph is supplied.
    Q, V, B, x, u, t, C, D, E, n, aa, kap, ek, el = S.symbols(
        'Q V B x u t C D E n aa kap ek el', real=True)
    R2 = Q**2 + V**2
    Din, Ein = Q*B-V*x, Q*t-V*u
    Sin, Sout = Q*x+V*B, Q*u+V*t
    check('incoming Lagrange identity', S.expand(Din**2+Sin**2-R2*(B**2+x**2)) == 0)
    check('outgoing Lagrange identity', S.expand(Ein**2+Sout**2-R2*(u**2+t**2)) == 0)
    check('same tangential component follows exact direction equation',
          S.expand(Sout-Sin-(Q*(u-x)-V*C)-V*(t-B+C)) == 0)
    check('upper gain square uses nonnegative critical term',
          S.expand(D**2-E**2-(D-E)**2-2*E*(D-E)) == 0)
    check('lower gain rationalization factorization',
          S.expand((n**2-1)-(n-1)*(n+1)) == 0)
    lower_l = el*(1+aa)-aa*(kap-2*n+2)
    upper_k = aa*kap-ek*(1+aa)
    cross = (n+1)*el-(n-1)*ek
    check('ordered cross-sample sign and all coefficients', S.expand(
        (1+aa)*cross-(n+1)*lower_l-(n-1)*upper_k-2*aa*(kap-n*n+1)) == 0)
    check('zero wedge and zero energies impose no glass constraint', all(
        S.expand(poly.subs({aa: 0, ek: 0, el: 0})) == 0 for poly in (lower_l, upper_k, cross)))
    check('upper gain envelope includes critical E equals zero',
          S.expand((D**2-E**2-(D-E)**2).subs(E, 0)) == 0)

    graph = build_reduced_transfer_graph(2)
    original = _fingerprint(graph)
    index = {name: j for j, name in enumerate(graph.variable_names)}
    ports = tuple((prism, sample) for prism in range(3) for sample in range(2))
    pairs = tuple((prism, k, 1-k) for prism in range(3) for k in range(2))
    certificate = build(graph, ports=ports, pairs=pairs)
    check('complete three-prism symbolic construction', certificate['status'] == 'ready')
    check('source graph remains byte-fingerprint equivalent', _fingerprint(graph) == original)
    check('exact source replay', verify(graph, None, certificate))
    extended = certificate['graph']
    check('all native prior descriptors preserved', extended.priors == graph.priors)
    check('all eighteen unknown coordinates and original bounds retained',
          extended.physical_names == graph.physical_names and
          all(extended.rational_bounds[j] == graph.rational_bounds[j] for j in range(18)))
    check('no material-index singleton inserted', all(
        extended.rational_bounds[j][0] < extended.rational_bounds[j][1] for j in (9, 10, 11)))
    def rows(constraints):
        return tuple((c.label, c.relation, c.polynomial.terms) for c in constraints)
    check('all source equations and guards retained in original order',
          rows(extended.equalities[:len(graph.equalities)]) == rows(graph.equalities) and
          rows(extended.inequalities[:len(graph.inequalities)]) == rows(graph.inequalities))
    check('all new inequalities are closed quadratic constraints', all(
        c.relation == 'ge' and c.polynomial.degree <= 2
        for c in extended.inequalities[len(graph.inequalities):]))
    check('source coordinate output mapping retained', extended.output_indices == graph.output_indices)
    check('declared energy count matches actual graph enlargement',
          len(extended.variable_names)-len(graph.variable_names) == 6 and
          len(extended.equalities)-len(graph.equalities) == 6 and
          len(extended.inequalities)-len(graph.inequalities) == 18)

    # Independent source identities are tested one at a time, including both axes.
    kernel = shared_optical_energy_cuts(graph, graph.rational_bounds, prism_index=1, sample_indices=(1,))
    check('energy kernel source hypotheses available', kernel['status'] == 'ready')
    for label in kernel['verified_source_identities']:
        bad = deepcopy(graph)
        j = next(j for j, c in enumerate(bad.equalities) if c.label == label)
        c = bad.equalities[j]
        bad.equalities[j] = Constraint(c.label, c.polynomial+1, c.relation)
        check('required source polynomial mutation rejected: '+label,
              build(bad, ports=((1, 1),))['status'] == 'unresolved')
    for axis in (0, 1):
        for suffix in ('Q', 'B', 't', 'D', 'E'):
            bad = deepcopy(graph)
            j = index[f'prism_{axis}_1_1_{suffix}']
            _, high = bad.rational_bounds[j]
            bad.rational_bounds[j] = (F(-1) if suffix == 'E' else F(0), high)
            check(f'wrong branch lower bound rejected: axis {axis} {suffix}',
                  build(bad, ports=((1, 1),))['status'] == 'unresolved')

    zero = dict(graph.rational_bounds)
    for prism in range(3):
        zero[3+prism] = (F(0), F(0))
        zero[index[f'a2_{prism}']] = (F(0), F(0))
    zero_certificate = build(graph, zero, ports=ports, pairs=pairs)
    check('zero wedge source cells accepted without splitting signs', zero_certificate['status'] == 'ready')
    check('zero wedge leaves all three glass intervals unchanged', all(
        zero_certificate['graph'].rational_bounds[j] == graph.rational_bounds[j] for j in (9, 10, 11)))
    critical = dict(graph.rational_bounds)
    for prism, sample in ports:
        for axis in (0, 1):
            critical[index[f'prism_{axis}_{sample}_{prism}_E']] = (F(0), F(0))
    check('critical transmitted-root closure accepted symbolically',
          build(graph, critical, ports=ports, pairs=pairs)['status'] == 'ready')
    check('both signs of every wedge preserved on unrestricted source', all(
        extended.rational_bounds[j][0] < 0 < extended.rational_bounds[j][1] for j in (3, 4, 5)))

    # A local certificate may not follow a CID hull outside any source coordinate.
    local = dict(graph.rational_bounds)
    selected = list(range(18)) + [index['prism_0_0_0_u'], index['beam_X_1']]
    for j in selected:
        lo, hi = local[j]
        local[j] = ((3*lo+hi)/4, (lo+3*hi)/4)
    scoped = build(graph, local, ports=ports, pairs=pairs)
    check('local full-cell construction and replay', verify(graph, local, scoped))
    for j in selected:
        broader = dict(local)
        broader[j] = graph.rational_bounds[j]
        check('scope guards original coordinate '+graph.variable_names[j],
              attach(graph, broader, scoped)['status'] == 'unresolved')
    child = dict(local)
    for j in selected:
        lo, hi = child[j]
        child[j] = ((lo+hi)/2, (lo+hi)/2)
    attached = attach(graph, child, scoped)
    check('contained singleton child keeps all original coordinates',
          attached['status'] == 'ready' and all(attached['bounds'][j] == child[j] for j in range(len(child))))
    check('child energy bounds remain safe source-cell bounds', all(
        attached['bounds'][j] == scoped['graph'].rational_bounds[j]
        for j in range(len(graph.variable_names), len(extended.variable_names))))

    # A self-consistent claimed hash cannot authorize changed mathematical content.
    for mutation in ('new_definition', 'new_cross_sign', 'energy_bound', 'missing_guard', 'native_index', 'prior', 'output'):
        bad = deepcopy(certificate)
        altered = bad['graph']
        if mutation == 'new_definition':
            c = altered.equalities[-1]
            altered.equalities[-1] = Constraint(c.label, c.polynomial+1, c.relation)
        elif mutation == 'new_cross_sign':
            c = altered.inequalities[-1]
            altered.inequalities[-1] = Constraint(c.label, -c.polynomial, c.relation)
        elif mutation == 'energy_bound':
            altered.rational_bounds[len(graph.variable_names)] = (F(0), F(0))
        elif mutation == 'missing_guard':
            altered.inequalities.pop(0)
        elif mutation == 'native_index':
            altered.rational_bounds[10] = (F(3, 2), F(3, 2))
        elif mutation == 'prior':
            altered.priors.pop()
        else:
            altered.output_indices = list(reversed(altered.output_indices))
        bad['extended_fingerprint'] = _fingerprint(altered)
        check('self-consistent corrupt extension rejected: '+mutation, not verify(graph, None, bad))
    for malformed in (None, [], 7, {}, {'status': 'ready'}):
        check('malformed verifier input '+repr(malformed), not verify(graph, None, malformed))
        check('malformed attach input '+repr(malformed), attach(graph, None, malformed)['status'] == 'unresolved')
    for options in ({'ports': ((True, 0),)}, {'ports': ((0, False),)},
                    {'ports': ((0, 0), (0, 0))}, {'ports': ((0, 0),), 'pairs': ((0, 0, 1),)},
                    {'ports': ports, 'pairs': pairs, 'max_pairs': 0},
                    {'ports': ports, 'max_ports': 0}, {'ports': ports, 'max_rational_bits': 1}):
        answer = build(graph, **options)
        check('malformed or capped construction returns no graph '+repr(options),
              answer['status'] == 'unresolved' and answer['graph'] is None)
    fabricated = deepcopy(certificate)
    fabricated['source_proofs'] = None
    fabricated['definitions'] = 'untrusted explanatory metadata'
    fabricated['cross_proofs'] = None
    check('unused claimed proof metadata cannot change reconstructed graph', verify(graph, None, fabricated))

    sources = (
        'risley_lattice/optical_shared_energy_graph_2026_09_27.py',
        'risley_lattice/optical_shared_cut_2026_09_27.py',
        'risley_lattice/reduced_transfer_graph.py',
        'experiments/optical_shared_energy_independent_audit_2026_09_27.py',
        'paper/OPTICAL_SHARED_ENERGY_INDEPENDENT_AUDIT_2026_09_27.md',
    )
    report = dict(status='PASS', checks=checks, check_count=len(checks),
        independent_audit=True, optical_records=0, optical_states=0, optical_forward_calls=0,
        optical_graph_contractions=0, physical_existence_claimed=False,
        full18_recovery_claimed=False, all18_priors_retained=True,
        zero_wedge_and_critical_closure_retained=True,
        source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in sources})
    target = ROOT/'experiments/results/constructive_turbo_2026_09_27/optical_shared_energy_independent_audit.json'
    target.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print('PASS', len(checks), 'independent exact symbolic/source-binding checks')


if __name__ == '__main__':
    main()
