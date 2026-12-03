"""Singleton-aware exact-verified LP contraction of shared polynomial cells.

The existing quadratic LP is an outer relaxation. Numerical proposals never
establish feasibility or exclusion. Each accepted bound is reconstructed from
the actual LP with exact residual correction, and its supplied witness must
match that LP, objective and box. Call-local extra constraints must already
be proved necessary on the caller's cell; this module cannot establish their
optical provenance. No optical model is evaluated.
"""
from copy import deepcopy
from dataclasses import dataclass
from fractions import Fraction as F
import json
import math
from types import SimpleNamespace

from .algebraic_graph import Constraint, Polynomial
from .poly_dual import exact_rational as q, verify_bound
from .polynomial_lp import build_relaxation


@dataclass(frozen=True)
class _Constraint:
    label: str
    relation: str
    terms: tuple


def _canonical_constraints(constraints, dimension):
    answer = []
    for c in constraints:
        if c.relation not in ('eq', 'ge', 'gt', 'ne'):
            raise ValueError('Supported polynomial relations: eq, ge, gt, ne')
        terms = c.polynomial.terms.items() if hasattr(c, 'polynomial') else c.terms
        collected = {}
        for monomial, coefficient in terms:
            if len(monomial) > 2 or any(type(i) is not int or not 0 <= i < dimension
                                        for i in monomial):
                raise ValueError('Expected quadratic terms with valid coordinate indices')
            monomial = tuple(sorted(monomial))
            collected[monomial] = collected.get(monomial, F(0))+q(coefficient)
        answer.append(_Constraint(str(c.label), c.relation,
                     tuple(sorted((m, a) for m, a in collected.items() if a))))
    return tuple(answer)


def _constant_holds(relation, value):
    return {'eq': value == 0, 'ge': value >= 0,
            'gt': value > 0, 'ne': value != 0}[relation]


def verify_lp_proposal(lp, proposal, *, index=None, sense='upper'):
    """Return a reconstructed exact proof, or None for a rejected proposal.

    index=None means an upper bound on the zero objective (an exclusion if
    negative). Certificate status, floating bounds and witness-owned LP rows
    are never authorities. Comparison of canonical witness encodings rejects
    foreign rows, objectives, bounds and malformed Boolean indices.
    """
    try:
        if sense not in ('lower', 'upper'):
            return None
        if index is not None and (type(index) is not int
                                 or not 0 <= index < lp.original_variable_count):
            return None
        if index is None and sense != 'upper':
            return None
        claimed = proposal['certificate']
        if claimed['verified'] is not True or claimed['sense'] != sense:
            return None
        witness = claimed['witness']
        objective = {} if index is None else {index: 1}
        proof = verify_bound(objective, lp.eq_rows, lp.eq_rhs,
                             lp.ub_rows, lp.ub_rhs, lp.bounds,
                             witness['eq_mult'], witness['ub_mult'],
                             sense=sense, include_witness=True)
        # Exact canonical JSON comparison distinguishes bool from int and
        # ties every witness field to this freshly built authoritative LP.
        canonical = lambda obj: json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)
        if canonical(witness) != canonical(proof['witness']):
            return None
        if q(claimed['exact_bound']) != q(proof['exact_bound']):
            return None
        return proof
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError, AttributeError):
        return None


class VerifiedLPContractor:
    """One global variable map, including exactly fixed shared coordinates."""
    def __init__(self, variable_names, constraints, *, shared_indices=()):
        self.variable_names = tuple(variable_names)
        n = len(self.variable_names)
        if (not n or any(not isinstance(x, str) for x in self.variable_names)
                or len(set(self.variable_names)) != n):
            raise ValueError('Distinct variable names required')
        self.shared_indices = tuple(shared_indices)
        if len(set(self.shared_indices)) != len(self.shared_indices) or any(
                type(i) is not int or not 0 <= i < n for i in self.shared_indices):
            raise ValueError('Invalid shared coordinate indices')
        self.constraints = _canonical_constraints(constraints, n)

    @classmethod
    def from_network(cls, network):
        return cls(network.variable_names, network.constraints,
                   shared_indices=network.shared_indices)

    @classmethod
    def from_graph(cls, graph):
        if len(graph.physical_names) != 18 or tuple(graph.physical_names) != tuple(graph.variable_names[:18]):
            raise ValueError('Expected the full eighteen-coordinate graph interface')
        return cls(graph.variable_names, tuple(graph.equalities)+tuple(graph.inequalities),
                   shared_indices=range(18))

    def _box(self, bounds):
        if isinstance(bounds, dict):
            pairs = [bounds[i] if i in bounds else bounds[name]
                     for i, name in enumerate(self.variable_names)]
        else:
            pairs = list(bounds)
        if len(pairs) != len(self.variable_names):
            raise ValueError('One finite bound pair per original coordinate required')
        box = tuple(tuple(q(value) for value in pair) for pair in pairs)
        if any(len(pair) != 2 or pair[0] > pair[1] for pair in box):
            raise ValueError('Finite ordered bounds required; singleton bounds are allowed')
        return box

    @staticmethod
    def _substitute(constraint, box, reverse):
        terms = {}
        for monomial, coefficient in constraint.terms:
            variables = []
            for i in monomial:
                if box[i][0] == box[i][1]:
                    coefficient *= box[i][0]
                else:
                    variables.append(reverse[i])
            monomial = tuple(variables)
            terms[monomial] = terms.get(monomial, F(0))+coefficient
        return {m: a for m, a in terms.items() if a}

    def verify_constant_exclusion(self, bounds, certificate, *, extra_constraints=()):
        """Recheck an exact contradiction after singleton substitution."""
        try:
            box = self._box(bounds)
            constraints = self.constraints+_canonical_constraints(extra_constraints, len(box))
            i = certificate['constraint_index']
            if certificate['kind'] != 'constant_constraint_exclusion' or type(i) is not int:
                return False
            if not 0 <= i < len(constraints):
                return False
            free = tuple(j for j, pair in enumerate(box) if pair[0] != pair[1])
            reverse = {old: new for new, old in enumerate(free)}
            c = constraints[i]
            terms = self._substitute(c, box, reverse)
            value = terms.get((), F(0))
            return (not any(m for m in terms) and not _constant_holds(c.relation, value)
                    and certificate['relation'] == c.relation
                    and certificate['label'] == c.label and q(certificate['value']) == value)
        except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
            return False

    def _reduction(self, box, constraints):
        free = tuple(i for i, pair in enumerate(box) if pair[0] != pair[1])
        reverse = {old: new for new, old in enumerate(free)}
        equalities, inequalities = [], []
        for i, c in enumerate(constraints):
            terms = self._substitute(c, box, reverse)
            if not any(m for m in terms):
                value = terms.get((), F(0))
                if not _constant_holds(c.relation, value):
                    return free, None, dict(kind='constant_constraint_exclusion',
                        constraint_index=i, label=c.label, relation=c.relation, value=value)
                continue
            reduced = Constraint(c.label, Polynomial(terms), c.relation)
            (equalities if c.relation == 'eq' else inequalities).append(reduced)
        if not free:
            return free, None, None
        graph = SimpleNamespace(variable_names=[self.variable_names[i] for i in free],
                                equalities=equalities, inequalities=inequalities)
        return free, build_relaxation(graph, [box[i] for i in free]), None

    def contract(self, bounds, *, extra_constraints=(), coordinates=None,
                 max_rounds=1, max_proposals=64, time_limit=1., proposer=None,
                 include_events=False):
        """Retain all compatible points; a nonempty output remains unresolved.

        ``proposer(lp, index, sense, time_limit)`` may replace HiGHS proposals.
        ``index=None`` requests exclusion. It receives a private LP copy; it
        cannot mutate the authoritative verification problem. Missing, failed
        or rejected certificates preserve the box. Numerical optimizer status
        is immaterial when a valid independently verified dual is available.

        Extra cuts are local to this call and must hold on its entire box.
        Bounds certified during a round use that round's outer LP; the next
        round rebuilds and eliminates newly fixed coordinates exactly.
        """
        if type(max_rounds) is not int or max_rounds < 0:
            raise ValueError('Nonnegative round budget required')
        if type(max_proposals) is not int or max_proposals < 0:
            raise ValueError('Nonnegative proposal budget required')
        if isinstance(time_limit, bool) or not math.isfinite(float(time_limit)) or time_limit <= 0:
            raise ValueError('Positive finite proposal time limit required')
        original = self._box(bounds)
        box = list(original)
        extra = tuple(extra_constraints)
        constraints = self.constraints+_canonical_constraints(extra, len(box))
        target = tuple(range(len(box))) if coordinates is None else tuple(coordinates)
        if len(set(target)) != len(target) or any(type(i) is not int or not 0 <= i < len(box) for i in target):
            raise ValueError('Distinct valid target coordinates required')
        events, rounds = [], []
        used = accepted = rejected = failed = updates = 0
        termination, exclusion = 'round_limit', None

        def request(lp, index, sense):
            nonlocal used, accepted, rejected, failed
            used += 1
            try:
                private = deepcopy(lp)
                if proposer is not None:
                    answer = proposer(private, index, sense, time_limit)
                elif index is None:
                    answer = private.propose_exclusion(time_limit=time_limit, include_witness=True)
                else:
                    answer = private.propose_bound(index, sense=sense, time_limit=time_limit, include_witness=True)
            except Exception:
                # A proposal failure is never mathematical evidence.
                failed += 1
                return None
            proof = verify_lp_proposal(lp, answer, index=index, sense=sense)
            if proof is None:
                rejected += 1
            else:
                accepted += 1
            return proof

        for iteration in range(max_rounds):
            before_round = tuple(box)
            free, lp, constant = self._reduction(before_round, constraints)
            if constant is not None:
                if not self.verify_constant_exclusion(before_round, constant, extra_constraints=extra):
                    raise ArithmeticError('Independent constant exclusion rejection')
                exclusion = dict(method='constant_constraint', certificate=constant,
                                 proof_box=before_round)
                termination = 'proved_exclusion'
                break
            rounds.append(dict(round=iteration, free_original_indices=free,
                               singleton_original_indices=tuple(i for i in range(len(box)) if i not in free),
                               lp_statistics=None if lp is None else lp.statistics()))
            if lp is None:
                termination = 'all_coordinates_singleton'; break
            reverse = {old: new for new, old in enumerate(free)}
            if used >= max_proposals:
                termination = 'proposal_limit'; break
            proof = request(lp, None, 'upper')
            if proof is not None and q(proof['exact_bound']) < 0:
                exclusion = dict(method='verified_zero_upper', certificate=proof,
                                 proof_box=before_round)
                termination = 'proved_exclusion'; break
            for old in target:
                if old not in reverse:
                    continue
                for sense in ('lower', 'upper'):
                    if used >= max_proposals:
                        termination = 'proposal_limit'; break
                    index = reverse[old]
                    proof = request(lp, index, sense)
                    if proof is None:
                        continue
                    value = lp.centers[index]+lp.scales[index]*q(proof['exact_bound'])
                    lo, hi = box[old]
                    candidate = (max(lo, value), hi) if sense == 'lower' else (lo, min(hi, value))
                    if candidate[0] > candidate[1]:
                        exclusion = dict(method='verified_empty_coordinate', original_coordinate=old,
                            sense=sense, certified_native_bound=value, previous=box[old],
                            certificate=proof, proof_box=before_round)
                        termination = 'proved_exclusion'; break
                    if candidate != box[old]:
                        if include_events:
                            events.append(dict(round=iteration, original_coordinate=old,
                                reduced_coordinate=index, sense=sense, before=box[old],
                                after=candidate, certificate=proof, proof_box=before_round))
                        box[old] = candidate
                        updates += 1
                if exclusion is not None or termination == 'proposal_limit':
                    break
            if exclusion is not None or termination == 'proposal_limit':
                break
            if tuple(box) == before_round:
                termination = 'no_verified_improvement'; break

        changed = [i for i, pair in enumerate(box) if pair != original[i]]
        result = dict(status='excluded' if exclusion else 'unresolved',
            box=None if exclusion else tuple(box), termination=termination,
            compatible_points_preserved=True, physical_existence_claimed=False,
            retained_coordinate_count=len(box), shared_indices=self.shared_indices,
            changed_indices=changed,
            changed_shared_indices=[i for i in changed if i in self.shared_indices],
            proposal_count=used, verified_proposal_count=accepted,
            rejected_proposal_count=rejected, failed_proposal_count=failed,
            bound_updates=updates, rounds=rounds, exclusion=exclusion,
            extra_constraint_count=len(extra), extra_constraints_scope='this call only',
            optical_record_evaluations=0, full18_recovery_supplied=False)
        if include_events:
            result['events'] = events
        return result
