"""Bounded shared-cell propagation with guarded rotor feedback and disjunction.

Every supplied graph constraint remains in each network. Sign-local cuts are
discarded before sibling hulls. Resource exhaustion retains unfinished cells.
No optical evaluator is used and no nonempty output is called feasible.
"""
from fractions import Fraction as F
import hashlib
import json

from .algebraic_graph import Polynomial as P, Constraint
from .polynomial_contractors import PolynomialContractorNetwork
from .reduced_rotor_ports import (reduced_graph_rotor_problem, make_reduced_rotor_cut,
                                  rotor_cut_constraint_for_cell)
from .rotor_cell_exclusion import propose_cell_exclusion, verify_cell_exclusion
from .verified_lp_contractor_2026_09_27 import VerifiedLPContractor


def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise ValueError('Exact integer/Fraction proof quantities required')
    return F(value)


def _hull(boxes):
    return None if not boxes else tuple((min(b[j][0] for b in boxes), max(b[j][1] for b in boxes))
                                       for j in range(len(boxes[0])))


def _weights(proposed, row_count):
    pairs = tuple((j, _q(w)) for j,w in proposed)
    if (not pairs or len({j for j,w in pairs}) != len(pairs) or
            any(type(j) is not int or not 0 <= j < row_count or w < 0 for j,w in pairs) or
            not any(w > 0 for j,w in pairs)):
        raise ValueError('Distinct valid row indices and nonnegative nonzero weights required')
    return tuple(sorted((j,w) for j,w in pairs if w))


class JointCellContractor:
    """Compose exact contractors without transferring child cuts to a hull.

    Optional ``cut_maker`` and ``cut_checker`` must be supplied together.
    They receive (rows,radius2,interval,weights), with the checker receiving
    the proposed proof as a fifth argument. This is a trusted proof-extension
    boundary: soundness requires the checker to verify a necessary RHS lower
    bound for those exact inputs. No proposal alone is accepted.
    """
    def __init__(self, graph, extra_constraints=(), *, rotors=(0,1,2), supports=None,
                 cut_maker=None, cut_checker=None):
        self.graph = graph
        self.extra_constraints = tuple(extra_constraints)
        self.base_constraints = tuple(graph.equalities)+tuple(graph.inequalities)+self.extra_constraints
        self.network = PolynomialContractorNetwork.from_graph(graph, self.extra_constraints)
        self.rotors = tuple(rotors)
        if len(set(self.rotors)) != len(self.rotors) or any(type(i) is not int or not 0 <= i < 3 for i in self.rotors):
            raise ValueError('Distinct physical-order rotor indices required')
        if (cut_maker is None) != (cut_checker is None):
            raise ValueError('A custom cut maker requires its independent checker')
        self.cut_maker, self.cut_checker = cut_maker, cut_checker
        if supports is None:
            # Four first-neighbor difference supports. They make no guessed
            # physical/sign/speed assertion; they only choose necessary cuts.
            defaults = (((3,1),(8,1)), ((4,1),(7,1)),
                        ((5,1),(10,1)), ((6,1),(9,1))) if graph.n_samples >= 2 else ()
            self.supports = {i: defaults for i in self.rotors}
        else:
            self.supports = {i: tuple(tuple(pair for pair in support) for support in supports.get(i, ()))
                             for i in self.rotors}
        self.source_fingerprint = self._fingerprint()

    def _fingerprint(self):
        g = self.graph
        constraints = tuple(g.equalities)+tuple(g.inequalities)+self.extra_constraints
        data = dict(names=g.variable_names, physical=g.physical_names, samples=g.n_samples, dt=str(g.dt),
                    bounds=[(j,str(lo),str(hi)) for j,(lo,hi) in sorted(g.rational_bounds.items())],
                    priors=[(p.variable,p.lower.kind,str(p.lower.value),p.lower.sign,
                             p.upper.kind,str(p.upper.value),p.upper.sign) for p in g.priors],
                    constraints=[(c.label,c.relation,[(m,str(a)) for m,a in sorted(c.polynomial.terms.items())])
                                 for c in constraints])
        return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()

    def contract(self, bounds, *, max_rounds=2, max_constraint_visits=10000,
                 max_constraint_visits_per_pass=128,
                 max_rotor_calls=24, max_cut_calls=48, max_rotor_rows=1000,
                 max_rotor_input_bits=256, max_rational_bits=4096, sqrt_bits=80,
                 max_lp_proposals=0, max_lp_proposals_per_pass=8,
                 lp_coordinates=None, lp_time_limit=1., lp_proposer=None,
                 cid_coordinate=None, cid_slices=1, max_cid_slices=8,
                 include_events=False):
        """Return a preserving outer hull, or exclusion of every covering leaf.

        Budgets bound rounds, constraint visits, rotor/cut calls, row counts,
        endpoint bit sizes and CID slices. They are not wall-clock guarantees
        for arbitrary exact-rational arithmetic or user-supplied proof hooks.
        """
        integer_caps = dict(max_rounds=max_rounds,max_constraint_visits=max_constraint_visits,
                            max_constraint_visits_per_pass=max_constraint_visits_per_pass,
                            max_rotor_calls=max_rotor_calls,max_cut_calls=max_cut_calls,
                            max_lp_proposals=max_lp_proposals,max_lp_proposals_per_pass=max_lp_proposals_per_pass,
                            max_rotor_rows=max_rotor_rows,max_rotor_input_bits=max_rotor_input_bits,
                            cid_slices=cid_slices,max_cid_slices=max_cid_slices)
        if any(type(v) is not int or v < 0 for v in integer_caps.values()) or cid_slices < 1:
            raise ValueError('Nonnegative integer resource caps and positive slice count required')
        if type(sqrt_bits) is not int or not 32 <= sqrt_bits <= 4096:
            raise ValueError('Square-root precision must be from32 to4096')
        if cid_coordinate is not None and (type(cid_coordinate) is not int or cid_coordinate not in range(18)):
            raise ValueError('CID must select a shared physical coordinate')
        targets = tuple(range(18)) if lp_coordinates is None else tuple(lp_coordinates)
        if len(set(targets)) != len(targets) or any(type(i) is not int or i not in range(18) for i in targets):
            raise ValueError('LP targets must be distinct shared physical coordinates')
        # This validates and converts bounds with zero polynomial visits.
        original = self.network.contract(bounds,max_steps=0,max_rational_bits=max_rational_bits,sqrt_bits=sqrt_bits)['box']
        used = dict(constraint_visits=0,rotor_calls=0,cut_calls=0,lp_proposals=0)
        limits, events = set(), []
        base_priority = 0
        visited_base_indices = set()
        statistics = dict(sign_branches=0,rotor_exclusions=0,polynomial_exclusions=0,
                          accepted_local_cuts=0,rejected_cut_proposals=0,unresolved_port_calls=0,
                          sibling_hulls=0,local_cut_sets_discarded=0,cid_children=0,
                          verified_lp_proposals=0,rejected_lp_proposals=0,failed_lp_proposals=0,
                          lp_bound_updates=0,lp_exclusions=0,incomplete_polynomial_passes=0)

        def finish(box, termination, survivors=()):
            # A mutable source graph may not inherit the old network/cuts.
            if self._fingerprint() != self.source_fingerprint:
                box, termination, survivors = original, 'source_graph_changed', (original,)
            changed = [] if box is None else [i for i in range(len(box)) if box[i] != original[i]]
            result = dict(status='excluded' if box is None else 'unresolved',box=box,
                          termination=termination,changed_indices=changed,
                          changed_shared_indices=[i for i in changed if i < 18],
                          shared_indices=tuple(range(18)),retained_coordinate_count=len(original),
                          supplied_constraint_count=len(self.base_constraints),
                          compatible_points_preserved=True,physical_existence_claimed=False,
                          optical_record_evaluations=0,optical_forward_calls=0,
                          used=used.copy(),resource_limits_encountered=sorted(limits),
                          statistics=statistics.copy(),surviving_cid_boxes=tuple(survivors),
                          base_constraint_indices_visited=tuple(sorted(visited_base_indices)),
                          source_fingerprint=self.source_fingerprint,
                          custom_cut_checker_is_trusted_extension=self.cut_checker is not None,
                          local_cuts_exported_for_unrestricted_reuse=False)
            if include_events:
                result['events'] = events
            return result

        def propagate(box, local=(), context=None):
            nonlocal base_priority
            count = len(self.base_constraints)
            order = tuple(range(base_priority,count))+tuple(range(base_priority))
            # Resume bounded passes with a different initial base priority.
            # All constraints remain present; local cuts take initial priority.
            network = PolynomialContractorNetwork(self.graph.variable_names,
                tuple(local)+tuple(self.base_constraints[j] for j in order),shared_indices=range(18))
            available = min(max_constraint_visits_per_pass,max_constraint_visits-used['constraint_visits'])
            if available:
                out = network.contract(box,max_steps=available,max_rational_bits=max_rational_bits,sqrt_bits=sqrt_bits)
                used['constraint_visits'] += out['constraint_visits']
                initial_base_visits = max(0,min(count,out['constraint_visits']-len(local)))
                visited_base_indices.update(order[:initial_base_visits])
                if count:
                    base_priority = (base_priority+initial_base_visits)%count
                if out['termination'] in ('step_limit','rational_bit_limit'):
                    limits.add(out['termination'])
                if out['termination'] == 'step_limit':
                    statistics['incomplete_polynomial_passes'] += 1
                if out['status'] == 'excluded':
                    statistics['polynomial_exclusions'] += 1
                if include_events:
                    events.append(dict(kind='polynomial',context=context,status=out['status'],
                                       termination=out['termination'],local_cut_count=len(local),
                                       exclusion=out['exclusion']))
                box = out['box']
                if box is None:
                    return None
            else:
                limits.add('constraint_visits')
            if max_lp_proposals:
                available_lp = min(max_lp_proposals_per_pass,max_lp_proposals-used['lp_proposals'])
                if available_lp:
                    # Build from this exact child network, including only its
                    # validated local cuts. Normalization/LP is never reused.
                    lp = VerifiedLPContractor.from_network(network)
                    out = lp.contract(box,coordinates=targets,max_rounds=1,max_proposals=available_lp,
                                      time_limit=lp_time_limit,proposer=lp_proposer,include_events=include_events)
                    used['lp_proposals'] += out['proposal_count']
                    statistics['verified_lp_proposals'] += out['verified_proposal_count']
                    statistics['rejected_lp_proposals'] += out['rejected_proposal_count']
                    statistics['failed_lp_proposals'] += out['failed_proposal_count']
                    statistics['lp_bound_updates'] += out['bound_updates']
                    if out['status'] == 'excluded':
                        statistics['lp_exclusions'] += 1
                    if out['termination'] == 'proposal_limit':
                        limits.add('lp_proposals')
                    if include_events:
                        events.append(dict(kind='verified_lp',context=context,status=out['status'],
                                           local_cut_count=len(local),proposal_count=out['proposal_count'],
                                           exclusion=out['exclusion'],updates=out.get('events',())))
                    box = out['box']
                else:
                    limits.add('lp_proposals')
            return box

        def rotor_inputs_within_caps(branch):
            if len(branch['rows']) > max_rotor_rows:
                limits.add('rotor_rows'); return False
            values = [branch['radius2'],*branch['interval']]
            values.extend(v for row in branch['rows'] for v in row[1:])
            if any(max(v.numerator.bit_length(),v.denominator.bit_length()) > max_rotor_input_bits for v in values):
                limits.add('rotor_input_bits'); return False
            return True

        def make_cut(child, rotor, sign, branch, proposed):
            if used['cut_calls'] >= max_cut_calls:
                limits.add('cut_calls'); return None
            used['cut_calls'] += 1
            try:
                weights = _weights(proposed,len(branch['rows']))
                if self.cut_maker is None:
                    cut = make_reduced_rotor_cut(self.graph,child,weights,prism_index=rotor,sign=sign,sqrt_bits=sqrt_bits)
                    constraint = rotor_cut_constraint_for_cell(self.graph,child,cut)
                    if constraint is None:
                        statistics['rejected_cut_proposals'] += 1; return None
                else:
                    proof = self.cut_maker(branch['rows'],branch['radius2'],branch['interval'],weights)
                    if self.cut_checker(branch['rows'],branch['radius2'],branch['interval'],weights,proof) is not True:
                        statistics['rejected_cut_proposals'] += 1; return None
                    lower = _q(proof['lower'])
                    if lower > 0:
                        raise ValueError('A norm-based RHS lower bound must be nonpositive')
                    polynomial = P.constant(-lower)
                    for j,w in weights:
                        polynomial = polynomial+w*branch['rhs_polynomials'][j]
                    constraint = Constraint(f'rotor_{rotor}:checked_local_cut',polynomial,'ge')
                statistics['accepted_local_cuts'] += 1
                if include_events:
                    events.append(dict(kind='local_cut',rotor=rotor,sign=sign,weights=weights,
                                       scope='this sign child and its subsets only',terms=constraint.polynomial.export()))
                return constraint
            except Exception as error:
                # A failed proof extension cannot reject a cell. Preserve it.
                statistics['rejected_cut_proposals'] += 1
                if include_events:
                    events.append(dict(kind='cut_unresolved',error=type(error).__name__))
                return None

        def rotor_round(box, rotor):
            problem = reduced_graph_rotor_problem(self.graph,box,prism_index=rotor)
            if problem['status'] != 'ready':
                statistics['unresolved_port_calls'] += 1
                return box
            survivors = []
            for sign in problem['sign_branches']:
                child = list(box); lo,hi = child[3+rotor]
                child[3+rotor] = (max(lo,F(0)),hi) if sign == 1 else (lo,min(hi,F(0)))
                child = tuple(child)
                statistics['sign_branches'] += 1
                ports = reduced_graph_rotor_problem(self.graph,child,prism_index=rotor)
                if ports['status'] != 'ready':
                    statistics['unresolved_port_calls'] += 1
                    survivors.append(child); continue
                branch = next(b for b in ports['branches'] if b['sign'] == sign)
                capped = rotor_inputs_within_caps(branch)
                if capped and used['rotor_calls'] < max_rotor_calls:
                    used['rotor_calls'] += 1
                    answer = propose_cell_exclusion(branch['rows'],branch['radius2'],branch['interval'])
                    if (answer['status'] == 'excluded' and
                            verify_cell_exclusion(branch['rows'],branch['radius2'],branch['interval'],answer['certificate'])):
                        statistics['rotor_exclusions'] += 1
                        if include_events:
                            events.append(dict(kind='rotor_exclusion',rotor=rotor,sign=sign,
                                               certificate=answer['certificate'],interval=branch['interval']))
                        continue
                elif capped:
                    limits.add('rotor_calls')
                local = []
                if capped:
                    for support in self.supports[rotor]:
                        if used['cut_calls'] >= max_cut_calls:
                            limits.add('cut_calls'); break
                        constraint = make_cut(child,rotor,sign,branch,support)
                        if constraint is not None:
                            local.append(constraint)
                contracted = propagate(child,local,context=dict(rotor=rotor,sign=sign))
                if contracted is not None:
                    survivors.append(contracted)
                # The next branch or hull must never inherit this cut set.
                if local:
                    statistics['local_cut_sets_discarded'] += 1
            statistics['sibling_hulls'] += 1
            return _hull(survivors)

        def process(box):
            if max_rounds == 0:
                limits.add('rounds'); return box
            for round_index in range(max_rounds):
                before = box
                incomplete_before = statistics['incomplete_polynomial_passes']
                box = propagate(box,context=dict(round=round_index))
                if box is None:
                    return None
                for rotor in self.rotors:
                    box = rotor_round(box,rotor)
                    if box is None:
                        return None
                truncated = statistics['incomplete_polynomial_passes'] > incomplete_before
                if box == before and not (truncated and used['constraint_visits'] < max_constraint_visits):
                    return box
            limits.add('rounds')
            return box

        if self._fingerprint() != self.source_fingerprint:
            return finish(original,'source_graph_changed',(original,))
        if cid_slices > max_cid_slices:
            limits.add('cid_slices')
            return finish(original,'resource_limit',(original,))
        children = [original]
        if cid_coordinate is not None and cid_slices > 1:
            lo,hi = original[cid_coordinate]
            children = []
            for k in range(cid_slices):
                child = list(original)
                child[cid_coordinate] = (lo+(hi-lo)*F(k,cid_slices),lo+(hi-lo)*F(k+1,cid_slices))
                children.append(tuple(child))
        survivors = []
        for child in children:
            statistics['cid_children'] += 1
            out = process(child)
            if out is not None:
                survivors.append(out)
        final = _hull(survivors)
        termination = 'proved_exclusion' if final is None else ('resource_limit' if limits else 'preserving_hull')
        return finish(final,termination,survivors)
