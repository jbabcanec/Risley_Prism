"""Capped, first-order sparse moment SDP proposals for quadratic graphs.

Every graph coordinate needs caller-supplied finite rational bounds. Their
validity is a caller obligation. Coefficients are normalized exactly before
conversion to floating point. Solver statuses, duals and moment means are
NUMERICAL PROPOSALS, never certified feasibility/infeasibility or recovery.

Strict positivity is relaxed to nonnegativity; nonzero guards are omitted and
reported. Thus this is an outer relaxation even when those guards are present.
Default bags are constraint supports, with no running-intersection claim.
By default, each affine equality is also multiplied by every variable in each
selected bag containing its support. This is a valid degree-two ideal closure,
limited to represented bag moments. Affine inequalities are multiplied by
1+z_j and 1-z_j using the same bag selection; duplicate rows are discarded.
No sparse-hierarchy convergence or
low-order exactness is claimed.
The SCS time limit excludes CVXPY canonicalization; use an external watchdog
when an end-to-end wall-clock limit is required.
"""
from fractions import Fraction
from itertools import combinations_with_replacement
import math
import time
from types import SimpleNamespace


def _rational(value):
    if isinstance(value, float):
        raise TypeError('Supply explicit Fraction/int/string bounds, not floats')
    return Fraction(value)


def _terms(poly):
    return poly.terms if hasattr(poly, 'terms') else poly


def _normalize(poly, centers, radii):
    """Substitute x_i=center_i+radius_i*z_i using exact Fractions."""
    result = {}
    for monomial, coefficient in _terms(poly).items():
        if len(monomial) > 2:
            raise ValueError('First-order interface requires degree <= 2')
        partial = {(): Fraction(coefficient)}
        for i in monomial:
            expanded = {}
            for key, c in partial.items():
                expanded[key] = expanded.get(key, 0) + c*centers[i]
                nxt = tuple(sorted(key+(i,)))
                expanded[nxt] = expanded.get(nxt, 0) + c*radii[i]
            partial = expanded
        for key, c in partial.items():
            result[key] = result.get(key, 0) + c
    return {key: c for key, c in result.items() if c}


class SparseMomentRelaxation:
    """Build an outer SDP using shared first/second moments on supplied bags.

    ``graph`` supplies ``variable_names``, ``equalities`` and ``inequalities``;
    each constraint has a label, relation and polynomial with a ``terms`` map
    from sorted repeated coordinate tuples to rational coefficients. Bounds
    may be a list or a dict keyed by coordinate index/name. Observation rows
    use the same constraint contract. Objective may be a coordinate index/name
    or polynomial. A feasible moment vector need not admit a physical witness.
    """
    def __init__(self, graph, variable_bounds, observation_constraints=(),
                 bags=None, objective=None, maximize=False, *,
                 include_rlt=True, affine_ideal_closure=True,
                 affine_inequality_rlt=True, max_affine_ideal_rows=50000,
                 max_affine_rlt_rows=100000,
                 max_variables=2000, max_pairs=150000,
                 max_bag_size=80, build_time_limit_secs=30):
        import cvxpy as cp
        import numpy as np
        from scipy.sparse import coo_matrix

        started = time.monotonic()
        if not math.isfinite(build_time_limit_secs) or build_time_limit_secs <= 0:
            raise ValueError('Positive finite build time limit required')

        def check_time():
            if time.monotonic()-started > build_time_limit_secs:
                raise TimeoutError('Sparse moment construction time limit')

        self.graph = graph
        n = len(graph.variable_names)
        if not 1 <= n <= max_variables:
            raise ValueError('Graph exceeds variable cap')
        name_to_index = {name: i for i, name in enumerate(graph.variable_names)}

        def idx(value):
            return name_to_index[value] if isinstance(value, str) else int(value)

        if hasattr(variable_bounds, 'items'):
            bound_map = {idx(k): v for k, v in variable_bounds.items()}
            if set(bound_map) != set(range(n)):
                raise ValueError('Bounds must cover every graph variable exactly')
            bounds = [bound_map[i] for i in range(n)]
        else:
            bounds = list(variable_bounds)
            if len(bounds) != n:
                raise ValueError('Bounds must cover every graph variable')
        bounds = [(_rational(lo), _rational(hi)) for lo, hi in bounds]
        if any(lo > hi for lo, hi in bounds):
            raise ValueError('Reversed variable bounds')
        self.centers = [(lo+hi)/2 for lo, hi in bounds]
        self.radii = [(hi-lo)/2 for lo, hi in bounds]
        constraints = list(graph.equalities)+list(graph.inequalities)+list(observation_constraints)
        self.dropped_nonzero_guards = [c.label for c in constraints if c.relation == 'ne']
        self.relaxed_strict_guards = [c.label for c in constraints if c.relation == 'gt']
        constraints = [c for c in constraints if c.relation != 'ne']
        if any(c.relation not in ('eq', 'ge', 'gt') for c in constraints):
            raise ValueError('Supported relations: eq, ge, gt, ne')
        normalized = [_normalize(c.polynomial, self.centers, self.radii) for c in constraints]
        if objective is None:
            objective = {(): Fraction(0)}
        elif isinstance(objective, (str, int)):
            objective = {(idx(objective),): Fraction(1)}
        objective = _normalize(objective, self.centers, self.radii)

        explicit_bags = bags is not None
        raw_bags = (bags.values() if hasattr(bags, 'values') else bags) if explicit_bags else (
            tuple(sorted({i for key in poly for i in key})) for poly in normalized)
        bag_set = {tuple(sorted({idx(i) for i in bag})) for bag in raw_bags}
        bag_set.discard(())
        for i in range(n):
            if not any(i in bag for bag in bag_set):
                bag_set.add((i,))
        if not explicit_bags:
            for monomial in objective:
                if monomial:
                    bag_set.add(tuple(sorted(set(monomial))))
        self.bags = sorted(bag_set, key=lambda b: (len(b), b))
        if any(len(b) > max_bag_size or any(i < 0 or i >= n for i in b) for b in self.bags):
            raise ValueError('Invalid bag or bag-size cap exceeded')
        supports = [set(i for key in poly for i in key) for poly in normalized]
        bag_supports = [set(b) for b in self.bags]
        for c, support in zip(constraints, supports):
            if not any(support <= b for b in bag_supports):
                raise ValueError('Constraint not covered by any bag: '+c.label)
        self.affine_ideal_rows = []
        base_constraints, base_normalized = list(constraints), list(normalized)
        if affine_ideal_closure:
            extra_constraints, extra_polys = [], []
            for c, poly, support in zip(constraints, normalized, supports):
                check_time()
                if c.relation != 'eq' or max(map(len, poly), default=0) != 1:
                    continue
                multipliers = sorted(set().union(*(b for b in bag_supports if support <= b)))
                for j in multipliers:
                    if len(extra_polys) >= max_affine_ideal_rows:
                        raise ValueError('Affine ideal row cap exceeded')
                    label = c.label+':affine_ideal:'+graph.variable_names[j]
                    product = {tuple(sorted(key+(j,))): coefficient
                               for key, coefficient in poly.items()}
                    extra_constraints.append(SimpleNamespace(label=label, relation='eq'))
                    extra_polys.append(product)
                    self.affine_ideal_rows.append(dict(label=label, source=c.label,
                                                       multiplier_coordinate=j))
            constraints.extend(extra_constraints)
            normalized.extend(extra_polys)
        self.affine_rlt_rows = []
        if affine_inequality_rlt:
            extra_constraints, extra_polys, seen = [], [], set()
            for c, poly, support in zip(base_constraints, base_normalized, supports):
                check_time()
                if c.relation == 'eq' or max(map(len, poly), default=0) != 1:
                    continue
                multipliers = sorted(set().union(*(b for b in bag_supports if support <= b)))
                for j in multipliers:
                    for sign in (-1, 1):
                        product = dict(poly)
                        for key, coefficient in poly.items():
                            key2 = tuple(sorted(key+(j,)))
                            product[key2] = product.get(key2, 0)+sign*coefficient
                        product = {key: value for key, value in product.items() if value}
                        scale = max(map(abs, product.values()), default=Fraction(1))
                        signature = tuple(sorted((key, value/scale) for key, value in product.items()))
                        if signature in seen:
                            continue
                        seen.add(signature)
                        if len(extra_polys) >= max_affine_rlt_rows:
                            raise ValueError('Affine inequality RLT row cap exceeded')
                        label = c.label+':affine_rlt:'+str(sign)+':'+graph.variable_names[j]
                        extra_constraints.append(SimpleNamespace(label=label, relation='ge'))
                        extra_polys.append(product)
                        self.affine_rlt_rows.append(dict(label=label, source=c.label,
                                                        multiplier_coordinate=j, sign=sign))
            constraints.extend(extra_constraints)
            normalized.extend(extra_polys)
        pairs = sorted({pair for bag in self.bags for pair in combinations_with_replacement(bag, 2)})
        if len(pairs) > max_pairs:
            raise ValueError('Moment pair cap exceeded')
        self.monomials = [()]+[(i,) for i in range(n)]+pairs
        self.moment_index = {key: i for i, key in enumerate(self.monomials)}
        if any(key not in self.moment_index for key in objective):
            raise ValueError('Objective monomial not covered by supplied bags')
        self.moments = cp.Variable(len(self.monomials), name='shared_moments')
        y = self.moments
        cvx_constraints = [y[0] == 1]
        means = y[1:n+1]
        cvx_constraints += [means >= -1, means <= 1]
        diag = [self.moment_index[(i, i)] for i in range(n)]
        cvx_constraints.append(y[diag] <= 1)
        self.psd_constraints = []
        for bag in self.bags:
            check_time()
            basis = [()]+[(i,) for i in bag]
            indices = np.array([[self.moment_index[tuple(sorted(a+b))] for b in basis]
                                for a in basis], dtype=int)
            matrix = cp.reshape(y[indices.ravel()], indices.shape, order='C')
            condition = matrix >> 0
            cvx_constraints.append(condition)
            self.psd_constraints.append(condition)
        if include_rlt:
            cross = [(i, j) for i, j in pairs if i != j]
            if cross:
                ii = [1+i for i, _ in cross]
                jj = [1+j for _, j in cross]
                pp = [self.moment_index[(i, j)] for i, j in cross]
                for si, sj in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    cvx_constraints.append(1+si*y[ii]+sj*y[jj]+si*sj*y[pp] >= 0)

        def matrix_for(polys):
            rr, cc, vv = [], [], []
            for row, poly in enumerate(polys):
                for key, value in poly.items():
                    rr.append(row); cc.append(self.moment_index[key]); vv.append(float(value))
            return coo_matrix((vv, (rr, cc)), shape=(len(polys), len(self.monomials))).tocsr()

        self.row_metadata = []
        self.exact_rows = []
        eq_rows, ge_rows, eq_labels, ge_labels = [], [], [], []
        for c, poly in zip(constraints, normalized):
            check_time()
            scale = max(map(abs, poly.values()), default=Fraction(1))
            scaled = {key: value/scale for key, value in poly.items()}
            self.exact_rows.append(scaled)
            self.row_metadata.append(dict(label=c.label, relation=c.relation,
                                          scale=str(scale)))
            if c.relation == 'eq':
                eq_rows.append(scaled); eq_labels.append(c.label)
            else:
                ge_rows.append(scaled); ge_labels.append(c.label)
        self.linear_groups = []
        if eq_rows:
            condition = matrix_for(eq_rows) @ y == 0
            cvx_constraints.append(condition)
            self.linear_groups.append(('eq', eq_labels, condition))
        if ge_rows:
            condition = matrix_for(ge_rows) @ y >= 0
            cvx_constraints.append(condition)
            self.linear_groups.append(('ge', ge_labels, condition))
        obj = (matrix_for([objective]) @ y)[0]
        self.problem = cp.Problem(cp.Maximize(obj) if maximize else cp.Minimize(obj), cvx_constraints)
        self.statistics = dict(variables=n, moments=len(self.monomials), bags=len(self.bags),
                               largest_psd_block=max(map(len, self.bags))+1,
                               polynomial_equalities=len(eq_rows), polynomial_inequalities=len(ge_rows),
                               affine_ideal_closure=bool(affine_ideal_closure),
                               affine_ideal_rows=len(self.affine_ideal_rows),
                               affine_ideal_selection='all variables in every selected bag containing the affine support',
                               affine_inequality_rlt=bool(affine_inequality_rlt),
                               affine_rlt_rows=len(self.affine_rlt_rows),
                               rlt=include_rlt, sparse_bags_supplied=explicit_bags,
                               running_intersection_verified=False,
                               build_seconds=time.monotonic()-started,
                               certified=False, numerical_proposal_only=True)

    def solve(self, *, time_limit_secs=10, max_iters=3000, eps=1e-5, verbose=False):
        import cvxpy as cp
        import numpy as np
        if not math.isfinite(time_limit_secs) or time_limit_secs <= 0:
            raise ValueError('Positive finite SCS solve time limit required')
        if max_iters < 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError('Positive iteration cap and tolerance required')
        started = time.monotonic()
        value = self.problem.solve(solver=cp.SCS, time_limit_secs=float(time_limit_secs),
                                   max_iters=int(max_iters), eps_abs=eps, eps_rel=eps,
                                   acceleration_lookback=0, verbose=verbose)
        moment_values = self.moments.value
        means = None if moment_values is None else [float(c)+float(r)*moment_values[i+1]
                    for i, (c, r) in enumerate(zip(self.centers, self.radii))]
        duals = []
        for relation, labels, condition in self.linear_groups:
            vals = condition.dual_value
            duals.extend(dict(label=label, relation=relation,
                              multiplier=None if vals is None else float(vals[j]))
                         for j, label in enumerate(labels))
        stats = self.problem.solver_stats
        return dict(status=self.problem.status, objective=float(value) if value is not None else None,
                    graph_coordinate_means=means, statistics=self.statistics,
                    elapsed_seconds=time.monotonic()-started,
                    solver_seconds=stats.solve_time if stats else None,
                    solver_iterations=stats.num_iters if stats else None,
                    scs_info=(stats.extra_stats or {}).get('info') if stats else None,
                    linear_dual_proposals=duals,
                    dropped_nonzero_guards=self.dropped_nonzero_guards,
                    relaxed_strict_guards=self.relaxed_strict_guards,
                    primal_moments=None if moment_values is None else np.asarray(moment_values).tolist(),
                    certified=False, accuracy_certified=False, numerical_proposal_only=True,
                    scope='First-order outer moment proposal; means need not be feasible physical parameters')


def solve_sparse_moment(graph, variable_bounds, observation_constraints=(), bags=None,
                        objective=None, maximize=False, *, time_limit_secs=10,
                        max_iters=3000, eps=1e-5, verbose=False, **build_options):
    relaxation = SparseMomentRelaxation(graph, variable_bounds, observation_constraints,
                                        bags, objective, maximize, **build_options)
    return relaxation.solve(time_limit_secs=time_limit_secs, max_iters=max_iters,
                            eps=eps, verbose=verbose)
