"""Bind the saved optical sign template to all eighteen physical unknowns.

Only exact symbolic arithmetic is used. Positive rotor denominators are cleared
at every polynomial leaf; no optical forward model or optimizer is imported.
The coordinate prior is an explicit additional conjunction over exact real-
algebraic endpoints. This builds a compatibility predicate, not an inverse.
"""
from fractions import Fraction as F
import time


PHYSICAL_NAMES = ('h1', 'h2', 'h3', 'a1', 'a2', 'a3', 'p1', 'p2', 'p3',
                  'n1', 'n2', 'n3', 'd_W', 'gap', 'b_x', 'b_y', 'source_x', 'source_y')
ZERO_EXP = (0, 0, 0)


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Exact integer or Fraction required')
    return F(value)


class PolynomialDAG:
    """Factored polynomial DAG; never expands or flattens child expressions."""
    def __init__(self, max_nodes=1200000, seconds=40):
        self.nodes = []; self.index = {}; self.degrees = []
        self.max_nodes = max_nodes; self.deadline = time.monotonic()+seconds
        self.zero = self.const(0); self.one = self.const(1)

    def put(self, node, degree):
        previous = self.index.get(node)
        if previous is not None:
            return previous
        if len(self.nodes) >= self.max_nodes:
            raise RuntimeError('Polynomial binding node budget exceeded')
        if len(self.nodes) % 1024 == 0 and time.monotonic() > self.deadline:
            raise RuntimeError('Polynomial binding time budget exceeded')
        index = len(self.nodes)
        self.nodes.append(node); self.degrees.append(degree); self.index[node] = index
        return index

    def const(self, value):
        return self.put(('const', exact(value)), 0)

    def var(self, name):
        return self.put(('var', name), 1)

    def linear(self, constant, terms):
        constant = exact(constant); collected = {}
        for child, coefficient in terms:
            coefficient = exact(coefficient)
            if self.nodes[child][0] == 'const':
                constant += coefficient*self.nodes[child][1]
            else:
                collected[child] = collected.get(child, F(0))+coefficient
        terms = tuple(sorted((child, coefficient) for child, coefficient in collected.items() if coefficient))
        if not terms:
            return self.const(constant)
        if constant == 0 and len(terms) == 1 and terms[0][1] == 1:
            return terms[0][0]
        return self.put(('sum', constant, terms), max(self.degrees[child] for child, _ in terms))

    def product(self, coefficient, factors):
        coefficient = exact(coefficient); collected = {}
        for child, power in factors:
            if isinstance(power, bool) or not isinstance(power, int) or power < 0:
                raise ValueError('Nonnegative integer powers required')
            if not power:
                continue
            if self.nodes[child][0] == 'const':
                coefficient *= self.nodes[child][1]**power
            else:
                collected[child] = collected.get(child, 0)+power
        if not coefficient:
            return self.zero
        factors = tuple(sorted(collected.items()))
        if not factors:
            return self.const(coefficient)
        if coefficient == 1 and len(factors) == 1 and factors[0][1] == 1:
            return factors[0][0]
        return self.put(('product', coefficient, factors),
                        sum(self.degrees[child]*power for child, power in factors))

    def add(self, *nodes):
        return self.linear(0, [(node, F(1)) for node in nodes])

    def mul(self, *nodes):
        return self.product(1, [(node, 1) for node in nodes])

    def power(self, node, power):
        return self.product(1, [(node, power)])


def complex_multiply(c, left, right):
    x, y = left; u, v = right
    return (c.linear(0, [(c.mul(x, u), F(1)), (c.mul(y, v), F(-1))]),
            c.add(c.mul(x, v), c.mul(y, u)))


def complex_power(c, value, exponent):
    if isinstance(exponent, bool) or not isinstance(exponent, int) or exponent < 0:
        raise ValueError('Nonnegative integer exponent required')
    result = (c.one, c.zero)
    while exponent:
        if exponent & 1:
            result = complex_multiply(c, result, value)
        exponent >>= 1
        if exponent:
            value = complex_multiply(c, value, value)
    return result


def rotor(c, a, p, h, k):
    """Return U numerator, W numerator, and their strictly positive denominator."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError('Sample index must be a nonnegative integer')
    phase = complex_power(c, (c.one, p), 2)
    step = complex_power(c, (c.one, h), 2*k)
    re, im = complex_multiply(c, phase, step)
    denominator = c.mul(c.add(c.one, c.power(p, 2)),
                        c.power(c.add(c.one, c.power(h, 2)), k))
    return c.mul(a, re), c.mul(a, im), denominator


def substitute_polynomials(c, arithmetic, bindings, denominators):
    """Return node -> (numerator, denominator exponents).

    Value(node) = numerator / product(D_i**exponent_i). Every D_i is positive,
    so a polynomial sign is exactly the sign of its returned numerator.
    """
    mapped = {}
    for old, data in sorted(arithmetic.items(), key=lambda item: int(item[0])):
        op = data[0]
        if op == 'const':
            result = (c.const(F(*data[1])), ZERO_EXP)
        elif op == 'var':
            result = bindings[data[1]]
        elif op == 'product':
            factors = []; powers = [0, 0, 0]
            for child, power in data[2]:
                numerator, exponents = mapped[child]
                factors.append((numerator, power))
                for i in range(3):
                    powers[i] += power*exponents[i]
            result = (c.product(F(*data[1]), factors), tuple(powers))
        elif op == 'sum':
            entries = [(mapped[child], F(*coefficient)) for child, coefficient in data[2]]
            constant = F(*data[1])
            if constant:
                entries.append(((c.one, ZERO_EXP), constant))
            common = tuple(max((value[1][i] for value, _ in entries), default=0) for i in range(3))
            terms = []
            for (numerator, exponents), coefficient in entries:
                factors = [(numerator, 1)]+[(denominators[i], common[i]-exponents[i]) for i in range(3)]
                terms.append((c.product(1, factors), coefficient))
            result = (c.linear(0, terms), common)
        else:
            raise ValueError('Template contains non-polynomial arithmetic: '+op)
        if result[0] == c.zero:
            result = (c.zero, ZERO_EXP)
        mapped[int(old)] = result
    return mapped


def bind_records(template, prior, indices, max_nodes=1200000, seconds=40):
    """Materialize a radical-free full18 predicate for symbolic observations.

    Observed coordinates y_x_k/y_y_k and eta are free input coefficients until
    data are supplied; the eighteen physical names are the inverse unknowns.
    The template is expected to be the independently audited saved artifact.
    """
    indices = tuple(indices)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError('Provide distinct sample indices')
    if any(isinstance(k, bool) or not isinstance(k, int) or k < 0 for k in indices):
        raise ValueError('Sample indices must be nonnegative integers')
    if prior['dt'] != [1, 20] or prior['physical_variables'] != 18:
        raise ValueError('Binding supports the exact fixed dt=1/20 full18 prior')
    if tuple(row['transformed_name'] for row in prior['coordinates']) != PHYSICAL_NAMES:
        raise ValueError('Full18 prior coordinate order mismatch')
    comparator = template['comparison_sign_node']
    guards = [entry for entry in template['conjunction'] if entry[0] != 'threshold-comparison']
    exposed = [entry for entry in template['conjunction'] if entry[0] == 'threshold-comparison']
    if len(guards) != 19 or exposed != [['threshold-comparison', comparator, [-1, 0, 1]]]:
        raise ValueError('Unexpected optical template guard contract')
    c = PolynomialDAG(max_nodes=max_nodes, seconds=seconds)
    v = {name: c.var(name) for name in PHYSICAL_NAMES}
    eta = c.var('eta'); signs = []; sign_index = {}; conjunction = []

    def sign_node(node):
        previous = sign_index.get(node)
        if previous is not None:
            return previous
        index = len(signs); signs.append(node); sign_index[node] = index
        return index

    conjunction.append(('eta', sign_node(('polynomial', eta)), (0, 1)))
    records = []
    for k in indices:
        rotors = [rotor(c, v[f'a{i}'], v[f'p{i}'], v[f'h{i}'], k) for i in range(1, 4)]
        denominators = tuple(row[2] for row in rotors)
        record = dict(index=k, observation_variables=[f'y_x_{k}', f'y_y_{k}'],
                      rotor_denominators=denominators, threshold_constraints=[])
        for axis in ('x', 'y'):
            observation = c.var(f'y_{axis}_{k}')
            for side, coefficient, allowed in [('lower', -1, (0, 1)), ('upper', 1, (-1, 0))]:
                threshold = c.linear(0, [(observation, F(1)), (eta, F(coefficient))])
                bindings = {name: (v[name], ZERO_EXP) for name in ('d_W', 'gap')}
                bindings.update(beam=(v[f'b_{axis}'], ZERO_EXP),
                                source=(v[f'source_{axis}'], ZERO_EXP), threshold=(threshold, ZERO_EXP))
                for i, (u, w, _) in enumerate(rotors):
                    exponent = tuple(int(j == i) for j in range(3))
                    bindings[f'V{i+1}'] = (u if axis == 'x' else w, exponent)
                    bindings[f'W{i+1}'] = (w if axis == 'x' else u, exponent)
                    bindings[f'ng{i+1}'] = (v[f'n{i+1}'], ZERO_EXP)
                substitution = substitute_polynomials(c, template['arithmetic'], bindings, denominators)
                sign_map = {}
                for old, data in sorted(template['signs'].items(), key=lambda item: int(item[0])):
                    op = data[0]
                    if op == 'constant':
                        node = (op, data[1])
                    elif op == 'polynomial':
                        node = (op, substitution[data[1]][0])
                    elif op == 'nonzero':
                        node = (op, sign_map[data[1]])
                    elif op == 'product':
                        node = (op, data[1], tuple(sign_map[child] for child in data[2]))
                    elif op == 'quadratic_sign':
                        node = (op, *(sign_map[child] for child in data[1:]))
                    else:
                        raise ValueError('Unknown template sign operation: '+op)
                    sign_map[int(old)] = sign_node(node)
                if side == 'lower':
                    conjunction.extend((f'{k}:{axis}:{name}', sign_map[node], tuple(accepted))
                                       for name, node, accepted in guards)
                name = f'{k}:{axis}:{side}'
                conjunction.append((name, sign_map[comparator], allowed))
                record['threshold_constraints'].append(name)
        records.append(record)

    # Keep only expressions actually referenced by the conjunction/metadata.
    live_s = set(); pending = [node for _, node, _ in conjunction]; live_a = set()
    while pending:
        node = pending.pop()
        if node in live_s:
            continue
        live_s.add(node); data = signs[node]
        if data[0] == 'polynomial': live_a.add(data[1])
        elif data[0] == 'nonzero': pending.append(data[1])
        elif data[0] == 'product': pending.extend(data[2])
        elif data[0] == 'quadratic_sign': pending.extend(data[1:])
    pending = list(live_a)+[node for record in records for node in record['rotor_denominators']]
    live_a = set()
    while pending:
        node = pending.pop()
        if node in live_a:
            continue
        live_a.add(node); data = c.nodes[node]
        if data[0] in ('sum', 'product'): pending.extend(child for child, _ in data[2])
    return dict(format='full18-polynomial-compatibility-v1', physical_unknowns=list(PHYSICAL_NAMES),
                sample_indices=list(indices), exact_uniform_dt=[1, 20], allowance_variable='eta',
                coordinate_prior=prior,
                coordinate_prior_semantics='For each coordinate conjoin lower <= transformed_name <= upper; endpoints are exact constants.',
                arithmetic={str(node): c.nodes[node] for node in sorted(live_a)},
                signs={str(node): signs[node] for node in sorted(live_s)}, conjunction=conjunction,
                sign_semantics=template['semantics'], records=records,
                denominator_proof='D_i=(1+p_i^2)*(1+h_i^2)^k > 0 for every real p_i,h_i and integer k>=0',
                stats=dict(arithmetic_nodes=len(live_a), sign_nodes=len(live_s),
                           polynomial_atoms=sum(signs[node][0] == 'polynomial' for node in live_s),
                           conjunction_entries=len(conjunction), physical_unknowns=18,
                           max_degree_upper=max(c.degrees[signs[node][1]] for node in live_s if signs[node][0] == 'polynomial'),
                           constructed_arithmetic_nodes=len(c.nodes), internal_ray_variables=0,
                           radical_nodes=0, field_divisions=0),
                inverse_decision_performed=False)
