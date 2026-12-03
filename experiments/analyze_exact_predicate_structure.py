"""Bounded read-only analysis of saved exact optical polynomial circuits.

No polynomial is evaluated at a point and no compiler, optical model, inverse
solver, or archived observation is loaded. Common strictly positive rotor
factors are extracted symbolically; exact structural duplicates are counted.
The normalized analysis expressions are not substituted into the frozen files.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
import gzip
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'experiments/results/universal_symbolic_2026_09_16'
OUTPUT = ROOT/'experiments/results/simplification_2026_09_16/structure.json'
SECONDS = 30
NEG, ZERO, POS, ALL = 1, 2, 4, 7


class Budget(Exception):
    pass


def sign_add(a, b):
    output = 0
    for bit, value in ((NEG, -1), (ZERO, 0), (POS, 1)):
        if not a & bit: continue
        for other, val in ((NEG, -1), (ZERO, 0), (POS, 1)):
            if b & other:
                output |= other if value == 0 else bit if val == 0 or value == val else ALL
    return output


def sign_product(a, b):
    output = 0
    for bit, value in ((NEG, -1), (ZERO, 0), (POS, 1)):
        if not a & bit: continue
        for other, val in ((NEG, -1), (ZERO, 0), (POS, 1)):
            if b & other:
                product = value*val
                output |= NEG if product < 0 else POS if product > 0 else ZERO
    return output


def coefficient_sign(value):
    return NEG if value < 0 else POS if value > 0 else ZERO


def sign_power(sign, power):
    return sign if power % 2 else ((ZERO if sign & ZERO else 0) | (POS if sign & (NEG | POS) else 0))


class Normalized:
    """Exact, factored structural interning after positive-factor extraction."""
    def __init__(self):
        self.nodes = []; self.lookup = {}
        self.zero = self.constant(F(0)); self.one = self.constant(F(1))

    def intern(self, node):
        found = self.lookup.get(node)
        if found is not None: return found
        result = len(self.nodes); self.nodes.append(node); self.lookup[node] = result
        return result

    def constant(self, value):
        return self.intern(('constant', value.numerator, value.denominator))

    def product(self, coefficient, factors):
        counts = Counter()
        for child, power in factors:
            if not power: continue
            if child == self.zero: return self.zero
            if child == self.one: continue
            counts[child] += power
        if coefficient == 0: return self.zero
        if not counts: return self.constant(coefficient)
        factors = tuple(sorted(counts.items()))
        if coefficient == 1 and len(factors) == 1 and factors[0][1] == 1: return factors[0][0]
        return self.intern(('product', coefficient.numerator, coefficient.denominator, factors))

    def linear(self, constant, terms):
        counts = defaultdict(F)
        for child, coefficient in terms:
            if child == self.zero: continue
            if child == self.one: constant += coefficient
            else: counts[child] += coefficient
        terms = tuple(sorted((child, value.numerator, value.denominator) for child, value in counts.items() if value))
        if not terms: return self.constant(constant)
        if constant == 0 and len(terms) == 1:
            child, num, den = terms[0]
            return self.product(F(num, den), [(child, 1)])
        return self.intern(('sum', constant.numerator, constant.denominator, terms))

    def root_signature(self, node):
        """Ignore only a nonzero rational magnitude, retaining its sign."""
        data = self.nodes[node]
        if data[0] == 'constant': return ('constant-sign', (data[1] > 0)-(data[1] < 0))
        if data[0] == 'product': return ('product-sign', 1 if data[1] > 0 else -1, data[3])
        return ('exact-expression', node)


def analyze(filename, deadline):
    started = time.monotonic(); path = SOURCE/filename; compressed = path.read_bytes()
    artifact = json.loads(gzip.decompress(compressed))
    arithmetic = {int(key): value for key, value in artifact['arithmetic'].items()}
    signs = {int(key): value for key, value in artifact['signs'].items()}
    variables = sorted({data[1] for data in arithmetic.values() if data[0] == 'var'})
    varbits = {name: 1 << i for i, name in enumerate(variables)}
    factors = {}
    for record in artifact.get('records', []):
        for denominator in record['rotor_denominators']:
            data = arithmetic[denominator]
            if data[0] != 'product' or data[1] != [1, 1]: raise AssertionError('Unexpected rotor denominator')
            for node, exponent in data[2]:
                expression = arithmetic[node]
                if expression[0] != 'sum' or expression[1] != [1, 1] or len(expression[2]) != 1:
                    raise AssertionError('Expected 1+square positive factor')
                square, coefficient = expression[2][0]
                sq = arithmetic[square]
                if coefficient != [1, 1] or sq[0] != 'product' or sq[1] != [1, 1] or len(sq[2]) != 1:
                    raise AssertionError('Expected pure square')
                variable, power = sq[2][0]
                if power != 2 or arithmetic[variable][0] != 'var': raise AssertionError('Expected variable square')
                name = arithmetic[variable][1]
                if not name.startswith(('h', 'p')): raise AssertionError('Unexpected rotor variable')
                factors[node] = dict(node=node, name='1+'+name+'^2', degree=2, strictly_positive_for_all_real_inputs=True)
    factor_nodes = tuple(sorted(factors)); factor_index = {node:i for i,node in enumerate(factor_nodes)}
    width = len(factor_nodes); empty = (0,)*width
    degrees, supports, possible, valuations, normalized = {}, {}, {}, {}, {}
    pool = Normalized(); base_norm = {}
    positive_by_prior = {'n1','n2','n3','d_W','gap'} if artifact.get('coordinate_prior') else set()
    for step, (node, data) in enumerate(arithmetic.items()):
        if step % 4096 == 0 and time.monotonic() > deadline: raise Budget('30-second traversal cap')
        kind = data[0]
        if kind == 'var':
            degrees[node] = 1; supports[node] = varbits[data[1]]
            possible[node] = POS if data[1] in positive_by_prior else (ZERO | POS) if data[1] == 'eta' else ALL
            valuations[node] = empty; normalized[node] = pool.intern(('var', data[1])); continue
        coefficient = F(*data[1]); support = 0
        if kind == 'const':
            degrees[node] = 0; possible[node] = coefficient_sign(coefficient)
            valuations[node] = empty; normalized[node] = pool.constant(coefficient)
        elif kind == 'product':
            degree = 0; sign = coefficient_sign(coefficient); value = [0]*width; product_factors = []
            for child, power in data[2]:
                degree += degrees[child]*power; support |= supports[child]
                sign = sign_product(sign, sign_power(possible[child], power))
                for i in range(width): value[i] += power*valuations[child][i]
                product_factors.append((normalized[child], power))
            degrees[node] = degree; possible[node] = sign; valuations[node] = tuple(value)
            normalized[node] = pool.product(coefficient, product_factors)
        elif kind == 'sum':
            degree = 0; sign = coefficient_sign(coefficient)
            values = [empty] if coefficient else []
            for child, value in data[2]:
                degree = max(degree, degrees[child]); support |= supports[child]
                sign = sign_add(sign, sign_product(coefficient_sign(F(*value)), possible[child]))
                values.append(valuations[child])
            common = tuple(min(value[i] for value in values) for i in range(width)) if values else empty
            terms = []
            for child, value in data[2]:
                remaining = [(base_norm[factor_nodes[i]], valuations[child][i]-common[i])
                             for i in range(width) if valuations[child][i] > common[i]]
                term = pool.product(F(1), [(normalized[child], 1)]+remaining)
                terms.append((term, F(*value)))
            degrees[node] = degree; possible[node] = sign; valuations[node] = common
            normalized[node] = pool.linear(coefficient, terms)
        else: raise AssertionError('Nonpolynomial node: '+kind)
        supports[node] = support
        if node in factor_index:
            if possible[node] != POS: raise AssertionError('Rotor factor positivity did not follow structurally')
            base_norm[node] = normalized[node]
            valuation = [0]*width; valuation[factor_index[node]] = 1
            valuations[node] = tuple(valuation); normalized[node] = pool.one
    atoms = [(key,data[1]) for key,data in signs.items() if data[0] == 'polynomial']
    unique = sorted({node for _,node in atoms})
    normalized_groups = defaultdict(list)
    for node in unique: normalized_groups[pool.root_signature(normalized[node])].append(node)
    duplicates = sorted((group for group in normalized_groups.values() if len(group)>1), key=len, reverse=True)
    def reduced_degree(node): return degrees[node]-2*sum(valuations[node])
    def details(node):
        return dict(node=node, degree_upper=degrees[node], reduced_degree_upper=reduced_degree(node),
                    removed_positive_factor_degree=2*sum(valuations[node]),
                    positive_factors={factors[factor_nodes[i]]['name']:power for i,power in enumerate(valuations[node]) if power},
                    variable_support=[name for name in variables if supports[node] & varbits[name]],
                    structurally_possible_signs=[value for bit,value in ((NEG,-1),(ZERO,0),(POS,1)) if possible[node]&bit])
    by_conjunction = []
    for label, root, accepted in artifact['conjunction']:
        if time.monotonic() > deadline: raise Budget('30-second conjunction traversal cap')
        pending=[root]; seen=set(); leaves=set()
        while pending:
            node=pending.pop()
            if node in seen:continue
            seen.add(node);data=signs[node]
            if data[0]=='polynomial':leaves.add(data[1])
            elif data[0]=='nonzero':pending.append(data[1])
            elif data[0]=='product':pending.extend(data[2])
            elif data[0]=='quadratic_sign':pending.extend(data[1:])
        by_conjunction.append(dict(label=label, accepted_signs=accepted, reachable_polynomial_atoms=len(leaves),
                                   max_degree_upper=max([0]+[degrees[node] for node in leaves]),
                                   max_reduced_degree_upper=max([0]+[reduced_degree(node) for node in leaves])))
    return dict(file=filename, sha256=hashlib.sha256(compressed).hexdigest(), seconds=time.monotonic()-started,
                arithmetic_nodes=len(arithmetic), sign_nodes=len(signs), polynomial_sign_nodes=len(atoms),
                unique_polynomial_nodes=len(unique), variable_names=variables,
                degree_histogram=dict(sorted(Counter(degrees[node] for node in unique).items())),
                reduced_degree_histogram=dict(sorted(Counter(reduced_degree(node) for node in unique).items())),
                support_size_histogram=dict(sorted(Counter(supports[node].bit_count() for node in unique).items())),
                max_degree_upper=max(degrees[node] for node in unique),
                max_degree_after_positive_factor_removal=max(reduced_degree(node) for node in unique),
                strictly_positive_rotor_factors=list(factors.values()),
                polynomial_nodes_with_removable_positive_factors=sum(any(valuations[node]) for node in unique),
                removable_positive_factor_degree_histogram=dict(sorted(Counter(2*sum(valuations[node]) for node in unique).items())),
                structural_sign_determined_polynomial_nodes=sum(possible[node] in (NEG,ZERO,POS) for node in unique),
                structural_sign_assumptions=dict(strictly_positive_prior_variables=sorted(positive_by_prior),eta_nonnegative='eta' in variables),
                duplicate_sign_groups_after_positive_factor_removal=len(duplicates),
                redundant_polynomial_nodes_in_those_groups=sum(len(group)-1 for group in duplicates),
                largest_duplicate_groups=[dict(count=len(group),members=group[:20]) for group in duplicates[:20]],
                highest_degree_atoms=[details(node) for node in sorted(unique,key=lambda n:degrees[n],reverse=True)[:20]],
                largest_positive_factor_reductions=[details(node) for node in sorted(unique,key=lambda n:2*sum(valuations[n]),reverse=True)[:20]],
                conjunction_costs=by_conjunction,
                normalization_semantics='Exact factor extraction by product multiplicities and sumwise minima; only strictly positive 1+h_i^2/1+p_i^2 factors removed. Root-level nonzero rational magnitudes ignored but their signs retained. No arbitrary square or wedge factor discarded.',
                duplicate_detection_limit='Structural equality only; no polynomial expansion, ideal reduction, distributive normalization, or arbitrary unknown-sign monomial quotient used.')


if __name__ == '__main__':
    started=time.monotonic(); deadline=started+SECONDS
    report=dict(complete=False, analyses=[], hard_symbolic_budget_seconds=SECONDS,
                optical_model_evaluations=0,inverse_solver_calls=0,archive_records_read=0,polynomial_point_evaluations=0)
    try:
        for filename in ('optical_axis.polynomial.json.gz','full18_sample_1.polynomial.json.gz'):
            report['analyses'].append(analyze(filename,deadline))
        report['complete']=True
    except Budget as error:
        report['reason']=str(error)
    report['seconds']=time.monotonic()-started
    report['analysis_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['scope']='Read-only symbolic structure and exact simplification opportunities; no inverse decision, changed artifact, or numerical recovery claim.'
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    OUTPUT.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(dict(complete=report['complete'],seconds=report['seconds'],results=[
        {k: row[k] for k in ('file','max_degree_upper','max_degree_after_positive_factor_removal',
                            'polynomial_nodes_with_removable_positive_factors',
                            'duplicate_sign_groups_after_positive_factor_removal','redundant_polynomial_nodes_in_those_groups')}
        for row in report['analyses']])),flush=True)
