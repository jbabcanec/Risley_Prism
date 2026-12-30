"""Exact rotor-norm substitution for the prior-specialized optical template.

The frozen binder remains unchanged. Annotated source nodes are replaced only
after verifying the exact pattern 1+V_i^2+W_i^2. Under the exact rotor map this
equals 1+a_i^2, including zero wedges and every nonnegative sample index.
The original eighteen-coordinate prior and specialization domain are retained.
No optical model or inverse solver is imported or evaluated.
"""
from fractions import Fraction as F
import importlib.util
from pathlib import Path
import sys


def _load_sibling(name):
    module_name = '_exact_rotor_simplify_'+name
    if module_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(module_name, Path(__file__).with_name(name+'.py'))
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return sys.modules[module_name]


_base = _load_sibling('exact_rotor_binding')
PolynomialDAG, rotor, PHYSICAL_NAMES, ZERO_EXP = _base.PolynomialDAG, _base.rotor, _base.PHYSICAL_NAMES, _base.ZERO_EXP


def verified_radial_nodes(template):
    """Map present annotated node IDs to their one-based physical prism index."""
    nodes = template.get('radial_nodes')
    if not isinstance(nodes, list) or len(nodes) != 3 or len(set(nodes)) != 3:
        raise ValueError('Expected three distinct radial node annotations')
    arithmetic = template['arithmetic']; result = {}
    for prism, node in enumerate(nodes, 1):
        if isinstance(node, bool) or not isinstance(node, int):
            raise ValueError('Radial node IDs must be integers')
        if str(node) not in arithmetic:
            continue  # A previous exact simplifier may have removed this node.
        data = arithmetic[str(node)]
        if data[0] != 'sum' or F(*data[1]) != 1 or len(data[2]) != 2:
            raise ValueError('Radial node is not 1+V_i^2+W_i^2')
        names = []
        for child, coefficient in data[2]:
            square = arithmetic[str(child)]
            if F(*coefficient) != 1 or square[0] != 'product' or F(*square[1]) != 1 or len(square[2]) != 1:
                raise ValueError('Radial terms must be unit-coefficient squares')
            variable, power = square[2][0]
            var = arithmetic[str(variable)]
            if power != 2 or var[0] != 'var':
                raise ValueError('Radial terms must be variable squares')
            names.append(var[1])
        if sorted(names) != [f'V{prism}', f'W{prism}']:
            raise ValueError('Radial annotation refers to the wrong physical prism')
        result[node] = prism
    return result


def verify_domain(template, prior):
    expected = dict(glass_lower=[13, 10], glass_upper=[181, 100],
                    abs_primary_rotor_upper=[1, 3], abs_beam_upper=[1, 2])
    if template.get('prior_specialized') is not True or template.get('required_domain') != expected:
        raise ValueError('Unrecognized prior-specialization domain')
    if prior.get('profile') != 'original_binary64':
        raise ValueError('This specialization preserves the original binary64 prior')
    reference = _load_sibling('exact_prior').export_prior()
    if any(prior.get(key) != reference[key] for key in ('coordinates', 'dt', 'physical_variables')):
        raise ValueError('Expected the validated exact original eighteen-coordinate prior')
    # These conservative rational enclosures contain each isolated cap. The
    # rotor identity |V_i|<=|a_i| transfers the wedge bound to either axis.
    for index in (9, 10, 11):
        row = prior['coordinates'][index]
        if not F(*row['lower']['value']) >= F(13, 10) or not F(*row['upper']['value']) <= F(181, 100):
            raise ValueError('Glass prior does not imply the required domain')
    for indices, radius in (((3, 4, 5), F(1, 3)), ((14, 15), F(1, 2))):
        for index in indices:
            row = prior['coordinates'][index]
            if (F(*row['lower']['isolating_interval'][0]) < -radius or
                    F(*row['upper']['isolating_interval'][1]) > radius):
                raise ValueError('Angular prior enclosure does not imply the required domain')
    return expected


def substitute_polynomials(c, arithmetic, bindings, denominators, radial_overrides):
    """Frozen substitution rule plus verified radial identities before clearing."""
    mapped = {}
    for old, data in sorted(arithmetic.items(), key=lambda item: int(item[0])):
        old = int(old)
        if old in radial_overrides:
            mapped[old] = (radial_overrides[old], ZERO_EXP)
            continue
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
                for i in range(3): powers[i] += power*exponents[i]
            result = (c.product(F(*data[1]), factors), tuple(powers))
        elif op == 'sum':
            entries = [(mapped[child], F(*coefficient)) for child, coefficient in data[2]]
            constant = F(*data[1])
            if constant: entries.append(((c.one, ZERO_EXP), constant))
            common = tuple(max((value[1][i] for value, _ in entries), default=0) for i in range(3))
            terms = []
            for (numerator, exponents), coefficient in entries:
                factors = [(numerator, 1)]+[(denominators[i], common[i]-exponents[i]) for i in range(3)]
                terms.append((c.product(1, factors), coefficient))
            result = (c.linear(0, terms), common)
        else:
            raise ValueError('Template contains non-polynomial arithmetic: '+op)
        if result[0] == c.zero: result = (c.zero, ZERO_EXP)
        mapped[old] = result
    return mapped


def bind_records(template, prior, indices, max_nodes=1200000, seconds=40):
    """Materialize a radical-free full18 predicate for symbolic observations.

    Observed coordinates y_x_k/y_y_k and eta are free input coefficients until
    data are supplied; the eighteen physical names are the inverse unknowns.
    The template is expected to be the independently audited saved artifact.
    """
    required_domain = verify_domain(template, prior)
    radial_nodes = verified_radial_nodes(template)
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
    removed_constant_guards = []
    radial_overrides = {node: c.add(c.one, c.power(v[f'a{prism}'], 2))
                        for node, prism in radial_nodes.items()}

    def sign_node(node):
        previous = sign_index.get(node)
        if previous is not None:
            return previous
        index = len(signs); signs.append(node); sign_index[node] = index
        return index

    def add_guard(label, node, accepted):
        data = signs[node]
        if data[0] == 'constant' and data[1] in accepted:
            removed_constant_guards.append(label)
        else:
            conjunction.append((label, node, tuple(accepted)))

    add_guard('eta', sign_node(('polynomial', eta)), (0, 1))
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
                substitution = substitute_polynomials(c, template['arithmetic'], bindings, denominators, radial_overrides)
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
                    for name, node, accepted in guards:
                        add_guard(f'{k}:{axis}:{name}', sign_map[node], accepted)
                name = f'{k}:{axis}:{side}'
                add_guard(name, sign_map[comparator], allowed)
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
    return dict(format='full18-prior-rotor-simplified-compatibility-v1', physical_unknowns=list(PHYSICAL_NAMES),
                sample_indices=list(indices), exact_uniform_dt=[1, 20], allowance_variable='eta',
                coordinate_prior=prior, required_domain=required_domain,
                prior_specialized=True, rotor_norm_identity_applied=True,
                verified_radial_nodes={str(node): prism for node, prism in radial_nodes.items()},
                removed_constant_accepted_guards=removed_constant_guards,
                rotor_norm_identity='U_i^2+W_i^2=a_i^2 for all real a_i,p_i,h_i and integer k>=0',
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
                           verified_radial_node_count=len(radial_nodes),
                           removed_constant_guard_count=len(removed_constant_guards),
                           radical_nodes=0, field_divisions=0),
                inverse_decision_performed=False)
