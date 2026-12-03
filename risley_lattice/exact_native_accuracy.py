"""Exact native-unit accuracy predicates with compact algebraic constants.

Tangent constants for rational multiples of pi use a repeated-squaring complex
power and a rigorously isolated real root. No floating transcendental values,
optical model, numerical optimizer or archived record are used.
"""
from fractions import Fraction as F
import re


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError('Exact integer or Fraction required')
    return F(value)


def symbol(name):
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', name):
        raise ValueError('Expected a simple SMT symbol')
    return name


def rational(value):
    value = exact(value)
    n, d = value.numerator, value.denominator
    numerator = str(abs(n))
    result = numerator if d == 1 else f'(/ {numerator} {d})'
    return f'(- {result})' if n < 0 else result


def _atan_unit_bounds(inverse, terms):
    x = F(1, inverse); total = F(0)
    for j in range(terms):
        total += (-1)**j*x**(2*j+1)/F(2*j+1)
    error = x**(2*terms+1)/F(2*terms+1)
    return (total, total+error) if terms % 2 == 0 else (total-error, total)


def pi_bounds(terms):
    if type(terms) is not int or terms < 1:
        raise ValueError('Positive integer term count required')
    a, b = _atan_unit_bounds(5, terms)
    c, d = _atan_unit_bounds(239, terms)
    return 16*a-4*d, 16*b-4*c


def _trig_bounds(x, terms, cosine=False):
    """Alternating Taylor enclosure for 0<=x<2; at least two terms."""
    x = exact(x)
    if not 0 <= x < 2 or type(terms) is not int or terms < 2:
        raise ValueError('Taylor enclosure requires 0<=x<2 and at least two terms')
    term = F(1) if cosine else x; total = F(0)
    for j in range(terms):
        total += (-1)**j*term
        power = 2*j if cosine else 2*j+1
        term *= x*x/F((power+1)*(power+2))
    return (total, total+term) if terms % 2 == 0 else (total-term, total)


def tangent_isolator(angle_pi_fraction, max_terms=256):
    """Isolate tan(pi*p/q), 0<p/q<1/2, without a degree-q expansion.

    Imag((1+i*t)^q)=0 has roots tan(j*pi/q). Distinct finite roots are more
    than 3/q apart, since pi>3 and tan' >=1. The strict rational enclosure
    below contains the desired root and has width<3/q, hence isolates it.
    """
    angle = exact(angle_pi_fraction)
    if not 0 < angle < F(1, 2):
        raise ValueError('Tangent angle must lie strictly between 0 and pi/2')
    if type(max_terms) is not int or max_terms < 4:
        raise ValueError('max_terms must be an integer at least four')
    terms = 4
    while terms <= max_terms:
        pl, pu = pi_bounds(terms)
        lower_angle, upper_angle = angle*pl, angle*pu
        if upper_angle < pl/2:
            sl, _ = _trig_bounds(lower_angle, terms)
            _, su = _trig_bounds(upper_angle, terms)
            cl, _ = _trig_bounds(upper_angle, terms, cosine=True)
            _, cu = _trig_bounds(lower_angle, terms, cosine=True)
            if cl > 0:
                lower, upper = sl/cu, su/cl
                if 0 < lower < upper and upper-lower < F(3, angle.denominator):
                    return dict(angle_pi_fraction=angle, exponent=angle.denominator,
                                desired_integer_phase=angle.numerator,
                                isolating_interval=(lower, upper), interval_endpoints_included=False,
                                pi_interval=(pl, pu), angle_interval=(lower_angle, upper_angle),
                                taylor_terms=terms, polynomial='Imag((1+i*t)^q)',
                                root_isolation_method='Strict rational Taylor enclosure and spacing > pi/q > 3/q',
                                expanded_polynomial_required=False)
        terms *= 2
    raise RuntimeError('Exact tangent root isolation exceeded its explicit term budget')


def tangent_constant(name, angle_pi_fraction):
    """Return sparse degree-two constraints uniquely defining a tangent."""
    name = symbol(name); descriptor = tangent_isolator(angle_pi_fraction)
    declarations = [name]; assertions = []; counter = 0

    def multiply(left, right):
        nonlocal counter
        counter += 1
        re_name, im_name = f'{name}_mul{counter}_re', f'{name}_mul{counter}_im'
        declarations.extend((re_name, im_name))
        a, b = left; c, d = right
        assertions.extend((f'(= {re_name} (- (* {a} {c}) (* {b} {d})))',
                           f'(= {im_name} (+ (* {a} {d}) (* {b} {c})))'))
        return re_name, im_name

    result = ('1', '0'); base = ('1', name); exponent = descriptor['exponent']
    while exponent:
        if exponent & 1:
            result = multiply(result, base)
        exponent >>= 1
        if exponent:
            base = multiply(base, base)
    lower, upper = descriptor['isolating_interval']
    assertions.extend((f'(> {name} {rational(lower)})', f'(< {name} {rational(upper)})',
                       f'(= {result[1]} 0)'))
    return dict(symbol=name, declarations=declarations, assertions=assertions,
                descriptor=descriptor, auxiliary_variables=len(declarations)-1,
                arithmetic_degree_at_most=2)


def accuracy_relation(prior, tolerances, left, right, *, strict=True, prefix='accuracy'):
    """Encode all18 native comparisons, with caller-supplied exact tolerances.

    left/right map each transformed physical name to a real SMT symbol. Both
    parameter vectors must satisfy the original prior in the surrounding query.
    All tolerance constants/auxiliaries are uniquely defined shared constants.
    """
    symbol(prefix)
    if type(strict) is not bool:
        raise TypeError('strict must be boolean')
    tolerances = tuple(exact(value) for value in tolerances)
    rows = prior['coordinates']
    if len(tolerances) != 18 or len(rows) != 18 or any(value <= 0 for value in tolerances):
        raise ValueError('Eighteen positive exact native tolerances required')
    if prior['dt'] != [1, 20] or prior.get('profile') != 'original_binary64':
        raise ValueError('Expected the original full18 fixed-grid prior')
    declarations = []; assertions = []; constants = {}; coordinates = []; comparisons = []
    op = '<' if strict else '<='
    for row, tau in zip(rows, tolerances):
        name = row['transformed_name']; x = symbol(left[name]); z = symbol(right[name])
        index = row['index']; lo, hi = (F(*value) for value in row['native_interval'])
        width = hi-lo
        if tau > width or (not strict and tau == width):
            coordinates.append(dict(name=row['native_name'], tolerance=tau, comparison='true', reason='Full prior width'))
            continue
        delta = f'(- {x} {z})'; lhs = f'(* {delta} {delta})'
        if row['transform'] == 'identity':
            rhs = rational(tau*tau)
        else:
            fraction = tau*F(1, 20) if index < 3 else tau/F(360 if index < 9 and index >= 6 else 180)
            if fraction not in constants:
                constant = tangent_constant(f'{prefix}_tan{len(constants)}', fraction)
                constants[fraction] = constant
                declarations.extend(constant['declarations']); assertions.extend(constant['assertions'])
            t = constants[fraction]['symbol']; product = f'(+ 1 (* {x} {z}))'
            rhs = f'(* {t} {t} {product} {product})'
        comparison = f'({op} {lhs} {rhs})'
        comparisons.append(comparison)
        coordinates.append(dict(name=row['native_name'], tolerance=tau, comparison=comparison))
    expression = 'true' if not comparisons else '(and '+' '.join(comparisons)+')'
    return dict(expression=expression, declarations=declarations, assertions=assertions,
                constants=list(constants.values()), coordinates=coordinates, strict=strict,
                native_coordinates=18, no_coordinate_is_calibrated=True,
                coordinate_prior_required_for_both_vectors=True)
