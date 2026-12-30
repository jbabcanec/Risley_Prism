"""Exact evaluation of a conditional radius/noise theorem.

This module evaluates equations 18--22 of
``research/full18/theory/quantitative_algebraic_correction.md``. It imports
no optics and authenticates no optical proof. Supplied nonnegative rational
majorants must already be certified on the declared radius/noise domain,
with the frozen branch and left-inverse identity. A local bound is not a
full-prior guarantee; a fixed point need not fit every observation.

``build_radius_noise_bound`` returns a JSON-safe sufficient noise interval.
``evaluate_noise`` checks a particular exact allowance and supplies a bound
on nominal iteration count when the requested native accuracy has slack.
All numeric inputs are int or Fraction; floats are deliberately rejected.
The result remains CONDITIONAL even if evidence references are supplied.
"""
from copy import deepcopy
from fractions import Fraction as F
from math import isqrt


SCHEMA = 'conditional_exact_radius_noise_bound.v1'
MAJORANTS = ('Y', 'Z', 'L', 'Mxx', 'Mxh', 'Mhh')
EVIDENCE_FIELDS = ('model', 'record_sha256', 'majorant_evidence',
                   'domain_evidence', 'branch_evidence', 'coverage_scope')


def _exact(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, F)):
        raise TypeError(name + ' must be int or Fraction, never float')
    return F(value)


def _nonnegative(value, name):
    value = _exact(value, name)
    if value < 0:
        raise ValueError(name + ' must be nonnegative')
    return value


def _positive(value, name):
    value = _exact(value, name)
    if value <= 0:
        raise ValueError(name + ' must be positive')
    return value


def _wire(value):
    return [value.numerator, value.denominator]


def _read_wire(value, name):
    if (not isinstance(value, list) or len(value) != 2
            or any(type(v) is not int for v in value) or value[1] <= 0):
        raise ValueError('Invalid exact rational: ' + name)
    return F(*value)


def _scale_matrix(scale):
    """Accept a positive diagonal or a nonsingular 18-by-18 exact matrix."""
    if len(scale) != 18:
        raise ValueError('native_scale must have 18 entries or 18 rows')
    if all(isinstance(v, (int, F)) and not isinstance(v, bool) for v in scale):
        diagonal = [_positive(v, 'native_scale') for v in scale]
        matrix = [[diagonal[i] if i == j else F(0) for j in range(18)]
                  for i in range(18)]
    else:
        if any(not isinstance(row, (list, tuple)) or len(row) != 18 for row in scale):
            raise ValueError('native_scale must be an 18-by-18 matrix')
        matrix = [[_exact(v, 'native_scale') for v in row] for row in scale]
    work = deepcopy(matrix)
    for column in range(18):
        pivot = next((i for i in range(column, 18) if work[i][column]), None)
        if pivot is None:
            raise ValueError('native_scale must be invertible')
        work[column], work[pivot] = work[pivot], work[column]
        for i in range(column + 1, 18):
            factor = work[i][column] / work[column][column]
            if factor:
                for j in range(column + 1, 18):
                    work[i][j] -= factor * work[column][j]
                work[i][column] = F(0)
    return matrix


def _root_cap(A, B, C, bits):
    """Supremum of {e>=0:A e^2+B e<=C}; rational root enclosures."""
    if C < 0:
        return dict(kind='empty'), None
    if A == 0 and B == 0:
        return dict(kind='unbounded'), None
    if C == 0:
        lower = upper = F(0)
    elif A == 0:
        lower = upper = C / B
    else:
        discriminant = B * B + 4 * A * C
        unit = 1 << bits
        scaled = (discriminant.numerator * unit * unit) // discriminant.denominator
        n = isqrt(scaled)
        sqrt_lower = F(n, unit)
        sqrt_upper = sqrt_lower if sqrt_lower * sqrt_lower == discriminant else F(n + 1, unit)
        # The stable expression avoids cancellation even when B is large.
        lower = 2 * C / (B + sqrt_upper)
        upper = (sqrt_upper - B) / (2 * A)
        if sqrt_lower == sqrt_upper:
            upper = lower
    if A * lower * lower + B * lower > C:
        raise ArithmeticError('Internal root enclosure does not imply the inequality')
    if A * upper * upper + B * upper < C:
        raise ArithmeticError('Internal upper root enclosure is too small')
    return dict(kind='nonnegative_polynomial_root', polynomial=[_wire(-C), _wire(B), _wire(A)],
                lower=_wire(lower), upper=_wire(upper), exact_rational=lower == upper,
                true_root_included=True), lower


def build_radius_noise_bound(*, Y, Z, L, Mxx, Mxh, Mhh, r, r_bar,
                             epsilon_bar, native_scale, tolerances,
                             domain_evidence, bits=128):
    """Build a sufficient interval, conditional on authenticated optical inputs.

    ``native_scale`` represents theta=theta0+S*x, with ||x||inf<=r.
    ``tolerances`` are 18 positive native errors about the *nominal fixed
    point*, not about theta0. ``domain_evidence`` must carry nonempty string
    references for EVIDENCE_FIELDS; references are recorded, never trusted
    as proof. In particular, a full-prior ``coverage_scope`` string cannot
    elevate this algebraic certificate into a global optical certificate.

    The returned interval is an inner bound, not necessarily the maximal
    interval. An irrational quadratic endpoint is rounded inward using a
    rational upper enclosure of its discriminant's square root. Its exact
    defining polynomial and enclosing endpoints are retained separately.
    """
    values = dict(Y=Y, Z=Z, L=L, Mxx=Mxx, Mxh=Mxh, Mhh=Mhh)
    values = {name: _nonnegative(v, name) for name, v in values.items()}
    r = _positive(r, 'r'); r_bar = _positive(r_bar, 'r_bar')
    epsilon_bar = _nonnegative(epsilon_bar, 'epsilon_bar')
    if r > r_bar:
        raise ValueError('r exceeds the domain on which the majorants are supplied')
    if type(bits) is not int or not 8 <= bits <= 4096:
        raise ValueError('bits must be an integer from 8 to 4096')
    matrix = _scale_matrix(native_scale)
    rows = [sum(map(abs, row), F(0)) for row in matrix]
    if len(tolerances) != 18:
        raise ValueError('18 native tolerances are required')
    tolerances = [_positive(v, 'tolerance') for v in tolerances]
    if not isinstance(domain_evidence, dict):
        raise TypeError('domain_evidence must be a mapping of explicit proof references')
    if any(not isinstance(domain_evidence.get(k), str) or not domain_evidence[k].strip()
           for k in EVIDENCE_FIELDS):
        raise ValueError('Nonempty evidence references required: ' + ', '.join(EVIDENCE_FIELDS))
    digest = domain_evidence['record_sha256']
    if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise ValueError('record_sha256 must be a lower-case SHA-256 hex digest')
    # Retain only the documented metadata. Do not permit a caller-supplied
    # boolean such as global_recovery_proved to leak into the output scope.
    evidence = {name: domain_evidence[name] for name in EVIDENCE_FIELDS}
    Y, Z, L, Mxx, Mxh, Mhh = (values[name] for name in MAJORANTS)
    q0 = Z + Mxx * r
    A = Mhh / 2
    B = L + Mxh * r
    C = r - Y - Z * r - Mxx * r * r / 2
    result = dict(schema=SCHEMA, status='CONDITIONAL_BOUND',
        inputs=dict(majorants={name: _wire(v) for name, v in values.items()},
                    r=_wire(r), r_bar=_wire(r_bar), epsilon_bar=_wire(epsilon_bar),
                    native_scale=[[_wire(v) for v in row] for row in matrix],
                    tolerances=[_wire(v) for v in tolerances],
                    domain_evidence=evidence, bits=bits),
        derived=dict(q0=_wire(q0), noise_linear_coefficient=_wire(B),
                     noise_quadratic_coefficient=_wire(A), self_map_slack=_wire(C),
                     native_row_sums=[_wire(v) for v in rows]),
        applicability=dict(optical_majorants_authenticated=False,
                           domain_and_branch_authenticated=False,
                           complete_compatible_set_coverage_authenticated=False,
                           physical_feasibility_proved=False,
                           global_recovery_proved=False,
                           scope='conditional local branch theorem; evidence references are unverified'),
        error_reference='nominal fixed point; not the candidate or a proved feasible system',
        guaranteed_noise_interval=None)
    if q0 >= 1 or C < 0:
        result.update(status='NO_CERTIFIED_NOISE_IN_THIS_RADIUS',
                      reason='nominal_contraction_not_strict' if q0 >= 1 else 'negative_self_map_slack')
        return result
    self_map, self_cap = _root_cap(A, B, C, bits)
    accuracy_slack = min(t / row for t, row in zip(tolerances, rows)) * (1 - q0)
    accuracy, accuracy_cap = _root_cap(A, B, accuracy_slack, bits)
    caps = [('domain', epsilon_bar, True)]
    if self_cap is not None:
        caps.append(('self_map', self_cap, True))
    if accuracy_cap is not None:
        caps.append(('native_accuracy', accuracy_cap, True))
    contraction = None
    if Mxh:
        contraction = (1 - q0) / Mxh
        caps.append(('strict_contraction', contraction, False))
    upper = min(cap for _, cap, _ in caps)
    inclusive = all(closed for _, cap, closed in caps if cap == upper)
    result.update(thresholds=dict(self_map=self_map, native_accuracy=accuracy,
        contraction_upper=None if contraction is None else _wire(contraction),
        contraction_upper_included=False if contraction is not None else None),
        guaranteed_noise_interval=dict(lower=[0, 1], lower_included=True,
            upper=_wire(upper), upper_included=inclusive,
            limiting_constraints=[name for name, cap, _ in caps if cap == upper],
            is_sufficient_inner_interval=True))
    return result


def _rebuild(certificate):
    if not isinstance(certificate, dict) or certificate.get('schema') != SCHEMA:
        raise ValueError('Unknown radius/noise certificate schema')
    data = certificate['inputs']
    majorants = {name: _read_wire(data['majorants'][name], name) for name in MAJORANTS}
    return build_radius_noise_bound(**majorants,
        r=_read_wire(data['r'], 'r'), r_bar=_read_wire(data['r_bar'], 'r_bar'),
        epsilon_bar=_read_wire(data['epsilon_bar'], 'epsilon_bar'),
        native_scale=[[_read_wire(v, 'scale') for v in row] for row in data['native_scale']],
        tolerances=[_read_wire(v, 'tolerance') for v in data['tolerances']],
        domain_evidence=data['domain_evidence'], bits=data['bits'])


def _iteration_bound(q0, r, target_radius):
    """Conservative exact count, without computing enormous rational powers.

    Any initial point in D_r is within 2r of the fixed point. For 0<q<1,
    m=ceil(1/(1-q)) implies q**m<=1/2 by Bernoulli's inequality. Thus
    m*k iterations give error <=2r/2**k. This is an exact-arithmetic bound;
    a floating implementation needs separately accounted roundoff.
    """
    if target_radius >= 2 * r:
        return dict(iterations=0, scaled_error_upper=_wire(2 * r), method='initial_diameter')
    if q0 == 0 and target_radius >= 0:
        return dict(iterations=1, scaled_error_upper=[0, 1], method='constant_nominal_map')
    if target_radius <= 0:
        return dict(iterations=None, reason='no_positive_accuracy_slack_for_finite_iteration_bound')
    ratio = 2 * r / target_radius
    k = max(0, ratio.numerator.bit_length() - ratio.denominator.bit_length())
    if (1 << k) * ratio.denominator < ratio.numerator:
        k += 1
    reciprocal = 1 / (1 - q0)
    m = (reciprocal.numerator + reciprocal.denominator - 1) // reciprocal.denominator
    return dict(iterations=m * k, scaled_error_upper=_wire(2 * r / (1 << k)),
                halving_block_iterations=m, halving_blocks=k,
                method='bernoulli_geometric_bound', arithmetic='exact_iteration_only')


def evaluate_noise(certificate, epsilon):
    """Recompute inputs and check a particular noise allowance exactly.

    Derived fields are not trusted: a modified certificate is rejected.
    This function does not authenticate referenced optical evidence. The
    finite-iteration bound uses the nominal map and adds the worst-case
    noise uncertainty about its fixed point in every native coordinate.
    """
    epsilon = _nonnegative(epsilon, 'epsilon')
    rebuilt = _rebuild(certificate)
    if certificate != rebuilt:
        raise ValueError('Radius/noise certificate differs from exact reconstruction')
    data = rebuilt['inputs']; values = data['majorants']
    Y, Z, L, Mxx, Mxh, Mhh = (_read_wire(values[name], name) for name in MAJORANTS)
    r = _read_wire(data['r'], 'r'); epsilon_bar = _read_wire(data['epsilon_bar'], 'epsilon_bar')
    q0 = Z + Mxx * r
    q = q0 + Mxh * epsilon
    noise = (L + Mxh * r) * epsilon + Mhh * epsilon * epsilon / 2
    P = Y + Z * r + Mxx * r * r / 2 + noise - r
    domain = epsilon <= epsilon_bar
    contraction = q < 1
    self_map = P <= 0
    valid = domain and contraction and self_map
    answer = dict(epsilon=_wire(epsilon), P=_wire(P), q=_wire(q),
        domain_noise_bound_met=domain, self_map_bound_met=self_map,
        strict_contraction_bound_met=contraction, conditional_convergence_bound_met=valid,
        conditional_native_accuracy_bound_met=False, native_error_upper=None,
        nominal_iteration_bound=None, global_recovery_proved=False,
        optical_evidence_authenticated=False)
    if not valid:
        answer['status'] = 'OUTSIDE_SUFFICIENT_BOUND'
        return answer
    radius = noise / (1 - q0)
    rows = [_read_wire(v, 'row sum') for v in rebuilt['derived']['native_row_sums']]
    tolerances = [_read_wire(v, 'tolerance') for v in data['tolerances']]
    errors = [row * radius for row in rows]
    accurate = all(error <= tolerance for error, tolerance in zip(errors, tolerances))
    answer.update(status='CONDITIONAL_ACCURACY_BOUND' if accurate else 'CONDITIONAL_CONVERGENCE_ONLY',
                  conditional_native_accuracy_bound_met=accurate,
                  scaled_noise_radius=_wire(radius), native_error_upper=[_wire(v) for v in errors])
    if accurate:
        slack = min(t / row for t, row in zip(tolerances, rows)) - radius
        iteration = _iteration_bound(q0, r, slack)
        if iteration['iterations'] is not None:
            error = _read_wire(iteration['scaled_error_upper'], 'iteration error')
            iteration['combined_native_error_upper'] = [_wire(row * (radius + error)) for row in rows]
        answer['nominal_iteration_bound'] = iteration
    return answer
