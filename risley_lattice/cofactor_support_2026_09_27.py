"""Exact small cofactor support proposals for a four-variable affine band box.

No optical model is evaluated. The returned support is a proposal for a later
source-bound, whole-cell cofactor DAG; its rational-point margin does not
certify a neighborhood, an interval coefficient family, or physical recovery.
"""
from fractions import Fraction as F
from .poly_dual import exact_rational as q
from .affine_fiber_profile_2026_09_27 import (
    interval_affine_problem, _lp, _simplex, _primal, _dual_lower,
)

SCHEMA = 'cofactor_support_v1_2026_09_27'


def _inputs(matrix, centers, radii, bounds):
    A = tuple(tuple(map(q, row)) for row in matrix)
    b, e = tuple(map(q, centers)), tuple(map(q, radii))
    Z = tuple(tuple(map(q, pair)) for pair in bounds)
    if (not A or len(A) != len(b) or len(A) != len(e) or len(Z) != 4
        or any(len(row) != 4 for row in A) or any(len(p) != 2 or p[0] > p[1] for p in Z)
        or any(v < 0 for v in e)):
        raise ValueError('Nonempty aligned four-column bands and a finite four-coordinate box required')
    identity = tuple(tuple(F(int(i == j)) for j in range(4)) for i in range(4))
    return A, b, e, Z, A+identity, b+tuple((lo+hi)/2 for lo, hi in Z), e+tuple((hi-lo)/2 for lo, hi in Z)


def _rref(rows):
    a = [list(map(q, row)) for row in rows]
    if not a:
        return a, ()
    n = len(a[0]); pivot_columns = []; r = 0
    if any(len(row) != n for row in a):
        raise ValueError('Ragged matrix')
    for c in range(n):
        pivot = next((i for i in range(r, len(a)) if a[i][c]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        divisor = a[r][c]; a[r] = [v/divisor for v in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c]:
                scale = a[i][c]; a[i] = [v-scale*w for v, w in zip(a[i], a[r])]
        pivot_columns.append(c); r += 1
        if r == len(a):
            break
    return a, tuple(pivot_columns)


def _null_direction(rows):
    reduced, pivots = _rref(rows)
    n = len(rows[0])
    free = next((j for j in range(n) if j not in pivots), None)
    if free is None:
        return None
    v = [F(0)]*n; v[free] = F(1)
    for i, p in enumerate(pivots):
        v[p] = -reduced[i][free]
    return tuple(v)


def _rank(rows):
    return len(_rref(rows)[1])


def _det(rows):
    a = [list(map(q, row)) for row in rows]
    n = len(a)
    if any(len(row) != n for row in a):
        raise ValueError('Square determinant required')
    result = F(1)
    for c in range(n):
        pivot = next((i for i in range(c, n) if a[i][c]), None)
        if pivot is None:
            return F(0)
        if pivot != c:
            a[pivot], a[c] = a[c], a[pivot]; result = -result
        divisor = a[c][c]; result *= divisor
        for i in range(c+1, n):
            scale = a[i][c]/divisor
            for j in range(c+1, n):
                a[i][j] -= scale*a[c][j]
    return result


def _within(values, bits):
    return all(max(v.numerator.bit_length(), v.denominator.bit_length()) <= bits for v in values)


def cofactor_separator(matrix, centers, radii, bounds, support):
    """Independently construct the actual ordered determinant certificate."""
    A, b, e, Z, B, beta, eta = _inputs(matrix, centers, radii, bounds)
    I = tuple(support)
    if len(I) != 5 or len(set(I)) != 5 or any(type(i) is not int or not 0 <= i < len(B) for i in I):
        raise ValueError('Five distinct ordered augmented row indices required')
    v = tuple(F((-1)**r)*_det([B[I[j]] for j in range(5) if j != r]) for r in range(5))
    C = sum((w*beta[i] for i, w in zip(I, v)), F(0))
    E = sum((abs(w)*eta[i] for i, w in zip(I, v)), F(0))
    margin = abs(C)-E
    return dict(schema=SCHEMA, status='violated' if margin > 0 else 'unresolved',
        support=I, cofactors=v, oriented_sign=1 if C >= 0 else -1,
        center_combination=C, radius_combination=E, violation_margin=margin,
        optical_row_count=len(A), affine_bounds=Z,
        prior_row_indices=tuple(range(len(A), len(A)+4)),
        identity_prior_rows_retained=True, determinant_division_used=False,
        exact_rational_point_only=True, whole_cell_source_reverification_required=True,
        physical_existence_proved=False, optical_evaluations=0)


def verify_cofactor_separator(matrix, centers, radii, bounds, proof):
    """The final support is checked against fresh actual rows, not compression history."""
    try:
        return proof == cofactor_separator(matrix, centers, radii, bounds, proof['support'])
    except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, AttributeError):
        return False


def compress_separator(matrix, centers, radii, bounds, optical_weights, *,
        max_eliminations=2000, max_rational_bits=16384, prefer_optical_padding=False):
    """Compress any exact positive box-support separator without support enumeration.

    Optical weights lambda orient sum lambda_i*b_i. Identity-prior weights
    −A^T lambda make an exact augmented left kernel. A verified positive
    margin is required. Insufficient budgets return unresolved, never feasible.
    """
    if (type(prefer_optical_padding) is not bool
        or type(max_eliminations) is not int or max_eliminations < 0
        or type(max_rational_bits) is not int or max_rational_bits < 1):
        raise ValueError('Nonnegative elimination cap and positive rational bit cap required')
    A, b, e, Z, B, beta, eta = _inputs(matrix, centers, radii, bounds)
    lam = tuple(map(q, optical_weights))
    if len(lam) != len(A):
        raise ValueError('One optical weight per input band required')
    h = tuple(sum((row[j]*w for row, w in zip(A, lam)), F(0)) for j in range(4))
    weights = lam+tuple(-v for v in h)
    initial_margin = sum((w*c-abs(w)*r for w, c, r in zip(weights, beta, eta)), F(0))
    base = dict(schema='cofactor_compression_v1_2026_09_27', optical_weights=lam,
        initial_augmented_weights=weights, initial_margin=initial_margin,
        maximum_eliminations=max_eliminations, maximum_rational_bits=max_rational_bits,
        prefer_optical_padding=prefer_optical_padding,
        no_combinatorial_support_enumeration=True, physical_existence_proved=False,
        whole_cell_source_reverification_required=True, optical_evaluations=0)
    def unresolved(reason, steps):
        return dict(base, status='unresolved', reason=reason, eliminations=steps, separator=None)
    if initial_margin <= 0:
        return unresolved('supplied_weights_do_not_separate', 0)
    if not _within(tuple(v for row in B for v in row)+beta+eta+weights+(initial_margin,), max_rational_bits):
        return unresolved('rational_bit_limit', 0)
    support = [i for i, w in enumerate(weights) if w]
    signs = {i: F(1 if weights[i] > 0 else -1) for i in support}
    x = {i: abs(weights[i]) for i in support}
    profits = {i: signs[i]*beta[i]-eta[i] for i in support}
    steps = 0
    while True:
        rows = [tuple(signs[i]*B[i][j] for i in support) for j in range(4)]
        rows.append((F(1),)*len(support))
        direction = _null_direction(rows)
        if direction is None:
            break
        if steps >= max_eliminations:
            return unresolved('elimination_limit', steps)
        slope = sum((profits[i]*v for i, v in zip(support, direction)), F(0))
        lo = max(-x[i]/v for i, v in zip(support, direction) if v > 0)
        hi = min(-x[i]/v for i, v in zip(support, direction) if v < 0)
        t = hi if slope >= 0 else lo
        candidate = {i: x[i]+t*v for i, v in zip(support, direction)}
        new_margin = sum((profits[i]*candidate[i] for i in support), F(0))
        if not _within(direction+(slope, lo, hi, t, new_margin)+tuple(candidate.values()), max_rational_bits):
            return unresolved('rational_bit_limit', steps)
        if min(candidate.values()) < 0 or new_margin < initial_margin:
            raise AssertionError('Exact conformal compression invariant failed')
        new_support = [i for i in support if candidate[i]]
        if len(new_support) >= len(support):
            raise AssertionError('Endpoint must remove a support entry')
        x, support = candidate, new_support; steps += 1
    circuit = tuple(support)
    circuit_weights = tuple(signs[i]*x[i] for i in circuit)
    rank = _rank([B[i] for i in support])
    if len(support) > 5 or rank != len(support)-1:
        raise AssertionError('Independent normalized columns must yield a circuit')
    padding_order = tuple(range(len(A))) if prefer_optical_padding else ()
    padding_order += tuple(range(len(A), len(A)+4))
    for i in padding_order:
        if rank == 4:
            break
        if i not in support and _rank([B[j] for j in support]+[B[i]]) > rank:
            support.append(i); rank += 1
    if rank != 4 or len(support) != 5:
        raise AssertionError('Native identity rows must complete the rank')
    final = cofactor_separator(A, b, e, Z, tuple(sorted(support)))
    if not _within(final['cofactors']+(final['center_combination'], final['radius_combination'], final['violation_margin']), max_rational_bits):
        return unresolved('rational_bit_limit', steps)
    if final['status'] != 'violated' or not verify_cofactor_separator(A, b, e, Z, final):
        raise AssertionError('Final independently reconstructed cofactors must separate')
    return dict(base, status='support_found', reason=None, eliminations=steps,
        circuit_support=circuit, circuit_weights=circuit_weights,
        circuit_margin=sum((w*beta[i]-abs(w)*eta[i] for i, w in zip(circuit, circuit_weights)), F(0)),
        separator=final)


def propose_support(matrix, centers, radii, bounds, *, max_pivots=1000,
        max_eliminations=2000, max_rational_bits=16384, prefer_optical_padding=False):
    """Use one exact fixed-coefficient full-box minimax LP to propose weights.

    Zero coefficient widths make affine sign splits unnecessary. The existing
    exact dictionary and box-residual dual checker are reused unchanged.
    A positive verified lower yields separating optical weights; otherwise
    this proposal remains unresolved, even if the numerical problem is feasible.
    """
    if type(max_pivots) is not int or max_pivots < 0:
        raise ValueError('Nonnegative exact pivot cap required')
    if (type(prefer_optical_padding) is not bool or type(max_eliminations) is not int
        or max_eliminations < 0 or type(max_rational_bits) is not int or max_rational_bits < 1):
        raise ValueError('Invalid resource cap')
    A, b, e, Z, _, _, _ = _inputs(matrix, centers, radii, bounds)
    problem = interval_affine_problem(((0, 0),)*len(A),
        tuple(tuple((v, v) for v in row) for row in A), b, Z, e)
    lp = _lp(problem, (1,)*4, Z, 'optimistic')
    candidate = _simplex(lp, max_pivots=max_pivots, max_rational_bits=max_rational_bits)
    primal = _primal(lp, candidate['primal'])
    lower = _dual_lower(lp, candidate['multipliers'])
    if lower > primal[4]:
        raise AssertionError('Independent LP lower exceeds its actual feasible primal')
    base = dict(schema='cofactor_lp_proposal_v1_2026_09_27',
        fixed_coefficient_problem_fingerprint=problem['fingerprint'],
        lp_certificate=candidate, verified_lp_lower=lower, verified_lp_upper=primal[4],
        affine_bounds=Z, full_box_used_without_sign_restriction=True,
        physical_existence_proved=False, whole_cell_source_reverification_required=True,
        prefer_optical_padding=prefer_optical_padding,
        optical_evaluations=0)
    if lower <= 0:
        return dict(base, status='unresolved', reason='no_positive_verified_lp_lower', compression=None)
    mu = candidate['multipliers']
    lam = tuple(mu[2*i+1]-mu[2*i] for i in range(len(A)))
    compression = compress_separator(A, b, e, Z, lam,
        max_eliminations=max_eliminations, max_rational_bits=max_rational_bits,
        prefer_optical_padding=prefer_optical_padding)
    if compression['initial_margin'] < lower:
        raise AssertionError('Augmented band separator must dominate the box-corrected LP lower')
    return dict(base, status=compression['status'], reason=compression['reason'], compression=compression)
